"""Lazy on-disk `BackedSSCMMatrix` and `BackedAnnData` views (`sscm.read(..., backed=True)`).

Design invariants:
- **Zero payload I/O on open and chained indexing**: opening a `.h5ad`, `.zarr`, or `.sscm` container with
  `backed=True` inspects only lightweight header/attribute metadata (`shape`, `dtype`, `encoding-type`), reading
  `0` matrix payload bytes. Chained 2D slices compose purely in `int64` index space without touching disk.
- **Pointwise vs rectangular indexing parity**: `BackedSSCMMatrix[r_1d, c_1d]` evaluates pointwise entries
  returning a 1D `np.ndarray` (matching `SSCMMatrix` and `scipy.sparse`), while `np.ix_(r, c)` / `r[:, None], c`
  and explicit `.slice_rect(r, c)` return rectangular `BackedSSCMMatrix` views, and `BackedAnnData[obs, var]`
  preserves AnnData's rectangular selection semantics.
- **Selective materialization & streaming**: `.to_memory()` and `.iter_chunks(chunk_rows=...)` read only the
  selected rows/columns in bounded `O(1 chunk)` memory.
- **Zero-copy `mmap` & deterministic `close()`**: when backed by a local `.sscm` directory whose `data.bin`
  includes trailing 64-byte SIMD padding, `BackedSSCMMatrix.open_mmap(path)` / `bmat.open_mmap()` pins
  `mmap.mmap` directly inside `CoreStore` (`c_heap_bytes == 0`) with deterministic cleanup via `.close()`
  or `with ...:` context managers.
"""

from __future__ import annotations

from collections.abc import Callable, Iterator, Mapping, Sequence
from dataclasses import dataclass
import json
import mmap
import os
from pathlib import Path
import struct
from typing import Any
import weakref

import numpy as np
import scipy.sparse as sp

from ._lib import HEADER_BYTES, PAD_BYTES, CorruptFormatError, NonCountInputError
from ._matrix import SSCMMatrix, _is_int_scalar, _normalize_1d_indexer
from ._store import Store
from ._writer import load_store

ENCODING_TYPE = "sscm_matrix"


# ---------------------------------------------------------------------------
# Index Normalization & Pure Index-Space Composition
# ---------------------------------------------------------------------------


def _compose_idx(
    base_idx: np.ndarray | None,
    sub_idx: np.ndarray | None,
    base_len: int,
) -> np.ndarray | None:
    """Compose `sub_idx` onto `base_idx` over `[0, base_len)` with zero I/O (`None` represents `:`)."""
    if sub_idx is None:
        return base_idx
    if base_idx is None:
        return sub_idx
    out = np.ascontiguousarray(base_idx[sub_idx], dtype=np.int64)
    if len(out) == base_len and np.array_equal(out, np.arange(base_len, dtype=np.int64)):
        return None
    out.setflags(write=False)
    return out


def _resolve_label_indexer(labels: Any, axis_names: Any, axis_len: int) -> np.ndarray | None:
    import pandas as pd

    if isinstance(labels, (str, bytes)):
        loc = axis_names.get_loc(labels)
        if isinstance(loc, (int, np.integer)):
            arr = np.array([int(loc)], dtype=np.int64)
        elif isinstance(loc, slice):
            start, stop, step = loc.indices(axis_len)
            arr = np.arange(start, stop, step, dtype=np.int64)
        else:
            arr = np.flatnonzero(np.asarray(loc, dtype=np.bool_)).astype(np.int64)
        if len(arr) == axis_len and np.array_equal(arr, np.arange(axis_len, dtype=np.int64)):
            return None
        arr.setflags(write=False)
        return arr

    seq = labels.to_numpy() if isinstance(labels, (pd.Index, pd.Series)) else np.asarray(labels, dtype=object)
    if seq.ndim != 1:
        raise IndexError(f"Label index must be 1D, got shape {seq.shape}")
    if len(seq) == 0:
        if axis_len == 0:
            return None
        empty = np.zeros(0, dtype=np.int64)
        empty.setflags(write=False)
        return empty

    if axis_names.is_unique:
        locs = axis_names.get_indexer(seq)
        bad = np.flatnonzero(locs < 0)
        if len(bad) > 0:
            missing = [seq[int(i)] for i in bad[:5]]
            raise KeyError(f"Labels {missing!r} not found in index")
        out = np.ascontiguousarray(locs, dtype=np.int64)
    else:
        parts: list[int] = []
        for lb in seq:
            loc = axis_names.get_loc(lb)
            if isinstance(loc, (int, np.integer)):
                parts.append(int(loc))
            elif isinstance(loc, slice):
                s0, s1, st = loc.indices(axis_len)
                parts.extend(range(s0, s1, st))
            else:
                parts.extend(int(i) for i in np.flatnonzero(np.asarray(loc, dtype=np.bool_)))
        out = np.array(parts, dtype=np.int64)

    if len(out) == axis_len and np.array_equal(out, np.arange(axis_len, dtype=np.int64)):
        return None
    out.setflags(write=False)
    return out


def _normalize_backed_1d_indexer(
    idx: Any,
    axis_len: int,
    axis_names_fn: Any = None,
) -> np.ndarray | None:
    """Normalize slice, int, bool mask (`ndarray` / `pd.Series`), or label indexer to read-only `int64` or `None`."""
    if idx is Ellipsis or (isinstance(idx, slice) and idx == slice(None)):
        return None

    if isinstance(idx, slice):
        if isinstance(idx.start, (str, bytes)) or isinstance(idx.stop, (str, bytes)):
            if axis_names_fn is None:
                raise IndexError("String slice indexing requires BackedAnnData axis names")
            ax_names = axis_names_fn()
            sl = ax_names.slice_indexer(idx.start, idx.stop, idx.step)
            return _normalize_1d_indexer(sl, axis_len)
        return _normalize_1d_indexer(idx, axis_len)

    if isinstance(idx, (bool, np.bool_)):
        raise IndexError("Scalar boolean indexing is not supported; pass a 1D boolean mask")

    if isinstance(idx, (int, np.integer)):
        i = int(idx)
        if i < 0:
            i += axis_len
        if i < 0 or i >= axis_len:
            raise IndexError(f"Index {idx} out of bounds for axis with size {axis_len}")
        if axis_len == 1 and i == 0:
            return None
        out = np.array([i], dtype=np.int64)
        out.setflags(write=False)
        return out

    if isinstance(idx, (str, bytes)):
        if axis_names_fn is None:
            raise IndexError("String label indexing requires BackedAnnData axis names")
        return _resolve_label_indexer(idx, axis_names_fn(), axis_len)

    # Check pandas Series / Index without importing pandas eagerly unless needed
    cls_mod = type(idx).__module__
    if cls_mod.startswith("pandas"):
        import pandas as pd

        if isinstance(idx, pd.Series):
            if idx.dtype == bool or idx.dtype == np.bool_:
                if len(idx) != axis_len:
                    raise IndexError(
                        f"Boolean Series index has length {len(idx)}; expected {axis_len}"
                    )
                if axis_names_fn is not None:
                    ax_names = axis_names_fn()
                    if not idx.index.equals(ax_names):
                        if ax_names.is_unique and idx.index.is_unique:
                            reindexed = idx.reindex(ax_names)
                            if reindexed.isna().any():
                                raise IndexError("Boolean Series index labels do not match axis names")
                            idx = reindexed
                        else:
                            raise IndexError("Boolean Series index labels do not match axis names")
                return _normalize_1d_indexer(idx.to_numpy(dtype=np.bool_), axis_len)
            idx = idx.to_numpy()
        elif isinstance(idx, pd.Index):
            if idx.dtype == bool or idx.dtype == np.bool_:
                return _normalize_1d_indexer(idx.to_numpy(dtype=np.bool_), axis_len)
            if idx.dtype.kind in ("i", "u"):
                return _normalize_1d_indexer(idx.to_numpy(dtype=np.int64), axis_len)
            if len(idx) == 0:
                if axis_len == 0:
                    return None
                empty = np.zeros(0, dtype=np.int64)
                empty.setflags(write=False)
                return empty
            if axis_names_fn is None:
                raise IndexError("String Index selection requires BackedAnnData axis names")
            return _resolve_label_indexer(idx, axis_names_fn(), axis_len)

    if isinstance(idx, Sequence) and len(idx) == 0:
        if axis_len == 0:
            return None
        empty = np.zeros(0, dtype=np.int64)
        empty.setflags(write=False)
        return empty

    arr = np.asarray(idx)
    if arr.ndim == 1 and len(arr) == 0:
        if axis_len == 0:
            return None
        empty = np.zeros(0, dtype=np.int64)
        empty.setflags(write=False)
        return empty

    if arr.dtype == np.bool_ or arr.dtype.kind in ("i", "u"):
        return _normalize_1d_indexer(arr, axis_len)

    if arr.dtype.kind in ("U", "S", "O"):
        if arr.ndim != 1:
            raise IndexError(f"Index array must be 1D, got shape {arr.shape}")
        if arr.dtype.kind == "O" and len(arr) > 0:
            if all(isinstance(x, (bool, np.bool_)) for x in arr):
                return _normalize_1d_indexer(arr.astype(np.bool_), axis_len)
            if all(isinstance(x, (int, np.integer)) and not isinstance(x, (bool, np.bool_)) for x in arr):
                return _normalize_1d_indexer(arr.astype(np.int64), axis_len)
        if axis_names_fn is None:
            raise IndexError("String label indexing requires BackedAnnData axis names")
        return _resolve_label_indexer(arr, axis_names_fn(), axis_len)

    raise IndexError(f"Unsupported index dtype {arr.dtype!r}; expected slice, integer, boolean mask, or label")


def _as_backed_fancy_array_or_none(k: Any) -> np.ndarray | None:
    """Convert non-slice, non-scalar indexers to an `np.ndarray` for 2D outer / 1D pointwise detection."""
    if isinstance(k, slice) or _is_int_scalar(k):
        return None
    if type(k).__module__.startswith("pandas"):
        import pandas as pd

        if isinstance(k, (pd.Series, pd.Index)):
            k = k.to_numpy()
    if isinstance(k, (list, tuple)) and len(k) == 0:
        return np.empty(0, dtype=np.int64)
    arr = np.asarray(k)
    if arr.dtype.kind == "O" and arr.size > 0:
        if all(isinstance(x, (bool, np.bool_)) for x in arr.flat):
            return arr.astype(np.bool_)
        if all(_is_int_scalar(x) for x in arr.flat):
            return arr.astype(np.int64)
    return arr


# ---------------------------------------------------------------------------
# Selective DataFrame Column Reader (`obs_cols`)
# ---------------------------------------------------------------------------


def _read_dataframe_subset(df_grp: Any, obs_cols: Sequence[str], fallback_len: int) -> Any:
    """Read only `_index` + requested `obs_cols` from an HDF5 or Zarr AnnData dataframe group."""
    import pandas as pd

    from ._io import _ensure_anndata_support

    _ensure_anndata_support()
    import anndata as ad

    req_cols = [str(c) for c in obs_cols]
    if not hasattr(df_grp, "keys"):
        df_full = ad.io.read_elem(df_grp)
        missing = [c for c in req_cols if c not in df_full.columns]
        if missing:
            raise KeyError(f"obs_cols {missing!r} not found in obs (available: {list(df_full.columns)!r})")
        return df_full.loc[:, req_cols].copy()

    idx_key = str(df_grp.attrs.get("_index", "_index"))
    grp_keys = set(str(k) for k in df_grp.keys())
    raw_order = df_grp.attrs.get("column-order", None)
    avail = [str(c) for c in raw_order] if raw_order is not None else [k for k in grp_keys if k != idx_key]
    avail_set = set(avail) | (grp_keys - {idx_key})

    missing = [c for c in req_cols if c not in avail_set or c not in grp_keys]
    if missing:
        raise KeyError(f"obs_cols {missing!r} not found in obs (available: {avail!r})")

    if idx_key in grp_keys:
        idx_vals = ad.io.read_elem(df_grp[idx_key])
        idx = pd.Index(idx_vals)
        if idx_key != "_index":
            idx.name = idx_key
    else:
        idx = pd.Index([str(i) for i in range(fallback_len)])

    cols_data: dict[str, Any] = {}
    for col_name in req_cols:
        cols_data[col_name] = ad.io.read_elem(df_grp[col_name])
    return pd.DataFrame(cols_data, index=idx)


# ---------------------------------------------------------------------------
# Standalone `.sscm` Directory Inspection, `mmap`, & Selective Row Reader
# ---------------------------------------------------------------------------


def _is_sscm_dir(path: Path) -> bool:
    return path.is_dir() and (path / "data.bin").is_file() and (path / "aux.bin").is_file()


def _inspect_sscm_dir_meta(path: Path) -> tuple[tuple[int, int], np.dtype, bool, bool]:
    """Read ONLY 64B `aux.bin` header + optional `meta.json` (`0` bytes of `data.bin` touched!).

    Returns `(base_shape, dtype, transposed, has_pipeline)`.
    """
    aux_fn = path / "aux.bin"
    data_fn = path / "data.bin"
    if not aux_fn.is_file() or not data_fn.is_file():
        raise FileNotFoundError(f"Expected SSCM store directory with data.bin and aux.bin at {path}")

    with open(aux_fn, "rb") as fa:
        hdr = fa.read(HEADER_BYTES)
    if len(hdr) < HEADER_BYTES or hdr[:8] != b"SSCMAUX\x01":
        raise CorruptFormatError(f"Invalid SSCMAUX\\x01 header in {aux_fn}")

    n_rows, n_cols = struct.unpack_from("<QQ", hdr, 16)
    base_shape = (int(n_rows), int(n_cols))
    dt = np.dtype("uint32")
    transposed = False
    meta_fn = path / "meta.json"
    if meta_fn.is_file():
        meta = json.loads(meta_fn.read_text(encoding="utf-8"))
        dt = np.dtype(str(meta.get("dtype", "uint32")))
        transposed = bool(meta.get("transposed", False))
    has_pipe = (path / "pipeline.zarr").is_dir()
    return base_shape, dt, transposed, has_pipe


def _open_sscm_dir_mmap_store(
    path: Path,
    *,
    verify_checksum: bool = True,
    validate: bool = False,
) -> tuple[mmap.mmap | None, Store]:
    """Open `path / 'data.bin'` via zero-copy read-only `mmap` when 64B tail-padded, else `load_store`."""
    data_fn = path / "data.bin"
    aux_fn = path / "aux.bin"
    if not data_fn.is_file() or not aux_fn.is_file():
        raise FileNotFoundError(f"Expected SSCM store directory with data.bin and aux.bin at {path}")

    with open(data_fn, "rb") as fd_probe:
        dhdr = fd_probe.read(HEADER_BYTES)
    if len(dhdr) < HEADER_BYTES or dhdr[:8] != b"SSCMDAT\x01":
        raise CorruptFormatError(f"Invalid SSCMDAT\\x01 header in {data_fn}")
    payload_bytes = int(struct.unpack_from("<Q", dhdr, 40)[0])
    d_logical = HEADER_BYTES + payload_bytes
    d_file_size = data_fn.stat().st_size
    if d_file_size < d_logical:
        raise CorruptFormatError(f"Truncated data.bin in {path} ({d_file_size} < {d_logical})")

    a_size = aux_fn.stat().st_size
    if a_size < HEADER_BYTES:
        raise CorruptFormatError(f"Truncated aux.bin in {path}")
    aux_arr = np.empty(a_size + PAD_BYTES, dtype=np.uint8)
    aux_arr[a_size:] = 0
    with open(aux_fn, "rb") as fa:
        aux_mv = memoryview(aux_arr)[:a_size]
        pos = 0
        while pos < a_size:
            got = fa.readinto(aux_mv[pos:])
            if not got:
                raise OSError("Unexpected EOF reading aux.bin")
            pos += got
    a_pay = int(struct.unpack_from("<Q", aux_arr[:HEADER_BYTES], 40)[0])
    a_logical = HEADER_BYTES + a_pay

    if d_file_size >= d_logical + PAD_BYTES:
        fd = os.open(str(data_fn), os.O_RDONLY)
        try:
            mm = mmap.mmap(fd, d_logical + PAD_BYTES, access=mmap.ACCESS_READ)
        finally:
            os.close(fd)
        try:
            st = Store(
                mm,
                aux_arr,
                data_logical_len=d_logical,
                aux_logical_len=a_logical,
                verify_checksum=verify_checksum,
                validate=validate,
            )
            st._mmap_path = path
            st._mmap_handles.append(mm)
            return mm, st
        except BaseException:
            mm.close()
            raise

    st_ram = load_store(path, verify_checksum=verify_checksum, validate=validate)
    return None, st_ram


def _read_sscm_dir_elem(
    path: Path,
    *,
    verify_checksum: bool = True,
    validate: bool = False,
) -> SSCMMatrix:
    """Read a standalone `.sscm` directory into an in-memory `SSCMMatrix`."""
    from ._io import _matrix_from_pipeline_group

    _, dt, transposed, has_pipe = _inspect_sscm_dir_meta(path)
    st = load_store(path, verify_checksum=verify_checksum, validate=validate)
    if not has_pipe:
        return _matrix_from_pipeline_group(st, None, dt=dt, transposed=transposed)

    import zarr

    p_grp = zarr.open_group(str(path / "pipeline.zarr"), mode="r")
    return _matrix_from_pipeline_group(st, p_grp, dt=dt, transposed=transposed)


def _pread_file_spans(path: Path, spans: Sequence[tuple[int, int]]) -> list[np.ndarray]:
    out = [np.empty(int(hi) - int(lo), dtype=np.uint8) for lo, hi in spans]
    if not spans:
        return out
    with open(path, "rb") as fh:
        for buf, (lo, hi) in zip(out, spans, strict=True):
            need = int(hi) - int(lo)
            if need <= 0:
                continue
            fh.seek(int(lo))
            mv = memoryview(buf)
            pos = 0
            while pos < need:
                got = fh.readinto(mv[pos:])
                if not got:
                    raise OSError(f"Unexpected EOF reading {path} at {int(lo) + pos}")
                pos += got
    return out


def _read_sscm_dir_rows(
    path: Path,
    rows: slice | np.ndarray | Sequence[int],
    *,
    max_gap_bytes: int = 65536,
    verify_checksum: bool = True,
    validate: bool = False,
) -> SSCMMatrix:
    """Selectively read `rows` from a standalone `.sscm` directory without loading untouched `data.bin` spans."""
    from ._io import _read_exact_from_handle, _read_rows_from_backend

    _, dt, transposed, has_pipe = _inspect_sscm_dir_meta(path)
    if transposed:
        return _read_sscm_dir_elem(path, verify_checksum=verify_checksum, validate=validate)[rows]

    aux_fn = path / "aux.bin"
    data_fn = path / "data.bin"
    ck_aux: tuple[str, str, int, int] | None = None
    try:
        st_aux = aux_fn.stat()
        ck_aux = ("sscm_dir", str(aux_fn.resolve()), int(st_aux.st_mtime_ns) ^ int(st_aux.st_size), int(st_aux.st_size))
    except OSError:
        ck_aux = None

    def _read_contig(start_off: int, end_off: int, dst: np.ndarray) -> None:
        with open(data_fn, "rb") as fh:
            _read_exact_from_handle(fh, start_off, memoryview(dst)[: end_off - start_off])

    def _open_pipe_grp() -> Any:
        if not has_pipe:
            return None
        import zarr

        return zarr.open_group(str(path / "pipeline.zarr"), mode="r")

    mat = _read_rows_from_backend(
        rows,
        ck_aux=ck_aux,
        load_aux_fn=aux_fn.read_bytes,
        read_contig_fn=_read_contig,
        read_spans_fn=lambda spans: _pread_file_spans(data_fn, spans),
        full_read_fn=lambda: _read_sscm_dir_elem(path, verify_checksum=verify_checksum, validate=validate),
        dt=dt,
        p_grp_fn=_open_pipe_grp,
        max_gap_bytes=max_gap_bytes,
    )
    if validate:
        mat.store.validate()
    return mat


# ---------------------------------------------------------------------------
# Backing Spec & Chunked CSR Reader for On-Disk CSR / CSC / Dense Matrices
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class _MatrixBackendSpec:
    kind: str  # "h5", "zarr", "sscm_dir", "group"
    path: Path | None
    elem_path: str
    group: Any | None
    encoding: str  # "sscm_matrix", "csr_matrix", "csc_matrix", "dense"
    base_shape: tuple[int, int]
    dtype: np.dtype
    base_transposed: bool = False


def _inspect_group_matrix_meta(
    obj: Any,
    *,
    kind: str,
    path: Path | None,
    elem_path: str,
    keep_group: bool = False,
) -> _MatrixBackendSpec:
    """Inspect only HDF5/Zarr object attributes (`0` dataset payload bytes read!)."""
    enc = str(obj.attrs.get("encoding-type", ""))
    grp_ref = obj if keep_group else None
    if enc == ENCODING_TYPE or (not enc and hasattr(obj, "keys") and "data" in obj and "aux" in obj):
        bt = bool(obj.attrs.get("transposed", False))
        raw_shape = obj.attrs.get("shape", None)
        if raw_shape is not None:
            s0, s1 = int(raw_shape[0]), int(raw_shape[1])
            bshape = (s1, s0) if bt else (s0, s1)
        else:
            hdr = bytes(np.asarray(obj["aux"][:HEADER_BYTES], dtype=np.uint8))
            nr, nc = struct.unpack_from("<QQ", hdr, 16)
            bshape = (int(nr), int(nc))
        dt = np.dtype(str(obj.attrs.get("dtype", "uint32")))
        return _MatrixBackendSpec(
            kind=kind,
            path=path,
            elem_path=elem_path,
            group=grp_ref,
            encoding=ENCODING_TYPE,
            base_shape=bshape,
            dtype=dt,
            base_transposed=bt,
        )

    if enc in ("csr_matrix", "csr"):
        sh = tuple(int(d) for d in obj.attrs["shape"])
        dt = np.dtype(obj["data"].dtype)
        return _MatrixBackendSpec(
            kind=kind,
            path=path,
            elem_path=elem_path,
            group=grp_ref,
            encoding="csr_matrix",
            base_shape=(sh[0], sh[1]),
            dtype=dt,
        )

    if enc in ("csc_matrix", "csc"):
        sh = tuple(int(d) for d in obj.attrs["shape"])
        dt = np.dtype(obj["data"].dtype)
        return _MatrixBackendSpec(
            kind=kind,
            path=path,
            elem_path=elem_path,
            group=grp_ref,
            encoding="csc_matrix",
            base_shape=(sh[0], sh[1]),
            dtype=dt,
        )

    if hasattr(obj, "shape") and hasattr(obj, "dtype"):
        sh = tuple(int(d) for d in obj.shape)
        if len(sh) != 2:
            raise ValueError(f"Expected 2D matrix dataset at {elem_path!r}, got shape {sh}")
        dt = np.dtype(obj.dtype)
        return _MatrixBackendSpec(
            kind=kind,
            path=path,
            elem_path=elem_path,
            group=grp_ref,
            encoding="dense",
            base_shape=(sh[0], sh[1]),
            dtype=dt,
        )

    raise ValueError(f"Unsupported matrix encoding {enc!r} at {elem_path or '/'}")


def _slice_csr_cols(csr: sp.spmatrix | sp.sparray, col_idx: np.ndarray | None, n_base_cols: int) -> sp.csr_array:
    if col_idx is None and isinstance(csr, sp.csr_array):
        return csr
    c = sp.csr_array(csr)
    if col_idx is None:
        return c
    if len(col_idx) == 0:
        return sp.csr_array((c.shape[0], 0), dtype=c.dtype)
    u_cols = np.unique(col_idx)
    if len(u_cols) == len(col_idx):
        col_map = np.full(n_base_cols, -1, dtype=np.int32)
        col_map[col_idx] = np.arange(len(col_idx), dtype=np.int32)
        ip = np.asarray(c.indptr, dtype=np.int64)
        used = int(ip[-1])
        idx = c.indices[:used]
        dat = c.data[:used]
        mapped = col_map[idx]
        keep = mapped >= 0
        cs = np.empty(used + 1, dtype=np.int64)
        cs[0] = 0
        if used > 0:
            np.cumsum(keep, dtype=np.int64, out=cs[1:])
        new_ip = cs[ip - int(ip[0])]
        return sp.csr_array((dat[keep], mapped[keep], new_ip), shape=(c.shape[0], len(col_idx)))
    return sp.csr_array(sp.csr_matrix(c)[:, col_idx])


def _read_csr_group_rows(
    grp: Any,
    ip_cached: np.ndarray | None,
    row_sel: slice | np.ndarray,
    n_rows: int,
    n_cols: int,
    dtype: np.dtype,
    *,
    max_gap_elems: int = 8192,
) -> sp.csr_array:
    idx_ds = grp["indices"]
    dat_ds = grp["data"]

    if isinstance(row_sel, slice) and (row_sel.step is None or int(row_sel.step) == 1):
        r0, r1, _ = row_sel.indices(n_rows)
        r1 = max(r0, r1)
        if r1 == r0:
            return sp.csr_array((0, n_cols), dtype=dtype)
        ip_sl = (
            ip_cached[r0 : r1 + 1]
            if ip_cached is not None
            else np.asarray(grp["indptr"][r0 : r1 + 1], dtype=np.int64)
        )
        p0, p1 = int(ip_sl[0]), int(ip_sl[-1])
        sub_ip64 = ip_sl - p0
        sub_idx = np.asarray(idx_ds[p0:p1])
        sub_dat = np.asarray(dat_ds[p0:p1])
        sub_ip = (
            sub_ip64.astype(np.int32)
            if (p1 - p0 <= 0x7FFFFFFF and sub_idx.dtype == np.int32)
            else sub_ip64
        )
        return sp.csr_array((sub_dat, sub_idx, sub_ip), shape=(r1 - r0, n_cols), copy=False)

    r_arr = _normalize_1d_indexer(row_sel, n_rows)
    if r_arr is None:
        return _read_csr_group_rows(grp, ip_cached, slice(0, n_rows), n_rows, n_cols, dtype)
    m_out = len(r_arr)
    if m_out == 0:
        return sp.csr_array((0, n_cols), dtype=dtype)

    ip = ip_cached if ip_cached is not None else np.asarray(grp["indptr"][:], dtype=np.int64)
    starts = ip[r_arr]
    ends = ip[r_arr + 1]
    rlens = ends - starts
    out_ip = np.empty(m_out + 1, dtype=np.int64)
    out_ip[0] = 0
    np.cumsum(rlens, dtype=np.int64, out=out_ip[1:])
    tot_nnz = int(out_ip[-1])
    if tot_nnz == 0:
        return sp.csr_array((m_out, n_cols), dtype=dtype)

    ne_pos = np.flatnonzero(rlens > 0)
    u_rows, inv = np.unique(r_arr[ne_pos], return_inverse=True)
    u_s = ip[u_rows]
    u_e = ip[u_rows + 1]

    spans: list[tuple[int, int, int, int]] = []
    cur_lo, cur_hi, u_lo = int(u_s[0]), int(u_e[0]), 0
    for ui in range(1, len(u_rows)):
        s_i, e_i = int(u_s[ui]), int(u_e[ui])
        if s_i - cur_hi <= max_gap_elems and (e_i - cur_lo) <= (4 << 20):
            cur_hi = e_i
        else:
            spans.append((cur_lo, cur_hi, u_lo, ui))
            cur_lo, cur_hi, u_lo = s_i, e_i, ui
    spans.append((cur_lo, cur_hi, u_lo, len(u_rows)))

    out_idx = np.empty(tot_nnz, dtype=idx_ds.dtype)
    out_dat = np.empty(tot_nnz, dtype=dat_ds.dtype)
    u_slices: list[tuple[np.ndarray, np.ndarray]] = [(out_idx[:0], out_dat[:0])] * len(u_rows)
    for slo, shi, ulo, uhi in spans:
        blk_idx = np.asarray(idx_ds[slo:shi])
        blk_dat = np.asarray(dat_ds[slo:shi])
        for ui in range(ulo, uhi):
            a = int(u_s[ui]) - slo
            b = int(u_e[ui]) - slo
            u_slices[ui] = (blk_idx[a:b], blk_dat[a:b])

    for k_pos, out_i in enumerate(ne_pos):
        d0, d1 = int(out_ip[out_i]), int(out_ip[out_i + 1])
        si_arr, sd_arr = u_slices[int(inv[k_pos])]
        out_idx[d0:d1] = si_arr
        out_dat[d0:d1] = sd_arr

    return sp.csr_array((out_dat, out_idx, out_ip), shape=(m_out, n_cols))


def _read_dense_ds_rows(
    ds: Any,
    row_sel: slice | np.ndarray,
    n_rows: int,
    n_cols: int,
    col_idx: np.ndarray | None,
    dtype: np.dtype,
) -> sp.csr_array:
    if isinstance(row_sel, slice) and (row_sel.step is None or int(row_sel.step) == 1):
        r0, r1, _ = row_sel.indices(n_rows)
        r1 = max(r0, r1)
        if r1 == r0:
            out_c = n_cols if col_idx is None else len(col_idx)
            return sp.csr_array((0, out_c), dtype=dtype)
        blk = np.asarray(ds[r0:r1])
        if col_idx is not None:
            blk = blk[:, col_idx]
        return sp.csr_array(blk)

    r_arr = _normalize_1d_indexer(row_sel, n_rows)
    if r_arr is None:
        return _read_dense_ds_rows(ds, slice(0, n_rows), n_rows, n_cols, col_idx, dtype)
    m_out = len(r_arr)
    out_c = n_cols if col_idx is None else len(col_idx)
    if m_out == 0 or out_c == 0:
        return sp.csr_array((m_out, out_c), dtype=dtype)

    u_rows, inv = np.unique(r_arr, return_inverse=True)
    spans: list[tuple[int, int, int, int]] = []
    cur_lo, cur_hi, u_lo = int(u_rows[0]), int(u_rows[0]) + 1, 0
    for ui in range(1, len(u_rows)):
        ri = int(u_rows[ui])
        if ri - cur_hi <= 64 and (ri + 1 - cur_lo) <= 4096:
            cur_hi = ri + 1
        else:
            spans.append((cur_lo, cur_hi, u_lo, ui))
            cur_lo, cur_hi, u_lo = ri, ri + 1, ui
    spans.append((cur_lo, cur_hi, u_lo, len(u_rows)))

    u_buf = np.empty((len(u_rows), out_c), dtype=dtype)
    for slo, shi, ulo, uhi in spans:
        blk = np.asarray(ds[slo:shi])
        sub = blk[u_rows[ulo:uhi] - slo]
        u_buf[ulo:uhi] = sub if col_idx is None else sub[:, col_idx]
    return sp.csr_array(u_buf[inv])


class _BackedCSRChunkIterable:
    """Repeatable `O(1 chunk)` CSR slice iterable over a `BackedSSCMMatrix` with CSR/CSC/dense backend."""

    def __init__(self, view: BackedSSCMMatrix, chunk_rows: int = 32768, *, reuse_buffers: bool = False) -> None:
        self._view = view
        self._chunk_rows = max(1, int(chunk_rows))
        self._reuse_buffers = bool(reuse_buffers)

    def __iter__(self) -> Iterator[sp.csr_array]:
        self._view._check_open()
        spec = self._view._spec
        eff_T = bool(spec.base_transposed) ^ bool(self._view._T)
        R_out, C_out = self._view.shape
        if R_out == 0 or C_out == 0:
            yield sp.csr_array((R_out, C_out), dtype=spec.dtype)
            return

        if eff_T:
            for r0 in range(0, R_out, self._chunk_rows):
                r1 = min(r0 + self._chunk_rows, R_out)
                sub_v = self._view.slice_rect(slice(r0, r1), slice(None))
                yield from _iter_untransposed_non_sscm_as_transposed(sub_v)
            return

        base_r, base_c = spec.base_shape
        r_idx = self._view._row_idx
        c_idx = self._view._col_idx

        def _yield_from_obj(obj: Any) -> Iterator[sp.csr_array]:
            enc = spec.encoding
            if enc == "csr_matrix":
                ip_cache = None if r_idx is None else np.asarray(obj["indptr"][:], dtype=np.int64)
                idx_ds = obj["indices"]
                dat_ds = obj["data"]
                can_direct = (
                    self._reuse_buffers
                    and r_idx is None
                    and c_idx is None
                    and hasattr(idx_ds, "read_direct")
                    and hasattr(dat_ds, "read_direct")
                )
                idx_buf: np.ndarray | None = None
                dat_buf: np.ndarray | None = None
                for r0 in range(0, R_out, self._chunk_rows):
                    r1 = min(r0 + self._chunk_rows, R_out)
                    if can_direct:
                        ip_sl = np.asarray(obj["indptr"][r0 : r1 + 1], dtype=np.int64)
                        p0, p1 = int(ip_sl[0]), int(ip_sl[-1])
                        nnz_c = p1 - p0
                        if nnz_c > 0:
                            if idx_buf is None or len(idx_buf) < nnz_c:
                                cap = max(nnz_c, int(nnz_c * 1.125) + 4096)
                                idx_buf = np.empty(cap, dtype=idx_ds.dtype)
                                dat_buf = np.empty(cap, dtype=dat_ds.dtype)
                            assert dat_buf is not None
                            idx_ds.read_direct(idx_buf, np.s_[p0:p1], np.s_[:nnz_c])
                            dat_ds.read_direct(dat_buf, np.s_[p0:p1], np.s_[:nnz_c])
                            sub_idx = idx_buf[:nnz_c]
                            sub_dat = dat_buf[:nnz_c]
                        else:
                            sub_idx = np.empty(0, dtype=idx_ds.dtype)
                            sub_dat = np.empty(0, dtype=dat_ds.dtype)
                        sub_ip64 = ip_sl - p0
                        sub_ip = (
                            sub_ip64.astype(np.int32)
                            if (nnz_c <= 0x7FFFFFFF and sub_idx.dtype == np.int32)
                            else sub_ip64
                        )
                        out_c = sp.csr_array((sub_dat, sub_idx, sub_ip), shape=(r1 - r0, base_c), copy=False)
                        del ip_sl, sub_ip64, sub_ip, sub_idx, sub_dat
                    else:
                        sel = slice(r0, r1) if r_idx is None else r_idx[r0:r1]
                        raw_csr = _read_csr_group_rows(obj, ip_cache, sel, base_r, base_c, spec.dtype)
                        out_c = _slice_csr_cols(raw_csr, c_idx, base_c)
                        del raw_csr
                    try:
                        yield out_c
                    finally:
                        del out_c
            elif enc == "dense":
                for r0 in range(0, R_out, self._chunk_rows):
                    r1 = min(r0 + self._chunk_rows, R_out)
                    sel = slice(r0, r1) if r_idx is None else r_idx[r0:r1]
                    out_c = _read_dense_ds_rows(obj, sel, base_r, base_c, c_idx, spec.dtype)
                    try:
                        yield out_c
                    finally:
                        del out_c
            elif enc == "csc_matrix":
                sd: Any = None
                if c_idx is None or len(c_idx) * 4 >= base_c:
                    try:
                        import anndata as ad

                        sd = ad.io.sparse_dataset(obj)
                    except ImportError:
                        sd = None

                if sd is not None:
                    for r0 in range(0, R_out, self._chunk_rows):
                        r1 = min(r0 + self._chunk_rows, R_out)
                        if r_idx is None:
                            sub_csc = sd[r0:r1]
                            csr_c = sp.csr_array(sub_csc)
                            del sub_csc
                        else:
                            sub_r = r_idx[r0:r1]
                            u_r, inv_r = np.unique(sub_r, return_inverse=True)
                            csr_u = sp.csr_matrix(sd[u_r])
                            csr_c = sp.csr_array(csr_u[inv_r])
                            del csr_u
                        out_c = _slice_csr_cols(csr_c, c_idx, base_c)
                        del csr_c
                        try:
                            yield out_c
                        finally:
                            del out_c
                else:
                    # Pure h5py/zarr + SciPy fallback (zero `anndata` or `pandas` dependency!)
                    col_sel: slice | np.ndarray = slice(0, base_c) if c_idx is None else c_idx
                    csc_as_csr_t = _read_csr_group_rows(obj, None, col_sel, base_c, base_r, spec.dtype)
                    csr_all = sp.csr_matrix(csc_as_csr_t.T)
                    del csc_as_csr_t
                    for r0 in range(0, R_out, self._chunk_rows):
                        r1 = min(r0 + self._chunk_rows, R_out)
                        sel_r = slice(r0, r1) if r_idx is None else r_idx[r0:r1]
                        out_c = sp.csr_array(csr_all[sel_r])
                        try:
                            yield out_c
                        finally:
                            del out_c
                    del csr_all
            else:
                raise ValueError(f"Unexpected encoding {enc!r}")

        if spec.kind == "group":
            yield from _yield_from_obj(spec.group)
        elif spec.kind == "h5":
            import h5py

            assert spec.path is not None
            with h5py.File(spec.path, "r") as f:
                target = f[spec.elem_path] if spec.elem_path else f
                yield from _yield_from_obj(target)
        elif spec.kind == "zarr":
            import zarr

            assert spec.path is not None
            root = zarr.open_group(str(spec.path), mode="r")
            target = root[spec.elem_path] if spec.elem_path else root
            yield from _yield_from_obj(target)
        else:
            raise ValueError(f"Unsupported backend kind {spec.kind!r}")


def _iter_untransposed_non_sscm_as_transposed(sub_v: BackedSSCMMatrix) -> Iterator[sp.csr_array]:
    un_t = sub_v.T
    chunks = list(_BackedCSRChunkIterable(un_t, chunk_rows=32768))
    full_un_t = chunks[0] if len(chunks) == 1 else sp.vstack(chunks, format="csr")
    yield sp.csr_array(full_un_t.T)


# ---------------------------------------------------------------------------
# Public `BackedSSCMMatrix`
# ---------------------------------------------------------------------------


class _OpenMmapDescriptor:
    """Hybrid class/instance method for `BackedSSCMMatrix.open_mmap(path, ...)` and `bmat.open_mmap(...)`."""

    def __get__(self, instance: BackedSSCMMatrix | None, owner: type[BackedSSCMMatrix]) -> Any:
        if instance is None:
            def open_mmap(
                path: str | os.PathLike[str],
                *,
                verify_checksum: bool = True,
                validate: bool = False,
            ) -> SSCMMatrix:
                """Open a standalone `.sscm` store directory as a zero-copy `mmap`-backed `SSCMMatrix`."""
                p = Path(path)
                if not p.exists():
                    raise FileNotFoundError(f"No such file or directory: {p}")
                if not _is_sscm_dir(p):
                    raise ValueError(f"open_mmap() requires a standalone local '.sscm' store directory, got {p}")
                bmat = owner._from_path_or_group(p, verify_checksum=verify_checksum, validate=validate)
                return bmat._open_mmap_instance(verify_checksum=verify_checksum, validate=validate)

            return open_mmap

        def open_mmap(
            *,
            verify_checksum: bool = True,
            validate: bool = False,
        ) -> SSCMMatrix:
            """Open a zero-copy `mmap`-backed `SSCMMatrix` view on this local `.sscm` store directory."""
            return instance._open_mmap_instance(verify_checksum=verify_checksum, validate=validate)

        return open_mmap


class BackedSSCMMatrix:
    """Lazy on-disk matrix view supporting zero-I/O 2D/chained indexing, `.to_memory()`, and `sscm.write`."""

    is_backed: bool = True
    open_mmap = _OpenMmapDescriptor()

    def __init__(
        self,
        spec: _MatrixBackendSpec,
        *,
        row_idx: np.ndarray | None = None,
        col_idx: np.ndarray | None = None,
        transposed: bool = False,
        mmap_cache: list[Any] | None = None,
        verify_checksum: bool = True,
        validate: bool = False,
    ) -> None:
        if isinstance(spec, (str, bytes, os.PathLike)) or not isinstance(spec, _MatrixBackendSpec):
            raise TypeError(
                "Do not instantiate BackedSSCMMatrix directly from a path; "
                "use sscm.read(path, backed=True) or BackedSSCMMatrix.open_mmap(path)."
            )
        self._spec = spec
        self._row_idx = row_idx
        self._col_idx = col_idx
        self._T = bool(transposed)
        self._mmap_cache: list[Any] = [] if mmap_cache is None else mmap_cache
        self._verify_checksum = bool(verify_checksum)
        self._validate = bool(validate)
        self._closed: bool = False

    @classmethod
    def _from_path_or_group(
        cls,
        src: Any,
        *,
        elem_path: str = "",
        verify_checksum: bool = True,
        validate: bool = False,
    ) -> BackedSSCMMatrix:
        from ._io import _is_zarr_group

        if isinstance(src, (str, os.PathLike)):
            p = Path(src)
            if _is_sscm_dir(p):
                bshape, dt, bt, _ = _inspect_sscm_dir_meta(p)
                spec = _MatrixBackendSpec(
                    kind="sscm_dir",
                    path=p,
                    elem_path="",
                    group=None,
                    encoding=ENCODING_TYPE,
                    base_shape=bshape,
                    dtype=dt,
                    base_transposed=bt,
                )
                return cls(spec, transposed=bt, verify_checksum=verify_checksum, validate=validate)
            if p.suffix == ".zarr" or (p.is_dir() and ((p / "zarr.json").exists() or (p / ".zgroup").exists())):
                import zarr

                root = zarr.open_group(str(p), mode="r")
                if elem_path and elem_path not in root:
                    raise KeyError(f"Matrix element {elem_path!r} not found in {p}")
                target = root[elem_path] if elem_path else root
                spec = _inspect_group_matrix_meta(target, kind="zarr", path=p, elem_path=elem_path)
                return cls(spec, transposed=spec.base_transposed, verify_checksum=verify_checksum, validate=validate)

            import h5py

            with h5py.File(p, "r") as f:
                if elem_path and elem_path not in f:
                    raise KeyError(f"Matrix element {elem_path!r} not found in {p}")
                target = f[elem_path] if elem_path else f
                spec = _inspect_group_matrix_meta(target, kind="h5", path=p, elem_path=elem_path)
                return cls(spec, transposed=spec.base_transposed, verify_checksum=verify_checksum, validate=validate)

        _ = _is_zarr_group
        if elem_path and hasattr(src, "__contains__") and elem_path not in src:
            raise KeyError(f"Matrix element {elem_path!r} not found in open group")
        target = src[elem_path] if elem_path else src
        spec = _inspect_group_matrix_meta(target, kind="group", path=None, elem_path="", keep_group=True)
        return cls(spec, transposed=spec.base_transposed, verify_checksum=verify_checksum, validate=validate)

    @property
    def closed(self) -> bool:
        return self._closed

    def _check_open(self) -> None:
        if self._closed:
            raise ValueError("Operation on closed BackedSSCMMatrix")

    def close(self) -> None:
        """Close any cached `mmap`-backed `Store` handles owned by this view (idempotent)."""
        if self._closed:
            return
        self._closed = True
        entries = list(self._mmap_cache)
        self._mmap_cache.clear()
        for entry in entries:
            st = entry[1] if isinstance(entry, tuple) else entry
            if isinstance(st, Store):
                st.close()

    def __enter__(self) -> BackedSSCMMatrix:
        self._check_open()
        return self

    def __exit__(self, exc_type: Any, exc_val: Any, exc_tb: Any) -> None:
        self.close()

    @property
    def _base_rows(self) -> int:
        return self._spec.base_shape[0] if self._row_idx is None else int(len(self._row_idx))

    @property
    def _base_cols(self) -> int:
        return self._spec.base_shape[1] if self._col_idx is None else int(len(self._col_idx))

    @property
    def shape(self) -> tuple[int, int]:
        r, c = self._base_rows, self._base_cols
        return (c, r) if self._T else (r, c)

    @property
    def ndim(self) -> int:
        return 2

    @property
    def size(self) -> int:
        r, c = self.shape
        return r * c

    @property
    def dtype(self) -> np.dtype:
        return self._spec.dtype

    @property
    def is_view(self) -> bool:
        return self._row_idx is not None or self._col_idx is not None or (self._T != self._spec.base_transposed)

    @property
    def is_transposed(self) -> bool:
        return self._T

    @property
    def has_index_view(self) -> bool:
        return self._row_idx is not None or self._col_idx is not None

    @property
    def can_mmap(self) -> bool:
        return self._spec.kind == "sscm_dir" and self._spec.path is not None

    def slice_rect(self, rows: Any, cols: Any) -> BackedSSCMMatrix:
        """Explicit rectangular 2D subselection returning a `BackedSSCMMatrix` view with zero payload I/O."""
        self._check_open()
        R, C = self.shape
        a0 = _as_backed_fancy_array_or_none(rows)
        if a0 is not None and a0.ndim == 2 and a0.dtype != np.bool_ and a0.shape[1] == 1:
            rows = a0[:, 0]
        a1 = _as_backed_fancy_array_or_none(cols)
        if a1 is not None and a1.ndim == 2 and a1.dtype != np.bool_ and a1.shape[0] == 1:
            cols = a1[0, :]

        norm0 = _normalize_backed_1d_indexer(rows, R)
        norm1 = _normalize_backed_1d_indexer(cols, C)
        if norm0 is None and norm1 is None:
            return self

        r_sub, c_sub = (norm1, norm0) if self._T else (norm0, norm1)
        new_ridx = _compose_idx(self._row_idx, r_sub, self._spec.base_shape[0])
        new_cidx = _compose_idx(self._col_idx, c_sub, self._spec.base_shape[1])
        return BackedSSCMMatrix(
            self._spec,
            row_idx=new_ridx,
            col_idx=new_cidx,
            transposed=self._T,
            mmap_cache=self._mmap_cache,
            verify_checksum=self._verify_checksum,
            validate=self._validate,
        )

    @property
    def T(self) -> BackedSSCMMatrix:
        self._check_open()
        return BackedSSCMMatrix(
            self._spec,
            row_idx=self._row_idx,
            col_idx=self._col_idx,
            transposed=not self._T,
            mmap_cache=self._mmap_cache,
            verify_checksum=self._verify_checksum,
            validate=self._validate,
        )

    def transpose(self, axes: Any = None) -> BackedSSCMMatrix:
        self._check_open()
        if axes is not None and tuple(axes) not in ((1, 0), (-1, -2)):
            if tuple(axes) in ((0, 1), (-2, -1)):
                return self
            raise ValueError(f"Invalid transpose axes {axes!r} for 2D BackedSSCMMatrix")
        return self.T

    def __getitem__(self, key: Any) -> Any:
        self._check_open()
        if key is Ellipsis or (isinstance(key, tuple) and len(key) == 0) or (isinstance(key, slice) and key == slice(None)):
            return self

        if not isinstance(key, tuple):
            key = (key, slice(None))
        elif len(key) == 1:
            key = (key[0], slice(None))
        elif len(key) == 2:
            if key[0] is Ellipsis:
                key = (slice(None), key[1])
            elif key[1] is Ellipsis:
                key = (key[0], slice(None))
        else:
            raise IndexError(f"Too many indices ({len(key)}) for 2D BackedSSCMMatrix")

        k0, k1 = key
        if isinstance(k0, (bool, np.bool_)) or isinstance(k1, (bool, np.bool_)):
            raise IndexError("Scalar boolean indexing is not supported; pass a 1D boolean mask")
        R, C = self.shape

        # Scalar element `view[i, j]`
        if _is_int_scalar(k0) and _is_int_scalar(k1):
            i = int(k0) + (R if int(k0) < 0 else 0)
            j = int(k1) + (C if int(k1) < 0 else 0)
            if i < 0 or i >= R or j < 0 or j >= C:
                raise IndexError(f"Index ({k0}, {k1}) out of bounds for shape {self.shape}")
            if self.can_mmap:
                return self._open_mmap_instance(
                    verify_checksum=self._verify_checksum, validate=self._validate
                )[i, j]
            return self.slice_rect(slice(i, i + 1), slice(j, j + 1)).to_memory().toarray()[0, 0]

        # Inspect non-slice, non-scalar indexers for 2D outer (`np.ix_`) vs 1D pointwise fancy indexing
        a0 = _as_backed_fancy_array_or_none(k0)
        a1 = _as_backed_fancy_array_or_none(k1)
        is_outer = False
        if a0 is not None and a0.ndim == 2 and a0.dtype != np.bool_:
            if a0.shape[1] == 1 and (a1 is None or a1.ndim == 1 or (a1.ndim == 2 and a1.shape[0] == 1)):
                is_outer = True
                k0 = a0[:, 0]
                if a1 is not None and a1.ndim == 2:
                    k1 = a1[0, :]
            else:
                raise IndexError(
                    f"Unsupported 2D row index shape {a0.shape}; use np.ix_(rows, cols) or .slice_rect(rows, cols)"
                )
        elif a1 is not None and a1.ndim == 2 and a1.dtype != np.bool_:
            if a1.shape[0] == 1 and (a0 is None or a0.ndim == 1):
                is_outer = True
                k1 = a1[0, :]
            else:
                raise IndexError(
                    f"Unsupported 2D column index shape {a1.shape}; use np.ix_(rows, cols) or .slice_rect(rows, cols)"
                )

        # Pointwise fancy indexing `view[rows_1d, cols_1d]` -> 1D `np.ndarray` matching `SSCMMatrix`!
        if (
            not is_outer
            and a0 is not None
            and a1 is not None
            and a0.dtype.kind in ("i", "u")
            and a1.dtype.kind in ("i", "u")
            and a0.ndim == 1
            and a1.ndim == 1
        ):
            r_pts = np.asarray(a0, dtype=np.int64).copy()
            c_pts = np.asarray(a1, dtype=np.int64).copy()
            if len(r_pts) > 0:
                r_pts[r_pts < 0] += R
                if int(r_pts.min()) < 0 or int(r_pts.max()) >= R:
                    raise IndexError(f"Pointwise row indices out of bounds for shape {self.shape}")
            if len(c_pts) > 0:
                c_pts[c_pts < 0] += C
                if int(c_pts.min()) < 0 or int(c_pts.max()) >= C:
                    raise IndexError(f"Pointwise column indices out of bounds for shape {self.shape}")
            if len(r_pts) != len(c_pts):
                if len(r_pts) == 1:
                    r_pts = np.repeat(r_pts, len(c_pts))
                elif len(c_pts) == 1:
                    c_pts = np.repeat(c_pts, len(r_pts))
                else:
                    raise IndexError(
                        f"Pointwise fancy indexing requires equal-length index arrays, got {len(r_pts)} and {len(c_pts)} "
                        f"(use .slice_rect(rows, cols) or np.ix_(rows, cols) for rectangular submatrices)"
                    )
            if len(r_pts) == 0:
                return np.empty(0, dtype=self.dtype)
            if self.can_mmap:
                return self._open_mmap_instance(
                    verify_checksum=self._verify_checksum, validate=self._validate
                )[r_pts, c_pts]
            u_rows, inv_r = np.unique(r_pts, return_inverse=True)
            u_cols, inv_c = np.unique(c_pts, return_inverse=True)
            sub_mem = self.slice_rect(u_rows, u_cols).to_memory()
            return sub_mem[inv_r, inv_c]

        return self.slice_rect(k0, k1)

    def _get_or_open_mmap_store(self, *, verify_checksum: bool, validate: bool) -> Store:
        self._check_open()
        if self._spec.kind != "sscm_dir" or self._spec.path is None:
            raise ValueError(
                "mmap_store is available for standalone local '.sscm' store directories; "
                "use .to_memory() for '.h5ad' or '.zarr' containers."
            )
        if self._mmap_cache:
            mm_prev, st_prev, vc_prev, val_prev = self._mmap_cache[0]
            if not st_prev.closed and (not verify_checksum or vc_prev):
                if validate and not val_prev:
                    st_prev.validate()
                    self._mmap_cache[0] = (mm_prev, st_prev, vc_prev, True)
                return st_prev
            self._mmap_cache.clear()
        mm, st = _open_sscm_dir_mmap_store(self._spec.path, verify_checksum=verify_checksum, validate=validate)
        self._mmap_cache.append((mm, st, bool(verify_checksum), bool(validate)))
        return st

    @property
    def mmap_store(self) -> Store:
        """Return a zero-copy `mmap`-backed `Store` when backed by a local `.sscm` directory."""
        return self._get_or_open_mmap_store(
            verify_checksum=self._verify_checksum,
            validate=self._validate,
        )

    def _open_mmap_instance(
        self,
        *,
        verify_checksum: bool = True,
        validate: bool = False,
    ) -> SSCMMatrix:
        self._check_open()
        if self._spec.kind != "sscm_dir" or self._spec.path is None:
            raise ValueError("open_mmap() requires a standalone local '.sscm' store directory")
        from ._io import _matrix_from_pipeline_group

        st = self._get_or_open_mmap_store(verify_checksum=verify_checksum, validate=validate)
        _, dt, bt, has_pipe = _inspect_sscm_dir_meta(self._spec.path)
        if not has_pipe:
            mat = _matrix_from_pipeline_group(st, None, dt=dt, transposed=False)
        else:
            import zarr

            p_grp = zarr.open_group(str(self._spec.path / "pipeline.zarr"), mode="r")
            mat = _matrix_from_pipeline_group(st, p_grp, dt=dt, transposed=False)
        _ = bt
        if self._row_idx is not None or self._col_idx is not None:
            mat = mat._slice_base(self._row_idx, self._col_idx)
        return mat.T if self._T else mat

    def to_memory(self) -> SSCMMatrix:
        """Materialize ONLY the selected `(rows, cols)` slice into a compact self-owned `SSCMMatrix` in RAM."""
        self._check_open()
        from ._io import read_elem, read_rows

        spec = self._spec
        vc = self._verify_checksum
        val = self._validate
        if spec.encoding == ENCODING_TYPE:
            if spec.kind == "sscm_dir":
                assert spec.path is not None
                if self._row_idx is None:
                    mat = _read_sscm_dir_elem(spec.path, verify_checksum=vc, validate=val)
                    if spec.base_transposed:
                        mat = mat.T
                else:
                    mat = _read_sscm_dir_rows(spec.path, self._row_idx, verify_checksum=vc, validate=val)
            elif spec.kind == "group":
                grp = spec.group
                if self._row_idx is None or spec.base_transposed:
                    mat = read_elem(grp, verify_checksum=vc, validate=val)
                    if spec.base_transposed:
                        mat = mat.T
                    if self._row_idx is not None:
                        mat = mat[self._row_idx, :]
                else:
                    mat = read_rows(grp, self._row_idx, elem_path="")
                    if val:
                        mat.store.validate()
            elif spec.kind == "h5":
                import h5py

                assert spec.path is not None
                if self._row_idx is None or spec.base_transposed:
                    with h5py.File(spec.path, "r") as f:
                        grp = f[spec.elem_path] if spec.elem_path else f
                        mat = read_elem(grp, verify_checksum=vc, validate=val)
                    if spec.base_transposed:
                        mat = mat.T
                    if self._row_idx is not None:
                        mat = mat[self._row_idx, :]
                else:
                    mat = read_rows(spec.path, self._row_idx, elem_path=spec.elem_path)
                    if val:
                        mat.store.validate()
            else:
                import zarr

                assert spec.path is not None
                if self._row_idx is None or spec.base_transposed:
                    root = zarr.open_group(str(spec.path), mode="r")
                    grp = root[spec.elem_path] if spec.elem_path else root
                    mat = read_elem(grp, verify_checksum=vc, validate=val)
                    if spec.base_transposed:
                        mat = mat.T
                    if self._row_idx is not None:
                        mat = mat[self._row_idx, :]
                else:
                    mat = read_rows(spec.path, self._row_idx, elem_path=spec.elem_path)
                    if val:
                        mat.store.validate()

            if self._col_idx is not None:
                mat = mat[:, self._col_idx]
            if mat.is_view:
                mat = mat.copy()
            return mat.T if self._T else mat

        # Non-SSCM (`csr_matrix`, `csc_matrix`, `dense`): stream chunks directly into `SSCMMatrix`!
        R_out, C_out = self.shape
        out_dt = np.dtype("float32") if spec.dtype == np.dtype("float16") else spec.dtype
        if R_out == 0 or C_out == 0:
            return SSCMMatrix(sp.csr_array((R_out, C_out), dtype=np.int32), dtype=out_dt, validate=val)
        return SSCMMatrix.from_csr_chunks(
            _BackedCSRChunkIterable(self, chunk_rows=32768),
            n_cols=C_out,
            dtype=out_dt,
            validate=val,
        )

    def iter_chunks(self, chunk_rows: int = 32768) -> Iterator[SSCMMatrix]:
        """Yield compact in-memory `SSCMMatrix` row chunks of up to `chunk_rows` rows."""
        self._check_open()
        step = max(1, int(chunk_rows))
        R = self.shape[0]
        for r0 in range(0, R, step):
            r1 = min(r0 + step, R)
            yield self.slice_rect(slice(r0, r1), slice(None)).to_memory()

    def toarray(self, order: str = "C") -> np.ndarray:
        self._check_open()
        if self.can_mmap:
            return self._open_mmap_instance(
                verify_checksum=self._verify_checksum, validate=self._validate
            ).toarray(order=order)
        return self.to_memory().toarray(order=order)

    def tocsr(self) -> sp.csr_matrix:
        self._check_open()
        if self.can_mmap:
            return self._open_mmap_instance(
                verify_checksum=self._verify_checksum, validate=self._validate
            ).tocsr()
        return self.to_memory().tocsr()

    def __getstate__(self) -> dict[str, Any]:
        return {
            "_spec": self._spec,
            "_row_idx": self._row_idx,
            "_col_idx": self._col_idx,
            "_T": self._T,
            "_verify_checksum": self._verify_checksum,
            "_validate": self._validate,
            "_closed": self._closed,
        }

    def __setstate__(self, state: dict[str, Any]) -> None:
        self._spec = state["_spec"]
        self._row_idx = state["_row_idx"]
        self._col_idx = state["_col_idx"]
        self._T = state["_T"]
        self._verify_checksum = state.get("_verify_checksum", True)
        self._validate = state.get("_validate", False)
        self._closed = state.get("_closed", False)
        self._mmap_cache = []

    def __repr__(self) -> str:
        loc = str(self._spec.path) if self._spec.path is not None else "<open group>"
        if self._spec.elem_path:
            loc = f"{loc}::{self._spec.elem_path}"
        state_tag = "closed" if self._closed else ("view" if self.is_view else "backed")
        return (
            f"<BackedSSCMMatrix {self.shape[0]:,} x {self.shape[1]:,} ({state_tag}, dtype={self.dtype}, "
            f"encoding={self._spec.encoding!r}) at {loc}>"
        )


# ---------------------------------------------------------------------------
# Lazy Container Mappings & Public `BackedAnnData`
# ---------------------------------------------------------------------------


def _subset_pairwise(val: Any, idx: np.ndarray | None) -> Any:
    if idx is None:
        return val
    if isinstance(val, SSCMMatrix):
        return val.slice_rect(idx, idx)
    if sp.issparse(val):
        return val[idx, :][:, idx]
    arr = np.asarray(val)
    return arr[np.ix_(idx, idx)]


class _BackedLayers(Mapping[str, BackedSSCMMatrix]):
    def __init__(self, parent: BackedAnnData) -> None:
        self._p = parent

    def __getitem__(self, key: str) -> BackedSSCMMatrix:
        self._p._check_open()
        spec = self._p._meta.layer_specs[key]
        base = BackedSSCMMatrix(
            spec,
            transposed=spec.base_transposed,
            verify_checksum=self._p._meta.verify_checksum,
            validate=self._p._meta.validate,
        )
        self._p._meta.register_bmat(base)
        if self._p._row_idx is None and self._p._col_idx is None:
            return base
        r_sel = slice(None) if self._p._row_idx is None else self._p._row_idx
        c_sel = slice(None) if self._p._col_idx is None else self._p._col_idx
        sub = base.slice_rect(r_sel, c_sel)
        self._p._meta.register_bmat(sub)
        return sub

    def __iter__(self) -> Iterator[str]:
        self._p._check_open()
        return iter(self._p._meta.layer_specs)

    def __len__(self) -> int:
        self._p._check_open()
        return len(self._p._meta.layer_specs)

    def __repr__(self) -> str:
        return f"BackedLayers with keys: {', '.join(self.keys())}"


class _BackedAxisArrays(Mapping[str, Any]):
    def __init__(self, parent: BackedAnnData, group_name: str, is_obs: bool) -> None:
        self._p = parent
        self._group_name = group_name
        self._is_obs = is_obs

    @property
    def _keys(self) -> tuple[str, ...]:
        self._p._check_open()
        return self._p._meta.obsm_keys if self._is_obs else self._p._meta.varm_keys

    def __getitem__(self, key: str) -> Any:
        self._p._check_open()
        if key not in self._keys:
            raise KeyError(key)
        cache = self._p._meta.obsm_cache if self._is_obs else self._p._meta.varm_cache
        if key not in cache:
            cache[key] = self._p._meta.read_sub_elem(f"{self._group_name}/{key}")
        val = cache[key]
        idx = self._p._row_idx if self._is_obs else self._p._col_idx
        if idx is None:
            return val
        if hasattr(val, "iloc"):
            return val.iloc[idx]
        return val[idx]

    def __iter__(self) -> Iterator[str]:
        return iter(self._keys)

    def __len__(self) -> int:
        return len(self._keys)

    def __repr__(self) -> str:
        return f"BackedAxisArrays({self._group_name!r}) with keys: {', '.join(self._keys)}"


class _BackedPairwiseArrays(Mapping[str, Any]):
    def __init__(self, parent: BackedAnnData, group_name: str, is_obs: bool) -> None:
        self._p = parent
        self._group_name = group_name
        self._is_obs = is_obs

    @property
    def _keys(self) -> tuple[str, ...]:
        self._p._check_open()
        return self._p._meta.obsp_keys if self._is_obs else self._p._meta.varp_keys

    def __getitem__(self, key: str) -> Any:
        self._p._check_open()
        if key not in self._keys:
            raise KeyError(key)
        cache = self._p._meta.obsp_cache if self._is_obs else self._p._meta.varp_cache
        if key not in cache:
            cache[key] = self._p._meta.read_sub_elem(f"{self._group_name}/{key}")
        val = cache[key]
        idx = self._p._row_idx if self._is_obs else self._p._col_idx
        return _subset_pairwise(val, idx)

    def __iter__(self) -> Iterator[str]:
        return iter(self._keys)

    def __len__(self) -> int:
        return len(self._keys)

    def __repr__(self) -> str:
        return f"BackedPairwiseArrays({self._group_name!r}) with keys: {', '.join(self._keys)}"


class _BackedContainerMeta:
    """Shared lazy container metadata across `BackedAnnData` and its sliced views (`0` `X` bytes read on init!)."""

    def __init__(
        self,
        *,
        kind: str,
        path: Path | None,
        group: Any | None = None,
        elem_prefix: str = "",
        obs_cols: tuple[str, ...] | None = None,
        shared_obs_getter: Callable[[], Any] | None = None,
        verify_checksum: bool = True,
        validate: bool = False,
        owned_handles: list[Any] | None = None,
    ) -> None:
        self.kind = kind  # "h5", "zarr", "group"
        self.path = path
        self.group = group
        self.elem_prefix = elem_prefix  # "" for root, "raw/" for `.raw`
        self.obs_cols = obs_cols
        self._shared_obs_getter = shared_obs_getter
        self.verify_checksum = bool(verify_checksum)
        self.validate = bool(validate)
        self._owned_handles: list[Any] = [] if owned_handles is None else list(owned_handles)
        self._bmat_refs: list[weakref.ReferenceType[BackedSSCMMatrix]] = []
        self.closed: bool = False

        self.x_spec: _MatrixBackendSpec | None = None
        self.layer_specs: dict[str, _MatrixBackendSpec] = {}
        self.obsm_keys: tuple[str, ...] = ()
        self.varm_keys: tuple[str, ...] = ()
        self.obsp_keys: tuple[str, ...] = ()
        self.varp_keys: tuple[str, ...] = ()
        self.has_uns: bool = False
        self.has_raw: bool = False
        self._obs_df: Any = None
        self._var_df: Any = None
        self._uns_dict: dict[str, Any] | None = None
        self._raw_meta: _BackedContainerMeta | None = None
        self.obsm_cache: dict[str, Any] = {}
        self.varm_cache: dict[str, Any] = {}
        self.obsp_cache: dict[str, Any] = {}
        self.varp_cache: dict[str, Any] = {}
        self.base_shape: tuple[int, int] = (0, 0)

        if kind == "h5":
            import h5py

            assert path is not None
            with h5py.File(path, "r") as f:
                target = f[elem_prefix.rstrip("/")] if elem_prefix else f
                self._inspect_root(target, keep_group=False)
                if self.obs_cols is not None and "obs" in target:
                    self._obs_df = _read_dataframe_subset(target["obs"], self.obs_cols, self.base_shape[0])
        elif kind == "zarr":
            import zarr

            assert path is not None
            root = zarr.open_group(str(path), mode="r")
            target = root[elem_prefix.rstrip("/")] if elem_prefix else root
            self._inspect_root(target, keep_group=False)
            if self.obs_cols is not None and "obs" in target:
                self._obs_df = _read_dataframe_subset(target["obs"], self.obs_cols, self.base_shape[0])
        else:
            assert group is not None
            target = group[elem_prefix.rstrip("/")] if elem_prefix else group
            self._inspect_root(target, keep_group=True)
            if self.obs_cols is not None and "obs" in target:
                self._obs_df = _read_dataframe_subset(target["obs"], self.obs_cols, self.base_shape[0])

    def register_bmat(self, bmat: BackedSSCMMatrix) -> None:
        try:
            self._bmat_refs.append(weakref.ref(bmat))
        except TypeError:
            pass

    def close(self) -> None:
        if self.closed:
            return
        self.closed = True
        if self._raw_meta is not None:
            self._raw_meta.close()
        for ref in self._bmat_refs:
            bm = ref()
            if bm is not None:
                bm.close()
        self._bmat_refs.clear()
        self.obsm_cache.clear()
        self.varm_cache.clear()
        self.obsp_cache.clear()
        self.varp_cache.clear()
        handles = list(self._owned_handles)
        self._owned_handles.clear()
        self.group = None
        for h in handles:
            if callable(h):
                h()
            elif hasattr(h, "close"):
                try:
                    h.close()
                except Exception:
                    pass

    def _full_rel(self, rel_path: str) -> str:
        return f"{self.elem_prefix}{rel_path}" if self.elem_prefix else rel_path

    def _inspect_root(self, root: Any, *, keep_group: bool) -> None:
        spec_kind = "group" if keep_group else self.kind
        if "X" in root:
            self.x_spec = _inspect_group_matrix_meta(
                root["X"],
                kind=spec_kind,
                path=self.path,
                elem_path=("" if keep_group else self._full_rel("X")),
                keep_group=keep_group,
            )
        if "layers" in root:
            lgrp = root["layers"]
            for lk in lgrp.keys():
                try:
                    self.layer_specs[str(lk)] = _inspect_group_matrix_meta(
                        lgrp[lk],
                        kind=spec_kind,
                        path=self.path,
                        elem_path=("" if keep_group else self._full_rel(f"layers/{lk}")),
                        keep_group=keep_group,
                    )
                except Exception:
                    pass
        if "obsm" in root:
            self.obsm_keys = tuple(str(k) for k in root["obsm"].keys())
        if "varm" in root:
            self.varm_keys = tuple(str(k) for k in root["varm"].keys())
        if "obsp" in root:
            self.obsp_keys = tuple(str(k) for k in root["obsp"].keys())
        if "varp" in root:
            self.varp_keys = tuple(str(k) for k in root["varp"].keys())
        self.has_uns = "uns" in root
        self.has_raw = (not self.elem_prefix) and ("raw" in root)

        if self.x_spec is not None:
            r, c = self.x_spec.base_shape
            self.base_shape = (c, r) if self.x_spec.base_transposed else (r, c)
        elif self.layer_specs:
            sp0 = next(iter(self.layer_specs.values()))
            r, c = sp0.base_shape
            self.base_shape = (c, r) if sp0.base_transposed else (r, c)
        else:
            n_o = len(self._shared_obs_getter()) if self._shared_obs_getter is not None else len(self._get_obs_df(root))
            self.base_shape = (n_o, len(self._get_var_df(root)))

    def get_raw_meta(self) -> _BackedContainerMeta | None:
        if not self.has_raw:
            return None
        if self._raw_meta is None:
            self._raw_meta = _BackedContainerMeta(
                kind=self.kind,
                path=self.path,
                group=self.group,
                elem_prefix="raw/",
                shared_obs_getter=self._get_obs_df,
                verify_checksum=self.verify_checksum,
                validate=self.validate,
            )
        return self._raw_meta

    def _get_obs_df(self, open_root: Any = None) -> Any:
        if self._shared_obs_getter is not None:
            return self._shared_obs_getter()
        if self._obs_df is None:
            import pandas as pd

            from ._io import _ensure_anndata_support

            _ensure_anndata_support()
            import anndata as ad

            if open_root is not None:
                if "obs" in open_root:
                    self._obs_df = (
                        _read_dataframe_subset(open_root["obs"], self.obs_cols, self.base_shape[0])
                        if self.obs_cols is not None
                        else ad.io.read_elem(open_root["obs"])
                    )
                else:
                    if self.obs_cols:
                        raise KeyError(f"obs_cols {list(self.obs_cols)!r} requested, but container has no 'obs' table")
                    self._obs_df = pd.DataFrame(index=[str(i) for i in range(self.base_shape[0])])
            elif self.obs_cols is not None:
                self._obs_df = self._read_obs_subset()
            else:
                self._obs_df = self.read_sub_elem("obs", default_empty_len=self.base_shape[0])
        return self._obs_df

    def _read_obs_subset(self) -> Any:
        assert self.obs_cols is not None
        import pandas as pd

        rel = self._full_rel("obs")
        if self.kind == "group":
            assert self.group is not None
            if rel not in self.group:
                if self.obs_cols:
                    raise KeyError(f"obs_cols {list(self.obs_cols)!r} requested, but container has no 'obs' table")
                return pd.DataFrame(index=[str(i) for i in range(self.base_shape[0])])
            return _read_dataframe_subset(self.group[rel], self.obs_cols, self.base_shape[0])

        if self.kind == "h5":
            import h5py

            assert self.path is not None
            with h5py.File(self.path, "r") as f:
                if rel not in f:
                    if self.obs_cols:
                        raise KeyError(f"obs_cols {list(self.obs_cols)!r} requested, but container has no 'obs' table")
                    return pd.DataFrame(index=[str(i) for i in range(self.base_shape[0])])
                return _read_dataframe_subset(f[rel], self.obs_cols, self.base_shape[0])

        import zarr

        assert self.path is not None
        root = zarr.open_group(str(self.path), mode="r")
        if rel not in root:
            if self.obs_cols:
                raise KeyError(f"obs_cols {list(self.obs_cols)!r} requested, but container has no 'obs' table")
            return pd.DataFrame(index=[str(i) for i in range(self.base_shape[0])])
        return _read_dataframe_subset(root[rel], self.obs_cols, self.base_shape[0])

    def _get_var_df(self, open_root: Any = None) -> Any:
        if self._var_df is None:
            import pandas as pd

            from ._io import _ensure_anndata_support

            _ensure_anndata_support()
            import anndata as ad

            if open_root is not None:
                self._var_df = (
                    ad.io.read_elem(open_root["var"])
                    if "var" in open_root
                    else pd.DataFrame(index=[str(j) for j in range(self.base_shape[1])])
                )
            else:
                self._var_df = self.read_sub_elem("var", default_empty_len=self.base_shape[1])
        return self._var_df

    def read_sub_elem(self, rel_path: str, *, default_empty_len: int | None = None) -> Any:
        import pandas as pd

        from ._io import _ensure_anndata_support

        _ensure_anndata_support()
        import anndata as ad

        full_rel = self._full_rel(rel_path)
        if self.kind == "group":
            assert self.group is not None
            if full_rel not in self.group:
                if default_empty_len is not None:
                    return pd.DataFrame(index=[str(i) for i in range(default_empty_len)])
                return {}
            return ad.io.read_elem(self.group[full_rel])

        if self.kind == "h5":
            import h5py

            assert self.path is not None
            with h5py.File(self.path, "r") as f:
                if full_rel not in f:
                    if default_empty_len is not None:
                        return pd.DataFrame(index=[str(i) for i in range(default_empty_len)])
                    return {}
                return ad.io.read_elem(f[full_rel])

        import zarr

        assert self.path is not None
        root = zarr.open_group(str(self.path), mode="r")
        if full_rel not in root:
            if default_empty_len is not None:
                return pd.DataFrame(index=[str(i) for i in range(default_empty_len)])
            return {}
        return ad.io.read_elem(root[full_rel])


class BackedAnnData:
    """Lazy on-disk AnnData view (`sscm.read(..., backed=True)`) leaving `X` & `layers` on disk."""

    is_backed: bool = True

    def __init__(
        self,
        meta: _BackedContainerMeta,
        *,
        row_idx: np.ndarray | None = None,
        col_idx: np.ndarray | None = None,
    ) -> None:
        if isinstance(meta, (str, bytes, os.PathLike)) or not isinstance(meta, _BackedContainerMeta):
            raise TypeError(
                "Do not instantiate BackedAnnData directly from a path; "
                "use sscm.read(path, backed=True)."
            )
        self._meta = meta
        self._row_idx = row_idx
        self._col_idx = col_idx
        self._closed = False

    @classmethod
    def _from_path_or_group(
        cls,
        src: Any,
        *,
        obs_cols: Sequence[str] | None = None,
        verify_checksum: bool = True,
        validate: bool = False,
    ) -> BackedAnnData:
        obs_tuple = None if obs_cols is None else tuple(str(c) for c in obs_cols)
        if isinstance(src, (str, os.PathLike)):
            p = Path(src)
            if p.suffix == ".zarr" or (p.is_dir() and ((p / "zarr.json").exists() or (p / ".zgroup").exists())):
                return cls(
                    _BackedContainerMeta(
                        kind="zarr",
                        path=p,
                        obs_cols=obs_tuple,
                        verify_checksum=verify_checksum,
                        validate=validate,
                    )
                )
            return cls(
                _BackedContainerMeta(
                    kind="h5",
                    path=p,
                    obs_cols=obs_tuple,
                    verify_checksum=verify_checksum,
                    validate=validate,
                )
            )
        return cls(
            _BackedContainerMeta(
                kind="group",
                path=None,
                group=src,
                obs_cols=obs_tuple,
                verify_checksum=verify_checksum,
                validate=validate,
            )
        )

    @property
    def closed(self) -> bool:
        return self._closed or self._meta.closed

    def _check_open(self) -> None:
        if self._closed or self._meta.closed:
            raise ValueError("Operation on closed BackedAnnData")

    def close(self) -> None:
        """Close this `BackedAnnData` and release any owned container / `mmap` handles (idempotent)."""
        if self._closed:
            return
        self._closed = True
        if not self.is_view:
            self._meta.close()

    def __enter__(self) -> BackedAnnData:
        self._check_open()
        return self

    def __exit__(self, exc_type: Any, exc_val: Any, exc_tb: Any) -> None:
        self.close()

    @property
    def n_obs(self) -> int:
        return self._meta.base_shape[0] if self._row_idx is None else int(len(self._row_idx))

    @property
    def n_vars(self) -> int:
        return self._meta.base_shape[1] if self._col_idx is None else int(len(self._col_idx))

    @property
    def shape(self) -> tuple[int, int]:
        return (self.n_obs, self.n_vars)

    @property
    def is_view(self) -> bool:
        return self._row_idx is not None or self._col_idx is not None

    @property
    def obs(self) -> Any:
        self._check_open()
        df = self._meta._get_obs_df()
        return df if self._row_idx is None else df.iloc[self._row_idx]

    @property
    def var(self) -> Any:
        self._check_open()
        df = self._meta._get_var_df()
        return df if self._col_idx is None else df.iloc[self._col_idx]

    @property
    def obs_names(self) -> Any:
        return self.obs.index

    @property
    def var_names(self) -> Any:
        return self.var.index

    @property
    def X(self) -> BackedSSCMMatrix | None:
        self._check_open()
        if self._meta.x_spec is None:
            return None
        base = BackedSSCMMatrix(
            self._meta.x_spec,
            transposed=self._meta.x_spec.base_transposed,
            verify_checksum=self._meta.verify_checksum,
            validate=self._meta.validate,
        )
        self._meta.register_bmat(base)
        if self._row_idx is None and self._col_idx is None:
            return base
        r_sel = slice(None) if self._row_idx is None else self._row_idx
        c_sel = slice(None) if self._col_idx is None else self._col_idx
        sub = base.slice_rect(r_sel, c_sel)
        self._meta.register_bmat(sub)
        return sub

    @property
    def layers(self) -> Mapping[str, BackedSSCMMatrix]:
        self._check_open()
        return _BackedLayers(self)

    @property
    def obsm(self) -> Mapping[str, Any]:
        self._check_open()
        return _BackedAxisArrays(self, "obsm", is_obs=True)

    @property
    def varm(self) -> Mapping[str, Any]:
        self._check_open()
        return _BackedAxisArrays(self, "varm", is_obs=False)

    @property
    def obsp(self) -> Mapping[str, Any]:
        self._check_open()
        return _BackedPairwiseArrays(self, "obsp", is_obs=True)

    @property
    def varp(self) -> Mapping[str, Any]:
        self._check_open()
        return _BackedPairwiseArrays(self, "varp", is_obs=False)

    @property
    def uns(self) -> dict[str, Any]:
        self._check_open()
        if self._meta._uns_dict is None:
            self._meta._uns_dict = dict(self._meta.read_sub_elem("uns")) if self._meta.has_uns else {}
        return self._meta._uns_dict

    @property
    def raw(self) -> BackedAnnData | None:
        """Lazy backed view of `.raw` (subsetted by `[obs, :]` on `BackedAnnData` views, or `None` if absent)."""
        self._check_open()
        raw_meta = self._meta.get_raw_meta()
        if raw_meta is None:
            return None
        return BackedAnnData(raw_meta, row_idx=self._row_idx, col_idx=None)

    def __getitem__(self, index: Any) -> BackedAnnData:
        self._check_open()
        if index is Ellipsis or (isinstance(index, slice) and index == slice(None)):
            return self
        if not isinstance(index, tuple):
            oidx, vidx = index, slice(None)
        elif len(index) == 1:
            oidx, vidx = index[0], slice(None)
        elif len(index) == 2:
            oidx = slice(None) if index[0] is Ellipsis else index[0]
            vidx = slice(None) if index[1] is Ellipsis else index[1]
        else:
            raise IndexError(f"BackedAnnData expects at most 2 indices (obs, var), got {len(index)}")

        r_sub = _normalize_backed_1d_indexer(oidx, self.n_obs, lambda: self.obs_names)
        c_sub = _normalize_backed_1d_indexer(vidx, self.n_vars, lambda: self.var_names)
        if r_sub is None and c_sub is None:
            return self

        new_ridx = _compose_idx(self._row_idx, r_sub, self._meta.base_shape[0])
        new_cidx = _compose_idx(self._col_idx, c_sub, self._meta.base_shape[1])
        return BackedAnnData(self._meta, row_idx=new_ridx, col_idx=new_cidx)

    def to_adata(self) -> Any:
        """Alias for `.to_memory()` matching `anndata.Raw.to_adata()` ergonomics on `backed_adata.raw`."""
        return self.to_memory()

    def to_memory(self) -> Any:
        """Materialize ONLY the selected `(obs, var)` slice into an in-memory `anndata.AnnData`."""
        self._check_open()
        from ._io import _ensure_anndata_support

        _ensure_anndata_support()
        import anndata as ad

        if (
            not self._meta.elem_prefix
            and self._row_idx is None
            and self._col_idx is None
            and self._meta.path is not None
        ):
            from ._unified_io import read

            return read(
                self._meta.path,
                backed=False,
                obs_cols=self._meta.obs_cols,
                verify_checksum=self._meta.verify_checksum,
                validate=self._meta.validate,
            )

        x_mem = self.X.to_memory() if self.X is not None else None
        layers_mem: dict[str, Any] = {}
        for k, v in self.layers.items():
            try:
                layers_mem[k] = v.to_memory()
            except NonCountInputError:
                raw_l = self._meta.read_sub_elem(f"layers/{k}")
                if self._row_idx is not None:
                    raw_l = raw_l[self._row_idx, :]
                if self._col_idx is not None:
                    raw_l = raw_l[:, self._col_idx]
                layers_mem[k] = raw_l

        obsm_mem = {k: (v.copy() if hasattr(v, "copy") else v) for k, v in self.obsm.items()}
        varm_mem = {k: (v.copy() if hasattr(v, "copy") else v) for k, v in self.varm.items()}
        obsp_mem = {k: (v.copy() if hasattr(v, "copy") else v) for k, v in self.obsp.items()}
        varp_mem = {k: (v.copy() if hasattr(v, "copy") else v) for k, v in self.varp.items()}
        uns_mem = dict(self.uns)

        obs_out = self.obs.copy()
        if self._row_idx is not None:
            for c_name in obs_out.select_dtypes(include="category").columns:
                obs_out[c_name] = obs_out[c_name].cat.remove_unused_categories()
        var_out = self.var.copy()
        if self._col_idx is not None:
            for c_name in var_out.select_dtypes(include="category").columns:
                var_out[c_name] = var_out[c_name].cat.remove_unused_categories()

        adata_out = ad.AnnData(
            X=x_mem,
            obs=obs_out,
            var=var_out,
            uns=uns_mem,
            obsm=obsm_mem,
            varm=varm_mem,
            layers=layers_mem,
            obsp=obsp_mem,
            varp=varp_mem,
        )
        raw_view = self.raw
        if raw_view is not None:
            try:
                adata_out.raw = raw_view.to_memory()
            except NonCountInputError:
                try:
                    raw_ad = self._meta.read_sub_elem("raw")
                    if hasattr(raw_ad, "to_adata"):
                        raw_ad = raw_ad.to_adata()
                    if self._row_idx is not None and isinstance(raw_ad, ad.AnnData):
                        raw_ad = raw_ad[self._row_idx, :].copy()
                    adata_out.raw = raw_ad
                except Exception:
                    pass
            except Exception:
                pass
        return adata_out

    def iter_chunks(self, chunk_rows: int = 32768) -> Iterator[Any]:
        """Yield in-memory `AnnData` chunks of up to `chunk_rows` cells along axis 0."""
        self._check_open()
        step = max(1, int(chunk_rows))
        n = self.n_obs
        for r0 in range(0, n, step):
            r1 = min(r0 + step, n)
            yield self[r0:r1, :].to_memory()

    def __repr__(self) -> str:
        loc = str(self._meta.path) if self._meta.path is not None else "<open group>"
        if self._meta.elem_prefix:
            loc = f"{loc}::{self._meta.elem_prefix.rstrip('/')}"
        tag = "Closed BackedAnnData" if self.closed else ("View of BackedAnnData" if self.is_view else "BackedAnnData")
        return f"{tag} object with n_obs × n_vars = {self.n_obs} × {self.n_vars} backed at {loc!r}"
