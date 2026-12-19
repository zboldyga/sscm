"""Lazy on-disk `BackedSSCMMatrix` and `BackedAnnData` views (`sscm.read(..., backed=True)`).

Design invariants:
- **Zero payload I/O on open and chained indexing**: opening a `.h5ad`, `.zarr`, or `.sscm` container with
  `backed=True` inspects only lightweight header/attribute metadata (`shape`, `dtype`, `encoding-type`), reading
  `0` matrix payload bytes. Chained 2D slices (`view[mask1, :][:, genes2][::2, :]`) compose purely in `int64`
  index space without touching disk.
- **Selective materialization & streaming**: `.to_memory()` and `.iter_chunks(chunk_rows=...)` read only the
  selected rows/columns in bounded `O(1 chunk)` memory (using selective byte-span `read_rows` for `sscm_matrix`
  and `.sscm` stores, and chunked CSR streaming for `csr_matrix` / `csc_matrix` / dense datasets).
- **Zero-copy `mmap` on `.sscm` stores**: when backed by a local `.sscm` directory whose `data.bin` includes
  trailing 64-byte SIMD padding, `.mmap_store` / `.open_mmap()` pins `mmap.mmap` directly inside `CoreStore`
  with `0` C-heap copy bytes (`c_heap_bytes == 0`).
"""

from __future__ import annotations

from collections.abc import Iterator, Mapping, Sequence
from dataclasses import dataclass
import json
import mmap
import os
from pathlib import Path
import struct
from typing import Any

import numpy as np
import scipy.sparse as sp

from . import _memory
from ._lib import CorruptFormatError, HEADER_BYTES, M, PAD_BYTES
from ._matrix import SSCMMatrix, _MultiPipelineState, _normalize_1d_indexer, from_csr_chunks
from ._plan import Layout
from ._store import Store
from ._transforms import TransformPipeline
from ._writer import compact_store_subset, load_store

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


def _open_sscm_dir_mmap_store(path: Path, *, verify_checksum: bool = False) -> tuple[mmap.mmap | None, Store]:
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
            )
            st._mmap_path = path
            return mm, st
        except BaseException:
            mm.close()
            raise

    st_ram = load_store(path, verify_checksum=verify_checksum)
    return None, st_ram


def _read_sscm_dir_elem(path: Path, *, verify_checksum: bool = True) -> SSCMMatrix:
    """Read a standalone `.sscm` directory into an in-memory `SSCMMatrix`."""
    from ._io import _read_array, _read_single_pipeline

    _, dt, transposed, has_pipe = _inspect_sscm_dir_meta(path)
    st = load_store(path, verify_checksum=verify_checksum)
    mv_st = int(st.max_value)
    if not has_pipe:
        return SSCMMatrix._from_parts(
            st,
            TransformPipeline(dtype=dt)._materialize_quantization(max_value=mv_st),
            transposed=transposed,
        )

    import zarr

    p_grp = zarr.open_group(str(path / "pipeline.zarr"), mode="r")
    n_pipes = int(p_grp.attrs.get("n_pipes", 1))
    if n_pipes == 1:
        pipe = _read_single_pipeline(p_grp)._materialize_quantization(max_value=mv_st)
        return SSCMMatrix._from_parts(st, pipe, transposed=transposed)

    por = _read_array(p_grp, "pipe_of_row").astype(np.int32, copy=False)
    por.setflags(write=False)
    pipes = []
    f_rows = []
    local_row = np.empty(len(por), dtype=np.int64)
    for pid in range(n_pipes):
        sub_p = p_grp[f"pipe_{pid}"]
        pipes.append(_read_single_pipeline(sub_p)._materialize_quantization(max_value=mv_st))
        fr = _read_array(sub_p, "formula_rows").astype(np.int64, copy=False)
        fr.setflags(write=False)
        local_row[fr] = np.arange(len(fr), dtype=np.int64)
        f_rows.append(fr)
    local_row.setflags(write=False)
    multi = _MultiPipelineState(tuple(pipes), por, local_row, tuple(f_rows), tuple(f_rows))
    return SSCMMatrix._from_parts(st, pipes[0], transposed=transposed, multi=multi)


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
) -> SSCMMatrix:
    """Selectively read `rows` from a standalone `.sscm` directory without loading untouched `data.bin` spans."""
    from ._io import _parse_aux_for_selective_rows, _read_array, _read_single_pipeline

    _, dt, transposed, has_pipe = _inspect_sscm_dir_meta(path)
    if transposed:
        return _read_sscm_dir_elem(path)[rows]

    aux_bytes = (path / "aux.bin").read_bytes()
    meta = _parse_aux_for_selective_rows(aux_bytes)
    N = meta["N"]
    G = meta["G"]
    tr_shift = meta["tile_row_shift"]
    sor = meta["stored_of_row"]
    rbo = meta["rbo"]
    data_fn = path / "data.bin"

    r_norm = _normalize_1d_indexer(rows, N)
    if r_norm is None:
        return _read_sscm_dir_elem(path)
    M_out = len(r_norm)

    if M_out == 0:
        empty_lay = Layout(
            n_rows=0,
            G=G,
            tile_col_cuts=np.array([0], dtype=np.int32),
            src_of_stored=meta["src_of_stored"],
            stored_of_src=meta["stored_of_src"],
            RG=meta["RG"],
            band=meta["band"],
            max_value=0,
            ndense=0,
            wm=np.zeros(0, dtype=np.uint8),
            wl=np.zeros(0, dtype=np.uint8),
            pos_mode=meta["pos_mode"],
            gene_nnz_exact=True,
            has_row_order=False,
            tile_rows=1,
        )
        lt0 = empty_lay.c_tuple()
        z32 = np.zeros(0, dtype=np.uint32)
        z64 = np.zeros(0, dtype=np.uint64)
        fd0 = M.frame_data_chunks(lt0, empty_lay.src_of_stored, empty_lay.stored_of_src, 0, 0, ())
        ax0 = M.build_aux(
            lt0, empty_lay.src_of_stored, empty_lay.stored_of_src, 0, 0, z32, z32, z64, np.zeros(G, dtype=np.uint64), None
        )
        sub_store = Store(fd0, ax0, verify_checksum=False)
    elif tr_shift > 0:
        B = 1 << tr_shift
        st_idx = sor[r_norm] if sor is not None else r_norm
        ps_idx = st_idx >> tr_shift
        u_ps, inv_ps = np.unique(ps_idx, return_inverse=True)
        u_rlen = np.ascontiguousarray(meta["rlen"][u_ps], dtype=np.uint32)
        u_cnnz = np.ascontiguousarray(meta["cnnz"][u_ps], dtype=np.uint32)
        u_ctot = np.ascontiguousarray(meta["ctot"][u_ps], dtype=np.uint64)
        sub_nnz = int(u_cnnz.sum(dtype=np.uint64))
        out_payload_bytes = int(u_rlen.sum(dtype=np.uint64))
        _memory.check(
            out_payload_bytes + len(u_ps) * 24 + G * 16,
            lambda: f"Selective .sscm read ({M_out:,} of {N:,} rows)",
            _memory.READ_ADVICE,
        )
        payload = np.empty(out_payload_bytes, dtype=np.uint8)
        if out_payload_bytes > 0 and sub_nnz > 0:
            dst_off = np.empty(len(u_ps) + 1, dtype=np.uint64)
            dst_off[0] = 0
            np.cumsum(u_rlen, dtype=np.uint64, out=dst_off[1:])
            ne_pos = np.flatnonzero(u_rlen > 0)
            ne_ps = u_ps[ne_pos]
            u_s = rbo[ne_ps]
            u_e = rbo[ne_ps + 1]
            spans_tr: list[tuple[int, int, int, int]] = []
            cur_lo, cur_hi, u_lo = int(u_s[0]), int(u_e[0]), 0
            for ui in range(1, len(ne_ps)):
                s_i, e_i = int(u_s[ui]), int(u_e[ui])
                if s_i - cur_hi <= max_gap_bytes and (e_i - cur_lo) <= (16 << 20):
                    cur_hi = e_i
                else:
                    spans_tr.append((cur_lo, cur_hi, u_lo, ui))
                    cur_lo, cur_hi, u_lo = s_i, e_i, ui
            spans_tr.append((cur_lo, cur_hi, u_lo, len(ne_ps)))
            s_bufs = _pread_file_spans(data_fn, [(HEADER_BYTES + blo, HEADER_BYTES + bhi) for blo, bhi, _, _ in spans_tr])
            pmv = memoryview(payload)
            for si, (blo, _, ulo, uhi) in enumerate(spans_tr):
                bmv = memoryview(s_bufs[si])
                for ui in range(ulo, uhi):
                    out_p = int(ne_pos[ui])
                    pmv[int(dst_off[out_p]) : int(dst_off[out_p + 1])] = bmv[int(u_s[ui]) - blo : int(u_e[ui]) - blo]

        tail_b = (N - ((meta["Np"] - 1) << tr_shift)) if (int(u_ps[-1]) == meta["Np"] - 1) else B
        N_win = (len(u_ps) - 1) * B + tail_b
        if sub_nnz == 0:
            w_lay = Layout(
                n_rows=M_out,
                G=G,
                tile_col_cuts=np.array([0], dtype=np.int32),
                src_of_stored=meta["src_of_stored"],
                stored_of_src=meta["stored_of_src"],
                RG=meta["RG"],
                band=meta["band"],
                max_value=0,
                ndense=0,
                wm=np.zeros(0, dtype=np.uint8),
                wl=np.zeros(0, dtype=np.uint8),
                pos_mode=meta["pos_mode"],
                gene_nnz_exact=True,
                has_row_order=False,
                tile_rows=1,
            )
            wlt = w_lay.c_tuple()
            z_r = np.zeros(M_out, dtype=np.uint32)
            z_t = np.zeros(M_out, dtype=np.uint64)
            w_fd = M.frame_data_chunks(wlt, w_lay.src_of_stored, w_lay.stored_of_src, M_out, 0, ())
            w_ax = M.build_aux(
                wlt, w_lay.src_of_stored, w_lay.stored_of_src, M_out, 0, z_r, z_r, z_t, np.zeros(G, dtype=np.uint64), None
            )
            sub_store = Store(w_fd, w_ax, verify_checksum=False)
        else:
            w_lay = Layout(
                n_rows=N_win,
                G=G,
                tile_col_cuts=meta["tile_col_cuts"],
                src_of_stored=meta["src_of_stored"],
                stored_of_src=meta["stored_of_src"],
                RG=meta["RG"],
                band=meta["band"],
                max_value=meta["max_value"],
                ndense=meta["ndense"],
                wm=meta["wm"],
                wl=meta["wl"],
                pos_mode=meta["pos_mode"],
                gene_nnz_exact=False,
                has_row_order=False,
                tile_rows=B,
            )
            wlt = w_lay.c_tuple()
            w_gnnz = np.minimum(meta["gnnz_st"], np.uint64(N_win)) if G > 0 else np.zeros(0, dtype=np.uint64)
            w_fd = M.frame_data_chunks(wlt, w_lay.src_of_stored, w_lay.stored_of_src, N_win, sub_nnz, (payload,))
            w_ax = M.build_aux(
                wlt, w_lay.src_of_stored, w_lay.stored_of_src, N_win, sub_nnz, u_rlen, u_cnnz, u_ctot, w_gnnz, None
            )
            win_store = Store(w_fd, w_ax, verify_checksum=False)
            local_rows = np.ascontiguousarray((inv_ps << tr_shift) | (st_idx & (B - 1)), dtype=np.int64)
            sub_store = compact_store_subset(win_store, local_rows)
    elif (
        sor is None
        and M_out > 0
        and int(r_norm[-1]) - int(r_norm[0]) == M_out - 1
        and (M_out == 1 or bool(np.all(r_norm[1:] - r_norm[:-1] == 1)))
    ):
        a = int(r_norm[0])
        b = a + M_out
        b_lo = int(rbo[a])
        b_hi = int(rbo[b])
        out_payload_bytes = b_hi - b_lo
        _memory.check(
            out_payload_bytes + M_out * 24 + G * 16,
            lambda: f"Selective .sscm read ({M_out:,} of {N:,} rows)",
            _memory.READ_ADVICE,
        )
        row_len = np.ascontiguousarray((rbo[a + 1 : b + 1] - rbo[a:b]).astype(np.uint32))
        dst_cnnz = np.ascontiguousarray(meta["cnnz"][a:b], dtype=np.uint32)
        dst_ctot = np.ascontiguousarray(meta["ctot"][a:b], dtype=np.uint64)
        total_nnz = int(dst_cnnz.sum(dtype=np.uint64))
        if out_payload_bytes > 0 and total_nnz > 0:
            payload = _pread_file_spans(data_fn, [(HEADER_BYTES + b_lo, HEADER_BYTES + b_hi)])[0]
        else:
            payload = np.empty(out_payload_bytes, dtype=np.uint8)
        if G == 0:
            dst_gnnz_st = np.zeros(0, dtype=np.uint64)
            exact = True
        elif total_nnz == 0:
            dst_gnnz_st = np.zeros(G, dtype=np.uint64)
            exact = True
        else:
            dst_gnnz_st = np.minimum(meta["gnnz_st"], np.uint64(M_out))
            exact = False
        if total_nnz == 0:
            lay = Layout(
                n_rows=M_out,
                G=G,
                tile_col_cuts=np.array([0], dtype=np.int32),
                src_of_stored=meta["src_of_stored"],
                stored_of_src=meta["stored_of_src"],
                RG=meta["RG"],
                band=meta["band"],
                max_value=0,
                ndense=0,
                wm=np.zeros(0, dtype=np.uint8),
                wl=np.zeros(0, dtype=np.uint8),
                pos_mode=meta["pos_mode"],
                gene_nnz_exact=True,
                has_row_order=False,
            )
        else:
            lay = Layout(
                n_rows=M_out,
                G=G,
                tile_col_cuts=meta["tile_col_cuts"],
                src_of_stored=meta["src_of_stored"],
                stored_of_src=meta["stored_of_src"],
                RG=meta["RG"],
                band=meta["band"],
                max_value=meta["max_value"],
                ndense=meta["ndense"],
                wm=meta["wm"],
                wl=meta["wl"],
                pos_mode=meta["pos_mode"],
                gene_nnz_exact=exact,
                has_row_order=False,
            )
        lt = lay.c_tuple()
        framed_data = M.frame_data_chunks(
            lt, lay.src_of_stored, lay.stored_of_src, M_out, total_nnz, (payload,) if out_payload_bytes > 0 else ()
        )
        aux_out = M.build_aux(
            lt, lay.src_of_stored, lay.stored_of_src, M_out, total_nnz, row_len, dst_cnnz, dst_ctot, dst_gnnz_st, None
        )
        sub_store = Store(framed_data, aux_out, verify_checksum=False)
    else:
        st_idx = sor[r_norm] if sor is not None else r_norm
        starts = rbo[st_idx]
        ends = rbo[st_idx + 1]
        row_len = (ends - starts).astype(np.uint32)
        out_payload_bytes = int(row_len.sum(dtype=np.uint64))
        _memory.check(
            out_payload_bytes + M_out * 24 + G * 16,
            lambda: f"Selective .sscm read ({M_out:,} of {N:,} rows)",
            _memory.READ_ADVICE,
        )
        dst_cnnz = np.ascontiguousarray(meta["cnnz"][st_idx], dtype=np.uint32)
        dst_ctot = np.ascontiguousarray(meta["ctot"][st_idx], dtype=np.uint64)
        total_nnz = int(dst_cnnz.sum(dtype=np.uint64))
        payload = np.empty(out_payload_bytes, dtype=np.uint8)
        if out_payload_bytes > 0 and total_nnz > 0:
            dst_off = np.empty(M_out + 1, dtype=np.uint64)
            dst_off[0] = 0
            np.cumsum(row_len, dtype=np.uint64, out=dst_off[1:])
            nonempty = np.flatnonzero(row_len > 0)
            ne_st = st_idx[nonempty]
            u_st, inv = np.unique(ne_st, return_inverse=True)
            u_s = rbo[u_st]
            u_e = rbo[u_st + 1]
            spans: list[tuple[int, int, int, int]] = []
            cur_lo, cur_hi, u_lo = int(u_s[0]), int(u_e[0]), 0
            for ui in range(1, len(u_st)):
                s_i, e_i = int(u_s[ui]), int(u_e[ui])
                if s_i - cur_hi <= max_gap_bytes and (e_i - cur_lo) <= (16 << 20):
                    cur_hi = e_i
                else:
                    spans.append((cur_lo, cur_hi, u_lo, ui))
                    cur_lo, cur_hi, u_lo = s_i, e_i, ui
            spans.append((cur_lo, cur_hi, u_lo, len(u_st)))
            span_buffers = _pread_file_spans(data_fn, [(HEADER_BYTES + blo, HEADER_BYTES + bhi) for blo, bhi, _, _ in spans])
            u_buf_slice: list[memoryview] = [memoryview(b"")] * len(u_st)
            for si, (blo, _, ulo, uhi) in enumerate(spans):
                bmv = memoryview(span_buffers[si])
                for ui in range(ulo, uhi):
                    u_buf_slice[ui] = bmv[int(u_s[ui]) - blo : int(u_e[ui]) - blo]
            pmv = memoryview(payload)
            for k_pos, out_i in enumerate(nonempty):
                pmv[int(dst_off[out_i]) : int(dst_off[out_i + 1])] = u_buf_slice[int(inv[k_pos])]

        if G == 0:
            dst_gnnz_st = np.zeros(0, dtype=np.uint64)
            exact = True
        elif total_nnz == 0:
            dst_gnnz_st = np.zeros(G, dtype=np.uint64)
            exact = True
        else:
            max_mult = int(np.bincount(st_idx).max()) if len(np.unique(st_idx)) != M_out else 1
            dst_gnnz_st = np.minimum(meta["gnnz_st"] * np.uint64(max_mult), np.uint64(M_out))
            exact = False

        if total_nnz == 0:
            lay = Layout(
                n_rows=M_out,
                G=G,
                tile_col_cuts=np.array([0], dtype=np.int32),
                src_of_stored=meta["src_of_stored"],
                stored_of_src=meta["stored_of_src"],
                RG=meta["RG"],
                band=meta["band"],
                max_value=0,
                ndense=0,
                wm=np.zeros(0, dtype=np.uint8),
                wl=np.zeros(0, dtype=np.uint8),
                pos_mode=meta["pos_mode"],
                gene_nnz_exact=True,
                has_row_order=False,
            )
        else:
            lay = Layout(
                n_rows=M_out,
                G=G,
                tile_col_cuts=meta["tile_col_cuts"],
                src_of_stored=meta["src_of_stored"],
                stored_of_src=meta["stored_of_src"],
                RG=meta["RG"],
                band=meta["band"],
                max_value=meta["max_value"],
                ndense=meta["ndense"],
                wm=meta["wm"],
                wl=meta["wl"],
                pos_mode=meta["pos_mode"],
                gene_nnz_exact=exact,
                has_row_order=False,
            )
        lt = lay.c_tuple()
        framed_data = M.frame_data_chunks(
            lt, lay.src_of_stored, lay.stored_of_src, M_out, total_nnz, (payload,) if out_payload_bytes > 0 else ()
        )
        aux_out = M.build_aux(
            lt, lay.src_of_stored, lay.stored_of_src, M_out, total_nnz, row_len, dst_cnnz, dst_ctot, dst_gnnz_st, None
        )
        sub_store = Store(framed_data, aux_out, verify_checksum=False)

    mv_sub = int(sub_store.max_value)
    if not has_pipe:
        return SSCMMatrix._from_parts(sub_store, TransformPipeline(dtype=dt)._materialize_quantization(max_value=mv_sub))

    import zarr

    p_grp = zarr.open_group(str(path / "pipeline.zarr"), mode="r")
    n_pipes = int(p_grp.attrs.get("n_pipes", 1))
    if n_pipes == 1:
        pipe = _read_single_pipeline(p_grp, row_sel=r_norm, max_gap_bytes=max_gap_bytes)._materialize_quantization(
            max_value=mv_sub
        )
        return SSCMMatrix._from_parts(sub_store, pipe)

    por_full = _read_array(p_grp, "pipe_of_row").astype(np.int32, copy=False)
    if M_out == 0:
        p0_empty = _read_single_pipeline(
            p_grp["pipe_0"], row_sel=np.zeros(0, dtype=np.int64), max_gap_bytes=max_gap_bytes
        )._materialize_quantization(max_value=mv_sub)
        return SSCMMatrix._from_parts(sub_store, p0_empty)

    offsets = np.empty(n_pipes + 1, dtype=np.int64)
    grouped_rows = np.empty(M_out, dtype=np.int64)
    orig_pos = np.empty(M_out, dtype=np.int64)
    M.bucket_rows_by_pipe(por_full, r_norm, n_pipes, offsets, grouped_rows, orig_pos)
    active = [p for p in range(n_pipes) if offsets[p + 1] > offsets[p]]

    def _map_local_rows(pid: int, rows_in_full: np.ndarray) -> np.ndarray:
        fr = _read_array(p_grp[f"pipe_{pid}"], "formula_rows").astype(np.int64, copy=False)
        return np.searchsorted(fr, rows_in_full).astype(np.int64, copy=False)

    if len(active) == 1:
        p0 = active[0]
        pipe_s = _read_single_pipeline(
            p_grp[f"pipe_{p0}"], row_sel=_map_local_rows(p0, r_norm), max_gap_bytes=max_gap_bytes
        )._materialize_quantization(max_value=mv_sub)
        return SSCMMatrix._from_parts(sub_store, pipe_s)

    new_por = np.empty(M_out, dtype=np.int32)
    new_loc = np.empty(M_out, dtype=np.int64)
    new_pipes = []
    new_f_rows = []
    for new_pid, old_pid in enumerate(active):
        lo, hi = int(offsets[old_pid]), int(offsets[old_pid + 1])
        g_r = grouped_rows[lo:hi]
        o_p = np.ascontiguousarray(orig_pos[lo:hi], dtype=np.int64)
        o_p.setflags(write=False)
        new_por[o_p] = new_pid
        new_loc[o_p] = np.arange(hi - lo, dtype=np.int64)
        new_pipes.append(
            _read_single_pipeline(
                p_grp[f"pipe_{old_pid}"], row_sel=_map_local_rows(old_pid, g_r), max_gap_bytes=max_gap_bytes
            )._materialize_quantization(max_value=mv_sub)
        )
        new_f_rows.append(o_p)
    new_por.setflags(write=False)
    new_loc.setflags(write=False)
    multi = _MultiPipelineState(tuple(new_pipes), new_por, new_loc, tuple(new_f_rows), tuple(new_f_rows))
    return SSCMMatrix._from_parts(sub_store, new_pipes[0], multi=multi)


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
    base_shape: tuple[int, int]  # un-transposed shape on disk (or logical shape of sscm_matrix before base_transposed)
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
            # Fallback for raw group without shape attr: read only 64B header of aux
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
    # Fast vectorized column subset/permutation when col_idx has no duplicates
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
        sub_ip = ip_sl - p0
        sub_idx = np.asarray(idx_ds[p0:p1])
        sub_dat = np.asarray(dat_ds[p0:p1])
        return sp.csr_array((sub_dat, sub_idx, sub_ip), shape=(r1 - r0, n_cols))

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

    def __init__(self, view: BackedSSCMMatrix, chunk_rows: int = 32768) -> None:
        self._view = view
        self._chunk_rows = max(1, int(chunk_rows))

    def __iter__(self) -> Iterator[sp.csr_array]:
        spec = self._view._spec
        eff_T = bool(spec.base_transposed) ^ bool(self._view._T)
        R_out, C_out = self._view.shape
        if R_out == 0 or C_out == 0:
            yield sp.csr_array((R_out, C_out), dtype=spec.dtype)
            return

        if eff_T:
            # Transposed on-disk non-SSCM view: if base is csc_matrix, its transpose IS csr_matrix!
            # Otherwise materialize chunks along output rows via column-selective reads.
            for r0 in range(0, R_out, self._chunk_rows):
                r1 = min(r0 + self._chunk_rows, R_out)
                sub_v = self._view[r0:r1, :]
                yield from _iter_untransposed_non_sscm_as_transposed(sub_v)
            return

        base_r, base_c = spec.base_shape
        r_idx = self._view._row_idx
        c_idx = self._view._col_idx

        def _yield_from_obj(obj: Any) -> Iterator[sp.csr_array]:
            enc = spec.encoding
            if enc == "csr_matrix":
                ip_cache = None if r_idx is None else np.asarray(obj["indptr"][:], dtype=np.int64)
                for r0 in range(0, R_out, self._chunk_rows):
                    r1 = min(r0 + self._chunk_rows, R_out)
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
                import anndata as ad

                sd = ad.io.sparse_dataset(obj)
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
    # sub_v has shape (r_chunk, C_out), and sub_v.T is un-transposed on disk with shape (C_out, r_chunk)!
    un_t = sub_v.T
    chunks = list(_BackedCSRChunkIterable(un_t, chunk_rows=32768))
    full_un_t = chunks[0] if len(chunks) == 1 else sp.vstack(chunks, format="csr")
    yield sp.csr_array(full_un_t.T)


# ---------------------------------------------------------------------------
# Public `BackedSSCMMatrix`
# ---------------------------------------------------------------------------


class BackedSSCMMatrix:
    """Lazy on-disk matrix view supporting zero-I/O 2D/chained indexing, `.to_memory()`, and `sscm.write`."""

    is_backed: bool = True

    def __init__(
        self,
        spec: _MatrixBackendSpec,
        *,
        row_idx: np.ndarray | None = None,
        col_idx: np.ndarray | None = None,
        transposed: bool = False,
        mmap_cache: list[Any] | None = None,
    ) -> None:
        self._spec = spec
        self._row_idx = row_idx
        self._col_idx = col_idx
        self._T = bool(transposed)
        self._mmap_cache: list[Any] = [] if mmap_cache is None else mmap_cache

    @classmethod
    def _from_path_or_group(cls, src: Any, *, elem_path: str = "") -> BackedSSCMMatrix:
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
                return cls(spec, transposed=bt)
            if p.suffix == ".zarr" or (p.is_dir() and ((p / "zarr.json").exists() or (p / ".zgroup").exists())):
                import zarr

                root = zarr.open_group(str(p), mode="r")
                target = root[elem_path] if elem_path else root
                spec = _inspect_group_matrix_meta(target, kind="zarr", path=p, elem_path=elem_path)
                return cls(spec, transposed=spec.base_transposed)

            import h5py

            with h5py.File(p, "r") as f:
                target = f[elem_path] if elem_path else f
                spec = _inspect_group_matrix_meta(target, kind="h5", path=p, elem_path=elem_path)
                return cls(spec, transposed=spec.base_transposed)

        kind = "zarr" if _is_zarr_group(src) else "h5"
        target = src[elem_path] if elem_path else src
        spec = _inspect_group_matrix_meta(target, kind="group", path=None, elem_path="", keep_group=True)
        _ = kind
        return cls(spec, transposed=spec.base_transposed)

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
    def T(self) -> BackedSSCMMatrix:
        return BackedSSCMMatrix(
            self._spec,
            row_idx=self._row_idx,
            col_idx=self._col_idx,
            transposed=not self._T,
            mmap_cache=self._mmap_cache,
        )

    def transpose(self, axes: Any = None) -> BackedSSCMMatrix:
        if axes is not None and tuple(axes) not in ((1, 0), (-1, -2)):
            if tuple(axes) in ((0, 1), (-2, -1)):
                return self
            raise ValueError(f"Invalid transpose axes {axes!r} for 2D BackedSSCMMatrix")
        return self.T

    def __getitem__(self, key: Any) -> Any:
        if key is Ellipsis or (isinstance(key, slice) and key == slice(None)):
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
        R, C = self.shape

        # Scalar element `view[i, j]`
        if (
            isinstance(k0, (int, np.integer))
            and not isinstance(k0, (bool, np.bool_))
            and isinstance(k1, (int, np.integer))
            and not isinstance(k1, (bool, np.bool_))
        ):
            i = int(k0) + (R if int(k0) < 0 else 0)
            j = int(k1) + (C if int(k1) < 0 else 0)
            if i < 0 or i >= R or j < 0 or j >= C:
                raise IndexError(f"Index ({k0}, {k1}) out of bounds for shape {self.shape}")
            return self[i : i + 1, j : j + 1].to_memory().toarray()[0, 0]

        # Support SciPy outer indexing `view[rows[:, None], cols]`
        if not isinstance(k0, slice):
            a0 = np.asarray(k0) if not type(k0).__module__.startswith("pandas") else None
            if a0 is not None and a0.ndim == 2 and a0.dtype != np.bool_ and a0.shape[1] == 1:
                k0 = a0[:, 0]
        if not isinstance(k1, slice):
            a1 = np.asarray(k1) if not type(k1).__module__.startswith("pandas") else None
            if a1 is not None and a1.ndim == 2 and a1.dtype != np.bool_ and a1.shape[0] == 1:
                k1 = a1[0, :]

        norm0 = _normalize_backed_1d_indexer(k0, R)
        norm1 = _normalize_backed_1d_indexer(k1, C)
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
        )

    @property
    def mmap_store(self) -> Store:
        """Return a zero-copy `mmap`-backed `Store` when backed by a local `.sscm` directory."""
        if self._spec.kind != "sscm_dir" or self._spec.path is None:
            raise ValueError(
                "mmap_store is available for standalone local '.sscm' store directories; "
                "use .to_memory() for '.h5ad' or '.zarr' containers."
            )
        if not self._mmap_cache:
            mm, st = _open_sscm_dir_mmap_store(self._spec.path, verify_checksum=False)
            self._mmap_cache.append((mm, st))
        return self._mmap_cache[0][1]

    def open_mmap(self) -> SSCMMatrix:
        """Open a zero-copy `mmap`-backed `SSCMMatrix` view on a local `.sscm` store directory."""
        if self._spec.kind != "sscm_dir" or self._spec.path is None:
            raise ValueError("open_mmap() requires a standalone local '.sscm' store directory")
        from ._io import _read_array, _read_single_pipeline

        st = self.mmap_store
        _, dt, bt, has_pipe = _inspect_sscm_dir_meta(self._spec.path)
        mv_st = int(st.max_value)
        if not has_pipe:
            mat = SSCMMatrix._from_parts(
                st,
                TransformPipeline(dtype=dt)._materialize_quantization(max_value=mv_st),
                transposed=False,
            )
        else:
            import zarr

            p_grp = zarr.open_group(str(self._spec.path / "pipeline.zarr"), mode="r")
            n_pipes = int(p_grp.attrs.get("n_pipes", 1))
            if n_pipes == 1:
                pipe = _read_single_pipeline(p_grp)._materialize_quantization(max_value=mv_st)
                mat = SSCMMatrix._from_parts(st, pipe, transposed=False)
            else:
                por = _read_array(p_grp, "pipe_of_row").astype(np.int32, copy=False)
                por.setflags(write=False)
                pipes = []
                f_rows = []
                local_row = np.empty(len(por), dtype=np.int64)
                for pid in range(n_pipes):
                    sub_p = p_grp[f"pipe_{pid}"]
                    pipes.append(_read_single_pipeline(sub_p)._materialize_quantization(max_value=mv_st))
                    fr = _read_array(sub_p, "formula_rows").astype(np.int64, copy=False)
                    fr.setflags(write=False)
                    local_row[fr] = np.arange(len(fr), dtype=np.int64)
                    f_rows.append(fr)
                local_row.setflags(write=False)
                multi = _MultiPipelineState(tuple(pipes), por, local_row, tuple(f_rows), tuple(f_rows))
                mat = SSCMMatrix._from_parts(st, pipes[0], transposed=False, multi=multi)
        _ = bt
        if self._row_idx is not None or self._col_idx is not None:
            mat = mat._slice_base(self._row_idx, self._col_idx)
        return mat.T if self._T else mat

    def to_memory(self) -> SSCMMatrix:
        """Materialize ONLY the selected `(rows, cols)` slice into a compact self-owned `SSCMMatrix` in RAM."""
        from ._io import read_elem, read_rows

        spec = self._spec
        if spec.encoding == ENCODING_TYPE:
            if spec.kind == "sscm_dir":
                assert spec.path is not None
                if self._row_idx is None:
                    mat = _read_sscm_dir_elem(spec.path)
                    if spec.base_transposed:
                        mat = mat.T
                else:
                    mat = _read_sscm_dir_rows(spec.path, self._row_idx)
            elif spec.kind == "group":
                grp = spec.group
                if self._row_idx is None or spec.base_transposed:
                    mat = read_elem(grp)
                    if spec.base_transposed:
                        mat = mat.T
                    if self._row_idx is not None:
                        mat = mat[self._row_idx, :]
                else:
                    mat = read_rows(grp, self._row_idx, elem_path="")
            elif spec.kind == "h5":
                import h5py

                assert spec.path is not None
                if self._row_idx is None or spec.base_transposed:
                    with h5py.File(spec.path, "r") as f:
                        grp = f[spec.elem_path] if spec.elem_path else f
                        mat = read_elem(grp)
                    if spec.base_transposed:
                        mat = mat.T
                    if self._row_idx is not None:
                        mat = mat[self._row_idx, :]
                else:
                    mat = read_rows(spec.path, self._row_idx, elem_path=spec.elem_path)
            else:
                import zarr

                assert spec.path is not None
                if self._row_idx is None or spec.base_transposed:
                    root = zarr.open_group(str(spec.path), mode="r")
                    grp = root[spec.elem_path] if spec.elem_path else root
                    mat = read_elem(grp)
                    if spec.base_transposed:
                        mat = mat.T
                    if self._row_idx is not None:
                        mat = mat[self._row_idx, :]
                else:
                    mat = read_rows(spec.path, self._row_idx, elem_path=spec.elem_path)

            if self._col_idx is not None:
                mat = mat[:, self._col_idx]
            if mat.is_view:
                mat = mat.copy()
            return mat.T if self._T else mat

        # Non-SSCM (`csr_matrix`, `csc_matrix`, `dense`): stream chunks directly into `SSCMMatrix`!
        R_out, C_out = self.shape
        out_dt = np.dtype("float32") if spec.dtype == np.dtype("float16") else spec.dtype
        if R_out == 0 or C_out == 0:
            return SSCMMatrix(sp.csr_array((R_out, C_out), dtype=np.int32), dtype=out_dt)
        return from_csr_chunks(_BackedCSRChunkIterable(self, chunk_rows=32768), n_cols=C_out, dtype=out_dt)

    def iter_chunks(self, chunk_rows: int = 32768) -> Iterator[SSCMMatrix]:
        """Yield compact in-memory `SSCMMatrix` row chunks of up to `chunk_rows` rows."""
        step = max(1, int(chunk_rows))
        R = self.shape[0]
        for r0 in range(0, R, step):
            r1 = min(r0 + step, R)
            yield self[r0:r1, :].to_memory()

    def toarray(self, order: str = "C") -> np.ndarray:
        if self._spec.kind == "sscm_dir" and self._spec.path is not None:
            return self.open_mmap().toarray(order=order)
        return self.to_memory().toarray(order=order)

    def tocsr(self) -> sp.csr_matrix:
        if self._spec.kind == "sscm_dir" and self._spec.path is not None:
            return self.open_mmap().tocsr()
        return self.to_memory().tocsr()

    def __getstate__(self) -> dict[str, Any]:
        # Omit unpicklable `mmap.mmap` handles so spawned worker processes re-open read-only `mmap` lazily (`1x` page cache).
        return {
            "_spec": self._spec,
            "_row_idx": self._row_idx,
            "_col_idx": self._col_idx,
            "_T": self._T,
        }

    def __setstate__(self, state: dict[str, Any]) -> None:
        self._spec = state["_spec"]
        self._row_idx = state["_row_idx"]
        self._col_idx = state["_col_idx"]
        self._T = state["_T"]
        self._mmap_cache = []

    def __repr__(self) -> str:
        loc = str(self._spec.path) if self._spec.path is not None else "<open group>"
        if self._spec.elem_path:
            loc = f"{loc}::{self._spec.elem_path}"
        view_tag = "view" if self.is_view else "backed"
        return (
            f"<BackedSSCMMatrix {self.shape[0]:,} x {self.shape[1]:,} ({view_tag}, dtype={self.dtype}, "
            f"encoding={self._spec.encoding!r}) at {loc}>"
        )


# ---------------------------------------------------------------------------
# Lazy Container Mappings & Public `BackedAnnData`
# ---------------------------------------------------------------------------


class _BackedLayers(Mapping[str, BackedSSCMMatrix]):
    def __init__(self, parent: BackedAnnData) -> None:
        self._p = parent

    def __getitem__(self, key: str) -> BackedSSCMMatrix:
        spec = self._p._meta.layer_specs[key]
        base = BackedSSCMMatrix(spec, transposed=spec.base_transposed)
        if self._p._row_idx is None and self._p._col_idx is None:
            return base
        r_sel = slice(None) if self._p._row_idx is None else self._p._row_idx
        c_sel = slice(None) if self._p._col_idx is None else self._p._col_idx
        return base[r_sel, c_sel]

    def __iter__(self) -> Iterator[str]:
        return iter(self._p._meta.layer_specs)

    def __len__(self) -> int:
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
        return self._p._meta.obsm_keys if self._is_obs else self._p._meta.varm_keys

    def __getitem__(self, key: str) -> Any:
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


class _BackedContainerMeta:
    """Shared lazy container metadata across `BackedAnnData` and its sliced views (`0` `X` bytes read on init!)."""

    def __init__(self, *, kind: str, path: Path | None, group: Any | None = None) -> None:
        self.kind = kind  # "h5", "zarr", "group"
        self.path = path
        self.group = group
        self.x_spec: _MatrixBackendSpec | None = None
        self.layer_specs: dict[str, _MatrixBackendSpec] = {}
        self.obsm_keys: tuple[str, ...] = ()
        self.varm_keys: tuple[str, ...] = ()
        self.obsp_keys: tuple[str, ...] = ()
        self.varp_keys: tuple[str, ...] = ()
        self.has_uns: bool = False
        self._obs_df: Any = None
        self._var_df: Any = None
        self._uns_dict: dict[str, Any] | None = None
        self.obsm_cache: dict[str, Any] = {}
        self.varm_cache: dict[str, Any] = {}
        self.base_shape: tuple[int, int] = (0, 0)

        if kind == "h5":
            import h5py

            assert path is not None
            with h5py.File(path, "r") as f:
                self._inspect_root(f, keep_group=False)
        elif kind == "zarr":
            import zarr

            assert path is not None
            root = zarr.open_group(str(path), mode="r")
            self._inspect_root(root, keep_group=False)
        else:
            assert group is not None
            self._inspect_root(group, keep_group=True)

    def _inspect_root(self, root: Any, *, keep_group: bool) -> None:
        spec_kind = "group" if keep_group else self.kind
        if "X" in root:
            self.x_spec = _inspect_group_matrix_meta(
                root["X"], kind=spec_kind, path=self.path, elem_path="X", keep_group=keep_group
            )
        if "layers" in root:
            lgrp = root["layers"]
            for lk in lgrp.keys():
                try:
                    self.layer_specs[str(lk)] = _inspect_group_matrix_meta(
                        lgrp[lk], kind=spec_kind, path=self.path, elem_path=f"layers/{lk}", keep_group=keep_group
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

        if self.x_spec is not None:
            r, c = self.x_spec.base_shape
            self.base_shape = (c, r) if self.x_spec.base_transposed else (r, c)
        elif self.layer_specs:
            sp0 = next(iter(self.layer_specs.values()))
            r, c = sp0.base_shape
            self.base_shape = (c, r) if sp0.base_transposed else (r, c)
        else:
            self.base_shape = (len(self._get_obs_df(root)), len(self._get_var_df(root)))

    def _get_obs_df(self, open_root: Any = None) -> Any:
        if self._obs_df is None:
            import pandas as pd

            from .scverse import register_anndata

            register_anndata()
            import anndata as ad

            if open_root is not None:
                self._obs_df = (
                    ad.io.read_elem(open_root["obs"])
                    if "obs" in open_root
                    else pd.DataFrame(index=[str(i) for i in range(self.base_shape[0])])
                )
            else:
                self._obs_df = self.read_sub_elem("obs", default_empty_len=self.base_shape[0])
        return self._obs_df

    def _get_var_df(self, open_root: Any = None) -> Any:
        if self._var_df is None:
            import pandas as pd

            from .scverse import register_anndata

            register_anndata()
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

        from .scverse import register_anndata

        register_anndata()
        import anndata as ad

        if self.kind == "group":
            assert self.group is not None
            if rel_path not in self.group:
                if default_empty_len is not None:
                    return pd.DataFrame(index=[str(i) for i in range(default_empty_len)])
                return {}
            return ad.io.read_elem(self.group[rel_path])

        if self.kind == "h5":
            import h5py

            assert self.path is not None
            with h5py.File(self.path, "r") as f:
                if rel_path not in f:
                    if default_empty_len is not None:
                        return pd.DataFrame(index=[str(i) for i in range(default_empty_len)])
                    return {}
                return ad.io.read_elem(f[rel_path])

        import zarr

        assert self.path is not None
        root = zarr.open_group(str(self.path), mode="r")
        if rel_path not in root:
            if default_empty_len is not None:
                return pd.DataFrame(index=[str(i) for i in range(default_empty_len)])
            return {}
        return ad.io.read_elem(root[rel_path])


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
        self._meta = meta
        self._row_idx = row_idx
        self._col_idx = col_idx

    @classmethod
    def _from_path_or_group(cls, src: Any) -> BackedAnnData:
        from ._io import _is_zarr_group

        if isinstance(src, (str, os.PathLike)):
            p = Path(src)
            if p.suffix == ".zarr" or (p.is_dir() and ((p / "zarr.json").exists() or (p / ".zgroup").exists())):
                return cls(_BackedContainerMeta(kind="zarr", path=p))
            return cls(_BackedContainerMeta(kind="h5", path=p))
        _ = _is_zarr_group
        return cls(_BackedContainerMeta(kind="group", path=None, group=src))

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
        df = self._meta._get_obs_df()
        return df if self._row_idx is None else df.iloc[self._row_idx]

    @property
    def var(self) -> Any:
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
        if self._meta.x_spec is None:
            return None
        base = BackedSSCMMatrix(self._meta.x_spec, transposed=self._meta.x_spec.base_transposed)
        if self._row_idx is None and self._col_idx is None:
            return base
        r_sel = slice(None) if self._row_idx is None else self._row_idx
        c_sel = slice(None) if self._col_idx is None else self._col_idx
        return base[r_sel, c_sel]

    @property
    def layers(self) -> Mapping[str, BackedSSCMMatrix]:
        return _BackedLayers(self)

    @property
    def obsm(self) -> Mapping[str, Any]:
        return _BackedAxisArrays(self, "obsm", is_obs=True)

    @property
    def varm(self) -> Mapping[str, Any]:
        return _BackedAxisArrays(self, "varm", is_obs=False)

    @property
    def uns(self) -> dict[str, Any]:
        if self._meta._uns_dict is None:
            self._meta._uns_dict = dict(self._meta.read_sub_elem("uns")) if self._meta.has_uns else {}
        return self._meta._uns_dict

    def __getitem__(self, index: Any) -> BackedAnnData:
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

    def to_memory(self) -> Any:
        """Materialize ONLY the selected `(obs, var)` slice into an in-memory `anndata.AnnData`."""
        from .scverse import register_anndata

        register_anndata()
        import anndata as ad

        # When neither axis is sliced and X is already sscm_matrix, delegate to sscm.read(..., backed=False)
        # so HDF5/Zarr shared-Store deduplication across X & layers works in a single container open!
        if self._row_idx is None and self._col_idx is None and self._meta.path is not None:
            from ._io import read

            return read(self._meta.path, backed=False)

        x_mem = self.X.to_memory() if self.X is not None else None
        layers_mem = {k: v.to_memory() for k, v in self.layers.items()}
        obsm_mem = {k: (v.copy() if hasattr(v, "copy") else v) for k, v in self.obsm.items()}
        varm_mem = {k: (v.copy() if hasattr(v, "copy") else v) for k, v in self.varm.items()}
        uns_mem = dict(self.uns)

        obsp_mem: dict[str, Any] = {}
        for k in self._meta.obsp_keys:
            p_mat = self._meta.read_sub_elem(f"obsp/{k}")
            if self._row_idx is not None:
                p_mat = p_mat[self._row_idx, :][:, self._row_idx]
            obsp_mem[k] = p_mat

        varp_mem: dict[str, Any] = {}
        for k in self._meta.varp_keys:
            p_mat = self._meta.read_sub_elem(f"varp/{k}")
            if self._col_idx is not None:
                p_mat = p_mat[self._col_idx, :][:, self._col_idx]
            varp_mem[k] = p_mat

        obs_out = self.obs.copy()
        if self._row_idx is not None:
            for c_name in obs_out.select_dtypes(include="category").columns:
                obs_out[c_name] = obs_out[c_name].cat.remove_unused_categories()
        var_out = self.var.copy()
        if self._col_idx is not None:
            for c_name in var_out.select_dtypes(include="category").columns:
                var_out[c_name] = var_out[c_name].cat.remove_unused_categories()

        return ad.AnnData(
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

    def iter_chunks(self, chunk_rows: int = 32768) -> Iterator[Any]:
        """Yield in-memory `AnnData` chunks of up to `chunk_rows` cells along axis 0."""
        step = max(1, int(chunk_rows))
        n = self.n_obs
        for r0 in range(0, n, step):
            r1 = min(r0 + step, n)
            yield self[r0:r1, :].to_memory()

    def __repr__(self) -> str:
        loc = str(self._meta.path) if self._meta.path is not None else "<open group>"
        tag = "View of BackedAnnData" if self.is_view else "BackedAnnData"
        return f"{tag} object with n_obs × n_vars = {self.n_obs} × {self.n_vars} backed at {loc!r}"
