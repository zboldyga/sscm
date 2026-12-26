"""HDF5 (`.h5ad`) and Zarr (`.zarr`) serialization, parallel cold-read, and selective `read_rows`.

Design invariants:
- Zero external buffer-lifetime assumptions: every read materializes self-owned padded RAM buffers
  (`uint8[d_size + 64]` with zeroed 64-byte tail pinned zero-copy by `CoreStore`).
- Cold-read throughput: unfiltered contiguous HDF5 `data` streams use multi-threaded `os.pread`
  (`16 MiB` pieces across `min(16, get_num_threads())` threads); Zarr `data` arrays use unfiltered
  `32 MiB` byte chunks read concurrently into a pre-allocated padded buffer.
- Layer deduplication: when `adata.X` and `adata.layers[...]` share the same in-memory `Store`, writing
  to HDF5 hard-links `data` and `aux` (`1x` disk space) and reading reuses the same `Store` (`1x` RAM).
- Selective `read_rows`: parses `SSCMAUX\\x01`, coalesces byte spans for requested rows, and reads
  only touched grid-row records into a compact `SSCMMatrix`.
"""

from __future__ import annotations

from collections.abc import Sequence
from concurrent.futures import ThreadPoolExecutor
import json
import os
from pathlib import Path
import struct
import threading
from typing import Any, BinaryIO
import uuid
import weakref

import numpy as np

from . import _memory
from ._h5_parallel import (
    read_h5_coalesced_spans,
    read_h5_contiguous_slice_into,
    read_h5_into_padded_u8,
)
from ._lib import HEADER_BYTES, PAD_BYTES, CorruptFormatError, M
from ._matrix import SSCMMatrix, _MultiPipelineState, _normalize_1d_indexer
from ._plan import CodecPreset, Layout, _tile_height_shift_of, resolve_codec_preset
from ._store import Store
from ._threads import get_num_threads
from ._transforms import (
    NAME_TO_OP,
    OP_NAMES,
    CompositeOffset,
    DictVec,
    GroupOffset,
    LowRankOffset,
    NonzeroOp,
    OffsetTerm,
    RowVec,
    TransformPipeline,
    _make_row_vec,
    _ro_f64,
)
from ._writer import compact_store_subset

ENCODING_TYPE = "sscm_matrix"
ENCODING_VERSION = "1.0.0"

_PREAD_PIECE_BYTES = 16 << 20  # 16 MiB per pread task
_PREAD_MIN_BYTES = 4 << 20  # >= 4 MiB triggers parallel pread
_ZARR_CHUNK_BYTES = 32 << 20  # 32 MiB unfiltered byte chunks for Zarr stores

# Session-scoped weak caches for HDF5 / Zarr shared-`Store` deduplication across X & layers
_H5_WRITE_SEEN: weakref.WeakKeyDictionary[Store, dict[int, tuple[str, str]]] = weakref.WeakKeyDictionary()
_H5_READ_CACHE: dict[tuple[int, int], weakref.ReferenceType[Store]] = {}
_ZARR_WRITE_UID: weakref.WeakKeyDictionary[Store, str] = weakref.WeakKeyDictionary()
_ZARR_WRITE_SEEN: weakref.WeakKeyDictionary[Store, dict[str, str]] = weakref.WeakKeyDictionary()
_ZARR_READ_CACHE: dict[tuple[int, str], weakref.ReferenceType[Store]] = {}


def _get_store_uid(store: Store) -> str:
    uid = _ZARR_WRITE_UID.get(store)
    if uid is None:
        uid = uuid.uuid4().hex
        _ZARR_WRITE_UID[store] = uid
    return uid


def clear_read_cache() -> None:
    """Clear session-scoped HDF5 and Zarr shared-`Store` deduplication read caches."""
    _H5_READ_CACHE.clear()
    _ZARR_READ_CACHE.clear()


def _choose_h5_stream_chunk_bytes(est_total_bytes: int) -> int:
    """Choose unfiltered 1D `uint8` HDF5 chunk byte size for multi-chunk streaming writes."""
    if est_total_bytes >= (16 << 20):
        return 4 << 20
    if est_total_bytes >= (4 << 20):
        return 1 << 20
    quarter = max(4096, (est_total_bytes + 3) // 4)
    return min(1 << 20, max(4096, 1 << (quarter - 1).bit_length()))


# ---------------------------------------------------------------------------
# Low-level HDF5 & Zarr Dataset Read/Write Primitives
# ---------------------------------------------------------------------------


def _is_zarr_group(obj: Any) -> bool:
    cls_mod = type(obj).__module__
    return cls_mod.startswith("zarr")


def _write_exact_to_handle(f: BinaryIO, src_view: memoryview) -> None:
    pos = 0
    total = len(src_view)
    while pos < total:
        put = f.write(src_view[pos:])
        if not put:
            raise OSError(f"Short write at byte {pos} of {total}")
        pos += put


def _write_local_zarr_u8_chunks(ds: Any, arr_mv: memoryview) -> bool:
    """Write uncompressed 1D `uint8` chunks directly to local Zarr chunk files without `asyncio`/copy overhead."""
    n = len(arr_mv)
    if n <= 0:
        return True
    info = _resolve_local_zarr_u8_1d(ds)
    if info is None:
        return False
    c_parent, f_pref, total_len, chunk_len = info
    if total_len != n or chunk_len <= 0:
        return False

    try:
        os.makedirs(c_parent, exist_ok=True)
        n_chunks = (n + chunk_len - 1) // chunk_len

        def _write_chunk(ci: int) -> None:
            c_lo = ci * chunk_len
            c_hi = min(n, c_lo + chunk_len)
            c_path = os.path.join(c_parent, f"{f_pref}{ci}")
            with open(c_path, "wb", buffering=0) as fh:
                _write_exact_to_handle(fh, arr_mv[c_lo:c_hi])
                rem = c_hi - c_lo
                if rem < chunk_len:
                    pad_rem = chunk_len - rem
                    z_blk = bytes(min(pad_rem, 1 << 20))
                    z_mv = memoryview(z_blk)
                    while pad_rem > 0:
                        step = min(pad_rem, len(z_blk))
                        _write_exact_to_handle(fh, z_mv[:step])
                        pad_rem -= step

        nt = min(16, get_num_threads(), n_chunks)
        if nt <= 1:
            for ci in range(n_chunks):
                _write_chunk(ci)
        else:
            with ThreadPoolExecutor(max_workers=nt) as pool:
                list(pool.map(_write_chunk, range(n_chunks)))
        return True
    except Exception:
        return False


def _balanced_zarr_chunk_len(n: int, max_chunk: int) -> int:
    """Choose a balanced chunk length `<= max_chunk` with `ceil(n / max_chunk)` chunks and minimal tail padding."""
    if n <= 0:
        return 1
    cap = max(1, int(max_chunk))
    if n <= cap:
        return n
    n_chunks = (n + cap - 1) // cap
    raw = (n + n_chunks - 1) // n_chunks
    if cap >= 4096:
        aligned = (raw + 4095) & ~4095
        if aligned <= cap and (aligned - 4096) * n_chunks < n:
            return aligned
    return raw


def _zarr_v3_u8_create_kwargs(grp: Any = None) -> dict[str, Any]:
    zfmt = getattr(getattr(grp, "metadata", None), "zarr_format", 3)
    if int(zfmt) < 3:
        return {"compressors": ()}
    try:
        from zarr.codecs import BytesCodec

        return {"serializer": BytesCodec(endian="little"), "compressors": ()}
    except ImportError:
        return {"compressors": ()}


_MINIMAL_ANNDATA_IOSPEC_DONE = False


def _ensure_anndata_support() -> None:
    """Register `SSCMMatrix` and `IOSpec('sscm_matrix', '1.0.0')` with `anndata` via `sscm_scverse` or fallback."""
    global _MINIMAL_ANNDATA_IOSPEC_DONE
    try:
        import sscm_scverse  # type: ignore[import-not-found]

        sscm_scverse.register_anndata()
        return
    except Exception:
        pass
    if _MINIMAL_ANNDATA_IOSPEC_DONE:
        return
    try:
        from types import MappingProxyType

        import anndata._core.index as _ad_index
        import anndata._core.views as _ad_views
        import anndata.utils as _ad_utils
        from anndata._core.merge import equal
        from anndata._core.views import _ViewMixin, as_view
        from anndata._io.specs.registry import _REGISTRY, IOSpec

        _as_view_disp = getattr(_ad_views, "_as_view_dispatch", as_view)
        if hasattr(_as_view_disp, "registry") and SSCMMatrix not in _as_view_disp.registry:

            class SSCMMatrixView(_ViewMixin, SSCMMatrix):
                def copy(self, *, codec_preset: Any = None, tile_height: int | None = None) -> SSCMMatrix:
                    return SSCMMatrix.copy(self, codec_preset=codec_preset, tile_height=tile_height)

            @_as_view_disp.register(SSCMMatrix)
            def _as_view_sscm(mtx: SSCMMatrix, view_args: Any, **kwargs: Any) -> Any:
                del kwargs
                return SSCMMatrixView(mtx, view_args=view_args)

        else:
            SSCMMatrixView = getattr(_ad_views, "SSCMMatrixView", None)  # type: ignore[assignment]

        try:
            import anndata.typing as _ad_typing

            for attr_name in (
                "_XDataType",
                "_ArrayDataStructureTypes",
                "XDataType",
                "ArrayDataStructureTypes",
                "InMemoryArrayOrScalarType",
                "InMemoryArray",
                "AlignedArray",
                "Storable",
                "RWAble",
            ):
                cur_t = getattr(_ad_typing, attr_name, None)
                if cur_t is not None:
                    val_t = getattr(cur_t, "__value__", cur_t)
                    if "SSCMMatrix" not in str(val_t):
                        setattr(_ad_typing, attr_name, val_t | SSCMMatrix)
            orig_in_mem = getattr(_ad_typing, "_is_in_memory", None)
            if orig_in_mem is not None and not getattr(orig_in_mem, "_sscm_wrapped", False):

                def _is_in_memory_sscm(a: object, /) -> bool:
                    return isinstance(a, SSCMMatrix) or bool(orig_in_mem(a))

                _is_in_memory_sscm._sscm_wrapped = True  # type: ignore[attr-defined]
                _ad_typing._is_in_memory = _is_in_memory_sscm  # type: ignore[attr-defined]
        except Exception:
            pass

        _ensure_numpy_idx = getattr(_ad_index, "_ensure_numpy_idx", lambda fn: fn)
        _sub_disp = getattr(_ad_index, "_subset_dispatch", getattr(_ad_index, "_subset", None))
        if _sub_disp is not None and hasattr(_sub_disp, "registry") and SSCMMatrix not in _sub_disp.registry:

            @_ensure_numpy_idx
            def _subset_sscm(a: SSCMMatrix, subset_idx: Any) -> Any:
                if len(subset_idx) == 1:
                    return a[subset_idx[0]]
                rows, cols = subset_idx
                return a.slice_rect(rows, cols)

            _sub_disp.register(SSCMMatrix)(_subset_sscm)

        asarray = _ad_utils.asarray
        if hasattr(equal, "registry") and SSCMMatrix not in equal.registry:

            @equal.register(SSCMMatrix)
            def _equal_sscm(a: SSCMMatrix, b: Any) -> bool:
                if a.shape != getattr(b, "shape", None):
                    return False
                if not a.has_offset and (not isinstance(b, SSCMMatrix) or not b.has_offset):
                    return bool(equal(a.tocsr(), b.tocsr() if isinstance(b, SSCMMatrix) else b))
                return bool(np.array_equal(a.toarray(), asarray(b), equal_nan=True))

        if hasattr(asarray, "registry") and SSCMMatrix not in asarray.registry:

            @asarray.register(SSCMMatrix)
            def _asarray_sscm(x: SSCMMatrix) -> np.ndarray:
                return x.toarray()

        spec = IOSpec(ENCODING_TYPE, ENCODING_VERSION)

        def _w(f: Any, k: str, v: SSCMMatrix, *, _writer: Any = None, dataset_kwargs: Any = MappingProxyType({})) -> None:
            del _writer, dataset_kwargs
            write_elem(f, k, v)

        def _r(elem: Any, *, _reader: Any = None) -> SSCMMatrix:
            del _reader
            return read_elem(elem)

        def _rp(elem: Any, *, items: Any = None, indices: Any = (slice(None), slice(None))) -> Any:
            del items
            idx = indices if isinstance(indices, tuple) else (indices, slice(None))
            r_sel = idx[0] if len(idx) >= 1 else slice(None)
            c_sel = idx[1] if len(idx) >= 2 else slice(None)
            if bool(elem.attrs.get("transposed", False)):
                return read_elem(elem)[r_sel, c_sel]
            is_sc = isinstance(r_sel, (int, np.integer)) and not isinstance(r_sel, (bool, np.bool_))
            sub = read_rows(elem, [int(r_sel)] if is_sc else r_sel, elem_path="")
            if is_sc:
                return sub[0, c_sel]
            return sub if (isinstance(c_sel, slice) and c_sel == slice(None)) else sub[:, c_sel].copy()

        for mod_name in ("h5py", "zarr"):
            try:
                grp_mod = __import__(mod_name)
                grp_cls = grp_mod.Group
            except Exception:
                continue
            _REGISTRY.register_write(grp_cls, SSCMMatrix, spec)(_w)
            if SSCMMatrixView is not None:
                _REGISTRY.register_write(grp_cls, SSCMMatrixView, spec)(_w)
            _REGISTRY.register_read(grp_cls, spec)(_r)
            _REGISTRY.register_read_partial(grp_cls, spec)(_rp)

        _MINIMAL_ANNDATA_IOSPEC_DONE = True
    except Exception:
        pass


def _zarr_create_u8_1d(grp: Any, name: str, data_mv: memoryview | np.ndarray, *, chunk_len: int) -> None:
    arr = np.frombuffer(data_mv, dtype=np.uint8)
    n = len(arr)
    eff_chunk = _balanced_zarr_chunk_len(n, chunk_len)
    chunks = (max(1, eff_chunk),)
    if name in grp:
        del grp[name]
    import zarr

    z_major = int(str(getattr(zarr, "__version__", "2")).split(".")[0])
    if z_major >= 3:
        ds = grp.create_array(
            name,
            shape=(n,),
            chunks=chunks,
            dtype="uint8",
            **_zarr_v3_u8_create_kwargs(grp),
            overwrite=True,
        )
        if n > 0 and not _write_local_zarr_u8_chunks(ds, memoryview(arr)):
            ds[:] = arr
    else:
        ds = grp.create_dataset(name, shape=(n,), chunks=chunks, dtype="uint8", compressor=None, overwrite=True)
        if n > 0 and not _write_local_zarr_u8_chunks(ds, memoryview(arr)):
            ds[:] = arr


def _resolve_local_zarr_node_dir(node: Any) -> Path | None:
    """Return local filesystem directory backing Zarr group or array `node`, or `None` if non-local."""
    try:
        store = getattr(node, "store", None)
        if store is None or type(store).__name__ not in ("LocalStore", "DirectoryStore"):
            return None
        raw_root = getattr(store, "root", None)
        if raw_root is None:
            raw_root = getattr(store, "path", None)
        if raw_root is None:
            return None
        root_dir = Path(os.fsdecode(raw_root))
        if not root_dir.is_dir():
            return None
        rel = str(getattr(node, "path", getattr(node, "name", ""))).strip("/")
        node_dir = root_dir.joinpath(*rel.split("/")) if rel else root_dir
        return node_dir if node_dir.is_dir() else None
    except Exception:
        return None


def _resolve_local_zarr_dir_u8_1d(
    arr_dir: Path,
    expected_len: int | None = None,
) -> tuple[str, str, int, int] | None:
    """Parse `zarr.json` (v3) or `.zarray` (v2) in `arr_dir` and return `(chunk_parent, prefix, total_len, chunk_len)`."""
    try:
        if not arr_dir.is_dir():
            return None
        v3_meta_path = arr_dir / "zarr.json"
        v2_meta_path = arr_dir / ".zarray"
        if v3_meta_path.is_file():
            meta = json.loads(v3_meta_path.read_bytes())
            if (
                meta.get("zarr_format") != 3
                or meta.get("node_type") != "array"
                or meta.get("data_type") != "uint8"
                or meta.get("storage_transformers")
            ):
                return None
            m_shape = meta.get("shape")
            if not isinstance(m_shape, list) or len(m_shape) != 1:
                return None
            total_len = int(m_shape[0])
            if expected_len is not None and total_len != int(expected_len):
                return None
            cg = meta.get("chunk_grid")
            if not isinstance(cg, dict) or cg.get("name") != "regular":
                return None
            cs = cg.get("configuration", {}).get("chunk_shape")
            if not isinstance(cs, list) or len(cs) != 1 or int(cs[0]) < 1:
                return None
            chunk_len = int(cs[0])
            codecs = meta.get("codecs")
            if (
                not isinstance(codecs, list)
                or len(codecs) != 1
                or not isinstance(codecs[0], dict)
                or codecs[0].get("name") not in ("bytes", "endian")
            ):
                return None
            cke = meta.get("chunk_key_encoding", {"name": "default"})
            if not isinstance(cke, dict):
                return None
            cke_name = cke.get("name", "default")
            if cke_name == "default":
                sep = cke.get("configuration", {}).get("separator", "/")
                if sep == "/":
                    return str(arr_dir / "c"), "", total_len, chunk_len
                if sep == ".":
                    return str(arr_dir), "c.", total_len, chunk_len
                return None
            if cke_name == "v2":
                return str(arr_dir), "", total_len, chunk_len
            return None

        if v2_meta_path.is_file():
            meta = json.loads(v2_meta_path.read_bytes())
            if (
                meta.get("zarr_format") != 2
                or meta.get("dtype") not in ("|u1", "<u1", ">u1", "u1", "uint8")
                or meta.get("compressor") is not None
                or meta.get("filters")
            ):
                return None
            m_shape = meta.get("shape")
            m_chunks = meta.get("chunks")
            if (
                not isinstance(m_shape, list)
                or len(m_shape) != 1
                or not isinstance(m_chunks, list)
                or len(m_chunks) != 1
                or int(m_chunks[0]) < 1
            ):
                return None
            total_len = int(m_shape[0])
            if expected_len is not None and total_len != int(expected_len):
                return None
            return str(arr_dir), "", total_len, int(m_chunks[0])
    except Exception:
        return None
    return None


def _resolve_local_zarr_u8_1d(ds: Any) -> tuple[str, str, int, int] | None:
    """Resolve `(chunk_parent_dir, chunk_file_prefix, total_len, chunk_len)` for a local unfiltered 1D `uint8` Zarr array."""
    shape = getattr(ds, "shape", None)
    if not shape or len(shape) != 1:
        return None
    arr_dir = _resolve_local_zarr_node_dir(ds)
    if arr_dir is None:
        return None
    return _resolve_local_zarr_dir_u8_1d(arr_dir, expected_len=int(shape[0]))


def _read_exact_from_handle(f: BinaryIO, file_off: int, dst_view: memoryview) -> None:
    f.seek(file_off)
    pos = 0
    total = len(dst_view)
    while pos < total:
        got = f.readinto(dst_view[pos:])
        if not got:
            raise OSError(f"Unexpected EOF reading {total} bytes at offset {file_off + pos}")
        pos += got


def _read_zarr_info_slice_into(
    info: tuple[str, str, int, int],
    start_byte: int,
    end_byte: int,
    dst: np.ndarray | memoryview,
    *,
    min_parallel_bytes: int | None = None,
) -> bool:
    lo = int(start_byte)
    hi = int(end_byte)
    nbytes = hi - lo
    if nbytes <= 0:
        return True
    c_parent, f_pref, total_len, chunk_len = info
    if lo < 0 or hi > total_len:
        return False

    par_thr = _PREAD_MIN_BYTES if min_parallel_bytes is None else int(min_parallel_bytes)
    max_workers = min(16, get_num_threads()) if nbytes >= par_thr else 1
    piece_bytes = (
        min(_PREAD_PIECE_BYTES, max(1 << 20, -(-nbytes // max_workers)))
        if max_workers > 1
        else _PREAD_PIECE_BYTES
    )

    c0 = lo // chunk_len
    c1 = (hi - 1) // chunk_len
    tasks: list[tuple[str, int, int, int]] = []
    try:
        for ci in range(c0, c1 + 1):
            c_base = ci * chunk_len
            in_lo = max(lo, c_base) - c_base
            in_hi = min(hi, c_base + chunk_len) - c_base
            c_path = os.path.join(c_parent, f"{f_pref}{ci}")
            if os.path.getsize(c_path) < in_hi:
                return False
            dst_base = (c_base + in_lo) - lo
            need = in_hi - in_lo
            for rel in range(0, need, piece_bytes):
                p_len = min(piece_bytes, need - rel)
                tasks.append((c_path, in_lo + rel, dst_base + rel, p_len))
    except OSError:
        return False

    dst_mv = memoryview(dst).cast("B")[:nbytes]
    nt = min(max_workers, len(tasks))

    try:
        if nt <= 1:
            handles_1t: dict[str, BinaryIO] = {}
            try:
                for c_path, f_off, d_off, p_len in tasks:
                    fh = handles_1t.get(c_path)
                    if fh is None:
                        fh = open(c_path, "rb", buffering=0)  # noqa: SIM115
                        handles_1t[c_path] = fh
                    _read_exact_from_handle(fh, f_off, dst_mv[d_off : d_off + p_len])
            finally:
                for fh in handles_1t.values():
                    try:
                        fh.close()
                    except OSError:
                        pass
            return True

        tls = threading.local()
        opened: list[BinaryIO] = []
        open_lock = threading.Lock()

        def _read_task(task: tuple[str, int, int, int]) -> None:
            c_path, f_off, d_off, p_len = task
            cache: dict[str, BinaryIO] | None = getattr(tls, "cache", None)
            if cache is None:
                cache = {}
                tls.cache = cache
            fh = cache.get(c_path)
            if fh is None:
                fh = open(c_path, "rb", buffering=0)  # noqa: SIM115
                cache[c_path] = fh
                with open_lock:
                    opened.append(fh)
            _read_exact_from_handle(fh, f_off, dst_mv[d_off : d_off + p_len])

        try:
            with ThreadPoolExecutor(max_workers=nt) as pool:
                list(pool.map(_read_task, tasks))
        finally:
            for fh in opened:
                try:
                    fh.close()
                except OSError:
                    pass
        return True
    except Exception:
        return False


def _read_zarr_u8_slice_into(
    ds: Any,
    start_byte: int,
    end_byte: int,
    dst: np.ndarray | memoryview,
    *,
    min_parallel_bytes: int | None = None,
) -> bool:
    """Read `ds[start_byte:end_byte]` directly from local Zarr chunk files into `dst`."""
    if int(end_byte) - int(start_byte) <= 0:
        return True
    info = _resolve_local_zarr_u8_1d(ds)
    if info is None:
        return False
    return _read_zarr_info_slice_into(info, start_byte, end_byte, dst, min_parallel_bytes=min_parallel_bytes)


def _read_zarr_u8_coalesced_spans(
    ds: Any,
    spans: Sequence[tuple[int, int]],
) -> list[np.ndarray] | None:
    """Read coalesced `(start_byte, end_byte)` spans directly from local Zarr chunk files, or return `None`."""
    if not spans:
        return []
    info = _resolve_local_zarr_u8_1d(ds)
    if info is None:
        return None
    c_parent, f_pref, total_len, chunk_len = info

    chunk_info_cache: dict[int, tuple[str, int]] = {}
    tasks: list[tuple[int, str, int, int, int]] = []
    total_bytes = 0
    try:
        for si, (raw_lo, raw_hi) in enumerate(spans):
            lo, hi = int(raw_lo), int(raw_hi)
            if lo < 0 or hi > total_len or hi < lo:
                return None
            if hi == lo:
                continue
            total_bytes += hi - lo
            c0 = lo // chunk_len
            c1 = (hi - 1) // chunk_len
            for ci in range(c0, c1 + 1):
                cached = chunk_info_cache.get(ci)
                if cached is None:
                    c_path = os.path.join(c_parent, f"{f_pref}{ci}")
                    cached = (c_path, os.path.getsize(c_path))
                    chunk_info_cache[ci] = cached
                c_path, st_sz = cached
                c_base = ci * chunk_len
                in_lo = max(lo, c_base) - c_base
                in_hi = min(hi, c_base + chunk_len) - c_base
                if st_sz < in_hi:
                    return None
                dst_base = (c_base + in_lo) - lo
                need = in_hi - in_lo
                for rel in range(0, need, _PREAD_PIECE_BYTES):
                    p_len = min(_PREAD_PIECE_BYTES, need - rel)
                    tasks.append((si, c_path, in_lo + rel, dst_base + rel, p_len))
    except OSError:
        return None

    out_buffers = [np.empty(int(hi) - int(lo), dtype=np.uint8) for lo, hi in spans]
    if not tasks:
        return out_buffers
    out_views = [memoryview(b) for b in out_buffers]
    nt = min(16, get_num_threads(), len(tasks)) if (total_bytes >= 65536 and len(tasks) >= 2) else 1

    try:
        if nt <= 1:
            handles_1t: dict[str, BinaryIO] = {}
            try:
                for si, c_path, f_off, d_off, p_len in tasks:
                    fh = handles_1t.get(c_path)
                    if fh is None:
                        fh = open(c_path, "rb", buffering=0)  # noqa: SIM115
                        handles_1t[c_path] = fh
                    _read_exact_from_handle(fh, f_off, out_views[si][d_off : d_off + p_len])
            finally:
                for fh in handles_1t.values():
                    try:
                        fh.close()
                    except OSError:
                        pass
            return out_buffers

        tls = threading.local()
        opened: list[BinaryIO] = []
        open_lock = threading.Lock()

        def _read_span_task(task: tuple[int, str, int, int, int]) -> None:
            si, c_path, f_off, d_off, p_len = task
            cache: dict[str, BinaryIO] | None = getattr(tls, "cache", None)
            if cache is None:
                cache = {}
                tls.cache = cache
            fh = cache.get(c_path)
            if fh is None:
                fh = open(c_path, "rb", buffering=0)  # noqa: SIM115
                cache[c_path] = fh
                with open_lock:
                    opened.append(fh)
            _read_exact_from_handle(fh, f_off, out_views[si][d_off : d_off + p_len])

        try:
            with ThreadPoolExecutor(max_workers=nt) as pool:
                list(pool.map(_read_span_task, tasks))
        finally:
            for fh in opened:
                try:
                    fh.close()
                except OSError:
                    pass
        return out_buffers
    except Exception:
        return None


def _read_h5_store(
    grp: Any,
    *,
    verify_checksum: bool = True,
    validate: bool = False,
) -> Store:
    ds_data = grp["data"]
    ds_aux = grp["aux"]
    d_size = int(ds_data.shape[0])
    a_size = int(ds_aux.shape[0])

    # Check weakref RAM deduplication cache keyed by `(file_id_hash, dataset_offset_or_objno)`
    cache_key: tuple[int, int] | None = None
    try:
        fid_hash = hash(grp.file.id)
        off_id = ds_data.id.get_offset()
        if off_id is None or int(off_id) <= 0:
            import h5py

            off_id = int(h5py.h5o.get_info(ds_data.id).addr)
        if off_id is not None and int(off_id) > 0:
            cache_key = (fid_hash, int(off_id))
            ref = _H5_READ_CACHE.get(cache_key)
            if ref is not None:
                cached_st = ref()
                if (
                    cached_st is not None
                    and not cached_st.closed
                    and cached_st.data_bytes == d_size
                    and cached_st.aux_bytes == a_size
                ):
                    if validate:
                        cached_st.validate()
                    return cached_st
    except Exception:
        cache_key = None

    _memory.check(
        d_size + a_size,
        lambda: f"Reading SSCMMatrix Store from HDF5 ({d_size + a_size:,} compressed bytes)",
        _memory.READ_ADVICE,
    )

    data_arr = read_h5_into_padded_u8(ds_data, PAD_BYTES, min_bytes=_PREAD_MIN_BYTES)
    aux_arr = read_h5_into_padded_u8(ds_aux, PAD_BYTES, min_bytes=_PREAD_MIN_BYTES)

    st = Store(
        data_arr,
        aux_arr,
        data_logical_len=d_size,
        aux_logical_len=a_size,
        verify_checksum=verify_checksum,
        validate=validate,
    )
    if cache_key is not None:
        _H5_READ_CACHE[cache_key] = weakref.ref(st)
    return st


def _read_zarr_store(
    grp: Any,
    *,
    verify_checksum: bool = True,
    validate: bool = False,
) -> Store:
    uid = grp.attrs.get("sscm_store_uid", None)
    root_id = id(getattr(grp, "store", grp))
    if isinstance(uid, str):
        ref = _ZARR_READ_CACHE.get((root_id, uid))
        if ref is not None:
            cached = ref()
            if cached is not None and not cached.closed:
                if validate:
                    cached.validate()
                return cached

    # Fast local filesystem path: resolve `data` and `aux` directories directly without Zarr `AsyncGroup.getitem`!
    grp_dir = _resolve_local_zarr_node_dir(grp)
    if grp_dir is not None:
        src_dir = grp_dir
        if not (grp_dir / "data").is_dir() and "sscm_store_ref" in grp.attrs:
            ref_rel = str(grp.attrs["sscm_store_ref"]).strip("/")
            raw_root = getattr(grp.store, "root", None) or getattr(grp.store, "path", None)
            if raw_root is not None and ref_rel:
                src_dir = Path(os.fsdecode(raw_root)).joinpath(*ref_rel.split("/"))
        d_info = _resolve_local_zarr_dir_u8_1d(src_dir / "data")
        a_info = _resolve_local_zarr_dir_u8_1d(src_dir / "aux")
        if d_info is not None and a_info is not None:
            d_sz = d_info[2]
            a_sz = a_info[2]
            _memory.check(
                d_sz + a_sz,
                lambda: f"Reading SSCMMatrix Store from Zarr ({d_sz + a_sz:,} compressed bytes)",
                _memory.READ_ADVICE,
            )
            d_arr = np.empty(d_sz + PAD_BYTES, dtype=np.uint8)
            d_arr[d_sz:] = 0
            a_arr = np.empty(a_sz + PAD_BYTES, dtype=np.uint8)
            a_arr[a_sz:] = 0
            if (
                _read_zarr_info_slice_into(d_info, 0, d_sz, d_arr[:d_sz], min_parallel_bytes=_PREAD_MIN_BYTES)
                and _read_zarr_info_slice_into(a_info, 0, a_sz, a_arr[:a_sz], min_parallel_bytes=_PREAD_MIN_BYTES)
            ):
                st_local = Store(
                    d_arr,
                    a_arr,
                    data_logical_len=d_sz,
                    aux_logical_len=a_sz,
                    verify_checksum=verify_checksum,
                    validate=validate,
                )
                if isinstance(uid, str):
                    _ZARR_READ_CACHE[(root_id, uid)] = weakref.ref(st_local)
                return st_local

    # Resolve optional deduplicated sibling reference (`sscm_store_ref`) within the same Zarr store
    src_grp = grp
    if "data" not in grp and "sscm_store_ref" in grp.attrs:
        ref_path = str(grp.attrs["sscm_store_ref"]).lstrip("/")
        import zarr

        root = zarr.open_group(store=grp.store, mode="r")
        src_grp = root[ref_path]

    ds_data = src_grp["data"]
    ds_aux = src_grp["aux"]
    d_size = int(ds_data.shape[0])
    a_size = int(ds_aux.shape[0])

    _memory.check(
        d_size + a_size,
        lambda: f"Reading SSCMMatrix Store from Zarr ({d_size + a_size:,} compressed bytes)",
        _memory.READ_ADVICE,
    )

    data_arr = np.empty(d_size + PAD_BYTES, dtype=np.uint8)
    data_arr[d_size:] = 0
    if d_size > 0 and not _read_zarr_u8_slice_into(ds_data, 0, d_size, data_arr[:d_size], min_parallel_bytes=_PREAD_MIN_BYTES):
        chunk_len = int(ds_data.chunks[0]) if getattr(ds_data, "chunks", None) else _ZARR_CHUNK_BYTES
        chunk_len = max(chunk_len, 64 << 10)
        spans = [(lo, min(lo + chunk_len, d_size)) for lo in range(0, d_size, chunk_len)]
        nt = min(16, get_num_threads(), len(spans))
        if nt <= 1:
            data_arr[:d_size] = ds_data[:]
        else:
            def _load_span(sp_pair: tuple[int, int]) -> None:
                lo, hi = sp_pair
                data_arr[lo:hi] = ds_data[lo:hi]

            with ThreadPoolExecutor(max_workers=nt) as ex:
                list(ex.map(_load_span, spans))

    aux_arr = np.empty(a_size + PAD_BYTES, dtype=np.uint8)
    aux_arr[a_size:] = 0
    if a_size > 0 and not _read_zarr_u8_slice_into(ds_aux, 0, a_size, aux_arr[:a_size], min_parallel_bytes=_PREAD_MIN_BYTES):
        aux_arr[:a_size] = np.asarray(ds_aux[:], dtype=np.uint8)
    st = Store(
        data_arr,
        aux_arr,
        data_logical_len=d_size,
        aux_logical_len=a_size,
        verify_checksum=verify_checksum,
        validate=validate,
    )
    if isinstance(uid, str):
        _ZARR_READ_CACHE[(root_id, uid)] = weakref.ref(st)
    return st


# ---------------------------------------------------------------------------
# Pipeline & Offset Serialization Helpers (HDF5 & Zarr uniform group layout)
# ---------------------------------------------------------------------------


_DICT_VEC_ENCODING = "svec_dac_v1"
_DICT_VEC_MAGIC = b"SSCMSV01"


def _write_array(grp: Any, name: str, arr: np.ndarray) -> None:
    a = np.ascontiguousarray(arr)
    if name in grp:
        del grp[name]
    if _is_zarr_group(grp):
        import zarr

        z_major = int(str(getattr(zarr, "__version__", "2")).split(".")[0])
        chunks = a.shape if a.size > 0 else (1,) * max(a.ndim, 1)
        if z_major >= 3:
            ds = grp.create_array(name, shape=a.shape, chunks=chunks, dtype=str(a.dtype), compressors=(), overwrite=True)
            if a.size > 0:
                ds[...] = a
        else:
            grp.create_dataset(name, data=a, shape=a.shape, chunks=chunks, dtype=a.dtype, compressor=None, overwrite=True)
    else:
        grp.create_dataset(name, data=a)


def _read_array(grp: Any, name: str, *, row_sel: np.ndarray | slice | None = None) -> np.ndarray:
    ds = grp[name]
    if row_sel is None or len(ds.shape) == 0:
        return np.asarray(ds[...])
    if isinstance(row_sel, slice):
        return np.asarray(ds[row_sel])

    r_arr = np.asarray(row_sel, dtype=np.int64)
    m_out = len(r_arr)
    n_tot = int(ds.shape[0])
    if m_out == 0:
        return np.zeros((0, *ds.shape[1:]), dtype=ds.dtype)
    if n_tot <= 4096 or m_out * 16 >= n_tot:
        return np.asarray(ds[...])[r_arr]

    u_idx, inv_idx = np.unique(r_arr, return_inverse=True)
    spans: list[tuple[int, int, int, int]] = []
    cur_lo = int(u_idx[0])
    cur_hi = cur_lo + 1
    u_lo = 0
    for ui in range(1, len(u_idx)):
        ri = int(u_idx[ui])
        if ri - cur_hi <= 512:
            cur_hi = ri + 1
        else:
            spans.append((cur_lo, cur_hi, u_lo, ui))
            cur_lo, cur_hi, u_lo = ri, ri + 1, ui
    spans.append((cur_lo, cur_hi, u_lo, len(u_idx)))

    u_vals = np.empty((len(u_idx), *ds.shape[1:]), dtype=ds.dtype)
    for slo, shi, ulo, uhi in spans:
        blk = np.asarray(ds[slo:shi])
        u_vals[ulo:uhi] = blk[u_idx[ulo:uhi] - slo]
    return u_vals[inv_idx]


def _write_row_vec(grp: Any, name: str, vec: RowVec) -> None:
    v = vec.compact() if isinstance(vec, DictVec) and vec.is_view else (vec if isinstance(vec, DictVec) else _make_row_vec(vec))
    if not isinstance(v, DictVec):
        _write_array(grp, name, v)
        return

    if _is_zarr_group(grp):
        _zarr_create_u8_1d(grp, name, memoryview(v.blob), chunk_len=_ZARR_CHUNK_BYTES)
        grp[name].attrs["sscm_vec_encoding"] = _DICT_VEC_ENCODING
    else:
        if name in grp:
            del grp[name]
        ds = grp.create_dataset(name, data=v.blob)
        ds.attrs["sscm_vec_encoding"] = _DICT_VEC_ENCODING


def _swar_esc_mask_np(w: np.ndarray, b_sh: int) -> np.ndarray:
    if b_sh == 0:
        return w
    if b_sh == 1:
        return w & (w >> np.uint64(1)) & np.uint64(0x5555555555555555)
    if b_sh == 2:
        t = w & (w >> np.uint64(1))
        return t & (t >> np.uint64(2)) & np.uint64(0x1111111111111111)
    t = w & (w >> np.uint64(1))
    t = t & (t >> np.uint64(2))
    return t & (t >> np.uint64(4)) & np.uint64(0x0101010101010101)


def _popcount64_np(x: np.ndarray) -> np.ndarray:
    v = x - ((x >> np.uint64(1)) & np.uint64(0x5555555555555555))
    v = (v & np.uint64(0x3333333333333333)) + ((v >> np.uint64(2)) & np.uint64(0x3333333333333333))
    v = (v + (v >> np.uint64(4))) & np.uint64(0x0F0F0F0F0F0F0F0F)
    return ((v * np.uint64(0x0101010101010101)) >> np.uint64(56)).astype(np.uint64)


def _read_bytes_at_offsets(
    ds: Any, is_zarr: bool, prefix: np.ndarray, byte_offs: np.ndarray, elem_width: int, max_gap_bytes: int
) -> np.ndarray:
    """Coalesce sorted byte intervals `[off, off + elem_width)` (`elem_width` in `{4, 8}`) and return `<u4`/`<u8`."""
    dt = "<u4" if elem_width == 4 else "<u8"
    if len(byte_offs) == 0:
        return np.empty(0, dtype=dt)
    u_off, inv = np.unique(byte_offs.astype(np.int64), return_inverse=True)
    probe_n = len(prefix)
    if int(u_off[-1]) + elem_width <= probe_n:
        pmv = memoryview(prefix)
        out_u = np.array([int.from_bytes(pmv[int(o) : int(o) + elem_width], "little") for o in u_off], dtype=dt)
        return out_u[inv]

    spans: list[tuple[int, int, int, int]] = []
    cur_lo = int(u_off[0])
    cur_hi = cur_lo + elem_width
    u_lo = 0
    for ui in range(1, len(u_off)):
        o_i = int(u_off[ui])
        e_i = o_i + elem_width
        if o_i - cur_hi <= max_gap_bytes and (e_i - cur_lo) <= _PREAD_PIECE_BYTES:
            cur_hi = e_i
        else:
            spans.append((cur_lo, cur_hi, u_lo, ui))
            cur_lo, cur_hi, u_lo = o_i, e_i, ui
    spans.append((cur_lo, cur_hi, u_lo, len(u_off)))

    byte_spans = [(blo, bhi) for blo, bhi, _, _ in spans]
    raw_bufs = _read_zarr_u8_coalesced_spans(ds, byte_spans) if is_zarr else read_h5_coalesced_spans(ds, byte_spans)
    s_bufs: list[bytes | np.ndarray] = (
        list(raw_bufs) if raw_bufs is not None else [np.asarray(ds[blo:bhi], dtype=np.uint8) for blo, bhi in byte_spans]
    )
    out_u = np.empty(len(u_off), dtype=dt)
    for si, (blo, _, ulo, uhi) in enumerate(spans):
        bmv = memoryview(s_bufs[si])
        local_offs = u_off[ulo:uhi] - blo
        for k_i, lo_k in enumerate(local_offs):
            out_u[ulo + k_i] = int.from_bytes(bmv[int(lo_k) : int(lo_k) + elem_width], "little")
    return out_u[inv]


def _read_fixed_codes(
    ds: Any, is_zarr: bool, prefix: np.ndarray, sec_off: int, idx: np.ndarray, k: int, max_gap_bytes: int
) -> np.ndarray:
    if len(idx) == 0:
        return np.empty(0, dtype=np.uint32)
    pos = idx.astype(np.uint64) * np.uint64(k)
    boff = np.int64(sec_off) + (pos >> np.uint64(3)).astype(np.int64)
    raw32 = _read_bytes_at_offsets(ds, is_zarr, prefix, boff, 4, max_gap_bytes)
    sh = (pos & np.uint64(7)).astype(np.uint32)
    return (raw32 >> sh) & np.uint32((1 << k) - 1)


def _read_row_vec(
    grp: Any, name: str, *, row_sel: np.ndarray | slice | None = None, max_gap_bytes: int = 65536
) -> RowVec:
    ds = grp[name]
    if str(ds.attrs.get("sscm_vec_encoding", "")) != _DICT_VEC_ENCODING:
        arr = _read_array(grp, name, row_sel=row_sel)
        return _make_row_vec(arr) if row_sel is None else _ro_f64(arr)

    total_len = int(ds.shape[0])
    if total_len < 136:
        raise CorruptFormatError(f"Truncated SSCMSV01 dataset ({total_len} bytes)")

    is_zarr = _is_zarr_group(grp)
    nt = get_num_threads()

    if row_sel is None or total_len <= 131072:
        if is_zarr:
            blob = np.empty(total_len, dtype=np.uint8)
            if not _read_zarr_u8_slice_into(ds, 0, total_len, blob, min_parallel_bytes=_PREAD_MIN_BYTES):
                chunk_len = int(ds.chunks[0]) if getattr(ds, "chunks", None) else _ZARR_CHUNK_BYTES
                chunk_len = max(chunk_len, 64 << 10)
                z_spans = [(lo, min(lo + chunk_len, total_len)) for lo in range(0, total_len, chunk_len)]
                z_nt = min(16, nt, len(z_spans))
                if z_nt <= 1:
                    blob[:] = np.asarray(ds[:], dtype=np.uint8)
                else:
                    def _load_z(sp_pair: tuple[int, int]) -> None:
                        lo, hi = sp_pair
                        blob[lo:hi] = ds[lo:hi]

                    with ThreadPoolExecutor(max_workers=z_nt) as ex:
                        list(ex.map(_load_z, z_spans))
        else:
            blob = read_h5_into_padded_u8(ds, 0, min_bytes=_PREAD_MIN_BYTES)

        M.svec_validate(blob)
        dv = DictVec(blob, _trusted=True)
        return dv if row_sel is None else dv[row_sel]

    probe_n = min(total_len, 8192)
    prefix = np.empty(probe_n, dtype=np.uint8)
    if is_zarr and _read_zarr_u8_slice_into(ds, 0, probe_n, prefix, min_parallel_bytes=_PREAD_MIN_BYTES):
        pass
    elif not is_zarr and read_h5_contiguous_slice_into(ds, 0, probe_n, prefix, min_bytes=0):
        pass
    else:
        prefix[:] = ds[:probe_n]

    hdr = memoryview(prefix)[:64]
    if bytes(hdr[:8]) != _DICT_VEC_MAGIC:
        raise CorruptFormatError("Invalid SSCMSV01 header magic")
    N = int.from_bytes(hdr[8:16], "little")
    U = int.from_bytes(hdr[16:20], "little")
    mode = int(hdr[20])
    b0 = int(hdr[21])
    b1 = int(hdr[22])
    b2 = int(hdr[23])
    n1 = int.from_bytes(hdr[24:32], "little")
    n2 = int.from_bytes(hdr[32:40], "little")
    l0_off = int.from_bytes(hdr[40:48], "little")
    rk0_off = int.from_bytes(hdr[48:56], "little")
    l1_off = int.from_bytes(hdr[56:64], "little")
    if N > (1 << 48) or U < 1 or U > 65536 or l0_off != 64 + U * 8:
        raise CorruptFormatError("Corrupt SSCMSV01 header layout")

    if mode == 0:
        if U != 1 or b0 != 0 or b1 != 0 or b2 != 0 or n1 != 0 or n2 != 0:
            raise CorruptFormatError("Corrupt SSCMSV01 CONST header")
        exp_rk0, exp_l1, exp_tot = l0_off, l0_off, l0_off + 64
    elif mode == 1:
        if not (1 <= b0 <= 16) or b1 != 0 or b2 != 0 or n1 != 0 or n2 != 0:
            raise CorruptFormatError("Corrupt SSCMSV01 FIXED header")
        bw0 = 0 if N == 0 else ((N * b0 + 63) >> 6)
        exp_rk0 = l0_off + bw0 * 8
        exp_l1 = exp_rk0
        exp_tot = exp_l1 + 64
    elif mode == 2:
        if b0 not in (1, 2, 4, 8) or not (1 <= b1 <= 16) or b2 != 0 or n1 > N or n2 != 0 or N > 0xFFFFFFFF:
            raise CorruptFormatError("Corrupt SSCMSV01 DAC2 header")
        bw0 = 0 if N == 0 else ((N * b0 + 63) >> 6)
        rkw0 = (bw0 + 3) >> 2
        bw1 = 0 if n1 == 0 else ((n1 * b1 + 63) >> 6)
        exp_rk0 = l0_off + bw0 * 8
        exp_l1 = exp_rk0 + rkw0 * 8
        exp_tot = exp_l1 + bw1 * 8 + 64
    elif mode == 3:
        if (
            b0 not in (1, 2, 4)
            or b1 not in (1, 2, 4, 8)
            or not (1 <= b2 <= 16)
            or n1 > N
            or n2 > n1
            or N > 0xFFFFFFFF
        ):
            raise CorruptFormatError("Corrupt SSCMSV01 DAC3 header")
        bw0 = 0 if N == 0 else ((N * b0 + 63) >> 6)
        rkw0 = (bw0 + 3) >> 2
        bw1 = 0 if n1 == 0 else ((n1 * b1 + 63) >> 6)
        rkw1 = (bw1 + 3) >> 2
        bw2 = 0 if n2 == 0 else ((n2 * b2 + 63) >> 6)
        exp_rk0 = l0_off + bw0 * 8
        exp_l1 = exp_rk0 + rkw0 * 8
        exp_tot = exp_l1 + bw1 * 8 + rkw1 * 8 + bw2 * 8 + 64
    else:
        raise CorruptFormatError(f"Unknown SSCMSV01 mode={mode}")

    if rk0_off != exp_rk0 or l1_off != exp_l1 or total_len != exp_tot:
        raise CorruptFormatError("Corrupt SSCMSV01 section offsets or length")

    if isinstance(row_sel, slice):
        s_start, s_stop, s_step = row_sel.indices(N)
        r_arr = np.arange(s_start, s_stop, s_step, dtype=np.int64)
    else:
        r_arr = np.asarray(row_sel, dtype=np.int64)
        if len(r_arr) > 0:
            r_arr = np.where(r_arr < 0, r_arr + N, r_arr)
            if int(r_arr.min()) < 0 or int(r_arr.max()) >= N:
                raise IndexError("row_sel index out of bounds for SSCMSV01 vector")
    m_out = len(r_arr)
    if m_out == 0:
        return _ro_f64(np.zeros(0, dtype=np.float64))

    if l0_off <= probe_n:
        dict_bytes = prefix[64:l0_off]
    else:
        dict_bytes = np.empty(U * 8, dtype=np.uint8)
        got = probe_n - 64
        dict_bytes[:got] = prefix[64:probe_n]
        if is_zarr and _read_zarr_u8_slice_into(ds, probe_n, l0_off, dict_bytes[got:], min_parallel_bytes=_PREAD_MIN_BYTES):
            pass
        elif not is_zarr and read_h5_contiguous_slice_into(ds, probe_n, l0_off, dict_bytes[got:], min_bytes=0):
            pass
        else:
            dict_bytes[got:] = ds[probe_n:l0_off]

    if mode == 0:
        codes_u16 = np.zeros(m_out, dtype=np.uint16)
    elif mode == 1:
        codes_u16 = _read_fixed_codes(ds, is_zarr, prefix, l0_off, r_arr, b0, max_gap_bytes).astype(np.uint16)
    else:
        b0_sh = {1: 0, 2: 1, 4: 2, 8: 3}[b0]
        w0_sh = 6 - b0_sh
        esc0 = np.uint64((1 << b0) - 1)
        ru = r_arr.astype(np.uint64)
        wi0 = ru >> np.uint64(w0_sh)
        lane_sh0 = (ru & np.uint64((1 << w0_sh) - 1)) << np.uint64(b0_sh)
        w0 = _read_bytes_at_offsets(ds, is_zarr, prefix, np.int64(l0_off) + (wi0 << np.uint64(3)).astype(np.int64), 8, max_gap_bytes)
        v0 = (w0 >> lane_sh0) & esc0
        codes_u32 = v0.astype(np.uint32)

        esc_pos0 = np.flatnonzero(v0 == esc0)
        if len(esc_pos0) > 0:
            wi0_e = wi0[esc_pos0]
            w0_e = w0[esc_pos0]
            lsh0_e = lane_sh0[esc_pos0]
            rke0 = _read_bytes_at_offsets(
                ds, is_zarr, prefix, np.int64(rk0_off) + ((wi0_e >> np.uint64(2)) << np.uint64(3)).astype(np.int64), 8, max_gap_bytes
            )
            sub_sh0 = np.uint64(32) + ((wi0_e & np.uint64(3)) << np.uint64(3))
            base0 = (rke0 & np.uint64(0xFFFFFFFF)) + ((rke0 >> sub_sh0) & np.uint64(0xFF))
            low_m0 = (np.uint64(1) << lsh0_e) - np.uint64(1)
            idx1 = base0 + _popcount64_np(_swar_esc_mask_np(w0_e, b0_sh) & low_m0)
            if int(idx1.max()) >= n1:
                raise CorruptFormatError("Corrupt SSCMSV01 Level-1 escape index")

            if mode == 2:
                c1 = np.uint32(esc0) + _read_fixed_codes(ds, is_zarr, prefix, l1_off, idx1, b1, max_gap_bytes)
                codes_u32[esc_pos0] = c1
            else:
                b1_sh = {1: 0, 2: 1, 4: 2, 8: 3}[b1]
                w1_sh = 6 - b1_sh
                esc1 = np.uint64((1 << b1) - 1)
                bw1 = 0 if n1 == 0 else ((n1 * b1 + 63) >> 6)
                rkw1 = (bw1 + 3) >> 2
                rk1_off = l1_off + bw1 * 8
                l2_off = rk1_off + rkw1 * 8

                wi1 = idx1 >> np.uint64(w1_sh)
                lane_sh1 = (idx1 & np.uint64((1 << w1_sh) - 1)) << np.uint64(b1_sh)
                w1 = _read_bytes_at_offsets(
                    ds, is_zarr, prefix, np.int64(l1_off) + (wi1 << np.uint64(3)).astype(np.int64), 8, max_gap_bytes
                )
                v1 = (w1 >> lane_sh1) & esc1
                c1 = np.uint32(esc0) + v1.astype(np.uint32)

                esc_pos1 = np.flatnonzero(v1 == esc1)
                if len(esc_pos1) > 0:
                    wi1_e = wi1[esc_pos1]
                    w1_e = w1[esc_pos1]
                    lsh1_e = lane_sh1[esc_pos1]
                    rke1 = _read_bytes_at_offsets(
                        ds, is_zarr, prefix, np.int64(rk1_off) + ((wi1_e >> np.uint64(2)) << np.uint64(3)).astype(np.int64), 8, max_gap_bytes
                    )
                    sub_sh1 = np.uint64(32) + ((wi1_e & np.uint64(3)) << np.uint64(3))
                    base1 = (rke1 & np.uint64(0xFFFFFFFF)) + ((rke1 >> sub_sh1) & np.uint64(0xFF))
                    low_m1 = (np.uint64(1) << lsh1_e) - np.uint64(1)
                    idx2 = base1 + _popcount64_np(_swar_esc_mask_np(w1_e, b1_sh) & low_m1)
                    if len(idx2) > 0 and int(idx2.max()) >= n2:
                        raise CorruptFormatError("Corrupt SSCMSV01 Level-2 escape index")
                    c2 = np.uint32(esc0 + esc1) + _read_fixed_codes(ds, is_zarr, prefix, l2_off, idx2, b2, max_gap_bytes)
                    c1[esc_pos1] = c2
                codes_u32[esc_pos0] = c1
        codes_u16 = np.where(codes_u32 < U, codes_u32, 0).astype(np.uint16)

    is_svec, sb = M.svec_wrap_codes(dict_bytes, int(U), np.ascontiguousarray(codes_u16, dtype=np.uint16))
    if is_svec:
        return DictVec(np.frombuffer(sb, dtype=np.uint8), _trusted=True)
    return _ro_f64(np.frombuffer(sb, dtype=np.float64))


def _create_subgroup(grp: Any, name: str) -> Any:
    if name in grp:
        del grp[name]
    return grp.create_group(name)


def _write_offset(grp: Any, off: OffsetTerm) -> None:
    if isinstance(off, LowRankOffset):
        grp.attrs["offset_kind"] = "low_rank"
        _write_array(grp, "u", off.u)
        _write_array(grp, "v", off.v)
    elif isinstance(off, GroupOffset):
        grp.attrs["offset_kind"] = "group"
        _write_array(grp, "group_id", off.group_id)
        _write_array(grp, "table", off.table)
        grp.attrs["has_row_scale"] = bool(off.row_scale is not None)
        if off.row_scale is not None:
            _write_row_vec(grp, "row_scale", off.row_scale)
    else:
        grp.attrs["offset_kind"] = "composite"
        grp.attrs["n_terms"] = int(len(off.terms))
        for idx, t in enumerate(off.terms):
            sub = _create_subgroup(grp, f"term_{idx}")
            _write_offset(sub, t)


def _read_offset(grp: Any, *, row_sel: np.ndarray | slice | None = None, max_gap_bytes: int = 65536) -> OffsetTerm:
    kind = str(grp.attrs["offset_kind"])
    if kind == "low_rank":
        return LowRankOffset(_read_array(grp, "u", row_sel=row_sel), _read_array(grp, "v"))
    if kind == "group":
        gid = _read_array(grp, "group_id", row_sel=row_sel)
        tab = _read_array(grp, "table")
        rs = (
            _read_row_vec(grp, "row_scale", row_sel=row_sel, max_gap_bytes=max_gap_bytes)
            if bool(grp.attrs.get("has_row_scale", False))
            else None
        )
        return GroupOffset(gid, tab, rs)
    if kind == "composite":
        n_terms = int(grp.attrs["n_terms"])
        terms = tuple(_read_offset(grp[f"term_{i}"], row_sel=row_sel, max_gap_bytes=max_gap_bytes) for i in range(n_terms))
        return CompositeOffset(terms)  # type: ignore[arg-type]
    raise CorruptFormatError(f"Unknown serialized SSCM offset_kind={kind!r}")


def _write_single_pipeline(grp: Any, pipe: TransformPipeline) -> None:
    grp.attrs["dtype"] = str(pipe.dtype)
    grp.attrs["n_ops"] = int(len(pipe.ops))
    if pipe.ops:
        op_names = [OP_NAMES[op.code] for op in pipe.ops]
        grp.attrs["op_names"] = op_names
        _write_array(grp, "op_args", np.array([op.arg for op in pipe.ops], dtype=np.float64))
        _write_array(grp, "op_args2", np.array([op.arg2 for op in pipe.ops], dtype=np.float64))
        for i, op in enumerate(pipe.ops):
            if op.vec is not None:
                if op.code == M.OP_COLMUL:
                    _write_array(grp, f"op_vec_{i}", np.asarray(op.vec, dtype=np.float64))
                else:
                    _write_row_vec(grp, f"op_vec_{i}", op.vec)

    grp.attrs["has_r_post"] = bool(pipe.r_post is not None)
    if pipe.r_post is not None:
        _write_row_vec(grp, "r_post", pipe.r_post)

    grp.attrs["has_c_post"] = bool(pipe.c_post is not None)
    if pipe.c_post is not None:
        _write_array(grp, "c_post", pipe.c_post)

    grp.attrs["has_offset"] = bool(pipe.offset is not None)
    if pipe.offset is not None:
        off_grp = _create_subgroup(grp, "offset")
        _write_offset(off_grp, pipe.offset)


def _parse_stored_view_dtype(raw_dt: Any) -> np.dtype:
    try:
        dt = np.dtype(str(raw_dt))
        TransformPipeline(dtype=dt)
        return dt
    except (TypeError, ValueError) as exc:
        raise CorruptFormatError(f"Unsupported or corrupt serialized SSCM view dtype {raw_dt!r}") from exc


def _finalize_read_pipe(p: TransformPipeline, mv_st: int) -> TransformPipeline:
    return p._materialize_quantization(max_value=mv_st) if p.dtype == np.dtype("bool") else p


def _read_single_pipeline(
    grp: Any, *, row_sel: np.ndarray | slice | None = None, max_gap_bytes: int = 65536
) -> TransformPipeline:
    dt = _parse_stored_view_dtype(grp.attrs["dtype"])
    n_ops = int(grp.attrs.get("n_ops", 0))
    ops: list[NonzeroOp] = []
    if n_ops > 0:
        op_names = list(grp.attrs["op_names"])
        op_args = _read_array(grp, "op_args")
        op_args2 = _read_array(grp, "op_args2")
        for i in range(n_ops):
            nm = str(op_names[i])
            if nm not in NAME_TO_OP:
                raise CorruptFormatError(f"Unknown serialized SSCM op name {nm!r}")
            code = NAME_TO_OP[nm]
            vec_key = f"op_vec_{i}"
            vec: RowVec | None = None
            if vec_key in grp:
                if code == M.OP_COLMUL:
                    vec = _read_array(grp, vec_key)
                else:
                    vec = _read_row_vec(grp, vec_key, row_sel=row_sel, max_gap_bytes=max_gap_bytes)
            ops.append(NonzeroOp(code, float(op_args[i]), float(op_args2[i]), vec))

    r_post = (
        _read_row_vec(grp, "r_post", row_sel=row_sel, max_gap_bytes=max_gap_bytes)
        if bool(grp.attrs.get("has_r_post", False))
        else None
    )

    c_post = _read_array(grp, "c_post") if bool(grp.attrs.get("has_c_post", False)) else None

    offset = (
        _read_offset(grp["offset"], row_sel=row_sel, max_gap_bytes=max_gap_bytes)
        if bool(grp.attrs.get("has_offset", False))
        else None
    )

    try:
        return TransformPipeline(tuple(ops), r_post, c_post, offset, dt)
    except ValueError as exc:
        raise CorruptFormatError(f"Invalid serialized SSCM pipeline metadata: {exc}") from exc


def _deserialize_pipeline_group(
    p_grp: Any | None,
    *,
    dt: np.dtype,
    mv_st: int,
    row_sel: slice | np.ndarray | None = None,
    c_norm: np.ndarray | None = None,
    max_gap_bytes: int = 65536,
) -> tuple[tuple[TransformPipeline, ...], np.ndarray | None, tuple[np.ndarray, ...] | None]:
    """Deserialize single- or multi-formula HDF5/Zarr `pipeline` group with optional `(row_sel, c_norm)` slicing."""
    if p_grp is None:
        p0 = _finalize_read_pipe(TransformPipeline(dtype=_parse_stored_view_dtype(dt)), mv_st)
        if c_norm is not None:
            p0 = p0.slice_pipeline(None, c_norm, trusted=True)
        return (p0,), None, None

    n_pipes = int(p_grp.attrs.get("n_pipes", 1))
    if n_pipes == 1:
        p0 = _finalize_read_pipe(
            _read_single_pipeline(p_grp, row_sel=row_sel, max_gap_bytes=max_gap_bytes),
            mv_st,
        )
        if c_norm is not None:
            p0 = p0.slice_pipeline(None, c_norm, trusted=True)
        return (p0,), None, None

    if row_sel is None:
        por = _read_array(p_grp, "pipe_of_row").astype(np.int32, copy=False)
        por.setflags(write=False)
        pipes_l: list[TransformPipeline] = []
        f_rows_l: list[np.ndarray] = []
        for pid in range(n_pipes):
            sub_p = p_grp[f"pipe_{pid}"]
            ps = _finalize_read_pipe(_read_single_pipeline(sub_p, max_gap_bytes=max_gap_bytes), mv_st)
            if c_norm is not None:
                ps = ps.slice_pipeline(None, c_norm, trusted=True)
            pipes_l.append(ps)
            fr = _read_array(sub_p, "formula_rows").astype(np.int64, copy=False)
            fr.setflags(write=False)
            f_rows_l.append(fr)
        return tuple(pipes_l), por, tuple(f_rows_l)

    por_full = _read_array(p_grp, "pipe_of_row").astype(np.int32, copy=False)
    if isinstance(row_sel, slice):
        s_start, s_stop, s_step = row_sel.indices(len(por_full))
        r_norm = np.arange(s_start, s_stop, s_step, dtype=np.int64)
    else:
        r_norm = np.ascontiguousarray(row_sel, dtype=np.int64)

    M_out = len(r_norm)
    if M_out == 0:
        p_empty = _finalize_read_pipe(
            _read_single_pipeline(
                p_grp["pipe_0"], row_sel=np.zeros(0, dtype=np.int64), max_gap_bytes=max_gap_bytes
            ),
            mv_st,
        )
        if c_norm is not None:
            p_empty = p_empty.slice_pipeline(None, c_norm, trusted=True)
        return (p_empty,), None, None

    offsets = np.empty(n_pipes + 1, dtype=np.int64)
    grouped_rows = np.empty(M_out, dtype=np.int64)
    orig_pos = np.empty(M_out, dtype=np.int64)
    M.bucket_rows_by_pipe(por_full, r_norm, n_pipes, offsets, grouped_rows, orig_pos)
    active = [p for p in range(n_pipes) if offsets[p + 1] > offsets[p]]

    def _map_local_rows(pid: int, rows_in_full: np.ndarray) -> np.ndarray:
        fr = _read_array(p_grp[f"pipe_{pid}"], "formula_rows").astype(np.int64, copy=False)
        return np.searchsorted(fr, rows_in_full).astype(np.int64, copy=False)

    if len(active) == 1:
        pid0 = active[0]
        ps0 = _finalize_read_pipe(
            _read_single_pipeline(
                p_grp[f"pipe_{pid0}"], row_sel=_map_local_rows(pid0, r_norm), max_gap_bytes=max_gap_bytes
            ),
            mv_st,
        )
        if c_norm is not None:
            ps0 = ps0.slice_pipeline(None, c_norm, trusted=True)
        return (ps0,), None, None

    new_por = np.empty(M_out, dtype=np.int32)
    new_pipes: list[TransformPipeline] = []
    new_f_rows: list[np.ndarray] = []
    for new_pid, old_pid in enumerate(active):
        lo, hi = int(offsets[old_pid]), int(offsets[old_pid + 1])
        g_r = grouped_rows[lo:hi]
        o_p = np.ascontiguousarray(orig_pos[lo:hi], dtype=np.int64)
        o_p.setflags(write=False)
        new_por[o_p] = new_pid
        ps_i = _finalize_read_pipe(
            _read_single_pipeline(
                p_grp[f"pipe_{old_pid}"], row_sel=_map_local_rows(old_pid, g_r), max_gap_bytes=max_gap_bytes
            ),
            mv_st,
        )
        if c_norm is not None:
            ps_i = ps_i.slice_pipeline(None, c_norm, trusted=True)
        new_pipes.append(ps_i)
        new_f_rows.append(o_p)
    new_por.setflags(write=False)
    return tuple(new_pipes), new_por, tuple(new_f_rows)


def _matrix_from_pipeline_group(
    st: Store,
    p_grp: Any | None,
    *,
    dt: np.dtype,
    transposed: bool = False,
    row_sel: slice | np.ndarray | None = None,
    max_gap_bytes: int = 65536,
) -> SSCMMatrix:
    pipes, por, f_rows = _deserialize_pipeline_group(
        p_grp, dt=dt, mv_st=int(st.max_value), row_sel=row_sel, max_gap_bytes=max_gap_bytes
    )
    if por is None or f_rows is None:
        return SSCMMatrix._from_parts(st, pipes[0], transposed=transposed)
    local_row = np.empty(len(por), dtype=np.int64)
    for fr in f_rows:
        local_row[fr] = np.arange(len(fr), dtype=np.int64)
    local_row.setflags(write=False)
    multi = _MultiPipelineState(pipes, por, local_row, f_rows, f_rows)
    return SSCMMatrix._from_parts(st, pipes[0], transposed=transposed, multi=multi)


# ---------------------------------------------------------------------------
# Public Container Read / Write (`write_elem` & `read_elem`)
# ---------------------------------------------------------------------------


def write_elem(
    grp: Any,
    key: str | None,
    mat: SSCMMatrix,
    *,
    codec_preset: CodecPreset | None = None,
    tile_height: int | None = None,
    validate: bool = False,
    dedup_stores: bool = True,
) -> Any:
    """Write `mat` into HDF5 or Zarr group (`grp[key]` if `key` is given, else `grp`)."""
    if not isinstance(mat, SSCMMatrix):
        raise TypeError(f"write_elem expects an SSCMMatrix, got {type(mat)!r}")
    if codec_preset is not None:
        resolve_codec_preset(codec_preset)
    if tile_height is not None:
        _ = _tile_height_shift_of(tile_height)

    need_transcode = (
        codec_preset is not None
        or mat.is_view
        or (tile_height is not None and mat._store.tile_height != int(tile_height))
    )
    if need_transcode:
        mat = SSCMMatrix.copy(mat, codec_preset=codec_preset, tile_height=tile_height)
    if validate:
        mat._store.validate()

    parent_or_grp = grp
    if key is not None:
        if key in parent_or_grp:
            del parent_or_grp[key]
        out_grp = parent_or_grp.create_group(key)
    else:
        out_grp = parent_or_grp

    out_grp.attrs["encoding-type"] = ENCODING_TYPE
    out_grp.attrs["encoding-version"] = ENCODING_VERSION
    out_grp.attrs["shape"] = list(mat.shape)
    out_grp.attrs["dtype"] = str(mat.dtype)
    out_grp.attrs["transposed"] = bool(mat._T)

    st = mat._store
    is_zarr = _is_zarr_group(out_grp)

    if is_zarr:
        uid = _get_store_uid(st)
        out_grp.attrs["sscm_store_uid"] = uid
        linked_z = False
        if dedup_stores:
            try:
                import zarr

                zstore_obj = getattr(out_grp, "store", out_grp)
                zstore_key = (
                    f"mem:{id(zstore_obj)}"
                    if "MemoryStore" in type(zstore_obj).__name__
                    else f"{type(zstore_obj).__qualname__}:{zstore_obj!r}"
                )
                grp_path = str(getattr(out_grp, "path", getattr(out_grp, "name", ""))).lstrip("/")
                per_zstore = _ZARR_WRITE_SEEN.get(st)
                if per_zstore is None:
                    per_zstore = {}
                    _ZARR_WRITE_SEEN[st] = per_zstore
                prev_path = per_zstore.get(zstore_key)
                if prev_path is not None and prev_path != "" and prev_path != grp_path:
                    root = zarr.open_group(store=zstore_obj, mode="r")
                    if prev_path in root:
                        pgrp = root[prev_path]
                        if (
                            "data" in pgrp
                            and "aux" in pgrp
                            and pgrp.attrs.get("sscm_store_uid") == uid
                            and int(pgrp["data"].shape[0]) == st.data_bytes
                            and int(pgrp["aux"].shape[0]) == st.aux_bytes
                        ):
                            if "data" in out_grp:
                                del out_grp["data"]
                            if "aux" in out_grp:
                                del out_grp["aux"]
                            out_grp.attrs["sscm_store_ref"] = prev_path
                            linked_z = True
                if not linked_z:
                    if "sscm_store_ref" in out_grp.attrs:
                        del out_grp.attrs["sscm_store_ref"]
                    _zarr_create_u8_1d(out_grp, "data", st.framed_data_view(), chunk_len=_ZARR_CHUNK_BYTES)
                    _zarr_create_u8_1d(out_grp, "aux", st.framed_aux_view(), chunk_len=_ZARR_CHUNK_BYTES)
                    if grp_path:
                        per_zstore[zstore_key] = grp_path
                    linked_z = True
            except Exception:
                linked_z = False

        if not linked_z:
            _zarr_create_u8_1d(out_grp, "data", st.framed_data_view(), chunk_len=_ZARR_CHUNK_BYTES)
            _zarr_create_u8_1d(out_grp, "aux", st.framed_aux_view(), chunk_len=_ZARR_CHUNK_BYTES)
    else:
        linked = False
        if dedup_stores:
            try:
                f_obj = out_grp.file
                fid = hash(f_obj.id)
                per_file = _H5_WRITE_SEEN.get(st)
                if per_file is None:
                    per_file = {}
                    _H5_WRITE_SEEN[st] = per_file
                prev_paths = per_file.get(fid)
                d_hdr = bytes(st.framed_data_view()[:HEADER_BYTES])
                a_hdr = bytes(st.framed_aux_view()[:HEADER_BYTES])
                if prev_paths is not None:
                    d_path, a_path = prev_paths
                    if (
                        d_path in f_obj
                        and a_path in f_obj
                        and int(f_obj[d_path].shape[0]) == st.data_bytes
                        and int(f_obj[a_path].shape[0]) == st.aux_bytes
                        and bytes(f_obj[d_path][:HEADER_BYTES]) == d_hdr
                        and bytes(f_obj[a_path][:HEADER_BYTES]) == a_hdr
                    ):
                        out_grp["data"] = f_obj[d_path]
                        out_grp["aux"] = f_obj[a_path]
                        linked = True
                if not linked:
                    d_mv = np.frombuffer(st.framed_data_view(), dtype=np.uint8)
                    a_mv = np.frombuffer(st.framed_aux_view(), dtype=np.uint8)
                    ds_d = out_grp.create_dataset("data", data=d_mv)
                    ds_a = out_grp.create_dataset("aux", data=a_mv)
                    per_file[fid] = (ds_d.name, ds_a.name)
                    linked = True
            except Exception:
                linked = False

        if not linked:
            out_grp.create_dataset("data", data=np.frombuffer(st.framed_data_view(), dtype=np.uint8))
            out_grp.create_dataset("aux", data=np.frombuffer(st.framed_aux_view(), dtype=np.uint8))

    p_grp = _create_subgroup(out_grp, "pipeline")
    if mat._multi is None:
        p_grp.attrs["n_pipes"] = 1
        _write_single_pipeline(p_grp, mat._pipe)
    else:
        m = mat._multi
        p_grp.attrs["n_pipes"] = int(m.n_pipes)
        _write_array(p_grp, "pipe_of_row", m.pipe_of_row)
        for pid in range(m.n_pipes):
            sub_p = _create_subgroup(p_grp, f"pipe_{pid}")
            _write_single_pipeline(sub_p, m.pipes[pid])
            _write_array(sub_p, "formula_rows", m.formula_out_rows[pid])

    return out_grp


def read_elem(
    grp: Any,
    *,
    verify_checksum: bool = True,
    validate: bool = False,
) -> SSCMMatrix:
    """Read an `SSCMMatrix` from an HDF5 or Zarr group (`encoding-type == 'sscm_matrix'`)."""
    enc_t = grp.attrs.get("encoding-type", None)
    if enc_t is not None and str(enc_t) != ENCODING_TYPE:
        raise ValueError(f"Expected encoding-type={ENCODING_TYPE!r}, got {enc_t!r}")

    is_zarr = _is_zarr_group(grp)
    st = (
        _read_zarr_store(grp, verify_checksum=verify_checksum, validate=validate)
        if is_zarr
        else _read_h5_store(grp, verify_checksum=verify_checksum, validate=validate)
    )

    transposed = bool(grp.attrs.get("transposed", False))
    dt = _parse_stored_view_dtype(grp.attrs.get("dtype", "uint32"))
    p_grp = grp["pipeline"] if "pipeline" in grp else None
    return _matrix_from_pipeline_group(st, p_grp, dt=dt, transposed=transposed)


# ---------------------------------------------------------------------------
# Selective Row Reader (`read_rows`) — Reads ONLY `aux` + Touched Byte Spans!
# ---------------------------------------------------------------------------


def _parse_aux_for_selective_rows(aux_bytes: bytes | np.ndarray) -> dict[str, Any]:
    """Parse `SSCMAUX\\x01` header & sections using C `M.unpack_aux_sections` without reading full `data`."""
    mv = memoryview(aux_bytes).cast("B")
    if len(mv) < 64 or bytes(mv[:8]) != b"SSCMAUX\x01":
        raise CorruptFormatError("Invalid SSCMAUX\\x01 stream in read_rows")

    vmaj, vmin, end, grid_cols, reserved0, flags = struct.unpack_from("<HHBBBB", mv, 8)
    n_rows, n_cols, total_nnz, payload_bytes, _, _ = struct.unpack_from("<QQQQQQ", mv, 16)
    N = int(n_rows)
    G = int(n_cols)

    if (
        end != 1
        or vmaj != 1
        or vmin > 0
        or reserved0 != 0
        or (flags & ~0x46) != 0
        or grid_cols > 64
        or payload_bytes < 472
        or len(mv) < 64 + payload_bytes
        or N > (1 << 32)
        or G > 0x7FFFFFFF
    ):
        M.unpack_aux_sections(mv, None, None, None, None, None, None, None)

    max_value, rsv0 = struct.unpack_from("<II", mv, 64)
    col_cuts_all = struct.unpack_from("<65i", mv, 72)
    wm = np.frombuffer(mv[332 : 332 + grid_cols], dtype=np.uint8).copy()
    wl = np.frombuffer(mv[396 : 396 + grid_cols], dtype=np.uint8).copy()
    sec_len = struct.unpack_from("<7Q", mv, 464)
    reserved2 = struct.unpack_from("<2Q", mv, 520)
    if (
        reserved2 != (0, 0)
        or any((s & 7) != 0 for s in sec_len)
        or sum(sec_len) != int(payload_bytes) - 472
    ):
        M.unpack_aux_sections(mv[: 64 + int(payload_bytes)], None, None, None, None, None, None, None)

    col_nnz_exact = bool((flags & 0x02) != 0)
    has_row_order = bool((flags & 0x04) != 0)
    has_multirow_tiles = bool((flags & 0x40) != 0)
    th_shift = int(rsv0) if has_multirow_tiles else 0
    if has_multirow_tiles and (th_shift < 1 or th_shift > 6):
        M.unpack_aux_sections(mv[: 64 + int(payload_bytes)], None, None, None, None, None, None, None)
        raise CorruptFormatError(f"Invalid tile_height_shift={th_shift} in read_rows")
    Np = 0 if N == 0 else (((N - 1) >> th_shift) + 1)

    rbo = np.zeros(Np + 1, dtype=np.uint64)
    rnnz = np.empty(Np, dtype=np.uint32)
    rtot = np.empty(Np, dtype=np.uint64)
    cnnz_st = np.empty(G, dtype=np.uint64)
    src_of_stored = np.empty(G, dtype=np.int32)
    stored_of_src = np.empty(G, dtype=np.int32)
    stored_of_row = np.empty(N, dtype=np.int64) if (has_row_order and N > 0) else None

    M.unpack_aux_sections(
        mv[: 64 + int(payload_bytes)],
        rbo,
        rnnz if Np > 0 else None,
        rtot if Np > 0 else None,
        cnnz_st if G > 0 else None,
        src_of_stored if G > 0 else None,
        stored_of_src if G > 0 else None,
        stored_of_row,
    )
    rlen = (rbo[1:] - rbo[:-1]).astype(np.uint32) if Np > 0 else np.empty(0, dtype=np.uint32)

    _ = total_nnz
    return {
        "N": N,
        "Np": Np,
        "tile_height_shift": th_shift,
        "G": G,
        "grid_cols": int(grid_cols),
        "max_value": int(max_value),
        "col_nnz_exact": col_nnz_exact,
        "col_cuts": np.array(col_cuts_all[: int(grid_cols) + 1], dtype=np.int32),
        "wm": wm,
        "wl": wl,
        "rlen": rlen,
        "rbo": rbo,
        "rnnz": rnnz,
        "rtot": rtot,
        "cnnz_st": cnnz_st,
        "src_of_stored": src_of_stored,
        "stored_of_src": stored_of_src,
        "stored_of_row": stored_of_row,
    }


_READ_ROWS_AUX_CACHE: dict[tuple[str, str, int, int], dict[str, Any]] = {}
_READ_ROWS_AUX_LOCK = threading.Lock()


def _aux_cache_key(src_grp: Any, is_zarr: bool, a_len: int) -> tuple[str, str, int, int] | None:
    try:
        if is_zarr:
            src_dir = _resolve_local_zarr_node_dir(src_grp)
            if src_dir is None:
                return None
            aux_dir = src_dir / "aux"
            meta_f = aux_dir / "zarr.json" if (aux_dir / "zarr.json").is_file() else (aux_dir / ".zarray")
            c0 = aux_dir / "c" / "0" if (aux_dir / "c" / "0").is_file() else (aux_dir / "0")
            mt = int(meta_f.stat().st_mtime_ns) ^ (int(c0.stat().st_mtime_ns) if c0.is_file() else 0)
            return ("zarr", str(aux_dir.resolve()), mt, int(a_len))
        h5_fn = getattr(getattr(src_grp, "file", None), "filename", None)
        if not h5_fn:
            return None
        hp = Path(os.fsdecode(h5_fn))
        if not hp.is_file():
            return None
        st = hp.stat()
        return ("h5", f"{hp.resolve()}::{getattr(src_grp, 'name', '')}", int(st.st_mtime_ns) ^ int(st.st_size), int(a_len))
    except Exception:
        return None


def _get_cached_or_parse_aux(
    ck_aux: tuple[str, str, int, int] | None,
    load_aux_fn: Any,
) -> dict[str, Any]:
    meta: dict[str, Any] | None = None
    if ck_aux is not None:
        with _READ_ROWS_AUX_LOCK:
            meta = _READ_ROWS_AUX_CACHE.get(ck_aux)
    if meta is None:
        meta = _parse_aux_for_selective_rows(load_aux_fn())
        if ck_aux is not None:
            for v in meta.values():
                if isinstance(v, np.ndarray):
                    v.setflags(write=False)
            with _READ_ROWS_AUX_LOCK:
                if len(_READ_ROWS_AUX_CACHE) >= 4:
                    _READ_ROWS_AUX_CACHE.pop(next(iter(_READ_ROWS_AUX_CACHE)))
                _READ_ROWS_AUX_CACHE[ck_aux] = meta
    return meta


def _build_empty_sub_store(n_rows_out: int, G: int, meta: dict[str, Any]) -> Store:
    empty_lay = Layout(
        n_rows=n_rows_out,
        n_cols=G,
        col_cuts=np.array([0], dtype=np.int32),
        src_of_stored=meta["src_of_stored"],
        stored_of_src=meta["stored_of_src"],
        max_value=0,
        wm=np.zeros(0, dtype=np.uint8),
        wl=np.zeros(0, dtype=np.uint8),
        col_nnz_exact=True,
        has_row_order=False,
        tile_height=1,
    )
    lt0 = empty_lay.c_tuple()
    z32 = np.zeros(n_rows_out, dtype=np.uint32)
    z64 = np.zeros(n_rows_out, dtype=np.uint64)
    fd0 = M.frame_data_chunks(lt0, empty_lay.src_of_stored, empty_lay.stored_of_src, n_rows_out, 0, ())
    ax0 = M.build_aux(
        lt0,
        empty_lay.src_of_stored,
        empty_lay.stored_of_src,
        n_rows_out,
        0,
        z32,
        z32,
        z64,
        np.zeros(G, dtype=np.uint64),
        None,
    )
    return Store(fd0, ax0, verify_checksum=False)


def _read_rows_from_backend(
    rows: slice | np.ndarray | Sequence[int] | Sequence[bool],
    *,
    ck_aux: tuple[str, str, int, int] | None,
    load_aux_fn: Any,
    read_contig_fn: Any,
    read_spans_fn: Any,
    full_read_fn: Any,
    dt: np.dtype,
    p_grp_fn: Any,
    max_gap_bytes: int = 65536,
) -> SSCMMatrix:
    """Shared selective row reader across HDF5, Zarr, and standalone `.sscm` directories."""
    meta = _get_cached_or_parse_aux(ck_aux, load_aux_fn)
    N = meta["N"]
    G = meta["G"]
    th_shift = meta["tile_height_shift"]
    sor = meta["stored_of_row"]
    rbo = meta["rbo"]

    contig_ab: tuple[int, int] | None = None
    r_norm: np.ndarray | None = None
    if isinstance(rows, slice) and (rows.step is None or int(rows.step) == 1) and sor is None:
        s_start, s_stop, _ = rows.indices(N)
        a = int(s_start)
        b = int(max(s_start, s_stop))
        if a == 0 and b == N:
            return full_read_fn()
        contig_ab = (a, b)
    else:
        r_norm = _normalize_1d_indexer(rows, N)
        if r_norm is None:
            return full_read_fn()
        if (
            sor is None
            and len(r_norm) > 0
            and int(r_norm[-1]) - int(r_norm[0]) == len(r_norm) - 1
            and (len(r_norm) == 1 or bool(np.all(r_norm[1:] - r_norm[:-1] == 1)))
        ):
            contig_ab = (int(r_norm[0]), int(r_norm[0]) + len(r_norm))

    if th_shift > 0:
        B = 1 << th_shift
        if contig_ab is not None:
            a, b = contig_ab
            M_out = b - a
            row_sel_obj: slice | np.ndarray = slice(a, b)
            if M_out == 0:
                sub_store = _build_empty_sub_store(0, G, meta)
            else:
                ps_a = a >> th_shift
                ps_b = ((b - 1) >> th_shift) + 1
                b_lo = int(rbo[ps_a])
                b_hi = int(rbo[ps_b])
                out_payload_bytes = b_hi - b_lo
                _memory.check(
                    out_payload_bytes + (ps_b - ps_a) * 24 + G * 16,
                    lambda: f"Selective read_rows ({M_out:,} of {N:,} rows)",
                    _memory.READ_ADVICE,
                )
                sub_rlen = np.ascontiguousarray(meta["rlen"][ps_a:ps_b], dtype=np.uint32)
                sub_rnnz = np.ascontiguousarray(meta["rnnz"][ps_a:ps_b], dtype=np.uint32)
                sub_rtot = np.ascontiguousarray(meta["rtot"][ps_a:ps_b], dtype=np.uint64)
                sub_nnz = int(sub_rnnz.sum(dtype=np.uint64))
                payload = np.empty(out_payload_bytes, dtype=np.uint8)
                if out_payload_bytes > 0 and sub_nnz > 0:
                    read_contig_fn(HEADER_BYTES + b_lo, HEADER_BYTES + b_hi, payload)
                N_win = min(N - (ps_a << th_shift), (ps_b - ps_a) * B)
                if sub_nnz == 0:
                    win_store = _build_empty_sub_store(N_win, G, meta)
                else:
                    w_lay = Layout(
                        n_rows=N_win,
                        n_cols=G,
                        col_cuts=meta["col_cuts"],
                        src_of_stored=meta["src_of_stored"],
                        stored_of_src=meta["stored_of_src"],
                        max_value=meta["max_value"],
                        wm=meta["wm"],
                        wl=meta["wl"],
                        col_nnz_exact=False,
                        has_row_order=False,
                        tile_height=B,
                    )
                    wlt = w_lay.c_tuple()
                    w_cnnz = np.minimum(meta["cnnz_st"], np.uint64(N_win)) if G > 0 else np.zeros(0, dtype=np.uint64)
                    w_chunks = (payload,) if out_payload_bytes > 0 else ()
                    w_fd = M.frame_data_chunks(wlt, w_lay.src_of_stored, w_lay.stored_of_src, N_win, sub_nnz, w_chunks)
                    w_ax = M.build_aux(
                        wlt,
                        w_lay.src_of_stored,
                        w_lay.stored_of_src,
                        N_win,
                        sub_nnz,
                        sub_rlen,
                        sub_rnnz,
                        sub_rtot,
                        w_cnnz,
                        None,
                    )
                    win_store = Store(w_fd, w_ax, verify_checksum=False)
                off_a = a - (ps_a << th_shift)
                if off_a == 0 and N_win == M_out:
                    sub_store = win_store
                else:
                    sub_store = compact_store_subset(win_store, np.arange(off_a, off_a + M_out, dtype=np.int64))
        else:
            assert r_norm is not None
            M_out = len(r_norm)
            row_sel_obj = r_norm
            if M_out == 0:
                sub_store = _build_empty_sub_store(0, G, meta)
            else:
                st_idx = sor[r_norm] if sor is not None else r_norm
                ps_idx = st_idx >> th_shift
                u_ps, inv_ps = np.unique(ps_idx, return_inverse=True)
                u_rlen = np.ascontiguousarray(meta["rlen"][u_ps], dtype=np.uint32)
                u_rnnz = np.ascontiguousarray(meta["rnnz"][u_ps], dtype=np.uint32)
                u_rtot = np.ascontiguousarray(meta["rtot"][u_ps], dtype=np.uint64)
                sub_nnz = int(u_rnnz.sum(dtype=np.uint64))
                out_payload_bytes = int(u_rlen.sum(dtype=np.uint64))
                _memory.check(
                    out_payload_bytes + len(u_ps) * 24 + G * 16,
                    lambda: f"Selective read_rows ({M_out:,} of {N:,} rows)",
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
                    cur_lo = int(u_s[0])
                    cur_hi = int(u_e[0])
                    u_lo = 0
                    for ui in range(1, len(ne_ps)):
                        s_i = int(u_s[ui])
                        e_i = int(u_e[ui])
                        if s_i - cur_hi <= max_gap_bytes and (e_i - cur_lo) <= _PREAD_PIECE_BYTES:
                            cur_hi = e_i
                        else:
                            spans_tr.append((cur_lo, cur_hi, u_lo, ui))
                            cur_lo, cur_hi, u_lo = s_i, e_i, ui
                    spans_tr.append((cur_lo, cur_hi, u_lo, len(ne_ps)))
                    s_bufs = read_spans_fn([(HEADER_BYTES + blo, HEADER_BYTES + bhi) for blo, bhi, _, _ in spans_tr])
                    pmv = memoryview(payload)
                    for si, (blo, _, ulo, uhi) in enumerate(spans_tr):
                        bmv = memoryview(s_bufs[si])
                        for ui in range(ulo, uhi):
                            out_p = int(ne_pos[ui])
                            d0 = int(dst_off[out_p])
                            d1 = int(dst_off[out_p + 1])
                            pmv[d0:d1] = bmv[int(u_s[ui]) - blo : int(u_e[ui]) - blo]

                tail_b = (N - ((meta["Np"] - 1) << th_shift)) if (int(u_ps[-1]) == meta["Np"] - 1) else B
                N_win = (len(u_ps) - 1) * B + tail_b
                if sub_nnz == 0:
                    sub_store = _build_empty_sub_store(M_out, G, meta)
                else:
                    w_lay = Layout(
                        n_rows=N_win,
                        n_cols=G,
                        col_cuts=meta["col_cuts"],
                        src_of_stored=meta["src_of_stored"],
                        stored_of_src=meta["stored_of_src"],
                        max_value=meta["max_value"],
                        wm=meta["wm"],
                        wl=meta["wl"],
                        col_nnz_exact=False,
                        has_row_order=False,
                        tile_height=B,
                    )
                    wlt = w_lay.c_tuple()
                    w_cnnz = np.minimum(meta["cnnz_st"], np.uint64(N_win)) if G > 0 else np.zeros(0, dtype=np.uint64)
                    w_fd = M.frame_data_chunks(
                        wlt, w_lay.src_of_stored, w_lay.stored_of_src, N_win, sub_nnz, (payload,)
                    )
                    w_ax = M.build_aux(
                        wlt,
                        w_lay.src_of_stored,
                        w_lay.stored_of_src,
                        N_win,
                        sub_nnz,
                        u_rlen,
                        u_rnnz,
                        u_rtot,
                        w_cnnz,
                        None,
                    )
                    win_store = Store(w_fd, w_ax, verify_checksum=False)
                    local_rows = np.ascontiguousarray((inv_ps << th_shift) | (st_idx & (B - 1)), dtype=np.int64)
                    sub_store = compact_store_subset(win_store, local_rows)
    elif contig_ab is not None:
        a, b = contig_ab
        M_out = b - a
        b_lo = int(rbo[a])
        b_hi = int(rbo[b])
        out_payload_bytes = b_hi - b_lo

        _memory.check(
            out_payload_bytes + M_out * 24 + G * 16,
            lambda: f"Selective read_rows ({M_out:,} of {N:,} rows)",
            _memory.READ_ADVICE,
        )

        row_len = np.ascontiguousarray((rbo[a + 1 : b + 1] - rbo[a:b]).astype(np.uint32))
        dst_rnnz = np.ascontiguousarray(meta["rnnz"][a:b], dtype=np.uint32)
        dst_rtot = np.ascontiguousarray(meta["rtot"][a:b], dtype=np.uint64)
        total_nnz = int(dst_rnnz.sum(dtype=np.uint64))

        payload = np.empty(out_payload_bytes, dtype=np.uint8)
        if out_payload_bytes > 0 and total_nnz > 0:
            read_contig_fn(HEADER_BYTES + b_lo, HEADER_BYTES + b_hi, payload)

        if G == 0 or M_out == 0 or total_nnz == 0:
            dst_cnnz_st = np.zeros(G, dtype=np.uint64)
            exact = True
        else:
            dst_cnnz_st = np.minimum(meta["cnnz_st"], np.uint64(M_out))
            exact = False
        row_sel_obj = slice(a, b)
    else:
        assert r_norm is not None
        M_out = len(r_norm)
        st_idx = sor[r_norm] if sor is not None else r_norm
        starts = rbo[st_idx]
        ends = rbo[st_idx + 1]
        row_len = (ends - starts).astype(np.uint32)
        out_payload_bytes = int(row_len.sum(dtype=np.uint64))

        _memory.check(
            out_payload_bytes + M_out * 24 + G * 16,
            lambda: f"Selective read_rows ({M_out:,} of {N:,} rows)",
            _memory.READ_ADVICE,
        )

        dst_rnnz = np.ascontiguousarray(meta["rnnz"][st_idx], dtype=np.uint32)
        dst_rtot = np.ascontiguousarray(meta["rtot"][st_idx], dtype=np.uint64)
        total_nnz = int(dst_rnnz.sum(dtype=np.uint64))

        st_strictly_inc = M_out <= 1 or bool(np.all(st_idx[1:] > st_idx[:-1]))
        payload = np.empty(out_payload_bytes, dtype=np.uint8)
        if out_payload_bytes > 0 and total_nnz > 0:
            dst_off = np.empty(M_out + 1, dtype=np.uint64)
            dst_off[0] = 0
            np.cumsum(row_len, dtype=np.uint64, out=dst_off[1:])

            nonempty = np.flatnonzero(row_len > 0)
            ne_st = st_idx[nonempty]
            ne_strictly_inc = st_strictly_inc or len(ne_st) <= 1 or bool(np.all(ne_st[1:] > ne_st[:-1]))
            if ne_strictly_inc:
                u_st = ne_st
                inv = None
            else:
                u_st, inv = np.unique(ne_st, return_inverse=True)
            u_s = rbo[u_st]
            u_e = rbo[u_st + 1]

            spans: list[tuple[int, int, int, int]] = []
            cur_lo = int(u_s[0])
            cur_hi = int(u_e[0])
            u_lo = 0
            for ui in range(1, len(u_st)):
                s_i = int(u_s[ui])
                e_i = int(u_e[ui])
                if s_i - cur_hi <= max_gap_bytes and (e_i - cur_lo) <= _PREAD_PIECE_BYTES:
                    cur_hi = e_i
                else:
                    spans.append((cur_lo, cur_hi, u_lo, ui))
                    cur_lo, cur_hi, u_lo = s_i, e_i, ui
            spans.append((cur_lo, cur_hi, u_lo, len(u_st)))

            span_buffers = read_spans_fn([(HEADER_BYTES + blo, HEADER_BYTES + bhi) for blo, bhi, _, _ in spans])
            pmv = memoryview(payload)
            if ne_strictly_inc:
                for si, (blo, _, ulo, uhi) in enumerate(spans):
                    bmv = memoryview(span_buffers[si])
                    sub_brks = np.flatnonzero(u_s[ulo + 1 : uhi] != u_e[ulo : uhi - 1]) + 1
                    r_starts = (0, *(int(b_k) for b_k in sub_brks))
                    r_ends = (*(int(b_k) for b_k in sub_brks), uhi - ulo)
                    for a_rel, b_rel in zip(r_starts, r_ends, strict=True):
                        u0 = ulo + a_rel
                        u1 = ulo + b_rel - 1
                        d0 = int(dst_off[int(nonempty[u0])])
                        d1 = int(dst_off[int(nonempty[u1]) + 1])
                        pmv[d0:d1] = bmv[int(u_s[u0]) - blo : int(u_e[u1]) - blo]
            else:
                assert inv is not None
                u_buf_slice: list[memoryview] = [memoryview(b"")] * len(u_st)
                for si, (blo, _, ulo, uhi) in enumerate(spans):
                    bmv = memoryview(span_buffers[si])
                    for ui in range(ulo, uhi):
                        u_buf_slice[ui] = bmv[int(u_s[ui]) - blo : int(u_e[ui]) - blo]
                for k_pos, out_i in enumerate(nonempty):
                    ui = int(inv[k_pos])
                    pmv[int(dst_off[out_i]) : int(dst_off[out_i + 1])] = u_buf_slice[ui]

        if G == 0 or M_out == 0 or total_nnz == 0:
            dst_cnnz_st = np.zeros(G, dtype=np.uint64)
            exact = True
        else:
            max_mult = 1 if st_strictly_inc else (int(np.bincount(st_idx).max()) if len(np.unique(st_idx)) != M_out else 1)
            dst_cnnz_st = np.minimum(meta["cnnz_st"] * np.uint64(max_mult), np.uint64(M_out))
            exact = False
        row_sel_obj = r_norm

    if th_shift == 0:
        if total_nnz == 0:
            sub_store = _build_empty_sub_store(M_out, G, meta)
        else:
            lay = Layout(
                n_rows=M_out,
                n_cols=G,
                col_cuts=meta["col_cuts"],
                src_of_stored=meta["src_of_stored"],
                stored_of_src=meta["stored_of_src"],
                max_value=meta["max_value"],
                wm=meta["wm"],
                wl=meta["wl"],
                col_nnz_exact=exact,
                has_row_order=False,
            )
            lt = lay.c_tuple()
            framed_data = M.frame_data_chunks(
                lt, lay.src_of_stored, lay.stored_of_src, M_out, total_nnz, (payload,) if out_payload_bytes > 0 else ()
            )
            aux_out = M.build_aux(
                lt,
                lay.src_of_stored,
                lay.stored_of_src,
                M_out,
                total_nnz,
                row_len,
                dst_rnnz,
                dst_rtot,
                dst_cnnz_st,
                None,
            )
            sub_store = Store(framed_data, aux_out, verify_checksum=False)

    return _matrix_from_pipeline_group(
        sub_store, p_grp_fn(), dt=dt, row_sel=row_sel_obj, max_gap_bytes=max_gap_bytes
    )


def read_rows(
    source: str | os.PathLike[str] | Any,
    rows: slice | np.ndarray | Sequence[int] | Sequence[bool],
    *,
    elem_path: str = "X",
    max_gap_bytes: int = 65536,
) -> SSCMMatrix:
    """Selectively read only `rows` from an on-disk `.h5ad` / `.zarr` path or open HDF5/Zarr group."""
    if isinstance(source, (str, os.PathLike)):
        p = Path(source)
        if p.suffix in (".zarr",) or (p.is_dir() and ((p / ".zgroup").exists() or (p / "zarr.json").exists())):
            import zarr

            root = zarr.open_group(str(p), mode="r")
            grp = root[elem_path] if elem_path and elem_path in root else root
            return read_rows(grp, rows, elem_path="", max_gap_bytes=max_gap_bytes)
        import h5py

        with h5py.File(p, "r") as f:
            grp = f[elem_path] if elem_path and elem_path in f else f
            return read_rows(grp, rows, elem_path="", max_gap_bytes=max_gap_bytes)

    grp = source[elem_path] if (elem_path and elem_path in source) else source
    if bool(grp.attrs.get("transposed", False)):
        raise ValueError("read_rows does not support transposed on-disk SSCMMatrix; use read_elem(grp)[rows]")

    is_zarr = _is_zarr_group(grp)
    src_grp = grp
    if is_zarr and "data" not in grp and "sscm_store_ref" in grp.attrs:
        import zarr

        root = zarr.open_group(store=grp.store, mode="r")
        src_grp = root[str(grp.attrs["sscm_store_ref"]).lstrip("/")]

    ds_aux = src_grp["aux"]
    ds_data = src_grp["data"]
    a_len = int(ds_aux.shape[0])
    ck_aux = _aux_cache_key(src_grp, is_zarr, a_len)

    def _load_aux() -> np.ndarray:
        aux_arr = np.empty(a_len, dtype=np.uint8)
        if a_len > 0 and not (
            is_zarr and _read_zarr_u8_slice_into(ds_aux, 0, a_len, aux_arr, min_parallel_bytes=_PREAD_MIN_BYTES)
        ):
            aux_arr[:] = np.asarray(ds_aux[:], dtype=np.uint8)
        return aux_arr

    def _read_contig(start_off: int, end_off: int, payload: np.ndarray) -> None:
        n_b = end_off - start_off
        if is_zarr and _read_zarr_u8_slice_into(ds_data, start_off, end_off, payload, min_parallel_bytes=_PREAD_MIN_BYTES):
            return
        if not is_zarr and read_h5_contiguous_slice_into(ds_data, start_off, end_off, payload, min_bytes=_PREAD_MIN_BYTES):
            return
        if is_zarr and n_b >= _PREAD_MIN_BYTES:
            chunk_len = int(ds_data.chunks[0]) if getattr(ds_data, "chunks", None) else _ZARR_CHUNK_BYTES
            chunk_len = max(chunk_len, 1)
            c0 = start_off // chunk_len
            c1 = (end_off - 1) // chunk_len
            nt = min(16, get_num_threads(), c1 - c0 + 1)
            if nt > 1:
                z_spans = [
                    (max(start_off, ci * chunk_len), min(end_off, (ci + 1) * chunk_len))
                    for ci in range(c0, c1 + 1)
                ]

                def _load_zspan(zp: tuple[int, int]) -> None:
                    zlo, zhi = zp
                    payload[zlo - start_off : zhi - start_off] = ds_data[zlo:zhi]

                with ThreadPoolExecutor(max_workers=nt) as ex:
                    list(ex.map(_load_zspan, z_spans))
                return
        payload[:] = ds_data[start_off:end_off]

    def _read_spans(byte_spans: list[tuple[int, int]]) -> list[bytes | np.ndarray]:
        raw_bufs = (
            _read_zarr_u8_coalesced_spans(ds_data, byte_spans)
            if is_zarr
            else read_h5_coalesced_spans(ds_data, byte_spans)
        )
        if raw_bufs is not None:
            return list(raw_bufs)
        return [np.asarray(ds_data[slo:shi], dtype=np.uint8) for slo, shi in byte_spans]

    dt = _parse_stored_view_dtype(grp.attrs.get("dtype", "uint32"))
    return _read_rows_from_backend(
        rows,
        ck_aux=ck_aux,
        load_aux_fn=_load_aux,
        read_contig_fn=_read_contig,
        read_spans_fn=_read_spans,
        full_read_fn=lambda: read_elem(grp),
        dt=dt,
        p_grp_fn=lambda: (grp["pipeline"] if "pipeline" in grp else None),
        max_gap_bytes=max_gap_bytes,
    )


# ---------------------------------------------------------------------------
# Streaming `.h5ad` Converter (`convert_h5ad`)
# ---------------------------------------------------------------------------


def convert_h5ad(
    src_path: str | os.PathLike[str],
    dst_path: str | os.PathLike[str],
    *,
    overwrite: bool = False,
    convert_layers: bool = True,
    codec_preset: CodecPreset = "balanced",
    tile_height: int | None = None,
    chunk_rows: int = 32768,
    validate: bool = False,
) -> None:
    """Stream-convert an `.h5ad` file's count matrices (`X` and optional `layers`) into `sscm_matrix` format."""
    from ._unified_io import write

    write(
        dst_path,
        src_path,
        overwrite=overwrite,
        convert_layers=convert_layers,
        codec_preset=codec_preset,
        tile_height=tile_height,
        streaming=True,
        chunk_rows=chunk_rows,
        validate=validate,
    )


def __getattr__(name: str) -> Any:
    if name in ("read", "write"):
        from ._unified_io import read, write

        return read if name == "read" else write
    if name in ("BackedAnnData", "BackedSSCMMatrix"):
        from ._backed import BackedAnnData, BackedSSCMMatrix

        return BackedAnnData if name == "BackedAnnData" else BackedSSCMMatrix
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")

