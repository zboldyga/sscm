"""HDF5 (`.h5ad`) and Zarr (`.zarr`) serialization, parallel cold-read, and selective `read_rows`.

Design invariants (§3.3.3):
- Zero external buffer-lifetime assumptions: every read materializes self-owned padded RAM buffers
  (`uint8[d_size + 64]` with zeroed 64-byte tail pinned zero-copy by `CoreStore`).
- Cold-read throughput: unfiltered contiguous HDF5 `data` streams use multi-threaded `os.pread`
  (`16 MiB` pieces across `min(16, get_num_threads())` threads); Zarr `data` arrays use unfiltered
  `32 MiB` byte chunks read concurrently into a pre-allocated padded buffer.
- Layer deduplication: when `adata.X` and `adata.layers[...]` share the same in-memory `Store`, writing
  to HDF5 hard-links `data` and `aux` (`1x` disk space) and reading reuses the same `Store` (`1x` RAM).
- Selective `read_rows`: parses `SSCMAUX\\x01` (`~8–20 B/row`), coalesces byte spans for requested rows,
  and reads only touched cell records into a compact `SSCMMatrix`.
"""

from __future__ import annotations

import os
import struct
import uuid
import weakref
from collections.abc import Sequence
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import Any

import numpy as np

from . import _memory
from ._h5_parallel import (
    read_h5_coalesced_spans,
    read_h5_contiguous_slice_into,
    read_h5_into_padded_u8,
)
from ._lib import CorruptFormatError, HEADER_BYTES, M, PAD_BYTES
from ._matrix import SSCMMatrix, _MultiPipelineState, _normalize_1d_indexer
from ._plan import Layout
from ._store import Store
from ._threads import get_num_threads
from ._transforms import (
    NAME_TO_OP,
    OP_NAMES,
    CompositeOffset,
    GroupOffset,
    LowRankOffset,
    NonzeroOp,
    OffsetTerm,
    TransformPipeline,
)
from ._writer import compact_store_subset, encode_csr_chunks

ENCODING_TYPE = "sscm_matrix"
ENCODING_VERSION = "1.0.0"

_PREAD_PIECE_BYTES = 16 << 20  # 16 MiB per pread task
_PREAD_MIN_BYTES = 4 << 20  # >= 4 MiB triggers parallel pread
_ZARR_CHUNK_BYTES = 4 << 20  # 4 MiB unfiltered byte chunks for large stores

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


# ---------------------------------------------------------------------------
# Low-level HDF5 & Zarr Dataset Read/Write Primitives
# ---------------------------------------------------------------------------


def _is_zarr_group(obj: Any) -> bool:
    cls_mod = type(obj).__module__
    return cls_mod.startswith("zarr")


def _zarr_create_u8_1d(grp: Any, name: str, data_mv: memoryview | np.ndarray, *, chunk_len: int) -> None:
    arr = np.frombuffer(data_mv, dtype=np.uint8)
    n = len(arr)
    if n <= 0:
        eff_chunk = 1
    elif chunk_len >= _ZARR_CHUNK_BYTES and n <= (64 << 20):
        # Partition stores <= 64 MiB into <= 16 even chunks (>= 64 KiB) to eliminate Zarr tail-chunk zero padding
        eff_chunk = min(n, max(64 << 10, (n + 15) // 16))
    else:
        eff_chunk = min(n, chunk_len)
    chunks = (max(1, eff_chunk),)
    if name in grp:
        del grp[name]
    import zarr

    z_major = int(str(getattr(zarr, "__version__", "2")).split(".")[0])
    if z_major >= 3:
        ds = grp.create_array(name, shape=(n,), chunks=chunks, dtype="uint8", compressors=(), overwrite=True)
        if n > 0:
            ds[:] = arr
    else:
        grp.create_dataset(name, data=arr, shape=(n,), chunks=chunks, dtype="uint8", compressor=None, overwrite=True)


def _read_h5_store(grp: Any, *, verify_checksum: bool = True) -> Store:
    ds_data = grp["data"]
    ds_aux = grp["aux"]
    d_size = int(ds_data.shape[0])
    a_size = int(ds_aux.shape[0])

    # Check weakref RAM deduplication cache keyed by `(file_id_hash, dataset_offset_or_objno)`
    cache_key: tuple[int, int] | None = None
    try:
        fid_hash = hash(grp.file.id)
        off_id = ds_data.id.get_offset()
        if off_id is not None and int(off_id) > 0:
            cache_key = (fid_hash, int(off_id))
            ref = _H5_READ_CACHE.get(cache_key)
            if ref is not None:
                cached_st = ref()
                if cached_st is not None and cached_st.data_bytes == d_size and cached_st.aux_bytes == a_size:
                    return cached_st
    except Exception:
        cache_key = None

    _memory.check(
        d_size + a_size,
        lambda: f"Reading SSCMMatrix Store from HDF5 ({d_size + a_size:,} compressed bytes)",
        _memory.READ_ADVICE,
    )

    data_arr = read_h5_into_padded_u8(ds_data, PAD_BYTES, min_bytes=_PREAD_MIN_BYTES)
    aux_arr = read_h5_into_padded_u8(ds_aux, 0, min_bytes=_PREAD_MIN_BYTES)

    st = Store(data_arr, aux_arr, data_logical_len=d_size, verify_checksum=verify_checksum)
    if cache_key is not None:
        _H5_READ_CACHE[cache_key] = weakref.ref(st)
    return st


def _read_zarr_store(grp: Any, *, verify_checksum: bool = True) -> Store:
    uid = grp.attrs.get("sscm_store_uid", None)
    root_id = id(getattr(grp, "store", grp))
    if isinstance(uid, str):
        ref = _ZARR_READ_CACHE.get((root_id, uid))
        if ref is not None:
            cached = ref()
            if cached is not None:
                return cached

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
    if d_size > 0:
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

    aux_arr = np.asarray(ds_aux[:], dtype=np.uint8)
    st = Store(data_arr, aux_arr, data_logical_len=d_size, verify_checksum=verify_checksum)
    if isinstance(uid, str):
        _ZARR_READ_CACHE[(root_id, uid)] = weakref.ref(st)
    return st


# ---------------------------------------------------------------------------
# Pipeline & Offset Serialization Helpers (HDF5 & Zarr uniform group layout)
# ---------------------------------------------------------------------------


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


def _read_array(grp: Any, name: str) -> np.ndarray:
    return np.asarray(grp[name][...])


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
            _write_array(grp, "row_scale", off.row_scale)
    else:
        grp.attrs["offset_kind"] = "composite"
        grp.attrs["n_terms"] = int(len(off.terms))
        for idx, t in enumerate(off.terms):
            sub = _create_subgroup(grp, f"term_{idx}")
            _write_offset(sub, t)


def _read_offset(grp: Any) -> OffsetTerm:
    kind = str(grp.attrs["offset_kind"])
    if kind == "low_rank":
        return LowRankOffset(_read_array(grp, "u"), _read_array(grp, "v"))
    if kind == "group":
        gid = _read_array(grp, "group_id")
        tab = _read_array(grp, "table")
        rs = _read_array(grp, "row_scale") if bool(grp.attrs.get("has_row_scale", False)) else None
        return GroupOffset(gid, tab, rs)
    if kind == "composite":
        n_terms = int(grp.attrs["n_terms"])
        terms = tuple(_read_offset(grp[f"term_{i}"]) for i in range(n_terms))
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
                _write_array(grp, f"op_vec_{i}", op.vec)

    grp.attrs["has_r_post"] = bool(pipe.r_post is not None)
    if pipe.r_post is not None:
        _write_array(grp, "r_post", pipe.r_post)

    grp.attrs["has_c_post"] = bool(pipe.c_post is not None)
    if pipe.c_post is not None:
        _write_array(grp, "c_post", pipe.c_post)

    grp.attrs["has_offset"] = bool(pipe.offset is not None)
    if pipe.offset is not None:
        off_grp = _create_subgroup(grp, "offset")
        _write_offset(off_grp, pipe.offset)


def _read_single_pipeline(grp: Any, *, row_sel: np.ndarray | slice | None = None) -> TransformPipeline:
    dt = np.dtype(str(grp.attrs["dtype"]))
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
            vec = None
            if vec_key in grp:
                vec = _read_array(grp, vec_key)
                if row_sel is not None and code != M.OP_COLMUL:
                    vec = vec[row_sel]
            ops.append(NonzeroOp(code, float(op_args[i]), float(op_args2[i]), vec))

    r_post = None
    if bool(grp.attrs.get("has_r_post", False)):
        r_post = _read_array(grp, "r_post")
        if row_sel is not None:
            r_post = r_post[row_sel]

    c_post = _read_array(grp, "c_post") if bool(grp.attrs.get("has_c_post", False)) else None

    offset = None
    if bool(grp.attrs.get("has_offset", False)):
        offset = _read_offset(grp["offset"])
        if row_sel is not None:
            offset = offset.slice(row_sel, None)

    return TransformPipeline(tuple(ops), r_post, c_post, offset, dt)


# ---------------------------------------------------------------------------
# Public Container Read / Write (`write_elem` & `read_elem`)
# ---------------------------------------------------------------------------


def write_elem(
    parent_or_grp: Any,
    key: str | None,
    mat: SSCMMatrix,
    *,
    dedup_stores: bool = True,
) -> Any:
    """Write `mat` into HDF5 or Zarr group (`parent_or_grp[key]` if `key` is given, else `parent_or_grp`)."""
    if not isinstance(mat, SSCMMatrix):
        raise TypeError(f"write_elem expects an SSCMMatrix, got {type(mat)!r}")

    # Compact slice views before writing so disk files never store unreferenced parent rows/columns!
    if mat.is_view or mat._store.has_row_order:
        mat = mat.copy()

    if key is not None:
        if key in parent_or_grp:
            del parent_or_grp[key]
        grp = parent_or_grp.create_group(key)
    else:
        grp = parent_or_grp

    grp.attrs["encoding-type"] = ENCODING_TYPE
    grp.attrs["encoding-version"] = ENCODING_VERSION
    grp.attrs["shape"] = list(mat.shape)
    grp.attrs["dtype"] = str(mat.dtype)
    grp.attrs["transposed"] = bool(mat._T)

    st = mat._store
    is_zarr = _is_zarr_group(grp)

    if is_zarr:
        uid = _get_store_uid(st)
        grp.attrs["sscm_store_uid"] = uid
        linked_z = False
        if dedup_stores:
            try:
                import zarr

                zstore_obj = getattr(grp, "store", grp)
                zstore_key = (
                    f"mem:{id(zstore_obj)}"
                    if "MemoryStore" in type(zstore_obj).__name__
                    else f"{type(zstore_obj).__qualname__}:{zstore_obj!r}"
                )
                grp_path = str(getattr(grp, "path", getattr(grp, "name", ""))).lstrip("/")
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
                            if "data" in grp:
                                del grp["data"]
                            if "aux" in grp:
                                del grp["aux"]
                            grp.attrs["sscm_store_ref"] = prev_path
                            linked_z = True
                if not linked_z:
                    if "sscm_store_ref" in grp.attrs:
                        del grp.attrs["sscm_store_ref"]
                    _zarr_create_u8_1d(grp, "data", st.framed_data_view(), chunk_len=_ZARR_CHUNK_BYTES)
                    _zarr_create_u8_1d(grp, "aux", st.framed_aux_view(), chunk_len=_ZARR_CHUNK_BYTES)
                    if grp_path:
                        per_zstore[zstore_key] = grp_path
                    linked_z = True
            except Exception:
                linked_z = False

        if not linked_z:
            _zarr_create_u8_1d(grp, "data", st.framed_data_view(), chunk_len=_ZARR_CHUNK_BYTES)
            _zarr_create_u8_1d(grp, "aux", st.framed_aux_view(), chunk_len=_ZARR_CHUNK_BYTES)
    else:
        # HDF5: hard-link `data` and `aux` if this exact `Store` was already written to the same open `h5py.File`!
        linked = False
        if dedup_stores:
            try:
                f_obj = grp.file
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
                        grp["data"] = f_obj[d_path]
                        grp["aux"] = f_obj[a_path]
                        linked = True
                if not linked:
                    d_mv = np.frombuffer(st.framed_data_view(), dtype=np.uint8)
                    a_mv = np.frombuffer(st.framed_aux_view(), dtype=np.uint8)
                    ds_d = grp.create_dataset("data", data=d_mv)
                    ds_a = grp.create_dataset("aux", data=a_mv)
                    per_file[fid] = (ds_d.name, ds_a.name)
                    linked = True
            except Exception:
                linked = False

        if not linked:
            grp.create_dataset("data", data=np.frombuffer(st.framed_data_view(), dtype=np.uint8))
            grp.create_dataset("aux", data=np.frombuffer(st.framed_aux_view(), dtype=np.uint8))

    # Serialize lazy transformation pipeline(s)
    p_grp = _create_subgroup(grp, "pipeline")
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

    return grp


def read_elem(grp: Any, *, verify_checksum: bool = True) -> SSCMMatrix:
    """Read a `SSCMMatrix` from an HDF5 or Zarr group (`encoding-type == 'sscm_matrix'`)."""
    enc_t = grp.attrs.get("encoding-type", None)
    if enc_t is not None and str(enc_t) != ENCODING_TYPE:
        raise ValueError(f"Expected encoding-type={ENCODING_TYPE!r}, got {enc_t!r}")

    is_zarr = _is_zarr_group(grp)
    st = _read_zarr_store(grp, verify_checksum=verify_checksum) if is_zarr else _read_h5_store(grp, verify_checksum=verify_checksum)

    transposed = bool(grp.attrs.get("transposed", False))
    dt = np.dtype(str(grp.attrs.get("dtype", "uint32")))

    if "pipeline" not in grp:
        return SSCMMatrix._from_parts(st, TransformPipeline(dtype=dt), transposed=transposed)

    p_grp = grp["pipeline"]
    n_pipes = int(p_grp.attrs.get("n_pipes", 1))
    if n_pipes == 1:
        pipe = _read_single_pipeline(p_grp)
        return SSCMMatrix._from_parts(st, pipe, transposed=transposed)

    por = _read_array(p_grp, "pipe_of_row").astype(np.int32, copy=False)
    por.setflags(write=False)
    pipes = []
    f_rows = []
    local_row = np.empty(len(por), dtype=np.int64)
    for pid in range(n_pipes):
        sub_p = p_grp[f"pipe_{pid}"]
        pipes.append(_read_single_pipeline(sub_p))
        fr = _read_array(sub_p, "formula_rows").astype(np.int64, copy=False)
        fr.setflags(write=False)
        local_row[fr] = np.arange(len(fr), dtype=np.int64)
        f_rows.append(fr)
    local_row.setflags(write=False)
    multi = _MultiPipelineState(tuple(pipes), por, local_row, tuple(f_rows), tuple(f_rows))
    return SSCMMatrix._from_parts(st, pipes[0], transposed=transposed, multi=multi)


# ---------------------------------------------------------------------------
# Selective Row Reader (`read_rows`) — Reads ONLY `aux` + Touched Byte Spans!
# ---------------------------------------------------------------------------


def _parse_aux_for_selective_rows(aux_bytes: bytes | np.ndarray) -> dict[str, Any]:
    """Parse `SSCMAUX\\x01` header & sections using C `M.unpack_u32` so `read_rows` never reads full `data`."""
    mv = memoryview(aux_bytes)
    if len(mv) < 544 or bytes(mv[:8]) != b"SSCMAUX\x01":
        raise CorruptFormatError("Invalid SSCMAUX\\x01 stream in read_rows")

    vmaj, vmin, end, n_tile_cols, ndense, flags = struct.unpack_from("<HHBBBB", mv, 8)
    n_rows, n_cols, total_nnz, payload_bytes, _, _ = struct.unpack_from("<QQQQQQ", mv, 16)
    if vmaj != 1 or end != 1 or len(mv) < 64 + payload_bytes:
        raise CorruptFormatError("Corrupt SSCMAUX\\x01 header in read_rows")
    _ = vmin

    RG, band, max_value, rsv0 = struct.unpack_from("<IIII", mv, 64)
    tile_col_cuts_all = struct.unpack_from("<65i", mv, 80)
    wm = np.frombuffer(mv[340 : 340 + n_tile_cols], dtype=np.uint8).copy()
    wl = np.frombuffer(mv[404 : 404 + n_tile_cols], dtype=np.uint8).copy()
    sec_len = struct.unpack_from("<6Q", mv, 472)

    N = int(n_rows)
    G = int(n_cols)
    pos_mode = int((flags & 0x01) != 0)
    gene_nnz_exact = bool((flags & 0x02) != 0)
    has_row_order = bool((flags & 0x04) != 0)
    row_order_u64 = bool((flags & 0x08) != 0)
    cell_exc_u64 = bool((flags & 0x10) != 0)
    gene_nnz_u64 = bool((flags & 0x20) != 0)
    has_row_tiles = bool((flags & 0x40) != 0)
    tr_shift = int(rsv0) if has_row_tiles else 0
    if has_row_tiles and (tr_shift < 1 or tr_shift > 6):
        raise CorruptFormatError(f"Invalid Tile Row shift={tr_shift} in read_rows")
    Np = 0 if N == 0 else (((N - 1) >> tr_shift) + 1)

    sec_mv = []
    off = 544
    for slen in sec_len:
        sec_mv.append(mv[off : off + int(slen)])
        off += int(slen)

    rlen = np.empty(Np, dtype=np.uint32)
    cnnz = np.empty(Np, dtype=np.uint32)
    if Np > 0:
        M.unpack_u32(sec_mv[0], Np, rlen)
        M.unpack_u32(sec_mv[1], Np, cnnz)

    rbo = np.empty(Np + 1, dtype=np.uint64)
    rbo[0] = 0
    if Np > 0:
        np.cumsum(rlen, dtype=np.uint64, out=rbo[1:])

    if cell_exc_u64:
        cexc = np.frombuffer(sec_mv[2], dtype="<u8").copy() if Np > 0 else np.empty(0, dtype=np.uint64)
    else:
        cexc32 = np.empty(Np, dtype=np.uint32)
        if Np > 0:
            M.unpack_u32(sec_mv[2], Np, cexc32)
        cexc = cexc32.astype(np.uint64)
    ctot = cnnz.astype(np.uint64) + cexc

    if gene_nnz_u64:
        gnnz_st = np.frombuffer(sec_mv[3], dtype="<u8").copy() if G > 0 else np.empty(0, dtype=np.uint64)
    else:
        gn32 = np.empty(G, dtype=np.uint32)
        if G > 0:
            M.unpack_u32(sec_mv[3], G, gn32)
        gnnz_st = gn32.astype(np.uint64)

    src_u32 = np.empty(G, dtype=np.uint32)
    if G > 0:
        M.unpack_u32(sec_mv[4], G, src_u32)
    src_of_stored = src_u32.astype(np.int32)
    stored_of_src = np.empty(G, dtype=np.int32)
    if G > 0:
        stored_of_src[src_of_stored] = np.arange(G, dtype=np.int32)

    stored_of_row = None
    if has_row_order and N > 0:
        if row_order_u64:
            ros = np.frombuffer(sec_mv[5], dtype="<u8").astype(np.int64)
        else:
            ros32 = np.empty(N, dtype=np.uint32)
            M.unpack_u32(sec_mv[5], N, ros32)
            ros = ros32.astype(np.int64)
        stored_of_row = np.empty(N, dtype=np.int64)
        stored_of_row[ros] = np.arange(N, dtype=np.int64)

    _ = total_nnz
    return {
        "N": N,
        "Np": Np,
        "tile_row_shift": tr_shift,
        "G": G,
        "n_tile_cols": int(n_tile_cols),
        "ndense": int(ndense),
        "RG": int(RG),
        "band": int(band),
        "max_value": int(max_value),
        "pos_mode": pos_mode,
        "gene_nnz_exact": gene_nnz_exact,
        "tile_col_cuts": np.array(tile_col_cuts_all[: int(n_tile_cols) + 1], dtype=np.int32),
        "wm": wm,
        "wl": wl,
        "rlen": rlen,
        "rbo": rbo,
        "cnnz": cnnz,
        "ctot": ctot,
        "gnnz_st": gnnz_st,
        "src_of_stored": src_of_stored,
        "stored_of_src": stored_of_src,
        "stored_of_row": stored_of_row,
    }


def read_rows(
    source: str | os.PathLike[str] | Any,
    rows: slice | np.ndarray | Sequence[int] | Sequence[bool],
    *,
    elem_path: str = "X",
    max_gap_bytes: int = 65536,
) -> SSCMMatrix:
    """Selectively read only `rows` from an on-disk `.h5ad` / `.zarr` path or open HDF5/Zarr group.

    Reads only `aux` plus coalesced byte ranges of `data` corresponding to the requested rows,
    returning a compact self-owned `SSCMMatrix` without reading untouched rows from disk.
    """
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
    aux_arr = np.asarray(ds_aux[:], dtype=np.uint8)
    meta = _parse_aux_for_selective_rows(aux_arr)

    N = meta["N"]
    G = meta["G"]
    tr_shift = meta["tile_row_shift"]
    sor = meta["stored_of_row"]
    rbo = meta["rbo"]

    if tr_shift > 0:
        B = 1 << tr_shift
        if isinstance(rows, slice) and (rows.step is None or int(rows.step) == 1) and sor is None:
            s_start, s_stop, _ = rows.indices(N)
            a = int(s_start)
            b = int(max(s_start, s_stop))
            if a == 0 and b == N:
                return read_elem(grp)
            M_out = b - a
            row_sel_obj_tr: slice | np.ndarray = slice(a, b)
            r_norm_tr: np.ndarray | None = None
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
            else:
                ps_a = a >> tr_shift
                ps_b = ((b - 1) >> tr_shift) + 1
                b_lo = int(rbo[ps_a])
                b_hi = int(rbo[ps_b])
                out_payload_bytes = b_hi - b_lo
                _memory.check(
                    out_payload_bytes + (ps_b - ps_a) * 24 + G * 16,
                    lambda: f"Selective read_rows ({M_out:,} of {N:,} rows)",
                    _memory.READ_ADVICE,
                )
                sub_rlen = np.ascontiguousarray(meta["rlen"][ps_a:ps_b], dtype=np.uint32)
                sub_cnnz = np.ascontiguousarray(meta["cnnz"][ps_a:ps_b], dtype=np.uint32)
                sub_ctot = np.ascontiguousarray(meta["ctot"][ps_a:ps_b], dtype=np.uint64)
                sub_nnz = int(sub_cnnz.sum(dtype=np.uint64))
                payload = np.empty(out_payload_bytes, dtype=np.uint8)
                if out_payload_bytes > 0 and sub_nnz > 0:
                    start_off = HEADER_BYTES + b_lo
                    end_off = HEADER_BYTES + b_hi
                    if not is_zarr and read_h5_contiguous_slice_into(
                        ds_data, start_off, end_off, payload, min_bytes=_PREAD_MIN_BYTES
                    ):
                        pass
                    else:
                        payload[:] = ds_data[start_off:end_off]
                N_win = min(N - (ps_a << tr_shift), (ps_b - ps_a) * B)
                if sub_nnz == 0:
                    w_lay = Layout(
                        n_rows=N_win,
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
                    w_rlen = np.zeros(N_win, dtype=np.uint32)
                    w_cnnz = np.zeros(N_win, dtype=np.uint32)
                    w_ctot = np.zeros(N_win, dtype=np.uint64)
                    w_gnnz = np.zeros(G, dtype=np.uint64)
                    w_chunks: tuple[np.ndarray, ...] = ()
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
                    w_rlen = sub_rlen
                    w_cnnz = sub_cnnz
                    w_ctot = sub_ctot
                    w_gnnz = np.minimum(meta["gnnz_st"], np.uint64(N_win)) if G > 0 else np.zeros(0, dtype=np.uint64)
                    w_chunks = (payload,) if out_payload_bytes > 0 else ()
                wlt = w_lay.c_tuple()
                w_fd = M.frame_data_chunks(wlt, w_lay.src_of_stored, w_lay.stored_of_src, N_win, sub_nnz, w_chunks)
                w_ax = M.build_aux(
                    wlt, w_lay.src_of_stored, w_lay.stored_of_src, N_win, sub_nnz, w_rlen, w_cnnz, w_ctot, w_gnnz, None
                )
                win_store = Store(w_fd, w_ax, verify_checksum=False)
                off_a = a - (ps_a << tr_shift)
                if off_a == 0 and N_win == M_out:
                    sub_store = win_store
                else:
                    sub_store = compact_store_subset(win_store, np.arange(off_a, off_a + M_out, dtype=np.int64))
        else:
            r_norm_tr = _normalize_1d_indexer(rows, N)
            if r_norm_tr is None:
                return read_elem(grp)
            M_out = len(r_norm_tr)
            row_sel_obj_tr = r_norm_tr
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
            else:
                st_idx = sor[r_norm_tr] if sor is not None else r_norm_tr
                ps_idx = st_idx >> tr_shift
                u_ps, inv_ps = np.unique(ps_idx, return_inverse=True)
                u_rlen = np.ascontiguousarray(meta["rlen"][u_ps], dtype=np.uint32)
                u_cnnz = np.ascontiguousarray(meta["cnnz"][u_ps], dtype=np.uint32)
                u_ctot = np.ascontiguousarray(meta["ctot"][u_ps], dtype=np.uint64)
                sub_nnz = int(u_cnnz.sum(dtype=np.uint64))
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
                    h5_bufs = (
                        None
                        if is_zarr
                        else read_h5_coalesced_spans(
                            ds_data, [(HEADER_BYTES + blo, HEADER_BYTES + bhi) for blo, bhi, _, _ in spans_tr]
                        )
                    )
                    if h5_bufs is not None:
                        s_bufs: list[bytes | np.ndarray] = list(h5_bufs)
                    else:
                        s_bufs = [
                            np.asarray(ds_data[HEADER_BYTES + blo : HEADER_BYTES + bhi], dtype=np.uint8)
                            for blo, bhi, _, _ in spans_tr
                        ]
                    pmv = memoryview(payload)
                    for si, (blo, _, ulo, uhi) in enumerate(spans_tr):
                        bmv = memoryview(s_bufs[si])
                        for ui in range(ulo, uhi):
                            out_p = int(ne_pos[ui])
                            d0 = int(dst_off[out_p])
                            d1 = int(dst_off[out_p + 1])
                            pmv[d0:d1] = bmv[int(u_s[ui]) - blo : int(u_e[ui]) - blo]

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
                    w_fd = M.frame_data_chunks(
                        wlt, w_lay.src_of_stored, w_lay.stored_of_src, N_win, sub_nnz, (payload,)
                    )
                    w_ax = M.build_aux(
                        wlt, w_lay.src_of_stored, w_lay.stored_of_src, N_win, sub_nnz, u_rlen, u_cnnz, u_ctot, w_gnnz, None
                    )
                    win_store = Store(w_fd, w_ax, verify_checksum=False)
                    local_rows = np.ascontiguousarray((inv_ps << tr_shift) | (st_idx & (B - 1)), dtype=np.int64)
                    sub_store = compact_store_subset(win_store, local_rows)
        row_sel_obj = row_sel_obj_tr
        r_norm = r_norm_tr
    # Contiguous step-1 `slice(a, b)` fast path when `stored_of_row is None`:
    # reads `ds_data[HEADER_BYTES + rbo[a] : HEADER_BYTES + rbo[b]]` straight into `payload`
    # with zero `np.arange`, zero `np.unique`, and zero per-row Python scatter loops!
    elif isinstance(rows, slice) and (rows.step is None or int(rows.step) == 1) and sor is None:
        s_start, s_stop, _ = rows.indices(N)
        a = int(s_start)
        b = int(max(s_start, s_stop))
        if a == 0 and b == N:
            return read_elem(grp)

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
        dst_cnnz = np.ascontiguousarray(meta["cnnz"][a:b], dtype=np.uint32)
        dst_ctot = np.ascontiguousarray(meta["ctot"][a:b], dtype=np.uint64)
        total_nnz = int(dst_cnnz.sum(dtype=np.uint64))

        payload = np.empty(out_payload_bytes, dtype=np.uint8)
        if out_payload_bytes > 0 and total_nnz > 0:
            start_off = HEADER_BYTES + b_lo
            end_off = HEADER_BYTES + b_hi
            if not is_zarr and read_h5_contiguous_slice_into(
                ds_data, start_off, end_off, payload, min_bytes=_PREAD_MIN_BYTES
            ):
                pass
            elif is_zarr and out_payload_bytes >= _PREAD_MIN_BYTES:
                chunk_len = int(ds_data.chunks[0]) if getattr(ds_data, "chunks", None) else _ZARR_CHUNK_BYTES
                chunk_len = max(chunk_len, 1)
                c0 = start_off // chunk_len
                c1 = (end_off - 1) // chunk_len
                nt = min(16, get_num_threads(), c1 - c0 + 1)
                if nt <= 1:
                    payload[:] = ds_data[start_off:end_off]
                else:
                    z_spans = [
                        (max(start_off, ci * chunk_len), min(end_off, (ci + 1) * chunk_len))
                        for ci in range(c0, c1 + 1)
                    ]

                    def _load_zspan(zp: tuple[int, int]) -> None:
                        zlo, zhi = zp
                        payload[zlo - start_off : zhi - start_off] = ds_data[zlo:zhi]

                    with ThreadPoolExecutor(max_workers=nt) as ex:
                        list(ex.map(_load_zspan, z_spans))
            else:
                payload[:] = ds_data[start_off:end_off]

        if G == 0:
            dst_gnnz_st = np.zeros(0, dtype=np.uint64)
            exact = True
        elif M_out == 0 or total_nnz == 0:
            dst_gnnz_st = np.zeros(G, dtype=np.uint64)
            exact = True
        else:
            dst_gnnz_st = np.minimum(meta["gnnz_st"], np.uint64(M_out))
            exact = False
        row_sel_obj: slice | np.ndarray = slice(a, b)
        r_norm: np.ndarray | None = None
    else:
        r_norm = _normalize_1d_indexer(rows, N)
        if r_norm is None:
            return read_elem(grp)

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

        dst_cnnz = np.ascontiguousarray(meta["cnnz"][st_idx], dtype=np.uint32)
        dst_ctot = np.ascontiguousarray(meta["ctot"][st_idx], dtype=np.uint64)
        total_nnz = int(dst_cnnz.sum(dtype=np.uint64))

        # Assemble payload bytes for `st_idx` by coalescing sorted unique non-empty row spans!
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

            # Merge adjacent/nearby disk spans (`gap <= max_gap_bytes`) up to 16 MiB per coalesced read
            spans: list[tuple[int, int, int, int]] = []  # (byte_lo, byte_hi, u_idx_lo, u_idx_hi)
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

            # Read coalesced spans across threads (Linux, macOS, and Windows!) when local unfiltered HDF5
            h5_span_bufs = (
                None
                if is_zarr
                else read_h5_coalesced_spans(
                    ds_data, [(HEADER_BYTES + blo, HEADER_BYTES + bhi) for blo, bhi, _, _ in spans]
                )
            )
            if h5_span_bufs is not None:
                span_buffers: list[bytes | np.ndarray] = list(h5_span_bufs)
            else:
                span_buffers = [
                    np.asarray(ds_data[HEADER_BYTES + blo : HEADER_BYTES + bhi], dtype=np.uint8)
                    for blo, bhi, _, _ in spans
                ]

            # Map each unique stored row `ui` to `(span_idx, offset_in_span, length)` and scatter into `payload`
            u_buf_slice: list[memoryview] = [memoryview(b"")] * len(u_st)
            for si, (blo, _, ulo, uhi) in enumerate(spans):
                bmv = memoryview(span_buffers[si])
                for ui in range(ulo, uhi):
                    rel_s = int(u_s[ui]) - blo
                    rel_e = int(u_e[ui]) - blo
                    u_buf_slice[ui] = bmv[rel_s:rel_e]

            pmv = memoryview(payload)
            for k_pos, out_i in enumerate(nonempty):
                ui = int(inv[k_pos])
                d0 = int(dst_off[out_i])
                d1 = int(dst_off[out_i + 1])
                pmv[d0:d1] = u_buf_slice[ui]

        # Build Layout & framed Store for the selected `M_out` rows
        if G == 0:
            dst_gnnz_st = np.zeros(0, dtype=np.uint64)
            exact = True
        elif M_out == 0 or total_nnz == 0:
            dst_gnnz_st = np.zeros(G, dtype=np.uint64)
            exact = True
        else:
            max_mult = int(np.bincount(st_idx).max()) if len(np.unique(st_idx)) != M_out else 1
            dst_gnnz_st = np.minimum(meta["gnnz_st"] * np.uint64(max_mult), np.uint64(M_out))
            exact = False
        row_sel_obj = r_norm

    if tr_shift == 0:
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

    dt = np.dtype(str(grp.attrs.get("dtype", "uint32")))
    if "pipeline" not in grp:
        return SSCMMatrix._from_parts(sub_store, TransformPipeline(dtype=dt))

    p_grp = grp["pipeline"]
    n_pipes = int(p_grp.attrs.get("n_pipes", 1))
    if n_pipes == 1:
        pipe = _read_single_pipeline(p_grp, row_sel=row_sel_obj)
        return SSCMMatrix._from_parts(sub_store, pipe)

    # Multi-pipeline selective row slicing
    por_full = _read_array(p_grp, "pipe_of_row").astype(np.int32, copy=False)
    full_pipes = []
    f_rows_full = []
    loc_full = np.empty(len(por_full), dtype=np.int64)
    for pid in range(n_pipes):
        sub_p = p_grp[f"pipe_{pid}"]
        full_pipes.append(_read_single_pipeline(sub_p))
        fr = _read_array(sub_p, "formula_rows").astype(np.int64, copy=False)
        loc_full[fr] = np.arange(len(fr), dtype=np.int64)
        f_rows_full.append(fr)

    # Slice the multi-pipeline metadata to `r_norm` while keeping `sub_store` (`0..M_out-1`)!
    offsets = np.empty(n_pipes + 1, dtype=np.int64)
    grouped_rows = np.empty(M_out, dtype=np.int64)
    orig_pos = np.empty(M_out, dtype=np.int64)
    if M_out == 0:
        return SSCMMatrix._from_parts(sub_store, full_pipes[0].slice_pipeline(np.zeros(0, dtype=np.int64), None))

    if r_norm is None:
        assert isinstance(row_sel_obj, slice)
        r_norm = np.arange(row_sel_obj.start, row_sel_obj.stop, dtype=np.int64)
    M.bucket_rows_by_pipe(por_full, r_norm, n_pipes, offsets, grouped_rows, orig_pos)
    active = [p for p in range(n_pipes) if offsets[p + 1] > offsets[p]]
    if len(active) == 1:
        p0 = active[0]
        return SSCMMatrix._from_parts(sub_store, full_pipes[p0].slice_pipeline(loc_full[r_norm], None))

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
        new_pipes.append(full_pipes[old_pid].slice_pipeline(loc_full[g_r], None))
        new_f_rows.append(o_p)
    new_por.setflags(write=False)
    new_loc.setflags(write=False)
    multi = _MultiPipelineState(tuple(new_pipes), new_por, new_loc, tuple(new_f_rows), tuple(new_f_rows))
    return SSCMMatrix._from_parts(sub_store, new_pipes[0], multi=multi)


# ---------------------------------------------------------------------------
# Streaming `.h5ad` Converter (`convert_h5ad`)
# ---------------------------------------------------------------------------


def convert_h5ad(
    src_path: str | os.PathLike[str],
    dst_path: str | os.PathLike[str],
    *,
    chunk_rows: int = 32768,
    overwrite: bool = False,
    RG: int = 2048,
    band: int = 256,
    dense_p: float = 0.28,
    validate: bool = False,
) -> None:
    """Stream-convert an existing `.h5ad` file's raw count `X` (CSR or dense) into `sscm_matrix` format.

    Copies metadata groups (`obs`, `var`, `uns`, `obsm`, `varm`, `obsp`, `varp`) directly at the HDF5 level
    and encodes `X` in bounded `chunk_rows` slices so the full uncompressed CSR is never materialized in RAM.
    """
    import shutil
    import h5py
    import scipy.sparse as sp

    src = Path(src_path)
    dst = Path(dst_path)
    if dst.exists() and not overwrite:
        raise FileExistsError(f"Destination {dst} already exists (pass overwrite=True to replace)")

    tmp = dst.resolve().parent / f".{dst.name}.tmp-{os.getpid()}-{uuid.uuid4().hex[:12]}"
    try:
        with h5py.File(src, "r") as fin, h5py.File(tmp, "w") as fout:
            for k, v in fin.attrs.items():
                fout.attrs[k] = v

            for key in fin.keys():
                if key == "X":
                    continue
                fin.copy(key, fout, name=key)

            if "X" in fin:
                x_obj = fin["X"]
                enc = str(x_obj.attrs.get("encoding-type", ""))
                if enc == ENCODING_TYPE:
                    fin.copy("X", fout, name="X")
                elif enc in ("csr_matrix", "csr"):
                    shape = tuple(int(d) for d in x_obj.attrs["shape"])
                    N, G = shape
                    ip_ds = x_obj["indptr"]
                    idx_ds = x_obj["indices"]
                    dat_ds = x_obj["data"]
                    orig_dt = dat_ds.dtype
                    ip_all = np.asarray(ip_ds[...], dtype=np.int64)
                    chunks = []
                    if N == 0:
                        chunks.append(sp.csr_matrix((0, G), dtype=orig_dt))
                    else:
                        for r0 in range(0, N, chunk_rows):
                            r1 = min(r0 + chunk_rows, N)
                            p0, p1 = int(ip_all[r0]), int(ip_all[r1])
                            sub_ip = ip_all[r0 : r1 + 1] - p0
                            sub_idx = np.asarray(idx_ds[p0:p1])
                            sub_dat = np.asarray(dat_ds[p0:p1])
                            chunks.append(sp.csr_matrix((sub_dat, sub_idx, sub_ip), shape=(r1 - r0, G)))
                    st = encode_csr_chunks(chunks, RG=RG, band=band, dense_p=dense_p, validate=validate)
                    mat = SSCMMatrix(st, dtype=orig_dt)
                    write_elem(fout, "X", mat)
                elif isinstance(x_obj, h5py.Dataset):
                    N, G = int(x_obj.shape[0]), int(x_obj.shape[1])
                    orig_dt = x_obj.dtype
                    chunks = []
                    if N == 0:
                        chunks.append(sp.csr_matrix((0, G), dtype=orig_dt))
                    else:
                        for r0 in range(0, N, chunk_rows):
                            r1 = min(r0 + chunk_rows, N)
                            chunks.append(sp.csr_matrix(np.asarray(x_obj[r0:r1])))
                    st = encode_csr_chunks(chunks, RG=RG, band=band, dense_p=dense_p, validate=validate)
                    mat = SSCMMatrix(st, dtype=orig_dt)
                    write_elem(fout, "X", mat)
                else:
                    fin.copy("X", fout, name="X")
            fout.flush()
        os.replace(tmp, dst)
    except BaseException:
        if tmp.exists():
            try:
                tmp.unlink()
            except OSError:
                shutil.rmtree(tmp, ignore_errors=True)
        raise
