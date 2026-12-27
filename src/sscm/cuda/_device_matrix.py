"""GPU-resident `DeviceStore` and `DeviceSSCMMatrix` (`sscm.cuda`).

Provides:
- `DeviceStore`: zero-host-duplication upload of `sscm.Store` to CUDA VRAM (or `EmuBackend`),
  with 64-word EOF zero-padding, `> 4 GiB` row-group offset safety, and cached subset column maps.
- `DeviceSSCMMatrix`: full GPU sparse count matrix supporting lazy 2-layer `TransformPipeline`
  (`phi_core` + `r_post` + `c_post` + `LowRankOffset` + `GroupOffset`), multi-formula `vstack`
  partitions, `read_dense` (`T1`/`T2`), `read_csr` (`T4_csr`), `read_tokens` (`T4_tok`),
  direct compressed `@` (`SpMM`/`rSpMM`), `sum`/`mean`/`mean_var`, and zero-copy DLPack / CuPy / PyTorch interop.
"""

from __future__ import annotations

import ctypes
import hashlib
import math
from collections.abc import Sequence
from dataclasses import dataclass
from typing import Any, Literal

import numpy as np
import scipy.sparse as sp

from .._lib import M
from .._matrix import SSCMMatrix
from .._store import Store
from .._transforms import (
    OP_COLMUL,
    CompositeOffset,
    DictVec,
    GroupOffset,
    LowRankOffset,
    OffsetTerm,
    TransformPipeline,
    _pipe_guarantees_strictly_nonzero,
    vt_for_dtype,
)

try:
    from .._types import TokenBatch
except ImportError:
    try:
        from .. import TokenBatch  # type: ignore[attr-defined]
    except ImportError:
        from typing import NamedTuple

        class TokenBatch(NamedTuple):  # type: ignore[no-redef]
            """Jagged padded token batch `(col_ids, values, lengths)` (`-1` / `0.0` pad)."""

            col_ids: Any
            values: Any
            lengths: Any


from ._backend import (
    CupyBackend,
    EmuBackend,
    get_backend,
    pack_gpu_pipe_bytes,
    raise_if_kernel_error,
    wrap_cuda_stream,
)

_DTYPE_NAMES = frozenset(
    {
        "float16",
        "float32",
        "float64",
        "bfloat16",
        "int8",
        "int16",
        "int32",
        "int64",
        "uint8",
        "uint16",
        "uint32",
        "uint64",
        "bool",
        "bool_",
        "f2",
        "f4",
        "f8",
        "i1",
        "i2",
        "i4",
        "i8",
        "u1",
        "u2",
        "u4",
        "u8",
    }
)


@dataclass
class _ColMapping:
    ncol: int
    colmap: Any  # int32[n_cols]
    tile_keep: Any | None  # int32[grid_cols] or None
    dup_ptr: Any | None  # int64[n_cols + 1] or None
    dup_cols: Any | None  # int32[n_dup] or None
    col_idx_h: np.ndarray | None  # int64[ncol] logical source columns or None
    has_dup: bool


def _build_col_mapping(
    backend: CupyBackend | EmuBackend,
    stored_of_src_h: np.ndarray,
    col_cuts_h: np.ndarray,
    n_cols: int,
    grid_cols: int,
    col_idx_h: np.ndarray | None,
    *,
    src_of_stored_dev: Any = None,
) -> _ColMapping:
    if col_idx_h is None:
        if src_of_stored_dev is not None:
            cm_dev = src_of_stored_dev
        else:
            sos_h = np.empty(n_cols, dtype=np.int32)
            if n_cols > 0:
                sos_h[stored_of_src_h] = np.arange(n_cols, dtype=np.int32)
            cm_dev = backend.asarray(sos_h, dtype=np.int32)
        return _ColMapping(
            ncol=n_cols,
            colmap=cm_dev,
            tile_keep=None,
            dup_ptr=None,
            dup_cols=None,
            col_idx_h=None,
            has_dup=False,
        )

    cidx = np.ascontiguousarray(col_idx_h, dtype=np.int64)
    ncol = int(len(cidx))
    if ncol == 0 or n_cols == 0:
        return _ColMapping(
            ncol=ncol,
            colmap=backend.asarray(np.full(n_cols, -1, dtype=np.int32)),
            tile_keep=backend.asarray(np.zeros(grid_cols, dtype=np.int32)),
            dup_ptr=None,
            dup_cols=None,
            col_idx_h=cidx,
            has_dup=False,
        )

    # Check if `cidx` contains duplicate source columns
    counts_src = np.bincount(cidx, minlength=n_cols)
    has_dup = bool(counts_src.max(initial=0) > 1)

    if not has_dup:
        cm_h = np.full(n_cols, -1, dtype=np.int32)
        cm_h[stored_of_src_h[cidx]] = np.arange(ncol, dtype=np.int32)
        keep_h = np.array(
            [int(np.any(cm_h[col_cuts_h[t] : col_cuts_h[t + 1]] >= 0)) for t in range(grid_cols)],
            dtype=np.int32,
        )
        return _ColMapping(
            ncol=ncol,
            colmap=backend.asarray(cm_h),
            tile_keep=backend.asarray(keep_h),
            dup_ptr=None,
            dup_cols=None,
            col_idx_h=cidx,
            has_dup=False,
        )

    # Duplicate output columns: build CSR-style `dup_ptr[n_cols + 1]` -> `dup_cols` indexed by stored col `sid`
    cnt_st = np.empty(n_cols, dtype=np.int64)
    cnt_st[stored_of_src_h] = counts_src
    dptr_h = np.zeros(n_cols + 1, dtype=np.int64)
    np.cumsum(cnt_st, out=dptr_h[1:])
    dcols_h = np.empty(int(dptr_h[-1]), dtype=np.int32)
    cursors = dptr_h[:-1].copy()
    for out_c, src_c in enumerate(cidx):
        sid = int(stored_of_src_h[int(src_c)])
        pos = int(cursors[sid])
        dcols_h[pos] = out_c
        cursors[sid] = pos + 1

    keep_h = np.array(
        [int((dptr_h[col_cuts_h[t + 1]] - dptr_h[col_cuts_h[t]]) > 0) for t in range(grid_cols)],
        dtype=np.int32,
    )
    cm_dummy = np.where(cnt_st > 0, 0, -1).astype(np.int32)
    return _ColMapping(
        ncol=ncol,
        colmap=backend.asarray(cm_dummy),
        tile_keep=backend.asarray(keep_h),
        dup_ptr=backend.asarray(dptr_h),
        dup_cols=backend.asarray(dcols_h),
        col_idx_h=cidx,
        has_dup=True,
    )


def _choose_warps_and_split(nslot: int, est_nnz_per_row: float) -> tuple[int, int]:
    est_chunks = max(1.0, est_nnz_per_row / 64.0)
    if est_chunks >= 16.0:
        nw = 8
        split = 2 if (nslot <= 256 and est_chunks >= 32.0) else 1
    else:
        nw = 4
        split = 2 if (nslot <= 256 and est_chunks >= 10.0) else 1
    return nw, split


_TRIVIAL_PIPE_CACHE: dict[tuple[int, int, int, bool], tuple[Any, Any]] = {}


def _prepare_pipe_struct(
    backend: CupyBackend | EmuBackend,
    pipe: TransformPipeline,
    stored_of_src_h: np.ndarray,
    col_map: _ColMapping,
    row_sel_h: np.ndarray | None,
    *,
    force_f64_vt: bool = False,
) -> tuple[Any, list[Any], bool]:
    """Upload Layer-1 `SSCMGpuPipe` (1760 B) and its referenced 1D vectors to `backend`.

    Returns `(pipe_dev_buf, keepalive_list, nz_only)`.
    """
    vt = vt_for_dtype(pipe.dtype)
    if (force_f64_vt or pipe.offset is not None) and vt == M.VT_F32:
        vt = M.VT_F64
    is_no_ops = len(pipe.ops) == 0 and pipe.r_post is None and pipe.c_post is None
    if is_no_ops and vt not in (M.VT_BOOL, M.VT_F32):
        return None, [], False

    has_colmul = any(op.code == OP_COLMUL for op in pipe.ops)
    eval_mode = M.EVAL_INLINE if has_colmul else M.EVAL_LUT
    per_slot = row_sel_h is not None

    if is_no_ops:
        ck = (id(backend), int(getattr(backend, "device_id", -1)), int(vt), bool(per_slot))
        cached = _TRIVIAL_PIPE_CACHE.get(ck)
        if cached is not None and cached[0] is backend:
            p_dev = cached[1]
            return p_dev, [p_dev], False
        raw_triv = pack_gpu_pipe_bytes(
            op_codes=[],
            op_args=[],
            op_args2=[],
            op_vec_ptrs=[],
            op_vec_code_ptrs=[],
            op_vec_kinds=[],
            op_vec_row_offs=[],
            op_vec_row_idxs=[],
            r_post_ptr=0,
            r_post_code_ptr=0,
            r_post_kind=0,
            r_post_row_off=0,
            r_post_row_idx=0,
            c_post_ptr=0,
            eval_mode=eval_mode,
            vt=vt,
            per_slot_row=per_slot,
        )
        p_dev = backend.asarray(raw_triv, dtype=np.uint8)
        if len(_TRIVIAL_PIPE_CACHE) >= 32:
            _TRIVIAL_PIPE_CACHE.clear()
        _TRIVIAL_PIPE_CACHE[ck] = (backend, p_dev)
        return p_dev, [p_dev], False

    keepalive: list[Any] = []
    op_codes: list[int] = []
    op_args: list[float] = []
    op_args2: list[float] = []
    op_ptrs: list[int] = []
    op_code_ptrs: list[int] = []
    op_kinds: list[int] = []
    op_row_offs: list[int] = []
    op_row_idxs: list[int] = []
    blob_cache: dict[int, Any] = {}

    def _map_col_vec(v: Any) -> Any:
        # `pipe` column vectors have length `col_map.ncol` (already sliced to view cols if view was sliced).
        v_arr = np.asarray(v, dtype=np.float64)
        if col_map.has_dup:
            arr = np.ascontiguousarray(v_arr, dtype=np.float64)
        elif col_map.col_idx_h is None:
            n_c = len(stored_of_src_h)
            arr = np.empty(n_c, dtype=np.float64)
            if n_c > 0:
                arr[stored_of_src_h] = v_arr
        else:
            n_c = len(stored_of_src_h)
            arr = np.zeros(n_c, dtype=np.float64)
            if len(col_map.col_idx_h) > 0:
                arr[stored_of_src_h[col_map.col_idx_h]] = v_arr
        dev_v = backend.asarray(arr, dtype=np.float64)
        keepalive.append(dev_v)
        return dev_v

    def _map_row_vec(v: Any) -> tuple[int, int, int, int, int]:
        sub_v = v[row_sel_h] if row_sel_h is not None else v
        if isinstance(sub_v, DictVec):
            bid = id(sub_v.blob)
            dev_b = blob_cache.get(bid)
            if dev_b is None:
                dev_b = backend.asarray(sub_v.blob, dtype=np.uint8)
                blob_cache[bid] = dev_b
                keepalive.append(dev_b)
            bptr = backend.ptr(dev_b)
            if sub_v.dict_vals.base is sub_v.blob:
                dptr = bptr + 64
            else:
                dev_dv = backend.asarray(np.ascontiguousarray(sub_v.dict_vals, dtype=np.float64), dtype=np.float64)
                keepalive.append(dev_dv)
                dptr = backend.ptr(dev_dv)
            ri_ptr = 0
            if sub_v._row_idx is not None:
                dev_ri = backend.asarray(np.ascontiguousarray(sub_v._row_idx, dtype=np.int64), dtype=np.int64)
                keepalive.append(dev_ri)
                ri_ptr = backend.ptr(dev_ri)
            return dptr, bptr, 1, int(sub_v._row_offset), ri_ptr
        arr = np.ascontiguousarray(sub_v, dtype=np.float64)
        dev_v = backend.asarray(arr, dtype=np.float64)
        keepalive.append(dev_v)
        return backend.ptr(dev_v), 0, 0, 0, 0

    for op in pipe.ops:
        op_codes.append(int(op.code))
        op_args.append(float(op.arg))
        op_args2.append(float(op.arg2))
        if op.vec is None:
            op_ptrs.append(0)
            op_code_ptrs.append(0)
            op_kinds.append(0)
            op_row_offs.append(0)
            op_row_idxs.append(0)
        elif op.code == OP_COLMUL:
            dv = _map_col_vec(op.vec)
            op_ptrs.append(backend.ptr(dv))
            op_code_ptrs.append(0)
            op_kinds.append(0)
            op_row_offs.append(0)
            op_row_idxs.append(0)
        else:
            p_val, p_cod, k_val, r_off, r_idx_ptr = _map_row_vec(op.vec)
            op_ptrs.append(p_val)
            op_code_ptrs.append(p_cod)
            op_kinds.append(k_val)
            op_row_offs.append(r_off)
            op_row_idxs.append(r_idx_ptr)

    rp_ptr = 0
    rp_code_ptr = 0
    rp_kind = 0
    rp_row_off = 0
    rp_row_idx = 0
    if pipe.r_post is not None:
        rp_ptr, rp_code_ptr, rp_kind, rp_row_off, rp_row_idx = _map_row_vec(pipe.r_post)

    cp_ptr = 0
    if pipe.c_post is not None:
        dcp = _map_col_vec(pipe.c_post)
        cp_ptr = backend.ptr(dcp)

    raw_struct = pack_gpu_pipe_bytes(
        op_codes=op_codes,
        op_args=op_args,
        op_args2=op_args2,
        op_vec_ptrs=op_ptrs,
        op_vec_code_ptrs=op_code_ptrs,
        op_vec_kinds=op_kinds,
        op_vec_row_offs=op_row_offs,
        op_vec_row_idxs=op_row_idxs,
        r_post_ptr=rp_ptr,
        r_post_code_ptr=rp_code_ptr,
        r_post_kind=rp_kind,
        r_post_row_off=rp_row_off,
        r_post_row_idx=rp_row_idx,
        c_post_ptr=cp_ptr,
        eval_mode=eval_mode,
        vt=vt,
        per_slot_row=per_slot,
    )
    pipe_dev = backend.asarray(raw_struct, dtype=np.uint8)
    keepalive.append(pipe_dev)
    nz_only = not _pipe_guarantees_strictly_nonzero(pipe)
    return pipe_dev, keepalive, nz_only


def _apply_offset_to_dense(
    backend: CupyBackend | EmuBackend,
    out_dense: Any,
    offset: OffsetTerm | None,
    row_sel_h: np.ndarray | None,
    extra_col_sel_h: np.ndarray | None,
    *,
    stream: Any = None,
) -> None:
    """Apply `LowRankOffset` / `GroupOffset` / `CompositeOffset` in-place onto `out_dense[nslot, ncol]`."""
    if offset is None:
        return
    nslot, ncol = int(out_dense.shape[0]), int(out_dense.shape[1])
    if nslot == 0 or ncol == 0:
        return

    is_f32 = np.dtype(out_dense.dtype) == np.dtype("float32")
    xp = backend.xp

    if isinstance(offset, CompositeOffset):
        for term in offset.terms:
            _apply_offset_to_dense(backend, out_dense, term, row_sel_h, extra_col_sel_h, stream=stream)
        return

    if isinstance(offset, LowRankOffset):
        if offset.rank == 0:
            return
        u_sub = offset.u if row_sel_h is None else offset.u[row_sel_h]
        v_sub = offset.v if extra_col_sel_h is None else offset.v[extra_col_sel_h]
        dt = np.float32 if is_f32 else np.float64
        if backend.is_gpu and stream is not None:
            cp = backend.cp
            ext = wrap_cuda_stream(cp, stream, backend.device_id)
            with cp.cuda.Device(backend.device_id), ext:
                u_d = cp.asarray(np.ascontiguousarray(u_sub, dtype=dt))
                v_d = cp.asarray(np.ascontiguousarray(v_sub, dtype=dt))
                out_dense += u_d @ v_d.T
        else:
            u_d = backend.asarray(np.ascontiguousarray(u_sub, dtype=dt))
            v_d = backend.asarray(np.ascontiguousarray(v_sub, dtype=dt))
            out_dense += xp.matmul(u_d, v_d.T)
        return

    if isinstance(offset, GroupOffset):
        gid_sub = offset.group_id if row_sel_h is None else offset.group_id[row_sel_h]
        rs_sub = None if offset.row_scale is None else (offset.row_scale if row_sel_h is None else offset.row_scale[row_sel_h])
        tab_sub = offset.table if extra_col_sel_h is None else offset.table[:, extra_col_sel_h]

        gid_d = backend.asarray(np.ascontiguousarray(gid_sub, dtype=np.int32))
        rs_d = None if rs_sub is None else backend.asarray(np.ascontiguousarray(rs_sub, dtype=np.float64))
        tab_d = backend.asarray(np.ascontiguousarray(tab_sub, dtype=np.float64))

        kname = "sscm_add_group_offset_f32" if is_f32 else "sscm_add_group_offset_f64"
        total = nslot * ncol
        grid_x = min(4096, (total + 255) // 256)
        backend.launch(
            kname,
            (grid_x,),
            256,
            (out_dense, nslot, ncol, gid_d, offset.n_groups, rs_d, tab_d),
            stream=stream,
        )


def _resolve_kernel_dtype(tgt_dt: np.dtype) -> tuple[bool, Any]:
    use_f64 = tgt_dt == np.dtype("float64") or (tgt_dt.kind in ("i", "u") and tgt_dt.itemsize >= 4)
    return use_f64, (np.float64 if use_f64 else np.float32)


def _cast_dev_array(backend: CupyBackend | EmuBackend, arr: Any, kern_dt: Any, tgt_dt: np.dtype) -> Any:
    if tgt_dt == np.dtype(kern_dt):
        return arr
    if tgt_dt == np.dtype("uint64"):
        xp_loc = backend.xp
        neg_u = xp_loc.minimum(arr, 0).astype(np.int64).astype(np.uint64)
        pos_u = xp_loc.maximum(arr, 0).astype(np.uint64)
        return xp_loc.where(arr < 0, neg_u, pos_u)
    if tgt_dt.kind == "u":
        return arr.astype(np.int64).astype(tgt_dt)
    return arr.astype(tgt_dt)


def _launch_dense(
    backend: CupyBackend | EmuBackend,
    *,
    W: Any,
    nwords: int,
    rg_base: Any | None,
    rec_off: Any,
    stored_of_row: Any | None,
    wm_arr: Any,
    wl_arr: Any,
    col_cuts: Any,
    n_store_rows: int,
    grid_cols: int,
    rows_d: Any | None,
    nslot: int,
    cmap: _ColMapping,
    pipe_d: Any,
    tgt_dt: np.dtype,
    nw: int,
    split: int,
    offset: OffsetTerm | None = None,
    offset_row_sel_h: np.ndarray | None = None,
    offset_col_sel_h: np.ndarray | None = None,
    err_d: Any | None = None,
    stream: Any = None,
) -> Any:
    ncol = cmap.ncol
    use_f64, kern_dt = _resolve_kernel_dtype(tgt_dt)
    out = backend.zeros((nslot, ncol), dtype=kern_dt)
    if nslot == 0 or ncol == 0:
        return out.astype(tgt_dt, copy=False)

    sfx = "f64" if use_f64 else "f32"
    backend.launch(
        f"sscm_dense_{nw}w_{sfx}",
        (nslot, split),
        nw * backend.warp_size,
        (
            W,
            nwords,
            rg_base,
            rec_off,
            stored_of_row,
            wm_arr,
            wl_arr,
            col_cuts,
            n_store_rows,
            grid_cols,
            rows_d,
            nslot,
            cmap.colmap,
            cmap.tile_keep,
            cmap.dup_ptr,
            cmap.dup_cols,
            pipe_d,
            out,
            ncol,
            err_d,
        ),
        stream=stream,
    )
    if offset is not None:
        _apply_offset_to_dense(backend, out, offset, offset_row_sel_h, offset_col_sel_h, stream=stream)
    if err_d is not None:
        raise_if_kernel_error(int(backend.to_numpy(err_d)[0]))
    return _cast_dev_array(backend, out, kern_dt, tgt_dt)


def _launch_csr(
    backend: CupyBackend | EmuBackend,
    *,
    W: Any,
    nwords: int,
    rg_base: Any | None,
    rec_off: Any,
    stored_of_row: Any | None,
    wm_arr: Any,
    wl_arr: Any,
    col_cuts: Any,
    n_store_rows: int,
    grid_cols: int,
    rows_d: Any | None,
    nslot: int,
    src_of_stored: Any,
    row_nnz_d: Any | None,
    cmap: _ColMapping,
    pipe_d: Any,
    nz_only: bool,
    full_unfiltered: bool,
    tgt_dt: np.dtype,
    nw: int,
    split: int,
    sort_indices: bool = False,
    err_d: Any | None = None,
    stream: Any = None,
) -> tuple[Any, Any, Any]:
    ncol = cmap.ncol
    if nslot == 0 or ncol == 0:
        return (
            backend.zeros(nslot + 1, dtype=np.int64),
            backend.empty(0, dtype=np.int32),
            backend.empty(0, dtype=tgt_dt),
        )
    use_f64, kern_dt = _resolve_kernel_dtype(tgt_dt)
    sfx = "f64" if use_f64 else "f32"
    xp = backend.xp

    if full_unfiltered and row_nnz_d is not None:
        out_indptr = backend.zeros(nslot + 1, dtype=np.int64)
        rnnz_sub = row_nnz_d if rows_d is None else row_nnz_d[rows_d]
        xp.cumsum(rnnz_sub.astype(np.int64), out=out_indptr[1:])
        tot_nnz = int(backend.to_numpy(out_indptr[-1]))
        out_idx = backend.empty(max(tot_nnz, 1), dtype=np.int32)
        out_val = backend.empty(max(tot_nnz, 1), dtype=kern_dt)
        if tot_nnz > 0:
            backend.launch(
                f"sscm_csr_{nw}w_{sfx}",
                (nslot, split),
                nw * backend.warp_size,
                (
                    W,
                    nwords,
                    rg_base,
                    rec_off,
                    stored_of_row,
                    wm_arr,
                    wl_arr,
                    col_cuts,
                    n_store_rows,
                    grid_cols,
                    rows_d,
                    nslot,
                    src_of_stored,
                    pipe_d,
                    out_indptr,
                    out_idx,
                    out_val,
                    err_d,
                ),
                stream=stream,
            )
    else:
        row_counts = backend.zeros(nslot, dtype=np.int64)
        backend.launch(
            "sscm_csr_sub_count_4w",
            (nslot,),
            4 * backend.warp_size,
            (
                W,
                nwords,
                rg_base,
                rec_off,
                stored_of_row,
                wm_arr,
                wl_arr,
                col_cuts,
                n_store_rows,
                grid_cols,
                rows_d,
                nslot,
                cmap.colmap,
                cmap.tile_keep,
                cmap.dup_ptr,
                cmap.dup_cols,
                pipe_d,
                int(nz_only),
                row_counts,
                err_d,
            ),
            stream=stream,
        )
        out_indptr = backend.zeros(nslot + 1, dtype=np.int64)
        xp.cumsum(row_counts, out=out_indptr[1:])
        tot_nnz = int(backend.to_numpy(out_indptr[-1]))
        out_idx = backend.empty(max(tot_nnz, 1), dtype=np.int32)
        out_val = backend.empty(max(tot_nnz, 1), dtype=kern_dt)
        if tot_nnz > 0:
            backend.launch(
                f"sscm_csr_sub_fill_4w_{sfx}",
                (nslot,),
                4 * backend.warp_size,
                (
                    W,
                    nwords,
                    rg_base,
                    rec_off,
                    stored_of_row,
                    wm_arr,
                    wl_arr,
                    col_cuts,
                    n_store_rows,
                    grid_cols,
                    rows_d,
                    nslot,
                    cmap.colmap,
                    cmap.tile_keep,
                    cmap.dup_ptr,
                    cmap.dup_cols,
                    pipe_d,
                    int(nz_only),
                    out_indptr,
                    out_idx,
                    out_val,
                    err_d,
                ),
                stream=stream,
            )

    if err_d is not None:
        raise_if_kernel_error(int(backend.to_numpy(err_d)[0]))

    out_idx = out_idx[:tot_nnz]
    val_cast = _cast_dev_array(backend, out_val[:tot_nnz], kern_dt, tgt_dt)
    if sort_indices and tot_nnz > 0:
        if backend.is_gpu:
            import cupyx.scipy.sparse as cpx_sp

            mat_sp = cpx_sp.csr_matrix((val_cast, out_idx, out_indptr), shape=(nslot, ncol))
            mat_sp.sort_indices()
            return mat_sp.indptr.astype(np.int64, copy=False), mat_sp.indices, mat_sp.data
        mat_sp = sp.csr_matrix((val_cast, out_idx, out_indptr), shape=(nslot, ncol))
        mat_sp.sort_indices()
        return (
            np.ascontiguousarray(mat_sp.indptr, dtype=np.int64),
            np.ascontiguousarray(mat_sp.indices, dtype=np.int32),
            np.ascontiguousarray(mat_sp.data, dtype=tgt_dt),
        )
    return out_indptr, out_idx, val_cast


def _pack_csr_to_tokens_gpu(
    backend: CupyBackend | EmuBackend,
    *,
    nslot: int,
    ip_c: Any,
    idx_c: Any,
    dat_c: Any,
    max_tokens: int | None,
    truncate_policy: Literal["first", "top_values"],
    stream: Any = None,
) -> TokenBatch:
    if max_tokens is None:
        max_raw = int(backend.to_numpy((ip_c[1:] - ip_c[:-1]).max())) if nslot > 0 else 0
        eff_w = max(1, max_raw)
    else:
        eff_w = max(0, int(max_tokens))

    if eff_w == 0:
        return TokenBatch(
            backend.empty((nslot, 0), dtype=np.int32),
            backend.empty((nslot, 0), dtype=np.float32),
            backend.zeros(nslot, dtype=np.int32),
        )

    tok_ids = backend.empty((nslot, eff_w), dtype=np.int32)
    tok_vals = backend.empty((nslot, eff_w), dtype=np.float32)
    lengths = backend.empty(nslot, dtype=np.int32)
    if nslot > 0:
        backend.launch(
            "sscm_pack_csr_tokens_4w",
            (nslot,),
            4 * backend.warp_size,
            (
                ip_c,
                idx_c,
                dat_c,
                nslot,
                eff_w,
                1 if truncate_policy == "top_values" else 0,
                tok_ids,
                tok_vals,
                lengths,
            ),
            stream=stream,
        )
    return TokenBatch(tok_ids, tok_vals, lengths)


def _launch_tokens(
    backend: CupyBackend | EmuBackend,
    *,
    W: Any,
    nwords: int,
    rg_base: Any | None,
    rec_off: Any,
    stored_of_row: Any | None,
    wm_arr: Any,
    wl_arr: Any,
    col_cuts: Any,
    n_store_rows: int,
    grid_cols: int,
    rows_d: Any | None,
    nslot: int,
    src_of_stored: Any,
    row_nnz_d: Any | None,
    cap_tok: int,
    cmap: _ColMapping,
    pipe_d: Any,
    nz_only: bool,
    unfiltered_cols: bool,
    max_tokens: int | None,
    truncate_policy: Literal["first", "top_values"],
    nw: int,
    split: int,
    is_monotone_cols: bool = False,
    err_d: Any | None = None,
    stream: Any = None,
) -> TokenBatch:
    if nslot == 0:
        w0 = 0 if max_tokens is None else max(int(max_tokens), 0)
        return TokenBatch(
            backend.empty((0, w0), dtype=np.int32),
            backend.empty((0, w0), dtype=np.float32),
            backend.empty(0, dtype=np.int32),
        )

    can_fast_tok = (
        unfiltered_cols
        and is_monotone_cols
        and not nz_only
        and (truncate_policy == "first" or max_tokens is None)
        and (max_tokens is not None or row_nnz_d is not None)
    )
    if not can_fast_tok:
        ip_c, idx_c, dat_c = _launch_csr(
            backend,
            W=W,
            nwords=nwords,
            rg_base=rg_base,
            rec_off=rec_off,
            stored_of_row=stored_of_row,
            wm_arr=wm_arr,
            wl_arr=wl_arr,
            col_cuts=col_cuts,
            n_store_rows=n_store_rows,
            grid_cols=grid_cols,
            rows_d=rows_d,
            nslot=nslot,
            src_of_stored=src_of_stored,
            row_nnz_d=row_nnz_d,
            cmap=cmap,
            pipe_d=pipe_d,
            nz_only=nz_only,
            full_unfiltered=unfiltered_cols and not nz_only,
            tgt_dt=np.dtype("float32"),
            nw=nw,
            split=split,
            sort_indices=False,
            err_d=err_d,
            stream=stream,
        )
        return _pack_csr_to_tokens_gpu(
            backend,
            nslot=nslot,
            ip_c=ip_c,
            idx_c=idx_c,
            dat_c=dat_c,
            max_tokens=max_tokens,
            truncate_policy=truncate_policy,
            stream=stream,
        )

    if max_tokens is not None:
        width = int(max_tokens)
    else:
        assert row_nnz_d is not None
        d_max_tok = backend.zeros(1, dtype=np.int32)
        grid_mt = min(1024, max(1, (nslot + 255) // 256))
        backend.launch(
            "sscm_max_tok",
            (grid_mt,),
            256,
            (row_nnz_d, n_store_rows, rows_d, nslot, max(1, int(cap_tok)), d_max_tok, err_d),
            stream=stream,
        )
        width = max(1, int(backend.to_numpy(d_max_tok)[0]))

    if width <= 0:
        if err_d is not None:
            raise_if_kernel_error(int(backend.to_numpy(err_d)[0]))
        return TokenBatch(
            backend.empty((nslot, 0), dtype=np.int32),
            backend.empty((nslot, 0), dtype=np.float32),
            backend.zeros(nslot, dtype=np.int32),
        )

    d_width = backend.asarray(np.array([width], dtype=np.int32))
    tok_ids = backend.empty((nslot, width), dtype=np.int32)
    tok_vals = backend.empty((nslot, width), dtype=np.float32)
    lengths = backend.empty(nslot, dtype=np.int32)
    backend.launch(
        f"sscm_tok_{nw}w_f32",
        (nslot, split),
        nw * backend.warp_size,
        (
            W,
            nwords,
            rg_base,
            rec_off,
            stored_of_row,
            wm_arr,
            wl_arr,
            col_cuts,
            n_store_rows,
            grid_cols,
            rows_d,
            nslot,
            src_of_stored,
            pipe_d,
            d_width,
            tok_ids,
            tok_vals,
            lengths,
            err_d,
        ),
        stream=stream,
    )
    if err_d is not None:
        raise_if_kernel_error(int(backend.to_numpy(err_d)[0]))
    return TokenBatch(tok_ids, tok_vals, lengths)


SSCM_GPU_RG = 2048
SSCM_GPU_RG_SHIFT = 11


class DeviceStore:
    """VRAM-resident (or `EmuBackend`-resident) `sscm` compressed count store."""

    def __init__(
        self,
        store: Store,
        *,
        backend: str | CupyBackend | EmuBackend = "cupy",
        device_id: int = 0,
    ) -> None:
        if not isinstance(store, Store):
            raise TypeError(f"DeviceStore expects an sscm.Store, got {type(store)!r}")
        if store.tile_height > 1:
            store = store.compact_subset(tile_height=1)
        self._cpu_store = store
        self.backend = get_backend(backend, device_id=device_id)
        self.n_rows = store.n_rows
        self.n_cols = store.n_cols
        self.nnz = store.nnz
        self.tile_height = store.tile_height
        self.tile_widths = store.tile_widths
        self.grid_rows = store.grid_rows
        self.grid_cols = store.grid_cols
        self.tile_grid_shape = store.tile_grid_shape
        self.max_value = store.max_value
        self.mean_nnz = self.nnz / max(self.n_rows, 1)

        self.col_cuts_h = np.ascontiguousarray(store.col_cuts, dtype=np.int32)
        self.src_of_stored_h = np.ascontiguousarray(store.src_of_stored, dtype=np.int32)
        self.stored_of_src_h = np.ascontiguousarray(store.stored_of_src, dtype=np.int32)
        self.is_monotone_cols = bool(
            self.n_cols <= 1 or np.all(self.src_of_stored_h[:-1] < self.src_of_stored_h[1:])
        )
        self.wm_h = np.ascontiguousarray(store.wm, dtype=np.uint8)
        self.wl_h = np.ascontiguousarray(store.wl, dtype=np.uint8)
        self.row_nnz_h = np.ascontiguousarray(store.row_nnz, dtype=np.uint32)
        self.max_row_nnz = int(self.row_nnz_h.max(initial=0))

        # Upload payload into 64-bit word array `W` with +32 zero `uint64` words (+256 zero bytes) at EOF
        # WITHOUT duplicating the payload buffer in host RAM!
        pay_mv = store.payload_view()
        pay_len = len(pay_mv)
        aligned_words = (pay_len + 7) // 8
        total_words = max(aligned_words + 32, 32)
        self.nwords = int(total_words)

        if self.backend.is_gpu:
            cp = self.backend.cp
            with cp.cuda.Device(self.backend.device_id):
                self.W = cp.zeros(total_words, dtype=cp.uint64)
                if pay_len > 0:
                    src_arr = np.frombuffer(pay_mv, dtype=np.uint8)
                    dst_base = int(self.W.data.ptr)
                    src_base = int(src_arr.ctypes.data)
                    chunk = 64 << 20
                    for off in range(0, pay_len, chunk):
                        nb = min(chunk, pay_len - off)
                        cp.cuda.runtime.memcpy(
                            dst_base + off,
                            src_base + off,
                            nb,
                            cp.cuda.runtime.memcpyHostToDevice,
                        )
        else:
            w_u8 = np.zeros(total_words * 8, dtype=np.uint8)
            if pay_len > 0:
                w_u8[:pay_len] = np.frombuffer(pay_mv, dtype=np.uint8)
            self.W = w_u8.view(np.uint64)

        # Row byte offsets: compact `rg_base + uint32 rec_rel` when every row group <= 4 GiB,
        # falling back automatically to `uint64 grid_row_byte_off` (`rg_base = None`) if any group > 4 GiB!
        rbo = store.grid_row_byte_off
        n_base = (self.n_rows >> SSCM_GPU_RG_SHIFT) + 1
        rg_base_h = np.array([int(rbo[g << SSCM_GPU_RG_SHIFT]) for g in range(n_base)], dtype=np.uint64)
        g_idx = np.arange(self.n_rows + 1, dtype=np.int64) >> SSCM_GPU_RG_SHIFT
        rel_u64 = rbo - rg_base_h[g_idx]
        if int(rel_u64.max(initial=0)) <= 0xFFFFFFFF:
            self.rg_base = self.backend.asarray(rg_base_h, dtype=np.uint64)
            self.rec_off = self.backend.asarray(rel_u64.astype(np.uint32), dtype=np.uint32)
        else:
            self.rg_base = None
            self.rec_off = self.backend.asarray(rbo, dtype=np.uint64)

        sor = store.stored_of_row
        self.stored_of_row = (
            self.backend.asarray(np.ascontiguousarray(sor, dtype=np.int32)) if sor is not None else None
        )
        self.wm_arr = self.backend.asarray(self.wm_h, dtype=np.uint8)
        self.wl_arr = self.backend.asarray(self.wl_h, dtype=np.uint8)
        self.col_cuts = self.backend.asarray(self.col_cuts_h, dtype=np.int32)
        self.d_col_cuts = self.col_cuts
        self.src_of_stored = self.backend.asarray(self.src_of_stored_h, dtype=np.int32)
        self.row_nnz = self.backend.asarray(self.row_nnz_h, dtype=np.uint32)

        self._full_col_map = _build_col_mapping(
            self.backend,
            self.stored_of_src_h,
            self.col_cuts_h,
            self.n_cols,
            self.grid_cols,
            None,
            src_of_stored_dev=self.src_of_stored,
        )

    @property
    def cpu_store(self) -> Store:
        return self._cpu_store

    @property
    def nbytes(self) -> int:
        total = int(self.W.nbytes + self.rec_off.nbytes + self.wm_arr.nbytes + self.wl_arr.nbytes)
        total += int(self.col_cuts.nbytes + self.src_of_stored.nbytes + self.row_nnz.nbytes)
        if self.rg_base is not None:
            total += int(self.rg_base.nbytes)
        if self.stored_of_row is not None:
            total += int(self.stored_of_row.nbytes)
        return total

    def col_mapping(self, col_idx: np.ndarray | Sequence[int] | None) -> _ColMapping:
        if col_idx is None:
            return self._full_col_map
        c_arr = np.ascontiguousarray(col_idx, dtype=np.int64)
        if c_arr.ndim != 1:
            raise ValueError(f"col_idx must be 1D, got {c_arr.shape}")
        if len(c_arr) > 0 and (int(c_arr.min()) < 0 or int(c_arr.max()) >= self.n_cols):
            raise IndexError(f"Column index out of bounds for {self.n_cols} columns")
        return _build_col_mapping(
            self.backend,
            self.stored_of_src_h,
            self.col_cuts_h,
            self.n_cols,
            self.grid_cols,
            c_arr,
            src_of_stored_dev=self.src_of_stored,
        )


class DeviceSSCMMatrix:
    """GPU-accelerated `SSCMMatrix` preserving lazy 2-layer count transforms, slicing, and offsets."""

    def __init__(
        self,
        matrix: SSCMMatrix | Store,
        *,
        backend: str | CupyBackend | EmuBackend = "cupy",
        device_id: int = 0,
        _dev_store: DeviceStore | None = None,
    ) -> None:
        if isinstance(matrix, Store):
            matrix = SSCMMatrix(matrix)
        elif not isinstance(matrix, SSCMMatrix):
            matrix = SSCMMatrix(matrix)

        self._cpu = matrix
        self._dev_store = (
            _dev_store
            if _dev_store is not None
            else DeviceStore(matrix.store, backend=backend, device_id=device_id)
        )
        self._backend = self._dev_store.backend
        self.backend = self._backend
        self._col_map_cache: _ColMapping | None = None
        self._cached_col_pipes: dict[tuple[bytes | None, bool], tuple[_ColMapping, Any, list[Any], bool]] = {}

    @property
    def device(self) -> str:
        if isinstance(self._backend, EmuBackend):
            return "emu64" if getattr(self._backend, "warp_size", 32) == 64 else "emu"
        return f"cuda:{self._backend.device_id}"

    @property
    def shape(self) -> tuple[int, int]:
        return self._cpu.shape

    @property
    def ndim(self) -> int:
        return 2

    @property
    def dtype(self) -> np.dtype:
        return self._cpu.dtype

    @property
    def nbytes(self) -> int:
        return self._dev_store.nbytes

    @property
    def has_offset(self) -> bool:
        return self._cpu.has_offset

    @property
    def store(self) -> DeviceStore:
        return self._dev_store

    @property
    def T(self) -> DeviceSSCMMatrix:
        return DeviceSSCMMatrix(self._cpu.T, _dev_store=self._dev_store)

    def to_cpu(self) -> SSCMMatrix:
        """Return the exact CPU `SSCMMatrix` (zero decode required!)."""
        return self._cpu

    def to_device(self, device: Any) -> SSCMMatrix | DeviceSSCMMatrix:
        """Transfer this matrix to `'cpu'`, `'cuda'`, `'cuda:<id>'`, `'hip[:<id>]'`, `'emu'`, or `'emu64'`."""
        if (
            isinstance(device, np.dtype | type)
            or type(device).__name__ == "dtype"
            or (isinstance(device, str) and device.strip().lower() in _DTYPE_NAMES)
        ):
            raise TypeError(
                "DeviceSSCMMatrix.to() expects a device ('cpu', 'cuda', 'cuda:0', 'emu'); use .astype(dtype) to cast dtype"
            )

        raw_device = device
        if isinstance(device, bool):
            raise ValueError(
                f"Unsupported SSCM device {raw_device!r}; expected 'cpu', 'cuda[:id]', 'hip[:id]', 'emu', or 'emu64'"
            )

        if not isinstance(device, str | bytes | int | np.integer) and hasattr(device, "type"):
            dev_type = getattr(device, "type")
            if isinstance(dev_type, str):
                dev_idx = getattr(device, "index", None)
                device = f"{dev_type}:{dev_idx}" if dev_idx is not None else dev_type

        if isinstance(device, int | np.integer) and not isinstance(device, bool):
            dev_id = int(device)
            if dev_id < 0:
                raise ValueError(
                    f"Unsupported SSCM device {raw_device!r}; expected 'cpu', 'cuda[:id]', 'hip[:id]', 'emu', or 'emu64'"
                )
            if isinstance(self._backend, CupyBackend) and self._backend.device_id == dev_id:
                return self
            return self.to_cpu().to_gpu(dev_id)

        if isinstance(device, str):
            s = device.strip().lower()
            if s == "cpu":
                return self.to_cpu()
            if s in ("emu", "emu32"):
                if isinstance(self._backend, EmuBackend) and getattr(self._backend, "warp_size", 32) == 32:
                    return self
                return DeviceSSCMMatrix(self.to_cpu(), backend="emu")
            if s == "emu64":
                if isinstance(self._backend, EmuBackend) and getattr(self._backend, "warp_size", 32) == 64:
                    return self
                return DeviceSSCMMatrix(self.to_cpu(), backend="emu64")
            if s in ("cuda", "gpu", "hip"):
                dev_id = self._backend.device_id if isinstance(self._backend, CupyBackend) else 0
                if isinstance(self._backend, CupyBackend) and self._backend.device_id == dev_id:
                    return self
                return self.to_cpu().to_gpu(dev_id)
            if ":" in s:
                prefix, idx_str = s.split(":", 1)
                if prefix in ("cuda", "gpu", "hip") and idx_str.isascii() and idx_str.isdigit():
                    dev_id = int(idx_str)
                    if isinstance(self._backend, CupyBackend) and self._backend.device_id == dev_id:
                        return self
                    return self.to_cpu().to_gpu(dev_id)

        raise ValueError(
            f"Unsupported SSCM device {raw_device!r}; expected 'cpu', 'cuda[:id]', 'hip[:id]', 'emu', or 'emu64'"
        )

    def to(self, device: Any = "cuda") -> SSCMMatrix | DeviceSSCMMatrix:
        """Transfer this matrix to `device` (`'cpu'`, `'cuda[:id]'`, `'hip[:id]'`, `'emu'`, or `'emu64'`)."""
        return self.to_device(device)

    def astype(self, dtype: Any) -> DeviceSSCMMatrix:
        return DeviceSSCMMatrix(self._cpu.astype(dtype), _dev_store=self._dev_store)

    def add_offset(self, offset: OffsetTerm, *, dtype: Any = None) -> DeviceSSCMMatrix:
        return DeviceSSCMMatrix(self._cpu.add_offset(offset, dtype=dtype), _dev_store=self._dev_store)

    def add_group_offset(
        self,
        group_id: np.ndarray | Sequence[int],
        table: np.ndarray,
        *,
        row_scale: np.ndarray | None = None,
        subtract: bool = False,
        dtype: Any = None,
    ) -> DeviceSSCMMatrix:
        res = self._cpu.add_group_offset(group_id, table, row_scale=row_scale, subtract=subtract)
        if dtype is not None:
            res = res.astype(dtype)
        return DeviceSSCMMatrix(res, _dev_store=self._dev_store)

    def __getitem__(self, key: Any) -> Any:
        sub = self._cpu[key]
        if isinstance(sub, SSCMMatrix):
            if sub.store is self._cpu.store:
                return DeviceSSCMMatrix(sub, _dev_store=self._dev_store)
            return DeviceSSCMMatrix(sub, backend=self.backend)
        return sub

    def __mul__(self, other: Any) -> Any:
        res = self._cpu * other
        if isinstance(res, SSCMMatrix) and res.store is self._cpu.store:
            return DeviceSSCMMatrix(res, _dev_store=self._dev_store)
        return res

    def __rmul__(self, other: Any) -> Any:
        res = other * self._cpu
        if isinstance(res, SSCMMatrix) and res.store is self._cpu.store:
            return DeviceSSCMMatrix(res, _dev_store=self._dev_store)
        return res

    def __truediv__(self, other: Any) -> Any:
        res = self._cpu / other
        if isinstance(res, SSCMMatrix) and res.store is self._cpu.store:
            return DeviceSSCMMatrix(res, _dev_store=self._dev_store)
        return res

    def __pow__(self, power: float | int) -> DeviceSSCMMatrix:
        res = self._cpu**power
        return DeviceSSCMMatrix(res, _dev_store=self._dev_store)

    def __array_ufunc__(self, ufunc: np.ufunc, method: str, *inputs: Any, **kwargs: Any) -> Any:
        if method != "__call__":
            return NotImplemented
        cpu_inputs = [x._cpu if isinstance(x, DeviceSSCMMatrix) else x for x in inputs]
        out_kw = kwargs.pop("out", None)
        res = self._cpu.__array_ufunc__(ufunc, method, *cpu_inputs, **kwargs)
        if res is NotImplemented:
            return NotImplemented
        if isinstance(res, SSCMMatrix):
            dev_res = (
                DeviceSSCMMatrix(res, _dev_store=self._dev_store)
                if res.store is self._cpu.store
                else DeviceSSCMMatrix(res, backend=self.backend)
            )
            if out_kw is not None:
                target = out_kw[0] if isinstance(out_kw, tuple) else out_kw
                if isinstance(target, DeviceSSCMMatrix):
                    target._cpu = res
                    target._dev_store = dev_res._dev_store
                    target._backend = dev_res._dev_store.backend
                    target.backend = target._backend
                    target._col_map_cache = None
                    target._cached_col_pipes.clear()
                    return target
            return dev_res
        return res

    def _normalize_row_sel(self, rows: Any) -> np.ndarray | None:
        R = self.shape[0]
        if rows is None:
            return None
        if isinstance(rows, slice):
            start, stop, step = rows.indices(R)
            if start == 0 and stop == R and step == 1:
                return None
            return np.arange(start, stop, step, dtype=np.int64)
        arr = np.asarray(rows)
        if arr.dtype == np.bool_:
            if arr.ndim != 1 or len(arr) != R:
                raise IndexError(f"Boolean row mask shape {arr.shape} does not match {R} rows")
            return np.flatnonzero(arr).astype(np.int64)
        r = np.ascontiguousarray(arr, dtype=np.int64)
        if r.ndim != 1:
            raise ValueError(f"rows must be 1D, got {r.shape}")
        r = np.where(r < 0, r + R, r)
        if len(r) > 0 and (int(r.min()) < 0 or int(r.max()) >= R):
            raise IndexError(f"Row index out of bounds for {R} rows")
        return r

    def _normalize_col_sel(self, cols: Any) -> np.ndarray | None:
        C = self.shape[1]
        if cols is None:
            return None
        if isinstance(cols, slice):
            start, stop, step = cols.indices(C)
            if start == 0 and stop == C and step == 1:
                return None
            return np.arange(start, stop, step, dtype=np.int64)
        arr = np.asarray(cols)
        if arr.dtype == np.bool_:
            if arr.ndim != 1 or len(arr) != C:
                raise IndexError(f"Boolean col mask shape {arr.shape} does not match {C} cols")
            return np.flatnonzero(arr).astype(np.int64)
        c = np.ascontiguousarray(arr, dtype=np.int64)
        if c.ndim != 1:
            raise ValueError(f"cols must be 1D, got {c.shape}")
        c = np.where(c < 0, c + C, c)
        if len(c) > 0 and (int(c.min()) < 0 or int(c.max()) >= C):
            raise IndexError(f"Column index out of bounds for {C} columns")
        return c

    def _base_col_map(self, base: SSCMMatrix, extra_cols: np.ndarray | None) -> _ColMapping:
        if extra_cols is None and base is self._cpu and not self._cpu._T:
            if self._col_map_cache is None:
                self._col_map_cache = self._dev_store.col_mapping(base._col_idx)
            return self._col_map_cache
        if base._col_idx is None:
            eff_cols = extra_cols
        elif extra_cols is None:
            eff_cols = base._col_idx
        else:
            eff_cols = base._col_idx[extra_cols]
        return self._dev_store.col_mapping(eff_cols)

    def _get_or_build_col_pipe(
        self,
        base: SSCMMatrix,
        col_sel: np.ndarray | None,
        pipe_row_sel: np.ndarray | None,
        *,
        force_f64_vt: bool,
    ) -> tuple[_ColMapping, Any, list[Any], bool]:
        ds = self._dev_store
        if pipe_row_sel is None and base is self._cpu and not self._cpu._T:
            col_key = None if col_sel is None else hashlib.blake2b(col_sel.tobytes(), digest_size=16).digest()
            cache_key = (col_key, bool(force_f64_vt))
            hit = self._cached_col_pipes.get(cache_key)
            if hit is not None:
                return hit
            # Upload on default stream and synchronize once so cached device pointers are visible to all CUDA streams
            with self.backend.stream_context(None):
                cmap = self._base_col_map(base, col_sel)
                pipe_for_cols = base._pipe if col_sel is None else base._pipe.slice_pipeline(None, col_sel)
                pipe_d, keepalive, nz_only = _prepare_pipe_struct(
                    self.backend,
                    pipe_for_cols,
                    ds.stored_of_src_h,
                    cmap,
                    None,
                    force_f64_vt=force_f64_vt,
                )
                self.backend.sync()
            entry = (cmap, pipe_d, keepalive, nz_only)
            if len(self._cached_col_pipes) >= 4:
                self._cached_col_pipes.pop(next(iter(self._cached_col_pipes)))
            self._cached_col_pipes[cache_key] = entry
            return entry

        cmap = self._base_col_map(base, col_sel)
        pipe_for_cols = base._pipe if col_sel is None else base._pipe.slice_pipeline(None, col_sel)
        pipe_d, keepalive, nz_only = _prepare_pipe_struct(
            self.backend,
            pipe_for_cols,
            ds.stored_of_src_h,
            cmap,
            pipe_row_sel,
            force_f64_vt=force_f64_vt,
        )
        return cmap, pipe_d, keepalive, nz_only

    def _resolve_device_rows(
        self, base: SSCMMatrix, row_sel: np.ndarray | None, nslot: int
    ) -> tuple[Any | None, np.ndarray | None]:
        if base._row_idx is None and row_sel is None:
            return None, None
        if base._row_idx is None:
            assert row_sel is not None
            # Keep full-matrix row vectors on GPU without per-batch gather (`per_slot_row = False`)!
            return self.backend.asarray(row_sel, dtype=np.int32), None
        eff_store_rows = base._row_idx if row_sel is None else base._row_idx[row_sel]
        pipe_row_sel = np.arange(nslot, dtype=np.int64) if row_sel is None else row_sel
        return self.backend.asarray(eff_store_rows, dtype=np.int32), pipe_row_sel

    # ------------------------------------------------------------------
    # Minibatch & Full Decoders (`T1`/`T2` Dense, `T4_csr` Sparse, `T4_tok` Tokens)
    # ------------------------------------------------------------------

    def read_dense(
        self,
        rows: Any = None,
        cols: Any = None,
        *,
        dtype: Any = None,
        stream: Any = None,
        check_errors: bool = True,
    ) -> Any:
        """Decode `(rows, cols)` directly into a device dense array (`T1` / `T2` / `T3`)."""
        if self._cpu._T:
            # Decode un-transposed `(cols, rows)` and transpose on device
            sub_t = self._cpu.T
            dev_t = DeviceSSCMMatrix(sub_t, _dev_store=self._dev_store)
            res_t = dev_t.read_dense(rows=cols, cols=rows, dtype=dtype, stream=stream, check_errors=check_errors)
            return self.backend.xp.ascontiguousarray(res_t.T)

        row_sel = self._normalize_row_sel(rows)
        col_sel = self._normalize_col_sel(cols)
        R_full, C_full = self.shape
        nslot = R_full if row_sel is None else len(row_sel)
        ncol = C_full if col_sel is None else len(col_sel)

        tgt_dt = np.dtype(self.dtype if dtype is None else dtype)
        _, kern_dt = _resolve_kernel_dtype(tgt_dt)

        with self.backend.stream_context(stream):
            if nslot == 0 or ncol == 0:
                return self.backend.zeros((nslot, ncol), dtype=tgt_dt)

            ds = self._dev_store
            # Multi-formula `vstack` matrix: bucket `row_sel` by formula in O(B) via C `bucket_rows_by_pipe`!
            if self._cpu._multi is not None:
                out = self.backend.zeros((nslot, ncol), dtype=kern_dt)
                sub_mat = self._cpu if row_sel is None else self._cpu[row_sel]
                for part, out_pos in sub_mat._iter_partitions():
                    part_dev = DeviceSSCMMatrix(part, _dev_store=ds)
                    part_dense = part_dev.read_dense(
                        rows=None, cols=col_sel, dtype=kern_dt, stream=stream, check_errors=check_errors
                    )
                    pos_d = self.backend.asarray(out_pos, dtype=np.int64)
                    out[pos_d] = part_dense
                return _cast_dev_array(self.backend, out, kern_dt, tgt_dt)

            base = self._cpu
            rows_d, pipe_row_sel = self._resolve_device_rows(base, row_sel, nslot)
            cmap, pipe_d, keepalive, _ = self._get_or_build_col_pipe(
                base,
                col_sel,
                pipe_row_sel,
                force_f64_vt=tgt_dt == np.dtype("float64") and base.dtype == np.dtype("float64"),
            )
            est_nnz = ds.mean_nnz * (ncol / max(ds.n_cols, 1))
            nw, split = _choose_warps_and_split(nslot, est_nnz)
            err_d = self.backend.zeros(1, dtype=np.int32) if check_errors else None
            res = _launch_dense(
                self.backend,
                W=ds.W,
                nwords=ds.nwords,
                rg_base=ds.rg_base,
                rec_off=ds.rec_off,
                stored_of_row=ds.stored_of_row,
                wm_arr=ds.wm_arr,
                wl_arr=ds.wl_arr,
                col_cuts=ds.col_cuts,
                n_store_rows=ds.n_rows,
                grid_cols=ds.grid_cols,
                rows_d=rows_d,
                nslot=nslot,
                cmap=cmap,
                pipe_d=pipe_d,
                tgt_dt=tgt_dt,
                nw=nw,
                split=split,
                offset=base._pipe.offset,
                offset_row_sel_h=row_sel,
                offset_col_sel_h=col_sel,
                err_d=err_d,
                stream=stream,
            )
            _ = keepalive
            return res

    def read_csr(
        self,
        rows: Any = None,
        *,
        cols: Any = None,
        dtype: Any = None,
        sort_indices: bool = False,
        stream: Any = None,
        check_errors: bool = True,
    ) -> tuple[Any, Any, Any]:
        """Decode `rows` into `(indptr, indices, data)` device CSR buffers (`T4_csr`)."""
        if self.has_offset:
            raise ValueError(
                "read_csr cannot be called on an SSCMMatrix with a dense additive Offset; use read_dense() instead."
            )
        if self._cpu._T:
            raise ValueError("read_csr requires an un-transposed row-major matrix")

        row_sel = self._normalize_row_sel(rows)
        col_sel = self._normalize_col_sel(cols)
        R_full, C_full = self.shape
        nslot = R_full if row_sel is None else len(row_sel)
        ncol = C_full if col_sel is None else len(col_sel)
        tgt_dt = np.dtype(self.dtype if dtype is None else dtype)

        with self.backend.stream_context(stream):
            if nslot == 0 or ncol == 0:
                return (
                    self.backend.zeros(nslot + 1, dtype=np.int64),
                    self.backend.empty(0, dtype=np.int32),
                    self.backend.empty(0, dtype=tgt_dt),
                )

            if self._cpu._multi is not None:
                sub_cpu = self._cpu if row_sel is None else self._cpu[row_sel]
                if col_sel is not None:
                    sub_cpu = sub_cpu[:, col_sel]
                csr_h = sub_cpu.tocsr()
                return (
                    self.backend.asarray(csr_h.indptr, dtype=np.int64),
                    self.backend.asarray(csr_h.indices, dtype=np.int32),
                    self.backend.asarray(csr_h.data, dtype=tgt_dt),
                )

            ds = self._dev_store
            base = self._cpu
            rows_d, pipe_row_sel = self._resolve_device_rows(base, row_sel, nslot)
            cmap, pipe_d, keepalive, nz_only = self._get_or_build_col_pipe(
                base,
                col_sel,
                pipe_row_sel,
                force_f64_vt=tgt_dt == np.dtype("float64") and base.dtype == np.dtype("float64"),
            )
            full_unfiltered = base._col_idx is None and col_sel is None and not nz_only
            nw, split = _choose_warps_and_split(nslot, ds.mean_nnz)
            err_d = self.backend.zeros(1, dtype=np.int32) if check_errors else None
            res = _launch_csr(
                self.backend,
                W=ds.W,
                nwords=ds.nwords,
                rg_base=ds.rg_base,
                rec_off=ds.rec_off,
                stored_of_row=ds.stored_of_row,
                wm_arr=ds.wm_arr,
                wl_arr=ds.wl_arr,
                col_cuts=ds.col_cuts,
                n_store_rows=ds.n_rows,
                grid_cols=ds.grid_cols,
                rows_d=rows_d,
                nslot=nslot,
                src_of_stored=ds.src_of_stored,
                row_nnz_d=ds.row_nnz,
                cmap=cmap,
                pipe_d=pipe_d,
                nz_only=nz_only,
                full_unfiltered=full_unfiltered,
                tgt_dt=tgt_dt,
                nw=nw,
                split=split,
                sort_indices=sort_indices,
                err_d=err_d,
                stream=stream,
            )
            _ = keepalive
            return res

    def read_tokens(
        self,
        rows: Any = None,
        *,
        max_tokens: int | None = None,
        truncate_policy: Literal["first", "top_values"] = "first",
        stream: Any = None,
        check_errors: bool = True,
    ) -> TokenBatch:
        """Decode `rows` into a jagged padded `TokenBatch(col_ids, values, lengths)` (`T4_tok`).

        Padding entries have `col_ids == -1` and `values == 0.0f`.
        """
        if truncate_policy not in ("first", "top_values"):
            raise ValueError(f"truncate_policy must be 'first' or 'top_values', got {truncate_policy!r}")
        if self.has_offset:
            raise ValueError("read_tokens requires a sparse matrix without dense Offset.")
        if self._cpu._T or self._cpu._col_idx is not None or self._cpu._multi is not None:
            if self._cpu._T:
                raise ValueError("read_tokens requires an un-transposed row-major matrix")
            comp = self._cpu.copy()
            return DeviceSSCMMatrix(comp, backend=self.backend).read_tokens(
                rows=rows,
                max_tokens=max_tokens,
                truncate_policy=truncate_policy,
                stream=stream,
                check_errors=check_errors,
            )

        row_sel = self._normalize_row_sel(rows)
        nslot = self.shape[0] if row_sel is None else len(row_sel)
        ds = self._dev_store
        cap = max(1, int(ds.max_row_nnz if max_tokens is None else max(1, int(max_tokens))))

        with self.backend.stream_context(stream):
            if nslot == 0:
                w0 = 0 if max_tokens is None else max(int(max_tokens), 0)
                return TokenBatch(
                    self.backend.empty((0, w0), dtype=np.int32),
                    self.backend.empty((0, w0), dtype=np.float32),
                    self.backend.empty(0, dtype=np.int32),
                )

            base = self._cpu
            rows_d, pipe_row_sel = self._resolve_device_rows(base, row_sel, nslot)
            cmap, pipe_d, keepalive, nz_only_tok = self._get_or_build_col_pipe(
                base,
                None,
                pipe_row_sel,
                force_f64_vt=False,
            )
            nw, split = _choose_warps_and_split(nslot, ds.mean_nnz)
            err_d = self.backend.zeros(1, dtype=np.int32) if check_errors else None
            res = _launch_tokens(
                self.backend,
                W=ds.W,
                nwords=ds.nwords,
                rg_base=ds.rg_base,
                rec_off=ds.rec_off,
                stored_of_row=ds.stored_of_row,
                wm_arr=ds.wm_arr,
                wl_arr=ds.wl_arr,
                col_cuts=ds.col_cuts,
                n_store_rows=ds.n_rows,
                grid_cols=ds.grid_cols,
                rows_d=rows_d,
                nslot=nslot,
                src_of_stored=ds.src_of_stored,
                row_nnz_d=ds.row_nnz,
                cap_tok=cap,
                cmap=cmap,
                pipe_d=pipe_d,
                nz_only=nz_only_tok,
                unfiltered_cols=True,
                max_tokens=max_tokens,
                truncate_policy=truncate_policy,
                nw=nw,
                split=split,
                is_monotone_cols=ds.is_monotone_cols,
                err_d=err_d,
                stream=stream,
            )
            _ = keepalive
            return res

    def toarray(self) -> Any:
        return self.read_dense()

    def tocsr(self) -> Any:
        if self._cpu._T:
            return DeviceSSCMMatrix(self._cpu.copy(), backend=self.backend).tocsr()
        ip, ix, iv = self.read_csr(sort_indices=True)
        if self.backend.is_gpu:
            import cupyx.scipy.sparse as cpx_sp

            return cpx_sp.csr_matrix((iv, ix, ip), shape=self.shape)
        return sp.csr_matrix((iv, ix, ip), shape=self.shape)

    def to_dlpack(self) -> Any:
        """Materialize dense device tensor and export a zero-copy DLPack capsule."""
        arr = self.toarray()
        if hasattr(arr, "toDlpack"):
            return arr.toDlpack()
        return arr.__dlpack__()

    # ------------------------------------------------------------------
    # Direct Compressed Reductions (`sum`, `mean`, `mean_var`, `var`, `std`) & `@` (`SpMM`/`rSpMM`)
    # ------------------------------------------------------------------

    def _layer1_reduce_single(
        self,
        sub: SSCMMatrix,
        *,
        want_row: bool,
        want_col: bool,
    ) -> tuple[Any, Any, Any, Any, Any, Any]:
        """Run `sscm_reduce_4w` on single-pipeline un-transposed `sub` (`float64` accumulators)."""
        ds = self._dev_store
        nr, nc = sub.shape
        rs = self.backend.zeros(nr, dtype=np.float64) if want_row else None
        rss = self.backend.zeros(nr, dtype=np.float64) if want_row else None
        rn = self.backend.zeros(nr, dtype=np.int64) if want_row else None
        cs = self.backend.zeros(nc, dtype=np.float64) if want_col else None
        css = self.backend.zeros(nc, dtype=np.float64) if want_col else None
        cn = self.backend.zeros(nc, dtype=np.int64) if want_col else None
        if nr == 0 or nc == 0:
            return rs, rss, rn, cs, css, cn

        rows_d = None if sub._row_idx is None else self.backend.asarray(sub._row_idx, dtype=np.int32)
        pipe_row_sel = None if sub._row_idx is None else np.arange(nr, dtype=np.int64)
        cmap = ds.col_mapping(sub._col_idx)
        z_pipe = sub._pipe.layer1_f64_pipeline(max_value=int(sub._store.max_value))
        pipe_d, keepalive, nz_only = _prepare_pipe_struct(
            self.backend, z_pipe, ds.stored_of_src_h, cmap, pipe_row_sel, force_f64_vt=True
        )
        err_d = self.backend.zeros(1, dtype=np.int32)
        self.backend.launch(
            "sscm_reduce_4w",
            (nr,),
            4 * self.backend.warp_size,
            (
                ds.W,
                ds.nwords,
                ds.rg_base,
                ds.rec_off,
                ds.stored_of_row,
                ds.wm_arr,
                ds.wl_arr,
                ds.col_cuts,
                ds.n_rows,
                ds.grid_cols,
                rows_d,
                nr,
                cmap.colmap,
                cmap.tile_keep,
                cmap.dup_ptr,
                cmap.dup_cols,
                pipe_d,
                int(nz_only),
                rs,
                rss,
                rn,
                cs,
                css,
                cn,
                err_d,
            ),
        )
        _ = keepalive
        raise_if_kernel_error(int(self.backend.to_numpy(err_d)[0]))
        return rs, rss, rn, cs, css, cn

    def _spmm_layer1_single(self, sub: SSCMMatrix, rhs: Any, *, force_f64: bool = False) -> Any:
        ds = self._dev_store
        nr, nc = sub.shape
        rhs_d = self.backend.asarray(rhs)
        is_1d = rhs_d.ndim == 1
        rhs_2d = rhs_d.reshape(nc, 1) if is_1d else self.backend.xp.ascontiguousarray(rhs_d)
        K = int(rhs_2d.shape[1])
        use_f64 = force_f64 or np.dtype(rhs_2d.dtype) == np.dtype("float64") or sub.dtype == np.dtype("float64")
        dt = np.float64 if use_f64 else np.float32
        rhs_c = self.backend.asarray(rhs_2d, dtype=dt)
        out_y = self.backend.zeros((nr, K), dtype=dt)
        if nr == 0 or nc == 0 or K == 0:
            return out_y[:, 0] if is_1d else out_y

        rows_d = None if sub._row_idx is None else self.backend.asarray(sub._row_idx, dtype=np.int32)
        pipe_row_sel = None if sub._row_idx is None else np.arange(nr, dtype=np.int64)
        cmap = ds.col_mapping(sub._col_idx)
        if use_f64:
            z_pipe = sub._pipe.layer1_f64_pipeline(max_value=int(sub._store.max_value))
        else:
            z_pipe = TransformPipeline(sub._pipe.ops, sub._pipe.r_post, sub._pipe.c_post, None, np.dtype("float32"))
        pipe_d, keepalive, _ = _prepare_pipe_struct(
            self.backend, z_pipe, ds.stored_of_src_h, cmap, pipe_row_sel, force_f64_vt=use_f64
        )
        err_d = self.backend.zeros(1, dtype=np.int32)
        sfx = "f64" if use_f64 else "f32"
        self.backend.launch(
            f"sscm_spmm_4w_{sfx}",
            (nr,),
            4 * self.backend.warp_size,
            (
                ds.W,
                ds.nwords,
                ds.rg_base,
                ds.rec_off,
                ds.stored_of_row,
                ds.wm_arr,
                ds.wl_arr,
                ds.col_cuts,
                ds.n_rows,
                ds.grid_cols,
                rows_d,
                nr,
                cmap.colmap,
                cmap.tile_keep,
                cmap.dup_ptr,
                cmap.dup_cols,
                pipe_d,
                rhs_c,
                K,
                out_y,
                err_d,
            ),
        )
        _ = keepalive
        raise_if_kernel_error(int(self.backend.to_numpy(err_d)[0]))
        return out_y[:, 0] if is_1d else out_y

    def _rspmm_layer1_single(self, sub: SSCMMatrix, lhs_u: Any) -> Any:
        ds = self._dev_store
        nr, nc = sub.shape
        u_d = self.backend.asarray(lhs_u, dtype=np.float64)
        is_1d = u_d.ndim == 1
        u_2d = u_d.reshape(nr, 1) if is_1d else self.backend.xp.ascontiguousarray(u_d)
        K = int(u_2d.shape[1])
        out_z = self.backend.zeros((nc, K), dtype=np.float64)
        if nr == 0 or nc == 0 or K == 0:
            return out_z[:, 0] if is_1d else out_z

        rows_d = None if sub._row_idx is None else self.backend.asarray(sub._row_idx, dtype=np.int32)
        pipe_row_sel = None if sub._row_idx is None else np.arange(nr, dtype=np.int64)
        cmap = ds.col_mapping(sub._col_idx)
        z_pipe = sub._pipe.layer1_f64_pipeline(max_value=int(sub._store.max_value))
        pipe_d, keepalive, _ = _prepare_pipe_struct(
            self.backend, z_pipe, ds.stored_of_src_h, cmap, pipe_row_sel, force_f64_vt=True
        )
        err_d = self.backend.zeros(1, dtype=np.int32)
        self.backend.launch(
            "sscm_rspmm_4w_f64",
            (nr,),
            4 * self.backend.warp_size,
            (
                ds.W,
                ds.nwords,
                ds.rg_base,
                ds.rec_off,
                ds.stored_of_row,
                ds.wm_arr,
                ds.wl_arr,
                ds.col_cuts,
                ds.n_rows,
                ds.grid_cols,
                rows_d,
                nr,
                cmap.colmap,
                cmap.tile_keep,
                cmap.dup_ptr,
                cmap.dup_cols,
                pipe_d,
                u_2d,
                K,
                out_z,
                err_d,
            ),
        )
        _ = keepalive
        raise_if_kernel_error(int(self.backend.to_numpy(err_d)[0]))
        return out_z[:, 0] if is_1d else out_z

    def _dev_two_sum_add(self, s: Any, err: Any, x: Any) -> tuple[Any, Any]:
        xp = self.backend.xp
        t = s + x
        v = t - s
        e = (s - (t - v)) + (x - v)
        err = err + xp.where(xp.isfinite(t), e, 0.0)
        return t, err

    def _dev_eval_block_106(
        self,
        dev_z: DeviceSSCMMatrix,
        off: OffsetTerm | None,
        rows_sel: slice | np.ndarray,
        r0_off: int,
        r1_off: int,
        col_sel: np.ndarray | None = None,
        *,
        shifts: Sequence[Any] = (),
    ) -> tuple[Any, Any]:
        s = dev_z.read_dense(rows=rows_sel, cols=col_sel, dtype=np.float64)
        err = self.backend.zeros(s.shape, dtype=np.float64)
        if off is not None:
            for term in off.iter_terms():
                if isinstance(term, LowRankOffset) and term.rank <= 32:
                    u_blk = term.u[r0_off:r1_off]
                    v_blk = term.v if col_sel is None else term.v[col_sel]
                    for k_r in range(term.rank):
                        rk_d = self.backend.asarray(u_blk[:, k_r : k_r + 1] * v_blk[None, :, k_r], dtype=np.float64)
                        s, err = self._dev_two_sum_add(s, err, rk_d)
                else:
                    t_sub = term if col_sel is None else term.slice(None, col_sel)
                    o_blk = self.backend.asarray(t_sub.dense_block(r0_off, r1_off), dtype=np.float64)
                    s, err = self._dev_two_sum_add(s, err, o_blk)
        for sh in shifts:
            s, err = self._dev_two_sum_add(s, err, sh)
        return s, err

    def sum(self, axis: int | None = None, dtype: Any = None, keepdims: bool = False) -> Any:
        R, C = self.shape
        base = self._cpu._base_matrix()
        tgt_dt = np.dtype(dtype) if dtype is not None else self._cpu._default_sum_dtype()

        ax = axis + 2 if axis is not None and axis < 0 else axis
        if ax not in (None, 0, 1):
            raise ValueError(f"axis must be 0, 1, or None, got {axis}")
        # Device reductions use binary64. For any requested integer dtype that
        # could wrap or lose precision, run the checked host reduction and upload its result.
        if tgt_dt.kind in ("i", "u") and (
            not base.is_raw
            or self._cpu._raw_sum_bound(ax) > min(2**53, int(np.iinfo(tgt_dt).max))
            or int(np.iinfo(tgt_dt).min) > 0
        ):
            return self.backend.asarray(self._cpu.sum(axis=ax, dtype=tgt_dt, keepdims=keepdims))
        if ax is None:
            if R == 0 or C == 0:
                tot0 = self.backend.asarray(tgt_dt.type(0))
                return tot0.reshape((1, 1)) if keepdims else tot0
            if base.has_offset or not base._guarantees_nonnegative():
                from .._matrix_stats import _ExactFsumAcc

                bC_g = base._base_cols
                parts_g = [(sub, out_r) for sub, out_r in base._iter_partitions() if len(out_r) > 0]
                rs_parts: list[np.ndarray] = []
                tot_l1_g = 0.0
                for sub, _ in parts_g:
                    rs_d, rss_d, _, _, _, _ = self._layer1_reduce_single(sub, want_row=True, want_col=False)
                    rs_h = self.backend.to_numpy(rs_d)
                    rss_h = self.backend.to_numpy(rss_d)
                    off = sub._pipe.offset
                    if off is not None:
                        rs_h = rs_h + off.row_sums()
                    rs_parts.append(rs_h)
                    l1_p = np.sqrt(float(bC_g) * np.maximum(rss_h, 0.0))
                    if off is not None:
                        l1_p = l1_p + off.row_l1_bounds()
                    tot_l1_g += float(l1_p.sum(dtype=np.float64))
                rs_all_h = np.concatenate(rs_parts) if rs_parts else np.empty(0, dtype=np.float64)
                s_tot_h = (
                    float(math.fsum(rs_all_h))
                    if bool(np.all(np.isfinite(rs_all_h)))
                    else float(rs_all_h.sum(dtype=np.float64))
                )
                if math.isfinite(tot_l1_g) and tot_l1_g > 0.0 and abs(s_tot_h) <= 1e-3 * tot_l1_g:
                    g_acc = _ExactFsumAcc()
                    for sub, out_r in parts_g:
                        nr = len(out_r)
                        p_z = sub._pipe.layer1_f64_pipeline(max_value=int(sub._store.max_value))
                        s64 = SSCMMatrix._from_parts(sub._store, p_z, row_idx=sub._row_idx, col_idx=sub._col_idx)
                        dev_z = (
                            DeviceSSCMMatrix(s64, _dev_store=self._dev_store)
                            if s64._store is self._cpu._store
                            else DeviceSSCMMatrix(s64, backend=self.backend)
                        )
                        off_p = sub._pipe.offset
                        step_g = max(1, min(nr, (8 << 20) // max(bC_g * 8, 1)))
                        for r0 in range(0, nr, step_g):
                            r1 = min(r0 + step_g, nr)
                            hi_d, lo_d = self._dev_eval_block_106(dev_z, off_p, slice(r0, r1), r0, r1)
                            g_acc.add_pair(self.backend.to_numpy(hi_d), self.backend.to_numpy(lo_d))
                    s_tot_h = g_acc.value()
                tot = self.backend.asarray(tgt_dt.type(s_tot_h))
                return tot.reshape((1, 1)) if keepdims else tot
            r_s = self.sum(axis=1, dtype=np.float64)
            r_h = self.backend.to_numpy(r_s)
            if bool(np.all(np.isfinite(r_h))):
                tot = self.backend.asarray(tgt_dt.type(float(math.fsum(r_h))))
            else:
                tot = r_s.sum().astype(tgt_dt)
            return tot.reshape((1, 1)) if keepdims else tot

        base_ax = (1 - ax) if self._cpu._T else ax
        bC = base._base_cols

        if base_ax == 1:
            from .._matrix_stats import _ExactFsumAcc

            acc = self.backend.zeros(base._base_rows, dtype=np.float64)
            for sub, out_r in base._iter_partitions():
                nr = len(out_r)
                if nr == 0:
                    continue
                rs, rss, _, _, _, _ = self._layer1_reduce_single(sub, want_row=True, want_col=False)
                can_cancel_r = sub._pipe.offset is not None or not sub._pipe.guarantees_nonnegative()
                if can_cancel_r:
                    off = sub._pipe.offset
                    rs_cand = rs + self.backend.asarray(off.row_sums(), dtype=np.float64) if off is not None else rs
                    if bC > 0:
                        rss_h = self.backend.to_numpy(rss)
                        rs_h = self.backend.to_numpy(rs_cand)
                        l1_r = np.sqrt(float(bC) * np.maximum(rss_h, 0.0))
                        if off is not None:
                            l1_r = l1_r + off.row_l1_bounds()
                        bad_r = np.isfinite(l1_r) & (l1_r > 0.0) & (np.abs(rs_h) <= 1e-3 * l1_r)
                        if bool(np.any(bad_r)):
                            bad_rows = np.flatnonzero(bad_r)
                            nbr = len(bad_rows)
                            p_z = sub._pipe.layer1_f64_pipeline(max_value=int(sub._store.max_value))
                            s64 = SSCMMatrix._from_parts(sub._store, p_z, row_idx=sub._row_idx, col_idx=sub._col_idx)
                            dev_z = (
                                DeviceSSCMMatrix(s64, _dev_store=self._dev_store)
                                if s64._store is self._cpu._store
                                else DeviceSSCMMatrix(s64, backend=self.backend)
                            )
                            off_sub = None if off is None else off.slice(bad_rows, None)
                            step_br = max(1, min(nbr, (8 << 20) // max(bC * 8, 1)))
                            for i0 in range(0, nbr, step_br):
                                i1 = min(i0 + step_br, nbr)
                                hi_d, lo_d = self._dev_eval_block_106(
                                    dev_z, off_sub, bad_rows[i0:i1], i0, i1
                                )
                                hi_h = self.backend.to_numpy(hi_d)
                                lo_h = self.backend.to_numpy(lo_d)
                                for k_loc in range(i1 - i0):
                                    r_acc = _ExactFsumAcc()
                                    r_acc.add_pair(hi_h[k_loc], lo_h[k_loc])
                                    rs_h[bad_rows[i0 + k_loc]] = r_acc.value()
                            rs_cand = self.backend.asarray(rs_h, dtype=np.float64)
                    rs = rs_cand
                acc[self.backend.asarray(out_r, dtype=np.int64)] = rs
        else:
            from .._matrix_stats import _ExactFsumAcc

            parts_cs = [(sub, out_r) for sub, out_r in base._iter_partitions() if len(out_r) > 0]
            multi_cs = len(parts_cs) > 1
            any_signed_cs = any(
                sub._pipe.offset is not None or not sub._pipe.guarantees_nonnegative() for sub, _ in parts_cs
            )
            acc = self.backend.zeros(base._base_cols, dtype=np.float64)
            acc_err = self.backend.zeros(base._base_cols, dtype=np.float64)
            tot_l1_cs = np.zeros(base._base_cols, dtype=np.float64)
            for sub, out_r in parts_cs:
                nr = len(out_r)
                _, _, _, cs, css, _ = self._layer1_reduce_single(sub, want_row=False, want_col=True)
                sub_can_cancel = sub._pipe.offset is not None or not sub._pipe.guarantees_nonnegative()
                if sub_can_cancel:
                    off = sub._pipe.offset
                    cs_cand = cs + self.backend.asarray(off.col_sums(), dtype=np.float64) if off is not None else cs
                    if bC > 0:
                        css_h = self.backend.to_numpy(css)
                        cs_h = self.backend.to_numpy(cs_cand)
                        l1_c = np.sqrt(float(nr) * np.maximum(css_h, 0.0))
                        if off is not None:
                            l1_c = l1_c + off.col_l1_bounds()
                        tot_l1_cs = tot_l1_cs + l1_c
                        bad_c = np.isfinite(l1_c) & (l1_c > 0.0) & (np.abs(cs_h) <= 1e-3 * l1_c)
                        if bool(np.any(bad_c)):
                            bad_cols = np.flatnonzero(bad_c)
                            nb = len(bad_cols)
                            p_z = sub._pipe.layer1_f64_pipeline(max_value=int(sub._store.max_value))
                            s64 = SSCMMatrix._from_parts(sub._store, p_z, row_idx=sub._row_idx, col_idx=sub._col_idx)
                            dev_z = (
                                DeviceSSCMMatrix(s64, _dev_store=self._dev_store)
                                if s64._store is self._cpu._store
                                else DeviceSSCMMatrix(s64, backend=self.backend)
                            )
                            step_r = max(1, min(nr, (8 << 20) // max(nb * 8, 1)))
                            accs_c = [_ExactFsumAcc() for _ in range(nb)]
                            for r0 in range(0, nr, step_r):
                                r1 = min(r0 + step_r, nr)
                                hi_d, lo_d = self._dev_eval_block_106(
                                    dev_z, off, slice(r0, r1), r0, r1, bad_cols
                                )
                                hi_h = self.backend.to_numpy(hi_d)
                                lo_h = self.backend.to_numpy(lo_d)
                                for j_loc in range(nb):
                                    accs_c[j_loc].add_pair(hi_h[:, j_loc], lo_h[:, j_loc])
                            for j_loc in range(nb):
                                cs_h[bad_cols[j_loc]] = accs_c[j_loc].value()
                            cs_cand = self.backend.asarray(cs_h, dtype=np.float64)
                    cs = cs_cand
                elif multi_cs and any_signed_cs and bC > 0:
                    css_h = self.backend.to_numpy(css)
                    tot_l1_cs = tot_l1_cs + np.sqrt(float(nr) * np.maximum(css_h, 0.0))
                acc, acc_err = self._dev_two_sum_add(acc, acc_err, cs)
            acc = acc + acc_err
            if multi_cs and any_signed_cs and bC > 0:
                acc_h = self.backend.to_numpy(acc)
                x_bad_cs = np.isfinite(tot_l1_cs) & (tot_l1_cs > 0.0) & (np.abs(acc_h) <= 1e-3 * tot_l1_cs)
                if bool(np.any(x_bad_cs)):
                    bad_cols = np.flatnonzero(x_bad_cs)
                    nb = len(bad_cols)
                    accs_x = [_ExactFsumAcc() for _ in range(nb)]
                    for sub_p, out_rp in parts_cs:
                        nr_p = len(out_rp)
                        p_z = sub_p._pipe.layer1_f64_pipeline(max_value=int(sub_p._store.max_value))
                        s64 = SSCMMatrix._from_parts(sub_p._store, p_z, row_idx=sub_p._row_idx, col_idx=sub_p._col_idx)
                        dev_z = (
                            DeviceSSCMMatrix(s64, _dev_store=self._dev_store)
                            if s64._store is self._cpu._store
                            else DeviceSSCMMatrix(s64, backend=self.backend)
                        )
                        off_p = sub_p._pipe.offset
                        step_r = max(1, min(nr_p, (8 << 20) // max(nb * 8, 1)))
                        for r0 in range(0, nr_p, step_r):
                            r1 = min(r0 + step_r, nr_p)
                            hi_d, lo_d = self._dev_eval_block_106(
                                dev_z, off_p, slice(r0, r1), r0, r1, bad_cols
                            )
                            hi_h = self.backend.to_numpy(hi_d)
                            lo_h = self.backend.to_numpy(lo_d)
                            for j_loc in range(nb):
                                accs_x[j_loc].add_pair(hi_h[:, j_loc], lo_h[:, j_loc])
                    for j_loc in range(nb):
                        acc_h[bad_cols[j_loc]] = accs_x[j_loc].value()
                    acc = self.backend.asarray(acc_h, dtype=np.float64)

        res = acc.astype(tgt_dt, copy=False)
        if keepdims:
            return res.reshape((1, C) if ax == 0 else (R, 1))
        return res

    def mean(self, axis: int | None = None, dtype: Any = None, keepdims: bool = False) -> Any:
        R, C = self.shape
        default_dt = np.dtype("float32") if self.dtype == np.dtype("float32") else np.dtype("float64")
        tgt_dt = np.dtype(dtype) if dtype is not None else default_dt
        if tgt_dt.kind in ("i", "u"):
            return self.backend.asarray(self._cpu.mean(axis=axis, dtype=tgt_dt, keepdims=keepdims))
        if axis is None:
            denom = R * C
            s = self.sum(axis=None, dtype=np.float64)
            val = (s / denom if denom > 0 else self.backend.xp.nan).astype(tgt_dt)
            return val.reshape((1, 1)) if keepdims else val
        ax = axis if axis >= 0 else axis + 2
        denom = R if ax == 0 else C
        s = self.sum(axis=ax, dtype=np.float64, keepdims=keepdims)
        return (s / denom).astype(tgt_dt, copy=False)

    def mean_var(self, axis: int = 0, *, correction: int | float = 0) -> tuple[Any, Any]:
        """Exact `float64` `(mean, var)` on GPU in 1 pass, using shift-invariant centered `Offset` cross-terms."""
        xp = self.backend.xp
        ax = axis if axis >= 0 else axis + 2
        if ax not in (0, 1):
            raise ValueError(f"axis must be 0 or 1, got {axis}")
        R, C = self.shape
        denom_n = R if ax == 0 else C
        out_len = C if ax == 0 else R
        if denom_n == 0:
            nan_a = self.backend.asarray(np.full(out_len, np.nan, dtype=np.float64))
            return nan_a, nan_a.copy()

        from .._matrix_stats import _ExactFsumAcc

        base = self._cpu._base_matrix()
        base_ax = (1 - ax) if self._cpu._T else ax

        def _dev_layer1_z_sub(sub_m: SSCMMatrix) -> DeviceSSCMMatrix:
            p64 = sub_m._pipe.layer1_f64_pipeline(max_value=int(sub_m._store.max_value))
            s64 = SSCMMatrix._from_parts(sub_m._store, p64, row_idx=sub_m._row_idx, col_idx=sub_m._col_idx)
            if s64._store is self._cpu._store:
                return DeviceSSCMMatrix(s64, _dev_store=self._dev_store)
            return DeviceSSCMMatrix(s64, backend=self.backend)

        if base_ax == 0:
            parts_list = [(sub, out_r) for sub, out_r in base._iter_partitions() if len(out_r) > 0]
            mean = self.backend.zeros(base._base_cols, dtype=np.float64)
            ss_centered = self.backend.zeros(base._base_cols, dtype=np.float64)
            tot_l1_col = np.zeros(base._base_cols, dtype=np.float64)
            tot_scale_s2 = np.zeros(base._base_cols, dtype=np.float64)
            n_acc = 0
            for sub, out_r in parts_list:
                nr = len(out_r)
                _, _, _, z_s1, z_s2, _ = self._layer1_reduce_single(sub, want_row=False, want_col=True)
                z_mean = z_s1 / float(nr)
                z_ss_raw = xp.maximum(z_s2 - z_s1 * z_mean, 0.0)
                part_ss = z_ss_raw
                scale_s2 = z_s2
                z_s2_h = self.backend.to_numpy(z_s2)
                l1_col_h = np.sqrt(float(nr) * np.maximum(z_s2_h, 0.0))
                if sub._pipe.offset is not None:
                    off = sub._pipe.offset
                    l1_col_h = l1_col_h + off.col_l1_bounds()
                    raw_part_mean = (z_s1 + self.backend.asarray(off.col_sums(), dtype=np.float64)) / float(nr)
                    part_mean = raw_part_mean.copy()
                    l1_s2_d = self.backend.asarray((l1_col_h * l1_col_h) / float(nr), dtype=np.float64)
                    scale_s2 = xp.maximum(z_s2, l1_s2_d)
                    if nr > 1:
                        mv_s = int(sub._store.max_value)
                        p_z = sub._pipe.layer1_f64_pipeline(max_value=mv_s)
                        z_only = SSCMMatrix._from_parts(sub._store, p_z, row_idx=sub._row_idx, col_idx=sub._col_idx)

                        def _rmat_h(u_h: np.ndarray, *, _sub=sub) -> np.ndarray:
                            return self.backend.to_numpy(self._rspmm_layer1_single(_sub, u_h))

                        def _grp_h(gid: np.ndarray, B: int, rs_h: np.ndarray | None, *, _z=z_only) -> np.ndarray:
                            return self._cpu._layer1_group_col_sums(_z, gid, B, rs_h)

                        z_s1_h = self.backend.to_numpy(z_s1)
                        do2, cross_c = off.centered_col_ss_and_cross(_rmat_h, _grp_h, z_s1_h)
                        do2_d = self.backend.asarray(do2, dtype=np.float64)
                        scale_s2 = xp.maximum(z_s2 + xp.maximum(do2_d, 0.0), l1_s2_d)
                        part_ss = xp.maximum(
                            z_ss_raw + self.backend.asarray(do2 + 2.0 * cross_c, dtype=np.float64), 0.0
                        )
                else:
                    raw_part_mean = z_mean
                    part_mean = z_mean.copy()

                if base._base_cols > 0:
                    raw_pm_h = self.backend.to_numpy(raw_part_mean)
                    can_cancel_c = sub._pipe.offset is not None or not sub._pipe.guarantees_nonnegative()
                    mean_cancel_c = (
                        can_cancel_c
                        and np.isfinite(l1_col_h)
                        & (l1_col_h > 0.0)
                        & (np.abs(raw_pm_h) * float(nr) <= 1e-3 * l1_col_h)
                    )
                    var_cancel_h = (
                        self.backend.to_numpy(
                            ((z_s2 > 0.0) & (z_ss_raw <= 1e-3 * z_s2))
                            | ((scale_s2 > 0.0) & (part_ss <= 1e-3 * scale_s2))
                        )
                        if nr > 1
                        else np.zeros(base._base_cols, dtype=bool)
                    )
                    bad_c_h = mean_cancel_c | var_cancel_h
                    if bool(np.any(bad_c_h)):
                        bad_cols = np.flatnonzero(bad_c_h)
                        nb = len(bad_cols)
                        dev_z_sub = _dev_layer1_z_sub(sub)
                        off_c = sub._pipe.offset
                        step_r = max(1, min(nr, (8 << 20) // max(nb * 8, 1)))
                        bad_idx_d = self.backend.asarray(bad_cols, dtype=np.int64)
                        pm_sub_h = self.backend.to_numpy(part_mean[bad_idx_d])
                        mu_c_h = np.where(np.isfinite(pm_sub_h), pm_sub_h, 0.0)
                        corr_acc_p = np.zeros(nb, dtype=np.float64)
                        for _pass in range(2):
                            accs_p = [_ExactFsumAcc() for _ in range(nb)]
                            s2_d = self.backend.zeros(nb, dtype=np.float64)
                            mu_p_d = self.backend.asarray(-mu_c_h[None, :], dtype=np.float64)
                            shifts_c_d: tuple[Any, ...] = (
                                (mu_p_d, self.backend.asarray(-corr_acc_p[None, :], dtype=np.float64))
                                if bool(np.any(corr_acc_p != 0.0))
                                else (mu_p_d,)
                            )
                            for r0 in range(0, nr, step_r):
                                r1 = min(r0 + step_r, nr)
                                d_hi, d_lo = self._dev_eval_block_106(
                                    dev_z_sub, off_c, slice(r0, r1), r0, r1, bad_cols, shifts=shifts_c_d
                                )
                                diff = d_hi + d_lo
                                d_hi_h = self.backend.to_numpy(d_hi)
                                d_lo_h = self.backend.to_numpy(d_lo)
                                for j_loc in range(nb):
                                    accs_p[j_loc].add_pair(d_hi_h[:, j_loc], d_lo_h[:, j_loc])
                                s2_d = s2_d + (diff * diff).sum(axis=0)
                            s1_p_h = np.array([a_j.value() for a_j in accs_p], dtype=np.float64)
                            corr_h = s1_p_h / float(nr)
                            s2_h = self.backend.to_numpy(s2_d)
                            if _pass == 0 and bool(
                                np.any(
                                    np.isfinite(corr_h)
                                    & (
                                        (np.abs(corr_h) > 1e-4 * np.sqrt(np.maximum(s2_h / float(nr), 0.0)))
                                        | ((s2_h == 0.0) & (corr_h != 0.0))
                                    )
                                )
                            ):
                                corr_acc_p = corr_acc_p + np.where(np.isfinite(corr_h), corr_h, 0.0)
                                continue
                            break
                        if nr > 1:
                            s1_d = self.backend.asarray(s1_p_h, dtype=np.float64)
                            ss_ref = xp.where(
                                xp.isnan(s2_d), xp.nan, xp.maximum(s2_d - (s1_d * s1_d) / float(nr), 0.0)
                            )
                            part_ss[bad_idx_d] = ss_ref
                        mu_p_base = self.backend.asarray(mu_c_h, dtype=np.float64)
                        pm_hi, pm_lo = self._dev_two_sum_add(
                            mu_p_base,
                            self.backend.zeros(nb, dtype=np.float64),
                            self.backend.asarray(corr_acc_p, dtype=np.float64),
                        )
                        pm_hi, pm_lo = self._dev_two_sum_add(
                            pm_hi, pm_lo, self.backend.asarray(corr_h, dtype=np.float64)
                        )
                        part_mean[bad_idx_d] = pm_hi + pm_lo

                    pm_h_fin = self.backend.to_numpy(part_mean)
                    scale_s2_h = self.backend.to_numpy(scale_s2)
                    tot_l1_col = tot_l1_col + l1_col_h
                    tot_scale_s2 = tot_scale_s2 + np.maximum(
                        scale_s2_h, float(nr) * np.where(np.isfinite(pm_h_fin), pm_h_fin * pm_h_fin, 0.0)
                    )

                if n_acc == 0:
                    mean = part_mean
                    ss_centered = part_ss
                    n_acc = nr
                else:
                    n_new = n_acc + nr
                    delta = part_mean - mean
                    mean = mean + delta * (float(nr) / float(n_new))
                    ss_centered = ss_centered + part_ss + (delta * delta) * (float(n_acc) * float(nr) / float(n_new))
                    n_acc = n_new

            if len(parts_list) > 1 and n_acc > 0 and base._base_cols > 0:
                mean_h = self.backend.to_numpy(mean)
                ss_h = self.backend.to_numpy(ss_centered)
                any_signed_mv = any(
                    sub_p._pipe.offset is not None or not sub_p._pipe.guarantees_nonnegative()
                    for sub_p, _ in parts_list
                )
                x_mean_cancel = (
                    any_signed_mv
                    and np.isfinite(tot_l1_col)
                    & (tot_l1_col > 0.0)
                    & (np.abs(mean_h) * float(n_acc) <= 1e-3 * tot_l1_col)
                )
                x_var_cancel = (
                    (n_acc > 1)
                    & np.isfinite(tot_scale_s2)
                    & (tot_scale_s2 > 0.0)
                    & (ss_h <= 1e-3 * tot_scale_s2)
                )
                x_bad = x_mean_cancel | x_var_cancel
                if bool(np.any(x_bad)):
                    bad_cols = np.flatnonzero(x_bad)
                    nb = len(bad_cols)
                    bad_idx_d = self.backend.asarray(bad_cols, dtype=np.int64)
                    part_dev_offs = [
                        (_dev_layer1_z_sub(sub_p), sub_p._pipe.offset, len(out_rp)) for sub_p, out_rp in parts_list
                    ]
                    mu_c_h = np.where(np.isfinite(mean_h[bad_cols]), mean_h[bad_cols], 0.0)
                    corr_acc_h = np.zeros(nb, dtype=np.float64)
                    for _pass in range(2):
                        accs_m = [_ExactFsumAcc() for _ in range(nb)]
                        s2_d = self.backend.zeros(nb, dtype=np.float64)
                        mu_c_d = self.backend.asarray(-mu_c_h[None, :], dtype=np.float64)
                        shifts_x_d: tuple[Any, ...] = (
                            (mu_c_d, self.backend.asarray(-corr_acc_h[None, :], dtype=np.float64))
                            if bool(np.any(corr_acc_h != 0.0))
                            else (mu_c_d,)
                        )
                        for dev_zp, off_p, nr_p in part_dev_offs:
                            step_r = max(1, min(nr_p, (8 << 20) // max(nb * 8, 1)))
                            for r0 in range(0, nr_p, step_r):
                                r1 = min(r0 + step_r, nr_p)
                                d_hi, d_lo = self._dev_eval_block_106(
                                    dev_zp, off_p, slice(r0, r1), r0, r1, bad_cols, shifts=shifts_x_d
                                )
                                diff = d_hi + d_lo
                                d_hi_h = self.backend.to_numpy(d_hi)
                                d_lo_h = self.backend.to_numpy(d_lo)
                                for j_loc in range(nb):
                                    accs_m[j_loc].add_pair(d_hi_h[:, j_loc], d_lo_h[:, j_loc])
                                s2_d = s2_d + (diff * diff).sum(axis=0)
                        s1_h = np.array([a_j.value() for a_j in accs_m], dtype=np.float64)
                        s2_h = self.backend.to_numpy(s2_d)
                        corr_h = s1_h / float(n_acc)
                        if _pass == 0 and bool(
                            np.any(
                                np.isfinite(corr_h)
                                & (
                                    (np.abs(corr_h) > 1e-4 * np.sqrt(np.maximum(s2_h / float(n_acc), 0.0)))
                                    | ((s2_h == 0.0) & (corr_h != 0.0))
                                )
                            )
                        ):
                            corr_acc_h = corr_acc_h + np.where(np.isfinite(corr_h), corr_h, 0.0)
                            continue
                        break
                    if n_acc > 1:
                        s1_d = self.backend.asarray(s1_h, dtype=np.float64)
                        ss_centered[bad_idx_d] = xp.where(
                            xp.isnan(s2_d), xp.nan, xp.maximum(s2_d - (s1_d * s1_d) / float(n_acc), 0.0)
                        )
                    mu_d = self.backend.asarray(mu_c_h, dtype=np.float64)
                    m_hi, m_lo = self._dev_two_sum_add(
                        mu_d, self.backend.zeros(nb, dtype=np.float64), self.backend.asarray(corr_acc_h, dtype=np.float64)
                    )
                    m_hi, m_lo = self._dev_two_sum_add(
                        m_hi, m_lo, self.backend.asarray(corr_h, dtype=np.float64)
                    )
                    mean[bad_idx_d] = m_hi + m_lo
        else:
            mean = self.backend.zeros(base._base_rows, dtype=np.float64)
            ss_centered = self.backend.zeros(base._base_rows, dtype=np.float64)
            bC = base._base_cols
            bC_f = float(bC)
            for sub, out_r in base._iter_partitions():
                nr = len(out_r)
                if nr == 0:
                    continue
                z_rs, z_rss, _, _, _, _ = self._layer1_reduce_single(sub, want_row=True, want_col=False)
                z_rmean = z_rs / bC_f
                z_rss_raw = xp.maximum(z_rss - z_rs * z_rmean, 0.0)
                part_rss = z_rss_raw
                scale_rss = z_rss
                z_rss_h = self.backend.to_numpy(z_rss)
                l1_row_h = np.sqrt(bC_f * np.maximum(z_rss_h, 0.0))
                if sub._pipe.offset is not None:
                    off = sub._pipe.offset
                    l1_row_h = l1_row_h + off.row_l1_bounds()
                    part_rmean = (z_rs + self.backend.asarray(off.row_sums(), dtype=np.float64)) / bC_f
                    if bC > 1:
                        def _mat_h(v_h: np.ndarray, *, _sub=sub) -> np.ndarray:
                            return self.backend.to_numpy(self._spmm_layer1_single(_sub, v_h, force_f64=True))

                        z_rs_h = self.backend.to_numpy(z_rs)
                        do2_r, cross_r = off.centered_row_ss_and_cross(_mat_h, z_rs_h)
                        l1_rss_d = self.backend.asarray((l1_row_h * l1_row_h) / bC_f, dtype=np.float64)
                        scale_rss = xp.maximum(
                            z_rss + xp.maximum(self.backend.asarray(do2_r, dtype=np.float64), 0.0), l1_rss_d
                        )
                        part_rss = xp.maximum(
                            z_rss_raw + self.backend.asarray(do2_r + 2.0 * cross_r, dtype=np.float64), 0.0
                        )
                else:
                    part_rmean = z_rmean

                if nr > 0 and bC > 0:
                    pm_h = self.backend.to_numpy(part_rmean)
                    can_cancel_r = sub._pipe.offset is not None or not sub._pipe.guarantees_nonnegative()
                    mean_cancel_r = (
                        can_cancel_r
                        and np.isfinite(l1_row_h)
                        & (l1_row_h > 0.0)
                        & (np.abs(pm_h) * bC_f <= 1e-3 * l1_row_h)
                    )
                    var_cancel_r_h = (
                        self.backend.to_numpy(
                            ((z_rss > 0.0) & (z_rss_raw <= 1e-3 * z_rss))
                            | ((scale_rss > 0.0) & (part_rss <= 1e-3 * scale_rss))
                        )
                        if bC > 1
                        else np.zeros(nr, dtype=bool)
                    )
                    bad_r_h = mean_cancel_r | var_cancel_r_h
                    if bool(np.any(bad_r_h)):
                        bad_rows = np.flatnonzero(bad_r_h)
                        nbr = len(bad_rows)
                        dev_z_sub = _dev_layer1_z_sub(sub)
                        off_r = None if sub._pipe.offset is None else sub._pipe.offset.slice(bad_rows, None)
                        step_br = max(1, min(nbr, (8 << 20) // max(bC * 8, 1)))
                        for i0 in range(0, nbr, step_br):
                            i1 = min(i0 + step_br, nbr)
                            sl_idx = bad_rows[i0:i1]
                            sl_idx_d = self.backend.asarray(sl_idx, dtype=np.int64)
                            pm_sub_h = self.backend.to_numpy(part_rmean[sl_idx_d])
                            mu_r_h = np.where(np.isfinite(pm_sub_h), pm_sub_h, 0.0)
                            corr_acc_r = np.zeros(i1 - i0, dtype=np.float64)
                            for _pass in range(2):
                                mu_r_d = self.backend.asarray(-mu_r_h[:, None], dtype=np.float64)
                                shifts_r_d: tuple[Any, ...] = (
                                    (mu_r_d, self.backend.asarray(-corr_acc_r[:, None], dtype=np.float64))
                                    if bool(np.any(corr_acc_r != 0.0))
                                    else (mu_r_d,)
                                )
                                d_hi, d_lo = self._dev_eval_block_106(
                                    dev_z_sub, off_r, sl_idx, i0, i1, shifts=shifts_r_d
                                )
                                diff = d_hi + d_lo
                                d_hi_h = self.backend.to_numpy(d_hi)
                                d_lo_h = self.backend.to_numpy(d_lo)
                                s1_h = np.empty(i1 - i0, dtype=np.float64)
                                for k_loc in range(i1 - i0):
                                    r_acc = _ExactFsumAcc()
                                    r_acc.add_pair(d_hi_h[k_loc], d_lo_h[k_loc])
                                    s1_h[k_loc] = r_acc.value()
                                s1_d = self.backend.asarray(s1_h, dtype=np.float64)
                                s2_d = (diff * diff).sum(axis=1)
                                corr_h = s1_h / bC_f
                                s2_h = self.backend.to_numpy(s2_d)
                                if _pass == 0 and bool(
                                    np.any(
                                        np.isfinite(corr_h)
                                        & (
                                            (np.abs(corr_h) > 1e-4 * np.sqrt(np.maximum(s2_h / bC_f, 0.0)))
                                            | ((s2_h == 0.0) & (corr_h != 0.0))
                                        )
                                    )
                                ):
                                    corr_acc_r = corr_acc_r + np.where(np.isfinite(corr_h), corr_h, 0.0)
                                    continue
                                break
                            if bC > 1:
                                part_rss[sl_idx_d] = xp.where(
                                    xp.isnan(s2_d), xp.nan, xp.maximum(s2_d - (s1_d * s1_d) / bC_f, 0.0)
                                )
                            mu_r_base = self.backend.asarray(mu_r_h, dtype=np.float64)
                            rm_hi, rm_lo = self._dev_two_sum_add(
                                mu_r_base,
                                self.backend.zeros(i1 - i0, dtype=np.float64),
                                self.backend.asarray(corr_acc_r, dtype=np.float64),
                            )
                            rm_hi, rm_lo = self._dev_two_sum_add(
                                rm_hi, rm_lo, self.backend.asarray(corr_h, dtype=np.float64)
                            )
                            part_rmean[sl_idx_d] = rm_hi + rm_lo

                idx_d = self.backend.asarray(out_r, dtype=np.int64)
                mean[idx_d] = part_rmean
                ss_centered[idx_d] = part_rss

        dof = denom_n - float(correction)
        if dof <= 0.0:
            var = self.backend.asarray(np.full(out_len, np.nan, dtype=np.float64))
        else:
            var = ss_centered / dof
        return mean, var

    def var(self, axis: int | None = None, ddof: int | float = 0, keepdims: bool = False) -> Any:
        if axis is None:
            R, C = self.shape
            n_tot = R * C
            dof = n_tot - float(ddof)
            if n_tot == 0 or dof <= 0:
                val = self.backend.asarray(np.nan)
                return val.reshape((1, 1)) if keepdims else val
            xp = self.backend.xp
            mr, vr = self.mean_var(axis=1, correction=0)
            mr_h = self.backend.to_numpy(mr)
            m_all_h = (
                float(math.fsum(mr_h)) / float(R)
                if bool(np.all(np.isfinite(mr_h)))
                else float(mr_h.mean())
            )
            m_all = self.backend.asarray(m_all_h, dtype=np.float64)
            d_mr = mr - m_all
            d_mr = d_mr - d_mr.mean()
            ss_all = vr.sum() * C + (d_mr * d_mr).sum() * C
            ss_all_h = float(self.backend.to_numpy(ss_all))
            mr_sq_h = float(self.backend.to_numpy((mr * mr).sum()))
            off_energy = 0.0
            if self._cpu.has_offset and C > 0:
                for sub_e, _ in self._cpu._base_matrix()._iter_partitions():
                    if sub_e._pipe.offset is not None:
                        l1_e = sub_e._pipe.offset.row_l1_bounds()
                        off_energy += float((l1_e * l1_e).sum()) / float(C)
            ref_energy = max(ss_all_h, 0.0) + float(C) * mr_sq_h + float(n_tot) * (m_all_h * m_all_h) + off_energy
            if np.isfinite(m_all_h) and ref_energy > 0.0 and max(ss_all_h, 0.0) <= 1e-4 * ref_energy:
                base_g = self._cpu._base_matrix()
                bR_g, bC_g = base_g._base_rows, base_g._base_cols
                parts_g = [(sub_g, out_rg) for sub_g, out_rg in base_g._iter_partitions() if len(out_rg) > 0]
                z_dev_subs: list[tuple[DeviceSSCMMatrix, OffsetTerm | None, int]] = []
                for sub_g, out_rg in parts_g:
                    nr_g = len(out_rg)
                    p_zg = sub_g._pipe.layer1_f64_pipeline(max_value=int(sub_g._store.max_value))
                    cpu_zg = SSCMMatrix._from_parts(
                        sub_g._store, p_zg, row_idx=sub_g._row_idx, col_idx=sub_g._col_idx
                    )
                    dev_zg = (
                        DeviceSSCMMatrix(cpu_zg, _dev_store=self._dev_store)
                        if cpu_zg._store is self._cpu._store
                        else DeviceSSCMMatrix(cpu_zg, backend=self.backend)
                    )
                    z_dev_subs.append((dev_zg, sub_g._pipe.offset, nr_g))

                from .._matrix_stats import _ExactFsumAcc

                global_mu = m_all_h
                corr_acc = 0.0
                step_g = max(1, min(bR_g, (8 << 20) // max(bC_g * 8, 1)))
                for _pass_g in range(2):
                    s1_acc = _ExactFsumAcc()
                    s2_d = self.backend.zeros((), dtype=np.float64)
                    shifts_g: tuple[float, ...] = (-global_mu, -corr_acc) if corr_acc != 0.0 else (-global_mu,)
                    for dev_zg, off_g, nr_g in z_dev_subs:
                        for r0_g in range(0, nr_g, step_g):
                            r1_g = min(r0_g + step_g, nr_g)
                            d_hi, d_lo = self._dev_eval_block_106(
                                dev_zg, off_g, slice(r0_g, r1_g), r0_g, r1_g, shifts=shifts_g
                            )
                            diff_g = d_hi + d_lo
                            d_hi_h = self.backend.to_numpy(d_hi)
                            d_lo_h = self.backend.to_numpy(d_lo)
                            s1_acc.add_pair(d_hi_h, d_lo_h)
                            s2_d = s2_d + (diff_g * diff_g).sum()
                    s1_h = s1_acc.value()
                    s1_d = self.backend.asarray(s1_h, dtype=np.float64)
                    s2_h = float(self.backend.to_numpy(s2_d))
                    corr_g = s1_h / float(n_tot)
                    if (
                        _pass_g == 0
                        and np.isfinite(corr_g)
                        and (
                            abs(corr_g) > 1e-4 * float(np.sqrt(max(s2_h / float(n_tot), 0.0)))
                            or (s2_h == 0.0 and corr_g != 0.0)
                        )
                    ):
                        corr_acc += corr_g
                        continue
                    break
                ss_all = xp.where(xp.isnan(s2_d), xp.nan, xp.maximum(s2_d - (s1_d * s1_d) / float(n_tot), 0.0))
                val = ss_all / dof
                return val.reshape((1, 1)) if keepdims else val
            val = xp.maximum(ss_all, 0.0) / dof
            return val.reshape((1, 1)) if keepdims else val
        _, v = self.mean_var(axis=axis, correction=ddof)
        if keepdims:
            R, C = self.shape
            ax = axis if axis >= 0 else axis + 2
            return v.reshape((1, C) if ax == 0 else (R, 1))
        return v

    def std(self, axis: int | None = None, ddof: int | float = 0, keepdims: bool = False) -> Any:
        return self.backend.xp.sqrt(self.var(axis=axis, ddof=ddof, keepdims=keepdims))

    def __matmul__(self, other: Any) -> Any:
        if sp.issparse(other) or (hasattr(other, "indptr") and not isinstance(other, np.ndarray)):
            raise TypeError(
                "DeviceSSCMMatrix @ other requires a dense 1D or 2D array; "
                "use self.to_cpu() @ other for sparse operands."
            )
        rhs = self.backend.asarray(other)
        if rhs.ndim not in (1, 2):
            raise ValueError(f"DeviceSSCMMatrix @ rhs expects 1D or 2D array, got {rhs.ndim}D")
        R, C = self.shape
        if int(rhs.shape[0]) != C:
            raise ValueError(f"matmul dimension mismatch: {self.shape} @ {rhs.shape}")
        is_1d = rhs.ndim == 1
        rhs_2d = rhs.reshape(C, 1) if is_1d else rhs
        K = int(rhs_2d.shape[1])
        out_dt = np.result_type(self.dtype, rhs.dtype)
        if out_dt.kind not in ("f",):
            out_dt = np.dtype("float64")

        # GPU warp-parallel SpMM reduces across 32/64 threads simultaneously. Whenever operands or view
        # scales lie outside the overflow/underflow-safe normal exponent band, delegate to the host's
        # sequential logical-column-order fallback so partial sums never spuriously overflow to +-Inf.
        if R > 0 and C > 0 and K > 0:
            hi_band = 2.0**40 if out_dt == np.dtype("float32") else 2.0**450
            lo_band = 2.0**-40 if out_dt == np.dtype("float32") else 2.0**-450
            xp = self.backend.xp
            abs_rhs = xp.abs(rhs_2d)
            rhs_nz = abs_rhs != 0
            rhs_oob = bool(
                self.backend.to_numpy(
                    xp.any(~xp.isfinite(rhs_2d) | (abs_rhs > hi_band) | (rhs_nz & (abs_rhs < lo_band)))
                )
            )
            if rhs_oob or not self._cpu._in_matmul_band(out_dt):
                res_cpu = self._cpu @ self.backend.to_numpy(rhs)
                return self.backend.asarray(res_cpu, dtype=out_dt)

        base = self._cpu._base_matrix()
        if not self._cpu._T:
            use_f64 = out_dt == np.dtype("float64")
            y_dt = np.float64 if use_f64 else np.float32
            if base._multi is None:
                y = self._spmm_layer1_single(base, rhs_2d, force_f64=use_f64)
                if base._pipe.offset is not None:
                    rhs_h = self.backend.to_numpy(rhs_2d).astype(np.float64, copy=False)
                    off_y = base._pipe.offset.matmat(rhs_h)
                    y = y + self.backend.asarray(off_y, dtype=y_dt)
            else:
                y = self.backend.zeros((R, K), dtype=y_dt)
                for sub, out_r in base._iter_partitions():
                    part_y = self._spmm_layer1_single(sub, rhs_2d, force_f64=use_f64)
                    if sub._pipe.offset is not None:
                        rhs_h = self.backend.to_numpy(rhs_2d).astype(np.float64, copy=False)
                        off_y = sub._pipe.offset.matmat(rhs_h)
                        part_y = part_y + self.backend.asarray(off_y, dtype=y_dt)
                    y[self.backend.asarray(out_r, dtype=np.int64)] = part_y
        else:
            y = self.backend.zeros((R, K), dtype=np.float64)
            rhs_f64 = self.backend.asarray(rhs_2d, dtype=np.float64)
            for sub, out_r in base._iter_partitions():
                sub_rhs = rhs_f64[self.backend.asarray(out_r, dtype=np.int64)]
                part_z = self._rspmm_layer1_single(sub, sub_rhs)
                if sub._pipe.offset is not None:
                    sub_rhs_h = self.backend.to_numpy(sub_rhs)
                    off_z = sub._pipe.offset.rmatmat(sub_rhs_h)
                    part_z = part_z + self.backend.asarray(off_z, dtype=np.float64)
                y = y + part_z

        res = y.astype(out_dt, copy=False)
        return res[:, 0] if is_1d else res

    def __rmatmul__(self, other: Any) -> Any:
        if sp.issparse(other) or (hasattr(other, "indptr") and not isinstance(other, np.ndarray)):
            raise TypeError(
                "other @ DeviceSSCMMatrix requires a dense 1D or 2D array; "
                "use other @ self.to_cpu() for sparse operands."
            )
        lhs = self.backend.asarray(other)
        if lhs.ndim == 1:
            return (self.T @ lhs)
        if lhs.ndim == 2:
            return (self.T @ lhs.T).T
        raise ValueError(f"lhs @ DeviceSSCMMatrix expects 1D or 2D array, got {lhs.ndim}D")

    def __repr__(self) -> str:
        dev_str = f"cuda:{self.backend.device_id}" if self.backend.is_gpu else "cpu-emu"
        base_repr = repr(self._cpu).splitlines()
        head = base_repr[0].replace("<SSCMMatrix ", f"<DeviceSSCMMatrix device={dev_str} ")
        return "\n".join([head, *base_repr[1:]])


@dataclass(frozen=True)
class StreamDecodeMeta:
    """Opaque device-resident layout and permutation metadata for `decode_packed_batch`."""

    backend: CupyBackend | EmuBackend
    n_cols: int
    grid_cols: int
    d_col_cuts: Any
    d_wm: Any
    d_wl: Any
    d_src_of_stored: Any
    stored_of_src_host: np.ndarray
    col_cuts_host: np.ndarray
    max_value: int
    is_monotone_cols: bool = False


def build_stream_decode_meta(backend: str | CupyBackend | EmuBackend, store: Store) -> StreamDecodeMeta:
    """Build opaque device-resident layout and permutation metadata for `decode_packed_batch`."""
    if not isinstance(store, Store):
        raise TypeError(f"build_stream_decode_meta expects an sscm.Store, got {type(store)!r}")
    be = get_backend(backend)
    col_cuts_h = np.ascontiguousarray(store.col_cuts, dtype=np.int32)
    sos_h = np.ascontiguousarray(store.src_of_stored, dtype=np.int32)
    stored_of_src_h = np.ascontiguousarray(store.stored_of_src, dtype=np.int32)
    is_mono = bool(int(store.n_cols) <= 1 or np.all(sos_h[:-1] < sos_h[1:]))
    if store.tile_height > 1:
        from .._plan import compute_widths

        wm_b1, wl_b1 = compute_widths(
            col_cuts_h,
            max_grid_row_nnz=min(store.n_cols, int(store.info["max_grid_row_nnz"])),
            max_value=max(1, store.max_value),
            tile_height=1,
        )
    else:
        wm_b1 = np.ascontiguousarray(store.wm, dtype=np.uint8)
        wl_b1 = np.ascontiguousarray(store.wl, dtype=np.uint8)
    return StreamDecodeMeta(
        backend=be,
        n_cols=int(store.n_cols),
        grid_cols=int(store.grid_cols),
        d_col_cuts=be.asarray(col_cuts_h, dtype=np.int32),
        d_wm=be.asarray(wm_b1, dtype=np.uint8),
        d_wl=be.asarray(wl_b1, dtype=np.uint8),
        d_src_of_stored=be.asarray(sos_h, dtype=np.int32),
        stored_of_src_host=stored_of_src_h,
        col_cuts_host=col_cuts_h,
        max_value=int(store.max_value),
        is_monotone_cols=is_mono,
    )


def decode_packed_batch(
    meta: StreamDecodeMeta,
    *,
    W_batch: Any,
    nwords: int,
    rbo_batch: Any,
    row_nnz_batch: Any | None = None,
    nslot: int,
    mode: Literal["dense", "csr", "tokens"] = "dense",
    pipe: TransformPipeline | None = None,
    batch_rows_h: np.ndarray | None = None,
    cols_h: np.ndarray | None = None,
    max_tokens: int | None = None,
    truncate_policy: Literal["first", "top_values"] = "first",
    dtype: Any = None,
    stream: Any = None,
    check_errors: bool = False,
) -> Any:
    """Decode a mini-batch of `nslot` packed compressed grid-row records (`rg_base = None`, `rec_off = rbo_batch`)
    directly into device tensors (`mode='dense' | 'csr' | 'tokens'`).
    """
    if not isinstance(meta, StreamDecodeMeta):
        raise TypeError(f"decode_packed_batch expects meta to be StreamDecodeMeta, got {type(meta)!r}")

    backend = meta.backend
    wm_arr = meta.d_wm
    wl_arr = meta.d_wl
    col_cuts = meta.d_col_cuts
    src_of_stored = meta.d_src_of_stored
    stored_of_src_h = meta.stored_of_src_host
    col_cuts_h = meta.col_cuts_host
    n_cols = meta.n_cols
    grid_cols = meta.grid_cols

    if pipe is None:
        pipe = TransformPipeline(dtype=np.dtype("float32" if dtype is None else dtype))
    if batch_rows_h is None:
        batch_rows_h = np.arange(nslot, dtype=np.int64)
    cols_arr = None if cols_h is None else np.ascontiguousarray(cols_h, dtype=np.int64)

    with backend.stream_context(stream):
        cmap = _build_col_mapping(
            backend, stored_of_src_h, col_cuts_h, n_cols, grid_cols, cols_arr, src_of_stored_dev=src_of_stored
        )
        pipe_cols = pipe if cols_arr is None else pipe.slice_pipeline(None, cols_arr)
        tgt_dt = np.dtype(pipe_cols.dtype if dtype is None else dtype)
        err_d = backend.zeros(1, dtype=np.int32) if check_errors else None

        pipe_d, keepalive, nz_only = _prepare_pipe_struct(
            backend,
            pipe_cols,
            stored_of_src_h,
            cmap,
            batch_rows_h,
            force_f64_vt=tgt_dt == np.dtype("float64") and pipe.dtype == np.dtype("float64"),
        )

        if mode == "dense":
            res = _launch_dense(
                backend,
                W=W_batch,
                nwords=nwords,
                rg_base=None,
                rec_off=rbo_batch,
                stored_of_row=None,
                wm_arr=wm_arr,
                wl_arr=wl_arr,
                col_cuts=col_cuts,
                n_store_rows=nslot,
                grid_cols=grid_cols,
                rows_d=None,
                nslot=nslot,
                cmap=cmap,
                pipe_d=pipe_d,
                tgt_dt=tgt_dt,
                nw=4,
                split=1,
                offset=pipe.offset,
                offset_row_sel_h=batch_rows_h,
                offset_col_sel_h=cols_arr,
                err_d=err_d,
                stream=stream,
            )
            _ = keepalive
            return res

        if mode == "csr":
            if pipe.offset is not None:
                raise ValueError("CSR mode does not support dense additive Offsets")
            res_csr = _launch_csr(
                backend,
                W=W_batch,
                nwords=nwords,
                rg_base=None,
                rec_off=rbo_batch,
                stored_of_row=None,
                wm_arr=wm_arr,
                wl_arr=wl_arr,
                col_cuts=col_cuts,
                n_store_rows=nslot,
                grid_cols=grid_cols,
                rows_d=None,
                nslot=nslot,
                src_of_stored=src_of_stored,
                row_nnz_d=row_nnz_batch,
                cmap=cmap,
                pipe_d=pipe_d,
                nz_only=nz_only,
                full_unfiltered=cols_arr is None and not nz_only and row_nnz_batch is not None,
                tgt_dt=tgt_dt,
                nw=4,
                split=1,
                sort_indices=False,
                err_d=err_d,
                stream=stream,
            )
            _ = keepalive
            return res_csr

        if mode == "tokens":
            if truncate_policy not in ("first", "top_values"):
                raise ValueError(f"truncate_policy must be 'first' or 'top_values', got {truncate_policy!r}")
            if pipe.offset is not None:
                raise ValueError("tokens mode requires a sparse matrix without dense Offset")
            res_tok = _launch_tokens(
                backend,
                W=W_batch,
                nwords=nwords,
                rg_base=None,
                rec_off=rbo_batch,
                stored_of_row=None,
                wm_arr=wm_arr,
                wl_arr=wl_arr,
                col_cuts=col_cuts,
                n_store_rows=nslot,
                grid_cols=grid_cols,
                rows_d=None,
                nslot=nslot,
                src_of_stored=src_of_stored,
                row_nnz_d=row_nnz_batch,
                cap_tok=max(n_cols, 1),
                cmap=cmap,
                pipe_d=pipe_d,
                nz_only=nz_only,
                unfiltered_cols=cols_arr is None,
                max_tokens=max_tokens,
                truncate_policy=truncate_policy,
                nw=4,
                split=1,
                is_monotone_cols=meta.is_monotone_cols and (cols_arr is None),
                err_d=err_d,
                stream=stream,
            )
            _ = keepalive
            return res_tok

        raise ValueError(f"Unknown decode mode {mode!r}")


_ = ctypes
