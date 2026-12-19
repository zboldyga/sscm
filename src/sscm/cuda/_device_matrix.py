"""GPU-resident `DeviceStore` and `DeviceSSCMMatrix` (`sscm.cuda`).

Provides:
- `DeviceStore`: zero-host-duplication upload of `sscm.Store` to CUDA VRAM (or `EmuBackend`),
  with 64-word EOF zero-padding, `> 4 GiB` row-group offset safety, and cached HVG column maps.
- `DeviceSSCMMatrix`: full GPU sparse count matrix supporting lazy 2-layer `TransformPipeline`
  (`phi_core` + `r_post` + `c_post` + `LowRankOffset` + `GroupOffset`), multi-formula `vstack`
  partitions, `read_dense` (`T1`/`T2`), `read_csr` (`T4_csr`), `read_tokens` (`T4_tok`),
  direct compressed `@` (`SpMM`/`rSpMM`), `sum`/`mean`/`mean_var`, and zero-copy DLPack / CuPy / PyTorch interop.
"""

from __future__ import annotations

import ctypes
import hashlib
from collections.abc import Sequence
from dataclasses import dataclass
from typing import Any

import numpy as np
import scipy.sparse as sp

from .._lib import M
from .._matrix import SSCMMatrix
from .._store import Store
from .._transforms import (
    OP_COLMUL,
    OP_GT,
    OP_ROWMUL,
    CompositeOffset,
    DictVec,
    GroupOffset,
    LowRankOffset,
    OffsetTerm,
    TransformPipeline,
    _pipe_guarantees_strictly_nonzero,
    vt_for_dtype,
)
from ._backend import (
    CupyBackend,
    EmuBackend,
    get_backend,
    pack_gpu_pipe_bytes,
    raise_if_kernel_error,
    wrap_cuda_stream,
)


@dataclass
class _ColMapping:
    ncol: int
    colmap: Any  # int32[G]
    tile_col_keep: Any | None  # int32[n_tile_cols] or None
    dup_ptr: Any | None  # int64[G + 1] or None
    dup_cols: Any | None  # int32[n_dup] or None
    col_idx_h: np.ndarray | None  # int64[ncol] logical source columns or None
    has_dup: bool


def _build_col_mapping(
    backend: CupyBackend | EmuBackend,
    src_of_stored_h: np.ndarray,
    tile_col_cuts_h: np.ndarray,
    G: int,
    n_tile_cols: int,
    col_idx_h: np.ndarray | None,
    *,
    src_of_stored_dev: Any = None,
) -> _ColMapping:
    if col_idx_h is None:
        return _ColMapping(
            ncol=G,
            colmap=(src_of_stored_dev if src_of_stored_dev is not None else backend.asarray(src_of_stored_h, dtype=np.int32)),
            tile_col_keep=None,
            dup_ptr=None,
            dup_cols=None,
            col_idx_h=None,
            has_dup=False,
        )

    cidx = np.ascontiguousarray(col_idx_h, dtype=np.int64)
    ncol = int(len(cidx))
    if ncol == 0 or G == 0:
        return _ColMapping(
            ncol=ncol,
            colmap=backend.asarray(np.full(G, -1, dtype=np.int32)),
            tile_col_keep=backend.asarray(np.zeros(n_tile_cols, dtype=np.int32)),
            dup_ptr=None,
            dup_cols=None,
            col_idx_h=cidx,
            has_dup=False,
        )

    # Check if `cidx` contains duplicate source columns
    counts_src = np.bincount(cidx, minlength=G)
    has_dup = bool(counts_src.max(initial=0) > 1)

    if not has_dup:
        out_of_src = np.full(G, -1, dtype=np.int32)
        out_of_src[cidx] = np.arange(ncol, dtype=np.int32)
        cm_h = np.ascontiguousarray(out_of_src[src_of_stored_h], dtype=np.int32)
        keep_h = np.array(
            [int(np.any(cm_h[tile_col_cuts_h[s] : tile_col_cuts_h[s + 1]] >= 0)) for s in range(n_tile_cols)],
            dtype=np.int32,
        )
        return _ColMapping(
            ncol=ncol,
            colmap=backend.asarray(cm_h),
            tile_col_keep=backend.asarray(keep_h),
            dup_ptr=None,
            dup_cols=None,
            col_idx_h=cidx,
            has_dup=False,
        )

    # Duplicate output columns: build CSR-style `dup_ptr[G+1]` -> `dup_cols` indexed by stored col `sid`
    cnt_st = counts_src[src_of_stored_h].astype(np.int64)
    dptr_h = np.zeros(G + 1, dtype=np.int64)
    np.cumsum(cnt_st, out=dptr_h[1:])
    dcols_h = np.empty(int(dptr_h[-1]), dtype=np.int32)
    stored_of_src = np.empty(G, dtype=np.int32)
    stored_of_src[src_of_stored_h] = np.arange(G, dtype=np.int32)
    cursors = dptr_h[:-1].copy()
    for out_c, src_c in enumerate(cidx):
        sid = int(stored_of_src[int(src_c)])
        pos = int(cursors[sid])
        dcols_h[pos] = out_c
        cursors[sid] = pos + 1

    keep_h = np.array(
        [int((dptr_h[tile_col_cuts_h[s + 1]] - dptr_h[tile_col_cuts_h[s]]) > 0) for s in range(n_tile_cols)],
        dtype=np.int32,
    )
    cm_dummy = np.where(cnt_st > 0, 0, -1).astype(np.int32)
    return _ColMapping(
        ncol=ncol,
        colmap=backend.asarray(cm_dummy),
        tile_col_keep=backend.asarray(keep_h),
        dup_ptr=backend.asarray(dptr_h),
        dup_cols=backend.asarray(dcols_h),
        col_idx_h=cidx,
        has_dup=True,
    )


def _choose_warps_and_split(nslot: int, est_nnz_per_cell: float) -> tuple[int, int]:
    est_chunks = max(1.0, est_nnz_per_cell / 64.0)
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
    src_of_stored_h: np.ndarray,
    col_map: _ColMapping,
    row_sel_h: np.ndarray | None,
    *,
    force_f64_vt: bool = False,
) -> tuple[Any, list[Any], bool]:
    """Upload Layer-1 `SSCMGpuPipe` (256 B) and its referenced 1D vectors to `backend`.

    Returns `(pipe_dev_buf, keepalive_list, nz_only)`.
    """
    vt = vt_for_dtype(pipe.dtype)
    if (force_f64_vt or pipe.offset is not None) and vt == M.VT_F32:
        vt = M.VT_F64
    is_no_ops = len(pipe.ops) == 0 and pipe.r_post is None and pipe.c_post is None
    if is_no_ops and vt not in (M.VT_BOOL, M.VT_F32):
        return None, [], False

    has_colmul = any(op.code == OP_COLMUL for op in pipe.ops)
    eval_mode = M.EVAL_INLINE if has_colmul else M.EVAL_LUT16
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
            arr = np.ascontiguousarray(v_arr[src_of_stored_h], dtype=np.float64)
        else:
            G = len(src_of_stored_h)
            full_src = np.zeros(G, dtype=np.float64)
            full_src[col_map.col_idx_h] = v_arr
            arr = np.ascontiguousarray(full_src[src_of_stored_h], dtype=np.float64)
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
        if store.tile_rows > 1:
            from .._writer import compact_store_subset

            store = compact_store_subset(store, tile_rows=1)
        self._cpu_store = store
        self.backend = get_backend(backend, device_id=device_id)
        self.n_rows = store.n_rows
        self.n_cols = store.n_cols
        self.nnz = store.nnz
        self.n_tile_cols = store.n_tile_cols
        self.ndense = store.ndense
        self.RG = store.RG
        self.max_value = store.max_value
        self.mean_nnz = self.nnz / max(self.n_rows, 1)

        self.tile_col_cuts_h = np.array(store.tile_col_cuts, dtype=np.int32)
        self.src_of_stored_h = np.ascontiguousarray(store.src_of_stored, dtype=np.int32)
        self.wm_h = np.array(store.wm, dtype=np.uint8)
        self.wl_h = np.array(store.wl, dtype=np.uint8)
        self.cell_nnz_h = np.ascontiguousarray(store.cell_nnz, dtype=np.uint32)
        self.max_cell_nnz = int(self.cell_nnz_h.max(initial=0))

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
        # falling back automatically to `uint64 tile_row_byte_off` (`rg_base = None`) if any group > 4 GiB!
        rbo = store.tile_row_byte_off
        n_base = (self.n_rows // self.RG) + 1
        rg_base_h = np.array([int(rbo[g * self.RG]) for g in range(n_base)], dtype=np.uint64)
        g_idx = np.arange(self.n_rows + 1, dtype=np.int64) // self.RG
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
        self.tile_col_cuts = self.backend.asarray(self.tile_col_cuts_h, dtype=np.int32)
        self.src_of_stored = self.backend.asarray(self.src_of_stored_h, dtype=np.int32)
        self.cell_nnz = self.backend.asarray(self.cell_nnz_h, dtype=np.uint32)

        self._full_col_map = _build_col_mapping(
            self.backend, self.src_of_stored_h, self.tile_col_cuts_h, self.n_cols, self.n_tile_cols, None
        )

    @property
    def cpu_store(self) -> Store:
        return self._cpu_store

    @property
    def nbytes(self) -> int:
        total = int(self.W.nbytes + self.rec_off.nbytes + self.wm_arr.nbytes + self.wl_arr.nbytes)
        total += int(self.tile_col_cuts.nbytes + self.src_of_stored.nbytes + self.cell_nnz.nbytes)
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
        return _build_col_mapping(self.backend, self.src_of_stored_h, self.tile_col_cuts_h, self.n_cols, self.n_tile_cols, c_arr)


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
        self.backend = self._dev_store.backend
        self._col_map_cache: _ColMapping | None = None
        self._cached_col_pipes: dict[tuple[bytes | None, bool], tuple[_ColMapping, Any, list[Any], bool]] = {}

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
                    ds.src_of_stored_h,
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
            ds.src_of_stored_h,
            cmap,
            pipe_row_sel,
            force_f64_vt=force_f64_vt,
        )
        return cmap, pipe_d, keepalive, nz_only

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
        use_f64 = tgt_dt == np.dtype("float64") or (tgt_dt.kind in ("i", "u") and tgt_dt.itemsize >= 4)
        kern_dt = np.float64 if use_f64 else np.float32

        def _cast_dev(arr: Any) -> Any:
            if tgt_dt == kern_dt:
                return arr
            if tgt_dt == np.dtype("uint64"):
                xp_loc = self.backend.xp
                neg_u = xp_loc.minimum(arr, 0).astype(np.int64).astype(np.uint64)
                pos_u = xp_loc.maximum(arr, 0).astype(np.uint64)
                return xp_loc.where(arr < 0, neg_u, pos_u)
            if tgt_dt.kind == "u":
                return arr.astype(np.int64).astype(tgt_dt)
            return arr.astype(tgt_dt)

        with self.backend.stream_context(stream):
            out = self.backend.zeros((nslot, ncol), dtype=kern_dt)
            if nslot == 0 or ncol == 0:
                return out.astype(tgt_dt, copy=False)

            ds = self._dev_store
            err_d = self.backend.zeros(1, dtype=np.int32) if check_errors else None

            # Multi-formula `vstack` matrix: bucket `row_sel` by formula in O(B) via C `bucket_rows_by_pipe`!
            if self._cpu._multi is not None:
                sub_mat = self._cpu if row_sel is None else self._cpu[row_sel]
                for part, out_pos in sub_mat._iter_partitions():
                    part_dev = DeviceSSCMMatrix(part, _dev_store=ds)
                    part_dense = part_dev.read_dense(
                        rows=None, cols=col_sel, dtype=kern_dt, stream=stream, check_errors=check_errors
                    )
                    pos_d = self.backend.asarray(out_pos, dtype=np.int64)
                    out[pos_d] = part_dense
                return _cast_dev(out)

            # Single-pipeline fast path
            base = self._cpu
            if base._row_idx is None and row_sel is None:
                rows_d = None
                pipe_row_sel = None
            elif base._row_idx is None:
                assert row_sel is not None
                rows_d = self.backend.asarray(row_sel, dtype=np.int32)
                # Keep full-matrix row vectors on GPU without per-batch gather (`per_slot_row = False`)!
                pipe_row_sel = None
            else:
                eff_store_rows = base._row_idx if row_sel is None else base._row_idx[row_sel]
                rows_d = self.backend.asarray(eff_store_rows, dtype=np.int32)
                pipe_row_sel = np.arange(nslot, dtype=np.int64) if row_sel is None else row_sel

            cmap, pipe_d, keepalive, _ = self._get_or_build_col_pipe(
                base,
                col_sel,
                pipe_row_sel,
                force_f64_vt=tgt_dt == np.dtype("float64") and base.dtype == np.dtype("float64"),
            )
            est_nnz = ds.mean_nnz * (ncol / max(ds.n_cols, 1))
            nw, split = _choose_warps_and_split(nslot, est_nnz)
            sfx = "f64" if use_f64 else "f32"
            kname = f"sscm_dense_{nw}w_{sfx}"

            self.backend.launch(
                kname,
                (nslot, split),
                nw * self.backend.warp_size,
                (
                    ds.W,
                    ds.nwords,
                    ds.rg_base,
                    ds.rec_off,
                    ds.stored_of_row,
                    ds.wm_arr,
                    ds.wl_arr,
                    ds.tile_col_cuts,
                    ds.n_rows,
                    ds.n_tile_cols,
                    ds.ndense,
                    ds.RG,
                    rows_d,
                    nslot,
                    cmap.colmap,
                    cmap.tile_col_keep,
                    cmap.dup_ptr,
                    cmap.dup_cols,
                    pipe_d,
                    out,
                    ncol,
                    err_d,
                ),
                stream=stream,
            )
            _ = keepalive

            # Layer-2 structured offset epilogue (`LowRankOffset` / `GroupOffset`)
            if base._pipe.offset is not None:
                _apply_offset_to_dense(self.backend, out, base._pipe.offset, row_sel, col_sel, stream=stream)

            if err_d is not None:
                err_val = int(self.backend.to_numpy(err_d)[0])
                raise_if_kernel_error(err_val)

            return _cast_dev(out)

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
            raise ValueError("read_csr requires an un-transposed observation-major matrix")

        row_sel = self._normalize_row_sel(rows)
        col_sel = self._normalize_col_sel(cols)
        R_full, C_full = self.shape
        nslot = R_full if row_sel is None else len(row_sel)
        ncol = C_full if col_sel is None else len(col_sel)

        tgt_dt = np.dtype(self.dtype if dtype is None else dtype)
        use_f64 = tgt_dt == np.dtype("float64") or (tgt_dt.kind in ("i", "u") and tgt_dt.itemsize >= 4)
        kern_dt = np.float64 if use_f64 else np.float32

        def _cast_dev(arr: Any) -> Any:
            if tgt_dt == kern_dt:
                return arr
            if tgt_dt == np.dtype("uint64"):
                xp_loc = self.backend.xp
                neg_u = xp_loc.minimum(arr, 0).astype(np.int64).astype(np.uint64)
                pos_u = xp_loc.maximum(arr, 0).astype(np.uint64)
                return xp_loc.where(arr < 0, neg_u, pos_u)
            if tgt_dt.kind == "u":
                return arr.astype(np.int64).astype(tgt_dt)
            return arr.astype(tgt_dt)
        xp = self.backend.xp

        with self.backend.stream_context(stream):
            if nslot == 0 or ncol == 0:
                ip = self.backend.zeros(nslot + 1, dtype=np.int64)
                ix = self.backend.empty(0, dtype=np.int32)
                iv = self.backend.empty(0, dtype=tgt_dt)
                return ip, ix, iv

            if self._cpu._multi is not None:
                # Multi-formula CSR: materialize via CPU bounded CSR view & upload cleanly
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
            err_d = self.backend.zeros(1, dtype=np.int32) if check_errors else None

            if base._row_idx is None and row_sel is None:
                rows_d = None
                pipe_row_sel = None
            elif base._row_idx is None:
                assert row_sel is not None
                rows_d = self.backend.asarray(row_sel, dtype=np.int32)
                pipe_row_sel = None
            else:
                eff_store_rows = base._row_idx if row_sel is None else base._row_idx[row_sel]
                rows_d = self.backend.asarray(eff_store_rows, dtype=np.int32)
                pipe_row_sel = np.arange(nslot, dtype=np.int64) if row_sel is None else row_sel

            pipe_for_cols = base._pipe if col_sel is None else base._pipe.slice_pipeline(None, col_sel)
            cmap, pipe_d, keepalive, nz_only = self._get_or_build_col_pipe(
                base,
                col_sel,
                pipe_row_sel,
                force_f64_vt=tgt_dt == np.dtype("float64") and base.dtype == np.dtype("float64"),
            )

            full_unfiltered = base._col_idx is None and col_sel is None and not nz_only
            _ = pipe_for_cols

            if full_unfiltered:
                # Exact O(1) per-cell nnz via multi-CTA GPU prefix sum (`xp.cumsum` — zero `grid=(1,)` bottleneck!)
                out_indptr = self.backend.zeros(nslot + 1, dtype=np.int64)
                cnnz_sub = ds.cell_nnz if rows_d is None else ds.cell_nnz[rows_d]
                xp.cumsum(cnnz_sub.astype(np.int64), out=out_indptr[1:])
                tot_nnz = int(self.backend.to_numpy(out_indptr[-1]))
                out_idx = self.backend.empty(max(tot_nnz, 1), dtype=np.int32)
                out_val = self.backend.empty(max(tot_nnz, 1), dtype=kern_dt)
                if tot_nnz > 0:
                    nw, split = _choose_warps_and_split(nslot, ds.mean_nnz)
                    sfx = "f64" if use_f64 else "f32"
                    self.backend.launch(
                        f"sscm_csr_{nw}w_{sfx}",
                        (nslot, split),
                        nw * self.backend.warp_size,
                        (
                            ds.W,
                            ds.nwords,
                            ds.rg_base,
                            ds.rec_off,
                            ds.stored_of_row,
                            ds.wm_arr,
                            ds.wl_arr,
                            ds.tile_col_cuts,
                            ds.n_rows,
                            ds.n_tile_cols,
                            ds.ndense,
                            ds.RG,
                            rows_d,
                            nslot,
                            ds.src_of_stored,
                            pipe_d,
                            out_indptr,
                            out_idx,
                            out_val,
                            err_d,
                        ),
                        stream=stream,
                    )
                out_idx = out_idx[:tot_nnz]
                out_val = out_val[:tot_nnz]
            else:
                # Column-subsetted or `OP_GT`-filtered CSR: 2-pass count + prefix sum + fill
                row_counts = self.backend.zeros(nslot, dtype=np.int64)
                self.backend.launch(
                    "sscm_csr_sub_count_4w",
                    (nslot,),
                    4 * self.backend.warp_size,
                    (
                        ds.W,
                        ds.nwords,
                        ds.rg_base,
                        ds.rec_off,
                        ds.stored_of_row,
                        ds.wm_arr,
                        ds.wl_arr,
                        ds.tile_col_cuts,
                        ds.n_rows,
                        ds.n_tile_cols,
                        ds.ndense,
                        ds.RG,
                        rows_d,
                        nslot,
                        cmap.colmap,
                        cmap.tile_col_keep,
                        cmap.dup_ptr,
                        cmap.dup_cols,
                        pipe_d,
                        int(nz_only),
                        row_counts,
                        err_d,
                    ),
                    stream=stream,
                )
                out_indptr = self.backend.zeros(nslot + 1, dtype=np.int64)
                xp.cumsum(row_counts, out=out_indptr[1:])
                tot_nnz = int(self.backend.to_numpy(out_indptr[-1]))
                out_idx = self.backend.empty(max(tot_nnz, 1), dtype=np.int32)
                out_val = self.backend.empty(max(tot_nnz, 1), dtype=kern_dt)
                if tot_nnz > 0:
                    sfx = "f64" if use_f64 else "f32"
                    self.backend.launch(
                        f"sscm_csr_sub_fill_4w_{sfx}",
                        (nslot,),
                        4 * self.backend.warp_size,
                        (
                            ds.W,
                            ds.nwords,
                            ds.rg_base,
                            ds.rec_off,
                            ds.stored_of_row,
                            ds.wm_arr,
                            ds.wl_arr,
                            ds.tile_col_cuts,
                            ds.n_rows,
                            ds.n_tile_cols,
                            ds.ndense,
                            ds.RG,
                            rows_d,
                            nslot,
                            cmap.colmap,
                            cmap.tile_col_keep,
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
                out_idx = out_idx[:tot_nnz]
                out_val = out_val[:tot_nnz]

            _ = keepalive
            if err_d is not None:
                raise_if_kernel_error(int(self.backend.to_numpy(err_d)[0]))

            val_cast = _cast_dev(out_val)
            if sort_indices and tot_nnz > 0:
                if self.backend.is_gpu:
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

    def read_tokens(
        self,
        rows: Any = None,
        *,
        max_tokens: int | None = None,
        stream: Any = None,
        check_errors: bool = True,
    ) -> tuple[Any, Any, Any]:
        """Decode `rows` into jagged padded `(gene_ids, values, lengths)` token tensors (`T4_tok`).

        Padding entries have `gene_ids == -1` and `values == 0.0f`.
        """
        if self.has_offset:
            raise ValueError("read_tokens requires a sparse matrix without dense Offset.")
        if self._cpu._T or self._cpu._col_idx is not None or self._cpu._multi is not None:
            # Compact column-sliced / multi-formula view or fallback cleanly
            if self._cpu._T:
                raise ValueError("read_tokens requires an un-transposed observation-major matrix")
            comp = self._cpu.copy()
            return DeviceSSCMMatrix(comp, backend=self.backend).read_tokens(
                rows=rows, max_tokens=max_tokens, stream=stream, check_errors=check_errors
            )

        row_sel = self._normalize_row_sel(rows)
        nslot = self.shape[0] if row_sel is None else len(row_sel)
        ds = self._dev_store
        cap = int(ds.max_cell_nnz if max_tokens is None else max(1, int(max_tokens)))
        cap = max(cap, 1)

        with self.backend.stream_context(stream):
            if nslot == 0:
                return (
                    self.backend.empty((0, 0), dtype=np.int32),
                    self.backend.empty((0, 0), dtype=np.float32),
                    self.backend.empty(0, dtype=np.int32),
                )

            base = self._cpu
            if base._row_idx is None and row_sel is None:
                rows_d = None
                pipe_row_sel = None
            elif base._row_idx is None:
                assert row_sel is not None
                rows_d = self.backend.asarray(row_sel, dtype=np.int32)
                pipe_row_sel = None
            else:
                eff_store_rows = base._row_idx if row_sel is None else base._row_idx[row_sel]
                rows_d = self.backend.asarray(eff_store_rows, dtype=np.int32)
                pipe_row_sel = np.arange(nslot, dtype=np.int64) if row_sel is None else row_sel

            err_d = self.backend.zeros(1, dtype=np.int32) if check_errors else None
            if max_tokens is not None:
                width = int(max_tokens)
            else:
                d_max_tok = self.backend.zeros(1, dtype=np.int32)
                grid_mt = min(1024, max(1, (nslot + 255) // 256))
                self.backend.launch(
                    "sscm_max_tok",
                    (grid_mt,),
                    256,
                    (ds.cell_nnz, ds.n_rows, rows_d, nslot, cap, d_max_tok, err_d),
                    stream=stream,
                )
                width = max(1, int(self.backend.to_numpy(d_max_tok)[0]))
            if width <= 0:
                return (
                    self.backend.empty((nslot, 0), dtype=np.int32),
                    self.backend.empty((nslot, 0), dtype=np.float32),
                    self.backend.zeros(nslot, dtype=np.int32),
                )
            d_width = self.backend.asarray(np.array([width], dtype=np.int32))
            tok_ids = self.backend.empty((nslot, width), dtype=np.int32)
            tok_vals = self.backend.empty((nslot, width), dtype=np.float32)
            lengths = self.backend.empty(nslot, dtype=np.int32)

            _, pipe_d, keepalive, nz_only_tok = self._get_or_build_col_pipe(
                base,
                None,
                pipe_row_sel,
                force_f64_vt=False,
            )
            if nz_only_tok:
                ip_c, idx_c, dat_c = self.read_csr(rows=rows, sort_indices=True, stream=stream, check_errors=check_errors)
                ip_h = self.backend.to_numpy(ip_c)
                idx_h = self.backend.to_numpy(idx_c).astype(np.int32, copy=False)
                dat_h = self.backend.to_numpy(dat_c).astype(np.float32, copy=False)
                raw_l = ip_h[1:] - ip_h[:-1]
                eff_w = max(1, int(raw_l.max(initial=0))) if max_tokens is None else max(0, int(max_tokens))
                if eff_w == 0:
                    return (
                        self.backend.empty((nslot, 0), dtype=np.int32),
                        self.backend.empty((nslot, 0), dtype=np.float32),
                        self.backend.zeros(nslot, dtype=np.int32),
                    )
                t_ids_h = np.full((nslot, eff_w), -1, dtype=np.int32)
                t_vals_h = np.zeros((nslot, eff_w), dtype=np.float32)
                lens_h = np.minimum(raw_l, eff_w).astype(np.int32)
                for bi in range(nslot):
                    L = int(lens_h[bi])
                    if L > 0:
                        s0 = int(ip_h[bi])
                        t_ids_h[bi, :L] = idx_h[s0 : s0 + L]
                        t_vals_h[bi, :L] = dat_h[s0 : s0 + L]
                return self.backend.asarray(t_ids_h), self.backend.asarray(t_vals_h), self.backend.asarray(lens_h)
            nw, split = _choose_warps_and_split(nslot, ds.mean_nnz)
            self.backend.launch(
                f"sscm_tok_{nw}w_f32",
                (nslot, split),
                nw * self.backend.warp_size,
                (
                    ds.W,
                    ds.nwords,
                    ds.rg_base,
                    ds.rec_off,
                    ds.stored_of_row,
                    ds.wm_arr,
                    ds.wl_arr,
                    ds.tile_col_cuts,
                    ds.n_rows,
                    ds.n_tile_cols,
                    ds.ndense,
                    ds.RG,
                    rows_d,
                    nslot,
                    ds.src_of_stored,
                    pipe_d,
                    d_width,
                    tok_ids,
                    tok_vals,
                    lengths,
                    err_d,
                ),
                stream=stream,
            )
            _ = keepalive
            if err_d is not None:
                raise_if_kernel_error(int(self.backend.to_numpy(err_d)[0]))
            return tok_ids, tok_vals, lengths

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

    def to_torch(self) -> Any:
        """Materialize dense tensor as a zero-copy `torch.Tensor` via DLPack."""
        import torch

        arr = self.toarray()
        if self.backend.is_gpu:
            return torch.from_dlpack(arr)
        return torch.from_numpy(np.asarray(arr))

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
        z_pipe = (
            TransformPipeline(sub._pipe.ops, sub._pipe.r_post, sub._pipe.c_post, None, sub._pipe.dtype)
            ._materialize_quantization(max_value=int(sub._store.max_value))
            .with_dtype(np.dtype("float64"), max_value=int(sub._store.max_value))
        )
        pipe_d, keepalive, nz_only = _prepare_pipe_struct(
            self.backend, z_pipe, ds.src_of_stored_h, cmap, pipe_row_sel, force_f64_vt=True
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
                ds.tile_col_cuts,
                ds.n_rows,
                ds.n_tile_cols,
                ds.ndense,
                ds.RG,
                rows_d,
                nr,
                cmap.colmap,
                cmap.tile_col_keep,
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
        z_pipe = (
            TransformPipeline(sub._pipe.ops, sub._pipe.r_post, sub._pipe.c_post, None, sub._pipe.dtype)
            ._materialize_quantization(max_value=int(sub._store.max_value))
            .with_dtype(np.dtype(dt), max_value=int(sub._store.max_value))
        )
        pipe_d, keepalive, _ = _prepare_pipe_struct(
            self.backend, z_pipe, ds.src_of_stored_h, cmap, pipe_row_sel, force_f64_vt=use_f64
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
                ds.tile_col_cuts,
                ds.n_rows,
                ds.n_tile_cols,
                ds.ndense,
                ds.RG,
                rows_d,
                nr,
                cmap.colmap,
                cmap.tile_col_keep,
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
        z_pipe = (
            TransformPipeline(sub._pipe.ops, sub._pipe.r_post, sub._pipe.c_post, None, sub._pipe.dtype)
            ._materialize_quantization(max_value=int(sub._store.max_value))
            .with_dtype(np.dtype("float64"), max_value=int(sub._store.max_value))
        )
        pipe_d, keepalive, _ = _prepare_pipe_struct(
            self.backend, z_pipe, ds.src_of_stored_h, cmap, pipe_row_sel, force_f64_vt=True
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
                ds.tile_col_cuts,
                ds.n_rows,
                ds.n_tile_cols,
                ds.ndense,
                ds.RG,
                rows_d,
                nr,
                cmap.colmap,
                cmap.tile_col_keep,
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

    def sum(self, axis: int | None = None, dtype: Any = None, keepdims: bool = False) -> Any:
        xp = self.backend.xp
        R, C = self.shape
        base = self._cpu._base_matrix()
        tgt_dt = np.dtype(dtype) if dtype is not None else self._cpu._default_sum_dtype()

        if axis is None:
            r_s = self.sum(axis=1, dtype=np.float64)
            tot = r_s.sum().astype(tgt_dt)
            return tot.reshape((1, 1)) if keepdims else tot

        ax = axis if axis >= 0 else axis + 2
        if ax not in (0, 1):
            raise ValueError(f"axis must be 0, 1, or None, got {axis}")
        base_ax = (1 - ax) if self._cpu._T else ax

        if base_ax == 1:
            acc = self.backend.zeros(base._base_rows, dtype=np.float64)
            for sub, out_r in base._iter_partitions():
                rs, _, _, _, _, _ = self._layer1_reduce_single(sub, want_row=True, want_col=False)
                if sub._pipe.offset is not None:
                    rs = rs + self.backend.asarray(sub._pipe.offset.row_sums(), dtype=np.float64)
                acc[self.backend.asarray(out_r, dtype=np.int64)] = rs
        else:
            acc = self.backend.zeros(base._base_cols, dtype=np.float64)
            for sub, _ in base._iter_partitions():
                _, _, _, cs, _, _ = self._layer1_reduce_single(sub, want_row=False, want_col=True)
                if sub._pipe.offset is not None:
                    cs = cs + self.backend.asarray(sub._pipe.offset.col_sums(), dtype=np.float64)
                acc = acc + cs

        res = acc.astype(tgt_dt, copy=False)
        if keepdims:
            return res.reshape((1, C) if ax == 0 else (R, 1))
        return res

    def mean(self, axis: int | None = None, dtype: Any = None, keepdims: bool = False) -> Any:
        R, C = self.shape
        default_dt = np.dtype("float32") if self.dtype == np.dtype("float32") else np.dtype("float64")
        tgt_dt = np.dtype(dtype) if dtype is not None else default_dt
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
        """Exact `float64` `(mean, var)` on GPU in 1 pass, including `Offset` cross-terms."""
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

        base = self._cpu._base_matrix()
        base_ax = (1 - ax) if self._cpu._T else ax

        if base_ax == 0:
            s1 = self.backend.zeros(base._base_cols, dtype=np.float64)
            s2 = self.backend.zeros(base._base_cols, dtype=np.float64)
            for sub, _ in base._iter_partitions():
                _, _, _, cs, css, _ = self._layer1_reduce_single(sub, want_row=False, want_col=True)
                if sub._pipe.offset is not None:
                    off = sub._pipe.offset
                    cs = cs + self.backend.asarray(off.col_sums(), dtype=np.float64)
                    z_only = SSCMMatrix._from_parts(
                        sub._store,
                        TransformPipeline(sub._pipe.ops, sub._pipe.r_post, sub._pipe.c_post, None, np.dtype("float64")),
                        row_idx=sub._row_idx,
                        col_idx=sub._col_idx,
                    )

                    def _rmat_h(u_h: np.ndarray, *, _sub=sub) -> np.ndarray:
                        return self.backend.to_numpy(self._rspmm_layer1_single(_sub, u_h))

                    def _grp_h(gid: np.ndarray, B: int, rs_h: np.ndarray | None, *, _z=z_only) -> np.ndarray:
                        return self._cpu._layer1_group_col_sums(_z, gid, B, rs_h)

                    o2, cross = off.col_sumsq_and_cross(_rmat_h, _grp_h)
                    css = css + self.backend.asarray(o2 + 2.0 * cross, dtype=np.float64)
                s1 = s1 + cs
                s2 = s2 + css
        else:
            s1 = self.backend.zeros(base._base_rows, dtype=np.float64)
            s2 = self.backend.zeros(base._base_rows, dtype=np.float64)
            for sub, out_r in base._iter_partitions():
                rs, rss, _, _, _, _ = self._layer1_reduce_single(sub, want_row=True, want_col=False)
                if sub._pipe.offset is not None:
                    off = sub._pipe.offset
                    rs = rs + self.backend.asarray(off.row_sums(), dtype=np.float64)

                    def _mat_h(v_h: np.ndarray, *, _sub=sub) -> np.ndarray:
                        return self.backend.to_numpy(self._spmm_layer1_single(_sub, v_h, force_f64=True))

                    o2, cross = off.row_sumsq_and_cross(_mat_h)
                    rss = rss + self.backend.asarray(o2 + 2.0 * cross, dtype=np.float64)
                idx_d = self.backend.asarray(out_r, dtype=np.int64)
                s1[idx_d] = rs
                s2[idx_d] = rss

        mean = s1 / denom_n
        dof = denom_n - float(correction)
        if dof <= 0.0:
            var = self.backend.asarray(np.full(out_len, np.nan, dtype=np.float64))
        else:
            var = xp.maximum(s2 - s1 * mean, 0.0) / dof
        return mean, var

    def var(self, axis: int | None = None, ddof: int | float = 0, keepdims: bool = False) -> Any:
        if axis is None:
            R, C = self.shape
            n_tot = R * C
            dof = n_tot - float(ddof)
            if n_tot == 0 or dof <= 0:
                val = self.backend.asarray(np.nan)
                return val.reshape((1, 1)) if keepdims else val
            mr, vr = self.mean_var(axis=1, correction=0)
            s1 = mr.sum() * C
            s2 = (vr + mr * mr).sum() * C
            m_all = s1 / n_tot
            val = self.backend.xp.maximum(s2 - s1 * m_all, 0.0) / dof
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

        base = self._cpu._base_matrix()
        if not self._cpu._T:
            y = self.backend.zeros((R, K), dtype=np.float64)
            for sub, out_r in base._iter_partitions():
                part_y = self._spmm_layer1_single(sub, rhs_2d, force_f64=True)
                if sub._pipe.offset is not None:
                    rhs_h = self.backend.to_numpy(rhs_2d).astype(np.float64, copy=False)
                    off_y = sub._pipe.offset.matmat(rhs_h)
                    part_y = part_y + self.backend.asarray(off_y, dtype=np.float64)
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


def decode_packed_batch(
    backend: CupyBackend | EmuBackend,
    *,
    W_batch: Any,
    nwords: int,
    rbo_batch: Any,
    cell_nnz_batch: Any | None,
    wm_arr: Any,
    wl_arr: Any,
    tile_col_cuts: Any,
    src_of_stored: Any,
    src_of_stored_h: np.ndarray,
    tile_col_cuts_h: np.ndarray,
    G: int,
    n_tile_cols: int,
    ndense: int,
    nslot: int,
    mode: str,
    pipe: TransformPipeline,
    batch_rows_h: np.ndarray,
    cols_h: np.ndarray | None = None,
    max_tokens: int | None = None,
    dtype: Any = None,
    stream: Any = None,
    check_errors: bool = False,
) -> Any:
    """Decode a mini-batch of `nslot` packed compressed cell records (`rg_base = None`, `rec_off = rbo_batch`)
    directly into GPU tensors (`mode='dense' | 'csr' | 'tokens'`).

    Used by `sscm.torch.SSCMDataLoader(residence='stream')` for zero-host-decode pinned-memory H2D streaming!
    """
    with backend.stream_context(stream):
        cmap = _build_col_mapping(
            backend, src_of_stored_h, tile_col_cuts_h, G, n_tile_cols, cols_h, src_of_stored_dev=src_of_stored
        )
        pipe_cols = pipe if cols_h is None else pipe.slice_pipeline(None, cols_h)
        tgt_dt = np.dtype(pipe_cols.dtype if dtype is None else dtype)
        use_f64 = tgt_dt == np.dtype("float64")
        kern_dt = np.float64 if use_f64 else np.float32
        err_d = backend.zeros(1, dtype=np.int32) if check_errors else None

        pipe_d, keepalive, nz_only = _prepare_pipe_struct(
            backend, pipe_cols, src_of_stored_h, cmap, batch_rows_h, force_f64_vt=use_f64 and pipe.dtype == np.dtype("float64")
        )

        if mode == "dense":
            ncol = cmap.ncol
            out = backend.zeros((nslot, ncol), dtype=kern_dt)
            if nslot > 0 and ncol > 0:
                nw = 4
                sfx = "f64" if use_f64 else "f32"
                backend.launch(
                    f"sscm_dense_{nw}w_{sfx}",
                    (nslot, 1),
                    nw * backend.warp_size,
                    (
                        W_batch,
                        nwords,
                        None,
                        rbo_batch,
                        None,
                        wm_arr,
                        wl_arr,
                        tile_col_cuts,
                        nslot,
                        n_tile_cols,
                        ndense,
                        max(nslot, 1),
                        None,
                        nslot,
                        cmap.colmap,
                        cmap.tile_col_keep,
                        cmap.dup_ptr,
                        cmap.dup_cols,
                        pipe_d,
                        out,
                        ncol,
                        err_d,
                    ),
                    stream=stream,
                )
                if pipe.offset is not None:
                    _apply_offset_to_dense(backend, out, pipe.offset, batch_rows_h, cols_h, stream=stream)
            _ = keepalive
            if err_d is not None:
                raise_if_kernel_error(int(backend.to_numpy(err_d)[0]))
            return out if tgt_dt == kern_dt else out.astype(tgt_dt)

        if mode == "csr":
            if pipe.offset is not None:
                raise ValueError("CSR mode does not support dense additive Offsets")
            xp = backend.xp
            if cols_h is None and not any(op.code == OP_GT for op in pipe_cols.ops):
                assert cell_nnz_batch is not None
                out_ip = backend.zeros(nslot + 1, dtype=np.int64)
                xp.cumsum(cell_nnz_batch.astype(np.int64), out=out_ip[1:])
                tot_nnz = int(backend.to_numpy(out_ip[-1]))
                out_ix = backend.empty(max(tot_nnz, 1), dtype=np.int32)
                out_iv = backend.empty(max(tot_nnz, 1), dtype=kern_dt)
                if tot_nnz > 0:
                    sfx = "f64" if use_f64 else "f32"
                    backend.launch(
                        f"sscm_csr_4w_{sfx}",
                        (nslot, 1),
                        4 * backend.warp_size,
                        (
                            W_batch,
                            nwords,
                            None,
                            rbo_batch,
                            None,
                            wm_arr,
                            wl_arr,
                            tile_col_cuts,
                            nslot,
                            n_tile_cols,
                            ndense,
                            max(nslot, 1),
                            None,
                            nslot,
                            src_of_stored,
                            pipe_d,
                            out_ip,
                            out_ix,
                            out_iv,
                            err_d,
                        ),
                        stream=stream,
                    )
                _ = keepalive
                if err_d is not None:
                    raise_if_kernel_error(int(backend.to_numpy(err_d)[0]))
                return out_ip, out_ix[:tot_nnz], (out_iv[:tot_nnz] if tgt_dt == kern_dt else out_iv[:tot_nnz].astype(tgt_dt))

            row_counts = backend.zeros(nslot, dtype=np.int64)
            backend.launch(
                "sscm_csr_sub_count_4w",
                (nslot,),
                4 * backend.warp_size,
                (
                    W_batch,
                    nwords,
                    None,
                    rbo_batch,
                    None,
                    wm_arr,
                    wl_arr,
                    tile_col_cuts,
                    nslot,
                    n_tile_cols,
                    ndense,
                    max(nslot, 1),
                    None,
                    nslot,
                    cmap.colmap,
                    cmap.tile_col_keep,
                    cmap.dup_ptr,
                    cmap.dup_cols,
                    pipe_d,
                    int(nz_only),
                    row_counts,
                    err_d,
                ),
                stream=stream,
            )
            out_ip = backend.zeros(nslot + 1, dtype=np.int64)
            xp.cumsum(row_counts, out=out_ip[1:])
            tot_nnz = int(backend.to_numpy(out_ip[-1]))
            out_ix = backend.empty(max(tot_nnz, 1), dtype=np.int32)
            out_iv = backend.empty(max(tot_nnz, 1), dtype=kern_dt)
            if tot_nnz > 0:
                sfx = "f64" if use_f64 else "f32"
                backend.launch(
                    f"sscm_csr_sub_fill_4w_{sfx}",
                    (nslot,),
                    4 * backend.warp_size,
                    (
                        W_batch,
                        nwords,
                        None,
                        rbo_batch,
                        None,
                        wm_arr,
                        wl_arr,
                        tile_col_cuts,
                        nslot,
                        n_tile_cols,
                        ndense,
                        max(nslot, 1),
                        None,
                        nslot,
                        cmap.colmap,
                        cmap.tile_col_keep,
                        cmap.dup_ptr,
                        cmap.dup_cols,
                        pipe_d,
                        int(nz_only),
                        out_ip,
                        out_ix,
                        out_iv,
                        err_d,
                    ),
                    stream=stream,
                )
            _ = keepalive
            if err_d is not None:
                raise_if_kernel_error(int(backend.to_numpy(err_d)[0]))
            return out_ip, out_ix[:tot_nnz], (out_iv[:tot_nnz] if tgt_dt == kern_dt else out_iv[:tot_nnz].astype(tgt_dt))

        if mode == "tokens":
            if pipe.offset is not None or cols_h is not None:
                raise ValueError("tokens mode requires full feature space without dense Offset")
            assert cell_nnz_batch is not None
            if max_tokens is not None:
                width = int(max_tokens)
            else:
                d_mt = backend.zeros(1, dtype=np.int32)
                grid_mt = min(1024, max(1, (nslot + 255) // 256))
                backend.launch(
                    "sscm_max_tok",
                    (grid_mt,),
                    256,
                    (cell_nnz_batch, nslot, None, nslot, max(G, 1), d_mt, err_d),
                    stream=stream,
                )
                width = max(1, int(backend.to_numpy(d_mt)[0]))
            d_width = backend.asarray(np.array([width], dtype=np.int32))
            tok_ids = backend.empty((nslot, width), dtype=np.int32)
            tok_vals = backend.empty((nslot, width), dtype=np.float32)
            lengths = backend.empty(nslot, dtype=np.int32)
            if nslot > 0 and width > 0:
                backend.launch(
                    "sscm_tok_4w_f32",
                    (nslot, 1),
                    4 * backend.warp_size,
                    (
                        W_batch,
                        nwords,
                        None,
                        rbo_batch,
                        None,
                        wm_arr,
                        wl_arr,
                        tile_col_cuts,
                        nslot,
                        n_tile_cols,
                        ndense,
                        max(nslot, 1),
                        None,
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
            _ = keepalive
            if err_d is not None:
                raise_if_kernel_error(int(backend.to_numpy(err_d)[0]))
            return tok_ids, tok_vals, lengths

        raise ValueError(f"Unknown decode mode {mode!r}")


_ = ctypes
