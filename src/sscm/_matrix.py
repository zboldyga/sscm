"""User-facing `SSCMMatrix` with canonicalizing 2-layer lazy count transforms and Scverse duck-typing.

Key guarantees:
- Strict non-negative integer count ingestion (`0 <= x <= 2^32 - 1`), raising `NonCountInputError`
  (a subclass of `SSCMError`, `TypeError`, and `ValueError`) on negative, fractional, or `NaN`/`Inf` inputs.
- Self-contained RAM ownership (`Store`) with zero assumptions about external HDF5/Zarr buffer lifetimes.
- `.copy()` compacts slice views `(row_idx, col_idx)` into a fresh self-owned `Store` without CSR materialization
  so dropping the parent matrix frees parent RAM immediately.
- Multi-section `vstack` coalesces shared-`phi_core` sections into 1 unified pipeline (`GroupOffset` deduplication)
  and groups genuinely distinct nonlinear formulas via C `bucket_rows_by_pipe`.
- Three distinct introspection surfaces: concise user `__repr__`, mathematically categorized
  `check_performance()`, and privacy-safe bug-report `diagnostics()`.
"""

from __future__ import annotations

from collections.abc import Callable, Iterable, Iterator, Sequence
import sys
from typing import Any, Literal
import warnings

import numpy as np
import scipy.sparse as sp

from . import _memory
from ._advisory import (
    PerformanceAdvisory,
    PerformanceReport,
    _build_diagnostics,
    _build_performance_report,
    _fmt_bytes,
)
from ._lib import M
from ._matrix_stats import SSCMStatsMixin
from ._matrix_ufunc import (
    SSCMUfuncMixin,
    _float_out_dtype,
    _MultiPipelineState,
    _promote_arith_dtype,
)
from ._plan import CodecPreset, _tile_height_shift_of, plan_layout, resolve_codec_preset
from ._store import Store
from ._threads import get_num_threads
from ._transforms import (
    OP_COLMUL,
    OP_GT,
    OP_ROWMUL,
    CompositeOffset,
    GroupOffset,
    LowRankOffset,
    NonzeroOp,
    OffsetTerm,
    TransformPipeline,
    _make_row_vec,
    _ro_f64,
    coalesce_stacked_pipelines,
    validate_view_dtype,
)
from ._types import TokenBatch
from ._writer import (
    compact_store_subset,
    concat_stores,
    encode_any,
    encode_csr_chunks,
)

_OUT_KIND: dict[np.dtype, int] = {
    np.dtype("float64"): M.OK_F64,
    np.dtype("float32"): M.OK_F32,
    np.dtype("int64"): M.OK_I64,
    np.dtype("uint64"): M.OK_U64,
    np.dtype("int32"): M.OK_I32,
    np.dtype("uint32"): M.OK_U32,
    np.dtype("bool"): M.OK_BOOL,
}

_DTYPE_SPEC_NAMES: frozenset[str] = frozenset(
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

_DEVICE_DTYPE_TYPE_ERR = (
    "SSCMMatrix.to() expects a device ('cpu', 'cuda', 'cuda:0', 'emu'); use .astype(dtype) to cast dtype"
)

_CSR_PROBE = sp.csr_matrix(
    (np.empty(0, dtype=np.float32), np.empty(0, dtype=np.int32), np.zeros(1, dtype=np.int32)),
    shape=(0, 0),
)
_FAST_CSR_OK = (
    hasattr(_CSR_PROBE, "_shape")
    and set(_CSR_PROBE.__dict__.keys())
    <= {"_shape", "maxprint", "indices", "indptr", "data", "_has_sorted_indices", "_has_canonical_format"}
)
_CSR_MAXPRINT = getattr(_CSR_PROBE, "maxprint", 50)


def _make_canonical_csr(
    data: np.ndarray, indices: np.ndarray, indptr: np.ndarray, shape: tuple[int, int]
) -> sp.csr_matrix:
    if _FAST_CSR_OK:
        m = sp.csr_matrix.__new__(sp.csr_matrix)
        m._shape = shape
        m.maxprint = _CSR_MAXPRINT
        m.data = data
        m.indices = indices
        m.indptr = indptr
        m._has_sorted_indices = True
        m._has_canonical_format = True
        return m
    return sp.csr_matrix((data, indices, indptr), shape=shape)


def _count_view_dtype(dtype: Any) -> np.dtype:
    return validate_view_dtype(dtype, default=np.dtype("uint32"))


def _is_int_scalar(x: Any) -> bool:
    return isinstance(x, (int, np.integer)) and not isinstance(x, (bool, np.bool_))


_ANNDATA_HOOK_DONE = False


def _maybe_register_anndata() -> None:
    global _ANNDATA_HOOK_DONE
    if _ANNDATA_HOOK_DONE or "anndata" not in sys.modules:
        return
    _ANNDATA_HOOK_DONE = True
    from ._io import _ensure_anndata_support

    _ensure_anndata_support()


def _validate_shape_arg(shape: Any) -> tuple[int, int]:
    if not isinstance(shape, (tuple, list)) or len(shape) != 2:
        raise ValueError(f"shape must be a 2-tuple of non-negative integers, got {shape!r}")
    if not (_is_int_scalar(shape[0]) and _is_int_scalar(shape[1])):
        raise TypeError(f"shape entries must be integers, got {shape!r}")
    r, c = int(shape[0]), int(shape[1])
    if r < 0 or c < 0:
        raise ValueError(f"shape entries must be non-negative, got {(r, c)}")
    return (r, c)


def _parse_device_specifier(device: Any, *, allow_cpu: bool) -> tuple[str, int]:
    """Validate `device` for `to`, `to_device`, and `to_gpu`, returning `(backend_kind, device_id)`."""
    if isinstance(device, (np.dtype, type)):
        raise TypeError(_DEVICE_DTYPE_TYPE_ERR)
    cls_t = type(device)
    if cls_t.__module__.startswith("torch") and cls_t.__name__ == "dtype":
        raise TypeError(_DEVICE_DTYPE_TYPE_ERR)
    if isinstance(device, (bool, np.bool_)):
        raise ValueError(f"Invalid boolean device specifier {device!r}")

    if isinstance(device, (int, np.integer)):
        idx = int(device)
        if idx < 0:
            raise ValueError(f"Device index must be >= 0, got {idx}")
        return ("cupy", idx)

    if not isinstance(device, str) and hasattr(device, "type"):
        dev_type = getattr(device, "type", None)
        if not isinstance(dev_type, str):
            raise ValueError(f"Invalid device object {device!r}")
        dev_idx = getattr(device, "index", None)
        if dev_idx is not None:
            if not _is_int_scalar(dev_idx) or int(dev_idx) < 0:
                raise ValueError(f"Invalid device index {dev_idx!r} in {device!r}")
            spec = f"{dev_type.strip().lower()}:{int(dev_idx)}"
        else:
            spec = dev_type.strip().lower()
    elif isinstance(device, str):
        spec = device.strip().lower()
    else:
        raise ValueError(f"Unsupported device specifier {device!r}")

    if spec in _DTYPE_SPEC_NAMES:
        raise TypeError(_DEVICE_DTYPE_TYPE_ERR)

    if spec == "cpu":
        if allow_cpu:
            return ("cpu", 0)
        raise ValueError("to_gpu() requires a GPU or emulator device, got 'cpu'; use .to('cpu') instead")
    if spec in ("emu", "emu32"):
        return ("emu32", 0)
    if spec == "emu64":
        return ("emu64", 0)
    if spec in ("cuda", "gpu", "hip"):
        return ("cupy", 0)
    if ":" in spec:
        prefix, rest = spec.split(":", 1)
        if prefix in ("cuda", "gpu", "hip") and rest.isascii() and rest.isdigit():
            return ("cupy", int(rest))
    raise ValueError(
        f"Unsupported device specifier {device!r}; expected 'cpu', 'cuda', 'cuda:<id>', 'gpu', 'hip', 'emu', or 'emu64'"
    )


def _normalize_1d_indexer(idx, axis_len: int) -> np.ndarray | None:
    """Convert slice / bool mask / int sequence into `int64` 1D index array, or `None` if identity `:`."""
    if isinstance(idx, (bool, np.bool_)):
        raise IndexError("Boolean scalar indexing is not supported; pass a 1D boolean mask, slice, or integer indices")

    if isinstance(idx, slice):
        start, stop, step = idx.indices(axis_len)
        if start == 0 and stop == axis_len and step == 1:
            return None
        out = np.arange(start, stop, step, dtype=np.int64)
        out.setflags(write=False)
        return out

    if isinstance(idx, (list, tuple)) and len(idx) == 0:
        out = np.empty(0, dtype=np.int64)
        out.setflags(write=False)
        return None if axis_len == 0 else out

    if type(idx) is np.ndarray and idx.ndim == 1 and idx.dtype == np.int64 and idx.flags.c_contiguous:
        n = idx.shape[0]
        if n == 0:
            if axis_len == 0:
                return None
            if not idx.flags.writeable:
                return idx
            out = idx.copy()
            out.setflags(write=False)
            return out
        mn = int(idx.min())
        mx = int(idx.max())
        if 0 <= mn and mx < axis_len:
            if n == axis_len and np.array_equal(idx, np.arange(axis_len, dtype=np.int64)):
                return None
            if not idx.flags.writeable:
                return idx
            out = idx.copy()
            out.setflags(write=False)
            return out

    arr = np.asarray(idx)
    if arr.dtype == np.bool_:
        if arr.ndim != 1 or len(arr) != axis_len:
            raise IndexError(
                f"Boolean index has shape {arr.shape}; expected 1D mask of length {axis_len}"
            )
        res = np.flatnonzero(arr).astype(np.int64, copy=False)
        if len(res) == axis_len:
            return None
        out = np.ascontiguousarray(res, dtype=np.int64)
        out.setflags(write=False)
        return out

    if arr.dtype.kind not in ("i", "u"):
        raise IndexError(f"Unsupported index dtype {arr.dtype!r}; expected integer, slice, or boolean mask")

    flat = np.asarray(arr, dtype=np.int64)
    if flat.ndim != 1:
        raise IndexError(f"Index array must be 1D, got shape {flat.shape}")
    if len(flat) > 0:
        mn = int(flat.min())
        mx = int(flat.max())
        if mn < 0:
            if mn < -axis_len or mx >= axis_len:
                raise IndexError(f"Index out of bounds for axis with size {axis_len}")
            flat = flat.copy()
            flat[flat < 0] += axis_len
        elif mx >= axis_len:
            raise IndexError(f"Index out of bounds for axis with size {axis_len}")
    if len(flat) == axis_len and np.array_equal(flat, np.arange(axis_len, dtype=np.int64)):
        return None
    out = np.ascontiguousarray(flat, dtype=np.int64)
    if out is idx or out is arr:
        out = out.copy()
    out.setflags(write=False)
    return out


def _normalize_1d_indexer_with_slice(
    idx: Any, axis_len: int
) -> tuple[np.ndarray | None, np.ndarray | slice | None]:
    """Return `(store_idx_i64, pipe_idx)` preserving step-1 `slice(start, stop, 1)` for zero-copy pipeline slicing."""
    if isinstance(idx, slice):
        start, stop, step = idx.indices(axis_len)
        if step == 1:
            if start == 0 and stop == axis_len:
                return None, None
            hi = max(start, stop)
            out = np.arange(start, hi, dtype=np.int64)
            out.setflags(write=False)
            return out, slice(start, hi, 1)
    norm = _normalize_1d_indexer(idx, axis_len)
    return norm, norm


def _grid_grouped_col_slabs(
    X: SSCMMatrix,
    b_max: int,
    *,
    max_slab_nnz: int | None = None,
    hard_slab_nnz: int | None = None,
) -> list[tuple[np.ndarray, np.ndarray]]:
    """Partition `0..G-1` into slabs `(out_positions, col_selector)` aligned to SSCM Grid Columns."""
    G = X.shape[1]
    if X._T or X._multi is not None or G == 0:
        return [
            (np.arange(c0, min(c0 + b_max, G), dtype=np.int64), np.arange(c0, min(c0 + b_max, G), dtype=np.int64))
            for c0 in range(0, G, b_max)
        ]

    st = X._store
    cuts = st.col_cuts
    col_nnz_st = st.col_nnz_stored if st.col_nnz_exact else None
    row_frac = 1.0 if X._row_idx is None else min(1.0, len(X._row_idx) / max(st.n_rows, 1))

    tile_buckets: list[tuple[np.ndarray, int]] = []
    if X._col_idx is None:
        sos = st.src_of_stored
        for s in range(st.grid_cols):
            lo, hi = int(cuts[s]), int(cuts[s + 1])
            if lo >= hi:
                continue
            cols_s = np.ascontiguousarray(sos[lo:hi], dtype=np.int64)
            est_nnz = (
                int(col_nnz_st[lo:hi].sum() * row_frac)
                if col_nnz_st is not None
                else int(st.nnz * (hi - lo) * row_frac // max(st.n_cols, 1))
            )
            tile_buckets.append((cols_s, max(0, est_nnz)))
    else:
        cidx = X._col_idx
        sids = st.stored_of_src[cidx]
        cuts_arr = np.asarray(cuts, dtype=np.int32)
        tile_ids = np.searchsorted(cuts_arr[1:], sids, side="right")
        order = np.argsort(tile_ids, kind="mergesort")
        sorted_t = tile_ids[order]
        splits = np.flatnonzero(sorted_t[1:] != sorted_t[:-1]) + 1
        for bucket in np.split(order, splits):
            if len(bucket) == 0:
                continue
            pos = np.ascontiguousarray(bucket, dtype=np.int64)
            est_nnz = (
                int(col_nnz_st[sids[pos]].sum() * row_frac)
                if col_nnz_st is not None
                else int(st.nnz * len(pos) * row_frac // max(st.n_cols, 1))
            )
            tile_buckets.append((pos, max(0, est_nnz)))

    slabs: list[tuple[np.ndarray, np.ndarray]] = []
    cur_parts: list[np.ndarray] = []
    cur_cols = 0
    cur_nnz = 0

    def _flush() -> None:
        nonlocal cur_parts, cur_cols, cur_nnz
        if not cur_parts:
            return
        merged = cur_parts[0] if len(cur_parts) == 1 else np.concatenate(cur_parts)
        slabs.append((merged, merged))
        cur_parts = []
        cur_cols = 0
        cur_nnz = 0

    for arr, b_nnz in tile_buckets:
        eff_b = b_max
        if hard_slab_nnz is not None and b_nnz > hard_slab_nnz and len(arr) > 1:
            eff_b = max(1, min(b_max, int((len(arr) * hard_slab_nnz) // max(b_nnz, 1))))
        if len(arr) > eff_b:
            _flush()
            for p in range(0, len(arr), eff_b):
                sub = np.ascontiguousarray(arr[p : p + eff_b], dtype=np.int64)
                slabs.append((sub, sub))
            continue
        if cur_cols > 0 and (
            cur_cols + len(arr) > b_max
            or (max_slab_nnz is not None and cur_nnz + b_nnz > max_slab_nnz)
        ):
            _flush()
        cur_parts.append(arr)
        cur_cols += len(arr)
        cur_nnz += b_nnz
    _flush()
    return slabs


class SSCMMatrix(SSCMUfuncMixin, SSCMStatsMixin):
    """Succinct sparse counts with lazy two-layer transformations.

    New count matrices accept any numeric count input (`bool`, `int8..64`, `uint8..64`,
    `float16..64`) containing exact non-negative integers `<= 2^32 - 1` and always
    normalize raw counts to `uint32`. Supported view dtypes (`dtype=` and `.astype(...)`)
    are strictly `{uint32, bool, float32, float64}`.
    """

    __array_priority__ = 1000.0

    def __init__(
        self,
        data: Store | SSCMMatrix | sp.spmatrix | sp.sparray | np.ndarray | Sequence[Any],
        shape: tuple[int, int] | None = None,
        *,
        dtype: Any = None,
        copy: bool = False,
        codec_preset: CodecPreset | None = None,
        tile_height: int | None = None,
        row_order: np.ndarray | Sequence[int] | None = None,
        validate: bool = False,
    ) -> None:
        if codec_preset is not None:
            resolve_codec_preset(codec_preset)
        if tile_height is not None:
            _ = _tile_height_shift_of(tile_height)
        exp_shape = _validate_shape_arg(shape) if shape is not None else None

        # Support SciPy-style constructor tuples:
        # - `(M, N)` empty shape tuple
        # - `(vals, (rows, cols))` COO tuple (with optional `shape`)
        # - `(vals, indices, indptr)` CSR tuple (when `shape` is provided)
        if isinstance(data, tuple):
            if len(data) == 2 and _is_int_scalar(data[0]) and _is_int_scalar(data[1]) and exp_shape is None:
                r0, c0 = _validate_shape_arg(data)
                data = sp.csr_array((r0, c0), dtype=np.uint32)
            elif len(data) == 2 and isinstance(data[1], (tuple, list)) and len(data[1]) == 2:
                data = sp.coo_matrix(data, shape=exp_shape)
            elif len(data) == 3 and exp_shape is not None:
                data = sp.csr_matrix(data, shape=exp_shape)

        if isinstance(data, SSCMMatrix):
            if exp_shape is not None and data.shape != exp_shape:
                raise ValueError(f"shape={exp_shape} does not match SSCMMatrix shape {data.shape}")
            if row_order is not None:
                target_dt = data.dtype if dtype is None else _count_view_dtype(dtype)
                st_ro = encode_any(
                    data,
                    codec_preset=codec_preset,
                    tile_height=tile_height,
                    row_order=row_order,
                    validate=validate,
                )
                self._init_raw(st_ro, target_dt)
                return
            need_copy = (
                copy
                or codec_preset is not None
                or (tile_height is not None and data._store.tile_height != int(tile_height))
            )
            src = SSCMMatrix.copy(data, codec_preset=codec_preset, tile_height=tile_height) if need_copy else data
            if validate:
                src._store.validate()
            self._assign_from(src)
            if dtype is not None and np.dtype(dtype) != self.dtype:
                self._assign_from(self.astype(dtype))
            return

        target_dt = _count_view_dtype(dtype)
        if isinstance(data, Store):
            data._check_open()
            if exp_shape is not None and data.shape != exp_shape:
                raise ValueError(f"shape={exp_shape} does not match Store shape {data.shape}")
            if row_order is not None:
                st = encode_any(
                    data,
                    codec_preset=codec_preset,
                    tile_height=tile_height,
                    row_order=row_order,
                    validate=validate,
                )
            elif (
                copy
                or codec_preset is not None
                or (tile_height is not None and data.tile_height != int(tile_height))
            ):
                st = compact_store_subset(
                    data,
                    codec_preset=codec_preset,
                    tile_height=tile_height,
                    validate=validate,
                )
            else:
                if validate:
                    data.validate()
                st = data
            self._init_raw(st, target_dt)
            return

        if not sp.issparse(data):
            data = np.asarray(data)
        if exp_shape is not None and data.shape != exp_shape:
            raise ValueError(f"shape={exp_shape} does not match input shape {data.shape}")

        st = encode_any(
            data,
            codec_preset=codec_preset,
            tile_height=tile_height,
            row_order=row_order,
            validate=validate,
        )
        self._init_raw(st, target_dt)

    @classmethod
    def from_csr_chunks(
        cls,
        chunks: (
            Sequence[sp.spmatrix | sp.sparray]
            | Iterable[sp.spmatrix | sp.sparray]
            | Callable[[], Iterable[sp.spmatrix | sp.sparray]]
        ),
        n_cols: int | None = None,
        *,
        shape: tuple[int, int] | None = None,
        dtype: Any = None,
        codec_preset: CodecPreset = "balanced",
        tile_height: int | None = None,
        validate: bool = False,
    ) -> SSCMMatrix:
        """Stream an iterable or zero-arg callable of CSR row blocks directly into a compressed `SSCMMatrix`."""
        exp_shape = _validate_shape_arg(shape) if shape is not None else None
        if exp_shape is not None:
            if n_cols is not None and int(n_cols) != exp_shape[1]:
                raise ValueError(f"n_cols={n_cols} does not match shape[1]={exp_shape[1]}")
            n_cols = exp_shape[1]

        st = encode_csr_chunks(
            chunks,
            n_cols=n_cols,
            codec_preset=codec_preset,
            tile_height=tile_height,
            validate=validate,
        )
        if exp_shape is not None and st.shape != exp_shape:
            raise ValueError(f"Chunks produced shape {st.shape}, expected shape={exp_shape}")
        return cls(st, dtype=dtype)

    def _init_raw(self, store: Store, dtype: np.dtype) -> None:
        _maybe_register_anndata()
        dt = validate_view_dtype(dtype)
        self._store: Store = store
        p0 = TransformPipeline(dtype=dt)
        self._pipe: TransformPipeline = (
            p0._materialize_quantization(max_value=int(store.max_value)) if dt == np.dtype("bool") else p0
        )
        self._row_idx: np.ndarray | None = None
        self._col_idx: np.ndarray | None = None
        self._T: bool = False
        self._multi: _MultiPipelineState | None = None
        self._cached_core_view: Any = None
        self._cached_core_view_f64: Any = None
        self._cached_nnz: int | None = None

    @classmethod
    def _from_parts(
        cls,
        store: Store,
        pipe: TransformPipeline,
        *,
        row_idx: np.ndarray | None = None,
        col_idx: np.ndarray | None = None,
        transposed: bool = False,
        multi: _MultiPipelineState | None = None,
    ) -> SSCMMatrix:
        _ = cls
        _maybe_register_anndata()
        obj = SSCMMatrix.__new__(SSCMMatrix)
        obj._store = store
        obj._pipe = pipe
        obj._row_idx = row_idx
        obj._col_idx = col_idx
        obj._T = bool(transposed)
        obj._multi = multi
        obj._cached_core_view = None
        obj._cached_core_view_f64 = None
        obj._cached_nnz = None
        return obj

    def _assign_from(self, other: SSCMMatrix) -> SSCMMatrix:
        self._store = other._store
        self._pipe = other._pipe
        self._row_idx = other._row_idx
        self._col_idx = other._col_idx
        self._T = other._T
        self._multi = other._multi
        self._cached_core_view = other._cached_core_view
        self._cached_core_view_f64 = other._cached_core_view_f64
        self._cached_nnz = other._cached_nnz
        return self

    def __getstate__(self) -> dict[str, Any]:
        return {
            "_store": self._store,
            "_pipe": self._pipe,
            "_row_idx": self._row_idx,
            "_col_idx": self._col_idx,
            "_T": self._T,
            "_multi": self._multi,
        }

    def __setstate__(self, state: dict[str, Any]) -> None:
        self._store = state["_store"]
        self._pipe = state["_pipe"]
        self._row_idx = state["_row_idx"]
        self._col_idx = state["_col_idx"]
        self._T = state["_T"]
        self._multi = state["_multi"]
        self._cached_core_view = None
        self._cached_core_view_f64 = None
        self._cached_nnz = None

    # ------------------------------------------------------------------
    # Explicit Duck-Typing Guards for Scverse / SciPy / NumPy
    # ------------------------------------------------------------------

    def __array__(self, dtype=None, copy=None):  # noqa: ARG002
        raise TypeError(
            "Implicit dense conversion of SSCMMatrix via np.asarray() is disabled to prevent accidental OOM. "
            "Call X.toarray() or X.tocsr() explicitly, or operate directly on SSCMMatrix."
        )

    @property
    def data(self):
        raise AttributeError("SSCMMatrix has no raw '.data' array; use SSCMMatrix operations or call .tocsr().")

    @property
    def indices(self):
        raise AttributeError("SSCMMatrix has no CSR '.indices' array; call .tocsr() if CSR arrays are required.")

    @property
    def indptr(self):
        raise AttributeError("SSCMMatrix has no CSR '.indptr' array; call .tocsr() if CSR arrays are required.")

    # ------------------------------------------------------------------
    # Core Shape, Dtype, Device, Metadata, & View Helpers
    # ------------------------------------------------------------------

    @property
    def device(self) -> str:
        return "cpu"

    @property
    def store(self) -> Store:
        return self._store

    @property
    def pipeline(self) -> TransformPipeline:
        return self._pipe

    @property
    def _base_rows(self) -> int:
        if self._multi is not None:
            return int(len(self._multi.pipe_of_row))
        return self._store.n_rows if self._row_idx is None else int(len(self._row_idx))

    @property
    def _base_cols(self) -> int:
        return self._store.n_cols if self._col_idx is None else int(len(self._col_idx))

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
        return self._multi.dtype if self._multi is not None else self._pipe.dtype

    @property
    def has_offset(self) -> bool:
        return self._multi.has_offset if self._multi is not None else self._pipe.has_offset

    @property
    def is_identity(self) -> bool:
        return self._multi is None and self._pipe.is_identity

    @property
    def is_raw(self) -> bool:
        return self._multi is None and self._pipe.is_raw

    def _has_pipe_views(self) -> bool:
        if self._multi is not None:
            return any(p.is_view for p in self._multi.pipes)
        return self._pipe.is_view

    @property
    def is_view(self) -> bool:
        return self._row_idx is not None or self._col_idx is not None or self._has_pipe_views()

    @property
    def is_transposed(self) -> bool:
        return self._T

    @property
    def is_multi_pipeline(self) -> bool:
        return self._multi is not None

    @property
    def has_index_view(self) -> bool:
        return self._row_idx is not None or self._col_idx is not None

    @property
    def guarantees_finite_values(self) -> bool:
        pipes_m = self._multi.pipes if self._multi is not None else (self._pipe,)
        return all(p.guarantees_finite_values() for p in pipes_m)

    def _in_matmul_band(self, out_dt: np.dtype) -> bool:
        mv = int(self._store.max_value)
        pipes_m = self._multi.pipes if self._multi is not None else (self._pipe,)
        return all(p.in_matmul_band(out_dt, max_value=mv) for p in pipes_m)

    def _guarantees_nonnegative(self) -> bool:
        pipes_m = self._multi.pipes if self._multi is not None else (self._pipe,)
        return all(p.guarantees_nonnegative() for p in pipes_m)

    def shallow_copy(self) -> SSCMMatrix:
        """Return an `O(1)` wrapper clone sharing `self._store` and immutable pipeline/index views."""
        return SSCMMatrix._from_parts(
            self._store,
            self._pipe,
            row_idx=self._row_idx,
            col_idx=self._col_idx,
            transposed=self._T,
            multi=self._multi,
        )

    @property
    def T(self) -> SSCMMatrix:
        return SSCMMatrix._from_parts(
            self._store,
            self._pipe,
            row_idx=self._row_idx,
            col_idx=self._col_idx,
            transposed=not self._T,
            multi=self._multi,
        )

    def transpose(self, axes=None) -> SSCMMatrix:
        if axes is not None and tuple(axes) not in ((1, 0), (-1, -2)):
            if tuple(axes) in ((0, 1), (-2, -1)):
                return self
            raise ValueError(f"Invalid transpose axes {axes!r} for 2D SSCMMatrix")
        return self.T

    @property
    def nbytes(self) -> int:
        """Compressed footprint in bytes (`Store` + lazy transform vectors/offsets)."""
        extra = 0
        pipes = self._multi.pipes if self._multi is not None else (self._pipe,)
        for p in pipes:
            for op in p.ops:
                if op.vec is not None:
                    extra += int(op.vec.nbytes)
            if p.r_post is not None:
                extra += int(p.r_post.nbytes)
            if p.c_post is not None:
                extra += int(p.c_post.nbytes)
            if p.offset is not None:
                extra += int(p.offset.nbytes)
        if self._row_idx is not None:
            extra += int(self._row_idx.nbytes)
        if self._col_idx is not None:
            extra += int(self._col_idx.nbytes)
        if self._multi is not None:
            extra += int(self._multi.pipe_of_row.nbytes + self._multi.local_row.nbytes)
        return self._store.nbytes + extra

    @property
    def nnz(self) -> int:
        """Exact number of stored/nonzero entries (if `has_offset`, counts exact non-zeros across `N * G`)."""
        if self._cached_nnz is not None:
            return self._cached_nnz
        if (
            not self.has_offset
            and self._multi is None
            and len(self._pipe.ops) == 0
            and self._pipe.r_post is None
            and self._pipe.c_post is None
            and self._col_idx is None
        ):
            if self._row_idx is None:
                self._cached_nnz = self._store.nnz
                return self._cached_nnz
            if self._store._has_cached_row_nnz:
                val = int(self._store.row_nnz[self._row_idx].sum(dtype=np.uint64))
                self._cached_nnz = val
                return val
        val = int(self.axis_nnz(axis=1 if not self._T else 0).sum(dtype=np.int64))
        self._cached_nnz = val
        return val

    def _base_matrix(self) -> SSCMMatrix:
        """Return the un-transposed base `SSCMMatrix` (`_T == False`)."""
        if not self._T:
            return self
        return SSCMMatrix._from_parts(
            self._store,
            self._pipe,
            row_idx=self._row_idx,
            col_idx=self._col_idx,
            transposed=False,
            multi=self._multi,
        )

    def _core_view(self, *, force_f64: bool = False):
        assert self._multi is None
        same_vt = self.dtype != np.dtype("float32") or self.has_offset
        if force_f64:
            if self._cached_core_view_f64 is not None:
                return self._cached_core_view_f64
            if same_vt and self._cached_core_view is not None:
                self._cached_core_view_f64 = self._cached_core_view
                return self._cached_core_view_f64
        elif self._cached_core_view is not None:
            return self._cached_core_view
        cv = self._pipe.build_core_view(
            self._store.core,
            self._base_rows,
            self._base_cols,
            self._row_idx,
            self._col_idx,
            force_f64=force_f64,
            max_value=self._store.max_value,
        )
        self._store._register_view_owner(self)
        if force_f64:
            self._cached_core_view_f64 = cv
            if same_vt and self._cached_core_view is None:
                self._cached_core_view = cv
        else:
            self._cached_core_view = cv
            if same_vt and self._cached_core_view_f64 is None:
                self._cached_core_view_f64 = cv
        return cv

    def core_view(
        self,
        *,
        force_f64: bool = False,
        strip_constant_col_offset: bool = False,
    ) -> Any | None:
        """Public low-level C `CoreView` hook for extension packages (returns `None` when ineligible)."""
        if self._T or self._multi is not None:
            return None
        if not self.has_offset:
            return self._core_view(force_f64=force_f64)
        if not strip_constant_col_offset:
            return None
        if not (force_f64 or self.dtype == np.dtype("float64")):
            return None
        off = self._pipe.offset
        if not isinstance(off, LowRankOffset):
            return None
        c_const = off.is_constant_across_rows()
        if c_const is None or not bool(np.all(np.isfinite(c_const))):
            return None
        mv_w = int(self._store.max_value)
        z_pipe = self._pipe.layer1_f64_pipeline(max_value=mv_w)
        return z_pipe.build_core_view(
            self._store.core,
            self._base_rows,
            self._base_cols,
            self._row_idx,
            self._col_idx,
            force_f64=force_f64,
            max_value=mv_w,
        )

    def _iter_partitions(self) -> Iterator[tuple[SSCMMatrix, np.ndarray]]:
        """Yield `(single_pipe_base_matrix, out_rows_int64)` for each unique formula partition."""
        base = self._base_matrix()
        if base._multi is None:
            yield base, np.arange(base._base_rows, dtype=np.int64)
            return
        m = base._multi
        for p_idx in range(m.n_pipes):
            out_r = m.formula_out_rows[p_idx]
            if len(out_r) == 0:
                continue
            sub = SSCMMatrix._from_parts(
                base._store,
                m.pipes[p_idx],
                row_idx=m.formula_store_rows[p_idx],
                col_idx=base._col_idx,
                transposed=False,
            )
            yield sub, out_r

    # ------------------------------------------------------------------
    # Compaction `.copy()` & Chunk Iteration
    # ------------------------------------------------------------------

    def copy(
        self,
        *,
        codec_preset: CodecPreset | None = None,
        tile_height: int | None = None,
    ) -> SSCMMatrix:
        """Return an independent `SSCMMatrix`, compacting `Store`, `DictVec`, and pipeline views into self-owned buffers."""
        if codec_preset is not None:
            resolve_codec_preset(codec_preset)
        if tile_height is not None:
            _ = _tile_height_shift_of(tile_height)
        if self._multi is not None:
            base_ridx = np.empty(self._base_rows, dtype=np.int64)
            for p_idx in range(self._multi.n_pipes):
                out_r = self._multi.formula_out_rows[p_idx]
                base_ridx[out_r] = self._multi.formula_store_rows[p_idx]
            new_st = compact_store_subset(
                self._store,
                base_ridx,
                self._col_idx,
                codec_preset=codec_preset,
                tile_height=tile_height,
            )
            new_f_store = tuple(out_r.copy() for out_r in self._multi.formula_out_rows)
            for a in new_f_store:
                a.setflags(write=False)
            comp_pipes = tuple(p.compact() for p in self._multi.pipes)
            por_c = self._multi.pipe_of_row.copy() if self._multi.pipe_of_row.base is not None else self._multi.pipe_of_row
            loc_c = self._multi.local_row.copy() if self._multi.local_row.base is not None else self._multi.local_row
            por_c.setflags(write=False)
            loc_c.setflags(write=False)
            new_multi = _MultiPipelineState(
                comp_pipes,
                por_c,
                loc_c,
                new_f_store,
                new_f_store,
            )
            return SSCMMatrix._from_parts(new_st, comp_pipes[0], transposed=self._T, multi=new_multi)

        comp_pipe = self._pipe.compact()
        th_same = tile_height is None or self._store.tile_height == int(tile_height)
        if (
            codec_preset is None
            and th_same
            and self._row_idx is None
            and self._col_idx is None
            and not self._store.has_row_order
            and not self._store._mmap_handles
        ):
            return SSCMMatrix._from_parts(self._store, comp_pipe, transposed=self._T)

        new_st = compact_store_subset(
            self._store,
            self._row_idx,
            self._col_idx,
            codec_preset=codec_preset,
            tile_height=tile_height,
        )
        return SSCMMatrix._from_parts(new_st, comp_pipe, transposed=self._T)

    def chunk_ranges(
        self, axis: int = 0, *, max_nnz: int | None = None, max_rows: int = 8192
    ) -> list[tuple[int, int]]:
        """Partition `axis` into contiguous `(start, stop)` ranges bounded by memory/nnz."""
        ax = axis if axis >= 0 else axis + 2
        if ax not in (0, 1):
            raise ValueError(f"axis must be 0 or 1, got {axis}")
        n = self.shape[ax]
        if n == 0:
            return []

        base_ax = (1 - ax) if self._T else ax
        if base_ax == 1:
            budget = _memory.chunk_bytes(64 << 20)
            other = max(self.shape[1 - ax], 1)
            step = max(1, min(max_rows, budget // max(other * 12, 1)))
            return [(i, min(i + step, n)) for i in range(0, n, step)]

        if max_nnz is None:
            budget = _memory.chunk_bytes(64 << 20)
            max_nnz = max(1, budget // 16)
        if self._multi is None and not self.has_offset:
            if self._store._has_cached_row_nnz:
                rnnz = self._store.row_nnz if self._row_idx is None else self._store.row_nnz[self._row_idx]
                cum = np.empty(n + 1, dtype=np.int64)
                cum[0] = 0
                np.cumsum(rnnz, dtype=np.int64, out=cum[1:])
                ranges: list[tuple[int, int]] = []
                lo = 0
                while lo < n:
                    target = cum[lo] + max_nnz
                    hi = int(np.searchsorted(cum, target, side="right")) - 1
                    hi = max(lo + 1, min(hi, lo + max_rows, n))
                    ranges.append((lo, hi))
                    lo = hi
                return ranges
            mean_nnz = max(1, self._store.nnz // max(self._store.n_rows, 1))
            step_est = max(1, min(max_rows, max_nnz // mean_nnz))
            return [(i, min(i + step_est, n)) for i in range(0, n, step_est)]

        step = max(1, min(max_rows, _memory.chunk_bytes(64 << 20) // max(self.shape[1 - ax] * 8, 1)))
        return [(i, min(i + step, n)) for i in range(0, n, step)]

    def column_slabs(
        self,
        max_cols: int = 256,
        *,
        max_nnz: int | None = None,
        hard_slab_nnz: int | None = None,
    ) -> list[np.ndarray]:
        """Partition columns `0..shape[1]-1` into index slabs aligned to SSCM Grid Columns."""
        if max_cols < 1:
            raise ValueError(f"max_cols must be >= 1, got {max_cols}")
        return [
            cols
            for cols, _ in _grid_grouped_col_slabs(
                self, int(max_cols), max_slab_nnz=max_nnz, hard_slab_nnz=hard_slab_nnz
            )
        ]

    def iter_column_slabs(
        self,
        max_cols: int = 256,
        *,
        max_nnz: int | None = None,
        hard_slab_nnz: int | None = None,
    ) -> Iterator[np.ndarray]:
        """Yield disjoint 1D `int64` column index arrays aligned to SSCM Grid Columns (up to ``max_cols`` wide)."""
        yield from self.column_slabs(max_cols=max_cols, max_nnz=max_nnz, hard_slab_nnz=hard_slab_nnz)

    # ------------------------------------------------------------------
    # Indexing (`__getitem__`, `__setitem__`, `reindex`)
    # ------------------------------------------------------------------

    def __setitem__(self, key, value) -> None:  # noqa: ARG002
        raise TypeError(
            "SSCMMatrix is an immutable compressed count store and does not support element or slice "
            "item assignment (X[idx] = ...). Apply lazy whole-matrix transforms (e.g., X * scale, "
            "np.log1p(X), X - offset), stack transformed sections with sscm.vstack([...]), or convert "
            "a slice via X.tocsr() if arbitrary element mutation is required."
        )

    def _slice_base(
        self,
        r_norm: np.ndarray | None,
        c_norm: np.ndarray | None,
        *,
        r_pipe: np.ndarray | slice | None = None,
        c_pipe: np.ndarray | slice | None = None,
    ) -> SSCMMatrix:
        """Apply normalized `(r_norm, c_norm)` indexers (`None` means `:`) to un-transposed `self`."""
        assert not self._T
        if r_norm is None and c_norm is None:
            return self
        rp_idx = r_norm if r_pipe is None else r_pipe
        cp_idx = c_norm if c_pipe is None else c_pipe

        if c_norm is None:
            new_cidx = self._col_idx
        elif self._col_idx is None:
            new_cidx = c_norm
        elif isinstance(cp_idx, slice):
            new_cidx = self._col_idx[cp_idx]
            new_cidx.setflags(write=False)
        else:
            new_cidx = np.ascontiguousarray(self._col_idx[c_norm], dtype=np.int64)
            new_cidx.setflags(write=False)

        if self._multi is None:
            if r_norm is None:
                new_ridx = self._row_idx
            elif self._row_idx is None:
                new_ridx = r_norm
            elif isinstance(rp_idx, slice):
                new_ridx = self._row_idx[rp_idx]
                new_ridx.setflags(write=False)
            else:
                new_ridx = np.ascontiguousarray(self._row_idx[r_norm], dtype=np.int64)
                new_ridx.setflags(write=False)
            new_pipe = self._pipe.slice_pipeline(rp_idx, cp_idx, trusted=True)
            return SSCMMatrix._from_parts(self._store, new_pipe, row_idx=new_ridx, col_idx=new_cidx)

        m = self._multi
        if r_norm is None:
            new_pipes = tuple(p.slice_pipeline(None, cp_idx, trusted=True) for p in m.pipes)
            new_multi = _MultiPipelineState(
                new_pipes, m.pipe_of_row, m.local_row, m.formula_store_rows, m.formula_out_rows
            )
            return SSCMMatrix._from_parts(self._store, new_pipes[0], col_idx=new_cidx, multi=new_multi)

        n_sel = len(r_norm)
        P = m.n_pipes
        if n_sel == 0:
            empty_i64 = np.zeros(0, dtype=np.int64)
            empty_i64.setflags(write=False)
            p0 = m.pipes[0].slice_pipeline(slice(0, 0, 1), cp_idx, trusted=True)
            return SSCMMatrix._from_parts(self._store, p0, row_idx=empty_i64, col_idx=new_cidx)

        offsets = np.empty(P + 1, dtype=np.int64)
        grouped_rows = np.empty(n_sel, dtype=np.int64)
        orig_pos = np.empty(n_sel, dtype=np.int64)
        M.bucket_rows_by_pipe(m.pipe_of_row, r_norm, P, offsets, grouped_rows, orig_pos)

        active_pids = [p for p in range(P) if offsets[p + 1] > offsets[p]]
        if len(active_pids) == 1:
            p0 = active_pids[0]
            loc = np.ascontiguousarray(m.local_row[r_norm], dtype=np.int64)
            loc.setflags(write=False)
            st_r = np.ascontiguousarray(m.formula_store_rows[p0][loc], dtype=np.int64)
            st_r.setflags(write=False)
            sliced_pipe = m.pipes[p0].slice_pipeline(loc, cp_idx, trusted=True)
            return SSCMMatrix._from_parts(self._store, sliced_pipe, row_idx=st_r, col_idx=new_cidx)

        new_por = np.empty(n_sel, dtype=np.int32)
        new_loc = np.empty(n_sel, dtype=np.int64)
        new_pipes_list: list[TransformPipeline] = []
        new_f_store: list[np.ndarray] = []
        new_f_out: list[np.ndarray] = []

        for new_pid, old_pid in enumerate(active_pids):
            lo, hi = int(offsets[old_pid]), int(offsets[old_pid + 1])
            cnt = hi - lo
            g_rows = grouped_rows[lo:hi]
            o_pos = orig_pos[lo:hi]
            loc_sub = np.ascontiguousarray(m.local_row[g_rows], dtype=np.int64)
            loc_sub.setflags(write=False)
            st_sub = np.ascontiguousarray(m.formula_store_rows[old_pid][loc_sub], dtype=np.int64)
            st_sub.setflags(write=False)
            out_sub = np.ascontiguousarray(o_pos, dtype=np.int64)
            out_sub.setflags(write=False)

            new_por[out_sub] = new_pid
            new_loc[out_sub] = np.arange(cnt, dtype=np.int64)
            new_pipes_list.append(m.pipes[old_pid].slice_pipeline(loc_sub, cp_idx, trusted=True))
            new_f_store.append(st_sub)
            new_f_out.append(out_sub)

        new_por.setflags(write=False)
        new_loc.setflags(write=False)
        new_multi = _MultiPipelineState(
            tuple(new_pipes_list),
            new_por,
            new_loc,
            tuple(new_f_store),
            tuple(new_f_out),
        )
        return SSCMMatrix._from_parts(self._store, new_pipes_list[0], col_idx=new_cidx, multi=new_multi)

    def __getitem__(self, key):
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
            raise IndexError(f"Too many indices ({len(key)}) for 2D SSCMMatrix")

        k0, k1 = key
        if isinstance(k0, (bool, np.bool_)) or isinstance(k1, (bool, np.bool_)):
            raise IndexError("Boolean scalar indexing is not supported; pass a 1D boolean mask, slice, or integer indices")
        R, C = self.shape

        # Scalar element `X[i, j]`
        if _is_int_scalar(k0) and _is_int_scalar(k1):
            i = int(k0)
            j = int(k1)
            if i < 0:
                i += R
            if j < 0:
                j += C
            if i < 0 or i >= R or j < 0 or j >= C:
                raise IndexError(f"Index ({k0}, {k1}) out of bounds for shape {self.shape}")
            sub = self[i : i + 1, j : j + 1].toarray()
            return sub[0, 0]

        single_0 = _is_int_scalar(k0)
        single_1 = _is_int_scalar(k1)
        if single_0:
            i = int(k0)
            if i < 0:
                i += R
            if i < 0 or i >= R:
                raise IndexError(f"Row index {k0} out of bounds for {R} rows")
            k0 = np.array([i], dtype=np.int64)
        if single_1:
            j = int(k1)
            if j < 0:
                j += C
            if j < 0 or j >= C:
                raise IndexError(f"Column index {k1} out of bounds for {C} columns")
            k1 = np.array([j], dtype=np.int64)

        # Handle SciPy outer indexing `X[rows[:, None], cols]` / `X[np.ix_(rows, cols)]`
        is_outer = False
        a0 = (
            None
            if isinstance(k0, slice)
            else (np.empty(0, dtype=np.int64) if isinstance(k0, (list, tuple)) and len(k0) == 0 else np.asarray(k0))
        )
        a1 = (
            None
            if isinstance(k1, slice)
            else (np.empty(0, dtype=np.int64) if isinstance(k1, (list, tuple)) and len(k1) == 0 else np.asarray(k1))
        )
        if a0 is not None and a0.ndim == 2 and a0.dtype != np.bool_:
            if a0.shape[1] == 1 and (a1 is None or a1.ndim == 1 or (a1.ndim == 2 and a1.shape[0] == 1)):
                is_outer = True
                k0 = a0[:, 0]
                if a1 is not None and a1.ndim == 2:
                    k1 = a1[0, :]
                a0 = np.asarray(k0)
                a1 = None if isinstance(k1, slice) else np.asarray(k1)
        elif a1 is not None and a1.ndim == 2 and a1.dtype != np.bool_ and a1.shape[0] == 1:
            if a0 is None or a0.ndim == 1:
                is_outer = True
                k1 = a1[0, :]
                a1 = np.asarray(k1)

        # Pointwise fancy indexing `X[row_arr, col_arr]`
        if (
            not is_outer
            and not single_0
            and not single_1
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
                        f"(use X.slice_rect(rows, cols) or X[rows[:, None], cols] for rectangular submatrices)"
                    )
            n_pts = len(r_pts)
            if n_pts == 0:
                return np.empty(0, dtype=self.dtype)
            u_rows, inv_r = np.unique(r_pts, return_inverse=True)
            u_cols, inv_c = np.unique(c_pts, return_inverse=True)
            sub_mat = self.slice_rect(u_rows, u_cols)
            if sub_mat.has_offset:
                out = np.empty(n_pts, dtype=self.dtype)
                for r0, r1 in sub_mat.chunk_ranges(axis=0):
                    mask = (inv_r >= r0) & (inv_r < r1)
                    if np.any(mask):
                        blk = sub_mat[r0:r1].toarray()
                        out[mask] = blk[inv_r[mask] - r0, inv_c[mask]]
                return out
            csr_sub = sub_mat.tocsr()
            vals = np.asarray(csr_sub[inv_r, inv_c]).reshape(-1)
            return vals.astype(self.dtype, copy=False)

        idx0, pipe0 = _normalize_1d_indexer_with_slice(k0, R)
        idx1, pipe1 = _normalize_1d_indexer_with_slice(k1, C)
        if idx0 is None and idx1 is None:
            return self

        base = self._base_matrix()
        if self._T:
            sliced = base._slice_base(idx1, idx0, r_pipe=pipe1, c_pipe=pipe0)
            return sliced.T
        return base._slice_base(idx0, idx1, r_pipe=pipe0, c_pipe=pipe1)

    def take_rows(self, rows: np.ndarray | Sequence[int] | slice) -> SSCMMatrix:
        """Fast 1D row gather along axis 0 returning a lazy `SSCMMatrix` view."""
        idx0, pipe0 = _normalize_1d_indexer_with_slice(rows, self.shape[0])
        if idx0 is None:
            return self
        base = self._base_matrix()
        if self._T:
            return base._slice_base(None, idx0, c_pipe=pipe0).T
        return base._slice_base(idx0, None, r_pipe=pipe0)

    def slice_rect(self, rows: Any, cols: Any) -> SSCMMatrix:
        """Rectangular 2D subset `(rows, cols)` in a single view pass."""
        R, C = self.shape
        if not isinstance(rows, slice) and not _is_int_scalar(rows):
            a_r = np.empty(0, dtype=np.int64) if isinstance(rows, (list, tuple)) and len(rows) == 0 else np.asarray(rows)
            if a_r.ndim == 2 and a_r.dtype != np.bool_ and a_r.shape[1] == 1:
                rows = a_r[:, 0]
        if not isinstance(cols, slice) and not _is_int_scalar(cols):
            a_c = np.empty(0, dtype=np.int64) if isinstance(cols, (list, tuple)) and len(cols) == 0 else np.asarray(cols)
            if a_c.ndim == 2 and a_c.dtype != np.bool_ and a_c.shape[0] == 1:
                cols = a_c[0, :]
        if _is_int_scalar(rows):
            i = int(rows) + (R if int(rows) < 0 else 0)
            if i < 0 or i >= R:
                raise IndexError(f"Row index {rows} out of bounds for {R} rows")
            rows = np.array([i], dtype=np.int64)
        if _is_int_scalar(cols):
            j = int(cols) + (C if int(cols) < 0 else 0)
            if j < 0 or j >= C:
                raise IndexError(f"Column index {cols} out of bounds for {C} columns")
            cols = np.array([j], dtype=np.int64)
        idx0, pipe0 = _normalize_1d_indexer_with_slice(rows, R)
        idx1, pipe1 = _normalize_1d_indexer_with_slice(cols, C)
        if idx0 is None and idx1 is None:
            return self
        base = self._base_matrix()
        if self._T:
            return base._slice_base(idx1, idx0, r_pipe=pipe1, c_pipe=pipe0).T
        return base._slice_base(idx0, idx1, r_pipe=pipe0, c_pipe=pipe1)

    def _slice_rect(self, rows, cols) -> SSCMMatrix:
        return self.slice_rect(rows, cols)

    def reindex(self, indexer: np.ndarray | Sequence[int], axis: int = 1) -> SSCMMatrix:
        """Reorder/subset `axis` (`0` or `1`), inserting all-zero rows/columns wherever `indexer == -1`."""
        ax = axis if axis >= 0 else axis + 2
        if ax not in (0, 1):
            raise ValueError(f"axis must be 0 or 1, got {axis}")
        idx = np.ascontiguousarray(indexer, dtype=np.int64)
        if idx.ndim != 1:
            raise ValueError(f"indexer must be 1D, got shape {idx.shape}")

        cur_len = self.shape[ax]
        if len(idx) > 0 and (int(idx.min()) < -1 or int(idx.max()) >= cur_len):
            raise IndexError(f"reindex entries must be in [-1, {cur_len}), got [{int(idx.min())}, {int(idx.max())}]")

        if np.all(idx >= 0):
            return self[idx, :] if ax == 0 else self[:, idx]

        if self._T:
            return self.T.reindex(idx, axis=1 - ax).T

        compacted = self.copy()
        M_rows, K_cols = compacted.shape
        out_len = len(idx)
        valid_mask = idx >= 0
        valid_vals = idx[valid_mask]

        if ax == 1:
            if len(np.unique(valid_vals)) != len(valid_vals):
                sub_valid = compacted[:, valid_vals].copy()
                src_store = sub_valid._store
                shard_map = np.flatnonzero(valid_mask).astype(np.int32)
                base_pipes = sub_valid._multi.pipes if sub_valid._multi is not None else (sub_valid._pipe,)
                multi_src = sub_valid._multi
                valid_col_lookup = np.arange(len(valid_vals), dtype=np.int64)
            else:
                src_store = compacted._store
                shard_map = np.full(K_cols, -1, dtype=np.int32)
                shard_map[valid_vals] = np.flatnonzero(valid_mask).astype(np.int32)
                base_pipes = compacted._multi.pipes if compacted._multi is not None else (compacted._pipe,)
                multi_src = compacted._multi
                valid_col_lookup = valid_vals

            new_store = concat_stores([src_store], shard_cols=[shard_map], n_cols=out_len)

            def _pad_col_vec(v: np.ndarray, fill: float = 0.0) -> np.ndarray:
                out = np.full(out_len, fill, dtype=np.float64)
                out[valid_mask] = v[valid_col_lookup]
                return _ro_f64(out)

            def _pad_offset_cols(off: OffsetTerm | None) -> OffsetTerm | None:
                if off is None:
                    return None
                if isinstance(off, LowRankOffset):
                    v_new = np.zeros((out_len, off.rank), dtype=np.float64)
                    v_new[valid_mask] = off.v[valid_col_lookup]
                    return LowRankOffset(off.u, v_new)
                if isinstance(off, GroupOffset):
                    t_new = np.zeros((off.n_groups, out_len), dtype=np.float64)
                    t_new[:, valid_mask] = off.table[:, valid_col_lookup]
                    return GroupOffset(off.group_id, t_new, off.row_scale)
                return CompositeOffset(tuple(_pad_offset_cols(t) for t in off.terms))  # type: ignore[arg-type]

            def _pad_pipe_cols(p: TransformPipeline) -> TransformPipeline:
                ops_new = tuple(
                    NonzeroOp(op.code, op.arg, op.arg2, _pad_col_vec(op.vec, 0.0))
                    if op.code == OP_COLMUL and op.vec is not None
                    else op
                    for op in p.ops
                )
                cp_new = None if p.c_post is None else _pad_col_vec(p.c_post, 0.0)
                return TransformPipeline(ops_new, p.r_post, cp_new, _pad_offset_cols(p.offset), p.dtype)

            padded_pipes = tuple(_pad_pipe_cols(p) for p in base_pipes)
            if multi_src is not None:
                new_multi = _MultiPipelineState(
                    padded_pipes,
                    multi_src.pipe_of_row,
                    multi_src.local_row,
                    multi_src.formula_store_rows,
                    multi_src.formula_out_rows,
                )
                return SSCMMatrix._from_parts(new_store, padded_pipes[0], multi=new_multi)
            return SSCMMatrix._from_parts(new_store, padded_pipes[0])

        # Row reindex (`ax == 0`) with `-1` zero rows: append 1 empty row to store and gather!
        empty_lay = plan_layout(np.zeros(K_cols, dtype=np.int64), np.zeros(K_cols, dtype=np.float64), 1, max_value=0)
        empty_lt = empty_lay.c_tuple()
        fr_e = M.frame_data_chunks(empty_lt, empty_lay.src_of_stored, empty_lay.stored_of_src, 1, 0, ())
        aux_e = M.build_aux(
            empty_lt,
            empty_lay.src_of_stored,
            empty_lay.stored_of_src,
            1,
            0,
            np.zeros(1, dtype=np.uint32),
            np.zeros(1, dtype=np.uint32),
            np.zeros(1, dtype=np.uint64),
            np.zeros(K_cols, dtype=np.uint64),
            None,
        )
        zero_row_store = Store(fr_e, aux_e, verify_checksum=False)
        ext_store = concat_stores([compacted._store, zero_row_store])
        mapped_rows = np.where(valid_mask, idx, M_rows).astype(np.int64)
        final_store = compact_store_subset(ext_store, mapped_rows, None)

        def _pad_row_vec(v: Any, fill: float = 0.0) -> Any:
            out = np.full(out_len, fill, dtype=np.float64)
            out[valid_mask] = np.asarray(v, dtype=np.float64)[valid_vals]
            return _make_row_vec(out)

        def _pad_offset_rows(off: OffsetTerm | None) -> OffsetTerm | None:
            if off is None:
                return None
            if isinstance(off, LowRankOffset):
                u_new = np.zeros((out_len, off.rank), dtype=np.float64)
                u_new[valid_mask] = off.u[valid_vals]
                return LowRankOffset(u_new, off.v)
            if isinstance(off, GroupOffset):
                gid_new = np.full(out_len, -1, dtype=np.int32)
                gid_new[valid_mask] = off.group_id[valid_vals]
                rs_new = None if off.row_scale is None else _pad_row_vec(off.row_scale, 0.0)
                return GroupOffset(gid_new, off.table, rs_new)
            return CompositeOffset(tuple(_pad_offset_rows(t) for t in off.terms))  # type: ignore[arg-type]

        if compacted._multi is None:
            p = compacted._pipe
            ops_new = tuple(
                NonzeroOp(op.code, op.arg, op.arg2, _pad_row_vec(op.vec, 0.0))
                if op.code in (OP_ROWMUL, OP_GT) and op.vec is not None
                else op
                for op in p.ops
            )
            rp_new = None if p.r_post is None else _pad_row_vec(p.r_post, 0.0)
            new_pipe = TransformPipeline(ops_new, rp_new, p.c_post, _pad_offset_rows(p.offset), p.dtype)
            return SSCMMatrix._from_parts(final_store, new_pipe)

        m = compacted._multi
        new_por = np.zeros(out_len, dtype=np.int32)
        new_por[valid_mask] = m.pipe_of_row[valid_vals]
        new_por.setflags(write=False)

        new_loc = np.empty(out_len, dtype=np.int64)
        new_pipes_list = []
        new_f_store = []
        new_f_out = []
        for pid in range(m.n_pipes):
            out_r = np.flatnonzero(new_por == pid).astype(np.int64)
            out_r.setflags(write=False)
            new_loc[out_r] = np.arange(len(out_r), dtype=np.int64)
            src_p = m.pipes[pid]
            sub_idx = idx[out_r]
            sub_valid = sub_idx >= 0
            loc_in_p = np.where(sub_valid, m.local_row[np.maximum(sub_idx, 0)], 0)

            def _gather_p_vec(v: Any, *, _sv=sub_valid, _lp=loc_in_p, _n=len(out_r)) -> Any:
                arr = np.zeros(_n, dtype=np.float64)
                if len(v) > 0 and np.any(_sv):
                    arr[_sv] = np.asarray(v, dtype=np.float64)[_lp[_sv]]
                return _make_row_vec(arr)

            ops_p = tuple(
                NonzeroOp(op.code, op.arg, op.arg2, _gather_p_vec(op.vec))
                if op.code in (OP_ROWMUL, OP_GT) and op.vec is not None
                else op
                for op in src_p.ops
            )
            if src_p.r_post is not None or not np.all(sub_valid):
                base_rp = src_p.r_post if src_p.r_post is not None else np.ones(len(m.formula_out_rows[pid]))
                rp_p = _gather_p_vec(base_rp)
            else:
                rp_p = None

            def _gather_p_off(off: OffsetTerm | None) -> OffsetTerm | None:
                if off is None:
                    return None
                if isinstance(off, LowRankOffset):
                    u_p = np.zeros((len(out_r), off.rank), dtype=np.float64)
                    if len(off.u) > 0 and np.any(sub_valid):
                        u_p[sub_valid] = off.u[loc_in_p[sub_valid]]
                    return LowRankOffset(u_p, off.v)
                if isinstance(off, GroupOffset):
                    gid_p = np.full(len(out_r), -1, dtype=np.int32)
                    if len(off.group_id) > 0 and np.any(sub_valid):
                        gid_p[sub_valid] = off.group_id[loc_in_p[sub_valid]]
                    rs_p = None if off.row_scale is None else _gather_p_vec(off.row_scale)
                    return GroupOffset(gid_p, off.table, rs_p)
                return CompositeOffset(tuple(_gather_p_off(t) for t in off.terms))  # type: ignore[arg-type]

            new_pipes_list.append(
                TransformPipeline(ops_p, rp_p, src_p.c_post, _gather_p_off(src_p.offset), src_p.dtype)
            )
            new_f_store.append(out_r)
            new_f_out.append(out_r)

        new_loc.setflags(write=False)
        new_multi = _MultiPipelineState(
            tuple(new_pipes_list), new_por, new_loc, tuple(new_f_store), tuple(new_f_out)
        )
        return SSCMMatrix._from_parts(final_store, new_pipes_list[0], multi=new_multi)

    # ------------------------------------------------------------------
    # Materialization, Device Transfer, & Type Conversion
    # ------------------------------------------------------------------

    def astype(self, dtype, copy: bool = False) -> SSCMMatrix:
        """Return a typed `SSCMMatrix` view with `dtype` in `{uint32, bool, float32, float64}`.

        `uint32` is valid only on raw count views (`is_raw`); `bool` and `float32` require
        no additive `Offset` (`has_offset == False`); `float64` is valid on all views.
        """
        target = validate_view_dtype(dtype)
        if target == self.dtype and not copy:
            return self
        base = self.copy() if copy else self
        mv = int(base._store.max_value)
        if base._multi is not None:
            return SSCMMatrix._from_parts(
                base._store,
                base._pipe.with_dtype(target, max_value=mv),
                row_idx=base._row_idx,
                col_idx=base._col_idx,
                transposed=base._T,
                multi=base._multi.with_dtype(target, max_value=mv),
            )
        return SSCMMatrix._from_parts(
            base._store,
            base._pipe.with_dtype(target, max_value=mv),
            row_idx=base._row_idx,
            col_idx=base._col_idx,
            transposed=base._T,
        )

    def to_gpu(self, device: Any = 0, *, backend: str = "cupy"):
        """Upload this `SSCMMatrix` (and its backing compressed `Store`) to a GPU or warp emulator (`DeviceSSCMMatrix`)."""
        kind, dev_id = _parse_device_specifier(device, allow_cpu=False)
        if kind in ("emu32", "emu64"):
            eff_backend = kind
        else:
            if not isinstance(backend, str):
                raise ValueError(f"Unsupported GPU backend {backend!r}")
            b_low = backend.strip().lower()
            if b_low in ("emu", "emu32"):
                eff_backend = "emu32"
            elif b_low == "emu64":
                eff_backend = "emu64"
            elif b_low in ("cupy", "cuda", "gpu", "hip"):
                eff_backend = "cupy"
            else:
                raise ValueError(f"Unsupported GPU backend {backend!r}")

        from .cuda import DeviceSSCMMatrix

        return DeviceSSCMMatrix(self, backend=eff_backend, device_id=dev_id)

    def to_device(self, device: Any):
        """Array-API style device transfer (`'cpu'`, `'cuda'`, `'cuda:0'`, `'emu'`, or `'emu64'`)."""
        kind, dev_id = _parse_device_specifier(device, allow_cpu=True)
        if kind == "cpu":
            return self
        from .cuda import DeviceSSCMMatrix

        return DeviceSSCMMatrix(self, backend=kind, device_id=dev_id)

    def to(self, device: Any = "cuda") -> SSCMMatrix | Any:
        """Transfer this matrix to `device` (`'cpu'` returns `self`, else `self.to_device(device)`)."""
        return self.to_device(device)

    @staticmethod
    def _resolve_out_kind(dt: np.dtype) -> tuple[np.dtype, int]:
        dt = np.dtype(dt)
        if dt in _OUT_KIND:
            return dt, _OUT_KIND[dt]
        if dt.kind == "i":
            return np.dtype("int64"), M.OK_I64
        if dt.kind == "u":
            return np.dtype("uint64"), M.OK_U64
        if dt.kind == "b":
            return np.dtype("bool"), M.OK_BOOL
        return np.dtype("float64"), M.OK_F64

    def _tocsr_raw(self, *, indptr_int64: bool = False) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        """Materialize canonical sorted `(indptr, indices, data)` arrays via C `M.to_csr`."""
        R, C = self.shape
        if self._T or self.has_offset or self._multi is not None:
            csr = self.tocsr()
            ip = np.ascontiguousarray(csr.indptr, dtype=np.int64) if indptr_int64 else csr.indptr
            return ip, csr.indices, csr.data

        nt = get_num_threads()
        c_dt, ok_tag = self._resolve_out_kind(self.dtype)
        cv = self._core_view()
        nz_only = self._pipe.eval_mode != M.EVAL_RAW
        ub_bytes = (R + 1) * 8 + R * C * (8 + c_dt.itemsize)
        max_bytes = _memory.max_decode_bytes_for_bound(ub_bytes)

        idx_i64, total_nnz, sb_ip, sb_idx, sb_dat = M.to_csr(cv, nz_only, ok_tag, nt, indptr_int64, max_bytes)
        idx_dt = np.dtype("int64") if idx_i64 else np.dtype("int32")
        ip_dt = np.dtype("int64") if (indptr_int64 or idx_i64) else np.dtype("int32")
        if sb_ip is None:
            need_bytes = (R + 1) * ip_dt.itemsize + total_nnz * (idx_dt.itemsize + c_dt.itemsize)
            _memory.check(
                need_bytes,
                lambda: f"Decoding SSCMMatrix {self.shape} ({total_nnz:,} nnz) to CSR",
            )
            idx_i64, total_nnz, sb_ip, sb_idx, sb_dat = M.to_csr(cv, nz_only, ok_tag, nt, indptr_int64, -1)

        ip_out = np.frombuffer(sb_ip, dtype=ip_dt, count=R + 1)
        indices = np.frombuffer(sb_idx, dtype=idx_dt, count=total_nnz)
        data = np.frombuffer(sb_dat, dtype=c_dt, count=total_nnz)
        if c_dt != self.dtype:
            data = data.astype(self.dtype)
        return ip_out, indices, data

    def tocsr_arrays(self, *, indptr_int64: bool = False) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        """Materialize canonical sorted `(indptr, indices, data)` CSR arrays."""
        return self._tocsr_raw(indptr_int64=indptr_int64)

    def pack_tokens(
        self,
        rows: Sequence[int] | np.ndarray | None = None,
        *,
        max_tokens: int | None = None,
        truncate_policy: Literal["top_values", "first"] = "top_values",
    ) -> TokenBatch:
        """Pack sparse rows into a padded `TokenBatch(col_ids, values, lengths)` (`-1` / `0.0f` padded)."""
        if self.has_offset:
            raise ValueError("pack_tokens requires a sparse SSCMMatrix without a dense additive offset")
        if truncate_policy not in ("top_values", "first"):
            raise ValueError(f"truncate_policy must be 'top_values' or 'first', got {truncate_policy!r}")
        sub = self if rows is None else self.take_rows(rows)
        if sub._T:
            sub = sub.copy()
        B = int(sub.shape[0])
        if B == 0:
            w0 = 0 if max_tokens is None else max(int(max_tokens), 0)
            return TokenBatch(
                np.empty((0, w0), dtype=np.int32),
                np.empty((0, w0), dtype=np.float32),
                np.empty(0, dtype=np.int32),
            )
        ip, idx, dat = sub.tocsr_arrays(indptr_int64=True)
        if max_tokens is None:
            cap = int((ip[1:] - ip[:-1]).max(initial=0))
            width = max(cap, 1)
        else:
            width = max(int(max_tokens), 0)
        tok_ids = np.empty((B, width), dtype=np.int32)
        tok_vals = np.empty((B, width), dtype=np.float32)
        lengths = np.empty(B, dtype=np.int32)
        idx_i32 = np.ascontiguousarray(idx, dtype=np.int32)
        dat_f32 = np.ascontiguousarray(dat, dtype=np.float32)
        M.pack_csr_tokens(
            B, width, ip, idx_i32, dat_f32, tok_ids, tok_vals, lengths, 1 if truncate_policy == "top_values" else 0
        )
        return TokenBatch(tok_ids, tok_vals, lengths)

    def tocsr(self, copy: bool = False) -> sp.csr_matrix:  # noqa: ARG002
        """Materialize a canonical sorted `scipy.sparse.csr_matrix` (checked against `decode_limit`)."""
        if self._T:
            return self.T.tocsc().T.tocsr()

        R, C = self.shape
        if self.has_offset:
            dense = self.toarray()
            return sp.csr_matrix(dense)

        c_dt, _ = self._resolve_out_kind(self.dtype)
        if self._multi is not None:
            part_csrs: list[tuple[np.ndarray, sp.csr_matrix]] = []
            est_nnz = int(self._store.nnz)
            _memory.check(
                (R + 1) * 8 + est_nnz * (4 + c_dt.itemsize),
                lambda: f"Decoding SSCMMatrix {self.shape} to CSR",
            )
            row_lengths = np.zeros(R, dtype=np.int64)
            for sub, out_r in self._iter_partitions():
                cs_p = sub.tocsr()
                part_csrs.append((out_r, cs_p))
                row_lengths[out_r] = np.diff(cs_p.indptr)
            indptr = np.zeros(R + 1, dtype=np.int64)
            np.cumsum(row_lengths, dtype=np.int64, out=indptr[1:])
            total_nnz = int(indptr[R])
            idx_dt = np.int32 if total_nnz < 0x7FFFFFFF and C < 0x7FFFFFFF else np.int64
            indices = np.empty(total_nnz, dtype=idx_dt)
            data = np.empty(total_nnz, dtype=self.dtype)
            for out_r, cs_p in part_csrs:
                for local_i, dst_r in enumerate(out_r):
                    s0, s1 = int(cs_p.indptr[local_i]), int(cs_p.indptr[local_i + 1])
                    d0 = int(indptr[dst_r])
                    cnt = s1 - s0
                    if cnt > 0:
                        indices[d0 : d0 + cnt] = cs_p.indices[s0:s1]
                        data[d0 : d0 + cnt] = cs_p.data[s0:s1]
            ip_out = indptr.astype(np.int32) if total_nnz < 0x7FFFFFFF else indptr
            return _make_canonical_csr(data, indices, ip_out, (R, C))

        ip_out, indices, data = self._tocsr_raw(indptr_int64=False)
        return _make_canonical_csr(data, indices, ip_out, (R, C))

    def tocsc(self, copy: bool = False) -> sp.csc_matrix:  # noqa: ARG002
        """Materialize a canonical sorted `scipy.sparse.csc_matrix` (checked against `decode_limit`)."""
        if self._T:
            return self.T.tocsr().T.tocsc()

        R, C = self.shape
        if self.has_offset or self._multi is not None:
            return self.tocsr().tocsc()

        nt = get_num_threads()
        c_dt, ok_tag = self._resolve_out_kind(self.dtype)
        cv = self._core_view()
        nz_only = self._pipe.eval_mode != M.EVAL_RAW
        indptr = np.empty(C + 1, dtype=np.int64)
        total_nnz = int(M.to_csc_indptr(cv, nz_only, nt, indptr))

        idx_i64 = 1 if (total_nnz >= 0x7FFFFFFF or R >= 0x7FFFFFFF) else 0
        idx_dt = np.dtype("int64") if idx_i64 else np.dtype("int32")
        need_bytes = indptr.nbytes + total_nnz * (idx_dt.itemsize + c_dt.itemsize)
        _memory.check(
            need_bytes,
            lambda: f"Decoding SSCMMatrix {self.shape} ({total_nnz:,} nnz) to CSC",
        )

        indices = np.empty(total_nnz, dtype=idx_dt)
        data = np.empty(total_nnz, dtype=c_dt)
        if total_nnz > 0:
            M.to_csc_fill(cv, nz_only, indptr, indices, idx_i64, data, ok_tag, nt)
        if c_dt != self.dtype:
            data = data.astype(self.dtype)
        ip_out = indptr.astype(np.int32) if not idx_i64 else indptr
        return sp.csc_matrix((data, indices, ip_out), shape=(R, C))

    def tocoo(self, copy: bool = False) -> sp.coo_matrix:  # noqa: ARG002
        return self.tocsr().tocoo()

    def toarray(self, order: str | None = None, out: np.ndarray | None = None) -> np.ndarray:
        """Materialize a dense 2D `numpy.ndarray` (checked against `decode_limit`)."""
        R, C = self.shape
        col_major = order in ("F", "f")
        dt = self.dtype
        c_dt, ok_tag = self._resolve_out_kind(dt) if not self.has_offset else (np.dtype("float64"), M.OK_F64)

        if out is None:
            _memory.check(
                R * C * max(dt.itemsize, c_dt.itemsize if not self.has_offset else dt.itemsize),
                lambda: f"Decoding SSCMMatrix {self.shape} to dense {dt} array",
            )
            res = np.zeros((R, C), dtype=dt, order="F" if col_major else "C")
        else:
            if out.shape != (R, C):
                raise ValueError(f"out has shape {out.shape}, expected {(R, C)}")
            res = out

        if R == 0 or C == 0:
            res.fill(0)
            return res

        nt = get_num_threads()
        if self._T:
            base = self._base_matrix()
            if out is None and not self.has_offset and base._multi is None and c_dt == dt:
                cv = base._core_view()
                M.to_dense(cv, res.T if col_major else res, ok_tag, not col_major, nt)
                return res
            tmp = base.toarray(order="F" if not col_major else "C")
            res[...] = tmp.T
            return res

        if self._multi is not None:
            for sub, out_r in self._iter_partitions():
                res[out_r] = sub.toarray()
            return res

        if not self.has_offset:
            cv = self._core_view()
            if c_dt == res.dtype and (
                (not col_major and res.flags["C_CONTIGUOUS"]) or (col_major and res.flags["F_CONTIGUOUS"])
            ):
                M.to_dense(cv, res.T if col_major else res, ok_tag, col_major, nt)
                return res
            buf = np.empty((R, C), dtype=c_dt, order="F" if col_major else "C")
            M.to_dense(cv, buf.T if col_major else buf, ok_tag, col_major, nt)
            res[...] = buf
            return res

        # Has additive Offset: evaluate Layer 1 + Layer 2 in bounded row chunks
        cv_f64 = self._core_view(force_f64=True)
        off = self._pipe.offset
        assert off is not None
        step = max(1, min(4096, _memory.chunk_bytes(64 << 20) // max(C * 8, 1)))
        for r0 in range(0, R, step):
            r1 = min(r0 + step, R)
            sub_mat = self[r0:r1]
            sub_cv = sub_mat._core_view(force_f64=True)
            panel = np.empty((r1 - r0, C), dtype=np.float64)
            M.to_dense(sub_cv, panel, M.OK_F64, False, nt)
            panel += off.dense_block(r0, r1)
            res[r0:r1] = panel
        _ = cv_f64
        return res

    def todense(self, order: str | None = None, out: np.ndarray | None = None) -> np.ndarray:
        return self.toarray(order=order, out=out)

    # ------------------------------------------------------------------
    # NumPy `__array_function__` & SpMM / SpMV (`@`, `__rmatmul__`)
    # ------------------------------------------------------------------

    def __array_function__(self, func, types, args, kwargs):  # noqa: ARG002
        fname = func.__name__
        if fname == "sum":
            return self.sum(*args[1:], **kwargs)
        if fname == "mean":
            return self.mean(*args[1:], **kwargs)
        if fname == "var":
            return self.var(*args[1:], **kwargs)
        if fname == "std":
            return self.std(*args[1:], **kwargs)
        if fname in ("amin", "min"):
            return self.min(*args[1:], **kwargs)
        if fname in ("amax", "max"):
            return self.max(*args[1:], **kwargs)
        if fname == "clip":
            return self.clip(*args[1:], **kwargs)
        if fname == "vstack":
            return vstack(*args, **kwargs)
        if fname == "hstack":
            return hstack(*args, **kwargs)
        if fname == "concatenate":
            seq = args[0]
            axis = kwargs.get("axis", args[1] if len(args) > 1 else 0)
            if axis == 0:
                return vstack(seq)
            if axis == 1:
                return hstack(seq)
        return NotImplemented

    def _layer1_matmul(self, D: np.ndarray) -> np.ndarray:
        """Compute Layer-1 `Z @ D` on un-transposed `self` (`D: [C, k]` or `[C]`, `float32` or `float64`)."""
        assert not self._T
        is_1d = D.ndim == 1
        d_dt = (
            np.dtype("float32")
            if (D.dtype == np.float32 and self.dtype == np.float32 and not self.has_offset)
            else np.dtype("float64")
        )
        d2 = np.asarray(D, dtype=d_dt)
        if is_1d:
            d2 = d2.reshape(-1, 1)
        if d2.ndim != 2 or d2.shape[0] != self._base_cols:
            raise ValueError(f"Dimension mismatch in matmul: {self.shape} @ {D.shape}")

        R, C = self._base_rows, self._base_cols
        k = d2.shape[1]
        out = np.zeros((R, k), dtype=d_dt)
        if R == 0 or C == 0 or k == 0:
            return out[:, 0] if is_1d else out

        esz = d_dt.itemsize
        if d2.strides[1] != esz or d2.strides[0] < k * esz or (d2.strides[0] % esz) != 0:
            d2 = np.ascontiguousarray(d2, dtype=d_dt)
        ldd = int(d2.strides[0] // esz)
        tag = M.OK_F32 if d_dt == np.dtype("float32") else M.OK_F64
        nt = get_num_threads()

        if self._multi is not None:
            for sub, out_r in self._iter_partitions():
                y_sub = np.zeros((len(out_r), k), dtype=d_dt)
                cv = sub._core_view(force_f64=(d_dt == np.dtype("float64") and sub.has_offset))
                M.matmul(cv, d2, ldd, k, tag, nt, y_sub, k)
                out[out_r] = y_sub
        else:
            cv = self._core_view(force_f64=(d_dt == np.dtype("float64") and self.has_offset))
            M.matmul(cv, d2, ldd, k, tag, nt, out, k)

        return out[:, 0] if is_1d else out

    def _layer1_rmatmul(self, U: np.ndarray) -> np.ndarray:
        """Compute Layer-1 `Z.T @ U` on un-transposed `self` (`U: [R, k]` or `[R]`, `float32` or `float64`)."""
        assert not self._T
        is_1d = U.ndim == 1
        u_dt = (
            np.dtype("float32")
            if (U.dtype == np.float32 and self.dtype == np.float32 and not self.has_offset)
            else np.dtype("float64")
        )
        u2 = np.asarray(U, dtype=u_dt)
        if is_1d:
            u2 = u2.reshape(-1, 1)
        if u2.ndim != 2 or u2.shape[0] != self._base_rows:
            raise ValueError(f"Dimension mismatch in rmatmul: ({self._base_cols}, {self._base_rows}) @ {U.shape}")

        R, C = self._base_rows, self._base_cols
        k = u2.shape[1]
        out = np.zeros((C, k), dtype=u_dt)
        if R == 0 or C == 0 or k == 0:
            return out[:, 0] if is_1d else out

        esz = u_dt.itemsize
        if u2.strides[1] != esz or u2.strides[0] < k * esz or (u2.strides[0] % esz) != 0:
            u2 = np.ascontiguousarray(u2, dtype=u_dt)
        ldu = int(u2.strides[0] // esz)
        tag = M.OK_F32 if u_dt == np.dtype("float32") else M.OK_F64
        nt = get_num_threads()

        if self._multi is not None:
            for sub, out_r in self._iter_partitions():
                u_sub = np.ascontiguousarray(u2[out_r], dtype=u_dt)
                z_sub = np.zeros((C, k), dtype=u_dt)
                cv = sub._core_view(force_f64=(u_dt == np.dtype("float64") and sub.has_offset))
                M.rmatmul(cv, u_sub, k, k, tag, nt, z_sub, k)
                out += z_sub
        else:
            cv = self._core_view(force_f64=(u_dt == np.dtype("float64") and self.has_offset))
            M.rmatmul(cv, u2, ldu, k, tag, nt, out, k)

        return out[:, 0] if is_1d else out

    @staticmethod
    def _normalize_sparse_matmul_operand(sp_mat: sp.spmatrix | sp.sparray) -> tuple[sp.csr_matrix, bool]:
        """Normalize any 2D numeric/boolean `scipy.sparse` operand to canonical sorted `float64` CSR without source-dtype wraparound or caller mutation."""
        if getattr(sp_mat, "ndim", 2) != 2:
            raise ValueError(
                f"Sparse matrix multiplication requires a 2D scipy.sparse operand, got {sp_mat.ndim}D with shape={sp_mat.shape}"
            )
        orig_dt = np.dtype(sp_mat.dtype)
        if orig_dt.kind not in ("b", "i", "u", "f"):
            raise TypeError(
                f"Sparse matrix multiplication requires a numeric or boolean sparse operand, got dtype={orig_dt}"
            )
        orig_is_f32 = orig_dt == np.dtype("float32")
        if (
            isinstance(sp_mat, (sp.csr_matrix, sp.csr_array))
            and orig_dt == np.dtype("float64")
            and bool(getattr(sp_mat, "has_sorted_indices", False))
            and bool(getattr(sp_mat, "has_canonical_format", False))
        ):
            if isinstance(sp_mat, sp.csr_matrix):
                return sp_mat, False
            csr_wrap = sp.csr_matrix((sp_mat.data, sp_mat.indices, sp_mat.indptr), shape=sp_mat.shape)
            csr_wrap._has_sorted_indices = True
            csr_wrap._has_canonical_format = True
            return csr_wrap, False

        sp_f64 = sp_mat if orig_dt == np.dtype("float64") else sp_mat.astype(np.float64, copy=False)
        csr = sp_f64.tocsr()
        if not bool(getattr(csr, "has_sorted_indices", False)):
            csr = csr.sorted_indices()
        if not bool(getattr(csr, "has_canonical_format", False)):
            if csr is sp_mat:
                csr = csr.copy()
            csr.sum_duplicates()
        if not isinstance(csr, sp.csr_matrix):
            csr_m = sp.csr_matrix((csr.data, csr.indices, csr.indptr), shape=csr.shape)
            csr_m._has_sorted_indices = True
            csr_m._has_canonical_format = True
            return csr_m, orig_is_f32
        return csr, orig_is_f32

    @staticmethod
    def _resolve_sparse_matmul_dtype(self_dt: np.dtype, other_is_f32: bool, dtype: Any) -> np.dtype:
        if dtype is None:
            return np.dtype("float32") if (self_dt == np.dtype("float32") and other_is_f32) else np.dtype("float64")
        dt = np.dtype(dtype)
        if dt not in (np.dtype("float32"), np.dtype("float64")):
            raise TypeError(
                f"Unsupported sparse matrix multiplication output dtype {dt!r}; "
                "supported output dtypes are float32 and float64."
            )
        return dt

    @staticmethod
    def _quantize_sparse_operand_for_target(w_csr: sp.csr_matrix, target_dt: np.dtype) -> sp.csr_matrix:
        """Round coalesced `float64` sparse operand coefficients once to `target_dt` before kernel dispatch."""
        if target_dt != np.dtype("float32") or w_csr.nnz == 0:
            return w_csr
        with np.errstate(over="ignore"):
            q_dat = w_csr.data.astype(np.float32).astype(np.float64)
        q_csr = sp.csr_matrix((q_dat, w_csr.indices.copy(), w_csr.indptr.copy()), shape=w_csr.shape)
        q_csr._has_sorted_indices = True
        if bool(np.all(q_dat != 0.0)):
            q_csr._has_canonical_format = True
        else:
            q_csr.eliminate_zeros()
        return q_csr

    @staticmethod
    def _dense_in_matmul_band(arr: np.ndarray, out_dt: np.dtype) -> bool:
        if arr.size == 0:
            return True
        is_f32 = out_dt == np.dtype("float32")
        if arr.dtype.kind in ("b", "i", "u"):
            if not is_f32 or arr.dtype.itemsize <= 4:
                return True
        hi_band = 2.0**40 if is_f32 else 2.0**450
        lo_band = 2.0**-40 if is_f32 else 2.0**-450
        if arr.dtype.kind == "f":
            finfo = np.finfo(arr.dtype)
            if hi_band >= float(finfo.max) and lo_band <= float(finfo.smallest_subnormal):
                return bool(np.all(np.isfinite(arr)))
            hi_s = arr.dtype.type(hi_band)
            lo_s = arr.dtype.type(lo_band)
            af = np.abs(arr)
            return bool(np.all(np.isfinite(arr) & (af <= hi_s) & ((af == 0) | (af >= lo_s))))
        af = np.abs(arr.astype(np.float64, copy=False))
        return bool(np.all(np.isfinite(af) & (af <= hi_band) & ((af == 0) | (af >= lo_band))))

    def _decode_base_chunk_csr_arrays(
        self, r0: int, r1: int, out_dt: np.dtype
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        """Decode rows `r0:r1` of un-transposed offset-free `self` into sorted CSR `(indptr, indices, data)` without calling `.tocsr()`."""
        assert not self._T and not self.has_offset
        sub_chunk = self[r0:r1]
        if sub_chunk._multi is None:
            ip, idx, dat = sub_chunk._tocsr_raw(indptr_int64=True)
            return ip, idx, dat.astype(out_dt, copy=False)
        nr = r1 - r0
        parts_raw: list[tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]] = []
        row_lens = np.zeros(nr, dtype=np.int64)
        for p_sub, out_r in sub_chunk._iter_partitions():
            if len(out_r) == 0:
                continue
            p_ip, p_idx, p_dat = p_sub._tocsr_raw(indptr_int64=True)
            parts_raw.append((out_r, p_ip, p_idx, p_dat.astype(out_dt, copy=False)))
            row_lens[out_r] = np.diff(p_ip)
        ip = np.zeros(nr + 1, dtype=np.int64)
        np.cumsum(row_lens, dtype=np.int64, out=ip[1:])
        tot_nnz = int(ip[nr])
        idx = np.empty(tot_nnz, dtype=np.int64)
        dat = np.empty(tot_nnz, dtype=out_dt)
        for out_r, p_ip, p_idx, p_dat_c in parts_raw:
            for loc_i, dst_r in enumerate(out_r):
                s0, s1 = int(p_ip[loc_i]), int(p_ip[loc_i + 1])
                cnt = s1 - s0
                if cnt > 0:
                    d0 = int(ip[dst_r])
                    idx[d0 : d0 + cnt] = p_idx[s0:s1]
                    dat[d0 : d0 + cnt] = p_dat_c[s0:s1]
        return ip, idx, dat

    def _eval_base_chunk_combined_dense(self, r0: int, r1: int, out_dt: np.dtype) -> np.ndarray:
        """Evaluate rows `r0:r1` of un-transposed offset-bearing `self` in 106-bit `(Z + Offset)` before rounding to `out_dt`."""
        from ._matrix_stats import _eval_block_106

        assert not self._T
        sub_chunk = self[r0:r1]
        nr = r1 - r0
        bC = self._base_cols
        if sub_chunk._multi is None:
            p_z = sub_chunk._pipe.layer1_f64_pipeline(max_value=int(sub_chunk._store.max_value))
            z_sub = SSCMMatrix._from_parts(sub_chunk._store, p_z, row_idx=sub_chunk._row_idx, col_idx=sub_chunk._col_idx)
            hi_b, lo_b = _eval_block_106(z_sub, sub_chunk._pipe.offset, 0, nr)
            return (hi_b + lo_b).astype(out_dt, copy=False)
        blk = np.empty((nr, bC), dtype=out_dt)
        for p_sub, out_r in sub_chunk._iter_partitions():
            if len(out_r) == 0:
                continue
            p_z = p_sub._pipe.layer1_f64_pipeline(max_value=int(p_sub._store.max_value))
            z_sub = SSCMMatrix._from_parts(p_sub._store, p_z, row_idx=p_sub._row_idx, col_idx=p_sub._col_idx)
            hi_b, lo_b = _eval_block_106(z_sub, p_sub._pipe.offset, 0, len(out_r))
            blk[out_r] = (hi_b + lo_b).astype(out_dt, copy=False)
        return blk

    def _matmul_oob_dense(self, B: np.ndarray, out_dt: np.dtype) -> np.ndarray:
        """Sequential logical-inner-dimension fallback for out-of-band dense `self @ B`."""
        is_1d = B.ndim == 1
        R, C = self.shape
        b2 = np.asarray(B, dtype=out_dt)
        if is_1d:
            b2 = b2.reshape(C, 1)
        K = int(b2.shape[1])
        out = np.zeros((R, K), dtype=out_dt)
        if R == 0 or C == 0 or K == 0:
            return out[:, 0] if is_1d else out

        if not self.has_offset and not self._T:
            res_l1 = self._layer1_matmul(b2)
            res = res_l1.astype(out_dt, copy=False)
            return res[:, 0] if is_1d else res

        if not self.has_offset and self._T:
            base = self._base_matrix()
            step = 1024
            for t0 in range(0, C, step):
                t1 = min(t0 + step, C)
                ip, idx, dat = base._decode_base_chunk_csr_arrays(t0, t1, out_dt)
                for t_loc in range(t1 - t0):
                    p0, p1 = int(ip[t_loc]), int(ip[t_loc + 1])
                    if p0 < p1:
                        cols = idx[p0:p1]
                        vals = dat[p0:p1][:, None]
                        out[cols, :] += vals * b2[t0 + t_loc : t0 + t_loc + 1, :]
            return out[:, 0] if is_1d else out

        if not self._T:
            step = max(1, min(R, (8 << 20) // max(C * 8, 1)))
            for r0 in range(0, R, step):
                r1 = min(r0 + step, R)
                blk = self._eval_base_chunk_combined_dense(r0, r1, out_dt)
                y_blk = np.zeros((r1 - r0, K), dtype=out_dt)
                for t in range(C):
                    y_blk += blk[:, t : t + 1] * b2[t : t + 1, :]
                out[r0:r1, :] = y_blk
            return out[:, 0] if is_1d else out

        base = self._base_matrix()
        step = max(1, min(C, (8 << 20) // max(R * 8, 1)))
        for t0 in range(0, C, step):
            t1 = min(t0 + step, C)
            blk = base._eval_base_chunk_combined_dense(t0, t1, out_dt)
            for t_loc in range(t1 - t0):
                out += blk[t_loc : t_loc + 1, :].T * b2[t0 + t_loc : t0 + t_loc + 1, :]
        return out[:, 0] if is_1d else out

    def _matmul_oob_sparse_dense(self, w_csr: sp.csr_matrix, out_dt: np.dtype) -> np.ndarray:
        """Sequential logical-inner-dimension fallback for out-of-band sparse-RHS `self @ w_csr -> dense`."""
        R, C = self.shape
        K = int(w_csr.shape[1])
        out = np.zeros((R, K), dtype=out_dt)
        if R == 0 or C == 0 or K == 0 or w_csr.nnz == 0:
            return out
        if not self.has_offset and not self._T:
            return self._layer1_matmul_sparse(w_csr, out_dt=out_dt).astype(out_dt, copy=False)

        w_ip = w_csr.indptr
        w_idx = w_csr.indices
        w_dat = w_csr.data.astype(out_dt, copy=False)
        if not self.has_offset and self._T:
            base = self._base_matrix()
            step = 1024
            for t0 in range(0, C, step):
                t1 = min(t0 + step, C)
                if int(w_ip[t0]) == int(w_ip[t1]):
                    continue
                ip, idx, dat = base._decode_base_chunk_csr_arrays(t0, t1, out_dt)
                for t_loc in range(t1 - t0):
                    q0, q1 = int(w_ip[t0 + t_loc]), int(w_ip[t0 + t_loc + 1])
                    if q0 >= q1:
                        continue
                    p0, p1 = int(ip[t_loc]), int(ip[t_loc + 1])
                    if p0 >= p1:
                        continue
                    a_cols = idx[p0:p1]
                    a_vals = dat[p0:p1]
                    b_cols = w_idx[q0:q1]
                    b_vals = w_dat[q0:q1]
                    out[np.ix_(a_cols, b_cols)] += a_vals[:, None] * b_vals[None, :]
            return out

        if not self._T:
            step = max(1, min(R, (8 << 20) // max(C * 8, 1)))
            for r0 in range(0, R, step):
                r1 = min(r0 + step, R)
                blk = self._eval_base_chunk_combined_dense(r0, r1, out_dt)
                y_blk = np.zeros((r1 - r0, K), dtype=out_dt)
                for t in range(C):
                    q0, q1 = int(w_ip[t]), int(w_ip[t + 1])
                    if q0 < q1:
                        b_cols = w_idx[q0:q1]
                        b_vals = w_dat[q0:q1][None, :]
                        y_blk[:, b_cols] += blk[:, t : t + 1] * b_vals
                out[r0:r1, :] = y_blk
            return out

        base = self._base_matrix()
        step = max(1, min(C, (8 << 20) // max(R * 8, 1)))
        for t0 in range(0, C, step):
            t1 = min(t0 + step, C)
            if int(w_ip[t0]) == int(w_ip[t1]):
                continue
            blk = base._eval_base_chunk_combined_dense(t0, t1, out_dt)
            for t_loc in range(t1 - t0):
                q0, q1 = int(w_ip[t0 + t_loc]), int(w_ip[t0 + t_loc + 1])
                if q0 < q1:
                    b_cols = w_idx[q0:q1]
                    b_vals = w_dat[q0:q1][None, :]
                    out[:, b_cols] += blk[t_loc : t_loc + 1, :].T * b_vals
        return out

    def _matmul_oob_sparse_csr(self, m_csr: sp.csr_matrix, c_dt: np.dtype) -> sp.csr_matrix:
        """Sequential logical-inner-dimension fallback for out-of-band `self @ m_csr -> csr_matrix`."""
        assert not self.has_offset
        R, C = self.shape
        K = int(m_csr.shape[1])
        if R == 0 or C == 0 or K == 0 or m_csr.nnz == 0:
            return sp.csr_matrix((R, K), dtype=c_dt)
        m_ip = m_csr.indptr
        m_idx = m_csr.indices
        m_dat = m_csr.data.astype(c_dt, copy=False)
        is_f32 = c_dt == np.dtype("float32")
        f32 = np.float32

        if not self._T:
            out_indptr = np.zeros(R + 1, dtype=np.int64)
            cols_list: list[int] = []
            vals_list: list[Any] = []
            step = 1024
            for r0 in range(0, R, step):
                r1 = min(r0 + step, R)
                a_ip, a_idx, a_dat = self._decode_base_chunk_csr_arrays(r0, r1, c_dt)
                for r_loc in range(r1 - r0):
                    p0, p1 = int(a_ip[r_loc]), int(a_ip[r_loc + 1])
                    if p0 >= p1:
                        continue
                    row_acc: dict[int, Any] = {}
                    for p in range(p0, p1):
                        co = int(a_idx[p])
                        av = f32(a_dat[p]) if is_f32 else float(a_dat[p])
                        if av == 0.0:
                            continue
                        for q in range(int(m_ip[co]), int(m_ip[co + 1])):
                            jc = int(m_idx[q])
                            prod = f32(av * f32(m_dat[q])) if is_f32 else (av * float(m_dat[q]))
                            prev = row_acc.get(jc)
                            row_acc[jc] = prod if prev is None else (f32(prev + prod) if is_f32 else (prev + prod))
                    kept_c = sorted(jc for jc, v in row_acc.items() if v != 0.0)
                    cols_list.extend(kept_c)
                    vals_list.extend(row_acc[jc] for jc in kept_c)
                    out_indptr[r0 + r_loc + 1] = len(kept_c)
            np.cumsum(out_indptr, dtype=np.int64, out=out_indptr)
        else:
            base = self._base_matrix()
            rows_acc: list[dict[int, Any]] = [{} for _ in range(R)]
            step = 1024
            for t0 in range(0, C, step):
                t1 = min(t0 + step, C)
                if int(m_ip[t0]) == int(m_ip[t1]):
                    continue
                a_ip, a_idx, a_dat = base._decode_base_chunk_csr_arrays(t0, t1, c_dt)
                for t_loc in range(t1 - t0):
                    q0, q1 = int(m_ip[t0 + t_loc]), int(m_ip[t0 + t_loc + 1])
                    if q0 >= q1:
                        continue
                    p0, p1 = int(a_ip[t_loc]), int(a_ip[t_loc + 1])
                    if p0 >= p1:
                        continue
                    for p in range(p0, p1):
                        ri = int(a_idx[p])
                        av = f32(a_dat[p]) if is_f32 else float(a_dat[p])
                        if av == 0.0:
                            continue
                        rdict = rows_acc[ri]
                        for q in range(q0, q1):
                            jc = int(m_idx[q])
                            prod = f32(av * f32(m_dat[q])) if is_f32 else (av * float(m_dat[q]))
                            prev = rdict.get(jc)
                            rdict[jc] = prod if prev is None else (f32(prev + prod) if is_f32 else (prev + prod))
            out_indptr = np.zeros(R + 1, dtype=np.int64)
            cols_list = []
            vals_list = []
            for ri, rdict in enumerate(rows_acc):
                if rdict:
                    kept_c = sorted(jc for jc, v in rdict.items() if v != 0.0)
                    cols_list.extend(kept_c)
                    vals_list.extend(rdict[jc] for jc in kept_c)
                    out_indptr[ri + 1] = len(kept_c)
            np.cumsum(out_indptr, dtype=np.int64, out=out_indptr)

        tot_nnz = int(out_indptr[-1])
        use_i64 = tot_nnz > int(np.iinfo(np.int32).max) or K > int(np.iinfo(np.int32).max)
        idx_dt = np.int64 if use_i64 else np.int32
        ip_arr = out_indptr if use_i64 else out_indptr.astype(np.int32)
        idx_arr = np.array(cols_list, dtype=idx_dt)
        dat_arr = np.array(vals_list, dtype=c_dt)
        return _make_canonical_csr(dat_arr, idx_arr, ip_arr, (R, K))

    def _layer1_matmul_sparse(
        self, W: sp.spmatrix | sp.sparray, *, out_dt: np.dtype | None = None
    ) -> np.ndarray:
        """Compute dense `[R, k]` Layer-1 product `Z @ W_sparse` without materializing `Z`."""
        assert not self._T
        w_csr, orig_is_f32 = self._normalize_sparse_matmul_operand(W)
        if w_csr.shape[0] != self._base_cols:
            raise ValueError(f"Dimension mismatch in matmul_sparse: {self.shape} @ {w_csr.shape}")
        R, C = self._base_rows, self._base_cols
        k = int(w_csr.shape[1])
        d_dt = (
            out_dt
            if out_dt is not None
            else (
                np.dtype("float32")
                if (orig_is_f32 and self.dtype == np.float32 and not self.has_offset)
                else np.dtype("float64")
            )
        )
        out = np.zeros((R, k), dtype=d_dt)
        if R == 0 or C == 0 or k == 0 or w_csr.nnz == 0:
            return out

        ip = np.ascontiguousarray(w_csr.indptr, dtype=np.int64)
        idx = np.ascontiguousarray(w_csr.indices, dtype=np.int32)
        dat = np.ascontiguousarray(w_csr.data, dtype=np.float64)
        w_nnz = int(len(dat))
        tag = M.OK_F32 if d_dt == np.dtype("float32") else M.OK_F64
        nt = get_num_threads()

        if self._multi is not None:
            for sub, out_r in self._iter_partitions():
                y_sub = np.zeros((len(out_r), k), dtype=d_dt)
                cv = sub._core_view(force_f64=(d_dt == np.dtype("float64") and sub.has_offset))
                M.matmul_sparse(cv, ip, idx, dat, w_nnz, k, tag, nt, y_sub, k)
                out[out_r] = y_sub
        else:
            cv = self._core_view(force_f64=(d_dt == np.dtype("float64") and self.has_offset))
            M.matmul_sparse(cv, ip, idx, dat, w_nnz, k, tag, nt, out, k)
        return out

    def _layer1_rmatmul_sparse(
        self, W: sp.spmatrix | sp.sparray, *, out_dt: np.dtype | None = None
    ) -> np.ndarray:
        """Compute dense `[M_w, C]` Layer-1 product `W_sparse @ Z` without materializing `Z`."""
        assert not self._T
        w_csr, orig_is_f32 = self._normalize_sparse_matmul_operand(W)
        if w_csr.shape[1] != self._base_rows:
            raise ValueError(f"Dimension mismatch in rmatmul_sparse: {w_csr.shape} @ {self.shape}")
        R, C = self._base_rows, self._base_cols
        m_rows = int(w_csr.shape[0])
        d_dt = (
            out_dt
            if out_dt is not None
            else (
                np.dtype("float32")
                if (orig_is_f32 and self.dtype == np.float32 and not self.has_offset)
                else np.dtype("float64")
            )
        )
        out = np.zeros((m_rows, C), dtype=d_dt)
        if m_rows == 0 or R == 0 or C == 0 or w_csr.nnz == 0:
            return out

        tag = M.OK_F32 if d_dt == np.dtype("float32") else M.OK_F64
        nt = get_num_threads()

        if self._multi is not None:
            for sub, out_r in self._iter_partitions():
                w_sub, _ = self._normalize_sparse_matmul_operand(w_csr[:, out_r])
                if w_sub.nnz == 0:
                    continue
                ip_s = np.ascontiguousarray(w_sub.indptr, dtype=np.int64)
                idx_s = np.ascontiguousarray(w_sub.indices, dtype=np.int32)
                dat_s = np.ascontiguousarray(w_sub.data, dtype=np.float64)
                y_sub = np.zeros((m_rows, C), dtype=d_dt)
                cv = sub._core_view(force_f64=(d_dt == np.dtype("float64") and sub.has_offset))
                M.rmatmul_sparse(cv, m_rows, ip_s, idx_s, dat_s, int(len(dat_s)), tag, nt, y_sub, C)
                out += y_sub
        else:
            ip = np.ascontiguousarray(w_csr.indptr, dtype=np.int64)
            idx = np.ascontiguousarray(w_csr.indices, dtype=np.int32)
            dat = np.ascontiguousarray(w_csr.data, dtype=np.float64)
            cv = self._core_view(force_f64=(d_dt == np.dtype("float64") and self.has_offset))
            M.rmatmul_sparse(cv, m_rows, ip, idx, dat, int(len(dat)), tag, nt, out, C)
        return out

    @staticmethod
    def _assemble_csr_from_c(
        nrows: int,
        ncols: int,
        indptr: np.ndarray,
        idx_sb: Any,
        is_i64: int,
        dat_sb: Any,
        c_dt: np.dtype,
    ) -> sp.csr_matrix:
        nnz = int(indptr[-1]) if len(indptr) > 0 else 0
        use_i64 = bool(is_i64) or nnz > int(np.iinfo(np.int32).max) or ncols > int(np.iinfo(np.int32).max)
        ip = indptr if use_i64 else indptr.astype(np.int32)
        idx_raw_dt = np.dtype("int64") if is_i64 else np.dtype("int32")
        indices = np.frombuffer(idx_sb, dtype=idx_raw_dt, count=nnz)
        if use_i64 and not is_i64:
            indices = indices.astype(np.int64)
        data = np.frombuffer(dat_sb, dtype=c_dt, count=nnz)
        csr = sp.csr_matrix((data, indices, ip), shape=(nrows, ncols))
        csr._has_sorted_indices = True
        csr._has_canonical_format = True
        return csr

    def _layer1_matmul_sparse_csr(self, M_sp: sp.spmatrix | sp.sparray, c_dt: np.dtype) -> sp.csr_matrix:
        """Compute canonical CSR `Z @ M_sparse` directly from compressed SSCM tiles via Gustavson SPA."""
        assert not self._T and not self.has_offset
        m_csr, _ = self._normalize_sparse_matmul_operand(M_sp)
        if m_csr.shape[0] != self._base_cols:
            raise ValueError(f"Dimension mismatch in matmul_sparse_csr: {self.shape} @ {m_csr.shape}")
        R, C = self._base_rows, self._base_cols
        k = int(m_csr.shape[1])
        if R == 0 or C == 0 or k == 0 or m_csr.nnz == 0:
            return sp.csr_matrix((R, k), dtype=c_dt)

        ip = np.ascontiguousarray(m_csr.indptr, dtype=np.int64)
        idx = np.ascontiguousarray(m_csr.indices, dtype=np.int32)
        dat = np.ascontiguousarray(m_csr.data, dtype=np.float64)
        m_nnz = int(len(dat))
        tag = M.OK_F32 if c_dt == np.dtype("float32") else M.OK_F64
        nt = get_num_threads()

        if self._multi is not None:
            parts: list[sp.csr_matrix] = []
            row_order_parts: list[np.ndarray] = []
            for sub, out_r in self._iter_partitions():
                nr = len(out_r)
                out_ip_s = np.zeros(nr + 1, dtype=np.int64)
                cv = sub._core_view(force_f64=False)
                idx_sb, dat_sb, is_i64 = M.matmul_sparse_csr(cv, ip, idx, dat, m_nnz, k, tag, nt, out_ip_s)
                parts.append(self._assemble_csr_from_c(nr, k, out_ip_s, idx_sb, is_i64, dat_sb, c_dt))
                row_order_parts.append(out_r)
            stacked = sp.vstack(parts, format="csr", dtype=c_dt)
            perm = np.concatenate(row_order_parts)
            inv_perm = np.empty_like(perm)
            inv_perm[perm] = np.arange(R, dtype=np.int64)
            res = stacked[inv_perm].tocsr()
            res.sort_indices()
            return res

        out_ip = np.zeros(R + 1, dtype=np.int64)
        cv = self._core_view(force_f64=False)
        idx_sb, dat_sb, is_i64 = M.matmul_sparse_csr(cv, ip, idx, dat, m_nnz, k, tag, nt, out_ip)
        return self._assemble_csr_from_c(R, k, out_ip, idx_sb, is_i64, dat_sb, c_dt)

    def _layer1_rmatmul_sparse_csr(self, W_sp: sp.spmatrix | sp.sparray, c_dt: np.dtype) -> sp.csr_matrix:
        """Compute canonical CSR `W_sparse @ Z` directly from compressed SSCM tiles via Gustavson SPA."""
        assert not self._T and not self.has_offset
        w_csr, _ = self._normalize_sparse_matmul_operand(W_sp)
        if w_csr.shape[1] != self._base_rows:
            raise ValueError(f"Dimension mismatch in rmatmul_sparse_csr: {w_csr.shape} @ {self.shape}")
        R, C = self._base_rows, self._base_cols
        m_rows = int(w_csr.shape[0])
        if m_rows == 0 or R == 0 or C == 0 or w_csr.nnz == 0:
            return sp.csr_matrix((m_rows, C), dtype=c_dt)

        tag = M.OK_F32 if c_dt == np.dtype("float32") else M.OK_F64
        nt = get_num_threads()

        if self._multi is not None:
            acc_csr: sp.csr_matrix | None = None
            for sub, out_r in self._iter_partitions():
                w_sub, _ = self._normalize_sparse_matmul_operand(w_csr[:, out_r])
                if w_sub.nnz == 0:
                    continue
                ip_s = np.ascontiguousarray(w_sub.indptr, dtype=np.int64)
                idx_s = np.ascontiguousarray(w_sub.indices, dtype=np.int32)
                dat_s = np.ascontiguousarray(w_sub.data, dtype=np.float64)
                out_ip_s = np.zeros(m_rows + 1, dtype=np.int64)
                cv = sub._core_view(force_f64=False)
                idx_sb, dat_sb, is_i64 = M.rmatmul_sparse_csr(
                    cv, m_rows, ip_s, idx_s, dat_s, int(len(dat_s)), tag, nt, out_ip_s
                )
                part_csr = self._assemble_csr_from_c(m_rows, C, out_ip_s, idx_sb, is_i64, dat_sb, c_dt)
                acc_csr = part_csr if acc_csr is None else (acc_csr + part_csr).tocsr()
            if acc_csr is None:
                return sp.csr_matrix((m_rows, C), dtype=c_dt)
            acc_csr.sort_indices()
            return acc_csr.astype(c_dt, copy=False)

        ip = np.ascontiguousarray(w_csr.indptr, dtype=np.int64)
        idx = np.ascontiguousarray(w_csr.indices, dtype=np.int32)
        dat = np.ascontiguousarray(w_csr.data, dtype=np.float64)
        out_ip = np.zeros(m_rows + 1, dtype=np.int64)
        cv = self._core_view(force_f64=False)
        idx_sb, dat_sb, is_i64 = M.rmatmul_sparse_csr(cv, m_rows, ip, idx, dat, int(len(dat)), tag, nt, out_ip)
        return self._assemble_csr_from_c(m_rows, C, out_ip, idx_sb, is_i64, dat_sb, c_dt)

    def matmul_sparse_csr(self, other: sp.spmatrix | sp.sparray, *, dtype: Any = None) -> sp.csr_matrix:
        """Compute sparse `self @ other` -> canonical `scipy.sparse.csr_matrix` with zero `tocsr()` or dense `[R, K]`."""
        if not sp.issparse(other):
            raise TypeError(f"matmul_sparse_csr requires a scipy.sparse matrix/array, got {type(other)!r}")
        if getattr(other, "ndim", 2) != 2:
            raise ValueError(
                f"Sparse matrix multiplication requires a 2D scipy.sparse operand, got {other.ndim}D with shape={other.shape}"
            )
        if other.shape[0] != self.shape[1]:
            raise ValueError(f"matmul_sparse_csr shape mismatch: {self.shape} @ {other.shape}")
        if self.has_offset:
            raise ValueError(
                "matmul_sparse_csr requires a sparse (offset-free) SSCMMatrix; "
                "use X.matmul_sparse(M, dense=True) or X @ M for matrices with an implicit dense Offset."
            )
        m_csr, orig_is_f32 = self._normalize_sparse_matmul_operand(other)
        c_dt = self._resolve_sparse_matmul_dtype(self.dtype, orig_is_f32, dtype)
        m_csr = self._quantize_sparse_operand_for_target(m_csr, c_dt)
        if not (self._in_matmul_band(c_dt) and self._dense_in_matmul_band(m_csr.data, c_dt)):
            return self._matmul_oob_sparse_csr(m_csr, c_dt)
        if self._T:
            base = self._base_matrix()
            res_t = base._layer1_rmatmul_sparse_csr(m_csr.T, c_dt)
            res = res_t.T.tocsr()
            res.sort_indices()
        else:
            res = self._layer1_matmul_sparse_csr(m_csr, c_dt)
        return res if res.dtype == c_dt else res.astype(c_dt)

    def rmatmul_sparse_csr(self, other: sp.spmatrix | sp.sparray, *, dtype: Any = None) -> sp.csr_matrix:
        """Compute sparse `other @ self` -> canonical `scipy.sparse.csr_matrix` with zero `tocsr()` or dense `[M, C]`."""
        if not sp.issparse(other):
            raise TypeError(f"rmatmul_sparse_csr requires a scipy.sparse matrix/array, got {type(other)!r}")
        if getattr(other, "ndim", 2) != 2:
            raise ValueError(
                f"Sparse matrix multiplication requires a 2D scipy.sparse operand, got {other.ndim}D with shape={other.shape}"
            )
        if other.shape[1] != self.shape[0]:
            raise ValueError(f"rmatmul_sparse_csr shape mismatch: {other.shape} @ {self.shape}")
        if self.has_offset:
            raise ValueError(
                "rmatmul_sparse_csr requires a sparse (offset-free) SSCMMatrix; "
                "use X.rmatmul_sparse(W, dense=True) or W @ X for matrices with an implicit dense Offset."
            )
        w_csr, orig_is_f32 = self._normalize_sparse_matmul_operand(other)
        c_dt = self._resolve_sparse_matmul_dtype(self.dtype, orig_is_f32, dtype)
        w_csr = self._quantize_sparse_operand_for_target(w_csr, c_dt)
        if not (self._in_matmul_band(c_dt) and self._dense_in_matmul_band(w_csr.data, c_dt)):
            w_t_csr, _ = self._normalize_sparse_matmul_operand(w_csr.T)
            res_t = self.T._matmul_oob_sparse_csr(w_t_csr, c_dt)
            res = res_t.T.tocsr()
            res.sort_indices()
            return res if res.dtype == c_dt else res.astype(c_dt)
        if self._T:
            base = self._base_matrix()
            res_t = base._layer1_matmul_sparse_csr(w_csr.T, c_dt)
            res = res_t.T.tocsr()
            res.sort_indices()
        else:
            res = self._layer1_rmatmul_sparse_csr(w_csr, c_dt)
        return res if res.dtype == c_dt else res.astype(c_dt)

    def matmul_sparse(
        self,
        other: sp.spmatrix | sp.sparray,
        *,
        dense: bool = True,
        dtype: Any = None,
    ) -> np.ndarray | sp.csr_matrix:
        """Compute `self @ W_sparse` directly from compressed records without materializing `self.tocsr()`."""
        if not sp.issparse(other):
            return self.__matmul__(other)
        if not dense:
            return self.matmul_sparse_csr(other, dtype=dtype)
        if getattr(other, "ndim", 2) != 2:
            raise ValueError(
                f"Sparse matrix multiplication requires a 2D scipy.sparse operand, got {other.ndim}D with shape={other.shape}"
            )
        if other.shape[0] != self.shape[1]:
            raise ValueError(f"matmul shape mismatch: {self.shape} @ {other.shape}")
        w_csr, orig_is_f32 = self._normalize_sparse_matmul_operand(other)
        out_dt = self._resolve_sparse_matmul_dtype(self.dtype, orig_is_f32, dtype)
        w_csr = self._quantize_sparse_operand_for_target(w_csr, out_dt)
        c_dt = np.dtype("float32") if (out_dt == np.dtype("float32") and not self.has_offset) else np.dtype("float64")
        if not (self._in_matmul_band(c_dt) and self._dense_in_matmul_band(w_csr.data, c_dt)):
            return self._matmul_oob_sparse_dense(w_csr, c_dt).astype(out_dt, copy=False)
        if self._T:
            base = self._base_matrix()
            res_t = base._layer1_rmatmul_sparse(w_csr.T, out_dt=c_dt)
            res = np.ascontiguousarray(res_t.T)
            if base.has_offset:
                res = res.astype(np.float64, copy=False)
                for sub, out_r in base._iter_partitions():
                    if sub._pipe.offset is not None:
                        res += sub._pipe.offset.rmatmat(w_csr[out_r, :])
            return res.astype(out_dt, copy=False)
        res = self._layer1_matmul_sparse(w_csr, out_dt=c_dt)
        if self.has_offset:
            res = res.astype(np.float64, copy=False)
            for sub, out_r in self._iter_partitions():
                if sub._pipe.offset is not None:
                    res[out_r, :] += sub._pipe.offset.matmat(w_csr)
        return res.astype(out_dt, copy=False)

    def rmatmul_sparse(
        self,
        other: sp.spmatrix | sp.sparray,
        *,
        dense: bool = True,
        dtype: Any = None,
    ) -> np.ndarray | sp.csr_matrix:
        """Compute `W_sparse @ self` directly from compressed records without materializing `self.tocsr()`."""
        if not sp.issparse(other):
            return self.__rmatmul__(other)
        if not dense:
            return self.rmatmul_sparse_csr(other, dtype=dtype)
        if getattr(other, "ndim", 2) != 2:
            raise ValueError(
                f"Sparse matrix multiplication requires a 2D scipy.sparse operand, got {other.ndim}D with shape={other.shape}"
            )
        if other.shape[1] != self.shape[0]:
            raise ValueError(f"rmatmul shape mismatch: {other.shape} @ {self.shape}")
        w_csr, orig_is_f32 = self._normalize_sparse_matmul_operand(other)
        out_dt = self._resolve_sparse_matmul_dtype(self.dtype, orig_is_f32, dtype)
        w_csr = self._quantize_sparse_operand_for_target(w_csr, out_dt)
        c_dt = np.dtype("float32") if (out_dt == np.dtype("float32") and not self.has_offset) else np.dtype("float64")
        if not (self._in_matmul_band(c_dt) and self._dense_in_matmul_band(w_csr.data, c_dt)):
            w_t_csr, _ = self._normalize_sparse_matmul_operand(w_csr.T)
            res_t = self.T._matmul_oob_sparse_dense(w_t_csr, c_dt)
            return np.ascontiguousarray(res_t.T).astype(out_dt, copy=False)
        if self._T:
            base = self._base_matrix()
            return np.ascontiguousarray(base.matmul_sparse(w_csr.T, dense=True, dtype=out_dt).T)
        res = self._layer1_rmatmul_sparse(w_csr, out_dt=c_dt)
        if self.has_offset:
            res = res.astype(np.float64, copy=False)
            for sub, out_r in self._iter_partitions():
                if sub._pipe.offset is not None:
                    res += sub._pipe.offset.rmatmat(w_csr[:, out_r].T).T
        return res.astype(out_dt, copy=False)

    def __matmul__(self, other) -> np.ndarray:
        if sp.issparse(other):
            return self.matmul_sparse(other)  # type: ignore[return-value]
        arr = np.asarray(other)
        if arr.dtype.kind not in ("b", "i", "u", "f"):
            raise TypeError(f"Matrix multiplication requires a numeric or boolean operand, got dtype={arr.dtype}")
        if arr.ndim not in (1, 2):
            raise ValueError(f"SSCMMatrix @ other requires a 1D or 2D array, got {arr.ndim}D")
        if arr.shape[0] != self.shape[1]:
            raise ValueError(f"matmul shape mismatch: {self.shape} @ {arr.shape}")

        out_dt = (
            np.dtype("float32")
            if (self.dtype == np.dtype("float32") and arr.dtype == np.dtype("float32"))
            else np.dtype("float64")
        )
        if not (self._in_matmul_band(out_dt) and self._dense_in_matmul_band(arr, out_dt)):
            return self._matmul_oob_dense(arr, out_dt)

        if self._T:
            base = self._base_matrix()
            res = base._layer1_rmatmul(arr)
            if base.has_offset:
                res = res.astype(np.float64, copy=False)
                for sub, out_r in base._iter_partitions():
                    if sub._pipe.offset is not None:
                        sub_in = arr[out_r] if arr.ndim == 1 else arr[out_r, :]
                        res = res + sub._pipe.offset.rmatmat(sub_in)
            return res.astype(out_dt, copy=False)

        res = self._layer1_matmul(arr)
        if self.has_offset:
            res = res.astype(np.float64, copy=False)
            for sub, out_r in self._iter_partitions():
                if sub._pipe.offset is not None:
                    term = sub._pipe.offset.matmat(arr)
                    if arr.ndim == 1:
                        res[out_r] += term
                    else:
                        res[out_r, :] += term
        return res.astype(out_dt, copy=False)

    def __rmatmul__(self, other) -> np.ndarray:
        if sp.issparse(other):
            return self.rmatmul_sparse(other)  # type: ignore[return-value]
        arr = np.asarray(other)
        if arr.ndim == 1:
            if len(arr) != self.shape[0]:
                raise ValueError(f"rmatmul shape mismatch: {arr.shape} @ {self.shape}")
            return self.T.__matmul__(arr)
        if arr.ndim == 2:
            if arr.shape[1] != self.shape[0]:
                raise ValueError(f"rmatmul shape mismatch: {arr.shape} @ {self.shape}")
            return (self.T.__matmul__(arr.T)).T
        raise ValueError(f"other @ SSCMMatrix requires a 1D or 2D array, got {arr.ndim}D")

    def dot(self, other) -> np.ndarray:
        if sp.issparse(other):
            return self.matmul_sparse(other)  # type: ignore[return-value]
        arr = np.asarray(other)
        if arr.ndim == 0:
            return (self * arr).toarray()
        return self.__matmul__(arr)

    # ------------------------------------------------------------------
    # Three Introspection Surfaces: `__repr__`, `check_performance`, `diagnostics`
    # ------------------------------------------------------------------

    def __repr__(self) -> str:
        R, C = self.shape
        comp_str = _fmt_bytes(self.nbytes)
        if not self.has_offset and self._multi is None and self._col_idx is None:
            if self._row_idx is None:
                nnz_part = f" nnz={self._store.nnz:,}"
            elif self._store._has_cached_row_nnz:
                nnz_val = int(self._store.row_nnz[self._row_idx].sum(dtype=np.uint64))
                nnz_part = f" nnz={nnz_val:,}"
            elif self._cached_nnz is not None:
                nnz_part = f" nnz={self._cached_nnz:,}"
            elif R <= 100_000:
                nnz_part = f" nnz={self.nnz:,}"
            else:
                nnz_part = ""
        elif self._cached_nnz is not None:
            nnz_part = f" nnz={self._cached_nnz:,}"
        elif not self.has_offset and R <= 100_000:
            nnz_part = f" nnz={self.nnz:,}"
        else:
            nnz_part = ""

        view_tag = " view" if self.is_view else ""
        t_tag = " transposed" if self._T else ""
        line1 = f"<SSCMMatrix shape=({R}, {C}) dtype={self.dtype}{nnz_part} compressed={comp_str}{view_tag}{t_tag}>"

        if self._multi is not None:
            P = self._multi.n_pipes
            line2 = f"  values: {P} row-wise formulas across {R:,} rows (see X.diagnostics())"
        elif self._pipe.is_identity:
            line2 = "  values: (raw integer counts).T" if self._T else "  values: raw integer counts"
        else:
            formula = self._pipe.format_formula()
            if self._T:
                formula = f"({formula}).T"
            line2 = f"  values: {formula}"
        return f"{line1}\n{line2}"

    def check_performance(self) -> PerformanceReport:
        """Inspect storage retention and lazy pipeline structure for actionable advisories."""
        return _build_performance_report(self)

    def diagnostics(self) -> str:
        """Return a privacy-safe technical diagnostic summary suitable for pasting into bug reports."""
        return _build_diagnostics(self)


def _install_scipy_sparse_matmul_hook() -> None:
    """Allow `scipy.sparse @ SSCMMatrix` to delegate cleanly to `SSCMMatrix.__rmatmul__`."""
    try:
        from scipy.sparse._base import _spbase
    except Exception:
        return
    orig = getattr(_spbase, "__matmul__", None)
    if orig is None or getattr(orig, "_sscm_wrapped", False):
        return

    def _sscm_spbase_matmul(self, other):
        if isinstance(other, SSCMMatrix):
            return NotImplemented
        return orig(self, other)

    _sscm_spbase_matmul._sscm_wrapped = True  # type: ignore[attr-defined]
    _spbase.__matmul__ = _sscm_spbase_matmul  # type: ignore[method-assign]


_install_scipy_sparse_matmul_hook()


# ---------------------------------------------------------------------------
# Multi-Matrix Stacking (`vstack` & `hstack`)
# ---------------------------------------------------------------------------


def vstack(
    blocks: Sequence[SSCMMatrix | sp.spmatrix | sp.sparray | np.ndarray],
    *,
    shard_cols: Sequence[np.ndarray] | None = None,
    n_cols: int | None = None,
    dtype: Any = None,
) -> SSCMMatrix:
    """Stack matrices vertically along axis 0 (`rows`), coalescing lazy pipelines and offsets cleanly."""
    seq = list(blocks)
    if not seq:
        raise ValueError("vstack requires a non-empty sequence of matrices")

    mats: list[SSCMMatrix] = [b if isinstance(b, SSCMMatrix) else SSCMMatrix(b) for b in seq]
    if any(m._T for m in mats):
        raise ValueError("vstack does not directly stack transposed SSCMMatrix views; materialize or transpose first")

    flat_stores: list[Store] = []
    flat_pipes: list[TransformPipeline] = []
    flat_counts: list[int] = []
    flat_scols: list[np.ndarray] | None = [] if shard_cols is not None else None

    if shard_cols is not None and len(shard_cols) != len(mats):
        raise ValueError(f"shard_cols length {len(shard_cols)} != len(blocks)={len(mats)}")

    has_nested_multi = any(m._multi is not None for m in mats)
    if not has_nested_multi:
        for idx_m, m in enumerate(mats):
            mc = m.copy() if (m.is_view or m._store.has_row_order) else m
            flat_stores.append(mc._store)
            flat_pipes.append(mc._pipe)
            flat_counts.append(mc.shape[0])
            if flat_scols is not None and shard_cols is not None:
                flat_scols.append(np.ascontiguousarray(shard_cols[idx_m], dtype=np.int32))
    else:
        if shard_cols is not None:
            aligned_mats: list[SSCMMatrix] = []
            G_target = (
                int(n_cols)
                if n_cols is not None
                else max((int(np.max(c)) + 1 for c in shard_cols if len(c) > 0 and int(np.max(c)) >= 0), default=0)
            )
            for m, sc in zip(mats, shard_cols, strict=True):
                inv = np.full(G_target, -1, dtype=np.int64)
                sc_arr = np.asarray(sc, dtype=np.int64)
                valid = sc_arr >= 0
                inv[sc_arr[valid]] = np.flatnonzero(valid)
                aligned_mats.append(m.reindex(inv, axis=1))
            return vstack(aligned_mats, dtype=dtype)

        G_u = mats[0].shape[1]
        for m in mats[1:]:
            if m.shape[1] != G_u:
                raise ValueError(f"Column count mismatch in vstack: {G_u} vs {m.shape[1]}")
        compacted_mats = [m.copy() if (m.is_view or m._store.has_row_order) else m for m in mats]
        cat_store = concat_stores([mc._store for mc in compacted_mats])
        if dtype is not None:
            out_dt = validate_view_dtype(dtype)
        else:
            out_dt = np.result_type(*(mc.dtype for mc in compacted_mats))
            if out_dt == np.dtype("uint32") and any(not mc.is_raw for mc in compacted_mats):
                out_dt = np.dtype("float64")
        part_pipes: list[TransformPipeline] = []
        part_mvs: list[int] = []
        part_rows: list[np.ndarray] = []
        r_off = 0
        for mc in compacted_mats:
            nr = mc.shape[0]
            mv_mc = int(mc._store.max_value)
            if mc._multi is None:
                part_pipes.append(mc._pipe)
                part_mvs.append(mv_mc)
                part_rows.append(np.arange(r_off, r_off + nr, dtype=np.int64))
            else:
                for pid in range(mc._multi.n_pipes):
                    part_pipes.append(mc._multi.pipes[pid])
                    part_mvs.append(mv_mc)
                    part_rows.append(mc._multi.formula_out_rows[pid] + r_off)
            r_off += nr
        p_counts = [len(r) for r in part_rows]
        u_pipes_v, por_v, f_rows_v = coalesce_stacked_pipelines(
            part_pipes, p_counts, G_u, out_dt, max_values=part_mvs
        )
        virt_to_real = np.concatenate(part_rows) if part_rows else np.zeros(0, dtype=np.int64)
        real_to_virt = np.empty_like(virt_to_real)
        if len(virt_to_real) > 0:
            real_to_virt[virt_to_real] = np.arange(len(virt_to_real), dtype=np.int64)
        if por_v is None:
            single_v = SSCMMatrix._from_parts(cat_store, u_pipes_v[0], row_idx=virt_to_real)
            res_real = single_v[real_to_virt]
            return SSCMMatrix._from_parts(cat_store, res_real._pipe)
        assert f_rows_v is not None
        P = len(u_pipes_v)
        if P > 8:
            warnings.warn(
                f"sscm.vstack produced {P} distinct nonlinear row formulas; batch operations will split rows across "
                f"{P} pipelines. Consider sharing a common nonlinear transform across sections when appropriate.",
                UserWarning,
                stacklevel=2,
            )
        real_por = np.ascontiguousarray(por_v[real_to_virt], dtype=np.int32)
        real_por.setflags(write=False)
        real_loc = np.empty(len(virt_to_real), dtype=np.int64)
        final_pipes = []
        final_f_rows = []
        for pid in range(P):
            vr = f_rows_v[pid]
            rr = virt_to_real[vr]
            order = np.argsort(rr, kind="mergesort")
            rr_sorted = np.ascontiguousarray(rr[order], dtype=np.int64)
            rr_sorted.setflags(write=False)
            real_loc[rr_sorted] = np.arange(len(rr_sorted), dtype=np.int64)
            final_pipes.append(u_pipes_v[pid].slice_pipeline(order, None))
            final_f_rows.append(rr_sorted)
        real_loc.setflags(write=False)
        multi_st = _MultiPipelineState(
            tuple(final_pipes), real_por, real_loc, tuple(final_f_rows), tuple(final_f_rows)
        )
        return SSCMMatrix._from_parts(cat_store, final_pipes[0], multi=multi_st)

    if shard_cols is not None:
        G_u = (
            int(n_cols)
            if n_cols is not None
            else max((int(np.max(c)) + 1 for c in shard_cols if len(c) > 0 and int(np.max(c)) >= 0), default=0)
        )
        if any(not p.is_identity for p in flat_pipes):
            aligned = []
            for m, sc in zip(mats, shard_cols, strict=True):
                inv = np.full(G_u, -1, dtype=np.int64)
                sc_arr = np.asarray(sc, dtype=np.int64)
                valid = sc_arr >= 0
                inv[sc_arr[valid]] = np.flatnonzero(valid)
                aligned.append(m.reindex(inv, axis=1))
            return vstack(aligned, dtype=dtype)
        cat_store = concat_stores(flat_stores, shard_cols=flat_scols, n_cols=G_u)
    else:
        G_u = mats[0].shape[1]
        for m in mats[1:]:
            if m.shape[1] != G_u:
                raise ValueError(f"Column count mismatch in vstack: {G_u} vs {m.shape[1]}")
        cat_store = concat_stores(flat_stores)

    if dtype is not None:
        out_dt = validate_view_dtype(dtype)
    else:
        out_dt = np.result_type(*(m.dtype for m in mats))
        if out_dt == np.dtype("uint32") and any(not p.is_raw for p in flat_pipes):
            out_dt = np.dtype("float64")

    u_pipes, por, f_rows = coalesce_stacked_pipelines(
        flat_pipes, flat_counts, G_u, out_dt, max_values=[int(st.max_value) for st in flat_stores]
    )
    if por is None:
        return SSCMMatrix._from_parts(cat_store, u_pipes[0])

    assert f_rows is not None
    P = len(u_pipes)
    if P > 8:
        warnings.warn(
            f"sscm.vstack produced {P} distinct nonlinear row formulas; batch operations will split rows across "
            f"{P} pipelines. Consider sharing a common nonlinear transform across sections when appropriate.",
            UserWarning,
            stacklevel=2,
        )
    local_row = np.empty(cat_store.n_rows, dtype=np.int64)
    for pid in range(P):
        fr = f_rows[pid]
        local_row[fr] = np.arange(len(fr), dtype=np.int64)
    local_row.setflags(write=False)
    multi = _MultiPipelineState(u_pipes, por, local_row, f_rows, f_rows)
    return SSCMMatrix._from_parts(cat_store, u_pipes[0], multi=multi)


def hstack(
    blocks: Sequence[SSCMMatrix | sp.spmatrix | sp.sparray | np.ndarray],
    *,
    dtype: Any = None,
) -> SSCMMatrix:
    """Stack raw count `SSCMMatrix` blocks horizontally along axis 1 (`columns`) in bounded row chunks."""
    seq = list(blocks)
    if not seq:
        raise ValueError("hstack requires a non-empty sequence of matrices")
    mats = [b if isinstance(b, SSCMMatrix) else SSCMMatrix(b) for b in seq]
    R = mats[0].shape[0]
    for m in mats[1:]:
        if m.shape[0] != R:
            raise ValueError(f"Row count mismatch in hstack: {R} vs {m.shape[0]}")

    if len(mats) == 1:
        return mats[0] if dtype is None else mats[0].astype(dtype)

    if any(not m.is_raw for m in mats):
        can_merge_cols = all(
            m._multi is None
            and not m._T
            and len(m._pipe.ops) == 0
            and m._pipe.r_post is None
            and (m._pipe.offset is None or isinstance(m._pipe.offset, LowRankOffset))
            for m in mats
        )
        if not can_merge_cols:
            raise ValueError(
                "sscm.hstack requires raw count matrices (or matrices with only column scales / LowRankOffsets); "
                "apply shared row/nonlinear transforms after hstack."
            )

    if dtype is not None:
        out_dt = validate_view_dtype(dtype)
    else:
        out_dt = np.result_type(*(m.dtype for m in mats))
        if out_dt == np.dtype("uint32") and any(not m.is_raw for m in mats):
            out_dt = np.dtype("float64")
    if out_dt == np.dtype("uint32") and any(not m.is_raw for m in mats):
        raise ValueError(
            "Cannot stack transformed or non-raw SSCMMatrix views with dtype=uint32; use float64 or float32."
        )
    if out_dt != np.dtype("float64") and any(m.has_offset for m in mats):
        raise ValueError(
            f"Cannot stack offset-bearing SSCMMatrix views with dtype={out_dt}; offset-bearing views require float64."
        )

    raw_mats = [
        SSCMMatrix._from_parts(
            m._store,
            TransformPipeline(dtype=np.dtype("uint32")),
            row_idx=m._row_idx,
            col_idx=m._col_idx,
            transposed=m._T,
        )
        for m in mats
    ]
    G_tot = sum(m.shape[1] for m in mats)
    step = max(1, min(8192, _memory.chunk_bytes(64 << 20) // max(G_tot * 4, 1)))
    from ._writer import encode_csr_chunks

    def _gen_hchunks():
        if R == 0:
            yield sp.csr_matrix((0, G_tot), dtype=np.uint32)
            return
        for r0 in range(0, R, step):
            r1 = min(r0 + step, R)
            yield sp.hstack([rm[r0:r1].tocsr() for rm in raw_mats], format="csr")

    new_store = encode_csr_chunks(_gen_hchunks, n_cols=G_tot)

    cp_any = any(m._pipe.c_post is not None for m in mats)
    cp_merged = (
        _ro_f64(
            np.concatenate(
                [m._pipe.c_post if m._pipe.c_post is not None else np.ones(m.shape[1], dtype=np.float64) for m in mats]
            )
        )
        if cp_any
        else None
    )
    off_merged: OffsetTerm | None = None
    col_cur = 0
    for m in mats:
        gm = m.shape[1]
        if isinstance(m._pipe.offset, LowRankOffset) and m._pipe.offset.rank > 0:
            v_pad = np.zeros((G_tot, m._pipe.offset.rank), dtype=np.float64)
            v_pad[col_cur : col_cur + gm] = m._pipe.offset.v
            term = LowRankOffset(m._pipe.offset.u, v_pad)
            off_merged = term if off_merged is None else off_merged.merge_low_rank(term)  # type: ignore[union-attr]
        col_cur += gm

    return SSCMMatrix._from_parts(new_store, TransformPipeline((), None, cp_merged, off_merged, out_dt))


__all__ = [
    "SSCMMatrix",
    "SSCMUfuncMixin",
    "SSCMStatsMixin",
    "PerformanceAdvisory",
    "PerformanceReport",
    "vstack",
    "hstack",
    "_grid_grouped_col_slabs",
    "_float_out_dtype",
    "_promote_arith_dtype",
    "_fmt_bytes",
    "_MultiPipelineState",
    "_normalize_1d_indexer",
    "_is_int_scalar",
]
