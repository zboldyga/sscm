"""User-facing `CSCMMatrix` with canonicalizing 2-layer lazy count transforms and Scverse duck-typing.

Key guarantees:
- Strict non-negative integer count ingestion (`0 <= x <= 2^32 - 1`), raising `NonCountInputError`
  (a subclass of both `TypeError` and `ValueError`) on negative, fractional, or `NaN`/`Inf` inputs.
- Self-contained RAM ownership (`Store`) with zero assumptions about external HDF5/Zarr buffer lifetimes.
- `.copy()` compacts slice views `(row_idx, col_idx)` into a fresh self-owned `Store` without CSR materialization
  so dropping the parent matrix frees parent RAM immediately.
- Multi-section `vstack` coalesces shared-`phi_core` sections into 1 unified pipeline (`GroupOffset` deduplication)
  and groups genuinely distinct nonlinear formulas via C `bucket_rows_by_pipe`.
- Three distinct introspection surfaces: concise user `__repr__`, mathematically categorized
  `check_performance()`, and privacy-safe bug-report `diagnostics()`.
"""

from __future__ import annotations

import math
import platform
import sys
import warnings
from collections.abc import Iterator, Sequence
from dataclasses import dataclass
from typing import Any, Literal

import numpy as np
import scipy
import scipy.sparse as sp

from . import _memory
from ._lib import active_isa, cpu_features, M
from ._plan import plan_bands
from ._store import Store
from ._threads import get_num_threads
from ._transforms import (
    EVAL_MODE_NAMES,
    OP_ABS,
    OP_ASINH,
    OP_CEIL,
    OP_CLIP,
    OP_COLMUL,
    OP_EXPM1,
    OP_FLOOR,
    OP_GT,
    OP_LOG1P,
    OP_MUL,
    OP_NAMES,
    OP_POW,
    OP_RINT,
    OP_ROWMUL,
    OP_SIGN,
    OP_SQRT,
    OP_TRUNC,
    CompositeOffset,
    GroupOffset,
    LowRankOffset,
    NonzeroOp,
    OffsetTerm,
    TransformPipeline,
    _ro_f64,
    coalesce_stacked_pipelines,
)
from ._writer import NonCountInputError, compact_store_subset, concat_stores, encode_any

_OUT_KIND: dict[np.dtype, int] = {
    np.dtype("float64"): M.OK_F64,
    np.dtype("float32"): M.OK_F32,
    np.dtype("int64"): M.OK_I64,
    np.dtype("uint64"): M.OK_U64,
    np.dtype("int32"): M.OK_I32,
    np.dtype("uint32"): M.OK_U32,
    np.dtype("bool"): M.OK_BOOL,
}


def _float_out_dtype(dt: np.dtype) -> np.dtype:
    dt = np.dtype(dt)
    if dt == np.dtype("float32"):
        return np.dtype("float32")
    return np.dtype("float64")


def _promote_arith_dtype(mat_dt: np.dtype, other_dt: np.dtype, *, truediv: bool = False) -> np.dtype:
    mat_dt = np.dtype(mat_dt)
    other_dt = np.dtype(other_dt)
    if truediv:
        if mat_dt == np.dtype("float32") and other_dt.kind in ("b", "i", "u") or (
            mat_dt == np.dtype("float32") and other_dt == np.dtype("float32")
        ):
            return np.dtype("float32")
        if mat_dt.kind in ("b", "i", "u") and other_dt == np.dtype("float32"):
            return np.dtype("float32")
        return np.dtype("float64")
    res = np.result_type(mat_dt, other_dt)
    if res == np.dtype("float16"):
        return np.dtype("float32")
    if res.kind == "f":
        return np.dtype("float32") if res == np.dtype("float32") else np.dtype("float64")
    return np.dtype("float64")


def _fmt_bytes(n: int) -> str:
    val = float(n)
    for unit in ("B", "KB", "MB", "GB", "TB"):
        if val < 1024.0 or unit == "TB":
            return f"{int(val)} B" if unit == "B" else f"{val:.1f} {unit}"
        val /= 1024.0
    return f"{n} B"


# ---------------------------------------------------------------------------
# Structured Performance Advisory Report (§3.3.3)
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class PerformanceAdvisory:
    """Single structured advisory item from `CSCMMatrix.check_performance()`."""

    category: Literal["SAME OUTPUT", "INFO — ORDER MATTERS"]
    code: str
    changes_values: bool
    summary: str
    detail: str

    def format_text(self) -> str:
        return f"[{self.category}] ({self.code}) {self.summary}\n  {self.detail}"


@dataclass(frozen=True)
class PerformanceReport:
    """Structured performance advisory report distinguishing value-preserving vs order-sensitive items."""

    items: tuple[PerformanceAdvisory, ...]

    def __len__(self) -> int:
        return len(self.items)

    def __bool__(self) -> bool:
        return len(self.items) > 0

    def __iter__(self) -> Iterator[PerformanceAdvisory]:
        return iter(self.items)

    @property
    def same_output_items(self) -> tuple[PerformanceAdvisory, ...]:
        return tuple(it for it in self.items if not it.changes_values)

    @property
    def order_sensitive_items(self) -> tuple[PerformanceAdvisory, ...]:
        return tuple(it for it in self.items if it.changes_values)

    def __str__(self) -> str:
        if not self.items:
            return "CSCMPerformanceReport: no advisories (fast execution path, compact storage)."
        lines = [f"CSCMPerformanceReport ({len(self.items)} item{'s' if len(self.items) != 1 else ''}):"]
        for it in self.items:
            lines.append(it.format_text())
        return "\n".join(lines)

    def __repr__(self) -> str:
        return str(self)


# ---------------------------------------------------------------------------
# Multi-Pipeline Partition State (`vstack` with >1 distinct nonlinear `phi_core`)
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class _MultiPipelineState:
    """Row-partitioned pipeline dispatch state when `vstack` combines distinct `phi_core` formulas."""

    pipes: tuple[TransformPipeline, ...]  # length P; pipes[p] has row length len(formula_store_rows[p])
    pipe_of_row: np.ndarray  # int32[M], values 0 .. P-1
    local_row: np.ndarray  # int64[M], row r -> local row in pipes[pipe_of_row[r]]
    formula_store_rows: tuple[np.ndarray, ...]  # P arrays of int64[n_p] -> store row index
    formula_out_rows: tuple[np.ndarray, ...]  # P arrays of int64[n_p] -> matrix row index 0..M-1

    @property
    def n_pipes(self) -> int:
        return len(self.pipes)

    @property
    def has_offset(self) -> bool:
        return any(p.has_offset for p in self.pipes)

    @property
    def dtype(self) -> np.dtype:
        return self.pipes[0].dtype

    def with_dtype(self, dt: np.dtype) -> _MultiPipelineState:
        return _MultiPipelineState(
            tuple(p.with_dtype(dt) for p in self.pipes),
            self.pipe_of_row,
            self.local_row,
            self.formula_store_rows,
            self.formula_out_rows,
        )


def _normalize_1d_indexer(idx, axis_len: int) -> np.ndarray | None:
    """Convert slice / bool mask / int sequence into `int64` 1D index array, or `None` if identity `:`."""
    if isinstance(idx, slice):
        start, stop, step = idx.indices(axis_len)
        if start == 0 and stop == axis_len and step == 1:
            return None
        return np.arange(start, stop, step, dtype=np.int64)

    arr = np.asarray(idx)
    if arr.dtype == np.bool_:
        if arr.ndim != 1 or len(arr) != axis_len:
            raise IndexError(
                f"Boolean index has shape {arr.shape}; expected 1D mask of length {axis_len}"
            )
        res = np.flatnonzero(arr).astype(np.int64, copy=False)
        if len(res) == axis_len:
            return None
        return np.ascontiguousarray(res, dtype=np.int64)

    if arr.dtype.kind not in ("i", "u"):
        raise IndexError(f"Unsupported index dtype {arr.dtype!r}; expected integer, slice, or boolean mask")

    flat = np.asarray(arr, dtype=np.int64)
    if flat.ndim != 1:
        raise IndexError(f"Index array must be 1D, got shape {flat.shape}")
    if len(flat) > 0:
        neg = flat < 0
        if np.any(neg):
            flat = flat.copy()
            flat[neg] += axis_len
        if int(flat.min()) < 0 or int(flat.max()) >= axis_len:
            raise IndexError(f"Index out of bounds for axis with size {axis_len}")
    if len(flat) == axis_len and np.array_equal(flat, np.arange(axis_len, dtype=np.int64)):
        return None
    return np.ascontiguousarray(flat, dtype=np.int64)


# ---------------------------------------------------------------------------
# Primary User-Facing Class: `CSCMMatrix`
# ---------------------------------------------------------------------------


class CSCMMatrix:
    """Compressed Sparse Count Matrix (`S2c` v1.0) with lazy two-layer transformations."""

    __array_priority__ = 1000.0

    def __init__(
        self,
        data: Store | CSCMMatrix | sp.spmatrix | sp.sparray | np.ndarray | Sequence[Any],
        *,
        dtype: Any = None,
        copy: bool = False,
        RG: int = 2048,
        band: int = 256,
        dense_p: float = 0.28,
        S: int | None = None,
        row_order: np.ndarray | Sequence[int] | None = None,
        pos_mode: int = 0,
        validate: bool = False,
    ) -> None:
        if isinstance(data, CSCMMatrix):
            src = data.copy() if copy else data
            self._assign_from(src)
            if dtype is not None and np.dtype(dtype) != self.dtype:
                self._assign_from(self.astype(dtype))
            return

        if isinstance(data, Store):
            in_dt = np.dtype("uint32") if dtype is None else np.dtype(dtype)
            if in_dt.kind not in ("b", "i", "u", "f"):
                raise NonCountInputError(f"Unsupported CSCMMatrix dtype {in_dt!r}")
            st = compact_store_subset(data, validate=validate) if copy else data
            self._init_raw(st, in_dt)
            return

        if sp.issparse(data):
            orig_dt = np.dtype(data.dtype)
        else:
            arr_peek = np.asarray(data)
            orig_dt = np.dtype(arr_peek.dtype)
            data = arr_peek

        target_dt = orig_dt if dtype is None else np.dtype(dtype)
        if target_dt.kind not in ("b", "i", "u", "f"):
            raise NonCountInputError(f"Unsupported CSCMMatrix dtype {target_dt!r}")
        if target_dt == np.dtype("float16"):
            target_dt = np.dtype("float32")

        st = encode_any(
            data,
            RG=RG,
            band=band,
            dense_p=dense_p,
            S=S,
            row_order=row_order,
            pos_mode=pos_mode,
            validate=validate,
        )
        self._init_raw(st, target_dt)

    def _init_raw(self, store: Store, dtype: np.dtype) -> None:
        self._store: Store = store
        self._pipe: TransformPipeline = TransformPipeline(dtype=np.dtype(dtype))
        self._row_idx: np.ndarray | None = None
        self._col_idx: np.ndarray | None = None
        self._T: bool = False
        self._multi: _MultiPipelineState | None = None
        self._cached_core_view: Any = None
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
    ) -> CSCMMatrix:
        obj = cls.__new__(cls)
        obj._store = store
        obj._pipe = pipe
        obj._row_idx = row_idx
        obj._col_idx = col_idx
        obj._T = bool(transposed)
        obj._multi = multi
        obj._cached_core_view = None
        obj._cached_nnz = None
        return obj

    def _assign_from(self, other: CSCMMatrix) -> CSCMMatrix:
        self._store = other._store
        self._pipe = other._pipe
        self._row_idx = other._row_idx
        self._col_idx = other._col_idx
        self._T = other._T
        self._multi = other._multi
        self._cached_core_view = other._cached_core_view
        self._cached_nnz = other._cached_nnz
        return self

    # ------------------------------------------------------------------
    # Explicit Duck-Typing Guards for Scverse / SciPy / NumPy
    # ------------------------------------------------------------------

    def __array__(self, dtype=None, copy=None):  # noqa: ARG002
        raise TypeError(
            "Implicit dense conversion of CSCMMatrix via np.asarray() is disabled to prevent accidental OOM. "
            "Call X.toarray() or X.tocsr() explicitly, or operate directly on CSCMMatrix."
        )

    @property
    def data(self):
        raise AttributeError("CSCMMatrix has no raw '.data' array; use CSCMMatrix operations or call .tocsr().")

    @property
    def indices(self):
        raise AttributeError("CSCMMatrix has no CSR '.indices' array; call .tocsr() if CSR arrays are required.")

    @property
    def indptr(self):
        raise AttributeError("CSCMMatrix has no CSR '.indptr' array; call .tocsr() if CSR arrays are required.")

    # ------------------------------------------------------------------
    # Core Shape, Dtype, Metadata, & View Helpers
    # ------------------------------------------------------------------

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

    @property
    def is_view(self) -> bool:
        return self._row_idx is not None or self._col_idx is not None

    @property
    def T(self) -> CSCMMatrix:
        return CSCMMatrix._from_parts(
            self._store,
            self._pipe,
            row_idx=self._row_idx,
            col_idx=self._col_idx,
            transposed=not self._T,
            multi=self._multi,
        )

    def transpose(self, axes=None) -> CSCMMatrix:
        if axes is not None and tuple(axes) not in ((1, 0), (-1, -2)):
            if tuple(axes) in ((0, 1), (-2, -1)):
                return self
            raise ValueError(f"Invalid transpose axes {axes!r} for 2D CSCMMatrix")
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
        if not self.has_offset and self._multi is None and len(self._pipe.ops) == 0 and self._pipe.r_post is None and self._pipe.c_post is None:
            if self._col_idx is None:
                if self._row_idx is None:
                    val = self._store.nnz
                else:
                    val = int(self._store.cell_nnz[self._row_idx].sum(dtype=np.uint64))
                self._cached_nnz = val
                return val
        val = int(self.axis_nnz(axis=1 if not self._T else 0).sum(dtype=np.int64))
        self._cached_nnz = val
        return val

    def getnnz(self, axis: int | None = None) -> int | np.ndarray:
        if axis is None:
            return self.nnz
        return self.axis_nnz(axis=axis)

    def _base_matrix(self) -> CSCMMatrix:
        """Return the un-transposed base `CSCMMatrix` (`_T == False`)."""
        if not self._T:
            return self
        return CSCMMatrix._from_parts(
            self._store,
            self._pipe,
            row_idx=self._row_idx,
            col_idx=self._col_idx,
            transposed=False,
            multi=self._multi,
        )

    def _core_view(self, *, force_f64: bool = False):
        assert self._multi is None
        if not force_f64 and self._cached_core_view is not None:
            return self._cached_core_view
        cv = self._pipe.build_core_view(
            self._store.core,
            self._base_rows,
            self._base_cols,
            self._row_idx,
            self._col_idx,
            force_f64=force_f64,
        )
        if not force_f64:
            self._cached_core_view = cv
        return cv

    def _iter_partitions(self) -> Iterator[tuple[CSCMMatrix, np.ndarray]]:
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
            sub = CSCMMatrix._from_parts(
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

    def copy(self) -> CSCMMatrix:
        """Return an independent `CSCMMatrix`, compacting slice views into a fresh self-owned `Store`.

        Unlike lazy slicing `X[rows, cols]` (which shares the parent `Store` in `O(1)` time), calling
        `X_sub = X[rows, cols].copy()` transcodes only the kept rows/columns into a compact `Store`
        without materializing CSR, allowing the parent `Store` to be garbage-collected immediately.
        """
        if self._multi is not None:
            # Compact store rows in matrix row order `0..M-1`
            base_ridx = np.empty(self._base_rows, dtype=np.int64)
            for p_idx in range(self._multi.n_pipes):
                out_r = self._multi.formula_out_rows[p_idx]
                base_ridx[out_r] = self._multi.formula_store_rows[p_idx]
            new_st = compact_store_subset(self._store, base_ridx, self._col_idx)
            new_f_store = tuple(out_r.copy() for out_r in self._multi.formula_out_rows)
            for a in new_f_store:
                a.setflags(write=False)
            new_multi = _MultiPipelineState(
                self._multi.pipes,
                self._multi.pipe_of_row,
                self._multi.local_row,
                new_f_store,
                self._multi.formula_out_rows,
            )
            return CSCMMatrix._from_parts(new_st, self._pipe, transposed=self._T, multi=new_multi)

        if not self.is_view and not self._store.has_row_order:
            return CSCMMatrix._from_parts(self._store, self._pipe, transposed=self._T)

        new_st = compact_store_subset(self._store, self._row_idx, self._col_idx)
        return CSCMMatrix._from_parts(new_st, self._pipe, transposed=self._T)

    def chunk_ranges(self, axis: int = 0, *, max_nnz: int | None = None, max_rows: int = 8192) -> list[tuple[int, int]]:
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

        # Row-axis chunking guided by exact `cell_nnz` when available
        if max_nnz is None:
            budget = _memory.chunk_bytes(64 << 20)
            max_nnz = max(1, budget // 16)
        if self._multi is None and not self.has_offset:
            cnnz = self._store.cell_nnz if self._row_idx is None else self._store.cell_nnz[self._row_idx]
            cum = np.empty(n + 1, dtype=np.int64)
            cum[0] = 0
            np.cumsum(cnnz, dtype=np.int64, out=cum[1:])
            ranges: list[tuple[int, int]] = []
            lo = 0
            while lo < n:
                target = cum[lo] + max_nnz
                hi = int(np.searchsorted(cum, target, side="right")) - 1
                hi = max(lo + 1, min(hi, lo + max_rows, n))
                ranges.append((lo, hi))
                lo = hi
            return ranges

        step = max(1, min(max_rows, _memory.chunk_bytes(64 << 20) // max(self.shape[1 - ax] * 8, 1)))
        return [(i, min(i + step, n)) for i in range(0, n, step)]

    # ------------------------------------------------------------------
    # Indexing (`__getitem__`, `__setitem__`, `reindex`)
    # ------------------------------------------------------------------

    def __setitem__(self, key, value) -> None:  # noqa: ARG002
        raise TypeError(
            "CSCMMatrix is an immutable compressed count store and does not support element or slice "
            "item assignment (X[idx] = ...). Apply lazy whole-matrix transforms (e.g., X * scale, "
            "np.log1p(X), X - offset), stack transformed sections with cscm.vstack([...]), or convert "
            "a slice via X.tocsr() if arbitrary element mutation is required."
        )

    def _slice_base(self, r_norm: np.ndarray | None, c_norm: np.ndarray | None) -> CSCMMatrix:
        """Apply normalized `(r_norm, c_norm)` indexers (`None` means `:`) to un-transposed `self`."""
        assert not self._T
        if r_norm is None and c_norm is None:
            return self

        new_cidx = (
            self._col_idx
            if c_norm is None
            else (c_norm if self._col_idx is None else np.ascontiguousarray(self._col_idx[c_norm], dtype=np.int64))
        )

        if self._multi is None:
            new_ridx = (
                self._row_idx
                if r_norm is None
                else (r_norm if self._row_idx is None else np.ascontiguousarray(self._row_idx[r_norm], dtype=np.int64))
            )
            new_pipe = self._pipe.slice_pipeline(r_norm, c_norm)
            return CSCMMatrix._from_parts(self._store, new_pipe, row_idx=new_ridx, col_idx=new_cidx)

        # Multi-pipeline slicing: bucket `r_norm` by `pipe_of_row` in C (`O(n)` counting sort)!
        m = self._multi
        if r_norm is None:
            new_pipes = tuple(p.slice_pipeline(None, c_norm) for p in m.pipes)
            new_multi = _MultiPipelineState(
                new_pipes, m.pipe_of_row, m.local_row, m.formula_store_rows, m.formula_out_rows
            )
            return CSCMMatrix._from_parts(
                self._store, new_pipes[0], col_idx=new_cidx, multi=new_multi
            )

        n_sel = len(r_norm)
        P = m.n_pipes
        if n_sel == 0:
            p0 = m.pipes[0].slice_pipeline(np.zeros(0, dtype=np.int64), c_norm)
            return CSCMMatrix._from_parts(
                self._store, p0, row_idx=np.zeros(0, dtype=np.int64), col_idx=new_cidx
            )

        offsets = np.empty(P + 1, dtype=np.int64)
        grouped_rows = np.empty(n_sel, dtype=np.int64)
        orig_pos = np.empty(n_sel, dtype=np.int64)
        M.bucket_rows_by_pipe(m.pipe_of_row, r_norm, P, offsets, grouped_rows, orig_pos)

        active_pids = [p for p in range(P) if offsets[p + 1] > offsets[p]]
        if len(active_pids) == 1:
            # All requested rows belong to 1 pipeline -> collapses cleanly to a single-pipeline CSCMMatrix!
            p0 = active_pids[0]
            loc = m.local_row[r_norm]
            st_r = np.ascontiguousarray(m.formula_store_rows[p0][loc], dtype=np.int64)
            sliced_pipe = m.pipes[p0].slice_pipeline(loc, c_norm)
            return CSCMMatrix._from_parts(self._store, sliced_pipe, row_idx=st_r, col_idx=new_cidx)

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
            # Preserve sorted order of `o_pos` (bucket sort is already stable in `0..n_sel-1`!)
            loc_sub = m.local_row[g_rows]
            st_sub = np.ascontiguousarray(m.formula_store_rows[old_pid][loc_sub], dtype=np.int64)
            st_sub.setflags(write=False)
            out_sub = np.ascontiguousarray(o_pos, dtype=np.int64)
            out_sub.setflags(write=False)

            new_por[out_sub] = new_pid
            new_loc[out_sub] = np.arange(cnt, dtype=np.int64)
            new_pipes_list.append(m.pipes[old_pid].slice_pipeline(loc_sub, c_norm))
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
        return CSCMMatrix._from_parts(self._store, new_pipes_list[0], col_idx=new_cidx, multi=new_multi)

    def __getitem__(self, key):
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
            raise IndexError(f"Too many indices ({len(key)}) for 2D CSCMMatrix")

        k0, k1 = key
        R, C = self.shape

        # Scalar element `X[i, j]`
        if isinstance(k0, (int, np.integer)) and isinstance(k1, (int, np.integer)):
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

        # Single row `X[i, idx]` -> 1D array/csr_array (matching scipy.sparse.csr_array 1D row indexing) or 1xK?
        # Note: in SciPy `spmatrix` / AnnData, `adata.X[i]` or `X[i, :]` is often expected to be 2D `(1, C)` or
        # handled cleanly; let's check SciPy `csr_matrix` vs `csr_array` convention in AnnData!
        # Wait: in AnnData (`anndata._core.index._subset`), AnnData normalizes single int index `i` or passes 1D arrays,
        # while users doing `X[0]` on `csr_matrix` get `(1, C)`! Wait: what did `ACBMatrix` return on `X[0]`?
        # Returning a `(1, C)` `CSCMMatrix` on `X[0]` (like `scipy.sparse.csr_matrix`!) keeps `X[0]` lazy AND 2D!
        single_0 = isinstance(k0, (int, np.integer))
        single_1 = isinstance(k1, (int, np.integer))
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

        # Handle SciPy outer indexing `X[rows[:, None], cols]` (`(m, 1)` and `(1, k)` or `(k,)`)
        is_outer = False
        a0 = None if isinstance(k0, slice) else np.asarray(k0)
        a1 = None if isinstance(k1, slice) else np.asarray(k1)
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

        # Pointwise fancy indexing `X[row_arr, col_arr]` (two 1D integer arrays of equal length when neither was slice/bool/outer)
        if (
            not is_outer
            and not single_0
            and not single_1
            and a0 is not None
            and a1 is not None
            and a0.dtype != np.bool_
            and a1.dtype != np.bool_
            and a0.ndim == 1
            and a1.ndim == 1
        ):
            r_pts = np.asarray(a0, dtype=np.int64).copy()
            c_pts = np.asarray(a1, dtype=np.int64).copy()
            if len(r_pts) != len(c_pts):
                raise IndexError(
                    f"Pointwise fancy indexing requires equal-length index arrays, got {len(r_pts)} and {len(c_pts)} "
                    f"(use X[rows][:, cols] or X[rows[:, None], cols] for rectangular submatrices)"
                )
            n_pts = len(r_pts)
            if n_pts == 0:
                return np.empty(0, dtype=self.dtype)
            r_pts[r_pts < 0] += R
            c_pts[c_pts < 0] += C
            if int(r_pts.min()) < 0 or int(r_pts.max()) >= R or int(c_pts.min()) < 0 or int(c_pts.max()) >= C:
                raise IndexError(f"Pointwise indices out of bounds for shape {self.shape}")
            u_rows, inv_r = np.unique(r_pts, return_inverse=True)
            u_cols, inv_c = np.unique(c_pts, return_inverse=True)
            sub_mat = self[u_rows, :][:, u_cols]
            if sub_mat.has_offset:
                out = np.empty(n_pts, dtype=self.dtype)
                # Stream bounded row chunks of `sub_mat`
                for r0, r1 in sub_mat.chunk_ranges(axis=0):
                    mask = (inv_r >= r0) & (inv_r < r1)
                    if np.any(mask):
                        blk = sub_mat[r0:r1].toarray()
                        out[mask] = blk[inv_r[mask] - r0, inv_c[mask]]
                return out
            csr_sub = sub_mat.tocsr()
            vals = np.asarray(csr_sub[inv_r, inv_c]).reshape(-1)
            return vals.astype(self.dtype, copy=False)

        idx0 = _normalize_1d_indexer(k0, R)
        idx1 = _normalize_1d_indexer(k1, C)
        if idx0 is None and idx1 is None:
            return self

        base = self._base_matrix()
        if self._T:
            sliced = base._slice_base(idx1, idx0)
            return sliced.T
        return base._slice_base(idx0, idx1)

    def reindex(self, indexer: np.ndarray | Sequence[int], axis: int = 1) -> CSCMMatrix:
        """Reorder/subset `axis` (`0` or `1`), inserting all-zero rows/columns wherever `indexer == -1`.

        Used by `anndata.concat(..., join='outer')` to align heterogeneous feature spaces without CSR allocation.
        """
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

        # Un-transposed `self` (`ax == 0` -> rows, `ax == 1` -> cols) with at least one `-1` zero-fill entry
        compacted = self.copy()
        M_rows, K_cols = compacted.shape
        out_len = len(idx)
        valid_mask = idx >= 0
        valid_vals = idx[valid_mask]

        if ax == 1:
            # Column reindex with `-1` zero columns
            # If valid_vals has duplicate source columns, compact valid_vals first so source->dest is injective!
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
                return CSCMMatrix._from_parts(new_store, padded_pipes[0], multi=new_multi)
            return CSCMMatrix._from_parts(new_store, padded_pipes[0])

        # Row reindex (`ax == 0`) with `-1` zero rows: append 1 empty row to store and gather!
        empty_lay = plan_bands(np.zeros(K_cols, dtype=np.int64), np.zeros(K_cols, dtype=np.float64), 1, max_value=0)
        lt_e = empty_lay.c_tuple()
        fr_e = M.frame_data_chunks(lt_e, empty_lay.src_of_stored, empty_lay.stored_of_src, 1, 0, ())
        aux_e = M.build_aux(
            lt_e,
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

        def _pad_row_vec(v: np.ndarray, fill: float = 0.0) -> np.ndarray:
            out = np.full(out_len, fill, dtype=np.float64)
            out[valid_mask] = v[valid_vals]
            return _ro_f64(out)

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
            return CSCMMatrix._from_parts(final_store, new_pipe)

        # Multi-pipeline row reindex with `-1` rows: assign `-1` rows to pipeline 0 with `r_post=0` (`0 * phi_core(0) = 0`)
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

            def _gather_p_vec(v: np.ndarray, *, _sv=sub_valid, _lp=loc_in_p, _n=len(out_r)) -> np.ndarray:
                arr = np.zeros(_n, dtype=np.float64)
                if len(v) > 0 and np.any(_sv):
                    arr[_sv] = v[_lp[_sv]]
                return _ro_f64(arr)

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

            new_pipes_list.append(TransformPipeline(ops_p, rp_p, src_p.c_post, _gather_p_off(src_p.offset), src_p.dtype))
            new_f_store.append(out_r)
            new_f_out.append(out_r)

        new_loc.setflags(write=False)
        new_multi = _MultiPipelineState(
            tuple(new_pipes_list), new_por, new_loc, tuple(new_f_store), tuple(new_f_out)
        )
        return CSCMMatrix._from_parts(final_store, new_pipes_list[0], multi=new_multi)

    # ------------------------------------------------------------------
    # Materialization & Type Conversion (`.tocsr`, `.tocsc`, `.toarray`, `.astype`)
    # ------------------------------------------------------------------

    def astype(self, dtype, copy: bool = False) -> CSCMMatrix:
        target = np.dtype(dtype)
        if target == np.dtype("float16"):
            target = np.dtype("float32")
        if target.kind not in ("b", "i", "u", "f"):
            raise TypeError(f"Unsupported CSCMMatrix target dtype {target!r}")
        if target == self.dtype and not copy:
            return self
        base = self.copy() if copy else self
        if base._multi is not None:
            return CSCMMatrix._from_parts(
                base._store,
                base._pipe.with_dtype(target),
                row_idx=base._row_idx,
                col_idx=base._col_idx,
                transposed=base._T,
                multi=base._multi.with_dtype(target),
            )
        return CSCMMatrix._from_parts(
            base._store,
            base._pipe.with_dtype(target),
            row_idx=base._row_idx,
            col_idx=base._col_idx,
            transposed=base._T,
        )

    def to_gpu(self, device: int | str = 0, *, backend: str = "cupy"):
        """Upload this `CSCMMatrix` (and its backing compressed `Store`) to a CUDA GPU (`DeviceCSCMMatrix`)."""
        from .cuda import DeviceCSCMMatrix

        dev_id = int(device.split(":", 1)[1]) if isinstance(device, str) and ":" in device else int(device) if isinstance(device, int) else 0
        eff_backend = device if (isinstance(device, str) and device == "emu") else backend
        return DeviceCSCMMatrix(self, backend=eff_backend, device_id=dev_id)

    def to_device(self, device: str | int):
        """Array-API style device transfer (`'cpu'`, `'cuda'`, `'cuda:0'`, or `'emu'`)."""
        if isinstance(device, str) and device.strip().lower() == "cpu":
            return self
        if isinstance(device, str) and device.strip().lower() == "emu":
            return self.to_gpu(0, backend="emu")
        return self.to_gpu(device)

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

    def tocsr(self, copy: bool = False) -> sp.csr_matrix:  # noqa: ARG002
        """Materialize a canonical sorted `scipy.sparse.csr_matrix` (checked against `decode_limit`)."""
        if self._T:
            return self.T.tocsc().T.tocsr()

        R, C = self.shape
        if self.has_offset:
            dense = self.toarray()
            return sp.csr_matrix(dense)

        nt = get_num_threads()
        c_dt, ok_tag = self._resolve_out_kind(self.dtype)

        if self._multi is not None:
            # Materialize each partition's CSR and reassemble in exact row order
            part_csrs: list[tuple[np.ndarray, sp.csr_matrix]] = []
            est_nnz = int((self._store.cell_nnz if self._row_idx is None else self._store.cell_nnz).sum())
            _memory.check(
                (R + 1) * 8 + est_nnz * (4 + c_dt.itemsize),
                lambda: f"Decoding CSCMMatrix {self.shape} to CSR",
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
            return sp.csr_matrix((data, indices, ip_out), shape=(R, C))

        cv = self._core_view()
        nz_only = self._pipe.eval_mode != M.EVAL_RAW
        indptr = np.empty(R + 1, dtype=np.int64)
        total_nnz = int(M.to_csr_indptr(cv, nz_only, nt, indptr))

        idx_i64 = 1 if (total_nnz >= 0x7FFFFFFF or C >= 0x7FFFFFFF) else 0
        idx_dt = np.dtype("int64") if idx_i64 else np.dtype("int32")
        need_bytes = indptr.nbytes + total_nnz * (idx_dt.itemsize + c_dt.itemsize)
        _memory.check(
            need_bytes,
            lambda: f"Decoding CSCMMatrix {self.shape} ({total_nnz:,} nnz) to CSR",
        )

        indices = np.empty(total_nnz, dtype=idx_dt)
        data = np.empty(total_nnz, dtype=c_dt)
        if total_nnz > 0:
            M.to_csr_fill(cv, nz_only, indptr, indices, idx_i64, data, ok_tag, nt)
        if c_dt != self.dtype:
            data = data.astype(self.dtype)
        ip_out = indptr.astype(np.int32) if not idx_i64 else indptr
        return sp.csr_matrix((data, indices, ip_out), shape=(R, C))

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
            lambda: f"Decoding CSCMMatrix {self.shape} ({total_nnz:,} nnz) to CSC",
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
                lambda: f"Decoding CSCMMatrix {self.shape} to dense {dt} array",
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
            # Fill transposed by materializing base into transposed view of `res`
            base = self._base_matrix()
            if out is None and not self.has_offset and base._multi is None and c_dt == dt:
                cv = base._core_view()
                # When col_major=False, `res` is (C_base, R_base) C-contiguous == (R_base, C_base) F-contiguous.
                # When col_major=True, `res` is (C_base, R_base) F-contiguous, so `res.T` is (R_base, C_base) C-contiguous.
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
                # When `res` is F-contiguous `(R, C)`, `res.T` is C-contiguous `(C, R)` over the same column-major memory!
                M.to_dense(cv, res.T if col_major else res, ok_tag, col_major, nt)
                return res
            buf = np.empty((R, C), dtype=c_dt, order="F" if col_major else "C")
            M.to_dense(cv, buf.T if col_major else buf, ok_tag, col_major, nt)
            res[...] = buf
            return res

        # Has additive Offset: evaluate Layer 1 + Layer 2 in bounded row chunks so we never allocate a 2nd N x G buffer!
        cv_f64 = self._core_view(force_f64=True)
        off = self._pipe.offset
        assert off is not None
        step = max(1, min(4096, _memory.chunk_bytes(64 << 20) // max(C * 8, 1)))
        for r0 in range(0, R, step):
            r1 = min(r0 + step, R)
            sub_mat = self[r0:r1]
            sub_cv = sub_mat._pipe.build_core_view(
                self._store.core, r1 - r0, C, sub_mat._row_idx, self._col_idx, force_f64=True
            )
            panel = np.empty((r1 - r0, C), dtype=np.float64)
            M.to_dense(sub_cv, panel, M.OK_F64, False, nt)
            panel += off.dense_block(r0, r1)
            res[r0:r1] = panel
        _ = cv_f64
        return res

    def todense(self, order: str | None = None, out: np.ndarray | None = None) -> np.ndarray:
        return self.toarray(order=order, out=out)

    # ------------------------------------------------------------------
    # Pipeline Transform Application Helpers
    # ------------------------------------------------------------------

    def _map_pipes(self, fn_single, *, row_vec: np.ndarray | None = None) -> CSCMMatrix:
        """Apply `fn_single(pipe, sub_row_vec)` across un-transposed `self` (single or multi-pipeline)."""
        assert not self._T
        if self._multi is None:
            new_p = fn_single(self._pipe, row_vec)
            return CSCMMatrix._from_parts(self._store, new_p, row_idx=self._row_idx, col_idx=self._col_idx)

        m = self._multi
        new_pipes = tuple(
            fn_single(m.pipes[pid], None if row_vec is None else row_vec[m.formula_out_rows[pid]])
            for pid in range(m.n_pipes)
        )
        new_multi = _MultiPipelineState(
            new_pipes, m.pipe_of_row, m.local_row, m.formula_store_rows, m.formula_out_rows
        )
        return CSCMMatrix._from_parts(self._store, new_pipes[0], col_idx=self._col_idx, multi=new_multi)

    def _apply_nonzero_op(self, code: int, arg: float = 0.0, arg2: float = 0.0, *, out_dtype: np.dtype | None = None) -> CSCMMatrix:
        dt = _float_out_dtype(self.dtype) if out_dtype is None else np.dtype(out_dtype)
        base = self._base_matrix()
        op = NonzeroOp(code, float(arg), float(arg2), None)
        res = base._map_pipes(lambda p, _: p.append_nonzero_op(op, dt))
        return res.T if self._T else res

    def _scale_scalar(self, alpha: float, out_dtype: np.dtype) -> CSCMMatrix:
        base = self._base_matrix()
        res = base._map_pipes(lambda p, _: p.scale_scalar(float(alpha), out_dtype))
        return res.T if self._T else res

    def _scale_axis_vec(self, vec: np.ndarray, axis_of_vec: int, out_dtype: np.dtype) -> CSCMMatrix:
        """Multiply along `axis_of_vec` (`0` = per-row `[R]`, `1` = per-col `[C]` in `self.shape`)."""
        base_ax = (1 - axis_of_vec) if self._T else axis_of_vec
        base = self._base_matrix()
        v = np.asarray(vec, dtype=np.float64).reshape(-1)
        if base_ax == 0:
            if len(v) != base._base_rows:
                raise ValueError(f"Row scale vector length {len(v)} != {base._base_rows}")
            res = base._map_pipes(lambda p, sub_v: p.scale_rows(sub_v, out_dtype), row_vec=v)
        else:
            if len(v) != base._base_cols:
                raise ValueError(f"Column scale vector length {len(v)} != {base._base_cols}")
            res = base._map_pipes(lambda p, _: p.scale_cols(v, out_dtype))
        return res.T if self._T else res

    def add_offset(self, term: OffsetTerm, *, dtype: Any = None) -> CSCMMatrix:
        """Lazily add a structured `LowRankOffset` or `GroupOffset` without densifying `N x G`."""
        dt = _float_out_dtype(self.dtype) if dtype is None else np.dtype(dtype)
        if self._T:
            if isinstance(term, LowRankOffset):
                base_term: OffsetTerm = LowRankOffset(term.v, term.u)
            else:
                raise ValueError("GroupOffset must be added to an un-transposed CSCMMatrix (rows = cells)")
            return self.T.add_offset(base_term, dtype=dt).T

        if term.shape != self.shape:
            raise ValueError(f"Offset shape {term.shape} does not match matrix shape {self.shape}")
        base = self._base_matrix()
        if base._multi is None:
            new_p = base._pipe.add_offset_term(term, dt)
            return CSCMMatrix._from_parts(base._store, new_p, row_idx=base._row_idx, col_idx=base._col_idx)
        m = base._multi
        new_pipes = tuple(
            m.pipes[pid].add_offset_term(term.slice(m.formula_out_rows[pid], None), dt) for pid in range(m.n_pipes)
        )
        new_multi = _MultiPipelineState(
            new_pipes, m.pipe_of_row, m.local_row, m.formula_store_rows, m.formula_out_rows
        )
        return CSCMMatrix._from_parts(base._store, new_pipes[0], col_idx=base._col_idx, multi=new_multi)

    def add_group_offset(
        self,
        group_id: np.ndarray | Sequence[int],
        table: np.ndarray,
        row_scale: np.ndarray | None = None,
        *,
        subtract: bool = False,
    ) -> CSCMMatrix:
        """Lazily add (or `subtract=True`) a per-group lookup vector `row_scale[i] * table[group_id[i]]`."""
        tab = np.asarray(table, dtype=np.float64)
        if subtract:
            tab = -tab
        term = GroupOffset(np.asarray(group_id, dtype=np.int32), tab, row_scale)
        return self.add_offset(term)

    # ------------------------------------------------------------------
    # Lazy Arithmetic, Comparisons, & NumPy Ufunc / Function Dispatch
    # ------------------------------------------------------------------

    def __pos__(self) -> CSCMMatrix:
        return self

    def __neg__(self) -> CSCMMatrix:
        dt = np.dtype("float32") if self.dtype == np.dtype("float32") else np.dtype("float64")
        return self._scale_scalar(-1.0, dt)

    def __abs__(self) -> CSCMMatrix:
        if self.is_identity:
            return self
        return self._apply_nonzero_op(OP_ABS, out_dtype=self.dtype if self.dtype.kind == "f" else np.dtype("float64"))

    def _mul_other(self, other) -> CSCMMatrix | Any:
        if sp.issparse(other):
            return NotImplemented
        arr = np.asarray(other)
        if arr.dtype.kind not in ("b", "i", "u", "f"):
            return NotImplemented
        out_dt = _promote_arith_dtype(self.dtype, arr.dtype, truediv=False)
        R, C = self.shape
        if arr.ndim == 0 or arr.size == 1 and arr.shape in ((1,), (1, 1)):
            return self._scale_scalar(float(arr.reshape(-1)[0]), out_dt)
        if arr.ndim == 1 and len(arr) == C:
            return self._scale_axis_vec(arr, 1, out_dt)
        if arr.ndim == 2:
            if arr.shape == (1, C):
                return self._scale_axis_vec(arr[0], 1, out_dt)
            if arr.shape == (R, 1):
                return self._scale_axis_vec(arr[:, 0], 0, out_dt)
        raise ValueError(
            f"CSCMMatrix lazy multiplication supports scalars, row vectors ({R}, 1), or column vectors "
            f"(1, {C}) / ({C},); got shape {arr.shape}."
        )

    def __mul__(self, other):
        return self._mul_other(other)

    def __rmul__(self, other):
        return self._mul_other(other)

    def __imul__(self, other) -> CSCMMatrix:
        res = self._mul_other(other)
        if res is NotImplemented:
            return NotImplemented
        return self._assign_from(res)

    def multiply(self, other) -> CSCMMatrix:
        res = self._mul_other(other)
        if res is NotImplemented:
            raise TypeError(f"Unsupported operand type {type(other)!r} for CSCMMatrix.multiply")
        return res

    def __truediv__(self, other):
        if sp.issparse(other):
            return NotImplemented
        arr = np.asarray(other)
        if arr.dtype.kind not in ("b", "i", "u", "f"):
            return NotImplemented
        out_dt = _promote_arith_dtype(self.dtype, arr.dtype, truediv=True)
        with np.errstate(divide="ignore", invalid="ignore"):
            inv = 1.0 / arr.astype(np.float64)
        R, C = self.shape
        if inv.ndim == 0 or inv.size == 1 and inv.shape in ((1,), (1, 1)):
            return self._scale_scalar(float(inv.reshape(-1)[0]), out_dt)
        if inv.ndim == 1 and len(inv) == C:
            return self._scale_axis_vec(inv, 1, out_dt)
        if inv.ndim == 2:
            if inv.shape == (1, C):
                return self._scale_axis_vec(inv[0], 1, out_dt)
            if inv.shape == (R, 1):
                return self._scale_axis_vec(inv[:, 0], 0, out_dt)
        raise ValueError(
            f"CSCMMatrix lazy division supports scalars, row vectors ({R}, 1), or column vectors "
            f"(1, {C}) / ({C},); got shape {arr.shape}."
        )

    def __itruediv__(self, other) -> CSCMMatrix:
        res = self.__truediv__(other)
        if res is NotImplemented:
            return NotImplemented
        return self._assign_from(res)

    def _add_other(self, other, *, sign: float = 1.0):
        if isinstance(other, LowRankOffset) or isinstance(other, GroupOffset) or isinstance(other, CompositeOffset):
            term = other if sign == 1.0 else other.scale_scalar(sign)
            return self.add_offset(term)
        if sp.issparse(other) or isinstance(other, CSCMMatrix):
            return NotImplemented
        arr = np.asarray(other)
        if arr.dtype.kind not in ("b", "i", "u", "f"):
            return NotImplemented
        out_dt = _promote_arith_dtype(self.dtype, arr.dtype)
        R, C = self.shape
        if arr.ndim == 0 or (arr.size == 1 and arr.shape in ((1,), (1, 1))):
            val = sign * float(arr.reshape(-1)[0])
            if val == 0.0:
                return self.astype(out_dt)
            return self.add_offset(LowRankOffset.from_scalar(R, C, val), dtype=out_dt)
        if arr.ndim == 1 and len(arr) == C:
            v = sign * arr.astype(np.float64)
            if np.all(v == 0.0):
                return self.astype(out_dt)
            return self.add_offset(LowRankOffset.from_col_vec(R, v), dtype=out_dt)
        if arr.ndim == 2:
            if arr.shape == (1, C):
                v = sign * arr[0].astype(np.float64)
                if np.all(v == 0.0):
                    return self.astype(out_dt)
                return self.add_offset(LowRankOffset.from_col_vec(R, v), dtype=out_dt)
            if arr.shape == (R, 1):
                v = sign * arr[:, 0].astype(np.float64)
                if np.all(v == 0.0):
                    return self.astype(out_dt)
                return self.add_offset(LowRankOffset.from_row_vec(v, C), dtype=out_dt)
        raise ValueError(
            f"Adding a full {arr.shape} dense array to CSCMMatrix {self.shape} would materialize O(N*G) RAM. "
            f"Use broadcast row/column vectors, LowRankOffset(u, v), or GroupOffset(group_id, table)."
        )

    def __add__(self, other):
        return self._add_other(other, sign=1.0)

    def __radd__(self, other):
        return self._add_other(other, sign=1.0)

    def __sub__(self, other):
        return self._add_other(other, sign=-1.0)

    def __rsub__(self, other):
        return (-self)._add_other(other, sign=1.0)

    def __iadd__(self, other) -> CSCMMatrix:
        res = self._add_other(other, sign=1.0)
        if res is NotImplemented:
            return NotImplemented
        return self._assign_from(res)

    def __isub__(self, other) -> CSCMMatrix:
        res = self._add_other(other, sign=-1.0)
        if res is NotImplemented:
            return NotImplemented
        return self._assign_from(res)

    def __pow__(self, power) -> CSCMMatrix:
        p = float(power)
        if p <= 0.0 or not math.isfinite(p):
            raise ValueError(f"Lazy power requires a finite positive exponent (so 0**p == 0), got {power!r}")
        out_dt = _float_out_dtype(self.dtype)
        if p == 1.0:
            return self.astype(out_dt)
        if p == 0.5:
            return self._apply_nonzero_op(OP_SQRT, out_dtype=out_dt)
        return self._apply_nonzero_op(OP_POW, arg=p, out_dtype=out_dt)

    def power(self, n, dtype=None) -> CSCMMatrix:
        res = self.__pow__(n)
        return res if dtype is None else res.astype(dtype)

    def sqrt(self) -> CSCMMatrix:
        return self._apply_nonzero_op(OP_SQRT)

    def log1p(self, *, base: float | None = None) -> CSCMMatrix:
        arg = 0.0
        if base is not None:
            b = float(base)
            if b in (2.0, 10.0):
                arg = b
            elif math.isclose(b, math.e, rel_tol=1e-15):
                arg = 0.0
            else:
                if b <= 0.0 or b == 1.0:
                    raise ValueError(f"Invalid logarithm base {base!r}")
                return self._apply_nonzero_op(OP_LOG1P, 0.0) * (1.0 / math.log(b))
        return self._apply_nonzero_op(OP_LOG1P, arg=arg)

    def expm1(self, *, base: float | None = None) -> CSCMMatrix:
        arg = 0.0
        if base is not None:
            b = float(base)
            if b in (2.0, 10.0):
                arg = b
            elif math.isclose(b, math.e, rel_tol=1e-15):
                arg = 0.0
            else:
                if b <= 0.0:
                    raise ValueError(f"Invalid exponential base {base!r}")
                return (self * math.log(b))._apply_nonzero_op(OP_EXPM1, 0.0)
        return self._apply_nonzero_op(OP_EXPM1, arg=arg)

    def arcsinh(self) -> CSCMMatrix:
        return self._apply_nonzero_op(OP_ASINH)

    def clip(self, a_min=None, a_max=None) -> CSCMMatrix:
        lo = -math.inf if a_min is None else float(a_min)
        hi = math.inf if a_max is None else float(a_max)
        if lo > hi:
            raise ValueError(f"clip requires a_min <= a_max, got a_min={a_min}, a_max={a_max}")
        if not (lo <= 0.0 <= hi):
            raise ValueError(
                f"Lazy zero-preserving clip requires a_min <= 0 <= a_max so 0 stays 0, got [{lo}, {hi}]"
            )
        dt = self.dtype if self.dtype.kind == "f" else np.dtype("float64")
        return self._apply_nonzero_op(OP_CLIP, arg=lo, arg2=hi, out_dtype=dt)

    # Zero-preserving threshold comparisons (`X > thr` where `thr >= 0`, `X != 0`)
    def __gt__(self, other) -> CSCMMatrix:
        arr = np.asarray(other)
        if arr.ndim == 0 or (arr.size == 1 and arr.shape in ((1,), (1, 1))):
            thr = float(arr.reshape(-1)[0])
            if thr >= 0.0 and not self.has_offset:
                return self._apply_nonzero_op(OP_GT, arg=thr, out_dtype=np.dtype("bool"))
        if arr.ndim == 2 and arr.shape == (self.shape[0], 1) and not self._T and not self.has_offset:
            vec = np.asarray(arr[:, 0], dtype=np.float64)
            if np.all(vec >= 0.0):
                base = self._base_matrix()
                res = base._map_pipes(
                    lambda p, sub_v: p.append_nonzero_op(NonzeroOp(OP_GT, vec=sub_v), np.dtype("bool")),
                    row_vec=vec,
                )
                return res
        raise ValueError(
            "Lazy '>' on CSCMMatrix requires threshold >= 0 (scalar or (N, 1) row vector) without additive offset "
            "so structural zeros evaluate to False."
        )

    def __lt__(self, other) -> CSCMMatrix:
        return (-self) > (-np.asarray(other))

    def __ge__(self, other) -> CSCMMatrix:
        arr = np.asarray(other)
        if arr.ndim == 0:
            thr = float(arr)
            if thr > 0.0 and not self.has_offset:
                # `v >= thr` <-> `v > nextafter(thr, -inf)` for IEEE-754 float64!
                return self._apply_nonzero_op(OP_GT, arg=math.nextafter(thr, -math.inf), out_dtype=np.dtype("bool"))
        raise ValueError("Lazy '>=' on CSCMMatrix requires scalar threshold > 0 without additive offset.")

    def __le__(self, other) -> CSCMMatrix:
        return (-self) >= (-np.asarray(other))

    def __ne__(self, other):  # type: ignore[override]
        if isinstance(other, (int, float, np.number)) and float(other) == 0.0 and not self.has_offset:
            return self.astype(bool)
        return False if not isinstance(other, CSCMMatrix) else (self is not other)

    def __eq__(self, other):  # type: ignore[override]
        if isinstance(other, CSCMMatrix):
            return (
                self._store is other._store
                and self._T == other._T
                and self._pipe == other._pipe
                and self._multi == other._multi
                and np.array_equal(
                    self._row_idx if self._row_idx is not None else np.empty(0),
                    other._row_idx if other._row_idx is not None else np.empty(0),
                )
                and np.array_equal(
                    self._col_idx if self._col_idx is not None else np.empty(0),
                    other._col_idx if other._col_idx is not None else np.empty(0),
                )
            )
        return False

    def __array_ufunc__(self, ufunc, method, *inputs, **kwargs):
        if method != "__call__":
            return NotImplemented

        out_kw = kwargs.get("out", None)
        inplace_self = False
        if out_kw is not None:
            if isinstance(out_kw, tuple) and len(out_kw) == 1 and out_kw[0] is self:
                inplace_self = True
            elif out_kw is self:
                inplace_self = True
            else:
                return NotImplemented

        name = ufunc.__name__
        res: Any = NotImplemented

        if len(inputs) == 1 and inputs[0] is self:
            if name == "log1p":
                res = self.log1p()
            elif name == "expm1":
                res = self.expm1()
            elif name == "sqrt":
                res = self.sqrt()
            elif name == "arcsinh":
                res = self.arcsinh()
            elif name in ("abs", "fabs", "absolute"):
                res = abs(self)
            elif name == "negative":
                res = -self
            elif name == "positive":
                res = self
            elif name == "sign":
                res = self._apply_nonzero_op(OP_SIGN)
            elif name == "floor":
                res = self._apply_nonzero_op(OP_FLOOR, out_dtype=self.dtype)
            elif name == "ceil":
                res = self._apply_nonzero_op(OP_CEIL, out_dtype=self.dtype)
            elif name == "rint":
                res = self._apply_nonzero_op(OP_RINT, out_dtype=self.dtype)
            elif name == "trunc":
                res = self._apply_nonzero_op(OP_TRUNC, out_dtype=self.dtype)
            elif name == "square":
                res = self ** 2.0
        elif len(inputs) == 2:
            a, b = inputs
            if name == "multiply":
                res = self._mul_other(b) if a is self else self._mul_other(a)
            elif name == "true_divide" and a is self:
                res = self.__truediv__(b)
            elif name == "add":
                res = self._add_other(b, sign=1.0) if a is self else self._add_other(a, sign=1.0)
            elif name == "subtract":
                res = self._add_other(b, sign=-1.0) if a is self else (-self)._add_other(a, sign=1.0)
            elif name == "power" and a is self:
                res = self.__pow__(b)
            elif name == "matmul":
                res = self.__matmul__(b) if a is self else self.__rmatmul__(a)
            elif name == "greater" and a is self:
                res = self.__gt__(b)
            elif name == "greater_equal" and a is self:
                res = self.__ge__(b)
            elif name == "less" and a is self:
                res = self.__lt__(b)
            elif name == "less_equal" and a is self:
                res = self.__le__(b)
        elif len(inputs) == 3 and name == "clip" and inputs[0] is self:
            res = self.clip(inputs[1], inputs[2])

        if res is NotImplemented:
            return NotImplemented
        if inplace_self and isinstance(res, CSCMMatrix):
            return self._assign_from(res)
        return res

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

    # ------------------------------------------------------------------
    # SpMM / SpMV (`@` and `__rmatmul__`)
    # ------------------------------------------------------------------

    def _layer1_matmul(self, D: np.ndarray) -> np.ndarray:
        """Compute Layer-1 `Z @ D` on un-transposed `self` (`D: [C, k]` or `[C]`, `float32` or `float64`)."""
        assert not self._T
        is_1d = D.ndim == 1
        d_dt = np.dtype("float32") if (D.dtype == np.float32 and self.dtype == np.float32 and not self.has_offset) else np.dtype("float64")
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

        # Ensure row-stride compatibility (`strides[1] == itemsize` and `strides[0] >= k * itemsize`)
        esz = d_dt.itemsize
        if d2.strides[1] != esz or d2.strides[0] < k * esz or (d2.strides[0] % esz) != 0:
            d2 = np.ascontiguousarray(d2, dtype=d_dt)
        ldd = int(d2.strides[0] // esz)
        tag = M.OK_F32 if d_dt == np.dtype("float32") else M.OK_F64
        nt = get_num_threads()

        if self._multi is not None:
            for sub, out_r in self._iter_partitions():
                y_sub = np.zeros((len(out_r), k), dtype=d_dt)
                cv = sub._core_view(force_f64=(d_dt == np.dtype("float64")))
                M.matmul(cv, d2, ldd, k, tag, nt, y_sub, k)
                out[out_r] = y_sub
        else:
            cv = self._core_view(force_f64=(d_dt == np.dtype("float64")))
            M.matmul(cv, d2, ldd, k, tag, nt, out, k)

        return out[:, 0] if is_1d else out

    def _layer1_rmatmul(self, U: np.ndarray) -> np.ndarray:
        """Compute Layer-1 `Z.T @ U` on un-transposed `self` (`U: [R, k]` or `[R]`, `float32` or `float64`)."""
        assert not self._T
        is_1d = U.ndim == 1
        u_dt = np.dtype("float32") if (U.dtype == np.float32 and self.dtype == np.float32 and not self.has_offset) else np.dtype("float64")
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
                cv = sub._core_view(force_f64=(u_dt == np.dtype("float64")))
                M.rmatmul(cv, u_sub, k, k, tag, nt, z_sub, k)
                out += z_sub
        else:
            cv = self._core_view(force_f64=(u_dt == np.dtype("float64")))
            M.rmatmul(cv, u2, ldu, k, tag, nt, out, k)

        return out[:, 0] if is_1d else out

    def _layer1_matmul_sparse(self, W: sp.spmatrix | sp.sparray) -> np.ndarray:
        """Compute dense `[R, k]` Layer-1 product `Z @ W_sparse` (`P6` `score_genes`) without materializing `Z`."""
        assert not self._T
        w_csr = W.tocsr()
        if w_csr.shape[0] != self._base_cols:
            raise ValueError(f"Dimension mismatch in matmul_sparse: {self.shape} @ {w_csr.shape}")
        R, C = self._base_rows, self._base_cols
        k = int(w_csr.shape[1])
        d_dt = np.dtype("float32") if (w_csr.dtype == np.float32 and self.dtype == np.float32 and not self.has_offset) else np.dtype("float64")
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
                cv = sub._core_view(force_f64=(d_dt == np.dtype("float64")))
                M.matmul_sparse(cv, ip, idx, dat, w_nnz, k, tag, nt, y_sub, k)
                out[out_r] = y_sub
        else:
            cv = self._core_view(force_f64=(d_dt == np.dtype("float64")))
            M.matmul_sparse(cv, ip, idx, dat, w_nnz, k, tag, nt, out, k)
        return out

    def matmul_sparse(self, other: sp.spmatrix | sp.sparray) -> np.ndarray:
        """Compute dense `self @ W_sparse` directly from compressed records without materializing `self.tocsr()`."""
        if not sp.issparse(other):
            return self.__matmul__(other)
        if other.shape[0] != self.shape[1]:
            raise ValueError(f"matmul shape mismatch: {self.shape} @ {other.shape}")
        out_dt = (
            np.dtype("float32")
            if (self.dtype == np.dtype("float32") and other.dtype == np.dtype("float32"))
            else np.dtype("float64")
        )
        if self._T:
            # `(Z.T) @ W_sparse = (W_sparse.T @ Z).T`: dense if small `other.shape[1]`
            return self.__matmul__(other.toarray())
        res = self._layer1_matmul_sparse(other)
        if self.has_offset:
            w_dense = other.toarray().astype(np.float64, copy=False)
            res = res.astype(np.float64, copy=False)
            for sub, out_r in self._iter_partitions():
                if sub._pipe.offset is not None:
                    res[out_r, :] += sub._pipe.offset.matmat(w_dense)
        return res.astype(out_dt, copy=False)

    def __matmul__(self, other) -> np.ndarray:
        if sp.issparse(other):
            return self.matmul_sparse(other)
        arr = np.asarray(other)
        if arr.ndim not in (1, 2):
            raise ValueError(f"CSCMMatrix @ other requires a 1D or 2D array, got {arr.ndim}D")
        if arr.shape[0] != self.shape[1]:
            raise ValueError(f"matmul shape mismatch: {self.shape} @ {arr.shape}")

        out_dt = (
            np.dtype("float32")
            if (self.dtype == np.dtype("float32") and arr.dtype == np.dtype("float32"))
            else np.dtype("float64")
        )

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
        arr = np.asarray(other)
        if arr.ndim == 1:
            if len(arr) != self.shape[0]:
                raise ValueError(f"rmatmul shape mismatch: {arr.shape} @ {self.shape}")
            return self.T.__matmul__(arr)
        if arr.ndim == 2:
            if arr.shape[1] != self.shape[0]:
                raise ValueError(f"rmatmul shape mismatch: {arr.shape} @ {self.shape}")
            return (self.T.__matmul__(arr.T)).T
        raise ValueError(f"other @ CSCMMatrix requires a 1D or 2D array, got {arr.ndim}D")

    def dot(self, other) -> np.ndarray:
        arr = np.asarray(other)
        if arr.ndim == 0:
            return (self * arr).toarray()
        return self.__matmul__(arr)

    # ------------------------------------------------------------------
    # Reductions, Exact Moments (`mean_var`), Grouped Ops, & Wilcoxon
    # ------------------------------------------------------------------

    def _layer1_group_col_sums(
        self, sub_mat: CSCMMatrix, group_id: np.ndarray, n_groups: int, row_scale: np.ndarray | None
    ) -> np.ndarray:
        """Compute `sum_{i: group_id[i] == b} row_scale[i] * Z[i, :]` (`float64[n_groups, C]`) in 1 C pass."""
        assert not sub_mat._T and sub_mat._multi is None
        if n_groups == 0 or sub_mat._base_rows == 0 or sub_mat._base_cols == 0:
            return np.zeros((n_groups, sub_mat._base_cols), dtype=np.float64)
        p_z = TransformPipeline(sub_mat._pipe.ops, sub_mat._pipe.r_post, sub_mat._pipe.c_post, None, np.dtype("float64"))
        if row_scale is not None:
            p_z = p_z.scale_rows(row_scale, np.dtype("float64"))
        cv = p_z.build_core_view(
            sub_mat._store.core, sub_mat._base_rows, sub_mat._base_cols, sub_mat._row_idx, sub_mat._col_idx, force_f64=True
        )
        out_sum = np.zeros((n_groups, sub_mat._base_cols), dtype=np.float64)
        M.group_reduce(cv, np.ascontiguousarray(group_id, dtype=np.int32), int(n_groups), None, False, False, get_num_threads(), None, out_sum, None)
        return out_sum

    @staticmethod
    def _wrap_axis_result(val, axis: int | None, shape: tuple[int, int], keepdims: bool, out: np.ndarray | None = None):
        if axis is None:
            res = np.array([[val]]) if keepdims else val
            if out is not None:
                out[...] = res
                return out
            return res
        ax = axis if axis >= 0 else axis + 2
        arr = np.asarray(val)
        if keepdims:
            arr = arr.reshape((1, shape[1]) if ax == 0 else (shape[0], 1))
        if out is not None:
            out[...] = arr
            return out
        return arr

    def axis_nnz(self, axis: int = 0) -> np.ndarray:
        """Exact nonzero count along `axis` (`0` -> per-col `[C]`, `1` -> per-row `[R]`)."""
        ax = axis if axis >= 0 else axis + 2
        if ax not in (0, 1):
            raise ValueError(f"axis must be 0 or 1, got {axis}")
        base_ax = (1 - ax) if self._T else ax
        base = self._base_matrix()
        R, C = base._base_rows, base._base_cols

        if not base.has_offset and base._multi is None:
            if len(base._pipe.ops) == 0 and base._pipe.r_post is None and base._pipe.c_post is None and base._col_idx is None:
                if base_ax == 1:
                    cn = base._store.cell_nnz if base._row_idx is None else base._store.cell_nnz[base._row_idx]
                    return cn.astype(np.int64)
                if base._row_idx is None and base._store.gene_nnz_exact:
                    return base._store.gene_nnz.astype(np.int64)
            cv = base._core_view()
            nz_only = base._pipe.eval_mode != M.EVAL_RAW
            nt = get_num_threads()
            if base_ax == 1:
                out = np.zeros(R, dtype=np.int64)
                M.reduce(cv, nz_only, nt, None, None, out, None, None, None, None, None, None, None)
                return out
            out = np.zeros(C, dtype=np.int64)
            M.reduce(cv, nz_only, nt, None, None, None, None, None, None, None, out, None, None)
            return out

        if not base.has_offset and base._multi is not None:
            if base_ax == 1:
                out = np.zeros(R, dtype=np.int64)
                for sub, out_r in base._iter_partitions():
                    out[out_r] = sub.axis_nnz(axis=1)
                return out
            out = np.zeros(C, dtype=np.int64)
            for sub, _ in base._iter_partitions():
                out += sub.axis_nnz(axis=0)
            return out

        # Has additive offset -> stream bounded row chunks
        if base_ax == 1:
            out = np.zeros(R, dtype=np.int64)
            for r0, r1 in base.chunk_ranges(axis=0):
                out[r0:r1] = np.count_nonzero(base[r0:r1].toarray(), axis=1)
            return out
        out = np.zeros(C, dtype=np.int64)
        for r0, r1 in base.chunk_ranges(axis=0):
            out += np.count_nonzero(base[r0:r1].toarray(), axis=0)
        return out

    def count_nonzero(self, axis: int | None = None) -> int | np.ndarray:
        """Return exact non-zero count (`int` when `axis is None`, `int64` 1D array when `axis in (0, 1)`)."""
        if axis is None:
            return self.nnz
        return self.axis_nnz(axis=axis)

    def is_nonnegative_integer(self) -> bool:
        """Check whether all entries are non-negative integers without full-matrix decoding."""
        if self.is_identity and (self.dtype != np.dtype("float32") or self._store.max_value <= 16_777_216):
            return True
        if self.dtype.kind == "u" or self.dtype == np.dtype("bool"):
            return True
        if self.dtype.kind == "i":
            R, C = self.shape
            return True if (R == 0 or C == 0) else bool(self.min() >= 0)
        base = self._base_matrix()
        if not base.has_offset:
            for r0, r1 in base.chunk_ranges(axis=0):
                d = base[r0:r1].tocsr().data
                if len(d) > 0 and (np.signbit(d).any() or np.any((d % 1) != 0)):
                    return False
            return True
        for r0, r1 in base.chunk_ranges(axis=0):
            blk = base[r0:r1].toarray()
            if blk.size > 0 and (np.signbit(blk).any() or np.any((blk % 1) != 0)):
                return False
        return True

    def power(self, n: float | int, dtype=None) -> CSCMMatrix:
        """Element-wise power `self ** n` with optional output `dtype`."""
        res = self**n
        return res if dtype is None else res.astype(dtype)

    def _default_sum_dtype(self) -> np.dtype:
        if self.dtype.kind == "u":
            return np.dtype("uint64")
        if self.dtype.kind in ("i", "b"):
            return np.dtype("int64")
        if self.dtype == np.dtype("float32"):
            return np.dtype("float32")
        return np.dtype("float64")

    def sum(self, axis: int | None = None, dtype=None, out: np.ndarray | None = None, keepdims: bool = False):
        R, C = self.shape
        if axis is not None:
            ax = axis if axis >= 0 else axis + 2
            if ax not in (0, 1):
                raise ValueError(f"axis must be 0, 1, or None, got {axis}")
        else:
            ax = None

        base = self._base_matrix()
        bR, bC = base._base_rows, base._base_cols
        nt = get_num_threads()
        tgt_dt = np.dtype(dtype) if dtype is not None else self._default_sum_dtype()

        # Match NumPy semantics when summing floating values into an explicit integer accumulator (`np.sum(f, dtype=int64)`
        # truncates each element to `tgt_dt` before summing!)
        if dtype is not None and tgt_dt.kind in ("i", "u") and self.dtype.kind == "f" and not base.is_identity:
            if ax is None:
                tot_i = tgt_dt.type(0)
                if not base.has_offset:
                    for r0, r1 in base.chunk_ranges(axis=0):
                        d = base[r0:r1].tocsr().data.astype(tgt_dt)
                        tot_i = tgt_dt.type(tot_i + d.sum(dtype=tgt_dt))
                else:
                    for r0, r1 in base.chunk_ranges(axis=0):
                        tot_i = tgt_dt.type(tot_i + np.sum(base[r0:r1].toarray(), dtype=tgt_dt))
                return self._wrap_axis_result(tot_i, None, (R, C), keepdims, out)
            base_ax = (1 - ax) if self._T else ax
            acc = np.zeros(bR if base_ax == 1 else bC, dtype=tgt_dt)
            for r0, r1 in base.chunk_ranges(axis=0):
                if not base.has_offset:
                    csr_b = base[r0:r1].tocsr().astype(tgt_dt)
                    s_b = np.asarray(csr_b.sum(axis=base_ax, dtype=tgt_dt)).reshape(-1)
                else:
                    s_b = np.sum(base[r0:r1].toarray(), axis=base_ax, dtype=tgt_dt)
                if base_ax == 1:
                    acc[r0:r1] = s_b
                else:
                    acc += s_b
            return self._wrap_axis_result(acc, ax, (R, C), keepdims, out)

        # Fast O(N) metadata shortcut for untransformed counts without column subsetting
        if (
            base.is_identity
            and base._col_idx is None
            and (self.dtype != np.dtype("float32") or base._store.max_value <= 16_777_216)
        ):
            ct = base._store.cell_total if base._row_idx is None else base._store.cell_total[base._row_idx]
            if ax is None:
                tot = int(ct.sum(dtype=np.uint64))
                val_s = tgt_dt.type(tot)
                return self._wrap_axis_result(val_s, None, (R, C), keepdims, out)
            base_ax = (1 - ax) if self._T else ax
            if base_ax == 1:
                return self._wrap_axis_result(ct.astype(tgt_dt), ax, (R, C), keepdims, out)

        if base.is_raw:
            cv = base._core_view()
            if ax is None:
                rs = np.zeros(bR, dtype=np.uint64)
                M.reduce_u64(cv, nt, rs, None, None, None, None, None, None, None)
                val_s = tgt_dt.type(rs.sum(dtype=np.uint64))
                return self._wrap_axis_result(val_s, None, (R, C), keepdims, out)
            base_ax = (1 - ax) if self._T else ax
            if base_ax == 1:
                rs = np.zeros(bR, dtype=np.uint64)
                M.reduce_u64(cv, nt, rs, None, None, None, None, None, None, None)
                return self._wrap_axis_result(rs.astype(tgt_dt), ax, (R, C), keepdims, out)
            cs = np.zeros(bC, dtype=np.uint64)
            M.reduce_u64(cv, nt, None, None, None, None, cs, None, None, None)
            return self._wrap_axis_result(cs.astype(tgt_dt), ax, (R, C), keepdims, out)

        # Transformed or offset-bearing float64 accumulation
        if ax is None:
            r_sums = self.sum(axis=1, dtype=np.float64)
            val_f = tgt_dt.type(r_sums.sum(dtype=np.float64))
            return self._wrap_axis_result(val_f, None, (R, C), keepdims, out)

        base_ax = (1 - ax) if self._T else ax
        if base_ax == 1:
            rs = np.zeros(bR, dtype=np.float64)
            for sub, out_r in base._iter_partitions():
                cv = sub._core_view(force_f64=True)
                sub_rs = np.zeros(len(out_r), dtype=np.float64)
                M.reduce(cv, False, nt, sub_rs, None, None, None, None, None, None, None, None, None)
                if sub._pipe.offset is not None:
                    sub_rs += sub._pipe.offset.row_sums()
                rs[out_r] = sub_rs
            return self._wrap_axis_result(rs.astype(tgt_dt, copy=False), ax, (R, C), keepdims, out)

        cs = np.zeros(bC, dtype=np.float64)
        for sub, _ in base._iter_partitions():
            cv = sub._core_view(force_f64=True)
            sub_cs = np.zeros(bC, dtype=np.float64)
            M.reduce(cv, False, nt, None, None, None, None, None, sub_cs, None, None, None, None)
            if sub._pipe.offset is not None:
                sub_cs += sub._pipe.offset.col_sums()
            cs += sub_cs
        return self._wrap_axis_result(cs.astype(tgt_dt, copy=False), ax, (R, C), keepdims, out)

    def mean(self, axis: int | None = None, dtype=None, out: np.ndarray | None = None, keepdims: bool = False):
        R, C = self.shape
        default_mean_dt = np.dtype("float32") if self.dtype == np.dtype("float32") else np.dtype("float64")
        tgt_dt = np.dtype(dtype) if dtype is not None else default_mean_dt
        if axis is None:
            denom = R * C
            s = float(self.sum(axis=None, dtype=np.float64))
            val = tgt_dt.type(s / denom if denom > 0 else np.nan)
            return self._wrap_axis_result(val, None, (R, C), keepdims, out)
        ax = axis if axis >= 0 else axis + 2
        if ax not in (0, 1):
            raise ValueError(f"axis must be 0, 1, or None, got {axis}")
        denom = R if ax == 0 else C
        s = np.asarray(self.sum(axis=ax, dtype=np.float64), dtype=np.float64)
        with np.errstate(divide="ignore", invalid="ignore"):
            m = s / denom if denom > 0 else np.full_like(s, np.nan)
        return self._wrap_axis_result(m.astype(tgt_dt, copy=False), ax, (R, C), keepdims, out)

    def nanmean(self, axis: int | None = None, dtype=None) -> np.ndarray | np.floating:
        """Compute `NaN`-ignoring mean without full-matrix decoding."""
        R, C = self.shape
        default_dt = np.dtype("float32") if self.dtype == np.dtype("float32") else np.dtype("float64")
        tgt_dt = np.dtype(dtype) if dtype is not None else default_dt
        if R == 0 or C == 0:
            if axis is None:
                return tgt_dt.type(np.nan)
            ax = axis if axis >= 0 else axis + 2
            return np.full(C if ax == 0 else R, np.nan, dtype=tgt_dt)

        # Fast path when pipeline contains no NaNs: identical to `mean()`
        s_probe = self.sum(axis=None, dtype=np.float64)
        if np.isfinite(s_probe):
            return self.mean(axis=axis, dtype=tgt_dt)

        base = self._base_matrix()
        if axis is None:
            tot_s = 0.0
            tot_n = 0
            for r0, r1 in base.chunk_ranges(axis=0):
                blk = base[r0:r1].toarray().astype(np.float64, copy=False)
                fin = ~np.isnan(blk)
                tot_n += int(fin.sum())
                tot_s += float(np.nansum(blk))
            return tgt_dt.type(tot_s / tot_n if tot_n > 0 else np.nan)

        ax = axis if axis >= 0 else axis + 2
        base_ax = (1 - ax) if self._T else ax
        bR, bC = base._base_rows, base._base_cols
        if base_ax == 1:
            res = np.empty(bR, dtype=np.float64)
            for r0, r1 in base.chunk_ranges(axis=0):
                blk = base[r0:r1].toarray().astype(np.float64, copy=False)
                with np.errstate(invalid="ignore"):
                    res[r0:r1] = np.nanmean(blk, axis=1)
            return res.astype(tgt_dt, copy=False)

        col_s = np.zeros(bC, dtype=np.float64)
        col_n = np.zeros(bC, dtype=np.int64)
        for r0, r1 in base.chunk_ranges(axis=0):
            blk = base[r0:r1].toarray().astype(np.float64, copy=False)
            col_n += (~np.isnan(blk)).sum(axis=0)
            col_s += np.nansum(blk, axis=0)
        with np.errstate(divide="ignore", invalid="ignore"):
            m = np.where(col_n > 0, col_s / col_n, np.nan)
        return m.astype(tgt_dt, copy=False)

    def mean_var(self, axis: int = 0, *, correction: int | float = 0) -> tuple[np.ndarray, np.ndarray]:
        """Exact `float64` `(mean, var)` along `axis` (`0` or `1`) in 1 pass, including `Offset` cross-terms."""
        ax = axis if axis >= 0 else axis + 2
        if ax not in (0, 1):
            raise ValueError(f"axis must be 0 or 1, got {axis}")
        R, C = self.shape
        denom_n = R if ax == 0 else C
        out_len = C if ax == 0 else R
        if denom_n == 0:
            nan_arr = np.full(out_len, np.nan, dtype=np.float64)
            return nan_arr, nan_arr.copy()

        base = self._base_matrix()
        base_ax = (1 - ax) if self._T else ax
        nt = get_num_threads()

        if base_ax == 0:
            # Per-column moments across `bR` rows (`[bC]`)
            s1 = np.zeros(base._base_cols, dtype=np.float64)
            s2 = np.zeros(base._base_cols, dtype=np.float64)
            for sub, _ in base._iter_partitions():
                cv = sub._core_view(force_f64=True)
                cs = np.zeros(base._base_cols, dtype=np.float64)
                css = np.zeros(base._base_cols, dtype=np.float64)
                M.reduce(cv, False, nt, None, None, None, None, None, cs, css, None, None, None)
                if sub._pipe.offset is not None:
                    off = sub._pipe.offset
                    cs += off.col_sums()
                    z_only = CSCMMatrix._from_parts(
                        sub._store,
                        TransformPipeline(sub._pipe.ops, sub._pipe.r_post, sub._pipe.c_post, None, np.dtype("float64")),
                        row_idx=sub._row_idx,
                        col_idx=sub._col_idx,
                    )
                    o2, cross = off.col_sumsq_and_cross(
                        z_only._layer1_rmatmul,
                        lambda gid, B, rs, _z=z_only: self._layer1_group_col_sums(_z, gid, B, rs),
                    )
                    css += o2 + 2.0 * cross
                s1 += cs
                s2 += css
        else:
            # Per-row moments across `bC` columns (`[bR]`)
            s1 = np.zeros(base._base_rows, dtype=np.float64)
            s2 = np.zeros(base._base_rows, dtype=np.float64)
            for sub, out_r in base._iter_partitions():
                cv = sub._core_view(force_f64=True)
                rs = np.zeros(len(out_r), dtype=np.float64)
                rss = np.zeros(len(out_r), dtype=np.float64)
                M.reduce(cv, False, nt, rs, rss, None, None, None, None, None, None, None, None)
                if sub._pipe.offset is not None:
                    off = sub._pipe.offset
                    rs += off.row_sums()
                    z_only = CSCMMatrix._from_parts(
                        sub._store,
                        TransformPipeline(sub._pipe.ops, sub._pipe.r_post, sub._pipe.c_post, None, np.dtype("float64")),
                        row_idx=sub._row_idx,
                        col_idx=sub._col_idx,
                    )
                    o2, cross = off.row_sumsq_and_cross(z_only._layer1_matmul)
                    rss += o2 + 2.0 * cross
                s1[out_r] = rs
                s2[out_r] = rss

        mean = s1 / denom_n
        dof = denom_n - float(correction)
        if dof <= 0.0:
            var = np.full(out_len, np.nan, dtype=np.float64)
        else:
            # Numerically stable `sum((y - mean)^2) = s2 - s1 * mean`
            ss_centered = np.maximum(s2 - s1 * mean, 0.0)
            var = ss_centered / dof
        return mean, var

    def var(self, axis: int | None = None, dtype=None, out: np.ndarray | None = None, ddof: int | float = 0, keepdims: bool = False):
        R, C = self.shape
        tgt_dt = np.dtype(dtype) if dtype is not None else np.dtype("float64")
        if axis is None:
            n_tot = R * C
            dof = n_tot - float(ddof)
            if n_tot == 0 or dof <= 0:
                return self._wrap_axis_result(tgt_dt.type(np.nan), None, (R, C), keepdims, out)
            m_row, v_row = self.mean_var(axis=1, correction=0)
            s1 = m_row.sum() * C
            s2 = (v_row + m_row * m_row).sum() * C
            mean_all = s1 / n_tot
            val = tgt_dt.type(max(s2 - s1 * mean_all, 0.0) / dof)
            return self._wrap_axis_result(val, None, (R, C), keepdims, out)
        _, v = self.mean_var(axis=axis, correction=ddof)
        return self._wrap_axis_result(v.astype(tgt_dt, copy=False), axis, (R, C), keepdims, out)

    def std(self, axis: int | None = None, dtype=None, out: np.ndarray | None = None, ddof: int | float = 0, keepdims: bool = False):
        v = self.var(axis=axis, dtype=np.float64, ddof=ddof, keepdims=keepdims)
        s = np.sqrt(v)
        tgt_dt = np.dtype(dtype) if dtype is not None else np.dtype("float64")
        res = s.astype(tgt_dt, copy=False) if isinstance(s, np.ndarray) else tgt_dt.type(s)
        if out is not None:
            out[...] = res
            return out
        return res

    def _extrema(self, is_max: bool, axis: int | None = None, keepdims: bool = False, out: np.ndarray | None = None):
        R, C = self.shape
        if R == 0 or C == 0:
            raise ValueError(f"zero-size CSCMMatrix {self.shape} has no {'maximum' if is_max else 'minimum'}")
        if axis is None:
            row_ext = self._extrema(is_max, axis=1, keepdims=False)
            val = row_ext.max() if is_max else row_ext.min()
            return self._wrap_axis_result(self.dtype.type(val), None, (R, C), keepdims, out)

        ax = axis if axis >= 0 else axis + 2
        if ax not in (0, 1):
            raise ValueError(f"axis must be 0, 1, or None, got {axis}")
        base = self._base_matrix()
        base_ax = (1 - ax) if self._T else ax
        bR, bC = base._base_rows, base._base_cols
        nt = get_num_threads()

        if not base.has_offset:
            if base_ax == 1:
                res = np.empty(bR, dtype=np.float64)
                for sub, out_r in base._iter_partitions():
                    cv = sub._core_view(force_f64=True)
                    sub_ext = np.empty(len(out_r), dtype=np.float64)
                    if is_max:
                        M.reduce(cv, False, nt, None, None, None, None, sub_ext, None, None, None, None, None)
                    else:
                        M.reduce(cv, False, nt, None, None, None, sub_ext, None, None, None, None, None, None)
                    res[out_r] = sub_ext
                return self._wrap_axis_result(res.astype(self.dtype, copy=False), ax, (R, C), keepdims, out)

            res = np.full(bC, -np.inf if is_max else np.inf, dtype=np.float64)
            for sub, _ in base._iter_partitions():
                cv = sub._core_view(force_f64=True)
                sub_ext = np.empty(bC, dtype=np.float64)
                if is_max:
                    M.reduce(cv, False, nt, None, None, None, None, None, None, None, None, None, sub_ext)
                    np.maximum(res, sub_ext, out=res)
                else:
                    M.reduce(cv, False, nt, None, None, None, None, None, None, None, None, sub_ext, None)
                    np.minimum(res, sub_ext, out=res)
            return self._wrap_axis_result(res.astype(self.dtype, copy=False), ax, (R, C), keepdims, out)

        # Offset-bearing extrema via bounded row chunks
        if base_ax == 1:
            res = np.empty(bR, dtype=np.float64)
            for r0, r1 in base.chunk_ranges(axis=0):
                blk = base[r0:r1].toarray()
                res[r0:r1] = blk.max(axis=1) if is_max else blk.min(axis=1)
            return self._wrap_axis_result(res.astype(self.dtype, copy=False), ax, (R, C), keepdims, out)

        res = np.full(bC, -np.inf if is_max else np.inf, dtype=np.float64)
        for r0, r1 in base.chunk_ranges(axis=0):
            blk = base[r0:r1].toarray()
            if is_max:
                np.maximum(res, blk.max(axis=0), out=res)
            else:
                np.minimum(res, blk.min(axis=0), out=res)
        return self._wrap_axis_result(res.astype(self.dtype, copy=False), ax, (R, C), keepdims, out)

    def min(self, axis: int | None = None, out: np.ndarray | None = None, keepdims: bool = False):
        return self._extrema(False, axis=axis, keepdims=keepdims, out=out)

    def max(self, axis: int | None = None, out: np.ndarray | None = None, keepdims: bool = False):
        return self._extrema(True, axis=axis, keepdims=keepdims, out=out)

    def row_topn(self, ns: Sequence[int] | np.ndarray) -> np.ndarray:
        """Compute per-row cumulative sums of the top-`n` largest values for each `n` in `ns` (`float64[R, len(ns)]`)."""
        if self._T:
            raise ValueError("row_topn operates on rows of an un-transposed CSCMMatrix")
        ns_arr = np.ascontiguousarray(ns, dtype=np.int32)
        if ns_arr.ndim != 1 or len(ns_arr) == 0:
            raise ValueError("ns must be a non-empty 1D sequence of positive integers")
        R, C = self.shape
        out = np.zeros((R, len(ns_arr)), dtype=np.float64)
        if R == 0 or C == 0:
            return out

        if self.has_offset:
            ns_clamped = np.clip(ns_arr, 0, C)
            k_max = int(ns_clamped.max())
            if k_max == 0:
                return out
            for r0, r1 in self.chunk_ranges(axis=0):
                blk = self[r0:r1].toarray().astype(np.float64, copy=False)
                part = np.partition(blk, C - k_max, axis=1)[:, C - k_max :]
                part.sort(axis=1)
                part = part[:, ::-1]
                csum = np.cumsum(part, axis=1)
                for j, n_val in enumerate(ns_clamped):
                    if n_val > 0:
                        out[r0:r1, j] = csum[:, n_val - 1]
            return out

        nt = get_num_threads()
        for sub, out_r in self._iter_partitions():
            cv = sub._core_view(force_f64=True)
            sub_out = np.zeros((len(out_r), len(ns_arr)), dtype=np.float64)
            M.row_topn(cv, ns_arr, nt, sub_out)
            out[out_r] = sub_out
        return out

    row_topn_sums = row_topn

    def group_reduce(
        self,
        codes: np.ndarray | Sequence[int],
        n_groups: int,
        *,
        clip_hi: np.ndarray | None = None,
        clip: np.ndarray | None = None,
        clip_per_group: bool | None = None,
        want_nnz: bool = True,
        want_sum: bool = True,
        want_sumsq: bool = True,
        nnz: bool | None = None,
        sum: bool | None = None,  # noqa: A002
        sumsq: bool | None = None,
    ) -> dict[str, np.ndarray]:
        """Grouped per-column `nnz`, `sum`, and `sumsq` across row group `codes` (`-1` ignored)."""
        if self._T:
            return self.copy().group_reduce(
                codes,
                n_groups,
                clip_hi=clip_hi,
                clip=clip,
                clip_per_group=clip_per_group,
                want_nnz=want_nnz,
                want_sum=want_sum,
                want_sumsq=want_sumsq,
                nnz=nnz,
                sum=sum,
                sumsq=sumsq,
            )
        if nnz is not None or sum is not None or sumsq is not None:
            want_nnz = bool(nnz)
            want_sum = bool(sum)
            want_sumsq = bool(sumsq)
        if clip is not None and clip_hi is None:
            clip_hi = clip

        R, C = self.shape
        K = int(n_groups)
        if K < 0:
            raise ValueError(f"n_groups must be >= 0, got {K}")
        c_arr = np.ascontiguousarray(codes, dtype=np.int32)
        if c_arr.ndim != 1 or len(c_arr) != R:
            raise ValueError(f"codes must be 1D of length {R}, got {c_arr.shape}")

        out_nnz = np.zeros((K, C), dtype=np.int64) if want_nnz else None
        out_sum = np.zeros((K, C), dtype=np.float64) if want_sum else None
        out_sumsq = np.zeros((K, C), dtype=np.float64) if want_sumsq else None
        if R == 0 or C == 0 or K == 0:
            res: dict[str, np.ndarray] = {}
            if out_nnz is not None:
                res["nnz"] = out_nnz
            if out_sum is not None:
                res["sum"] = out_sum
            if out_sumsq is not None:
                res["sumsq"] = out_sumsq
            return res

        clip_arr = None
        if clip_hi is not None:
            clip_arr = np.ascontiguousarray(clip_hi, dtype=np.float64)
            if clip_per_group is None:
                if clip_arr.ndim == 2 and clip_arr.shape[0] == 1:
                    clip_arr = np.ascontiguousarray(clip_arr[0])
                    clip_per_group = False
                elif clip_arr.ndim == 2 and clip_arr.shape[0] == K:
                    clip_per_group = True
                else:
                    clip_per_group = False
            elif not clip_per_group and clip_arr.ndim == 2 and clip_arr.shape[0] == 1:
                clip_arr = np.ascontiguousarray(clip_arr[0])
        else:
            clip_per_group = bool(clip_per_group)

        if self.has_offset:
            # Exact grouped streaming when offset is present (bounded row chunks, zero full-matrix dense alloc)
            for r0, r1 in self.chunk_ranges(axis=0):
                sub_codes = c_arr[r0:r1]
                valid = (sub_codes >= 0) & (sub_codes < K)
                if not np.any(valid):
                    continue
                blk = self[r0:r1].toarray().astype(np.float64, copy=False)
                for g in range(K):
                    gm = sub_codes == g
                    if not np.any(gm):
                        continue
                    sub_b = blk[gm]
                    if clip_arr is not None:
                        hi = clip_arr[g] if clip_per_group else clip_arr
                        sub_b = np.minimum(sub_b, hi)
                    if out_nnz is not None:
                        out_nnz[g] += np.count_nonzero(sub_b, axis=0)
                    if out_sum is not None:
                        out_sum[g] += sub_b.sum(axis=0)
                    if out_sumsq is not None:
                        out_sumsq[g] += (sub_b * sub_b).sum(axis=0)
        else:
            nt = get_num_threads()
            for sub, out_r in self._iter_partitions():
                cv = sub._core_view(force_f64=True)
                nz_only = sub._pipe.eval_mode != M.EVAL_RAW
                p_nnz = np.zeros((K, C), dtype=np.int64) if want_nnz else None
                p_sum = np.zeros((K, C), dtype=np.float64) if want_sum else None
                p_sumsq = np.zeros((K, C), dtype=np.float64) if want_sumsq else None
                M.group_reduce(
                    cv,
                    np.ascontiguousarray(c_arr[out_r], dtype=np.int32),
                    K,
                    clip_arr,
                    bool(clip_per_group),
                    nz_only,
                    nt,
                    p_nnz,
                    p_sum,
                    p_sumsq,
                )
                if out_nnz is not None and p_nnz is not None:
                    out_nnz += p_nnz
                if out_sum is not None and p_sum is not None:
                    out_sum += p_sum
                if out_sumsq is not None and p_sumsq is not None:
                    out_sumsq += p_sumsq

        res = {}
        if out_nnz is not None:
            res["nnz"] = out_nnz
        if out_sum is not None:
            res["sum"] = out_sum
        if out_sumsq is not None:
            res["sumsq"] = out_sumsq
        return res

    def group_mean_var(
        self,
        codes: np.ndarray | Sequence[int],
        n_groups: int,
        *,
        correction: int | float = 0,
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        """Compute grouped per-column `(mean, var, counts)` in 1 pass (`float64[K, C], float64[K, C], int64[K]`)."""
        R, C = self.shape
        K = int(n_groups)
        c_arr = np.ascontiguousarray(codes, dtype=np.int32)
        if c_arr.ndim != 1 or len(c_arr) != R:
            raise ValueError(f"codes must be 1D of length {R}, got {c_arr.shape}")
        valid = (c_arr >= 0) & (c_arr < K)
        counts = np.bincount(c_arr[valid], minlength=K)[:K].astype(np.int64) if K > 0 and np.any(valid) else np.zeros(K, dtype=np.int64)
        if R == 0 or C == 0 or K == 0:
            nan_m = np.full((K, C), np.nan, dtype=np.float64)
            return nan_m, nan_m.copy(), counts

        red = self.group_reduce(c_arr, K, sum=True, sumsq=True)
        s1 = red["sum"]
        s2 = red["sumsq"]
        cnt_col = counts[:, None].astype(np.float64)
        with np.errstate(divide="ignore", invalid="ignore"):
            mean = np.where(cnt_col > 0.0, s1 / cnt_col, np.nan)
            dof = cnt_col - float(correction)
            ss = np.maximum(s2 - s1 * mean, 0.0)
            var = np.where(dof > 0.0, ss / dof, np.nan)
        return mean, var, counts

    def wilcoxon(
        self,
        group_id: np.ndarray | Sequence[int],
        n_groups: int,
        *,
        ref_group: int = -1,
        tie_correct: bool = True,
    ) -> np.ndarray:
        """Exact tie-corrected Mann-Whitney-Wilcoxon z-scores (`float64[K, C]`, `ref_group=-1` for vs-rest)."""
        if self._T:
            raise ValueError("wilcoxon requires an un-transposed CSCMMatrix (rows = observations)")
        R, C = self.shape
        K = int(n_groups)
        gid = np.ascontiguousarray(group_id, dtype=np.int32)
        if gid.ndim != 1 or len(gid) != R:
            raise ValueError(f"group_id must be 1D of length {R}, got {gid.shape}")
        out_z = np.zeros((K, C), dtype=np.float64)
        if R == 0 or C == 0 or K == 0:
            return out_z

        # Check if single-pipeline AND either no offset or a constant-across-rows column offset (rank-invariant!)
        can_direct_c = self._multi is None and (
            not self.has_offset
            or (isinstance(self._pipe.offset, LowRankOffset) and self._pipe.offset.is_constant_across_rows() is not None)
        )
        if can_direct_c:
            z_pipe = TransformPipeline(self._pipe.ops, self._pipe.r_post, self._pipe.c_post, None, np.dtype("float64"))
            cv = z_pipe.build_core_view(self._store.core, R, C, self._row_idx, self._col_idx, force_f64=True)
            M.wilcoxon(cv, gid, K, int(ref_group), bool(tie_correct), get_num_threads(), out_z)
            return out_z

        # Fallback when row-varying offsets (`GroupOffset`) or multi-formula pipelines alter cross-row ranks:
        # evaluate exact Mann-Whitney U z-scores in bounded column chunks without full dense allocation!
        # Note: matching `cscm_wilcoxon` (`ops_impl.h`) and Scanpy `rank_genes_groups(groups=subset, reference='rest')`,
        # `gid == -1` denotes unselected remainder observations that participate in `'rest'` when `ref_group < 0`.
        if int(gid.min(initial=0)) < -1 or int(gid.max(initial=0)) >= K:
            raise ValueError(f"group_id entries must be in [-1, {K}), got [{int(gid.min())}, {int(gid.max())}]")
        n_tot = R
        if n_tot < 2:
            return out_z

        col_step = max(1, min(256, _memory.chunk_bytes(64 << 20) // max(R * 8 * 2, 1)))
        from scipy.stats import rankdata

        pos_mask = gid >= 0
        grp_counts = np.bincount(gid[pos_mask], minlength=K)[:K].astype(np.float64)
        for c0 in range(0, C, col_step):
            c1 = min(c0 + col_step, C)
            blk = self[:, c0:c1].toarray().astype(np.float64, copy=False)
            if ref_group < 0:
                ranks = rankdata(blk, axis=0, method="average")
                tie_term = np.zeros(c1 - c0, dtype=np.float64)
                if tie_correct:
                    s_blk = np.sort(blk, axis=0)
                    for j in range(c1 - c0):
                        _, cnts = np.unique(s_blk[:, j], return_counts=True)
                        ties = cnts[cnts > 1].astype(np.float64)
                        if len(ties) > 0:
                            tie_term[j] = np.sum(ties**3 - ties)
                N_f = float(n_tot)
                denom_tie = N_f * (N_f - 1.0)
                for k in range(K):
                    n1 = grp_counts[k]
                    n2 = N_f - n1
                    if n1 == 0.0 or n2 == 0.0:
                        continue
                    r_sum = ranks[gid == k].sum(axis=0)
                    u1 = r_sum - n1 * (n1 + 1.0) * 0.5
                    mu = 0.5 * n1 * n2
                    var_u = (n1 * n2 / 12.0) * ((N_f + 1.0) - (tie_term / denom_tie if denom_tie > 0 else 0.0))
                    out_z[k, c0:c1] = np.where(var_u > 0.0, (u1 - mu) / np.sqrt(np.maximum(var_u, 1e-300)), 0.0)
            else:
                ref_mask = gid == ref_group
                n2 = float(np.count_nonzero(ref_mask))
                if n2 == 0.0:
                    continue
                for k in range(K):
                    if k == ref_group or grp_counts[k] == 0.0:
                        continue
                    pair_mask = (gid == k) | ref_mask
                    sub_b = blk[pair_mask]
                    sub_is_k = gid[pair_mask] == k
                    n1 = grp_counts[k]
                    N_p = n1 + n2
                    ranks = rankdata(sub_b, axis=0, method="average")
                    tie_term = np.zeros(c1 - c0, dtype=np.float64)
                    if tie_correct:
                        s_sub = np.sort(sub_b, axis=0)
                        for j in range(c1 - c0):
                            _, cnts = np.unique(s_sub[:, j], return_counts=True)
                            ties = cnts[cnts > 1].astype(np.float64)
                            if len(ties) > 0:
                                tie_term[j] = np.sum(ties**3 - ties)
                    r_sum = ranks[sub_is_k].sum(axis=0)
                    u1 = r_sum - n1 * (n1 + 1.0) * 0.5
                    mu = 0.5 * n1 * n2
                    var_u = (n1 * n2 / 12.0) * ((N_p + 1.0) - tie_term / (N_p * (N_p - 1.0)))
                    out_z[k, c0:c1] = np.where(var_u > 0.0, (u1 - mu) / np.sqrt(np.maximum(var_u, 1e-300)), 0.0)
        return out_z

    def scan_raw(self, col_mask: np.ndarray | None = None) -> dict[str, np.ndarray]:
        """Single-pass raw count QC scanner (requires an untransformed non-view `CSCMMatrix`)."""
        if not self.is_identity or self.is_view or self._T:
            raise ValueError("scan_raw requires an untransformed, un-sliced, un-transposed CSCMMatrix")
        return self._store.scan_raw(col_mask=col_mask)

    # ------------------------------------------------------------------
    # Three Introspection Surfaces (§3.3.3): `__repr__`, `check_performance`, `diagnostics`
    # ------------------------------------------------------------------

    def __repr__(self) -> str:
        R, C = self.shape
        comp_str = _fmt_bytes(self.nbytes)
        if not self.has_offset and self._multi is None and self._col_idx is None:
            nnz_val = self._store.nnz if self._row_idx is None else int(self._store.cell_nnz[self._row_idx].sum(dtype=np.uint64))
            nnz_part = f" nnz={nnz_val:,}"
        elif self._cached_nnz is not None:
            nnz_part = f" nnz={self._cached_nnz:,}"
        elif not self.has_offset and R <= 100_000:
            nnz_part = f" nnz={self.nnz:,}"
        else:
            nnz_part = ""

        view_tag = " view" if self.is_view else ""
        t_tag = " transposed" if self._T else ""
        line1 = f"<CSCMMatrix shape=({R}, {C}) dtype={self.dtype}{nnz_part} compressed={comp_str}{view_tag}{t_tag}>"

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
        """Inspect storage retention and lazy pipeline structure for actionable advisories.

        Strictly distinguishes:
        - `[SAME OUTPUT]` (`changes_values=False`): actions that produce identical numerical values.
        - `[INFO — ORDER MATTERS]` (`changes_values=True`): explanations of why an operation runs per-entry
          when mathematical order of operations (e.g. nonlinearity / Jensen's inequality) is not interchangeable.
        """
        items: list[PerformanceAdvisory] = []
        R, C = self.shape

        # 1. [SAME OUTPUT] Uncompacted slice view holding >2x parent Store bytes
        if self.is_view and self._store.nbytes > (256 << 10):
            r_frac = (self._base_rows / max(self._store.n_rows, 1)) if self._row_idx is not None else 1.0
            c_frac = (self._base_cols / max(self._store.n_cols, 1)) if self._col_idx is not None else 1.0
            kept_frac = max(r_frac * c_frac, 0.0)
            if kept_frac < 0.5:
                est_compact = int(self._store.nbytes * kept_frac)
                items.append(
                    PerformanceAdvisory(
                        category="SAME OUTPUT",
                        code="UNCOMPACTED_VIEW",
                        changes_values=False,
                        summary=(
                            f"Slice view references a {_fmt_bytes(self._store.nbytes)} parent Store while keeping "
                            f"~{kept_frac * 100:.1f}% of entries (~{_fmt_bytes(est_compact)} estimated)."
                        ),
                        detail=(
                            "Call `X = X.copy()` to transcode only the selected rows/columns into a compact Store "
                            "and allow the parent Store memory to be freed. Output values are identical."
                        ),
                    )
                )

        # 2. [SAME OUTPUT] High-rank LowRankOffset accumulation
        pipes = self._multi.pipes if self._multi is not None else (self._pipe,)
        max_lr_rank = 0
        for p in pipes:
            if isinstance(p.offset, LowRankOffset):
                max_lr_rank = max(max_lr_rank, p.offset.rank)
            elif isinstance(p.offset, CompositeOffset):
                for t in p.offset.terms:
                    if isinstance(t, LowRankOffset):
                        max_lr_rank = max(max_lr_rank, t.rank)
        if max_lr_rank > 32:
            items.append(
                PerformanceAdvisory(
                    category="SAME OUTPUT",
                    code="HIGH_RANK_OFFSET",
                    changes_values=False,
                    summary=f"Accumulated LowRankOffset has rank={max_lr_rank}.",
                    detail=(
                        "If offsets represent per-batch or per-group vectors, pass a single GroupOffset(group_id, table) "
                        "so SpMM and variance cross-terms scale by unique groups rather than accumulated rank."
                    ),
                )
            )

        # 3. [INFO — ORDER MATTERS] Column scaling inside `phi_core` before a nonlinear op (`TIER_INLINE`)
        for p in pipes:
            if p.effective_eval_mode(self._store.max_value) == M.EVAL_INLINE:
                # Find the nonlinear op after COLMUL
                seen_colmul = False
                after_ops: list[str] = []
                for op in p.ops:
                    if op.code == OP_COLMUL:
                        seen_colmul = True
                    elif seen_colmul:
                        after_ops.append(OP_NAMES.get(op.code, "op"))
                nl_desc = ", ".join(after_ops) if after_ops else "nonlinear transform"
                items.append(
                    PerformanceAdvisory(
                        category="INFO — ORDER MATTERS",
                        code="COLMUL_BEFORE_NONLINEAR",
                        changes_values=True,
                        summary=f"Column-wise scaling precedes `{nl_desc}`, requiring per-entry evaluation.",
                        detail=(
                            f"Because each column has its own multiplier inside `{nl_desc}`, values cannot share a "
                            f"16-entry per-row lookup table. Note: applying `{nl_desc}` before column scaling is NOT "
                            f"mathematically equivalent (by nonlinearity / Jensen's inequality) and would change "
                            f"computed values; keep the current order if `{nl_desc}(X * c)` is intended."
                        ),
                    )
                )
                break

        # 4. [INFO — ORDER MATTERS] Multi-formula `vstack` dispatch (`P > 1`)
        if self._multi is not None:
            P = self._multi.n_pipes
            items.append(
                PerformanceAdvisory(
                    category="INFO — ORDER MATTERS",
                    code="MULTI_FORMULA_PARTITIONS",
                    changes_values=True,
                    summary=f"Matrix combines {P} distinct row-wise nonlinear formulas across {R:,} rows.",
                    detail=(
                        "Row batches are bucket-grouped by formula before kernel execution. Applying a single shared "
                        "nonlinear formula across rows runs in a single kernel pass, though changing row formulas "
                        "alters values on those sections."
                    ),
                )
            )

        _ = C
        return PerformanceReport(tuple(items))

    def diagnostics(self) -> str:
        """Return a privacy-safe technical diagnostic summary suitable for pasting into bug reports.

        Guaranteed NEVER to include feature/gene names, row/cell IDs, group labels, file paths, or data values.
        """
        from . import __version__

        st = self._store
        nnz_s = st.nnz
        bpn = (st.data_bytes * 8.0 / nnz_s) if nnz_s > 0 else 0.0
        feats = cpu_features()
        p_workers, p_active, p_peak, p_calls = M.pool_stats()

        lines = [
            "CSCMDiagnostics (privacy-safe: contains zero dataset labels, paths, or values)",
            f"  versions     : cscm={__version__}, python={sys.version.split()[0]}, numpy={np.__version__}, scipy={scipy.__version__}",
            f"  platform     : os={platform.system()}-{platform.release()}, arch={feats['arch']}, active_isa={active_isa()}",
            f"  runtime      : threads={get_num_threads()} (pool_workers={p_workers}, peak_active={p_peak}, calls={p_calls}), decode_limit={_memory.get_decode_limit()!r}",
            f"  matrix       : shape={self.shape}, dtype={self.dtype}, transposed={self._T}, is_view={self.is_view}, nbytes={self.nbytes:,}",
            f"  store        : shape={st.shape}, nnz={nnz_s:,}, data_bytes={st.data_bytes:,}, aux_bytes={st.aux_bytes:,} ({bpn:.2f} bits/nnz)",
            f"  layout       : S={st.S}, ndense={st.ndense} (D={st.D}), RG={st.RG}, band={st.band}, max_value={st.max_value}, pos_mode={st.pos_mode}, gene_nnz_exact={st.gene_nnz_exact}, has_row_order={st.has_row_order}",
        ]
        _ = p_active

        if self._row_idx is not None or self._col_idx is not None:
            r_desc = "all" if self._row_idx is None else f"int64[{len(self._row_idx)}]"
            c_desc = "all" if self._col_idx is None else f"int64[{len(self._col_idx)}]"
            lines.append(f"  slice_index  : rows={r_desc}, cols={c_desc}")

        def _describe_pipe(p: TransformPipeline, prefix: str) -> None:
            mode = EVAL_MODE_NAMES[p.effective_eval_mode(st.max_value)]
            op_tokens = []
            for op in p.ops:
                nm = OP_NAMES.get(op.code, f"op{op.code}")
                if op.vec is not None:
                    op_tokens.append(f"{nm}(vec[{len(op.vec)}])")
                else:
                    op_tokens.append(nm)
            ops_str = " -> ".join(op_tokens) if op_tokens else "identity"
            rp_str = "None" if p.r_post is None else f"float64[{len(p.r_post)}]"
            cp_str = "None" if p.c_post is None else f"float64[{len(p.c_post)}]"
            if p.offset is None:
                off_str = "None"
            elif isinstance(p.offset, LowRankOffset):
                off_str = f"LowRankOffset(shape={p.offset.shape}, rank={p.offset.rank})"
            elif isinstance(p.offset, GroupOffset):
                off_str = f"GroupOffset(shape={p.offset.shape}, n_groups={p.offset.n_groups}, row_scale={p.offset.row_scale is not None})"
            else:
                off_str = f"CompositeOffset(terms={len(p.offset.terms)})"
            lines.append(f"  {prefix:<12} : eval_tier={mode}, phi_core=[{ops_str}], r_post={rp_str}, c_post={cp_str}, offset={off_str}")

        if self._multi is None:
            _describe_pipe(self._pipe, "pipeline")
        else:
            lines.append(f"  partitions   : n_pipes={self._multi.n_pipes}")
            for pid, p in enumerate(self._multi.pipes):
                nr_p = len(self._multi.formula_out_rows[pid])
                _describe_pipe(p, f"pipe[{pid}] ({nr_p}r)")

        return "\n".join(lines)


# Alias matching concise `cscm.Matrix` ergonomics alongside `cscm.CSCMMatrix`
Matrix = CSCMMatrix


# ---------------------------------------------------------------------------
# Multi-Matrix Stacking (`vstack` & `hstack`)
# ---------------------------------------------------------------------------


def vstack(
    blocks: Sequence[CSCMMatrix | sp.spmatrix | sp.sparray | np.ndarray],
    *,
    shard_cols: Sequence[np.ndarray] | None = None,
    n_cols: int | None = None,
    dtype: Any = None,
) -> CSCMMatrix:
    """Stack matrices vertically along axis 0 (`rows`), coalescing lazy pipelines and offsets cleanly.

    - Compacts any uncompacted slice views first (`compact_store_subset`) and concatenates stores via
      CSR-free `concat_stores` (`W4`).
    - When all sections share the same nonlinear `phi_core` and `c_post` (even with different `r_post` or
      per-section control-mean offsets!), coalesces them into a **single** `TransformPipeline` with 1
      deduplicated `GroupOffset`.
    - When sections have genuinely distinct `phi_core` formulas, groups even non-contiguous sections by
      unique formula (`P` pipelines) and dispatches arbitrary row batches via C `bucket_rows_by_pipe`.
    """
    seq = list(blocks)
    if not seq:
        raise ValueError("vstack requires a non-empty sequence of matrices")

    mats: list[CSCMMatrix] = []
    for b in seq:
        if isinstance(b, CSCMMatrix):
            mats.append(b)
        else:
            mats.append(CSCMMatrix(b))

    if any(m._T for m in mats):
        raise ValueError("vstack does not directly stack transposed CSCMMatrix views; materialize or transpose first")

    # Flatten any already-partitioned `_MultiPipelineState` inputs into contiguous/ordered sub-blocks or compact!
    flat_stores: list[Store] = []
    flat_pipes: list[TransformPipeline] = []
    flat_counts: list[int] = []
    flat_scols: list[np.ndarray] | None = [] if shard_cols is not None else None

    if shard_cols is not None and len(shard_cols) != len(mats):
        raise ValueError(f"shard_cols length {len(shard_cols)} != len(blocks)={len(mats)}")

    # Check if any input already has `_multi is not None`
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
        # Handle nested multi-pipeline blocks cleanly by reindexing/slicing if shard_cols is used
        if shard_cols is not None:
            aligned_mats: list[CSCMMatrix] = []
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

        # All `mats` have identical column count `G_u`; concatenate stores in row order, then build row-level coalesce!
        G_u = mats[0].shape[1]
        for m in mats[1:]:
            if m.shape[1] != G_u:
                raise ValueError(f"Column count mismatch in vstack: {G_u} vs {m.shape[1]}")
        compacted_mats = [m.copy() if (m.is_view or m._store.has_row_order) else m for m in mats]
        cat_store = concat_stores([mc._store for mc in compacted_mats])
        out_dt = np.dtype(dtype) if dtype is not None else np.result_type(*(mc.dtype for mc in compacted_mats))
        if out_dt == np.dtype("float16"):
            out_dt = np.dtype("float32")
        # Decompose each `mc` into `(pipe, store_rows_in_cat)`!
        part_pipes: list[TransformPipeline] = []
        part_rows: list[np.ndarray] = []
        r_off = 0
        for mc in compacted_mats:
            nr = mc.shape[0]
            if mc._multi is None:
                part_pipes.append(mc._pipe)
                part_rows.append(np.arange(r_off, r_off + nr, dtype=np.int64))
            else:
                for pid in range(mc._multi.n_pipes):
                    part_pipes.append(mc._multi.pipes[pid])
                    part_rows.append(mc._multi.formula_out_rows[pid] + r_off)
            r_off += nr
        # Coalesce `part_pipes` using virtual contiguous counts, then map back to actual `part_rows`!
        p_counts = [len(r) for r in part_rows]
        u_pipes_v, por_v, f_rows_v = coalesce_stacked_pipelines(part_pipes, p_counts, G_u, out_dt)
        virt_to_real = np.concatenate(part_rows) if part_rows else np.zeros(0, dtype=np.int64)
        real_to_virt = np.empty_like(virt_to_real)
        if len(virt_to_real) > 0:
            real_to_virt[virt_to_real] = np.arange(len(virt_to_real), dtype=np.int64)
        if por_v is None:
            # All partitions coalesced to 1 pipeline -> reorder its row vectors from virtual order to real row order!
            single_v = CSCMMatrix._from_parts(cat_store, u_pipes_v[0], row_idx=virt_to_real)
            res_real = single_v[real_to_virt]
            return CSCMMatrix._from_parts(cat_store, res_real._pipe)
        assert f_rows_v is not None
        P = len(u_pipes_v)
        if P > 8:
            warnings.warn(
                f"cscm.vstack produced {P} distinct nonlinear row formulas; batch operations will split rows across "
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
        multi_st = _MultiPipelineState(tuple(final_pipes), real_por, real_loc, tuple(final_f_rows), tuple(final_f_rows))
        return CSCMMatrix._from_parts(cat_store, final_pipes[0], multi=multi_st)

    # Standard path (inputs are single-pipeline `CSCMMatrix` sections)
    if shard_cols is not None:
        # Align each section's columns to `G_u` first if any section has column-dependent pipeline terms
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

    out_dt = np.dtype(dtype) if dtype is not None else np.result_type(*(m.dtype for m in mats))
    if out_dt == np.dtype("float16"):
        out_dt = np.dtype("float32")

    u_pipes, por, f_rows = coalesce_stacked_pipelines(flat_pipes, flat_counts, G_u, out_dt)
    if por is None:
        return CSCMMatrix._from_parts(cat_store, u_pipes[0])

    assert f_rows is not None
    P = len(u_pipes)
    if P > 8:
        warnings.warn(
            f"cscm.vstack produced {P} distinct nonlinear row formulas; batch operations will split rows across "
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
    return CSCMMatrix._from_parts(cat_store, u_pipes[0], multi=multi)


def hstack(
    blocks: Sequence[CSCMMatrix | sp.spmatrix | sp.sparray | np.ndarray],
    *,
    dtype: Any = None,
) -> CSCMMatrix:
    """Stack raw count `CSCMMatrix` blocks horizontally along axis 1 (`columns`) in bounded row chunks."""
    seq = list(blocks)
    if not seq:
        raise ValueError("hstack requires a non-empty sequence of matrices")
    mats = [b if isinstance(b, CSCMMatrix) else CSCMMatrix(b) for b in seq]
    R = mats[0].shape[0]
    for m in mats[1:]:
        if m.shape[0] != R:
            raise ValueError(f"Row count mismatch in hstack: {R} vs {m.shape[0]}")

    if len(mats) == 1:
        return mats[0] if dtype is None else mats[0].astype(dtype)

    if any(not m.is_raw for m in mats):
        # Check if all blocks share identical row-only transforms or no transforms -> if only `c_post` / `LowRankOffset`
        # or raw counts! Wait: if blocks have distinct column-wise nonlinear transforms, raise a clear error;
        # if blocks have raw counts + `c_post` + `LowRankOffset`, merge cleanly!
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
                "cscm.hstack requires raw count matrices (or matrices with only column scales / LowRankOffsets); "
                "apply shared row/nonlinear transforms after hstack."
            )

    out_dt = np.dtype(dtype) if dtype is not None else np.result_type(*(m.dtype for m in mats))
    if out_dt == np.dtype("float16"):
        out_dt = np.dtype("float32")

    # Build combined raw count `Store` in bounded row chunks so full CSR is never materialized at once!
    raw_mats = [
        CSCMMatrix._from_parts(m._store, TransformPipeline(dtype=np.dtype("uint32")), row_idx=m._row_idx, col_idx=m._col_idx, transposed=m._T)
        for m in mats
    ]
    step = max(1, min(8192, _memory.chunk_bytes(64 << 20) // max(sum(m.shape[1] for m in mats) * 4, 1)))
    from ._writer import encode_csr_chunks

    if R == 0:
        csr_chunks = [sp.csr_matrix((0, sum(m.shape[1] for m in mats)), dtype=np.uint32)]
    else:
        csr_chunks = [sp.hstack([rm[r0 : min(r0 + step, R)].tocsr() for rm in raw_mats], format="csr") for r0 in range(0, R, step)]
    new_store = encode_csr_chunks(csr_chunks)

    # Reattach any `c_post` or `LowRankOffset` across the stacked columns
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
    G_tot = sum(m.shape[1] for m in mats)
    for m in mats:
        gm = m.shape[1]
        if isinstance(m._pipe.offset, LowRankOffset) and m._pipe.offset.rank > 0:
            v_pad = np.zeros((G_tot, m._pipe.offset.rank), dtype=np.float64)
            v_pad[col_cur : col_cur + gm] = m._pipe.offset.v
            term = LowRankOffset(m._pipe.offset.u, v_pad)
            off_merged = term if off_merged is None else off_merged.merge_low_rank(term)  # type: ignore[union-attr]
        col_cur += gm

    return CSCMMatrix._from_parts(new_store, TransformPipeline((), None, cp_merged, off_merged, out_dt))


def from_csr_chunks(
    chunks: Any,
    n_cols: int | None = None,
    *,
    shape: tuple[int, int] | None = None,
    dtype: Any = None,
    RG: int = 2048,
    band: int = 256,
    dense_p: float = 0.28,
    S: int | None = None,
    pos_mode: int = 0,
    validate: bool = False,
) -> CSCMMatrix:
    """Stream an iterable of CSR row blocks directly into a compressed `CSCMMatrix`."""
    from ._writer import encode_csr_chunks

    if n_cols is None and shape is not None:
        n_cols = int(shape[1])

    it = iter(chunks)
    first = next(it, None)
    if first is None:
        if n_cols is None:
            raise ValueError("n_cols is required when chunks is empty")
        out_dt = np.dtype("float32") if dtype is None else np.dtype(dtype)
        st = encode_csr_chunks((), n_cols=n_cols, RG=RG, band=band, dense_p=dense_p, S=S, pos_mode=pos_mode, validate=validate)
        return CSCMMatrix(st, dtype=out_dt)

    out_dt = np.dtype(first.dtype) if dtype is None else np.dtype(dtype)

    def _chain():
        yield first
        yield from it

    st = encode_csr_chunks(_chain(), n_cols=n_cols, RG=RG, band=band, dense_p=dense_p, S=S, pos_mode=pos_mode, validate=validate)
    return CSCMMatrix(st, dtype=out_dt)
