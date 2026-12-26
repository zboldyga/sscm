"""Lazy elementwise arithmetic, scaling, comparison, and NumPy ufunc mixin (`SSCMUfuncMixin`)."""

from __future__ import annotations

import math
from collections.abc import Sequence
from dataclasses import dataclass
from typing import Any

import numpy as np
import scipy.sparse as sp

from ._transforms import (
    OP_ABS,
    OP_ASINH,
    OP_CEIL,
    OP_CLIP,
    OP_EXPM1,
    OP_FLOOR,
    OP_GT,
    OP_LOG1P,
    OP_POW,
    OP_RINT,
    OP_SIGN,
    OP_SQRT,
    OP_TRUNC,
    CompositeOffset,
    DictVec,
    GroupOffset,
    LowRankOffset,
    NonzeroOp,
    OffsetTerm,
    TransformPipeline,
    validate_view_dtype,
)


def _vals_equal(a: np.ndarray, b: np.ndarray) -> bool:
    if a.dtype.kind == "f" or b.dtype.kind == "f":
        return bool(np.array_equal(a, b, equal_nan=True))
    return bool(np.array_equal(a, b))


def _float_out_dtype(dt: np.dtype) -> np.dtype:
    dt = np.dtype(dt)
    if dt == np.dtype("float32"):
        return np.dtype("float32")
    return np.dtype("float64")


def _promote_arith_dtype(mat_dt: np.dtype, other_dt: np.dtype, *, truediv: bool = False) -> np.dtype:
    mat_dt = np.dtype(mat_dt)
    other_dt = np.dtype(other_dt)
    if mat_dt == np.dtype("float32") and (
        other_dt == np.dtype("float32") or other_dt.kind in ("b", "i", "u")
    ):
        return np.dtype("float32")
    if truediv:
        if mat_dt.kind in ("b", "i", "u") and other_dt == np.dtype("float32"):
            return np.dtype("float32")
        return np.dtype("float64")
    res = np.result_type(mat_dt, other_dt)
    if res == np.dtype("float16"):
        return np.dtype("float32")
    if res.kind == "f":
        return np.dtype("float32") if res == np.dtype("float32") else np.dtype("float64")
    return np.dtype("float64")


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

    def with_dtype(self, dt: np.dtype, *, max_value: int | None = None) -> _MultiPipelineState:
        return _MultiPipelineState(
            tuple(p.with_dtype(dt, max_value=max_value) for p in self.pipes),
            self.pipe_of_row,
            self.local_row,
            self.formula_store_rows,
            self.formula_out_rows,
        )


class SSCMUfuncMixin:
    """Mixin providing lazy 2-layer scaling, zero-preserving nonlinear ops, offsets, and `__array_ufunc__`."""

    # ------------------------------------------------------------------
    # Pipeline Transform & Scaling Helpers
    # ------------------------------------------------------------------

    def _map_pipes(self: Any, fn_single, *, row_vec: np.ndarray | None = None) -> Any:
        """Apply `fn_single(pipe, sub_row_vec)` across un-transposed `self` (single or multi-pipeline)."""
        assert not self._T
        if self._multi is None:
            new_p = fn_single(self._pipe, row_vec)
            return self._from_parts(self._store, new_p, row_idx=self._row_idx, col_idx=self._col_idx)

        m = self._multi
        new_pipes = tuple(
            fn_single(m.pipes[pid], None if row_vec is None else row_vec[m.formula_out_rows[pid]])
            for pid in range(m.n_pipes)
        )
        new_multi = _MultiPipelineState(
            new_pipes, m.pipe_of_row, m.local_row, m.formula_store_rows, m.formula_out_rows
        )
        return self._from_parts(self._store, new_pipes[0], col_idx=self._col_idx, multi=new_multi)

    def _apply_nonzero_op(
        self: Any, code: int, arg: float = 0.0, arg2: float = 0.0, *, out_dtype: np.dtype | None = None
    ) -> Any:
        dt = _float_out_dtype(self.dtype) if out_dtype is None else np.dtype(out_dtype)
        base = self._base_matrix()
        mv = int(base._store.max_value)
        op = NonzeroOp(code, float(arg), float(arg2), None)
        res = base._map_pipes(lambda p, _: p.append_nonzero_op(op, dt, max_value=mv))
        return res.T if self._T else res

    def _scale_scalar(self: Any, alpha: float, out_dtype: np.dtype) -> Any:
        base = self._base_matrix()
        mv = int(base._store.max_value)
        res = base._map_pipes(lambda p, _: p.scale_scalar(float(alpha), out_dtype, max_value=mv))
        return res.T if self._T else res

    def _scale_axis_vec(self: Any, vec: Any, axis_of_vec: int, out_dtype: np.dtype) -> Any:
        """Multiply along `axis_of_vec` (`0` = per-row `[R]`, `1` = per-col `[C]` in `self.shape`)."""
        base_ax = (1 - axis_of_vec) if self._T else axis_of_vec
        base = self._base_matrix()
        mv = int(base._store.max_value)
        if isinstance(vec, DictVec):
            if base_ax == 0:
                if len(vec) != base._base_rows:
                    raise ValueError(f"Row scale vector length {len(vec)} != {base._base_rows}")
                res = base._map_pipes(lambda p, sub_v: p.scale_rows(sub_v, out_dtype, max_value=mv), row_vec=vec)
                return res.T if self._T else res
            v = vec.to_numpy()
        else:
            v = np.asarray(vec, dtype=np.float64).reshape(-1)
        if base_ax == 0:
            if len(v) != base._base_rows:
                raise ValueError(f"Row scale vector length {len(v)} != {base._base_rows}")
            res = base._map_pipes(lambda p, sub_v: p.scale_rows(sub_v, out_dtype, max_value=mv), row_vec=v)
        else:
            if len(v) != base._base_cols:
                raise ValueError(f"Column scale vector length {len(v)} != {base._base_cols}")
            res = base._map_pipes(lambda p, _: p.scale_cols(v, out_dtype, max_value=mv))
        return res.T if self._T else res

    def add_offset(self: Any, term: OffsetTerm, *, dtype: Any = None) -> Any:
        """Lazily add a structured `LowRankOffset` or `GroupOffset` without densifying `N x G`."""
        dt = np.dtype("float64") if dtype is None else validate_view_dtype(dtype)
        if dt != np.dtype("float64"):
            raise ValueError(
                f"Cannot construct an offset-bearing SSCMMatrix view with dtype={dt}; "
                "offset-bearing views require float64 (cast Layer 1 before adding an offset, or materialize a slice)."
            )
        if self._T:
            if isinstance(term, LowRankOffset):
                base_term: OffsetTerm = LowRankOffset(term.v, term.u)
            else:
                raise ValueError("GroupOffset must be added to an un-transposed SSCMMatrix (rows = cells)")
            return self.T.add_offset(base_term, dtype=dt).T

        if term.shape != self.shape:
            raise ValueError(f"Offset shape {term.shape} does not match matrix shape {self.shape}")
        base = self._base_matrix()
        mv = int(base._store.max_value)
        if base._multi is None:
            new_p = base._pipe.add_offset_term(term, dt, max_value=mv)
            return self._from_parts(base._store, new_p, row_idx=base._row_idx, col_idx=base._col_idx)
        m = base._multi
        new_pipes = tuple(
            m.pipes[pid].add_offset_term(term.slice(m.formula_out_rows[pid], None), dt, max_value=mv)
            for pid in range(m.n_pipes)
        )
        new_multi = _MultiPipelineState(
            new_pipes, m.pipe_of_row, m.local_row, m.formula_store_rows, m.formula_out_rows
        )
        return self._from_parts(base._store, new_pipes[0], col_idx=base._col_idx, multi=new_multi)

    def add_group_offset(
        self: Any,
        group_id: np.ndarray | Sequence[int],
        table: np.ndarray,
        row_scale: np.ndarray | None = None,
        *,
        subtract: bool = False,
        dtype: Any = None,
    ) -> Any:
        """Lazily add (or `subtract=True`) a per-group lookup vector `row_scale[i] * table[group_id[i]]`."""
        tab = np.asarray(table, dtype=np.float64)
        if subtract:
            tab = -tab
        term = GroupOffset(np.asarray(group_id, dtype=np.int32), tab, row_scale)
        return self.add_offset(term, dtype=dtype)

    # ------------------------------------------------------------------
    # Lazy Arithmetic, Elementwise Functions, Comparisons, & `__array_ufunc__`
    # ------------------------------------------------------------------

    def __pos__(self: Any) -> Any:
        return self

    def __neg__(self: Any) -> Any:
        dt = np.dtype("float32") if self.dtype == np.dtype("float32") else np.dtype("float64")
        return self._scale_scalar(-1.0, dt)

    def abs(self: Any) -> Any:
        """Element-wise absolute value `|X|`."""
        if self.is_identity:
            return self
        return self._apply_nonzero_op(OP_ABS, out_dtype=self.dtype if self.dtype.kind == "f" else np.dtype("float64"))

    def __abs__(self: Any) -> Any:
        return self.abs()

    def sign(self: Any) -> Any:
        """Element-wise sign `sign(X)` (`0` stays `0`)."""
        return self._apply_nonzero_op(OP_SIGN)

    def floor(self: Any) -> Any:
        """Element-wise floor `floor(X)`."""
        return self._apply_nonzero_op(OP_FLOOR, out_dtype=_float_out_dtype(self.dtype))

    def ceil(self: Any) -> Any:
        """Element-wise ceiling `ceil(X)`."""
        return self._apply_nonzero_op(OP_CEIL, out_dtype=_float_out_dtype(self.dtype))

    def rint(self: Any) -> Any:
        """Element-wise round-to-nearest-even `rint(X)`."""
        return self._apply_nonzero_op(OP_RINT, out_dtype=_float_out_dtype(self.dtype))

    def trunc(self: Any) -> Any:
        """Element-wise truncation toward zero `trunc(X)`."""
        return self._apply_nonzero_op(OP_TRUNC, out_dtype=_float_out_dtype(self.dtype))

    def _mul_other(self: Any, other) -> Any:
        if sp.issparse(other):
            return NotImplemented
        arr = np.asarray(other)
        if arr.dtype.kind not in ("b", "i", "u", "f"):
            return NotImplemented
        out_dt = _promote_arith_dtype(self.dtype, arr.dtype, truediv=False)
        return self._broadcast_scale(arr, out_dt)

    def _broadcast_scale(self: Any, arr: np.ndarray, out_dt: np.dtype) -> Any:
        R, C = self.shape
        if arr.ndim == 0 or (arr.size == 1 and arr.shape in ((1,), (1, 1))):
            return self._scale_scalar(float(arr.reshape(-1)[0]), out_dt)
        if arr.ndim == 1 and len(arr) == C:
            return self._scale_axis_vec(arr, 1, out_dt)
        if arr.ndim == 2:
            if arr.shape == (1, C):
                return self._scale_axis_vec(arr[0], 1, out_dt)
            if arr.shape == (R, 1):
                return self._scale_axis_vec(arr[:, 0], 0, out_dt)
        raise ValueError(
            f"SSCMMatrix lazy scaling supports scalars, row vectors ({R}, 1), or column vectors "
            f"(1, {C}) / ({C},); got shape {arr.shape}."
        )

    def __mul__(self: Any, other):
        return self._mul_other(other)

    def __rmul__(self: Any, other):
        return self._mul_other(other)

    def __imul__(self: Any, other) -> Any:
        res = self._mul_other(other)
        if res is NotImplemented:
            return NotImplemented
        return self._assign_from(res)

    def multiply(self: Any, other) -> Any:
        res = self._mul_other(other)
        if res is NotImplemented:
            raise TypeError(f"Unsupported operand type {type(other)!r} for SSCMMatrix.multiply")
        return res

    def __truediv__(self: Any, other):
        if sp.issparse(other):
            return NotImplemented
        arr = np.asarray(other)
        if arr.dtype.kind not in ("b", "i", "u", "f"):
            return NotImplemented
        out_dt = _promote_arith_dtype(self.dtype, arr.dtype, truediv=True)
        divisor = arr.astype(np.float64, copy=False)
        # Split only reciprocals that can exceed DBL_MAX. Even for the
        # smallest binary64 divisor (2**-1074), both factors stay finite.
        tiny = (divisor != 0.0) & (np.abs(divisor) <= 2.0**-1024)
        base = self
        numerator = 1.0
        if np.any(tiny):
            base = self._broadcast_scale(np.where(tiny, 2.0**54, 1.0), out_dt)
            numerator = np.where(tiny, 2.0**-54, 1.0)
        with np.errstate(divide="ignore", invalid="ignore"):
            inv = np.asarray(numerator / divisor)
        return base._broadcast_scale(inv, out_dt)

    def __itruediv__(self: Any, other) -> Any:
        res = self.__truediv__(other)
        if res is NotImplemented:
            return NotImplemented
        return self._assign_from(res)

    def _add_other(self: Any, other, *, sign: float = 1.0):
        if isinstance(other, (LowRankOffset, GroupOffset, CompositeOffset)):
            term = other if sign == 1.0 else other.scale_scalar(sign)
            return self.add_offset(term)
        if sp.issparse(other) or isinstance(other, SSCMUfuncMixin):
            return NotImplemented
        arr = np.asarray(other)
        if arr.dtype.kind not in ("b", "i", "u", "f"):
            return NotImplemented
        out_dt = np.dtype("float64")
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
            f"Adding a full {arr.shape} dense array to SSCMMatrix {self.shape} would materialize O(N*G) RAM. "
            f"Use broadcast row/column vectors, LowRankOffset(u, v), or GroupOffset(group_id, table)."
        )

    def __add__(self: Any, other):
        return self._add_other(other, sign=1.0)

    def __radd__(self: Any, other):
        return self._add_other(other, sign=1.0)

    def __sub__(self: Any, other):
        return self._add_other(other, sign=-1.0)

    def __rsub__(self: Any, other):
        return (-self)._add_other(other, sign=1.0)

    def __iadd__(self: Any, other) -> Any:
        res = self._add_other(other, sign=1.0)
        if res is NotImplemented:
            return NotImplemented
        return self._assign_from(res)

    def __isub__(self: Any, other) -> Any:
        res = self._add_other(other, sign=-1.0)
        if res is NotImplemented:
            return NotImplemented
        return self._assign_from(res)

    def __pow__(self: Any, power) -> Any:
        p = float(power)
        if p <= 0.0 or not math.isfinite(p):
            raise ValueError(f"Lazy power requires a finite positive exponent (so 0**p == 0), got {power!r}")
        out_dt = _float_out_dtype(self.dtype)
        if p == 1.0:
            return self.astype(out_dt)
        if p == 0.5:
            return self._apply_nonzero_op(OP_SQRT, out_dtype=out_dt)
        return self._apply_nonzero_op(OP_POW, arg=p, out_dtype=out_dt)

    def power(self: Any, n: float | int, dtype=None) -> Any:
        """Element-wise power `self ** n` with optional output `dtype`."""
        res = self.__pow__(n)
        return res if dtype is None else res.astype(dtype)

    def sqrt(self: Any) -> Any:
        return self._apply_nonzero_op(OP_SQRT)

    def log1p(self: Any, *, base: float | None = None) -> Any:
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

    def expm1(self: Any, *, base: float | None = None) -> Any:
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

    def arcsinh(self: Any) -> Any:
        return self._apply_nonzero_op(OP_ASINH)

    def clip(self: Any, a_min=None, a_max=None) -> Any:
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
    def __gt__(self: Any, other) -> Any:
        arr = np.asarray(other)
        if arr.ndim == 0 or (arr.size == 1 and arr.shape in ((1,), (1, 1))):
            thr = float(arr.reshape(-1)[0])
            if thr >= 0.0 and not self.has_offset:
                return self._apply_nonzero_op(OP_GT, arg=thr, out_dtype=np.dtype("bool"))
        if arr.ndim == 2 and arr.shape == (self.shape[0], 1) and not self._T and not self.has_offset:
            vec = np.asarray(arr[:, 0], dtype=np.float64)
            if np.all(vec >= 0.0):
                base = self._base_matrix()
                mv = int(base._store.max_value)
                return base._map_pipes(
                    lambda p, sub_v: p.append_nonzero_op(NonzeroOp(OP_GT, vec=sub_v), np.dtype("bool"), max_value=mv),
                    row_vec=vec,
                )
        raise ValueError(
            "Lazy '>' on SSCMMatrix requires threshold >= 0 (scalar or (N, 1) row vector) without additive offset "
            "so structural zeros evaluate to False."
        )

    def __lt__(self: Any, other) -> Any:
        return (-self) > (-np.asarray(other))

    def __ge__(self: Any, other) -> Any:
        arr = np.asarray(other)
        if arr.ndim == 0:
            thr = float(arr)
            if thr > 0.0 and not self.has_offset:
                return self._apply_nonzero_op(OP_GT, arg=math.nextafter(thr, -math.inf), out_dtype=np.dtype("bool"))
        raise ValueError("Lazy '>=' on SSCMMatrix requires scalar threshold > 0 without additive offset.")

    def __le__(self: Any, other) -> Any:
        return (-self) >= (-np.asarray(other))

    def __ne__(self: Any, other):  # type: ignore[override]
        if isinstance(other, SSCMUfuncMixin):
            return not self.__eq__(other)
        if isinstance(other, (int, float, bool, np.number, np.bool_, np.ndarray)) or sp.issparse(other):
            if not sp.issparse(other):
                arr = np.asarray(other)
                if arr.ndim == 0 or arr.size == 1:
                    val = float(arr.reshape(-1)[0])
                    if val == 0.0 and not self.has_offset:
                        return self.astype(bool)
                    raise ValueError(
                        "Lazy '!=' on SSCMMatrix requires scalar 0 without additive offset so structural zeros evaluate to False."
                    )
            raise ValueError("Lazy '!=' on SSCMMatrix only supports scalar 0 without additive offset, or another SSCMMatrix.")
        return NotImplemented

    def __eq__(self: Any, other):  # type: ignore[override]
        if isinstance(other, SSCMUfuncMixin):
            if self is other:
                return True
            if self.shape != other.shape:
                return False
            if (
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
            ):
                return True
            if self.shape[0] == 0 or self.shape[1] == 0:
                return True
            if not self.has_offset and not other.has_offset:
                for r0, r1 in self.chunk_ranges(axis=0):
                    ca = self[r0:r1].tocsr()
                    cb = other[r0:r1].tocsr()
                    ca.eliminate_zeros()
                    cb.eliminate_zeros()
                    if ca.nnz != cb.nnz:
                        return False
                    if not np.array_equal(ca.indptr, cb.indptr):
                        return False
                    if not np.array_equal(ca.indices, cb.indices):
                        return False
                    if not _vals_equal(ca.data, cb.data):
                        return False
                return True
            for r0, r1 in self.chunk_ranges(axis=0):
                if not _vals_equal(self[r0:r1].toarray(), other[r0:r1].toarray()):
                    return False
            return True
        if isinstance(other, (int, float, bool, np.number, np.bool_, np.ndarray)) or sp.issparse(other):
            raise ValueError(
                "Elementwise '==' against scalars or arrays is not supported on SSCMMatrix "
                "(true-for-zero comparisons cannot be represented sparsely); compare against another SSCMMatrix, "
                "use 'X != 0' for nonzero masks, or call '.toarray() == ...' explicitly."
            )
        return NotImplemented

    def __array_ufunc__(self: Any, ufunc, method, *inputs, **kwargs):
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
                res = self.abs()
            elif name == "negative":
                res = -self
            elif name == "positive":
                res = self
            elif name == "sign":
                res = self.sign()
            elif name == "floor":
                res = self.floor()
            elif name == "ceil":
                res = self.ceil()
            elif name == "rint":
                res = self.rint()
            elif name == "trunc":
                res = self.trunc()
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
            elif name == "equal":
                res = self.__eq__(b) if a is self else self.__eq__(a)
            elif name == "not_equal":
                res = self.__ne__(b) if a is self else self.__ne__(a)
        elif len(inputs) == 3 and name == "clip" and inputs[0] is self:
            res = self.clip(inputs[1], inputs[2])

        if res is NotImplemented:
            return NotImplemented
        if inplace_self and isinstance(res, SSCMUfuncMixin):
            return self._assign_from(res)
        return res
