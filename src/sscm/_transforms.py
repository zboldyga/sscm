"""Canonicalizing two-layer count transformation pipeline (`_transforms.py`).

Every lazy transformation on a `SSCMMatrix` is maintained in canonical normal form:

    Y = Diag(r_post) * phi_core(X) * Diag(c_post) + Offset

- **Layer 1 (`phi_core` + `r_post` / `c_post`):** Zero-preserving per-entry pipeline evaluated inside C11/SIMD
  and CUDA kernels (`TIER_RAW`, `TIER_FAST_LUT`, or `TIER_INLINE`). Trailing row/column scales are hoisted out
  into `r_post` / `c_post` so `log1p(X * r[:, None]) * c[None, :]` stays on the fast per-row 64-entry LUT path.
  Keep scale factors in execution order. Moving them across a power or multiplying them together
  can change overflow, underflow and rounding even if every coefficient is finite.
- **Layer 2 (`Offset`):** Structured additive offset (`LowRankOffset` `U @ V.T` or `GroupOffset`
  `row_scale[:, None] * table[group_id]`) evaluated algebraically via BLAS and exact moment identities without
  densifying `N x G`.
"""

from __future__ import annotations

import math
from collections.abc import Sequence
from dataclasses import dataclass
from typing import Any, TypeAlias

import numpy as np

from ._lib import M
from ._threads import get_num_threads

OP_ROWMUL = M.OP_ROWMUL
OP_COLMUL = M.OP_COLMUL
OP_MUL = M.OP_MUL
OP_LOG1P = M.OP_LOG1P
OP_EXPM1 = M.OP_EXPM1
OP_SQRT = M.OP_SQRT
OP_ASINH = M.OP_ASINH
OP_POW = M.OP_POW
OP_CLIP = M.OP_CLIP
OP_GT = M.OP_GT
OP_ABS = M.OP_ABS
OP_SIGN = M.OP_SIGN
OP_FLOOR = M.OP_FLOOR
OP_CEIL = M.OP_CEIL
OP_RINT = M.OP_RINT
OP_TRUNC = M.OP_TRUNC
OP_BOOL = M.OP_BOOL
OP_INT_CAST = M.OP_INT_CAST

OP_NAMES: dict[int, str] = {
    OP_ROWMUL: "rowmul",
    OP_COLMUL: "colmul",
    OP_MUL: "mul",
    OP_LOG1P: "log1p",
    OP_EXPM1: "expm1",
    OP_SQRT: "sqrt",
    OP_ASINH: "asinh",
    OP_POW: "pow",
    OP_CLIP: "clip",
    OP_GT: "gt",
    OP_ABS: "abs",
    OP_SIGN: "sign",
    OP_FLOOR: "floor",
    OP_CEIL: "ceil",
    OP_RINT: "rint",
    OP_TRUNC: "trunc",
    OP_BOOL: "bool",
    OP_INT_CAST: "int_cast",
}
NAME_TO_OP: dict[str, int] = {v: k for k, v in OP_NAMES.items()}

ALLOWED_VIEW_DTYPES: frozenset[np.dtype] = frozenset(
    (np.dtype("uint32"), np.dtype("bool"), np.dtype("float32"), np.dtype("float64"))
)


def validate_view_dtype(dtype: Any, *, default: np.dtype = np.dtype("uint32")) -> np.dtype:
    """Validate an `SSCMMatrix` view dtype (`{uint32, bool, float32, float64}`)."""
    if dtype is None:
        return default
    dt = np.dtype(dtype)
    if dt not in ALLOWED_VIEW_DTYPES:
        raise TypeError(
            f"Unsupported SSCMMatrix view dtype {dt!r}; supported view dtypes are "
            f"uint32 (raw counts), bool, float32, and float64. Materialize a slice "
            f"(.toarray() or .tocsr()) to cast to other NumPy dtypes."
        )
    return dt


EVAL_MODE_NAMES: dict[int, str] = {
    M.EVAL_RAW: "TIER_RAW",
    M.EVAL_LUT: "TIER_FAST_LUT",
    M.EVAL_INLINE: "TIER_INLINE",
}


def vt_for_dtype(dt: np.dtype) -> int:
    dt = np.dtype(dt)
    if dt == np.dtype("bool"):
        return M.VT_BOOL
    if dt == np.dtype("float32"):
        return M.VT_F32
    if dt == np.dtype("uint32"):
        return M.VT_INT
    return M.VT_F64


def _ro_f64(v: Any) -> np.ndarray:
    a = np.ascontiguousarray(v, dtype=np.float64)
    a.setflags(write=False)
    return a


def _center_2pass(arr: np.ndarray, axis: int) -> np.ndarray:
    """Two-pass Sterbenz-compensated mean subtraction so `+1e9` shifts leave `< 1e-15` residual sum."""
    m0 = arr.mean(axis=axis, keepdims=True)
    c = arr - m0
    return c - c.mean(axis=axis, keepdims=True)


_SVEC_MODE_NAMES = ("const", "fixed", "dac2", "dac3")


def _from_c_vec_result(is_svec: int, sb: Any) -> RowVec:
    if is_svec:
        return DictVec(np.frombuffer(sb, dtype=np.uint8), _trusted=True)
    return _ro_f64(np.frombuffer(sb, dtype=np.float64))


class DictVec(np.lib.mixins.NDArrayOperatorsMixin):
    """Unified succinct 1D `float64` vector (`SSCMSV01` Multi-Level SWAR-Popcount DAC).

    Identical self-contained byte buffer (`self.blob`) in RAM, GPU VRAM, `.h5ad`, and `.zarr`
    (zero pack/unpack conversion on load/save), preserving 0-ULP IEEE-754 `float64` exactness
    with `O(1)` branch-predicted random access, 64-row SWAR block decoding, and `O(1)` zero-copy
    indexed views (`_row_offset` / `_row_idx`) compacted explicitly on `.compact()` / `X.copy()`.
    """

    __slots__ = ("blob", "dict_vals", "_len", "_mode", "_blob_n_rows", "_row_offset", "_row_idx")

    def __init__(self, blob: Any, *, _trusted: bool = False) -> None:
        b = np.ascontiguousarray(blob, dtype=np.uint8)
        if b.ndim != 1:
            raise ValueError(f"DictVec blob must be 1D uint8, got shape={b.shape}")
        if (b.ctypes.data & 7) != 0:
            b = b.copy()
        if _trusted:
            if len(b) < 136:
                raise ValueError(f"Truncated DictVec blob ({len(b)} bytes)")
            n_rows = int.from_bytes(memoryview(b)[8:16], "little")
            n_dict = int.from_bytes(memoryview(b)[16:20], "little")
            mode = int(b[20])
        else:
            n_rows, n_dict, mode = M.svec_validate(b)
        b.setflags(write=False)
        dv = np.frombuffer(b, dtype="<f8", count=int(n_dict), offset=64)
        dv.setflags(write=False)
        self.blob = b
        self.dict_vals = dv
        self._len = int(n_rows)
        self._mode = int(mode)
        self._blob_n_rows = int(n_rows)
        self._row_offset = 0
        self._row_idx: np.ndarray | None = None

    @classmethod
    def _from_view(
        cls,
        blob: np.ndarray,
        dict_vals: np.ndarray,
        length: int,
        mode: int,
        blob_n_rows: int,
        row_offset: int = 0,
        row_idx: np.ndarray | None = None,
    ) -> DictVec:
        obj = object.__new__(cls)
        obj.blob = blob
        obj.dict_vals = dict_vals
        obj._len = int(length)
        obj._mode = int(mode)
        obj._blob_n_rows = int(blob_n_rows)
        obj._row_offset = int(row_offset)
        obj._row_idx = row_idx
        return obj

    @property
    def is_view(self) -> bool:
        return (
            self._row_idx is not None
            or self._row_offset != 0
            or self._len != self._blob_n_rows
            or self.dict_vals.base is not self.blob
        )

    def _with_dict_vals(self, new_dv: np.ndarray) -> DictVec:
        dv = np.ascontiguousarray(new_dv, dtype="<f8")
        if dv.shape != self.dict_vals.shape:
            raise ValueError("Replacement dictionary length mismatch")
        dv.setflags(write=False)
        if self.is_view:
            return DictVec._from_view(
                self.blob, dv, self._len, self._mode, self._blob_n_rows, self._row_offset, self._row_idx
            )
        nb = self.blob.copy()
        np.frombuffer(nb, dtype="<f8", count=len(dv), offset=64)[:] = dv
        nb.setflags(write=False)
        return DictVec(nb, _trusted=True)

    def compact(self) -> RowVec:
        """Physically compact a view-backed `DictVec` into a self-owned `DictVec` or `float64` array."""
        if not self.is_view:
            return self
        dv_arg = None if self.dict_vals.base is self.blob else self.dict_vals
        if self._len == 0:
            return _ro_f64(np.empty(0, dtype=np.float64))
        if self._row_idx is None:
            is_svec, sb = M.svec_slice_contig(
                self.blob, int(self._row_offset), int(self._row_offset + self._len), dv_arg
            )
        else:
            is_svec, sb = M.svec_gather(self.blob, self._row_idx, dv_arg)
        return _from_c_vec_result(is_svec, sb)

    @property
    def shape(self) -> tuple[int]:
        return (self._len,)

    @property
    def ndim(self) -> int:
        return 1

    @property
    def size(self) -> int:
        return self._len

    @property
    def dtype(self) -> np.dtype:
        return np.dtype("float64")

    @property
    def nbytes(self) -> int:
        nb = int(self.blob.nbytes)
        if self._row_idx is not None:
            nb += int(self._row_idx.nbytes)
        if self.dict_vals.base is not self.blob:
            nb += int(self.dict_vals.nbytes)
        return nb

    def __len__(self) -> int:
        return self._len

    def summary_tag(self) -> str:
        mname = _SVEC_MODE_NAMES[self._mode] if 0 <= self._mode < 4 else f"m{self._mode}"
        vtag = ", view" if self.is_view else ""
        return f"svec_{mname}[{self._len}, u={len(self.dict_vals)}, {self.nbytes}B{vtag}]"

    def to_numpy(self) -> np.ndarray:
        if self._len == 0:
            return _ro_f64(np.empty(0, dtype=np.float64))
        dv_arg = None if self.dict_vals.base is self.blob else self.dict_vals
        sb = M.svec_to_f64(self.blob, get_num_threads(), dv_arg, int(self._row_offset), self._row_idx, int(self._len))
        return _ro_f64(np.frombuffer(sb, dtype=np.float64, count=self._len))

    def __array__(self, dtype: Any = None, copy: bool | None = None) -> np.ndarray:
        arr = self.to_numpy()
        if dtype is not None:
            arr = arr.astype(dtype, copy=bool(copy))
        elif copy:
            arr = arr.copy()
        return arr

    def __array_ufunc__(self, ufunc: np.ufunc, method: str, *inputs: Any, **kwargs: Any) -> Any:
        conv = [x.to_numpy() if isinstance(x, DictVec) else x for x in inputs]
        return getattr(ufunc, method)(*conv, **kwargs)

    def _slice_trusted(self, idx: np.ndarray | slice) -> DictVec:
        """Fast `O(1)` zero-copy slice when `idx` is a step-1 `slice` or validated C-contiguous `int64` 1D array."""
        if isinstance(idx, slice):
            start, stop, step = idx.indices(self._len)
            if step == 1:
                m = max(0, stop - start)
                if start == 0 and m == self._len:
                    return self
                if m == 0:
                    return DictVec._from_view(self.blob, self.dict_vals, 0, self._mode, self._blob_n_rows, 0, None)
                if self._row_idx is None:
                    return DictVec._from_view(
                        self.blob, self.dict_vals, m, self._mode, self._blob_n_rows, self._row_offset + start, None
                    )
                sub_ri = self._row_idx[start : start + m]
                sub_ri.setflags(write=False)
                return DictVec._from_view(self.blob, self.dict_vals, m, self._mode, self._blob_n_rows, 0, sub_ri)
            idx = np.arange(start, stop, step, dtype=np.int64)

        m = int(idx.shape[0])
        if m == 0:
            return DictVec._from_view(self.blob, self.dict_vals, 0, self._mode, self._blob_n_rows, 0, None)
        if self._row_idx is None:
            if self._row_offset == 0:
                if idx.flags.writeable:
                    composed = idx.copy()
                    composed.setflags(write=False)
                else:
                    composed = idx
            else:
                composed = idx + np.int64(self._row_offset)
                composed.setflags(write=False)
        else:
            composed = np.ascontiguousarray(self._row_idx[idx], dtype=np.int64)
            composed.setflags(write=False)
        return DictVec._from_view(self.blob, self.dict_vals, m, self._mode, self._blob_n_rows, 0, composed)

    def __getitem__(self, idx: Any) -> Any:
        if isinstance(idx, tuple):
            if len(idx) == 2 and idx[1] is None:
                sub = self[idx[0]]
                return np.asarray(sub, dtype=np.float64)[:, None]
            return self.to_numpy()[idx]
        if isinstance(idx, int | np.integer) and not isinstance(idx, bool):
            i = int(idx)
            if i < 0:
                i += self._len
            if i < 0 or i >= self._len:
                raise IndexError(f"index {idx} is out of bounds for axis 0 with size {self._len}")
            raw_i = int(self._row_idx[i]) if self._row_idx is not None else (self._row_offset + i)
            dv_arg = None if self.dict_vals.base is self.blob else self.dict_vals
            return float(M.svec_at(self.blob, raw_i, dv_arg))
        if isinstance(idx, slice):
            return self._slice_trusted(idx)
        arr_idx = np.asarray(idx)
        if arr_idx.dtype == np.bool_:
            if arr_idx.shape != (self._len,):
                raise IndexError(f"boolean index did not match indexed array along axis 0; size is {self._len}")
            r_arr = np.ascontiguousarray(np.flatnonzero(arr_idx), dtype=np.int64)
            r_arr.setflags(write=False)
            return self._slice_trusted(r_arr)
        if arr_idx.ndim == 1 and arr_idx.dtype.kind in ("i", "u"):
            r_arr = np.ascontiguousarray(arr_idx, dtype=np.int64)
            if len(r_arr) > 0:
                neg = r_arr < 0
                if np.any(neg):
                    r_arr = r_arr.copy()
                    r_arr[neg] += self._len
                if int(r_arr.min()) < 0 or int(r_arr.max()) >= self._len:
                    raise IndexError(f"index out of bounds for axis 0 with size {self._len}")
            if r_arr is arr_idx:
                r_arr = r_arr.copy()
            r_arr.setflags(write=False)
            return self._slice_trusted(r_arr)
        return self.to_numpy()[idx]

    def _c_tuple(self) -> tuple[Any, ...]:
        if not self.is_view:
            return (self.blob,)
        dv_arg = None if self.dict_vals.base is self.blob else self.dict_vals
        return (self.blob, dv_arg, int(self._row_offset), self._row_idx)

    def __repr__(self) -> str:
        return f"DictVec({self.summary_tag()})"


RowVec: TypeAlias = np.ndarray | DictVec


def _make_row_vec(v: Any) -> RowVec:
    if isinstance(v, DictVec):
        return v
    a = _ro_f64(v)
    if a.ndim == 1 and len(a) >= 512:
        sb = M.encode_dict_f64(a, get_num_threads())
        if sb is not None:
            return DictVec(np.frombuffer(sb, dtype=np.uint8), _trusted=True)
    return a


def _is_ndarray_slice_view(a: np.ndarray) -> bool:
    return isinstance(a.base, np.ndarray) and a.nbytes < a.base.nbytes


def _is_vec_view(v: RowVec | None) -> bool:
    if v is None:
        return False
    if isinstance(v, DictVec):
        return v.is_view
    return _is_ndarray_slice_view(v)


def _compact_ndarray(a: np.ndarray) -> np.ndarray:
    if isinstance(a.base, np.ndarray):
        out = np.ascontiguousarray(a).copy()
        out.setflags(write=False)
        return out
    return a


def _compact_row_vec(v: RowVec) -> RowVec:
    if isinstance(v, DictVec):
        return v.compact()
    return _compact_ndarray(v)


def _compact_col_vec(v: np.ndarray) -> np.ndarray:
    return _compact_ndarray(v)


def _slice_row_vec(v: RowVec, row_idx: np.ndarray | slice | None, *, trusted: bool = False) -> RowVec:
    if row_idx is None:
        return v
    if isinstance(v, DictVec):
        return v._slice_trusted(row_idx) if trusted else v[row_idx]
    return _ro_f64(v[row_idx])


@dataclass(frozen=True)
class NonzeroOp:
    """Single zero-preserving primitive in `phi_core` (`op(0) == 0`)."""

    code: int
    arg: float = 0.0
    arg2: float = 0.0
    vec: RowVec | None = None

    def __post_init__(self) -> None:
        if self.vec is not None:
            if self.code in (OP_ROWMUL, OP_GT):
                object.__setattr__(self, "vec", _make_row_vec(self.vec))
            else:
                object.__setattr__(self, "vec", _ro_f64(self.vec))

    @property
    def is_view(self) -> bool:
        return _is_vec_view(self.vec)

    def compact(self) -> NonzeroOp:
        if self.vec is None:
            return self
        if self.code in (OP_ROWMUL, OP_GT):
            vc = _compact_row_vec(self.vec)
            return self if vc is self.vec else NonzeroOp(self.code, self.arg, self.arg2, vc)
        if self.code == OP_COLMUL:
            assert isinstance(self.vec, np.ndarray)
            vc_c = _compact_col_vec(self.vec)
            return self if vc_c is self.vec else NonzeroOp(self.code, self.arg, self.arg2, vc_c)
        return self

    def slice_op(
        self, row_idx: np.ndarray | slice | None, col_idx: np.ndarray | slice | None, *, trusted: bool = False
    ) -> NonzeroOp:
        if self.vec is None:
            return self
        if self.code in (OP_ROWMUL, OP_GT):
            if row_idx is None:
                return self
            return NonzeroOp(self.code, self.arg, self.arg2, _slice_row_vec(self.vec, row_idx, trusted=trusted))
        if self.code == OP_COLMUL:
            if col_idx is None:
                return self
            return NonzeroOp(self.code, self.arg, self.arg2, _ro_f64(np.asarray(self.vec, dtype=np.float64)[col_idx]))
        return self


def _vec_min_abs(vec: RowVec | np.ndarray) -> float | None:
    vals = vec.dict_vals if isinstance(vec, DictVec) else vec
    if len(vals) == 0:
        return 1.0
    if not bool(np.all(np.isfinite(vals))):
        return None
    return float(np.min(np.abs(vals)))


def _vec_min_pos(vec: RowVec | np.ndarray) -> float | None:
    vals = vec.dict_vals if isinstance(vec, DictVec) else vec
    if len(vals) == 0:
        return 1.0
    if not bool(np.all((vals > 0.0) & np.isfinite(vals))):
        return None
    return float(np.min(vals))


def _pipe_guarantees_strictly_nonzero(pipe: TransformPipeline) -> bool:
    """Return True only when every stored nonzero `x >= 1` is guaranteed to evaluate to `!= 0` (including f32 rounding)."""
    min_floor = 1e-37 if pipe.dtype == np.dtype("float32") else 1e-300
    min_val = 1.0
    strictly_pos = True
    for op in pipe.ops:
        c = op.code
        if c == OP_MUL:
            if not (math.isfinite(op.arg) and op.arg != 0.0):
                return False
            min_val *= abs(op.arg)
            if op.arg < 0.0:
                strictly_pos = False
        elif c == OP_ROWMUL:
            if not strictly_pos or op.vec is None:
                return False
            mp = _vec_min_pos(op.vec)
            if mp is None:
                return False
            min_val *= mp
        elif c == OP_COLMUL:
            if not strictly_pos or op.vec is None:
                return False
            mp = _vec_min_pos(op.vec)
            if mp is None:
                return False
            min_val *= mp
        elif c == OP_LOG1P:
            if not strictly_pos or min_val <= 0.0:
                return False
            min_val = math.log1p(min_val)
            if op.arg == 2.0:
                min_val /= math.log(2.0)
            elif op.arg == 10.0:
                min_val /= math.log(10.0)
        elif c == OP_SQRT:
            if not strictly_pos or min_val <= 0.0:
                return False
            min_val = math.sqrt(min_val)
        elif c == OP_ASINH:
            if not strictly_pos or min_val <= 0.0:
                return False
            min_val = math.asinh(min_val)
        elif c == OP_GT:
            if not (strictly_pos and op.vec is None and op.arg == 0.0 and min_val > 0.0):
                return False
            min_val = 1.0
        elif c == OP_ABS:
            if min_val <= 0.0:
                return False
            strictly_pos = True
        elif c == OP_SIGN:
            if min_val <= 0.0:
                return False
            min_val = 1.0
            strictly_pos = False
        elif c == OP_INT_CAST and op.arg == 9.0:
            if min_val < 1e-37:
                return False
        else:
            return False
        if not math.isfinite(min_val) or min_val < min_floor:
            return False

    if pipe.r_post is not None:
        ma_r = _vec_min_abs(pipe.r_post)
        if ma_r is None or ma_r == 0.0:
            return False
        min_val *= ma_r
    if pipe.c_post is not None:
        ma_c = _vec_min_abs(pipe.c_post)
        if ma_c is None or ma_c == 0.0:
            return False
        min_val *= ma_c
    return bool(math.isfinite(min_val) and min_val >= min_floor)


# ---------------------------------------------------------------------------
# Layer 2: Structured Additive Offsets (`LowRankOffset`, `GroupOffset`, `CompositeOffset`)
# ---------------------------------------------------------------------------


def _ldexp_row_vec(v: RowVec, shift: int) -> RowVec:
    if shift == 0:
        return v
    if isinstance(v, DictVec):
        return v._with_dict_vals(np.ldexp(v.dict_vals, shift))
    return np.ldexp(np.asarray(v, dtype=np.float64), shift)


def _scale_offset_factors(
    active: np.ndarray, other: RowVec, scale: float | np.ndarray
) -> tuple[np.ndarray, RowVec]:
    """Keep a factored offset representable without expanding it to a dense matrix."""
    a_arr = np.asarray(active, dtype=np.float64)
    s_arr = np.asarray(scale, dtype=np.float64)
    o_vals = other.dict_vals if isinstance(other, DictVec) else np.asarray(other, dtype=np.float64)

    with np.errstate(over="ignore", under="ignore", invalid="ignore"):
        direct = np.multiply(a_arr, s_arr)

    if not (bool(np.all(np.isfinite(a_arr))) and bool(np.all(np.isfinite(s_arr))) and bool(np.all(np.isfinite(o_vals)))):
        return direct, other

    a_b, s_b = np.broadcast_arrays(a_arr, s_arr)
    nz_mask = (a_b != 0.0) & (s_b != 0.0)
    if not bool(np.any(nz_mask)):
        return direct, other

    d_nz = direct[nz_mask]
    if bool(np.all(np.isfinite(d_nz))) and float(np.min(np.abs(d_nz))) >= 2.0**-1022:
        return direct, other

    o_nz = o_vals[o_vals != 0.0]
    if o_nz.size == 0:
        return np.zeros_like(direct), other

    exp_a = np.frexp(a_b[nz_mask])[1].astype(np.int64)
    exp_s = np.frexp(s_b[nz_mask])[1].astype(np.int64)
    exp_p = exp_a + exp_s
    min_ep = int(np.min(exp_p))
    max_ep = int(np.max(exp_p))

    exp_o = np.frexp(o_nz)[1].astype(np.int64)
    min_eo = int(np.min(exp_o))
    max_eo = int(np.max(exp_o))

    shift_hi_other = 1024 - max_eo
    shift_lo_other = -1021 - min_eo

    if max_ep > 1023 or not bool(np.all(np.isfinite(d_nz))):
        need_shift = max_ep - 1022
        if need_shift > shift_hi_other:
            raise OverflowError("Cannot represent the scaled lazy offset factors in float64")
        shift = max(need_shift, shift_lo_other)
        if shift > shift_hi_other:
            shift = need_shift
    else:
        want_shift = min_ep + 1020
        safe_lo = max(shift_lo_other, max_ep - 1022)
        shift = min(0, max(want_shift, safe_lo))

    neg_sh = -int(shift)
    med_ea = int(np.median(exp_a))
    sh_a = max(-1021 - med_ea, min(1023 - med_ea, neg_sh))
    sh_s = neg_sh - sh_a

    with np.errstate(over="ignore", under="ignore", invalid="ignore"):
        a_scaled = np.multiply(np.ldexp(a_arr, sh_a), np.ldexp(s_arr, sh_s))
        o_scaled = _ldexp_row_vec(other, int(shift))

    o_sc_vals = o_scaled.dict_vals if isinstance(o_scaled, DictVec) else o_scaled
    if not (bool(np.all(np.isfinite(a_scaled))) and bool(np.all(np.isfinite(o_sc_vals)))):
        raise OverflowError("Cannot represent the scaled lazy offset factors in float64")

    a_sc_nz = np.abs(a_scaled[nz_mask])
    lost_a = a_sc_nz < 2.0**-1022
    if bool(np.any(lost_a)) and bool(np.any(exp_p[lost_a] + max_eo >= -1073)):
        raise OverflowError("Cannot represent the scaled lazy offset factors in float64")
    o_sc_nz = np.abs(o_sc_vals[o_vals != 0.0])
    lost_o = o_sc_nz < 2.0**-1022
    if bool(np.any(lost_o)) and bool(np.any(exp_o[lost_o] + max_ep >= -1073)):
        raise OverflowError("Cannot represent the scaled lazy offset factors in float64")

    return a_scaled, o_scaled


@dataclass(frozen=True)
class LowRankOffset:
    """Rank-`r` structured offset `O = u @ v.T` (`u: float64[N, r]`, `v: float64[G, r]`)."""

    u: np.ndarray  # [N, r]
    v: np.ndarray  # [G, r]

    def __post_init__(self) -> None:
        u = np.ascontiguousarray(self.u, dtype=np.float64)
        v = np.ascontiguousarray(self.v, dtype=np.float64)
        if u.ndim != 2 or v.ndim != 2 or u.shape[1] != v.shape[1]:
            raise ValueError(f"Invalid LowRankOffset shapes u={u.shape}, v={v.shape}")
        u.setflags(write=False)
        v.setflags(write=False)
        object.__setattr__(self, "u", u)
        object.__setattr__(self, "v", v)

    @property
    def shape(self) -> tuple[int, int]:
        return (int(self.u.shape[0]), int(self.v.shape[0]))

    @property
    def rank(self) -> int:
        return int(self.u.shape[1])

    @property
    def nbytes(self) -> int:
        return int(self.u.nbytes + self.v.nbytes)

    @staticmethod
    def from_col_vec(n_rows: int, col_vec: np.ndarray) -> LowRankOffset:
        c = np.asarray(col_vec, dtype=np.float64).reshape(-1, 1)
        u = np.ones((n_rows, 1), dtype=np.float64)
        return LowRankOffset(u, c)

    @staticmethod
    def from_row_vec(row_vec: np.ndarray, n_cols: int) -> LowRankOffset:
        r = np.asarray(row_vec, dtype=np.float64).reshape(-1, 1)
        v = np.ones((n_cols, 1), dtype=np.float64)
        return LowRankOffset(r, v)

    @staticmethod
    def from_scalar(n_rows: int, n_cols: int, val: float) -> LowRankOffset:
        u = np.ones((n_rows, 1), dtype=np.float64)
        v = np.full((n_cols, 1), float(val), dtype=np.float64)
        return LowRankOffset(u, v)

    def is_constant_across_rows(self) -> np.ndarray | None:
        """If `O[i, :]` is identical for all rows `i`, return that `1D` vector `[G]`, else `None`."""
        N, G = self.shape
        if N == 0 or self.rank == 0:
            return np.zeros(G, dtype=np.float64)
        if np.all(self.u == self.u[0:1, :]):
            return (self.v @ self.u[0]).astype(np.float64, copy=False)
        return None

    def scale_scalar(self, alpha: float) -> LowRankOffset:
        v, u = _scale_offset_factors(self.v, self.u, float(alpha))
        return LowRankOffset(u, v)

    def scale_rows(self, r: np.ndarray) -> LowRankOffset:
        rv = np.asarray(r, dtype=np.float64).reshape(-1, 1)
        u, v = _scale_offset_factors(self.u, self.v, rv)
        return LowRankOffset(u, v)

    def scale_cols(self, c: np.ndarray) -> LowRankOffset:
        cv = np.asarray(c, dtype=np.float64).reshape(-1, 1)
        v, u = _scale_offset_factors(self.v, self.u, cv)
        return LowRankOffset(u, v)

    @property
    def is_view(self) -> bool:
        return _is_ndarray_slice_view(self.u) or _is_ndarray_slice_view(self.v)

    def compact(self) -> LowRankOffset:
        uc = _compact_ndarray(self.u)
        vc = _compact_ndarray(self.v)
        if uc is self.u and vc is self.v:
            return self
        return LowRankOffset(uc, vc)

    def slice(self, row_idx: np.ndarray | slice | None, col_idx: np.ndarray | slice | None) -> LowRankOffset:
        u = self.u if row_idx is None else self.u[row_idx]
        v = self.v if col_idx is None else self.v[col_idx]
        return LowRankOffset(u, v)

    def matmat(self, D: Any) -> np.ndarray:
        import scipy.sparse as sp

        if sp.issparse(D):
            vt_d = np.asarray((D.T @ self.v).T, dtype=np.float64)
            return self.u @ vt_d
        d = np.asarray(D, dtype=np.float64)
        if d.ndim == 1:
            return self.u @ (self.v.T @ d)
        return self.u @ (self.v.T @ d)

    def rmatmat(self, U: Any) -> np.ndarray:
        import scipy.sparse as sp

        if sp.issparse(U):
            ut_u = np.asarray((U.T @ self.u).T, dtype=np.float64)
            return self.v @ ut_u
        u_in = np.asarray(U, dtype=np.float64)
        if u_in.ndim == 1:
            return self.v @ (self.u.T @ u_in)
        return self.v @ (self.u.T @ u_in)

    def row_sums(self) -> np.ndarray:
        if self.rank == 0 or self.shape[1] == 0:
            return np.zeros(self.shape[0], dtype=np.float64)
        if self.rank <= 16 and bool(np.all(np.isfinite(self.v))):
            vs = np.array([math.fsum(self.v[:, k]) for k in range(self.rank)], dtype=np.float64)
        else:
            vs = self.v.sum(axis=0)
        return self.u @ vs

    def col_sums(self) -> np.ndarray:
        if self.rank == 0 or self.shape[0] == 0:
            return np.zeros(self.shape[1], dtype=np.float64)
        if self.rank <= 16 and bool(np.all(np.isfinite(self.u))):
            us = np.array([math.fsum(self.u[:, k]) for k in range(self.rank)], dtype=np.float64)
        else:
            us = self.u.sum(axis=0)
        return self.v @ us

    def row_l1_bounds(self) -> np.ndarray:
        if self.rank == 0 or self.shape[1] == 0:
            return np.zeros(self.shape[0], dtype=np.float64)
        return np.abs(self.u) @ np.abs(self.v).sum(axis=0)

    def col_l1_bounds(self) -> np.ndarray:
        if self.rank == 0 or self.shape[0] == 0:
            return np.zeros(self.shape[1], dtype=np.float64)
        return np.abs(self.v) @ np.abs(self.u).sum(axis=0)

    def iter_terms(self) -> tuple[LowRankOffset, ...]:
        return (self,)

    def shifted_col_means(self, c_ref: np.ndarray) -> np.ndarray:
        """Return `mean_rows(O - c_ref)` without `+1e9` cancellation when `O` shares a global column shift `c_ref`."""
        N, G = self.shape
        if N == 0 or G == 0:
            return np.zeros(G, dtype=np.float64)
        if self.rank == 0:
            return -c_ref
        c_const = self.is_constant_across_rows()
        if c_const is not None:
            return c_const - c_ref
        u_m = self.u.mean(axis=0)
        u_c = _center_2pass(self.u, axis=0)
        # Include 2nd-pass mean correction `mean(u - u_m - u_c)` for exact 2-pass column mean
        u_bar = u_m + (self.u - u_m[None, :] - u_c).mean(axis=0)
        return (self.v @ u_bar) - c_ref

    def col_sumsq_and_cross(self, z_rmatmul_fn, z_group_sum_fn=None) -> tuple[np.ndarray, np.ndarray]:
        """Return `(sum_i O[i, g]^2, sum_i Z[i, g] * O[i, g])` without `N x G` allocation."""
        _ = z_group_sum_fn
        if self.rank == 0 or self.shape[0] == 0 or self.shape[1] == 0:
            z = np.zeros(self.shape[1], dtype=np.float64)
            return z, z
        zt_u = np.asarray(z_rmatmul_fn(self.u), dtype=np.float64).reshape(self.shape[1], self.rank)
        cross = (zt_u * self.v).sum(axis=1)
        utu = self.u.T @ self.u  # [r, r]
        o2 = ((self.v @ utu) * self.v).sum(axis=1)
        return o2, cross

    def centered_col_ss_and_cross(
        self, z_rmatmul_fn, z_group_sum_fn=None, z_col_sum: np.ndarray | None = None
    ) -> tuple[np.ndarray, np.ndarray]:
        """Return `(sum_i dO[i, g]^2, sum_i Z[i, g] * dO[i, g])` where `dO = O - mean_rows(O)` (shift-invariant!)."""
        _ = z_group_sum_fn, z_col_sum
        N, G = self.shape
        if self.rank == 0 or N <= 1 or G == 0 or self.is_constant_across_rows() is not None:
            z = np.zeros(G, dtype=np.float64)
            return z, z
        u_c = _center_2pass(self.u, axis=0)
        if not np.any(u_c):
            z = np.zeros(G, dtype=np.float64)
            return z, z
        zt_uc = np.asarray(z_rmatmul_fn(u_c), dtype=np.float64).reshape(G, self.rank)
        cross = (zt_uc * self.v).sum(axis=1)
        uct_uc = u_c.T @ u_c
        do2 = ((self.v @ uct_uc) * self.v).sum(axis=1)
        return do2, cross

    def row_sumsq_and_cross(self, z_matmul_fn) -> tuple[np.ndarray, np.ndarray]:
        """Return `(sum_g O[i, g]^2, sum_g Z[i, g] * O[i, g])` without `N x G` allocation."""
        if self.rank == 0 or self.shape[0] == 0 or self.shape[1] == 0:
            z = np.zeros(self.shape[0], dtype=np.float64)
            return z, z
        z_v = np.asarray(z_matmul_fn(self.v), dtype=np.float64).reshape(self.shape[0], self.rank)
        cross = (z_v * self.u).sum(axis=1)
        vtv = self.v.T @ self.v  # [r, r]
        o2 = ((self.u @ vtv) * self.u).sum(axis=1)
        return o2, cross

    def centered_row_ss_and_cross(
        self, z_matmul_fn, z_row_sum: np.ndarray | None = None
    ) -> tuple[np.ndarray, np.ndarray]:
        """Return `(sum_g dO[i, g]^2, sum_g Z[i, g] * dO[i, g])` where `dO = O - mean_cols(O)` (shift-invariant!)."""
        _ = z_row_sum
        N, G = self.shape
        if self.rank == 0 or N == 0 or G <= 1 or np.all(self.v == self.v[0:1, :]):
            z = np.zeros(N, dtype=np.float64)
            return z, z
        v_c = _center_2pass(self.v, axis=0)
        if not np.any(v_c):
            z = np.zeros(N, dtype=np.float64)
            return z, z
        z_vc = np.asarray(z_matmul_fn(v_c), dtype=np.float64).reshape(N, self.rank)
        cross = (z_vc * self.u).sum(axis=1)
        vct_vc = v_c.T @ v_c
        do2 = ((self.u @ vct_vc) * self.u).sum(axis=1)
        return do2, cross

    def gram_terms(self, z_rmatmul_fn, z_group_sum_fn=None) -> np.ndarray:
        """Return `Z.T @ O + O.T @ Z + O.T @ O` (`float64[G, G]`)."""
        _ = z_group_sum_fn
        G = self.shape[1]
        if self.rank == 0 or self.shape[0] == 0 or G == 0:
            return np.zeros((G, G), dtype=np.float64)
        zt_u = np.asarray(z_rmatmul_fn(self.u), dtype=np.float64).reshape(G, self.rank)
        zt_o = zt_u @ self.v.T
        utu = self.u.T @ self.u
        ot_o = (self.v @ utu) @ self.v.T
        return zt_o + zt_o.T + ot_o

    def dense_block(self, r0: int, r1: int) -> np.ndarray:
        return self.u[r0:r1] @ self.v.T

    def merge_low_rank(self, other: LowRankOffset) -> LowRankOffset:
        """Combine two `LowRankOffset`s, folding rank-1 constant row/col terms without rank growth."""
        if self.rank == 0:
            return other
        if other.rank == 0:
            return self
        # Fast fold if both are rank-1 constant across rows (`u == 1`)
        if (
            self.rank == 1
            and other.rank == 1
            and self.shape[0] > 0
            and np.all(self.u == 1.0)
            and np.all(other.u == 1.0)
        ):
            return LowRankOffset(self.u, self.v + other.v)
        # Check if `other` is rank-1 with `u == 1` and `self` already has a `u == 1` column
        if other.rank == 1 and self.shape[0] > 0 and np.all(other.u == 1.0):
            for k in range(self.rank):
                if np.all(self.u[:, k] == 1.0):
                    v_new = self.v.copy()
                    v_new[:, k] += other.v[:, 0]
                    return LowRankOffset(self.u, v_new)
        if other.rank == 1 and self.shape[1] > 0 and np.all(other.v == 1.0):
            for k in range(self.rank):
                if np.all(self.v[:, k] == 1.0):
                    u_new = self.u.copy()
                    u_new[:, k] += other.u[:, 0]
                    return LowRankOffset(u_new, self.v)
        return LowRankOffset(np.hstack([self.u, other.u]), np.hstack([self.v, other.v]))


@dataclass(frozen=True)
class GroupOffset:
    """Per-group lookup offset `O[i, :] = row_scale[i] * table[group_id[i], :]` (`0` when `group_id[i] < 0`)."""

    group_id: np.ndarray  # int32 [N], values in -1 .. B-1
    table: np.ndarray  # float64 [B, G]
    row_scale: RowVec | None = None  # optional float64 [N] (or DictVec)

    def __post_init__(self) -> None:
        gid = np.ascontiguousarray(self.group_id, dtype=np.int32)
        tab = np.ascontiguousarray(self.table, dtype=np.float64)
        if gid.ndim != 1 or tab.ndim != 2:
            raise ValueError(f"Invalid GroupOffset shapes group_id={gid.shape}, table={tab.shape}")
        B = tab.shape[0]
        if len(gid) > 0 and (int(gid.min()) < -1 or int(gid.max()) >= max(B, 0)):
            if B == 0 and int(gid.max()) >= 0:
                raise ValueError("GroupOffset has non-negative group_id with empty table")
            if B > 0 and int(gid.max()) >= B:
                raise ValueError(f"GroupOffset group_id max {int(gid.max())} >= B={B}")
        gid.setflags(write=False)
        tab.setflags(write=False)
        object.__setattr__(self, "group_id", gid)
        object.__setattr__(self, "table", tab)
        if self.row_scale is not None:
            rs = self.row_scale if isinstance(self.row_scale, DictVec) else _make_row_vec(np.asarray(self.row_scale, dtype=np.float64).reshape(-1))
            if rs.ndim != 1 or len(rs) != len(gid):
                raise ValueError("GroupOffset row_scale length mismatch")
            object.__setattr__(self, "row_scale", rs)

    @property
    def shape(self) -> tuple[int, int]:
        return (int(len(self.group_id)), int(self.table.shape[1]))

    @property
    def n_groups(self) -> int:
        return int(self.table.shape[0])

    @property
    def nbytes(self) -> int:
        return int(self.group_id.nbytes + self.table.nbytes + (0 if self.row_scale is None else self.row_scale.nbytes))

    def _scale_table(self, scale: float | np.ndarray) -> GroupOffset:
        if self.row_scale is None:
            return GroupOffset(self.group_id, self.table * scale)
        table, rs = _scale_offset_factors(self.table, self.row_scale, scale)
        return GroupOffset(self.group_id, table, rs)

    def scale_scalar(self, alpha: float) -> GroupOffset:
        return self._scale_table(float(alpha))

    def scale_rows(self, r: RowVec) -> GroupOffset:
        if self.row_scale is None:
            return GroupOffset(self.group_id, self.table, r)
        rv = np.asarray(r, dtype=np.float64).reshape(-1)
        rs, table = _scale_offset_factors(np.asarray(self.row_scale), self.table, rv)
        return GroupOffset(self.group_id, table, rs)

    def scale_cols(self, c: np.ndarray) -> GroupOffset:
        return self._scale_table(np.asarray(c, dtype=np.float64).reshape(1, -1))

    @property
    def is_view(self) -> bool:
        return (
            _is_ndarray_slice_view(self.group_id)
            or _is_ndarray_slice_view(self.table)
            or _is_vec_view(self.row_scale)
        )

    def compact(self) -> GroupOffset:
        gid = _compact_ndarray(self.group_id)
        tab = _compact_ndarray(self.table)
        rs = None if self.row_scale is None else _compact_row_vec(self.row_scale)
        B = tab.shape[0]
        if B > 0:
            valid = gid >= 0
            present = np.zeros(B, dtype=np.bool_)
            if np.any(valid):
                present[gid[valid]] = True
            if not bool(np.all(present)):
                active = np.flatnonzero(present)
                remap = np.full(B, -1, dtype=np.int32)
                remap[active] = np.arange(len(active), dtype=np.int32)
                gid = np.where(valid, remap[np.maximum(gid, 0)], np.int32(-1)).astype(np.int32)
                tab = np.ascontiguousarray(tab[active], dtype=np.float64).copy()
                return GroupOffset(gid, tab, rs)
        if gid is self.group_id and tab is self.table and rs is self.row_scale:
            return self
        return GroupOffset(gid, tab, rs)

    def slice(
        self, row_idx: np.ndarray | slice | None, col_idx: np.ndarray | slice | None, *, trusted: bool = False
    ) -> GroupOffset:
        gid = self.group_id if row_idx is None else self.group_id[row_idx]
        tab = self.table if col_idx is None else self.table[:, col_idx]
        rs = (
            self.row_scale
            if (self.row_scale is None or row_idx is None)
            else _slice_row_vec(self.row_scale, row_idx, trusted=trusted)
        )
        return GroupOffset(gid, tab, rs)

    def add_col_vec(self, col_vec: np.ndarray) -> GroupOffset | CompositeOffset:
        """Fold a global column vector `+ col_vec[G]` directly into `table` when `row_scale is None`."""
        if self.row_scale is not None:
            return CompositeOffset((self, LowRankOffset.from_col_vec(self.shape[0], col_vec)))
        cv = np.asarray(col_vec, dtype=np.float64).reshape(1, -1)
        gid = self.group_id
        tab = self.table + cv
        if np.any(gid < 0):
            gid_new = np.where(gid < 0, self.n_groups, gid).astype(np.int32)
            tab = np.vstack([tab, cv])
            return GroupOffset(gid_new, tab, None)
        return GroupOffset(gid, tab, None)

    def _bucket_weights(self, weights: np.ndarray | None = None) -> np.ndarray:
        B = self.n_groups
        if B == 0 or len(self.group_id) == 0:
            return np.zeros(B, dtype=np.float64)
        valid = self.group_id >= 0
        if not np.any(valid):
            return np.zeros(B, dtype=np.float64)
        g_valid = self.group_id[valid]
        if weights is None:
            return np.bincount(g_valid, minlength=B)[:B].astype(np.float64)
        return np.bincount(g_valid, weights=weights[valid], minlength=B)[:B].astype(np.float64)

    def matmat(self, D: Any) -> np.ndarray:
        import scipy.sparse as sp

        N, _ = self.shape
        if sp.issparse(D):
            k = int(D.shape[1])
            if N == 0 or k == 0 or self.n_groups == 0:
                return np.zeros((N, k), dtype=np.float64)
            proj = np.asarray((D.T @ self.table.T).T, dtype=np.float64)
            valid = self.group_id >= 0
            if np.all(valid):
                out = proj[self.group_id]
            else:
                out = np.zeros((N, k), dtype=np.float64)
                out[valid] = proj[self.group_id[valid]]
            if self.row_scale is not None:
                out = out * np.asarray(self.row_scale, dtype=np.float64)[:, None]
            return out

        d = np.asarray(D, dtype=np.float64)
        is_1d = d.ndim == 1
        d2 = d.reshape(-1, 1) if is_1d else d
        k = d2.shape[1]
        if N == 0 or k == 0 or self.n_groups == 0:
            out = np.zeros((N, k), dtype=np.float64)
            return out[:, 0] if is_1d else out
        proj = self.table @ d2  # [B, k]
        valid = self.group_id >= 0
        if np.all(valid):
            out = proj[self.group_id]
        else:
            out = np.zeros((N, k), dtype=np.float64)
            out[valid] = proj[self.group_id[valid]]
        if self.row_scale is not None:
            out = out * np.asarray(self.row_scale, dtype=np.float64)[:, None]
        return out[:, 0] if is_1d else out

    def rmatmat(self, U: Any) -> np.ndarray:
        import scipy.sparse as sp

        N, G = self.shape
        B = self.n_groups
        if sp.issparse(U):
            k = int(U.shape[1])
            if N == 0 or G == 0 or k == 0 or B == 0:
                return np.zeros((G, k), dtype=np.float64)
            valid = self.group_id >= 0
            if not np.any(valid):
                return np.zeros((G, k), dtype=np.float64)
            obs = np.flatnonzero(valid)
            gv = self.group_id[obs]
            w = np.ones(len(obs), dtype=np.float64) if self.row_scale is None else np.asarray(self.row_scale, dtype=np.float64)[obs]
            p_ind = sp.csr_matrix((w, (gv, obs)), shape=(B, N))
            s_grp_sp = p_ind @ U.tocsr()
            s_grp = np.asarray(s_grp_sp.toarray(), dtype=np.float64)
            return self.table.T @ s_grp

        u_in = np.asarray(U, dtype=np.float64)
        is_1d = u_in.ndim == 1
        u2 = u_in.reshape(-1, 1) if is_1d else u_in
        k = u2.shape[1]
        if N == 0 or G == 0 or k == 0 or B == 0:
            out = np.zeros((G, k), dtype=np.float64)
            return out[:, 0] if is_1d else out
        uw = u2 if self.row_scale is None else (u2 * np.asarray(self.row_scale, dtype=np.float64)[:, None])
        valid = self.group_id >= 0
        if not np.any(valid):
            out = np.zeros((G, k), dtype=np.float64)
            return out[:, 0] if is_1d else out
        gv = self.group_id[valid]
        uw_v = uw[valid]
        s_grp = np.empty((B, k), dtype=np.float64)
        for j in range(k):
            s_grp[:, j] = np.bincount(gv, weights=uw_v[:, j], minlength=B)[:B]
        out = self.table.T @ s_grp
        return out[:, 0] if is_1d else out

    def row_sums(self) -> np.ndarray:
        N = self.shape[0]
        if N == 0 or self.n_groups == 0:
            return np.zeros(N, dtype=np.float64)
        if self.n_groups <= 32 and bool(np.all(np.isfinite(self.table))):
            ts = np.array([math.fsum(self.table[g]) for g in range(self.n_groups)], dtype=np.float64)
        else:
            ts = self.table.sum(axis=1)
        valid = self.group_id >= 0
        out = np.where(valid, ts[np.maximum(self.group_id, 0)], 0.0)
        if self.row_scale is not None:
            out = out * self.row_scale
        return out

    def col_sums(self) -> np.ndarray:
        G = self.shape[1]
        if G == 0 or self.n_groups == 0 or self.shape[0] == 0:
            return np.zeros(G, dtype=np.float64)
        wb = self._bucket_weights(self.row_scale)
        return wb @ self.table

    def row_l1_bounds(self) -> np.ndarray:
        N = self.shape[0]
        if N == 0 or self.n_groups == 0:
            return np.zeros(N, dtype=np.float64)
        ts_abs = np.abs(self.table).sum(axis=1)
        valid = self.group_id >= 0
        out = np.where(valid, ts_abs[np.maximum(self.group_id, 0)], 0.0)
        if self.row_scale is not None:
            out = out * np.abs(np.asarray(self.row_scale, dtype=np.float64))
        return out

    def col_l1_bounds(self) -> np.ndarray:
        G = self.shape[1]
        if G == 0 or self.n_groups == 0 or self.shape[0] == 0:
            return np.zeros(G, dtype=np.float64)
        w_abs = None if self.row_scale is None else np.abs(np.asarray(self.row_scale, dtype=np.float64))
        wb = self._bucket_weights(w_abs)
        return wb @ np.abs(self.table)

    def iter_terms(self) -> tuple[GroupOffset, ...]:
        return (self,)

    def shifted_col_means(self, c_ref: np.ndarray) -> np.ndarray:
        """Return `mean_rows(O - c_ref)` subtracting `c_ref` from `table` before row weighting."""
        N, G = self.shape
        if N == 0 or G == 0:
            return np.zeros(G, dtype=np.float64)
        if self.n_groups == 0:
            return -c_ref
        if self.row_scale is None:
            cnt_b = self._bucket_weights(None)
            n_inv = N - int(np.sum(self.group_id >= 0))
            return (cnt_b @ (self.table - c_ref[None, :]) - float(n_inv) * c_ref) / float(N)
        wb = self._bucket_weights(np.asarray(self.row_scale, dtype=np.float64))
        return (wb @ (self.table - c_ref[None, :]) + (float(wb.sum()) - float(N)) * c_ref) / float(N)

    def col_sumsq_and_cross(self, z_rmatmul_fn, z_group_sum_fn=None) -> tuple[np.ndarray, np.ndarray]:
        _ = z_rmatmul_fn
        N, G = self.shape
        B = self.n_groups
        if N == 0 or G == 0 or B == 0:
            z = np.zeros(G, dtype=np.float64)
            return z, z
        rs_f64 = None if self.row_scale is None else np.asarray(self.row_scale, dtype=np.float64)
        rs2 = None if rs_f64 is None else (rs_f64 * rs_f64)
        w2 = self._bucket_weights(rs2)
        o2 = w2 @ (self.table * self.table)
        assert z_group_sum_fn is not None
        grp_sum = z_group_sum_fn(self.group_id, B, rs_f64)  # [B, G]
        cross = (grp_sum * self.table).sum(axis=0)
        return o2, cross

    def centered_col_ss_and_cross(
        self, z_rmatmul_fn, z_group_sum_fn=None, z_col_sum: np.ndarray | None = None
    ) -> tuple[np.ndarray, np.ndarray]:
        """Return `(sum_i dO[i, g]^2, sum_i Z[i, g] * dO[i, g])` where `dO = O - mean_rows(O)` without cancellation."""
        _ = z_rmatmul_fn
        N, G = self.shape
        B = self.n_groups
        if N <= 1 or G == 0 or B == 0:
            z = np.zeros(G, dtype=np.float64)
            return z, z
        assert z_group_sum_fn is not None
        mu_off = self.col_sums() / float(N)
        cnt_b = self._bucket_weights(None)  # [B]
        n_inv = N - int(np.sum(self.group_id >= 0))

        if self.row_scale is None:
            tab_c = self.table - mu_off[None, :]
            resid = (cnt_b @ tab_c - float(n_inv) * mu_off) / float(N)
            tab_c = tab_c - resid[None, :]
            mu_off = mu_off + resid
            if not np.any(tab_c) and (n_inv == 0 or not np.any(mu_off)):
                z = np.zeros(G, dtype=np.float64)
                return z, z
            do2 = cnt_b @ (tab_c * tab_c) + float(n_inv) * (mu_off * mu_off)
            grp_sum = z_group_sum_fn(self.group_id, B, None)
            cross = (grp_sum * tab_c).sum(axis=0)
            if n_inv > 0 and z_col_sum is not None:
                z_inv = z_col_sum - grp_sum.sum(axis=0)
                cross = cross - mu_off * z_inv
            return do2, cross

        rs_f64 = np.asarray(self.row_scale, dtype=np.float64)
        w1_b = self._bucket_weights(rs_f64)
        m_b = np.where(cnt_b > 0.0, w1_b / np.maximum(cnt_b, 1.0), 0.0)
        valid = self.group_id >= 0
        rs_dev = np.zeros(N, dtype=np.float64)
        if np.any(valid):
            rs_dev[valid] = rs_f64[valid] - m_b[self.group_id[valid]]
            resid_rs = np.where(cnt_b > 0.0, self._bucket_weights(rs_dev) / np.maximum(cnt_b, 1.0), 0.0)
            rs_dev[valid] = rs_dev[valid] - resid_rs[self.group_id[valid]]
            m_b = m_b + resid_rs
        has_dev = bool(np.any(rs_dev))
        v_b = self._bucket_weights(rs_dev * rs_dev) if has_dev else np.zeros(B, dtype=np.float64)
        mean_tab_c = m_b[:, None] * self.table - mu_off[None, :]
        resid_mt = (cnt_b @ mean_tab_c - float(n_inv) * mu_off) / float(N)
        mean_tab_c = mean_tab_c - resid_mt[None, :]
        mu_off = mu_off + resid_mt
        if not has_dev and not np.any(mean_tab_c) and (n_inv == 0 or not np.any(mu_off)):
            z = np.zeros(G, dtype=np.float64)
            return z, z
        do2 = (
            (v_b @ (self.table * self.table) if has_dev else 0.0)
            + cnt_b @ (mean_tab_c * mean_tab_c)
            + float(n_inv) * (mu_off * mu_off)
        )

        grp_sum_1 = z_group_sum_fn(self.group_id, B, None)
        cross = (grp_sum_1 * mean_tab_c).sum(axis=0)
        if has_dev:
            grp_sum_dev = z_group_sum_fn(self.group_id, B, rs_dev)
            cross = cross + (grp_sum_dev * self.table).sum(axis=0)
        if n_inv > 0 and z_col_sum is not None:
            z_inv = z_col_sum - grp_sum_1.sum(axis=0)
            cross = cross - mu_off * z_inv
        return do2, cross

    def row_sumsq_and_cross(self, z_matmul_fn) -> tuple[np.ndarray, np.ndarray]:
        N, G = self.shape
        B = self.n_groups
        if N == 0 or G == 0 or B == 0:
            z = np.zeros(N, dtype=np.float64)
            return z, z
        ts2 = (self.table * self.table).sum(axis=1)
        valid = self.group_id >= 0
        o2 = np.where(valid, ts2[np.maximum(self.group_id, 0)], 0.0)
        rs_f64 = None if self.row_scale is None else np.asarray(self.row_scale, dtype=np.float64)
        if rs_f64 is not None:
            o2 = o2 * (rs_f64 * rs_f64)
        # Compute `sum_g Z[i, g] * table[group_id[i], g]` via `Z @ table.T` (`[N, B]`) when B <= 64,
        # or chunked over groups if B > 64 so memory stays bounded!
        cross = np.zeros(N, dtype=np.float64)
        step = 64
        for b0 in range(0, B, step):
            b1 = min(b0 + step, B)
            zt = np.asarray(z_matmul_fn(self.table[b0:b1].T), dtype=np.float64).reshape(N, b1 - b0)
            in_win = (self.group_id >= b0) & (self.group_id < b1)
            if np.any(in_win):
                rows_w = np.flatnonzero(in_win)
                cross[rows_w] = zt[rows_w, self.group_id[rows_w] - b0]
        if rs_f64 is not None:
            cross *= rs_f64
        return o2, cross

    def centered_row_ss_and_cross(
        self, z_matmul_fn, z_row_sum: np.ndarray | None = None
    ) -> tuple[np.ndarray, np.ndarray]:
        N, G = self.shape
        B = self.n_groups
        if N == 0 or G <= 1 or B == 0:
            z = np.zeros(N, dtype=np.float64)
            return z, z
        _ = z_row_sum
        tab_c = _center_2pass(self.table, axis=1)
        if not np.any(tab_c):
            z = np.zeros(N, dtype=np.float64)
            return z, z
        return GroupOffset(self.group_id, tab_c, self.row_scale).row_sumsq_and_cross(z_matmul_fn)

    def gram_terms(self, z_rmatmul_fn, z_group_sum_fn=None) -> np.ndarray:
        _ = z_rmatmul_fn
        N, G = self.shape
        B = self.n_groups
        if N == 0 or G == 0 or B == 0:
            return np.zeros((G, G), dtype=np.float64)
        assert z_group_sum_fn is not None
        rs_f64 = None if self.row_scale is None else np.asarray(self.row_scale, dtype=np.float64)
        grp_sum = z_group_sum_fn(self.group_id, B, rs_f64)  # [B, G]
        ot_z = self.table.T @ grp_sum  # [G, G]
        rs2 = None if rs_f64 is None else (rs_f64 * rs_f64)
        w2 = self._bucket_weights(rs2)
        ot_o = (self.table * w2[:, None]).T @ self.table
        return ot_z + ot_z.T + ot_o

    def dense_block(self, r0: int, r1: int) -> np.ndarray:
        gid = self.group_id[r0:r1]
        nr = len(gid)
        G = self.shape[1]
        if nr == 0 or G == 0 or self.n_groups == 0:
            return np.zeros((nr, G), dtype=np.float64)
        valid = gid >= 0
        if np.all(valid):
            out = self.table[gid].copy()
        else:
            out = np.zeros((nr, G), dtype=np.float64)
            out[valid] = self.table[gid[valid]]
        if self.row_scale is not None:
            out *= np.asarray(self.row_scale[r0:r1], dtype=np.float64)[:, None]
        return out


@dataclass(frozen=True)
class CompositeOffset:
    """Sum of structured offsets (used when mixing `GroupOffset` with general `LowRankOffset`)."""

    terms: tuple[LowRankOffset | GroupOffset, ...]

    @property
    def shape(self) -> tuple[int, int]:
        return self.terms[0].shape

    @property
    def nbytes(self) -> int:
        return sum(t.nbytes for t in self.terms)

    def scale_scalar(self, alpha: float) -> CompositeOffset:
        return CompositeOffset(tuple(t.scale_scalar(alpha) for t in self.terms))

    def scale_rows(self, r: np.ndarray) -> CompositeOffset:
        return CompositeOffset(tuple(t.scale_rows(r) for t in self.terms))

    def scale_cols(self, c: np.ndarray) -> CompositeOffset:
        return CompositeOffset(tuple(t.scale_cols(c) for t in self.terms))

    @property
    def is_view(self) -> bool:
        return any(t.is_view for t in self.terms)

    def compact(self) -> CompositeOffset:
        terms_c = tuple(t.compact() for t in self.terms)
        if all(tc is t for tc, t in zip(terms_c, self.terms, strict=True)):
            return self
        return CompositeOffset(terms_c)

    def slice(
        self, row_idx: np.ndarray | slice | None, col_idx: np.ndarray | slice | None, *, trusted: bool = False
    ) -> CompositeOffset:
        return CompositeOffset(
            tuple(
                t.slice(row_idx, col_idx, trusted=trusted) if isinstance(t, GroupOffset) else t.slice(row_idx, col_idx)
                for t in self.terms
            )
        )

    def matmat(self, D: np.ndarray) -> np.ndarray:
        res = self.terms[0].matmat(D)
        for t in self.terms[1:]:
            res = res + t.matmat(D)
        return res

    def rmatmat(self, U: np.ndarray) -> np.ndarray:
        res = self.terms[0].rmatmat(U)
        for t in self.terms[1:]:
            res = res + t.rmatmat(U)
        return res

    def row_sums(self) -> np.ndarray:
        res = self.terms[0].row_sums()
        for t in self.terms[1:]:
            res = res + t.row_sums()
        return res

    def col_sums(self) -> np.ndarray:
        res = self.terms[0].col_sums()
        for t in self.terms[1:]:
            res = res + t.col_sums()
        return res

    def row_l1_bounds(self) -> np.ndarray:
        res = self.terms[0].row_l1_bounds()
        for t in self.terms[1:]:
            res = res + t.row_l1_bounds()
        return res

    def col_l1_bounds(self) -> np.ndarray:
        res = self.terms[0].col_l1_bounds()
        for t in self.terms[1:]:
            res = res + t.col_l1_bounds()
        return res

    def iter_terms(self) -> tuple[LowRankOffset | GroupOffset, ...]:
        return self.terms

    def shifted_col_means(self, c_ref: np.ndarray) -> np.ndarray:
        N, G = self.shape
        if N == 0 or G == 0:
            return np.zeros(G, dtype=np.float64)
        # Subtract `c_ref[j]` from whichever term has the largest column-mean magnitude on column `j`,
        # preventing `1e-7 - 1e9 + 1e9` cancellation when the large shift resides in `terms[1:]`!
        raw_means = np.stack([np.abs(t.col_sums() / float(N)) for t in self.terms], axis=0)
        owner = np.argmax(raw_means, axis=0)
        z_zero = np.zeros(G, dtype=np.float64)
        res = np.zeros(G, dtype=np.float64)
        for idx_t, t in enumerate(self.terms):
            m_mask = owner == idx_t
            if not np.any(m_mask):
                res = res + t.col_sums() / float(N)
            elif bool(np.all(m_mask)):
                res = res + t.shifted_col_means(c_ref)
            else:
                res = res + t.shifted_col_means(np.where(m_mask, c_ref, z_zero))
        return res

    def dense_block(self, r0: int, r1: int) -> np.ndarray:
        res = self.terms[0].dense_block(r0, r1)
        for t in self.terms[1:]:
            res = res + t.dense_block(r0, r1)
        return res

    @staticmethod
    def _pair_group_weights(a: GroupOffset, b: GroupOffset) -> np.ndarray:
        ba, bb = a.n_groups, b.n_groups
        if ba == 0 or bb == 0 or a.shape[0] == 0:
            return np.zeros((ba, bb), dtype=np.float64)
        valid = (a.group_id >= 0) & (b.group_id >= 0)
        if not np.any(valid):
            return np.zeros((ba, bb), dtype=np.float64)
        flat = a.group_id[valid].astype(np.int64) * bb + b.group_id[valid].astype(np.int64)
        w = None
        if a.row_scale is not None and b.row_scale is not None:
            w = (a.row_scale * b.row_scale)[valid]
        elif a.row_scale is not None:
            w = a.row_scale[valid]
        elif b.row_scale is not None:
            w = b.row_scale[valid]
        cnt = np.bincount(flat, weights=w, minlength=ba * bb)[: ba * bb]
        return cnt.astype(np.float64).reshape(ba, bb)

    def col_sumsq_and_cross(self, z_rmatmul_fn, z_group_sum_fn=None) -> tuple[np.ndarray, np.ndarray]:
        G = self.shape[1]
        o2 = np.zeros(G, dtype=np.float64)
        cross = np.zeros(G, dtype=np.float64)
        for idx_a, ta in enumerate(self.terms):
            o2_a, cr_a = ta.col_sumsq_and_cross(z_rmatmul_fn, z_group_sum_fn)
            o2 += o2_a
            cross += cr_a
            for tb in self.terms[idx_a + 1 :]:
                if isinstance(ta, LowRankOffset):
                    pair = (np.asarray(tb.rmatmat(ta.u), dtype=np.float64).reshape(G, ta.rank) * ta.v).sum(axis=1)
                elif isinstance(tb, LowRankOffset):
                    pair = (np.asarray(ta.rmatmat(tb.u), dtype=np.float64).reshape(G, tb.rank) * tb.v).sum(axis=1)
                else:
                    wab = self._pair_group_weights(ta, tb)
                    pair = ((wab @ tb.table) * ta.table).sum(axis=0)
                o2 += 2.0 * pair
        return o2, cross

    def row_sumsq_and_cross(self, z_matmul_fn) -> tuple[np.ndarray, np.ndarray]:
        N = self.shape[0]
        o2 = np.zeros(N, dtype=np.float64)
        cross = np.zeros(N, dtype=np.float64)
        for idx_a, ta in enumerate(self.terms):
            o2_a, cr_a = ta.row_sumsq_and_cross(z_matmul_fn)
            o2 += o2_a
            cross += cr_a
            for tb in self.terms[idx_a + 1 :]:
                if isinstance(ta, LowRankOffset):
                    pair = (np.asarray(tb.matmat(ta.v), dtype=np.float64).reshape(N, ta.rank) * ta.u).sum(axis=1)
                elif isinstance(tb, LowRankOffset):
                    pair = (np.asarray(ta.matmat(tb.v), dtype=np.float64).reshape(N, tb.rank) * tb.u).sum(axis=1)
                else:
                    valid = (ta.group_id >= 0) & (tb.group_id >= 0)
                    pair = np.zeros(N, dtype=np.float64)
                    if np.any(valid):
                        dots = ta.table @ tb.table.T
                        pair[valid] = dots[ta.group_id[valid], tb.group_id[valid]]
                        if ta.row_scale is not None:
                            pair *= ta.row_scale
                        if tb.row_scale is not None:
                            pair *= tb.row_scale
                o2 += 2.0 * pair
        return o2, cross

    @staticmethod
    def _centered_group_lowrank_col_cross(go: GroupOffset, lr: LowRankOffset, mu_go: np.ndarray) -> np.ndarray:
        N, G = go.shape
        u_c = _center_2pass(lr.u, axis=0)
        if lr.rank == 0 or not np.any(u_c) or go.n_groups == 0:
            return np.zeros(G, dtype=np.float64)
        valid = go.group_id >= 0
        if go.row_scale is None:
            go_c = GroupOffset(go.group_id, go.table - mu_go[None, :], None)
            pair = (np.asarray(go_c.rmatmat(u_c), dtype=np.float64).reshape(G, lr.rank) * lr.v).sum(axis=1)
        else:
            rs = np.asarray(go.row_scale, dtype=np.float64)
            cnt_b = go._bucket_weights(None)
            m_b = np.where(cnt_b > 0.0, go._bucket_weights(rs) / np.maximum(cnt_b, 1.0), 0.0)
            rs_dev = np.zeros(N, dtype=np.float64)
            if np.any(valid):
                rs_dev[valid] = rs[valid] - m_b[go.group_id[valid]]
            mean_tab_c = m_b[:, None] * go.table - mu_go[None, :]
            g1 = GroupOffset(go.group_id, mean_tab_c, None).rmatmat(u_c)
            g2 = GroupOffset(go.group_id, go.table, rs_dev).rmatmat(u_c)
            pair = (np.asarray(g1 + g2, dtype=np.float64).reshape(G, lr.rank) * lr.v).sum(axis=1)
        if not bool(np.all(valid)):
            pair = pair - mu_go * (lr.v @ u_c[~valid].sum(axis=0))
        return pair

    @classmethod
    def _centered_group_pair_col_cross(
        cls, ta: GroupOffset, tb: GroupOffset, mu_a: np.ndarray, mu_b: np.ndarray
    ) -> np.ndarray:
        N, G = ta.shape
        va = ta.group_id >= 0
        vb = tb.group_id >= 0
        if ta.row_scale is None:
            ma_c = ta.table - mu_a[None, :]
            dev_a = None
        else:
            rsa = np.asarray(ta.row_scale, dtype=np.float64)
            cnt_a = ta._bucket_weights(None)
            m_a = np.where(cnt_a > 0.0, ta._bucket_weights(rsa) / np.maximum(cnt_a, 1.0), 0.0)
            dev_a = np.zeros(N, dtype=np.float64)
            if np.any(va):
                dev_a[va] = rsa[va] - m_a[ta.group_id[va]]
            ma_c = m_a[:, None] * ta.table - mu_a[None, :]

        if tb.row_scale is None:
            mb_c = tb.table - mu_b[None, :]
            dev_b = None
        else:
            rsb = np.asarray(tb.row_scale, dtype=np.float64)
            cnt_b = tb._bucket_weights(None)
            m_b = np.where(cnt_b > 0.0, tb._bucket_weights(rsb) / np.maximum(cnt_b, 1.0), 0.0)
            dev_b = np.zeros(N, dtype=np.float64)
            if np.any(vb):
                dev_b[vb] = rsb[vb] - m_b[tb.group_id[vb]]
            mb_c = m_b[:, None] * tb.table - mu_b[None, :]

        if ta.n_groups > 0 and tb.n_groups > 0:
            w11 = cls._pair_group_weights(GroupOffset(ta.group_id, ma_c, None), GroupOffset(tb.group_id, mb_c, None))
            pair = ((w11 @ mb_c) * ma_c).sum(axis=0)
            if dev_a is not None:
                wd1 = cls._pair_group_weights(GroupOffset(ta.group_id, ta.table, dev_a), GroupOffset(tb.group_id, mb_c, None))
                pair = pair + ((wd1 @ mb_c) * ta.table).sum(axis=0)
            if dev_b is not None:
                w1d = cls._pair_group_weights(GroupOffset(ta.group_id, ma_c, None), GroupOffset(tb.group_id, tb.table, dev_b))
                pair = pair + ((w1d @ tb.table) * ma_c).sum(axis=0)
            if dev_a is not None and dev_b is not None:
                wdd = cls._pair_group_weights(GroupOffset(ta.group_id, ta.table, dev_a), GroupOffset(tb.group_id, tb.table, dev_b))
                pair = pair + ((wdd @ tb.table) * ta.table).sum(axis=0)
        else:
            pair = np.zeros(G, dtype=np.float64)

        if not bool(np.all(vb)) and ta.n_groups > 0:
            m_ab_inv = va & (~vb)
            if np.any(m_ab_inv):
                cnt_ai = np.bincount(ta.group_id[m_ab_inv], minlength=ta.n_groups)[: ta.n_groups].astype(np.float64)
                pair = pair - mu_b * (cnt_ai @ ma_c)
                if dev_a is not None:
                    w_ai = np.bincount(ta.group_id[m_ab_inv], weights=dev_a[m_ab_inv], minlength=ta.n_groups)[: ta.n_groups]
                    pair = pair - mu_b * (w_ai @ ta.table)
        if not bool(np.all(va)) and tb.n_groups > 0:
            m_ba_inv = (~va) & vb
            if np.any(m_ba_inv):
                cnt_bi = np.bincount(tb.group_id[m_ba_inv], minlength=tb.n_groups)[: tb.n_groups].astype(np.float64)
                pair = pair - mu_a * (cnt_bi @ mb_c)
                if dev_b is not None:
                    w_bi = np.bincount(tb.group_id[m_ba_inv], weights=dev_b[m_ba_inv], minlength=tb.n_groups)[: tb.n_groups]
                    pair = pair - mu_a * (w_bi @ tb.table)
        if not (bool(np.all(va)) and bool(np.all(vb))):
            n_both_inv = int(np.sum((~va) & (~vb)))
            if n_both_inv > 0:
                pair = pair + float(n_both_inv) * mu_a * mu_b
        return pair

    def centered_col_ss_and_cross(
        self, z_rmatmul_fn, z_group_sum_fn=None, z_col_sum: np.ndarray | None = None
    ) -> tuple[np.ndarray, np.ndarray]:
        N, G = self.shape
        if N <= 1 or G == 0:
            z = np.zeros(G, dtype=np.float64)
            return z, z
        do2 = np.zeros(G, dtype=np.float64)
        cross = np.zeros(G, dtype=np.float64)
        active_terms: list[LowRankOffset | GroupOffset] = []
        for t in self.terms:
            if isinstance(t, LowRankOffset) and t.is_constant_across_rows() is not None:
                continue
            active_terms.append(t)
        for idx_a, ta in enumerate(active_terms):
            o2_a, cr_a = ta.centered_col_ss_and_cross(z_rmatmul_fn, z_group_sum_fn, z_col_sum)
            do2 += o2_a
            cross += cr_a
            mu_a = ta.col_sums() / float(N)
            for tb in active_terms[idx_a + 1 :]:
                mu_b = tb.col_sums() / float(N)
                if isinstance(ta, LowRankOffset):
                    if isinstance(tb, LowRankOffset):
                        ua_c = _center_2pass(ta.u, axis=0)
                        ub_c = _center_2pass(tb.u, axis=0)
                        pair = ((tb.v @ (ub_c.T @ ua_c)) * ta.v).sum(axis=1)
                    else:
                        pair = self._centered_group_lowrank_col_cross(tb, ta, mu_b)
                elif isinstance(tb, LowRankOffset):
                    pair = self._centered_group_lowrank_col_cross(ta, tb, mu_a)
                else:
                    pair = self._centered_group_pair_col_cross(ta, tb, mu_a, mu_b)
                do2 += 2.0 * pair
        return do2, cross

    def centered_row_ss_and_cross(
        self, z_matmul_fn, z_row_sum: np.ndarray | None = None
    ) -> tuple[np.ndarray, np.ndarray]:
        N, G = self.shape
        if N == 0 or G <= 1:
            z = np.zeros(N, dtype=np.float64)
            return z, z
        do2 = np.zeros(N, dtype=np.float64)
        cross = np.zeros(N, dtype=np.float64)
        active_terms: list[LowRankOffset | GroupOffset] = []
        for t in self.terms:
            if isinstance(t, LowRankOffset) and np.all(t.v == t.v[0:1, :]):
                continue
            active_terms.append(t)
        for idx_a, ta in enumerate(active_terms):
            o2_a, cr_a = ta.centered_row_ss_and_cross(z_matmul_fn, z_row_sum)
            do2 += o2_a
            cross += cr_a
            for tb in active_terms[idx_a + 1 :]:
                ta_c = (
                    LowRankOffset(ta.u, ta.v - ta.v.mean(axis=0, keepdims=True))
                    if isinstance(ta, LowRankOffset)
                    else GroupOffset(ta.group_id, ta.table - ta.table.mean(axis=1, keepdims=True), ta.row_scale)
                )
                tb_c = (
                    LowRankOffset(tb.u, tb.v - tb.v.mean(axis=0, keepdims=True))
                    if isinstance(tb, LowRankOffset)
                    else GroupOffset(tb.group_id, tb.table - tb.table.mean(axis=1, keepdims=True), tb.row_scale)
                )
                if isinstance(ta_c, LowRankOffset):
                    pair = (np.asarray(tb_c.matmat(ta_c.v), dtype=np.float64).reshape(N, ta_c.rank) * ta_c.u).sum(axis=1)
                elif isinstance(tb_c, LowRankOffset):
                    pair = (np.asarray(ta_c.matmat(tb_c.v), dtype=np.float64).reshape(N, tb_c.rank) * tb_c.u).sum(axis=1)
                else:
                    valid = (ta_c.group_id >= 0) & (tb_c.group_id >= 0)
                    pair = np.zeros(N, dtype=np.float64)
                    if np.any(valid):
                        dots = ta_c.table @ tb_c.table.T
                        pair[valid] = dots[ta_c.group_id[valid], tb_c.group_id[valid]]
                        if ta_c.row_scale is not None:
                            pair *= ta_c.row_scale
                        if tb_c.row_scale is not None:
                            pair *= tb_c.row_scale
                do2 += 2.0 * pair
        return do2, cross

    def gram_terms(self, z_rmatmul_fn, z_group_sum_fn=None) -> np.ndarray:
        G = self.shape[1]
        gram = np.zeros((G, G), dtype=np.float64)
        for idx_a, ta in enumerate(self.terms):
            gram += ta.gram_terms(z_rmatmul_fn, z_group_sum_fn)
            for tb in self.terms[idx_a + 1 :]:
                if isinstance(ta, LowRankOffset):
                    ab = ta.v @ np.asarray(tb.rmatmat(ta.u), dtype=np.float64).reshape(G, ta.rank).T
                elif isinstance(tb, LowRankOffset):
                    ab = np.asarray(ta.rmatmat(tb.u), dtype=np.float64).reshape(G, tb.rank) @ tb.v.T
                else:
                    wab = self._pair_group_weights(ta, tb)
                    ab = ta.table.T @ (wab @ tb.table)
                gram += ab + ab.T
        return gram


OffsetTerm: TypeAlias = LowRankOffset | GroupOffset | CompositeOffset


def add_offsets(a: OffsetTerm | None, b: OffsetTerm | None) -> OffsetTerm | None:
    if a is None:
        return b
    if b is None:
        return a
    if isinstance(a, LowRankOffset) and isinstance(b, LowRankOffset):
        return a.merge_low_rank(b)
    if isinstance(a, GroupOffset) and isinstance(b, LowRankOffset):
        cvec = b.is_constant_across_rows()
        if cvec is not None:
            return a.add_col_vec(cvec)
        return CompositeOffset((a, b))
    if isinstance(a, LowRankOffset) and isinstance(b, GroupOffset):
        cvec = a.is_constant_across_rows()
        if cvec is not None:
            return b.add_col_vec(cvec)
        return CompositeOffset((a, b))
    terms_a = a.terms if isinstance(a, CompositeOffset) else (a,)
    terms_b = b.terms if isinstance(b, CompositeOffset) else (b,)
    return CompositeOffset(terms_a + terms_b)


# ---------------------------------------------------------------------------
# Canonicalized `TransformPipeline`
# ---------------------------------------------------------------------------


def _max_abs(v: RowVec) -> float:
    values = v.dict_vals if isinstance(v, DictVec) else v
    return float(np.max(np.abs(values), initial=0.0))


def _offset_bound(off: OffsetTerm) -> float:
    if isinstance(off, LowRankOffset):
        return _max_abs(off.u) * _max_abs(off.v) * off.rank
    if isinstance(off, GroupOffset):
        return _max_abs(off.table) * (1.0 if off.row_scale is None else _max_abs(off.row_scale))
    return sum(_offset_bound(t) for t in off.terms)


def _canonicalize_ops(
    ops: Sequence[NonzeroOp],
) -> tuple[tuple[NonzeroOp, ...], RowVec | None, np.ndarray | None]:
    """Keep floating arithmetic ordered and use the kernel's trailing scale slots."""
    folded: list[NonzeroOp] = []
    for op in ops:
        if op.code == OP_MUL and op.arg == 1.0:
            continue
        if folded:
            prev = folded[-1]
            if prev.code == OP_CLIP and op.code == OP_CLIP:
                lo = max(prev.arg, op.arg)
                hi = min(prev.arg2, op.arg2)
                if lo <= 0.0 <= hi:
                    folded[-1] = NonzeroOp(OP_CLIP, lo, hi)
                    continue
            elif prev.code == OP_INT_CAST and op.code == OP_INT_CAST and int(prev.arg) == 9 and int(op.arg) == 9:
                continue
        folded.append(op)

    # The kernel applies row then column scaling. Only peel off that exact suffix.
    cp = None
    if folded and folded[-1].code == OP_COLMUL:
        cp = folded.pop().vec
        assert isinstance(cp, np.ndarray)
    rp = folded.pop().vec if folded and folded[-1].code == OP_ROWMUL else None
    if len(folded) > M.MAX_OPS:
        raise ValueError(f"Transform pipeline exceeds maximum depth ({M.MAX_OPS} ops)")
    return tuple(folded), rp, cp


@dataclass(frozen=True)
class TransformPipeline:
    """Immutable canonicalized 2-layer transformation `Diag(r_post) * phi_core(X) * Diag(c_post) + offset`."""

    ops: tuple[NonzeroOp, ...] = ()
    r_post: RowVec | None = None
    c_post: np.ndarray | None = None
    offset: OffsetTerm | None = None
    dtype: np.dtype = np.dtype("uint32")

    def __post_init__(self) -> None:
        dt = validate_view_dtype(self.dtype)
        if self.offset is not None and dt != np.dtype("float64"):
            raise ValueError(
                f"Offset-bearing SSCMMatrix views require dtype=float64, got {dt}. "
                "Apply float32 or bool casts before adding an offset, or materialize a slice (.toarray().astype(...))."
            )
        object.__setattr__(self, "dtype", dt)
        if self.r_post is not None:
            object.__setattr__(self, "r_post", _make_row_vec(self.r_post))
        if self.c_post is not None:
            object.__setattr__(self, "c_post", _ro_f64(self.c_post))

    @property
    def is_identity(self) -> bool:
        """True if no transforms or offsets are present (raw integer counts exposed as numeric `dtype`)."""
        return (
            len(self.ops) == 0
            and self.r_post is None
            and self.c_post is None
            and self.offset is None
            and self.dtype != np.dtype("bool")
        )

    @property
    def is_raw(self) -> bool:
        return self.is_identity and self.dtype.kind in ("i", "u")

    @property
    def has_offset(self) -> bool:
        return self.offset is not None

    def guarantees_nonnegative(self) -> bool:
        """Return True when every evaluated entry is guaranteed finite and `>= 0.0` (so sums cannot cancel)."""
        if self.offset is not None:
            return False

        def _vec_nonneg(vec: RowVec | np.ndarray) -> bool | None:
            v = vec.dict_vals if isinstance(vec, DictVec) else np.asarray(vec, dtype=np.float64)
            if v.size == 0:
                return True
            if not bool(np.all(np.isfinite(v))):
                return None
            return bool(np.all(v >= 0.0))

        nonneg = True
        for op in self.ops:
            c = op.code
            if c == OP_MUL:
                a = float(op.arg)
                if not math.isfinite(a):
                    return False
                if a < 0.0:
                    nonneg = False
            elif c in (OP_ROWMUL, OP_COLMUL):
                assert op.vec is not None
                vn = _vec_nonneg(op.vec)
                if vn is None:
                    return False
                if not vn:
                    nonneg = False
            elif c in (OP_LOG1P, OP_SQRT):
                if not nonneg:
                    return False
            elif c == OP_POW:
                if not nonneg or not (math.isfinite(float(op.arg)) and float(op.arg) > 0.0):
                    return False
            elif c == OP_CLIP:
                clo, chi = float(op.arg), float(op.arg2)
                if not (math.isfinite(clo) and math.isfinite(chi)) or clo > chi:
                    return False
                if clo >= 0.0:
                    nonneg = True
            elif c in (OP_ABS, OP_BOOL):
                nonneg = True
            elif c == OP_GT:
                if op.vec is not None:
                    v_gt = op.vec.dict_vals if isinstance(op.vec, DictVec) else np.asarray(op.vec, dtype=np.float64)
                    if v_gt.size > 0 and not bool(np.all(np.isfinite(v_gt))):
                        return False
                elif not math.isfinite(float(op.arg)):
                    return False
                nonneg = True
            elif c == OP_INT_CAST:
                mode = int(op.arg)
                if mode in (2, 4, 6, 8):
                    nonneg = True
                elif mode != 9:
                    nonneg = False
            elif c in (OP_EXPM1, OP_ASINH, OP_SIGN, OP_FLOOR, OP_CEIL, OP_RINT, OP_TRUNC):
                pass
            else:
                return False

        if self.r_post is not None:
            rn = _vec_nonneg(self.r_post)
            if rn is None:
                return False
            if not rn:
                nonneg = False
        if self.c_post is not None:
            cn = _vec_nonneg(self.c_post)
            if cn is None:
                return False
            if not cn:
                nonneg = False
        return nonneg

    def guarantees_finite_values(self) -> bool:
        """Conservatively bound every intermediate via signed closed-interval propagation `[lo, hi]`."""
        def _mul_interval(lo_v: float, hi_v: float, s_lo: float, s_hi: float) -> tuple[float, float] | None:
            if not (math.isfinite(s_lo) and math.isfinite(s_hi)):
                return None
            cands = (lo_v * s_lo, lo_v * s_hi, hi_v * s_lo, hi_v * s_hi)
            if not all(math.isfinite(c) for c in cands):
                return None
            return min(cands), max(cands)

        def _vec_bounds(vec: RowVec | np.ndarray) -> tuple[float, float] | None:
            v = vec.dict_vals if isinstance(vec, DictVec) else np.asarray(vec, dtype=np.float64)
            if v.size == 0:
                return (0.0, 0.0)
            if not bool(np.all(np.isfinite(v))):
                return None
            return float(np.min(v)), float(np.max(v))

        lo, hi = 0.0, float(0xFFFFFFFF)
        for op in self.ops:
            if op.code == OP_MUL:
                a = float(op.arg)
                res = _mul_interval(lo, hi, a, a)
                if res is None:
                    return False
                lo, hi = res
            elif op.code in (OP_ROWMUL, OP_COLMUL):
                assert op.vec is not None
                vb = _vec_bounds(op.vec)
                if vb is None:
                    return False
                res = _mul_interval(lo, hi, vb[0], vb[1])
                if res is None:
                    return False
                lo, hi = res
            elif op.code == OP_LOG1P:
                if lo <= -1.0 or not math.isfinite(hi):
                    return False
                inv_b = (1.0 / math.log(2.0)) if op.arg == 2.0 else ((1.0 / math.log(10.0)) if op.arg == 10.0 else 1.0)
                lo, hi = math.log1p(lo) * inv_b, math.log1p(hi) * inv_b
            elif op.code == OP_EXPM1:
                return False
            elif op.code == OP_SQRT:
                if lo < 0.0:
                    return False
                lo, hi = math.sqrt(lo), math.sqrt(hi)
            elif op.code == OP_POW:
                p = float(op.arg)
                if not (math.isfinite(p) and p > 0.0) or lo < 0.0:
                    return False
                try:
                    lo, hi = (0.0 if lo == 0.0 else math.pow(lo, p)), (0.0 if hi == 0.0 else math.pow(hi, p))
                except OverflowError:
                    return False
            elif op.code == OP_ASINH:
                lo, hi = math.asinh(lo), math.asinh(hi)
            elif op.code == OP_ABS:
                if hi <= 0.0:
                    lo, hi = -hi, -lo
                elif lo < 0.0:
                    lo, hi = 0.0, max(-lo, hi)
            elif op.code == OP_CLIP:
                clo, chi = float(op.arg), float(op.arg2)
                if not (math.isfinite(clo) and math.isfinite(chi)) or clo > chi:
                    return False
                lo = min(max(lo, clo), chi)
                hi = min(max(hi, clo), chi)
            elif op.code == OP_GT:
                if op.vec is not None:
                    if _vec_bounds(op.vec) is None:
                        return False
                elif not math.isfinite(float(op.arg)):
                    return False
                lo, hi = 0.0, 1.0
            elif op.code == OP_BOOL:
                lo, hi = 0.0, 1.0
            elif op.code == OP_SIGN:
                lo = -1.0 if lo < 0.0 else (1.0 if lo > 0.0 else 0.0)
                hi = 1.0 if hi > 0.0 else (-1.0 if hi < 0.0 else 0.0)
            elif op.code == OP_FLOOR:
                lo, hi = float(math.floor(lo)), float(math.floor(hi))
            elif op.code == OP_CEIL:
                lo, hi = float(math.ceil(lo)), float(math.ceil(hi))
            elif op.code == OP_RINT:
                lo, hi = float(round(lo)), float(round(hi))
            elif op.code == OP_TRUNC:
                lo, hi = float(math.trunc(lo)), float(math.trunc(hi))
            elif op.code == OP_INT_CAST:
                mode = int(op.arg)
                int_bounds = {
                    1: (-128.0, 127.0),
                    2: (0.0, 255.0),
                    3: (-32768.0, 32767.0),
                    4: (0.0, 65535.0),
                    5: (-2147483648.0, 2147483647.0),
                    6: (0.0, 4294967295.0),
                    7: (float(-(2**63)), float(2**63)),
                    8: (0.0, float(2**64)),
                }
                if mode == 9:
                    f32_max = float(np.finfo(np.float32).max)
                    if max(abs(lo), abs(hi)) > f32_max:
                        return False
                elif mode in int_bounds:
                    lo, hi = int_bounds[mode]
                else:
                    return False
            else:
                return False
            if not (math.isfinite(lo) and math.isfinite(hi)):
                return False

        if self.r_post is not None:
            vb = _vec_bounds(self.r_post)
            if vb is None:
                return False
            res = _mul_interval(lo, hi, vb[0], vb[1])
            if res is None:
                return False
            lo, hi = res
        if self.c_post is not None:
            vb = _vec_bounds(self.c_post)
            if vb is None:
                return False
            res = _mul_interval(lo, hi, vb[0], vb[1])
            if res is None:
                return False
            lo, hi = res
        if self.offset is not None:
            ob = _offset_bound(self.offset)
            if not math.isfinite(ob):
                return False
            lo -= ob
            hi += ob
        if self.dtype == np.dtype("bool") or self.dtype.kind in ("i", "u"):
            return bool(math.isfinite(lo) and math.isfinite(hi))
        limit = float(np.finfo(np.float32 if self.dtype == np.dtype("float32") else np.float64).max)
        return bool(math.isfinite(lo) and math.isfinite(hi) and max(abs(lo), abs(hi)) <= limit)

    def in_matmul_band(self, out_dt: np.dtype, *, max_value: int = 0xFFFFFFFF) -> bool:
        """Return True when every Layer-1 / Layer-2 stage stays within the overflow/underflow-safe matmul exponent band."""
        is_f32 = np.dtype(out_dt) == np.dtype("float32")
        hi_band = 2.0**40 if is_f32 else 2.0**450
        lo_band = 2.0**-40 if is_f32 else 2.0**-450

        def _mul_interval(lo_v: float, hi_v: float, s_lo: float, s_hi: float) -> tuple[float, float] | None:
            if not (math.isfinite(s_lo) and math.isfinite(s_hi)):
                return None
            cands = (lo_v * s_lo, lo_v * s_hi, hi_v * s_lo, hi_v * s_hi)
            if not all(math.isfinite(c) for c in cands):
                return None
            return min(cands), max(cands)

        def _vec_band_bounds(vec: RowVec | np.ndarray) -> tuple[float, float] | None:
            v = vec.dict_vals if isinstance(vec, DictVec) else np.asarray(vec, dtype=np.float64)
            if v.size == 0:
                return (0.0, 0.0)
            if not bool(np.all(np.isfinite(v))):
                return None
            av = np.abs(v)
            if bool(np.any((av > hi_band) | ((av != 0.0) & (av < lo_band)))):
                return None
            return float(np.min(v)), float(np.max(v))

        lo, hi = 0.0, float(max(0, int(max_value)))
        if hi > hi_band:
            return False
        for op in self.ops:
            if op.code == OP_MUL:
                a = float(op.arg)
                if not math.isfinite(a) or abs(a) > hi_band or (a != 0.0 and abs(a) < lo_band):
                    return False
                res = _mul_interval(lo, hi, a, a)
                if res is None:
                    return False
                lo, hi = res
            elif op.code in (OP_ROWMUL, OP_COLMUL):
                assert op.vec is not None
                vb = _vec_band_bounds(op.vec)
                if vb is None:
                    return False
                res = _mul_interval(lo, hi, vb[0], vb[1])
                if res is None:
                    return False
                lo, hi = res
            elif op.code == OP_LOG1P:
                if lo <= -1.0 or not math.isfinite(hi):
                    return False
                inv_b = (1.0 / math.log(2.0)) if op.arg == 2.0 else ((1.0 / math.log(10.0)) if op.arg == 10.0 else 1.0)
                lo, hi = math.log1p(lo) * inv_b, math.log1p(hi) * inv_b
            elif op.code == OP_EXPM1:
                if op.arg not in (0.0, 2.0, 10.0):
                    return False
                scale_e = math.log(2.0) if op.arg == 2.0 else (math.log(10.0) if op.arg == 10.0 else 1.0)
                s_lo = lo * scale_e
                s_hi = hi * scale_e
                max_exp = 25.0 if is_f32 else 300.0
                if not (math.isfinite(s_lo) and math.isfinite(s_hi)) or s_lo < -700.0 or s_hi > max_exp:
                    return False
                lo = math.expm1(s_lo) * (1.0 - 1e-12) - 1e-15
                hi = math.expm1(s_hi) * (1.0 + 1e-12) + 1e-15
            elif op.code == OP_SQRT:
                if lo < 0.0:
                    return False
                lo, hi = math.sqrt(lo), math.sqrt(hi)
            elif op.code == OP_POW:
                p = float(op.arg)
                if not (math.isfinite(p) and p > 0.0) or lo < 0.0:
                    return False
                try:
                    lo, hi = (0.0 if lo == 0.0 else math.pow(lo, p)), (0.0 if hi == 0.0 else math.pow(hi, p))
                except OverflowError:
                    return False
            elif op.code == OP_ASINH:
                lo, hi = math.asinh(lo), math.asinh(hi)
            elif op.code == OP_ABS:
                if hi <= 0.0:
                    lo, hi = -hi, -lo
                elif lo < 0.0:
                    lo, hi = 0.0, max(-lo, hi)
            elif op.code == OP_CLIP:
                clo, chi = float(op.arg), float(op.arg2)
                if not (math.isfinite(clo) and math.isfinite(chi)) or clo > chi:
                    return False
                lo = min(max(lo, clo), chi)
                hi = min(max(hi, clo), chi)
            elif op.code == OP_GT:
                if op.vec is not None:
                    v_gt = op.vec.dict_vals if isinstance(op.vec, DictVec) else np.asarray(op.vec, dtype=np.float64)
                    if v_gt.size > 0 and not bool(np.all(np.isfinite(v_gt))):
                        return False
                elif not math.isfinite(float(op.arg)):
                    return False
                lo, hi = 0.0, 1.0
            elif op.code == OP_BOOL:
                lo, hi = 0.0, 1.0
            elif op.code == OP_SIGN:
                lo = -1.0 if lo < 0.0 else (1.0 if lo > 0.0 else 0.0)
                hi = 1.0 if hi > 0.0 else (-1.0 if hi < 0.0 else 0.0)
            elif op.code == OP_FLOOR:
                lo, hi = float(math.floor(lo)), float(math.floor(hi))
            elif op.code == OP_CEIL:
                lo, hi = float(math.ceil(lo)), float(math.ceil(hi))
            elif op.code == OP_RINT:
                lo, hi = float(round(lo)), float(round(hi))
            elif op.code == OP_TRUNC:
                lo, hi = float(math.trunc(lo)), float(math.trunc(hi))
            elif op.code == OP_INT_CAST:
                mode = int(op.arg)
                if mode == 9:
                    if max(abs(lo), abs(hi)) > hi_band:
                        return False
                else:
                    return False
            else:
                return False
            if not (math.isfinite(lo) and math.isfinite(hi)) or max(abs(lo), abs(hi)) > hi_band:
                return False

        if self.r_post is not None:
            vb = _vec_band_bounds(self.r_post)
            if vb is None:
                return False
            res = _mul_interval(lo, hi, vb[0], vb[1])
            if res is None:
                return False
            lo, hi = res
            if max(abs(lo), abs(hi)) > hi_band:
                return False
        if self.c_post is not None:
            vb = _vec_band_bounds(self.c_post)
            if vb is None:
                return False
            res = _mul_interval(lo, hi, vb[0], vb[1])
            if res is None:
                return False
            lo, hi = res
            if max(abs(lo), abs(hi)) > hi_band:
                return False
        if self.offset is not None:
            for term in self.offset.iter_terms():
                if isinstance(term, LowRankOffset):
                    if _vec_band_bounds(term.u) is None or _vec_band_bounds(term.v) is None:
                        return False
                else:
                    if _vec_band_bounds(term.table) is None or (
                        term.row_scale is not None and _vec_band_bounds(term.row_scale) is None
                    ):
                        return False
            ob = _offset_bound(self.offset)
            if not math.isfinite(ob) or ob > hi_band:
                return False
            lo -= ob
            hi += ob
        return bool(math.isfinite(lo) and math.isfinite(hi) and max(abs(lo), abs(hi)) <= hi_band)

    def effective_eval_mode(self, max_value: int = 0) -> int:
        vt = vt_for_dtype(self.dtype)
        if self.offset is not None and vt == M.VT_F32:
            vt = M.VT_F64
        if (
            len(self.ops) == 0
            and self.r_post is None
            and self.c_post is None
            and vt == M.VT_F32
            and max_value <= 16_777_216
        ):
            vt = M.VT_F64
        if len(self.ops) == 0 and self.r_post is None and self.c_post is None and vt not in (M.VT_BOOL, M.VT_F32):
            return M.EVAL_RAW
        for op in self.ops:
            if op.code == OP_COLMUL:
                return M.EVAL_INLINE
        return M.EVAL_LUT

    @property
    def eval_mode(self) -> int:
        return self.effective_eval_mode(max_value=1 << 30)

    @property
    def eval_mode_name(self) -> str:
        return EVAL_MODE_NAMES[self.eval_mode]

    @property
    def is_view(self) -> bool:
        return (
            any(op.is_view for op in self.ops)
            or _is_vec_view(self.r_post)
            or (self.c_post is not None and _is_ndarray_slice_view(self.c_post))
            or (self.offset is not None and self.offset.is_view)
        )

    def compact(self) -> TransformPipeline:
        """Physically compact any view-backed `DictVec`s, array slices, or `GroupOffset` tables."""
        ops_c = tuple(op.compact() for op in self.ops)
        rp_c = None if self.r_post is None else _compact_row_vec(self.r_post)
        cp_c = None if self.c_post is None else _compact_col_vec(self.c_post)
        off_c = None if self.offset is None else self.offset.compact()
        if (
            all(oc is o for oc, o in zip(ops_c, self.ops, strict=True))
            and rp_c is self.r_post
            and cp_c is self.c_post
            and off_c is self.offset
        ):
            return self
        return TransformPipeline(ops_c, rp_c, cp_c, off_c, self.dtype)

    def _materialize_quantization(self, *, max_value: int | None = None) -> TransformPipeline:
        """Bake `bool` (`!= 0`) or `float32` binary32 rounding into `ops` when subsequent ops follow."""
        if self.offset is not None:
            return self
        if self.dtype == np.dtype("bool"):
            if (
                len(self.ops) > 0
                and self.ops[-1].code in (OP_GT, OP_BOOL)
                and self.r_post is None
                and self.c_post is None
            ):
                return self
            # A transformed value may be negative or NaN. Both cast to True.
            raw = not self.ops and self.r_post is None and self.c_post is None
            op_b = NonzeroOp(OP_GT, 0.0) if raw else NonzeroOp(OP_BOOL)
            return self._append_nonzero_op_raw(op_b, self.dtype)
        if self.dtype == np.dtype("float32"):
            if (
                len(self.ops) == 0
                and self.r_post is None
                and self.c_post is None
                and max_value is not None
                and int(max_value) <= 16_777_216
            ):
                return self
            if (
                len(self.ops) > 0
                and self.r_post is None
                and self.c_post is None
                and (
                    (self.ops[-1].code == OP_INT_CAST and self.ops[-1].arg == 9.0)
                    or self.ops[-1].code in (OP_GT, OP_BOOL, OP_SIGN)
                )
            ):
                return self
            return self._append_nonzero_op_raw(NonzeroOp(OP_INT_CAST, 9.0), self.dtype)
        return self

    def layer1_f64_pipeline(self, *, max_value: int | None = None) -> TransformPipeline:
        """Return the `float64` Layer-1 pipeline (`offset=None`), preserving any Layer-1 `float32`/`bool` quantization."""
        if self.offset is not None:
            return TransformPipeline(self.ops, self.r_post, self.c_post, None, np.dtype("float64"))
        return self._materialize_quantization(max_value=max_value).with_dtype(
            np.dtype("float64"), max_value=max_value
        )

    def with_dtype(self, dtype, *, max_value: int | None = None) -> TransformPipeline:
        target = validate_view_dtype(dtype)
        if target == self.dtype:
            return self
        if target == np.dtype("uint32"):
            if self.is_raw:
                return self
            raise ValueError(
                "Cannot lazily cast a transformed or non-raw SSCMMatrix view to uint32; raw uint32 views represent "
                "untransformed stored counts. Materialize a slice (.toarray() or .tocsr()) to cast values to integers."
            )
        if self.offset is not None and target != np.dtype("float64"):
            raise ValueError(
                f"Cannot lazily cast an SSCMMatrix with a non-zero additive offset to {target}; "
                "offset-bearing views require float64 so factored linear algebra matches entrywise values. "
                "Cast Layer 1 before adding an offset, or materialize a slice (.toarray().astype(...))."
            )
        if target == np.dtype("bool") and self.offset is None:
            base_b = self._materialize_quantization(max_value=max_value)
            if _pipe_guarantees_strictly_nonzero(base_b):
                return TransformPipeline((NonzeroOp(OP_GT, 0.0),), None, None, None, np.dtype("bool"))
            res_b = TransformPipeline(base_b.ops, base_b.r_post, base_b.c_post, None, np.dtype("bool"))
            return res_b._materialize_quantization(max_value=max_value)
        if target == np.dtype("float32"):
            base_f32 = self._materialize_quantization(max_value=max_value) if self.dtype == np.dtype("bool") else self
            return TransformPipeline(base_f32.ops, base_f32.r_post, base_f32.c_post, base_f32.offset, target)
        base = self._materialize_quantization(max_value=max_value)
        return TransformPipeline(base.ops, base.r_post, base.c_post, base.offset, target)

    def slice_pipeline(
        self, row_idx: np.ndarray | slice | None, col_idx: np.ndarray | slice | None, *, trusted: bool = False
    ) -> TransformPipeline:
        ops_s = tuple(op.slice_op(row_idx, col_idx, trusted=trusted) for op in self.ops)
        rp_s = (
            self.r_post
            if (self.r_post is None or row_idx is None)
            else _slice_row_vec(self.r_post, row_idx, trusted=trusted)
        )
        cp_s = self.c_post if (self.c_post is None or col_idx is None) else _ro_f64(self.c_post[col_idx])
        off_s = (
            None
            if self.offset is None
            else (
                self.offset.slice(row_idx, col_idx, trusted=trusted)
                if isinstance(self.offset, GroupOffset | CompositeOffset)
                else self.offset.slice(row_idx, col_idx)
            )
        )
        return TransformPipeline(ops_s, rp_s, cp_s, off_s, self.dtype)

    def _append_ordered(
        self, op: NonzeroOp, out_dtype: np.dtype, offset: OffsetTerm | None = None
    ) -> TransformPipeline:
        seq = list(self.ops)
        if self.r_post is not None:
            seq.append(NonzeroOp(OP_ROWMUL, vec=self.r_post))
        if self.c_post is not None:
            seq.append(NonzeroOp(OP_COLMUL, vec=self.c_post))
        seq.append(op)
        ops, rp, cp = _canonicalize_ops(seq)
        return TransformPipeline(ops, rp, cp, offset, out_dtype)

    def scale_scalar(self, alpha: float, out_dtype: np.dtype, *, max_value: int | None = None) -> TransformPipeline:
        base = self._materialize_quantization(max_value=max_value)
        off = None if base.offset is None else base.offset.scale_scalar(alpha)
        return base._append_ordered(NonzeroOp(OP_MUL, float(alpha)), out_dtype, off)

    def scale_rows(self, r: RowVec, out_dtype: np.dtype, *, max_value: int | None = None) -> TransformPipeline:
        base = self._materialize_quantization(max_value=max_value)
        rv = r if isinstance(r, DictVec) else _make_row_vec(np.asarray(r, dtype=np.float64).reshape(-1))
        off = None if base.offset is None else base.offset.scale_rows(rv)
        return base._append_ordered(NonzeroOp(OP_ROWMUL, vec=rv), out_dtype, off)

    def scale_cols(self, c: np.ndarray, out_dtype: np.dtype, *, max_value: int | None = None) -> TransformPipeline:
        base = self._materialize_quantization(max_value=max_value)
        cv = _ro_f64(np.asarray(c, dtype=np.float64).reshape(-1))
        off = None if base.offset is None else base.offset.scale_cols(cv)
        return base._append_ordered(NonzeroOp(OP_COLMUL, vec=cv), out_dtype, off)

    def _append_nonzero_op_raw(self, op: NonzeroOp, out_dtype: np.dtype) -> TransformPipeline:
        if self.offset is not None:
            name = OP_NAMES.get(op.code, str(op.code))
            raise ValueError(
                f"Cannot apply zero-preserving op {name!r} lazily after a non-zero additive offset has made "
                f"background zeros non-zero. Apply nonlinear transforms before subtracting offsets, or decode a slice."
            )

        return self._append_ordered(op, out_dtype)

    def append_nonzero_op(
        self, op: NonzeroOp, out_dtype: np.dtype, *, max_value: int | None = None
    ) -> TransformPipeline:
        """Append a zero-preserving operation after all existing scales."""
        base = self._materialize_quantization(max_value=max_value)
        res = base._append_nonzero_op_raw(op, out_dtype)
        return res._materialize_quantization(max_value=max_value) if res.dtype == np.dtype("bool") else res

    def add_offset_term(
        self, term: OffsetTerm, out_dtype: np.dtype = np.dtype("float64"), *, max_value: int | None = None
    ) -> TransformPipeline:
        out_dt = validate_view_dtype(out_dtype)
        if out_dt != np.dtype("float64"):
            raise ValueError(
                f"Offset-bearing SSCMMatrix views require dtype=float64, got {out_dt}. "
                "Cast Layer 1 before adding an offset, or materialize a slice (.toarray().astype(...))."
            )
        base = self._materialize_quantization(max_value=max_value)
        return TransformPipeline(base.ops, base.r_post, base.c_post, add_offsets(base.offset, term), np.dtype("float64"))

    def build_core_view(
        self,
        core_store,
        n_out_rows: int,
        n_out_cols: int,
        row_idx: np.ndarray | None = None,
        col_idx: np.ndarray | None = None,
        *,
        force_f64: bool = False,
        max_value: int | None = None,
    ):
        """Construct a `sscm._lib.CoreView` for Layer 1 (`Diag(r_post) * phi_core(X) * Diag(c_post)`)."""
        vt = vt_for_dtype(self.dtype)
        if (force_f64 or self.offset is not None) and vt == M.VT_F32:
            vt = M.VT_F64
        nops = len(self.ops)
        if (
            nops == 0
            and self.r_post is None
            and self.c_post is None
            and vt == M.VT_F32
            and (int(core_store.info()["max_value"]) if max_value is None else int(max_value)) <= 16_777_216
        ):
            vt = M.VT_F64
        if nops == 0:
            op_codes = None
            op_args = None
            op_args2 = None
            op_vecs: tuple[Any, ...] | None = None
        else:
            op_codes = np.array([op.code for op in self.ops], dtype=np.int32)
            op_args = np.array([op.arg for op in self.ops], dtype=np.float64)
            op_args2 = np.array([op.arg2 for op in self.ops], dtype=np.float64)
            op_vecs = tuple(op.vec._c_tuple() if isinstance(op.vec, DictVec) else op.vec for op in self.ops)
        rp_arg = self.r_post._c_tuple() if isinstance(self.r_post, DictVec) else self.r_post
        return M.CoreView(
            core_store,
            int(n_out_rows),
            int(n_out_cols),
            row_idx,
            col_idx,
            int(vt),
            op_codes,
            op_args,
            op_args2,
            op_vecs,
            rp_arg,
            self.c_post,
        )

    def format_formula(self) -> str:
        """Render a concise, domain-agnostic, human-readable mathematical expression `f(X)`."""
        expr = "X"
        for op in self.ops:
            c = op.code
            if c == OP_ROWMUL:
                expr = f"({expr} * r[:, None])" if " " in expr else f"{expr} * r[:, None]"
            elif c == OP_COLMUL:
                expr = f"({expr} * c[None, :])" if " " in expr else f"{expr} * c[None, :]"
            elif c == OP_MUL:
                expr = f"({expr} * {op.arg:g})" if " " in expr else f"{expr} * {op.arg:g}"
            elif c == OP_LOG1P:
                fn = "log2(1 + " if op.arg == 2.0 else ("log10(1 + " if op.arg == 10.0 else "log1p(")
                expr = f"{fn}{expr})"
            elif c == OP_EXPM1:
                fn = "exp2m1(" if op.arg == 2.0 else ("exp10m1(" if op.arg == 10.0 else "expm1(")
                expr = f"{fn}{expr})"
            elif c == OP_SQRT:
                expr = f"sqrt({expr})"
            elif c == OP_ASINH:
                expr = f"arcsinh({expr})"
            elif c == OP_POW:
                expr = f"({expr})**{op.arg:g}" if " " in expr else f"{expr}**{op.arg:g}"
            elif c == OP_CLIP:
                expr = f"clip({expr}, {op.arg:g}, {op.arg2:g})"
            elif c == OP_GT:
                rhs = "t[:, None]" if op.vec is not None else f"{op.arg:g}"
                expr = f"({expr} > {rhs})"
            else:
                name = OP_NAMES.get(c, "op")
                expr = f"{name}({expr})"
        if self.r_post is not None:
            expr = f"({expr}) * r[:, None]" if "+" in expr else f"{expr} * r[:, None]"
        if self.c_post is not None:
            expr = f"({expr}) * c[None, :]" if "+" in expr else f"{expr} * c[None, :]"
        if self.offset is not None:
            if isinstance(self.offset, GroupOffset):
                expr = f"{expr} + offset[group]"
            elif isinstance(self.offset, LowRankOffset):
                if self.offset.is_constant_across_rows() is not None:
                    expr = f"{expr} + offset[None, :]"
                elif self.offset.rank == 1 and np.all(self.offset.v == 1.0):
                    expr = f"{expr} + offset[:, None]"
                else:
                    expr = f"{expr} + U @ V.T (rank={self.offset.rank})"
            else:
                expr = f"{expr} + offset"
        return expr


# ---------------------------------------------------------------------------
# Multi-Section `vstack` Pipeline Coalescer (§3.3.3)
# ---------------------------------------------------------------------------


def _core_coalesce_key(p: TransformPipeline) -> tuple:
    """Signature for coalescing row-stacked `TransformPipeline`s that share `phi_core` and `c_post`."""
    op_sig = []
    for op in p.ops:
        if op.code == OP_ROWMUL:
            op_sig.append(("rowmul",))
        elif op.code == OP_GT and op.vec is not None:
            op_sig.append(("gt_vec",))
        elif op.code == OP_COLMUL:
            assert op.vec is not None
            op_sig.append(("colmul", bytes(memoryview(op.vec))))
        else:
            op_sig.append((op.code, float(op.arg), float(op.arg2)))
    cp_bytes = None if p.c_post is None else bytes(memoryview(p.c_post))
    return (tuple(op_sig), cp_bytes)


def _merge_section_offsets(
    offsets: Sequence[OffsetTerm | None],
    row_counts: Sequence[int],
    n_cols: int,
) -> OffsetTerm | None:
    """Merge per-section offsets across stacked row blocks `[n_0, n_1, ...]` into one compact `OffsetTerm`."""
    if all(o is None for o in offsets):
        return None

    total_rows = sum(row_counts)
    # Check if every non-None offset is either constant-across-rows `LowRankOffset` or `GroupOffset` -> 1 `GroupOffset`!
    can_group = True
    for o in offsets:
        if o is None or isinstance(o, GroupOffset):
            continue
        if isinstance(o, LowRankOffset) and o.is_constant_across_rows() is not None:
            continue
        can_group = False
        break

    if can_group:
        gid_out = np.full(total_rows, -1, dtype=np.int32)
        has_rs = any(isinstance(o, GroupOffset) and o.row_scale is not None for o in offsets)
        rs_out = np.ones(total_rows, dtype=np.float64) if has_rs else None
        table_rows: list[np.ndarray] = []
        row_dedup: dict[bytes, int] = {}

        def _intern_vec(v: np.ndarray) -> int:
            vc = np.ascontiguousarray(v, dtype=np.float64)
            key = bytes(memoryview(vc))
            idx = row_dedup.get(key)
            if idx is None:
                idx = len(table_rows)
                row_dedup[key] = idx
                table_rows.append(vc)
            return idx

        cur = 0
        for o, nr in zip(offsets, row_counts, strict=True):
            if nr == 0 or o is None:
                cur += nr
                continue
            if isinstance(o, LowRankOffset):
                cvec = o.is_constant_across_rows()
                assert cvec is not None
                b_idx = _intern_vec(cvec)
                gid_out[cur : cur + nr] = b_idx
            elif isinstance(o, GroupOffset):
                remap = np.array([_intern_vec(o.table[b]) for b in range(o.n_groups)], dtype=np.int32)
                valid = o.group_id >= 0
                sub_gid = np.full(nr, -1, dtype=np.int32)
                if len(remap) > 0 and np.any(valid):
                    sub_gid[valid] = remap[o.group_id[valid]]
                gid_out[cur : cur + nr] = sub_gid
                if rs_out is not None and o.row_scale is not None:
                    rs_out[cur : cur + nr] = np.asarray(o.row_scale, dtype=np.float64)
            cur += nr

        if not table_rows:
            return None
        tab = np.vstack([r.reshape(1, n_cols) for r in table_rows])
        return GroupOffset(gid_out, tab, rs_out)

    # General fallback: stack LowRankOffsets into a single LowRankOffset when all are LowRankOffset or None
    if all(o is None or isinstance(o, LowRankOffset) for o in offsets):
        # Gather unique `v` columns or block-stack
        total_rank = sum(o.rank for o in offsets if isinstance(o, LowRankOffset))
        u_all = np.zeros((total_rows, total_rank), dtype=np.float64)
        v_parts = []
        r_cur = 0
        k_cur = 0
        for o, nr in zip(offsets, row_counts, strict=True):
            if isinstance(o, LowRankOffset) and o.rank > 0:
                u_all[r_cur : r_cur + nr, k_cur : k_cur + o.rank] = o.u
                v_parts.append(o.v)
                k_cur += o.rank
            r_cur += nr
        v_all = np.hstack(v_parts) if v_parts else np.zeros((n_cols, 0), dtype=np.float64)
        return LowRankOffset(u_all, v_all)

    # Mixed GroupOffset + general LowRankOffset / CompositeOffset across sections:
    # Decompose each section into its list of GroupOffsets and a single combined LowRankOffset,
    # merge each GroupOffset slot + the LowRankOffset slot across sections, and sum all terms.
    sec_groups: list[list[OffsetTerm]] = []
    lr_part: list[OffsetTerm | None] = []
    for o in offsets:
        if o is None:
            sec_groups.append([])
            lr_part.append(None)
        elif isinstance(o, GroupOffset):
            sec_groups.append([o])
            lr_part.append(None)
        elif isinstance(o, LowRankOffset):
            if o.is_constant_across_rows() is not None:
                sec_groups.append([o])
                lr_part.append(None)
            else:
                sec_groups.append([])
                lr_part.append(o)
        else:
            g_sub: list[OffsetTerm] = []
            l_acc: OffsetTerm | None = None
            for t in o.terms:
                if isinstance(t, GroupOffset) or (isinstance(t, LowRankOffset) and t.is_constant_across_rows() is not None):
                    g_sub.append(t)
                else:
                    l_acc = add_offsets(l_acc, t)
            sec_groups.append(g_sub)
            lr_part.append(l_acc)

    max_g = max((len(gs) for gs in sec_groups), default=0)
    merged_acc: OffsetTerm | None = None
    for j in range(max_g):
        slot_j: list[OffsetTerm | None] = [gs[j] if j < len(gs) else None for gs in sec_groups]
        merged_acc = add_offsets(merged_acc, _merge_section_offsets(slot_j, row_counts, n_cols))
    merged_acc = add_offsets(merged_acc, _merge_section_offsets(lr_part, row_counts, n_cols))
    return merged_acc


def coalesce_stacked_pipelines(
    pipelines: Sequence[TransformPipeline],
    row_counts: Sequence[int],
    n_cols: int,
    out_dtype: np.dtype,
    *,
    max_values: Sequence[int] | None = None,
) -> tuple[tuple[TransformPipeline, ...], np.ndarray | None, tuple[np.ndarray, ...] | None]:
    """Coalesce `K` stacked section pipelines into `P <= K` unique `phi_core` pipelines.

    Returns
    -------
    unique_pipelines : tuple[TransformPipeline, ...]
        If `len == 1`, all sections share one unified `TransformPipeline` (`pipe_of_row` is `None`).
        If `len > 1`, each entry `p` is the unified `TransformPipeline` for rows `formula_rows[p]`.
    pipe_of_row : int32[N_total] | None
        Per-row pipeline index `0 .. P-1` when `P > 1`, else `None`.
    formula_rows : tuple[int64[n_p], ...] | None
        Cached sorted row index arrays per unique formula when `P > 1`, else `None`.
    """
    out_dt = validate_view_dtype(out_dtype)
    if out_dt == np.dtype("uint32") and any(not p.is_raw for p in pipelines):
        raise ValueError(
            "Cannot stack transformed or non-raw SSCMMatrix views with dtype=uint32; use float64 or float32."
        )
    if out_dt != np.dtype("float64") and any(p.offset is not None for p in pipelines):
        raise ValueError(
            f"Cannot stack offset-bearing SSCMMatrix views with dtype={out_dt}; offset-bearing views require float64."
        )
    if out_dt == np.dtype("uint32"):
        pipelines = list(pipelines)
    else:
        pipelines = [
            p
            if (p.dtype == out_dt and out_dt == np.dtype("float32"))
            else p._materialize_quantization(max_value=(None if max_values is None else int(max_values[i])))
            for i, p in enumerate(pipelines)
        ]
    keys = [_core_coalesce_key(p) for p in pipelines]
    unique_keys: dict[tuple, int] = {}
    sec_pipe_id: list[int] = []
    for k in keys:
        pid = unique_keys.get(k)
        if pid is None:
            pid = len(unique_keys)
            unique_keys[k] = pid
        sec_pipe_id.append(pid)

    P = len(unique_keys)
    total_rows = sum(row_counts)

    def _build_group_pipeline(sec_indices: list[int]) -> TransformPipeline:
        sub_pipes = [pipelines[i] for i in sec_indices]
        sub_counts = [row_counts[i] for i in sec_indices]
        p0 = sub_pipes[0]
        nops = len(p0.ops)
        merged_ops: list[NonzeroOp] = []
        for op_idx in range(nops):
            op0 = p0.ops[op_idx]
            if op0.code == OP_ROWMUL or (op0.code == OP_GT and op0.vec is not None):
                vecs = [np.asarray(sp.ops[op_idx].vec, dtype=np.float64) for sp in sub_pipes if sp.ops[op_idx].vec is not None]
                cat_vec = np.concatenate(vecs) if any(len(v) > 0 for v in vecs) else np.zeros(0, dtype=np.float64)
                merged_ops.append(NonzeroOp(op0.code, op0.arg, op0.arg2, _make_row_vec(cat_vec)))
            else:
                merged_ops.append(op0)

        if any(sp.r_post is not None for sp in sub_pipes):
            rp_parts = [
                np.asarray(sp.r_post, dtype=np.float64) if sp.r_post is not None else np.ones(nr, dtype=np.float64)
                for sp, nr in zip(sub_pipes, sub_counts, strict=True)
            ]
            rp_merged: RowVec | None = (
                _make_row_vec(np.concatenate(rp_parts)) if sum(sub_counts) > 0 else _ro_f64(np.zeros(0))
            )
        else:
            rp_merged = None

        off_merged = _merge_section_offsets([sp.offset for sp in sub_pipes], sub_counts, n_cols)
        res_p = TransformPipeline(tuple(merged_ops), rp_merged, p0.c_post, off_merged, out_dt)
        return res_p._materialize_quantization() if out_dt == np.dtype("bool") else res_p

    if P == 1:
        unified = _build_group_pipeline(list(range(len(pipelines))))
        return (unified,), None, None

    # Multiple genuinely distinct nonlinear `phi_core` formulas: group non-contiguous sections!
    pipe_of_row = np.empty(total_rows, dtype=np.int32)
    sec_rows: list[np.ndarray] = []
    cur = 0
    for pid, nr in zip(sec_pipe_id, row_counts, strict=True):
        pipe_of_row[cur : cur + nr] = pid
        sec_rows.append(np.arange(cur, cur + nr, dtype=np.int64))
        cur += nr
    pipe_of_row.setflags(write=False)

    built_pipes: list[TransformPipeline] = []
    formula_rows: list[np.ndarray] = []
    for pid in range(P):
        secs = [i for i, s_pid in enumerate(sec_pipe_id) if s_pid == pid]
        built_pipes.append(_build_group_pipeline(secs))
        f_rows = np.concatenate([sec_rows[i] for i in secs]) if secs else np.zeros(0, dtype=np.int64)
        f_rows.setflags(write=False)
        formula_rows.append(f_rows)

    return tuple(built_pipes), pipe_of_row, tuple(formula_rows)
