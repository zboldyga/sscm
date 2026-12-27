"""Fused reductions, moments, grouped statistics, and top-N mixin (`SSCMStatsMixin`)."""

from __future__ import annotations

from collections.abc import Sequence
import math
from typing import Any

import numpy as np

from ._lib import M
from ._threads import get_num_threads
from ._transforms import CompositeOffset, GroupOffset, LowRankOffset, OffsetTerm, TransformPipeline

_UINT64_MAX = (1 << 64) - 1


def _checked_scalar_int(val: int | np.integer, dt_i: np.dtype):
    if dt_i == np.dtype("bool"):
        return np.bool_(bool(val))
    iv = int(val)
    info = np.iinfo(dt_i)
    lo = int(info.min)
    hi = min(int(info.max), _UINT64_MAX) if dt_i == np.dtype("uint64") else int(info.max)
    if iv < lo or iv > hi:
        raise OverflowError(f"Sum {iv} is out of range for requested integer dtype {dt_i}")
    return dt_i.type(iv)


def _checked_array_int(arr: np.ndarray, dt_i: np.dtype) -> np.ndarray:
    if dt_i == np.dtype("bool"):
        return arr.astype(np.bool_)
    info = np.iinfo(dt_i)
    lo = int(info.min)
    hi = min(int(info.max), _UINT64_MAX) if dt_i == np.dtype("uint64") else int(info.max)
    if arr.dtype == object:
        vals = [int(x) for x in arr.flat]
        if any(x < lo or x > hi for x in vals):
            raise OverflowError(f"Axis sum is out of range for requested integer dtype {dt_i}")
        return np.array(vals, dtype=dt_i).reshape(arr.shape)
    if arr.size > 0:
        if arr.dtype == np.uint64:
            if lo > 0 or int(arr.max()) > hi:
                raise OverflowError(f"Axis sum is out of range for requested integer dtype {dt_i}")
        else:
            mn, mx = int(arr.min()), int(arr.max())
            if mn < lo or mx > hi:
                raise OverflowError(f"Axis sum is out of range for requested integer dtype {dt_i}")
    return arr.astype(dt_i, copy=False)


def _cast_float_reduction(val: Any, tgt_dt: np.dtype) -> Any:
    """Convert a floating-point reduction scalar or array to `tgt_dt` with checked integer bounds."""
    if tgt_dt.kind in ("i", "u"):
        if np.ndim(val) == 0:
            fv = float(val)
            if not math.isfinite(fv):
                raise OverflowError(f"Cannot convert non-finite reduction {fv} to integer dtype {tgt_dt}")
            return _checked_scalar_int(int(math.trunc(fv)), tgt_dt)
        arr = np.asarray(val, dtype=np.float64)
        if not bool(np.all(np.isfinite(arr))):
            raise OverflowError(f"Cannot convert non-finite reduction values to integer dtype {tgt_dt}")
        tr = np.trunc(arr)
        info = np.iinfo(tgt_dt)
        lo_i, hi_i = int(info.min), int(info.max)
        vals = [int(x) for x in tr.flat]
        if any(x < lo_i or x > hi_i for x in vals):
            raise OverflowError(f"Reduction value is out of range for requested integer dtype {tgt_dt}")
        return np.array(vals, dtype=tgt_dt).reshape(arr.shape)
    if tgt_dt == np.dtype("bool"):
        return np.bool_(bool(val)) if np.ndim(val) == 0 else np.asarray(val).astype(np.bool_, copy=False)
    if tgt_dt.kind == "f":
        return tgt_dt.type(val) if np.ndim(val) == 0 else np.asarray(val).astype(tgt_dt, copy=False)
    raise TypeError(f"Unsupported reduction dtype {tgt_dt!r}")


def _two_sum_add(s: np.ndarray, err: np.ndarray, x: np.ndarray | float) -> tuple[np.ndarray, np.ndarray]:
    """Branchless Knuth 2Sum step accumulating `x` into 106-bit `(s, err)` (`NaN`/`Inf`-safe)."""
    t = s + x
    v = t - s
    e = (s - (t - v)) + (x - v)
    err = err + np.where(np.isfinite(t), e, 0.0)
    return t, err


class _ExactFsumAcc:
    """Bounded `O(1)`-memory exact floating-point accumulator (`<= 40` non-overlapping Shewchuk partials)."""

    __slots__ = ("partials", "nonfinite", "fallback")

    def __init__(self) -> None:
        self.partials: list[float] = []
        self.nonfinite = False
        self.fallback = 0.0

    def add_pair(self, hi: np.ndarray, lo: np.ndarray) -> None:
        hi_1d = np.asarray(hi, dtype=np.float64).ravel()
        lo_1d = np.asarray(lo, dtype=np.float64).ravel()
        if hi_1d.size == 0:
            return
        if not self.nonfinite and bool(np.all(np.isfinite(hi_1d)) and np.all(np.isfinite(lo_1d))):
            work = [*self.partials, *hi_1d.tolist(), *lo_1d.tolist()]
            new_p: list[float] = []
            ok = True
            while True:
                try:
                    p = math.fsum(work)
                except OverflowError:
                    ok = False
                    break
                if p == 0.0:
                    break
                new_p.append(p)
                work.append(-p)
            if ok:
                self.partials = new_p
                return
        if not self.nonfinite:
            try:
                self.fallback = math.fsum(self.partials)
            except OverflowError:
                self.fallback = float(np.sum(self.partials, dtype=np.float64))
            self.partials.clear()
            self.nonfinite = True
        self.fallback += float((hi_1d + lo_1d).sum(dtype=np.float64))

    def value(self) -> float:
        if self.nonfinite:
            return self.fallback
        return math.fsum(self.partials)


def _eval_block_106(
    z_sub: Any,
    off: OffsetTerm | None,
    r0: int,
    r1: int,
    col_sel: np.ndarray | None = None,
    *,
    shifts: Sequence[np.ndarray | float] = (),
) -> tuple[np.ndarray, np.ndarray]:
    """Evaluate `Z[r0:r1, col_sel] + Offset[r0:r1, col_sel] + sum(shifts)` in 106-bit `(hi, lo)` double-double."""
    z_view = z_sub[r0:r1] if col_sel is None else z_sub[r0:r1, col_sel]
    s = np.asarray(z_view.toarray(), dtype=np.float64)
    err = np.zeros_like(s)
    if off is not None:
        for term in off.iter_terms():
            if isinstance(term, LowRankOffset) and term.rank <= 32:
                u_blk = term.u[r0:r1]
                v_blk = term.v if col_sel is None else term.v[col_sel]
                for k_r in range(term.rank):
                    s, err = _two_sum_add(s, err, u_blk[:, k_r : k_r + 1] * v_blk[None, :, k_r])
            else:
                t_sub = term if col_sel is None else term.slice(None, col_sel)
                s, err = _two_sum_add(s, err, t_sub.dense_block(r0, r1))
    for sh in shifts:
        s, err = _two_sum_add(s, err, sh)
    return s, err


def _offset_group_sums(off: OffsetTerm, c_arr: np.ndarray, K: int, C: int) -> np.ndarray:
    """Compute exact `sum_{i: c_arr[i] == g} O[i, :]` (`float64[K, C]`) without `N x C` allocation."""
    valid = (c_arr >= 0) & (c_arr < K)
    if K == 0 or C == 0 or not np.any(valid):
        return np.zeros((K, C), dtype=np.float64)
    cv = c_arr[valid]
    if isinstance(off, LowRankOffset):
        if off.rank == 0:
            return np.zeros((K, C), dtype=np.float64)
        u_grp = np.empty((K, off.rank), dtype=np.float64)
        uv = off.u[valid]
        for r_col in range(off.rank):
            u_grp[:, r_col] = np.bincount(cv, weights=uv[:, r_col], minlength=K)[:K]
        return u_grp @ off.v.T
    if isinstance(off, GroupOffset):
        B = off.n_groups
        if B == 0:
            return np.zeros((K, C), dtype=np.float64)
        bv = off.group_id[valid]
        ok_b = bv >= 0
        if not np.any(ok_b):
            return np.zeros((K, C), dtype=np.float64)
        cv_ok = cv[ok_b]
        bv_ok = bv[ok_b]
        w_ok = np.ones(len(cv_ok), dtype=np.float64) if off.row_scale is None else off.row_scale[valid][ok_b]
        flat_kb = cv_ok.astype(np.int64) * B + bv_ok.astype(np.int64)
        w_kb = np.bincount(flat_kb, weights=w_ok, minlength=K * B)[: K * B].reshape(K, B)
        return w_kb @ off.table
    assert isinstance(off, CompositeOffset)
    out = np.zeros((K, C), dtype=np.float64)
    for term in off.terms:
        out += _offset_group_sums(term, c_arr, K, C)
    return out


class SSCMStatsMixin:
    """Mixin providing reductions, moments (`mean_var`, `group_mean_var`), `group_reduce`, and `row_topn_sums`."""

    def _layer1_group_col_sums(
        self: Any, sub_mat: Any, group_id: np.ndarray, n_groups: int, row_scale: np.ndarray | None
    ) -> np.ndarray:
        """Compute `sum_{i: group_id[i] == b} row_scale[i] * Z[i, :]` (`float64[n_groups, C]`) in 1 C pass."""
        assert not sub_mat._T and sub_mat._multi is None
        if n_groups == 0 or sub_mat._base_rows == 0 or sub_mat._base_cols == 0:
            return np.zeros((n_groups, sub_mat._base_cols), dtype=np.float64)
        p_z = sub_mat._pipe.layer1_f64_pipeline(max_value=int(sub_mat._store.max_value))
        if row_scale is not None:
            p_z = p_z.scale_rows(row_scale, np.dtype("float64"))
        cv = p_z.build_core_view(
            sub_mat._store.core,
            sub_mat._base_rows,
            sub_mat._base_cols,
            sub_mat._row_idx,
            sub_mat._col_idx,
            force_f64=True,
        )
        out_sum = np.zeros((n_groups, sub_mat._base_cols), dtype=np.float64)
        M.group_reduce(
            cv,
            np.ascontiguousarray(group_id, dtype=np.int32),
            int(n_groups),
            None,
            False,
            False,
            get_num_threads(),
            None,
            out_sum,
            None,
        )
        return out_sum

    @staticmethod
    def _assign_reduction_out(res: Any, out: np.ndarray) -> np.ndarray:
        if not isinstance(out, np.ndarray):
            raise TypeError(f"out must be a numpy.ndarray, got {type(out)!r}")
        exp_shape = np.shape(res)
        if out.shape != exp_shape:
            raise ValueError(f"out has shape {out.shape}, expected {exp_shape}")
        if out.dtype.kind in ("i", "u"):
            if np.ndim(res) == 0:
                if isinstance(res, (float, np.floating)):
                    fv = float(res)
                    if not math.isfinite(fv):
                        raise OverflowError(f"Cannot convert non-finite reduction {fv} to integer dtype {out.dtype}")
                    iv = int(math.trunc(fv))
                else:
                    iv = int(res)
                checked_s = _checked_scalar_int(iv, out.dtype)
                out[...] = checked_s
                return out
            arr = np.asarray(res)
            if arr.dtype.kind == "f":
                if not bool(np.all(np.isfinite(arr))):
                    raise OverflowError(f"Cannot convert non-finite reduction values to integer dtype {out.dtype}")
                tr = np.trunc(arr)
                info = np.iinfo(out.dtype)
                lo_i, hi_i = int(info.min), int(info.max)
                vals = [int(x) for x in tr.flat]
                if any(x < lo_i or x > hi_i for x in vals):
                    raise OverflowError(f"Reduction value is out of range for destination integer dtype {out.dtype}")
                checked_a = np.array(vals, dtype=out.dtype).reshape(arr.shape)
            else:
                checked_a = _checked_array_int(arr, out.dtype)
            out[...] = checked_a
            return out
        out[...] = res
        return out

    @staticmethod
    def _wrap_axis_result(
        val, axis: int | None, shape: tuple[int, int], keepdims: bool, out: np.ndarray | None = None
    ):
        if axis is None:
            res = np.array([[val]]) if keepdims else val
            if out is not None:
                return SSCMStatsMixin._assign_reduction_out(res, out)
            return res
        ax = axis if axis >= 0 else axis + 2
        arr = np.asarray(val)
        if keepdims:
            arr = arr.reshape((1, shape[1]) if ax == 0 else (shape[0], 1))
        if out is not None:
            return SSCMStatsMixin._assign_reduction_out(arr, out)
        return arr

    def getnnz(self: Any, axis: int | None = None) -> int | np.ndarray:
        if axis is None:
            return self.nnz
        return self.axis_nnz(axis=axis)

    def axis_nnz(self: Any, axis: int = 0) -> np.ndarray:
        """Exact nonzero count along `axis` (`0` -> per-col `[C]`, `1` -> per-row `[R]`)."""
        ax = axis if axis >= 0 else axis + 2
        if ax not in (0, 1):
            raise ValueError(f"axis must be 0 or 1, got {axis}")
        base_ax = (1 - ax) if self._T else ax
        base = self._base_matrix()
        R, C = base._base_rows, base._base_cols

        if not base.has_offset and base._multi is None:
            if (
                len(base._pipe.ops) == 0
                and base._pipe.r_post is None
                and base._pipe.c_post is None
                and base._col_idx is None
            ):
                if base_ax == 1 and base._store._has_cached_row_nnz:
                    rn = base._store.row_nnz if base._row_idx is None else base._store.row_nnz[base._row_idx]
                    return rn.astype(np.int64)
                if base_ax == 0 and base._row_idx is None:
                    return base._store.col_nnz.astype(np.int64)
            cv = base._core_view()
            nz_only = base._pipe.eval_mode != M.EVAL_RAW
            nt = get_num_threads()
            if base_ax == 1:
                out = np.zeros(R, dtype=np.int64)
                M.reduce(cv, nz_only=nz_only, nthreads=nt, row_nnz=out)
                return out
            out = np.zeros(C, dtype=np.int64)
            M.reduce(cv, nz_only=nz_only, nthreads=nt, col_nnz=out)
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

    def count_nonzero(self: Any, axis: int | None = None) -> int | np.ndarray:
        """Return exact non-zero count (`int` when `axis is None`, `int64` 1D array when `axis in (0, 1)`)."""
        if axis is None:
            return self.nnz
        return self.axis_nnz(axis=axis)

    def is_nonnegative_integer(self: Any) -> bool:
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

    def reduce(
        self: Any,
        *,
        row_sum: bool = False,
        row_sumsq: bool = False,
        row_nnz: bool = False,
        row_min: bool = False,
        row_max: bool = False,
        col_sum: bool = False,
        col_sumsq: bool = False,
        col_nnz: bool = False,
        col_min: bool = False,
        col_max: bool = False,
    ) -> dict[str, np.ndarray]:
        """Compute requested row and/or column reductions in a single fused pass when possible."""
        if self._T:
            tr = self.T.reduce(
                row_sum=col_sum,
                row_sumsq=col_sumsq,
                row_nnz=col_nnz,
                row_min=col_min,
                row_max=col_max,
                col_sum=row_sum,
                col_sumsq=row_sumsq,
                col_nnz=row_nnz,
                col_min=row_min,
                col_max=row_max,
            )
            swap = {
                "row_sum": "col_sum",
                "row_sumsq": "col_sumsq",
                "row_nnz": "col_nnz",
                "row_min": "col_min",
                "row_max": "col_max",
                "col_sum": "row_sum",
                "col_sumsq": "row_sumsq",
                "col_nnz": "row_nnz",
                "col_min": "row_min",
                "col_max": "row_max",
            }
            return {swap[k]: v for k, v in tr.items()}

        R, C = self.shape
        out: dict[str, np.ndarray] = {}
        if not any(
            (row_sum, row_sumsq, row_nnz, row_min, row_max, col_sum, col_sumsq, col_nnz, col_min, col_max)
        ):
            return out

        if (
            self.is_identity
            and not self.is_view
            and not self._T
            and (self.dtype != np.dtype("float32") or self._store.max_value <= 16_777_216)
            and not any((row_sumsq, row_min, row_max, col_min, col_max))
            and (col_sum or col_sumsq)
        ):
            raw = self._store.scan_raw()
            if row_sum:
                out["row_sum"] = raw["row_sum"].astype(np.float64)
            if row_nnz:
                out["row_nnz"] = raw["row_nnz"].astype(np.int64)
            if col_sum:
                out["col_sum"] = raw["col_sum"].astype(np.float64)
            if col_sumsq:
                out["col_sumsq"] = np.asarray(raw["col_sumsq"], dtype=np.float64)
            if col_nnz:
                out["col_nnz"] = raw["col_nnz"].astype(np.int64)
            return out

        if not self.has_offset and self._multi is None:
            if (row_min or row_max or col_min or col_max) and (R == 0 or C == 0):
                raise ValueError(f"zero-size SSCMMatrix {self.shape} has no minimum/maximum")
            cv = self._core_view(force_f64=False)
            nz_only = self._pipe.eval_mode != M.EVAL_RAW
            nt = get_num_threads()
            signed_l1 = not self._guarantees_nonnegative()
            need_rss = row_sumsq or (row_sum and signed_l1)
            need_css = col_sumsq or (col_sum and signed_l1)
            rs = np.zeros(R, dtype=np.float64) if row_sum else None
            rss = np.zeros(R, dtype=np.float64) if need_rss else None
            rn = np.zeros(R, dtype=np.int64) if row_nnz else None
            rmin = np.empty(R, dtype=np.float64) if row_min else None
            rmax = np.empty(R, dtype=np.float64) if row_max else None
            cs = np.zeros(C, dtype=np.float64) if col_sum else None
            css = np.zeros(C, dtype=np.float64) if need_css else None
            cn = np.zeros(C, dtype=np.int64) if col_nnz else None
            cmin = np.empty(C, dtype=np.float64) if col_min else None
            cmax = np.empty(C, dtype=np.float64) if col_max else None
            M.reduce(
                cv,
                nz_only=nz_only,
                nthreads=nt,
                row_sum=rs,
                row_sumsq=rss,
                row_nnz=rn,
                row_min=rmin,
                row_max=rmax,
                col_sum=cs,
                col_sumsq=css,
                col_nnz=cn,
                col_min=cmin,
                col_max=cmax,
            )
            if signed_l1 and rs is not None and rss is not None and R > 0 and C > 0:
                l1_r = np.sqrt(float(C) * np.maximum(rss, 0.0))
                bad_r = np.isfinite(l1_r) & (l1_r > 0.0) & (np.abs(rs) <= 1e-3 * l1_r)
                if bool(np.any(bad_r)):
                    bad_rows = np.flatnonzero(bad_r)
                    nbr = len(bad_rows)
                    p_z = self._pipe.layer1_f64_pipeline(max_value=int(self._store.max_value))
                    z_sub = self._from_parts(self._store, p_z, row_idx=self._row_idx, col_idx=self._col_idx)[bad_rows, :]
                    step_br = max(1, min(nbr, (8 << 20) // max(C * 8, 1)))
                    for i0 in range(0, nbr, step_br):
                        i1 = min(i0 + step_br, nbr)
                        hi_b, lo_b = _eval_block_106(z_sub, None, i0, i1)
                        for k_loc in range(i1 - i0):
                            r_acc = _ExactFsumAcc()
                            r_acc.add_pair(hi_b[k_loc], lo_b[k_loc])
                            rs[bad_rows[i0 + k_loc]] = r_acc.value()
            if signed_l1 and cs is not None and css is not None and R > 0 and C > 0:
                l1_c = np.sqrt(float(R) * np.maximum(css, 0.0))
                bad_c = np.isfinite(l1_c) & (l1_c > 0.0) & (np.abs(cs) <= 1e-3 * l1_c)
                if bool(np.any(bad_c)):
                    bad_cols = np.flatnonzero(bad_c)
                    nb = len(bad_cols)
                    p_z = self._pipe.layer1_f64_pipeline(max_value=int(self._store.max_value))
                    z_sub = self._from_parts(self._store, p_z, row_idx=self._row_idx, col_idx=self._col_idx)
                    step_r = max(1, min(R, (8 << 20) // max(nb * 8, 1)))
                    accs_c = [_ExactFsumAcc() for _ in range(nb)]
                    for r0 in range(0, R, step_r):
                        r1 = min(r0 + step_r, R)
                        hi_b, lo_b = _eval_block_106(z_sub, None, r0, r1, bad_cols)
                        for j_loc in range(nb):
                            accs_c[j_loc].add_pair(hi_b[:, j_loc], lo_b[:, j_loc])
                    for j_loc in range(nb):
                        cs[bad_cols[j_loc]] = accs_c[j_loc].value()
            for k, arr in (
                ("row_sum", rs),
                ("row_sumsq", rss if row_sumsq else None),
                ("row_nnz", rn),
                ("row_min", rmin),
                ("row_max", rmax),
                ("col_sum", cs),
                ("col_sumsq", css if col_sumsq else None),
                ("col_nnz", cn),
                ("col_min", cmin),
                ("col_max", cmax),
            ):
                if arr is not None:
                    out[k] = arr
            return out

        # Multi-pipeline or offset-bearing fallback delegating to exact methods
        if row_sum:
            out["row_sum"] = np.asarray(self.sum(axis=1, dtype=np.float64), dtype=np.float64)
        if row_sumsq:
            rm, rv = self.mean_var(axis=1, correction=0)
            out["row_sumsq"] = (rv + rm * rm) * float(C) if C > 0 else np.zeros(R, dtype=np.float64)
        if row_nnz:
            out["row_nnz"] = self.axis_nnz(axis=1)
        if row_min:
            out["row_min"] = np.asarray(self.min(axis=1), dtype=np.float64)
        if row_max:
            out["row_max"] = np.asarray(self.max(axis=1), dtype=np.float64)
        if col_sum:
            out["col_sum"] = np.asarray(self.sum(axis=0, dtype=np.float64), dtype=np.float64)
        if col_sumsq:
            cm, cv_arr = self.mean_var(axis=0, correction=0)
            out["col_sumsq"] = (cv_arr + cm * cm) * float(R) if R > 0 else np.zeros(C, dtype=np.float64)
        if col_nnz:
            out["col_nnz"] = self.axis_nnz(axis=0)
        if col_min:
            out["col_min"] = np.asarray(self.min(axis=0), dtype=np.float64)
        if col_max:
            out["col_max"] = np.asarray(self.max(axis=0), dtype=np.float64)
        return out

    def _default_sum_dtype(self: Any) -> np.dtype:
        if self.dtype.kind == "u":
            return np.dtype("uint64")
        if self.dtype.kind in ("i", "b"):
            return np.dtype("int64")
        if self.dtype == np.dtype("float32"):
            return np.dtype("float32")
        return np.dtype("float64")

    def _raw_sum_bound(self: Any, axis: int | None) -> int:
        """Upper bound for a single result, including views with repeated indices."""
        terms = math.prod(self.shape) if axis is None else self.shape[axis]
        if self._row_idx is None and self._col_idx is None:
            terms = min(terms, self._store.nnz)
        return terms * self._store.max_value

    def sum(self: Any, axis: int | None = None, dtype=None, out: np.ndarray | None = None, keepdims: bool = False):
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

        def _trunc_to_checked_obj(arr: np.ndarray, dt_o: np.dtype) -> np.ndarray:
            if arr.dtype == np.dtype("bool"):
                return arr.astype(np.int64)
            if not bool(np.all(np.isfinite(arr))):
                raise OverflowError(f"Cannot convert non-finite values to integer dtype {dt_o}")
            info = np.iinfo(dt_o)
            lo_i, hi_i = int(info.min), int(info.max)
            tr = np.trunc(arr)
            vals = [int(x) for x in tr.flat]
            if any(x < lo_i or x > hi_i for x in vals):
                raise OverflowError(f"Entry value is out of range for requested integer dtype {dt_o}")
            return np.array(vals, dtype=object).reshape(arr.shape)

        def _count_total(partials: np.ndarray):
            # Each grid row fits uint64. The sum of multiple rows may not,
            # even when the requested result is floating point (e.g. mean).
            if base._raw_sum_bound(None) <= _UINT64_MAX:
                total = int(partials.sum(dtype=np.uint64))
            else:
                total = sum(map(int, partials))
            value = _checked_scalar_int(total, tgt_dt) if tgt_dt.kind in ("b", "i", "u") else tgt_dt.type(total)
            return self._wrap_axis_result(value, None, (R, C), keepdims, out)

        if (
            tgt_dt.kind in ("i", "u")
            and not base.is_raw
            and not (self.dtype == np.dtype("bool") and tgt_dt in (np.dtype("int64"), np.dtype("uint64")))
        ):
            if ax is None:
                acc_int = 0
                if not base.has_offset:
                    for r0, r1 in base.chunk_ranges(axis=0):
                        d_obj = _trunc_to_checked_obj(base[r0:r1].tocsr().data, tgt_dt)
                        acc_int += sum(int(x) for x in d_obj.flat)
                else:
                    for r0, r1 in base.chunk_ranges(axis=0):
                        blk_obj = _trunc_to_checked_obj(base[r0:r1].toarray(), tgt_dt)
                        acc_int += sum(int(x) for x in blk_obj.flat)
                return self._wrap_axis_result(_checked_scalar_int(acc_int, tgt_dt), None, (R, C), keepdims, out)
            base_ax = (1 - ax) if self._T else ax
            acc_obj = np.zeros(bR if base_ax == 1 else bC, dtype=object)
            for r0, r1 in base.chunk_ranges(axis=0):
                if not base.has_offset:
                    csr_b = base[r0:r1].tocsr()
                    d_obj = _trunc_to_checked_obj(csr_b.data, tgt_dt)
                    if base_ax == 1:
                        for i_loc in range(r1 - r0):
                            p0_b, p1_b = int(csr_b.indptr[i_loc]), int(csr_b.indptr[i_loc + 1])
                            acc_obj[r0 + i_loc] = sum(int(x) for x in d_obj[p0_b:p1_b])
                    else:
                        for col_b, val_b in zip(csr_b.indices, d_obj, strict=True):
                            acc_obj[int(col_b)] += int(val_b)
                else:
                    blk_obj = _trunc_to_checked_obj(base[r0:r1].toarray(), tgt_dt)
                    s_b = np.sum(blk_obj, axis=base_ax)
                    if base_ax == 1:
                        acc_obj[r0:r1] = s_b
                    else:
                        acc_obj += s_b
            return self._wrap_axis_result(_checked_array_int(acc_obj, tgt_dt), ax, (R, C), keepdims, out)

        # Fast O(grid_rows / N) metadata shortcut for untransformed counts without column subsetting
        if (
            base.is_identity
            and base._col_idx is None
            and (self.dtype != np.dtype("float32") or base._store.max_value <= 16_777_216)
        ):
            if ax is None and base._row_idx is None:
                return _count_total(base._store.row_sum if base._store._has_cached_row_sum else base._store.grid_row_sum)
            if base._store._has_cached_row_sum:
                rt = base._store.row_sum if base._row_idx is None else base._store.row_sum[base._row_idx]
                if ax is None:
                    return _count_total(rt)
                base_ax = (1 - ax) if self._T else ax
                if base_ax == 1:
                    out_rt = _checked_array_int(rt, tgt_dt) if tgt_dt.kind in ("b", "i", "u") else rt.astype(tgt_dt)
                    return self._wrap_axis_result(out_rt, ax, (R, C), keepdims, out)

        if base.is_raw:
            cv = base._core_view()
            base_ax = None if ax is None else ((1 - ax) if self._T else ax)
            if base_ax is None or base_ax == 1:
                rs = np.zeros(bR, dtype=np.uint64)
                if base._raw_sum_bound(1) > _UINT64_MAX:
                    step = max(1, _UINT64_MAX // base._store.max_value)
                    totals = np.zeros(bR, dtype=object)
                    for start in range(0, bC, step):
                        part = base[:, start : start + step]
                        rs.fill(0)
                        M.reduce_u64(part._core_view(), nthreads=nt, row_sum=rs)
                        totals += rs
                    if base_ax is None:
                        return _count_total(totals)
                    out_tot = (
                        _checked_array_int(totals, tgt_dt) if tgt_dt.kind in ("b", "i", "u") else totals.astype(tgt_dt)
                    )
                    return self._wrap_axis_result(out_tot, ax, (R, C), keepdims, out)
                M.reduce_u64(cv, nthreads=nt, row_sum=rs)
                if base_ax is None:
                    return _count_total(rs)
                out_rs = _checked_array_int(rs, tgt_dt) if tgt_dt.kind in ("b", "i", "u") else rs.astype(tgt_dt)
                return self._wrap_axis_result(out_rs, ax, (R, C), keepdims, out)
            cs = np.zeros(bC, dtype=np.uint64)
            if base._raw_sum_bound(0) > _UINT64_MAX:
                # Unlike the column count, the row count can exceed 2**32.
                # Limit each native pass, then add in unbounded Python integers.
                step = max(1, _UINT64_MAX // base._store.max_value)
                totals = np.zeros(bC, dtype=object)
                for start in range(0, bR, step):
                    part = base[start : start + step, :]
                    cs.fill(0)
                    M.reduce_u64(part._core_view(), nthreads=nt, col_sum=cs)
                    totals += cs
                out_cs_tot = (
                    _checked_array_int(totals, tgt_dt) if tgt_dt.kind in ("b", "i", "u") else totals.astype(tgt_dt)
                )
                return self._wrap_axis_result(out_cs_tot, ax, (R, C), keepdims, out)
            M.reduce_u64(cv, nthreads=nt, col_sum=cs)
            out_cs = _checked_array_int(cs, tgt_dt) if tgt_dt.kind in ("b", "i", "u") else cs.astype(tgt_dt)
            return self._wrap_axis_result(out_cs, ax, (R, C), keepdims, out)

        # Transformed or offset-bearing float64 accumulation
        if ax is None:
            if bR == 0 or bC == 0:
                return self._wrap_axis_result(_cast_float_reduction(0.0, tgt_dt), None, (R, C), keepdims, out)
            if base.has_offset or not base._guarantees_nonnegative():
                parts_g = [(sub, out_r) for sub, out_r in base._iter_partitions() if len(out_r) > 0]
                rs_all = np.zeros(bR, dtype=np.float64)
                tot_l1_g = 0.0
                for sub, out_r in parts_g:
                    nr = len(out_r)
                    cv = sub._core_view(force_f64=sub.has_offset)
                    sub_rs = np.zeros(nr, dtype=np.float64)
                    sub_rss = np.zeros(nr, dtype=np.float64)
                    M.reduce(cv, nz_only=False, nthreads=nt, row_sum=sub_rs, row_sumsq=sub_rss)
                    off = sub._pipe.offset
                    rs_all[out_r] = sub_rs + off.row_sums() if off is not None else sub_rs
                    l1_p = np.sqrt(float(bC) * np.maximum(sub_rss, 0.0))
                    if off is not None:
                        l1_p = l1_p + off.row_l1_bounds()
                    tot_l1_g += float(l1_p.sum(dtype=np.float64))
                s_tot_f = (
                    float(math.fsum(rs_all))
                    if bool(np.all(np.isfinite(rs_all)))
                    else float(rs_all.sum(dtype=np.float64))
                )
                if math.isfinite(tot_l1_g) and tot_l1_g > 0.0 and abs(s_tot_f) <= 1e-3 * tot_l1_g:
                    g_acc = _ExactFsumAcc()
                    for sub, out_r in parts_g:
                        nr = len(out_r)
                        p_z = sub._pipe.layer1_f64_pipeline(max_value=int(sub._store.max_value))
                        z_sub = self._from_parts(sub._store, p_z, row_idx=sub._row_idx, col_idx=sub._col_idx)
                        off_p = sub._pipe.offset
                        step_g = max(1, min(nr, (8 << 20) // max(bC * 8, 1)))
                        for r0 in range(0, nr, step_g):
                            r1 = min(r0 + step_g, nr)
                            hi_b, lo_b = _eval_block_106(z_sub, off_p, r0, r1)
                            g_acc.add_pair(hi_b, lo_b)
                    s_tot_f = g_acc.value()
                return self._wrap_axis_result(_cast_float_reduction(s_tot_f, tgt_dt), None, (R, C), keepdims, out)
            r_sums = np.asarray(self.sum(axis=1, dtype=np.float64), dtype=np.float64)
            s_tot_f = float(math.fsum(r_sums)) if bool(np.all(np.isfinite(r_sums))) else float(r_sums.sum(dtype=np.float64))
            val_f = _cast_float_reduction(s_tot_f, tgt_dt)
            return self._wrap_axis_result(val_f, None, (R, C), keepdims, out)

        base_ax = (1 - ax) if self._T else ax
        if base_ax == 1:
            rs = np.zeros(bR, dtype=np.float64)
            for sub, out_r in base._iter_partitions():
                nr = len(out_r)
                if nr == 0:
                    continue
                cv = sub._core_view(force_f64=sub.has_offset)
                sub_rs = np.zeros(nr, dtype=np.float64)
                can_cancel_r = sub._pipe.offset is not None or not sub._pipe.guarantees_nonnegative()
                if can_cancel_r:
                    sub_rss = np.zeros(nr, dtype=np.float64)
                    M.reduce(cv, nz_only=False, nthreads=nt, row_sum=sub_rs, row_sumsq=sub_rss)
                    off = sub._pipe.offset
                    cand_rs = sub_rs + off.row_sums() if off is not None else sub_rs
                    if bC > 0:
                        l1_bound = np.sqrt(float(bC) * np.maximum(sub_rss, 0.0))
                        if off is not None:
                            l1_bound = l1_bound + off.row_l1_bounds()
                        bad_r = np.isfinite(l1_bound) & (l1_bound > 0.0) & (np.abs(cand_rs) <= 1e-3 * l1_bound)
                        if bool(np.any(bad_r)):
                            bad_rows = np.flatnonzero(bad_r)
                            nbr = len(bad_rows)
                            p_z = sub._pipe.layer1_f64_pipeline(max_value=int(sub._store.max_value))
                            z_sub = self._from_parts(sub._store, p_z, row_idx=sub._row_idx, col_idx=sub._col_idx)[bad_rows, :]
                            off_sub = None if off is None else off.slice(bad_rows, None)
                            step_br = max(1, min(nbr, (8 << 20) // max(bC * 8, 1)))
                            for i0 in range(0, nbr, step_br):
                                i1 = min(i0 + step_br, nbr)
                                hi_b, lo_b = _eval_block_106(z_sub, off_sub, i0, i1)
                                for k_loc in range(i1 - i0):
                                    r_acc = _ExactFsumAcc()
                                    r_acc.add_pair(hi_b[k_loc], lo_b[k_loc])
                                    cand_rs[bad_rows[i0 + k_loc]] = r_acc.value()
                    sub_rs = cand_rs
                else:
                    M.reduce(cv, nz_only=False, nthreads=nt, row_sum=sub_rs)
                rs[out_r] = sub_rs
            out_rs_f = _cast_float_reduction(rs, tgt_dt)
            return self._wrap_axis_result(out_rs_f, ax, (R, C), keepdims, out)

        parts_cs = [(sub, out_r) for sub, out_r in base._iter_partitions() if len(out_r) > 0]
        multi_cs = len(parts_cs) > 1
        any_signed_cs = any(
            sub._pipe.offset is not None or not sub._pipe.guarantees_nonnegative() for sub, _ in parts_cs
        )
        cs_hi = np.zeros(bC, dtype=np.float64)
        cs_lo = np.zeros(bC, dtype=np.float64)
        tot_l1_cs = np.zeros(bC, dtype=np.float64)
        for sub, out_r in parts_cs:
            nr = len(out_r)
            cv = sub._core_view(force_f64=sub.has_offset)
            sub_cs = np.zeros(bC, dtype=np.float64)
            sub_can_cancel = sub._pipe.offset is not None or not sub._pipe.guarantees_nonnegative()
            if sub_can_cancel:
                sub_css = np.zeros(bC, dtype=np.float64)
                M.reduce(cv, nz_only=False, nthreads=nt, col_sum=sub_cs, col_sumsq=sub_css)
                off = sub._pipe.offset
                cand_cs = sub_cs + off.col_sums() if off is not None else sub_cs
                if bC > 0:
                    l1_c = np.sqrt(float(nr) * np.maximum(sub_css, 0.0))
                    if off is not None:
                        l1_c = l1_c + off.col_l1_bounds()
                    tot_l1_cs = tot_l1_cs + l1_c
                    bad_c = np.isfinite(l1_c) & (l1_c > 0.0) & (np.abs(cand_cs) <= 1e-3 * l1_c)
                    if bool(np.any(bad_c)):
                        bad_cols = np.flatnonzero(bad_c)
                        nb = len(bad_cols)
                        p_z = sub._pipe.layer1_f64_pipeline(max_value=int(sub._store.max_value))
                        z_sub = self._from_parts(sub._store, p_z, row_idx=sub._row_idx, col_idx=sub._col_idx)
                        step_r = max(1, min(nr, (8 << 20) // max(nb * 8, 1)))
                        accs_c = [_ExactFsumAcc() for _ in range(nb)]
                        for r0 in range(0, nr, step_r):
                            r1 = min(r0 + step_r, nr)
                            hi_b, lo_b = _eval_block_106(z_sub, off, r0, r1, bad_cols)
                            for j_loc in range(nb):
                                accs_c[j_loc].add_pair(hi_b[:, j_loc], lo_b[:, j_loc])
                        for j_loc in range(nb):
                            cand_cs[bad_cols[j_loc]] = accs_c[j_loc].value()
                sub_cs = cand_cs
            elif multi_cs and any_signed_cs:
                sub_css = np.zeros(bC, dtype=np.float64)
                M.reduce(cv, nz_only=False, nthreads=nt, col_sum=sub_cs, col_sumsq=sub_css)
                if bC > 0:
                    tot_l1_cs = tot_l1_cs + np.sqrt(float(nr) * np.maximum(sub_css, 0.0))
            else:
                M.reduce(cv, nz_only=False, nthreads=nt, col_sum=sub_cs)
            cs_hi, cs_lo = _two_sum_add(cs_hi, cs_lo, sub_cs)
        cs = cs_hi + cs_lo
        if multi_cs and any_signed_cs and bC > 0:
            x_bad_cs = np.isfinite(tot_l1_cs) & (tot_l1_cs > 0.0) & (np.abs(cs) <= 1e-3 * tot_l1_cs)
            if bool(np.any(x_bad_cs)):
                bad_cols = np.flatnonzero(x_bad_cs)
                nb = len(bad_cols)
                accs_x = [_ExactFsumAcc() for _ in range(nb)]
                for sub_p, out_rp in parts_cs:
                    nr_p = len(out_rp)
                    p_z = sub_p._pipe.layer1_f64_pipeline(max_value=int(sub_p._store.max_value))
                    z_sub = self._from_parts(sub_p._store, p_z, row_idx=sub_p._row_idx, col_idx=sub_p._col_idx)
                    off_p = sub_p._pipe.offset
                    step_r = max(1, min(nr_p, (8 << 20) // max(nb * 8, 1)))
                    for r0 in range(0, nr_p, step_r):
                        r1 = min(r0 + step_r, nr_p)
                        hi_b, lo_b = _eval_block_106(z_sub, off_p, r0, r1, bad_cols)
                        for j_loc in range(nb):
                            accs_x[j_loc].add_pair(hi_b[:, j_loc], lo_b[:, j_loc])
                for j_loc in range(nb):
                    cs[bad_cols[j_loc]] = accs_x[j_loc].value()
        out_cs_f = _cast_float_reduction(cs, tgt_dt)
        return self._wrap_axis_result(out_cs_f, ax, (R, C), keepdims, out)

    def mean(self: Any, axis: int | None = None, dtype=None, out: np.ndarray | None = None, keepdims: bool = False):
        R, C = self.shape
        default_mean_dt = np.dtype("float32") if self.dtype == np.dtype("float32") else np.dtype("float64")
        tgt_dt = np.dtype(dtype) if dtype is not None else default_mean_dt
        if axis is None:
            denom = R * C
            s = float(self.sum(axis=None, dtype=np.float64))
            val = _cast_float_reduction(s / denom if denom > 0 else np.nan, tgt_dt)
            return self._wrap_axis_result(val, None, (R, C), keepdims, out)
        ax = axis if axis >= 0 else axis + 2
        if ax not in (0, 1):
            raise ValueError(f"axis must be 0, 1, or None, got {axis}")
        denom = R if ax == 0 else C
        s = np.asarray(self.sum(axis=ax, dtype=np.float64), dtype=np.float64)
        with np.errstate(divide="ignore", invalid="ignore"):
            m = s / denom if denom > 0 else np.full_like(s, np.nan)
        return self._wrap_axis_result(_cast_float_reduction(m, tgt_dt), ax, (R, C), keepdims, out)

    def nanmean(self: Any, axis: int | None = None, dtype=None) -> np.ndarray | np.floating:
        """Compute `NaN`-ignoring mean without full-matrix decoding."""
        R, C = self.shape
        default_dt = np.dtype("float32") if self.dtype == np.dtype("float32") else np.dtype("float64")
        tgt_dt = np.dtype(dtype) if dtype is not None else default_dt
        if R == 0 or C == 0:
            if axis is None:
                return _cast_float_reduction(np.nan, tgt_dt)
            ax = axis if axis >= 0 else axis + 2
            return _cast_float_reduction(np.full(C if ax == 0 else R, np.nan, dtype=np.float64), tgt_dt)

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
            return _cast_float_reduction(tot_s / tot_n if tot_n > 0 else np.nan, tgt_dt)

        ax = axis if axis >= 0 else axis + 2
        base_ax = (1 - ax) if self._T else ax
        bR, bC = base._base_rows, base._base_cols
        if base_ax == 1:
            res = np.empty(bR, dtype=np.float64)
            for r0, r1 in base.chunk_ranges(axis=0):
                blk = base[r0:r1].toarray().astype(np.float64, copy=False)
                with np.errstate(invalid="ignore"):
                    res[r0:r1] = np.nanmean(blk, axis=1)
            return _cast_float_reduction(res, tgt_dt)

        col_s = np.zeros(bC, dtype=np.float64)
        col_n = np.zeros(bC, dtype=np.int64)
        for r0, r1 in base.chunk_ranges(axis=0):
            blk = base[r0:r1].toarray().astype(np.float64, copy=False)
            col_n += (~np.isnan(blk)).sum(axis=0)
            col_s += np.nansum(blk, axis=0)
        with np.errstate(divide="ignore", invalid="ignore"):
            m = np.where(col_n > 0, col_s / col_n, np.nan)
        return _cast_float_reduction(m, tgt_dt)

    def mean_var(self: Any, axis: int = 0, *, correction: int | float = 0) -> tuple[np.ndarray, np.ndarray]:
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

        def _layer1_z_sub(sub_m: Any) -> Any:
            p_z = sub_m._pipe.layer1_f64_pipeline(max_value=int(sub_m._store.max_value))
            return self._from_parts(sub_m._store, p_z, row_idx=sub_m._row_idx, col_idx=sub_m._col_idx)

        if base_ax == 0:
            parts_list = [(sub, out_r) for sub, out_r in base._iter_partitions() if len(out_r) > 0]
            mean = np.zeros(base._base_cols, dtype=np.float64)
            ss_centered = np.zeros(base._base_cols, dtype=np.float64)
            tot_l1_col = np.zeros(base._base_cols, dtype=np.float64)
            tot_scale_s2 = np.zeros(base._base_cols, dtype=np.float64)
            n_acc = 0
            for sub, out_r in parts_list:
                nr = len(out_r)
                cv = sub._core_view(force_f64=sub.has_offset)
                z_s1 = np.zeros(base._base_cols, dtype=np.float64)
                z_s2 = np.zeros(base._base_cols, dtype=np.float64)
                M.reduce(cv, nz_only=False, nthreads=nt, col_sum=z_s1, col_sumsq=z_s2)
                z_mean = z_s1 / float(nr)
                z_ss_raw = np.maximum(z_s2 - z_s1 * z_mean, 0.0)
                part_ss = z_ss_raw
                scale_s2 = z_s2
                l1_col_bound = np.sqrt(float(nr) * np.maximum(z_s2, 0.0))
                if sub._pipe.offset is not None:
                    off = sub._pipe.offset
                    off_cs = off.col_sums()
                    l1_col_bound = l1_col_bound + off.col_l1_bounds()
                    raw_part_mean = (z_s1 + off_cs) / float(nr)
                    part_mean = raw_part_mean.copy()
                    scale_s2 = np.maximum(z_s2, (l1_col_bound * l1_col_bound) / float(nr))
                    if nr > 1:
                        z_only = _layer1_z_sub(sub)
                        do2, cross_c = off.centered_col_ss_and_cross(
                            z_only._layer1_rmatmul,
                            lambda gid, B, rs, _z=z_only: self._layer1_group_col_sums(_z, gid, B, rs),
                            z_s1,
                        )
                        scale_s2 = np.maximum(z_s2 + np.maximum(do2, 0.0), (l1_col_bound * l1_col_bound) / float(nr))
                        part_ss = np.maximum(z_ss_raw + do2 + 2.0 * cross_c, 0.0)
                else:
                    raw_part_mean = z_mean
                    part_mean = z_mean.copy()

                if base._base_cols > 0:
                    can_cancel_c = sub._pipe.offset is not None or not sub._pipe.guarantees_nonnegative()
                    mean_cancel_c = (
                        can_cancel_c
                        and np.isfinite(l1_col_bound)
                        & (l1_col_bound > 0.0)
                        & (np.abs(raw_part_mean) * float(nr) <= 1e-3 * l1_col_bound)
                    )
                    var_cancel_c = (
                        (nr > 1)
                        & (((z_s2 > 0.0) & (z_ss_raw <= 1e-3 * z_s2)) | ((scale_s2 > 0.0) & (part_ss <= 1e-3 * scale_s2)))
                    )
                    bad_c = mean_cancel_c | var_cancel_c
                    if bool(np.any(bad_c)):
                        bad_cols = np.flatnonzero(bad_c)
                        nb = len(bad_cols)
                        z_sub_c = _layer1_z_sub(sub)
                        off_c = sub._pipe.offset
                        step_r = max(1, min(nr, (8 << 20) // max(nb * 8, 1)))
                        mu_c = np.where(np.isfinite(part_mean[bad_cols]), part_mean[bad_cols], 0.0)
                        corr_acc_p = np.zeros(nb, dtype=np.float64)
                        for _pass in range(2):
                            accs_p = [_ExactFsumAcc() for _ in range(nb)]
                            s2_d = np.zeros(nb, dtype=np.float64)
                            shifts_c: tuple[np.ndarray, ...] = (
                                (-mu_c[None, :], -corr_acc_p[None, :])
                                if bool(np.any(corr_acc_p != 0.0))
                                else (-mu_c[None, :],)
                            )
                            for r0 in range(0, nr, step_r):
                                r1 = min(r0 + step_r, nr)
                                d_hi, d_lo = _eval_block_106(
                                    z_sub_c, off_c, r0, r1, bad_cols, shifts=shifts_c
                                )
                                diff = d_hi + d_lo
                                for j_loc in range(nb):
                                    accs_p[j_loc].add_pair(d_hi[:, j_loc], d_lo[:, j_loc])
                                s2_d += (diff * diff).sum(axis=0)
                            s1_d = np.array([a_j.value() for a_j in accs_p], dtype=np.float64)
                            corr = s1_d / float(nr)
                            if _pass == 0 and bool(
                                np.any(
                                    np.isfinite(corr)
                                    & (
                                        (np.abs(corr) > 1e-4 * np.sqrt(np.maximum(s2_d / float(nr), 0.0)))
                                        | ((s2_d == 0.0) & (corr != 0.0))
                                    )
                                )
                            ):
                                corr_acc_p = corr_acc_p + np.where(np.isfinite(corr), corr, 0.0)
                                continue
                            break
                        if nr > 1:
                            ss_ref = np.where(
                                np.isnan(s2_d), np.nan, np.maximum(s2_d - (s1_d * s1_d) / float(nr), 0.0)
                            )
                            part_ss[bad_cols] = ss_ref
                        pm_hi, pm_lo = _two_sum_add(mu_c, np.zeros_like(mu_c), corr_acc_p)
                        pm_hi, pm_lo = _two_sum_add(pm_hi, pm_lo, corr)
                        part_mean[bad_cols] = pm_hi + pm_lo

                    tot_l1_col = tot_l1_col + l1_col_bound
                    tot_scale_s2 = tot_scale_s2 + np.maximum(
                        scale_s2, float(nr) * np.where(np.isfinite(part_mean), part_mean * part_mean, 0.0)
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
                any_signed_mv = any(
                    sub_p._pipe.offset is not None or not sub_p._pipe.guarantees_nonnegative()
                    for sub_p, _ in parts_list
                )
                x_mean_cancel = (
                    any_signed_mv
                    and np.isfinite(tot_l1_col)
                    & (tot_l1_col > 0.0)
                    & (np.abs(mean) * float(n_acc) <= 1e-3 * tot_l1_col)
                )
                x_var_cancel = (
                    (n_acc > 1)
                    & np.isfinite(tot_scale_s2)
                    & (tot_scale_s2 > 0.0)
                    & (ss_centered <= 1e-3 * tot_scale_s2)
                )
                x_bad = x_mean_cancel | x_var_cancel
                if bool(np.any(x_bad)):
                    bad_cols = np.flatnonzero(x_bad)
                    nb = len(bad_cols)
                    part_z_offs = [
                        (_layer1_z_sub(sub_p), sub_p._pipe.offset, len(out_rp)) for sub_p, out_rp in parts_list
                    ]
                    mu_c = np.where(np.isfinite(mean[bad_cols]), mean[bad_cols], 0.0)
                    corr_acc = np.zeros(nb, dtype=np.float64)
                    for _pass in range(2):
                        accs_m = [_ExactFsumAcc() for _ in range(nb)]
                        s2_d = np.zeros(nb, dtype=np.float64)
                        shifts_x: tuple[np.ndarray, ...] = (
                            (-mu_c[None, :], -corr_acc[None, :])
                            if bool(np.any(corr_acc != 0.0))
                            else (-mu_c[None, :],)
                        )
                        for z_sub_p, off_p, nr_p in part_z_offs:
                            step_r = max(1, min(nr_p, (8 << 20) // max(nb * 8, 1)))
                            for r0 in range(0, nr_p, step_r):
                                r1 = min(r0 + step_r, nr_p)
                                d_hi, d_lo = _eval_block_106(z_sub_p, off_p, r0, r1, bad_cols, shifts=shifts_x)
                                diff = d_hi + d_lo
                                for j_loc in range(nb):
                                    accs_m[j_loc].add_pair(d_hi[:, j_loc], d_lo[:, j_loc])
                                s2_d += (diff * diff).sum(axis=0)
                        s1_d = np.array([a_j.value() for a_j in accs_m], dtype=np.float64)
                        corr = s1_d / float(n_acc)
                        if _pass == 0 and bool(
                            np.any(
                                np.isfinite(corr)
                                & (
                                    (np.abs(corr) > 1e-4 * np.sqrt(np.maximum(s2_d / float(n_acc), 0.0)))
                                    | ((s2_d == 0.0) & (corr != 0.0))
                                )
                            )
                        ):
                            corr_acc = corr_acc + np.where(np.isfinite(corr), corr, 0.0)
                            continue
                        break
                    if n_acc > 1:
                        ss_centered[bad_cols] = np.where(
                            np.isnan(s2_d), np.nan, np.maximum(s2_d - (s1_d * s1_d) / float(n_acc), 0.0)
                        )
                    m_hi, m_lo = _two_sum_add(mu_c, np.zeros_like(mu_c), corr_acc)
                    m_hi, m_lo = _two_sum_add(m_hi, m_lo, corr)
                    mean[bad_cols] = m_hi + m_lo
        else:
            mean = np.zeros(base._base_rows, dtype=np.float64)
            ss_centered = np.zeros(base._base_rows, dtype=np.float64)
            bC = base._base_cols
            bC_f = float(bC)
            for sub, out_r in base._iter_partitions():
                nr = len(out_r)
                if nr == 0:
                    continue
                cv = sub._core_view(force_f64=sub.has_offset)
                z_rs = np.zeros(nr, dtype=np.float64)
                z_rss = np.zeros(nr, dtype=np.float64)
                M.reduce(cv, nz_only=False, nthreads=nt, row_sum=z_rs, row_sumsq=z_rss)
                z_rmean = z_rs / bC_f
                z_rss_raw = np.maximum(z_rss - z_rs * z_rmean, 0.0)
                part_rss = z_rss_raw
                scale_rss = z_rss
                l1_row_bound = np.sqrt(bC_f * np.maximum(z_rss, 0.0))
                if sub._pipe.offset is not None:
                    off = sub._pipe.offset
                    l1_row_bound = l1_row_bound + off.row_l1_bounds()
                    part_rmean = (z_rs + off.row_sums()) / bC_f
                    if bC > 1:
                        z_only = _layer1_z_sub(sub)
                        do2_r, cross_r = off.centered_row_ss_and_cross(z_only._layer1_matmul, z_rs)
                        scale_rss = np.maximum(z_rss + np.maximum(do2_r, 0.0), (l1_row_bound * l1_row_bound) / bC_f)
                        part_rss = np.maximum(z_rss_raw + do2_r + 2.0 * cross_r, 0.0)
                else:
                    part_rmean = z_rmean

                if nr > 0 and bC > 0:
                    can_cancel_r = sub._pipe.offset is not None or not sub._pipe.guarantees_nonnegative()
                    mean_cancel_r = (
                        can_cancel_r
                        and np.isfinite(l1_row_bound)
                        & (l1_row_bound > 0.0)
                        & (np.abs(part_rmean) * bC_f <= 1e-3 * l1_row_bound)
                    )
                    var_cancel_r = (
                        (bC > 1)
                        & (((z_rss > 0.0) & (z_rss_raw <= 1e-3 * z_rss)) | ((scale_rss > 0.0) & (part_rss <= 1e-3 * scale_rss)))
                    )
                    bad_r = mean_cancel_r | var_cancel_r
                    if bool(np.any(bad_r)):
                        bad_rows = np.flatnonzero(bad_r)
                        nbr = len(bad_rows)
                        z_sub_r = _layer1_z_sub(sub)[bad_rows, :]
                        off_r = None if sub._pipe.offset is None else sub._pipe.offset.slice(bad_rows, None)
                        step_br = max(1, min(nbr, (8 << 20) // max(bC * 8, 1)))
                        for i0 in range(0, nbr, step_br):
                            i1 = min(i0 + step_br, nbr)
                            sl_idx = bad_rows[i0:i1]
                            mu_r = np.where(np.isfinite(part_rmean[sl_idx]), part_rmean[sl_idx], 0.0)
                            corr_acc_r = np.zeros(i1 - i0, dtype=np.float64)
                            for _pass in range(2):
                                shifts_r: tuple[np.ndarray, ...] = (
                                    (-mu_r[:, None], -corr_acc_r[:, None])
                                    if bool(np.any(corr_acc_r != 0.0))
                                    else (-mu_r[:, None],)
                                )
                                d_hi, d_lo = _eval_block_106(z_sub_r, off_r, i0, i1, shifts=shifts_r)
                                diff = d_hi + d_lo
                                s1_d = np.empty(i1 - i0, dtype=np.float64)
                                for k_loc in range(i1 - i0):
                                    r_acc = _ExactFsumAcc()
                                    r_acc.add_pair(d_hi[k_loc], d_lo[k_loc])
                                    s1_d[k_loc] = r_acc.value()
                                s2_d = (diff * diff).sum(axis=1)
                                corr = s1_d / bC_f
                                if _pass == 0 and bool(
                                    np.any(
                                        np.isfinite(corr)
                                        & (
                                            (np.abs(corr) > 1e-4 * np.sqrt(np.maximum(s2_d / bC_f, 0.0)))
                                            | ((s2_d == 0.0) & (corr != 0.0))
                                        )
                                    )
                                ):
                                    corr_acc_r = corr_acc_r + np.where(np.isfinite(corr), corr, 0.0)
                                    continue
                                break
                            if bC > 1:
                                part_rss[sl_idx] = np.where(
                                    np.isnan(s2_d), np.nan, np.maximum(s2_d - (s1_d * s1_d) / bC_f, 0.0)
                                )
                            rm_hi, rm_lo = _two_sum_add(mu_r, np.zeros_like(mu_r), corr_acc_r)
                            rm_hi, rm_lo = _two_sum_add(rm_hi, rm_lo, corr)
                            part_rmean[sl_idx] = rm_hi + rm_lo

                mean[out_r] = part_rmean
                ss_centered[out_r] = part_rss

        dof = denom_n - float(correction)
        if dof <= 0.0:
            var = np.full(out_len, np.nan, dtype=np.float64)
        else:
            var = ss_centered / dof
        return mean, var

    def var(
        self: Any,
        axis: int | None = None,
        dtype=None,
        out: np.ndarray | None = None,
        ddof: int | float = 0,
        keepdims: bool = False,
    ):
        R, C = self.shape
        tgt_dt = np.dtype(dtype) if dtype is not None else np.dtype("float64")
        if axis is None:
            if self._T:
                val_t = self.T.var(axis=None, dtype=np.float64, ddof=ddof, keepdims=False)
                return self._wrap_axis_result(_cast_float_reduction(val_t, tgt_dt), None, (R, C), keepdims, out)
            n_tot = R * C
            dof = n_tot - float(ddof)
            if n_tot == 0 or dof <= 0:
                return self._wrap_axis_result(_cast_float_reduction(np.nan, tgt_dt), None, (R, C), keepdims, out)
            from ._transforms import _center_2pass

            m_row, v_row = self.mean_var(axis=1, correction=0)
            d_mr = _center_2pass(m_row, axis=0)
            ss_between = float((d_mr * d_mr).sum() * C)
            ss_all = float(v_row.sum() * C) + ss_between
            m_all_g = float(math.fsum(m_row)) / float(R) if bool(np.all(np.isfinite(m_row))) else float(m_row.mean())
            off_energy = 0.0
            if self.has_offset:
                for sub_e, _ in self._base_matrix()._iter_partitions():
                    if sub_e._pipe.offset is not None and C > 0:
                        l1_e = sub_e._pipe.offset.row_l1_bounds()
                        off_energy += float((l1_e * l1_e).sum()) / float(C)
            ref_energy = (
                max(ss_all, 0.0)
                + float(C) * float((m_row * m_row).sum())
                + float(n_tot) * (m_all_g * m_all_g)
                + off_energy
            )
            if math.isfinite(m_all_g) and ref_energy > 0.0 and max(ss_all, 0.0) <= 1e-4 * ref_energy:
                from . import _memory

                base_g = self._base_matrix()
                bR_g, bC_g = base_g._base_rows, base_g._base_cols
                parts_g = [(sub_g, out_rg) for sub_g, out_rg in base_g._iter_partitions() if len(out_rg) > 0]
                z_subs: list[tuple[Any, OffsetTerm | None, int]] = []
                for sub_g, out_rg in parts_g:
                    nr_g = len(out_rg)
                    p_zg = sub_g._pipe.layer1_f64_pipeline(max_value=int(sub_g._store.max_value))
                    z_mat_g = self._from_parts(sub_g._store, p_zg, row_idx=sub_g._row_idx, col_idx=sub_g._col_idx)
                    z_subs.append((z_mat_g, sub_g._pipe.offset, nr_g))

                global_mu = m_all_g
                corr_acc = 0.0
                step_g = max(1, min(bR_g, _memory.chunk_bytes(8 << 20) // max(bC_g * 8, 1)))
                for _pass_g in range(2):
                    s1_acc = _ExactFsumAcc()
                    s2_g = 0.0
                    shifts_g: tuple[float, ...] = (-global_mu, -corr_acc) if corr_acc != 0.0 else (-global_mu,)
                    for z_mat_g, off_g, nr_g in z_subs:
                        for r0_g in range(0, nr_g, step_g):
                            r1_g = min(r0_g + step_g, nr_g)
                            d_hi, d_lo = _eval_block_106(z_mat_g, off_g, r0_g, r1_g, shifts=shifts_g)
                            diff_g = d_hi + d_lo
                            s1_acc.add_pair(d_hi, d_lo)
                            s2_g += float((diff_g * diff_g).sum())
                    s1_g = s1_acc.value()
                    corr_g = s1_g / float(n_tot)
                    if (
                        _pass_g == 0
                        and math.isfinite(corr_g)
                        and (
                            abs(corr_g) > 1e-4 * math.sqrt(max(s2_g / float(n_tot), 0.0))
                            or (s2_g == 0.0 and corr_g != 0.0)
                        )
                    ):
                        corr_acc += corr_g
                        continue
                    break
                ss_all = float("nan") if math.isnan(s2_g) else max(s2_g - (s1_g * s1_g) / float(n_tot), 0.0)
            val = _cast_float_reduction(max(ss_all, 0.0) / dof if not math.isnan(ss_all) else np.nan, tgt_dt)
            return self._wrap_axis_result(val, None, (R, C), keepdims, out)
        _, v = self.mean_var(axis=axis, correction=ddof)
        return self._wrap_axis_result(_cast_float_reduction(v, tgt_dt), axis, (R, C), keepdims, out)

    def std(
        self: Any,
        axis: int | None = None,
        dtype=None,
        out: np.ndarray | None = None,
        ddof: int | float = 0,
        keepdims: bool = False,
    ):
        v = self.var(axis=axis, dtype=np.float64, ddof=ddof, keepdims=False)
        s = np.sqrt(v)
        tgt_dt = np.dtype(dtype) if dtype is not None else np.dtype("float64")
        return self._wrap_axis_result(_cast_float_reduction(s, tgt_dt), axis, self.shape, keepdims, out)

    def _extrema(
        self: Any, is_max: bool, axis: int | None = None, keepdims: bool = False, out: np.ndarray | None = None
    ):
        R, C = self.shape
        if R == 0 or C == 0:
            raise ValueError(f"zero-size SSCMMatrix {self.shape} has no {'maximum' if is_max else 'minimum'}")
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
                    cv = sub._core_view(force_f64=False)
                    sub_ext = np.empty(len(out_r), dtype=np.float64)
                    if is_max:
                        M.reduce(cv, nz_only=False, nthreads=nt, row_max=sub_ext)
                    else:
                        M.reduce(cv, nz_only=False, nthreads=nt, row_min=sub_ext)
                    res[out_r] = sub_ext
                return self._wrap_axis_result(res.astype(self.dtype, copy=False), ax, (R, C), keepdims, out)

            res = np.full(bC, -np.inf if is_max else np.inf, dtype=np.float64)
            for sub, _ in base._iter_partitions():
                cv = sub._core_view(force_f64=False)
                sub_ext = np.empty(bC, dtype=np.float64)
                if is_max:
                    M.reduce(cv, nz_only=False, nthreads=nt, col_max=sub_ext)
                    np.maximum(res, sub_ext, out=res)
                else:
                    M.reduce(cv, nz_only=False, nthreads=nt, col_min=sub_ext)
                    np.minimum(res, sub_ext, out=res)
            return self._wrap_axis_result(res.astype(self.dtype, copy=False), ax, (R, C), keepdims, out)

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

    def min(self: Any, axis: int | None = None, out: np.ndarray | None = None, keepdims: bool = False):
        return self._extrema(False, axis=axis, keepdims=keepdims, out=out)

    def max(self: Any, axis: int | None = None, out: np.ndarray | None = None, keepdims: bool = False):
        return self._extrema(True, axis=axis, keepdims=keepdims, out=out)

    def row_topn_sums(self: Any, ns: Sequence[int] | np.ndarray) -> np.ndarray:
        """Compute per-row cumulative sums of the top-`n` largest values for each `n` in `ns` (`float64[R, len(ns)]`)."""
        if self._T:
            raise ValueError("row_topn_sums operates on rows of an un-transposed SSCMMatrix")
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
            cv = sub._core_view(force_f64=False)
            sub_out = np.zeros((len(out_r), len(ns_arr)), dtype=np.float64)
            M.row_topn(cv, ns_arr, nt, sub_out)
            out[out_r] = sub_out
        return out

    def group_reduce(
        self: Any,
        codes: np.ndarray | Sequence[int],
        n_groups: int,
        *,
        clip_hi: np.ndarray | None = None,
        clip_per_group: bool | None = None,
        nnz: bool = True,
        sum: bool = True,  # noqa: A002
        sumsq: bool = True,
    ) -> dict[str, np.ndarray]:
        """Grouped per-column `nnz`, `sum`, and `sumsq` across row group `codes` (`-1` ignored)."""
        want_nnz = bool(nnz)
        want_sum = bool(sum)
        want_sumsq = bool(sumsq)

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

        if self._T and not self.has_offset:
            # Sparse `O(nnz)` transposed evaluation: rows of `base` (`shape = (C, R)`) are columns `0 .. C - 1`
            # of `self`, and CSR column indices within each `base` row are row indices `0 .. R - 1` of `self`.
            # Clipping applies strictly to stored slots and obeys `nz_only = (eval_mode != EVAL_RAW)`, matching
            # `sscm_group_accum_one` in `ops_reduce.h` across positive, zero, and negative caps.
            base = self._base_matrix()
            signed_tr = not base._guarantees_nonnegative() or (
                clip_arr is not None and bool(np.any(clip_arr < 0.0))
            )
            step_c = 1024
            for c0 in range(0, C, step_c):
                c1 = min(c0 + step_c, C)
                sub_b = base[c0:c1]
                part_tuples = (
                    [(sub_b, np.arange(c1 - c0, dtype=np.int64))]
                    if sub_b._multi is None
                    else list(sub_b._iter_partitions())
                )
                for p_sub, out_c in part_tuples:
                    if len(out_c) == 0:
                        continue
                    p_nz_only = p_sub._pipe.eval_mode != M.EVAL_RAW
                    p_ip, p_idx, p_dat = p_sub._tocsr_raw(indptr_int64=True)
                    p_dat_f = p_dat.astype(np.float64, copy=False)
                    for loc_i, rel_c in enumerate(out_c):
                        p0, p1 = int(p_ip[loc_i]), int(p_ip[loc_i + 1])
                        if p0 >= p1:
                            continue
                        co = c0 + int(rel_c)
                        g_codes = c_arr[p_idx[p0:p1]]
                        valid_m = (g_codes >= 0) & (g_codes < K)
                        if not np.any(valid_m):
                            continue
                        g_v = g_codes[valid_m]
                        val_v = p_dat_f[p0:p1][valid_m]
                        if clip_arr is not None:
                            hi_v = clip_arr[g_v, co] if clip_per_group else clip_arr[co]
                            val_v = np.minimum(val_v, hi_v)
                        if out_nnz is not None:
                            g_cnt = g_v[val_v != 0.0] if p_nz_only else g_v
                            if len(g_cnt) > 0:
                                out_nnz[:, co] += np.bincount(g_cnt, minlength=K)[:K]
                        if out_sum is not None:
                            s_co = np.bincount(g_v, weights=val_v, minlength=K)[:K]
                            if signed_tr:
                                abs_co = np.bincount(g_v, weights=np.abs(val_v), minlength=K)[:K]
                                bad_g = np.isfinite(abs_co) & (abs_co > 0.0) & (np.abs(s_co) <= 1e-3 * abs_co)
                                if bool(np.any(bad_g)):
                                    for g_idx in np.flatnonzero(bad_g):
                                        gv_sub = val_v[g_v == g_idx]
                                        s_co[g_idx] = (
                                            math.fsum(gv_sub)
                                            if bool(np.all(np.isfinite(gv_sub)))
                                            else float(gv_sub.sum())
                                        )
                            out_sum[:, co] += s_co
                        if out_sumsq is not None:
                            out_sumsq[:, co] += np.bincount(g_v, weights=val_v * val_v, minlength=K)[:K]
        elif self.has_offset:
            # Offset-bearing views (both normal and transposed) accumulate over bounded 106-bit blocks so requesting
            # subsets of `(nnz, sum, sumsq)` never changes the remaining outputs or suffers cancellation.
            from . import _memory

            if self._T:
                base = self._base_matrix()
                sum_hi_t = np.zeros((K, C), dtype=np.float64) if want_sum else None
                sum_lo_t = np.zeros((K, C), dtype=np.float64) if want_sum else None
                sum_abs_t = np.zeros((K, C), dtype=np.float64) if want_sum else None
                step_c = max(1, min(C, _memory.chunk_bytes(8 << 20) // max(R * 8, 1)))
                for c0 in range(0, C, step_c):
                    c1 = min(c0 + step_c, C)
                    sub_b = base[c0:c1]
                    nc_blk = c1 - c0
                    d_hi_t = np.empty((R, nc_blk), dtype=np.float64)
                    d_lo_t = np.empty((R, nc_blk), dtype=np.float64)
                    for p_sub, out_c in sub_b._iter_partitions():
                        if len(out_c) == 0:
                            continue
                        p_z = p_sub._pipe.layer1_f64_pipeline(max_value=int(p_sub._store.max_value))
                        z_p = self._from_parts(p_sub._store, p_z, row_idx=p_sub._row_idx, col_idx=p_sub._col_idx)
                        ph, pl = _eval_block_106(z_p, p_sub._pipe.offset, 0, len(out_c))
                        d_hi_t[:, out_c] = ph.T
                        d_lo_t[:, out_c] = pl.T
                    val_blk = d_hi_t + d_lo_t
                    csel = slice(c0, c1)
                    for g in range(K):
                        gm = c_arr == g
                        if not np.any(gm):
                            continue
                        g_hi = d_hi_t[gm]
                        g_lo = d_lo_t[gm]
                        g_val = val_blk[gm]
                        if clip_arr is not None:
                            hi_lim = (clip_arr[g] if clip_per_group else clip_arr)[csel]
                            clipped = g_val > hi_lim
                            if np.any(clipped):
                                g_val = np.minimum(g_val, hi_lim)
                                g_hi = np.where(clipped, g_val, g_hi)
                                g_lo = np.where(clipped, 0.0, g_lo)
                        if out_nnz is not None:
                            out_nnz[g, csel] += np.count_nonzero(g_val, axis=0)
                        if sum_hi_t is not None and sum_lo_t is not None and sum_abs_t is not None:
                            sum_abs_t[g, csel] += np.abs(g_hi).sum(axis=0) + np.abs(g_lo).sum(axis=0)
                            for k_loc in range(g_hi.shape[0]):
                                sum_hi_t[g, csel], sum_lo_t[g, csel] = _two_sum_add(
                                    sum_hi_t[g, csel], sum_lo_t[g, csel], g_hi[k_loc]
                                )
                                sum_hi_t[g, csel], sum_lo_t[g, csel] = _two_sum_add(
                                    sum_hi_t[g, csel], sum_lo_t[g, csel], g_lo[k_loc]
                                )
                        if out_sumsq is not None:
                            out_sumsq[g, csel] += (g_val * g_val).sum(axis=0)
                if out_sum is not None and sum_hi_t is not None and sum_lo_t is not None and sum_abs_t is not None:
                    out_sum[:] = sum_hi_t + sum_lo_t
                    deep_t = (
                        np.isfinite(sum_abs_t) & (sum_abs_t > 0.0) & (np.abs(out_sum) <= 1e-3 * sum_abs_t)
                    )
                    if bool(np.any(deep_t)):
                        bad_c_any = np.flatnonzero(np.any(deep_t, axis=0))
                        for co in bad_c_any:
                            sub_co = base[int(co) : int(co) + 1]
                            p_sub0, _ = next(sub_co._iter_partitions())
                            pz0 = p_sub0._pipe.layer1_f64_pipeline(max_value=int(p_sub0._store.max_value))
                            zp0 = self._from_parts(
                                p_sub0._store, pz0, row_idx=p_sub0._row_idx, col_idx=p_sub0._col_idx
                            )
                            ph0, pl0 = _eval_block_106(zp0, p_sub0._pipe.offset, 0, 1)
                            ch0, cl0 = ph0[0], pl0[0]
                            for g in np.flatnonzero(deep_t[:, co]):
                                gm = c_arr == g
                                gh_c, gl_c = ch0[gm], cl0[gm]
                                if clip_arr is not None:
                                    hi_s = float(clip_arr[g, co] if clip_per_group else clip_arr[co])
                                    gv_c = gh_c + gl_c
                                    clp_c = gv_c > hi_s
                                    if np.any(clp_c):
                                        gv_c = np.minimum(gv_c, hi_s)
                                        gh_c = np.where(clp_c, gv_c, gh_c)
                                        gl_c = np.where(clp_c, 0.0, gl_c)
                                acc_c = _ExactFsumAcc()
                                acc_c.add_pair(gh_c, gl_c)
                                out_sum[g, co] = acc_c.value()
            else:

                fast_sum_done = False
                off_cur = self._pipe.offset if self._multi is None else None
                if off_cur is not None and clip_arr is None and want_sum and not want_nnz and not want_sumsq:
                    p_z = self._pipe.layer1_f64_pipeline(max_value=int(self._store.max_value))
                    cv = p_z.build_core_view(
                        self._store.core, R, C, self._row_idx, self._col_idx, force_f64=True
                    )
                    z_sum = np.zeros((K, C), dtype=np.float64)
                    z_sumsq = np.zeros((K, C), dtype=np.float64)
                    M.group_reduce(cv, c_arr, K, None, False, False, get_num_threads(), None, z_sum, z_sumsq)
                    off_gsum = _offset_group_sums(off_cur, c_arr, K, C)
                    cand_sum = z_sum + off_gsum
                    valid_all = (c_arr >= 0) & (c_arr < K)
                    n_g = (
                        np.bincount(c_arr[valid_all], minlength=K)[:K].astype(np.float64)[:, None]
                        if np.any(valid_all)
                        else np.zeros((K, 1), dtype=np.float64)
                    )
                    z_l1 = np.sqrt(n_g * np.maximum(z_sumsq, 0.0))
                    off_l1_tot = off_cur.col_l1_bounds()[None, :]
                    l1_ub = z_l1 + off_l1_tot
                    cancel_any = bool(
                        np.any(np.isfinite(l1_ub) & (l1_ub > 0.0) & (np.abs(cand_sum) <= 1e-3 * l1_ub))
                    )
                    if not cancel_any and out_sum is not None:
                        out_sum[:] = cand_sum
                        fast_sum_done = True

                if not fast_sum_done:
                    sum_hi = np.zeros((K, C), dtype=np.float64) if want_sum else None
                    sum_lo = np.zeros((K, C), dtype=np.float64) if want_sum else None
                    sum_abs = np.zeros((K, C), dtype=np.float64) if want_sum else None
                    step_r = max(1, min(R, _memory.chunk_bytes(8 << 20) // max(C * 8, 1)))
                    for sub, out_r in self._iter_partitions():
                        nr = len(out_r)
                        if nr == 0:
                            continue
                        part_codes = c_arr[out_r]
                        if not np.any((part_codes >= 0) & (part_codes < K)):
                            continue
                        p_z = sub._pipe.layer1_f64_pipeline(max_value=int(sub._store.max_value))
                        z_sub = self._from_parts(
                            sub._store, p_z, row_idx=sub._row_idx, col_idx=sub._col_idx
                        )
                        off_sub = sub._pipe.offset
                        for r0 in range(0, nr, step_r):
                            r1 = min(r0 + step_r, nr)
                            sub_codes = part_codes[r0:r1]
                            if not np.any((sub_codes >= 0) & (sub_codes < K)):
                                continue
                            d_hi, d_lo = _eval_block_106(z_sub, off_sub, r0, r1)
                            val_blk = d_hi + d_lo
                            for g in range(K):
                                gm = sub_codes == g
                                if not np.any(gm):
                                    continue
                                g_hi = d_hi[gm]
                                g_lo = d_lo[gm]
                                g_val = val_blk[gm]
                                if clip_arr is not None:
                                    hi_lim = clip_arr[g] if clip_per_group else clip_arr
                                    clipped = g_val > hi_lim
                                    if np.any(clipped):
                                        g_val = np.minimum(g_val, hi_lim)
                                        g_hi = np.where(clipped, g_val, g_hi)
                                        g_lo = np.where(clipped, 0.0, g_lo)
                                if out_nnz is not None:
                                    out_nnz[g] += np.count_nonzero(g_val, axis=0)
                                if sum_hi is not None and sum_lo is not None and sum_abs is not None:
                                    sum_abs[g] += np.abs(g_hi).sum(axis=0) + np.abs(g_lo).sum(axis=0)
                                    for k_loc in range(g_hi.shape[0]):
                                        sum_hi[g], sum_lo[g] = _two_sum_add(sum_hi[g], sum_lo[g], g_hi[k_loc])
                                        sum_hi[g], sum_lo[g] = _two_sum_add(sum_hi[g], sum_lo[g], g_lo[k_loc])
                                if out_sumsq is not None:
                                    out_sumsq[g] += (g_val * g_val).sum(axis=0)
                    if out_sum is not None and sum_hi is not None and sum_lo is not None and sum_abs is not None:
                        out_sum[:] = sum_hi + sum_lo
                        deep_cancel = (
                            np.isfinite(sum_abs) & (sum_abs > 0.0) & (np.abs(out_sum) <= 1e-3 * sum_abs)
                        )
                        if bool(np.any(deep_cancel)):
                            for g in range(K):
                                if not bool(np.any(deep_cancel[g])):
                                    continue
                                bcols = np.flatnonzero(deep_cancel[g])
                                nb_g = len(bcols)
                                accs_g = [_ExactFsumAcc() for _ in range(nb_g)]
                                for sub_p, out_rp in self._iter_partitions():
                                    nr_p = len(out_rp)
                                    if nr_p == 0:
                                        continue
                                    pc_p = c_arr[out_rp]
                                    if not np.any(pc_p == g):
                                        continue
                                    pz_p = sub_p._pipe.layer1_f64_pipeline(max_value=int(sub_p._store.max_value))
                                    zs_p = self._from_parts(
                                        sub_p._store, pz_p, row_idx=sub_p._row_idx, col_idx=sub_p._col_idx
                                    )
                                    step_g = max(1, min(nr_p, (8 << 20) // max(nb_g * 8, 1)))
                                    for r0_p in range(0, nr_p, step_g):
                                        r1_p = min(r0_p + step_g, nr_p)
                                        gm_p = pc_p[r0_p:r1_p] == g
                                        if not np.any(gm_p):
                                            continue
                                        dh_p, dl_p = _eval_block_106(zs_p, sub_p._pipe.offset, r0_p, r1_p, bcols)
                                        gh_p, gl_p = dh_p[gm_p], dl_p[gm_p]
                                        if clip_arr is not None:
                                            hi_lim = (clip_arr[g] if clip_per_group else clip_arr)[bcols]
                                            gv_p = gh_p + gl_p
                                            clp = gv_p > hi_lim
                                            if np.any(clp):
                                                gv_p = np.minimum(gv_p, hi_lim)
                                                gh_p = np.where(clp, gv_p, gh_p)
                                                gl_p = np.where(clp, 0.0, gl_p)
                                        for j_loc in range(nb_g):
                                            accs_g[j_loc].add_pair(gh_p[:, j_loc], gl_p[:, j_loc])
                                for j_loc in range(nb_g):
                                    out_sum[g, bcols[j_loc]] = accs_g[j_loc].value()
        else:
            nt = get_num_threads()
            need_cancel_chk = want_sum and not self._guarantees_nonnegative()
            chk_sumsq = out_sumsq if (want_sumsq and out_sumsq is not None) else (
                np.zeros((K, C), dtype=np.float64) if need_cancel_chk else None
            )
            for sub, out_r in self._iter_partitions():
                cv = sub._core_view(force_f64=False)
                nz_only = sub._pipe.eval_mode != M.EVAL_RAW
                p_nnz = np.zeros((K, C), dtype=np.int64) if want_nnz else None
                p_sum = np.zeros((K, C), dtype=np.float64) if want_sum else None
                p_sumsq = np.zeros((K, C), dtype=np.float64) if (want_sumsq or need_cancel_chk) else None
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
                elif chk_sumsq is not None and p_sumsq is not None:
                    chk_sumsq += p_sumsq
            if need_cancel_chk and out_sum is not None and chk_sumsq is not None:
                valid_all = (c_arr >= 0) & (c_arr < K)
                n_g = (
                    np.bincount(c_arr[valid_all], minlength=K)[:K].astype(np.float64)[:, None]
                    if np.any(valid_all)
                    else np.zeros((K, 1), dtype=np.float64)
                )
                l1_ub = np.sqrt(n_g * np.maximum(chk_sumsq, 0.0))
                bad_gc = np.isfinite(l1_ub) & (l1_ub > 0.0) & (np.abs(out_sum) <= 1e-3 * l1_ub)
                if bool(np.any(bad_gc)):
                    for g in range(K):
                        if not bool(np.any(bad_gc[g])):
                            continue
                        bcols = np.flatnonzero(bad_gc[g])
                        nb_g = len(bcols)
                        accs_g = [_ExactFsumAcc() for _ in range(nb_g)]
                        for sub_p, out_rp in self._iter_partitions():
                            nr_p = len(out_rp)
                            if nr_p == 0:
                                continue
                            pc_p = c_arr[out_rp]
                            if not np.any(pc_p == g):
                                continue
                            pz_p = sub_p._pipe.layer1_f64_pipeline(max_value=int(sub_p._store.max_value))
                            zs_p = self._from_parts(
                                sub_p._store, pz_p, row_idx=sub_p._row_idx, col_idx=sub_p._col_idx
                            )
                            step_g = max(1, min(nr_p, (8 << 20) // max(nb_g * 8, 1)))
                            for r0_p in range(0, nr_p, step_g):
                                r1_p = min(r0_p + step_g, nr_p)
                                gm_p = pc_p[r0_p:r1_p] == g
                                if not np.any(gm_p):
                                    continue
                                dh_p, dl_p = _eval_block_106(zs_p, None, r0_p, r1_p, bcols)
                                gh_p, gl_p = dh_p[gm_p], dl_p[gm_p]
                                if clip_arr is not None:
                                    hi_lim = (clip_arr[g] if clip_per_group else clip_arr)[bcols]
                                    gh_p = np.minimum(gh_p, hi_lim)
                                for j_loc in range(nb_g):
                                    accs_g[j_loc].add_pair(gh_p[:, j_loc], gl_p[:, j_loc])
                        for j_loc in range(nb_g):
                            out_sum[g, bcols[j_loc]] = accs_g[j_loc].value()

        res = {}
        if out_nnz is not None:
            res["nnz"] = out_nnz
        if out_sum is not None:
            res["sum"] = out_sum
        if out_sumsq is not None:
            res["sumsq"] = out_sumsq
        return res

    def group_mean_var(
        self: Any,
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
        counts = (
            np.bincount(c_arr[valid], minlength=K)[:K].astype(np.int64)
            if K > 0 and np.any(valid)
            else np.zeros(K, dtype=np.int64)
        )
        if R == 0 or C == 0 or K == 0:
            nan_m = np.full((K, C), np.nan, dtype=np.float64)
            return nan_m, nan_m.copy(), counts

        if self._T or (self.has_offset and self._multi is not None):
            mean = np.full((K, C), np.nan, dtype=np.float64)
            var = np.full((K, C), np.nan, dtype=np.float64)
            for g in np.flatnonzero(counts):
                mean[g], var[g] = self[c_arr == g, :].mean_var(axis=0, correction=correction)
            return mean, var, counts

        if self.has_offset:
            off_cur = self._pipe.offset
            assert off_cur is not None
            mv_s = int(self._store.max_value)
            p_z = (
                TransformPipeline(
                    self._pipe.ops, self._pipe.r_post, self._pipe.c_post, None, self._pipe.dtype
                )
                ._materialize_quantization(max_value=mv_s)
                .with_dtype(np.dtype("float64"), max_value=mv_s)
            )
            z_only = self._from_parts(self._store, p_z, row_idx=self._row_idx, col_idx=self._col_idx)
            c_const = off_cur.is_constant_across_rows() if hasattr(off_cur, "is_constant_across_rows") else None
            if c_const is not None:
                z_mean, z_var, _ = z_only.group_mean_var(c_arr, K, correction=correction)
                c_row = np.asarray(c_const, dtype=np.float64)[None, :]
                mean = np.where(counts[:, None] > 0, z_mean + c_row, np.nan)
                var = z_var.copy()
                c_abs = np.abs(c_row[0])
                for g in range(K):
                    if int(counts[g]) == 0:
                        continue
                    scale_m = np.abs(z_mean[g]) + c_abs
                    bad_c = np.isfinite(scale_m) & (scale_m > 0.0) & (np.abs(mean[g]) <= 1e-3 * scale_m)
                    if bool(np.any(bad_c)):
                        bad_cols = np.flatnonzero(bad_c)
                        rows_g = np.flatnonzero(c_arr == g)
                        mean[g, bad_cols], var[g, bad_cols] = self[rows_g, :][:, bad_cols].mean_var(
                            axis=0, correction=correction
                        )
                return mean, var, counts

            red_z = z_only.group_reduce(c_arr, K, nnz=False, sum=True, sumsq=True)
            z_s1 = red_z["sum"]
            z_s2 = red_z["sumsq"]
            mean = np.full((K, C), np.nan, dtype=np.float64)
            var = np.full((K, C), np.nan, dtype=np.float64)

            for g in range(K):
                ng = int(counts[g])
                if ng == 0:
                    continue
                rows_g = np.flatnonzero(c_arr == g)
                off_g = (
                    off_cur.slice(rows_g, None, trusted=True)
                    if isinstance(off_cur, GroupOffset | CompositeOffset)
                    else off_cur.slice(rows_g, None)
                )
                ng_f = float(ng)
                z_mg = z_s1[g] / ng_f
                mean[g] = z_mg + off_g.col_sums() / ng_f
                l1_g = np.sqrt(ng_f * np.maximum(z_s2[g], 0.0)) + off_g.col_l1_bounds()
                mean_cancel_g = np.isfinite(l1_g) & (l1_g > 0.0) & (np.abs(mean[g]) * ng_f <= 1e-3 * l1_g)
                dof_g = ng_f - float(correction)
                var_cancel_g = np.zeros(C, dtype=bool)
                if dof_g > 0.0:
                    if ng == 1:
                        var[g] = 0.0
                    else:
                        ss_g = np.maximum(z_s2[g] - z_s1[g] * z_mg, 0.0)
                        z_g = z_only[rows_g]
                        do2_g, cross_g = off_g.centered_col_ss_and_cross(
                            z_g._layer1_rmatmul,
                            lambda gid, B, rs, _zg=z_g: self._layer1_group_col_sums(_zg, gid, B, rs),
                            z_s1[g],
                        )
                        tot_ss_g = np.maximum(ss_g + do2_g + 2.0 * cross_g, 0.0)
                        var[g] = tot_ss_g / dof_g
                        scale_s2_g = np.maximum(
                            z_s2[g] + np.maximum(do2_g, 0.0), (l1_g * l1_g) / ng_f
                        )
                        var_cancel_g = (
                            ((z_s2[g] > 0.0) & (ss_g <= 1e-3 * z_s2[g]))
                            | ((scale_s2_g > 0.0) & (tot_ss_g <= 1e-3 * scale_s2_g))
                        )
                bad_c = mean_cancel_g | var_cancel_g
                if bool(np.any(bad_c)):
                    bad_cols = np.flatnonzero(bad_c)
                    mean[g, bad_cols], var[g, bad_cols] = self[rows_g, :][:, bad_cols].mean_var(
                        axis=0, correction=correction
                    )
            return mean, var, counts

        red = self.group_reduce(c_arr, K, nnz=False, sum=True, sumsq=True)
        s1 = red["sum"]
        s2 = red["sumsq"]
        cnt_col = counts[:, None].astype(np.float64)
        with np.errstate(divide="ignore", invalid="ignore"):
            mean = np.where(cnt_col > 0.0, s1 / cnt_col, np.nan)
            dof = cnt_col - float(correction)
            ss = np.maximum(s2 - s1 * mean, 0.0)
            var = np.where(dof > 0.0, ss / dof, np.nan)
        signed_l1 = not self._guarantees_nonnegative()
        for g in range(K):
            ng = int(counts[g])
            if ng == 0:
                continue
            bad_c = ((s2[g] > 0.0) & (ss[g] <= 1e-3 * s2[g])) if ng > 1 else np.zeros(C, dtype=bool)
            if signed_l1:
                l1_g = np.sqrt(float(ng) * np.maximum(s2[g], 0.0))
                bad_c = bad_c | (np.isfinite(l1_g) & (l1_g > 0.0) & (np.abs(s1[g]) <= 1e-3 * l1_g))
            if bool(np.any(bad_c)):
                bad_cols = np.flatnonzero(bad_c)
                rows_g = np.flatnonzero(c_arr == g)
                mean[g, bad_cols], var[g, bad_cols] = self[rows_g, :][:, bad_cols].mean_var(
                    axis=0, correction=correction
                )
        return mean, var, counts
