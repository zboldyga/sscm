"""Fused reductions, moments, grouped statistics, top-N, and Wilcoxon mixin (`SSCMStatsMixin`)."""

from __future__ import annotations

from collections.abc import Sequence
from typing import Any, Literal

import numpy as np

from . import _memory
from ._lib import M
from ._threads import get_num_threads
from ._transforms import CompositeOffset, GroupOffset, LowRankOffset, OffsetTerm, TransformPipeline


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
    """Mixin providing reductions, moments (`mean_var`, `group_mean_var`), `row_topn`, `wilcoxon`, and `scan_raw`."""

    def _layer1_group_col_sums(
        self: Any, sub_mat: Any, group_id: np.ndarray, n_groups: int, row_scale: np.ndarray | None
    ) -> np.ndarray:
        """Compute `sum_{i: group_id[i] == b} row_scale[i] * Z[i, :]` (`float64[n_groups, C]`) in 1 C pass."""
        assert not sub_mat._T and sub_mat._multi is None
        if n_groups == 0 or sub_mat._base_rows == 0 or sub_mat._base_cols == 0:
            return np.zeros((n_groups, sub_mat._base_cols), dtype=np.float64)
        p_z = TransformPipeline(sub_mat._pipe.ops, sub_mat._pipe.r_post, sub_mat._pipe.c_post, None, np.dtype("float64"))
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
    def _wrap_axis_result(
        val, axis: int | None, shape: tuple[int, int], keepdims: bool, out: np.ndarray | None = None
    ):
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
                if base_ax == 1 and (base._store.tile_rows == 1 or "row_nnz_stored" in base._store.__dict__):
                    cn = base._store.cell_nnz if base._row_idx is None else base._store.cell_nnz[base._row_idx]
                    return cn.astype(np.int64)
                if base_ax == 0 and base._row_idx is None and base._store.gene_nnz_exact:
                    return base._store.gene_nnz.astype(np.int64)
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

        if not self.has_offset and self._multi is None:
            if (row_min or row_max or col_min or col_max) and (R == 0 or C == 0):
                raise ValueError(f"zero-size SSCMMatrix {self.shape} has no minimum/maximum")
            cv = self._core_view(force_f64=True)
            nz_only = self._pipe.eval_mode != M.EVAL_RAW
            nt = get_num_threads()
            rs = np.zeros(R, dtype=np.float64) if row_sum else None
            rss = np.zeros(R, dtype=np.float64) if row_sumsq else None
            rn = np.zeros(R, dtype=np.int64) if row_nnz else None
            rmin = np.empty(R, dtype=np.float64) if row_min else None
            rmax = np.empty(R, dtype=np.float64) if row_max else None
            cs = np.zeros(C, dtype=np.float64) if col_sum else None
            css = np.zeros(C, dtype=np.float64) if col_sumsq else None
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
            for k, arr in (
                ("row_sum", rs),
                ("row_sumsq", rss),
                ("row_nnz", rn),
                ("row_min", rmin),
                ("row_max", rmax),
                ("col_sum", cs),
                ("col_sumsq", css),
                ("col_nnz", cn),
                ("col_min", cmin),
                ("col_max", cmax),
            ):
                if arr is not None:
                    out[k] = arr
            return out

        # Multi-pipeline or offset-bearing fallback delegating to exact methods
        if row_sum or row_sumsq:
            rm, rv = self.mean_var(axis=1, correction=0)
            s1_r = rm * float(C) if C > 0 else np.zeros(R, dtype=np.float64)
            if row_sum:
                out["row_sum"] = s1_r
            if row_sumsq:
                out["row_sumsq"] = (rv + rm * rm) * float(C) if C > 0 else np.zeros(R, dtype=np.float64)
        if row_nnz:
            out["row_nnz"] = self.axis_nnz(axis=1)
        if row_min:
            out["row_min"] = np.asarray(self.min(axis=1), dtype=np.float64)
        if row_max:
            out["row_max"] = np.asarray(self.max(axis=1), dtype=np.float64)
        if col_sum or col_sumsq:
            cm, cv_arr = self.mean_var(axis=0, correction=0)
            s1_c = cm * float(R) if R > 0 else np.zeros(C, dtype=np.float64)
            if col_sum:
                out["col_sum"] = s1_c
            if col_sumsq:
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

        # Fast O(n_tile_rows / N) metadata shortcut for untransformed counts without column subsetting
        if (
            base.is_identity
            and base._col_idx is None
            and (self.dtype != np.dtype("float32") or base._store.max_value <= 16_777_216)
        ):
            if ax is None and base._row_idx is None:
                tot = (
                    int(base._store.tile_row_total.sum(dtype=np.uint64))
                    if (base._store.tile_rows > 1 and "row_sum_stored" not in base._store.__dict__)
                    else int(base._store.cell_total.sum(dtype=np.uint64))
                )
                return self._wrap_axis_result(tgt_dt.type(tot), None, (R, C), keepdims, out)
            if base._store.tile_rows == 1 or "row_sum_stored" in base._store.__dict__:
                ct = base._store.cell_total if base._row_idx is None else base._store.cell_total[base._row_idx]
                if ax is None:
                    tot = int(ct.sum(dtype=np.uint64))
                    return self._wrap_axis_result(tgt_dt.type(tot), None, (R, C), keepdims, out)
                base_ax = (1 - ax) if self._T else ax
                if base_ax == 1:
                    return self._wrap_axis_result(ct.astype(tgt_dt), ax, (R, C), keepdims, out)

        if base.is_raw:
            cv = base._core_view()
            if ax is None:
                rs = np.zeros(bR, dtype=np.uint64)
                M.reduce_u64(cv, nthreads=nt, row_sum=rs)
                val_s = tgt_dt.type(rs.sum(dtype=np.uint64))
                return self._wrap_axis_result(val_s, None, (R, C), keepdims, out)
            base_ax = (1 - ax) if self._T else ax
            if base_ax == 1:
                rs = np.zeros(bR, dtype=np.uint64)
                M.reduce_u64(cv, nthreads=nt, row_sum=rs)
                return self._wrap_axis_result(rs.astype(tgt_dt), ax, (R, C), keepdims, out)
            cs = np.zeros(bC, dtype=np.uint64)
            M.reduce_u64(cv, nthreads=nt, col_sum=cs)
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
                M.reduce(cv, nz_only=False, nthreads=nt, row_sum=sub_rs)
                if sub._pipe.offset is not None:
                    sub_rs += sub._pipe.offset.row_sums()
                rs[out_r] = sub_rs
            return self._wrap_axis_result(rs.astype(tgt_dt, copy=False), ax, (R, C), keepdims, out)

        cs = np.zeros(bC, dtype=np.float64)
        for sub, _ in base._iter_partitions():
            cv = sub._core_view(force_f64=True)
            sub_cs = np.zeros(bC, dtype=np.float64)
            M.reduce(cv, nz_only=False, nthreads=nt, col_sum=sub_cs)
            if sub._pipe.offset is not None:
                sub_cs += sub._pipe.offset.col_sums()
            cs += sub_cs
        return self._wrap_axis_result(cs.astype(tgt_dt, copy=False), ax, (R, C), keepdims, out)

    def mean(self: Any, axis: int | None = None, dtype=None, out: np.ndarray | None = None, keepdims: bool = False):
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

    def nanmean(self: Any, axis: int | None = None, dtype=None) -> np.ndarray | np.floating:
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

        if base_ax == 0:
            # Per-column moments across `bR` rows (`[bC]`)
            s1 = np.zeros(base._base_cols, dtype=np.float64)
            s2 = np.zeros(base._base_cols, dtype=np.float64)
            for sub, _ in base._iter_partitions():
                cv = sub._core_view(force_f64=True)
                cs = np.zeros(base._base_cols, dtype=np.float64)
                css = np.zeros(base._base_cols, dtype=np.float64)
                M.reduce(cv, nz_only=False, nthreads=nt, col_sum=cs, col_sumsq=css)
                if sub._pipe.offset is not None:
                    off = sub._pipe.offset
                    cs += off.col_sums()
                    z_only = self._from_parts(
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
                M.reduce(cv, nz_only=False, nthreads=nt, row_sum=rs, row_sumsq=rss)
                if sub._pipe.offset is not None:
                    off = sub._pipe.offset
                    rs += off.row_sums()
                    z_only = self._from_parts(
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

    def std(
        self: Any,
        axis: int | None = None,
        dtype=None,
        out: np.ndarray | None = None,
        ddof: int | float = 0,
        keepdims: bool = False,
    ):
        v = self.var(axis=axis, dtype=np.float64, ddof=ddof, keepdims=keepdims)
        s = np.sqrt(v)
        tgt_dt = np.dtype(dtype) if dtype is not None else np.dtype("float64")
        res = s.astype(tgt_dt, copy=False) if isinstance(s, np.ndarray) else tgt_dt.type(s)
        if out is not None:
            out[...] = res
            return out
        return res

    def _extrema(self: Any, is_max: bool, axis: int | None = None, keepdims: bool = False, out: np.ndarray | None = None):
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
                    cv = sub._core_view(force_f64=True)
                    sub_ext = np.empty(len(out_r), dtype=np.float64)
                    if is_max:
                        M.reduce(cv, nz_only=False, nthreads=nt, row_max=sub_ext)
                    else:
                        M.reduce(cv, nz_only=False, nthreads=nt, row_min=sub_ext)
                    res[out_r] = sub_ext
                return self._wrap_axis_result(res.astype(self.dtype, copy=False), ax, (R, C), keepdims, out)

            res = np.full(bC, -np.inf if is_max else np.inf, dtype=np.float64)
            for sub, _ in base._iter_partitions():
                cv = sub._core_view(force_f64=True)
                sub_ext = np.empty(bC, dtype=np.float64)
                if is_max:
                    M.reduce(cv, nz_only=False, nthreads=nt, col_max=sub_ext)
                    np.maximum(res, sub_ext, out=res)
                else:
                    M.reduce(cv, nz_only=False, nthreads=nt, col_min=sub_ext)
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

    def min(self: Any, axis: int | None = None, out: np.ndarray | None = None, keepdims: bool = False):
        return self._extrema(False, axis=axis, keepdims=keepdims, out=out)

    def max(self: Any, axis: int | None = None, out: np.ndarray | None = None, keepdims: bool = False):
        return self._extrema(True, axis=axis, keepdims=keepdims, out=out)

    def row_topn(self: Any, ns: Sequence[int] | np.ndarray) -> np.ndarray:
        """Compute per-row cumulative sums of the top-`n` largest values for each `n` in `ns` (`float64[R, len(ns)]`)."""
        if self._T:
            raise ValueError("row_topn operates on rows of an un-transposed SSCMMatrix")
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
        self: Any,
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
            off_cur = self._pipe.offset if self._multi is None else None
            c_const = (
                off_cur.is_constant_across_rows()
                if (off_cur is not None and hasattr(off_cur, "is_constant_across_rows"))
                else None
            )
            if off_cur is not None and clip_arr is None and not want_nnz and (c_const is not None or not want_sumsq):
                p_z = TransformPipeline(
                    self._pipe.ops, self._pipe.r_post, self._pipe.c_post, None, np.dtype("float64")
                )
                cv = p_z.build_core_view(
                    self._store.core, R, C, self._row_idx, self._col_idx, force_f64=True
                )
                need_z_sum = want_sum or want_sumsq
                z_sum = np.zeros((K, C), dtype=np.float64) if need_z_sum else None
                z_sumsq = np.zeros((K, C), dtype=np.float64) if want_sumsq else None
                M.group_reduce(cv, c_arr, K, None, False, False, get_num_threads(), None, z_sum, z_sumsq)
                if c_const is not None:
                    valid = (c_arr >= 0) & (c_arr < K)
                    n_g = (
                        np.bincount(c_arr[valid], minlength=K)[:K].astype(np.float64)[:, None]
                        if np.any(valid)
                        else np.zeros((K, 1), dtype=np.float64)
                    )
                    c_row = np.asarray(c_const, dtype=np.float64)[None, :]
                    if out_sum is not None and z_sum is not None:
                        out_sum[:] = z_sum + n_g * c_row
                    if out_sumsq is not None and z_sum is not None and z_sumsq is not None:
                        out_sumsq[:] = np.maximum(
                            z_sumsq + 2.0 * c_row * z_sum + n_g * (c_row * c_row), 0.0
                        )
                elif out_sum is not None and z_sum is not None:
                    out_sum[:] = z_sum + _offset_group_sums(off_cur, c_arr, K, C)
            else:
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
        self: Any,
        group_id: np.ndarray | Sequence[int],
        n_groups: int,
        *,
        ref_group: int = -1,
        tie_correct: bool = True,
        rank_dtype: Literal["float64", "view"] = "float64",
    ) -> np.ndarray:
        """Exact tie-corrected Mann-Whitney-Wilcoxon z-scores (`float64[K, C]`, `ref_group=-1` for vs-rest).

        Parameters
        ----------
        rank_dtype
            `"float64"` (default) evaluates lazy transforms in `float64` before tie-ranking.
            `"view"` preserves `self.dtype` rounding (e.g. `float32`) so rank ties match materialized
            `self.tocsr()` bit-for-bit.
        """
        if rank_dtype not in ("float64", "view"):
            raise ValueError(f"rank_dtype must be 'float64' or 'view', got {rank_dtype!r}")
        if self._T:
            raise ValueError("wilcoxon requires an un-transposed SSCMMatrix (rows = observations)")
        R, C = self.shape
        K = int(n_groups)
        gid = np.ascontiguousarray(group_id, dtype=np.int32)
        if gid.ndim != 1 or len(gid) != R:
            raise ValueError(f"group_id must be 1D of length {R}, got {gid.shape}")
        out_z = np.zeros((K, C), dtype=np.float64)
        if R == 0 or C == 0 or K == 0:
            return out_z

        force_f64 = rank_dtype == "float64"
        # Check if single-pipeline AND either no offset or a constant-across-rows column offset
        # (note: under `rank_dtype="view"` with `float32`, adding a nonzero column offset before `float32` rounding
        # can alter `float32` tie boundaries, so only skip the offset when `force_f64` or `self.dtype == float64`!)
        can_direct_c = self._multi is None and (
            not self.has_offset
            or (
                (force_f64 or self.dtype == np.dtype("float64"))
                and isinstance(self._pipe.offset, LowRankOffset)
                and self._pipe.offset.is_constant_across_rows() is not None
            )
        )
        if can_direct_c:
            view_dt = np.dtype("float64") if force_f64 else self.dtype
            z_pipe = TransformPipeline(self._pipe.ops, self._pipe.r_post, self._pipe.c_post, None, view_dt)
            cv = z_pipe.build_core_view(self._store.core, R, C, self._row_idx, self._col_idx, force_f64=force_f64)
            M.wilcoxon(cv, gid, K, int(ref_group), bool(tie_correct), get_num_threads(), out_z)
            return out_z

        # Fallback when row-varying offsets (`GroupOffset`) or multi-formula pipelines alter cross-row ranks:
        # evaluate exact Mann-Whitney U z-scores in bounded column chunks without full dense allocation!
        if int(gid.min(initial=0)) < -1 or int(gid.max(initial=0)) >= K:
            raise ValueError(f"group_id entries must be in [-1, {K}), got [{int(gid.min())}, {int(gid.max())}]")
        n_tot = R
        if n_tot < 2:
            return out_z

        eval_mat = self.astype(np.float64) if force_f64 else self
        col_step = max(1, min(256, _memory.chunk_bytes(64 << 20) // max(R * 8 * 2, 1)))
        from scipy.stats import rankdata

        pos_mask = gid >= 0
        grp_counts = np.bincount(gid[pos_mask], minlength=K)[:K].astype(np.float64)
        for c0 in range(0, C, col_step):
            c1 = min(c0 + col_step, C)
            blk = eval_mat[:, c0:c1].toarray().astype(np.float64, copy=False)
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

    def scan_raw(self: Any, col_mask: np.ndarray | None = None) -> dict[str, np.ndarray]:
        """Single-pass raw count QC scanner (requires an untransformed non-view `SSCMMatrix`)."""
        if not self.is_identity or self.is_view or self._T:
            raise ValueError("scan_raw requires an untransformed, un-sliced, un-transposed SSCMMatrix")
        return self._store.scan_raw(col_mask=col_mask)
