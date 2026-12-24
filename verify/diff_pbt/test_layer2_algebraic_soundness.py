"""Layer-2 Algebraic Soundness & Severe Variance Cancellation Verification Suite.

Verifies `VERIFICATION_PLAN.md` §1.1 Property 4.3 & §7.2 across CPU, `Warp32` (`emu`), and `Wave64` (`emu64`)
against an independent 116-bit `mpmath` (`mp.dps = 35`) and two-pass Sterbenz-centered `float64` reference:

1. Severe High-Count Variance Cancellation (with and without cancelling Layer-2 offsets):
   - Near-constant high raw counts (`~10^9` and near `UINT32_MAX ~ 4.29e9`) where naive `E[X^2] - E[X]^2`
     loses all 53 bits of IEEE-754 binary64 precision (`cond ~ 1.5e19 > 2^63`).
   - High raw counts (`~10^9`) cancelled by `-10^9` `LowRankOffset`, `GroupOffset`, and `CompositeOffset`,
     plus large `+10^8` offsets on sparse `log1p`-transformed counts.
   - Single-partition (`tile_height in {1, 4}`), multi-partition `vstack` and `hstack`, axes `0`, `1`, and `None`,
     transpose `.T`, and `correction in {0, 1}` across CPU, `Warp32` (`emu`), and `Wave64` (`emu64`),
     asserting relative error `< 1e-10` vs 116-bit `mpmath`.

2. Full Algebraic Closure of `LowRankOffset`, `GroupOffset` (with `row_scale`, `DictVec`, `subtract=True`,
   and negative unassigned `group_id = -1`), and Nested `CompositeOffset`:
   - Slicing (2D fancy/duplicate/reversed/negative/boolean), `.T`, scalar & 1D row/col scaling, `.copy()`,
     multi-partition `vstack` & `hstack`, dense & sparse `@` (left & right, 1D & 2D), `sum`, and `mean_var`
     across CPU, `Warp32` (`emu`), and `Wave64` (`emu64`).

3. Implicitly Centered Compressed Linear Algebra (`gram_matrix`, `pca`, and `spgemm`):
   - `gram_matrix` (`"auto"`, `"float64"`, `"float32"`) across sparse (`gram_csr`) & dense (`dsyrk`/`ssyrk`)
     regimes on single & `vstack` matrices with `CompositeOffset`.
   - `pca` (`float32` & `float64`, `svd_solver in {"covariance_eigh", "arpack", "randomized"}`,
     `zero_center in {True, False}`) under large `+10^6` column-offset shifts.
   - `spgemm` (`X @ M_csr` and `L_csr @ X`, `tile_height in {1, 4}`, sliced views, and exact cancellation).
"""

from __future__ import annotations

import mpmath as mp
import numpy as np
import pytest
import scipy.linalg
import scipy.sparse as sp

import sscm
import sscm.linalg
from sscm import CompositeOffset, GroupOffset, LowRankOffset

mp.mp.dps = 35  # ~116 bits of significand precision


def _mp_mean_var_1d_mpf(mp_vals: list[mp.mpf], correction: int) -> tuple[float, float]:
    """Exact 116-bit two-pass mean and variance of a 1D list of `mpmath.mpf` values."""
    n = len(mp_vals)
    mean_mp = mp.fsum(mp_vals) / mp.mpf(n)
    ss_mp = mp.fsum([(v - mean_mp) ** 2 for v in mp_vals])
    denom = mp.mpf(n - correction)
    return float(mean_mp), float(ss_mp / denom)


def _to_mp_grid(ref_or_terms: np.ndarray | list[np.ndarray] | tuple[np.ndarray, ...]) -> list[list[mp.mpf]]:
    """Build exact 2D `[R][C]` grid of 116-bit `mpmath.mpf` sums without 53-bit `float64` shift truncation."""
    terms = [np.asarray(ref_or_terms, dtype=np.float64)] if isinstance(ref_or_terms, np.ndarray) else [
        np.asarray(t, dtype=np.float64) for t in ref_or_terms
    ]
    R, C = terms[0].shape
    grid: list[list[mp.mpf]] = []
    for r in range(R):
        row_mp: list[mp.mpf] = []
        for c in range(C):
            row_mp.append(mp.fsum([mp.mpf(float(t[r, c])) for t in terms]))
        grid.append(row_mp)
    return grid


def _mp_mean_var(
    ref_or_terms: np.ndarray | list[np.ndarray] | tuple[np.ndarray, ...],
    *,
    axis: int | None,
    correction: int,
) -> tuple[np.ndarray | float, np.ndarray | float]:
    """Independent 116-bit `mpmath` reference for `mean_var(axis=..., correction=...)`."""
    grid = _to_mp_grid(ref_or_terms)
    R = len(grid)
    C = len(grid[0]) if R > 0 else 0
    if axis is None:
        flat = [v for row in grid for v in row]
        return _mp_mean_var_1d_mpf(flat, correction)
    if axis == 0:
        means = np.empty(C, dtype=np.float64)
        vars_ = np.empty(C, dtype=np.float64)
        for c in range(C):
            means[c], vars_[c] = _mp_mean_var_1d_mpf([grid[r][c] for r in range(R)], correction)
        return means, vars_
    if axis == 1:
        means = np.empty(R, dtype=np.float64)
        vars_ = np.empty(R, dtype=np.float64)
        for r in range(R):
            means[r], vars_[r] = _mp_mean_var_1d_mpf(grid[r], correction)
        return means, vars_
    raise ValueError(f"Unsupported axis={axis}")


def _to_np(dev_mat, x):
    return np.asarray(dev_mat.backend.to_numpy(x))


def _assert_mean_var_rel_1e10(
    mat: sscm.SSCMMatrix,
    ref_dense: np.ndarray | list[np.ndarray] | tuple[np.ndarray, ...],
    *,
    axes: tuple[int | None, ...] = (0, 1, None),
    corrections: tuple[int, ...] = (0, 1),
    check_gpu: bool = True,
) -> None:
    """Assert `mat`, `mat.T`, `Warp32` (`emu`), and `Wave64` (`emu64`) match 116-bit `mpmath` to `< 1e-10`."""
    gpu_mats = [(dev, mat.to(dev)) for dev in ("emu", "emu64")] if check_gpu else []
    gpu_mats_T = [(dev, mat.T.to(dev)) for dev in ("emu", "emu64")] if check_gpu else []

    for axis in axes:
        t_axis = None if axis is None else (1 - axis)
        for corr in corrections:
            ref_m, ref_v = _mp_mean_var(ref_dense, axis=axis, correction=corr)
            if axis is None:
                got_m = float(mat.mean(axis=None, dtype=np.float64))
                got_v = float(mat.var(axis=None, ddof=corr))
                tm = float(mat.T.mean(axis=None, dtype=np.float64))
                tv = float(mat.T.var(axis=None, ddof=corr))
            else:
                got_m, got_v = mat.mean_var(axis=axis, correction=corr)
                np.testing.assert_allclose(mat.var(axis=axis, ddof=corr), ref_v, rtol=1e-10, atol=1e-12)
                tm, tv = mat.T.mean_var(axis=t_axis, correction=corr)

            np.testing.assert_allclose(got_m, ref_m, rtol=1e-12, atol=1e-12)
            np.testing.assert_allclose(got_v, ref_v, rtol=1e-10, atol=1e-12)
            np.testing.assert_allclose(tm, ref_m, rtol=1e-12, atol=1e-12)
            np.testing.assert_allclose(tv, ref_v, rtol=1e-10, atol=1e-12)

            for dev, dmat in gpu_mats:
                if axis is None:
                    dm = float(_to_np(dmat, dmat.mean(axis=None, dtype=np.float64)))
                    dv = float(_to_np(dmat, dmat.var(axis=None, ddof=corr)))
                else:
                    dm_d, dv_d = dmat.mean_var(axis=axis, correction=corr)
                    dm, dv = _to_np(dmat, dm_d), _to_np(dmat, dv_d)
                np.testing.assert_allclose(
                    dm, ref_m, rtol=1e-12, atol=1e-12, err_msg=f"{dev} mean axis={axis} corr={corr}"
                )
                np.testing.assert_allclose(
                    dv, ref_v, rtol=1e-10, atol=1e-12, err_msg=f"{dev} var axis={axis} corr={corr}"
                )

            if corr == 1:
                for dev, dmat_t in gpu_mats_T:
                    if t_axis is None:
                        dtm = float(_to_np(dmat_t, dmat_t.mean(axis=None, dtype=np.float64)))
                        dtv = float(_to_np(dmat_t, dmat_t.var(axis=None, ddof=corr)))
                    else:
                        dtm_d, dtv_d = dmat_t.mean_var(axis=t_axis, correction=corr)
                        dtm, dtv = _to_np(dmat_t, dtm_d), _to_np(dmat_t, dtv_d)
                    np.testing.assert_allclose(
                        dtm, ref_m, rtol=1e-12, atol=1e-12, err_msg=f"{dev}.T mean axis={t_axis}"
                    )
                    np.testing.assert_allclose(
                        dtv, ref_v, rtol=1e-10, atol=1e-12, err_msg=f"{dev}.T var axis={t_axis}"
                    )


# ---------------------------------------------------------------------------
# 1. Severe High-Count & Near-UINT32_MAX Variance Cancellation (No Offsets)
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("base_count", [1_000_000_000, 4_294_967_200])
@pytest.mark.parametrize("tile_height", [1, 4])
def test_high_count_mean_var_cancellation_without_offsets_cpu_and_gpu(base_count: int, tile_height: int) -> None:
    """Near-constant counts around `10^9` and `UINT32_MAX` (`~4.29e9`) across single, `vstack`, `hstack`, & `.T`."""
    rng = np.random.default_rng(202601 + (base_count & 0xFF) + tile_height)
    R, C = 4, 8
    deltas1 = rng.integers(0, 7, size=(R, C), dtype=np.uint32)
    counts1 = (np.uint32(base_count) + deltas1).astype(np.uint32)
    st1 = sscm.Store.from_dense(counts1, cut_step=3, tile_height=tile_height, validate=True)
    m1 = sscm.SSCMMatrix(st1, dtype=np.float64)
    ora1 = counts1.astype(np.float64)

    _assert_mean_var_rel_1e10(m1, ora1, check_gpu=True)

    # Odd-width (`C = 3`, non-power-of-2 division by 3!) near-constant `~10^9` & `UINT32_MAX` global `var(axis=None)`
    for odd_c in (3, 5):
        odd_mat = np.full((2, odd_c), np.uint32(base_count), dtype=np.uint32)
        odd_mat[-1, -1] = np.uint32(base_count + 1)
        m_odd = sscm.SSCMMatrix(
            sscm.Store.from_dense(odd_mat, cut_step=2, tile_height=tile_height, validate=True),
            dtype=np.float64,
        )
        _assert_mean_var_rel_1e10(m_odd, odd_mat.astype(np.float64), check_gpu=True)

    # Non-power-of-2 shape `(5, 7)` with mixed near-UINT32_MAX, ~10^9, and sparse columns across axes (0, 1, None)
    mixed = np.zeros((5, 7), dtype=np.uint32)
    mixed[:, 0] = np.uint32(4_294_967_200) + rng.integers(0, 6, size=5, dtype=np.uint32)
    mixed[:, 1] = np.uint32(1_000_000_000) + rng.integers(0, 6, size=5, dtype=np.uint32)
    mixed[:, 2:] = np.where(rng.random((5, 5)) < 0.4, rng.integers(1, 25, size=(5, 5)), 0).astype(np.uint32)
    m_mix = sscm.SSCMMatrix(sscm.Store.from_dense(mixed, cut_step=3, tile_height=tile_height, validate=True), dtype=np.float64)
    _assert_mean_var_rel_1e10(m_mix, mixed.astype(np.float64), check_gpu=True)

    # Multi-partition `vstack` (mixing `tile_height=tile_height` and `tile_height=1` with distinct row scales)
    deltas2 = rng.integers(0, 9, size=(4, C), dtype=np.uint32)
    counts2 = (np.uint32(base_count) + deltas2).astype(np.uint32)
    st2 = sscm.Store.from_dense(counts2, cut_step=4, tile_height=1, validate=True)
    m2 = sscm.SSCMMatrix(st2, dtype=np.float64) * 1.0  # distinct pipeline instance for multi-partition vstack
    mv = sscm.vstack([m1, m2 * (1.0 + 1e-12)])
    orav = np.vstack([ora1, counts2.astype(np.float64) * (1.0 + 1e-12)])
    _assert_mean_var_rel_1e10(mv, orav, check_gpu=True)

    # Horizontal concatenation `hstack` of two high-count matrices
    deltas3 = rng.integers(0, 6, size=(R, 8), dtype=np.uint32)
    counts3 = (np.uint32(base_count) + deltas3).astype(np.uint32)
    m3 = sscm.SSCMMatrix(sscm.Store.from_dense(counts3, cut_step=3, tile_height=1, validate=True), dtype=np.float64)
    mh = sscm.hstack([m1, m3])
    orah = np.hstack([ora1, counts3.astype(np.float64)])
    _assert_mean_var_rel_1e10(mh, orah, check_gpu=True)


# ---------------------------------------------------------------------------
# 2. Severe Cancellation WITH Layer-2 Offsets (`LowRank`, `Group`, `Composite`)
# ---------------------------------------------------------------------------


def test_cancelling_high_count_and_large_shift_offsets_cpu_and_gpu() -> None:
    """`+10^9` raw counts cancelled by `-10^9` structured offsets + `+10^8` shifts on sparse `log1p` views."""
    rng = np.random.default_rng(202602)
    R, C = 4, 8
    base = 1_000_000_000
    deltas = rng.integers(0, 11, size=(R, C), dtype=np.uint32)
    counts = (np.uint32(base) + deltas).astype(np.uint32)
    st = sscm.Store.from_dense(counts, cut_step=3, tile_height=2, validate=True)
    m_raw = sscm.SSCMMatrix(st, dtype=np.float64)
    ora_raw = counts.astype(np.float64)

    # Case A: `-10^9` LowRankOffset + exact dyadic rank-2 perturbation (residual entries are O(1), variance O(1)!)
    u_pert = rng.integers(-6, 7, size=(R, 2)).astype(np.float64) * 0.25
    v_pert = rng.integers(-6, 7, size=(C, 2)).astype(np.float64) * 0.25
    u_lr = np.column_stack([np.ones(R, dtype=np.float64), u_pert])
    v_lr = np.column_stack([np.full(C, -float(base), dtype=np.float64), v_pert])
    lr_cancel = LowRankOffset(u_lr, v_lr)
    m_lr = m_raw.add_offset(lr_cancel)
    ora_lr = ora_raw + (u_lr @ v_lr.T)
    _assert_mean_var_rel_1e10(m_lr, ora_lr, check_gpu=True)

    # Case B: `-10^9` GroupOffset (all rows assigned to groups 0..2 with table ~ `-10^9 + dyadic`)
    gid_all = np.array([i % 3 for i in range(R)], dtype=np.int32)
    tab_cancel = -float(base) + rng.integers(-8, 9, size=(3, C)).astype(np.float64) * 0.125
    m_grp = m_raw.add_group_offset(gid_all, tab_cancel)
    ora_grp = ora_raw + tab_cancel[gid_all]
    _assert_mean_var_rel_1e10(m_grp, ora_grp, check_gpu=True)

    # Case C: Sparse `log1p` matrix shifted by `+5e8` CompositeOffset (`LowRankOffset` + `GroupOffset` w/ `-1` & `row_scale`)
    sp_counts = np.where(rng.random((R, C)) < 0.45, rng.integers(1, 30, size=(R, C)), 0).astype(np.uint32)
    st_sp = sscm.Store.from_csr(sp.csr_matrix(sp_counts), cut_step=3, tile_height=1, validate=True)
    r_sc_l1 = rng.uniform(0.5, 1.8, size=(R, 1))
    m_l1 = np.log1p(sscm.SSCMMatrix(st_sp, dtype=np.float64) * r_sc_l1)
    ora_l1 = np.log1p(sp_counts.astype(np.float64) * r_sc_l1)

    # Heterogeneous `+5e8` / `-5e8` / `0` column shifts (each shifted column still has O(1) variance along axis=0!)
    big_col_shift = np.array([5.0e8, -5.0e8, 5.0e8 + 1.5, 0.0, 2.5e8, -2.5e8, 5.0e8 - 0.5, 12.0], dtype=np.float64)
    gid_mix = np.array([0, -1, 1, 2], dtype=np.int32)
    rs_grp = np.linspace(0.75, 1.5, R, dtype=np.float64)
    tab_grp = rng.normal(0.0, 1.2, size=(3, C))
    m_comp = m_l1.add_offset(LowRankOffset.from_col_vec(R, big_col_shift)).add_group_offset(
        gid_mix, tab_grp, row_scale=rs_grp
    )
    ora_grp_part = np.zeros((R, C), dtype=np.float64)
    valid = gid_mix >= 0
    ora_grp_part[valid] = rs_grp[valid, None] * tab_grp[gid_mix[valid]]
    shift_r = np.broadcast_to(big_col_shift[None, :], (R, C))
    assert isinstance(m_comp.pipeline.offset, CompositeOffset)
    # Pass exact additive terms into 116-bit `mpmath` so `+5e8` does not pre-truncate 29 bits of `ora_l1`!
    _assert_mean_var_rel_1e10(m_comp, [ora_l1, shift_r, ora_grp_part], check_gpu=True)

    # Also verify uniform `+5e8` global shift across ALL columns (`var(axis=None) ~ O(1)`!) on CPU (`mat` & `mat.T`)
    unif_shift = np.full(C, 5.0e8, dtype=np.float64) + np.linspace(-2.0, 2.0, C)
    m_unif = m_l1.add_offset(LowRankOffset.from_col_vec(R, unif_shift)).add_group_offset(
        gid_mix, tab_grp, row_scale=rs_grp
    )
    _assert_mean_var_rel_1e10(m_unif, [ora_l1, np.broadcast_to(unif_shift[None, :], (R, C)), ora_grp_part], check_gpu=False)

    # And `+5e8` row-shift cancellation along `axis=1` across CPU, Warp32, and Wave64!
    big_row_shift = np.array([5.0e8, -5.0e8, 2.5e8, 0.0], dtype=np.float64)
    m_rshift = m_l1.add_offset(LowRankOffset.from_row_vec(big_row_shift, C))
    _assert_mean_var_rel_1e10(m_rshift, [ora_l1, np.broadcast_to(big_row_shift[:, None], (R, C))], check_gpu=True)

    # Case D: Multi-partition `vstack` of two distinct offset-bearing partitions sharing a `+5e8` shift
    sp_counts2 = np.where(rng.random((4, C)) < 0.45, rng.integers(1, 20, size=(4, C)), 0).astype(np.uint32)
    m_part2 = np.sqrt(
        sscm.SSCMMatrix(sscm.Store.from_csr(sp.csr_matrix(sp_counts2), cut_step=4, validate=True), dtype=np.float64)
    ).add_offset(LowRankOffset.from_col_vec(4, big_col_shift))
    ora_part2_l1 = np.sqrt(sp_counts2.astype(np.float64))
    m_vcomp = sscm.vstack([m_comp, m_part2])
    ora_vterms = [
        np.vstack([ora_l1, ora_part2_l1]),
        np.broadcast_to(big_col_shift[None, :], (R + 4, C)),
        np.vstack([ora_grp_part, np.zeros((4, C), dtype=np.float64)]),
    ]
    _assert_mean_var_rel_1e10(m_vcomp, ora_vterms, check_gpu=True)


# ---------------------------------------------------------------------------
# 3. Full Algebraic Closure of `LowRankOffset`, `GroupOffset`, & `CompositeOffset`
# ---------------------------------------------------------------------------


def test_composite_offset_algebraic_closure_slicing_transpose_scaling_matmul_cpu_and_gpu() -> None:
    """Verify full closure of nested `CompositeOffset` (+ `DictVec` `row_scale` & unassigned `-1` groups)."""
    rng = np.random.default_rng(202603)
    # Use R = 520 >= 512 first to exercise `SSCMSV01` `DictVec` row_scale inside `GroupOffset`, then slice to 10 rows
    R_big, C_big = 524, 18
    raw_big = np.where(rng.random((R_big, C_big)) < 0.25, rng.integers(1, 25, size=(R_big, C_big)), 0).astype(np.uint32)
    ro_perm = rng.permutation(R_big)
    st_big = sscm.Store.from_csr(sp.csr_matrix(raw_big), cut_step=6, tile_height=4, row_order=ro_perm, validate=True)

    # Low-cardinality row scales (`4` unique values across `524 >= 512` rows -> encoded as `SSCMSV01` `DictVec`!)
    palette_l1 = np.array([0.5, 1.0, 1.25, 2.0], dtype=np.float64)
    r_l1 = palette_l1[rng.integers(0, len(palette_l1), size=R_big)]
    c_post = rng.uniform(0.6, 1.7, size=(1, C_big))

    mat = (np.log1p(sscm.SSCMMatrix(st_big, dtype=np.float64) * r_l1[:, None]) * c_post)
    ora = np.log1p(raw_big.astype(np.float64) * r_l1[:, None]) * c_post

    # Term 1: rank-2 LowRankOffset
    u1 = rng.normal(0.0, 0.5, size=(R_big, 2))
    v1 = rng.normal(0.0, 0.5, size=(C_big, 2))
    mat = mat.add_offset(LowRankOffset(u1, v1))
    ora = ora + (u1 @ v1.T)

    # Term 2: GroupOffset with low-cardinality `row_scale` (`DictVec`!) and negative unassigned `group_id == -1`
    gid1 = rng.integers(-1, 4, size=R_big, dtype=np.int32)
    tab1 = rng.normal(0.0, 0.6, size=(4, C_big))
    palette_rs = np.array([0.25, 0.75, 1.5], dtype=np.float64)
    rs1 = palette_rs[rng.integers(0, len(palette_rs), size=R_big)]
    grp_term1 = GroupOffset(gid1, tab1, row_scale=rs1)
    mat = mat.add_offset(grp_term1)
    g1_dense = np.zeros((R_big, C_big), dtype=np.float64)
    m_v1 = gid1 >= 0
    g1_dense[m_v1] = rs1[m_v1, None] * tab1[gid1[m_v1]]
    ora = ora + g1_dense

    # Term 3: Second GroupOffset with `subtract=True` and distinct group assignment -> nested `CompositeOffset`
    gid2 = rng.integers(-1, 3, size=R_big, dtype=np.int32)
    tab2 = rng.normal(0.0, 0.4, size=(3, C_big))
    mat = mat.add_group_offset(gid2, tab2, subtract=True)
    g2_dense = np.zeros((R_big, C_big), dtype=np.float64)
    m_v2 = gid2 >= 0
    g2_dense[m_v2] = -tab2[gid2[m_v2]]
    ora = ora + g2_dense

    assert isinstance(mat.pipeline.offset, CompositeOffset)

    # Check CPU full `524 x 18` algebraic reductions & matmul before slicing
    np.testing.assert_allclose(mat.toarray(), ora, rtol=1e-12, atol=1e-12)
    np.testing.assert_allclose(mat.sum(axis=0), ora.sum(axis=0), rtol=1e-12, atol=1e-12)
    np.testing.assert_allclose(mat.sum(axis=1), ora.sum(axis=1), rtol=1e-12, atol=1e-12)
    d_rhs_big = rng.normal(0.0, 1.0, size=(C_big, 5))
    u_lhs_big = rng.normal(0.0, 1.0, size=(R_big, 4))
    np.testing.assert_allclose(mat @ d_rhs_big, ora @ d_rhs_big, rtol=1e-12, atol=1e-12)
    np.testing.assert_allclose(mat.T @ u_lhs_big, ora.T @ u_lhs_big, rtol=1e-12, atol=1e-12)

    # Fancy + duplicate + negative + out-of-order 2D slice -> `[9, 11]` + post-offset row/col/scalar scaling!
    r_idx = np.array([523, 0, 129, 0, -5, 257, 63, 64, 511], dtype=np.int64)
    c_idx = np.array([17, 0, 5, 5, -2, 8, 1, 12, 3, 0, 9], dtype=np.int64)
    r_mul2 = rng.uniform(-1.5, 1.8, size=(len(r_idx), 1))
    c_mul2 = rng.uniform(-1.4, 1.6, size=(1, len(c_idx)))

    sub = ((mat[r_idx, :][:, c_idx] * -0.75) * r_mul2) * c_mul2
    ora_sub = ((ora[r_idx, :][:, c_idx] * -0.75) * r_mul2) * c_mul2

    # Boolean mask slice + `.copy()` compaction check
    b_mask = np.array([True, False, True, True, False, True, True, False, True])
    sub_b = sub[b_mask, :].copy()
    ora_b = ora_sub[b_mask, :].copy()
    np.testing.assert_allclose(sub_b.toarray(), ora_b, rtol=1e-12, atol=1e-12)

    # Verify CPU, `Warp32` (`emu`), and `Wave64` (`emu64`) across dense, `@` (1D, 2D, sparse), `.T`, `sum`, `mean_var`
    d1 = rng.normal(0.0, 1.0, size=len(c_idx))
    d2 = rng.normal(0.0, 1.0, size=(len(c_idx), 4))
    u1_v = rng.normal(0.0, 1.0, size=len(r_idx))
    u2_v = rng.normal(0.0, 1.0, size=(len(r_idx), 3))
    d_sp = sp.random(len(c_idx), 5, density=0.45, format="csr", random_state=rng)
    u_sp = sp.random(4, len(r_idx), density=0.45, format="csr", random_state=rng)

    np.testing.assert_allclose(sub.toarray(), ora_sub, rtol=1e-12, atol=1e-12)
    np.testing.assert_allclose(sub.T.toarray(), ora_sub.T, rtol=1e-12, atol=1e-12)
    np.testing.assert_allclose(sub @ d1, ora_sub @ d1, rtol=1e-12, atol=1e-12)
    np.testing.assert_allclose(sub @ d2, ora_sub @ d2, rtol=1e-12, atol=1e-12)
    np.testing.assert_allclose(u1_v @ sub, u1_v @ ora_sub, rtol=1e-12, atol=1e-12)
    np.testing.assert_allclose(sub.T @ u2_v, ora_sub.T @ u2_v, rtol=1e-12, atol=1e-12)
    np.testing.assert_allclose(sub @ d_sp, ora_sub @ d_sp.toarray(), rtol=1e-12, atol=1e-12)
    np.testing.assert_allclose(u_sp @ sub, u_sp.toarray() @ ora_sub, rtol=1e-12, atol=1e-12)

    _assert_mean_var_rel_1e10(sub, ora_sub, check_gpu=True)

    for dev in ("emu", "emu64"):
        dsub = sub.to(dev)
        np.testing.assert_allclose(_to_np(dsub, dsub.toarray()), ora_sub, rtol=1e-12, atol=1e-12)
        np.testing.assert_allclose(_to_np(dsub, dsub.T.toarray()), ora_sub.T, rtol=1e-12, atol=1e-12)
        np.testing.assert_allclose(_to_np(dsub, dsub @ d1), ora_sub @ d1, rtol=1e-12, atol=1e-12)
        np.testing.assert_allclose(_to_np(dsub, dsub @ d2), ora_sub @ d2, rtol=1e-12, atol=1e-12)
        np.testing.assert_allclose(_to_np(dsub, dsub.T @ u2_v), ora_sub.T @ u2_v, rtol=1e-12, atol=1e-12)
        np.testing.assert_allclose(_to_np(dsub, dsub.sum(axis=0)), ora_sub.sum(axis=0), rtol=1e-12, atol=1e-12)
        np.testing.assert_allclose(_to_np(dsub, dsub.sum(axis=1)), ora_sub.sum(axis=1), rtol=1e-12, atol=1e-12)
        assert float(dsub.sum()) == pytest.approx(float(ora_sub.sum()), rel=1e-12, abs=1e-12)


# ---------------------------------------------------------------------------
# 4. Implicitly Centered `gram_matrix`, `pca` (`f32`/`f64`, all solvers), & `spgemm`
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("density", [0.02, 0.35])
def test_gram_matrix_with_composite_offsets_and_vstack(density: float) -> None:
    """Verify `sscm.linalg.gram_matrix` across sparse (`gram_csr`) and dense (`dsyrk`/`ssyrk`) paths."""
    rng = np.random.default_rng(202604 + int(density * 100))
    R1, R2, G = 64, 48, 24
    c1 = np.where(rng.random((R1, G)) < density, rng.integers(1, 30, size=(R1, G)), 0).astype(np.uint32)
    c2 = np.where(rng.random((R2, G)) < density, rng.integers(1, 25, size=(R2, G)), 0).astype(np.uint32)

    m1 = np.log1p(sscm.SSCMMatrix(sscm.Store.from_csr(sp.csr_matrix(c1), cut_step=8, tile_height=4), dtype=np.float64))
    m2 = np.sqrt(sscm.SSCMMatrix(sscm.Store.from_csr(sp.csr_matrix(c2), cut_step=8, tile_height=1), dtype=np.float64))

    u1, v1 = rng.normal(0.0, 0.5, size=(R1, 2)), rng.normal(0.0, 0.5, size=(G, 2))
    gid1 = rng.integers(-1, 3, size=R1, dtype=np.int32)
    tab1 = rng.normal(0.0, 0.6, size=(3, G))
    rs1 = rng.uniform(0.5, 1.5, size=R1)
    m1 = m1.add_offset(LowRankOffset(u1, v1)).add_group_offset(gid1, tab1, row_scale=rs1)

    o1 = np.log1p(c1.astype(np.float64)) + (u1 @ v1.T)
    val1 = gid1 >= 0
    o1[val1] += rs1[val1, None] * tab1[gid1[val1]]

    gid2 = rng.integers(-1, 2, size=R2, dtype=np.int32)
    tab2 = rng.normal(0.0, 0.4, size=(2, G))
    m2 = m2.add_group_offset(gid2, tab2)
    o2 = np.sqrt(c2.astype(np.float64))
    val2 = gid2 >= 0
    o2[val2] += tab2[gid2[val2]]

    mv = sscm.vstack([m1, m2])
    orav = np.vstack([o1, o2])
    ref_gram = orav.T @ orav
    ref_cs = orav.sum(axis=0)

    g64, cs64 = sscm.linalg.gram_matrix(mv, gram_dtype="float64")
    np.testing.assert_allclose(cs64, ref_cs, rtol=1e-12, atol=1e-12)
    np.testing.assert_allclose(g64, ref_gram, rtol=1e-11, atol=1e-11)

    g32, cs32 = sscm.linalg.gram_matrix(m1.astype(np.float32), gram_dtype="float32")
    o1_gram = o1.T @ o1
    np.testing.assert_allclose(cs32, o1.sum(axis=0), rtol=1e-6, atol=1e-5)
    np.testing.assert_allclose(g32, o1_gram, rtol=2e-5, atol=2e-4)


@pytest.mark.parametrize("view_dtype", [np.float64, np.float32])
@pytest.mark.parametrize("solver", ["covariance_eigh", "arpack", "randomized"])
@pytest.mark.parametrize("zero_center", [True, False])
def test_pca_implicitly_centered_with_offsets_across_solvers_and_dtypes(
    view_dtype: type, solver: str, zero_center: bool
) -> None:
    """Verify `sscm.linalg.pca` matches two-pass centered `scipy.linalg.svd` across solvers & dtypes."""
    rng = np.random.default_rng(202605)
    N, G, k = 90, 22, 4
    # Construct matrix with well-separated top-4 singular values so eigenvectors are unique up to sign
    lat_u = rng.normal(0.0, 1.0, size=(N, 5))
    lat_v = rng.normal(0.0, 1.0, size=(G, 5)) * np.array([9.0, 6.0, 3.8, 2.3, 0.4])[None, :]
    signal = np.maximum(0.0, lat_u @ lat_v.T + 4.0)
    counts = np.round(signal).astype(np.uint32)

    st = sscm.Store.from_csr(sp.csr_matrix(counts), cut_step=6, tile_height=4, validate=True)
    r_sc = rng.uniform(0.7, 1.4, size=(N, 1))
    mat = np.log1p(sscm.SSCMMatrix(st, dtype=np.float64) * r_sc)
    ora = np.log1p(counts.astype(np.float64) * r_sc)

    # Add CompositeOffset (`LowRankOffset` + `GroupOffset` with unassigned `-1` rows)
    # Use a severe `+1e8` column shift across ALL solvers (including `covariance_eigh`!) under `zero_center=True`!
    shift_mag = 1.0e8 if (zero_center and view_dtype == np.float64) else (1.0e4 if zero_center else 15.0)
    col_shift = np.full(G, shift_mag, dtype=np.float64) + np.linspace(-3.0, 3.0, G)
    gid = rng.integers(-1, 3, size=N, dtype=np.int32)
    tab = rng.normal(0.0, 0.5, size=(3, G))
    mat = mat.add_offset(LowRankOffset.from_col_vec(N, col_shift)).add_group_offset(gid, tab).astype(view_dtype)

    ora = ora + col_shift[None, :]
    valid = gid >= 0
    ora[valid] += tab[gid[valid]]
    if view_dtype == np.float32:
        # Match view float32 precision when comparing float32 covariance_eigh
        pass

    res = sscm.linalg.pca(
        mat,
        n_components=k,
        zero_center=zero_center,
        svd_solver=solver,  # type: ignore[arg-type]
        gram_dtype="float64",
        random_state=42,
        n_oversamples=16,
        n_iter=7,
    )
    assert res.X_pca.dtype == np.dtype(view_dtype)
    assert res.components.dtype == np.dtype(view_dtype)
    assert res.X_pca.shape == (N, k)
    assert res.components.shape == (k, G)

    # Two-pass Sterbenz-centered dense float64 SVD reference
    if zero_center:
        m0 = ora.mean(axis=0, keepdims=True)
        c1 = ora - m0
        ora_in = c1 - c1.mean(axis=0, keepdims=True)
    else:
        ora_in = ora
    u_ref, s_ref, vt_ref = scipy.linalg.svd(ora_in, full_matrices=False)
    s_top = s_ref[:k]
    vt_top = vt_ref[:k, :]
    scores_top = u_ref[:, :k] * s_top[None, :]
    dof = float(N - 1)
    var_top = (s_top**2) / dof if zero_center else np.var(scores_top, axis=0, ddof=0)

    rtol = 2e-4 if (view_dtype == np.float32 or solver == "randomized") else 1e-8
    atol = 1e-3 if (view_dtype == np.float32 or solver == "randomized") else 1e-8

    np.testing.assert_allclose(res.singular_values, s_top, rtol=rtol, atol=atol)
    np.testing.assert_allclose(res.variance, var_top, rtol=rtol * 2.0, atol=atol)

    # Subspace & component alignment (invariant to +/-1 sign flips if any singular value is close)
    cosines = np.abs(np.sum(res.components.astype(np.float64) * vt_top, axis=1))
    np.testing.assert_allclose(cosines, np.ones(k), rtol=rtol * 5.0, atol=1e-3 if solver == "randomized" else 1e-7)
    signs = np.sign(np.sum(res.components.astype(np.float64) * vt_top, axis=1))
    np.testing.assert_allclose(
        res.X_pca.astype(np.float64) * signs[None, :],
        scores_top,
        rtol=rtol * 5.0,
        atol=5e-2 if (not zero_center and shift_mag > 0 and view_dtype == np.float32) else atol * 10.0,
    )


    # Explicit 1-column & multi-column high-count (`10^9`) translation-invariance & score-variance consistency check
    if view_dtype == np.float64 and zero_center and solver == "covariance_eigh":
        for base_v in (0, 10**9):
            a_1c = np.array([[base_v], [base_v + 1], [base_v + 2]], dtype=np.uint32)
            p_1c = sscm.linalg.pca(sscm.SSCMMatrix(a_1c, dtype=np.float64), n_components=1, gram_dtype="float64")
            np.testing.assert_allclose(
                [np.var(p_1c.X_pca[:, 0], ddof=1), p_1c.variance[0], p_1c.variance_ratio[0], p_1c.singular_values[0]],
                [1.0, 1.0, 1.0, np.sqrt(2.0)],
                rtol=1e-12,
                atol=0.0,
            )


@pytest.mark.parametrize("tile_height", [1, 4])
@pytest.mark.parametrize("out_dt", [np.float64, np.float32])
def test_spgemm_left_and_right_with_views_and_exact_cancellation(tile_height: int, out_dt: type) -> None:
    """Verify `sscm.linalg.spgemm` (`X @ M_csr` & `L_csr @ X`) canonical CSR indices & exact cancellation."""
    rng = np.random.default_rng(202606 + tile_height)
    R, G, K, L_rows = 26, 35, 40, 19
    counts = np.where(rng.random((R, G)) < 0.28, rng.integers(1, 8, size=(R, G)), 0).astype(np.uint32)
    counts[0, 0] = 3
    counts[0, 1] = 3
    st = sscm.Store.from_csr(sp.csr_matrix(counts), cut_step=9, tile_height=tile_height, validate=True)

    # Dyadic scales on the exact `Z * 2^-6` fixed-point lattice -> 0-ULP exact cancellation!
    r_fp = (rng.integers(1, 5, size=(R, 1)) * 0.25).astype(np.float64)
    c_fp = (rng.integers(1, 5, size=(1, G)) * 0.25).astype(np.float64)
    r_fp[0, 0] = 0.5
    c_fp[0, 0] = 0.5
    c_fp[0, 1] = 0.5

    mat_full = ((sscm.SSCMMatrix(st, dtype=out_dt) * r_fp) * c_fp).astype(out_dt)
    ora_full = ((counts.astype(np.float64) * r_fp) * c_fp).astype(out_dt).astype(np.float64)

    # Slice with permuted + duplicate rows & cols
    r_sel = np.array([0, 17, 3, 25, 0, 8, 12, 4], dtype=np.int64)
    c_sel = np.array([0, 1, 14, 7, 1, 29, 22, 5, 34, 11], dtype=np.int64)
    X_view = mat_full[r_sel, :][:, c_sel]
    X_ora = ora_full[np.ix_(r_sel, c_sel)]

    # Right operand `M_csr` with dyadic entries + intentional exact cancellation at `(row=0, col=3)`!
    m_dense = np.where(rng.random((len(c_sel), K)) < 0.25, rng.integers(-4, 5, size=(len(c_sel), K)) * 0.25, 0.0)
    m_dense[:, 3] = 0.0
    m_dense[0, 3] = 1.0
    m_dense[1, 3] = -0.5  # note c_sel has col 1 twice (`idx 1` and `idx 4`) -> `1.0 - 0.5 - 0.5 = 0.0`!
    m_dense[4, 3] = -0.5
    M_csr = sp.csr_matrix(m_dense)

    Y_csr = sscm.linalg.spgemm(X_view, M_csr, dtype=out_dt)
    assert isinstance(Y_csr, sp.csr_matrix)
    assert Y_csr.dtype == np.dtype(out_dt)
    assert Y_csr.has_sorted_indices
    # Explicit cancelled zero at `(0, 3)` must NOT be stored as an explicit zero!
    row0_cols = Y_csr.indices[Y_csr.indptr[0] : Y_csr.indptr[1]]
    assert 3 not in row0_cols
    np.testing.assert_array_equal(Y_csr.toarray(), (X_ora @ m_dense).astype(out_dt))

    # Left operand `L_csr @ X_view`
    l_dense = np.where(rng.random((L_rows, len(r_sel))) < 0.3, rng.integers(-4, 5, size=(L_rows, len(r_sel))) * 0.25, 0.0)
    L_csr = sp.csr_matrix(l_dense)
    Z_csr = sscm.linalg.spgemm(L_csr, X_view, dtype=out_dt)
    assert isinstance(Z_csr, sp.csr_matrix)
    assert Z_csr.dtype == np.dtype(out_dt)
    assert Z_csr.has_sorted_indices
    np.testing.assert_array_equal(Z_csr.toarray(), (l_dense @ X_ora).astype(out_dt))
