"""Behavioral and algebraic tests for canonicalizing two-layer transformations (`_transforms.py`)."""

from __future__ import annotations

import numpy as np
import pytest
import scipy.sparse as sp

import sscm
from sscm._lib import M
from sscm._transforms import CompositeOffset, LowRankOffset


def _make_counts(seed: int = 11, shape: tuple[int, int] = (140, 96), density: float = 0.14) -> sp.csr_matrix:
    rng = np.random.default_rng(seed)
    mask = rng.random(shape) < density
    vals = rng.geometric(p=0.38, size=shape).astype(np.int32)
    arr = np.where(mask, vals, 0)
    return sp.csr_matrix(arr)


def test_trailing_scales_hoist_to_lut_tier():
    csr = _make_counts(seed=1)
    N, G = csr.shape
    rng = np.random.default_rng(2)
    r = rng.uniform(0.2, 3.0, size=(N, 1))
    c = rng.uniform(-2.0, 2.5, size=(1, G))

    X = sscm.SSCMMatrix(csr, dtype=np.float64)
    # Standard workflow: normalize rows -> log1p -> column scale (e.g. unit-variance scaling)
    Y = np.log1p(X * r) * c

    assert Y.pipeline.eval_mode == M.EVAL_LUT
    assert Y.pipeline.c_post is not None
    assert all(op.code != M.OP_COLMUL for op in Y.pipeline.ops)

    ref = np.log1p(csr.toarray().astype(np.float64) * r) * c
    np.testing.assert_allclose(Y.toarray(), ref, rtol=1e-13, atol=1e-13)
    np.testing.assert_allclose(Y.tocsr().toarray(), ref, rtol=1e-13, atol=1e-13)


def test_column_weights_stay_before_nonlinear_transforms():
    csr = _make_counts(seed=3, shape=(64, 48), density=0.2)
    _, G = csr.shape
    rng = np.random.default_rng(4)
    X = sscm.SSCMMatrix(csr, dtype=np.float64)
    dense = csr.toarray().astype(np.float64)

    # 1. Even positive weights can change the intermediate range and rounding.
    w_pos = rng.uniform(0.1, 4.0, size=(1, G))
    Y_sqrt = np.sqrt(X * w_pos)
    assert Y_sqrt.pipeline.eval_mode == M.EVAL_INLINE
    np.testing.assert_allclose(Y_sqrt.toarray(), np.sqrt(dense * w_pos), rtol=1e-13, atol=1e-13)

    Y_pow = (X * w_pos) ** 1.75
    assert Y_pow.pipeline.eval_mode == M.EVAL_INLINE
    np.testing.assert_allclose(Y_pow.toarray(), (dense * w_pos) ** 1.75, rtol=1e-13, atol=1e-13)

    # 2. Negative column weights MUST NOT commute past sqrt (sqrt(-x) -> NaN on nonzeros, 0 on structural zeros!)
    w_neg = w_pos.copy()
    w_neg[0, 3] = -2.0
    # Ensure column 3 has at least one nonzero entry
    dense_with_c3 = dense.copy()
    dense_with_c3[0, 3] = 5.0
    X2 = sscm.SSCMMatrix(sp.csr_matrix(dense_with_c3.astype(np.int32)), dtype=np.float64)
    with np.errstate(invalid="ignore"):
        Y_neg_sqrt = np.sqrt(X2 * w_neg)
        ref_neg_sqrt = np.sqrt(dense_with_c3 * w_neg)
    assert Y_neg_sqrt.pipeline.eval_mode == M.EVAL_INLINE
    got = Y_neg_sqrt.toarray()
    assert np.isnan(got[0, 3]) and np.isnan(ref_neg_sqrt[0, 3])
    valid_mask = ~np.isnan(ref_neg_sqrt)
    np.testing.assert_allclose(got[valid_mask], ref_neg_sqrt[valid_mask], rtol=1e-13, atol=1e-13)

    # 3. Zero weight in column scale does not commute past sqrt (keeps exact 0 without division/0 issues)
    w_zero = w_pos.copy()
    w_zero[0, 0] = 0.0
    Y_zero = np.sqrt(X * w_zero)
    assert Y_zero.pipeline.eval_mode == M.EVAL_INLINE
    np.testing.assert_allclose(Y_zero.toarray(), np.sqrt(dense * w_zero), rtol=1e-13, atol=1e-13)

    # 4. COLMUL before log1p NEVER commutes (non-homogeneous; Jensen's inequality / nonlinearity)
    Y_log = np.log1p(X * w_pos)
    assert Y_log.pipeline.eval_mode == M.EVAL_INLINE
    np.testing.assert_allclose(Y_log.toarray(), np.log1p(dense * w_pos), rtol=1e-13, atol=1e-13)


def test_float_operations_stay_ordered_and_adjacent_clips_fold():
    csr = _make_counts(seed=7, shape=(50, 40))
    N, _ = csr.shape
    X = sscm.SSCMMatrix(csr, dtype=np.float64)
    dense = csr.toarray().astype(np.float64)

    # Keep both scale and transcendental operations in execution order.
    r1 = np.linspace(0.5, 2.0, N)[:, None]
    r2 = np.linspace(1.2, 0.4, N)[:, None]
    Y = np.expm1(np.log1p((X * 2.0) * 3.5 * r1 * r2))
    assert [op.code for op in Y.pipeline.ops] == [M.OP_MUL, M.OP_MUL, M.OP_ROWMUL, M.OP_ROWMUL, M.OP_LOG1P, M.OP_EXPM1]
    expected = np.expm1(np.log1p(dense * 2.0 * 3.5 * r1 * r2))
    np.testing.assert_allclose(Y.toarray(), expected, rtol=1e-12, atol=1e-12)

    # Negative inputs before log1p MUST NOT cancel expm1(log1p(-2)) (since log1p(-2) is NaN!)
    dense_neg = dense.copy()
    dense_neg[0, 0] = 4.0
    Xn = sscm.SSCMMatrix(sp.csr_matrix(dense_neg.astype(np.int32)), dtype=np.float64)
    with np.errstate(invalid="ignore"):
        Yn = np.expm1(np.log1p(Xn * (-1.0)))
    assert len(Yn.pipeline.ops) >= 2
    assert np.isnan(Yn[0, 0])

    # Adjacent clips fold into [max(lo), min(hi)]
    Yc = np.clip(np.clip(X - 0.0, -5.0, 8.0), -2.0, 4.0)
    assert len(Yc.pipeline.ops) == 1
    np.testing.assert_allclose(Yc.toarray(), np.clip(dense, -2.0, 4.0), rtol=1e-13, atol=1e-13)


@pytest.mark.parametrize("offset_mode", ["col_vec", "low_rank_3", "group_plain", "group_scaled", "composite"])
def test_layer2_offsets_exact_algebra_without_full_decode(offset_mode: str):
    csr = _make_counts(seed=19, shape=(180, 110), density=0.16)
    N, G = csr.shape
    rng = np.random.default_rng(23)

    r_scale = rng.uniform(0.3, 2.2, size=(N, 1))
    c_scale = rng.uniform(0.5, 1.8, size=(1, G))
    X_base = (np.log1p(sscm.SSCMMatrix(csr, dtype=np.float64) * r_scale)) * c_scale
    Z_ref = np.log1p(csr.toarray().astype(np.float64) * r_scale) * c_scale

    if offset_mode == "col_vec":
        mu = rng.normal(0.0, 0.5, size=(1, G))
        Y = (X_base - mu) * 1.25
        ref = (Z_ref - mu) * 1.25
    elif offset_mode == "low_rank_3":
        u = rng.normal(0.0, 0.4, size=(N, 3))
        v = rng.normal(0.0, 0.4, size=(G, 3))
        Y = X_base.add_offset(LowRankOffset(u, v)) * rng.uniform(0.7, 1.4, size=(N, 1))
        r2 = Y.pipeline.r_post[:, None] / r_scale * r_scale  # exact factor applied
        # Recompute ref directly from step-by-step operations:
        w_row = rng.uniform(0.7, 1.4, size=(N, 1))
        Y = X_base.add_offset(LowRankOffset(u, v)) * w_row
        ref = (Z_ref + u @ v.T) * w_row
        _ = r2
    elif offset_mode == "group_plain":
        # Include group_id == -1 (unassigned/reference rows with 0 offset)!
        gid = rng.integers(-1, 5, size=N, dtype=np.int32)
        table = rng.normal(0.0, 0.6, size=(5, G))
        Y = X_base.add_group_offset(gid, table, subtract=True) - 0.15
        off_dense = np.where((gid >= 0)[:, None], -table[np.maximum(gid, 0)], 0.0)
        ref = Z_ref + off_dense - 0.15
    elif offset_mode == "group_scaled":
        gid = rng.integers(-1, 4, size=N, dtype=np.int32)
        table = rng.normal(0.0, 0.5, size=(4, G))
        rs = rng.uniform(0.4, 1.9, size=N)
        Y = X_base.add_group_offset(gid, table, row_scale=rs, subtract=False) * c_scale
        off_dense = np.where((gid >= 0)[:, None], rs[:, None] * table[np.maximum(gid, 0)], 0.0)
        ref = (Z_ref + off_dense) * c_scale
    else:
        gid = rng.integers(-1, 3, size=N, dtype=np.int32)
        table = rng.normal(0.0, 0.4, size=(3, G))
        rs = rng.uniform(0.5, 1.5, size=N)
        u = rng.normal(0.0, 0.3, size=(N, 2))
        v = rng.normal(0.0, 0.3, size=(G, 2))
        Y = X_base.add_group_offset(gid, table, row_scale=rs).add_offset(LowRankOffset(u, v))
        assert isinstance(Y.pipeline.offset, CompositeOffset)
        off_dense = np.where((gid >= 0)[:, None], rs[:, None] * table[np.maximum(gid, 0)], 0.0) + (u @ v.T)
        ref = Z_ref + off_dense

    # Enforce a tight decode_limit smaller than `N * G * 8` (`180 * 110 * 8 = 158,400` bytes) so full `.toarray()`
    # is strictly blocked while algebraic reductions, moments, and SpMM succeed!
    D_mat = rng.standard_normal((G, 7))
    d_vec = rng.standard_normal(G)
    U_mat = rng.standard_normal((N, 5))
    u_vec = rng.standard_normal(N)
    codes = rng.integers(-1, 4, size=N, dtype=np.int32)

    with sscm.decode_limit(64_000):
        with pytest.raises(sscm.SSCMMemoryError):
            _ = Y.toarray()

        np.testing.assert_allclose(Y.sum(), ref.sum(), rtol=1e-11, atol=1e-11)
        np.testing.assert_allclose(Y.sum(axis=0), ref.sum(axis=0), rtol=1e-11, atol=1e-11)
        np.testing.assert_allclose(Y.sum(axis=1), ref.sum(axis=1), rtol=1e-11, atol=1e-11)
        np.testing.assert_allclose(Y.mean(axis=0), ref.mean(axis=0), rtol=1e-11, atol=1e-11)

        for ax in (0, 1):
            for corr in (0, 1):
                m_got, v_got = Y.mean_var(axis=ax, correction=corr)
                np.testing.assert_allclose(m_got, ref.mean(axis=ax), rtol=1e-11, atol=1e-11)
                np.testing.assert_allclose(v_got, ref.var(axis=ax, ddof=corr), rtol=1e-10, atol=1e-10)

        np.testing.assert_allclose(Y.var(ddof=1), ref.var(ddof=1), rtol=1e-10, atol=1e-10)
        np.testing.assert_allclose(Y.std(axis=0, ddof=1), ref.std(axis=0, ddof=1), rtol=1e-10, atol=1e-10)

        np.testing.assert_allclose(Y @ D_mat, ref @ D_mat, rtol=1e-11, atol=1e-11)
        np.testing.assert_allclose(Y @ d_vec, ref @ d_vec, rtol=1e-11, atol=1e-11)
        np.testing.assert_allclose(U_mat.T @ Y, U_mat.T @ ref, rtol=1e-11, atol=1e-11)
        np.testing.assert_allclose(u_vec @ Y, u_vec @ ref, rtol=1e-11, atol=1e-11)
        np.testing.assert_allclose(Y.T @ U_mat, ref.T @ U_mat, rtol=1e-11, atol=1e-11)

        np.testing.assert_allclose(Y.min(axis=0), ref.min(axis=0), rtol=1e-11, atol=1e-11)
        np.testing.assert_allclose(Y.max(axis=1), ref.max(axis=1), rtol=1e-11, atol=1e-11)
        np.testing.assert_allclose(Y.row_topn_sums([1, 5, 12]), np.cumsum(np.sort(ref, axis=1)[:, ::-1], axis=1)[:, [0, 4, 11]], rtol=1e-11, atol=1e-11)

        gr = Y.group_reduce(codes, 4)
        for g in range(4):
            gm = codes == g
            np.testing.assert_allclose(gr["sum"][g], ref[gm].sum(axis=0), rtol=1e-11, atol=1e-11)
            np.testing.assert_allclose(gr["sumsq"][g], (ref[gm] ** 2).sum(axis=0), rtol=1e-11, atol=1e-11)

    # Without the tight decode limit, full materialization and slicing match `ref` identically
    np.testing.assert_allclose(Y.toarray(), ref, rtol=1e-12, atol=1e-12)
    r_sub = np.array([15, 3, 0, 99, 15, 142], dtype=np.int64)
    c_sub = np.array([40, 2, 109, 0, 40], dtype=np.int64)
    np.testing.assert_allclose(Y[r_sub, :][:, c_sub].toarray(), ref[r_sub][:, c_sub], rtol=1e-12, atol=1e-12)

    # Nonlinear zero-preserving op AFTER non-zero offset is cleanly rejected
    with pytest.raises(ValueError, match="additive offset"):
        _ = np.log1p(Y)


@pytest.mark.parametrize("shape", [(2, 1), (1, 2)])
def test_scale_before_power_avoids_spurious_overflow(shape, tmp_path):
    counts = np.array([[65536, 0], [65536, 65536]], dtype=np.uint32)
    scale = np.full(shape, 2.0**-15)
    # (65536 * 2**-15)**64 == 2**64, but 65536**64 overflows binary64.
    y = (sscm.SSCMMatrix(counts) * scale) ** 64
    expected = (counts * scale) ** 64
    np.testing.assert_array_equal(y.toarray(), expected)
    np.testing.assert_array_equal(y.T.tocsr().toarray(), expected.T)
    assert y[1, 1] == 2**64
    path = tmp_path / "power.sscm"
    sscm.write(path, y)
    np.testing.assert_array_equal(sscm.read(path).toarray(), expected)
    for device in ("emu", "emu64"):
        dev = y.to(device)
        np.testing.assert_array_equal(dev.backend.to_numpy(dev.toarray()), expected)


@pytest.mark.parametrize("shape", [(2, 1), (1, 2)])
def test_scale_before_sqrt_respects_rounding_and_actual_overflow(shape):
    x = sscm.SSCMMatrix(np.full((2, 2), 2, dtype=np.uint32))
    y = np.sqrt(x * np.full(shape, 0.5))
    np.testing.assert_array_equal((y > 1).toarray(), False)
    # The user's product overflows. Taking the square roots first hides that.
    np.testing.assert_array_equal(np.sqrt(x * np.full(shape, 2.0**1023)).toarray(), np.inf)


@pytest.mark.parametrize("shape", [(), (2, 1), (1, 2)])
def test_sequential_scales_keep_representable_subnormals_and_real_overflow(shape):
    x = sscm.SSCMMatrix(np.full((2, 2), 4, dtype=np.uint32))
    # The product of the two coefficients alone rounds to zero.
    tiny = (x * np.full(shape, 2.0**-600)) * np.full(shape, 2.0**-476)
    np.testing.assert_array_equal(tiny.toarray(), 2.0**-1074)
    huge = x * np.full(shape, 2.0**1022)
    assert not huge.guarantees_finite_values
    np.testing.assert_array_equal((huge * np.full(shape, 0.25)).toarray(), np.inf)
    np.testing.assert_array_equal((huge * 0.0).toarray(), np.nan)
    np.testing.assert_array_equal((huge * 0.0).astype(bool).toarray(), True)


def test_column_scale_before_row_scale_keeps_finite_result():
    x = sscm.SSCMMatrix(np.full((2, 2), 4, dtype=np.uint32))
    y = x * np.full((1, 2), 2.0**-100) * np.full((2, 1), 2.0**1022)
    np.testing.assert_array_equal(y.toarray(), 2.0**924)


def test_finite_guarantee_includes_float32_output_and_offset_products():
    x = sscm.SSCMMatrix(np.full((2, 2), 4, dtype=np.uint32))
    y = (x * 2.0**126).astype(np.float32)
    assert not y.guarantees_finite_values
    offset = LowRankOffset(np.array([[2.0**1023], [-2.0**1023]]), np.full((2, 1), 2.0))
    assert not (x + offset).guarantees_finite_values


@pytest.mark.parametrize("divisor", [2.0**-1074, np.array([2.0**-1030, 1.0]), np.array([[-2.0**-1030], [2.0]])])
def test_division_avoids_overflowing_reciprocal(divisor):
    a = np.array([[1, 2], [0, 4]], dtype=np.uint32)
    x = sscm.SSCMMatrix(a) * divisor
    np.testing.assert_array_equal((x / divisor).toarray(), a)


@pytest.mark.parametrize("kind", ["group", "low_rank"])
@pytest.mark.parametrize("axis", ["scalar", "rows", "cols"])
@pytest.mark.parametrize("value,alpha", [(2.0**1023, 2.0), (2.0**-1022, 2.0**-60)])
def test_offset_scaling_avoids_intermediate_range_loss(kind, axis, value, alpha):
    # The two factors multiply to one. Scaling just the first factor can overflow
    # or become zero, although every requested output is finite and nonzero.
    row, col = (value, 1.0 / value) if axis == "rows" else (1.0 / value, value)
    if kind == "group":
        off = sscm.GroupOffset(np.zeros(2, dtype=np.int32), np.full((1, 2), col), np.full(2, row))
    else:
        off = LowRankOffset(np.full((2, 1), row), np.full((2, 1), col))
    x = sscm.SSCMMatrix((2, 2)) + off
    factor = alpha if axis == "scalar" else np.array([alpha, alpha / 2]).reshape((2, 1) if axis == "rows" else (1, 2))
    with np.errstate(over="raise", under="raise"):
        np.testing.assert_array_equal((x * factor).toarray(), x.toarray() * factor)


def test_offset_rejects_unrepresentable_factor_pair():
    # Neither factor can absorb an additional large scale.
    off = LowRankOffset(np.full((2, 1), 2.0**800), np.full((2, 1), 2.0**800))
    with pytest.raises(OverflowError, match="offset"):
        off.scale_scalar(2.0**800)


def test_offset_scaling_mixed_magnitude_vectors_and_genuine_underflow():
    # Mixed-magnitude row vector where max(|r|) == 1.0 but row 1 needs exponent transfer from v.
    u = np.array([[2.0**-500], [2.0**-1022]], dtype=np.float64)
    v = np.array([[2.0**500], [2.0**499]], dtype=np.float64)
    r = np.array([[1.0], [2.0**-60]], dtype=np.float64)
    x = sscm.SSCMMatrix((2, 2)) + LowRankOffset(u, v)
    expected = np.array([[1.0, 0.5], [2.0**-582, 2.0**-583]], dtype=np.float64)
    np.testing.assert_array_equal((x * r).toarray(), expected)

    # GroupOffset with DictVec row_scale preserves DictVec compression across rebalancing.
    gid = np.zeros(512, dtype=np.int32)
    tab = np.full((1, 4), 2.0**1022, dtype=np.float64)
    rs = np.full(512, 2.0**-1022, dtype=np.float64)
    go = sscm.GroupOffset(gid, tab, rs)
    from sscm._transforms import DictVec

    assert isinstance(go.row_scale, DictVec)
    go_scaled = go.scale_scalar(4.0)
    assert isinstance(go_scaled.row_scale, DictVec)
    np.testing.assert_array_equal((sscm.SSCMMatrix((512, 4)) + go_scaled).toarray(), np.full((512, 4), 4.0))

    # Genuine mathematical IEEE-754 underflow to 0.0 must not raise a spurious OverflowError.
    tiny_off = LowRankOffset(np.full((2, 1), 1e-200), np.full((2, 1), 1e-200))
    np.testing.assert_array_equal(((sscm.SSCMMatrix((2, 2)) + tiny_off) * 1e-200).toarray(), 0.0)


def test_guarantees_finite_values_signed_intervals_and_nonlinear_tightening():
    x = sscm.SSCMMatrix(np.array([[1, 0], [3, 5]], dtype=np.uint32))
    assert (-x).guarantees_finite_values
    assert (x * np.array([-2.0, 3.0])).guarantees_finite_values
    assert np.sqrt(x * 2.0**900).guarantees_finite_values
    assert not np.sqrt(x * -1.0).guarantees_finite_values
    assert np.clip(x * 1e100, 0.0, 10.0).astype(np.float32).guarantees_finite_values
    assert not (x * np.nan).guarantees_finite_values


@pytest.mark.parametrize("tile_height", [1, 4])
def test_col_w1_inline_memoization_and_guarded_spmm_0ulp_parity(tile_height):
    rng = np.random.default_rng(77)
    raw = np.zeros((37, 29), dtype=np.uint32)
    # Row block 0..7 all ones (exercises H.all_ones tiles), remaining rows mix 1s and 2..70
    raw[:8, ::2] = 1
    mask = rng.random((29, 29)) < 0.35
    raw[8:][mask] = np.where(rng.random(int(mask.sum())) < 0.8, 1, rng.integers(2, 75, size=int(mask.sum()))).astype(
        np.uint32
    )
    x = sscm.SSCMMatrix(raw, tile_height=tile_height)
    c_pos = rng.uniform(0.2, 3.5, size=29)
    c_edge = c_pos.copy()
    c_edge[0] = 0.0
    c_edge[1] = -0.0
    c_edge[2] = -1.5

    for p in (0.5, 1.75):
        y = (x * c_pos) ** p if p != 0.5 else np.sqrt(x * c_pos)
        # 1-row slices bypass col_w1 precomputation (1 * 16 < 29), proving 0-ULP bit-identity of col_w1 vs unmemoized vmath!
        unmemoized = np.vstack([y[i : i + 1].toarray() for i in range(37)])
        np.testing.assert_array_equal(y.tocsr().toarray(), unmemoized)
        np.testing.assert_array_equal(y.toarray(), unmemoized)
        np.testing.assert_array_equal(y[:, [2, 0, 11, 28]].tocsr().toarray(), unmemoized[:, [2, 0, 11, 28]])
        ref = ((raw.astype(np.float64) * c_pos) ** p) if p != 0.5 else np.sqrt(raw.astype(np.float64) * c_pos)
        if p == 0.5:
            np.testing.assert_array_equal(y.toarray(), ref)
        else:
            np.testing.assert_allclose(y.toarray(), ref, rtol=1e-15, atol=0.0)

    # Negative / -0.0 column weights produce identical NaN & +0.0 canonicalization
    y_nan = np.sqrt(x * c_edge)
    ref_nan = np.sqrt(raw.astype(np.float64) * c_edge)
    np.testing.assert_array_equal(y_nan.toarray(), ref_nan)

    # Guarded SpMM & rSpMM (normal band + 0.0 masked column + multi-panel K=140)
    r_norm = rng.uniform(0.1, 4.0, size=(37, 1))
    z_view = np.log1p(x * r_norm) * c_edge
    z_dense = np.log1p(raw.astype(np.float64) * r_norm) * c_edge
    for k_cols in (5, 140):
        d_mat = rng.standard_normal((29, k_cols))
        u_mat = rng.standard_normal((37, k_cols))
        np.testing.assert_allclose(z_view @ d_mat, z_dense @ d_mat, rtol=1e-13, atol=1e-13)
        np.testing.assert_allclose(z_view.T @ u_mat, z_dense.T @ u_mat, rtol=1e-13, atol=1e-13)
