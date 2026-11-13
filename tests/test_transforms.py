"""Behavioral and algebraic tests for canonicalizing two-layer transformations (`_transforms.py`)."""

from __future__ import annotations

import numpy as np
import pytest
import scipy.sparse as sp

import cscm
from cscm._lib import M
from cscm._transforms import CompositeOffset, GroupOffset, LowRankOffset


def _make_counts(seed: int = 11, shape: tuple[int, int] = (140, 96), density: float = 0.14) -> sp.csr_matrix:
    rng = np.random.default_rng(seed)
    mask = rng.random(shape) < density
    vals = rng.geometric(p=0.38, size=shape).astype(np.int32)
    arr = np.where(mask, vals, 0)
    return sp.csr_matrix(arr)


def test_trailing_scales_hoist_to_lut16_tier():
    csr = _make_counts(seed=1)
    N, G = csr.shape
    rng = np.random.default_rng(2)
    r = rng.uniform(0.2, 3.0, size=(N, 1))
    c = rng.uniform(-2.0, 2.5, size=(1, G))

    X = cscm.CSCMMatrix(csr, dtype=np.float64)
    # Standard workflow: normalize rows -> log1p -> column scale (e.g. unit-variance scaling)
    Y = np.log1p(X * r) * c

    assert Y.pipeline.eval_mode == M.EVAL_LUT16
    assert Y.pipeline.c_post is not None
    assert all(op.code != M.OP_COLMUL for op in Y.pipeline.ops)

    ref = np.log1p(csr.toarray().astype(np.float64) * r) * c
    np.testing.assert_allclose(Y.toarray(), ref, rtol=1e-13, atol=1e-13)
    np.testing.assert_allclose(Y.tocsr().toarray(), ref, rtol=1e-13, atol=1e-13)


def test_colmul_commutation_positive_vs_ieee754_nonpositive_guards():
    csr = _make_counts(seed=3, shape=(64, 48), density=0.2)
    _, G = csr.shape
    rng = np.random.default_rng(4)
    X = cscm.CSCMMatrix(csr, dtype=np.float64)
    dense = csr.toarray().astype(np.float64)

    # 1. Strictly positive finite column weights commute past sqrt and pow(p) -> stays on LUT16!
    w_pos = rng.uniform(0.1, 4.0, size=(1, G))
    Y_sqrt = np.sqrt(X * w_pos)
    assert Y_sqrt.pipeline.eval_mode == M.EVAL_LUT16
    np.testing.assert_allclose(Y_sqrt.toarray(), np.sqrt(dense * w_pos), rtol=1e-13, atol=1e-13)

    Y_pow = (X * w_pos) ** 1.75
    assert Y_pow.pipeline.eval_mode == M.EVAL_LUT16
    np.testing.assert_allclose(Y_pow.toarray(), (dense * w_pos) ** 1.75, rtol=1e-13, atol=1e-13)

    # 2. Negative column weights MUST NOT commute past sqrt (sqrt(-x) -> NaN on nonzeros, 0 on structural zeros!)
    w_neg = w_pos.copy()
    w_neg[0, 3] = -2.0
    # Ensure column 3 has at least one nonzero entry
    dense_with_c3 = dense.copy()
    dense_with_c3[0, 3] = 5.0
    X2 = cscm.CSCMMatrix(sp.csr_matrix(dense_with_c3.astype(np.int32)), dtype=np.float64)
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


def test_adjacent_folding_and_log1p_expm1_cancellation():
    csr = _make_counts(seed=7, shape=(50, 40))
    N, _ = csr.shape
    X = cscm.CSCMMatrix(csr, dtype=np.float64)
    dense = csr.toarray().astype(np.float64)

    # Adjacent scalar muls, row muls, clips, and log1p -> expm1 cancellation
    r1 = np.linspace(0.5, 2.0, N)[:, None]
    r2 = np.linspace(1.2, 0.4, N)[:, None]
    Y = np.expm1(np.log1p((X * 2.0) * 3.5 * r1 * r2))
    # log1p + expm1 canceled; trailing row scales hoisted into `r_post`!
    assert len(Y.pipeline.ops) == 0
    assert Y.pipeline.r_post is not None
    np.testing.assert_allclose(Y.toarray(), dense * 7.0 * r1 * r2, rtol=1e-12, atol=1e-12)

    # Negative inputs before log1p MUST NOT cancel expm1(log1p(-2)) (since log1p(-2) is NaN!)
    dense_neg = dense.copy()
    dense_neg[0, 0] = 4.0
    Xn = cscm.CSCMMatrix(sp.csr_matrix(dense_neg.astype(np.int32)), dtype=np.float64)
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
    X_base = (np.log1p(cscm.CSCMMatrix(csr, dtype=np.float64) * r_scale)) * c_scale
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

    with cscm.decode_limit(64_000):
        with pytest.raises(cscm.CSCMMemoryError):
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
        np.testing.assert_allclose(Y.row_topn([1, 5, 12]), np.cumsum(np.sort(ref, axis=1)[:, ::-1], axis=1)[:, [0, 4, 11]], rtol=1e-11, atol=1e-11)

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
