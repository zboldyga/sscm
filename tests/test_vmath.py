"""Tests for `vmath.h` SIMD vector math, `< 64` bitmask Row LUT, and chunked `EVAL_LUT` / `EVAL_INLINE` kernels."""

from __future__ import annotations

import numpy as np
import pytest
import scipy.sparse as sp

import sscm
from sscm._lib import M


def _make_high_and_mixed_csr(n_rows: int = 96, n_cols: int = 260, seed: int = 20261124) -> sp.csr_matrix:
    """Include all-ones tiles, <64 UMI tiles, mixed <64 & >=64 tiles, and pure >=64 high-count tiles."""
    rng = np.random.default_rng(seed)
    dense = np.zeros((n_rows, n_cols), dtype=np.uint32)
    for r in range(n_rows):
        if r % 4 == 0:
            # All-ones row (exercises `H.all_ones` across both EVAL_LUT and EVAL_INLINE!)
            cols = rng.choice(n_cols, size=75, replace=False)
            dense[r, cols] = 1
        elif r % 4 == 1:
            # Pure <64 UMI row with chunk lengths crossing 64 (e.g. 131 nonzeros)
            cols = rng.choice(n_cols, size=131, replace=False)
            dense[r, cols] = rng.integers(1, 63, size=131, dtype=np.uint32)
        elif r % 4 == 2:
            # Mixed <64 and >=64 Smart-seq2 / CITE-seq style row up to 500,000
            cols = rng.choice(n_cols, size=145, replace=False)
            hi = np.exp(rng.normal(4.5, 2.2, size=145)).astype(np.uint32)
            dense[r, cols] = np.clip(hi, 1, 500_000)
        else:
            # Dense high-count row including boundary counts 63, 64, 65, 65535, 1_000_000
            cols = np.arange(n_cols)
            vals = rng.integers(64, 200_000, size=n_cols, dtype=np.uint32)
            vals[:6] = np.array([1, 2, 63, 64, 65, 1_000_000], dtype=np.uint32)
            dense[r, cols] = vals
    return sp.csr_matrix(dense)


@pytest.mark.parametrize("tile_height", [1, 8])
@pytest.mark.parametrize("out_dtype", [np.float64, np.float32])
def test_lut_and_inline_chunk_ops_parity(tile_height: int, out_dtype: np.dtype) -> None:
    """Verify Row-LUT (`< 64` & `>= 64`) and INLINE (`TF-IDF`, `TPM`, `c_post`) across all C kernels."""
    csr = _make_high_and_mixed_csr()
    N, G = csr.shape
    rng = np.random.default_rng(99)

    st = sscm.Store.from_csr(csr, cut_step=128, tile_height=tile_height, validate=True)
    X_base = sscm.SSCMMatrix(st, dtype=np.float64)
    dense_f64 = csr.toarray().astype(np.float64)

    sf = (1e4 / np.maximum(dense_f64.sum(axis=1, keepdims=True), 1.0))
    idf = np.log1p(N / np.maximum((dense_f64 > 0).sum(axis=0, keepdims=True), 1.0))
    c_post = rng.uniform(-1.8, 2.3, size=(1, G))
    r_post = rng.uniform(0.4, 1.9, size=(N, 1))

    pipelines = [
        # 1. Canonical scale -> log1p (`EVAL_LUT`, >= 64 SIMD chunk path)
        ("cp10k_log1p", np.log1p(X_base * sf).astype(out_dtype), np.log1p(dense_f64 * sf).astype(out_dtype)),
        # 2. log2(TPM + 1) (`EVAL_INLINE`: COLMUL -> ROWMUL -> LOG1P(base=2))
        (
            "tpm_log2",
            ((X_base * idf * sf).log1p(base=2)).astype(out_dtype),
            (np.log1p(dense_f64 * idf * sf) / np.log(2.0)).astype(out_dtype),
        ),
        # 3. TF-IDF + trailing c_post + r_post (`EVAL_INLINE` with both r_post and c_post!)
        (
            "tfidf_rc_post",
            (np.log1p((X_base * sf) * idf) * r_post * c_post).astype(out_dtype),
            (np.log1p((dense_f64 * sf) * idf) * r_post * c_post).astype(out_dtype),
        ),
        # 4. arcsinh(X / 5) (`EVAL_LUT` ASINH) + INLINE arcsinh(X * idf * 0.1)
        ("asinh_lut", np.arcsinh(X_base * 0.2).astype(out_dtype), np.arcsinh(dense_f64 * 0.2).astype(out_dtype)),
        (
            "asinh_inline",
            np.arcsinh((X_base * idf) * -0.05).astype(out_dtype),
            np.arcsinh((dense_f64 * idf) * -0.05).astype(out_dtype),
        ),
        # 5. expm1 & pow (`0.25`, `0.5`, `1.35`)
        (
            "expm1_inline",
            np.expm1((X_base * sf * idf) * 1e-4).astype(out_dtype),
            np.expm1((dense_f64 * sf * idf) * 1e-4).astype(out_dtype),
        ),
        ("pow_025", ((X_base * sf) ** 0.25).astype(out_dtype), ((dense_f64 * sf) ** 0.25).astype(out_dtype)),
        ("pow_135", ((X_base * sf * 1e-2) ** 1.35).astype(out_dtype), ((dense_f64 * sf * 1e-2) ** 1.35).astype(out_dtype)),
    ]

    W = rng.standard_normal((G, 19)).astype(out_dtype)
    W_sp = sp.random(G, 15, density=0.18, format="csr", random_state=rng, dtype=out_dtype)
    U = rng.standard_normal((N, 17)).astype(out_dtype)
    codes = rng.integers(-1, 4, size=N, dtype=np.int32)
    sub_cols = np.array([250, 3, 129, 0, 64, 65, 199], dtype=np.int64)

    rtol = 1e-12 if out_dtype == np.float64 else 2e-5
    atol = 1e-12 if out_dtype == np.float64 else 2e-5

    for name, Y, ref in pipelines:
        if "inline" in name or "tpm" in name or "tfidf" in name:
            assert Y.pipeline.eval_mode == M.EVAL_INLINE
        else:
            assert Y.pipeline.eval_mode == M.EVAL_LUT

        # Materializations: C-dense, F-dense, CSR, CSC, subsetted CSR/dense
        np.testing.assert_allclose(Y.toarray(order="C"), ref, rtol=rtol, atol=atol, err_msg=name)
        np.testing.assert_allclose(Y.toarray(order="F"), ref, rtol=rtol, atol=atol, err_msg=name)
        np.testing.assert_allclose(Y.tocsr().toarray(), ref, rtol=rtol, atol=atol, err_msg=name)
        np.testing.assert_allclose(Y.tocsc().toarray(), ref, rtol=rtol, atol=atol, err_msg=name)
        np.testing.assert_allclose(Y[:, sub_cols].tocsr().toarray(), ref[:, sub_cols], rtol=rtol, atol=atol, err_msg=name)
        np.testing.assert_allclose(Y[:, sub_cols].toarray(), ref[:, sub_cols], rtol=rtol, atol=atol, err_msg=name)

        # Reductions (fast_col_mv axis=0 + row/col full stats + group_reduce)
        ref64 = ref.astype(np.float64)
        m0, v0 = Y.mean_var(axis=0, correction=1)
        np.testing.assert_allclose(m0, ref64.mean(axis=0), rtol=rtol, atol=atol, err_msg=name)
        np.testing.assert_allclose(v0, ref64.var(axis=0, ddof=1), rtol=max(rtol * 10, 1e-10), atol=max(atol * 10, 1e-10), err_msg=name)
        np.testing.assert_allclose(Y.sum(axis=1), ref64.sum(axis=1), rtol=rtol, atol=atol, err_msg=name)
        np.testing.assert_allclose(Y.min(axis=0), ref64.min(axis=0), rtol=rtol, atol=atol, err_msg=name)
        np.testing.assert_allclose(Y.max(axis=1), ref64.max(axis=1), rtol=rtol, atol=atol, err_msg=name)

        gr = Y.group_reduce(codes, 4)
        for g in range(4):
            gm = codes == g
            np.testing.assert_allclose(gr["sum"][g], ref64[gm].sum(axis=0), rtol=rtol, atol=atol, err_msg=name)

        # SpMM, sparse-RHS SpMM, and rSpMM (both full and column-subsetted)
        np.testing.assert_allclose(Y @ W, ref @ W, rtol=max(rtol * 10, 1e-11), atol=max(atol * 10, 1e-11), err_msg=name)
        np.testing.assert_allclose(Y @ W_sp, ref @ W_sp.toarray(), rtol=max(rtol * 10, 1e-11), atol=max(atol * 10, 1e-11), err_msg=name)
        np.testing.assert_allclose(U.T @ Y, U.T @ ref, rtol=max(rtol * 10, 1e-11), atol=max(atol * 10, 1e-11), err_msg=name)
        np.testing.assert_allclose(
            U.T @ Y[:, sub_cols],
            U.T @ ref[:, sub_cols],
            rtol=max(rtol * 10, 1e-11),
            atol=max(atol * 10, 1e-11),
            err_msg=name,
        )


def test_vmath_domain_edges_and_rounding_opcodes() -> None:
    """Verify domain edge cases (`log1p(-1) == -inf`, `log1p(<-1) == NaN`, `-0.0 -> +0.0`, clip/gt/sign/round)."""
    arr = np.array(
        [
            [0, 1, 2, 10, 100, 100_000],
            [1, 0, 64, 65, 500, 0],
        ],
        dtype=np.uint32,
    )
    X = sscm.SSCMMatrix(sp.csr_matrix(arr), dtype=np.float64)
    dense = arr.astype(np.float64)

    # 1. Domain edges in `log1p`: x * (-0.5) gives -0.5 (finite), -1.0 (-inf), and < -1.0 (NaN); structural 0 stays 0!
    with np.errstate(divide="ignore", invalid="ignore"):
        Y_dom = np.log1p(X * (-0.5))
        ref_dom = np.log1p(dense * (-0.5))
    got_dom = Y_dom.toarray()
    assert np.isneginf(got_dom[0, 2]) and np.isneginf(ref_dom[0, 2])
    assert np.isnan(got_dom[0, 3]) and np.isnan(ref_dom[0, 3])
    assert got_dom[0, 0] == 0.0 and not np.signbit(got_dom[0, 0])
    fin = np.isfinite(ref_dom)
    np.testing.assert_allclose(got_dom[fin], ref_dom[fin], rtol=1e-15, atol=1e-15)

    # 2. Rounding, clip, abs, sign, gt in both EVAL_LUT and INLINE (`COLMUL`) modes
    cw = np.array([[0.33, -1.25, 0.75, -0.4, 1.1, 0.02]], dtype=np.float64)
    for fn in [
        lambda m: np.floor(m),
        lambda m: np.ceil(m),
        lambda m: np.rint(m),
        lambda m: np.trunc(m),
        lambda m: np.abs(m),
        lambda m: np.sign(m),
        lambda m: np.clip(m, -20.0, 25.0),
    ]:
        Y_in = fn(X * cw)
        ref_in = fn(dense * cw)
        got_in = Y_in.toarray()
        np.testing.assert_allclose(got_in, ref_in, rtol=1e-15, atol=1e-15)
        # Ensure zero entries are canonical +0.0 (never -0.0)
        zeros = got_in == 0.0
        assert not np.any(np.signbit(got_in[zeros]))

    # 3. Threshold `>` (`SSCM_OP_GT`) and `SSCM_VT_INT` + `c_post` non-commutativity guard in SpMM
    Y_gt = (X * np.array([[1.0, 2.0, 0.5, 1.0, 1.0, 1.0]]) > 50.0).astype(np.float64)
    ref_gt = ((dense * np.array([[1.0, 2.0, 0.5, 1.0, 1.0, 1.0]])) > 50.0).astype(np.float64)
    np.testing.assert_array_equal(Y_gt.toarray(), ref_gt)

    Y_int_cpost = (np.log1p(X * 0.7) * np.array([[2.3, 1.9, 3.1, 0.4, 1.7, 2.2]])).astype(np.int64)
    ref_int_cpost = np.trunc(np.log1p(dense * 0.7) * np.array([[2.3, 1.9, 3.1, 0.4, 1.7, 2.2]]))
    np.testing.assert_array_equal(Y_int_cpost.toarray(), ref_int_cpost.astype(np.int64))
    D_f64 = np.ones((6, 3), dtype=np.float64)
    out_i = np.zeros((2, 3), dtype=np.float64)
    M.matmul(Y_int_cpost._core_view(force_f64=False), D_f64, 3, 3, M.OK_F64, 1, out_i, 3)
    np.testing.assert_allclose(out_i, ref_int_cpost @ D_f64, rtol=1e-14, atol=1e-14)

    Y_f32_cpost = (np.log1p(X * 0.7) * np.array([[2.3, 1.9, 3.1, 0.4, 1.7, 2.2]])).astype(np.float32)
    ref_f32_cpost = (np.log1p(dense * 0.7) * np.array([[2.3, 1.9, 3.1, 0.4, 1.7, 2.2]])).astype(np.float32)
    D_f32 = np.ones((6, 3), dtype=np.float32)
    np.testing.assert_allclose(Y_f32_cpost @ D_f32, ref_f32_cpost @ D_f32, rtol=1e-6, atol=1e-6)


@pytest.mark.parametrize("tile_height", [1, 4, 16])
def test_hybrid_outliers_col_subset_group_reduce_pca_and_topn(tile_height: int) -> None:
    """Adversarial regression test:
    - Chunks with mostly `< 64` entries + 1..5 sparse `>= 64` outliers (`VMATH_HYBRID_MAX_HI` path)
    - High-selectivity column subsetting (`>70` cols so `use_seek` is bypassed, exercising chunk pre-filtering)
    - Direct Grid-Row SIMD chunk evaluation (`tile_height in {1, 4, 16}` with unaligned tail rows `N = 131`)
    - `SpMM`, `rSpMM`, `toarray`, `mean_var`, `group_reduce`, `pca`, `tocsc`, and `row_topn_sums` across `EVAL_LUT`, `INLINE`, and `c_post`.
    """
    rng = np.random.default_rng(20261125)
    N, G = 131, 320
    dense = np.zeros((N, G), dtype=np.uint32)
    for r in range(N):
        cols = rng.choice(G, size=180, replace=False)
        vals = rng.integers(1, 20, size=180, dtype=np.uint32)
        # Inject 1..4 `>= 64` outliers per row so every 64-chunk exercises the hybrid `<64` LUT + `>=64` SIMD path
        out_idx = rng.choice(180, size=(r % 4) + 1, replace=False)
        vals[out_idx] = rng.integers(64, 50_000, size=len(out_idx), dtype=np.uint32)
        dense[r, cols] = vals

    csr = sp.csr_matrix(dense)
    st = sscm.Store.from_csr(csr, cut_step=128, tile_height=tile_height, validate=True)
    X = sscm.SSCMMatrix(st, dtype=np.float64)
    ref_raw = dense.astype(np.float64)

    sf = 1e4 / np.maximum(ref_raw.sum(axis=1, keepdims=True), 1.0)
    idf = np.log1p(N / np.maximum((ref_raw > 0).sum(axis=0, keepdims=True), 1.0))
    c_scale = rng.uniform(0.5, 2.5, size=(1, G))
    groups = rng.integers(0, 4, size=N, dtype=np.int32)
    W_full = np.ascontiguousarray(rng.standard_normal((G, 16)))
    U_full = np.ascontiguousarray(rng.standard_normal((N, 16)))
    # 75 non-contiguous columns (>64 so dense/csc use chunked pre-filtering rather than 64-col seek)
    hvg75 = rng.choice(G, size=75, replace=False).astype(np.int64)
    W_sub = np.ascontiguousarray(W_full[hvg75])

    for Y, ref in [
        (np.log1p(X * sf), np.log1p(ref_raw * sf)),
        (np.log1p((X * sf) * idf) * c_scale, np.log1p((ref_raw * sf) * idf) * c_scale),
    ]:
        # Full-matrix & subsetted direct Grid-Row SIMD chunk parity (`SpMM`, `rSpMM`, `toarray`, `mean_var`)
        np.testing.assert_allclose(Y @ W_full, ref @ W_full, rtol=1e-12, atol=1e-12)
        np.testing.assert_allclose(Y.T @ U_full, ref.T @ U_full, rtol=1e-12, atol=1e-12)
        np.testing.assert_allclose(Y.astype(np.float32) @ W_full.astype(np.float32),
                                   ref.astype(np.float32) @ W_full.astype(np.float32), rtol=1e-4, atol=1e-4)
        np.testing.assert_allclose(Y.astype(np.float32).T @ U_full.astype(np.float32),
                                   ref.astype(np.float32).T @ U_full.astype(np.float32), rtol=1e-4, atol=1e-4)
        np.testing.assert_allclose(Y.toarray(), ref, rtol=1e-12, atol=1e-12)
        m_full, v_full = Y.mean_var(axis=0, correction=1)
        np.testing.assert_allclose(m_full, ref.mean(axis=0), rtol=1e-12, atol=1e-12)
        np.testing.assert_allclose(v_full, ref.var(axis=0, ddof=1), rtol=1e-11, atol=1e-11)

        Y_sub = Y[:, hvg75]
        ref_sub = ref[:, hvg75]

        np.testing.assert_allclose(Y_sub @ W_sub, ref_sub @ W_sub, rtol=1e-12, atol=1e-12)
        np.testing.assert_allclose(Y_sub.T @ U_full, ref_sub.T @ U_full, rtol=1e-12, atol=1e-12)
        np.testing.assert_allclose(Y_sub.toarray(), ref_sub, rtol=1e-12, atol=1e-12)
        np.testing.assert_allclose(Y_sub.tocsr().toarray(), ref_sub, rtol=1e-12, atol=1e-12)
        np.testing.assert_allclose(Y_sub.tocsc().toarray(), ref_sub, rtol=1e-12, atol=1e-12)
        m_got, v_got = Y_sub.mean_var(axis=0, correction=1)
        np.testing.assert_allclose(m_got, ref_sub.mean(axis=0), rtol=1e-12, atol=1e-12)
        np.testing.assert_allclose(v_got, ref_sub.var(axis=0, ddof=1), rtol=1e-11, atol=1e-11)
        np.testing.assert_allclose(Y_sub.sum(axis=1), ref_sub.sum(axis=1), rtol=1e-12, atol=1e-12)

        # row_topn_sums on full & subsetted transformed views
        topn_got = Y_sub.row_topn_sums([5, 25])
        part = np.sort(ref_sub, axis=1)[:, ::-1]
        np.testing.assert_allclose(topn_got[:, 0], part[:, :5].sum(axis=1), rtol=1e-12, atol=1e-12)
        np.testing.assert_allclose(topn_got[:, 1], part[:, :25].sum(axis=1), rtol=1e-12, atol=1e-12)

        # group_reduce parity across full & subsetted transformed views
        gr_full = Y.group_reduce(groups, 4)
        gr_sub = Y_sub.group_reduce(groups, 4)
        np.testing.assert_allclose(gr_sub["sum"], gr_full["sum"][:, hvg75], rtol=1e-12, atol=1e-12)
        np.testing.assert_allclose(gr_sub["sumsq"], gr_full["sumsq"][:, hvg75], rtol=1e-11, atol=1e-11)
        np.testing.assert_array_equal(gr_sub["nnz"], gr_full["nnz"][:, hvg75])

        # Zero-centered PCA (`shifted_item` panel decode) on subsetted columns
        pca_res = sscm.linalg.pca(Y_sub.astype(np.float32), n_components=8, zero_center=True, svd_solver="covariance_eigh")
        centered = ref_sub - ref_sub.mean(axis=0, keepdims=True)
        _, s_ref, _ = np.linalg.svd(centered, full_matrices=False)
        np.testing.assert_allclose(pca_res.singular_values, s_ref[:8], rtol=2e-4, atol=2e-4)

