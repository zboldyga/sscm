"""Comprehensive regression & adversarial tests for the Independent Kernel & Benchmark Audit remediations."""

from __future__ import annotations

import ast
import os
import sys
import warnings
from pathlib import Path

os.environ.setdefault("NUMBA_THREADING_LAYER", "workqueue")

import anndata as ad
import numpy as np
import pandas as pd
import pytest
import scipy.sparse as sp
from scipy.stats import mannwhitneyu

import sscm
try:
    import scanpy as sc
except ModuleNotFoundError as exc:
    if exc.name != "scanpy":
        raise
    sc = None

try:
    import sscm_methods
except ImportError:
    sscm_methods = None  # type: ignore[assignment]
try:
    from sscm_methods import wilcoxon
except ImportError:
    wilcoxon = None  # type: ignore[assignment]
try:
    import sscm_scverse
except ImportError:
    sscm_scverse = None  # type: ignore[assignment]
try:
    import sscm_torch
except ImportError:
    sscm_torch = None  # type: ignore[assignment]
from sscm._transforms import TransformPipeline

_BENCH_DIR = Path(__file__).resolve().parent.parent / "benchmarks"
if str(_BENCH_DIR) not in sys.path:
    sys.path.insert(0, str(_BENCH_DIR))


# ---------------------------------------------------------------------------
# 1. [C1] Empty / All-Zero Row Slices (`Store.slice_rows`, `copy()`, `Store.concat`)
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("tile_height", [1, 16])
def test_c1_empty_and_all_zero_row_slices_and_concat(tmp_path: Path, tile_height: int) -> None:
    if sscm_scverse is not None:
        sscm_scverse.enable()
    rng = np.random.default_rng(101 + tile_height)
    dense = np.zeros((40, 24), dtype=np.int32)
    # Rows 5..12 are all-zero empty droplets; remaining rows have nonzeros across many columns (S > 0)
    active_rows = [r for r in range(40) if not (5 <= r <= 12)]
    dense[active_rows] = rng.poisson(1.2, size=(len(active_rows), 24)).astype(np.int32)
    csr = sp.csr_matrix(dense, dtype=np.int32)

    st = sscm.Store.from_csr(csr, tile_height=tile_height)
    assert st.nnz > 0

    # 1a. Empty slice `rows=[]`
    st_empty = st.slice_rows(np.zeros(0, dtype=np.int64))
    assert st_empty.n_rows == 0 and st_empty.n_cols == 24 and st_empty.nnz == 0
    assert st_empty.col_nnz_exact is True
    assert st_empty.has_row_order is False
    np.testing.assert_array_equal(st_empty.col_nnz, np.zeros(24, dtype=np.uint32))

    # 1b. Non-empty slice of all-zero droplet rows (`n_rows=8, total_nnz=0` from `S > 0` parent)
    zero_rows = np.arange(5, 13, dtype=np.int64)
    st_zeros = st.slice_rows(zero_rows)
    assert st_zeros.n_rows == 8 and st_zeros.n_cols == 24 and st_zeros.nnz == 0
    assert st_zeros.col_nnz_exact is True
    assert st_zeros.has_row_order is False
    np.testing.assert_array_equal(st_zeros.col_nnz, np.zeros(24, dtype=np.uint32))

    # 1c. AnnData `.copy()` and H5AD/Zarr round-trip on `[:0]` and `[zero_rows]`
    adata = ad.AnnData(X=sscm.SSCMMatrix(st, dtype=np.float32))
    a_empty = adata[:0].copy()
    assert a_empty.shape == (0, 24)
    assert a_empty.X.toarray().shape == (0, 24)
    assert a_empty.X.tocsr().nnz == 0

    a_zeros = adata[zero_rows].copy()
    assert a_zeros.shape == (8, 24)
    np.testing.assert_array_equal(a_zeros.X.toarray(), np.zeros((8, 24), dtype=np.float32))
    assert a_zeros.X.tocsr().nnz == 0
    mv_m, mv_v = a_zeros.X.mean_var(axis=0)
    np.testing.assert_array_equal(mv_m, 0.0)
    np.testing.assert_array_equal(mv_v, 0.0)

    h5_p = tmp_path / f"zeros_th{tile_height}.h5ad"
    a_zeros.write_h5ad(h5_p)
    a_rt = ad.read_h5ad(h5_p)
    np.testing.assert_array_equal(a_rt.X.toarray(), np.zeros((8, 24), dtype=np.float32))

    # 1d. `Store.concat` on zero-nnz stores
    st_cat = sscm.Store.concat([st_empty, st_zeros, st_zeros])
    assert st_cat.n_rows == 16 and st_cat.n_cols == 24 and st_cat.nnz == 0
    np.testing.assert_array_equal(sscm.SSCMMatrix(st_cat).toarray(), np.zeros((16, 24), dtype=np.uint32))


# ---------------------------------------------------------------------------
# 2. [C5.1 & M5.1] Lazy `(X != 0)` / `.astype(bool)` & Written-Order `.astype(float32)` Preservation
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("tile_height", [1, 16])
def test_c5_lazy_bool_not_equal_and_int_truncation_never_erased(tile_height: int) -> None:
    rng = np.random.default_rng(202 + tile_height)
    raw = rng.poisson(2.2, size=(36, 20)).astype(np.int32)
    st = sscm.Store.from_csr(sp.csr_matrix(raw), tile_height=tile_height)
    X = sscm.SSCMMatrix(st)

    W = rng.standard_normal((20, 5))
    WL = rng.standard_normal((4, 36))
    gid = (np.arange(36) % 3).astype(np.int32)

    # 2a. `(X != 0)` and `.astype(bool)` on positive, negative, and explicit-zero-multiplied pipelines
    r_mult = rng.uniform(0.5, 2.5, size=36)
    r_mult[3] = 0.0  # row 3 scaled to exact 0 -> `(X_scaled != 0)` must be False on row 3!
    c_mult = rng.uniform(-2.0, 2.0, size=20)
    c_mult[5] = 0.0

    X_scaled = (X.astype(np.float64) * r_mult[:, None]) * c_mult[None, :]
    ref_scaled = (raw.astype(np.float64) * r_mult[:, None]) * c_mult[None, :]

    for B_sscm, ref_bool in [
        (X != 0, raw != 0),
        (np.not_equal(X, 0), raw != 0),
        (X.astype(bool), raw != 0),
        (X_scaled != 0, ref_scaled != 0.0),
        (X_scaled.astype(bool), ref_scaled != 0.0),
    ]:
        ref_f64 = ref_bool.astype(np.float64)
        assert B_sscm.dtype == np.dtype(bool)
        np.testing.assert_array_equal(B_sscm.toarray(), ref_bool)
        np.testing.assert_array_equal(B_sscm.tocsr().toarray(), ref_bool)
        np.testing.assert_array_equal(B_sscm.tocsc().toarray(), ref_bool)
        assert float(B_sscm.sum()) == pytest.approx(float(ref_f64.sum()))
        np.testing.assert_allclose(B_sscm.sum(axis=0), ref_f64.sum(axis=0), rtol=1e-12, atol=1e-12)
        np.testing.assert_allclose(B_sscm.sum(axis=1), ref_f64.sum(axis=1), rtol=1e-12, atol=1e-12)
        m0, v0 = B_sscm.mean_var(axis=0)
        np.testing.assert_allclose(m0, ref_f64.mean(axis=0), rtol=1e-12, atol=1e-12)
        np.testing.assert_allclose(v0, ref_f64.var(axis=0, ddof=0), rtol=1e-12, atol=1e-12)
        gm, gv, _ = B_sscm.group_mean_var(gid, 3)
        for g in range(3):
            np.testing.assert_allclose(gm[g], ref_f64[gid == g].mean(axis=0), rtol=1e-12, atol=1e-12)
            np.testing.assert_allclose(gv[g], ref_f64[gid == g].var(axis=0, ddof=0), rtol=1e-12, atol=1e-12)
        np.testing.assert_allclose(B_sscm @ W, ref_f64 @ W, rtol=1e-12, atol=1e-12)
        np.testing.assert_allclose(WL @ B_sscm, WL @ ref_f64, rtol=1e-12, atol=1e-12)

        # Subsequent `.astype(float64)` and `- mu` offset must NEVER erase booleanization!
        B_f64 = B_sscm.astype(np.float64)
        np.testing.assert_allclose(B_f64.toarray(), ref_f64, rtol=1e-12, atol=1e-12)
        mu_col = rng.standard_normal(20)
        B_off = B_f64 - mu_col
        np.testing.assert_allclose(B_off.toarray(), ref_f64 - mu_col[None, :], rtol=1e-12, atol=1e-12)
        np.testing.assert_allclose(B_off @ W, (ref_f64 - mu_col[None, :]) @ W, rtol=1e-12, atol=1e-12)

    # 2b. Written-order `.astype(np.float32)` quantization on scaled pipelines (with both `r_post` and `c_post`)
    # and strict rejection of narrow/signed integer view casts
    X_f32_q = ((X.astype(np.float64) * 0.3) * c_mult[None, :]).astype(np.float32)
    ref_f32_q = ((raw.astype(np.float64) * 0.3) * c_mult[None, :]).astype(np.float32)
    ref_q64 = ref_f32_q.astype(np.float64)

    assert X_f32_q.dtype == np.dtype(np.float32)
    np.testing.assert_array_equal(X_f32_q.toarray(), ref_f32_q)
    np.testing.assert_array_equal(X_f32_q.tocsr().toarray(), ref_f32_q)
    assert float(X_f32_q.sum(dtype=np.float64)) == pytest.approx(float(ref_q64.sum()), rel=1e-12, abs=1e-12)
    mt0, vt0 = X_f32_q.mean_var(axis=0)
    np.testing.assert_allclose(mt0, ref_q64.mean(axis=0), rtol=1e-12, atol=1e-12)
    np.testing.assert_allclose(vt0, ref_q64.var(axis=0, ddof=0), rtol=1e-12, atol=1e-12)
    np.testing.assert_allclose(X_f32_q.astype(np.float64) @ W, ref_q64 @ W, rtol=1e-12, atol=1e-12)

    with pytest.raises(TypeError, match="Unsupported SSCMMatrix view dtype"):
        _ = ((X.astype(np.float64) * 0.5) * c_mult[None, :]).astype(np.int32)
    with pytest.raises(ValueError, match="uint32"):
        _ = (X.astype(np.float64) * 0.5).astype(np.uint32)

    # `vstack` of quantized pipelines
    vs_b = sscm.vstack([X != 0, X_scaled != 0])
    np.testing.assert_array_equal(vs_b.toarray(), np.vstack([raw != 0, ref_scaled != 0.0]))

    # Casting an offset-shifted matrix to `bool` or `uint32` raises `ValueError`; `int32` raises `TypeError`
    X_centered = X.astype(np.float64) - np.ones(20, dtype=np.float64)
    with pytest.raises(ValueError, match="additive offset"):
        _ = X_centered.astype(bool)
    with pytest.raises(ValueError, match="uint32"):
        _ = X_centered.astype(np.uint32)
    with pytest.raises(TypeError, match="Unsupported SSCMMatrix view dtype"):
        _ = X_centered.astype(np.int32)


# ---------------------------------------------------------------------------
# 3. [C1.1 & C1.2] Wilcoxon OOB `gid`, `gid == -1` Exclusion & `NaN` Propagation
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("tile_height", [1, 16])
def test_c1_wilcoxon_bounds_minus1_exclusion_and_nan_propagation(tile_height: int) -> None:
    if wilcoxon is None:
        pytest.skip("sscm_methods not installed")
    rng = np.random.default_rng(303 + tile_height)
    N, G, K = 60, 16, 4
    dense = rng.poisson(1.5, size=(N, G)).astype(np.int32)
    st = sscm.Store.from_csr(sp.csr_matrix(dense), tile_height=tile_height)
    X = np.log1p(sscm.SSCMMatrix(st, dtype=np.float64))
    ref_dense = np.log1p(dense.astype(np.float64))

    gid = (np.arange(N) % K).astype(np.int32)
    gid[:12] = -1  # 12 unselected observations

    # 3a. Strict OOB `group_id` & `ref_group` validation (including on empty `nnz == 0` store!)
    st_zero = sscm.Store.from_csr(sp.csr_matrix((N, G), dtype=np.int32), tile_height=tile_height)
    for M_chk in (X, sscm.SSCMMatrix(st_zero, dtype=np.float64)):
        bad_lo = gid.copy()
        bad_lo[0] = -2
        with pytest.raises(ValueError):
            wilcoxon(M_chk, bad_lo, K)
        bad_hi = gid.copy()
        bad_hi[5] = K
        with pytest.raises(ValueError):
            wilcoxon(M_chk, bad_hi, K)
        with pytest.raises(ValueError):
            wilcoxon(M_chk, gid, K, ref_group=-2)
        with pytest.raises(ValueError):
            wilcoxon(M_chk, gid, K, ref_group=K)

    # 3b. `gid == -1` excluded identically in `ref_group == -1` (`vs_rest`) and `ref_group == 0`
    valid = gid >= 0
    sub_ref = ref_dense[valid]
    sub_gid = gid[valid]
    for ref_g in (-1, 0):
        got = wilcoxon(X, gid, K, ref_group=ref_g, tie_correct=True, rank_dtype="float64")
        got_sub = wilcoxon(X[valid], sub_gid, K, ref_group=ref_g, tie_correct=True, rank_dtype="float64")
        np.testing.assert_allclose(got, got_sub, rtol=1e-13, atol=1e-13)
        for k in range(K):
            if ref_g >= 0 and k == ref_g:
                np.testing.assert_array_equal(got[k], 0.0)
                continue
            a = sub_ref[sub_gid == k]
            b = sub_ref[sub_gid != k] if ref_g < 0 else sub_ref[sub_gid == ref_g]
            res = mannwhitneyu(a, b, method="asymptotic", use_continuity=False, axis=0)
            np.testing.assert_allclose(np.abs(got[k]), np.abs(sp_norm_isf_two_sided(res.pvalue)), rtol=1e-5, atol=1e-5)

    # 3c. `NaN` propagation via `c_post` (col 3), `r_post` on active row, and `r_post` on excluded `gid == -1` row
    c_nan = np.ones(G, dtype=np.float64)
    c_nan[3] = np.nan
    z_cnan = wilcoxon(X * c_nan[None, :], gid, K, ref_group=-1)
    assert np.all(np.isnan(z_cnan[:, 3]))
    keep_cols = [j for j in range(G) if j != 3]
    np.testing.assert_allclose(z_cnan[:, keep_cols], wilcoxon(X, gid, K, ref_group=-1)[:, keep_cols], rtol=1e-13, atol=1e-13)

    # `r_post` NaN on an active row (`row 20`, `gid[20] >= 0`): every column with a stored nonzero in row 20 is NaN!
    r_nan_active = np.ones(N, dtype=np.float64)
    r_nan_active[20] = np.nan
    X_rnan = X * r_nan_active[:, None]
    z_rnan = wilcoxon(X_rnan, gid, K, ref_group=-1)
    exp_nan_cols = np.isnan(X_rnan.toarray()[valid]).any(axis=0)
    assert np.any(exp_nan_cols)
    np.testing.assert_array_equal(np.isnan(z_rnan).all(axis=0), exp_nan_cols)
    ok_r_cols = np.flatnonzero(~exp_nan_cols)
    if len(ok_r_cols) > 0:
        np.testing.assert_allclose(
            z_rnan[:, ok_r_cols], wilcoxon(X, gid, K, ref_group=-1)[:, ok_r_cols], rtol=1e-13, atol=1e-13
        )

    # Pairwise `ref_group == 0`: NaN in row 22 (`gid[22] == 2 != 0`)
    # must ONLY taint group 2 while leaving group 1 and group 3 exact (both C11 direct and GroupOffset fallback)!
    r_nan_g2 = np.ones(N, dtype=np.float64)
    r_nan_g2[22] = np.nan  # gid[22] == 2
    X_g2_nan = X * r_nan_g2[:, None]
    z_pair_ref = wilcoxon(X, gid, K, ref_group=0)
    z_pair_c = wilcoxon(X_g2_nan, gid, K, ref_group=0)
    g2_nan_cols = np.isnan(X_g2_nan.toarray()[gid == 2]).any(axis=0)
    assert np.any(g2_nan_cols)
    np.testing.assert_array_equal(z_pair_c[0], 0.0)
    np.testing.assert_allclose(z_pair_c[1], z_pair_ref[1], rtol=1e-13, atol=1e-13)
    np.testing.assert_allclose(z_pair_c[3], z_pair_ref[3], rtol=1e-13, atol=1e-13)
    np.testing.assert_array_equal(np.isnan(z_pair_c[2]), g2_nan_cols)
    # Match against GroupOffset Python fallback (`zero_go` has 0 values so ranks are identical)
    zero_go = sscm.GroupOffset(np.maximum(gid, 0), np.zeros((K, G), dtype=np.float64))
    X_g2_fb = sscm.SSCMMatrix._from_parts(
        st,
        TransformPipeline(
            X_g2_nan.pipeline.ops, X_g2_nan.pipeline.r_post, X_g2_nan.pipeline.c_post, zero_go, np.dtype(np.float64)
        ),
    )
    z_pair_fb = wilcoxon(X_g2_fb, gid, K, ref_group=0)
    np.testing.assert_allclose(z_pair_c, z_pair_fb, rtol=1e-13, atol=1e-13, equal_nan=True)

    # `r_post` NaN ONLY on an excluded `gid == -1` row (`row 2`) must NOT taint active cells!
    r_nan_excl = np.ones(N, dtype=np.float64)
    r_nan_excl[2] = np.nan
    z_rexcl = wilcoxon(X * r_nan_excl[:, None], gid, K, ref_group=-1)
    np.testing.assert_allclose(z_rexcl, wilcoxon(X, gid, K, ref_group=-1), rtol=1e-13, atol=1e-13)

    # Single-entry NaN via `ops` (`log1p(-2.0 * count)` -> `NaN` wherever col 7 > 0!)
    c_neg1 = np.ones(G, dtype=np.float64)
    c_neg1[7] = -2.0
    X_col7_nan = np.log1p(sscm.SSCMMatrix(st, dtype=np.float64) * c_neg1[None, :])
    z_op_nan = wilcoxon(X_col7_nan, gid, K, ref_group=-1)
    if np.any(dense[valid, 7] > 0):
        assert np.all(np.isnan(z_op_nan[:, 7]))
    other_cols = [j for j in range(G) if j != 7]
    np.testing.assert_allclose(
        z_op_nan[:, other_cols], wilcoxon(X, gid, K, ref_group=-1)[:, other_cols], rtol=1e-13, atol=1e-13
    )


def sp_norm_isf_two_sided(pval: np.ndarray) -> np.ndarray:
    from scipy.stats import norm

    return norm.isf(np.clip(pval * 0.5, 1e-300, 1.0))


# ---------------------------------------------------------------------------
# 4. [C2.1, M2.1, M2.2] `morans_i` Extreme `double` Weights & Scanpy Parity
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("tile_height", [1, 16])
@pytest.mark.parametrize("density", [0.04, 0.55])  # covers both sparse-slab and dense-slab (`>=25%`) C11 kernels!
def test_c2_morans_i_extreme_double_weights_asymmetric_and_scanpy_dispatch(tile_height: int, density: float) -> None:
    if sscm_methods is None or sscm_scverse is None or sc is None:
        pytest.skip("Scanpy dispatch requires scanpy, sscm_methods and sscm_scverse")
    sscm_scverse.enable()
    rng = np.random.default_rng(404 + tile_height + int(density * 100))
    N, G = 80, 20
    raw = (rng.random((N, G)) < density).astype(np.int32) * rng.integers(1, 15, size=(N, G), dtype=np.int32)
    raw[0, 1:] = np.maximum(raw[0, 1:], 1)
    raw[1, 1:] = 0
    raw[:, 0] = 0  # strictly 1 constant column (col 0) -> must produce NaN and trigger Scanpy UserWarning!
    csr_f32 = sp.csr_matrix(raw, dtype=np.float32)
    st = sscm.Store.from_csr(sp.csr_matrix(raw, dtype=np.int32), tile_height=tile_height)
    X_f32 = sscm.SSCMMatrix(st, dtype=np.float32)

    # Asymmetric directed graph `W` (`W != W.T`)
    W_base = sp.random(N, N, density=0.12, format="csr", random_state=rng, dtype=np.float64)
    W_base.setdiag(0.0)
    W_base.eliminate_zeros()

    # Scale invariance across `1.0`, `1e-47` (subnormal float32 -> 0 if cast!), `1e-35` (< old 1e-30 clamp!), and `1e39` (> float32 max!)
    ref_base = sc.metrics.morans_i(W_base, csr_f32.T)
    for scale in (1.0, 1e-35, 1e-47, 1e39):
        W_s = W_base.copy()
        W_s.data = W_s.data * scale
        got_s = sscm_methods.morans_i(X_f32, W_s)
        assert np.isnan(got_s[0])
        np.testing.assert_allclose(got_s[1:], ref_base[1:], rtol=2e-6, atol=2e-6)

    # Direct `sc.metrics.morans_i(W, adata.X.T)` value + `UserWarning` parity with `CSR`
    adata_sscm = ad.AnnData(X=X_f32)
    adata_csr = ad.AnnData(X=csr_f32)
    with pytest.warns(UserWarning, match="1 variables were constant"):
        mi_sscm = sc.metrics.morans_i(W_base, adata_sscm.X.T)
    with pytest.warns(UserWarning, match="1 variables were constant"):
        mi_csr = sc.metrics.morans_i(W_base, adata_csr.X.T)
    np.testing.assert_allclose(mi_sscm, mi_csr, rtol=2e-6, atol=2e-6, equal_nan=True)

    # No warning when all columns are non-constant
    with warnings.catch_warnings(record=True) as rec_w:
        warnings.simplefilter("always")
        mi_nonconst = sc.metrics.morans_i(W_base, adata_sscm[:, 1:].X.T)
    assert len(rec_w) == 0
    np.testing.assert_allclose(mi_nonconst, mi_csr[1:], rtol=2e-6, atol=2e-6)


# ---------------------------------------------------------------------------
# 5. [C4 & M5] Grouped Medians `NaN` Propagation & `+1e9` Shift-Invariant Variance
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("tile_height", [1, 16])
def test_c4_grouped_medians_sparse_nan_not_pruned_to_zero(tile_height: int) -> None:
    if sscm_scverse is not None:
        sscm_scverse.enable()
    rng = np.random.default_rng(505 + tile_height)
    N, G = 90, 12
    # Very sparse (`< 10%` density so `cnnz < (n_g + 1) // 2` everywhere!)
    raw = (rng.random((N, G)) < 0.08).astype(np.int32) * rng.integers(1, 10, size=(N, G), dtype=np.int32)
    raw[3, 2] = 5  # ensure col 2 has at least 1 nonzero in group 0 (`3 % 3 == 0`)
    st = sscm.Store.from_csr(sp.csr_matrix(raw), tile_height=tile_height)

    c_scale = np.ones(G, dtype=np.float64)
    c_scale[2] = -2.0  # `log1p(-10)` -> `NaN` on row 3, col 2 (while col 2 has `<50%` nonzeros!)
    X_nan = np.log1p(sscm.SSCMMatrix(st, dtype=np.float64) * c_scale[None, :])
    obs = pd.DataFrame({"grp": pd.Categorical([f"g{i % 3}" for i in range(N)])}, index=[f"c{i}" for i in range(N)])
    adata = ad.AnnData(X=X_nan, obs=obs)

    dense_ref = X_nan.toarray()
    exp_med = np.vstack([np.median(dense_ref[np.arange(N) % 3 == g], axis=0) for g in range(3)])
    assert np.isnan(exp_med[0, 2])
    if sscm_scverse is None or sc is None:
        pytest.skip("Scanpy aggregate dispatch requires scanpy and sscm_scverse")

    agg_default = sc.get.aggregate(adata, by="grp", func="median")
    np.testing.assert_allclose(agg_default.layers["median"], exp_med, rtol=1e-12, atol=1e-12, equal_nan=True)

    # Also force low-memory `csc_median_axis_0` path via tiny `decode_limit`
    with sscm.decode_limit(64):
        agg_lowmem = sc.get.aggregate(adata, by="grp", func="median")
        np.testing.assert_allclose(agg_lowmem.layers["median"], exp_med, rtol=1e-12, atol=1e-12, equal_nan=True)


@pytest.mark.parametrize("tile_height", [1, 16])
def test_m5_shift_invariant_variance_no_catastrophic_cancellation_at_1e9(tile_height: int) -> None:
    rng = np.random.default_rng(606 + tile_height)
    N, G, K = 72, 18, 4
    raw = rng.poisson(1.8, size=(N, G)).astype(np.int32)
    st = sscm.Store.from_csr(sp.csr_matrix(raw), tile_height=tile_height)
    X = sscm.SSCMMatrix(st, dtype=np.float64)
    gid = (np.arange(N) % K).astype(np.int32)

    # 5a. Row-constant `+1e9` `LowRankOffset` (`X - (-1e9 + c_noise)` where `c_noise` is dyadic so `big_c` is exact in IEEE-754)
    c_noise = np.round(rng.normal(0.0, 10.0, size=G) * 1024.0) / 1024.0
    big_c = -1e9 + c_noise
    X_shift = X - big_c  # adds ~ +1e9 to every entry!
    ref_shift = raw.astype(np.float64) - big_c[None, :]
    ref_unshifted_r = raw.astype(np.float64) - c_noise[None, :]
    ref_var0 = raw.astype(np.float64).var(axis=0, ddof=0)

    m0, v0 = X_shift.mean_var(axis=0)
    np.testing.assert_allclose(m0, ref_shift.mean(axis=0), rtol=1e-13, atol=1e-6)
    np.testing.assert_allclose(v0, ref_var0, rtol=1e-12, atol=1e-12)

    m1, v1 = X_shift.mean_var(axis=1)
    np.testing.assert_allclose(m1, ref_shift.mean(axis=1), rtol=1e-13, atol=1e-6)
    np.testing.assert_allclose(v1, ref_unshifted_r.var(axis=1, ddof=0), rtol=1e-12, atol=1e-12)

    v_all = float(X_shift.var())
    assert v_all == pytest.approx(float(ref_unshifted_r.var(ddof=0)), rel=1e-12, abs=1e-12)

    gm, gv, _ = X_shift.group_mean_var(gid, K)
    for g in range(K):
        np.testing.assert_allclose(gv[g], raw[gid == g].astype(np.float64).var(axis=0, ddof=0), rtol=1e-12, atol=1e-12)

    # 5b. Rank-2 `LowRankOffset` + `GroupOffset` (`CompositeOffset`) around `+1e9`
    u_lr = np.column_stack([np.ones(N, dtype=np.float64), rng.normal(0.0, 1.0, size=N)])
    v_lr = np.column_stack([np.full(G, 1e9, dtype=np.float64), rng.normal(0.0, 2.0, size=G)])
    grp_noise = np.round(rng.normal(0.0, 3.0, size=(K, G)) * 1024.0) / 1024.0
    grp_tbl = 5e8 + grp_noise
    comp_off = sscm.CompositeOffset((sscm.GroupOffset(gid, grp_tbl), sscm.LowRankOffset(u_lr, v_lr)))
    X_comp = sscm.SSCMMatrix._from_parts(st, TransformPipeline((), None, None, comp_off, np.dtype(np.float64)))

    # Exact cancellation-free reference by subtracting per-column means in double before squaring
    delta_ref = raw.astype(np.float64) + (grp_noise[gid] - grp_noise.mean(axis=0)) + u_lr[:, 1:2] @ v_lr[:, 1:2].T
    delta_ref -= delta_ref.mean(axis=0, keepdims=True)
    ref_comp_var0 = np.mean(delta_ref**2, axis=0)

    _, vc0 = X_comp.mean_var(axis=0)
    np.testing.assert_allclose(vc0, ref_comp_var0, rtol=1e-10, atol=1e-10)

    _, gvc, _ = X_comp.group_mean_var(gid, K)
    for g in range(K):
        sub_d = raw[gid == g].astype(np.float64) + u_lr[gid == g, 1:2] @ v_lr[:, 1:2].T
        sub_d -= sub_d.mean(axis=0, keepdims=True)
        np.testing.assert_allclose(gvc[g], np.mean(sub_d**2, axis=0), rtol=1e-10, atol=1e-10)


# ---------------------------------------------------------------------------
# 6. [M1, C7/M3] Exact `Store.col_nnz`, Public `pack_tokens`, Public `column_slabs`
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("tile_height", [1, 16])
def test_m1_c7_store_col_nnz_exact_pack_tokens_and_column_slabs(tmp_path: Path, tile_height: int) -> None:
    rng = np.random.default_rng(707 + tile_height)
    raw = rng.poisson(0.6, size=(64, 40)).astype(np.int32)
    # Put extra nonzeros only in rows 40..63 for columns 0..9 so parent `col_nnz` > subset `col_nnz`!
    raw[40:, :10] += 5
    csr = sp.csr_matrix(raw, dtype=np.int32)
    st = sscm.Store.from_csr(csr, tile_height=tile_height)

    keep_rows = np.arange(0, 25, dtype=np.int64)
    sub_st = st.slice_rows(keep_rows)
    exp_cnnz = np.asarray(csr[keep_rows].getnnz(axis=0), dtype=np.uint32)
    np.testing.assert_array_equal(sub_st.col_nnz, exp_cnnz)
    assert sub_st.col_nnz is sub_st.col_nnz  # cached on first access!

    h5_p = tmp_path / f"m1_th{tile_height}.h5ad"
    ad.AnnData(X=sscm.SSCMMatrix(st)).write_h5ad(h5_p)
    m_rr = sscm.read(h5_p, backed=True).X[keep_rows].to_memory()
    np.testing.assert_array_equal(m_rr.store.col_nnz, exp_cnnz)
    np.testing.assert_array_equal(m_rr.axis_nnz(axis=0), exp_cnnz)

    if sscm_torch is None:
        return
    # Public `sscm_torch.pack_tokens` (`top_values` & `first` & `None`)
    assert "pack_tokens" in sscm_torch.__all__
    X_f32 = np.log1p(sscm.SSCMMatrix(st, dtype=np.float32))
    ref_csr = X_f32.tocsr()
    ref_csr.sort_indices()

    tb_all = sscm_torch.pack_tokens(X_f32)
    assert isinstance(tb_all, sscm.TokenBatch) and not hasattr(tb_all, "gene_ids")
    ids_all, vals_all, lens_all = tb_all.col_ids, tb_all.values, tb_all.lengths
    for r in range(64):
        p0, p1 = int(ref_csr.indptr[r]), int(ref_csr.indptr[r + 1])
        L = p1 - p0
        assert int(lens_all[r]) == L
        np.testing.assert_array_equal(ids_all[r, :L], ref_csr.indices[p0:p1])
        np.testing.assert_allclose(vals_all[r, :L], ref_csr.data[p0:p1], rtol=1e-6, atol=1e-6)
        assert np.all(ids_all[r, L:] == -1) and np.all(vals_all[r, L:] == 0.0)

    tb_top = sscm_torch.pack_tokens(X_f32, max_tokens=4, truncate_policy="top_values")
    ids_top, vals_top, lens_top = tb_top.col_ids, tb_top.values, tb_top.lengths
    assert ids_top.shape == (64, 4)
    for r in range(64):
        p0, p1 = int(ref_csr.indptr[r]), int(ref_csr.indptr[r + 1])
        r_idx, r_dat = ref_csr.indices[p0:p1], ref_csr.data[p0:p1]
        L = min(len(r_idx), 4)
        assert int(lens_top[r]) == L
        if len(r_idx) > 4:
            top_ord = np.lexsort((r_idx, -r_dat))[:4]
            np.testing.assert_array_equal(ids_top[r], r_idx[top_ord])
            np.testing.assert_allclose(vals_top[r], r_dat[top_ord], rtol=1e-6, atol=1e-6)

    tb_first = sscm_torch.pack_tokens(X_f32, max_tokens=4, truncate_policy="first")
    ids_first = tb_first.col_ids
    for r in range(64):
        p0, p1 = int(ref_csr.indptr[r]), int(ref_csr.indptr[r + 1])
        if p1 - p0 > 4:
            np.testing.assert_array_equal(ids_first[r], ref_csr.indices[p0 : p0 + 4])

    # Public `SSCMMatrix.column_slabs` and `iter_column_slabs`
    slabs = X_f32.column_slabs(max_cols=11)
    assert sum(len(s) for s in slabs) == 40
    assert np.array_equal(np.sort(np.concatenate(slabs)), np.arange(40, dtype=np.int64))
    recon = np.zeros((64, 40), dtype=np.float32)
    for cols_s in X_f32.iter_column_slabs(max_cols=11):
        assert len(cols_s) <= 11
        recon[:, cols_s] = X_f32[:, cols_s].toarray()
    np.testing.assert_allclose(recon, X_f32.toarray(), rtol=1e-6, atol=1e-6)


# ---------------------------------------------------------------------------
# 7. Part 2 & Part 3: Benchmark Public-API Gate, `uint32` NB-IRLS, MAST & Adversarial Oracle
# ---------------------------------------------------------------------------


def test_benchmark_suite_uses_zero_private_sscm_apis() -> None:
    """AST gate: `sscm/benchmarks/` scripts must not import `sscm._*` or call forbidden private `sscm` methods."""
    forbidden_attrs = {
        "_core_view",
        "_cpu_pack_tokens",
        "_grid_grouped_col_slabs",
        "_H5_READ_CACHE",
        "_ZARR_READ_CACHE",
        "_tocsr_raw",
    }
    violations: list[str] = []
    if not _BENCH_DIR.is_dir():
        return
    for py_file in sorted(_BENCH_DIR.rglob("*.py")):
        tree = ast.parse(py_file.read_text(encoding="utf-8"), filename=str(py_file))
        rel = py_file.relative_to(_BENCH_DIR)
        for node in ast.walk(tree):
            if isinstance(node, ast.Import):
                for alias in node.names:
                    if alias.name.startswith("sscm._"):
                        violations.append(f"{rel}:{node.lineno} import {alias.name}")
            elif isinstance(node, ast.ImportFrom):
                if node.module and node.module.startswith("sscm._"):
                    violations.append(f"{rel}:{node.lineno} from {node.module} import ...")
            elif isinstance(node, ast.Attribute):
                if node.attr in forbidden_attrs:
                    violations.append(f"{rel}:{node.lineno} .{node.attr}")
    assert violations == [], f"Private sscm APIs found in sscm/benchmarks: {violations}"


# ==============================================================================
# Pass-2 Independent Adversarial Findings Regression Tests (`Core-1..7`, `Bench-1..3`, `Oracle-1..7`)
# ==============================================================================


def test_pass2_core1_to_core4_device_bool_maxops_expm1_and_narrow_unsigned_int(tmp_path: Path) -> None:
    from sscm.cuda import DeviceSSCMMatrix

    if sscm_scverse is not None:
        sscm_scverse.enable()

    # Core-1: `SSCMMatrix(st, dtype=bool)` on `DeviceSSCMMatrix` + zero-pruning in `DeviceSSCMMatrix.tocsr()` / `read_tokens()`
    csr = sp.csr_matrix(np.array([[0, 5, 0], [2, 0, 4], [0, 0, 6]], dtype=np.int32))
    st = sscm.SSCMMatrix(csr).store
    Xb = sscm.SSCMMatrix(st, dtype=bool)
    dev_b = DeviceSSCMMatrix(Xb, backend="emu")
    assert Xb.sum() == 4
    assert float(dev_b.sum()) == 4.0
    np.testing.assert_allclose(dev_b @ np.ones(3), [1.0, 2.0, 1.0])
    np.testing.assert_allclose(np.ones(3) @ dev_b, [1.0, 1.0, 2.0])

    X = sscm.SSCMMatrix(st)
    Xb_z = (X * np.array([1.0, 0.0, 1.0])[:, None]) != 0
    dev_csr_b = DeviceSSCMMatrix(Xb_z, backend="emu").tocsr()
    assert dev_csr_b.nnz == 2
    assert bool(np.all(dev_csr_b.data))

    Xf_z = (X * np.array([1.0, 0.0, 1.0], dtype=np.float32)[:, None]).astype(np.float32)
    dev_csr_f = DeviceSSCMMatrix(Xf_z, backend="emu").tocsr()
    assert dev_csr_f.nnz == Xf_z.tocsr().nnz == 2
    assert bool(np.all(dev_csr_f.data != 0))
    tb_dev_f = DeviceSSCMMatrix(Xf_z, backend="emu").read_tokens()
    assert isinstance(tb_dev_f, sscm.TokenBatch)
    t_ids, t_vals, t_lens = tb_dev_f.col_ids, tb_dev_f.values, tb_dev_f.lengths
    np.testing.assert_array_equal(t_lens, [1, 0, 1])
    assert bool(np.all(t_vals[t_ids >= 0] != 0.0))

    # Core-2: `MAX_OPS` (`32`) boundary raises `ValueError` instead of silently dropping `bool` / `float32` quantization
    X2 = sscm.SSCMMatrix(sp.csr_matrix([[0, 5], [2, 0]], dtype=np.int32))
    Y32 = np.log1p(X2.astype(np.float32))
    for _ in range(7):
        Y32 = np.sqrt(np.log1p(Y32))
    Y32 = np.sqrt(Y32).astype(np.float64)
    assert len(Y32._pipe.ops) == 32
    np.testing.assert_array_equal((Y32 != 0).toarray(), np.array([[False, True], [True, False]]))
    with pytest.raises(ValueError, match="maximum depth"):
        _ = Y32 > 0.5
    Y32_f = np.log1p(X2.astype(np.float64))
    for _ in range(15):
        Y32_f = np.sqrt(np.log1p(Y32_f))
    Y32_f = np.floor(Y32_f).astype(np.float32)
    assert len(Y32_f._pipe.ops) == 32
    with pytest.raises(ValueError, match="maximum depth"):
        _ = Y32_f.astype(np.float64)
    Y32_z = X2 * 0.5
    for _ in range(15):
        Y32_z = np.sqrt(np.log1p(Y32_z))
    Y32_z = np.floor(Y32_z)
    assert len(Y32_z._pipe.ops) == 32
    with pytest.raises(ValueError, match="maximum depth"):
        _ = Y32_z != 0

    # Core-3: `OP_EXPM1` & chained `OP_POW(>1)` overflow to `+inf` / `* 0.0 -> NaN` across `!= 0`, `median`, and `morans_i`
    X_hi = sscm.SSCMMatrix(sp.csr_matrix([[1000, 1], [0, 2], [0, 3]], dtype=np.int32))
    X_nan = np.expm1(X_hi) * 0.0
    np.testing.assert_array_equal((X_nan != 0).toarray(), X_nan.toarray() != 0)

    if sscm_scverse is not None and sc is not None:
        sscm_scverse.enable()
        adata_m = ad.AnnData(X=np.sqrt(X_nan), obs=pd.DataFrame({"g": pd.Categorical(["a", "a", "a"])}))
        med_res = sc.get.aggregate(adata_m, by="g", func="median").layers["median"]
        assert np.isnan(med_res[0, 0]) and med_res[0, 1] == 0.0

        X_inf = np.expm1(sscm.SSCMMatrix(sp.csr_matrix([[1000, 0, 1], [0, 0, 2], [0, 0, 3]], dtype=np.int32)))
        W_inf = sp.csr_matrix([[0.0, 1.0, 0.0], [1.0, 0.0, 1.0], [0.0, 1.0, 0.0]])
        with warnings.catch_warnings(record=True) as w_sscm:
            warnings.simplefilter("always")
            sc.metrics.morans_i(W_inf, X_inf.T)
        with warnings.catch_warnings(record=True) as w_csr:
            warnings.simplefilter("always")
            sc.metrics.morans_i(W_inf, X_inf.tocsr().T)
        assert [str(w.message) for w in w_sscm] == [str(w.message) for w in w_csr]

    # Core-4: View dtypes strictly enforce `{uint32, bool, float32, float64}`, while `.astype(np.float32)` obeys written order
    X_raw_v = sscm.SSCMMatrix(sp.csr_matrix([[70000, 200], [0, 3]], dtype=np.int32))
    for bad_dt in (np.int8, np.uint8, np.int16, np.uint16, np.int32, np.int64, np.uint64, np.float16):
        with pytest.raises(TypeError, match="Unsupported SSCMMatrix view dtype"):
            _ = X_raw_v.astype(bad_dt)
        with pytest.raises(TypeError, match="Unsupported SSCMMatrix view dtype"):
            _ = sscm.SSCMMatrix(X_raw_v.store, dtype=bad_dt)
    with pytest.raises(ValueError, match="uint32"):
        _ = (X_raw_v * -2.5).astype(np.uint32)

    X_f32_hi = sscm.SSCMMatrix(np.array([[2**24], [2**24 + 1]], dtype=np.uint32)).astype(np.float32)
    np.testing.assert_array_equal(X_f32_hi.toarray(), np.array([[2**24], [2**24]], dtype=np.float32))
    np.testing.assert_array_equal((X_f32_hi > 2**24).toarray(), np.array([[False], [False]]))
    assert X_f32_hi.var() == 0.0
    h5_p = tmp_path / "f32_hi_view.h5ad"
    ad.AnnData(X=X_f32_hi).write_h5ad(h5_p)
    X_rt = ad.read_h5ad(h5_p).X
    assert X_rt.dtype == np.dtype("float32")
    np.testing.assert_array_equal(X_rt.toarray(), X_f32_hi.toarray())
    assert X_rt.var() == 0.0


def test_pass2_core5_to_core7_wilcoxon_nonfinite_offset_subnormal_morans_and_shift_var() -> None:
    if wilcoxon is None or sscm_methods is None:
        pytest.skip("sscm_methods not installed")
    from sscm._transforms import GroupOffset, LowRankOffset

    # Core-5: `wilcoxon` with non-finite `LowRankOffset` (`NaN`, `±Inf`) and `n_tot == 1` `NaN` propagation
    X5 = sscm.SSCMMatrix(sp.csr_matrix([[0, 5], [3, 0], [1, 2], [4, 0]], dtype=np.int32))
    gid5 = np.array([0, 0, 1, 1], dtype=np.int32)
    zw5 = wilcoxon(X5 - np.array([np.nan, np.inf]), gid5, 2)
    assert np.all(np.isnan(zw5[:, 0]))
    np.testing.assert_array_equal(zw5[:, 1], [0.0, 0.0])

    M5_nan = np.log1p(X5 * -2.0)
    gid_single = np.array([0, -1, -1, -1], dtype=np.int32)
    zw_c = wilcoxon(M5_nan, gid_single, 2)
    M5_go = sscm.SSCMMatrix._from_parts(
        M5_nan._store, M5_nan._pipe.add_offset_term(GroupOffset(gid_single, np.zeros((1, 2))), np.dtype("float64"))
    )
    zw_py = wilcoxon(M5_go, gid_single, 2)
    np.testing.assert_array_equal(np.isnan(zw_c), np.isnan(zw_py))

    # Core-6: `morans_i` scale-invariance on subnormal graph weights (`1e-310`)
    X6 = sscm.SSCMMatrix(sp.csr_matrix([[1, 0], [0, 2], [3, 1], [0, 4]], dtype=np.int32))
    W6 = sp.csr_matrix([[0.0, 1.0, 0.0, 0.0], [1.0, 0.0, 1.0, 0.0], [0.0, 1.0, 0.0, 1.0], [0.0, 0.0, 1.0, 0.0]])
    np.testing.assert_allclose(sscm_methods.morans_i(X6, W6 * 1e-310), sscm_methods.morans_i(X6, W6), rtol=1e-13)

    # Core-7: `+1e9` shift-invariance across `.T.var()`, `vstack` (`_multi`), and `group_mean_var` with `gid == -1` / `row_scale` / group-varying `LowRankOffset`
    rng = np.random.default_rng(707)
    Z = (
        sscm.SSCMMatrix(
            sp.random(40, 12, density=0.3, format="csr", random_state=rng, data_rvs=lambda n: rng.integers(1, 6, n, dtype=np.int32))
        )
        * 1e-3
    )
    assert abs((Z + 1e9).T.var() - Z.var()) / Z.var() < 1e-13

    gid7 = np.array([-1] * 4 + [0] * 18 + [1] * 18, dtype=np.int32)
    tab7 = np.full((2, 12), 1e9, dtype=np.float64)
    Zg = sscm.SSCMMatrix._from_parts(Z._store, Z._pipe.add_offset_term(GroupOffset(gid7, tab7, None), np.dtype("float64")))
    _, v_shift, _ = Zg.group_mean_var(gid7, 2)
    _, v_ref, _ = Z.group_mean_var(gid7, 2)
    np.testing.assert_allclose(v_shift, v_ref, rtol=1e-13, atol=1e-18)

    # Group-varying `LowRankOffset` (`+1e9` on group 0, `-1e9` on group 1 -> global mean == 0, constant within each group!)
    u_gv = np.where((gid7 == 0)[:, None], 1e9, np.where((gid7 == 1)[:, None], -1e9, 0.0))
    lr_gv = LowRankOffset(u_gv, np.ones((12, 1), dtype=np.float64))
    Z_lr = sscm.SSCMMatrix._from_parts(Z._store, Z._pipe.add_offset_term(lr_gv, np.dtype("float64")))
    _, v_lr_g, _ = Z_lr.group_mean_var(gid7, 2)
    np.testing.assert_allclose(v_lr_g, v_ref, rtol=1e-13, atol=1e-18)

    # Multi-formula `vstack` (`_multi is not None`) with `+1e9` shift
    Zv_shift = sscm.vstack([np.log1p(X6) * 1e-3 + 1e9, np.sqrt(X6) * 1e-3 + 1e9])
    Zv_base = sscm.vstack([np.log1p(X6) * 1e-3, np.sqrt(X6) * 1e-3])
    assert Zv_shift._multi is not None
    np.testing.assert_allclose(Zv_shift.mean_var(axis=0)[1], Zv_base.mean_var(axis=0)[1], rtol=1e-13, atol=1e-18)
    assert abs(Zv_shift.var() - Zv_base.var()) == pytest.approx(0.0, abs=1e-17)
    codes_v = np.array([0, 1, 0, 1, 0, 1, 0, 1], dtype=np.int32)
    np.testing.assert_allclose(
        Zv_shift.group_mean_var(codes_v, 2)[1], Zv_base.group_mean_var(codes_v, 2)[1], rtol=1e-13, atol=1e-18
    )


def test_pass3_uint64_sum_wrap_io_underflow_composite_and_radix_spgemm(tmp_path: Path) -> None:
    from sscm._transforms import CompositeOffset, LowRankOffset
    from sscm.cuda import DeviceSSCMMatrix

    if sscm_scverse is not None:
        sscm_scverse.enable()

    # P3-Core-1 & P3-Core-2: Disallow integer view `.astype(uint64)` and enforce checked `OverflowError` on out-of-range integer `sum(dtype=...)`
    X_s = sscm.SSCMMatrix(sp.csr_matrix([[100, 50], [40, 30]], dtype=np.int32))
    with pytest.raises(TypeError, match="Unsupported SSCMMatrix view dtype"):
        _ = (X_s * -2.5).astype(np.uint64)
    assert int(X_s.sum(dtype=np.int16)) == 220
    assert int((X_s * 1.5).sum(dtype=np.int16)) == 330
    for dev_chk in (X_s, DeviceSSCMMatrix(X_s, backend="emu")):
        with pytest.raises(OverflowError):
            _ = dev_chk.sum(dtype=np.int8)
        with pytest.raises(OverflowError):
            _ = dev_chk.sum(axis=0, dtype=np.int8)
    with pytest.raises(OverflowError):
        _ = (X_s * 1.5).sum(dtype=np.int8)
    with pytest.raises(OverflowError):
        _ = (X_s * 1.5).sum(axis=0, dtype=np.int8)
    with pytest.raises(OverflowError):
        _ = (X_s * -1.5).sum(dtype=np.uint32)
    with pytest.raises(OverflowError):
        _ = (X_s * -1.5).sum(axis=1, dtype=np.uint32)

    # P3-Core-3: `read_elem` & `read_rows` preserve `dtype` across `{uint32, bool, float32, float64}` pipeline-less groups
    st_io = sscm.SSCMMatrix(sp.csr_matrix([[0, 200], [5, 0]], dtype=np.int32)).store
    for dt_io in (np.uint32, bool, np.float32, np.float64):
        m_io = sscm.SSCMMatrix(st_io, dtype=dt_io)
        ref_io = np.array([[0, 200], [5, 0]], dtype=np.uint32).astype(dt_io)
        h5_io = tmp_path / f"p3_io_{np.dtype(dt_io).name}.h5ad"
        ad.AnnData(X=m_io).write_h5ad(h5_io)
        np.testing.assert_array_equal(ad.read_h5ad(h5_io).X.toarray(), ref_io)
        from sscm.io import read_rows

        np.testing.assert_array_equal(read_rows(h5_io, [0, 1]).toarray(), ref_io)

    # P3-Core-4: Chained tiny scales (`1e-300 * 1e-30` in float64, `1e-30 * 1e-20` in float32) do NOT take fast `!= 0` shortcut
    X_tiny = sscm.SSCMMatrix(sp.csr_matrix([[1, 0], [0, 2]], dtype=np.int32))
    assert int((((X_tiny * 1e-300) * 1e-30) != 0).sum()) == 0
    assert int((((X_tiny.astype(np.float32) * np.float32(1e-30)) * np.float32(1e-20)) != 0).sum()) == 0

    # P3-Core-5: `CompositeOffset` with `+1e9` in `terms[1]` preserves shift-invariance in `mean_var(axis=0)` & `var(axis=None)`
    rng5 = np.random.default_rng(505)
    Z5 = (
        sscm.SSCMMatrix(
            sp.random(32, 8, density=0.35, format="csr", random_state=rng5, data_rvs=lambda n: rng5.integers(1, 5, n, dtype=np.int32))
        )
        * 1e-3
    )
    t_small = LowRankOffset(np.ones((32, 1)), np.full((8, 1), 1e-4))
    t_huge = LowRankOffset(np.ones((32, 1)), np.full((8, 1), 1e9))
    comp_off = CompositeOffset((t_small, t_huge))
    Z5_comp = sscm.SSCMMatrix._from_parts(Z5._store, Z5._pipe.add_offset_term(comp_off, np.dtype("float64")))
    np.testing.assert_allclose(Z5_comp.mean_var(axis=0)[1], Z5.mean_var(axis=0)[1], rtol=1e-13, atol=1e-18)
    assert abs(Z5_comp.var() - Z5.var()) / Z5.var() < 1e-13

    # P3-Core-6: `rmatmul_sparse_csr` & `matmul_sparse_csr` with `K > 65536` (`100_000` cols) use 3-byte radix sort (< 0.5s, exact sorted CSR)
    rng_sp = np.random.default_rng(777)
    X_100k = sscm.SSCMMatrix(
        sp.random(64, 100_000, density=0.015, format="csr", random_state=rng_sp, data_rvs=lambda n: rng_sp.integers(1, 5, n, dtype=np.int32))
    )
    W_left = sp.random(16, 64, density=0.5, format="csr", random_state=rng_sp, dtype=np.float64)
    got_l = X_100k.rmatmul_sparse_csr(W_left, dtype=np.float64)
    ref_l = (W_left @ X_100k.tocsr().astype(np.float64)).tocsr()
    ref_l.sort_indices()
    assert isinstance(got_l, sp.csr_matrix) and got_l.dtype == np.float64
    assert bool(np.all(got_l.data != 0.0)) and bool(got_l.has_sorted_indices)
    for r_i in range(got_l.shape[0]):
        p0, p1 = int(got_l.indptr[r_i]), int(got_l.indptr[r_i + 1])
        if p1 - p0 > 1:
            assert bool(np.all(np.diff(got_l.indices[p0:p1]) > 0))
    np.testing.assert_allclose(got_l.data, ref_l.data, rtol=1e-13, atol=1e-13)
    np.testing.assert_array_equal(got_l.indices, ref_l.indices)
    np.testing.assert_array_equal(got_l.indptr, ref_l.indptr)


def test_public_extension_hooks_lazy_imports_and_api_fixes_3_4_5(tmp_path: Path) -> None:
    """Verify lazy `import sscm`, public extension hooks, `UnsupportedVersionError`, `==`/`!=`, bool/empty indexing,
    and `obsp`/`varp`/`raw`/layers preservation in `sscm.write`.
    """
    import json
    import struct
    import subprocess
    import sys

    from sscm.cuda import EmuBackend, build_stream_decode_meta, decode_packed_batch

    # 1. Lazy submodule loading on `import sscm` + `Store.PAD_BYTES`, `_memory.chunk_bytes`, `UnsupportedVersionError`, `io`
    code = (
        "import sys, sscm; "
        "eager = [m for m in ('sscm.cuda', 'sscm.linalg', 'sscm.io') if m in sys.modules]; "
        "assert eager == [], f'Unexpected eager submodules: {eager}'; "
        "assert not hasattr(sscm, 'torch') and not hasattr(sscm, 'scverse'); "
        "assert not hasattr(sscm, 'morans_i') and not hasattr(sscm, 'spatial_lag'); "
        "assert not hasattr(sscm, 'PAD_BYTES') and not hasattr(sscm, 'chunk_bytes'); "
        "assert sscm.Store.PAD_BYTES == 64; "
        "import sscm._memory as _mem; assert callable(_mem.chunk_bytes); "
        "assert issubclass(sscm.UnsupportedVersionError, (sscm.SSCMError, ValueError)); "
        "assert 'io' in dir(sscm) and 'cuda' in dir(sscm); "
        "assert sscm.io.ENCODING_TYPE == 'sscm_matrix'"
    )
    proc = subprocess.run(
        [sys.executable, "-c", code],
        check=True,
        capture_output=True,
        text=True,
        env={**os.environ, "PYTHONPATH": str(Path(__file__).resolve().parents[1] / "src")},
    )
    assert proc.returncode == 0

    # 2. Scalar bool rejection & empty Python list/tuple indexing on `SSCMMatrix` and `BackedSSCMMatrix`
    arr = np.array([[1, 0, 3, 0], [0, 2, 0, 5], [4, 1, 0, 0]], dtype=np.uint32)
    X = sscm.SSCMMatrix(sp.csr_matrix(arr), dtype=np.float64)
    for bad_bool in (True, False, np.bool_(True), np.bool_(False)):
        with pytest.raises(IndexError):
            _ = X[bad_bool]
        with pytest.raises(IndexError):
            _ = X[0, bad_bool]
        with pytest.raises(IndexError):
            _ = X[bad_bool, 0]
    assert X[[]].shape == (0, 4)
    assert X[:, []].shape == (3, 0)
    assert X[()].shape == (3, 4)
    assert X[[], []].shape == (0,)

    sscm_dir = tmp_path / "bmat.sscm"
    sscm.write(sscm_dir, X)
    B_mat = sscm.read(sscm_dir, backed=True)
    assert B_mat.can_mmap is True
    assert B_mat.is_transposed is False
    assert B_mat.T.is_transposed is True
    assert B_mat.has_index_view is False
    assert B_mat[[0, 2], :].has_index_view is True
    with pytest.raises(IndexError):
        _ = B_mat[True]
    assert B_mat[[]].shape == (0, 4)
    assert B_mat[:, []].shape == (3, 0)

    # 3. Mathematical `==` / `!=` equality & `X == scalar/ndarray` ValueError guard
    X_fast = sscm.SSCMMatrix(sp.csr_matrix(arr), codec_preset="fast", tile_height=2, dtype=np.float32)
    assert (X == X_fast) is True
    assert (X != X_fast) is False
    assert (X.T == X_fast.T) is True
    assert (X[[2, 0], :][:, [3, 1]] == X_fast[[2, 0], :][:, [3, 1]]) is True
    assert (X == X[:2]) is False
    assert (X == (X * 2.0)) is False
    assert (X == None) is False  # noqa: E711
    assert (X != None) is True  # noqa: E711
    X_off1 = X - np.array([[1.0, 2.0, np.nan, 4.0]])
    X_off2 = X_fast.astype(np.float64) - np.array([[1.0, 2.0, np.nan, 4.0]])
    assert (X_off1 == X_off2) is True
    for rhs in (0, 1.0, True, np.zeros_like(arr), sp.csr_matrix(arr)):
        with pytest.raises(ValueError):
            _ = X == rhs
        with pytest.raises(ValueError):
            _ = np.equal(X, rhs) if not sp.issparse(rhs) else (X == rhs)
    nz_mask = X != 0
    assert isinstance(nz_mask, sscm.SSCMMatrix) and nz_mask.dtype == np.dtype("bool")
    np.testing.assert_array_equal(nz_mask.toarray(), arr != 0)

    # 4. `SSCMMatrix` public extension hooks (`is_transposed`, `is_multi_pipeline`, `has_index_view`,
    #    `shallow_copy`, `take_rows`, `slice_rect`, `tocsr_arrays`, `pack_tokens`, `guarantees_finite_values`,
    #    `column_slabs`, `to`)
    assert X.is_transposed is False and X.T.is_transposed is True
    assert X.is_multi_pipeline is False
    X_multi = sscm.vstack([np.log1p(X), np.sqrt(X)])
    assert X_multi.is_multi_pipeline is True
    assert X.has_index_view is False and X.take_rows([2, 0]).has_index_view is True
    X_clone = X.shallow_copy()
    assert X_clone is not X and X_clone.store is X.store
    np.testing.assert_array_equal(X.take_rows(np.array([2, 0], dtype=np.int64)).toarray(), arr[[2, 0]])
    np.testing.assert_array_equal(X.slice_rect([2, 0], [3, 0]).toarray(), arr[np.ix_([2, 0], [3, 0])])
    ip, ix, iv = X.tocsr_arrays(indptr_int64=True)
    assert ip.dtype == np.int64 and len(iv) == int(ip[-1])
    tb_top = X.pack_tokens([1, 0], max_tokens=1, truncate_policy="top_values")
    assert isinstance(tb_top, sscm.TokenBatch) and not hasattr(tb_top, "gene_ids")
    t_ids, t_vals, t_lens = tb_top.col_ids, tb_top.values, tb_top.lengths
    np.testing.assert_array_equal(t_lens, [1, 1])
    assert t_ids[0, 0] == 3 and t_vals[0, 0] == 5.0
    assert t_ids[1, 0] == 2 and t_vals[1, 0] == 3.0
    tb_f = X.pack_tokens([1, 0], max_tokens=1, truncate_policy="first")
    t_ids_f = tb_f.col_ids
    assert t_ids_f[0, 0] == 1 and t_ids_f[1, 0] == 0
    assert X.guarantees_finite_values is True
    assert (np.log1p(X) - 1.5).guarantees_finite_values is True
    assert np.expm1(X).guarantees_finite_values is False
    assert (X - np.nan).guarantees_finite_values is False
    slabs = X.column_slabs(max_cols=2, hard_slab_nnz=2)
    assert sorted(np.concatenate(slabs).tolist()) == [0, 1, 2, 3]
    assert X.to("cpu") is X
    np.testing.assert_allclose(X.to("emu").toarray(), arr.astype(np.float32))

    # 5. `Store.rebind_buffers`, `Store.pack_grid_rows` (`tile_height == 1` & `tile_height > 1`), & `build_stream_decode_meta`
    for th_val in (1, 2):
        st_b = sscm.SSCMMatrix(sp.csr_matrix(arr), tile_height=th_val).store
        d_new = np.zeros(st_b.data_bytes + sscm.Store.PAD_BYTES, dtype=np.uint8)
        a_new = np.zeros(st_b.aux_bytes + sscm.Store.PAD_BYTES, dtype=np.uint8)
        d_new[: st_b.data_bytes] = np.frombuffer(st_b.framed_data_view(), dtype=np.uint8)
        a_new[: st_b.aux_bytes] = np.frombuffer(st_b.framed_aux_view(), dtype=np.uint8)
        with pytest.raises(ValueError):
            st_b.rebind_buffers(d_new[: st_b.data_bytes], a_new)
        st_b.rebind_buffers(d_new, a_new)
        assert st_b.c_heap_bytes == 0

        rows_b = np.array([2, 0, 1], dtype=np.int64)
        rbo_b = np.zeros(4, dtype=np.uint64)
        rnnz_b = np.zeros(3, dtype=np.uint32)
        tiny_pay = np.zeros(8, dtype=np.uint8)
        need_neg = st_b.pack_grid_rows(rows_b, tiny_pay, rbo_b, rnnz_b)
        assert need_neg < 0
        pay_b = np.zeros(-need_neg, dtype=np.uint8)
        got_b = st_b.pack_grid_rows(rows_b, pay_b, rbo_b, rnnz_b)
        assert got_b == -need_neg
        be = EmuBackend()
        s_meta = build_stream_decode_meta(be, st_b)
        dec_b = decode_packed_batch(
            s_meta,
            W_batch=pay_b[:got_b].view(np.uint64),
            nwords=got_b // 8,
            rbo_batch=rbo_b,
            row_nnz_batch=rnnz_b,
            nslot=3,
            mode="dense",
            dtype=np.float32,
        )
        np.testing.assert_array_equal(dec_b, arr[rows_b].astype(np.float32))
        tok_b = decode_packed_batch(
            s_meta,
            W_batch=pay_b[:got_b].view(np.uint64),
            nwords=got_b // 8,
            rbo_batch=rbo_b,
            row_nnz_batch=rnnz_b,
            nslot=3,
            mode="tokens",
        )
        assert isinstance(tok_b, sscm.TokenBatch)
        np.testing.assert_array_equal(tok_b.lengths, (arr[rows_b] != 0).sum(axis=1))

    # 6. `UnsupportedVersionError` on `Store` AND `sscm.io.read_rows` + Zarr v3 explicit `BytesCodec`
    z_elem = tmp_path / "zv3_check.zarr"
    import zarr

    zg = zarr.open_group(str(z_elem), mode="w")
    sscm.io.write_elem(zg, "X", X)
    zmeta_path = z_elem / "X" / "data" / "zarr.json"
    if zmeta_path.is_file():
        zmeta = json.loads(zmeta_path.read_text(encoding="utf-8"))
        assert zmeta["codecs"] == [{"name": "bytes"}]

    # Mutate `aux` on disk to `version_minor = 1` with valid `xxHash64` -> `read_rows` & `read_elem` raise `UnsupportedVersionError`
    from .conformance.ref_decoder import xxh64_ref

    raw_aux = bytearray(X.store.framed_aux_view())
    raw_dat = bytearray(X.store.framed_data_view())
    struct.pack_into("<HH", raw_aux, 8, 1, 1)
    struct.pack_into("<HH", raw_dat, 8, 1, 1)
    struct.pack_into("<Q", raw_aux, 56, xxh64_ref(memoryview(raw_aux)[:56]))
    struct.pack_into("<Q", raw_dat, 56, xxh64_ref(memoryview(raw_dat)[:56]))
    with pytest.raises(sscm.UnsupportedVersionError):
        sscm.Store(bytes(raw_dat), bytes(raw_aux))
    h5_v11 = tmp_path / "future_v11.h5ad"
    import h5py

    with h5py.File(h5_v11, "w") as f:
        gx = f.create_group("X")
        gx.attrs["encoding-type"] = "sscm_matrix"
        gx.attrs["encoding-version"] = "1.0.0"
        gx.create_dataset("data", data=np.frombuffer(raw_dat, dtype=np.uint8))
        gx.create_dataset("aux", data=np.frombuffer(raw_aux, dtype=np.uint8))
    with pytest.raises(sscm.UnsupportedVersionError):
        sscm.io.read_rows(h5_v11, [0, 1])

    # 7. `sscm.write` preserves `obsp`, `varp`, `raw` (including `shuffle=True` permutation) AND Fast Path 2 `layers`
    csr_x = sp.csr_matrix(arr)
    obsp_g = sp.csr_matrix(np.array([[0.0, 1.0, 2.0], [1.0, 0.0, 3.0], [2.0, 3.0, 0.0]]))
    varp_g = sp.csr_matrix(np.eye(4, dtype=np.float64) * 2.5)
    adata_in = ad.AnnData(
        X=csr_x.copy(),
        obs=pd.DataFrame({"cell": ["c0", "c1", "c2"]}, index=["c0", "c1", "c2"]),
        var=pd.DataFrame({"gene": ["g0", "g1", "g2", "g3"]}, index=["g0", "g1", "g2", "g3"]),
        obsp={"connectivities": obsp_g},
        varp={"gene_graph": varp_g},
    )
    adata_in.raw = ad.AnnData(
        X=sp.csr_matrix(arr * 10),
        obs=adata_in.obs.copy(),
        var=pd.DataFrame(index=["rg0", "rg1", "rg2", "rg3"]),
    )
    out_shuf = tmp_path / "preserved_shuf.h5ad"
    sscm.write(out_shuf, adata_in, shuffle=True, seed=17)
    ad_shuf = sscm.read(out_shuf)
    perm = [int(s[1:]) for s in ad_shuf.obs_names]
    np.testing.assert_array_equal(ad_shuf.X.toarray(), arr[perm])
    np.testing.assert_array_equal(ad_shuf.obsp["connectivities"].toarray(), obsp_g.toarray()[np.ix_(perm, perm)])
    np.testing.assert_array_equal(ad_shuf.varp["gene_graph"].toarray(), varp_g.toarray())
    assert ad_shuf.raw is not None
    np.testing.assert_array_equal(sp.csr_matrix(ad_shuf.raw.X).toarray(), (arr * 10)[perm])

    # Fast Path 2: `AnnData` with raw CSR `X`, identical CSR `layers["counts"]` (shared Store!), distinct count `layers["spliced"]`, and float `layers["resid"]`
    adata_fp2 = ad.AnnData(
        X=csr_x.copy(),
        layers={
            "counts": csr_x.copy(),
            "spliced": sp.csr_matrix(arr + 1),
            "resid": np.full(arr.shape, -0.25, dtype=np.float32),
        },
    )
    out_fp2 = tmp_path / "fp2_layers.h5ad"
    sscm.write(out_fp2, adata_fp2)
    sscm.io.clear_read_cache()
    ad_fp2 = sscm.read(out_fp2)
    assert isinstance(ad_fp2.X, sscm.SSCMMatrix)
    assert isinstance(ad_fp2.layers["counts"], sscm.SSCMMatrix)
    assert isinstance(ad_fp2.layers["spliced"], sscm.SSCMMatrix)
    assert ad_fp2.X.store is ad_fp2.layers["counts"].store
    np.testing.assert_array_equal(ad_fp2.layers["counts"].toarray(), arr)
    np.testing.assert_array_equal(ad_fp2.layers["spliced"].toarray(), arr + 1)
    np.testing.assert_allclose(ad_fp2.layers["resid"], -0.25)


def test_exception_hierarchy_module_names_and_device_to_semantics() -> None:
    """Verify public exception hierarchy (`SSCMError` + standard built-in bases), `__module__ == 'sscm'`,
    and `X.device` / `X.to(...)` / `dev_X.to('cpu')` error & roundtrip semantics.
    """
    assert sscm.SSCMError.__module__ == "sscm"
    assert issubclass(sscm.SSCMError, Exception)

    for exc_cls in (
        sscm.CorruptFormatError,
        sscm.UnsupportedVersionError,
        sscm.NonCountInputError,
        sscm.SSCMMemoryError,
    ):
        assert exc_cls.__module__ == "sscm"
        assert issubclass(exc_cls, sscm.SSCMError)

    assert issubclass(sscm.CorruptFormatError, (sscm.SSCMError, ValueError))
    assert issubclass(sscm.CorruptFormatError, sscm.SSCMError)
    assert issubclass(sscm.CorruptFormatError, ValueError)

    assert issubclass(sscm.UnsupportedVersionError, (sscm.SSCMError, ValueError))
    assert issubclass(sscm.UnsupportedVersionError, sscm.SSCMError)
    assert issubclass(sscm.UnsupportedVersionError, ValueError)

    assert issubclass(sscm.NonCountInputError, (sscm.SSCMError, ValueError, TypeError))
    assert issubclass(sscm.NonCountInputError, sscm.SSCMError)

    assert issubclass(sscm.SSCMMemoryError, (sscm.SSCMError, MemoryError))
    assert issubclass(sscm.SSCMMemoryError, sscm.SSCMError)
    assert issubclass(sscm.SSCMMemoryError, MemoryError)

    # Device placement & strict error handling on `X.to(...)`
    arr = np.array([[0, 3, 1], [2, 0, 4]], dtype=np.int32)
    X = np.log1p(sscm.SSCMMatrix(sp.csr_matrix(arr), dtype=np.float32) * 1.5)
    assert X.device == "cpu"

    with pytest.raises(TypeError):
        X.to("float32")
    with pytest.raises(TypeError):
        X.to(np.float32)  # type: ignore[arg-type]
    with pytest.raises(ValueError):
        X.to("mps")

    dev_X = X.to("emu")
    assert dev_X.device == "emu"
    np.testing.assert_allclose(dev_X.toarray(), X.toarray(), rtol=1e-6, atol=1e-6)

    cpu_back = dev_X.to("cpu")
    assert isinstance(cpu_back, sscm.SSCMMatrix)
    assert cpu_back.device == "cpu"
    np.testing.assert_allclose(cpu_back.toarray(), X.toarray(), rtol=1e-6, atol=1e-6)


def test_core_c_api_boundary_gpu_large_offset_variance_and_f32_matmul() -> None:
    """Verify:
    1. Core C boundary purity (`wilcoxon`, `morans_i_sparse`, `csr_morans_slab`, `dense_f32_shifted` removed from `M`;
       `M._C_API` / `sscm._lib.C_API` capsule exported).
    2. GPU (`emu`) large-offset (`+1e8`) variance precision on `axis=0` and `axis=1` (`correction=1`, `rtol=1e-10`)
       with zero catastrophic FP64 cancellation.
    3. GPU (`emu`) `float32 @ float32` matmul returning `float32` and `dev_X_f32.to("f4")` raising `TypeError`.
    """
    from sscm._lib import M

    # 1. Core C boundary purity
    assert not hasattr(M, "wilcoxon")
    assert not hasattr(M, "morans_i_sparse")
    assert not hasattr(M, "csr_morans_slab")
    assert not hasattr(M, "dense_f32_shifted")
    assert hasattr(M, "_C_API")
    assert hasattr(sscm._lib, "C_API")
    assert sscm._lib.C_API is M._C_API

    # 2. GPU large-offset (`+1e8`) variance precision (`axis=0` & `axis=1`, `correction=1`)
    rng = np.random.default_rng(20261221)
    N, G = 64, 32
    raw = rng.poisson(1.6, size=(N, G)).astype(np.int32)
    st = sscm.Store.from_csr(sp.csr_matrix(raw), validate=True)
    X = sscm.SSCMMatrix(st, dtype=np.float64)
    raw_f64 = raw.astype(np.float64)

    dev_shifted = X.add_offset(sscm.LowRankOffset.from_scalar(N, G, 1e8)).to("emu")
    m0, v0 = dev_shifted.mean_var(axis=0, correction=1)
    m1, v1 = dev_shifted.mean_var(axis=1, correction=1)

    exp_m0 = raw_f64.mean(axis=0) + 1e8
    exp_v0 = raw_f64.var(axis=0, ddof=1)
    exp_m1 = raw_f64.mean(axis=1) + 1e8
    exp_v1 = raw_f64.var(axis=1, ddof=1)

    np.testing.assert_allclose(m0, exp_m0, rtol=1e-10, atol=1e-6)
    np.testing.assert_allclose(v0, exp_v0, rtol=1e-10, atol=1e-12)
    np.testing.assert_allclose(m1, exp_m1, rtol=1e-10, atol=1e-6)
    np.testing.assert_allclose(v1, exp_v1, rtol=1e-10, atol=1e-12)

    # 3. GPU `float32 @ float32` matmul returning `float32` & `dev_X_f32.to("f4")` raising `TypeError`
    X_f32 = np.log1p(sscm.SSCMMatrix(st, dtype=np.float32))
    dev_X_f32 = X_f32.to("emu")
    W_f32 = rng.standard_normal((G, 6)).astype(np.float32)
    U_f32 = rng.standard_normal((5, N)).astype(np.float32)

    y_rhs = dev_X_f32 @ W_f32
    assert y_rhs.dtype == np.dtype("float32")
    np.testing.assert_allclose(y_rhs, X_f32.toarray() @ W_f32, rtol=1e-5, atol=1e-5)

    y_vec = dev_X_f32 @ W_f32[:, 0]
    assert y_vec.dtype == np.dtype("float32")
    np.testing.assert_allclose(y_vec, X_f32.toarray() @ W_f32[:, 0], rtol=1e-5, atol=1e-5)

    y_lhs = U_f32 @ dev_X_f32
    assert y_lhs.dtype == np.dtype("float32")
    np.testing.assert_allclose(y_lhs, U_f32 @ X_f32.toarray(), rtol=1e-5, atol=1e-5)

    with pytest.raises(TypeError):
        dev_X_f32.to("f4")
    with pytest.raises(TypeError):
        dev_X_f32.to("float32")
    with pytest.raises(TypeError):
        dev_X_f32.to(np.float32)  # type: ignore[arg-type]


def test_high_count_mean_var_cancellation_cpu_and_gpu_warp32_wave64() -> None:
    """Verify near-constant high-count matrices (`~1e9` and near `UINT32_MAX`, with and without offsets,
    single and multi-partition, both axes, `correction` 0 & 1) preserve full centered variance precision across
    CPU, `Warp32` (`emu`), and `Wave64` (`emu64`).
    """

    def _ref_mean_var(arr64: np.ndarray, axis: int | None, correction: int) -> tuple[object, object]:
        if axis is None:
            m = float(arr64.mean())
            d = arr64 - m
            m2 = m + float(d.mean())
            d2 = arr64 - m2
            ss = float((d2 * d2).sum()) - float(d2.sum()) ** 2 / float(arr64.size)
            return m2, ss / float(arr64.size - correction)
        m = arr64.mean(axis=axis, keepdims=True)
        d = arr64 - m
        m2 = m + d.mean(axis=axis, keepdims=True)
        d2 = arr64 - m2
        n_ax = float(arr64.shape[axis])
        ss = (d2 * d2).sum(axis=axis) - (d2.sum(axis=axis) ** 2) / n_ax
        return np.squeeze(m2, axis=axis), ss / float(n_ax - correction)

    # 1. Collaborator's exact 2x2 high-count counterexample (`var == [1.0, 1.0]`) across tile heights 1 & 2
    a_exact = np.array(
        [
            [999_999_999, 1_000_000_001],
            [1_000_000_001, 999_999_999],
        ],
        dtype=np.uint32,
    )
    for th in (1, 2):
        x_ex = sscm.SSCMMatrix(sscm.Store.from_dense(a_exact, tile_height=th, validate=True), dtype=np.float64)
        for dev in ("cpu", "emu", "emu64"):
            m_obj = x_ex if dev == "cpu" else x_ex.to(dev)
            for ax in (0, 1):
                for corr, exp_v in ((0, [1.0, 1.0]), (1, [2.0, 2.0])):
                    got_m, got_v = m_obj.mean_var(axis=ax, correction=corr)
                    if dev != "cpu":
                        got_m = m_obj.backend.to_numpy(got_m)
                        got_v = m_obj.backend.to_numpy(got_v)
                    np.testing.assert_allclose(got_m, [1_000_000_000.0, 1_000_000_000.0], rtol=0.0, atol=1e-12)
                    np.testing.assert_allclose(got_v, exp_v, rtol=1e-12, atol=1e-14)
            v_all = float(m_obj.var(ddof=0) if dev == "cpu" else m_obj.backend.to_numpy(m_obj.var(ddof=0)))
            assert abs(v_all - 1.0) < 1e-12

    # 2. Near-UINT32_MAX + sparse mixed columns, with & without cancelling offsets and multi-partition `vstack`
    a_hi = np.array(
        [
            [4_294_967_291, 999_999_998, 0, 12],
            [4_294_967_295, 1_000_000_002, 5, 12],
            [4_294_967_293, 1_000_000_000, 0, 12],
            [4_294_967_293, 1_000_000_000, 0, 12],
        ],
        dtype=np.uint32,
    )
    ref_base = a_hi.astype(np.float64)
    x_p1 = sscm.SSCMMatrix(sscm.Store.from_dense(a_hi[:2], tile_height=2, validate=True), dtype=np.float64)
    x_p2 = sscm.SSCMMatrix(sscm.Store.from_dense(a_hi[2:], tile_height=2, validate=True), dtype=np.float64)
    off_u = np.array([[1.0], [1.0], [1.0], [1.0]], dtype=np.float64)
    off_v = np.array([[-4_294_967_293.0], [-1_000_000_000.0], [5e8], [-12.0]], dtype=np.float64)
    off_cancel = sscm.LowRankOffset(off_u, off_v)
    grp_tab = np.array(
        [
            [-4_294_967_290.0, -999_999_999.0, 2.5e8, -11.0],
            [-4_294_967_294.0, -1_000_000_001.0, 2.5e8, -13.0],
        ],
        dtype=np.float64,
    )
    grp_id = np.array([0, 1, 0, 1], dtype=np.int32)
    x_single = sscm.SSCMMatrix(sscm.Store.from_dense(a_hi, tile_height=4, validate=True), dtype=np.float64)
    x_with_off = x_single.add_offset(off_cancel)
    x_with_grp = x_single.add_group_offset(grp_id, grp_tab)
    x_multi = sscm.vstack([x_p1 * 1.0, (x_p2 * 2.0) * 0.5])  # forces multi-pipeline partitions!

    cases = [
        (x_single, ref_base),
        (x_single.T, ref_base.T),
        (x_with_off, ref_base + (off_u @ off_v.T)),
        (x_with_grp, ref_base + grp_tab[grp_id]),
        (x_multi, ref_base),
    ]
    for mat_c, ref_c in cases:
        for dev in ("cpu", "emu", "emu64"):
            obj = mat_c if dev == "cpu" else mat_c.to(dev)
            for ax in (0, 1):
                for corr in (0, 1):
                    gm, gv = obj.mean_var(axis=ax, correction=corr)
                    if dev != "cpu":
                        gm = obj.backend.to_numpy(gm)
                        gv = obj.backend.to_numpy(gv)
                    rm, rv = _ref_mean_var(ref_c, ax, corr)
                    np.testing.assert_allclose(gm, rm, rtol=1e-12, atol=1e-11)
                    np.testing.assert_allclose(gv, rv, rtol=1e-11, atol=1e-13)
            gv_all = float(obj.var(ddof=1) if dev == "cpu" else obj.backend.to_numpy(obj.var(ddof=1)))
            _, rv_all = _ref_mean_var(ref_c, None, 1)
            np.testing.assert_allclose(gv_all, rv_all, rtol=1e-11, atol=1e-13)

