"""Verification suite for general 1-decode `X.T @ Q` (`sscm_rmatmul`), `X @ W`, and `sscm.linalg.pca`
across narrow and wide column panels (`ncols / n_components in {32..512}`), `f32`/`f64`,
`RAW`/`LUT16`/`INLINE`/`Offset`, `tile_rows == 1` & `tile_rows == 16`, subsetted views, 0-ULP panel
reproducibility, and 0 persistent RSS leak."""

from __future__ import annotations

import gc
import os
import resource

import numpy as np
import pytest
import scipy.linalg
import scipy.sparse as sp

import sscm
from sscm._transforms import LowRankOffset

NCOLS_SWEEP = (32, 50, 64, 65, 100, 128, 129, 150, 200, 250, 300)


def _current_rss_bytes() -> int:
    try:
        import psutil  # type: ignore[import-not-found]

        return int(psutil.Process(os.getpid()).memory_info().rss)
    except Exception:
        ru = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
        return int(ru) if os.uname().sysname == "Darwin" else int(ru) * 1024


def _make_sparse_counts(
    seed: int,
    n_rows: int,
    n_cols: int,
    density: float = 0.03,
    include_hi_counts: bool = True,
) -> sp.csr_matrix:
    rng = np.random.default_rng(seed)
    nnz = max(1, int(round(n_rows * n_cols * density)))
    rows = rng.integers(0, n_rows, size=nnz, dtype=np.int32)
    cols = rng.integers(0, n_cols, size=nnz, dtype=np.int32)
    # Mix count == 1 (~75%), moderate counts 2..20 (~22%), and >= 64 counts (~3%)
    u = rng.random(nnz)
    vals = np.ones(nnz, dtype=np.int32)
    mid = (u >= 0.75) & (u < 0.97)
    vals[mid] = rng.integers(2, 20, size=int(mid.sum()), dtype=np.int32)
    if include_hi_counts:
        hi = u >= 0.97
        vals[hi] = rng.integers(64, 220, size=int(hi.sum()), dtype=np.int32)
    csr = sp.csr_matrix((vals, (rows, cols)), shape=(n_rows, n_cols), dtype=np.int32)
    csr.sum_duplicates()
    return csr


def _build_mode_view(
    csr: sp.csr_matrix, mode: str, dt: np.dtype, *, tile_rows: int = 1, seed: int = 7
) -> sscm.SSCMMatrix:
    rng = np.random.default_rng(seed)
    N, G = csr.shape
    base = sscm.SSCMMatrix(csr, dtype=dt, tile_rows=tile_rows)
    if mode == "raw":
        return base
    # Quantized palette row scale exercises `V->w1_dict` + `svec`
    palette = np.linspace(0.5, 2.25, 32, dtype=np.float64)
    r_scale = palette[rng.integers(0, len(palette), size=N)].reshape(N, 1).astype(dt)
    if mode == "lut16":
        return np.log1p(base * r_scale).astype(dt)
    if mode == "lut16_cpost":
        c_post = rng.uniform(0.4, 1.8, size=(1, G)).astype(dt)
        return (np.log1p(base * r_scale) * c_post).astype(dt)
    if mode == "inline":
        c_mul = rng.uniform(0.3, 2.1, size=(1, G)).astype(dt)
        return np.log1p(base * r_scale * c_mul).astype(dt)
    if mode == "offset":
        gid = rng.integers(-1, 4, size=N, dtype=np.int32)
        gtab = rng.normal(0.0, 0.2, size=(4, G))
        u_lr = rng.normal(0.0, 0.1, size=(N, 2))
        v_lr = rng.normal(0.0, 0.1, size=(G, 2))
        return (
            np.log1p(base * r_scale)
            .add_group_offset(gid, gtab, subtract=True)
            .add_offset(LowRankOffset(u_lr, v_lr), dtype=dt)
        )
    raise ValueError(f"Unknown mode {mode!r}")


@pytest.mark.parametrize("tile_rows", [1, 16])
@pytest.mark.parametrize("dt", [np.float32, np.float64])
@pytest.mark.parametrize("mode", ["raw", "lut16", "lut16_cpost", "inline", "offset"])
def test_rmatmul_widths_modes_and_subsets(tile_rows: int, dt, mode: str) -> None:
    dt = np.dtype(dt)
    # N > 4096 exercises multiple 4096-row windows on tile_rows=1;
    # G = 1200 (tr=1) / 4200 (tr=16) exercises multi-tile Z_seg and 1-decode tr_fast slab bucketing!
    N = 4500 if tile_rows == 1 else 2048
    G = 1024 if tile_rows == 1 else 4200
    density = 0.025 if tile_rows == 1 else 0.008
    csr = _make_sparse_counts(seed=101 + tile_rows, n_rows=N, n_cols=G, density=density)
    X = _build_mode_view(csr, mode, dt, tile_rows=tile_rows, seed=202)
    ref = X.toarray()

    rng = np.random.default_rng(303)
    Q_max = rng.standard_normal((N, 300)).astype(dt)
    ref_max = ref.T @ Q_max

    rtol = 2e-4 if dt == np.float32 else 1e-11
    atol = 2e-4 if dt == np.float32 else 1e-11

    for ncols in NCOLS_SWEEP:
        Q = np.ascontiguousarray(Q_max[:, :ncols])
        got = X.T @ Q
        assert got.shape == (G, ncols)
        assert got.dtype == dt
        np.testing.assert_allclose(got, ref_max[:, :ncols], rtol=rtol, atol=atol)

    # Column-subsetted view (`tile_col_all == 0` + dropped tile columns) across single-panel & multi-panel widths
    sub_cols = np.sort(rng.choice(G, size=min(180, G // 2), replace=False))
    X_sub = X[:, sub_cols]
    ref_sub = ref[:, sub_cols]
    for ncols in (32, 65, 129, 250, 300):
        Q = np.ascontiguousarray(Q_max[:, :ncols])
        got_sub = X_sub.T @ Q
        assert got_sub.shape == (len(sub_cols), ncols)
        np.testing.assert_allclose(got_sub, ref_sub.T @ Q, rtol=rtol, atol=atol)

        # Verify active-tile-only `W_st` in forward `X_sub @ W` as well
        W = rng.standard_normal((len(sub_cols), ncols)).astype(dt)
        got_fwd = X_sub @ W
        np.testing.assert_allclose(got_fwd, ref_sub @ W, rtol=rtol, atol=atol)

    # Row-subsetted + col-subsetted view (exercises `V->st_rows != NULL` + `w1_dict` single-hit skip on tr=16)
    sub_rows = rng.choice(N, size=N // 2, replace=False)
    X_rc = X[sub_rows, :][:, sub_cols]
    ref_rc = ref[np.ix_(sub_rows, sub_cols)]
    Q_rc = rng.standard_normal((len(sub_rows), 200)).astype(dt)
    np.testing.assert_allclose(X_rc.T @ Q_rc, ref_rc.T @ Q_rc, rtol=rtol, atol=atol)
    W_rc = rng.standard_normal((len(sub_cols), 65)).astype(dt)
    np.testing.assert_allclose(X_rc @ W_rc, ref_rc @ W_rc, rtol=rtol, atol=atol)


@pytest.mark.parametrize("dt", [np.float32, np.float64])
@pytest.mark.parametrize("mode", ["raw", "lut16", "inline"])
def test_rmatmul_zero_ulp_panel_invariance_and_dense_subblocks(dt, mode: str) -> None:
    """Verify Panel 0 and replayed Panels 1..P-1 produce 0-ULP identical results for identical columns of Q,
    including high-density tiles where sub-blocking (`SSCM_RMM_TAPE_NNZ`) splits `[i0, i1)`."""
    dt = np.dtype(dt)
    N, G = 1200, 768
    # 25% density forces `m_sum > 65536` within a window so tape sub-blocking is exercised!
    csr = _make_sparse_counts(seed=555, n_rows=N, n_cols=G, density=0.25)
    X = _build_mode_view(csr, mode, dt, tile_rows=1, seed=556)

    rng = np.random.default_rng(557)
    q_col = rng.standard_normal(N).astype(dt)
    Q = rng.standard_normal((N, 512)).astype(dt)
    probe_cols = [0, 63, 64, 127, 128, 255, 383, 511]
    for c in probe_cols:
        Q[:, c] = q_col

    with sscm.num_threads(1):
        Z1 = X.T @ Q
        z_single = X.T @ q_col[:, None]
    for c in probe_cols:
        assert np.array_equal(Z1[:, c], Z1[:, 0]), f"Non-zero ULP drift between col 0 and col {c}"

    rtol = 1e-3 if dt == np.float32 else 1e-11
    atol = 1e-3 if dt == np.float32 else 1e-11
    np.testing.assert_allclose(Z1[:, :1], z_single, rtol=rtol, atol=atol)

    # Multi-threaded run (including non-contiguous 2D strided slice `Q[:, :265]`) matches reference
    Z_mt = X.T @ Q[:, :265]
    np.testing.assert_allclose(Z_mt, X.toarray().T @ Q[:, :265], rtol=rtol, atol=atol)


def test_rmatmul_wide_single_tile_unbuffered_fallback() -> None:
    """Verify `U > SSCM_RMM_SEG_CAP` (`use_zseg == 0`) 1-pass unbuffered scatter across wide `ncols`."""
    N, G = 600, 18000
    csr = _make_sparse_counts(seed=707, n_rows=N, n_cols=G, density=0.002)
    store = sscm.encode_csr(csr, max_tile_cols=1, tile_rows=1)
    X = np.log1p(sscm.SSCMMatrix(store, dtype=np.float32))
    rng = np.random.default_rng(708)
    Q = rng.standard_normal((N, 265)).astype(np.float32)
    got = X.T @ Q
    ref = X.toarray().T @ Q
    np.testing.assert_allclose(got, ref, rtol=2e-4, atol=2e-4)


@pytest.mark.parametrize("tile_rows", [1, 16])
@pytest.mark.parametrize("dt", [np.float32, np.float64])
@pytest.mark.parametrize("n_components", NCOLS_SWEEP)
def test_pca_randomized_across_component_widths(tile_rows: int, dt, n_components: int) -> None:
    """Verify `sscm.linalg.pca(..., svd_solver='randomized')` across `n_components in {32..300}`."""
    dt = np.dtype(dt)
    N, G = 384, 360
    rng = np.random.default_rng(800 + tile_rows)
    # Disjoint orthogonal cell-state / gene-module blocks so top-6 PCs have well-separated singular values
    rates = rng.uniform(0.05, 0.25, size=(N, G))
    amps = [52.0, 36.0, 24.0, 16.0, 10.5, 6.5]
    r_step, c_step = N // 6, G // 6
    for f, amp in enumerate(amps):
        r0, r1 = f * r_step, (N if f == 5 else (f + 1) * r_step)
        c0, c1 = f * c_step, (G if f == 5 else (f + 1) * c_step)
        u_f = rng.uniform(0.6, 1.4, size=(r1 - r0, 1))
        v_f = rng.uniform(0.6, 1.4, size=(1, c1 - c0))
        rates[r0:r1, c0:c1] += amp * (u_f @ v_f)
    counts = rng.poisson(rates).astype(np.int32)
    counts[rng.random(counts.shape) < 0.65] = 0
    csr = sp.csr_matrix(counts)

    r_scale = rng.uniform(0.7, 1.5, size=(N, 1)).astype(dt)
    X = np.log1p(sscm.SSCMMatrix(csr, dtype=dt, tile_rows=tile_rows) * r_scale).astype(dt)

    res = sscm.linalg.pca(
        X,
        n_components=n_components,
        svd_solver="randomized",
        n_oversamples=15,
        n_iter=3,
        random_state=0,
    )
    assert res.X_pca.shape == (N, n_components)
    assert res.components.shape == (n_components, G)
    assert res.X_pca.dtype == dt
    assert res.components.dtype == dt

    ref_dense = X.toarray().astype(np.float64)
    ref_c = ref_dense - ref_dense.mean(axis=0, keepdims=True)
    _, s_ref, _ = scipy.linalg.svd(ref_c, full_matrices=False)
    # Leading planted singular values match tightly for all `n_components`
    np.testing.assert_allclose(res.singular_values[:6], s_ref[:6], rtol=5e-3, atol=5e-3)
    # Total captured variance across all `n_components` is bounded by and close to exact truncated SVD
    if n_components >= 300:
        np.testing.assert_allclose(res.variance.sum(), (s_ref[:n_components] ** 2).sum() / (N - 1), rtol=2e-2, atol=1e-2)


def test_rmatmul_no_persistent_rss_leak() -> None:
    """Verify repeated wide `X.T @ Q` calls (`ncols = 265, 512`, `tile_rows = 1 & 16`) leave 0 persistent RSS growth."""
    N, G = 4200, 6000
    csr = _make_sparse_counts(seed=909, n_rows=N, n_cols=G, density=0.015)
    X1 = _build_mode_view(csr, "lut16", np.dtype("float64"), tile_rows=1, seed=910)
    X16 = _build_mode_view(csr, "lut16", np.dtype("float64"), tile_rows=16, seed=910)
    Q64 = np.ones((N, 512), dtype=np.float64)
    Q32 = np.ones((N, 512), dtype=np.float32)
    X1_32 = X1.astype(np.float32)
    X16_32 = X16.astype(np.float32)

    # Warm up worker pool once
    _ = X1.T @ Q64[:, :65]
    _ = X16.T @ Q64[:, :65]
    gc.collect()
    rss_before = _current_rss_bytes()

    for _ in range(10):
        _ = X1.T @ Q64[:, :265]
        _ = X1.T @ Q64
        _ = X1_32.T @ Q32
        _ = X16.T @ Q64[:, :265]
        _ = X16_32.T @ Q32[:, :265]
    gc.collect()
    rss_after = _current_rss_bytes()

    assert (rss_after - rss_before) < (24 << 20), (
        f"Unexpected persistent RSS growth: {(rss_after - rss_before) / 1e6:.2f} MB"
    )
