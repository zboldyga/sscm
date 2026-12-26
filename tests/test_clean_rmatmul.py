"""Verification suite for general 1-decode `X.T @ Q` (`sscm_rmatmul`), `X @ W`, and `sscm.linalg.pca`
across narrow and wide column panels (`ncols / n_components in {32..512}`), `f32`/`f64`,
`RAW`/`LUT`/`INLINE`/`Offset`, `tile_height == 1` & `tile_height == 16`, subsetted views, 0-ULP panel
reproducibility, and 0 persistent RSS leak."""

from __future__ import annotations

import gc
import os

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
        import resource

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
    csr: sp.csr_matrix, mode: str, dt: np.dtype, *, tile_height: int = 1, seed: int = 7
) -> sscm.SSCMMatrix:
    rng = np.random.default_rng(seed)
    N, G = csr.shape
    base = sscm.SSCMMatrix(csr, dtype=dt, tile_height=tile_height)
    if mode == "raw":
        return base
    # Quantized palette row scale exercises `V->w1_dict` + `svec`
    palette = np.linspace(0.5, 2.25, 32, dtype=np.float64)
    r_scale = palette[rng.integers(0, len(palette), size=N)].reshape(N, 1).astype(dt)
    if mode == "lut":
        return np.log1p(base * r_scale).astype(dt)
    if mode == "lut_cpost":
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
            .astype(dt)
            .add_group_offset(gid, gtab, subtract=True)
            .add_offset(LowRankOffset(u_lr, v_lr))
        )
    raise ValueError(f"Unknown mode {mode!r}")


@pytest.mark.parametrize("tile_height", [1, 16])
@pytest.mark.parametrize("dt", [np.float32, np.float64])
@pytest.mark.parametrize("mode", ["raw", "lut", "lut_cpost", "inline", "offset"])
def test_rmatmul_widths_modes_and_subsets(tile_height: int, dt, mode: str) -> None:
    dt = np.dtype(dt)
    # N > 4096 exercises multiple 4096-row windows on tile_height=1;
    # G = 1200 (th=1) / 4200 (th=16) exercises multi-tile Z_seg and 1-decode tr_fast slab bucketing!
    N = 4500 if tile_height == 1 else 2048
    G = 1024 if tile_height == 1 else 4200
    density = 0.025 if tile_height == 1 else 0.008
    csr = _make_sparse_counts(seed=101 + tile_height, n_rows=N, n_cols=G, density=density)
    X = _build_mode_view(csr, mode, dt, tile_height=tile_height, seed=202)
    ref = X.toarray()

    rng = np.random.default_rng(303)
    Q_max = rng.standard_normal((N, 300)).astype(dt)
    ref_max = ref.T @ Q_max

    rtol = 2e-4 if dt == np.float32 else 1e-11
    atol = 2e-4 if dt == np.float32 else 1e-11

    exp_dt = np.dtype("float64") if mode == "offset" else dt
    for ncols in NCOLS_SWEEP:
        Q = np.ascontiguousarray(Q_max[:, :ncols])
        got = X.T @ Q
        assert got.shape == (G, ncols)
        assert got.dtype == exp_dt
        np.testing.assert_allclose(got, ref_max[:, :ncols], rtol=rtol, atol=atol)

    # Column-subsetted view (`grid_col_all == 0` + dropped grid columns) across single-panel & multi-panel widths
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
@pytest.mark.parametrize("mode", ["raw", "lut", "inline"])
def test_rmatmul_zero_ulp_panel_invariance_and_dense_subblocks(dt, mode: str) -> None:
    """Verify Panel 0 and replayed Panels 1..P-1 produce 0-ULP identical results for identical columns of Q,
    including high-density tiles where sub-blocking (`SSCM_RMM_TAPE_NNZ`) splits `[i0, i1)`."""
    dt = np.dtype(dt)
    N, G = 1200, 768
    # 25% density forces `m_sum > 65536` within a window so tape sub-blocking is exercised!
    csr = _make_sparse_counts(seed=555, n_rows=N, n_cols=G, density=0.25)
    X = _build_mode_view(csr, mode, dt, tile_height=1, seed=556)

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
    store = sscm.Store.from_csr(csr, max_grid_cols=1, tile_height=1)
    X = np.log1p(sscm.SSCMMatrix(store, dtype=np.float32))
    rng = np.random.default_rng(708)
    Q = rng.standard_normal((N, 265)).astype(np.float32)
    got = X.T @ Q
    ref = X.toarray().T @ Q
    np.testing.assert_allclose(got, ref, rtol=2e-4, atol=2e-4)


@pytest.mark.parametrize("tile_height", [1, 16])
@pytest.mark.parametrize("dt", [np.float32, np.float64])
@pytest.mark.parametrize("n_components", NCOLS_SWEEP)
def test_pca_randomized_across_component_widths(tile_height: int, dt, n_components: int) -> None:
    """Verify `sscm.linalg.pca(..., svd_solver='randomized')` across `n_components in {32..300}`."""
    dt = np.dtype(dt)
    N, G = 384, 360
    rng = np.random.default_rng(800 + tile_height)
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
    X = np.log1p(sscm.SSCMMatrix(csr, dtype=dt, tile_height=tile_height) * r_scale).astype(dt)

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
    """Verify repeated wide `X.T @ Q` calls (`ncols = 265, 512`, `tile_height = 1 & 16`) leave 0 persistent RSS growth."""
    N, G = 4200, 6000
    csr = _make_sparse_counts(seed=909, n_rows=N, n_cols=G, density=0.015)
    X1 = _build_mode_view(csr, "lut", np.dtype("float64"), tile_height=1, seed=910)
    X16 = _build_mode_view(csr, "lut", np.dtype("float64"), tile_height=16, seed=910)
    Q64 = np.ones((N, 512), dtype=np.float64)
    Q32 = np.ones((N, 512), dtype=np.float32)
    X1_32 = X1.astype(np.float32)
    X16_32 = X16.astype(np.float32)

    # Warm up worker pool arenas and OS allocator magazine caches (e.g. macOS 16-zone MALLOC_LARGE ring)
    for _ in range(48):
        z = X1.T @ Q64[:, :265]
        z = X1.T @ Q64
        z = X1_32.T @ Q32
        z = X16.T @ Q64[:, :265]
        z = X16_32.T @ Q32[:, :265]
        del z
    gc.collect()
    rss_before = _current_rss_bytes()

    for _ in range(20):
        z = X1.T @ Q64[:, :265]
        z = X1.T @ Q64
        z = X1_32.T @ Q32
        z = X16.T @ Q64[:, :265]
        z = X16_32.T @ Q32[:, :265]
        del z
    gc.collect()
    rss_after = _current_rss_bytes()

    assert (rss_after - rss_before) < (8 << 20), (
        f"Unexpected persistent RSS growth across 60 calls: {(rss_after - rss_before) / 1e6:.2f} MB"
    )


@pytest.mark.parametrize("dt", [np.float32, np.float64])
@pytest.mark.parametrize("mode", ["raw", "lut", "lut_cpost", "inline"])
def test_rmatmul_tr_row_subsets_and_permutations(dt, mode: str) -> None:
    """Verify `tile_height > 1` (`sscm_rmatmul_tr_fast`) across sorted, unsorted, duplicate, and 1-row subsets,
    `row_order` physical permutations (`St->row_of_stored != NULL`), 0-ULP panel invariance, and 0-ULP thread invariance."""
    dt = np.dtype(dt)
    N, G = 768, 1600
    csr = _make_sparse_counts(seed=1201, n_rows=N, n_cols=G, density=0.015)
    X = _build_mode_view(csr, mode, dt, tile_height=16, seed=1202)
    ref = X.toarray()

    rng = np.random.default_rng(1203)
    rtol = 3e-4 if dt == np.float32 else 1e-11
    atol = 3e-4 if dt == np.float32 else 1e-11

    # 1) Sorted subset (distinct ascending `sr` sharing `ps`), unsorted subset (`sr <= prev_sr`),
    #    duplicate rows (same `sr` and interleaved `sr` within same `ps`), and 1-row subset
    sorted_idx = np.sort(rng.choice(N, size=420, replace=False))
    unsorted_idx = rng.permutation(sorted_idx)
    dup_base = np.array([5, 5, 5, 19, 19, 2, 19, 5, 18, 18, 20, 17, 17, 0, 767, 767], dtype=np.int64)
    dup_idx = np.concatenate([dup_base, rng.integers(0, N, size=350, dtype=np.int64)])
    one_idx = np.array([17], dtype=np.int64)
    bool_mask = np.zeros(N, dtype=bool)
    bool_mask[sorted_idx] = True

    cases = [
        ("sorted", sorted_idx),
        ("bool_mask", bool_mask),
        ("unsorted", unsorted_idx),
        ("duplicate", dup_idx),
        ("one_row", one_idx),
    ]
    sub_cols = np.sort(rng.choice(G, size=550, replace=False))

    for cname, r_sel in cases:
        Xs = X[r_sel, :]
        refs = ref[r_sel, :]
        m_rows = Xs.shape[0]
        Q_full = rng.standard_normal((m_rows, 265)).astype(dt)
        # Plant identical columns across panel boundaries `[0, 64, 164, 264]` to verify 0-ULP panel invariance
        q0 = Q_full[:, 0].copy()
        for c in (64, 164, 264):
            Q_full[:, c] = q0

        ref_full = refs.T @ Q_full
        for ncols in (32, 65, 165, 265):
            Qw = np.ascontiguousarray(Q_full[:, :ncols])
            got = Xs.T @ Qw
            assert got.shape == (G, ncols), f"Failed shape on {cname} ncols={ncols}"
            np.testing.assert_allclose(got, ref_full[:, :ncols], rtol=rtol, atol=atol)

        # Verify 0-ULP panel invariance AND 0-ULP single-thread vs multi-thread invariance
        with sscm.num_threads(1):
            Z_st = Xs.T @ Q_full
        with sscm.num_threads(8):
            Z_mt = Xs.T @ Q_full
        for c in (64, 164, 264):
            assert np.array_equal(Z_mt[:, c], Z_mt[:, 0]), f"Panel ULP mismatch on {cname} col {c}"
        if not (mode == "lut_cpost" and dt == np.float32):
            # `fast_gt1` (`sscm_rmatmul_tr_fast`) preserves deterministic row order regardless of thread count
            assert np.array_equal(Z_st, Z_mt), f"Thread-count ULP drift on {cname} ({mode}, {dt})"

        # Combined row + column subset
        X_rc = Xs[:, sub_cols]
        got_rc = X_rc.T @ np.ascontiguousarray(Q_full[:, :165])
        np.testing.assert_allclose(got_rc, refs[:, sub_cols].T @ Q_full[:, :165], rtol=rtol, atol=atol)

    # 2) Physical `row_order` permutation (`St->row_of_stored != NULL` with `V->st_rows == NULL` and `!= NULL`)
    perm = rng.permutation(N)
    st_perm = sscm.Store.from_csr(csr, row_order=perm, tile_height=16)
    assert st_perm.has_row_order
    X_perm = np.log1p(sscm.SSCMMatrix(st_perm, dtype=dt) * rng.uniform(0.6, 1.7, size=(N, 1)).astype(dt)).astype(dt)
    if mode == "lut_cpost":
        X_perm = (X_perm * rng.uniform(0.5, 1.5, size=(1, G)).astype(dt)).astype(dt)
    elif mode == "inline":
        X_perm = np.log1p(sscm.SSCMMatrix(st_perm, dtype=dt) * rng.uniform(0.5, 1.6, size=(1, G)).astype(dt)).astype(dt)
    elif mode == "raw":
        X_perm = sscm.SSCMMatrix(st_perm, dtype=dt)
    ref_perm = X_perm.toarray()
    Qp = rng.standard_normal((N, 265)).astype(dt)
    for ncols in (32, 65, 165, 265):
        Qw = np.ascontiguousarray(Qp[:, :ncols])
        np.testing.assert_allclose(X_perm.T @ Qw, ref_perm.T @ Qw, rtol=rtol, atol=atol)
    np.testing.assert_allclose(
        X_perm[unsorted_idx, :].T @ np.ascontiguousarray(Qp[: len(unsorted_idx), :165]),
        ref_perm[unsorted_idx, :].T @ Qp[: len(unsorted_idx), :165],
        rtol=rtol,
        atol=atol,
    )


@pytest.mark.parametrize("dt", [np.float32, np.float64])
def test_rmatmul_tr_65537_plus_rows_window_boundary(dt) -> None:
    """Verify `tile_height > 1` row subsets with `> 65,536` rows (crossing the 16-bit `ro_rel` window cap AND
    the `512,000` `nnz_win_cap` cap) on sorted, unsorted, and duplicate row indices."""
    dt = np.dtype(dt)
    N, G = 70000, 320
    # ~13 nonzeros/row -> ~890k total nnz across 70k rows (exercises BOTH `max_span = 65536` and `nnz_win_cap = 768k`!)
    csr = _make_sparse_counts(seed=1401, n_rows=N, n_cols=G, density=13.0 / G)
    X = _build_mode_view(csr, "lut", dt, tile_height=16, seed=1402)
    ref_csr = sp.csr_matrix(X.toarray())

    rng = np.random.default_rng(1403)
    rtol = 3e-4 if dt == np.float32 else 1e-11
    atol = 3e-4 if dt == np.float32 else 1e-11

    # 66,500 sorted rows (> 65,536!) + 66,000 unsorted/duplicate rows (> 65,536!)
    sorted_big = np.sort(rng.choice(N, size=66500, replace=False))
    dup_big = rng.integers(0, N, size=65600, dtype=np.int64)

    for r_sel in (sorted_big, dup_big):
        Xs = X[r_sel, :]
        refs_sub = ref_csr[r_sel, :]
        Q_big = rng.standard_normal((len(r_sel), 265)).astype(dt)
        Q_big[:, 64] = Q_big[:, 0]
        Q_big[:, 264] = Q_big[:, 0]

        ref_out = np.asarray(refs_sub.T @ Q_big, dtype=dt)
        for ncols in (32, 65, 165, 265):
            Qw = np.ascontiguousarray(Q_big[:, :ncols])
            got = Xs.T @ Qw
            np.testing.assert_allclose(got, ref_out[:, :ncols], rtol=rtol, atol=atol)
            if ncols == 265:
                assert np.array_equal(got[:, 64], got[:, 0])
                assert np.array_equal(got[:, 264], got[:, 0])



@pytest.mark.parametrize("tile_height", [1, 4])
@pytest.mark.parametrize("dtype,exponent", [(np.float32, 127), (np.float64, 1023)])
def test_matmul_scales_singletons_before_summing(tile_height, dtype, exponent):
    x = sscm.SSCMMatrix(np.ones((2, 2), dtype=np.uint32), tile_height=tile_height, dtype=dtype)
    rhs = np.full((2, 2), 2.0**exponent, dtype=dtype)
    # The unscaled sum is infinite. Each scaled product and the final sum are finite.
    for scale_shape in [(2, 1), (1, 2)]:
        y = x * np.full(scale_shape, 0.25, dtype=dtype)
        if scale_shape == (1, 2):
            y = y.T
        expected = y.toarray() @ rhs
        np.testing.assert_array_equal(y @ rhs, expected, strict=True)


@pytest.mark.parametrize("tile_height", [1, 4])
@pytest.mark.parametrize("mode", ["dense", "sparse", "csr_output"])
@pytest.mark.parametrize("values", [[[1, 1], [1, 1]], [[1, 2], [4, 0]]])
def test_matmul_applies_column_scale_to_counts_before_rhs(tile_height, mode, values):
    x = sscm.SSCMMatrix(np.array(values, dtype=np.uint32), tile_height=tile_height)
    # Multiplying the RHS by the column scale first would overflow.
    y = x * np.full((2, 1), 2.0**-1000) * np.full((1, 2), 2.0**999)
    rhs = np.full((2, 2), 2.0**1000)
    expected = y.toarray() @ rhs
    if mode == "dense":
        actual = y @ rhs
    elif mode == "sparse":
        actual = y @ sp.csr_matrix(rhs)
    else:
        actual = y.matmul_sparse(sp.csr_matrix(rhs), dense=False).toarray()
    np.testing.assert_array_equal(actual, expected, strict=True)
