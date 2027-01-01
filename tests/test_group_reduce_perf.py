"""Comprehensive correctness and regime-coverage tests for optimized `group_reduce` (`ops_reduce.h`).

Covers:
- `K = 1, 4, 8, 16, 32, 384, 1000` across `tile_height = 1, 16, 64` and `nthreads = 1, 4, 8`
- `use_slot = 1` (including parallel slot merge + `stored_of_src` permutation at `KG >= 32,768`)
- `by_group = 2` sequential L1/L2-slabbed streaming (`tile_height == 1` & `tile_height > 1`), including `uint32` raw-sum
  slab accumulation, `m == U` dense tiles, and automatic `double` fallback above `UINT32_MAX`
- Unselected rows (`codes == -1`, negative/out-of-range codes, all-excluded), empty groups & empty slabs
- All `(nnz, sum, sumsq)` combinations
- `clip_hi` inactive, 1D per-column, and 2D per-(group, column)
- `EVAL_RAW`, `EVAL_LUT` (with and without `c_post` / `OP_GT` zeroing), and `EVAL_INLINE` (`OP_COLMUL`)
- Row-reordered stores (`enable_row_order=True`), row slices `mat[rows]` (sorted, unsorted, duplicate rows),
  column slices `mat[:, cols]` (contiguous tiles, sparse markers, unsorted cols, duplicate cols).
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest
import scipy.sparse as sp

import sscm


def test_worktree_import_origin() -> None:
    expected = (Path(__file__).resolve().parents[1] / "src" / "sscm" / "__init__.py").resolve()
    actual = Path(sscm.__file__).resolve()
    if any(expected.parent.glob("_sscm*")):
        assert actual == expected
    else:
        assert actual.is_file()
        assert any(part in ("site-packages", "dist-packages") for part in actual.parts)


def _ref_group_reduce(
    dense: np.ndarray,
    codes: np.ndarray,
    K: int,
    *,
    raw_nz: np.ndarray | None = None,
    clip_hi: np.ndarray | None = None,
    clip_per_group: bool = False,
    nz_only: bool = False,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    _, G = dense.shape
    out_nnz = np.zeros((K, G), dtype=np.int64)
    out_sum = np.zeros((K, G), dtype=np.float64)
    out_sumsq = np.zeros((K, G), dtype=np.float64)
    if K == 0 or dense.size == 0:
        return out_nnz, out_sum, out_sumsq

    struct_nz = (dense != 0.0) if raw_nz is None else raw_nz
    for g in range(K):
        sel = codes == g
        if not np.any(sel):
            continue
        sub = dense[sel].astype(np.float64, copy=True)
        snz = struct_nz[sel]
        if clip_hi is not None:
            hi = clip_hi[g] if clip_per_group else clip_hi
            sub = np.where(snz, np.minimum(sub, hi[None, :]), 0.0)
        if nz_only:
            out_nnz[g] = np.count_nonzero(sub != 0.0, axis=0)
        else:
            out_nnz[g] = np.count_nonzero(snz, axis=0)
        out_sum[g] = sub.sum(axis=0)
        out_sumsq[g] = (sub * sub).sum(axis=0)
    return out_nnz, out_sum, out_sumsq


def _make_mixed_density_csr(n_rows: int, n_cols: int, seed: int = 123) -> sp.csr_matrix:
    """Build a CSR matrix mixing 100%-dense cols (`m == U`), `all_ones` rows, medium-sparse cols, and count overflows."""
    rng = np.random.default_rng(seed)
    dense = np.zeros((n_rows, n_cols), dtype=np.uint32)
    # First 70 columns very dense (90%-100% occupancy -> exercises BITMAP64 and ABSEF64 m == U)
    n_hi = min(70, n_cols)
    dense[:, :n_hi] = rng.choice(np.array([1, 1, 1, 2, 3, 7, 90], dtype=np.uint32), size=(n_rows, n_hi))
    if n_rows > 10:
        dense[2, :n_hi] = 1  # pure all_ones full tile
        dense[5, :] = 0  # completely empty row
    # Remaining columns sparser with occasional large counts (> 64 and > 4096 overflow)
    if n_cols > n_hi:
        rem = n_cols - n_hi
        mask = rng.random((n_rows, rem)) < 0.12
        vals = rng.choice(
            np.array([1, 1, 1, 1, 2, 4, 19, 75, 5000], dtype=np.uint32),
            size=(n_rows, rem),
        )
        dense[:, n_hi:] = np.where(mask, vals, np.uint32(0))
        dense[5, :] = 0
    if n_cols > 15:
        dense[:, 15] = 0  # completely empty column
    csr = sp.csr_matrix(dense)
    csr.sort_indices()
    return csr


@pytest.mark.parametrize("tile_height", [1, 16, 64])
@pytest.mark.parametrize("K", [1, 4, 8, 16, 32, 384, 1000])
def test_group_reduce_k_sweep_and_tile_height(tile_height: int, K: int) -> None:
    rng = np.random.default_rng(1000 + tile_height * 31 + K)
    N, G = 330, 195
    csr = _make_mixed_density_csr(N, G, seed=40 + tile_height)
    dense_u32 = csr.toarray()
    dense_f64 = dense_u32.astype(np.float64)

    st = sscm.Store.from_csr(csr, tile_height=tile_height, validate=True)
    X_raw = sscm.SSCMMatrix(st)
    sf = rng.uniform(0.4, 2.2, size=N)
    X_nrm = np.log1p(X_raw.astype(np.float64) * sf[:, None])
    ref_nrm = np.log1p(dense_f64 * sf[:, None])

    # Include unselected rows (-1, -999999, K, K + 50) and guaranteed empty groups
    codes = rng.integers(-2, K + 2, size=N, dtype=np.int32)
    codes[codes == -2] = np.int32(-2147483648)
    if K >= 4:
        codes[codes == (K // 2)] = -1  # force empty group in the middle
    if K >= 64:
        # Force an entire contiguous block of 20 groups empty (tests empty slab fast exit)
        codes[(codes >= 20) & (codes < 40)] = -1

    ref_nnz, ref_sum_raw, ref_sumsq_raw = _ref_group_reduce(dense_f64, codes, K)
    _, ref_sum_nrm, ref_sumsq_nrm = _ref_group_reduce(ref_nrm, codes, K, nz_only=True)

    prev_nt = sscm.get_num_threads()
    try:
        for nt in (1, 8):
            sscm.set_num_threads(nt)
            # 1. Raw sum-only (`grouped_pseudobulk_sum` hot path)
            got_s = X_raw.group_reduce(codes, K, nnz=False, sum=True, sumsq=False)
            assert set(got_s.keys()) == {"sum"}
            np.testing.assert_allclose(got_s["sum"], ref_sum_raw, rtol=1e-13, atol=1e-13)

            # 2. Raw nnz + sum + sumsq
            got_r3 = X_raw.group_reduce(codes, K, nnz=True, sum=True, sumsq=True)
            np.testing.assert_array_equal(got_r3["nnz"], ref_nnz)
            np.testing.assert_allclose(got_r3["sum"], ref_sum_raw, rtol=1e-13, atol=1e-13)
            np.testing.assert_allclose(got_r3["sumsq"], ref_sumsq_raw, rtol=1e-12, atol=1e-12)

            # 3. Normalized EVAL_LUT nnz + sum + sumsq (`grouped_clusters` hot path)
            got_n3 = X_nrm.group_reduce(codes, K, nnz=True, sum=True, sumsq=True)
            np.testing.assert_array_equal(got_n3["nnz"], ref_nnz)
            np.testing.assert_allclose(got_n3["sum"], ref_sum_nrm, rtol=1e-12, atol=1e-12)
            np.testing.assert_allclose(got_n3["sumsq"], ref_sumsq_nrm, rtol=1e-12, atol=1e-12)
    finally:
        sscm.set_num_threads(prev_nt)


def test_parallel_slot_merge_wide_kg() -> None:
    """Exercise `use_slot = 1` with `KG >= 32,768` (`K = 4, G = 10,000 -> KG = 40,000`) across `can_sid` & `!can_sid`."""
    rng = np.random.default_rng(707)
    N, G, K = 600, 10_000, 4
    csr = sp.random(
        N,
        G,
        density=0.015,
        format="csr",
        random_state=rng,
        data_rvs=lambda m: rng.choice(np.array([1, 1, 1, 2, 5, 40], dtype=np.uint32), size=m),
    )
    csr.sort_indices()
    dense = csr.toarray().astype(np.float64)

    prev_nt = sscm.get_num_threads()
    try:
        sscm.set_num_threads(8)
        for th in (1, 16):
            X = sscm.SSCMMatrix(sscm.Store.from_csr(csr, tile_height=th, validate=True))
            codes = rng.integers(-1, K, size=N, dtype=np.int32)
            ref_nnz, ref_sum, ref_sumsq = _ref_group_reduce(dense, codes, K)

            # Full cols (`can_sid == 1`, parallel merge + parallel `stored_of_src` permutation)
            got_s = X.group_reduce(codes, K, nnz=False, sum=True, sumsq=False)
            np.testing.assert_allclose(got_s["sum"], ref_sum, rtol=1e-13, atol=1e-13)

            got_3 = X.group_reduce(codes, K, nnz=True, sum=True, sumsq=True)
            np.testing.assert_array_equal(got_3["nnz"], ref_nnz)
            np.testing.assert_allclose(got_3["sum"], ref_sum, rtol=1e-13, atol=1e-13)
            np.testing.assert_allclose(got_3["sumsq"], ref_sumsq, rtol=1e-12, atol=1e-12)

            # With `clip_hi` (`!can_sid`, fused parallel merge directly into `out_*`)
            clip_hi = rng.uniform(1.5, 10.0, size=G)
            rn_c, rs_c, rss_c = _ref_group_reduce(dense, codes, K, clip_hi=clip_hi)
            got_c = X.astype(np.float64).group_reduce(codes, K, clip_hi=clip_hi, nnz=True, sum=True, sumsq=True)
            np.testing.assert_array_equal(got_c["nnz"], rn_c)
            np.testing.assert_allclose(got_c["sum"], rs_c, rtol=1e-12, atol=1e-12)
            np.testing.assert_allclose(got_c["sumsq"], rss_c, rtol=1e-12, atol=1e-12)
    finally:
        sscm.set_num_threads(prev_nt)


def test_want_output_combinations_and_u32_overflow_fallback() -> None:
    rng = np.random.default_rng(808)
    N, G, K = 180, 140, 32
    csr = _make_mixed_density_csr(N, G, seed=808)
    dense = csr.toarray().astype(np.float64)
    X_raw = sscm.SSCMMatrix(csr, tile_height=1)
    X_nrm = np.log1p(X_raw.astype(np.float64) * 1.3)
    ref_nrm = np.log1p(dense * 1.3)
    codes = rng.integers(-1, K, size=N, dtype=np.int32)

    rn_r, rs_r, rss_r = _ref_group_reduce(dense, codes, K)
    rn_n, rs_n, rss_n = _ref_group_reduce(ref_nrm, codes, K, nz_only=True)

    prev_nt = sscm.get_num_threads()
    try:
        sscm.set_num_threads(8)
        for wn in (False, True):
            for ws in (False, True):
                for wss in (False, True):
                    for X_cur, rn, rs, rss in ((X_raw, rn_r, rs_r, rss_r), (X_nrm, rn_n, rs_n, rss_n)):
                        got = X_cur.group_reduce(codes, K, nnz=wn, sum=ws, sumsq=wss)
                        assert ("nnz" in got) == wn
                        assert ("sum" in got) == ws
                        assert ("sumsq" in got) == wss
                        if wn:
                            np.testing.assert_array_equal(got["nnz"], rn)
                        if ws:
                            np.testing.assert_allclose(got["sum"], rs, rtol=1e-12, atol=1e-12)
                        if wss:
                            np.testing.assert_allclose(got["sumsq"], rss, rtol=1e-12, atol=1e-12)

        # Test uint32 sum overflow guard (`max_grp_cnt * max_value > UINT32_MAX` -> exact float64 fallback!)
        big_dense = np.zeros((40, 48), dtype=np.uint32)
        big_dense[:, 0] = np.uint32(3_000_000_000)  # 40 * 3e9 = 1.2e11 >> 4.29e9!
        big_dense[:, 17] = np.uint32(2_500_000_000)
        X_big = sscm.SSCMMatrix(sp.csr_matrix(big_dense), tile_height=1)
        codes_big = np.zeros(40, dtype=np.int32)  # all 40 rows in group 0, groups 1..31 empty
        got_big = X_big.group_reduce(codes_big, 32, nnz=False, sum=True, sumsq=False)["sum"]
        ref_big = np.zeros((32, 48), dtype=np.float64)
        ref_big[0] = big_dense.astype(np.float64).sum(axis=0)
        np.testing.assert_allclose(got_big, ref_big, rtol=0, atol=0)
    finally:
        sscm.set_num_threads(prev_nt)


@pytest.mark.parametrize("eval_tier", ["raw", "lut", "lut_cpost", "lut_gt_zero", "inline_colmul"])
@pytest.mark.parametrize("clip_mode", ["none", "1d", "2d_per_group"])
def test_eval_tiers_clipping_row_order_and_slicing(eval_tier: str, clip_mode: str) -> None:
    rng = np.random.default_rng(909)
    N, G = 220, 150
    csr = _make_mixed_density_csr(N, G, seed=909)
    dense_raw = csr.toarray()

    # Build store WITH explicit `row_order` permutation (exercises `St->row_of_stored != NULL` and `sr_codes` path!)
    perm_ro = rng.permutation(N).astype(np.int64)
    if np.array_equal(perm_ro, np.arange(N, dtype=np.int64)):
        perm_ro = perm_ro[::-1].copy()
    X_base = sscm.SSCMMatrix(sscm.Store.from_csr(csr, tile_height=1, row_order=perm_ro, validate=True))
    assert X_base.store.has_row_order

    row_sf = rng.uniform(0.5, 1.8, size=N)
    col_sf = rng.uniform(0.3, 2.1, size=G)
    c_post = rng.uniform(-1.5, 2.0, size=G)

    if eval_tier == "raw":
        X_mat = X_base
        ref_full = dense_raw.astype(np.float64)
        nz_only = False
    elif eval_tier == "lut":
        X_mat = np.log1p(X_base.astype(np.float64) * row_sf[:, None])
        ref_full = np.log1p(dense_raw.astype(np.float64) * row_sf[:, None])
        nz_only = True
    elif eval_tier == "lut_cpost":
        X_mat = np.log1p(X_base.astype(np.float64) * row_sf[:, None]) * c_post[None, :]
        ref_full = np.where(
            dense_raw > 0,
            np.log1p(dense_raw.astype(np.float64) * row_sf[:, None]) * c_post[None, :],
            0.0,
        )
        nz_only = True
    elif eval_tier == "lut_gt_zero":
        X_mat = (X_base.astype(np.float64) > 2.0).astype(np.float64)
        ref_full = (dense_raw.astype(np.float64) > 2.0).astype(np.float64)
        nz_only = True
    else:  # inline_colmul
        X_mat = np.sqrt(X_base.astype(np.float64) * col_sf[None, :])
        ref_full = np.sqrt(dense_raw.astype(np.float64) * col_sf[None, :])
        nz_only = True

    row_views = [
        ("full_rows", None),
        ("sorted_rows", np.sort(rng.choice(N, size=140, replace=False))),
        ("unsorted_dup_rows", rng.choice(N, size=155, replace=True)),
    ]
    col_views = [
        ("full_cols", None),
        ("sparse_markers_unsorted", np.array([140, 3, 15, 77, 0, 112, 45, 9], dtype=np.int64)),
        ("wide_unsorted", rng.permutation(G)[:110]),
        ("dup_cols", np.array([5, 0, 5, 15, 42, 42, 149, 0, 88], dtype=np.int64)),
    ]

    prev_nt = sscm.get_num_threads()
    try:
        sscm.set_num_threads(8)
        for _, r_idx in row_views:
            for _, c_idx in col_views:
                sub_X = X_mat if r_idx is None else X_mat[r_idx]
                if c_idx is not None:
                    sub_X = sub_X[:, c_idx]

                sub_ref = ref_full if r_idx is None else ref_full[r_idx]
                sub_nz = (dense_raw > 0) if r_idx is None else (dense_raw[r_idx] > 0)
                if c_idx is not None:
                    sub_ref = sub_ref[:, c_idx]
                    sub_nz = sub_nz[:, c_idx]

                R_out, G_out = sub_X.shape
                for K in (4, 32):
                    codes = rng.integers(-1, K, size=R_out, dtype=np.int32)
                    if clip_mode == "none":
                        clip_arr = None
                        clip_pg = False
                    elif clip_mode == "1d":
                        clip_arr = rng.uniform(0.5, 4.0, size=G_out)
                        clip_pg = False
                    else:
                        clip_arr = rng.uniform(0.5, 4.0, size=(K, G_out))
                        clip_pg = True

                    rn, rs, rss = _ref_group_reduce(
                        sub_ref,
                        codes,
                        K,
                        raw_nz=sub_nz,
                        clip_hi=clip_arr,
                        clip_per_group=clip_pg,
                        nz_only=nz_only,
                    )

                    # Sum-only check (exercises specialized raw sum loops on sliced / unsorted / dup views)
                    got_s = sub_X.group_reduce(
                        codes, K, clip_hi=clip_arr, clip_per_group=clip_pg, nnz=False, sum=True, sumsq=False
                    )
                    np.testing.assert_allclose(got_s["sum"], rs, rtol=1e-12, atol=1e-12)

                    # Full 3-stat check
                    got_3 = sub_X.group_reduce(
                        codes, K, clip_hi=clip_arr, clip_per_group=clip_pg, nnz=True, sum=True, sumsq=True
                    )
                    np.testing.assert_array_equal(got_3["nnz"], rn)
                    np.testing.assert_allclose(got_3["sum"], rs, rtol=1e-12, atol=1e-12)
                    np.testing.assert_allclose(got_3["sumsq"], rss, rtol=1e-12, atol=1e-12)
    finally:
        sscm.set_num_threads(prev_nt)


def test_edge_cases_all_excluded_empty_matrix_and_zero_nnz() -> None:
    prev_nt = sscm.get_num_threads()
    try:
        sscm.set_num_threads(8)
        # 1. All rows excluded (`codes == -1`) on large `KG` (`K = 384, G = 512 -> KG = 196,608 >= 65,536`)
        csr = sp.random(120, 512, density=0.1, format="csr", random_state=11, data_rvs=lambda n: np.ones(n, np.uint32))
        X = sscm.SSCMMatrix(csr, tile_height=1)
        codes_neg = np.full(120, -1, dtype=np.int32)
        got = X.group_reduce(codes_neg, 384, nnz=True, sum=True, sumsq=True)
        assert np.all(got["nnz"] == 0)
        assert np.all(got["sum"] == 0.0)
        assert np.all(got["sumsq"] == 0.0)

        # 2. Zero-nnz store (`total_nnz == 0`) with large `KG`
        X_zero = sscm.SSCMMatrix(sp.csr_matrix((100, 300), dtype=np.uint32), tile_height=1)
        codes = np.arange(100, dtype=np.int32) % 384
        got_z = X_zero.group_reduce(codes, 384, nnz=True, sum=True, sumsq=True)
        assert np.all(got_z["nnz"] == 0)
        assert np.all(got_z["sum"] == 0.0)
        assert np.all(got_z["sumsq"] == 0.0)

        # 3. `K = 0` and `N = 0`
        got_k0 = X.group_reduce(codes_neg, 0, nnz=True, sum=True, sumsq=False)
        assert got_k0["nnz"].shape == (0, 512) and got_k0["sum"].shape == (0, 512)
        got_n0 = X[:0].group_reduce(np.empty(0, dtype=np.int32), 16, nnz=False, sum=True, sumsq=False)
        assert got_n0["sum"].shape == (16, 512) and np.all(got_n0["sum"] == 0.0)
    finally:
        sscm.set_num_threads(prev_nt)


def test_wide_sparse_per_group_direct_s2o_and_row_order() -> None:
    """Exercise `by_group == 2` when `total_nnz * 2 < n_nonempty * G_out * n_arrs` (`can_sid_slab == 0`)."""
    rng = np.random.default_rng(2027)
    N, G, K = 256, 2048, 128
    # nnz ~ 256 * 20 = 5,120 << 128 * 2,048 = 262,144 (`can_sid_slab == 0`)
    csr = sp.random(
        N,
        G,
        density=0.01,
        format="csr",
        random_state=2027,
        data_rvs=lambda n: rng.choice(np.array([1, 1, 1, 2, 4, 7], dtype=np.uint32), size=n),
    )
    csr.sort_indices()
    dense = csr.toarray()
    raw_nz = dense > 0
    perm_ro = rng.permutation(N).astype(np.int64)

    codes = rng.integers(-1, K, size=N, dtype=np.int32)
    codes[codes == 7] = -1  # ensure at least one empty group inside an active slab
    row_sf = rng.uniform(0.6, 1.9, size=N)

    prev_nt = sscm.get_num_threads()
    try:
        sscm.set_num_threads(8)
        for st in (
            sscm.Store.from_csr(csr, tile_height=1, validate=True),
            sscm.Store.from_csr(csr, tile_height=1, row_order=perm_ro, validate=True),
        ):
            X_raw = sscm.SSCMMatrix(st)
            rn_r, rs_r, rss_r = _ref_group_reduce(dense.astype(np.float64), codes, K, raw_nz=raw_nz, nz_only=False)
            got_rs = X_raw.group_reduce(codes, K, nnz=False, sum=True, sumsq=False)
            np.testing.assert_allclose(got_rs["sum"], rs_r, rtol=1e-12, atol=1e-12)
            got_r3 = X_raw.group_reduce(codes, K, nnz=True, sum=True, sumsq=True)
            np.testing.assert_array_equal(got_r3["nnz"], rn_r)
            np.testing.assert_allclose(got_r3["sum"], rs_r, rtol=1e-12, atol=1e-12)
            np.testing.assert_allclose(got_r3["sumsq"], rss_r, rtol=1e-12, atol=1e-12)

            X_nrm = np.log1p(X_raw.astype(np.float64) * row_sf[:, None])
            ref_nrm = np.log1p(dense.astype(np.float64) * row_sf[:, None])
            rn_n, rs_n, rss_n = _ref_group_reduce(ref_nrm, codes, K, raw_nz=raw_nz, nz_only=True)
            got_n3 = X_nrm.group_reduce(codes, K, nnz=True, sum=True, sumsq=True)
            np.testing.assert_array_equal(got_n3["nnz"], rn_n)
            np.testing.assert_allclose(got_n3["sum"], rs_n, rtol=1e-12, atol=1e-12)
            np.testing.assert_allclose(got_n3["sumsq"], rss_n, rtol=1e-12, atol=1e-12)
    finally:
        sscm.set_num_threads(prev_nt)
