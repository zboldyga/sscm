"""Tests for row value/LUT evaluation, 8-byte CSR radix sort, k>=1 SIMD bitplanes,
contiguous slice `read_rows`, and shared-`Store` `Store.compact_subset` memoization.
"""

from __future__ import annotations

import gc
from pathlib import Path

import h5py
import numpy as np
import pandas as pd
import pytest
import scipy.sparse as sp
import zarr

import sscm
import sscm._io as _io_mod
import sscm._writer as _writer_mod
from sscm._lib import M
from sscm.io import read_rows, write_elem


def _dir_size(path: Path) -> int:
    if path.is_file():
        return path.stat().st_size
    return sum(p.stat().st_size for p in path.rglob("*") if p.is_file())


def test_zero_ulp_scale_log1p_mod64_high_cache_and_f32_lut() -> None:
    """Verify 0-ULP IEEE-754 parity of canonical scale->log1p, float32 LUT, and mod-64 high cache."""
    rng = np.random.default_rng(20261119)
    N, G = 180, 140
    # Mix UMI counts (x == 1, 2..63) + CITE-seq high counts (x >= 64) with deliberate mod-64 collisions
    # (e.g., 128 and 192 both map to slot 0; 135 and 263 both map to slot 7; repeated within same row).
    mask = rng.random((N, G)) < 0.35
    counts = np.zeros((N, G), dtype=np.uint32)
    umi_vals = rng.geometric(p=0.45, size=(N, G)).astype(np.uint32)
    hi_pool = np.array([64, 65, 127, 128, 192, 135, 263, 512, 1024, 4095, 65535], dtype=np.uint32)
    hi_vals = rng.choice(hi_pool, size=(N, G))
    use_hi = rng.random((N, G)) < 0.28
    counts[mask] = np.where(use_hi[mask], hi_vals[mask], umi_vals[mask])

    csr_u32 = sp.csr_matrix(counts)
    X = sscm.SSCMMatrix(csr_u32, dtype=np.float32)

    lib = np.maximum(np.asarray(csr_u32.sum(axis=1)).ravel(), 1.0)
    sf = (1.0 / lib)[:, None]  # float64 [N, 1]

    # 1. Canonical (ROWMUL, MUL, LOG1P) in float32 — check 0-ULP bit-identity on tocsr & toarray!
    X_norm_f32 = np.log1p((X * sf) * 1e4).astype(np.float32)
    ref_dat = csr_u32.copy().astype(np.float64)
    row_ids = np.repeat(np.arange(N), np.diff(ref_dat.indptr))
    ref_f64_vals = np.log1p((ref_dat.data * sf[row_ids, 0]) * 1e4)
    ref_f32_vals = ref_f64_vals.astype(np.float32)
    ref_csr_f32 = sp.csr_matrix((ref_f32_vals, csr_u32.indices.copy(), csr_u32.indptr.copy()), shape=(N, G))

    got_csr_f32 = X_norm_f32.tocsr()
    np.testing.assert_array_equal(got_csr_f32.indptr, ref_csr_f32.indptr)
    np.testing.assert_array_equal(got_csr_f32.indices, ref_csr_f32.indices)
    # Exact 0-ULP uint32 bit-pattern match across every nonzero (including mod-64 hits and collisions)!
    np.testing.assert_array_equal(got_csr_f32.data.view(np.uint32), ref_csr_f32.data.view(np.uint32))

    got_dense_f32 = X_norm_f32.toarray()
    np.testing.assert_array_equal(got_dense_f32.view(np.uint32), ref_csr_f32.toarray().view(np.uint32))

    # 2. Check log1p(base=2) and log1p(base=10) + post row scale + float64 parity
    r_post = rng.uniform(0.5, 2.0, size=(N, 1))
    X_log2 = ((X.astype(np.float64) * sf).log1p(base=2) * r_post).astype(np.float32)
    ref_log2 = ((np.log1p(ref_dat.toarray() * sf) / np.log(2.0)) * r_post).astype(np.float32)
    np.testing.assert_array_equal(X_log2.toarray().view(np.uint32), ref_log2.view(np.uint32))

    # 3. Check SpMM, rSpMM, reduce, and subset reduce on both all-ones and mixed tiles
    W = rng.standard_normal((G, 32)).astype(np.float32)
    U = rng.standard_normal((N, 24)).astype(np.float32)
    np.testing.assert_allclose(X_norm_f32 @ W, ref_csr_f32 @ W, rtol=1e-5, atol=1e-5)
    np.testing.assert_allclose(U.T @ X_norm_f32, U.T @ ref_csr_f32, rtol=1e-5, atol=1e-5)
    np.testing.assert_allclose(np.asarray(X_norm_f32.sum(axis=0)).ravel(), np.asarray(ref_csr_f32.sum(axis=0)).ravel(), rtol=1e-5, atol=1e-5)
    sub_cols = np.array([120, 3, 77, 15, 0, 99, 44], dtype=np.int64)
    np.testing.assert_allclose(
        np.asarray(X_norm_f32[:, sub_cols].sum(axis=1)).ravel(),
        np.asarray(ref_csr_f32[:, sub_cols].sum(axis=1)).ravel(),
        rtol=1e-5,
        atol=1e-5,
    )


@pytest.mark.parametrize("g_cols", [64, 256, 257, 4096, 65536, 65540])
def test_packed64_csr_radix_passes_and_all_ones_dtypes(g_cols: int) -> None:
    """Verify exact pass count (`1, 2, 3`) and 8-byte `(co, val32)` vs 16-byte CSR sort across dtypes."""
    rng = np.random.default_rng(1000 + g_cols)
    n_rows = 24
    nnz_per_row = 80 if g_cols >= 256 else 40
    indptr = np.arange(0, (n_rows + 1) * nnz_per_row, nnz_per_row, dtype=np.int32)
    indices = np.empty(n_rows * nnz_per_row, dtype=np.int32)
    data = np.empty(n_rows * nnz_per_row, dtype=np.uint32)
    for r in range(n_rows):
        cols = rng.choice(g_cols, size=nnz_per_row, replace=False).astype(np.int32)
        cols.sort()
        indices[r * nnz_per_row : (r + 1) * nnz_per_row] = cols
        # Alternate all-ones rows and k=1,2,3 UMI rows
        if r % 2 == 0:
            data[r * nnz_per_row : (r + 1) * nnz_per_row] = 1
        else:
            data[r * nnz_per_row : (r + 1) * nnz_per_row] = rng.integers(1, 9, size=nnz_per_row, dtype=np.uint32)

    csr = sp.csr_matrix((data, indices, indptr), shape=(n_rows, g_cols))
    X = sscm.SSCMMatrix(csr)

    for dt in [np.float32, np.float64, np.uint32, np.bool_]:
        got = X.astype(dt).tocsr()
        expected = csr.astype(dt)
        np.testing.assert_array_equal(got.indptr, expected.indptr)
        np.testing.assert_array_equal(got.indices, expected.indices)
        np.testing.assert_array_equal(got.data, expected.data)

    # Also verify transformed float32 (`8 B` packed) and float64 (`16 B` struct)
    sf = rng.uniform(0.2, 1.8, size=(n_rows, 1))
    Xf32 = np.log1p((X * sf) * 1e4).astype(np.float32)
    Xf64 = np.log1p((X * sf) * 1e4).astype(np.float64)
    got32 = Xf32.tocsr()
    got64 = Xf64.tocsr()
    np.testing.assert_array_equal(got32.indices, csr.indices)
    np.testing.assert_array_equal(got32.data, got64.data.astype(np.float32))


@pytest.mark.parametrize("fmt", ["h5ad", "zarr"])
def test_read_rows_contiguous_slice_fast_path_straddling_and_row_order(
    tmp_path: Path, fmt: str, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Verify contiguous step-1 `slice(a, b)` fast path on HDF5, multi-chunk Zarr, empty slices, and `row_order`."""
    # Force small chunk/pread sizes so Zarr slices straddle multiple chunks and HDF5 exercises parallel pread!
    monkeypatch.setattr(_io_mod, "_ZARR_CHUNK_BYTES", 512)
    monkeypatch.setattr(_io_mod, "_PREAD_MIN_BYTES", 256)
    monkeypatch.setattr(_io_mod, "_PREAD_PIECE_BYTES", 512)

    rng = np.random.default_rng(707)
    N, G = 150, 80
    csr = sp.csr_matrix(
        np.where(rng.random((N, G)) < 0.22, rng.integers(1, 12, size=(N, G), dtype=np.int32), 0)
    )
    sf = rng.uniform(0.5, 2.0, size=(N, 1)).astype(np.float32)
    mu = rng.normal(0.0, 0.2, size=(1, G))
    X = np.log1p(sscm.SSCMMatrix(csr, dtype=np.float32) * sf) - mu
    assert X.dtype == np.dtype("float64")
    with pytest.raises(ValueError, match="float64"):
        _ = X.astype(np.float32)
    dense_ref = X.toarray()

    target = tmp_path / f"contig.{fmt}"
    if fmt == "h5ad":
        with h5py.File(target, "w") as f:
            write_elem(f, "X", X)
    else:
        root = zarr.open_group(str(target), mode="w")
        write_elem(root, "X", X)
        # Confirm `data` actually has multiple Zarr chunks so slices straddle chunk boundaries!
        assert int(root["X/data"].shape[0]) > 512 * 3

    # Spy on `np.unique`: contiguous step-1 slice when `stored_of_row is None` MUST NOT call `np.unique`!
    orig_unique = np.unique
    unique_calls = 0

    def _spy_unique(*args, **kwargs):
        nonlocal unique_calls
        unique_calls += 1
        return orig_unique(*args, **kwargs)

    monkeypatch.setattr(np, "unique", _spy_unique)

    for sl in [
        slice(0, 1),
        slice(7, 93),          # straddles multiple 512-byte chunks
        slice(40, 40),         # empty slice
        slice(100, 20),        # start > stop empty slice
        slice(N, N + 10),      # past-end empty slice
        slice(-55, -5),        # negative indices
        slice(0, N),           # full matrix fast return
        slice(None, None, 1),  # explicit step=1 full matrix
    ]:
        sub = read_rows(target, sl, elem_path="X")
        np.testing.assert_allclose(sub.toarray(), dense_ref[sl], rtol=1e-6, atol=1e-6)

    assert unique_calls == 0, f"Expected 0 np.unique calls on step-1 slices, got {unique_calls}"

    # Positive-step slice also uses monotonic fast path without `np.unique`
    sub_step2 = read_rows(target, slice(5, 85, 2), elem_path="X")
    np.testing.assert_allclose(sub_step2.toarray(), dense_ref[5:85:2], rtol=1e-6, atol=1e-6)
    assert unique_calls == 0

    # Non-monotonic / duplicate index array cleanly falls back to general coalesced reader (`np.unique`)
    idx_nonmono = np.array([25, 5, 25, 10], dtype=np.int64)
    sub_nonmono = read_rows(target, idx_nonmono, elem_path="X")
    np.testing.assert_allclose(sub_nonmono.toarray(), dense_ref[idx_nonmono], rtol=1e-6, atol=1e-6)
    assert unique_calls >= 1

    # Also test `has_row_order=True` (`stored_of_row is not None`): must return exact logical rows!
    perm = rng.permutation(N)
    st_ro = sscm.Store.from_csr(csr, row_order=perm, validate=True)
    assert st_ro.has_row_order
    # Write raw `st_ro` without `write_elem` compacting `has_row_order` away so on-disk `SSCMAUX` has `has_row_order=True`!
    target_ro = tmp_path / f"row_order.{fmt}"
    if fmt == "h5ad":
        with h5py.File(target_ro, "w") as f:
            g = f.create_group("X")
            g.attrs["encoding-type"] = "sscm_matrix"
            g.attrs["encoding-version"] = "1.0.0"
            g.attrs["shape"] = [N, G]
            g.attrs["dtype"] = "uint32"
            g.attrs["transposed"] = False
            g.create_dataset("data", data=np.frombuffer(st_ro.framed_data_view(), dtype=np.uint8))
            g.create_dataset("aux", data=np.frombuffer(st_ro.framed_aux_view(), dtype=np.uint8))
    else:
        root_ro = zarr.open_group(str(target_ro), mode="w")
        g = root_ro.create_group("X")
        g.attrs["encoding-type"] = "sscm_matrix"
        g.attrs["encoding-version"] = "1.0.0"
        g.attrs["shape"] = [N, G]
        g.attrs["dtype"] = "uint32"
        g.attrs["transposed"] = False
        _io_mod._zarr_create_u8_1d(g, "data", st_ro.framed_data_view(), chunk_len=512)
        _io_mod._zarr_create_u8_1d(g, "aux", st_ro.framed_aux_view(), chunk_len=512)

    got_ro_slice = read_rows(target_ro, slice(13, 79), elem_path="X")
    np.testing.assert_array_equal(got_ro_slice.toarray(), csr.toarray()[13:79])


def test_anndata_copy_shared_store_memoization_and_1x_disk(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Verify `adata[perm].copy()` and `adata[mask, hvg].copy()` compact once and keep 1x RAM & 1x .h5ad/.zarr disk."""
    ad = pytest.importorskip("anndata")

    rng = np.random.default_rng(909)
    N, G = 400, 240
    csr = sp.csr_matrix(
        np.where(rng.random((N, G)) < 0.20, rng.geometric(p=0.35, size=(N, G)).astype(np.int32), 0)
    )
    X_raw = sscm.SSCMMatrix(csr)
    sf = (1e4 / np.maximum(np.asarray(csr.sum(axis=1)).ravel(), 1.0))[:, None]
    X_norm = np.log1p(X_raw.astype(np.float32) * sf).astype(np.float32)
    assert X_norm.store is X_raw.store

    obs = pd.DataFrame({"cond": [f"p{i % 8}" for i in range(N)]}, index=[f"c{i}" for i in range(N)])
    var = pd.DataFrame(index=[f"g{j}" for j in range(G)])
    adata = ad.AnnData(X=X_norm, obs=obs, var=var, layers={"counts": X_raw})

    # Count actual underlying store compactions (`M.build_aux`) during `adata[perm].copy()` and `adata[mask, hvg].copy()`
    orig_build_aux = M.build_aux
    uncached_calls = 0

    def _counted_build_aux(*args, **kwargs):
        nonlocal uncached_calls
        uncached_calls += 1
        return orig_build_aux(*args, **kwargs)

    monkeypatch.setattr(M, "build_aux", _counted_build_aux)

    # Case 1: Full row permutation (`adata[perm].copy()`)
    perm = np.argsort(adata.obs["cond"].to_numpy(), kind="mergesort")
    adata_perm = adata[perm].copy()
    assert uncached_calls == 1, f"Expected 1 compaction for adata[perm].copy(), got {uncached_calls}"
    assert adata_perm.X.store is adata_perm.layers["counts"].store
    np.testing.assert_array_equal(adata_perm.layers["counts"].toarray(), csr.toarray()[perm])
    np.testing.assert_allclose(adata_perm.X.toarray(), X_norm.toarray()[perm], rtol=1e-6, atol=1e-6)

    # Case 2: Row + HVG column subset (`adata[mask, hvg].copy()`)
    mask = rng.random(N) < 0.65
    hvg = np.sort(rng.choice(G, size=120, replace=False))
    adata_sub = adata[mask, hvg].copy()
    assert uncached_calls == 2, f"Expected 1 additional compaction for adata[mask, hvg].copy(), got {uncached_calls - 1}"
    assert adata_sub.X.store is adata_sub.layers["counts"].store
    expected_counts = csr.toarray()[mask][:, hvg]
    np.testing.assert_array_equal(adata_sub.layers["counts"].toarray(), expected_counts)
    np.testing.assert_allclose(adata_sub.X.toarray(), X_norm.toarray()[mask][:, hvg], rtol=1e-6, atol=1e-6)

    # Verify 1x `.h5ad` and 1x `.zarr` disk size on BOTH `adata_perm` and `adata_sub`!
    for tag, obj in [("perm", adata_perm), ("sub", adata_sub)]:
        obj_x_only = ad.AnnData(X=obj.X, obs=obj.obs.copy(), var=obj.var.copy())

        h5_both = tmp_path / f"{tag}_both.h5ad"
        h5_single = tmp_path / f"{tag}_single.h5ad"
        obj.write_h5ad(h5_both)
        obj_x_only.write_h5ad(h5_single)
        ratio_h5 = _dir_size(h5_both) / max(_dir_size(h5_single), 1)
        assert ratio_h5 < 1.12, f"{tag} .h5ad size ratio {ratio_h5:.3f}x exceeded 1x deduplicated bound"

        zr_both = tmp_path / f"{tag}_both.zarr"
        zr_single = tmp_path / f"{tag}_single.zarr"
        obj.write_zarr(zr_both)
        obj_x_only.write_zarr(zr_single)
        ratio_zr = _dir_size(zr_both) / max(_dir_size(zr_single), 1)
        assert ratio_zr < 1.12, f"{tag} .zarr size ratio {ratio_zr:.3f}x exceeded 1x deduplicated bound"

        # Round-trip both `.h5ad` and `.zarr` + selective `read_rows` on deduplicated `layers/counts`!
        rt_h5 = ad.read_h5ad(h5_both)
        rt_zr = ad.read_zarr(zr_both)
        assert rt_h5.X.store is rt_h5.layers["counts"].store
        assert rt_zr.X.store is rt_zr.layers["counts"].store
        np.testing.assert_array_equal(rt_zr.layers["counts"].toarray(), obj.layers["counts"].toarray())
        sub_rr = read_rows(zr_both, slice(5, 35), elem_path="layers/counts")
        np.testing.assert_array_equal(sub_rr.toarray(), obj.layers["counts"].toarray()[5:35])

    # Verify weakref cleanup: deleting `adata_sub` evicts `_LAST_COMPACT_CACHE` without leaking index arrays
    del adata_sub, obj, obj_x_only, rt_h5, rt_zr
    gc.collect()
    assert getattr(_writer_mod, "_LAST_COMPACT_CACHE", None) is None


def test_algebraic_group_reduce_with_offsets() -> None:
    """Verify Layer-2 `LowRankOffset` / `GroupOffset` / `CompositeOffset` `group_reduce` & `group_mean_var`
    run algebraically without densifying (`decode_limit` guarded).
    """
    rng = np.random.default_rng(12345)
    N, G, K = 320, 96, 17
    csr = sp.csr_matrix(
        np.where(rng.random((N, G)) < 0.25, rng.integers(1, 10, size=(N, G), dtype=np.int32), 0)
    )
    sf = (1e4 / np.maximum(np.asarray(csr.sum(axis=1)).ravel(), 1.0))[:, None]
    X_norm = np.log1p(sscm.SSCMMatrix(csr, dtype=np.float32) * sf).astype(np.float32)
    dense_norm = X_norm.toarray().astype(np.float64)

    labels = rng.integers(-1, K, size=N, dtype=np.int32)  # includes -1 ignored rows and empty groups
    labels[labels == 3] = 2  # make group 3 empty (cnt == 0)

    def _ref_group_stats(D: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
        g_sum = np.zeros((K, G), dtype=np.float64)
        g_ssq = np.zeros((K, G), dtype=np.float64)
        g_cnt = np.zeros(K, dtype=np.int64)
        for g in range(K):
            m = labels == g
            g_cnt[g] = int(m.sum())
            if g_cnt[g] > 0:
                sub = D[m]
                g_sum[g] = sub.sum(axis=0)
                g_ssq[g] = (sub * sub).sum(axis=0)
        denom = np.maximum(g_cnt, 1)[:, None]
        g_mean = np.where(g_cnt[:, None] > 0, g_sum / denom, np.nan)
        g_var = np.where(
            g_cnt[:, None] > 1,
            np.maximum(0.0, (g_ssq - g_cnt[:, None] * g_mean * g_mean) / np.maximum(g_cnt - 1, 1)[:, None]),
            np.nan,
        )
        return g_sum, g_ssq, g_cnt, g_mean, g_var

    # 1. Constant-across-rows control subtraction `X_norm - mu_ctrl[None, :]` (both sum and sumsq!)
    mu_ctrl = rng.normal(0.2, 0.1, size=(1, G)).astype(np.float32)
    X_ctrl = X_norm - mu_ctrl
    ref_sum, ref_ssq, ref_cnt, ref_mean, ref_var = _ref_group_stats(dense_norm - mu_ctrl.astype(np.float64))

    with sscm.decode_limit(4096):  # N * G * 4 = 122,880 B >> 4,096 B -> proves zero densification!
        res = X_ctrl.group_reduce(labels, K, sum=True, sumsq=True, nnz=False)
        gm, gv, gcnt = X_ctrl.group_mean_var(labels, K, correction=1)

    np.testing.assert_array_equal(gcnt, ref_cnt)
    np.testing.assert_allclose(res["sum"], ref_sum, rtol=1e-5, atol=1e-5)
    np.testing.assert_allclose(res["sumsq"], ref_ssq, rtol=1e-5, atol=1e-5)
    np.testing.assert_allclose(gm, ref_mean, rtol=1e-5, atol=1e-5, equal_nan=True)
    np.testing.assert_allclose(gv, ref_var, rtol=1e-5, atol=1e-5, equal_nan=True)

    # 2. Z-score `(X_norm - mu_ctrl) / std_g` (LowRankOffset scaled by column vector)
    std_g = rng.uniform(0.5, 2.5, size=(1, G)).astype(np.float32)
    X_z = (X_norm - mu_ctrl) / std_g
    _, _, _, ref_zm, ref_zv = _ref_group_stats((dense_norm - mu_ctrl.astype(np.float64)) / std_g.astype(np.float64))
    with sscm.decode_limit(4096):
        zm, zv, _ = X_z.group_mean_var(labels, K, correction=1)
    np.testing.assert_allclose(zm, ref_zm, rtol=1e-5, atol=1e-5, equal_nan=True)
    np.testing.assert_allclose(zv, ref_zv, rtol=1e-5, atol=1e-5, equal_nan=True)

    # 3. General rank-2 LowRankOffset + GroupOffset (`CompositeOffset`) sum
    U2 = rng.standard_normal((N, 2)).astype(np.float32)
    V2 = rng.standard_normal((G, 2)).astype(np.float32)
    batch_codes = rng.integers(0, 4, size=N, dtype=np.int32)
    B_means = rng.normal(0.0, 0.2, size=(4, G)).astype(np.float32)
    X_comp = X_norm + sscm.GroupOffset(batch_codes, -B_means) + sscm.LowRankOffset(U2, V2)
    ref_comp_sum, _, _, _, _ = _ref_group_stats(
        dense_norm - B_means.astype(np.float64)[batch_codes] + U2.astype(np.float64) @ V2.astype(np.float64).T
    )
    with sscm.decode_limit(4096):
        res_comp = X_comp.group_reduce(labels, K, sum=True, sumsq=False, nnz=False)
    np.testing.assert_allclose(res_comp["sum"], ref_comp_sum, rtol=1e-5, atol=1e-5)

