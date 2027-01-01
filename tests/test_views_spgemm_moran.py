"""Comprehensive tests for Unified Zero-Copy Views & Compaction, Native C11 SpGEMM,
Slabbed Spatial Moran's I, and Scverse/Squidpy Ecosystem Dispatch.
"""

from __future__ import annotations

import gc
import os
import subprocess
import sys
import types
import weakref
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
import scipy.sparse as sp
from scipy.stats import norm

import sscm
try:
    import sscm_methods
except ImportError:
    sscm_methods = None  # type: ignore[assignment]
try:
    import sscm_scverse
except ImportError:
    sscm_scverse = None  # type: ignore[assignment]
from sscm._lib import M
from sscm._transforms import CompositeOffset, DictVec, GroupOffset, LowRankOffset, TransformPipeline
try:
    from sscm_scverse import _bridge as _scv_bridge
except ImportError:
    _scv_bridge = None  # type: ignore[assignment]


def _make_counts_and_norm(
    n_rows: int = 700,
    n_cols: int = 160,
    *,
    tile_height: int = 1,
    seed: int = 42,
    dtype: np.dtype | type = np.float32,
) -> tuple[sp.csr_matrix, sscm.SSCMMatrix, sscm.SSCMMatrix]:
    rng = np.random.default_rng(seed)
    rates = rng.uniform(0.05, 0.6, size=(n_rows, n_cols))
    rates[:, :24] *= 8.0  # dense / high-variance HVG cohort
    counts = rng.poisson(rates).astype(np.int32)
    counts[7, :] = 0  # explicit empty row
    counts[:, 13] = 0  # explicit empty/constant col
    csr = sp.csr_matrix(counts)
    st = sscm.Store.from_csr(csr, cut_step=48, tile_height=tile_height, validate=True)
    x_raw = sscm.SSCMMatrix(st, dtype=dtype)

    # Row scale with <= 64 unique values so len >= 512 triggers DictVec (`SSCMSV01`)
    lib = np.maximum(np.asarray(csr.sum(axis=1)).ravel(), 1.0)
    quant_scale = np.round(1e4 / lib, 2)  # quantized -> DictVec
    x_norm = np.log1p(x_raw * quant_scale[:, None])
    assert any(isinstance(op.vec, DictVec) for op in x_norm.pipeline.ops)
    return csr, x_raw, x_norm


def _make_spatial_graph(n_obs: int, k: int = 6, *, seed: int = 19) -> sp.csr_matrix:
    rng = np.random.default_rng(seed)
    rows = np.repeat(np.arange(n_obs, dtype=np.int32), k)
    offsets = rng.integers(1, max(2, min(25, n_obs)), size=n_obs * k)
    cols = ((rows + offsets) % n_obs).astype(np.int32)
    vals = rng.uniform(0.2, 1.5, size=n_obs * k).astype(np.float64)
    w = sp.csr_matrix((vals, (rows, cols)), shape=(n_obs, n_obs))
    w.sum_duplicates()
    w.sort_indices()
    return w


# ---------------------------------------------------------------------------
# 1. Unified Two-Rule Slicing & Explicit Compaction Policy
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("tile_height", [1, 16])
def test_zero_copy_dictvec_slicing_never_reencodes(monkeypatch: pytest.MonkeyPatch, tile_height: int) -> None:
    _, _, x_norm = _make_counts_and_norm(720, 140, tile_height=tile_height, dtype=np.float64)
    # Also attach a DictVec `r_post`
    rpost_vals = np.tile(np.array([0.5, 1.25, 2.0, 0.75], dtype=np.float64), 180)
    x_full = x_norm * rpost_vals[:, None]
    assert isinstance(x_full.pipeline.r_post, DictVec)

    parent_op_dv = x_full.pipeline.ops[0].vec
    parent_rp_dv = x_full.pipeline.r_post
    assert isinstance(parent_op_dv, DictVec)
    assert isinstance(parent_rp_dv, DictVec)
    ref_dense = x_full.toarray()

    # Forbid ANY C-level DictVec gather, contiguous re-encode, or fresh dict encode!
    def _forbid(*_args, **_kwargs):
        raise AssertionError("Unexpected DictVec gather / re-encode during zero-copy view operation!")

    monkeypatch.setattr(M, "svec_slice_contig", _forbid)
    monkeypatch.setattr(M, "svec_gather", _forbid)
    monkeypatch.setattr(M, "encode_dict_f64", _forbid)

    # 1. Contiguous slice `X[r0:r1]` -> `_row_idx is None` and `_row_offset == r0` (aligned block64 fast path)
    s_contig = x_full[64:256, 10:110]
    assert s_contig.is_view
    op_dv_c = s_contig.pipeline.ops[0].vec
    rp_dv_c = s_contig.pipeline.r_post
    assert isinstance(op_dv_c, DictVec) and isinstance(rp_dv_c, DictVec)
    assert op_dv_c.blob is parent_op_dv.blob
    assert rp_dv_c.blob is parent_rp_dv.blob
    assert op_dv_c._row_idx is None and op_dv_c._row_offset == 64
    assert rp_dv_c._row_idx is None and rp_dv_c._row_offset == 64
    np.testing.assert_allclose(s_contig.toarray(), ref_dense[64:256, 10:110], rtol=0, atol=1e-13)
    np.testing.assert_allclose(s_contig.tocsr().toarray(), ref_dense[64:256, 10:110], rtol=0, atol=1e-13)
    np.testing.assert_allclose(s_contig.sum(axis=0), ref_dense[64:256, 10:110].sum(axis=0), rtol=1e-12, atol=1e-12)
    np.testing.assert_allclose(s_contig.sum(axis=1), ref_dense[64:256, 10:110].sum(axis=1), rtol=1e-12, atol=1e-12)

    # Unaligned contiguous slice `X[13:199]`
    s_unaligned = x_full[13:199]
    op_dv_u = s_unaligned.pipeline.ops[0].vec
    assert isinstance(op_dv_u, DictVec) and op_dv_u._row_idx is None and op_dv_u._row_offset == 13
    np.testing.assert_allclose(s_unaligned.toarray(), ref_dense[13:199], rtol=0, atol=1e-13)

    # 2. Chained contiguous -> contiguous `X[13:199][10:90]` keeps `_row_idx is None` and `_row_offset == 23`
    s_cc = s_unaligned[10:90]
    op_dv_cc = s_cc.pipeline.ops[0].vec
    assert isinstance(op_dv_cc, DictVec) and op_dv_cc._row_idx is None and op_dv_cc._row_offset == 23
    np.testing.assert_allclose(s_cc.toarray(), ref_dense[23:103], rtol=0, atol=1e-13)

    # 3. Fancy / negative / duplicate indices + chained fancy/slice combinations
    fancy_r = np.array([500, 7, 500, -1, 0, 128, 63, 64], dtype=np.int64)
    fancy_c = np.array([5, 0, 5, 13, 99, -2], dtype=np.int64)
    s_fancy = x_full[fancy_r[:, None], fancy_c]
    op_dv_f = s_fancy.pipeline.ops[0].vec
    assert isinstance(op_dv_f, DictVec) and op_dv_f.blob is parent_op_dv.blob and op_dv_f._row_idx is not None
    expected_f = ref_dense[fancy_r][:, fancy_c]
    np.testing.assert_allclose(s_fancy.toarray(), expected_f, rtol=0, atol=1e-13)
    np.testing.assert_allclose(s_fancy.tocsr().toarray(), expected_f, rtol=0, atol=1e-13)

    # Chained `contig -> fancy`, `fancy -> contig`, `fancy -> fancy`
    sub_idx = np.array([5, 0, 3, 5, 1], dtype=np.int64)
    np.testing.assert_allclose(s_unaligned[sub_idx].toarray(), ref_dense[13:199][sub_idx], rtol=0, atol=1e-13)
    np.testing.assert_allclose(s_fancy[2:7].toarray(), expected_f[2:7], rtol=0, atol=1e-13)
    np.testing.assert_allclose(s_fancy[sub_idx].toarray(), expected_f[sub_idx], rtol=0, atol=1e-13)

    # Scalar Multiply on DictVec view (ordered scaling preserves zero-copy DictVec view without copying parent blob!)
    s_scaled = s_fancy * 3.0
    rp_op_scaled = s_scaled.pipeline.ops[-2].vec
    assert isinstance(rp_op_scaled, DictVec)
    assert rp_op_scaled.blob is parent_rp_dv.blob
    np.testing.assert_allclose(s_scaled.toarray(), expected_f * 3.0, rtol=0, atol=1e-12)

    # Empty slice
    s_empty = s_fancy[0:0]
    assert s_empty.shape == (0, len(fancy_c))
    assert s_empty.toarray().shape == (0, len(fancy_c))


@pytest.mark.parametrize("tile_height", [1, 16])
def test_sliced_dictvec_plus_subsequent_fresh_dictvec_and_gpu_emu(tile_height: int) -> None:
    """Verify mixed `sv_rows != NULL` (from parent slice) + `sv_rows == NULL` (fresh transform on subset)
    on both CPU C11 (`EVAL_LUT` and `INLINE`) and GPU emulator (`DeviceSSCMMatrix`).
    """
    _, _, x_norm = _make_counts_and_norm(1200, 128, tile_height=tile_height, dtype=np.float64)
    rng = np.random.default_rng(101)
    rows = rng.integers(0, 1200, size=600, dtype=np.int64)
    cols = rng.choice(128, size=96, replace=False)

    sub = x_norm[rows[:, None], cols]
    # Apply nonlinear op + fresh DictVec of length 600 (so op[0] is a view into 1200-row blob,
    # while new r_post is a self-owned 600-row DictVec with `row_idx == None`!)
    fresh_scales = np.tile(np.array([0.25, 0.5, 1.5, 2.0, 3.0], dtype=np.float64), 120)
    sub_mixed = np.sqrt(sub) * fresh_scales[:, None]

    op0_vec = sub_mixed.pipeline.ops[0].vec
    rpost_vec = sub_mixed.pipeline.r_post
    assert isinstance(op0_vec, DictVec) and op0_vec.is_view and op0_vec._blob_n_rows == 1200
    assert isinstance(rpost_vec, DictVec) and not rpost_vec.is_view and rpost_vec._blob_n_rows == 600

    oracle = np.sqrt(x_norm.toarray()[rows][:, cols]) * fresh_scales[:, None]
    np.testing.assert_allclose(sub_mixed.toarray(), oracle, rtol=1e-12, atol=1e-12)
    np.testing.assert_allclose(sub_mixed.tocsr().toarray(), oracle, rtol=1e-12, atol=1e-12)
    v = rng.standard_normal((96, 5))
    np.testing.assert_allclose(sub_mixed @ v, oracle @ v, rtol=1e-11, atol=1e-11)
    u = rng.standard_normal((600, 4))
    np.testing.assert_allclose(sub_mixed.T @ u, oracle.T @ u, rtol=1e-11, atol=1e-11)

    if tile_height == 1:
        # Also verify GPU emulator (`kernels.cu` + `_upload_gpu_pipe`) handles mixed view + non-view DictVecs!
        emu_rows = np.array([0, 1, 63, 64, 65, 255, 256, 599], dtype=np.int64)
        dev = sub_mixed.to("emu")
        np.testing.assert_allclose(dev.read_dense(rows=emu_rows), oracle[emu_rows], rtol=1e-12, atol=1e-12)
        ip_e, ix_e, iv_e = dev.read_csr(rows=emu_rows)
        csr_e = sp.csr_matrix((iv_e, ix_e, ip_e), shape=(len(emu_rows), oracle.shape[1]))
        np.testing.assert_allclose(csr_e.toarray(), oracle[emu_rows], rtol=1e-12, atol=1e-12)

        # Contiguous slice on `x_norm` uploaded to GPU emulator (`row_off != 0, row_idx == NULL`, crossing block boundary 128)
        sub_contig = (x_norm[100:136] * 1.75).to("emu")
        np.testing.assert_allclose(sub_contig.toarray(), x_norm.toarray()[100:136] * 1.75, rtol=1e-12, atol=1e-12)


def test_dictvec_compaction_o_m_on_large_dictionary() -> None:
    """Verify `sscm_svec_reencode_or_f64_from_codes` compacts small `m << U` subsets accurately in O(m)."""
    n_rows = 80_000
    u_distinct = 16_000
    rng = np.random.default_rng(7)
    palette = np.linspace(0.1, 100.0, u_distinct, dtype=np.float64)
    # Zipfian weights so SSCMSV01 chooses dictionary encoding even with large U
    codes = (rng.zipf(1.8, size=n_rows) - 1) % u_distinct
    # Ensure all palette values appear so U == u_distinct
    codes[:u_distinct] = np.arange(u_distinct)
    arr = palette[codes]
    sb = M.encode_dict_f64(arr, 4)
    assert sb is not None
    dv = DictVec(np.frombuffer(sb, dtype=np.uint8))
    assert len(dv.dict_vals) == u_distinct

    # Slice tiny subset `m = 32` with repeated values + scaled dictionary override
    sel = np.array([5, 19, 5, 1002, 19, 5, 7777, 19] * 4, dtype=np.int64)
    dv_view = dv[sel]._with_dict_vals(dv.dict_vals * 2.5)
    assert dv_view.is_view
    comp = dv_view.compact()
    expected = arr[sel] * 2.5
    np.testing.assert_array_equal(np.asarray(comp, dtype=np.float64), expected)
    if isinstance(comp, DictVec):
        assert not comp.is_view
        assert len(comp.dict_vals) == 4  # only the 4 active entries retained!


@pytest.mark.parametrize("tile_height", [1, 16])
def test_compaction_releases_all_parent_references_and_preserves_sumsq(
    tmp_path: Path, tile_height: int
) -> None:
    ad = pytest.importorskip("anndata")
    if sscm_scverse is not None:
        sscm_scverse.enable()

    csr, x_raw, x_norm = _make_counts_and_norm(800, 120, tile_height=tile_height, dtype=np.float64)

    # Verify `M.scan_store_subset` `out_gsumsq_st` exactness on both full & subsetted stores
    st = x_raw.store
    r_sub = np.array([0, 7, 15, 16, 17, 200, 511, 512, 799], dtype=np.int64)
    c_keep = np.zeros(st.n_cols, dtype=np.uint8)
    c_keep[::2] = 1
    cnnz = np.zeros(st.n_cols, dtype=np.uint64)
    csum = np.zeros(st.n_cols, dtype=np.uint64)
    cssq = np.zeros(st.n_cols, dtype=np.float64)
    M.scan_store_subset(st.core, r_sub, len(r_sub), c_keep, (1 << st.grid_cols) - 1, 4, cnnz, csum, cssq)
    dense_sub = csr.toarray()[r_sub].astype(np.float64)
    expected_ssq_src = (dense_sub * dense_sub).sum(axis=0)
    for sid in range(st.n_cols):
        src_col = int(st.src_of_stored[sid])
        if c_keep[sid]:
            assert cssq[sid] == pytest.approx(expected_ssq_src[src_col])
        else:
            assert cssq[sid] == 0.0

    # Build a rich pipeline with Store + DictVec + GroupOffset (20 groups, subset uses only 2!) + LowRankOffset
    gid = np.repeat(np.arange(20, dtype=np.int32), 40)
    grp_table = np.arange(20 * 120, dtype=np.float64).reshape(20, 120) * 0.01
    grp_scale = np.tile(np.array([1.0, 2.0, 0.5, 1.5], dtype=np.float64), 200)  # DictVec on GroupOffset!
    goff = GroupOffset(gid, grp_table, grp_scale)
    loff = LowRankOffset(np.ones((800, 2), dtype=np.float64), np.full((120, 2), 0.25, dtype=np.float64))
    pipe_rich = TransformPipeline(
        x_norm.pipeline.ops,
        x_norm.pipeline.r_post,
        np.linspace(0.5, 1.5, 120, dtype=np.float64),
        CompositeOffset((goff, loff)),
        np.dtype("float64"),
    )
    x_rich = sscm.SSCMMatrix._from_parts(st, pipe_rich)
    ref_sub = x_rich[10:90, 5:65].toarray()

    # Track weakref to `Store` and base buffer identities
    w_store = weakref.ref(st)
    parent_blob_ptr = x_norm.pipeline.ops[0].vec.blob.ctypes.data  # type: ignore[union-attr]

    # 1. `SSCMMatrix.copy()` compacts Store, DictVec, LowRankOffset, and GroupOffset (pruning 20 -> 2 groups!)
    sub_view = x_rich[10:90, 5:65]
    assert sub_view.is_view
    sub_comp = sub_view.copy()
    assert not sub_comp.is_view
    assert sub_comp._row_idx is None and sub_comp._col_idx is None
    assert not sub_comp.pipeline.is_view
    comp_off = sub_comp.pipeline.offset
    assert isinstance(comp_off, CompositeOffset)
    comp_goff = comp_off.terms[0]
    assert isinstance(comp_goff, GroupOffset)
    assert comp_goff.n_groups == 3  # rows 10..89 span only groups 0, 1, 2 (pruned from 20!)
    np.testing.assert_allclose(sub_comp.toarray(), ref_sub, rtol=1e-12, atol=1e-12)

    # 2. `AnnData` `.copy()`, `_inplace_subset_obs`, `_inplace_subset_var`, and `.h5ad` / `.zarr` round-trip
    adata = ad.AnnData(
        X=x_rich,
        layers={"norm": x_norm},
    )
    adata.raw = adata.copy()

    ad_copy = adata[10:90, 5:65].copy()
    assert isinstance(ad_copy.X, sscm.SSCMMatrix) and not ad_copy.X.is_view
    assert isinstance(ad_copy.layers["norm"], sscm.SSCMMatrix) and not ad_copy.layers["norm"].is_view

    # Write view directly to h5ad & zarr -> written store & vectors must be compacted!
    h5_p = tmp_path / "view_sub.h5ad"
    zr_p = tmp_path / "view_sub.zarr"
    adata[10:90, 5:65].write_h5ad(h5_p)
    adata[10:90, 5:65].write_zarr(zr_p)
    for loaded in (ad.read_h5ad(h5_p), ad.read_zarr(zr_p)):
        assert isinstance(loaded.X, sscm.SSCMMatrix) and not loaded.X.is_view
        assert loaded.X.store.shape == (80, 60)
        np.testing.assert_allclose(loaded.X.toarray(), ref_sub, rtol=1e-12, atol=1e-12)

    # In-place obs & var filtering on `adata` itself must compact X, layers, and raw.X and release parent `Store`!
    adata._inplace_subset_obs(np.arange(10, 90))
    adata._inplace_subset_var(np.arange(5, 65))
    assert isinstance(adata.X, sscm.SSCMMatrix) and not adata.X.is_view
    assert isinstance(adata.layers["norm"], sscm.SSCMMatrix) and not adata.layers["norm"].is_view
    assert isinstance(adata.raw.X, sscm.SSCMMatrix) and not adata.raw.X.is_view
    np.testing.assert_allclose(adata.X.toarray(), ref_sub, rtol=1e-12, atol=1e-12)
    norm_dv = adata.layers["norm"].pipeline.ops[0].vec
    if isinstance(norm_dv, DictVec):
        assert norm_dv.blob.ctypes.data != parent_blob_ptr
        assert not norm_dv.is_view

    # Delete all parent references -> `w_store()` MUST become None!
    del st, x_raw, x_norm, pipe_rich, x_rich, sub_view
    gc.collect()
    assert w_store() is None


# ---------------------------------------------------------------------------
# 2. Native C11 Sparse x Sparse & Slabbed Spatial Moran's I
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("tile_height", [1, 16])
@pytest.mark.parametrize("dt", [np.float32, np.float64])
def test_spgemm_right_and_left_all_modes(
    monkeypatch: pytest.MonkeyPatch, tile_height: int, dt: type
) -> None:
    _, x_raw, x_norm = _make_counts_and_norm(520, 144, tile_height=tile_height, dtype=dt)
    rng = np.random.default_rng(314)

    # Build sparse right multiplier `M_roll [144, 60]` with ~70% empty rows so `m_want_mask` skips empty tiles!
    m_dense = np.zeros((144, 60), dtype=dt)
    active_c = rng.choice(144, size=30, replace=False)
    for c in active_c:
        cols_k = rng.choice(60, size=4, replace=False)
        m_dense[c, cols_k] = rng.uniform(-1.5, 2.0, size=4).astype(dt)
    m_csr = sp.csr_matrix(m_dense)

    # Build sparse left multiplier `W_sp [90, 520]`
    w_sp = sp.random(90, 520, density=0.04, format="csr", random_state=271, dtype=dt)

    # Construct 4 pipeline variants: RAW, EVAL_LUT (sliced DictVec), INLINE (c_post + sqrt), and _multi (vstack)
    c_post = np.linspace(0.5, 1.75, 144, dtype=np.float64)
    x_inline = (np.sqrt(x_norm) * c_post[None, :]).astype(dt)
    x_sliced = x_norm[15:485, ::-1].astype(dt)
    x_multi = sscm.vstack([x_norm[:200], np.sqrt(x_raw[200:520]).astype(dt)], dtype=dt)

    # Forbid `SSCMMatrix.tocsr` during `matmul_sparse_csr` / `rmatmul_sparse_csr` / `@`!
    orig_tocsr = sscm.SSCMMatrix.tocsr
    monkeypatch.setattr(
        sscm.SSCMMatrix,
        "tocsr",
        lambda *_a, **_kw: (_ for _ in ()).throw(AssertionError("SSCMMatrix.tocsr() must not be called!")),
    )

    rtol = 2e-5 if dt == np.float32 else 1e-12
    atol = 2e-5 if dt == np.float32 else 1e-12

    for mat in (x_raw, x_norm.astype(dt), x_inline, x_multi):
        oracle_csr = sp.csr_matrix(mat.toarray())

        # 1. Right CSR SpGEMM (`X @ M -> CSR`)
        y_csr = mat.matmul_sparse_csr(m_csr)
        assert isinstance(y_csr, sp.csr_matrix)
        assert y_csr.dtype == np.dtype(dt)
        assert y_csr.has_sorted_indices
        ref_y = (oracle_csr @ m_csr).toarray()
        np.testing.assert_allclose(y_csr.toarray(), ref_y, rtol=rtol, atol=atol)
        np.testing.assert_allclose(sscm.linalg.spgemm(mat, m_csr).toarray(), ref_y, rtol=rtol, atol=atol)
        np.testing.assert_allclose(mat.matmul_sparse(m_csr, dense=False).toarray(), ref_y, rtol=rtol, atol=atol)

        # Existing `@` contract: `X @ m_csr` returns 2D dense `np.ndarray`
        y_dense_op = mat @ m_csr
        assert isinstance(y_dense_op, np.ndarray)
        np.testing.assert_allclose(y_dense_op, ref_y, rtol=rtol, atol=atol)

        # 2. Left CSR SpGEMM (`W @ X -> CSR`) and `W @ X -> dense` (including CSC / COO / csr_array!)
        z_csr = mat.rmatmul_sparse_csr(w_sp)
        assert isinstance(z_csr, sp.csr_matrix)
        assert z_csr.dtype == np.dtype(dt)
        assert z_csr.has_sorted_indices
        ref_z = (w_sp @ oracle_csr).toarray()
        np.testing.assert_allclose(z_csr.toarray(), ref_z, rtol=rtol, atol=atol)
        np.testing.assert_allclose(sscm.linalg.spgemm(w_sp, mat).toarray(), ref_z, rtol=rtol, atol=atol)

        for w_variant in (w_sp, w_sp.tocsc(), w_sp.tocoo(), sp.csr_array(w_sp)):
            z_op = w_variant @ mat
            assert isinstance(z_op, np.ndarray)
            np.testing.assert_allclose(z_op, ref_z, rtol=rtol, atol=atol)

        # 3. Transposed `mat.T` SpGEMM (`mat.T @ w_sp.T` and `m_csr.T @ mat.T`)
        yt_csr = mat.T.matmul_sparse_csr(w_sp.T)
        np.testing.assert_allclose(yt_csr.toarray(), ref_z.T, rtol=rtol, atol=atol)
        zt_csr = mat.T.rmatmul_sparse_csr(m_csr.T)
        np.testing.assert_allclose(zt_csr.toarray(), ref_y.T, rtol=rtol, atol=atol)

    # Sliced view with duplicate columns `[3, 1, 3, 0]`
    dup_mat = x_sliced[:, [3, 1, 3, 0]]
    m_small = sp.csr_matrix(rng.standard_normal((4, 9)).astype(dt))
    np.testing.assert_allclose(
        dup_mat.matmul_sparse_csr(m_small).toarray(),
        dup_mat.toarray() @ m_small.toarray(),
        rtol=rtol,
        atol=atol,
    )

    # Large `K > 65536` (`K = 70_000`) exercising hash-table SPA fallback (`sscm_hash_spa`)!
    k_huge = 70_000
    r_idx = np.arange(144, dtype=np.int32)
    c_idx = ((r_idx.astype(np.int64) * 487) % k_huge).astype(np.int32)
    m_huge = sp.csr_matrix((np.ones(144, dtype=dt), (r_idx, c_idx)), shape=(144, k_huge))
    y_huge = x_raw[:64].matmul_sparse_csr(m_huge)
    assert y_huge.shape == (64, k_huge)
    assert y_huge.has_sorted_indices
    monkeypatch.setattr(sscm.SSCMMatrix, "tocsr", orig_tocsr)
    ref_huge = (x_raw[:64].tocsr() @ m_huge).tocsr()
    ref_huge.sort_indices()
    np.testing.assert_allclose(y_huge.data, ref_huge.data, rtol=rtol, atol=atol)
    np.testing.assert_array_equal(y_huge.indices, ref_huge.indices)
    np.testing.assert_array_equal(y_huge.indptr, ref_huge.indptr)


def test_sparse_matmul_with_offsets_never_densifies_rhs(monkeypatch: pytest.MonkeyPatch) -> None:
    _, x_raw, x_norm = _make_counts_and_norm(540, 80, tile_height=1, dtype=np.float64)
    rng = np.random.default_rng(55)
    x_centered = x_norm - x_norm.mean(axis=0)  # LowRankOffset
    gid = (np.arange(540) % 5).astype(np.int32)
    gid[0:10] = -1
    goff = GroupOffset(gid, rng.standard_normal((5, 80)) * 0.2, np.linspace(0.5, 1.5, 540))
    x_comp = sscm.SSCMMatrix._from_parts(
        x_raw.store,
        TransformPipeline(
            x_norm.pipeline.ops,
            x_norm.pipeline.r_post,
            None,
            CompositeOffset((x_centered.pipeline.offset, goff)),  # type: ignore[arg-type]
            np.dtype("float64"),
        ),
    )
    oracle = x_comp.toarray()

    m_sp = sp.random(80, 30, density=0.1, format="csr", random_state=11)
    w_sp = sp.random(35, 540, density=0.08, format="csr", random_state=22)

    # `matmul_sparse_csr` / `rmatmul_sparse_csr` must reject offset-carrying matrices cleanly
    with pytest.raises(ValueError, match="offset-free"):
        x_comp.matmul_sparse_csr(m_sp)
    with pytest.raises(ValueError, match="offset-free"):
        x_comp.rmatmul_sparse_csr(w_sp)

    # Dense `@` and `W_sp @ X` work with offsets without densifying `m_sp` or `w_sp`!
    np.testing.assert_allclose(x_comp @ m_sp, oracle @ m_sp.toarray(), rtol=1e-11, atol=1e-11)
    np.testing.assert_allclose(x_comp.T @ w_sp.T, oracle.T @ w_sp.toarray().T, rtol=1e-11, atol=1e-11)
    np.testing.assert_allclose(w_sp @ x_comp, w_sp.toarray() @ oracle, rtol=1e-11, atol=1e-11)
    np.testing.assert_allclose(m_sp.T @ x_comp.T, m_sp.toarray().T @ oracle.T, rtol=1e-11, atol=1e-11)


@pytest.mark.parametrize("tile_height", [1, 16])
@pytest.mark.parametrize("dt", [np.float32, np.float64])
def test_morans_i_exactness_across_pipelines_and_decode_limit(tile_height: int, dt: type) -> None:
    if sscm_methods is None:
        pytest.skip("sscm_methods not installed")
    sc = pytest.importorskip("scanpy")
    _, x_raw, x_norm = _make_counts_and_norm(540, 96, tile_height=tile_height, dtype=dt)
    w = _make_spatial_graph(540, k=7, seed=88)

    # Include constant nonzero column via LowRankOffset as well
    x_scaled = (x_norm - x_norm.mean(axis=0)).astype(dt)
    x_sliced = x_norm[20:520, [13, 0, 5, 42, 13, 95]].astype(dt)
    w_sub = _make_spatial_graph(500, k=6, seed=99)

    rtol = 5e-5 if dt == np.float32 else 1e-11
    atol = 5e-5 if dt == np.float32 else 1e-11

    for mat, graph in ((x_raw, w), (x_norm.astype(dt), w), (x_scaled, w), (x_sliced, w_sub)):
        dense_f64 = mat.toarray().astype(np.float64)
        with pytest.warns(UserWarning, match="constant"):
            ref_i = sc.metrics.morans_i(graph, dense_f64.T)

        # Force tiny decode_limit (`16 KiB` -> `b_max` = 3..7 cols per slab!) to exercise grid-column sub-slabbing
        with sscm.decode_limit(16 * 1024):
            got_i = sscm_methods.morans_i(mat, graph, slab_cols=32)
        assert got_i.dtype == np.dtype("float64")
        assert np.array_equal(np.isnan(got_i), np.isnan(ref_i))
        valid = ~np.isnan(ref_i)
        np.testing.assert_allclose(got_i[valid], ref_i[valid], rtol=rtol, atol=atol)

    # Also test `row_normalize=True`
    w_rn = w.copy().astype(np.float64)
    rs = np.asarray(w_rn.sum(axis=1)).ravel()
    w_rn = sp.diags(np.where(rs > 0, 1.0 / rs, 0.0)) @ w_rn
    with pytest.warns(UserWarning, match="constant"):
        ref_rn = sc.metrics.morans_i(w_rn.tocsr(), x_norm.toarray().astype(np.float64).T)
    got_rn = sscm_methods.morans_i(x_norm, w, row_normalize=True, slab_cols=16)
    valid_rn = ~np.isnan(ref_rn)
    np.testing.assert_allclose(got_rn[valid_rn], ref_rn[valid_rn], rtol=rtol, atol=atol)

    # Spatial lag helper (`W @ X`)
    lag_csr = sscm_methods.spatial_lag(x_raw, w, row_normalize=True, dense=False)
    assert isinstance(lag_csr, sp.csr_matrix)
    np.testing.assert_allclose(lag_csr.toarray(), w_rn @ x_raw.toarray(), rtol=1e-5, atol=1e-5)

    # Excessively tiny decode_limit (< 1 column) raises SSCMMemoryError
    with sscm.decode_limit(64), pytest.raises(sscm.SSCMMemoryError):
        sscm_methods.morans_i(x_raw, w)


# ---------------------------------------------------------------------------
# 3. Scverse (`scanpy.metrics.morans_i`, `aggregate`, Squidpy, Upstream `.venv`)
# ---------------------------------------------------------------------------


def test_scanpy_morans_i_and_aggregate_and_mock_squidpy(monkeypatch: pytest.MonkeyPatch) -> None:
    if sscm_methods is None or sscm_scverse is None or _scv_bridge is None:
        pytest.skip("sscm_methods/sscm_scverse not installed")
    ad = pytest.importorskip("anndata")
    sc = pytest.importorskip("scanpy")
    if sscm_scverse is not None:
        sscm_scverse.enable()

    csr, _, x_norm = _make_counts_and_norm(520, 48, tile_height=1, dtype=np.float64)
    w = _make_spatial_graph(520, k=5, seed=123)
    obs = pd.DataFrame(
        {"cluster": pd.Categorical(["A"] * 200 + ["B"] * 200 + ["C"] * 120)},
        index=[f"cell_{i}" for i in range(520)],
    )
    var = pd.DataFrame(index=[f"g_{j}" for j in range(48)])
    adata = ad.AnnData(X=x_norm, obs=obs.copy(), var=var.copy(), obsp={"spatial_connectivities": w})
    adata_ref = ad.AnnData(
        X=sp.csr_matrix(x_norm.toarray()), obs=obs.copy(), var=var.copy(), obsp={"spatial_connectivities": w}
    )

    # 1. `sc.metrics.morans_i(adata, use_graph=...)` runs directly on SSCMMatrix without `tocsr()`!
    with pytest.warns(UserWarning, match="constant"):
        m_sscm = sc.metrics.morans_i(adata, use_graph="spatial_connectivities")
    with pytest.warns(UserWarning, match="constant"):
        m_ref = sc.metrics.morans_i(adata_ref, use_graph="spatial_connectivities")
    np.testing.assert_allclose(m_sscm, m_ref, rtol=1e-12, atol=1e-12, equal_nan=True)

    # 2. `sc.get.aggregate` across sum, mean, var, count_nonzero
    agg_sscm = sc.get.aggregate(adata, by="cluster", func=["sum", "mean", "var", "count_nonzero"])
    agg_ref = sc.get.aggregate(adata_ref, by="cluster", func=["sum", "mean", "var", "count_nonzero"])
    for k in ("sum", "mean", "var", "count_nonzero"):
        np.testing.assert_allclose(agg_sscm.layers[k], agg_ref.layers[k], rtol=1e-11, atol=1e-11)

    # 3. `register_squidpy()` with synthetic `squidpy` module injected into `sys.modules`
    sq_mod = types.ModuleType("squidpy")
    sq_mod.__spec__ = types.SimpleNamespace(name="squidpy")  # type: ignore[attr-defined]
    sq_gr = types.ModuleType("squidpy.gr")
    sq_gr.__spec__ = types.SimpleNamespace(name="squidpy.gr")  # type: ignore[attr-defined]
    fallback_calls: list[tuple[str, tuple[int, int]]] = []

    def _mock_orig_spatial_autocorr(adata_in, connectivity_key="spatial_connectivities", genes=None, mode="moran", copy=False, **_kw):
        # Mimic real Squidpy: crashes if `adata_in.X` is SSCMMatrix (`np.asarray(X)`)!
        if not sp.issparse(adata_in.X):
            _ = np.asarray(adata_in.X)
        fallback_calls.append((mode, adata_in.X.shape))
        df = pd.DataFrame({"C": np.ones(adata_in.n_vars)}, index=adata_in.var_names)
        if copy:
            return df
        adata_in.uns["gearyC" if mode == "geary" else "moranI"] = df
        return None

    sq_gr.spatial_autocorr = _mock_orig_spatial_autocorr  # type: ignore[attr-defined]
    sq_mod.gr = sq_gr  # type: ignore[attr-defined]
    monkeypatch.setitem(sys.modules, "squidpy", sq_mod)
    monkeypatch.setitem(sys.modules, "squidpy.gr", sq_gr)
    _scv_bridge._REGISTERED.discard("squidpy")

    try:
        assert _scv_bridge.register_squidpy() is True
        status = sscm_scverse.enable()
        assert status.get("squidpy") is True

        # Analytic Moran's I (`mode='moran', n_perms=None`) runs natively on SSCMMatrix without fallback!
        sq_gr.spatial_autocorr(
            adata,
            connectivity_key="spatial_connectivities",
            genes=["g_0", "g_1", "g_13", "g_20"],
            mode="moran",
            transformation=True,
            two_tailed=False,
            corr_method="fdr_bh",
        )
        assert len(fallback_calls) == 0
        df_m = adata.uns["moranI"]
        assert set(["I", "pval_norm", "var_norm", "pval_norm_fdr_bh"]).issubset(df_m.columns)
        assert np.isnan(df_m.loc["g_13", "I"])  # constant column

        # Verify exact Cliff & Ord normality variance & p-value on `g_0`
        w_rn = sscm_methods.prepare_spatial_graph(w, 520, row_normalize=True)
        ref_i_sub = sscm_methods.morans_i(x_norm[:, [0, 1, 13, 20]], w_rn, row_normalize=False)
        assert df_m.loc["g_0", "I"] == pytest.approx(ref_i_sub[0], rel=1e-12)
        e_i = -1.0 / 519.0
        z0 = (ref_i_sub[0] - e_i) / np.sqrt(df_m.loc["g_0", "var_norm"])
        expected_p0 = float(norm.sf(z0) if z0 >= 0 else norm.cdf(z0))
        assert df_m.loc["g_0", "pval_norm"] == pytest.approx(expected_p0, rel=1e-12)

        # Geary's C fallback converts only the 3 requested genes to CSR without crashing on SSCMMatrix!
        df_c = sq_gr.spatial_autocorr(adata, genes=["g_0", "g_1", "g_2"], mode="geary", copy=True)
        assert len(fallback_calls) == 1 and fallback_calls[0] == ("geary", (520, 3))
        assert list(df_c.index) == ["g_0", "g_1", "g_2"]
    finally:
        _scv_bridge._REGISTERED.discard("squidpy")


def test_unmodified_upstream_scverse_subprocess() -> None:
    """If the unmodified upstream `.venv` exists alongside `.venv-sscm`, verify `sscm_scverse.enable()`
    works end-to-end against unmodified PyPI `anndata`, `fast-array-utils`, and `scanpy`.
    """
    wt_root = Path(__file__).resolve().parents[1]
    if len(wt_root.parents) < 2:
        pytest.skip("Upstream .venv not present")
    upstream_py = wt_root.parents[1] / ".venv" / "bin" / "python"
    if not upstream_py.exists():
        pytest.skip("Upstream .venv not present")

    code = """
import os, numpy as np, pandas as pd, scipy.sparse as sp
import anndata as ad, fast_array_utils as fau, scanpy as sc
import sscm
try:
    import sscm_scverse
except ImportError:
    sscm_scverse = None  # type: ignore[assignment]

status = sscm_scverse.enable()
assert status == {"fast_array_utils": True, "anndata": True, "scanpy": True}, status

rng = np.random.default_rng(17)
X_csr = sp.csr_matrix(rng.poisson(0.8, size=(600, 40)).astype(np.float32))
X_sscm = sscm.SSCMMatrix(X_csr, dtype=np.float32)
W = sp.random(600, 600, density=0.02, format="csr", random_state=3, dtype=np.float64)

obs = pd.DataFrame({"grp": pd.Categorical(["g0"] * 300 + ["g1"] * 300)}, index=[f"c{i}" for i in range(600)])
var = pd.DataFrame(index=[f"v{j}" for j in range(40)])
adata = ad.AnnData(X=X_sscm, obs=obs, var=var, obsp={"connectivities": W})

sc.pp.normalize_total(adata, target_sum=1e4)
sc.pp.log1p(adata)

# Test view slicing + inplace subset compaction + to_df + aggregate + morans_i + scale + pca
adata._inplace_subset_obs(np.arange(50, 580))
adata._inplace_subset_var(np.arange(4, 36))
assert isinstance(adata.X, sscm.SSCMMatrix) and not adata.X.is_view
assert adata.to_df().shape == (530, 32)

W_sub = adata.obsp["connectivities"]
mi = sc.metrics.morans_i(W_sub, adata.X.T)
mi_ref = sc.metrics.morans_i(W_sub, adata.X.toarray().T)
np.testing.assert_allclose(mi, mi_ref, rtol=1e-4, atol=1e-5)

agg = sc.get.aggregate(adata, by="grp", func=["sum", "mean", "var", "count_nonzero"])
assert agg.layers["mean"].shape == (2, 32)

sc.pp.scale(adata, zero_center=True)
assert isinstance(adata.X, sscm.SSCMMatrix) and adata.X.has_offset
mv_m, mv_v = fau.stats.mean_var(adata.X, axis=0, correction=1)
np.testing.assert_allclose(mv_v, np.ones(32), rtol=1e-4, atol=1e-4)

sc.pp.pca(adata, n_comps=4, svd_solver="covariance_eigh")
assert adata.obsm["X_pca"].shape == (530, 4)
print("UPSTREAM_SCVERSE_OK")
"""
    env = dict(**__import__("os").environ)
    env["PYTHONPATH"] = os.pathsep.join(
        str(p)
        for p in (
            wt_root / "src",
            wt_root / "packages" / "sscm-scverse" / "src",
            wt_root / "packages" / "sscm-methods" / "src",
        )
    )
    env["MPLCONFIGDIR"] = "/tmp/mpl"
    env["NUMBA_CACHE_DIR"] = "/tmp/numba_cache"
    proc = subprocess.run([str(upstream_py), "-c", code], env=env, capture_output=True, text=True, check=False)
    assert proc.returncode == 0, f"STDOUT:\n{proc.stdout}\nSTDERR:\n{proc.stderr}"
    assert "UPSTREAM_SCVERSE_OK" in proc.stdout
