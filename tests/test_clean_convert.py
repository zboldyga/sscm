"""Comprehensive tests for the unified clean CSR/dense/view/batching architecture:
- Universal 1-pass `to_csr` across all row counts (`R <= 8192` and `R > 8192`)
- Monotone tile-run fast paths (0-sort single run, 2-way linear merge, insertion & uint16/uint32 radix sort)
- Unified 64-bit `(co << 32) | k` sorting & selective HVG tile value evaluation
- Per-`CoreStore` C-level refcounted `sscm_col_map` and stored-vector caches (zero global Python caches)
- Single-pass `slice_rect`, offset `toarray`, and C `pack_csr_tokens`
"""

from __future__ import annotations

import gc
import weakref

import numpy as np
import pytest
import scipy.sparse as sp

import sscm
from sscm._lib import M
from sscm._memory import SSCMMemoryError, decode_limit
from sscm._transforms import NonzeroOp, OP_FLOOR


def _make_random_counts(
    n_rows: int,
    n_cols: int,
    density: float = 0.08,
    seed: int = 42,
    high_vals: bool = True,
) -> sp.csr_matrix:
    rng = np.random.default_rng(seed)
    nnz = int(round(n_rows * n_cols * density))
    rows = rng.integers(0, n_rows, size=nnz, dtype=np.int32)
    cols = rng.integers(0, n_cols, size=nnz, dtype=np.int32)
    vals = rng.choice(
        np.array([1, 1, 1, 2, 3, 5, 12, 70, 250] if high_vals else [1, 1, 2, 4], dtype=np.int32),
        size=nnz,
    )
    coo = sp.coo_matrix((vals, (rows, cols)), shape=(n_rows, n_cols), dtype=np.int32)
    csr = coo.tocsr()
    csr.sum_duplicates()
    csr.sort_indices()
    return csr


def _assert_canonical_csr_matches_dense(
    csr: sp.csr_matrix, expected_dense: np.ndarray, *, rtol: float = 0.0, atol: float = 0.0
) -> None:
    assert isinstance(csr, sp.csr_matrix)
    assert csr.shape == expected_dense.shape
    assert csr.dtype == expected_dense.dtype
    assert csr.indptr.flags.c_contiguous and csr.indptr.flags.writeable
    assert csr.indices.flags.c_contiguous and csr.indices.flags.writeable
    assert csr.data.flags.c_contiguous and csr.data.flags.writeable
    assert len(csr.indptr) == csr.shape[0] + 1
    assert int(csr.indptr[0]) == 0
    assert int(csr.indptr[-1]) == len(csr.indices) == len(csr.data)
    diffs = np.diff(csr.indptr)
    assert np.all(diffs >= 0)
    for r in range(csr.shape[0]):
        s0, s1 = int(csr.indptr[r]), int(csr.indptr[r + 1])
        row_idx = csr.indices[s0:s1]
        if len(row_idx) > 0:
            assert int(row_idx[0]) >= 0 and int(row_idx[-1]) < csr.shape[1]
            if len(row_idx) > 1:
                assert np.all(row_idx[1:] > row_idx[:-1])

    got = csr.toarray()
    if expected_dense.dtype.kind == "f":
        np.testing.assert_allclose(got, expected_dense, rtol=rtol, atol=atol)
    else:
        np.testing.assert_array_equal(got, expected_dense)


def _two_pass_csr(mat: sscm.SSCMMatrix) -> sp.csr_matrix:
    """Explicitly invoke the 2-pass `to_csr_indptr` + `to_csr_fill` C kernels for bit-exact comparison."""
    R, C = mat.shape
    cv = mat._core_view()
    nz_only = mat._pipe.eval_mode != M.EVAL_RAW
    c_dt, ok_tag = mat._resolve_out_kind(mat.dtype)
    indptr = np.empty(R + 1, dtype=np.int64)
    nnz = int(M.to_csr_indptr(cv, nz_only, 4, indptr))
    indices = np.empty(nnz, dtype=np.int32)
    data = np.empty(nnz, dtype=c_dt)
    if nnz > 0:
        M.to_csr_fill(cv, nz_only, indptr, indices, 0, data, ok_tag, 4)
    if c_dt != mat.dtype:
        data = data.astype(mat.dtype)
    return sp.csr_matrix((data, indices, indptr.astype(np.int32)), shape=(R, C))


@pytest.mark.parametrize("dtype", ["float32", "float64", "int32", "int64", "uint32", "uint64", "bool"])
@pytest.mark.parametrize("tile_height", [1, 16, 64])
def test_unified_csr_dtypes_and_tile_height(dtype: str, tile_height: int) -> None:
    csr_in = _make_random_counts(300, 420, density=0.11, seed=101)
    mat = sscm.SSCMMatrix(csr_in, dtype=dtype, tile_height=tile_height)

    rng = np.random.default_rng(202)
    sorted_cols = np.sort(rng.choice(420, size=150, replace=False))
    unsorted_cols = rng.permutation(420)[:180]
    dup_cols = np.array([17, 3, 17, 0, 419, 3, 17, 88], dtype=np.int64)
    row_sub = rng.choice(300, size=97, replace=False)

    for sub in (
        mat,
        mat[row_sub],
        mat[40:190],
        mat[:, sorted_cols],
        mat.slice_rect(row_sub, sorted_cols),
        mat[row_sub][:, unsorted_cols],
        mat[row_sub][:, dup_cols],
    ):
        got_csr = sub.tocsr()
        exp_dense = sub.toarray()
        _assert_canonical_csr_matches_dense(got_csr, exp_dense)
        ref_2p = _two_pass_csr(sub)
        np.testing.assert_array_equal(got_csr.indptr, ref_2p.indptr)
        np.testing.assert_array_equal(got_csr.indices, ref_2p.indices)
        np.testing.assert_array_equal(got_csr.data, ref_2p.data)


@pytest.mark.parametrize("tile_height", [1, 16, 64])
def test_eval_modes_zero_ops_and_empty_cells(tile_height: int) -> None:
    N, G = 260, 520
    csr_in = _make_random_counts(N, G, density=0.14, seed=303).tolil()
    # Explicitly force empty rows (row_nnz == 0) so row_scale == 0 on empty rows is exercised!
    csr_in[0, :] = 0
    csr_in[17, :] = 0
    csr_in[259, :] = 0
    csr_in = csr_in.tocsr()

    rng = np.random.default_rng(404)
    row_order = rng.permutation(N)
    raw = sscm.SSCMMatrix(csr_in, dtype=np.int32, tile_height=tile_height, row_order=row_order)

    row_tot = np.asarray(csr_in.sum(axis=1)).ravel().astype(np.float64)
    row_scale = np.where(row_tot > 0, 1e4 / np.maximum(row_tot, 1.0), 0.0)
    # Also test row_scale with an explicit zero on a NON-empty cell!
    row_scale_with_zero_nonempty = row_scale.copy()
    row_scale_with_zero_nonempty[5] = 0.0

    col_scale = rng.uniform(0.2, 2.5, size=G).astype(np.float64)
    c_post_zero = col_scale.copy()
    c_post_zero[::7] = 0.0
    r_post_zero = rng.uniform(0.5, 1.5, size=N).astype(np.float64)
    r_post_zero[::9] = 0.0

    m_lut_f32 = np.log1p((raw * row_scale[:, None]).astype(np.float32))
    m_lut_zero_nonempty = np.log1p((raw * row_scale_with_zero_nonempty[:, None]).astype(np.float32))
    m_lut_f64 = np.log1p(raw * row_scale[:, None]) * c_post_zero[None, :] * r_post_zero[:, None]
    m_inline = np.log1p((raw * col_scale[None, :]) * row_scale[:, None]) * c_post_zero[None, :]
    assert m_inline.pipeline.eval_mode == M.EVAL_INLINE

    m_gt = (raw > 2).astype(np.float32)
    p_floor = (raw * 0.4).pipeline.append_nonzero_op(NonzeroOp(OP_FLOOR), np.dtype("float32"))
    m_floor = sscm.SSCMMatrix._from_parts(raw.store, p_floor)

    hvg_sorted = np.sort(rng.choice(G, size=180, replace=False))
    hvg_unsorted = rng.permutation(G)[:160]
    dup_cols = np.array([10, 4, 10, 7, 14, 4, 0], dtype=np.int64)
    br = np.unique(np.concatenate([np.array([0, 5, 17, 259]), rng.choice(N, size=120, replace=False)]))

    for base_m in (m_lut_f32, m_lut_zero_nonempty, m_lut_f64, m_inline, m_gt, m_floor):
        for cols in (None, hvg_sorted, hvg_unsorted, dup_cols):
            sub = base_m[br] if cols is None else base_m.slice_rect(br, cols)
            csr = sub.tocsr()
            dense = sub.toarray()
            _assert_canonical_csr_matches_dense(csr, dense, rtol=1e-6, atol=1e-6)
            assert np.all(csr.data != 0)
            ref_2p = _two_pass_csr(sub)
            np.testing.assert_array_equal(csr.indptr, ref_2p.indptr)
            np.testing.assert_array_equal(csr.indices, ref_2p.indices)
            np.testing.assert_array_equal(csr.data, ref_2p.data)


def test_monotone_runs_sort_regimes_and_large_r_chunks() -> None:
    """Exercise 1-run, 2-run linear merge, >=3-run, cnt <= 64, uint16 radix, G_out > 65536, and R > 8192."""
    rng = np.random.default_rng(505)
    # 1. R = 9,600 > 8,192 across multiple 256-row worker chunks
    csr_large_r = _make_random_counts(9_600, 600, density=0.02, seed=506)
    mat_large_r = np.log1p(sscm.SSCMMatrix(csr_large_r, dtype=np.float32) * np.float32(1.25))
    hvg_200 = np.sort(rng.choice(600, size=200, replace=False))
    sub_large = mat_large_r[:, hvg_200]
    csr_got = sub_large.tocsr()
    ref_2p = _two_pass_csr(sub_large)
    np.testing.assert_array_equal(csr_got.indptr, ref_2p.indptr)
    np.testing.assert_array_equal(csr_got.indices, ref_2p.indices)
    np.testing.assert_array_equal(csr_got.data, ref_2p.data)

    # 2. Wide G_out = 70,000 + exact row counts spanning 0..320
    N = 64
    G_wide = 70_000
    target_cnts = [0, 1, 2, 15, 31, 32, 33, 48, 63, 64, 65, 80, 128, 320]
    rows_l, cols_l, vals_l = [], [], []
    for r in range(N):
        c_cnt = target_cnts[r % len(target_cnts)]
        if c_cnt > 0:
            chosen = rng.choice(G_wide, size=c_cnt, replace=False)
            rows_l.append(np.full(c_cnt, r, dtype=np.int32))
            cols_l.append(chosen.astype(np.int32))
            vals_l.append(rng.integers(1, 30, size=c_cnt, dtype=np.int32))
    csr_wide = sp.coo_matrix(
        (np.concatenate(vals_l), (np.concatenate(rows_l), np.concatenate(cols_l))),
        shape=(N, G_wide),
        dtype=np.int32,
    ).tocsr()

    mat_f32 = sscm.SSCMMatrix(csr_wide, dtype=np.float32)
    mat_f64 = np.log1p(mat_f32.astype(np.float64) * 1.5)
    rev_all = np.arange(G_wide - 1, -1, -1, dtype=np.int64)
    perm_200 = rng.permutation(G_wide)[:200]
    perm_2000 = rng.permutation(G_wide)[:2000]
    sorted_2000 = np.sort(perm_2000)

    for m in (mat_f32, mat_f64):
        for cols in (None, sorted_2000, rev_all, perm_200, perm_2000):
            sub = m if cols is None else m[:, cols]
            csr = sub.tocsr()
            _assert_canonical_csr_matches_dense(csr, sub.toarray())
            ref = _two_pass_csr(sub)
            np.testing.assert_array_equal(csr.indptr, ref.indptr)
            np.testing.assert_array_equal(csr.indices, ref.indices)
            np.testing.assert_array_equal(csr.data, ref.data)


def test_empty_slices_decode_limit_and_immutability_guards() -> None:
    csr_in = _make_random_counts(80, 120, density=0.05, seed=606)
    mat = sscm.SSCMMatrix(csr_in, dtype=np.float32)

    empty_r = mat[np.zeros(0, dtype=np.int64), :50]
    empty_c = mat[:20, np.zeros(0, dtype=np.int64)]
    empty_both = mat[:0, :0]
    empty_both_fancy = mat.slice_rect(np.zeros(0, dtype=np.int64), np.zeros(0, dtype=np.int64))
    zero_mat = sscm.SSCMMatrix(sp.csr_matrix((40, 60), dtype=np.int32), dtype=np.float32)

    for sub in (empty_r, empty_c, empty_both, empty_both_fancy, zero_mat, zero_mat[:15, 10:40]):
        csr = sub.tocsr()
        assert csr.nnz == 0
        _assert_canonical_csr_matches_dense(csr, sub.toarray())

    # Store framed view must remain strictly read-only
    framed = mat.store.framed_data_view()
    with pytest.raises((BufferError, TypeError, ValueError)):
        memoryview(framed)[0] = 0

    # Strict decode_limit raises SSCMMemoryError both on full columns and column subsets
    with decode_limit(64):
        with pytest.raises(SSCMMemoryError):
            _ = mat[:32].tocsr()
        with pytest.raises(SSCMMemoryError):
            _ = mat[:32, :60].tocsr()


def test_store_c_caches_mutation_safety_and_gc() -> None:
    rng = np.random.default_rng(707)
    csr_in = _make_random_counts(512, 800, density=0.06, seed=707)
    raw = sscm.SSCMMatrix(csr_in, dtype=np.int32)
    row_scale = rng.uniform(0.5, 2.0, size=512)
    col_scale = rng.uniform(0.3, 1.8, size=800)

    norm_mat = (np.log1p((raw * col_scale[None, :]) * row_scale[:, None]) * col_scale[None, :]).astype(np.float32)

    # _cached_core_view_f64 reuse
    cv_f64_1 = norm_mat._core_view(force_f64=True)
    cv_f64_2 = norm_mat._core_view(force_f64=True)
    cv_f32_1 = norm_mat._core_view(force_f64=False)
    assert cv_f64_1 is cv_f64_2
    assert cv_f64_1 is not cv_f32_1
    assert cv_f64_1.info()["vt"] == M.VT_F64
    assert cv_f32_1.info()["vt"] == M.VT_F32

    # Fresh writeable hvg copies hit C CoreStore col_map cache and stay immune to post-slice mutation
    hvg = np.sort(rng.choice(800, size=220, replace=False))
    hvg_mut = hvg.copy()
    sub1 = norm_mat.slice_rect(np.arange(64), hvg_mut)
    csr1 = sub1.tocsr()
    hvg_mut[:] = 0  # mutate caller array in place after slicing!
    sub2 = norm_mat.slice_rect(np.arange(64), hvg.copy())
    csr2 = sub2.tocsr()
    np.testing.assert_array_equal(csr1.indices, csr2.indices)
    np.testing.assert_array_equal(csr1.data, csr2.data)

    # Offset toarray parity
    np.testing.assert_allclose(norm_mat[100:220].toarray(), norm_mat.toarray()[100:220], rtol=1e-6, atol=1e-6)
    np.testing.assert_allclose(
        norm_mat[100:220, :300].toarray(order="F"), norm_mat.toarray()[100:220, :300], rtol=1e-6, atol=1e-6
    )

    # Store GC releases C caches cleanly with zero global references
    tmp_mat = sscm.SSCMMatrix(_make_random_counts(64, 128, seed=808), dtype=np.float32)
    st_ref = weakref.ref(tmp_mat.store)
    _ = tmp_mat[:, :32][:16].tocsr()
    del tmp_mat
    gc.collect()
    assert st_ref() is None


def test_dataloader_csr_dense_and_token_pack_parity() -> None:
    sscm_torch = pytest.importorskip("sscm_torch")
    SSCMDataLoader, SSCMDataset = sscm_torch.SSCMDataLoader, sscm_torch.SSCMDataset
    rng = np.random.default_rng(909)
    csr_in = _make_random_counts(520, 600, density=0.07, seed=909)
    row_scale = 1e4 / np.maximum(np.asarray(csr_in.sum(axis=1)).ravel(), 1.0)
    mat = np.log1p((sscm.SSCMMatrix(csr_in, dtype=np.float32) * row_scale[:, None]).astype(np.float32))
    hvg = np.sort(rng.choice(600, size=200, replace=False))
    ref_dense = mat[:, hvg].toarray()

    ds_csr = SSCMDataset(data=mat, cols=hvg, mode="csr", as_torch=False)
    ds_dense = SSCMDataset(data=mat, cols=hvg, mode="dense", as_torch=False)
    for _ in range(8):
        rows = rng.choice(520, size=64, replace=False)
        ip, idx, dat = ds_csr.__getitems__(rows)
        assert ip.dtype == np.int64
        batch_csr = sp.csr_matrix((dat, idx, ip), shape=(64, 200))
        batch_dense = ds_dense.__getitems__(rows)
        np.testing.assert_allclose(batch_csr.toarray(), ref_dense[rows], rtol=1e-6, atol=1e-6)
        np.testing.assert_allclose(batch_dense, ref_dense[rows], rtol=1e-6, atol=1e-6)

    # Verify token mode (both unpadded and max_tokens truncated) via C pack_csr_tokens
    for max_tok in (None, 12):
        loader_tok = SSCMDataLoader(
            dataset=mat,
            batch_size=64,
            shuffle=False,
            cols=hvg,
            mode="tokens",
            max_tokens=max_tok,
            residence="cpu",
            as_torch=False,
        )
        row_cursor = 0
        for tok_ids, tok_vals, lengths in loader_tok:
            B, W = tok_ids.shape
            exp_sub = mat.slice_rect(np.arange(row_cursor, row_cursor + B), hvg).tocsr()
            for b in range(B):
                s0, s1 = int(exp_sub.indptr[b]), int(exp_sub.indptr[b + 1])
                raw_ids = exp_sub.indices[s0:s1]
                raw_vals = exp_sub.data[s0:s1]
                L = min(len(raw_ids), max_tok) if max_tok is not None else len(raw_ids)
                assert int(lengths[b]) == L
                if L == len(raw_ids):
                    np.testing.assert_array_equal(tok_ids[b, :L], raw_ids)
                    np.testing.assert_allclose(tok_vals[b, :L], raw_vals, rtol=1e-6, atol=1e-6)
                elif L > 0:
                    top_ord = np.lexsort((raw_ids, -raw_vals))[:L]
                    np.testing.assert_array_equal(tok_ids[b, :L], raw_ids[top_ord])
                    np.testing.assert_allclose(tok_vals[b, :L], raw_vals[top_ord], rtol=1e-6, atol=1e-6)
                if L < W:
                    assert np.all(tok_ids[b, L:] == -1)
                    assert np.all(tok_vals[b, L:] == 0.0)
            row_cursor += B
        assert row_cursor == 520
