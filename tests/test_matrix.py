"""Behavioral unit tests for `SSCMMatrix`, indexing, `.copy()` compaction, `reindex`, `vstack`, and `hstack`."""

from __future__ import annotations

import gc
import warnings
import weakref

import numpy as np
import pytest
import scipy.sparse as sp

import sscm


def _rand_csr(seed: int, shape: tuple[int, int], density: float = 0.15) -> sp.csr_matrix:
    rng = np.random.default_rng(seed)
    mask = rng.random(shape) < density
    vals = rng.geometric(p=0.35, size=shape).astype(np.int32)
    return sp.csr_matrix(np.where(mask, vals, 0))


def test_strict_non_count_input_rejection():
    # Negative integer
    with pytest.raises(sscm.NonCountInputError):
        sscm.SSCMMatrix(np.array([[1, -1], [0, 2]], dtype=np.int32))
    # Catchable as both TypeError and ValueError per Decision 3
    with pytest.raises(TypeError):
        sscm.SSCMMatrix(sp.csr_matrix(np.array([[0.0, 1.25], [2.0, 0.0]], dtype=np.float32)))
    with pytest.raises(ValueError):
        sscm.SSCMMatrix(np.array([[0.0, np.nan], [1.0, 0.0]], dtype=np.float64))
    with pytest.raises(sscm.NonCountInputError):
        sscm.SSCMMatrix(np.array([[0.0, np.inf], [1.0, 0.0]], dtype=np.float64))
    with pytest.raises(sscm.NonCountInputError):
        sscm.SSCMMatrix(np.array([["1", "0"], ["0", "2"]], dtype=object))

    # Integral floats are accepted as raw counts. Only an explicit view requests floating output.
    f32_counts = sp.csr_matrix(np.array([[0.0, 3.0, 1.0], [12.0, 0.0, 2.0]], dtype=np.float32))
    X = sscm.SSCMMatrix(f32_counts)
    assert X.dtype == np.dtype("uint32")
    assert X.toarray().dtype == np.dtype("uint32")
    np.testing.assert_array_equal(X.toarray(), f32_counts.toarray())


def test_unsorted_duplicate_csr_and_dense_and_degenerate_shapes():
    # Build an uncanonical CSR with unsorted & duplicate column indices in the same row
    data = np.array([3, 5, 2, 7, 1, 4], dtype=np.int32)
    indices = np.array([4, 1, 4, 0, 2, 2], dtype=np.int32)
    indptr = np.array([0, 3, 6], dtype=np.int32)
    raw_csr = sp.csr_matrix((data, indices, indptr), shape=(2, 6))
    # Do NOT call sum_duplicates() on raw_csr before passing to SSCMMatrix!
    assert not raw_csr.has_sorted_indices

    X = sscm.SSCMMatrix(raw_csr, validate=True)
    expected = raw_csr.toarray()
    np.testing.assert_array_equal(X.toarray(), expected)
    assert X.nnz == int(np.count_nonzero(expected))
    np.testing.assert_array_equal(X.sum(axis=1), expected.sum(axis=1))
    np.testing.assert_array_equal(X.sum(axis=0), expected.sum(axis=0))

    # Dense streaming encoder & CSC/COO ingestion
    dense_big = _rand_csr(101, (300, 80), density=0.25).toarray()
    Xd = sscm.SSCMMatrix(dense_big, validate=True)
    np.testing.assert_array_equal(Xd.toarray(), dense_big)
    Xcsc = sscm.SSCMMatrix(sp.csc_matrix(dense_big))
    np.testing.assert_array_equal(Xcsc.tocsc().toarray(), dense_big)

    # Row-order physical permutation preserves exact logical row indexing
    perm = np.random.default_rng(77).permutation(300)
    Xp = sscm.SSCMMatrix(sp.csr_matrix(dense_big), row_order=perm, validate=True)
    assert Xp.store.has_row_order
    np.testing.assert_array_equal(Xp.toarray(), dense_big)
    np.testing.assert_array_equal(Xp.sum(axis=1), dense_big.sum(axis=1))

    # Degenerate & all-zero shapes
    for shape in [(0, 0), (0, 25), (25, 0), (30, 40)]:
        z = np.zeros(shape, dtype=np.uint16)
        Xz = sscm.SSCMMatrix(z, validate=True)
        assert Xz.shape == shape
        assert Xz.nnz == 0
        np.testing.assert_array_equal(Xz.toarray(), z)
        np.testing.assert_array_equal(Xz.tocsr().toarray(), z)


def test_indexing_duck_typing_guards_and_inplace_rebinding():
    csr = _rand_csr(202, (90, 70), density=0.18)
    arr = csr.toarray()
    X = sscm.SSCMMatrix(csr)

    # Explicit duck-typing guards required by Scverse integration
    with pytest.raises(TypeError, match="Implicit dense conversion"):
        _ = np.asarray(X)
    assert not hasattr(X, "data")
    assert not hasattr(X, "indices")
    assert not hasattr(X, "indptr")
    with pytest.raises(TypeError, match="item assignment"):
        X[0:5] = 0

    # Scalar, negative, slice, reversed slice, boolean mask, duplicate int arrays, outer, pointwise
    assert X[3, 7] == arr[3, 7]
    assert X[-2, -5] == arr[-2, -5]
    np.testing.assert_array_equal(X[10:50:3, ::-2].toarray(), arr[10:50:3, ::-2])

    rmask = (arr.sum(axis=1) % 2) == 0
    cmask = (arr.sum(axis=0) > 5)
    np.testing.assert_array_equal(X[rmask, cmask].toarray(), arr[rmask][:, cmask])

    r_dup = np.array([5, 0, 5, 89, 12, 0], dtype=np.int64)
    c_dup = np.array([69, 3, 3, 0, 14], dtype=np.int64)
    sub = X[r_dup, :][:, c_dup]
    np.testing.assert_array_equal(sub.toarray(), arr[r_dup][:, c_dup])
    np.testing.assert_array_equal(sub.tocsr().toarray(), arr[r_dup][:, c_dup])
    np.testing.assert_array_equal(sub.tocsc().toarray(), arr[r_dup][:, c_dup])
    np.testing.assert_array_equal(X[r_dup[:, None], c_dup].toarray(), arr[r_dup[:, None], c_dup])

    # Pointwise fancy indexing `X[rows_1d, cols_1d]`
    pts_r = np.array([0, 14, 89, 14, 33])
    pts_c = np.array([2, 69, 0, 69, 11])
    np.testing.assert_array_equal(X[pts_r, pts_c], arr[pts_r, pts_c])

    # Transposed `.T` indexing & operations
    XT = X.T
    assert XT.shape == (70, 90)
    np.testing.assert_array_equal(XT[c_dup, :][:, r_dup].toarray(), arr.T[c_dup][:, r_dup])
    np.testing.assert_array_equal(XT.sum(axis=0), arr.T.sum(axis=0))
    np.testing.assert_array_equal(XT.sum(axis=1), arr.T.sum(axis=1))

    # Whole-matrix in-place ops (`X /= s[:, None]`, `np.log1p(X, out=X)`) rebind `X` WITHOUT mutating `raw_alias`!
    raw_alias = X
    X_work = sscm.SSCMMatrix(X)  # shares `Store` with `raw_alias`
    assert X_work.store is raw_alias.store
    lib_size = np.maximum(arr.sum(axis=1, keepdims=True), 1).astype(np.float64)
    X_work /= lib_size
    np.log1p(X_work, out=X_work)
    # `raw_alias` is untouched raw counts!
    assert raw_alias.is_raw
    np.testing.assert_array_equal(raw_alias.toarray(), arr)
    np.testing.assert_allclose(X_work.toarray(), np.log1p(arr / lib_size), rtol=1e-13, atol=1e-13)


def test_copy_compacts_view_and_releases_parent_store_ram():
    csr = _rand_csr(303, (400, 160), density=0.2)
    arr = csr.toarray()
    parent = sscm.SSCMMatrix(csr, dtype=np.float32) * 2.0
    parent_store_ref = weakref.ref(parent.store)

    r_keep = np.array([350, 10, 10, 42, 199], dtype=np.int64)
    c_keep = np.array([120, 4, 4, 0, 88, 159], dtype=np.int64)
    view = np.log1p(parent[r_keep, :][:, c_keep])
    assert view.is_view
    assert view.store is parent.store

    compacted = view.copy()
    assert not compacted.is_view
    assert compacted.store is not parent.store
    assert compacted.store.shape == (len(r_keep), len(c_keep))
    assert compacted.store.nbytes < parent.store.nbytes // 10

    expected = np.log1p(arr[r_keep][:, c_keep].astype(np.float32) * np.float32(2.0))
    np.testing.assert_allclose(compacted.toarray(), expected, rtol=1e-6, atol=1e-6)

    # Dropping `parent` and `view` immediately frees the parent `Store`!
    del parent, view
    gc.collect()
    assert parent_store_ref() is None


def test_reindex_rows_and_cols_with_minus_one_zero_fill():
    csr = _rand_csr(404, (60, 45), density=0.2)
    arr = csr.toarray().astype(np.float64)
    rng = np.random.default_rng(405)
    r_w = rng.uniform(0.5, 2.0, size=(60, 1))
    c_w = rng.uniform(0.4, 1.7, size=(1, 45))
    mu = rng.normal(0.0, 0.3, size=(1, 45))

    X = np.log1p(sscm.SSCMMatrix(csr, dtype=np.float64) * r_w) * c_w - mu
    ref = np.log1p(arr * r_w) * c_w - mu

    # Column reindex with `-1` zero columns, permutation, and duplicates
    col_indexer = np.array([10, -1, 0, 44, -1, 10, 7], dtype=np.int64)
    X_rc = X.reindex(col_indexer, axis=1)
    expected_c = np.zeros((60, len(col_indexer)), dtype=np.float64)
    valid_c = col_indexer >= 0
    expected_c[:, valid_c] = ref[:, col_indexer[valid_c]]
    np.testing.assert_allclose(X_rc.toarray(), expected_c, rtol=1e-12, atol=1e-12)

    # Row reindex with `-1` zero rows and duplicates
    row_indexer = np.array([-1, 59, 0, -1, 12, 59], dtype=np.int64)
    X_rr = X_rc.reindex(row_indexer, axis=0)
    expected_rc = np.zeros((len(row_indexer), len(col_indexer)), dtype=np.float64)
    valid_r = row_indexer >= 0
    expected_rc[valid_r, :] = expected_c[row_indexer[valid_r], :]
    np.testing.assert_allclose(X_rr.toarray(), expected_rc, rtol=1e-12, atol=1e-12)


def test_vstack_shared_core_coalescing_and_interleaved_multi_formula_dispatch():
    rng = np.random.default_rng(505)
    G = 80
    c1 = _rand_csr(51, (30, G), density=0.18)
    c2 = _rand_csr(52, (25, G), density=0.18)
    c3 = _rand_csr(53, (35, G), density=0.18)

    r1 = rng.uniform(0.5, 1.5, size=(30, 1))
    r2 = rng.uniform(0.5, 1.5, size=(25, 1))
    r3 = rng.uniform(0.5, 1.5, size=(35, 1))
    ctrl_a = rng.normal(0.0, 0.2, size=(1, G))
    ctrl_b = rng.normal(0.0, 0.2, size=(1, G))

    # 1. Shared `phi_core` (`log1p(X * r)`) + distinct control-mean offsets (with `ctrl_a` reused on s1 & s3!)
    s1 = np.log1p(sscm.SSCMMatrix(c1, dtype=np.float64) * r1) - ctrl_a
    s2 = np.log1p(sscm.SSCMMatrix(c2, dtype=np.float64) * r2) - ctrl_b
    s3 = np.log1p(sscm.SSCMMatrix(c3, dtype=np.float64) * r3) - ctrl_a

    stacked_shared = sscm.vstack([s1, s2, s3])
    # Coalesced into ONE single-pipeline SSCMMatrix with a 2-row deduplicated GroupOffset!
    assert stacked_shared._multi is None
    assert isinstance(stacked_shared.pipeline.offset, sscm.GroupOffset)
    assert stacked_shared.pipeline.offset.n_groups == 2
    ref_shared = np.vstack([s1.toarray(), s2.toarray(), s3.toarray()])
    np.testing.assert_allclose(stacked_shared.toarray(), ref_shared, rtol=1e-12, atol=1e-12)

    # 2. Non-contiguous interleaved formulas: `[s1: log1p, m2: sqrt, s3: log1p]` -> `P == 2` pipelines!
    m2 = np.sqrt(sscm.SSCMMatrix(c2, dtype=np.float64) * r2) - ctrl_b
    stacked_multi = sscm.vstack([s1, m2, s3])
    assert stacked_multi._multi is not None
    assert stacked_multi._multi.n_pipes == 2

    ref_multi = np.vstack([s1.toarray(), m2.toarray(), s3.toarray()])
    np.testing.assert_allclose(stacked_multi.toarray(), ref_multi, rtol=1e-12, atol=1e-12)
    np.testing.assert_allclose(stacked_multi.sum(axis=0), ref_multi.sum(axis=0), rtol=1e-12, atol=1e-12)
    np.testing.assert_allclose(stacked_multi.sum(axis=1), ref_multi.sum(axis=1), rtol=1e-12, atol=1e-12)
    m_got, v_got = stacked_multi.mean_var(axis=0, correction=1)
    np.testing.assert_allclose(m_got, ref_multi.mean(axis=0), rtol=1e-11, atol=1e-11)
    np.testing.assert_allclose(v_got, ref_multi.var(axis=0, ddof=1), rtol=1e-11, atol=1e-11)

    D = rng.standard_normal((G, 4))
    U = rng.standard_normal((stacked_multi.shape[0], 3))
    np.testing.assert_allclose(stacked_multi @ D, ref_multi @ D, rtol=1e-11, atol=1e-11)
    np.testing.assert_allclose(U.T @ stacked_multi, U.T @ ref_multi, rtol=1e-11, atol=1e-11)

    # Shuffled batch row indexing across non-contiguous sections (exercises `M.bucket_rows_by_pipe`)
    batch_rows = np.array([75, 4, 40, 12, 33, 88, 4, 55], dtype=np.int64)
    sub_batch = stacked_multi[batch_rows]
    np.testing.assert_allclose(sub_batch.toarray(), ref_multi[batch_rows], rtol=1e-12, atol=1e-12)
    np.testing.assert_allclose(sub_batch.copy().toarray(), ref_multi[batch_rows], rtol=1e-12, atol=1e-12)

    # Batch touching ONLY formula A rows (`s1` `[0..29]` + `s3` `[55..89]`) collapses back to single-pipeline!
    only_a = stacked_multi[np.array([80, 2, 60, 15], dtype=np.int64)]
    assert only_a._multi is None
    np.testing.assert_allclose(only_a.toarray(), ref_multi[[80, 2, 60, 15]], rtol=1e-12, atol=1e-12)

    # Nested vstack on already multi-pipeline `SSCMMatrix`
    nested = sscm.vstack([stacked_multi, m2])
    assert nested._multi is not None and nested._multi.n_pipes == 2
    np.testing.assert_allclose(nested.toarray(), np.vstack([ref_multi, m2.toarray()]), rtol=1e-12, atol=1e-12)

    # `P > 8` distinct formulas triggers `UserWarning`
    nine_blocks = [
        (sscm.SSCMMatrix(_rand_csr(600 + k, (6, 20), density=0.3), dtype=np.float64) ** (1.1 + 0.1 * k))
        for k in range(9)
    ]
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        many_p = sscm.vstack(nine_blocks)
    assert many_p._multi is not None and many_p._multi.n_pipes == 9
    assert any(issubclass(w.category, UserWarning) and "9 distinct" in str(w.message) for w in caught)

    # `hstack` on raw counts + column scales
    h1 = sscm.SSCMMatrix(_rand_csr(701, (40, 30))) * np.linspace(0.5, 1.5, 30)
    h2 = sscm.SSCMMatrix(_rand_csr(702, (40, 25)))
    hs = sscm.hstack([h1, h2])
    np.testing.assert_allclose(hs.toarray(), np.hstack([h1.toarray(), h2.toarray()]), rtol=1e-12, atol=1e-12)


def test_domain_neutral_store_properties_and_scan_raw():
    csr = _rand_csr(808, (60, 45), density=0.22)
    perm_rows = np.random.default_rng(808).permutation(60)
    X = sscm.SSCMMatrix(csr, row_order=perm_rows)
    st = X.store
    dense = csr.toarray()

    assert st.col_nnz_exact is True
    assert not hasattr(X, "scan_raw")
    for removed_attr in (
        "cell_nnz",
        "cell_total",
        "gene_nnz",
        "cell_nnz_stored",
        "cell_total_stored",
        "gene_nnz_stored",
        "gene_nnz_exact",
        "tile_rows",
        "tile_cols",
        "n_tile_rows",
        "n_tile_cols",
        "tile_col_cuts",
    ):
        assert not hasattr(st, removed_attr), f"Stale Store property {removed_attr} still present"

    np.testing.assert_array_equal(st.row_nnz, (dense > 0).sum(axis=1))
    np.testing.assert_array_equal(st.row_sum, dense.sum(axis=1))
    np.testing.assert_array_equal(st.col_nnz, (dense > 0).sum(axis=0))
    assert st.tile_grid_shape == (st.grid_rows, st.grid_cols)

    sr_plain = st.scan_raw()
    assert set(sr_plain.keys()) == {"row_nnz", "row_sum", "col_nnz", "col_sum", "col_sumsq"}

    col_mask = np.zeros(45, dtype=bool)
    col_mask[::3] = True
    sr = st.scan_raw(col_mask=col_mask)
    assert set(sr.keys()) == {"row_nnz", "row_sum", "col_nnz", "col_sum", "col_sumsq", "row_mask_sum"}
    np.testing.assert_array_equal(sr["row_nnz"], (dense > 0).sum(axis=1))
    np.testing.assert_array_equal(sr["row_sum"], dense.sum(axis=1))
    np.testing.assert_array_equal(sr["col_nnz"], (dense > 0).sum(axis=0))
    np.testing.assert_array_equal(sr["col_sum"], dense.sum(axis=0))
    np.testing.assert_allclose(sr["col_sumsq"], (dense.astype(np.float64) ** 2).sum(axis=0), rtol=1e-13, atol=1e-13)
    np.testing.assert_array_equal(sr["row_mask_sum"], dense[:, col_mask].sum(axis=1))

    red = X.reduce(row_nnz=True, row_sum=True, col_nnz=True, col_sum=True, col_sumsq=True)
    np.testing.assert_array_equal(red["row_nnz"], sr["row_nnz"])
    np.testing.assert_array_equal(red["row_sum"], sr["row_sum"])
    np.testing.assert_array_equal(red["col_nnz"], sr["col_nnz"])
    np.testing.assert_array_equal(red["col_sum"], sr["col_sum"])
    np.testing.assert_allclose(red["col_sumsq"], sr["col_sumsq"], rtol=1e-13, atol=1e-13)


def test_validated_count_input_is_logged_once(caplog):
    with caplog.at_level("INFO", logger="sscm"):
        sscm.SSCMMatrix.from_csr_chunks([sp.csr_matrix([[1]], dtype=np.float32)] * 3)
        sscm.SSCMMatrix(np.array([[1]], dtype=np.uint16))
        with pytest.raises(sscm.NonCountInputError):
            sscm.SSCMMatrix(np.array([[-1]], dtype=np.int32))
    messages = [r.message for r in caplog.records if r.name.startswith("sscm")]
    assert len(messages) == 1
    assert "float32" in messages[0] and "uint32" in messages[0]


@pytest.mark.parametrize("operation", ["reduce", "clip", "moments"])
def test_transposed_group_statistics_with_large_counts(operation):
    counts = np.array([[2**32 - 1, 0, 1, 2**32 - 3], [2, 3, 4, 7]], dtype=np.uint32)
    x = sscm.SSCMMatrix(counts).T
    codes = np.array([0, -1, 1, 0], dtype=np.int32)
    ref = counts.T.astype(np.float64)
    if operation == "moments":
        mean, variance, sizes = x.group_mean_var(codes, 3)
        np.testing.assert_array_equal(sizes, [2, 1, 0])
        for i in (0, 1):
            np.testing.assert_array_equal(mean[i], ref[codes == i].mean(axis=0))
            np.testing.assert_allclose(variance[i], ref[codes == i].var(axis=0))
        assert np.isnan(mean[2]).all() and np.isnan(variance[2]).all()
    else:
        clip = np.array([[5, 2], [8, 3], [9, 9]], dtype=np.float64) if operation == "clip" else None
        result = x.group_reduce(codes, 3, clip_hi=clip)
        for i in range(3):
            group = ref[codes == i]
            if clip is not None:
                group = np.minimum(group, clip[i])
            np.testing.assert_array_equal(result["sum"][i], group.sum(axis=0))
            np.testing.assert_array_equal(result["sumsq"][i], (group * group).sum(axis=0))
            np.testing.assert_array_equal(result["nnz"][i], np.count_nonzero(group, axis=0))


def test_raw_total_at_and_above_uint64_limit():
    # A repeated-row view reaches the boundary with just two stored rows.
    maximum = 2**32 - 1
    data = np.full((2, 65536), maximum, dtype=np.uint32)
    data[1, 1:] = 0
    x = sscm.SSCMMatrix(data, tile_height=1)
    indices = np.zeros(65537, dtype=np.int64)
    indices[-1] = 1
    exact = x[indices, :]
    assert int(exact.sum()) == (2**32 + 1) * maximum == 2**64 - 1
    indices[-1] = 0
    over = x[indices, :]
    expected = 65537 * 65536 * maximum
    for view in (over, over.T):
        assert view.sum(dtype=np.float64) == float(expected)
        assert view.mean() == maximum
        with pytest.raises(OverflowError, match="uint64"):
            view.sum()


def test_raw_column_sums_across_bounded_passes(monkeypatch):
    # Use a smaller limit to exercise the multi-pass path without billions of rows.
    from sscm import _matrix_stats

    monkeypatch.setattr(_matrix_stats, "_UINT64_MAX", 255)
    data = np.array([[100, 0], [100, 23], [55, 30], [0, 49]], dtype=np.uint32)
    x = sscm.SSCMMatrix(data, tile_height=4)
    np.testing.assert_array_equal(x.sum(axis=0), data.sum(axis=0), strict=True)
    for view, axis in [(x[[0, 0, 0, 1], :], 0), (x[[0, 0, 0, 1], :].T, 1)]:
        np.testing.assert_array_equal(view.sum(axis=axis, dtype=float), [400, 23])
        with pytest.raises(OverflowError, match="uint64"):
            view.sum(axis=axis)
    with pytest.raises(OverflowError, match="uint64"):
        x.sum()
    assert x[:, [1, 1]].sum() == 204
    # Symmetric bounded-pass check along axis=1 (and transposed axis=0)
    wide = x[:, [0, 0, 0, 1]]
    for view, axis in [(wide, 1), (wide.T, 0)]:
        np.testing.assert_array_equal(view.sum(axis=axis, dtype=float), [300, 323, 195, 49])
        with pytest.raises(OverflowError, match="uint64"):
            view.sum(axis=axis)
    assert np.array_equal(x[:, [1, 1]].sum(axis=1), np.array([0, 46, 60, 98], dtype=np.uint64))


@pytest.mark.parametrize("device", ["emu", "emu64"])
def test_device_integer_sum_above_binary64_precision(device):
    # Each row total is exact in binary64, but their odd sum is not.
    x = sscm.SSCMMatrix(np.full((1, 1025), 2**32 - 1, dtype=np.uint32), tile_height=1)
    view = x[np.zeros(2049, dtype=np.int64), :]
    expected = 2049 * 1025 * (2**32 - 1)
    assert int(view.sum()) == expected > 2**53
    dev = view.to(device)
    result = dev.backend.to_numpy(dev.sum(keepdims=True))
    np.testing.assert_array_equal(result, np.array([[expected]], dtype=np.uint64), strict=True)
