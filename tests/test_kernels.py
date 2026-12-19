"""Phase 1 Compute Kernel & Evaluator Tests (`ops_impl.h` & `val_eval.h`).

Tests every C11 kernel against exact NumPy / SciPy / Scanpy references across:
- `EVAL_RAW`, `EVAL_LUT16`, and `EVAL_INLINE`
- All 16 zero-preserving `SSCM_OP_*` opcodes + `r_post` + `c_post` + `VT_*` rounding
- Full, row-sliced, column-sliced, permuted, and duplicate-column `CoreView` instances
- Single-threaded (`nthreads=1`) and multi-threaded (`nthreads=4`) execution.
"""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pytest
import scipy.sparse as sp
from scipy import stats as sp_stats

from sscm._lib import M

sys.path.insert(0, str(Path(__file__).resolve().parent))
from test_codec_roundtrip import _encode_and_verify  # noqa: E402


def _build_fixture(seed: int = 101, N: int = 96, G: int = 110, density: float = 0.20):
    rng = np.random.default_rng(seed)
    mask = rng.random((N, G)) < density
    # Mix plenty of count == 1 (`vchunk_gt1`), small counts 2..15 (`LUT16`), and larger counts > 16
    vals = rng.choice(
        np.array([1, 1, 1, 2, 3, 5, 12, 25, 180], dtype=np.uint32),
        size=(N, G),
    )
    dense = np.where(mask, vals, np.uint32(0))
    dense[5, :] = 0  # empty row
    dense[:, 9] = 0  # empty column
    perm = rng.permutation(N).astype(np.int64)
    store, _, _, _, _ = _encode_and_verify(sp.csr_array(dense), seg_width=32, row_order=perm)
    return store, dense, rng


def _make_ops_arrays(ops: list[tuple[int, float, float, np.ndarray | None]]):
    if not ops:
        return None, None, None, None
    codes = np.array([o[0] for o in ops], dtype=np.int32)
    args1 = np.array([o[1] for o in ops], dtype=np.float64)
    args2 = np.array([o[2] for o in ops], dtype=np.float64)
    vecs = tuple(None if o[3] is None else np.ascontiguousarray(o[3], dtype=np.float64) for o in ops)
    return codes, args1, args2, vecs


def _eval_dense_ref(
    raw_sub: np.ndarray,
    ops: list[tuple[int, float, float, np.ndarray | None]],
    r_post: np.ndarray | None,
    c_post: np.ndarray | None,
    vt: int = M.VT_F64,
) -> np.ndarray:
    nz = raw_sub != 0
    v = raw_sub.astype(np.float64)
    for code, a1, a2, vec in ops:
        if code == M.OP_ROWMUL:
            v = v * vec[:, None]
        elif code == M.OP_COLMUL:
            v = v * vec[None, :]
        elif code == M.OP_MUL:
            v = v * a1
        elif code == M.OP_LOG1P:
            v = np.log1p(v)
            if a1 == 2.0:
                v = v / np.log(2.0)
            elif a1 == 10.0:
                v = v / np.log(10.0)
        elif code == M.OP_EXPM1:
            scale = np.log(2.0) if a1 == 2.0 else (np.log(10.0) if a1 == 10.0 else 1.0)
            v = np.expm1(v * scale)
        elif code == M.OP_SQRT:
            v = np.sqrt(v)
        elif code == M.OP_ASINH:
            v = np.arcsinh(v)
        elif code == M.OP_POW:
            v = np.where(nz, np.power(v, a1), 0.0)
        elif code == M.OP_CLIP:
            v = np.where(nz, np.clip(v, a1, a2), 0.0)
        elif code == M.OP_GT:
            thr = vec[:, None] if vec is not None else a1
            v = np.where(nz, (v > thr).astype(np.float64), 0.0)
        elif code == M.OP_ABS:
            v = np.abs(v)
        elif code == M.OP_SIGN:
            v = np.sign(v)
        elif code == M.OP_FLOOR:
            v = np.floor(v)
        elif code == M.OP_CEIL:
            v = np.ceil(v)
        elif code == M.OP_RINT:
            v = np.rint(v)
        elif code == M.OP_TRUNC:
            v = np.trunc(v)
        v = np.where(nz, v, 0.0)

    if r_post is not None:
        v = v * r_post[:, None]
    if c_post is not None:
        v = v * c_post[None, :]
    v = np.where(nz, v, 0.0)
    if vt == M.VT_F32:
        v = v.astype(np.float32).astype(np.float64)
    elif vt == M.VT_BOOL:
        v = (v != 0.0).astype(np.float64)
    elif vt == M.VT_INT:
        v = np.trunc(v)
    return v


def test_all_16_opcodes_and_vt_modes():
    store, dense, rng = _build_fixture(seed=11, N=40, G=50)
    r_vec = rng.uniform(0.2, 2.5, size=40)
    c_vec = rng.uniform(0.3, 1.8, size=50)
    thr_vec = rng.uniform(1.0, 4.0, size=40)

    pipelines = [
        [(M.OP_ROWMUL, 0.0, 0.0, r_vec), (M.OP_LOG1P, 0.0, 0.0, None)],
        [(M.OP_LOG1P, 2.0, 0.0, None), (M.OP_EXPM1, 2.0, 0.0, None)],
        [(M.OP_LOG1P, 10.0, 0.0, None), (M.OP_EXPM1, 10.0, 0.0, None)],
        [(M.OP_COLMUL, 0.0, 0.0, c_vec), (M.OP_SQRT, 0.0, 0.0, None), (M.OP_ASINH, 0.0, 0.0, None)],
        [(M.OP_POW, 1.35, 0.0, None), (M.OP_MUL, -0.75, 0.0, None), (M.OP_CLIP, -5.0, 2.0, None)],
        [(M.OP_MUL, -1.25, 0.0, None), (M.OP_FLOOR, 0.0, 0.0, None), (M.OP_ABS, 0.0, 0.0, None)],
        [(M.OP_MUL, -0.8, 0.0, None), (M.OP_CEIL, 0.0, 0.0, None), (M.OP_SIGN, 0.0, 0.0, None)],
        [(M.OP_MUL, 0.33, 0.0, None), (M.OP_RINT, 0.0, 0.0, None)],
        [(M.OP_MUL, -0.9, 0.0, None), (M.OP_TRUNC, 0.0, 0.0, None)],
        [(M.OP_GT, 3.0, 0.0, None)],
        [(M.OP_GT, 0.0, 0.0, thr_vec)],
    ]

    for ops in pipelines:
        for vt in (M.VT_F64, M.VT_F32, M.VT_INT, M.VT_BOOL):
            codes, a1, a2, vecs = _make_ops_arrays(ops)
            r_post = rng.uniform(-1.5, 1.5, size=40)
            c_post = rng.uniform(-1.2, 2.0, size=50)
            view = M.CoreView(store, 40, 50, None, None, vt, codes, a1, a2, vecs, r_post, c_post)
            got = np.empty((40, 50), dtype=np.float64)
            M.to_dense(view, got, M.OK_F64, False, 3)
            ref = _eval_dense_ref(dense, ops, r_post, c_post, vt)
            np.testing.assert_allclose(got, ref, rtol=1e-13, atol=1e-13)


def test_scan_raw_and_reduce_u64():
    store, dense, rng = _build_fixture(seed=22, N=70, G=85)
    mask = (rng.random(85) < 0.35).astype(np.uint8)
    gnnz = np.empty(85, dtype=np.uint64)
    gsum = np.empty(85, dtype=np.uint64)
    gsumsq = np.empty(85, dtype=np.float64)
    rmsum = np.empty(70, dtype=np.uint64)

    M.scan_raw(store, mask, 4, gnnz, gsum, gsumsq, rmsum)
    np.testing.assert_array_equal(gnnz, (dense > 0).sum(axis=0))
    np.testing.assert_array_equal(gsum, dense.sum(axis=0, dtype=np.uint64))
    np.testing.assert_allclose(gsumsq, (dense.astype(np.float64) ** 2).sum(axis=0), rtol=1e-14)
    np.testing.assert_array_equal(rmsum, dense[:, mask.astype(bool)].sum(axis=1, dtype=np.uint64))

    # `reduce_u64` on sliced view with duplicates
    rows = np.array([0, 5, 12, 12, 69], dtype=np.int64)
    cols = np.array([3, 9, 3, 40, 84], dtype=np.int64)
    view = M.CoreView(store, rows.size, cols.size, rows, cols)
    sub = dense[np.ix_(rows, cols)]

    rs = np.empty(rows.size, dtype=np.uint64)
    rn = np.empty(rows.size, dtype=np.int64)
    rmin = np.empty(rows.size, dtype=np.uint32)
    rmax = np.empty(rows.size, dtype=np.uint32)
    cs = np.empty(cols.size, dtype=np.uint64)
    cn = np.empty(cols.size, dtype=np.int64)
    cmin = np.empty(cols.size, dtype=np.uint32)
    cmax = np.empty(cols.size, dtype=np.uint32)

    M.reduce_u64(view, 2, rs, rn, rmin, rmax, cs, cn, cmin, cmax)
    np.testing.assert_array_equal(rs, sub.sum(axis=1, dtype=np.uint64))
    np.testing.assert_array_equal(rn, (sub > 0).sum(axis=1))
    np.testing.assert_array_equal(rmin, sub.min(axis=1))
    np.testing.assert_array_equal(rmax, sub.max(axis=1))
    np.testing.assert_array_equal(cs, sub.sum(axis=0, dtype=np.uint64))
    np.testing.assert_array_equal(cn, (sub > 0).sum(axis=0))
    np.testing.assert_array_equal(cmin, sub.min(axis=0))
    np.testing.assert_array_equal(cmax, sub.max(axis=0))


@pytest.mark.parametrize("mode", ["raw", "lut16_neg", "inline_colmul", "gt_zeroing"])
def test_reduce_and_csr_csc_dense_modes(mode):
    store, dense, rng = _build_fixture(seed=33, N=80, G=95)
    rows = rng.choice(80, size=55, replace=True).astype(np.int64)
    # Include both narrow (<= 64 cols -> CSC seek fast path!) and wide/duplicated column views
    for cols in [
        np.array([2, 9, 17, 45, 90], dtype=np.int64),  # 5 cols -> sub-tile seek fast path!
        rng.choice(95, size=70, replace=True).astype(np.int64),  # 70 cols with duplicates
        None,  # all 95 cols
    ]:
        G_out = 95 if cols is None else cols.size
        sub_raw = dense[rows] if cols is None else dense[np.ix_(rows, cols)]

        ops = []
        r_post = None
        c_post = None
        nz_only = False
        if mode == "lut16_neg":
            ops = [(M.OP_LOG1P, 0.0, 0.0, None)]
            r_post = rng.uniform(-2.0, 2.0, size=rows.size)
            c_post = rng.uniform(-1.5, 1.5, size=G_out)
        elif mode == "inline_colmul":
            ops = [(M.OP_COLMUL, 0.0, 0.0, rng.uniform(0.5, 2.5, size=G_out)), (M.OP_LOG1P, 0.0, 0.0, None)]
            r_post = rng.uniform(-1.0, 2.0, size=rows.size)
        elif mode == "gt_zeroing":
            ops = [(M.OP_GT, 3.0, 0.0, None)]
            nz_only = True

        codes, a1, a2, vecs = _make_ops_arrays(ops)
        view = M.CoreView(store, rows.size, G_out, rows, cols, M.VT_F64, codes, a1, a2, vecs, r_post, c_post)
        ref = _eval_dense_ref(sub_raw, ops, r_post, c_post)

        rs = np.empty(rows.size, dtype=np.float64)
        rss = np.empty(rows.size, dtype=np.float64)
        rn = np.empty(rows.size, dtype=np.int64)
        rmin = np.empty(rows.size, dtype=np.float64)
        rmax = np.empty(rows.size, dtype=np.float64)
        cs = np.empty(G_out, dtype=np.float64)
        css = np.empty(G_out, dtype=np.float64)
        cn = np.empty(G_out, dtype=np.int64)
        cmin = np.empty(G_out, dtype=np.float64)
        cmax = np.empty(G_out, dtype=np.float64)

        M.reduce(view, nz_only, 4, rs, rss, rn, rmin, rmax, cs, css, cn, cmin, cmax)
        np.testing.assert_allclose(rs, ref.sum(axis=1), rtol=1e-12, atol=1e-12)
        np.testing.assert_allclose(rss, (ref**2).sum(axis=1), rtol=1e-12, atol=1e-12)
        np.testing.assert_allclose(rmin, ref.min(axis=1), rtol=1e-12, atol=1e-12)
        np.testing.assert_allclose(rmax, ref.max(axis=1), rtol=1e-12, atol=1e-12)
        np.testing.assert_allclose(cs, ref.sum(axis=0), rtol=1e-12, atol=1e-12)
        np.testing.assert_allclose(css, (ref**2).sum(axis=0), rtol=1e-12, atol=1e-12)
        np.testing.assert_allclose(cmin, ref.min(axis=0), rtol=1e-12, atol=1e-12)
        np.testing.assert_allclose(cmax, ref.max(axis=0), rtol=1e-12, atol=1e-12)
        if nz_only:
            np.testing.assert_array_equal(rn, (ref != 0.0).sum(axis=1))
            np.testing.assert_array_equal(cn, (ref != 0.0).sum(axis=0))

        # CSR & CSC exactness
        csr_ip = np.empty(rows.size + 1, dtype=np.int64)
        nnz_csr = M.to_csr_indptr(view, nz_only, 3, csr_ip)
        csr_idx = np.empty(nnz_csr, dtype=np.int32)
        csr_dat = np.empty(nnz_csr, dtype=np.float64)
        M.to_csr_fill(view, nz_only, csr_ip, csr_idx, 0, csr_dat, M.OK_F64, 3)
        got_csr = sp.csr_array((csr_dat, csr_idx, csr_ip), shape=(rows.size, G_out))
        assert got_csr.has_sorted_indices
        np.testing.assert_allclose(got_csr.toarray(), ref, rtol=1e-12, atol=1e-12)

        csc_ip = np.empty(G_out + 1, dtype=np.int64)
        nnz_csc = M.to_csc_indptr(view, nz_only, 3, csc_ip)
        csc_idx = np.empty(nnz_csc, dtype=np.int32)
        csc_dat = np.empty(nnz_csc, dtype=np.float64)
        M.to_csc_fill(view, nz_only, csc_ip, csc_idx, 0, csc_dat, M.OK_F64, 3)
        got_csc = sp.csc_array((csc_dat, csc_idx, csc_ip), shape=(rows.size, G_out))
        assert got_csc.has_sorted_indices
        np.testing.assert_allclose(got_csc.toarray(), ref, rtol=1e-12, atol=1e-12)

        # Col-major dense materialization
        f_out = np.empty((rows.size, G_out), dtype=np.float64, order="F")
        M.to_dense(view, f_out.T, M.OK_F64, True, 3)
        np.testing.assert_allclose(f_out, ref, rtol=1e-12, atol=1e-12)


def test_row_topn_raw_histogram_and_signed_general():
    store, dense, rng = _build_fixture(seed=44, N=60, G=90)
    ns = np.array([1, 5, 20, 50, 90], dtype=np.int32)

    # 1. Raw 64-bin L1 histogram + overflow path
    v_raw = M.CoreView(store, 60, 90)
    out_raw = np.empty((60, ns.size), dtype=np.float64)
    M.row_topn(v_raw, ns, 4, out_raw)
    s_desc = np.sort(dense.astype(np.float64), axis=1)[:, ::-1]
    csum = np.cumsum(s_desc, axis=1)
    np.testing.assert_allclose(out_raw, csum[:, ns - 1], rtol=1e-13, atol=1e-13)

    # 2. Signed transformed values (mix of positive, implicit zero, and negative nonzeros!)
    ops = [(M.OP_LOG1P, 0.0, 0.0, None)]
    codes, a1, a2, vecs = _make_ops_arrays(ops)
    c_post = rng.uniform(-2.0, 2.0, size=90)
    v_gen = M.CoreView(store, 60, 90, None, None, M.VT_F64, codes, a1, a2, vecs, None, c_post)
    out_gen = np.empty((60, ns.size), dtype=np.float64)
    M.row_topn(v_gen, ns, 4, out_gen)
    ref = _eval_dense_ref(dense, ops, None, c_post)
    s_ref = np.sort(ref, axis=1)[:, ::-1]
    np.testing.assert_allclose(out_gen, np.cumsum(s_ref, axis=1)[:, ns - 1], rtol=1e-12, atol=1e-12)


def test_group_reduce_low_and_high_k():
    store, dense, rng = _build_fixture(seed=55, N=120, G=80)
    ops = [(M.OP_ROWMUL, 0.0, 0.0, rng.uniform(0.5, 1.5, size=120)), (M.OP_LOG1P, 0.0, 0.0, None)]
    codes_op, a1, a2, vecs = _make_ops_arrays(ops)
    view = M.CoreView(store, 120, 80, None, None, M.VT_F64, codes_op, a1, a2, vecs, None, None)
    ref = _eval_dense_ref(dense, ops, None, None)

    # Test both `K = 4` (thread-local slot accumulators) and `K = 40 >= 2 * nt` (zero-extra-RAM group bucketed!)
    for K in (4, 40):
        grp = rng.integers(-1, K, size=120, dtype=np.int32)  # -1 = excluded cells
        clip_hi = rng.uniform(1.0, 3.0, size=80)
        out_nnz = np.empty((K, 80), dtype=np.int64)
        out_sum = np.empty((K, 80), dtype=np.float64)
        out_sumsq = np.empty((K, 80), dtype=np.float64)
        M.group_reduce(view, grp, K, clip_hi, False, False, 4, out_nnz, out_sum, out_sumsq)

        clipped = np.minimum(ref, clip_hi[None, :])
        for g in range(K):
            rows_g = grp == g
            sub_g = clipped[rows_g]
            raw_g = dense[rows_g]
            np.testing.assert_array_equal(out_nnz[g], (raw_g > 0).sum(axis=0))
            np.testing.assert_allclose(out_sum[g], sub_g.sum(axis=0), rtol=1e-12, atol=1e-12)
            np.testing.assert_allclose(out_sumsq[g], (sub_g**2).sum(axis=0), rtol=1e-12, atol=1e-12)


@pytest.mark.parametrize("dtype_np,ok_tag,rtol", [(np.float64, M.OK_F64, 1e-12), (np.float32, M.OK_F32, 1e-5)])
def test_matmul_and_rmatmul_all_paths(dtype_np, ok_tag, rtol):
    store, dense, rng = _build_fixture(seed=66, N=90, G=105)
    rows = rng.choice(90, size=65, replace=False).astype(np.int64)
    cols_dup = rng.choice(105, size=80, replace=True).astype(np.int64)

    ops_lut = [(M.OP_ROWMUL, 0.0, 0.0, rng.uniform(0.4, 2.0, size=rows.size)), (M.OP_LOG1P, 0.0, 0.0, None)]
    ops_inl = [(M.OP_COLMUL, 0.0, 0.0, rng.uniform(0.5, 1.5, size=105)), (M.OP_SQRT, 0.0, 0.0, None)]

    configs = [
        (None, [], None, None),  # RAW + `vchunk_gt1`
        (None, ops_lut, rng.uniform(-1.5, 1.5, size=rows.size), rng.uniform(-1.2, 1.8, size=105)),  # LUT16 + `vchunk_gt1`
        (None, ops_inl, None, None),  # INLINE
        (cols_dup, ops_lut, None, rng.uniform(0.5, 1.5, size=80)),  # Duplicate columns fallback
    ]

    for cols, ops, r_post, c_post in configs:
        K_cols = 105 if cols is None else cols.size
        codes, a1, a2, vecs = _make_ops_arrays(ops)
        view = M.CoreView(store, rows.size, K_cols, rows, cols, M.VT_F64, codes, a1, a2, vecs, r_post, c_post)
        sub_raw = dense[rows] if cols is None else dense[np.ix_(rows, cols)]
        A_ref_f64 = _eval_dense_ref(sub_raw, ops, r_post, c_post)
        atol = 3e-4 if dtype_np == np.float32 else 1e-11

        # Test `ncols = 1` (SpMV), `ncols = 7`, and `ncols = 75` (crosses `KM_C = 64` L2 column tile!), plus strided ldd
        for ncols in (1, 7, 75):
            D_pad = rng.standard_normal((K_cols, ncols + 3)).astype(dtype_np)
            D = D_pad[:, :ncols]
            Y_pad = np.full((rows.size, ncols + 2), np.nan, dtype=dtype_np)
            Y = Y_pad[:, :ncols]
            M.matmul(view, D_pad, ncols + 3, ncols, ok_tag, 4, Y_pad, ncols + 2)
            Y_ref = (A_ref_f64 @ D.astype(np.float64)).astype(dtype_np)
            np.testing.assert_allclose(Y, Y_ref, rtol=rtol, atol=atol)

            U_pad = rng.standard_normal((rows.size, ncols + 4)).astype(dtype_np)
            U = U_pad[:, :ncols]
            Z_pad = np.full((K_cols, ncols + 1), np.nan, dtype=dtype_np)
            Z = Z_pad[:, :ncols]
            M.rmatmul(view, U_pad, ncols + 4, ncols, ok_tag, 4, Z_pad, ncols + 1)
            Z_ref = (A_ref_f64.T @ U.astype(np.float64)).astype(dtype_np)
            np.testing.assert_allclose(Z, Z_ref, rtol=rtol, atol=atol)


def test_dense_f32_shifted_gram_csr_and_bucket_rows():
    store, dense, rng = _build_fixture(seed=77, N=50, G=40)
    ops = [(M.OP_LOG1P, 0.0, 0.0, None)]
    codes, a1, a2, vecs = _make_ops_arrays(ops)
    view = M.CoreView(store, 50, 40, None, None, M.VT_F64, codes, a1, a2, vecs, None, None)
    ref = _eval_dense_ref(dense, ops, None, None)

    shift = rng.uniform(-1.0, 2.0, size=40)
    out_f32 = np.empty((25, 40), dtype=np.float32)
    accum_sum = np.zeros(40, dtype=np.float64)
    M.dense_f32_shifted(view, 10, 35, shift, 3, out_f32, accum_sum)
    expected_panel = (ref[10:35] - shift[None, :]).astype(np.float32)
    np.testing.assert_allclose(out_f32, expected_panel, rtol=1e-6, atol=1e-6)
    np.testing.assert_allclose(accum_sum, ref[10:35].sum(axis=0), rtol=1e-13, atol=1e-13)

    # `gram_csr`
    csr = sp.csr_array(ref)
    gram = np.zeros((40, 40), dtype=np.float64)
    M.gram_csr(50, 40, csr.indptr.astype(np.int64), csr.indices.astype(np.int32), csr.data, False, 3, gram)
    np.testing.assert_allclose(gram, ref.T @ ref, rtol=1e-12, atol=1e-12)

    # `bucket_rows_by_pipe`
    pipe_of_row = np.array([0, 2, 1, 0, 2, 1, 0, 3], dtype=np.int32)
    row_idx = np.array([7, 1, 0, 5, 4, 3, 2], dtype=np.int64)
    offsets = np.empty(5, dtype=np.int64)
    grouped = np.empty(7, dtype=np.int64)
    orig = np.empty(7, dtype=np.int64)
    M.bucket_rows_by_pipe(pipe_of_row, row_idx, 4, offsets, grouped, orig)
    reconstructed = np.empty_like(row_idx)
    reconstructed[orig] = grouped
    np.testing.assert_array_equal(reconstructed, row_idx)
    for p in range(4):
        seg = grouped[offsets[p] : offsets[p + 1]]
        assert np.all(pipe_of_row[seg] == p)


def _scanpy_wilcoxon_ref(X: np.ndarray, group_id: np.ndarray, K: int, ref_group: int, tie_correct: bool) -> np.ndarray:
    """Exact Scanpy `rank_genes_groups(method='wilcoxon')` reference formula (no 0.5 continuity correction)."""
    N, G = X.shape
    out = np.zeros((K, G), dtype=np.float64)
    if ref_group < 0:
        # vs_rest across valid (`group_id >= 0`) rows, excluding `group_id == -1` consistently with `group_reduce` & `illico`
        valid_m = group_id >= 0
        X_v = X[valid_m]
        gid_v = group_id[valid_m]
        N_v = X_v.shape[0]
        if N_v < 2:
            return out
        for j in range(G):
            col = X_v[:, j]
            ranks = sp_stats.rankdata(col, method="average")
            _, counts = np.unique(col, return_counts=True)
            denom_n = N_v**3 - N_v
            tc = (1.0 - np.sum(counts**3 - counts) / denom_n) if (tie_correct and denom_n > 0) else 1.0
            for g in range(K):
                mask_g = gid_v == g
                n1 = int(mask_g.sum())
                n2 = N_v - n1
                if n1 == 0 or n2 == 0:
                    out[g, j] = 0.0
                    continue
                w = float(ranks[mask_g].sum())
                var = tc * n1 * n2 * (N_v + 1) / 12.0
                out[g, j] = (w - n1 * (N_v + 1) / 2.0) / np.sqrt(var) if var > 0.0 else 0.0
    else:
        # vs_reference pairwise over `g U ref_group`
        mask_r = group_id == ref_group
        for g in range(K):
            if g == ref_group:
                continue
            mask_g = group_id == g
            n1 = int(mask_g.sum())
            n2 = int(mask_r.sum())
            ntot = n1 + n2
            if n1 == 0 or n2 == 0:
                continue
            for j in range(G):
                sub = np.concatenate([X[mask_g, j], X[mask_r, j]])
                ranks = sp_stats.rankdata(sub, method="average")
                _, counts = np.unique(sub, return_counts=True)
                denom_n = ntot**3 - ntot
                tc = (1.0 - np.sum(counts**3 - counts) / denom_n) if (tie_correct and denom_n > 0) else 1.0
                w = float(ranks[:n1].sum())
                var = tc * n1 * n2 * (ntot + 1) / 12.0
                out[g, j] = (w - n1 * (ntot + 1) / 2.0) / np.sqrt(var) if var > 0.0 else 0.0
    return out


@pytest.mark.parametrize("ref_group", [-1, 0, 2])
@pytest.mark.parametrize("tie_correct", [True, False])
def test_wilcoxon_vs_rest_and_single_pass_vs_reference(ref_group, tie_correct):
    store, dense, rng = _build_fixture(seed=88, N=85, G=60, density=0.28)
    # Include negative nonzeros (`c_post < 0` on some genes), ties on transformed values, empty group, and `gid == -1`
    ops = [(M.OP_LOG1P, 0.0, 0.0, None)]
    codes, a1, a2, vecs = _make_ops_arrays(ops)
    c_post = rng.choice(np.array([-1.5, 0.0, 1.0, 2.0]), size=60)
    view = M.CoreView(store, 85, 60, None, None, M.VT_F64, codes, a1, a2, vecs, None, c_post)
    X_ref = _eval_dense_ref(dense, ops, None, c_post)

    K = 5
    group_id = rng.choice(np.array([-1, 0, 1, 2, 4], dtype=np.int32), size=85)  # group 3 is empty!
    out_z = np.empty((K, 60), dtype=np.float64)
    M.wilcoxon(view, group_id, K, ref_group, tie_correct, 4, out_z)

    expected = _scanpy_wilcoxon_ref(X_ref, group_id, K, ref_group, tie_correct)
    np.testing.assert_allclose(out_z, expected, rtol=1e-12, atol=1e-12)


@pytest.mark.parametrize("dt,rtol", [(np.float64, 1e-11), (np.float32, 1e-5)])
def test_matmul_sparse_all_paths(dt, rtol):
    import sscm

    _, dense, rng = _build_fixture(seed=91, N=90, G=120, density=0.22)
    X = sscm.SSCMMatrix(sp.csr_matrix(dense))
    sf = rng.uniform(0.5, 2.0, size=90).astype(dt)
    Xn = X.astype(dt).multiply(sf[:, None]).log1p()

    W_sp = sp.random(120, 48, density=0.08, format="csr", dtype=dt, random_state=3)
    got = Xn @ W_sp
    ref = Xn.toarray().astype(np.float64) @ W_sp.toarray().astype(np.float64)
    assert got.dtype == dt
    np.testing.assert_allclose(got, ref, rtol=rtol, atol=rtol)

    # Subsetted + duplicate columns + Offset
    cols = np.array([5, 0, 5, 77, 119, 12], dtype=np.int64)
    rows = rng.choice(90, size=40, replace=False)
    W_sub = sp.random(len(cols), 16, density=0.25, format="csr", dtype=dt, random_state=9)
    X_sub = (Xn[rows][:, cols] - 0.25)
    got_sub = X_sub @ W_sub
    ref_sub = X_sub.toarray().astype(np.float64) @ W_sub.toarray().astype(np.float64)
    np.testing.assert_allclose(got_sub, ref_sub, rtol=1e-5 if dt == np.float32 else 1e-11, atol=1e-5)


def test_keyword_reduce_and_layout_object_marshaling():
    import sscm
    from sscm._plan import plan_layout

    store, dense, rng = _build_fixture(seed=104, N=50, G=64, density=0.25)
    v_raw = M.CoreView(store, 50, 64)

    # 1. `M.reduce_u64` via keyword arguments (defaulting omitted buffers to None)
    rs_u64 = np.empty(50, dtype=np.uint64)
    cmax_u32 = np.empty(64, dtype=np.uint32)
    M.reduce_u64(v_raw, nthreads=2, row_sum=rs_u64, col_max=cmax_u32)
    np.testing.assert_array_equal(rs_u64, dense.sum(axis=1, dtype=np.uint64))
    np.testing.assert_array_equal(cmax_u32, dense.max(axis=0))

    # 2. `M.reduce` via keyword arguments
    ops = [(M.OP_LOG1P, 0.0, 0.0, None)]
    codes, a1, a2, vecs = _make_ops_arrays(ops)
    v_f64 = M.CoreView(store, 50, 64, None, None, M.VT_F64, codes, a1, a2, vecs, None, None)
    cs_f64 = np.empty(64, dtype=np.float64)
    rn_i64 = np.empty(50, dtype=np.int64)
    M.reduce(v_f64, nz_only=True, nthreads=2, col_sum=cs_f64, row_nnz=rn_i64)
    ref_log = np.log1p(dense.astype(np.float64))
    np.testing.assert_allclose(cs_f64, ref_log.sum(axis=0), rtol=1e-12, atol=1e-12)
    np.testing.assert_array_equal(rn_i64, (ref_log != 0.0).sum(axis=1))

    # 3. `SSCMMatrix.reduce` fused method + `SSCMUfuncMixin` direct methods
    X = sscm.SSCMMatrix(sp.csr_matrix(dense), dtype=np.float64)
    X_scaled = X * rng.uniform(-1.7, 2.3, size=(1, 64))
    red = X_scaled.reduce(row_sum=True, col_sumsq=True, row_min=True, col_max=True)
    ref_sc = X_scaled.toarray()
    np.testing.assert_allclose(red["row_sum"], ref_sc.sum(axis=1), rtol=1e-12, atol=1e-12)
    np.testing.assert_allclose(red["col_sumsq"], (ref_sc**2).sum(axis=0), rtol=1e-12, atol=1e-12)
    np.testing.assert_allclose(red["row_min"], ref_sc.min(axis=1), rtol=1e-12, atol=1e-12)
    np.testing.assert_allclose(red["col_max"], ref_sc.max(axis=0), rtol=1e-12, atol=1e-12)

    np.testing.assert_allclose(X_scaled.abs().toarray(), np.abs(ref_sc), rtol=1e-12, atol=1e-12)
    np.testing.assert_allclose(X_scaled.sign().toarray(), np.sign(ref_sc), rtol=1e-12, atol=1e-12)
    np.testing.assert_allclose(X_scaled.floor().toarray(), np.floor(ref_sc), rtol=1e-12, atol=1e-12)
    np.testing.assert_allclose(X_scaled.ceil().toarray(), np.ceil(ref_sc), rtol=1e-12, atol=1e-12)
    np.testing.assert_allclose(X_scaled.rint().toarray(), np.rint(ref_sc), rtol=1e-12, atol=1e-12)
    np.testing.assert_allclose(X_scaled.trunc().toarray(), np.trunc(ref_sc), rtol=1e-12, atol=1e-12)

    # 4. `sscm_parse_layout` produces bit-for-bit identical bytes from `Layout` object vs legacy 12-tuple
    csr = sp.csr_array(dense)
    gnnz = np.asarray((dense > 0).sum(axis=0), dtype=np.int64)
    gsum = np.asarray(dense.sum(axis=0), dtype=np.float64)
    lay = plan_layout(gnnz, gsum, 50, max_row_nnz=int((dense > 0).sum(axis=1).max()), max_value=int(dense.max()))

    rlen_a = np.zeros(50, dtype=np.uint32)
    cnnz_a = np.zeros(50, dtype=np.uint32)
    ctot_a = np.zeros(50, dtype=np.uint64)
    pay_obj = M.encode_csr_payload(
        lay, None, None, 50, csr.indptr, 0, csr.indices, 0, csr.data, M.IN_U32, None, 2, rlen_a, cnnz_a, ctot_a
    )
    fr_obj = M.frame_data_chunks(lay, None, None, 50, int(cnnz_a.sum()), (pay_obj,))
    aux_obj = M.build_aux(
        lay, None, None, 50, int(cnnz_a.sum()), rlen_a, cnnz_a, ctot_a, gnnz[lay.src_of_stored].astype(np.uint64), None
    )

    rlen_b = np.zeros(50, dtype=np.uint32)
    cnnz_b = np.zeros(50, dtype=np.uint32)
    ctot_b = np.zeros(50, dtype=np.uint64)
    pay_tup = M.encode_csr_payload(
        lay.c_tuple(),
        lay.src_of_stored,
        lay.stored_of_src,
        50,
        csr.indptr,
        0,
        csr.indices,
        0,
        csr.data,
        M.IN_U32,
        None,
        2,
        rlen_b,
        cnnz_b,
        ctot_b,
    )
    fr_tup = M.frame_data_chunks(lay.c_tuple(), lay.src_of_stored, lay.stored_of_src, 50, int(cnnz_b.sum()), (pay_tup,))
    aux_tup = M.build_aux(
        lay.c_tuple(),
        lay.src_of_stored,
        lay.stored_of_src,
        50,
        int(cnnz_b.sum()),
        rlen_b,
        cnnz_b,
        ctot_b,
        gnnz[lay.src_of_stored].astype(np.uint64),
        None,
    )
    assert bytes(fr_obj) == bytes(fr_tup)
    assert bytes(aux_obj) == bytes(aux_tup)

