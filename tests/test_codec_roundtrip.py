"""Phase 1 Codec Conformance & Round-Trip Tests (`encode.c`, `validate.c`, `decode.h` vs `ref_decoder.py`).

Verifies bit-for-bit spec conformance and exact integer round-tripping across:
- FOR-256 / Rice metadata packing (`pack_u32` / `unpack_u32`)
- All 4 position containers (`CRice-64`, `EF-64`, `Bitmap-64`, `Absent-EF-64`) including `m > 64` checkpoints
- All value-plane layouts (`all_ones`, `np_u = 0, 1, 2`, sparse overflow table, 31-bit & 32-bit `uint32` max)
- All 11 input dtypes, unsorted/duplicate CSR entries, explicit zeros, and invalid-count rejection
- Degenerate shapes (`0x0`, `0xG`, `Nx0`, all-zero, `1x1`, wide all-ones `1x5000`), `row_order`, `shuffle_frame_rows`,
  `scan_store_subset`, and `transcode_rows` (including column permutation, dropping, and duplicate columns).
"""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pytest
import scipy.sparse as sp

from cscm._lib import CorruptFormatError, M

sys.path.insert(0, str(Path(__file__).resolve().parent / "conformance"))
from ref_decoder import decode_store_ref  # noqa: E402

_IN_KIND = {
    np.dtype("int32"): M.IN_I32,
    np.dtype("uint32"): M.IN_U32,
    np.dtype("int64"): M.IN_I64,
    np.dtype("uint64"): M.IN_U64,
    np.dtype("float32"): M.IN_F32,
    np.dtype("float64"): M.IN_F64,
    np.dtype("int16"): M.IN_I16,
    np.dtype("uint16"): M.IN_U16,
    np.dtype("int8"): M.IN_I8,
    np.dtype("uint8"): M.IN_U8,
    np.dtype("bool"): M.IN_BOOL,
}


def _bw(x: int) -> int:
    return int(x).bit_length()


def _make_test_layout(
    G: int,
    gene_nnz: np.ndarray,
    max_val: int,
    *,
    seg_width: int = 256,
    ndense: int = 0,
    RG: int = 256,
    band: int = 256,
    pos_mode: int = 0,
    has_row_order: int = 0,
):
    """Build a valid frequency-sorted segmented layout tuple + column permutations for C11 codec tests."""
    if G == 0:
        src_of_stored = np.zeros(0, dtype=np.int32)
        stored_of_src = np.zeros(0, dtype=np.int32)
        layout = (0, 0, 0, RG, band, 0, pos_mode, 1, has_row_order, (0,), (), ())
        return layout, src_of_stored, stored_of_src

    active = np.flatnonzero(gene_nnz > 0)
    dead = np.flatnonzero(gene_nnz == 0)
    # Sort active columns by descending gene_nnz, breaking ties by ascending source column ID
    if active.size > 0:
        order = np.lexsort((active, -gene_nnz[active]))
        active_sorted = active[order]
    else:
        active_sorted = active

    seg_lo = [0]
    wm = []
    wl = []
    src_parts = []
    pos = 0
    while pos < active_sorted.size and len(wm) < 64:
        rem_segs = 64 - len(wm)
        u = seg_width if rem_segs > 1 else (active_sorted.size - pos)
        u = min(u, active_sorted.size - pos)
        # Within each segment, src_of_stored MUST be strictly ascending (`spec/FORMAT.md` §1.2)
        seg_cols = np.sort(active_sorted[pos : pos + u]).astype(np.int32)
        src_parts.append(seg_cols)
        seg_lo.append(seg_lo[-1] + int(u))
        wm.append(_bw(u - 1) if u > 1 else 0)
        # Conservative upper bound on segment payload bits L_s: pos + values + overflow <= u * 64 + 256
        max_ls = int(u) * 64 + 256
        wl.append(max(1, _bw(max_ls)))
        pos += u

    if dead.size > 0:
        src_parts.append(np.sort(dead).astype(np.int32))

    src_of_stored = np.concatenate(src_parts) if src_parts else np.zeros(0, dtype=np.int32)
    stored_of_src = np.empty(G, dtype=np.int32)
    stored_of_src[src_of_stored] = np.arange(G, dtype=np.int32)

    S = len(wm)
    ndense_eff = min(ndense, S)
    layout = (
        G,
        S,
        ndense_eff,
        RG,
        band,
        int(max_val),
        int(pos_mode),
        1,
        int(has_row_order),
        tuple(seg_lo),
        tuple(wm),
        tuple(wl),
    )
    return layout, src_of_stored, stored_of_src


def _encode_and_verify(
    csr: sp.csr_array,
    *,
    seg_width: int = 256,
    ndense: int = 0,
    pos_mode: int = 0,
    row_order: np.ndarray | None = None,
    nthreads: int = 2,
):
    N, G = csr.shape
    ip = np.ascontiguousarray(csr.indptr)
    idx = np.ascontiguousarray(csr.indices)
    dat = np.ascontiguousarray(csr.data)
    ip_i64 = int(ip.dtype == np.int64)
    idx_i64 = int(idx.dtype == np.int64)
    dk = _IN_KIND[dat.dtype]

    rnnz = np.zeros(N, dtype=np.uint32)
    ctot = np.zeros(N, dtype=np.uint64)
    gnnz = np.zeros(G, dtype=np.uint64)
    gsum = np.zeros(G, dtype=np.uint64)

    max_val = M.scan_csr_chunk(N, G, ip, ip_i64, idx, idx_i64, dat, dk, nthreads, rnnz, ctot, gnnz, gsum)

    layout, src_of_stored, stored_of_src = _make_test_layout(
        G,
        gnnz,
        max_val,
        seg_width=seg_width,
        ndense=ndense,
        pos_mode=pos_mode,
        has_row_order=int(row_order is not None),
    )

    src_rows = None
    if row_order is not None:
        src_rows = np.ascontiguousarray(row_order, dtype=np.int64)

    rlen = np.zeros(N, dtype=np.uint32)
    cnnz = np.zeros(N, dtype=np.uint32)
    ctot2 = np.zeros(N, dtype=np.uint64)

    payload, stats = M.encode_csr_payload(
        layout,
        src_of_stored,
        stored_of_src,
        N,
        ip,
        ip_i64,
        idx,
        idx_i64,
        dat,
        dk,
        src_rows,
        nthreads,
        rlen,
        cnnz,
        ctot2,
        True,
    )
    total_nnz = int(cnnz.sum(dtype=np.uint64))
    gnnz_st = gnnz[src_of_stored] if G > 0 else np.zeros(0, dtype=np.uint64)

    framed_data = M.frame_data_chunks(layout, src_of_stored, stored_of_src, N, total_nnz, [payload])
    aux_bytes = M.build_aux(layout, src_of_stored, stored_of_src, N, total_nnz, rlen, cnnz, ctot2, gnnz_st, src_rows)

    # 1. Clean-room pure-Python reference oracle (`spec/FORMAT.md`)
    ref = decode_store_ref(memoryview(framed_data), memoryview(aux_bytes))

    # Canonicalize input CSR (sum duplicates, eliminate zeros, cast to uint64 for exact comparison)
    canon = sp.csr_array((dat.astype(np.uint64), idx.astype(np.int64), ip.astype(np.int64)), shape=(N, G))
    canon.sum_duplicates()
    canon.eliminate_zeros()

    assert ref.n_rows == N
    assert ref.n_cols == G
    assert ref.total_nnz == canon.nnz
    np.testing.assert_array_equal(ref.csr.indptr, canon.indptr)
    np.testing.assert_array_equal(ref.csr.indices, canon.indices)
    np.testing.assert_array_equal(ref.csr.data.astype(np.uint64), canon.data)

    # 2. C11 CoreStore + deep bitstream validator + CoreView (dense, CSR, CSC)
    store = M.CoreStore(framed_data, len(framed_data), aux_bytes, True)
    store.validate_records(nthreads)

    view = M.CoreView(store, N, G)
    dense_out = np.empty((N, G), dtype=np.uint32)
    M.to_dense(view, dense_out, M.OK_U32, False, nthreads)
    np.testing.assert_array_equal(dense_out.astype(np.uint64), canon.toarray())

    csr_ip = np.empty(N + 1, dtype=np.int64)
    got_nnz = M.to_csr_indptr(view, False, nthreads, csr_ip)
    assert got_nnz == canon.nnz
    csr_idx = np.empty(got_nnz, dtype=np.int32)
    csr_dat = np.empty(got_nnz, dtype=np.uint32)
    M.to_csr_fill(view, False, csr_ip, csr_idx, 0, csr_dat, M.OK_U32, nthreads)
    np.testing.assert_array_equal(csr_ip, canon.indptr)
    np.testing.assert_array_equal(csr_idx, canon.indices)
    np.testing.assert_array_equal(csr_dat.astype(np.uint64), canon.data)

    csc_ref = canon.tocsc()
    csc_ref.sort_indices()
    csc_ip = np.empty(G + 1, dtype=np.int64)
    got_csc_nnz = M.to_csc_indptr(view, False, nthreads, csc_ip)
    assert got_csc_nnz == csc_ref.nnz
    csc_idx = np.empty(got_csc_nnz, dtype=np.int32)
    csc_dat = np.empty(got_csc_nnz, dtype=np.uint32)
    M.to_csc_fill(view, False, csc_ip, csc_idx, 0, csc_dat, M.OK_U32, nthreads)
    np.testing.assert_array_equal(csc_ip, csc_ref.indptr)
    np.testing.assert_array_equal(csc_idx, csc_ref.indices)
    np.testing.assert_array_equal(csc_dat.astype(np.uint64), csc_ref.data)

    return store, stats, layout, src_of_stored, stored_of_src


def test_pack_unpack_u32_all_modes():
    rng = np.random.default_rng(42)
    cases = [
        np.zeros(0, dtype=np.uint32),
        np.zeros(513, dtype=np.uint32),
        np.full(300, 123456789, dtype=np.uint32),
        rng.geometric(0.35, size=1000).astype(np.uint32),  # Rice-k mode
        rng.integers(1000, 1050, size=600, dtype=np.uint32),  # FOR-b with non-zero min
        np.array([0, 1, 0x7FFFFFFF, 0x80000000, 0xFFFFFFFE, 0xFFFFFFFF], dtype=np.uint32),
    ]
    for arr in cases:
        packed = M.pack_u32(arr)
        out = np.empty_like(arr)
        M.unpack_u32(packed, arr.size, out)
        np.testing.assert_array_equal(out, arr)


def test_all_four_position_containers_and_checkpoints():
    """Craft rows spanning sparse, clustered, medium, near-dense, and 100%-dense regimes (`m > 64`)."""
    rng = np.random.default_rng(7)
    G = 600
    rows = []

    # Row 0: ultra-sparse (EF-64)
    r0 = np.zeros(G, dtype=np.uint32)
    r0[[3, 97, 250, 411, 598]] = [1, 2, 1, 5, 3]
    rows.append(r0)

    # Row 1: clustered / narrow-gap run with m > 64 -> CRice-64 with checkpoints
    r1 = np.zeros(G, dtype=np.uint32)
    cols_crice = np.arange(0, 220, 2)  # 110 entries in segment 0 (`m=110 > 64`, gap=1)
    r1[cols_crice] = rng.integers(1, 8, size=cols_crice.size, dtype=np.uint32)
    rows.append(r1)

    # Row 2: ~50% density across 300 columns -> Bitmap-64 with checkpoints
    r2 = np.zeros(G, dtype=np.uint32)
    cols_bm = rng.choice(300, size=150, replace=False)
    r2[cols_bm] = rng.integers(1, 4, size=cols_bm.size, dtype=np.uint32)
    rows.append(r2)

    # Row 3: 97% dense in segment -> Absent-EF-64 with checkpoints (`m > 64, m < U`)
    r3 = np.ones(G, dtype=np.uint32)
    r3[[5, 77, 199, 310, 450]] = 0
    rows.append(r3)

    # Row 4: 100% dense -> Absent-EF-64 `m == U` (`0` position bits!) and `all_ones` (`1` value bit!)
    r4 = np.ones(G, dtype=np.uint32)
    rows.append(r4)

    # Row 5: empty cell (`0` bytes)
    rows.append(np.zeros(G, dtype=np.uint32))

    mat = sp.csr_array(np.vstack(rows))
    _, stats, _, _, _ = _encode_and_verify(mat, seg_width=300, ndense=0)
    # Verify all 4 container tags were exercised!
    assert stats["n_crice64"] > 0
    assert stats["n_ef64"] > 0
    assert stats["n_bitmap64"] > 0
    assert stats["n_absef64"] > 0
    assert stats["n_all_ones"] > 0

    # Also test with `ndense=1` (implicit Bitmap-64 in segment 0 with 0 tag bits) and `pos_mode=1`
    _encode_and_verify(mat, seg_width=300, ndense=1, pos_mode=0)
    _encode_and_verify(mat, seg_width=300, ndense=0, pos_mode=1)


def test_value_planes_and_uint32_overflow_boundaries():
    """Exercise `np_u = 0, 1, 2` (`m > 64` Q2 checkpoints) and 31-bit / 32-bit `uint32` max counts."""
    rng = np.random.default_rng(123)
    G = 200
    rows = []

    # Row 0: all ones (`all_ones == 1`)
    r0 = np.zeros(G, dtype=np.uint32)
    r0[:100] = 1
    rows.append(r0)

    # Row 1: mixture of 1, 2, 3 across 140 entries -> exercises `np_u == 2` with `m > 64` Q2 checkpoints!
    r1 = np.zeros(G, dtype=np.uint32)
    r1[:140] = rng.choice(np.array([1, 2, 3], dtype=np.uint32), size=140, p=[0.65, 0.20, 0.15])
    rows.append(r1)

    # Row 2: counts around 30-bit, 31-bit (`raw_vw == 31 -> val_w = 32`), and `2^32 - 1` (`4294967295`)!
    r2 = np.ones(G, dtype=np.uint32)
    r2[0] = (1 << 30) - 1
    r2[1] = (1 << 30) + 77  # raw_vw == 31 boundary!
    r2[2] = (1 << 31) - 1
    r2[3] = 1 << 31
    r2[4] = 0xFFFFFFFE
    r2[5] = 0xFFFFFFFF
    rows.append(r2)

    mat = sp.csr_array(np.vstack(rows))
    _, stats, _, _, _ = _encode_and_verify(mat, seg_width=200)
    assert stats["n_ovf_entries"] >= 6


@pytest.mark.parametrize(
    "dtype",
    [
        np.int8,
        np.uint8,
        np.int16,
        np.uint16,
        np.int32,
        np.uint32,
        np.int64,
        np.uint64,
        np.float32,
        np.float64,
        np.bool_,
    ],
)
def test_all_11_input_dtypes_unsorted_dups_and_zeros(dtype):
    """Verify all 11 input dtypes, including explicit zeros, unsorted indices, and duplicate col summation."""
    if dtype == np.bool_:
        ip = np.array([0, 4, 6], dtype=np.int32)
        idx = np.array([5, 2, 0, 3, 4, 1], dtype=np.int32)
        dat = np.array([True, False, True, True, False, True], dtype=np.bool_)
        csr = sp.csr_array((dat, idx, ip), shape=(2, 8))
        _encode_and_verify(csr, seg_width=4)
        return

    # Construct non-canonical CSR manually (unsorted columns + duplicate column 2 + explicit zero)
    ip = np.array([0, 5, 5, 8], dtype=np.int64)
    idx = np.array([7, 2, 4, 2, 0, 6, 1, 6], dtype=np.int64)
    dat = np.array([3, 5, 0, 4, 1, 2, 9, 1], dtype=dtype)
    csr = sp.csr_array((dat, idx, ip), shape=(3, 10))
    # Force non-canonical arrays back onto csr_array in case scipy sorted them
    csr.indptr = ip
    csr.indices = idx
    csr.data = dat
    _encode_and_verify(csr, seg_width=4)


def test_invalid_counts_rejected_cleanly():
    ip = np.array([0, 2], dtype=np.int64)
    idx = np.array([0, 1], dtype=np.int32)
    rnnz = np.zeros(1, dtype=np.uint32)
    ctot = np.zeros(1, dtype=np.uint64)
    gnnz = np.zeros(4, dtype=np.uint64)
    gsum = np.zeros(4, dtype=np.uint64)

    # Negative int32
    with pytest.raises(ValueError, match="negative"):
        M.scan_csr_chunk(1, 4, ip, 1, idx, 0, np.array([1, -2], dtype=np.int32), M.IN_I32, 1, rnnz, ctot, gnnz, gsum)

    # Negative float64
    with pytest.raises(ValueError, match="negative"):
        M.scan_csr_chunk(1, 4, ip, 1, idx, 0, np.array([1.0, -1.0], dtype=np.float64), M.IN_F64, 1, rnnz, ctot, gnnz, gsum)

    # Fractional float32 / NaN / Inf
    for bad in ([1.0, 2.5], [1.0, np.nan], [1.0, np.inf]):
        with pytest.raises(ValueError, match="non-integer|NaN"):
            M.scan_csr_chunk(1, 4, ip, 1, idx, 0, np.array(bad, dtype=np.float64), M.IN_F64, 1, rnnz, ctot, gnnz, gsum)

    # > uint32 max in int64 / uint64 / duplicate sum
    with pytest.raises(OverflowError):
        M.scan_csr_chunk(
            1, 4, ip, 1, idx, 0, np.array([1, 1 << 33], dtype=np.int64), M.IN_I64, 1, rnnz, ctot, gnnz, gsum
        )
    # Duplicate column sum exceeding 0xFFFFFFFF
    with pytest.raises(OverflowError):
        M.scan_csr_chunk(
            1,
            4,
            ip,
            1,
            np.array([2, 2], dtype=np.int32),
            0,
            np.array([0xFFFFFFFF, 1], dtype=np.uint32),
            M.IN_U32,
            1,
            rnnz,
            ctot,
            gnnz,
            gsum,
        )


def test_degenerate_shapes_wide_segments_and_row_order():
    # 0x0, 0x10, 10x0, all-zero 12x15, 1x1
    for shape, data_fn in [
        ((0, 0), lambda: np.zeros((0, 0), dtype=np.uint32)),
        ((0, 10), lambda: np.zeros((0, 10), dtype=np.uint32)),
        ((10, 0), lambda: np.zeros((10, 0), dtype=np.uint32)),
        ((12, 15), lambda: np.zeros((12, 15), dtype=np.uint32)),
        ((1, 1), lambda: np.array([[7]], dtype=np.uint32)),
    ]:
        _encode_and_verify(sp.csr_array(data_fn()))

    # Wide 1 x 5000 all-ones segment (`Absent-EF` `m == U == 5000`, `0` pos bits + `1` value bit -> tiny payload!)
    wide = sp.csr_array(np.ones((2, 5000), dtype=np.uint32))
    _encode_and_verify(wide, seg_width=5000)

    # Physical row permutation (`has_row_order == 1`)
    rng = np.random.default_rng(99)
    dense = (rng.random((60, 80)) < 0.18).astype(np.uint32) * rng.integers(1, 20, size=(60, 80), dtype=np.uint32)
    perm = rng.permutation(60).astype(np.int64)
    _encode_and_verify(sp.csr_array(dense), seg_width=32, row_order=perm)


def test_shuffle_frame_rows_and_transcode_rows_with_duplicates():
    rng = np.random.default_rng(2026)
    N, G = 80, 90
    dense = (rng.random((N, G)) < 0.22).astype(np.uint32) * rng.integers(1, 15, size=(N, G), dtype=np.uint32)
    dense[:, [10, 44]] = 0  # include dead columns
    perm = rng.permutation(N).astype(np.int64)
    store, _, layout, src_of_stored, stored_of_src = _encode_and_verify(
        sp.csr_array(dense), seg_width=32, row_order=perm
    )

    # 1. `shuffle_frame_rows`: slice/reorder/duplicate rows without touching bitstreams!
    row_sel = np.array([5, 0, 5, 79, 12, 33, 12], dtype=np.int64)
    rbo = np.empty(N + 1, dtype=np.uint64)
    cnnz = np.empty(N, dtype=np.uint32)
    ctot = np.empty(N, dtype=np.uint64)
    gnnz_st = np.empty(G, dtype=np.uint64)
    sor = np.empty(N, dtype=np.int64)
    store.fill_metadata(rbo, cnnz, ctot, gnnz_st, None, None, None, sor)

    st_sel = sor[row_sel]
    rlen_sub = (rbo[st_sel + 1] - rbo[st_sel]).astype(np.uint32)
    dst_off = np.zeros(row_sel.size + 1, dtype=np.uint64)
    dst_off[1:] = np.cumsum(rlen_sub, dtype=np.uint64)
    cnnz_sub = cnnz[st_sel]
    ctot_sub = ctot[st_sel]
    tot_nnz_sub = int(cnnz_sub.sum(dtype=np.uint64))

    sub_layout = (
        G,
        layout[1],
        layout[2],
        layout[3],
        256,
        layout[5],
        layout[6],
        0,  # gene_nnz_exact = False on fast row slice!
        0,
        layout[9],
        layout[10],
        layout[11],
    )
    sub_data = M.shuffle_frame_rows(
        sub_layout, src_of_stored, stored_of_src, tot_nnz_sub, store, None, st_sel, dst_off, 2
    )
    sub_aux = M.build_aux(
        sub_layout, src_of_stored, stored_of_src, row_sel.size, tot_nnz_sub, rlen_sub, cnnz_sub, ctot_sub, gnnz_st, None
    )
    ref_sub = decode_store_ref(memoryview(sub_data), memoryview(sub_aux))
    np.testing.assert_array_equal(ref_sub.csr.toarray(), dense[row_sel])

    # 2. `scan_store_subset` + `transcode_rows` with reordered + duplicated columns!
    col_sel = np.array([7, 2, 7, 10, 55, 0, 55, 89], dtype=np.int64)
    keep_old = np.zeros(G, dtype=np.uint8)
    old_sids = stored_of_src[col_sel]
    keep_old[old_sids] = 1
    want_mask = (1 << layout[1]) - 1

    out_gnnz_old = np.zeros(G, dtype=np.uint64)
    out_gsum_old = np.zeros(G, dtype=np.uint64)
    max_sub = M.scan_store_subset(store, st_sel, st_sel.size, keep_old, want_mask, 2, out_gnnz_old, out_gsum_old)

    new_G = col_sel.size
    new_gnnz = out_gnnz_old[old_sids]
    dst_layout, dst_src, dst_st = _make_test_layout(new_G, new_gnnz, max_sub, seg_width=4)

    new_st_of_old = np.full(G, -1, dtype=np.int32)
    counts = np.bincount(old_sids, minlength=G)
    has_dup = bool(np.any(counts > 1))
    assert has_dup
    dup_ptr = np.zeros(G + 1, dtype=np.int64)
    dup_ptr[1:] = np.cumsum(counts, dtype=np.int64)
    dup_new_st = np.empty(new_G, dtype=np.int32)
    cur = dup_ptr[:-1].copy()
    for co, old_sid in enumerate(old_sids):
        nst = int(dst_st[co])
        new_st_of_old[old_sid] = nst
        dup_new_st[cur[old_sid]] = nst
        cur[old_sid] += 1
    # Sort each stored col's duplicate target list
    for sid in range(G):
        a, b = dup_ptr[sid], dup_ptr[sid + 1]
        if b - a > 1:
            dup_new_st[a:b] = np.sort(dup_new_st[a:b])

    tr_rlen = np.zeros(st_sel.size, dtype=np.uint32)
    tr_cnnz = np.zeros(st_sel.size, dtype=np.uint32)
    tr_ctot = np.zeros(st_sel.size, dtype=np.uint64)
    tr_data = M.transcode_rows(
        store,
        dst_layout,
        dst_src,
        dst_st,
        st_sel,
        st_sel.size,
        new_st_of_old,
        dup_ptr,
        dup_new_st,
        want_mask,
        2,
        tr_rlen,
        tr_cnnz,
        tr_ctot,
    )
    tr_nnz = int(tr_cnnz.sum(dtype=np.uint64))
    tr_gnnz_st = new_gnnz[dst_src]
    tr_aux = M.build_aux(
        dst_layout, dst_src, dst_st, st_sel.size, tr_nnz, tr_rlen, tr_cnnz, tr_ctot, tr_gnnz_st, None
    )
    ref_tr = decode_store_ref(memoryview(tr_data), memoryview(tr_aux))
    expected_sub = dense[np.ix_(row_sel, col_sel)]
    np.testing.assert_array_equal(ref_tr.csr.toarray(), expected_sub)


def test_checksum_corruption_detected():
    mat = sp.csr_array(np.array([[1, 0, 3], [0, 5, 2]], dtype=np.uint32))
    store, _, _, _, _ = _encode_and_verify(mat)
    raw = bytearray(store.framed_data_bytes().tobytes())
    raw[-1] ^= 0x01  # flip 1 bit in record payload
    # Rebuild valid aux to pair with corrupted data
    layout, s_src, s_st = _make_test_layout(3, np.array([1, 1, 2], dtype=np.uint64), 5)
    aux = M.build_aux(
        layout,
        s_src,
        s_st,
        2,
        4,
        np.array([len(raw) - 64, 0], dtype=np.uint32),
        np.array([2, 2], dtype=np.uint32),
        np.array([4, 7], dtype=np.uint64),
        np.array([2, 1, 1], dtype=np.uint64),
        None,
    )
    with pytest.raises(CorruptFormatError):
        M.CoreStore(raw, len(raw), aux, True)
