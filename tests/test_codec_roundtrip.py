"""Codec Conformance & Round-Trip Tests (`2codec-lean`: `encode.c`, `validate.c`, `decode.h`, `kernels.cu` vs `ref_decoder.py`).

Verifies bit-for-bit spec conformance and exact integer/floating-point parity across:
- `FOR-256` / Rice metadata packing (`pack_u32` / `unpack_u32`)
- 1-bit sparse `tag_bits` Zone-0 layout (`S <= 32` and `S > 32` up to `64` tiles) and all 3 internal position regimes:
  `Bitmap-64` (`tag == 0`, including `U > 1024, m > 64` checkpoints and `>= 20%` speed-guard boundary),
  `Present SEF-64` (`tag == 1`, `2*m <= U`, including `max_hq == 0` and `m > 64` checkpoints), and
  `Absent SEF-64` (`tag == 2`, `2*m > U`, including `m == U` `0`-bit fast path, `m > 64` present checkpoints, and `z > 64` absent checkpoints)
- Lean Multimodal Value Engine (`all_ones` fast pre-scan, `k in 0..22` with `k_hdr == 7` escape, `np_u in {0, 1, 2}`,
  `ovf_mode == 0` sparse pairs vs `ovf_mode == 1` dense mask + checkpoints + `val_w in 0..32`, corrupt `np_u == 3` rejection)
- All 5 cross-operation performance guards (`_plan.py` `U >= 64` & decode amortization, `k >= 5` `sscm_vchunk_gt1` SIMD transpose,
  32-entry GPU LUT & pure-register `Absent-SEF-64`, 64-entry lazy CPU LUT + single-load `SpMM`/`rSpMM` + `to_csr` radix sort,
  and `> 170k`-column `reduce` / `reduce_u64` contiguous mutex merge + `dense_f32_shifted` stored-order `slot_csum`)
- `EmuBackend` GPU parity across `T1`, `T2`, `T4_tok`, `T4_csr`, `SpMM`/`rSpMM`, reductions, and `stream` DataLoader mode.
"""

from __future__ import annotations

import struct
import sys
from pathlib import Path

import numpy as np
import pytest
import scipy.sparse as sp

from sscm._lib import CorruptFormatError, M

sys.path.insert(0, str(Path(__file__).resolve().parent / "conformance"))
from ref_decoder import CorruptFormatError as RefCorruptError, decode_store_ref, xxh64_ref  # noqa: E402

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
    if active.size > 0:
        order = np.lexsort((active, -gene_nnz[active]))
        active_sorted = active[order]
    else:
        active_sorted = active

    tile_col_cuts = [0]
    wm = []
    wl = []
    src_parts = []
    pos = 0
    while pos < active_sorted.size and len(wm) < 64:
        rem_segs = 64 - len(wm)
        u = seg_width if rem_segs > 1 else (active_sorted.size - pos)
        u = min(u, active_sorted.size - pos)
        seg_cols = np.sort(active_sorted[pos : pos + u]).astype(np.int32)
        src_parts.append(seg_cols)
        tile_col_cuts.append(tile_col_cuts[-1] + int(u))
        wm.append(_bw(u - 1) if u > 1 else 0)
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
        tuple(tile_col_cuts),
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
        rng.geometric(0.35, size=1000).astype(np.uint32),
        rng.integers(1000, 1050, size=600, dtype=np.uint32),
        np.array([0, 1, 0x7FFFFFFF, 0x80000000, 0xFFFFFFFE, 0xFFFFFFFF], dtype=np.uint32),
    ]
    for arr in cases:
        packed = M.pack_u32(arr)
        out = np.empty_like(arr)
        M.unpack_u32(packed, arr.size, out)
        np.testing.assert_array_equal(out, arr)


def test_2codec_lean_all_position_regimes_checkpoints_and_gt32_segments():
    """Verify `Bitmap-64`, `Present SEF-64` (`m <= 64` & `m > 64`), and `Absent SEF-64` (`m == U`, `z <= 64`,
    `z > 64` with absent checkpoints, and `>= 20%` speed guard choosing `Bitmap-64` around 55..75% density),
    plus `S = 48 > 32` sparse tiles exercising both halves of the 64-bit `tag_bits` word on CPU & GPU `emu`.
    """
    import sscm

    rng = np.random.default_rng(7)
    G = 1200  # > 1024 so Bitmap-64 with m > 64 writes checkpoints too!
    rows = []

    # Row 0: ultra-sparse -> Present SEF-64 (m <= 64)
    r0 = np.zeros(G, dtype=np.uint32)
    r0[[3, 97, 250, 411, 888, 1198]] = [1, 2, 1, 5, 3, 4]
    rows.append(r0)

    # Row 1: sparse with m = 110 > 64 -> Present SEF-64 with checkpoints
    r1 = np.zeros(G, dtype=np.uint32)
    cols_sef = np.sort(rng.choice(G, size=110, replace=False))
    r1[cols_sef] = rng.integers(1, 8, size=cols_sef.size, dtype=np.uint32)
    rows.append(r1)

    # Row 2: ~65% density (`2*m > U`, `ab * 5 > bmb * 4`) -> speed guard selects Bitmap-64 (`U = 1200 > 1024, m > 64` checkpoints!)
    r2 = np.zeros(G, dtype=np.uint32)
    cols_bm = rng.choice(G, size=780, replace=False)
    r2[cols_bm] = rng.integers(1, 4, size=cols_bm.size, dtype=np.uint32)
    rows.append(r2)

    # Row 3: ~93% dense (`z = 80 > 64`, `ab * 5 <= bmb * 4`) -> Absent-SEF-64 with BOTH `ncp_p` AND `ncp_a` checkpoints!
    r3 = np.ones(G, dtype=np.uint32) * 2
    abs3 = rng.choice(G, size=80, replace=False)
    r3[abs3] = 0
    rows.append(r3)

    # Row 4: 99.5% dense (`z = 5 <= 64`) -> Absent-SEF-64
    r4 = np.ones(G, dtype=np.uint32)
    r4[[0, 77, 199, 610, 1199]] = 0
    rows.append(r4)

    # Row 5: 100% dense (`m == U`) -> Absent-SEF-64 `0` position bits + `all_ones` `1` value bit!
    rows.append(np.ones(G, dtype=np.uint32))

    # Row 6: empty cell (`0` bytes)
    rows.append(np.zeros(G, dtype=np.uint32))

    arr = np.vstack(rows)
    mat = sp.csr_array(arr)
    _, stats, _, _, _ = _encode_and_verify(mat, seg_width=1200, ndense=0)
    assert stats["n_sef64"] >= 2
    assert stats["n_bitmap64"] >= 1
    assert stats["n_absef64"] >= 3
    assert stats["n_all_ones"] >= 2

    # Also verify `S = 48` tiles (`ndense = 3`, `n_sp <= 45`) so `tag_bits` spans > 32 bits in `decode.h` & `kernels.cu`!
    _, stats_48, layout_48, sos_48, sts_48 = _encode_and_verify(mat, seg_width=25, ndense=3)
    assert layout_48[1] == 48
    assert stats_48["n_bitmap64"] > 0 and stats_48["n_sef64"] > 0 and stats_48["n_absef64"] > 0

    # Verify narrow `<= 64`-col `to_dense` and `to_csc` sub-chunk seek paths across all 3 codecs!
    st_hi = sscm.encode_csr(sp.csr_matrix(arr), band=1200, max_tile_cols=1, validate=True)
    X_hi = sscm.SSCMMatrix(st_hi, dtype=np.float64)
    narrow_cols = np.array([0, 3, 63, 64, 65, 77, 199, 600, 610, 1023, 1024, 1198, 1199], dtype=np.int64)
    np.testing.assert_array_equal(X_hi[:, narrow_cols].toarray(), arr[:, narrow_cols].astype(np.float64))
    np.testing.assert_array_equal(X_hi[:, narrow_cols].tocsc().toarray(), arr[:, narrow_cols].astype(np.float64))
    np.testing.assert_array_equal(
        np.asfortranarray(X_hi[:, narrow_cols].toarray()), arr[:, narrow_cols].astype(np.float64)
    )

    # Verify `EmuBackend` GPU parity on `S = 48` multi-tile store across `T1`, `T2`, `T4_csr`, `T4_tok`, and `stream`!
    st_48 = sscm.encode_csr(sp.csr_matrix(arr), max_tile_cols=48, band=25, RG=4, validate=True)
    X_cpu = sscm.SSCMMatrix(st_48, dtype=np.float32)
    X_gpu = X_cpu.to_device("emu")
    np.testing.assert_allclose(X_gpu.toarray(), arr.astype(np.float32), rtol=1e-6, atol=0.0)
    np.testing.assert_allclose(X_gpu.read_dense([0, 1, 2, 3, 5, 6], cols=narrow_cols), arr[[0, 1, 2, 3, 5, 6]][:, narrow_cols].astype(np.float32))
    np.testing.assert_allclose(X_gpu.tocsr().toarray(), arr.astype(np.float32), rtol=1e-6, atol=0.0)
    t_ids, t_vals, t_len = X_gpu.read_tokens(np.arange(arr.shape[0]), max_tokens=256)
    assert int(t_len[0]) == 6 and int(t_len[6]) == 0

    loader = sscm.torch.SSCMDataLoader(
        X_cpu, batch_size=3, shuffle=False, mode="dense", residence="stream", backend="emu", as_torch=False
    )
    batches = [np.asarray(bx) for bx in loader]
    np.testing.assert_allclose(np.vstack(batches), arr.astype(np.float32), rtol=1e-6, atol=0.0)


def test_value_planes_lut32_and_uint32_overflow_boundaries():
    """Exercise `np_u = 0, 1, 2`, 32-entry GPU LUT & 64-entry lazy CPU LUT (`x in 1..100`), `k < 5` vs `k >= 5`
    `sscm_vchunk_gt1` single-load SpMM/rSpMM, and 31-bit / 32-bit `uint32` max counts.
    """
    import sscm

    rng = np.random.default_rng(123)
    G = 220
    rows = []

    # Row 0: all ones (`all_ones == 1` fast pre-scan)
    r0 = np.zeros(G, dtype=np.uint32)
    r0[:100] = 1
    rows.append(r0)

    # Row 1: mixture of 1, 2, 3 across 140 entries -> `k < 5`, `np_u == 2` with `m > 64` Q2 checkpoints!
    r1 = np.zeros(G, dtype=np.uint32)
    r1[:140] = rng.choice(np.array([1, 2, 3], dtype=np.uint32), size=140, p=[0.65, 0.20, 0.15])
    rows.append(r1)

    # Row 2: counts spanning `1..90` (`k >= 5` SIMD transpose in `sscm_vchunk_gt1`, hitting `x < 32`, `32 <= x < 64`, `x >= 64` in LUT!)
    r2 = np.zeros(G, dtype=np.uint32)
    r2[:160] = rng.integers(1, 91, size=160, dtype=np.uint32)
    r2[:15] = 1  # mix `== 1` and `> 1` in same sub-chunk for `eq = (~gt1) & emask`!
    rows.append(r2)

    # Row 3: 30-bit, 31-bit (`raw_vw == 31 -> val_w = 32`), and `2^32 - 1`!
    r3 = np.ones(G, dtype=np.uint32)
    r3[0] = (1 << 30) - 1
    r3[1] = (1 << 30) + 77
    r3[2] = (1 << 31) - 1
    r3[3] = 1 << 31
    r3[4] = 0xFFFFFFFE
    r3[5] = 0xFFFFFFFF
    rows.append(r3)

    arr = np.vstack(rows)
    mat = sp.csr_array(arr)
    _, stats, _, _, _ = _encode_and_verify(mat, seg_width=220)
    assert stats["n_ovf_entries"] >= 6

    # Verify LUT evaluation + single-load `fast_gt1` SpMM & rSpMM across CPU and GPU `emu`!
    st = sscm.encode_csr(sp.csr_matrix(arr), band=220, validate=True)
    X_cpu = sscm.SSCMMatrix(st, dtype=np.float64)
    r_vec = rng.uniform(0.5, 1.7, size=(arr.shape[0], 1))
    c_vec = rng.uniform(0.6, 1.4, size=(1, G))
    X_lut_c = np.log1p(X_cpu * r_vec) * c_vec
    X_lut_g = X_lut_c.to_device("emu")
    ref_lut = np.log1p(arr.astype(np.float64) * r_vec) * c_vec

    W = rng.standard_normal((G, 6))
    U = rng.standard_normal((5, arr.shape[0]))
    np.testing.assert_allclose(X_lut_c.toarray(), ref_lut, rtol=1e-12, atol=1e-12)
    np.testing.assert_allclose(X_lut_g.toarray(), ref_lut, rtol=1e-12, atol=1e-12)
    np.testing.assert_allclose(X_lut_c @ W, ref_lut @ W, rtol=1e-12, atol=1e-11)
    np.testing.assert_allclose(X_lut_g @ W, ref_lut @ W, rtol=1e-12, atol=1e-11)
    np.testing.assert_allclose(U @ X_lut_c, U @ ref_lut, rtol=1e-12, atol=1e-11)
    np.testing.assert_allclose(U @ X_lut_g, U @ ref_lut, rtol=1e-12, atol=1e-11)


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

    ip = np.array([0, 5, 5, 8], dtype=np.int64)
    idx = np.array([7, 2, 4, 2, 0, 6, 1, 6], dtype=np.int64)
    dat = np.array([3, 5, 0, 4, 1, 2, 9, 1], dtype=dtype)
    csr = sp.csr_array((dat, idx, ip), shape=(3, 10))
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

    with pytest.raises(ValueError, match="negative"):
        M.scan_csr_chunk(1, 4, ip, 1, idx, 0, np.array([1, -2], dtype=np.int32), M.IN_I32, 1, rnnz, ctot, gnnz, gsum)

    with pytest.raises(ValueError, match="negative"):
        M.scan_csr_chunk(
            1, 4, ip, 1, idx, 0, np.array([1.0, -1.0], dtype=np.float64), M.IN_F64, 1, rnnz, ctot, gnnz, gsum
        )

    for bad in ([1.0, 2.5], [1.0, np.nan], [1.0, np.inf]):
        with pytest.raises(ValueError, match="non-integer|NaN"):
            M.scan_csr_chunk(
                1, 4, ip, 1, idx, 0, np.array(bad, dtype=np.float64), M.IN_F64, 1, rnnz, ctot, gnnz, gsum
            )

    with pytest.raises(OverflowError):
        M.scan_csr_chunk(
            1, 4, ip, 1, idx, 0, np.array([1, 1 << 33], dtype=np.int64), M.IN_I64, 1, rnnz, ctot, gnnz, gsum
        )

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
    for shape, data_fn in [
        ((0, 0), lambda: np.zeros((0, 0), dtype=np.uint32)),
        ((0, 10), lambda: np.zeros((0, 10), dtype=np.uint32)),
        ((10, 0), lambda: np.zeros((10, 0), dtype=np.uint32)),
        ((12, 15), lambda: np.zeros((12, 15), dtype=np.uint32)),
        ((1, 1), lambda: np.array([[7]], dtype=np.uint32)),
    ]:
        _encode_and_verify(sp.csr_array(data_fn()))

    # Wide 2 x 5000 all-ones tile (`Absent-SEF-64` `m == U == 5000`, `0` pos bits + `1` value bit -> 2 bytes/row!)
    wide = sp.csr_array(np.ones((2, 5000), dtype=np.uint32))
    _encode_and_verify(wide, seg_width=5000)

    rng = np.random.default_rng(99)
    dense = (rng.random((60, 80)) < 0.18).astype(np.uint32) * rng.integers(1, 20, size=(60, 80), dtype=np.uint32)
    perm = rng.permutation(60).astype(np.int64)
    _encode_and_verify(sp.csr_array(dense), seg_width=32, row_order=perm)


def test_shuffle_frame_rows_and_transcode_rows_with_duplicates():
    rng = np.random.default_rng(2026)
    N, G = 80, 90
    dense = (rng.random((N, G)) < 0.22).astype(np.uint32) * rng.integers(1, 15, size=(N, G), dtype=np.uint32)
    dense[:, [10, 44]] = 0
    perm = rng.permutation(N).astype(np.int64)
    store, _, layout, src_of_stored, stored_of_src = _encode_and_verify(
        sp.csr_array(dense), seg_width=32, row_order=perm
    )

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
        0,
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
    assert bool(np.any(counts > 1))
    dup_ptr = np.zeros(G + 1, dtype=np.int64)
    dup_ptr[1:] = np.cumsum(counts, dtype=np.int64)
    dup_new_st = np.empty(new_G, dtype=np.int32)
    cur = dup_ptr[:-1].copy()
    for co, old_sid in enumerate(old_sids):
        nst = int(dst_st[co])
        new_st_of_old[old_sid] = nst
        dup_new_st[cur[old_sid]] = nst
        cur[old_sid] += 1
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
    np.testing.assert_array_equal(ref_tr.csr.toarray(), dense[np.ix_(row_sel, col_sel)])


def test_checksum_corruption_detected():
    mat = sp.csr_array(np.array([[1, 0, 3], [0, 5, 2]], dtype=np.uint32))
    store, _, _, _, _ = _encode_and_verify(mat)
    raw = bytearray(store.framed_data_bytes().tobytes())
    raw[-1] ^= 0x01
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


def test_escape_uncapped_k_8_12_18_22_and_compute_widths():
    """Verify `k_hdr == 7` (`4`-bit `k_ext` for `k = 7..22`), `compute_widths` on `max_value = 10_000_000` / `2^32 - 1`,
    CPU ops (`X[:, cols]`, `SpMM`, `rSpMM`, `to_csr`), and GPU warp-emulator parity.
    """
    import sscm

    rng = np.random.default_rng(202604)
    G = 280
    rows = []

    r0 = np.zeros(G, dtype=np.uint32)
    r0[:180] = rng.integers(1, 513, size=180, dtype=np.uint32)
    rows.append(r0)

    r1 = np.zeros(G, dtype=np.uint32)
    r1[:160] = rng.integers(1, 12_001, size=160, dtype=np.uint32)
    rows.append(r1)

    r2 = np.zeros(G, dtype=np.uint32)
    r2[:150] = rng.integers(1, 700_001, size=150, dtype=np.uint32)
    rows.append(r2)

    r3 = np.zeros(G, dtype=np.uint32)
    r3[:140] = rng.integers(1, 10_000_001, size=140, dtype=np.uint32)
    r3[0] = 10_000_000
    rows.append(r3)

    r4 = np.zeros(G, dtype=np.uint32)
    r4[rng.choice(G, size=25, replace=False)] = rng.integers(1, 12, size=25, dtype=np.uint32)
    rows.append(r4)

    arr = np.vstack(rows)
    csr = sp.csr_array(arr)
    _, stats, _, _, _ = _encode_and_verify(csr, seg_width=280)
    assert stats["n_k_ext"] >= 4
    assert stats["n_ovf_entries"] == 0
    assert stats["n_ovf_mode0"] == 0
    assert stats["n_ovf_mode1"] == 0

    st_10m = sscm.encode_csr(sp.csr_matrix(arr), validate=True)
    ref_10m = decode_store_ref(st_10m.framed_data_view(), st_10m.framed_aux_view())
    np.testing.assert_array_equal(ref_10m.csr.toarray(), arr)

    arr_u32max = arr.copy()
    arr_u32max[3, 1] = np.uint32(0xFFFFFFFF)
    st_max = sscm.encode_csr(sp.csr_matrix(arr_u32max), validate=True)
    X_cpu = sscm.SSCMMatrix(st_max, dtype=np.float64)
    np.testing.assert_array_equal(X_cpu.toarray(), arr_u32max.astype(np.float64))
    np.testing.assert_array_equal(X_cpu.tocsr().toarray(), arr_u32max.astype(np.float64))

    cols = np.array([0, 1, 7, 63, 64, 127, 128, 179, 250, 1], dtype=np.int64)
    np.testing.assert_array_equal(X_cpu[:, cols].tocsc().toarray(), arr_u32max[:, cols].astype(np.float64))

    W = rng.standard_normal((G, 5))
    U = rng.standard_normal((3, arr_u32max.shape[0]))
    r_vec = rng.uniform(0.5, 1.8, size=(arr_u32max.shape[0], 1))
    np.testing.assert_allclose(X_cpu @ W, arr_u32max.astype(np.float64) @ W, rtol=1e-11, atol=1e-9)
    np.testing.assert_allclose(U @ X_cpu, U @ arr_u32max.astype(np.float64), rtol=1e-11, atol=1e-9)
    X_norm = np.log1p(X_cpu * r_vec)
    ref_norm = np.log1p(arr_u32max.astype(np.float64) * r_vec)
    np.testing.assert_allclose(X_norm @ W, ref_norm @ W, rtol=1e-11, atol=1e-11)

    X_gpu = X_cpu.to_device("emu")
    np.testing.assert_array_equal(X_gpu.toarray(), X_cpu.toarray())
    np.testing.assert_array_equal(X_gpu.tocsr().toarray(), X_cpu.toarray())
    np.testing.assert_allclose(X_gpu @ W, X_cpu @ W, rtol=1e-11, atol=1e-9)
    np.testing.assert_allclose(np.log1p(X_gpu * r_vec) @ W, X_norm @ W, rtol=1e-11, atol=1e-11)


def test_ovf_mode0_vs_ovf_mode1_bimodal_and_checkpoints():
    """Verify `ovf_mode == 0` (sparse index pairs) vs `ovf_mode == 1` (dense bitmask + `ovf_chk` checkpoints)."""
    import sscm

    rng = np.random.default_rng(8888)
    G = 260
    rows = []

    # Row 0: Sparse outliers -> `ovf_mode == 0`
    r0 = np.zeros(G, dtype=np.uint32)
    r0[:220] = rng.integers(1, 9, size=220, dtype=np.uint32)
    r0[[5, 100, 205]] = [5432, 9999, 14800]
    rows.append(r0)

    # Row 1: Bimodal `m = 220 > 64` -> `ovf_mode == 1` + `ovf_chk`
    r1 = np.zeros(G, dtype=np.uint32)
    r1[:220] = rng.integers(1, 13, size=220, dtype=np.uint32)
    hi1 = rng.choice(220, size=48, replace=False)
    r1[hi1] = rng.integers(2_000, 15_000, size=48, dtype=np.uint32)
    rows.append(r1)

    # Row 2: Bimodal `m = 52 <= 64` -> `ovf_mode == 1`, `ncp == 0`
    r2 = np.zeros(G, dtype=np.uint32)
    cols2 = np.sort(rng.choice(G, size=52, replace=False))
    vals2 = rng.integers(1, 5, size=52, dtype=np.uint32)
    vals2[rng.choice(52, size=15, replace=False)] = rng.integers(1_000, 8_000, size=15, dtype=np.uint32)
    r2[cols2] = vals2
    rows.append(r2)

    # Row 3: Forced `ovf_mode == 1, val_w == 0` (`vmax_base(k=22, np_u=2) + 1 = 12_582_913`)
    r3 = np.zeros(G, dtype=np.uint32)
    r3[:180] = rng.integers(1, 12_000_000, size=180, dtype=np.uint32)
    r3[rng.choice(180, size=40, replace=False)] = 12_582_913
    rows.append(r3)

    # Row 4: Bimodal with `val_w == 32` (`vw_code == 31`) + `k_hdr == 7`
    r4 = np.zeros(G, dtype=np.uint32)
    r4[:200] = rng.integers(1, 1025, size=200, dtype=np.uint32)
    hi4 = rng.choice(200, size=45, replace=False)
    r4[hi4] = rng.integers(1 << 30, 0xFFFFFFFF, size=45, dtype=np.uint32)
    r4[hi4[0]] = np.uint32(0xFFFFFFFF)
    rows.append(r4)

    arr = np.vstack(rows)
    csr = sp.csr_array(arr)
    _, stats, _, _, _ = _encode_and_verify(csr, seg_width=260)
    assert stats["n_ovf_mode0"] >= 1
    assert stats["n_ovf_mode1"] >= 4
    assert stats["n_k_ext"] >= 2

    st = sscm.encode_csr(sp.csr_matrix(arr), band=260, RG=3, validate=True)
    for dt, rtol in ((np.float64, 1e-11), (np.float32, 1e-5)):
        X_cpu = sscm.SSCMMatrix(st, dtype=dt)
        X_gpu = X_cpu.to_device("emu")
        ref_arr = arr.astype(dt)
        np.testing.assert_allclose(X_cpu.toarray(), ref_arr, rtol=rtol, atol=0.0)
        np.testing.assert_allclose(X_gpu.toarray(), ref_arr, rtol=rtol, atol=0.0)
        np.testing.assert_allclose(X_gpu.tocsr().toarray(), ref_arr, rtol=rtol, atol=0.0)

        probe_cols = np.array([0, 5, 63, 64, 65, 100, 127, 128, 191, 192, 205, 219, 255], dtype=np.int64)
        np.testing.assert_allclose(X_cpu[:, probe_cols].tocsc().toarray(), ref_arr[:, probe_cols], rtol=rtol, atol=0.0)
        np.testing.assert_allclose(X_cpu[:, probe_cols].toarray(), ref_arr[:, probe_cols], rtol=rtol, atol=0.0)
        np.testing.assert_allclose(
            X_gpu.read_dense(np.arange(len(rows)), cols=probe_cols), ref_arr[:, probe_cols], rtol=rtol, atol=0.0
        )

        t_ids, t_vals, t_len = X_gpu.read_tokens(np.arange(len(rows)))
        for b in range(len(rows)):
            L = int(t_len[b])
            order = np.argsort(t_ids[b, :L])
            nz_cols = np.flatnonzero(arr[b])
            np.testing.assert_array_equal(t_ids[b, :L][order], nz_cols)
            np.testing.assert_allclose(t_vals[b, :L][order], arr[b, nz_cols].astype(np.float32), rtol=1e-6, atol=0.0)

        W = rng.standard_normal((G, 4)).astype(dt)
        U = rng.standard_normal((3, len(rows))).astype(dt)
        r_vec = rng.uniform(0.6, 1.6, size=(len(rows), 1)).astype(dt)
        np.testing.assert_allclose(X_cpu @ W, ref_arr @ W, rtol=rtol * 10, atol=1e-4 if dt == np.float32 else 1e-8)
        np.testing.assert_allclose(X_gpu @ W, X_cpu @ W, rtol=rtol * 10, atol=1e-4 if dt == np.float32 else 1e-8)
        np.testing.assert_allclose(U @ X_cpu, U @ ref_arr, rtol=rtol * 10, atol=1e-4 if dt == np.float32 else 1e-8)
        X_lut = np.log1p(X_cpu * r_vec)
        G_lut = np.log1p(X_gpu * r_vec)
        ref_lut = np.log1p(ref_arr * r_vec)
        np.testing.assert_allclose(X_lut @ W, ref_lut @ W, rtol=rtol * 10, atol=1e-5)
        np.testing.assert_allclose(G_lut @ W, X_lut @ W, rtol=rtol * 10, atol=1e-5)


def test_sef64_and_absef64_seek_many_and_wide_guards():
    """Stress `sscm_sef64_seek_many` (shared `y >> l` buckets, `max_hq == 0`, chunk boundaries `63/64`),
    `sscm_absef64_seek_many` (0-absent sub-chunk fast path `a_start == a_end` + multi-absent binary search),
    `to_csr` radix sort (`cnt > 32` non-monotonic column view), `dense_f32_shifted` stored-order `slot_csum`,
    and `G = 220_000` (`> 170_000` -> `!use_slot_col`) `reduce` & `reduce_u64` contiguous mutex merge + unpermute!
    """
    import sscm

    rng = np.random.default_rng(777)
    G = 512
    rows = []

    # Row 0: Present SEF-64 with `m = 75 > 64` (checkpointed!) and clustered runs (`y[i] == y[i-1]`)
    r0 = np.zeros(G, dtype=np.uint32)
    ef_cols = np.unique(
        np.concatenate(
            [
                np.array([2, 3, 4, 15, 16, 17, 63, 64, 65], dtype=np.int32),
                np.arange(80, 500, 6, dtype=np.int32),
            ]
        )
    )
    r0[ef_cols] = np.arange(1, ef_cols.size + 1, dtype=np.uint32) * 3
    rows.append(r0)

    # Row 1: Absent-SEF-64 with 0 absent cols in sub-chunks 2 & 3 (`a_start == a_end` fast path!) and absent runs at 0 & 511
    r1 = np.arange(1, G + 1, dtype=np.uint32)
    r1[[0, 1, 100, 101, 510, 511]] = 0
    rows.append(r1)

    # Row 2: Absent-SEF-64 with `m == U` (0 absent columns!) and non-unit values
    r2 = rng.integers(1, 50, size=G, dtype=np.uint32)
    rows.append(r2)

    arr = np.vstack(rows)
    _, stats, _, _, _ = _encode_and_verify(sp.csr_array(arr), seg_width=512, ndense=0)
    assert stats["n_sef64"] >= 1
    assert stats["n_absef64"] >= 2

    st = sscm.encode_csr(sp.csr_matrix(arr), band=512, validate=True)
    X = sscm.SSCMMatrix(st, dtype=np.float64)
    qcols = np.array(
        [0, 1, 2, 3, 4, 5, 14, 15, 16, 17, 18, 63, 64, 65, 99, 100, 101, 102, 160, 220, 509, 510, 511],
        dtype=np.int64,
    )
    np.testing.assert_array_equal(X[:, qcols].tocsc().toarray(), arr[:, qcols].astype(np.float64))
    np.testing.assert_array_equal(X[:, qcols[::-1]].tocsc().toarray(), arr[:, qcols[::-1]].astype(np.float64))
    np.testing.assert_array_equal(X[:, qcols[::-1]].toarray(), arr[:, qcols[::-1]].astype(np.float64))

    # Exercise `sscm_csr_radix_sort` (`!sorted && cnt > 32` via shuffled column view of 120 columns)
    shuf_cols = rng.permutation(G)[:120]
    np.testing.assert_array_equal(X[:, shuf_cols].tocsr().toarray(), arr[:, shuf_cols].astype(np.float64))

    # Exercise `sscm_dense_f32_shifted` stored-order `slot_csum` via `sscm.linalg.gram_matrix(..., prefer_f32_syrk=True)`!
    arr_pca = rng.poisson(2.5, size=(40, 128)).astype(np.uint32)
    X_pca = np.log1p(sscm.SSCMMatrix(arr_pca, dtype=np.float64))
    ref_pca = np.log1p(arr_pca.astype(np.float64))
    gram_c, csum_c = sscm.linalg.gram_matrix(X_pca, prefer_f32_syrk=True)
    np.testing.assert_allclose(csum_c, ref_pca.sum(axis=0), rtol=1e-12, atol=1e-12)
    np.testing.assert_allclose(gram_c, ref_pca.T @ ref_pca, rtol=1e-5, atol=1e-4)

    # Exercise `G = 220_000 > 170_000` (`!ctx.use_slot_col`) `reduce` (`float64` + `LUT`) & `reduce_u64` (`int64` raw)!
    G_wide = 220_000
    N_wide = 16
    nnz_per_row = 120
    w_ip = np.arange(0, (N_wide + 1) * nnz_per_row, nnz_per_row, dtype=np.int64)
    w_idx = np.concatenate([np.sort(rng.choice(G_wide, size=nnz_per_row, replace=False)) for _ in range(N_wide)]).astype(
        np.int32
    )
    w_dat = rng.integers(1, 25, size=N_wide * nnz_per_row, dtype=np.int32)
    w_csr = sp.csr_matrix((w_dat, w_idx, w_ip), shape=(N_wide, G_wide))
    st_w = sscm.encode_csr(w_csr, validate=True)
    # Planner micro-tile guard: every sparse tile on `G = 220_000` has `U >= 64`!
    seg_widths = np.diff(st_w.tile_col_cuts)
    assert np.all(seg_widths >= 64)

    X_wi64 = sscm.SSCMMatrix(st_w, dtype=np.int64)
    np.testing.assert_array_equal(X_wi64.sum(axis=0), np.asarray(w_csr.sum(axis=0)).ravel())
    np.testing.assert_array_equal(X_wi64.max(axis=0), np.asarray(w_csr.max(axis=0).toarray()).ravel())
    np.testing.assert_array_equal(X_wi64.min(axis=0), np.asarray(w_csr.min(axis=0).toarray()).ravel())

    X_wf64 = np.log1p(sscm.SSCMMatrix(st_w, dtype=np.float64) * 1.25)
    w_csr_f = w_csr.astype(np.float64).copy()
    w_csr_f.data = np.log1p(w_csr_f.data * 1.25)
    ref_mean = np.asarray(w_csr_f.mean(axis=0)).ravel()
    got_mean, _ = X_wf64.mean_var(axis=0)
    np.testing.assert_allclose(got_mean, ref_mean, rtol=1e-12, atol=1e-12)


def test_validate_and_ref_decoder_reject_corrupt_kext_and_ovf_mode1():
    """Craft bit-exact corrupt `ovf_mode == 1` & `k_hdr == 7` (`np_u == 3`) cell records in `2codec-lean` wire format
    with recomputed `xxHash64` checksums, verifying both `validate.c` and `ref_decoder.py` raise `CorruptFormatError`
    and CPU & GPU-emu decoders never crash.
    """
    import sscm

    def _rehash(raw: bytes | bytearray) -> bytes:
        b = bytearray(raw)
        struct.pack_into("<Q", b, 48, xxh64_ref(memoryview(b)[64:]))
        struct.pack_into("<Q", b, 56, xxh64_ref(memoryview(b)[:56]))
        return bytes(b)

    def _set_bits_le(buf: bytearray, bit_pos: int, nb: int, val: int) -> None:
        for i in range(nb):
            bp = bit_pos + i
            if (val >> i) & 1:
                buf[bp >> 3] |= 1 << (bp & 7)
            else:
                buf[bp >> 3] &= ~(1 << (bp & 7))

    # Build a clean 1-row, 1-tile (`ndense=0`, `U=80`, `m=80` -> `tbit=1` Absent-SEF-64 with `0` pos payload bits!)
    vals = np.ones(80, dtype=np.uint32)
    vals[1::2] = 2
    vals[:20] = np.arange(1000, 1020, dtype=np.uint32)
    csr = sp.csr_array(vals.reshape(1, 80))
    store, stats, layout, _, _ = _encode_and_verify(csr, seg_width=80, ndense=0)
    assert stats["n_ovf_mode1"] == 1
    assert stats["n_absef64"] == 1

    data_orig = bytes(store.framed_data_bytes())
    rlen = np.array([len(data_orig) - 64], dtype=np.uint32)
    cnnz = np.array([80], dtype=np.uint32)
    ctot = np.array([int(vals.sum())], dtype=np.uint64)
    gnnz = np.ones(80, dtype=np.uint64)
    src_id = np.arange(80, dtype=np.int32)
    aux_orig = bytes(M.build_aux(layout, src_id, src_id, 1, 80, rlen, cnnz, ctot, gnnz, None))

    # Exact `2codec-lean` Zone-0 layout for `S = 1, ndense = 0, wm[0] = 7, wl[0] = wl0`:
    #   tile_mask: 1 bit (`1`)
    #   tag_bits: 1 bit (`1` = Minority-SEF-64 -> `Absent-SEF-64` since `2*80 > 80`)
    #   m_raw: 7 bits (`79`)
    #   L_s: `wl[0]` bits
    #   pos (`m == U == 80`): `0` bits!
    #   vpos = 1 + 1 + 7 + wl[0]!
    wl0 = layout[11][0]
    vpos_rec = 1 + 1 + 7 + wl0
    vpos_file_bits = 64 * 8 + vpos_rec
    pay = bytearray(data_orig)
    vhdr_got = sum(((pay[(vpos_file_bits + i) >> 3] >> ((vpos_file_bits + i) & 7)) & 1) << i for i in range(7))
    assert vhdr_got == 80  # all_ones=0, k=0, np_u=1, has_ovf=1
    ovf_pos = vpos_file_bits + 7 + 80
    assert ((pay[ovf_pos >> 3] >> (ovf_pos & 7)) & 1) == 1  # ovf_mode == 1!
    mask_pos = ovf_pos + 1 + 7 + 5
    chk_pos = mask_pos + 80

    mutations = []
    # 1. Corrupt `ovf_mask` bit 79 (`0 -> 1`) so `popcount(ovf_mask) == 21 != n_ovf (20)`
    m1 = bytearray(data_orig)
    _set_bits_le(m1, mask_pos + 79, 1, 1)
    mutations.append(m1)

    # 2. Corrupt `ovf_chk[0]` (`20 -> 19`) while keeping `popcount(ovf_mask) == 20`
    m2 = bytearray(data_orig)
    _set_bits_le(m2, chk_pos, 5, 19)
    mutations.append(m2)

    # 3. Non-zero base quotient bit (`Q1`) at overflow index `0`
    m3 = bytearray(data_orig)
    _set_bits_le(m3, vpos_file_bits + 7 + 0, 1, 1)
    mutations.append(m3)

    # 4. Invalid `np_u == 3` with `k_hdr == 7`!
    m4 = bytearray(data_orig)
    bad_vhdr = (7 << 1) | (3 << 4) | (0 << 6)
    _set_bits_le(m4, vpos_file_bits, 7, bad_vhdr)
    mutations.append(m4)

    for bad_raw in mutations:
        d_rh = _rehash(bad_raw)
        with pytest.raises(CorruptFormatError):
            sscm.Store(d_rh, aux_orig, verify_checksum=True, validate_records=True)
        with pytest.raises(RefCorruptError):
            decode_store_ref(memoryview(d_rh), memoryview(aux_orig))
        st_unval = sscm.Store(d_rh, aux_orig, verify_checksum=True, validate_records=False)
        X_unval = sscm.SSCMMatrix(st_unval, dtype=np.float64)
        for fn in (
            lambda: X_unval.toarray(),
            lambda: X_unval[:, [0, 19, 64, 79]].tocsc(),
            lambda: X_unval @ np.ones(80),
            lambda: X_unval.to_device("emu").toarray(),
        ):
            try:
                _ = fn()
            except (CorruptFormatError, ValueError):
                pass


def test_plan_wire_and_guard_constants_match_c_core():
    """Verify `_plan.py` imports wire & speed-guard constants from `_sscm` and `compute_widths` respects C bounds."""
    from sscm import _plan

    assert _plan.MAX_TILE_COLS == M.MAX_TILE_COLS == 64
    assert _plan.MAX_K == _plan.SSCM_MAX_K == M.MAX_K == 22
    assert _plan.ABSEF_GUARD_NUM == M.ABSEF_GUARD_NUM == 5
    assert _plan.ABSEF_GUARD_DEN == M.ABSEF_GUARD_DEN == 4
    assert _plan._K_CANDS[-1] == M.MAX_K

    # Verify `compute_widths` bounds never trigger `SSCM_EOVERFLOW` in `sscm_encode_csr_payload`
    # across boundary values (`1`, `1 << MAX_K`, `(1 << MAX_K) + 1`, `0xFFFFFFFF`).
    for vmax in (1, 1 << M.MAX_K, (1 << M.MAX_K) + 1, 0xFFFFFFFF):
        U = 128
        vals = np.ones(U, dtype=np.uint32)
        vals[0] = np.uint32(vmax)
        vals[1::3] = np.uint32(min(vmax, (1 << M.MAX_K) + 7))
        tile_col_cuts = np.array([0, U], dtype=np.int32)
        emax = int((vals.astype(np.uint64) - 1).sum())
        for ndense in (0, 1):
            wm, wl = _plan.compute_widths(tile_col_cuts, ndense, max_row_nnz=U, max_value=vmax, max_cell_excess=emax)
            assert 1 <= int(wl[0]) <= 32
            assert int(wm[0]) == _bw(U - 1)
            src_id = np.arange(U, dtype=np.int32)
            lay = (U, 1, ndense, 256, 256, vmax, 0, 1, 0, (0, U), (int(wm[0]),), (int(wl[0]),))
            ip = np.array([0, U], dtype=np.int32)
            rlen = np.zeros(1, dtype=np.uint32)
            cnnz = np.zeros(1, dtype=np.uint32)
            ctot = np.zeros(1, dtype=np.uint64)
            payload = M.encode_csr_payload(
                lay, src_id, src_id, 1, ip, 0, src_id, 0, vals, M.IN_U32, None, 1, rlen, cnnz, ctot
            )
            assert len(bytes(payload)) == int(rlen[0]) > 0


def test_heavy_tailed_zipf_dispersion_aware_planner_roundtrip():
    """Encode/decode a heavy-tailed Zipf sparse matrix (`mean ~ 3`, outliers up to `250,000`) losslessly."""
    import sscm
    from sscm._plan import _gene_octaves, plan_layout

    rng = np.random.default_rng(20261118)
    N, G = 1600, 500
    nnz_mask = rng.random((N, G)) < 0.16
    rows, cols = np.nonzero(nnz_mask)
    n_nz = len(rows)

    # Zipf(`a = 2.45`) clamped to `250,000` with explicit `250,000` extreme outlier so conditional mean ~ 3!
    raw_zipf = np.minimum(rng.zipf(2.45, size=n_nz), 250_000).astype(np.uint32)
    raw_zipf[0] = 250_000
    raw_zipf[1] = 40_000

    csr = sp.csr_matrix((raw_zipf, (rows, cols)), shape=(N, G), dtype=np.uint32)
    csr.sum_duplicates()
    csr.data = np.minimum(csr.data, 250_000).astype(np.uint32)

    cond_mean = float(csr.data.mean())
    assert 2.0 <= cond_mean <= 5.0
    assert int(csr.data.max()) == 250_000

    # Verify `_gene_octaves` lifts octaves when `std > 2.0 * (mu - 1.0)` while leaving low-dispersion columns untouched
    gnnz = np.asarray((csr > 0).sum(axis=0), dtype=np.int64).ravel()
    gsum = np.asarray(csr.sum(axis=0), dtype=np.float64).ravel()
    gssq = np.asarray(csr.power(2).sum(axis=0), dtype=np.float64).ravel()
    act = gnnz > 0
    mu_act = gsum[act] / gnnz[act]
    std_act = np.sqrt(np.maximum(0.0, gssq[act] / gnnz[act] - mu_act * mu_act))
    assert np.any(std_act > 2.0 * (mu_act - 1.0))
    oct_plain = _gene_octaves(mu_act)
    oct_disp = _gene_octaves(mu_act, std_act)
    assert np.any(oct_disp > oct_plain)

    # Verify `plan_layout` accepts `col_sumsq` directly
    lay_disp = plan_layout(
        gnnz,
        gsum,
        N,
        col_sumsq=gssq,
        max_row_nnz=int(np.diff(csr.indptr).max()),
        max_value=250_000,
    )
    assert 1 <= lay_disp.n_tile_cols <= M.MAX_TILE_COLS

    # Full encode + deep bitstream `validate_records` + independent Python reference decoder + GPU emu parity!
    st = sscm.encode_csr(csr, validate=True)
    st.validate_records()
    assert st.max_value == 250_000

    ref_dec = decode_store_ref(st.framed_data_view(), st.framed_aux_view())
    expected = csr.toarray()
    np.testing.assert_array_equal(ref_dec.csr.toarray(), expected)

    X = sscm.SSCMMatrix(st, dtype=np.uint32)
    np.testing.assert_array_equal(X.toarray(), expected)
    np.testing.assert_array_equal(X.tocsr().toarray(), expected)
    np.testing.assert_array_equal(X.to_device("emu").toarray(), expected.astype(np.float32))


def test_wire_identity_golden_hashes():
    """Verify encoded `SSCMDAT\\x01` & `SSCMAUX\\x01` streams match v1.0 golden hashes byte-for-byte."""
    import hashlib
    import sscm

    def _sha(st: sscm.Store) -> tuple[str, str]:
        return (
            hashlib.sha256(st.framed_data_view()).hexdigest(),
            hashlib.sha256(st.framed_aux_view()).hexdigest(),
        )

    rng = np.random.default_rng(42)
    n_r, n_c = 1200, 500
    probs = np.clip((np.arange(1, n_c + 1) / 20.0 + 1.0) ** -0.8, 0.002, 0.95)
    scales = np.exp(rng.uniform(0.0, 4.5, size=n_c))
    mask = rng.random((n_r, n_c)) < probs[None, :]
    vals = (1 + rng.poisson(scales[None, :], size=(n_r, n_c))).astype(np.uint32)
    csr_nb = sp.csr_matrix(np.where(mask, vals, 0))
    st_nb = sscm.encode_csr(csr_nb)
    assert hashlib.sha256(memoryview(st_nb.framed_data_view())[64:]).hexdigest() == (
        "2f88db74531dd7e0d625ceb5477309be877c64243c0629dd83cfafcbd240ccec"
    )
    assert hashlib.sha256(memoryview(st_nb.framed_aux_view())[64:]).hexdigest() == (
        "3203678aac56e8ac8c0a963ac65696fc8f9216e1a7ed9a056420280e93c811be"
    )
    assert _sha(st_nb) == (
        "d5866aaa46a0adc76acad79178e8ee9bcbea5c9f1bfad915c600bd2ed69caed4",
        "4da48d9cbb5ae271eb780f358157a362db37149d469f38ebb462b3a16b0f0bf9",
    )

    ro = rng.permutation(n_r).astype(np.int64)
    st_ro = sscm.encode_csr(csr_nb, row_order=ro)
    assert _sha(st_ro) == (
        "95837bf2b997ddeb560d973ae25783d1f3054464ce9c8fd4b5d9ef1bb0b023bb",
        "b5a9d5b5d6053ba6aead7a5bd769af2d681d690158fe58d707b7486485e3c497",
    )

    st_chunks = sscm.encode_csr_chunks([csr_nb[:400], csr_nb[400:900], csr_nb[900:]])
    assert _sha(st_chunks) == _sha(st_nb)

    sub_cols = np.sort(rng.choice(n_c, size=220, replace=False))
    sub_rows = np.sort(rng.choice(n_r, size=600, replace=False))
    st_sub = sscm.compact_store_subset(st_nb, sub_rows, sub_cols)
    assert _sha(st_sub) == (
        "e028fa06f988e30d72277291fd9ea5289fbe31104639ee825d0c705cdda61b7c",
        "4cb0885f493e4d19dc689ea61a2c3454d29b8f1c6b936df20027916dbceeb024",
    )

    s1 = sscm.encode_csr(csr_nb[:500, :300])
    s2 = sscm.encode_csr(csr_nb[500:, 100:400])
    st_cat = sscm.concat_stores(
        [s1, s2],
        shard_cols=[np.arange(0, 300, dtype=np.int32), np.arange(100, 400, dtype=np.int32)],
        n_cols=400,
    )
    assert _sha(st_cat) == (
        "6052d21a365261efe8c326ed5b25f80fe2f1c4ce25b3186a077019a4aa44b7d6",
        "9a4764c9665e9728fd58152ef379c6f549b62eab63021e5ef1a3c20e83092be7",
    )

    rng2 = np.random.default_rng(19)
    ar, ac = 800, 2000
    p_col = 0.18 * ((np.arange(1, ac + 1, dtype=np.float64) / 50.0 + 1.0) ** -0.85)
    amask = rng2.random((ar, ac)) < p_col[None, :]
    u = rng2.random((ar, ac))
    avals = np.where(u < 0.61, 2, np.where(u < 0.72, 1, np.where(u < 0.88, 4, 3))).astype(np.uint32)
    st_atac = sscm.encode_csr(sp.csr_matrix(np.where(amask, avals, 0)))
    assert _sha(st_atac) == (
        "eb8ea35f7158c3670d20b7d3ab8443affd16977c9f7bc0a3f3e1d8596b81e16d",
        "9ce0520412dfb7dc3b3b026ff2ddd60510975afa60166244d8789e52f3f5ef3c",
    )

    rng3 = np.random.default_rng(7)
    bg = rng3.negative_binomial(2, 0.30, size=(1000, 120)).astype(np.uint32)
    pm = rng3.random((1000, 120)) < 0.14
    fg = rng3.negative_binomial(4, 0.004, size=(1000, 120)).astype(np.uint32) + 128
    st_adt = sscm.encode_dense(np.where(pm, fg, bg))
    assert _sha(st_adt) == (
        "7ab321da96883a1b54150ad8a2e5b67aa060919ba00195cbe912b9e7e804c5a6",
        "b37d4e97978c0efe3781f20ffc0c608e6705dcd692ac3fbd21fc046570a1012c",
    )


def test_unified_succinct_aux_zero_heap_modes_and_ram_eq_disk(tmp_path, monkeypatch):
    """Verify Unified Succinct `SSCMAUX\\x01` (`In-Memory == On-Disk`) invariants:
    - `c_heap_bytes == 0` in default `Pure` mode across `encode_csr`, `.h5ad`, `.zarr`, and `load_store`
    - Exact byte-for-byte `RAM == Disk` identity and 8-byte alignment of all 6 sections
    - `PFOR-64` `MODE_CONST=0` (`32` bytes on binary `max_value == 1`), `MODE_U24=1`, `MODE_U64=2`, and patched exceptions
    - `SOS` `MODE_TILE_SEF64=0`, `MODE_TILE_SEF64_DEAD_PACKED=1`, `MODE_RAW_I32=2` (`SSCM_AUX_SOS_MODE=raw`), and `SSCM_AUX_LAZY_SOS=1`
    - Narrow (`G_out * 32 <= G`) vs wide (`G_out * 32 > G`) column subsetting (with & without duplicates).
    """
    import h5py
    import zarr
    import sscm

    rng = np.random.default_rng(2026)
    N, G = 256, 320
    arr = np.zeros((N, G), dtype=np.uint32)
    # Leave dead columns scattered across `[0..G)` so dead tail `[cuts[S]..G)` tests `_enforce_intratile_ascending`
    live_cols = np.setdiff1d(np.arange(G), np.array([5, 19, 77, 143, 211, 318]))
    mask = rng.random((N, live_cols.size)) < 0.08
    vals = rng.integers(1, 12, size=(N, live_cols.size), dtype=np.uint32)
    # Inject a few large outlier counts in row 10 so PFOR-64 exercises patched exceptions AND MODE_U64 (`cell_exc > 2^32`)!
    arr[:, live_cols] = np.where(mask, vals, 0)
    arr[10, live_cols[:4]] = 1_500_000_000  # row sum > 6e9 -> cell_excess > 2^32 -> MODE_U64!

    csr = sp.csr_matrix(arr)
    st = sscm.encode_csr(csr, band=64, RG=32, validate=True)
    assert st.c_heap_bytes == 0
    assert st.info["sos_mode"] == 0  # MODE_TILE_SEF64
    sec_lens = struct.unpack_from("<6Q", st.framed_aux_view(), 64 + 408)
    assert all((ln & 7) == 0 for ln in sec_lens)

    # Binary `max_value == 1` dataset: `cell_excess` (`sec_len[2]`) MUST be 32 bytes (`MODE_CONST = 0`)!
    st_bin = sscm.encode_csr(sp.csr_matrix((arr > 0).astype(np.uint32)), band=64, validate=True)
    assert st_bin.c_heap_bytes == 0
    sec_lens_bin = struct.unpack_from("<6Q", st_bin.framed_aux_view(), 64 + 408)
    assert sec_lens_bin[2] == 32

    # `.h5ad`, `.zarr`, and `save_store`/`load_store` all pin `data` + `aux` zero-copy (`c_heap_bytes == 0`) with `RAM == Disk`!
    from sscm._io import read_elem, write_elem
    from sscm._writer import load_store, save_store

    X = sscm.SSCMMatrix(st, dtype=np.float64)
    h5_p = tmp_path / "unified.h5"
    with h5py.File(h5_p, "w") as f:
        write_elem(f, "X", X)
    with h5py.File(h5_p, "r") as f:
        disk_aux_h5 = bytes(f["X"]["aux"][:])
        disk_data_h5 = bytes(f["X"]["data"][:])
        X_h5 = read_elem(f["X"])
        assert X_h5.store.c_heap_bytes == 0
        assert bytes(X_h5.store.framed_aux_view()) == disk_aux_h5 == bytes(st.framed_aux_view())
        assert bytes(X_h5.store.framed_data_view()) == disk_data_h5 == bytes(st.framed_data_view())
        np.testing.assert_array_equal(X_h5.toarray(), arr.astype(np.float64))

    z_p = tmp_path / "unified.zarr"
    zg = zarr.open_group(str(z_p), mode="w")
    write_elem(zg, "X", X)
    zg_r = zarr.open_group(str(z_p), mode="r")
    X_z = read_elem(zg_r["X"])
    assert X_z.store.c_heap_bytes == 0
    assert bytes(X_z.store.framed_aux_view()) == bytes(st.framed_aux_view())
    np.testing.assert_array_equal(X_z.toarray(), arr.astype(np.float64))

    dir_p = tmp_path / "standalone_store"
    save_store(st, dir_p)
    st_dir = load_store(dir_p, validate_records=True)
    assert st_dir.c_heap_bytes == 0
    assert bytes(st_dir.framed_aux_view()) == (dir_p / "aux.bin").read_bytes() == bytes(st.framed_aux_view())

    # Narrow (`G_out * 32 <= G`, e.g. 5 cols out of 320, including dead & duplicate cols) vs wide (`200` cols) subsetting
    for cols in (
        np.array([5, 0, 211, 17, 319], dtype=np.int64),
        np.array([17, 5, 17, 0, 17], dtype=np.int64),
        rng.choice(G, size=200, replace=False),
        rng.choice(G, size=200, replace=True),
    ):
        sub = X[:, cols]
        np.testing.assert_array_equal(sub.toarray(), arr[:, cols].astype(np.float64))
        np.testing.assert_array_equal(sub.tocsr().toarray(), arr[:, cols].astype(np.float64))
        np.testing.assert_allclose(sub.sum(axis=0), arr[:, cols].astype(np.float64).sum(axis=0), rtol=1e-12)

    # Toggle `SSCM_AUX_SOS_MODE=raw` -> `sos_mode == 2` (`MODE_RAW_I32`), still zero-copy (`c_heap_bytes == 0`)!
    monkeypatch.setenv("SSCM_AUX_SOS_MODE", "raw")
    st_raw = sscm.encode_csr(csr, band=64, RG=32, validate=True)
    assert st_raw.info["sos_mode"] == 2
    assert st_raw.c_heap_bytes == 0
    ref_raw = decode_store_ref(st_raw.framed_data_view(), st_raw.framed_aux_view())
    np.testing.assert_array_equal(ref_raw.csr.toarray(), arr)
    monkeypatch.delenv("SSCM_AUX_SOS_MODE")

    # Toggle `SSCM_AUX_LAZY_SOS=1` -> unpacks `int32[G]` on open (`c_heap_bytes == 4 * G`)
    monkeypatch.setenv("SSCM_AUX_LAZY_SOS", "1")
    st_lazy = sscm.Store(
        st._data_buf,
        st._aux_buf,
        data_logical_len=st.data_bytes,
        aux_logical_len=st.aux_bytes,
        verify_checksum=True,
    )
    assert st_lazy.c_heap_bytes == 4 * G
    np.testing.assert_array_equal(sscm.SSCMMatrix(st_lazy, dtype=np.uint32).toarray(), arr)
    monkeypatch.delenv("SSCM_AUX_LAZY_SOS")

    # Exercise `MODE_TILE_SEF64_DEAD_PACKED = 1` when caller passes unsorted dead tail to `M.build_aux`
    lay_tup = st.layout.c_tuple()
    sos_unsorted = st.src_of_stored.copy()
    gnz_cut = st.tile_col_cuts[-1]
    assert G - gnz_cut >= 2
    sos_unsorted[gnz_cut:] = sos_unsorted[gnz_cut:][::-1]
    sts_unsorted = np.empty(G, dtype=np.int32)
    sts_unsorted[sos_unsorted] = np.arange(G, dtype=np.int32)
    rlen = np.diff(st.tile_row_byte_off).astype(np.uint32)
    gnnz_st = np.zeros(G, dtype=np.uint64)
    gnnz_st[:gnz_cut] = (arr > 0).sum(axis=0)[sos_unsorted[:gnz_cut]]
    aux_dp = M.build_aux(
        lay_tup,
        sos_unsorted,
        sts_unsorted,
        N,
        st.nnz,
        rlen,
        st.tile_row_nnz.copy(),
        st.tile_row_total.copy(),
        gnnz_st,
        None,
    )
    st_dp = sscm.Store(st._data_buf, aux_dp, data_logical_len=st.data_bytes, validate_records=True)
    assert st_dp.info["sos_mode"] == 1
    assert st_dp.c_heap_bytes == 0
    ref_dp = decode_store_ref(st_dp.framed_data_view(), st_dp.framed_aux_view())
    np.testing.assert_array_equal(ref_dp.csr.toarray(), arr)
    np.testing.assert_array_equal(
        sscm.SSCMMatrix(st_dp, dtype=np.uint32)[:, [5, 0, 318, 17]].toarray(),
        arr[:, [5, 0, 318, 17]],
    )


def test_codec_presets_wire_compat_wl_bounds_and_io_roundtrip(tmp_path):
    """Verify `codec_preset` in `{'compact', 'balanced', 'fast'}`:
    - Exact bit-for-bit parity of `'balanced'` with default v1.0 output
    - Expected container crossover transitions (`SEF-64` / `Bitmap-64` / `Absent-SEF-64`)
    - Adversarial `U=1024, m=508..516` `wl[s]` bounds across all presets and extreme custom `Layout` guards
    - `tile_rows > 1`, `.h5ad` (`write_elem`, `read_rows`, `convert_h5ad`), `.zarr`, `compact_store_subset`, and `concat_stores`
    - Strict `ValueError` on unsupported preset names.
    """
    import h5py
    import zarr
    import sscm
    from sscm._plan import Layout, compute_widths, plan_layout

    assert set(sscm.CODEC_PRESETS) == {"compact", "balanced", "fast"}

    # 1. Container tag transitions on a single `U = 1000, ndense = 0` sparse tile at p in {0.25, 0.80, 0.90}
    U = 1000
    rng = np.random.default_rng(202612)
    rows_arr = np.zeros((3, U), dtype=np.uint32)
    for r_i, m_i in enumerate((250, 800, 900)):
        cols_i = np.sort(rng.choice(U, size=m_i, replace=False))
        rows_arr[r_i, cols_i] = rng.integers(1, 9, size=m_i, dtype=np.uint32)
    csr_3 = sp.csr_array(rows_arr)
    src_id = np.arange(U, dtype=np.int32)

    tags_by_preset: dict[str, tuple[int, int, int]] = {}
    for preset, (sg, ag, _) in sscm.CODEC_PRESETS.items():
        lay = Layout(
            n_rows=3,
            G=U,
            tile_col_cuts=np.array([0, U], dtype=np.int32),
            src_of_stored=src_id,
            stored_of_src=src_id,
            max_value=int(rows_arr.max()),
            ndense=0,
            sef_guard_pct=sg,
            absef_guard_pct=ag,
        )
        rlen = np.zeros(3, dtype=np.uint32)
        cnnz = np.zeros(3, dtype=np.uint32)
        ctot = np.zeros(3, dtype=np.uint64)
        pay, st_dict = M.encode_csr_payload(
            lay,
            src_id,
            src_id,
            3,
            csr_3.indptr.astype(np.int32),
            0,
            csr_3.indices.astype(np.int32),
            0,
            csr_3.data,
            M.IN_U32,
            None,
            1,
            rlen,
            cnnz,
            ctot,
            True,
        )
        tags_by_preset[preset] = (int(st_dict["n_bitmap64"]), int(st_dict["n_sef64"]), int(st_dict["n_absef64"]))
        fd = M.frame_data_chunks(lay, src_id, src_id, 3, int(csr_3.nnz), (pay,))
        ax = M.build_aux(
            lay, src_id, src_id, 3, int(csr_3.nnz), rlen, cnnz, ctot, (rows_arr > 0).sum(axis=0).astype(np.uint64), None
        )
        st_p = sscm.Store(fd, ax, verify_checksum=True, validate_records=True)
        np.testing.assert_array_equal(decode_store_ref(st_p.framed_data_view(), st_p.framed_aux_view()).csr.toarray(), rows_arr)

    # Row 0 (25%): SEF under compact/balanced, Bitmap under fast
    # Row 1 (80%): ABSEF under compact, Bitmap under balanced/fast
    # Row 2 (90%): ABSEF under compact/balanced, Bitmap under fast
    assert tags_by_preset["compact"] == (0, 1, 2)
    assert tags_by_preset["balanced"] == (1, 1, 1)
    assert tags_by_preset["fast"] == (3, 0, 0)

    # 2. Adversarial `U = 1024, m = 508..516` `wl[s]` bounds across presets and extreme custom guards
    u_adv = 1024
    src_adv = np.arange(u_adv, dtype=np.int32)
    cuts_adv = np.array([0, u_adv], dtype=np.int32)
    adv_rows = np.zeros((9, u_adv), dtype=np.uint32)
    for r_i, m_i in enumerate(range(508, 517)):
        # Clustered / strided positions maximize SEF-64 / ABSEF-64 bit cost (`1094` / `1174` > `U = 1024`)
        cols_i = np.sort(rng.choice(u_adv, size=m_i, replace=False))
        adv_rows[r_i, cols_i] = 1 + (np.arange(m_i, dtype=np.uint32) % 4)
    csr_adv = sp.csr_array(adv_rows)

    for vmax_adv in (1, 4, (1 << M.MAX_K) + 7):
        dat_adv = np.ones_like(csr_adv.data) if vmax_adv == 1 else csr_adv.data.copy()
        if vmax_adv > 4:
            dat_adv[0] = np.uint32(vmax_adv)
        csr_v = sp.csr_array((dat_adv, csr_adv.indices.copy(), csr_adv.indptr.copy()), shape=csr_adv.shape)
        exp_v = csr_v.toarray()
        emax_v = int((exp_v[exp_v > 0].astype(np.uint64) - 1).sum())
        for sg, ag in ((100, 100), (100, 80), (74, 50), (1, 1), (200, 200), (10000, 10000)):
            wm, wl = compute_widths(
                cuts_adv,
                0,
                max_row_nnz=516,
                max_value=vmax_adv,
                max_cell_excess=emax_v,
                sef_guard_pct=sg,
                absef_guard_pct=ag,
            )
            lay_adv = Layout(
                n_rows=9,
                G=u_adv,
                tile_col_cuts=cuts_adv,
                src_of_stored=src_adv,
                stored_of_src=src_adv,
                max_value=vmax_adv,
                ndense=0,
                wm=wm,
                wl=wl,
                sef_guard_pct=sg,
                absef_guard_pct=ag,
            )
            rlen = np.zeros(9, dtype=np.uint32)
            cnnz = np.zeros(9, dtype=np.uint32)
            ctot = np.zeros(9, dtype=np.uint64)
            pay = M.encode_csr_payload(
                lay_adv.c_tuple(),
                src_adv,
                src_adv,
                9,
                csr_v.indptr.astype(np.int32),
                0,
                csr_v.indices.astype(np.int32),
                0,
                csr_v.data,
                M.IN_U32,
                None,
                1,
                rlen,
                cnnz,
                ctot,
            )
            fd = M.frame_data_chunks(lay_adv, src_adv, src_adv, 9, int(csr_v.nnz), (pay,))
            ax = M.build_aux(
                lay_adv,
                src_adv,
                src_adv,
                9,
                int(csr_v.nnz),
                rlen,
                cnnz,
                ctot,
                (exp_v > 0).sum(axis=0).astype(np.uint64),
                None,
            )
            st_adv = sscm.Store(fd, ax, verify_checksum=True, validate_records=True)
            np.testing.assert_array_equal(
                decode_store_ref(st_adv.framed_data_view(), st_adv.framed_aux_view()).csr.toarray(), exp_v
            )

    # 3. End-to-end public entrypoints, bit-for-bit `'balanced'` parity, `tile_rows=8`, `.h5ad`, and `.zarr`
    N, G = 192, 768
    p_cols = np.concatenate([np.full(256, 0.05), np.full(256, 0.25), np.full(128, 0.80), np.full(128, 0.90)])
    mat_arr = np.where(
        rng.random((N, G)) < p_cols[None, :],
        rng.integers(1, 15, size=(N, G), dtype=np.uint32),
        0,
    ).astype(np.uint32)
    mat_csr = sp.csr_matrix(mat_arr)

    st_def = sscm.encode_csr(mat_csr, band=64, RG=64, validate=True)
    st_bal = sscm.encode_csr(mat_csr, band=64, RG=64, codec_preset="balanced", validate=True)
    assert bytes(st_def.framed_data_view()) == bytes(st_bal.framed_data_view())
    assert bytes(st_def.framed_aux_view()) == bytes(st_bal.framed_aux_view())

    src_h5ad = tmp_path / "raw_csr.h5ad"
    with h5py.File(src_h5ad, "w") as f:
        gx = f.create_group("X")
        gx.attrs["encoding-type"] = "csr_matrix"
        gx.attrs["encoding-version"] = "0.1.0"
        gx.attrs["shape"] = [N, G]
        gx.create_dataset("data", data=mat_csr.data)
        gx.create_dataset("indices", data=mat_csr.indices)
        gx.create_dataset("indptr", data=mat_csr.indptr)

    marker_cols = np.array([0, 17, 260, 520, 650, 767], dtype=np.int64)
    v_rhs = rng.standard_normal(G)

    for preset in ("compact", "balanced", "fast"):
        for tr in (1, 8):
            X_p = sscm.SSCMMatrix(mat_csr, band=64, RG=64, tile_rows=tr, codec_preset=preset, validate=True, dtype=np.float64)
            assert X_p.store.tile_rows == tr
            X_p.store.validate_records()
            ref_p = decode_store_ref(X_p.store.framed_data_view(), X_p.store.framed_aux_view())
            np.testing.assert_array_equal(ref_p.csr.toarray(), mat_arr)
            np.testing.assert_array_equal(X_p.toarray(), mat_arr.astype(np.float64))
            np.testing.assert_array_equal(X_p[:, marker_cols].tocsc().toarray(), mat_arr[:, marker_cols].astype(np.float64))
            np.testing.assert_allclose(X_p @ v_rhs, mat_arr.astype(np.float64) @ v_rhs, rtol=1e-12, atol=1e-12)
            np.testing.assert_array_equal(X_p.to_device("emu").toarray(), mat_arr.astype(np.float32))

            X_chk = sscm.from_csr_chunks(
                [mat_csr[:70], mat_csr[70:135], mat_csr[135:]],
                band=64,
                RG=64,
                tile_rows=tr,
                codec_preset=preset,
                validate=True,
                dtype=np.float64,
            )
            assert bytes(X_chk.store.framed_data_view()) == bytes(X_p.store.framed_data_view())

            st_dn = sscm.encode_dense(mat_arr, band=64, RG=64, tile_rows=tr, codec_preset=preset, validate=True)
            assert bytes(st_dn.framed_data_view()) == bytes(X_p.store.framed_data_view())

            h5_out = tmp_path / f"elem_{preset}_tr{tr}.h5ad"
            sscm.write(h5_out, X_p, validate=True)
            np.testing.assert_array_equal(sscm.read(h5_out).X.toarray(), mat_arr.astype(np.float64))
            np.testing.assert_array_equal(sscm.read(h5_out, backed=True)[[3, 19, 120], :].to_memory().X.toarray(), mat_arr[[3, 19, 120]].astype(np.float64))

            z_out = tmp_path / f"elem_{preset}_tr{tr}.zarr"
            sscm.write(z_out, X_p, validate=True)
            np.testing.assert_array_equal(sscm.read(z_out).X.toarray(), mat_arr.astype(np.float64))
            np.testing.assert_array_equal(sscm.read(z_out, backed=True)[10:35, :].to_memory().X.toarray(), mat_arr[10:35].astype(np.float64))

            conv_out = tmp_path / f"conv_{preset}_tr{tr}.h5ad"
            sscm.write(conv_out, src_h5ad, chunk_rows=64, band=64, RG=64, tile_rows=tr, codec_preset=preset, validate=True)
            with h5py.File(conv_out, "r") as f:
                X_conv = sscm._io.read_elem(f["X"])
                X_conv.store.validate_records()
                np.testing.assert_array_equal(X_conv.toarray(), mat_arr.astype(np.float64))

            dir_out = tmp_path / f"dir_{preset}_tr{tr}.sscm"
            sscm.write(dir_out, src_h5ad, chunk_rows=64, band=64, RG=64, tile_rows=tr, codec_preset=preset, validate=True)
            np.testing.assert_array_equal(sscm.read(dir_out).toarray(), mat_arr.astype(np.float64))

        # Verify transcoding between presets via `compact_store_subset`, `SSCMMatrix`, `sscm.write`, and `concat_stores`
        st_tr = sscm.compact_store_subset(st_def, codec_preset=preset, validate=True)
        np.testing.assert_array_equal(
            decode_store_ref(st_tr.framed_data_view(), st_tr.framed_aux_view()).csr.toarray(), mat_arr
        )
        st_cat = sscm.concat_stores([st_def[:96] if hasattr(st_def, "__getitem__") else sscm.slice_store_rows(st_def, range(96)), sscm.slice_store_rows(st_def, range(96, N))], band=64, RG=64, codec_preset=preset, validate=True)
        np.testing.assert_array_equal(
            decode_store_ref(st_cat.framed_data_view(), st_cat.framed_aux_view()).csr.toarray(), mat_arr
        )

    # Transcoding between presets via `sscm.write`, `_io.write_elem`, and `SSCMMatrix(X_fst, codec_preset="balanced")`
    X_cmp = sscm.SSCMMatrix(mat_csr, band=64, RG=64, codec_preset="compact", validate=True)
    X_fst = sscm.SSCMMatrix(mat_csr, band=64, RG=64, codec_preset="fast", validate=True)
    assert X_cmp.store.data_bytes < st_bal.data_bytes < X_fst.store.data_bytes
    assert sscm.SSCMMatrix(X_fst, codec_preset="balanced").store.data_bytes == st_bal.data_bytes

    sscm_tr = tmp_path / "write_transcode.sscm"
    sscm.write(sscm_tr, X_cmp, codec_preset="fast", validate=True)
    X_disk_fst = sscm.read(sscm_tr)
    assert X_disk_fst.store.data_bytes == X_fst.store.data_bytes
    np.testing.assert_array_equal(X_disk_fst.toarray(), mat_arr)

    h5_tr = tmp_path / "write_transcode.h5"
    with h5py.File(h5_tr, "w") as f:
        sscm._io.write_elem(f, "X", X_cmp, codec_preset="fast")
    with h5py.File(h5_tr, "r") as f:
        X_h5_fst = sscm._io.read_elem(f["X"])
        assert X_h5_fst.store.data_bytes == X_fst.store.data_bytes
        np.testing.assert_array_equal(X_h5_fst.toarray(), mat_arr)

    # 4. Invalid preset names must raise `ValueError` on every entrypoint
    for bad in ("ultra_fast", "all_ef", "all_bitmap", "", 123):
        with pytest.raises(ValueError, match="codec_preset"):
            plan_layout(np.ones(8, dtype=np.int64), n_rows=8, codec_preset=bad)  # type: ignore[arg-type]
        with pytest.raises(ValueError, match="codec_preset"):
            sscm.SSCMMatrix(mat_csr, codec_preset=bad)  # type: ignore[arg-type]
        with pytest.raises(ValueError, match="codec_preset"):
            sscm.SSCMMatrix(st_def, codec_preset=bad)  # type: ignore[arg-type]
        with pytest.raises(ValueError, match="codec_preset"):
            X_cmp.copy(codec_preset=bad)  # type: ignore[arg-type]
        with pytest.raises(ValueError, match="codec_preset"):
            sscm.from_csr_chunks([mat_csr], codec_preset=bad)  # type: ignore[arg-type]
        with pytest.raises(ValueError, match="codec_preset"):
            sscm.encode_csr(mat_csr, codec_preset=bad)  # type: ignore[arg-type]
        with pytest.raises(ValueError, match="codec_preset"):
            sscm.encode_csr_chunks([mat_csr], codec_preset=bad)  # type: ignore[arg-type]
        with pytest.raises(ValueError, match="codec_preset"):
            sscm.encode_dense(mat_arr, codec_preset=bad)  # type: ignore[arg-type]
        with pytest.raises(ValueError, match="codec_preset"):
            sscm.encode_any(mat_csr, codec_preset=bad)  # type: ignore[arg-type]
        with pytest.raises(ValueError, match="codec_preset"):
            sscm.compact_store_subset(st_def, codec_preset=bad)  # type: ignore[arg-type]
        with pytest.raises(ValueError, match="codec_preset"):
            sscm.concat_stores([st_def], codec_preset=bad)  # type: ignore[arg-type]
        with pytest.raises(ValueError, match="codec_preset"):
            sscm.write(tmp_path / "never.h5ad", src_h5ad, codec_preset=bad)  # type: ignore[arg-type]
        with h5py.File(tmp_path / "bad_write.h5", "w") as f, pytest.raises(ValueError, match="codec_preset"):
            sscm._io.write_elem(f, "X", X_cmp, codec_preset=bad)  # type: ignore[arg-type]

