"""Unit tests for Track 5: 1-pass optimistic CSR ingest scan and repeatable-iterable chunk streaming."""

from __future__ import annotations

import gc
import weakref
from collections.abc import Iterator

import numpy as np
import pytest
import scipy.sparse as sp

import sscm
from sscm._lib import M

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


def _oracle_scan_csr(csr: sp.spmatrix | sp.sparray) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray, int]:
    """Pure-NumPy/SciPy canonicalizing reference oracle for `M.scan_csr_chunk`."""
    N, G = int(csr.shape[0]), int(csr.shape[1])
    canon = sp.csr_array(
        (
            np.array(csr.data, dtype=np.uint64, copy=True),
            np.array(csr.indices, dtype=np.int64, copy=True),
            np.array(csr.indptr, dtype=np.int64, copy=True),
        ),
        shape=(N, G),
    )
    canon.sum_duplicates()
    canon.eliminate_zeros()

    rnnz = np.diff(canon.indptr).astype(np.uint32)
    ctot = np.add.reduceat(canon.data, canon.indptr[:-1]).astype(np.uint64) if N > 0 else np.zeros(0, dtype=np.uint64)
    if N > 0:
        ctot[rnnz == 0] = 0
    gnnz = np.bincount(canon.indices, minlength=G).astype(np.uint64) if canon.nnz > 0 else np.zeros(G, dtype=np.uint64)
    gsum = (
        np.bincount(canon.indices, weights=canon.data.astype(np.float64), minlength=G).astype(np.uint64)
        if canon.nnz > 0
        else np.zeros(G, dtype=np.uint64)
    )
    # Exact uint64 sum when weights fit in uint64: use np.add.at for bit-exact integer accumulation
    gsum_exact = np.zeros(G, dtype=np.uint64)
    gsumsq_exact = np.zeros(G, dtype=np.float64)
    if canon.nnz > 0:
        np.add.at(gsum_exact, canon.indices, canon.data)
        dv = canon.data.astype(np.float64)
        np.add.at(gsumsq_exact, canon.indices, dv * dv)
    _ = gsum
    max_val = int(canon.data.max()) if canon.nnz > 0 else 0
    return rnnz, ctot, gnnz, gsum_exact, gsumsq_exact, max_val


@pytest.mark.parametrize(
    "val_dtype",
    [
        np.int32,
        np.int64,
        np.uint32,
        np.float32,
        np.float64,
        np.bool_,
        np.uint64,
        np.int16,
        np.uint16,
        np.int8,
        np.uint8,
    ],
)
@pytest.mark.parametrize("idx_dtype", [np.int32, np.int64])
@pytest.mark.parametrize("ip_dtype", [np.int32, np.int64])
def test_optimistic_scan_sorted_csr_all_dtypes_and_index_widths(val_dtype, idx_dtype, ip_dtype) -> None:
    """Verify 1-pass optimistic scan bit-exact parity across all dtypes and int32/int64 indptr & indices."""
    rng = np.random.default_rng(202605)
    N, G = 320, 500
    mask = rng.random((N, G)) < 0.08
    if val_dtype == np.bool_:
        dense = mask.astype(np.bool_)
    elif np.dtype(val_dtype).itemsize == 1:
        dense = np.where(mask, rng.integers(1, 60, size=(N, G), dtype=val_dtype), 0).astype(val_dtype)
    else:
        dense = np.where(mask, rng.integers(1, 2500, size=(N, G)), 0).astype(val_dtype)
    dense[17, :] = 0  # include completely empty row

    base_csr = sp.csr_array(dense)
    base_csr.sort_indices()

    ip = np.ascontiguousarray(base_csr.indptr, dtype=ip_dtype)
    idx = np.ascontiguousarray(base_csr.indices, dtype=idx_dtype)
    dat = np.ascontiguousarray(base_csr.data, dtype=val_dtype)
    dk = _IN_KIND[np.dtype(val_dtype)]

    ref_rnnz, ref_ctot, ref_gnnz, ref_gsum, ref_gsumsq, ref_max = _oracle_scan_csr(base_csr)

    for nt in (1, 4):
        rnnz = np.zeros(N, dtype=np.uint32)
        ctot = np.zeros(N, dtype=np.uint64)
        gnnz = np.zeros(G, dtype=np.uint64)
        gsum = np.zeros(G, dtype=np.uint64)
        gsumsq = np.zeros(G, dtype=np.float64)

        mv = M.scan_csr_chunk(
            N, G, ip, int(ip_dtype == np.int64), idx, int(idx_dtype == np.int64), dat, dk, nt,
            rnnz, ctot, gnnz, gsum, gsumsq,
        )
        assert mv == ref_max
        np.testing.assert_array_equal(rnnz, ref_rnnz)
        np.testing.assert_array_equal(ctot, ref_ctot)
        np.testing.assert_array_equal(gnnz, ref_gnnz)
        np.testing.assert_array_equal(gsum, ref_gsum)
        np.testing.assert_array_equal(gsumsq, ref_gsumsq)

        # Also test optional gsumsq=None path (`HIST_GENERIC`)
        rnnz2 = np.zeros(N, dtype=np.uint32)
        ctot2 = np.zeros(N, dtype=np.uint64)
        gnnz2 = np.zeros(G, dtype=np.uint64)
        gsum2 = np.zeros(G, dtype=np.uint64)
        mv2 = M.scan_csr_chunk(
            N, G, ip, int(ip_dtype == np.int64), idx, int(idx_dtype == np.int64), dat, dk, nt,
            rnnz2, ctot2, gnnz2, gsum2,
        )
        assert mv2 == ref_max
        np.testing.assert_array_equal(gnnz2, ref_gnnz)
        np.testing.assert_array_equal(gsum2, ref_gsum)

    # Full encode round-trip check
    csr_typed = sp.csr_array((dat, idx, ip), shape=(N, G))
    X = sscm.SSCMMatrix(csr_typed, validate=True)
    np.testing.assert_array_equal(X.toarray(), dense)


@pytest.mark.parametrize("val_dtype", [np.uint32, np.int32, np.int64, np.float32, np.float64])
@pytest.mark.parametrize("idx_dtype", [np.int32, np.int64])
def test_unsorted_duplicates_and_explicit_zeros_rollback_parity(val_dtype, idx_dtype) -> None:
    """Verify unsorted rows (start, middle, end), duplicate columns, and explicit zeros (sorted & unsorted)."""
    G = 500
    rows_idx = [
        # Row 0: strictly sorted normal row
        [2, 15, 100, 499],
        # Row 1: unsorted right at the start of row (`col[1] < col[0]`)
        [80, 10, 90, 120],
        # Row 2: unsorted in the middle of row after several sorted nonzeros
        [5, 20, 40, 60, 35, 100, 200],
        # Row 3: unsorted only at the very last entry of row
        [1, 12, 33, 77, 150, 300, 299],
        # Row 4: duplicate columns (adjacent and non-adjacent) whose sum creates the new global max_val!
        [10, 50, 50, 200, 10, 50, 400],
        # Row 5: explicit zeros (including -0.0 on floats) at unsorted positions inside an otherwise sorted row
        [400, 12, 300, 88, 5, 250],
        # Row 6: explicit zeros mixed with unsorted & duplicate positive entries
        [99, 12, 0, 99, 7, 99],
        # Row 7: all-explicit-zero non-empty CSR slice
        [300, 10, 10],
        # Row 8: empty row
        [],
        # Row 9: > 40 entries unsorted to exercise radix sort (`n > 32`) in `sscm_sort_kv64` after rollback
        list(range(0, 200, 5)) + [3, 7, 15, 25],
    ]
    rows_val = [
        [3, 7, 1, 9],
        [4, 8, 2, 5],
        [1, 2, 3, 4, 9, 5, 6],
        [2, 3, 4, 5, 6, 7, 8],
        [100, 900, 800, 5, 200, 700, 11],  # col 50 sums to 900+800+700 = 2400 (global max!)
        [0, 5, 0, 12, 0, 19],              # nonzeros at cols [12, 88, 250] are strictly sorted!
        [6, 0, 4, 15, 0, 9],               # col 99 sums to 6+15+9 = 30
        [0, 0, 0],
        [],
        [2] * 40 + [5, 6, 7, 8],
    ]

    indptr = [0]
    flat_idx = []
    flat_val = []
    for r_i, r_v in zip(rows_idx, rows_val, strict=True):
        flat_idx.extend(r_i)
        flat_val.extend(r_v)
        indptr.append(len(flat_idx))

    N = len(rows_idx)
    ip_arr = np.asarray(indptr, dtype=idx_dtype)
    idx_arr = np.asarray(flat_idx, dtype=idx_dtype)
    dat_arr = np.asarray(flat_val, dtype=val_dtype)
    if np.dtype(val_dtype).kind == "f":
        # Put IEEE-754 -0.0 in one of the explicit zero slots
        zero_pos = np.flatnonzero(dat_arr == 0)
        if len(zero_pos) > 0:
            dat_arr[zero_pos[0]] = -0.0

    raw_csr = sp.csr_array((dat_arr, idx_arr, ip_arr), shape=(N, G))
    raw_csr.indptr = ip_arr
    raw_csr.indices = idx_arr
    raw_csr.data = dat_arr

    ref_rnnz, ref_ctot, ref_gnnz, ref_gsum, ref_gsumsq, ref_max = _oracle_scan_csr(raw_csr)
    assert ref_max == 2400

    dk = _IN_KIND[np.dtype(val_dtype)]
    for nt in (1, 4):
        rnnz = np.zeros(N, dtype=np.uint32)
        ctot = np.zeros(N, dtype=np.uint64)
        gnnz = np.zeros(G, dtype=np.uint64)
        gsum = np.zeros(G, dtype=np.uint64)
        gsumsq = np.zeros(G, dtype=np.float64)

        mv = M.scan_csr_chunk(
            N, G, ip_arr, int(idx_dtype == np.int64), idx_arr, int(idx_dtype == np.int64), dat_arr, dk, nt,
            rnnz, ctot, gnnz, gsum, gsumsq,
        )
        assert mv == ref_max
        np.testing.assert_array_equal(rnnz, ref_rnnz)
        np.testing.assert_array_equal(ctot, ref_ctot)
        np.testing.assert_array_equal(gnnz, ref_gnnz)
        np.testing.assert_array_equal(gsum, ref_gsum)
        np.testing.assert_array_equal(gsumsq, ref_gsumsq)

    # Full `Store.from_csr` parity against pre-canonicalized CSR
    canon_csr = sp.csr_array((dat_arr.copy(), idx_arr.copy(), ip_arr.copy()), shape=(N, G))
    canon_csr.sum_duplicates()
    canon_csr.eliminate_zeros()
    canon_csr.sort_indices()

    st_raw = sscm.Store.from_csr(raw_csr, validate=True)
    st_can = sscm.Store.from_csr(canon_csr, validate=True)
    assert st_raw.max_value == 2400
    assert st_raw.nnz == st_can.nnz
    np.testing.assert_array_equal(st_raw.row_nnz, st_can.row_nnz)
    np.testing.assert_array_equal(st_raw.row_sum, st_can.row_sum)
    np.testing.assert_array_equal(st_raw.col_nnz, st_can.col_nnz)
    np.testing.assert_array_equal(sscm.SSCMMatrix(st_raw).toarray(), sscm.SSCMMatrix(st_can).toarray())
    assert bytes(st_raw.framed_data_view()) == bytes(st_can.framed_data_view())
    assert bytes(st_raw.framed_aux_view()) == bytes(st_can.framed_aux_view())


@pytest.mark.parametrize("val_dtype", [np.uint32, np.float32, np.int64])
def test_wide_matrix_no_slot_hist_sorted_and_unsorted_mt(val_dtype) -> None:
    """Force `use_slot_hist == 0` (`G = 300_000`, `nt = 8` -> `10 * 300k * 24 = 72 MB > 32 MB`) and verify parity."""
    rng = np.random.default_rng(300000)
    N, G = 1024, 300_000
    nnz_per_row = 32
    indptr = np.arange(0, (N + 1) * nnz_per_row, nnz_per_row, dtype=np.int64)
    indices = np.empty(N * nnz_per_row, dtype=np.int32)
    vals = rng.integers(1, 50, size=N * nnz_per_row).astype(val_dtype)

    for r in range(N):
        lo, hi = r * nnz_per_row, (r + 1) * nnz_per_row
        cols = np.sort(rng.choice(G, size=nnz_per_row, replace=False)).astype(np.int32)
        if r % 17 == 0:
            # Deliberately make every 17th row unsorted + contain duplicate columns & an explicit 0
            cols[10] = cols[3]
            cols[25], cols[5] = cols[5], cols[25]
            vals[lo + 7] = 0
        indices[lo:hi] = cols

    raw_csr = sp.csr_array((vals, indices, indptr), shape=(N, G))
    raw_csr.indptr = indptr
    raw_csr.indices = indices
    raw_csr.data = vals

    ref_rnnz, ref_ctot, ref_gnnz, ref_gsum, ref_gsumsq, ref_max = _oracle_scan_csr(raw_csr)

    rnnz = np.zeros(N, dtype=np.uint32)
    ctot = np.zeros(N, dtype=np.uint64)
    gnnz = np.zeros(G, dtype=np.uint64)
    gsum = np.zeros(G, dtype=np.uint64)
    gsumsq = np.zeros(G, dtype=np.float64)

    mv = M.scan_csr_chunk(
        N, G, indptr, 1, indices, 0, vals, _IN_KIND[np.dtype(val_dtype)], 8,
        rnnz, ctot, gnnz, gsum, gsumsq,
    )
    assert mv == ref_max
    np.testing.assert_array_equal(rnnz, ref_rnnz)
    np.testing.assert_array_equal(ctot, ref_ctot)
    np.testing.assert_array_equal(gnnz, ref_gnnz)
    np.testing.assert_array_equal(gsum, ref_gsum)
    np.testing.assert_allclose(gsumsq, ref_gsumsq, rtol=0.0, atol=0.0)


def test_optimistic_scan_error_rollback_and_invalid_inputs() -> None:
    """Verify negative, fractional, NaN/Inf, overflow, and OOB column errors raise cleanly and roll back row prefix."""
    for G in (64, 300_000):
        nt = 8 if G == 300_000 else 2
        ip = np.array([0, 4], dtype=np.int64)
        idx_ok = np.array([1, 5, 10, 20], dtype=np.int32)

        def _run_bad(idx_arr: np.ndarray, dat_arr: np.ndarray, dk: int):
            rnnz = np.zeros(1, dtype=np.uint32)
            ctot = np.zeros(1, dtype=np.uint64)
            gnnz = np.zeros(G, dtype=np.uint64)
            gsum = np.zeros(G, dtype=np.uint64)
            gsumsq = np.zeros(G, dtype=np.float64)
            try:
                M.scan_csr_chunk(1, G, ip, 1, idx_arr, 0, dat_arr, dk, nt, rnnz, ctot, gnnz, gsum, gsumsq)
            finally:
                # Single-row partial prefix BEFORE the bad entry must have been rolled back to all zeros!
                assert int(gnnz.sum()) == 0
                assert int(gsum.sum()) == 0
                assert float(gsumsq.sum()) == 0.0

        # Negative values after 3 valid nonzeros
        with pytest.raises(ValueError, match="negative"):
            _run_bad(idx_ok, np.array([3, 4, 5, -1], dtype=np.int32), M.IN_I32)
        with pytest.raises(ValueError, match="negative"):
            _run_bad(idx_ok, np.array([3, 4, 5, -7], dtype=np.int64), M.IN_I64)
        with pytest.raises(ValueError, match="negative"):
            _run_bad(idx_ok, np.array([3.0, 4.0, 5.0, -2.0], dtype=np.float32), M.IN_F32)
        with pytest.raises(ValueError, match="negative"):
            _run_bad(idx_ok, np.array([3.0, 4.0, 5.0, -2.0], dtype=np.float64), M.IN_F64)

        # Non-integer / NaN / Inf floats after valid nonzeros
        for bad_f32 in (2.25, -0.5, np.nan, np.inf, -np.inf):
            with pytest.raises(ValueError, match="non-integer|NaN"):
                _run_bad(idx_ok, np.array([1.0, 2.0, 3.0, bad_f32], dtype=np.float32), M.IN_F32)
        for bad_f64 in (2.25, -0.5, np.nan, np.inf, -np.inf):
            with pytest.raises(ValueError, match="non-integer|NaN"):
                _run_bad(idx_ok, np.array([1.0, 2.0, 3.0, bad_f64], dtype=np.float64), M.IN_F64)

        # uint32 overflow (> 4294967295)
        with pytest.raises(OverflowError):
            _run_bad(idx_ok, np.array([1, 2, 3, 1 << 32], dtype=np.int64), M.IN_I64)
        with pytest.raises(OverflowError):
            _run_bad(idx_ok, np.array([1.0, 2.0, 3.0, 4294967296.0], dtype=np.float32), M.IN_F32)
        with pytest.raises(OverflowError):
            _run_bad(idx_ok, np.array([1.0, 2.0, 3.0, 4294967296.0], dtype=np.float64), M.IN_F64)
        # Duplicate column sum overflow on unsorted row
        with pytest.raises(OverflowError):
            _run_bad(
                np.array([2, 8, 12, 8], dtype=np.int32),
                np.array([5, 0xFFFFFFFF, 3, 1], dtype=np.uint32),
                M.IN_U32,
            )

        # Out-of-bounds column indices (< 0 and >= G), both sorted-prefix and post-unsorted
        with pytest.raises(ValueError):
            _run_bad(np.array([1, 5, 10, G], dtype=np.int32), np.array([1, 2, 3, 4], dtype=np.uint32), M.IN_U32)
        with pytest.raises(ValueError):
            _run_bad(np.array([1, 5, 10, -1], dtype=np.int32), np.array([1, 2, 3, 4], dtype=np.uint32), M.IN_U32)
        with pytest.raises(ValueError):
            _run_bad(np.array([10, 5, G, 12], dtype=np.int32), np.array([1, 2, 3, 4], dtype=np.uint32), M.IN_U32)


class _TrackingChunkIterable:
    """Custom repeatable `Iterable` that asserts bounded O(1-chunk) live retention via `weakref.ref`."""

    def __init__(self, dense_blocks: list[np.ndarray], *, dtype=np.uint32) -> None:
        self._dense_blocks = dense_blocks
        self._dtype = dtype
        self.iter_calls = 0
        self.max_alive_during_yield = 0
        self.refs: list[weakref.ReferenceType[sp.csr_matrix]] = []

    def _count_alive(self) -> int:
        gc.collect()
        return sum(1 for r in self.refs if r() is not None)

    def __iter__(self) -> Iterator[sp.csr_matrix]:
        self.iter_calls += 1
        for blk in self._dense_blocks:
            # Before constructing the next chunk, NO previous chunk should still be alive in RAM!
            alive_before = self._count_alive()
            chunk = sp.csr_matrix(blk.astype(self._dtype))
            self.refs.append(weakref.ref(chunk))
            alive_now = alive_before + 1
            if alive_now > self.max_alive_during_yield:
                self.max_alive_during_yield = alive_now
            # Drop local strong ref via yield-and-clear so generator frame doesn't pin `chunk` on next step!
            try:
                yield chunk
            finally:
                del chunk


@pytest.mark.parametrize("tile_height", [1, 16])
def test_encode_and_from_csr_chunks_all_four_input_modes_and_weakref_bound(tile_height: int) -> None:
    """Test `Store.from_csr_chunks` & `SSCMMatrix.from_csr_chunks` on:
    (a) `list` of chunks,
    (b) custom repeatable `Iterable` (`iter_calls == 2`, `max_alive <= 1`),
    (c) zero-arg `Callable` (`calls == 2`, `max_alive <= 1`),
    (d) one-shot generator expression,
    and verify 100% bit-identical `SSCMDAT` & `SSCMAUX` wire bytes to single-shot `Store.from_csr`!
    """
    rng = np.random.default_rng(777 + tile_height)
    G = 160
    # Include unaligned chunk heights (37, 0, 80, 115 -> 232 rows) to test `tile_height=16` carry alignment too!
    heights = [37, 0, 80, 115]
    dense_blocks = [
        np.where(rng.random((h, G)) < 0.06, rng.integers(1, 20, size=(h, G)).astype(np.float32), 0.0).astype(np.float32)
        for h in heights
    ]
    full_dense = np.vstack(dense_blocks)
    full_csr = sp.csr_matrix(full_dense)

    st_ref = sscm.Store.from_csr(full_csr, tile_height=tile_height, validate=True)
    ref_data_bytes = bytes(st_ref.framed_data_view())

    def _aux_sections_0_to_5(st: sscm.Store) -> bytes:
        import struct

        mv = memoryview(st.framed_aux_view()).cast("B")
        sec_lens = struct.unpack_from("<7Q", mv, 464)
        # Layout table bytes 64..520 (excluding sec_len[6] at 512..520) + sections 0..5 bytes
        s05_len = sum(sec_lens[:6])
        return bytes(mv[64:512]) + bytes(mv[520:536]) + bytes(mv[536 : 536 + s05_len])

    ref_aux_s05 = _aux_sections_0_to_5(st_ref)

    # (a) `list` of chunks
    chunk_list = [sp.csr_matrix(b) for b in dense_blocks]
    st_list = sscm.Store.from_csr_chunks(chunk_list, tile_height=tile_height, validate=True)
    X_list = sscm.SSCMMatrix.from_csr_chunks(chunk_list, tile_height=tile_height, validate=True)
    assert X_list.dtype == np.dtype("uint32")
    assert bytes(st_list.framed_data_view()) == ref_data_bytes
    assert _aux_sections_0_to_5(st_list) == ref_aux_s05
    assert {**st_list.provenance, "origin": st_ref.provenance["origin"]} == st_ref.provenance
    chunks_aux_bytes = bytes(st_list.framed_aux_view())
    assert bytes(X_list.store.framed_data_view()) == ref_data_bytes
    assert bytes(X_list.store.framed_aux_view()) == chunks_aux_bytes

    # (b) Custom repeatable `Iterable` — `Store.from_csr_chunks` AND `SSCMMatrix.from_csr_chunks`
    rep_enc = _TrackingChunkIterable(dense_blocks, dtype=np.float32)
    st_rep = sscm.Store.from_csr_chunks(rep_enc, tile_height=tile_height, validate=True)
    assert rep_enc.iter_calls == 2
    assert rep_enc.max_alive_during_yield == 1
    assert rep_enc._count_alive() == 0
    assert bytes(st_rep.framed_data_view()) == ref_data_bytes
    assert bytes(st_rep.framed_aux_view()) == chunks_aux_bytes

    rep_mat = _TrackingChunkIterable(dense_blocks, dtype=np.float32)
    X_mat_rep = sscm.SSCMMatrix.from_csr_chunks(rep_mat, tile_height=tile_height, validate=True)
    X_rep = X_mat_rep
    assert rep_mat.iter_calls == 2
    assert rep_mat.max_alive_during_yield == 1
    assert rep_mat._count_alive() == 0
    assert X_rep.dtype == np.dtype("uint32")
    assert bytes(X_rep.store.framed_data_view()) == ref_data_bytes
    assert bytes(X_rep.store.framed_aux_view()) == chunks_aux_bytes
    np.testing.assert_array_equal(X_rep.toarray(), full_dense)

    # (c) Zero-arg `Callable` — `Store.from_csr_chunks` AND `SSCMMatrix.from_csr_chunks`
    call_tracker_enc = _TrackingChunkIterable(dense_blocks, dtype=np.float32)
    call_count_enc = 0

    def _make_enc_iter():
        nonlocal call_count_enc
        call_count_enc += 1
        return iter(call_tracker_enc)

    st_call = sscm.Store.from_csr_chunks(_make_enc_iter, tile_height=tile_height, validate=True)
    assert call_count_enc == 2
    assert call_tracker_enc.max_alive_during_yield == 1
    assert call_tracker_enc._count_alive() == 0
    assert bytes(st_call.framed_data_view()) == ref_data_bytes
    assert bytes(st_call.framed_aux_view()) == chunks_aux_bytes

    call_tracker_mat = _TrackingChunkIterable(dense_blocks, dtype=np.int32)
    call_count_mat = 0

    def _make_mat_iter():
        nonlocal call_count_mat
        call_count_mat += 1
        return iter(call_tracker_mat)

    X_call = sscm.SSCMMatrix.from_csr_chunks(_make_mat_iter, tile_height=tile_height, validate=True)
    assert call_count_mat == 2
    assert call_tracker_mat.max_alive_during_yield == 1
    assert call_tracker_mat._count_alive() == 0
    assert X_call.dtype == np.dtype("uint32")
    np.testing.assert_array_equal(X_call.toarray(), full_dense.astype(np.int32))

    # (d) One-shot generator expression (fallback path)
    st_gen = sscm.Store.from_csr_chunks((sp.csr_matrix(b) for b in dense_blocks), tile_height=tile_height, validate=True)
    X_gen = sscm.SSCMMatrix.from_csr_chunks((sp.csr_matrix(b) for b in dense_blocks), tile_height=tile_height, validate=True)
    assert bytes(st_gen.framed_data_view()) == ref_data_bytes
    assert bytes(X_gen.store.framed_data_view()) == ref_data_bytes


def test_streaming_chunks_empty_and_nondeterministic_shape_errors() -> None:
    """Verify empty chunk edge cases and clear `ValueError` on Pass-1 vs Pass-2 shape/count mismatches."""
    # Empty chunks without n_cols raises ValueError
    for empty_src in ([], (), lambda: iter(()), (x for x in ())):
        with pytest.raises(ValueError, match="n_cols"):
            sscm.Store.from_csr_chunks(empty_src)
    for empty_src in ([], (), lambda: iter(()), (x for x in ())):
        with pytest.raises(ValueError, match="n_cols"):
            sscm.SSCMMatrix.from_csr_chunks(empty_src)

    # Empty chunks WITH n_cols / shape succeeds across all 4 modes
    for empty_src in ([], (), lambda: iter(())):
        st0 = sscm.Store.from_csr_chunks(empty_src, n_cols=25, validate=True)
        assert st0.shape == (0, 25) and st0.nnz == 0
        X0 = sscm.SSCMMatrix.from_csr_chunks(empty_src, shape=(0, 25), validate=True)
        assert X0.shape == (0, 25) and X0.nnz == 0 and X0.dtype == np.uint32

    # All-zero-row chunks in streaming mode
    X_zrows = sscm.SSCMMatrix.from_csr_chunks(
        lambda: [sp.csr_matrix((0, 12), dtype=np.int64), sp.csr_matrix((0, 12), dtype=np.int64)]
    )
    assert X_zrows.shape == (0, 12) and X_zrows.dtype == np.dtype("uint32")

    # Non-deterministic iterable: mismatched row count on Pass 2
    pass_num = 0

    def _bad_rows():
        nonlocal pass_num
        pass_num += 1
        yield sp.csr_matrix(np.ones((10 if pass_num == 1 else 11, 8), dtype=np.uint32))

    with pytest.raises(ValueError, match="Pass 2 shape"):
        sscm.Store.from_csr_chunks(_bad_rows)

    # Non-deterministic iterable: mismatched col count on Pass 2
    pass_num = 0

    def _bad_cols():
        nonlocal pass_num
        pass_num += 1
        yield sp.csr_matrix(np.ones((10, 8), dtype=np.uint32))
        yield sp.csr_matrix(np.ones((10, 8 if pass_num == 1 else 9), dtype=np.uint32))

    with pytest.raises(ValueError, match="Pass 2 shape"):
        sscm.SSCMMatrix.from_csr_chunks(_bad_cols)

    # Non-deterministic iterable: fewer chunks on Pass 2
    pass_num = 0

    def _fewer_chunks():
        nonlocal pass_num
        pass_num += 1
        yield sp.csr_matrix(np.ones((10, 8), dtype=np.uint32))
        if pass_num == 1:
            yield sp.csr_matrix(np.ones((5, 8), dtype=np.uint32))

    with pytest.raises(ValueError, match="Pass 2 yielded 1 chunks, expected 2"):
        sscm.Store.from_csr_chunks(_fewer_chunks)

    # Non-deterministic iterable: extra chunks on Pass 2
    pass_num = 0

    def _more_chunks():
        nonlocal pass_num
        pass_num += 1
        yield sp.csr_matrix(np.ones((10, 8), dtype=np.uint32))
        if pass_num == 2:
            yield sp.csr_matrix(np.ones((5, 8), dtype=np.uint32))

    with pytest.raises(ValueError, match="Pass 2 yielded more than 1 chunks"):
        sscm.Store.from_csr_chunks(_more_chunks)


def test_frame_builder_streaming_xxh64_all_boundary_splits() -> None:
    """Verify `M.FrameBuilder` (`hash_only=False` and `True`) across 0..100 KB and tricky 32B stripe boundaries."""
    rng = np.random.default_rng(20261126)
    csr = sp.csr_matrix(rng.integers(0, 4, size=(32, 24), dtype=np.uint32))
    st = sscm.Store.from_csr(csr)
    lay = st.layout
    lay_tup = lay.c_tuple()

    for total_len in (0, 1, 7, 31, 32, 33, 63, 64, 65, 131_079):
        raw = rng.integers(0, 256, size=total_len, dtype=np.uint8).tobytes()
        ref = bytes(
            M.frame_data_chunks(lay_tup, lay.src_of_stored, lay.stored_of_src, 32, st.nnz, (raw,) if total_len else ())
        )

        for step in (1, 7, 31, 32, 65537):
            if total_len > 256 and step < 31:
                continue
            parts = [raw[i : i + step] for i in range(0, total_len, step)]
            fb = M.FrameBuilder(max(0, total_len // 3), False)
            fb_hash = M.FrameBuilder(0, True)
            for p in parts:
                fb.append(p)
                fb_hash.append(p)
            assert len(fb) == total_len
            assert len(fb_hash) == total_len
            got = bytes(fb.finish(lay_tup, lay.src_of_stored, lay.stored_of_src, 32, st.nnz))
            got_hdr = bytes(fb_hash.finish(lay_tup, lay.src_of_stored, lay.stored_of_src, 32, st.nnz))
            assert got == ref
            assert len(got_hdr) == 64
            assert got_hdr == ref[:64]


@pytest.mark.parametrize("tile_height", [1, 16])
def test_sha256_identity_across_full_chunks_stream_and_convert_h5ad(tmp_path, tile_height: int) -> None:
    """Verify exact SHA-256 `data` & core `aux` parity across `Store.from_csr`, `Store.from_csr_chunks`, and `convert_h5ad`."""
    import hashlib
    import struct
    import h5py

    def _aux_core_sha256(aux_buf: bytes | memoryview) -> str:
        mv = memoryview(aux_buf).cast("B")
        sec_lens = struct.unpack_from("<7Q", mv, 64 + 400)
        s0_to_5 = sum(sec_lens[:6])
        return hashlib.sha256(bytes(mv[:40]) + bytes(mv[64 : 64 + 448]) + bytes(mv[536 : 536 + s0_to_5])).hexdigest()

    rng = np.random.default_rng(900 + tile_height)
    N, G = 620, 180
    dense = np.where(rng.random((N, G)) < 0.07, rng.integers(1, 35, size=(N, G), dtype=np.int32), 0).astype(np.int32)
    dense[100:130, :] = 0  # include all-zero row run
    full_csr = sp.csr_matrix(dense)

    st_full = sscm.Store.from_csr(full_csr, tile_height=tile_height, validate=True)
    sha_data = hashlib.sha256(st_full.framed_data_view()).hexdigest()
    sha_aux_core = _aux_core_sha256(st_full.framed_aux_view())

    cuts = [0, 113, 250, 250, 471, N]
    chunk_list = [full_csr[cuts[i] : cuts[i + 1]] for i in range(len(cuts) - 1)]
    st_list = sscm.Store.from_csr_chunks(chunk_list, tile_height=tile_height, validate=True)
    st_iter = sscm.Store.from_csr_chunks(
        lambda: (full_csr[cuts[i] : cuts[i + 1]].copy() for i in range(len(cuts) - 1)),
        tile_height=tile_height,
        validate=True,
    )
    assert hashlib.sha256(st_list.framed_data_view()).hexdigest() == sha_data
    assert _aux_core_sha256(st_list.framed_aux_view()) == sha_aux_core
    assert hashlib.sha256(st_iter.framed_data_view()).hexdigest() == sha_data
    assert hashlib.sha256(st_iter.framed_aux_view()).hexdigest() == hashlib.sha256(st_list.framed_aux_view()).hexdigest()

    # Convert from CSR .h5ad (both multi-chunk out-of-core `chunk_rows=113` and single-chunk `chunk_rows=1024`)
    src_csr_h5 = tmp_path / f"src_csr_{tile_height}.h5ad"
    with h5py.File(src_csr_h5, "w") as f:
        xg = f.create_group("X")
        xg.attrs["encoding-type"] = "csr_matrix"
        xg.attrs["encoding-version"] = "0.1.0"
        xg.attrs["shape"] = [N, G]
        xg.create_dataset("data", data=full_csr.data)
        xg.create_dataset("indices", data=full_csr.indices)
        xg.create_dataset("indptr", data=full_csr.indptr)

    h5_aux_hashes: list[str] = []
    for cr in (113, 1024):
        dst_h5 = tmp_path / f"dst_csr_{tile_height}_{cr}.h5ad"
        sscm.write(dst_h5, src_csr_h5, chunk_rows=cr, tile_height=tile_height, validate=True)
        with h5py.File(dst_h5, "r") as f:
            raw_aux = f["X/aux"][:].tobytes()
            assert hashlib.sha256(f["X/data"][:].tobytes()).hexdigest() == sha_data
            assert _aux_core_sha256(raw_aux) == sha_aux_core
            h5_aux_hashes.append(hashlib.sha256(raw_aux).hexdigest())
            X_loaded = sscm.io.read_elem(f["X"], verify_checksum=True)
        np.testing.assert_array_equal(X_loaded.toarray(), dense)
    assert h5_aux_hashes[0] == h5_aux_hashes[1]

    # Convert from dense .h5ad (`chunk_rows=113`)
    src_dense_h5 = tmp_path / f"src_dense_{tile_height}.h5ad"
    dst_dense_h5 = tmp_path / f"dst_dense_{tile_height}.h5ad"
    with h5py.File(src_dense_h5, "w") as f:
        f.create_dataset("X", data=dense)
    sscm.write(dst_dense_h5, src_dense_h5, chunk_rows=113, tile_height=tile_height, validate=True)
    with h5py.File(dst_dense_h5, "r") as f:
        assert hashlib.sha256(f["X/data"][:].tobytes()).hexdigest() == sha_data
        assert _aux_core_sha256(f["X/aux"][:].tobytes()) == sha_aux_core


def test_convert_h5ad_parallel_pread_fast_path_and_selective_rows(tmp_path, monkeypatch) -> None:
    """Confirm multi-chunk `convert_h5ad` output uses `_h5_parallel` multithreaded `pread` and `read_rows`."""
    import h5py
    import sscm._h5_parallel as h5p

    monkeypatch.setattr(h5p, "_MIN_BYTES", 0)
    monkeypatch.setattr(sscm._io, "_PREAD_MIN_BYTES", 0)

    rng = np.random.default_rng(404)
    N, G = 1024, 256
    csr = sp.random(N, G, density=0.14, format="csr", dtype=np.int32, random_state=rng)
    csr.data[:] = rng.integers(1, 30, size=csr.nnz, dtype=np.int32)
    csr.sort_indices()

    src_h5 = tmp_path / "in.h5ad"
    dst_h5 = tmp_path / "out.h5ad"
    with h5py.File(src_h5, "w") as f:
        xg = f.create_group("X")
        xg.attrs["encoding-type"] = "csr_matrix"
        xg.attrs["encoding-version"] = "0.1.0"
        xg.attrs["shape"] = [N, G]
        xg.create_dataset("data", data=csr.data)
        xg.create_dataset("indices", data=csr.indices)
        xg.create_dataset("indptr", data=csr.indptr)

    sscm.write(dst_h5, src_h5, chunk_rows=128)

    pread_calls: list[int] = []
    orig_pieces = h5p._read_pieces_into_view

    def _spy_pieces(handles, pieces, out_u8_view, n_workers):
        pread_calls.append(len(pieces))
        return orig_pieces(handles, pieces, out_u8_view, n_workers)

    monkeypatch.setattr(h5p, "_read_pieces_into_view", _spy_pieces)
    sscm.io.clear_read_cache()
    with h5py.File(dst_h5, "r") as f:
        assert f["X/data"].chunks is not None
        X1 = sscm.io.read_elem(f["X"])
        X2 = sscm.io.read_elem(f["X"])
        assert X1.store is X2.store  # weakref cache hit via h5o.get_info(ds.id).addr!
    assert len(pread_calls) >= 1
    np.testing.assert_array_equal(X1.toarray(), csr.toarray())

    sub = sscm.io.read_rows(dst_h5, np.array([999, 0, 513, 128, 513], dtype=np.int64))
    np.testing.assert_array_equal(sub.toarray(), csr[[999, 0, 513, 128, 513]].toarray())


@pytest.mark.skipif(not hasattr(__import__("os"), "fork"), reason="POSIX resource RSS check")
def test_peak_rss_1x_from_csr_chunks_and_o1_chunk_convert_h5ad(tmp_path) -> None:
    """Verify `Store.from_csr_chunks` scales at ~1x compressed Store RAM (down from 2x) and `convert_h5ad` is O(1 chunk)."""
    import os
    import subprocess
    import sys
    import h5py

    G, k = 2048, 600
    rng = np.random.default_rng(5150)
    # Build an 8192-row random count block (~2.5 MB per 1024 rows) and tile 3x vs 12x (~15 MB vs ~60 MB Store)
    blk_rows = 8192
    blk_idx = np.empty(blk_rows * k, dtype=np.int32)
    for sub in range(0, blk_rows, 512):
        cols = rng.choice(G, size=(512, k), replace=True)
        # Ensure unique sorted columns per row so compression isn't degenerate
        cols = (np.sort(rng.integers(0, G - k, size=(512, k)), axis=1) + np.arange(k, dtype=np.int32)).astype(np.int32)
        blk_idx[sub * k : (sub + 512) * k] = cols.ravel()
    blk_dat = rng.geometric(p=0.30, size=blk_rows * k).astype(np.int32)

    def _write_src(path, n_blocks: int) -> None:
        N = n_blocks * blk_rows
        nnz = N * k
        with h5py.File(path, "w") as f:
            xg = f.create_group("X")
            xg.attrs["encoding-type"] = "csr_matrix"
            xg.attrs["encoding-version"] = "0.1.0"
            xg.attrs["shape"] = [N, G]
            xg.create_dataset("indptr", data=np.arange(0, nnz + 1, k, dtype=np.int64))
            ds_i = xg.create_dataset("indices", shape=(nnz,), dtype=np.int32)
            ds_d = xg.create_dataset("data", shape=(nnz,), dtype=np.int32)
            for b in range(n_blocks):
                lo, hi = b * blk_rows * k, (b + 1) * blk_rows * k
                ds_i[lo:hi] = blk_idx
                ds_d[lo:hi] = blk_dat

    src_small = tmp_path / "rss_small.h5ad"
    src_large = tmp_path / "rss_large.h5ad"
    _write_src(src_small, 4)   # 32,768 rows (~17 MB compressed Store, 4 MiB HDF5 chunks)
    _write_src(src_large, 18)  # 147,456 rows (~77 MB compressed Store, ~707 MB raw CSR)

    sscm_root = str(__import__("pathlib").Path(sscm.__file__).resolve().parent.parent)
    env = {**os.environ, "PYTHONPATH": sscm_root, "SSCM_NUM_THREADS": "4"}

    conv_probe = (
        "import resource, sys, tracemalloc, h5py, scipy.sparse, sscm, sscm._writer, sscm._unified_io\n"
        "tracemalloc.start()\n"
        "rss0 = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss\n"
        "sscm.write(sys.argv[2], sys.argv[1], chunk_rows=1024, overwrite=True)\n"
        "_, py_peak = tracemalloc.get_traced_memory()\n"
        "rss1 = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss\n"
        "scale = 1 if sys.platform == 'darwin' else 1024\n"
        "with h5py.File(sys.argv[2], 'r') as f:\n"
        "    st_b = int(f['X/data'].shape[0]) + int(f['X/aux'].shape[0])\n"
        "print(rss0 * scale, rss1 * scale, py_peak, st_b)\n"
    )
    rss0_c1, rss_c1, py_c1, st_c1 = [
        int(x)
        for x in subprocess.check_output(
            [sys.executable, "-c", conv_probe, str(src_small), str(tmp_path / "out_s.h5ad")], env=env, text=True
        ).split()
    ]
    rss0_c2, rss_c2, py_c2, st_c2 = [
        int(x)
        for x in subprocess.check_output(
            [sys.executable, "-c", conv_probe, str(src_large), str(tmp_path / "out_l.h5ad")], env=env, text=True
        ).split()
    ]
    d_store = st_c2 - st_c1
    assert d_store > (50 << 20)
    # 1. Traced Python/NumPy peak allocation during `convert_h5ad` is tiny O(1 chunk) (< 0.25x compressed Store)!
    assert py_c2 < st_c2 * 0.25, f"convert_h5ad py_peak {py_c2} >= 0.25 * st_bytes {st_c2}"
    # 2. Even including C worker threads & OS allocator magazines, total RSS delta is strictly < 1.0x Store!
    assert (rss_c2 - rss0_c2) < st_c2, f"convert_h5ad total RSS delta {rss_c2 - rss0_c2} >= st_bytes {st_c2}"
    conv_growth_ratio = ((rss_c2 - rss0_c2) - (rss_c1 - rss0_c1)) / float(d_store)
    max_conv_growth = 0.80 if sys.platform == "darwin" else 0.55
    assert conv_growth_ratio < max_conv_growth, f"convert_h5ad RSS grew {conv_growth_ratio:.2f}x with Store size"

    enc_probe = (
        "import resource, sys, h5py, numpy as np, scipy.sparse as sp, sscm\n"
        "bi = np.empty(1024 * 600, dtype=np.int32)\n"
        "bd = np.empty(1024 * 600, dtype=np.int32)\n"
        "rss0 = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss\n"
        "def gen():\n"
        "    with h5py.File(sys.argv[1], 'r') as f:\n"
        "        xg = f['X']\n"
        "        N, G = [int(x) for x in xg.attrs['shape']]\n"
        "        ip_ds, idx_ds, dat_ds = xg['indptr'], xg['indices'], xg['data']\n"
        "        for r0 in range(0, N, 1024):\n"
        "            r1 = min(r0 + 1024, N)\n"
        "            ip = np.asarray(ip_ds[r0:r1+1], dtype=np.int64)\n"
        "            p0, p1 = int(ip[0]), int(ip[-1])\n"
        "            n = p1 - p0\n"
        "            idx_ds.read_direct(bi, np.s_[p0:p1], np.s_[:n])\n"
        "            dat_ds.read_direct(bd, np.s_[p0:p1], np.s_[:n])\n"
        "            c = sp.csr_array((bd[:n], bi[:n], (ip - p0).astype(np.int32)), shape=(r1-r0, G), copy=False)\n"
        "            try:\n"
        "                yield c\n"
        "            finally:\n"
        "                del c\n"
        "st = sscm.Store.from_csr_chunks(gen)\n"
        "rss = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss\n"
        "scale = 1 if sys.platform == 'darwin' else 1024\n"
        "print(rss0 * scale, rss * scale, st.nbytes)\n"
    )
    rss0_e1, rss_e1, st_e1 = [
        int(x)
        for x in subprocess.check_output([sys.executable, "-c", enc_probe, str(src_small)], env=env, text=True).split()
    ]
    rss0_e2, rss_e2, st_e2 = [
        int(x)
        for x in subprocess.check_output([sys.executable, "-c", enc_probe, str(src_large)], env=env, text=True).split()
    ]
    # Section 6 provenance `origin` ("write" vs "from_csr_chunks") can differ by one 8-byte alignment word
    assert abs((st_e2 - st_e1) - d_store) <= 16
    # `Store.from_csr_chunks` marginal RSS growth must be ~1.0x Store size (well below the old 2.0x double-buffering)!
    enc_growth_ratio = ((rss_e2 - rss0_e2) - (rss_e1 - rss0_e1)) / float(d_store)
    assert enc_growth_ratio < 1.35, f"Store.from_csr_chunks RSS grew {enc_growth_ratio:.2f}x with Store size (expected ~1.0x)"
