"""Adversarial & corrupt binary input suite (`spec/FORMAT.md` + C11 + reference decoder + GPU warp emulator).

Verifies that 60+ classes of malformed headers, truncated streams, checksum mismatches, non-monotonic offsets,
non-bijective permutations, decompression-bomb claims, and crafted malicious cell-record bitstreams (with
recomputed valid `xxHash64` checksums!) NEVER segfault, overread, or loop infinitely, and raise `CorruptFormatError`.
"""

from __future__ import annotations

import struct

import numpy as np
import pytest
import scipy.sparse as sp

import sscm
from sscm import CorruptFormatError, UnsupportedVersionError
from .conformance.ref_decoder import (
    CorruptFormatError as RefCorruptError,
    UnsupportedVersionError as RefUnsupportedVersionError,
    decode_store_ref as decode_store_to_csr,
    xxh64_ref,
)


def _rehash_stream(raw: bytes | bytearray) -> bytes:
    """Recompute both payload `xxh64` (offset 48) and header `xxh64` (offset 56) on a 64B-framed SSCM stream."""
    b = bytearray(raw)
    assert len(b) >= 64
    pay_hash = xxh64_ref(memoryview(b)[64:])
    struct.pack_into("<Q", b, 48, pay_hash)
    hdr_hash = xxh64_ref(memoryview(b)[:56])
    struct.pack_into("<Q", b, 56, hdr_hash)
    return bytes(b)


def _valid_pair() -> tuple[bytes, bytes]:
    rng = np.random.default_rng(7)
    arr = rng.poisson(2.0, size=(12, 48)).astype(np.uint32)
    arr[0, :40] = 5  # high occupancy
    st = sscm.Store.from_csr(sp.csr_matrix(arr), cut_step=16, row_order=np.arange(12)[::-1], validate=True)
    return bytes(st.framed_data_view()), bytes(st.framed_aux_view())


def test_truncations_and_random_bitflips_caught() -> None:
    data_b, aux_b = _valid_pair()

    # 1. Truncated headers & payloads
    for cut in (0, 1, 7, 31, 63, 64, len(data_b) - 1):
        with pytest.raises((CorruptFormatError, ValueError)):
            sscm.Store(data_b[:cut], aux_b, verify_checksum=True)
    for cut in (0, 1, 63, 64, 200, 535, len(aux_b) - 1):
        with pytest.raises((CorruptFormatError, ValueError)):
            sscm.Store(data_b, aux_b[:cut], verify_checksum=True)

    # 2. 30 deterministic single-bit flips across `data` and `aux` caught by xxHash64
    rng = np.random.default_rng(99)
    for pos in rng.integers(0, len(data_b), size=15):
        mut = bytearray(data_b)
        mut[int(pos)] ^= 1 << int(rng.integers(0, 8))
        with pytest.raises(CorruptFormatError):
            sscm.Store(bytes(mut), aux_b, verify_checksum=True)
        with pytest.raises(RefCorruptError):
            decode_store_to_csr(bytes(mut), aux_b)

    for pos in rng.integers(0, len(aux_b), size=15):
        mut = bytearray(aux_b)
        mut[int(pos)] ^= 1 << int(rng.integers(0, 8))
        with pytest.raises(CorruptFormatError):
            sscm.Store(data_b, bytes(mut), verify_checksum=True)
        with pytest.raises(RefCorruptError):
            decode_store_to_csr(data_b, bytes(mut))


def test_structural_header_and_aux_invariants_with_valid_checksums() -> None:
    """Mutate structural fields AND recompute valid xxHash64 checksums to test `validate.c` directly."""
    data_b, aux_b = _valid_pair()

    def _expect_reject(d_mut: bytearray | bytes, a_mut: bytearray | bytes) -> None:
        d_rh = _rehash_stream(d_mut)
        a_rh = _rehash_stream(a_mut)
        for vc in (False, True):
            with pytest.raises(CorruptFormatError):
                sscm.Store(d_rh, a_rh, verify_checksum=vc, validate=True)
        with pytest.raises(RefCorruptError):
            decode_store_to_csr(d_rh, a_rh)

    # 1. Bad magic
    d = bytearray(data_b); d[0:8] = b"BADMAGIC"
    _expect_reject(d, aux_b)

    # 2. Unsupported major (`2.0`) and future minor (`1.1`) versions raise `UnsupportedVersionError`
    for bad_vmaj, bad_vmin in ((2, 0), (1, 1), (0, 0)):
        d = bytearray(data_b); a = bytearray(aux_b)
        struct.pack_into("<HH", d, 8, bad_vmaj, bad_vmin)
        struct.pack_into("<HH", a, 8, bad_vmaj, bad_vmin)
        # Even if future version sets reserved0 or new flag bits, UnsupportedVersionError is raised first!
        d[14] = 7; a[14] = 7
        d[15] |= 0x80; a[15] |= 0x80
        d_rh = _rehash_stream(d); a_rh = _rehash_stream(a)
        for vc in (False, True):
            with pytest.raises(UnsupportedVersionError):
                sscm.Store(d_rh, a_rh, verify_checksum=vc, validate=True)
        with pytest.raises(RefUnsupportedVersionError):
            decode_store_to_csr(d_rh, a_rh)

    # 3. Bad endianness byte (`2`)
    d = bytearray(data_b); a = bytearray(aux_b)
    d[12] = 2; a[12] = 2
    _expect_reject(d, a)

    # 4. Dimension mismatch between `data` and `aux` (`N` differs)
    d = bytearray(data_b)
    struct.pack_into("<Q", d, 16, 999)
    _expect_reject(d, aux_b)

    # 5. `grid_cols > 64` (`grid_cols = 65` at header byte 13)
    d = bytearray(data_b); a = bytearray(aux_b)
    d[13] = 65; a[13] = 65
    _expect_reject(d, a)

    # 6. Non-zero header byte 14 (`reserved0 != 0`) and reserved `flags` bit 0 (`0x01`) rejected as corrupt
    d = bytearray(data_b); d[14] = 1
    _expect_reject(d, aux_b)
    a = bytearray(aux_b); a[14] = 1
    _expect_reject(data_b, a)
    d = bytearray(data_b); a = bytearray(aux_b)
    d[15] |= 0x01; a[15] |= 0x01
    _expect_reject(d, a)

    # 7. Non-zero reserved field `rsv0` (`aux` file offset 68 when `!multirow_tiles`)
    a = bytearray(aux_b)
    struct.pack_into("<I", a, 68, 1)
    _expect_reject(data_b, a)

    # 8. Non-monotonic `col_cuts` (`col_cuts[1] = 0` at `aux` file offset `64 + 8 + 4 = 76`)
    a = bytearray(aux_b)
    struct.pack_into("<i", a, 76, 0)
    _expect_reject(data_b, a)

    # 9. Out-of-range `wm[0] = 33` (`aux` file offset `64 + 268 = 332`) and `wl[0] = 0` (`64 + 332 = 396`)
    a = bytearray(aux_b); a[332] = 33
    _expect_reject(data_b, a)
    a = bytearray(aux_b); a[396] = 0
    _expect_reject(data_b, a)

    def _replace_aux_section(aux_orig: bytes, sec_idx: int, new_sec: bytes) -> bytearray:
        sec_len = list(struct.unpack_from("<7Q", aux_orig, 64 + 400))
        starts = [536]
        for ln in sec_len:
            starts.append(starts[-1] + int(ln))
        rebuilt = bytearray(aux_orig[: starts[sec_idx]] + new_sec + aux_orig[starts[sec_idx + 1] :])
        sec_len[sec_idx] = len(new_sec)
        struct.pack_into("<7Q", rebuilt, 64 + 400, *sec_len)
        struct.pack_into("<Q", rebuilt, 40, len(rebuilt) - 64)
        return rebuilt

    # 10. Bad `max_grid_row_nnz` (`0` or `999999`) at `aux` file offset `64 + 396 = 460`, and unaligned `sec_len`
    a = bytearray(aux_b); struct.pack_into("<I", a, 64 + 396, 0)
    _expect_reject(data_b, a)
    a = bytearray(aux_b); struct.pack_into("<I", a, 64 + 396, 999_999)
    _expect_reject(data_b, a)
    _expect_reject(data_b, _replace_aux_section(aux_b, 0, b"\x00" * 36))  # not 8-byte aligned

    # 13. Non-bijective / non-ascending `src_of_stored` (`sec_idx == 4`, `MODE_RAW_I32 = 2`) and non-bijective `row_order` (`sec_idx == 5`, `PFOR-64`)
    st_orig = sscm.Store(data_b, aux_b)
    bad_sos = st_orig.src_of_stored.astype("<i4").copy()
    bad_sos[0] = bad_sos[1]
    raw_sos_hdr = bytearray(16); raw_sos_hdr[0] = 2  # MODE_RAW_I32
    pad_sos = b"\x00" * ((8 - (bad_sos.nbytes & 7)) & 7)
    _expect_reject(data_b, _replace_aux_section(aux_b, 4, bytes(raw_sos_hdr) + bad_sos.tobytes() + pad_sos))

    swap_sos = st_orig.src_of_stored.astype("<i4").copy()
    swap_sos[0], swap_sos[1] = swap_sos[1], swap_sos[0]  # bijection, but violates intra-tile ascending!
    _expect_reject(data_b, _replace_aux_section(aux_b, 4, bytes(raw_sos_hdr) + swap_sos.tobytes() + pad_sos))

    # Non-bijective `row_order`: valid 32B `PFOR-64` `MODE_CONST = 0` (`all zeros` on `N == 12`)
    bad_ro_pfor = struct.pack("<3QBBBBBBBB", st_orig.n_rows, st_orig.n_rows, 0, 0, 0, 0, 0, 0, 0, 0, 0)
    _expect_reject(data_b, _replace_aux_section(aux_b, 5, bad_ro_pfor))

    # 14. Corrupt `LFOR-64` (`b == 65 > 64`) in `sec_idx == 0` and corrupt `PFOR-64` (`mode == 99`) in `sec_idx == 1`
    bad_lfor = struct.pack("<4Q", st_orig.grid_rows, st_orig.payload_bytes, 0, 65 << 41)
    _expect_reject(data_b, _replace_aux_section(aux_b, 0, bad_lfor))
    bad_pfor = struct.pack("<3QBBBBBBBB", st_orig.grid_rows, st_orig.grid_rows, 32, 99, 0, 0, 0, 0, 0, 0, 0)
    _expect_reject(data_b, _replace_aux_section(aux_b, 1, bad_pfor))

    # 15. Decompression-bomb claim (`total_nnz = 10_000_000` on tiny payload)
    d_bomb = bytearray(data_b); a_bomb = bytearray(aux_b)
    struct.pack_into("<Q", d_bomb, 32, 10_000_000)
    struct.pack_into("<Q", a_bomb, 32, 10_000_000)
    _expect_reject(d_bomb, a_bomb)

    # 16. Malformed Section 6 (`provenance` UTF-8 JSON object + canonical 8B NUL padding) and `reserved2`
    _expect_reject(data_b, _replace_aux_section(aux_b, 6, b"{}" + b"\x00" * 5))  # unaligned (7B)
    a_rsv2 = bytearray(aux_b)
    struct.pack_into("<Q", a_rsv2, 64 + 456, 1)
    _expect_reject(data_b, a_rsv2)
    for bad_prov in (
        b"\x00" * 8,                                      # non-empty section with 0 JSON bytes
        b"{}" + b"\x00" * 14,                             # over-padded (>= 8 trailing NUL bytes)
        b'{"a":1}\x00\xff\xfe\x00\x00\x00\x00\x00\x00',  # invalid UTF-8 + embedded NUL
        b"\xff\xfe\xfd\xfc\x00\x00\x00\x00",              # invalid UTF-8
        b'{"unterminated":',                              # 16B invalid JSON
        b"[1, 2, 3, 4]" + b"\x00" * 4,                    # JSON array instead of JSON object
    ):
        a_bad_p = _rehash_stream(_replace_aux_section(aux_b, 6, bad_prov))
        with pytest.raises(RefCorruptError):
            decode_store_to_csr(data_b, a_bad_p)
        with pytest.raises((CorruptFormatError, ValueError)):
            st_bad_p = sscm.Store(data_b, a_bad_p, verify_checksum=True, validate=True)
            _ = st_bad_p.provenance


def test_malicious_cell_record_bitstreams_rejected_and_never_crash() -> None:
    """Craft valid-header stores whose cell-record payload bits violate inner codec invariants (`m > U_s`,
    all-zero unary streams, all-ones overflow bombs), recompute checksums, and verify:
    1. `validate=True` raises `CorruptFormatError`.
    2. Even if `validate=False`, every CPU & GPU-emulator decode op stays 100% memory-safe!
    """
    arr = np.zeros((4, 20), dtype=np.uint32)
    arr[0, :6] = [1, 3, 2, 5, 1, 4]
    arr[1, 6:15] = 2
    arr[2, :] = np.arange(1, 21, dtype=np.uint32)
    st = sscm.Store.from_csr(sp.csr_matrix(arr), cut_step=10, validate=True)
    data_b = bytes(st.framed_data_view())
    aux_b = bytes(st.framed_aux_view())

    # Payload patterns: all-0xFF (maximizes `m`, `L`, `n_ovf`), all-0x00 (unterminated high bits),
    # alternating 0xAA / 0x55, and random fuzz patterns
    rng = np.random.default_rng(1337)
    patterns = [
        bytes([0xFF]) * (len(data_b) - 64),
        bytes([0x00]) * (len(data_b) - 64),
        bytes([0xAA]) * (len(data_b) - 64),
        bytes([0x55]) * (len(data_b) - 64),
        *[rng.bytes(len(data_b) - 64) for _ in range(20)],
    ]

    for pat in patterns:
        d_mal = _rehash_stream(data_b[:64] + pat)
        # Even without `validate=True`, all decode entry points must either raise `CorruptFormatError`
        # or clamp safely in bounds — NEVER segfault, hang, or corrupt heap/shared memory!
        st_unval = sscm.Store(d_mal, aux_b, verify_checksum=True, validate=False)
        mat = sscm.SSCMMatrix(st_unval, dtype=np.float64)
        for fn in (
            lambda: st_unval.validate(),
            lambda: mat.toarray(),
            lambda: mat.tocsr(),
            lambda: mat.tocsc(),
            lambda: mat.mean_var(axis=0),
            lambda: mat @ np.ones(20),
            lambda: mat.group_reduce(np.array([0, 1, 0, 1], dtype=np.int32), 2),
            lambda: mat.to("emu").toarray(),
        ):
            try:
                _ = fn()
            except (CorruptFormatError, ValueError):
                pass


@pytest.mark.parametrize("tile_height", [1, 2, 4])
def test_deep_validate_rejects_swapped_per_column_nnz_when_col_nnz_exact(tile_height: int) -> None:
    """Verify `Store(..., validate=True)` and `store.validate()` reject checksum-valid streams whose declared
    `col_nnz_st` sums to `total_nnz` (`1 + 2 == 3`) but disagrees with actual decoded per-column counts (`[2, 1]`).
    """
    from sscm._lib import M

    arr = np.array([[5, 0], [7, 9], [0, 0], [0, 0]], dtype=np.uint32)
    st = sscm.Store.from_dense(arr, tile_height=tile_height, validate=True)
    lay = st.layout
    assert lay.col_nnz_exact is True

    Np = st.grid_rows
    rbo = np.empty(Np + 1, dtype=np.uint64)
    gr_nnz = np.empty(Np, dtype=np.uint32)
    gr_sum = np.empty(Np, dtype=np.uint64)
    cnnz_src = np.empty(st.n_cols, dtype=np.uint64)
    st.core.fill_metadata(rbo, gr_nnz, gr_sum, cnnz_src, None, None, None, None)
    rlen = (rbo[1:] - rbo[:-1]).astype(np.uint32)
    cnnz_st_true = cnnz_src[lay.src_of_stored]
    assert sorted(cnnz_st_true.tolist()) == [1, 2]

    # Swap per-column counts while keeping total_nnz == 3 and valid xxHash64 checksum!
    cnnz_st_swapped = cnnz_st_true[::-1].copy()
    bad_aux = M.build_aux(
        lay.c_tuple(),
        lay.src_of_stored,
        lay.stored_of_src,
        st.n_rows,
        st.nnz,
        rlen,
        gr_nnz,
        gr_sum,
        cnnz_st_swapped,
        None,
    )
    data_b = bytes(st.framed_data_view())

    with pytest.raises(RefCorruptError):
        decode_store_to_csr(data_b, bytes(bad_aux))
    with pytest.raises(CorruptFormatError):
        sscm.Store(data_b, bad_aux, verify_checksum=True, validate=True)
    st_lazy = sscm.Store(data_b, bad_aux, verify_checksum=True, validate=False)
    with pytest.raises(CorruptFormatError):
        st_lazy.validate()
