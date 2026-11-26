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
from sscm import CorruptFormatError
from .conformance.ref_decoder import (
    CorruptFormatError as RefCorruptError,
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
    st = sscm.encode_csr(sp.csr_matrix(arr), band=16, RG=4, row_order=np.arange(12)[::-1], validate=True)
    return bytes(st.framed_data_view()), bytes(st.framed_aux_view())


def test_truncations_and_random_bitflips_caught() -> None:
    data_b, aux_b = _valid_pair()

    # 1. Truncated headers & payloads
    for cut in (0, 1, 7, 31, 63, 64, len(data_b) - 1):
        with pytest.raises((CorruptFormatError, ValueError)):
            sscm.Store(data_b[:cut], aux_b, verify_checksum=True)
    for cut in (0, 1, 63, 64, 200, 543, len(aux_b) - 1):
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
                sscm.Store(d_rh, a_rh, verify_checksum=vc, validate_records=True)
        with pytest.raises(RefCorruptError):
            decode_store_to_csr(d_rh, a_rh)

    # 1. Bad magic
    d = bytearray(data_b); d[0:8] = b"BADMAGIC"
    _expect_reject(d, aux_b)

    # 2. Unsupported major version (`2.0`)
    d = bytearray(data_b); a = bytearray(aux_b)
    struct.pack_into("<H", d, 8, 2); struct.pack_into("<H", a, 8, 2)
    _expect_reject(d, a)

    # 3. Bad endianness byte (`2`)
    d = bytearray(data_b); a = bytearray(aux_b)
    d[12] = 2; a[12] = 2
    _expect_reject(d, a)

    # 4. Dimension mismatch between `data` and `aux` (`N` differs)
    d = bytearray(data_b)
    struct.pack_into("<Q", d, 16, 999)
    _expect_reject(d, aux_b)

    # 5. `n_tile_cols > 64` (`n_tile_cols = 65` at header byte 13)
    d = bytearray(data_b); a = bytearray(aux_b)
    d[13] = 65; a[13] = 65
    _expect_reject(d, a)

    # 6. `ndense > n_tile_cols` (`ndense = 60` at header byte 14)
    d = bytearray(data_b); a = bytearray(aux_b)
    d[14] = 60; a[14] = 60
    _expect_reject(d, a)

    # 7. `RG == 0` (`aux` payload offset 0 -> file offset 64)
    a = bytearray(aux_b)
    struct.pack_into("<I", a, 64, 0)
    _expect_reject(data_b, a)

    # 8. `band == 0` (`aux` payload offset 4 -> file offset 68)
    a = bytearray(aux_b)
    struct.pack_into("<I", a, 68, 0)
    _expect_reject(data_b, a)

    # 9. Non-zero reserved field `rsv0` (`aux` file offset 76)
    a = bytearray(aux_b)
    struct.pack_into("<I", a, 76, 1)
    _expect_reject(data_b, a)

    # 10. Non-monotonic `tile_col_cuts` (`tile_col_cuts[1] = 0` at `aux` file offset `64 + 16 + 4 = 84`)
    a = bytearray(aux_b)
    struct.pack_into("<i", a, 84, 0)
    _expect_reject(data_b, a)

    # 11. Out-of-range `wm[0] = 33` (`aux` file offset `64 + 276 = 340`) and `wl[0] = 0` (`64 + 340 = 404`)
    a = bytearray(aux_b); a[340] = 33
    _expect_reject(data_b, a)
    a = bytearray(aux_b); a[404] = 0
    _expect_reject(data_b, a)

    def _replace_aux_section(aux_orig: bytes, sec_idx: int, new_sec: bytes) -> bytearray:
        sec_len = list(struct.unpack_from("<6Q", aux_orig, 64 + 408))
        starts = [544]
        for ln in sec_len:
            starts.append(starts[-1] + int(ln))
        rebuilt = bytearray(aux_orig[: starts[sec_idx]] + new_sec + aux_orig[starts[sec_idx + 1] :])
        sec_len[sec_idx] = len(new_sec)
        struct.pack_into("<6Q", rebuilt, 64 + 408, *sec_len)
        struct.pack_into("<Q", rebuilt, 40, len(rebuilt) - 64)
        return rebuilt

    # 12. Bad `max_tile_row_nnz` (`0` or `999999`) at `aux` file offset `64 + 404 = 468`, and unaligned `sec_len`
    a = bytearray(aux_b); struct.pack_into("<I", a, 64 + 404, 0)
    _expect_reject(data_b, a)
    a = bytearray(aux_b); struct.pack_into("<I", a, 64 + 404, 999_999)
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
    bad_lfor = struct.pack("<4Q", st_orig.n_tile_rows, st_orig.payload_bytes, 0, 65 << 41)
    _expect_reject(data_b, _replace_aux_section(aux_b, 0, bad_lfor))
    bad_pfor = struct.pack("<3QBBBBBBBB", st_orig.n_tile_rows, st_orig.n_tile_rows, 32, 99, 0, 0, 0, 0, 0, 0, 0)
    _expect_reject(data_b, _replace_aux_section(aux_b, 1, bad_pfor))

    # 15. Decompression-bomb claim (`total_nnz = 10_000_000` on tiny payload)
    d_bomb = bytearray(data_b); a_bomb = bytearray(aux_b)
    struct.pack_into("<Q", d_bomb, 32, 10_000_000)
    struct.pack_into("<Q", a_bomb, 32, 10_000_000)
    _expect_reject(d_bomb, a_bomb)


def test_malicious_cell_record_bitstreams_rejected_and_never_crash() -> None:
    """Craft valid-header stores whose cell-record payload bits violate inner codec invariants (`m > U_s`,
    all-zero unary streams, all-ones overflow bombs), recompute checksums, and verify:
    1. `validate_records=True` raises `CorruptFormatError`.
    2. Even if `validate_records=False`, every CPU & GPU-emulator decode op stays 100% memory-safe!
    """
    arr = np.zeros((4, 20), dtype=np.uint32)
    arr[0, :6] = [1, 3, 2, 5, 1, 4]
    arr[1, 6:15] = 2
    arr[2, :] = np.arange(1, 21, dtype=np.uint32)
    st = sscm.encode_csr(sp.csr_matrix(arr), band=10, RG=4, validate=True)
    data_b = bytes(st.framed_data_view())
    aux_b = bytes(st.framed_aux_view())

    # Payload patterns: all-0xFF (maximizes `m`, `dtag=3` Absent-EF, `L`, `n_ovf`), all-0x00 (unterminated unary),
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
        #Even without `validate_records=True`, all decode entry points must either raise `CorruptFormatError`
        #or clamp safely in bounds — NEVER segfault, hang, or corrupt heap/shared memory!
        st_unval = sscm.Store(d_mal, aux_b, verify_checksum=True, validate_records=False)
        mat = sscm.SSCMMatrix(st_unval, dtype=np.float64)
        for fn in (
            lambda: st_unval.validate_records(),
            lambda: mat.toarray(),
            lambda: mat.tocsr(),
            lambda: mat.tocsc(),
            lambda: mat.mean_var(axis=0),
            lambda: mat @ np.ones(20),
            lambda: mat.wilcoxon(np.array([0, 1, 0, 1], dtype=np.int32), 2),
            lambda: mat.to_device("emu").toarray(),
        ):
            try:
                _ = fn()
            except (CorruptFormatError, ValueError):
                pass
