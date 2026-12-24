#!/usr/bin/env python3
"""One-time generator for the frozen SSCM v1.0 wire-compatibility corpus (`verify/corpus_v1_0/`).

Generates 24 canonical positive `(data, aux, optional svec)` binary `.sscm_pair` fixtures and
8 negative adversarial/corrupt `.sscm_pair` fixtures (with recomputed valid xxHash64 checksums
where structural invariants are targeted), plus `manifest.json`.

Binary `.sscm_pair` container layout (little-endian):
  0..8   : magic `b"SSCMPAIR"`
  8..16  : uint64 `data_len`
  16..24 : uint64 `aux_len`
  24..32 : uint64 `svec_len` (0 if no SSCMSV01 blob)
  32..   : `data_bytes` || `aux_bytes` || `svec_bytes`
"""

from __future__ import annotations

import hashlib
import json
from pathlib import Path
import struct
import sys

import numpy as np
import scipy.sparse as sp

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "tests" / "conformance"))

import ref_decoder  # noqa: E402
import sscm  # noqa: E402
from sscm._lib import M  # noqa: E402
from sscm._transforms import DictVec  # noqa: E402

PAIR_MAGIC = b"SSCMPAIR"
OUT_DIR = Path(__file__).resolve().parent


def _sha256(b: bytes | memoryview) -> str:
    return hashlib.sha256(b).hexdigest()


def _rehash_stream(buf: bytes | bytearray) -> bytes:
    out = bytearray(buf)
    pay = bytes(out[64:])
    struct.pack_into("<Q", out, 40, len(pay))
    struct.pack_into("<Q", out, 48, ref_decoder.xxh64_ref(pay, seed=0))
    hdr_prefix = bytes(out[:56])
    struct.pack_into("<Q", out, 56, ref_decoder.xxh64_ref(hdr_prefix, seed=0))
    return bytes(out)


def _strip_aux_provenance(aux_bytes: bytes) -> bytes:
    sec_len = list(struct.unpack_from("<7Q", aux_bytes, 464))
    if sec_len[6] == 0:
        return aux_bytes
    s05_end = 536 + sum(sec_len[:6])
    trimmed = bytearray(aux_bytes[:s05_end])
    sec_len[6] = 0
    struct.pack_into("<7Q", trimmed, 464, *sec_len)
    return _rehash_stream(trimmed)


def _canonical_csr_digest(csr: sp.spmatrix | sp.sparray) -> str:
    c = sp.csr_matrix(csr, copy=True)
    c.sum_duplicates()
    c.eliminate_zeros()
    c.sort_indices()
    h = hashlib.sha256()
    h.update(struct.pack("<qqq", int(c.shape[0]), int(c.shape[1]), int(c.nnz)))
    h.update(np.asarray(c.indptr, dtype="<i8").tobytes())
    h.update(np.asarray(c.indices, dtype="<i4").tobytes())
    h.update(np.asarray(c.data, dtype="<u4").tobytes())
    return h.hexdigest()


def _write_pair(name: str, data_b: bytes, aux_b: bytes, svec_b: bytes = b"") -> Path:
    p = OUT_DIR / f"{name}.sscm_pair"
    hdr = struct.pack("<8sQQQ", PAIR_MAGIC, len(data_b), len(aux_b), len(svec_b))
    p.write_bytes(hdr + data_b + aux_b + svec_b)
    return p


def build_corpus() -> dict:
    rng = np.random.default_rng(20260101)
    positive_specs: list[tuple[str, str, sscm.Store, bytes, np.ndarray | None]] = []

    # 1. Empty 0x0
    st01 = sscm.Store.from_csr(sp.csr_matrix((0, 0), dtype=np.uint32), validate=True)
    positive_specs.append(("pos_01_empty_0x0", "Empty 0x0 matrix", st01, b"", None))

    # 2. Non-empty shape, zero nonzeros
    st02 = sscm.Store.from_csr(sp.csr_matrix((17, 31), dtype=np.uint32), validate=True)
    positive_specs.append(("pos_02_zero_nnz_17x31", "Zero-nnz 17x31 matrix", st02, b"", None))

    # 3. Single entry UINT32_MAX
    a03 = np.array([[0xFFFFFFFF]], dtype=np.uint32)
    positive_specs.append(("pos_03_single_u32max", "1x1 UINT32_MAX entry", sscm.Store.from_dense(a03, validate=True), b"", None))

    # 4. 64 grid columns (exercises bit 63 of 64-bit tile_mask)
    a04 = rng.integers(0, 5, size=(6, 128), dtype=np.uint32)
    a04[0, :] = np.arange(1, 129, dtype=np.uint32)
    csr04 = sp.csr_matrix(a04)
    cuts04 = np.arange(0, 129, 2, dtype=np.int32)
    wm04, wl04 = sscm._plan.compute_widths(cuts04, 128, 128, 128 * 127)
    id04 = np.arange(128, dtype=np.int32)
    lay04 = sscm._plan.Layout(
        n_rows=6,
        n_cols=128,
        col_cuts=cuts04,
        src_of_stored=id04,
        stored_of_src=id04,
        max_value=128,
        wm=wm04,
        wl=wl04,
        col_nnz_exact=True,
    )
    rlen04 = np.zeros(6, dtype=np.uint32)
    rnnz04 = np.zeros(6, dtype=np.uint32)
    rtot04 = np.zeros(6, dtype=np.uint64)
    pay04, st_stats04 = M.encode_csr_payload(
        lay04.c_tuple(),
        id04,
        id04,
        6,
        np.asarray(csr04.indptr, dtype=np.int32),
        False,
        np.asarray(csr04.indices, dtype=np.int32),
        False,
        np.asarray(csr04.data, dtype=np.uint32),
        M.IN_U32,
        None,
        1,
        rlen04,
        rnnz04,
        rtot04,
        True,
    )
    nnz04 = int(rnnz04.sum())
    prov04 = sscm._plan.build_provenance_bytes(
        origin="corpus_v1_0", planner="fixed_64", preset="balanced", lay=lay04, enc_stats=st_stats04
    )
    fd04 = M.frame_data_chunks(lay04.c_tuple(), id04, id04, 6, nnz04, (pay04,))
    cnnz04 = np.asarray((a04 > 0).sum(axis=0), dtype=np.uint64)
    ax04 = M.build_aux(lay04.c_tuple(), id04, id04, 6, nnz04, rlen04, rnnz04, rtot04, cnnz04, None, prov04)
    st04 = sscm.Store(fd04, ax04, verify_checksum=True, validate=True)
    assert st04.grid_cols == 64
    positive_specs.append(("pos_04_grid_cols_64", "64 grid columns exercising upper tile_mask bits", st04, b"", None))

    # 5..7. Codec presets: compact, balanced, fast
    p_skew = np.clip((np.arange(1, 97) / 8.0 + 1.0) ** -0.85, 0.05, 0.92)
    a_preset = np.where(rng.random((40, 96)) < p_skew[None, :], 1 + rng.poisson(2.2, size=(40, 96)), 0).astype(np.uint32)
    for idx_p, preset in enumerate(("compact", "balanced", "fast"), start=5):
        st_p = sscm.Store.from_dense(a_preset, codec_preset=preset, cut_step=16, validate=True)
        positive_specs.append((f"pos_0{idx_p}_preset_{preset}", f"Codec preset {preset!r}", st_p, b"", None))

    # 8. Explicit row_order permutation
    ro08 = rng.permutation(35).astype(np.int64)
    a08 = np.where(rng.random((35, 40)) < 0.22, rng.integers(1, 30, size=(35, 40)), 0).astype(np.uint32)
    st08 = sscm.Store.from_dense(a08, row_order=ro08, cut_step=16, validate=True)
    assert st08.has_row_order is True
    positive_specs.append(("pos_08_row_order", "Explicit physical row_order permutation", st08, b"", None))

    # 9..11. Multi-row tiles with unaligned tail rows (tile_height = 2, 8, 64)
    for name_th, nr_th, nc_th, th in (
        ("pos_09_th2_tail", 19, 32, 2),
        ("pos_10_th8_tail", 29, 48, 8),
        ("pos_11_th64_tail", 70, 24, 64),
    ):
        a_th = np.where(rng.random((nr_th, nc_th)) < 0.25, rng.integers(1, 18, size=(nr_th, nc_th)), 0).astype(np.uint32)
        st_th = sscm.Store.from_dense(a_th, tile_height=th, cut_step=16, validate=True)
        assert st_th.tile_height == th
        positive_specs.append((name_th, f"Multi-row tiles tile_height={th} with unaligned tail N={nr_th}", st_th, b"", None))

    # 12. Bitmap-64 without checkpoints (U = 256 <= 1024, m ~ 95 > 64)
    a12 = np.where(rng.random((6, 256)) < 0.38, 1, 0).astype(np.uint32)
    st12 = sscm.Store.from_dense(a12, max_grid_cols=1, codec_preset="fast", validate=True)
    positive_specs.append(("pos_12_bitmap64_no_cp", "Bitmap-64 without checkpoints (U=256, m>64)", st12, b"", None))

    # 13. Bitmap-64 WITH checkpoints (U = 1152 > 1024, m ~ 420 > 64)
    a13 = np.where(rng.random((3, 1152)) < 0.38, 1, 0).astype(np.uint32)
    st13 = sscm.Store.from_dense(a13, max_grid_cols=1, codec_preset="fast", validate=True)
    positive_specs.append(("pos_13_bitmap64_with_cp", "Bitmap-64 with 64-item checkpoints (U=1152 > 1024, m>64)", st13, b"", None))

    # 14. Present SEF-64 with >64 checkpoints and max_hq == 0 case
    a14 = np.zeros((4, 600), dtype=np.uint32)
    a14[0, ::4] = 2  # m = 150 > 64, 2*m <= 600 -> SEF-64 with checkpoints
    a14[1, :290] = 1  # Z = 310, k = 290, l = 0 or 1
    a14[2, :10] = 3
    st14 = sscm.Store.from_dense(a14, max_grid_cols=1, codec_preset="compact", validate=True)
    positive_specs.append(("pos_14_sef64_checkpoints", "Present SEF-64 crossing 64-item checkpoints", st14, b"", None))

    # 15. Absent SEF-64: m == U (0 bits), z <= 64, and z > 64 & m > 64 dual checkpoints
    a15 = np.ones((4, 220), dtype=np.uint32)
    a15[1, ::10] = 0  # z = 22 <= 64
    a15[2, ::3] = 0   # z = 74 > 64, m = 146 > 64 -> dual present & absent checkpoints!
    a15[3, :] = 0
    st15 = sscm.Store.from_dense(a15, max_grid_cols=1, codec_preset="compact", validate=True)
    positive_specs.append(("pos_15_absef64_dual_cp", "Absent SEF-64 m==U, z<=64, and dual z>64 & m>64 checkpoints", st15, b"", None))

    # 16. Value engine: all_ones + SSCMSV01 CONST scale vector (mode == 0)
    a16 = np.where(rng.random((512, 16)) < 0.15, 1, 0).astype(np.uint32)
    svec16_vals = np.full(512, 0.5, dtype=np.float64)
    dv16 = DictVec(np.frombuffer(M.encode_dict_f64(svec16_vals, 1), dtype=np.uint8))
    assert dv16._mode == 0
    positive_specs.append(("pos_16_val_all_ones", "All-ones value blocks + SSCMSV01 CONST vector", sscm.Store.from_dense(a16, validate=True), bytes(dv16.blob), svec16_vals))

    # 17. Value engine: plane widths k in {0, 6, 7 (extended header), 15, 22}
    a17 = np.zeros((5, 48), dtype=np.uint32)
    a17[0, :20] = rng.integers(1, 4, size=20, dtype=np.uint32)           # k ~ 0..1
    a17[1, :24] = rng.integers(1, 120, size=24, dtype=np.uint32)         # k ~ 6
    a17[2, :24] = rng.integers(1, 400, size=24, dtype=np.uint32)         # k = 7..8 (k_hdr == 7!)
    a17[3, :24] = rng.integers(1, 60_000, size=24, dtype=np.uint32)      # k ~ 15
    a17[4, :24] = rng.integers(1, 8_000_000, size=24, dtype=np.uint32)   # k = 22
    positive_specs.append(("pos_17_val_planes_k0_to_22", "Value planes k in {0, 6, 7, 15, 22}", sscm.Store.from_dense(a17, max_grid_cols=1, validate=True), b"", None))

    # 18. Value engine: Q2 unary quotient with >64 checkpoints (`q2chk`)
    a18 = np.zeros((3, 180), dtype=np.uint32)
    a18[0, :145] = rng.choice([1, 2, 3, 4], size=145, p=[0.4, 0.3, 0.2, 0.1]).astype(np.uint32)
    a18[1, :135] = rng.choice([1, 5, 9, 13], size=135, p=[0.45, 0.25, 0.2, 0.1]).astype(np.uint32)
    positive_specs.append(("pos_18_val_q2_checkpoints", "Value Q2 unary plane with 64-item q2chk", sscm.Store.from_dense(a18, max_grid_cols=1, validate=True), b"", None))

    # 19. Value engine: ovf_mode 0 (sparse index list) & ovf_mode 1 (mask + ovf_chk + val_w=32)
    a19 = np.zeros((3, 160), dtype=np.uint32)
    a19[0, :140] = 1
    a19[0, [5, 71, 133]] = 0xFFFFFFFF  # rare 32-bit outliers -> ovf_mode == 0, val_w == 32
    a19[1, :140] = 2
    a19[1, 10:115:2] = 0x7FFFFFFF      # frequent 32-bit outliers across >64 items -> ovf_mode == 1 + ovf_chk
    positive_specs.append(("pos_19_val_ovf0_and_ovf1_cp", "Overflow mode 0 and mode 1 with 32-bit residuals and ovf_chk", sscm.Store.from_dense(a19, max_grid_cols=1, validate=True), b"", None))

    # 20. SSCMAUX multi-block LFOR-64, PFOR-64 (CONST/U24/U64/exceptions), and SOS SEF64_DEAD_PACKED
    a20 = np.zeros((135, 80), dtype=np.uint32)
    active_cols = np.arange(0, 80, 2)  # 40 dead columns interleaved -> SEF64_DEAD_PACKED
    a20[:, active_cols] = np.where(rng.random((135, 40)) < 0.18, rng.integers(1, 25, size=(135, 40)), 0).astype(np.uint32)
    a20[67, active_cols[0]] = 0x40000000  # forces large grid_row_excess outlier in PFOR-64!
    positive_specs.append(("pos_20_aux_multiblock_dead_cols", "Multi-block LFOR/PFOR outliers and SOS SEF64_DEAD_PACKED", sscm.Store.from_dense(a20, cut_step=16, validate=True), b"", None))

    # 21. SSCMAUX SOS RAW_I32 (n_cols <= 64) AND Section 6 provenance omitted (sec_len[6] == 0)
    a21 = np.where(rng.random((12, 24)) < 0.35, rng.integers(1, 10, size=(12, 24)), 0).astype(np.uint32)
    st21_raw = sscm.Store.from_dense(a21, validate=True)
    aux21_no_prov = _strip_aux_provenance(bytes(st21_raw.framed_aux_view()))
    st21 = sscm.Store(bytes(st21_raw.framed_data_view()), aux21_no_prov, verify_checksum=True, validate=True)
    assert st21.provenance is None
    positive_specs.append(("pos_21_sos_raw_i32_no_prov", "SOS RAW_I32 (n_cols<=64) with sec_len[6]==0 (no provenance)", st21, b"", None))

    # 22. SSCMSV01 FIXED scale vector (mode == 1)
    a22 = np.where(rng.random((512, 8)) < 0.25, rng.integers(1, 8, size=(512, 8)), 0).astype(np.uint32)
    st22 = sscm.Store.from_dense(a22, validate=True)
    svec22_vals = np.ascontiguousarray(np.array([0.25, 0.5, 1.0, 2.0], dtype=np.float64)[np.arange(512) % 4])
    sb22 = M.encode_dict_f64(svec22_vals, 1)
    assert sb22 is not None
    dv22 = DictVec(np.frombuffer(sb22, dtype=np.uint8))
    assert dv22._mode == 1
    positive_specs.append(("pos_22_svec_fixed", "Store paired with SSCMSV01 FIXED scale vector", st22, bytes(dv22.blob), svec22_vals))

    # 23. SSCMSV01 DAC2 scale vector crossing 4-word superblocks (mode == 2)
    a23 = np.where(rng.random((1024, 6)) < 0.20, rng.integers(1, 6, size=(1024, 6)), 0).astype(np.uint32)
    st23 = sscm.Store.from_dense(a23, validate=True)
    pal23 = np.linspace(0.125, 4.0, 32, dtype=np.float64)
    idx23 = np.zeros(1024, dtype=np.int64)
    idx23[::16] = np.arange(64) % 32
    svec23_vals = np.ascontiguousarray(pal23[idx23], dtype=np.float64)
    sb23 = M.encode_dict_f64(svec23_vals, 1)
    assert sb23 is not None
    dv23 = DictVec(np.frombuffer(sb23, dtype=np.uint8))
    assert dv23._mode == 2
    positive_specs.append(("pos_23_svec_dac2", "Store paired with SSCMSV01 DAC2 superblock scale vector", st23, bytes(dv23.blob), svec23_vals))

    # 24. SSCMSV01 DAC3 scale vector with >400 palette values including -0.0 (mode == 3)
    a24 = np.where(rng.random((4096, 4)) < 0.15, rng.integers(1, 5, size=(4096, 4)), 0).astype(np.uint32)
    st24 = sscm.Store.from_dense(a24, validate=True)
    pal24 = np.concatenate([np.array([-0.0, 1.0]), np.linspace(2.0, 500.0, 400)]).astype(np.float64)
    idx24 = np.ones(4096, dtype=np.int64)
    idx24[:1200] = 2 + (np.arange(1200) % 12)
    idx24[1200:1602] = np.arange(402)
    svec24_vals = np.ascontiguousarray(pal24[idx24], dtype=np.float64)
    sb24 = M.encode_dict_f64(svec24_vals, 1)
    assert sb24 is not None
    dv24 = DictVec(np.frombuffer(sb24, dtype=np.uint8))
    assert dv24._mode == 3
    positive_specs.append(("pos_24_svec_dac3", "Store paired with SSCMSV01 DAC3 scale vector (incl. -0.0)", st24, bytes(dv24.blob), svec24_vals))

    manifest_pos = []
    for name, desc, st, svec_b, svec_vals in positive_specs:
        d_b = bytes(st.framed_data_view())
        a_b = bytes(st.framed_aux_view())
        ref = ref_decoder.decode_store(d_b, a_b)
        X_u32 = sscm.SSCMMatrix(st, dtype=np.uint32)
        np.testing.assert_array_equal(X_u32.toarray(), ref.csr.toarray())
        _write_pair(name, d_b, a_b, svec_b)
        entry = {
            "name": name,
            "description": desc,
            "shape": [int(st.n_rows), int(st.n_cols)],
            "nnz": int(st.nnz),
            "grid_cols": int(st.grid_cols),
            "tile_height": int(st.tile_height),
            "has_row_order": bool(st.has_row_order),
            "col_nnz_exact": bool(st.col_nnz_exact),
            "has_provenance": st.provenance is not None,
            "data_bytes": len(d_b),
            "aux_bytes": len(a_b),
            "svec_bytes": len(svec_b),
            "data_sha256": _sha256(d_b),
            "aux_sha256": _sha256(a_b),
            "canonical_csr_sha256": _canonical_csr_digest(ref.csr),
            "dense_u32_sha256": _sha256(np.ascontiguousarray(ref.csr.toarray(), dtype="<u4").tobytes()),
        }
        if svec_b and svec_vals is not None:
            entry["svec_sha256"] = _sha256(svec_b)
            entry["svec_f64_sha256"] = _sha256(np.ascontiguousarray(svec_vals, dtype="<f8").tobytes())
        manifest_pos.append(entry)

    # ------------------------------------------------------------------
    # 8 Negative Corrupt / Version-Mismatch Fixtures
    # ------------------------------------------------------------------
    base_arr = np.array([[5, 0], [7, 9], [0, 0], [0, 0]], dtype=np.uint32)
    base_st = sscm.Store.from_dense(base_arr, tile_height=2, validate=True)
    base_d = bytes(base_st.framed_data_view())
    base_a = bytes(base_st.framed_aux_view())

    neg_specs: list[tuple[str, str, str, bytes, bytes]] = []

    # neg_01: Bad payload checksum (not rehashed)
    d_bad_crc = bytearray(base_d)
    d_bad_crc[-1] ^= 0xFF
    neg_specs.append(("neg_01_bad_checksum", "Corrupted payload byte failing xxHash64", "CorruptFormatError", bytes(d_bad_crc), base_a))

    # neg_02: Unsupported future minor version 1.1 (rehashed)
    d_v11 = bytearray(base_d)
    a_v11 = bytearray(base_a)
    struct.pack_into("<HH", d_v11, 8, 1, 1)
    struct.pack_into("<HH", a_v11, 8, 1, 1)
    neg_specs.append(("neg_02_future_version_1_1", "Future format version 1.1", "UnsupportedVersionError", _rehash_stream(d_v11), _rehash_stream(a_v11)))

    # neg_03: Non-zero reserved0 byte in header (rehashed)
    d_rsv = bytearray(base_d)
    d_rsv[14] = 1
    neg_specs.append(("neg_03_nonzero_reserved0", "Non-zero header reserved0 byte", "CorruptFormatError", _rehash_stream(d_rsv), base_a))

    # neg_04: Dimension mismatch between SSCMDAT and SSCMAUX (rehashed)
    d_dim = bytearray(base_d)
    struct.pack_into("<Q", d_dim, 16, 99)
    neg_specs.append(("neg_04_dim_mismatch", "n_rows mismatch between SSCMDAT and SSCMAUX", "CorruptFormatError", _rehash_stream(d_dim), base_a))

    # neg_05: Malformed Section 6 provenance over-padding (>= 8 trailing NUL bytes, rehashed)
    sec_l = list(struct.unpack_from("<7Q", base_a, 464))
    s05_end = 536 + sum(sec_l[:6])
    bad_sec6 = b"{}" + b"\x00" * 14
    a_sec6 = bytearray(base_a[:s05_end] + bad_sec6)
    sec_l[6] = len(bad_sec6)
    struct.pack_into("<7Q", a_sec6, 464, *sec_l)
    neg_specs.append(("neg_05_overpadded_provenance", "SSCMAUX Section 6 with >=8 trailing NUL bytes", "CorruptFormatError", base_d, _rehash_stream(a_sec6)))

    # neg_06: Non-bijective row_order (all zeros PFOR-64 CONST, rehashed)
    st_ro_src = sscm.Store.from_dense(base_arr, row_order=np.array([3, 1, 2, 0], dtype=np.int64), validate=True)
    d_ro = bytes(st_ro_src.framed_data_view())
    a_ro_orig = bytes(st_ro_src.framed_aux_view())
    sl_ro = list(struct.unpack_from("<7Q", a_ro_orig, 464))
    starts_ro = [536]
    for ln in sl_ro:
        starts_ro.append(starts_ro[-1] + int(ln))
    bad_ro_pfor = struct.pack("<3QBBBBBBBB", 4, 4, 0, 0, 0, 0, 0, 0, 0, 0, 0)
    a_bad_ro = bytearray(a_ro_orig[: starts_ro[5]] + bad_ro_pfor + a_ro_orig[starts_ro[6] :])
    sl_ro[5] = len(bad_ro_pfor)
    struct.pack_into("<7Q", a_bad_ro, 464, *sl_ro)
    neg_specs.append(("neg_06_nonbijective_row_order", "Non-bijective row_order section", "CorruptFormatError", d_ro, _rehash_stream(a_bad_ro)))

    # neg_07: Corrupt grid-row bitstream payload (all 0xFF bytes, rehashed)
    d_ff = _rehash_stream(base_d[:64] + b"\xff" * (len(base_d) - 64))
    neg_specs.append(("neg_07_corrupt_record_bits", "All-0xFF record payload violating tile invariants", "CorruptFormatError", d_ff, base_a))

    # neg_08: Swapped per-column col_nnz_st ([1, 2] vs decoded [2, 1]) when col_nnz_exact == True (rehashed!)
    lay_b = base_st.layout
    Np_b = base_st.grid_rows
    rbo_b = np.empty(Np_b + 1, dtype=np.uint64)
    gr_nnz_b = np.empty(Np_b, dtype=np.uint32)
    gr_sum_b = np.empty(Np_b, dtype=np.uint64)
    cnnz_src_b = np.empty(base_st.n_cols, dtype=np.uint64)
    base_st.core.fill_metadata(rbo_b, gr_nnz_b, gr_sum_b, cnnz_src_b, None, None, None, None)
    rlen_b = (rbo_b[1:] - rbo_b[:-1]).astype(np.uint32)
    cnnz_swapped = cnnz_src_b[lay_b.src_of_stored][::-1].copy()
    a_swapped = bytes(
        M.build_aux(
            lay_b.c_tuple(),
            lay_b.src_of_stored,
            lay_b.stored_of_src,
            base_st.n_rows,
            base_st.nnz,
            rlen_b,
            gr_nnz_b,
            gr_sum_b,
            cnnz_swapped,
            None,
        )
    )
    neg_specs.append(("neg_08_swapped_col_nnz_exact", "Swapped per-column col_nnz_st with valid sum==total_nnz", "CorruptFormatError", base_d, a_swapped))

    manifest_neg = []
    for name, desc, err_kind, d_b, a_b in neg_specs:
        exp_exc = sscm.UnsupportedVersionError if err_kind == "UnsupportedVersionError" else sscm.CorruptFormatError
        try:
            sscm.Store(d_b, a_b, verify_checksum=True, validate=True)
        except exp_exc:
            pass
        else:
            raise AssertionError(f"Negative fixture {name} unexpectedly passed Store(..., validate=True)")
        _write_pair(name, d_b, a_b)
        manifest_neg.append(
            {
                "name": name,
                "description": desc,
                "expected_error": err_kind,
                "data_bytes": len(d_b),
                "aux_bytes": len(a_b),
                "data_sha256": _sha256(d_b),
                "aux_sha256": _sha256(a_b),
            }
        )

    manifest = {
        "format_version": "1.0",
        "pair_magic": "SSCMPAIR",
        "n_positive": len(manifest_pos),
        "n_negative": len(manifest_neg),
        "positive": manifest_pos,
        "negative": manifest_neg,
    }
    (OUT_DIR / "manifest.json").write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")
    return manifest


if __name__ == "__main__":
    m = build_corpus()
    tot_bytes = sum(p.stat().st_size for p in OUT_DIR.glob("*.sscm_pair"))
    print(f"Generated {m['n_positive']} positive + {m['n_negative']} negative v1.0 fixtures ({tot_bytes:,} bytes total).")
