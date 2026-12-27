"""Phase 1 Verification Suite: Independent Mathematical Contracts & Frozen v1.0 Wire Corpus.

Verifies the four canonical mathematical properties (`VERIFICATION_PLAN.md` §1.1):
  1. Representation Correctness (`Decode(Encode(X)) == Canonicalize(X)`, `TokenBatch` f32 contract, `wl[s]` bounds)
  2. Random-Access Correctness (`Lookup(S, i, j) == Decode(S)[i, j]`)
  3. View & Layout-Transcode Correctness (`Decode(View(S, R, C, phi)) == Phi(Decode(S))[R, C]`, `DeviceStore` B->1)
  4. Compressed Computation & Independent 100-bit `mpmath` Numerical Accuracy
plus bit-exact conformance against the frozen `verify/corpus_v1_0/` wire corpus across CPU, `ref_decoder`,
GPU `Warp32` (`emu`), and GPU `Wave64` (`emu64`).
"""

from __future__ import annotations

import hashlib
import json
import math
from pathlib import Path
import struct
import sys

from hypothesis import given, settings, strategies as stg
import mpmath as mp
import numpy as np
import pytest
import scipy.sparse as sp

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT / "tests" / "conformance") not in sys.path:
    sys.path.insert(0, str(ROOT / "tests" / "conformance"))

import ref_decoder  # noqa: E402
import sscm  # noqa: E402
from sscm._lib import M  # noqa: E402
from sscm._plan import Layout, compute_widths  # noqa: E402
from sscm._transforms import DictVec  # noqa: E402

CORPUS_DIR = ROOT / "verify" / "corpus_v1_0"


def _read_pair(path: Path) -> tuple[bytes, bytes, bytes]:
    blob = path.read_bytes()
    magic, d_len, a_len, s_len = struct.unpack_from("<8sQQQ", blob, 0)
    assert magic == b"SSCMPAIR"
    o1 = 32 + d_len
    o2 = o1 + a_len
    o3 = o2 + s_len
    assert o3 == len(blob)
    return blob[32:o1], blob[o1:o2], blob[o2:o3]


def _canonical_csr_sha256(csr: sp.spmatrix | sp.sparray) -> str:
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


def test_frozen_v1_0_wire_corpus_cpu_ref_warp32_and_wave64() -> None:
    """Verify all 24 frozen positive and 8 negative `v1.0` fixtures across CPU, `ref_decoder`, `Warp32`, & `Wave64`."""
    manifest = json.loads((CORPUS_DIR / "manifest.json").read_text(encoding="utf-8"))
    assert manifest["n_positive"] == 24
    assert manifest["n_negative"] == 8

    for item in manifest["positive"]:
        d_b, a_b, s_b = _read_pair(CORPUS_DIR / f"{item['name']}.sscm_pair")
        assert hashlib.sha256(d_b).hexdigest() == item["data_sha256"]
        assert hashlib.sha256(a_b).hexdigest() == item["aux_sha256"]

        ref = ref_decoder.decode_store(d_b, a_b)
        st = sscm.Store(d_b, a_b, verify_checksum=True, validate=True)
        assert list(st.shape) == item["shape"]
        assert st.nnz == item["nnz"]
        assert (st.provenance is not None) is item["has_provenance"]
        if item["has_provenance"]:
            assert st.provenance == ref.provenance

        X_u32 = sscm.SSCMMatrix(st)
        assert X_u32.dtype == np.uint32
        dense_cpu = X_u32.toarray()
        assert dense_cpu.dtype == np.uint32
        assert hashlib.sha256(dense_cpu.astype("<u4", copy=False).tobytes()).hexdigest() == item["dense_u32_sha256"]
        assert _canonical_csr_sha256(X_u32.tocsr()) == item["canonical_csr_sha256"]
        assert _canonical_csr_sha256(X_u32.tocsc().tocsr()) == item["canonical_csr_sha256"]

        # Direct live array comparison against independent `ref_decoder` (`toarray`, sorted `tocsr`, sorted `tocsc`)
        np.testing.assert_array_equal(dense_cpu, ref.csr.toarray().astype(np.uint32), err_msg=item["name"])
        for got_sp, exp_sp in ((X_u32.tocsr(), ref.csr.tocsr()), (X_u32.tocsc(), ref.csr.tocsc())):
            exp_sp.sort_indices()
            np.testing.assert_array_equal(got_sp.indptr, exp_sp.indptr, err_msg=f"{item['name']} indptr")
            np.testing.assert_array_equal(got_sp.indices, exp_sp.indices, err_msg=f"{item['name']} indices")
            np.testing.assert_array_equal(got_sp.data, exp_sp.data.astype(np.uint32), err_msg=f"{item['name']} data")

        # GPU Warp32 & Wave64 lossless float64 / uint32 recovery (exact up to 2^53, covering full uint32!)
        X_f64 = sscm.SSCMMatrix(st, dtype=np.float64)
        gpu_rows = (
            None
            if st.n_rows <= 160
            else np.unique(
                np.clip(
                    np.concatenate([np.arange(0, 68), np.linspace(68, st.n_rows - 1, 28, dtype=np.int64)]),
                    0,
                    st.n_rows - 1,
                )
            )
        )
        exp_gpu_u32 = dense_cpu if gpu_rows is None else dense_cpu[gpu_rows]
        for gpu_dev in ("emu", "emu64"):
            d_mat = X_f64.to(gpu_dev)
            gpu_dense = d_mat.backend.to_numpy(d_mat.read_dense(rows=gpu_rows, dtype=np.float64))
            np.testing.assert_array_equal(gpu_dense, exp_gpu_u32.astype(np.float64))
            ip_d, idx_d, dat_d = d_mat.read_csr(rows=gpu_rows, dtype=np.float64, sort_indices=True)
            gpu_csr = sp.csr_matrix(
                (
                    d_mat.backend.to_numpy(dat_d).astype(np.uint32),
                    d_mat.backend.to_numpy(idx_d),
                    d_mat.backend.to_numpy(ip_d),
                ),
                shape=exp_gpu_u32.shape,
            )
            np.testing.assert_array_equal(gpu_csr.toarray(), exp_gpu_u32)

        # Verify SSCMSV01 scale vector fixture if present (injecting DictVec directly into TransformPipeline!)
        if s_b:
            assert hashlib.sha256(s_b).hexdigest() == item["svec_sha256"]
            dv = DictVec(np.frombuffer(s_b, dtype=np.uint8))
            unpacked = np.ascontiguousarray(dv.to_numpy(), dtype="<f8")
            assert hashlib.sha256(unpacked.tobytes()).hexdigest() == item["svec_f64_sha256"]
            pipe_dv = sscm._transforms.TransformPipeline((), dv, None, None, np.dtype("float64"))
            X_scaled = sscm.SSCMMatrix._from_parts(st, pipe_dv)
            exp_scaled = np.where(dense_cpu > 0, dense_cpu.astype(np.float64) * unpacked[:, None], 0.0)
            np.testing.assert_array_equal(X_scaled.toarray(), exp_scaled)
            exp_gpu_scaled = exp_scaled if gpu_rows is None else exp_scaled[gpu_rows]
            for gpu_dev in ("emu", "emu64"):
                dm_s = X_scaled.to(gpu_dev)
                np.testing.assert_array_equal(
                    dm_s.backend.to_numpy(dm_s.read_dense(rows=gpu_rows, dtype=np.float64)), exp_gpu_scaled
                )

    for neg in manifest["negative"]:
        d_b, a_b, _ = _read_pair(CORPUS_DIR / f"{neg['name']}.sscm_pair")
        assert hashlib.sha256(d_b).hexdigest() == neg["data_sha256"]
        assert hashlib.sha256(a_b).hexdigest() == neg["aux_sha256"]
        exp_exc = (
            sscm.UnsupportedVersionError
            if neg["expected_error"] == "UnsupportedVersionError"
            else sscm.CorruptFormatError
        )
        with pytest.raises(exp_exc):
            sscm.Store(d_b, a_b, verify_checksum=True, validate=True)
        with pytest.raises((ref_decoder.UnsupportedVersionError, ref_decoder.CorruptFormatError)):
            ref_decoder.decode_store(d_b, a_b)


def test_property1_canonicalization_token_f32_contract_and_wl_overflow_guard() -> None:
    """Verify Property 1: duplicate merging, explicit zero stripping, >UINT32_MAX overflow error,
    `TokenBatch` IEEE-754 `float32` rounding/ordering/padding contract, and `wl[s]` bit-length overflow guard.
    """
    # 1. Canonicalization: unsorted duplicates summed, explicit zeros stripped, sum > UINT32_MAX rejected
    cols = np.array([3, 1, 3, 2, 0, 1], dtype=np.int32)
    vals = np.array([10, 0, 25, 0xFFFFFFFE, 7, 0], dtype=np.uint32)
    csr_dup = sp.csr_matrix((vals, cols, [0, 3, 5, 6]), shape=(3, 4), dtype=np.uint32)
    st = sscm.Store.from_csr(csr_dup, validate=True)
    assert st.nnz == 3
    expected = np.array([[0, 0, 0, 35], [7, 0, 0xFFFFFFFE, 0], [0, 0, 0, 0]], dtype=np.uint32)
    np.testing.assert_array_equal(sscm.SSCMMatrix(st).toarray(), expected, strict=True)

    # Duplicate sum exceeding UINT32_MAX (`0xFFFFFFFE + 5 > 0xFFFFFFFF`) must raise OverflowError (`SSCM_EOVERFLOW`)
    csr_ovf = sp.csr_matrix(
        (np.array([0xFFFFFFFE, 5], dtype=np.uint32), np.array([1, 1], dtype=np.int32), np.array([0, 2], dtype=np.int32)),
        shape=(1, 3),
    )
    with pytest.raises(OverflowError):
        sscm.Store.from_csr(csr_ovf)

    # 2. `TokenBatch` IEEE-754 `float32` rounding, `(val_f32 desc, col_id asc)` ordering, truncation, and padding
    tok_counts = np.array(
        [
            [16_777_216, 16_777_217, 0xFFFFFFFF, 0, 0],
            [5, 9, 9, 2, 9],
            [0, 0, 0, 0, 0],
        ],
        dtype=np.uint32,
    )
    X_tok = sscm.SSCMMatrix(sscm.Store.from_dense(tok_counts, validate=True), dtype=np.float32)
    exp_f32_row0 = tok_counts[0, :3].astype(np.float32)
    assert exp_f32_row0[0] == np.float32(16_777_216)
    assert exp_f32_row0[1] == np.float32(16_777_216)  # IEEE-754 binary32 round-to-nearest-even
    assert exp_f32_row0[2] == np.float32(4_294_967_296.0)

    # Direct C `pack_csr_tokens` with `rank_top=True` vs `rank_top=False`
    ip_c, idx_c, dat_c = X_tok.tocsr_arrays(indptr_int64=True)
    ids_top = np.empty((3, 2), dtype=np.int32)
    vals_top = np.empty((3, 2), dtype=np.float32)
    lens_top = np.empty(3, dtype=np.int32)
    M.pack_csr_tokens(3, 2, ip_c, idx_c, dat_c, ids_top, vals_top, lens_top, True)
    np.testing.assert_array_equal(lens_top, [2, 2, 0])
    # Row 0 (raw_len=3 > width=2) ranked desc: 4294967296.0 (col 2), then tied 16777216.0 picks col 0 (< col 1)!
    np.testing.assert_array_equal(ids_top[0], [2, 0])
    np.testing.assert_array_equal(vals_top[0], [exp_f32_row0[2], exp_f32_row0[0]])
    # Row 1 (raw_len=5 > width=2) has three tied 9.0 entries at cols (1, 2, 4) -> top-2 picks cols [1, 2]!
    np.testing.assert_array_equal(ids_top[1], [1, 2])
    np.testing.assert_array_equal(vals_top[1], [9.0, 9.0])
    # Row 2 empty -> padded with (-1, 0.0f)
    np.testing.assert_array_equal(ids_top[2], [-1, -1])
    np.testing.assert_array_equal(vals_top[2], [0.0, 0.0])

    # `rank_top=False` truncates in ascending column order instead of value order
    ids_pre = np.empty((3, 2), dtype=np.int32)
    vals_pre = np.empty((3, 2), dtype=np.float32)
    lens_pre = np.empty(3, dtype=np.int32)
    M.pack_csr_tokens(3, 2, ip_c, idx_c, dat_c, ids_pre, vals_pre, lens_pre, False)
    np.testing.assert_array_equal(ids_pre[0], [0, 1])
    np.testing.assert_array_equal(vals_pre[0], [exp_f32_row0[0], exp_f32_row0[1]])
    np.testing.assert_array_equal(ids_pre[1], [0, 1])
    np.testing.assert_array_equal(vals_pre[1], [5.0, 9.0])

    # GPU `read_tokens` (`Warp32` & `Wave64`) matches exact `float32` value rounding & `(-1, 0.0f)` padding
    for gpu_dev in ("emu", "emu64"):
        d_tok = X_tok.to(gpu_dev)
        tb = d_tok.read_tokens(max_tokens=4)
        g_ids = d_tok.backend.to_numpy(tb.col_ids)
        g_vals = d_tok.backend.to_numpy(tb.values)
        g_lens = d_tok.backend.to_numpy(tb.lengths)
        np.testing.assert_array_equal(g_lens, [3, 4, 0])
        ord0 = np.argsort(g_ids[0, :3])
        np.testing.assert_array_equal(g_ids[0, :3][ord0], [0, 1, 2])
        np.testing.assert_array_equal(g_vals[0, :3][ord0], exp_f32_row0)
        assert g_ids[0, 3] == -1 and g_vals[0, 3] == 0.0
        np.testing.assert_array_equal(g_ids[2], [-1, -1, -1, -1])
        np.testing.assert_array_equal(g_vals[2], [0.0, 0.0, 0.0, 0.0])

    # 3. `wl[s]` overflow rejection contract: if `wl[s]` is artificially too narrow for tile bit length `Ls`,
    # `encode_csr_payload` raises `OverflowError` before truncating the bit length.
    small_csr = sp.csr_matrix(np.arange(1, 33, dtype=np.uint32).reshape(1, 32))
    wm_ok, _ = compute_widths(np.array([0, 32], dtype=np.int32), 32, 32, 32 * 31)
    bad_lay = Layout(
        n_rows=1,
        n_cols=32,
        col_cuts=np.array([0, 32], dtype=np.int32),
        src_of_stored=np.arange(32, dtype=np.int32),
        stored_of_src=np.arange(32, dtype=np.int32),
        max_value=32,
        wm=wm_ok,
        wl=np.array([2], dtype=np.uint8),  # max 3 bits < actual tile bit length!
    )
    with pytest.raises(OverflowError):
        M.encode_csr_payload(
            bad_lay.c_tuple(),
            bad_lay.src_of_stored,
            bad_lay.stored_of_src,
            1,
            np.asarray(small_csr.indptr, dtype=np.int32),
            False,
            np.asarray(small_csr.indices, dtype=np.int32),
            False,
            np.asarray(small_csr.data, dtype=np.uint32),
            M.IN_U32,
            None,
            1,
            np.zeros(1, dtype=np.uint32),
            np.zeros(1, dtype=np.uint32),
            np.zeros(1, dtype=np.uint64),
            False,
        )


def test_property2_and_property3_random_access_views_and_gpu_tile_height_transcode() -> None:
    """Verify Property 2 (pointwise random access across checkpoints & partial multi-row tiles) and
    Property 3 (Cartesian view submatrices with duplicates + `DeviceStore` `tile_height > 1 -> 1` equivalence).
    """
    rng = np.random.default_rng(90210)
    arr = np.where(rng.random((37, 150)) < 0.45, rng.integers(1, 500, size=(37, 150)), 0).astype(np.uint32)
    ro = rng.permutation(37).astype(np.int64)

    for th in (1, 2, 8, 64):
        st = sscm.Store.from_dense(arr, tile_height=th, row_order=(ro if th == 1 else None), cut_step=64, validate=True)
        # Explicit B -> 1 transcode equivalence (used by DeviceStore on GPU upload!)
        st_b1 = st.compact_subset(tile_height=1, validate=True)
        np.testing.assert_array_equal(
            sscm.SSCMMatrix(st_b1, dtype=np.uint32).toarray(),
            arr,
        )

        X = np.log1p(sscm.SSCMMatrix(st, dtype=np.float64) * 1.25)
        ref = np.log1p(arr.astype(np.float64) * 1.25)

        # Random-access pointwise lookups across checkpoints, structural zeros, and tail rows
        for r_i in (0, 1, 15, 31, 36):
            for c_j in (0, 1, 63, 64, 65, 127, 128, 149):
                assert X[r_i, c_j] == pytest.approx(ref[r_i, c_j], rel=0.0, abs=0.0)

        # Cartesian view with duplicate/reversed rows and duplicate/reversed columns
        r_sel = np.array([36, 0, 17, 36, 5], dtype=np.int64)
        c_sel = np.array([149, 64, 0, 64, 63, 149], dtype=np.int64)
        V = X[r_sel, :][:, c_sel]
        ref_sub = ref[np.ix_(r_sel, c_sel)]
        np.testing.assert_array_equal(V.toarray(), ref_sub)
        np.testing.assert_array_equal(V.tocsr().toarray(), ref_sub)
        np.testing.assert_array_equal(V.tocsc().toarray(), ref_sub)
        np.testing.assert_array_equal(V.T.toarray(), ref_sub.T)

        for gpu_dev in ("emu", "emu64"):
            dV = V.to(gpu_dev)
            np.testing.assert_allclose(dV.backend.to_numpy(dV.read_dense(dtype=np.float64)), ref_sub, rtol=1e-14, atol=1e-14)


def test_property4_independent_100bit_mpmath_vmath_ulp_and_higham_dot_bounds() -> None:
    """Verify Property 4 against the single versioned `verify/numerical_contract.json` table:
    1. Synchronization between `verify/numerical_contract.json` and `verify/diff_pbt/vmath_mpfr_accuracy.c`.
    2. Independent 100-bit `mpmath` & 100-digit `Decimal` ULP bounds (including all 4 MPFR worst-case witnesses).
    3. Exact `0-ULP` associative equality on the §5.3 fixed-point `Z * 2^-6` lattice across `tile_height` & GPU.
    4. Higham's condition-scaled `gamma_{k + s}` core bound + separate-magnitude offset cancellation bound.
    """
    from decimal import Decimal, localcontext
    from fractions import Fraction
    import re

    contract = json.loads((ROOT / "verify" / "numerical_contract.json").read_text(encoding="utf-8"))
    f64_c = contract["float64_elementary"]
    f32_c = contract["float32_elementary"]

    # 1. Cross-check `vmath_mpfr_accuracy.c` executable `check_cond(...)` thresholds against `numerical_contract.json`
    mpfr_c_src = (ROOT / "verify" / "diff_pbt" / "vmath_mpfr_accuracy.c").read_text(encoding="utf-8")
    assert f"st_log1p.max_ulp <= {f64_c['log1p_nonneg']['max_frac_ulp']:.2f}" in mpfr_c_src
    assert f"st_log1p_neg.max_ulp <= {f64_c['log1p_neg']['max_frac_ulp']:.2f}" in mpfr_c_src
    assert f"st_expm1.max_ulp <= {f64_c['expm1']['max_frac_ulp']:.2f}" in mpfr_c_src
    assert re.search(rf"st_pow\.max_ulp\s*<=\s*{f64_c['pow_moderate']['max_frac_ulp']:g}", mpfr_c_src)
    assert re.search(rf"st_pow_ext\.max_ulp\s*<=\s*{f64_c['pow_full']['max_frac_ulp']:g}", mpfr_c_src)
    assert re.search(rf"st_asinh\.max_ulp\s*<=\s*{f64_c['asinh']['max_frac_ulp']:g}", mpfr_c_src)
    assert re.search(rf"max_log1p\s*<\s*{f32_c['scalar_log1p_f32_helper']['max_frac_ulp']:g}", mpfr_c_src)
    assert re.search(rf"max_expm1\s*<\s*{f32_c['scalar_expm1_f32_helper']['max_frac_ulp']:g}", mpfr_c_src)
    assert re.search(rf"max_asinh\s*<\s*{f32_c['scalar_asinh_f32_helper']['max_frac_ulp']:g}", mpfr_c_src)

    mp.mp.dps = 40  # ~133 bits of significand precision

    def _ulp64(got: float, exact_mp: mp.mpf) -> float:
        ex_f = float(exact_mp)
        if got == ex_f:
            return 0.0
        u = math.ulp(ex_f)
        return float(abs(mp.mpf(got) - exact_mp) / mp.mpf(u))

    def _int_ulp64(got: float, ref_rn: float) -> int:
        b0 = struct.unpack("<Q", struct.pack("<d", got))[0]
        b1 = struct.unpack("<Q", struct.pack("<d", ref_rn))[0]
        return abs(int(b0) - int(b1))

    xs = np.concatenate(
        [
            np.geomspace(1e-15, 1e8, 600),
            np.linspace(0.01, 0.6, 400),
            np.array([0.03086, 0.25, 0.5, 1.0, 2.0, 10.0]),
        ]
    )
    st_one = sscm.Store.from_dense(np.ones((1, len(xs)), dtype=np.uint32))
    m_base = sscm.SSCMMatrix(st_one, dtype=np.float64) * xs[None, :]

    got_log1p = np.log1p(m_base).toarray().ravel()
    got_expm1 = np.expm1(sscm.SSCMMatrix(st_one, dtype=np.float64) * np.clip(xs, 0.0, 40.0)[None, :]).toarray().ravel()
    got_asinh = np.arcsinh(m_base).toarray().ravel()
    got_pow = (m_base**0.37).toarray().ravel()

    max_u_log1p = max(_ulp64(float(g), mp.log1p(mp.mpf(float(x)))) for g, x in zip(got_log1p, xs))
    max_u_expm1 = max(_ulp64(float(g), mp.expm1(mp.mpf(float(min(x, 40.0))))) for g, x in zip(got_expm1, xs))
    max_u_asinh = max(_ulp64(float(g), mp.asinh(mp.mpf(float(x)))) for g, x in zip(got_asinh, xs))
    max_u_pow = max(_ulp64(float(g), mp.power(mp.mpf(float(x)), mp.mpf(0.37))) for g, x in zip(got_pow, xs))

    assert max_u_log1p <= f64_c["log1p_nonneg"]["max_frac_ulp"], f"log1p exceeded bound: {max_u_log1p}"
    assert max_u_expm1 <= f64_c["expm1"]["max_frac_ulp"], f"expm1 exceeded bound: {max_u_expm1}"
    assert max_u_pow <= f64_c["pow_moderate"]["max_frac_ulp"], f"pow exceeded bound: {max_u_pow}"
    assert max_u_asinh <= f64_c["asinh"]["max_frac_ulp"], f"asinh exceeded bound: {max_u_asinh}"

    # Replay all 4 worst-case MPFR float64 inputs with 100-digit Decimal arithmetic against `numerical_contract.json`
    witness_cases = [
        ("log1p", f64_c["log1p_nonneg"]["mpfr_worst_witness"]["input"], None, f64_c["log1p_nonneg"]),
        ("log1p", f64_c["log1p_neg"]["mpfr_worst_witness"]["input"], None, f64_c["log1p_neg"]),
        ("expm1", f64_c["expm1"]["mpfr_worst_witness"]["input"], None, f64_c["expm1"]),
        (
            "pow",
            f64_c["pow_full"]["mpfr_worst_witness"]["input"],
            f64_c["pow_full"]["mpfr_worst_witness"]["exponent"],
            f64_c["pow_full"],
        ),
    ]
    for op_name, v_in, p_exp, spec_entry in witness_cases:
        xw = sscm.SSCMMatrix(np.ones((1, 1), np.uint32), dtype=np.float64) * np.array([[v_in]])
        with localcontext() as ctx:
            ctx.prec = 100
            a_dec = Decimal.from_float(float(v_in))
            if op_name == "log1p":
                got_w, ref_dec = np.log1p(xw), (1 + a_dec).ln()
            elif op_name == "expm1":
                got_w, ref_dec = np.expm1(xw), a_dec.exp() - 1
            else:
                assert p_exp is not None
                got_w, ref_dec = xw ** float(p_exp), a_dec ** int(p_exp)
            obs_f = float(got_w.toarray()[0, 0])
            ref_rn = float(ref_dec)
            frac_err = abs(Decimal.from_float(obs_f) - ref_dec) / Decimal.from_float(math.ulp(ref_rn))
            assert frac_err <= Decimal.from_float(float(spec_entry["max_frac_ulp"])), (op_name, v_in, float(frac_err))
            assert _int_ulp64(obs_f, ref_rn) <= int(spec_entry["max_int_ulp"]), (op_name, v_in, obs_f, ref_rn)

    # 4a. Column-scaled dot-product witness (`3 * 0.75 * 0.8942143517142022`, k=1 nonzero + s=1 c_post -> gamma_2)
    wit = contract["dot_product_contract"]["column_scale_witness"]
    x_dw = sscm.SSCMMatrix(np.array([[wit["count"], 0], [1, 1]], np.uint32), dtype=np.float64, tile_height=1) * np.array(
        [[wit["c_post"], 1.0]]
    )
    w_dw = np.array([wit["rhs"], 0.0], dtype=np.float64)
    exact_dw = Fraction(int(wit["count"])) * Fraction(float(wit["c_post"])) * Fraction(float(w_dw[0]))
    actual_dw = Fraction(float((x_dw @ w_dw)[0]))
    m_steps = int(wit["k"]) + int(wit["s"])
    assert m_steps == int(wit["effective_gamma_index"]) == 2
    u64_frac = Fraction(1, 2**53)
    gamma_m = (m_steps * u64_frac) / (1 - m_steps * u64_frac)
    assert abs(actual_dw - exact_dw) <= gamma_m * abs(exact_dw)

    # 4b. Core + Offset cancellation bound: accounts separately for |y_core| and |y_off|
    x_cancel = sscm.SSCMMatrix(np.array([[100_000_000, 1]], dtype=np.uint32), dtype=np.float64) + sscm.LowRankOffset(
        np.array([[1.0]], dtype=np.float64),
        np.array([[-100_000_000.0], [0.0]], dtype=np.float64),
    )
    rhs_cancel = np.array([0.8942143517142022, 0.3333333333333333], dtype=np.float64)
    got_cancel = Fraction(float((x_cancel @ rhs_cancel)[0]))
    y_core_ex = Fraction(100_000_000) * Fraction(float(rhs_cancel[0])) + Fraction(float(rhs_cancel[1]))
    y_off_ex = Fraction(-100_000_000) * Fraction(float(rhs_cancel[0]))
    g2 = (2 * u64_frac) / (1 - 2 * u64_frac)
    core_cond = Fraction(100_000_000) * abs(Fraction(float(rhs_cancel[0]))) + abs(Fraction(float(rhs_cancel[1])))
    off_bound = (1 + u64_frac) * (g2 * core_cond) + u64_frac * (abs(y_core_ex) + abs(y_off_ex))
    assert abs(got_cancel - (y_core_ex + y_off_ex)) <= off_bound

    # 2. Proved §5.3 fixed-point `Z * 2^-6` lattice: 0-ULP equality across tile_height 1, 4, 16 & Warp32/Wave64 in float32!
    rng = np.random.default_rng(31415)
    for _ in range(40):
        a_fp = rng.integers(0, 8, size=(5, 6), dtype=np.uint32)
        s1_fp = (rng.integers(-7, 8, size=(5, 1)) * 0.25).astype(np.float32)
        s2_fp = (rng.integers(-7, 8, size=(1, 6)) * 0.25).astype(np.float32)
        w_fp = (rng.integers(-7, 8, size=(6, 4)) * 0.25).astype(np.float32)
        u_fp = (rng.integers(-7, 8, size=(5, 3)) * 0.25).astype(np.float32)
        ref_dense = (a_fp.astype(np.float64) * s1_fp.astype(np.float64)) * s2_fp.astype(np.float64)
        ref_y = (ref_dense @ w_fp.astype(np.float64)).astype(np.float32)
        ref_z = (ref_dense.T @ u_fp.astype(np.float64)).astype(np.float32)

        for th in (1, 4, 16):
            st_fp = sscm.Store.from_dense(a_fp, cut_step=2, tile_height=th, validate=True)
            x_fp = ((sscm.SSCMMatrix(st_fp, dtype=np.float32) * s1_fp) * s2_fp).astype(np.float32)
            np.testing.assert_array_equal(x_fp @ w_fp, ref_y)
            np.testing.assert_array_equal(x_fp.T @ u_fp, ref_z)
            if th == 1:
                for gpu_dev in ("emu", "emu64"):
                    dx = x_fp.to(gpu_dev)
                    np.testing.assert_array_equal(dx.backend.to_numpy(dx @ w_fp), ref_y)

    # 3. Collaborator's 25-bit float32 cancellation case: obeys Higham's condition-scaled absolute bound!
    a_c = np.tile(np.array([[31, 1, 31]], dtype=np.uint32), (4, 1))
    s_c = 31.0 / 8.0
    b_c = np.array([[s_c], [1.0 / 8.0], [-s_c]], dtype=np.float32)
    exact_entry = np.array([31.0 * (s_c**3), 1.0 * (s_c**3), 31.0 * (s_c**3)], dtype=np.float64)
    a_hat_f32 = exact_entry.astype(np.float32).astype(np.float64)
    exact_dot = float(np.dot(exact_entry, b_c[:, 0].astype(np.float64)))
    cond_sum = float(np.sum(np.abs(a_hat_f32) * np.abs(b_c[:, 0].astype(np.float64))))
    input_round_err = float(np.sum(np.abs(a_hat_f32 - exact_entry) * np.abs(b_c[:, 0].astype(np.float64))))
    u32 = 2.0**-24
    gamma_3 = (3.0 * u32) / (1.0 - 3.0 * u32)
    higham_bound = gamma_3 * cond_sum + input_round_err

    for th in (1, 4):
        st_c = sscm.Store.from_dense(a_c, max_grid_cols=1, tile_height=th, validate=True)
        scaled_c = (sscm.SSCMMatrix(st_c, dtype=np.float32) * s_c * s_c * s_c).astype(np.float32)
        got_c = (scaled_c @ b_c).ravel().astype(np.float64)
        assert np.all(np.abs(got_c - exact_dot) <= higham_bound)


@pytest.mark.parametrize(
    "dtype",
    [
        np.bool_,
        np.uint8,
        np.int8,
        np.uint16,
        np.int16,
        np.int32,
        np.uint32,
        np.int64,
        np.uint64,
        np.float32,
        np.float64,
    ],
)
def test_raw_count_dtype_is_independent_of_source(dtype):
    counts = np.array([[1, 0], [0, 1]], dtype=dtype)
    expected = counts.astype(np.uint32)
    for raw in (counts, sp.csr_matrix(counts), sp.csc_array(counts), sp.coo_array(counts)):
        x = sscm.SSCMMatrix(raw)
        assert x.dtype == np.uint32
        for out in (x.toarray(), x.tocsr().toarray(), x.tocsc().toarray()):
            np.testing.assert_array_equal(out, expected, strict=True)
    explicit = sscm.SSCMMatrix(counts, dtype=np.float32)
    assert sscm.SSCMMatrix(explicit).dtype == np.float32
    assert np.log1p(explicit).dtype == np.float32


@pytest.mark.parametrize(
    "dtype,pair",
    [
        (np.uint8, [200, 100]),
        (np.int8, [127, 1]),
        (np.bool_, [True, True]),
        (np.float32, [2**24, 1]),
        (np.uint64, [2**32 - 2, 1]),
    ],
)
def test_raw_duplicate_sum_is_exact_in_every_default_output(dtype, pair):
    values = np.array(pair, dtype=dtype)
    raw = sp.csr_matrix((values, [0, 0], [0, 2]), shape=(1, 1))
    expected = sum(int(v) for v in pair)
    for x in (
        sscm.SSCMMatrix(raw),
        sscm.SSCMMatrix(sp.csc_array((values, [0, 0], [0, 2]), shape=(1, 1))),
        sscm.SSCMMatrix((values, [0, 0], [0, 2]), shape=(1, 1)),
        sscm.SSCMMatrix.from_csr_chunks([raw]),
    ):
        assert x[0, 0] == expected
        assert x.dtype == np.uint32
        for out in (x.toarray(), x.tocsr().data, x.tocsc().data):
            assert out.dtype == np.uint32 and out.item() == expected
    for device in ("emu", "emu64"):
        dev = sscm.SSCMMatrix(raw).to(device)
        for out in (dev.toarray(), dev.read_csr()[2]):
            assert out.dtype == np.uint32 and dev.backend.to_numpy(out).item() == expected


@pytest.mark.parametrize("streaming", [True, False])
def test_default_count_dtype_disk_and_mixed_chunks(tmp_path, streaming):
    small = sp.csr_matrix([[1]], dtype=np.uint8)
    big = sp.csr_matrix([[2**32 - 1]], dtype=np.uint64)
    expected = np.array([[1], [2**32 - 1]], dtype=np.uint32)
    chunks = [small, big]
    np.testing.assert_array_equal(sscm.SSCMMatrix.from_csr_chunks(chunks).toarray(), expected, strict=True)
    for name, data in [("single", small), ("chunks", lambda: iter(chunks))]:
        path = tmp_path / f"{name}.sscm"
        sscm.write(path, data, streaming=streaming)
        with sscm.read(path, backed=True) as backed:
            assert backed.dtype == np.uint32
            np.testing.assert_array_equal(backed.to_memory().toarray(), expected[: backed.shape[0]], strict=True)
    # Existing SSCM views carry their own explicit presentation dtype.
    path = tmp_path / "explicit.sscm"
    sscm.write(path, sscm.SSCMMatrix(small, dtype=np.float32), streaming=streaming)
    assert sscm.read(path).dtype == np.float32


@pytest.mark.parametrize(
    "dtype,pair", [(np.bool_, [1, 1]), (np.uint8, [200, 100]), (np.float32, [2**24, 1]), (np.uint32, [2**32 - 2, 1])]
)
def test_coo_preserves_individual_counts_before_merging(tmp_path, dtype, pair):
    # Unsorted rows, a nonadjacent duplicate, an empty row and an explicit zero.
    rows, cols = [2, 0, 2, 2, 0], [3, 1, 0, 3, 0]
    values = np.array([pair[0], 1, 1, pair[1], 0], dtype=dtype)
    expected = np.array([[0, 1, 0, 0], [0, 0, 0, 0], [1, 0, 0, sum(pair)]], dtype=np.uint32)
    raw = (values, (rows, cols))
    coo = sp.coo_array(raw, shape=expected.shape)
    for x in (
        sscm.SSCMMatrix(coo),
        sscm.SSCMMatrix(sp.coo_matrix(coo)),
        sscm.SSCMMatrix(raw, shape=expected.shape),
        sscm.SSCMMatrix(sscm.Store.from_csr(coo, validate=True)),
        sscm.SSCMMatrix.from_csr_chunks([coo]),
        sscm.SSCMMatrix.from_csr_chunks(lambda: iter([coo])),
    ):
        np.testing.assert_array_equal(x.toarray(), expected, strict=True)
        assert x.nnz == 3
    for name, source, options in (
        ("eager", coo, dict(streaming=False)),
        ("stream", coo, dict(streaming=True, chunk_rows=1)),
        ("chunks", lambda: iter([coo]), dict(streaming=True, row_order=[2, 0, 1])),
    ):
        path = tmp_path / f"{name}.sscm"
        sscm.write(path, source, **options)
        np.testing.assert_array_equal(sscm.read(path).toarray(), expected, strict=True)
    assert coo.nnz == len(values)


@pytest.mark.parametrize("pathway", ["memory", "chunks", "disk", "disk_chunks"])
@pytest.mark.parametrize(
    "dtype,pair,error",
    [
        (np.uint32, [2**32 - 1, 1], OverflowError),
        (np.int32, [-1, 2], sscm.NonCountInputError),
        (np.float64, [0.5, 0.5], sscm.NonCountInputError),
    ],
)
def test_coo_never_hides_invalid_counts_or_overflow(tmp_path, pathway, dtype, pair, error):
    coo = sp.coo_matrix((np.array(pair, dtype=dtype), ([0, 0], [1, 1])), shape=(2, 3))
    with pytest.raises(error):
        if pathway == "memory":
            sscm.SSCMMatrix(coo)
        elif pathway == "chunks":
            sscm.SSCMMatrix.from_csr_chunks([coo, coo])
        else:
            source = coo if pathway == "disk" else lambda: iter([coo])
            sscm.write(tmp_path / "bad.sscm", source, streaming=True)


@settings(max_examples=80, deadline=None)
@given(stg.lists(stg.tuples(stg.integers(0, 3), stg.integers(0, 4), stg.integers(0, 255)), max_size=80))
def test_coo_grouping_against_integer_sums(triples):
    # Never use SciPy's own duplicate summation as the reference.
    counts = [[0] * 5 for _ in range(4)]
    for r, c, v in triples:
        counts[r][c] += v
    rows, cols, data = zip(*triples, strict=True) if triples else ([], [], [])
    coo = sp.coo_array((np.asarray(data, dtype=np.uint8), (rows, cols)), shape=(4, 5))
    x = sscm.SSCMMatrix(coo, validate=True)
    np.testing.assert_array_equal(x.toarray(), np.asarray(counts, dtype=np.uint32), strict=True)


@settings(max_examples=100, deadline=None)
@given(stg.lists(stg.tuples(stg.sampled_from([(), (2, 1), (1, 2)]), stg.integers(-1074, 1023)), min_size=1, max_size=6))
def test_ordered_scale_and_sqrt_against_eager_binary64(steps):
    """Check the Python optimizer before the C evaluation-tier equivalence boundary."""
    counts = np.array([[1, 64], [65536, 2**32 - 1]], dtype=np.uint32)
    reference = counts.astype(np.float64)
    x = sscm.SSCMMatrix(counts)
    with np.errstate(over="ignore", under="ignore", invalid="ignore"):
        for shape, exponent in steps:
            factor = np.full(shape, 2.0**exponent)
            reference = reference * factor
            x = x * factor
        np.testing.assert_array_equal(x.toarray(), reference)
        np.testing.assert_array_equal(np.sqrt(x).toarray(), np.sqrt(reference))
        if x.guarantees_finite_values:
            assert np.all(np.isfinite(reference))


def test_live_ref_decoder_across_newly_written_codecs_and_multipath_views(tmp_path: Path) -> None:
    """Section D Conformance vs Operation Equivalence Gate:
    1. Compare newly written stores across every codec preset ('compact', 'balanced', 'fast'), tile heights,
       `row_order`, and counts spanning `[0, 1, 63, 64, 2^32 - 1]` directly against live `ref_decoder`.
    2. Exercise the same logical view (with row/col scales, duplicate row/col selections, empty axes,
       partitioned `vstack`, and composed vs flattened slices) across in-memory, copied, reopened `.sscm`,
       backed `.sscm`, `.h5ad` (chunk boundary != tile boundary), and `.zarr` (chunk boundary != tile boundary).
    """
    rng = np.random.default_rng(20261224)
    raw = np.zeros((19, 73), dtype=np.uint32)
    # Dense block (ABSEF64 / BITMAP64), sparse block (SEF64), and outlier counts up to UINT32_MAX
    raw[:11, :24] = rng.choice(np.array([1, 1, 1, 2, 63, 64, 511], dtype=np.uint32), size=(11, 24))
    for r_i in range(19):
        c_i = (r_i * 7) % 73
        raw[r_i, c_i] = np.uint32(1 if r_i % 3 else (0xFFFFFFFF if r_i == 18 else 65))
    ro = np.roll(np.arange(19, dtype=np.int64), -5)  # non-involutive permutation

    for preset in ("compact", "balanced", "fast"):
        for th in (1, 4):
            p_sscm = tmp_path / f"live_{preset}_th{th}.sscm"
            sscm.write(
                p_sscm,
                raw.copy(),
                codec_preset=preset,
                tile_height=th,
                row_order=(ro if th == 1 else None),
                validate=True,
            )
            d_bytes = (p_sscm / "data.bin").read_bytes()
            a_bytes = (p_sscm / "aux.bin").read_bytes()
            ref_dec = ref_decoder.decode_store(d_bytes, a_bytes)
            got_m = sscm.read(p_sscm, validate=True)
            np.testing.assert_array_equal(got_m.toarray(), raw, strict=True)
            np.testing.assert_array_equal(ref_dec.csr.toarray().astype(np.uint32), raw, strict=True)
            for cand_sp, ref_sp in ((got_m.tocsr(), ref_dec.csr.tocsr()), (got_m.tocsc(), ref_dec.csr.tocsc())):
                ref_sp.sort_indices()
                np.testing.assert_array_equal(cand_sp.indptr, ref_sp.indptr)
                np.testing.assert_array_equal(cand_sp.indices, ref_sp.indices)
                np.testing.assert_array_equal(cand_sp.data, ref_sp.data.astype(np.uint32))

    # Multi-path & multi-partition view equivalence with unaligned HDF5/Zarr chunks vs tile_height=4
    raw_a = raw[:11].copy()
    raw_b = raw[11:].copy()
    r_scale = np.linspace(0.5, 2.25, 19, dtype=np.float64)[:, None]
    c_scale = np.linspace(0.25, 1.75, 73, dtype=np.float64)[None, :]
    oracle_full = np.log1p(raw.copy().astype(np.float64) * r_scale) * c_scale

    m_a = np.log1p(sscm.SSCMMatrix(sscm.Store.from_dense(raw_a, tile_height=4, cut_step=16), dtype=np.float64) * r_scale[:11]) * c_scale
    m_b = np.log1p(sscm.SSCMMatrix(sscm.Store.from_dense(raw_b, tile_height=2, cut_step=24), dtype=np.float64) * r_scale[11:]) * c_scale
    m_stack = sscm.vstack([m_a, m_b])

    p_h5 = tmp_path / "multipath.h5ad"
    p_zr = tmp_path / "multipath.zarr"
    p_raw_dir = tmp_path / "raw_backed.sscm"
    # Chunk size 7 deliberately crosses both partition boundary (11) and tile_height boundaries (4, 2)
    sscm.write(p_h5, m_stack, chunk_rows=7, validate=True)
    sscm.write(p_zr, m_stack, chunk_rows=7, validate=True)
    sscm.write(p_raw_dir, raw.copy(), tile_height=4, validate=True)

    backed_raw = sscm.read(p_raw_dir, backed="r", validate=True)
    h5_ad = sscm.read(p_h5, validate=True)
    zr_ad = sscm.read(p_zr, validate=True)
    candidates = [
        ("in_memory_vstack", m_stack),
        ("copied_vstack", m_stack.copy()),
        ("h5ad_reopened", h5_ad.X if hasattr(h5_ad, "X") else h5_ad),
        ("zarr_reopened", zr_ad.X if hasattr(zr_ad, "X") else zr_ad),
    ]

    r_sel1 = np.array([18, 0, 11, 10, 11, 3, 18], dtype=np.int64)
    c_sel1 = np.array([72, 0, 16, 15, 16, 72, 5], dtype=np.int64)
    r_sel2 = np.array([6, 2, 4, 0, 2], dtype=np.int64)
    c_sel2 = np.array([5, 1, 2, 1], dtype=np.int64)
    exp_sub1 = oracle_full[np.ix_(r_sel1, c_sel1)]
    exp_sub2 = exp_sub1[np.ix_(r_sel2, c_sel2)]

    for label, mat in candidates:
        # Check composed successive slices across partition boundaries vs flattened index composition
        v1 = mat[r_sel1, :][:, c_sel1]
        v2_composed = v1[r_sel2, :][:, c_sel2]
        v2_flat = mat[r_sel1[r_sel2], :][:, c_sel1[c_sel2]]
        np.testing.assert_allclose(v1.toarray(), exp_sub1, rtol=0.0, atol=1e-15, err_msg=label)
        np.testing.assert_array_equal(v2_composed.toarray(), v2_flat.toarray(), err_msg=label)
        np.testing.assert_allclose(v2_composed.toarray(), exp_sub2, rtol=0.0, atol=1e-15, err_msg=label)

        # CSR / CSC index ordering & duplicate multiplicity
        csr_v = v2_composed.tocsr()
        csc_v = v2_composed.tocsc()
        for r_idx in range(csr_v.shape[0]):
            row_cols = csr_v.indices[csr_v.indptr[r_idx] : csr_v.indptr[r_idx + 1]]
            assert np.all(row_cols[:-1] < row_cols[1:]), f"{label} unsorted CSR cols"
        for c_idx in range(csc_v.shape[1]):
            col_rows = csc_v.indices[csc_v.indptr[c_idx] : csc_v.indptr[c_idx + 1]]
            assert np.all(col_rows[:-1] < col_rows[1:]), f"{label} unsorted CSC rows"
        np.testing.assert_allclose(csr_v.toarray(), exp_sub2, rtol=0.0, atol=1e-15, err_msg=label)
        np.testing.assert_allclose(csc_v.toarray(), exp_sub2, rtol=0.0, atol=1e-15, err_msg=label)

        # Empty axes preservation
        assert mat[:0, c_sel1].toarray().shape == (0, len(c_sel1))
        assert mat[r_sel1, :0].toarray().shape == (len(r_sel1), 0)

    # Backed raw `.sscm` slice + compact equivalence
    np.testing.assert_array_equal(backed_raw[r_sel1, :][:, c_sel1].toarray(), raw[np.ix_(r_sel1, c_sel1)], strict=True)


def test_runner_evidence_classification_rejects_timeouts_and_incomplete_covers() -> None:
    """Lock in `run_canaries.py` and `run_cbmc.py` evidence accounting:
    - A mutant timeout or solver/CLI error is classified as `INFRA_ERROR`, never `CAUGHT`.
    - `--skip-cover` records `PASS_NO_COVER` with `0` credited covers.
    - Fewer reported CBMC cover goals than preprocessed active goals records `INCOMPLETE_COVER`.
    """
    import subprocess as sp_mod
    from unittest.mock import patch

    if str(ROOT) not in sys.path:
        sys.path.insert(0, str(ROOT))
    import verify.cbmc.run_cbmc as cbmc_runner
    import verify.run_canaries as canary_runner

    spec = next(c for c in canary_runner.CANARIES if c.num == 11)
    ctrl_ok = sp_mod.CompletedProcess([], 0, stdout="control pass", stderr="")
    mut_timeout = sp_mod.CompletedProcess([], 1, stdout="[TIMEOUT_PASS_A] 1 FAIL", stderr="")
    with patch.object(sp_mod, "run", side_effect=[ctrl_ok, mut_timeout]):
        rec_to = canary_runner._check_cbmc_canary(spec, False, "clang", "cbmc", {})
    assert rec_to.status == "INFRA_ERROR"

    mut_unwind = sp_mod.CompletedProcess(
        [],
        1,
        stdout="  [FAIL_PASS_A] [sscm_matmul_fast_tile_f64.unwind.0] line 158 unwinding assertion loop 0: FAILURE",
        stderr="",
    )
    with patch.object(sp_mod, "run", side_effect=[ctrl_ok, mut_unwind]):
        rec_unw = canary_runner._check_cbmc_canary(spec, False, "clang", "cbmc", {})
    assert rec_unw.status == "INFRA_ERROR"

    mut_wrong_prop = sp_mod.CompletedProcess(
        [], 1, stdout="  [FAIL_PASS_A] proof_inmem_linalg.c :: [unrelated.assertion.1] FAILURE", stderr=""
    )
    with patch.object(sp_mod, "run", side_effect=[ctrl_ok, mut_wrong_prop]):
        rec_wrong = canary_runner._check_cbmc_canary(spec, False, "clang", "cbmc", {})
    assert rec_wrong.status == "INFRA_ERROR"

    mut_real_fail = sp_mod.CompletedProcess(
        [],
        1,
        stdout="  [FAIL_PASS_A] proof_inmem_linalg.c :: cbmc_assert_f64_0ulp_poszero: 0-ULP f64 mismatch: FAILURE",
        stderr="",
    )
    with patch.object(sp_mod, "run", side_effect=[ctrl_ok, mut_real_fail]):
        rec_caught = canary_runner._check_cbmc_canary(spec, False, "clang", "cbmc", {})
    assert rec_caught.status == "CAUGHT"

    suite, harness = next(
        (s, h)
        for s in cbmc_runner.CBMC_MANIFEST
        for h in s.harnesses
        if h.function == "harness_inductive_sef64_step" and "SSCM_IND_SEF_STEP_PART=1" in h.extra_defines
    )
    prop_ok = (0, "VERIFICATION SUCCESSFUL", 0.01, 0.0, False)
    for bad_cov in (
        (0, "** 1 of 1 covered (100.0%)", 0.01, 0.0, False),
        (0, "** 2 of 2 covered (100.0%)", 0.01, 0.0, False),
        (
            0,
            "[harness_inductive_sef64_step.coverage.1] g1: SATISFIED\n"
            "[harness_inductive_sef64_step.coverage.1] g1: SATISFIED\n"
            "** 2 of 2 covered (100.0%)",
            0.01,
            0.0,
            False,
        ),
    ):
        with patch.object(cbmc_runner, "_run_timed", side_effect=[prop_ok, bad_cov]):
            rec_inc = cbmc_runner._run_cbmc_harness(suite, harness, [], False, 60, "cbmc")
        assert rec_inc.status == "INCOMPLETE_COVER"

    good_cov = (
        0,
        "[harness_inductive_sef64_step.coverage.1] g1: SATISFIED\n"
        "[harness_inductive_sef64_step.coverage.2] g2: SATISFIED\n"
        "** 2 of 2 covered (100.0%)",
        0.01,
        0.0,
        False,
    )
    with patch.object(cbmc_runner, "_run_timed", side_effect=[prop_ok, good_cov]):
        rec_pass = cbmc_runner._run_cbmc_harness(suite, harness, [], False, 60, "cbmc")
    assert rec_pass.status == "PASS" and rec_pass.covers_hit == 2 and rec_pass.covers_total == 2

    with patch.object(cbmc_runner, "_run_timed", side_effect=[prop_ok]):
        rec_skip = cbmc_runner._run_cbmc_harness(suite, harness, [], True, 60, "cbmc")
    assert rec_skip.status == "PASS_NO_COVER"
    assert rec_skip.covers_hit == 0
    assert rec_skip.covers_total >= 2


def test_view_dtype_contract_and_written_order_float32_consistency(tmp_path: Path) -> None:
    """Enforce `{uint32, bool, float32, float64}` view contract, dense `float16` ingest, and written-order `float32`."""
    # Dense float16 ingestion normalizes cleanly to uint32 across SSCMMatrix, Store.from_dense, and sscm.write
    f16_arr = np.array([[0, 1, 2], [3, 0, 2048]], dtype=np.float16)
    x_f16 = sscm.SSCMMatrix(f16_arr)
    assert x_f16.dtype == np.dtype("uint32")
    np.testing.assert_array_equal(x_f16.toarray(), f16_arr.astype(np.uint32), strict=True)
    p_f16 = tmp_path / "dense_f16.sscm"
    sscm.write(p_f16, f16_arr, streaming=True, validate=True)
    np.testing.assert_array_equal(sscm.read(p_f16).toarray(), f16_arr.astype(np.uint32), strict=True)

    # Unsupported view dtypes raise TypeError on both constructor and .astype(...)
    for bad_dt in (np.int8, np.uint8, np.int16, np.uint16, np.int32, np.int64, np.uint64, np.float16):
        with pytest.raises(TypeError, match="Unsupported SSCMMatrix view dtype"):
            _ = sscm.SSCMMatrix(f16_arr, dtype=bad_dt)
        with pytest.raises(TypeError, match="Unsupported SSCMMatrix view dtype"):
            _ = x_f16.astype(bad_dt)

    # Lazy casts from transformed/non-raw views back to uint32 raise ValueError
    for non_raw in (x_f16.astype(bool), x_f16.astype(np.float32), x_f16.astype(np.float64), x_f16 * 0.5, x_f16 - 1.0):
        with pytest.raises(ValueError, match="uint32"):
            _ = non_raw.astype(np.uint32)

    # Written-order float32 quantization above 2^24 stays consistent across toarray, tocsr, >, sum, mean, var, @, & GPU
    raw_hi = np.array([[2**24], [2**24 + 1]], dtype=np.uint32)
    for v_hi in (
        sscm.SSCMMatrix(raw_hi, dtype=np.float32),
        sscm.SSCMMatrix(raw_hi).astype(np.float32),
    ):
        exp32 = np.array([[2**24], [2**24]], dtype=np.float32)
        np.testing.assert_array_equal(v_hi.toarray(), exp32, strict=True)
        np.testing.assert_array_equal(v_hi.tocsr().toarray(), exp32, strict=True)
        np.testing.assert_array_equal((v_hi > 2**24).toarray(), np.array([[False], [False]]), strict=True)
        assert float(v_hi.sum()) == float(2 * (2**24))
        assert float(v_hi.mean()) == float(2**24)
        assert float(v_hi.var()) == 0.0
        np.testing.assert_array_equal(v_hi @ np.ones((1, 1), dtype=np.float64), exp32.astype(np.float64))
        for dev in ("emu", "emu64"):
            dv = v_hi.to(dev)
            np.testing.assert_array_equal(dv.backend.to_numpy(dv.toarray()), exp32, strict=True)
            assert float(dv.backend.to_numpy(dv.var()).item()) == 0.0


def test_checked_integer_sum_and_cancelling_offset_moments_cpu_and_gpu() -> None:
    """Enforce signed/unsigned integer `.sum(dtype=...)` range checks and 106-bit `two_sum` cancelling-offset moments."""
    # 1. Signed int64 sum boundary (32768 vs 32769 repeated max-uint32 rows) across CPU & GPU
    row = np.full((1, 65536), 2**32 - 1, dtype=np.uint32)
    x = sscm.SSCMMatrix(row, tile_height=1)
    v = x[np.zeros(32769, dtype=np.int64), :]
    expected = 32769 * 65536 * (2**32 - 1)
    assert int(v.sum()) == expected
    assert int(v[:-1].sum(dtype=np.int64)) == 32768 * 65536 * (2**32 - 1)
    for target_v in (v, v.to("emu"), v.to("emu64")):
        with pytest.raises(OverflowError):
            _ = target_v.sum(dtype=np.int64)

    # 2. Odd-width cancelling additive shift `(a + 10^9) - 1e9` across CPU, transpose, & GPU
    a = np.zeros((2, 3), dtype=np.uint32)
    a[1, 2] = 1
    x_sh = sscm.SSCMMatrix(a + 10**9)
    y_sh = x_sh - 1e9
    np.testing.assert_array_equal(y_sh.toarray(), a)
    for m_chk in (x_sh, y_sh, y_sh.T):
        np.testing.assert_allclose(float(m_chk.var()), 5.0 / 36.0, rtol=1e-10, atol=0.0)
    for dev in ("emu", "emu64"):
        dy = y_sh.to(dev)
        np.testing.assert_allclose(float(dy.backend.to_numpy(dy.var()).item()), 5.0 / 36.0, rtol=1e-10, atol=0.0)

    # 3. Cancelling column scales `x * c - c` with `c = [[2^52, 2^52, 1.0]]` across sum, mean, var (CPU & GPU)
    x_cs = sscm.SSCMMatrix(np.array([[1, 1, 1], [1, 1, 2]], dtype=np.uint32))
    c_cs = np.array([[2.0**52, 2.0**52, 1.0]])
    y_cs = x_cs * c_cs - c_cs
    np.testing.assert_array_equal(y_cs.toarray(), [[0.0, 0.0, 0.0], [0.0, 0.0, 1.0]])
    np.testing.assert_allclose(float(y_cs.sum()), 1.0, rtol=1e-10, atol=0.0)
    np.testing.assert_allclose(float(y_cs.mean()), 1.0 / 6.0, rtol=1e-10, atol=0.0)
    np.testing.assert_allclose(float(y_cs.var()), 5.0 / 36.0, rtol=1e-10, atol=0.0)
    np.testing.assert_allclose(y_cs.T.sum(axis=0), [0.0, 1.0], rtol=1e-10, atol=0.0)
    for dev in ("emu", "emu64"):
        d_cs = y_cs.to(dev)
        np.testing.assert_allclose(float(d_cs.backend.to_numpy(d_cs.sum()).item()), 1.0, rtol=1e-10, atol=0.0)
        np.testing.assert_allclose(float(d_cs.backend.to_numpy(d_cs.mean()).item()), 1.0 / 6.0, rtol=1e-10, atol=0.0)
        np.testing.assert_allclose(float(d_cs.backend.to_numpy(d_cs.var()).item()), 5.0 / 36.0, rtol=1e-10, atol=0.0)


def test_out_of_band_spmm_and_pow_domain_ulp_contract() -> None:
    """Enforce out-of-band single-accumulator SpMM (no `count == 1` regrouping overflow) and `pow` domain ULP bounds."""
    # 1. Out-of-band dense & sparse RHS SpMM across float64 & float32 (CPU & GPU)
    # Note: 1e308 + 2 * (-8.5e307) + 1e308 = -7e307 + 1e308 = 3e307 sequentially, whereas regrouping ones
    # first (1e308 + 1e308 = +inf) would spuriously overflow to +inf.
    x_raw = sscm.SSCMMatrix(np.array([[1, 2, 1]], dtype=np.uint32))
    b64 = np.array([[1e308], [-8.5e307], [1e308]], dtype=np.float64)
    b64_scaled = np.array([[1e8], [-8.5e7], [1e8]], dtype=np.float64)
    exp64 = np.array([[3e307]], dtype=np.float64)
    for lhs64, rhs64 in (
        (x_raw, b64),
        (x_raw.astype(np.float64), b64),
        (x_raw * np.array([[1e300]], dtype=np.float64), b64_scaled),
        (x_raw * np.array([1e300, 1e300, 1e300], dtype=np.float64), b64_scaled),
    ):
        np.testing.assert_allclose(lhs64 @ rhs64, exp64, rtol=1e-12, atol=0.0)
        np.testing.assert_allclose(lhs64 @ sp.csr_matrix(rhs64), exp64, rtol=1e-12, atol=0.0)
    for dev in ("emu", "emu64"):
        d_raw = x_raw.to(dev)
        got_gpu = d_raw.backend.to_numpy(d_raw @ d_raw.backend.asarray(b64))
        np.testing.assert_allclose(got_gpu, exp64, rtol=1e-12, atol=0.0)

    b32 = np.array([[2e38], [-1.5e38], [2e38]], dtype=np.float32)
    exp32 = np.array([[1e38]], dtype=np.float32)
    np.testing.assert_allclose(x_raw.astype(np.float32) @ b32, exp32, rtol=1e-6, atol=0.0)
    np.testing.assert_allclose(x_raw.astype(np.float32) @ sp.csr_matrix(b32), exp32, rtol=1e-6, atol=0.0)

    # 2. `pow_moderate` (`|p * log2(x)| <= 64`) vs `pow_full` (`|p * log2(x)| > 64`) 100-bit mpmath ULP verification
    contract = json.loads((ROOT / "verify" / "numerical_contract.json").read_text(encoding="utf-8"))
    mod_limit = float(contract["float64_elementary"]["pow_moderate"]["max_frac_ulp"])
    mod_int_limit = int(contract["float64_elementary"]["pow_moderate"]["max_int_ulp"])
    assert mod_limit <= 1.50 and mod_int_limit == 1
    x_pow = sscm.SSCMMatrix(np.array([[1]], dtype=np.uint32)) * 44.707993146116443
    got_pow = float((x_pow**8.0).toarray()[0, 0])
    with mp.workdps(50):
        exact = mp.mpf(x_pow.toarray()[0, 0]) ** 8
        rn = float(exact)
        ulp_rn = math.ulp(rn)
        frac_ulp = float(abs(mp.mpf(got_pow) - exact) / mp.mpf(ulp_rn))
    int_ulp = abs(
        int.from_bytes(struct.pack("<d", got_pow), "little") - int.from_bytes(struct.pack("<d", rn), "little")
    )
    assert abs(8.0 * math.log2(44.707993146116443)) <= 64.0
    assert frac_ulp <= mod_limit
    assert int_ulp <= mod_int_limit


def test_0_1_release_review_regressions_grouped_stats_offset_f64_out_buffer_and_emu_scalar(tmp_path: Path) -> None:
    """Cover all computational and API items from the 0.1 release review (`REVIEW.md` §§1–4):
    1. `group_mean_var` high-count / near-constant cancellation invariance across groups, offsets, and corrections.
    2. `group_reduce` output-flag invariance (`nnz=True/False`, `sum=True/False`, `sumsq=True/False`) under cancellation.
    3. Offset-bearing views strictly promote to `float64` (preserving prior Layer-1 `float32` rounding) and reject
       explicit `float32` casts across constructors, `astype`, `vstack`, `hstack`, GPU devices, and corrupt I/O.
    4. Checked `out=` integer reduction destinations validate bounds before writing and leave `out` untouched on error.
    5. `EmuBackend` 0-d scalar reductions (`shape == ()` when `keepdims=False`, `(1, 1)` when `keepdims=True`).
    6. Integer scaling of `float32` views (`X_f32 * 2`, `X_f32 / 2`) preserves `float32`.
    """
    # 1. Grouped variance matches axis=0 variance on high raw counts & shifted offsets for correction in (0, 1)
    x_hi = sscm.SSCMMatrix(np.array([[2**26, 2**32 - 2], [2**26 + 1, 2**32 - 1]], dtype=np.uint32))
    for corr in (0, 1):
        exp_m, exp_v = x_hi.mean_var(axis=0, correction=corr)
        gm, gv, gn = x_hi.group_mean_var([0, 0], 1, correction=corr)
        np.testing.assert_array_equal(gn, [2])
        np.testing.assert_allclose(gm[0], exp_m, rtol=1e-12, atol=0.0)
        np.testing.assert_allclose(gv[0], exp_v, rtol=1e-12, atol=0.0)

    x_sh3 = sscm.SSCMMatrix(np.array([[10**9], [10**9], [10**9 + 1]], dtype=np.uint32)) - 1e9
    for corr in (0, 1):
        exp_m3, exp_v3 = x_sh3.mean_var(axis=0, correction=corr)
        gm3, gv3, gn3 = x_sh3.group_mean_var([0, 0, 0], 1, correction=corr)
        np.testing.assert_array_equal(gn3, [3])
        np.testing.assert_allclose(gm3[0], exp_m3, rtol=1e-10, atol=0.0)
        np.testing.assert_allclose(gv3[0], exp_v3, rtol=1e-10, atol=0.0)

    # 2. `group_reduce` output-flag invariance under severe cancellation (`10^9 - 1e9` and `x * 2^52 - 2^52`)
    for y_can, exp_nnz, exp_s1, exp_s2 in (
        (sscm.SSCMMatrix(np.array([[10**9], [10**9 + 1]], dtype=np.uint32)) - 1e9, [[1]], [[1.0]], [[1.0]]),
        (
            sscm.SSCMMatrix(np.array([[1, 1], [1, 2]], dtype=np.uint32)) * np.array([[2.0**52, 1.0]])
            - np.array([[2.0**52, 1.0]]),
            [[0, 1]],
            [[0.0, 1.0]],
            [[0.0, 1.0]],
        ),
    ):
        full = y_can.group_reduce([0, 0], 1, nnz=True, sum=True, sumsq=True)
        np.testing.assert_array_equal(full["nnz"], exp_nnz)
        np.testing.assert_allclose(full["sum"], exp_s1, rtol=1e-12, atol=0.0)
        np.testing.assert_allclose(full["sumsq"], exp_s2, rtol=1e-12, atol=0.0)
        for flags in (
            dict(nnz=False, sum=True, sumsq=True),
            dict(nnz=False, sum=False, sumsq=True),
            dict(nnz=True, sum=False, sumsq=True),
            dict(nnz=False, sum=True, sumsq=False),
        ):
            sub_red = y_can.group_reduce([0, 0], 1, **flags)
            for k_f, want_f in flags.items():
                if want_f:
                    np.testing.assert_array_equal(sub_red[k_f], full[k_f])

    # 3. Offset-bearing views promote to `float64`, preserve prior Layer-1 `float32` rounding, & reject `float32` casts
    x01 = sscm.SSCMMatrix(np.array([[0], [1]], dtype=np.uint32))
    v_off = x01 + 2.0**24
    assert v_off.dtype == np.dtype("float64")
    for bad_fn in (
        lambda: v_off.astype(np.float32),
        lambda: sscm.SSCMMatrix(v_off, dtype=np.float32),
        lambda: x01.add_offset(sscm.LowRankOffset.from_scalar(2, 1, 1.0), dtype=np.float32),
        lambda: sscm.vstack([x01.astype(np.float32), v_off], dtype=np.float32),
        lambda: sscm.hstack([x01.astype(np.float32), v_off], dtype=np.float32),
        lambda: v_off.to("emu").astype(np.float32),
    ):
        with pytest.raises(ValueError, match="float64"):
            _ = bad_fn()

    # Layer-1 float32 rounding before addition is preserved, while combined offset view is float64 and 100% consistent
    x_hi_l1 = sscm.SSCMMatrix(np.array([[2**24], [2**24 + 1]], dtype=np.uint32)).astype(np.float32) + 1.0
    assert x_hi_l1.dtype == np.dtype("float64")
    np.testing.assert_array_equal(x_hi_l1.toarray(), np.array([[2**24 + 1.0], [2**24 + 1.0]], dtype=np.float64))
    assert float(x_hi_l1.var()) == 0.0
    np.testing.assert_array_equal(x_hi_l1 @ np.ones((1, 1)), x_hi_l1.toarray())

    v_small = x01.astype(np.float32) * np.float32(1e-8) + np.float32(1.0)
    assert v_small.dtype == np.dtype("float64")
    exp_small = np.array([[1.0], [float(np.float32(1e-8)) + 1.0]], dtype=np.float64)
    np.testing.assert_array_equal(v_small.toarray(), exp_small, strict=True)
    np.testing.assert_array_equal(v_small.astype(np.float64).toarray(), exp_small, strict=True)
    np.testing.assert_allclose(v_small @ np.ones((1, 1)), exp_small, rtol=0.0, atol=0.0)

    # Tampered HDF5 pipeline claiming has_offset=True with dtype="float32" is rejected with CorruptFormatError
    import h5py

    p_bad_h5 = tmp_path / "tampered_f32_offset.h5ad"
    sscm.write(p_bad_h5, v_off, overwrite=True)
    with h5py.File(p_bad_h5, "a") as f_h5:
        f_h5["X/pipeline"].attrs["dtype"] = "float32"
    with pytest.raises(sscm.CorruptFormatError, match="float64"):
        _ = sscm.read(p_bad_h5, elem="X")

    # 4. Narrow integer `out=` destination buffers raise OverflowError BEFORE writing (leaving `out` unchanged)
    x_sum = sscm.SSCMMatrix(np.array([[200, 100]], dtype=np.uint32))
    for axis, sentinel in ((None, np.array(77, dtype=np.uint8)), (1, np.array([77], dtype=np.uint8))):
        out_buf = sentinel.copy()
        with pytest.raises(OverflowError):
            _ = x_sum.sum(axis=axis, dtype=np.uint64, out=out_buf)
        np.testing.assert_array_equal(out_buf, sentinel, strict=True)
        with pytest.raises(OverflowError):
            _ = x_sum.sum(axis=axis, out=out_buf)
        np.testing.assert_array_equal(out_buf, sentinel, strict=True)

    # Valid `out=` integer buffer succeeds cleanly
    out_ok = np.zeros((), dtype=np.uint16)
    ret_ok = x_sum.sum(out=out_ok)
    assert ret_ok is out_ok and int(out_ok) == 300

    # 5. Emulator global reductions return 0-d scalars (`shape == ()`) when `keepdims=False`
    for dev in ("emu", "emu64"):
        dm = sscm.SSCMMatrix(np.array([[1, 2], [3, 4]], dtype=np.uint32)).to(dev)
        for fn in (dm.sum, dm.mean, dm.var, dm.std):
            r0 = fn()
            r2 = fn(keepdims=True)
            assert np.shape(r0) == ()
            assert np.shape(r2) == (1, 1)

    # 6. Integer scaling of `float32` views preserves `float32`
    xf = sscm.SSCMMatrix(np.array([[1, 2]], dtype=np.uint32)).astype(np.float32)
    for dt_int in (int, np.int8, np.int32, np.int64, np.uint32):
        assert (xf * dt_int(2)).dtype == np.dtype("float32")
        assert (xf / dt_int(2)).dtype == np.dtype("float32")

    # 7. Permuted / reordered views evaluate out-of-band products in logical column order (`0 .. N_out - 1`)
    big = 2.0**1023
    rhs_d = np.array([[big], [-big / 2.0], [big]], dtype=np.float64)
    rhs_s = sp.csr_matrix(rhs_d)
    for th in (1, 4):
        direct = sscm.SSCMMatrix(np.array([[1, 2, 1]], dtype=np.uint32), tile_height=th)
        permuted = sscm.SSCMMatrix(np.array([[1, 1, 2]], dtype=np.uint32), tile_height=th)[:, [0, 2, 1]]
        np.testing.assert_array_equal(direct.toarray(), permuted.toarray(), strict=True)
        np.testing.assert_array_equal(direct @ rhs_d, [[big]])
        np.testing.assert_array_equal(permuted @ rhs_d, [[big]])
        np.testing.assert_array_equal(direct @ rhs_s, [[big]])
        np.testing.assert_array_equal(permuted @ rhs_s, [[big]])
        # Symmetric LHS out-of-band scale (`2 * 2^1022 = 2^1023` finite!) with in-band RHS `[[2], [-1], [2]]`
        big_lhs = 2.0**1022
        rhs_unit = np.array([[2.0], [-1.0], [2.0]], dtype=np.float64)
        np.testing.assert_array_equal((permuted * big_lhs) @ rhs_unit, [[big]])
        np.testing.assert_array_equal((permuted * big_lhs) @ sp.csr_matrix(rhs_unit), [[big]])
        # Duplicate logical columns `[0, 1, 0]` on `[1, 2]` -> logical `[1, 2, 1]`
        dup_perm = sscm.SSCMMatrix(np.array([[1, 2]], dtype=np.uint32), tile_height=th)[:, [0, 1, 0]]
        np.testing.assert_array_equal(dup_perm @ rhs_d, [[big]])
        np.testing.assert_array_equal(dup_perm @ rhs_s, [[big]])
    for dev in ("emu", "emu64"):
        d_perm = sscm.SSCMMatrix(np.array([[1, 1, 2]], dtype=np.uint32))[:, [0, 2, 1]].to(dev)
        np.testing.assert_array_equal(d_perm.backend.to_numpy(d_perm @ d_perm.backend.asarray(rhs_d)), [[big]])


def test_rc_review_stacked_moments_integer_reductions_and_sparse_products() -> None:
    """Permanent regressions for stacked (`vstack`) moments, integer `dtype=`/`out=` casts, OOB SpGEMM/transpose/offsets, and duplicate COO operands."""
    # 1. Stacked matrix statistics (`vstack`) across CPU, `emu`, and `emu64`
    one = sscm.SSCMMatrix(np.array([[1]], dtype=np.uint32))
    for a, b, bottom in (
        (one * (2.0**54) - (2.0**54), one, 1.0),
        (sscm.SSCMMatrix(np.array([[2**26]], dtype=np.uint32)) - float(2**26), one * 1.0e-8, 1.0e-8),
    ):
        y = sscm.vstack([a, b])
        expected = np.array([[0.0], [bottom]], dtype=np.float64)
        np.testing.assert_array_equal(y.toarray(), expected)
        if bottom == 1.0:
            gm, gv, gn = y.group_mean_var([0, 0], 1)
            assert int(gn.item()) == 2 and float(gm.item()) == 0.5 and float(gv.item()) == 0.25
            assert float(y.group_reduce([0, 0], 1)["sumsq"].item()) == 1.0
            assert float(y.reduce(col_sumsq=True)["col_sumsq"].item()) == 1.0
        for dev in ("cpu", "emu", "emu64"):
            yd = y if dev == "cpu" else y.to(dev)
            to_np = (lambda z: np.asarray(z)) if dev == "cpu" else yd.backend.to_numpy
            np.testing.assert_allclose(to_np(yd.sum(axis=0)), expected.sum(0), rtol=1e-10, atol=0.0)
            np.testing.assert_allclose(to_np(yd.mean(axis=0)), expected.mean(0), rtol=1e-10, atol=0.0)
            np.testing.assert_allclose(to_np(yd.var()), expected.var(), rtol=1e-10, atol=0.0)
            np.testing.assert_allclose(to_np(yd.var(axis=0)), expected.var(0), rtol=1e-10, atol=0.0)
            mv_m, mv_v = yd.mean_var(0)
            np.testing.assert_allclose(to_np(mv_m), expected.mean(0), rtol=1e-10, atol=0.0)
            np.testing.assert_allclose(to_np(mv_v), expected.var(0), rtol=1e-10, atol=0.0)

    y_ord = sscm.vstack(
        [
            sscm.SSCMMatrix(np.array([[10**9]], dtype=np.uint32)) * 3.0 - 3.0e9,
            sscm.SSCMMatrix(np.array([[0], [0], [1]], dtype=np.uint32)),
        ]
    )
    np.testing.assert_allclose(y_ord.var(axis=0), [3.0 / 16.0], rtol=1e-10, atol=0.0)

    # 2. Explicit narrow integer `dtype=` on `mean`, `nanmean`, `var`, `std` checks bounds before touching `out=`
    x_int = sscm.SSCMMatrix(np.array([[0, 600]], dtype=np.uint32))
    for op_name in ("mean", "var", "std"):
        fn = getattr(x_int, op_name)
        for axis, sentinel in ((None, np.array(91, dtype=np.uint8)), (1, np.array([91], dtype=np.uint8))):
            out_buf = sentinel.copy()
            with pytest.raises(OverflowError):
                _ = fn(axis=axis, out=out_buf)
            np.testing.assert_array_equal(out_buf, sentinel, strict=True)
            with pytest.raises(OverflowError):
                _ = fn(axis=axis, dtype=np.uint8)
            with pytest.raises(OverflowError):
                _ = fn(axis=axis, dtype=np.uint8, out=out_buf)
            np.testing.assert_array_equal(out_buf, sentinel, strict=True)
    with pytest.raises(OverflowError):
        _ = x_int.nanmean(axis=1, dtype=np.uint8)
    for dev in ("emu", "emu64"):
        with pytest.raises(OverflowError):
            _ = x_int.to(dev).mean(axis=1, dtype=np.uint8)

    # 3. Out-of-band `matmul_sparse_csr`, unsorted CSR rows, stacked transposes, and unfactored offsets
    for dt, exp_p in ((np.float32, 127), (np.float64, 1023)):
        big = 2.0**exp_p
        w_sp = sp.csr_matrix(np.array([[big], [-big / 2.0], [big]], dtype=dt))
        for view in (
            sscm.SSCMMatrix(np.array([[1, 1, 2]], dtype=np.uint32))[:, [0, 2, 1]].astype(dt),
            sscm.SSCMMatrix(np.array([[1, 2]], dtype=np.uint32))[:, [0, 1, 0]].astype(dt),
        ):
            np.testing.assert_array_equal(view @ w_sp, np.array([[big]], dtype=dt))
            np.testing.assert_array_equal(view.matmul_sparse_csr(w_sp).toarray(), np.array([[big]], dtype=dt))

    big64 = 2.0**1023
    x_stack = sscm.vstack(
        [
            sscm.SSCMMatrix(np.array([[1]], dtype=np.uint32)),
            sscm.SSCMMatrix(np.array([[1], [1]], dtype=np.uint32)) * 2.0,
        ]
    )
    rhs_stack = np.array([big64, -big64 / 2.0, -big64 / 2.0], dtype=np.float64)
    for dev in ("cpu", "emu", "emu64"):
        xs = x_stack if dev == "cpu" else x_stack.to(dev)
        got_s = xs.T @ (rhs_stack if dev == "cpu" else xs.backend.asarray(rhs_stack))
        got_np = np.asarray(got_s) if dev == "cpu" else xs.backend.to_numpy(got_s)
        np.testing.assert_array_equal(got_np, [-big64])

    x_col = sscm.SSCMMatrix(np.array([[1], [2], [1]], dtype=np.uint32))
    w_unsorted = sp.csr_matrix(([big64, big64, -big64 / 2.0], [0, 2, 1], [0, 3]), shape=(1, 3))
    np.testing.assert_array_equal(w_unsorted @ x_col, [[big64]])
    np.testing.assert_array_equal(x_col.rmatmul_sparse_csr(w_unsorted).toarray(), [[big64]])

    x_off = sscm.SSCMMatrix(np.array([[2]], dtype=np.uint32)) - 1.0
    np.testing.assert_array_equal(x_off @ np.array([big64]), [big64])
    np.testing.assert_array_equal(x_off @ sp.csr_matrix([[big64]]), [[big64]])

    # 4. Duplicate narrow-integer sparse operands widen to `float64` before duplicate coalescing; invalid output `dtype=` rejected
    for kind in ("coo", "csr", "csc"):
        for dt_in, a_v, b_v in ((np.uint8, 200, 100), (np.int8, 100, 100), (np.uint32, 2**32 - 1, 1)):
            if kind == "coo":
                w_dup = sp.coo_matrix((np.array([a_v, b_v], dtype=dt_in), ([0, 0], [0, 0])), shape=(1, 1))
            elif kind == "csr":
                w_dup = sp.csr_matrix((np.array([a_v, b_v], dtype=dt_in), [0, 0], [0, 2]), shape=(1, 1))
            else:
                w_dup = sp.csc_matrix((np.array([a_v, b_v], dtype=dt_in), [0, 0], [0, 2]), shape=(1, 1))
            exp_sum = float(a_v + b_v)
            assert float((one @ w_dup).item()) == exp_sum
            assert float((w_dup @ one).item()) == exp_sum
            assert float(one.matmul_sparse_csr(w_dup).toarray().item()) == exp_sum
            assert float(one.rmatmul_sparse_csr(w_dup).toarray().item()) == exp_sum

    w_ok = sp.csr_matrix([[300.0]])
    for bad_dt in (np.uint8, np.int8, np.bool_, np.int32, np.float16):
        for mname in ("matmul_sparse", "rmatmul_sparse", "matmul_sparse_csr", "rmatmul_sparse_csr"):
            with pytest.raises(TypeError, match="Unsupported sparse matrix multiplication output dtype"):
                _ = getattr(one, mname)(w_ok, dtype=bad_dt)


def test_cross_partition_expansion_expm1_bases_and_policy_boundaries() -> None:
    """Permanent regressions for `c5f2b0b` review findings and policy boundaries:
    1. Streaming Shewchuk partial-expansion sums/means across chunk & partition boundaries (`[big, small, -big]`),
       both offset-bearing and signed Layer-1 views, across CPU, `emu`, and `emu64`.
    2. Base-aware `OP_EXPM1` (`base=2`, `base=e`, `base=10`) interval bounds on both sides of the fast-path threshold.
    3. C11 truncation-toward-zero integer reduction boundaries (`255.5` vs `256.0`, `-0.5` vs `-1.0`), `float32`
       duplicate sparse slot target-precision evaluation, 1D sparse `ValueError`, and GPU sparse `TypeError`.
    """
    # 1. Cross-partition & signed-Layer-1 `[big, small, -big]` residual preservation
    for big, small in ((2.0**54, 1.0), (1.0e9, 0.1), (1.0e9, 1.0e-8), (1.0, 1.0e-16)):
        a_off = sscm.SSCMMatrix(np.array([[0], [0]], dtype=np.uint32)) + np.array([[big], [small]])
        b_neg = sscm.SSCMMatrix(np.array([[1]], dtype=np.uint32)) * (-float(big))
        a_sig = sscm.SSCMMatrix(np.array([[1], [1]], dtype=np.uint32)) * np.array([[big], [small]])
        direct_sig = sscm.SSCMMatrix(np.array([[1], [1], [1]], dtype=np.uint32)) * np.array([[big], [small], [-big]])
        for mat in (sscm.vstack([a_off, b_neg]), sscm.vstack([a_sig, b_neg]), direct_sig):
            exact_s = math.fsum(mat.toarray().ravel())
            assert exact_s == small
            exp_m = exact_s / 3.0
            assert float(mat.sum()) == exact_s
            assert float(mat.group_reduce([0, 0, 0], 1)["sum"].item()) == exact_s
            gm, _, gcnt = mat.group_mean_var([0, 0, 0], 1)
            assert int(gcnt.item()) == 3
            np.testing.assert_allclose(gm, [[exp_m]], rtol=1e-10, atol=0.0)
            for dev in ("cpu", "emu", "emu64"):
                md = mat if dev == "cpu" else mat.to(dev)
                to_np = (lambda z: np.asarray(z)) if dev == "cpu" else md.backend.to_numpy
                np.testing.assert_allclose(to_np(md.sum(axis=0)), [exact_s], rtol=1e-10, atol=0.0)
                np.testing.assert_allclose(to_np(md.mean(axis=0)), [exp_m], rtol=1e-10, atol=0.0)
                mv_m, _ = md.mean_var(axis=0)
                np.testing.assert_allclose(to_np(mv_m), [exp_m], rtol=1e-10, atol=0.0)
                # Transposed axis=1 parity
                mdt = md.T
                np.testing.assert_allclose(to_np(mdt.sum(axis=1)), [exact_s], rtol=1e-10, atol=0.0)
                mv_mt, _ = mdt.mean_var(axis=1)
                np.testing.assert_allclose(to_np(mv_mt), [exp_m], rtol=1e-10, atol=0.0)

    # 2. Base-aware `expm1(base=...)` fast-path eligibility and sequential OOB fallback (`base in {None, 2, 10}`)
    for base_v, in_cnt, out_cnt, scale_rhs in ((None, 50, 500, 1.0e80), (2, 100, 500, 1.0e150), (10, 50, 200, 1.0e108)):
        m_in = sscm.SSCMMatrix(np.array([[in_cnt]], dtype=np.uint32)).expm1(base=base_v)
        m_out = sscm.SSCMMatrix(np.array([[out_cnt]], dtype=np.uint32)).expm1(base=base_v)
        assert m_in._in_matmul_band(np.dtype("float64")) is True
        assert m_out._in_matmul_band(np.dtype("float64")) is False

        y_two = sscm.SSCMMatrix(np.array([[out_cnt], [out_cnt]], dtype=np.uint32)).expm1(base=base_v)
        stacked = sscm.vstack([-m_out, y_two])
        rhs = np.full((3, 1), scale_rhs, dtype=np.float64)
        col_vals = stacked.toarray()[:, 0]
        want = 0.0
        for cv in col_vals:
            want += float(cv) * scale_rhs
        assert math.isfinite(want)
        np.testing.assert_array_equal(stacked.T @ rhs, [[want]])
        np.testing.assert_array_equal(stacked.T @ sp.csr_matrix(rhs), [[want]])
        np.testing.assert_array_equal(stacked.T.matmul_sparse_csr(sp.csr_matrix(rhs)).toarray(), [[want]])
        for dev in ("emu", "emu64"):
            d_st = stacked.T.to(dev)
            np.testing.assert_array_equal(d_st.backend.to_numpy(d_st @ d_st.backend.asarray(rhs)), [[want]])

        perm_m = sscm.SSCMMatrix(np.array([[out_cnt, out_cnt, out_cnt]], dtype=np.uint32)).expm1(base=base_v)[
            :, [0, 2, 1]
        ]
        rhs_p = np.array([[scale_rhs], [-scale_rhs], [scale_rhs]], dtype=np.float64)
        w_p = sp.csr_matrix(rhs_p)
        exp_p = float(perm_m.toarray()[0, 0]) * scale_rhs
        assert math.isfinite(exp_p)
        np.testing.assert_array_equal(perm_m @ w_p, [[exp_p]])
        np.testing.assert_array_equal(perm_m.matmul_sparse_csr(w_p).toarray(), [[exp_p]])

    # 3a. C11 truncation-toward-zero integer reduction boundaries (`255.5 -> 255` vs `256.0 -> OverflowError`,
    #     `-0.5 -> 0` vs `-1.0 -> OverflowError`)
    x_255_5 = sscm.SSCMMatrix(np.array([[255, 256]], dtype=np.uint32))
    out_u8 = np.array([91], dtype=np.uint8)
    assert int(x_255_5.mean(axis=1, dtype=np.uint8)[0]) == 255
    assert int(x_255_5.mean(axis=1, out=out_u8)[0]) == 255
    assert int(x_255_5.nanmean(dtype=np.uint8)) == 255
    x_256 = sscm.SSCMMatrix(np.array([[256, 256]], dtype=np.uint32))
    out_u8_hi = np.array([91], dtype=np.uint8)
    with pytest.raises(OverflowError):
        _ = x_256.mean(axis=1, dtype=np.uint8, out=out_u8_hi)
    assert int(out_u8_hi[0]) == 91

    x_neg_half = sscm.SSCMMatrix(np.array([[0, 1]], dtype=np.uint32)) - 1.0
    out_u8_z = np.array([91], dtype=np.uint8)
    assert int(x_neg_half.mean(axis=1, dtype=np.uint8)[0]) == 0
    assert int(x_neg_half.mean(axis=1, out=out_u8_z)[0]) == 0
    x_neg_one = sscm.SSCMMatrix(np.array([[0, 0]], dtype=np.uint32)) - 1.0
    out_u8_neg = np.array([91], dtype=np.uint8)
    with pytest.raises(OverflowError):
        _ = x_neg_one.mean(axis=1, dtype=np.uint8, out=out_u8_neg)
    assert int(out_u8_neg[0]) == 91

    # 3b. `float32` duplicate sparse slots evaluate in product precision (`inf` in `float32`, `2^127` in `float64`)
    v_f32 = sscm.SSCMMatrix(np.array([[1]], dtype=np.uint32), dtype=np.float32) * np.float32(0.5)
    dup_f32 = sp.coo_matrix((np.array([2.0**127, 2.0**127], dtype=np.float32), ([0, 0], [0, 0])), shape=(1, 1))
    with np.errstate(over="ignore"):
        assert np.isinf((v_f32 @ dup_f32).item())
        assert np.isinf(v_f32.matmul_sparse_csr(dup_f32).toarray().item())
    assert float(v_f32.matmul_sparse(dup_f32, dtype=np.float64).item()) == 2.0**127

    # 3c. 1D `scipy.sparse` arrays raise `ValueError`; sparse operands on `DeviceSSCMMatrix` raise `TypeError`
    x_2x3 = sscm.SSCMMatrix(np.array([[1, 2, 3], [2, 1, 3]], dtype=np.uint32))
    w_1d = sp.csr_array([1.0, 0.0, 3.0])
    with pytest.raises(ValueError, match="2D scipy.sparse operand"):
        _ = x_2x3 @ w_1d
    with pytest.raises(ValueError, match="2D scipy.sparse operand"):
        _ = w_1d @ x_2x3.T
    for dev in ("emu", "emu64"):
        dx = x_2x3.to(dev)
        with pytest.raises(TypeError, match="dense 1D or 2D array"):
            _ = dx @ sp.csr_matrix([[1.0], [0.0], [3.0]])
        with pytest.raises(TypeError, match="dense 1D or 2D array"):
            _ = sp.csr_matrix([[1.0, 2.0]]) @ dx


def test_release_review_f32_spgemm_signed_totals_and_transposed_clipping() -> None:
    """Permanent regressions for `a4eddc0` review findings:
    1. `float32` coalesced sparse operand rounding parity between dense `@` and CSR `matmul_sparse_csr` / `rmatmul_sparse_csr`
       (including nonzero pattern `nnz == 0` and explicit `dtype=np.float32` on offset-bearing views).
    2. Signed / cancelling whole-matrix totals (`sum()`, `mean()`), fused `reduce(...)`, and multi-level offset `group_reduce`.
    3. Orientation-invariant `group_reduce` clipping on `0.0` and negative caps (`EVAL_RAW` & transformed views, 1D & 2D caps).
    """
    # 1. Float32 duplicate sparse operand coefficient rounding parity (`2**24 + 1 -> 2**24`, `[0.1, 0.2, -0.3] -> 0`)
    x_f32 = sscm.SSCMMatrix(np.array([[1, 1]], dtype=np.uint32), dtype=np.float32)
    for vals in (
        np.array([2.0**24, 1.0, -(2.0**24)], dtype=np.float32),
        np.array([0.1, 0.2, -0.3], dtype=np.float32),
    ):
        for w in (
            sp.coo_matrix((vals, ([0, 0, 1], [0, 0, 0])), shape=(2, 1)),
            sp.csr_array((vals, [0, 0, 0], [0, 2, 3]), shape=(2, 1)),
            sp.csc_matrix((vals, [0, 0, 1], [0, 3]), shape=(2, 1)),
        ):
            d_r = x_f32 @ w
            s_r = x_f32.matmul_sparse_csr(w)
            d_l = w.T @ x_f32.T
            s_l = x_f32.T.rmatmul_sparse_csr(w.T)
            assert d_r.dtype == s_r.dtype == d_l.dtype == s_l.dtype == np.dtype("float32")
            assert float(d_r.item()) == 0.0 and float(s_r.toarray().item()) == 0.0 and s_r.nnz == 0
            assert float(d_l.item()) == 0.0 and float(s_l.toarray().item()) == 0.0 and s_l.nnz == 0

    w_24 = sp.coo_matrix((np.array([2.0**24, 1.0, -(2.0**24)], dtype=np.float32), ([0, 0, 1], [0, 0, 0])), shape=(2, 1))
    assert float(x_f32.matmul_sparse(w_24, dtype=np.float64).item()) == 1.0
    x_off = sscm.SSCMMatrix(np.array([[1, 1]], dtype=np.uint32)) - 0.5
    assert float(x_off.matmul_sparse(w_24, dtype=np.float64).item()) == 0.5
    assert float(x_off.matmul_sparse(w_24, dtype=np.float32).item()) == 0.0
    assert float(x_off.T.rmatmul_sparse(w_24.T, dtype=np.float32).item()) == 0.0

    # 2. Signed whole-matrix totals (`sum()`, `mean()`), fused `reduce`, transposed `group_reduce`, and 3-level `>106`-bit offset sum
    for big, small in ((2.0**54, 1.0), (1.0e9, 0.1)):
        x_tot = (
            sscm.SSCMMatrix(np.array([[1, 1], [1, 0]], dtype=np.uint32))
            * np.array([big, small])
            * np.array([[1.0], [-1.0]])
        )
        target = math.fsum(x_tot.toarray().ravel())
        for dev in ("cpu", "emu", "emu64"):
            xd = x_tot if dev == "cpu" else x_tot.to(dev)
            to_np = (lambda z: np.asarray(z)) if dev == "cpu" else xd.backend.to_numpy
            np.testing.assert_allclose(to_np(xd.sum()), target, rtol=1e-10, atol=0.0)
            np.testing.assert_allclose(to_np(xd.T.sum()), target, rtol=1e-10, atol=0.0)
            np.testing.assert_allclose(to_np(xd.mean()), target / 4.0, rtol=1e-10, atol=0.0)
            np.testing.assert_allclose(to_np(xd.T.mean()), target / 4.0, rtol=1e-10, atol=0.0)

        row_sig = sscm.SSCMMatrix(np.array([[1, 1, 1]], dtype=np.uint32)) * np.array([big, small, -big])
        v_tr = row_sig.T
        np.testing.assert_allclose(v_tr.reduce(col_sum=True)["col_sum"], [small], rtol=1e-10, atol=0.0)
        np.testing.assert_allclose(v_tr.group_reduce([0, 0, 0], 1)["sum"], [[small]], rtol=1e-10, atol=0.0)
        np.testing.assert_allclose(
            v_tr.group_reduce([0, 0, 0], 1, clip_hi=np.array([2.0 * big]))["sum"], [[small]], rtol=1e-10, atol=0.0
        )

    for e_pow in (55, 85, 110):
        b_lvl = 2.0**e_pow
        terms = [b_lvl, 1.0, 2.0**-20, -b_lvl, -1.0, 2.0**-50]
        v_lvl = sscm.SSCMMatrix(np.zeros((len(terms), 1), dtype=np.uint32)) + np.array(terms)[:, None]
        ex_lvl = math.fsum(terms)
        assert float(v_lvl.sum(0).item()) == ex_lvl
        assert float(v_lvl.group_reduce([0] * len(terms), 1)["sum"].item()) == ex_lvl

    # 3. Grouped clipping preserves structural pattern on transposes across zero, negative, and per-group caps
    sym = sscm.SSCMMatrix(np.array([[0, 1], [1, 0]], dtype=np.uint32))
    for lim in (1.0, 0.0, -1.0):
        cap_1d = np.full(2, lim, dtype=np.float64)
        d_gr = sym.group_reduce([0, 0], 1, clip_hi=cap_1d)
        t_gr = sym.T.group_reduce([0, 0], 1, clip_hi=cap_1d)
        for key, ref_v in (("nnz", 1), ("sum", lim), ("sumsq", lim * lim)):
            np.testing.assert_array_equal(d_gr[key], [[ref_v, ref_v]])
            np.testing.assert_array_equal(t_gr[key], d_gr[key])

    cap_2d = np.array([[0.0, -1.5], [-0.5, 2.0]], dtype=np.float64)
    asym = sscm.SSCMMatrix(np.array([[0, 2, 1], [3, 0, 0], [1, 4, 0]], dtype=np.uint32))
    asym_t_equiv = sscm.SSCMMatrix(asym.toarray().T).T
    codes_3 = np.array([0, 1, 0], dtype=np.int32)
    for view_a, view_b in (
        (asym, asym_t_equiv),
        (asym.astype(np.float64), asym_t_equiv.astype(np.float64)),
        (asym.astype(np.float32), asym_t_equiv.astype(np.float32)),
        (asym * 0.5, asym_t_equiv * 0.5),
    ):
        ga = view_a.group_reduce(codes_3, 2, clip_hi=cap_2d[:, :3] if cap_2d.shape[1] >= 3 else np.resize(cap_2d, (2, 3)), clip_per_group=True)
        gb = view_b.group_reduce(codes_3, 2, clip_hi=cap_2d[:, :3] if cap_2d.shape[1] >= 3 else np.resize(cap_2d, (2, 3)), clip_per_group=True)
        for k_out in ("nnz", "sum", "sumsq"):
            np.testing.assert_allclose(ga[k_out], gb[k_out], rtol=1e-12, atol=0.0)


def test_metamorphic_representation_orientation_partition_and_format_invariance() -> None:
    """Metamorphic invariance suite holding mathematical inputs fixed while varying representation,
    orientation (`.T`), `vstack` partitioning, 1-group vs axis reductions, and dense vs CSR sparse product formats.
    """
    rng = np.random.default_rng(20261227)
    R, C = 17, 13
    counts_u32 = rng.integers(0, 8, size=(R, C), dtype=np.uint32)
    counts_u32[rng.random((R, C)) < 0.55] = 0
    r_fac = rng.choice(np.array([-2.0**40, -1.5, 0.25, 1.0, 2.0**40], dtype=np.float64), size=(R, 1))
    c_fac = rng.choice(np.array([-0.5, 0.125, 1.0, 3.0], dtype=np.float64), size=(1, C))
    dense_exact = counts_u32.astype(np.float64) * r_fac * c_fac

    perm_c = rng.permutation(C)
    inv_c = np.argsort(perm_c)

    # Four representations of the exact same mathematical matrix `dense_exact`:
    rep_scaled = sscm.SSCMMatrix(counts_u32, tile_height=1) * r_fac * c_fac
    rep_perm = (sscm.SSCMMatrix(counts_u32[:, perm_c], tile_height=4) * r_fac * c_fac[:, perm_c])[:, inv_c]
    rep_offset = sscm.SSCMMatrix(np.zeros((R, C), dtype=np.uint32)).add_offset(
        sscm.LowRankOffset(dense_exact, np.eye(C, dtype=np.float64))
    )
    rep_stack = sscm.vstack([rep_scaled[:7], rep_offset[7:12], rep_perm[12:]])
    rep_trans = (sscm.SSCMMatrix(counts_u32.T, tile_height=4) * c_fac.T * r_fac.T).T

    exact_tot = math.fsum(dense_exact.ravel())
    exact_cs = np.array([math.fsum(dense_exact[:, j]) for j in range(C)], dtype=np.float64)
    exact_rs = np.array([math.fsum(dense_exact[i, :]) for i in range(R)], dtype=np.float64)
    one_grp = np.zeros(R, dtype=np.int32)

    for rep in (rep_scaled, rep_perm, rep_offset, rep_stack, rep_trans):
        np.testing.assert_array_equal(rep.toarray(), dense_exact)
        # Orientation & fused/1-group equivalence
        np.testing.assert_allclose(rep.sum(), exact_tot, rtol=1e-12, atol=0.0)
        np.testing.assert_allclose(rep.T.sum(), exact_tot, rtol=1e-12, atol=0.0)
        np.testing.assert_allclose(rep.mean(), exact_tot / (R * C), rtol=1e-12, atol=0.0)
        np.testing.assert_allclose(rep.T.mean(), exact_tot / (R * C), rtol=1e-12, atol=0.0)
        np.testing.assert_allclose(rep.var(), rep.T.var(), rtol=1e-11, atol=0.0)
        np.testing.assert_allclose(rep.sum(axis=0), exact_cs, rtol=1e-12, atol=0.0)
        np.testing.assert_allclose(rep.T.sum(axis=1), exact_cs, rtol=1e-12, atol=0.0)
        np.testing.assert_allclose(rep.sum(axis=1), exact_rs, rtol=1e-12, atol=0.0)
        np.testing.assert_allclose(rep.T.sum(axis=0), exact_rs, rtol=1e-12, atol=0.0)

        red = rep.reduce(row_sum=True, col_sum=True, col_sumsq=True)
        np.testing.assert_allclose(red["row_sum"], exact_rs, rtol=1e-12, atol=0.0)
        np.testing.assert_allclose(red["col_sum"], exact_cs, rtol=1e-12, atol=0.0)

        gr1 = rep.group_reduce(one_grp, 1)
        np.testing.assert_allclose(gr1["sum"][0], exact_cs, rtol=1e-12, atol=0.0)
        np.testing.assert_allclose(gr1["sumsq"][0], red["col_sumsq"], rtol=1e-11, atol=0.0)
        mv_m, mv_v = rep.mean_var(axis=0)
        gm_m, gm_v, _ = rep.group_mean_var(one_grp, 1)
        np.testing.assert_allclose(gm_m[0], mv_m, rtol=1e-12, atol=0.0)
        np.testing.assert_allclose(gm_v[0], mv_v, rtol=1e-11, atol=0.0)

    # Dense vs CSR output format & duplicate-slot sparse format invariance in float32 and float64
    x_sp_views = [
        sscm.SSCMMatrix(counts_u32, dtype=np.float32),
        (sscm.SSCMMatrix(counts_u32[:, perm_c], dtype=np.float32, tile_height=4))[:, inv_c],
        sscm.SSCMMatrix(counts_u32.T, dtype=np.float32).T,
    ]
    rows_w = rng.integers(2, C, size=24)
    cols_w = rng.integers(1, 5, size=24)
    # Column 0 has ONLY the deliberate duplicate coordinates `(0, 0): [2**24, 1]` and `(1, 0): [-2**24]`;
    # columns 1..4 test general multi-format sparse accumulation within Higham's condition-scaled forward bound.
    rows_w[:3] = [0, 0, 1]
    cols_w[:3] = [0, 0, 0]
    vals_w = rng.choice(np.array([-1.0, 0.25, 0.5, 1.5], dtype=np.float32), size=24)
    vals_w[:3] = np.array([2.0**24, 1.0, -(2.0**24)], dtype=np.float32)
    w_coo = sp.coo_matrix((vals_w, (rows_w, cols_w)), shape=(C, 5))
    # Build an uncoalesced CSR with the exact same 3 slots in rows 0..1 plus canonical rows 2..C-1
    w_tail = sp.coo_matrix((vals_w[3:], (rows_w[3:] - 2, cols_w[3:])), shape=(C - 2, 5)).tocsr()
    w_csr_dup = sp.csr_matrix(
        (
            np.concatenate([vals_w[:3], w_tail.data]),
            np.concatenate([np.array([0, 0, 0], dtype=np.int32), w_tail.indices]),
            np.concatenate([np.array([0, 2, 3], dtype=np.int32), w_tail.indptr[1:] + 3]),
        ),
        shape=(C, 5),
    )

    for out_dt in (np.dtype("float32"), np.dtype("float64")):
        eps = float(np.finfo(out_dt).eps)
        w_abs = np.abs(w_coo.astype(np.float64).tocsr().astype(out_dt).toarray()).astype(np.float64)
        ref_dense = None
        ref_nnz = None
        for xv in x_sp_views:
            cond_atol = C * eps * (np.abs(xv.toarray().astype(np.float64)) @ w_abs)
            for wf in (w_coo, w_csr_dup):
                d_out = xv.matmul_sparse(wf, dense=True, dtype=out_dt)
                c_out = xv.matmul_sparse_csr(wf, dtype=out_dt)
                l_dense = xv.T.rmatmul_sparse(wf.T, dense=True, dtype=out_dt).T
                l_csr = xv.T.rmatmul_sparse_csr(wf.T, dtype=out_dt).T.tocsr()
                assert d_out.dtype == c_out.dtype == l_dense.dtype == l_csr.dtype == out_dt
                # Column 0 (`[2**24 + 1, -2**24]`) must match identically across dense/CSR/orientations & sparsity
                np.testing.assert_array_equal(c_out.toarray()[:, 0], d_out[:, 0])
                np.testing.assert_array_equal(l_dense[:, 0], d_out[:, 0])
                np.testing.assert_array_equal(l_csr.toarray()[:, 0], d_out[:, 0])
                assert c_out.nnz == int(np.count_nonzero(d_out)) == l_csr.nnz
                assert bool(np.all(np.abs(c_out.toarray() - d_out) <= cond_atol))
                assert bool(np.all(np.abs(l_dense - d_out) <= cond_atol))
                assert bool(np.all(np.abs(l_csr.toarray() - d_out) <= cond_atol))
                if ref_dense is None:
                    ref_dense = d_out
                    ref_nnz = c_out.nnz
                else:
                    assert c_out.nnz == ref_nnz
                    assert bool(np.all(np.abs(d_out - ref_dense) <= cond_atol))






