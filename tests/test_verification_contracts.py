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
    # `encode_csr_payload` deterministically rejects with overflow (`ValueError` / `NonCountInputError`) instead of truncating!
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
    """Verify Property 4:
    1. Independent 100-bit `mpmath` ULP bounds on `log1p`, `expm1`, `asinh`, and `pow` (separate from SIMD parity).
    2. Exact `0-ULP` associative equality on the §5.3 fixed-point `Z * 2^-6` lattice across `tile_height` & GPU.
    3. Higham's condition-scaled absolute forward bound `gamma_k * sum(|a_i| * |b_i|)` under severe cancellation.
    """
    mp.mp.dps = 40  # ~133 bits of significand precision

    def _ulp64(got: float, exact_mp: mp.mpf) -> float:
        ex_f = float(exact_mp)
        if got == ex_f:
            return 0.0
        u = math.ulp(ex_f)
        return float(abs(mp.mpf(got) - exact_mp) / mp.mpf(u))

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

    assert max_u_log1p <= 1.0, f"log1p exceeded 1.0 ULP: {max_u_log1p}"
    assert max_u_expm1 <= 1.0, f"expm1 exceeded 1.0 ULP: {max_u_expm1}"
    assert max_u_pow <= 1.5, f"pow exceeded 1.5 ULP: {max_u_pow}"
    assert max_u_asinh <= 2.0, f"asinh exceeded 2.0 ULP: {max_u_asinh}"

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
