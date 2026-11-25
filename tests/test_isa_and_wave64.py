"""Tests for Phase 1 & Phase 2 SIMD LUT/iota decoders, SVE/AVX10 dispatch metadata, and 64-lane HIP wavefront kernels."""

from __future__ import annotations

import os
import subprocess
import sys
from pathlib import Path

import numpy as np
import pytest
import scipy.sparse as sp

import sscm
from sscm.cuda import DeviceSSCMMatrix, EmuBackend, decode_packed_batch, get_backend


def test_cpu_features_and_isa_env_dispatch() -> None:
    feats = sscm.cpu_features()
    assert {"arch", "compiled_isa", "neon", "sve", "v3", "v4", "abi_version", "active_isa"}.issubset(feats.keys())
    assert isinstance(feats["sve"], bool)
    assert feats["compiled_isa"] in ("portable", "neon", "sve", "v3", "v4", "avx2", "avx512")

    # Unknown SSCM_CPU value warns cleanly and falls back to automatic ISA detection
    env_bad = dict(os.environ, SSCM_CPU="invalid_isa_target")
    proc = subprocess.run(
        [sys.executable, "-c", "import sscm"],
        env=env_bad,
        capture_output=True,
        text=True,
    )
    assert proc.returncode == 0
    assert "Unknown SSCM_CPU" in proc.stderr

    # Requesting an unsupported hardware ISA (e.g. sve or v4 when absent) raises RuntimeError
    for hw_isa in ("sve", "v3", "v4"):
        if not feats[hw_isa]:
            env_unsup = dict(os.environ, SSCM_CPU=hw_isa)
            proc_u = subprocess.run(
                [sys.executable, "-c", "import sscm"],
                env=env_unsup,
                capture_output=True,
                text=True,
            )
            assert proc_u.returncode != 0
            assert f"SSCM_CPU={hw_isa} requested" in proc_u.stderr

    # Valid host-supported ISA overrides import cleanly and decode identically
    valid_targets = ["portable"] + [t for t in ("neon", "sve", "v3", "v4") if feats.get(t)]
    for target in valid_targets:
        env_ok = dict(os.environ, SSCM_CPU=target)
        code = (
            "import numpy as np, sscm; "
            "a = np.array([[0, 3, 0, 1], [2, 0, 5, 0]], dtype=np.int32); "
            "m = sscm.SSCMMatrix(a); "
            "assert np.array_equal(m.toarray(), a)"
        )
        subprocess.run([sys.executable, "-c", code], env=env_ok, check=True)


@pytest.mark.parametrize("m_count", [1, 7, 8, 9, 15, 16, 17, 63, 64, 65, 127, 128, 129, 211])
def test_bitmap_sef_absef_lut_and_iota_boundaries(m_count: int) -> None:
    """Exercise every byte-LUT (`m + 8 <= max_m`), scalar-tail, and `sscm_emit_iota_u32` boundary."""
    rng = np.random.default_rng(10_000 + m_count)
    n_rows = 24
    # U = 1200 ensures both U > 1024 bitmap checkpoints and sparse/dense tile regimes are exercised
    n_cols = 1200
    dense = np.zeros((n_rows, n_cols), dtype=np.int32)

    for r in range(n_rows):
        if r % 4 == 0:
            # Sparse scattered nonzeros -> Present SEF-64 (`max_hq > 0`, partial bytes `cnt = 1..5`)
            k = min(m_count, n_cols // 3)
            cols = np.sort(rng.choice(n_cols, size=k, replace=False))
        elif r % 4 == 1:
            # Medium density -> Bitmap-64 (mixed 1..8 bits per byte)
            k = min(max(m_count, 180), n_cols)
            cols = np.sort(rng.choice(n_cols, size=k, replace=False))
        elif r % 4 == 2:
            # High density (`2 * m > U`) with long contiguous runs -> Absent SEF-64 + `sscm_emit_iota_u32`
            cols = np.arange(n_cols, dtype=np.int64)
            n_drop = min(m_count % 37, n_cols // 4)
            if n_drop > 0:
                drop = rng.choice(n_cols, size=n_drop, replace=False)
                cols = np.setdiff1d(cols, drop, assume_unique=True)
        else:
            # Fully populated tile (`m == U`) -> `sscm_emit_iota_u32` full-tile fast path
            cols = np.arange(n_cols, dtype=np.int64)

        vals = rng.integers(1, 45, size=len(cols), dtype=np.int32)
        dense[r, cols] = vals

    csr_ref = sp.csr_matrix(dense)
    # Single-band (`band=n_cols`) forces a single U=1200 sparse tile (`ndense=0`) on sparse matrix,
    # and default band exercises multi-tile (`ndense > 0` + sparse tiles) simultaneously!
    for band in (256, n_cols):
        X = sscm.SSCMMatrix(csr_ref, band=band, dtype=np.float64)
        X.store.validate_records(2)
        np.testing.assert_array_equal(X.toarray(), dense)
        np.testing.assert_array_equal(X.tocsr().toarray(), dense)
        np.testing.assert_array_equal(X.tocsc().toarray(), dense)

        # Subset column & row reads (hits `max_m` early-exit in `sscm_bitmap_ids` & `sscm_sef_high_scan`)
        sub_cols = np.array([0, 7, 8, 63, 64, 65, 511, 512, 1023, 1024, 1199], dtype=np.int64)
        sub_rows = np.array([0, 1, 2, 3, 11, 23], dtype=np.int64)
        np.testing.assert_array_equal(X[sub_rows][:, sub_cols].toarray(), dense[np.ix_(sub_rows, sub_cols)])

        # Direct compressed SpMM / rSpMM (`K=64` & `K=50` vectorized inner loops) + reductions
        for K in (50, 64):
            D = rng.standard_normal((n_cols, K))
            U_mat = rng.standard_normal((n_rows, K))
            np.testing.assert_allclose(X @ D, dense @ D, rtol=1e-12, atol=1e-11)
            np.testing.assert_allclose(U_mat.T @ X, U_mat.T @ dense, rtol=1e-12, atol=1e-11)

        m0, v0 = X.mean_var(axis=0, correction=1)
        np.testing.assert_allclose(m0, dense.mean(axis=0), rtol=1e-13, atol=1e-13)
        np.testing.assert_allclose(v0, dense.var(axis=0, ddof=1), rtol=1e-12, atol=1e-12)


def test_wave64_hip_emulator_full_matrix_parity() -> None:
    """Verify 64-lane AMD Instinct (`__HIP_PLATFORM_AMD__` wave64) kernels across all codecs & ops."""
    be64 = get_backend("emu64")
    assert isinstance(be64, EmuBackend)
    assert be64.warp_size == 64
    assert be64.is_hip is True

    rng = np.random.default_rng(202611)
    # 40 tiles (`band=64`, `G=2560` -> `S = 40 > 32`) exercises single-pass 64-lane `sscm_warp0_parse_cell`!
    N, G = 42, 2560
    dense = np.zeros((N, G), dtype=np.int32)
    for r in range(N):
        # Mix dense tiles, Bitmap-64, Present-SEF-64 (`max_hq=0` & `max_hq>0`), Absent-SEF-64 (`z=0` & `z>0`),
        # and overflow modes (`ovf_mode=0` sparse >64 entries & `ovf_mode=1` dense mask)
        dense[r, :128] = rng.integers(0, 6, size=128, dtype=np.int32)
        # Tile 2 (`128..192`): Absent-SEF-64 (`m = 58 / 64`)
        keep = rng.choice(64, size=58, replace=False)
        dense[r, 128 + keep] = rng.integers(1, 20, size=58, dtype=np.int32)
        # Tile 3 (`192..256`): fully dense (`m == U == 64`) with large overflow values
        dense[r, 192:256] = rng.integers(1, 5000, size=64, dtype=np.int32)
        # Remaining tiles (`256..2560`): sparse Present-SEF-64 + multi-chunk (`U=64` x 36 tiles)
        sp_cols = rng.choice(np.arange(256, G), size=220, replace=False)
        dense[r, sp_cols] = rng.choice([1, 1, 2, 3, 19, 400], size=220).astype(np.int32)

    # Also test a large-tile (`band=512`, `m > 130` per tile) store so multi-subchunk (`c >= 1`, checkpoints,
    # and >64 sparse overflows) is tested on 64-lane wavefronts!
    for band in (64, 512):
        X_raw = sscm.SSCMMatrix(sp.csr_matrix(dense), band=band, dtype=np.float64)
        sf = rng.uniform(0.6, 1.7, size=(N, 1))
        col_w = rng.uniform(0.8, 1.3, size=(1, G))
        X_cpu = np.log1p(X_raw * sf) * col_w
        X_dev = DeviceSSCMMatrix(X_cpu, backend=be64)

        ref = X_cpu.toarray()
        np.testing.assert_allclose(X_dev.read_dense(dtype=np.float64), ref, rtol=1e-13, atol=1e-13)
        np.testing.assert_allclose(X_dev.read_dense(dtype=np.float32), ref.astype(np.float32), rtol=1e-6, atol=1e-6)

        # Row + duplicate-column subsetting on wave64
        rows = np.array([0, 3, 17, 41, 3], dtype=np.int64)
        cols = np.array([2559, 130, 5, 130, 195, 800, 1400], dtype=np.int64)
        np.testing.assert_allclose(
            X_dev.read_dense(rows=rows, cols=cols, dtype=np.float64),
            ref[np.ix_(rows, cols)],
            rtol=1e-13,
            atol=1e-13,
        )

        # Full & column-subsetted CSR on wave64
        csr_full = X_dev.tocsr()
        np.testing.assert_allclose(csr_full.toarray(), ref, rtol=1e-13, atol=1e-13)
        ip, ix, iv = X_dev.read_csr(rows=rows, cols=cols, dtype=np.float64)
        csr_sub = sp.csr_matrix((iv, ix, ip), shape=(len(rows), len(cols)))
        np.testing.assert_allclose(csr_sub.toarray(), ref[np.ix_(rows, cols)], rtol=1e-13, atol=1e-13)

        # Filtered `OP_GT` CSR (`sscm_csr_sub_count_4w` + `sscm_csr_sub_fill_4w` wave64 ballot/popcll)
        X_gt_cpu = (X_raw > 3).astype(np.float32)
        X_gt_dev = DeviceSSCMMatrix(X_gt_cpu, backend=be64)
        np.testing.assert_array_equal(X_gt_dev.tocsr().toarray(), X_gt_cpu.toarray())

        # Jagged token decode (`sscm_max_tok` + `sscm_tok_4w/8w_f32` wave64)
        t_ids, t_vals, t_lens = DeviceSSCMMatrix(X_raw.astype(np.float32), backend=be64).read_tokens(rows=rows)
        for bi, r in enumerate(rows):
            ln = int(t_lens[bi])
            assert ln == int(np.count_nonzero(dense[r]))
            reconstructed = np.zeros(G, dtype=np.float32)
            reconstructed[t_ids[bi, :ln]] = t_vals[bi, :ln]
            np.testing.assert_array_equal(reconstructed, dense[r].astype(np.float32))
            if ln < t_ids.shape[1]:
                assert np.all(t_ids[bi, ln:] == -1)
                assert np.all(t_vals[bi, ln:] == 0.0)

        # Direct compressed SpMM (`K=64`, `K=96`) & rSpMM (`K=64`) on wave64
        D64 = rng.standard_normal((G, 64))
        D96 = rng.standard_normal((G, 96)).astype(np.float32)
        U64 = rng.standard_normal((N, 64))
        np.testing.assert_allclose(X_dev @ D64, ref @ D64, rtol=1e-11, atol=1e-11)
        np.testing.assert_allclose(
            DeviceSSCMMatrix(X_cpu.astype(np.float32), backend=be64) @ D96,
            ref.astype(np.float32) @ D96,
            rtol=1e-4,
            atol=1e-4,
        )
        np.testing.assert_allclose(U64.T @ X_dev, U64.T @ ref, rtol=1e-11, atol=1e-11)

        # Reductions + Layer-2 `GroupOffset` + `LowRankOffset` on wave64
        gid = (np.arange(N, dtype=np.int32) % 3)
        gtab = rng.standard_normal((3, G)) * 0.2
        X_off_cpu = X_cpu.add_group_offset(gid, gtab)
        X_off_dev = DeviceSSCMMatrix(X_off_cpu, backend=be64)
        ref_off = X_off_cpu.toarray()
        np.testing.assert_allclose(X_off_dev.toarray(), ref_off, rtol=1e-12, atol=1e-12)
        m_dev, v_dev = X_off_dev.mean_var(axis=0, correction=1)
        np.testing.assert_allclose(m_dev, ref_off.mean(axis=0), rtol=1e-11, atol=1e-11)
        np.testing.assert_allclose(v_dev, ref_off.var(axis=0, ddof=1), rtol=1e-10, atol=1e-10)

        # `decode_packed_batch` streaming path on wave64
        st = X_raw.store
        b_rows = np.array([1, 5, 12], dtype=np.int64)
        cap_bytes = int(np.sum(np.diff(st.tile_row_byte_off)[b_rows])) + 256
        pack_u8 = np.zeros(((cap_bytes + 7) // 8 + 32) * 8, dtype=np.uint8)
        rbo_b = np.zeros(len(b_rows) + 1, dtype=np.uint64)
        cnnz_b = np.zeros(len(b_rows), dtype=np.uint32)
        sscm._lib.M.pack_batch_records(st.core, b_rows, pack_u8, rbo_b, cnnz_b, 1)
        W_b = pack_u8.view(np.uint64)
        out_b = decode_packed_batch(
            be64,
            W_batch=W_b,
            nwords=len(W_b),
            rbo_batch=rbo_b,
            cell_nnz_batch=cnnz_b,
            wm_arr=np.array(st.wm, dtype=np.uint8),
            wl_arr=np.array(st.wl, dtype=np.uint8),
            tile_col_cuts=np.array(st.tile_col_cuts, dtype=np.int32),
            src_of_stored=np.ascontiguousarray(st.src_of_stored, dtype=np.int32),
            src_of_stored_h=np.ascontiguousarray(st.src_of_stored, dtype=np.int32),
            tile_col_cuts_h=np.array(st.tile_col_cuts, dtype=np.int32),
            G=G,
            n_tile_cols=st.n_tile_cols,
            ndense=st.ndense,
            nslot=len(b_rows),
            mode="dense",
            pipe=X_cpu._pipe,
            batch_rows_h=b_rows,
            dtype=np.float64,
            check_errors=True,
        )
        np.testing.assert_allclose(out_b, ref[b_rows], rtol=1e-13, atol=1e-13)


def test_windows_safe_bench_helpers(tmp_path: Path) -> None:
    """Verify cross-platform `fsync_tree` and `_csr_gather` C17 multi-threaded gather."""
    bench_root = Path(__file__).resolve().parent.parent / "benchmarks"
    if str(bench_root) not in sys.path:
        sys.path.insert(0, str(bench_root))

    from sscm_bench.csr_gather import gather_csr_rows, has_compiled_csr_gather
    from sscm_bench.entropy import fsync_tree

    f_single = tmp_path / "sample.bin"
    f_single.write_bytes(b"hello-sscm")
    fsync_tree(f_single)

    d_tree = tmp_path / "dir_store"
    d_tree.mkdir()
    (d_tree / "a.bin").write_bytes(b"1234")
    fsync_tree(d_tree)

    assert has_compiled_csr_gather()
    rng = np.random.default_rng(99)
    mat = sp.random_array((200, 90), density=0.15, format="csr", random_state=rng)
    csr = sp.csr_matrix((mat.data.astype(np.float32), mat.indices.astype(np.int32), mat.indptr.astype(np.int32)), shape=(200, 90))
    rows = rng.integers(0, 200, size=128, dtype=np.int64)
    cols = np.array([0, 5, 19, 44, 89], dtype=np.int64)
    got_full = gather_csr_rows(csr, rows, threads=4)
    np.testing.assert_array_equal(got_full.toarray(), csr[rows].toarray())
    got_sub = gather_csr_rows(csr, rows, cols=cols, threads=4)
    np.testing.assert_array_equal(got_sub.toarray(), csr[rows][:, cols].toarray())
