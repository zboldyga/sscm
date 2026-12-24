"""Pragmatic unit & numerical parity tests for `sscm.cuda` (`EmuBackend` + `kernels.cu`) and `sscm_torch`.

Exercises every CUDA kernel (`sscm_dense_{4w,8w}_{f32,f64}`, `sscm_csr`, `sscm_csr_sub_{count,fill}`,
`sscm_tok`, `sscm_max_tok`, `sscm_spmm`, `sscm_rspmm`, `sscm_reduce`, `sscm_add_group_offset`) via the
C++20 warp-synchronous emulator (`emu.h`) against CPU `SSCMMatrix` / dense float64 oracles.
"""

from __future__ import annotations

import numpy as np
import pytest
import scipy.sparse as sp

import sscm
from sscm._transforms import LowRankOffset
from sscm.cuda._backend import get_backend, raise_if_kernel_error


def _build_all_codecs_matrix(seed: int = 123) -> sp.csr_matrix:
    """Build a compact (18, 384) count matrix exercising all 3 position codecs + multi-subchunk `m > 64` + overflows:
    - High-occupancy tile (`Absent-SEF-64` / `Bitmap-64` with `m > 64`)
    - Medium-density tile (`Bitmap-64` with `m > 64` checkpoints and all-ones value block)
    - Uniform sparse tile (`Present-SEF-64`)
    - Values spanning 1 (all-ones), 2..15 (`<= 2` planes), 17..5000 (overflow patch binary search `n_ovf > 32`),
      and `2^31 + 77` (`32`-bit overflow patch), plus an empty row (`row 3 == 0`).
    """
    rng = np.random.default_rng(seed)
    N, G = 18, 384
    arr = np.zeros((N, G), dtype=np.uint32)

    for r in range(N):
        if r == 3:
            continue  # empty row edge case
        # Cols 0..95: ~93% dense (`Absent-SEF-64` / `Bitmap-64` with `m > 64`)
        m_hi = rng.random(96) < 0.93
        arr[r, :96][m_hi] = rng.integers(1, 6, size=int(m_hi.sum()), dtype=np.uint32)

        # Cols 96..255: ~55% (`Bitmap-64` with `m > 64` checkpoints)
        m_mid = rng.random(160) < 0.55
        arr[r, 96:256][m_mid] = 1  # exercises all-ones value block (`vhdr & 1 == 1`) on pure tiles

        # Cols 256..383: ~12% (`Present-SEF-64`)
        m_lo = rng.random(128) < 0.12
        arr[r, 256:][m_lo] = rng.integers(1, 40, size=int(m_lo.sum()), dtype=np.uint32)

    # Row 0: >32 overflow values in tile 0 to exercise warp binary search + multi-round overflow patch loop!
    arr[0, :80] = np.arange(100, 180, dtype=np.uint32)
    arr[0, 5] = np.uint32((1 << 31) + 77)
    return sp.csr_matrix(arr)


def test_gpu_all_codecs_row_order_and_modes() -> None:
    csr = _build_all_codecs_matrix()
    N, _ = csr.shape
    perm = np.random.default_rng(9).permutation(N)
    st = sscm.Store.from_csr(csr, cut_step=96, row_order=perm, validate=True)

    cpu_f64 = sscm.SSCMMatrix(st, dtype=np.float64)
    gpu_f64 = cpu_f64.to("emu")
    assert repr(gpu_f64).startswith("<DeviceSSCMMatrix device=cpu-emu ")

    # 1. Full dense f64 & f32 (`T1`)
    np.testing.assert_array_equal(gpu_f64.toarray(), cpu_f64.toarray())
    cpu_f32 = cpu_f64.astype(np.float32)
    gpu_f32 = gpu_f64.astype(np.float32)
    np.testing.assert_allclose(gpu_f32.toarray(), cpu_f32.toarray(), rtol=1e-6, atol=0.0)

    # 2. Row subset + HVG column subset + duplicate columns (`T2`)
    rows = np.array([17, 0, 3, 8, 0, 12], dtype=np.int64)
    cols = np.array([300, 5, 120, 0, 5, 250], dtype=np.int64)
    np.testing.assert_array_equal(
        gpu_f64.read_dense(rows, cols=cols),
        cpu_f64[rows][:, cols].toarray(),
    )

    # 3. Transposed `.T` read_dense
    np.testing.assert_array_equal(gpu_f64.T.toarray(), cpu_f64.T.toarray())

    # 4. Sparse CSR (`T4_csr` — both full-column fast path and column-subsetted 2-pass path)
    csr_gpu = gpu_f64.tocsr()
    csr_cpu = cpu_f64.tocsr()
    np.testing.assert_array_equal(csr_gpu.indptr, csr_cpu.indptr)
    np.testing.assert_array_equal(csr_gpu.indices, csr_cpu.indices)
    np.testing.assert_array_equal(csr_gpu.data, csr_cpu.data)

    ip_s, ix_s, iv_s = gpu_f64.read_csr(rows, cols=[5, 120, 300], sort_indices=True)
    sub_csr_ref = cpu_f64[rows][:, [5, 120, 300]].tocsr()
    np.testing.assert_array_equal(ip_s, sub_csr_ref.indptr)
    np.testing.assert_array_equal(ix_s, sub_csr_ref.indices)
    np.testing.assert_array_equal(iv_s, sub_csr_ref.data)

    # 5. Jagged token output (`T4_tok` — uncapped and capped `max_tokens=20`, exact logical column order!)
    for cap in (None, 20):
        for pol in ("first", "top_values"):
            tb = gpu_f32.read_tokens(rows, max_tokens=cap, truncate_policy=pol)
            cpu_tb = cpu_f32.pack_tokens(rows, max_tokens=cap, truncate_policy=pol)
            assert isinstance(tb, sscm.TokenBatch)
            np.testing.assert_array_equal(tb.lengths, cpu_tb.lengths)
            np.testing.assert_array_equal(tb.col_ids, cpu_tb.col_ids)
            np.testing.assert_allclose(tb.values, cpu_tb.values, rtol=1e-6, atol=0.0)

    # 6. Regression test for frequency-permuted vs monotone column truncation (`truncate_policy="first"` & `"top_values"`
    #    across `cpu`, `emu` Warp32, `emu64` Wave64, `decode_packed_batch`, and `raw_len > 4096` global-memory sort!)
    a_perm = np.ones((16, 128), dtype=np.uint32)
    a_perm[1:, :64] = 0
    a_perm[0, 0] = 100
    a_perm[0, 1] = 90
    a_perm[0, 70] = 120
    st_perm = sscm.Store.from_dense(a_perm, cut_step=32, tile_height=1, validate=True)
    assert not np.all(st_perm.src_of_stored[:-1] < st_perm.src_of_stored[1:])
    x_perm = sscm.SSCMMatrix(st_perm, dtype=np.float32)

    for pol, exp_ids, exp_vals in [
        ("first", [[0, 1]], [[100.0, 90.0]]),
        ("top_values", [[70, 0]], [[120.0, 100.0]]),
    ]:
        ref_tb = x_perm.pack_tokens(rows=[0], max_tokens=2, truncate_policy=pol)
        np.testing.assert_array_equal(ref_tb.col_ids, exp_ids)
        np.testing.assert_array_equal(ref_tb.values, exp_vals)
        for dev_name in ("emu", "emu64"):
            d_perm = x_perm.to(dev_name)
            got_tb = d_perm.read_tokens(rows=[0], max_tokens=2, truncate_policy=pol)
            np.testing.assert_array_equal(got_tb.col_ids, exp_ids)
            np.testing.assert_array_equal(got_tb.values, exp_vals)
            np.testing.assert_array_equal(got_tb.lengths, [2])

            # Also verify `decode_packed_batch(..., mode="tokens")`
            from sscm.cuda._device_matrix import build_stream_decode_meta, decode_packed_batch

            rbo_p = np.zeros(2, dtype=np.uint64)
            rnnz_p = np.zeros(1, dtype=np.uint32)
            need_p = -st_perm.pack_grid_rows(np.array([0], dtype=np.int64), np.zeros(8, dtype=np.uint8), rbo_p, rnnz_p)
            pay_p = np.zeros(need_p, dtype=np.uint8)
            st_perm.pack_grid_rows(np.array([0], dtype=np.int64), pay_p, rbo_p, rnnz_p)
            meta_p = build_stream_decode_meta(d_perm.backend, st_perm)
            stream_tb = decode_packed_batch(
                meta_p,
                W_batch=pay_p.view(np.uint64),
                nwords=need_p // 8,
                rbo_batch=rbo_p,
                row_nnz_batch=rnnz_p,
                nslot=1,
                mode="tokens",
                max_tokens=2,
                truncate_policy=pol,
            )
            np.testing.assert_array_equal(stream_tb.col_ids, exp_ids)
            np.testing.assert_array_equal(stream_tb.values, exp_vals)
            np.testing.assert_array_equal(stream_tb.lengths, [2])

    # Exercise `raw_len > 4096` global-memory path in `sscm_pack_csr_tokens_4w`
    big_row = np.ones((2, 4150), dtype=np.uint32)
    big_row[1, :2000] = 0
    big_row[0, 0] = 77
    big_row[0, 4149] = 99
    x_big = sscm.SSCMMatrix(sscm.Store.from_dense(big_row, cut_step=512, tile_height=1), dtype=np.float32)
    for pol in ("first", "top_values"):
        ref_big = x_big.pack_tokens(rows=[0], max_tokens=5, truncate_policy=pol)
        got_big = x_big.to("emu").read_tokens(rows=[0], max_tokens=5, truncate_policy=pol)
        np.testing.assert_array_equal(got_big.col_ids, ref_big.col_ids)
        np.testing.assert_array_equal(got_big.values, ref_big.values)


def test_gpu_all_layer1_opcodes_layer2_offsets_and_multiformula() -> None:
    rng = np.random.default_rng(42)
    N, G = 16, 48
    counts = rng.poisson(2.2, size=(N, G)).astype(np.int32)
    counts[2, :] = 0
    X_cpu = sscm.SSCMMatrix(counts, dtype=np.float64)
    X_gpu = X_cpu.to("emu")

    r_vec = rng.uniform(0.5, 2.0, size=(N, 1))
    c_vec = rng.uniform(0.4, 1.8, size=(1, G))

    # A. Row-LUT pipeline (`ROWMUL -> LOG1P(base=2) -> SQRT -> ASINH -> c_post`) + `LowRankOffset` + `GroupOffset`
    gid = np.array([i % 3 if i != 5 else -1 for i in range(N)], dtype=np.int32)
    grp_tab = rng.normal(0.0, 0.3, size=(3, G))
    u_lr = rng.normal(0.0, 0.2, size=(N, 2))
    v_lr = rng.normal(0.0, 0.2, size=(G, 2))

    c_lut = (
        np.arcsinh(np.sqrt(np.log1p(X_cpu * r_vec) / np.log(2.0))) * c_vec
    ).add_group_offset(gid, grp_tab, subtract=True).add_offset(LowRankOffset(u_lr, v_lr))
    g_lut = (
        np.arcsinh(np.sqrt(np.log1p(X_gpu * r_vec) / np.log(2.0))) * c_vec
    ).add_group_offset(gid, grp_tab, subtract=True).add_offset(LowRankOffset(u_lr, v_lr))

    np.testing.assert_allclose(g_lut.toarray(), c_lut.toarray(), rtol=1e-12, atol=1e-12)
    np.testing.assert_allclose(
        g_lut.read_dense([0, 2, 5, 11], cols=[3, 19, 40]),
        c_lut[[0, 2, 5, 11], :][:, [3, 19, 40]].toarray(),
        rtol=1e-12,
        atol=1e-12,
    )

    # B. `INLINE` pipeline (`COLMUL` before `LOG1P` + `EXPM1` + `POW` + `CLIP` + `FLOOR`/`CEIL`/`RINT`/`TRUNC`/`SIGN`/`ABS`)
    c_in = np.abs(np.sign(np.trunc(np.rint(np.ceil(np.floor(np.clip(np.expm1(np.log1p(X_cpu * c_vec)) ** 1.5, 0.0, 9.5)))))))
    g_in = c_in.to("emu")
    np.testing.assert_allclose(g_in.toarray(), c_in.toarray(), rtol=1e-12, atol=1e-12)

    # C. `OP_GT` thresholded CSR & reductions (`nz_only=True` drops zeroed structural entries!)
    c_gt = (X_cpu > 2.0).astype(np.float64)
    g_gt = c_gt.to("emu")
    np.testing.assert_array_equal(g_gt.tocsr().indptr, c_gt.tocsr().indptr)
    np.testing.assert_array_equal(g_gt.tocsr().indices, c_gt.tocsr().indices)
    np.testing.assert_array_equal(g_gt.tocsr().data, c_gt.tocsr().data)

    # D. Direct compressed reductions (`sum`, `mean`, `mean_var`, `var`, `std`) & `@` (`SpMM` / `rSpMM`) with Offsets!
    for ax in (None, 0, 1):
        np.testing.assert_allclose(g_lut.sum(axis=ax), c_lut.sum(axis=ax), rtol=1e-11, atol=1e-11)
        np.testing.assert_allclose(g_lut.mean(axis=ax), c_lut.mean(axis=ax), rtol=1e-11, atol=1e-11)
    for ax in (0, 1):
        gm, gv = g_lut.mean_var(axis=ax, correction=1)
        cm, cv = c_lut.mean_var(axis=ax, correction=1)
        np.testing.assert_allclose(gm, cm, rtol=1e-11, atol=1e-11)
        np.testing.assert_allclose(gv, cv, rtol=1e-11, atol=1e-11)

    rhs = rng.standard_normal((G, 4))
    lhs = rng.standard_normal((3, N))
    np.testing.assert_allclose(g_lut @ rhs, c_lut @ rhs, rtol=1e-11, atol=1e-11)
    np.testing.assert_allclose(g_lut @ rhs[:, 0], c_lut @ rhs[:, 0], rtol=1e-11, atol=1e-11)
    np.testing.assert_allclose(lhs @ g_lut, lhs @ c_lut, rtol=1e-11, atol=1e-11)

    # E. Interleaved multi-formula `vstack` (`P == 2`) on GPU
    sec_a = np.log1p(X_cpu[:8] * 1.5)
    sec_b = np.sqrt(X_cpu[8:] * 2.0).add_offset(LowRankOffset(np.ones((8, 1)), rng.normal(0, 0.1, (G, 1))))
    interleaved = sscm.vstack([sec_a, sec_b])[[0, 8, 1, 9, 2, 10, 5, 13]]
    inter_gpu = interleaved.to("emu")
    np.testing.assert_allclose(inter_gpu.toarray(), interleaved.toarray(), rtol=1e-12, atol=1e-12)
    np.testing.assert_allclose(inter_gpu @ rhs, interleaved @ rhs, rtol=1e-11, atol=1e-11)


def test_gpu_kernel_bounds_and_corrupt_guards() -> None:
    counts = np.array([[1, 0, 3, 2], [0, 4, 0, 1]], dtype=np.int32)
    mat = sscm.SSCMMatrix(counts, dtype=np.float32)
    dev = mat.to("emu")
    ds = dev.store
    be = get_backend("emu")

    # Out-of-bounds row index passed straight to CUDA kernel is caught cleanly without crashing
    bad_rows = np.array([0, 99], dtype=np.int32)
    out = np.zeros((2, 4), dtype=np.float32)
    err = np.zeros(1, dtype=np.int32)
    be.launch(
        "sscm_dense_4w_f32",
        (2, 1),
        128,
        (
            ds.W,
            ds.nwords,
            ds.rg_base,
            ds.rec_off,
            ds.stored_of_row,
            ds.wm_arr,
            ds.wl_arr,
            ds.col_cuts,
            ds.n_rows,
            ds.grid_cols,
            bad_rows,
            2,
            ds.src_of_stored,
            None,
            None,
            None,
            None,
            out,
            4,
            err,
        ),
    )
    assert int(err[0]) == 1
    with pytest.raises(IndexError, match="out of bounds"):
        raise_if_kernel_error(int(err[0]))


@pytest.mark.parametrize("residence", ["vram", "stream", "cpu"])
@pytest.mark.parametrize("mode", ["dense", "csr", "tokens"])
def test_torch_dataset_and_dataloader_all_modes(residence: str, mode: str) -> None:
    sscm_torch = pytest.importorskip("sscm_torch")
    rng = np.random.default_rng(314)
    N, G = 25, 40
    counts = rng.poisson(1.8, size=(N, G)).astype(np.int32)
    counts[4, :] = 0  # empty cell
    X = np.log1p(sscm.SSCMMatrix(counts, dtype=np.float32) * rng.uniform(0.5, 1.5, size=(N, 1)).astype(np.float32))
    labels = np.arange(N, dtype=np.int64)
    hvg = np.array([2, 7, 15, 21, 33, 39], dtype=np.int64)

    cols = hvg if mode != "tokens" else None
    max_tok = 12 if mode == "tokens" else None

    loader = sscm_torch.SSCMDataLoader(
        dataset=X,
        batch_size=7,
        shuffle=True,
        drop_last=False,
        seed=99,
        cols=cols,
        mode=mode,  # type: ignore[arg-type]
        max_tokens=max_tok,
        obs_tensors={"cell_id": labels},
        residence=residence,  # type: ignore[arg-type]
        backend="emu" if residence != "cpu" else None,
        as_torch=False,
    )
    assert len(loader) == 4

    seen_ids: list[int] = []
    ref_mat = X if cols is None else X[:, cols]
    ref_dense = ref_mat.toarray()

    for batch_x, batch_obs in loader:
        cids = batch_obs["cell_id"]
        seen_ids.extend(int(i) for i in cids)
        B = len(cids)
        if mode == "dense":
            np.testing.assert_allclose(batch_x, ref_dense[cids], rtol=1e-5, atol=1e-6)
        elif mode == "csr":
            ip, ix, iv = batch_x
            rebuilt = sp.csr_matrix((iv, ix, ip), shape=(B, ref_mat.shape[1])).toarray()
            np.testing.assert_allclose(rebuilt, ref_dense[cids], rtol=1e-5, atol=1e-6)
        else:
            assert isinstance(batch_x, sscm_torch.TokenBatch)
            assert isinstance(batch_x, sscm.TokenBatch)
            assert not hasattr(batch_x, "gene_ids")
            ids, vals, lens = batch_x
            assert batch_x.col_ids is ids
            assert batch_x.values is vals
            assert batch_x.lengths is lens
            assert ids.shape == (B, 12)
            for b, cid in enumerate(cids):
                L = int(lens[b])
                row_csr = X[int(cid) : int(cid) + 1].tocsr()
                assert L == min(row_csr.nnz, 12)
                if L < 12:
                    assert np.all(ids[b, L:] == -1)
                    assert np.all(vals[b, L:] == 0.0)

    assert sorted(seen_ids) == list(range(N))
    assert getattr(loader.last_epoch_stats, "rows", getattr(loader.last_epoch_stats, "cells", None)) == N
    assert loader.last_epoch_stats.batches == 4
    if residence == "stream":
        assert loader.last_epoch_stats.h2d_payload_bytes > 0

    # Also verify `SSCMDataset` single-item and `__getitems__` batch fetch
    ds = sscm_torch.SSCMDataset(data=X, cols=cols, mode=mode, max_tokens=max_tok, obs_tensors={"cell_id": labels}, as_torch=False)  # type: ignore[arg-type]
    assert len(ds) == N
    b_x, b_obs = ds.__getitems__([0, 4, 12])
    np.testing.assert_array_equal(b_obs["cell_id"], [0, 4, 12])
    if mode == "dense":
        np.testing.assert_allclose(b_x, ref_dense[[0, 4, 12]], rtol=1e-5, atol=1e-6)
    elif mode == "tokens":
        assert isinstance(b_x, sscm_torch.TokenBatch)
        assert b_x.col_ids is b_x[0]
        s_x, s_obs = ds[0]
        assert isinstance(s_x, sscm_torch.TokenBatch)
        assert s_x.col_ids is s_x[0]
        assert s_obs["cell_id"] == 0
