"""Comprehensive conformance, kernel-parity, I/O, GPU loader, and zero-allocation tests for Multi-Row Tiles."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest
import scipy.sparse as sp

import sscm
from sscm._lib import CorruptFormatError
from sscm._plan import choose_tile_height
from sscm.io import read_elem, read_rows, write_elem

from .conformance.ref_decoder import decode_store_ref


def _make_ultrasparse_csr(n_rows: int, n_cols: int, mean_nnz: float, seed: int = 42) -> sp.csr_matrix:
    rng = np.random.default_rng(seed)
    nnz_target = max(1, int(round(n_rows * mean_nnz)))
    rows = rng.integers(0, n_rows, size=nnz_target, endpoint=False)
    # Zipf-like column frequencies + heavy-tail counts including 1s and overflows
    col_probs = 1.0 / np.arange(1, n_cols + 1, dtype=np.float64) ** 0.9
    col_probs /= col_probs.sum()
    cols = rng.choice(n_cols, size=nnz_target, replace=True, p=col_probs)
    vals = rng.choice(
        np.array([1, 1, 1, 1, 2, 3, 5, 12, 65, 300], dtype=np.uint32),
        size=nnz_target,
        p=[0.55, 0.10, 0.08, 0.07, 0.07, 0.05, 0.04, 0.02, 0.01, 0.01],
    )
    csr = sp.coo_matrix((vals, (rows, cols)), shape=(n_rows, n_cols), dtype=np.uint32).tocsr()
    csr.sum_duplicates()
    csr.sort_indices()
    return csr


def test_choose_and_validate_tile_height_regimes() -> None:
    assert choose_tile_height(42_000_000, 26_000, int(42_000_000 * 1.92)) == 64
    assert choose_tile_height(6_300_000, 19_000, int(6_300_000 * 13.9)) == 16
    assert choose_tile_height(20_480, 24, int(20_480 * 11.7)) == 16
    assert choose_tile_height(5_957, 93, int(5_957 * 24.8)) == 8
    assert choose_tile_height(20_480, 313, int(20_480 * 60.3)) == 4
    # Standard scRNA / scATAC (>= 75 nnz/row) and small test matrices (< 2048 rows) stay tile_height=1
    assert choose_tile_height(10_000, 20_000, 10_000 * 120) == 1
    assert choose_tile_height(1_200, 500, 1_200 * 15) == 1
    assert choose_tile_height(5_000, 100, 0) == 1

    csr = _make_ultrasparse_csr(64, 32, mean_nnz=2.0, seed=1)
    for bad_th in (0, -1, 3, 6, 128):
        with pytest.raises(ValueError, match="tile_height"):
            sscm.Store.from_csr(csr, tile_height=bad_th)


@pytest.mark.parametrize("tile_height", [1, 2, 4, 8, 16, 32, 64])
def test_row_tiles_roundtrip_and_ref_oracle(tile_height: int) -> None:
    # N = 259 leaves a 3-row partial tail at tile_height=64 (259 = 4 * 64 + 3)
    csr = _make_ultrasparse_csr(259, 137, mean_nnz=4.2, seed=100 + tile_height)
    st = sscm.Store.from_csr(csr, tile_height=tile_height, validate=True)
    assert st.tile_height == tile_height
    assert st.grid_rows == -(-259 // tile_height)
    assert 0 <= st.grid_cols <= 64
    assert st.tile_grid_shape == (st.grid_rows, st.grid_cols)
    assert len(st.tile_widths) == st.grid_cols
    assert tuple(np.cumsum((0, *st.tile_widths))) == st.col_cuts

    ref = decode_store_ref(st.framed_data_view(), st.framed_aux_view())
    assert ref.n_rows == 259
    assert ref.n_cols == 137
    assert ref.total_nnz == csr.nnz
    np.testing.assert_array_equal(ref.csr.indptr, csr.indptr)
    np.testing.assert_array_equal(ref.csr.indices, csr.indices)
    np.testing.assert_array_equal(ref.csr.data, csr.data)

    # Also test with explicit row_order permutation
    rng = np.random.default_rng(7 + tile_height)
    ro = rng.permutation(259).astype(np.int64)
    st_ro = sscm.Store.from_csr(csr, tile_height=tile_height, row_order=ro, validate=True)
    ref_ro = decode_store_ref(st_ro.framed_data_view(), st_ro.framed_aux_view())
    np.testing.assert_array_equal(ref_ro.csr.toarray(), csr.toarray())
    np.testing.assert_array_equal(sscm.SSCMMatrix(st_ro).toarray(), csr.toarray())


def test_ultrasparse_compression_gain_and_zero_row_alloc() -> None:
    csr = _make_ultrasparse_csr(65_539, 4_000, mean_nnz=2.0, seed=99)
    X_b1 = sscm.SSCMMatrix(csr, tile_height=1, validate=True)
    X_tr = sscm.SSCMMatrix(csr, validate=True)  # auto-selects tile_height=64
    assert X_tr.store.tile_height == 64
    # Multi-row Tile coalescing cuts total compressed bytes by >2.1x on ~2 nnz/row matrices (32.1 -> 14.8 bits/nnz)
    assert X_tr.store.data_bytes < X_b1.store.data_bytes * 0.58
    assert X_tr.store.nbytes < X_b1.store.nbytes * 0.48
    assert X_tr.store.aux_bytes < X_b1.store.aux_bytes * 0.15

    # Verify zero N-element per-row metadata allocation on open, repr, total sum, SpMM, group_reduce, and row slice
    st = X_tr.store
    assert "row_nnz_stored" not in st.__dict__
    assert "row_sum_stored" not in st.__dict__
    _ = repr(X_tr)
    assert int(X_tr.sum()) == int(csr.sum())
    assert int(X_tr[:100].nnz) == int(csr[:100].nnz)
    W = np.ones((4_000, 4), dtype=np.float32)
    np.testing.assert_allclose(X_tr @ W, csr @ W, rtol=1e-5)
    codes = (np.arange(65_539) % 25).astype(np.int32)
    gr_tr = X_tr.group_reduce(codes, n_groups=25)
    gr_b1 = X_b1.group_reduce(codes, n_groups=25)
    np.testing.assert_array_equal(gr_tr["nnz"], gr_b1["nnz"])
    np.testing.assert_allclose(gr_tr["sum"], gr_b1["sum"], rtol=1e-12)
    assert "row_nnz_stored" not in st.__dict__
    assert "row_sum_stored" not in st.__dict__

    # And when explicitly requested, lazy per-row stats match tile_height=1 exactly
    np.testing.assert_array_equal(st.row_nnz, X_b1.store.row_nnz)
    np.testing.assert_array_equal(st.row_sum, X_b1.store.row_sum)

    # Also verify G >= 20,000 grid-column planner works cleanly at tile_height=64
    csr_wide = _make_ultrasparse_csr(8_195, 20_000, mean_nnz=2.0, seed=101)
    X_wide_b1 = sscm.SSCMMatrix(csr_wide, tile_height=1, validate=True)
    X_wide_tr = sscm.SSCMMatrix(csr_wide, validate=True)
    assert X_wide_tr.store.tile_height == 64
    assert X_wide_tr.store.data_bytes < X_wide_b1.store.data_bytes * 0.60
    assert (X_wide_tr.tocsr() != csr_wide).nnz == 0

    # Bimodal dilution guard: unsorted unfiltered droplets (few 1500-nnz cells + many 1-nnz ambient droplets)
    # keep tile_height == 1 automatically so heavy cells are not diluted across empty sub-rows!
    ambient = _make_ultrasparse_csr(4_000, 3_000, mean_nnz=1.5, seed=202)
    real_cells = _make_ultrasparse_csr(40, 3_000, mean_nnz=1_500.0, seed=203)
    rows_mix = sp.vstack([ambient, real_cells], format="csr")
    perm_mix = np.random.default_rng(204).permutation(4_040)
    csr_bimodal = rows_mix[perm_mix]
    assert float(csr_bimodal.nnz) / 4_040.0 < 20.0
    X_bimodal = sscm.SSCMMatrix(csr_bimodal, validate=True)
    assert X_bimodal.store.tile_height == 1


def test_all_kernels_and_gpu_loader_exact_parity() -> None:
    rng = np.random.default_rng(2026)
    csr = _make_ultrasparse_csr(523, 180, mean_nnz=5.5, seed=2026)
    X0 = sscm.SSCMMatrix(csr, tile_height=1, dtype=np.float64, validate=True)
    X4 = sscm.SSCMMatrix(csr, tile_height=16, dtype=np.float64, validate=True)
    assert X4.store.tile_height == 16

    # 1. Conversions (full, single-col, marker-set, sliced, duplicate cols, C/F dense)
    r_arr = rng.choice(523, size=95, replace=True)
    c_arr = np.array([10, 3, 10, 77, 0, 3], dtype=np.int64)
    c_single = np.array([3], dtype=np.int64)
    c_markers = rng.choice(180, size=32, replace=False)
    for sel in (
        slice(None),
        (slice(None), c_single),
        (slice(None), c_markers),
        (slice(11, 219), slice(5, 140)),
        (r_arr[:, None], c_arr),
    ):
        a0 = X0[sel]
        a4 = X4[sel]
        np.testing.assert_array_equal(a4.tocsr().toarray(), a0.tocsr().toarray())
        np.testing.assert_array_equal(a4.tocsc().toarray(), a0.tocsc().toarray())
        np.testing.assert_array_equal(a4.toarray(order="C"), a0.toarray(order="C"))
        np.testing.assert_array_equal(a4.toarray(order="F"), a0.toarray(order="F"))

    # 2. Raw scan & reductions (raw + EVAL_LUT log1p + EVAL_LUT c_post + INLINE colmul->log1p)
    col_mask = rng.random(180) < 0.3
    sr0 = X0.store.scan_raw(col_mask)
    sr4 = X4.store.scan_raw(col_mask)
    for k in ("row_nnz", "row_sum", "col_nnz", "col_sum", "row_mask_sum"):
        np.testing.assert_array_equal(sr4[k], sr0[k])
    np.testing.assert_allclose(sr4["col_sumsq"], sr0["col_sumsq"], rtol=1e-12)

    row_scales = rng.uniform(0.5, 2.0, size=523)
    col_scales = rng.uniform(0.5, 2.0, size=180)
    pipes = [
        lambda M: M,
        lambda M: (M * row_scales[:, None]).log1p(),
        lambda M: (M * row_scales[:, None]).log1p() * col_scales[None, :],
        lambda M: (M * col_scales[None, :]).log1p() * row_scales[:, None],
    ]
    W_f64 = rng.standard_normal((180, 7))
    W_f32 = W_f64.astype(np.float32)
    U_f64 = rng.standard_normal((523, 5))
    U_f32 = U_f64.astype(np.float32)
    W_sp = sp.random_array((180, 9), density=0.15, format="csr", random_state=rng)
    codes_small = rng.integers(-1, 5, size=523, dtype=np.int32)
    codes_many = rng.integers(0, 60, size=523, dtype=np.int32)

    for build_view in pipes:
        V0 = build_view(X0)
        V4 = build_view(X4)
        for ax in (None, 0, 1):
            np.testing.assert_allclose(V4.sum(axis=ax), V0.sum(axis=ax), rtol=1e-12, atol=1e-12)
            np.testing.assert_allclose(V4.min(axis=ax), V0.min(axis=ax), rtol=1e-12, atol=1e-12)
            np.testing.assert_allclose(V4.max(axis=ax), V0.max(axis=ax), rtol=1e-12, atol=1e-12)
        for ax in (0, 1):
            np.testing.assert_array_equal(V4.axis_nnz(axis=ax), V0.axis_nnz(axis=ax))
            m0, v0 = V0.mean_var(axis=ax)
            m4, v4 = V4.mean_var(axis=ax)
            np.testing.assert_allclose(m4, m0, rtol=1e-12, atol=1e-12)
            np.testing.assert_allclose(v4, v0, rtol=1e-12, atol=1e-12)

        np.testing.assert_allclose(V4[:, c_markers].toarray(), V0[:, c_markers].toarray(), rtol=1e-12, atol=1e-12)
        np.testing.assert_allclose(V4[:, c_markers].tocsc().toarray(), V0[:, c_markers].tocsc().toarray(), rtol=1e-12, atol=1e-12)
        np.testing.assert_allclose(V4.row_topn_sums([1, 3, 10]), V0.row_topn_sums([1, 3, 10]), rtol=1e-12, atol=1e-12)
        np.testing.assert_allclose(V4 @ W_f64, V0 @ W_f64, rtol=1e-12, atol=1e-12)
        np.testing.assert_allclose(V4.astype(np.float32) @ W_f32, V0.astype(np.float32) @ W_f32, rtol=1e-5, atol=1e-5)
        np.testing.assert_allclose(V4 @ W_sp, V0 @ W_sp, rtol=1e-12, atol=1e-12)
        np.testing.assert_allclose(V4.T @ U_f64, V0.T @ U_f64, rtol=1e-12, atol=1e-12)
        np.testing.assert_allclose(
            V4.astype(np.float32).T @ U_f32, V0.astype(np.float32).T @ U_f32, rtol=1e-5, atol=1e-5
        )
        # Sliced SpMM & rSpMM
        r_sub = rng.choice(523, size=111, replace=False)
        c_sub = rng.choice(180, size=73, replace=False)
        np.testing.assert_allclose(
            V4[r_sub][:, c_sub] @ W_f64[c_sub], V0[r_sub][:, c_sub] @ W_f64[c_sub], rtol=1e-12, atol=1e-12
        )
        np.testing.assert_allclose(
            V4[r_sub][:, c_sub].T @ U_f64[r_sub], V0[r_sub][:, c_sub].T @ U_f64[r_sub], rtol=1e-12, atol=1e-12
        )

        for codes, ng in ((codes_small, 5), (codes_many, 60)):
            g0 = V0.group_reduce(codes, n_groups=ng, nnz=True, sum=True, sumsq=True)
            g4 = V4.group_reduce(codes, n_groups=ng, nnz=True, sum=True, sumsq=True)
            np.testing.assert_array_equal(g4["nnz"], g0["nnz"])
            np.testing.assert_allclose(g4["sum"], g0["sum"], rtol=1e-12, atol=1e-12)
            np.testing.assert_allclose(g4["sumsq"], g0["sumsq"], rtol=1e-12, atol=1e-12)

    # 3. PCA & Wilcoxon parity
    L0 = (X0 * row_scales[:, None]).log1p()
    L4 = (X4 * row_scales[:, None]).log1p()
    pca0 = sscm.linalg.pca(L0, n_components=5, random_state=0)
    pca4 = sscm.linalg.pca(L4, n_components=5, random_state=0)
    np.testing.assert_allclose(pca4.singular_values, pca0.singular_values, rtol=1e-5, atol=1e-5)
    np.testing.assert_allclose(np.abs(pca4.X_pca), np.abs(pca0.X_pca), rtol=1e-4, atol=1e-4)

    gid = rng.integers(0, 4, size=523, dtype=np.int32)
    np.testing.assert_allclose(L4.group_reduce(gid, 4)["sum"], L0.group_reduce(gid, 4)["sum"], rtol=1e-12, atol=1e-12)

    # 4. End-to-end DeviceSSCMMatrix & SSCMDataLoader (`vram`, `stream` zero-upfront-RAM, `cpu`) across `dense`, `csr`, `tokens`!
    from sscm.cuda import DeviceSSCMMatrix
    try:
        from sscm_torch import SSCMDataLoader
    except ImportError:
        return

    L4_f32 = L4.astype(np.float32)
    ref_l4 = L0.astype(np.float32).toarray()
    dev_m = DeviceSSCMMatrix(L4_f32, backend="emu")
    np.testing.assert_allclose(dev_m @ W_f32, L0.astype(np.float32) @ W_f32, rtol=1e-5, atol=1e-5)

    for res in ("vram", "stream", "cpu"):
        dl_dense = SSCMDataLoader(
            dataset=L4_f32, batch_size=64, shuffle=False, mode="dense", cols=c_markers,
            residence=res, backend="emu" if res != "cpu" else None, as_torch=False,
        )
        if res == "stream":
            assert dl_dense.cpu_matrix.store.tile_height == 16  # kept compact without upfront full-store transcode!
        got_d = np.vstack(list(dl_dense))
        np.testing.assert_allclose(got_d, ref_l4[:, c_markers], rtol=1e-5, atol=1e-5)

        dl_csr = SSCMDataLoader(
            dataset=L4_f32, batch_size=64, shuffle=False, mode="csr",
            residence=res, backend="emu" if res != "cpu" else None, as_torch=False,
        )
        csr_parts = [sp.csr_matrix((iv, ix, ip), shape=(len(ip) - 1, 180)) for ip, ix, iv in dl_csr]
        np.testing.assert_allclose(sp.vstack(csr_parts).toarray(), ref_l4, rtol=1e-5, atol=1e-5)

        dl_tok = SSCMDataLoader(
            dataset=L4_f32, batch_size=64, shuffle=False, mode="tokens",
            residence=res, backend="emu" if res != "cpu" else None, as_torch=False,
        )
        reconstructed = np.zeros_like(ref_l4)
        cur_r = 0
        for tb in dl_tok:
            for bi in range(len(tb.lengths)):
                ln = int(tb.lengths[bi])
                if ln > 0:
                    reconstructed[cur_r + bi, tb.col_ids[bi, :ln]] = tb.values[bi, :ln]
            cur_r += len(tb.lengths)
        np.testing.assert_allclose(reconstructed, ref_l4, rtol=1e-5, atol=1e-5)


def test_chunks_dense_transcode_concat_and_io(tmp_path: Path) -> None:
    csr = _make_ultrasparse_csr(310, 96, mean_nnz=3.5, seed=321)
    # Unaligned CSR chunks (37 + 80 + 193 = 310)
    st_ch = sscm.Store.from_csr_chunks([csr[:37], csr[37:117], csr[117:]], tile_height=16, validate=True)
    assert st_ch.tile_height == 16
    np.testing.assert_array_equal(sscm.SSCMMatrix(st_ch).toarray(), csr.toarray())

    # Dense encode
    st_dn = sscm.Store.from_dense(csr.toarray(), tile_height=8, validate=True)
    assert st_dn.tile_height == 8
    np.testing.assert_array_equal(sscm.SSCMMatrix(st_dn).toarray(), csr.toarray())

    # Transcode tile_height=16 -> tile_height=1, tile_height=1 -> tile_height=4 with row/col subsets & duplicates
    st_b0 = st_ch.compact_subset(tile_height=1, validate=True)
    assert st_b0.tile_height == 1
    np.testing.assert_array_equal(sscm.SSCMMatrix(st_b0).toarray(), csr.toarray())

    r_sel = np.array([309, 0, 17, 17, 128, 64], dtype=np.int64)
    c_sel = np.array([5, 0, 5, 95, 42], dtype=np.int64)
    st_sub = st_ch.compact_subset(r_sel, c_sel, tile_height=4, validate=True)
    assert st_sub.tile_height == 4
    np.testing.assert_array_equal(sscm.SSCMMatrix(st_sub).toarray(), csr[r_sel][:, c_sel].toarray())

    st_rslice = st_ch.slice_rows(r_sel, validate=True)
    np.testing.assert_array_equal(sscm.SSCMMatrix(st_rslice).toarray(), csr[r_sel].toarray())

    # Concat stores (aligned & unaligned grid-row shards)
    s_aligned_1 = sscm.Store.from_csr(csr[:128], tile_height=16, validate=True)
    s_aligned_2 = sscm.Store.from_csr(csr[128:], tile_height=16, validate=True)
    s_cat_al = sscm.Store.concat([s_aligned_1, s_aligned_2], validate=True)
    np.testing.assert_array_equal(sscm.SSCMMatrix(s_cat_al).toarray(), csr.toarray())

    s_unal_1 = sscm.Store.from_csr(csr[:100], tile_height=16, validate=True)
    s_unal_2 = sscm.Store.from_csr(csr[100:], tile_height=16, validate=True)
    s_cat_un = sscm.Store.concat([s_unal_1, s_unal_2], validate=True)
    np.testing.assert_array_equal(sscm.SSCMMatrix(s_cat_un).toarray(), csr.toarray())

    # HDF5 & Zarr write_elem / read_elem / selective read_rows
    import h5py
    import zarr

    X_log = (sscm.SSCMMatrix(st_ch, dtype=np.float32) * np.linspace(1.0, 2.0, 310)[:, None]).log1p()
    ref_dense = X_log.toarray()

    h5_path = tmp_path / "tiles.h5ad"
    with h5py.File(h5_path, "w") as f:
        write_elem(f, "X", X_log)
    with h5py.File(h5_path, "r") as f:
        X_rt = read_elem(f["X"])
    assert X_rt.store.tile_height == 16
    np.testing.assert_allclose(X_rt.toarray(), ref_dense, rtol=1e-6)

    # Selective read_rows: aligned slice, unaligned slice, random duplicate rows, empty slice
    np.testing.assert_allclose(read_rows(h5_path, slice(16, 64)).toarray(), ref_dense[16:64], rtol=1e-6)
    np.testing.assert_allclose(read_rows(h5_path, slice(7, 53)).toarray(), ref_dense[7:53], rtol=1e-6)
    np.testing.assert_allclose(read_rows(h5_path, r_sel).toarray(), ref_dense[r_sel], rtol=1e-6)
    assert read_rows(h5_path, slice(10, 10)).shape == (0, 96)

    z_path = tmp_path / "tiles.zarr"
    zg = zarr.open_group(str(z_path), mode="w")
    write_elem(zg, "X", X_log)
    np.testing.assert_allclose(read_rows(z_path, slice(5, 70)).toarray(), ref_dense[5:70], rtol=1e-6)
    np.testing.assert_allclose(read_rows(z_path, r_sel).toarray(), ref_dense[r_sel], rtol=1e-6)


def test_corrupt_tail_subrow_rejected() -> None:
    import struct
    from .conformance.ref_decoder import xxh64_ref

    csr4 = sp.csr_matrix(np.array([[1, 0], [0, 0], [0, 0], [0, 2]], dtype=np.uint32))
    st4 = sscm.Store.from_csr(csr4, tile_height=4, validate=True)
    d = bytearray(st4.framed_data_view())
    a = bytearray(st4.framed_aux_view())

    # Forge n_rows = 2 (grid_rows is still 1 for both N=4 and N=2 at tile_height=4!) and recompute header xxHash64
    struct.pack_into("<Q", d, 16, 2)
    struct.pack_into("<Q", d, 56, xxh64_ref(d[:56]))
    struct.pack_into("<Q", a, 16, 2)
    struct.pack_into("<Q", a, 56, xxh64_ref(a[:56]))

    with pytest.raises(Exception):
        decode_store_ref(d, a)
    with pytest.raises(CorruptFormatError):
        sscm.Store(bytes(d), bytes(a), verify_checksum=True, validate=True)


def test_ultrawide_tile_scratch_and_corrupt_m_cap() -> None:
    # 1. Ultra-wide + ultra-sparse: N=65_536, G=600_000 with 120_000 active cols and tile_height=64 -> U > 7.5M while max_grid_row_nnz <= 256
    N, G = 65_536, 600_000
    nnz = 120_000
    rows = np.arange(nnz, dtype=np.int64) % N
    cols = (np.arange(nnz, dtype=np.int64) * 5) % G
    vals = np.ones(nnz, dtype=np.uint32)
    csr = sp.csr_matrix((vals, (rows, cols)), shape=(N, G))

    st_uw = sscm.Store.from_csr(csr, tile_height=64, max_grid_cols=1, validate=True)
    X = sscm.SSCMMatrix(st_uw)
    info = X.store.info
    assert info["max_tile_cap"] >= 7_000_000
    assert info["max_grid_row_nnz"] <= 256
    assert (X.tocsr() != csr).nnz == 0
    W = np.ones((G, 2), dtype=np.float32)
    np.testing.assert_allclose(X @ W, csr @ W, rtol=1e-5)
    st_b0 = X.store.compact_subset(np.arange(256, dtype=np.int64), tile_height=1, validate=True)
    assert (sscm.SSCMMatrix(st_b0).tocsr() != csr[:256]).nnz == 0

    # 2. Forged Zone-0 ms > max_grid_row_nnz (<= Us) on wide grid column (Us >= 50_000 >> max_grid_row_nnz <= 2):
    r_w = np.arange(50_000, dtype=np.int64)
    c_w = np.arange(50_000, dtype=np.int64)
    csr_wide_m1 = sp.csr_matrix((np.ones(50_000, dtype=np.uint32), (r_w, c_w)), shape=(50_000, 50_000))
    for th in (1, 4):
        st_ok = sscm.Store.from_csr(csr_wide_m1, tile_height=th, max_grid_cols=1, validate=True)
        assert st_ok.info["max_grid_row_nnz"] <= 4
        assert st_ok.info["max_tile_cap"] >= 50_000
        d_bad = bytearray(st_ok.framed_data_view())
        d_bad[64] = 0xFF
        d_bad[65] = 0xFF
        d_bad[66] = 0xFF
        st_unval = sscm.Store(bytes(d_bad), bytes(st_ok.framed_aux_view()), verify_checksum=False, validate=False)
        with pytest.raises(CorruptFormatError):
            st_unval.validate()
        mat_bad = sscm.SSCMMatrix(st_unval, dtype=np.float32)
        for fn in (
            lambda: mat_bad.tocsr(),
            lambda: mat_bad[:16, :16].toarray(),
            lambda: mat_bad.mean_var(axis=0),
            lambda: mat_bad @ np.ones((50_000, 2), dtype=np.float32),
        ):
            try:
                _ = fn()
            except CorruptFormatError:
                pass
