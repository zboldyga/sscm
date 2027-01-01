"""Tests for `.h5ad` / `.zarr` I/O, layer deduplication, `read_rows`, `convert_h5ad`, and introspection surfaces."""

from __future__ import annotations

from pathlib import Path

import h5py
import numpy as np
import pytest
import scipy.sparse as sp
import zarr

import sscm
import sscm._io as _io_mod
from sscm.io import read_elem, read_rows, write_elem


def _make_csr(seed: int, shape: tuple[int, int], density: float = 0.16) -> sp.csr_matrix:
    rng = np.random.default_rng(seed)
    mask = rng.random(shape) < density
    vals = rng.geometric(p=0.35, size=shape).astype(np.int32)
    return sp.csr_matrix(np.where(mask, vals, 0))


def test_standalone_store_save_and_open_atomic(tmp_path: Path):
    csr = _make_csr(10, (120, 80))
    st = sscm.Store.from_csr(csr, validate=True)
    dst = tmp_path / "my_store.sscm"

    st.save(dst)
    assert (dst / "data.bin").is_file()
    assert (dst / "aux.bin").is_file()

    with pytest.raises(FileExistsError):
        st.save(dst, overwrite=False)

    loaded = sscm.Store.open(dst, mmap=False, verify_checksum=True, validate=True)
    np.testing.assert_array_equal(sscm.SSCMMatrix(loaded).toarray(), csr.toarray())
    with sscm.Store.open(dst, verify_checksum=True, validate=True) as mm_loaded:
        np.testing.assert_array_equal(sscm.SSCMMatrix(mm_loaded).toarray(), csr.toarray())

    # Overwrite atomically with a new store
    csr2 = _make_csr(11, (60, 40))
    st2 = sscm.Store.from_csr(csr2)
    st2.save(dst, overwrite=True)
    loaded2 = sscm.Store.open(dst, mmap=False, validate=True)
    np.testing.assert_array_equal(sscm.SSCMMatrix(loaded2).toarray(), csr2.toarray())
    # Verify no leftover temp dirs
    assert [p.name for p in tmp_path.iterdir()] == ["my_store.sscm"]


@pytest.mark.parametrize("fmt", ["h5ad", "zarr"])
def test_container_roundtrip_pipelines_dedup_and_selective_read_rows(
    tmp_path: Path, fmt: str, monkeypatch: pytest.MonkeyPatch
):
    # Force `_pread_parallel` on HDF5 even on compact test files so multi-threaded `os.pread` + 64B tail zero-copy
    # pinning is exercised directly!
    monkeypatch.setattr(_io_mod, "_PREAD_MIN_BYTES", 256)
    monkeypatch.setattr(_io_mod, "_PREAD_PIECE_BYTES", 2048)

    rng = np.random.default_rng(2026)
    N, G = 160, 90
    csr = _make_csr(22, (N, G), density=0.2)
    X_raw = sscm.SSCMMatrix(csr, dtype=np.float32)

    r_w = rng.uniform(0.4, 2.1, size=(N, 1))
    c_w = rng.uniform(0.6, 1.5, size=(1, G))
    gid = rng.integers(-1, 3, size=N, dtype=np.int32)
    tab = rng.normal(0.0, 0.3, size=(3, G))
    u_lr = rng.normal(0.0, 0.2, size=(N, 2))
    v_lr = rng.normal(0.0, 0.2, size=(G, 2))

    # `X_norm` shares the exact same `Store` as `X_raw` while carrying `phi_core`, `r_post`, `c_post`, and CompositeOffset!
    X_norm = (
        (np.log1p(X_raw.astype(np.float64) * r_w) * c_w)
        .add_group_offset(gid, tab, row_scale=rng.uniform(0.5, 1.5, size=N), subtract=True)
        .add_offset(sscm.LowRankOffset(u_lr, v_lr))
    )
    assert X_norm.store is X_raw.store

    # Also build a multi-formula `vstack` matrix
    m_a = np.log1p(sscm.SSCMMatrix(_make_csr(31, (40, G)), dtype=np.float64))
    m_b = np.sqrt(sscm.SSCMMatrix(_make_csr(32, (30, G)), dtype=np.float64)) - rng.normal(0, 0.1, size=(1, G))
    m_c = np.log1p(sscm.SSCMMatrix(_make_csr(33, (50, G)), dtype=np.float64))
    X_multi = sscm.vstack([m_a, m_b, m_c])
    assert X_multi._multi is not None and X_multi._multi.n_pipes == 2

    target = tmp_path / f"container.{fmt}"
    if fmt == "h5ad":
        with h5py.File(target, "w") as f:
            write_elem(f, "X", X_norm)
            layers = f.create_group("layers")
            write_elem(layers, "counts", X_raw)
            write_elem(layers, "multi", X_multi)
            write_elem(layers, "transposed", X_raw.T)
            # Verify HDF5 hard-link deduplication: `X/data` and `layers/counts/data` share the exact file offset!
            f.flush()
            assert f["X/data"].id.get_offset() > 0
            assert f["X/data"].id.get_offset() == f["layers/counts/data"].id.get_offset()

        with h5py.File(target, "r") as f:
            got_norm = read_elem(f["X"])
            got_raw = read_elem(f["layers/counts"])
            got_multi = read_elem(f["layers/multi"])
            got_t = read_elem(f["layers/transposed"])
    else:
        root = zarr.open_group(str(target), mode="w")
        write_elem(root, "X", X_norm)
        layers = root.create_group("layers")
        write_elem(layers, "counts", X_raw)
        write_elem(layers, "multi", X_multi)
        write_elem(layers, "transposed", X_raw.T)

        root_r = zarr.open_group(str(target), mode="r")
        got_norm = read_elem(root_r["X"])
        got_raw = read_elem(root_r["layers/counts"])
        got_multi = read_elem(root_r["layers/multi"])
        got_t = read_elem(root_r["layers/transposed"])

    # Verify in-memory `Store` deduplication across `X` and `layers/counts`!
    assert got_norm.store is got_raw.store
    np.testing.assert_array_equal(got_raw.toarray(), X_raw.toarray())
    np.testing.assert_allclose(got_norm.toarray(), X_norm.toarray(), rtol=1e-12, atol=1e-12)
    np.testing.assert_allclose(got_multi.toarray(), X_multi.toarray(), rtol=1e-12, atol=1e-12)
    np.testing.assert_array_equal(got_t.toarray(), X_raw.T.toarray())

    # Selective `read_rows` (non-contiguous + duplicate rows, single & multi-formula, without loading full store!)
    sel_rows = np.array([145, 3, 77, 3, 0, 112], dtype=np.int64)
    sub_norm = read_rows(target, sel_rows, elem_path="X", max_gap_bytes=0)
    assert sub_norm.shape == (len(sel_rows), G)
    np.testing.assert_allclose(sub_norm.toarray(), X_norm.toarray()[sel_rows], rtol=1e-12, atol=1e-12)

    sel_multi = np.array([110, 5, 55, 42, 12, 95], dtype=np.int64)
    sub_multi = read_rows(target, sel_multi, elem_path="layers/multi", max_gap_bytes=0)
    np.testing.assert_allclose(sub_multi.toarray(), X_multi.toarray()[sel_multi], rtol=1e-12, atol=1e-12)


def test_convert_h5ad_streaming(tmp_path: Path):
    csr = _make_csr(99, (130, 75), density=0.18).astype(np.float32)
    src_csr = tmp_path / "src_csr.h5ad"
    dst_csr = tmp_path / "dst_sscm.h5ad"

    with h5py.File(src_csr, "w") as f:
        g = f.create_group("X")
        g.attrs["encoding-type"] = "csr_matrix"
        g.attrs["encoding-version"] = "0.1.0"
        g.attrs["shape"] = list(csr.shape)
        g.create_dataset("data", data=csr.data)
        g.create_dataset("indices", data=csr.indices)
        g.create_dataset("indptr", data=csr.indptr)
        obs = f.create_group("obs")
        obs.create_dataset("_index", data=np.arange(130, dtype=np.int64))

    with sscm.read(src_csr, backed=True) as backed:
        assert backed.X.dtype == np.uint32
        assert backed.X.to_memory().dtype == np.uint32

    sscm.write(dst_csr, src_csr, chunk_rows=32)
    with h5py.File(dst_csr, "r") as f:
        assert f["X"].attrs["encoding-type"] == "sscm_matrix"
        assert "_index" in f["obs"]
        X_conv = read_elem(f["X"])
    assert X_conv.dtype == np.dtype("uint32")
    np.testing.assert_array_equal(X_conv.toarray(), csr.toarray())


def test_three_introspection_surfaces_repr_advisories_and_privacy_diagnostics():
    # Build >256 KiB compressed store so UNCOMPACTED_VIEW check triggers realistically
    csr = _make_csr(555, (1800, 1200), density=0.18)
    X = sscm.SSCMMatrix(csr, dtype=np.float32)
    assert X.store.nbytes > (256 << 10)

    # 1. `__repr__`: concise 2-line format, NO CSR ratio, NO C tier jargon
    r_raw = repr(X)
    assert len(r_raw.splitlines()) == 2
    assert "raw integer counts" in r_raw
    assert "CSR" not in r_raw and "TIER_" not in r_raw

    r_vec = np.ones((1800, 1), dtype=np.float64) * 1.5
    c_vec = np.linspace(0.5, 2.0, 1200)[None, :]
    X_fast = np.log1p(X * r_vec) * c_vec
    r_fast = repr(X_fast)
    assert len(r_fast.splitlines()) == 2
    assert "log1p(" in r_fast
    assert len(X_fast.check_performance()) == 0

    # 2. `check_performance()`:
    # (a) `[SAME OUTPUT]` on small slice view retaining >2x parent Store RAM
    view_small = X_fast[:50, :100]
    rep_view = view_small.check_performance()
    assert len(rep_view.same_output_items) == 1
    assert rep_view.same_output_items[0].code == "UNCOMPACTED_VIEW"
    assert rep_view.same_output_items[0].changes_values is False
    assert "[SAME OUTPUT]" in str(rep_view)
    # Compacting via `.copy()` clears the advisory!
    assert len(view_small.copy().check_performance()) == 0

    # (b) `[INFO — ORDER MATTERS]` on `COLMUL` before `log1p` (nonlinearity / Jensen's inequality)
    X_inline = np.log1p(X * c_vec)
    rep_inline = X_inline.check_performance()
    assert len(rep_inline.order_sensitive_items) == 1
    adv = rep_inline.order_sensitive_items[0]
    assert adv.category == "INFO — ORDER MATTERS"
    assert adv.changes_values is True
    assert "Jensen" in adv.detail and "not mathematically equivalent" in adv.detail.lower()

    # 3. `diagnostics()`: includes technical telemetry & tier, ZERO dataset values or sentinel strings
    secret_val = 987654.321
    X_secret = X_fast - np.full((1, 1200), secret_val, dtype=np.float64)
    diag = X_secret.diagnostics()
    assert "SSCMDiagnostics" in diag
    assert "TIER_FAST_LUT" in diag
    assert "LowRankOffset" in diag
    assert "987654" not in diag


@pytest.mark.parametrize("fmt", ["h5ad", "zarr"])
@pytest.mark.parametrize("tile_height", [1, 16])
@pytest.mark.parametrize("u_card", [1, 12, 420])  # exercises SVEC_CONST, SVEC_FIXED, SVEC_DAC2, and SVEC_DAC3!
def test_compact_dict_vec_ram_disk_backward_compat_and_selective_reads(
    tmp_path: Path, fmt: str, tile_height: int, u_card: int
):
    from sscm._transforms import DictVec

    rng = np.random.default_rng(700 + tile_height + u_card)
    N, G = 3200, 96
    # Ultra-sparse count matrix (~2 nnz/row) mimicking unbinned spatial / CRISPR gRNA regimes
    csr = _make_csr(88 + tile_height, (N, G), density=0.022)
    X_raw = sscm.SSCMMatrix(csr, tile_height=tile_height)

    # Skewed discrete scale factors (so DAC2/DAC3 as well as CONST/FIXED are exercised!)
    palette = 1e4 / np.arange(1, u_card + 1, dtype=np.float64)
    if u_card > 1:
        palette[0] = 0.0
    if u_card > 2:
        palette[1] = -0.0
    if u_card == 1:
        sf = np.full(N, 2.5, dtype=np.float64)
    else:
        # Skew 75% into top 3 entries, 20% into next 12, 5% across full palette -> triggers DAC2/DAC3!
        u_draw = rng.random(N)
        idx = np.where(
            u_draw < 0.75,
            rng.integers(0, min(3, u_card), size=N),
            np.where(u_draw < 0.95, rng.integers(0, min(15, u_card), size=N), rng.integers(0, u_card, size=N)),
        )
        sf = palette[idx]
    rp_pal = np.linspace(0.5, 1.75, max(1, min(u_card, 20)), dtype=np.float64)
    if len(rp_pal) > 1:
        rp_pal[0] = 0.0
    rp = rp_pal[rng.integers(0, len(rp_pal), size=N)]
    idf = rng.uniform(0.5, 2.5, size=(1, G))

    # 1a. Pure `OP_ROWMUL -> OP_LOG1P` (`w1_dict` fast path!) + 1b. with `r_post`
    X_cp10k = np.log1p(X_raw.astype(np.float64) * sf[:, None]).astype(np.float32)
    ref_cp10k = np.log1p(csr.toarray().astype(np.float64) * sf[:, None]).astype(np.float32)
    np.testing.assert_allclose(X_cp10k.toarray(), ref_cp10k, rtol=1e-6, atol=1e-6)
    np.testing.assert_allclose(X_cp10k.mean_var(axis=0)[0], ref_cp10k.mean(axis=0), rtol=1e-5, atol=1e-6)

    X_norm64 = np.log1p(X_raw.astype(np.float64) * sf[:, None]) * rp[:, None]
    X_norm = X_norm64.astype(np.float32)
    assert isinstance(X_norm.pipeline.ops[0].vec, DictVec)
    assert isinstance(X_norm.pipeline.r_post, DictVec)
    assert X_norm.nbytes < X_raw.nbytes + N * 4  # unified succinct RAM is >4x smaller than two float64[N] vectors!

    ref_dense_f64 = np.log1p(csr.toarray().astype(np.float64) * sf[:, None]) * rp[:, None]
    ref_dense = ref_dense_f64.astype(np.float32)
    np.testing.assert_allclose(X_norm64.toarray(), ref_dense_f64, rtol=1e-13, atol=1e-13)
    np.testing.assert_allclose(X_norm.toarray(), ref_dense, rtol=1e-6, atol=1e-6)
    np.testing.assert_allclose(X_norm.tocsr().toarray(), ref_dense, rtol=1e-6, atol=1e-6)

    W64 = rng.standard_normal((G, 8))
    U64 = rng.standard_normal((N, 8))
    np.testing.assert_allclose(X_norm64 @ W64, ref_dense_f64 @ W64, rtol=1e-12, atol=1e-12)
    np.testing.assert_allclose(X_norm64.T @ U64, ref_dense_f64.T @ U64, rtol=1e-12, atol=1e-12)

    W = W64.astype(np.float32)
    U = U64.astype(np.float32)
    np.testing.assert_allclose(X_norm @ W, ref_dense @ W, rtol=1e-4, atol=1e-4)
    np.testing.assert_allclose(X_norm.T @ U, ref_dense.T @ U, rtol=1e-4, atol=1e-4)

    # 2. EVAL_INLINE view (`OP_ROWMUL -> OP_COLMUL -> OP_LOG1P` + `r_post`)
    X_inline = (np.log1p((X_raw.astype(np.float64) * sf[:, None]) * idf) * rp[:, None]).astype(np.float32)
    ref_inline = (np.log1p((csr.toarray().astype(np.float64) * sf[:, None]) * idf) * rp[:, None]).astype(np.float32)
    np.testing.assert_allclose(X_inline.toarray(), ref_inline, rtol=1e-5, atol=1e-5)
    np.testing.assert_allclose(X_inline @ W, ref_inline @ W, rtol=1e-4, atol=1e-4)

    # 3. GPU EmuBackend verification (`DeviceSSCMMatrix` across 64-element DAC block boundaries)
    if fmt == "h5ad":
        emu_rows = np.array([0, 1, 63, 64, 65, 127, 128, N - 1], dtype=np.int64)
        dev_mat = X_norm.to("emu")
        np.testing.assert_allclose(dev_mat.read_dense(rows=emu_rows), ref_dense[emu_rows], rtol=1e-5, atol=1e-5)

    # 4. Unified byte-identical RAM & disk `.h5ad` / `.zarr`, full `read_elem`, and selective `read_rows`
    dst = tmp_path / f"compact_{u_card}_{tile_height}.{fmt}"
    if fmt == "h5ad":
        with h5py.File(dst, "w") as f:
            write_elem(f, "X", X_norm)
            assert f["X/pipeline/op_vec_0"].attrs["sscm_vec_encoding"] == "svec_dac_v1"
            blob_bytes = int(f["X/pipeline/op_vec_0"].shape[0])
            assert blob_bytes == X_norm.pipeline.ops[0].vec.nbytes  # 100% IDENTICAL bytes in RAM and on disk!
            assert blob_bytes < N * 3
        with h5py.File(dst, "r") as f:
            loaded = read_elem(f["X"])
    else:
        zg = zarr.open_group(str(dst), mode="w")
        write_elem(zg, "X", X_norm)
        assert zg["X/pipeline/op_vec_0"].attrs["sscm_vec_encoding"] == "svec_dac_v1"
        assert int(zg["X/pipeline/op_vec_0"].shape[0]) == X_norm.pipeline.ops[0].vec.nbytes
        zg_r = zarr.open_group(str(dst), mode="r")
        loaded = read_elem(zg_r["X"])

    assert isinstance(loaded.pipeline.ops[0].vec, DictVec)
    assert isinstance(loaded.pipeline.r_post, DictVec)
    np.testing.assert_array_equal(loaded.pipeline.ops[0].vec.blob, X_norm.pipeline.ops[0].vec.blob)
    np.testing.assert_array_equal(loaded.toarray(), X_norm.toarray())

    # Contiguous slice & scattered/duplicate random-row `read_rows` across superblock boundaries
    sub_slice = read_rows(dst, slice(900, 2250), elem_path="X")
    np.testing.assert_array_equal(sub_slice.toarray(), X_norm.toarray()[900:2250])

    rand_rows = np.array([3199, 0, 1023, 1024, 1025, 2048, 512, 1024, 17], dtype=np.int64)
    sub_rand = read_rows(dst, rand_rows, elem_path="X", max_gap_bytes=0)
    np.testing.assert_array_equal(sub_rand.toarray(), X_norm.toarray()[rand_rows])

    # Unaligned byte-view construction remains 8-byte aligned & 0-ULP exact
    orig_blob = X_norm.pipeline.ops[0].vec.blob
    misaligned = np.empty(len(orig_blob) + 1, dtype=np.uint8)
    misaligned[1:] = orig_blob
    dv_unaligned = DictVec(misaligned[1:])
    assert (dv_unaligned.blob.ctypes.data & 7) == 0
    np.testing.assert_array_equal(dv_unaligned.to_numpy(), sf)

    # 5. Legacy backward compatibility: raw `float64[N]` dataset in `op_vec_0` & `r_post` still loads cleanly!
    if fmt == "h5ad":
        leg = tmp_path / "legacy.h5ad"
        with h5py.File(leg, "w") as f:
            write_elem(f, "X", X_norm)
            del f["X/pipeline/op_vec_0"]
            del f["X/pipeline/r_post"]
            f["X/pipeline"].create_dataset("op_vec_0", data=sf)
            f["X/pipeline"].create_dataset("r_post", data=rp)
        with h5py.File(leg, "r") as f:
            leg_full = read_elem(f["X"])
        np.testing.assert_array_equal(leg_full.toarray(), X_norm.toarray())
        leg_sub = read_rows(leg, rand_rows, elem_path="X")
        np.testing.assert_array_equal(leg_sub.toarray(), X_norm.toarray()[rand_rows])


def test_corrupt_large_svec_selective_read_raises_cleanly(tmp_path: Path):
    rng = np.random.default_rng(91)
    N, G = 265_000, 16  # > 128 KB SSCMSV01 blob exercises selective >128KB `read_rows` path
    csr = sp.random(N, G, density=0.02, format="csr", dtype=np.int32, random_state=rng)
    csr.data[:] = 1
    X = sscm.SSCMMatrix(csr)
    sf = rng.choice(np.linspace(0.5, 4.0, 300), size=N)
    Xn = np.log1p(X.astype(np.float64) * sf[:, None]).astype(np.float32)

    p = tmp_path / "large_svec.h5ad"
    with h5py.File(p, "w") as f:
        write_elem(f, "X", Xn)
        assert int(f["X/pipeline/op_vec_0"].shape[0]) > 131_072

    sub = read_rows(p, np.array([264_999, 0, 777, 131_072, 777], dtype=np.int64), elem_path="X")
    np.testing.assert_allclose(sub.toarray(), Xn[[264_999, 0, 777, 131_072, 777]].toarray(), rtol=1e-6, atol=1e-6)

    # Corrupt b0 in header -> must raise CorruptFormatError (never KeyError)
    with h5py.File(p, "r+") as f:
        f["X/pipeline/op_vec_0"][21] = 7
    with pytest.raises(sscm.CorruptFormatError):
        read_rows(p, np.array([0, 100], dtype=np.int64), elem_path="X")
