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


def _make_csr(seed: int, shape: tuple[int, int], density: float = 0.16) -> sp.csr_matrix:
    rng = np.random.default_rng(seed)
    mask = rng.random(shape) < density
    vals = rng.geometric(p=0.35, size=shape).astype(np.int32)
    return sp.csr_matrix(np.where(mask, vals, 0))


def test_standalone_save_and_load_store_atomic(tmp_path: Path):
    csr = _make_csr(10, (120, 80))
    st = sscm.encode_csr(csr, validate=True)
    dst = tmp_path / "my_store.sscm"

    sscm.save_store(st, dst)
    assert (dst / "data.bin").is_file()
    assert (dst / "aux.bin").is_file()

    with pytest.raises(FileExistsError):
        sscm.save_store(st, dst, overwrite=False)

    loaded = sscm.load_store(dst, verify_checksum=True, validate_records=True)
    np.testing.assert_array_equal(sscm.SSCMMatrix(loaded).toarray(), csr.toarray())

    # Overwrite atomically with a new store
    csr2 = _make_csr(11, (60, 40))
    st2 = sscm.encode_csr(csr2)
    sscm.save_store(st2, dst, overwrite=True)
    loaded2 = sscm.load_store(dst, validate_records=True)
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
            sscm.write_elem(f, "X", X_norm)
            layers = f.create_group("layers")
            sscm.write_elem(layers, "counts", X_raw)
            sscm.write_elem(layers, "multi", X_multi)
            sscm.write_elem(layers, "transposed", X_raw.T)
            # Verify HDF5 hard-link deduplication: `X/data` and `layers/counts/data` share the exact file offset!
            f.flush()
            assert f["X/data"].id.get_offset() > 0
            assert f["X/data"].id.get_offset() == f["layers/counts/data"].id.get_offset()

        with h5py.File(target, "r") as f:
            got_norm = sscm.read_elem(f["X"])
            got_raw = sscm.read_elem(f["layers/counts"])
            got_multi = sscm.read_elem(f["layers/multi"])
            got_t = sscm.read_elem(f["layers/transposed"])
    else:
        root = zarr.open_group(str(target), mode="w")
        sscm.write_elem(root, "X", X_norm)
        layers = root.create_group("layers")
        sscm.write_elem(layers, "counts", X_raw)
        sscm.write_elem(layers, "multi", X_multi)
        sscm.write_elem(layers, "transposed", X_raw.T)

        root_r = zarr.open_group(str(target), mode="r")
        got_norm = sscm.read_elem(root_r["X"])
        got_raw = sscm.read_elem(root_r["layers/counts"])
        got_multi = sscm.read_elem(root_r["layers/multi"])
        got_t = sscm.read_elem(root_r["layers/transposed"])

    # Verify in-memory `Store` deduplication across `X` and `layers/counts`!
    assert got_norm.store is got_raw.store
    np.testing.assert_array_equal(got_raw.toarray(), X_raw.toarray())
    np.testing.assert_allclose(got_norm.toarray(), X_norm.toarray(), rtol=1e-12, atol=1e-12)
    np.testing.assert_allclose(got_multi.toarray(), X_multi.toarray(), rtol=1e-12, atol=1e-12)
    np.testing.assert_array_equal(got_t.toarray(), X_raw.T.toarray())

    # Selective `read_rows` (non-contiguous + duplicate rows, single & multi-formula, without loading full store!)
    sel_rows = np.array([145, 3, 77, 3, 0, 112], dtype=np.int64)
    sub_norm = sscm.read_rows(target, sel_rows, elem_path="X", max_gap_bytes=0)
    assert sub_norm.shape == (len(sel_rows), G)
    np.testing.assert_allclose(sub_norm.toarray(), X_norm.toarray()[sel_rows], rtol=1e-12, atol=1e-12)

    sel_multi = np.array([110, 5, 55, 42, 12, 95], dtype=np.int64)
    sub_multi = sscm.read_rows(target, sel_multi, elem_path="layers/multi", max_gap_bytes=0)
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

    sscm.convert_h5ad(src_csr, dst_csr, chunk_rows=32)
    with h5py.File(dst_csr, "r") as f:
        assert f["X"].attrs["encoding-type"] == "sscm_matrix"
        assert "_index" in f["obs"]
        X_conv = sscm.read_elem(f["X"])
    assert X_conv.dtype == np.dtype("float32")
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
    assert "TIER_FAST_LUT16" in diag
    assert "LowRankOffset" in diag
    assert "987654" not in diag
