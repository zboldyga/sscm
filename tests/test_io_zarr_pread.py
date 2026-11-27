"""Tests for local Zarr parallel raw chunk `pread`, `32 MiB` Zarr chunks, repeatable `convert_h5ad` iterables,
and wide `tile_rows > 1` Tile Column planning (`< 0.02 bits/nnz` overhead).
"""

from __future__ import annotations

import json
from pathlib import Path

import h5py
import numpy as np
import pytest
import scipy.sparse as sp
import zarr

import sscm
import sscm._io as _io_mod
from sscm._plan import plan_layout
from sscm._transforms import DictVec


def _make_csr(seed: int, shape: tuple[int, int], density: float = 0.08) -> sp.csr_matrix:
    rng = np.random.default_rng(seed)
    nnz_est = max(1, int(round(shape[0] * shape[1] * density)))
    rows = rng.integers(0, shape[0], size=nnz_est, dtype=np.int32)
    cols = rng.integers(0, shape[1], size=nnz_est, dtype=np.int32)
    vals = rng.geometric(p=0.45, size=nnz_est).astype(np.uint32)
    csr = sp.coo_matrix((vals, (rows, cols)), shape=shape, dtype=np.uint32).tocsr()
    csr.sum_duplicates()
    csr.sort_indices()
    return csr


def _count_zarr_chunk_files(arr_dir: Path) -> int:
    c_sub = arr_dir / "c"
    if c_sub.is_dir():
        return sum(1 for p in c_sub.iterdir() if p.is_file())
    return sum(
        1
        for p in arr_dir.iterdir()
        if p.is_file() and p.name not in ("zarr.json", ".zarray", ".zattrs", ".zgroup")
    )


def test_zarr_single_chunk_under_32mib_and_multi_chunk_over_32mib(tmp_path: Path) -> None:
    assert _io_mod._ZARR_CHUNK_BYTES == (32 << 20)

    # 1. `< 32 MiB` store -> stored as 1 single contiguous chunk file on disk (no `/ 16` subdivision!)
    csr_small = _make_csr(101, (600, 400), density=0.12)
    X_small = sscm.SSCMMatrix(csr_small, dtype=np.int32)
    assert 0 < X_small.store.data_bytes < (32 << 20)

    z_small = tmp_path / "small.zarr"
    g_w = zarr.open_group(str(z_small), mode="w")
    sscm.write_elem(g_w, "X", X_small)

    assert _count_zarr_chunk_files(z_small / "X" / "data") == 1
    assert _count_zarr_chunk_files(z_small / "X" / "aux") == 1

    _io_mod._ZARR_READ_CACHE.clear()
    g_r = zarr.open_group(str(z_small), mode="r")
    probe_dst = np.empty(X_small.store.data_bytes, dtype=np.uint8)
    assert _io_mod._read_zarr_u8_slice_into(g_r["X/data"], 0, X_small.store.data_bytes, probe_dst) is True
    np.testing.assert_array_equal(probe_dst, np.frombuffer(X_small.store.framed_data_view(), dtype=np.uint8))

    loaded_small = sscm.read_elem(g_r["X"])
    np.testing.assert_array_equal(
        np.frombuffer(loaded_small.store.framed_data_view(), dtype=np.uint8),
        np.frombuffer(X_small.store.framed_data_view(), dtype=np.uint8),
    )
    np.testing.assert_array_equal(loaded_small.toarray(), csr_small.toarray())

    # 2. `> 32 MiB` store -> stored across `ceil(data_bytes / 32 MiB) >= 2` chunks and read in parallel `16 MiB` pieces!
    rng = np.random.default_rng(202)
    N_big, G_big = 6_200, 3_600
    # High-entropy counts up to ~65,000 so compressed payload comfortably exceeds 32 MiB (~36-42 MiB) in < 0.5 s
    dense_big = rng.integers(1, 65_000, size=(N_big, G_big), dtype=np.uint32)
    csr_big = sp.csr_matrix(dense_big)
    X_big = sscm.SSCMMatrix(csr_big, dtype=np.uint32)
    d_bytes = X_big.store.data_bytes
    assert d_bytes > (32 << 20), f"Expected > 32 MiB store, got {d_bytes:,} bytes"
    exp_chunks = (d_bytes + (32 << 20) - 1) // (32 << 20)
    assert exp_chunks >= 2

    z_big = tmp_path / "big.zarr"
    gb_w = zarr.open_group(str(z_big), mode="w")
    sscm.write_elem(gb_w, "X", X_big)
    assert _count_zarr_chunk_files(z_big / "X" / "data") == exp_chunks
    assert _count_zarr_chunk_files(z_big / "X" / "aux") == 1
    disk_data_bytes = sum(
        p.stat().st_size
        for p in (z_big / "X" / "data").rglob("*")
        if p.is_file() and p.name not in ("zarr.json", ".zarray", ".zattrs", ".zgroup")
    )
    assert disk_data_bytes <= d_bytes + exp_chunks * 4096, (
        f"Zarr balanced chunk tail padding exceeded 4 KiB/chunk: disk={disk_data_bytes:,} vs logical={d_bytes:,}"
    )

    _io_mod._ZARR_READ_CACHE.clear()
    gb_r = zarr.open_group(str(z_big), mode="r")
    loaded_big = sscm.read_elem(gb_r["X"])
    np.testing.assert_array_equal(
        np.frombuffer(loaded_big.store.framed_data_view(), dtype=np.uint8),
        np.frombuffer(X_big.store.framed_data_view(), dtype=np.uint8),
    )
    # Verify boundary rows & cross-chunk `read_rows` slice spanning the 32 MiB chunk boundary!
    np.testing.assert_array_equal(loaded_big[:16].toarray(), dense_big[:16])
    np.testing.assert_array_equal(loaded_big[-16:].toarray(), dense_big[-16:])

    sub_mid = sscm.read_rows(z_big, slice(2800, 5900), elem_path="X")
    np.testing.assert_array_equal(sub_mid.toarray(), dense_big[2800:5900])

    scat_idx = np.array([6199, 0, 5800, 3100, 5800, 12], dtype=np.int64)
    sub_scat = sscm.read_rows(z_big, scat_idx, elem_path="X", max_gap_bytes=0)
    np.testing.assert_array_equal(sub_scat.toarray(), dense_big[scat_idx])


@pytest.mark.parametrize("zarr_format", [2, 3])
def test_zarr_v2_and_v3_local_pread_and_chunk_key_encodings(tmp_path: Path, zarr_format: int) -> None:
    csr = _make_csr(303 + zarr_format, (320, 180), density=0.14)
    rs = np.linspace(0.5, 2.5, 320, dtype=np.float64)
    X = np.log1p(sscm.SSCMMatrix(csr, dtype=np.float64) * rs[:, None]).astype(np.float32)

    z_path = tmp_path / f"fmt_v{zarr_format}.zarr"
    grp_w = zarr.open_group(str(z_path), mode="w", zarr_format=zarr_format)
    sscm.write_elem(grp_w, "X", X)

    if zarr_format == 2:
        assert (z_path / "X" / "data" / ".zarray").is_file()
        assert (z_path / "X" / "data" / "0").is_file()
    else:
        assert (z_path / "X" / "data" / "zarr.json").is_file()
        assert (z_path / "X" / "data" / "c" / "0").is_file()

    _io_mod._ZARR_READ_CACHE.clear()
    grp_r = zarr.open_group(str(z_path), mode="r")
    info = _io_mod._resolve_local_zarr_u8_1d(grp_r["X/data"])
    assert info is not None
    loaded = sscm.read_elem(grp_r["X"])
    np.testing.assert_allclose(loaded.toarray(), X.toarray(), rtol=1e-6, atol=1e-6)

    sel = np.array([319, 0, 128, 64, 128], dtype=np.int64)
    sub = sscm.read_rows(z_path, sel, elem_path="X", max_gap_bytes=0)
    np.testing.assert_allclose(sub.toarray(), X.toarray()[sel], rtol=1e-6, atol=1e-6)

    # Also test Zarr v3 alternative `v2` chunk key encoding (`0`, `1`) and `.` separator (`c.0`, `c.1`)
    if zarr_format == 3:
        raw_bytes = np.arange(250, dtype=np.uint8)
        for enc_cfg, expected_file in [
            ({"name": "v2", "configuration": {"separator": "."}}, "0"),
            ({"name": "default", "configuration": {"separator": "."}}, "c.0"),
        ]:
            alt_p = tmp_path / f"v3_alt_{expected_file}.zarr"
            ag = zarr.open_group(str(alt_p), mode="w", zarr_format=3)
            ds = ag.create_array(
                "arr",
                shape=(len(raw_bytes),),
                chunks=(100,),
                dtype="uint8",
                compressors=(),
                chunk_key_encoding=enc_cfg,
            )
            ds[:] = raw_bytes
            assert (alt_p / "arr" / expected_file).is_file()
            ag_r = zarr.open_group(str(alt_p), mode="r")
            out = np.empty(180, dtype=np.uint8)
            assert _io_mod._read_zarr_u8_slice_into(ag_r["arr"], 35, 215, out) is True
            np.testing.assert_array_equal(out, raw_bytes[35:215])


def test_zarr_safety_fallbacks_missing_chunk_truncated_compressed_and_memory_store(tmp_path: Path) -> None:
    csr = _make_csr(404, (240, 120), density=0.15)
    X = sscm.SSCMMatrix(csr, dtype=np.int32)

    # 1. `zarr.storage.MemoryStore` fallback
    mem_store = zarr.storage.MemoryStore()
    mg = zarr.open_group(store=mem_store, mode="w")
    sscm.write_elem(mg, "X", X)
    _io_mod._ZARR_READ_CACHE.clear()
    mg_r = zarr.open_group(store=mem_store, mode="r")
    assert _io_mod._resolve_local_zarr_u8_1d(mg_r["X/data"]) is None
    loaded_mem = sscm.read_elem(mg_r["X"])
    np.testing.assert_array_equal(loaded_mem.toarray(), csr.toarray())
    sub_mem = sscm.read_rows(mg_r, slice(10, 90), elem_path="X")
    np.testing.assert_array_equal(sub_mem.toarray(), csr[10:90].toarray())

    # 2. Missing (zero-elided) chunk file on disk -> `_read_zarr_u8_slice_into` & `_read_zarr_u8_coalesced_spans`
    # return `False` / `None`, falling back cleanly to Zarr `fill_value = 0`!
    z_elided = tmp_path / "elided.zarr"
    eg = zarr.open_group(str(z_elided), mode="w", zarr_format=3)
    ds_z = eg.create_array("zeros_and_tail", shape=(300,), chunks=(100,), dtype="uint8", compressors=())
    # Write ONLY chunk 2 (bytes 200..300); chunks 0 and 1 are omitted on disk!
    ds_z[200:300] = np.arange(100, dtype=np.uint8) + 1
    assert not (z_elided / "zeros_and_tail" / "c" / "0").exists()
    assert (z_elided / "zeros_and_tail" / "c" / "2").is_file()

    eg_r = zarr.open_group(str(z_elided), mode="r")
    dst_full = np.ones(300, dtype=np.uint8)
    assert _io_mod._read_zarr_u8_slice_into(eg_r["zeros_and_tail"], 0, 300, dst_full) is False
    assert _io_mod._read_zarr_u8_coalesced_spans(eg_r["zeros_and_tail"], [(10, 50), (210, 250)]) is None
    # Whereas reading purely inside present chunk 2 succeeds directly!
    dst_c2 = np.empty(50, dtype=np.uint8)
    assert _io_mod._read_zarr_u8_slice_into(eg_r["zeros_and_tail"], 220, 270, dst_c2) is True
    np.testing.assert_array_equal(dst_c2, np.arange(20, 70, dtype=np.uint8) + 1)

    # 3. Truncated chunk file (`getsize < needed_end_in_chunk`) returns `False` / `None` cleanly
    (z_elided / "zeros_and_tail" / "c" / "0").write_bytes(b"\x07" * 20)  # shorter than chunk_len=100
    assert _io_mod._read_zarr_u8_slice_into(eg_r["zeros_and_tail"], 0, 50, np.empty(50, dtype=np.uint8)) is False

    # 4. Compressed Zarr array (`compressors != ()`) is rejected by `_resolve_local_zarr_u8_1d` and read via Zarr
    z_comp = tmp_path / "compressed.zarr"
    cg = zarr.open_group(str(z_comp), mode="w", zarr_format=3)
    sscm.write_elem(cg, "X", X)
    # Re-encode `X/data` with default Zstd compressor
    raw_d = np.asarray(cg["X/data"][:], dtype=np.uint8)
    del cg["X/data"]
    ds_comp = cg.create_array("X/data", shape=(len(raw_d),), chunks=(4096,), dtype="uint8")
    ds_comp[:] = raw_d
    meta_c = json.loads((z_comp / "X" / "data" / "zarr.json").read_text())
    assert len(meta_c["codecs"]) > 1
    _io_mod._ZARR_READ_CACHE.clear()
    cg_r = zarr.open_group(str(z_comp), mode="r")
    assert _io_mod._resolve_local_zarr_u8_1d(cg_r["X/data"]) is None
    loaded_comp = sscm.read_elem(cg_r["X"])
    np.testing.assert_array_equal(loaded_comp.toarray(), csr.toarray())


@pytest.mark.parametrize("tile_rows", [1, 16])
def test_zarr_svec_dictvec_and_large_selective_read_rows_roundtrip(tmp_path: Path, tile_rows: int) -> None:
    rng = np.random.default_rng(505 + tile_rows)
    # N = 270,000 produces a > 128 KB SSCMSV01 blob (`DAC3`), exercising BOTH single-chunk write AND selective read!
    N, G = 270_000, 24
    rows = rng.integers(0, N, size=N * 2, dtype=np.int32)
    cols = rng.integers(0, G, size=N * 2, dtype=np.int32)
    vals = np.ones(N * 2, dtype=np.uint32)
    csr = sp.coo_matrix((vals, (rows, cols)), shape=(N, G), dtype=np.uint32).tocsr()
    csr.sum_duplicates()
    csr.sort_indices()

    X_raw = sscm.SSCMMatrix(csr, tile_rows=tile_rows, dtype=np.int32)
    palette = 1e4 / np.arange(1, 350, dtype=np.float64)
    u_draw = rng.random(N)
    sf_idx = np.where(
        u_draw < 0.75,
        rng.integers(0, 3, size=N),
        np.where(u_draw < 0.95, rng.integers(0, 15, size=N), rng.integers(0, len(palette), size=N)),
    )
    sf = palette[sf_idx]
    rp = palette[rng.integers(0, 20, size=N)]
    X_norm = (np.log1p(X_raw.astype(np.float64) * sf[:, None]) * rp[:, None]).astype(np.float32)

    vec0 = X_norm.pipeline.ops[0].vec
    assert isinstance(vec0, DictVec) and vec0.nbytes > 131072

    z_path = tmp_path / f"svec_tr{tile_rows}.zarr"
    zg = zarr.open_group(str(z_path), mode="w")
    sscm.write_elem(zg, "X", X_norm)

    # Single contiguous chunk for SSCMSV01 blob (<= 32 MiB)!
    assert _count_zarr_chunk_files(z_path / "X" / "pipeline" / "op_vec_0") == 1
    assert _count_zarr_chunk_files(z_path / "X" / "pipeline" / "r_post") == 1

    _io_mod._ZARR_READ_CACHE.clear()
    zg_r = zarr.open_group(str(z_path), mode="r")
    loaded = sscm.read_elem(zg_r["X"])
    assert isinstance(loaded.pipeline.ops[0].vec, DictVec)
    np.testing.assert_array_equal(loaded.pipeline.ops[0].vec.blob, vec0.blob)

    # Selective `read_rows` (contiguous slice + scattered duplicate indices)
    sl = slice(10_010, 10_290)
    sub_sl = sscm.read_rows(z_path, sl, elem_path="X")
    np.testing.assert_allclose(sub_sl.toarray(), X_norm[sl].toarray(), rtol=1e-6, atol=1e-6)

    r_sel = np.array([269_999, 0, 131_072, 4096, 131_072, 77_777, 15], dtype=np.int64)
    sub_scat = sscm.read_rows(z_path, r_sel, elem_path="X", max_gap_bytes=0)
    np.testing.assert_allclose(sub_scat.toarray(), X_norm[r_sel].toarray(), rtol=1e-6, atol=1e-6)


def test_convert_h5ad_repeatable_iterables_csr_dense_and_empty(tmp_path: Path) -> None:
    rng = np.random.default_rng(606)
    dense = rng.choice([0, 0, 0, 0, 1, 2, 5], size=(115, 48)).astype(np.int32)
    csr = sp.csr_matrix(dense)

    # 1. Explicitly verify `_H5CSRChunkIterable` and `_H5DenseChunkIterable` are repeatable across 2+ passes
    # AND compatible with `list(chunks)`!
    h5_src_csr = tmp_path / "in_csr.h5ad"
    with h5py.File(h5_src_csr, "w") as f:
        g = f.create_group("X")
        g.attrs["encoding-type"] = "csr_matrix"
        g.attrs["encoding-version"] = "0.1.0"
        g.attrs["shape"] = list(csr.shape)
        g.create_dataset("data", data=csr.data)
        g.create_dataset("indices", data=csr.indices)
        g.create_dataset("indptr", data=csr.indptr)
        f.create_group("obs").create_dataset("_index", data=np.arange(115, dtype=np.int64))

    with h5py.File(h5_src_csr, "r") as f:
        gx = f["X"]
        ip = np.asarray(gx["indptr"][...], dtype=np.int64)
        it_csr = _io_mod._H5CSRChunkIterable(ip, gx["indices"], gx["data"], 115, 48, 30, csr.dtype)
        pass1 = sp.vstack(list(it_csr)).toarray()
        pass2 = sp.vstack([c for c in it_csr]).toarray()
        np.testing.assert_array_equal(pass1, dense)
        np.testing.assert_array_equal(pass2, dense)

    h5_dst_csr = tmp_path / "out_csr.h5ad"
    sscm.convert_h5ad(h5_src_csr, h5_dst_csr, chunk_rows=25, validate=True)
    with h5py.File(h5_dst_csr, "r") as f:
        np.testing.assert_array_equal(sscm.read_elem(f["X"]).toarray(), dense)

    # 2. Dense `.h5ad` roundtrip + repeatable `_H5DenseChunkIterable`
    h5_src_dn = tmp_path / "in_dense.h5ad"
    with h5py.File(h5_src_dn, "w") as f:
        f.create_dataset("X", data=dense)
        f.create_group("var").create_dataset("_index", data=np.arange(48, dtype=np.int64))

    with h5py.File(h5_src_dn, "r") as f:
        it_dn = _io_mod._H5DenseChunkIterable(f["X"], 115, 48, 40, dense.dtype)
        np.testing.assert_array_equal(sp.vstack(list(it_dn)).toarray(), dense)
        np.testing.assert_array_equal(sp.vstack([c for c in it_dn]).toarray(), dense)

    h5_dst_dn = tmp_path / "out_dense.h5ad"
    sscm.convert_h5ad(h5_src_dn, h5_dst_dn, chunk_rows=32, validate=True)
    with h5py.File(h5_dst_dn, "r") as f:
        assert "_index" in f["var"]
        np.testing.assert_array_equal(sscm.read_elem(f["X"]).toarray(), dense)

    # 3. `N == 0` empty CSR & dense `.h5ad` conversion
    for kind in ("csr", "dense"):
        p_in = tmp_path / f"empty_{kind}.h5ad"
        p_out = tmp_path / f"empty_{kind}_out.h5ad"
        with h5py.File(p_in, "w") as f:
            if kind == "csr":
                g = f.create_group("X")
                g.attrs["encoding-type"] = "csr_matrix"
                g.attrs["shape"] = [0, 30]
                g.create_dataset("data", data=np.zeros(0, dtype=np.int32))
                g.create_dataset("indices", data=np.zeros(0, dtype=np.int32))
                g.create_dataset("indptr", data=np.zeros(1, dtype=np.int32))
            else:
                f.create_dataset("X", data=np.zeros((0, 30), dtype=np.int32))
        sscm.convert_h5ad(p_in, p_out, chunk_rows=16, validate=True)
        with h5py.File(p_out, "r") as f:
            m0 = sscm.read_elem(f["X"])
            assert m0.shape == (0, 30) and m0.nnz == 0


@pytest.mark.parametrize("n_cols,mean_nnz,tile_rows", [(65_536, 55.0, 16), (150_000, 60.0, 64), (354_000, 180.0, 16)])
def test_wide_tile_rows_planner_width_cap_overhead_and_roundtrip(
    n_cols: int, mean_nnz: float, tile_rows: int
) -> None:
    rng = np.random.default_rng(707 + tile_rows)
    n_rows = 8_192
    nnz_t = int(round(n_rows * mean_nnz))
    rows = rng.integers(0, n_rows, size=nnz_t, dtype=np.int32)
    # Modest genomic-bin dispersion (`sigma = 0.35`) that previously collapsed into 1-2 giant Tile Columns!
    probs = np.exp(rng.normal(0.0, 0.35, size=n_cols))
    probs /= probs.sum()
    cols = rng.choice(n_cols, size=nnz_t, replace=True, p=probs).astype(np.int32)
    vals = rng.choice(np.array([1, 1, 1, 1, 1, 1, 1, 1, 2, 3], dtype=np.uint32), size=nnz_t)
    csr = sp.coo_matrix((vals, (rows, cols)), shape=(n_rows, n_cols), dtype=np.uint32).tocsr()
    csr.sum_duplicates()
    csr.sort_indices()

    st_capped = sscm.encode_csr(csr, tile_rows=tile_rows, validate=True)
    assert st_capped.tile_rows == tile_rows
    assert st_capped.n_tile_cols >= 2
    assert max(st_capped.tile_cols) <= max(32_768, -(-n_cols // 2))

    # Compare bits/nnz against both `max_tile_span = n_cols` and 1-tile (`max_tile_cols = 1`) stores
    gnnz = np.bincount(csr.indices, minlength=n_cols).astype(np.int64)
    gsum = np.bincount(csr.indices, weights=csr.data.astype(np.float64), minlength=n_cols)
    import sscm._writer as _wr

    orig_wr_plan = _wr.plan_layout
    _wr.plan_layout = lambda *a, **kw: orig_wr_plan(*a, **{**kw, "max_tile_span": n_cols})
    try:
        st_uncapped = sscm.encode_csr(csr, tile_rows=tile_rows)
    finally:
        _wr.plan_layout = orig_wr_plan
    st_single = sscm.encode_csr(csr, tile_rows=tile_rows, max_tile_cols=1)

    bpn_capped = 8.0 * st_capped.data_bytes / csr.nnz
    bpn_uncapped = 8.0 * st_uncapped.data_bytes / csr.nnz
    bpn_single = 8.0 * st_single.data_bytes / csr.nnz
    assert bpn_capped - bpn_uncapped < 0.02, f"Expected < 0.02 bits/nnz delta, got {bpn_capped - bpn_uncapped:+.4f}"
    assert bpn_capped - bpn_single < 0.02, f"Expected < 0.02 bits/nnz vs 1-tile, got {bpn_capped - bpn_single:+.4f}"

    # Bit-exact full & selective column roundtrip
    X = sscm.SSCMMatrix(st_capped, dtype=np.uint32)
    assert (X.tocsr() != csr).nnz == 0
    markers = np.sort(np.argsort(gnnz, kind="stable")[-64:]).astype(np.int64)
    np.testing.assert_array_equal(X[:, markers].tocsc().toarray(), csr[:, markers].toarray())
    np.testing.assert_array_equal(X[:, markers].toarray(), csr[:, markers].toarray())

    # Ultra-sparse guardrail: zero forced splits when Tile Row expected nnz <= _TR_SPLIT_NNZ_FLOOR,
    # both for transcriptomic (`G = 20k..26k`, e.g. `stereo` / `visiumhd_2um` / `crispr_grna`) AND
    # supra-transcriptomic (`G = 80,000 > 32,768` at ~3.2 nnz/row, `tile_rows = 64` -> ~205 nnz/Tile-Row)!
    gnnz_small = gnnz[:20_000]
    gsum_small = gsum[:20_000]
    lay_sm_auto = plan_layout(gnnz_small, gsum_small, n_rows, tile_rows=16)
    lay_sm_ref = plan_layout(gnnz_small, gsum_small, n_rows, tile_rows=16, max_tile_span=20_000)
    np.testing.assert_array_equal(lay_sm_auto.tile_col_cuts, lay_sm_ref.tile_col_cuts)

    if tile_rows == 64:
        g_us = 80_000
        ranks_us = np.arange(1, g_us + 1, dtype=np.float64)
        gnnz_us = np.maximum(1, np.rint(520_000.0 * ((ranks_us + 25.0) ** -1.15) / np.sum((ranks_us + 25.0) ** -1.15))).astype(
            np.int64
        )
        # Scale total nnz to ~3.2 nnz/row over 262,144 rows (`m_rec ~ 205 <= 640`)
        gnnz_us = np.maximum(1, (gnnz_us * (262_144 * 3) // max(1, int(gnnz_us.sum())))).astype(np.int64)
        gsum_us = (gnnz_us * 1.4).astype(np.float64)
        lay_us_auto = plan_layout(gnnz_us, gsum_us, 262_144, tile_rows=64)
        lay_us_ref = plan_layout(gnnz_us, gsum_us, 262_144, tile_rows=64, max_tile_span=g_us)
        np.testing.assert_array_equal(lay_us_auto.tile_col_cuts, lay_us_ref.tile_col_cuts)
