"""Comprehensive tests for unified `sscm.read` & `sscm.write`, `BackedAnnData` / `BackedSSCMMatrix`,
mixed-source compressed transcoding, `O(1 chunk)` Zarr/HDF5/`.sscm` streaming, and exact out-of-core shuffle.
"""

from __future__ import annotations

import gc
from pathlib import Path
import tracemalloc

import anndata as ad
import h5py
import numpy as np
import pandas as pd
import pytest
import scipy.sparse as sp
from scipy.stats import chisquare

import sscm
import sscm._h5_parallel as _h5p
import sscm._io as _io_mod


def _make_study_adata(
    seed: int,
    n_obs: int,
    gene_names: list[str],
    study_id: str,
    *,
    density: float = 0.14,
    fmt: str = "csr",
) -> ad.AnnData:
    rng = np.random.default_rng(seed)
    n_vars = len(gene_names)
    mask = rng.random((n_obs, n_vars)) < density
    vals = np.where(mask, rng.geometric(p=0.35, size=(n_obs, n_vars)).astype(np.int32), 0)
    if n_obs > 3:
        vals[2, :] = 0  # explicit empty cell
    if fmt == "csr":
        X: object = sp.csr_matrix(vals, dtype=np.int32)
    elif fmt == "csc":
        X = sp.csc_matrix(vals, dtype=np.int32)
    elif fmt == "dense":
        X = vals.copy()
    elif fmt == "sscm":
        X = sscm.SSCMMatrix(sp.csr_matrix(vals, dtype=np.int32), dtype=np.int32)
    else:
        raise ValueError(fmt)

    groups = rng.choice(["A", "B", "C"], size=n_obs)
    obs = pd.DataFrame(
        {
            "study": study_id,
            "group": groups,
            "score": rng.normal(size=n_obs).astype(np.float32),
        },
        index=[f"{study_id}_cell_{i}" for i in range(n_obs)],
    )
    var = pd.DataFrame(
        {"chr": [f"chr{(hash(g) % 5) + 1}" for g in gene_names]},
        index=gene_names,
    )
    obsm = {"X_spatial": rng.uniform(0.0, 100.0, size=(n_obs, 2)).astype(np.float32)}
    return ad.AnnData(X=X, obs=obs, var=var, obsm=obsm, uns={"source_study": study_id})


# ---------------------------------------------------------------------------
# 1. Public Surface Cleanup Verification
# ---------------------------------------------------------------------------


def test_public_api_surface_unified_read_write_only() -> None:
    expected_all = {
        "__version__",
        "SSCMMatrix",
        "BackedSSCMMatrix",
        "BackedAnnData",
        "Store",
        "TokenBatch",
        "CodecPreset",
        "read",
        "write",
        "vstack",
        "hstack",
        "io",
        "linalg",
        "cuda",
        "LowRankOffset",
        "GroupOffset",
        "CompositeOffset",
        "PerformanceAdvisory",
        "PerformanceReport",
        "SSCMError",
        "CorruptFormatError",
        "UnsupportedVersionError",
        "NonCountInputError",
        "SSCMMemoryError",
        "decode_limit",
        "get_decode_limit",
        "set_decode_limit",
        "available_memory",
        "num_threads",
        "get_num_threads",
        "set_num_threads",
        "usable_cpus",
        "active_isa",
        "cpu_features",
        "get_include",
    }
    assert set(sscm.__all__) == expected_all
    assert len(sscm.__all__) == len(expected_all)
    assert callable(sscm.read)
    assert callable(sscm.write)

    for legacy_name in (
        "convert_h5ad",
        "write_elem",
        "read_elem",
        "read_rows",
        "Matrix",
        "pca",
        "PCAResult",
        "spgemm",
        "PAD_BYTES",
        "ENCODING_TYPE",
        "ENCODING_VERSION",
        "clear_read_cache",
        "CODEC_PRESETS",
        "TransformPipeline",
        "chunk_bytes",
        "pool_arena_bytes",
        "from_csr_chunks",
    ):
        assert legacy_name not in sscm.__all__
        assert not hasattr(sscm, legacy_name)

    assert not hasattr(sscm, "encode_csr")
    assert not hasattr(sscm, "encode_csr_chunks")
    assert not hasattr(sscm, "encode_dense")
    assert not hasattr(sscm, "encode_any")
    assert not hasattr(sscm, "slice_store_rows")
    assert not hasattr(sscm, "compact_store_subset")
    assert not hasattr(sscm, "concat_stores")
    assert not hasattr(sscm, "load_store")
    assert not hasattr(sscm, "save_store")

    # Low-level group helpers are exported on `sscm.io`
    assert callable(sscm.io.write_elem)
    assert callable(sscm.io.read_elem)
    assert callable(sscm.io.read_rows)
    assert callable(sscm.io.convert_h5ad)
    assert callable(sscm.io.clear_read_cache)


# ---------------------------------------------------------------------------
# 2. `sscm.read(..., backed=False)` Across `.h5ad`, `.zarr`, `.sscm`, Groups
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("container_ext", ["h5ad", "zarr"])
@pytest.mark.parametrize("in_fmt", ["csr", "csc", "dense", "sscm"])
def test_read_eager_across_containers_and_input_encodings(
    tmp_path: Path, container_ext: str, in_fmt: str
) -> None:
    genes = [f"G{j}" for j in range(48)]
    adata_in = _make_study_adata(101, 96, genes, "S1", fmt=in_fmt)
    ref_dense = adata_in.X.toarray() if hasattr(adata_in.X, "toarray") else np.asarray(adata_in.X)

    p = tmp_path / f"in_{in_fmt}.{container_ext}"
    if container_ext == "h5ad":
        adata_in.write_h5ad(p)
    else:
        adata_in.write_zarr(p)

    got = sscm.read(p, backed=False)
    assert isinstance(got, ad.AnnData)
    assert isinstance(got.X, sscm.SSCMMatrix)
    np.testing.assert_array_equal(got.X.toarray(), ref_dense)
    pd.testing.assert_index_equal(got.obs_names, adata_in.obs_names)
    pd.testing.assert_index_equal(got.var_names, adata_in.var_names)
    np.testing.assert_allclose(got.obsm["X_spatial"], adata_in.obsm["X_spatial"])


def test_read_write_pipelines_layers_shared_store_and_sscm_dir(tmp_path: Path) -> None:
    rng = np.random.default_rng(202)
    N, G = 120, 64
    counts = np.where(rng.random((N, G)) < 0.16, rng.integers(1, 20, size=(N, G), dtype=np.int32), 0)
    X_raw = sscm.SSCMMatrix(sp.csr_matrix(counts), dtype=np.int32)
    sf = (1e4 / np.maximum(counts.sum(axis=1), 1.0))[:, None]
    gid = rng.integers(0, 3, size=N, dtype=np.int32)
    tab = rng.normal(0.0, 0.2, size=(3, G))
    X_norm = np.log1p(X_raw.astype(np.float64) * sf).add_group_offset(gid, tab, subtract=True).astype(np.float32)
    assert X_norm.store is X_raw.store

    adata = ad.AnnData(
        X=X_norm,
        obs=pd.DataFrame({"grp": gid}, index=[f"c{i}" for i in range(N)]),
        var=pd.DataFrame(index=[f"g{j}" for j in range(G)]),
        layers={"counts": X_raw},
    )

    for ext in ("h5ad", "zarr"):
        dst = tmp_path / f"piped.{ext}"
        sscm.write(dst, adata)
        rt = sscm.read(dst)
        assert isinstance(rt.X, sscm.SSCMMatrix)
        assert isinstance(rt.layers["counts"], sscm.SSCMMatrix)
        assert rt.X.store is rt.layers["counts"].store
        np.testing.assert_allclose(rt.X.toarray(), X_norm.toarray(), rtol=1e-6, atol=1e-6)
        np.testing.assert_array_equal(rt.layers["counts"].toarray(), counts)

    # Standalone `.sscm` directory (both pipelined and raw, plus open HDF5/Zarr groups)
    sscm_piped = tmp_path / "piped.sscm"
    sscm.write(sscm_piped, X_norm)
    m_piped = sscm.read(sscm_piped)
    assert isinstance(m_piped, sscm.SSCMMatrix)
    np.testing.assert_allclose(m_piped.toarray(), X_norm.toarray(), rtol=1e-6, atol=1e-6)

    # Non-count float CSR in `.h5ad` raises NonCountInputError on `sscm.read`
    bad_h5 = tmp_path / "float_noncount.h5ad"
    ad.AnnData(X=sp.csr_matrix(np.array([[0.0, 1.25], [-1.0, 2.0]], dtype=np.float32))).write_h5ad(bad_h5)
    with pytest.raises(sscm.NonCountInputError):
        sscm.read(bad_h5)


# ---------------------------------------------------------------------------
# 3. `backed=True` Lazy Slicing, Chained Views, `mmap`, & Zero-Payload-Read Proof
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("ext", ["h5ad", "zarr"])
@pytest.mark.parametrize("in_fmt", ["sscm", "csr", "csc", "dense"])
def test_backed_anndata_zero_payload_io_and_rich_2d_chained_slicing(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, ext: str, in_fmt: str
) -> None:
    genes = [f"GENE_{j:03d}" for j in range(60)]
    adata_ref = _make_study_adata(303, 140, genes, "B", fmt=in_fmt)
    p = tmp_path / f"backed_{in_fmt}.{ext}"
    if ext == "h5ad":
        adata_ref.write_h5ad(p)
    else:
        adata_ref.write_zarr(p)

    # Guard ALL low-level SSCM payload readers: opening `backed=True`, reading `.obs`/`.var`/`.shape`,
    # and chained 2D slicing MUST read ZERO `X/data` bytes!
    def _forbid(*_args, **_kwargs):
        raise AssertionError("Matrix payload read occurred during backed=True open or lazy slicing!")

    with monkeypatch.context() as mp:
        mp.setattr(_io_mod, "_read_h5_store", _forbid)
        mp.setattr(_io_mod, "_read_zarr_store", _forbid)
        mp.setattr(_io_mod, "read_rows", _forbid)
        mp.setattr(_h5p, "read_h5_into_padded_u8", _forbid)
        mp.setattr(_h5p, "read_h5_coalesced_spans", _forbid)

        view = sscm.read(p, backed=True)
        assert isinstance(view, sscm.BackedAnnData)
        assert view.shape == (140, 60)
        assert view.n_obs == 140 and view.n_vars == 60
        assert isinstance(view.X, sscm.BackedSSCMMatrix)

        # Boolean `pd.Series` on `.obs` + gene name list + negative/step chained slices
        mask_a = view.obs["group"] == "A"
        assert isinstance(mask_a, pd.Series)
        gene_sel = ["GENE_042", "GENE_003", "GENE_019", "GENE_059", "GENE_000", "GENE_025"]
        chained = view[mask_a, gene_sel][::-2, 1:5][[0, -1, 1], :]
        assert isinstance(chained, sscm.BackedAnnData)
        assert chained.is_view

        # Missing gene raises KeyError purely in index space
        with pytest.raises(KeyError):
            _ = view[:, ["GENE_001", "NO_SUCH_GENE"]]

    # Now materialize `.to_memory()` and verify exact match against on-disk `AnnData` reference!
    disk_ref = ad.read_h5ad(p) if ext == "h5ad" else ad.read_zarr(p)
    exp_chained = disk_ref[mask_a, gene_sel][::-2, 1:5][[0, -1, 1], :].copy()
    exp_x_dense = exp_chained.X.toarray() if hasattr(exp_chained.X, "toarray") else np.asarray(exp_chained.X)

    mat_chained = chained.to_memory()
    assert isinstance(mat_chained, ad.AnnData)
    assert isinstance(mat_chained.X, sscm.SSCMMatrix)
    np.testing.assert_array_equal(mat_chained.X.toarray(), exp_x_dense)
    pd.testing.assert_frame_equal(mat_chained.obs, exp_chained.obs)
    pd.testing.assert_frame_equal(mat_chained.var, exp_chained.var)
    np.testing.assert_allclose(mat_chained.obsm["X_spatial"], exp_chained.obsm["X_spatial"])

    # Verify `iter_chunks` on sliced BackedAnnData
    sub_v = view[view.obs["group"] != "C", ["GENE_010", "GENE_002", "GENE_033"]]
    exp_sub = disk_ref[disk_ref.obs["group"] != "C", ["GENE_010", "GENE_002", "GENE_033"]].copy()
    exp_sub_dense = exp_sub.X.toarray() if hasattr(exp_sub.X, "toarray") else np.asarray(exp_sub.X)
    chunks = list(sub_v.iter_chunks(chunk_rows=23))
    assert len(chunks) == (sub_v.n_obs + 22) // 23
    np.testing.assert_array_equal(np.vstack([c.X.toarray() for c in chunks]), exp_sub_dense)


def test_backed_sscm_dir_zero_copy_mmap_and_chained_slicing(tmp_path: Path) -> None:
    rng = np.random.default_rng(404)
    counts = np.where(rng.random((150, 70)) < 0.15, rng.integers(1, 50, size=(150, 70), dtype=np.int32), 0)
    dst_sscm = tmp_path / "local.sscm"
    sscm.write(dst_sscm, sp.csr_matrix(counts), validate=True)

    bmat = sscm.read(dst_sscm, backed=True)
    assert isinstance(bmat, sscm.BackedSSCMMatrix)
    assert bmat.shape == (150, 70)
    assert len(bmat._mmap_cache) == 0  # `data.bin` not even mapped yet!

    # Scalar element & chained slicing
    assert int(bmat[10, 5]) == int(counts[10, 5])
    sub = bmat[10:120:3, [65, 2, 19, 2, 0]][::-1, 1:4]
    exp = counts[10:120:3][:, [65, 2, 19, 2, 0]][::-1, 1:4]
    np.testing.assert_array_equal(sub.to_memory().toarray(), exp)
    np.testing.assert_array_equal(sub.tocsr().toarray(), exp)

    # Verify `mmap_store` pins `data.bin` zero-copy (`c_heap_bytes == 0`)!
    st_mm = bmat.mmap_store
    assert st_mm.memory_breakdown()["c_heap_bytes"] == 0
    np.testing.assert_array_equal(bmat.open_mmap().toarray(), counts)


# ---------------------------------------------------------------------------
# 4. `sscm.write`: Mixed-Source Concat (`inner` & `outer`), Zero CSR Inflation,
#    Subset Write, Atomic In-Place `overwrite=True`, & `tile_height > 1` Seams
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("dst_ext", ["h5ad", "zarr", "sscm"])
@pytest.mark.parametrize("join", ["inner", "outer"])
@pytest.mark.parametrize("tile_height", [1, 16])
def test_write_mixed_sources_inner_outer_and_zero_csr_inflation(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, dst_ext: str, join: str, tile_height: int
) -> None:
    # Deliberately choose unaligned row counts (53, 47, 61) so `tile_height=16` seam carry is exercised!
    genes_1 = [f"G{i}" for i in range(0, 40)]          # G0..G39
    genes_2 = [f"G{i}" for i in range(15, 55)]         # G15..G54 (shifted overlap)
    genes_3 = [f"G{i}" for i in range(50, 9, -1)]      # G50..G10 (REVERSED gene order!)

    a1 = _make_study_adata(501, 53, genes_1, "S1", fmt="sscm")
    a2 = _make_study_adata(502, 47, genes_2, "S2", fmt="csr")
    a3 = _make_study_adata(503, 61, genes_3, "S3", fmt="csc")

    p1_zarr = tmp_path / "old_sscm.zarr"
    p2_h5 = tmp_path / "new_csr.h5ad"
    p3_h5 = tmp_path / "third_csc.h5ad"
    a1.write_zarr(p1_zarr)
    a2.write_h5ad(p2_h5)
    a3.write_h5ad(p3_h5)

    v3 = sscm.read(p3_h5, backed=True)
    mask3 = v3.obs["group"] != "C"
    genes3_sub = [g for g in genes_3 if int(g[1:]) % 2 == 0]  # subset of reversed genes!
    v3_sliced = v3[mask3, genes3_sub]

    # Reference concatenation via `anndata.concat`
    ref1 = ad.AnnData(X=a1.X.tocsr(), obs=a1.obs.copy(), var=a1.var.copy())
    ref2 = ad.AnnData(X=a2.X.tocsr(), obs=a2.obs.copy(), var=a2.var.copy())
    ref3 = ad.AnnData(X=a3.X.tocsr(), obs=a3.obs.copy(), var=a3.var.copy())[mask3, genes3_sub].copy()
    ref_cat = ad.concat([ref1, ref2, ref3], join=join)
    exp_dense = ref_cat.X.toarray()

    dst = tmp_path / f"merged_{join}_th{tile_height}.{dst_ext}"

    # When `tile_height == 1`, existing SSCM source `p1_zarr` MUST transcode purely in the compressed domain
    # (`0` calls to `SSCMMatrix.tocsr`)!
    tocsr_calls = 0
    orig_tocsr = sscm.SSCMMatrix.tocsr

    def _spy_tocsr(self, *args, **kwargs):
        nonlocal tocsr_calls
        tocsr_calls += 1
        return orig_tocsr(self, *args, **kwargs)

    with monkeypatch.context() as mp:
        mp.setattr(sscm.SSCMMatrix, "tocsr", _spy_tocsr)
        sscm.write(
            dst,
            [p1_zarr, p2_h5, v3_sliced],
            join=join,
            chunk_rows=25,
            tile_height=tile_height,
            validate=True,
        )

    if tile_height == 1:
        assert tocsr_calls == 0, f"Expected 0 SSCMMatrix.tocsr() calls during compressed transcoding, got {tocsr_calls}"

    got = sscm.read(dst)
    if dst_ext == "sscm":
        assert isinstance(got, sscm.SSCMMatrix)
        np.testing.assert_array_equal(got.toarray(), exp_dense)
    else:
        assert isinstance(got, ad.AnnData)
        assert isinstance(got.X, sscm.SSCMMatrix)
        np.testing.assert_array_equal(got.X.toarray(), exp_dense)
        pd.testing.assert_index_equal(got.obs_names, ref_cat.obs_names)
        pd.testing.assert_index_equal(got.var_names, ref_cat.var_names)
        np.testing.assert_array_equal(got.obs["study"].to_numpy(), ref_cat.obs["study"].to_numpy())


@pytest.mark.parametrize("ext", ["h5ad", "zarr", "sscm"])
def test_write_subset_and_inplace_self_overwrite_atomic(tmp_path: Path, ext: str) -> None:
    genes = [f"G{j}" for j in range(36)]
    a1 = _make_study_adata(601, 70, genes, "Init", fmt="csr")
    a2 = _make_study_adata(602, 45, genes, "Append", fmt="dense")

    p_main = tmp_path / f"target.{ext}"
    p_add = tmp_path / "append.h5ad"
    a2.write_h5ad(p_add)

    sscm.write(p_main, a1 if ext != "sscm" else a1.X, chunk_rows=30, validate=True)

    # `overwrite=False` raises FileExistsError before doing work
    with pytest.raises(FileExistsError):
        sscm.write(p_main, p_add, overwrite=False)

    # Subset write from backed view
    p_sub = tmp_path / f"subset.{ext}"
    bv = sscm.read(p_main, backed=True)
    sub_view = bv[10:55:2, 5:30] if ext == "sscm" else bv[bv.obs["group"] == "B", genes[4:28]]
    sscm.write(p_sub, sub_view, chunk_rows=16, validate=True)
    got_sub = sscm.read(p_sub)
    got_sub_arr = got_sub.toarray() if ext == "sscm" else got_sub.X.toarray()
    exp_sub_arr = (
        a1.X.toarray()[10:55:2, 5:30]
        if ext == "sscm"
        else a1.X.toarray()[(a1.obs["group"] == "B").to_numpy()][:, 4:28]
    )
    np.testing.assert_array_equal(got_sub_arr, exp_sub_arr)

    # In-place self-overwrite `sscm.write(p_main, [p_main, p_add], overwrite=True)`!
    src_second = sscm.read(p_add, backed=True).X if ext == "sscm" else p_add
    sscm.write(p_main, [p_main, src_second], chunk_rows=24, overwrite=True, validate=True)
    got_merged = sscm.read(p_main)
    got_merged_arr = got_merged.toarray() if ext == "sscm" else got_merged.X.toarray()
    np.testing.assert_array_equal(got_merged_arr, np.vstack([a1.X.toarray(), a2.X], dtype=np.int32))

    # Failed overwrite leaves existing `p_main` intact and leaves zero `.tmp-*` siblings!
    bad_src_shape = np.array([[1, 2]], dtype=np.int32)
    with pytest.raises(ValueError):
        sscm.write(p_main, [p_main, bad_src_shape], overwrite=True)
    bad_src_noncount = np.full((2, len(genes)), -1.5, dtype=np.float32)
    with pytest.raises(sscm.NonCountInputError):
        sscm.write(p_main, [p_main, bad_src_noncount], overwrite=True)
    still_valid = sscm.read(p_main)
    still_arr = still_valid.toarray() if ext == "sscm" else still_valid.X.toarray()
    np.testing.assert_array_equal(still_arr, got_merged_arr)
    leftover_tmps = [x.name for x in tmp_path.iterdir() if ".tmp-" in x.name or ".sscm_shuf_" in x.name]
    assert leftover_tmps == []


# ---------------------------------------------------------------------------
# 5. Exact Out-of-Core Bucket Shuffle (`shuffle=True, seed=42`) & Uniformity
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("dst_ext", ["h5ad", "zarr", "sscm"])
@pytest.mark.parametrize("tile_height", [1, 16])
def test_write_out_of_core_bucket_shuffle_exact_bijection_and_chi2_uniformity(
    tmp_path: Path, dst_ext: str, tile_height: int
) -> None:
    """Exercise out-of-core bucket shuffle (`N_total = 2,000, chunk_rows = 128` -> 16 buckets) across 3 studies."""
    genes_a = [f"G{j:03d}" for j in range(0, 56)]
    genes_b = [f"G{j:03d}" for j in range(8, 64)]
    genes_c = [f"G{j:03d}" for j in range(4, 60)]

    s_a = _make_study_adata(701, 710, genes_a, "StudyA", fmt="sscm")
    s_b = _make_study_adata(702, 640, genes_b, "StudyB", fmt="csr")
    s_c = _make_study_adata(703, 650, genes_c, "StudyC", fmt="dense")  # 710 + 640 + 650 = 2,000 rows!

    p_a = tmp_path / "sa.zarr"
    p_b = tmp_path / "sb.h5ad"
    p_c = tmp_path / "sc.h5ad"
    s_a.write_zarr(p_a)
    s_b.write_h5ad(p_b)
    s_c.write_h5ad(p_c)

    dst_unshuf = tmp_path / f"unshuf_th{tile_height}.{dst_ext}"
    dst_shuf = tmp_path / f"shuf_th{tile_height}.{dst_ext}"
    dst_shuf2 = tmp_path / f"shuf2_th{tile_height}.{dst_ext}"

    inputs = (
        [sscm.read(p_a, backed=True).X, sscm.read(p_b, backed=True).X, sscm.read(p_c, backed=True).X]
        if dst_ext == "sscm"
        else [p_a, p_b, p_c]
    )
    join_mode = "inner" if dst_ext == "sscm" else "outer"
    if dst_ext == "sscm":
        # Align widths when testing bare matrix `.sscm` without var_names
        inputs = [
            sscm.read(p_a, backed=True).X[:, :48],
            sscm.read(p_b, backed=True).X[:, :48],
            sscm.read(p_c, backed=True).X[:, :48],
        ]

    sscm.write(dst_unshuf, inputs, join=join_mode, shuffle=False, chunk_rows=128, tile_height=tile_height, validate=True)
    sscm.write(
        dst_shuf, inputs, join=join_mode, shuffle=True, seed=42, chunk_rows=128, tile_height=tile_height, validate=True
    )
    sscm.write(
        dst_shuf2, inputs, join=join_mode, shuffle=True, seed=42, chunk_rows=128, tile_height=tile_height, validate=True
    )

    exp_perm = np.random.default_rng(42).permutation(2_000)
    inv_perm = np.argsort(exp_perm)

    u_obj = sscm.read(dst_unshuf)
    s_obj = sscm.read(dst_shuf)
    s2_obj = sscm.read(dst_shuf2)

    if dst_ext == "sscm":
        np.testing.assert_array_equal(s_obj.toarray(), s2_obj.toarray())
        np.testing.assert_array_equal(s_obj[inv_perm].toarray(), u_obj.toarray())
    else:
        np.testing.assert_array_equal(s_obj.X.toarray(), s2_obj.X.toarray())
        pd.testing.assert_index_equal(s_obj.obs_names, s2_obj.obs_names)
        # Reordering shuffled AnnData by `inv_perm` matches unshuffled AnnData bit-for-bit on X AND obs!
        np.testing.assert_array_equal(s_obj.X[inv_perm].toarray(), u_obj.X.toarray())
        pd.testing.assert_frame_equal(s_obj.obs.iloc[inv_perm], u_obj.obs)
        pd.testing.assert_index_equal(s_obj.var_names, u_obj.var_names)

        # Chi-square uniformity check: across 4 output quartiles (500 cells each), each study's count
        # must match `study_total / 4` within statistical uniformity!
        studies = s_obj.obs["study"].to_numpy()
        for st_name, st_tot in (("StudyA", 710), ("StudyB", 640), ("StudyC", 650)):
            counts_per_q = [int(np.sum(studies[q * 500 : (q + 1) * 500] == st_name)) for q in range(4)]
            _, pval = chisquare(counts_per_q, f_exp=[st_tot / 4.0] * 4)
            assert pval > 0.01, f"Non-uniform shuffle for {st_name}: counts={counts_per_q}, p={pval:.4g}"

    # Verify zero leftover shuffle bucket directories
    assert [x.name for x in tmp_path.iterdir() if ".sscm_shuf_" in x.name] == []


# ---------------------------------------------------------------------------
# 6. `O(1 chunk)` Peak Memory Verification Across `.zarr`, `.h5ad`, and `.sscm`
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("dst_ext", ["zarr", "h5ad", "sscm"])
def test_streaming_write_o1_chunk_peak_ram_across_all_formats(tmp_path: Path, dst_ext: str) -> None:
    rng = np.random.default_rng(808)
    N, G, nnz_row = 32_000, 2_048, 240
    indptr = np.arange(0, (N + 1) * nnz_row, nnz_row, dtype=np.int64)
    base_cols = np.vstack([np.sort(rng.choice(G, size=nnz_row, replace=False)) for _ in range(64)]).astype(np.int32)
    indices = np.tile(base_cols, (N // 64 + 1, 1))[:N].reshape(-1)
    data = rng.integers(1, 64, size=N * nnz_row, dtype=np.int32)
    csr_big = sp.csr_matrix((data, indices, indptr), shape=(N, G))
    raw_csr_bytes = int(csr_big.data.nbytes + csr_big.indices.nbytes + csr_big.indptr.nbytes)
    assert raw_csr_bytes > 55_000_000

    src_h5 = tmp_path / "stream_src.h5ad"
    ad.AnnData(X=csr_big).write_h5ad(src_h5)
    del csr_big, indptr, indices, data, base_cols
    gc.collect()

    dst_path = tmp_path / f"stream_out.{dst_ext}"
    gc.collect()
    tracemalloc.start()
    try:
        sscm.write(dst_path, src_h5, chunk_rows=1_000)
        _, peak_py = tracemalloc.get_traced_memory()
    finally:
        tracemalloc.stop()

    if dst_path.is_file():
        disk_bytes = dst_path.stat().st_size
    else:
        disk_bytes = sum(p.stat().st_size for p in dst_path.rglob("*") if p.is_file())

    assert peak_py < 0.35 * raw_csr_bytes, (
        f"sscm.write(.{dst_ext}) Python/NumPy peak {peak_py:,} B >= 35% of raw CSR {raw_csr_bytes:,} B"
    )
    assert peak_py < 0.60 * disk_bytes, (
        f"sscm.write(.{dst_ext}) Python/NumPy peak {peak_py:,} B >= 60% of compressed output {disk_bytes:,} B"
    )


@pytest.mark.parametrize("fmt", ["h5ad", "zarr"])
def test_stream_concat_to_group_mixed_ram_and_backed(tmp_path: Path, fmt: str) -> None:
    from sscm._unified_io import _stream_concat_to_group

    rng = np.random.default_rng(909)
    c1 = sp.random(60, 20, density=0.2, format="csr", random_state=rng, data_rvs=lambda k: rng.integers(1, 15, size=k))
    c2 = sp.random(50, 18, density=0.2, format="csr", random_state=rng, data_rvs=lambda k: rng.integers(1, 15, size=k))

    m1 = np.log1p(sscm.SSCMMatrix(c1, dtype=np.float32) * 0.5) - np.linspace(0.05, 0.25, 20, dtype=np.float32)
    m2_src = np.log1p(sscm.SSCMMatrix(c2, dtype=np.float32) * 1.25)
    p2 = tmp_path / "m2.sscm"
    sscm.write(p2, m2_src)
    b2 = sscm.read(p2, backed=True)[5:45, :]

    # Outer-join style column indexers onto 24 output columns (including -1 zero-padded columns)
    ri1 = np.array([*range(20), -1, -1, -1, -1], dtype=np.int64)
    ri2 = np.array([-1, -1, *range(18), -1, -1, -1, -1], dtype=np.int64)

    ref = sscm.vstack([m1.reindex(ri1, axis=1), b2.to_memory().reindex(ri2, axis=1)])

    if fmt == "h5ad":
        import h5py

        out_p = tmp_path / "grp.h5"
        with h5py.File(out_p, "w") as f:
            assert _stream_concat_to_group(f, "X", [m1, b2], [ri1, ri2], axis=0, fill_value=0, chunk_rows=16) is True
            assert _stream_concat_to_group(f, "Y", [m1, b2], [ri1, ri2], axis=1, fill_value=0) is False
            assert _stream_concat_to_group(f, "Z", [m1, b2], [ri1, ri2], axis=0, fill_value=1.5) is False
        with h5py.File(out_p, "r") as fr:
            got = sscm.read(fr["X"])
    else:
        import zarr

        out_p = tmp_path / "grp.zarr"
        z = zarr.open_group(str(out_p), mode="w")
        assert _stream_concat_to_group(z, "X", [m1, b2], [ri1, ri2], axis=0, fill_value=0, chunk_rows=16) is True
        got = sscm.read(z["X"])

    np.testing.assert_allclose(got.toarray(), ref.toarray(), rtol=1e-6, atol=1e-6)


# ---------------------------------------------------------------------------
# 7. Pointwise Fancy Indexing, Context Managers, `elem=`, `.obsp`/`.varp`/`.raw`,
#    and `sscm.io.convert_h5ad` on `csc_matrix` `.h5ad`
# ---------------------------------------------------------------------------


def test_backed_pointwise_indexing_context_managers_elem_obsp_varp_raw_and_csc_convert_h5ad(
    tmp_path: Path,
) -> None:
    rng = np.random.default_rng(1111)
    counts = np.where(rng.random((12, 8)) < 0.45, rng.integers(1, 25, size=(12, 8), dtype=np.int32), 0)
    X = sscm.SSCMMatrix(sp.csr_matrix(counts), dtype=np.int32)
    alt_counts = sscm.SSCMMatrix(sp.csr_matrix(counts + 2), dtype=np.int32)

    obsp_mat = sp.csr_matrix(rng.random((12, 12)) < 0.3, dtype=np.float64)
    varp_mat = sp.csr_matrix(np.eye(8, dtype=np.float64) * 3.0)
    obs_df = pd.DataFrame({"cluster": [f"k{i % 3}" for i in range(12)]}, index=[f"cell_{i}" for i in range(12)])
    var_df = pd.DataFrame({"biotype": ["protein_coding"] * 8}, index=[f"gene_{j}" for j in range(8)])

    adata = ad.AnnData(
        X=X,
        obs=obs_df,
        var=var_df,
        layers={"alt": alt_counts},
        obsp={"connectivities": obsp_mat},
        varp={"gene_graph": varp_mat},
    )
    raw_counts = counts * 5
    adata.raw = ad.AnnData(
        X=sp.csr_matrix(raw_counts, dtype=np.int32),
        obs=obs_df.copy(),
        var=pd.DataFrame(index=[f"raw_gene_{j}" for j in range(8)]),
    )

    h5_path = tmp_path / "full_meta.h5ad"
    zarr_path = tmp_path / "full_meta.zarr"
    sscm_dir = tmp_path / "bare.sscm"
    sscm.write(h5_path, adata, validate=True)
    sscm.write(zarr_path, adata, validate=True)
    X.store.save(sscm_dir)

    # 1. `sscm.read(path, elem=...)` directly returns the target element (e.g. `"X"` or `"layers/alt"`)
    for container_p in (h5_path, zarr_path):
        x_elem = sscm.read(container_p, elem="X")
        assert isinstance(x_elem, sscm.SSCMMatrix)
        np.testing.assert_array_equal(x_elem.toarray(), counts)

        alt_elem = sscm.read(container_p, elem="layers/alt")
        assert isinstance(alt_elem, sscm.SSCMMatrix)
        np.testing.assert_array_equal(alt_elem.toarray(), counts + 2)

    # 2. Pointwise fancy indexing `b_X[[0, 2], [1, 3]]` (shape `(2,)`) vs `b_X.slice_rect([0, 2], [1, 3])` (`(2, 2)`)
    #    vs `BackedAnnData[[0, 2], [1, 3]]` (`(2, 2)`), plus `.obsp`, `.varp`, `.raw` on `BackedAnnData`!
    exp_pw = X[[0, 2], [1, 3]]
    assert np.asarray(exp_pw).shape == (2,)
    np.testing.assert_array_equal(exp_pw, counts[[0, 2], [1, 3]])
    exp_rect = X.slice_rect([0, 2], [1, 3]).toarray()
    assert exp_rect.shape == (2, 2)
    np.testing.assert_array_equal(exp_rect, counts[np.ix_([0, 2], [1, 3])])

    with sscm.read(sscm_dir, backed=True) as b_dir_X:
        assert isinstance(b_dir_X, sscm.BackedSSCMMatrix)
        pw_dir = np.asarray(b_dir_X[[0, 2], [1, 3]])
        assert pw_dir.shape == (2,)
        np.testing.assert_array_equal(pw_dir, exp_pw)
        rect_dir = b_dir_X.slice_rect([0, 2], [1, 3])
        assert rect_dir.shape == (2, 2)
        rect_dir_arr = rect_dir.to_memory().toarray() if hasattr(rect_dir, "to_memory") else rect_dir.toarray()
        np.testing.assert_array_equal(rect_dir_arr, exp_rect)

    for container_p in (h5_path, zarr_path):
        with sscm.read(container_p, backed=True) as b_adata:
            assert isinstance(b_adata, sscm.BackedAnnData)
            b_X = b_adata.X
            assert isinstance(b_X, sscm.BackedSSCMMatrix)

            pw_got = np.asarray(b_X[[0, 2], [1, 3]])
            assert pw_got.shape == (2,)
            np.testing.assert_array_equal(pw_got, exp_pw)

            rect_got = b_X.slice_rect([0, 2], [1, 3])
            assert rect_got.shape == (2, 2)
            rect_arr = rect_got.to_memory().toarray() if hasattr(rect_got, "to_memory") else rect_got.toarray()
            np.testing.assert_array_equal(rect_arr, exp_rect)

            b_sub22 = b_adata[[0, 2], [1, 3]]
            assert b_sub22.shape == (2, 2)
            np.testing.assert_array_equal(b_sub22.to_memory().X.toarray(), exp_rect)

            # `.obsp`, `.varp`, and `.raw` on full and sliced `BackedAnnData`
            assert "connectivities" in b_adata.obsp
            np.testing.assert_allclose(sp.csr_matrix(b_adata.obsp["connectivities"]).toarray(), obsp_mat.toarray())
            assert "gene_graph" in b_adata.varp
            np.testing.assert_allclose(sp.csr_matrix(b_adata.varp["gene_graph"]).toarray(), varp_mat.toarray())
            assert b_adata.raw is not None
            raw_x_full = b_adata.raw.X.to_memory() if hasattr(b_adata.raw.X, "to_memory") else b_adata.raw.X
            np.testing.assert_array_equal(
                raw_x_full.toarray() if hasattr(raw_x_full, "toarray") else np.asarray(raw_x_full), raw_counts
            )

            assert "connectivities" in b_sub22.obsp
            np.testing.assert_allclose(
                sp.csr_matrix(b_sub22.obsp["connectivities"]).toarray(),
                obsp_mat.toarray()[np.ix_([0, 2], [0, 2])],
            )
            assert "gene_graph" in b_sub22.varp
            np.testing.assert_allclose(
                sp.csr_matrix(b_sub22.varp["gene_graph"]).toarray(),
                varp_mat.toarray()[np.ix_([1, 3], [1, 3])],
            )
            assert b_sub22.raw is not None
            raw_x_sub = b_sub22.raw.X.to_memory() if hasattr(b_sub22.raw.X, "to_memory") else b_sub22.raw.X
            np.testing.assert_array_equal(
                raw_x_sub.toarray() if hasattr(raw_x_sub, "toarray") else np.asarray(raw_x_sub),
                raw_counts[[0, 2], :],
            )

    # 3. `with sscm.Store.open(...) as st:` / `st.close()` raising `ValueError` after close without crashing
    with sscm.Store.open(sscm_dir, mmap=True, validate=True) as st_ctx:
        np.testing.assert_array_equal(sscm.SSCMMatrix(st_ctx, dtype=np.int32).toarray(), counts)
    # Double close is safe / idempotent, and any use after close raises `ValueError` cleanly
    st_ctx.close()
    with pytest.raises(ValueError):
        _ = st_ctx.framed_data_view()
    with pytest.raises(ValueError):
        st_ctx.validate()
    with pytest.raises(ValueError):
        _ = sscm.SSCMMatrix(st_ctx, dtype=np.int32).toarray()

    # 4. `sscm.io.convert_h5ad` converting an `.h5ad` with `csc_matrix` `X` cleanly to `SSCMMatrix`
    csc_h5_in = tmp_path / "csc_input.h5ad"
    csc_h5_out = tmp_path / "csc_converted.h5ad"
    ad.AnnData(
        X=sp.csc_matrix(counts, dtype=np.int32),
        obs=obs_df.copy(),
        var=var_df.copy(),
    ).write_h5ad(csc_h5_in)
    with h5py.File(csc_h5_in, "r") as f_chk:
        assert f_chk["X"].attrs["encoding-type"] == "csc_matrix"

    sscm.io.convert_h5ad(csc_h5_in, csc_h5_out, chunk_rows=5, validate=True)
    conv_adata = sscm.read(csc_h5_out)
    assert isinstance(conv_adata.X, sscm.SSCMMatrix)
    np.testing.assert_array_equal(conv_adata.X.toarray(), counts)
    pd.testing.assert_index_equal(conv_adata.obs_names, obs_df.index)
    pd.testing.assert_index_equal(conv_adata.var_names, var_df.index)
