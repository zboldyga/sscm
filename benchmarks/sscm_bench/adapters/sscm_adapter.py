"""`AnnData`-first adapters for `sscm-h5ad` and `sscm-zarr` (`IOSpec("sscm_matrix", "1.0.0")`).

All operations execute through `anndata.AnnData`, `scanpy`, `fast-array-utils`, and `sscm`
(`sscm.scverse.register_all()` enabled), sharing 100% identical `obs`/`var` metadata framing and
container layout with the `csr-*` and `csc-*` baselines.
"""

from __future__ import annotations

import time
import warnings
from pathlib import Path
from typing import Any, Literal

import anndata as ad
import h5py
import numpy as np
import pandas as pd
import scanpy as sc
import scipy.sparse as sp
import zarr

import sscm

from ..data import DatasetBundle, ShardSpec
from ..entropy import fsync_tree, path_total_bytes
from ..measure import total_rss_mb
from .base import (
    AdapterCallResult,
    BatchStreamOutput,
    Combinatorial2GeneOutput,
    CurationOutput,
    FeatureBlocksOutput,
    FeatureReadOutput,
    FootprintOpenOutput,
    GraphMinkowskiOutput,
    GroupedStatsOutput,
    HurdleMASTOutput,
    IngestOutput,
    MaterializeNormOutput,
    MeanVarOutput,
    MoransIOutput,
    NBIRLSOutput,
    PCAOutput,
    RawQCOutput,
    SparseHistSplitOutput,
    SparseMatrixOutput,
    SpMMOutput,
    SubsetOutput,
    SweepOutput,
    SystemAdapter,
    UnsupportedOperationError,
    WilcoxonOutput,
)


def _has_fau() -> bool:
    try:
        import fast_array_utils  # noqa: F401

        return True
    except ImportError:
        return False


class _RepeatableChunks:
    """Re-iterable wrapper around a chunk generator factory (`O(1-chunk)` on `main` & iterable on older builds)."""

    def __init__(self, factory: Any) -> None:
        self._factory = factory

    def __iter__(self):
        return self._factory()


def _legacy_store_c_heap_bytes(st: Any) -> int:
    """Return exact unpacked C-heap index bytes for pre-`memory_breakdown()` `Store` builds."""
    if hasattr(st, "c_heap_bytes"):
        return int(st.c_heap_bytes)
    ntr = int(getattr(st, "n_tile_rows", st.n_rows))
    np_alloc = max(1, ntr)
    n_alloc = max(1, int(st.n_rows))
    g_alloc = max(1, int(st.n_cols))
    tot = 8 * (ntr + 1) + 12 * np_alloc + 16 * g_alloc
    if bool(getattr(st, "has_row_order", False)):
        tot += 16 * n_alloc
    return tot


class _SSCMContainerBase(SystemAdapter):
    """Shared implementation for `sscm-h5ad` and `sscm-zarr`."""

    family = "sscm"
    in_memory_only = False
    holds_materialized_norm32 = False
    container_ext: Literal["h5ad", "zarr"] = "h5ad"

    def __init__(self) -> None:
        super().__init__()
        sscm.scverse.register_all()
        self.adata: ad.AnnData | None = None
        self.adata_mod2: ad.AnnData | None = None
        self.container_path: Path | None = None
        self.mod2_container_path: Path | None = None
        self._cold_mode_active: bool = False

    def set_threads(self, nthreads: int) -> None:
        super().set_threads(nthreads)
        sscm.set_num_threads(self.threads)
        try:
            from threadpoolctl import threadpool_limits

            self._blas_lim = threadpool_limits(limits=self.threads, user_api="blas")
        except Exception:
            pass

    def _target_file(self, store_dir: Path) -> Path:
        return store_dir / f"dataset.{self.container_ext}"

    def _mod2_file(self, store_dir: Path) -> Path:
        return store_dir / f"dataset_mod2.{self.container_ext}"

    def _write_adata(self, adata: ad.AnnData, dst: Path, *, sync: bool = True) -> None:
        if self.container_ext == "h5ad":
            adata.write_h5ad(dst)
        else:
            adata.write_zarr(dst)
        if sync:
            fsync_tree(dst)

    def _read_adata(self, src: Path) -> ad.AnnData:
        # Clear weak store cache before timed open so open measures true container read
        import sscm._io as _sscm_io

        _sscm_io._H5_READ_CACHE.clear()
        _sscm_io._ZARR_READ_CACHE.clear()
        if self.container_ext == "h5ad":
            return ad.read_h5ad(src)
        return ad.read_zarr(src)

    def prepare_call(self, op_name: str, *, mode: str = "warm") -> None:
        self._cold_mode_active = mode == "cold"
        if mode == "warm" and self.adata is None and self.container_path is not None and not op_name.startswith("storage."):
            self.adata = self._read_adata(self.container_path)

    def reopen_for_cold(self) -> float:
        # For cold subset/batch/feature_read calls, release in-RAM `adata` so `sscm.read_rows`
        # (or `ad.read_h5ad` for full-matrix ops) hits disk directly without pre-loaded RAM!
        self.adata = None
        self.adata_mod2 = None
        return 0.0

    def close(self) -> None:
        self.adata = None
        self.adata_mod2 = None

    # ---- Storage Lifecycle ----

    def ingest_chunks(self, bundle: DatasetBundle, store_dir: Path) -> AdapterCallResult:
        store_dir.mkdir(parents=True, exist_ok=True)
        dst = self._target_file(store_dir)
        self.store_dir = store_dir
        self.container_path = dst
        self.mod2_container_path = None
        self.adata_mod2 = None
        self.bundle = bundle

        raw_mat = sscm.from_csr_chunks(_RepeatableChunks(lambda: bundle.iter_csr_chunks(10_000)), dtype=np.int32)
        obs = bundle.make_obs_df()
        var = bundle.make_var_df()

        adata = ad.AnnData(X=raw_mat.astype(np.float64), obs=obs, var=var, layers={"counts": raw_mat})
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", UserWarning)
            sc.pp.normalize_total(adata, target_sum=1e4)
            sc.pp.log1p(adata)
        adata.X = adata.X.astype(np.float32)

        self._write_adata(adata, dst)
        if bundle.has_paired_modality:
            dst2 = self._mod2_file(store_dir)
            self.mod2_container_path = dst2
            raw_m2 = sscm.from_csr_chunks(
                _RepeatableChunks(lambda: bundle.iter_mod2_csr_chunks(10_000)), dtype=np.int32
            )
            obs2 = pd.DataFrame(index=obs.index)
            var2 = pd.DataFrame(index=[f"mod2_var_{j}" for j in range(bundle.n_vars_mod2)])
            ad2 = ad.AnnData(X=raw_m2.astype(np.float64), obs=obs2, var=var2, layers={"counts": raw_m2})
            with warnings.catch_warnings():
                warnings.simplefilter("ignore", UserWarning)
                sc.pp.normalize_total(ad2, target_sum=1e4)
                sc.pp.log1p(ad2)
            ad2.X = ad2.X.astype(np.float32)
            self._write_adata(ad2, dst2)
        sz = path_total_bytes(dst)
        bpn = 8.0 * sz / max(bundle.nnz, 1)
        return AdapterCallResult(
            output=IngestOutput(store_path=dst, raw_bytes=sz, bits_per_nnz=bpn),
            impl_detail=f"sscm.from_csr_chunks + AnnData.write_{self.container_ext} (1x Store deduplicated) + fsync",
        )

    def materialize_normalized(self, bundle: DatasetBundle, store_dir: Path) -> AdapterCallResult:
        dst = self._target_file(store_dir)
        sz = path_total_bytes(dst)
        return AdapterCallResult(
            output=MaterializeNormOutput(norm_policy="lazy_on_the_fly", norm_bytes=0, total_bytes_with_norm=sz),
            impl_detail="lazy two-layer TransformPipeline (0 extra bytes, 0.0 s)",
            override_elapsed_s=0.0,
            override_cpu_s=0.0,
        )

    def open_store(self, bundle: DatasetBundle, store_dir: Path) -> AdapterCallResult:
        dst = self._target_file(store_dir)
        self.store_dir = store_dir
        self.container_path = dst
        dst2 = self._mod2_file(store_dir)
        self.mod2_container_path = dst2 if dst2.exists() else None
        self.adata_mod2 = None
        self.bundle = bundle
        rss_before = total_rss_mb()
        self.adata = self._read_adata(dst)
        rss_after = total_rss_mb()
        sz = path_total_bytes(dst)
        bpn = 8.0 * sz / max(bundle.nnz, 1)
        l2 = bundle.level2_floor_bits_per_nnz
        ratio = bpn / l2 if l2 > 0 else 0.0

        st_open = self.adata.X.store
        mb_fn = getattr(st_open, "memory_breakdown", None)
        if mb_fn is not None:
            mb = mb_fn()
            c_heap = int(mb["c_heap_bytes"])
            st_disk = int(mb["data_bytes"] + mb["aux_bytes"])
            st_ram = int(mb["total_bytes"])
        else:
            c_heap = _legacy_store_c_heap_bytes(st_open)
            st_disk = int(st_open.nbytes)
            st_ram = st_disk + c_heap
        ram_disk_ratio = float(st_ram) / float(max(st_disk, 1))

        return AdapterCallResult(
            output=FootprintOpenOutput(
                raw_bytes=sz,
                norm_bytes=0,
                total_bytes=sz,
                bits_per_nnz=bpn,
                both_states_bits_per_nnz=bpn,
                ratio_to_level2_floor=ratio,
                open_rss_growth_mb=max(0.0, rss_after - rss_before),
            ),
            impl_detail=f"ad.read_{self.container_ext} (SSCMMatrix X & layers['counts'] share 1 Store, c_heap={c_heap}B)",
            extra_metrics={
                "sscm_store_disk_bytes": st_disk,
                "sscm_c_heap_bytes": c_heap,
                "sscm_store_ram_bytes": st_ram,
                "sscm_ram_to_disk_ratio": ram_disk_ratio,
                "sscm_c_heap_ratio": float(c_heap) / float(max(st_disk, 1)),
                "sscm_tile_rows": int(st_open.tile_rows),
                "sscm_n_tile_cols": int(st_open.n_tile_cols),
            },
        )

    # ---- Helpers ----

    def _ensure_adata(self) -> ad.AnnData:
        if self.adata is None:
            assert self.container_path is not None
            self.adata = self._read_adata(self.container_path)
        return self.adata

    def _ensure_adata_mod2(self) -> ad.AnnData:
        if self.adata_mod2 is None:
            assert self.mod2_container_path is not None
            self.adata_mod2 = self._read_adata(self.mod2_container_path)
        return self.adata_mod2

    def _slice_rows(self, rows: np.ndarray, *, mode: Literal["raw", "norm"], cols: np.ndarray | None) -> sp.csr_matrix:
        if self._cold_mode_active and self.container_path is not None:
            elem = "layers/counts" if mode == "raw" else "X"
            sub_m = sscm.read_rows(self.container_path, rows, elem_path=elem)
            if cols is not None:
                sub_m = sub_m[:, cols]
            return sub_m.tocsr()

        a = self._ensure_adata()
        sub_a = a[rows] if cols is None else a[rows, cols]
        mat = sub_a.layers["counts"] if mode == "raw" else sub_a.X
        return mat.tocsr()

    # ---- W4 Shards Setup ----

    def prepare_w4_shards(
        self, bundle: DatasetBundle, shard_specs: list[ShardSpec], shards_root: Path
    ) -> list[Path]:
        shards_root.mkdir(parents=True, exist_ok=True)
        csr_full = bundle.load_csr(mmap=False)
        paths: list[Path] = []
        for idx, sp_spec in enumerate(shard_specs):
            sub_csr = csr_full[sp_spec.row_start : sp_spec.row_stop][:, sp_spec.union_cols]
            sub_csr.sort_indices()
            m_sh = sscm.SSCMMatrix(sub_csr, dtype=np.int32)
            obs_sh = pd.DataFrame(index=[f"obs_{r}" for r in range(sp_spec.row_start, sp_spec.row_stop)])
            var_sh = pd.DataFrame(index=[f"var_{int(c):07d}" for c in sp_spec.union_cols])
            sh_path = shards_root / f"shard_{idx}.{self.container_ext}"
            self._write_adata(ad.AnnData(X=m_sh, obs=obs_sh, var=var_sh), sh_path, sync=False)
            paths.append(sh_path)
        return paths

    def _load_raw_store_from_container(self, path: Path) -> sscm.Store:
        if self.container_ext == "h5ad":
            with h5py.File(path, "r") as f:
                grp = f["layers/counts"] if "layers" in f and "counts" in f["layers"] else f["X"]
                return sscm.read_elem(grp).store
        zg = zarr.open_group(str(path), mode="r")
        grp = zg["layers/counts"] if "layers" in zg and "counts" in zg["layers"] else zg["X"]
        return sscm.read_elem(grp).store

    # ---- Operations ----

    def run_operation(
        self,
        op_name: str,
        bundle: DatasetBundle,
        *,
        params: dict[str, Any],
        pca_gram_dtype: str = "float64",
        deadline_s: float | None = None,
    ) -> AdapterCallResult:
        # ---- GPU ----
        if op_name.startswith(("gpu_loader.", "gpu_train.")):
            from ..gpu import run_sscm_gpu_operation

            a = self._ensure_adata()
            return run_sscm_gpu_operation(
                op_name,
                bundle,
                mat_raw=a.layers["counts"],
                mat_norm=a.X,
                seed=int(params.get("seed", 0)),
                deadline_s=deadline_s,
            )

        # ---- storage.convert_h5ad ----
        if op_name == "storage.convert_h5ad":
            src_h5ad: Path = params["src_h5ad"]
            out_dir_cv: Path = params["out_dir"]
            out_dir_cv.mkdir(parents=True, exist_ok=True)
            dst_cv = out_dir_cv / f"converted.{self.container_ext}"

            t0 = time.perf_counter()
            if self.container_ext == "h5ad":
                sscm.convert_h5ad(src_h5ad, dst_cv, chunk_rows=10_000)
                fsync_tree(dst_cv)
                how_cv = "sscm.convert_h5ad(chunk_rows=10_000, O(1 chunk) C11 streaming) + fsync"
            else:
                def _iter_h5_chunks():
                    with h5py.File(src_h5ad, "r") as fin:
                        sd = ad.io.sparse_dataset(fin["X"])
                        for r0 in range(0, bundle.n_obs, 10_000):
                            yield sp.csr_matrix(sd[r0 : min(bundle.n_obs, r0 + 10_000)])

                m_cv = sscm.from_csr_chunks(_RepeatableChunks(_iter_h5_chunks), dtype=np.int32)
                with h5py.File(src_h5ad, "r") as fin:
                    obs_cv = ad.io.read_elem(fin["obs"])
                    var_cv = ad.io.read_elem(fin["var"])
                self._write_adata(ad.AnnData(X=m_cv, obs=obs_cv, var=var_cv), dst_cv)
                how_cv = "chunked h5ad -> sscm.from_csr_chunks -> write_zarr + fsync"
            el_cv = time.perf_counter() - t0

            samp_idx = np.linspace(0, bundle.n_obs - 1, min(16, bundle.n_obs), dtype=np.int64)
            samp_csr = sscm.read_rows(dst_cv, samp_idx, elem_path="X").tocsr()
            return AdapterCallResult(
                output=CurationOutput(
                    out_path=dst_cv,
                    bytes_written=path_total_bytes(dst_cv),
                    n_rows=bundle.n_obs,
                    n_cols=bundle.n_vars,
                    nnz=bundle.nnz,
                    verify_sample_rows=samp_idx,
                    verify_sample_csr=samp_csr,
                ),
                impl_detail=how_cv,
                override_elapsed_s=el_cv,
                extra_metrics={"raw_csr_bytes": int(params.get("raw_csr_bytes", 0))},
            )

        # ---- batch.* ----
        if op_name == "batch.tokens_256":
            from sscm.torch import _cpu_pack_tokens

            batch_rows_tok: list[np.ndarray] = params["batches"]
            x_tok: sscm.SSCMMatrix | None = self._ensure_adata().X if not self._cold_mode_active else None
            sums_tok: list[float] = []
            samp_tok: tuple[np.ndarray, np.ndarray, np.ndarray] | None = None
            t0 = time.perf_counter()
            partial_tok = False
            for bi, br in enumerate(batch_rows_tok):
                if self._cold_mode_active:
                    assert self.container_path is not None
                    sub_m = sscm.read_rows(self.container_path, br, elem_path="X")
                    ids_t, vals_t, lens_t = _cpu_pack_tokens(sub_m, np.arange(len(br), dtype=np.int64), None)
                else:
                    assert x_tok is not None
                    ids_t, vals_t, lens_t = _cpu_pack_tokens(x_tok, br, None)
                sums_tok.append(float(vals_t.sum(dtype=np.float64)))
                if bi == 0:
                    samp_tok = (ids_t, vals_t, lens_t)
                if deadline_s is not None and (time.perf_counter() - t0) > deadline_s:
                    partial_tok = True
                    break
            consumer_tok = time.perf_counter() - t0

            prod_tok: float | None = None
            if not self._cold_mode_active and not partial_tok and x_tok is not None:
                tp0 = time.perf_counter()
                for br in batch_rows_tok:
                    _ = _cpu_pack_tokens(x_tok, br, None)
                prod_tok = time.perf_counter() - tp0

            return AdapterCallResult(
                output=BatchStreamOutput(
                    batch_rows=batch_rows_tok[: len(sums_tok)],
                    batch_sums=np.array(sums_tok, dtype=np.float64),
                    sample_batch_idx=0,
                    sample_batch_csr=None,
                    sample_tokens=samp_tok,
                    completed_batches=len(sums_tok),
                    total_batches=len(batch_rows_tok),
                    partial=partial_tok,
                    producer_time_s=prod_tok,
                ),
                impl_detail=(
                    f"sscm.read_rows({self.container_ext}) + M.pack_csr_tokens"
                    if self._cold_mode_active
                    else "sscm.torch._cpu_pack_tokens (single-pass C11 M.pack_csr_tokens)"
                ),
                override_elapsed_s=consumer_tok,
            )

        if op_name == "batch.paired_multimodal":
            batch_rows_p: list[np.ndarray] = params["batches"]
            cols_p = bundle.hvg_indices
            a1_col = None
            a2_full = None
            if not self._cold_mode_active:
                a1_col = self._ensure_adata()[:, cols_p]
                a2_full = self._ensure_adata_mod2()

            sums_p: list[float] = []
            samp_c1: sp.csr_matrix | None = None
            samp_c2: sp.csr_matrix | None = None
            t0 = time.perf_counter()
            partial_p = False
            for bi, br in enumerate(batch_rows_p):
                if self._cold_mode_active:
                    assert self.mod2_container_path is not None
                    c1 = self._slice_rows(br, mode="norm", cols=cols_p)
                    c2 = sscm.read_rows(self.mod2_container_path, br, elem_path="X").tocsr()
                else:
                    assert a1_col is not None and a2_full is not None
                    c1 = a1_col[br].X.tocsr()
                    c2 = a2_full[br].X.tocsr()
                sums_p.append(float(c1.data.sum(dtype=np.float64)) + float(c2.data.sum(dtype=np.float64)))
                if bi == 0:
                    samp_c1 = c1
                    samp_c2 = c2
                if deadline_s is not None and (time.perf_counter() - t0) > deadline_s:
                    partial_p = True
                    break
            consumer_s_p = time.perf_counter() - t0

            prod_s_p: float | None = None
            if not self._cold_mode_active and not partial_p and a1_col is not None and a2_full is not None:
                tp0 = time.perf_counter()
                for br in batch_rows_p:
                    _ = a1_col[br].X.tocsr()
                    _ = a2_full[br].X.tocsr()
                prod_s_p = time.perf_counter() - tp0

            return AdapterCallResult(
                output=BatchStreamOutput(
                    batch_rows=batch_rows_p[: len(sums_p)],
                    batch_sums=np.array(sums_p, dtype=np.float64),
                    sample_batch_idx=0,
                    sample_batch_csr=samp_c1,
                    sample_batch_mod2_csr=samp_c2,
                    completed_batches=len(sums_p),
                    total_batches=len(batch_rows_p),
                    partial=partial_p,
                    producer_time_s=prod_s_p,
                ),
                impl_detail=(
                    f"paired sscm.read_rows({self.container_ext}) mod1+mod2"
                    if self._cold_mode_active
                    else "paired lockstep AnnData_mod1[batch, hvg].X.tocsr() + AnnData_mod2[batch].X.tocsr()"
                ),
                override_elapsed_s=consumer_s_p,
            )

        if op_name in ("batch.epoch_hvg_256", "batch.epoch_all_4096", "batch.perturbation_sets"):
            batch_rows: list[np.ndarray] = params["batches"]
            is_raw = op_name == "batch.epoch_all_4096"
            cols = None if is_raw else bundle.hvg_indices
            mode_str: Literal["raw", "norm"] = "raw" if is_raw else "norm"

            # Pre-slice column view once on AnnData (`adata[:, hvg]`) when warm
            a_col = None
            if not self._cold_mode_active:
                a_full = self._ensure_adata()
                a_col = a_full if cols is None else a_full[:, cols]

            sums: list[float] = []
            sample_csr: sp.csr_matrix | None = None
            t0 = time.perf_counter()
            partial = False
            for bi, br in enumerate(batch_rows):
                if self._cold_mode_active:
                    sub_csr = self._slice_rows(br, mode=mode_str, cols=cols)
                else:
                    assert a_col is not None
                    mat_b = a_col[br].layers["counts"] if is_raw else a_col[br].X
                    sub_csr = mat_b.tocsr()
                sums.append(float(sub_csr.data.sum(dtype=np.float64)))
                if bi == 0:
                    sample_csr = sub_csr
                if deadline_s is not None and (time.perf_counter() - t0) > deadline_s:
                    partial = True
                    break
            consumer_s = time.perf_counter() - t0

            # Measure producer-only cost on warm runs when not capped
            prod_s: float | None = None
            if not self._cold_mode_active and not partial and a_col is not None:
                tp0 = time.perf_counter()
                for br in batch_rows:
                    mat_b = a_col[br].layers["counts"] if is_raw else a_col[br].X
                    _ = mat_b.tocsr()
                prod_s = time.perf_counter() - tp0

            return AdapterCallResult(
                output=BatchStreamOutput(
                    batch_rows=batch_rows[: len(sums)],
                    batch_sums=np.array(sums, dtype=np.float64),
                    sample_batch_idx=0,
                    sample_batch_csr=sample_csr,
                    completed_batches=len(sums),
                    total_batches=len(batch_rows),
                    partial=partial,
                    producer_time_s=prod_s,
                ),
                impl_detail=(
                    f"sscm.read_rows({self.container_ext})" if self._cold_mode_active else "AnnData[batch_rows].X.tocsr()"
                ),
                override_elapsed_s=consumer_s,
            )

        # ---- subset.* & diagnostic.random_1pct_rows ----
        if op_name == "subset.all_perturbations_sweep":
            a = self._ensure_adata()
            a_hvg = a[:, bundle.hvg_indices]
            pert = bundle.perturbation
            u_grps = np.unique(pert[pert >= 0])
            order = np.argsort(pert, kind="mergesort")
            sorted_p = pert[order]
            lo_idx = np.searchsorted(sorted_p, u_grps, side="left")
            hi_idx = np.searchsorted(sorted_p, u_grps, side="right")

            g_sums: list[float] = []
            g_done: list[int] = []
            sample_grps: dict[int, sp.csr_matrix] = {}
            t0 = time.perf_counter()
            partial = False
            for gi, g_val in enumerate(u_grps):
                g_rows = np.sort(order[lo_idx[gi] : hi_idx[gi]]).astype(np.int64)
                sub_csr = a_hvg[g_rows].X.tocsr()
                g_sums.append(float(sub_csr.data.sum(dtype=np.float64)))
                g_done.append(int(g_val))
                if len(sample_grps) < 8 and len(g_rows) <= 300:
                    sample_grps[int(g_val)] = sub_csr
                if deadline_s is not None and (time.perf_counter() - t0) > deadline_s:
                    partial = True
                    break

            return AdapterCallResult(
                output=SweepOutput(
                    group_ids=np.array(g_done, dtype=np.int32),
                    group_sums=np.array(g_sums, dtype=np.float64),
                    sample_groups=sample_grps,
                    completed_groups=len(g_done),
                    total_groups=len(u_grps),
                    partial=partial,
                ),
                impl_detail="AnnData[:, hvg][group_rows].X.tocsr()",
            )

        if op_name.startswith("subset.") or op_name == "diagnostic.random_1pct_rows":
            rows = params["rows"]
            is_norm_hvg = op_name in (
                "subset.cluster_norm_hvg",
                "subset.perturbation_norm_hvg",
                "subset.random_10k_norm_hvg",
                "subset.all_obs_norm_hvg",
            )
            cols = bundle.hvg_indices if is_norm_hvg else None
            m_mode: Literal["raw", "norm"] = "norm" if is_norm_hvg else "raw"
            if op_name == "subset.all_obs_norm_hvg":
                if self._cold_mode_active and self.container_path is not None:
                    a_c = self._read_adata(self.container_path)
                    sub_csr = a_c[:, cols].X.tocsr()
                else:
                    sub_csr = self._ensure_adata()[:, cols].X.tocsr()
            else:
                sub_csr = self._slice_rows(rows, mode=m_mode, cols=cols)
            return AdapterCallResult(
                output=SubsetOutput(rows=rows, cols=cols, matrix=sub_csr, mode=m_mode),
                impl_detail=f"sscm.read_rows({self.container_ext})" if self._cold_mode_active else "AnnData[rows, cols]",
            )

        # ---- curation.* ----
        if op_name == "curation.shuffle_subset_80pct":
            assert self.container_path is not None
            rows_w3: np.ndarray = params["rows"]
            out_dir: Path = params["out_dir"]
            out_dir.mkdir(parents=True, exist_ok=True)
            dst_w3 = out_dir / f"w3_shuffled.{self.container_ext}"

            t0 = time.perf_counter()
            src_st = self._load_raw_store_from_container(self.container_path)
            sub_st = sscm.slice_store_rows(src_st, rows_w3)
            m_out = sscm.SSCMMatrix(sub_st, dtype=np.int32)
            obs_w3 = bundle.make_obs_df().iloc[rows_w3].copy()
            var_w3 = bundle.make_var_df()
            self._write_adata(ad.AnnData(X=m_out, obs=obs_w3, var=var_w3), dst_w3)
            el_s = time.perf_counter() - t0

            # Sample 16 rows outside timer for oracle verification
            samp_idx = np.linspace(0, len(rows_w3) - 1, min(16, len(rows_w3)), dtype=np.int64)
            samp_csr = sscm.read_rows(dst_w3, samp_idx, elem_path="X").tocsr()
            return AdapterCallResult(
                output=CurationOutput(
                    out_path=dst_w3,
                    bytes_written=path_total_bytes(dst_w3),
                    n_rows=sub_st.n_rows,
                    n_cols=sub_st.n_cols,
                    nnz=sub_st.nnz,
                    verify_sample_rows=samp_idx,
                    verify_sample_csr=samp_csr,
                ),
                impl_detail=f"sscm.slice_store_rows (zero-decode) + AnnData.write_{self.container_ext} + fsync",
                override_elapsed_s=el_s,
            )

        if op_name == "curation.concat_8_shards_union":
            shard_paths: list[Path] = params["shard_paths"]
            shard_specs: list[ShardSpec] = params["shard_specs"]
            out_dir_w4: Path = params["out_dir"]
            out_dir_w4.mkdir(parents=True, exist_ok=True)
            dst_w4 = out_dir_w4 / f"w4_concat.{self.container_ext}"

            t0 = time.perf_counter()
            sh_stores = [self._load_raw_store_from_container(p) for p in shard_paths]
            merged_st = sscm.concat_stores(
                sh_stores,
                shard_cols=[s.union_cols for s in shard_specs],
                n_cols=bundle.n_vars,
            )
            m_merged = sscm.SSCMMatrix(merged_st, dtype=np.int32)
            self._write_adata(ad.AnnData(X=m_merged, obs=bundle.make_obs_df(), var=bundle.make_var_df()), dst_w4)
            el_s = time.perf_counter() - t0

            samp_idx = np.linspace(0, merged_st.n_rows - 1, min(24, merged_st.n_rows), dtype=np.int64)
            samp_csr = sscm.read_rows(dst_w4, samp_idx, elem_path="X").tocsr()
            return AdapterCallResult(
                output=CurationOutput(
                    out_path=dst_w4,
                    bytes_written=path_total_bytes(dst_w4),
                    n_rows=merged_st.n_rows,
                    n_cols=merged_st.n_cols,
                    nnz=merged_st.nnz,
                    verify_sample_rows=samp_idx,
                    verify_sample_csr=samp_csr,
                ),
                impl_detail=f"sscm.concat_stores (CSR-free union transcode) + AnnData.write_{self.container_ext} + fsync",
                override_elapsed_s=el_s,
            )

        if op_name == "curation.sort_by_condition":
            perm: np.ndarray = params["rows"]
            out_dir_sort: Path = params["out_dir"]
            out_dir_sort.mkdir(parents=True, exist_ok=True)
            dst_sort = out_dir_sort / f"sorted.{self.container_ext}"

            a_in = self._ensure_adata()
            t0 = time.perf_counter()
            a_sorted = a_in[perm].copy()
            self._write_adata(a_sorted, dst_sort)
            el_s = time.perf_counter() - t0

            samp_idx = np.linspace(0, len(perm) - 1, min(16, len(perm)), dtype=np.int64)
            samp_csr = sscm.read_rows(dst_sort, samp_idx, elem_path="layers/counts").tocsr()
            return AdapterCallResult(
                output=CurationOutput(
                    out_path=dst_sort,
                    bytes_written=path_total_bytes(dst_sort),
                    n_rows=len(perm),
                    n_cols=bundle.n_vars,
                    nnz=bundle.nnz,
                    verify_sample_rows=samp_idx,
                    verify_sample_csr=samp_csr,
                ),
                impl_detail=f"AnnData[perm].copy() (1x shared Store memoized) + write_{self.container_ext} + fsync",
                override_elapsed_s=el_s,
            )

        if op_name == "curation.view_and_compact_hvg":
            rows_vc: np.ndarray = params["rows"]
            cols_vc = bundle.hvg_indices
            out_dir_vc: Path = params["out_dir"]
            out_dir_vc.mkdir(parents=True, exist_ok=True)
            dst_vc = out_dir_vc / f"compacted_hvg.{self.container_ext}"

            a_in = self._ensure_adata()
            t0 = time.perf_counter()
            t_v0 = time.perf_counter()
            sub_view = a_in[rows_vc, cols_vc]
            view_ms = (time.perf_counter() - t_v0) * 1e3
            a_comp = sub_view.copy()
            self._write_adata(a_comp, dst_vc)
            el_vc = time.perf_counter() - t0

            def _mat_ram_bytes(m: sscm.SSCMMatrix) -> int:
                mb_m = getattr(m.store, "memory_breakdown", None)
                tot = (
                    int(mb_m()["total_bytes"])
                    if mb_m is not None
                    else int(m.store.nbytes + _legacy_store_c_heap_bytes(m.store))
                )
                seen: set[int] = set()
                for v in (*(op.vec for op in m.pipeline.ops), m.pipeline.r_post, m.pipeline.c_post):
                    if v is None:
                        continue
                    blob = getattr(v, "blob", None)
                    arr = blob if isinstance(blob, np.ndarray) else (v if isinstance(v, np.ndarray) else None)
                    if arr is not None:
                        base = arr.base if isinstance(arr.base, np.ndarray) else arr
                        if id(base) not in seen:
                            seen.add(id(base))
                            tot += int(base.nbytes)
                    elif hasattr(v, "nbytes") and id(v) not in seen:
                        seen.add(id(v))
                        tot += int(v.nbytes)
                return tot

            parent_ram = _mat_ram_bytes(a_in.X)
            comp_ram = _mat_ram_bytes(a_comp.X)
            comp_ratio = float(comp_ram) / float(max(parent_ram, 1))

            samp_idx = np.linspace(0, len(rows_vc) - 1, min(16, len(rows_vc)), dtype=np.int64)
            samp_csr = sscm.read_rows(dst_vc, samp_idx, elem_path="X").tocsr()
            return AdapterCallResult(
                output=CurationOutput(
                    out_path=dst_vc,
                    bytes_written=path_total_bytes(dst_vc),
                    n_rows=len(rows_vc),
                    n_cols=len(cols_vc),
                    nnz=int(a_comp.X.store.nnz),
                    verify_sample_rows=samp_idx,
                    verify_sample_csr=samp_csr,
                    mode="norm",
                    cols=cols_vc,
                ),
                impl_detail=f"O(1) zero-copy view ({view_ms:.3f} ms) + .copy() compact + write_{self.container_ext} + fsync",
                override_elapsed_s=el_vc,
                extra_metrics={
                    "sscm_view_latency_ms": view_ms,
                    "sscm_compacted_to_parent_ratio": comp_ratio,
                    "compacted_ram_bytes": comp_ram,
                    "parent_ram_bytes": parent_ram,
                },
            )

        # ---- stats.* ----
        if op_name == "stats.full_qc_raw":
            if self._cold_mode_active and self.container_path is not None:
                a_src = self._read_adata(self.container_path)
            else:
                a_src = self._ensure_adata()
            a_raw = ad.AnnData(X=a_src.layers["counts"], obs=a_src.obs[[]], var=a_src.var[["mt"]].copy())
            obs_qc, var_qc = sc.pp.calculate_qc_metrics(
                a_raw, qc_vars=["mt"], percent_top=None, log1p=False, inplace=False
            )
            if _has_fau():
                from fast_array_utils import stats as fau_stats

                g_mean, g_var = fau_stats.mean_var(a_raw.X, axis=0, correction=0)
            else:
                g_mean, g_var = a_raw.X.mean_var(axis=0, correction=0)
            return AdapterCallResult(
                output=RawQCOutput(
                    cell_total=obs_qc["total_counts"].to_numpy(np.float64),
                    cell_nnz=obs_qc["n_genes_by_counts"].to_numpy(np.float64),
                    cell_mt=obs_qc["total_counts_mt"].to_numpy(np.float64),
                    gene_nnz=var_qc["n_cells_by_counts"].to_numpy(np.float64),
                    gene_sum=np.asarray(g_mean, dtype=np.float64) * bundle.n_obs,
                    gene_var=np.asarray(g_var, dtype=np.float64),
                ),
                impl_detail="sc.pp.calculate_qc_metrics + fast_array_utils.stats.mean_var on SSCMMatrix",
            )

        if op_name == "stats.full_mean_var_norm":
            a = self._ensure_adata()
            if _has_fau():
                from fast_array_utils import stats as fau_stats

                m, v = fau_stats.mean_var(a.X, axis=0, correction=0)
            else:
                m, v = a.X.mean_var(axis=0, correction=0)
            return AdapterCallResult(
                output=MeanVarOutput(mean=np.asarray(m, np.float64), var=np.asarray(v, np.float64), mode="norm"),
                impl_detail="fast_array_utils.stats.mean_var(adata.X)",
            )

        if op_name in ("stats.subset_0p1pct_raw", "stats.subset_0p1pct_norm", "stats.subset_cluster_norm"):
            rows_s = params["rows"]
            is_raw = op_name == "stats.subset_0p1pct_raw"
            a = self._ensure_adata()
            sub_x: sscm.SSCMMatrix = a[rows_s].layers["counts"] if is_raw else a[rows_s].X
            # Single fused C pass for col_nnz + col_sum + col_sumsq without CSR materialization!
            red = sub_x.reduce(col_nnz=True, col_sum=True, col_sumsq=True)
            nr = max(len(rows_s), 1)
            mean = red["col_sum"] / nr
            var = np.maximum(red["col_sumsq"] / nr - mean * mean, 0.0)
            return AdapterCallResult(
                output=MeanVarOutput(
                    mean=mean,
                    var=var,
                    nnz=red["col_nnz"],
                    n_rows=len(rows_s),
                    rows=rows_s,
                    mode="raw" if is_raw else "norm",
                ),
                impl_detail="AnnData[rows].X.reduce(col_nnz, col_sum, col_sumsq) (zero CSR materialization)",
            )

        if op_name in (
            "stats.grouped_all_perturbations",
            "stats.grouped_clusters",
            "stats.grouped_pseudobulk_sum",
            "stats.grouped_markers_64",
        ):
            a = self._ensure_adata()
            labels_g: np.ndarray = params["labels"]
            n_groups_g = int(params["n_groups"])
            cols_g = bundle.marker_indices if op_name == "stats.grouped_markers_64" else None

            if op_name == "stats.grouped_pseudobulk_sum":
                x_raw: sscm.SSCMMatrix = a.layers["counts"]
                valid = (labels_g >= 0) & (labels_g < n_groups_g)
                n_cells = np.bincount(labels_g[valid], minlength=n_groups_g)[:n_groups_g].astype(np.int64)
                red_g = x_raw.group_reduce(labels_g, n_groups_g, nnz=False, sum=True, sumsq=False)
                return AdapterCallResult(
                    output=GroupedStatsOutput(n_cells=n_cells, mode="raw_sum", sum=red_g["sum"]),
                    impl_detail="AnnData.layers['counts'].group_reduce(sum=True)",
                )

            x_nrm: sscm.SSCMMatrix = a[:, cols_g].X if cols_g is not None else a.X
            valid = (labels_g >= 0) & (labels_g < n_groups_g)
            n_cells = np.bincount(labels_g[valid], minlength=n_groups_g)[:n_groups_g].astype(np.int64)
            red_g = x_nrm.group_reduce(labels_g, n_groups_g, nnz=True, sum=True, sumsq=True)
            s1, s2 = red_g["sum"], red_g["sumsq"]
            denom = n_cells[:, None].astype(np.float64)
            with np.errstate(divide="ignore", invalid="ignore"):
                mean_g = np.where(denom > 0.0, s1 / denom, 0.0)
                var_g = np.where(denom > 0.0, np.maximum(s2 - s1 * mean_g, 0.0) / denom, 0.0)
            return AdapterCallResult(
                output=GroupedStatsOutput(
                    n_cells=n_cells, mode="norm_mean_var", cols=cols_g, nnz=red_g["nnz"], mean=mean_g, var=var_g
                ),
                impl_detail="AnnData.X.group_reduce(nnz, sum, sumsq)",
            )

        if op_name == "stats.grouped_cluster_medians":
            a = self._ensure_adata()
            labels_m: np.ndarray = params["labels"]
            n_groups_m = int(params["n_groups"])
            valid_m = (labels_m >= 0) & (labels_m < n_groups_m)
            n_cells_m = np.bincount(labels_m[valid_m], minlength=n_groups_m)[:n_groups_m].astype(np.int64)
            agg_m = sc.get.aggregate(a, by="cluster", func="median")
            gi_m = (
                agg_m.obs["cluster"].astype(int).to_numpy()
                if "cluster" in agg_m.obs
                else agg_m.obs_names.astype(int).to_numpy()
            )
            v_med = agg_m.layers["median"]
            arr_med = v_med.toarray() if sp.issparse(v_med) else np.asarray(v_med, dtype=np.float64)
            full_med = np.zeros((n_groups_m, bundle.n_vars), dtype=np.float64)
            full_med[gi_m] = np.nan_to_num(arr_med, nan=0.0)
            return AdapterCallResult(
                output=GroupedStatsOutput(n_cells=n_cells_m, mode="norm_median", median=full_med),
                impl_detail="sc.get.aggregate(func='median') (1-pass group_reduce(nnz) >= ceil(n_k/2) prune + Tile-Column slabs)",
            )

        # ---- linalg.* ----
        if op_name == "linalg.spmm_right_all_64":
            a = self._ensure_adata()
            y = np.asarray(a.X @ bundle.W_all_64)
            return AdapterCallResult(
                output=SpMMOutput(result=y, orientation="right"),
                impl_detail="AnnData.X @ W_64",
            )

        if op_name == "linalg.spmm_left_all_64":
            a = self._ensure_adata()
            z = np.asarray(a.X.T @ bundle.U_all_64)
            return AdapterCallResult(
                output=SpMMOutput(result=z, orientation="left"),
                impl_detail="AnnData.X.T @ U_64 (identical single Store, zero transpose copy)",
            )

        if op_name == "linalg.spmm_left_all_192":
            a = self._ensure_adata()
            z = np.asarray(a.X.T @ bundle.U_all_192)
            return AdapterCallResult(
                output=SpMMOutput(result=z, orientation="left"),
                impl_detail="AnnData.X.T @ U_192 (1-decode multi-panel rmatmul, zero transpose copy)",
            )

        if op_name in ("linalg.spmm_left_subset_0p1pct", "linalg.spmm_left_subset_cluster"):
            a = self._ensure_adata()
            rows_p10: np.ndarray = params["rows"]
            u_sub = bundle.U_all_64[rows_p10]
            z = np.asarray(a[rows_p10].X.T @ u_sub)
            return AdapterCallResult(
                output=SpMMOutput(result=z, orientation="left_subset", rows=rows_p10),
                impl_detail="AnnData[rows].X.T @ U_S (non-materializing subset left kernel)",
            )

        if op_name == "linalg.spmm_left_hvg_64":
            a = self._ensure_adata()
            z = np.asarray(a[:, bundle.hvg_indices].X.T @ bundle.U_all_64)
            return AdapterCallResult(
                output=SpMMOutput(result=z, orientation="left", cols=bundle.hvg_indices),
                impl_detail="AnnData[:, hvg].X.T @ U_64",
            )

        if op_name == "linalg.pathway_scores_512":
            a = self._ensure_adata()
            y = np.asarray(a.X @ bundle.pathway_W)
            return AdapterCallResult(
                output=SpMMOutput(result=y, orientation="pathway"),
                impl_detail="AnnData.X @ W_512_sparse",
            )

        if op_name == "linalg.feature_rollup_sparse":
            a = self._ensure_adata()
            M_roll = bundle.rollup_matrix()
            x_raw: sscm.SSCMMatrix = a.layers["counts"]
            if hasattr(x_raw, "matmul_sparse_csr"):
                res_csr = x_raw.matmul_sparse_csr(M_roll, dtype=np.float32)
                return AdapterCallResult(
                    output=SparseMatrixOutput(matrix=res_csr),
                    execution_kind="native",
                    impl_detail="AnnData.layers['counts'].matmul_sparse_csr(M_rollup) (native C11 Gustavson SpGEMM)",
                )
            n_rows_r = x_raw.shape[0]
            step_r = 4_096
            blocks: list[sp.csr_matrix] = []
            for r0 in range(0, n_rows_r, step_r):
                r1 = min(n_rows_r, r0 + step_r)
                blk_csr = x_raw[r0:r1].tocsr()
                prod = sp.csr_matrix(blk_csr @ M_roll)
                prod.sort_indices()
                blocks.append(prod)
            res_csr = sp.vstack(blocks, format="csr") if len(blocks) > 1 else blocks[0]
            res_csr.sort_indices()
            return AdapterCallResult(
                output=SparseMatrixOutput(matrix=res_csr),
                execution_kind="non_native",
                impl_detail="bounded 4k-row chunked layers['counts'][r0:r1].tocsr() @ M_rollup (no C11 SpGEMM yet)",
            )

        if op_name == "linalg.spatial_morans_i":
            a = self._ensure_adata()
            W = bundle.spatial_graph()
            s0 = float(W.sum())
            if hasattr(sscm.linalg, "morans_i"):
                mi_raw = sscm.linalg.morans_i(a.X, W, row_normalize=False)
                mi = np.nan_to_num(mi_raw, nan=0.0)
                return AdapterCallResult(
                    output=MoransIOutput(morans_i=mi, s0=s0),
                    execution_kind="native",
                    impl_detail="sscm.linalg.morans_i(AnnData.X, W_graph) (native C11 Tile-Column slabbed Moran's I)",
                )
            N_m, G_m = bundle.n_obs, bundle.n_vars
            d = np.asarray(W.sum(axis=1), dtype=np.float64).reshape(-1)
            mu, var = a.X.mean_var(axis=0, correction=0)
            mu = np.asarray(mu, dtype=np.float64).reshape(-1)
            denom = np.maximum(np.asarray(var, dtype=np.float64).reshape(-1) * float(N_m), 0.0)
            dx = np.asarray(a.X.T @ d, dtype=np.float64).reshape(-1)
            if bundle.nnz <= 100_000_000:
                X_csr = a.X.tocsr()
                Y_csr = W @ X_csr
                xwx = np.asarray(Y_csr.multiply(X_csr).sum(axis=0), dtype=np.float64).reshape(-1)
                how_mi = "native mean_var + X.T @ d + fallback W @ X.tocsr() (no C11 sparse*sparse yet)"
            else:
                xwx = np.zeros(G_m, dtype=np.float64)
                c_step = 4_096
                for c0 in range(0, G_m, c_step):
                    c1 = min(G_m, c0 + c_step)
                    Xc = a[:, c0:c1].X.tocsr()
                    Yc = W @ Xc
                    xwx[c0:c1] = np.asarray(Yc.multiply(Xc).sum(axis=0), dtype=np.float64).reshape(-1)
                how_mi = "native mean_var + X.T @ d + 4k-col-blocked W @ X.tocsr() (no C11 sparse*sparse yet)"
            num = xwx - 2.0 * mu * dx + (mu * mu) * s0
            mi = np.where(
                (denom > 1e-18) & (s0 > 0.0),
                (float(N_m) / max(s0, 1e-300)) * (num / np.maximum(denom, 1e-300)),
                0.0,
            )
            return AdapterCallResult(
                output=MoransIOutput(morans_i=mi, s0=s0),
                execution_kind="non_native",
                impl_detail=how_mi,
            )

        if op_name == "linalg.overlapping_group_spgemm":
            a = self._ensure_adata()
            A_T = bundle.overlapping_nhood_matrix()
            x_raw_og: sscm.SSCMMatrix = a.layers["counts"]
            if bundle.n_obs / max(A_T.shape[0], 1) >= 10.0:
                P_og = np.asarray(x_raw_og.rmatmul_sparse(A_T, dense=True, dtype=np.float64))
                how_og = "AnnData.layers['counts'].rmatmul_sparse(A_T, dense=True) (native C11 left SpGEMM)"
            else:
                P_og = x_raw_og.rmatmul_sparse_csr(A_T, dtype=np.float64).toarray()
                how_og = "AnnData.layers['counts'].rmatmul_sparse_csr(A_T).toarray() (native C11 Gustavson left SpGEMM)"
            return AdapterCallResult(
                output=SpMMOutput(result=P_og, orientation="spgemm_left"),
                impl_detail=how_og,
                extra_metrics={"k_agg": int(A_T.shape[0]), "nhood_nnz": int(A_T.nnz)},
            )

        if op_name == "linalg.graph_minkowski_p3":
            from sscm.linalg import _tile_grouped_col_slabs

            a = self._ensure_adata()
            x_norm_mk: sscm.SSCMMatrix = a.X
            W_mk = bundle.spatial_graph(k=10)
            N_mk, G_mk = x_norm_mk.shape
            dt_mk = np.dtype("float32") if x_norm_mk.dtype == np.dtype("float32") else np.dtype("float64")
            w_sp_mk = W_mk.astype(dt_mk, copy=False)
            slabs_mk = _tile_grouped_col_slabs(x_norm_mk, 256)
            max_b_mk = max((len(sel) for _, sel in slabs_mk), default=1)
            slab_buf_mk = np.empty((N_mk, max_b_mk), dtype=dt_mk)
            scores_mk = np.zeros(G_mk, dtype=np.float64)
            for out_pos, sel_cols in slabs_mk:
                b_len = len(sel_cols)
                view_buf = slab_buf_mk if b_len == max_b_mk else np.empty((N_mk, b_len), dtype=dt_mk)
                x_norm_mk[:, sel_cols].toarray(out=view_buf)
                wx_mk = w_sp_mk @ view_buf
                np.subtract(view_buf, wx_mk, out=wx_mk)
                np.abs(wx_mk, out=wx_mk)
                np.multiply(wx_mk, wx_mk, out=view_buf)
                np.multiply(view_buf, wx_mk, out=view_buf)
                scores_mk[out_pos] = np.cbrt(view_buf.sum(axis=0, dtype=np.float64))
            return AdapterCallResult(
                output=GraphMinkowskiOutput(scores=scores_mk, p=3.0),
                impl_detail="Tile-Column L3 slabbed (width<=256) |X_norm - W_graph @ X_norm|^3^(1/3)",
                extra_metrics={
                    "n_slabs": len(slabs_mk),
                    "slab_working_mb": float(slab_buf_mk.nbytes * 2) / (1024.0 * 1024.0),
                },
            )

        if op_name == "linalg.pca_wide_150":
            a = self._ensure_adata()
            wide_cols = bundle.wide_var_indices(10_000)
            x_wide: sscm.SSCMMatrix = a[:, wide_cols].X
            k_pca = min(150, x_wide.shape[0] - 1, x_wide.shape[1] - 1)
            res_pca = sscm.pca(
                x_wide,
                n_components=k_pca,
                zero_center=True,
                svd_solver="randomized",
                n_oversamples=15,
                n_iter=4,
                random_state=0,
                dtype=np.float64,
            )
            return AdapterCallResult(
                output=PCAOutput(
                    scores=np.asarray(res_pca.X_pca),
                    components=np.asarray(res_pca.components),
                    variance=np.asarray(res_pca.variance),
                    singular_values=np.asarray(res_pca.singular_values),
                    gram_dtype_used="randomized_f64",
                ),
                impl_detail=f"sscm.pca(randomized SVD, k={k_pca}, ncols={k_pca + 15}, {len(wide_cols)} cols)",
            )

        if op_name == "linalg.pca_hvg_50":
            a = self._ensure_adata()
            x_hvg: sscm.SSCMMatrix = a[:, bundle.hvg_indices].X
            k_pca = min(50, x_hvg.shape[0] - 1, x_hvg.shape[1] - 1)
            gram_dt = pca_gram_dtype if pca_gram_dtype in ("float32", "float64", "auto") else "float64"
            res_pca = sscm.pca(
                x_hvg,
                n_components=k_pca,
                zero_center=True,
                svd_solver="covariance_eigh",
                gram_dtype=gram_dt,  # type: ignore[arg-type]
                dtype=np.float64 if gram_dt == "float64" else np.float32,
            )
            eff_dt = ("float32" if x_hvg.dtype == np.float32 else "float64") if gram_dt == "auto" else gram_dt
            return AdapterCallResult(
                output=PCAOutput(
                    scores=np.asarray(res_pca.X_pca),
                    components=np.asarray(res_pca.components),
                    variance=np.asarray(res_pca.variance),
                    singular_values=np.asarray(res_pca.singular_values),
                    gram_dtype_used=eff_dt,
                ),
                impl_detail=f"sscm.pca(covariance_eigh, gram_dtype={eff_dt})",
            )

        # ---- transforms.* ----
        if op_name.startswith("transforms."):
            tstats = bundle.transform_stats()

            if op_name == "transforms.raw_spmm_64":
                a = self._ensure_adata()
                y = np.asarray(a.layers["counts"].astype(np.float32) @ bundle.W_all_64)
                return AdapterCallResult(
                    output=SpMMOutput(result=y, orientation="right"),
                    impl_detail="AnnData.layers['counts'].astype(float32) @ W_64 (SSCM_EVAL_RAW)",
                )

            if op_name in ("transforms.tfidf_spmm_64", "transforms.tfidf_pca_50", "transforms.tfidf_lsi_wide_50"):
                a = self._ensure_adata()
                inv_rs = np.where(bundle.size_factors > 0.0, 1e4 / bundle.size_factors, 1.0)[:, None]
                idf_row = tstats["idf"][None, :]
                x_tfidf = np.log1p((a.layers["counts"].astype(np.float64) * inv_rs) * idf_row).astype(np.float32)
                if op_name == "transforms.tfidf_spmm_64":
                    y = np.asarray(x_tfidf @ bundle.W_all_64)
                    return AdapterCallResult(
                        output=SpMMOutput(result=y, orientation="right"),
                        impl_detail="log1p((counts / row_sum) * idf * 1e4) @ W_64 (0-byte lazy SSCM_EVAL_INLINE)",
                        extra_metrics={"tfidf_extra_bytes": 0, "tfidf_materialize_s": 0.0},
                    )
                if op_name == "transforms.tfidf_lsi_wide_50":
                    wide_cols = bundle.wide_var_indices(25_000)
                    x_wide = x_tfidf[:, wide_cols]
                    k_lsi = min(50, x_wide.shape[0] - 1, x_wide.shape[1] - 1)
                    res_lsi = sscm.pca(
                        x_wide,
                        n_components=k_lsi,
                        zero_center=True,
                        svd_solver="randomized",
                        n_oversamples=15,
                        n_iter=5,
                        random_state=0,
                        dtype=np.float64,
                    )
                    return AdapterCallResult(
                        output=PCAOutput(
                            scores=np.asarray(res_lsi.X_pca),
                            components=np.asarray(res_lsi.components),
                            variance=np.asarray(res_lsi.variance),
                            singular_values=np.asarray(res_lsi.singular_values),
                            gram_dtype_used="randomized_f64",
                        ),
                        impl_detail=f"sscm.pca(lazy TF-IDF wide {len(wide_cols)} cols, randomized SVD n_iter=5)",
                        extra_metrics={"tfidf_extra_bytes": 0, "tfidf_materialize_s": 0.0},
                    )
                x_hvg = x_tfidf[:, bundle.hvg_indices]
                k_pca = min(50, x_hvg.shape[0] - 1, x_hvg.shape[1] - 1)
                gram_dt = pca_gram_dtype if pca_gram_dtype in ("float32", "float64", "auto") else "float64"
                res_pca = sscm.pca(
                    x_hvg,
                    n_components=k_pca,
                    zero_center=True,
                    svd_solver="covariance_eigh",
                    gram_dtype=gram_dt,  # type: ignore[arg-type]
                    dtype=np.float64 if gram_dt == "float64" else np.float32,
                )
                eff_dt = ("float32" if x_hvg.dtype == np.float32 else "float64") if gram_dt == "auto" else gram_dt
                return AdapterCallResult(
                    output=PCAOutput(
                        scores=np.asarray(res_pca.X_pca),
                        components=np.asarray(res_pca.components),
                        variance=np.asarray(res_pca.variance),
                        singular_values=np.asarray(res_pca.singular_values),
                        gram_dtype_used=eff_dt,
                    ),
                    impl_detail=f"sscm.pca(lazy TF-IDF, covariance_eigh, gram_dtype={eff_dt})",
                    extra_metrics={"tfidf_extra_bytes": 0, "tfidf_materialize_s": 0.0},
                )

            if op_name in ("transforms.clr_cell_spmm_64", "transforms.clr_feature_spmm_64"):
                a = self._ensure_adata()
                if op_name == "transforms.clr_cell_spmm_64":
                    x_clr = np.log1p(a.layers["counts"].astype(np.float64) * tstats["clr_inv_g_row64"][:, None]).astype(
                        np.float32
                    )
                    how_clr = "log1p(counts * inv_g_row) @ W_64 (0-byte lazy TIER_FAST_LUT16)"
                else:
                    x_clr = np.log1p(a.layers["counts"].astype(np.float64) * tstats["clr_inv_g_col64"][None, :]).astype(
                        np.float32
                    )
                    how_clr = "log1p(counts * inv_g_col) @ W_64 (0-byte lazy TIER_INLINE)"
                y = np.asarray(x_clr @ bundle.W_all_64)
                return AdapterCallResult(
                    output=SpMMOutput(result=y, orientation="right"),
                    impl_detail=how_clr,
                    extra_metrics={"clr_extra_bytes": 0, "clr_materialize_s": 0.0},
                )

            if op_name == "transforms.control_subtract_pert_means":
                a = self._ensure_adata()
                labels_g = params["labels"]
                n_groups_g = int(params["n_groups"])
                x_centered = a.X - tstats["mu_ctrl64"][None, :]
                mean_g, var_g, n_cells = x_centered.group_mean_var(labels_g, n_groups_g, correction=0)
                mean_g = np.nan_to_num(mean_g, nan=0.0)
                var_g = np.maximum(np.nan_to_num(var_g, nan=0.0), 0.0)
                return AdapterCallResult(
                    output=GroupedStatsOutput(
                        n_cells=n_cells, mode="norm_mean_var", nnz=None, mean=mean_g, var=var_g
                    ),
                    impl_detail="(AnnData.X - mu_ntc).group_mean_var (0-byte lazy LowRankOffset, 1 C11 pass)",
                    extra_metrics={"transform_extra_bytes": 0},
                )

            if op_name == "transforms.control_subtract_spmm_64":
                a = self._ensure_adata()
                x_centered = (a.X - tstats["mu_ctrl64"][None, :]).astype(np.float32)
                y = np.asarray(x_centered @ bundle.W_all_64)
                return AdapterCallResult(
                    output=SpMMOutput(result=y, orientation="right"),
                    impl_detail="(AnnData.X - mu_ctrl) @ W_64 (0-byte lazy LowRankOffset)",
                    extra_metrics={"transform_extra_bytes": 0},
                )

            if op_name == "transforms.zscore_spmm_64":
                a = self._ensure_adata()
                x_z = ((a.X - tstats["mu_g64"][None, :]) / tstats["std_g64"][None, :]).astype(np.float32)
                y = np.asarray(x_z @ bundle.W_all_64)
                return AdapterCallResult(
                    output=SpMMOutput(result=y, orientation="right"),
                    impl_detail="((AnnData.X - mu_g) / std_g) @ W_64 (0-byte lazy c_post + LowRankOffset)",
                    extra_metrics={"transform_extra_bytes": 0},
                )

            if op_name in ("transforms.control_subtract_batch_hvg", "transforms.zscore_batch_hvg"):
                batch_rows_t: list[np.ndarray] = params["batches"]
                hvg = bundle.hvg_indices
                is_z = op_name == "transforms.zscore_batch_hvg"
                mu_hvg = (tstats["mu_g64"] if is_z else tstats["mu_ctrl64"])[hvg][None, :]
                std_hvg = tstats["std_g64"][hvg][None, :] if is_z else None

                x_warm: sscm.SSCMMatrix | None = None
                if not self._cold_mode_active:
                    a = self._ensure_adata()
                    base_hvg = a[:, hvg].X - mu_hvg
                    if std_hvg is not None:
                        base_hvg = base_hvg / std_hvg
                    x_warm = base_hvg.astype(np.float32)

                sums_t: list[float] = []
                sample_dense: np.ndarray | None = None
                t0 = time.perf_counter()
                partial = False
                for bi, br in enumerate(batch_rows_t):
                    if self._cold_mode_active:
                        assert self.container_path is not None
                        sub_x = sscm.read_rows(self.container_path, br, elem_path="X")[:, hvg] - mu_hvg
                        if std_hvg is not None:
                            sub_x = sub_x / std_hvg
                        dense_b = sub_x.astype(np.float32).toarray()
                    else:
                        assert x_warm is not None
                        dense_b = x_warm[br].toarray()
                    sums_t.append(float(dense_b.sum(dtype=np.float64)))
                    if bi == 0:
                        sample_dense = dense_b
                    if deadline_s is not None and (time.perf_counter() - t0) > deadline_s:
                        partial = True
                        break
                consumer_s = time.perf_counter() - t0

                prod_s_t: float | None = None
                if not self._cold_mode_active and not partial and x_warm is not None:
                    tp0 = time.perf_counter()
                    for br in batch_rows_t:
                        _ = x_warm[br].toarray()
                    prod_s_t = time.perf_counter() - tp0

                return AdapterCallResult(
                    output=BatchStreamOutput(
                        batch_rows=batch_rows_t[: len(sums_t)],
                        batch_sums=np.array(sums_t, dtype=np.float64),
                        sample_batch_idx=0,
                        sample_batch_csr=None,
                        sample_batch_dense=sample_dense,
                        completed_batches=len(sums_t),
                        total_batches=len(batch_rows_t),
                        partial=partial,
                        producer_time_s=prod_s_t,
                    ),
                    impl_detail=(
                        f"sscm.read_rows({self.container_ext}) + lazy offset .toarray()"
                        if self._cold_mode_active
                        else "lazy 0-byte offset AnnData[:, hvg][batch].toarray() (fused C11 shifted decode)"
                    ),
                    override_elapsed_s=consumer_s,
                    extra_metrics={"transform_extra_bytes": 0},
                )

        # ---- de.* ----
        if op_name.startswith("de.wilcoxon_"):
            a = self._ensure_adata()
            labels_w: np.ndarray = params["labels"]
            n_groups_w = int(params["n_groups"])
            ref_w = int(params["ref_group"])
            if op_name == "de.wilcoxon_pert_vs_rest":
                keep_m = (labels_w >= 0) & (labels_w != bundle.control_group)
                x_sub: sscm.SSCMMatrix = a[keep_m].X
                z_w = x_sub.wilcoxon(labels_w[keep_m], n_groups_w, ref_group=-1, tie_correct=True, rank_dtype="float64")
                z_w[bundle.control_group] = 0.0
            else:
                valid_m = labels_w >= 0
                x_sub = a[valid_m].X if not np.all(valid_m) else a.X
                gid_use = labels_w[valid_m] if not np.all(valid_m) else labels_w
                z_w = x_sub.wilcoxon(gid_use, n_groups_w, ref_group=ref_w, tie_correct=True, rank_dtype="float64")
            return AdapterCallResult(
                output=WilcoxonOutput(z_scores=z_w, u_stat=None, rank_precision="float64"),
                impl_detail="AnnData.X.wilcoxon (native bounded-RAM C11 parallel tie-corrected kernel)",
            )

        if op_name == "de.combinatorial_bitmask_2gene":
            from ..de_kernels import eval_comet_2gene_bitmasks, pack_bool_cols_u64, pack_bool_vec_u64

            a = self._ensure_adata()
            cand_m = bundle.comet_candidate_indices(256)
            y_bool = bundle.cluster == 0
            if not np.any(y_bool) and bundle.n_obs > 0:
                y_bool = bundle.cluster == int(bundle.cluster[0])
            x_raw_cm: sscm.SSCMMatrix = a.layers["counts"]
            bool_nm = (x_raw_cm[:, cand_m] > 0).toarray()
            masks_u64 = pack_bool_cols_u64(bool_nm)
            c_mask_u64 = pack_bool_vec_u64(y_bool)
            tp_pp, pos_pp, min_z = eval_comet_2gene_bitmasks(masks_u64, c_mask_u64, bundle.n_obs, int(y_bool.sum()))
            return AdapterCallResult(
                output=Combinatorial2GeneOutput(cand_cols=cand_m, tp_pp=tp_pp, pos_pp=pos_pp, min_z=min_z),
                impl_detail="1-pass Tile-Column (X_raw[:, cand_M] > 0) -> uint64[M, ceil(N/64)] AND + popcount (4 gates)",
            )

        if op_name == "de.sparse_hist_split_256":
            from ..de_kernels import build_sscm_hist_256

            a = self._ensure_adata()
            hvg_hs = bundle.hvg_indices
            y_pos_hs = bundle.cluster == 0
            if not np.any(y_pos_hs) and bundle.n_obs > 0:
                y_pos_hs = bundle.cluster == int(bundle.cluster[0])
            hist_cnt, hist_pos, gain = build_sscm_hist_256(a[:, hvg_hs].X, y_pos_hs)
            return AdapterCallResult(
                output=SparseHistSplitOutput(cols=hvg_hs, gini_gain=gain, hist_cnt=hist_cnt, hist_pos=hist_pos),
                impl_detail="L3-chunked C11 M.to_csr_fill nonzero 256-bin histogram + O(1) zero-bin subtraction",
            )

        if op_name == "de.hurdle_mast_ols":
            from ..de_kernels import build_mast_vech, solve_mast_ols_from_packed

            a = self._ensure_adata()
            hvg_hm = bundle.hvg_indices
            Z_hm = bundle.mast_design_matrix()
            U_vech, tri_i, tri_j = build_mast_vech(Z_hm)
            x_hvg_raw: sscm.SSCMMatrix = a[:, hvg_hm].layers["counts"]
            x_hvg_norm: sscm.SSCMMatrix = a[:, hvg_hm].X.astype(np.float64)
            G_packed = np.asarray((x_hvg_raw > 0).astype(np.float64).T @ U_vech, dtype=np.float64)
            B_rhs = np.asarray(x_hvg_norm.T @ Z_hm, dtype=np.float64)
            score_p1, beta_p2 = solve_mast_ols_from_packed(G_packed, B_rhs, tri_i, tri_j)
            return AdapterCallResult(
                output=HurdleMASTOutput(cols=hvg_hm, score_part1=score_p1, beta_part2=beta_p2),
                impl_detail="(X_hvg_raw > 0).T @ vech(ZZ^T) + X_hvg_norm.T @ Z + batched 5x5 solve",
            )

        if op_name == "de.nb_irls_weighted_step":
            from ..de_kernels import nb_irls_sscm_lut64

            a = self._ensure_adata()
            cols_nb, Z_nb, s_off, Beta0, alpha0 = bundle.nb_irls_inputs(512)
            x_sub_nb: sscm.SSCMMatrix = a[:, cols_nb].layers["counts"]
            beta_grad, theta_score = nb_irls_sscm_lut64(x_sub_nb, Z_nb, s_off, Beta0, alpha0)
            return AdapterCallResult(
                output=NBIRLSOutput(cols=cols_nb, beta_grad=beta_grad, theta_score=theta_score),
                impl_detail="4k-row L3-blocked zero/nonzero split + <64 integer recurrence LUT for digamma(y+theta)-digamma(theta)",
            )

        # ---- feature_read.* & diagnostic.all_features_blocks_256 ----
        if op_name.startswith("feature_read."):
            if self._cold_mode_active and self.container_path is not None:
                a = self._read_adata(self.container_path)
            else:
                a = self._ensure_adata()
            cols_f: np.ndarray = params["cols"]
            if op_name == "feature_read.markers_64_sparse_raw":
                sub_csc = a[:, cols_f].layers["counts"].tocsc()
                return AdapterCallResult(
                    output=FeatureReadOutput(cols=cols_f, mode="raw", sparse_csc=sub_csc),
                    impl_detail="AnnData[:, cols].layers['counts'].tocsc()",
                )
            dense_f = a[:, cols_f].X.toarray().astype(np.float32, copy=False)
            return AdapterCallResult(
                output=FeatureReadOutput(cols=cols_f, mode="norm", dense=dense_f),
                impl_detail="AnnData[:, cols].X.toarray() (tile-skipping column decode)",
            )

        if op_name == "diagnostic.all_features_blocks_256":
            if self._cold_mode_active and self.container_path is not None:
                a = self._read_adata(self.container_path)
            else:
                a = self._ensure_adata()
            G = bundle.n_vars
            total_b = (G + 255) // 256
            b_sums: list[float] = []
            samp_csc: sp.csc_matrix | None = None
            samp_cols: np.ndarray | None = None
            t0 = time.perf_counter()
            partial = False
            for bi, c0 in enumerate(range(0, G, 256)):
                cols_b = np.arange(c0, min(G, c0 + 256), dtype=np.int64)
                csc_b = a[:, cols_b].X.tocsc()
                b_sums.append(float(csc_b.data.sum(dtype=np.float64)))
                if bi == 0:
                    samp_csc = csc_b
                    samp_cols = cols_b
                if deadline_s is not None and (time.perf_counter() - t0) > deadline_s:
                    partial = True
                    break
            return AdapterCallResult(
                output=FeatureBlocksOutput(
                    block_sums=np.array(b_sums, dtype=np.float64),
                    completed_blocks=len(b_sums),
                    total_blocks=total_b,
                    partial=partial,
                    sample_block_idx=0,
                    sample_block_csc=samp_csc,
                    sample_block_cols=samp_cols,
                ),
                impl_detail="AnnData[:, c0:c1].X.tocsc()",
            )

        raise UnsupportedOperationError(f"{self.name} does not support {op_name!r}")


class SSCMH5ADAdapter(_SSCMContainerBase):
    name = "sscm-h5ad"
    container_ext = "h5ad"


class SSCMZarrAdapter(_SSCMContainerBase):
    name = "sscm-zarr"
    container_ext = "zarr"
