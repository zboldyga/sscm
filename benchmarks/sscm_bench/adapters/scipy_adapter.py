"""`AnnData`-first SciPy / Scanpy / `fast-array-utils` / `illico` adapters (`csr-*` & `csc-*`).

Implements all 7 uncompressed baseline systems:
  - `csr-mem`: In-memory `AnnData` (`sp.csr_matrix`)
  - `csr-gather`: Companion baseline on `batch.*` & `subset.*` using compiled C11 pthread CSR row gather
  - `csr-h5ad`: Uncompressed `.h5ad` CSR (`ad.read_h5ad` + `backed="r"` partial slicing)
  - `csr-zarr`: Uncompressed `.zarr` CSR (`ad.read_zarr` + `ad.io.sparse_dataset` partial slicing)
  - `csc-mem`: In-memory `AnnData` (`sp.csc_matrix`, two-pass pre-allocated CSR-chunk -> CSC ingest)
  - `csc-h5ad`: Uncompressed `.h5ad` CSC (`ad.read_h5ad` + `backed="r"` partial slicing)
  - `csc-zarr`: Uncompressed `.zarr` CSC (`ad.read_zarr` + `ad.io.sparse_dataset` partial slicing)
"""

from __future__ import annotations

import os
import time
from collections.abc import Iterable
from pathlib import Path
from typing import Any, Literal

from .. import _select_safe_numba_layer

if os.environ.get("NUMBA_THREADING_LAYER") in (None, "", "default", "omp"):
    os.environ["NUMBA_THREADING_LAYER"] = _select_safe_numba_layer()

import anndata as ad
import h5py
import numpy as np
import pandas as pd
import scanpy as sc
import scipy.linalg
import scipy.sparse as sp
import zarr

from ..csr_gather import build_col_map, gather_csr_rows
from ..data import DatasetBundle, ShardSpec
from ..entropy import fsync_tree, path_total_bytes, write_anndata_zarr_controlled
from ..measure import total_rss_mb
from .base import (
    AdapterCallResult,
    BatchStreamOutput,
    Combinatorial2GeneOutput,
    CurationOutput,
    ExecutionKind,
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

PIECE_NNZ = 1 << 26
BIG_NNZ = (1 << 31) - 1


def _has_pkg(mod_name: str) -> bool:
    try:
        __import__(mod_name)
        return True
    except ImportError:
        return False


_NUMBA_WARMED = False


def _warm_numba_kernels_once() -> None:
    """Pre-compile Scanpy / `fast-array-utils` Numba kernels once outside `SIGALRM` watchdogs."""
    global _NUMBA_WARMED
    if _NUMBA_WARMED:
        return
    _NUMBA_WARMED = True
    x_i32 = sp.csr_matrix(
        (np.array([1, 2, 3, 4], dtype=np.int32), np.array([0, 2, 1, 3], dtype=np.int32), np.array([0, 1, 2, 3, 4], dtype=np.int32)),
        shape=(4, 4),
    )
    var_df = pd.DataFrame({"mt": [True, False, False, False]}, index=["g0", "g1", "g2", "g3"])
    obs_df = pd.DataFrame(index=["c0", "c1", "c2", "c3"])
    ad_i32 = ad.AnnData(X=x_i32, obs=obs_df, var=var_df)
    for attempt in range(2):
        try:
            sc.pp.calculate_qc_metrics(ad_i32, qc_vars=["mt"], percent_top=None, log1p=False, inplace=False)
            sc.pp.calculate_qc_metrics(ad.AnnData(X=x_i32.tocsc(), obs=obs_df, var=var_df), qc_vars=["mt"], percent_top=None, log1p=False, inplace=False)
            if _has_pkg("fast_array_utils"):
                from fast_array_utils import stats as fau_stats

                for dt in (np.int32, np.float32, np.float64):
                    m_csr = x_i32.astype(dt)
                    fau_stats.mean_var(m_csr, axis=0, correction=0)
                    fau_stats.mean_var(m_csr.tocsc(), axis=0, correction=0)
            break
        except ValueError:
            if attempt == 0 and _has_pkg("numba"):
                import numba

                os.environ["NUMBA_THREADING_LAYER"] = "workqueue"
                numba.config.THREADING_LAYER = "workqueue"
                continue
            break
        except Exception:
            break


def _major_pieces(indptr: np.ndarray, piece: int = PIECE_NNZ) -> list[tuple[int, int]]:
    n = len(indptr) - 1
    out: list[tuple[int, int]] = []
    a = 0
    while a < n:
        b = int(np.searchsorted(indptr, int(indptr[a]) + piece, side="right")) - 1
        b = min(n, max(b, a + 1))
        out.append((a, b))
        a = b
    return out


def csr_chunks_to_csr_preallocated(
    chunks_iter: Iterable[sp.csr_matrix],
    n_rows: int,
    n_cols: int,
    *,
    total_nnz_hint: int | None = None,
) -> sp.csr_matrix:
    """Assemble 10,000-row CSR chunks into a single pre-allocated `sp.csr_matrix` without `sp.vstack` copies."""
    if total_nnz_hint is None:
        chunks_seq: Iterable[sp.csr_matrix] = list(chunks_iter)
        nnz = sum(int(c.nnz) for c in chunks_seq)
    else:
        chunks_seq = chunks_iter
        nnz = int(total_nnz_hint)
    ip_dt = np.int32 if nnz <= BIG_NNZ else np.int64
    idx_dt = np.int32 if (nnz <= BIG_NNZ and n_cols <= BIG_NNZ) else np.int64
    indptr = np.empty(n_rows + 1, dtype=ip_dt)
    indptr[0] = 0
    indices = np.empty(nnz, dtype=idx_dt)
    data = np.empty(nnz, dtype=np.int32)

    r_pos = 0
    v_pos = 0
    for ch in chunks_seq:
        nr = ch.shape[0]
        cnnz = int(ch.nnz)
        indptr[r_pos + 1 : r_pos + nr + 1] = ch.indptr[1 : nr + 1].astype(ip_dt) + v_pos
        if cnnz > 0:
            indices[v_pos : v_pos + cnnz] = ch.indices[:cnnz]
            data[v_pos : v_pos + cnnz] = ch.data[:cnnz]
        r_pos += nr
        v_pos += cnnz
    return sp.csr_matrix((data, indices, indptr), shape=(n_rows, n_cols), copy=False)


def csr_chunks_to_csc_preallocated(
    chunks_by_factory,
    n_rows: int,
    n_cols: int,
) -> sp.csc_matrix:
    """Two-pass pre-allocated CSR-chunks -> CSC builder avoiding `sp.vstack().tocsc()` 2x OOM."""
    col_counts = np.zeros(n_cols, dtype=np.int64)
    for ch in chunks_by_factory():
        if ch.nnz > 0:
            col_counts += np.bincount(ch.indices, minlength=n_cols)

    total_nnz = int(col_counts.sum())
    ip_dt = np.int32 if total_nnz <= BIG_NNZ else np.int64
    idx_dt = np.int32 if (total_nnz <= BIG_NNZ and n_rows <= BIG_NNZ) else np.int64

    indptr = np.empty(n_cols + 1, dtype=ip_dt)
    indptr[0] = 0
    np.cumsum(col_counts, dtype=ip_dt, out=indptr[1:])
    indices = np.empty(total_nnz, dtype=idx_dt)
    data = np.empty(total_nnz, dtype=np.int32)

    write_head = indptr[:-1].astype(np.int64).copy()
    r0 = 0
    for ch in chunks_by_factory():
        nr = ch.shape[0]
        cnnz = int(ch.nnz)
        if cnnz > 0:
            row_ids = np.repeat(np.arange(r0, r0 + nr, dtype=idx_dt), np.diff(ch.indptr))
            order = np.argsort(ch.indices[:cnnz], kind="mergesort")
            cols_s = ch.indices[:cnnz][order]
            rows_s = row_ids[order]
            vals_s = ch.data[:cnnz][order]
            u_cols, starts, cnts = np.unique(cols_s, return_index=True, return_counts=True)
            for uc, st_i, cnt_i in zip(u_cols, starts, cnts, strict=True):
                c_int = int(uc)
                dst_p = int(write_head[c_int])
                indices[dst_p : dst_p + int(cnt_i)] = rows_s[int(st_i) : int(st_i) + int(cnt_i)]
                data[dst_p : dst_p + int(cnt_i)] = vals_s[int(st_i) : int(st_i) + int(cnt_i)]
                write_head[c_int] = dst_p + int(cnt_i)
        r0 += nr

    csc = sp.csc_matrix((data, indices, indptr), shape=(n_rows, n_cols), copy=False)
    csc.has_sorted_indices = True
    return csc


def normalize_sparse_bounded_pieces(mat: sp.csr_matrix | sp.csc_matrix, *, piece: int = PIECE_NNZ) -> sp.csr_matrix | sp.csc_matrix:
    """Compute Scanpy `normalize_total(1e4)` + `log1p` (`float32`) in bounded `2^26`-nnz pieces."""
    N, G = mat.shape
    nnz = int(mat.nnz)
    out_data = np.empty(nnz, dtype=np.float32)

    if sp.isspmatrix_csr(mat):
        for r0, r1 in _major_pieces(mat.indptr, piece):
            p0, p1 = int(mat.indptr[r0]), int(mat.indptr[r1])
            if p1 == p0:
                continue
            sub_ip = mat.indptr[r0 : r1 + 1] - p0
            row_tot = np.add.reduceat(mat.data[p0:p1].astype(np.float64), sub_ip[:-1])
            # `add.reduceat` on empty trailing segments needs masking when row_nnz == 0
            row_nnz = np.diff(sub_ip)
            row_tot = np.where(row_nnz > 0, row_tot, 0.0)
            sf = np.where(row_tot > 0.0, (row_tot.astype(np.float32) / np.float32(1e4)), np.float32(1.0))
            r_local = np.repeat(np.arange(r1 - r0, dtype=np.int64), row_nnz)
            d32 = mat.data[p0:p1].astype(np.float32) / sf[r_local]
            np.log1p(d32, out=out_data[p0:p1])
        return sp.csr_matrix((out_data, mat.indices.copy(), mat.indptr.copy()), shape=(N, G), copy=False)

    # CSC two-pass bounded normalization
    row_tot = np.zeros(N, dtype=np.float64)
    for c0, c1 in _major_pieces(mat.indptr, piece):
        p0, p1 = int(mat.indptr[c0]), int(mat.indptr[c1])
        if p1 > p0:
            row_tot += np.bincount(mat.indices[p0:p1], weights=mat.data[p0:p1].astype(np.float64), minlength=N)
    sf = np.where(row_tot > 0.0, (row_tot.astype(np.float32) / np.float32(1e4)), np.float32(1.0))
    for c0, c1 in _major_pieces(mat.indptr, piece):
        p0, p1 = int(mat.indptr[c0]), int(mat.indptr[c1])
        if p1 > p0:
            d32 = mat.data[p0:p1].astype(np.float32) / sf[mat.indices[p0:p1]]
            np.log1p(d32, out=out_data[p0:p1])
    csc_out = sp.csc_matrix((out_data, mat.indices.copy(), mat.indptr.copy()), shape=(N, G), copy=False)
    csc_out.has_sorted_indices = True
    return csc_out


def tfidf_sparse_bounded_pieces(
    mat: sp.csr_matrix | sp.csc_matrix,
    size_factors: np.ndarray,
    idf_g: np.ndarray,
    *,
    piece: int = PIECE_NNZ,
) -> sp.csr_matrix | sp.csc_matrix:
    """Compute scATAC-seq `log1p((X / row_sum) * idf_g * 1e4)` (`float32`) in bounded `2^26`-nnz pieces."""
    N, G = mat.shape
    nnz = int(mat.nnz)
    out_data = np.empty(nnz, dtype=np.float32)
    totals = np.asarray(size_factors, dtype=np.float64)
    inv_rs = np.where(totals > 0.0, 1e4 / totals, 1.0)
    idf_arr = np.asarray(idf_g, dtype=np.float64)

    if sp.isspmatrix_csr(mat):
        for r0, r1 in _major_pieces(mat.indptr, piece):
            p0, p1 = int(mat.indptr[r0]), int(mat.indptr[r1])
            if p1 == p0:
                continue
            sub_ip = mat.indptr[r0 : r1 + 1] - p0
            r_local = np.repeat(np.arange(r0, r1, dtype=np.int64), np.diff(sub_ip))
            cols_p = mat.indices[p0:p1]
            v64 = np.log1p((mat.data[p0:p1].astype(np.float64) * inv_rs[r_local]) * idf_arr[cols_p])
            out_data[p0:p1] = v64.astype(np.float32)
        csr_out = sp.csr_matrix((out_data, mat.indices.copy(), mat.indptr.copy()), shape=(N, G), copy=False)
        csr_out.has_sorted_indices = True
        return csr_out

    for c0, c1 in _major_pieces(mat.indptr, piece):
        p0, p1 = int(mat.indptr[c0]), int(mat.indptr[c1])
        if p1 == p0:
            continue
        sub_ip = mat.indptr[c0 : c1 + 1] - p0
        c_local = np.repeat(np.arange(c0, c1, dtype=np.int64), np.diff(sub_ip))
        rows_p = mat.indices[p0:p1]
        v64 = np.log1p((mat.data[p0:p1].astype(np.float64) * inv_rs[rows_p]) * idf_arr[c_local])
        out_data[p0:p1] = v64.astype(np.float32)
    csc_out = sp.csc_matrix((out_data, mat.indices.copy(), mat.indptr.copy()), shape=(N, G), copy=False)
    csc_out.has_sorted_indices = True
    return csc_out


def clr_sparse_bounded_pieces(
    mat: sp.csr_matrix | sp.csc_matrix,
    inv_g: np.ndarray,
    *,
    axis: int,
    piece: int = PIECE_NNZ,
) -> sp.csr_matrix | sp.csc_matrix:
    """Compute Seurat/muon CLR `log1p(X * inv_g)` (`float32`) in bounded `2^26`-nnz pieces (`axis=1` per-cell, `axis=0` per-feature)."""
    N, G = mat.shape
    nnz = int(mat.nnz)
    out_data = np.empty(nnz, dtype=np.float32)
    inv_arr = np.asarray(inv_g, dtype=np.float64)

    if sp.isspmatrix_csr(mat):
        for r0, r1 in _major_pieces(mat.indptr, piece):
            p0, p1 = int(mat.indptr[r0]), int(mat.indptr[r1])
            if p1 == p0:
                continue
            if axis == 1:
                sub_ip = mat.indptr[r0 : r1 + 1] - p0
                r_local = np.repeat(np.arange(r0, r1, dtype=np.int64), np.diff(sub_ip))
                v64 = np.log1p(mat.data[p0:p1].astype(np.float64) * inv_arr[r_local])
            else:
                v64 = np.log1p(mat.data[p0:p1].astype(np.float64) * inv_arr[mat.indices[p0:p1]])
            out_data[p0:p1] = v64.astype(np.float32)
        csr_out = sp.csr_matrix((out_data, mat.indices.copy(), mat.indptr.copy()), shape=(N, G), copy=False)
        csr_out.has_sorted_indices = True
        return csr_out

    for c0, c1 in _major_pieces(mat.indptr, piece):
        p0, p1 = int(mat.indptr[c0]), int(mat.indptr[c1])
        if p1 == p0:
            continue
        if axis == 1:
            v64 = np.log1p(mat.data[p0:p1].astype(np.float64) * inv_arr[mat.indices[p0:p1]])
        else:
            sub_ip = mat.indptr[c0 : c1 + 1] - p0
            c_local = np.repeat(np.arange(c0, c1, dtype=np.int64), np.diff(sub_ip))
            v64 = np.log1p(mat.data[p0:p1].astype(np.float64) * inv_arr[c_local])
        out_data[p0:p1] = v64.astype(np.float32)
    csc_out = sp.csc_matrix((out_data, mat.indices.copy(), mat.indptr.copy()), shape=(N, G), copy=False)
    csc_out.has_sorted_indices = True
    return csc_out


# ---------------------------------------------------------------------------
# Shared Scanpy / AnnData Compute Mixin
# ---------------------------------------------------------------------------


class _SciPyAnnDataBase(SystemAdapter):
    holds_materialized_norm32 = True
    sparse_fmt: Literal["csr", "csc"] = "csr"
    storage_backend: Literal["mem", "h5ad", "zarr"] = "mem"
    gather_only: bool = False

    def __init__(self) -> None:
        super().__init__()
        self.adata_raw: ad.AnnData | None = None
        self.adata_norm: ad.AnnData | None = None
        self.adata_tfidf: ad.AnnData | None = None
        self.adata_clr_cell: ad.AnnData | None = None
        self.adata_clr_feat: ad.AnnData | None = None
        self.adata_raw_mod2: ad.AnnData | None = None
        self.adata_norm_mod2: ad.AnnData | None = None
        self._tfidf_materialize_s: float = 0.0
        self._tfidf_extra_bytes: int = 0
        self._clr_cell_materialize_s: float = 0.0
        self._clr_cell_extra_bytes: int = 0
        self._clr_feat_materialize_s: float = 0.0
        self._clr_feat_extra_bytes: int = 0
        self._backed_raw_h5: ad.AnnData | None = None
        self._backed_norm_h5: ad.AnnData | None = None
        self._backed_norm_mod2_h5: ad.AnnData | None = None
        self._zarr_raw_grp: Any = None
        self._zarr_norm_grp: Any = None
        self._zarr_norm_mod2_grp: Any = None
        self._cold_mode_active: bool = False
        self._is_large_scale: bool = False

    def set_threads(self, nthreads: int) -> None:
        super().set_threads(nthreads)
        if _has_pkg("numba"):
            import numba

            try:
                if os.environ.get("NUMBA_THREADING_LAYER") in ("tbb", "workqueue"):
                    numba.config.THREADING_LAYER = os.environ["NUMBA_THREADING_LAYER"]
                numba.set_num_threads(self.threads)
            except Exception:
                pass
        if _has_pkg("threadpoolctl"):
            from threadpoolctl import threadpool_limits

            self._blas_lim = threadpool_limits(limits=self.threads)
        _warm_numba_kernels_once()

    def _raw_container_path(self, store_dir: Path) -> Path:
        if self.storage_backend == "mem":
            return store_dir / "raw_npy"
        return store_dir / f"raw.{self.storage_backend}"

    def _norm_container_path(self, store_dir: Path) -> Path:
        if self.storage_backend == "mem":
            return store_dir / "norm_npy"
        return store_dir / f"norm.{self.storage_backend}"

    def _raw_mod2_container_path(self, store_dir: Path) -> Path:
        if self.storage_backend == "mem":
            return store_dir / "raw_mod2_npy"
        return store_dir / f"raw_mod2.{self.storage_backend}"

    def _norm_mod2_container_path(self, store_dir: Path) -> Path:
        if self.storage_backend == "mem":
            return store_dir / "norm_mod2_npy"
        return store_dir / f"norm_mod2.{self.storage_backend}"

    def _close_backed_handles(self) -> None:
        for bk in (self._backed_raw_h5, self._backed_norm_h5, self._backed_norm_mod2_h5):
            if bk is not None and getattr(bk, "file", None) is not None:
                try:
                    bk.file.close()
                except Exception:
                    pass
        self._backed_raw_h5 = None
        self._backed_norm_h5 = None
        self._backed_norm_mod2_h5 = None
        self._zarr_raw_grp = None
        self._zarr_norm_grp = None
        self._zarr_norm_mod2_grp = None

    def close(self) -> None:
        self._close_backed_handles()
        self.adata_raw = None
        self.adata_norm = None
        self.adata_tfidf = None
        self.adata_clr_cell = None
        self.adata_clr_feat = None
        self.adata_raw_mod2 = None
        self.adata_norm_mod2 = None

    # ---- Persistence Helpers ----

    @staticmethod
    def _save_npy_sparse(mat: sp.csr_matrix | sp.csc_matrix, dst: Path) -> None:
        dst.mkdir(parents=True, exist_ok=True)
        np.save(dst / "indptr.npy", mat.indptr)
        np.save(dst / "indices.npy", mat.indices)
        np.save(dst / "data.npy", mat.data)
        fsync_tree(dst)

    def _load_npy_sparse(self, src: Path, shape: tuple[int, int]) -> sp.csr_matrix | sp.csc_matrix:
        ip = np.load(src / "indptr.npy")
        idx = np.load(src / "indices.npy")
        dat = np.load(src / "data.npy")
        if int(ip[-1]) > BIG_NNZ:
            ip = ip.astype(np.int64, copy=False)
            idx = idx.astype(np.int64, copy=False)
        cls = sp.csr_matrix if self.sparse_fmt == "csr" else sp.csc_matrix
        m = cls((dat, idx, ip), shape=shape, copy=False)
        m.has_sorted_indices = True
        return m

    def _write_adata_container(self, adata: ad.AnnData, dst: Path, *, sync: bool = True) -> None:
        if self.storage_backend == "mem":
            dst.mkdir(parents=True, exist_ok=True)
            np.save(dst / "indptr.npy", adata.X.indptr)
            np.save(dst / "indices.npy", adata.X.indices)
            np.save(dst / "data.npy", adata.X.data)
            if sync:
                fsync_tree(dst)
        elif self.storage_backend == "h5ad":
            adata.write_h5ad(dst)
            if sync:
                fsync_tree(dst)
        else:
            write_anndata_zarr_controlled(adata, dst, compression="none")
            if sync:
                fsync_tree(dst)

    def _read_adata_container(self, src: Path, bundle: DatasetBundle) -> ad.AnnData:
        if self.storage_backend == "mem":
            m = self._load_npy_sparse(src, (bundle.n_obs, bundle.n_vars))
            return ad.AnnData(X=m, obs=bundle.make_obs_df(), var=bundle.make_var_df())
        if self.storage_backend == "h5ad":
            return ad.read_h5ad(src)
        return ad.read_zarr(src)

    def _read_adata_mod2_container(self, src: Path, bundle: DatasetBundle) -> ad.AnnData:
        if self.storage_backend == "mem":
            m = self._load_npy_sparse(src, (bundle.n_obs, bundle.n_vars_mod2))
            obs2 = pd.DataFrame(index=[f"obs_{i}" for i in range(bundle.n_obs)])
            var2 = pd.DataFrame(index=[f"mod2_var_{j}" for j in range(bundle.n_vars_mod2)])
            return ad.AnnData(X=m, obs=obs2, var=var2)
        if self.storage_backend == "h5ad":
            return ad.read_h5ad(src)
        return ad.read_zarr(src)

    # ---- Storage Lifecycle ----

    def ingest_chunks(self, bundle: DatasetBundle, store_dir: Path) -> AdapterCallResult:
        store_dir.mkdir(parents=True, exist_ok=True)
        self.store_dir = store_dir
        self.bundle = bundle
        self._is_large_scale = bundle.nnz > BIG_NNZ or bundle.n_obs >= 1_000_000
        raw_dst = self._raw_container_path(store_dir)

        if self.sparse_fmt == "csr":
            mat: sp.csr_matrix | sp.csc_matrix = csr_chunks_to_csr_preallocated(
                bundle.iter_csr_chunks(10_000), bundle.n_obs, bundle.n_vars, total_nnz_hint=bundle.nnz
            )
            how = "pre-allocated CSR chunk assembly"
        else:
            mat = csr_chunks_to_csc_preallocated(
                lambda: bundle.iter_csr_chunks(10_000), bundle.n_obs, bundle.n_vars
            )
            how = "two-pass pre-allocated CSR->CSC chunk scatter (zero sp.vstack OOM)"

        adata = ad.AnnData(X=mat, obs=bundle.make_obs_df(), var=bundle.make_var_df())
        self._write_adata_container(adata, raw_dst)
        if bundle.has_paired_modality:
            raw_mod2_dst = self._raw_mod2_container_path(store_dir)
            if self.sparse_fmt == "csr":
                mat2: sp.csr_matrix | sp.csc_matrix = csr_chunks_to_csr_preallocated(
                    bundle.iter_mod2_csr_chunks(10_000),
                    bundle.n_obs,
                    bundle.n_vars_mod2,
                    total_nnz_hint=bundle.nnz_mod2,
                )
            else:
                mat2 = csr_chunks_to_csc_preallocated(
                    lambda: bundle.iter_mod2_csr_chunks(10_000), bundle.n_obs, bundle.n_vars_mod2
                )
            obs2 = pd.DataFrame(index=[f"obs_{i}" for i in range(bundle.n_obs)])
            var2 = pd.DataFrame(index=[f"mod2_var_{j}" for j in range(bundle.n_vars_mod2)])
            self._write_adata_container(ad.AnnData(X=mat2, obs=obs2, var=var2), raw_mod2_dst)
        sz = path_total_bytes(raw_dst)
        bpn = 8.0 * sz / max(bundle.nnz, 1)
        return AdapterCallResult(
            output=IngestOutput(store_path=raw_dst, raw_bytes=sz, bits_per_nnz=bpn),
            impl_detail=f"{how} + {self.storage_backend} write + fsync",
        )

    def materialize_normalized(self, bundle: DatasetBundle, store_dir: Path) -> AdapterCallResult:
        self.store_dir = store_dir
        self.bundle = bundle
        raw_dst = self._raw_container_path(store_dir)
        norm_dst = self._norm_container_path(store_dir)

        a_raw = self._read_adata_container(raw_dst, bundle)
        norm_mat = normalize_sparse_bounded_pieces(a_raw.X)
        a_norm = ad.AnnData(X=norm_mat, obs=a_raw.obs, var=a_raw.var)
        self._write_adata_container(a_norm, norm_dst)
        if bundle.has_paired_modality:
            raw_mod2_dst = self._raw_mod2_container_path(store_dir)
            norm_mod2_dst = self._norm_mod2_container_path(store_dir)
            if raw_mod2_dst.exists():
                a_raw2 = self._read_adata_mod2_container(raw_mod2_dst, bundle)
                norm_mat2 = normalize_sparse_bounded_pieces(a_raw2.X)
                self._write_adata_container(ad.AnnData(X=norm_mat2, obs=a_raw2.obs, var=a_raw2.var), norm_mod2_dst)

        raw_sz = path_total_bytes(raw_dst)
        norm_sz = path_total_bytes(norm_dst)
        return AdapterCallResult(
            output=MaterializeNormOutput(
                norm_policy="eager_float32_copy",
                norm_bytes=norm_sz,
                total_bytes_with_norm=raw_sz + norm_sz,
            ),
            impl_detail=f"bounded 2^26-nnz Scanpy normalize_total(1e4)+log1p -> {self.storage_backend} + fsync",
        )

    def open_store(self, bundle: DatasetBundle, store_dir: Path) -> AdapterCallResult:
        self.close()
        self.store_dir = store_dir
        self.bundle = bundle
        self._is_large_scale = bundle.nnz > BIG_NNZ or bundle.n_obs >= 1_000_000
        raw_dst = self._raw_container_path(store_dir)
        norm_dst = self._norm_container_path(store_dir)

        rss_before = total_rss_mb()
        self.adata_raw = self._read_adata_container(raw_dst, bundle)
        if norm_dst.exists() and not self._is_large_scale:
            self.adata_norm = self._read_adata_container(norm_dst, bundle)
        rss_after = total_rss_mb()

        raw_sz = path_total_bytes(raw_dst)
        norm_sz = path_total_bytes(norm_dst) if norm_dst.exists() else 0
        tot_sz = raw_sz + norm_sz
        nnz = max(bundle.nnz, 1)
        bpn = 8.0 * raw_sz / nnz
        both_bpn = 8.0 * tot_sz / nnz
        l2 = bundle.level2_floor_bits_per_nnz
        return AdapterCallResult(
            output=FootprintOpenOutput(
                raw_bytes=raw_sz,
                norm_bytes=norm_sz,
                total_bytes=tot_sz,
                bits_per_nnz=bpn,
                both_states_bits_per_nnz=both_bpn,
                ratio_to_level2_floor=(bpn / l2) if l2 > 0 else 0.0,
                open_rss_growth_mb=max(0.0, rss_after - rss_before),
            ),
            impl_detail=f"load {self.sparse_fmt.upper()} AnnData from {self.storage_backend}",
        )

    def _uses_backed_partial(self, op_name: str) -> bool:
        if self.storage_backend not in ("h5ad", "zarr"):
            return False
        return op_name.startswith(("batch.", "subset.", "feature_read.", "diagnostic.")) or op_name in (
            "transforms.control_subtract_batch_hvg",
            "transforms.zscore_batch_hvg",
        )

    def _ensure_tfidf_adata(self, bundle: DatasetBundle) -> ad.AnnData:
        if self.adata_tfidf is None:
            a_raw = self._get_loaded_adata("raw")
            tstats = bundle.transform_stats()
            t0 = time.perf_counter()
            tf_mat = tfidf_sparse_bounded_pieces(a_raw.X, bundle.size_factors, tstats["idf"])
            self._tfidf_materialize_s = time.perf_counter() - t0
            self._tfidf_extra_bytes = int(tf_mat.data.nbytes + tf_mat.indices.nbytes + tf_mat.indptr.nbytes)
            self.adata_tfidf = ad.AnnData(X=tf_mat, obs=a_raw.obs, var=a_raw.var)
            if self._is_large_scale:
                self.adata_raw = None
        return self.adata_tfidf

    def _ensure_clr_adata(self, bundle: DatasetBundle, *, axis: int) -> ad.AnnData:
        if axis == 1:
            if self.adata_clr_cell is None:
                a_raw = self._get_loaded_adata("raw")
                tstats = bundle.transform_stats()
                t0 = time.perf_counter()
                clr_mat = clr_sparse_bounded_pieces(a_raw.X, tstats["clr_inv_g_row64"], axis=1)
                self._clr_cell_materialize_s = time.perf_counter() - t0
                self._clr_cell_extra_bytes = int(clr_mat.data.nbytes + clr_mat.indices.nbytes + clr_mat.indptr.nbytes)
                self.adata_clr_cell = ad.AnnData(X=clr_mat, obs=a_raw.obs, var=a_raw.var)
                if self._is_large_scale:
                    self.adata_raw = None
            return self.adata_clr_cell
        if self.adata_clr_feat is None:
            a_raw = self._get_loaded_adata("raw")
            tstats = bundle.transform_stats()
            t0 = time.perf_counter()
            clr_mat = clr_sparse_bounded_pieces(a_raw.X, tstats["clr_inv_g_col64"], axis=0)
            self._clr_feat_materialize_s = time.perf_counter() - t0
            self._clr_feat_extra_bytes = int(clr_mat.data.nbytes + clr_mat.indices.nbytes + clr_mat.indptr.nbytes)
            self.adata_clr_feat = ad.AnnData(X=clr_mat, obs=a_raw.obs, var=a_raw.var)
            if self._is_large_scale:
                self.adata_raw = None
        return self.adata_clr_feat

    def prepare_call(self, op_name: str, *, mode: str = "warm") -> None:
        self._cold_mode_active = mode == "cold"
        if self.store_dir is None or self.bundle is None or op_name.startswith("storage."):
            return
        if op_name in ("transforms.tfidf_spmm_64", "transforms.tfidf_pca_50", "transforms.tfidf_lsi_wide_50") and not self.gather_only:
            if self._is_large_scale:
                self.adata_norm = None
                self.adata_clr_cell = None
                self.adata_clr_feat = None
            self._ensure_tfidf_adata(self.bundle)
            return
        if op_name in ("transforms.clr_cell_spmm_64", "transforms.clr_feature_spmm_64") and not self.gather_only:
            if self._is_large_scale:
                self.adata_norm = None
                self.adata_tfidf = None
            self._ensure_clr_adata(self.bundle, axis=1 if op_name == "transforms.clr_cell_spmm_64" else 0)
            return
        if self._is_large_scale:
            self.adata_tfidf = None
            self.adata_clr_cell = None
            self.adata_clr_feat = None

        if op_name == "curation.sort_by_condition":
            if self._is_large_scale:
                self.adata_norm = None
            if self.adata_raw is None:
                self.adata_raw = self._read_adata_container(self._raw_container_path(self.store_dir), self.bundle)
            return
        if op_name == "curation.view_and_compact_hvg":
            if self._is_large_scale:
                self.adata_raw = None
            if self.adata_norm is None:
                self.adata_norm = self._read_adata_container(self._norm_container_path(self.store_dir), self.bundle)
            return
        if op_name.startswith("curation."):
            if self._is_large_scale:
                self.adata_raw = None
                self.adata_norm = None
            return

        if self._uses_backed_partial(op_name):
            # Per benchmark-reference.md (N6): release loaded matrices before backed reads at >=1M scale or cold mode
            if self._is_large_scale or mode == "cold":
                self.adata_raw = None
                self.adata_norm = None
                self.adata_norm_mod2 = None
            self._ensure_backed_handles()
            return

        # Full-matrix analysis op: ensure required raw/norm AnnData is in RAM (swapping at >=1M scale per N13)
        needs_raw = op_name in (
            "stats.full_qc_raw",
            "stats.subset_0p1pct_raw",
            "stats.grouped_pseudobulk_sum",
            "linalg.feature_rollup_sparse",
            "linalg.overlapping_group_spgemm",
            "transforms.raw_spmm_64",
            "de.combinatorial_bitmask_2gene",
            "de.nb_irls_weighted_step",
            "gpu_loader.dense_all_4096",
            "gpu_train.count_vae_epoch",
        )
        if needs_raw:
            if self._is_large_scale:
                self.adata_norm = None
            if self.adata_raw is None and mode != "cold":
                self.adata_raw = self._read_adata_container(self._raw_container_path(self.store_dir), self.bundle)
        else:
            if self._is_large_scale:
                self.adata_raw = None
            if self.adata_norm is None and mode != "cold":
                self.adata_norm = self._read_adata_container(self._norm_container_path(self.store_dir), self.bundle)

    def reopen_for_cold(self) -> float:
        t0 = time.perf_counter()
        self._close_backed_handles()
        self.adata_raw = None
        self.adata_norm = None
        self.adata_tfidf = None
        self.adata_clr_cell = None
        self.adata_clr_feat = None
        self.adata_raw_mod2 = None
        self.adata_norm_mod2 = None
        if self.storage_backend in ("h5ad", "zarr") and self.store_dir is not None:
            self._ensure_backed_handles()
        return time.perf_counter() - t0

    def _ensure_backed_handles(self) -> None:
        assert self.store_dir is not None
        raw_p = self._raw_container_path(self.store_dir)
        norm_p = self._norm_container_path(self.store_dir)
        norm2_p = self._norm_mod2_container_path(self.store_dir)
        if self.storage_backend == "h5ad":
            if self._backed_raw_h5 is None and raw_p.exists():
                self._backed_raw_h5 = ad.read_h5ad(raw_p, backed="r")
            if self._backed_norm_h5 is None and norm_p.exists():
                self._backed_norm_h5 = ad.read_h5ad(norm_p, backed="r")
            if self._backed_norm_mod2_h5 is None and norm2_p.exists():
                self._backed_norm_mod2_h5 = ad.read_h5ad(norm2_p, backed="r")
        elif self.storage_backend == "zarr":
            if self._zarr_raw_grp is None and raw_p.exists():
                self._zarr_raw_grp = zarr.open_group(str(raw_p), mode="r")
            if self._zarr_norm_grp is None and norm_p.exists():
                self._zarr_norm_grp = zarr.open_group(str(norm_p), mode="r")
            if self._zarr_norm_mod2_grp is None and norm2_p.exists():
                self._zarr_norm_mod2_grp = zarr.open_group(str(norm2_p), mode="r")

    def _get_loaded_adata(self, mode: Literal["raw", "norm"]) -> ad.AnnData:
        assert self.store_dir is not None and self.bundle is not None
        if mode == "raw":
            if self.adata_raw is None:
                self.adata_raw = self._read_adata_container(self._raw_container_path(self.store_dir), self.bundle)
            return self.adata_raw
        if self.adata_norm is None:
            self.adata_norm = self._read_adata_container(self._norm_container_path(self.store_dir), self.bundle)
        return self.adata_norm

    def _get_loaded_adata_mod2(self) -> ad.AnnData:
        assert self.store_dir is not None and self.bundle is not None
        if self.adata_norm_mod2 is None:
            self.adata_norm_mod2 = self._read_adata_mod2_container(
                self._norm_mod2_container_path(self.store_dir), self.bundle
            )
        return self.adata_norm_mod2

    def _slice_partial_rows_mod2(self, rows: np.ndarray) -> sp.csr_matrix:
        if self.gather_only:
            a2 = self._get_loaded_adata_mod2()
            return gather_csr_rows(a2.X, rows, cols=None, threads=self.threads)
        if self.storage_backend == "h5ad":
            self._ensure_backed_handles()
            assert self._backed_norm_mod2_h5 is not None
            csr = sp.csr_matrix(self._backed_norm_mod2_h5[rows].X)
            csr.sort_indices()
            return csr
        if self.storage_backend == "zarr":
            self._ensure_backed_handles()
            assert self._zarr_norm_mod2_grp is not None
            sd = ad.io.sparse_dataset(self._zarr_norm_mod2_grp["X"])
            csr = sp.csr_matrix(sd[rows])
            csr.sort_indices()
            return csr
        a2 = self._get_loaded_adata_mod2()
        csr = sp.csr_matrix(a2[rows].X)
        csr.sort_indices()
        return csr

    def _slice_partial_rows(
        self, rows: np.ndarray, *, mode: Literal["raw", "norm"], cols: np.ndarray | None
    ) -> sp.csr_matrix:
        if self.gather_only:
            a = self._get_loaded_adata(mode)
            return gather_csr_rows(a.X, rows, cols=cols, threads=self.threads)

        if self.storage_backend == "h5ad":
            self._ensure_backed_handles()
            bk = self._backed_raw_h5 if mode == "raw" else self._backed_norm_h5
            assert bk is not None
            m = bk[rows].X if cols is None else bk[rows, cols].X
            csr = sp.csr_matrix(m)
            csr.sort_indices()
            return csr

        if self.storage_backend == "zarr":
            self._ensure_backed_handles()
            zg = self._zarr_raw_grp if mode == "raw" else self._zarr_norm_grp
            assert zg is not None
            sd = ad.io.sparse_dataset(zg["X"])
            m = sd[rows]
            if cols is not None:
                m = m[:, cols]
            csr = sp.csr_matrix(m)
            csr.sort_indices()
            return csr

        # In-memory AnnData slicing
        a = self._get_loaded_adata(mode)
        sub = a[rows].X if cols is None else a[rows, cols].X
        csr = sp.csr_matrix(sub)
        csr.sort_indices()
        return csr

    def _slice_partial_cols(
        self, cols: np.ndarray, *, mode: Literal["raw", "norm"], dense: bool
    ) -> np.ndarray | sp.csc_matrix:
        if self.storage_backend == "h5ad":
            self._ensure_backed_handles()
            bk = self._backed_raw_h5 if mode == "raw" else self._backed_norm_h5
            assert bk is not None
            m = bk[:, cols].X
        elif self.storage_backend == "zarr":
            self._ensure_backed_handles()
            zg = self._zarr_raw_grp if mode == "raw" else self._zarr_norm_grp
            assert zg is not None
            sd = ad.io.sparse_dataset(zg["X"])
            m = sd[:, cols]
        else:
            a = self._get_loaded_adata(mode)
            m = a[:, cols].X

        if dense:
            return (m.toarray() if sp.issparse(m) else np.asarray(m)).astype(np.float32, copy=False)
        csc = sp.csc_matrix(m)
        csc.sort_indices()
        return csc

    # ---- W4 Shards Setup ----

    def prepare_w4_shards(
        self, bundle: DatasetBundle, shard_specs: list[ShardSpec], shards_root: Path
    ) -> list[Path]:
        if self.gather_only:
            raise UnsupportedOperationError("csr-gather only benchmarks batch.* and subset.*")
        shards_root.mkdir(parents=True, exist_ok=True)
        csr_full = bundle.load_csr(mmap=False)
        paths: list[Path] = []
        for idx, sp_spec in enumerate(shard_specs):
            sub = csr_full[sp_spec.row_start : sp_spec.row_stop][:, sp_spec.union_cols]
            sub.sort_indices()
            mat: sp.csr_matrix | sp.csc_matrix = sub if self.sparse_fmt == "csr" else sub.tocsc()
            obs_sh = pd.DataFrame(index=[f"obs_{r}" for r in range(sp_spec.row_start, sp_spec.row_stop)])
            var_sh = pd.DataFrame(index=[f"var_{int(c):07d}" for c in sp_spec.union_cols])
            ext = "npy" if self.storage_backend == "mem" else self.storage_backend
            sh_path = shards_root / f"shard_{idx}.{ext}"
            self._write_adata_container(ad.AnnData(X=mat, obs=obs_sh, var=var_sh), sh_path, sync=False)
            paths.append(sh_path)
        return paths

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
        if self.gather_only and not (
            op_name.startswith(("batch.", "subset."))
            or op_name
            in (
                "diagnostic.random_1pct_rows",
                "transforms.control_subtract_batch_hvg",
                "transforms.zscore_batch_hvg",
            )
        ):
            raise UnsupportedOperationError(f"{self.name} is a row-gather baseline for batch.* and subset.* only")

        # ---- GPU ----
        if op_name.startswith(("gpu_loader.", "gpu_train.")):
            if self.name not in ("csr-mem", "csr-h5ad"):
                raise UnsupportedOperationError(f"{self.name} does not implement GPU DataLoader baselines")
            from ..gpu import run_scipy_gpu_operation

            assert self.store_dir is not None
            return run_scipy_gpu_operation(
                op_name,
                bundle,
                system_name=self.name,
                csr_raw=self._get_loaded_adata("raw").X if self.name == "csr-mem" else None,
                csr_norm=self._get_loaded_adata("norm").X if self.name == "csr-mem" else None,
                h5ad_raw_path=self._raw_container_path(self.store_dir) if self.name == "csr-h5ad" else None,
                h5ad_norm_path=self._norm_container_path(self.store_dir) if self.name == "csr-h5ad" else None,
                num_workers=min(4, self.threads),
                seed=int(params.get("seed", 0)),
                deadline_s=deadline_s,
            )

        # ---- storage.convert_h5ad ----
        if op_name == "storage.convert_h5ad":
            src_h5ad: Path = params["src_h5ad"]
            out_dir_cv: Path = params["out_dir"]
            out_dir_cv.mkdir(parents=True, exist_ok=True)
            ext_cv = "npy" if self.storage_backend == "mem" else self.storage_backend
            dst_cv = out_dir_cv / f"converted.{ext_cv}"

            def _iter_src_chunks():
                with h5py.File(src_h5ad, "r") as fin:
                    sd = ad.io.sparse_dataset(fin["X"])
                    for r0 in range(0, bundle.n_obs, 10_000):
                        yield sp.csr_matrix(sd[r0 : min(bundle.n_obs, r0 + 10_000)])

            t0 = time.perf_counter()
            if self.sparse_fmt == "csr":
                mat_cv: sp.csr_matrix | sp.csc_matrix = csr_chunks_to_csr_preallocated(
                    _iter_src_chunks(), bundle.n_obs, bundle.n_vars, total_nnz_hint=bundle.nnz
                )
            else:
                mat_cv = csr_chunks_to_csc_preallocated(_iter_src_chunks, bundle.n_obs, bundle.n_vars)
            with h5py.File(src_h5ad, "r") as fin:
                obs_cv = ad.io.read_elem(fin["obs"])
                var_cv = ad.io.read_elem(fin["var"])
            self._write_adata_container(ad.AnnData(X=mat_cv, obs=obs_cv, var=var_cv), dst_cv)
            el_cv = time.perf_counter() - t0
            nnz_cv = int(mat_cv.nnz)
            del mat_cv

            samp_idx = np.linspace(0, bundle.n_obs - 1, min(16, bundle.n_obs), dtype=np.int64)
            if self.storage_backend == "mem":
                samp_csr = sp.csr_matrix(self._load_npy_sparse(dst_cv, (bundle.n_obs, bundle.n_vars))[samp_idx])
            elif self.storage_backend == "h5ad":
                with h5py.File(dst_cv, "r") as f_chk:
                    samp_csr = sp.csr_matrix(ad.io.sparse_dataset(f_chk["X"])[samp_idx])
            else:
                zg_chk = zarr.open_group(str(dst_cv), mode="r")
                samp_csr = sp.csr_matrix(ad.io.sparse_dataset(zg_chk["X"])[samp_idx])

            return AdapterCallResult(
                output=CurationOutput(
                    out_path=dst_cv,
                    bytes_written=path_total_bytes(dst_cv),
                    n_rows=bundle.n_obs,
                    n_cols=bundle.n_vars,
                    nnz=nnz_cv,
                    verify_sample_rows=samp_idx,
                    verify_sample_csr=samp_csr,
                ),
                impl_detail=f"chunked h5ad -> {self.sparse_fmt.upper()} ({self.storage_backend}) + fsync",
                override_elapsed_s=el_cv,
                extra_metrics={"raw_csr_bytes": int(params.get("raw_csr_bytes", 0))},
            )

        # ---- batch.* ----
        if op_name == "batch.tokens_256":
            batch_rows_tok: list[np.ndarray] = params["batches"]

            def _pack_scipy_tokens(csr_b: sp.csr_matrix) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
                B = int(csr_b.shape[0])
                ip = csr_b.indptr
                lens = (ip[1:] - ip[:-1]).astype(np.int32)
                width = max(int(lens.max(initial=0)), 1)
                t_ids = np.full((B, width), -1, dtype=np.int32)
                t_vals = np.zeros((B, width), dtype=np.float32)
                idx32 = csr_b.indices.astype(np.int32, copy=False)
                dat32 = csr_b.data.astype(np.float32, copy=False)
                for b_i in range(B):
                    L = int(lens[b_i])
                    if L > 0:
                        s0 = int(ip[b_i])
                        t_ids[b_i, :L] = idx32[s0 : s0 + L]
                        t_vals[b_i, :L] = dat32[s0 : s0 + L]
                return t_ids, t_vals, lens

            sums_tok: list[float] = []
            samp_tok: tuple[np.ndarray, np.ndarray, np.ndarray] | None = None
            t0 = time.perf_counter()
            partial_tok = False
            for bi, br in enumerate(batch_rows_tok):
                if self.gather_only:
                    sub_c = gather_csr_rows(self._get_loaded_adata("norm").X, br, cols=None, threads=self.threads)
                else:
                    sub_c = self._slice_partial_rows(br, mode="norm", cols=None)
                ids_t, vals_t, lens_t = _pack_scipy_tokens(sub_c)
                sums_tok.append(float(vals_t.sum(dtype=np.float64)))
                if bi == 0:
                    samp_tok = (ids_t, vals_t, lens_t)
                if deadline_s is not None and (time.perf_counter() - t0) > deadline_s:
                    partial_tok = True
                    break
            consumer_tok = time.perf_counter() - t0

            prod_tok: float | None = None
            if not self._cold_mode_active and not partial_tok:
                tp0 = time.perf_counter()
                for br in batch_rows_tok:
                    sub_p = (
                        gather_csr_rows(self._get_loaded_adata("norm").X, br, cols=None, threads=self.threads)
                        if self.gather_only
                        else self._slice_partial_rows(br, mode="norm", cols=None)
                    )
                    _ = _pack_scipy_tokens(sub_p)
                prod_tok = time.perf_counter() - tp0

            how_tok = (
                "C11 pthread CSR gather + NumPy token pad"
                if self.gather_only
                else f"{self.storage_backend} {self.sparse_fmt.upper()} slice + NumPy token pad"
            )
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
                execution_kind="non_native",
                impl_detail=how_tok,
                override_elapsed_s=consumer_tok,
            )

        if op_name == "batch.paired_multimodal":
            batch_rows_p: list[np.ndarray] = params["batches"]
            cols_p = bundle.hvg_indices
            cmap_p = build_col_map(bundle.n_vars, cols_p) if self.gather_only else None
            sums_p: list[float] = []
            samp_c1: sp.csr_matrix | None = None
            samp_c2: sp.csr_matrix | None = None
            t0 = time.perf_counter()
            partial_p = False
            for bi, br in enumerate(batch_rows_p):
                if self.gather_only:
                    c1 = gather_csr_rows(
                        self._get_loaded_adata("norm").X, br, cols=cols_p, col_map=cmap_p, threads=self.threads
                    )
                    c2 = gather_csr_rows(
                        self._get_loaded_adata_mod2().X, br, cols=None, threads=self.threads
                    )
                else:
                    c1 = self._slice_partial_rows(br, mode="norm", cols=cols_p)
                    c2 = self._slice_partial_rows_mod2(br)
                sums_p.append(float(c1.data.sum(dtype=np.float64)) + float(c2.data.sum(dtype=np.float64)))
                if bi == 0:
                    samp_c1 = c1
                    samp_c2 = c2
                if deadline_s is not None and (time.perf_counter() - t0) > deadline_s:
                    partial_p = True
                    break
            consumer_s_p = time.perf_counter() - t0

            prod_s_p: float | None = None
            if not self._cold_mode_active and not partial_p:
                tp0 = time.perf_counter()
                for br in batch_rows_p:
                    if self.gather_only:
                        _ = gather_csr_rows(
                            self._get_loaded_adata("norm").X, br, cols=cols_p, col_map=cmap_p, threads=self.threads
                        )
                        _ = gather_csr_rows(
                            self._get_loaded_adata_mod2().X, br, cols=None, threads=self.threads
                        )
                    else:
                        _ = self._slice_partial_rows(br, mode="norm", cols=cols_p)
                        _ = self._slice_partial_rows_mod2(br)
                prod_s_p = time.perf_counter() - tp0

            how_bp = (
                "paired C11 pthread CSR gather (mod1+mod2)"
                if self.gather_only
                else (
                    f"paired backed {self.storage_backend} slice (mod1+mod2)"
                    if self.storage_backend != "mem"
                    else "paired AnnData_mod1[batch, hvg] + AnnData_mod2[batch]"
                )
            )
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
                impl_detail=how_bp,
                override_elapsed_s=consumer_s_p,
            )

        if op_name in ("batch.epoch_hvg_256", "batch.epoch_all_4096", "batch.perturbation_sets"):
            batch_rows: list[np.ndarray] = params["batches"]
            is_raw = op_name == "batch.epoch_all_4096"
            cols = None if is_raw else bundle.hvg_indices
            m_mode: Literal["raw", "norm"] = "raw" if is_raw else "norm"

            cmap = build_col_map(bundle.n_vars, cols) if (self.gather_only and cols is not None) else None
            sums: list[float] = []
            sample_csr: sp.csr_matrix | None = None
            t0 = time.perf_counter()
            partial = False
            for bi, br in enumerate(batch_rows):
                if self.gather_only:
                    sub_csr = gather_csr_rows(
                        self._get_loaded_adata(m_mode).X, br, cols=cols, col_map=cmap, threads=self.threads
                    )
                else:
                    sub_csr = self._slice_partial_rows(br, mode=m_mode, cols=cols)
                sums.append(float(sub_csr.data.sum(dtype=np.float64)))
                if bi == 0:
                    sample_csr = sub_csr
                if deadline_s is not None and (time.perf_counter() - t0) > deadline_s:
                    partial = True
                    break
            consumer_s = time.perf_counter() - t0

            prod_s: float | None = None
            if not self._cold_mode_active and not partial:
                tp0 = time.perf_counter()
                for br in batch_rows:
                    if self.gather_only:
                        _ = gather_csr_rows(
                            self._get_loaded_adata(m_mode).X, br, cols=cols, col_map=cmap, threads=self.threads
                        )
                    else:
                        _ = self._slice_partial_rows(br, mode=m_mode, cols=cols)
                prod_s = time.perf_counter() - tp0

            how_b = (
                "C11 pthread CSR gather"
                if self.gather_only
                else (f"backed {self.storage_backend} partial slice" if self.storage_backend != "mem" else "AnnData[batch_rows]")
            )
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
                impl_detail=how_b,
                override_elapsed_s=consumer_s,
            )

        # ---- subset.* & diagnostic.random_1pct_rows ----
        if op_name == "subset.all_perturbations_sweep":
            pert = bundle.perturbation
            u_grps = np.unique(pert[pert >= 0])
            order = np.argsort(pert, kind="mergesort")
            sorted_p = pert[order]
            lo_idx = np.searchsorted(sorted_p, u_grps, side="left")
            hi_idx = np.searchsorted(sorted_p, u_grps, side="right")
            cmap_q6 = build_col_map(bundle.n_vars, bundle.hvg_indices) if self.gather_only else None

            g_sums: list[float] = []
            g_done: list[int] = []
            sample_grps: dict[int, sp.csr_matrix] = {}
            t0 = time.perf_counter()
            partial = False
            for gi, g_val in enumerate(u_grps):
                g_rows = np.sort(order[lo_idx[gi] : hi_idx[gi]]).astype(np.int64)
                if self.gather_only:
                    sub_csr = gather_csr_rows(
                        self._get_loaded_adata("norm").X,
                        g_rows,
                        cols=bundle.hvg_indices,
                        col_map=cmap_q6,
                        threads=self.threads,
                    )
                else:
                    sub_csr = self._slice_partial_rows(g_rows, mode="norm", cols=bundle.hvg_indices)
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
                execution_kind="native" if self.gather_only else "non_native",
                impl_detail="per-group row gather" if self.gather_only else "generic per-group AnnData slice loop",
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
            m_mode_s: Literal["raw", "norm"] = "norm" if is_norm_hvg else "raw"
            if op_name == "subset.all_obs_norm_hvg" and not self.gather_only:
                a_all = self._read_adata_container(self._norm_container_path(self.store_dir), bundle) if self._cold_mode_active and self.store_dir else self._get_loaded_adata("norm")
                sub_csr = sp.csr_matrix(a_all[:, cols].X)
                sub_csr.sort_indices()
            else:
                sub_csr = self._slice_partial_rows(rows, mode=m_mode_s, cols=cols)
            return AdapterCallResult(
                output=SubsetOutput(rows=rows, cols=cols, matrix=sub_csr, mode=m_mode_s),
                impl_detail=(
                    "C11 pthread CSR gather"
                    if self.gather_only
                    else (f"backed {self.storage_backend} slice" if self.storage_backend != "mem" else "AnnData[rows, cols]")
                ),
            )

        # ---- curation.* ----
        if op_name == "curation.shuffle_subset_80pct":
            assert self.store_dir is not None
            rows_w3: np.ndarray = params["rows"]
            out_dir: Path = params["out_dir"]
            out_dir.mkdir(parents=True, exist_ok=True)
            ext = "npy" if self.storage_backend == "mem" else self.storage_backend
            dst_w3 = out_dir / f"w3_shuffled.{ext}"

            t0 = time.perf_counter()
            if self.storage_backend == "mem":
                a_src = self._get_loaded_adata("raw")
                sub_m = a_src[rows_w3].X.copy()
                self._save_npy_sparse(sub_m, dst_w3)
                nnz_w3 = int(sub_m.nnz)
                how_w3 = f"in-RAM {self.sparse_fmt.upper()} slice + npy write + fsync"
            elif self.sparse_fmt == "csr":
                # Chunked backed row rewrite onto target container + fsync
                step = 16_384
                chunks_w3: list[sp.csr_matrix] = []
                for a0 in range(0, len(rows_w3), step):
                    chunks_w3.append(self._slice_partial_rows(rows_w3[a0 : min(len(rows_w3), a0 + step)], mode="raw", cols=None))
                merged_csr = csr_chunks_to_csr_preallocated(chunks_w3, len(rows_w3), bundle.n_vars)
                nnz_w3 = int(merged_csr.nnz)
                self._write_adata_container(
                    ad.AnnData(X=merged_csr, obs=bundle.make_obs_df().iloc[rows_w3].copy(), var=bundle.make_var_df()),
                    dst_w3,
                )
                how_w3 = f"backed {self.storage_backend} chunked CSR row rewrite + fsync"
            else:
                # CSC row permutation requires full column pass + row index remap + per-column sort
                a_src = self._read_adata_container(self._raw_container_path(self.store_dir), bundle)
                sub_csc = a_src[rows_w3].X.tocsc()
                sub_csc.sort_indices()
                nnz_w3 = int(sub_csc.nnz)
                self._write_adata_container(
                    ad.AnnData(X=sub_csc, obs=bundle.make_obs_df().iloc[rows_w3].copy(), var=bundle.make_var_df()),
                    dst_w3,
                )
                how_w3 = f"{self.storage_backend} CSC row subset/permute + fsync"
            el_s = time.perf_counter() - t0

            samp_idx = np.linspace(0, len(rows_w3) - 1, min(16, len(rows_w3)), dtype=np.int64)
            if self.storage_backend == "mem":
                m_chk = self._load_npy_sparse(dst_w3, (len(rows_w3), bundle.n_vars))
                samp_csr = sp.csr_matrix(m_chk[samp_idx])
            elif self.storage_backend == "h5ad":
                with h5py.File(dst_w3, "r") as f_chk:
                    samp_csr = sp.csr_matrix(ad.io.sparse_dataset(f_chk["X"])[samp_idx])
            else:
                zg_chk = zarr.open_group(str(dst_w3), mode="r")
                samp_csr = sp.csr_matrix(ad.io.sparse_dataset(zg_chk["X"])[samp_idx])

            return AdapterCallResult(
                output=CurationOutput(
                    out_path=dst_w3,
                    bytes_written=path_total_bytes(dst_w3),
                    n_rows=len(rows_w3),
                    n_cols=bundle.n_vars,
                    nnz=nnz_w3,
                    verify_sample_rows=samp_idx,
                    verify_sample_csr=samp_csr,
                ),
                impl_detail=how_w3,
                override_elapsed_s=el_s,
            )

        if op_name == "curation.concat_8_shards_union":
            shard_paths: list[Path] = params["shard_paths"]
            shard_specs: list[ShardSpec] = params["shard_specs"]
            out_dir_w4: Path = params["out_dir"]
            out_dir_w4.mkdir(parents=True, exist_ok=True)
            ext = "npy" if self.storage_backend == "mem" else self.storage_backend
            dst_w4 = out_dir_w4 / f"w4_concat.{ext}"

            t0 = time.perf_counter()
            exec_kind: ExecutionKind = "native"
            if self.sparse_fmt == "csr" and self.storage_backend in ("h5ad", "zarr"):
                ad.experimental.concat_on_disk(shard_paths, dst_w4, join="outer")
                fsync_tree(dst_w4)
                if self.storage_backend == "h5ad":
                    with h5py.File(dst_w4, "r") as f_o:
                        nnz_w4 = int(f_o["X/indptr"][-1])
                else:
                    zg_o = zarr.open_group(str(dst_w4), mode="r")
                    nnz_w4 = int(zg_o["X/indptr"][-1])
                how_w4 = f"anndata.experimental.concat_on_disk(join='outer', {self.storage_backend}) + fsync"
            elif self.sparse_fmt == "csr" and self.storage_backend == "mem":
                remapped_chunks: list[sp.csr_matrix] = []
                for p_sh, sp_spec in zip(shard_paths, shard_specs, strict=True):
                    m_sh = self._load_npy_sparse(p_sh, (sp_spec.row_stop - sp_spec.row_start, len(sp_spec.union_cols)))
                    mapped_idx = sp_spec.union_cols[m_sh.indices]
                    c_rem = sp.csr_matrix((m_sh.data.copy(), mapped_idx, m_sh.indptr.copy()), shape=(m_sh.shape[0], bundle.n_vars))
                    c_rem.sort_indices()
                    remapped_chunks.append(c_rem)
                merged_csr = csr_chunks_to_csr_preallocated(remapped_chunks, bundle.n_obs, bundle.n_vars)
                nnz_w4 = int(merged_csr.nnz)
                self._save_npy_sparse(merged_csr, dst_w4)
                how_w4 = "streaming CSR shard column remap + npy write + fsync"
            else:
                # CSC: anndata.experimental.concat_on_disk raises NotImplementedError on CSC; stream column-by-column!
                exec_kind = "non_native"
                sh_cscs: list[sp.csc_matrix] = []
                col_maps_inv: list[np.ndarray] = []
                col_counts = np.zeros(bundle.n_vars, dtype=np.int64)
                for p_sh, sp_spec in zip(shard_paths, shard_specs, strict=True):
                    nr_s = sp_spec.row_stop - sp_spec.row_start
                    nc_s = len(sp_spec.union_cols)
                    if self.storage_backend == "mem":
                        m_s = sp.csc_matrix(self._load_npy_sparse(p_sh, (nr_s, nc_s)))
                    elif self.storage_backend == "h5ad":
                        m_s = sp.csc_matrix(ad.read_h5ad(p_sh).X)
                    else:
                        m_s = sp.csc_matrix(ad.read_zarr(p_sh).X)
                    sh_cscs.append(m_s)
                    inv = np.full(bundle.n_vars, -1, dtype=np.int32)
                    inv[sp_spec.union_cols] = np.arange(nc_s, dtype=np.int32)
                    col_maps_inv.append(inv)
                    col_counts[sp_spec.union_cols] += np.diff(m_s.indptr)

                nnz_w4 = int(col_counts.sum())
                ip_dt = np.int32 if nnz_w4 <= BIG_NNZ else np.int64
                idx_dt = np.int32 if (nnz_w4 <= BIG_NNZ and bundle.n_obs <= BIG_NNZ) else np.int64
                u_ip = np.empty(bundle.n_vars + 1, dtype=ip_dt)
                u_ip[0] = 0
                np.cumsum(col_counts, dtype=ip_dt, out=u_ip[1:])
                u_idx = np.empty(nnz_w4, dtype=idx_dt)
                u_dat = np.empty(nnz_w4, dtype=np.int32)

                pos = 0
                for u_col in range(bundle.n_vars):
                    for m_s, inv, sp_spec in zip(sh_cscs, col_maps_inv, shard_specs, strict=True):
                        loc_c = int(inv[u_col])
                        if loc_c < 0:
                            continue
                        q0, q1 = int(m_s.indptr[loc_c]), int(m_s.indptr[loc_c + 1])
                        cnt = q1 - q0
                        if cnt > 0:
                            u_idx[pos : pos + cnt] = m_s.indices[q0:q1].astype(idx_dt) + sp_spec.row_start
                            u_dat[pos : pos + cnt] = m_s.data[q0:q1]
                            pos += cnt
                merged_csc = sp.csc_matrix((u_dat, u_idx, u_ip), shape=(bundle.n_obs, bundle.n_vars), copy=False)
                merged_csc.has_sorted_indices = True
                self._write_adata_container(
                    ad.AnnData(X=merged_csc, obs=bundle.make_obs_df(), var=bundle.make_var_df()),
                    dst_w4,
                )
                how_w4 = f"streaming CSC union column merge (concat_on_disk lacks CSC) + {self.storage_backend} + fsync"
            el_s = time.perf_counter() - t0

            samp_idx = np.linspace(0, bundle.n_obs - 1, min(24, bundle.n_obs), dtype=np.int64)
            if self.storage_backend == "mem":
                m_chk = self._load_npy_sparse(dst_w4, (bundle.n_obs, bundle.n_vars))
                samp_csr = sp.csr_matrix(m_chk[samp_idx])
            elif self.storage_backend == "h5ad":
                with h5py.File(dst_w4, "r") as f_chk:
                    samp_csr = sp.csr_matrix(ad.io.sparse_dataset(f_chk["X"])[samp_idx])
            else:
                zg_chk = zarr.open_group(str(dst_w4), mode="r")
                samp_csr = sp.csr_matrix(ad.io.sparse_dataset(zg_chk["X"])[samp_idx])

            return AdapterCallResult(
                output=CurationOutput(
                    out_path=dst_w4,
                    bytes_written=path_total_bytes(dst_w4),
                    n_rows=bundle.n_obs,
                    n_cols=bundle.n_vars,
                    nnz=nnz_w4,
                    verify_sample_rows=samp_idx,
                    verify_sample_csr=samp_csr,
                ),
                execution_kind=exec_kind,
                impl_detail=how_w4,
                override_elapsed_s=el_s,
            )

        if op_name == "curation.sort_by_condition":
            perm: np.ndarray = params["rows"]
            out_dir_sort: Path = params["out_dir"]
            out_dir_sort.mkdir(parents=True, exist_ok=True)
            ext = "npy" if self.storage_backend == "mem" else self.storage_backend
            dst_sort = out_dir_sort / f"sorted.{ext}"

            a_src = self._get_loaded_adata("raw")
            t0 = time.perf_counter()
            a_sorted = a_src[perm].copy()
            if hasattr(a_sorted.X, "sort_indices"):
                a_sorted.X.sort_indices()
            self._write_adata_container(a_sorted, dst_sort)
            el_s = time.perf_counter() - t0

            nnz_sort = int(a_sorted.X.nnz)
            del a_sorted

            samp_idx = np.linspace(0, len(perm) - 1, min(16, len(perm)), dtype=np.int64)
            if self.storage_backend == "mem":
                m_chk = self._load_npy_sparse(dst_sort, (len(perm), bundle.n_vars))
                samp_csr = sp.csr_matrix(m_chk[samp_idx])
            elif self.storage_backend == "h5ad":
                with h5py.File(dst_sort, "r") as f_chk:
                    samp_csr = sp.csr_matrix(ad.io.sparse_dataset(f_chk["X"])[samp_idx])
            else:
                zg_chk = zarr.open_group(str(dst_sort), mode="r")
                samp_csr = sp.csr_matrix(ad.io.sparse_dataset(zg_chk["X"])[samp_idx])

            return AdapterCallResult(
                output=CurationOutput(
                    out_path=dst_sort,
                    bytes_written=path_total_bytes(dst_sort),
                    n_rows=len(perm),
                    n_cols=bundle.n_vars,
                    nnz=nnz_sort,
                    verify_sample_rows=samp_idx,
                    verify_sample_csr=samp_csr,
                ),
                impl_detail=(
                    f"AnnData[perm].copy() (1x raw {self.sparse_fmt.upper()}; sorting norm too doubles cost) "
                    f"+ {self.storage_backend} write + fsync"
                ),
                override_elapsed_s=el_s,
            )

        if op_name == "curation.view_and_compact_hvg":
            rows_vc: np.ndarray = params["rows"]
            cols_vc = bundle.hvg_indices
            out_dir_vc: Path = params["out_dir"]
            out_dir_vc.mkdir(parents=True, exist_ok=True)
            ext_vc = "npy" if self.storage_backend == "mem" else self.storage_backend
            dst_vc = out_dir_vc / f"compacted_hvg.{ext_vc}"

            a_nrm = self._get_loaded_adata("norm")
            t0 = time.perf_counter()
            t_v0 = time.perf_counter()
            sub_view = a_nrm[rows_vc, cols_vc]
            view_ms = (time.perf_counter() - t_v0) * 1e3
            a_comp = sub_view.copy()
            if hasattr(a_comp.X, "sort_indices"):
                a_comp.X.sort_indices()
            self._write_adata_container(a_comp, dst_vc)
            el_vc = time.perf_counter() - t0

            parent_ram = int(a_nrm.X.data.nbytes + a_nrm.X.indices.nbytes + a_nrm.X.indptr.nbytes)
            comp_ram = int(a_comp.X.data.nbytes + a_comp.X.indices.nbytes + a_comp.X.indptr.nbytes)
            nnz_vc = int(a_comp.X.nnz)
            del a_comp

            samp_idx = np.linspace(0, len(rows_vc) - 1, min(16, len(rows_vc)), dtype=np.int64)
            if self.storage_backend == "mem":
                samp_csr = sp.csr_matrix(self._load_npy_sparse(dst_vc, (len(rows_vc), len(cols_vc)))[samp_idx])
            elif self.storage_backend == "h5ad":
                with h5py.File(dst_vc, "r") as f_chk:
                    samp_csr = sp.csr_matrix(ad.io.sparse_dataset(f_chk["X"])[samp_idx])
            else:
                zg_chk = zarr.open_group(str(dst_vc), mode="r")
                samp_csr = sp.csr_matrix(ad.io.sparse_dataset(zg_chk["X"])[samp_idx])

            return AdapterCallResult(
                output=CurationOutput(
                    out_path=dst_vc,
                    bytes_written=path_total_bytes(dst_vc),
                    n_rows=len(rows_vc),
                    n_cols=len(cols_vc),
                    nnz=nnz_vc,
                    verify_sample_rows=samp_idx,
                    verify_sample_csr=samp_csr,
                    mode="norm",
                    cols=cols_vc,
                ),
                impl_detail=f"AnnData[rows, hvg] ({view_ms:.3f} ms) + .copy() + {self.storage_backend} write + fsync",
                override_elapsed_s=el_vc,
                extra_metrics={
                    "view_latency_ms": view_ms,
                    "compacted_to_parent_ratio": float(comp_ram) / float(max(parent_ram, 1)),
                },
            )

        # ---- stats.* ----
        if op_name == "stats.full_qc_raw":
            a_raw = (
                self._read_adata_container(self._raw_container_path(self.store_dir), bundle)
                if self._cold_mode_active and self.store_dir is not None
                else self._get_loaded_adata("raw")
            )
            obs_qc, var_qc = sc.pp.calculate_qc_metrics(
                a_raw, qc_vars=["mt"], percent_top=None, log1p=False, inplace=False
            )
            if _has_pkg("fast_array_utils"):
                from fast_array_utils import stats as fau_stats

                g_mean, g_var = fau_stats.mean_var(a_raw.X, axis=0, correction=0)
                g_mean_a = np.asarray(g_mean, dtype=np.float64)
                g_var_a = np.asarray(g_var, dtype=np.float64)
                how_qc = "sc.pp.calculate_qc_metrics + fast_array_utils.stats.mean_var"
            else:
                s1 = np.asarray(a_raw.X.sum(axis=0), dtype=np.float64).reshape(-1)
                s2 = np.asarray(a_raw.X.astype(np.float64).power(2).sum(axis=0), dtype=np.float64).reshape(-1)
                g_mean_a = s1 / max(bundle.n_obs, 1)
                g_var_a = np.maximum(s2 / max(bundle.n_obs, 1) - g_mean_a * g_mean_a, 0.0)
                how_qc = "sc.pp.calculate_qc_metrics + scipy sparse moments"

            return AdapterCallResult(
                output=RawQCOutput(
                    cell_total=obs_qc["total_counts"].to_numpy(np.float64),
                    cell_nnz=obs_qc["n_genes_by_counts"].to_numpy(np.float64),
                    cell_mt=obs_qc["total_counts_mt"].to_numpy(np.float64),
                    gene_nnz=var_qc["n_cells_by_counts"].to_numpy(np.float64),
                    gene_sum=g_mean_a * bundle.n_obs,
                    gene_var=g_var_a,
                ),
                impl_detail=how_qc,
            )

        if op_name == "stats.full_mean_var_norm":
            a_nrm = self._get_loaded_adata("norm")
            if _has_pkg("fast_array_utils"):
                from fast_array_utils import stats as fau_stats

                m, v = fau_stats.mean_var(a_nrm.X, axis=0, correction=0)
                how_mv = "fast_array_utils.stats.mean_var"
            else:
                s1 = np.asarray(a_nrm.X.sum(axis=0), dtype=np.float64).reshape(-1)
                s2 = np.asarray(a_nrm.X.astype(np.float64).power(2).sum(axis=0), dtype=np.float64).reshape(-1)
                m = s1 / max(bundle.n_obs, 1)
                v = np.maximum(s2 / max(bundle.n_obs, 1) - m * m, 0.0)
                how_mv = "scipy sparse sum + power(2)"
            return AdapterCallResult(
                output=MeanVarOutput(mean=np.asarray(m, np.float64), var=np.asarray(v, np.float64), mode="norm"),
                impl_detail=how_mv,
            )

        if op_name in ("stats.subset_0p1pct_raw", "stats.subset_0p1pct_norm", "stats.subset_cluster_norm"):
            rows_s = params["rows"]
            is_raw = op_name == "stats.subset_0p1pct_raw"
            a_src = self._get_loaded_adata("raw" if is_raw else "norm")
            sub_m = a_src[rows_s].X
            nnz_col = np.asarray(sub_m.getnnz(axis=0), dtype=np.int64)
            if _has_pkg("fast_array_utils"):
                from fast_array_utils import stats as fau_stats

                m, v = fau_stats.mean_var(sub_m.astype(np.float64, copy=False), axis=0, correction=0)
                how_sub = "AnnData[rows].X + fast_array_utils.stats.mean_var + getnnz"
            else:
                nr = max(len(rows_s), 1)
                s1 = np.asarray(sub_m.sum(axis=0), dtype=np.float64).reshape(-1)
                s2 = np.asarray(sub_m.astype(np.float64).power(2).sum(axis=0), dtype=np.float64).reshape(-1)
                m = s1 / nr
                v = np.maximum(s2 / nr - m * m, 0.0)
                how_sub = "AnnData[rows].X + scipy sparse moments"
            return AdapterCallResult(
                output=MeanVarOutput(
                    mean=np.asarray(m, np.float64),
                    var=np.maximum(np.asarray(v, np.float64), 0.0),
                    nnz=nnz_col,
                    n_rows=len(rows_s),
                    rows=rows_s,
                    mode="raw" if is_raw else "norm",
                ),
                impl_detail=how_sub,
            )

        if op_name in (
            "stats.grouped_all_perturbations",
            "stats.grouped_clusters",
            "stats.grouped_pseudobulk_sum",
            "stats.grouped_markers_64",
            "stats.grouped_cluster_medians",
        ):
            labels_g: np.ndarray = params["labels"]
            n_groups_g = int(params["n_groups"])
            cols_g = bundle.marker_indices if op_name == "stats.grouped_markers_64" else None
            is_raw_sum = op_name == "stats.grouped_pseudobulk_sum"
            is_median = op_name == "stats.grouped_cluster_medians"

            a_base = self._get_loaded_adata("raw" if is_raw_sum else "norm")
            inc = np.flatnonzero((labels_g >= 0) & (labels_g < n_groups_g))
            M_sub = a_base.X[:, cols_g] if cols_g is not None else a_base.X
            if len(inc) < M_sub.shape[0]:
                M_sub = M_sub[inc]
            lab_inc = labels_g[inc]
            n_cells = np.bincount(lab_inc, minlength=n_groups_g)[:n_groups_g].astype(np.int64)
            G_out = M_sub.shape[1]

            obs_tmp = pd.DataFrame(
                {"g": pd.Categorical(lab_inc, categories=np.arange(n_groups_g, dtype=np.int32))},
                index=pd.RangeIndex(len(lab_inc)).astype(str),
            )
            a_tmp = ad.AnnData(X=M_sub, obs=obs_tmp)
            if is_raw_sum:
                agg = sc.get.aggregate(a_tmp, by="g", func="sum")
                gi = agg.obs["g"].astype(int).to_numpy() if "g" in agg.obs else agg.obs_names.astype(int).to_numpy()
                v_sum = agg.layers["sum"]
                arr_s = v_sum.toarray() if sp.issparse(v_sum) else np.asarray(v_sum)
                full_s = np.zeros((n_groups_g, G_out), dtype=np.float64)
                full_s[gi] = arr_s
                return AdapterCallResult(
                    output=GroupedStatsOutput(n_cells=n_cells, mode="raw_sum", sum=full_s),
                    impl_detail="sc.get.aggregate(func='sum')",
                )

            if is_median:
                agg = sc.get.aggregate(a_tmp, by="g", func="median")
                gi = agg.obs["g"].astype(int).to_numpy() if "g" in agg.obs else agg.obs_names.astype(int).to_numpy()
                v_med = agg.layers["median"]
                arr_m = v_med.toarray() if sp.issparse(v_med) else np.asarray(v_med, dtype=np.float64)
                full_med = np.zeros((n_groups_g, G_out), dtype=np.float64)
                full_med[gi] = np.nan_to_num(arr_m, nan=0.0)
                return AdapterCallResult(
                    output=GroupedStatsOutput(n_cells=n_cells, mode="norm_median", median=full_med),
                    impl_detail=f"sc.get.aggregate(func='median', {self.sparse_fmt.upper()} -> per-group csc_median_axis_0)",
                )

            agg = sc.get.aggregate(a_tmp, by="g", func=["count_nonzero", "mean", "var"], dof=0)
            gi = agg.obs["g"].astype(int).to_numpy() if "g" in agg.obs else agg.obs_names.astype(int).to_numpy()
            layers_out: dict[str, np.ndarray] = {}
            for k_l in ("count_nonzero", "mean", "var"):
                v_l = agg.layers[k_l]
                arr_l = v_l.toarray() if sp.issparse(v_l) else np.asarray(v_l)
                full_l = np.zeros((n_groups_g, G_out), dtype=np.float64)
                full_l[gi] = np.nan_to_num(arr_l, nan=0.0)
                layers_out[k_l] = full_l
            return AdapterCallResult(
                output=GroupedStatsOutput(
                    n_cells=n_cells,
                    mode="norm_mean_var",
                    cols=cols_g,
                    nnz=np.rint(layers_out["count_nonzero"]).astype(np.int64),
                    mean=layers_out["mean"],
                    var=np.maximum(layers_out["var"], 0.0),
                ),
                impl_detail="sc.get.aggregate(func=['count_nonzero', 'mean', 'var'], dof=0)",
            )

        # ---- linalg.* ----
        if op_name == "linalg.spmm_right_all_64":
            M_n = self._get_loaded_adata("norm").X
            y = np.asarray(M_n @ bundle.W_all_64.astype(np.float64))
            return AdapterCallResult(output=SpMMOutput(result=y, orientation="right"), impl_detail="AnnData.X @ W_64")

        if op_name == "linalg.spmm_left_all_64":
            M_n = self._get_loaded_adata("norm").X
            z = np.asarray(M_n.T @ bundle.U_all_64.astype(np.float64))
            return AdapterCallResult(output=SpMMOutput(result=z, orientation="left"), impl_detail="AnnData.X.T @ U_64")

        if op_name == "linalg.spmm_left_all_192":
            M_n = self._get_loaded_adata("norm").X
            z = np.asarray(M_n.T @ bundle.U_all_192.astype(np.float64))
            return AdapterCallResult(output=SpMMOutput(result=z, orientation="left"), impl_detail="AnnData.X.T @ U_192")

        if op_name in ("linalg.spmm_left_subset_0p1pct", "linalg.spmm_left_subset_cluster"):
            rows_p10 = params["rows"]
            M_n = self._get_loaded_adata("norm").X
            z = np.asarray(M_n[rows_p10].T @ bundle.U_all_64[rows_p10].astype(np.float64))
            return AdapterCallResult(
                output=SpMMOutput(result=z, orientation="left_subset", rows=rows_p10),
                impl_detail="AnnData[rows].X.T @ U_S",
            )

        if op_name == "linalg.spmm_left_hvg_64":
            M_n = self._get_loaded_adata("norm").X
            z = np.asarray(M_n[:, bundle.hvg_indices].T @ bundle.U_all_64.astype(np.float64))
            return AdapterCallResult(
                output=SpMMOutput(result=z, orientation="left", cols=bundle.hvg_indices),
                impl_detail="AnnData[:, hvg].X.T @ U_64",
            )

        if op_name == "linalg.pathway_scores_512":
            M_n = self._get_loaded_adata("norm").X
            y_pw = M_n @ bundle.pathway_W
            y_arr = y_pw.toarray() if sp.issparse(y_pw) else np.asarray(y_pw)
            return AdapterCallResult(
                output=SpMMOutput(result=y_arr, orientation="pathway"),
                impl_detail="AnnData.X @ W_512_sparse",
            )

        if op_name == "linalg.feature_rollup_sparse":
            M_raw = self._get_loaded_adata("raw").X
            M_roll = bundle.rollup_matrix()
            res_csr = sp.csr_matrix(M_raw @ M_roll)
            res_csr.sort_indices()
            return AdapterCallResult(
                output=SparseMatrixOutput(matrix=res_csr),
                impl_detail=f"AnnData_raw.X ({self.sparse_fmt.upper()}) @ M_rollup -> CSR",
            )

        if op_name == "linalg.spatial_morans_i":
            M_n = self._get_loaded_adata("norm").X
            W = bundle.spatial_graph()
            N = bundle.n_obs
            d = np.asarray(W.sum(axis=1), dtype=np.float64).reshape(-1)
            s0 = float(d.sum())
            X64 = M_n.astype(np.float64, copy=False)
            s1 = np.asarray(X64.sum(axis=0), dtype=np.float64).reshape(-1)
            s2 = np.asarray(X64.power(2).sum(axis=0), dtype=np.float64).reshape(-1)
            mu = s1 / max(N, 1)
            denom = np.maximum(s2 - float(N) * mu * mu, 0.0)
            dx = np.asarray(X64.T @ d, dtype=np.float64).reshape(-1)
            Y = W @ X64
            xwx = np.asarray(Y.multiply(X64).sum(axis=0), dtype=np.float64).reshape(-1)
            num = xwx - 2.0 * mu * dx + (mu * mu) * s0
            mi = np.where((denom > 1e-18) & (s0 > 0.0), (float(N) / max(s0, 1e-300)) * (num / np.maximum(denom, 1e-300)), 0.0)
            return AdapterCallResult(
                output=MoransIOutput(morans_i=mi, s0=s0),
                impl_detail=f"W_graph @ AnnData.X ({self.sparse_fmt.upper()}) + exact Moran's I",
            )

        if op_name == "linalg.overlapping_group_spgemm":
            M_raw = self._get_loaded_adata("raw").X
            A_T = bundle.overlapping_nhood_matrix()
            prod = A_T @ M_raw
            P_og = prod.toarray().astype(np.float64, copy=False) if sp.issparse(prod) else np.asarray(prod, dtype=np.float64)
            return AdapterCallResult(
                output=SpMMOutput(result=P_og, orientation="spgemm_left"),
                impl_detail=f"(A_T @ AnnData_raw.X ({self.sparse_fmt.upper()})).toarray()",
                extra_metrics={"k_agg": int(A_T.shape[0]), "nhood_nnz": int(A_T.nnz)},
            )

        if op_name == "linalg.graph_minkowski_p3":
            M_n = self._get_loaded_adata("norm").X
            W_mk = bundle.spatial_graph(k=10)
            N_mk, G_mk = M_n.shape
            dt_mk = np.dtype("float32") if M_n.dtype == np.dtype("float32") else np.dtype("float64")
            w_sp_mk = W_mk.astype(dt_mk, copy=False)
            scores_mk = np.zeros(G_mk, dtype=np.float64)
            slab_w = 256
            for c0 in range(0, G_mk, slab_w):
                c1 = min(G_mk, c0 + slab_w)
                s_blk = M_n[:, c0:c1].toarray().astype(dt_mk, copy=False)
                wx_mk = w_sp_mk @ s_blk
                np.subtract(s_blk, wx_mk, out=wx_mk)
                np.abs(wx_mk, out=wx_mk)
                w64 = wx_mk.astype(np.float64)
                scores_mk[c0:c1] = np.cbrt(np.sum(w64 * w64 * w64, axis=0))
            return AdapterCallResult(
                output=GraphMinkowskiOutput(scores=scores_mk, p=3.0),
                impl_detail=f"256-col chunked {self.sparse_fmt.upper()} |X_norm - W_graph @ X_norm|^3^(1/3)",
            )

        if op_name == "linalg.pca_hvg_50":
            a_nrm = self._get_loaded_adata("norm")
            dt_str = "float32" if pca_gram_dtype == "float32" else "float64"
            np_dt = np.float32 if dt_str == "float32" else np.float64
            M_hvg = a_nrm[:, bundle.hvg_indices].X.astype(np_dt, copy=False)
            k_pca = min(50, M_hvg.shape[0] - 1, M_hvg.shape[1] - 1)

            use_dask = _has_pkg("dask") and M_hvg.shape[0] >= 50_000 and self.threads > 1
            if use_dask:
                import dask
                import dask.array as da

                rb = max(1, -(-M_hvg.shape[0] // (4 * self.threads)))
                X_in: Any = da.from_array(sp.csr_matrix(M_hvg), chunks=(rb, M_hvg.shape[1]), asarray=False, fancy=False)
                a_pca = ad.AnnData(X=X_in)
                with dask.config.set(scheduler="threads", num_workers=self.threads):
                    sc.pp.pca(a_pca, n_comps=k_pca, svd_solver="covariance_eigh", zero_center=True, dtype=dt_str)
                    scores = np.asarray(a_pca.obsm["X_pca"].compute() if hasattr(a_pca.obsm["X_pca"], "compute") else a_pca.obsm["X_pca"])
                    pcs = np.asarray(a_pca.varm["PCs"].compute() if hasattr(a_pca.varm["PCs"], "compute") else a_pca.varm["PCs"])
                    var_pca = np.asarray(a_pca.uns["pca"]["variance"])
                how_pca = f"sc.pp.pca(covariance_eigh, dtype={dt_str}, dask {self.threads}-thread)"
            else:
                a_pca = ad.AnnData(X=M_hvg)
                sc.pp.pca(a_pca, n_comps=k_pca, svd_solver="covariance_eigh", zero_center=True, dtype=dt_str)
                scores = np.asarray(a_pca.obsm["X_pca"])
                pcs = np.asarray(a_pca.varm["PCs"])
                var_pca = np.asarray(a_pca.uns["pca"]["variance"])
                how_pca = f"sc.pp.pca(covariance_eigh, dtype={dt_str})"

            svals = np.sqrt(np.maximum(var_pca, 0.0) * max(M_hvg.shape[0] - 1, 1))
            return AdapterCallResult(
                output=PCAOutput(
                    scores=scores,
                    components=pcs.T,
                    variance=var_pca,
                    singular_values=svals,
                    gram_dtype_used=dt_str,
                ),
                impl_detail=how_pca,
            )

        if op_name == "linalg.pca_wide_150":
            a_nrm = self._get_loaded_adata("norm")
            wide_cols = bundle.wide_var_indices(10_000)
            M_wide = a_nrm[:, wide_cols].X
            N_w, G_w = M_wide.shape
            k_pca = min(150, N_w - 1, G_w - 1)
            col_mean = np.asarray(M_wide.sum(axis=0), dtype=np.float64).reshape(-1) / max(N_w, 1)
            l_sub = min(min(N_w, G_w), k_pca + 15)
            rng_p = np.random.default_rng(0)
            omega = rng_p.standard_normal((G_w, l_sub))
            y_proj = np.asarray(M_wide @ omega, dtype=np.float64) - (col_mean @ omega)[None, :]
            q_mat, _ = scipy.linalg.qr(y_proj, mode="economic")
            for _ in range(4):
                z_proj = np.asarray(M_wide.T @ q_mat, dtype=np.float64) - np.outer(col_mean, q_mat.sum(axis=0))
                q_z, _ = scipy.linalg.qr(z_proj, mode="economic")
                y_proj = np.asarray(M_wide @ q_z, dtype=np.float64) - (col_mean @ q_z)[None, :]
                q_mat, _ = scipy.linalg.qr(y_proj, mode="economic")
            b_small = (np.asarray(M_wide.T @ q_mat, dtype=np.float64) - np.outer(col_mean, q_mat.sum(axis=0))).T
            u_hat, svals_all, vt_all = scipy.linalg.svd(b_small, full_matrices=False)
            u_k = q_mat @ u_hat[:, :k_pca]
            svals = svals_all[:k_pca]
            vt = vt_all[:k_pca, :]
            scores = u_k * svals[None, :]
            var_pca = (svals * svals) / max(N_w - 1, 1)
            return AdapterCallResult(
                output=PCAOutput(
                    scores=scores,
                    components=vt,
                    variance=var_pca,
                    singular_values=svals,
                    gram_dtype_used="randomized_f64",
                ),
                impl_detail=f"centered randomized SVD ({self.sparse_fmt.upper()}, k={k_pca}, ncols={l_sub}, {G_w} cols)",
            )

        # ---- transforms.* ----
        if op_name.startswith("transforms."):
            tstats = bundle.transform_stats()
            naive_dense_gb = float(bundle.n_obs * bundle.n_vars * 4) / 1e9

            if op_name == "transforms.raw_spmm_64":
                M_raw = self._get_loaded_adata("raw").X
                y = np.asarray(M_raw @ bundle.W_all_64.astype(np.float64))
                return AdapterCallResult(
                    output=SpMMOutput(result=y, orientation="right"),
                    impl_detail=f"AnnData_raw.X ({self.sparse_fmt.upper()} int32) @ W_64",
                )

            if op_name == "transforms.tfidf_spmm_64":
                M_tf = self._ensure_tfidf_adata(bundle).X
                y = np.asarray(M_tf @ bundle.W_all_64.astype(np.float64))
                return AdapterCallResult(
                    output=SpMMOutput(result=y, orientation="right"),
                    impl_detail=(
                        f"pre-materialized float32 TF-IDF {self.sparse_fmt.upper()} @ W_64 "
                        f"(+{self._tfidf_extra_bytes / 1e6:.1f} MB, +{self._tfidf_materialize_s:.3f} s build)"
                    ),
                    extra_metrics={
                        "tfidf_materialize_s": self._tfidf_materialize_s,
                        "tfidf_extra_bytes": self._tfidf_extra_bytes,
                    },
                )

            if op_name == "transforms.tfidf_pca_50":
                a_tf = self._ensure_tfidf_adata(bundle)
                dt_str = "float32" if pca_gram_dtype == "float32" else "float64"
                np_dt = np.float32 if dt_str == "float32" else np.float64
                M_hvg = a_tf[:, bundle.hvg_indices].X.astype(np_dt, copy=False)
                k_pca = min(50, M_hvg.shape[0] - 1, M_hvg.shape[1] - 1)
                use_dask = _has_pkg("dask") and M_hvg.shape[0] >= 50_000 and self.threads > 1
                if use_dask:
                    import dask
                    import dask.array as da

                    rb = max(1, -(-M_hvg.shape[0] // (4 * self.threads)))
                    X_in: Any = da.from_array(sp.csr_matrix(M_hvg), chunks=(rb, M_hvg.shape[1]), asarray=False, fancy=False)
                    a_pca = ad.AnnData(X=X_in)
                    with dask.config.set(scheduler="threads", num_workers=self.threads):
                        sc.pp.pca(a_pca, n_comps=k_pca, svd_solver="covariance_eigh", zero_center=True, dtype=dt_str)
                        scores = np.asarray(
                            a_pca.obsm["X_pca"].compute()
                            if hasattr(a_pca.obsm["X_pca"], "compute")
                            else a_pca.obsm["X_pca"]
                        )
                        pcs = np.asarray(
                            a_pca.varm["PCs"].compute() if hasattr(a_pca.varm["PCs"], "compute") else a_pca.varm["PCs"]
                        )
                        var_pca = np.asarray(a_pca.uns["pca"]["variance"])
                    how_tf_pca = f"sc.pp.pca(pre-materialized TF-IDF, dtype={dt_str}, dask {self.threads}-thread)"
                else:
                    a_pca = ad.AnnData(X=M_hvg)
                    sc.pp.pca(a_pca, n_comps=k_pca, svd_solver="covariance_eigh", zero_center=True, dtype=dt_str)
                    scores = np.asarray(a_pca.obsm["X_pca"])
                    pcs = np.asarray(a_pca.varm["PCs"])
                    var_pca = np.asarray(a_pca.uns["pca"]["variance"])
                    how_tf_pca = f"sc.pp.pca(pre-materialized TF-IDF, dtype={dt_str})"
                svals = np.sqrt(np.maximum(var_pca, 0.0) * max(M_hvg.shape[0] - 1, 1))
                return AdapterCallResult(
                    output=PCAOutput(
                        scores=scores,
                        components=pcs.T,
                        variance=var_pca,
                        singular_values=svals,
                        gram_dtype_used=dt_str,
                    ),
                    impl_detail=how_tf_pca,
                    extra_metrics={
                        "tfidf_materialize_s": self._tfidf_materialize_s,
                        "tfidf_extra_bytes": self._tfidf_extra_bytes,
                    },
                )

            if op_name == "transforms.tfidf_lsi_wide_50":
                a_tf = self._ensure_tfidf_adata(bundle)
                wide_cols = bundle.wide_var_indices(25_000)
                M_wide = a_tf[:, wide_cols].X
                N_w, G_w = M_wide.shape
                k_lsi = min(50, N_w - 1, G_w - 1)
                col_mean = np.asarray(M_wide.sum(axis=0), dtype=np.float64).reshape(-1) / max(N_w, 1)
                l_sub = min(min(N_w, G_w), k_lsi + 15)
                rng_lsi = np.random.default_rng(0)
                omega = rng_lsi.standard_normal((G_w, l_sub))
                y_proj = np.asarray(M_wide @ omega, dtype=np.float64) - (col_mean @ omega)[None, :]
                q_mat, _ = scipy.linalg.qr(y_proj, mode="economic")
                for _ in range(5):
                    z_proj = np.asarray(M_wide.T @ q_mat, dtype=np.float64) - np.outer(col_mean, q_mat.sum(axis=0))
                    q_z, _ = scipy.linalg.qr(z_proj, mode="economic")
                    y_proj = np.asarray(M_wide @ q_z, dtype=np.float64) - (col_mean @ q_z)[None, :]
                    q_mat, _ = scipy.linalg.qr(y_proj, mode="economic")
                b_small = (np.asarray(M_wide.T @ q_mat, dtype=np.float64) - np.outer(col_mean, q_mat.sum(axis=0))).T
                u_hat, svals_all, vt_all = scipy.linalg.svd(b_small, full_matrices=False)
                u_lsi = q_mat @ u_hat[:, :k_lsi]
                svals = svals_all[:k_lsi]
                vt = vt_all[:k_lsi, :]
                scores = u_lsi * svals[None, :]
                var_lsi = (svals * svals) / max(N_w - 1, 1)
                return AdapterCallResult(
                    output=PCAOutput(
                        scores=scores,
                        components=vt,
                        variance=var_lsi,
                        singular_values=svals,
                        gram_dtype_used="randomized_f64",
                    ),
                    impl_detail=f"centered randomized SVD (pre-materialized TF-IDF wide {G_w} cols, n_iter=5)",
                    extra_metrics={
                        "tfidf_materialize_s": self._tfidf_materialize_s,
                        "tfidf_extra_bytes": self._tfidf_extra_bytes,
                    },
                )

            if op_name in ("transforms.clr_cell_spmm_64", "transforms.clr_feature_spmm_64"):
                is_cell = op_name == "transforms.clr_cell_spmm_64"
                M_clr = self._ensure_clr_adata(bundle, axis=1 if is_cell else 0).X
                y = np.asarray(M_clr @ bundle.W_all_64.astype(np.float64))
                mat_s = self._clr_cell_materialize_s if is_cell else self._clr_feat_materialize_s
                ext_b = self._clr_cell_extra_bytes if is_cell else self._clr_feat_extra_bytes
                return AdapterCallResult(
                    output=SpMMOutput(result=y, orientation="right"),
                    impl_detail=(
                        f"pre-materialized float32 CLR({'cell' if is_cell else 'feature'}) {self.sparse_fmt.upper()} @ W_64 "
                        f"(+{ext_b / 1e6:.1f} MB, +{mat_s:.3f} s build)"
                    ),
                    extra_metrics={"clr_materialize_s": mat_s, "clr_extra_bytes": ext_b},
                )

            if op_name == "transforms.control_subtract_pert_means":
                labels_g = params["labels"]
                n_groups_g = int(params["n_groups"])
                a_nrm = self._get_loaded_adata("norm")
                inc = np.flatnonzero((labels_g >= 0) & (labels_g < n_groups_g))
                M_sub = a_nrm.X[inc] if len(inc) < a_nrm.X.shape[0] else a_nrm.X
                lab_inc = labels_g[inc]
                n_cells = np.bincount(lab_inc, minlength=n_groups_g)[:n_groups_g].astype(np.int64)
                G_out = M_sub.shape[1]
                obs_tmp = pd.DataFrame(
                    {"g": pd.Categorical(lab_inc, categories=np.arange(n_groups_g, dtype=np.int32))},
                    index=pd.RangeIndex(len(lab_inc)).astype(str),
                )
                agg = sc.get.aggregate(ad.AnnData(X=M_sub, obs=obs_tmp), by="g", func=["mean", "var"], dof=0)
                gi = agg.obs["g"].astype(int).to_numpy() if "g" in agg.obs else agg.obs_names.astype(int).to_numpy()
                mean_full = np.zeros((n_groups_g, G_out), dtype=np.float64)
                var_full = np.zeros((n_groups_g, G_out), dtype=np.float64)
                v_m = agg.layers["mean"]
                v_v = agg.layers["var"]
                arr_m = np.nan_to_num(v_m.toarray() if sp.issparse(v_m) else np.asarray(v_m), nan=0.0)
                arr_v = np.nan_to_num(v_v.toarray() if sp.issparse(v_v) else np.asarray(v_v), nan=0.0)
                mean_full[gi] = arr_m - tstats["mu_ctrl32"][None, :]
                mean_full[n_cells == 0] = 0.0
                var_full[gi] = np.maximum(arr_v, 0.0)
                var_full[n_cells == 0] = 0.0
                return AdapterCallResult(
                    output=GroupedStatsOutput(
                        n_cells=n_cells, mode="norm_mean_var", nnz=None, mean=mean_full, var=var_full
                    ),
                    execution_kind="non_native",
                    impl_detail=(
                        f"algebraic sc.get.aggregate(mean,var) - mu_ntc "
                        f"(naive X_norm - mu_ntc densifies {naive_dense_gb:.2f} GB)"
                    ),
                    extra_metrics={"naive_dense_gb": naive_dense_gb},
                )

            if op_name == "transforms.control_subtract_spmm_64":
                M_n = self._get_loaded_adata("norm").X
                W64 = bundle.W_all_64.astype(np.float64)
                y = np.asarray(M_n @ W64) - (tstats["mu_ctrl32"] @ W64)[None, :]
                return AdapterCallResult(
                    output=SpMMOutput(result=y, orientation="right"),
                    execution_kind="non_native",
                    impl_detail=(
                        f"algebraic (X_norm @ W) - 1(mu_ctrl @ W) "
                        f"(naive X_norm - mu_ctrl densifies {naive_dense_gb:.2f} GB)"
                    ),
                    extra_metrics={"naive_dense_gb": naive_dense_gb},
                )

            if op_name == "transforms.zscore_spmm_64":
                M_n = self._get_loaded_adata("norm").X
                W64 = bundle.W_all_64.astype(np.float64)
                inv_std = 1.0 / tstats["std_g32"]
                y = np.asarray(M_n @ (W64 * inv_std[:, None])) - ((tstats["mu_g32"] * inv_std) @ W64)[None, :]
                return AdapterCallResult(
                    output=SpMMOutput(result=y, orientation="right"),
                    execution_kind="non_native",
                    impl_detail=(
                        f"algebraic X_norm @ (W/std_g) - 1((mu_g/std_g) @ W) "
                        f"(sc.pp.scale all features densifies {naive_dense_gb:.2f} GB)"
                    ),
                    extra_metrics={"sc_pp_scale_all_dense_gb": naive_dense_gb},
                )

            if op_name in ("transforms.control_subtract_batch_hvg", "transforms.zscore_batch_hvg"):
                batch_rows_t: list[np.ndarray] = params["batches"]
                hvg = bundle.hvg_indices
                is_z = op_name == "transforms.zscore_batch_hvg"
                mu_hvg_f32 = (tstats["mu_g32"] if is_z else tstats["mu_ctrl32"])[hvg].astype(np.float32)[None, :]
                inv_std_f32 = (
                    (1.0 / tstats["std_g32"][hvg]).astype(np.float32)[None, :] if is_z else None
                )
                cmap = build_col_map(bundle.n_vars, hvg) if self.gather_only else None

                sums_t: list[float] = []
                sample_dense: np.ndarray | None = None
                t0 = time.perf_counter()
                partial = False
                for bi, br in enumerate(batch_rows_t):
                    if self.gather_only:
                        sub_csr = gather_csr_rows(
                            self._get_loaded_adata("norm").X, br, cols=hvg, col_map=cmap, threads=self.threads
                        )
                    else:
                        sub_csr = self._slice_partial_rows(br, mode="norm", cols=hvg)
                    dense_b = sub_csr.toarray().astype(np.float32, copy=False)
                    dense_b -= mu_hvg_f32
                    if inv_std_f32 is not None:
                        dense_b *= inv_std_f32
                    sums_t.append(float(dense_b.sum(dtype=np.float64)))
                    if bi == 0:
                        sample_dense = dense_b
                    if deadline_s is not None and (time.perf_counter() - t0) > deadline_s:
                        partial = True
                        break
                consumer_s = time.perf_counter() - t0

                prod_s_t: float | None = None
                if not self._cold_mode_active and not partial:
                    tp0 = time.perf_counter()
                    for br in batch_rows_t:
                        if self.gather_only:
                            sc_p = gather_csr_rows(
                                self._get_loaded_adata("norm").X, br, cols=hvg, col_map=cmap, threads=self.threads
                            )
                        else:
                            sc_p = self._slice_partial_rows(br, mode="norm", cols=hvg)
                        db_p = sc_p.toarray().astype(np.float32, copy=False)
                        db_p -= mu_hvg_f32
                        if inv_std_f32 is not None:
                            db_p *= inv_std_f32
                    prod_s_t = time.perf_counter() - tp0

                scale_hvg_mb = float(bundle.n_obs * len(hvg) * 4) / (1024.0 * 1024.0)
                how_tb = (
                    "C11 pthread CSR gather + dense centering"
                    if self.gather_only
                    else (
                        f"backed {self.storage_backend} slice + dense {'Z-score' if is_z else 'centering'}"
                        if self.storage_backend != "mem"
                        else f"AnnData[batch, hvg].toarray() + {'Z-score' if is_z else 'centering'}"
                    )
                )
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
                    impl_detail=how_tb,
                    override_elapsed_s=consumer_s,
                    extra_metrics={"sc_pp_scale_hvg_dense_mb": scale_hvg_mb} if is_z else {},
                )

        # ---- de.* ----
        if op_name.startswith("de.wilcoxon_"):
            a_nrm = self._get_loaded_adata("norm")
            labels_w: np.ndarray = params["labels"]
            n_groups_w = int(params["n_groups"])
            ref_w = int(params["ref_group"])

            if op_name == "de.wilcoxon_pert_vs_rest":
                keep_m = (labels_w >= 0) & (labels_w != bundle.control_group)
                ref_str: str | None = None
            else:
                keep_m = labels_w >= 0
                ref_str = str(ref_w) if ref_w >= 0 else None

            if _has_pkg("illico"):
                import illico

                try:
                    from loguru import logger

                    logger.disable("illico")
                except Exception:
                    pass
                prev_tqdm = os.environ.get("TQDM_DISABLE")
                os.environ["TQDM_DISABLE"] = "1"
                try:
                    sub_lab = labels_w[keep_m]
                    present_cats = [str(g) for g in np.unique(sub_lab)]
                    obs_il = pd.DataFrame(
                        {"grp": pd.Categorical([str(g) for g in sub_lab], categories=present_cats)},
                        index=[f"c{i}" for i in range(len(sub_lab))],
                    )
                    X_il = a_nrm.X[keep_m] if not np.all(keep_m) else a_nrm.X
                    a_il = ad.AnnData(X=X_il, obs=obs_il)
                    df = illico.asymptotic_wilcoxon(
                        a_il,
                        is_log1p=True,
                        group_keys="grp",
                        reference=ref_str,
                        n_threads=self.threads,
                        use_continuity=False,
                        tie_correct=True,
                    )
                finally:
                    if prev_tqdm is None:
                        os.environ.pop("TQDM_DISABLE", None)
                    else:
                        os.environ["TQDM_DISABLE"] = prev_tqdm

                G = bundle.n_vars
                z_out = np.zeros((n_groups_w, G), dtype=np.float64)
                u_out = np.zeros((n_groups_w, G), dtype=np.float64)
                if len(df) > 0:
                    g_idx = df.index.get_level_values(0).astype(int).to_numpy()
                    f_idx = df.index.get_level_values(1).astype(int).to_numpy()
                    z_out[g_idx, f_idx] = df["z_score"].to_numpy(np.float64)
                    u_out[g_idx, f_idx] = df["statistic"].to_numpy(np.float64)
                return AdapterCallResult(
                    output=WilcoxonOutput(z_scores=z_out, u_stat=u_out, rank_precision="float32"),
                    execution_kind="native",
                    impl_detail=f"illico.asymptotic_wilcoxon(n_threads={self.threads})",
                )

            # Fallback when `illico` is absent: bounded-column-chunk `scipy.stats.rankdata` marked `scipy_fallback`
            from ..oracle import _exact_wilcoxon_cols

            G = bundle.n_vars
            X_sub = a_nrm.X[keep_m]
            gid_sub = labels_w[keep_m]
            z_out = np.zeros((n_groups_w, G), dtype=np.float64)
            u_out = np.zeros((n_groups_w, G), dtype=np.float64)
            c_step = max(1, min(256, (64 << 20) // max(X_sub.shape[0] * 16, 1)))
            eff_ref = -1 if op_name == "de.wilcoxon_pert_vs_rest" else ref_w
            for c0 in range(0, G, c_step):
                c1 = min(G, c0 + c_step)
                blk = X_sub[:, c0:c1].toarray().astype(np.float64)
                u_b, z_b = _exact_wilcoxon_cols(blk, gid_sub, n_groups_w, eff_ref)
                u_out[:, c0:c1] = u_b
                z_out[:, c0:c1] = z_b
            return AdapterCallResult(
                output=WilcoxonOutput(z_scores=z_out, u_stat=u_out, rank_precision="float32"),
                execution_kind="non_native",
                impl_detail="scipy_fallback (illico not installed)",
            )

        if op_name == "de.combinatorial_bitmask_2gene":
            from ..de_kernels import eval_comet_2gene_bitmasks, pack_bool_cols_u64, pack_bool_vec_u64

            M_raw = self._get_loaded_adata("raw").X
            cand_m = bundle.comet_candidate_indices(256)
            y_bool = bundle.cluster == 0
            if not np.any(y_bool) and bundle.n_obs > 0:
                y_bool = bundle.cluster == int(bundle.cluster[0])
            bool_nm = M_raw[:, cand_m].toarray() > 0
            masks_u64 = pack_bool_cols_u64(bool_nm)
            c_mask_u64 = pack_bool_vec_u64(y_bool)
            tp_pp, pos_pp, min_z = eval_comet_2gene_bitmasks(masks_u64, c_mask_u64, bundle.n_obs, int(y_bool.sum()))
            return AdapterCallResult(
                output=Combinatorial2GeneOutput(cand_cols=cand_m, tp_pp=tp_pp, pos_pp=pos_pp, min_z=min_z),
                impl_detail=f"AnnData_raw.X[:, cand_M] ({self.sparse_fmt.upper()}) -> uint64[M, ceil(N/64)] AND + popcount (4 gates)",
            )

        if op_name == "de.sparse_hist_split_256":
            from ..de_kernels import build_sparse_hist_256

            hvg_hs = bundle.hvg_indices
            M_hvg = self._get_loaded_adata("norm")[:, hvg_hs].X
            y_pos_hs = bundle.cluster == 0
            if not np.any(y_pos_hs) and bundle.n_obs > 0:
                y_pos_hs = bundle.cluster == int(bundle.cluster[0])
            hist_cnt, hist_pos, gain = build_sparse_hist_256(M_hvg, y_pos_hs)
            return AdapterCallResult(
                output=SparseHistSplitOutput(cols=hvg_hs, gini_gain=gain, hist_cnt=hist_cnt, hist_pos=hist_pos),
                impl_detail=f"AnnData.X[:, hvg] ({self.sparse_fmt.upper()}) nonzero 256-bin histogram + O(1) zero-bin subtraction",
            )

        if op_name == "de.hurdle_mast_ols":
            from ..de_kernels import build_mast_vech, solve_mast_ols_from_packed

            hvg_hm = bundle.hvg_indices
            M_hvg = self._get_loaded_adata("norm")[:, hvg_hm].X
            Z_hm = bundle.mast_design_matrix()
            U_vech, tri_i, tri_j = build_mast_vech(Z_hm)
            cls_sp = sp.csr_matrix if sp.isspmatrix_csr(M_hvg) else sp.csc_matrix
            B_ind = cls_sp(
                (np.ones(len(M_hvg.data), dtype=np.float64), M_hvg.indices, M_hvg.indptr),
                shape=M_hvg.shape,
                copy=False,
            )
            G_packed = np.asarray(B_ind.T @ U_vech, dtype=np.float64)
            B_rhs = np.asarray(M_hvg.T @ Z_hm, dtype=np.float64)
            score_p1, beta_p2 = solve_mast_ols_from_packed(G_packed, B_rhs, tri_i, tri_j)
            return AdapterCallResult(
                output=HurdleMASTOutput(cols=hvg_hm, score_part1=score_p1, beta_part2=beta_p2),
                impl_detail=f"vectorized {self.sparse_fmt.upper()} (X_hvg > 0).T @ vech(ZZ^T) + X_hvg.T @ Z + batched 5x5 solve",
            )

        if op_name == "de.nb_irls_weighted_step":
            from ..de_kernels import nb_irls_scipy_sparse

            cols_nb, Z_nb, s_off, Beta0, alpha0 = bundle.nb_irls_inputs(512)
            M_sub_nb = self._get_loaded_adata("raw")[:, cols_nb].X
            beta_grad, theta_score = nb_irls_scipy_sparse(M_sub_nb, Z_nb, s_off, Beta0, alpha0)
            return AdapterCallResult(
                output=NBIRLSOutput(cols=cols_nb, beta_grad=beta_grad, theta_score=theta_score),
                impl_detail=f"4k-row blocked {self.sparse_fmt.upper()} zero/nonzero split + scipy.special.digamma on nonzeros",
            )

        # ---- feature_read.* & diagnostic.all_features_blocks_256 ----
        if op_name.startswith("feature_read."):
            cols_f: np.ndarray = params["cols"]
            if op_name == "feature_read.markers_64_sparse_raw":
                csc_f = self._slice_partial_cols(cols_f, mode="raw", dense=False)
                assert sp.isspmatrix_csc(csc_f)
                return AdapterCallResult(
                    output=FeatureReadOutput(cols=cols_f, mode="raw", sparse_csc=csc_f),
                    impl_detail=f"{self.storage_backend} {self.sparse_fmt.upper()} column slice (sparse)",
                )
            dense_f = self._slice_partial_cols(cols_f, mode="norm", dense=True)
            assert isinstance(dense_f, np.ndarray)
            return AdapterCallResult(
                output=FeatureReadOutput(cols=cols_f, mode="norm", dense=dense_f),
                impl_detail=f"{self.storage_backend} {self.sparse_fmt.upper()} column slice (dense)",
            )

        if op_name == "diagnostic.all_features_blocks_256":
            G = bundle.n_vars
            total_b = (G + 255) // 256
            b_sums: list[float] = []
            samp_csc: sp.csc_matrix | None = None
            samp_cols: np.ndarray | None = None
            t0 = time.perf_counter()
            partial = False
            for bi, c0 in enumerate(range(0, G, 256)):
                cols_b = np.arange(c0, min(G, c0 + 256), dtype=np.int64)
                csc_b = self._slice_partial_cols(cols_b, mode="norm", dense=False)
                assert sp.isspmatrix_csc(csc_b)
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
                impl_detail=f"{self.storage_backend} {self.sparse_fmt.upper()} 256-column blocks",
            )

        raise UnsupportedOperationError(f"{self.name} does not support {op_name!r}")


# ---------------------------------------------------------------------------
# Concrete Adapter Subclasses (7 Systems)
# ---------------------------------------------------------------------------


class CSRMemAdapter(_SciPyAnnDataBase):
    name = "csr-mem"
    family = "csr"
    in_memory_only = True
    sparse_fmt = "csr"
    storage_backend = "mem"


class CSRGatherAdapter(_SciPyAnnDataBase):
    name = "csr-gather"
    family = "csr"
    in_memory_only = True
    sparse_fmt = "csr"
    storage_backend = "mem"
    gather_only = True


class CSRH5ADAdapter(_SciPyAnnDataBase):
    name = "csr-h5ad"
    family = "csr"
    in_memory_only = False
    sparse_fmt = "csr"
    storage_backend = "h5ad"


class CSRZarrAdapter(_SciPyAnnDataBase):
    name = "csr-zarr"
    family = "csr"
    in_memory_only = False
    sparse_fmt = "csr"
    storage_backend = "zarr"


class CSCMemAdapter(_SciPyAnnDataBase):
    name = "csc-mem"
    family = "csc"
    in_memory_only = True
    sparse_fmt = "csc"
    storage_backend = "mem"


class CSCH5ADAdapter(_SciPyAnnDataBase):
    name = "csc-h5ad"
    family = "csc"
    in_memory_only = False
    sparse_fmt = "csc"
    storage_backend = "h5ad"


class CSCZarrAdapter(_SciPyAnnDataBase):
    name = "csc-zarr"
    family = "csc"
    in_memory_only = False
    sparse_fmt = "csc"
    storage_backend = "zarr"
