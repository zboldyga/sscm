"""Deterministic benchmark dataset bundles, synthetic modality generators, and query/batch samplers."""

from __future__ import annotations

import json
import os
from collections.abc import Iterator
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Literal

import numpy as np
import pandas as pd
import scipy.sparse as sp

from .entropy import compute_entropy_floor

ModalityType = Literal["screen", "atlas", "atac", "spatial", "subcellular"]

MODALITIES: tuple[ModalityType, ...] = ("atlas", "atac", "screen", "spatial", "subcellular")

_MODALITY_ALIASES: dict[str, ModalityType] = {
    "screen": "screen",
    "perturb": "screen",
    "atlas": "atlas",
    "scrna": "atlas",
    "atac": "atac",
    "scatac": "atac",
    "spatial": "spatial",
    "subcellular": "subcellular",
    "subcellular_wide": "subcellular",
    "ultrasparse_wide": "subcellular",
    "visium_hd": "subcellular",
}

# Canonical `(n_obs, n_vars)` dimensions per scale preset & modality:
# - `mini`: unit-test / smoke-verification scale (`subcellular` uses 2048x2048 so `choose_tile_rows` -> `tile_rows >= 16`)
# - `smoke`: fast developer / CI 5-modality regression cohort (~30-60s end-to-end with `--preset quick`)
# - `quick`: laptop / pre-release multi-modality cohort with wide 65,536-col `tile_rows > 1` subcellular matrix
COHORT_SCALE_PRESETS: dict[str, dict[ModalityType, tuple[int, int]]] = {
    "mini": {
        "atlas": (320, 256),
        "atac": (320, 512),
        "screen": (320, 256),
        "spatial": (384, 128),
        "subcellular": (2_048, 2_048),
    },
    "smoke": {
        "atlas": (12_000, 4_096),
        "atac": (10_000, 16_384),
        "screen": (12_000, 4_096),
        "spatial": (16_000, 512),
        "subcellular": (16_384, 50_000),
    },
    "quick": {
        "atlas": (25_000, 8_192),
        "atac": (20_000, 25_000),
        "screen": (25_000, 8_192),
        "spatial": (32_000, 1_000),
        "subcellular": (32_768, 65_536),
    },
}


def normalize_modality(modality: str) -> ModalityType:
    key = str(modality).strip().lower().replace("-", "_")
    if key not in _MODALITY_ALIASES:
        valid = ", ".join((*MODALITIES, "ultrasparse_wide", "subcellular_wide"))
        raise ValueError(f"Unknown modality {modality!r}; expected one of: {valid}")
    return _MODALITY_ALIASES[key]


@dataclass
class DatasetBundle:
    """Prepared on-disk benchmark dataset bundle with deterministic inputs, labels, and entropy floor."""

    root: Path
    meta: dict[str, Any]
    size_factors: np.ndarray  # float64[N]
    hvg_indices: np.ndarray  # int64[n_hvg]
    marker_indices: np.ndarray  # int64[n_markers]
    mt_indices: np.ndarray  # int64[n_mt]
    single_high_col: int
    single_med_col: int
    single_low_col: int
    W_all_64: np.ndarray  # float32[G, 64]
    U_all_64: np.ndarray  # float32[N, 64]
    sample_block: np.ndarray  # int32[N]
    cluster: np.ndarray  # int32[N]
    perturbation: np.ndarray  # int32[N] (-1 if no perturbations)
    donor_celltype: np.ndarray  # int32[N] (-1 if no donor_celltype)
    pathway_W: sp.csc_matrix  # float64[G, n_pathways]
    _transform_stats_cache: dict[str, np.ndarray] | None = None
    _rollup_cache: sp.csc_matrix | None = None
    _spatial_graph_cache: sp.csr_matrix | None = None
    _mod2_sf_cache: np.ndarray | None = None
    _u_all_192_cache: np.ndarray | None = None
    _overlapping_nhood_cache: sp.csr_matrix | None = None
    _comet_cand_cache: np.ndarray | None = None
    _mast_design_cache: np.ndarray | None = None
    _nb_irls_cache: tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray] | None = None

    @property
    def name(self) -> str:
        return str(self.meta.get("name", self.root.name))

    @property
    def n_obs(self) -> int:
        return int(self.meta["n_obs"])

    @property
    def n_vars(self) -> int:
        return int(self.meta["n_vars"])

    @property
    def nnz(self) -> int:
        return int(self.meta["nnz"])

    @property
    def modality(self) -> str:
        return str(self.meta.get("modality", "atlas"))

    @property
    def has_perturbations(self) -> bool:
        return bool(self.meta.get("has_perturbations", False))

    @property
    def has_donor_celltype(self) -> bool:
        return bool(self.meta.get("has_donor_celltype", False))

    @property
    def has_paired_modality(self) -> bool:
        return (self.root / "X_mod2.indptr.npy").is_file()

    @property
    def n_vars_mod2(self) -> int:
        if "n_vars_mod2" in self.meta:
            return int(self.meta["n_vars_mod2"])
        if not self.has_paired_modality:
            return 0
        m2 = self.load_mod2_csr(mmap=True)
        return int(m2.shape[1])

    @property
    def nnz_mod2(self) -> int:
        if "nnz_mod2" in self.meta:
            return int(self.meta["nnz_mod2"])
        if not self.has_paired_modality:
            return 0
        ip = np.load(self.root / "X_mod2.indptr.npy", mmap_mode="r")
        val = int(ip[-1])
        del ip
        return val

    @property
    def mod2_size_factors(self) -> np.ndarray:
        if self._mod2_sf_cache is not None:
            return self._mod2_sf_cache
        sf_path = self.root / "mod2_size_factors.npy"
        if sf_path.is_file():
            self._mod2_sf_cache = np.load(sf_path).astype(np.float64, copy=False)
        else:
            m2 = self.load_mod2_csr(mmap=False)
            self._mod2_sf_cache = np.asarray(m2.sum(axis=1)).reshape(-1).astype(np.float64)
        return self._mod2_sf_cache

    def load_mod2_csr(self, *, mmap: bool = False) -> sp.csr_matrix:
        use_mmap = mmap and (os.name != "nt" or self.nnz_mod2 >= 50_000_000)
        mode = "r" if use_mmap else None
        indptr = np.asarray(np.load(self.root / "X_mod2.indptr.npy", mmap_mode=mode), dtype=np.int64)
        indices = np.load(self.root / "X_mod2.indices.npy", mmap_mode=mode)
        data = np.load(self.root / "X_mod2.data.npy", mmap_mode=mode)
        if use_mmap:
            indices = np.asarray(indices)
            data = np.asarray(data)
        elif data.dtype.kind == "f":
            max_v = float(data.max()) if len(data) > 0 else 0.0
            data = np.rint(data).astype(np.int32 if max_v <= 0x7FFFFFFF else np.int64)
        n_vars2 = int(self.meta.get("n_vars_mod2", int(indices.max(initial=-1)) + 1))
        csr = sp.csr_matrix((data, indices, indptr), shape=(self.n_obs, n_vars2))
        csr.sort_indices()
        return csr

    def iter_mod2_csr_chunks(self, chunk_rows: int = 10_000) -> Iterator[sp.csr_matrix]:
        indptr = np.load(self.root / "X_mod2.indptr.npy", mmap_mode="r")
        indices = np.load(self.root / "X_mod2.indices.npy", mmap_mode="r")
        data = np.load(self.root / "X_mod2.data.npy", mmap_mode="r")
        try:
            N = self.n_obs
            G2 = self.n_vars_mod2
            if N == 0:
                yield sp.csr_matrix((0, G2), dtype=np.int32)
                return
            for r0 in range(0, N, chunk_rows):
                r1 = min(r0 + chunk_rows, N)
                p0, p1 = int(indptr[r0]), int(indptr[r1])
                sub_ip = np.asarray(indptr[r0 : r1 + 1], dtype=np.int64) - p0
                sub_idx = np.array(indices[p0:p1], copy=True)
                sub_dat = np.array(data[p0:p1], copy=True)
                if sub_dat.dtype.kind == "f":
                    max_v = float(sub_dat.max()) if len(sub_dat) > 0 else 0.0
                    sub_dat = np.rint(sub_dat).astype(np.int32 if max_v <= 0x7FFFFFFF else np.int64)
                if p1 - p0 < 0x7FFFFFFF and sub_idx.dtype != np.int32:
                    sub_idx = sub_idx.astype(np.int32)
                    sub_ip = sub_ip.astype(np.int32)
                yield sp.csr_matrix((sub_dat, sub_idx, sub_ip), shape=(r1 - r0, G2))
        finally:
            for arr in (indptr, indices, data):
                mm = getattr(arr, "_mmap", None)
                if mm is not None:
                    try:
                        mm.close()
                    except Exception:
                        pass
            del indptr, indices, data

    def rollup_matrix(self) -> sp.csc_matrix:
        """Deterministic sparse feature-rollup mapping `M_rollup: float32[G, G_out]` (~10:1 aggregation).

        Models scATAC Gene Activity (`peaks/tiles -> genes`), Long-read `isoform -> gene`,
        16S `ASV -> taxon`, and scCNV `20 kb -> 1 Mb` window re-binning.
        """
        if self._rollup_cache is not None:
            return self._rollup_cache
        G = self.n_vars
        G_out = min(2048, max(16, G // 10))
        G_out = min(G_out, max(G, 1))
        rng = np.random.default_rng(int(self.meta.get("seed", 2026)) + 31337 + G)
        # Primary genomic/taxonomic block assignment + 25% overlapping secondary enhancer/isoform weight
        primary_col = (np.arange(G, dtype=np.int64) * G_out) // max(G, 1)
        rows_list = [np.arange(G, dtype=np.int32)]
        cols_list = [primary_col.astype(np.int32)]
        vals_list = [rng.uniform(0.5, 1.0, size=G).astype(np.float32)]
        if G_out >= 4:
            sec_mask = rng.random(G) < 0.25
            sec_r = np.flatnonzero(sec_mask).astype(np.int32)
            if len(sec_r) > 0:
                sec_c = ((primary_col[sec_r] + 1) % G_out).astype(np.int32)
                sec_v = rng.uniform(0.15, 0.5, size=len(sec_r)).astype(np.float32)
                rows_list.append(sec_r)
                cols_list.append(sec_c)
                vals_list.append(sec_v)
        M = sp.coo_matrix(
            (np.concatenate(vals_list), (np.concatenate(rows_list), np.concatenate(cols_list))),
            shape=(G, G_out),
            dtype=np.float32,
        ).tocsc()
        M.sum_duplicates()
        M.sort_indices()
        self._rollup_cache = M
        return M

    def spatial_graph(self, k: int = 10) -> sp.csr_matrix:
        """Deterministic symmetric sparse spatial/kNN neighbor graph `W_graph: float64[N, N]` (~`k` edges/cell).

        Connects each observation to local neighbors within its spatial/cluster domain (emulating 2D spatial
        tissue adjacency / kNN graph even when matrix rows are shuffled), with zero diagonal and `W == W.T`.
        """
        if self._spatial_graph_cache is not None:
            return self._spatial_graph_cache
        N = self.n_obs
        if N <= 1:
            self._spatial_graph_cache = sp.csr_matrix((N, N), dtype=np.float64)
            return self._spatial_graph_cache
        k_eff = min(max(2, int(k)), N - 1)
        half_k = max(1, k_eff // 2)
        # Order cells by (cluster, sample_block, original index) so neighbors share biological/spatial niches
        order = np.lexsort((np.arange(N, dtype=np.int64), self.sample_block.astype(np.int64), self.cluster.astype(np.int64)))
        rows_l: list[np.ndarray] = []
        cols_l: list[np.ndarray] = []
        for off in range(1, half_k + 1):
            u = order[:-off]
            v = order[off:]
            rows_l.append(u)
            cols_l.append(v)
            rows_l.append(v)
            cols_l.append(u)
        # Add 1 wrap-around ring offset so endpoints also have full degree
        if N > half_k + 1:
            u_w = order[-half_k:]
            v_w = order[:half_k]
            rows_l.append(u_w)
            cols_l.append(v_w)
            rows_l.append(v_w)
            cols_l.append(u_w)
        rr = np.concatenate(rows_l).astype(np.int32)
        cc = np.concatenate(cols_l).astype(np.int32)
        vv = np.full(len(rr), 1.0 / float(2 * half_k), dtype=np.float64)
        W = sp.coo_matrix((vv, (rr, cc)), shape=(N, N), dtype=np.float64).tocsr()
        W.sum_duplicates()
        W.setdiag(0.0)
        W.eliminate_zeros()
        # Symmetrize exactly so W == W.T (`d_in == d_out`)
        W = (0.5 * (W + W.T)).tocsr()
        W.sort_indices()
        self._spatial_graph_cache = W
        return W

    def overlapping_nhood_matrix(self, nhoods_per_cell: int = 10) -> sp.csr_matrix:
        """Deterministic sparse binary `A_T: float64[K_agg, N]` (`nnz(A_T) ≈ 10 * N`) for `linalg.overlapping_group_spgemm`.

        Models overlapping `(neighborhood x group)` cell assignments (`miloDE` / `pertpy` / `SCEPTRE`), where
        `K_agg = min(512, max(32, N // 25))` (clamped to `N` if `N < 32`) and each cell belongs to `~10`
        distinct overlapping neighborhoods.
        """
        if self._overlapping_nhood_cache is not None:
            return self._overlapping_nhood_cache
        N = self.n_obs
        if N <= 0:
            self._overlapping_nhood_cache = sp.csr_matrix((0, 0), dtype=np.float64)
            return self._overlapping_nhood_cache
        k_agg = min(512, max(min(32, N), N // 25))
        m_deg = min(max(1, int(nhoods_per_cell)), k_agg)
        rng = np.random.default_rng(int(self.meta.get("seed", 2026)) + 42_101 + N)

        order = np.lexsort(
            (np.arange(N, dtype=np.int64), self.sample_block.astype(np.int64), self.cluster.astype(np.int64))
        )
        rank = np.empty(N, dtype=np.int64)
        rank[order] = np.arange(N, dtype=np.int64)
        base_k = (rank * k_agg) // max(N, 1)

        if k_agg <= m_deg:
            nhood_cols = np.broadcast_to(np.arange(k_agg, dtype=np.int32)[None, :], (N, k_agg)).copy()
        elif k_agg == m_deg + 1:
            nhood_cols = ((base_k[:, None] + np.arange(m_deg, dtype=np.int64)[None, :]) % k_agg).astype(np.int32)
        else:
            m_local = max(1, m_deg - 2)
            loc_offs = np.arange(m_local, dtype=np.int64)[None, :]
            rem_span = k_agg - m_local
            if m_deg - m_local == 2 and rem_span >= 2:
                mid = m_local + rem_span // 2
                b1 = rng.integers(m_local, mid, size=(N, 1), dtype=np.int64)
                b2 = rng.integers(mid, k_agg, size=(N, 1), dtype=np.int64)
                all_offs = np.concatenate([ np.broadcast_to(loc_offs, (N, m_local)), b1, b2 ], axis=1)
            else:
                extra = np.arange(m_local, m_deg, dtype=np.int64)[None, :]
                all_offs = np.broadcast_to(np.concatenate([loc_offs, extra], axis=1), (N, m_deg))
            nhood_cols = ((base_k[:, None] + all_offs) % k_agg).astype(np.int32)

        cell_ids = np.repeat(np.arange(N, dtype=np.int32), nhood_cols.shape[1])
        grp_ids = nhood_cols.ravel()
        vals = np.ones(len(grp_ids), dtype=np.float64)
        A_T = sp.coo_matrix((vals, (grp_ids, cell_ids)), shape=(k_agg, N), dtype=np.float64).tocsr()
        A_T.sum_duplicates()
        A_T.data[:] = 1.0
        A_T.sort_indices()
        self._overlapping_nhood_cache = A_T
        return A_T

    def comet_candidate_indices(self, max_m: int = 256) -> np.ndarray:
        """Return sorted `int64[M]` (`M = min(max_m, G)`) candidate marker/HVG indices for `de.combinatorial_bitmask_2gene`."""
        if self._comet_cand_cache is not None and len(self._comet_cand_cache) == min(max_m, self.n_vars):
            return self._comet_cand_cache
        G = self.n_vars
        m_eff = min(int(max_m), G)
        if m_eff <= 0:
            return np.zeros(0, dtype=np.int64)
        # Prioritize marker_indices + evenly spaced hvg_indices so top candidates span markers & HVGs
        mrk = np.unique(self.marker_indices)
        if len(mrk) >= m_eff:
            cand = np.sort(mrk[:m_eff]).astype(np.int64)
        else:
            rem_hvg = np.setdiff1d(self.hvg_indices, mrk, assume_unique=False)
            need = m_eff - len(mrk)
            if len(rem_hvg) >= need:
                take_pos = np.linspace(0, len(rem_hvg) - 1, need, dtype=np.int64)
                cand = np.sort(np.concatenate([mrk, rem_hvg[take_pos]])).astype(np.int64)
            else:
                base_u = np.union1d(mrk, rem_hvg)
                still_need = m_eff - len(base_u)
                other = np.setdiff1d(np.arange(G, dtype=np.int64), base_u, assume_unique=True)
                take_o = np.linspace(0, len(other) - 1, still_need, dtype=np.int64)
                cand = np.sort(np.concatenate([base_u, other[take_o]])).astype(np.int64)
        self._comet_cand_cache = cand
        return cand

    def mast_design_matrix(self) -> np.ndarray:
        """Return deterministic cell design matrix `Z: float64[N, 5]` (intercept, centered CDR, 3 cluster indicators)."""
        if self._mast_design_cache is not None:
            return self._mast_design_cache
        N, G = self.n_obs, self.n_vars
        indptr = np.load(self.root / "X.indptr.npy", mmap_mode="r")
        try:
            row_nnz = np.diff(np.asarray(indptr, dtype=np.int64)).astype(np.float64)
        finally:
            mm = getattr(indptr, "_mmap", None)
            if mm is not None:
                try:
                    mm.close()
                except Exception:
                    pass
            del indptr
        cdr = row_nnz / float(max(G, 1))
        cdr_std = float(cdr.std())
        cdr_c = (cdr - float(cdr.mean())) / (cdr_std if cdr_std > 1e-12 else 1.0)

        c_cols: list[np.ndarray] = []
        for cid in (1, 2, 3):
            ind_c = (self.cluster == cid).astype(np.float64)
            if not np.any(ind_c) and N > 0:
                ind_c = ((np.arange(N) % (cid + 2)) == 0).astype(np.float64)
            c_cols.append(ind_c)

        Z = np.ascontiguousarray(np.column_stack([np.ones(N, dtype=np.float64), cdr_c, *c_cols]), dtype=np.float64)
        self._mast_design_cache = Z
        return Z

    def nb_irls_inputs(
        self, max_m: int = 512
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
        """Return deterministic `(cols_nb[M], Z_nb[N, 4], s_off[N], Beta0[4, M], alpha0[M])` for `de.nb_irls_weighted_step`."""
        m_eff = min(int(max_m), len(self.hvg_indices))
        if self._nb_irls_cache is not None and len(self._nb_irls_cache[0]) == m_eff:
            return self._nb_irls_cache
        N = self.n_obs
        cols_nb = np.ascontiguousarray(self.hvg_indices[:m_eff], dtype=np.int64)
        rng = np.random.default_rng(int(self.meta.get("seed", 2026)) + 77_512 + N + m_eff)

        sf = np.asarray(self.size_factors, dtype=np.float64)
        pos_sf = sf[sf > 0.0]
        med_sf = float(np.median(pos_sf)) if len(pos_sf) > 0 else 1e4
        s_off = np.ascontiguousarray(np.clip(sf / max(med_sf, 1.0), 0.05, 20.0), dtype=np.float64)

        log_sf = np.log1p(np.maximum(sf, 0.0))
        lsf_std = float(log_sf.std())
        lsf_z = (log_sf - float(log_sf.mean())) / (lsf_std if lsf_std > 1e-12 else 1.0)
        c0_ind = (self.cluster == 0).astype(np.float64)
        cov_smooth = np.clip(rng.standard_normal(N), -3.5, 3.5)
        Z_nb = np.ascontiguousarray(
            np.column_stack([np.ones(N, dtype=np.float64), lsf_z, c0_ind, cov_smooth]),
            dtype=np.float64,
        )

        Beta0 = np.empty((4, m_eff), dtype=np.float64)
        Beta0[0] = -2.5
        Beta0[1:] = rng.normal(loc=0.0, scale=0.2, size=(3, m_eff))
        Beta0 = np.ascontiguousarray(Beta0, dtype=np.float64)
        alpha0 = np.ascontiguousarray(rng.uniform(0.2, 1.2, size=m_eff), dtype=np.float64)

        self._nb_irls_cache = (cols_nb, Z_nb, s_off, Beta0, alpha0)
        return self._nb_irls_cache

    def wide_var_indices(self, max_features: int = 25_000) -> np.ndarray:
        """Return sorted top-`min(G, max_features)` variable feature indices for wide TF-IDF LSI / PCA."""
        tstats = self.transform_stats()
        wv = tstats.get("wide_var_indices")
        if wv is not None and len(wv) == min(self.n_vars, max_features):
            return wv
        eff = min(self.n_vars, int(max_features))
        return np.sort(np.argsort(tstats["std_g64"], kind="stable")[-eff:]).astype(np.int64)

    @property
    def U_all_192(self) -> np.ndarray:
        """Deterministic wide left-projection basis `float32[N, 192]` (`K = 192 > 128` multi-panel regime)."""
        if self._u_all_192_cache is None:
            seed_192 = int(self.meta.get("seed", 2026)) + 19_201 + self.n_obs
            rng = np.random.default_rng(seed_192)
            self._u_all_192_cache = rng.standard_normal((self.n_obs, 192), dtype=np.float32)
        return self._u_all_192_cache

    def stage_source_h5ad(self, dst_path: Path, *, chunk_rows: int = 10_000) -> tuple[Path, int]:
        """Stage an uncompressed CSR `.h5ad` in `O(1 chunk)` memory for `storage.convert_h5ad`."""
        import anndata as ad
        import h5py

        raw_csr_bytes = int(self.nnz * 8 + (self.n_obs + 1) * 8)
        if dst_path.is_file():
            return dst_path, raw_csr_bytes
        dst_path.parent.mkdir(parents=True, exist_ok=True)
        N, G, nnz = self.n_obs, self.n_vars, self.nnz
        ip_dt = np.int32 if nnz <= 0x7FFFFFFF else np.int64
        idx_dt = np.int32 if G <= 0x7FFFFFFF else np.int64
        with h5py.File(dst_path, "w") as f:
            f.attrs["encoding-type"] = "anndata"
            f.attrs["encoding-version"] = "0.1.0"
            ad.io.write_elem(f, "obs", self.make_obs_df())
            ad.io.write_elem(f, "var", self.make_var_df())
            xg = f.create_group("X")
            xg.attrs["encoding-type"] = "csr_matrix"
            xg.attrs["encoding-version"] = "0.1.0"
            xg.attrs["shape"] = np.array([N, G], dtype=np.int64)
            ds_ip = xg.create_dataset("indptr", shape=(N + 1,), dtype=ip_dt)
            ds_idx = xg.create_dataset("indices", shape=(nnz,), dtype=idx_dt)
            ds_dat = xg.create_dataset("data", shape=(nnz,), dtype=np.int32)
            ds_ip[0] = 0
            r_pos = 0
            v_pos = 0
            for ch in self.iter_csr_chunks(chunk_rows):
                nr = ch.shape[0]
                cn = int(ch.nnz)
                ds_ip[r_pos + 1 : r_pos + nr + 1] = ch.indptr[1 : nr + 1].astype(ip_dt) + v_pos
                if cn > 0:
                    ds_idx[v_pos : v_pos + cn] = ch.indices[:cn].astype(idx_dt, copy=False)
                    ds_dat[v_pos : v_pos + cn] = ch.data[:cn].astype(np.int32, copy=False)
                r_pos += nr
                v_pos += cn
        return dst_path, raw_csr_bytes

    @property
    def n_clusters(self) -> int:
        return int(self.meta["n_clusters"])

    @property
    def n_perturbations(self) -> int:
        return int(self.meta.get("n_perturbations", 0))

    @property
    def control_group(self) -> int:
        return int(self.meta.get("control_group", 0))

    @property
    def n_donor_celltypes(self) -> int:
        return int(self.meta.get("n_donor_celltypes", 0))

    @property
    def level2_floor_bits_per_nnz(self) -> float:
        ef = self.meta.get("entropy_floor", {})
        val = float(ef.get("level_2_feature_plus_depth", 0.0))
        if val > 0.0:
            return val
        eb = self.meta.get("entropy_bits", {})
        if isinstance(eb, dict) and eb.get("total") and self.nnz > 0:
            return float(eb["total"]) / float(self.nnz)
        return 0.0

    def count_rows_nnz(self, rows: np.ndarray) -> int:
        """Count nonzeros in `rows` by reading only `X.indptr.npy` (O(len(rows)), zero data/indices load)."""
        indptr = np.load(self.root / "X.indptr.npy", mmap_mode="r")
        try:
            r = np.asarray(rows, dtype=np.int64)
            if len(r) == 0:
                return 0
            return int(np.sum(np.asarray(indptr[r + 1], dtype=np.int64) - np.asarray(indptr[r], dtype=np.int64)))
        finally:
            mm = getattr(indptr, "_mmap", None)
            if mm is not None:
                try:
                    mm.close()
                except Exception:
                    pass
            del indptr

    def load_csr(self, *, mmap: bool = False) -> sp.csr_matrix:
        # On Windows, holding open `np.memmap` views prevents temporary directory cleanup; load cleanly unless huge.
        use_mmap = mmap and (os.name != "nt" or self.nnz >= 50_000_000)
        mode = "r" if use_mmap else None
        indptr = np.load(self.root / "X.indptr.npy", mmap_mode=mode)
        indices = np.load(self.root / "X.indices.npy", mmap_mode=mode)
        data = np.load(self.root / "X.data.npy", mmap_mode=mode)
        indptr = np.asarray(indptr, dtype=np.int64)
        if use_mmap:
            indices = np.asarray(indices)
            data = np.asarray(data)
        elif data.dtype.kind == "f":
            max_v = float(data.max()) if len(data) > 0 else 0.0
            data = np.rint(data).astype(np.int32 if max_v <= 0x7FFFFFFF else np.int64)
        return sp.csr_matrix((data, indices, indptr), shape=(self.n_obs, self.n_vars))

    def iter_csr_chunks(self, chunk_rows: int = 10_000) -> Iterator[sp.csr_matrix]:
        """Stream 10,000-row CSR count chunks from memory-mapped `.npy` arrays without full-matrix load."""
        indptr = np.load(self.root / "X.indptr.npy", mmap_mode="r")
        indices = np.load(self.root / "X.indices.npy", mmap_mode="r")
        data = np.load(self.root / "X.data.npy", mmap_mode="r")
        try:
            N, G = self.n_obs, self.n_vars
            if N == 0:
                yield sp.csr_matrix((0, G), dtype=np.int32)
                return
            for r0 in range(0, N, chunk_rows):
                r1 = min(r0 + chunk_rows, N)
                p0, p1 = int(indptr[r0]), int(indptr[r1])
                sub_ip = np.asarray(indptr[r0 : r1 + 1], dtype=np.int64) - p0
                sub_idx = np.array(indices[p0:p1], copy=True)
                sub_dat = np.array(data[p0:p1], copy=True)
                if sub_dat.dtype.kind == "f":
                    max_v = float(sub_dat.max()) if len(sub_dat) > 0 else 0.0
                    sub_dat = np.rint(sub_dat).astype(np.int32 if max_v <= 0x7FFFFFFF else np.int64)
                if p1 - p0 < 0x7FFFFFFF and sub_idx.dtype != np.int32:
                    sub_idx = sub_idx.astype(np.int32)
                    sub_ip = sub_ip.astype(np.int32)
                yield sp.csr_matrix((sub_dat, sub_idx, sub_ip), shape=(r1 - r0, G))
        finally:
            for arr in (indptr, indices, data):
                mm = getattr(arr, "_mmap", None)
                if mm is not None:
                    try:
                        mm.close()
                    except Exception:
                        pass
            del indptr, indices, data

    def transform_stats(self) -> dict[str, np.ndarray]:
        """Return cached streaming feature/control statistics for `transforms.*` (`O(G)` RAM even at 1M cells):
        `idf`, `ctrl_rows`, `mu_ctrl64`, `mu_ctrl32`, `mu_g64`, `std_g64`, `mu_g32`, `std_g32`.
        """
        if self._transform_stats_cache is not None:
            return self._transform_stats_cache

        N, G = self.n_obs, self.n_vars
        if self.has_perturbations:
            ctrl_mask = self.perturbation == self.control_group
        else:
            ctrl_mask = self.sample_block == 0
        if not np.any(ctrl_mask):
            ctrl_mask = np.zeros(N, dtype=bool)
            ctrl_mask[: min(N, 64)] = True
        ctrl_rows = np.flatnonzero(ctrl_mask).astype(np.int64)
        n_ctrl = max(len(ctrl_rows), 1)

        col_nnz = np.zeros(G, dtype=np.int64)
        s1_64 = np.zeros(G, dtype=np.float64)
        s2_64 = np.zeros(G, dtype=np.float64)
        c1_64 = np.zeros(G, dtype=np.float64)
        s1_32 = np.zeros(G, dtype=np.float64)
        s2_32 = np.zeros(G, dtype=np.float64)
        c1_32 = np.zeros(G, dtype=np.float64)
        row_log1p_raw = np.zeros(N, dtype=np.float64)
        col_log1p_raw = np.zeros(G, dtype=np.float64)

        indptr = np.load(self.root / "X.indptr.npy", mmap_mode="r")
        indices = np.load(self.root / "X.indices.npy", mmap_mode="r")
        data = np.load(self.root / "X.data.npy", mmap_mode="r")
        try:
            totals = np.asarray(self.size_factors, dtype=np.float64)
            inv_sf64 = np.where(totals > 0.0, 1e4 / totals, 1.0)
            sf32 = np.where(totals > 0.0, (totals.astype(np.float32) / np.float32(1e4)), np.float32(1.0))
            step = 50_000
            for r0 in range(0, N, step):
                r1 = min(N, r0 + step)
                p0, p1 = int(indptr[r0]), int(indptr[r1])
                if p1 == p0:
                    continue
                sub_ip = np.asarray(indptr[r0 : r1 + 1], dtype=np.int64) - p0
                sub_idx = np.asarray(indices[p0:p1], dtype=np.int64)
                sub_raw = np.asarray(data[p0:p1])
                row_nnz = np.diff(sub_ip)
                r_loc = np.repeat(np.arange(r1 - r0, dtype=np.int64), row_nnz)

                col_nnz += np.bincount(sub_idx, minlength=G)
                l1p_raw = np.log1p(sub_raw.astype(np.float64))
                row_log1p_raw[r0:r1] = np.bincount(r_loc, weights=l1p_raw, minlength=r1 - r0)
                col_log1p_raw += np.bincount(sub_idx, weights=l1p_raw, minlength=G)
                v64 = np.log1p(sub_raw.astype(np.float64) * inv_sf64[r0 + r_loc])
                v32 = np.log1p(sub_raw.astype(np.float32) / sf32[r0 + r_loc]).astype(np.float32).astype(np.float64)

                s1_64 += np.bincount(sub_idx, weights=v64, minlength=G)
                s2_64 += np.bincount(sub_idx, weights=v64 * v64, minlength=G)
                s1_32 += np.bincount(sub_idx, weights=v32, minlength=G)
                s2_32 += np.bincount(sub_idx, weights=v32 * v32, minlength=G)

                sub_ctrl = ctrl_mask[r0:r1]
                if np.any(sub_ctrl):
                    in_c = sub_ctrl[r_loc]
                    if np.any(in_c):
                        c_idx = sub_idx[in_c]
                        c1_64 += np.bincount(c_idx, weights=v64[in_c], minlength=G)
                        c1_32 += np.bincount(c_idx, weights=v32[in_c], minlength=G)
        finally:
            for arr in (indptr, indices, data):
                mm = getattr(arr, "_mmap", None)
                if mm is not None:
                    try:
                        mm.close()
                    except Exception:
                        pass
            del indptr, indices, data

        idf = np.log1p(float(N) / (1.0 + col_nnz.astype(np.float64)))
        denom_n = float(max(N, 1))
        denom_ddof1 = float(max(N - 1, 1))
        mu_g64 = s1_64 / denom_n
        var64 = np.maximum((s2_64 - float(N) * mu_g64 * mu_g64) / denom_ddof1, 0.0)
        std_g64 = np.where(var64 > 1e-24, np.sqrt(var64), 1.0)

        mu_g32 = s1_32 / denom_n
        var32 = np.maximum((s2_32 - float(N) * mu_g32 * mu_g32) / denom_ddof1, 0.0)
        std_g32 = np.where(var32 > 1e-24, np.sqrt(var32), 1.0)

        clr_inv_g_row64 = np.exp(-row_log1p_raw / float(max(G, 1)))
        clr_inv_g_col64 = np.exp(-col_log1p_raw / float(max(N, 1)))
        eff_wide = min(G, 25_000)
        wide_var_indices = np.sort(np.argsort(var64, kind="stable")[-eff_wide:]).astype(np.int64)

        stats = {
            "idf": idf,
            "ctrl_rows": ctrl_rows,
            "mu_ctrl64": c1_64 / float(n_ctrl),
            "mu_ctrl32": c1_32 / float(n_ctrl),
            "mu_g64": mu_g64,
            "std_g64": std_g64,
            "mu_g32": mu_g32,
            "std_g32": std_g32,
            "clr_inv_g_row64": clr_inv_g_row64,
            "clr_inv_g_col64": clr_inv_g_col64,
            "wide_var_indices": wide_var_indices,
        }
        self._transform_stats_cache = stats
        return stats

    def make_obs_df(self) -> pd.DataFrame:
        """Construct the canonical `AnnData.obs` DataFrame shared identically across all Python adapters."""
        cl_codes = np.where((self.cluster >= 0) & (self.cluster < self.n_clusters), self.cluster, -1)
        cols: dict[str, Any] = {
            "sample_block": pd.Categorical(self.sample_block),
            "cluster": pd.Categorical.from_codes(cl_codes, categories=np.arange(self.n_clusters, dtype=np.int32)),
        }
        if self.has_perturbations:
            p_codes = np.where((self.perturbation >= 0) & (self.perturbation < self.n_perturbations), self.perturbation, -1)
            cols["perturbation"] = pd.Categorical.from_codes(
                p_codes, categories=[str(i) for i in range(self.n_perturbations)]
            )
        if self.has_donor_celltype:
            dc_codes = np.where(
                (self.donor_celltype >= 0) & (self.donor_celltype < self.n_donor_celltypes), self.donor_celltype, -1
            )
            cols["donor_celltype"] = pd.Categorical.from_codes(
                dc_codes, categories=[str(i) for i in range(self.n_donor_celltypes)]
            )
        cols["cluster_str"] = pd.Categorical.from_codes(
            cl_codes, categories=[str(i) for i in range(self.n_clusters)]
        )
        return pd.DataFrame(cols, index=[f"obs_{i}" for i in range(self.n_obs)])

    def make_var_df(self) -> pd.DataFrame:
        """Construct the canonical `AnnData.var` DataFrame shared identically across all Python adapters."""
        mt_mask = np.zeros(self.n_vars, dtype=bool)
        if len(self.mt_indices) > 0:
            mt_mask[self.mt_indices] = True
        hvg_mask = np.zeros(self.n_vars, dtype=bool)
        hvg_mask[self.hvg_indices] = True
        return pd.DataFrame(
            {"mt": mt_mask, "highly_variable": hvg_mask},
            index=[f"MT-var_{j}" if mt_mask[j] else f"var_{j}" for j in range(self.n_vars)],
        )

    @classmethod
    def load(cls, path: str | os.PathLike[str]) -> DatasetBundle:
        root = Path(path)
        meta = dict(json.loads((root / "meta.json").read_text(encoding="utf-8")))
        gs_path = root / "gene_sets.npz"
        with np.load(root / "inputs.npz") as inp, np.load(root / "labels.npz") as lab:
            if "n_obs" not in meta and "shape" in meta:
                # Transparently support `sparse-bench` GCS bundles (`gs://zb-omics-private/sparse-bench/data/*`)
                N, G = int(meta["shape"][0]), int(meta["shape"][1])
                ds_raw = str(meta.get("dataset", root.parent.name))
                tier_raw = str(meta.get("tier", root.name))
                mod_map = {"gwps": "screen", "ts": "atlas", "atac": "atac", "spatial": "spatial"}
                meta["n_obs"] = N
                meta["n_vars"] = G
                if "nnz" not in meta:
                    ip_mm = np.load(root / "X.indptr.npy", mmap_mode="r")
                    meta["nnz"] = int(ip_mm[-1])
                    del ip_mm
                meta.setdefault("modality", mod_map.get(ds_raw, "atlas"))
                if "name" not in meta:
                    if tier_raw.startswith("quick"):
                        meta["name"] = f"{ds_raw}_quick" if root.name.startswith("quick") else root.name
                    elif tier_raw.startswith("standard") and ds_raw in ("gwps", "ts"):
                        meta["name"] = f"{ds_raw}_1m" if root.name.startswith("standard") else root.name
                    else:
                        meta["name"] = root.name

                roles = meta.get("roles", {})
                lmeta = meta.get("labels", {})
                contig_key = roles.get("contig")
                type_key = roles.get("type")
                pert_key = roles.get("pert")
                dc_key = roles.get("donor_type")

                sample_block = (
                    np.array(lab["sample_block"], dtype=np.int32, copy=True)
                    if "sample_block" in lab.files
                    else np.array(lab[contig_key], dtype=np.int32, copy=True)
                )
                cluster = (
                    np.array(lab["cluster"], dtype=np.int32, copy=True)
                    if "cluster" in lab.files
                    else np.array(lab[type_key], dtype=np.int32, copy=True)
                )
                meta["n_clusters"] = max(
                    int(lmeta.get(type_key, {}).get("n_groups", 0)),
                    int(cluster.max(initial=0)) + 1,
                )

                if "perturbation" in lab.files:
                    perturbation = np.array(lab["perturbation"], dtype=np.int32, copy=True)
                    has_p = bool(np.any(perturbation >= 0))
                elif pert_key and pert_key in lab.files:
                    perturbation = np.array(lab[pert_key], dtype=np.int32, copy=True)
                    has_p = bool(np.any(perturbation >= 0))
                else:
                    perturbation = np.full(N, -1, dtype=np.int32)
                    has_p = False
                meta["has_perturbations"] = has_p
                meta["n_perturbations"] = (
                    max(
                        int(lmeta.get(pert_key, {}).get("n_groups", 0)),
                        int(perturbation.max(initial=0)) + 1,
                    )
                    if has_p
                    else 0
                )
                ctrl_raw = lmeta.get(pert_key, {}).get("control", 0) if has_p else 0
                meta["control_group"] = int(0 if ctrl_raw is None else ctrl_raw)

                if "donor_celltype" in lab.files:
                    donor_celltype = np.array(lab["donor_celltype"], dtype=np.int32, copy=True)
                    has_dc = bool(np.any(donor_celltype >= 0))
                elif dc_key and dc_key in lab.files:
                    donor_celltype = np.array(lab[dc_key], dtype=np.int32, copy=True)
                    has_dc = bool(np.any(donor_celltype >= 0))
                else:
                    donor_celltype = np.full(N, -1, dtype=np.int32)
                    has_dc = False
                meta["has_donor_celltype"] = has_dc
                meta["n_donor_celltypes"] = (
                    max(
                        int(lmeta.get(dc_key, {}).get("n_groups", 0)),
                        int(donor_celltype.max(initial=0)) + 1,
                    )
                    if has_dc
                    else 0
                )
            else:
                N, G = int(meta["n_obs"]), int(meta["n_vars"])
                sample_block = np.array(lab["sample_block"], dtype=np.int32, copy=True)
                cluster = np.array(lab["cluster"], dtype=np.int32, copy=True)
                perturbation = np.array(lab["perturbation"], dtype=np.int32, copy=True)
                donor_celltype = np.array(lab["donor_celltype"], dtype=np.int32, copy=True)

            size_factors = np.array(inp["size_factors"], dtype=np.float64, copy=True)
            hvg_indices = np.array(
                inp["hvg_indices" if "hvg_indices" in inp.files else "hvg"], dtype=np.int64, copy=True
            )
            marker_indices = np.array(
                inp["marker_indices" if "marker_indices" in inp.files else "markers"], dtype=np.int64, copy=True
            )
            mt_indices = np.array(
                inp["mt_indices" if "mt_indices" in inp.files else "mt_genes"], dtype=np.int64, copy=True
            )
            if "single_high_col" in inp.files:
                sh_col = int(inp["single_high_col"])
                sm_col = int(inp["single_med_col"])
                sl_col = int(inp["single_low_col"])
            else:
                sg = np.asarray(inp["single_genes"], dtype=np.int64)
                sh_col, sm_col, sl_col = int(sg[0]), int(sg[1]), int(sg[2])

            det_seed = int(meta.get("seed", 2026)) + (G * 31 + (N % 997))
            rng_det = np.random.default_rng(det_seed)
            W_all_64 = (
                np.array(inp["W_all_64"], dtype=np.float32, copy=True)
                if "W_all_64" in inp.files
                else rng_det.standard_normal((G, 64), dtype=np.float32)
            )
            U_all_64 = (
                np.array(inp["U_all_64"], dtype=np.float32, copy=True)
                if "U_all_64" in inp.files
                else rng_det.standard_normal((N, 64), dtype=np.float32)
            )

            pw: sp.csc_matrix | None = None
            if gs_path.is_file():
                with np.load(gs_path) as gs:
                    if "W_512_shape" in gs.files:
                        pw_shape = tuple(int(x) for x in gs["W_512_shape"])
                        pw = sp.csc_matrix(
                            (
                                np.array(gs["W_512_data"], copy=True),
                                np.array(gs["W_512_indices"], copy=True),
                                np.array(gs["W_512_indptr"], copy=True),
                            ),
                            shape=pw_shape,
                        )
                    elif {"sets_ptr", "sets_idx", "ctrl_ptr", "ctrl_idx"}.issubset(gs.files):
                        s_ptr = np.asarray(gs["sets_ptr"], dtype=np.int64)
                        s_idx = np.asarray(gs["sets_idx"], dtype=np.int64)
                        c_ptr = np.asarray(gs["ctrl_ptr"], dtype=np.int64)
                        c_idx = np.asarray(gs["ctrl_idx"], dtype=np.int64)
                        n_sets = max(0, len(s_ptr) - 1)
                        r_l, c_l, v_l = [], [], []
                        for k in range(n_sets):
                            si = s_idx[s_ptr[k] : s_ptr[k + 1]]
                            ci = c_idx[c_ptr[k] : c_ptr[k + 1]]
                            if len(si) > 0:
                                r_l.append(si)
                                c_l.append(np.full(len(si), k, dtype=np.int32))
                                v_l.append(np.full(len(si), 1.0 / len(si), dtype=np.float64))
                            if len(ci) > 0:
                                r_l.append(ci)
                                c_l.append(np.full(len(ci), k, dtype=np.int32))
                                v_l.append(np.full(len(ci), -1.0 / len(ci), dtype=np.float64))
                        if r_l:
                            pw = sp.coo_matrix(
                                (np.concatenate(v_l), (np.concatenate(r_l), np.concatenate(c_l))),
                                shape=(G, n_sets),
                                dtype=np.float64,
                            ).tocsc()
                            pw.sum_duplicates()
                            pw.eliminate_zeros()
                        else:
                            pw = sp.csc_matrix((G, n_sets), dtype=np.float64)
            if pw is None:
                g_means = (
                    np.asarray(inp["gene_sum"], dtype=np.float64) / max(N, 1)
                    if "gene_sum" in inp.files
                    else np.linspace(1.0, 0.01, G, dtype=np.float64)
                )
                n_pw = 64 if N < 2000 else 512
                pw = _build_pathway_matrix(g_means, G, n_sets=n_pw, seed=det_seed)

            return cls(
                root=root,
                meta=meta,
                size_factors=size_factors,
                hvg_indices=hvg_indices,
                marker_indices=marker_indices,
                mt_indices=mt_indices,
                single_high_col=sh_col,
                single_med_col=sm_col,
                single_low_col=sl_col,
                W_all_64=W_all_64,
                U_all_64=U_all_64,
                sample_block=sample_block,
                cluster=cluster,
                perturbation=perturbation,
                donor_celltype=donor_celltype,
                pathway_W=pw,
            )


# ---------------------------------------------------------------------------
# Pathway / Gene-Set Matrix Construction (`score_genes` matched controls)
# ---------------------------------------------------------------------------


def _build_pathway_matrix(
    gene_means: np.ndarray,
    n_vars: int,
    *,
    n_sets: int = 512,
    seed: int = 0,
) -> sp.csc_matrix:
    """Build sparse `float64[n_vars, n_sets]` matrix with `+1/|set|` and `-1/|controls|` weights."""
    rng = np.random.default_rng(seed + 101)
    if n_vars < 4:
        return sp.csc_matrix((n_vars, n_sets), dtype=np.float64)

    n_bins = min(25, max(2, n_vars // 4))
    order = np.argsort(gene_means, kind="stable")
    bins = np.empty(n_vars, dtype=np.int32)
    bins[order] = (np.arange(n_vars, dtype=np.int64) * n_bins) // n_vars
    bin_members = [np.flatnonzero(bins == b) for b in range(n_bins)]

    min_sz = min(20, max(2, n_vars // 8))
    max_sz = min(200, max(min_sz + 1, n_vars // 3))

    cols_idx: list[np.ndarray] = []
    cols_val: list[np.ndarray] = []
    indptr = np.zeros(n_sets + 1, dtype=np.int64)

    for s in range(n_sets):
        sz = int(rng.integers(min_sz, max_sz + 1))
        fg = np.sort(rng.choice(n_vars, size=sz, replace=False))
        fg_set = set(int(x) for x in fg)
        ctrl_pool: list[int] = []
        for g in fg:
            cand = [int(c) for c in bin_members[int(bins[g])] if int(c) not in fg_set]
            if cand:
                k_take = min(len(cand), max(1, min(5, 50 // max(sz // 4, 1))))
                chosen = rng.choice(cand, size=k_take, replace=False)
                ctrl_pool.extend(int(c) for c in chosen)
        ctrl = np.array(sorted(set(ctrl_pool)), dtype=np.int32)
        if len(ctrl) == 0:
            other = np.setdiff1d(np.arange(n_vars, dtype=np.int32), fg.astype(np.int32), assume_unique=True)
            ctrl = other[: max(1, min(len(other), sz))]

        w_col = np.zeros(n_vars, dtype=np.float64)
        w_col[fg] += 1.0 / len(fg)
        if len(ctrl) > 0:
            w_col[ctrl] -= 1.0 / len(ctrl)
        nz = np.flatnonzero(w_col != 0.0).astype(np.int32)
        cols_idx.append(nz)
        cols_val.append(w_col[nz])
        indptr[s + 1] = indptr[s] + len(nz)

    all_idx = np.concatenate(cols_idx) if cols_idx else np.zeros(0, dtype=np.int32)
    all_val = np.concatenate(cols_val) if cols_val else np.zeros(0, dtype=np.float64)
    return sp.csc_matrix((all_val, all_idx, indptr), shape=(n_vars, n_sets))


def _select_sparsity_columns(col_nnz: np.ndarray, n_obs: int) -> tuple[int, int, int]:
    rates = col_nnz.astype(np.float64) / max(n_obs, 1)
    high = int(np.argmin(np.abs(rates - 0.50)))
    med = int(np.argmin(np.abs(rates - 0.05)))
    # Prefer a column that has at least 1 nonzero if possible for `low`
    pos = np.flatnonzero(col_nnz > 0)
    if len(pos) > 0:
        low = int(pos[np.argmin(np.abs(rates[pos] - 0.005))])
    else:
        low = 0
    return high, med, low


# ---------------------------------------------------------------------------
# Bundle Writer (`prepare_dataset_bundle` & `make_mini_bundle`)
# ---------------------------------------------------------------------------


def write_bundle_from_parts(
    out_dir: str | os.PathLike[str],
    csr_counts: sp.spmatrix | sp.sparray,
    *,
    name: str,
    modality: str = "atlas",
    sample_block: np.ndarray | None = None,
    cluster: np.ndarray | None = None,
    n_clusters: int | None = None,
    perturbation: np.ndarray | None = None,
    n_perturbations: int = 0,
    control_group: int = 0,
    donor_celltype: np.ndarray | None = None,
    n_donor_celltypes: int = 0,
    mt_indices: np.ndarray | None = None,
    n_hvg: int | None = None,
    n_pathways: int = 512,
    shuffle_rows: bool = True,
    compute_entropy: bool = True,
    seed: int = 42,
) -> DatasetBundle:
    """Persist a deterministic `DatasetBundle` directory from raw count CSR and label arrays."""
    dst = Path(out_dir)
    dst.mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(seed)

    csr = sp.csr_matrix(csr_counts)
    csr.sort_indices()
    if csr.nnz > 0 and (np.any(csr.data < 0) or np.any(csr.data != np.rint(csr.data))):
        raise ValueError("Count matrix must contain non-negative integer counts.")
    N, G = csr.shape

    # Apply deterministic physical row shuffle if requested so group labels are scattered across rows.
    if shuffle_rows and N > 1:
        perm = rng.permutation(N)
        csr = csr[perm]
        csr.sort_indices()
    else:
        perm = np.arange(N, dtype=np.int64)

    indptr = np.ascontiguousarray(csr.indptr, dtype=np.int64)
    idx_dt = np.int32 if G <= 0x7FFFFFFF else np.int64
    indices = np.ascontiguousarray(csr.indices, dtype=idx_dt)
    max_v = int(csr.data.max()) if csr.nnz > 0 else 0
    val_dt = np.int32 if max_v <= 0x7FFFFFFF else np.int64
    data = np.ascontiguousarray(np.rint(csr.data), dtype=val_dt)

    np.save(dst / "X.indptr.npy", indptr)
    np.save(dst / "X.indices.npy", indices)
    np.save(dst / "X.data.npy", data)

    # Row totals & normalized variances for HVG / marker / pathway construction
    row_totals = np.asarray(csr.sum(axis=1)).reshape(-1).astype(np.float64)
    sf = np.where(row_totals > 0.0, row_totals / 1e4, 1.0)
    row_ids = np.repeat(np.arange(N, dtype=np.int64), np.diff(indptr)) if csr.nnz > 0 else np.zeros(0, np.int64)
    norm_vals = np.log1p(data.astype(np.float64) / sf[row_ids]) if csr.nnz > 0 else np.zeros(0, np.float64)
    m1 = np.bincount(indices, weights=norm_vals, minlength=G) / max(N, 1) if csr.nnz > 0 else np.zeros(G)
    m2 = np.bincount(indices, weights=norm_vals * norm_vals, minlength=G) / max(N, 1) if csr.nnz > 0 else np.zeros(G)
    norm_var = np.maximum(m2 - m1 * m1, 0.0)
    col_nnz = np.bincount(indices, minlength=G) if csr.nnz > 0 else np.zeros(G, dtype=np.int64)

    eff_hvg = min(G, int(n_hvg) if n_hvg is not None else (2000 if G >= 2000 else max(1, min(G, 64))))
    hvg_indices = np.sort(np.argsort(norm_var, kind="stable")[-eff_hvg:]).astype(np.int64)
    eff_markers = min(G, 64)
    marker_indices = np.sort(np.argsort(m1, kind="stable")[-eff_markers:]).astype(np.int64)

    if mt_indices is None:
        n_mt = min(max(1, G // 40), 13, G)
        mt_indices = np.arange(n_mt, dtype=np.int64)
    else:
        mt_indices = np.ascontiguousarray(mt_indices, dtype=np.int64)

    sh_col, sm_col, sl_col = _select_sparsity_columns(col_nnz, N)

    W_all_64 = rng.standard_normal((G, 64), dtype=np.float32)
    U_all_64 = rng.standard_normal((N, 64), dtype=np.float32)

    # Labels (permuted to match `perm`)
    if sample_block is None:
        n_sb = min(20, max(2, N // 15))
        sb_raw = (np.arange(N, dtype=np.int32) * n_sb) // max(N, 1)
        sample_block_arr = sb_raw[perm]
    else:
        sample_block_arr = np.asarray(sample_block, dtype=np.int32)[perm]

    if cluster is None:
        k_cl = int(n_clusters) if n_clusters is not None else min(32, max(3, N // 25))
        cl_raw = (np.arange(N, dtype=np.int32) * k_cl) // max(N, 1)
        cluster_arr = cl_raw[perm]
        n_clusters_eff = k_cl
    else:
        cluster_arr = np.asarray(cluster, dtype=np.int32)[perm]
        n_clusters_eff = int(n_clusters) if n_clusters is not None else int(cluster_arr.max(initial=0) + 1)

    has_perts = perturbation is not None and n_perturbations > 0
    if has_perts:
        pert_arr = np.asarray(perturbation, dtype=np.int32)[perm]
    else:
        pert_arr = np.full(N, -1, dtype=np.int32)
        n_perturbations = 0

    has_dc = donor_celltype is not None and n_donor_celltypes > 0
    if has_dc:
        dc_arr = np.asarray(donor_celltype, dtype=np.int32)[perm]
    else:
        dc_arr = np.full(N, -1, dtype=np.int32)
        n_donor_celltypes = 0

    pw = _build_pathway_matrix(m1, G, n_sets=n_pathways, seed=seed)

    np.savez(
        dst / "inputs.npz",
        size_factors=row_totals,
        hvg_indices=hvg_indices,
        marker_indices=marker_indices,
        mt_indices=mt_indices,
        single_high_col=np.int64(sh_col),
        single_med_col=np.int64(sm_col),
        single_low_col=np.int64(sl_col),
        W_all_64=W_all_64,
        U_all_64=U_all_64,
    )
    np.savez(
        dst / "labels.npz",
        sample_block=sample_block_arr,
        cluster=cluster_arr,
        perturbation=pert_arr,
        donor_celltype=dc_arr,
    )
    np.savez(
        dst / "gene_sets.npz",
        W_512_indptr=pw.indptr,
        W_512_indices=pw.indices,
        W_512_data=pw.data,
        W_512_shape=np.array(pw.shape, dtype=np.int64),
    )

    ef = (
        compute_entropy_floor(sp.csr_matrix((data, indices, indptr), shape=(N, G)))
        if compute_entropy
        else {"level_0_global": 0.0, "level_1_per_feature": 0.0, "level_2_feature_plus_depth": 0.0}
    )

    meta = {
        "name": name,
        "modality": modality,
        "n_obs": int(N),
        "n_vars": int(G),
        "nnz": int(len(data)),
        "density": float(len(data) / max(N * G, 1)),
        "n_hvg": int(len(hvg_indices)),
        "n_markers": int(len(marker_indices)),
        "n_pathways": int(pw.shape[1]),
        "n_clusters": int(n_clusters_eff),
        "has_perturbations": bool(has_perts),
        "n_perturbations": int(n_perturbations),
        "control_group": int(control_group),
        "has_donor_celltype": bool(has_dc),
        "n_donor_celltypes": int(n_donor_celltypes),
        "shuffled": bool(shuffle_rows),
        "seed": int(seed),
        "entropy_floor": {
            "level_0_global": float(ef["level_0_global"]),
            "level_1_per_feature": float(ef["level_1_per_feature"]),
            "level_2_feature_plus_depth": float(ef["level_2_feature_plus_depth"]),
        },
    }
    (dst / "meta.json").write_text(json.dumps(meta, indent=2) + "\n", encoding="utf-8")
    return DatasetBundle.load(dst)


def attach_paired_modality(
    bundle_dir: str | os.PathLike[str],
    csr_mod2: sp.spmatrix | sp.sparray,
    *,
    name_mod2: str = "companion",
) -> DatasetBundle:
    """Attach a row-aligned companion count matrix (`X_mod2.*`) to an existing `DatasetBundle` directory."""
    dst = Path(bundle_dir)
    meta = dict(json.loads((dst / "meta.json").read_text(encoding="utf-8")))
    m2 = sp.csr_matrix(csr_mod2)
    m2.sort_indices()
    if m2.shape[0] != int(meta["n_obs"]):
        raise ValueError(f"Paired modality row count {m2.shape[0]} != primary n_obs {meta['n_obs']}")
    G2 = int(m2.shape[1])
    indptr = np.ascontiguousarray(m2.indptr, dtype=np.int64)
    idx_dt = np.int32 if G2 <= 0x7FFFFFFF else np.int64
    indices = np.ascontiguousarray(m2.indices, dtype=idx_dt)
    max_v = int(m2.data.max()) if m2.nnz > 0 else 0
    val_dt = np.int32 if max_v <= 0x7FFFFFFF else np.int64
    data = np.ascontiguousarray(np.rint(m2.data), dtype=val_dt)
    sf2 = np.asarray(m2.sum(axis=1)).reshape(-1).astype(np.float64)

    np.save(dst / "X_mod2.indptr.npy", indptr)
    np.save(dst / "X_mod2.indices.npy", indices)
    np.save(dst / "X_mod2.data.npy", data)
    np.save(dst / "mod2_size_factors.npy", sf2)

    meta["has_paired_modality"] = True
    meta["mod2_name"] = str(name_mod2)
    meta["n_vars_mod2"] = G2
    meta["nnz_mod2"] = int(len(data))
    (dst / "meta.json").write_text(json.dumps(meta, indent=2) + "\n", encoding="utf-8")
    return DatasetBundle.load(dst)


def make_ephemeral_bundle_from_csr(csr_counts: sp.csr_matrix, out_dir: Path) -> DatasetBundle:
    """Create a minimal fast bundle without computing entropy/pathways (used for archival BPCells size checks)."""
    return write_bundle_from_parts(
        out_dir,
        csr_counts,
        name="ephemeral",
        n_pathways=4,
        shuffle_rows=False,
        compute_entropy=False,
    )


def compute_condition_sort_perm(
    bundle: DatasetBundle,
    by: Literal["auto", "perturbation", "cluster", "sample", "donor_celltype"] = "auto",
) -> tuple[np.ndarray, str]:
    """Compute a deterministic stable row permutation ordering cells into contiguous condition blocks."""
    key = by.strip().lower()
    if key == "auto":
        if bundle.has_perturbations:
            key = "perturbation"
        elif bundle.has_donor_celltype:
            key = "donor_celltype"
        else:
            key = "cluster"

    if key == "perturbation":
        if not bundle.has_perturbations:
            raise ValueError(f"Dataset '{bundle.name}' has no perturbation labels for --sort-by=perturbation")
        primary = bundle.perturbation
        secondary = bundle.sample_block
    elif key == "donor_celltype":
        if not bundle.has_donor_celltype:
            # Fall back cleanly to (sample_block, cluster) composite order
            primary = bundle.sample_block
            secondary = bundle.cluster
            key = "donor_celltype"
        else:
            primary = bundle.donor_celltype
            secondary = bundle.cluster
    elif key == "cluster":
        primary = bundle.cluster
        secondary = bundle.sample_block
    elif key in ("sample", "sample_block"):
        primary = bundle.sample_block
        secondary = bundle.cluster
        key = "sample"
    else:
        raise ValueError(f"Unknown --sort-by={by!r}; expected auto, perturbation, cluster, sample, or donor_celltype.")

    row_arange = np.arange(bundle.n_obs, dtype=np.int64)
    perm = np.lexsort((row_arange, secondary.astype(np.int64), primary.astype(np.int64))).astype(np.int64)
    return perm, key


def make_sorted_bundle(
    src_dir: str | os.PathLike[str],
    dst_dir: str | os.PathLike[str],
    *,
    by: Literal["auto", "perturbation", "cluster", "sample", "donor_celltype"] = "auto",
    name: str | None = None,
) -> DatasetBundle:
    """Permute a prepared `DatasetBundle` (`sscm_bench` or `sparse-bench` schema) into contiguous condition order
    using bounded-RAM memory-mapped CSR chunk gathering (`<= 256 MB` scratch even at 1M cells).
    """
    src_b = DatasetBundle.load(src_dir)
    dst = Path(dst_dir)
    dst.mkdir(parents=True, exist_ok=True)

    perm, resolved_by = compute_condition_sort_perm(src_b, by=by)
    N, G = src_b.n_obs, src_b.n_vars

    in_ip = np.load(src_b.root / "X.indptr.npy", mmap_mode="r")
    in_idx = np.load(src_b.root / "X.indices.npy", mmap_mode="r")
    in_dat = np.load(src_b.root / "X.data.npy", mmap_mode="r")
    try:
        lens = np.asarray(in_ip[perm + 1], dtype=np.int64) - np.asarray(in_ip[perm], dtype=np.int64)
        total_nnz = int(lens.sum())
        out_ip = np.lib.format.open_memmap(dst / "X.indptr.npy", mode="w+", dtype=np.int64, shape=(N + 1,))
        out_ip[0] = 0
        np.cumsum(lens, out=out_ip[1:])
        idx_dt = np.int32 if G <= 0x7FFFFFFF else np.int64
        out_idx = np.lib.format.open_memmap(dst / "X.indices.npy", mode="w+", dtype=idx_dt, shape=(total_nnz,))
        out_dat = np.lib.format.open_memmap(dst / "X.data.npy", mode="w+", dtype=np.int32, shape=(total_nnz,))

        step = 16_384
        for a0 in range(0, N, step):
            a1 = min(N, a0 + step)
            p_rows = perm[a0:a1]
            q0 = int(out_ip[a0])
            q1 = int(out_ip[a1])
            if q1 == q0:
                continue
            buf_idx = np.empty(q1 - q0, dtype=idx_dt)
            buf_dat = np.empty(q1 - q0, dtype=np.int32)
            pos = 0
            for r in p_rows:
                r_int = int(r)
                s0, s1 = int(in_ip[r_int]), int(in_ip[r_int + 1])
                cnt = s1 - s0
                if cnt > 0:
                    buf_idx[pos : pos + cnt] = in_idx[s0:s1]
                    raw_s = in_dat[s0:s1]
                    buf_dat[pos : pos + cnt] = np.rint(raw_s).astype(np.int32) if raw_s.dtype.kind == "f" else raw_s
                    pos += cnt
            out_idx[q0:q1] = buf_idx
            out_dat[q0:q1] = buf_dat

        out_ip.flush()
        out_idx.flush()
        out_dat.flush()
        del out_ip, out_idx, out_dat
    finally:
        for arr in (in_ip, in_idx, in_dat):
            mm = getattr(arr, "_mmap", None)
            if mm is not None:
                try:
                    mm.close()
                except Exception:
                    pass
        del in_ip, in_idx, in_dat

    np.savez(
        dst / "inputs.npz",
        size_factors=src_b.size_factors[perm],
        hvg_indices=src_b.hvg_indices,
        marker_indices=src_b.marker_indices,
        mt_indices=src_b.mt_indices,
        single_high_col=np.int64(src_b.single_high_col),
        single_med_col=np.int64(src_b.single_med_col),
        single_low_col=np.int64(src_b.single_low_col),
        W_all_64=src_b.W_all_64,
        U_all_64=src_b.U_all_64[perm],
    )
    np.savez(
        dst / "labels.npz",
        sample_block=src_b.sample_block[perm],
        cluster=src_b.cluster[perm],
        perturbation=src_b.perturbation[perm],
        donor_celltype=src_b.donor_celltype[perm],
    )
    pw = src_b.pathway_W
    np.savez(
        dst / "gene_sets.npz",
        W_512_indptr=pw.indptr,
        W_512_indices=pw.indices,
        W_512_data=pw.data,
        W_512_shape=np.array(pw.shape, dtype=np.int64),
    )

    new_meta = dict(src_b.meta)
    new_meta["name"] = name or f"{src_b.name}_sorted"
    new_meta["n_obs"] = N
    new_meta["n_vars"] = G
    new_meta["nnz"] = int(src_b.nnz)
    new_meta["shuffled"] = False
    new_meta["sorted_by"] = resolved_by
    (dst / "meta.json").write_text(json.dumps(new_meta, indent=2) + "\n", encoding="utf-8")
    return DatasetBundle.load(dst)


def prepare_dataset_bundle(
    input_path: str | os.PathLike[str],
    out_dir: str | os.PathLike[str],
    *,
    name: str | None = None,
    modality: str = "atlas",
    sample_col: str | None = None,
    cluster_col: str | None = None,
    perturbation_col: str | None = None,
    control_label: str = "control",
    donor_col: str | None = None,
    layer: str | None = None,
    shuffle_rows: bool = True,
    sort_by: Literal["auto", "perturbation", "cluster", "sample", "donor_celltype"] | None = None,
    seed: int = 42,
) -> DatasetBundle:
    """Convert any `.h5ad`, `.npz`, or existing bundle directory into a deterministic `DatasetBundle`."""
    src = Path(input_path)
    if src.is_dir() and (src / "meta.json").is_file():
        return make_sorted_bundle(src, out_dir, by=sort_by or "auto", name=name)

    ds_name = name or src.stem
    if sort_by is not None:
        import tempfile

        with tempfile.TemporaryDirectory(prefix="sscm_prep_tmp_") as td:
            base_b = prepare_dataset_bundle(
                src,
                td,
                name=ds_name,
                modality=modality,
                sample_col=sample_col,
                cluster_col=cluster_col,
                perturbation_col=perturbation_col,
                control_label=control_label,
                donor_col=donor_col,
                layer=layer,
                shuffle_rows=False,
                sort_by=None,
                seed=seed,
            )
            return make_sorted_bundle(base_b.root, out_dir, by=sort_by, name=ds_name)

    if src.suffix == ".npz":
        with np.load(src) as z:
            has_csr_keys = {"data", "indices", "indptr", "shape"}.issubset(z.files)
            if has_csr_keys:
                csr = sp.csr_matrix(
                    (z["data"], z["indices"], z["indptr"]),
                    shape=tuple(int(x) for x in z["shape"]),
                )
        if not has_csr_keys:
            csr = sp.load_npz(src).tocsr()
        return write_bundle_from_parts(out_dir, csr, name=ds_name, modality=modality, shuffle_rows=shuffle_rows, seed=seed)

    import anndata as ad

    adata = ad.read_h5ad(src)
    X_raw = adata.layers[layer] if layer is not None else adata.X
    if hasattr(X_raw, "tocsr"):
        csr = X_raw.tocsr()
    else:
        csr = sp.csr_matrix(np.asarray(X_raw))

    def _encode_col(col_name: str | None) -> tuple[np.ndarray | None, list[str]]:
        if not col_name or col_name not in adata.obs.columns:
            return None, []
        cat = pd.Categorical(adata.obs[col_name])
        return np.asarray(cat.codes, dtype=np.int32), [str(x) for x in cat.categories]

    sb_codes, _ = _encode_col(sample_col)
    cl_codes, cl_cats = _encode_col(cluster_col)
    pert_codes, pert_cats = _encode_col(perturbation_col)
    ctrl_idx = 0
    if pert_codes is not None and control_label in pert_cats:
        ctrl_idx = pert_cats.index(control_label)

    dc_codes = None
    n_dc = 0
    if donor_col and donor_col in adata.obs.columns and cluster_col and cluster_col in adata.obs.columns:
        comb = adata.obs[donor_col].astype(str) + "__" + adata.obs[cluster_col].astype(str)
        cat_dc = pd.Categorical(comb)
        dc_codes = np.asarray(cat_dc.codes, dtype=np.int32)
        n_dc = len(cat_dc.categories)

    var_names = [str(v) for v in adata.var_names]
    mt_idx = np.array([i for i, v in enumerate(var_names) if v.upper().startswith("MT-")], dtype=np.int64)

    return write_bundle_from_parts(
        out_dir,
        csr,
        name=ds_name,
        modality=modality,
        sample_block=sb_codes,
        cluster=cl_codes,
        n_clusters=len(cl_cats) if cl_codes is not None else None,
        perturbation=pert_codes,
        n_perturbations=len(pert_cats) if pert_codes is not None else 0,
        control_group=ctrl_idx,
        donor_celltype=dc_codes,
        n_donor_celltypes=n_dc,
        mt_indices=mt_idx if len(mt_idx) > 0 else None,
        shuffle_rows=shuffle_rows,
        seed=seed,
    )


def _sample_sparse_modality_csr(
    rng: np.random.Generator,
    N: int,
    G: int,
    modality: ModalityType,
    cluster: np.ndarray,
    n_clusters: int,
) -> sp.csr_matrix:
    """Fast `O(nnz)` sparse multinomial-NB sampler for wide / smoke / quick synthetic bundles (zero `N x G` dense RAM)."""
    gene_share = np.arange(1, G + 1, dtype=np.float64) ** (-0.88 if modality == "subcellular" else -0.95)
    gene_share /= gene_share.sum()

    mean_umi_map = {
        "subcellular": 4.8,  # ~4-5 nnz/bin -> triggers SSCM `tile_rows >= 16`!
        "spatial": 28.0,
        "atac": 95.0,
        "atlas": 130.0,
        "screen": 145.0,
    }
    sigma_map = {"subcellular": 0.55, "spatial": 0.70, "atac": 0.65, "atlas": 0.85, "screen": 0.80}
    depths = rng.lognormal(mean=np.log(mean_umi_map[modality]), sigma=sigma_map[modality], size=N)
    n_draws = np.clip(rng.poisson(depths), 1, max(2, min(G, 4096))).astype(np.int64)

    rows_parts: list[np.ndarray] = []
    cols_parts: list[np.ndarray] = []
    vals_parts: list[np.ndarray] = []
    c_step = max(1, G // max(n_clusters + 2, 6))
    amps = (0.07, 0.055, 0.04, 0.03, 0.02, 0.015)

    for cl_id in range(n_clusters):
        r_cl = np.flatnonzero(cluster == cl_id).astype(np.int32)
        if len(r_cl) == 0:
            continue
        p_cl = gene_share.copy()
        c0 = (cl_id * c_step) % G
        c1 = min(G, c0 + c_step)
        if c1 > c0:
            amp = amps[cl_id % len(amps)]
            p_cl[c0:c1] += (amp / max(c1 - c0, 1)) * rng.uniform(0.8, 1.2, size=c1 - c0)
        p_cl /= p_cl.sum()

        k_cl = n_draws[r_cl]
        tot_k = int(k_cl.sum())
        if tot_k == 0:
            continue
        rows_parts.append(np.repeat(r_cl, k_cl))
        cols_parts.append(rng.choice(G, size=tot_k, replace=True, p=p_cl).astype(np.int32))
        if modality == "atac":
            vals_parts.append(rng.choice(np.array([1, 2, 2, 3, 4], dtype=np.int32), size=tot_k))
        elif modality == "subcellular":
            vals_parts.append(rng.choice(np.array([1, 1, 1, 1, 2, 3], dtype=np.int32), size=tot_k))
        else:
            vals_parts.append(rng.geometric(p=0.62, size=tot_k).astype(np.int32))

    if G >= 6:
        for col, target_p in ((G - 3, 0.50), (G - 2, 0.05), (G - 1, max(2.0 / max(N, 1), 0.005))):
            m = rng.random(N) < target_p
            if not np.any(m):
                m[0] = True
            nz_r = np.flatnonzero(m).astype(np.int32)
            rows_parts.append(nz_r)
            cols_parts.append(np.full(len(nz_r), col, dtype=np.int32))
            vals_parts.append(rng.integers(1, 5, size=len(nz_r), dtype=np.int32))

    csr = sp.coo_matrix(
        (np.concatenate(vals_parts), (np.concatenate(rows_parts), np.concatenate(cols_parts))),
        shape=(N, G),
        dtype=np.int32,
    ).tocsr()
    csr.sum_duplicates()
    if modality == "atac" and csr.nnz > 0:
        csr.data = np.minimum(csr.data, 6).astype(np.int32, copy=False)
    csr.sort_indices()
    return csr


def make_mini_bundle(
    out_dir: str | os.PathLike[str],
    *,
    modality: str = "screen",
    n_obs: int | None = 240,
    n_vars: int | None = 120,
    scale: Literal["custom", "mini", "smoke", "quick"] = "custom",
    seed: int = 2026,
) -> DatasetBundle:
    """Generate a deterministic, realistic synthetic bundle (`mini`, `smoke`, `quick`, or custom `n_obs x n_vars`)."""
    mod: ModalityType = normalize_modality(modality)
    if scale != "custom":
        if scale not in COHORT_SCALE_PRESETS:
            raise ValueError(f"Unknown scale preset {scale!r}; expected one of: custom, {', '.join(COHORT_SCALE_PRESETS)}")
        N, G = COHORT_SCALE_PRESETS[scale][mod]
    else:
        N = 2_048 if (n_obs is None and mod == "subcellular") else int(240 if n_obs is None else n_obs)
        G = 2_048 if (n_vars is None and mod == "subcellular") else int(120 if n_vars is None else n_vars)

    rng = np.random.default_rng(seed)
    n_clusters = max(4, min(16 if N >= 5_000 else 8, N // 30))
    cluster = (np.arange(N, dtype=np.int32) * n_clusters) // max(N, 1)

    if mod == "subcellular" or N * G > 1_000_000:
        csr_primary = _sample_sparse_modality_csr(rng, N, G, mod, cluster, n_clusters)
    else:
        gene_share = np.arange(1, G + 1, dtype=np.float64) ** -0.95
        gene_share /= gene_share.sum()
        profile = np.broadcast_to(gene_share[None, :], (N, G)).copy()

        amps = [0.06, 0.045, 0.032, 0.022, 0.015]
        c_step = max(1, G // 6)
        for m_idx, amp in enumerate(amps):
            target_cl = m_idx % n_clusters
            r_mask = cluster == target_cl
            c0 = m_idx * c_step
            c1 = min(G, (m_idx + 1) * c_step)
            if np.any(r_mask) and c1 > c0:
                profile[np.ix_(r_mask, np.arange(c0, c1))] += amp * rng.uniform(
                    0.8, 1.2, size=(int(r_mask.sum()), c1 - c0)
                )
        profile /= profile.sum(axis=1, keepdims=True)

        cell_depth = rng.lognormal(mean=np.log(260.0 if mod != "spatial" else 55.0), sigma=0.90, size=N)
        rates = cell_depth[:, None] * profile

        theta = 2.0 if mod != "atac" else 6.0
        gamma_rate = rng.gamma(shape=theta, scale=rates / theta)
        counts = rng.poisson(gamma_rate).astype(np.int32)
        if mod == "atac":
            counts = np.minimum(counts, 6)
        elif mod == "spatial":
            drop = rng.random(counts.shape) < 0.55
            counts[drop] = 0

        if G >= 6:
            for col, target_p in ((G - 3, 0.50), (G - 2, 0.05), (G - 1, max(2.0 / max(N, 1), 0.01))):
                m = rng.random(N) < target_p
                if not np.any(m):
                    m[0] = True
                counts[:, col] = np.where(m, rng.integers(1, 5, size=N, dtype=np.int32), 0)

        empty_rows = np.flatnonzero(counts.sum(axis=1) == 0)
        if len(empty_rows) > 0:
            counts[empty_rows, 0] = 1
        csr_primary = sp.csr_matrix(counts)

    n_blocks = max(10, min(20, N // 12))
    sample_block = (np.arange(N, dtype=np.int32) * n_blocks) // max(N, 1)

    pert = None
    n_perts = 0
    ctrl_grp = 0
    if mod == "screen":
        n_ctrl = max(16, N // 6)
        n_rem = max(N - n_ctrl, 1)
        n_other_perts = max(4, min(64 if N >= 10_000 else 24, n_rem // (120 if N >= 10_000 else 10)))
        n_perts = 1 + n_other_perts
        pert = np.zeros(N, dtype=np.int32)
        pert[n_ctrl:] = 1 + ((np.arange(n_rem, dtype=np.int32) * n_other_perts) // n_rem)

    n_donors = max(3, min(8 if N >= 10_000 else 6, N // 40))
    donors = np.arange(N, dtype=np.int32) % n_donors
    donor_ct = donors * n_clusters + cluster
    n_donor_ct = n_donors * n_clusters

    n_hvg = min(G, 64 if G < 2000 else 2000)
    n_pw = 64 if N < 2000 else 512
    tag = scale if scale != "custom" else "mini"

    write_bundle_from_parts(
        out_dir,
        csr_primary,
        name=f"{tag}_{mod}_{N}x{G}",
        modality=mod,
        sample_block=sample_block,
        cluster=cluster,
        n_clusters=n_clusters,
        perturbation=pert,
        n_perturbations=n_perts,
        control_group=ctrl_grp,
        donor_celltype=donor_ct,
        n_donor_celltypes=n_donor_ct,
        n_hvg=n_hvg,
        n_pathways=n_pw,
        shuffle_rows=True,
        compute_entropy=True,
        seed=seed,
    )
    G2 = max(16, min(64, G // 2))
    rng_m2 = np.random.default_rng(seed + 777)
    m2_rates = rng_m2.lognormal(mean=0.2, sigma=0.8, size=(N, G2))
    m2_counts = rng_m2.poisson(m2_rates).astype(np.int32)
    m2_drop = rng_m2.random((N, G2)) < 0.35
    m2_counts[m2_drop] = 0
    empty_m2 = np.flatnonzero(m2_counts.sum(axis=1) == 0)
    if len(empty_m2) > 0:
        m2_counts[empty_m2, 0] = 1
    return attach_paired_modality(out_dir, sp.csr_matrix(m2_counts), name_mod2="adt_companion")


def make_cohort_bundles(
    out_root: str | os.PathLike[str],
    *,
    scale: Literal["mini", "smoke", "quick"] = "smoke",
    modalities: tuple[str, ...] | list[str] = MODALITIES,
    seed: int = 2026,
) -> list[DatasetBundle]:
    """Generate a multi-modality benchmark cohort (`atlas`, `atac`, `screen`, `spatial`, `subcellular`)."""
    root = Path(out_root)
    root.mkdir(parents=True, exist_ok=True)
    bundles: list[DatasetBundle] = []
    for idx, m_raw in enumerate(modalities):
        mod = normalize_modality(m_raw)
        b = make_mini_bundle(root / mod, modality=mod, scale=scale, seed=seed + idx * 101)
        bundles.append(b)
    return bundles


# ---------------------------------------------------------------------------
# Deterministic Task Samplers & Pair-Randomness (`rho`) Evaluator
# ---------------------------------------------------------------------------


def draw_group_rows(
    labels: np.ndarray,
    *,
    min_frac: float,
    max_frac: float,
    seed: int,
    exclude_group: int | None = None,
    min_abs: int = 2,
    max_abs: int | None = None,
) -> tuple[np.ndarray, int]:
    """Draw a single group's sorted row indices matching target size fraction/bounds."""
    rng = np.random.default_rng(seed)
    N = len(labels)
    valid = labels >= 0
    if exclude_group is not None:
        valid = valid & (labels != exclude_group)
    u_grps, cnts = np.unique(labels[valid], return_counts=True)
    if len(u_grps) == 0:
        return np.arange(min(N, max(1, min_abs)), dtype=np.int64), 0

    lo = max(min_abs, int(round(min_frac * N)))
    hi = int(round(max_frac * N)) if max_abs is None else max_abs
    elig = u_grps[(cnts >= lo) & (cnts <= max(hi, lo))]
    if len(elig) == 0:
        # Pick group closest to midpoint target count
        target = 0.5 * (lo + max(hi, lo))
        chosen = int(u_grps[int(np.argmin(np.abs(cnts - target)))])
    else:
        chosen = int(rng.choice(elig))
    rows = np.flatnonzero(labels == chosen).astype(np.int64)
    return rows, chosen


def draw_sample_block_rows(bundle: DatasetBundle, seed: int) -> np.ndarray:
    """Draw 1 donor/lane/section block (`2-10%` of cells; coalesces consecutive small blocks if needed)."""
    rows, grp = draw_group_rows(bundle.sample_block, min_frac=0.02, max_frac=0.10, seed=seed)
    min_need = max(2, int(round(0.02 * bundle.n_obs)))
    if len(rows) < min_need:
        # Coalesce consecutive block IDs starting at `grp` until reaching 2% (Replogle lane rule)
        max_b = int(bundle.sample_block.max(initial=0)) + 1
        acc: list[np.ndarray] = [rows]
        tot = len(rows)
        cur = (grp + 1) % max(max_b, 1)
        while tot < min_need and cur != grp:
            extra = np.flatnonzero(bundle.sample_block == cur).astype(np.int64)
            acc.append(extra)
            tot += len(extra)
            cur = (cur + 1) % max(max_b, 1)
        rows = np.sort(np.unique(np.concatenate(acc)))
    return rows


def draw_cluster_rows(bundle: DatasetBundle, seed: int) -> np.ndarray:
    """Draw 1 cluster / cell-type (`1-5%` of cells)."""
    rows, _ = draw_group_rows(bundle.cluster, min_frac=0.01, max_frac=0.05, seed=seed)
    return rows


def draw_perturbation_rows(bundle: DatasetBundle, seed: int) -> np.ndarray:
    """Draw 1 non-control perturbation (`100-300` cells at Standard, scaled gracefully on smaller bundles)."""
    lo = 100 if bundle.n_obs >= 20_000 else max(3, bundle.n_obs // 60)
    hi = 300 if bundle.n_obs >= 20_000 else max(lo + 4, bundle.n_obs // 10)
    rows, _ = draw_group_rows(
        bundle.perturbation,
        min_frac=0.0,
        max_frac=1.0,
        min_abs=lo,
        max_abs=hi,
        exclude_group=bundle.control_group,
        seed=seed,
    )
    return rows


def draw_random_rows(n_obs: int, k: int, seed: int, *, sorted_rows: bool = True) -> np.ndarray:
    rng = np.random.default_rng(seed)
    eff_k = min(int(k), max(1, int(n_obs)))
    sel = rng.choice(n_obs, size=eff_k, replace=False).astype(np.int64)
    if sorted_rows:
        sel.sort()
    return sel


def effective_epoch_batch_size(n_obs: int, nominal_batch_size: int) -> int:
    """Return `nominal_batch_size` at normal scale, or `max(16, n_obs // 6)` when `n_obs <= nominal_batch_size`."""
    if n_obs > nominal_batch_size:
        return int(nominal_batch_size)
    return max(8, min(int(nominal_batch_size), max(16, n_obs // 6)))


def draw_epoch_batches(n_obs: int, batch_size: int, seed: int) -> list[np.ndarray]:
    """Generate 1 full-coverage shuffled epoch of row-index batches (`every cell visited once`)."""
    rng = np.random.default_rng(seed)
    eff_b = effective_epoch_batch_size(n_obs, batch_size)
    perm = rng.permutation(n_obs).astype(np.int64)
    return [np.sort(perm[i : min(i + eff_b, n_obs)]) for i in range(0, n_obs, eff_b)]


def draw_minibatches(n_obs: int, batch_size: int, n_batches: int, seed: int) -> list[np.ndarray]:
    """Draw `n_batches` uniform random sorted row-index minibatches (`64 x 256` at Quick/Standard scale)."""
    rng = np.random.default_rng(seed)
    eff_b = effective_epoch_batch_size(n_obs, batch_size)
    eff_nb = int(n_batches) if n_obs >= 4096 else max(4, min(int(n_batches), max(6, n_obs // max(eff_b, 1))))
    return [np.sort(rng.choice(n_obs, size=eff_b, replace=False).astype(np.int64)) for _ in range(eff_nb)]


def draw_perturbation_set_batches(bundle: DatasetBundle, seed: int) -> list[np.ndarray]:
    """Draw perturbation set batches (`16 perts x 64 cells + 64 controls`, scaled cleanly on mini bundles)."""
    rng = np.random.default_rng(seed)
    pert = bundle.perturbation
    ctrl_rows = np.flatnonzero(pert == bundle.control_group).astype(np.int64)
    u_grps, cnts = np.unique(pert[(pert >= 0) & (pert != bundle.control_group)], return_counts=True)

    if bundle.n_obs >= 50_000:
        n_batches = 500
        cells_per_p = 64
        n_perts_b = 16
        n_ctrl_b = min(64, len(ctrl_rows))
    else:
        n_batches = min(500, max(12, bundle.n_obs // 15))
        cells_per_p = int(min(64, max(2, np.median(cnts) if len(cnts) > 0 else 2)))
        n_ctrl_b = min(cells_per_p, len(ctrl_rows))
        n_perts_b = min(16, max(1, int((cnts >= cells_per_p).sum())))

    elig = u_grps[cnts >= cells_per_p]
    if len(elig) == 0:
        elig = u_grps
        cells_per_p = int(cnts.min()) if len(cnts) > 0 else 1
    n_perts_b = min(n_perts_b, len(elig))
    grp_members = {int(g): np.flatnonzero(pert == g).astype(np.int64) for g in elig}

    batches: list[np.ndarray] = []
    for _ in range(n_batches):
        chosen_g = rng.choice(elig, size=n_perts_b, replace=False)
        parts = [rng.choice(grp_members[int(g)], size=cells_per_p, replace=False) for g in chosen_g]
        if n_ctrl_b > 0:
            parts.append(rng.choice(ctrl_rows, size=n_ctrl_b, replace=False))
        batch_rows = np.sort(np.concatenate(parts).astype(np.int64))
        batches.append(batch_rows)
    return batches


def compute_pair_randomness_rho(batches: list[np.ndarray], labels: np.ndarray) -> tuple[float, float]:
    """Return `(rho, finite_sample_upper_bound)` measuring within-batch same-label pair clustering vs uniform."""
    valid_all = labels >= 0
    lab_valid = labels[valid_all]
    m_tot = len(lab_valid)
    if m_tot < 4 or not batches:
        return 1.0, 1.05
    _, cnt_all = np.unique(lab_valid, return_counts=True)
    c_f = cnt_all.astype(np.float64)
    p0 = float(np.sum(c_f * (c_f - 1.0)) / (m_tot * (m_tot - 1.0)))
    if p0 <= 0.0 or p0 >= 1.0:
        return 1.0, 1.05

    same_pairs = 0.0
    tot_pairs = 0.0
    K = int(labels.max(initial=0)) + 1
    for b in batches:
        lb = labels[b]
        lb = lb[lb >= 0]
        nb = len(lb)
        if nb < 2:
            continue
        tot_pairs += 0.5 * nb * (nb - 1)
        bc = np.bincount(lb, minlength=K).astype(np.float64)
        same_pairs += float(0.5 * np.sum(bc * (bc - 1.0)))

    if tot_pairs <= 0.0:
        return 1.0, 1.05
    rho = (same_pairs / tot_pairs) / p0
    # At >= 4,096 cells, strict 1.05 threshold; on tiny CI synthetic bundles, add 3.5-sigma finite-sample margin
    if m_tot >= 4096:
        limit = 1.05
    else:
        se_rho = np.sqrt(max((1.0 - p0) / max(p0 * tot_pairs, 1.0), 0.0))
        limit = 1.05 + 3.5 * float(se_rho)
    return float(rho), float(limit)


def draw_w3_shuffle_rows(n_obs: int, seed: int) -> np.ndarray:
    """Draw a uniform random permutation of an `80%` row subset (`curation.shuffle_subset_80pct`)."""
    rng = np.random.default_rng(seed)
    m = max(1, int(round(0.80 * n_obs)))
    sub = rng.choice(n_obs, size=m, replace=False).astype(np.int64)
    return rng.permutation(sub).astype(np.int64)


@dataclass(frozen=True)
class ShardSpec:
    row_start: int
    row_stop: int
    union_cols: np.ndarray  # int32[n_shard_cols]: permuted subset of 85-95% union feature IDs


def draw_w4_shard_specs(n_obs: int, n_vars: int, *, n_shards: int = 8, seed: int = 0) -> list[ShardSpec]:
    """Partition `n_obs` into `K = 8` shards, each keeping a random permuted `85-95%` subset of features."""
    rng = np.random.default_rng(seed)
    k_eff = min(int(n_shards), max(1, n_obs))
    bounds = [(i * n_obs) // k_eff for i in range(k_eff + 1)]
    specs: list[ShardSpec] = []
    covered = np.zeros(n_vars, dtype=bool)
    for s in range(k_eff):
        frac = float(rng.uniform(0.85, 0.95))
        g_s = max(1, min(n_vars, int(round(frac * n_vars))))
        chosen = rng.choice(n_vars, size=g_s, replace=False).astype(np.int32)
        if s == k_eff - 1 and not np.all(covered):
            missing = np.flatnonzero(~covered).astype(np.int32)
            chosen = np.unique(np.concatenate([chosen, missing]))
        covered[chosen] = True
        permuted = rng.permutation(chosen).astype(np.int32)
        specs.append(ShardSpec(row_start=bounds[s], row_stop=bounds[s + 1], union_cols=permuted))
    return specs
