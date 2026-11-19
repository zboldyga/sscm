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

ModalityType = Literal["screen", "atlas", "atac", "spatial"]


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
        return float(ef.get("level_2_feature_plus_depth", 0.0))

    def load_csr(self, *, mmap: bool = False) -> sp.csr_matrix:
        # On Windows, holding open `np.memmap` views prevents temporary directory cleanup; load cleanly unless huge.
        use_mmap = mmap and (os.name != "nt" or self.nnz >= 50_000_000)
        mode = "r" if use_mmap else None
        indptr = np.load(self.root / "X.indptr.npy", mmap_mode=mode)
        indices = np.load(self.root / "X.indices.npy", mmap_mode=mode)
        data = np.load(self.root / "X.data.npy", mmap_mode=mode)
        if use_mmap:
            indptr = np.asarray(indptr, dtype=np.int64)
            indices = np.asarray(indices)
            data = np.asarray(data)
        else:
            indptr = np.asarray(indptr, dtype=np.int64)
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

    def make_obs_df(self) -> pd.DataFrame:
        """Construct the canonical `AnnData.obs` DataFrame shared identically across all Python adapters."""
        cols: dict[str, Any] = {
            "sample_block": pd.Categorical(self.sample_block),
            "cluster": pd.Categorical(self.cluster, categories=np.arange(self.n_clusters, dtype=np.int32)),
        }
        if self.has_perturbations:
            cols["perturbation"] = pd.Categorical(
                np.where(self.perturbation >= 0, self.perturbation, -1),
                categories=np.arange(self.n_perturbations, dtype=np.int32),
            )
            # Replace -1 entries with NaN in Categorical via from_codes
            cols["perturbation"] = pd.Categorical.from_codes(
                self.perturbation, categories=[str(i) for i in range(self.n_perturbations)]
            )
        if self.has_donor_celltype:
            cols["donor_celltype"] = pd.Categorical.from_codes(
                self.donor_celltype, categories=[str(i) for i in range(self.n_donor_celltypes)]
            )
        cols["cluster_str"] = pd.Categorical.from_codes(
            self.cluster, categories=[str(i) for i in range(self.n_clusters)]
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
        meta = json.loads((root / "meta.json").read_text(encoding="utf-8"))
        with (
            np.load(root / "inputs.npz") as inp,
            np.load(root / "labels.npz") as lab,
            np.load(root / "gene_sets.npz") as gs,
        ):
            pw_shape = tuple(int(x) for x in gs["W_512_shape"])
            pw = sp.csc_matrix(
                (
                    np.array(gs["W_512_data"], copy=True),
                    np.array(gs["W_512_indices"], copy=True),
                    np.array(gs["W_512_indptr"], copy=True),
                ),
                shape=pw_shape,
            )
            return cls(
                root=root,
                meta=meta,
                size_factors=np.array(inp["size_factors"], dtype=np.float64, copy=True),
                hvg_indices=np.array(inp["hvg_indices"], dtype=np.int64, copy=True),
                marker_indices=np.array(inp["marker_indices"], dtype=np.int64, copy=True),
                mt_indices=np.array(inp["mt_indices"], dtype=np.int64, copy=True),
                single_high_col=int(inp["single_high_col"]),
                single_med_col=int(inp["single_med_col"]),
                single_low_col=int(inp["single_low_col"]),
                W_all_64=np.array(inp["W_all_64"], dtype=np.float32, copy=True),
                U_all_64=np.array(inp["U_all_64"], dtype=np.float32, copy=True),
                sample_block=np.array(lab["sample_block"], dtype=np.int32, copy=True),
                cluster=np.array(lab["cluster"], dtype=np.int32, copy=True),
                perturbation=np.array(lab["perturbation"], dtype=np.int32, copy=True),
                donor_celltype=np.array(lab["donor_celltype"], dtype=np.int32, copy=True),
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
    seed: int = 42,
) -> DatasetBundle:
    """Convert any `.h5ad` or `.npz` count matrix into a deterministic `DatasetBundle`."""
    src = Path(input_path)
    ds_name = name or src.stem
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


def make_mini_bundle(
    out_dir: str | os.PathLike[str],
    *,
    modality: ModalityType = "screen",
    n_obs: int = 240,
    n_vars: int = 120,
    seed: int = 2026,
) -> DatasetBundle:
    """Generate a deterministic, realistic synthetic mini-bundle with orthogonal spectral blocks & biological skew."""
    rng = np.random.default_rng(seed)
    N, G = int(n_obs), int(n_vars)

    # Power-law gene abundance profile + 5 orthogonal cell-state modules scaled multiplicatively by cell capture depth
    gene_share = (np.arange(1, G + 1, dtype=np.float64) ** -0.95)
    gene_share /= gene_share.sum()
    profile = np.broadcast_to(gene_share[None, :], (N, G)).copy()

    n_clusters = max(4, min(8, N // 30))
    cluster = (np.arange(N, dtype=np.int32) * n_clusters) // N
    amps = [0.06, 0.045, 0.032, 0.022, 0.015]
    c_step = max(1, G // 6)
    for m_idx, amp in enumerate(amps):
        target_cl = m_idx % n_clusters
        r_mask = cluster == target_cl
        c0 = m_idx * c_step
        c1 = min(G, (m_idx + 1) * c_step)
        if np.any(r_mask) and c1 > c0:
            profile[np.ix_(r_mask, np.arange(c0, c1))] += amp * rng.uniform(0.8, 1.2, size=(int(r_mask.sum()), c1 - c0))
    profile /= profile.sum(axis=1, keepdims=True)

    cell_depth = rng.lognormal(mean=np.log(260.0 if modality != "spatial" else 55.0), sigma=0.90, size=N)
    rates = cell_depth[:, None] * profile

    # Overdispersed Negative-Binomial (Gamma-Poisson) counts
    theta = 2.0 if modality != "atac" else 6.0
    gamma_rate = rng.gamma(shape=theta, scale=rates / theta)
    counts = rng.poisson(gamma_rate).astype(np.int32)
    if modality == "atac":
        counts = np.minimum(counts, 6)
    elif modality == "spatial":
        drop = rng.random(counts.shape) < 0.55
        counts[drop] = 0

    # Ensure High (~50%), Med (~5%), Low (~0.5-2%) sparsity columns exist even on small `N x G`
    if G >= 6:
        for col, target_p in ((G - 3, 0.50), (G - 2, 0.05), (G - 1, max(2.0 / max(N, 1), 0.01))):
            m = rng.random(N) < target_p
            if not np.any(m):
                m[0] = True
            counts[:, col] = np.where(m, rng.integers(1, 5, size=N, dtype=np.int32), 0)

    # Ensure every cell has >= 1 count so normalization exercises nontrivial scaling everywhere
    empty_rows = np.flatnonzero(counts.sum(axis=1) == 0)
    if len(empty_rows) > 0:
        counts[empty_rows, 0] = 1

    # Sample blocks (2-10% per block -> ~12-20 blocks)
    n_blocks = max(10, min(20, N // 12))
    sample_block = (np.arange(N, dtype=np.int32) * n_blocks) // N

    pert = None
    n_perts = 0
    ctrl_grp = 0
    if modality == "screen":
        # Control group `0` holds ~15% of cells, remaining groups hold ~8-16 cells each on mini (`100-300` at 1M)
        n_ctrl = max(16, N // 6)
        n_rem = max(N - n_ctrl, 1)
        n_other_perts = max(4, min(24, n_rem // 10))
        n_perts = 1 + n_other_perts
        pert = np.zeros(N, dtype=np.int32)
        pert[n_ctrl:] = 1 + ((np.arange(n_rem, dtype=np.int32) * n_other_perts) // n_rem)

    # Donor x cell-type groups (present on screen/atlas/atac/spatial mini bundles when >= 8 groups)
    n_donors = max(3, min(6, N // 40))
    donors = np.arange(N, dtype=np.int32) % n_donors
    donor_ct = donors * n_clusters + cluster
    n_donor_ct = n_donors * n_clusters

    n_hvg = min(G, 64 if G < 2000 else 2000)
    n_pw = 64 if N < 2000 else 512

    return write_bundle_from_parts(
        out_dir,
        sp.csr_matrix(counts),
        name=f"mini_{modality}_{N}x{G}",
        modality=modality,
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
