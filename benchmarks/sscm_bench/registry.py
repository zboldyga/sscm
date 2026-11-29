"""Canonical `<family>.<operation>` benchmark operation registry and filtering logic.

Every benchmark workload has a self-descriptive `<family>.<operation>` identifier, an explicit
decision tier (`"A"`, `"B"`, `"C"`, or `"diagnostic"`), dataset capability flags, cold-cache
applicability, and explicit memory/latency/accuracy guardrails.
"""

from __future__ import annotations

import fnmatch
from collections.abc import Iterable, Sequence
from dataclasses import dataclass, field
from typing import Literal

TierName = Literal["A", "B", "C", "diagnostic"]

TIERS: tuple[TierName, ...] = ("A", "B", "C", "diagnostic")

FAMILIES: tuple[str, ...] = (
    "storage",
    "batch",
    "subset",
    "gpu_loader",
    "gpu_train",
    "curation",
    "stats",
    "linalg",
    "transforms",
    "de",
    "feature_read",
    "diagnostic",
)


@dataclass(frozen=True)
class OperationSpec:
    """Metadata, applicability requirements, and guardrails for a single benchmark operation."""

    name: str
    tier: TierName
    description: str
    secondary_tier: TierName | None = None
    needs_perturbations: bool = False
    needs_donor_celltype: bool = False
    needs_paired_modality: bool = False
    gpu_only: bool = False
    skip_on_atac: bool = False
    supports_cold: bool = False
    uncapped: bool = False
    is_stream: bool = False
    guardrails: dict[str, float] = field(default_factory=dict)

    @property
    def family(self) -> str:
        return self.name.split(".", 1)[0]

    @property
    def operation(self) -> str:
        return self.name.split(".", 1)[1]


_SPECS: tuple[OperationSpec, ...] = (
    # ------------------------------------------------------------------ storage.*
    OperationSpec(
        name="storage.ingest_chunks",
        tier="A",
        description="10,000-row chunked count ingestion to durable (fsync'd) on-disk container + peak working RAM.",
        uncapped=True,
        guardrails={"max_peak_working_mb_at_1m": 2048.0},
    ),
    OperationSpec(
        name="storage.footprint_and_open",
        tier="A",
        secondary_tier="C",
        description=(
            "On-disk bytes, bits/nnz, ratio to empirical Shannon level_2 floor, resident RAM after open (Tier A), "
            "and warm/cold container open latency (Tier C) alongside archival gzip/lzf/zstd size references."
        ),
        supports_cold=True,
        guardrails={"max_sscm_ram_to_disk_ratio": 1.05, "max_sscm_c_heap_ratio": 0.01},
    ),
    OperationSpec(
        name="storage.materialize_normalized",
        tier="C",
        description=(
            "Build and persist normalized float32 matrix for eager two-copy baselines (CSR/CSC); "
            "0.0 s ('lazy_on_the_fly') for SSCM and BPCells."
        ),
        uncapped=True,
    ),
    OperationSpec(
        name="storage.convert_h5ad",
        tier="B",
        description=(
            "Out-of-core streaming conversion from uncompressed CSR .h5ad to target container + fsync, "
            "verifying bounded O(1 chunk) peak working RAM vs raw CSR / output Store size."
        ),
        uncapped=True,
        guardrails={"max_peak_working_mb_at_1m": 1536.0, "max_sscm_peak_to_raw_csr_ratio": 0.65},
    ),
    # ------------------------------------------------------------------ batch.* (Tier A)
    OperationSpec(
        name="batch.epoch_hvg_256",
        tier="A",
        description=(
            "1 shuffled epoch of 256-row batches on normalized 2,000 HVGs (pair-randomness rho <= 1.05), "
            "recording consumer-included and producer-only times + warm/cold disk I/O."
        ),
        supports_cold=True,
        is_stream=True,
        guardrails={"max_pair_rho": 1.05},
    ),
    OperationSpec(
        name="batch.epoch_all_4096",
        tier="A",
        description=(
            "1 shuffled epoch of 4,096-row raw count batches across all features (pair-randomness rho <= 1.05), "
            "recording consumer-included and producer-only times + warm/cold disk I/O."
        ),
        supports_cold=True,
        is_stream=True,
        guardrails={"max_pair_rho": 1.05},
    ),
    OperationSpec(
        name="batch.perturbation_sets",
        tier="A",
        description="500 set batches (16 random perturbations + control pool, normalized 2,000 HVGs; screen datasets).",
        needs_perturbations=True,
        is_stream=True,
    ),
    OperationSpec(
        name="batch.paired_multimodal",
        tier="A",
        description=(
            "1 shuffled epoch of 256-row synchronized batches across paired modalities "
            "(primary normalized HVGs + companion modality normalized features, e.g. RNA+ATAC / RNA+ADT / Velocity; "
            "pair-randomness rho <= 1.05)."
        ),
        needs_paired_modality=True,
        supports_cold=True,
        is_stream=True,
        guardrails={"max_pair_rho": 1.05},
    ),
    OperationSpec(
        name="batch.tokens_256",
        tier="A",
        description=(
            "Stream 64 random 256-row CPU foundation-model padded token batches (col_ids, values, lengths) "
            "across normalized features (exercising C11 pack_csr_tokens on CPU without requiring a GPU)."
        ),
        supports_cold=True,
        is_stream=True,
    ),
    # ------------------------------------------------------------------ subset.* (Tier A & C)
    OperationSpec(
        name="subset.sample_block",
        tier="A",
        description="Extract 1 donor/lane/section block (2-10% of rows), raw counts across all features.",
        supports_cold=True,
    ),
    OperationSpec(
        name="subset.cluster_raw",
        tier="A",
        description="Extract 1 cluster or cell-type (1-5% of rows), raw counts across all features.",
        supports_cold=True,
    ),
    OperationSpec(
        name="subset.cluster_norm_hvg",
        tier="A",
        description="Extract 1 cluster or cell-type (1-5% of rows), normalized values on 2,000 HVGs.",
        supports_cold=True,
    ),
    OperationSpec(
        name="subset.perturbation_raw",
        tier="A",
        description="Extract 1 perturbation group (100-300 rows), raw counts across all features (screen datasets).",
        needs_perturbations=True,
        supports_cold=True,
    ),
    OperationSpec(
        name="subset.perturbation_norm_hvg",
        tier="A",
        description="Extract 1 perturbation group (100-300 rows), normalized values on 2,000 HVGs (screen datasets).",
        needs_perturbations=True,
        supports_cold=True,
    ),
    OperationSpec(
        name="subset.random_4096",
        tier="A",
        description="Extract 4,096 uniformly random rows, raw counts across all features.",
        supports_cold=True,
    ),
    OperationSpec(
        name="subset.random_1000",
        tier="A",
        description="Extract 1,000 uniformly random rows, raw counts across all features.",
        supports_cold=True,
    ),
    OperationSpec(
        name="subset.random_10k_norm_hvg",
        tier="A",
        description=(
            "Extract up to 10,000 uniformly random rows on normalized 2,000 HVGs "
            "(exercising the R > 8,192 two-pass CSR extraction regime)."
        ),
        supports_cold=True,
    ),
    OperationSpec(
        name="subset.all_perturbations_sweep",
        tier="A",
        description="Visit every perturbation group plus control pool in turn on normalized HVGs (screen datasets).",
        needs_perturbations=True,
        is_stream=True,
    ),
    OperationSpec(
        name="subset.all_obs_norm_hvg",
        tier="C",
        description="Materialize all observations x 2,000 HVGs normalized sparse matrix.",
        supports_cold=True,
        guardrails={"max_ratio_to_best": 2.0},
    ),
    # ------------------------------------------------------------------ gpu_loader.* & gpu_train.* (Tier A)
    OperationSpec(
        name="gpu_loader.dense_hvg_256",
        tier="A",
        description="On-device dense float32[256, 2000] HVG normalized batch decode + device_bytes_per_nnz.",
        gpu_only=True,
    ),
    OperationSpec(
        name="gpu_loader.dense_hvg_4096",
        tier="A",
        description="On-device dense float32[4096, 2000] HVG normalized batch decode (VRAM-resident store).",
        gpu_only=True,
    ),
    OperationSpec(
        name="gpu_loader.dense_hvg_4096_stream",
        tier="A",
        description="Zero-VRAM PCIe compressed record streaming + GPU warp decode into float32[4096, 2000].",
        gpu_only=True,
    ),
    OperationSpec(
        name="gpu_loader.dense_all_4096",
        tier="A",
        description="On-device dense float32[4096, G] raw count batch decode across all features (non-ATAC).",
        gpu_only=True,
        skip_on_atac=True,
    ),
    OperationSpec(
        name="gpu_loader.perturbation_sets",
        tier="A",
        description="On-device dense HVG normalized perturbation-set batch decode (screen datasets).",
        needs_perturbations=True,
        gpu_only=True,
    ),
    OperationSpec(
        name="gpu_loader.sparse_csr_4096",
        tier="A",
        description="On-device sparse CSR batch decode (4,096 random rows, all features, zero host round-trip).",
        gpu_only=True,
    ),
    OperationSpec(
        name="gpu_loader.tokens_4096",
        tier="A",
        description="On-device padded foundation-model token decode (col_ids, values, lengths) for 4,096 rows.",
        gpu_only=True,
    ),
    OperationSpec(
        name="gpu_train.count_vae_epoch",
        tier="A",
        description="End-to-end PyTorch bf16 Negative-Binomial CountVAE forward + backward + AdamW step throughput.",
        gpu_only=True,
    ),
    OperationSpec(
        name="gpu_train.token_transformer",
        tier="A",
        description="End-to-end PyTorch bf16 FlashAttention Gene-Token Transformer pretraining step throughput.",
        gpu_only=True,
    ),
    # ------------------------------------------------------------------ curation.* (Tier B)
    OperationSpec(
        name="curation.shuffle_subset_80pct",
        tier="B",
        description="Out-of-core 80% random-permutation subset rewrite + fsync (<= 2 GB peak working RAM at 1M).",
        uncapped=True,
        guardrails={"max_peak_working_mb_at_1m": 2048.0},
    ),
    OperationSpec(
        name="curation.concat_8_shards_union",
        tier="B",
        description=(
            "Out-of-core merge of K=8 on-disk shards (85-95% permuted features each) onto union feature space + fsync "
            "(<= 2 GB peak working RAM at 1M)."
        ),
        uncapped=True,
        guardrails={"max_peak_working_mb_at_1m": 2048.0},
    ),
    OperationSpec(
        name="curation.sort_by_condition",
        tier="B",
        description=(
            "End-to-end condition-sorting rewrite (`adata[perm].copy()` + durable on-disk write + fsync) "
            "into contiguous perturbation / donor-celltype / cluster blocks + peak working RAM."
        ),
        uncapped=True,
        guardrails={"max_peak_working_mb_at_1m": 2048.0},
    ),
    OperationSpec(
        name="curation.view_and_compact_hvg",
        tier="B",
        description=(
            "Two-rule subset curation on 5% rows x HVGs: measures O(1) zero-copy view latency "
            "plus explicit `.copy()` compaction + write + fsync and compacted-to-parent RAM ratio."
        ),
        uncapped=True,
        guardrails={"max_sscm_view_ms": 10.0, "max_sscm_compacted_ratio": 0.25},
    ),
    # ------------------------------------------------------------------ stats.* (Tier B & C)
    OperationSpec(
        name="stats.subset_0p1pct_raw",
        tier="B",
        description="Non-materializing per-feature nnz, mean, var on 0.1% random rows (raw) + proportionality ratio.",
    ),
    OperationSpec(
        name="stats.subset_0p1pct_norm",
        tier="B",
        description="Non-materializing per-feature nnz, mean, var on 0.1% random rows (normalized) + proportionality ratio.",
    ),
    OperationSpec(
        name="stats.subset_cluster_norm",
        tier="B",
        description="Non-materializing per-feature nnz, mean, var on 1 cluster (1-5% rows, normalized) + proportionality.",
    ),
    OperationSpec(
        name="stats.grouped_all_perturbations",
        tier="B",
        description="Grouped per-feature nnz, mean, var across all perturbation groups (~9,900 groups; screen datasets).",
        needs_perturbations=True,
    ),
    OperationSpec(
        name="stats.full_qc_raw",
        tier="C",
        description="Full raw count QC scan: per-cell total/nnz/mitochondrial counts and per-feature nnz/sum/var.",
        supports_cold=True,
        guardrails={"max_ratio_to_best": 2.0},
    ),
    OperationSpec(
        name="stats.full_mean_var_norm",
        tier="C",
        description="Full normalized pass computing per-feature float64 mean and variance across all cells.",
        guardrails={"max_ratio_to_best": 2.0},
    ),
    OperationSpec(
        name="stats.grouped_clusters",
        tier="C",
        description="Grouped per-feature nnz, mean, var on normalized values across clusters/cell-types (20-200 groups).",
        guardrails={"max_ratio_to_best": 2.0},
    ),
    OperationSpec(
        name="stats.grouped_pseudobulk_sum",
        tier="B",
        description="Grouped exact raw count sums across donor x cell-type groups (~200-1,000 groups) for pseudobulk DE.",
        needs_donor_celltype=True,
    ),
    OperationSpec(
        name="stats.grouped_markers_64",
        tier="C",
        description="Grouped per-feature nnz, mean, var on 64 marker features across clusters/cell-types.",
        guardrails={"max_ratio_to_best": 2.0},
    ),
    OperationSpec(
        name="stats.grouped_cluster_medians",
        tier="C",
        description=(
            "Exact per-cluster normalized feature medians Y[K, G] across clusters/cell-types "
            "(NS-Forest Binary Expression Score & Spapros quantile constraints)."
        ),
    ),
    # ------------------------------------------------------------------ linalg.* (Tier B & C)
    OperationSpec(
        name="linalg.spmm_right_all_64",
        tier="B",
        description="All-feature right dense product N @ W (K=64) on normalized values using the single open store.",
    ),
    OperationSpec(
        name="linalg.spmm_left_all_64",
        tier="B",
        description=(
            "All-feature left dense product N.T @ U (K=64) on the identical open store (zero transpose copy), "
            "reporting right/left orientation symmetry ratio."
        ),
        guardrails={"max_retained_working_mb": 256.0, "max_sscm_pool_arena_mb": 64.0},
    ),
    OperationSpec(
        name="linalg.spmm_left_all_192",
        tier="B",
        description=(
            "Wide-panel all-feature left dense product N.T @ U_192 (K=192 > 128) on the single open store, "
            "exercising multi-panel 1-decode X.T @ Q across tile_rows=1 and tile_rows>1."
        ),
        guardrails={"max_retained_working_mb": 256.0, "max_sscm_pool_arena_mb": 64.0},
    ),
    OperationSpec(
        name="linalg.spmm_left_subset_0p1pct",
        tier="B",
        description="Non-materializing subset left product N_S.T @ U_S (0.1% random rows, K=64) + proportionality ratio.",
    ),
    OperationSpec(
        name="linalg.spmm_left_subset_cluster",
        tier="B",
        description="Non-materializing subset left product N_S.T @ U_S (1-5% cluster rows, K=64) + proportionality ratio.",
    ),
    OperationSpec(
        name="linalg.pca_hvg_50",
        tier="B",
        description=(
            "50-component zero-centered PCA on normalized 2,000 HVGs (matched float32/float64 gram_dtype, "
            "verifying principal subspace cosine >= 0.999)."
        ),
        guardrails={"min_subspace_cosine": 0.999, "max_retained_working_mb": 256.0},
    ),
    OperationSpec(
        name="linalg.pca_wide_150",
        tier="B",
        description=(
            "150-component zero-centered randomized PCA (ncols=165 > 128) over up to 10,000 wide variable features, "
            "verifying principal subspace cosine >= 0.999 and bounded pool scratch."
        ),
        guardrails={"min_subspace_cosine": 0.999, "max_retained_working_mb": 256.0, "max_sscm_pool_arena_mb": 64.0},
    ),
    OperationSpec(
        name="linalg.pathway_scores_512",
        tier="B",
        description="512 pathway/gene-set scores minus matched expression-bin controls via sparse N @ W_512.",
    ),
    OperationSpec(
        name="linalg.feature_rollup_sparse",
        tier="B",
        description=(
            "Sparse column-space feature aggregation X_raw @ M_rollup -> sparse CSR [N, G_out] "
            "(scATAC Gene Activity peaks->genes, Long-read isoforms->genes, 16S ASVs->taxa, scCNV window re-binning)."
        ),
    ),
    OperationSpec(
        name="linalg.spatial_morans_i",
        tier="B",
        description=(
            "Spatial/kNN neighborhood graph aggregation W_graph @ X_norm + all-feature Moran's I autocorrelation "
            "(spatial transcriptomics SVG/niche smoothing and RNA velocity moment aggregation)."
        ),
    ),
    OperationSpec(
        name="linalg.spmm_left_hvg_64",
        tier="C",
        description="Variable-feature left dense product N_hvg.T @ U (K=64) on normalized 2,000 HVGs.",
        guardrails={"max_ratio_to_best": 2.0},
    ),
    OperationSpec(
        name="linalg.overlapping_group_spgemm",
        tier="C",
        description=(
            "Overlapping (neighborhood x group) left-multiply raw count aggregation P = A.T @ X_raw "
            "(miloDE / SCEPTRE left SpGEMM, ~10 overlapping neighborhoods/cell)."
        ),
    ),
    OperationSpec(
        name="linalg.graph_minkowski_p3",
        tier="C",
        description=(
            "All-feature Minkowski p=3 kNN neighborhood residual "
            "D_3(g) = (sum_i |X_norm[i,g] - (W_graph @ X_norm)[i,g]|^3)^(1/3) across all features (geneBasis)."
        ),
        guardrails={"max_retained_working_mb": 256.0},
    ),
    # ------------------------------------------------------------------ transforms.* (Tier B & C)
    OperationSpec(
        name="transforms.raw_spmm_64",
        tier="C",
        description=(
            "Pure integer count right dense product X_raw @ W (K=64, SSCM_EVAL_RAW), "
            "directly paired with linalg.spmm_right_all_64 (norm + log1p, SSCM_EVAL_LUT)."
        ),
    ),
    OperationSpec(
        name="transforms.tfidf_spmm_64",
        tier="B",
        description=(
            "scATAC-seq / count TF-IDF + log1p right dense product log1p((X / row_sum) * idf_g * 1e4) @ W (K=64): "
            "0-byte lazy COLMUL+LOG1P in SSCM/BPCells vs materialized float32 TF-IDF CSR/CSC."
        ),
    ),
    OperationSpec(
        name="transforms.tfidf_pca_50",
        tier="B",
        description=(
            "50-component zero-centered PCA/LSI on TF-IDF + log1p top 2,000 variable features "
            "(verifying principal subspace cosine >= 0.999)."
        ),
        guardrails={"min_subspace_cosine": 0.999},
    ),
    OperationSpec(
        name="transforms.tfidf_lsi_wide_50",
        tier="B",
        description=(
            "50-component zero-centered TF-IDF LSI/SVD via iterative randomized SVD over wide variable features "
            "(up to 25,000 peaks/features, matching real scATAC/Multiome LSI; subspace cosine >= 0.999)."
        ),
        guardrails={"min_subspace_cosine": 0.999},
    ),
    OperationSpec(
        name="transforms.clr_cell_spmm_64",
        tier="B",
        description=(
            "Per-cell Centered Log-Ratio (Seurat margin=1) right dense product log1p(X * inv_g_row) @ W (K=64): "
            "0-byte lazy ROWMUL+LOG1P (LUT16) in SSCM/BPCells vs materialized float32 CLR CSR/CSC (CITE-seq / 16S)."
        ),
    ),
    OperationSpec(
        name="transforms.clr_feature_spmm_64",
        tier="B",
        description=(
            "Per-feature Centered Log-Ratio (Seurat margin=2 / muon default) right dense product log1p(X * inv_g_col) @ W (K=64): "
            "0-byte lazy COLMUL+LOG1P (inline) in SSCM/BPCells vs materialized float32 CLR CSR/CSC (CITE-seq / 16S)."
        ),
    ),
    OperationSpec(
        name="transforms.control_subtract_pert_means",
        tier="B",
        description=(
            "Grouped per-perturbation mean and variance on control-subtracted (norm_log1p - mu_ntc) across all "
            "features (0-byte lazy LowRankOffset in SSCM vs algebraic post-subtraction; screen datasets)."
        ),
        needs_perturbations=True,
    ),
    OperationSpec(
        name="transforms.control_subtract_spmm_64",
        tier="B",
        description=(
            "All-feature control-subtracted right dense product (norm_log1p - mu_ctrl) @ W (K=64): "
            "0-byte lazy LowRankOffset in SSCM vs algebraic post-subtraction (naive subtraction densifies N x G)."
        ),
    ),
    OperationSpec(
        name="transforms.control_subtract_batch_hvg",
        tier="B",
        description=(
            "Stream 64 random 256-cell minibatches of dense float32[256, 2000] control-subtracted HVG features "
            "(norm_log1p - mu_ctrl) in warm and cold modes."
        ),
        supports_cold=True,
        is_stream=True,
    ),
    OperationSpec(
        name="transforms.zscore_spmm_64",
        tier="B",
        description=(
            "All-feature Z-score standardized right dense product ((norm_log1p - mu_g) / std_g) @ W (K=64): "
            "0-byte lazy c_post + LowRankOffset in SSCM vs algebraic standardization (sc.pp.scale densifies N x G)."
        ),
    ),
    OperationSpec(
        name="transforms.zscore_batch_hvg",
        tier="B",
        description=(
            "Stream 64 random 256-cell minibatches of dense float32[256, 2000] Z-score standardized HVG features "
            "((norm_log1p - mu_g) / std_g) in warm and cold modes."
        ),
        supports_cold=True,
        is_stream=True,
    ),
    # ------------------------------------------------------------------ de.* (Tier B)
    OperationSpec(
        name="de.wilcoxon_cluster_vs_rest",
        tier="B",
        description="Bounded-RAM Mann-Whitney U and tie-corrected z per cluster vs rest across all features (<= 2 GB at 1M).",
        uncapped=True,
        guardrails={"max_peak_working_mb_at_1m": 2048.0, "max_retained_working_mb": 256.0, "max_sscm_pool_arena_mb": 64.0},
    ),
    OperationSpec(
        name="de.wilcoxon_pert_vs_control",
        tier="B",
        description="Bounded-RAM Mann-Whitney U and tie-corrected z per perturbation vs control pool (screen datasets).",
        needs_perturbations=True,
        uncapped=True,
        guardrails={"max_peak_working_mb_at_1m": 2048.0, "max_retained_working_mb": 256.0, "max_sscm_pool_arena_mb": 64.0},
    ),
    OperationSpec(
        name="de.wilcoxon_pert_vs_rest",
        tier="B",
        description="Bounded-RAM Mann-Whitney U and tie-corrected z per perturbation vs other perturbed cells (screen).",
        needs_perturbations=True,
        uncapped=True,
        guardrails={"max_peak_working_mb_at_1m": 2048.0, "max_retained_working_mb": 256.0, "max_sscm_pool_arena_mb": 64.0},
    ),
    OperationSpec(
        name="de.combinatorial_bitmask_2gene",
        tier="C",
        description=(
            "Binarize top M=min(256, G) HVG/marker features and compute exact 2-gene cluster-0 contingency counts "
            "and minimum 4-gate hypergeometric z-score across all C(M,2) pairs (COMET)."
        ),
    ),
    OperationSpec(
        name="de.sparse_hist_split_256",
        tier="C",
        description=(
            "Build exact 256-bin feature split histograms with implicit zero-bin subtraction on [0.0, max_log1p] "
            "and return best per-feature Gini impurity gain across HVGs (NS-Forest / Spapros / CHOIR)."
        ),
    ),
    OperationSpec(
        name="de.hurdle_mast_ols",
        tier="C",
        description=(
            "Exact two-part MAST Hurdle sufficient statistics S = I(X>0).T @ Z and positive-cell OLS coefficients "
            "beta_g = G_g^-1 b_g across HVGs on cell design matrix Z in R^{N x 5}."
        ),
    ),
    OperationSpec(
        name="de.nb_irls_weighted_step",
        tier="C",
        description=(
            "1-step non-separable Negative Binomial GLM working-weight score gradient and dispersion score across "
            "top min(512, len(hvg)) HVGs (NEBULA-HL / tradeSeq / SCEPTRE Stage 1)."
        ),
    ),
    # ------------------------------------------------------------------ feature_read.* (Tier C guardrails)
    OperationSpec(
        name="feature_read.single_high",
        tier="C",
        description="Single high-density (~50% detected) feature dense normalized read (<= 250 ms warm / <= 1.0 s cold at 1M).",
        supports_cold=True,
        guardrails={"max_warm_s_at_1m": 0.25, "max_cold_s_at_1m": 1.0},
    ),
    OperationSpec(
        name="feature_read.single_med",
        tier="C",
        description="Single medium-density (~5% detected) feature dense normalized read (<= 250 ms warm / <= 1.0 s cold at 1M).",
        supports_cold=True,
        guardrails={"max_warm_s_at_1m": 0.25, "max_cold_s_at_1m": 1.0},
    ),
    OperationSpec(
        name="feature_read.single_low",
        tier="C",
        description="Single low-density (~0.5% detected) feature dense normalized read (<= 250 ms warm / <= 1.0 s cold at 1M).",
        supports_cold=True,
        guardrails={"max_warm_s_at_1m": 0.25, "max_cold_s_at_1m": 1.0},
    ),
    OperationSpec(
        name="feature_read.markers_64_dense_norm",
        tier="C",
        description="64 marker features across all cells as dense float32 normalized (<= 1.0 s warm / <= 2.5 s cold at 1M).",
        supports_cold=True,
        guardrails={"max_warm_s_at_1m": 1.0, "max_cold_s_at_1m": 2.5},
    ),
    OperationSpec(
        name="feature_read.markers_64_sparse_raw",
        tier="C",
        description="64 marker features across all cells as sparse CSC raw counts (<= 1.0 s warm / <= 2.5 s cold at 1M).",
        supports_cold=True,
        guardrails={"max_warm_s_at_1m": 1.0, "max_cold_s_at_1m": 2.5},
    ),
    # ------------------------------------------------------------------ diagnostic.*
    OperationSpec(
        name="diagnostic.random_1pct_rows",
        tier="diagnostic",
        description="Diagnostic (unranked): extract 1% uniformly random rows, raw counts across all features.",
    ),
    OperationSpec(
        name="diagnostic.all_features_blocks_256",
        tier="diagnostic",
        description="Diagnostic (unranked): stream all features in 256-column sparse blocks across all cells (normalized).",
        supports_cold=True,
        is_stream=True,
    ),
)

OPERATIONS: dict[str, OperationSpec] = {spec.name: spec for spec in _SPECS}


def get_operation(name: str) -> OperationSpec:
    """Return the `OperationSpec` for `name`, raising `KeyError` with helpful suggestions if unknown."""
    if name not in OPERATIONS:
        raise KeyError(
            f"Unknown benchmark operation {name!r}. Run `list-ops` to view all {len(OPERATIONS)} canonical "
            "<family>.<operation> names."
        )
    return OPERATIONS[name]


def _split_csv_or_iter(val: str | Sequence[str] | None) -> list[str]:
    if val is None:
        return []
    if isinstance(val, str):
        return [tok.strip() for tok in val.split(",") if tok.strip()]
    out: list[str] = []
    for item in val:
        out.extend(tok.strip() for tok in str(item).split(",") if tok.strip())
    return out


def filter_operations(
    *,
    tiers: str | Sequence[str] | None = None,
    ops: str | Sequence[str] | None = None,
    include_gpu: bool = True,
    has_perturbations: bool | None = None,
    has_donor_celltype: bool | None = None,
    has_paired_modality: bool | None = None,
    modality: str | None = None,
) -> list[OperationSpec]:
    """Filter canonical `OperationSpec` entries by tier names, glob patterns, and dataset capabilities."""
    tier_tokens = _split_csv_or_iter(tiers)
    norm_tiers: set[str] | None = None
    if tier_tokens:
        norm_tiers = set()
        for t in tier_tokens:
            tl = t.lower()
            if tl in ("diag", "diagnostic", "diagnostics"):
                norm_tiers.add("diagnostic")
            elif tl.upper() in ("A", "B", "C"):
                norm_tiers.add(tl.upper())
            elif tl == "all":
                norm_tiers.update(TIERS)
            else:
                raise ValueError(f"Unknown tier {t!r}; expected one of A, B, C, diagnostic, or all.")

    op_patterns = _split_csv_or_iter(ops)
    for pat in op_patterns:
        if not any(fnmatch.fnmatchcase(op_name, pat) for op_name in OPERATIONS):
            raise ValueError(
                f"Operation pattern {pat!r} matched 0 registered operations. "
                f"Valid families: {', '.join(FAMILIES)}."
            )

    selected: list[OperationSpec] = []
    is_atac = (modality or "").lower() in ("atac", "scatac", "scatac-seq")
    for spec in _SPECS:
        if norm_tiers is not None and spec.tier not in norm_tiers and (
            spec.secondary_tier is None or spec.secondary_tier not in norm_tiers
        ):
            continue
        if op_patterns and not any(fnmatch.fnmatchcase(spec.name, pat) for pat in op_patterns):
            continue
        if not include_gpu and spec.gpu_only:
            continue
        if has_perturbations is False and spec.needs_perturbations:
            continue
        if has_donor_celltype is False and spec.needs_donor_celltype:
            continue
        if has_paired_modality is False and spec.needs_paired_modality:
            continue
        if is_atac and spec.skip_on_atac:
            continue
        selected.append(spec)
    return selected


LIFECYCLE_STORAGE_OPS: tuple[str, ...] = (
    "storage.ingest_chunks",
    "storage.materialize_normalized",
    "storage.footprint_and_open",
)

SUITE_PRESETS: dict[str, tuple[str, ...]] = {
    "quick": (
        "storage.ingest_chunks",
        "storage.footprint_and_open",
        "storage.convert_h5ad",
        "batch.epoch_hvg_256",
        "batch.tokens_256",
        "subset.cluster_norm_hvg",
        "subset.random_4096",
        "subset.random_10k_norm_hvg",
        "curation.view_and_compact_hvg",
        "stats.full_qc_raw",
        "stats.full_mean_var_norm",
        "stats.grouped_clusters",
        "stats.grouped_pseudobulk_sum",
        "linalg.spmm_right_all_64",
        "linalg.spmm_left_all_64",
        "linalg.spmm_left_all_192",
        "linalg.spmm_left_subset_cluster",
        "linalg.pca_hvg_50",
        "linalg.pca_wide_150",
        "linalg.feature_rollup_sparse",
        "linalg.spatial_morans_i",
        "transforms.tfidf_spmm_64",
        "transforms.zscore_spmm_64",
        "de.wilcoxon_cluster_vs_rest",
        "feature_read.single_med",
    ),
    "guardrails": (
        "storage.ingest_chunks",
        "storage.footprint_and_open",
        "storage.convert_h5ad",
        "batch.epoch_hvg_256",
        "batch.tokens_256",
        "subset.random_10k_norm_hvg",
        "curation.view_and_compact_hvg",
        "stats.grouped_clusters",
        "linalg.spmm_left_all_192",
        "linalg.pca_wide_150",
        "de.wilcoxon_cluster_vs_rest",
    ),
}


def required_prerequisite_ops(selected: Iterable[OperationSpec]) -> list[str]:
    """Return ordered lifecycle setup operations needed before running `selected`."""
    names = {s.name for s in selected}
    # Note: `storage.convert_h5ad` streams from a standalone input `.h5ad` and does not require `open_store`,
    # whereas every other non-lifecycle operation executes against the open system store.
    needs_open = any(n not in (*LIFECYCLE_STORAGE_OPS, "storage.convert_h5ad") for n in names)
    prereqs: list[str] = []
    if needs_open or "storage.footprint_and_open" in names or "storage.materialize_normalized" in names:
        prereqs.append("storage.ingest_chunks")
    if needs_open or "storage.footprint_and_open" in names:
        prereqs.append("storage.materialize_normalized")
    if needs_open:
        prereqs.append("storage.footprint_and_open")
    return prereqs
