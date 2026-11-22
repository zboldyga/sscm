# Benchmark Fairness, Methodology, & Peer-Review Disclosures

This document specifies the experimental controls, container equivalence rules, cross-language measurement protocols, and precision disclosures enforced by `sscm_bench`.

---

## 1. `AnnData` Container & Metadata Equivalence (Python Systems)

A common pitfall in file-format benchmarks is comparing a bare binary prototype against full `AnnData` / `Scanpy` objects carrying `pandas.DataFrame` metadata and view-indexing overhead. `sscm_bench` eliminates this asymmetry:

1. **Identical `AnnData` Framing:** `sscm-h5ad`, `sscm-zarr`, `csr-mem`, `csr-h5ad`, `csr-zarr`, `csc-mem`, `csc-h5ad`, and `csc-zarr` all construct `anndata.AnnData` with the exact same `obs` and `var` `DataFrame`s (`bundle.make_obs_df()`, `bundle.make_var_df()`).
2. **Standard `IOSpec` Dispatch:** `sscm-h5ad` and `sscm-zarr` serialize through `anndata`'s registered `IOSpec("sscm_matrix", "1.0.0")` (`sscm.scverse.register_all()`), writing standard `.h5ad` and `.zarr` containers readable via `ad.read_h5ad` and `ad.read_zarr`.
3. **Uncompressed Zarr Verification:** Because Zarr v3 enables `ZstdCodec` by default, `csr-zarr` and `csc-zarr` explicitly pass `compressors=()` (`compressor=None` on Zarr v2) on `X` so uncompressed baselines are genuinely uncompressed, while compressed Zarr (`BloscCodec(cname="zstd", clevel=3, shuffle="bitshuffle")`) is reported separately as `csr-zarr-zstd`.
4. **Multi-Core CSR Row-Gather Companion (`csr-gather`):** Because standard `AnnData` / `scipy.sparse.csr_matrix` fancy row indexing runs on a single CPU thread, `sscm_bench` includes `csr-gather` (`_csr_gather.c`, a compiled multi-threaded C11 `pthread` two-pass CSR row gather) on `batch.*` and `subset.*` so reviewers can compare `sscm` against **both** standard `AnnData` indexing (`csr-mem`) and the multi-core ceiling of uncompressed in-RAM CSR (`csr-gather`).
5. **Pre-Allocated CSR-to-CSC Ingestion (`csc-*`):** Calling `scipy.sparse.vstack(chunks).tocsc()` allocates `2x` uncompressed matrix memory and OOMs on `1M`-cell (`> 3B` nnz) datasets. `sscm_bench` uses a two-pass pre-allocated CSR-chunk -> CSC scatter builder so `csc-mem`, `csc-h5ad`, and `csc-zarr` ingest within `1x` CSC memory.

---

## 2. Eager (`T2`) vs. Lazy On-the-Fly Normalization Disclosure

Normalized single-cell values follow `n_{ij} = ln(1 + x_{ij} * 1e4 / s_i)` where `s_i` is cell `i`'s total count:

- **`csr-*` and `csc-*` (Eager `float32` Copy):** Standard Scanpy workflows materialize a second `float32` normalized sparse matrix alongside raw integer counts (`storage.materialize_normalized`, computed in bounded `2^26`-nnz pieces). Every normalized task (`batch.epoch_hvg_256`, `stats.full_mean_var_norm`, `linalg.*`, `de.*`) reads this precomputed `float32` matrix without paying `log1p` arithmetic inside the task timer, while paying `2x` storage (`both_states_bits_per_nnz`).
- **`sscm-*` and `bpcells-*` (Lazy On-the-Fly Normalization):** Hold only a **single** compressed integer count store (`storage.materialize_normalized = 0.0 s`, `0` extra bytes; in `sscm`, `adata.X` and `adata.layers["counts"]` hard-link on `.h5ad` and store-ref deduplicate on `.zarr` to the identical `Store`) and evaluate normalization on the fly inside each operation.
- **Effect on Ratios:** Precomputing `storage.materialize_normalized` outside task timers is **conservative** (it strictly favors the `CSR`/`CSC` baselines on normalized tasks while charging `sscm` and `BPCells` for on-the-fly normalization).
- **Rich Normalization & Centering Coverage (`transforms.*`):** To evaluate both pure integer count kernels and realistic biological normalizations beyond standard `normalize_total + log1p`, `sscm_bench` includes `transforms.*`:
  1. **Raw Integer Counts (`transforms.raw_spmm_64`):** Measures `X_raw @ W_64` (`SSCM_EVAL_RAW`) directly paired against `linalg.spmm_right_all_64` (`norm + log1p`, `SSCM_EVAL_LUT`), quantifying the exact overhead of on-the-fly normalization (`norm_over_raw_spmm_ratio`).
  2. **scATAC-seq `TF-IDF + log1p` (`transforms.tfidf_spmm_64`, `transforms.tfidf_pca_50`):** Evaluates `log1p((X / row_sum) * idf_g * 1e4)` with `idf_g = log(1 + N / (1 + col_nnz_g))`. `sscm-*` and `bpcells-*` evaluate `COLMUL + LOG1P` lazily in `0` extra matrix bytes, whereas `csr-*` and `csc-*` pre-materialize a `float32` TF-IDF sparse copy (recording `tfidf_materialize_s` and `tfidf_extra_bytes` in `metrics`).
  3. **Perturb-seq / Batch Control Subtraction (`transforms.control_subtract_pert_means`, `_spmm_64`, `_batch_hvg`):** Evaluates `norm_log1p - mu_ctrl` (`mu_ntc` on `screen` datasets). In `sscm-*`, `adata.X - mu_ctrl` is a `0`-extra-matrix-byte `LowRankOffset` evaluated algebraically (`group_mean_var`, `SpMM`, and fused shifted dense batch decode). Because naive `X_norm - mu_ctrl` in SciPy/Scanpy densifies `N x G` (`33.0 GB` on `gwps_1m`, `242.4 GB` on `ts_1m`), `csr-*` and `csc-*` execute algebraic post-subtraction (`execution_kind="non_native"`) on full-feature tasks and per-batch dense subtraction on `_batch_hvg`, reporting `naive_dense_gb`.
  4. **Z-Score Standardization (`transforms.zscore_spmm_64`, `transforms.zscore_batch_hvg`):** Evaluates `(norm_log1p - mu_g) / std_g` (`ddof=1`, matching `sc.pp.scale` / `Seurat::ScaleData`). `sscm-*` represents this lazily as `c_post + LowRankOffset` in `0` extra matrix bytes; `csr-*` and `csc-*` use algebraic scaling on `_spmm_64` (`execution_kind="non_native"`) and per-batch dense standardization on `_batch_hvg` while reporting `sc_pp_scale_all_dense_gb` and `sc_pp_scale_hvg_dense_mb`.
- **Shuffled vs. Condition-Sorted Physical Layout (`--sort-by`, `curation.sort_by_condition`):** Real repositories arrive either shuffled across experimental lanes/batches or sorted by biological condition (`perturbation`, `donor_celltype`, or `cluster`). `sscm_bench` benchmarks condition-coupled queries (`subset.perturbation_*`, `subset.all_perturbations_sweep`, `batch.perturbation_sets`, `subset.sample_block`, `subset.cluster_*`, `stats.subset_cluster_norm`, `stats.grouped_*`, `linalg.spmm_left_subset_cluster`, and `de.wilcoxon_*`) on **both** shuffled and condition-sorted bundles, plus measures the end-to-end cost of sorting (`curation.sort_by_condition`: `adata[perm].copy()` + durable write + `fsync` — where `sscm` compacts its shared `Store` once for both `X` and `layers["counts"]`, whereas `csr-*`/`csc-*` are conservatively timed sorting only `1x` raw counts).

---

## 3. Cross-Ecosystem R `BPCells` Protocol (`bpcells-*`)

`BPCells` (Seurat v5's C++/R compressed matrix engine) is benchmarked across **both** storage orientations (`cell`-major and `feature`-major) and **both** storage backends (`write_matrix_dir` native directory and `write_matrix_hdf5` HDF5):

1. **Zero IPC Overhead in Timers:** A persistent `Rscript` child process (`sscm_bench/r/bpcells_worker.R`) stays warm across calls. Input/output vectors move through binary scratch files in `prepare` and `fetch` **outside** the timer; `run` executes `gc(verbose = FALSE)` in R and measures wall (`Sys.time()`) and CPU (`proc.time()`) time strictly around the BPCells call.
2. **Uncompressed Source Staging Outside Write Timer:** Because BPCells' native R writers ingest from BPCells `IterableMatrix` sources rather than Python NumPy chunks, `storage.ingest_chunks` stages an uncompressed BPCells source directory outside the timer and times `write_matrix_dir` / `transpose_storage_order` / `write_matrix_hdf5` + `sync`.
3. **Dual-Process RSS & Disk I/O Accounting:** `PeakRSSMonitor` (`2 ms` polling interval) and Linux `/proc/<pid>/io` cold-read counters sum memory and bytes read across **both** the Python harness PID and the R child worker PID (`adapter.worker_pids()`).

---

## 4. Numerical Precision, Tie-Ranking, & Verification Oracle

When `--verify` is active (enabled by default), `ReferenceOracle` validates every adapter's output outside the timer:

1. **PCA Gram Precision (`--pca-gram-dtype`):** `linalg.pca_hvg_50` passes the identical precision mode (`float32` or `float64`) to both `sscm.pca(..., gram_dtype=...)` and `scanpy.pp.pca(..., dtype=...)`. Singular values and principal subspace canonical correlations (`min_cosine >= 0.999` across non-degenerate components) are checked against an exact `float64` `scipy.linalg.svd` reference.
2. **Wilcoxon Mann–Whitney `U` & Tie-Corrected `z` (`de.wilcoxon_*`):**
   - `sscm-*` executes its native bounded-RAM parallel C11 Wilcoxon kernel (`execution_kind="native"`, `float64` lazy transform evaluation).
   - `csr-*` and `csc-*` execute `illico.asymptotic_wilcoxon` (`n_threads = threads`, `use_continuity=False`, `tie_correct=True`, `execution_kind="native"`) when `illico` is installed, or fall back to bounded-column-chunk `scipy.stats.rankdata` (`execution_kind="non_native"`, `impl_detail="scipy_fallback"`).
   - Because `float32` rounding merges ultra-close normalized values (`|a - b| < 1e-8`) into exact ties whereas `float64` distinguishes them, `ReferenceOracle` validates `float32`-materialized systems against the exact `float32`-state rank reference and lazy `float64` systems against the exact `float64` rank reference.
3. **Native vs. Non-Native Disclosure:** Any operation executed via a generic loop or external fallback (e.g. baseline per-group loops in `subset.all_perturbations_sweep`, CSC union merge where `anndata.experimental.concat_on_disk` raises `NotImplementedError`, or `scipy_fallback` when `illico` is absent) is tagged `execution_kind="non_native"` in JSON/CSV outputs and marked with `*` in generated Markdown tables.

---

## 5. Information-Theoretic Compression Floor (`sscm_bench/entropy.py`)

To contextualize `bits/nnz` across datasets with differing sparsity, library-size dispersion, and count skew, `sscm_bench` computes both **distribution-free independent-column entropy** (applicable across all discrete count modalities including scRNA, Smart-seq2, scATAC, Spatial, and CITE-seq) and **parametric Negative-Binomial two-part code lengths**:

- **`column_shannon_entropy` & `column_enumerative_two_part` (1D Independent-Column Reference):** Per-feature empirical Shannon entropy (`sum_g N * H_2(k_g / N) + sum_{g,v>0} c_{g,v} log2(k_g / c_{g,v})`) and its exact combinatorial two-part lossless equivalent (`log2 C(N, k_g) + log2(k_g! / prod_v c_{g,v}!)` plus Elias-coded histogram headers). Requires zero biological or parametric model assumptions.
- **Cover (1973) Stratified Enumerative Combinatorial Bounds (`sparsity_uniform_band_two_part`, `cluster_dp_band_two_part`, `stratified_enumerative_best`):** Lossless distribution-free complete codes reconstructing the exact original unsorted `[N, G]` count matrix (charging full row-order restoration `log2(N! / prod_b n_b!)`, `stars-and-bars` per-gene band-count splits `sum_g log2 C(k_g + B - 1, B - 1)`, cutpoint headers, and empirical value multinomial + Elias codebook):
  - `sparsity_uniform_band_two_part` (`Sparsity-Unif`): sorts rows by `row_nnz` and selects optimal uniform power-of-2 band height `w in {64, ..., 4096, N}`.
  - `cluster_dp_band_two_part` (`Cluster-DP`): sorts rows by `(PCA+k-means cluster, row_nnz)` and runs exact 1D Dynamic Programming across variable-height bands aligned with natural cell-state boundaries.
  - `stratified_enumerative_best` (`Stratified-Best`): `min(Sparsity-Unif, Cluster-DP) + 1/nnz`.
- **`level_0_global` / `level_1_per_feature` / `level_2_feature_plus_depth` (Generative NB Sensitivity Ladder):** Realizable two-part Negative-Binomial code lengths (`parameter bits + exact data bits`, divided by `nnz`), culminating in `NB(mean = mu_g * L_i, theta_g)` conditioned on explicit Elias-delta cell total counts `L_i`.

Alongside standard container compressors (`csr-h5ad-gzip4`, `csr-h5ad-lzf`, `csr-zarr-zstd` using `Blosc(zstd, clevel=3, bitshuffle)`), `sscm_bench` also measures pragmatic maximum-effort archival codecs on standard `int32` CSR and CSC arrays: `csr-byteshuffle-zstd22` and `csc-byteshuffle-zstd22` (`4`-byte element byte-transpose + standalone Zstandard `--ultra` `level=22`, bypassing C-Blosc's `clevel <= 9` clamp), plus `csr-lzma-9e` and `csc-lzma-9e` (`lzma.PRESET_EXTREME` at level `9`).
