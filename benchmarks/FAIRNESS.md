# Benchmark Fairness, Methodology, & Peer-Review Disclosures

This document specifies the experimental controls, container equivalence rules, cross-language measurement protocols, and precision disclosures enforced by `cscm_bench`.

---

## 1. `AnnData` Container & Metadata Equivalence (Python Systems)

A common pitfall in file-format benchmarks is comparing a bare binary prototype against full `AnnData` / `Scanpy` objects carrying `pandas.DataFrame` metadata and view-indexing overhead. `cscm_bench` eliminates this asymmetry:

1. **Identical `AnnData` Framing:** `cscm-h5ad`, `cscm-zarr`, `csr-mem`, `csr-h5ad`, `csr-zarr`, `csc-mem`, `csc-h5ad`, and `csc-zarr` all construct `anndata.AnnData` with the exact same `obs` and `var` `DataFrame`s (`bundle.make_obs_df()`, `bundle.make_var_df()`).
2. **Standard `IOSpec` Dispatch:** `cscm-h5ad` and `cscm-zarr` serialize through `anndata`'s registered `IOSpec("cscm_matrix", "1.0.0")` (`cscm.scverse.register_all()`), writing standard `.h5ad` and `.zarr` containers readable via `ad.read_h5ad` and `ad.read_zarr`.
3. **Uncompressed Zarr Verification:** Because Zarr v3 enables `ZstdCodec` by default, `csr-zarr` and `csc-zarr` explicitly pass `compressors=()` (`compressor=None` on Zarr v2) on `X` so uncompressed baselines are genuinely uncompressed, while compressed Zarr (`BloscCodec(cname="zstd", clevel=3, shuffle="bitshuffle")`) is reported separately as `csr-zarr-zstd`.
4. **Multi-Core CSR Row-Gather Companion (`csr-gather`):** Because standard `AnnData` / `scipy.sparse.csr_matrix` fancy row indexing runs on a single CPU thread, `cscm_bench` includes `csr-gather` (`_csr_gather.c`, a compiled multi-threaded C11 `pthread` two-pass CSR row gather) on `batch.*` and `subset.*` so reviewers can compare `cscm` against **both** standard `AnnData` indexing (`csr-mem`) and the multi-core ceiling of uncompressed in-RAM CSR (`csr-gather`).
5. **Pre-Allocated CSR-to-CSC Ingestion (`csc-*`):** Calling `scipy.sparse.vstack(chunks).tocsc()` allocates `2x` uncompressed matrix memory and OOMs on `1M`-cell (`> 3B` nnz) datasets. `cscm_bench` uses a two-pass pre-allocated CSR-chunk -> CSC scatter builder so `csc-mem`, `csc-h5ad`, and `csc-zarr` ingest within `1x` CSC memory.

---

## 2. Eager (`T2`) vs. Lazy On-the-Fly Normalization Disclosure

Normalized single-cell values follow `n_{ij} = ln(1 + x_{ij} * 1e4 / s_i)` where `s_i` is cell `i`'s total count:

- **`csr-*` and `csc-*` (Eager `float32` Copy):** Standard Scanpy workflows materialize a second `float32` normalized sparse matrix alongside raw integer counts (`storage.materialize_normalized`, computed in bounded `2^26`-nnz pieces). Every normalized task (`batch.epoch_hvg_256`, `stats.full_mean_var_norm`, `linalg.*`, `de.*`) reads this precomputed `float32` matrix without paying `log1p` arithmetic inside the task timer, while paying `2x` storage (`both_states_bits_per_nnz`).
- **`cscm-*` and `bpcells-*` (Lazy On-the-Fly Normalization):** Hold only a **single** compressed integer count store (`storage.materialize_normalized = 0.0 s`, `0` extra bytes; in `cscm`, `adata.X` and `adata.layers["counts"]` hard-link / reference the identical `Store`) and evaluate normalization on the fly inside each operation.
- **Effect on Ratios:** Precomputing `storage.materialize_normalized` outside task timers is **conservative** (it strictly favors the `CSR`/`CSC` baselines on normalized tasks while charging `cscm` and `BPCells` for on-the-fly normalization).

---

## 3. Cross-Ecosystem R `BPCells` Protocol (`bpcells-*`)

`BPCells` (Seurat v5's C++/R compressed matrix engine) is benchmarked across **both** storage orientations (`cell`-major and `feature`-major) and **both** storage backends (`write_matrix_dir` native directory and `write_matrix_hdf5` HDF5):

1. **Zero IPC Overhead in Timers:** A persistent `Rscript` child process (`cscm_bench/r/bpcells_worker.R`) stays warm across calls. Input/output vectors move through binary scratch files in `prepare` and `fetch` **outside** the timer; `run` executes `gc(verbose = FALSE)` in R and measures wall (`Sys.time()`) and CPU (`proc.time()`) time strictly around the BPCells call.
2. **Uncompressed Source Staging Outside Write Timer:** Because BPCells' native R writers ingest from BPCells `IterableMatrix` sources rather than Python NumPy chunks, `storage.ingest_chunks` stages an uncompressed BPCells source directory outside the timer and times `write_matrix_dir` / `transpose_storage_order` / `write_matrix_hdf5` + `sync`.
3. **Dual-Process RSS & Disk I/O Accounting:** `PeakRSSMonitor` (`2 ms` polling interval) and Linux `/proc/<pid>/io` cold-read counters sum memory and bytes read across **both** the Python harness PID and the R child worker PID (`adapter.worker_pids()`).

---

## 4. Numerical Precision, Tie-Ranking, & Verification Oracle

When `--verify` is active (enabled by default), `ReferenceOracle` validates every adapter's output outside the timer:

1. **PCA Gram Precision (`--pca-gram-dtype`):** `linalg.pca_hvg_50` passes the identical precision mode (`float32` or `float64`) to both `cscm.pca(..., gram_dtype=...)` and `scanpy.pp.pca(..., dtype=...)`. Singular values and principal subspace canonical correlations (`min_cosine >= 0.999` across non-degenerate components) are checked against an exact `float64` `scipy.linalg.svd` reference.
2. **Wilcoxon Mann–Whitney `U` & Tie-Corrected `z` (`de.wilcoxon_*`):**
   - `cscm-*` executes its native bounded-RAM parallel C11 Wilcoxon kernel (`execution_kind="native"`, `float64` lazy transform evaluation).
   - `csr-*` and `csc-*` execute `illico.asymptotic_wilcoxon` (`n_threads = threads`, `use_continuity=False`, `tie_correct=True`, `execution_kind="native"`) when `illico` is installed, or fall back to bounded-column-chunk `scipy.stats.rankdata` (`execution_kind="non_native"`, `impl_detail="scipy_fallback"`).
   - Because `float32` rounding merges ultra-close normalized values (`|a - b| < 1e-8`) into exact ties whereas `float64` distinguishes them, `ReferenceOracle` validates `float32`-materialized systems against the exact `float32`-state rank reference and lazy `float64` systems against the exact `float64` rank reference.
3. **Native vs. Non-Native Disclosure:** Any operation executed via a generic loop or external fallback (e.g. baseline per-group loops in `subset.all_perturbations_sweep`, CSC union merge where `anndata.experimental.concat_on_disk` raises `NotImplementedError`, or `scipy_fallback` when `illico` is absent) is tagged `execution_kind="non_native"` in JSON/CSV outputs and marked with `*` in generated Markdown tables.

---

## 5. Information-Theoretic Compression Floor (`cscm_bench/entropy.py`)

To contextualize `bits/nnz` across datasets with differing sparsity, library-size dispersion, and count skew, `cscm_bench` computes both **distribution-free independent-column entropy** (applicable across all discrete count modalities including scRNA, Smart-seq2, scATAC, Spatial, and CITE-seq) and **parametric Negative-Binomial two-part code lengths**:

- **`column_shannon_entropy` & `column_enumerative_two_part` (Primary Distribution-Free Reference):** Per-feature empirical Shannon entropy (`sum_g N * H_2(k_g / N) + sum_{g,v>0} c_{g,v} log2(k_g / c_{g,v})`) and its exact combinatorial two-part lossless equivalent (`log2 C(N, k_g) + log2(k_g! / prod_v c_{g,v}!)` plus Elias-coded histogram headers). Requires zero biological or parametric model assumptions.
- **`level_0_global` / `level_1_per_feature` / `level_2_feature_plus_depth` (Generative NB Sensitivity Ladder):** Realizable two-part Negative-Binomial code lengths (`parameter bits + exact data bits`, divided by `nnz`), culminating in `NB(mean = mu_g * L_i, theta_g)` conditioned on explicit Elias-delta cell total counts `L_i`.

Alongside these bounds, `cscm_bench` measures standard general-purpose container compressors (`csr-h5ad-gzip4`, `csr-h5ad-lzf`, `csr-zarr-zstd`).
