# `cscm_bench` — Reproducible Sparse Count Matrix Benchmark Suite

`cscm_bench` is the modular, self-verifying benchmark suite for evaluating **`cscm`** (`Compressed Sparse Count Matrix`) against uncompressed **`CSR`**, **`CSC`**, and **`BPCells`** (cell-major and feature-major across native directory and HDF5 storage), alongside information-theoretic **Shannon / Negative-Binomial compression-floor bounds** and compressed archival containers (`gzip-4`, `lzf`, `blosc-zstd`).

Every Python operation executes through **`anndata.AnnData`**, **`scanpy`**, and **`fast-array-utils`** (`cscm.scverse.register_all()`) so container framing, `obs`/`var` indexing, and view construction are identical across `cscm`, `CSR`, and `CSC`. For full fairness and methodological disclosures, see [`FAIRNESS.md`](./FAIRNESS.md).

---

## 1. Quickstart (Zero Extra Installation Needed)

Run directly via [`benchmarks/run_benchmark.py`](./run_benchmark.py) (or `PYTHONPATH=src:benchmarks python -m cscm_bench`):

```bash
# 1. Inspect all 52 canonical <family>.<operation> workloads and detected host adapters
python benchmarks/run_benchmark.py list-ops
python benchmarks/run_benchmark.py list-systems

# 2. Generate a tiny deterministic synthetic bundle (240 x 120) for local verification
python benchmarks/run_benchmark.py make-mini \
  --out /tmp/mini_screen \
  --modality screen --n-obs 240 --n-vars 120

# 3. Compute two-part Shannon / NB entropy floor (bits/nnz) + container footprints
python benchmarks/run_benchmark.py entropy /tmp/mini_screen

# 4. Run selected operations with float64 numerical oracle verification (--verify is ON by default)
python benchmarks/run_benchmark.py run \
  --datasets /tmp/mini_screen \
  --systems "cscm-h5ad,cscm-zarr,csr-mem,csr-gather,csr-h5ad,csc-h5ad" \
  --ops "storage.*,batch.*,linalg.pca_hvg_50,de.wilcoxon_cluster_vs_rest" \
  --warm-warmup 0 --warm-reps 1 \
  --out /tmp/mini_results.json

# 5. Compile publication-ready Markdown + tidy CSV tables
python benchmarks/run_benchmark.py summarize /tmp/mini_results.json \
  --out-md /tmp/mini_report.md \
  --out-csv /tmp/mini_report.csv
```

---

## 2. Canonical `<family>.<operation>` Taxonomy & Decision Tiers

Operations are organized by workload family and decision tier:
- **Tier A (Decisive):** Training minibatch streams (`batch.*`), scattered row-subset reads (`subset.*`), chunked ingestion & compressed storage footprint / open RAM (`storage.ingest_chunks`, `storage.footprint_and_open`), and on-device GPU loaders & end-to-end `bf16` PyTorch training (`gpu_loader.*`, `gpu_train.*`).
- **Tier B (Tie-Breakers):** Out-of-core compressed store curation (`curation.shuffle_subset_80pct`, `curation.concat_8_shards_union`), non-materializing subset reductions (`stats.subset_*`), 10,000-group perturbation statistics (`stats.grouped_all_perturbations`), all-feature two-way SpMM (`linalg.spmm_right_all_64`, `linalg.spmm_left_all_64`), subset left SpMM (`linalg.spmm_left_subset_*`), 50-component HVG PCA (`linalg.pca_hvg_50`), 512-pathway scoring (`linalg.pathway_scores_512`), and bounded-RAM Mann–Whitney–Wilcoxon differential expression (`de.wilcoxon_*`).
- **Tier C (Guardrails):** Eager normalized state materialization (`storage.materialize_normalized`), container open latency, full-matrix QC/moment scans (`stats.full_*`), 20–1,000 group aggregations (`stats.grouped_clusters`, `stats.grouped_pseudobulk_sum`, `stats.grouped_markers_64`), HVG left SpMM (`linalg.spmm_left_hvg_64`), full HVG extraction (`subset.all_obs_norm_hvg`), and interactive column latency guardrails (`feature_read.*`).
- **Diagnostic (`diagnostic` tier, shown & never ranked):** `diagnostic.random_1pct_rows` and `diagnostic.all_features_blocks_256`.

Filter at runtime using `--tiers` (`A`, `B`, `C`, `diagnostic`) and/or comma-separated glob patterns in `--ops` (e.g. `--ops "batch.*,subset.*,linalg.pca_hvg_50"`).

---

## 3. Benchmarked System Adapters

| System Name | Storage & Orientation | Execution Path |
|---|---|---|
| `cscm-h5ad` | `.h5ad` (`IOSpec("cscm_matrix", "1.0.0")`, `1x` deduplicated `Store`) | `AnnData` + `Scanpy` + `fast-array-utils` + `cscm` (`cscm.read_rows` for cold partial reads) |
| `cscm-zarr` | `.zarr` (`IOSpec("cscm_matrix", "1.0.0")`, `1x` deduplicated `Store`) | `AnnData` + `Scanpy` + `fast-array-utils` + `cscm` (`cscm.read_rows` for cold partial reads) |
| `csr-mem` | In-memory `sp.csr_matrix` (yardstick) | `AnnData` + `Scanpy` + `fast-array-utils` + `illico` + `dask` |
| `csr-gather` | In-memory `sp.csr_matrix` (`batch.*` & `subset.*` companion) | Compiled multi-threaded C11 `pthread` CSR row gather (`_csr_gather.c`) |
| `csr-h5ad` | Uncompressed `.h5ad` CSR | `ad.read_h5ad` (analysis) + `ad.read_h5ad(..., backed="r")` (partial reads) |
| `csr-zarr` | Uncompressed `.zarr` CSR (`compressors=()`) | `ad.read_zarr` (analysis) + `ad.io.sparse_dataset` (partial reads) |
| `csc-mem` | In-memory `sp.csc_matrix` | Pre-allocated two-pass CSR-chunk -> CSC ingest + `AnnData` / `Scanpy` |
| `csc-h5ad` | Uncompressed `.h5ad` CSC | `ad.read_h5ad` + `backed="r"` partial reads |
| `csc-zarr` | Uncompressed `.zarr` CSC (`compressors=()`) | `ad.read_zarr` + `ad.io.sparse_dataset` partial reads |
| `bpcells-cell` | BPCells native directory (`write_matrix_dir`, cell-major) | Persistent `Rscript` JSON-line worker (`bpcells_worker.R`), timed inside R |
| `bpcells-feature` | BPCells native directory (`transpose_storage_order`, feature-major) | Persistent `Rscript` JSON-line worker (`bpcells_worker.R`), timed inside R |
| `bpcells-cell-h5` | BPCells HDF5 (`write_matrix_hdf5`, cell-major) | Persistent `Rscript` JSON-line worker (`bpcells_worker.R`), timed inside R |
| `bpcells-feature-h5` | BPCells HDF5 (`write_matrix_hdf5`, feature-major) | Persistent `Rscript` JSON-line worker (`bpcells_worker.R`), timed inside R |

Host-optional dependencies (`Rscript` + `BPCells`, CUDA GPUs + `torch`) are probed automatically:
- Missing `R` / `BPCells` marks `bpcells-*` `"unavailable (R / BPCells not installed)"` unless `--strict-systems` is passed.
- Missing CUDA GPU (or passing `--no-gpu`) cleanly skips `gpu_loader.*` and `gpu_train.*`.

---

## 4. Preparing Real `.h5ad` or `.npz` Datasets

Convert any raw count `.h5ad` or `.npz` matrix into a deterministic `DatasetBundle` (`X.{indptr,indices,data}.npy`, `meta.json` including `level_0/1/2` Shannon entropy bounds, `inputs.npz`, `labels.npz`, and `gene_sets.npz`):

```bash
python benchmarks/run_benchmark.py prepare-data \
  --input /path/to/replogle_gwps.h5ad \
  --out /path/to/bundles/gwps_1m \
  --modality screen \
  --sample-col lane \
  --cluster-col leiden \
  --perturbation-col gene_target \
  --control-label non-targeting \
  --seed 2026
```

---

## 5. Checkpointing, Resuming, Cold I/O, & CLI Reference

- **Crash-Safe `--resume`:** Every completed `(dataset, system, operation, mode)` measurement is flushed immediately to `<out>.checkpoint.jsonl`. Re-running with `--resume` skips already-measured entries and continues seamlessly.
- **Cold-Cache & Physical Disk I/O (`--modes warm,cold`):** On Linux hosts with writable `/proc/sys/vm/drop_caches` (or `CSCM_BENCH_DROP_CACHE_CMD="sudo /usr/local/bin/drop-caches"`), cold mode flushes OS page cache before each timed call and records exact physical bytes read (`/proc/<pid>/io` / `/proc/diskstats`) and `read_amplification`.
- **Matched PCA Precision (`--pca-gram-dtype float32|float64|auto`):** Controls covariance Gram accumulation precision across both `cscm.pca` and `scanpy.pp.pca`, while the `float64` SVD oracle verifies principal subspace agreement (`cos >= 0.999`).
- **Per-Call Cap (`--call-timeout-s 60`):** Bounds pathological single-operation stalls (e.g. row reads on CSC or column reads on backed CSR) and extrapolates partial stream throughput when `batch.*` or `subset.all_perturbations_sweep` hits the cap.
