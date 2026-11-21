# CSCM Publication Benchmark Evaluation Report

Comprehensive, reproducible evaluation of **Compressed Sparse Count Matrix (`cscm`)** (`cscm-h5ad`, `cscm-zarr`) against in-memory and disk-backed **CSR** (`csr-mem`, `csr-gather`, `csr-h5ad`, `csr-zarr`), **CSC** (`csc-mem`, `csc-h5ad`, `csc-zarr`), all four **BPCells** variants (`bpcells-cell`, `bpcells-feature`, `bpcells-cell-h5`, `bpcells-feature-h5`), general-purpose archival codecs (`csr-h5ad-gzip4`, `csr-h5ad-lzf`, `csr-zarr-zstd`, `csr/csc-byteshuffle-zstd22`, `csr/csc-lzma-9e`), and exact information-theoretic compression-floor bounds across **17 single-cell and multi-omics datasets** and **61 canonical `<family>.<operation>` workloads** (`5,956` executed benchmark records across 9 suites with **`0` runtime errors, `0` oracle verification failures, and `0` OOMs**) up to **1,000,000 cells (`3.37B` nonzeros)**.

## Executive Summary & Key Findings

1. **Storage Footprint vs Information-Theoretic Floors & Offline Max-Compression Codecs (`17` Datasets):** Across all `11/11` reference single-cell transcriptomic atlases and CRISPR screens (and `15/17` datasets overall including `peaks` scATAC `6.73` vs `8.29 bits/nnz`, `visium8` spatial HD `8.01` vs `9.53 bits/nnz`, `tiles` genome bins `8.13` vs `9.55 bits/nnz`, and `longread` isoforms `8.25` vs `9.13 bits/nnz`), `cscm-h5ad` and `cscm-zarr` achieve smaller on-disk footprints than even offline maximum-effort **`CSC + 4B ByteShuffle + Zstd(level=22)`** and **`LZMA-9e`** (17-dataset geomean **`7.59 bits/nnz`** for `cscm-h5ad` vs `8.41` for `csc-byteshuffle-zstd22`, `9.24` for `csc-lzma-9e`, `11.99` for `bpcells-feature`, `16.56` for `bpcells-cell`, and `65.54` for uncompressed `CSR`, with `4.45` vs `5.79 bits/nnz` on `replogle_k562_gwps`, `5.04` vs `6.01 bits/nnz` on `abc_mouse_brain`, and `6.12` vs `7.28 bits/nnz` on `tabula_sapiens_10x`), sitting within **`1.26x`** (Ref-11 geomean, `1.16x–1.37x`) of the distribution-free Cover (1973) `Stratified-Best` combinatorial bound and **`1.25x`** (`1.07x–1.32x` across 16/17 datasets) of the generative `NB level_2` floor — while remaining directly queryable without decompression. At **1,000,000 cells (`3.16B–3.37B` nonzeros)** when both raw counts and log-normalized views are needed (`Both States bits/nnz`), `cscm`'s zero-byte lazy `TransformPipeline` (`4.48–6.42 bits/nnz`) is **`30.0x–42.9x`** smaller than two-copy `CSR`/`CSC` (`192.0–192.3 bits/nnz`) and **`1.71x–2.71x`** smaller than `BPCells` (`8.40–13.75 bits/nnz`), while ingesting `10,000`-row count chunks in `43.8–45.1 s` (faster than `bpcells-cell` at `46.6–51.1 s`, `3.1x–3.5x` faster than `csr-h5ad`, and `4.6x–5.2x` faster than `bpcells-feature`) and opening `3.16B–3.37B`-nonzero `.h5ad` stores in **`1.35–1.57 s`** via multithreaded `_h5_parallel` (`38x–42x` faster than `csr-h5ad`). The two expected multi-omics boundary cases are unbinned subcellular `stereo` (`42.1M` spots at `1.90 nnz/spot`, where fixed per-spot row-offset framing dominates `1.9`-nonzero rows — whereas standard `8 um` binned `visium8` compresses to `8.01 bits/nnz`) and `33%`-dense `bulk` RNA-seq (`10.24 bits/nnz`, `6.25x` smaller than raw CSR `64.03`, `1.62x` smaller than `bpcells-feature` `16.62`, and within `1.01x` of `csc-lzma-9e` `10.13` / `1.05x` of `csc-byteshuffle-zstd22` `9.71`).
2. **Elimination of the Orientation Tax Across Row, Column, Linear Algebra, & Curation Workloads:** Conventional `CSR` (`csr-h5ad`, `csr-zarr`) and `BPCells` cell-major (`bpcells-cell`) stall or cap on feature-axis slices and all-gene sweeps, whereas `CSC` (`csc-h5ad`, `csc-zarr`) and `BPCells` feature-major (`bpcells-feature`) stall on random cell minibatches and row subsets. `cscm`'s 2D segmented `SEF-64 / Bitmap-64 / AbSEF-64` layout with per-segment bit-plane values supports fast execution along **both** axes simultaneously from a single compressed `Store`, plus zero-decode `slice_store_rows`, `concat_stores`, and memoized `AnnData[perm].copy()`.
3. **Multi-ISA CPU Vectorization & Modulo-64 (`x & 63`) Value-LUT Architecture:** `cscm` produces bit-identical decoded values across `portable` C11, `x86-64 v3` (`AVX2+BMI2` 2 KiB byte-LUT), `x86-64 v4` (`AVX-512` `VPCOMPRESSD`), `ARM64 NEON`, and `ARM64 SVE2-BITPERM`, delivering up to **`1.71x–2.36x`** kernel speedups over scalar C11. On Cascade Lake Xeon, pure-integer `AVX2` LUT unpacking nearly matches `AVX-512` `VPCOMPRESSD`, while 512-bit floating-point reductions and SpMM gain an additional speedup under `v4`. In `val_eval.h`, pairing eager `x == 1` (`w1`) precomputation with the `O(1)` generation-tagged `64`-slot modulo-64 (`x & 63`) high-count cache raises per-row `log1p` LUT hit rates on `x >= 64` from `0.0%` to **`14.1%–19.3%`** on heavy-tailed UMI atlases and **`79.7%`** on unimodal CITE-seq ADT (`97.98%–98.67%` overall per-row hit rate on UMI atlases; `51.3%–79.7%` on Smart-seq2 and CITE-seq).
4. **Direct On-GPU Warp Decoding & End-to-End PyTorch `bf16` Training (`NVIDIA L4`, `1,000,000` Cells):** Keeping the `1.76 GB` compressed `cscm` `Store` in GPU VRAM (`residence='vram'`) or streaming compact compressed cell records over PCIe (`residence='stream'`, `0 B` store in VRAM) eliminates host CSR materialization and dense PCIe bottlenecks. At `1,000,000` cells, `cscm-h5ad` decodes normalized `4,096 x 2,000` HVG minibatches at **`2.73M–3.61M cells/s` (`0.28–0.37 s/epoch`)** — **`31.9x–42.1x`** faster than in-RAM `csr-mem` (`85.7k cells/s`) and **`668x–902x`** faster than disk-backed `csr-h5ad` (`4.0k–4.1k cells/s`) — while zero-VRAM PCIe compressed streaming (`residence='stream'`) reaches **`1.39M–1.55M cells/s` (`0.65–0.74 s/epoch`)** and padded token decoding reaches **`2.14M–2.60M cells/s`** (`120x–2,221x` faster than `csr-mem`). In end-to-end PyTorch `bf16` `CountVAE` training (`forward + backward + AdamW`), `cscm` finishes a `1,000,000`-cell epoch in **`4.25 s` (`235k–241k cells/s`)**, **`8.4x–8.9x`** faster than `csr-mem` (`35.6–38.0 s`) and **`50.9x–57.8x`** faster than `csr-h5ad` (`216.5–245.8 s`).

## 1. Hardware, Software & Fairness Protocol

| Component | Specification |
|---|---|
| **Cloud Instance & CPU** | GCP `g2-standard-32` — Intel(R) Xeon(R) CPU @ 2.20GHz (`x86_64`, `16` physical / `32` logical vCPUs, `125.78 GB` RAM) |
| **Active CPU SIMD Tier** | `cscm` runtime dispatch `v4` (`AVX-512F/BW/DQ/VL + BMI2`; also benchmarked under `v3` `AVX2+BMI2` and `portable` C11) |
| **GPU Accelerator** | `NVIDIA L4` (`22.03 GB` GDDR6 VRAM, Compute Capability `8.9`, CUDA `12.9`) |
| **Storage Subsystem** | Local NVMe SSD (`/mnt/lssd`, `375 GB` ext4 `noatime`) + OS page-cache flush helper (`/proc/sys/vm/drop_caches`) and `/proc/<pid>/io` + `/proc/diskstats` physical read accounting |
| **Python & Core Stack** | Python `3.13.18`, `cscm==1.0.0`, `numpy==2.5.5`, `scipy==1.18.1`, `anndata==0.13.4` (`cscm` branch), `scanpy==1.13.0` (`cscm` branch), `fast-array-utils==1.5.1` (`cscm` branch), `h5py==3.16.0`, `zarr==3.4.2`, `illico==0.7.1`, `torch==2.15.0`, `cupy==14.2.0` |
| **R / Seurat v5 Ecosystem** | `R 4.5` + `BPCells 0.3.1` (`bpcells-cell`, `bpcells-feature`, `bpcells-cell-h5`, `bpcells-feature-h5`) via persistent JSON-line IPC worker timing strictly inside R (`Sys.time()` + `proc.time()`) |
| **Thread & Precision Parity** | `16` worker threads across C11/OpenMP/BLAS/Numba/Illico/BPCells; matched `--pca-gram-dtype float64`; float64 reference oracle verification enabled on all Quick & Sorted Quick suites |

### Fairness & Accounting Disclosures
- **Single-Store vs Two-Copy Normalization:** `cscm` and `BPCells` store raw integer counts once (`norm_bytes = 0`) and evaluate `log1p((X / libsize) * 1e4)` lazily on the fly; `CSR` and `CSC` baselines materialize a second `float32` normalized matrix (`storage.materialize_normalized`), reflected in `Both States bits/nnz`.
- **Cold-Cache Fairness:** Before every `--modes cold` measurement, the harness flushes OS page caches (`sync; echo 3 > /proc/sys/vm/drop_caches`), reopens file handles, flushes any metadata pages faulted during reopen, and records physical bytes read (`amp = cold_disk_bytes_read / store_bytes`).
- **Archival Codec Disclosure:** Note that `numcodecs.Blosc('zstd', clevel=9, shuffle=SHUFFLE)` clamps `clevel <= 9` inside C-Blosc. To test the true offline maximum-compression ceiling of conventional CSR/CSC arrays without format redesign, `entropy.py` explicitly benchmarks standalone **`ByteShuffle(4B) + Zstd(level=22)`** (`--ultra` 128 MiB window) and **`LZMA-9e`** (`PRESET_EXTREME` level 9) over `262,144`-nnz balanced chunks.
- **Stratified Combinatorial Floor Disclosure:** On `row_nnz`-sorted cells, exact variable-band dynamic programming (`Sparsity-DP`) differs from power-of-2 uniform banding (`Sparsity-Unif`) by `< 0.6%` (`0.001–0.038 bits/nnz`) across all 11 reference single-cell datasets because library depth varies smoothly across cells.

## 2. Cross-ISA Verification, Multi-ISA Scaling & Value-LUT Diagnostics

### 2.1 Eight-Gate Cross-Platform & Sanitizer Hardware Verification

| Verification Gate | Toolchain / Target | Result |
|---|---|---|
| **1. Benchmark System Availability** | All 13 target adapters (`cscm-*`, `csr-*`, `csc-*`, `bpcells-*`) | `13/13` |
| **2. Windows x86-64 Cross-Execution** | `x86_64-w64-mingw32-gcc -O3 -mavx2 -mbmi2` under `wine64` | `PASS pdep64_chk=1347461280 nnz=52333 y_chk=-466.135280 fuzz=0` |
| **3. ARM64 SVE2-BITPERM Cross-Execution** | `aarch64-linux-gnu-gcc -O3 -march=armv8.2-a+sve+sve2-bitperm` under `qemu-aarch64 -cpu max` | `PASS pdep64_chk=1347461280 nnz=52333 y_chk=-466.135280 fuzz=0` *(bit-identical to x86-64)* |
| **4. ASan + UBSan 50,000-Store Fuzzer** | `clang -fsanitize=address,undefined -mavx512f/bw/dq/vl` (50k adversarial bit-flip stores) | `PASS pdep64_chk=1347461280 nnz=52333 y_chk=-466.135280 fuzz=50000` |
| **5. ThreadSanitizer 16-Thread Gate** | `clang -fsanitize=thread -pthread` (16-thread concurrent CSR/SpMM/Reduce) | `PASS pdep64_chk=1347461280 nnz=52333 y_chk=-466.135280 fuzz=0` |
| **6. NVIDIA L4 `compute-sanitizer`** | CUDA `12.9` `memcheck`, `synccheck`, `initcheck`, `racecheck` on `kernels.cu` | `{"memcheck": "0 errors", "synccheck": "0 errors", "initcheck": "0 errors", "racecheck": "0 errors"}` |
| **7. AMD ROCm / HIP Dual-Wavefront AST** | `clang++ -std=c++17 -fsyntax-only` CDNA `wave64` + RDNA `wave32` | `0 warnings/errors (CDNA wave64 + RDNA wave32)` |
| **8. Full Linux+L4 `pytest` & `BPCells` E2E** | Full Python/CUDA test suite + 4-variant `BPCells` warm/cold E2E gate | `pytest`: `169 passed, 5 warnings in 213.92s (0:03:33)`; `BPCells`: `PASS (288 verified warm+cold records, 0 failures)` |
| **9. Multi-System L4 GPU + H5AD Gate** | Back-to-back `csr-mem`, `cscm-h5ad`, `cscm-zarr`, `csr-h5ad` GPU loader/training & f32 oracle gate | `PASS (23 verified GPU+CPU multi-system records, 0 errors)` |

### 2.2 Multi-ISA Runtime Dispatch Scaling (`gwps_quick`, `100,000 x 8,248`, `nnz = 315.9M`)

Bitwise output fingerprint parity across `portable` (scalar C11), `v3` (`AVX2 + BMI2` 2 KiB byte-LUT unpackers), and `v4` (`AVX-512` `VPCOMPRESSD` + `VPOPCNTDQ`): **`True`**.

| Kernel / Operation | `portable` (1T) | `v3` AVX2 (1T) | `v4` AVX-512 (1T) | `portable` (16T) | `v3` AVX2 (16T) | `v4` AVX-512 (16T) | `v4` vs `portable` (1T / 16T) |
|---|---:|---:|---:|---:|---:|---:|---:|
| `tocsr_norm_f32` | 6515.2 ms | 5662.8 ms | 5909.7 ms | 447.0 ms | 389.4 ms | 402.8 ms | `1.10x` / `1.11x` |
| `tocsr_raw_i32` | 5862.2 ms | 4889.3 ms | 5181.5 ms | 399.2 ms | 332.1 ms | 353.0 ms | `1.13x` / `1.13x` |
| `spmm_norm_64` | 6625.1 ms | 5144.8 ms | 4875.2 ms | 449.8 ms | 326.1 ms | 325.4 ms | `1.36x` / `1.38x` |
| `spmm_raw_64` | 6222.6 ms | 5128.0 ms | 3651.0 ms | 420.6 ms | 334.0 ms | 245.3 ms | `1.70x` / `1.71x` |
| `rspmm_norm_64` | 7111.7 ms | 4844.8 ms | 4336.8 ms | 596.0 ms | 401.1 ms | 361.2 ms | `1.64x` / `1.65x` |
| `mean_var_norm` | 3023.0 ms | 2416.4 ms | 1926.8 ms | 221.3 ms | 178.7 ms | 140.7 ms | `1.57x` / `1.57x` |
| `group_reduce_pert` | 4964.5 ms | 4287.6 ms | 4080.6 ms | 1360.1 ms | 1288.1 ms | 1264.8 ms | `1.22x` / `1.08x` |
| `dense_hvg_4096` | 149.4 ms | 135.6 ms | 129.7 ms | 14.3 ms | 13.3 ms | 12.9 ms | `1.15x` / `1.11x` |
| `wilcoxon_cluster` | 24293.0 ms | 22068.6 ms | 21967.1 ms | 2006.2 ms | 1861.9 ms | 1847.6 ms | `1.11x` / `1.09x` |

### 2.3 Empirical Count Distribution & Modulo-64 (`x & 63`) High-Count Tag-Cache Audit (`val_eval.h`)

| Dataset / Modality | Shape (`N x G`) | `nnz` | `% (x == 1)` | `% (x < 64)` | `% (x >= 64)` | Fixed `< 64` LUT Hit Rate on `x >= 64` | Modulo-64 (`x & 63`) Tag-Cache Hit Rate on `x >= 64` | Overall Per-Row Hit Rate (`w1` + `< 64` + `mod-64`) |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| `replogle_k562_gwps` | `20,480 x 8,248` | 65,463,891 | 54.59% | 99.39% | 0.61% | 0.0% | **14.10%** | **97.98%** |
| `tabula_sapiens_10x` | `20,480 x 60,606` | 75,144,191 | 51.66% | 99.25% | 0.75% | 0.0% | **14.70%** | **98.21%** |
| `tabula_sapiens_ss2` | `20,480 x 60,606` | 43,671,602 | 18.03% | 51.29% | 48.71% | 0.0% | **5.50%** | **51.26%** |
| `abc_mouse_brain` | `20,480 x 32,285` | 122,238,844 | 40.98% | 99.39% | 0.61% | 0.0% | **19.32%** | **98.67%** |
| `synthetic_citeseq_adt_mode95` | `8,000 x 220` | 1,760,000 | 0.00% | 0.03% | 99.97% | 0.0% | **79.70%** | **79.67%** |
| `synthetic_citeseq_adt_bimodal` | `8,000 x 220` | 1,759,497 | 0.10% | 74.99% | 25.01% | 0.0% | **13.21%** | **56.23%** |

## 3. Seventeen-Dataset Information-Theoretic Floors & Storage Footprints

### 3.1 Cover (1973) Lossless Combinatorial Two-Part Bounds vs Generative NB Code-Length Floors (`bits/nnz`)

| Dataset | Group | Shape (`N x G`) | `nnz` | Col-Shannon | Cover `1D-Col` | Cover `Sparsity-Unif` | Cover `Sparsity-DP` | Cover `Cluster-DP` (`B*`) | **`Stratified-Best`** | NB `level_0` | NB `level_1` | NB **`level_2`** |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `pbmc3k` | Ref-11 | `2,700 x 32,738` | 2,286,884 | 5.009 | 5.213 | 5.118 | 5.112 | 5.081 (`13`) | **5.081** | 8.639 | 5.229 | **5.088** |
| `mouse_brain_1m3` | Ref-11 | `20,480 x 27,998` | 42,146,279 | 4.412 | 4.435 | 4.269 | 4.258 | 4.201 (`55`) | **4.201** | 7.121 | 4.433 | **4.177** |
| `tabula_sapiens_10x` | Ref-11 | `20,480 x 60,606` | 75,144,191 | 5.259 | 5.305 | 5.014 | 5.007 | 4.784 (`81`) | **4.784** | 8.052 | 5.305 | **4.936** |
| `tabula_sapiens_ss2` | Ref-11 | `20,480 x 60,606` | 43,671,602 | 11.780 | 13.169 | 12.842 | 12.819 | 12.656 (`67`) | **12.656** | 15.044 | 12.783 | **12.658** |
| `hlca_core` | Ref-11 | `20,480 x 27,402` | 39,934,071 | 5.421 | 5.465 | 4.987 | 4.973 | 4.790 (`74`) | **4.790** | 7.468 | 5.461 | **4.808** |
| `fetal_sci3` | Ref-11 | `20,480 x 45,676` | 13,586,027 | 6.188 | 6.266 | 5.884 | 5.846 | 5.661 (`55`) | **5.661** | 8.974 | 6.242 | **5.775** |
| `abc_mouse_brain` | Ref-11 | `20,480 x 32,285` | 122,238,844 | 4.494 | 4.516 | 4.249 | 4.248 | 4.163 (`74`) | **4.163** | 6.806 | 4.514 | **4.106** |
| `tahoe100m` | Ref-11 | `20,480 x 62,710` | 29,993,771 | 5.053 | 5.096 | 4.919 | 4.911 | 4.843 (`72`) | **4.843** | 8.079 | 5.083 | **4.850** |
| `replogle_k562_gwps` | Ref-11 | `20,480 x 8,248` | 65,463,891 | 3.815 | 3.827 | 3.723 | 3.721 | 3.740 (`61`) | **3.723** | 4.888 | 3.822 | **3.588** |
| `norman19` | Ref-11 | `20,480 x 33,694` | 67,091,561 | 3.980 | 3.997 | 3.922 | 3.920 | 3.937 (`48`) | **3.922** | 7.195 | 3.990 | **3.807** |
| `census_human` | Ref-11 | `20,480 x 61,497` | 52,440,481 | 5.746 | 5.799 | 5.131 | 5.122 | 4.743 (`60`) | **4.743** | 8.324 | 5.790 | **5.165** |
| `peaks` | Multi-6 | `11,898 x 143,887` | 104,012,773 | 5.598 | 5.668 | 5.439 | 5.432 | 5.348 (`34`) | **5.348** | 7.331 | 6.497 | **6.283** |
| `visium8` | Multi-6 | `393,543 x 19,059` | 79,334,533 | 6.750 | 6.759 | 6.317 | 6.279 | 6.251 (`81`) | **6.251** | 8.517 | 6.756 | **6.329** |
| `stereo` | Multi-6 | `42,147,676 x 26,177` | 80,768,701 | 13.980 | 13.999 | 13.995 | 13.984 | 13.892 (`28`) | **13.892** | 16.810 | 14.639 | **16.743** |
| `tiles` | Multi-6 | `11,898 x 913,435` | 42,057,887 | 6.800 | 7.205 | 6.883 | 6.840 | 6.823 (`41`) | **6.823** | 10.224 | 7.048 | **6.751** |
| `bulk` | Multi-6 | `3,000 x 67,186` | 59,834,623 | 9.043 | 10.402 | 9.445 | 9.422 | 9.410 (`32`) | **9.410** | 11.377 | 10.048 | **9.559** |
| `longread` | Multi-6 | `20,426 x 1,587,408` | 46,057,898 | 6.359 | 6.972 | 6.333 | 6.310 | 6.264 (`47`) | **6.264** | 12.270 | 6.543 | **6.267** |

### 3.2 Container & Max-Compression Archival Footprints Across All 17 Datasets (`bits/nnz`)

| Dataset | `Strat-Best` | `NB L2` | `cscm-h5ad` | `cscm-zarr` | `bp-cell` | `bp-feat` | `bp-cell-h5` | `bp-feat-h5` | `csr-gzip4` | `csr-zarr-zstd` | `csr-bshuf-z22` | `csc-bshuf-z22` | `csr-lzma9e` | `csc-lzma9e` | `csr-raw` | `cscm` / `Strat-Best` | `cscm` / `NB L2` |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `pbmc3k` | 5.08 | 5.09 | **6.47** | 6.67 | 16.96 | 13.22 | 17.34 | 13.56 | 22.36 | 14.14 | 10.16 | 7.80 | 9.70 | 8.10 | 69.16 | 1.27x | 1.27x |
| `mouse_brain_1m3` | 4.20 | 4.18 | **5.20** | 5.21 | 14.80 | 9.53 | 14.95 | 9.63 | 18.36 | 12.10 | 8.86 | 6.78 | 8.61 | 7.82 | 64.42 | 1.24x | 1.25x |
| `tabula_sapiens_10x` | 4.78 | 4.94 | **6.12** | 6.12 | 13.69 | 10.60 | 13.83 | 10.71 | 18.59 | 12.40 | 8.33 | 7.28 | 8.78 | 8.27 | 64.39 | 1.28x | 1.24x |
| `tabula_sapiens_ss2` | 12.66 | 12.66 | **14.67** | 15.43 | 22.33 | 20.70 | 22.55 | 20.90 | 28.68 | 19.48 | 16.43 | 15.25 | 16.92 | 16.38 | 64.64 | 1.16x | 1.16x |
| `hlca_core` | 4.79 | 4.81 | **6.21** | 6.22 | 14.19 | 11.19 | 14.33 | 11.30 | 19.17 | 12.73 | 8.70 | 7.97 | 9.07 | 8.75 | 64.44 | 1.30x | 1.29x |
| `fetal_sci3` | 5.66 | 5.77 | **7.47** | 7.48 | 14.64 | 12.05 | 14.81 | 12.19 | 20.03 | 12.87 | 9.92 | 8.87 | 9.91 | 9.58 | 65.68 | 1.32x | 1.29x |
| `abc_mouse_brain` | 4.16 | 4.11 | **5.04** | 5.23 | 14.39 | 9.03 | 14.52 | 9.12 | 17.19 | 12.08 | 7.81 | 6.01 | 7.81 | 6.95 | 64.17 | 1.21x | 1.23x |
| `tahoe100m` | 4.84 | 4.85 | **6.19** | 6.20 | 13.22 | 10.54 | 13.36 | 10.65 | 19.00 | 11.85 | 9.30 | 7.74 | 9.22 | 8.63 | 64.96 | 1.28x | 1.28x |
| `replogle_k562_gwps` | 3.72 | 3.59 | **4.45** | 4.45 | 12.42 | 8.54 | 12.54 | 8.63 | 17.20 | 10.77 | 6.67 | 5.79 | 7.30 | 6.78 | 64.17 | 1.19x | 1.24x |
| `norman19` | 3.92 | 3.81 | **4.73** | 4.73 | 15.96 | 8.75 | 16.12 | 8.83 | 17.97 | 12.94 | 8.52 | 6.04 | 8.29 | 7.10 | 64.31 | 1.21x | 1.24x |
| `census_human` | 4.74 | 5.16 | **6.51** | 6.52 | 13.45 | 10.62 | 13.59 | 10.73 | 18.17 | 11.79 | 8.35 | 7.05 | 8.53 | 7.97 | 64.54 | 1.37x | 1.26x |
| `peaks` | 5.35 | 6.28 | **6.73** | 6.81 | 12.57 | 11.59 | 12.69 | 11.70 | 16.19 | 12.42 | 9.65 | 8.29 | 9.93 | 9.07 | 64.03 | 1.26x | 1.07x |
| `visium8` | 6.25 | 6.33 | **8.01** | 8.16 | 16.12 | 11.27 | 16.27 | 11.38 | 18.22 | 13.37 | 10.29 | 9.53 | 10.44 | 9.62 | 64.19 | 1.28x | 1.27x |
| `stereo` | 13.89 | 16.74 | **41.40** | 41.78 | 52.55 | 18.23 | 52.88 | 18.40 | 26.85 | 20.73 | 17.60 | 16.71 | 17.79 | 18.20 | 80.74 | 2.98x | 2.47x |
| `tiles` | 6.82 | 6.75 | **8.13** | 8.13 | 16.52 | 14.18 | 16.68 | 14.31 | 18.31 | 13.60 | 10.73 | 9.55 | 10.88 | 9.67 | 64.04 | 1.19x | 1.20x |
| `bulk` | 9.41 | 9.56 | **10.24** | 10.69 | 18.95 | 16.62 | 19.13 | 16.79 | 24.37 | 15.74 | 11.81 | 9.71 | 12.36 | 10.13 | 64.03 | 1.09x | 1.07x |
| `longread` | 6.26 | 6.27 | **8.25** | 8.25 | 19.70 | 13.87 | 19.89 | 14.00 | 22.90 | 17.93 | 14.32 | 9.13 | 13.49 | 10.16 | 64.05 | 1.32x | 1.32x |
| **Geomean (17 datasets)** | — | — | **7.59** | 7.68 | 16.56 | 11.99 | 16.74 | 12.12 | 19.94 | 13.70 | 10.09 | 8.41 | 10.20 | 9.24 | 65.54 | **1.26x** *(Ref-11)* | **1.25x** *(Ref-11)* |

## 4. Million-Cell Standard Suites (`1,000,000` Cells)

### 4.1 Replogle K562 GWPS 1M (`gwps_1m`, `1,000,000 x 8,248`, `nnz = 3.16B`)

#### Storage Footprint, Open RAM & Chunked Ingestion

| System | Raw `bits/nnz` | Both States `bits/nnz` | Open RAM Growth | Warm Open | Cold Open (`amp`) | Chunked Ingest |
|---|---:|---:|---:|---:|---:|---:|
| `cscm-h5ad` | 4.60 | 4.60 | 1753.0 MB | 1.35 s | 3.65 s (1.00x) | 45.13 s |
| `cscm-zarr` | 4.48 | 4.48 | 1793.8 MB | 1.30 s | 3.34 s (1.01x) | 59.60 s |
| `csr-mem` | 96.02 | 192.04 | 36291.9 MB | 47.21 s | — | 138.67 s |
| `csr-gather` | 96.02 | 192.04 | 36169.2 MB | 55.87 s | — | 153.79 s |
| `csr-h5ad` | 96.17 | 192.34 | 36227.9 MB | 56.71 s | 56.72 s (0.50x) | 155.95 s |
| `csr-zarr` | 96.04 | 192.07 | 36801.5 MB | 57.70 s | 57.66 s (0.50x) | 156.65 s |
| `csc-mem` | 96.00 | 192.00 | 36169.4 MB | 55.95 s | — | 497.45 s |
| `csc-h5ad` | 96.15 | 192.30 | 36228.1 MB | 56.72 s | 56.71 s (0.50x) | 463.50 s |
| `csc-zarr` | 96.02 | 192.03 | 36971.8 MB | 57.65 s | 57.67 s (0.50x) | 494.15 s |
| `bpcells-cell` | 12.45 | 12.45 | 41.8 MB | 788.4 ms | 877.2 ms (0.01x) | 46.57 s |
| `bpcells-feature` | 8.40 | 8.40 | 42.3 MB | 777.3 ms | 863.1 ms (0.02x) | 207.30 s |
| `bpcells-cell-h5` | 12.65 | 12.65 | 0.0 MB | 1.55 s | 1.85 s (0.02x) | 48.65 s |
| `bpcells-feature-h5` | 8.56 | 8.56 | 0.0 MB | 1.49 s | 1.72 s (0.03x) | 208.28 s |

#### Warm Latency Across CPU Operations (`16` Threads)

| Operation | `cscm-h5ad` | `cscm-zarr` | `csr-mem` | `csr-gather` | `csr-h5ad` | `csr-zarr` | `csc-mem` | `csc-h5ad` | `csc-zarr` | `bpcells-cell` | `bpcells-feature` | `bpcells-cell-h5` | `bpcells-feature-h5` |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `batch.epoch_hvg_256` | >=20.36 s | >=21.20 s | >=39.99 s | 9.18 s | >=217919.03 s | >=2218.51 s | >=36847.11 s | >=242010.78 s | >=286876.86 s | >=561.35 s | >=11614.65 s | >=2943.68 s | >=31276.04 s |
| `batch.epoch_all_4096` | 8.08 s | 8.17 s | >=7578.40 s | >=7325.10 s | >=1012.48 s | >=2943.98 s | >=16408.59 s | >=16301.68 s | >=19513.37 s | >=278.02 s | >=5349.71 s | >=1138.59 s | >=8880.61 s |
| `batch.perturbation_sets` | 5.13 s | 5.18 s | >=21.47 s | 1.75 s | >=27892.86 s | >=1280.33 s | >=4816.47 s | >=30980.82 s | >=37418.56 s | >=93.51 s | >=1381.94 s | >=579.80 s | >=2556.98 s |
| `subset.sample_block` | 76.2 ms | 80.2 ms | >=20.00 s | >=20.00 s | 13.26 s | >=20.00 s | >=20.00 s | >=20.00 s | >=20.00 s | 8.98 s | 15.71 s | >=20.00 s | >=20.00 s |
| `subset.cluster_raw` | 62.0 ms | 82.3 ms | 15.90 s | >=20.00 s | 13.75 s | >=20.00 s | >=20.00 s | >=20.00 s | >=20.00 s | 13.72 s | >=20.00 s | >=20.00 s | >=20.00 s |
| `subset.cluster_norm_hvg` | 69.9 ms | 92.5 ms | 540.6 ms | 17.7 ms | >=20.00 s | >=20.00 s | 12.96 s | >=20.00 s | >=20.00 s | 2.81 s | 6.75 s | >=20.00 s | 9.08 s |
| `subset.perturbation_raw` | 4.97 ms | 5.07 ms | 15.14 s | >=20.00 s | 386.3 ms | 15.09 s | >=20.00 s | >=20.00 s | >=20.00 s | 96.7 ms | 10.33 s | 507.5 ms | >=20.00 s |
| `subset.perturbation_norm_hvg` | 5.64 ms | 5.67 ms | 11.0 ms | 2.23 ms | >=20.00 s | 674.2 ms | 9.54 s | >=20.00 s | >=20.00 s | 34.1 ms | 2.38 s | 160.8 ms | 6.71 s |
| `subset.random_4096` | 26.5 ms | 26.9 ms | 15.33 s | >=20.00 s | 5.03 s | 13.72 s | >=20.00 s | >=20.00 s | >=20.00 s | 4.25 s | 12.15 s | 14.02 s | >=20.00 s |
| `subset.random_1000` | 10.1 ms | 9.44 ms | 15.17 s | >=20.00 s | 1.12 s | 2.05 s | >=20.00 s | >=20.00 s | >=20.00 s | 738.6 ms | 9.26 s | 2.12 s | >=20.00 s |
| `subset.all_perturbations_sweep` | >=50.22 s | >=50.09 s | >=56.69 s | 15.57 s | >=551619.68 s | >=2458.91 s | >=92925.87 s | >=611753.34 s | >=1038894.61 s | >=561.29 s | >=26300.41 s | >=2370.89 s | >=56788.04 s |
| `subset.all_obs_norm_hvg` | 4.62 s | 4.62 s | >=20.00 s | 1.19 s | >=20.00 s | >=20.00 s | >=20.00 s | >=20.00 s | >=20.00 s | >=20.00 s | >=20.00 s | >=20.00 s | >=20.00 s |
| `curation.shuffle_subset_80pct` | 6.14 s | 6.32 s | >=180.00 s | — | 270.56 s | >=180.00 s | 187.18 s | >=180.00 s | >=180.00 s | 66.28 s | >=180.00 s | >=180.00 s | >=180.00 s |
| `curation.concat_8_shards_union` | 16.60 s | 16.79 s | >=180.00 s | — | 103.11 s | 101.75 s | 115.63 s | 116.74 s | >=180.00 s | 44.48 s | >=180.00 s | >=180.00 s | >=180.00 s |
| `curation.sort_by_condition` | 7.30 s | 6.82 s | >=180.00 s | — | >=180.00 s | >=180.00 s | >=180.00 s | >=180.00 s | >=180.00 s | 60.54 s | >=180.00 s | >=180.00 s | >=180.00 s |
| `stats.subset_0p1pct_raw` | 7.72 ms | 7.41 ms | 42.9 ms | — | 833.0 ms | 562.7 ms | 9.84 s | 9.90 s | 10.33 s | 71.7 ms | 1.30 s | 623.7 ms | 13.20 s |
| `stats.subset_0p1pct_norm` | 7.71 ms | 7.69 ms | 34.7 ms | — | 42.0 ms | 40.9 ms | 9.43 s | 9.38 s | 9.97 s | 126.0 ms | 1.42 s | 650.5 ms | 13.46 s |
| `stats.subset_cluster_norm` | 91.3 ms | 90.7 ms | 1.26 s | — | 642.9 ms | 658.3 ms | 12.61 s | 12.47 s | 12.44 s | 1.91 s | 2.19 s | 12.74 s | 14.16 s |
| `stats.grouped_all_perturbations` | 5.05 s | 5.08 s | >=20.00 s | — | >=20.00 s | >=20.00 s | >=20.00 s | >=20.00 s | >=20.00 s | >=20.00 s | >=20.00 s | >=20.00 s | >=20.00 s |
| `stats.full_qc_raw` | 3.79 s | 3.70 s | >=20.00 s | — | >=20.00 s | >=20.00 s | >=20.00 s | >=20.00 s | >=20.00 s | 7.71 s | 8.24 s | >=20.00 s | >=20.00 s |
| `stats.full_mean_var_norm` | 1.23 s | 1.23 s | 2.62 s | — | 3.17 s | 748.0 ms | 1.56 s | 1.72 s | 1.79 s | 7.15 s | 12.48 s | >=20.00 s | >=20.00 s |
| `stats.grouped_clusters` | 1.63 s | 1.63 s | >=20.00 s | — | >=20.00 s | >=20.00 s | >=20.00 s | >=20.00 s | >=20.00 s | >=20.00 s | >=20.00 s | >=20.00 s | >=20.00 s |
| `stats.grouped_markers_64` | 1.54 s | 1.51 s | 11.96 s | — | 12.20 s | 10.00 s | 3.36 s | 3.67 s | 3.77 s | 14.30 s | 6.73 s | >=20.00 s | 7.12 s |
| `linalg.spmm_right_all_64` | 3.04 s | 3.05 s | >=20.00 s | — | >=20.00 s | >=20.00 s | >=20.00 s | >=20.00 s | >=20.00 s | 15.28 s | >=20.00 s | >=20.00 s | >=20.00 s |
| `linalg.spmm_left_all_64` | 3.26 s | 3.24 s | >=20.00 s | — | >=20.00 s | >=20.00 s | >=20.00 s | >=20.00 s | >=20.00 s | >=20.00 s | >=20.00 s | >=20.00 s | >=20.00 s |
| `linalg.spmm_left_subset_0p1pct` | 8.77 ms | 8.46 ms | 147.1 ms | — | 137.3 ms | 139.8 ms | 10.20 s | 9.41 s | 9.73 s | 262.7 ms | 1.53 s | 2.21 s | >=20.00 s |
| `linalg.spmm_left_subset_cluster` | 44.3 ms | 44.0 ms | 1.52 s | — | 3.15 s | 3.27 s | 17.60 s | 16.10 s | 14.31 s | 3.71 s | 2.34 s | 18.22 s | >=20.00 s |
| `linalg.pca_hvg_50` | 14.38 s | 14.48 s | >=20.00 s | — | >=20.00 s | >=20.00 s | >=20.00 s | >=20.00 s | >=20.00 s | >=20.00 s | >=20.00 s | >=20.00 s | >=20.00 s |
| `linalg.pathway_scores_512` | >=20.00 s | >=20.00 s | >=20.00 s | — | >=20.00 s | >=20.00 s | >=20.00 s | >=20.00 s | >=20.00 s | >=20.00 s | >=20.00 s | >=20.00 s | >=20.00 s |
| `linalg.spmm_left_hvg_64` | 3.34 s | 3.30 s | >=20.00 s | — | >=20.00 s | >=20.00 s | >=20.00 s | >=20.00 s | >=20.00 s | 5.49 s | 9.81 s | >=20.00 s | 11.11 s |
| `transforms.raw_spmm_64` | 2.78 s | 2.79 s | >=20.00 s | — | >=20.00 s | >=20.00 s | >=20.00 s | >=20.00 s | >=20.00 s | 11.37 s | >=20.00 s | >=20.00 s | >=20.00 s |
| `transforms.tfidf_spmm_64` | 10.85 s | 10.84 s | >=20.00 s | — | >=20.00 s | >=20.00 s | >=20.00 s | >=20.00 s | >=20.00 s | 14.94 s | >=20.00 s | >=20.00 s | >=20.00 s |
| `transforms.tfidf_pca_50` | >=20.00 s | 19.00 s | >=20.00 s | — | >=20.00 s | >=20.00 s | >=20.00 s | >=20.00 s | >=20.00 s | >=20.00 s | >=20.00 s | >=20.00 s | >=20.00 s |
| `transforms.control_subtract_pert_means` | 7.21 s | 7.17 s | >=20.00 s | — | 6.08 s | 6.93 s | 12.43 s | 12.84 s | 12.87 s | >=20.00 s | >=20.00 s | >=20.00 s | >=20.00 s |
| `transforms.control_subtract_spmm_64` | 5.56 s | 5.65 s | >=20.00 s | — | >=20.00 s | >=20.00 s | >=20.00 s | >=20.00 s | >=20.00 s | >=20.00 s | >=20.00 s | >=20.00 s | >=20.00 s |
| `transforms.control_subtract_batch_hvg` | 288.0 ms | 277.2 ms | 736.1 ms | 173.7 ms | >=1820.30 s | 17.63 s | >=589.05 s | >=2171.39 s | >=3346.76 s | 5.47 s | >=156.60 s | 15.70 s | >=260.17 s |
| `transforms.zscore_spmm_64` | 5.59 s | 5.65 s | >=20.00 s | — | >=20.00 s | >=20.00 s | >=20.00 s | >=20.00 s | >=20.00 s | >=20.00 s | >=20.00 s | >=20.00 s | >=20.00 s |
| `transforms.zscore_batch_hvg` | 310.4 ms | 309.9 ms | 732.1 ms | 185.3 ms | >=1189.28 s | 16.93 s | >=591.53 s | >=1570.86 s | >=3008.62 s | 5.56 s | >=156.40 s | 18.01 s | >=265.40 s |
| `de.wilcoxon_cluster_vs_rest` | 32.42 s | 32.65 s | 38.65 s | — | 38.79 s | 38.67 s | 50.89 s | 51.90 s | 52.34 s | >=44681.84 s | >=29236.45 s | >=54640.23 s | >=30079.88 s |
| `de.wilcoxon_pert_vs_control` | 33.87 s | 33.95 s | 77.57 s | — | 77.28 s | 77.73 s | 90.97 s | 91.75 s | 91.60 s | >=1333370.13 s | >=1361924.19 s | >=1420754.38 s | >=1414312.26 s |
| `de.wilcoxon_pert_vs_rest` | 32.10 s | 32.19 s | 84.68 s | — | 84.16 s | 85.73 s | 107.46 s | 112.66 s | 110.90 s | >=36384.70 s | >=26152.27 s | >=53304.93 s | >=27609.40 s |
| `feature_read.single_high` | 621.4 ms | 598.3 ms | 7.93 s | — | >=20.00 s | >=20.00 s | 568.0 ms | 579.3 ms | 42.5 ms | 9.72 s | 299.5 ms | 15.93 s | 325.8 ms |
| `feature_read.single_med` | 624.8 ms | 606.4 ms | 7.88 s | — | >=20.00 s | >=20.00 s | 566.9 ms | 571.2 ms | 18.9 ms | 9.60 s | 237.7 ms | >=20.00 s | 253.5 ms |
| `feature_read.single_low` | 627.9 ms | 607.3 ms | 7.87 s | — | >=20.00 s | >=20.00 s | 563.7 ms | 568.3 ms | 15.6 ms | 9.57 s | 239.8 ms | >=20.00 s | 243.2 ms |
| `feature_read.markers_64_dense_norm` | 1.20 s | 1.18 s | 9.66 s | — | >=20.00 s | >=20.00 s | 793.0 ms | 1.44 s | 1.78 s | 15.31 s | 5.52 s | >=20.00 s | 6.12 s |
| `feature_read.markers_64_sparse_raw` | 1.58 s | 1.57 s | >=20.00 s | — | >=20.00 s | >=20.00 s | >=20.00 s | 1.37 s | 1.59 s | 12.72 s | 2.93 s | >=20.00 s | 3.05 s |
| `diagnostic.random_1pct_rows` | 61.9 ms | 61.7 ms | 15.60 s | >=20.00 s | 1.68 s | >=20.00 s | >=20.00 s | >=20.00 s | >=20.00 s | 3.99 s | 13.36 s | >=20.00 s | >=20.00 s |
| `diagnostic.all_features_blocks_256` | >=135.56 s | >=135.10 s | >=322.75 s | — | >=2165.19 s | >=2424.20 s | >=42.50 s | >=107.03 s | >=231.59 s | >=917.58 s | >=542.70 s | >=1309.96 s | >=599.15 s |

#### Cold-Cache Latency & Physical Disk Read Amplification (`amp = disk_read / store_bytes`)

| Operation | `cscm-h5ad` | `cscm-zarr` | `csr-h5ad` | `csr-zarr` | `csc-h5ad` | `csc-zarr` | `bpcells-cell` | `bpcells-feature` | `bpcells-cell-h5` | `bpcells-feature-h5` |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `storage.footprint_and_open` | 3.65 s (1.00x) | 3.34 s (1.01x) | 56.72 s (0.50x) | 57.66 s (0.50x) | 56.71 s (0.50x) | 57.67 s (0.50x) | 877.2 ms (0.01x) | 863.1 ms (0.02x) | 1.85 s (0.02x) | 1.72 s (0.03x) |
| `batch.epoch_hvg_256` | >=298.04 s (0.22x) | >=1956.43 s (1.00x) | >=217868.15 s (0.50x) | >=2216.34 s (0.18x) | >=241913.63 s (0.50x) | >=314066.94 s (0.50x) | >=562.21 s (0.55x) | >=11616.07 s (0.45x) | >=2566.97 s (0.58x) | >=31177.88 s (0.55x) |
| `batch.epoch_all_4096` | >=73.78 s (0.79x) | >=1365.88 s (0.99x) | >=1014.95 s (0.19x) | >=2937.86 s (0.22x) | >=16332.70 s (0.50x) | >=19502.25 s (0.50x) | >=548.18 s (0.58x) | >=5136.41 s (1.00x) | >=2782.47 s (0.59x) | >=10603.37 s (0.99x) |
| `subset.sample_block` | 1.03 s (0.22x) | 15.04 s (0.99x) | >=20.00 s | >=20.00 s | >=20.00 s | >=20.00 s | 15.82 s (0.47x) | 15.92 s (1.00x) | >=20.00 s | >=20.00 s |
| `subset.cluster_raw` | 757.9 ms (0.14x) | 13.39 s (0.99x) | >=20.00 s | >=20.00 s | >=20.00 s | >=20.00 s | 17.04 s (0.35x) | >=20.00 s | >=20.00 s | >=20.00 s |
| `subset.cluster_norm_hvg` | 792.3 ms (0.14x) | 13.43 s (1.00x) | >=20.00 s | >=20.00 s | >=20.00 s | >=20.00 s | 9.03 s (0.35x) | 7.65 s (0.45x) | >=20.00 s | 14.42 s (0.55x) |
| `subset.perturbation_raw` | 80.3 ms (0.01x) | 1.08 s (0.42x) | 401.6 ms (0.00x) | 669.4 ms (0.01x) | >=20.00 s | >=20.00 s | 216.6 ms (0.01x) | 10.01 s (1.00x) | 1.06 s (0.03x) | >=20.00 s |
| `subset.perturbation_norm_hvg` | 84.2 ms (0.01x) | 1.09 s (0.43x) | >=20.00 s | 670.2 ms (0.01x) | >=20.00 s | >=20.00 s | 226.6 ms (0.01x) | 4.04 s (0.45x) | 1.03 s (0.03x) | 12.35 s (0.55x) |
| `subset.random_4096` | 260.7 ms (0.03x) | 6.41 s (0.99x) | 5.05 s (0.05x) | 13.68 s (0.13x) | >=20.00 s | >=20.00 s | 3.86 s (0.13x) | 11.76 s (1.00x) | 14.68 s (0.40x) | >=20.00 s |
| `subset.random_1000` | 115.9 ms (0.01x) | 2.48 s (0.91x) | 1.38 s (0.01x) | 2.72 s (0.03x) | >=20.00 s | >=20.00 s | 1.21 s (0.05x) | 10.21 s (1.00x) | 4.82 s (0.16x) | >=20.00 s |
| `subset.all_obs_norm_hvg` | 8.30 s (1.00x) | 7.95 s (1.00x) | >=20.00 s | >=20.00 s | >=20.00 s | >=20.00 s | >=20.00 s | >=20.00 s | >=20.00 s | >=20.00 s |
| `stats.full_qc_raw` | 7.42 s (1.00x) | 7.02 s (1.00x) | >=20.00 s | >=20.00 s | >=20.00 s | >=20.00 s | 10.21 s (1.00x) | 10.24 s (1.00x) | >=20.00 s | >=20.00 s |
| `transforms.control_subtract_batch_hvg` | 4.96 s (0.06x) | >=32.52 s (1.00x) | >=3567.45 s (0.50x) | >=36.06 s (0.18x) | >=3958.66 s (0.50x) | >=4890.96 s (0.50x) | 13.62 s (0.30x) | >=169.59 s (0.45x) | >=44.54 s (0.56x) | >=433.41 s (0.55x) |
| `transforms.zscore_batch_hvg` | 5.00 s (0.06x) | >=33.74 s (1.00x) | >=3566.90 s (0.50x) | >=36.01 s (0.18x) | >=3958.43 s (0.50x) | >=4788.33 s (0.50x) | 13.79 s (0.30x) | >=166.87 s (0.45x) | >=43.29 s (0.57x) | >=435.18 s (0.55x) |
| `feature_read.single_high` | 4.29 s (1.00x) | 3.90 s (1.00x) | >=20.00 s | >=20.00 s | 589.8 ms (0.00x) | 41.4 ms (0.00x) | 10.92 s (1.00x) | 312.8 ms (0.00x) | >=20.00 s | 337.9 ms (0.00x) |
| `feature_read.single_med` | 4.29 s (1.00x) | 3.93 s (1.00x) | >=20.00 s | >=20.00 s | 573.9 ms (0.00x) | 22.2 ms (0.00x) | 10.70 s (1.00x) | 241.6 ms (0.00x) | >=20.00 s | 259.3 ms (0.00x) |
| `feature_read.single_low` | 4.31 s (1.00x) | 3.91 s (1.00x) | >=20.00 s | >=20.00 s | 583.9 ms (0.00x) | 21.6 ms (0.00x) | 10.73 s (1.00x) | 247.6 ms (0.00x) | >=20.00 s | 261.7 ms (0.00x) |
| `feature_read.markers_64_dense_norm` | 4.88 s (1.00x) | 4.47 s (1.00x) | >=20.00 s | >=20.00 s | 1.43 s (0.01x) | 1.66 s (0.01x) | 15.70 s (1.00x) | 4.69 s (0.02x) | >=20.00 s | 5.03 s (0.03x) |
| `feature_read.markers_64_sparse_raw` | 5.26 s (1.00x) | 4.87 s (1.00x) | >=20.00 s | >=20.00 s | 1.37 s (0.01x) | 1.57 s (0.01x) | 13.87 s (1.00x) | 3.12 s (0.02x) | >=20.00 s | 3.71 s (0.03x) |
| `diagnostic.all_features_blocks_256` | >=159.39 s (1.00x) | >=156.47 s (1.00x) | >=2165.26 s (0.50x) | >=2463.84 s (0.50x) | >=107.45 s (0.11x) | >=202.38 s (0.07x) | >=942.38 s (1.00x) | >=541.22 s (0.07x) | >=1683.61 s (0.99x) | >=660.80 s (0.04x) |

#### NVIDIA L4 GPU Minibatch Loading & End-to-End PyTorch `bf16` Training

| GPU Operation | System | Median Wall / Epoch | Throughput (`cells/s`) | Batch Median | H2D (`MB/batch`) | Peak GPU (`MB`) | SM Util |
|---|---|---:|---:|---:|---:|---:|---:|
| `gpu_loader.dense_hvg_256` | `cscm-h5ad` | 2.01 s | 497,628 | 0.03 ms | 0.00 | 1,697 | 0.0% |
| `gpu_loader.dense_hvg_256` | `cscm-zarr` | 2.04 s | 491,243 | 0.03 ms | 0.00 | 1,697 | 0.0% |
| `gpu_loader.dense_hvg_256` | `csr-mem` | 9.35 s | 107,005 | 0.24 ms | 2.05 | 4 | 0.0% |
| `gpu_loader.dense_hvg_256` | `csr-h5ad` | 251.67 s | 3,973 | 0.29 ms | 2.05 | 4 | 0.0% |
| `gpu_loader.dense_hvg_4096` | `cscm-h5ad` | 365.9 ms | 2,732,777 | 0.94 ms | 0.00 | 1,873 | 0.0% |
| `gpu_loader.dense_hvg_4096` | `cscm-zarr` | 376.9 ms | 2,653,005 | 0.97 ms | 0.00 | 1,873 | 0.0% |
| `gpu_loader.dense_hvg_4096` | `csr-mem` | 11.67 s | 85,675 | 2.75 ms | 32.77 | 64 | 0.0% |
| `gpu_loader.dense_hvg_4096` | `csr-h5ad` | 244.40 s | 4,092 | 2.77 ms | 32.77 | 64 | 0.0% |
| `gpu_loader.dense_hvg_4096_stream` | `cscm-h5ad` | 646.0 ms | 1,547,902 | 0.78 ms | 7.20 | 216 | 0.0% |
| `gpu_loader.dense_hvg_4096_stream` | `cscm-zarr` | 649.9 ms | 1,538,759 | 0.79 ms | 7.20 | 216 | 0.0% |
| `gpu_loader.dense_all_4096` | `cscm-h5ad` | 531.2 ms | 1,882,593 | 1.63 ms | 0.00 | 2,451 | 0.0% |
| `gpu_loader.dense_all_4096` | `cscm-zarr` | 535.7 ms | 1,866,871 | 1.67 ms | 0.00 | 2,451 | 0.0% |
| `gpu_loader.dense_all_4096` | `csr-mem` | 19.38 s | 51,605 | 11.13 ms | 135.14 | 258 | 0.0% |
| `gpu_loader.dense_all_4096` | `csr-h5ad` | 246.59 s | 4,055 | 11.06 ms | 135.14 | 258 | 0.0% |
| `gpu_loader.perturbation_sets` | `cscm-h5ad` | 41.2 ms | 845,971 | 1.19 ms | 0.00 | 1,703 | 0.0% |
| `gpu_loader.perturbation_sets` | `cscm-zarr` | 40.7 ms | 856,219 | 1.21 ms | 0.00 | 1,703 | 0.0% |
| `gpu_loader.perturbation_sets` | `csr-mem` | 1.20 s | 28,983 | 37.42 ms | 0.00 | 17 | 0.0% |
| `gpu_loader.sparse_csr_4096` | `cscm-h5ad` | 465.9 ms | 2,146,494 | 0.03 ms | 0.00 | 2,382 | 0.0% |
| `gpu_loader.sparse_csr_4096` | `cscm-zarr` | 475.8 ms | 2,101,506 | 0.03 ms | 0.00 | 2,382 | 0.0% |
| `gpu_loader.sparse_csr_4096` | `csr-mem` | 71.88 s | 13,912 | 58.97 ms | 0.00 | 200 | 0.0% |
| `gpu_loader.tokens_4096` | `cscm-h5ad` | 384.1 ms | 2,603,250 | 0.03 ms | 0.00 | 1,782 | 0.0% |
| `gpu_loader.tokens_4096` | `cscm-zarr` | 392.2 ms | 2,549,432 | 0.03 ms | 0.00 | 1,782 | 0.0% |
| `gpu_loader.tokens_4096` | `csr-mem` | 45.95 s | 21,763 | 2.83 ms | 33.57 | 48 | 0.0% |
| `gpu_train.count_vae_epoch` | `cscm-h5ad` | 4.25 s | 235,091 | 17.41 ms | 0.00 | 2,528 | 87.8% |
| `gpu_train.count_vae_epoch` | `cscm-zarr` | 4.29 s | 232,915 | 17.58 ms | 0.00 | 2,528 | 93.3% |
| `gpu_train.count_vae_epoch` | `csr-mem` | 35.56 s | 28,122 | 55.28 ms | 32.77 | 704 | 13.1% |
| `gpu_train.count_vae_epoch` | `csr-h5ad` | 245.75 s | 4,069 | 1055.91 ms | 32.77 | 704 | 2.6% |
| `gpu_train.token_transformer` | `cscm-h5ad` | 6268.16 s | 159 | 801.53 ms | 0.00 | 17,882 | 99.8% |
| `gpu_train.token_transformer` | `cscm-zarr` | 6594.90 s | 152 | 841.84 ms | 0.00 | 17,882 | 99.8% |
| `gpu_train.token_transformer` | `csr-mem` | 6245.51 s | 160 | 800.20 ms | 1.05 | 16,114 | 99.8% |

### 4.2 Tabula Sapiens 1M (`ts_1m`, `1,025,717 x 60,606`, `nnz = 3.37B`)

#### Storage Footprint, Open RAM & Chunked Ingestion

| System | Raw `bits/nnz` | Both States `bits/nnz` | Open RAM Growth | Warm Open | Cold Open (`amp`) | Chunked Ingest |
|---|---:|---:|---:|---:|---:|---:|
| `cscm-h5ad` | 6.42 | 6.42 | 2558.7 MB | 1.57 s | 5.05 s (1.00x) | 43.83 s |
| `cscm-zarr` | 6.30 | 6.30 | 2653.2 MB | 1.72 s | 4.73 s (1.00x) | 69.98 s |
| `csr-mem` | 96.02 | 192.04 | 38680.7 MB | 59.75 s | — | 143.20 s |
| `csr-gather` | 96.02 | 192.04 | 38594.8 MB | 59.83 s | — | 163.72 s |
| `csr-h5ad` | 96.17 | 192.34 | 38606.5 MB | 60.57 s | 60.54 s (0.50x) | 139.05 s |
| `csr-zarr` | 96.03 | 192.06 | 39776.4 MB | 61.47 s | 61.38 s (0.50x) | 166.09 s |
| `csc-mem` | 96.00 | 192.00 | 38603.5 MB | 59.73 s | — | 555.81 s |
| `csc-h5ad` | 96.15 | 192.30 | 38621.4 MB | 60.50 s | 60.47 s (0.50x) | 517.50 s |
| `csc-zarr` | 96.01 | 192.03 | 38845.1 MB | 61.64 s | 61.42 s (0.50x) | 547.82 s |
| `bpcells-cell` | 13.75 | 13.75 | 42.4 MB | 851.7 ms | 961.7 ms (0.01x) | 51.09 s |
| `bpcells-feature` | 10.99 | 10.99 | 44.7 MB | 886.3 ms | 949.0 ms (0.01x) | 227.11 s |
| `bpcells-cell-h5` | 13.96 | 13.96 | 0.0 MB | 1.69 s | 1.94 s (0.02x) | 53.95 s |
| `bpcells-feature-h5` | 11.18 | 11.18 | 0.0 MB | 1.66 s | 1.88 s (0.02x) | 265.31 s |

#### Warm Latency Across CPU Operations (`16` Threads)

| Operation | `cscm-h5ad` | `cscm-zarr` | `csr-mem` | `csr-gather` | `csr-h5ad` | `csr-zarr` | `csc-mem` | `csc-h5ad` | `csc-zarr` | `bpcells-cell` | `bpcells-feature` | `bpcells-cell-h5` | `bpcells-feature-h5` |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `batch.epoch_hvg_256` | 18.77 s | 18.26 s | >=29.83 s | 8.39 s | >=540754.67 s | >=2395.89 s | >=51800.83 s | >=242158.21 s | >=327466.23 s | >=596.70 s | >=1772.58 s | >=3012.68 s | >=7678.18 s |
| `batch.epoch_all_4096` | 9.56 s | 9.06 s | >=8895.67 s | >=15058.63 s | >=1109.14 s | >=3130.82 s | >=18427.56 s | >=18424.34 s | >=22118.39 s | >=332.64 s | >=6424.34 s | >=1458.90 s | >=8995.38 s |
| `subset.sample_block` | 137.3 ms | 135.4 ms | 17.43 s | >=20.00 s | 15.55 s | >=20.00 s | >=20.00 s | >=20.00 s | >=20.00 s | >=20.00 s | >=20.00 s | >=20.00 s | >=20.00 s |
| `subset.cluster_raw` | 74.6 ms | 76.7 ms | 16.51 s | >=20.00 s | 9.00 s | >=20.00 s | >=20.00 s | >=20.00 s | >=20.00 s | >=20.00 s | >=20.00 s | >=20.00 s | >=20.00 s |
| `subset.cluster_norm_hvg` | 26.0 ms | 35.2 ms | 301.8 ms | 9.66 ms | >=20.00 s | >=20.00 s | 15.24 s | >=20.00 s | >=20.00 s | 1.87 s | 1.10 s | >=20.00 s | 4.53 s |
| `subset.random_4096` | 24.5 ms | 31.4 ms | 16.35 s | >=20.00 s | 5.37 s | 13.73 s | >=20.00 s | >=20.00 s | >=20.00 s | 3.78 s | 14.56 s | 10.21 s | >=20.00 s |
| `subset.random_1000` | 9.00 ms | 10.5 ms | 16.29 s | >=20.00 s | 1.14 s | 2.19 s | >=20.00 s | >=20.00 s | >=20.00 s | 796.1 ms | 10.55 s | 2.62 s | >=20.00 s |
| `subset.all_obs_norm_hvg` | 2.15 s | 2.13 s | 13.30 s | 759.4 ms | >=20.00 s | >=20.00 s | 5.35 s | >=20.00 s | >=20.00 s | >=20.00 s | 15.89 s | >=20.00 s | >=20.00 s |
| `curation.shuffle_subset_80pct` | 8.55 s | 8.70 s | 184.30 s | — | >=180.00 s | >=180.00 s | >=180.00 s | >=180.00 s | >=180.00 s | 48.45 s | >=180.00 s | >=180.00 s | >=180.00 s |
| `curation.concat_8_shards_union` | >=180.00 s | >=180.00 s | >=180.00 s | — | >=180.00 s | >=180.00 s | >=180.00 s | >=180.00 s | >=180.00 s | >=180.00 s | >=180.00 s | >=180.00 s | >=180.00 s |
| `curation.sort_by_condition` | 9.72 s | 8.95 s | 194.69 s | — | >=180.00 s | >=180.00 s | >=180.00 s | >=180.00 s | >=180.00 s | 57.60 s | >=180.00 s | >=180.00 s | >=180.00 s |
| `stats.subset_0p1pct_raw` | 14.1 ms | 14.5 ms | 63.5 ms | — | 62.8 ms | 128.0 ms | 12.84 s | 13.17 s | 13.23 s | 80.2 ms | 1.63 s | 657.0 ms | >=20.00 s |
| `stats.subset_0p1pct_norm` | 14.2 ms | 15.9 ms | 43.2 ms | — | 40.0 ms | 126.6 ms | 12.74 s | 12.60 s | 13.01 s | 138.8 ms | 1.77 s | 679.9 ms | >=20.00 s |
| `stats.subset_cluster_norm` | 44.0 ms | 52.5 ms | 605.4 ms | — | 2.12 s | 3.09 s | 15.89 s | 15.82 s | 15.45 s | 4.19 s | 2.92 s | 16.30 s | >=20.00 s |
| `stats.full_qc_raw` | 6.11 s | 6.09 s | >=20.00 s | — | >=20.00 s | >=20.00 s | >=20.00 s | >=20.00 s | >=20.00 s | 8.56 s | 10.18 s | >=20.00 s | >=20.00 s |
| `stats.full_mean_var_norm` | 1.86 s | 1.88 s | 3.29 s | — | 3.35 s | 1.07 s | 1.60 s | 1.55 s | 388.1 ms | 7.27 s | 14.05 s | >=20.00 s | >=20.00 s |
| `stats.grouped_clusters` | 3.95 s | 3.91 s | >=20.00 s | — | >=20.00 s | >=20.00 s | >=20.00 s | >=20.00 s | >=20.00 s | >=20.00 s | >=20.00 s | >=20.00 s | >=20.00 s |
| `stats.grouped_pseudobulk_sum` | 2.15 s | 2.14 s | 4.59 s | — | 2.32 s | 1.82 s | 5.39 s | 5.11 s | 4.45 s | >=20.00 s | >=20.00 s | >=20.00 s | >=20.00 s |
| `stats.grouped_markers_64` | 1.00 s | 975.5 ms | 12.26 s | — | 12.37 s | 10.18 s | 3.07 s | 2.98 s | 736.4 ms | 14.46 s | 6.47 s | >=20.00 s | 6.45 s |
| `linalg.spmm_right_all_64` | 3.86 s | 3.85 s | >=20.00 s | — | >=20.00 s | >=20.00 s | >=20.00 s | >=20.00 s | >=20.00 s | 17.04 s | >=20.00 s | >=20.00 s | >=20.00 s |
| `linalg.spmm_left_all_64` | 5.17 s | 5.28 s | >=20.00 s | — | >=20.00 s | >=20.00 s | >=20.00 s | >=20.00 s | >=20.00 s | >=20.00 s | >=20.00 s | >=20.00 s | >=20.00 s |
| `linalg.spmm_left_subset_0p1pct` | 12.5 ms | 12.8 ms | 168.9 ms | — | 162.7 ms | 290.5 ms | 12.83 s | 12.96 s | 13.46 s | 427.9 ms | 2.28 s | 2.69 s | >=20.00 s |
| `linalg.spmm_left_subset_cluster` | 65.8 ms | 69.9 ms | 1.75 s | — | 3.26 s | 2.72 s | 16.60 s | 18.91 s | 18.40 s | 4.67 s | 3.03 s | 16.79 s | >=20.00 s |
| `linalg.pca_hvg_50` | 12.05 s | 11.98 s | >=20.00 s | — | >=20.00 s | >=20.00 s | 14.37 s | 14.22 s | 14.56 s | >=20.00 s | >=20.00 s | >=20.00 s | >=20.00 s |
| `linalg.pathway_scores_512` | 6.73 s | 6.73 s | >=20.00 s | — | >=20.00 s | >=20.00 s | >=20.00 s | >=20.00 s | >=20.00 s | >=20.00 s | >=20.00 s | >=20.00 s | >=20.00 s |
| `linalg.spmm_left_hvg_64` | 1.80 s | 1.81 s | 14.94 s | — | 15.15 s | 15.16 s | 10.26 s | 10.02 s | 9.90 s | 3.61 s | 5.64 s | >=20.00 s | 7.55 s |
| `transforms.raw_spmm_64` | 3.58 s | 3.58 s | >=20.00 s | — | >=20.00 s | >=20.00 s | >=20.00 s | >=20.00 s | >=20.00 s | 11.68 s | >=20.00 s | >=20.00 s | >=20.00 s |
| `transforms.tfidf_spmm_64` | 12.26 s | 12.27 s | >=20.00 s | — | >=20.00 s | >=20.00 s | >=20.00 s | >=20.00 s | >=20.00 s | 15.71 s | >=20.00 s | >=20.00 s | >=20.00 s |
| `transforms.tfidf_pca_50` | 12.03 s | 12.05 s | >=20.00 s | — | >=20.00 s | >=20.00 s | 14.16 s | 13.82 s | 13.85 s | >=20.00 s | >=20.00 s | >=20.00 s | >=20.00 s |
| `transforms.control_subtract_spmm_64` | 6.51 s | 6.50 s | >=20.00 s | — | >=20.00 s | >=20.00 s | >=20.00 s | >=20.00 s | >=20.00 s | >=20.00 s | >=20.00 s | >=20.00 s | >=20.00 s |
| `transforms.control_subtract_batch_hvg` | 243.6 ms | 257.9 ms | 528.5 ms | 158.7 ms | >=1856.48 s | 19.16 s | >=809.92 s | >=1804.38 s | >=3913.08 s | 5.26 s | >=28.38 s | 17.86 s | >=86.32 s |
| `transforms.zscore_spmm_64` | 6.51 s | 6.54 s | >=20.00 s | — | >=20.00 s | >=20.00 s | >=20.00 s | >=20.00 s | >=20.00 s | >=20.00 s | >=20.00 s | >=20.00 s | >=20.00 s |
| `transforms.zscore_batch_hvg` | 272.5 ms | 265.0 ms | 536.4 ms | 168.2 ms | >=1258.56 s | 18.10 s | >=826.74 s | >=1297.39 s | >=3381.64 s | 5.37 s | >=28.52 s | >=20.65 s | >=86.12 s |
| `de.wilcoxon_cluster_vs_rest` | 34.04 s | 33.99 s | 48.82 s | — | 49.32 s | 51.05 s | 56.93 s | 55.85 s | 56.20 s | >=261414.75 s | >=160200.88 s | >=360838.51 s | >=84809.88 s |
| `feature_read.single_high` | 521.5 ms | 537.6 ms | 9.65 s | — | >=20.00 s | >=20.00 s | 481.8 ms | 477.4 ms | 108.7 ms | 10.68 s | 354.1 ms | 17.74 s | 296.9 ms |
| `feature_read.single_med` | 526.5 ms | 525.2 ms | 9.61 s | — | >=20.00 s | >=20.00 s | 476.7 ms | 482.6 ms | 20.5 ms | 10.42 s | 270.7 ms | >=20.00 s | 273.1 ms |
| `feature_read.single_low` | 521.3 ms | 532.3 ms | 9.61 s | — | >=20.00 s | >=20.00 s | 477.1 ms | 478.1 ms | 17.2 ms | 10.42 s | 253.7 ms | >=20.00 s | 252.6 ms |
| `feature_read.markers_64_dense_norm` | 790.6 ms | 801.5 ms | 9.89 s | — | >=20.00 s | >=20.00 s | 531.2 ms | 688.7 ms | 335.0 ms | 13.34 s | 3.03 s | >=20.00 s | 3.18 s |
| `feature_read.markers_64_sparse_raw` | 1.05 s | 1.07 s | >=20.00 s | — | >=20.00 s | >=20.00 s | >=20.00 s | 632.8 ms | 263.5 ms | 10.63 s | 413.1 ms | >=20.00 s | 438.4 ms |
| `diagnostic.random_1pct_rows` | 54.9 ms | 75.2 ms | >=20.00 s | >=20.00 s | 1.86 s | >=20.00 s | >=20.00 s | >=20.00 s | >=20.00 s | 6.42 s | 16.87 s | >=20.00 s | >=20.00 s |
| `diagnostic.all_features_blocks_256` | >=1320.32 s | >=1323.99 s | >=2569.97 s | — | >=16669.32 s | >=19019.19 s | >=220.95 s | >=509.37 s | >=976.06 s | >=4817.92 s | >=2478.58 s | >=7814.45 s | >=2503.07 s |

#### Cold-Cache Latency & Physical Disk Read Amplification (`amp = disk_read / store_bytes`)

| Operation | `cscm-h5ad` | `cscm-zarr` | `csr-h5ad` | `csr-zarr` | `csc-h5ad` | `csc-zarr` | `bpcells-cell` | `bpcells-feature` | `bpcells-cell-h5` | `bpcells-feature-h5` |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `storage.footprint_and_open` | 5.05 s (1.00x) | 4.73 s (1.00x) | 60.54 s (0.50x) | 61.38 s (0.50x) | 60.47 s (0.50x) | 61.42 s (0.50x) | 961.7 ms (0.01x) | 949.0 ms (0.01x) | 1.94 s (0.02x) | 1.88 s (0.02x) |
| `batch.epoch_hvg_256` | >=361.90 s (0.14x) | >=2277.11 s (1.00x) | >=238515.75 s (0.50x) | >=2393.76 s (0.17x) | >=241911.60 s (0.50x) | >=357277.41 s (0.50x) | >=624.31 s (0.45x) | >=1844.69 s (0.10x) | >=3162.01 s (0.44x) | >=7593.21 s (0.17x) |
| `batch.epoch_all_4096` | >=85.40 s (0.60x) | >=1561.89 s (1.00x) | >=1108.94 s (0.19x) | >=3124.65 s (0.21x) | >=18430.55 s (0.50x) | >=22873.42 s (0.50x) | >=610.60 s (0.51x) | >=6186.98 s (1.00x) | >=3039.20 s (0.50x) | >=13024.57 s (0.99x) |
| `subset.sample_block` | 1.29 s (0.15x) | >=20.00 s | >=20.00 s | >=20.00 s | >=20.00 s | >=20.00 s | >=20.00 s | >=20.00 s | >=20.00 s | >=20.00 s |
| `subset.cluster_raw` | 682.1 ms (0.06x) | 14.59 s (1.00x) | 15.13 s (0.13x) | >=20.00 s | >=20.00 s | >=20.00 s | >=20.00 s | >=20.00 s | >=20.00 s | >=20.00 s |
| `subset.cluster_norm_hvg` | 627.9 ms (0.06x) | 14.54 s (1.00x) | >=20.00 s | >=20.00 s | >=20.00 s | >=20.00 s | 11.57 s (0.62x) | 2.06 s (0.10x) | >=20.00 s | 5.90 s (0.17x) |
| `subset.random_4096` | 272.1 ms (0.02x) | 7.13 s (1.00x) | 5.37 s (0.05x) | 14.15 s (0.12x) | >=20.00 s | >=20.00 s | 4.10 s (0.11x) | 13.58 s (1.00x) | 14.82 s (0.33x) | >=20.00 s |
| `subset.random_1000` | 127.6 ms (0.01x) | 3.06 s (0.81x) | 1.41 s (0.01x) | 2.93 s (0.03x) | >=20.00 s | >=20.00 s | 1.35 s (0.04x) | 12.03 s (1.00x) | 5.20 s (0.13x) | >=20.00 s |
| `subset.all_obs_norm_hvg` | 7.25 s (1.00x) | 6.79 s (1.00x) | >=20.00 s | >=20.00 s | >=20.00 s | >=20.00 s | >=20.00 s | 16.32 s (0.10x) | >=20.00 s | >=20.00 s |
| `stats.full_qc_raw` | 11.23 s (1.00x) | 10.80 s (1.00x) | >=20.00 s | >=20.00 s | >=20.00 s | >=20.00 s | 11.63 s (1.00x) | 14.52 s (1.00x) | >=20.00 s | >=20.00 s |
| `transforms.control_subtract_batch_hvg` | 5.97 s (0.05x) | >=35.93 s (1.00x) | >=3806.75 s (0.50x) | >=38.37 s (0.17x) | >=3861.45 s (0.50x) | >=5740.94 s (0.50x) | 13.23 s (0.26x) | >=30.41 s (0.10x) | >=50.25 s (0.44x) | >=107.56 s (0.17x) |
| `transforms.zscore_batch_hvg` | 5.96 s (0.05x) | >=36.15 s (1.00x) | >=3807.60 s (0.50x) | >=38.35 s (0.17x) | >=3860.26 s (0.50x) | >=5067.84 s (0.50x) | 13.85 s (0.26x) | >=30.17 s (0.10x) | >=49.85 s (0.44x) | >=107.38 s (0.17x) |
| `feature_read.single_high` | 5.59 s (1.00x) | 5.24 s (1.00x) | >=20.00 s | >=20.00 s | 497.6 ms (0.00x) | 46.4 ms (0.00x) | 11.91 s (1.00x) | 299.2 ms (0.00x) | >=20.00 s | 307.5 ms (0.00x) |
| `feature_read.single_med` | 5.57 s (1.00x) | 5.23 s (1.00x) | >=20.00 s | >=20.00 s | 488.8 ms (0.00x) | 23.0 ms (0.00x) | 11.86 s (1.00x) | 274.7 ms (0.00x) | >=20.00 s | 275.8 ms (0.00x) |
| `feature_read.single_low` | 5.58 s (1.00x) | 5.21 s (1.00x) | >=20.00 s | >=20.00 s | 479.0 ms (0.00x) | 21.0 ms (0.00x) | 11.81 s (1.00x) | 260.1 ms (0.00x) | >=20.00 s | 256.9 ms (0.00x) |
| `feature_read.markers_64_dense_norm` | 5.86 s (1.00x) | 5.50 s (1.00x) | >=20.00 s | >=20.00 s | 683.5 ms (0.00x) | 328.4 ms (0.00x) | 14.42 s (1.00x) | 2.80 s (0.00x) | >=20.00 s | 3.00 s (0.01x) |
| `feature_read.markers_64_sparse_raw` | 6.17 s (1.00x) | 5.70 s (1.00x) | >=20.00 s | >=20.00 s | 648.8 ms (0.00x) | 281.9 ms (0.00x) | 11.96 s (1.00x) | 499.9 ms (0.00x) | >=20.00 s | 773.9 ms (0.01x) |
| `diagnostic.all_features_blocks_256` | >=1617.44 s (1.00x) | >=1665.30 s (1.00x) | >=16668.86 s (0.50x) | >=19546.61 s (0.50x) | >=508.21 s (0.09x) | >=944.86 s (0.05x) | >=5128.40 s (1.00x) | >=2494.22 s (0.03x) | >=10269.22 s (0.99x) | >=2505.78 s (0.03x) |

#### NVIDIA L4 GPU Minibatch Loading & End-to-End PyTorch `bf16` Training

| GPU Operation | System | Median Wall / Epoch | Throughput (`cells/s`) | Batch Median | H2D (`MB/batch`) | Peak GPU (`MB`) | SM Util |
|---|---|---:|---:|---:|---:|---:|---:|
| `gpu_loader.dense_hvg_256` | `cscm-h5ad` | 2.12 s | 484,632 | 0.03 ms | 0.00 | 2,541 | 0.0% |
| `gpu_loader.dense_hvg_256` | `cscm-zarr` | 2.16 s | 475,903 | 0.03 ms | 0.00 | 2,541 | 0.0% |
| `gpu_loader.dense_hvg_256` | `csr-mem` | 7.57 s | 135,494 | 0.24 ms | 2.05 | 4 | 0.0% |
| `gpu_loader.dense_hvg_256` | `csr-h5ad` | 249.69 s | 4,108 | 0.36 ms | 2.05 | 4 | 0.0% |
| `gpu_loader.dense_hvg_4096` | `cscm-h5ad` | 284.3 ms | 3,607,952 | 0.53 ms | 0.00 | 2,717 | 0.0% |
| `gpu_loader.dense_hvg_4096` | `cscm-zarr` | 281.1 ms | 3,649,069 | 0.52 ms | 0.00 | 2,717 | 0.0% |
| `gpu_loader.dense_hvg_4096` | `csr-mem` | 11.97 s | 85,673 | 2.76 ms | 32.77 | 64 | 0.0% |
| `gpu_loader.dense_hvg_4096` | `csr-h5ad` | 256.48 s | 3,999 | 2.77 ms | 32.77 | 64 | 0.0% |
| `gpu_loader.dense_hvg_4096_stream` | `cscm-h5ad` | 739.8 ms | 1,386,522 | 0.48 ms | 10.55 | 228 | 0.0% |
| `gpu_loader.dense_hvg_4096_stream` | `cscm-zarr` | 730.2 ms | 1,404,655 | 0.48 ms | 10.55 | 228 | 0.0% |
| `gpu_loader.dense_all_4096` | `cscm-h5ad` | 1.84 s | 556,224 | 6.79 ms | 0.00 | 8,203 | 0.0% |
| `gpu_loader.dense_all_4096` | `cscm-zarr` | 1.84 s | 556,891 | 6.79 ms | 0.00 | 8,203 | 0.0% |
| `gpu_loader.dense_all_4096` | `csr-mem` | 96.26 s | 10,656 | 80.69 ms | 992.97 | 1,894 | 0.0% |
| `gpu_loader.dense_all_4096` | `csr-h5ad` | 370.38 s | 2,769 | 80.61 ms | 992.97 | 1,894 | 0.0% |
| `gpu_loader.sparse_csr_4096` | `cscm-h5ad` | 577.9 ms | 1,774,791 | 0.03 ms | 0.00 | 3,463 | 0.0% |
| `gpu_loader.sparse_csr_4096` | `cscm-zarr` | 567.5 ms | 1,807,299 | 0.03 ms | 0.00 | 3,463 | 0.0% |
| `gpu_loader.sparse_csr_4096` | `csr-mem` | 114.32 s | 8,973 | 100.63 ms | 0.00 | 208 | 0.0% |
| `gpu_loader.tokens_4096` | `cscm-h5ad` | 480.1 ms | 2,136,449 | 0.03 ms | 0.00 | 2,625 | 0.0% |
| `gpu_loader.tokens_4096` | `cscm-zarr` | 477.8 ms | 2,146,782 | 0.03 ms | 0.00 | 2,625 | 0.0% |
| `gpu_loader.tokens_4096` | `csr-mem` | 1066.60 s | 962 | 8.74 ms | 33.57 | 48 | 0.0% |
| `gpu_train.count_vae_epoch` | `cscm-h5ad` | 4.25 s | 241,415 | 16.96 ms | 0.00 | 3,413 | 92.7% |
| `gpu_train.count_vae_epoch` | `cscm-zarr` | 4.24 s | 241,733 | 16.92 ms | 0.00 | 3,413 | 95.2% |
| `gpu_train.count_vae_epoch` | `csr-mem` | 37.98 s | 27,008 | 35.27 ms | 32.77 | 704 | 9.4% |
| `gpu_train.count_vae_epoch` | `csr-h5ad` | 216.53 s | 4,737 | 928.64 ms | 32.77 | 704 | 2.1% |
| `gpu_train.token_transformer` | `cscm-h5ad` | 6501.70 s | 158 | 811.63 ms | 0.36 | 16,440 | 99.6% |
| `gpu_train.token_transformer` | `cscm-zarr` | 6477.44 s | 158 | 808.85 ms | 0.36 | 16,440 | 99.7% |
| `gpu_train.token_transformer` | `csr-mem` | 6530.15 s | 157 | 818.17 ms | 1.05 | 16,436 | 99.7% |

## 5. Shuffled vs Condition-Sorted Ordering Tradeoff (`gwps_quick`, `ts_quick`, `gwps_1m`)

### GWPS Quick (`100k` cells, sorted by `perturbation`)

| Metric / Operation | Mode | `cscm-h5ad` (Shuffled -> Sorted) | `csr-h5ad` (Shuffled -> Sorted) | `csc-h5ad` (Shuffled -> Sorted) | `bpcells-cell` (Shuffled -> Sorted) | `bpcells-feature` (Shuffled -> Sorted) |
|---|---:|---:|---:|---:|---:|---:|
| `storage.footprint_and_open` (`bits/nnz`) | `warm` | 4.62 -> **4.62** | 64.18 -> **64.18** | 64.17 -> **64.17** | 12.45 -> **12.43** | 8.44 -> **8.45** |
| `curation.sort_by_condition` (1-time sort) | `warm` | 719.1 ms | 10.85 s | 33.56 s | 5.57 s | 22.22 s |
| `subset.perturbation_raw` | `warm` | 4.31 ms -> **4.09 ms** | 61.9 ms -> **12.3 ms** | 2.84 s -> **2.81 s** | 34.4 ms -> **17.7 ms** | 977.1 ms -> **982.2 ms** |
| `subset.perturbation_raw` | `cold` | 41.2 ms (0.04x) -> **12.9 ms (0.01x)** | 104.1 ms (0.01x) -> **15.6 ms (0.00x)** | 4.07 s (0.50x) -> **4.04 s (0.50x)** | 124.3 ms (0.05x) -> **22.4 ms (0.00x)** | 1.00 s (1.00x) -> **991.6 ms (1.00x)** |
| `subset.perturbation_norm_hvg` | `warm` | 4.89 ms -> **4.87 ms** | 2.26 s -> **2.25 s** | 2.56 s -> **2.55 s** | 18.4 ms -> **13.0 ms** | 274.3 ms -> **267.5 ms** |
| `subset.perturbation_norm_hvg` | `cold` | 40.2 ms (0.04x) -> **15.5 ms (0.01x)** | 3.48 s (0.50x) -> **3.48 s (0.50x)** | 3.79 s (0.50x) -> **3.78 s (0.50x)** | 117.6 ms (0.05x) -> **19.0 ms (0.00x)** | 739.0 ms (0.75x) -> **675.2 ms (0.75x)** |
| `subset.all_perturbations_sweep` | `warm` | >=33.07 s -> **>=31.68 s** | >=13153.78 s -> **>=9758.60 s** | >=16920.95 s -> **>=12682.81 s** | >=56.04 s -> **>=41.45 s** | >=2613.87 s -> **>=2615.28 s** |
| `batch.perturbation_sets` | `warm` | 3.06 s -> **2.74 s** | >=680.55 s -> **>=514.90 s** | >=885.94 s -> **>=663.10 s** | >=14.42 s -> **>=10.34 s** | >=144.93 s -> **>=149.96 s** |
| `subset.cluster_raw` | `warm` | 13.8 ms -> **20.1 ms** | 945.7 ms -> **1.18 s** | 1.99 s -> **1.95 s** | 1.51 s -> **1.93 s** | 1.87 s -> **2.06 s** |
| `subset.cluster_raw` | `cold` | 330.4 ms (0.46x) -> **333.7 ms (0.54x)** | 1.56 s (0.17x) -> **1.96 s (0.23x)** | 4.45 s (0.50x) -> **4.41 s (0.50x)** | 2.48 s (0.66x) -> **2.51 s (0.74x)** | 2.38 s (1.00x) -> **2.30 s (1.00x)** |
| `stats.grouped_all_perturbations` | `warm` | 2.83 s -> **2.76 s** | 6.05 s -> **4.98 s** | 5.88 s -> **5.48 s** | >=10.00 s -> **>=10.00 s** | >=10.00 s -> **>=10.00 s** |
| `transforms.control_subtract_pert_means` | `warm` | 5.23 s -> **>=10.00 s** | 2.63 s -> **>=10.00 s** | 3.55 s -> **>=10.00 s** | >=10.00 s -> **>=10.00 s** | >=10.00 s -> **>=10.00 s** |
| `de.wilcoxon_pert_vs_control` | `warm` | 2.26 s -> **2.04 s** | 26.37 s -> **26.20 s** | 27.86 s -> **27.51 s** | >=118410.94 s -> **>=88945.32 s** | >=116349.20 s -> **>=87410.19 s** |
| `de.wilcoxon_cluster_vs_rest` | `warm` | 1.93 s -> **1.74 s** | 3.47 s -> **2.72 s** | 4.03 s -> **4.00 s** | >=409.25 s -> **>=361.25 s** | >=353.89 s -> **>=377.43 s** |

### Tabula Sapiens Quick (`100k` cells, sorted by `donor_celltype`)

| Metric / Operation | Mode | `cscm-h5ad` (Shuffled -> Sorted) | `csr-h5ad` (Shuffled -> Sorted) | `csc-h5ad` (Shuffled -> Sorted) | `bpcells-cell` (Shuffled -> Sorted) | `bpcells-feature` (Shuffled -> Sorted) |
|---|---:|---:|---:|---:|---:|---:|
| `storage.footprint_and_open` (`bits/nnz`) | `warm` | 6.50 -> **6.50** | 64.23 -> **64.23** | 64.23 -> **64.23** | 13.76 -> **13.73** | 11.11 -> **10.65** |
| `curation.sort_by_condition` (1-time sort) | `warm` | 838.5 ms | 10.50 s | 33.66 s | 5.53 s | 23.02 s |
| `subset.cluster_raw` | `warm` | 17.0 ms -> **18.2 ms** | 620.6 ms -> **174.5 ms** | 2.01 s -> **1.82 s** | 1.22 s -> **1.08 s** | 1.57 s -> **1.76 s** |
| `subset.cluster_raw` | `cold` | 327.6 ms (0.29x) -> **59.4 ms (0.04x)** | 1.06 s (0.11x) -> **275.7 ms (0.02x)** | 4.61 s (0.50x) -> **4.44 s (0.50x)** | 2.07 s (0.41x) -> **2.38 s (0.05x)** | 2.03 s (1.00x) -> **2.90 s (1.00x)** |
| `stats.grouped_pseudobulk_sum` | `warm` | 425.9 ms -> **430.3 ms** | 302.8 ms -> **305.7 ms** | 632.6 ms -> **583.9 ms** | 2.57 s -> **1.82 s** | 2.93 s -> **3.42 s** |
| `de.wilcoxon_cluster_vs_rest` | `warm` | 2.02 s -> **1.91 s** | 6.06 s -> **6.08 s** | 6.69 s -> **6.64 s** | >=2948.97 s -> **>=2607.97 s** | >=2545.52 s -> **>=2103.79 s** |

### GWPS Standard (`1,000,000` cells, sorted by `perturbation`)

| Metric / Operation | Mode | `cscm-h5ad` (Shuffled -> Sorted) | `csr-h5ad` (Shuffled -> Sorted) | `csc-h5ad` (Shuffled -> Sorted) | `bpcells-cell` (Shuffled -> Sorted) | `bpcells-feature` (Shuffled -> Sorted) |
|---|---:|---:|---:|---:|---:|---:|
| `storage.footprint_and_open` (`bits/nnz`) | `warm` | 4.60 -> **4.60** | 96.17 -> **96.17** | 96.15 -> **96.15** | 12.45 -> **12.43** | 8.40 -> **8.45** |
| `curation.sort_by_condition` (1-time sort) | `warm` | 7.30 s | >=180.00 s | >=180.00 s | 60.54 s | >=180.00 s |
| `subset.perturbation_raw` | `warm` | 4.97 ms -> **4.31 ms** | 386.3 ms -> **18.5 ms** | >=20.00 s -> **>=20.00 s** | 96.7 ms -> **31.0 ms** | 10.33 s -> **10.22 s** |
| `subset.perturbation_raw` | `cold` | 80.3 ms (0.01x) -> **61.3 ms (0.00x)** | 401.6 ms (0.00x) -> **31.2 ms (0.00x)** | >=20.00 s -> **>=20.00 s** | 216.6 ms (0.01x) -> **33.0 ms (0.00x)** | 10.01 s (1.00x) -> **9.69 s (1.00x)** |
| `subset.perturbation_norm_hvg` | `warm` | 5.64 ms -> **5.23 ms** | >=20.00 s -> **>=20.00 s** | >=20.00 s -> **>=20.00 s** | 34.1 ms -> **28.0 ms** | 2.38 s -> **2.36 s** |
| `subset.perturbation_norm_hvg` | `cold` | 84.2 ms (0.01x) -> **67.0 ms (0.01x)** | >=20.00 s -> **>=20.00 s** | >=20.00 s -> **>=20.00 s** | 226.6 ms (0.01x) -> **30.6 ms (0.00x)** | 4.04 s (0.45x) -> **4.07 s (0.45x)** |
| `subset.all_perturbations_sweep` | `warm` | >=50.22 s -> **>=51.32 s** | >=551619.68 s -> **>=183734.76 s** | >=611753.34 s -> **>=244428.77 s** | >=561.29 s -> **>=118.59 s** | >=26300.41 s -> **>=26083.34 s** |
| `batch.perturbation_sets` | `warm` | 5.13 s -> **5.36 s** | >=27892.86 s -> **>=27924.29 s** | >=30980.82 s -> **>=30979.24 s** | >=93.51 s -> **>=44.45 s** | >=1381.94 s -> **>=1513.18 s** |
| `stats.grouped_all_perturbations` | `warm` | 5.05 s -> **5.05 s** | >=20.00 s -> **>=20.00 s** | >=20.00 s -> **>=20.00 s** | >=20.00 s -> **>=20.00 s** | >=20.00 s -> **>=20.00 s** |
| `transforms.control_subtract_pert_means` | `warm` | 7.21 s -> **>=20.00 s** | 6.08 s -> **>=20.00 s** | 12.84 s -> **>=20.00 s** | >=20.00 s -> **>=20.00 s** | >=20.00 s -> **>=20.00 s** |
| `de.wilcoxon_pert_vs_control` | `warm` | 33.87 s -> **34.97 s** | 77.28 s -> **76.09 s** | 91.75 s -> **88.36 s** | >=1333370.13 s -> **>=947090.15 s** | >=1361924.19 s -> **>=937004.28 s** |

## 6. Complete Per-Dataset & Per-Tier Benchmark Tables (All Executed Suites)

---

## Dataset: `gwps_quick` (`100,000 x 8,248`, `nnz = 315,891,049`, modality = `screen`)

### 2.1 Compression Floor & Storage Footprint (`storage.footprint_and_open`)

- **Cover (1973) Lossless Combinatorial Two-Part Bounds (`bits/nnz`):** `1D-Col = 3.827` (`Shannon = 3.829`), `Sparsity-Unif = 3.723`, `Cluster-DP = 3.740`, **`Stratified-Best = 3.723`**
- **Generative NB Two-Part Code-Length Floor (`bits/nnz`):** `level_0_global = 4.888`, `level_1_per_feature = 3.822`, **`level_2_feature_plus_depth = 3.588`**

| System / Container | Raw `bits/nnz` | Both States `bits/nnz` | Ratio vs `level_2` Floor | Open RAM Growth | Open Latency (Warm) | Ingest Time (`storage.ingest_chunks`) |
|---|---:|---:|---:|---:|---:|---:|
| `csr-mem` | 64.01 | 128.02 | 17.82x | 4826.6 MB | 1.532 s | 9.584 s |
| `cscm-h5ad` | 4.62 | 4.62 | 1.29x | 167.0 MB | 206.6 ms | 3.635 s |
| `cscm-zarr` | 4.51 | 4.51 | 1.26x | 222.8 MB | 178.0 ms | 6.450 s |
| `csr-gather` | 64.01 | 128.02 | 17.82x | 4820.1 MB | 1.560 s | 12.159 s |
| `csr-h5ad` | 64.18 | 128.36 | 17.87x | 4820.1 MB | 2.310 s | 10.316 s |
| `csr-zarr` | 64.03 | 128.05 | 17.85x | 5141.7 MB | 5.371 s | 13.799 s |
| `csc-mem` | 64.00 | 128.00 | 17.84x | 4820.1 MB | 1.521 s | 44.637 s |
| `csc-h5ad` | 64.17 | 128.34 | 17.89x | 4820.1 MB | 2.323 s | 42.941 s |
| `csc-zarr` | 64.02 | 128.03 | 17.84x | 5328.5 MB | 5.421 s | 46.404 s |
| `bpcells-cell` | 12.45 | 12.45 | 3.47x | 0.0 MB | 43.7 ms | 4.541 s |
| `bpcells-feature` | 8.44 | 8.44 | 2.35x | 0.0 MB | 42.5 ms | 21.751 s |
| `bpcells-cell-h5` | 12.66 | 12.66 | 3.53x | 0.0 MB | 129.2 ms | 5.369 s |
| `bpcells-feature-h5` | 8.61 | 8.61 | 2.40x | 0.0 MB | 126.4 ms | 24.824 s |
| `csr-h5ad-gzip4` *(archival)* | 17.20 | — | 4.79x | — | — | 12.103 s |
| `csr-h5ad-lzf` *(archival)* | 42.75 | — | 11.92x | — | — | 4.961 s |
| `csr-zarr-zstd` *(archival)* | 10.77 | — | 3.00x | — | — | 679.5 ms |
| `csr-byteshuffle-zstd22` *(archival)* | 6.67 | — | 1.86x | — | — | 7.975 s |
| `csc-byteshuffle-zstd22` *(archival)* | 5.79 | — | 1.61x | — | — | 9.411 s |
| `csr-lzma-9e` *(archival)* | 7.30 | — | 2.03x | — | — | 25.160 s |
| `csc-lzma-9e` *(archival)* | 6.78 | — | 1.89x | — | — | 24.485 s |

### 2.2 Tier A — Decisive CPU/Disk Operations (`batch.*`, `subset.*`, `storage.*`)

| Operation | Mode | System | Median Time | vs `csr-mem` | Peak Working RAM | Key Diagnostic / Guardrail | Verified |
|---|---:|---|---:|---:|---:|---|:---:|
| `storage.ingest_chunks` | `warm` | `csr-mem` | 9.584 s | 1.00x | 5300.3 MB | — | PASS |
| `storage.footprint_and_open` | `warm` | `csr-mem` | 1.532 s | 1.00x | 0.0 MB | — | PASS |
| `batch.epoch_hvg_256` | `warm` | `csr-mem` | 3.536 s | 1.00x | 6.0 MB | producer=3.455 s, rho=1.000, rho=0.9998<=1.05 | PASS |
| `batch.epoch_all_4096` | `warm` | `csr-mem` | 1.362 s | 1.00x | 238.0 MB | producer=1.117 s, rho=1.000, rho=1.0000<=1.05 | PASS |
| `batch.perturbation_sets` | `warm` | `csr-mem` | 6.062 s | 1.00x | 0.0 MB | producer=5.932 s | PASS |
| `subset.sample_block` | `warm` | `csr-mem` | 22.2 ms | 1.00x | 0.0 MB | — | PASS |
| `subset.cluster_raw` | `warm` | `csr-mem` | 17.9 ms | 1.00x | 0.0 MB | — | PASS |
| `subset.cluster_norm_hvg` | `warm` | `csr-mem` | 50.3 ms | 1.00x | 0.0 MB | — | PASS |
| `subset.perturbation_raw` | `warm` | `csr-mem` | 3.98 ms | 1.00x | 0.0 MB | — | PASS |
| `subset.perturbation_norm_hvg` | `warm` | `csr-mem` | 5.84 ms | 1.00x | 0.0 MB | — | PASS |
| `subset.random_4096` | `warm` | `csr-mem` | 45.3 ms | 1.00x | 0.0 MB | — | PASS |
| `subset.random_1000` | `warm` | `csr-mem` | 15.0 ms | 1.00x | 0.0 MB | — | PASS |
| `subset.all_perturbations_sweep` | `warm` | `csr-mem` * | >=28.525 s | 1.00x | 0.0 MB | — | PASS |
| `storage.ingest_chunks` | `warm` | `cscm-h5ad` | 3.635 s | 0.38x | 5062.8 MB | — | PASS |
| `storage.footprint_and_open` | `warm` | `cscm-h5ad` | 206.6 ms | 0.13x | 0.0 MB | — | PASS |
| `storage.footprint_and_open` | `cold` | `cscm-h5ad` | 399.6 ms | 0.26x | 0.0 MB | amp=1.00x | PASS |
| `batch.epoch_hvg_256` | `warm` | `cscm-h5ad` | 1.968 s | 0.56x | 0.0 MB | producer=1.898 s, rho=1.000, rho=0.9998<=1.05 | PASS |
| `batch.epoch_hvg_256` | `cold` | `cscm-h5ad` | 7.625 s | 2.16x | 0.0 MB | rho=1.000, amp=0.97x, rho=0.9998<=1.05 | PASS |
| `batch.epoch_all_4096` | `warm` | `cscm-h5ad` | 902.7 ms | 0.66x | 237.7 MB | producer=675.6 ms, rho=1.000, rho=1.0000<=1.05 | PASS |
| `batch.epoch_all_4096` | `cold` | `cscm-h5ad` | 2.806 s | 2.06x | 227.0 MB | rho=1.000, amp=0.96x, rho=1.0000<=1.05 | PASS |
| `batch.perturbation_sets` | `warm` | `cscm-h5ad` | 3.062 s | 0.51x | 0.0 MB | producer=2.940 s | PASS |
| `subset.sample_block` | `warm` | `cscm-h5ad` | 13.8 ms | 0.62x | 0.0 MB | — | PASS |
| `subset.sample_block` | `cold` | `cscm-h5ad` | 323.0 ms | 14.56x | 0.0 MB | amp=0.44x | PASS |
| `subset.cluster_raw` | `warm` | `cscm-h5ad` | 13.8 ms | 0.77x | 0.0 MB | — | PASS |
| `subset.cluster_raw` | `cold` | `cscm-h5ad` | 330.4 ms | 18.44x | 0.0 MB | amp=0.46x | PASS |
| `subset.cluster_norm_hvg` | `warm` | `cscm-h5ad` | 16.4 ms | 0.33x | 0.0 MB | — | PASS |
| `subset.cluster_norm_hvg` | `cold` | `cscm-h5ad` | 327.0 ms | 6.49x | 0.0 MB | amp=0.46x | PASS |
| `subset.perturbation_raw` | `warm` | `cscm-h5ad` | 4.31 ms | 1.08x | 0.0 MB | — | PASS |
| `subset.perturbation_raw` | `cold` | `cscm-h5ad` | 41.2 ms | 10.34x | 0.0 MB | amp=0.04x | PASS |
| `subset.perturbation_norm_hvg` | `warm` | `cscm-h5ad` | 4.89 ms | 0.84x | 0.0 MB | — | PASS |
| `subset.perturbation_norm_hvg` | `cold` | `cscm-h5ad` | 40.2 ms | 6.88x | 0.0 MB | amp=0.04x | PASS |
| `subset.random_4096` | `warm` | `cscm-h5ad` | 27.7 ms | 0.61x | 0.0 MB | — | PASS |
| `subset.random_4096` | `cold` | `cscm-h5ad` | 311.7 ms | 6.88x | 0.0 MB | amp=0.62x | PASS |
| `subset.random_1000` | `warm` | `cscm-h5ad` | 9.14 ms | 0.61x | 0.0 MB | — | PASS |
| `subset.random_1000` | `cold` | `cscm-h5ad` | 200.9 ms | 13.35x | 0.0 MB | amp=0.29x | PASS |
| `subset.all_perturbations_sweep` | `warm` | `cscm-h5ad` | >=33.073 s | 1.16x | 0.0 MB | — | PASS |
| `storage.ingest_chunks` | `warm` | `cscm-zarr` | 6.450 s | 0.67x | 5059.4 MB | — | PASS |
| `storage.footprint_and_open` | `warm` | `cscm-zarr` | 178.0 ms | 0.12x | 0.0 MB | — | PASS |
| `storage.footprint_and_open` | `cold` | `cscm-zarr` | 381.8 ms | 0.25x | 0.0 MB | amp=1.01x | PASS |
| `batch.epoch_hvg_256` | `warm` | `cscm-zarr` | 2.018 s | 0.57x | 0.0 MB | producer=1.976 s, rho=1.000, rho=0.9998<=1.05 | PASS |
| `batch.epoch_hvg_256` | `cold` | `cscm-zarr` | >=156.012 s | 44.12x | 0.0 MB | amp=1.00x | PASS |
| `batch.epoch_all_4096` | `warm` | `cscm-zarr` | 914.2 ms | 0.67x | 217.4 MB | producer=682.1 ms, rho=1.000, rho=1.0000<=1.05 | PASS |
| `batch.epoch_all_4096` | `cold` | `cscm-zarr` | >=34.414 s | 25.26x | 169.9 MB | amp=0.99x | PASS |
| `batch.perturbation_sets` | `warm` | `cscm-zarr` | 3.078 s | 0.51x | 0.0 MB | producer=2.958 s | PASS |
| `subset.sample_block` | `warm` | `cscm-zarr` | 15.3 ms | 0.69x | 0.0 MB | — | PASS |
| `subset.sample_block` | `cold` | `cscm-zarr` | 1.560 s | 70.27x | 0.0 MB | amp=0.99x | PASS |
| `subset.cluster_raw` | `warm` | `cscm-zarr` | 15.4 ms | 0.86x | 0.0 MB | — | PASS |
| `subset.cluster_raw` | `cold` | `cscm-zarr` | 1.562 s | 87.18x | 0.0 MB | amp=0.99x | PASS |
| `subset.cluster_norm_hvg` | `warm` | `cscm-zarr` | 15.6 ms | 0.31x | 0.0 MB | — | PASS |
| `subset.cluster_norm_hvg` | `cold` | `cscm-zarr` | 1.573 s | 31.25x | 0.0 MB | amp=1.00x | PASS |
| `subset.perturbation_raw` | `warm` | `cscm-zarr` | 4.14 ms | 1.04x | 0.0 MB | — | PASS |
| `subset.perturbation_raw` | `cold` | `cscm-zarr` | 279.0 ms | 70.07x | 0.0 MB | amp=0.92x | PASS |
| `subset.perturbation_norm_hvg` | `warm` | `cscm-zarr` | 4.95 ms | 0.85x | 0.0 MB | — | PASS |
| `subset.perturbation_norm_hvg` | `cold` | `cscm-zarr` | 274.8 ms | 47.03x | 0.0 MB | amp=0.93x | PASS |
| `subset.random_4096` | `warm` | `cscm-zarr` | 29.3 ms | 0.65x | 0.0 MB | — | PASS |
| `subset.random_4096` | `cold` | `cscm-zarr` | 1.516 s | 33.49x | 17.6 MB | amp=0.99x | PASS |
| `subset.random_1000` | `warm` | `cscm-zarr` | 9.86 ms | 0.66x | 0.0 MB | — | PASS |
| `subset.random_1000` | `cold` | `cscm-zarr` | 1.228 s | 81.65x | 0.0 MB | amp=0.99x | PASS |
| `subset.all_perturbations_sweep` | `warm` | `cscm-zarr` | >=33.367 s | 1.17x | 0.0 MB | — | PASS |
| `storage.ingest_chunks` | `warm` | `csr-gather` | 12.159 s | 1.27x | 5299.8 MB | — | PASS |
| `storage.footprint_and_open` | `warm` | `csr-gather` | 1.560 s | 1.02x | 0.0 MB | — | PASS |
| `batch.epoch_hvg_256` | `warm` | `csr-gather` | 1.034 s | 0.29x | 0.0 MB | producer=689.3 ms, rho=1.000, rho=0.9998<=1.05 | PASS |
| `batch.epoch_all_4096` | `warm` | `csr-gather` | 411.2 ms | 0.30x | 197.3 MB | producer=168.5 ms, rho=1.000, rho=1.0000<=1.05 | PASS |
| `batch.perturbation_sets` | `warm` | `csr-gather` | 1.054 s | 0.17x | 0.0 MB | producer=926.4 ms | PASS |
| `subset.sample_block` | `warm` | `csr-gather` | 4.41 ms | 0.20x | 0.0 MB | — | PASS |
| `subset.cluster_raw` | `warm` | `csr-gather` | 3.24 ms | 0.18x | 0.0 MB | — | PASS |
| `subset.cluster_norm_hvg` | `warm` | `csr-gather` | 3.82 ms | 0.08x | 0.0 MB | — | PASS |
| `subset.perturbation_raw` | `warm` | `csr-gather` | 1.81 ms | 0.45x | 0.0 MB | — | PASS |
| `subset.perturbation_norm_hvg` | `warm` | `csr-gather` | 2.08 ms | 0.36x | 0.0 MB | — | PASS |
| `subset.random_4096` | `warm` | `csr-gather` | 6.53 ms | 0.14x | 0.1 MB | — | PASS |
| `subset.random_1000` | `warm` | `csr-gather` | 2.85 ms | 0.19x | 0.0 MB | — | PASS |
| `subset.all_perturbations_sweep` | `warm` | `csr-gather` | 2.945 s | 0.10x | 0.0 MB | — | PASS |
| `storage.ingest_chunks` | `warm` | `csr-h5ad` | 10.316 s | 1.08x | 5303.9 MB | — | PASS |
| `storage.footprint_and_open` | `warm` | `csr-h5ad` | 2.310 s | 1.51x | 0.0 MB | — | PASS |
| `storage.footprint_and_open` | `cold` | `csr-h5ad` | 7.192 s | 4.70x | 0.0 MB | amp=1.00x | PASS |
| `batch.epoch_hvg_256` | `warm` | `csr-h5ad` | >=408.501 s | 115.53x | 2424.3 MB | — | PASS |
| `batch.epoch_hvg_256` | `cold` | `csr-h5ad` | >=526.317 s | 148.85x | 2408.5 MB | amp=0.50x | PASS |
| `batch.epoch_all_4096` | `warm` | `csr-h5ad` | >=16.871 s | 12.38x | 295.8 MB | — | PASS |
| `batch.epoch_all_4096` | `cold` | `csr-h5ad` | >=16.882 s | 12.39x | 295.3 MB | amp=0.50x | PASS |
| `batch.perturbation_sets` | `warm` | `csr-h5ad` | >=680.545 s | 112.27x | 2414.4 MB | — | PASS |
| `subset.sample_block` | `warm` | `csr-h5ad` | 211.4 ms | 9.53x | 15.8 MB | — | PASS |
| `subset.sample_block` | `cold` | `csr-h5ad` | 1.600 s | 72.12x | 0.0 MB | amp=0.16x | PASS |
| `subset.cluster_raw` | `warm` | `csr-h5ad` | 945.7 ms | 52.79x | 0.0 MB | — | PASS |
| `subset.cluster_raw` | `cold` | `csr-h5ad` | 1.556 s | 86.87x | 0.0 MB | amp=0.17x | PASS |
| `subset.cluster_norm_hvg` | `warm` | `csr-h5ad` | 2.306 s | 45.80x | 2446.6 MB | — | PASS |
| `subset.cluster_norm_hvg` | `cold` | `csr-h5ad` | 3.520 s | 69.91x | 2399.5 MB | amp=0.50x | PASS |
| `subset.perturbation_raw` | `warm` | `csr-h5ad` | 61.9 ms | 15.55x | 0.0 MB | — | PASS |
| `subset.perturbation_raw` | `cold` | `csr-h5ad` | 104.1 ms | 26.15x | 0.0 MB | amp=0.01x | PASS |
| `subset.perturbation_norm_hvg` | `warm` | `csr-h5ad` | 2.263 s | 387.28x | 2409.5 MB | — | PASS |
| `subset.perturbation_norm_hvg` | `cold` | `csr-h5ad` | 3.479 s | 595.23x | 2409.5 MB | amp=0.50x | PASS |
| `subset.random_4096` | `warm` | `csr-h5ad` | 1.810 s | 39.96x | 94.9 MB | — | PASS |
| `subset.random_4096` | `cold` | `csr-h5ad` | 2.317 s | 51.17x | 92.9 MB | amp=0.27x | PASS |
| `subset.random_1000` | `warm` | `csr-h5ad` | 381.3 ms | 25.35x | 12.0 MB | — | PASS |
| `subset.random_1000` | `cold` | `csr-h5ad` | 773.4 ms | 51.41x | 0.0 MB | amp=0.07x | PASS |
| `subset.all_perturbations_sweep` | `warm` | `csr-h5ad` * | >=13153.783 s | 461.14x | 2409.6 MB | — | PASS |
| `storage.ingest_chunks` | `warm` | `csr-zarr` | 13.799 s | 1.44x | 5301.4 MB | — | PASS |
| `storage.footprint_and_open` | `warm` | `csr-zarr` | 5.371 s | 3.51x | 0.0 MB | — | PASS |
| `storage.footprint_and_open` | `cold` | `csr-zarr` | 9.817 s | 6.41x | 0.0 MB | amp=1.00x | PASS |
| `batch.epoch_hvg_256` | `warm` | `csr-zarr` | >=79.877 s | 22.59x | 124.6 MB | — | PASS |
| `batch.epoch_hvg_256` | `cold` | `csr-zarr` | >=94.529 s | 26.73x | 0.7 MB | amp=0.50x | PASS |
| `batch.epoch_all_4096` | `warm` | `csr-zarr` | >=35.935 s | 26.38x | 1289.2 MB | — | PASS |
| `batch.epoch_all_4096` | `cold` | `csr-zarr` | >=34.940 s | 25.65x | 607.3 MB | amp=0.50x | PASS |
| `batch.perturbation_sets` | `warm` | `csr-zarr` | >=150.958 s | 24.90x | 5.7 MB | — | PASS |
| `subset.sample_block` | `warm` | `csr-zarr` | 585.8 ms | 26.39x | 58.7 MB | — | PASS |
| `subset.sample_block` | `cold` | `csr-zarr` | 3.634 s | 163.74x | 0.0 MB | amp=0.48x | PASS |
| `subset.cluster_raw` | `warm` | `csr-zarr` | 698.4 ms | 38.99x | 208.4 MB | — | PASS |
| `subset.cluster_raw` | `cold` | `csr-zarr` | 3.949 s | 220.47x | 109.3 MB | amp=0.49x | PASS |
| `subset.cluster_norm_hvg` | `warm` | `csr-zarr` | 2.310 s | 45.89x | 210.5 MB | — | PASS |
| `subset.cluster_norm_hvg` | `cold` | `csr-zarr` | 4.028 s | 80.01x | 194.9 MB | amp=0.49x | PASS |
| `subset.perturbation_raw` | `warm` | `csr-zarr` | 131.9 ms | 33.13x | 0.0 MB | — | PASS |
| `subset.perturbation_raw` | `cold` | `csr-zarr` | 162.9 ms | 40.90x | 0.0 MB | amp=0.02x | PASS |
| `subset.perturbation_norm_hvg` | `warm` | `csr-zarr` | 139.2 ms | 23.81x | 0.0 MB | — | PASS |
| `subset.perturbation_norm_hvg` | `cold` | `csr-zarr` | 174.5 ms | 29.86x | 0.0 MB | amp=0.02x | PASS |
| `subset.random_4096` | `warm` | `csr-zarr` | 2.484 s | 54.85x | 147.0 MB | — | PASS |
| `subset.random_4096` | `cold` | `csr-zarr` | 4.081 s | 90.12x | 304.8 MB | amp=0.50x | PASS |
| `subset.random_1000` | `warm` | `csr-zarr` | 467.1 ms | 31.05x | 0.0 MB | — | PASS |
| `subset.random_1000` | `cold` | `csr-zarr` | 2.502 s | 166.32x | 0.1 MB | amp=0.34x | PASS |
| `subset.all_perturbations_sweep` | `warm` | `csr-zarr` * | >=192.902 s | 6.76x | 0.0 MB | — | PASS |
| `storage.ingest_chunks` | `warm` | `csc-mem` | 44.637 s | 4.66x | 6284.4 MB | — | PASS |
| `storage.footprint_and_open` | `warm` | `csc-mem` | 1.521 s | 0.99x | 0.0 MB | — | PASS |
| `batch.epoch_hvg_256` | `warm` | `csc-mem` | >=227.815 s | 64.43x | 0.0 MB | — | PASS |
| `batch.epoch_all_4096` | `warm` | `csc-mem` | >=25.510 s | 18.73x | 247.1 MB | — | PASS |
| `batch.perturbation_sets` | `warm` | `csc-mem` | >=305.205 s | 50.35x | 0.0 MB | — | PASS |
| `subset.sample_block` | `warm` | `csc-mem` | 885.3 ms | 39.89x | 0.0 MB | — | PASS |
| `subset.cluster_raw` | `warm` | `csc-mem` | 945.6 ms | 52.79x | 39.0 MB | — | PASS |
| `subset.cluster_norm_hvg` | `warm` | `csc-mem` | 820.6 ms | 16.30x | 22.7 MB | — | PASS |
| `subset.perturbation_raw` | `warm` | `csc-mem` | 593.3 ms | 148.99x | 0.0 MB | — | PASS |
| `subset.perturbation_norm_hvg` | `warm` | `csc-mem` | 537.2 ms | 91.92x | 0.0 MB | — | PASS |
| `subset.random_4096` | `warm` | `csc-mem` | 1.014 s | 22.40x | 98.9 MB | — | PASS |
| `subset.random_1000` | `warm` | `csc-mem` | 799.4 ms | 53.13x | 23.7 MB | — | PASS |
| `subset.all_perturbations_sweep` | `warm` | `csc-mem` * | >=4990.272 s | 174.95x | 0.0 MB | — | PASS |
| `storage.ingest_chunks` | `warm` | `csc-h5ad` | 42.941 s | 4.48x | 6284.4 MB | — | PASS |
| `storage.footprint_and_open` | `warm` | `csc-h5ad` | 2.323 s | 1.52x | 0.0 MB | — | PASS |
| `storage.footprint_and_open` | `cold` | `csc-h5ad` | 7.190 s | 4.69x | 0.0 MB | amp=1.00x | PASS |
| `batch.epoch_hvg_256` | `warm` | `csc-h5ad` | >=534.106 s | 151.05x | 3008.8 MB | — | PASS |
| `batch.epoch_hvg_256` | `cold` | `csc-h5ad` | >=694.781 s | 196.50x | 3008.8 MB | amp=0.50x | PASS |
| `batch.epoch_all_4096` | `warm` | `csc-h5ad` | >=66.890 s | 49.10x | 2558.1 MB | — | PASS |
| `batch.epoch_all_4096` | `cold` | `csc-h5ad` | >=66.494 s | 48.81x | 2558.1 MB | amp=0.50x | PASS |
| `batch.perturbation_sets` | `warm` | `csc-h5ad` | >=885.941 s | 146.15x | 3008.0 MB | — | PASS |
| `subset.sample_block` | `warm` | `csc-h5ad` | 1.913 s | 86.20x | 2364.9 MB | — | PASS |
| `subset.sample_block` | `cold` | `csc-h5ad` | 4.364 s | 196.65x | 2364.9 MB | amp=0.50x | PASS |
| `subset.cluster_raw` | `warm` | `csc-h5ad` | 1.990 s | 111.10x | 2409.9 MB | — | PASS |
| `subset.cluster_raw` | `cold` | `csc-h5ad` | 4.450 s | 248.41x | 2410.0 MB | amp=0.50x | PASS |
| `subset.cluster_norm_hvg` | `warm` | `csc-h5ad` | 2.655 s | 52.74x | 3010.2 MB | — | PASS |
| `subset.cluster_norm_hvg` | `cold` | `csc-h5ad` | 3.887 s | 77.20x | 2987.8 MB | amp=0.50x | PASS |
| `subset.perturbation_raw` | `warm` | `csc-h5ad` | 2.845 s | 714.40x | 2407.7 MB | — | PASS |
| `subset.perturbation_raw` | `cold` | `csc-h5ad` | 4.067 s | 1021.29x | 2407.7 MB | amp=0.50x | PASS |
| `subset.perturbation_norm_hvg` | `warm` | `csc-h5ad` | 2.564 s | 438.68x | 3009.8 MB | — | PASS |
| `subset.perturbation_norm_hvg` | `cold` | `csc-h5ad` | 3.791 s | 648.66x | 3009.8 MB | amp=0.50x | PASS |
| `subset.random_4096` | `warm` | `csc-h5ad` | 3.252 s | 71.81x | 2360.6 MB | — | PASS |
| `subset.random_4096` | `cold` | `csc-h5ad` | 4.554 s | 100.55x | 2410.0 MB | amp=0.50x | PASS |
| `subset.random_1000` | `warm` | `csc-h5ad` | 1.825 s | 121.31x | 2409.9 MB | — | PASS |
| `subset.random_1000` | `cold` | `csc-h5ad` | 4.274 s | 284.07x | 2386.2 MB | amp=0.50x | PASS |
| `subset.all_perturbations_sweep` | `warm` | `csc-h5ad` * | >=16920.950 s | 593.21x | 3009.9 MB | — | PASS |
| `storage.ingest_chunks` | `warm` | `csc-zarr` | 46.404 s | 4.84x | 6284.4 MB | — | PASS |
| `storage.footprint_and_open` | `warm` | `csc-zarr` | 5.421 s | 3.54x | 0.0 MB | — | PASS |
| `storage.footprint_and_open` | `cold` | `csc-zarr` | 9.833 s | 6.42x | 0.0 MB | amp=1.00x | PASS |
| `batch.epoch_hvg_256` | `warm` | `csc-zarr` | >=1389.695 s | 393.03x | 3359.7 MB | — | PASS |
| `batch.epoch_hvg_256` | `cold` | `csc-zarr` | >=1684.495 s | 476.40x | 3361.7 MB | amp=0.50x | PASS |
| `batch.epoch_all_4096` | `warm` | `csc-zarr` | >=125.880 s | 92.40x | 3361.2 MB | — | PASS |
| `batch.epoch_all_4096` | `cold` | `csc-zarr` | >=125.486 s | 92.11x | 3361.2 MB | amp=0.50x | PASS |
| `batch.perturbation_sets` | `warm` | `csc-zarr` | >=2188.506 s | 361.03x | 3360.9 MB | — | PASS |
| `subset.sample_block` | `warm` | `csc-zarr` | 3.774 s | 170.08x | 3318.1 MB | — | PASS |
| `subset.sample_block` | `cold` | `csc-zarr` | 5.997 s | 270.21x | 3313.3 MB | amp=0.50x | PASS |
| `subset.cluster_raw` | `warm` | `csc-zarr` | 3.843 s | 214.55x | 3322.1 MB | — | PASS |
| `subset.cluster_raw` | `cold` | `csc-zarr` | 6.102 s | 340.63x | 3272.8 MB | amp=0.50x | PASS |
| `subset.cluster_norm_hvg` | `warm` | `csc-zarr` | 4.859 s | 96.51x | 3349.8 MB | — | PASS |
| `subset.cluster_norm_hvg` | `cold` | `csc-zarr` | 5.956 s | 118.29x | 3336.7 MB | amp=0.50x | PASS |
| `subset.perturbation_raw` | `warm` | `csc-zarr` | 4.593 s | 1153.35x | 3360.9 MB | — | PASS |
| `subset.perturbation_raw` | `cold` | `csc-zarr` | 5.713 s | 1434.78x | 3358.9 MB | amp=0.50x | PASS |
| `subset.perturbation_norm_hvg` | `warm` | `csc-zarr` | 4.536 s | 776.07x | 3360.7 MB | — | PASS |
| `subset.perturbation_norm_hvg` | `cold` | `csc-zarr` | 5.654 s | 967.47x | 3360.7 MB | amp=0.50x | PASS |
| `subset.random_4096` | `warm` | `csc-zarr` | 5.011 s | 110.65x | 3264.4 MB | — | PASS |
| `subset.random_4096` | `cold` | `csc-zarr` | 6.093 s | 134.55x | 3259.6 MB | amp=0.50x | PASS |
| `subset.random_1000` | `warm` | `csc-zarr` | 3.692 s | 245.38x | 3337.2 MB | — | PASS |
| `subset.random_1000` | `cold` | `csc-zarr` | 5.923 s | 393.68x | 3337.4 MB | amp=0.50x | PASS |
| `subset.all_perturbations_sweep` | `warm` | `csc-zarr` * | >=41138.997 s | 1442.23x | 3363.0 MB | — | PASS |
| `storage.ingest_chunks` | `warm` | `bpcells-cell` | 4.541 s | 0.47x | 0.0 MB | — | PASS |
| `storage.footprint_and_open` | `warm` | `bpcells-cell` | 43.7 ms | 0.03x | 0.0 MB | — | PASS |
| `storage.footprint_and_open` | `cold` | `bpcells-cell` | 57.2 ms | 0.04x | 0.0 MB | amp=0.11x | PASS |
| `batch.epoch_hvg_256` | `warm` | `bpcells-cell` | >=11.774 s | 3.33x | 43.1 MB | — | PASS |
| `batch.epoch_hvg_256` | `cold` | `bpcells-cell` | >=11.528 s | 3.26x | 29.9 MB | amp=1.00x | PASS |
| `batch.epoch_all_4096` | `warm` | `bpcells-cell` | >=16.815 s | 12.34x | 594.2 MB | — | PASS |
| `batch.epoch_all_4096` | `cold` | `bpcells-cell` | >=16.721 s | 12.27x | 693.4 MB | amp=1.00x | PASS |
| `batch.perturbation_sets` | `warm` | `bpcells-cell` | >=14.422 s | 2.38x | 361.4 MB | — | PASS |
| `subset.sample_block` | `warm` | `bpcells-cell` | 569.0 ms | 25.64x | 55.2 MB | — | PASS |
| `subset.sample_block` | `cold` | `bpcells-cell` | 1.451 s | 65.37x | 39.0 MB | amp=0.50x | PASS |
| `subset.cluster_raw` | `warm` | `bpcells-cell` | 1.507 s | 84.12x | 270.8 MB | — | PASS |
| `subset.cluster_raw` | `cold` | `bpcells-cell` | 2.477 s | 138.28x | 176.9 MB | amp=0.66x | PASS |
| `subset.cluster_norm_hvg` | `warm` | `bpcells-cell` | 425.0 ms | 8.44x | 33.6 MB | — | PASS |
| `subset.cluster_norm_hvg` | `cold` | `bpcells-cell` | 1.169 s | 23.22x | 0.0 MB | amp=0.66x | PASS |
| `subset.perturbation_raw` | `warm` | `bpcells-cell` | 34.4 ms | 8.63x | 0.0 MB | — | PASS |
| `subset.perturbation_raw` | `cold` | `bpcells-cell` | 124.3 ms | 31.22x | 0.0 MB | amp=0.05x | PASS |
| `subset.perturbation_norm_hvg` | `warm` | `bpcells-cell` | 18.4 ms | 3.15x | 0.0 MB | — | PASS |
| `subset.perturbation_norm_hvg` | `cold` | `bpcells-cell` | 117.6 ms | 20.12x | 0.0 MB | amp=0.05x | PASS |
| `subset.random_4096` | `warm` | `bpcells-cell` | 2.336 s | 51.59x | 242.1 MB | — | PASS |
| `subset.random_4096` | `cold` | `bpcells-cell` | 2.324 s | 51.32x | 195.7 MB | amp=0.90x | PASS |
| `subset.random_1000` | `warm` | `bpcells-cell` | 303.5 ms | 20.17x | 35.6 MB | — | PASS |
| `subset.random_1000` | `cold` | `bpcells-cell` | 732.2 ms | 48.67x | 0.0 MB | amp=0.23x | PASS |
| `subset.all_perturbations_sweep` | `warm` | `bpcells-cell` | >=56.036 s | 1.96x | 0.0 MB | — | PASS |
| `storage.ingest_chunks` | `warm` | `bpcells-feature` | 21.751 s | 2.27x | 0.0 MB | — | PASS |
| `storage.footprint_and_open` | `warm` | `bpcells-feature` | 42.5 ms | 0.03x | 0.0 MB | — | PASS |
| `storage.footprint_and_open` | `cold` | `bpcells-feature` | 56.4 ms | 0.04x | 0.0 MB | amp=0.16x | PASS |
| `batch.epoch_hvg_256` | `warm` | `bpcells-feature` | >=118.541 s | 33.53x | 25.8 MB | — | PASS |
| `batch.epoch_hvg_256` | `cold` | `bpcells-feature` | >=118.034 s | 33.38x | 24.6 MB | amp=0.75x | PASS |
| `batch.epoch_all_4096` | `warm` | `bpcells-feature` | >=45.457 s | 33.37x | 599.8 MB | — | PASS |
| `batch.epoch_all_4096` | `cold` | `bpcells-feature` | >=42.526 s | 31.22x | 499.9 MB | amp=1.00x | PASS |
| `batch.perturbation_sets` | `warm` | `bpcells-feature` | >=144.934 s | 23.91x | 178.6 MB | — | PASS |
| `subset.sample_block` | `warm` | `bpcells-feature` | 1.369 s | 61.67x | 126.2 MB | — | PASS |
| `subset.sample_block` | `cold` | `bpcells-feature` | 1.417 s | 63.83x | 63.6 MB | amp=1.00x | PASS |
| `subset.cluster_raw` | `warm` | `bpcells-feature` | 1.870 s | 104.38x | 355.9 MB | — | PASS |
| `subset.cluster_raw` | `cold` | `bpcells-feature` | 2.381 s | 132.91x | 269.4 MB | amp=1.00x | PASS |
| `subset.cluster_norm_hvg` | `warm` | `bpcells-feature` | 444.3 ms | 8.82x | 19.7 MB | — | PASS |
| `subset.cluster_norm_hvg` | `cold` | `bpcells-feature` | 917.1 ms | 18.22x | 0.0 MB | amp=0.75x | PASS |
| `subset.perturbation_raw` | `warm` | `bpcells-feature` | 977.1 ms | 245.37x | 3.5 MB | — | PASS |
| `subset.perturbation_raw` | `cold` | `bpcells-feature` | 1.004 s | 252.07x | 0.0 MB | amp=1.00x | PASS |
| `subset.perturbation_norm_hvg` | `warm` | `bpcells-feature` | 274.3 ms | 46.94x | 0.0 MB | — | PASS |
| `subset.perturbation_norm_hvg` | `cold` | `bpcells-feature` | 739.0 ms | 126.45x | 0.0 MB | amp=0.75x | PASS |
| `subset.random_4096` | `warm` | `bpcells-feature` | 2.517 s | 55.58x | 322.0 MB | — | PASS |
| `subset.random_4096` | `cold` | `bpcells-feature` | 2.360 s | 52.12x | 296.9 MB | amp=1.00x | PASS |
| `subset.random_1000` | `warm` | `bpcells-feature` | 1.078 s | 71.63x | 36.0 MB | — | PASS |
| `subset.random_1000` | `cold` | `bpcells-feature` | 1.165 s | 77.44x | 22.0 MB | amp=1.00x | PASS |
| `subset.all_perturbations_sweep` | `warm` | `bpcells-feature` | >=2613.872 s | 91.64x | 0.5 MB | — | PASS |
| `storage.ingest_chunks` | `warm` | `bpcells-cell-h5` | 5.369 s | 0.56x | 0.0 MB | — | PASS |
| `storage.footprint_and_open` | `warm` | `bpcells-cell-h5` | 129.2 ms | 0.08x | 0.0 MB | — | PASS |
| `storage.footprint_and_open` | `cold` | `bpcells-cell-h5` | 170.3 ms | 0.11x | 0.0 MB | amp=0.12x | PASS |
| `batch.epoch_hvg_256` | `warm` | `bpcells-cell-h5` | >=78.680 s | 22.25x | 46.1 MB | — | PASS |
| `batch.epoch_hvg_256` | `cold` | `bpcells-cell-h5` | >=78.682 s | 22.25x | 28.6 MB | amp=0.99x | PASS |
| `batch.epoch_all_4096` | `warm` | `bpcells-cell-h5` | >=70.235 s | 51.56x | 635.5 MB | — | PASS |
| `batch.epoch_all_4096` | `cold` | `bpcells-cell-h5` | >=90.418 s | 66.37x | 640.9 MB | amp=0.99x | PASS |
| `batch.perturbation_sets` | `warm` | `bpcells-cell-h5` | >=97.292 s | 16.05x | 284.4 MB | — | PASS |
| `subset.sample_block` | `warm` | `bpcells-cell-h5` | 1.453 s | 65.48x | 61.3 MB | — | PASS |
| `subset.sample_block` | `cold` | `bpcells-cell-h5` | 3.221 s | 145.12x | 43.0 MB | amp=0.86x | PASS |
| `subset.cluster_raw` | `warm` | `bpcells-cell-h5` | 2.211 s | 123.43x | 271.4 MB | — | PASS |
| `subset.cluster_raw` | `cold` | `bpcells-cell-h5` | 4.688 s | 261.70x | 178.9 MB | amp=0.92x | PASS |
| `subset.cluster_norm_hvg` | `warm` | `bpcells-cell-h5` | 1.173 s | 23.30x | 33.6 MB | — | PASS |
| `subset.cluster_norm_hvg` | `cold` | `bpcells-cell-h5` | 3.154 s | 62.65x | 0.0 MB | amp=0.92x | PASS |
| `subset.perturbation_raw` | `warm` | `bpcells-cell-h5` | 86.4 ms | 21.70x | 0.0 MB | — | PASS |
| `subset.perturbation_raw` | `cold` | `bpcells-cell-h5` | 453.6 ms | 113.91x | 0.0 MB | amp=0.16x | PASS |
| `subset.perturbation_norm_hvg` | `warm` | `bpcells-cell-h5` | 68.4 ms | 11.71x | 0.0 MB | — | PASS |
| `subset.perturbation_norm_hvg` | `cold` | `bpcells-cell-h5` | 513.2 ms | 87.81x | 0.0 MB | amp=0.16x | PASS |
| `subset.random_4096` | `warm` | `bpcells-cell-h5` | 4.165 s | 91.96x | 295.6 MB | — | PASS |
| `subset.random_4096` | `cold` | `bpcells-cell-h5` | 5.075 s | 112.08x | 201.5 MB | amp=0.96x | PASS |
| `subset.random_1000` | `warm` | `bpcells-cell-h5` | 720.3 ms | 47.88x | 27.7 MB | — | PASS |
| `subset.random_1000` | `cold` | `bpcells-cell-h5` | 2.240 s | 148.88x | 0.0 MB | amp=0.65x | PASS |
| `subset.all_perturbations_sweep` | `warm` | `bpcells-cell-h5` | >=129.835 s | 4.55x | 0.0 MB | — | PASS |
| `storage.ingest_chunks` | `warm` | `bpcells-feature-h5` | 24.824 s | 2.59x | 0.0 MB | — | PASS |
| `storage.footprint_and_open` | `warm` | `bpcells-feature-h5` | 126.4 ms | 0.08x | 0.0 MB | — | PASS |
| `storage.footprint_and_open` | `cold` | `bpcells-feature-h5` | 163.4 ms | 0.11x | 0.0 MB | amp=0.18x | PASS |
| `batch.epoch_hvg_256` | `warm` | `bpcells-feature-h5` | >=381.225 s | 107.82x | 48.0 MB | — | PASS |
| `batch.epoch_hvg_256` | `cold` | `bpcells-feature-h5` | >=398.764 s | 112.78x | 49.9 MB | amp=0.90x | PASS |
| `batch.epoch_all_4096` | `warm` | `bpcells-feature-h5` | >=63.902 s | 46.91x | 708.9 MB | — | PASS |
| `batch.epoch_all_4096` | `cold` | `bpcells-feature-h5` | >=67.960 s | 49.89x | 641.1 MB | amp=0.99x | PASS |
| `batch.perturbation_sets` | `warm` | `bpcells-feature-h5` | >=406.630 s | 67.08x | 43.1 MB | — | PASS |
| `subset.sample_block` | `warm` | `bpcells-feature-h5` | 1.865 s | 84.04x | 205.4 MB | — | PASS |
| `subset.sample_block` | `cold` | `bpcells-feature-h5` | 3.262 s | 146.98x | 211.3 MB | amp=0.99x | PASS |
| `subset.cluster_raw` | `warm` | `bpcells-feature-h5` | 2.243 s | 125.20x | 318.3 MB | — | PASS |
| `subset.cluster_raw` | `cold` | `bpcells-feature-h5` | 3.297 s | 184.05x | 280.6 MB | amp=0.99x | PASS |
| `subset.cluster_norm_hvg` | `warm` | `bpcells-feature-h5` | 929.4 ms | 18.46x | 48.4 MB | — | PASS |
| `subset.cluster_norm_hvg` | `cold` | `bpcells-feature-h5` | 2.332 s | 46.32x | 58.1 MB | amp=0.90x | PASS |
| `subset.perturbation_raw` | `warm` | `bpcells-feature-h5` | 1.427 s | 358.41x | 2.1 MB | — | PASS |
| `subset.perturbation_raw` | `cold` | `bpcells-feature-h5` | 2.691 s | 675.74x | 0.0 MB | amp=0.99x | PASS |
| `subset.perturbation_norm_hvg` | `warm` | `bpcells-feature-h5` | 753.7 ms | 128.95x | 0.0 MB | — | PASS |
| `subset.perturbation_norm_hvg` | `cold` | `bpcells-feature-h5` | 2.299 s | 393.38x | 0.0 MB | amp=0.90x | PASS |
| `subset.random_4096` | `warm` | `bpcells-feature-h5` | 2.986 s | 65.95x | 443.3 MB | — | PASS |
| `subset.random_4096` | `cold` | `bpcells-feature-h5` | 4.368 s | 96.46x | 441.7 MB | amp=0.99x | PASS |
| `subset.random_1000` | `warm` | `bpcells-feature-h5` | 1.522 s | 101.18x | 154.4 MB | — | PASS |
| `subset.random_1000` | `cold` | `bpcells-feature-h5` | 3.057 s | 203.22x | 61.3 MB | amp=0.99x | PASS |
| `subset.all_perturbations_sweep` | `warm` | `bpcells-feature-h5` | >=7674.353 s | 269.04x | 0.0 MB | — | PASS |

### 2.3 Tier A — GPU Batch Loading & PyTorch Training (`gpu_loader.*`, `gpu_train.*`)

| Operation | System | Throughput (`cells/s`) | Step/Batch Median | `device B/nnz` | Peak GPU VRAM | PCIe H2D/Batch | Verified |
|---|---|---:|---:|---:|---:|---:|:---:|
| `gpu_loader.dense_hvg_256` | `csr-mem` | 116,912 | 0.22 ms | 0.00 | 3.9 MB | 2.05 MB | PASS |
| `gpu_loader.dense_hvg_4096` | `csr-mem` | 102,787 | 2.78 ms | 0.00 | 64.0 MB | 32.77 MB | PASS |
| `gpu_loader.dense_all_4096` | `csr-mem` | 48,302 | 11.06 ms | 0.00 | 257.8 MB | 135.14 MB | PASS |
| `gpu_loader.perturbation_sets` | `csr-mem` | 38,277 | 9.99 ms | 0.00 | 5.9 MB | 0.00 MB | PASS |
| `gpu_loader.sparse_csr_4096` | `csr-mem` | 24,596 | 53.14 ms | 0.00 | 200.1 MB | 0.00 MB | PASS |
| `gpu_loader.tokens_4096` | `csr-mem` | 54,334 | 2.83 ms | 0.00 | 48.0 MB | 33.57 MB | PASS |
| `gpu_train.count_vae_epoch` | `csr-mem` | 115,043 | 18.57 ms | 0.00 | 704.0 MB | 32.77 MB | PASS |
| `gpu_train.token_transformer` | `csr-mem` | 162 | 787.01 ms | 0.00 | 16113.6 MB | 1.05 MB | PASS |
| `gpu_loader.dense_hvg_256` | `cscm-h5ad` | 523,309 | 0.03 ms | 0.56 | 180.3 MB | 0.00 MB | PASS |
| `gpu_loader.dense_hvg_4096` | `cscm-h5ad` | 2,877,557 | 0.81 ms | 0.56 | 368.7 MB | 0.00 MB | PASS |
| `gpu_loader.dense_hvg_4096_stream` | `cscm-h5ad` | 1,501,250 | 0.79 ms | 0.00 | 584.4 MB | 7.05 MB | PASS |
| `gpu_loader.dense_all_4096` | `cscm-h5ad` | 1,932,192 | 1.56 ms | 0.56 | 1329.7 MB | 0.00 MB | PASS |
| `gpu_loader.perturbation_sets` | `cscm-h5ad` | 395,424 | 0.90 ms | 0.56 | 1338.5 MB | 0.00 MB | PASS |
| `gpu_loader.sparse_csr_4096` | `cscm-h5ad` | 2,145,870 | 0.03 ms | 0.56 | 1833.3 MB | 0.00 MB | PASS |
| `gpu_loader.tokens_4096` | `cscm-h5ad` | 2,741,895 | 0.03 ms | 0.56 | 1833.3 MB | 0.00 MB | PASS |
| `gpu_train.count_vae_epoch` | `cscm-h5ad` | 229,432 | 17.77 ms | 0.56 | 2789.5 MB | 0.00 MB | PASS |
| `gpu_train.token_transformer` | `cscm-h5ad` | 156 | 821.73 ms | 0.56 | 18231.5 MB | 0.00 MB | PASS |
| `gpu_loader.dense_hvg_256` | `cscm-zarr` | 505,681 | 0.03 ms | 0.56 | 2033.4 MB | 0.00 MB | PASS |
| `gpu_loader.dense_hvg_4096` | `cscm-zarr` | 2,880,148 | 0.82 ms | 0.56 | 2221.7 MB | 0.00 MB | PASS |
| `gpu_loader.dense_hvg_4096_stream` | `cscm-zarr` | 1,530,543 | 0.79 ms | 0.00 | 2437.4 MB | 7.05 MB | PASS |
| `gpu_loader.dense_all_4096` | `cscm-zarr` | 1,955,589 | 1.56 ms | 0.56 | 3182.7 MB | 0.00 MB | PASS |
| `gpu_loader.perturbation_sets` | `cscm-zarr` | 392,265 | 0.92 ms | 0.56 | 3182.7 MB | 0.00 MB | PASS |
| `gpu_loader.sparse_csr_4096` | `cscm-zarr` | 2,192,778 | 0.03 ms | 0.56 | 3281.7 MB | 0.00 MB | PASS |
| `gpu_loader.tokens_4096` | `cscm-zarr` | 2,735,770 | 0.03 ms | 0.56 | 3281.7 MB | 0.00 MB | PASS |
| `gpu_train.count_vae_epoch` | `cscm-zarr` | 229,956 | 17.69 ms | 0.56 | 4308.3 MB | 0.00 MB | PASS |
| `gpu_train.token_transformer` | `cscm-zarr` | 155 | 825.94 ms | 0.56 | 19750.3 MB | 0.00 MB | PASS |
| `gpu_loader.dense_hvg_256` | `csr-h5ad` | 5,464 | 0.28 ms | 0.00 | 3.9 MB | 2.05 MB | PASS |
| `gpu_loader.dense_hvg_4096` | `csr-h5ad` | 5,967 | 2.76 ms | 0.00 | 64.0 MB | 32.77 MB | PASS |
| `gpu_loader.dense_all_4096` | `csr-h5ad` | 6,112 | 11.06 ms | 0.00 | 257.8 MB | 135.14 MB | PASS |
| `gpu_train.count_vae_epoch` | `csr-h5ad` | 6,878 | 662.61 ms | 0.00 | 704.0 MB | 32.77 MB | PASS |

### 2.4 Tier B — Tie-Breakers (`curation.*`, `stats.*`, `linalg.*`, `transforms.*`, `de.*`)

| Operation | Mode | System | Median Time | vs `csr-mem` | Peak Working RAM | Key Diagnostic / Guardrail | Verified |
|---|---:|---|---:|---:|---:|---|:---:|
| `curation.shuffle_subset_80pct` | `warm` | `csr-mem` | 6.666 s | 1.00x | 3858.7 MB | — | PASS |
| `curation.concat_8_shards_union` | `warm` | `csr-mem` | 23.986 s | 1.00x | 6888.1 MB | — | PASS |
| `curation.sort_by_condition` | `warm` | `csr-mem` | 9.715 s | 1.00x | 4814.7 MB | — | PASS |
| `stats.subset_0p1pct_raw` | `warm` | `csr-mem` | 1.500 s | 1.00x | 58.7 MB | prop=0.198 | PASS |
| `stats.subset_0p1pct_norm` | `warm` | `csr-mem` | 6.13 ms | 1.00x | 0.0 MB | prop=0.006 | PASS |
| `stats.subset_cluster_norm` | `warm` | `csr-mem` | 69.2 ms | 1.00x | 108.1 MB | prop=0.069 | PASS |
| `stats.grouped_all_perturbations` | `warm` | `csr-mem` | 6.213 s | 1.00x | 3095.5 MB | — | PASS |
| `linalg.spmm_right_all_64` | `warm` | `csr-mem` | >=10.000 s | 1.00x | 2458.9 MB | R/L=1.00, norm/raw=1.00x | — |
| `linalg.spmm_left_all_64` | `warm` | `csr-mem` | >=10.000 s | 1.00x | 2413.9 MB | R/L=1.00 | — |
| `linalg.spmm_left_subset_0p1pct` | `warm` | `csr-mem` | 14.0 ms | 1.00x | 0.0 MB | prop=0.001 | PASS |
| `linalg.spmm_left_subset_cluster` | `warm` | `csr-mem` | 419.0 ms | 1.00x | 116.1 MB | prop=0.042 | PASS |
| `linalg.pca_hvg_50` | `warm` | `csr-mem` | >=10.000 s | 1.00x | 3665.1 MB | — | — |
| `linalg.pathway_scores_512` | `warm` | `csr-mem` | >=10.000 s | 1.00x | 69.3 MB | — | — |
| `transforms.tfidf_spmm_64` | `warm` | `csr-mem` | >=10.000 s | 1.00x | 2458.9 MB | — | — |
| `transforms.tfidf_pca_50` | `warm` | `csr-mem` | >=10.000 s | 1.00x | 2688.2 MB | — | — |
| `transforms.control_subtract_pert_means` | `warm` | `csr-mem` * | 2.592 s | 1.00x | 3238.7 MB | naive_dense=3.3 GB | PASS |
| `transforms.control_subtract_spmm_64` | `warm` | `csr-mem` | >=10.000 s | 1.00x | 2458.9 MB | — | — |
| `transforms.control_subtract_batch_hvg` | `warm` | `csr-mem` | 628.4 ms | 1.00x | 0.0 MB | producer=607.4 ms | PASS |
| `transforms.zscore_spmm_64` | `warm` | `csr-mem` | >=10.000 s | 1.00x | 2458.9 MB | — | — |
| `transforms.zscore_batch_hvg` | `warm` | `csr-mem` | 641.2 ms | 1.00x | 0.0 MB | producer=614.7 ms, scale_hvg=763 MB | PASS |
| `de.wilcoxon_cluster_vs_rest` | `warm` | `csr-mem` | 3.534 s | 1.00x | 817.5 MB | — | PASS |
| `de.wilcoxon_pert_vs_control` | `warm` | `csr-mem` | 26.764 s | 1.00x | 4232.7 MB | — | PASS |
| `de.wilcoxon_pert_vs_rest` | `warm` | `csr-mem` | 26.619 s | 1.00x | 6273.2 MB | — | PASS |
| `curation.shuffle_subset_80pct` | `warm` | `cscm-h5ad` | 654.2 ms | 0.10x | 300.2 MB | — | PASS |
| `curation.concat_8_shards_union` | `warm` | `cscm-h5ad` | 1.893 s | 0.08x | 404.8 MB | — | PASS |
| `curation.sort_by_condition` | `warm` | `cscm-h5ad` | 719.1 ms | 0.07x | 166.6 MB | — | PASS |
| `stats.subset_0p1pct_raw` | `warm` | `cscm-h5ad` | 4.66 ms | 0.00x | 0.0 MB | prop=0.011 | PASS |
| `stats.subset_0p1pct_norm` | `warm` | `cscm-h5ad` | 5.50 ms | 0.90x | 0.0 MB | prop=0.039 | PASS |
| `stats.subset_cluster_norm` | `warm` | `cscm-h5ad` | 9.67 ms | 0.14x | 2.4 MB | prop=0.069 | PASS |
| `stats.grouped_all_perturbations` | `warm` | `cscm-h5ad` | 2.826 s | 0.45x | 1862.3 MB | — | PASS |
| `linalg.spmm_right_all_64` | `warm` | `cscm-h5ad` | 309.3 ms | 0.03x | 0.0 MB | R/L=0.84, norm/raw=1.04x | PASS |
| `linalg.spmm_left_all_64` | `warm` | `cscm-h5ad` | 367.8 ms | 0.04x | 0.0 MB | R/L=0.84 | PASS |
| `linalg.spmm_left_subset_0p1pct` | `warm` | `cscm-h5ad` | 6.27 ms | 0.45x | 0.0 MB | prop=0.017 | PASS |
| `linalg.spmm_left_subset_cluster` | `warm` | `cscm-h5ad` | 19.0 ms | 0.05x | 0.0 MB | prop=0.052 | PASS |
| `linalg.pca_hvg_50` | `warm` | `cscm-h5ad` | 1.890 s | 0.19x | 175.8 MB | cos=1.00000, cos=1.00000>=0.999 | PASS |
| `linalg.pathway_scores_512` | `warm` | `cscm-h5ad` | 2.227 s | 0.22x | 0.0 MB | — | PASS |
| `transforms.tfidf_spmm_64` | `warm` | `cscm-h5ad` | 1.149 s | 0.11x | 0.0 MB | — | PASS |
| `transforms.tfidf_pca_50` | `warm` | `cscm-h5ad` | 2.377 s | 0.24x | 165.4 MB | cos=1.00000, cos=1.00000>=0.999 | PASS |
| `transforms.control_subtract_pert_means` | `warm` | `cscm-h5ad` | 5.233 s | 2.02x | 2482.9 MB | — | PASS |
| `transforms.control_subtract_spmm_64` | `warm` | `cscm-h5ad` | 569.7 ms | 0.06x | 122.1 MB | — | PASS |
| `transforms.control_subtract_batch_hvg` | `warm` | `cscm-h5ad` | 298.6 ms | 0.48x | 0.0 MB | producer=275.2 ms | PASS |
| `transforms.control_subtract_batch_hvg` | `cold` | `cscm-h5ad` | 2.170 s | 3.45x | 0.0 MB | amp=0.97x | PASS |
| `transforms.zscore_spmm_64` | `warm` | `cscm-h5ad` | 583.6 ms | 0.06x | 122.1 MB | — | PASS |
| `transforms.zscore_batch_hvg` | `warm` | `cscm-h5ad` | 344.5 ms | 0.54x | 0.0 MB | producer=327.5 ms | PASS |
| `transforms.zscore_batch_hvg` | `cold` | `cscm-h5ad` | 2.248 s | 3.51x | 0.0 MB | amp=0.97x | PASS |
| `de.wilcoxon_cluster_vs_rest` | `warm` | `cscm-h5ad` | 1.927 s | 0.55x | 1094.6 MB | — | PASS |
| `de.wilcoxon_pert_vs_control` | `warm` | `cscm-h5ad` | 2.258 s | 0.08x | 1098.6 MB | — | PASS |
| `de.wilcoxon_pert_vs_rest` | `warm` | `cscm-h5ad` | 2.090 s | 0.08x | 1057.3 MB | — | PASS |
| `curation.shuffle_subset_80pct` | `warm` | `cscm-zarr` | 888.9 ms | 0.13x | 301.3 MB | — | PASS |
| `curation.concat_8_shards_union` | `warm` | `cscm-zarr` | 2.294 s | 0.10x | 404.7 MB | — | PASS |
| `curation.sort_by_condition` | `warm` | `cscm-zarr` | 927.6 ms | 0.10x | 170.6 MB | — | PASS |
| `stats.subset_0p1pct_raw` | `warm` | `cscm-zarr` | 4.68 ms | 0.00x | 0.0 MB | prop=0.011 | PASS |
| `stats.subset_0p1pct_norm` | `warm` | `cscm-zarr` | 5.19 ms | 0.85x | 0.0 MB | prop=0.037 | PASS |
| `stats.subset_cluster_norm` | `warm` | `cscm-zarr` | 10.8 ms | 0.16x | 0.0 MB | prop=0.076 | PASS |
| `stats.grouped_all_perturbations` | `warm` | `cscm-zarr` | 2.846 s | 0.46x | 1862.6 MB | — | PASS |
| `linalg.spmm_right_all_64` | `warm` | `cscm-zarr` | 314.4 ms | 0.03x | 0.0 MB | R/L=0.89, norm/raw=1.06x | PASS |
| `linalg.spmm_left_all_64` | `warm` | `cscm-zarr` | 355.0 ms | 0.04x | 0.0 MB | R/L=0.89 | PASS |
| `linalg.spmm_left_subset_0p1pct` | `warm` | `cscm-zarr` | 6.25 ms | 0.45x | 0.0 MB | prop=0.018 | PASS |
| `linalg.spmm_left_subset_cluster` | `warm` | `cscm-zarr` | 17.8 ms | 0.04x | 0.0 MB | prop=0.050 | PASS |
| `linalg.pca_hvg_50` | `warm` | `cscm-zarr` | 1.869 s | 0.19x | 164.4 MB | cos=1.00000, cos=1.00000>=0.999 | PASS |
| `linalg.pathway_scores_512` | `warm` | `cscm-zarr` | 2.224 s | 0.22x | 0.0 MB | — | PASS |
| `transforms.tfidf_spmm_64` | `warm` | `cscm-zarr` | 1.170 s | 0.12x | 0.0 MB | — | PASS |
| `transforms.tfidf_pca_50` | `warm` | `cscm-zarr` | 2.325 s | 0.23x | 165.1 MB | cos=1.00000, cos=1.00000>=0.999 | PASS |
| `transforms.control_subtract_pert_means` | `warm` | `cscm-zarr` | 5.185 s | 2.00x | 2482.8 MB | — | PASS |
| `transforms.control_subtract_spmm_64` | `warm` | `cscm-zarr` | 572.7 ms | 0.06x | 122.1 MB | — | PASS |
| `transforms.control_subtract_batch_hvg` | `warm` | `cscm-zarr` | 297.9 ms | 0.47x | 0.0 MB | producer=274.1 ms | PASS |
| `transforms.control_subtract_batch_hvg` | `cold` | `cscm-zarr` | >=26.003 s | 41.38x | 0.0 MB | amp=1.00x | PASS |
| `transforms.zscore_spmm_64` | `warm` | `cscm-zarr` | 604.2 ms | 0.06x | 122.1 MB | — | PASS |
| `transforms.zscore_batch_hvg` | `warm` | `cscm-zarr` | 338.6 ms | 0.53x | 0.0 MB | producer=328.1 ms | PASS |
| `transforms.zscore_batch_hvg` | `cold` | `cscm-zarr` | >=25.858 s | 40.32x | 0.0 MB | amp=1.00x | PASS |
| `de.wilcoxon_cluster_vs_rest` | `warm` | `cscm-zarr` | 1.910 s | 0.54x | 1094.6 MB | — | PASS |
| `de.wilcoxon_pert_vs_control` | `warm` | `cscm-zarr` | 2.268 s | 0.08x | 1098.6 MB | — | PASS |
| `de.wilcoxon_pert_vs_rest` | `warm` | `cscm-zarr` | 2.057 s | 0.08x | 1057.3 MB | — | PASS |
| `transforms.control_subtract_batch_hvg` | `warm` | `csr-gather` | 177.8 ms | 0.28x | 0.0 MB | producer=150.0 ms | PASS |
| `transforms.zscore_batch_hvg` | `warm` | `csr-gather` | 188.1 ms | 0.29x | 0.0 MB | producer=162.4 ms, scale_hvg=763 MB | PASS |
| `curation.shuffle_subset_80pct` | `warm` | `csr-h5ad` | 14.944 s | 2.24x | 4073.8 MB | — | PASS |
| `curation.concat_8_shards_union` | `warm` | `csr-h5ad` | 12.155 s | 0.51x | 573.9 MB | — | PASS |
| `curation.sort_by_condition` | `warm` | `csr-h5ad` | 10.846 s | 1.12x | 4819.6 MB | — | PASS |
| `stats.subset_0p1pct_raw` | `warm` | `csr-h5ad` | 1.546 s | 1.03x | 19.1 MB | prop=0.209 | PASS |
| `stats.subset_0p1pct_norm` | `warm` | `csr-h5ad` | 6.17 ms | 1.01x | 0.0 MB | prop=0.006 | PASS |
| `stats.subset_cluster_norm` | `warm` | `csr-h5ad` | 58.9 ms | 0.85x | 90.6 MB | prop=0.056 | PASS |
| `stats.grouped_all_perturbations` | `warm` | `csr-h5ad` | 6.053 s | 0.97x | 3082.7 MB | — | PASS |
| `linalg.spmm_right_all_64` | `warm` | `csr-h5ad` | >=10.000 s | 1.00x | 2458.9 MB | R/L=1.00, norm/raw=1.00x | — |
| `linalg.spmm_left_all_64` | `warm` | `csr-h5ad` | >=10.000 s | 1.00x | 2458.9 MB | R/L=1.00 | — |
| `linalg.spmm_left_subset_0p1pct` | `warm` | `csr-h5ad` | 14.5 ms | 1.04x | 0.0 MB | prop=0.001 | PASS |
| `linalg.spmm_left_subset_cluster` | `warm` | `csr-h5ad` | 186.2 ms | 0.44x | 47.2 MB | prop=0.019 | PASS |
| `linalg.pca_hvg_50` | `warm` | `csr-h5ad` | >=10.000 s | 1.00x | 3914.0 MB | — | — |
| `linalg.pathway_scores_512` | `warm` | `csr-h5ad` | >=10.000 s | 1.00x | 0.0 MB | — | — |
| `transforms.tfidf_spmm_64` | `warm` | `csr-h5ad` | >=10.000 s | 1.00x | 2458.9 MB | — | — |
| `transforms.tfidf_pca_50` | `warm` | `csr-h5ad` | >=10.000 s | 1.00x | 2838.6 MB | — | — |
| `transforms.control_subtract_pert_means` | `warm` | `csr-h5ad` * | 2.630 s | 1.01x | 3055.6 MB | naive_dense=3.3 GB | PASS |
| `transforms.control_subtract_spmm_64` | `warm` | `csr-h5ad` | >=10.000 s | 1.00x | 2458.9 MB | — | — |
| `transforms.control_subtract_batch_hvg` | `warm` | `csr-h5ad` | >=67.349 s | 107.18x | 2408.1 MB | — | PASS |
| `transforms.control_subtract_batch_hvg` | `cold` | `csr-h5ad` | >=86.153 s | 137.10x | 2408.1 MB | amp=0.50x | PASS |
| `transforms.zscore_spmm_64` | `warm` | `csr-h5ad` | >=10.000 s | 1.00x | 2458.9 MB | — | — |
| `transforms.zscore_batch_hvg` | `warm` | `csr-h5ad` | >=65.556 s | 102.23x | 2408.1 MB | scale_hvg=763 MB | PASS |
| `transforms.zscore_batch_hvg` | `cold` | `csr-h5ad` | >=86.438 s | 134.80x | 2408.1 MB | amp=0.50x, scale_hvg=763 MB | PASS |
| `de.wilcoxon_cluster_vs_rest` | `warm` | `csr-h5ad` | 3.468 s | 0.98x | 1041.6 MB | — | PASS |
| `de.wilcoxon_pert_vs_control` | `warm` | `csr-h5ad` | 26.373 s | 0.99x | 4261.6 MB | — | PASS |
| `de.wilcoxon_pert_vs_rest` | `warm` | `csr-h5ad` | 26.139 s | 0.98x | 6134.6 MB | — | PASS |
| `curation.shuffle_subset_80pct` | `warm` | `csr-zarr` | 112.569 s | 16.89x | 5498.1 MB | — | PASS |
| `curation.concat_8_shards_union` | `warm` | `csr-zarr` | 10.725 s | 0.45x | 565.4 MB | — | PASS |
| `curation.sort_by_condition` | `warm` | `csr-zarr` | 14.638 s | 1.51x | 4818.7 MB | — | PASS |
| `stats.subset_0p1pct_raw` | `warm` | `csr-zarr` | 6.05 ms | 0.00x | 0.0 MB | prop=0.001 | PASS |
| `stats.subset_0p1pct_norm` | `warm` | `csr-zarr` | 6.05 ms | 0.99x | 0.0 MB | prop=0.058 | PASS |
| `stats.subset_cluster_norm` | `warm` | `csr-zarr` | 58.0 ms | 0.84x | 75.3 MB | prop=0.554 | PASS |
| `stats.grouped_all_perturbations` | `warm` | `csr-zarr` | 4.939 s | 0.80x | 3072.3 MB | — | PASS |
| `linalg.spmm_right_all_64` | `warm` | `csr-zarr` | >=10.000 s | 1.00x | 2458.9 MB | R/L=1.00, norm/raw=1.00x | — |
| `linalg.spmm_left_all_64` | `warm` | `csr-zarr` | >=10.000 s | 1.00x | 2458.9 MB | R/L=1.00 | — |
| `linalg.spmm_left_subset_0p1pct` | `warm` | `csr-zarr` | 14.4 ms | 1.03x | 0.0 MB | prop=0.001 | PASS |
| `linalg.spmm_left_subset_cluster` | `warm` | `csr-zarr` | 183.9 ms | 0.44x | 42.3 MB | prop=0.018 | PASS |
| `linalg.pca_hvg_50` | `warm` | `csr-zarr` | >=10.000 s | 1.00x | 2913.1 MB | — | — |
| `linalg.pathway_scores_512` | `warm` | `csr-zarr` | >=10.000 s | 1.00x | 31.5 MB | — | — |
| `transforms.tfidf_spmm_64` | `warm` | `csr-zarr` | >=10.000 s | 1.00x | 2458.9 MB | — | — |
| `transforms.tfidf_pca_50` | `warm` | `csr-zarr` | >=10.000 s | 1.00x | 2713.3 MB | — | — |
| `transforms.control_subtract_pert_means` | `warm` | `csr-zarr` * | 2.637 s | 1.02x | 3054.6 MB | naive_dense=3.3 GB | PASS |
| `transforms.control_subtract_spmm_64` | `warm` | `csr-zarr` | >=10.000 s | 1.00x | 2458.9 MB | — | — |
| `transforms.control_subtract_batch_hvg` | `warm` | `csr-zarr` | >=12.877 s | 20.49x | 6.0 MB | — | PASS |
| `transforms.control_subtract_batch_hvg` | `cold` | `csr-zarr` | >=15.144 s | 24.10x | 0.0 MB | amp=0.50x | PASS |
| `transforms.zscore_spmm_64` | `warm` | `csr-zarr` | >=10.000 s | 1.00x | 2458.9 MB | — | — |
| `transforms.zscore_batch_hvg` | `warm` | `csr-zarr` | >=12.930 s | 20.16x | 0.0 MB | scale_hvg=763 MB | PASS |
| `transforms.zscore_batch_hvg` | `cold` | `csr-zarr` | >=15.321 s | 23.89x | 0.0 MB | amp=0.50x, scale_hvg=763 MB | PASS |
| `de.wilcoxon_cluster_vs_rest` | `warm` | `csr-zarr` | 2.772 s | 0.78x | 587.0 MB | — | PASS |
| `de.wilcoxon_pert_vs_control` | `warm` | `csr-zarr` | 26.481 s | 0.99x | 4184.3 MB | — | PASS |
| `de.wilcoxon_pert_vs_rest` | `warm` | `csr-zarr` | 26.135 s | 0.98x | 6260.6 MB | — | PASS |
| `curation.shuffle_subset_80pct` | `warm` | `csc-mem` | 8.248 s | 1.24x | 3856.8 MB | — | PASS |
| `curation.concat_8_shards_union` | `warm` | `csc-mem` * | 8.029 s | 0.33x | 6478.6 MB | — | PASS |
| `curation.sort_by_condition` | `warm` | `csc-mem` | 32.644 s | 3.36x | 4815.8 MB | — | PASS |
| `stats.subset_0p1pct_raw` | `warm` | `csc-mem` | 1.108 s | 0.74x | 0.0 MB | prop=0.163 | PASS |
| `stats.subset_0p1pct_norm` | `warm` | `csc-mem` | 540.3 ms | 88.17x | 0.0 MB | prop=1.053 | PASS |
| `stats.subset_cluster_norm` | `warm` | `csc-mem` | 810.5 ms | 11.71x | 91.0 MB | prop=1.580 | PASS |
| `stats.grouped_all_perturbations` | `warm` | `csc-mem` | 7.026 s | 1.13x | 3073.7 MB | — | PASS |
| `linalg.spmm_right_all_64` | `warm` | `csc-mem` | >=10.000 s | 1.00x | 2458.9 MB | R/L=1.00, norm/raw=1.00x | — |
| `linalg.spmm_left_all_64` | `warm` | `csc-mem` | >=10.000 s | 1.00x | 2458.9 MB | R/L=1.00 | — |
| `linalg.spmm_left_subset_0p1pct` | `warm` | `csc-mem` | 544.2 ms | 38.78x | 0.0 MB | prop=0.054 | PASS |
| `linalg.spmm_left_subset_cluster` | `warm` | `csc-mem` | 855.3 ms | 2.04x | 42.3 MB | prop=0.086 | PASS |
| `linalg.pca_hvg_50` | `warm` | `csc-mem` | >=10.000 s | 1.00x | 2698.5 MB | — | — |
| `linalg.pathway_scores_512` | `warm` | `csc-mem` | >=10.000 s | 1.00x | 145.1 MB | — | — |
| `transforms.tfidf_spmm_64` | `warm` | `csc-mem` | >=10.000 s | 1.00x | 2458.9 MB | — | — |
| `transforms.tfidf_pca_50` | `warm` | `csc-mem` | >=10.000 s | 1.00x | 2753.2 MB | — | — |
| `transforms.control_subtract_pert_means` | `warm` | `csc-mem` * | 3.602 s | 1.39x | 3237.7 MB | naive_dense=3.3 GB | PASS |
| `transforms.control_subtract_spmm_64` | `warm` | `csc-mem` | >=10.000 s | 1.00x | 2458.9 MB | — | — |
| `transforms.control_subtract_batch_hvg` | `warm` | `csc-mem` | >=37.322 s | 59.39x | 0.0 MB | — | PASS |
| `transforms.zscore_spmm_64` | `warm` | `csc-mem` | >=10.000 s | 1.00x | 2458.9 MB | — | — |
| `transforms.zscore_batch_hvg` | `warm` | `csc-mem` | >=37.210 s | 58.03x | 0.0 MB | scale_hvg=763 MB | PASS |
| `de.wilcoxon_cluster_vs_rest` | `warm` | `csc-mem` | 4.130 s | 1.17x | 921.7 MB | — | PASS |
| `de.wilcoxon_pert_vs_control` | `warm` | `csc-mem` | 27.984 s | 1.05x | 3698.5 MB | — | PASS |
| `de.wilcoxon_pert_vs_rest` | `warm` | `csc-mem` | 28.977 s | 1.09x | 6445.2 MB | — | PASS |
| `curation.shuffle_subset_80pct` | `warm` | `csc-h5ad` | 26.301 s | 3.95x | 6276.2 MB | — | PASS |
| `curation.concat_8_shards_union` | `warm` | `csc-h5ad` * | 9.828 s | 0.41x | 6479.3 MB | — | PASS |
| `curation.sort_by_condition` | `warm` | `csc-h5ad` | 33.557 s | 3.45x | 4819.1 MB | — | PASS |
| `stats.subset_0p1pct_raw` | `warm` | `csc-h5ad` | 593.0 ms | 0.40x | 0.0 MB | prop=0.094 | PASS |
| `stats.subset_0p1pct_norm` | `warm` | `csc-h5ad` | 539.9 ms | 88.11x | 0.0 MB | prop=10.103 | PASS |
| `stats.subset_cluster_norm` | `warm` | `csc-h5ad` | 807.9 ms | 11.67x | 56.3 MB | prop=15.116 | PASS |
| `stats.grouped_all_perturbations` | `warm` | `csc-h5ad` | 5.880 s | 0.95x | 3074.5 MB | — | PASS |
| `linalg.spmm_right_all_64` | `warm` | `csc-h5ad` | >=10.000 s | 1.00x | 2410.1 MB | R/L=1.00, norm/raw=1.00x | — |
| `linalg.spmm_left_all_64` | `warm` | `csc-h5ad` | >=10.000 s | 1.00x | 2410.1 MB | R/L=1.00 | — |
| `linalg.spmm_left_subset_0p1pct` | `warm` | `csc-h5ad` | 543.0 ms | 38.70x | 0.0 MB | prop=0.054 | PASS |
| `linalg.spmm_left_subset_cluster` | `warm` | `csc-h5ad` | 858.5 ms | 2.05x | 40.1 MB | prop=0.086 | PASS |
| `linalg.pca_hvg_50` | `warm` | `csc-h5ad` | >=10.000 s | 1.00x | 2715.5 MB | — | — |
| `linalg.pathway_scores_512` | `warm` | `csc-h5ad` | >=10.000 s | 1.00x | 219.0 MB | — | — |
| `transforms.tfidf_spmm_64` | `warm` | `csc-h5ad` | >=10.000 s | 1.00x | 2458.9 MB | — | — |
| `transforms.tfidf_pca_50` | `warm` | `csc-h5ad` | >=10.000 s | 1.00x | 2927.7 MB | — | — |
| `transforms.control_subtract_pert_means` | `warm` | `csc-h5ad` * | 3.545 s | 1.37x | 3054.0 MB | naive_dense=3.3 GB | PASS |
| `transforms.control_subtract_spmm_64` | `warm` | `csc-h5ad` | >=10.000 s | 1.00x | 2458.9 MB | — | — |
| `transforms.control_subtract_batch_hvg` | `warm` | `csc-h5ad` | >=86.455 s | 137.58x | 3008.4 MB | — | PASS |
| `transforms.control_subtract_batch_hvg` | `cold` | `csc-h5ad` | >=112.006 s | 178.25x | 3008.4 MB | amp=0.50x | PASS |
| `transforms.zscore_spmm_64` | `warm` | `csc-h5ad` | >=10.000 s | 1.00x | 2458.9 MB | — | — |
| `transforms.zscore_batch_hvg` | `warm` | `csc-h5ad` | >=86.893 s | 135.51x | 3008.4 MB | scale_hvg=763 MB | PASS |
| `transforms.zscore_batch_hvg` | `cold` | `csc-h5ad` | >=113.112 s | 176.40x | 3008.4 MB | amp=0.50x, scale_hvg=763 MB | PASS |
| `de.wilcoxon_cluster_vs_rest` | `warm` | `csc-h5ad` | 4.030 s | 1.14x | 990.7 MB | — | PASS |
| `de.wilcoxon_pert_vs_control` | `warm` | `csc-h5ad` | 27.857 s | 1.04x | 3706.5 MB | — | PASS |
| `de.wilcoxon_pert_vs_rest` | `warm` | `csc-h5ad` | 28.839 s | 1.08x | 6527.6 MB | — | PASS |
| `curation.shuffle_subset_80pct` | `warm` | `csc-zarr` | 28.536 s | 4.28x | 7221.1 MB | — | PASS |
| `curation.concat_8_shards_union` | `warm` | `csc-zarr` * | 14.564 s | 0.61x | 7429.2 MB | — | PASS |
| `curation.sort_by_condition` | `warm` | `csc-zarr` | 34.458 s | 3.55x | 4815.9 MB | — | PASS |
| `stats.subset_0p1pct_raw` | `warm` | `csc-zarr` | 596.3 ms | 0.40x | 0.0 MB | prop=0.095 | PASS |
| `stats.subset_0p1pct_norm` | `warm` | `csc-zarr` | 541.0 ms | 88.29x | 0.0 MB | prop=12.808 | PASS |
| `stats.subset_cluster_norm` | `warm` | `csc-zarr` | 806.0 ms | 11.64x | 56.3 MB | prop=19.081 | PASS |
| `stats.grouped_all_perturbations` | `warm` | `csc-zarr` | 5.935 s | 0.96x | 3074.1 MB | — | PASS |
| `linalg.spmm_right_all_64` | `warm` | `csc-zarr` | >=10.000 s | 1.00x | 2410.1 MB | R/L=1.00, norm/raw=1.00x | — |
| `linalg.spmm_left_all_64` | `warm` | `csc-zarr` | >=10.000 s | 1.00x | 2410.1 MB | R/L=1.00 | — |
| `linalg.spmm_left_subset_0p1pct` | `warm` | `csc-zarr` | 541.5 ms | 38.59x | 0.0 MB | prop=0.054 | PASS |
| `linalg.spmm_left_subset_cluster` | `warm` | `csc-zarr` | 861.0 ms | 2.05x | 40.1 MB | prop=0.086 | PASS |
| `linalg.pca_hvg_50` | `warm` | `csc-zarr` | >=10.000 s | 1.00x | 2749.3 MB | — | — |
| `linalg.pathway_scores_512` | `warm` | `csc-zarr` | >=10.000 s | 1.00x | 162.6 MB | — | — |
| `transforms.tfidf_spmm_64` | `warm` | `csc-zarr` | >=10.000 s | 1.00x | 2458.9 MB | — | — |
| `transforms.tfidf_pca_50` | `warm` | `csc-zarr` | >=10.000 s | 1.00x | 2769.4 MB | — | — |
| `transforms.control_subtract_pert_means` | `warm` | `csc-zarr` * | 3.528 s | 1.36x | 3191.6 MB | naive_dense=3.3 GB | PASS |
| `transforms.control_subtract_spmm_64` | `warm` | `csc-zarr` | >=10.000 s | 1.00x | 2458.9 MB | — | — |
| `transforms.control_subtract_batch_hvg` | `warm` | `csc-zarr` | >=229.889 s | 365.84x | 3361.3 MB | — | PASS |
| `transforms.control_subtract_batch_hvg` | `cold` | `csc-zarr` | >=276.328 s | 439.75x | 3359.3 MB | amp=0.50x | PASS |
| `transforms.zscore_spmm_64` | `warm` | `csc-zarr` | >=10.000 s | 1.00x | 2458.9 MB | — | — |
| `transforms.zscore_batch_hvg` | `warm` | `csc-zarr` | >=228.574 s | 356.45x | 3359.3 MB | scale_hvg=763 MB | PASS |
| `transforms.zscore_batch_hvg` | `cold` | `csc-zarr` | >=276.555 s | 431.28x | 3359.3 MB | amp=0.50x, scale_hvg=763 MB | PASS |
| `de.wilcoxon_cluster_vs_rest` | `warm` | `csc-zarr` | 4.067 s | 1.15x | 951.3 MB | — | PASS |
| `de.wilcoxon_pert_vs_control` | `warm` | `csc-zarr` | 27.767 s | 1.04x | 3631.8 MB | — | PASS |
| `de.wilcoxon_pert_vs_rest` | `warm` | `csc-zarr` | 28.926 s | 1.09x | 6653.5 MB | — | PASS |
| `curation.shuffle_subset_80pct` | `warm` | `bpcells-cell` | 4.661 s | 0.70x | 0.8 MB | — | PASS |
| `curation.concat_8_shards_union` | `warm` | `bpcells-cell` * | 5.036 s | 0.21x | 2973.1 MB | — | PASS |
| `curation.sort_by_condition` | `warm` | `bpcells-cell` | 5.573 s | 0.57x | 12.8 MB | — | PASS |
| `stats.subset_0p1pct_raw` | `warm` | `bpcells-cell` | 16.7 ms | 0.01x | 0.0 MB | prop=0.017 | PASS |
| `stats.subset_0p1pct_norm` | `warm` | `bpcells-cell` | 18.3 ms | 2.99x | 0.0 MB | prop=0.020 | PASS |
| `stats.subset_cluster_norm` | `warm` | `bpcells-cell` | 167.8 ms | 2.42x | 0.0 MB | prop=0.187 | PASS |
| `stats.grouped_all_perturbations` | `warm` | `bpcells-cell` | >=10.000 s | 1.61x | 1914.2 MB | — | — |
| `linalg.spmm_right_all_64` | `warm` | `bpcells-cell` | 1.812 s | 0.18x | 182.1 MB | R/L=0.77, norm/raw=1.59x | PASS |
| `linalg.spmm_left_all_64` | `warm` | `bpcells-cell` | 2.361 s | 0.24x | 366.6 MB | R/L=0.77 | PASS |
| `linalg.spmm_left_subset_0p1pct` | `warm` | `bpcells-cell` | 31.1 ms | 2.22x | 0.0 MB | prop=0.013 | PASS |
| `linalg.spmm_left_subset_cluster` | `warm` | `bpcells-cell` | 303.5 ms | 0.72x | 0.0 MB | prop=0.129 | PASS |
| `linalg.pca_hvg_50` | `warm` | `bpcells-cell` | >=10.000 s | 1.00x | 530.6 MB | — | — |
| `linalg.pathway_scores_512` | `warm` | `bpcells-cell` | >=10.000 s | 1.00x | 64.4 MB | — | — |
| `transforms.tfidf_spmm_64` | `warm` | `bpcells-cell` | 1.653 s | 0.17x | 144.5 MB | — | PASS |
| `transforms.tfidf_pca_50` | `warm` | `bpcells-cell` | >=10.000 s | 1.00x | 504.3 MB | — | — |
| `transforms.control_subtract_pert_means` | `warm` | `bpcells-cell` | >=10.000 s | 3.86x | 0.0 MB | — | — |
| `transforms.control_subtract_spmm_64` | `warm` | `bpcells-cell` | 2.026 s | 0.20x | 264.5 MB | — | PASS |
| `transforms.control_subtract_batch_hvg` | `warm` | `bpcells-cell` | 3.948 s | 6.28x | 34.1 MB | — | PASS |
| `transforms.control_subtract_batch_hvg` | `cold` | `bpcells-cell` | 6.484 s | 10.32x | 8.0 MB | amp=0.98x | PASS |
| `transforms.zscore_spmm_64` | `warm` | `bpcells-cell` | 2.220 s | 0.22x | 143.5 MB | — | PASS |
| `transforms.zscore_batch_hvg` | `warm` | `bpcells-cell` | 3.867 s | 6.03x | 41.7 MB | — | PASS |
| `transforms.zscore_batch_hvg` | `cold` | `bpcells-cell` | 6.771 s | 10.56x | 8.4 MB | amp=0.98x | PASS |
| `de.wilcoxon_cluster_vs_rest` | `warm` | `bpcells-cell` * | >=409.254 s | 115.81x | 460.7 MB | — | PASS |
| `de.wilcoxon_pert_vs_control` | `warm` | `bpcells-cell` * | >=118410.944 s | 4424.25x | 3349.1 MB | — | PASS |
| `de.wilcoxon_pert_vs_rest` | `warm` | `bpcells-cell` * | >=503.932 s | 18.93x | 2788.9 MB | — | PASS |
| `curation.shuffle_subset_80pct` | `warm` | `bpcells-feature` | 18.240 s | 2.74x | 0.7 MB | — | PASS |
| `curation.concat_8_shards_union` | `warm` | `bpcells-feature` * | 90.508 s | 3.77x | 6070.5 MB | — | PASS |
| `curation.sort_by_condition` | `warm` | `bpcells-feature` | 22.222 s | 2.29x | 1024.0 MB | — | PASS |
| `stats.subset_0p1pct_raw` | `warm` | `bpcells-feature` | 319.0 ms | 0.21x | 79.2 MB | prop=0.326 | PASS |
| `stats.subset_0p1pct_norm` | `warm` | `bpcells-feature` | 407.6 ms | 66.52x | 1.8 MB | prop=0.239 | PASS |
| `stats.subset_cluster_norm` | `warm` | `bpcells-feature` | 442.3 ms | 6.39x | 1.8 MB | prop=0.260 | PASS |
| `stats.grouped_all_perturbations` | `warm` | `bpcells-feature` | >=10.000 s | 1.61x | 1967.7 MB | — | — |
| `linalg.spmm_right_all_64` | `warm` | `bpcells-feature` | 5.644 s | 0.56x | 1133.9 MB | R/L=2.67, norm/raw=1.09x | PASS |
| `linalg.spmm_left_all_64` | `warm` | `bpcells-feature` | 2.111 s | 0.21x | 252.3 MB | R/L=2.67 | PASS |
| `linalg.spmm_left_subset_0p1pct` | `warm` | `bpcells-feature` | 429.1 ms | 30.58x | 2.6 MB | prop=0.203 | PASS |
| `linalg.spmm_left_subset_cluster` | `warm` | `bpcells-feature` | 471.6 ms | 1.13x | 6.7 MB | prop=0.223 | PASS |
| `linalg.pca_hvg_50` | `warm` | `bpcells-feature` | >=10.000 s | 1.00x | 3017.6 MB | — | — |
| `linalg.pathway_scores_512` | `warm` | `bpcells-feature` | >=10.000 s | 1.00x | 64.4 MB | — | — |
| `transforms.tfidf_spmm_64` | `warm` | `bpcells-feature` | 5.483 s | 0.55x | 1058.0 MB | — | PASS |
| `transforms.tfidf_pca_50` | `warm` | `bpcells-feature` | >=10.000 s | 1.00x | 3018.1 MB | — | — |
| `transforms.control_subtract_pert_means` | `warm` | `bpcells-feature` | >=10.000 s | 3.86x | 0.0 MB | — | — |
| `transforms.control_subtract_spmm_64` | `warm` | `bpcells-feature` | 5.803 s | 0.58x | 1182.3 MB | — | PASS |
| `transforms.control_subtract_batch_hvg` | `warm` | `bpcells-feature` | >=19.687 s | 31.33x | 172.8 MB | — | PASS |
| `transforms.control_subtract_batch_hvg` | `cold` | `bpcells-feature` | >=20.775 s | 33.06x | 101.1 MB | amp=0.75x | PASS |
| `transforms.zscore_spmm_64` | `warm` | `bpcells-feature` | 5.595 s | 0.56x | 1164.5 MB | — | PASS |
| `transforms.zscore_batch_hvg` | `warm` | `bpcells-feature` | >=19.774 s | 30.84x | 113.2 MB | — | PASS |
| `transforms.zscore_batch_hvg` | `cold` | `bpcells-feature` | >=20.712 s | 32.30x | 103.4 MB | amp=0.75x | PASS |
| `de.wilcoxon_cluster_vs_rest` | `warm` | `bpcells-feature` * | >=353.888 s | 100.14x | 548.8 MB | — | PASS |
| `de.wilcoxon_pert_vs_control` | `warm` | `bpcells-feature` * | >=116349.199 s | 4347.22x | 3038.3 MB | — | PASS |
| `de.wilcoxon_pert_vs_rest` | `warm` | `bpcells-feature` * | >=455.039 s | 17.09x | 4037.4 MB | — | PASS |
| `curation.shuffle_subset_80pct` | `warm` | `bpcells-cell-h5` | 45.608 s | 6.84x | 0.5 MB | — | PASS |
| `curation.concat_8_shards_union` | `warm` | `bpcells-cell-h5` * | 6.759 s | 0.28x | 2971.4 MB | — | PASS |
| `curation.sort_by_condition` | `warm` | `bpcells-cell-h5` | 55.719 s | 5.74x | 66.2 MB | — | PASS |
| `stats.subset_0p1pct_raw` | `warm` | `bpcells-cell-h5` | 70.9 ms | 0.05x | 6.1 MB | prop=0.017 | PASS |
| `stats.subset_0p1pct_norm` | `warm` | `bpcells-cell-h5` | 70.6 ms | 11.52x | 0.0 MB | prop=0.031 | PASS |
| `stats.subset_cluster_norm` | `warm` | `bpcells-cell-h5` | 807.5 ms | 11.66x | 18.9 MB | prop=0.351 | PASS |
| `stats.grouped_all_perturbations` | `warm` | `bpcells-cell-h5` | >=10.000 s | 1.61x | 1940.5 MB | — | — |
| `linalg.spmm_right_all_64` | `warm` | `bpcells-cell-h5` | 2.811 s | 0.28x | 264.1 MB | R/L=0.98, norm/raw=0.28x | PASS |
| `linalg.spmm_left_all_64` | `warm` | `bpcells-cell-h5` | 2.878 s | 0.29x | 395.3 MB | R/L=0.98 | PASS |
| `linalg.spmm_left_subset_0p1pct` | `warm` | `bpcells-cell-h5` | 93.9 ms | 6.70x | 0.0 MB | prop=0.033 | PASS |
| `linalg.spmm_left_subset_cluster` | `warm` | `bpcells-cell-h5` | 995.3 ms | 2.38x | 8.1 MB | prop=0.346 | PASS |
| `linalg.pca_hvg_50` | `warm` | `bpcells-cell-h5` | >=10.000 s | 1.00x | 609.0 MB | — | — |
| `linalg.pathway_scores_512` | `warm` | `bpcells-cell-h5` | >=10.000 s | 1.00x | 32.2 MB | — | — |
| `transforms.tfidf_spmm_64` | `warm` | `bpcells-cell-h5` | >=10.000 s | 1.00x | 7980.0 MB | — | — |
| `transforms.tfidf_pca_50` | `warm` | `bpcells-cell-h5` | >=10.000 s | 1.00x | 7975.4 MB | — | — |
| `transforms.control_subtract_pert_means` | `warm` | `bpcells-cell-h5` | >=10.000 s | 3.86x | 7979.5 MB | — | — |
| `transforms.control_subtract_spmm_64` | `warm` | `bpcells-cell-h5` | >=10.000 s | 1.00x | 7972.7 MB | — | — |
| `transforms.control_subtract_batch_hvg` | `warm` | `bpcells-cell-h5` | >=12.197 s | 19.41x | 10996.0 MB | — | PASS |
| `transforms.control_subtract_batch_hvg` | `cold` | `bpcells-cell-h5` | >=15.474 s | 24.63x | 74.2 MB | amp=0.99x | PASS |
| `transforms.zscore_spmm_64` | `warm` | `bpcells-cell-h5` | 3.389 s | 0.34x | 216.0 MB | — | PASS |
| `transforms.zscore_batch_hvg` | `warm` | `bpcells-cell-h5` | >=11.234 s | 17.52x | 74.1 MB | — | PASS |
| `transforms.zscore_batch_hvg` | `cold` | `bpcells-cell-h5` | >=15.727 s | 24.53x | 24.1 MB | amp=0.99x | PASS |
| `de.wilcoxon_cluster_vs_rest` | `warm` | `bpcells-cell-h5` * | >=422.232 s | 119.48x | 485.3 MB | — | PASS |
| `de.wilcoxon_pert_vs_control` | `warm` | `bpcells-cell-h5` * | >=114660.857 s | 4284.14x | 3305.7 MB | — | PASS |
| `de.wilcoxon_pert_vs_rest` | `warm` | `bpcells-cell-h5` * | >=595.725 s | 22.38x | 2844.5 MB | — | PASS |
| `curation.shuffle_subset_80pct` | `warm` | `bpcells-feature-h5` | 21.817 s | 3.27x | 0.2 MB | — | PASS |
| `curation.concat_8_shards_union` | `warm` | `bpcells-feature-h5` * | 90.994 s | 3.79x | 5911.2 MB | — | PASS |
| `curation.sort_by_condition` | `warm` | `bpcells-feature-h5` | 26.535 s | 2.73x | 1024.0 MB | — | PASS |
| `stats.subset_0p1pct_raw` | `warm` | `bpcells-feature-h5` | 1.494 s | 1.00x | 133.8 MB | prop=0.458 | PASS |
| `stats.subset_0p1pct_norm` | `warm` | `bpcells-feature-h5` | 1.592 s | 259.85x | 3.2 MB | prop=0.690 | PASS |
| `stats.subset_cluster_norm` | `warm` | `bpcells-feature-h5` | 1.573 s | 22.72x | 2.5 MB | prop=0.681 | PASS |
| `stats.grouped_all_perturbations` | `warm` | `bpcells-feature-h5` | >=10.000 s | 1.61x | 1956.3 MB | — | — |
| `linalg.spmm_right_all_64` | `warm` | `bpcells-feature-h5` | 5.634 s | 0.56x | 1090.2 MB | R/L=2.27, norm/raw=1.08x | PASS |
| `linalg.spmm_left_all_64` | `warm` | `bpcells-feature-h5` | 2.482 s | 0.25x | 172.1 MB | R/L=2.27 | PASS |
| `linalg.spmm_left_subset_0p1pct` | `warm` | `bpcells-feature-h5` | 1.596 s | 113.75x | 0.3 MB | prop=0.643 | PASS |
| `linalg.spmm_left_subset_cluster` | `warm` | `bpcells-feature-h5` | 1.722 s | 4.11x | 0.0 MB | prop=0.694 | PASS |
| `linalg.pca_hvg_50` | `warm` | `bpcells-feature-h5` | >=10.000 s | 1.00x | 3033.6 MB | — | — |
| `linalg.pathway_scores_512` | `warm` | `bpcells-feature-h5` | >=10.000 s | 1.00x | 64.4 MB | — | — |
| `transforms.tfidf_spmm_64` | `warm` | `bpcells-feature-h5` | 5.539 s | 0.55x | 1071.7 MB | — | PASS |
| `transforms.tfidf_pca_50` | `warm` | `bpcells-feature-h5` | >=10.000 s | 1.00x | 3037.6 MB | — | — |
| `transforms.control_subtract_pert_means` | `warm` | `bpcells-feature-h5` | >=10.000 s | 3.86x | 0.0 MB | — | — |
| `transforms.control_subtract_spmm_64` | `warm` | `bpcells-feature-h5` | 5.779 s | 0.58x | 1215.1 MB | — | PASS |
| `transforms.control_subtract_batch_hvg` | `warm` | `bpcells-feature-h5` | >=51.646 s | 82.19x | 146.5 MB | — | PASS |
| `transforms.control_subtract_batch_hvg` | `cold` | `bpcells-feature-h5` | >=59.713 s | 95.03x | 75.3 MB | amp=0.90x | PASS |
| `transforms.zscore_spmm_64` | `warm` | `bpcells-feature-h5` | 5.580 s | 0.56x | 1166.4 MB | — | PASS |
| `transforms.zscore_batch_hvg` | `warm` | `bpcells-feature-h5` | >=51.694 s | 80.61x | 73.3 MB | — | PASS |
| `transforms.zscore_batch_hvg` | `cold` | `bpcells-feature-h5` | >=61.868 s | 96.48x | 47.8 MB | amp=0.90x | PASS |
| `de.wilcoxon_cluster_vs_rest` | `warm` | `bpcells-feature-h5` * | >=350.123 s | 99.08x | 504.6 MB | — | PASS |
| `de.wilcoxon_pert_vs_control` | `warm` | `bpcells-feature-h5` * | >=115713.927 s | 4323.48x | 3425.9 MB | — | PASS |
| `de.wilcoxon_pert_vs_rest` | `warm` | `bpcells-feature-h5` * | >=448.591 s | 16.85x | 2802.1 MB | — | PASS |

### 2.5 Tier C — Guardrails (`storage.materialize_normalized`, `transforms.raw_spmm_64`, `stats.*`, `feature_read.*`)

| Operation | Mode | System | Median Time | vs `csr-mem` | Peak Working RAM | Key Diagnostic / Guardrail | Verified |
|---|---:|---|---:|---:|---:|---|:---:|
| `storage.materialize_normalized` | `warm` | `csr-mem` | 11.350 s | 1.00x | 5359.1 MB | eager_float32_copy | PASS |
| `subset.all_obs_norm_hvg` | `warm` | `csr-mem` | 1.929 s | 1.00x | 0.0 MB | — | PASS |
| `stats.full_qc_raw` | `warm` | `csr-mem` | 7.566 s | 1.00x | 3612.6 MB | — | PASS |
| `stats.full_mean_var_norm` | `warm` | `csr-mem` | 1.003 s | 1.00x | 0.0 MB | — | PASS |
| `stats.grouped_clusters` | `warm` | `csr-mem` | 2.132 s | 1.00x | 3002.6 MB | — | PASS |
| `stats.grouped_markers_64` | `warm` | `csr-mem` | 777.9 ms | 1.00x | 50.8 MB | — | PASS |
| `linalg.spmm_left_hvg_64` | `warm` | `csr-mem` | 4.063 s | 1.00x | 1248.4 MB | — | PASS |
| `transforms.raw_spmm_64` | `warm` | `csr-mem` | >=10.000 s | 1.00x | 11041.7 MB | norm/raw=1.00x | — |
| `feature_read.single_high` | `warm` | `csr-mem` | 580.8 ms | 1.00x | 0.0 MB | — | PASS |
| `feature_read.single_med` | `warm` | `csr-mem` | 574.6 ms | 1.00x | 0.0 MB | — | PASS |
| `feature_read.single_low` | `warm` | `csr-mem` | 575.6 ms | 1.00x | 0.0 MB | — | PASS |
| `feature_read.markers_64_dense_norm` | `warm` | `csr-mem` | 755.5 ms | 1.00x | 0.0 MB | — | PASS |
| `feature_read.markers_64_sparse_raw` | `warm` | `csr-mem` | 817.3 ms | 1.00x | 0.0 MB | — | PASS |
| `storage.materialize_normalized` | `warm` | `cscm-h5ad` | 0.00 ms | 0.00x | 0.0 MB | lazy_on_the_fly | PASS |
| `subset.all_obs_norm_hvg` | `warm` | `cscm-h5ad` | 502.5 ms | 0.26x | 0.0 MB | — | PASS |
| `subset.all_obs_norm_hvg` | `cold` | `cscm-h5ad` | 897.2 ms | 0.47x | 165.8 MB | amp=1.00x | PASS |
| `stats.full_qc_raw` | `warm` | `cscm-h5ad` | 417.3 ms | 0.06x | 0.0 MB | — | PASS |
| `stats.full_qc_raw` | `cold` | `cscm-h5ad` | 839.9 ms | 0.11x | 164.5 MB | amp=1.00x | PASS |
| `stats.full_mean_var_norm` | `warm` | `cscm-h5ad` | 140.9 ms | 0.14x | 0.0 MB | — | PASS |
| `stats.grouped_clusters` | `warm` | `cscm-h5ad` | 187.3 ms | 0.09x | 0.0 MB | — | PASS |
| `stats.grouped_markers_64` | `warm` | `cscm-h5ad` | 157.4 ms | 0.20x | 0.0 MB | — | PASS |
| `linalg.spmm_left_hvg_64` | `warm` | `cscm-h5ad` | 349.9 ms | 0.09x | 0.0 MB | — | PASS |
| `transforms.raw_spmm_64` | `warm` | `cscm-h5ad` | 298.7 ms | 0.03x | 0.0 MB | norm/raw=1.04x | PASS |
| `feature_read.single_high` | `warm` | `cscm-h5ad` | 57.5 ms | 0.10x | 0.0 MB | — | PASS |
| `feature_read.single_high` | `cold` | `cscm-h5ad` | 458.9 ms | 0.79x | 166.6 MB | amp=1.00x | PASS |
| `feature_read.single_med` | `warm` | `cscm-h5ad` | 57.5 ms | 0.10x | 0.0 MB | — | PASS |
| `feature_read.single_med` | `cold` | `cscm-h5ad` | 456.5 ms | 0.79x | 166.6 MB | amp=1.00x | PASS |
| `feature_read.single_low` | `warm` | `cscm-h5ad` | 57.3 ms | 0.10x | 0.0 MB | — | PASS |
| `feature_read.single_low` | `cold` | `cscm-h5ad` | 458.7 ms | 0.80x | 166.6 MB | amp=1.00x | PASS |
| `feature_read.markers_64_dense_norm` | `warm` | `cscm-h5ad` | 121.6 ms | 0.16x | 0.0 MB | — | PASS |
| `feature_read.markers_64_dense_norm` | `cold` | `cscm-h5ad` | 524.0 ms | 0.69x | 142.6 MB | amp=1.00x | PASS |
| `feature_read.markers_64_sparse_raw` | `warm` | `cscm-h5ad` | 172.9 ms | 0.21x | 0.0 MB | — | PASS |
| `feature_read.markers_64_sparse_raw` | `cold` | `cscm-h5ad` | 573.6 ms | 0.70x | 147.3 MB | amp=1.00x | PASS |
| `storage.materialize_normalized` | `warm` | `cscm-zarr` | 0.00 ms | 0.00x | 0.0 MB | lazy_on_the_fly | PASS |
| `subset.all_obs_norm_hvg` | `warm` | `cscm-zarr` | 505.4 ms | 0.26x | 0.0 MB | — | PASS |
| `subset.all_obs_norm_hvg` | `cold` | `cscm-zarr` | 878.3 ms | 0.46x | 165.9 MB | amp=1.01x | PASS |
| `stats.full_qc_raw` | `warm` | `cscm-zarr` | 424.2 ms | 0.06x | 0.0 MB | — | PASS |
| `stats.full_qc_raw` | `cold` | `cscm-zarr` | 812.4 ms | 0.11x | 164.8 MB | amp=1.01x | PASS |
| `stats.full_mean_var_norm` | `warm` | `cscm-zarr` | 142.0 ms | 0.14x | 0.0 MB | — | PASS |
| `stats.grouped_clusters` | `warm` | `cscm-zarr` | 189.0 ms | 0.09x | 0.0 MB | — | PASS |
| `stats.grouped_markers_64` | `warm` | `cscm-zarr` | 154.6 ms | 0.20x | 0.0 MB | — | PASS |
| `linalg.spmm_left_hvg_64` | `warm` | `cscm-zarr` | 348.0 ms | 0.09x | 0.0 MB | — | PASS |
| `transforms.raw_spmm_64` | `warm` | `cscm-zarr` | 297.8 ms | 0.03x | 0.0 MB | norm/raw=1.06x | PASS |
| `feature_read.single_high` | `warm` | `cscm-zarr` | 57.9 ms | 0.10x | 0.0 MB | — | PASS |
| `feature_read.single_high` | `cold` | `cscm-zarr` | 436.7 ms | 0.75x | 166.7 MB | amp=1.01x | PASS |
| `feature_read.single_med` | `warm` | `cscm-zarr` | 58.0 ms | 0.10x | 0.0 MB | — | PASS |
| `feature_read.single_med` | `cold` | `cscm-zarr` | 442.1 ms | 0.77x | 166.8 MB | amp=1.01x | PASS |
| `feature_read.single_low` | `warm` | `cscm-zarr` | 57.6 ms | 0.10x | 0.0 MB | — | PASS |
| `feature_read.single_low` | `cold` | `cscm-zarr` | 440.1 ms | 0.76x | 166.6 MB | amp=1.01x | PASS |
| `feature_read.markers_64_dense_norm` | `warm` | `cscm-zarr` | 121.9 ms | 0.16x | 0.0 MB | — | PASS |
| `feature_read.markers_64_dense_norm` | `cold` | `cscm-zarr` | 515.6 ms | 0.68x | 142.6 MB | amp=1.01x | PASS |
| `feature_read.markers_64_sparse_raw` | `warm` | `cscm-zarr` | 172.3 ms | 0.21x | 0.0 MB | — | PASS |
| `feature_read.markers_64_sparse_raw` | `cold` | `cscm-zarr` | 558.7 ms | 0.68x | 147.3 MB | amp=1.01x | PASS |
| `storage.materialize_normalized` | `warm` | `csr-gather` | 11.316 s | 1.00x | 5362.1 MB | eager_float32_copy | PASS |
| `subset.all_obs_norm_hvg` | `warm` | `csr-gather` | 126.9 ms | 0.07x | 0.0 MB | — | PASS |
| `storage.materialize_normalized` | `warm` | `csr-h5ad` | 12.519 s | 1.10x | 5362.9 MB | eager_float32_copy | PASS |
| `subset.all_obs_norm_hvg` | `warm` | `csr-h5ad` | 2.505 s | 1.30x | 2408.9 MB | — | PASS |
| `subset.all_obs_norm_hvg` | `cold` | `csr-h5ad` | 5.521 s | 2.86x | 2429.2 MB | amp=0.50x | PASS |
| `stats.full_qc_raw` | `warm` | `csr-h5ad` | 7.391 s | 0.98x | 3612.6 MB | — | PASS |
| `stats.full_qc_raw` | `cold` | `csr-h5ad` | >=10.000 s | 1.32x | 6026.2 MB | — | — |
| `stats.full_mean_var_norm` | `warm` | `csr-h5ad` | 1.051 s | 1.05x | 0.4 MB | — | PASS |
| `stats.grouped_clusters` | `warm` | `csr-h5ad` | 2.208 s | 1.04x | 3004.9 MB | — | PASS |
| `stats.grouped_markers_64` | `warm` | `csr-h5ad` | 764.5 ms | 0.98x | 1.9 MB | — | PASS |
| `linalg.spmm_left_hvg_64` | `warm` | `csr-h5ad` | 4.006 s | 0.99x | 1248.4 MB | — | PASS |
| `transforms.raw_spmm_64` | `warm` | `csr-h5ad` | >=10.000 s | 1.00x | 8024.5 MB | norm/raw=1.00x | — |
| `feature_read.single_high` | `warm` | `csr-h5ad` | 1.595 s | 2.75x | 2409.7 MB | — | PASS |
| `feature_read.single_high` | `cold` | `csr-h5ad` | 4.044 s | 6.96x | 2409.7 MB | amp=0.50x | PASS |
| `feature_read.single_med` | `warm` | `csr-h5ad` | 1.590 s | 2.77x | 2409.7 MB | — | PASS |
| `feature_read.single_med` | `cold` | `csr-h5ad` | 4.039 s | 7.03x | 2409.7 MB | amp=0.50x | PASS |
| `feature_read.single_low` | `warm` | `csr-h5ad` | 1.595 s | 2.77x | 2409.7 MB | — | PASS |
| `feature_read.single_low` | `cold` | `csr-h5ad` | 4.041 s | 7.02x | 2409.7 MB | amp=0.50x | PASS |
| `feature_read.markers_64_dense_norm` | `warm` | `csr-h5ad` | 1.764 s | 2.33x | 2385.8 MB | — | PASS |
| `feature_read.markers_64_dense_norm` | `cold` | `csr-h5ad` | 4.218 s | 5.58x | 2385.7 MB | amp=0.50x | PASS |
| `feature_read.markers_64_sparse_raw` | `warm` | `csr-h5ad` | 3.050 s | 3.73x | 2390.3 MB | — | PASS |
| `feature_read.markers_64_sparse_raw` | `cold` | `csr-h5ad` | 4.283 s | 5.24x | 2390.3 MB | amp=0.50x | PASS |
| `storage.materialize_normalized` | `warm` | `csr-zarr` | 14.876 s | 1.31x | 6077.2 MB | eager_float32_copy | PASS |
| `subset.all_obs_norm_hvg` | `warm` | `csr-zarr` | 3.323 s | 1.72x | 2888.9 MB | — | PASS |
| `subset.all_obs_norm_hvg` | `cold` | `csr-zarr` | 6.853 s | 3.55x | 2884.5 MB | amp=0.50x | PASS |
| `stats.full_qc_raw` | `warm` | `csr-zarr` | 6.442 s | 0.85x | 3612.6 MB | — | PASS |
| `stats.full_qc_raw` | `cold` | `csr-zarr` | >=10.000 s | 1.32x | 6151.6 MB | — | — |
| `stats.full_mean_var_norm` | `warm` | `csr-zarr` | 104.8 ms | 0.10x | 0.0 MB | — | PASS |
| `stats.grouped_clusters` | `warm` | `csr-zarr` | 2.201 s | 1.03x | 3000.5 MB | — | PASS |
| `stats.grouped_markers_64` | `warm` | `csr-zarr` | 760.8 ms | 0.98x | 2.3 MB | — | PASS |
| `linalg.spmm_left_hvg_64` | `warm` | `csr-zarr` | 4.011 s | 0.99x | 1248.4 MB | — | PASS |
| `transforms.raw_spmm_64` | `warm` | `csr-zarr` | >=10.000 s | 1.00x | 2458.9 MB | norm/raw=1.00x | — |
| `feature_read.single_high` | `warm` | `csr-zarr` | 3.430 s | 5.91x | 3362.9 MB | — | PASS |
| `feature_read.single_high` | `cold` | `csr-zarr` | 5.631 s | 9.70x | 3358.9 MB | amp=0.50x | PASS |
| `feature_read.single_med` | `warm` | `csr-zarr` | 3.400 s | 5.92x | 3360.9 MB | — | PASS |
| `feature_read.single_med` | `cold` | `csr-zarr` | 5.629 s | 9.80x | 3358.9 MB | amp=0.50x | PASS |
| `feature_read.single_low` | `warm` | `csr-zarr` | 3.390 s | 5.89x | 3362.9 MB | — | PASS |
| `feature_read.single_low` | `cold` | `csr-zarr` | 5.636 s | 9.79x | 3358.9 MB | amp=0.50x | PASS |
| `feature_read.markers_64_dense_norm` | `warm` | `csr-zarr` | 3.570 s | 4.72x | 3336.9 MB | — | PASS |
| `feature_read.markers_64_dense_norm` | `cold` | `csr-zarr` | 5.797 s | 7.67x | 3334.9 MB | amp=0.50x | PASS |
| `feature_read.markers_64_sparse_raw` | `warm` | `csr-zarr` | 4.739 s | 5.80x | 3341.5 MB | — | PASS |
| `feature_read.markers_64_sparse_raw` | `cold` | `csr-zarr` | 5.878 s | 7.19x | 3339.5 MB | amp=0.50x | PASS |
| `storage.materialize_normalized` | `warm` | `csc-mem` | 12.478 s | 1.10x | 4995.8 MB | eager_float32_copy | PASS |
| `subset.all_obs_norm_hvg` | `warm` | `csc-mem` | 1.750 s | 0.91x | 599.1 MB | — | PASS |
| `stats.full_qc_raw` | `warm` | `csc-mem` | 6.780 s | 0.90x | 3612.6 MB | — | PASS |
| `stats.full_mean_var_norm` | `warm` | `csc-mem` | 513.1 ms | 0.51x | 0.0 MB | — | PASS |
| `stats.grouped_clusters` | `warm` | `csc-mem` | 2.145 s | 1.01x | 3000.5 MB | — | PASS |
| `stats.grouped_markers_64` | `warm` | `csc-mem` | 94.6 ms | 0.12x | 2.3 MB | — | PASS |
| `linalg.spmm_left_hvg_64` | `warm` | `csc-mem` | 5.212 s | 1.28x | 1248.4 MB | — | PASS |
| `transforms.raw_spmm_64` | `warm` | `csc-mem` | >=10.000 s | 1.00x | 2458.9 MB | norm/raw=1.00x | — |
| `feature_read.single_high` | `warm` | `csc-mem` | 54.6 ms | 0.09x | 0.0 MB | — | PASS |
| `feature_read.single_med` | `warm` | `csc-mem` | 54.1 ms | 0.09x | 0.0 MB | — | PASS |
| `feature_read.single_low` | `warm` | `csc-mem` | 54.4 ms | 0.09x | 0.0 MB | — | PASS |
| `feature_read.markers_64_dense_norm` | `warm` | `csc-mem` | 66.0 ms | 0.09x | 0.0 MB | — | PASS |
| `feature_read.markers_64_sparse_raw` | `warm` | `csc-mem` | 60.7 ms | 0.07x | 0.0 MB | — | PASS |
| `storage.materialize_normalized` | `warm` | `csc-h5ad` | 13.835 s | 1.22x | 4999.8 MB | eager_float32_copy | PASS |
| `subset.all_obs_norm_hvg` | `warm` | `csc-h5ad` | 2.298 s | 1.19x | 3009.2 MB | — | PASS |
| `subset.all_obs_norm_hvg` | `cold` | `csc-h5ad` | 5.311 s | 2.75x | 3009.2 MB | amp=0.50x | PASS |
| `stats.full_qc_raw` | `warm` | `csc-h5ad` | 6.298 s | 0.83x | 3612.6 MB | — | PASS |
| `stats.full_qc_raw` | `cold` | `csc-h5ad` | >=10.000 s | 1.32x | 6025.2 MB | — | — |
| `stats.full_mean_var_norm` | `warm` | `csc-h5ad` | 53.4 ms | 0.05x | 0.0 MB | — | PASS |
| `stats.grouped_clusters` | `warm` | `csc-h5ad` | 2.231 s | 1.05x | 3000.5 MB | — | PASS |
| `stats.grouped_markers_64` | `warm` | `csc-h5ad` | 94.4 ms | 0.12x | 0.0 MB | — | PASS |
| `linalg.spmm_left_hvg_64` | `warm` | `csc-h5ad` | 5.317 s | 1.31x | 1248.4 MB | — | PASS |
| `transforms.raw_spmm_64` | `warm` | `csc-h5ad` | >=10.000 s | 1.00x | 2458.9 MB | norm/raw=1.00x | — |
| `feature_read.single_high` | `warm` | `csc-h5ad` | 57.1 ms | 0.10x | 0.0 MB | — | PASS |
| `feature_read.single_high` | `cold` | `csc-h5ad` | 60.9 ms | 0.10x | 0.0 MB | amp=0.00x | PASS |
| `feature_read.single_med` | `warm` | `csc-h5ad` | 56.6 ms | 0.10x | 0.0 MB | — | PASS |
| `feature_read.single_med` | `cold` | `csc-h5ad` | 59.3 ms | 0.10x | 0.0 MB | amp=0.00x | PASS |
| `feature_read.single_low` | `warm` | `csc-h5ad` | 56.1 ms | 0.10x | 0.0 MB | — | PASS |
| `feature_read.single_low` | `cold` | `csc-h5ad` | 59.5 ms | 0.10x | 0.0 MB | amp=0.00x | PASS |
| `feature_read.markers_64_dense_norm` | `warm` | `csc-h5ad` | 139.4 ms | 0.18x | 0.0 MB | — | PASS |
| `feature_read.markers_64_dense_norm` | `cold` | `csc-h5ad` | 187.5 ms | 0.25x | 0.0 MB | amp=0.01x | PASS |
| `feature_read.markers_64_sparse_raw` | `warm` | `csc-h5ad` | 139.1 ms | 0.17x | 0.0 MB | — | PASS |
| `feature_read.markers_64_sparse_raw` | `cold` | `csc-h5ad` | 194.1 ms | 0.24x | 0.0 MB | amp=0.01x | PASS |
| `storage.materialize_normalized` | `warm` | `csc-zarr` | 16.213 s | 1.43x | 5963.0 MB | eager_float32_copy | PASS |
| `subset.all_obs_norm_hvg` | `warm` | `csc-zarr` | 3.099 s | 1.61x | 3136.3 MB | — | PASS |
| `subset.all_obs_norm_hvg` | `cold` | `csc-zarr` | 6.656 s | 3.45x | 3009.2 MB | amp=0.50x | PASS |
| `stats.full_qc_raw` | `warm` | `csc-zarr` | 6.300 s | 0.83x | 3612.6 MB | — | PASS |
| `stats.full_qc_raw` | `cold` | `csc-zarr` | >=10.000 s | 1.32x | 6025.2 MB | — | — |
| `stats.full_mean_var_norm` | `warm` | `csc-zarr` | 42.2 ms | 0.04x | 0.0 MB | — | PASS |
| `stats.grouped_clusters` | `warm` | `csc-zarr` | 2.241 s | 1.05x | 3000.5 MB | — | PASS |
| `stats.grouped_markers_64` | `warm` | `csc-zarr` | 95.5 ms | 0.12x | 0.0 MB | — | PASS |
| `linalg.spmm_left_hvg_64` | `warm` | `csc-zarr` | 5.281 s | 1.30x | 1248.4 MB | — | PASS |
| `transforms.raw_spmm_64` | `warm` | `csc-zarr` | >=10.000 s | 1.00x | 2458.9 MB | norm/raw=1.00x | — |
| `feature_read.single_high` | `warm` | `csc-zarr` | 13.0 ms | 0.02x | 0.0 MB | — | PASS |
| `feature_read.single_high` | `cold` | `csc-zarr` | 19.1 ms | 0.03x | 0.0 MB | amp=0.00x | PASS |
| `feature_read.single_med` | `warm` | `csc-zarr` | 11.7 ms | 0.02x | 0.0 MB | — | PASS |
| `feature_read.single_med` | `cold` | `csc-zarr` | 15.6 ms | 0.03x | 0.0 MB | amp=0.00x | PASS |
| `feature_read.single_low` | `warm` | `csc-zarr` | 9.75 ms | 0.02x | 0.0 MB | — | PASS |
| `feature_read.single_low` | `cold` | `csc-zarr` | 16.6 ms | 0.03x | 0.0 MB | amp=0.00x | PASS |
| `feature_read.markers_64_dense_norm` | `warm` | `csc-zarr` | 172.4 ms | 0.23x | 24.4 MB | — | PASS |
| `feature_read.markers_64_dense_norm` | `cold` | `csc-zarr` | 200.3 ms | 0.27x | 0.0 MB | amp=0.02x | PASS |
| `feature_read.markers_64_sparse_raw` | `warm` | `csc-zarr` | 166.4 ms | 0.20x | 0.0 MB | — | PASS |
| `feature_read.markers_64_sparse_raw` | `cold` | `csc-zarr` | 201.1 ms | 0.25x | 0.0 MB | amp=0.02x | PASS |
| `storage.materialize_normalized` | `warm` | `bpcells-cell` | 0.00 ms | 0.00x | 0.0 MB | lazy_on_the_fly | PASS |
| `subset.all_obs_norm_hvg` | `warm` | `bpcells-cell` | >=10.000 s | 5.19x | 2816.0 MB | — | — |
| `subset.all_obs_norm_hvg` | `cold` | `bpcells-cell` | >=10.000 s | 5.19x | 2720.8 MB | — | — |
| `stats.full_qc_raw` | `warm` | `bpcells-cell` | 969.0 ms | 0.13x | 18.3 MB | — | PASS |
| `stats.full_qc_raw` | `cold` | `bpcells-cell` | 1.292 s | 0.17x | 12.8 MB | amp=1.00x | PASS |
| `stats.full_mean_var_norm` | `warm` | `bpcells-cell` | 897.4 ms | 0.89x | 21.2 MB | — | PASS |
| `stats.grouped_clusters` | `warm` | `bpcells-cell` | 8.261 s | 3.88x | 18.5 MB | — | PASS |
| `stats.grouped_markers_64` | `warm` | `bpcells-cell` | 1.534 s | 1.97x | 40.2 MB | — | PASS |
| `linalg.spmm_left_hvg_64` | `warm` | `bpcells-cell` | 835.2 ms | 0.21x | 145.5 MB | — | PASS |
| `transforms.raw_spmm_64` | `warm` | `bpcells-cell` | 1.139 s | 0.11x | 195.8 MB | norm/raw=1.59x | PASS |
| `feature_read.single_high` | `warm` | `bpcells-cell` | 990.5 ms | 1.71x | 0.0 MB | — | PASS |
| `feature_read.single_high` | `cold` | `bpcells-cell` | 1.062 s | 1.83x | 0.0 MB | amp=1.00x | PASS |
| `feature_read.single_med` | `warm` | `bpcells-cell` | 955.5 ms | 1.66x | 0.0 MB | — | PASS |
| `feature_read.single_med` | `cold` | `bpcells-cell` | 1.095 s | 1.91x | 0.0 MB | amp=1.00x | PASS |
| `feature_read.single_low` | `warm` | `bpcells-cell` | 958.5 ms | 1.67x | 0.0 MB | — | PASS |
| `feature_read.single_low` | `cold` | `bpcells-cell` | 1.097 s | 1.91x | 0.0 MB | amp=1.00x | PASS |
| `feature_read.markers_64_dense_norm` | `warm` | `bpcells-cell` | 1.536 s | 2.03x | 76.9 MB | — | PASS |
| `feature_read.markers_64_dense_norm` | `cold` | `bpcells-cell` | 1.620 s | 2.14x | 73.3 MB | amp=1.00x | PASS |
| `feature_read.markers_64_sparse_raw` | `warm` | `bpcells-cell` | 1.164 s | 1.42x | 0.0 MB | — | PASS |
| `feature_read.markers_64_sparse_raw` | `cold` | `bpcells-cell` | 1.304 s | 1.60x | 0.0 MB | amp=1.00x | PASS |
| `storage.materialize_normalized` | `warm` | `bpcells-feature` | 0.00 ms | 0.00x | 0.0 MB | lazy_on_the_fly | PASS |
| `subset.all_obs_norm_hvg` | `warm` | `bpcells-feature` | >=10.000 s | 5.19x | 3054.9 MB | — | — |
| `subset.all_obs_norm_hvg` | `cold` | `bpcells-feature` | >=10.000 s | 5.19x | 3001.4 MB | — | — |
| `stats.full_qc_raw` | `warm` | `bpcells-feature` | 979.8 ms | 0.13x | 192.9 MB | — | PASS |
| `stats.full_qc_raw` | `cold` | `bpcells-feature` | 1.124 s | 0.15x | 162.3 MB | amp=1.00x | PASS |
| `stats.full_mean_var_norm` | `warm` | `bpcells-feature` | 1.703 s | 1.70x | 165.8 MB | — | PASS |
| `stats.grouped_clusters` | `warm` | `bpcells-feature` | 8.591 s | 4.03x | 38.5 MB | — | PASS |
| `stats.grouped_markers_64` | `warm` | `bpcells-feature` | 871.9 ms | 1.12x | 20.0 MB | — | PASS |
| `linalg.spmm_left_hvg_64` | `warm` | `bpcells-feature` | 1.230 s | 0.30x | 194.0 MB | — | PASS |
| `transforms.raw_spmm_64` | `warm` | `bpcells-feature` | 5.181 s | 0.52x | 1158.7 MB | norm/raw=1.09x | PASS |
| `feature_read.single_high` | `warm` | `bpcells-feature` | 31.6 ms | 0.05x | 0.0 MB | — | PASS |
| `feature_read.single_high` | `cold` | `bpcells-feature` | 31.4 ms | 0.05x | 0.0 MB | amp=0.00x | PASS |
| `feature_read.single_med` | `warm` | `bpcells-feature` | 24.7 ms | 0.04x | 0.0 MB | — | PASS |
| `feature_read.single_med` | `cold` | `bpcells-feature` | 27.9 ms | 0.05x | 0.0 MB | amp=0.00x | PASS |
| `feature_read.single_low` | `warm` | `bpcells-feature` | 24.3 ms | 0.04x | 0.0 MB | — | PASS |
| `feature_read.single_low` | `cold` | `bpcells-feature` | 27.9 ms | 0.05x | 0.0 MB | amp=0.00x | PASS |
| `feature_read.markers_64_dense_norm` | `warm` | `bpcells-feature` | 500.6 ms | 0.66x | 71.3 MB | — | PASS |
| `feature_read.markers_64_dense_norm` | `cold` | `bpcells-feature` | 406.1 ms | 0.54x | 69.3 MB | amp=0.05x | PASS |
| `feature_read.markers_64_sparse_raw` | `warm` | `bpcells-feature` | 203.9 ms | 0.25x | 0.0 MB | — | PASS |
| `feature_read.markers_64_sparse_raw` | `cold` | `bpcells-feature` | 282.8 ms | 0.35x | 0.0 MB | amp=0.05x | PASS |
| `storage.materialize_normalized` | `warm` | `bpcells-cell-h5` | 0.00 ms | 0.00x | 0.0 MB | lazy_on_the_fly | PASS |
| `subset.all_obs_norm_hvg` | `warm` | `bpcells-cell-h5` | >=10.000 s | 5.19x | 2701.7 MB | — | — |
| `subset.all_obs_norm_hvg` | `cold` | `bpcells-cell-h5` | >=10.000 s | 5.19x | 2132.4 MB | — | — |
| `stats.full_qc_raw` | `warm` | `bpcells-cell-h5` | 4.239 s | 0.56x | 19.2 MB | — | PASS |
| `stats.full_qc_raw` | `cold` | `bpcells-cell-h5` | 6.842 s | 0.90x | 51.6 MB | amp=0.99x | PASS |
| `stats.full_mean_var_norm` | `warm` | `bpcells-cell-h5` | 2.301 s | 2.29x | 33.0 MB | — | PASS |
| `stats.grouped_clusters` | `warm` | `bpcells-cell-h5` | 9.134 s | 4.29x | 44.8 MB | — | PASS |
| `stats.grouped_markers_64` | `warm` | `bpcells-cell-h5` | 2.152 s | 2.77x | 62.0 MB | — | PASS |
| `linalg.spmm_left_hvg_64` | `warm` | `bpcells-cell-h5` | 2.505 s | 0.62x | 185.0 MB | — | PASS |
| `transforms.raw_spmm_64` | `warm` | `bpcells-cell-h5` | >=10.000 s | 1.00x | 10999.2 MB | norm/raw=0.28x | — |
| `feature_read.single_high` | `warm` | `bpcells-cell-h5` | 1.539 s | 2.65x | 0.0 MB | — | PASS |
| `feature_read.single_high` | `cold` | `bpcells-cell-h5` | 3.068 s | 5.28x | 0.0 MB | amp=0.99x | PASS |
| `feature_read.single_med` | `warm` | `bpcells-cell-h5` | 1.509 s | 2.63x | 0.5 MB | — | PASS |
| `feature_read.single_med` | `cold` | `bpcells-cell-h5` | 3.101 s | 5.40x | 0.0 MB | amp=0.99x | PASS |
| `feature_read.single_low` | `warm` | `bpcells-cell-h5` | 1.515 s | 2.63x | 0.0 MB | — | PASS |
| `feature_read.single_low` | `cold` | `bpcells-cell-h5` | 3.019 s | 5.24x | 0.0 MB | amp=0.99x | PASS |
| `feature_read.markers_64_dense_norm` | `warm` | `bpcells-cell-h5` | 2.083 s | 2.76x | 68.1 MB | — | PASS |
| `feature_read.markers_64_dense_norm` | `cold` | `bpcells-cell-h5` | 3.526 s | 4.67x | 72.1 MB | amp=0.99x | PASS |
| `feature_read.markers_64_sparse_raw` | `warm` | `bpcells-cell-h5` | 1.725 s | 2.11x | 0.0 MB | — | PASS |
| `feature_read.markers_64_sparse_raw` | `cold` | `bpcells-cell-h5` | 3.457 s | 4.23x | 0.0 MB | amp=0.99x | PASS |
| `storage.materialize_normalized` | `warm` | `bpcells-feature-h5` | 0.00 ms | 0.00x | 0.0 MB | lazy_on_the_fly | PASS |
| `subset.all_obs_norm_hvg` | `warm` | `bpcells-feature-h5` | >=10.000 s | 5.19x | 2998.3 MB | — | — |
| `subset.all_obs_norm_hvg` | `cold` | `bpcells-feature-h5` | >=10.000 s | 5.19x | 2746.8 MB | — | — |
| `stats.full_qc_raw` | `warm` | `bpcells-feature-h5` | 3.261 s | 0.43x | 194.0 MB | — | PASS |
| `stats.full_qc_raw` | `cold` | `bpcells-feature-h5` | 5.043 s | 0.67x | 172.3 MB | amp=0.99x | PASS |
| `stats.full_mean_var_norm` | `warm` | `bpcells-feature-h5` | 2.309 s | 2.30x | 169.5 MB | — | PASS |
| `stats.grouped_clusters` | `warm` | `bpcells-feature-h5` | 9.194 s | 4.31x | 75.3 MB | — | PASS |
| `stats.grouped_markers_64` | `warm` | `bpcells-feature-h5` | 894.3 ms | 1.15x | 55.9 MB | — | PASS |
| `linalg.spmm_left_hvg_64` | `warm` | `bpcells-feature-h5` | 2.966 s | 0.73x | 210.0 MB | — | PASS |
| `transforms.raw_spmm_64` | `warm` | `bpcells-feature-h5` | 5.222 s | 0.52x | 1163.3 MB | norm/raw=1.08x | PASS |
| `feature_read.single_high` | `warm` | `bpcells-feature-h5` | 33.8 ms | 0.06x | 0.0 MB | — | PASS |
| `feature_read.single_high` | `cold` | `bpcells-feature-h5` | 38.6 ms | 0.07x | 0.0 MB | amp=0.01x | PASS |
| `feature_read.single_med` | `warm` | `bpcells-feature-h5` | 28.7 ms | 0.05x | 0.0 MB | — | PASS |
| `feature_read.single_med` | `cold` | `bpcells-feature-h5` | 35.7 ms | 0.06x | 0.0 MB | amp=0.01x | PASS |
| `feature_read.single_low` | `warm` | `bpcells-feature-h5` | 26.1 ms | 0.05x | 0.0 MB | — | PASS |
| `feature_read.single_low` | `cold` | `bpcells-feature-h5` | 36.4 ms | 0.06x | 0.0 MB | amp=0.01x | PASS |
| `feature_read.markers_64_dense_norm` | `warm` | `bpcells-feature-h5` | 816.2 ms | 1.08x | 219.7 MB | — | PASS |
| `feature_read.markers_64_dense_norm` | `cold` | `bpcells-feature-h5` | 700.0 ms | 0.93x | 167.8 MB | amp=0.15x | PASS |
| `feature_read.markers_64_sparse_raw` | `warm` | `bpcells-feature-h5` | 246.3 ms | 0.30x | 57.2 MB | — | PASS |
| `feature_read.markers_64_sparse_raw` | `cold` | `bpcells-feature-h5` | 487.2 ms | 0.60x | 0.0 MB | amp=0.15x | PASS |

### 2.6 Diagnostic Operations (`diagnostic.*`, Shown & Never Ranked)

| Operation | Mode | System | Median Time | vs `csr-mem` | Peak Working RAM | Key Diagnostic / Guardrail | Verified |
|---|---:|---|---:|---:|---:|---|:---:|
| `diagnostic.random_1pct_rows` | `warm` | `csr-mem` | 13.0 ms | 1.00x | 0.0 MB | — | PASS |
| `diagnostic.all_features_blocks_256` | `warm` | `csr-mem` | >=24.654 s | 1.00x | 234.8 MB | — | PASS |
| `diagnostic.random_1pct_rows` | `warm` | `cscm-h5ad` | 9.90 ms | 0.76x | 0.0 MB | — | PASS |
| `diagnostic.all_features_blocks_256` | `warm` | `cscm-h5ad` | >=15.512 s | 0.63x | 158.4 MB | — | PASS |
| `diagnostic.all_features_blocks_256` | `cold` | `cscm-h5ad` | >=16.188 s | 0.66x | 325.4 MB | amp=1.00x | PASS |
| `diagnostic.random_1pct_rows` | `warm` | `cscm-zarr` | 9.74 ms | 0.75x | 0.0 MB | — | PASS |
| `diagnostic.all_features_blocks_256` | `warm` | `cscm-zarr` | >=15.636 s | 0.63x | 158.4 MB | — | PASS |
| `diagnostic.all_features_blocks_256` | `cold` | `cscm-zarr` | >=16.473 s | 0.67x | 325.4 MB | amp=1.01x | PASS |
| `diagnostic.random_1pct_rows` | `warm` | `csr-gather` | 2.39 ms | 0.18x | 0.0 MB | — | PASS |
| `diagnostic.random_1pct_rows` | `warm` | `csr-h5ad` | 97.9 ms | 7.52x | 0.0 MB | — | PASS |
| `diagnostic.all_features_blocks_256` | `warm` | `csr-h5ad` | >=73.496 s | 2.98x | 2526.0 MB | — | PASS |
| `diagnostic.all_features_blocks_256` | `cold` | `csr-h5ad` | >=73.679 s | 2.99x | 2526.0 MB | amp=0.50x | PASS |
| `diagnostic.random_1pct_rows` | `warm` | `csr-zarr` | 457.4 ms | 35.12x | 0.0 MB | — | PASS |
| `diagnostic.all_features_blocks_256` | `warm` | `csr-zarr` | >=144.468 s | 5.86x | 3437.0 MB | — | PASS |
| `diagnostic.all_features_blocks_256` | `cold` | `csr-zarr` | >=145.594 s | 5.91x | 3433.7 MB | amp=0.50x | PASS |
| `diagnostic.random_1pct_rows` | `warm` | `csc-mem` | 802.0 ms | 61.58x | 12.1 MB | — | PASS |
| `diagnostic.all_features_blocks_256` | `warm` | `csc-mem` | 2.945 s | 0.12x | 158.5 MB | — | PASS |
| `diagnostic.random_1pct_rows` | `warm` | `csc-h5ad` | 3.080 s | 236.49x | 2386.2 MB | — | PASS |
| `diagnostic.all_features_blocks_256` | `warm` | `csc-h5ad` | 6.229 s | 0.25x | 239.5 MB | — | PASS |
| `diagnostic.all_features_blocks_256` | `cold` | `csc-h5ad` | 7.215 s | 0.29x | 196.8 MB | amp=0.50x | PASS |
| `diagnostic.random_1pct_rows` | `warm` | `csc-zarr` | 4.765 s | 365.92x | 3336.9 MB | — | PASS |
| `diagnostic.all_features_blocks_256` | `warm` | `csc-zarr` | >=14.013 s | 0.57x | 275.1 MB | — | PASS |
| `diagnostic.all_features_blocks_256` | `cold` | `csc-zarr` | >=14.009 s | 0.57x | 239.8 MB | amp=0.37x | PASS |
| `diagnostic.random_1pct_rows` | `warm` | `bpcells-cell` | 333.2 ms | 25.59x | 12.1 MB | — | PASS |
| `diagnostic.all_features_blocks_256` | `warm` | `bpcells-cell` | >=74.145 s | 3.01x | 426.9 MB | — | PASS |
| `diagnostic.all_features_blocks_256` | `cold` | `bpcells-cell` | >=72.341 s | 2.93x | 417.8 MB | amp=1.00x | PASS |
| `diagnostic.random_1pct_rows` | `warm` | `bpcells-feature` | 1.191 s | 91.48x | 12.1 MB | — | PASS |
| `diagnostic.all_features_blocks_256` | `warm` | `bpcells-feature` | >=37.308 s | 1.51x | 308.6 MB | — | PASS |
| `diagnostic.all_features_blocks_256` | `cold` | `bpcells-feature` | >=34.933 s | 1.42x | 310.4 MB | amp=0.32x | PASS |
| `diagnostic.random_1pct_rows` | `warm` | `bpcells-cell-h5` | 725.5 ms | 55.71x | 38.7 MB | — | PASS |
| `diagnostic.all_features_blocks_256` | `warm` | `bpcells-cell-h5` | >=89.402 s | 3.63x | 311.5 MB | — | PASS |
| `diagnostic.all_features_blocks_256` | `cold` | `bpcells-cell-h5` | >=102.814 s | 4.17x | 310.2 MB | amp=0.99x | PASS |
| `diagnostic.random_1pct_rows` | `warm` | `bpcells-feature-h5` | 2.309 s | 177.33x | 120.5 MB | — | PASS |
| `diagnostic.all_features_blocks_256` | `warm` | `bpcells-feature-h5` | >=46.035 s | 1.87x | 568.5 MB | — | PASS |
| `diagnostic.all_features_blocks_256` | `cold` | `bpcells-feature-h5` | >=46.229 s | 1.88x | 697.3 MB | amp=0.27x | PASS |

#### Provenance & Disclosure Notes
- `*` `csr-mem` on `subset.all_perturbations_sweep` executed as `non_native` (generic per-group AnnData slice loop)
- `*` `csr-h5ad` on `subset.all_perturbations_sweep` executed as `non_native` (generic per-group AnnData slice loop)
- `*` `csr-zarr` on `subset.all_perturbations_sweep` executed as `non_native` (generic per-group AnnData slice loop)
- `*` `csc-mem` on `subset.all_perturbations_sweep` executed as `non_native` (generic per-group AnnData slice loop)
- `*` `csc-h5ad` on `subset.all_perturbations_sweep` executed as `non_native` (generic per-group AnnData slice loop)
- `*` `csc-zarr` on `subset.all_perturbations_sweep` executed as `non_native` (generic per-group AnnData slice loop)
- `*` `csr-mem` on `transforms.control_subtract_pert_means` executed as `non_native` (algebraic sc.get.aggregate(mean,var) - mu_ntc (naive X_norm - mu_ntc densifies 3.30 GB))
- `*` `csr-h5ad` on `transforms.control_subtract_pert_means` executed as `non_native` (algebraic sc.get.aggregate(mean,var) - mu_ntc (naive X_norm - mu_ntc densifies 3.30 GB))
- `*` `csr-zarr` on `transforms.control_subtract_pert_means` executed as `non_native` (algebraic sc.get.aggregate(mean,var) - mu_ntc (naive X_norm - mu_ntc densifies 3.30 GB))
- `*` `csc-mem` on `curation.concat_8_shards_union` executed as `non_native` (streaming CSC union column merge (concat_on_disk lacks CSC) + mem + fsync)
- `*` `csc-mem` on `transforms.control_subtract_pert_means` executed as `non_native` (algebraic sc.get.aggregate(mean,var) - mu_ntc (naive X_norm - mu_ntc densifies 3.30 GB))
- `*` `csc-h5ad` on `curation.concat_8_shards_union` executed as `non_native` (streaming CSC union column merge (concat_on_disk lacks CSC) + h5ad + fsync)
- `*` `csc-h5ad` on `transforms.control_subtract_pert_means` executed as `non_native` (algebraic sc.get.aggregate(mean,var) - mu_ntc (naive X_norm - mu_ntc densifies 3.30 GB))
- `*` `csc-zarr` on `curation.concat_8_shards_union` executed as `non_native` (streaming CSC union column merge (concat_on_disk lacks CSC) + zarr + fsync)
- `*` `csc-zarr` on `transforms.control_subtract_pert_means` executed as `non_native` (algebraic sc.get.aggregate(mean,var) - mu_ntc (naive X_norm - mu_ntc densifies 3.30 GB))
- `*` `bpcells-cell` on `curation.concat_8_shards_union` executed as `non_native` (native:lazy_rbind_remap + cbind_shards + write_matrix_dir)
- `*` `bpcells-cell` on `de.wilcoxon_cluster_vs_rest` executed as `non_native` (generic-R:ranks(gene_blocks))
- `*` `bpcells-cell` on `de.wilcoxon_pert_vs_control` executed as `non_native` (generic-R:ranks(gene_blocks))
- `*` `bpcells-cell` on `de.wilcoxon_pert_vs_rest` executed as `non_native` (generic-R:ranks(gene_blocks))
- `*` `bpcells-feature` on `curation.concat_8_shards_union` executed as `non_native` (generic-R:cbind_shards + transpose_storage_order(write_matrix_dir))
- `*` `bpcells-feature` on `de.wilcoxon_cluster_vs_rest` executed as `non_native` (generic-R:ranks(gene_blocks))
- `*` `bpcells-feature` on `de.wilcoxon_pert_vs_control` executed as `non_native` (generic-R:ranks(gene_blocks))
- `*` `bpcells-feature` on `de.wilcoxon_pert_vs_rest` executed as `non_native` (generic-R:ranks(gene_blocks))
- `*` `bpcells-cell-h5` on `curation.concat_8_shards_union` executed as `non_native` (native:lazy_rbind_remap + cbind_shards + write_matrix_hdf5)
- `*` `bpcells-cell-h5` on `de.wilcoxon_cluster_vs_rest` executed as `non_native` (generic-R:ranks(gene_blocks))
- `*` `bpcells-cell-h5` on `de.wilcoxon_pert_vs_control` executed as `non_native` (generic-R:ranks(gene_blocks))
- `*` `bpcells-cell-h5` on `de.wilcoxon_pert_vs_rest` executed as `non_native` (generic-R:ranks(gene_blocks))
- `*` `bpcells-feature-h5` on `curation.concat_8_shards_union` executed as `non_native` (generic-R:cbind_shards + transpose_storage_order + write_matrix_hdf5)
- `*` `bpcells-feature-h5` on `de.wilcoxon_cluster_vs_rest` executed as `non_native` (generic-R:ranks(gene_blocks))
- `*` `bpcells-feature-h5` on `de.wilcoxon_pert_vs_control` executed as `non_native` (generic-R:ranks(gene_blocks))
- `*` `bpcells-feature-h5` on `de.wilcoxon_pert_vs_rest` executed as `non_native` (generic-R:ranks(gene_blocks))

---

## Dataset: `ts_quick` (`100,000 x 60,606`, `nnz = 328,717,047`, modality = `atlas`)

### 2.1 Compression Floor & Storage Footprint (`storage.footprint_and_open`)

- **Cover (1973) Lossless Combinatorial Two-Part Bounds (`bits/nnz`):** `1D-Col = 5.305` (`Shannon = 5.420`), `Sparsity-Unif = 5.014`, `Cluster-DP = 4.784`, **`Stratified-Best = 4.784`**
- **Generative NB Two-Part Code-Length Floor (`bits/nnz`):** `level_0_global = 8.052`, `level_1_per_feature = 5.305`, **`level_2_feature_plus_depth = 4.936`**

| System / Container | Raw `bits/nnz` | Both States `bits/nnz` | Ratio vs `level_2` Floor | Open RAM Growth | Open Latency (Warm) | Ingest Time (`storage.ingest_chunks`) |
|---|---:|---:|---:|---:|---:|---:|
| `csr-mem` | 64.01 | 128.02 | 12.97x | 5033.2 MB | 1.631 s | 9.931 s |
| `cscm-h5ad` | 6.50 | 6.50 | 1.32x | 245.4 MB | 265.0 ms | 4.330 s |
| `cscm-zarr` | 6.38 | 6.38 | 1.29x | 348.3 MB | 219.1 ms | 7.192 s |
| `csr-gather` | 64.01 | 128.02 | 12.97x | 5015.8 MB | 1.609 s | 12.647 s |
| `csr-h5ad` | 64.23 | 128.46 | 13.01x | 5015.8 MB | 2.370 s | 10.466 s |
| `csr-zarr` | 64.02 | 128.05 | 12.97x | 5747.3 MB | 5.435 s | 14.288 s |
| `csc-mem` | 64.01 | 128.01 | 12.97x | 5015.8 MB | 1.610 s | 48.135 s |
| `csc-h5ad` | 64.23 | 128.45 | 13.01x | 5015.8 MB | 2.374 s | 46.168 s |
| `csc-zarr` | 64.02 | 128.04 | 12.97x | 5271.0 MB | 5.398 s | 49.957 s |
| `bpcells-cell` | 13.76 | 13.76 | 2.79x | 0.4 MB | 50.4 ms | 5.057 s |
| `bpcells-feature` | 11.11 | 11.11 | 2.25x | 0.4 MB | 51.9 ms | 23.082 s |
| `bpcells-cell-h5` | 14.02 | 14.02 | 2.84x | 0.0 MB | 179.6 ms | 5.382 s |
| `bpcells-feature-h5` | 11.35 | 11.35 | 2.30x | 0.8 MB | 179.5 ms | 27.190 s |
| `csr-h5ad-gzip4` *(archival)* | 18.59 | — | 3.77x | — | — | 16.850 s |
| `csr-h5ad-lzf` *(archival)* | 43.20 | — | 8.75x | — | — | 6.184 s |
| `csr-zarr-zstd` *(archival)* | 12.40 | — | 2.51x | — | — | 959.4 ms |
| `csr-byteshuffle-zstd22` *(archival)* | 8.33 | — | 1.69x | — | — | 8.898 s |
| `csc-byteshuffle-zstd22` *(archival)* | 7.28 | — | 1.48x | — | — | 9.267 s |
| `csr-lzma-9e` *(archival)* | 8.78 | — | 1.78x | — | — | 27.882 s |
| `csc-lzma-9e` *(archival)* | 8.27 | — | 1.67x | — | — | 27.080 s |

### 2.2 Tier A — Decisive CPU/Disk Operations (`batch.*`, `subset.*`, `storage.*`)

| Operation | Mode | System | Median Time | vs `csr-mem` | Peak Working RAM | Key Diagnostic / Guardrail | Verified |
|---|---:|---|---:|---:|---:|---|:---:|
| `storage.ingest_chunks` | `warm` | `csr-mem` | 9.931 s | 1.00x | 5520.8 MB | — | PASS |
| `storage.footprint_and_open` | `warm` | `csr-mem` | 1.631 s | 1.00x | 0.0 MB | — | PASS |
| `batch.epoch_hvg_256` | `warm` | `csr-mem` | 2.375 s | 1.00x | 5.1 MB | producer=2.346 s, rho=1.000, rho=0.9996<=1.05 | PASS |
| `batch.epoch_all_4096` | `warm` | `csr-mem` | 1.360 s | 1.00x | 249.9 MB | producer=1.120 s, rho=1.000, rho=0.9999<=1.05 | PASS |
| `subset.sample_block` | `warm` | `csr-mem` | 53.0 ms | 1.00x | 0.0 MB | — | PASS |
| `subset.cluster_raw` | `warm` | `csr-mem` | 31.1 ms | 1.00x | 0.0 MB | — | PASS |
| `subset.cluster_norm_hvg` | `warm` | `csr-mem` | 53.3 ms | 1.00x | 105.6 MB | — | PASS |
| `subset.random_4096` | `warm` | `csr-mem` | 45.0 ms | 1.00x | 0.0 MB | — | PASS |
| `subset.random_1000` | `warm` | `csr-mem` | 12.2 ms | 1.00x | 0.0 MB | — | PASS |
| `storage.ingest_chunks` | `warm` | `cscm-h5ad` | 4.330 s | 0.44x | 5264.2 MB | — | PASS |
| `storage.footprint_and_open` | `warm` | `cscm-h5ad` | 265.0 ms | 0.16x | 0.0 MB | — | PASS |
| `storage.footprint_and_open` | `cold` | `cscm-h5ad` | 546.3 ms | 0.33x | 0.0 MB | amp=1.00x | PASS |
| `batch.epoch_hvg_256` | `warm` | `cscm-h5ad` | 1.539 s | 0.65x | 0.0 MB | producer=1.538 s, rho=1.000, rho=0.9996<=1.05 | PASS |
| `batch.epoch_hvg_256` | `cold` | `cscm-h5ad` | 8.810 s | 3.71x | 0.0 MB | rho=1.000, amp=0.97x, rho=0.9996<=1.05 | PASS |
| `batch.epoch_all_4096` | `warm` | `cscm-h5ad` | 894.0 ms | 0.66x | 248.7 MB | producer=640.6 ms, rho=1.000, rho=0.9999<=1.05 | PASS |
| `batch.epoch_all_4096` | `cold` | `cscm-h5ad` | 3.570 s | 2.62x | 246.4 MB | rho=1.000, amp=0.97x, rho=0.9999<=1.05 | PASS |
| `subset.sample_block` | `warm` | `cscm-h5ad` | 27.2 ms | 0.51x | 0.0 MB | — | PASS |
| `subset.sample_block` | `cold` | `cscm-h5ad` | 492.6 ms | 9.30x | 25.7 MB | amp=0.58x | PASS |
| `subset.cluster_raw` | `warm` | `cscm-h5ad` | 17.0 ms | 0.54x | 0.0 MB | — | PASS |
| `subset.cluster_raw` | `cold` | `cscm-h5ad` | 327.6 ms | 10.52x | 0.0 MB | amp=0.29x | PASS |
| `subset.cluster_norm_hvg` | `warm` | `cscm-h5ad` | 9.33 ms | 0.18x | 0.0 MB | — | PASS |
| `subset.cluster_norm_hvg` | `cold` | `cscm-h5ad` | 316.3 ms | 5.93x | 0.0 MB | amp=0.29x | PASS |
| `subset.random_4096` | `warm` | `cscm-h5ad` | 30.8 ms | 0.68x | 0.0 MB | — | PASS |
| `subset.random_4096` | `cold` | `cscm-h5ad` | 465.5 ms | 10.35x | 0.0 MB | amp=0.54x | PASS |
| `subset.random_1000` | `warm` | `cscm-h5ad` | 10.4 ms | 0.85x | 0.0 MB | — | PASS |
| `subset.random_1000` | `cold` | `cscm-h5ad` | 220.4 ms | 18.03x | 0.0 MB | amp=0.21x | PASS |
| `storage.ingest_chunks` | `warm` | `cscm-zarr` | 7.192 s | 0.72x | 5268.4 MB | — | PASS |
| `storage.footprint_and_open` | `warm` | `cscm-zarr` | 219.1 ms | 0.13x | 0.0 MB | — | PASS |
| `storage.footprint_and_open` | `cold` | `cscm-zarr` | 513.6 ms | 0.31x | 0.0 MB | amp=1.00x | PASS |
| `batch.epoch_hvg_256` | `warm` | `cscm-zarr` | 1.507 s | 0.63x | 0.0 MB | producer=1.501 s, rho=1.000, rho=0.9996<=1.05 | PASS |
| `batch.epoch_hvg_256` | `cold` | `cscm-zarr` | >=158.624 s | 66.79x | 0.0 MB | amp=1.00x | PASS |
| `batch.epoch_all_4096` | `warm` | `cscm-zarr` | 877.4 ms | 0.65x | 207.5 MB | producer=621.1 ms, rho=1.000, rho=0.9999<=1.05 | PASS |
| `batch.epoch_all_4096` | `cold` | `cscm-zarr` | >=54.163 s | 39.82x | 213.5 MB | amp=1.00x | PASS |
| `subset.sample_block` | `warm` | `cscm-zarr` | 37.3 ms | 0.70x | 0.0 MB | — | PASS |
| `subset.sample_block` | `cold` | `cscm-zarr` | 2.181 s | 41.16x | 18.1 MB | amp=1.00x | PASS |
| `subset.cluster_raw` | `warm` | `cscm-zarr` | 22.7 ms | 0.73x | 0.0 MB | — | PASS |
| `subset.cluster_raw` | `cold` | `cscm-zarr` | 1.705 s | 54.73x | 0.0 MB | amp=1.00x | PASS |
| `subset.cluster_norm_hvg` | `warm` | `cscm-zarr` | 12.0 ms | 0.22x | 0.0 MB | — | PASS |
| `subset.cluster_norm_hvg` | `cold` | `cscm-zarr` | 1.704 s | 31.95x | 0.0 MB | amp=1.00x | PASS |
| `subset.random_4096` | `warm` | `cscm-zarr` | 32.8 ms | 0.73x | 0.0 MB | — | PASS |
| `subset.random_4096` | `cold` | `cscm-zarr` | 2.285 s | 50.81x | 0.0 MB | amp=1.00x | PASS |
| `subset.random_1000` | `warm` | `cscm-zarr` | 10.3 ms | 0.84x | 0.0 MB | — | PASS |
| `subset.random_1000` | `cold` | `cscm-zarr` | 1.331 s | 108.95x | 0.0 MB | amp=1.00x | PASS |
| `storage.ingest_chunks` | `warm` | `csr-gather` | 12.647 s | 1.27x | 5521.3 MB | — | PASS |
| `storage.footprint_and_open` | `warm` | `csr-gather` | 1.609 s | 0.99x | 0.0 MB | — | PASS |
| `batch.epoch_hvg_256` | `warm` | `csr-gather` | 642.3 ms | 0.27x | 0.0 MB | producer=614.6 ms, rho=1.000, rho=0.9996<=1.05 | PASS |
| `batch.epoch_all_4096` | `warm` | `csr-gather` | 394.1 ms | 0.29x | 207.6 MB | producer=159.9 ms, rho=1.000, rho=0.9999<=1.05 | PASS |
| `subset.sample_block` | `warm` | `csr-gather` | 6.56 ms | 0.12x | 0.1 MB | — | PASS |
| `subset.cluster_raw` | `warm` | `csr-gather` | 4.45 ms | 0.14x | 0.0 MB | — | PASS |
| `subset.cluster_norm_hvg` | `warm` | `csr-gather` | 3.77 ms | 0.07x | 0.0 MB | — | PASS |
| `subset.random_4096` | `warm` | `csr-gather` | 5.82 ms | 0.13x | 0.1 MB | — | PASS |
| `subset.random_1000` | `warm` | `csr-gather` | 2.19 ms | 0.18x | 0.0 MB | — | PASS |
| `storage.ingest_chunks` | `warm` | `csr-h5ad` | 10.466 s | 1.05x | 5519.2 MB | — | PASS |
| `storage.footprint_and_open` | `warm` | `csr-h5ad` | 2.370 s | 1.45x | 0.0 MB | — | PASS |
| `storage.footprint_and_open` | `cold` | `csr-h5ad` | 7.533 s | 4.62x | 0.0 MB | amp=1.00x | PASS |
| `batch.epoch_hvg_256` | `warm` | `csr-h5ad` | >=407.351 s | 171.52x | 2507.7 MB | — | PASS |
| `batch.epoch_hvg_256` | `cold` | `csr-h5ad` | >=533.383 s | 224.58x | 2507.7 MB | amp=0.50x | PASS |
| `batch.epoch_all_4096` | `warm` | `csr-h5ad` | >=15.685 s | 11.53x | 311.1 MB | — | PASS |
| `batch.epoch_all_4096` | `cold` | `csr-h5ad` | >=15.724 s | 11.56x | 311.0 MB | amp=0.50x | PASS |
| `subset.sample_block` | `warm` | `csr-h5ad` | 425.5 ms | 8.03x | 134.5 MB | — | PASS |
| `subset.sample_block` | `cold` | `csr-h5ad` | 2.610 s | 49.27x | 130.6 MB | amp=0.34x | PASS |
| `subset.cluster_raw` | `warm` | `csr-h5ad` | 620.6 ms | 19.92x | 107.0 MB | — | PASS |
| `subset.cluster_raw` | `cold` | `csr-h5ad` | 1.059 s | 34.00x | 42.4 MB | amp=0.11x | PASS |
| `subset.cluster_norm_hvg` | `warm` | `csr-h5ad` | 2.381 s | 44.64x | 2613.5 MB | — | PASS |
| `subset.cluster_norm_hvg` | `cold` | `csr-h5ad` | 3.650 s | 68.46x | 2537.1 MB | amp=0.50x | PASS |
| `subset.random_4096` | `warm` | `csr-h5ad` | 1.943 s | 43.22x | 100.5 MB | — | PASS |
| `subset.random_4096` | `cold` | `csr-h5ad` | 2.278 s | 50.65x | 96.5 MB | amp=0.27x | PASS |
| `subset.random_1000` | `warm` | `csr-h5ad` | 393.9 ms | 32.23x | 0.0 MB | — | PASS |
| `subset.random_1000` | `cold` | `csr-h5ad` | 812.9 ms | 66.52x | 0.0 MB | amp=0.08x | PASS |
| `storage.ingest_chunks` | `warm` | `csr-zarr` | 14.288 s | 1.44x | 5521.4 MB | — | PASS |
| `storage.footprint_and_open` | `warm` | `csr-zarr` | 5.435 s | 3.33x | 0.0 MB | — | PASS |
| `storage.footprint_and_open` | `cold` | `csr-zarr` | 10.109 s | 6.20x | 0.0 MB | amp=1.00x | PASS |
| `batch.epoch_hvg_256` | `warm` | `csr-zarr` | >=79.197 s | 33.35x | 102.4 MB | — | PASS |
| `batch.epoch_hvg_256` | `cold` | `csr-zarr` | >=94.371 s | 39.74x | 4.9 MB | amp=0.50x | PASS |
| `batch.epoch_all_4096` | `warm` | `csr-zarr` | >=37.144 s | 27.31x | 1268.8 MB | — | PASS |
| `batch.epoch_all_4096` | `cold` | `csr-zarr` | >=34.491 s | 25.36x | 516.0 MB | amp=0.50x | PASS |
| `subset.sample_block` | `warm` | `csr-zarr` | 1.052 s | 19.85x | 505.4 MB | — | PASS |
| `subset.sample_block` | `cold` | `csr-zarr` | 4.369 s | 82.47x | 252.1 MB | amp=0.50x | PASS |
| `subset.cluster_raw` | `warm` | `csr-zarr` | 714.0 ms | 22.92x | 248.4 MB | — | PASS |
| `subset.cluster_raw` | `cold` | `csr-zarr` | 3.308 s | 106.20x | 0.0 MB | amp=0.42x | PASS |
| `subset.cluster_norm_hvg` | `warm` | `csr-zarr` | 2.257 s | 42.33x | 266.1 MB | — | PASS |
| `subset.cluster_norm_hvg` | `cold` | `csr-zarr` | 3.325 s | 62.35x | 19.9 MB | amp=0.42x | PASS |
| `subset.random_4096` | `warm` | `csr-zarr` | 2.554 s | 56.79x | 188.8 MB | — | PASS |
| `subset.random_4096` | `cold` | `csr-zarr` | 4.191 s | 93.21x | 108.0 MB | amp=0.50x | PASS |
| `subset.random_1000` | `warm` | `csr-zarr` | 453.8 ms | 37.14x | 0.0 MB | — | PASS |
| `subset.random_1000` | `cold` | `csr-zarr` | 2.500 s | 204.55x | 0.0 MB | amp=0.32x | PASS |
| `storage.ingest_chunks` | `warm` | `csc-mem` | 48.135 s | 4.85x | 6526.1 MB | — | PASS |
| `storage.footprint_and_open` | `warm` | `csc-mem` | 1.610 s | 0.99x | 0.0 MB | — | PASS |
| `batch.epoch_hvg_256` | `warm` | `csc-mem` | >=248.444 s | 104.61x | 0.0 MB | — | PASS |
| `batch.epoch_all_4096` | `warm` | `csc-mem` | >=27.585 s | 20.28x | 205.9 MB | — | PASS |
| `subset.sample_block` | `warm` | `csc-mem` | 1.173 s | 22.15x | 65.3 MB | — | PASS |
| `subset.cluster_raw` | `warm` | `csc-mem` | 1.021 s | 32.78x | 109.0 MB | — | PASS |
| `subset.cluster_norm_hvg` | `warm` | `csc-mem` | 853.4 ms | 16.00x | 0.0 MB | — | PASS |
| `subset.random_4096` | `warm` | `csc-mem` | 1.093 s | 24.32x | 0.0 MB | — | PASS |
| `subset.random_1000` | `warm` | `csc-mem` | 849.0 ms | 69.47x | 0.0 MB | — | PASS |
| `storage.ingest_chunks` | `warm` | `csc-h5ad` | 46.168 s | 4.65x | 6527.1 MB | — | PASS |
| `storage.footprint_and_open` | `warm` | `csc-h5ad` | 2.374 s | 1.46x | 0.0 MB | — | PASS |
| `storage.footprint_and_open` | `cold` | `csc-h5ad` | 7.515 s | 4.61x | 0.0 MB | amp=1.00x | PASS |
| `batch.epoch_hvg_256` | `warm` | `csc-h5ad` | >=421.272 s | 177.38x | 2519.5 MB | — | PASS |
| `batch.epoch_hvg_256` | `cold` | `csc-h5ad` | >=566.387 s | 238.48x | 2507.7 MB | amp=0.50x | PASS |
| `batch.epoch_all_4096` | `warm` | `csc-h5ad` | >=68.648 s | 50.47x | 2660.9 MB | — | PASS |
| `batch.epoch_all_4096` | `cold` | `csc-h5ad` | >=68.575 s | 50.42x | 2660.9 MB | amp=0.50x | PASS |
| `subset.sample_block` | `warm` | `csc-h5ad` | 2.101 s | 39.66x | 2507.9 MB | — | PASS |
| `subset.sample_block` | `cold` | `csc-h5ad` | 4.582 s | 86.50x | 2478.3 MB | amp=0.50x | PASS |
| `subset.cluster_raw` | `warm` | `csc-h5ad` | 2.007 s | 64.42x | 2475.7 MB | — | PASS |
| `subset.cluster_raw` | `cold` | `csc-h5ad` | 4.615 s | 148.15x | 2475.7 MB | amp=0.50x | PASS |
| `subset.cluster_norm_hvg` | `warm` | `csc-h5ad` | 2.369 s | 44.42x | 2506.7 MB | — | PASS |
| `subset.cluster_norm_hvg` | `cold` | `csc-h5ad` | 3.655 s | 68.55x | 2506.1 MB | amp=0.50x | PASS |
| `subset.random_4096` | `warm` | `csc-h5ad` | 3.378 s | 75.13x | 2507.9 MB | — | PASS |
| `subset.random_4096` | `cold` | `csc-h5ad` | 4.659 s | 103.61x | 2507.9 MB | amp=0.50x | PASS |
| `subset.random_1000` | `warm` | `csc-h5ad` | 1.886 s | 154.31x | 2483.8 MB | — | PASS |
| `subset.random_1000` | `cold` | `csc-h5ad` | 4.458 s | 364.79x | 2483.3 MB | amp=0.50x | PASS |
| `storage.ingest_chunks` | `warm` | `csc-zarr` | 49.957 s | 5.03x | 6527.1 MB | — | PASS |
| `storage.footprint_and_open` | `warm` | `csc-zarr` | 5.398 s | 3.31x | 0.0 MB | — | PASS |
| `storage.footprint_and_open` | `cold` | `csc-zarr` | 10.122 s | 6.21x | 0.0 MB | amp=1.00x | PASS |
| `batch.epoch_hvg_256` | `warm` | `csc-zarr` | >=1366.069 s | 575.19x | 3795.6 MB | — | PASS |
| `batch.epoch_hvg_256` | `cold` | `csc-zarr` | >=1671.726 s | 703.88x | 3462.9 MB | amp=0.50x | PASS |
| `batch.epoch_all_4096` | `warm` | `csc-zarr` | >=127.945 s | 94.06x | 3475.2 MB | — | PASS |
| `batch.epoch_all_4096` | `cold` | `csc-zarr` | >=127.214 s | 93.53x | 3461.0 MB | amp=0.50x | PASS |
| `subset.sample_block` | `warm` | `csc-zarr` | 3.908 s | 73.77x | 3402.4 MB | — | PASS |
| `subset.sample_block` | `cold` | `csc-zarr` | 6.198 s | 117.00x | 3401.0 MB | amp=0.50x | PASS |
| `subset.cluster_raw` | `warm` | `csc-zarr` | 3.834 s | 123.08x | 3416.2 MB | — | PASS |
| `subset.cluster_raw` | `cold` | `csc-zarr` | 6.222 s | 199.74x | 3394.8 MB | amp=0.50x | PASS |
| `subset.cluster_norm_hvg` | `warm` | `csc-zarr` | 4.883 s | 91.57x | 3457.5 MB | — | PASS |
| `subset.cluster_norm_hvg` | `cold` | `csc-zarr` | 6.077 s | 113.96x | 3456.9 MB | amp=0.50x | PASS |
| `subset.random_4096` | `warm` | `csc-zarr` | 5.118 s | 113.83x | 3358.0 MB | — | PASS |
| `subset.random_4096` | `cold` | `csc-zarr` | 6.331 s | 140.80x | 3357.1 MB | amp=0.50x | PASS |
| `subset.random_1000` | `warm` | `csc-zarr` | 3.703 s | 303.04x | 3437.1 MB | — | PASS |
| `subset.random_1000` | `cold` | `csc-zarr` | 6.078 s | 497.37x | 3434.6 MB | amp=0.50x | PASS |
| `storage.ingest_chunks` | `warm` | `bpcells-cell` | 5.057 s | 0.51x | 0.0 MB | — | PASS |
| `storage.footprint_and_open` | `warm` | `bpcells-cell` | 50.4 ms | 0.03x | 0.0 MB | — | PASS |
| `storage.footprint_and_open` | `cold` | `bpcells-cell` | 76.9 ms | 0.05x | 0.0 MB | amp=0.09x | PASS |
| `batch.epoch_hvg_256` | `warm` | `bpcells-cell` | 7.618 s | 3.21x | 26.1 MB | rho=0.997, rho=0.9974<=1.05 | PASS |
| `batch.epoch_hvg_256` | `cold` | `bpcells-cell` | 9.289 s | 3.91x | 17.6 MB | rho=0.997, amp=1.00x, rho=0.9974<=1.05 | PASS |
| `batch.epoch_all_4096` | `warm` | `bpcells-cell` | >=16.186 s | 11.90x | 646.7 MB | — | PASS |
| `batch.epoch_all_4096` | `cold` | `bpcells-cell` | >=18.034 s | 13.26x | 519.4 MB | amp=1.00x | PASS |
| `subset.sample_block` | `warm` | `bpcells-cell` | 1.792 s | 33.83x | 456.9 MB | — | PASS |
| `subset.sample_block` | `cold` | `bpcells-cell` | 1.798 s | 33.94x | 378.3 MB | amp=0.43x | PASS |
| `subset.cluster_raw` | `warm` | `bpcells-cell` | 1.219 s | 39.15x | 215.3 MB | — | PASS |
| `subset.cluster_raw` | `cold` | `bpcells-cell` | 2.072 s | 66.51x | 315.3 MB | amp=0.41x | PASS |
| `subset.cluster_norm_hvg` | `warm` | `bpcells-cell` | 316.9 ms | 5.94x | 0.0 MB | — | PASS |
| `subset.cluster_norm_hvg` | `cold` | `bpcells-cell` | 950.7 ms | 17.83x | 0.0 MB | amp=0.41x | PASS |
| `subset.random_4096` | `warm` | `bpcells-cell` | 2.574 s | 57.24x | 461.8 MB | — | PASS |
| `subset.random_4096` | `cold` | `bpcells-cell` | 2.839 s | 63.13x | 458.1 MB | amp=0.81x | PASS |
| `subset.random_1000` | `warm` | `bpcells-cell` | 409.9 ms | 33.54x | 110.9 MB | — | PASS |
| `subset.random_1000` | `cold` | `bpcells-cell` | 815.3 ms | 66.72x | 111.0 MB | amp=0.20x | PASS |
| `storage.ingest_chunks` | `warm` | `bpcells-feature` | 23.082 s | 2.32x | 0.0 MB | — | PASS |
| `storage.footprint_and_open` | `warm` | `bpcells-feature` | 51.9 ms | 0.03x | 0.0 MB | — | PASS |
| `storage.footprint_and_open` | `cold` | `bpcells-feature` | 76.2 ms | 0.05x | 0.0 MB | amp=0.12x | PASS |
| `batch.epoch_hvg_256` | `warm` | `bpcells-feature` | >=28.654 s | 12.06x | 25.8 MB | — | PASS |
| `batch.epoch_hvg_256` | `cold` | `bpcells-feature` | >=28.733 s | 12.10x | 22.2 MB | amp=0.27x | PASS |
| `batch.epoch_all_4096` | `warm` | `bpcells-feature` | >=52.164 s | 38.35x | 568.1 MB | — | PASS |
| `batch.epoch_all_4096` | `cold` | `bpcells-feature` | >=46.830 s | 34.43x | 519.9 MB | amp=1.00x | PASS |
| `subset.sample_block` | `warm` | `bpcells-feature` | 2.397 s | 45.25x | 624.3 MB | — | PASS |
| `subset.sample_block` | `cold` | `bpcells-feature` | 1.779 s | 33.58x | 257.9 MB | amp=1.00x | PASS |
| `subset.cluster_raw` | `warm` | `bpcells-feature` | 1.575 s | 50.56x | 230.4 MB | — | PASS |
| `subset.cluster_raw` | `cold` | `bpcells-feature` | 2.034 s | 65.31x | 255.5 MB | amp=1.00x | PASS |
| `subset.cluster_norm_hvg` | `warm` | `bpcells-feature` | 88.6 ms | 1.66x | 0.4 MB | — | PASS |
| `subset.cluster_norm_hvg` | `cold` | `bpcells-feature` | 337.4 ms | 6.33x | 0.0 MB | amp=0.27x | PASS |
| `subset.random_4096` | `warm` | `bpcells-feature` | 2.723 s | 60.55x | 415.1 MB | — | PASS |
| `subset.random_4096` | `cold` | `bpcells-feature` | 2.623 s | 58.34x | 508.2 MB | amp=1.00x | PASS |
| `subset.random_1000` | `warm` | `bpcells-feature` | 1.182 s | 96.74x | 145.9 MB | — | PASS |
| `subset.random_1000` | `cold` | `bpcells-feature` | 1.364 s | 111.59x | 156.1 MB | amp=1.00x | PASS |
| `storage.ingest_chunks` | `warm` | `bpcells-cell-h5` | 5.382 s | 0.54x | 0.0 MB | — | PASS |
| `storage.footprint_and_open` | `warm` | `bpcells-cell-h5` | 179.6 ms | 0.11x | 0.0 MB | — | PASS |
| `storage.footprint_and_open` | `cold` | `bpcells-cell-h5` | 230.7 ms | 0.14x | 0.0 MB | amp=0.11x | PASS |
| `batch.epoch_hvg_256` | `warm` | `bpcells-cell-h5` | >=84.340 s | 35.51x | 46.1 MB | — | PASS |
| `batch.epoch_hvg_256` | `cold` | `bpcells-cell-h5` | >=85.151 s | 35.85x | 28.2 MB | amp=0.99x | PASS |
| `batch.epoch_all_4096` | `warm` | `bpcells-cell-h5` | >=72.528 s | 53.32x | 600.6 MB | — | PASS |
| `batch.epoch_all_4096` | `cold` | `bpcells-cell-h5` | >=96.821 s | 71.18x | 615.2 MB | amp=0.99x | PASS |
| `subset.sample_block` | `warm` | `bpcells-cell-h5` | 3.278 s | 61.87x | 456.7 MB | — | PASS |
| `subset.sample_block` | `cold` | `bpcells-cell-h5` | 4.209 s | 79.45x | 322.7 MB | amp=0.81x | PASS |
| `subset.cluster_raw` | `warm` | `bpcells-cell-h5` | 1.868 s | 59.96x | 200.6 MB | — | PASS |
| `subset.cluster_raw` | `cold` | `bpcells-cell-h5` | 4.294 s | 137.86x | 279.5 MB | amp=0.79x | PASS |
| `subset.cluster_norm_hvg` | `warm` | `bpcells-cell-h5` | 956.2 ms | 17.93x | 0.0 MB | — | PASS |
| `subset.cluster_norm_hvg` | `cold` | `bpcells-cell-h5` | 3.031 s | 56.84x | 0.0 MB | amp=0.79x | PASS |
| `subset.random_4096` | `warm` | `bpcells-cell-h5` | 3.908 s | 86.91x | 412.5 MB | — | PASS |
| `subset.random_4096` | `cold` | `bpcells-cell-h5` | 5.777 s | 128.47x | 406.4 MB | amp=0.94x | PASS |
| `subset.random_1000` | `warm` | `bpcells-cell-h5` | 799.6 ms | 65.43x | 97.1 MB | — | PASS |
| `subset.random_1000` | `cold` | `bpcells-cell-h5` | 2.401 s | 196.49x | 111.0 MB | amp=0.55x | PASS |
| `storage.ingest_chunks` | `warm` | `bpcells-feature-h5` | 27.190 s | 2.74x | 0.0 MB | — | PASS |
| `storage.footprint_and_open` | `warm` | `bpcells-feature-h5` | 179.5 ms | 0.11x | 0.0 MB | — | PASS |
| `storage.footprint_and_open` | `cold` | `bpcells-feature-h5` | 230.6 ms | 0.14x | 0.0 MB | amp=0.13x | PASS |
| `batch.epoch_hvg_256` | `warm` | `bpcells-feature-h5` | >=303.748 s | 127.89x | 49.7 MB | — | PASS |
| `batch.epoch_hvg_256` | `cold` | `bpcells-feature-h5` | >=295.215 s | 124.30x | 39.2 MB | amp=0.51x | PASS |
| `batch.epoch_all_4096` | `warm` | `bpcells-feature-h5` | >=89.168 s | 65.55x | 740.4 MB | — | PASS |
| `batch.epoch_all_4096` | `cold` | `bpcells-feature-h5` | >=94.519 s | 69.49x | 665.3 MB | amp=0.99x | PASS |
| `subset.sample_block` | `warm` | `bpcells-feature-h5` | 3.048 s | 57.54x | 625.9 MB | — | PASS |
| `subset.sample_block` | `cold` | `bpcells-feature-h5` | 4.159 s | 78.50x | 304.3 MB | amp=0.99x | PASS |
| `subset.cluster_raw` | `warm` | `bpcells-feature-h5` | 2.183 s | 70.08x | 234.4 MB | — | PASS |
| `subset.cluster_raw` | `cold` | `bpcells-feature-h5` | 4.473 s | 143.61x | 269.1 MB | amp=0.99x | PASS |
| `subset.cluster_norm_hvg` | `warm` | `bpcells-feature-h5` | 626.7 ms | 11.75x | 0.0 MB | — | PASS |
| `subset.cluster_norm_hvg` | `cold` | `bpcells-feature-h5` | 1.742 s | 32.66x | 0.0 MB | amp=0.51x | PASS |
| `subset.random_4096` | `warm` | `bpcells-feature-h5` | 3.782 s | 84.11x | 466.4 MB | — | PASS |
| `subset.random_4096` | `cold` | `bpcells-feature-h5` | 4.740 s | 105.41x | 459.2 MB | amp=0.99x | PASS |
| `subset.random_1000` | `warm` | `bpcells-feature-h5` | 1.763 s | 144.24x | 117.7 MB | — | PASS |
| `subset.random_1000` | `cold` | `bpcells-feature-h5` | 3.526 s | 288.55x | 12.2 MB | amp=0.99x | PASS |

### 2.3 Tier A — GPU Batch Loading & PyTorch Training (`gpu_loader.*`, `gpu_train.*`)

| Operation | System | Throughput (`cells/s`) | Step/Batch Median | `device B/nnz` | Peak GPU VRAM | PCIe H2D/Batch | Verified |
|---|---|---:|---:|---:|---:|---:|:---:|
| `gpu_loader.dense_hvg_256` | `csr-mem` | 151,725 | 0.23 ms | 0.00 | 3.9 MB | 2.05 MB | PASS |
| `gpu_loader.dense_hvg_4096` | `csr-mem` | 109,699 | 2.76 ms | 0.00 | 64.0 MB | 32.77 MB | PASS |
| `gpu_loader.dense_all_4096` | `csr-mem` | 12,328 | 80.51 ms | 0.00 | 1893.9 MB | 992.97 MB | PASS |
| `gpu_loader.sparse_csr_4096` | `csr-mem` | 21,291 | 61.38 ms | 0.00 | 208.3 MB | 0.00 MB | PASS |
| `gpu_loader.tokens_4096` | `csr-mem` | 55,097 | 2.81 ms | 0.00 | 48.0 MB | 33.57 MB | PASS |
| `gpu_train.count_vae_epoch` | `csr-mem` | 122,545 | 18.49 ms | 0.00 | 704.0 MB | 32.77 MB | PASS |
| `gpu_train.token_transformer` | `csr-mem` | 161 | 795.17 ms | 0.00 | 16435.9 MB | 1.05 MB | PASS |
| `gpu_loader.dense_hvg_256` | `cscm-h5ad` | 502,408 | 0.03 ms | 0.79 | 259.3 MB | 0.00 MB | PASS |
| `gpu_loader.dense_hvg_4096` | `cscm-h5ad` | 3,667,591 | 0.51 ms | 0.79 | 447.8 MB | 0.00 MB | PASS |
| `gpu_loader.dense_hvg_4096_stream` | `cscm-h5ad` | 1,476,126 | 0.49 ms | 0.00 | 676.1 MB | 10.34 MB | PASS |
| `gpu_loader.dense_all_4096` | `cscm-h5ad` | 557,559 | 6.80 ms | 0.79 | 6317.8 MB | 0.00 MB | PASS |
| `gpu_loader.sparse_csr_4096` | `cscm-h5ad` | 1,770,891 | 0.03 ms | 0.79 | 7146.3 MB | 0.00 MB | PASS |
| `gpu_loader.tokens_4096` | `cscm-h5ad` | 2,215,758 | 0.03 ms | 0.79 | 7146.3 MB | 0.00 MB | PASS |
| `gpu_train.count_vae_epoch` | `cscm-h5ad` | 239,033 | 17.02 ms | 0.78 | 8360.8 MB | 0.00 MB | PASS |
| `gpu_loader.dense_hvg_256` | `cscm-zarr` | 498,106 | 0.03 ms | 0.79 | 7346.8 MB | 0.00 MB | PASS |
| `gpu_loader.dense_hvg_4096` | `cscm-zarr` | 3,660,187 | 0.51 ms | 0.79 | 7535.3 MB | 0.00 MB | PASS |
| `gpu_loader.dense_hvg_4096_stream` | `cscm-zarr` | 1,442,529 | 0.50 ms | 0.00 | 7763.6 MB | 10.34 MB | PASS |
| `gpu_loader.dense_all_4096` | `cscm-zarr` | 556,559 | 6.81 ms | 0.79 | 13405.3 MB | 0.00 MB | PASS |
| `gpu_loader.sparse_csr_4096` | `cscm-zarr` | 1,865,844 | 0.03 ms | 0.79 | 13405.3 MB | 0.00 MB | PASS |
| `gpu_loader.tokens_4096` | `cscm-zarr` | 2,207,794 | 0.03 ms | 0.79 | 13405.3 MB | 0.00 MB | PASS |
| `gpu_train.count_vae_epoch` | `cscm-zarr` | 236,915 | 17.09 ms | 0.78 | 14923.8 MB | 0.00 MB | PASS |
| `gpu_loader.dense_hvg_256` | `csr-h5ad` | 6,986 | 0.29 ms | 0.00 | 13596.9 MB | 2.05 MB | PASS |
| `gpu_loader.dense_hvg_4096` | `csr-h5ad` | 8,043 | 2.81 ms | 0.00 | 13657.0 MB | 32.77 MB | PASS |
| `gpu_loader.dense_all_4096` | `csr-h5ad` | 4,460 | 80.53 ms | 0.00 | 15487.0 MB | 992.97 MB | PASS |
| `gpu_train.count_vae_epoch` | `csr-h5ad` | 7,735 | 529.34 ms | 0.00 | 14957.3 MB | 32.77 MB | PASS |
| `gpu_train.token_transformer` | `cscm-h5ad` | 164 | 779.39 ms | 0.78 | 16696.3 MB | 0.00 MB | PASS |
| `gpu_train.token_transformer` | `cscm-zarr` | 164 | 781.59 ms | 0.78 | 16696.3 MB | 0.00 MB | PASS |

### 2.4 Tier B — Tie-Breakers (`curation.*`, `stats.*`, `linalg.*`, `transforms.*`, `de.*`)

| Operation | Mode | System | Median Time | vs `csr-mem` | Peak Working RAM | Key Diagnostic / Guardrail | Verified |
|---|---:|---|---:|---:|---:|---|:---:|
| `curation.shuffle_subset_80pct` | `warm` | `csr-mem` | 6.952 s | 1.00x | 4014.1 MB | — | PASS |
| `curation.concat_8_shards_union` | `warm` | `csr-mem` | 24.697 s | 1.00x | 7136.3 MB | — | PASS |
| `curation.sort_by_condition` | `warm` | `csr-mem` | 9.684 s | 1.00x | 5009.5 MB | — | PASS |
| `stats.subset_0p1pct_raw` | `warm` | `csr-mem` | 1.255 s | 1.00x | 22.4 MB | prop=0.176 | PASS |
| `stats.subset_0p1pct_norm` | `warm` | `csr-mem` | 6.69 ms | 1.00x | 0.0 MB | prop=0.007 | PASS |
| `stats.subset_cluster_norm` | `warm` | `csr-mem` | 69.8 ms | 1.00x | 121.7 MB | prop=0.068 | PASS |
| `linalg.spmm_right_all_64` | `warm` | `csr-mem` | >=10.000 s | 1.00x | 2556.7 MB | R/L=1.00, norm/raw=1.00x | — |
| `linalg.spmm_left_all_64` | `warm` | `csr-mem` | >=10.000 s | 1.00x | 2556.8 MB | R/L=1.00 | — |
| `linalg.spmm_left_subset_0p1pct` | `warm` | `csr-mem` | 23.4 ms | 1.00x | 0.0 MB | prop=0.002 | PASS |
| `linalg.spmm_left_subset_cluster` | `warm` | `csr-mem` | 420.4 ms | 1.00x | 158.5 MB | prop=0.042 | PASS |
| `linalg.pca_hvg_50` | `warm` | `csr-mem` | 3.043 s | 1.00x | 2080.0 MB | cos=1.00000, cos=1.00000>=0.999 | PASS |
| `linalg.pathway_scores_512` | `warm` | `csr-mem` | >=10.000 s | 1.00x | 2898.6 MB | — | — |
| `transforms.tfidf_spmm_64` | `warm` | `csr-mem` | >=10.000 s | 1.00x | 2556.8 MB | — | — |
| `transforms.tfidf_pca_50` | `warm` | `csr-mem` | 2.912 s | 1.00x | 1218.6 MB | cos=1.00000, tfidf_build=7.214 s (+2630 MB), cos=1.00000>=0.999 | PASS |
| `transforms.control_subtract_spmm_64` | `warm` | `csr-mem` | >=10.000 s | 1.00x | 2507.9 MB | — | — |
| `transforms.control_subtract_batch_hvg` | `warm` | `csr-mem` | 418.3 ms | 1.00x | 0.0 MB | producer=390.7 ms | PASS |
| `transforms.zscore_spmm_64` | `warm` | `csr-mem` | >=10.000 s | 1.00x | 2612.0 MB | — | — |
| `transforms.zscore_batch_hvg` | `warm` | `csr-mem` | 429.1 ms | 1.00x | 0.0 MB | producer=404.4 ms, scale_hvg=763 MB | PASS |
| `de.wilcoxon_cluster_vs_rest` | `warm` | `csr-mem` | 6.101 s | 1.00x | 1186.8 MB | — | PASS |
| `curation.shuffle_subset_80pct` | `warm` | `cscm-h5ad` | 924.9 ms | 0.13x | 442.0 MB | — | PASS |
| `curation.concat_8_shards_union` | `warm` | `cscm-h5ad` | 2.590 s | 0.10x | 549.6 MB | — | PASS |
| `curation.sort_by_condition` | `warm` | `cscm-h5ad` | 838.5 ms | 0.09x | 245.0 MB | — | PASS |
| `stats.subset_0p1pct_raw` | `warm` | `cscm-h5ad` | 7.19 ms | 0.01x | 0.0 MB | prop=0.010 | PASS |
| `stats.subset_0p1pct_norm` | `warm` | `cscm-h5ad` | 7.61 ms | 1.14x | 0.0 MB | prop=0.036 | PASS |
| `stats.subset_cluster_norm` | `warm` | `cscm-h5ad` | 17.2 ms | 0.25x | 0.5 MB | prop=0.081 | PASS |
| `linalg.spmm_right_all_64` | `warm` | `cscm-h5ad` | 399.0 ms | 0.04x | 0.0 MB | R/L=0.78, norm/raw=1.14x | PASS |
| `linalg.spmm_left_all_64` | `warm` | `cscm-h5ad` | 510.0 ms | 0.05x | 0.0 MB | R/L=0.78 | PASS |
| `linalg.spmm_left_subset_0p1pct` | `warm` | `cscm-h5ad` | 7.62 ms | 0.33x | 0.0 MB | prop=0.015 | PASS |
| `linalg.spmm_left_subset_cluster` | `warm` | `cscm-h5ad` | 20.9 ms | 0.05x | 0.0 MB | prop=0.041 | PASS |
| `linalg.pca_hvg_50` | `warm` | `cscm-h5ad` | 1.629 s | 0.54x | 170.0 MB | cos=1.00000, cos=1.00000>=0.999 | PASS |
| `linalg.pathway_scores_512` | `warm` | `cscm-h5ad` | 693.7 ms | 0.07x | 0.0 MB | — | PASS |
| `transforms.tfidf_spmm_64` | `warm` | `cscm-h5ad` | 1.225 s | 0.12x | 0.0 MB | — | PASS |
| `transforms.tfidf_pca_50` | `warm` | `cscm-h5ad` | 1.529 s | 0.53x | 161.6 MB | cos=1.00000, cos=1.00000>=0.999 | PASS |
| `transforms.control_subtract_spmm_64` | `warm` | `cscm-h5ad` | 704.8 ms | 0.07x | 151.7 MB | — | PASS |
| `transforms.control_subtract_batch_hvg` | `warm` | `cscm-h5ad` | 250.1 ms | 0.60x | 0.0 MB | producer=220.4 ms | PASS |
| `transforms.control_subtract_batch_hvg` | `cold` | `cscm-h5ad` | 2.567 s | 6.14x | 0.0 MB | amp=0.97x | PASS |
| `transforms.zscore_spmm_64` | `warm` | `cscm-h5ad` | 711.3 ms | 0.07x | 122.1 MB | — | PASS |
| `transforms.zscore_batch_hvg` | `warm` | `cscm-h5ad` | 267.7 ms | 0.62x | 0.0 MB | producer=238.6 ms | PASS |
| `transforms.zscore_batch_hvg` | `cold` | `cscm-h5ad` | 2.516 s | 5.86x | 0.0 MB | amp=0.97x | PASS |
| `de.wilcoxon_cluster_vs_rest` | `warm` | `cscm-h5ad` | 2.015 s | 0.33x | 1099.9 MB | — | PASS |
| `curation.shuffle_subset_80pct` | `warm` | `cscm-zarr` | 1.108 s | 0.16x | 445.8 MB | — | PASS |
| `curation.concat_8_shards_union` | `warm` | `cscm-zarr` | 2.946 s | 0.12x | 606.6 MB | — | PASS |
| `curation.sort_by_condition` | `warm` | `cscm-zarr` | 1.166 s | 0.12x | 249.0 MB | — | PASS |
| `stats.subset_0p1pct_raw` | `warm` | `cscm-zarr` | 7.56 ms | 0.01x | 0.0 MB | prop=0.011 | PASS |
| `stats.subset_0p1pct_norm` | `warm` | `cscm-zarr` | 7.59 ms | 1.13x | 0.0 MB | prop=0.036 | PASS |
| `stats.subset_cluster_norm` | `warm` | `cscm-zarr` | 17.1 ms | 0.24x | 0.0 MB | prop=0.080 | PASS |
| `linalg.spmm_right_all_64` | `warm` | `cscm-zarr` | 372.3 ms | 0.04x | 0.0 MB | R/L=0.73, norm/raw=1.09x | PASS |
| `linalg.spmm_left_all_64` | `warm` | `cscm-zarr` | 507.7 ms | 0.05x | 0.0 MB | R/L=0.73 | PASS |
| `linalg.spmm_left_subset_0p1pct` | `warm` | `cscm-zarr` | 7.55 ms | 0.32x | 0.0 MB | prop=0.015 | PASS |
| `linalg.spmm_left_subset_cluster` | `warm` | `cscm-zarr` | 20.6 ms | 0.05x | 0.0 MB | prop=0.041 | PASS |
| `linalg.pca_hvg_50` | `warm` | `cscm-zarr` | 1.548 s | 0.51x | 163.2 MB | cos=1.00000, cos=1.00000>=0.999 | PASS |
| `linalg.pathway_scores_512` | `warm` | `cscm-zarr` | 689.0 ms | 0.07x | 0.0 MB | — | PASS |
| `transforms.tfidf_spmm_64` | `warm` | `cscm-zarr` | 1.233 s | 0.12x | 0.0 MB | — | PASS |
| `transforms.tfidf_pca_50` | `warm` | `cscm-zarr` | 1.546 s | 0.53x | 163.2 MB | cos=1.00000, cos=1.00000>=0.999 | PASS |
| `transforms.control_subtract_spmm_64` | `warm` | `cscm-zarr` | 664.6 ms | 0.07x | 122.1 MB | — | PASS |
| `transforms.control_subtract_batch_hvg` | `warm` | `cscm-zarr` | 257.5 ms | 0.62x | 0.0 MB | producer=219.7 ms | PASS |
| `transforms.control_subtract_batch_hvg` | `cold` | `cscm-zarr` | >=26.938 s | 64.41x | 0.0 MB | amp=1.00x | PASS |
| `transforms.zscore_spmm_64` | `warm` | `cscm-zarr` | 675.3 ms | 0.07x | 122.1 MB | — | PASS |
| `transforms.zscore_batch_hvg` | `warm` | `cscm-zarr` | 271.6 ms | 0.63x | 0.0 MB | producer=234.3 ms | PASS |
| `transforms.zscore_batch_hvg` | `cold` | `cscm-zarr` | >=27.246 s | 63.49x | 0.0 MB | amp=1.00x | PASS |
| `de.wilcoxon_cluster_vs_rest` | `warm` | `cscm-zarr` | 2.027 s | 0.33x | 1098.5 MB | — | PASS |
| `transforms.control_subtract_batch_hvg` | `warm` | `csr-gather` | 151.4 ms | 0.36x | 0.0 MB | producer=126.1 ms | PASS |
| `transforms.zscore_batch_hvg` | `warm` | `csr-gather` | 162.5 ms | 0.38x | 0.0 MB | producer=136.4 ms, scale_hvg=763 MB | PASS |
| `curation.shuffle_subset_80pct` | `warm` | `csr-h5ad` | 15.829 s | 2.28x | 3986.5 MB | — | PASS |
| `curation.concat_8_shards_union` | `warm` | `csr-h5ad` | 19.309 s | 0.78x | 285.2 MB | — | PASS |
| `curation.sort_by_condition` | `warm` | `csr-h5ad` | 10.496 s | 1.08x | 5013.3 MB | — | PASS |
| `stats.subset_0p1pct_raw` | `warm` | `csr-h5ad` | 6.64 ms | 0.01x | 0.0 MB | prop=0.001 | PASS |
| `stats.subset_0p1pct_norm` | `warm` | `csr-h5ad` | 6.59 ms | 0.99x | 0.0 MB | prop=0.061 | PASS |
| `stats.subset_cluster_norm` | `warm` | `csr-h5ad` | 48.6 ms | 0.70x | 0.0 MB | prop=0.453 | PASS |
| `linalg.spmm_right_all_64` | `warm` | `csr-h5ad` | >=10.000 s | 1.00x | 2556.8 MB | R/L=1.00, norm/raw=1.00x | — |
| `linalg.spmm_left_all_64` | `warm` | `csr-h5ad` | >=10.000 s | 1.00x | 2537.4 MB | R/L=1.00 | — |
| `linalg.spmm_left_subset_0p1pct` | `warm` | `csr-h5ad` | 20.7 ms | 0.89x | 0.0 MB | prop=0.002 | PASS |
| `linalg.spmm_left_subset_cluster` | `warm` | `csr-h5ad` | 415.3 ms | 0.99x | 181.6 MB | prop=0.042 | PASS |
| `linalg.pca_hvg_50` | `warm` | `csr-h5ad` | 2.894 s | 0.95x | 1431.2 MB | cos=1.00000, cos=1.00000>=0.999 | PASS |
| `linalg.pathway_scores_512` | `warm` | `csr-h5ad` | >=10.000 s | 1.00x | 3093.8 MB | — | — |
| `transforms.tfidf_spmm_64` | `warm` | `csr-h5ad` | >=10.000 s | 1.00x | 2556.8 MB | — | — |
| `transforms.tfidf_pca_50` | `warm` | `csr-h5ad` | 2.958 s | 1.02x | 1357.0 MB | cos=1.00000, tfidf_build=7.251 s (+2630 MB), cos=1.00000>=0.999 | PASS |
| `transforms.control_subtract_spmm_64` | `warm` | `csr-h5ad` | >=10.000 s | 1.00x | 2507.9 MB | — | — |
| `transforms.control_subtract_batch_hvg` | `warm` | `csr-h5ad` | >=66.911 s | 159.98x | 2505.9 MB | — | PASS |
| `transforms.control_subtract_batch_hvg` | `cold` | `csr-h5ad` | >=87.682 s | 209.64x | 2505.9 MB | amp=0.50x | PASS |
| `transforms.zscore_spmm_64` | `warm` | `csr-h5ad` | >=10.000 s | 1.00x | 2556.8 MB | — | — |
| `transforms.zscore_batch_hvg` | `warm` | `csr-h5ad` | >=67.090 s | 156.35x | 2505.9 MB | scale_hvg=763 MB | PASS |
| `transforms.zscore_batch_hvg` | `cold` | `csr-h5ad` | >=87.911 s | 204.87x | 2505.9 MB | amp=0.50x, scale_hvg=763 MB | PASS |
| `de.wilcoxon_cluster_vs_rest` | `warm` | `csr-h5ad` | 6.057 s | 0.99x | 1272.2 MB | — | PASS |
| `curation.shuffle_subset_80pct` | `warm` | `csr-zarr` | 104.683 s | 15.06x | 5156.8 MB | — | PASS |
| `curation.concat_8_shards_union` | `warm` | `csr-zarr` | 14.495 s | 0.59x | 157.4 MB | — | PASS |
| `curation.sort_by_condition` | `warm` | `csr-zarr` | 14.106 s | 1.46x | 5014.5 MB | — | PASS |
| `stats.subset_0p1pct_raw` | `warm` | `csr-zarr` | 6.63 ms | 0.01x | 0.0 MB | prop=0.001 | PASS |
| `stats.subset_0p1pct_norm` | `warm` | `csr-zarr` | 6.60 ms | 0.99x | 0.0 MB | prop=0.066 | PASS |
| `stats.subset_cluster_norm` | `warm` | `csr-zarr` | 57.9 ms | 0.83x | 43.5 MB | prop=0.576 | PASS |
| `linalg.spmm_right_all_64` | `warm` | `csr-zarr` | >=10.000 s | 1.00x | 2556.8 MB | R/L=1.00, norm/raw=1.00x | — |
| `linalg.spmm_left_all_64` | `warm` | `csr-zarr` | >=10.000 s | 1.00x | 2515.1 MB | R/L=1.00 | — |
| `linalg.spmm_left_subset_0p1pct` | `warm` | `csr-zarr` | 21.8 ms | 0.93x | 0.0 MB | prop=0.002 | PASS |
| `linalg.spmm_left_subset_cluster` | `warm` | `csr-zarr` | 430.2 ms | 1.02x | 181.6 MB | prop=0.043 | PASS |
| `linalg.pca_hvg_50` | `warm` | `csr-zarr` | 2.889 s | 0.95x | 1482.9 MB | cos=1.00000, cos=1.00000>=0.999 | PASS |
| `linalg.pathway_scores_512` | `warm` | `csr-zarr` | >=10.000 s | 1.00x | 3093.8 MB | — | — |
| `transforms.tfidf_spmm_64` | `warm` | `csr-zarr` | >=10.000 s | 1.00x | 2556.8 MB | — | — |
| `transforms.tfidf_pca_50` | `warm` | `csr-zarr` | 2.926 s | 1.00x | 1315.6 MB | cos=1.00000, tfidf_build=7.228 s (+2630 MB), cos=1.00000>=0.999 | PASS |
| `transforms.control_subtract_spmm_64` | `warm` | `csr-zarr` | >=10.000 s | 1.00x | 2507.9 MB | — | — |
| `transforms.control_subtract_batch_hvg` | `warm` | `csr-zarr` | >=12.959 s | 30.98x | 0.0 MB | — | PASS |
| `transforms.control_subtract_batch_hvg` | `cold` | `csr-zarr` | >=15.347 s | 36.69x | 0.0 MB | amp=0.50x | PASS |
| `transforms.zscore_spmm_64` | `warm` | `csr-zarr` | >=10.000 s | 1.00x | 2556.8 MB | — | — |
| `transforms.zscore_batch_hvg` | `warm` | `csr-zarr` | >=13.022 s | 30.35x | 0.0 MB | scale_hvg=763 MB | PASS |
| `transforms.zscore_batch_hvg` | `cold` | `csr-zarr` | >=15.457 s | 36.02x | 0.0 MB | amp=0.50x, scale_hvg=763 MB | PASS |
| `de.wilcoxon_cluster_vs_rest` | `warm` | `csr-zarr` | 6.050 s | 0.99x | 800.1 MB | — | PASS |
| `curation.shuffle_subset_80pct` | `warm` | `csc-mem` | 8.649 s | 1.24x | 4012.1 MB | — | PASS |
| `curation.concat_8_shards_union` | `warm` | `csc-mem` * | 9.598 s | 0.39x | 6840.0 MB | — | PASS |
| `curation.sort_by_condition` | `warm` | `csc-mem` | 33.049 s | 3.41x | 5011.6 MB | — | PASS |
| `stats.subset_0p1pct_raw` | `warm` | `csc-mem` | 1.502 s | 1.20x | 37.4 MB | prop=0.222 | PASS |
| `stats.subset_0p1pct_norm` | `warm` | `csc-mem` | 602.6 ms | 90.11x | 0.0 MB | prop=1.164 | PASS |
| `stats.subset_cluster_norm` | `warm` | `csc-mem` | 854.5 ms | 12.24x | 106.9 MB | prop=1.651 | PASS |
| `linalg.spmm_right_all_64` | `warm` | `csc-mem` | >=10.000 s | 1.00x | 2556.8 MB | R/L=1.00, norm/raw=1.00x | — |
| `linalg.spmm_left_all_64` | `warm` | `csc-mem` | >=10.000 s | 1.00x | 2556.8 MB | R/L=1.00 | — |
| `linalg.spmm_left_subset_0p1pct` | `warm` | `csc-mem` | 609.2 ms | 26.06x | 0.0 MB | prop=0.061 | PASS |
| `linalg.spmm_left_subset_cluster` | `warm` | `csc-mem` | 1.019 s | 2.42x | 44.4 MB | prop=0.102 | PASS |
| `linalg.pca_hvg_50` | `warm` | `csc-mem` | 2.428 s | 0.80x | 2242.8 MB | cos=1.00000, cos=1.00000>=0.999 | PASS |
| `linalg.pathway_scores_512` | `warm` | `csc-mem` | >=10.000 s | 1.00x | 3093.7 MB | — | — |
| `transforms.tfidf_spmm_64` | `warm` | `csc-mem` | >=10.000 s | 1.00x | 2507.9 MB | — | — |
| `transforms.tfidf_pca_50` | `warm` | `csc-mem` | 2.257 s | 0.78x | 1144.7 MB | cos=1.00000, tfidf_build=7.217 s (+2630 MB), cos=1.00000>=0.999 | PASS |
| `transforms.control_subtract_spmm_64` | `warm` | `csc-mem` | >=10.000 s | 1.00x | 2507.9 MB | — | — |
| `transforms.control_subtract_batch_hvg` | `warm` | `csc-mem` | >=41.044 s | 98.13x | 0.0 MB | — | PASS |
| `transforms.zscore_spmm_64` | `warm` | `csc-mem` | >=10.000 s | 1.00x | 2556.8 MB | — | — |
| `transforms.zscore_batch_hvg` | `warm` | `csc-mem` | >=41.022 s | 95.60x | 0.0 MB | scale_hvg=763 MB | PASS |
| `de.wilcoxon_cluster_vs_rest` | `warm` | `csc-mem` | 6.786 s | 1.11x | 1755.5 MB | — | PASS |
| `curation.shuffle_subset_80pct` | `warm` | `csc-h5ad` | 26.178 s | 3.77x | 6538.0 MB | — | PASS |
| `curation.concat_8_shards_union` | `warm` | `csc-h5ad` * | 11.663 s | 0.47x | 6657.3 MB | — | PASS |
| `curation.sort_by_condition` | `warm` | `csc-h5ad` | 33.661 s | 3.48x | 5011.4 MB | — | PASS |
| `stats.subset_0p1pct_raw` | `warm` | `csc-h5ad` | 642.4 ms | 0.51x | 0.0 MB | prop=0.095 | PASS |
| `stats.subset_0p1pct_norm` | `warm` | `csc-h5ad` | 606.5 ms | 90.69x | 0.0 MB | prop=10.548 | PASS |
| `stats.subset_cluster_norm` | `warm` | `csc-h5ad` | 844.2 ms | 12.09x | 52.1 MB | prop=14.682 | PASS |
| `linalg.spmm_right_all_64` | `warm` | `csc-h5ad` | >=10.000 s | 1.00x | 2556.8 MB | R/L=1.00, norm/raw=1.00x | — |
| `linalg.spmm_left_all_64` | `warm` | `csc-h5ad` | >=10.000 s | 1.00x | 2556.8 MB | R/L=1.00 | — |
| `linalg.spmm_left_subset_0p1pct` | `warm` | `csc-h5ad` | 610.3 ms | 26.10x | 0.0 MB | prop=0.061 | PASS |
| `linalg.spmm_left_subset_cluster` | `warm` | `csc-h5ad` | 1.013 s | 2.41x | 67.4 MB | prop=0.101 | PASS |
| `linalg.pca_hvg_50` | `warm` | `csc-h5ad` | 2.202 s | 0.72x | 1122.7 MB | cos=1.00000, cos=1.00000>=0.999 | PASS |
| `linalg.pathway_scores_512` | `warm` | `csc-h5ad` | >=10.000 s | 1.00x | 3093.1 MB | — | — |
| `transforms.tfidf_spmm_64` | `warm` | `csc-h5ad` | >=10.000 s | 1.00x | 2507.9 MB | — | — |
| `transforms.tfidf_pca_50` | `warm` | `csc-h5ad` | 2.264 s | 0.78x | 1445.8 MB | cos=1.00000, tfidf_build=7.143 s (+2630 MB), cos=1.00000>=0.999 | PASS |
| `transforms.control_subtract_spmm_64` | `warm` | `csc-h5ad` | >=10.000 s | 1.00x | 2507.9 MB | — | — |
| `transforms.control_subtract_batch_hvg` | `warm` | `csc-h5ad` | >=69.141 s | 165.31x | 2505.9 MB | — | PASS |
| `transforms.control_subtract_batch_hvg` | `cold` | `csc-h5ad` | >=92.956 s | 222.25x | 2536.8 MB | amp=0.50x | PASS |
| `transforms.zscore_spmm_64` | `warm` | `csc-h5ad` | >=10.000 s | 1.00x | 2556.8 MB | — | — |
| `transforms.zscore_batch_hvg` | `warm` | `csc-h5ad` | >=69.212 s | 161.29x | 2505.9 MB | scale_hvg=763 MB | PASS |
| `transforms.zscore_batch_hvg` | `cold` | `csc-h5ad` | >=92.768 s | 216.19x | 2506.0 MB | amp=0.50x, scale_hvg=763 MB | PASS |
| `de.wilcoxon_cluster_vs_rest` | `warm` | `csc-h5ad` | 6.687 s | 1.10x | 1061.3 MB | — | PASS |
| `curation.shuffle_subset_80pct` | `warm` | `csc-zarr` | 28.453 s | 4.09x | 7476.8 MB | — | PASS |
| `curation.concat_8_shards_union` | `warm` | `csc-zarr` * | 14.914 s | 0.60x | 7608.5 MB | — | PASS |
| `curation.sort_by_condition` | `warm` | `csc-zarr` | 34.573 s | 3.57x | 5015.0 MB | — | PASS |
| `stats.subset_0p1pct_raw` | `warm` | `csc-zarr` | 641.2 ms | 0.51x | 0.0 MB | prop=0.095 | PASS |
| `stats.subset_0p1pct_norm` | `warm` | `csc-zarr` | 605.1 ms | 90.48x | 0.0 MB | prop=18.320 | PASS |
| `stats.subset_cluster_norm` | `warm` | `csc-zarr` | 846.1 ms | 12.12x | 63.2 MB | prop=25.619 | PASS |
| `linalg.spmm_right_all_64` | `warm` | `csc-zarr` | >=10.000 s | 1.00x | 2556.8 MB | R/L=1.00, norm/raw=1.00x | — |
| `linalg.spmm_left_all_64` | `warm` | `csc-zarr` | >=10.000 s | 1.00x | 2556.8 MB | R/L=1.00 | — |
| `linalg.spmm_left_subset_0p1pct` | `warm` | `csc-zarr` | 610.2 ms | 26.10x | 0.0 MB | prop=0.061 | PASS |
| `linalg.spmm_left_subset_cluster` | `warm` | `csc-zarr` | 1.018 s | 2.42x | 67.4 MB | prop=0.102 | PASS |
| `linalg.pca_hvg_50` | `warm` | `csc-zarr` | 2.238 s | 0.74x | 1269.2 MB | cos=1.00000, cos=1.00000>=0.999 | PASS |
| `linalg.pathway_scores_512` | `warm` | `csc-zarr` | >=10.000 s | 1.00x | 3093.8 MB | — | — |
| `transforms.tfidf_spmm_64` | `warm` | `csc-zarr` | >=10.000 s | 1.00x | 2507.9 MB | — | — |
| `transforms.tfidf_pca_50` | `warm` | `csc-zarr` | 2.256 s | 0.77x | 1103.3 MB | cos=1.00000, tfidf_build=7.183 s (+2630 MB), cos=1.00000>=0.999 | PASS |
| `transforms.control_subtract_spmm_64` | `warm` | `csc-zarr` | >=10.000 s | 1.00x | 2507.9 MB | — | — |
| `transforms.control_subtract_batch_hvg` | `warm` | `csc-zarr` | >=223.836 s | 535.17x | 3459.3 MB | — | PASS |
| `transforms.control_subtract_batch_hvg` | `cold` | `csc-zarr` | >=274.304 s | 655.83x | 3457.3 MB | amp=0.50x | PASS |
| `transforms.zscore_spmm_64` | `warm` | `csc-zarr` | >=10.000 s | 1.00x | 2586.2 MB | — | — |
| `transforms.zscore_batch_hvg` | `warm` | `csc-zarr` | >=223.387 s | 520.58x | 3459.3 MB | scale_hvg=763 MB | PASS |
| `transforms.zscore_batch_hvg` | `cold` | `csc-zarr` | >=274.711 s | 640.18x | 3459.3 MB | amp=0.50x, scale_hvg=763 MB | PASS |
| `de.wilcoxon_cluster_vs_rest` | `warm` | `csc-zarr` | 6.666 s | 1.09x | 926.4 MB | — | PASS |
| `curation.shuffle_subset_80pct` | `warm` | `bpcells-cell` | 4.798 s | 0.69x | 0.3 MB | — | PASS |
| `curation.concat_8_shards_union` | `warm` | `bpcells-cell` * | 5.653 s | 0.23x | 3100.0 MB | — | PASS |
| `curation.sort_by_condition` | `warm` | `bpcells-cell` | 5.533 s | 0.57x | 6.8 MB | — | PASS |
| `stats.subset_0p1pct_raw` | `warm` | `bpcells-cell` | 19.6 ms | 0.02x | 0.0 MB | prop=0.018 | PASS |
| `stats.subset_0p1pct_norm` | `warm` | `bpcells-cell` | 20.6 ms | 3.08x | 0.0 MB | prop=0.022 | PASS |
| `stats.subset_cluster_norm` | `warm` | `bpcells-cell` | 173.5 ms | 2.49x | 0.0 MB | prop=0.189 | PASS |
| `linalg.spmm_right_all_64` | `warm` | `bpcells-cell` | 1.742 s | 0.17x | 264.8 MB | R/L=0.39, norm/raw=1.40x | PASS |
| `linalg.spmm_left_all_64` | `warm` | `bpcells-cell` | 4.452 s | 0.45x | 2435.3 MB | R/L=0.39 | PASS |
| `linalg.spmm_left_subset_0p1pct` | `warm` | `bpcells-cell` | 90.1 ms | 3.85x | 59.1 MB | prop=0.020 | PASS |
| `linalg.spmm_left_subset_cluster` | `warm` | `bpcells-cell` | 534.1 ms | 1.27x | 59.1 MB | prop=0.120 | PASS |
| `linalg.pca_hvg_50` | `warm` | `bpcells-cell` * | 6.488 s | 2.13x | 422.2 MB | cos=1.00000, cos=1.00000>=0.999 | PASS |
| `linalg.pathway_scores_512` | `warm` | `bpcells-cell` | >=10.000 s | 1.00x | 1842.1 MB | — | — |
| `transforms.tfidf_spmm_64` | `warm` | `bpcells-cell` | 2.008 s | 0.20x | 68.1 MB | — | PASS |
| `transforms.tfidf_pca_50` | `warm` | `bpcells-cell` * | 6.599 s | 2.27x | 409.3 MB | cos=1.00000, cos=1.00000>=0.999 | PASS |
| `transforms.control_subtract_spmm_64` | `warm` | `bpcells-cell` | 1.948 s | 0.19x | 136.6 MB | — | PASS |
| `transforms.control_subtract_batch_hvg` | `warm` | `bpcells-cell` | 3.183 s | 7.61x | 44.8 MB | — | PASS |
| `transforms.control_subtract_batch_hvg` | `cold` | `bpcells-cell` | 6.360 s | 15.21x | 0.0 MB | amp=0.97x | PASS |
| `transforms.zscore_spmm_64` | `warm` | `bpcells-cell` | 3.093 s | 0.31x | 1028.9 MB | — | PASS |
| `transforms.zscore_batch_hvg` | `warm` | `bpcells-cell` | 3.108 s | 7.24x | 40.5 MB | — | PASS |
| `transforms.zscore_batch_hvg` | `cold` | `bpcells-cell` | 6.468 s | 15.07x | 0.0 MB | amp=0.97x | PASS |
| `de.wilcoxon_cluster_vs_rest` | `warm` | `bpcells-cell` * | >=2948.975 s | 483.34x | 958.7 MB | — | PASS |
| `curation.shuffle_subset_80pct` | `warm` | `bpcells-feature` | 18.872 s | 2.71x | 1024.5 MB | — | PASS |
| `curation.concat_8_shards_union` | `warm` | `bpcells-feature` * | 94.517 s | 3.83x | 6879.9 MB | — | PASS |
| `curation.sort_by_condition` | `warm` | `bpcells-feature` | 23.025 s | 2.38x | 1024.0 MB | — | PASS |
| `stats.subset_0p1pct_raw` | `warm` | `bpcells-feature` | 346.3 ms | 0.28x | 2.5 MB | prop=0.309 | PASS |
| `stats.subset_0p1pct_norm` | `warm` | `bpcells-feature` | 469.1 ms | 70.15x | 1.0 MB | prop=0.275 | PASS |
| `stats.subset_cluster_norm` | `warm` | `bpcells-feature` | 497.4 ms | 7.12x | 0.7 MB | prop=0.291 | PASS |
| `linalg.spmm_right_all_64` | `warm` | `bpcells-feature` | >=10.000 s | 1.00x | 994.7 MB | R/L=3.78, norm/raw=1.00x | — |
| `linalg.spmm_left_all_64` | `warm` | `bpcells-feature` | 2.646 s | 0.26x | 185.7 MB | R/L=3.78 | PASS |
| `linalg.spmm_left_subset_0p1pct` | `warm` | `bpcells-feature` | 521.7 ms | 22.31x | 65.3 MB | prop=0.197 | PASS |
| `linalg.spmm_left_subset_cluster` | `warm` | `bpcells-feature` | 597.2 ms | 1.42x | 96.6 MB | prop=0.226 | PASS |
| `linalg.pca_hvg_50` | `warm` | `bpcells-feature` * | 8.304 s | 2.73x | 1195.9 MB | cos=1.00000, cos=1.00000>=0.999 | PASS |
| `linalg.pathway_scores_512` | `warm` | `bpcells-feature` | >=10.000 s | 1.00x | 9159.3 MB | — | — |
| `transforms.tfidf_spmm_64` | `warm` | `bpcells-feature` | >=10.000 s | 1.00x | 0.0 MB | — | — |
| `transforms.tfidf_pca_50` | `warm` | `bpcells-feature` | >=10.000 s | 3.43x | 0.0 MB | — | — |
| `transforms.control_subtract_spmm_64` | `warm` | `bpcells-feature` | >=10.000 s | 1.00x | 0.0 MB | — | — |
| `transforms.control_subtract_batch_hvg` | `warm` | `bpcells-feature` | 7.724 s | 18.47x | 47.9 MB | — | PASS |
| `transforms.control_subtract_batch_hvg` | `cold` | `bpcells-feature` | 7.790 s | 18.62x | 65.2 MB | amp=0.27x | PASS |
| `transforms.zscore_spmm_64` | `warm` | `bpcells-feature` | >=10.000 s | 1.00x | 1165.4 MB | — | — |
| `transforms.zscore_batch_hvg` | `warm` | `bpcells-feature` | 7.799 s | 18.17x | 47.9 MB | — | PASS |
| `transforms.zscore_batch_hvg` | `cold` | `bpcells-feature` | 7.869 s | 18.34x | 65.2 MB | amp=0.27x | PASS |
| `de.wilcoxon_cluster_vs_rest` | `warm` | `bpcells-feature` * | >=2545.525 s | 417.21x | 1170.5 MB | — | PASS |
| `curation.shuffle_subset_80pct` | `warm` | `bpcells-cell-h5` | 44.043 s | 6.34x | 8.0 MB | — | PASS |
| `curation.concat_8_shards_union` | `warm` | `bpcells-cell-h5` * | 7.954 s | 0.32x | 3099.5 MB | — | PASS |
| `curation.sort_by_condition` | `warm` | `bpcells-cell-h5` | 46.849 s | 4.84x | 8.1 MB | — | PASS |
| `stats.subset_0p1pct_raw` | `warm` | `bpcells-cell-h5` | 72.3 ms | 0.06x | 0.0 MB | prop=0.015 | PASS |
| `stats.subset_0p1pct_norm` | `warm` | `bpcells-cell-h5` | 72.7 ms | 10.87x | 0.0 MB | prop=0.028 | PASS |
| `stats.subset_cluster_norm` | `warm` | `bpcells-cell-h5` | 641.6 ms | 9.19x | 0.0 MB | prop=0.251 | PASS |
| `linalg.spmm_right_all_64` | `warm` | `bpcells-cell-h5` | 3.373 s | 0.34x | 344.9 MB | R/L=0.70, norm/raw=1.12x | PASS |
| `linalg.spmm_left_all_64` | `warm` | `bpcells-cell-h5` | 4.818 s | 0.48x | 2502.1 MB | R/L=0.70 | PASS |
| `linalg.spmm_left_subset_0p1pct` | `warm` | `bpcells-cell-h5` | 158.1 ms | 6.76x | 29.5 MB | prop=0.033 | PASS |
| `linalg.spmm_left_subset_cluster` | `warm` | `bpcells-cell-h5` | 1.338 s | 3.18x | 29.5 MB | prop=0.278 | PASS |
| `linalg.pca_hvg_50` | `warm` | `bpcells-cell-h5` | >=10.000 s | 3.29x | 486.3 MB | — | — |
| `linalg.pathway_scores_512` | `warm` | `bpcells-cell-h5` | >=10.000 s | 1.00x | 473.5 MB | — | — |
| `transforms.tfidf_spmm_64` | `warm` | `bpcells-cell-h5` | 3.330 s | 0.33x | 79.3 MB | — | PASS |
| `transforms.tfidf_pca_50` | `warm` | `bpcells-cell-h5` | >=10.000 s | 3.43x | 421.9 MB | — | — |
| `transforms.control_subtract_spmm_64` | `warm` | `bpcells-cell-h5` | 3.691 s | 0.37x | 193.6 MB | — | PASS |
| `transforms.control_subtract_batch_hvg` | `warm` | `bpcells-cell-h5` | >=10.280 s | 24.58x | 26.2 MB | — | PASS |
| `transforms.control_subtract_batch_hvg` | `cold` | `bpcells-cell-h5` | >=16.992 s | 40.63x | 0.0 MB | amp=0.99x | PASS |
| `transforms.zscore_spmm_64` | `warm` | `bpcells-cell-h5` | 4.015 s | 0.40x | 686.5 MB | — | PASS |
| `transforms.zscore_batch_hvg` | `warm` | `bpcells-cell-h5` | >=10.336 s | 24.09x | 0.0 MB | — | PASS |
| `transforms.zscore_batch_hvg` | `cold` | `bpcells-cell-h5` | >=15.707 s | 36.60x | 0.0 MB | amp=0.99x | PASS |
| `de.wilcoxon_cluster_vs_rest` | `warm` | `bpcells-cell-h5` * | >=2633.975 s | 431.71x | 574.8 MB | — | PASS |
| `curation.shuffle_subset_80pct` | `warm` | `bpcells-feature-h5` | 23.867 s | 3.43x | 1024.6 MB | — | PASS |
| `curation.concat_8_shards_union` | `warm` | `bpcells-feature-h5` * | 98.172 s | 3.97x | 6461.4 MB | — | PASS |
| `curation.sort_by_condition` | `warm` | `bpcells-feature-h5` | 28.258 s | 2.92x | 1024.0 MB | — | PASS |
| `stats.subset_0p1pct_raw` | `warm` | `bpcells-feature-h5` | 1.892 s | 1.51x | 40.1 MB | prop=0.432 | PASS |
| `stats.subset_0p1pct_norm` | `warm` | `bpcells-feature-h5` | 2.025 s | 302.79x | 2.6 MB | prop=0.766 | PASS |
| `stats.subset_cluster_norm` | `warm` | `bpcells-feature-h5` | 2.049 s | 29.35x | 2.4 MB | prop=0.776 | PASS |
| `linalg.spmm_right_all_64` | `warm` | `bpcells-feature-h5` | >=10.000 s | 1.00x | 1057.2 MB | R/L=2.83, norm/raw=1.00x | — |
| `linalg.spmm_left_all_64` | `warm` | `bpcells-feature-h5` | 3.529 s | 0.35x | 227.7 MB | R/L=2.83 | PASS |
| `linalg.spmm_left_subset_0p1pct` | `warm` | `bpcells-feature-h5` | 2.157 s | 92.27x | 64.6 MB | prop=0.611 | PASS |
| `linalg.spmm_left_subset_cluster` | `warm` | `bpcells-feature-h5` | 2.250 s | 5.35x | 67.4 MB | prop=0.638 | PASS |
| `linalg.pca_hvg_50` | `warm` | `bpcells-feature-h5` | >=10.000 s | 3.29x | 738.8 MB | — | — |
| `linalg.pathway_scores_512` | `warm` | `bpcells-feature-h5` | >=10.000 s | 1.00x | 473.5 MB | — | — |
| `transforms.tfidf_spmm_64` | `warm` | `bpcells-feature-h5` | >=10.000 s | 1.00x | 0.0 MB | — | — |
| `transforms.tfidf_pca_50` | `warm` | `bpcells-feature-h5` | >=10.000 s | 3.43x | 0.0 MB | — | — |
| `transforms.control_subtract_spmm_64` | `warm` | `bpcells-feature-h5` | >=10.000 s | 1.00x | 0.0 MB | — | — |
| `transforms.control_subtract_batch_hvg` | `warm` | `bpcells-feature-h5` | >=44.884 s | 107.31x | 0.0 MB | — | PASS |
| `transforms.control_subtract_batch_hvg` | `cold` | `bpcells-feature-h5` | >=48.299 s | 115.48x | 78.3 MB | amp=0.51x | PASS |
| `transforms.zscore_spmm_64` | `warm` | `bpcells-feature-h5` | >=10.000 s | 1.00x | 1159.9 MB | — | — |
| `transforms.zscore_batch_hvg` | `warm` | `bpcells-feature-h5` | >=45.054 s | 104.99x | 0.0 MB | — | PASS |
| `transforms.zscore_batch_hvg` | `cold` | `bpcells-feature-h5` | >=48.729 s | 113.56x | 78.3 MB | amp=0.51x | PASS |
| `de.wilcoxon_cluster_vs_rest` | `warm` | `bpcells-feature-h5` * | >=2604.783 s | 426.93x | 1178.3 MB | — | PASS |

### 2.5 Tier C — Guardrails (`storage.materialize_normalized`, `transforms.raw_spmm_64`, `stats.*`, `feature_read.*`)

| Operation | Mode | System | Median Time | vs `csr-mem` | Peak Working RAM | Key Diagnostic / Guardrail | Verified |
|---|---:|---|---:|---:|---:|---|:---:|
| `storage.materialize_normalized` | `warm` | `csr-mem` | 14.016 s | 1.00x | 5712.5 MB | eager_float32_copy | PASS |
| `subset.all_obs_norm_hvg` | `warm` | `csr-mem` | 919.3 ms | 1.00x | 1.3 MB | — | PASS |
| `stats.full_mean_var_norm` | `warm` | `csr-mem` | 1.026 s | 1.00x | 0.0 MB | — | PASS |
| `stats.grouped_clusters` | `warm` | `csr-mem` | 3.880 s | 1.00x | 2901.8 MB | — | PASS |
| `stats.grouped_pseudobulk_sum` | `warm` | `csr-mem` | 565.0 ms | 1.00x | 378.0 MB | — | PASS |
| `stats.grouped_markers_64` | `warm` | `csr-mem` | 664.2 ms | 1.00x | 0.0 MB | — | PASS |
| `linalg.spmm_left_hvg_64` | `warm` | `csr-mem` | 1.089 s | 1.00x | 171.8 MB | — | PASS |
| `transforms.raw_spmm_64` | `warm` | `csr-mem` | >=10.000 s | 1.00x | 11506.4 MB | norm/raw=1.00x | — |
| `feature_read.single_high` | `warm` | `csr-mem` | 627.2 ms | 1.00x | 0.0 MB | — | PASS |
| `feature_read.single_med` | `warm` | `csr-mem` | 623.7 ms | 1.00x | 0.0 MB | — | PASS |
| `feature_read.single_low` | `warm` | `csr-mem` | 623.6 ms | 1.00x | 0.0 MB | — | PASS |
| `feature_read.markers_64_dense_norm` | `warm` | `csr-mem` | 648.7 ms | 1.00x | 0.0 MB | — | PASS |
| `feature_read.markers_64_sparse_raw` | `warm` | `csr-mem` | 675.9 ms | 1.00x | 0.0 MB | — | PASS |
| `storage.materialize_normalized` | `warm` | `cscm-h5ad` | 0.00 ms | 0.00x | 0.0 MB | lazy_on_the_fly | PASS |
| `subset.all_obs_norm_hvg` | `warm` | `cscm-h5ad` | 212.1 ms | 0.23x | 0.0 MB | — | PASS |
| `subset.all_obs_norm_hvg` | `cold` | `cscm-h5ad` | 762.6 ms | 0.83x | 182.2 MB | amp=1.00x | PASS |
| `stats.full_mean_var_norm` | `warm` | `cscm-h5ad` | 212.3 ms | 0.21x | 0.0 MB | — | PASS |
| `stats.grouped_clusters` | `warm` | `cscm-h5ad` | 687.8 ms | 0.18x | 238.0 MB | — | PASS |
| `stats.grouped_pseudobulk_sum` | `warm` | `cscm-h5ad` | 425.9 ms | 0.75x | 443.3 MB | — | PASS |
| `stats.grouped_markers_64` | `warm` | `cscm-h5ad` | 87.9 ms | 0.13x | 0.0 MB | — | PASS |
| `linalg.spmm_left_hvg_64` | `warm` | `cscm-h5ad` | 164.9 ms | 0.15x | 0.0 MB | — | PASS |
| `transforms.raw_spmm_64` | `warm` | `cscm-h5ad` | 350.3 ms | 0.04x | 0.0 MB | norm/raw=1.14x | PASS |
| `feature_read.single_high` | `warm` | `cscm-h5ad` | 48.4 ms | 0.08x | 0.0 MB | — | PASS |
| `feature_read.single_high` | `cold` | `cscm-h5ad` | 602.2 ms | 0.96x | 245.0 MB | amp=1.00x | PASS |
| `feature_read.single_med` | `warm` | `cscm-h5ad` | 48.2 ms | 0.08x | 0.0 MB | — | PASS |
| `feature_read.single_med` | `cold` | `cscm-h5ad` | 601.1 ms | 0.96x | 245.0 MB | amp=1.00x | PASS |
| `feature_read.single_low` | `warm` | `cscm-h5ad` | 48.2 ms | 0.08x | 0.0 MB | — | PASS |
| `feature_read.single_low` | `cold` | `cscm-h5ad` | 601.0 ms | 0.96x | 245.0 MB | amp=1.00x | PASS |
| `feature_read.markers_64_dense_norm` | `warm` | `cscm-h5ad` | 76.9 ms | 0.12x | 0.0 MB | — | PASS |
| `feature_read.markers_64_dense_norm` | `cold` | `cscm-h5ad` | 627.9 ms | 0.97x | 220.9 MB | amp=1.00x | PASS |
| `feature_read.markers_64_sparse_raw` | `warm` | `cscm-h5ad` | 109.8 ms | 0.16x | 0.0 MB | — | PASS |
| `feature_read.markers_64_sparse_raw` | `cold` | `cscm-h5ad` | 662.8 ms | 0.98x | 243.5 MB | amp=1.00x | PASS |
| `storage.materialize_normalized` | `warm` | `cscm-zarr` | 0.00 ms | 0.00x | 0.0 MB | lazy_on_the_fly | PASS |
| `subset.all_obs_norm_hvg` | `warm` | `cscm-zarr` | 221.2 ms | 0.24x | 0.0 MB | — | PASS |
| `subset.all_obs_norm_hvg` | `cold` | `cscm-zarr` | 735.1 ms | 0.80x | 183.3 MB | amp=1.00x | PASS |
| `stats.full_mean_var_norm` | `warm` | `cscm-zarr` | 212.6 ms | 0.21x | 0.0 MB | — | PASS |
| `stats.grouped_clusters` | `warm` | `cscm-zarr` | 687.1 ms | 0.18x | 240.0 MB | — | PASS |
| `stats.grouped_pseudobulk_sum` | `warm` | `cscm-zarr` | 433.3 ms | 0.77x | 443.3 MB | — | PASS |
| `stats.grouped_markers_64` | `warm` | `cscm-zarr` | 87.5 ms | 0.13x | 0.0 MB | — | PASS |
| `linalg.spmm_left_hvg_64` | `warm` | `cscm-zarr` | 164.5 ms | 0.15x | 0.0 MB | — | PASS |
| `transforms.raw_spmm_64` | `warm` | `cscm-zarr` | 343.2 ms | 0.03x | 0.0 MB | norm/raw=1.09x | PASS |
| `feature_read.single_high` | `warm` | `cscm-zarr` | 48.3 ms | 0.08x | 0.0 MB | — | PASS |
| `feature_read.single_high` | `cold` | `cscm-zarr` | 577.6 ms | 0.92x | 246.1 MB | amp=1.01x | PASS |
| `feature_read.single_med` | `warm` | `cscm-zarr` | 48.1 ms | 0.08x | 0.0 MB | — | PASS |
| `feature_read.single_med` | `cold` | `cscm-zarr` | 573.5 ms | 0.92x | 261.3 MB | amp=1.01x | PASS |
| `feature_read.single_low` | `warm` | `cscm-zarr` | 48.7 ms | 0.08x | 0.0 MB | — | PASS |
| `feature_read.single_low` | `cold` | `cscm-zarr` | 572.9 ms | 0.92x | 245.3 MB | amp=1.01x | PASS |
| `feature_read.markers_64_dense_norm` | `warm` | `cscm-zarr` | 79.7 ms | 0.12x | 0.0 MB | — | PASS |
| `feature_read.markers_64_dense_norm` | `cold` | `cscm-zarr` | 597.7 ms | 0.92x | 221.0 MB | amp=1.01x | PASS |
| `feature_read.markers_64_sparse_raw` | `warm` | `cscm-zarr` | 110.3 ms | 0.16x | 0.0 MB | — | PASS |
| `feature_read.markers_64_sparse_raw` | `cold` | `cscm-zarr` | 628.9 ms | 0.93x | 253.8 MB | amp=1.01x | PASS |
| `storage.materialize_normalized` | `warm` | `csr-gather` | 11.531 s | 0.82x | 5703.8 MB | eager_float32_copy | PASS |
| `subset.all_obs_norm_hvg` | `warm` | `csr-gather` | 63.4 ms | 0.07x | 0.0 MB | — | PASS |
| `storage.materialize_normalized` | `warm` | `csr-h5ad` | 12.821 s | 0.91x | 5705.8 MB | eager_float32_copy | PASS |
| `subset.all_obs_norm_hvg` | `warm` | `csr-h5ad` | 2.795 s | 3.04x | 2464.5 MB | — | PASS |
| `subset.all_obs_norm_hvg` | `cold` | `csr-h5ad` | 4.680 s | 5.09x | 2444.7 MB | amp=0.50x | PASS |
| `stats.full_qc_raw` | `cold` | `csr-h5ad` | >=10.000 s | 1.40x | 6269.8 MB | — | — |
| `stats.full_mean_var_norm` | `warm` | `csr-h5ad` | 107.2 ms | 0.10x | 0.0 MB | — | PASS |
| `stats.grouped_clusters` | `warm` | `csr-h5ad` | 2.855 s | 0.74x | 2894.9 MB | — | PASS |
| `stats.grouped_pseudobulk_sum` | `warm` | `csr-h5ad` | 302.8 ms | 0.54x | 383.1 MB | — | PASS |
| `stats.grouped_markers_64` | `warm` | `csr-h5ad` | 662.4 ms | 1.00x | 0.4 MB | — | PASS |
| `linalg.spmm_left_hvg_64` | `warm` | `csr-h5ad` | 1.091 s | 1.00x | 109.9 MB | — | PASS |
| `transforms.raw_spmm_64` | `warm` | `csr-h5ad` | >=10.000 s | 1.00x | 2556.8 MB | norm/raw=1.00x | — |
| `feature_read.single_high` | `warm` | `csr-h5ad` | 1.665 s | 2.66x | 2507.5 MB | — | PASS |
| `feature_read.single_high` | `cold` | `csr-h5ad` | 4.242 s | 6.76x | 2507.5 MB | amp=0.50x | PASS |
| `feature_read.single_med` | `warm` | `csr-h5ad` | 1.674 s | 2.68x | 2507.5 MB | — | PASS |
| `feature_read.single_med` | `cold` | `csr-h5ad` | 4.238 s | 6.79x | 2507.5 MB | amp=0.50x | PASS |
| `feature_read.single_low` | `warm` | `csr-h5ad` | 1.661 s | 2.66x | 2507.5 MB | — | PASS |
| `feature_read.single_low` | `cold` | `csr-h5ad` | 4.252 s | 6.82x | 2507.5 MB | amp=0.50x | PASS |
| `feature_read.markers_64_dense_norm` | `warm` | `csr-h5ad` | 1.694 s | 2.61x | 2483.5 MB | — | PASS |
| `feature_read.markers_64_dense_norm` | `cold` | `csr-h5ad` | 4.264 s | 6.57x | 2483.5 MB | amp=0.50x | PASS |
| `feature_read.markers_64_sparse_raw` | `warm` | `csr-h5ad` | 2.990 s | 4.42x | 2506.1 MB | — | PASS |
| `feature_read.markers_64_sparse_raw` | `cold` | `csr-h5ad` | 4.287 s | 6.34x | 2506.1 MB | amp=0.50x | PASS |
| `storage.materialize_normalized` | `warm` | `csr-zarr` | 15.334 s | 1.09x | 6415.2 MB | eager_float32_copy | PASS |
| `subset.all_obs_norm_hvg` | `warm` | `csr-zarr` | 3.458 s | 3.76x | 3837.4 MB | — | PASS |
| `subset.all_obs_norm_hvg` | `cold` | `csr-zarr` | 5.992 s | 6.52x | 3845.0 MB | amp=0.50x | PASS |
| `stats.full_qc_raw` | `cold` | `csr-zarr` | >=10.000 s | 1.40x | 6522.6 MB | — | — |
| `stats.full_mean_var_norm` | `warm` | `csr-zarr` | 100.4 ms | 0.10x | 0.0 MB | — | PASS |
| `stats.grouped_clusters` | `warm` | `csr-zarr` | 2.875 s | 0.74x | 2894.9 MB | — | PASS |
| `stats.grouped_pseudobulk_sum` | `warm` | `csr-zarr` | 301.4 ms | 0.53x | 375.5 MB | — | PASS |
| `stats.grouped_markers_64` | `warm` | `csr-zarr` | 660.8 ms | 0.99x | 0.0 MB | — | PASS |
| `linalg.spmm_left_hvg_64` | `warm` | `csr-zarr` | 1.089 s | 1.00x | 109.9 MB | — | PASS |
| `transforms.raw_spmm_64` | `warm` | `csr-zarr` | >=10.000 s | 1.00x | 2556.8 MB | norm/raw=1.00x | — |
| `feature_read.single_high` | `warm` | `csr-zarr` | 3.466 s | 5.53x | 3460.9 MB | — | PASS |
| `feature_read.single_high` | `cold` | `csr-zarr` | 5.824 s | 9.29x | 3458.3 MB | amp=0.50x | PASS |
| `feature_read.single_med` | `warm` | `csr-zarr` | 3.463 s | 5.55x | 3458.3 MB | — | PASS |
| `feature_read.single_med` | `cold` | `csr-zarr` | 5.826 s | 9.34x | 3458.9 MB | amp=0.50x | PASS |
| `feature_read.single_low` | `warm` | `csr-zarr` | 3.444 s | 5.52x | 3458.9 MB | — | PASS |
| `feature_read.single_low` | `cold` | `csr-zarr` | 5.846 s | 9.37x | 3458.3 MB | amp=0.50x | PASS |
| `feature_read.markers_64_dense_norm` | `warm` | `csr-zarr` | 3.437 s | 5.30x | 3436.8 MB | — | PASS |
| `feature_read.markers_64_dense_norm` | `cold` | `csr-zarr` | 5.839 s | 9.00x | 3434.8 MB | amp=0.50x | PASS |
| `feature_read.markers_64_sparse_raw` | `warm` | `csr-zarr` | 4.673 s | 6.91x | 3459.4 MB | — | PASS |
| `feature_read.markers_64_sparse_raw` | `cold` | `csr-zarr` | 5.876 s | 8.69x | 3457.4 MB | amp=0.50x | PASS |
| `storage.materialize_normalized` | `warm` | `csc-mem` | 12.911 s | 0.92x | 5244.0 MB | eager_float32_copy | PASS |
| `subset.all_obs_norm_hvg` | `warm` | `csc-mem` | 225.3 ms | 0.25x | 0.0 MB | — | PASS |
| `stats.full_mean_var_norm` | `warm` | `csc-mem` | 517.6 ms | 0.50x | 0.0 MB | — | PASS |
| `stats.grouped_clusters` | `warm` | `csc-mem` | 4.591 s | 1.18x | 2902.2 MB | — | PASS |
| `stats.grouped_pseudobulk_sum` | `warm` | `csc-mem` | 886.2 ms | 1.57x | 381.3 MB | — | PASS |
| `stats.grouped_markers_64` | `warm` | `csc-mem` | 57.9 ms | 0.09x | 0.0 MB | — | PASS |
| `linalg.spmm_left_hvg_64` | `warm` | `csc-mem` | 654.2 ms | 0.60x | 109.9 MB | — | PASS |
| `transforms.raw_spmm_64` | `warm` | `csc-mem` | >=10.000 s | 1.00x | 11447.6 MB | norm/raw=1.00x | — |
| `feature_read.single_high` | `warm` | `csc-mem` | 44.0 ms | 0.07x | 0.0 MB | — | PASS |
| `feature_read.single_med` | `warm` | `csc-mem` | 43.6 ms | 0.07x | 0.0 MB | — | PASS |
| `feature_read.single_low` | `warm` | `csc-mem` | 43.3 ms | 0.07x | 0.0 MB | — | PASS |
| `feature_read.markers_64_dense_norm` | `warm` | `csc-mem` | 47.8 ms | 0.07x | 0.0 MB | — | PASS |
| `feature_read.markers_64_sparse_raw` | `warm` | `csc-mem` | 43.6 ms | 0.06x | 0.0 MB | — | PASS |
| `storage.materialize_normalized` | `warm` | `csc-h5ad` | 14.045 s | 1.00x | 5241.5 MB | eager_float32_copy | PASS |
| `subset.all_obs_norm_hvg` | `warm` | `csc-h5ad` | 2.108 s | 2.29x | 2517.6 MB | — | PASS |
| `subset.all_obs_norm_hvg` | `cold` | `csc-h5ad` | 3.983 s | 4.33x | 2444.7 MB | amp=0.50x | PASS |
| `stats.full_qc_raw` | `cold` | `csc-h5ad` | >=10.000 s | 1.40x | 6269.8 MB | — | — |
| `stats.full_mean_var_norm` | `warm` | `csc-h5ad` | 57.5 ms | 0.06x | 0.0 MB | — | PASS |
| `stats.grouped_clusters` | `warm` | `csc-h5ad` | 3.362 s | 0.87x | 2894.9 MB | — | PASS |
| `stats.grouped_pseudobulk_sum` | `warm` | `csc-h5ad` | 632.6 ms | 1.12x | 381.9 MB | — | PASS |
| `stats.grouped_markers_64` | `warm` | `csc-h5ad` | 57.8 ms | 0.09x | 0.3 MB | — | PASS |
| `linalg.spmm_left_hvg_64` | `warm` | `csc-h5ad` | 636.3 ms | 0.58x | 140.8 MB | — | PASS |
| `transforms.raw_spmm_64` | `warm` | `csc-h5ad` | >=10.000 s | 1.00x | 2507.9 MB | norm/raw=1.00x | — |
| `feature_read.single_high` | `warm` | `csc-h5ad` | 46.6 ms | 0.07x | 0.0 MB | — | PASS |
| `feature_read.single_high` | `cold` | `csc-h5ad` | 50.4 ms | 0.08x | 0.0 MB | amp=0.00x | PASS |
| `feature_read.single_med` | `warm` | `csc-h5ad` | 46.3 ms | 0.07x | 0.0 MB | — | PASS |
| `feature_read.single_med` | `cold` | `csc-h5ad` | 48.9 ms | 0.08x | 0.0 MB | amp=0.00x | PASS |
| `feature_read.single_low` | `warm` | `csc-h5ad` | 46.2 ms | 0.07x | 0.0 MB | — | PASS |
| `feature_read.single_low` | `cold` | `csc-h5ad` | 49.4 ms | 0.08x | 0.0 MB | amp=0.00x | PASS |
| `feature_read.markers_64_dense_norm` | `warm` | `csc-h5ad` | 84.3 ms | 0.13x | 0.0 MB | — | PASS |
| `feature_read.markers_64_dense_norm` | `cold` | `csc-h5ad` | 109.4 ms | 0.17x | 0.0 MB | amp=0.00x | PASS |
| `feature_read.markers_64_sparse_raw` | `warm` | `csc-h5ad` | 78.9 ms | 0.12x | 0.0 MB | — | PASS |
| `feature_read.markers_64_sparse_raw` | `cold` | `csc-h5ad` | 107.9 ms | 0.16x | 0.0 MB | amp=0.00x | PASS |
| `storage.materialize_normalized` | `warm` | `csc-zarr` | 16.603 s | 1.18x | 6416.3 MB | eager_float32_copy | PASS |
| `subset.all_obs_norm_hvg` | `warm` | `csc-zarr` | 2.754 s | 3.00x | 3399.1 MB | — | PASS |
| `subset.all_obs_norm_hvg` | `cold` | `csc-zarr` | 5.292 s | 5.76x | 3399.1 MB | amp=0.50x | PASS |
| `stats.full_qc_raw` | `cold` | `csc-zarr` | >=10.000 s | 1.40x | 6397.2 MB | — | — |
| `stats.full_mean_var_norm` | `warm` | `csc-zarr` | 33.0 ms | 0.03x | 0.0 MB | — | PASS |
| `stats.grouped_clusters` | `warm` | `csc-zarr` | 3.348 s | 0.86x | 2894.9 MB | — | PASS |
| `stats.grouped_pseudobulk_sum` | `warm` | `csc-zarr` | 629.6 ms | 1.11x | 379.4 MB | — | PASS |
| `stats.grouped_markers_64` | `warm` | `csc-zarr` | 58.4 ms | 0.09x | 0.0 MB | — | PASS |
| `linalg.spmm_left_hvg_64` | `warm` | `csc-zarr` | 611.7 ms | 0.56x | 140.8 MB | — | PASS |
| `transforms.raw_spmm_64` | `warm` | `csc-zarr` | >=10.000 s | 1.00x | 2507.9 MB | norm/raw=1.00x | — |
| `feature_read.single_high` | `warm` | `csc-zarr` | 12.2 ms | 0.02x | 0.0 MB | — | PASS |
| `feature_read.single_high` | `cold` | `csc-zarr` | 18.3 ms | 0.03x | 0.0 MB | amp=0.00x | PASS |
| `feature_read.single_med` | `warm` | `csc-zarr` | 10.8 ms | 0.02x | 0.0 MB | — | PASS |
| `feature_read.single_med` | `cold` | `csc-zarr` | 14.6 ms | 0.02x | 0.0 MB | amp=0.00x | PASS |
| `feature_read.single_low` | `warm` | `csc-zarr` | 10.8 ms | 0.02x | 0.0 MB | — | PASS |
| `feature_read.single_low` | `cold` | `csc-zarr` | 15.0 ms | 0.02x | 0.0 MB | amp=0.00x | PASS |
| `feature_read.markers_64_dense_norm` | `warm` | `csc-zarr` | 94.5 ms | 0.15x | 0.5 MB | — | PASS |
| `feature_read.markers_64_dense_norm` | `cold` | `csc-zarr` | 143.6 ms | 0.22x | 0.0 MB | amp=0.02x | PASS |
| `feature_read.markers_64_sparse_raw` | `warm` | `csc-zarr` | 90.2 ms | 0.13x | 0.0 MB | — | PASS |
| `feature_read.markers_64_sparse_raw` | `cold` | `csc-zarr` | 131.2 ms | 0.19x | 0.0 MB | amp=0.02x | PASS |
| `storage.materialize_normalized` | `warm` | `bpcells-cell` | 0.00 ms | 0.00x | 0.0 MB | lazy_on_the_fly | PASS |
| `subset.all_obs_norm_hvg` | `warm` | `bpcells-cell` | 2.482 s | 2.70x | 210.3 MB | — | PASS |
| `subset.all_obs_norm_hvg` | `cold` | `bpcells-cell` | 2.433 s | 2.65x | 305.3 MB | amp=1.00x | PASS |
| `stats.full_mean_var_norm` | `warm` | `bpcells-cell` | 916.6 ms | 0.89x | 1.0 MB | — | PASS |
| `stats.grouped_clusters` | `warm` | `bpcells-cell` | >=10.000 s | 2.58x | 395.1 MB | — | — |
| `stats.grouped_pseudobulk_sum` | `warm` | `bpcells-cell` | 2.569 s | 4.55x | 1881.1 MB | — | PASS |
| `stats.grouped_markers_64` | `warm` | `bpcells-cell` | 1.507 s | 2.27x | 169.1 MB | — | PASS |
| `linalg.spmm_left_hvg_64` | `warm` | `bpcells-cell` | 654.6 ms | 0.60x | 96.7 MB | — | PASS |
| `transforms.raw_spmm_64` | `warm` | `bpcells-cell` | 1.241 s | 0.12x | 144.0 MB | norm/raw=1.40x | PASS |
| `feature_read.single_high` | `warm` | `bpcells-cell` | 1.046 s | 1.67x | 0.0 MB | — | PASS |
| `feature_read.single_high` | `cold` | `bpcells-cell` | 1.162 s | 1.85x | 0.0 MB | amp=1.00x | PASS |
| `feature_read.single_med` | `warm` | `bpcells-cell` | 1.016 s | 1.63x | 0.0 MB | — | PASS |
| `feature_read.single_med` | `cold` | `bpcells-cell` | 1.205 s | 1.93x | 0.0 MB | amp=1.00x | PASS |
| `feature_read.single_low` | `warm` | `bpcells-cell` | 1.017 s | 1.63x | 0.0 MB | — | PASS |
| `feature_read.single_low` | `cold` | `bpcells-cell` | 1.200 s | 1.92x | 0.0 MB | amp=1.00x | PASS |
| `feature_read.markers_64_dense_norm` | `warm` | `bpcells-cell` | 1.365 s | 2.10x | 170.9 MB | — | PASS |
| `feature_read.markers_64_dense_norm` | `cold` | `bpcells-cell` | 1.539 s | 2.37x | 168.9 MB | amp=1.00x | PASS |
| `feature_read.markers_64_sparse_raw` | `warm` | `bpcells-cell` | 1.033 s | 1.53x | 0.0 MB | — | PASS |
| `feature_read.markers_64_sparse_raw` | `cold` | `bpcells-cell` | 1.180 s | 1.75x | 0.0 MB | amp=1.00x | PASS |
| `storage.materialize_normalized` | `warm` | `bpcells-feature` | 0.00 ms | 0.00x | 0.0 MB | lazy_on_the_fly | PASS |
| `subset.all_obs_norm_hvg` | `warm` | `bpcells-feature` | 1.314 s | 1.43x | 185.0 MB | — | PASS |
| `subset.all_obs_norm_hvg` | `cold` | `bpcells-feature` | 1.456 s | 1.58x | 87.9 MB | amp=0.27x | PASS |
| `stats.full_mean_var_norm` | `warm` | `bpcells-feature` | 1.709 s | 1.67x | 1.0 MB | — | PASS |
| `stats.grouped_clusters` | `warm` | `bpcells-feature` | >=10.000 s | 2.58x | 314.4 MB | — | — |
| `stats.grouped_pseudobulk_sum` | `warm` | `bpcells-feature` | 2.934 s | 5.19x | 1846.1 MB | — | PASS |
| `stats.grouped_markers_64` | `warm` | `bpcells-feature` | 585.9 ms | 0.88x | 175.9 MB | — | PASS |
| `linalg.spmm_left_hvg_64` | `warm` | `bpcells-feature` | 924.5 ms | 0.85x | 126.9 MB | — | PASS |
| `transforms.raw_spmm_64` | `warm` | `bpcells-feature` | >=10.000 s | 1.00x | 919.0 MB | norm/raw=1.00x | — |
| `feature_read.single_high` | `warm` | `bpcells-feature` | 33.0 ms | 0.05x | 0.0 MB | — | PASS |
| `feature_read.single_high` | `cold` | `bpcells-feature` | 33.5 ms | 0.05x | 0.0 MB | amp=0.00x | PASS |
| `feature_read.single_med` | `warm` | `bpcells-feature` | 26.0 ms | 0.04x | 0.0 MB | — | PASS |
| `feature_read.single_med` | `cold` | `bpcells-feature` | 30.5 ms | 0.05x | 0.0 MB | amp=0.00x | PASS |
| `feature_read.single_low` | `warm` | `bpcells-feature` | 25.2 ms | 0.04x | 0.0 MB | — | PASS |
| `feature_read.single_low` | `cold` | `bpcells-feature` | 28.9 ms | 0.05x | 0.0 MB | amp=0.00x | PASS |
| `feature_read.markers_64_dense_norm` | `warm` | `bpcells-feature` | 376.7 ms | 0.58x | 173.1 MB | — | PASS |
| `feature_read.markers_64_dense_norm` | `cold` | `bpcells-feature` | 262.0 ms | 0.40x | 122.1 MB | amp=0.03x | PASS |
| `feature_read.markers_64_sparse_raw` | `warm` | `bpcells-feature` | 35.6 ms | 0.05x | 0.0 MB | — | PASS |
| `feature_read.markers_64_sparse_raw` | `cold` | `bpcells-feature` | 82.0 ms | 0.12x | 0.0 MB | amp=0.03x | PASS |
| `storage.materialize_normalized` | `warm` | `bpcells-cell-h5` | 0.00 ms | 0.00x | 0.0 MB | lazy_on_the_fly | PASS |
| `subset.all_obs_norm_hvg` | `warm` | `bpcells-cell-h5` | 3.463 s | 3.77x | 184.2 MB | — | PASS |
| `subset.all_obs_norm_hvg` | `cold` | `bpcells-cell-h5` | 4.727 s | 5.14x | 89.9 MB | amp=0.99x | PASS |
| `stats.full_mean_var_norm` | `warm` | `bpcells-cell-h5` | 2.558 s | 2.49x | 2.5 MB | — | PASS |
| `stats.grouped_clusters` | `warm` | `bpcells-cell-h5` | >=10.000 s | 2.58x | 258.8 MB | — | — |
| `stats.grouped_pseudobulk_sum` | `warm` | `bpcells-cell-h5` | 3.666 s | 6.49x | 444.5 MB | — | PASS |
| `stats.grouped_markers_64` | `warm` | `bpcells-cell-h5` | 2.393 s | 3.60x | 94.9 MB | — | PASS |
| `linalg.spmm_left_hvg_64` | `warm` | `bpcells-cell-h5` | 2.826 s | 2.60x | 231.9 MB | — | PASS |
| `transforms.raw_spmm_64` | `warm` | `bpcells-cell-h5` | 3.024 s | 0.30x | 181.0 MB | norm/raw=1.12x | PASS |
| `feature_read.single_high` | `warm` | `bpcells-cell-h5` | 1.711 s | 2.73x | 0.0 MB | — | PASS |
| `feature_read.single_high` | `cold` | `bpcells-cell-h5` | 3.214 s | 5.12x | 0.0 MB | amp=0.99x | PASS |
| `feature_read.single_med` | `warm` | `bpcells-cell-h5` | 1.688 s | 2.71x | 0.0 MB | — | PASS |
| `feature_read.single_med` | `cold` | `bpcells-cell-h5` | 3.350 s | 5.37x | 0.0 MB | amp=0.99x | PASS |
| `feature_read.single_low` | `warm` | `bpcells-cell-h5` | 1.689 s | 2.71x | 0.0 MB | — | PASS |
| `feature_read.single_low` | `cold` | `bpcells-cell-h5` | 3.197 s | 5.13x | 0.0 MB | amp=0.99x | PASS |
| `feature_read.markers_64_dense_norm` | `warm` | `bpcells-cell-h5` | 1.906 s | 2.94x | 122.1 MB | — | PASS |
| `feature_read.markers_64_dense_norm` | `cold` | `bpcells-cell-h5` | 3.423 s | 5.28x | 122.1 MB | amp=0.99x | PASS |
| `feature_read.markers_64_sparse_raw` | `warm` | `bpcells-cell-h5` | 1.719 s | 2.54x | 0.0 MB | — | PASS |
| `feature_read.markers_64_sparse_raw` | `cold` | `bpcells-cell-h5` | 3.322 s | 4.91x | 0.0 MB | amp=0.99x | PASS |
| `storage.materialize_normalized` | `warm` | `bpcells-feature-h5` | 0.00 ms | 0.00x | 0.0 MB | lazy_on_the_fly | PASS |
| `subset.all_obs_norm_hvg` | `warm` | `bpcells-feature-h5` | 1.921 s | 2.09x | 216.1 MB | — | PASS |
| `subset.all_obs_norm_hvg` | `cold` | `bpcells-feature-h5` | 2.857 s | 3.11x | 110.3 MB | amp=0.51x | PASS |
| `stats.full_mean_var_norm` | `warm` | `bpcells-feature-h5` | 2.642 s | 2.57x | 1.1 MB | — | PASS |
| `stats.grouped_clusters` | `warm` | `bpcells-feature-h5` | >=10.000 s | 2.58x | 235.8 MB | — | — |
| `stats.grouped_pseudobulk_sum` | `warm` | `bpcells-feature-h5` | >=10.000 s | 17.70x | 887.9 MB | — | — |
| `stats.grouped_markers_64` | `warm` | `bpcells-feature-h5` | 1.082 s | 1.63x | 90.1 MB | — | PASS |
| `linalg.spmm_left_hvg_64` | `warm` | `bpcells-feature-h5` | 2.743 s | 2.52x | 150.5 MB | — | PASS |
| `transforms.raw_spmm_64` | `warm` | `bpcells-feature-h5` | >=10.000 s | 1.00x | 1023.9 MB | norm/raw=1.00x | — |
| `feature_read.single_high` | `warm` | `bpcells-feature-h5` | 36.8 ms | 0.06x | 0.0 MB | — | PASS |
| `feature_read.single_high` | `cold` | `bpcells-feature-h5` | 41.2 ms | 0.07x | 0.0 MB | amp=0.00x | PASS |
| `feature_read.single_med` | `warm` | `bpcells-feature-h5` | 30.8 ms | 0.05x | 0.0 MB | — | PASS |
| `feature_read.single_med` | `cold` | `bpcells-feature-h5` | 39.1 ms | 0.06x | 0.0 MB | amp=0.00x | PASS |
| `feature_read.single_low` | `warm` | `bpcells-feature-h5` | 29.8 ms | 0.05x | 0.0 MB | — | PASS |
| `feature_read.single_low` | `cold` | `bpcells-feature-h5` | 37.9 ms | 0.06x | 0.0 MB | amp=0.00x | PASS |
| `feature_read.markers_64_dense_norm` | `warm` | `bpcells-feature-h5` | 474.7 ms | 0.73x | 172.9 MB | — | PASS |
| `feature_read.markers_64_dense_norm` | `cold` | `bpcells-feature-h5` | 417.2 ms | 0.64x | 122.1 MB | amp=0.07x | PASS |
| `feature_read.markers_64_sparse_raw` | `warm` | `bpcells-feature-h5` | 69.7 ms | 0.10x | 0.0 MB | — | PASS |
| `feature_read.markers_64_sparse_raw` | `cold` | `bpcells-feature-h5` | 237.9 ms | 0.35x | 0.0 MB | amp=0.07x | PASS |
| `stats.full_qc_raw` | `warm` | `cscm-h5ad` | 701.2 ms | 0.10x | 21.8 MB | — | PASS |
| `stats.full_qc_raw` | `cold` | `cscm-h5ad` | 1.241 s | 0.17x | 243.0 MB | amp=1.00x | PASS |
| `stats.full_qc_raw` | `warm` | `cscm-zarr` | 696.0 ms | 0.10x | 9.7 MB | — | PASS |
| `stats.full_qc_raw` | `cold` | `cscm-zarr` | 1.213 s | 0.17x | 258.1 MB | amp=1.01x | PASS |
| `stats.full_qc_raw` | `warm` | `bpcells-cell` | 1.092 s | 0.15x | 132.0 MB | — | PASS |
| `stats.full_qc_raw` | `cold` | `bpcells-cell` | 1.424 s | 0.20x | 16.7 MB | amp=1.00x | PASS |
| `stats.full_qc_raw` | `warm` | `bpcells-feature` | 1.122 s | 0.16x | 172.1 MB | — | PASS |
| `stats.full_qc_raw` | `cold` | `bpcells-feature` | 1.367 s | 0.19x | 115.5 MB | amp=1.00x | PASS |
| `stats.full_qc_raw` | `warm` | `bpcells-cell-h5` | 4.800 s | 0.67x | 174.4 MB | — | PASS |
| `stats.full_qc_raw` | `cold` | `bpcells-cell-h5` | 7.560 s | 1.06x | 12.7 MB | amp=0.99x | PASS |
| `stats.full_qc_raw` | `warm` | `bpcells-feature-h5` | 4.381 s | 0.61x | 226.9 MB | — | PASS |
| `stats.full_qc_raw` | `cold` | `bpcells-feature-h5` | 6.717 s | 0.94x | 146.8 MB | amp=0.99x | PASS |
| `stats.full_qc_raw` | `warm` | `csr-mem` | 7.140 s | 1.00x | 3758.9 MB | — | PASS |
| `stats.full_qc_raw` | `warm` | `csr-h5ad` | 7.106 s | 1.00x | 3758.2 MB | — | PASS |
| `stats.full_qc_raw` | `warm` | `csr-zarr` | 7.207 s | 1.01x | 3758.2 MB | — | PASS |
| `stats.full_qc_raw` | `warm` | `csc-mem` | 6.762 s | 0.95x | 3758.2 MB | — | PASS |
| `stats.full_qc_raw` | `warm` | `csc-h5ad` | 6.749 s | 0.95x | 3784.0 MB | — | PASS |
| `stats.full_qc_raw` | `warm` | `csc-zarr` | 6.754 s | 0.95x | 3784.0 MB | — | PASS |

### 2.6 Diagnostic Operations (`diagnostic.*`, Shown & Never Ranked)

| Operation | Mode | System | Median Time | vs `csr-mem` | Peak Working RAM | Key Diagnostic / Guardrail | Verified |
|---|---:|---|---:|---:|---:|---|:---:|
| `diagnostic.random_1pct_rows` | `warm` | `csr-mem` | 11.0 ms | 1.00x | 0.0 MB | — | PASS |
| `diagnostic.all_features_blocks_256` | `warm` | `csr-mem` | >=169.700 s | 1.00x | 176.1 MB | — | PASS |
| `diagnostic.random_1pct_rows` | `warm` | `cscm-h5ad` | 9.75 ms | 0.89x | 0.0 MB | — | PASS |
| `diagnostic.all_features_blocks_256` | `warm` | `cscm-h5ad` | >=135.295 s | 0.80x | 102.5 MB | — | PASS |
| `diagnostic.all_features_blocks_256` | `cold` | `cscm-h5ad` | >=142.191 s | 0.84x | 302.6 MB | amp=1.00x | PASS |
| `diagnostic.random_1pct_rows` | `warm` | `cscm-zarr` | 10.1 ms | 0.92x | 0.0 MB | — | PASS |
| `diagnostic.all_features_blocks_256` | `warm` | `cscm-zarr` | >=135.670 s | 0.80x | 102.5 MB | — | PASS |
| `diagnostic.all_features_blocks_256` | `cold` | `cscm-zarr` | >=142.336 s | 0.84x | 303.7 MB | amp=1.01x | PASS |
| `diagnostic.random_1pct_rows` | `warm` | `csr-gather` | 2.19 ms | 0.20x | 0.0 MB | — | PASS |
| `diagnostic.random_1pct_rows` | `warm` | `csr-h5ad` | 95.7 ms | 8.70x | 0.0 MB | — | PASS |
| `diagnostic.all_features_blocks_256` | `warm` | `csr-h5ad` | >=535.618 s | 3.16x | 2574.4 MB | — | PASS |
| `diagnostic.all_features_blocks_256` | `cold` | `csr-h5ad` | >=538.273 s | 3.17x | 2600.6 MB | amp=0.50x | PASS |
| `diagnostic.random_1pct_rows` | `warm` | `csr-zarr` | 464.2 ms | 42.20x | 47.1 MB | — | PASS |
| `diagnostic.all_features_blocks_256` | `warm` | `csr-zarr` | >=1022.633 s | 6.03x | 3484.6 MB | — | PASS |
| `diagnostic.all_features_blocks_256` | `cold` | `csr-zarr` | >=1023.229 s | 6.03x | 3505.9 MB | amp=0.50x | PASS |
| `diagnostic.random_1pct_rows` | `warm` | `csc-mem` | 843.2 ms | 76.65x | 0.0 MB | — | PASS |
| `diagnostic.all_features_blocks_256` | `warm` | `csc-mem` | >=11.138 s | 0.07x | 70.6 MB | — | PASS |
| `diagnostic.random_1pct_rows` | `warm` | `csc-h5ad` | 3.156 s | 286.92x | 2483.6 MB | — | PASS |
| `diagnostic.all_features_blocks_256` | `warm` | `csc-h5ad` | >=22.364 s | 0.13x | 131.6 MB | — | PASS |
| `diagnostic.all_features_blocks_256` | `cold` | `csc-h5ad` | >=21.859 s | 0.13x | 129.0 MB | amp=0.48x | PASS |
| `diagnostic.random_1pct_rows` | `warm` | `csc-zarr` | 4.819 s | 438.10x | 3447.2 MB | — | PASS |
| `diagnostic.all_features_blocks_256` | `warm` | `csc-zarr` | >=68.633 s | 0.40x | 278.3 MB | — | PASS |
| `diagnostic.all_features_blocks_256` | `cold` | `csc-zarr` | >=63.551 s | 0.37x | 224.4 MB | amp=0.35x | PASS |
| `diagnostic.random_1pct_rows` | `warm` | `bpcells-cell` | 387.7 ms | 35.24x | 24.4 MB | — | PASS |
| `diagnostic.all_features_blocks_256` | `warm` | `bpcells-cell` | >=405.465 s | 2.39x | 408.9 MB | — | PASS |
| `diagnostic.all_features_blocks_256` | `cold` | `bpcells-cell` | >=413.721 s | 2.44x | 458.6 MB | amp=1.00x | PASS |
| `diagnostic.random_1pct_rows` | `warm` | `bpcells-feature` | 1.355 s | 123.17x | 67.1 MB | — | PASS |
| `diagnostic.all_features_blocks_256` | `warm` | `bpcells-feature` | >=168.595 s | 0.99x | 391.0 MB | — | PASS |
| `diagnostic.all_features_blocks_256` | `cold` | `bpcells-feature` | >=170.443 s | 1.00x | 588.5 MB | amp=0.25x | PASS |
| `diagnostic.random_1pct_rows` | `warm` | `bpcells-cell-h5` | 766.3 ms | 69.66x | 24.7 MB | — | PASS |
| `diagnostic.all_features_blocks_256` | `warm` | `bpcells-cell-h5` | >=575.893 s | 3.39x | 303.9 MB | — | PASS |
| `diagnostic.all_features_blocks_256` | `cold` | `bpcells-cell-h5` | >=668.855 s | 3.94x | 453.0 MB | amp=0.99x | PASS |
| `diagnostic.random_1pct_rows` | `warm` | `bpcells-feature-h5` | 2.598 s | 236.20x | 93.2 MB | — | PASS |
| `diagnostic.all_features_blocks_256` | `warm` | `bpcells-feature-h5` | >=173.444 s | 1.02x | 423.2 MB | — | PASS |
| `diagnostic.all_features_blocks_256` | `cold` | `bpcells-feature-h5` | >=179.270 s | 1.06x | 549.7 MB | amp=0.26x | PASS |

#### Provenance & Disclosure Notes
- `*` `csc-mem` on `curation.concat_8_shards_union` executed as `non_native` (streaming CSC union column merge (concat_on_disk lacks CSC) + mem + fsync)
- `*` `csc-h5ad` on `curation.concat_8_shards_union` executed as `non_native` (streaming CSC union column merge (concat_on_disk lacks CSC) + h5ad + fsync)
- `*` `csc-zarr` on `curation.concat_8_shards_union` executed as `non_native` (streaming CSC union column merge (concat_on_disk lacks CSC) + zarr + fsync)
- `*` `bpcells-cell` on `curation.concat_8_shards_union` executed as `non_native` (native:lazy_rbind_remap + cbind_shards + write_matrix_dir)
- `*` `bpcells-cell` on `linalg.pca_hvg_50` executed as `non_native` (generic-R:gram(tcrossprod) + scipy.linalg.eigh + t(N) %*% V)
- `*` `bpcells-cell` on `transforms.tfidf_pca_50` executed as `non_native` (generic-R:gram(tcrossprod) + scipy.linalg.eigh + t(TFIDF) %*% V)
- `*` `bpcells-cell` on `de.wilcoxon_cluster_vs_rest` executed as `non_native` (generic-R:ranks(gene_blocks))
- `*` `bpcells-feature` on `curation.concat_8_shards_union` executed as `non_native` (generic-R:cbind_shards + transpose_storage_order(write_matrix_dir))
- `*` `bpcells-feature` on `linalg.pca_hvg_50` executed as `non_native` (generic-R:gram(tcrossprod) + scipy.linalg.eigh + t(N) %*% V)
- `*` `bpcells-feature` on `de.wilcoxon_cluster_vs_rest` executed as `non_native` (generic-R:ranks(gene_blocks))
- `*` `bpcells-cell-h5` on `curation.concat_8_shards_union` executed as `non_native` (native:lazy_rbind_remap + cbind_shards + write_matrix_hdf5)
- `*` `bpcells-cell-h5` on `de.wilcoxon_cluster_vs_rest` executed as `non_native` (generic-R:ranks(gene_blocks))
- `*` `bpcells-feature-h5` on `curation.concat_8_shards_union` executed as `non_native` (generic-R:cbind_shards + transpose_storage_order + write_matrix_hdf5)
- `*` `bpcells-feature-h5` on `de.wilcoxon_cluster_vs_rest` executed as `non_native` (generic-R:ranks(gene_blocks))

---

## Dataset: `atac_quick` (`11,898 x 143,887`, `nnz = 104,012,773`, modality = `atac`)

### 2.1 Compression Floor & Storage Footprint (`storage.footprint_and_open`)

- **Cover (1973) Lossless Combinatorial Two-Part Bounds (`bits/nnz`):** `1D-Col = 5.668` (`Shannon = 5.598`), `Sparsity-Unif = 5.439`, `Cluster-DP = 5.348`, **`Stratified-Best = 5.348`**
- **Generative NB Two-Part Code-Length Floor (`bits/nnz`):** `level_0_global = 7.331`, `level_1_per_feature = 6.497`, **`level_2_feature_plus_depth = 6.283`**

| System / Container | Raw `bits/nnz` | Both States `bits/nnz` | Ratio vs `level_2` Floor | Open RAM Growth | Open Latency (Warm) | Ingest Time (`storage.ingest_chunks`) |
|---|---:|---:|---:|---:|---:|---:|
| `csr-mem` | 64.00 | 128.01 | 10.19x | 1603.5 MB | 625.9 ms | 4.120 s |
| `cscm-h5ad` | 7.32 | 7.32 | 1.17x | 88.7 MB | 184.6 ms | 1.695 s |
| `cscm-zarr` | 6.83 | 6.83 | 1.09x | 172.3 MB | 156.4 ms | 2.800 s |
| `csr-gather` | 64.00 | 128.01 | 10.19x | 1587.1 MB | 612.9 ms | 4.023 s |
| `csr-h5ad` | 64.62 | 129.24 | 10.29x | 1591.1 MB | 1.018 s | 3.521 s |
| `csr-zarr` | 64.01 | 128.03 | 10.19x | 1592.0 MB | 2.369 s | 4.773 s |
| `csc-mem` | 64.04 | 128.09 | 10.19x | 1587.1 MB | 626.9 ms | 16.387 s |
| `csc-h5ad` | 64.66 | 129.32 | 10.29x | 1587.1 MB | 1.032 s | 15.846 s |
| `csc-zarr` | 64.05 | 128.11 | 10.20x | 1587.1 MB | 2.366 s | 17.129 s |
| `bpcells-cell` | 12.70 | 12.70 | 2.02x | 0.0 MB | 49.1 ms | 1.635 s |
| `bpcells-feature` | 11.69 | 11.69 | 1.86x | 0.0 MB | 50.4 ms | 8.270 s |
| `bpcells-cell-h5` | 13.26 | 13.26 | 2.11x | 0.0 MB | 176.3 ms | 1.899 s |
| `bpcells-feature-h5` | 12.23 | 12.23 | 1.95x | 0.0 MB | 185.6 ms | 9.617 s |
| `csr-h5ad-gzip4` *(archival)* | 16.19 | — | 2.58x | — | — | 23.824 s |
| `csr-h5ad-lzf` *(archival)* | 41.61 | — | 6.62x | — | — | 8.248 s |
| `csr-zarr-zstd` *(archival)* | 12.42 | — | 1.98x | — | — | 779.1 ms |
| `csr-byteshuffle-zstd22` *(archival)* | 9.65 | — | 1.54x | — | — | 9.402 s |
| `csc-byteshuffle-zstd22` *(archival)* | 8.29 | — | 1.32x | — | — | 11.153 s |
| `csr-lzma-9e` *(archival)* | 9.93 | — | 1.58x | — | — | 37.119 s |
| `csc-lzma-9e` *(archival)* | 9.07 | — | 1.44x | — | — | 38.658 s |

### 2.2 Tier A — Decisive CPU/Disk Operations (`batch.*`, `subset.*`, `storage.*`)

| Operation | Mode | System | Median Time | vs `csr-mem` | Peak Working RAM | Key Diagnostic / Guardrail | Verified |
|---|---:|---|---:|---:|---:|---|:---:|
| `storage.ingest_chunks` | `warm` | `csr-mem` | 4.120 s | 1.00x | 2378.8 MB | — | PASS |
| `storage.footprint_and_open` | `warm` | `csr-mem` | 625.9 ms | 1.00x | 0.0 MB | — | PASS |
| `batch.epoch_hvg_256` | `warm` | `csr-mem` | 498.6 ms | 1.00x | 17.7 MB | producer=483.0 ms, rho=0.998, rho=0.9977<=1.05 | PASS |
| `batch.epoch_all_4096` | `warm` | `csr-mem` | 381.2 ms | 1.00x | 793.5 MB | producer=309.5 ms, rho=1.000, rho=0.9998<=1.05 | PASS |
| `subset.sample_block` | `warm` | `csr-mem` | 19.4 ms | 1.00x | 0.0 MB | — | PASS |
| `subset.cluster_raw` | `warm` | `csr-mem` | 14.0 ms | 1.00x | 0.0 MB | — | PASS |
| `subset.cluster_norm_hvg` | `warm` | `csr-mem` | 20.5 ms | 1.00x | 30.1 MB | — | PASS |
| `subset.random_4096` | `warm` | `csr-mem` | 104.9 ms | 1.00x | 0.0 MB | — | PASS |
| `subset.random_1000` | `warm` | `csr-mem` | 26.5 ms | 1.00x | 0.0 MB | — | PASS |
| `storage.ingest_chunks` | `warm` | `cscm-h5ad` | 1.695 s | 0.41x | 1999.9 MB | — | PASS |
| `storage.footprint_and_open` | `warm` | `cscm-h5ad` | 184.6 ms | 0.29x | 0.0 MB | — | PASS |
| `storage.footprint_and_open` | `cold` | `cscm-h5ad` | 267.5 ms | 0.43x | 0.0 MB | amp=1.00x | PASS |
| `batch.epoch_hvg_256` | `warm` | `cscm-h5ad` | 228.9 ms | 0.46x | 0.1 MB | producer=220.6 ms, rho=0.998, rho=0.9977<=1.05 | PASS |
| `batch.epoch_hvg_256` | `cold` | `cscm-h5ad` | 1.587 s | 3.18x | 0.0 MB | rho=0.998, amp=0.92x, rho=0.9977<=1.05 | PASS |
| `batch.epoch_all_4096` | `warm` | `cscm-h5ad` | 264.0 ms | 0.69x | 793.2 MB | producer=211.3 ms, rho=1.000, rho=0.9998<=1.05 | PASS |
| `batch.epoch_all_4096` | `cold` | `cscm-h5ad` | 512.5 ms | 1.34x | 570.4 MB | rho=1.000, amp=0.92x, rho=0.9998<=1.05 | PASS |
| `subset.sample_block` | `warm` | `cscm-h5ad` | 11.4 ms | 0.59x | 0.0 MB | — | PASS |
| `subset.sample_block` | `cold` | `cscm-h5ad` | 57.3 ms | 2.96x | 0.0 MB | amp=0.14x | PASS |
| `subset.cluster_raw` | `warm` | `cscm-h5ad` | 8.67 ms | 0.62x | 0.0 MB | — | PASS |
| `subset.cluster_raw` | `cold` | `cscm-h5ad` | 42.9 ms | 3.06x | 0.0 MB | amp=0.06x | PASS |
| `subset.cluster_norm_hvg` | `warm` | `cscm-h5ad` | 6.67 ms | 0.33x | 0.0 MB | — | PASS |
| `subset.cluster_norm_hvg` | `cold` | `cscm-h5ad` | 42.7 ms | 2.08x | 0.0 MB | amp=0.07x | PASS |
| `subset.random_4096` | `warm` | `cscm-h5ad` | 73.9 ms | 0.70x | 0.0 MB | — | PASS |
| `subset.random_4096` | `cold` | `cscm-h5ad` | 217.8 ms | 2.08x | 0.0 MB | amp=0.84x | PASS |
| `subset.random_1000` | `warm` | `cscm-h5ad` | 19.9 ms | 0.75x | 0.0 MB | — | PASS |
| `subset.random_1000` | `cold` | `cscm-h5ad` | 73.5 ms | 2.78x | 0.0 MB | amp=0.25x | PASS |
| `storage.ingest_chunks` | `warm` | `cscm-zarr` | 2.800 s | 0.68x | 2001.2 MB | — | PASS |
| `storage.footprint_and_open` | `warm` | `cscm-zarr` | 156.4 ms | 0.25x | 0.0 MB | — | PASS |
| `storage.footprint_and_open` | `cold` | `cscm-zarr` | 247.3 ms | 0.40x | 0.0 MB | amp=1.01x | PASS |
| `batch.epoch_hvg_256` | `warm` | `cscm-zarr` | 231.2 ms | 0.46x | 0.0 MB | producer=216.7 ms, rho=0.998, rho=0.9977<=1.05 | PASS |
| `batch.epoch_hvg_256` | `cold` | `cscm-zarr` | >=16.338 s | 32.77x | 0.0 MB | amp=1.00x | PASS |
| `batch.epoch_all_4096` | `warm` | `cscm-zarr` | 262.7 ms | 0.69x | 793.2 MB | producer=197.8 ms, rho=1.000, rho=0.9998<=1.05 | PASS |
| `batch.epoch_all_4096` | `cold` | `cscm-zarr` | 958.0 ms | 2.51x | 534.9 MB | rho=1.000, amp=1.00x, rho=0.9998<=1.05 | PASS |
| `subset.sample_block` | `warm` | `cscm-zarr` | 13.3 ms | 0.69x | 0.0 MB | — | PASS |
| `subset.sample_block` | `cold` | `cscm-zarr` | 634.1 ms | 32.75x | 0.0 MB | amp=1.00x | PASS |
| `subset.cluster_raw` | `warm` | `cscm-zarr` | 8.69 ms | 0.62x | 0.0 MB | — | PASS |
| `subset.cluster_raw` | `cold` | `cscm-zarr` | 491.4 ms | 35.08x | 0.0 MB | amp=1.00x | PASS |
| `subset.cluster_norm_hvg` | `warm` | `cscm-zarr` | 6.54 ms | 0.32x | 0.0 MB | — | PASS |
| `subset.cluster_norm_hvg` | `cold` | `cscm-zarr` | 452.6 ms | 22.11x | 0.0 MB | amp=1.00x | PASS |
| `subset.random_4096` | `warm` | `cscm-zarr` | 74.2 ms | 0.71x | 0.0 MB | — | PASS |
| `subset.random_4096` | `cold` | `cscm-zarr` | 339.8 ms | 3.24x | 0.0 MB | amp=1.00x | PASS |
| `subset.random_1000` | `warm` | `cscm-zarr` | 19.7 ms | 0.75x | 0.0 MB | — | PASS |
| `subset.random_1000` | `cold` | `cscm-zarr` | 763.2 ms | 28.82x | 0.0 MB | amp=1.00x | PASS |
| `storage.ingest_chunks` | `warm` | `csr-gather` | 4.023 s | 0.98x | 2317.4 MB | — | PASS |
| `storage.footprint_and_open` | `warm` | `csr-gather` | 612.9 ms | 0.98x | 0.0 MB | — | PASS |
| `batch.epoch_hvg_256` | `warm` | `csr-gather` | 93.7 ms | 0.19x | 0.0 MB | producer=86.2 ms, rho=0.998, rho=0.9977<=1.05 | PASS |
| `batch.epoch_all_4096` | `warm` | `csr-gather` | 116.6 ms | 0.31x | 793.4 MB | producer=39.4 ms, rho=1.000, rho=0.9998<=1.05 | PASS |
| `subset.sample_block` | `warm` | `csr-gather` | 2.95 ms | 0.15x | 0.0 MB | — | PASS |
| `subset.cluster_raw` | `warm` | `csr-gather` | 2.16 ms | 0.15x | 0.0 MB | — | PASS |
| `subset.cluster_norm_hvg` | `warm` | `csr-gather` | 2.74 ms | 0.13x | 0.0 MB | — | PASS |
| `subset.random_4096` | `warm` | `csr-gather` | 12.5 ms | 0.12x | 0.0 MB | — | PASS |
| `subset.random_1000` | `warm` | `csr-gather` | 3.50 ms | 0.13x | 0.0 MB | — | PASS |
| `storage.ingest_chunks` | `warm` | `csr-h5ad` | 3.521 s | 0.85x | 2319.4 MB | — | PASS |
| `storage.footprint_and_open` | `warm` | `csr-h5ad` | 1.018 s | 1.63x | 0.0 MB | — | PASS |
| `storage.footprint_and_open` | `cold` | `csr-h5ad` | 2.622 s | 4.19x | 0.0 MB | amp=1.00x | PASS |
| `batch.epoch_hvg_256` | `warm` | `csr-h5ad` | >=17.459 s | 35.01x | 793.4 MB | — | PASS |
| `batch.epoch_hvg_256` | `cold` | `csr-h5ad` | >=18.986 s | 38.08x | 793.4 MB | amp=0.50x | PASS |
| `batch.epoch_all_4096` | `warm` | `csr-h5ad` | 2.038 s | 5.35x | 1088.4 MB | producer=1.431 s, rho=1.000, rho=0.9998<=1.05 | PASS |
| `batch.epoch_all_4096` | `cold` | `csr-h5ad` | 2.424 s | 6.36x | 762.3 MB | rho=1.000, amp=0.50x, rho=0.9998<=1.05 | PASS |
| `subset.sample_block` | `warm` | `csr-h5ad` | 87.9 ms | 4.54x | 38.3 MB | — | PASS |
| `subset.sample_block` | `cold` | `csr-h5ad` | 490.9 ms | 25.35x | 0.0 MB | amp=0.11x | PASS |
| `subset.cluster_raw` | `warm` | `csr-h5ad` | 279.4 ms | 19.94x | 30.4 MB | — | PASS |
| `subset.cluster_raw` | `cold` | `csr-h5ad` | 323.5 ms | 23.09x | 0.0 MB | amp=0.06x | PASS |
| `subset.cluster_norm_hvg` | `warm` | `csr-h5ad` | 773.9 ms | 37.80x | 793.2 MB | — | PASS |
| `subset.cluster_norm_hvg` | `cold` | `csr-h5ad` | 1.168 s | 57.06x | 793.2 MB | amp=0.50x | PASS |
| `subset.random_4096` | `warm` | `csr-h5ad` | 937.8 ms | 8.94x | 270.1 MB | — | PASS |
| `subset.random_4096` | `cold` | `csr-h5ad` | 1.315 s | 12.54x | 265.3 MB | amp=0.47x | PASS |
| `subset.random_1000` | `warm` | `csr-h5ad` | 151.7 ms | 5.73x | 32.9 MB | — | PASS |
| `subset.random_1000` | `cold` | `csr-h5ad` | 750.4 ms | 28.34x | 31.7 MB | amp=0.17x | PASS |
| `storage.ingest_chunks` | `warm` | `csr-zarr` | 4.773 s | 1.16x | 2381.9 MB | — | PASS |
| `storage.footprint_and_open` | `warm` | `csr-zarr` | 2.369 s | 3.78x | 0.0 MB | — | PASS |
| `storage.footprint_and_open` | `cold` | `csr-zarr` | 3.642 s | 5.82x | 0.0 MB | amp=1.00x | PASS |
| `batch.epoch_hvg_256` | `warm` | `csr-zarr` | 7.693 s | 15.43x | 309.8 MB | producer=7.656 s, rho=0.998, rho=0.9977<=1.05 | PASS |
| `batch.epoch_hvg_256` | `cold` | `csr-zarr` | 8.579 s | 17.20x | 15.3 MB | rho=0.998, amp=0.50x, rho=0.9977<=1.05 | PASS |
| `batch.epoch_all_4096` | `warm` | `csr-zarr` | 6.527 s | 17.12x | 2206.4 MB | producer=5.975 s, rho=1.000, rho=0.9998<=1.05 | PASS |
| `batch.epoch_all_4096` | `cold` | `csr-zarr` | 6.443 s | 16.90x | 1386.0 MB | rho=1.000, amp=0.50x, rho=0.9998<=1.05 | PASS |
| `subset.sample_block` | `warm` | `csr-zarr` | 266.4 ms | 13.76x | 0.0 MB | — | PASS |
| `subset.sample_block` | `cold` | `csr-zarr` | 1.330 s | 68.66x | 0.8 MB | amp=0.49x | PASS |
| `subset.cluster_raw` | `warm` | `csr-zarr` | 201.3 ms | 14.37x | 0.0 MB | — | PASS |
| `subset.cluster_raw` | `cold` | `csr-zarr` | 1.020 s | 72.84x | 0.0 MB | amp=0.40x | PASS |
| `subset.cluster_norm_hvg` | `warm` | `csr-zarr` | 692.6 ms | 33.83x | 12.1 MB | — | PASS |
| `subset.cluster_norm_hvg` | `cold` | `csr-zarr` | 1.009 s | 49.28x | 0.0 MB | amp=0.40x | PASS |
| `subset.random_4096` | `warm` | `csr-zarr` | 2.245 s | 21.40x | 1038.2 MB | — | PASS |
| `subset.random_4096` | `cold` | `csr-zarr` | 2.586 s | 24.66x | 1038.0 MB | amp=0.50x | PASS |
| `subset.random_1000` | `warm` | `csr-zarr` | 404.3 ms | 15.27x | 77.8 MB | — | PASS |
| `subset.random_1000` | `cold` | `csr-zarr` | 1.468 s | 55.45x | 64.6 MB | amp=0.50x | PASS |
| `storage.ingest_chunks` | `warm` | `csc-mem` | 16.387 s | 3.98x | 4839.7 MB | — | PASS |
| `storage.footprint_and_open` | `warm` | `csc-mem` | 626.9 ms | 1.00x | 0.0 MB | — | PASS |
| `batch.epoch_hvg_256` | `warm` | `csc-mem` | >=12.996 s | 26.06x | 0.0 MB | — | PASS |
| `batch.epoch_all_4096` | `warm` | `csc-mem` | 3.552 s | 9.32x | 1068.9 MB | producer=3.277 s, rho=1.000, rho=0.9998<=1.05 | PASS |
| `subset.sample_block` | `warm` | `csc-mem` | 330.0 ms | 17.04x | 0.0 MB | — | PASS |
| `subset.cluster_raw` | `warm` | `csc-mem` | 305.5 ms | 21.80x | 0.0 MB | — | PASS |
| `subset.cluster_norm_hvg` | `warm` | `csc-mem` | 270.0 ms | 13.19x | 0.0 MB | — | PASS |
| `subset.random_4096` | `warm` | `csc-mem` | 1.125 s | 10.72x | 271.3 MB | — | PASS |
| `subset.random_1000` | `warm` | `csc-mem` | 426.7 ms | 16.12x | 33.2 MB | — | PASS |
| `storage.ingest_chunks` | `warm` | `csc-h5ad` | 15.846 s | 3.85x | 4845.7 MB | — | PASS |
| `storage.footprint_and_open` | `warm` | `csc-h5ad` | 1.032 s | 1.65x | 0.0 MB | — | PASS |
| `storage.footprint_and_open` | `cold` | `csc-h5ad` | 2.631 s | 4.20x | 0.0 MB | amp=1.00x | PASS |
| `batch.epoch_hvg_256` | `warm` | `csc-h5ad` | >=16.926 s | 33.95x | 793.4 MB | — | PASS |
| `batch.epoch_hvg_256` | `cold` | `csc-h5ad` | >=18.371 s | 36.84x | 793.4 MB | amp=0.50x | PASS |
| `batch.epoch_all_4096` | `warm` | `csc-h5ad` | 4.908 s | 12.88x | 1586.7 MB | producer=4.526 s, rho=1.000, rho=0.9998<=1.05 | PASS |
| `batch.epoch_all_4096` | `cold` | `csc-h5ad` | 5.226 s | 13.71x | 1313.5 MB | rho=1.000, amp=0.50x, rho=0.9998<=1.05 | PASS |
| `subset.sample_block` | `warm` | `csc-h5ad` | 684.6 ms | 35.36x | 752.6 MB | — | PASS |
| `subset.sample_block` | `cold` | `csc-h5ad` | 1.478 s | 76.31x | 752.3 MB | amp=0.50x | PASS |
| `subset.cluster_raw` | `warm` | `csc-h5ad` | 661.8 ms | 47.24x | 771.2 MB | — | PASS |
| `subset.cluster_raw` | `cold` | `csc-h5ad` | 1.457 s | 104.01x | 771.2 MB | amp=0.50x | PASS |
| `subset.cluster_norm_hvg` | `warm` | `csc-h5ad` | 758.9 ms | 37.07x | 793.2 MB | — | PASS |
| `subset.cluster_norm_hvg` | `cold` | `csc-h5ad` | 1.160 s | 56.69x | 793.2 MB | amp=0.50x | PASS |
| `subset.random_4096` | `warm` | `csc-h5ad` | 1.879 s | 17.91x | 793.5 MB | — | PASS |
| `subset.random_4096` | `cold` | `csc-h5ad` | 2.267 s | 21.62x | 793.1 MB | amp=0.50x | PASS |
| `subset.random_1000` | `warm` | `csc-h5ad` | 780.2 ms | 29.46x | 761.0 MB | — | PASS |
| `subset.random_1000` | `cold` | `csc-h5ad` | 1.596 s | 60.28x | 761.0 MB | amp=0.50x | PASS |
| `storage.ingest_chunks` | `warm` | `csc-zarr` | 17.129 s | 4.16x | 4843.7 MB | — | PASS |
| `storage.footprint_and_open` | `warm` | `csc-zarr` | 2.366 s | 3.78x | 0.0 MB | — | PASS |
| `storage.footprint_and_open` | `cold` | `csc-zarr` | 3.631 s | 5.80x | 0.0 MB | amp=1.00x | PASS |
| `batch.epoch_hvg_256` | `warm` | `csc-zarr` | >=68.309 s | 136.99x | 1189.4 MB | — | PASS |
| `batch.epoch_hvg_256` | `cold` | `csc-zarr` | >=72.655 s | 145.71x | 1189.4 MB | amp=0.50x | PASS |
| `batch.epoch_all_4096` | `warm` | `csc-zarr` | 7.319 s | 19.20x | 1712.0 MB | producer=7.002 s, rho=1.000, rho=0.9998<=1.05 | PASS |
| `batch.epoch_all_4096` | `cold` | `csc-zarr` | 7.557 s | 19.82x | 1464.5 MB | rho=1.000, amp=0.50x, rho=0.9998<=1.05 | PASS |
| `subset.sample_block` | `warm` | `csc-zarr` | 1.521 s | 78.57x | 1148.3 MB | — | PASS |
| `subset.sample_block` | `cold` | `csc-zarr` | 2.139 s | 110.46x | 1148.3 MB | amp=0.50x | PASS |
| `subset.cluster_raw` | `warm` | `csc-zarr` | 1.493 s | 106.53x | 1167.2 MB | — | PASS |
| `subset.cluster_raw` | `cold` | `csc-zarr` | 2.113 s | 150.81x | 1167.2 MB | amp=0.50x | PASS |
| `subset.cluster_norm_hvg` | `warm` | `csc-zarr` | 1.767 s | 86.33x | 1189.2 MB | — | PASS |
| `subset.cluster_norm_hvg` | `cold` | `csc-zarr` | 2.080 s | 101.60x | 1189.2 MB | amp=0.50x | PASS |
| `subset.random_4096` | `warm` | `csc-zarr` | 2.624 s | 25.01x | 917.4 MB | — | PASS |
| `subset.random_4096` | `cold` | `csc-zarr` | 2.927 s | 27.90x | 919.4 MB | amp=0.50x | PASS |
| `subset.random_1000` | `warm` | `csc-zarr` | 1.608 s | 60.71x | 1124.8 MB | — | PASS |
| `subset.random_1000` | `cold` | `csc-zarr` | 2.254 s | 85.12x | 1126.1 MB | amp=0.50x | PASS |
| `storage.ingest_chunks` | `warm` | `bpcells-cell` | 1.635 s | 0.40x | 0.0 MB | — | PASS |
| `storage.footprint_and_open` | `warm` | `bpcells-cell` | 49.1 ms | 0.08x | 0.0 MB | — | PASS |
| `storage.footprint_and_open` | `cold` | `bpcells-cell` | 67.3 ms | 0.11x | 0.0 MB | amp=0.33x | PASS |
| `batch.epoch_hvg_256` | `warm` | `bpcells-cell` | 1.360 s | 2.73x | 8.7 MB | rho=0.998, rho=0.9977<=1.05 | PASS |
| `batch.epoch_hvg_256` | `cold` | `bpcells-cell` | 1.720 s | 3.45x | 0.7 MB | rho=0.998, amp=0.99x, rho=0.9977<=1.05 | PASS |
| `batch.epoch_all_4096` | `warm` | `bpcells-cell` | 9.393 s | 24.64x | 1994.1 MB | rho=1.000, rho=0.9998<=1.05 | PASS |
| `batch.epoch_all_4096` | `cold` | `bpcells-cell` | 9.218 s | 24.18x | 1581.9 MB | rho=1.000, amp=0.99x, rho=0.9998<=1.05 | PASS |
| `subset.sample_block` | `warm` | `bpcells-cell` | 576.4 ms | 29.77x | 157.4 MB | — | PASS |
| `subset.sample_block` | `cold` | `bpcells-cell` | 787.4 ms | 40.66x | 195.8 MB | amp=0.40x | PASS |
| `subset.cluster_raw` | `warm` | `bpcells-cell` | 391.4 ms | 27.94x | 15.4 MB | — | PASS |
| `subset.cluster_raw` | `cold` | `bpcells-cell` | 436.5 ms | 31.16x | 102.0 MB | amp=0.21x | PASS |
| `subset.cluster_norm_hvg` | `warm` | `bpcells-cell` | 116.7 ms | 5.70x | 0.0 MB | — | PASS |
| `subset.cluster_norm_hvg` | `cold` | `bpcells-cell` | 177.7 ms | 8.68x | 0.0 MB | amp=0.21x | PASS |
| `subset.random_4096` | `warm` | `bpcells-cell` | 5.831 s | 55.59x | 1238.2 MB | — | PASS |
| `subset.random_4096` | `cold` | `bpcells-cell` | 5.611 s | 53.49x | 1219.1 MB | amp=0.99x | PASS |
| `subset.random_1000` | `warm` | `bpcells-cell` | 1.034 s | 39.05x | 364.6 MB | — | PASS |
| `subset.random_1000` | `cold` | `bpcells-cell` | 1.260 s | 47.57x | 290.6 MB | amp=0.60x | PASS |
| `storage.ingest_chunks` | `warm` | `bpcells-feature` | 8.270 s | 2.01x | 0.0 MB | — | PASS |
| `storage.footprint_and_open` | `warm` | `bpcells-feature` | 50.4 ms | 0.08x | 0.0 MB | — | PASS |
| `storage.footprint_and_open` | `cold` | `bpcells-feature` | 65.5 ms | 0.10x | 0.0 MB | amp=0.36x | PASS |
| `batch.epoch_hvg_256` | `warm` | `bpcells-feature` | 2.425 s | 4.86x | 21.9 MB | rho=0.998, rho=0.9977<=1.05 | PASS |
| `batch.epoch_hvg_256` | `cold` | `bpcells-feature` | 2.493 s | 5.00x | 0.0 MB | rho=0.998, amp=0.84x, rho=0.9977<=1.05 | PASS |
| `batch.epoch_all_4096` | `warm` | `bpcells-feature` | 8.772 s | 23.01x | 2047.0 MB | rho=1.000, rho=0.9998<=1.05 | PASS |
| `batch.epoch_all_4096` | `cold` | `bpcells-feature` | 8.544 s | 22.41x | 1527.6 MB | rho=1.000, amp=0.99x, rho=0.9998<=1.05 | PASS |
| `subset.sample_block` | `warm` | `bpcells-feature` | 761.3 ms | 39.32x | 160.3 MB | — | PASS |
| `subset.sample_block` | `cold` | `bpcells-feature` | 837.6 ms | 43.26x | 187.4 MB | amp=0.99x | PASS |
| `subset.cluster_raw` | `warm` | `bpcells-feature` | 564.8 ms | 40.32x | 41.7 MB | — | PASS |
| `subset.cluster_raw` | `cold` | `bpcells-feature` | 585.7 ms | 41.81x | 102.0 MB | amp=0.99x | PASS |
| `subset.cluster_norm_hvg` | `warm` | `bpcells-feature` | 55.2 ms | 2.70x | 0.0 MB | — | PASS |
| `subset.cluster_norm_hvg` | `cold` | `bpcells-feature` | 234.6 ms | 11.46x | 0.0 MB | amp=0.84x | PASS |
| `subset.random_4096` | `warm` | `bpcells-feature` | 4.519 s | 43.08x | 1239.9 MB | — | PASS |
| `subset.random_4096` | `cold` | `bpcells-feature` | 4.300 s | 41.00x | 1221.1 MB | amp=0.99x | PASS |
| `subset.random_1000` | `warm` | `bpcells-feature` | 1.024 s | 38.67x | 358.7 MB | — | PASS |
| `subset.random_1000` | `cold` | `bpcells-feature` | 1.144 s | 43.19x | 347.3 MB | amp=0.99x | PASS |
| `storage.ingest_chunks` | `warm` | `bpcells-cell-h5` | 1.899 s | 0.46x | 0.0 MB | — | PASS |
| `storage.footprint_and_open` | `warm` | `bpcells-cell-h5` | 176.3 ms | 0.28x | 0.0 MB | — | PASS |
| `storage.footprint_and_open` | `cold` | `bpcells-cell-h5` | 216.5 ms | 0.35x | 0.0 MB | amp=0.37x | PASS |
| `batch.epoch_hvg_256` | `warm` | `bpcells-cell-h5` | 6.139 s | 12.31x | 24.7 MB | rho=0.998, rho=0.9977<=1.05 | PASS |
| `batch.epoch_hvg_256` | `cold` | `bpcells-cell-h5` | 6.457 s | 12.95x | 11.0 MB | rho=0.998, amp=0.96x, rho=0.9977<=1.05 | PASS |
| `batch.epoch_all_4096` | `warm` | `bpcells-cell-h5` | >=16.783 s | 44.03x | 1544.1 MB | — | PASS |
| `batch.epoch_all_4096` | `cold` | `bpcells-cell-h5` | >=17.098 s | 44.85x | 1526.9 MB | amp=0.96x | PASS |
| `subset.sample_block` | `warm` | `bpcells-cell-h5` | 788.0 ms | 40.69x | 160.8 MB | — | PASS |
| `subset.sample_block` | `cold` | `bpcells-cell-h5` | 1.528 s | 78.93x | 187.4 MB | amp=0.76x | PASS |
| `subset.cluster_raw` | `warm` | `bpcells-cell-h5` | 547.0 ms | 39.05x | 15.3 MB | — | PASS |
| `subset.cluster_raw` | `cold` | `bpcells-cell-h5` | 1.029 s | 73.44x | 105.7 MB | amp=0.58x | PASS |
| `subset.cluster_norm_hvg` | `warm` | `bpcells-cell-h5` | 308.0 ms | 15.05x | 0.0 MB | — | PASS |
| `subset.cluster_norm_hvg` | `cold` | `bpcells-cell-h5` | 745.7 ms | 36.43x | 0.0 MB | amp=0.58x | PASS |
| `subset.random_4096` | `warm` | `bpcells-cell-h5` | 6.871 s | 65.50x | 1235.8 MB | — | PASS |
| `subset.random_4096` | `cold` | `bpcells-cell-h5` | 7.241 s | 69.04x | 1219.1 MB | amp=0.96x | PASS |
| `subset.random_1000` | `warm` | `bpcells-cell-h5` | 1.353 s | 51.10x | 351.2 MB | — | PASS |
| `subset.random_1000` | `cold` | `bpcells-cell-h5` | 2.153 s | 81.32x | 255.9 MB | amp=0.87x | PASS |
| `storage.ingest_chunks` | `warm` | `bpcells-feature-h5` | 9.617 s | 2.33x | 0.0 MB | — | PASS |
| `storage.footprint_and_open` | `warm` | `bpcells-feature-h5` | 185.6 ms | 0.30x | 0.0 MB | — | PASS |
| `storage.footprint_and_open` | `cold` | `bpcells-feature-h5` | 216.9 ms | 0.35x | 0.0 MB | amp=0.40x | PASS |
| `batch.epoch_hvg_256` | `warm` | `bpcells-feature-h5` | >=32.943 s | 66.07x | 26.5 MB | — | PASS |
| `batch.epoch_hvg_256` | `cold` | `bpcells-feature-h5` | >=32.784 s | 65.75x | 0.0 MB | amp=0.91x | PASS |
| `batch.epoch_all_4096` | `warm` | `bpcells-feature-h5` | >=10.042 s | 26.34x | 1655.2 MB | — | PASS |
| `batch.epoch_all_4096` | `cold` | `bpcells-feature-h5` | >=10.256 s | 26.91x | 1581.7 MB | amp=0.96x | PASS |
| `subset.sample_block` | `warm` | `bpcells-feature-h5` | 902.5 ms | 46.61x | 146.2 MB | — | PASS |
| `subset.sample_block` | `cold` | `bpcells-feature-h5` | 1.804 s | 93.16x | 187.4 MB | amp=0.96x | PASS |
| `subset.cluster_raw` | `warm` | `bpcells-feature-h5` | 736.3 ms | 52.55x | 15.3 MB | — | PASS |
| `subset.cluster_raw` | `cold` | `bpcells-feature-h5` | 1.632 s | 116.46x | 102.0 MB | amp=0.96x | PASS |
| `subset.cluster_norm_hvg` | `warm` | `bpcells-feature-h5` | 619.5 ms | 30.26x | 0.0 MB | — | PASS |
| `subset.cluster_norm_hvg` | `cold` | `bpcells-feature-h5` | 1.317 s | 64.34x | 0.0 MB | amp=0.91x | PASS |
| `subset.random_4096` | `warm` | `bpcells-feature-h5` | 4.715 s | 44.95x | 1267.0 MB | — | PASS |
| `subset.random_4096` | `cold` | `bpcells-feature-h5` | 5.371 s | 51.20x | 1217.1 MB | amp=0.96x | PASS |
| `subset.random_1000` | `warm` | `bpcells-feature-h5` | 1.202 s | 45.38x | 332.1 MB | — | PASS |
| `subset.random_1000` | `cold` | `bpcells-feature-h5` | 2.106 s | 79.53x | 255.9 MB | amp=0.96x | PASS |

### 2.3 Tier A — GPU Batch Loading & PyTorch Training (`gpu_loader.*`, `gpu_train.*`)

| Operation | System | Throughput (`cells/s`) | Step/Batch Median | `device B/nnz` | Peak GPU VRAM | PCIe H2D/Batch | Verified |
|---|---|---:|---:|---:|---:|---:|:---:|
| `gpu_loader.dense_hvg_256` | `csr-mem` | 71,389 | 0.25 ms | 0.00 | 3.9 MB | 2.05 MB | PASS |
| `gpu_loader.dense_hvg_4096` | `csr-mem` | 34,832 | 3.03 ms | 0.00 | 64.0 MB | 32.77 MB | PASS |
| `gpu_loader.sparse_csr_4096` | `csr-mem` | 7,903 | 161.75 ms | 0.00 | 549.2 MB | 0.00 MB | PASS |
| `gpu_loader.tokens_4096` | `csr-mem` | 16,627 | 3.13 ms | 0.00 | 48.0 MB | 33.57 MB | PASS |
| `gpu_train.count_vae_epoch` | `csr-mem` | 30,035 | 133.08 ms | 0.00 | 704.0 MB | 32.77 MB | PASS |
| `gpu_train.token_transformer` | `csr-mem` | 162 | 787.78 ms | 0.00 | 16947.5 MB | 1.05 MB | PASS |
| `gpu_loader.dense_hvg_256` | `cscm-h5ad` | 273,493 | 0.32 ms | 0.84 | 96.5 MB | 0.00 MB | PASS |
| `gpu_loader.dense_hvg_4096` | `cscm-h5ad` | 1,412,233 | 2.13 ms | 0.84 | 266.4 MB | 0.00 MB | PASS |
| `gpu_loader.dense_hvg_4096_stream` | `cscm-h5ad` | 671,786 | 2.05 ms | 0.00 | 299.4 MB | 29.05 MB | PASS |
| `gpu_loader.sparse_csr_4096` | `cscm-h5ad` | 1,025,790 | 0.05 ms | 0.84 | 903.5 MB | 0.00 MB | PASS |
| `gpu_loader.tokens_4096` | `cscm-h5ad` | 1,240,153 | 0.05 ms | 0.84 | 180.3 MB | 0.00 MB | PASS |
| `gpu_train.count_vae_epoch` | `cscm-h5ad` | 216,088 | 18.86 ms | 0.84 | 956.0 MB | 0.00 MB | PASS |
| `gpu_train.token_transformer` | `cscm-h5ad` | 160 | 802.34 ms | 0.84 | 17036.9 MB | 0.00 MB | PASS |
| `gpu_loader.dense_hvg_256` | `cscm-zarr` | 291,886 | 0.32 ms | 0.84 | 96.5 MB | 0.00 MB | PASS |
| `gpu_loader.dense_hvg_4096` | `cscm-zarr` | 1,415,265 | 2.12 ms | 0.84 | 266.4 MB | 0.00 MB | PASS |
| `gpu_loader.dense_hvg_4096_stream` | `cscm-zarr` | 677,243 | 2.10 ms | 0.00 | 299.4 MB | 29.05 MB | PASS |
| `gpu_loader.sparse_csr_4096` | `cscm-zarr` | 1,024,042 | 0.04 ms | 0.84 | 903.5 MB | 0.00 MB | PASS |
| `gpu_loader.tokens_4096` | `cscm-zarr` | 1,247,334 | 0.04 ms | 0.84 | 180.3 MB | 0.00 MB | PASS |
| `gpu_train.count_vae_epoch` | `cscm-zarr` | 214,477 | 19.01 ms | 0.84 | 956.0 MB | 0.00 MB | PASS |
| `gpu_train.token_transformer` | `cscm-zarr` | 157 | 816.58 ms | 0.84 | 17036.9 MB | 0.00 MB | PASS |
| `gpu_loader.dense_hvg_256` | `csr-h5ad` | 5,279 | 0.35 ms | 0.00 | 3.9 MB | 2.05 MB | PASS |
| `gpu_loader.dense_hvg_4096` | `csr-h5ad` | 6,393 | 3.09 ms | 0.00 | 64.0 MB | 32.77 MB | PASS |
| `gpu_train.count_vae_epoch` | `csr-h5ad` | 6,178 | 657.43 ms | 0.00 | 704.0 MB | 32.77 MB | PASS |

### 2.4 Tier B — Tie-Breakers (`curation.*`, `stats.*`, `linalg.*`, `transforms.*`, `de.*`)

| Operation | Mode | System | Median Time | vs `csr-mem` | Peak Working RAM | Key Diagnostic / Guardrail | Verified |
|---|---:|---|---:|---:|---:|---|:---:|
| `curation.shuffle_subset_80pct` | `warm` | `csr-mem` | 2.207 s | 1.00x | 1269.9 MB | — | PASS |
| `curation.concat_8_shards_union` | `warm` | `csr-mem` | 8.231 s | 1.00x | 2184.9 MB | — | PASS |
| `curation.sort_by_condition` | `warm` | `csr-mem` | 3.059 s | 1.00x | 1584.9 MB | — | PASS |
| `linalg.spmm_right_all_64` | `warm` | `csr-mem` | 8.164 s | 1.00x | 863.8 MB | R/L=1.04, norm/raw=0.82x | PASS |
| `linalg.spmm_left_all_64` | `warm` | `csr-mem` | 7.818 s | 1.00x | 793.6 MB | R/L=1.04 | PASS |
| `linalg.spmm_left_subset_0p1pct` | `warm` | `csr-mem` | 22.8 ms | 1.00x | 0.0 MB | prop=0.003 | PASS |
| `linalg.spmm_left_subset_cluster` | `warm` | `csr-mem` | 254.2 ms | 1.00x | 5.4 MB | prop=0.033 | PASS |
| `linalg.pca_hvg_50` | `warm` | `csr-mem` | 1.369 s | 1.00x | 172.7 MB | cos=1.00000, cos=1.00000>=0.999 | PASS |
| `linalg.pathway_scores_512` | `warm` | `csr-mem` | 4.506 s | 1.00x | 793.4 MB | — | PASS |
| `transforms.tfidf_spmm_64` | `warm` | `csr-mem` | 7.858 s | 1.00x | 858.0 MB | tfidf_build=2.387 s (+832 MB) | PASS |
| `transforms.tfidf_pca_50` | `warm` | `csr-mem` | 1.125 s | 1.00x | 147.5 MB | cos=1.00000, tfidf_build=2.387 s (+832 MB), cos=1.00000>=0.999 | PASS |
| `transforms.control_subtract_spmm_64` | `warm` | `csr-mem` * | 7.949 s | 1.00x | 858.0 MB | naive_dense=6.8 GB | PASS |
| `transforms.control_subtract_batch_hvg` | `warm` | `csr-mem` | 730.0 ms | 1.00x | 0.0 MB | producer=701.1 ms | PASS |
| `transforms.zscore_spmm_64` | `warm` | `csr-mem` * | 7.864 s | 1.00x | 928.3 MB | — | PASS |
| `transforms.zscore_batch_hvg` | `warm` | `csr-mem` | 724.8 ms | 1.00x | 0.0 MB | producer=699.2 ms, scale_hvg=91 MB | PASS |
| `curation.shuffle_subset_80pct` | `warm` | `cscm-h5ad` | 436.4 ms | 0.20x | 148.8 MB | — | PASS |
| `curation.concat_8_shards_union` | `warm` | `cscm-h5ad` | 1.544 s | 0.19x | 211.3 MB | — | PASS |
| `curation.sort_by_condition` | `warm` | `cscm-h5ad` | 362.8 ms | 0.12x | 82.1 MB | — | PASS |
| `stats.subset_0p1pct_raw` | `warm` | `cscm-h5ad` | 8.87 ms | 0.76x | 0.0 MB | prop=0.047 | PASS |
| `stats.subset_0p1pct_norm` | `warm` | `cscm-h5ad` | 8.78 ms | 0.97x | 0.0 MB | prop=0.110 | PASS |
| `stats.subset_cluster_norm` | `warm` | `cscm-h5ad` | 20.5 ms | 0.57x | 0.0 MB | prop=0.257 | PASS |
| `linalg.spmm_right_all_64` | `warm` | `cscm-h5ad` | 162.9 ms | 0.02x | 0.0 MB | R/L=1.21, norm/raw=1.13x | PASS |
| `linalg.spmm_left_all_64` | `warm` | `cscm-h5ad` | 134.3 ms | 0.02x | 0.0 MB | R/L=1.21 | PASS |
| `linalg.spmm_left_subset_0p1pct` | `warm` | `cscm-h5ad` | 11.8 ms | 0.52x | 0.0 MB | prop=0.088 | PASS |
| `linalg.spmm_left_subset_cluster` | `warm` | `cscm-h5ad` | 18.3 ms | 0.07x | 0.0 MB | prop=0.136 | PASS |
| `linalg.pca_hvg_50` | `warm` | `cscm-h5ad` | 755.0 ms | 0.55x | 10.8 MB | cos=1.00000, cos=1.00000>=0.999 | PASS |
| `linalg.pathway_scores_512` | `warm` | `cscm-h5ad` | 205.6 ms | 0.05x | 0.0 MB | — | PASS |
| `transforms.tfidf_spmm_64` | `warm` | `cscm-h5ad` | 453.6 ms | 0.06x | 0.0 MB | — | PASS |
| `transforms.tfidf_pca_50` | `warm` | `cscm-h5ad` | 669.9 ms | 0.60x | 0.0 MB | cos=1.00000, cos=1.00000>=0.999 | PASS |
| `transforms.control_subtract_spmm_64` | `warm` | `cscm-h5ad` | 365.2 ms | 0.05x | 67.4 MB | — | PASS |
| `transforms.control_subtract_batch_hvg` | `warm` | `cscm-h5ad` | 322.8 ms | 0.44x | 0.0 MB | producer=289.0 ms | PASS |
| `transforms.control_subtract_batch_hvg` | `cold` | `cscm-h5ad` | 2.415 s | 3.31x | 0.0 MB | amp=0.87x | PASS |
| `transforms.zscore_spmm_64` | `warm` | `cscm-h5ad` | 394.4 ms | 0.05x | 67.4 MB | — | PASS |
| `transforms.zscore_batch_hvg` | `warm` | `cscm-h5ad` | 404.2 ms | 0.56x | 0.0 MB | producer=383.2 ms | PASS |
| `transforms.zscore_batch_hvg` | `cold` | `cscm-h5ad` | 2.447 s | 3.38x | 0.0 MB | amp=0.87x | PASS |
| `de.wilcoxon_cluster_vs_rest` | `warm` | `cscm-h5ad` | 698.9 ms | 0.31x | 385.5 MB | — | PASS |
| `curation.shuffle_subset_80pct` | `warm` | `cscm-zarr` | 559.4 ms | 0.25x | 6.0 MB | — | PASS |
| `curation.concat_8_shards_union` | `warm` | `cscm-zarr` | 1.796 s | 0.22x | 117.6 MB | — | PASS |
| `curation.sort_by_condition` | `warm` | `cscm-zarr` | 588.5 ms | 0.19x | 86.6 MB | — | PASS |
| `stats.subset_0p1pct_raw` | `warm` | `cscm-zarr` | 8.39 ms | 0.71x | 0.0 MB | prop=0.045 | PASS |
| `stats.subset_0p1pct_norm` | `warm` | `cscm-zarr` | 8.97 ms | 0.99x | 0.0 MB | prop=0.113 | PASS |
| `stats.subset_cluster_norm` | `warm` | `cscm-zarr` | 20.4 ms | 0.56x | 0.0 MB | prop=0.256 | PASS |
| `linalg.spmm_right_all_64` | `warm` | `cscm-zarr` | 167.3 ms | 0.02x | 0.0 MB | R/L=1.30, norm/raw=1.17x | PASS |
| `linalg.spmm_left_all_64` | `warm` | `cscm-zarr` | 129.1 ms | 0.02x | 0.0 MB | R/L=1.30 | PASS |
| `linalg.spmm_left_subset_0p1pct` | `warm` | `cscm-zarr` | 11.9 ms | 0.52x | 0.0 MB | prop=0.092 | PASS |
| `linalg.spmm_left_subset_cluster` | `warm` | `cscm-zarr` | 17.9 ms | 0.07x | 0.0 MB | prop=0.139 | PASS |
| `linalg.pca_hvg_50` | `warm` | `cscm-zarr` | 657.9 ms | 0.48x | 10.8 MB | cos=1.00000, cos=1.00000>=0.999 | PASS |
| `linalg.pathway_scores_512` | `warm` | `cscm-zarr` | 203.1 ms | 0.05x | 0.0 MB | — | PASS |
| `transforms.tfidf_spmm_64` | `warm` | `cscm-zarr` | 449.8 ms | 0.06x | 0.0 MB | — | PASS |
| `transforms.tfidf_pca_50` | `warm` | `cscm-zarr` | 661.1 ms | 0.59x | 0.0 MB | cos=1.00000, cos=1.00000>=0.999 | PASS |
| `transforms.control_subtract_spmm_64` | `warm` | `cscm-zarr` | 369.3 ms | 0.05x | 137.6 MB | — | PASS |
| `transforms.control_subtract_batch_hvg` | `warm` | `cscm-zarr` | 330.5 ms | 0.45x | 0.0 MB | producer=302.9 ms | PASS |
| `transforms.control_subtract_batch_hvg` | `cold` | `cscm-zarr` | >=22.915 s | 31.39x | 0.0 MB | amp=1.00x | PASS |
| `transforms.zscore_spmm_64` | `warm` | `cscm-zarr` | 373.2 ms | 0.05x | 67.4 MB | — | PASS |
| `transforms.zscore_batch_hvg` | `warm` | `cscm-zarr` | 383.3 ms | 0.53x | 0.0 MB | producer=356.3 ms | PASS |
| `transforms.zscore_batch_hvg` | `cold` | `cscm-zarr` | >=24.124 s | 33.29x | 0.0 MB | amp=1.00x | PASS |
| `de.wilcoxon_cluster_vs_rest` | `warm` | `cscm-zarr` | 703.1 ms | 0.31x | 385.5 MB | — | PASS |
| `transforms.control_subtract_batch_hvg` | `warm` | `csr-gather` | 172.5 ms | 0.24x | 0.0 MB | producer=145.3 ms | PASS |
| `transforms.zscore_batch_hvg` | `warm` | `csr-gather` | 182.1 ms | 0.25x | 0.0 MB | producer=157.0 ms, scale_hvg=91 MB | PASS |
| `curation.shuffle_subset_80pct` | `warm` | `csr-h5ad` | 3.871 s | 1.75x | 1231.0 MB | — | PASS |
| `curation.concat_8_shards_union` | `warm` | `csr-h5ad` | 9.680 s | 1.18x | 345.1 MB | — | PASS |
| `curation.sort_by_condition` | `warm` | `csr-h5ad` | 3.346 s | 1.09x | 1585.7 MB | — | PASS |
| `linalg.spmm_right_all_64` | `warm` | `csr-h5ad` | 7.931 s | 0.97x | 858.0 MB | R/L=1.00, norm/raw=1.00x | PASS |
| `linalg.spmm_left_all_64` | `warm` | `csr-h5ad` | 7.953 s | 1.02x | 793.6 MB | R/L=1.00 | PASS |
| `linalg.spmm_left_subset_0p1pct` | `warm` | `csr-h5ad` | 23.6 ms | 1.03x | 0.0 MB | prop=0.003 | PASS |
| `linalg.spmm_left_subset_cluster` | `warm` | `csr-h5ad` | 241.2 ms | 0.95x | 0.0 MB | prop=0.030 | PASS |
| `linalg.pca_hvg_50` | `warm` | `csr-h5ad` | 1.178 s | 0.86x | 147.3 MB | cos=1.00000, cos=1.00000>=0.999 | PASS |
| `linalg.pathway_scores_512` | `warm` | `csr-h5ad` | 4.472 s | 0.99x | 793.4 MB | — | PASS |
| `transforms.tfidf_spmm_64` | `warm` | `csr-h5ad` | 7.859 s | 1.00x | 858.0 MB | tfidf_build=2.401 s (+832 MB) | PASS |
| `transforms.tfidf_pca_50` | `warm` | `csr-h5ad` | 1.156 s | 1.03x | 147.5 MB | cos=1.00000, tfidf_build=2.401 s (+832 MB), cos=1.00000>=0.999 | PASS |
| `transforms.control_subtract_spmm_64` | `warm` | `csr-h5ad` * | 7.979 s | 1.00x | 858.0 MB | naive_dense=6.8 GB | PASS |
| `transforms.control_subtract_batch_hvg` | `warm` | `csr-h5ad` | >=23.671 s | 32.43x | 791.6 MB | — | PASS |
| `transforms.control_subtract_batch_hvg` | `cold` | `csr-h5ad` | >=25.368 s | 34.75x | 791.6 MB | amp=0.50x | PASS |
| `transforms.zscore_spmm_64` | `warm` | `csr-h5ad` * | 7.904 s | 1.01x | 928.3 MB | — | PASS |
| `transforms.zscore_batch_hvg` | `warm` | `csr-h5ad` | >=23.675 s | 32.66x | 791.6 MB | scale_hvg=91 MB | PASS |
| `transforms.zscore_batch_hvg` | `cold` | `csr-h5ad` | >=25.648 s | 35.39x | 791.6 MB | amp=0.50x, scale_hvg=91 MB | PASS |
| `curation.shuffle_subset_80pct` | `warm` | `csr-zarr` | 40.963 s | 18.56x | 6001.0 MB | — | PASS |
| `curation.concat_8_shards_union` | `warm` | `csr-zarr` | 8.346 s | 1.01x | 157.3 MB | — | PASS |
| `curation.sort_by_condition` | `warm` | `csr-zarr` | 3.845 s | 1.26x | 1581.3 MB | — | PASS |
| `linalg.spmm_right_all_64` | `warm` | `csr-zarr` | 8.011 s | 0.98x | 858.0 MB | R/L=0.99, norm/raw=1.00x | PASS |
| `linalg.spmm_left_all_64` | `warm` | `csr-zarr` | 8.053 s | 1.03x | 793.6 MB | R/L=0.99 | PASS |
| `linalg.spmm_left_subset_0p1pct` | `warm` | `csr-zarr` | 23.6 ms | 1.04x | 0.0 MB | prop=0.003 | PASS |
| `linalg.spmm_left_subset_cluster` | `warm` | `csr-zarr` | 255.5 ms | 1.01x | 0.0 MB | prop=0.032 | PASS |
| `linalg.pca_hvg_50` | `warm` | `csr-zarr` | 1.176 s | 0.86x | 147.3 MB | cos=1.00000, cos=1.00000>=0.999 | PASS |
| `linalg.pathway_scores_512` | `warm` | `csr-zarr` | 4.480 s | 0.99x | 793.4 MB | — | PASS |
| `transforms.tfidf_spmm_64` | `warm` | `csr-zarr` | 7.926 s | 1.01x | 858.0 MB | tfidf_build=2.400 s (+832 MB) | PASS |
| `transforms.tfidf_pca_50` | `warm` | `csr-zarr` | 1.155 s | 1.03x | 147.3 MB | cos=1.00000, tfidf_build=2.400 s (+832 MB), cos=1.00000>=0.999 | PASS |
| `transforms.control_subtract_spmm_64` | `warm` | `csr-zarr` * | 7.964 s | 1.00x | 858.0 MB | naive_dense=6.8 GB | PASS |
| `transforms.control_subtract_batch_hvg` | `warm` | `csr-zarr` | >=10.803 s | 14.80x | 124.4 MB | — | PASS |
| `transforms.control_subtract_batch_hvg` | `cold` | `csr-zarr` | >=11.887 s | 16.28x | 1.0 MB | amp=0.50x | PASS |
| `transforms.zscore_spmm_64` | `warm` | `csr-zarr` * | 7.910 s | 1.01x | 928.3 MB | — | PASS |
| `transforms.zscore_batch_hvg` | `warm` | `csr-zarr` | >=10.866 s | 14.99x | 2.6 MB | scale_hvg=91 MB | PASS |
| `transforms.zscore_batch_hvg` | `cold` | `csr-zarr` | >=11.830 s | 16.32x | 0.1 MB | amp=0.50x, scale_hvg=91 MB | PASS |
| `curation.shuffle_subset_80pct` | `warm` | `csc-mem` | 2.778 s | 1.26x | 1269.2 MB | — | PASS |
| `curation.concat_8_shards_union` | `warm` | `csc-mem` * | 6.652 s | 0.81x | 2060.2 MB | — | PASS |
| `curation.sort_by_condition` | `warm` | `csc-mem` | 8.850 s | 2.89x | 1586.2 MB | — | PASS |
| `linalg.spmm_right_all_64` | `warm` | `csc-mem` | 4.658 s | 0.57x | 858.0 MB | R/L=0.94, norm/raw=0.99x | PASS |
| `linalg.spmm_left_all_64` | `warm` | `csc-mem` | 4.951 s | 0.63x | 793.6 MB | R/L=0.94 | PASS |
| `linalg.spmm_left_subset_0p1pct` | `warm` | `csc-mem` | 200.8 ms | 8.79x | 0.0 MB | prop=0.041 | PASS |
| `linalg.spmm_left_subset_cluster` | `warm` | `csc-mem` | 368.7 ms | 1.45x | 0.0 MB | prop=0.074 | PASS |
| `linalg.pca_hvg_50` | `warm` | `csc-mem` | 910.6 ms | 0.67x | 147.3 MB | cos=1.00000, cos=1.00000>=0.999 | PASS |
| `linalg.pathway_scores_512` | `warm` | `csc-mem` | 1.872 s | 0.42x | 793.4 MB | — | PASS |
| `transforms.tfidf_spmm_64` | `warm` | `csc-mem` | 4.778 s | 0.61x | 858.0 MB | tfidf_build=2.297 s (+833 MB) | PASS |
| `transforms.tfidf_pca_50` | `warm` | `csc-mem` | 914.1 ms | 0.81x | 147.3 MB | cos=1.00000, tfidf_build=2.297 s (+833 MB), cos=1.00000>=0.999 | PASS |
| `transforms.control_subtract_spmm_64` | `warm` | `csc-mem` * | 4.722 s | 0.59x | 858.0 MB | naive_dense=6.8 GB | PASS |
| `transforms.control_subtract_batch_hvg` | `warm` | `csc-mem` | >=17.783 s | 24.36x | 0.0 MB | — | PASS |
| `transforms.zscore_spmm_64` | `warm` | `csc-mem` * | 4.688 s | 0.60x | 928.3 MB | — | PASS |
| `transforms.zscore_batch_hvg` | `warm` | `csc-mem` | >=17.707 s | 24.43x | 0.0 MB | scale_hvg=91 MB | PASS |
| `de.wilcoxon_cluster_vs_rest` | `warm` | `csc-mem` | 2.100 s | 0.94x | 326.8 MB | — | PASS |
| `curation.shuffle_subset_80pct` | `warm` | `csc-h5ad` | 7.389 s | 3.35x | 2072.0 MB | — | PASS |
| `curation.concat_8_shards_union` | `warm` | `csc-h5ad` * | 8.174 s | 0.99x | 2063.1 MB | — | PASS |
| `curation.sort_by_condition` | `warm` | `csc-h5ad` | 9.124 s | 2.98x | 1582.9 MB | — | PASS |
| `linalg.spmm_right_all_64` | `warm` | `csc-h5ad` | 4.724 s | 0.58x | 858.0 MB | R/L=0.99, norm/raw=1.00x | PASS |
| `linalg.spmm_left_all_64` | `warm` | `csc-h5ad` | 4.762 s | 0.61x | 793.6 MB | R/L=0.99 | PASS |
| `linalg.spmm_left_subset_0p1pct` | `warm` | `csc-h5ad` | 200.9 ms | 8.80x | 0.0 MB | prop=0.042 | PASS |
| `linalg.spmm_left_subset_cluster` | `warm` | `csc-h5ad` | 366.8 ms | 1.44x | 0.0 MB | prop=0.077 | PASS |
| `linalg.pca_hvg_50` | `warm` | `csc-h5ad` | 904.0 ms | 0.66x | 147.3 MB | cos=1.00000, cos=1.00000>=0.999 | PASS |
| `linalg.pathway_scores_512` | `warm` | `csc-h5ad` | 1.865 s | 0.41x | 793.4 MB | — | PASS |
| `transforms.tfidf_spmm_64` | `warm` | `csc-h5ad` | 4.740 s | 0.60x | 858.0 MB | tfidf_build=2.290 s (+833 MB) | PASS |
| `transforms.tfidf_pca_50` | `warm` | `csc-h5ad` | 893.6 ms | 0.79x | 147.3 MB | cos=1.00000, tfidf_build=2.290 s (+833 MB), cos=1.00000>=0.999 | PASS |
| `transforms.control_subtract_spmm_64` | `warm` | `csc-h5ad` * | 4.772 s | 0.60x | 858.0 MB | naive_dense=6.8 GB | PASS |
| `transforms.control_subtract_batch_hvg` | `warm` | `csc-h5ad` | >=23.213 s | 31.80x | 791.6 MB | — | PASS |
| `transforms.control_subtract_batch_hvg` | `cold` | `csc-h5ad` | >=25.008 s | 34.26x | 791.6 MB | amp=0.50x | PASS |
| `transforms.zscore_spmm_64` | `warm` | `csc-h5ad` * | 4.662 s | 0.59x | 928.3 MB | — | PASS |
| `transforms.zscore_batch_hvg` | `warm` | `csc-h5ad` | >=23.233 s | 32.06x | 791.6 MB | scale_hvg=91 MB | PASS |
| `transforms.zscore_batch_hvg` | `cold` | `csc-h5ad` | >=25.188 s | 34.75x | 791.6 MB | amp=0.50x, scale_hvg=91 MB | PASS |
| `de.wilcoxon_cluster_vs_rest` | `warm` | `csc-h5ad` | 2.082 s | 0.93x | 240.3 MB | — | PASS |
| `curation.shuffle_subset_80pct` | `warm` | `csc-zarr` | 8.407 s | 3.81x | 2378.1 MB | — | PASS |
| `curation.concat_8_shards_union` | `warm` | `csc-zarr` * | 8.900 s | 1.08x | 2193.0 MB | — | PASS |
| `curation.sort_by_condition` | `warm` | `csc-zarr` | 9.565 s | 3.13x | 1585.9 MB | — | PASS |
| `linalg.spmm_right_all_64` | `warm` | `csc-zarr` | 4.583 s | 0.56x | 858.0 MB | R/L=0.96, norm/raw=0.98x | PASS |
| `linalg.spmm_left_all_64` | `warm` | `csc-zarr` | 4.753 s | 0.61x | 793.6 MB | R/L=0.96 | PASS |
| `linalg.spmm_left_subset_0p1pct` | `warm` | `csc-zarr` | 201.1 ms | 8.81x | 0.0 MB | prop=0.042 | PASS |
| `linalg.spmm_left_subset_cluster` | `warm` | `csc-zarr` | 370.0 ms | 1.46x | 0.0 MB | prop=0.078 | PASS |
| `linalg.pca_hvg_50` | `warm` | `csc-zarr` | 892.2 ms | 0.65x | 147.3 MB | cos=1.00000, cos=1.00000>=0.999 | PASS |
| `linalg.pathway_scores_512` | `warm` | `csc-zarr` | 1.867 s | 0.41x | 793.4 MB | — | PASS |
| `transforms.tfidf_spmm_64` | `warm` | `csc-zarr` | 4.620 s | 0.59x | 858.0 MB | tfidf_build=2.295 s (+833 MB) | PASS |
| `transforms.tfidf_pca_50` | `warm` | `csc-zarr` | 897.1 ms | 0.80x | 147.3 MB | cos=1.00000, tfidf_build=2.295 s (+833 MB), cos=1.00000>=0.999 | PASS |
| `transforms.control_subtract_spmm_64` | `warm` | `csc-zarr` * | 4.712 s | 0.59x | 858.0 MB | naive_dense=6.8 GB | PASS |
| `transforms.control_subtract_batch_hvg` | `warm` | `csc-zarr` | >=93.966 s | 128.72x | 1188.7 MB | — | PASS |
| `transforms.control_subtract_batch_hvg` | `cold` | `csc-zarr` | >=100.192 s | 137.25x | 1188.8 MB | amp=0.50x | PASS |
| `transforms.zscore_spmm_64` | `warm` | `csc-zarr` * | 4.568 s | 0.58x | 928.3 MB | — | PASS |
| `transforms.zscore_batch_hvg` | `warm` | `csc-zarr` | >=93.763 s | 129.37x | 1188.1 MB | scale_hvg=91 MB | PASS |
| `transforms.zscore_batch_hvg` | `cold` | `csc-zarr` | >=99.845 s | 137.76x | 1188.8 MB | amp=0.50x, scale_hvg=91 MB | PASS |
| `de.wilcoxon_cluster_vs_rest` | `warm` | `csc-zarr` | 2.080 s | 0.93x | 223.7 MB | — | PASS |
| `curation.shuffle_subset_80pct` | `warm` | `bpcells-cell` | 1.015 s | 0.46x | 0.3 MB | — | PASS |
| `curation.concat_8_shards_union` | `warm` | `bpcells-cell` * | 3.271 s | 0.40x | 897.6 MB | — | PASS |
| `curation.sort_by_condition` | `warm` | `bpcells-cell` | 1.152 s | 0.38x | 1.7 MB | — | PASS |
| `stats.subset_0p1pct_raw` | `warm` | `bpcells-cell` | 22.5 ms | 1.92x | 3.3 MB | prop=0.043 | PASS |
| `stats.subset_0p1pct_norm` | `warm` | `bpcells-cell` | 18.8 ms | 2.08x | 0.0 MB | prop=0.030 | PASS |
| `stats.subset_cluster_norm` | `warm` | `bpcells-cell` | 100.8 ms | 2.79x | 0.0 MB | prop=0.161 | PASS |
| `linalg.spmm_right_all_64` | `warm` | `bpcells-cell` | 896.8 ms | 0.11x | 210.7 MB | R/L=0.14, norm/raw=1.51x | PASS |
| `linalg.spmm_left_all_64` | `warm` | `bpcells-cell` | 6.451 s | 0.83x | 5183.1 MB | R/L=0.14 | PASS |
| `linalg.spmm_left_subset_0p1pct` | `warm` | `bpcells-cell` | 320.9 ms | 14.05x | 210.5 MB | prop=0.050 | PASS |
| `linalg.spmm_left_subset_cluster` | `warm` | `bpcells-cell` | 654.8 ms | 2.58x | 209.5 MB | prop=0.102 | PASS |
| `linalg.pca_hvg_50` | `warm` | `bpcells-cell` * | 1.806 s | 1.32x | 301.8 MB | cos=1.00000, cos=1.00000>=0.999 | PASS |
| `linalg.pathway_scores_512` | `warm` | `bpcells-cell` | 4.788 s | 1.06x | 1825.6 MB | — | PASS |
| `transforms.tfidf_spmm_64` | `warm` | `bpcells-cell` | 1.294 s | 0.16x | 332.8 MB | — | PASS |
| `transforms.tfidf_pca_50` | `warm` | `bpcells-cell` * | 1.592 s | 1.42x | 298.2 MB | cos=1.00000, cos=1.00000>=0.999 | PASS |
| `transforms.control_subtract_spmm_64` | `warm` | `bpcells-cell` | 1.669 s | 0.21x | 563.8 MB | — | PASS |
| `transforms.control_subtract_batch_hvg` | `warm` | `bpcells-cell` | 3.446 s | 4.72x | 72.1 MB | — | PASS |
| `transforms.control_subtract_batch_hvg` | `cold` | `bpcells-cell` | 4.567 s | 6.26x | 42.7 MB | amp=0.99x | PASS |
| `transforms.zscore_spmm_64` | `warm` | `bpcells-cell` | 2.629 s | 0.33x | 1721.2 MB | — | PASS |
| `transforms.zscore_batch_hvg` | `warm` | `bpcells-cell` | 3.459 s | 4.77x | 122.9 MB | — | PASS |
| `transforms.zscore_batch_hvg` | `cold` | `bpcells-cell` | 4.641 s | 6.40x | 48.6 MB | amp=0.99x | PASS |
| `de.wilcoxon_cluster_vs_rest` | `warm` | `bpcells-cell` * | >=690.812 s | 308.49x | 112.4 MB | — | PASS |
| `curation.shuffle_subset_80pct` | `warm` | `bpcells-feature` | 5.985 s | 2.71x | 1024.5 MB | — | PASS |
| `curation.concat_8_shards_union` | `warm` | `bpcells-feature` * | 28.279 s | 3.44x | 2531.4 MB | — | PASS |
| `curation.sort_by_condition` | `warm` | `bpcells-feature` | 7.183 s | 2.35x | 1024.0 MB | — | PASS |
| `stats.subset_0p1pct_raw` | `warm` | `bpcells-feature` | 423.2 ms | 36.08x | 287.4 MB | prop=0.614 | PASS |
| `stats.subset_0p1pct_norm` | `warm` | `bpcells-feature` | 504.3 ms | 55.58x | 0.0 MB | prop=0.733 | PASS |
| `stats.subset_cluster_norm` | `warm` | `bpcells-feature` | 518.2 ms | 14.33x | 0.0 MB | prop=0.753 | PASS |
| `linalg.spmm_right_all_64` | `warm` | `bpcells-feature` | 1.238 s | 0.15x | 233.4 MB | R/L=1.09, norm/raw=1.10x | PASS |
| `linalg.spmm_left_all_64` | `warm` | `bpcells-feature` | 1.141 s | 0.15x | 140.4 MB | R/L=1.09 | PASS |
| `linalg.spmm_left_subset_0p1pct` | `warm` | `bpcells-feature` | 700.9 ms | 30.68x | 279.6 MB | prop=0.614 | PASS |
| `linalg.spmm_left_subset_cluster` | `warm` | `bpcells-feature` | 753.1 ms | 2.96x | 280.0 MB | prop=0.660 | PASS |
| `linalg.pca_hvg_50` | `warm` | `bpcells-feature` * | 1.179 s | 0.86x | 0.0 MB | cos=1.00000, cos=1.00000>=0.999 | PASS |
| `linalg.pathway_scores_512` | `warm` | `bpcells-feature` | >=10.000 s | 2.22x | 2993.9 MB | — | — |
| `transforms.tfidf_spmm_64` | `warm` | `bpcells-feature` | 1.334 s | 0.17x | 298.1 MB | — | PASS |
| `transforms.tfidf_pca_50` | `warm` | `bpcells-feature` * | 1.248 s | 1.11x | 85.3 MB | cos=1.00000, cos=1.00000>=0.999 | PASS |
| `transforms.control_subtract_spmm_64` | `warm` | `bpcells-feature` | 1.414 s | 0.18x | 324.7 MB | — | PASS |
| `transforms.control_subtract_batch_hvg` | `warm` | `bpcells-feature` | 5.151 s | 7.06x | 113.2 MB | — | PASS |
| `transforms.control_subtract_batch_hvg` | `cold` | `bpcells-feature` | 5.301 s | 7.26x | 58.4 MB | amp=0.84x | PASS |
| `transforms.zscore_spmm_64` | `warm` | `bpcells-feature` | 1.285 s | 0.16x | 425.0 MB | — | PASS |
| `transforms.zscore_batch_hvg` | `warm` | `bpcells-feature` | 5.009 s | 6.91x | 109.2 MB | — | PASS |
| `transforms.zscore_batch_hvg` | `cold` | `bpcells-feature` | 5.367 s | 7.40x | 70.1 MB | amp=0.84x | PASS |
| `de.wilcoxon_cluster_vs_rest` | `warm` | `bpcells-feature` * | >=472.532 s | 211.02x | 287.6 MB | — | PASS |
| `curation.shuffle_subset_80pct` | `warm` | `bpcells-cell-h5` | 5.597 s | 2.54x | 0.6 MB | — | PASS |
| `curation.concat_8_shards_union` | `warm` | `bpcells-cell-h5` * | 3.824 s | 0.46x | 866.5 MB | — | PASS |
| `curation.sort_by_condition` | `warm` | `bpcells-cell-h5` | 6.558 s | 2.14x | 17.1 MB | — | PASS |
| `stats.subset_0p1pct_raw` | `warm` | `bpcells-cell-h5` | 31.9 ms | 2.72x | 0.0 MB | prop=0.028 | PASS |
| `stats.subset_0p1pct_norm` | `warm` | `bpcells-cell-h5` | 28.0 ms | 3.09x | 0.0 MB | prop=0.023 | PASS |
| `stats.subset_cluster_norm` | `warm` | `bpcells-cell-h5` | 217.6 ms | 6.02x | 0.0 MB | prop=0.178 | PASS |
| `linalg.spmm_right_all_64` | `warm` | `bpcells-cell-h5` | 1.325 s | 0.16x | 211.8 MB | R/L=0.20, norm/raw=1.09x | PASS |
| `linalg.spmm_left_all_64` | `warm` | `bpcells-cell-h5` | 6.553 s | 0.84x | 5156.8 MB | R/L=0.20 | PASS |
| `linalg.spmm_left_subset_0p1pct` | `warm` | `bpcells-cell-h5` | 349.9 ms | 15.32x | 209.6 MB | prop=0.053 | PASS |
| `linalg.spmm_left_subset_cluster` | `warm` | `bpcells-cell-h5` | 843.6 ms | 3.32x | 209.3 MB | prop=0.129 | PASS |
| `linalg.pca_hvg_50` | `warm` | `bpcells-cell-h5` * | 2.687 s | 1.96x | 306.1 MB | cos=1.00000, cos=1.00000>=0.999 | PASS |
| `linalg.pathway_scores_512` | `warm` | `bpcells-cell-h5` | 4.670 s | 1.04x | 1825.6 MB | — | PASS |
| `transforms.tfidf_spmm_64` | `warm` | `bpcells-cell-h5` | 1.635 s | 0.21x | 344.8 MB | — | PASS |
| `transforms.tfidf_pca_50` | `warm` | `bpcells-cell-h5` * | 2.472 s | 2.20x | 41.0 MB | cos=1.00000, cos=1.00000>=0.999 | PASS |
| `transforms.control_subtract_spmm_64` | `warm` | `bpcells-cell-h5` | 1.973 s | 0.25x | 347.3 MB | — | PASS |
| `transforms.control_subtract_batch_hvg` | `warm` | `bpcells-cell-h5` | 9.680 s | 13.26x | 0.0 MB | — | PASS |
| `transforms.control_subtract_batch_hvg` | `cold` | `bpcells-cell-h5` | >=10.948 s | 15.00x | 0.0 MB | amp=0.96x | PASS |
| `transforms.zscore_spmm_64` | `warm` | `bpcells-cell-h5` | 2.638 s | 0.34x | 1553.8 MB | — | PASS |
| `transforms.zscore_batch_hvg` | `warm` | `bpcells-cell-h5` | 9.600 s | 13.24x | 0.0 MB | — | PASS |
| `transforms.zscore_batch_hvg` | `cold` | `bpcells-cell-h5` | >=10.834 s | 14.95x | 0.0 MB | amp=0.96x | PASS |
| `de.wilcoxon_cluster_vs_rest` | `warm` | `bpcells-cell-h5` * | >=809.701 s | 361.58x | 0.0 MB | — | PASS |
| `curation.shuffle_subset_80pct` | `warm` | `bpcells-feature-h5` | 7.469 s | 3.38x | 1024.6 MB | — | PASS |
| `curation.concat_8_shards_union` | `warm` | `bpcells-feature-h5` * | 29.804 s | 3.62x | 2799.9 MB | — | PASS |
| `curation.sort_by_condition` | `warm` | `bpcells-feature-h5` | 8.868 s | 2.90x | 1024.0 MB | — | PASS |
| `stats.subset_0p1pct_raw` | `warm` | `bpcells-feature-h5` | 1.001 s | 85.36x | 316.4 MB | prop=0.552 | PASS |
| `stats.subset_0p1pct_norm` | `warm` | `bpcells-feature-h5` | 1.082 s | 119.23x | 0.0 MB | prop=1.020 | PASS |
| `stats.subset_cluster_norm` | `warm` | `bpcells-feature-h5` | 1.091 s | 30.18x | 0.0 MB | prop=1.029 | PASS |
| `linalg.spmm_right_all_64` | `warm` | `bpcells-feature-h5` | 1.347 s | 0.16x | 231.4 MB | R/L=0.90, norm/raw=1.11x | PASS |
| `linalg.spmm_left_all_64` | `warm` | `bpcells-feature-h5` | 1.489 s | 0.19x | 69.4 MB | R/L=0.90 | PASS |
| `linalg.spmm_left_subset_0p1pct` | `warm` | `bpcells-feature-h5` | 879.4 ms | 38.50x | 210.8 MB | prop=0.590 | PASS |
| `linalg.spmm_left_subset_cluster` | `warm` | `bpcells-feature-h5` | 1.344 s | 5.29x | 280.4 MB | prop=0.902 | PASS |
| `linalg.pca_hvg_50` | `warm` | `bpcells-feature-h5` * | 4.103 s | 3.00x | 20.8 MB | cos=1.00000, cos=1.00000>=0.999 | PASS |
| `linalg.pathway_scores_512` | `warm` | `bpcells-feature-h5` | >=10.000 s | 2.22x | 2993.2 MB | — | — |
| `transforms.tfidf_spmm_64` | `warm` | `bpcells-feature-h5` | 1.410 s | 0.18x | 438.7 MB | — | PASS |
| `transforms.tfidf_pca_50` | `warm` | `bpcells-feature-h5` * | 4.154 s | 3.69x | 89.6 MB | cos=1.00000, cos=1.00000>=0.999 | PASS |
| `transforms.control_subtract_spmm_64` | `warm` | `bpcells-feature-h5` | 1.436 s | 0.18x | 376.6 MB | — | PASS |
| `transforms.control_subtract_batch_hvg` | `warm` | `bpcells-feature-h5` | >=42.457 s | 58.16x | 0.0 MB | — | PASS |
| `transforms.control_subtract_batch_hvg` | `cold` | `bpcells-feature-h5` | >=46.262 s | 63.37x | 0.0 MB | amp=0.91x | PASS |
| `transforms.zscore_spmm_64` | `warm` | `bpcells-feature-h5` | 1.359 s | 0.17x | 290.5 MB | — | PASS |
| `transforms.zscore_batch_hvg` | `warm` | `bpcells-feature-h5` | >=41.152 s | 56.78x | 0.0 MB | — | PASS |
| `transforms.zscore_batch_hvg` | `cold` | `bpcells-feature-h5` | >=44.959 s | 62.03x | 1.8 MB | amp=0.91x | PASS |
| `de.wilcoxon_cluster_vs_rest` | `warm` | `bpcells-feature-h5` * | >=481.007 s | 214.80x | 171.2 MB | — | PASS |
| `stats.subset_0p1pct_raw` | `warm` | `csr-mem` | 11.7 ms | 1.00x | 34.2 MB | prop=0.005 | PASS |
| `stats.subset_0p1pct_norm` | `warm` | `csr-mem` | 9.07 ms | 1.00x | 32.8 MB | prop=0.100 | PASS |
| `stats.subset_cluster_norm` | `warm` | `csr-mem` | 36.2 ms | 1.00x | 80.0 MB | prop=0.398 | PASS |
| `de.wilcoxon_cluster_vs_rest` | `warm` | `csr-mem` | 2.239 s | 1.00x | 287.5 MB | — | PASS |
| `stats.subset_0p1pct_raw` | `warm` | `csr-h5ad` | 7.29 ms | 0.62x | 0.0 MB | prop=0.003 | PASS |
| `stats.subset_0p1pct_norm` | `warm` | `csr-h5ad` | 7.03 ms | 0.78x | 0.0 MB | prop=0.067 | PASS |
| `stats.subset_cluster_norm` | `warm` | `csr-h5ad` | 36.7 ms | 1.02x | 77.8 MB | prop=0.351 | PASS |
| `de.wilcoxon_cluster_vs_rest` | `warm` | `csr-h5ad` | 2.188 s | 0.98x | 232.7 MB | — | PASS |
| `stats.subset_0p1pct_raw` | `warm` | `csr-zarr` | 7.58 ms | 0.65x | 0.0 MB | prop=0.003 | PASS |
| `stats.subset_0p1pct_norm` | `warm` | `csr-zarr` | 7.09 ms | 0.78x | 0.0 MB | prop=0.077 | PASS |
| `stats.subset_cluster_norm` | `warm` | `csr-zarr` | 33.9 ms | 0.94x | 42.0 MB | prop=0.366 | PASS |
| `de.wilcoxon_cluster_vs_rest` | `warm` | `csr-zarr` | 2.202 s | 0.98x | 266.4 MB | — | PASS |
| `stats.subset_0p1pct_raw` | `warm` | `csc-mem` | 201.5 ms | 17.17x | 0.0 MB | prop=0.097 | PASS |
| `stats.subset_0p1pct_norm` | `warm` | `csc-mem` | 188.0 ms | 20.72x | 0.0 MB | prop=9.507 | PASS |
| `stats.subset_cluster_norm` | `warm` | `csc-mem` | 276.8 ms | 7.66x | 41.6 MB | prop=13.996 | PASS |
| `stats.subset_0p1pct_raw` | `warm` | `csc-h5ad` | 201.0 ms | 17.14x | 0.0 MB | prop=0.097 | PASS |
| `stats.subset_0p1pct_norm` | `warm` | `csc-h5ad` | 187.6 ms | 20.68x | 0.0 MB | prop=9.464 | PASS |
| `stats.subset_cluster_norm` | `warm` | `csc-h5ad` | 279.3 ms | 7.73x | 42.7 MB | prop=14.090 | PASS |
| `stats.subset_0p1pct_raw` | `warm` | `csc-zarr` | 200.4 ms | 17.08x | 0.0 MB | prop=0.097 | PASS |
| `stats.subset_0p1pct_norm` | `warm` | `csc-zarr` | 186.6 ms | 20.56x | 0.0 MB | prop=9.432 | PASS |
| `stats.subset_cluster_norm` | `warm` | `csc-zarr` | 277.4 ms | 7.67x | 42.7 MB | prop=14.026 | PASS |

### 2.5 Tier C — Guardrails (`storage.materialize_normalized`, `transforms.raw_spmm_64`, `stats.*`, `feature_read.*`)

| Operation | Mode | System | Median Time | vs `csr-mem` | Peak Working RAM | Key Diagnostic / Guardrail | Verified |
|---|---:|---|---:|---:|---:|---|:---:|
| `storage.materialize_normalized` | `warm` | `csr-mem` | 3.776 s | 1.00x | 2107.2 MB | eager_float32_copy | PASS |
| `subset.all_obs_norm_hvg` | `warm` | `csr-mem` | 270.1 ms | 1.00x | 0.0 MB | — | PASS |
| `linalg.spmm_left_hvg_64` | `warm` | `csr-mem` | 275.5 ms | 1.00x | 0.0 MB | — | PASS |
| `transforms.raw_spmm_64` | `warm` | `csr-mem` | >=10.000 s | 1.00x | 4761.4 MB | norm/raw=0.82x | — |
| `feature_read.single_high` | `warm` | `csr-mem` | 208.0 ms | 1.00x | 0.0 MB | — | PASS |
| `feature_read.single_med` | `warm` | `csr-mem` | 206.6 ms | 1.00x | 0.0 MB | — | PASS |
| `feature_read.single_low` | `warm` | `csr-mem` | 206.7 ms | 1.00x | 0.0 MB | — | PASS |
| `feature_read.markers_64_dense_norm` | `warm` | `csr-mem` | 210.0 ms | 1.00x | 0.0 MB | — | PASS |
| `feature_read.markers_64_sparse_raw` | `warm` | `csr-mem` | 209.7 ms | 1.00x | 0.0 MB | — | PASS |
| `storage.materialize_normalized` | `warm` | `cscm-h5ad` | 0.00 ms | 0.00x | 0.0 MB | lazy_on_the_fly | PASS |
| `subset.all_obs_norm_hvg` | `warm` | `cscm-h5ad` | 109.5 ms | 0.41x | 0.0 MB | — | PASS |
| `subset.all_obs_norm_hvg` | `cold` | `cscm-h5ad` | 406.2 ms | 1.50x | 80.5 MB | amp=1.00x | PASS |
| `stats.full_qc_raw` | `warm` | `cscm-h5ad` | 188.4 ms | 0.08x | 0.0 MB | — | PASS |
| `stats.full_qc_raw` | `cold` | `cscm-h5ad` | 487.1 ms | 0.21x | 79.5 MB | amp=1.00x | PASS |
| `stats.full_mean_var_norm` | `warm` | `cscm-h5ad` | 79.9 ms | 0.88x | 0.0 MB | — | PASS |
| `stats.grouped_clusters` | `warm` | `cscm-h5ad` | 477.3 ms | 0.18x | 35.1 MB | — | PASS |
| `stats.grouped_markers_64` | `warm` | `cscm-h5ad` | 66.9 ms | 0.31x | 0.0 MB | — | PASS |
| `linalg.spmm_left_hvg_64` | `warm` | `cscm-h5ad` | 45.4 ms | 0.16x | 0.0 MB | — | PASS |
| `transforms.raw_spmm_64` | `warm` | `cscm-h5ad` | 144.5 ms | 0.01x | 0.0 MB | norm/raw=1.13x | PASS |
| `feature_read.single_high` | `warm` | `cscm-h5ad` | 6.70 ms | 0.03x | 0.0 MB | — | PASS |
| `feature_read.single_high` | `cold` | `cscm-h5ad` | 284.6 ms | 1.37x | 83.0 MB | amp=1.00x | PASS |
| `feature_read.single_med` | `warm` | `cscm-h5ad` | 7.01 ms | 0.03x | 0.0 MB | — | PASS |
| `feature_read.single_med` | `cold` | `cscm-h5ad` | 284.6 ms | 1.38x | 83.0 MB | amp=1.00x | PASS |
| `feature_read.single_low` | `warm` | `cscm-h5ad` | 6.47 ms | 0.03x | 0.0 MB | — | PASS |
| `feature_read.single_low` | `cold` | `cscm-h5ad` | 286.1 ms | 1.38x | 83.0 MB | amp=1.00x | PASS |
| `feature_read.markers_64_dense_norm` | `warm` | `cscm-h5ad` | 13.5 ms | 0.06x | 0.0 MB | — | PASS |
| `feature_read.markers_64_dense_norm` | `cold` | `cscm-h5ad` | 288.5 ms | 1.37x | 80.1 MB | amp=1.00x | PASS |
| `feature_read.markers_64_sparse_raw` | `warm` | `cscm-h5ad` | 20.6 ms | 0.10x | 0.0 MB | — | PASS |
| `feature_read.markers_64_sparse_raw` | `cold` | `cscm-h5ad` | 296.4 ms | 1.41x | 82.9 MB | amp=1.00x | PASS |
| `storage.materialize_normalized` | `warm` | `cscm-zarr` | 0.00 ms | 0.00x | 0.0 MB | lazy_on_the_fly | PASS |
| `subset.all_obs_norm_hvg` | `warm` | `cscm-zarr` | 109.7 ms | 0.41x | 0.0 MB | — | PASS |
| `subset.all_obs_norm_hvg` | `cold` | `cscm-zarr` | 326.7 ms | 1.21x | 80.1 MB | amp=1.01x | PASS |
| `stats.full_qc_raw` | `warm` | `cscm-zarr` | 187.1 ms | 0.08x | 0.0 MB | — | PASS |
| `stats.full_qc_raw` | `cold` | `cscm-zarr` | 481.0 ms | 0.21x | 79.5 MB | amp=1.01x | PASS |
| `stats.full_mean_var_norm` | `warm` | `cscm-zarr` | 79.6 ms | 0.88x | 0.0 MB | — | PASS |
| `stats.grouped_clusters` | `warm` | `cscm-zarr` | 479.3 ms | 0.19x | 34.3 MB | — | PASS |
| `stats.grouped_markers_64` | `warm` | `cscm-zarr` | 68.3 ms | 0.31x | 0.0 MB | — | PASS |
| `linalg.spmm_left_hvg_64` | `warm` | `cscm-zarr` | 45.3 ms | 0.16x | 0.0 MB | — | PASS |
| `transforms.raw_spmm_64` | `warm` | `cscm-zarr` | 143.2 ms | 0.01x | 0.0 MB | norm/raw=1.17x | PASS |
| `feature_read.single_high` | `warm` | `cscm-zarr` | 6.79 ms | 0.03x | 0.0 MB | — | PASS |
| `feature_read.single_high` | `cold` | `cscm-zarr` | 240.8 ms | 1.16x | 83.2 MB | amp=1.01x | PASS |
| `feature_read.single_med` | `warm` | `cscm-zarr` | 6.63 ms | 0.03x | 0.0 MB | — | PASS |
| `feature_read.single_med` | `cold` | `cscm-zarr` | 264.9 ms | 1.28x | 83.1 MB | amp=1.01x | PASS |
| `feature_read.single_low` | `warm` | `cscm-zarr` | 6.56 ms | 0.03x | 0.0 MB | — | PASS |
| `feature_read.single_low` | `cold` | `cscm-zarr` | 264.5 ms | 1.28x | 83.0 MB | amp=1.01x | PASS |
| `feature_read.markers_64_dense_norm` | `warm` | `cscm-zarr` | 14.4 ms | 0.07x | 0.0 MB | — | PASS |
| `feature_read.markers_64_dense_norm` | `cold` | `cscm-zarr` | 275.7 ms | 1.31x | 80.4 MB | amp=1.01x | PASS |
| `feature_read.markers_64_sparse_raw` | `warm` | `cscm-zarr` | 20.8 ms | 0.10x | 0.0 MB | — | PASS |
| `feature_read.markers_64_sparse_raw` | `cold` | `cscm-zarr` | 268.6 ms | 1.28x | 83.0 MB | amp=1.01x | PASS |
| `storage.materialize_normalized` | `warm` | `csr-gather` | 3.689 s | 0.98x | 2100.6 MB | eager_float32_copy | PASS |
| `subset.all_obs_norm_hvg` | `warm` | `csr-gather` | 21.7 ms | 0.08x | 0.0 MB | — | PASS |
| `storage.materialize_normalized` | `warm` | `csr-h5ad` | 4.331 s | 1.15x | 2100.6 MB | eager_float32_copy | PASS |
| `subset.all_obs_norm_hvg` | `warm` | `csr-h5ad` | 920.0 ms | 3.41x | 787.4 MB | — | PASS |
| `subset.all_obs_norm_hvg` | `cold` | `csr-h5ad` | 1.572 s | 5.82x | 787.5 MB | amp=0.50x | PASS |
| `linalg.spmm_left_hvg_64` | `warm` | `csr-h5ad` | 276.2 ms | 1.00x | 0.0 MB | — | PASS |
| `transforms.raw_spmm_64` | `warm` | `csr-h5ad` | 7.905 s | 0.79x | 858.0 MB | norm/raw=1.00x | PASS |
| `feature_read.single_high` | `warm` | `csr-h5ad` | 565.7 ms | 2.72x | 793.5 MB | — | PASS |
| `feature_read.single_high` | `cold` | `csr-h5ad` | 1.359 s | 6.53x | 793.5 MB | amp=0.50x | PASS |
| `feature_read.single_med` | `warm` | `csr-h5ad` | 564.7 ms | 2.73x | 793.5 MB | — | PASS |
| `feature_read.single_med` | `cold` | `csr-h5ad` | 1.358 s | 6.58x | 793.5 MB | amp=0.50x | PASS |
| `feature_read.single_low` | `warm` | `csr-h5ad` | 561.1 ms | 2.71x | 793.5 MB | — | PASS |
| `feature_read.single_low` | `cold` | `csr-h5ad` | 1.359 s | 6.57x | 793.5 MB | amp=0.50x | PASS |
| `feature_read.markers_64_dense_norm` | `warm` | `csr-h5ad` | 570.1 ms | 2.72x | 790.7 MB | — | PASS |
| `feature_read.markers_64_dense_norm` | `cold` | `csr-h5ad` | 1.367 s | 6.51x | 790.7 MB | amp=0.50x | PASS |
| `feature_read.markers_64_sparse_raw` | `warm` | `csr-h5ad` | 1.012 s | 4.83x | 793.4 MB | — | PASS |
| `feature_read.markers_64_sparse_raw` | `cold` | `csr-h5ad` | 1.362 s | 6.49x | 793.4 MB | amp=0.50x | PASS |
| `storage.materialize_normalized` | `warm` | `csr-zarr` | 5.409 s | 1.43x | 2103.1 MB | eager_float32_copy | PASS |
| `subset.all_obs_norm_hvg` | `warm` | `csr-zarr` | 1.174 s | 4.34x | 1183.5 MB | — | PASS |
| `subset.all_obs_norm_hvg` | `cold` | `csr-zarr` | 2.094 s | 7.75x | 1183.3 MB | amp=0.50x | PASS |
| `linalg.spmm_left_hvg_64` | `warm` | `csr-zarr` | 275.9 ms | 1.00x | 0.0 MB | — | PASS |
| `transforms.raw_spmm_64` | `warm` | `csr-zarr` | 8.049 s | 0.80x | 858.0 MB | norm/raw=1.00x | PASS |
| `feature_read.single_high` | `warm` | `csr-zarr` | 1.391 s | 6.69x | 1189.7 MB | — | PASS |
| `feature_read.single_high` | `cold` | `csr-zarr` | 2.017 s | 9.70x | 1189.5 MB | amp=0.50x | PASS |
| `feature_read.single_med` | `warm` | `csr-zarr` | 1.388 s | 6.72x | 1188.8 MB | — | PASS |
| `feature_read.single_med` | `cold` | `csr-zarr` | 2.022 s | 9.79x | 1189.5 MB | amp=0.50x | PASS |
| `feature_read.single_low` | `warm` | `csr-zarr` | 1.398 s | 6.76x | 1188.8 MB | — | PASS |
| `feature_read.single_low` | `cold` | `csr-zarr` | 2.016 s | 9.76x | 1188.8 MB | amp=0.50x | PASS |
| `feature_read.markers_64_dense_norm` | `warm` | `csr-zarr` | 1.389 s | 6.62x | 1186.7 MB | — | PASS |
| `feature_read.markers_64_dense_norm` | `cold` | `csr-zarr` | 2.013 s | 9.59x | 1185.9 MB | amp=0.50x | PASS |
| `feature_read.markers_64_sparse_raw` | `warm` | `csr-zarr` | 1.704 s | 8.12x | 1190.6 MB | — | PASS |
| `feature_read.markers_64_sparse_raw` | `cold` | `csr-zarr` | 2.021 s | 9.64x | 1189.4 MB | amp=0.50x | PASS |
| `storage.materialize_normalized` | `warm` | `csc-mem` | 4.222 s | 1.12x | 1817.6 MB | eager_float32_copy | PASS |
| `subset.all_obs_norm_hvg` | `warm` | `csc-mem` | 18.2 ms | 0.07x | 0.0 MB | — | PASS |
| `linalg.spmm_left_hvg_64` | `warm` | `csc-mem` | 42.2 ms | 0.15x | 0.0 MB | — | PASS |
| `transforms.raw_spmm_64` | `warm` | `csc-mem` | 4.715 s | 0.47x | 858.0 MB | norm/raw=0.99x | PASS |
| `feature_read.single_high` | `warm` | `csc-mem` | 5.88 ms | 0.03x | 0.0 MB | — | PASS |
| `feature_read.single_med` | `warm` | `csc-mem` | 5.69 ms | 0.03x | 0.0 MB | — | PASS |
| `feature_read.single_low` | `warm` | `csc-mem` | 5.69 ms | 0.03x | 0.0 MB | — | PASS |
| `feature_read.markers_64_dense_norm` | `warm` | `csc-mem` | 6.12 ms | 0.03x | 0.0 MB | — | PASS |
| `feature_read.markers_64_sparse_raw` | `warm` | `csc-mem` | 5.64 ms | 0.03x | 0.0 MB | — | PASS |
| `storage.materialize_normalized` | `warm` | `csc-h5ad` | 4.707 s | 1.25x | 1817.6 MB | eager_float32_copy | PASS |
| `subset.all_obs_norm_hvg` | `warm` | `csc-h5ad` | 674.2 ms | 2.50x | 787.3 MB | — | PASS |
| `subset.all_obs_norm_hvg` | `cold` | `csc-h5ad` | 1.332 s | 4.93x | 787.3 MB | amp=0.50x | PASS |
| `linalg.spmm_left_hvg_64` | `warm` | `csc-h5ad` | 43.2 ms | 0.16x | 0.0 MB | — | PASS |
| `transforms.raw_spmm_64` | `warm` | `csc-h5ad` | 4.722 s | 0.47x | 858.0 MB | norm/raw=1.00x | PASS |
| `feature_read.single_high` | `warm` | `csc-h5ad` | 8.11 ms | 0.04x | 0.0 MB | — | PASS |
| `feature_read.single_high` | `cold` | `csc-h5ad` | 12.1 ms | 0.06x | 0.0 MB | amp=0.00x | PASS |
| `feature_read.single_med` | `warm` | `csc-h5ad` | 8.62 ms | 0.04x | 0.0 MB | — | PASS |
| `feature_read.single_med` | `cold` | `csc-h5ad` | 11.4 ms | 0.06x | 0.0 MB | amp=0.00x | PASS |
| `feature_read.single_low` | `warm` | `csc-h5ad` | 8.38 ms | 0.04x | 0.0 MB | — | PASS |
| `feature_read.single_low` | `cold` | `csc-h5ad` | 11.5 ms | 0.06x | 0.0 MB | amp=0.00x | PASS |
| `feature_read.markers_64_dense_norm` | `warm` | `csc-h5ad` | 37.2 ms | 0.18x | 0.0 MB | — | PASS |
| `feature_read.markers_64_dense_norm` | `cold` | `csc-h5ad` | 63.2 ms | 0.30x | 0.0 MB | amp=0.01x | PASS |
| `feature_read.markers_64_sparse_raw` | `warm` | `csc-h5ad` | 37.9 ms | 0.18x | 0.0 MB | — | PASS |
| `feature_read.markers_64_sparse_raw` | `cold` | `csc-h5ad` | 63.2 ms | 0.30x | 0.0 MB | amp=0.01x | PASS |
| `storage.materialize_normalized` | `warm` | `csc-zarr` | 5.791 s | 1.53x | 1983.1 MB | eager_float32_copy | PASS |
| `subset.all_obs_norm_hvg` | `warm` | `csc-zarr` | 934.7 ms | 3.46x | 1180.5 MB | — | PASS |
| `subset.all_obs_norm_hvg` | `cold` | `csc-zarr` | 1.849 s | 6.84x | 1183.9 MB | amp=0.50x | PASS |
| `linalg.spmm_left_hvg_64` | `warm` | `csc-zarr` | 43.8 ms | 0.16x | 0.0 MB | — | PASS |
| `transforms.raw_spmm_64` | `warm` | `csc-zarr` | 4.663 s | 0.47x | 858.0 MB | norm/raw=0.98x | PASS |
| `feature_read.single_high` | `warm` | `csc-zarr` | 10.6 ms | 0.05x | 0.0 MB | — | PASS |
| `feature_read.single_high` | `cold` | `csc-zarr` | 15.8 ms | 0.08x | 0.0 MB | amp=0.00x | PASS |
| `feature_read.single_med` | `warm` | `csc-zarr` | 11.3 ms | 0.05x | 0.0 MB | — | PASS |
| `feature_read.single_med` | `cold` | `csc-zarr` | 16.1 ms | 0.08x | 0.0 MB | amp=0.00x | PASS |
| `feature_read.single_low` | `warm` | `csc-zarr` | 11.1 ms | 0.05x | 0.0 MB | — | PASS |
| `feature_read.single_low` | `cold` | `csc-zarr` | 16.4 ms | 0.08x | 0.0 MB | amp=0.00x | PASS |
| `feature_read.markers_64_dense_norm` | `warm` | `csc-zarr` | 138.7 ms | 0.66x | 0.0 MB | — | PASS |
| `feature_read.markers_64_dense_norm` | `cold` | `csc-zarr` | 233.3 ms | 1.11x | 0.0 MB | amp=0.10x | PASS |
| `feature_read.markers_64_sparse_raw` | `warm` | `csc-zarr` | 147.0 ms | 0.70x | 0.0 MB | — | PASS |
| `feature_read.markers_64_sparse_raw` | `cold` | `csc-zarr` | 229.1 ms | 1.09x | 0.0 MB | amp=0.10x | PASS |
| `storage.materialize_normalized` | `warm` | `bpcells-cell` | 0.00 ms | 0.00x | 0.0 MB | lazy_on_the_fly | PASS |
| `subset.all_obs_norm_hvg` | `warm` | `bpcells-cell` | 434.9 ms | 1.61x | 0.0 MB | — | PASS |
| `subset.all_obs_norm_hvg` | `cold` | `bpcells-cell` | 427.0 ms | 1.58x | 0.0 MB | amp=0.99x | PASS |
| `stats.full_qc_raw` | `warm` | `bpcells-cell` | 517.8 ms | 0.23x | 288.7 MB | — | PASS |
| `stats.full_qc_raw` | `cold` | `bpcells-cell` | 541.0 ms | 0.24x | 11.6 MB | amp=0.99x | PASS |
| `stats.full_mean_var_norm` | `warm` | `bpcells-cell` | 626.0 ms | 6.89x | 29.3 MB | — | PASS |
| `stats.grouped_clusters` | `warm` | `bpcells-cell` | 3.995 s | 1.55x | 264.6 MB | — | PASS |
| `stats.grouped_markers_64` | `warm` | `bpcells-cell` | 647.3 ms | 2.96x | 0.0 MB | — | PASS |
| `linalg.spmm_left_hvg_64` | `warm` | `bpcells-cell` | 398.5 ms | 1.45x | 0.9 MB | — | PASS |
| `transforms.raw_spmm_64` | `warm` | `bpcells-cell` | 592.5 ms | 0.06x | 206.9 MB | norm/raw=1.51x | PASS |
| `feature_read.single_high` | `warm` | `bpcells-cell` | 329.8 ms | 1.59x | 0.0 MB | — | PASS |
| `feature_read.single_high` | `cold` | `bpcells-cell` | 387.2 ms | 1.86x | 0.0 MB | amp=0.99x | PASS |
| `feature_read.single_med` | `warm` | `bpcells-cell` | 315.5 ms | 1.53x | 0.0 MB | — | PASS |
| `feature_read.single_med` | `cold` | `bpcells-cell` | 395.8 ms | 1.92x | 0.0 MB | amp=0.99x | PASS |
| `feature_read.single_low` | `warm` | `bpcells-cell` | 315.9 ms | 1.53x | 0.0 MB | — | PASS |
| `feature_read.single_low` | `cold` | `bpcells-cell` | 357.1 ms | 1.73x | 0.0 MB | amp=0.99x | PASS |
| `feature_read.markers_64_dense_norm` | `warm` | `bpcells-cell` | 326.6 ms | 1.56x | 0.0 MB | — | PASS |
| `feature_read.markers_64_dense_norm` | `cold` | `bpcells-cell` | 390.8 ms | 1.86x | 0.0 MB | amp=0.99x | PASS |
| `feature_read.markers_64_sparse_raw` | `warm` | `bpcells-cell` | 319.0 ms | 1.52x | 0.0 MB | — | PASS |
| `feature_read.markers_64_sparse_raw` | `cold` | `bpcells-cell` | 359.3 ms | 1.71x | 0.0 MB | amp=0.99x | PASS |
| `storage.materialize_normalized` | `warm` | `bpcells-feature` | 0.00 ms | 0.00x | 0.0 MB | lazy_on_the_fly | PASS |
| `subset.all_obs_norm_hvg` | `warm` | `bpcells-feature` | 109.2 ms | 0.40x | 0.0 MB | — | PASS |
| `subset.all_obs_norm_hvg` | `cold` | `bpcells-feature` | 281.8 ms | 1.04x | 0.0 MB | amp=0.84x | PASS |
| `stats.full_qc_raw` | `warm` | `bpcells-feature` | 689.2 ms | 0.30x | 13.7 MB | — | PASS |
| `stats.full_qc_raw` | `cold` | `bpcells-feature` | 798.5 ms | 0.35x | 0.0 MB | amp=0.99x | PASS |
| `stats.full_mean_var_norm` | `warm` | `bpcells-feature` | 687.9 ms | 7.58x | 0.0 MB | — | PASS |
| `stats.grouped_clusters` | `warm` | `bpcells-feature` | 3.765 s | 1.46x | 155.3 MB | — | PASS |
| `stats.grouped_markers_64` | `warm` | `bpcells-feature` | 351.5 ms | 1.61x | 0.0 MB | — | PASS |
| `linalg.spmm_left_hvg_64` | `warm` | `bpcells-feature` | 419.8 ms | 1.52x | 5.0 MB | — | PASS |
| `transforms.raw_spmm_64` | `warm` | `bpcells-feature` | 1.122 s | 0.11x | 464.6 MB | norm/raw=1.10x | PASS |
| `feature_read.single_high` | `warm` | `bpcells-feature` | 13.5 ms | 0.06x | 0.0 MB | — | PASS |
| `feature_read.single_high` | `cold` | `bpcells-feature` | 13.6 ms | 0.07x | 0.0 MB | amp=0.01x | PASS |
| `feature_read.single_med` | `warm` | `bpcells-feature` | 8.89 ms | 0.04x | 0.0 MB | — | PASS |
| `feature_read.single_med` | `cold` | `bpcells-feature` | 12.6 ms | 0.06x | 0.0 MB | amp=0.01x | PASS |
| `feature_read.single_low` | `warm` | `bpcells-feature` | 8.94 ms | 0.04x | 0.0 MB | — | PASS |
| `feature_read.single_low` | `cold` | `bpcells-feature` | 12.6 ms | 0.06x | 0.0 MB | amp=0.01x | PASS |
| `feature_read.markers_64_dense_norm` | `warm` | `bpcells-feature` | 38.2 ms | 0.18x | 0.0 MB | — | PASS |
| `feature_read.markers_64_dense_norm` | `cold` | `bpcells-feature` | 60.6 ms | 0.29x | 0.0 MB | amp=0.10x | PASS |
| `feature_read.markers_64_sparse_raw` | `warm` | `bpcells-feature` | 11.6 ms | 0.06x | 0.0 MB | — | PASS |
| `feature_read.markers_64_sparse_raw` | `cold` | `bpcells-feature` | 55.9 ms | 0.27x | 0.0 MB | amp=0.10x | PASS |
| `storage.materialize_normalized` | `warm` | `bpcells-cell-h5` | 0.00 ms | 0.00x | 0.0 MB | lazy_on_the_fly | PASS |
| `subset.all_obs_norm_hvg` | `warm` | `bpcells-cell-h5` | 671.0 ms | 2.48x | 0.0 MB | — | PASS |
| `subset.all_obs_norm_hvg` | `cold` | `bpcells-cell-h5` | 1.583 s | 5.86x | 0.0 MB | amp=0.96x | PASS |
| `stats.full_qc_raw` | `warm` | `bpcells-cell-h5` | 1.136 s | 0.50x | 327.7 MB | — | PASS |
| `stats.full_qc_raw` | `cold` | `bpcells-cell-h5` | 1.882 s | 0.82x | 0.0 MB | amp=0.96x | PASS |
| `stats.full_mean_var_norm` | `warm` | `bpcells-cell-h5` | 1.222 s | 13.46x | 34.7 MB | — | PASS |
| `stats.grouped_clusters` | `warm` | `bpcells-cell-h5` | 4.453 s | 1.72x | 196.4 MB | — | PASS |
| `stats.grouped_markers_64` | `warm` | `bpcells-cell-h5` | 920.9 ms | 4.21x | 11.4 MB | — | PASS |
| `linalg.spmm_left_hvg_64` | `warm` | `bpcells-cell-h5` | 1.094 s | 3.97x | 1.0 MB | — | PASS |
| `transforms.raw_spmm_64` | `warm` | `bpcells-cell-h5` | 1.210 s | 0.12x | 207.0 MB | norm/raw=1.09x | PASS |
| `feature_read.single_high` | `warm` | `bpcells-cell-h5` | 544.8 ms | 2.62x | 0.0 MB | — | PASS |
| `feature_read.single_high` | `cold` | `bpcells-cell-h5` | 1.385 s | 6.66x | 0.0 MB | amp=0.96x | PASS |
| `feature_read.single_med` | `warm` | `bpcells-cell-h5` | 537.4 ms | 2.60x | 0.0 MB | — | PASS |
| `feature_read.single_med` | `cold` | `bpcells-cell-h5` | 1.329 s | 6.44x | 0.0 MB | amp=0.96x | PASS |
| `feature_read.single_low` | `warm` | `bpcells-cell-h5` | 537.8 ms | 2.60x | 0.0 MB | — | PASS |
| `feature_read.single_low` | `cold` | `bpcells-cell-h5` | 1.391 s | 6.73x | 0.0 MB | amp=0.96x | PASS |
| `feature_read.markers_64_dense_norm` | `warm` | `bpcells-cell-h5` | 550.6 ms | 2.62x | 0.0 MB | — | PASS |
| `feature_read.markers_64_dense_norm` | `cold` | `bpcells-cell-h5` | 1.354 s | 6.45x | 0.0 MB | amp=0.96x | PASS |
| `feature_read.markers_64_sparse_raw` | `warm` | `bpcells-cell-h5` | 537.3 ms | 2.56x | 0.0 MB | — | PASS |
| `feature_read.markers_64_sparse_raw` | `cold` | `bpcells-cell-h5` | 1.414 s | 6.74x | 0.0 MB | amp=0.96x | PASS |
| `storage.materialize_normalized` | `warm` | `bpcells-feature-h5` | 0.00 ms | 0.00x | 0.0 MB | lazy_on_the_fly | PASS |
| `subset.all_obs_norm_hvg` | `warm` | `bpcells-feature-h5` | 702.6 ms | 2.60x | 0.0 MB | — | PASS |
| `subset.all_obs_norm_hvg` | `cold` | `bpcells-feature-h5` | 1.442 s | 5.34x | 0.0 MB | amp=0.91x | PASS |
| `stats.full_qc_raw` | `warm` | `bpcells-feature-h5` | 1.814 s | 0.79x | 8.2 MB | — | PASS |
| `stats.full_qc_raw` | `cold` | `bpcells-feature-h5` | 2.570 s | 1.12x | 0.0 MB | amp=0.96x | PASS |
| `stats.full_mean_var_norm` | `warm` | `bpcells-feature-h5` | 1.061 s | 11.68x | 0.0 MB | — | PASS |
| `stats.grouped_clusters` | `warm` | `bpcells-feature-h5` | 4.041 s | 1.56x | 183.3 MB | — | PASS |
| `stats.grouped_markers_64` | `warm` | `bpcells-feature-h5` | 410.8 ms | 1.88x | 0.0 MB | — | PASS |
| `linalg.spmm_left_hvg_64` | `warm` | `bpcells-feature-h5` | 2.447 s | 8.88x | 3.8 MB | — | PASS |
| `transforms.raw_spmm_64` | `warm` | `bpcells-feature-h5` | 1.211 s | 0.12x | 465.0 MB | norm/raw=1.11x | PASS |
| `feature_read.single_high` | `warm` | `bpcells-feature-h5` | 16.1 ms | 0.08x | 0.0 MB | — | PASS |
| `feature_read.single_high` | `cold` | `bpcells-feature-h5` | 23.4 ms | 0.11x | 0.0 MB | amp=0.01x | PASS |
| `feature_read.single_med` | `warm` | `bpcells-feature-h5` | 13.3 ms | 0.06x | 0.0 MB | — | PASS |
| `feature_read.single_med` | `cold` | `bpcells-feature-h5` | 21.3 ms | 0.10x | 0.0 MB | amp=0.01x | PASS |
| `feature_read.single_low` | `warm` | `bpcells-feature-h5` | 12.0 ms | 0.06x | 0.0 MB | — | PASS |
| `feature_read.single_low` | `cold` | `bpcells-feature-h5` | 21.5 ms | 0.10x | 0.0 MB | amp=0.01x | PASS |
| `feature_read.markers_64_dense_norm` | `warm` | `bpcells-feature-h5` | 144.8 ms | 0.69x | 0.0 MB | — | PASS |
| `feature_read.markers_64_dense_norm` | `cold` | `bpcells-feature-h5` | 248.5 ms | 1.18x | 0.0 MB | amp=0.24x | PASS |
| `feature_read.markers_64_sparse_raw` | `warm` | `bpcells-feature-h5` | 42.8 ms | 0.20x | 0.0 MB | — | PASS |
| `feature_read.markers_64_sparse_raw` | `cold` | `bpcells-feature-h5` | 242.0 ms | 1.15x | 0.0 MB | amp=0.24x | PASS |
| `stats.full_qc_raw` | `warm` | `csr-mem` | 2.290 s | 1.00x | 1186.8 MB | — | PASS |
| `stats.full_mean_var_norm` | `warm` | `csr-mem` | 90.8 ms | 1.00x | 1.1 MB | — | PASS |
| `stats.grouped_clusters` | `warm` | `csr-mem` | 2.584 s | 1.00x | 891.0 MB | — | PASS |
| `stats.grouped_markers_64` | `warm` | `csr-mem` | 219.0 ms | 1.00x | 0.0 MB | — | PASS |
| `stats.full_qc_raw` | `warm` | `csr-h5ad` | 2.287 s | 1.00x | 1186.8 MB | — | PASS |
| `stats.full_qc_raw` | `cold` | `csr-h5ad` | 3.631 s | 1.59x | 1998.5 MB | amp=0.50x | PASS |
| `stats.full_mean_var_norm` | `warm` | `csr-h5ad` | 104.6 ms | 1.15x | 31.7 MB | — | PASS |
| `stats.grouped_clusters` | `warm` | `csr-h5ad` | 1.522 s | 0.59x | 891.5 MB | — | PASS |
| `stats.grouped_markers_64` | `warm` | `csr-h5ad` | 223.3 ms | 1.02x | 0.0 MB | — | PASS |
| `stats.full_qc_raw` | `warm` | `csr-zarr` | 2.280 s | 1.00x | 1186.8 MB | — | PASS |
| `stats.full_qc_raw` | `cold` | `csr-zarr` | 4.155 s | 1.81x | 1983.0 MB | amp=0.50x | PASS |
| `stats.full_mean_var_norm` | `warm` | `csr-zarr` | 92.7 ms | 1.02x | 32.8 MB | — | PASS |
| `stats.grouped_clusters` | `warm` | `csr-zarr` | 1.513 s | 0.59x | 886.6 MB | — | PASS |
| `stats.grouped_markers_64` | `warm` | `csr-zarr` | 223.4 ms | 1.02x | 0.0 MB | — | PASS |
| `stats.full_qc_raw` | `warm` | `csc-mem` | 2.071 s | 0.90x | 1186.8 MB | — | PASS |
| `stats.full_mean_var_norm` | `warm` | `csc-mem` | 19.8 ms | 0.22x | 0.0 MB | — | PASS |
| `stats.grouped_clusters` | `warm` | `csc-mem` | 2.055 s | 0.80x | 892.5 MB | — | PASS |
| `stats.grouped_markers_64` | `warm` | `csc-mem` | 12.6 ms | 0.06x | 0.0 MB | — | PASS |
| `stats.full_qc_raw` | `warm` | `csc-h5ad` | 2.074 s | 0.91x | 1186.8 MB | — | PASS |
| `stats.full_qc_raw` | `cold` | `csc-h5ad` | 3.419 s | 1.49x | 2005.4 MB | amp=0.50x | PASS |
| `stats.full_mean_var_norm` | `warm` | `csc-h5ad` | 19.8 ms | 0.22x | 0.0 MB | — | PASS |
| `stats.grouped_clusters` | `warm` | `csc-h5ad` | 966.8 ms | 0.37x | 891.4 MB | — | PASS |
| `stats.grouped_markers_64` | `warm` | `csc-h5ad` | 12.4 ms | 0.06x | 0.0 MB | — | PASS |
| `stats.full_qc_raw` | `warm` | `csc-zarr` | 2.072 s | 0.91x | 1186.8 MB | — | PASS |
| `stats.full_qc_raw` | `cold` | `csc-zarr` | 3.939 s | 1.72x | 1979.3 MB | amp=0.50x | PASS |
| `stats.full_mean_var_norm` | `warm` | `csc-zarr` | 19.8 ms | 0.22x | 0.0 MB | — | PASS |
| `stats.grouped_clusters` | `warm` | `csc-zarr` | 977.0 ms | 0.38x | 886.6 MB | — | PASS |
| `stats.grouped_markers_64` | `warm` | `csc-zarr` | 12.7 ms | 0.06x | 0.0 MB | — | PASS |

### 2.6 Diagnostic Operations (`diagnostic.*`, Shown & Never Ranked)

| Operation | Mode | System | Median Time | vs `csr-mem` | Peak Working RAM | Key Diagnostic / Guardrail | Verified |
|---|---:|---|---:|---:|---:|---|:---:|
| `diagnostic.random_1pct_rows` | `warm` | `csr-mem` | 4.94 ms | 1.00x | 0.0 MB | — | PASS |
| `diagnostic.all_features_blocks_256` | `warm` | `csr-mem` | >=118.536 s | 1.00x | 0.0 MB | — | PASS |
| `diagnostic.random_1pct_rows` | `warm` | `cscm-h5ad` | 6.52 ms | 1.32x | 0.0 MB | — | PASS |
| `diagnostic.all_features_blocks_256` | `warm` | `cscm-h5ad` | >=68.762 s | 0.58x | 0.0 MB | — | PASS |
| `diagnostic.all_features_blocks_256` | `cold` | `cscm-h5ad` | >=70.001 s | 0.59x | 80.1 MB | amp=1.00x | PASS |
| `diagnostic.random_1pct_rows` | `warm` | `cscm-zarr` | 6.52 ms | 1.32x | 0.0 MB | — | PASS |
| `diagnostic.all_features_blocks_256` | `warm` | `cscm-zarr` | >=68.162 s | 0.58x | 0.0 MB | — | PASS |
| `diagnostic.all_features_blocks_256` | `cold` | `cscm-zarr` | >=69.710 s | 0.59x | 80.3 MB | amp=1.01x | PASS |
| `diagnostic.random_1pct_rows` | `warm` | `csr-gather` | 1.86 ms | 0.38x | 0.0 MB | — | PASS |
| `diagnostic.random_1pct_rows` | `warm` | `csr-h5ad` | 20.3 ms | 4.10x | 0.0 MB | — | PASS |
| `diagnostic.all_features_blocks_256` | `warm` | `csr-h5ad` | >=352.715 s | 2.98x | 790.6 MB | — | PASS |
| `diagnostic.all_features_blocks_256` | `cold` | `csr-h5ad` | >=357.145 s | 3.01x | 790.6 MB | amp=0.50x | PASS |
| `diagnostic.random_1pct_rows` | `warm` | `csr-zarr` | 99.1 ms | 20.06x | 0.0 MB | — | PASS |
| `diagnostic.all_features_blocks_256` | `warm` | `csr-zarr` | >=832.604 s | 7.02x | 1187.8 MB | — | PASS |
| `diagnostic.all_features_blocks_256` | `cold` | `csr-zarr` | >=831.712 s | 7.02x | 1187.8 MB | amp=0.50x | PASS |
| `diagnostic.random_1pct_rows` | `warm` | `csc-mem` | 263.6 ms | 53.35x | 0.0 MB | — | PASS |
| `diagnostic.all_features_blocks_256` | `warm` | `csc-mem` | 3.140 s | 0.03x | 0.0 MB | — | PASS |
| `diagnostic.random_1pct_rows` | `warm` | `csc-h5ad` | 1.017 s | 205.88x | 785.6 MB | — | PASS |
| `diagnostic.all_features_blocks_256` | `warm` | `csc-h5ad` | 7.846 s | 0.07x | 0.0 MB | — | PASS |
| `diagnostic.all_features_blocks_256` | `cold` | `csc-h5ad` | 8.274 s | 0.07x | 0.0 MB | amp=0.50x | PASS |
| `diagnostic.random_1pct_rows` | `warm` | `csc-zarr` | 1.663 s | 336.55x | 1181.5 MB | — | PASS |
| `diagnostic.all_features_blocks_256` | `warm` | `csc-zarr` | 8.526 s | 0.07x | 0.0 MB | — | PASS |
| `diagnostic.all_features_blocks_256` | `cold` | `csc-zarr` | 8.778 s | 0.07x | 0.0 MB | amp=0.50x | PASS |
| `diagnostic.random_1pct_rows` | `warm` | `bpcells-cell` | 102.6 ms | 20.77x | 0.0 MB | — | PASS |
| `diagnostic.all_features_blocks_256` | `warm` | `bpcells-cell` | >=187.755 s | 1.58x | 0.0 MB | — | PASS |
| `diagnostic.all_features_blocks_256` | `cold` | `bpcells-cell` | >=188.862 s | 1.59x | 0.0 MB | amp=0.99x | PASS |
| `diagnostic.random_1pct_rows` | `warm` | `bpcells-feature` | 441.1 ms | 89.27x | 19.5 MB | — | PASS |
| `diagnostic.all_features_blocks_256` | `warm` | `bpcells-feature` | >=11.564 s | 0.10x | 0.0 MB | — | PASS |
| `diagnostic.all_features_blocks_256` | `cold` | `bpcells-feature` | >=11.858 s | 0.10x | 0.0 MB | amp=0.86x | PASS |
| `diagnostic.random_1pct_rows` | `warm` | `bpcells-cell-h5` | 156.9 ms | 31.75x | 0.0 MB | — | PASS |
| `diagnostic.all_features_blocks_256` | `warm` | `bpcells-cell-h5` | >=316.098 s | 2.67x | 0.0 MB | — | PASS |
| `diagnostic.all_features_blocks_256` | `cold` | `bpcells-cell-h5` | >=346.041 s | 2.92x | 0.0 MB | amp=0.96x | PASS |
| `diagnostic.random_1pct_rows` | `warm` | `bpcells-feature-h5` | 928.6 ms | 187.93x | 46.2 MB | — | PASS |
| `diagnostic.all_features_blocks_256` | `warm` | `bpcells-feature-h5` | >=13.422 s | 0.11x | 0.0 MB | — | PASS |
| `diagnostic.all_features_blocks_256` | `cold` | `bpcells-feature-h5` | >=14.558 s | 0.12x | 0.0 MB | amp=0.73x | PASS |

#### Provenance & Disclosure Notes
- `*` `csr-mem` on `transforms.control_subtract_spmm_64` executed as `non_native` (algebraic (X_norm @ W) - 1(mu_ctrl @ W) (naive X_norm - mu_ctrl densifies 6.85 GB))
- `*` `csr-mem` on `transforms.zscore_spmm_64` executed as `non_native` (algebraic X_norm @ (W/std_g) - 1((mu_g/std_g) @ W) (sc.pp.scale all features densifies 6.85 GB))
- `*` `csr-h5ad` on `transforms.control_subtract_spmm_64` executed as `non_native` (algebraic (X_norm @ W) - 1(mu_ctrl @ W) (naive X_norm - mu_ctrl densifies 6.85 GB))
- `*` `csr-h5ad` on `transforms.zscore_spmm_64` executed as `non_native` (algebraic X_norm @ (W/std_g) - 1((mu_g/std_g) @ W) (sc.pp.scale all features densifies 6.85 GB))
- `*` `csr-zarr` on `transforms.control_subtract_spmm_64` executed as `non_native` (algebraic (X_norm @ W) - 1(mu_ctrl @ W) (naive X_norm - mu_ctrl densifies 6.85 GB))
- `*` `csr-zarr` on `transforms.zscore_spmm_64` executed as `non_native` (algebraic X_norm @ (W/std_g) - 1((mu_g/std_g) @ W) (sc.pp.scale all features densifies 6.85 GB))
- `*` `csc-mem` on `curation.concat_8_shards_union` executed as `non_native` (streaming CSC union column merge (concat_on_disk lacks CSC) + mem + fsync)
- `*` `csc-mem` on `transforms.control_subtract_spmm_64` executed as `non_native` (algebraic (X_norm @ W) - 1(mu_ctrl @ W) (naive X_norm - mu_ctrl densifies 6.85 GB))
- `*` `csc-mem` on `transforms.zscore_spmm_64` executed as `non_native` (algebraic X_norm @ (W/std_g) - 1((mu_g/std_g) @ W) (sc.pp.scale all features densifies 6.85 GB))
- `*` `csc-h5ad` on `curation.concat_8_shards_union` executed as `non_native` (streaming CSC union column merge (concat_on_disk lacks CSC) + h5ad + fsync)
- `*` `csc-h5ad` on `transforms.control_subtract_spmm_64` executed as `non_native` (algebraic (X_norm @ W) - 1(mu_ctrl @ W) (naive X_norm - mu_ctrl densifies 6.85 GB))
- `*` `csc-h5ad` on `transforms.zscore_spmm_64` executed as `non_native` (algebraic X_norm @ (W/std_g) - 1((mu_g/std_g) @ W) (sc.pp.scale all features densifies 6.85 GB))
- `*` `csc-zarr` on `curation.concat_8_shards_union` executed as `non_native` (streaming CSC union column merge (concat_on_disk lacks CSC) + zarr + fsync)
- `*` `csc-zarr` on `transforms.control_subtract_spmm_64` executed as `non_native` (algebraic (X_norm @ W) - 1(mu_ctrl @ W) (naive X_norm - mu_ctrl densifies 6.85 GB))
- `*` `csc-zarr` on `transforms.zscore_spmm_64` executed as `non_native` (algebraic X_norm @ (W/std_g) - 1((mu_g/std_g) @ W) (sc.pp.scale all features densifies 6.85 GB))
- `*` `bpcells-cell` on `curation.concat_8_shards_union` executed as `non_native` (native:lazy_rbind_remap + cbind_shards + write_matrix_dir)
- `*` `bpcells-cell` on `linalg.pca_hvg_50` executed as `non_native` (generic-R:gram(tcrossprod) + scipy.linalg.eigh + t(N) %*% V)
- `*` `bpcells-cell` on `transforms.tfidf_pca_50` executed as `non_native` (generic-R:gram(tcrossprod) + scipy.linalg.eigh + t(TFIDF) %*% V)
- `*` `bpcells-cell` on `de.wilcoxon_cluster_vs_rest` executed as `non_native` (generic-R:ranks(gene_blocks))
- `*` `bpcells-feature` on `curation.concat_8_shards_union` executed as `non_native` (generic-R:cbind_shards + transpose_storage_order(write_matrix_dir))
- `*` `bpcells-feature` on `linalg.pca_hvg_50` executed as `non_native` (generic-R:gram(tcrossprod) + scipy.linalg.eigh + t(N) %*% V)
- `*` `bpcells-feature` on `transforms.tfidf_pca_50` executed as `non_native` (generic-R:gram(tcrossprod) + scipy.linalg.eigh + t(TFIDF) %*% V)
- `*` `bpcells-feature` on `de.wilcoxon_cluster_vs_rest` executed as `non_native` (generic-R:ranks(gene_blocks))
- `*` `bpcells-cell-h5` on `curation.concat_8_shards_union` executed as `non_native` (native:lazy_rbind_remap + cbind_shards + write_matrix_hdf5)
- `*` `bpcells-cell-h5` on `linalg.pca_hvg_50` executed as `non_native` (generic-R:gram(tcrossprod) + scipy.linalg.eigh + t(N) %*% V)
- `*` `bpcells-cell-h5` on `transforms.tfidf_pca_50` executed as `non_native` (generic-R:gram(tcrossprod) + scipy.linalg.eigh + t(TFIDF) %*% V)
- `*` `bpcells-cell-h5` on `de.wilcoxon_cluster_vs_rest` executed as `non_native` (generic-R:ranks(gene_blocks))
- `*` `bpcells-feature-h5` on `curation.concat_8_shards_union` executed as `non_native` (generic-R:cbind_shards + transpose_storage_order + write_matrix_hdf5)
- `*` `bpcells-feature-h5` on `linalg.pca_hvg_50` executed as `non_native` (generic-R:gram(tcrossprod) + scipy.linalg.eigh + t(N) %*% V)
- `*` `bpcells-feature-h5` on `transforms.tfidf_pca_50` executed as `non_native` (generic-R:gram(tcrossprod) + scipy.linalg.eigh + t(TFIDF) %*% V)
- `*` `bpcells-feature-h5` on `de.wilcoxon_cluster_vs_rest` executed as `non_native` (generic-R:ranks(gene_blocks))

---

## Dataset: `spatial_quick` (`100,000 x 19,059`, `nnz = 20,130,057`, modality = `spatial`)

### 2.1 Compression Floor & Storage Footprint (`storage.footprint_and_open`)

- **Cover (1973) Lossless Combinatorial Two-Part Bounds (`bits/nnz`):** `1D-Col = 6.759` (`Shannon = 6.751`), `Sparsity-Unif = 6.317`, `Cluster-DP = 6.251`, **`Stratified-Best = 6.251`**
- **Generative NB Two-Part Code-Length Floor (`bits/nnz`):** `level_0_global = 8.517`, `level_1_per_feature = 6.756`, **`level_2_feature_plus_depth = 6.329`**

| System / Container | Raw `bits/nnz` | Both States `bits/nnz` | Ratio vs `level_2` Floor | Open RAM Growth | Open Latency (Warm) | Ingest Time (`storage.ingest_chunks`) |
|---|---:|---:|---:|---:|---:|---:|
| `csr-mem` | 64.16 | 128.32 | 10.14x | 318.2 MB | 198.2 ms | 580.3 ms |
| `cscm-h5ad` | 10.78 | 10.78 | 1.70x | 0.0 MB | 136.7 ms | 402.3 ms |
| `cscm-zarr` | 8.54 | 8.54 | 1.35x | 25.1 MB | 126.2 ms | 822.1 ms |
| `csr-gather` | 64.16 | 128.32 | 10.14x | 230.4 MB | 192.3 ms | 733.5 ms |
| `csr-h5ad` | 66.55 | 133.11 | 10.52x | 230.6 MB | 392.4 ms | 722.3 ms |
| `csr-zarr` | 64.25 | 128.50 | 10.15x | 314.1 MB | 630.8 ms | 1.136 s |
| `csc-mem` | 64.03 | 128.06 | 10.12x | 307.2 MB | 196.2 ms | 3.019 s |
| `csc-h5ad` | 66.43 | 132.85 | 10.50x | 307.2 MB | 392.0 ms | 2.856 s |
| `csc-zarr` | 64.12 | 128.24 | 10.13x | 307.2 MB | 624.0 ms | 3.394 s |
| `bpcells-cell` | 16.48 | 16.48 | 2.60x | 0.0 MB | 42.2 ms | 361.8 ms |
| `bpcells-feature` | 12.04 | 12.04 | 1.90x | 0.0 MB | 42.3 ms | 1.792 s |
| `bpcells-cell-h5` | 18.25 | 18.25 | 2.88x | 0.0 MB | 139.5 ms | 609.0 ms |
| `bpcells-feature-h5` | 13.77 | 13.77 | 2.18x | 0.0 MB | 142.5 ms | 2.165 s |
| `csr-h5ad-gzip4` *(archival)* | 18.22 | — | 2.88x | — | — | 14.916 s |
| `csr-h5ad-lzf` *(archival)* | 29.56 | — | 4.67x | — | — | 5.474 s |
| `csr-zarr-zstd` *(archival)* | 13.37 | — | 2.11x | — | — | 696.8 ms |
| `csr-byteshuffle-zstd22` *(archival)* | 10.29 | — | 1.63x | — | — | 7.343 s |
| `csc-byteshuffle-zstd22` *(archival)* | 9.53 | — | 1.51x | — | — | 8.802 s |
| `csr-lzma-9e` *(archival)* | 10.44 | — | 1.65x | — | — | 30.033 s |
| `csc-lzma-9e` *(archival)* | 9.62 | — | 1.52x | — | — | 22.845 s |

### 2.2 Tier A — Decisive CPU/Disk Operations (`batch.*`, `subset.*`, `storage.*`)

| Operation | Mode | System | Median Time | vs `csr-mem` | Peak Working RAM | Key Diagnostic / Guardrail | Verified |
|---|---:|---|---:|---:|---:|---|:---:|
| `storage.ingest_chunks` | `warm` | `csr-mem` | 580.3 ms | 1.00x | 368.3 MB | — | PASS |
| `storage.footprint_and_open` | `warm` | `csr-mem` | 198.2 ms | 1.00x | 0.0 MB | — | PASS |
| `batch.epoch_hvg_256` | `warm` | `csr-mem` | 1.156 s | 1.00x | 0.0 MB | producer=1.139 s, rho=1.000, rho=1.0000<=1.05 | PASS |
| `batch.epoch_all_4096` | `warm` | `csr-mem` | 171.6 ms | 1.00x | 20.8 MB | producer=148.9 ms, rho=1.001, rho=1.0014<=1.05 | PASS |
| `subset.sample_block` | `warm` | `csr-mem` | 6.23 ms | 1.00x | 0.0 MB | — | PASS |
| `subset.cluster_raw` | `warm` | `csr-mem` | 4.18 ms | 1.00x | 0.0 MB | — | PASS |
| `subset.cluster_norm_hvg` | `warm` | `csr-mem` | 5.80 ms | 1.00x | 0.0 MB | — | PASS |
| `subset.random_4096` | `warm` | `csr-mem` | 6.61 ms | 1.00x | 0.0 MB | — | PASS |
| `subset.random_1000` | `warm` | `csr-mem` | 3.84 ms | 1.00x | 0.0 MB | — | PASS |
| `storage.ingest_chunks` | `warm` | `cscm-h5ad` | 402.3 ms | 0.69x | 252.0 MB | — | PASS |
| `storage.footprint_and_open` | `warm` | `cscm-h5ad` | 136.7 ms | 0.69x | 0.0 MB | — | PASS |
| `storage.footprint_and_open` | `cold` | `cscm-h5ad` | 158.8 ms | 0.80x | 0.0 MB | amp=1.01x | PASS |
| `batch.epoch_hvg_256` | `warm` | `cscm-h5ad` | 1.172 s | 1.01x | 0.0 MB | producer=1.185 s, rho=1.000, rho=1.0000<=1.05 | PASS |
| `batch.epoch_hvg_256` | `cold` | `cscm-h5ad` | 9.028 s | 7.81x | 0.0 MB | rho=1.000, amp=0.80x, rho=1.0000<=1.05 | PASS |
| `batch.epoch_all_4096` | `warm` | `cscm-h5ad` | 154.3 ms | 0.90x | 0.0 MB | producer=139.0 ms, rho=1.001, rho=1.0014<=1.05 | PASS |
| `batch.epoch_all_4096` | `cold` | `cscm-h5ad` | 679.1 ms | 3.96x | 0.0 MB | rho=1.001, amp=0.77x, rho=1.0014<=1.05 | PASS |
| `subset.sample_block` | `warm` | `cscm-h5ad` | 6.18 ms | 0.99x | 0.0 MB | — | PASS |
| `subset.sample_block` | `cold` | `cscm-h5ad` | 49.1 ms | 7.88x | 0.0 MB | amp=0.77x | PASS |
| `subset.cluster_raw` | `warm` | `cscm-h5ad` | 4.07 ms | 0.97x | 0.0 MB | — | PASS |
| `subset.cluster_raw` | `cold` | `cscm-h5ad` | 46.2 ms | 11.06x | 0.0 MB | amp=0.80x | PASS |
| `subset.cluster_norm_hvg` | `warm` | `cscm-h5ad` | 4.68 ms | 0.81x | 0.0 MB | — | PASS |
| `subset.cluster_norm_hvg` | `cold` | `cscm-h5ad` | 46.9 ms | 8.08x | 0.0 MB | amp=0.80x | PASS |
| `subset.random_4096` | `warm` | `cscm-h5ad` | 6.32 ms | 0.96x | 0.0 MB | — | PASS |
| `subset.random_4096` | `cold` | `cscm-h5ad` | 48.9 ms | 7.40x | 0.0 MB | amp=0.77x | PASS |
| `subset.random_1000` | `warm` | `cscm-h5ad` | 3.69 ms | 0.96x | 0.0 MB | — | PASS |
| `subset.random_1000` | `cold` | `cscm-h5ad` | 36.2 ms | 9.42x | 0.0 MB | amp=0.65x | PASS |
| `storage.ingest_chunks` | `warm` | `cscm-zarr` | 822.1 ms | 1.42x | 226.4 MB | — | PASS |
| `storage.footprint_and_open` | `warm` | `cscm-zarr` | 126.2 ms | 0.64x | 0.0 MB | — | PASS |
| `storage.footprint_and_open` | `cold` | `cscm-zarr` | 136.6 ms | 0.69x | 0.0 MB | amp=1.05x | PASS |
| `batch.epoch_hvg_256` | `warm` | `cscm-zarr` | 1.105 s | 0.96x | 0.0 MB | producer=1.076 s, rho=1.000, rho=1.0000<=1.05 | PASS |
| `batch.epoch_hvg_256` | `cold` | `cscm-zarr` | >=45.225 s | 39.13x | 0.0 MB | amp=1.01x | PASS |
| `batch.epoch_all_4096` | `warm` | `cscm-zarr` | 154.9 ms | 0.90x | 0.0 MB | producer=139.1 ms, rho=1.001, rho=1.0014<=1.05 | PASS |
| `batch.epoch_all_4096` | `cold` | `cscm-zarr` | 1.188 s | 6.93x | 5.6 MB | rho=1.001, amp=0.97x, rho=1.0014<=1.05 | PASS |
| `subset.sample_block` | `warm` | `cscm-zarr` | 6.01 ms | 0.96x | 0.0 MB | — | PASS |
| `subset.sample_block` | `cold` | `cscm-zarr` | 51.3 ms | 8.23x | 0.0 MB | amp=0.97x | PASS |
| `subset.cluster_raw` | `warm` | `cscm-zarr` | 4.12 ms | 0.99x | 0.0 MB | — | PASS |
| `subset.cluster_raw` | `cold` | `cscm-zarr` | 46.4 ms | 11.10x | 0.0 MB | amp=0.97x | PASS |
| `subset.cluster_norm_hvg` | `warm` | `cscm-zarr` | 4.67 ms | 0.80x | 0.0 MB | — | PASS |
| `subset.cluster_norm_hvg` | `cold` | `cscm-zarr` | 45.0 ms | 7.75x | 0.0 MB | amp=1.01x | PASS |
| `subset.random_4096` | `warm` | `cscm-zarr` | 6.27 ms | 0.95x | 0.0 MB | — | PASS |
| `subset.random_4096` | `cold` | `cscm-zarr` | 51.0 ms | 7.73x | 0.0 MB | amp=0.97x | PASS |
| `subset.random_1000` | `warm` | `cscm-zarr` | 3.80 ms | 0.99x | 0.0 MB | — | PASS |
| `subset.random_1000` | `cold` | `cscm-zarr` | 86.4 ms | 22.51x | 0.0 MB | amp=0.97x | PASS |
| `storage.ingest_chunks` | `warm` | `csr-gather` | 733.5 ms | 1.26x | 270.9 MB | — | PASS |
| `storage.footprint_and_open` | `warm` | `csr-gather` | 192.3 ms | 0.97x | 0.0 MB | — | PASS |
| `batch.epoch_hvg_256` | `warm` | `csr-gather` | 539.6 ms | 0.47x | 0.0 MB | producer=521.9 ms, rho=1.000, rho=1.0000<=1.05 | PASS |
| `batch.epoch_all_4096` | `warm` | `csr-gather` | 55.9 ms | 0.33x | 0.0 MB | producer=37.4 ms, rho=1.001, rho=1.0014<=1.05 | PASS |
| `subset.sample_block` | `warm` | `csr-gather` | 1.90 ms | 0.30x | 0.0 MB | — | PASS |
| `subset.cluster_raw` | `warm` | `csr-gather` | 1.69 ms | 0.40x | 0.0 MB | — | PASS |
| `subset.cluster_norm_hvg` | `warm` | `csr-gather` | 1.88 ms | 0.32x | 0.0 MB | — | PASS |
| `subset.random_4096` | `warm` | `csr-gather` | 1.82 ms | 0.28x | 0.0 MB | — | PASS |
| `subset.random_1000` | `warm` | `csr-gather` | 1.71 ms | 0.45x | 0.0 MB | — | PASS |
| `storage.ingest_chunks` | `warm` | `csr-h5ad` | 722.3 ms | 1.24x | 225.1 MB | — | PASS |
| `storage.footprint_and_open` | `warm` | `csr-h5ad` | 392.4 ms | 1.98x | 0.0 MB | — | PASS |
| `storage.footprint_and_open` | `cold` | `csr-h5ad` | 708.0 ms | 3.57x | 0.0 MB | amp=1.00x | PASS |
| `batch.epoch_hvg_256` | `warm` | `csr-h5ad` | >=30.492 s | 26.38x | 153.3 MB | — | PASS |
| `batch.epoch_hvg_256` | `cold` | `csr-h5ad` | >=32.323 s | 27.97x | 76.5 MB | amp=0.48x | PASS |
| `batch.epoch_all_4096` | `warm` | `csr-h5ad` | 2.966 s | 17.28x | 0.0 MB | producer=2.897 s, rho=1.001, rho=1.0014<=1.05 | PASS |
| `batch.epoch_all_4096` | `cold` | `csr-h5ad` | 2.992 s | 17.44x | 0.0 MB | rho=1.001, amp=0.48x, rho=1.0014<=1.05 | PASS |
| `subset.sample_block` | `warm` | `csr-h5ad` | 126.6 ms | 20.31x | 0.0 MB | — | PASS |
| `subset.sample_block` | `cold` | `csr-h5ad` | 239.0 ms | 38.35x | 0.0 MB | amp=0.48x | PASS |
| `subset.cluster_raw` | `warm` | `csr-h5ad` | 64.8 ms | 15.49x | 0.0 MB | — | PASS |
| `subset.cluster_raw` | `cold` | `csr-h5ad` | 232.6 ms | 55.66x | 0.0 MB | amp=0.48x | PASS |
| `subset.cluster_norm_hvg` | `warm` | `csr-h5ad` | 157.5 ms | 27.15x | 153.3 MB | — | PASS |
| `subset.cluster_norm_hvg` | `cold` | `csr-h5ad` | 233.3 ms | 40.22x | 153.1 MB | amp=0.48x | PASS |
| `subset.random_4096` | `warm` | `csr-h5ad` | 179.0 ms | 27.10x | 0.0 MB | — | PASS |
| `subset.random_4096` | `cold` | `csr-h5ad` | 239.9 ms | 36.31x | 0.0 MB | amp=0.48x | PASS |
| `subset.random_1000` | `warm` | `csr-h5ad` | 45.9 ms | 11.97x | 0.0 MB | — | PASS |
| `subset.random_1000` | `cold` | `csr-h5ad` | 267.1 ms | 69.61x | 0.0 MB | amp=0.42x | PASS |
| `storage.ingest_chunks` | `warm` | `csr-zarr` | 1.136 s | 1.96x | 307.9 MB | — | PASS |
| `storage.footprint_and_open` | `warm` | `csr-zarr` | 630.8 ms | 3.18x | 0.0 MB | — | PASS |
| `storage.footprint_and_open` | `cold` | `csr-zarr` | 868.4 ms | 4.38x | 0.0 MB | amp=1.00x | PASS |
| `batch.epoch_hvg_256` | `warm` | `csr-zarr` | >=17.627 s | 15.25x | 118.9 MB | — | PASS |
| `batch.epoch_hvg_256` | `cold` | `csr-zarr` | >=17.972 s | 15.55x | 0.0 MB | amp=0.50x | PASS |
| `batch.epoch_all_4096` | `warm` | `csr-zarr` | 4.765 s | 27.77x | 69.1 MB | producer=4.704 s, rho=1.001, rho=1.0014<=1.05 | PASS |
| `batch.epoch_all_4096` | `cold` | `csr-zarr` | 4.842 s | 28.22x | 69.0 MB | rho=1.001, amp=0.50x, rho=1.0014<=1.05 | PASS |
| `subset.sample_block` | `warm` | `csr-zarr` | 185.8 ms | 29.81x | 70.1 MB | — | PASS |
| `subset.sample_block` | `cold` | `csr-zarr` | 303.2 ms | 48.64x | 70.1 MB | amp=0.50x | PASS |
| `subset.cluster_raw` | `warm` | `csr-zarr` | 162.5 ms | 38.89x | 74.6 MB | — | PASS |
| `subset.cluster_raw` | `cold` | `csr-zarr` | 285.1 ms | 68.22x | 73.6 MB | amp=0.50x | PASS |
| `subset.cluster_norm_hvg` | `warm` | `csr-zarr` | 224.0 ms | 38.61x | 75.9 MB | — | PASS |
| `subset.cluster_norm_hvg` | `cold` | `csr-zarr` | 287.0 ms | 49.48x | 75.7 MB | amp=0.50x | PASS |
| `subset.random_4096` | `warm` | `csr-zarr` | 247.7 ms | 37.49x | 69.9 MB | — | PASS |
| `subset.random_4096` | `cold` | `csr-zarr` | 305.3 ms | 46.22x | 69.8 MB | amp=0.50x | PASS |
| `subset.random_1000` | `warm` | `csr-zarr` | 157.5 ms | 41.04x | 74.7 MB | — | PASS |
| `subset.random_1000` | `cold` | `csr-zarr` | 275.5 ms | 71.78x | 74.7 MB | amp=0.50x | PASS |
| `storage.ingest_chunks` | `warm` | `csc-mem` | 3.019 s | 5.20x | 307.9 MB | — | PASS |
| `storage.footprint_and_open` | `warm` | `csc-mem` | 196.2 ms | 0.99x | 0.0 MB | — | PASS |
| `batch.epoch_hvg_256` | `warm` | `csc-mem` | >=18.283 s | 15.82x | 0.0 MB | — | PASS |
| `batch.epoch_all_4096` | `warm` | `csc-mem` | 1.767 s | 10.30x | 0.0 MB | producer=1.750 s, rho=1.001, rho=1.0014<=1.05 | PASS |
| `subset.sample_block` | `warm` | `csc-mem` | 69.9 ms | 11.21x | 0.0 MB | — | PASS |
| `subset.cluster_raw` | `warm` | `csc-mem` | 60.5 ms | 14.47x | 0.0 MB | — | PASS |
| `subset.cluster_norm_hvg` | `warm` | `csc-mem` | 58.2 ms | 10.03x | 0.0 MB | — | PASS |
| `subset.random_4096` | `warm` | `csc-mem` | 70.7 ms | 10.70x | 0.0 MB | — | PASS |
| `subset.random_1000` | `warm` | `csc-mem` | 57.8 ms | 15.06x | 0.0 MB | — | PASS |
| `storage.ingest_chunks` | `warm` | `csc-h5ad` | 2.856 s | 4.92x | 307.9 MB | — | PASS |
| `storage.footprint_and_open` | `warm` | `csc-h5ad` | 392.0 ms | 1.98x | 0.0 MB | — | PASS |
| `storage.footprint_and_open` | `cold` | `csc-h5ad` | 706.3 ms | 3.56x | 0.0 MB | amp=1.00x | PASS |
| `batch.epoch_hvg_256` | `warm` | `csc-h5ad` | >=34.837 s | 30.14x | 153.3 MB | — | PASS |
| `batch.epoch_hvg_256` | `cold` | `csc-h5ad` | >=35.285 s | 30.53x | 153.3 MB | amp=0.48x | PASS |
| `batch.epoch_all_4096` | `warm` | `csc-h5ad` | 3.719 s | 21.67x | 146.4 MB | producer=3.609 s, rho=1.001, rho=1.0014<=1.05 | PASS |
| `batch.epoch_all_4096` | `cold` | `csc-h5ad` | 3.806 s | 22.18x | 146.4 MB | rho=1.001, amp=0.48x, rho=1.0014<=1.05 | PASS |
| `subset.sample_block` | `warm` | `csc-h5ad` | 142.4 ms | 22.84x | 147.4 MB | — | PASS |
| `subset.sample_block` | `cold` | `csc-h5ad` | 299.3 ms | 48.02x | 147.4 MB | amp=0.48x | PASS |
| `subset.cluster_raw` | `warm` | `csc-h5ad` | 134.7 ms | 32.24x | 151.9 MB | — | PASS |
| `subset.cluster_raw` | `cold` | `csc-h5ad` | 290.4 ms | 69.47x | 151.0 MB | amp=0.48x | PASS |
| `subset.cluster_norm_hvg` | `warm` | `csc-h5ad` | 166.2 ms | 28.66x | 153.3 MB | — | PASS |
| `subset.cluster_norm_hvg` | `cold` | `csc-h5ad` | 243.5 ms | 41.99x | 153.1 MB | amp=0.48x | PASS |
| `subset.random_4096` | `warm` | `csc-h5ad` | 219.5 ms | 33.23x | 147.3 MB | — | PASS |
| `subset.random_4096` | `cold` | `csc-h5ad` | 297.1 ms | 44.98x | 147.2 MB | amp=0.48x | PASS |
| `subset.random_1000` | `warm` | `csc-h5ad` | 132.4 ms | 34.50x | 152.1 MB | — | PASS |
| `subset.random_1000` | `cold` | `csc-h5ad` | 283.2 ms | 73.79x | 152.1 MB | amp=0.48x | PASS |
| `storage.ingest_chunks` | `warm` | `csc-zarr` | 3.394 s | 5.85x | 307.9 MB | — | PASS |
| `storage.footprint_and_open` | `warm` | `csc-zarr` | 624.0 ms | 3.15x | 0.0 MB | — | PASS |
| `storage.footprint_and_open` | `cold` | `csc-zarr` | 875.5 ms | 4.42x | 0.0 MB | amp=1.00x | PASS |
| `batch.epoch_hvg_256` | `warm` | `csc-zarr` | >=113.706 s | 98.38x | 229.6 MB | — | PASS |
| `batch.epoch_hvg_256` | `cold` | `csc-zarr` | >=113.792 s | 98.46x | 229.6 MB | amp=0.50x | PASS |
| `batch.epoch_all_4096` | `warm` | `csc-zarr` | 7.825 s | 45.60x | 222.6 MB | producer=7.748 s, rho=1.001, rho=1.0014<=1.05 | PASS |
| `batch.epoch_all_4096` | `cold` | `csc-zarr` | 7.923 s | 46.17x | 222.6 MB | rho=1.001, amp=0.50x, rho=1.0014<=1.05 | PASS |
| `subset.sample_block` | `warm` | `csc-zarr` | 312.0 ms | 50.06x | 221.8 MB | — | PASS |
| `subset.sample_block` | `cold` | `csc-zarr` | 436.9 ms | 70.09x | 221.8 MB | amp=0.50x | PASS |
| `subset.cluster_raw` | `warm` | `csc-zarr` | 302.5 ms | 72.38x | 226.3 MB | — | PASS |
| `subset.cluster_raw` | `cold` | `csc-zarr` | 421.4 ms | 100.84x | 225.4 MB | amp=0.50x | PASS |
| `subset.cluster_norm_hvg` | `warm` | `csc-zarr` | 360.0 ms | 62.07x | 229.3 MB | — | PASS |
| `subset.cluster_norm_hvg` | `cold` | `csc-zarr` | 422.0 ms | 72.75x | 227.5 MB | amp=0.50x | PASS |
| `subset.random_4096` | `warm` | `csc-zarr` | 372.3 ms | 56.36x | 221.6 MB | — | PASS |
| `subset.random_4096` | `cold` | `csc-zarr` | 432.6 ms | 65.49x | 223.4 MB | amp=0.50x | PASS |
| `subset.random_1000` | `warm` | `csc-zarr` | 300.2 ms | 78.23x | 226.5 MB | — | PASS |
| `subset.random_1000` | `cold` | `csc-zarr` | 424.1 ms | 110.50x | 226.5 MB | amp=0.50x | PASS |
| `storage.ingest_chunks` | `warm` | `bpcells-cell` | 361.8 ms | 0.62x | 0.0 MB | — | PASS |
| `storage.footprint_and_open` | `warm` | `bpcells-cell` | 42.2 ms | 0.21x | 0.0 MB | — | PASS |
| `storage.footprint_and_open` | `cold` | `bpcells-cell` | 57.7 ms | 0.29x | 0.0 MB | amp=1.28x | PASS |
| `batch.epoch_hvg_256` | `warm` | `bpcells-cell` | 4.486 s | 3.88x | 17.7 MB | rho=1.000, rho=1.0000<=1.05 | PASS |
| `batch.epoch_hvg_256` | `cold` | `bpcells-cell` | 4.685 s | 4.05x | 25.5 MB | rho=1.000, amp=0.99x, rho=1.0000<=1.05 | PASS |
| `batch.epoch_all_4096` | `warm` | `bpcells-cell` | 2.399 s | 13.98x | 58.2 MB | rho=1.001, rho=1.0014<=1.05 | PASS |
| `batch.epoch_all_4096` | `cold` | `bpcells-cell` | 2.359 s | 13.75x | 66.7 MB | rho=1.001, amp=0.99x, rho=1.0014<=1.05 | PASS |
| `subset.sample_block` | `warm` | `bpcells-cell` | 133.2 ms | 21.37x | 0.0 MB | — | PASS |
| `subset.sample_block` | `cold` | `bpcells-cell` | 153.3 ms | 24.59x | 24.5 MB | amp=0.99x | PASS |
| `subset.cluster_raw` | `warm` | `bpcells-cell` | 56.7 ms | 13.57x | 0.0 MB | — | PASS |
| `subset.cluster_raw` | `cold` | `bpcells-cell` | 86.3 ms | 20.65x | 0.0 MB | amp=0.99x | PASS |
| `subset.cluster_norm_hvg` | `warm` | `bpcells-cell` | 48.1 ms | 8.29x | 0.0 MB | — | PASS |
| `subset.cluster_norm_hvg` | `cold` | `bpcells-cell` | 73.9 ms | 12.73x | 0.0 MB | amp=0.99x | PASS |
| `subset.random_4096` | `warm` | `bpcells-cell` | 139.9 ms | 21.18x | 21.6 MB | — | PASS |
| `subset.random_4096` | `cold` | `bpcells-cell` | 163.4 ms | 24.74x | 23.6 MB | amp=0.99x | PASS |
| `subset.random_1000` | `warm` | `bpcells-cell` | 38.9 ms | 10.12x | 0.7 MB | — | PASS |
| `subset.random_1000` | `cold` | `bpcells-cell` | 74.4 ms | 19.39x | 0.0 MB | amp=0.99x | PASS |
| `storage.ingest_chunks` | `warm` | `bpcells-feature` | 1.792 s | 3.09x | 0.0 MB | — | PASS |
| `storage.footprint_and_open` | `warm` | `bpcells-feature` | 42.3 ms | 0.21x | 0.0 MB | — | PASS |
| `storage.footprint_and_open` | `cold` | `bpcells-feature` | 55.9 ms | 0.28x | 0.0 MB | amp=1.75x | PASS |
| `batch.epoch_hvg_256` | `warm` | `bpcells-feature` | >=19.362 s | 16.75x | 18.0 MB | — | PASS |
| `batch.epoch_hvg_256` | `cold` | `bpcells-feature` | >=19.197 s | 16.61x | 13.6 MB | amp=0.98x | PASS |
| `batch.epoch_all_4096` | `warm` | `bpcells-feature` | 2.280 s | 13.29x | 66.6 MB | rho=1.001, rho=1.0014<=1.05 | PASS |
| `batch.epoch_all_4096` | `cold` | `bpcells-feature` | 2.061 s | 12.01x | 73.8 MB | rho=1.001, amp=0.98x, rho=1.0014<=1.05 | PASS |
| `subset.sample_block` | `warm` | `bpcells-feature` | 119.4 ms | 19.16x | 2.7 MB | — | PASS |
| `subset.sample_block` | `cold` | `bpcells-feature` | 138.6 ms | 22.23x | 12.0 MB | amp=0.98x | PASS |
| `subset.cluster_raw` | `warm` | `bpcells-feature` | 86.6 ms | 20.71x | 4.7 MB | — | PASS |
| `subset.cluster_raw` | `cold` | `bpcells-feature` | 97.7 ms | 23.38x | 0.0 MB | amp=0.98x | PASS |
| `subset.cluster_norm_hvg` | `warm` | `bpcells-feature` | 59.6 ms | 10.28x | 0.0 MB | — | PASS |
| `subset.cluster_norm_hvg` | `cold` | `bpcells-feature` | 73.0 ms | 12.59x | 0.0 MB | amp=0.98x | PASS |
| `subset.random_4096` | `warm` | `bpcells-feature` | 126.1 ms | 19.08x | 24.8 MB | — | PASS |
| `subset.random_4096` | `cold` | `bpcells-feature` | 142.7 ms | 21.60x | 11.2 MB | amp=0.98x | PASS |
| `subset.random_1000` | `warm` | `bpcells-feature` | 82.7 ms | 21.56x | 4.3 MB | — | PASS |
| `subset.random_1000` | `cold` | `bpcells-feature` | 95.0 ms | 24.75x | 0.0 MB | amp=0.98x | PASS |
| `storage.ingest_chunks` | `warm` | `bpcells-cell-h5` | 609.0 ms | 1.05x | 0.0 MB | — | PASS |
| `storage.footprint_and_open` | `warm` | `bpcells-cell-h5` | 139.5 ms | 0.70x | 0.0 MB | — | PASS |
| `storage.footprint_and_open` | `cold` | `bpcells-cell-h5` | 181.0 ms | 0.91x | 0.0 MB | amp=1.32x | PASS |
| `batch.epoch_hvg_256` | `warm` | `bpcells-cell-h5` | >=39.080 s | 33.81x | 25.9 MB | — | PASS |
| `batch.epoch_hvg_256` | `cold` | `bpcells-cell-h5` | >=39.006 s | 33.75x | 21.0 MB | amp=0.90x | PASS |
| `batch.epoch_all_4096` | `warm` | `bpcells-cell-h5` | >=32.102 s | 187.08x | 65.3 MB | — | PASS |
| `batch.epoch_all_4096` | `cold` | `bpcells-cell-h5` | >=32.359 s | 188.58x | 53.0 MB | amp=0.90x | PASS |
| `subset.sample_block` | `warm` | `bpcells-cell-h5` | 1.188 s | 190.61x | 0.0 MB | — | PASS |
| `subset.sample_block` | `cold` | `bpcells-cell-h5` | 1.308 s | 209.80x | 27.1 MB | amp=0.90x | PASS |
| `subset.cluster_raw` | `warm` | `bpcells-cell-h5` | 405.5 ms | 97.03x | 0.0 MB | — | PASS |
| `subset.cluster_raw` | `cold` | `bpcells-cell-h5` | 571.7 ms | 136.78x | 6.8 MB | amp=0.90x | PASS |
| `subset.cluster_norm_hvg` | `warm` | `bpcells-cell-h5` | 376.8 ms | 64.97x | 0.0 MB | — | PASS |
| `subset.cluster_norm_hvg` | `cold` | `bpcells-cell-h5` | 536.9 ms | 92.57x | 0.0 MB | amp=0.90x | PASS |
| `subset.random_4096` | `warm` | `bpcells-cell-h5` | 1.220 s | 184.72x | 11.2 MB | — | PASS |
| `subset.random_4096` | `cold` | `bpcells-cell-h5` | 1.367 s | 206.92x | 35.1 MB | amp=0.90x | PASS |
| `subset.random_1000` | `warm` | `bpcells-cell-h5` | 329.4 ms | 85.85x | 3.6 MB | — | PASS |
| `subset.random_1000` | `cold` | `bpcells-cell-h5` | 466.2 ms | 121.47x | 0.0 MB | amp=0.89x | PASS |
| `storage.ingest_chunks` | `warm` | `bpcells-feature-h5` | 2.165 s | 3.73x | 0.0 MB | — | PASS |
| `storage.footprint_and_open` | `warm` | `bpcells-feature-h5` | 142.5 ms | 0.72x | 0.0 MB | — | PASS |
| `storage.footprint_and_open` | `cold` | `bpcells-feature-h5` | 179.8 ms | 0.91x | 0.0 MB | amp=1.73x | PASS |
| `batch.epoch_hvg_256` | `warm` | `bpcells-feature-h5` | >=208.002 s | 179.97x | 22.3 MB | — | PASS |
| `batch.epoch_hvg_256` | `cold` | `bpcells-feature-h5` | >=205.310 s | 177.64x | 20.7 MB | amp=0.86x | PASS |
| `batch.epoch_all_4096` | `warm` | `bpcells-feature-h5` | 3.499 s | 20.39x | 69.9 MB | rho=1.001, rho=1.0005<=1.05 | PASS |
| `batch.epoch_all_4096` | `cold` | `bpcells-feature-h5` | 3.322 s | 19.36x | 69.3 MB | rho=1.001, amp=0.87x, rho=1.0005<=1.05 | PASS |
| `subset.sample_block` | `warm` | `bpcells-feature-h5` | 164.7 ms | 26.42x | 13.3 MB | — | PASS |
| `subset.sample_block` | `cold` | `bpcells-feature-h5` | 305.6 ms | 49.03x | 12.1 MB | amp=0.87x | PASS |
| `subset.cluster_raw` | `warm` | `bpcells-feature-h5` | 139.3 ms | 33.33x | 9.5 MB | — | PASS |
| `subset.cluster_raw` | `cold` | `bpcells-feature-h5` | 245.9 ms | 58.84x | 0.0 MB | amp=0.87x | PASS |
| `subset.cluster_norm_hvg` | `warm` | `bpcells-feature-h5` | 502.7 ms | 86.67x | 0.0 MB | — | PASS |
| `subset.cluster_norm_hvg` | `cold` | `bpcells-feature-h5` | 599.6 ms | 103.38x | 0.0 MB | amp=0.86x | PASS |
| `subset.random_4096` | `warm` | `bpcells-feature-h5` | 176.0 ms | 26.65x | 29.5 MB | — | PASS |
| `subset.random_4096` | `cold` | `bpcells-feature-h5` | 325.1 ms | 49.22x | 34.1 MB | amp=0.87x | PASS |
| `subset.random_1000` | `warm` | `bpcells-feature-h5` | 121.1 ms | 31.55x | 0.0 MB | — | PASS |
| `subset.random_1000` | `cold` | `bpcells-feature-h5` | 253.8 ms | 66.13x | 0.0 MB | amp=0.87x | PASS |

### 2.3 Tier A — GPU Batch Loading & PyTorch Training (`gpu_loader.*`, `gpu_train.*`)

| Operation | System | Throughput (`cells/s`) | Step/Batch Median | `device B/nnz` | Peak GPU VRAM | PCIe H2D/Batch | Verified |
|---|---|---:|---:|---:|---:|---:|:---:|
| `gpu_loader.dense_hvg_256` | `csr-mem` | 243,269 | 0.59 ms | 0.00 | 3.9 MB | 2.05 MB | PASS |
| `gpu_loader.dense_hvg_4096` | `csr-mem` | 161,882 | 2.79 ms | 0.00 | 64.0 MB | 32.77 MB | PASS |
| `gpu_loader.dense_all_4096` | `csr-mem` | 36,960 | 25.50 ms | 0.00 | 596.0 MB | 312.26 MB | PASS |
| `gpu_loader.sparse_csr_4096` | `csr-mem` | 759,104 | 2.39 ms | 0.00 | 13.7 MB | 0.00 MB | PASS |
| `gpu_loader.tokens_4096` | `csr-mem` | 274,248 | 2.87 ms | 0.00 | 48.0 MB | 33.57 MB | PASS |
| `gpu_train.count_vae_epoch` | `csr-mem` | 146,062 | 19.56 ms | 0.00 | 704.0 MB | 32.77 MB | PASS |
| `gpu_train.token_transformer` | `csr-mem` | 180 | 696.96 ms | 0.00 | 16180.3 MB | 0.93 MB | PASS |
| `gpu_loader.dense_hvg_256` | `cscm-h5ad` | 496,660 | 0.03 ms | 1.04 | 32.6 MB | 0.00 MB | PASS |
| `gpu_loader.dense_hvg_4096` | `cscm-h5ad` | 6,069,148 | 0.06 ms | 1.04 | 208.4 MB | 0.00 MB | PASS |
| `gpu_loader.dense_hvg_4096_stream` | `cscm-h5ad` | 2,462,655 | 0.06 ms | 0.00 | 191.0 MB | 0.85 MB | PASS |
| `gpu_loader.dense_all_4096` | `cscm-h5ad` | 2,046,017 | 1.46 ms | 1.04 | 1806.8 MB | 0.00 MB | PASS |
| `gpu_loader.sparse_csr_4096` | `cscm-h5ad` | 3,961,843 | 0.03 ms | 1.04 | 71.7 MB | 0.00 MB | PASS |
| `gpu_loader.tokens_4096` | `cscm-h5ad` | 5,317,113 | 0.03 ms | 1.04 | 116.8 MB | 0.00 MB | PASS |
| `gpu_train.count_vae_epoch` | `cscm-h5ad` | 242,105 | 16.79 ms | 1.01 | 888.2 MB | 0.00 MB | PASS |
| `gpu_train.token_transformer` | `cscm-h5ad` | 166 | 770.72 ms | 1.01 | 16203.1 MB | 0.00 MB | PASS |
| `gpu_loader.dense_hvg_256` | `cscm-zarr` | 489,918 | 0.03 ms | 1.04 | 32.6 MB | 0.00 MB | PASS |
| `gpu_loader.dense_hvg_4096` | `cscm-zarr` | 5,943,208 | 0.06 ms | 1.04 | 208.4 MB | 0.00 MB | PASS |
| `gpu_loader.dense_hvg_4096_stream` | `cscm-zarr` | 2,443,316 | 0.06 ms | 0.00 | 191.0 MB | 0.85 MB | PASS |
| `gpu_loader.dense_all_4096` | `cscm-zarr` | 2,029,898 | 1.46 ms | 1.04 | 1806.8 MB | 0.00 MB | PASS |
| `gpu_loader.sparse_csr_4096` | `cscm-zarr` | 3,819,947 | 0.03 ms | 1.04 | 71.7 MB | 0.00 MB | PASS |
| `gpu_loader.tokens_4096` | `cscm-zarr` | 5,328,584 | 0.03 ms | 1.04 | 116.8 MB | 0.00 MB | PASS |
| `gpu_train.count_vae_epoch` | `cscm-zarr` | 242,017 | 16.79 ms | 1.01 | 888.2 MB | 0.00 MB | PASS |
| `gpu_train.token_transformer` | `cscm-zarr` | 165 | 772.97 ms | 1.01 | 16203.1 MB | 0.00 MB | PASS |
| `gpu_loader.dense_hvg_256` | `csr-h5ad` | 12,017 | 0.28 ms | 0.00 | 3.9 MB | 2.05 MB | PASS |
| `gpu_loader.dense_hvg_4096` | `csr-h5ad` | 17,886 | 2.79 ms | 0.00 | 64.0 MB | 32.77 MB | PASS |
| `gpu_loader.dense_all_4096` | `csr-h5ad` | 13,775 | 25.41 ms | 0.00 | 596.0 MB | 312.26 MB | PASS |
| `gpu_train.count_vae_epoch` | `csr-h5ad` | 16,651 | 244.31 ms | 0.00 | 704.0 MB | 32.77 MB | PASS |

### 2.4 Tier B — Tie-Breakers (`curation.*`, `stats.*`, `linalg.*`, `transforms.*`, `de.*`)

| Operation | Mode | System | Median Time | vs `csr-mem` | Peak Working RAM | Key Diagnostic / Guardrail | Verified |
|---|---:|---|---:|---:|---:|---|:---:|
| `curation.shuffle_subset_80pct` | `warm` | `csr-mem` | 418.6 ms | 1.00x | 247.0 MB | — | PASS |
| `curation.concat_8_shards_union` | `warm` | `csr-mem` | 1.217 s | 1.00x | 442.6 MB | — | PASS |
| `curation.sort_by_condition` | `warm` | `csr-mem` | 631.6 ms | 1.00x | 303.2 MB | — | PASS |
| `linalg.spmm_right_all_64` | `warm` | `csr-mem` | 1.019 s | 1.00x | 153.6 MB | R/L=1.10, norm/raw=0.69x | PASS |
| `linalg.spmm_left_all_64` | `warm` | `csr-mem` | 928.9 ms | 1.00x | 193.1 MB | R/L=1.10 | PASS |
| `linalg.spmm_left_subset_0p1pct` | `warm` | `csr-mem` | 3.17 ms | 1.00x | 0.0 MB | prop=0.003 | PASS |
| `linalg.spmm_left_subset_cluster` | `warm` | `csr-mem` | 51.1 ms | 1.00x | 8.4 MB | prop=0.055 | PASS |
| `linalg.pca_hvg_50` | `warm` | `csr-mem` | 1.885 s | 1.00x | 2254.9 MB | cos=1.00000, cos=1.00000>=0.999 | PASS |
| `linalg.pathway_scores_512` | `warm` | `csr-mem` | 4.087 s | 1.00x | 577.3 MB | — | PASS |
| `transforms.tfidf_spmm_64` | `warm` | `csr-mem` | 1.004 s | 1.00x | 153.6 MB | tfidf_build=443.9 ms (+161 MB) | PASS |
| `transforms.tfidf_pca_50` | `warm` | `csr-mem` | 1.776 s | 1.00x | 2049.2 MB | cos=1.00000, tfidf_build=443.9 ms (+161 MB), cos=1.00000>=0.999 | PASS |
| `transforms.control_subtract_spmm_64` | `warm` | `csr-mem` * | 974.6 ms | 1.00x | 104.8 MB | naive_dense=7.6 GB | PASS |
| `transforms.control_subtract_batch_hvg` | `warm` | `csr-mem` | 235.3 ms | 1.00x | 0.0 MB | producer=205.0 ms | PASS |
| `transforms.zscore_spmm_64` | `warm` | `csr-mem` * | 968.6 ms | 1.00x | 153.6 MB | — | PASS |
| `transforms.zscore_batch_hvg` | `warm` | `csr-mem` | 244.6 ms | 1.00x | 0.0 MB | producer=214.5 ms, scale_hvg=763 MB | PASS |
| `curation.shuffle_subset_80pct` | `warm` | `cscm-h5ad` | 180.7 ms | 0.43x | 0.0 MB | — | PASS |
| `curation.concat_8_shards_union` | `warm` | `cscm-h5ad` | 347.0 ms | 0.29x | 0.4 MB | — | PASS |
| `curation.sort_by_condition` | `warm` | `cscm-h5ad` | 179.0 ms | 0.28x | 0.1 MB | — | PASS |
| `stats.subset_0p1pct_raw` | `warm` | `cscm-h5ad` | 3.49 ms | 0.58x | 0.0 MB | prop=0.051 | PASS |
| `stats.subset_0p1pct_norm` | `warm` | `cscm-h5ad` | 3.50 ms | 0.77x | 0.0 MB | prop=0.221 | PASS |
| `stats.subset_cluster_norm` | `warm` | `cscm-h5ad` | 6.71 ms | 0.40x | 1.5 MB | prop=0.423 | PASS |
| `linalg.spmm_right_all_64` | `warm` | `cscm-h5ad` | 34.7 ms | 0.03x | 0.0 MB | R/L=0.37, norm/raw=1.11x | PASS |
| `linalg.spmm_left_all_64` | `warm` | `cscm-h5ad` | 94.5 ms | 0.10x | 2.7 MB | R/L=0.37 | PASS |
| `linalg.spmm_left_subset_0p1pct` | `warm` | `cscm-h5ad` | 4.12 ms | 1.30x | 0.0 MB | prop=0.044 | PASS |
| `linalg.spmm_left_subset_cluster` | `warm` | `cscm-h5ad` | 9.82 ms | 0.19x | 0.0 MB | prop=0.104 | PASS |
| `linalg.pca_hvg_50` | `warm` | `cscm-h5ad` | 561.6 ms | 0.30x | 128.1 MB | cos=1.00000, cos=1.00000>=0.999 | PASS |
| `linalg.pathway_scores_512` | `warm` | `cscm-h5ad` | 119.0 ms | 0.03x | 0.0 MB | — | PASS |
| `transforms.tfidf_spmm_64` | `warm` | `cscm-h5ad` | 83.3 ms | 0.08x | 0.0 MB | — | PASS |
| `transforms.tfidf_pca_50` | `warm` | `cscm-h5ad` | 538.0 ms | 0.30x | 69.7 MB | cos=1.00000, cos=1.00000>=0.999 | PASS |
| `transforms.control_subtract_spmm_64` | `warm` | `cscm-h5ad` | 131.4 ms | 0.13x | 73.3 MB | — | PASS |
| `transforms.control_subtract_batch_hvg` | `warm` | `cscm-h5ad` | 217.5 ms | 0.92x | 0.0 MB | producer=196.0 ms | PASS |
| `transforms.control_subtract_batch_hvg` | `cold` | `cscm-h5ad` | 1.722 s | 7.32x | 0.0 MB | amp=0.80x | PASS |
| `transforms.zscore_spmm_64` | `warm` | `cscm-h5ad` | 128.9 ms | 0.13x | 24.4 MB | — | PASS |
| `transforms.zscore_batch_hvg` | `warm` | `cscm-h5ad` | 226.9 ms | 0.93x | 0.0 MB | producer=204.7 ms | PASS |
| `transforms.zscore_batch_hvg` | `cold` | `cscm-h5ad` | 1.724 s | 7.05x | 0.0 MB | amp=0.80x | PASS |
| `de.wilcoxon_cluster_vs_rest` | `warm` | `cscm-h5ad` | 165.6 ms | 0.26x | 234.9 MB | — | PASS |
| `curation.shuffle_subset_80pct` | `warm` | `cscm-zarr` | 425.7 ms | 1.02x | 1.0 MB | — | PASS |
| `curation.concat_8_shards_union` | `warm` | `cscm-zarr` | 701.3 ms | 0.58x | 1.3 MB | — | PASS |
| `curation.sort_by_condition` | `warm` | `cscm-zarr` | 442.2 ms | 0.70x | 2.9 MB | — | PASS |
| `stats.subset_0p1pct_raw` | `warm` | `cscm-zarr` | 3.41 ms | 0.56x | 0.0 MB | prop=0.050 | PASS |
| `stats.subset_0p1pct_norm` | `warm` | `cscm-zarr` | 3.37 ms | 0.74x | 0.0 MB | prop=0.214 | PASS |
| `stats.subset_cluster_norm` | `warm` | `cscm-zarr` | 6.61 ms | 0.40x | 0.0 MB | prop=0.420 | PASS |
| `linalg.spmm_right_all_64` | `warm` | `cscm-zarr` | 34.9 ms | 0.03x | 0.0 MB | R/L=0.36, norm/raw=1.07x | PASS |
| `linalg.spmm_left_all_64` | `warm` | `cscm-zarr` | 95.9 ms | 0.10x | 0.0 MB | R/L=0.36 | PASS |
| `linalg.spmm_left_subset_0p1pct` | `warm` | `cscm-zarr` | 4.10 ms | 1.29x | 0.0 MB | prop=0.043 | PASS |
| `linalg.spmm_left_subset_cluster` | `warm` | `cscm-zarr` | 9.54 ms | 0.19x | 0.0 MB | prop=0.099 | PASS |
| `linalg.pca_hvg_50` | `warm` | `cscm-zarr` | 541.8 ms | 0.29x | 37.4 MB | cos=1.00000, cos=1.00000>=0.999 | PASS |
| `linalg.pathway_scores_512` | `warm` | `cscm-zarr` | 122.5 ms | 0.03x | 0.0 MB | — | PASS |
| `transforms.tfidf_spmm_64` | `warm` | `cscm-zarr` | 82.2 ms | 0.08x | 0.0 MB | — | PASS |
| `transforms.tfidf_pca_50` | `warm` | `cscm-zarr` | 600.8 ms | 0.34x | 69.7 MB | cos=1.00000, cos=1.00000>=0.999 | PASS |
| `transforms.control_subtract_spmm_64` | `warm` | `cscm-zarr` | 141.0 ms | 0.14x | 73.3 MB | — | PASS |
| `transforms.control_subtract_batch_hvg` | `warm` | `cscm-zarr` | 218.8 ms | 0.93x | 0.0 MB | producer=198.1 ms | PASS |
| `transforms.control_subtract_batch_hvg` | `cold` | `cscm-zarr` | 8.074 s | 34.31x | 0.0 MB | amp=1.01x | PASS |
| `transforms.zscore_spmm_64` | `warm` | `cscm-zarr` | 126.5 ms | 0.13x | 24.4 MB | — | PASS |
| `transforms.zscore_batch_hvg` | `warm` | `cscm-zarr` | 229.4 ms | 0.94x | 0.0 MB | producer=195.6 ms | PASS |
| `transforms.zscore_batch_hvg` | `cold` | `cscm-zarr` | 8.160 s | 33.36x | 0.0 MB | amp=1.01x | PASS |
| `de.wilcoxon_cluster_vs_rest` | `warm` | `cscm-zarr` | 166.5 ms | 0.27x | 227.8 MB | — | PASS |
| `transforms.control_subtract_batch_hvg` | `warm` | `csr-gather` | 136.2 ms | 0.58x | 0.0 MB | producer=108.7 ms | PASS |
| `transforms.zscore_batch_hvg` | `warm` | `csr-gather` | 150.6 ms | 0.62x | 0.0 MB | producer=121.7 ms, scale_hvg=763 MB | PASS |
| `curation.shuffle_subset_80pct` | `warm` | `csr-h5ad` | 4.202 s | 10.04x | 163.2 MB | — | PASS |
| `curation.concat_8_shards_union` | `warm` | `csr-h5ad` | 1.596 s | 1.31x | 102.6 MB | — | PASS |
| `curation.sort_by_condition` | `warm` | `csr-h5ad` | 810.2 ms | 1.28x | 305.9 MB | — | PASS |
| `linalg.spmm_right_all_64` | `warm` | `csr-h5ad` | 902.8 ms | 0.89x | 153.6 MB | R/L=1.05, norm/raw=0.98x | PASS |
| `linalg.spmm_left_all_64` | `warm` | `csr-h5ad` | 857.3 ms | 0.92x | 193.1 MB | R/L=1.05 | PASS |
| `linalg.spmm_left_subset_0p1pct` | `warm` | `csr-h5ad` | 2.91 ms | 0.92x | 0.0 MB | prop=0.003 | PASS |
| `linalg.spmm_left_subset_cluster` | `warm` | `csr-h5ad` | 46.7 ms | 0.91x | 0.0 MB | prop=0.054 | PASS |
| `linalg.pca_hvg_50` | `warm` | `csr-h5ad` | 1.752 s | 0.93x | 1861.0 MB | cos=1.00000, cos=1.00000>=0.999 | PASS |
| `linalg.pathway_scores_512` | `warm` | `csr-h5ad` | 3.853 s | 0.94x | 576.7 MB | — | PASS |
| `transforms.tfidf_spmm_64` | `warm` | `csr-h5ad` | 913.2 ms | 0.91x | 153.6 MB | tfidf_build=452.2 ms (+161 MB) | PASS |
| `transforms.tfidf_pca_50` | `warm` | `csr-h5ad` | 1.769 s | 1.00x | 1631.9 MB | cos=1.00000, tfidf_build=452.2 ms (+161 MB), cos=1.00000>=0.999 | PASS |
| `transforms.control_subtract_spmm_64` | `warm` | `csr-h5ad` * | 931.1 ms | 0.96x | 153.6 MB | naive_dense=7.6 GB | PASS |
| `transforms.control_subtract_batch_hvg` | `warm` | `csr-h5ad` | 5.122 s | 21.76x | 151.5 MB | producer=5.089 s | PASS |
| `transforms.control_subtract_batch_hvg` | `cold` | `csr-h5ad` | 5.199 s | 22.09x | 151.5 MB | amp=0.48x | PASS |
| `transforms.zscore_spmm_64` | `warm` | `csr-h5ad` * | 932.1 ms | 0.96x | 153.6 MB | — | PASS |
| `transforms.zscore_batch_hvg` | `warm` | `csr-h5ad` | 5.101 s | 20.86x | 151.5 MB | producer=5.064 s, scale_hvg=763 MB | PASS |
| `transforms.zscore_batch_hvg` | `cold` | `csr-h5ad` | 5.160 s | 21.10x | 151.5 MB | amp=0.48x, scale_hvg=763 MB | PASS |
| `curation.shuffle_subset_80pct` | `warm` | `csr-zarr` | 7.280 s | 17.39x | 353.7 MB | — | PASS |
| `curation.concat_8_shards_union` | `warm` | `csr-zarr` | 2.140 s | 1.76x | 6.9 MB | — | PASS |
| `curation.sort_by_condition` | `warm` | `csr-zarr` | 1.024 s | 1.62x | 306.5 MB | — | PASS |
| `linalg.spmm_right_all_64` | `warm` | `csr-zarr` | 950.9 ms | 0.93x | 153.6 MB | R/L=1.06, norm/raw=1.06x | PASS |
| `linalg.spmm_left_all_64` | `warm` | `csr-zarr` | 896.5 ms | 0.97x | 193.1 MB | R/L=1.06 | PASS |
| `linalg.spmm_left_subset_0p1pct` | `warm` | `csr-zarr` | 2.84 ms | 0.90x | 0.0 MB | prop=0.003 | PASS |
| `linalg.spmm_left_subset_cluster` | `warm` | `csr-zarr` | 47.7 ms | 0.93x | 0.0 MB | prop=0.053 | PASS |
| `linalg.pca_hvg_50` | `warm` | `csr-zarr` | 1.721 s | 0.91x | 1680.1 MB | cos=1.00000, cos=1.00000>=0.999 | PASS |
| `linalg.pathway_scores_512` | `warm` | `csr-zarr` | 3.857 s | 0.94x | 577.2 MB | — | PASS |
| `transforms.tfidf_spmm_64` | `warm` | `csr-zarr` | 894.3 ms | 0.89x | 153.6 MB | tfidf_build=450.7 ms (+161 MB) | PASS |
| `transforms.tfidf_pca_50` | `warm` | `csr-zarr` | 1.822 s | 1.03x | 1612.8 MB | cos=1.00000, tfidf_build=450.7 ms (+161 MB), cos=1.00000>=0.999 | PASS |
| `transforms.control_subtract_spmm_64` | `warm` | `csr-zarr` * | 926.8 ms | 0.95x | 153.6 MB | naive_dense=7.6 GB | PASS |
| `transforms.control_subtract_batch_hvg` | `warm` | `csr-zarr` | 2.940 s | 12.49x | 22.6 MB | producer=2.948 s | PASS |
| `transforms.control_subtract_batch_hvg` | `cold` | `csr-zarr` | 3.116 s | 13.24x | 0.0 MB | amp=0.50x | PASS |
| `transforms.zscore_spmm_64` | `warm` | `csr-zarr` * | 942.0 ms | 0.97x | 153.6 MB | — | PASS |
| `transforms.zscore_batch_hvg` | `warm` | `csr-zarr` | 2.923 s | 11.95x | 0.0 MB | producer=2.918 s, scale_hvg=763 MB | PASS |
| `transforms.zscore_batch_hvg` | `cold` | `csr-zarr` | 3.181 s | 13.01x | 0.0 MB | amp=0.50x, scale_hvg=763 MB | PASS |
| `curation.shuffle_subset_80pct` | `warm` | `csc-mem` | 533.0 ms | 1.27x | 245.6 MB | — | PASS |
| `curation.concat_8_shards_union` | `warm` | `csc-mem` * | 979.1 ms | 0.80x | 289.6 MB | — | PASS |
| `curation.sort_by_condition` | `warm` | `csc-mem` | 1.758 s | 2.78x | 303.9 MB | — | PASS |
| `linalg.spmm_right_all_64` | `warm` | `csc-mem` | 1.757 s | 1.72x | 153.6 MB | R/L=1.02, norm/raw=1.08x | PASS |
| `linalg.spmm_left_all_64` | `warm` | `csc-mem` | 1.717 s | 1.85x | 144.3 MB | R/L=1.02 | PASS |
| `linalg.spmm_left_subset_0p1pct` | `warm` | `csc-mem` | 43.7 ms | 13.76x | 0.0 MB | prop=0.025 | PASS |
| `linalg.spmm_left_subset_cluster` | `warm` | `csc-mem` | 104.7 ms | 2.05x | 0.0 MB | prop=0.061 | PASS |
| `linalg.pca_hvg_50` | `warm` | `csc-mem` | 1.702 s | 0.90x | 1585.4 MB | cos=1.00000, cos=1.00000>=0.999 | PASS |
| `linalg.pathway_scores_512` | `warm` | `csc-mem` | 4.792 s | 1.17x | 576.8 MB | — | PASS |
| `transforms.tfidf_spmm_64` | `warm` | `csc-mem` | 1.650 s | 1.64x | 153.6 MB | tfidf_build=465.0 ms (+161 MB) | PASS |
| `transforms.tfidf_pca_50` | `warm` | `csc-mem` | 1.715 s | 0.97x | 1699.5 MB | cos=1.00000, tfidf_build=465.0 ms (+161 MB), cos=1.00000>=0.999 | PASS |
| `transforms.control_subtract_spmm_64` | `warm` | `csc-mem` * | 1.749 s | 1.79x | 104.8 MB | naive_dense=7.6 GB | PASS |
| `transforms.control_subtract_batch_hvg` | `warm` | `csc-mem` | 3.051 s | 12.96x | 0.0 MB | producer=3.032 s | PASS |
| `transforms.zscore_spmm_64` | `warm` | `csc-mem` * | 1.714 s | 1.77x | 153.6 MB | — | PASS |
| `transforms.zscore_batch_hvg` | `warm` | `csc-mem` | 3.057 s | 12.50x | 0.0 MB | producer=3.035 s, scale_hvg=763 MB | PASS |
| `de.wilcoxon_cluster_vs_rest` | `warm` | `csc-mem` | 512.2 ms | 0.82x | 86.3 MB | — | PASS |
| `curation.shuffle_subset_80pct` | `warm` | `csc-h5ad` | 1.716 s | 4.10x | 405.6 MB | — | PASS |
| `curation.concat_8_shards_union` | `warm` | `csc-h5ad` * | 1.495 s | 1.23x | 290.5 MB | — | PASS |
| `curation.sort_by_condition` | `warm` | `csc-h5ad` | 1.910 s | 3.02x | 303.2 MB | — | PASS |
| `linalg.spmm_right_all_64` | `warm` | `csc-h5ad` | 1.741 s | 1.71x | 153.6 MB | R/L=1.02, norm/raw=1.02x | PASS |
| `linalg.spmm_left_all_64` | `warm` | `csc-h5ad` | 1.705 s | 1.84x | 144.3 MB | R/L=1.02 | PASS |
| `linalg.spmm_left_subset_0p1pct` | `warm` | `csc-h5ad` | 43.5 ms | 13.71x | 0.0 MB | prop=0.026 | PASS |
| `linalg.spmm_left_subset_cluster` | `warm` | `csc-h5ad` | 103.7 ms | 2.03x | 0.0 MB | prop=0.061 | PASS |
| `linalg.pca_hvg_50` | `warm` | `csc-h5ad` | 1.792 s | 0.95x | 1533.6 MB | cos=1.00000, cos=1.00000>=0.999 | PASS |
| `linalg.pathway_scores_512` | `warm` | `csc-h5ad` | 4.747 s | 1.16x | 577.2 MB | — | PASS |
| `transforms.tfidf_spmm_64` | `warm` | `csc-h5ad` | 1.733 s | 1.73x | 153.6 MB | tfidf_build=460.0 ms (+161 MB) | PASS |
| `transforms.tfidf_pca_50` | `warm` | `csc-h5ad` | 1.808 s | 1.02x | 1532.3 MB | cos=1.00000, tfidf_build=460.0 ms (+161 MB), cos=1.00000>=0.999 | PASS |
| `transforms.control_subtract_spmm_64` | `warm` | `csc-h5ad` * | 1.798 s | 1.84x | 104.8 MB | naive_dense=7.6 GB | PASS |
| `transforms.control_subtract_batch_hvg` | `warm` | `csc-h5ad` | 5.785 s | 24.58x | 151.5 MB | producer=5.738 s | PASS |
| `transforms.control_subtract_batch_hvg` | `cold` | `csc-h5ad` | 5.887 s | 25.01x | 151.5 MB | amp=0.48x | PASS |
| `transforms.zscore_spmm_64` | `warm` | `csc-h5ad` * | 1.701 s | 1.76x | 153.6 MB | — | PASS |
| `transforms.zscore_batch_hvg` | `warm` | `csc-h5ad` | 5.767 s | 23.58x | 151.5 MB | producer=5.755 s, scale_hvg=763 MB | PASS |
| `transforms.zscore_batch_hvg` | `cold` | `csc-h5ad` | 5.891 s | 24.08x | 151.5 MB | amp=0.48x, scale_hvg=763 MB | PASS |
| `de.wilcoxon_cluster_vs_rest` | `warm` | `csc-h5ad` | 493.2 ms | 0.79x | 20.5 MB | — | PASS |
| `curation.shuffle_subset_80pct` | `warm` | `csc-zarr` | 2.029 s | 4.85x | 456.7 MB | — | PASS |
| `curation.concat_8_shards_union` | `warm` | `csc-zarr` * | 1.808 s | 1.49x | 569.2 MB | — | PASS |
| `curation.sort_by_condition` | `warm` | `csc-zarr` | 2.214 s | 3.51x | 303.2 MB | — | PASS |
| `linalg.spmm_right_all_64` | `warm` | `csc-zarr` | 1.763 s | 1.73x | 153.6 MB | R/L=1.02, norm/raw=1.04x | PASS |
| `linalg.spmm_left_all_64` | `warm` | `csc-zarr` | 1.731 s | 1.86x | 144.3 MB | R/L=1.02 | PASS |
| `linalg.spmm_left_subset_0p1pct` | `warm` | `csc-zarr` | 43.7 ms | 13.75x | 0.0 MB | prop=0.025 | PASS |
| `linalg.spmm_left_subset_cluster` | `warm` | `csc-zarr` | 104.6 ms | 2.04x | 0.0 MB | prop=0.060 | PASS |
| `linalg.pca_hvg_50` | `warm` | `csc-zarr` | 1.728 s | 0.92x | 1728.1 MB | cos=1.00000, cos=1.00000>=0.999 | PASS |
| `linalg.pathway_scores_512` | `warm` | `csc-zarr` | 4.784 s | 1.17x | 577.2 MB | — | PASS |
| `transforms.tfidf_spmm_64` | `warm` | `csc-zarr` | 1.679 s | 1.67x | 153.6 MB | tfidf_build=455.4 ms (+161 MB) | PASS |
| `transforms.tfidf_pca_50` | `warm` | `csc-zarr` | 1.765 s | 0.99x | 1566.7 MB | cos=1.00000, tfidf_build=455.4 ms (+161 MB), cos=1.00000>=0.999 | PASS |
| `transforms.control_subtract_spmm_64` | `warm` | `csc-zarr` * | 1.771 s | 1.82x | 104.8 MB | naive_dense=7.6 GB | PASS |
| `transforms.control_subtract_batch_hvg` | `warm` | `csc-zarr` | >=18.725 s | 79.56x | 225.2 MB | — | PASS |
| `transforms.control_subtract_batch_hvg` | `cold` | `csc-zarr` | >=18.694 s | 79.43x | 227.8 MB | amp=0.50x | PASS |
| `transforms.zscore_spmm_64` | `warm` | `csc-zarr` * | 1.668 s | 1.72x | 153.6 MB | — | PASS |
| `transforms.zscore_batch_hvg` | `warm` | `csc-zarr` | >=18.548 s | 75.83x | 227.8 MB | scale_hvg=763 MB | PASS |
| `transforms.zscore_batch_hvg` | `cold` | `csc-zarr` | >=18.685 s | 76.39x | 226.0 MB | amp=0.50x, scale_hvg=763 MB | PASS |
| `de.wilcoxon_cluster_vs_rest` | `warm` | `csc-zarr` | 497.5 ms | 0.80x | 1.7 MB | — | PASS |
| `curation.shuffle_subset_80pct` | `warm` | `bpcells-cell` | 2.096 s | 5.01x | 11.7 MB | — | PASS |
| `curation.concat_8_shards_union` | `warm` | `bpcells-cell` * | 612.6 ms | 0.50x | 153.7 MB | — | PASS |
| `curation.sort_by_condition` | `warm` | `bpcells-cell` | 2.228 s | 3.53x | 1.8 MB | — | PASS |
| `stats.subset_0p1pct_raw` | `warm` | `bpcells-cell` | 14.0 ms | 2.31x | 0.0 MB | prop=0.043 | PASS |
| `stats.subset_0p1pct_norm` | `warm` | `bpcells-cell` | 9.48 ms | 2.07x | 0.0 MB | prop=0.024 | PASS |
| `stats.subset_cluster_norm` | `warm` | `bpcells-cell` | 79.1 ms | 4.78x | 0.0 MB | prop=0.199 | PASS |
| `linalg.spmm_right_all_64` | `warm` | `bpcells-cell` | 718.8 ms | 0.71x | 146.6 MB | R/L=1.03, norm/raw=1.81x | PASS |
| `linalg.spmm_left_all_64` | `warm` | `bpcells-cell` | 698.2 ms | 0.75x | 778.9 MB | R/L=1.03 | PASS |
| `linalg.spmm_left_subset_0p1pct` | `warm` | `bpcells-cell` | 23.5 ms | 7.40x | 9.2 MB | prop=0.034 | PASS |
| `linalg.spmm_left_subset_cluster` | `warm` | `bpcells-cell` | 143.0 ms | 2.80x | 0.0 MB | prop=0.205 | PASS |
| `linalg.pca_hvg_50` | `warm` | `bpcells-cell` * | 5.164 s | 2.74x | 428.7 MB | cos=1.00000, cos=1.00000>=0.999 | PASS |
| `linalg.pathway_scores_512` | `warm` | `bpcells-cell` | 2.354 s | 0.58x | 1281.7 MB | — | PASS |
| `transforms.tfidf_spmm_64` | `warm` | `bpcells-cell` | 624.8 ms | 0.62x | 193.3 MB | — | PASS |
| `transforms.tfidf_pca_50` | `warm` | `bpcells-cell` * | 4.891 s | 2.75x | 405.3 MB | cos=1.00000, cos=1.00000>=0.999 | PASS |
| `transforms.control_subtract_spmm_64` | `warm` | `bpcells-cell` | 683.4 ms | 0.70x | 189.3 MB | — | PASS |
| `transforms.control_subtract_batch_hvg` | `warm` | `bpcells-cell` | 2.869 s | 12.19x | 50.5 MB | — | PASS |
| `transforms.control_subtract_batch_hvg` | `cold` | `bpcells-cell` | 3.168 s | 13.46x | 0.0 MB | amp=0.99x | PASS |
| `transforms.zscore_spmm_64` | `warm` | `bpcells-cell` | 792.1 ms | 0.82x | 142.5 MB | — | PASS |
| `transforms.zscore_batch_hvg` | `warm` | `bpcells-cell` | 2.885 s | 11.80x | 0.0 MB | — | PASS |
| `transforms.zscore_batch_hvg` | `cold` | `bpcells-cell` | 3.055 s | 12.49x | 0.0 MB | amp=0.99x | PASS |
| `de.wilcoxon_cluster_vs_rest` | `warm` | `bpcells-cell` * | >=480.258 s | 767.84x | 576.7 MB | — | PASS |
| `curation.shuffle_subset_80pct` | `warm` | `bpcells-feature` | 1.585 s | 3.79x | 1024.5 MB | — | PASS |
| `curation.concat_8_shards_union` | `warm` | `bpcells-feature` * | 5.185 s | 4.26x | 1431.7 MB | — | PASS |
| `curation.sort_by_condition` | `warm` | `bpcells-feature` | 1.819 s | 2.88x | 1024.3 MB | — | PASS |
| `stats.subset_0p1pct_raw` | `warm` | `bpcells-feature` | 287.0 ms | 47.48x | 132.7 MB | prop=0.502 | PASS |
| `stats.subset_0p1pct_norm` | `warm` | `bpcells-feature` | 365.1 ms | 79.88x | 1.5 MB | prop=0.392 | PASS |
| `stats.subset_cluster_norm` | `warm` | `bpcells-feature` | 409.3 ms | 24.72x | 1.6 MB | prop=0.440 | PASS |
| `linalg.spmm_right_all_64` | `warm` | `bpcells-feature` | 1.472 s | 1.45x | 1348.5 MB | R/L=1.64, norm/raw=1.12x | PASS |
| `linalg.spmm_left_all_64` | `warm` | `bpcells-feature` | 896.6 ms | 0.97x | 196.0 MB | R/L=1.64 | PASS |
| `linalg.spmm_left_subset_0p1pct` | `warm` | `bpcells-feature` | 367.1 ms | 115.65x | 9.2 MB | prop=0.409 | PASS |
| `linalg.spmm_left_subset_cluster` | `warm` | `bpcells-feature` | 426.3 ms | 8.34x | 0.0 MB | prop=0.475 | PASS |
| `linalg.pca_hvg_50` | `warm` | `bpcells-feature` * | 2.963 s | 1.57x | 1250.1 MB | cos=1.00000, cos=1.00000>=0.999 | PASS |
| `linalg.pathway_scores_512` | `warm` | `bpcells-feature` | >=10.000 s | 2.45x | 12135.3 MB | — | — |
| `transforms.tfidf_spmm_64` | `warm` | `bpcells-feature` | 1.397 s | 1.39x | 1378.0 MB | — | PASS |
| `transforms.tfidf_pca_50` | `warm` | `bpcells-feature` * | 2.928 s | 1.65x | 1204.1 MB | cos=1.00000, cos=1.00000>=0.999 | PASS |
| `transforms.control_subtract_spmm_64` | `warm` | `bpcells-feature` | 1.415 s | 1.45x | 1341.4 MB | — | PASS |
| `transforms.control_subtract_batch_hvg` | `warm` | `bpcells-feature` | 5.020 s | 21.33x | 21.0 MB | — | PASS |
| `transforms.control_subtract_batch_hvg` | `cold` | `bpcells-feature` | 5.027 s | 21.36x | 0.0 MB | amp=0.98x | PASS |
| `transforms.zscore_spmm_64` | `warm` | `bpcells-feature` | 1.542 s | 1.59x | 1281.6 MB | — | PASS |
| `transforms.zscore_batch_hvg` | `warm` | `bpcells-feature` | 4.825 s | 19.73x | 0.0 MB | — | PASS |
| `transforms.zscore_batch_hvg` | `cold` | `bpcells-feature` | 4.987 s | 20.39x | 0.0 MB | amp=0.98x | PASS |
| `de.wilcoxon_cluster_vs_rest` | `warm` | `bpcells-feature` * | >=474.687 s | 758.94x | 525.0 MB | — | PASS |
| `curation.shuffle_subset_80pct` | `warm` | `bpcells-cell-h5` | 27.683 s | 66.13x | 0.0 MB | — | PASS |
| `curation.concat_8_shards_union` | `warm` | `bpcells-cell-h5` * | 759.1 ms | 0.62x | 182.8 MB | — | PASS |
| `curation.sort_by_condition` | `warm` | `bpcells-cell-h5` | 31.044 s | 49.15x | 0.0 MB | — | PASS |
| `stats.subset_0p1pct_raw` | `warm` | `bpcells-cell-h5` | 52.5 ms | 8.68x | 0.0 MB | prop=0.097 | PASS |
| `stats.subset_0p1pct_norm` | `warm` | `bpcells-cell-h5` | 47.7 ms | 10.44x | 0.0 MB | prop=0.075 | PASS |
| `stats.subset_cluster_norm` | `warm` | `bpcells-cell-h5` | 647.3 ms | 39.09x | 0.0 MB | prop=1.021 | PASS |
| `linalg.spmm_right_all_64` | `warm` | `bpcells-cell-h5` | 917.6 ms | 0.90x | 190.7 MB | R/L=1.16, norm/raw=1.41x | PASS |
| `linalg.spmm_left_all_64` | `warm` | `bpcells-cell-h5` | 793.1 ms | 0.85x | 791.3 MB | R/L=1.16 | PASS |
| `linalg.spmm_left_subset_0p1pct` | `warm` | `bpcells-cell-h5` | 69.3 ms | 21.83x | 0.0 MB | prop=0.087 | PASS |
| `linalg.spmm_left_subset_cluster` | `warm` | `bpcells-cell-h5` | 1.343 s | 26.25x | 0.0 MB | prop=1.693 | PASS |
| `linalg.pca_hvg_50` | `warm` | `bpcells-cell-h5` * | 5.452 s | 2.89x | 438.0 MB | cos=1.00000, cos=1.00000>=0.999 | PASS |
| `linalg.pathway_scores_512` | `warm` | `bpcells-cell-h5` | 2.373 s | 0.58x | 1357.3 MB | — | PASS |
| `transforms.tfidf_spmm_64` | `warm` | `bpcells-cell-h5` | 838.2 ms | 0.83x | 146.5 MB | — | PASS |
| `transforms.tfidf_pca_50` | `warm` | `bpcells-cell-h5` * | 5.227 s | 2.94x | 438.5 MB | cos=1.00000, cos=1.00000>=0.999 | PASS |
| `transforms.control_subtract_spmm_64` | `warm` | `bpcells-cell-h5` | 901.3 ms | 0.92x | 155.7 MB | — | PASS |
| `transforms.control_subtract_batch_hvg` | `warm` | `bpcells-cell-h5` | 8.340 s | 35.44x | 120.0 MB | — | PASS |
| `transforms.control_subtract_batch_hvg` | `cold` | `bpcells-cell-h5` | 8.645 s | 36.73x | 44.7 MB | amp=0.90x | PASS |
| `transforms.zscore_spmm_64` | `warm` | `bpcells-cell-h5` | 1.006 s | 1.04x | 97.7 MB | — | PASS |
| `transforms.zscore_batch_hvg` | `warm` | `bpcells-cell-h5` | 8.450 s | 34.55x | 66.3 MB | — | PASS |
| `transforms.zscore_batch_hvg` | `cold` | `bpcells-cell-h5` | 8.762 s | 35.83x | 64.2 MB | amp=0.90x | PASS |
| `de.wilcoxon_cluster_vs_rest` | `warm` | `bpcells-cell-h5` * | >=465.532 s | 744.30x | 576.7 MB | — | PASS |
| `curation.shuffle_subset_80pct` | `warm` | `bpcells-feature-h5` | 2.068 s | 4.94x | 1028.6 MB | — | PASS |
| `curation.concat_8_shards_union` | `warm` | `bpcells-feature-h5` * | 5.306 s | 4.36x | 1420.5 MB | — | PASS |
| `curation.sort_by_condition` | `warm` | `bpcells-feature-h5` | 2.291 s | 3.63x | 1024.7 MB | — | PASS |
| `stats.subset_0p1pct_raw` | `warm` | `bpcells-feature-h5` | 467.6 ms | 77.36x | 161.6 MB | prop=0.494 | PASS |
| `stats.subset_0p1pct_norm` | `warm` | `bpcells-feature-h5` | 541.0 ms | 118.35x | 2.2 MB | prop=0.533 | PASS |
| `stats.subset_cluster_norm` | `warm` | `bpcells-feature-h5` | 584.0 ms | 35.27x | 1.9 MB | prop=0.575 | PASS |
| `linalg.spmm_right_all_64` | `warm` | `bpcells-feature-h5` | 1.477 s | 1.45x | 1297.4 MB | R/L=1.45, norm/raw=1.10x | PASS |
| `linalg.spmm_left_all_64` | `warm` | `bpcells-feature-h5` | 1.015 s | 1.09x | 118.9 MB | R/L=1.45 | PASS |
| `linalg.spmm_left_subset_0p1pct` | `warm` | `bpcells-feature-h5` | 555.9 ms | 175.14x | 0.0 MB | prop=0.548 | PASS |
| `linalg.spmm_left_subset_cluster` | `warm` | `bpcells-feature-h5` | 636.1 ms | 12.44x | 0.0 MB | prop=0.627 | PASS |
| `linalg.pca_hvg_50` | `warm` | `bpcells-feature-h5` * | 5.042 s | 2.68x | 888.4 MB | cos=1.00000, cos=1.00000>=0.999 | PASS |
| `linalg.pathway_scores_512` | `warm` | `bpcells-feature-h5` | >=10.000 s | 2.45x | 11832.3 MB | — | — |
| `transforms.tfidf_spmm_64` | `warm` | `bpcells-feature-h5` | 1.422 s | 1.42x | 1305.5 MB | — | PASS |
| `transforms.tfidf_pca_50` | `warm` | `bpcells-feature-h5` * | 4.987 s | 2.81x | 844.9 MB | cos=1.00000, cos=1.00000>=0.999 | PASS |
| `transforms.control_subtract_spmm_64` | `warm` | `bpcells-feature-h5` | 1.455 s | 1.49x | 1328.2 MB | — | PASS |
| `transforms.control_subtract_batch_hvg` | `warm` | `bpcells-feature-h5` | >=34.335 s | 145.89x | 3.7 MB | — | PASS |
| `transforms.control_subtract_batch_hvg` | `cold` | `bpcells-feature-h5` | >=34.504 s | 146.61x | 0.0 MB | amp=0.86x | PASS |
| `transforms.zscore_spmm_64` | `warm` | `bpcells-feature-h5` | 1.604 s | 1.66x | 1336.2 MB | — | PASS |
| `transforms.zscore_batch_hvg` | `warm` | `bpcells-feature-h5` | >=33.816 s | 138.26x | 0.0 MB | — | PASS |
| `transforms.zscore_batch_hvg` | `cold` | `bpcells-feature-h5` | >=34.271 s | 140.12x | 0.0 MB | amp=0.86x | PASS |
| `de.wilcoxon_cluster_vs_rest` | `warm` | `bpcells-feature-h5` * | >=474.787 s | 759.10x | 702.9 MB | — | PASS |
| `stats.subset_0p1pct_raw` | `warm` | `csr-mem` | 6.04 ms | 1.00x | 2.2 MB | prop=0.015 | PASS |
| `stats.subset_0p1pct_norm` | `warm` | `csr-mem` | 4.57 ms | 1.00x | 0.0 MB | prop=0.374 | PASS |
| `stats.subset_cluster_norm` | `warm` | `csr-mem` | 16.6 ms | 1.00x | 14.5 MB | prop=1.353 | PASS |
| `de.wilcoxon_cluster_vs_rest` | `warm` | `csr-mem` | 625.5 ms | 1.00x | 125.8 MB | — | PASS |
| `stats.subset_0p1pct_raw` | `warm` | `csr-h5ad` | 4.78 ms | 0.79x | 0.0 MB | prop=0.012 | PASS |
| `stats.subset_0p1pct_norm` | `warm` | `csr-h5ad` | 4.57 ms | 1.00x | 0.0 MB | prop=0.383 | PASS |
| `stats.subset_cluster_norm` | `warm` | `csr-h5ad` | 13.2 ms | 0.80x | 14.4 MB | prop=1.106 | PASS |
| `de.wilcoxon_cluster_vs_rest` | `warm` | `csr-h5ad` | 549.7 ms | 0.88x | 43.9 MB | — | PASS |
| `stats.subset_0p1pct_raw` | `warm` | `csr-zarr` | 4.43 ms | 0.73x | 0.0 MB | prop=0.011 | PASS |
| `stats.subset_0p1pct_norm` | `warm` | `csr-zarr` | 4.34 ms | 0.95x | 0.0 MB | prop=0.361 | PASS |
| `stats.subset_cluster_norm` | `warm` | `csr-zarr` | 12.6 ms | 0.76x | 14.1 MB | prop=1.046 | PASS |
| `de.wilcoxon_cluster_vs_rest` | `warm` | `csr-zarr` | 559.8 ms | 0.89x | 88.5 MB | — | PASS |
| `stats.subset_0p1pct_raw` | `warm` | `csc-mem` | 47.4 ms | 7.84x | 0.0 MB | prop=0.109 | PASS |
| `stats.subset_0p1pct_norm` | `warm` | `csc-mem` | 47.1 ms | 10.31x | 0.0 MB | prop=9.756 | PASS |
| `stats.subset_cluster_norm` | `warm` | `csc-mem` | 68.5 ms | 4.14x | 0.0 MB | prop=14.174 | PASS |
| `stats.subset_0p1pct_raw` | `warm` | `csc-h5ad` | 44.8 ms | 7.42x | 0.0 MB | prop=0.103 | PASS |
| `stats.subset_0p1pct_norm` | `warm` | `csc-h5ad` | 44.6 ms | 9.75x | 0.0 MB | prop=9.416 | PASS |
| `stats.subset_cluster_norm` | `warm` | `csc-h5ad` | 69.7 ms | 4.21x | 22.1 MB | prop=14.718 | PASS |
| `stats.subset_0p1pct_raw` | `warm` | `csc-zarr` | 45.2 ms | 7.48x | 0.0 MB | prop=0.103 | PASS |
| `stats.subset_0p1pct_norm` | `warm` | `csc-zarr` | 45.0 ms | 9.84x | 0.0 MB | prop=9.193 | PASS |
| `stats.subset_cluster_norm` | `warm` | `csc-zarr` | 69.1 ms | 4.17x | 19.0 MB | prop=14.128 | PASS |

### 2.5 Tier C — Guardrails (`storage.materialize_normalized`, `transforms.raw_spmm_64`, `stats.*`, `feature_read.*`)

| Operation | Mode | System | Median Time | vs `csr-mem` | Peak Working RAM | Key Diagnostic / Guardrail | Verified |
|---|---:|---|---:|---:|---:|---|:---:|
| `storage.materialize_normalized` | `warm` | `csr-mem` | 745.4 ms | 1.00x | 537.2 MB | eager_float32_copy | PASS |
| `subset.all_obs_norm_hvg` | `warm` | `csr-mem` | 124.6 ms | 1.00x | 0.0 MB | — | PASS |
| `linalg.spmm_left_hvg_64` | `warm` | `csr-mem` | 183.9 ms | 1.00x | 47.8 MB | — | PASS |
| `transforms.raw_spmm_64` | `warm` | `csr-mem` | 1.468 s | 1.00x | 640.9 MB | norm/raw=0.69x | PASS |
| `feature_read.single_high` | `warm` | `csr-mem` | 67.7 ms | 1.00x | 0.0 MB | — | PASS |
| `feature_read.single_med` | `warm` | `csr-mem` | 63.5 ms | 1.00x | 0.0 MB | — | PASS |
| `feature_read.single_low` | `warm` | `csr-mem` | 63.3 ms | 1.00x | 0.0 MB | — | PASS |
| `feature_read.markers_64_dense_norm` | `warm` | `csr-mem` | 74.1 ms | 1.00x | 0.0 MB | — | PASS |
| `feature_read.markers_64_sparse_raw` | `warm` | `csr-mem` | 71.3 ms | 1.00x | 0.0 MB | — | PASS |
| `storage.materialize_normalized` | `warm` | `cscm-h5ad` | 0.00 ms | 0.00x | 0.0 MB | lazy_on_the_fly | PASS |
| `subset.all_obs_norm_hvg` | `warm` | `cscm-h5ad` | 68.7 ms | 0.55x | 0.0 MB | — | PASS |
| `subset.all_obs_norm_hvg` | `cold` | `cscm-h5ad` | 235.9 ms | 1.89x | 0.0 MB | amp=1.01x | PASS |
| `stats.full_qc_raw` | `warm` | `cscm-h5ad` | 68.3 ms | 0.17x | 0.0 MB | — | PASS |
| `stats.full_qc_raw` | `cold` | `cscm-h5ad` | 238.6 ms | 0.59x | 16.3 MB | amp=1.01x | PASS |
| `stats.full_mean_var_norm` | `warm` | `cscm-h5ad` | 15.8 ms | 1.29x | 0.0 MB | — | PASS |
| `stats.grouped_clusters` | `warm` | `cscm-h5ad` | 58.6 ms | 0.04x | 6.0 MB | — | PASS |
| `stats.grouped_markers_64` | `warm` | `cscm-h5ad` | 53.6 ms | 0.55x | 0.0 MB | — | PASS |
| `linalg.spmm_left_hvg_64` | `warm` | `cscm-h5ad` | 69.7 ms | 0.38x | 0.0 MB | — | PASS |
| `transforms.raw_spmm_64` | `warm` | `cscm-h5ad` | 31.1 ms | 0.02x | 0.0 MB | norm/raw=1.11x | PASS |
| `feature_read.single_high` | `warm` | `cscm-h5ad` | 29.9 ms | 0.44x | 0.0 MB | — | PASS |
| `feature_read.single_high` | `cold` | `cscm-h5ad` | 197.5 ms | 2.92x | 0.0 MB | amp=1.01x | PASS |
| `feature_read.single_med` | `warm` | `cscm-h5ad` | 30.2 ms | 0.47x | 0.0 MB | — | PASS |
| `feature_read.single_med` | `cold` | `cscm-h5ad` | 197.1 ms | 3.10x | 0.0 MB | amp=1.01x | PASS |
| `feature_read.single_low` | `warm` | `cscm-h5ad` | 29.8 ms | 0.47x | 0.0 MB | — | PASS |
| `feature_read.single_low` | `cold` | `cscm-h5ad` | 199.5 ms | 3.15x | 0.0 MB | amp=1.01x | PASS |
| `feature_read.markers_64_dense_norm` | `warm` | `cscm-h5ad` | 49.2 ms | 0.66x | 0.0 MB | — | PASS |
| `feature_read.markers_64_dense_norm` | `cold` | `cscm-h5ad` | 217.8 ms | 2.94x | 0.0 MB | amp=1.01x | PASS |
| `feature_read.markers_64_sparse_raw` | `warm` | `cscm-h5ad` | 67.0 ms | 0.94x | 0.0 MB | — | PASS |
| `feature_read.markers_64_sparse_raw` | `cold` | `cscm-h5ad` | 232.0 ms | 3.25x | 0.0 MB | amp=1.01x | PASS |
| `storage.materialize_normalized` | `warm` | `cscm-zarr` | 0.00 ms | 0.00x | 0.0 MB | lazy_on_the_fly | PASS |
| `subset.all_obs_norm_hvg` | `warm` | `cscm-zarr` | 64.7 ms | 0.52x | 0.0 MB | — | PASS |
| `subset.all_obs_norm_hvg` | `cold` | `cscm-zarr` | 200.0 ms | 1.61x | 0.0 MB | amp=1.06x | PASS |
| `stats.full_qc_raw` | `warm` | `cscm-zarr` | 68.6 ms | 0.17x | 0.0 MB | — | PASS |
| `stats.full_qc_raw` | `cold` | `cscm-zarr` | 216.2 ms | 0.53x | 1.1 MB | amp=1.06x | PASS |
| `stats.full_mean_var_norm` | `warm` | `cscm-zarr` | 15.8 ms | 1.29x | 0.0 MB | — | PASS |
| `stats.grouped_clusters` | `warm` | `cscm-zarr` | 55.0 ms | 0.04x | 0.0 MB | — | PASS |
| `stats.grouped_markers_64` | `warm` | `cscm-zarr` | 57.1 ms | 0.58x | 0.0 MB | — | PASS |
| `linalg.spmm_left_hvg_64` | `warm` | `cscm-zarr` | 70.5 ms | 0.38x | 0.0 MB | — | PASS |
| `transforms.raw_spmm_64` | `warm` | `cscm-zarr` | 32.7 ms | 0.02x | 0.0 MB | norm/raw=1.07x | PASS |
| `feature_read.single_high` | `warm` | `cscm-zarr` | 30.1 ms | 0.44x | 0.0 MB | — | PASS |
| `feature_read.single_high` | `cold` | `cscm-zarr` | 171.4 ms | 2.53x | 3.5 MB | amp=1.06x | PASS |
| `feature_read.single_med` | `warm` | `cscm-zarr` | 30.6 ms | 0.48x | 0.0 MB | — | PASS |
| `feature_read.single_med` | `cold` | `cscm-zarr` | 167.8 ms | 2.64x | 1.7 MB | amp=1.06x | PASS |
| `feature_read.single_low` | `warm` | `cscm-zarr` | 29.9 ms | 0.47x | 0.0 MB | — | PASS |
| `feature_read.single_low` | `cold` | `cscm-zarr` | 170.4 ms | 2.69x | 0.0 MB | amp=1.06x | PASS |
| `feature_read.markers_64_dense_norm` | `warm` | `cscm-zarr` | 52.6 ms | 0.71x | 0.0 MB | — | PASS |
| `feature_read.markers_64_dense_norm` | `cold` | `cscm-zarr` | 189.7 ms | 2.56x | 0.0 MB | amp=1.06x | PASS |
| `feature_read.markers_64_sparse_raw` | `warm` | `cscm-zarr` | 68.7 ms | 0.96x | 0.0 MB | — | PASS |
| `feature_read.markers_64_sparse_raw` | `cold` | `cscm-zarr` | 206.7 ms | 2.90x | 0.0 MB | amp=1.06x | PASS |
| `storage.materialize_normalized` | `warm` | `csr-gather` | 736.9 ms | 0.99x | 455.9 MB | eager_float32_copy | PASS |
| `subset.all_obs_norm_hvg` | `warm` | `csr-gather` | 7.41 ms | 0.06x | 0.0 MB | — | PASS |
| `storage.materialize_normalized` | `warm` | `csr-h5ad` | 995.6 ms | 1.34x | 459.9 MB | eager_float32_copy | PASS |
| `subset.all_obs_norm_hvg` | `warm` | `csr-h5ad` | 296.8 ms | 2.38x | 128.7 MB | — | PASS |
| `subset.all_obs_norm_hvg` | `cold` | `csr-h5ad` | 469.7 ms | 3.77x | 128.7 MB | amp=0.50x | PASS |
| `linalg.spmm_left_hvg_64` | `warm` | `csr-h5ad` | 182.3 ms | 0.99x | 47.8 MB | — | PASS |
| `transforms.raw_spmm_64` | `warm` | `csr-h5ad` | 917.8 ms | 0.63x | 153.6 MB | norm/raw=0.98x | PASS |
| `feature_read.single_high` | `warm` | `csr-h5ad` | 142.2 ms | 2.10x | 153.2 MB | — | PASS |
| `feature_read.single_high` | `cold` | `csr-h5ad` | 300.2 ms | 4.43x | 153.2 MB | amp=0.48x | PASS |
| `feature_read.single_med` | `warm` | `csr-h5ad` | 138.5 ms | 2.18x | 153.2 MB | — | PASS |
| `feature_read.single_med` | `cold` | `csr-h5ad` | 294.6 ms | 4.64x | 153.2 MB | amp=0.48x | PASS |
| `feature_read.single_low` | `warm` | `csr-h5ad` | 137.6 ms | 2.17x | 153.2 MB | — | PASS |
| `feature_read.single_low` | `cold` | `csr-h5ad` | 293.6 ms | 4.64x | 153.2 MB | amp=0.48x | PASS |
| `feature_read.markers_64_dense_norm` | `warm` | `csr-h5ad` | 149.9 ms | 2.02x | 129.2 MB | — | PASS |
| `feature_read.markers_64_dense_norm` | `cold` | `csr-h5ad` | 301.3 ms | 4.07x | 129.2 MB | amp=0.48x | PASS |
| `feature_read.markers_64_sparse_raw` | `warm` | `csr-h5ad` | 223.0 ms | 3.13x | 153.1 MB | — | PASS |
| `feature_read.markers_64_sparse_raw` | `cold` | `csr-h5ad` | 298.7 ms | 4.19x | 153.1 MB | amp=0.48x | PASS |
| `storage.materialize_normalized` | `warm` | `csr-zarr` | 1.349 s | 1.81x | 533.4 MB | eager_float32_copy | PASS |
| `subset.all_obs_norm_hvg` | `warm` | `csr-zarr` | 340.8 ms | 2.74x | 207.7 MB | — | PASS |
| `subset.all_obs_norm_hvg` | `cold` | `csr-zarr` | 566.8 ms | 4.55x | 207.4 MB | amp=0.50x | PASS |
| `linalg.spmm_left_hvg_64` | `warm` | `csr-zarr` | 183.6 ms | 1.00x | 47.8 MB | — | PASS |
| `transforms.raw_spmm_64` | `warm` | `csr-zarr` | 897.4 ms | 0.61x | 153.6 MB | norm/raw=1.06x | PASS |
| `feature_read.single_high` | `warm` | `csr-zarr` | 289.9 ms | 4.28x | 229.4 MB | — | PASS |
| `feature_read.single_high` | `cold` | `csr-zarr` | 406.8 ms | 6.01x | 227.6 MB | amp=0.50x | PASS |
| `feature_read.single_med` | `warm` | `csr-zarr` | 284.0 ms | 4.47x | 227.6 MB | — | PASS |
| `feature_read.single_med` | `cold` | `csr-zarr` | 404.3 ms | 6.36x | 227.6 MB | amp=0.50x | PASS |
| `feature_read.single_low` | `warm` | `csr-zarr` | 283.7 ms | 4.48x | 227.6 MB | — | PASS |
| `feature_read.single_low` | `cold` | `csr-zarr` | 403.4 ms | 6.37x | 227.6 MB | amp=0.50x | PASS |
| `feature_read.markers_64_dense_norm` | `warm` | `csr-zarr` | 296.8 ms | 4.01x | 203.6 MB | — | PASS |
| `feature_read.markers_64_dense_norm` | `cold` | `csr-zarr` | 413.9 ms | 5.59x | 205.4 MB | amp=0.50x | PASS |
| `feature_read.markers_64_sparse_raw` | `warm` | `csr-zarr` | 351.2 ms | 4.93x | 227.5 MB | — | PASS |
| `feature_read.markers_64_sparse_raw` | `cold` | `csr-zarr` | 413.3 ms | 5.80x | 227.5 MB | amp=0.50x | PASS |
| `storage.materialize_normalized` | `warm` | `csc-mem` | 737.5 ms | 0.99x | 460.8 MB | eager_float32_copy | PASS |
| `subset.all_obs_norm_hvg` | `warm` | `csc-mem` | 95.9 ms | 0.77x | 0.0 MB | — | PASS |
| `linalg.spmm_left_hvg_64` | `warm` | `csc-mem` | 266.2 ms | 1.45x | 47.8 MB | — | PASS |
| `transforms.raw_spmm_64` | `warm` | `csc-mem` | 1.624 s | 1.11x | 153.6 MB | norm/raw=1.08x | PASS |
| `feature_read.single_high` | `warm` | `csc-mem` | 29.3 ms | 0.43x | 0.0 MB | — | PASS |
| `feature_read.single_med` | `warm` | `csc-mem` | 28.5 ms | 0.45x | 0.0 MB | — | PASS |
| `feature_read.single_low` | `warm` | `csc-mem` | 28.4 ms | 0.45x | 0.0 MB | — | PASS |
| `feature_read.markers_64_dense_norm` | `warm` | `csc-mem` | 32.3 ms | 0.44x | 0.0 MB | — | PASS |
| `feature_read.markers_64_sparse_raw` | `warm` | `csc-mem` | 28.4 ms | 0.40x | 0.0 MB | — | PASS |
| `storage.materialize_normalized` | `warm` | `csc-h5ad` | 998.8 ms | 1.34x | 460.8 MB | eager_float32_copy | PASS |
| `subset.all_obs_norm_hvg` | `warm` | `csc-h5ad` | 266.2 ms | 2.14x | 128.7 MB | — | PASS |
| `subset.all_obs_norm_hvg` | `cold` | `csc-h5ad` | 446.2 ms | 3.58x | 128.7 MB | amp=0.50x | PASS |
| `linalg.spmm_left_hvg_64` | `warm` | `csc-h5ad` | 260.4 ms | 1.42x | 47.8 MB | — | PASS |
| `transforms.raw_spmm_64` | `warm` | `csc-h5ad` | 1.713 s | 1.17x | 153.6 MB | norm/raw=1.02x | PASS |
| `feature_read.single_high` | `warm` | `csc-h5ad` | 31.4 ms | 0.46x | 0.0 MB | — | PASS |
| `feature_read.single_high` | `cold` | `csc-h5ad` | 35.1 ms | 0.52x | 0.0 MB | amp=0.00x | PASS |
| `feature_read.single_med` | `warm` | `csc-h5ad` | 31.2 ms | 0.49x | 0.0 MB | — | PASS |
| `feature_read.single_med` | `cold` | `csc-h5ad` | 33.5 ms | 0.53x | 0.0 MB | amp=0.00x | PASS |
| `feature_read.single_low` | `warm` | `csc-h5ad` | 31.1 ms | 0.49x | 0.0 MB | — | PASS |
| `feature_read.single_low` | `cold` | `csc-h5ad` | 33.2 ms | 0.52x | 0.0 MB | amp=0.00x | PASS |
| `feature_read.markers_64_dense_norm` | `warm` | `csc-h5ad` | 60.2 ms | 0.81x | 0.0 MB | — | PASS |
| `feature_read.markers_64_dense_norm` | `cold` | `csc-h5ad` | 80.1 ms | 1.08x | 0.0 MB | amp=0.04x | PASS |
| `feature_read.markers_64_sparse_raw` | `warm` | `csc-h5ad` | 54.3 ms | 0.76x | 0.0 MB | — | PASS |
| `feature_read.markers_64_sparse_raw` | `cold` | `csc-h5ad` | 74.7 ms | 1.05x | 0.0 MB | amp=0.04x | PASS |
| `storage.materialize_normalized` | `warm` | `csc-zarr` | 1.455 s | 1.95x | 460.8 MB | eager_float32_copy | PASS |
| `subset.all_obs_norm_hvg` | `warm` | `csc-zarr` | 320.7 ms | 2.57x | 205.5 MB | — | PASS |
| `subset.all_obs_norm_hvg` | `cold` | `csc-zarr` | 544.8 ms | 4.37x | 203.5 MB | amp=0.50x | PASS |
| `linalg.spmm_left_hvg_64` | `warm` | `csc-zarr` | 266.3 ms | 1.45x | 47.8 MB | — | PASS |
| `transforms.raw_spmm_64` | `warm` | `csc-zarr` | 1.703 s | 1.16x | 153.6 MB | norm/raw=1.04x | PASS |
| `feature_read.single_high` | `warm` | `csc-zarr` | 11.3 ms | 0.17x | 0.0 MB | — | PASS |
| `feature_read.single_high` | `cold` | `csc-zarr` | 16.9 ms | 0.25x | 0.0 MB | amp=0.01x | PASS |
| `feature_read.single_med` | `warm` | `csc-zarr` | 11.0 ms | 0.17x | 0.0 MB | — | PASS |
| `feature_read.single_med` | `cold` | `csc-zarr` | 15.5 ms | 0.24x | 0.0 MB | amp=0.01x | PASS |
| `feature_read.single_low` | `warm` | `csc-zarr` | 10.7 ms | 0.17x | 0.0 MB | — | PASS |
| `feature_read.single_low` | `cold` | `csc-zarr` | 15.5 ms | 0.24x | 0.0 MB | amp=0.01x | PASS |
| `feature_read.markers_64_dense_norm` | `warm` | `csc-zarr` | 94.6 ms | 1.28x | 0.0 MB | — | PASS |
| `feature_read.markers_64_dense_norm` | `cold` | `csc-zarr` | 161.1 ms | 2.18x | 0.0 MB | amp=0.38x | PASS |
| `feature_read.markers_64_sparse_raw` | `warm` | `csc-zarr` | 101.4 ms | 1.42x | 0.0 MB | — | PASS |
| `feature_read.markers_64_sparse_raw` | `cold` | `csc-zarr` | 169.6 ms | 2.38x | 0.0 MB | amp=0.38x | PASS |
| `storage.materialize_normalized` | `warm` | `bpcells-cell` | 0.00 ms | 0.00x | 0.0 MB | lazy_on_the_fly | PASS |
| `subset.all_obs_norm_hvg` | `warm` | `bpcells-cell` | 609.1 ms | 4.89x | 94.9 MB | — | PASS |
| `subset.all_obs_norm_hvg` | `cold` | `bpcells-cell` | 516.6 ms | 4.15x | 81.7 MB | amp=0.99x | PASS |
| `stats.full_qc_raw` | `warm` | `bpcells-cell` | 324.0 ms | 0.80x | 51.6 MB | — | PASS |
| `stats.full_qc_raw` | `cold` | `bpcells-cell` | 304.3 ms | 0.75x | 38.5 MB | amp=0.99x | PASS |
| `stats.full_mean_var_norm` | `warm` | `bpcells-cell` | 397.6 ms | 32.50x | 46.2 MB | — | PASS |
| `stats.grouped_clusters` | `warm` | `bpcells-cell` | 900.8 ms | 0.67x | 14.4 MB | — | PASS |
| `stats.grouped_markers_64` | `warm` | `bpcells-cell` | 480.2 ms | 4.91x | 0.0 MB | — | PASS |
| `linalg.spmm_left_hvg_64` | `warm` | `bpcells-cell` | 452.5 ms | 2.46x | 145.5 MB | — | PASS |
| `transforms.raw_spmm_64` | `warm` | `bpcells-cell` | 396.7 ms | 0.27x | 146.5 MB | norm/raw=1.81x | PASS |
| `feature_read.single_high` | `warm` | `bpcells-cell` | 105.2 ms | 1.55x | 0.0 MB | — | PASS |
| `feature_read.single_high` | `cold` | `bpcells-cell` | 116.6 ms | 1.72x | 0.0 MB | amp=0.99x | PASS |
| `feature_read.single_med` | `warm` | `bpcells-cell` | 94.1 ms | 1.48x | 0.0 MB | — | PASS |
| `feature_read.single_med` | `cold` | `bpcells-cell` | 111.2 ms | 1.75x | 0.0 MB | amp=0.99x | PASS |
| `feature_read.single_low` | `warm` | `bpcells-cell` | 93.5 ms | 1.48x | 0.0 MB | — | PASS |
| `feature_read.single_low` | `cold` | `bpcells-cell` | 106.6 ms | 1.68x | 0.0 MB | amp=0.99x | PASS |
| `feature_read.markers_64_dense_norm` | `warm` | `bpcells-cell` | 397.7 ms | 5.37x | 219.8 MB | — | PASS |
| `feature_read.markers_64_dense_norm` | `cold` | `bpcells-cell` | 272.8 ms | 3.68x | 166.9 MB | amp=0.99x | PASS |
| `feature_read.markers_64_sparse_raw` | `warm` | `bpcells-cell` | 94.8 ms | 1.33x | 0.0 MB | — | PASS |
| `feature_read.markers_64_sparse_raw` | `cold` | `bpcells-cell` | 106.2 ms | 1.49x | 0.0 MB | amp=0.99x | PASS |
| `storage.materialize_normalized` | `warm` | `bpcells-feature` | 0.00 ms | 0.00x | 0.0 MB | lazy_on_the_fly | PASS |
| `subset.all_obs_norm_hvg` | `warm` | `bpcells-feature` | 515.9 ms | 4.14x | 102.9 MB | — | PASS |
| `subset.all_obs_norm_hvg` | `cold` | `bpcells-feature` | 427.2 ms | 3.43x | 81.7 MB | amp=0.98x | PASS |
| `stats.full_qc_raw` | `warm` | `bpcells-feature` | 571.9 ms | 1.41x | 145.9 MB | — | PASS |
| `stats.full_qc_raw` | `cold` | `bpcells-feature` | 565.1 ms | 1.40x | 0.0 MB | amp=0.98x | PASS |
| `stats.full_mean_var_norm` | `warm` | `bpcells-feature` | 931.0 ms | 76.09x | 121.0 MB | — | PASS |
| `stats.grouped_clusters` | `warm` | `bpcells-feature` | 1.366 s | 1.02x | 0.8 MB | — | PASS |
| `stats.grouped_markers_64` | `warm` | `bpcells-feature` | 652.2 ms | 6.66x | 42.6 MB | — | PASS |
| `linalg.spmm_left_hvg_64` | `warm` | `bpcells-feature` | 916.2 ms | 4.98x | 181.4 MB | — | PASS |
| `transforms.raw_spmm_64` | `warm` | `bpcells-feature` | 1.311 s | 0.89x | 1389.3 MB | norm/raw=1.12x | PASS |
| `feature_read.single_high` | `warm` | `bpcells-feature` | 30.8 ms | 0.45x | 0.0 MB | — | PASS |
| `feature_read.single_high` | `cold` | `bpcells-feature` | 31.0 ms | 0.46x | 0.0 MB | amp=0.03x | PASS |
| `feature_read.single_med` | `warm` | `bpcells-feature` | 24.3 ms | 0.38x | 0.0 MB | — | PASS |
| `feature_read.single_med` | `cold` | `bpcells-feature` | 28.0 ms | 0.44x | 0.0 MB | amp=0.03x | PASS |
| `feature_read.single_low` | `warm` | `bpcells-feature` | 24.1 ms | 0.38x | 0.0 MB | — | PASS |
| `feature_read.single_low` | `cold` | `bpcells-feature` | 27.3 ms | 0.43x | 0.0 MB | amp=0.03x | PASS |
| `feature_read.markers_64_dense_norm` | `warm` | `bpcells-feature` | 327.8 ms | 4.43x | 170.9 MB | — | PASS |
| `feature_read.markers_64_dense_norm` | `cold` | `bpcells-feature` | 309.4 ms | 4.18x | 120.1 MB | amp=0.27x | PASS |
| `feature_read.markers_64_sparse_raw` | `warm` | `bpcells-feature` | 26.9 ms | 0.38x | 0.0 MB | — | PASS |
| `feature_read.markers_64_sparse_raw` | `cold` | `bpcells-feature` | 48.7 ms | 0.68x | 0.0 MB | amp=0.27x | PASS |
| `storage.materialize_normalized` | `warm` | `bpcells-cell-h5` | 0.00 ms | 0.00x | 0.0 MB | lazy_on_the_fly | PASS |
| `subset.all_obs_norm_hvg` | `warm` | `bpcells-cell-h5` | 668.3 ms | 5.36x | 131.2 MB | — | PASS |
| `subset.all_obs_norm_hvg` | `cold` | `bpcells-cell-h5` | 716.0 ms | 5.75x | 105.5 MB | amp=0.90x | PASS |
| `stats.full_qc_raw` | `warm` | `bpcells-cell-h5` | 538.7 ms | 1.33x | 79.1 MB | — | PASS |
| `stats.full_qc_raw` | `cold` | `bpcells-cell-h5` | 747.6 ms | 1.85x | 65.5 MB | amp=0.90x | PASS |
| `stats.full_mean_var_norm` | `warm` | `bpcells-cell-h5` | 634.2 ms | 51.84x | 27.9 MB | — | PASS |
| `stats.grouped_clusters` | `warm` | `bpcells-cell-h5` | 1.018 s | 0.76x | 14.0 MB | — | PASS |
| `stats.grouped_markers_64` | `warm` | `bpcells-cell-h5` | 558.4 ms | 5.71x | 0.0 MB | — | PASS |
| `linalg.spmm_left_hvg_64` | `warm` | `bpcells-cell-h5` | 685.1 ms | 3.73x | 96.7 MB | — | PASS |
| `transforms.raw_spmm_64` | `warm` | `bpcells-cell-h5` | 650.9 ms | 0.44x | 642.8 MB | norm/raw=1.41x | PASS |
| `feature_read.single_high` | `warm` | `bpcells-cell-h5` | 151.7 ms | 2.24x | 0.0 MB | — | PASS |
| `feature_read.single_high` | `cold` | `bpcells-cell-h5` | 310.9 ms | 4.59x | 0.0 MB | amp=0.90x | PASS |
| `feature_read.single_med` | `warm` | `bpcells-cell-h5` | 142.0 ms | 2.23x | 0.0 MB | — | PASS |
| `feature_read.single_med` | `cold` | `bpcells-cell-h5` | 342.5 ms | 5.39x | 0.0 MB | amp=0.90x | PASS |
| `feature_read.single_low` | `warm` | `bpcells-cell-h5` | 141.1 ms | 2.23x | 0.0 MB | — | PASS |
| `feature_read.single_low` | `cold` | `bpcells-cell-h5` | 321.4 ms | 5.08x | 0.0 MB | amp=0.90x | PASS |
| `feature_read.markers_64_dense_norm` | `warm` | `bpcells-cell-h5` | 442.6 ms | 5.98x | 170.9 MB | — | PASS |
| `feature_read.markers_64_dense_norm` | `cold` | `bpcells-cell-h5` | 506.8 ms | 6.84x | 166.5 MB | amp=0.90x | PASS |
| `feature_read.markers_64_sparse_raw` | `warm` | `bpcells-cell-h5` | 143.8 ms | 2.02x | 0.0 MB | — | PASS |
| `feature_read.markers_64_sparse_raw` | `cold` | `bpcells-cell-h5` | 302.5 ms | 4.24x | 0.0 MB | amp=0.90x | PASS |
| `storage.materialize_normalized` | `warm` | `bpcells-feature-h5` | 0.00 ms | 0.00x | 0.0 MB | lazy_on_the_fly | PASS |
| `subset.all_obs_norm_hvg` | `warm` | `bpcells-feature-h5` | 1.012 s | 8.13x | 103.8 MB | — | PASS |
| `subset.all_obs_norm_hvg` | `cold` | `bpcells-feature-h5` | 1.074 s | 8.62x | 81.7 MB | amp=0.86x | PASS |
| `stats.full_qc_raw` | `warm` | `bpcells-feature-h5` | 947.4 ms | 2.34x | 140.6 MB | — | PASS |
| `stats.full_qc_raw` | `cold` | `bpcells-feature-h5` | 1.100 s | 2.72x | 2.6 MB | amp=0.87x | PASS |
| `stats.full_mean_var_norm` | `warm` | `bpcells-feature-h5` | 1.015 s | 82.99x | 97.5 MB | — | PASS |
| `stats.grouped_clusters` | `warm` | `bpcells-feature-h5` | 1.444 s | 1.08x | 19.3 MB | — | PASS |
| `stats.grouped_markers_64` | `warm` | `bpcells-feature-h5` | 759.0 ms | 7.76x | 64.7 MB | — | PASS |
| `linalg.spmm_left_hvg_64` | `warm` | `bpcells-feature-h5` | 2.790 s | 15.17x | 184.2 MB | — | PASS |
| `transforms.raw_spmm_64` | `warm` | `bpcells-feature-h5` | 1.339 s | 0.91x | 1334.5 MB | norm/raw=1.10x | PASS |
| `feature_read.single_high` | `warm` | `bpcells-feature-h5` | 33.7 ms | 0.50x | 0.0 MB | — | PASS |
| `feature_read.single_high` | `cold` | `bpcells-feature-h5` | 36.9 ms | 0.55x | 0.0 MB | amp=0.06x | PASS |
| `feature_read.single_med` | `warm` | `bpcells-feature-h5` | 28.0 ms | 0.44x | 0.0 MB | — | PASS |
| `feature_read.single_med` | `cold` | `bpcells-feature-h5` | 36.8 ms | 0.58x | 0.0 MB | amp=0.06x | PASS |
| `feature_read.single_low` | `warm` | `bpcells-feature-h5` | 27.7 ms | 0.44x | 0.0 MB | — | PASS |
| `feature_read.single_low` | `cold` | `bpcells-feature-h5` | 34.2 ms | 0.54x | 0.0 MB | amp=0.05x | PASS |
| `feature_read.markers_64_dense_norm` | `warm` | `bpcells-feature-h5` | 405.5 ms | 5.48x | 173.2 MB | — | PASS |
| `feature_read.markers_64_dense_norm` | `cold` | `bpcells-feature-h5` | 310.2 ms | 4.19x | 168.5 MB | amp=0.45x | PASS |
| `feature_read.markers_64_sparse_raw` | `warm` | `bpcells-feature-h5` | 51.4 ms | 0.72x | 0.0 MB | — | PASS |
| `feature_read.markers_64_sparse_raw` | `cold` | `bpcells-feature-h5` | 133.2 ms | 1.87x | 0.0 MB | amp=0.45x | PASS |
| `stats.full_qc_raw` | `warm` | `csr-mem` | 404.4 ms | 1.00x | 227.7 MB | — | PASS |
| `stats.full_mean_var_norm` | `warm` | `csr-mem` | 12.2 ms | 1.00x | 0.0 MB | — | PASS |
| `stats.grouped_clusters` | `warm` | `csr-mem` | 1.341 s | 1.00x | 178.2 MB | — | PASS |
| `stats.grouped_markers_64` | `warm` | `csr-mem` | 97.9 ms | 1.00x | 0.0 MB | — | PASS |
| `stats.full_qc_raw` | `warm` | `csr-h5ad` | 401.7 ms | 0.99x | 227.7 MB | — | PASS |
| `stats.full_qc_raw` | `cold` | `csr-h5ad` | 765.0 ms | 1.89x | 387.4 MB | amp=0.50x | PASS |
| `stats.full_mean_var_norm` | `warm` | `csr-h5ad` | 11.9 ms | 0.97x | 0.0 MB | — | PASS |
| `stats.grouped_clusters` | `warm` | `csr-h5ad` | 254.5 ms | 0.19x | 181.0 MB | — | PASS |
| `stats.grouped_markers_64` | `warm` | `csr-h5ad` | 97.0 ms | 0.99x | 2.4 MB | — | PASS |
| `stats.full_qc_raw` | `warm` | `csr-zarr` | 401.0 ms | 0.99x | 227.7 MB | — | PASS |
| `stats.full_qc_raw` | `cold` | `csr-zarr` | 851.6 ms | 2.11x | 381.2 MB | amp=0.50x | PASS |
| `stats.full_mean_var_norm` | `warm` | `csr-zarr` | 12.0 ms | 0.98x | 0.0 MB | — | PASS |
| `stats.grouped_clusters` | `warm` | `csr-zarr` | 251.6 ms | 0.19x | 178.0 MB | — | PASS |
| `stats.grouped_markers_64` | `warm` | `csr-zarr` | 96.7 ms | 0.99x | 0.0 MB | — | PASS |
| `stats.full_qc_raw` | `warm` | `csc-mem` | 434.4 ms | 1.07x | 227.7 MB | — | PASS |
| `stats.full_mean_var_norm` | `warm` | `csc-mem` | 4.83 ms | 0.39x | 0.0 MB | — | PASS |
| `stats.grouped_clusters` | `warm` | `csc-mem` | 1.305 s | 0.97x | 178.3 MB | — | PASS |
| `stats.grouped_markers_64` | `warm` | `csc-mem` | 54.5 ms | 0.56x | 0.0 MB | — | PASS |
| `stats.full_qc_raw` | `warm` | `csc-h5ad` | 433.3 ms | 1.07x | 227.7 MB | — | PASS |
| `stats.full_qc_raw` | `cold` | `csc-h5ad` | 795.7 ms | 1.97x | 389.5 MB | amp=0.50x | PASS |
| `stats.full_mean_var_norm` | `warm` | `csc-h5ad` | 4.74 ms | 0.39x | 0.0 MB | — | PASS |
| `stats.grouped_clusters` | `warm` | `csc-h5ad` | 233.4 ms | 0.17x | 180.4 MB | — | PASS |
| `stats.grouped_markers_64` | `warm` | `csc-h5ad` | 55.7 ms | 0.57x | 2.0 MB | — | PASS |
| `stats.full_qc_raw` | `warm` | `csc-zarr` | 437.7 ms | 1.08x | 227.7 MB | — | PASS |
| `stats.full_qc_raw` | `cold` | `csc-zarr` | 889.4 ms | 2.20x | 381.9 MB | amp=0.50x | PASS |
| `stats.full_mean_var_norm` | `warm` | `csc-zarr` | 4.89 ms | 0.40x | 0.0 MB | — | PASS |
| `stats.grouped_clusters` | `warm` | `csc-zarr` | 228.6 ms | 0.17x | 178.0 MB | — | PASS |
| `stats.grouped_markers_64` | `warm` | `csc-zarr` | 55.0 ms | 0.56x | 0.0 MB | — | PASS |

### 2.6 Diagnostic Operations (`diagnostic.*`, Shown & Never Ranked)

| Operation | Mode | System | Median Time | vs `csr-mem` | Peak Working RAM | Key Diagnostic / Guardrail | Verified |
|---|---:|---|---:|---:|---:|---|:---:|
| `diagnostic.random_1pct_rows` | `warm` | `csr-mem` | 3.73 ms | 1.00x | 0.0 MB | — | PASS |
| `diagnostic.all_features_blocks_256` | `warm` | `csr-mem` | 5.441 s | 1.00x | 0.0 MB | — | PASS |
| `diagnostic.random_1pct_rows` | `warm` | `cscm-h5ad` | 3.64 ms | 0.97x | 0.0 MB | — | PASS |
| `diagnostic.all_features_blocks_256` | `warm` | `cscm-h5ad` | 4.910 s | 0.90x | 0.0 MB | — | PASS |
| `diagnostic.all_features_blocks_256` | `cold` | `cscm-h5ad` | 5.050 s | 0.93x | 0.0 MB | amp=1.01x | PASS |
| `diagnostic.random_1pct_rows` | `warm` | `cscm-zarr` | 3.78 ms | 1.01x | 0.0 MB | — | PASS |
| `diagnostic.all_features_blocks_256` | `warm` | `cscm-zarr` | 4.938 s | 0.91x | 0.0 MB | — | PASS |
| `diagnostic.all_features_blocks_256` | `cold` | `cscm-zarr` | 5.066 s | 0.93x | 0.0 MB | amp=1.06x | PASS |
| `diagnostic.random_1pct_rows` | `warm` | `csr-gather` | 1.78 ms | 0.48x | 0.0 MB | — | PASS |
| `diagnostic.random_1pct_rows` | `warm` | `csr-h5ad` | 47.9 ms | 12.84x | 0.0 MB | — | PASS |
| `diagnostic.all_features_blocks_256` | `warm` | `csr-h5ad` | >=11.293 s | 2.08x | 151.5 MB | — | PASS |
| `diagnostic.all_features_blocks_256` | `cold` | `csr-h5ad` | >=11.252 s | 2.07x | 151.5 MB | amp=0.48x | PASS |
| `diagnostic.random_1pct_rows` | `warm` | `csr-zarr` | 158.5 ms | 42.48x | 74.6 MB | — | PASS |
| `diagnostic.all_features_blocks_256` | `warm` | `csr-zarr` | >=22.206 s | 4.08x | 227.7 MB | — | PASS |
| `diagnostic.all_features_blocks_256` | `cold` | `csr-zarr` | >=22.021 s | 4.05x | 225.9 MB | amp=0.50x | PASS |
| `diagnostic.random_1pct_rows` | `warm` | `csc-mem` | 58.1 ms | 15.56x | 0.0 MB | — | PASS |
| `diagnostic.all_features_blocks_256` | `warm` | `csc-mem` | 2.098 s | 0.39x | 0.0 MB | — | PASS |
| `diagnostic.random_1pct_rows` | `warm` | `csc-h5ad` | 201.7 ms | 54.06x | 152.0 MB | — | PASS |
| `diagnostic.all_features_blocks_256` | `warm` | `csc-h5ad` | 2.749 s | 0.51x | 0.0 MB | — | PASS |
| `diagnostic.all_features_blocks_256` | `cold` | `csc-h5ad` | 2.850 s | 0.52x | 0.0 MB | amp=0.48x | PASS |
| `diagnostic.random_1pct_rows` | `warm` | `csc-zarr` | 310.5 ms | 83.21x | 226.4 MB | — | PASS |
| `diagnostic.all_features_blocks_256` | `warm` | `csc-zarr` | 1.265 s | 0.23x | 0.0 MB | — | PASS |
| `diagnostic.all_features_blocks_256` | `cold` | `csc-zarr` | 1.314 s | 0.24x | 0.0 MB | amp=0.50x | PASS |
| `diagnostic.random_1pct_rows` | `warm` | `bpcells-cell` | 39.1 ms | 10.48x | 0.0 MB | — | PASS |
| `diagnostic.all_features_blocks_256` | `warm` | `bpcells-cell` | 8.842 s | 1.63x | 0.0 MB | — | PASS |
| `diagnostic.all_features_blocks_256` | `cold` | `bpcells-cell` | 8.857 s | 1.63x | 0.0 MB | amp=0.99x | PASS |
| `diagnostic.random_1pct_rows` | `warm` | `bpcells-feature` | 93.3 ms | 25.00x | 0.0 MB | — | PASS |
| `diagnostic.all_features_blocks_256` | `warm` | `bpcells-feature` | 3.130 s | 0.58x | 0.0 MB | — | PASS |
| `diagnostic.all_features_blocks_256` | `cold` | `bpcells-feature` | 3.180 s | 0.58x | 0.0 MB | amp=0.98x | PASS |
| `diagnostic.random_1pct_rows` | `warm` | `bpcells-cell-h5` | 328.7 ms | 88.08x | 0.0 MB | — | PASS |
| `diagnostic.all_features_blocks_256` | `warm` | `bpcells-cell-h5` | >=12.435 s | 2.29x | 0.0 MB | — | PASS |
| `diagnostic.all_features_blocks_256` | `cold` | `bpcells-cell-h5` | >=12.678 s | 2.33x | 0.0 MB | amp=0.90x | PASS |
| `diagnostic.random_1pct_rows` | `warm` | `bpcells-feature-h5` | 151.1 ms | 40.49x | 0.0 MB | — | PASS |
| `diagnostic.all_features_blocks_256` | `warm` | `bpcells-feature-h5` | 3.357 s | 0.62x | 2.8 MB | — | PASS |
| `diagnostic.all_features_blocks_256` | `cold` | `bpcells-feature-h5` | 3.488 s | 0.64x | 0.0 MB | amp=0.87x | PASS |

#### Provenance & Disclosure Notes
- `*` `csr-mem` on `transforms.control_subtract_spmm_64` executed as `non_native` (algebraic (X_norm @ W) - 1(mu_ctrl @ W) (naive X_norm - mu_ctrl densifies 7.62 GB))
- `*` `csr-mem` on `transforms.zscore_spmm_64` executed as `non_native` (algebraic X_norm @ (W/std_g) - 1((mu_g/std_g) @ W) (sc.pp.scale all features densifies 7.62 GB))
- `*` `csr-h5ad` on `transforms.control_subtract_spmm_64` executed as `non_native` (algebraic (X_norm @ W) - 1(mu_ctrl @ W) (naive X_norm - mu_ctrl densifies 7.62 GB))
- `*` `csr-h5ad` on `transforms.zscore_spmm_64` executed as `non_native` (algebraic X_norm @ (W/std_g) - 1((mu_g/std_g) @ W) (sc.pp.scale all features densifies 7.62 GB))
- `*` `csr-zarr` on `transforms.control_subtract_spmm_64` executed as `non_native` (algebraic (X_norm @ W) - 1(mu_ctrl @ W) (naive X_norm - mu_ctrl densifies 7.62 GB))
- `*` `csr-zarr` on `transforms.zscore_spmm_64` executed as `non_native` (algebraic X_norm @ (W/std_g) - 1((mu_g/std_g) @ W) (sc.pp.scale all features densifies 7.62 GB))
- `*` `csc-mem` on `curation.concat_8_shards_union` executed as `non_native` (streaming CSC union column merge (concat_on_disk lacks CSC) + mem + fsync)
- `*` `csc-mem` on `transforms.control_subtract_spmm_64` executed as `non_native` (algebraic (X_norm @ W) - 1(mu_ctrl @ W) (naive X_norm - mu_ctrl densifies 7.62 GB))
- `*` `csc-mem` on `transforms.zscore_spmm_64` executed as `non_native` (algebraic X_norm @ (W/std_g) - 1((mu_g/std_g) @ W) (sc.pp.scale all features densifies 7.62 GB))
- `*` `csc-h5ad` on `curation.concat_8_shards_union` executed as `non_native` (streaming CSC union column merge (concat_on_disk lacks CSC) + h5ad + fsync)
- `*` `csc-h5ad` on `transforms.control_subtract_spmm_64` executed as `non_native` (algebraic (X_norm @ W) - 1(mu_ctrl @ W) (naive X_norm - mu_ctrl densifies 7.62 GB))
- `*` `csc-h5ad` on `transforms.zscore_spmm_64` executed as `non_native` (algebraic X_norm @ (W/std_g) - 1((mu_g/std_g) @ W) (sc.pp.scale all features densifies 7.62 GB))
- `*` `csc-zarr` on `curation.concat_8_shards_union` executed as `non_native` (streaming CSC union column merge (concat_on_disk lacks CSC) + zarr + fsync)
- `*` `csc-zarr` on `transforms.control_subtract_spmm_64` executed as `non_native` (algebraic (X_norm @ W) - 1(mu_ctrl @ W) (naive X_norm - mu_ctrl densifies 7.62 GB))
- `*` `csc-zarr` on `transforms.zscore_spmm_64` executed as `non_native` (algebraic X_norm @ (W/std_g) - 1((mu_g/std_g) @ W) (sc.pp.scale all features densifies 7.62 GB))
- `*` `bpcells-cell` on `curation.concat_8_shards_union` executed as `non_native` (native:lazy_rbind_remap + cbind_shards + write_matrix_dir)
- `*` `bpcells-cell` on `linalg.pca_hvg_50` executed as `non_native` (generic-R:gram(tcrossprod) + scipy.linalg.eigh + t(N) %*% V)
- `*` `bpcells-cell` on `transforms.tfidf_pca_50` executed as `non_native` (generic-R:gram(tcrossprod) + scipy.linalg.eigh + t(TFIDF) %*% V)
- `*` `bpcells-cell` on `de.wilcoxon_cluster_vs_rest` executed as `non_native` (generic-R:ranks(gene_blocks))
- `*` `bpcells-feature` on `curation.concat_8_shards_union` executed as `non_native` (generic-R:cbind_shards + transpose_storage_order(write_matrix_dir))
- `*` `bpcells-feature` on `linalg.pca_hvg_50` executed as `non_native` (generic-R:gram(tcrossprod) + scipy.linalg.eigh + t(N) %*% V)
- `*` `bpcells-feature` on `transforms.tfidf_pca_50` executed as `non_native` (generic-R:gram(tcrossprod) + scipy.linalg.eigh + t(TFIDF) %*% V)
- `*` `bpcells-feature` on `de.wilcoxon_cluster_vs_rest` executed as `non_native` (generic-R:ranks(gene_blocks))
- `*` `bpcells-cell-h5` on `curation.concat_8_shards_union` executed as `non_native` (native:lazy_rbind_remap + cbind_shards + write_matrix_hdf5)
- `*` `bpcells-cell-h5` on `linalg.pca_hvg_50` executed as `non_native` (generic-R:gram(tcrossprod) + scipy.linalg.eigh + t(N) %*% V)
- `*` `bpcells-cell-h5` on `transforms.tfidf_pca_50` executed as `non_native` (generic-R:gram(tcrossprod) + scipy.linalg.eigh + t(TFIDF) %*% V)
- `*` `bpcells-cell-h5` on `de.wilcoxon_cluster_vs_rest` executed as `non_native` (generic-R:ranks(gene_blocks))
- `*` `bpcells-feature-h5` on `curation.concat_8_shards_union` executed as `non_native` (generic-R:cbind_shards + transpose_storage_order + write_matrix_hdf5)
- `*` `bpcells-feature-h5` on `linalg.pca_hvg_50` executed as `non_native` (generic-R:gram(tcrossprod) + scipy.linalg.eigh + t(N) %*% V)
- `*` `bpcells-feature-h5` on `transforms.tfidf_pca_50` executed as `non_native` (generic-R:gram(tcrossprod) + scipy.linalg.eigh + t(TFIDF) %*% V)
- `*` `bpcells-feature-h5` on `de.wilcoxon_cluster_vs_rest` executed as `non_native` (generic-R:ranks(gene_blocks))

---

## Dataset: `gwps_quick_sorted` (`100,000 x 8,248`, `nnz = 315,891,049`, modality = `screen`)

### 2.1 Compression Floor & Storage Footprint (`storage.footprint_and_open`)

- **Cover (1973) Lossless Combinatorial Two-Part Bounds (`bits/nnz`):** `1D-Col = 3.827` (`Shannon = 3.829`), `Sparsity-Unif = 3.723`, `Cluster-DP = 3.740`, **`Stratified-Best = 3.723`**
- **Generative NB Two-Part Code-Length Floor (`bits/nnz`):** `level_0_global = 4.888`, `level_1_per_feature = 3.822`, **`level_2_feature_plus_depth = 3.588`**

| System / Container | Raw `bits/nnz` | Both States `bits/nnz` | Ratio vs `level_2` Floor | Open RAM Growth | Open Latency (Warm) | Ingest Time (`storage.ingest_chunks`) |
|---|---:|---:|---:|---:|---:|---:|
| `csr-mem` | 64.01 | 128.02 | 17.84x | 4833.1 MB | 1.527 s | 8.643 s |
| `cscm-h5ad` | 4.62 | 4.62 | 1.29x | 168.1 MB | 192.6 ms | 2.548 s |
| `cscm-zarr` | 4.50 | 4.50 | 1.26x | 261.8 MB | 171.8 ms | 2.906 s |
| `csr-gather` | 64.01 | 128.02 | 17.84x | 4822.3 MB | 1.494 s | 8.663 s |
| `csr-h5ad` | 64.18 | 128.36 | 17.89x | 4823.4 MB | 2.252 s | 9.400 s |
| `csr-zarr` | 64.02 | 128.04 | 17.84x | 5077.2 MB | 5.368 s | 10.374 s |
| `csc-mem` | 64.00 | 128.00 | 17.84x | 4820.1 MB | 1.518 s | 39.648 s |
| `csc-h5ad` | 64.17 | 128.34 | 17.89x | 4820.1 MB | 2.277 s | 40.304 s |
| `csc-zarr` | 64.01 | 128.02 | 17.84x | 4883.4 MB | 5.396 s | 41.360 s |
| `bpcells-cell` | 12.43 | 12.43 | 3.47x | 1.5 MB | 22.9 ms | 8.868 s |
| `bpcells-feature` | 8.45 | 8.45 | 2.35x | 1.5 MB | 22.9 ms | 21.775 s |
| `bpcells-cell-h5` | 12.55 | 12.55 | 3.50x | 1.5 MB | 25.4 ms | 5.050 s |
| `bpcells-feature-h5` | 8.52 | 8.52 | 2.38x | 1.5 MB | 24.7 ms | 24.626 s |

### 2.2 Tier A — Decisive CPU/Disk Operations (`batch.*`, `subset.*`, `storage.*`)

| Operation | Mode | System | Median Time | vs `csr-mem` | Peak Working RAM | Key Diagnostic / Guardrail | Verified |
|---|---:|---|---:|---:|---:|---|:---:|
| `storage.ingest_chunks` | `warm` | `csr-mem` | 8.643 s | 1.00x | 5063.1 MB | — | PASS |
| `storage.footprint_and_open` | `warm` | `csr-mem` | 1.527 s | 1.00x | 0.0 MB | — | PASS |
| `batch.perturbation_sets` | `warm` | `csr-mem` | 5.514 s | 1.00x | 25.0 MB | producer=5.362 s | PASS |
| `subset.sample_block` | `warm` | `csr-mem` | 20.9 ms | 1.00x | 0.0 MB | — | PASS |
| `subset.cluster_raw` | `warm` | `csr-mem` | 34.9 ms | 1.00x | 0.0 MB | — | PASS |
| `subset.cluster_norm_hvg` | `warm` | `csr-mem` | 89.5 ms | 1.00x | 81.6 MB | — | PASS |
| `subset.perturbation_raw` | `warm` | `csr-mem` | 3.60 ms | 1.00x | 0.0 MB | — | PASS |
| `subset.perturbation_norm_hvg` | `warm` | `csr-mem` | 5.64 ms | 1.00x | 0.0 MB | — | PASS |
| `subset.all_perturbations_sweep` | `warm` | `csr-mem` * | >=27.938 s | 1.00x | 0.0 MB | — | PASS |
| `storage.ingest_chunks` | `warm` | `cscm-h5ad` | 2.548 s | 0.29x | 4811.9 MB | — | PASS |
| `storage.footprint_and_open` | `warm` | `cscm-h5ad` | 192.6 ms | 0.13x | 0.0 MB | — | PASS |
| `storage.footprint_and_open` | `cold` | `cscm-h5ad` | 387.7 ms | 0.25x | 0.0 MB | amp=1.00x | PASS |
| `batch.perturbation_sets` | `warm` | `cscm-h5ad` | 2.737 s | 0.50x | 1.3 MB | producer=2.642 s | PASS |
| `subset.sample_block` | `warm` | `cscm-h5ad` | 11.6 ms | 0.56x | 0.0 MB | — | PASS |
| `subset.sample_block` | `cold` | `cscm-h5ad` | 271.8 ms | 13.01x | 0.0 MB | amp=0.47x | PASS |
| `subset.cluster_raw` | `warm` | `cscm-h5ad` | 20.1 ms | 0.58x | 0.0 MB | — | PASS |
| `subset.cluster_raw` | `cold` | `cscm-h5ad` | 333.7 ms | 9.57x | 0.0 MB | amp=0.54x | PASS |
| `subset.cluster_norm_hvg` | `warm` | `cscm-h5ad` | 22.8 ms | 0.25x | 0.0 MB | — | PASS |
| `subset.cluster_norm_hvg` | `cold` | `cscm-h5ad` | 342.6 ms | 3.83x | 0.0 MB | amp=0.54x | PASS |
| `subset.perturbation_raw` | `warm` | `cscm-h5ad` | 4.09 ms | 1.14x | 0.0 MB | — | PASS |
| `subset.perturbation_raw` | `cold` | `cscm-h5ad` | 12.9 ms | 3.60x | 0.0 MB | amp=0.01x | PASS |
| `subset.perturbation_norm_hvg` | `warm` | `cscm-h5ad` | 4.87 ms | 0.86x | 0.0 MB | — | PASS |
| `subset.perturbation_norm_hvg` | `cold` | `cscm-h5ad` | 15.5 ms | 2.75x | 0.0 MB | amp=0.01x | PASS |
| `subset.all_perturbations_sweep` | `warm` | `cscm-h5ad` | >=31.681 s | 1.13x | 0.0 MB | — | PASS |
| `storage.ingest_chunks` | `warm` | `cscm-zarr` | 2.906 s | 0.34x | 4814.1 MB | — | PASS |
| `storage.footprint_and_open` | `warm` | `cscm-zarr` | 171.8 ms | 0.11x | 0.0 MB | — | PASS |
| `storage.footprint_and_open` | `cold` | `cscm-zarr` | 369.8 ms | 0.24x | 0.0 MB | amp=1.01x | PASS |
| `batch.perturbation_sets` | `warm` | `cscm-zarr` | 2.723 s | 0.49x | 4.2 MB | producer=2.595 s | PASS |
| `subset.sample_block` | `warm` | `cscm-zarr` | 14.6 ms | 0.70x | 0.0 MB | — | PASS |
| `subset.sample_block` | `cold` | `cscm-zarr` | 1.482 s | 70.94x | 0.0 MB | amp=0.99x | PASS |
| `subset.cluster_raw` | `warm` | `cscm-zarr` | 20.1 ms | 0.58x | 0.0 MB | — | PASS |
| `subset.cluster_raw` | `cold` | `cscm-zarr` | 1.519 s | 43.56x | 0.0 MB | amp=0.99x | PASS |
| `subset.cluster_norm_hvg` | `warm` | `cscm-zarr` | 23.1 ms | 0.26x | 0.0 MB | — | PASS |
| `subset.cluster_norm_hvg` | `cold` | `cscm-zarr` | 1.484 s | 16.59x | 0.0 MB | amp=1.00x | PASS |
| `subset.perturbation_raw` | `warm` | `cscm-zarr` | 3.97 ms | 1.10x | 0.0 MB | — | PASS |
| `subset.perturbation_raw` | `cold` | `cscm-zarr` | 31.6 ms | 8.79x | 0.0 MB | amp=0.05x | PASS |
| `subset.perturbation_norm_hvg` | `warm` | `cscm-zarr` | 4.72 ms | 0.84x | 0.0 MB | — | PASS |
| `subset.perturbation_norm_hvg` | `cold` | `cscm-zarr` | 31.0 ms | 5.50x | 0.0 MB | amp=0.06x | PASS |
| `subset.all_perturbations_sweep` | `warm` | `cscm-zarr` | >=31.660 s | 1.13x | 0.0 MB | — | PASS |
| `storage.ingest_chunks` | `warm` | `csr-gather` | 8.663 s | 1.00x | 5063.2 MB | — | PASS |
| `storage.footprint_and_open` | `warm` | `csr-gather` | 1.494 s | 0.98x | 0.0 MB | — | PASS |
| `batch.perturbation_sets` | `warm` | `csr-gather` | 1.244 s | 0.23x | 4.5 MB | producer=881.3 ms | PASS |
| `subset.sample_block` | `warm` | `csr-gather` | 3.74 ms | 0.18x | 0.0 MB | — | PASS |
| `subset.cluster_raw` | `warm` | `csr-gather` | 5.43 ms | 0.16x | 0.0 MB | — | PASS |
| `subset.cluster_norm_hvg` | `warm` | `csr-gather` | 5.35 ms | 0.06x | 0.0 MB | — | PASS |
| `subset.perturbation_raw` | `warm` | `csr-gather` | 1.70 ms | 0.47x | 0.0 MB | — | PASS |
| `subset.perturbation_norm_hvg` | `warm` | `csr-gather` | 1.92 ms | 0.34x | 0.0 MB | — | PASS |
| `subset.all_perturbations_sweep` | `warm` | `csr-gather` | 2.821 s | 0.10x | 0.1 MB | — | PASS |
| `storage.ingest_chunks` | `warm` | `csr-h5ad` | 9.400 s | 1.09x | 5063.3 MB | — | PASS |
| `storage.footprint_and_open` | `warm` | `csr-h5ad` | 2.252 s | 1.47x | 0.0 MB | — | PASS |
| `storage.footprint_and_open` | `cold` | `csr-h5ad` | 7.179 s | 4.70x | 0.0 MB | amp=1.00x | PASS |
| `batch.perturbation_sets` | `warm` | `csr-h5ad` | >=514.901 s | 93.38x | 2439.0 MB | — | PASS |
| `subset.sample_block` | `warm` | `csr-h5ad` | 198.4 ms | 9.50x | 27.8 MB | — | PASS |
| `subset.sample_block` | `cold` | `csr-h5ad` | 1.501 s | 71.86x | 0.0 MB | amp=0.15x | PASS |
| `subset.cluster_raw` | `warm` | `csr-h5ad` | 1.179 s | 33.83x | 91.4 MB | — | PASS |
| `subset.cluster_raw` | `cold` | `csr-h5ad` | 1.962 s | 56.28x | 42.4 MB | amp=0.23x | PASS |
| `subset.cluster_norm_hvg` | `warm` | `csr-h5ad` | 2.331 s | 26.05x | 2396.4 MB | — | PASS |
| `subset.cluster_norm_hvg` | `cold` | `csr-h5ad` | 3.573 s | 39.93x | 2433.0 MB | amp=0.50x | PASS |
| `subset.perturbation_raw` | `warm` | `csr-h5ad` | 12.3 ms | 3.42x | 0.0 MB | — | PASS |
| `subset.perturbation_raw` | `cold` | `csr-h5ad` | 15.6 ms | 4.34x | 0.0 MB | amp=0.00x | PASS |
| `subset.perturbation_norm_hvg` | `warm` | `csr-h5ad` | 2.251 s | 399.43x | 2409.5 MB | — | PASS |
| `subset.perturbation_norm_hvg` | `cold` | `csr-h5ad` | 3.478 s | 617.02x | 2409.5 MB | amp=0.50x | PASS |
| `subset.all_perturbations_sweep` | `warm` | `csr-h5ad` * | >=9758.600 s | 349.29x | 2409.6 MB | — | PASS |
| `storage.ingest_chunks` | `warm` | `csr-zarr` | 10.374 s | 1.20x | 5063.0 MB | — | PASS |
| `storage.footprint_and_open` | `warm` | `csr-zarr` | 5.368 s | 3.52x | 0.0 MB | — | PASS |
| `storage.footprint_and_open` | `cold` | `csr-zarr` | 9.824 s | 6.43x | 0.0 MB | amp=1.00x | PASS |
| `batch.perturbation_sets` | `warm` | `csr-zarr` | >=34.288 s | 6.22x | 141.3 MB | — | PASS |
| `subset.sample_block` | `warm` | `csr-zarr` | 608.3 ms | 29.12x | 619.3 MB | — | PASS |
| `subset.sample_block` | `cold` | `csr-zarr` | 3.540 s | 169.49x | 14.9 MB | amp=0.47x | PASS |
| `subset.cluster_raw` | `warm` | `csr-zarr` | 833.1 ms | 23.89x | 258.5 MB | — | PASS |
| `subset.cluster_raw` | `cold` | `csr-zarr` | 3.985 s | 114.31x | 61.6 MB | amp=0.49x | PASS |
| `subset.cluster_norm_hvg` | `warm` | `csr-zarr` | 2.431 s | 27.17x | 389.5 MB | — | PASS |
| `subset.cluster_norm_hvg` | `cold` | `csr-zarr` | 4.051 s | 45.28x | 276.4 MB | amp=0.49x | PASS |
| `subset.perturbation_raw` | `warm` | `csr-zarr` | 21.6 ms | 6.00x | 0.0 MB | — | PASS |
| `subset.perturbation_raw` | `cold` | `csr-zarr` | 25.7 ms | 7.15x | 0.0 MB | amp=0.00x | PASS |
| `subset.perturbation_norm_hvg` | `warm` | `csr-zarr` | 24.3 ms | 4.31x | 0.0 MB | — | PASS |
| `subset.perturbation_norm_hvg` | `cold` | `csr-zarr` | 27.0 ms | 4.79x | 0.0 MB | amp=0.00x | PASS |
| `subset.all_perturbations_sweep` | `warm` | `csr-zarr` * | >=97.952 s | 3.51x | 0.0 MB | — | PASS |
| `storage.ingest_chunks` | `warm` | `csc-mem` | 39.648 s | 4.59x | 6302.0 MB | — | PASS |
| `storage.footprint_and_open` | `warm` | `csc-mem` | 1.518 s | 0.99x | 0.0 MB | — | PASS |
| `batch.perturbation_sets` | `warm` | `csc-mem` | >=265.973 s | 48.24x | 0.0 MB | — | PASS |
| `subset.sample_block` | `warm` | `csc-mem` | 871.6 ms | 41.72x | 0.0 MB | — | PASS |
| `subset.cluster_raw` | `warm` | `csc-mem` | 940.0 ms | 26.96x | 62.0 MB | — | PASS |
| `subset.cluster_norm_hvg` | `warm` | `csc-mem` | 837.4 ms | 9.36x | 54.5 MB | — | PASS |
| `subset.perturbation_raw` | `warm` | `csc-mem` | 568.4 ms | 158.00x | 0.0 MB | — | PASS |
| `subset.perturbation_norm_hvg` | `warm` | `csc-mem` | 512.9 ms | 91.00x | 0.0 MB | — | PASS |
| `subset.all_perturbations_sweep` | `warm` | `csc-mem` * | >=4950.137 s | 177.18x | 0.0 MB | — | PASS |
| `storage.ingest_chunks` | `warm` | `csc-h5ad` | 40.304 s | 4.66x | 6302.0 MB | — | PASS |
| `storage.footprint_and_open` | `warm` | `csc-h5ad` | 2.277 s | 1.49x | 0.0 MB | — | PASS |
| `storage.footprint_and_open` | `cold` | `csc-h5ad` | 7.180 s | 4.70x | 0.0 MB | amp=1.00x | PASS |
| `batch.perturbation_sets` | `warm` | `csc-h5ad` | >=663.096 s | 120.26x | 3008.0 MB | — | PASS |
| `subset.sample_block` | `warm` | `csc-h5ad` | 1.885 s | 90.26x | 2364.9 MB | — | PASS |
| `subset.sample_block` | `cold` | `csc-h5ad` | 4.343 s | 207.90x | 2364.9 MB | amp=0.50x | PASS |
| `subset.cluster_raw` | `warm` | `csc-h5ad` | 1.953 s | 56.02x | 2409.8 MB | — | PASS |
| `subset.cluster_raw` | `cold` | `csc-h5ad` | 4.413 s | 126.57x | 2317.1 MB | amp=0.50x | PASS |
| `subset.cluster_norm_hvg` | `warm` | `csc-h5ad` | 2.635 s | 29.45x | 2998.4 MB | — | PASS |
| `subset.cluster_norm_hvg` | `cold` | `csc-h5ad` | 3.884 s | 43.41x | 2986.8 MB | amp=0.50x | PASS |
| `subset.perturbation_raw` | `warm` | `csc-h5ad` | 2.811 s | 781.37x | 2407.7 MB | — | PASS |
| `subset.perturbation_raw` | `cold` | `csc-h5ad` | 4.041 s | 1123.25x | 2407.7 MB | amp=0.50x | PASS |
| `subset.perturbation_norm_hvg` | `warm` | `csc-h5ad` | 2.548 s | 452.00x | 3009.8 MB | — | PASS |
| `subset.perturbation_norm_hvg` | `cold` | `csc-h5ad` | 3.780 s | 670.64x | 3009.8 MB | amp=0.50x | PASS |
| `subset.all_perturbations_sweep` | `warm` | `csc-h5ad` * | >=12682.814 s | 453.96x | 3009.9 MB | — | PASS |
| `storage.ingest_chunks` | `warm` | `csc-zarr` | 41.360 s | 4.79x | 6292.3 MB | — | PASS |
| `storage.footprint_and_open` | `warm` | `csc-zarr` | 5.396 s | 3.53x | 0.0 MB | — | PASS |
| `storage.footprint_and_open` | `cold` | `csc-zarr` | 9.813 s | 6.43x | 0.0 MB | amp=1.00x | PASS |
| `batch.perturbation_sets` | `warm` | `csc-zarr` | >=1743.606 s | 316.21x | 3390.5 MB | — | PASS |
| `subset.sample_block` | `warm` | `csc-zarr` | 3.774 s | 180.65x | 3318.1 MB | — | PASS |
| `subset.sample_block` | `cold` | `csc-zarr` | 5.990 s | 286.75x | 3316.1 MB | amp=0.50x | PASS |
| `subset.cluster_raw` | `warm` | `csc-zarr` | 3.832 s | 109.91x | 3298.3 MB | — | PASS |
| `subset.cluster_raw` | `cold` | `csc-zarr` | 6.072 s | 174.16x | 3267.4 MB | amp=0.50x | PASS |
| `subset.cluster_norm_hvg` | `warm` | `csc-zarr` | 4.849 s | 54.19x | 3346.4 MB | — | PASS |
| `subset.cluster_norm_hvg` | `cold` | `csc-zarr` | 5.951 s | 66.51x | 3337.7 MB | amp=0.50x | PASS |
| `subset.perturbation_raw` | `warm` | `csc-zarr` | 4.607 s | 1280.38x | 3358.9 MB | — | PASS |
| `subset.perturbation_raw` | `cold` | `csc-zarr` | 5.702 s | 1584.89x | 3358.1 MB | amp=0.50x | PASS |
| `subset.perturbation_norm_hvg` | `warm` | `csc-zarr` | 4.525 s | 802.85x | 3362.7 MB | — | PASS |
| `subset.perturbation_norm_hvg` | `cold` | `csc-zarr` | 5.645 s | 1001.62x | 3360.7 MB | amp=0.50x | PASS |
| `subset.all_perturbations_sweep` | `warm` | `csc-zarr` * | >=33825.436 s | 1210.72x | 3363.0 MB | — | PASS |
| `storage.ingest_chunks` | `warm` | `bpcells-cell` | 8.868 s | 1.03x | 7230.2 MB | — | PASS |
| `storage.footprint_and_open` | `warm` | `bpcells-cell` | 22.9 ms | 0.01x | 0.0 MB | — | PASS |
| `storage.footprint_and_open` | `cold` | `bpcells-cell` | 32.6 ms | 0.02x | 0.0 MB | amp=0.11x | PASS |
| `batch.perturbation_sets` | `warm` | `bpcells-cell` | >=10.337 s | 1.87x | 57.8 MB | — | PASS |
| `subset.sample_block` | `warm` | `bpcells-cell` | 1.435 s | 68.67x | 208.0 MB | — | PASS |
| `subset.sample_block` | `cold` | `bpcells-cell` | 1.474 s | 70.57x | 225.1 MB | amp=0.44x | PASS |
| `subset.cluster_raw` | `warm` | `bpcells-cell` | 1.928 s | 55.30x | 461.4 MB | — | PASS |
| `subset.cluster_raw` | `cold` | `bpcells-cell` | 2.510 s | 72.00x | 417.3 MB | amp=0.74x | PASS |
| `subset.cluster_norm_hvg` | `warm` | `bpcells-cell` | 522.0 ms | 5.83x | 134.1 MB | — | PASS |
| `subset.cluster_norm_hvg` | `cold` | `bpcells-cell` | 1.273 s | 14.23x | 117.2 MB | amp=0.74x | PASS |
| `subset.perturbation_raw` | `warm` | `bpcells-cell` | 17.7 ms | 4.93x | 0.0 MB | — | PASS |
| `subset.perturbation_raw` | `cold` | `bpcells-cell` | 22.4 ms | 6.23x | 0.0 MB | amp=0.00x | PASS |
| `subset.perturbation_norm_hvg` | `warm` | `bpcells-cell` | 13.0 ms | 2.31x | 0.0 MB | — | PASS |
| `subset.perturbation_norm_hvg` | `cold` | `bpcells-cell` | 19.0 ms | 3.36x | 0.0 MB | amp=0.00x | PASS |
| `subset.all_perturbations_sweep` | `warm` | `bpcells-cell` | >=41.455 s | 1.48x | 6.2 MB | — | PASS |
| `storage.ingest_chunks` | `warm` | `bpcells-feature` | 21.775 s | 2.52x | 0.0 MB | — | PASS |
| `storage.footprint_and_open` | `warm` | `bpcells-feature` | 22.9 ms | 0.01x | 0.0 MB | — | PASS |
| `storage.footprint_and_open` | `cold` | `bpcells-feature` | 33.2 ms | 0.02x | 0.0 MB | amp=0.16x | PASS |
| `batch.perturbation_sets` | `warm` | `bpcells-feature` | >=149.964 s | 27.20x | 30.3 MB | — | PASS |
| `subset.sample_block` | `warm` | `bpcells-feature` | 1.785 s | 85.46x | 237.8 MB | — | PASS |
| `subset.sample_block` | `cold` | `bpcells-feature` | 1.537 s | 73.57x | 221.5 MB | amp=1.00x | PASS |
| `subset.cluster_raw` | `warm` | `bpcells-feature` | 2.057 s | 59.01x | 420.3 MB | — | PASS |
| `subset.cluster_raw` | `cold` | `bpcells-feature` | 2.300 s | 65.98x | 415.3 MB | amp=1.00x | PASS |
| `subset.cluster_norm_hvg` | `warm` | `bpcells-feature` | 494.3 ms | 5.52x | 132.4 MB | — | PASS |
| `subset.cluster_norm_hvg` | `cold` | `bpcells-feature` | 977.4 ms | 10.92x | 117.2 MB | amp=0.75x | PASS |
| `subset.perturbation_raw` | `warm` | `bpcells-feature` | 982.2 ms | 272.99x | 0.0 MB | — | PASS |
| `subset.perturbation_raw` | `cold` | `bpcells-feature` | 991.6 ms | 275.60x | 0.0 MB | amp=1.00x | PASS |
| `subset.perturbation_norm_hvg` | `warm` | `bpcells-feature` | 267.5 ms | 47.45x | 0.0 MB | — | PASS |
| `subset.perturbation_norm_hvg` | `cold` | `bpcells-feature` | 675.2 ms | 119.80x | 0.0 MB | amp=0.75x | PASS |
| `subset.all_perturbations_sweep` | `warm` | `bpcells-feature` | >=2615.276 s | 93.61x | 4.4 MB | — | PASS |
| `storage.ingest_chunks` | `warm` | `bpcells-cell-h5` | 5.050 s | 0.58x | 0.0 MB | — | PASS |
| `storage.footprint_and_open` | `warm` | `bpcells-cell-h5` | 25.4 ms | 0.02x | 0.0 MB | — | PASS |
| `storage.footprint_and_open` | `cold` | `bpcells-cell-h5` | 50.9 ms | 0.03x | 0.0 MB | amp=0.11x | PASS |
| `batch.perturbation_sets` | `warm` | `bpcells-cell-h5` | >=33.159 s | 6.01x | 48.4 MB | — | PASS |
| `subset.sample_block` | `warm` | `bpcells-cell-h5` | 2.690 s | 128.78x | 224.0 MB | — | PASS |
| `subset.sample_block` | `cold` | `bpcells-cell-h5` | 3.214 s | 153.84x | 223.5 MB | amp=0.85x | PASS |
| `subset.cluster_raw` | `warm` | `bpcells-cell-h5` | 2.833 s | 81.27x | 420.9 MB | — | PASS |
| `subset.cluster_raw` | `cold` | `bpcells-cell-h5` | 4.710 s | 135.09x | 385.0 MB | amp=0.94x | PASS |
| `subset.cluster_norm_hvg` | `warm` | `bpcells-cell-h5` | 1.479 s | 16.53x | 112.4 MB | — | PASS |
| `subset.cluster_norm_hvg` | `cold` | `bpcells-cell-h5` | 3.620 s | 40.46x | 117.2 MB | amp=0.94x | PASS |
| `subset.perturbation_raw` | `warm` | `bpcells-cell-h5` | 21.3 ms | 5.91x | 0.0 MB | — | PASS |
| `subset.perturbation_raw` | `cold` | `bpcells-cell-h5` | 33.7 ms | 9.38x | 0.0 MB | amp=0.01x | PASS |
| `subset.perturbation_norm_hvg` | `warm` | `bpcells-cell-h5` | 16.3 ms | 2.89x | 0.0 MB | — | PASS |
| `subset.perturbation_norm_hvg` | `cold` | `bpcells-cell-h5` | 29.0 ms | 5.15x | 0.0 MB | amp=0.01x | PASS |
| `subset.all_perturbations_sweep` | `warm` | `bpcells-cell-h5` | >=63.985 s | 2.29x | 7.1 MB | — | PASS |
| `storage.ingest_chunks` | `warm` | `bpcells-feature-h5` | 24.626 s | 2.85x | 0.0 MB | — | PASS |
| `storage.footprint_and_open` | `warm` | `bpcells-feature-h5` | 24.7 ms | 0.02x | 0.0 MB | — | PASS |
| `storage.footprint_and_open` | `cold` | `bpcells-feature-h5` | 54.5 ms | 0.04x | 0.0 MB | amp=0.17x | PASS |
| `batch.perturbation_sets` | `warm` | `bpcells-feature-h5` | >=507.936 s | 92.12x | 50.6 MB | — | PASS |
| `subset.sample_block` | `warm` | `bpcells-feature-h5` | 2.307 s | 110.45x | 219.4 MB | — | PASS |
| `subset.sample_block` | `cold` | `bpcells-feature-h5` | 3.310 s | 158.44x | 224.7 MB | amp=1.00x | PASS |
| `subset.cluster_raw` | `warm` | `bpcells-feature-h5` | 2.532 s | 72.62x | 450.9 MB | — | PASS |
| `subset.cluster_raw` | `cold` | `bpcells-feature-h5` | 4.200 s | 120.45x | 417.3 MB | amp=1.00x | PASS |
| `subset.cluster_norm_hvg` | `warm` | `bpcells-feature-h5` | 992.3 ms | 11.09x | 130.6 MB | — | PASS |
| `subset.cluster_norm_hvg` | `cold` | `bpcells-feature-h5` | 2.517 s | 28.13x | 117.2 MB | amp=0.91x | PASS |
| `subset.perturbation_raw` | `warm` | `bpcells-feature-h5` | 1.434 s | 398.64x | 0.0 MB | — | PASS |
| `subset.perturbation_raw` | `cold` | `bpcells-feature-h5` | 2.832 s | 787.01x | 0.0 MB | amp=1.00x | PASS |
| `subset.perturbation_norm_hvg` | `warm` | `bpcells-feature-h5` | 748.7 ms | 132.84x | 0.0 MB | — | PASS |
| `subset.perturbation_norm_hvg` | `cold` | `bpcells-feature-h5` | 2.171 s | 385.19x | 0.0 MB | amp=0.91x | PASS |
| `subset.all_perturbations_sweep` | `warm` | `bpcells-feature-h5` | >=7682.733 s | 274.99x | 0.0 MB | — | PASS |

### 2.4 Tier B — Tie-Breakers (`curation.*`, `stats.*`, `linalg.*`, `transforms.*`, `de.*`)

| Operation | Mode | System | Median Time | vs `csr-mem` | Peak Working RAM | Key Diagnostic / Guardrail | Verified |
|---|---:|---|---:|---:|---:|---|:---:|
| `stats.subset_cluster_norm` | `warm` | `csr-mem` | 1.561 s | 1.00x | 121.3 MB | — | PASS |
| `stats.grouped_all_perturbations` | `warm` | `csr-mem` | 5.979 s | 1.00x | 3080.5 MB | — | PASS |
| `linalg.spmm_left_subset_cluster` | `warm` | `csr-mem` | 286.3 ms | 1.00x | 73.6 MB | — | PASS |
| `transforms.control_subtract_pert_means` | `warm` | `csr-mem` | >=10.000 s | 1.00x | 10844.1 MB | — | — |
| `de.wilcoxon_cluster_vs_rest` | `warm` | `csr-mem` | 3.438 s | 1.00x | 1038.5 MB | — | PASS |
| `de.wilcoxon_pert_vs_control` | `warm` | `csr-mem` | 26.274 s | 1.00x | 4312.0 MB | — | PASS |
| `de.wilcoxon_pert_vs_rest` | `warm` | `csr-mem` | 26.074 s | 1.00x | 6071.1 MB | — | PASS |
| `stats.subset_cluster_norm` | `warm` | `cscm-h5ad` | 9.40 ms | 0.01x | 2.6 MB | — | PASS |
| `stats.grouped_all_perturbations` | `warm` | `cscm-h5ad` | 2.762 s | 0.46x | 1862.7 MB | — | PASS |
| `linalg.spmm_left_subset_cluster` | `warm` | `cscm-h5ad` | 11.6 ms | 0.04x | 0.0 MB | — | PASS |
| `transforms.control_subtract_pert_means` | `warm` | `cscm-h5ad` | >=10.000 s | 1.00x | 8435.4 MB | — | — |
| `de.wilcoxon_cluster_vs_rest` | `warm` | `cscm-h5ad` | 1.735 s | 0.50x | 1094.6 MB | — | PASS |
| `de.wilcoxon_pert_vs_control` | `warm` | `cscm-h5ad` | 2.041 s | 0.08x | 1098.6 MB | — | PASS |
| `de.wilcoxon_pert_vs_rest` | `warm` | `cscm-h5ad` | 1.807 s | 0.07x | 1061.6 MB | — | PASS |
| `stats.subset_cluster_norm` | `warm` | `cscm-zarr` | 9.44 ms | 0.01x | 0.0 MB | — | PASS |
| `stats.grouped_all_perturbations` | `warm` | `cscm-zarr` | 2.761 s | 0.46x | 1861.9 MB | — | PASS |
| `linalg.spmm_left_subset_cluster` | `warm` | `cscm-zarr` | 12.0 ms | 0.04x | 0.0 MB | — | PASS |
| `transforms.control_subtract_pert_means` | `warm` | `cscm-zarr` | >=10.000 s | 1.00x | 8434.1 MB | — | — |
| `de.wilcoxon_cluster_vs_rest` | `warm` | `cscm-zarr` | 1.753 s | 0.51x | 1094.6 MB | — | PASS |
| `de.wilcoxon_pert_vs_control` | `warm` | `cscm-zarr` | 2.040 s | 0.08x | 1098.6 MB | — | PASS |
| `de.wilcoxon_pert_vs_rest` | `warm` | `cscm-zarr` | 1.833 s | 0.07x | 1058.6 MB | — | PASS |
| `stats.subset_cluster_norm` | `warm` | `csr-h5ad` | 58.4 ms | 0.04x | 122.6 MB | — | PASS |
| `stats.grouped_all_perturbations` | `warm` | `csr-h5ad` | 4.981 s | 0.83x | 3076.9 MB | — | PASS |
| `linalg.spmm_left_subset_cluster` | `warm` | `csr-h5ad` | 284.0 ms | 0.99x | 82.3 MB | — | PASS |
| `transforms.control_subtract_pert_means` | `warm` | `csr-h5ad` | >=10.000 s | 1.00x | 8435.8 MB | — | — |
| `de.wilcoxon_cluster_vs_rest` | `warm` | `csr-h5ad` | 2.716 s | 0.79x | 896.9 MB | — | PASS |
| `de.wilcoxon_pert_vs_control` | `warm` | `csr-h5ad` | 26.203 s | 1.00x | 4285.8 MB | — | PASS |
| `de.wilcoxon_pert_vs_rest` | `warm` | `csr-h5ad` | 26.280 s | 1.01x | 6099.3 MB | — | PASS |
| `stats.subset_cluster_norm` | `warm` | `csr-zarr` | 58.4 ms | 0.04x | 122.6 MB | — | PASS |
| `stats.grouped_all_perturbations` | `warm` | `csr-zarr` | 4.917 s | 0.82x | 3074.6 MB | — | PASS |
| `linalg.spmm_left_subset_cluster` | `warm` | `csr-zarr` | 284.2 ms | 0.99x | 82.3 MB | — | PASS |
| `transforms.control_subtract_pert_means` | `warm` | `csr-zarr` | >=10.000 s | 1.00x | 8433.4 MB | — | — |
| `de.wilcoxon_cluster_vs_rest` | `warm` | `csr-zarr` | 2.736 s | 0.80x | 440.2 MB | — | PASS |
| `de.wilcoxon_pert_vs_control` | `warm` | `csr-zarr` | 26.234 s | 1.00x | 4180.7 MB | — | PASS |
| `de.wilcoxon_pert_vs_rest` | `warm` | `csr-zarr` | 25.997 s | 1.00x | 6213.5 MB | — | PASS |
| `stats.subset_cluster_norm` | `warm` | `csc-mem` | 1.278 s | 0.82x | 122.6 MB | — | PASS |
| `stats.grouped_all_perturbations` | `warm` | `csc-mem` | 6.606 s | 1.10x | 3078.6 MB | — | PASS |
| `linalg.spmm_left_subset_cluster` | `warm` | `csc-mem` | 992.4 ms | 3.47x | 82.3 MB | — | PASS |
| `transforms.control_subtract_pert_means` | `warm` | `csc-mem` | >=10.000 s | 1.00x | 10844.4 MB | — | — |
| `de.wilcoxon_cluster_vs_rest` | `warm` | `csc-mem` | 4.054 s | 1.18x | 934.4 MB | — | PASS |
| `de.wilcoxon_pert_vs_control` | `warm` | `csc-mem` | 27.557 s | 1.05x | 3592.7 MB | — | PASS |
| `de.wilcoxon_pert_vs_rest` | `warm` | `csc-mem` | 28.608 s | 1.10x | 6610.8 MB | — | PASS |
| `stats.subset_cluster_norm` | `warm` | `csc-h5ad` | 767.5 ms | 0.49x | 103.9 MB | — | PASS |
| `stats.grouped_all_perturbations` | `warm` | `csc-h5ad` | 5.477 s | 0.92x | 3075.3 MB | — | PASS |
| `linalg.spmm_left_subset_cluster` | `warm` | `csc-h5ad` | 988.1 ms | 3.45x | 82.3 MB | — | PASS |
| `transforms.control_subtract_pert_means` | `warm` | `csc-h5ad` | >=10.000 s | 1.00x | 8433.4 MB | — | — |
| `de.wilcoxon_cluster_vs_rest` | `warm` | `csc-h5ad` | 4.002 s | 1.16x | 941.1 MB | — | PASS |
| `de.wilcoxon_pert_vs_control` | `warm` | `csc-h5ad` | 27.507 s | 1.05x | 3571.9 MB | — | PASS |
| `de.wilcoxon_pert_vs_rest` | `warm` | `csc-h5ad` | 28.388 s | 1.09x | 6363.0 MB | — | PASS |
| `stats.subset_cluster_norm` | `warm` | `csc-zarr` | 773.2 ms | 0.50x | 112.1 MB | — | PASS |
| `stats.grouped_all_perturbations` | `warm` | `csc-zarr` | 5.492 s | 0.92x | 3074.4 MB | — | PASS |
| `linalg.spmm_left_subset_cluster` | `warm` | `csc-zarr` | 993.5 ms | 3.47x | 82.3 MB | — | PASS |
| `transforms.control_subtract_pert_means` | `warm` | `csc-zarr` | >=10.000 s | 1.00x | 8431.3 MB | — | — |
| `de.wilcoxon_cluster_vs_rest` | `warm` | `csc-zarr` | 3.932 s | 1.14x | 1111.3 MB | — | PASS |
| `de.wilcoxon_pert_vs_control` | `warm` | `csc-zarr` | 27.452 s | 1.04x | 3725.5 MB | — | PASS |
| `de.wilcoxon_pert_vs_rest` | `warm` | `csc-zarr` | 28.544 s | 1.09x | 6646.4 MB | — | PASS |
| `stats.subset_cluster_norm` | `warm` | `bpcells-cell` | 619.9 ms | 0.40x | 0.0 MB | — | PASS |
| `stats.grouped_all_perturbations` | `warm` | `bpcells-cell` | >=10.000 s | 1.67x | 2300.6 MB | — | — |
| `linalg.spmm_left_subset_cluster` | `warm` | `bpcells-cell` | 480.4 ms | 1.68x | 8.0 MB | — | PASS |
| `transforms.control_subtract_pert_means` | `warm` | `bpcells-cell` | >=10.000 s | 1.00x | 8167.2 MB | — | — |
| `de.wilcoxon_cluster_vs_rest` | `warm` | `bpcells-cell` * | >=361.254 s | 105.07x | 0.0 MB | — | PASS |
| `de.wilcoxon_pert_vs_control` | `warm` | `bpcells-cell` * | >=88945.322 s | 3385.28x | 2782.7 MB | — | PASS |
| `de.wilcoxon_pert_vs_rest` | `warm` | `bpcells-cell` * | >=432.185 s | 16.58x | 3114.0 MB | — | PASS |
| `stats.subset_cluster_norm` | `warm` | `bpcells-feature` | 451.1 ms | 0.29x | 34.1 MB | — | PASS |
| `stats.grouped_all_perturbations` | `warm` | `bpcells-feature` | >=10.000 s | 1.67x | 1957.2 MB | — | — |
| `linalg.spmm_left_subset_cluster` | `warm` | `bpcells-feature` | 514.2 ms | 1.80x | 41.3 MB | — | PASS |
| `transforms.control_subtract_pert_means` | `warm` | `bpcells-feature` | >=10.000 s | 1.00x | 8071.2 MB | — | — |
| `de.wilcoxon_cluster_vs_rest` | `warm` | `bpcells-feature` * | >=377.426 s | 109.77x | 0.0 MB | — | PASS |
| `de.wilcoxon_pert_vs_control` | `warm` | `bpcells-feature` * | >=87410.191 s | 3326.85x | 3060.7 MB | — | PASS |
| `de.wilcoxon_pert_vs_rest` | `warm` | `bpcells-feature` * | >=388.386 s | 14.90x | 2965.0 MB | — | PASS |
| `stats.subset_cluster_norm` | `warm` | `bpcells-cell-h5` | 1.786 s | 1.14x | 0.0 MB | — | PASS |
| `stats.grouped_all_perturbations` | `warm` | `bpcells-cell-h5` | >=10.000 s | 1.67x | 1864.4 MB | — | — |
| `linalg.spmm_left_subset_cluster` | `warm` | `bpcells-cell-h5` | 1.391 s | 4.86x | 22.0 MB | — | PASS |
| `transforms.control_subtract_pert_means` | `warm` | `bpcells-cell-h5` | >=10.000 s | 1.00x | 8162.2 MB | — | — |
| `de.wilcoxon_cluster_vs_rest` | `warm` | `bpcells-cell-h5` * | >=403.373 s | 117.32x | 0.0 MB | — | PASS |
| `de.wilcoxon_pert_vs_control` | `warm` | `bpcells-cell-h5` * | >=89390.107 s | 3402.21x | 2930.1 MB | — | PASS |
| `de.wilcoxon_pert_vs_rest` | `warm` | `bpcells-cell-h5` * | >=464.729 s | 17.82x | 3514.5 MB | — | PASS |
| `stats.subset_cluster_norm` | `warm` | `bpcells-feature-h5` | 1.758 s | 1.13x | 86.3 MB | — | PASS |
| `stats.grouped_all_perturbations` | `warm` | `bpcells-feature-h5` | >=10.000 s | 1.67x | 1956.4 MB | — | — |
| `linalg.spmm_left_subset_cluster` | `warm` | `bpcells-feature-h5` | 1.792 s | 6.26x | 44.4 MB | — | PASS |
| `transforms.control_subtract_pert_means` | `warm` | `bpcells-feature-h5` | >=10.000 s | 1.00x | 8008.6 MB | — | — |
| `de.wilcoxon_cluster_vs_rest` | `warm` | `bpcells-feature-h5` * | >=379.978 s | 110.52x | 0.0 MB | — | PASS |
| `de.wilcoxon_pert_vs_control` | `warm` | `bpcells-feature-h5` * | >=87314.845 s | 3323.23x | 3114.5 MB | — | PASS |
| `de.wilcoxon_pert_vs_rest` | `warm` | `bpcells-feature-h5` * | >=381.499 s | 14.63x | 2963.1 MB | — | PASS |

### 2.5 Tier C — Guardrails (`storage.materialize_normalized`, `transforms.raw_spmm_64`, `stats.*`, `feature_read.*`)

| Operation | Mode | System | Median Time | vs `csr-mem` | Peak Working RAM | Key Diagnostic / Guardrail | Verified |
|---|---:|---|---:|---:|---:|---|:---:|
| `stats.grouped_clusters` | `warm` | `csr-mem` | 2.101 s | 1.00x | 3003.4 MB | — | PASS |
| `stats.grouped_clusters` | `warm` | `cscm-h5ad` | 174.3 ms | 0.08x | 0.0 MB | — | PASS |
| `stats.grouped_clusters` | `warm` | `cscm-zarr` | 174.9 ms | 0.08x | 0.0 MB | — | PASS |
| `stats.grouped_clusters` | `warm` | `csr-h5ad` | 2.100 s | 1.00x | 3001.5 MB | — | PASS |
| `stats.grouped_clusters` | `warm` | `csr-zarr` | 2.118 s | 1.01x | 3000.5 MB | — | PASS |
| `stats.grouped_clusters` | `warm` | `csc-mem` | 2.080 s | 0.99x | 3000.5 MB | — | PASS |
| `stats.grouped_clusters` | `warm` | `csc-h5ad` | 2.065 s | 0.98x | 3000.5 MB | — | PASS |
| `stats.grouped_clusters` | `warm` | `csc-zarr` | 2.071 s | 0.99x | 3000.5 MB | — | PASS |
| `stats.grouped_clusters` | `warm` | `bpcells-cell` | >=10.000 s | 4.76x | 0.0 MB | — | — |
| `stats.grouped_clusters` | `warm` | `bpcells-feature` | >=10.000 s | 4.76x | 0.0 MB | — | — |
| `stats.grouped_clusters` | `warm` | `bpcells-cell-h5` | >=10.000 s | 4.76x | 0.0 MB | — | — |
| `stats.grouped_clusters` | `warm` | `bpcells-feature-h5` | >=10.000 s | 4.76x | 0.0 MB | — | — |

#### Provenance & Disclosure Notes
- `*` `csr-mem` on `subset.all_perturbations_sweep` executed as `non_native` (generic per-group AnnData slice loop)
- `*` `csr-h5ad` on `subset.all_perturbations_sweep` executed as `non_native` (generic per-group AnnData slice loop)
- `*` `csr-zarr` on `subset.all_perturbations_sweep` executed as `non_native` (generic per-group AnnData slice loop)
- `*` `csc-mem` on `subset.all_perturbations_sweep` executed as `non_native` (generic per-group AnnData slice loop)
- `*` `csc-h5ad` on `subset.all_perturbations_sweep` executed as `non_native` (generic per-group AnnData slice loop)
- `*` `csc-zarr` on `subset.all_perturbations_sweep` executed as `non_native` (generic per-group AnnData slice loop)
- `*` `bpcells-cell` on `de.wilcoxon_cluster_vs_rest` executed as `non_native` (generic-R:ranks(gene_blocks))
- `*` `bpcells-cell` on `de.wilcoxon_pert_vs_control` executed as `non_native` (generic-R:ranks(gene_blocks))
- `*` `bpcells-cell` on `de.wilcoxon_pert_vs_rest` executed as `non_native` (generic-R:ranks(gene_blocks))
- `*` `bpcells-feature` on `de.wilcoxon_cluster_vs_rest` executed as `non_native` (generic-R:ranks(gene_blocks))
- `*` `bpcells-feature` on `de.wilcoxon_pert_vs_control` executed as `non_native` (generic-R:ranks(gene_blocks))
- `*` `bpcells-feature` on `de.wilcoxon_pert_vs_rest` executed as `non_native` (generic-R:ranks(gene_blocks))
- `*` `bpcells-cell-h5` on `de.wilcoxon_cluster_vs_rest` executed as `non_native` (generic-R:ranks(gene_blocks))
- `*` `bpcells-cell-h5` on `de.wilcoxon_pert_vs_control` executed as `non_native` (generic-R:ranks(gene_blocks))
- `*` `bpcells-cell-h5` on `de.wilcoxon_pert_vs_rest` executed as `non_native` (generic-R:ranks(gene_blocks))
- `*` `bpcells-feature-h5` on `de.wilcoxon_cluster_vs_rest` executed as `non_native` (generic-R:ranks(gene_blocks))
- `*` `bpcells-feature-h5` on `de.wilcoxon_pert_vs_control` executed as `non_native` (generic-R:ranks(gene_blocks))
- `*` `bpcells-feature-h5` on `de.wilcoxon_pert_vs_rest` executed as `non_native` (generic-R:ranks(gene_blocks))

---

## Dataset: `ts_quick_sorted` (`100,000 x 60,606`, `nnz = 328,717,047`, modality = `atlas`)

### 2.1 Compression Floor & Storage Footprint (`storage.footprint_and_open`)

- **Cover (1973) Lossless Combinatorial Two-Part Bounds (`bits/nnz`):** `1D-Col = 5.305` (`Shannon = 5.420`), `Sparsity-Unif = 5.014`, `Cluster-DP = 4.784`, **`Stratified-Best = 4.784`**
- **Generative NB Two-Part Code-Length Floor (`bits/nnz`):** `level_0_global = 8.052`, `level_1_per_feature = 5.305`, **`level_2_feature_plus_depth = 4.936`**

| System / Container | Raw `bits/nnz` | Both States `bits/nnz` | Ratio vs `level_2` Floor | Open RAM Growth | Open Latency (Warm) | Ingest Time (`storage.ingest_chunks`) |
|---|---:|---:|---:|---:|---:|---:|
| `csr-mem` | 64.01 | 128.02 | 12.97x | 5034.2 MB | 1.620 s | 9.195 s |
| `cscm-h5ad` | 6.50 | 6.50 | 1.32x | 245.9 MB | 219.6 ms | 3.532 s |
| `cscm-zarr` | 6.37 | 6.37 | 1.29x | 353.7 MB | 220.2 ms | 6.364 s |
| `csr-gather` | 64.01 | 128.02 | 12.97x | 5022.6 MB | 1.628 s | 11.784 s |
| `csr-h5ad` | 64.23 | 128.46 | 13.01x | 5022.3 MB | 2.466 s | 9.685 s |
| `csr-zarr` | 64.01 | 128.03 | 12.97x | 5847.6 MB | 5.466 s | 13.425 s |
| `csc-mem` | 64.01 | 128.01 | 12.97x | 5015.8 MB | 1.628 s | 46.731 s |
| `csc-h5ad` | 64.23 | 128.45 | 13.01x | 5015.8 MB | 2.472 s | 44.886 s |
| `csc-zarr` | 64.01 | 128.02 | 12.97x | 5461.1 MB | 5.463 s | 48.669 s |
| `bpcells-cell` | 13.73 | 13.73 | 2.78x | 1.5 MB | 23.4 ms | 9.347 s |
| `bpcells-feature` | 10.65 | 10.65 | 2.16x | 1.5 MB | 23.4 ms | 23.300 s |
| `bpcells-cell-h5` | 13.86 | 13.86 | 2.81x | 1.5 MB | 25.8 ms | 5.273 s |
| `bpcells-feature-h5` | 10.75 | 10.75 | 2.18x | 1.5 MB | 26.2 ms | 26.607 s |

### 2.2 Tier A — Decisive CPU/Disk Operations (`batch.*`, `subset.*`, `storage.*`)

| Operation | Mode | System | Median Time | vs `csr-mem` | Peak Working RAM | Key Diagnostic / Guardrail | Verified |
|---|---:|---|---:|---:|---:|---|:---:|
| `storage.ingest_chunks` | `warm` | `csr-mem` | 9.195 s | 1.00x | 5256.1 MB | — | PASS |
| `storage.footprint_and_open` | `warm` | `csr-mem` | 1.620 s | 1.00x | 0.0 MB | — | PASS |
| `subset.sample_block` | `warm` | `csr-mem` | 40.0 ms | 1.00x | 0.1 MB | — | PASS |
| `subset.cluster_raw` | `warm` | `csr-mem` | 24.9 ms | 1.00x | 0.0 MB | — | PASS |
| `subset.cluster_norm_hvg` | `warm` | `csr-mem` | 42.1 ms | 1.00x | 105.7 MB | — | PASS |
| `storage.ingest_chunks` | `warm` | `cscm-h5ad` | 3.532 s | 0.38x | 5013.9 MB | — | PASS |
| `storage.footprint_and_open` | `warm` | `cscm-h5ad` | 219.6 ms | 0.14x | 0.0 MB | — | PASS |
| `storage.footprint_and_open` | `cold` | `cscm-h5ad` | 550.2 ms | 0.34x | 0.0 MB | amp=1.00x | PASS |
| `subset.sample_block` | `warm` | `cscm-h5ad` | 22.0 ms | 0.55x | 0.0 MB | — | PASS |
| `subset.sample_block` | `cold` | `cscm-h5ad` | 69.0 ms | 1.72x | 0.0 MB | amp=0.06x | PASS |
| `subset.cluster_raw` | `warm` | `cscm-h5ad` | 18.2 ms | 0.73x | 0.0 MB | — | PASS |
| `subset.cluster_raw` | `cold` | `cscm-h5ad` | 59.4 ms | 2.38x | 0.0 MB | amp=0.04x | PASS |
| `subset.cluster_norm_hvg` | `warm` | `cscm-h5ad` | 10.2 ms | 0.24x | 0.0 MB | — | PASS |
| `subset.cluster_norm_hvg` | `cold` | `cscm-h5ad` | 45.6 ms | 1.08x | 0.0 MB | amp=0.05x | PASS |
| `storage.ingest_chunks` | `warm` | `cscm-zarr` | 6.364 s | 0.69x | 5014.7 MB | — | PASS |
| `storage.footprint_and_open` | `warm` | `cscm-zarr` | 220.2 ms | 0.14x | 0.0 MB | — | PASS |
| `storage.footprint_and_open` | `cold` | `cscm-zarr` | 516.7 ms | 0.32x | 0.0 MB | amp=1.00x | PASS |
| `subset.sample_block` | `warm` | `cscm-zarr` | 25.0 ms | 0.63x | 0.0 MB | — | PASS |
| `subset.sample_block` | `cold` | `cscm-zarr` | 79.2 ms | 1.98x | 0.0 MB | amp=0.05x | PASS |
| `subset.cluster_raw` | `warm` | `cscm-zarr` | 18.1 ms | 0.73x | 0.0 MB | — | PASS |
| `subset.cluster_raw` | `cold` | `cscm-zarr` | 97.3 ms | 3.91x | 0.0 MB | amp=0.13x | PASS |
| `subset.cluster_norm_hvg` | `warm` | `cscm-zarr` | 10.1 ms | 0.24x | 0.0 MB | — | PASS |
| `subset.cluster_norm_hvg` | `cold` | `cscm-zarr` | 82.3 ms | 1.95x | 0.0 MB | amp=0.14x | PASS |
| `storage.ingest_chunks` | `warm` | `csr-gather` | 11.784 s | 1.28x | 5253.3 MB | — | PASS |
| `storage.footprint_and_open` | `warm` | `csr-gather` | 1.628 s | 1.00x | 0.0 MB | — | PASS |
| `subset.sample_block` | `warm` | `csr-gather` | 239.6 ms | 5.99x | 0.1 MB | — | PASS |
| `subset.cluster_raw` | `warm` | `csr-gather` | 4.33 ms | 0.17x | 0.0 MB | — | PASS |
| `subset.cluster_norm_hvg` | `warm` | `csr-gather` | 3.29 ms | 0.08x | 0.0 MB | — | PASS |
| `storage.ingest_chunks` | `warm` | `csr-h5ad` | 9.685 s | 1.05x | 5255.7 MB | — | PASS |
| `storage.footprint_and_open` | `warm` | `csr-h5ad` | 2.466 s | 1.52x | 0.0 MB | — | PASS |
| `storage.footprint_and_open` | `cold` | `csr-h5ad` | 7.543 s | 4.66x | 0.0 MB | amp=1.00x | PASS |
| `subset.sample_block` | `warm` | `csr-h5ad` | 202.4 ms | 5.06x | 177.0 MB | — | PASS |
| `subset.sample_block` | `cold` | `csr-h5ad` | 315.5 ms | 7.89x | 57.2 MB | amp=0.02x | PASS |
| `subset.cluster_raw` | `warm` | `csr-h5ad` | 174.5 ms | 7.01x | 119.2 MB | — | PASS |
| `subset.cluster_raw` | `cold` | `csr-h5ad` | 275.7 ms | 11.07x | 107.5 MB | amp=0.02x | PASS |
| `subset.cluster_norm_hvg` | `warm` | `csr-h5ad` | 2.387 s | 56.67x | 2613.5 MB | — | PASS |
| `subset.cluster_norm_hvg` | `cold` | `csr-h5ad` | 3.691 s | 87.64x | 2613.5 MB | amp=0.50x | PASS |
| `storage.ingest_chunks` | `warm` | `csr-zarr` | 13.425 s | 1.46x | 5253.9 MB | — | PASS |
| `storage.footprint_and_open` | `warm` | `csr-zarr` | 5.466 s | 3.37x | 0.0 MB | — | PASS |
| `storage.footprint_and_open` | `cold` | `csr-zarr` | 10.169 s | 6.28x | 0.0 MB | amp=1.00x | PASS |
| `subset.sample_block` | `warm` | `csr-zarr` | 559.2 ms | 13.98x | 439.4 MB | — | PASS |
| `subset.sample_block` | `cold` | `csr-zarr` | 857.0 ms | 21.42x | 405.7 MB | amp=0.02x | PASS |
| `subset.cluster_raw` | `warm` | `csr-zarr` | 429.6 ms | 17.24x | 433.4 MB | — | PASS |
| `subset.cluster_raw` | `cold` | `csr-zarr` | 815.3 ms | 32.73x | 362.2 MB | amp=0.03x | PASS |
| `subset.cluster_norm_hvg` | `warm` | `csr-zarr` | 450.6 ms | 10.70x | 465.3 MB | — | PASS |
| `subset.cluster_norm_hvg` | `cold` | `csr-zarr` | 840.0 ms | 19.94x | 470.3 MB | amp=0.03x | PASS |
| `storage.ingest_chunks` | `warm` | `csc-mem` | 46.731 s | 5.08x | 6453.7 MB | — | PASS |
| `storage.footprint_and_open` | `warm` | `csc-mem` | 1.628 s | 1.01x | 0.0 MB | — | PASS |
| `subset.sample_block` | `warm` | `csc-mem` | 826.5 ms | 20.66x | 62.9 MB | — | PASS |
| `subset.cluster_raw` | `warm` | `csc-mem` | 756.1 ms | 30.35x | 54.5 MB | — | PASS |
| `subset.cluster_norm_hvg` | `warm` | `csc-mem` | 605.6 ms | 14.38x | 105.5 MB | — | PASS |
| `storage.ingest_chunks` | `warm` | `csc-h5ad` | 44.886 s | 4.88x | 6503.1 MB | — | PASS |
| `storage.footprint_and_open` | `warm` | `csc-h5ad` | 2.472 s | 1.53x | 0.0 MB | — | PASS |
| `storage.footprint_and_open` | `cold` | `csc-h5ad` | 7.548 s | 4.66x | 0.0 MB | amp=1.00x | PASS |
| `subset.sample_block` | `warm` | `csc-h5ad` | 1.851 s | 46.28x | 2448.4 MB | — | PASS |
| `subset.sample_block` | `cold` | `csc-h5ad` | 4.524 s | 113.07x | 2448.6 MB | amp=0.50x | PASS |
| `subset.cluster_raw` | `warm` | `csc-h5ad` | 1.820 s | 73.06x | 2507.8 MB | — | PASS |
| `subset.cluster_raw` | `cold` | `csc-h5ad` | 4.445 s | 178.43x | 2507.8 MB | amp=0.50x | PASS |
| `subset.cluster_norm_hvg` | `warm` | `csc-h5ad` | 2.378 s | 56.46x | 2531.7 MB | — | PASS |
| `subset.cluster_norm_hvg` | `cold` | `csc-h5ad` | 3.652 s | 86.72x | 2504.5 MB | amp=0.50x | PASS |
| `storage.ingest_chunks` | `warm` | `csc-zarr` | 48.669 s | 5.29x | 6515.5 MB | — | PASS |
| `storage.footprint_and_open` | `warm` | `csc-zarr` | 5.463 s | 3.37x | 0.0 MB | — | PASS |
| `storage.footprint_and_open` | `cold` | `csc-zarr` | 10.178 s | 6.28x | 0.0 MB | amp=1.00x | PASS |
| `subset.sample_block` | `warm` | `csc-zarr` | 3.639 s | 90.97x | 3468.3 MB | — | PASS |
| `subset.sample_block` | `cold` | `csc-zarr` | 6.151 s | 153.74x | 3357.9 MB | amp=0.50x | PASS |
| `subset.cluster_raw` | `warm` | `csc-zarr` | 3.644 s | 146.27x | 3468.9 MB | — | PASS |
| `subset.cluster_raw` | `cold` | `csc-zarr` | 6.093 s | 244.58x | 3351.5 MB | amp=0.50x | PASS |
| `subset.cluster_norm_hvg` | `warm` | `csc-zarr` | 4.676 s | 111.04x | 3458.9 MB | — | PASS |
| `subset.cluster_norm_hvg` | `cold` | `csc-zarr` | 5.889 s | 139.84x | 3457.9 MB | amp=0.50x | PASS |
| `storage.ingest_chunks` | `warm` | `bpcells-cell` | 9.347 s | 1.02x | 7523.7 MB | — | PASS |
| `storage.footprint_and_open` | `warm` | `bpcells-cell` | 23.4 ms | 0.01x | 0.0 MB | — | PASS |
| `storage.footprint_and_open` | `cold` | `bpcells-cell` | 32.3 ms | 0.02x | 0.0 MB | amp=0.09x | PASS |
| `subset.sample_block` | `warm` | `bpcells-cell` | 1.811 s | 45.26x | 540.1 MB | — | PASS |
| `subset.sample_block` | `cold` | `bpcells-cell` | 2.368 s | 59.20x | 591.7 MB | amp=0.05x | PASS |
| `subset.cluster_raw` | `warm` | `bpcells-cell` | 1.076 s | 43.18x | 514.4 MB | — | PASS |
| `subset.cluster_raw` | `cold` | `bpcells-cell` | 2.376 s | 95.39x | 489.3 MB | amp=0.05x | PASS |
| `subset.cluster_norm_hvg` | `warm` | `bpcells-cell` | 64.5 ms | 1.53x | 0.0 MB | — | PASS |
| `subset.cluster_norm_hvg` | `cold` | `bpcells-cell` | 105.0 ms | 2.49x | 0.0 MB | amp=0.05x | PASS |
| `storage.ingest_chunks` | `warm` | `bpcells-feature` | 23.300 s | 2.53x | 0.0 MB | — | PASS |
| `storage.footprint_and_open` | `warm` | `bpcells-feature` | 23.4 ms | 0.01x | 0.0 MB | — | PASS |
| `storage.footprint_and_open` | `cold` | `bpcells-feature` | 33.1 ms | 0.02x | 0.0 MB | amp=0.12x | PASS |
| `subset.sample_block` | `warm` | `bpcells-feature` | 2.593 s | 64.81x | 537.8 MB | — | PASS |
| `subset.sample_block` | `cold` | `bpcells-feature` | 2.960 s | 73.99x | 594.1 MB | amp=1.00x | PASS |
| `subset.cluster_raw` | `warm` | `bpcells-feature` | 1.756 s | 70.50x | 487.3 MB | — | PASS |
| `subset.cluster_raw` | `cold` | `bpcells-feature` | 2.904 s | 116.58x | 487.3 MB | amp=1.00x | PASS |
| `subset.cluster_norm_hvg` | `warm` | `bpcells-feature` | 97.2 ms | 2.31x | 0.0 MB | — | PASS |
| `subset.cluster_norm_hvg` | `cold` | `bpcells-feature` | 360.9 ms | 8.57x | 0.0 MB | amp=0.27x | PASS |
| `storage.ingest_chunks` | `warm` | `bpcells-cell-h5` | 5.273 s | 0.57x | 0.0 MB | — | PASS |
| `storage.footprint_and_open` | `warm` | `bpcells-cell-h5` | 25.8 ms | 0.02x | 0.0 MB | — | PASS |
| `storage.footprint_and_open` | `cold` | `bpcells-cell-h5` | 52.9 ms | 0.03x | 0.0 MB | amp=0.10x | PASS |
| `subset.sample_block` | `warm` | `bpcells-cell-h5` | 1.972 s | 49.28x | 537.7 MB | — | PASS |
| `subset.sample_block` | `cold` | `bpcells-cell-h5` | 2.565 s | 64.12x | 583.1 MB | amp=0.05x | PASS |
| `subset.cluster_raw` | `warm` | `bpcells-cell-h5` | 1.189 s | 47.74x | 487.2 MB | — | PASS |
| `subset.cluster_raw` | `cold` | `bpcells-cell-h5` | 2.631 s | 105.61x | 487.3 MB | amp=0.06x | PASS |
| `subset.cluster_norm_hvg` | `warm` | `bpcells-cell-h5` | 114.4 ms | 2.72x | 0.0 MB | — | PASS |
| `subset.cluster_norm_hvg` | `cold` | `bpcells-cell-h5` | 225.6 ms | 5.36x | 0.0 MB | amp=0.06x | PASS |
| `storage.ingest_chunks` | `warm` | `bpcells-feature-h5` | 26.607 s | 2.89x | 0.0 MB | — | PASS |
| `storage.footprint_and_open` | `warm` | `bpcells-feature-h5` | 26.2 ms | 0.02x | 0.0 MB | — | PASS |
| `storage.footprint_and_open` | `cold` | `bpcells-feature-h5` | 52.4 ms | 0.03x | 0.0 MB | amp=0.13x | PASS |
| `subset.sample_block` | `warm` | `bpcells-feature-h5` | 4.098 s | 102.43x | 558.9 MB | — | PASS |
| `subset.sample_block` | `cold` | `bpcells-feature-h5` | 5.520 s | 137.97x | 535.6 MB | amp=1.00x | PASS |
| `subset.cluster_raw` | `warm` | `bpcells-feature-h5` | 2.389 s | 95.92x | 493.8 MB | — | PASS |
| `subset.cluster_raw` | `cold` | `bpcells-feature-h5` | 5.558 s | 223.12x | 487.3 MB | amp=1.00x | PASS |
| `subset.cluster_norm_hvg` | `warm` | `bpcells-feature-h5` | 640.5 ms | 15.21x | 0.0 MB | — | PASS |
| `subset.cluster_norm_hvg` | `cold` | `bpcells-feature-h5` | 1.851 s | 43.95x | 0.0 MB | amp=0.55x | PASS |

### 2.4 Tier B — Tie-Breakers (`curation.*`, `stats.*`, `linalg.*`, `transforms.*`, `de.*`)

| Operation | Mode | System | Median Time | vs `csr-mem` | Peak Working RAM | Key Diagnostic / Guardrail | Verified |
|---|---:|---|---:|---:|---:|---|:---:|
| `linalg.spmm_left_subset_cluster` | `warm` | `csr-mem` | 267.0 ms | 1.00x | 68.8 MB | — | PASS |
| `stats.subset_cluster_norm` | `warm` | `cscm-h5ad` | 16.8 ms | 0.37x | 1.4 MB | — | PASS |
| `linalg.spmm_left_subset_cluster` | `warm` | `cscm-h5ad` | 14.7 ms | 0.06x | 0.0 MB | — | PASS |
| `de.wilcoxon_cluster_vs_rest` | `warm` | `cscm-h5ad` | 1.915 s | 0.28x | 1102.6 MB | — | PASS |
| `stats.subset_cluster_norm` | `warm` | `cscm-zarr` | 16.2 ms | 0.36x | 0.0 MB | — | PASS |
| `linalg.spmm_left_subset_cluster` | `warm` | `cscm-zarr` | 15.9 ms | 0.06x | 0.0 MB | — | PASS |
| `de.wilcoxon_cluster_vs_rest` | `warm` | `cscm-zarr` | 1.932 s | 0.28x | 1098.5 MB | — | PASS |
| `linalg.spmm_left_subset_cluster` | `warm` | `csr-h5ad` | 276.5 ms | 1.04x | 68.9 MB | — | PASS |
| `linalg.spmm_left_subset_cluster` | `warm` | `csr-zarr` | 267.2 ms | 1.00x | 68.7 MB | — | PASS |
| `linalg.spmm_left_subset_cluster` | `warm` | `csc-mem` | 736.4 ms | 2.76x | 68.1 MB | — | PASS |
| `de.wilcoxon_cluster_vs_rest` | `warm` | `csc-mem` | 6.724 s | 0.97x | 1695.9 MB | — | PASS |
| `linalg.spmm_left_subset_cluster` | `warm` | `csc-h5ad` | 733.2 ms | 2.75x | 67.9 MB | — | PASS |
| `de.wilcoxon_cluster_vs_rest` | `warm` | `csc-h5ad` | 6.643 s | 0.96x | 1066.8 MB | — | PASS |
| `linalg.spmm_left_subset_cluster` | `warm` | `csc-zarr` | 736.4 ms | 2.76x | 68.7 MB | — | PASS |
| `de.wilcoxon_cluster_vs_rest` | `warm` | `csc-zarr` | 6.583 s | 0.95x | 901.2 MB | — | PASS |
| `stats.subset_cluster_norm` | `warm` | `bpcells-cell` | 125.7 ms | 2.78x | 0.0 MB | — | PASS |
| `linalg.spmm_left_subset_cluster` | `warm` | `bpcells-cell` | 525.0 ms | 1.97x | 27.7 MB | — | PASS |
| `de.wilcoxon_cluster_vs_rest` | `warm` | `bpcells-cell` * | >=2607.975 s | 376.74x | 1022.0 MB | — | PASS |
| `stats.subset_cluster_norm` | `warm` | `bpcells-feature` | 716.1 ms | 15.84x | 40.5 MB | — | PASS |
| `linalg.spmm_left_subset_cluster` | `warm` | `bpcells-feature` | 622.6 ms | 2.33x | 221.4 MB | — | PASS |
| `de.wilcoxon_cluster_vs_rest` | `warm` | `bpcells-feature` * | >=2103.789 s | 303.91x | 630.4 MB | — | PASS |
| `stats.subset_cluster_norm` | `warm` | `bpcells-cell-h5` | 180.7 ms | 4.00x | 0.0 MB | — | PASS |
| `linalg.spmm_left_subset_cluster` | `warm` | `bpcells-cell-h5` | 533.7 ms | 2.00x | 57.1 MB | — | PASS |
| `de.wilcoxon_cluster_vs_rest` | `warm` | `bpcells-cell-h5` * | >=2946.476 s | 425.64x | 945.5 MB | — | PASS |
| `stats.subset_cluster_norm` | `warm` | `bpcells-feature-h5` | 2.744 s | 60.69x | 78.2 MB | — | PASS |
| `linalg.spmm_left_subset_cluster` | `warm` | `bpcells-feature-h5` | 2.368 s | 8.87x | 84.6 MB | — | PASS |
| `de.wilcoxon_cluster_vs_rest` | `warm` | `bpcells-feature-h5` * | >=2230.184 s | 322.16x | 984.7 MB | — | PASS |
| `stats.subset_cluster_norm` | `warm` | `csr-mem` | 45.2 ms | 1.00x | 80.0 MB | — | PASS |
| `de.wilcoxon_cluster_vs_rest` | `warm` | `csr-mem` | 6.923 s | 1.00x | 1191.9 MB | — | PASS |
| `stats.subset_cluster_norm` | `warm` | `csr-h5ad` | 42.8 ms | 0.95x | 78.2 MB | — | PASS |
| `de.wilcoxon_cluster_vs_rest` | `warm` | `csr-h5ad` | 6.082 s | 0.88x | 716.2 MB | — | PASS |
| `stats.subset_cluster_norm` | `warm` | `csr-zarr` | 38.2 ms | 0.84x | 48.5 MB | — | PASS |
| `de.wilcoxon_cluster_vs_rest` | `warm` | `csr-zarr` | 6.083 s | 0.88x | 966.5 MB | — | PASS |
| `stats.subset_cluster_norm` | `warm` | `csc-mem` | 592.9 ms | 13.11x | 61.0 MB | — | PASS |
| `stats.subset_cluster_norm` | `warm` | `csc-h5ad` | 588.9 ms | 13.02x | 61.0 MB | — | PASS |
| `stats.subset_cluster_norm` | `warm` | `csc-zarr` | 593.9 ms | 13.13x | 61.0 MB | — | PASS |

### 2.5 Tier C — Guardrails (`storage.materialize_normalized`, `transforms.raw_spmm_64`, `stats.*`, `feature_read.*`)

| Operation | Mode | System | Median Time | vs `csr-mem` | Peak Working RAM | Key Diagnostic / Guardrail | Verified |
|---|---:|---|---:|---:|---:|---|:---:|
| `stats.grouped_clusters` | `warm` | `cscm-h5ad` | 692.2 ms | 0.18x | 240.0 MB | — | PASS |
| `stats.grouped_pseudobulk_sum` | `warm` | `cscm-h5ad` | 430.3 ms | 0.73x | 443.3 MB | — | PASS |
| `stats.grouped_clusters` | `warm` | `cscm-zarr` | 691.3 ms | 0.18x | 240.0 MB | — | PASS |
| `stats.grouped_pseudobulk_sum` | `warm` | `cscm-zarr` | 429.5 ms | 0.73x | 444.7 MB | — | PASS |
| `stats.grouped_clusters` | `warm` | `bpcells-cell` | >=10.000 s | 2.55x | 472.3 MB | — | — |
| `stats.grouped_pseudobulk_sum` | `warm` | `bpcells-cell` | 1.817 s | 3.08x | 1827.5 MB | — | PASS |
| `stats.grouped_clusters` | `warm` | `bpcells-feature` | >=10.000 s | 2.55x | 370.6 MB | — | — |
| `stats.grouped_pseudobulk_sum` | `warm` | `bpcells-feature` | 3.420 s | 5.79x | 1795.6 MB | — | PASS |
| `stats.grouped_clusters` | `warm` | `bpcells-cell-h5` | >=10.000 s | 2.55x | 244.0 MB | — | — |
| `stats.grouped_pseudobulk_sum` | `warm` | `bpcells-cell-h5` | 2.739 s | 4.64x | 1848.2 MB | — | PASS |
| `stats.grouped_clusters` | `warm` | `bpcells-feature-h5` | >=10.000 s | 2.55x | 366.0 MB | — | — |
| `stats.grouped_pseudobulk_sum` | `warm` | `bpcells-feature-h5` | >=10.000 s | 16.93x | 444.8 MB | — | — |
| `stats.grouped_clusters` | `warm` | `csr-mem` | 3.929 s | 1.00x | 2898.7 MB | — | PASS |
| `stats.grouped_pseudobulk_sum` | `warm` | `csr-mem` | 590.7 ms | 1.00x | 378.9 MB | — | PASS |
| `stats.grouped_clusters` | `warm` | `csr-h5ad` | 2.847 s | 0.72x | 2905.0 MB | — | PASS |
| `stats.grouped_pseudobulk_sum` | `warm` | `csr-h5ad` | 305.7 ms | 0.52x | 382.3 MB | — | PASS |
| `stats.grouped_clusters` | `warm` | `csr-zarr` | 2.828 s | 0.72x | 2899.9 MB | — | PASS |
| `stats.grouped_pseudobulk_sum` | `warm` | `csr-zarr` | 295.8 ms | 0.50x | 377.1 MB | — | PASS |
| `stats.grouped_clusters` | `warm` | `csc-mem` | 4.601 s | 1.17x | 2895.3 MB | — | PASS |
| `stats.grouped_pseudobulk_sum` | `warm` | `csc-mem` | 850.8 ms | 1.44x | 381.3 MB | — | PASS |
| `stats.grouped_clusters` | `warm` | `csc-h5ad` | 3.541 s | 0.90x | 2894.9 MB | — | PASS |
| `stats.grouped_pseudobulk_sum` | `warm` | `csc-h5ad` | 583.9 ms | 0.99x | 378.5 MB | — | PASS |
| `stats.grouped_clusters` | `warm` | `csc-zarr` | 3.523 s | 0.90x | 2894.9 MB | — | PASS |
| `stats.grouped_pseudobulk_sum` | `warm` | `csc-zarr` | 581.0 ms | 0.98x | 377.8 MB | — | PASS |

#### Provenance & Disclosure Notes
- `*` `bpcells-cell` on `de.wilcoxon_cluster_vs_rest` executed as `non_native` (generic-R:ranks(gene_blocks))
- `*` `bpcells-feature` on `de.wilcoxon_cluster_vs_rest` executed as `non_native` (generic-R:ranks(gene_blocks))
- `*` `bpcells-cell-h5` on `de.wilcoxon_cluster_vs_rest` executed as `non_native` (generic-R:ranks(gene_blocks))
- `*` `bpcells-feature-h5` on `de.wilcoxon_cluster_vs_rest` executed as `non_native` (generic-R:ranks(gene_blocks))

---

## Dataset: `gwps_1m` (`1,000,000 x 8,248`, `nnz = 3,160,512,826`, modality = `screen`)

### 2.1 Compression Floor & Storage Footprint (`storage.footprint_and_open`)

- **Cover (1973) Lossless Combinatorial Two-Part Bounds (`bits/nnz`):** `1D-Col = 3.827` (`Shannon = 3.828`), `Sparsity-Unif = 3.723`, `Cluster-DP = 3.740`, **`Stratified-Best = 3.723`**
- **Generative NB Two-Part Code-Length Floor (`bits/nnz`):** `level_0_global = 4.888`, `level_1_per_feature = 3.822`, **`level_2_feature_plus_depth = 3.588`**

| System / Container | Raw `bits/nnz` | Both States `bits/nnz` | Ratio vs `level_2` Floor | Open RAM Growth | Open Latency (Warm) | Ingest Time (`storage.ingest_chunks`) |
|---|---:|---:|---:|---:|---:|---:|
| `csr-mem` | 96.02 | 192.04 | 26.76x | 36291.9 MB | 47.208 s | 138.669 s |
| `cscm-h5ad` | 4.60 | 4.60 | 1.28x | 1753.0 MB | 1.346 s | 45.125 s |
| `cscm-zarr` | 4.48 | 4.48 | 1.25x | 1793.8 MB | 1.301 s | 59.597 s |
| `csr-gather` | 96.02 | 192.04 | 26.76x | 36169.2 MB | 55.870 s | 153.793 s |
| `csr-h5ad` | 96.17 | 192.34 | 26.80x | 36227.9 MB | 56.709 s | 155.948 s |
| `csr-zarr` | 96.04 | 192.07 | 26.77x | 36801.5 MB | 57.695 s | 156.648 s |
| `csc-mem` | 96.00 | 192.00 | 26.76x | 36169.4 MB | 55.954 s | 497.449 s |
| `csc-h5ad` | 96.15 | 192.30 | 26.80x | 36228.1 MB | 56.716 s | 463.504 s |
| `csc-zarr` | 96.02 | 192.03 | 26.76x | 36971.8 MB | 57.646 s | 494.153 s |
| `bpcells-cell` | 12.45 | 12.45 | 3.47x | 41.8 MB | 788.4 ms | 46.574 s |
| `bpcells-feature` | 8.40 | 8.40 | 2.34x | 42.3 MB | 777.3 ms | 207.304 s |
| `bpcells-cell-h5` | 12.65 | 12.65 | 3.53x | 0.0 MB | 1.550 s | 48.653 s |
| `bpcells-feature-h5` | 8.56 | 8.56 | 2.39x | 0.0 MB | 1.487 s | 208.276 s |
| `csr-h5ad-gzip4` *(archival)* | 17.20 | — | 4.79x | — | — | 12.103 s |
| `csr-h5ad-lzf` *(archival)* | 42.75 | — | 11.92x | — | — | 4.961 s |
| `csr-zarr-zstd` *(archival)* | 10.77 | — | 3.00x | — | — | 679.5 ms |
| `csr-byteshuffle-zstd22` *(archival)* | 6.67 | — | 1.86x | — | — | 7.975 s |
| `csc-byteshuffle-zstd22` *(archival)* | 5.79 | — | 1.61x | — | — | 9.411 s |
| `csr-lzma-9e` *(archival)* | 7.30 | — | 2.03x | — | — | 25.160 s |
| `csc-lzma-9e` *(archival)* | 6.78 | — | 1.89x | — | — | 24.485 s |

### 2.2 Tier A — Decisive CPU/Disk Operations (`batch.*`, `subset.*`, `storage.*`)

| Operation | Mode | System | Median Time | vs `csr-mem` | Peak Working RAM | Key Diagnostic / Guardrail | Verified |
|---|---:|---|---:|---:|---:|---|:---:|
| `storage.ingest_chunks` | `warm` | `csr-mem` | 138.669 s | 1.00x | 60658.1 MB | — | — |
| `storage.footprint_and_open` | `warm` | `csr-mem` | 47.208 s | 1.00x | 0.0 MB | — | — |
| `batch.epoch_hvg_256` | `warm` | `csr-mem` | >=39.990 s | 1.00x | 0.0 MB | — | — |
| `batch.epoch_all_4096` | `warm` | `csr-mem` | >=7578.396 s | 1.00x | 36343.7 MB | — | — |
| `batch.perturbation_sets` | `warm` | `csr-mem` | >=21.474 s | 1.00x | 48.1 MB | — | — |
| `subset.sample_block` | `warm` | `csr-mem` | >=20.000 s | 1.00x | 36164.5 MB | — | — |
| `subset.cluster_raw` | `warm` | `csr-mem` | 15.903 s | 1.00x | 36617.5 MB | — | — |
| `subset.cluster_norm_hvg` | `warm` | `csr-mem` | 540.6 ms | 1.00x | 576.4 MB | — | — |
| `subset.perturbation_raw` | `warm` | `csr-mem` | 15.145 s | 1.00x | 36279.1 MB | — | — |
| `subset.perturbation_norm_hvg` | `warm` | `csr-mem` | 11.0 ms | 1.00x | 0.0 MB | — | — |
| `subset.random_4096` | `warm` | `csr-mem` | 15.328 s | 1.00x | 36379.2 MB | — | — |
| `subset.random_1000` | `warm` | `csr-mem` | 15.174 s | 1.00x | 36262.6 MB | — | — |
| `subset.all_perturbations_sweep` | `warm` | `csr-mem` * | >=56.690 s | 1.00x | 0.0 MB | — | — |
| `storage.ingest_chunks` | `warm` | `cscm-h5ad` | 45.125 s | 0.33x | 48471.4 MB | — | — |
| `storage.footprint_and_open` | `warm` | `cscm-h5ad` | 1.346 s | 0.03x | 0.0 MB | — | — |
| `storage.footprint_and_open` | `cold` | `cscm-h5ad` | 3.652 s | 0.08x | 0.0 MB | amp=1.00x | — |
| `batch.epoch_hvg_256` | `warm` | `cscm-h5ad` | >=20.364 s | 0.51x | 0.0 MB | — | — |
| `batch.epoch_hvg_256` | `cold` | `cscm-h5ad` | >=298.039 s | 7.45x | 0.0 MB | amp=0.22x | — |
| `batch.epoch_all_4096` | `warm` | `cscm-h5ad` | 8.081 s | 0.00x | 192.8 MB | producer=5.727 s | — |
| `batch.epoch_all_4096` | `cold` | `cscm-h5ad` | >=73.785 s | 0.01x | 197.0 MB | amp=0.79x | — |
| `batch.perturbation_sets` | `warm` | `cscm-h5ad` | 5.133 s | 0.24x | 0.0 MB | producer=4.762 s | — |
| `subset.sample_block` | `warm` | `cscm-h5ad` | 76.2 ms | 0.00x | 0.0 MB | — | — |
| `subset.sample_block` | `cold` | `cscm-h5ad` | 1.034 s | 0.05x | 276.8 MB | amp=0.22x | — |
| `subset.cluster_raw` | `warm` | `cscm-h5ad` | 62.0 ms | 0.00x | 0.0 MB | — | — |
| `subset.cluster_raw` | `cold` | `cscm-h5ad` | 757.9 ms | 0.05x | 0.0 MB | amp=0.14x | — |
| `subset.cluster_norm_hvg` | `warm` | `cscm-h5ad` | 69.9 ms | 0.13x | 0.0 MB | — | — |
| `subset.cluster_norm_hvg` | `cold` | `cscm-h5ad` | 792.3 ms | 1.47x | 0.0 MB | amp=0.14x | — |
| `subset.perturbation_raw` | `warm` | `cscm-h5ad` | 4.97 ms | 0.00x | 0.0 MB | — | — |
| `subset.perturbation_raw` | `cold` | `cscm-h5ad` | 80.3 ms | 0.01x | 0.0 MB | amp=0.01x | — |
| `subset.perturbation_norm_hvg` | `warm` | `cscm-h5ad` | 5.64 ms | 0.51x | 0.0 MB | — | — |
| `subset.perturbation_norm_hvg` | `cold` | `cscm-h5ad` | 84.2 ms | 7.64x | 0.0 MB | amp=0.01x | — |
| `subset.random_4096` | `warm` | `cscm-h5ad` | 26.5 ms | 0.00x | 0.0 MB | — | — |
| `subset.random_4096` | `cold` | `cscm-h5ad` | 260.7 ms | 0.02x | 0.0 MB | amp=0.03x | — |
| `subset.random_1000` | `warm` | `cscm-h5ad` | 10.1 ms | 0.00x | 0.0 MB | — | — |
| `subset.random_1000` | `cold` | `cscm-h5ad` | 115.9 ms | 0.01x | 0.0 MB | amp=0.01x | — |
| `subset.all_perturbations_sweep` | `warm` | `cscm-h5ad` | >=50.220 s | 0.89x | 0.0 MB | — | — |
| `storage.ingest_chunks` | `warm` | `cscm-zarr` | 59.597 s | 0.43x | 48473.3 MB | — | — |
| `storage.footprint_and_open` | `warm` | `cscm-zarr` | 1.301 s | 0.03x | 0.0 MB | — | — |
| `storage.footprint_and_open` | `cold` | `cscm-zarr` | 3.345 s | 0.07x | 0.0 MB | amp=1.01x | — |
| `batch.epoch_hvg_256` | `warm` | `cscm-zarr` | >=21.201 s | 0.53x | 0.0 MB | — | — |
| `batch.epoch_hvg_256` | `cold` | `cscm-zarr` | >=1956.426 s | 48.92x | 34.9 MB | amp=1.00x | — |
| `batch.epoch_all_4096` | `warm` | `cscm-zarr` | 8.170 s | 0.00x | 92.1 MB | producer=5.873 s | — |
| `batch.epoch_all_4096` | `cold` | `cscm-zarr` | >=1365.875 s | 0.18x | 196.7 MB | amp=0.99x | — |
| `batch.perturbation_sets` | `warm` | `cscm-zarr` | 5.185 s | 0.24x | 0.0 MB | producer=4.633 s | — |
| `subset.sample_block` | `warm` | `cscm-zarr` | 80.2 ms | 0.00x | 0.0 MB | — | — |
| `subset.sample_block` | `cold` | `cscm-zarr` | 15.036 s | 0.75x | 286.7 MB | amp=0.99x | — |
| `subset.cluster_raw` | `warm` | `cscm-zarr` | 82.3 ms | 0.01x | 0.0 MB | — | — |
| `subset.cluster_raw` | `cold` | `cscm-zarr` | 13.389 s | 0.84x | 0.0 MB | amp=0.99x | — |
| `subset.cluster_norm_hvg` | `warm` | `cscm-zarr` | 92.5 ms | 0.17x | 0.0 MB | — | — |
| `subset.cluster_norm_hvg` | `cold` | `cscm-zarr` | 13.426 s | 24.84x | 0.0 MB | amp=1.00x | — |
| `subset.perturbation_raw` | `warm` | `cscm-zarr` | 5.07 ms | 0.00x | 0.0 MB | — | — |
| `subset.perturbation_raw` | `cold` | `cscm-zarr` | 1.082 s | 0.07x | 0.0 MB | amp=0.42x | — |
| `subset.perturbation_norm_hvg` | `warm` | `cscm-zarr` | 5.67 ms | 0.51x | 0.0 MB | — | — |
| `subset.perturbation_norm_hvg` | `cold` | `cscm-zarr` | 1.088 s | 98.75x | 0.0 MB | amp=0.43x | — |
| `subset.random_4096` | `warm` | `cscm-zarr` | 26.9 ms | 0.00x | 0.0 MB | — | — |
| `subset.random_4096` | `cold` | `cscm-zarr` | 6.415 s | 0.42x | 0.0 MB | amp=0.99x | — |
| `subset.random_1000` | `warm` | `cscm-zarr` | 9.44 ms | 0.00x | 0.0 MB | — | — |
| `subset.random_1000` | `cold` | `cscm-zarr` | 2.477 s | 0.16x | 0.0 MB | amp=0.91x | — |
| `subset.all_perturbations_sweep` | `warm` | `cscm-zarr` | >=50.093 s | 0.88x | 0.0 MB | — | — |
| `storage.ingest_chunks` | `warm` | `csr-gather` | 153.793 s | 1.11x | 60653.6 MB | — | — |
| `storage.footprint_and_open` | `warm` | `csr-gather` | 55.870 s | 1.18x | 0.0 MB | — | — |
| `batch.epoch_hvg_256` | `warm` | `csr-gather` | 9.184 s | 0.23x | 0.0 MB | producer=7.105 s | — |
| `batch.epoch_all_4096` | `warm` | `csr-gather` | >=7325.102 s | 0.97x | 36119.0 MB | — | — |
| `batch.perturbation_sets` | `warm` | `csr-gather` | 1.751 s | 0.08x | 0.0 MB | producer=1.410 s | — |
| `subset.sample_block` | `warm` | `csr-gather` | >=20.000 s | 1.00x | 24111.0 MB | — | — |
| `subset.cluster_raw` | `warm` | `csr-gather` | >=20.000 s | 1.26x | 36167.2 MB | — | — |
| `subset.cluster_norm_hvg` | `warm` | `csr-gather` | 17.7 ms | 0.03x | 0.0 MB | — | — |
| `subset.perturbation_raw` | `warm` | `csr-gather` | >=20.000 s | 1.32x | 36165.2 MB | — | — |
| `subset.perturbation_norm_hvg` | `warm` | `csr-gather` | 2.23 ms | 0.20x | 0.0 MB | — | — |
| `subset.random_4096` | `warm` | `csr-gather` | >=20.000 s | 1.30x | 36167.2 MB | — | — |
| `subset.random_1000` | `warm` | `csr-gather` | >=20.000 s | 1.32x | 36167.2 MB | — | — |
| `subset.all_perturbations_sweep` | `warm` | `csr-gather` | 15.572 s | 0.27x | 223.6 MB | — | — |
| `storage.ingest_chunks` | `warm` | `csr-h5ad` | 155.948 s | 1.12x | 60654.8 MB | — | — |
| `storage.footprint_and_open` | `warm` | `csr-h5ad` | 56.709 s | 1.20x | 0.0 MB | — | — |
| `storage.footprint_and_open` | `cold` | `csr-h5ad` | 56.718 s | 1.20x | 0.0 MB | amp=0.50x | — |
| `batch.epoch_hvg_256` | `warm` | `csr-h5ad` | >=217919.033 s | 5449.31x | 36200.6 MB | — | — |
| `batch.epoch_hvg_256` | `cold` | `csr-h5ad` | >=217868.148 s | 5448.04x | 36169.3 MB | amp=0.50x | — |
| `batch.epoch_all_4096` | `warm` | `csr-h5ad` | >=1012.475 s | 0.13x | 295.1 MB | — | — |
| `batch.epoch_all_4096` | `cold` | `csr-h5ad` | >=1014.954 s | 0.13x | 295.1 MB | amp=0.19x | — |
| `batch.perturbation_sets` | `warm` | `csr-h5ad` | >=27892.858 s | 1298.94x | 36171.1 MB | — | — |
| `subset.sample_block` | `warm` | `csr-h5ad` | 13.258 s | 0.66x | 429.4 MB | — | — |
| `subset.sample_block` | `cold` | `csr-h5ad` | >=20.000 s | 1.00x | 264.9 MB | — | — |
| `subset.cluster_raw` | `warm` | `csr-h5ad` | 13.750 s | 0.86x | 695.8 MB | — | — |
| `subset.cluster_raw` | `cold` | `csr-h5ad` | >=20.000 s | 1.26x | 434.5 MB | — | — |
| `subset.cluster_norm_hvg` | `warm` | `csr-h5ad` | >=20.000 s | 37.00x | 36169.2 MB | — | — |
| `subset.cluster_norm_hvg` | `cold` | `csr-h5ad` | >=20.000 s | 37.00x | 36113.9 MB | — | — |
| `subset.perturbation_raw` | `warm` | `csr-h5ad` | 386.3 ms | 0.03x | 0.0 MB | — | — |
| `subset.perturbation_raw` | `cold` | `csr-h5ad` | 401.6 ms | 0.03x | 0.0 MB | amp=0.00x | — |
| `subset.perturbation_norm_hvg` | `warm` | `csr-h5ad` | >=20.000 s | 1814.51x | 36177.6 MB | — | — |
| `subset.perturbation_norm_hvg` | `cold` | `csr-h5ad` | >=20.000 s | 1814.51x | 36169.2 MB | — | — |
| `subset.random_4096` | `warm` | `csr-h5ad` | 5.035 s | 0.33x | 95.3 MB | — | — |
| `subset.random_4096` | `cold` | `csr-h5ad` | 5.051 s | 0.33x | 94.3 MB | amp=0.05x | — |
| `subset.random_1000` | `warm` | `csr-h5ad` | 1.121 s | 0.07x | 0.0 MB | — | — |
| `subset.random_1000` | `cold` | `csr-h5ad` | 1.375 s | 0.09x | 0.0 MB | amp=0.01x | — |
| `subset.all_perturbations_sweep` | `warm` | `csr-h5ad` * | >=551619.677 s | 9730.39x | 36204.3 MB | — | — |
| `storage.ingest_chunks` | `warm` | `csr-zarr` | 156.648 s | 1.13x | 60649.7 MB | — | — |
| `storage.footprint_and_open` | `warm` | `csr-zarr` | 57.695 s | 1.22x | 0.0 MB | — | — |
| `storage.footprint_and_open` | `cold` | `csr-zarr` | 57.656 s | 1.22x | 0.0 MB | amp=0.50x | — |
| `batch.epoch_hvg_256` | `warm` | `csr-zarr` | >=2218.506 s | 55.48x | 221.2 MB | — | — |
| `batch.epoch_hvg_256` | `cold` | `csr-zarr` | >=2216.336 s | 55.42x | 17.8 MB | amp=0.18x | — |
| `batch.epoch_all_4096` | `warm` | `csr-zarr` | >=2943.977 s | 0.39x | 2295.2 MB | — | — |
| `batch.epoch_all_4096` | `cold` | `csr-zarr` | >=2937.856 s | 0.39x | 937.7 MB | amp=0.22x | — |
| `batch.perturbation_sets` | `warm` | `csr-zarr` | >=1280.325 s | 59.62x | 48.3 MB | — | — |
| `subset.sample_block` | `warm` | `csr-zarr` | >=20.000 s | 1.00x | 7669.1 MB | — | — |
| `subset.sample_block` | `cold` | `csr-zarr` | >=20.000 s | 1.00x | 2768.1 MB | — | — |
| `subset.cluster_raw` | `warm` | `csr-zarr` | >=20.000 s | 1.26x | 1466.7 MB | — | — |
| `subset.cluster_raw` | `cold` | `csr-zarr` | >=20.000 s | 1.26x | 4012.5 MB | — | — |
| `subset.cluster_norm_hvg` | `warm` | `csr-zarr` | >=20.000 s | 37.00x | 547.2 MB | — | — |
| `subset.cluster_norm_hvg` | `cold` | `csr-zarr` | >=20.000 s | 37.00x | 4290.7 MB | — | — |
| `subset.perturbation_raw` | `warm` | `csr-zarr` | 15.090 s | 1.00x | 1351.6 MB | — | — |
| `subset.perturbation_raw` | `cold` | `csr-zarr` | 669.4 ms | 0.04x | 0.0 MB | amp=0.01x | — |
| `subset.perturbation_norm_hvg` | `warm` | `csr-zarr` | 674.2 ms | 61.17x | 0.0 MB | — | — |
| `subset.perturbation_norm_hvg` | `cold` | `csr-zarr` | 670.2 ms | 60.81x | 0.0 MB | amp=0.01x | — |
| `subset.random_4096` | `warm` | `csr-zarr` | 13.719 s | 0.90x | 242.2 MB | — | — |
| `subset.random_4096` | `cold` | `csr-zarr` | 13.681 s | 0.89x | 244.2 MB | amp=0.13x | — |
| `subset.random_1000` | `warm` | `csr-zarr` | 2.045 s | 0.13x | 23.9 MB | — | — |
| `subset.random_1000` | `cold` | `csr-zarr` | 2.722 s | 0.18x | 12.0 MB | amp=0.03x | — |
| `subset.all_perturbations_sweep` | `warm` | `csr-zarr` * | >=2458.915 s | 43.37x | 0.0 MB | — | — |
| `storage.ingest_chunks` | `warm` | `csc-mem` | 497.449 s | 3.59x | 61861.9 MB | — | — |
| `storage.footprint_and_open` | `warm` | `csc-mem` | 55.954 s | 1.19x | 0.0 MB | — | — |
| `batch.epoch_hvg_256` | `warm` | `csc-mem` | >=36847.106 s | 921.40x | 0.0 MB | — | — |
| `batch.epoch_all_4096` | `warm` | `csc-mem` | >=16408.590 s | 2.17x | 36381.0 MB | — | — |
| `batch.perturbation_sets` | `warm` | `csc-mem` | >=4816.465 s | 224.30x | 54.1 MB | — | — |
| `subset.sample_block` | `warm` | `csc-mem` | >=20.000 s | 1.00x | 24112.2 MB | — | — |
| `subset.cluster_raw` | `warm` | `csc-mem` | >=20.000 s | 1.26x | 36168.8 MB | — | — |
| `subset.cluster_norm_hvg` | `warm` | `csc-mem` | 12.956 s | 23.97x | 1463.9 MB | — | — |
| `subset.perturbation_raw` | `warm` | `csc-mem` | >=20.000 s | 1.32x | 24112.0 MB | — | — |
| `subset.perturbation_norm_hvg` | `warm` | `csc-mem` | 9.542 s | 865.74x | 0.0 MB | — | — |
| `subset.random_4096` | `warm` | `csc-mem` | >=20.000 s | 1.30x | 36169.1 MB | — | — |
| `subset.random_1000` | `warm` | `csc-mem` | >=20.000 s | 1.32x | 24112.3 MB | — | — |
| `subset.all_perturbations_sweep` | `warm` | `csc-mem` * | >=92925.874 s | 1639.18x | 0.0 MB | — | — |
| `storage.ingest_chunks` | `warm` | `csc-h5ad` | 463.504 s | 3.34x | 62043.0 MB | — | — |
| `storage.footprint_and_open` | `warm` | `csc-h5ad` | 56.716 s | 1.20x | 0.0 MB | — | — |
| `storage.footprint_and_open` | `cold` | `csc-h5ad` | 56.712 s | 1.20x | 0.0 MB | amp=0.50x | — |
| `batch.epoch_hvg_256` | `warm` | `csc-h5ad` | >=242010.776 s | 6051.75x | 48216.5 MB | — | — |
| `batch.epoch_hvg_256` | `cold` | `csc-h5ad` | >=241913.631 s | 6049.32x | 48177.8 MB | amp=0.50x | — |
| `batch.epoch_all_4096` | `warm` | `csc-h5ad` | >=16301.681 s | 2.15x | 36277.4 MB | — | — |
| `batch.epoch_all_4096` | `cold` | `csc-h5ad` | >=16332.700 s | 2.16x | 36266.4 MB | amp=0.50x | — |
| `batch.perturbation_sets` | `warm` | `csc-h5ad` | >=30980.824 s | 1442.74x | 48173.3 MB | — | — |
| `subset.sample_block` | `warm` | `csc-h5ad` | >=20.000 s | 1.00x | 36169.2 MB | — | — |
| `subset.sample_block` | `cold` | `csc-h5ad` | >=20.000 s | 1.00x | 36169.2 MB | — | — |
| `subset.cluster_raw` | `warm` | `csc-h5ad` | >=20.000 s | 1.26x | 36169.2 MB | — | — |
| `subset.cluster_raw` | `cold` | `csc-h5ad` | >=20.000 s | 1.26x | 36169.2 MB | — | — |
| `subset.cluster_norm_hvg` | `warm` | `csc-h5ad` | >=20.000 s | 37.00x | 36169.2 MB | — | — |
| `subset.cluster_norm_hvg` | `cold` | `csc-h5ad` | >=20.000 s | 37.00x | 36169.2 MB | — | — |
| `subset.perturbation_raw` | `warm` | `csc-h5ad` | >=20.000 s | 1.32x | 36169.2 MB | — | — |
| `subset.perturbation_raw` | `cold` | `csc-h5ad` | >=20.000 s | 1.32x | 36169.2 MB | — | — |
| `subset.perturbation_norm_hvg` | `warm` | `csc-h5ad` | >=20.000 s | 1814.51x | 36169.2 MB | — | — |
| `subset.perturbation_norm_hvg` | `cold` | `csc-h5ad` | >=20.000 s | 1814.51x | 36169.2 MB | — | — |
| `subset.random_4096` | `warm` | `csc-h5ad` | >=20.000 s | 1.30x | 36169.2 MB | — | — |
| `subset.random_4096` | `cold` | `csc-h5ad` | >=20.000 s | 1.30x | 36169.2 MB | — | — |
| `subset.random_1000` | `warm` | `csc-h5ad` | >=20.000 s | 1.32x | 36169.2 MB | — | — |
| `subset.random_1000` | `cold` | `csc-h5ad` | >=20.000 s | 1.32x | 36169.2 MB | — | — |
| `subset.all_perturbations_sweep` | `warm` | `csc-h5ad` * | >=611753.336 s | 10791.13x | 48187.7 MB | — | — |
| `storage.ingest_chunks` | `warm` | `csc-zarr` | 494.153 s | 3.56x | 62031.2 MB | — | — |
| `storage.footprint_and_open` | `warm` | `csc-zarr` | 57.646 s | 1.22x | 0.0 MB | — | — |
| `storage.footprint_and_open` | `cold` | `csc-zarr` | 57.673 s | 1.22x | 0.0 MB | amp=0.50x | — |
| `batch.epoch_hvg_256` | `warm` | `csc-zarr` | >=286876.861 s | 7173.68x | 39879.2 MB | — | — |
| `batch.epoch_hvg_256` | `cold` | `csc-zarr` | >=314066.939 s | 7853.59x | 40154.5 MB | amp=0.50x | — |
| `batch.epoch_all_4096` | `warm` | `csc-zarr` | >=19513.365 s | 2.57x | 38954.2 MB | — | — |
| `batch.epoch_all_4096` | `cold` | `csc-zarr` | >=19502.249 s | 2.57x | 38824.9 MB | amp=0.50x | — |
| `batch.perturbation_sets` | `warm` | `csc-zarr` | >=37418.565 s | 1742.54x | 39575.0 MB | — | — |
| `subset.sample_block` | `warm` | `csc-zarr` | >=20.000 s | 1.00x | 31089.6 MB | — | — |
| `subset.sample_block` | `cold` | `csc-zarr` | >=20.000 s | 1.00x | 16423.3 MB | — | — |
| `subset.cluster_raw` | `warm` | `csc-zarr` | >=20.000 s | 1.26x | 37848.8 MB | — | — |
| `subset.cluster_raw` | `cold` | `csc-zarr` | >=20.000 s | 1.26x | 2427.8 MB | — | — |
| `subset.cluster_norm_hvg` | `warm` | `csc-zarr` | >=20.000 s | 37.00x | 4591.1 MB | — | — |
| `subset.cluster_norm_hvg` | `cold` | `csc-zarr` | >=20.000 s | 37.00x | 7831.6 MB | — | — |
| `subset.perturbation_raw` | `warm` | `csc-zarr` | >=20.000 s | 1.32x | 7000.1 MB | — | — |
| `subset.perturbation_raw` | `cold` | `csc-zarr` | >=20.000 s | 1.32x | 15134.8 MB | — | — |
| `subset.perturbation_norm_hvg` | `warm` | `csc-zarr` | >=20.000 s | 1814.51x | 12851.0 MB | — | — |
| `subset.perturbation_norm_hvg` | `cold` | `csc-zarr` | >=20.000 s | 1814.51x | 14704.1 MB | — | — |
| `subset.random_4096` | `warm` | `csc-zarr` | >=20.000 s | 1.30x | 13072.8 MB | — | — |
| `subset.random_4096` | `cold` | `csc-zarr` | >=20.000 s | 1.30x | 13927.4 MB | — | — |
| `subset.random_1000` | `warm` | `csc-zarr` | >=20.000 s | 1.32x | 17759.2 MB | — | — |
| `subset.random_1000` | `cold` | `csc-zarr` | >=20.000 s | 1.32x | 15856.3 MB | — | — |
| `subset.all_perturbations_sweep` | `warm` | `csc-zarr` * | >=1038894.612 s | 18325.77x | 37853.0 MB | — | — |
| `storage.ingest_chunks` | `warm` | `bpcells-cell` | 46.574 s | 0.34x | 0.0 MB | — | — |
| `storage.footprint_and_open` | `warm` | `bpcells-cell` | 788.4 ms | 0.02x | 0.0 MB | — | — |
| `storage.footprint_and_open` | `cold` | `bpcells-cell` | 877.2 ms | 0.02x | 0.0 MB | amp=0.01x | — |
| `batch.epoch_hvg_256` | `warm` | `bpcells-cell` | >=561.354 s | 14.04x | 43.6 MB | — | — |
| `batch.epoch_hvg_256` | `cold` | `bpcells-cell` | >=562.210 s | 14.06x | 56.2 MB | amp=0.55x | — |
| `batch.epoch_all_4096` | `warm` | `bpcells-cell` | >=278.018 s | 0.04x | 682.0 MB | — | — |
| `batch.epoch_all_4096` | `cold` | `bpcells-cell` | >=548.176 s | 0.07x | 454.5 MB | amp=0.58x | — |
| `batch.perturbation_sets` | `warm` | `bpcells-cell` | >=93.513 s | 4.35x | 260.3 MB | — | — |
| `subset.sample_block` | `warm` | `bpcells-cell` | 8.976 s | 0.45x | 1692.9 MB | — | — |
| `subset.sample_block` | `cold` | `bpcells-cell` | 15.816 s | 0.79x | 1707.0 MB | amp=0.47x | — |
| `subset.cluster_raw` | `warm` | `bpcells-cell` | 13.723 s | 0.86x | 2049.0 MB | — | — |
| `subset.cluster_raw` | `cold` | `bpcells-cell` | 17.038 s | 1.07x | 2054.0 MB | amp=0.35x | — |
| `subset.cluster_norm_hvg` | `warm` | `bpcells-cell` | 2.812 s | 5.20x | 590.4 MB | — | — |
| `subset.cluster_norm_hvg` | `cold` | `bpcells-cell` | 9.026 s | 16.70x | 582.6 MB | amp=0.35x | — |
| `subset.perturbation_raw` | `warm` | `bpcells-cell` | 96.7 ms | 0.01x | 0.0 MB | — | — |
| `subset.perturbation_raw` | `cold` | `bpcells-cell` | 216.6 ms | 0.01x | 0.0 MB | amp=0.01x | — |
| `subset.perturbation_norm_hvg` | `warm` | `bpcells-cell` | 34.1 ms | 3.10x | 0.0 MB | — | — |
| `subset.perturbation_norm_hvg` | `cold` | `bpcells-cell` | 226.6 ms | 20.56x | 0.0 MB | amp=0.01x | — |
| `subset.random_4096` | `warm` | `bpcells-cell` | 4.255 s | 0.28x | 393.4 MB | — | — |
| `subset.random_4096` | `cold` | `bpcells-cell` | 3.859 s | 0.25x | 343.9 MB | amp=0.13x | — |
| `subset.random_1000` | `warm` | `bpcells-cell` | 738.6 ms | 0.05x | 0.0 MB | — | — |
| `subset.random_1000` | `cold` | `bpcells-cell` | 1.213 s | 0.08x | 12.0 MB | amp=0.05x | — |
| `subset.all_perturbations_sweep` | `warm` | `bpcells-cell` | >=561.289 s | 9.90x | 23.0 MB | — | — |
| `storage.ingest_chunks` | `warm` | `bpcells-feature` | 207.304 s | 1.49x | 16.1 MB | — | — |
| `storage.footprint_and_open` | `warm` | `bpcells-feature` | 777.3 ms | 0.02x | 0.0 MB | — | — |
| `storage.footprint_and_open` | `cold` | `bpcells-feature` | 863.1 ms | 0.02x | 0.0 MB | amp=0.02x | — |
| `batch.epoch_hvg_256` | `warm` | `bpcells-feature` | >=11614.649 s | 290.44x | 10.6 MB | — | — |
| `batch.epoch_hvg_256` | `cold` | `bpcells-feature` | >=11616.072 s | 290.47x | 65.6 MB | amp=0.45x | — |
| `batch.epoch_all_4096` | `warm` | `bpcells-feature` | >=5349.705 s | 0.71x | 591.9 MB | — | — |
| `batch.epoch_all_4096` | `cold` | `bpcells-feature` | >=5136.411 s | 0.68x | 457.3 MB | amp=1.00x | — |
| `batch.perturbation_sets` | `warm` | `bpcells-feature` | >=1381.940 s | 64.36x | 159.8 MB | — | — |
| `subset.sample_block` | `warm` | `bpcells-feature` | 15.711 s | 0.79x | 1695.4 MB | — | — |
| `subset.sample_block` | `cold` | `bpcells-feature` | 15.917 s | 0.80x | 1700.2 MB | amp=1.00x | — |
| `subset.cluster_raw` | `warm` | `bpcells-feature` | >=20.000 s | 1.26x | 3642.5 MB | — | — |
| `subset.cluster_raw` | `cold` | `bpcells-feature` | >=20.000 s | 1.26x | 3588.5 MB | — | — |
| `subset.cluster_norm_hvg` | `warm` | `bpcells-feature` | 6.753 s | 12.49x | 191.6 MB | — | — |
| `subset.cluster_norm_hvg` | `cold` | `bpcells-feature` | 7.651 s | 14.15x | 879.6 MB | amp=0.45x | — |
| `subset.perturbation_raw` | `warm` | `bpcells-feature` | 10.331 s | 0.68x | 0.0 MB | — | — |
| `subset.perturbation_raw` | `cold` | `bpcells-feature` | 10.011 s | 0.66x | 0.0 MB | amp=1.00x | — |
| `subset.perturbation_norm_hvg` | `warm` | `bpcells-feature` | 2.375 s | 215.51x | 0.0 MB | — | — |
| `subset.perturbation_norm_hvg` | `cold` | `bpcells-feature` | 4.039 s | 366.46x | 0.0 MB | amp=0.45x | — |
| `subset.random_4096` | `warm` | `bpcells-feature` | 12.147 s | 0.79x | 342.3 MB | — | — |
| `subset.random_4096` | `cold` | `bpcells-feature` | 11.757 s | 0.77x | 343.1 MB | amp=1.00x | — |
| `subset.random_1000` | `warm` | `bpcells-feature` | 9.259 s | 0.61x | 29.6 MB | — | — |
| `subset.random_1000` | `cold` | `bpcells-feature` | 10.212 s | 0.67x | 36.1 MB | amp=1.00x | — |
| `subset.all_perturbations_sweep` | `warm` | `bpcells-feature` | >=26300.413 s | 463.93x | 15.3 MB | — | — |
| `storage.ingest_chunks` | `warm` | `bpcells-cell-h5` | 48.653 s | 0.35x | 0.0 MB | — | — |
| `storage.footprint_and_open` | `warm` | `bpcells-cell-h5` | 1.550 s | 0.03x | 0.0 MB | — | — |
| `storage.footprint_and_open` | `cold` | `bpcells-cell-h5` | 1.853 s | 0.04x | 0.0 MB | amp=0.02x | — |
| `batch.epoch_hvg_256` | `warm` | `bpcells-cell-h5` | >=2943.680 s | 73.61x | 61.0 MB | — | — |
| `batch.epoch_hvg_256` | `cold` | `bpcells-cell-h5` | >=2566.974 s | 64.19x | 4.7 MB | amp=0.58x | — |
| `batch.epoch_all_4096` | `warm` | `bpcells-cell-h5` | >=1138.591 s | 0.15x | 571.7 MB | — | — |
| `batch.epoch_all_4096` | `cold` | `bpcells-cell-h5` | >=2782.470 s | 0.37x | 467.5 MB | amp=0.59x | — |
| `batch.perturbation_sets` | `warm` | `bpcells-cell-h5` | >=579.798 s | 27.00x | 157.6 MB | — | — |
| `subset.sample_block` | `warm` | `bpcells-cell-h5` | >=20.000 s | 1.00x | 1885.2 MB | — | — |
| `subset.sample_block` | `cold` | `bpcells-cell-h5` | >=20.000 s | 1.00x | 691.1 MB | — | — |
| `subset.cluster_raw` | `warm` | `bpcells-cell-h5` | >=20.000 s | 1.26x | 0.0 MB | — | — |
| `subset.cluster_raw` | `cold` | `bpcells-cell-h5` | >=20.000 s | 1.26x | 749.4 MB | — | — |
| `subset.cluster_norm_hvg` | `warm` | `bpcells-cell-h5` | >=20.000 s | 37.00x | 0.0 MB | — | — |
| `subset.cluster_norm_hvg` | `cold` | `bpcells-cell-h5` | >=20.000 s | 37.00x | 241.1 MB | — | — |
| `subset.perturbation_raw` | `warm` | `bpcells-cell-h5` | 507.5 ms | 0.03x | 0.0 MB | — | — |
| `subset.perturbation_raw` | `cold` | `bpcells-cell-h5` | 1.056 s | 0.07x | 0.0 MB | amp=0.03x | — |
| `subset.perturbation_norm_hvg` | `warm` | `bpcells-cell-h5` | 160.8 ms | 14.59x | 0.0 MB | — | — |
| `subset.perturbation_norm_hvg` | `cold` | `bpcells-cell-h5` | 1.029 s | 93.37x | 0.0 MB | amp=0.03x | — |
| `subset.random_4096` | `warm` | `bpcells-cell-h5` | 14.021 s | 0.91x | 409.6 MB | — | — |
| `subset.random_4096` | `cold` | `bpcells-cell-h5` | 14.677 s | 0.96x | 343.9 MB | amp=0.40x | — |
| `subset.random_1000` | `warm` | `bpcells-cell-h5` | 2.121 s | 0.14x | 29.6 MB | — | — |
| `subset.random_1000` | `cold` | `bpcells-cell-h5` | 4.821 s | 0.32x | 12.0 MB | amp=0.16x | — |
| `subset.all_perturbations_sweep` | `warm` | `bpcells-cell-h5` | >=2370.890 s | 41.82x | 7.6 MB | — | — |
| `storage.ingest_chunks` | `warm` | `bpcells-feature-h5` | 208.276 s | 1.50x | 16.0 MB | — | — |
| `storage.footprint_and_open` | `warm` | `bpcells-feature-h5` | 1.487 s | 0.03x | 0.0 MB | — | — |
| `storage.footprint_and_open` | `cold` | `bpcells-feature-h5` | 1.724 s | 0.04x | 0.0 MB | amp=0.03x | — |
| `batch.epoch_hvg_256` | `warm` | `bpcells-feature-h5` | >=31276.041 s | 782.09x | 36.2 MB | — | — |
| `batch.epoch_hvg_256` | `cold` | `bpcells-feature-h5` | >=31177.881 s | 779.64x | 57.3 MB | amp=0.55x | — |
| `batch.epoch_all_4096` | `warm` | `bpcells-feature-h5` | >=8880.606 s | 1.17x | 524.3 MB | — | — |
| `batch.epoch_all_4096` | `cold` | `bpcells-feature-h5` | >=10603.366 s | 1.40x | 483.0 MB | amp=0.99x | — |
| `batch.perturbation_sets` | `warm` | `bpcells-feature-h5` | >=2556.978 s | 119.08x | 89.3 MB | — | — |
| `subset.sample_block` | `warm` | `bpcells-feature-h5` | >=20.000 s | 1.00x | 1886.6 MB | — | — |
| `subset.sample_block` | `cold` | `bpcells-feature-h5` | >=20.000 s | 1.00x | 671.4 MB | — | — |
| `subset.cluster_raw` | `warm` | `bpcells-feature-h5` | >=20.000 s | 1.26x | 0.0 MB | — | — |
| `subset.cluster_raw` | `cold` | `bpcells-feature-h5` | >=20.000 s | 1.26x | 582.3 MB | — | — |
| `subset.cluster_norm_hvg` | `warm` | `bpcells-feature-h5` | 9.077 s | 16.79x | 117.1 MB | — | — |
| `subset.cluster_norm_hvg` | `cold` | `bpcells-feature-h5` | 14.424 s | 26.68x | 468.6 MB | amp=0.55x | — |
| `subset.perturbation_raw` | `warm` | `bpcells-feature-h5` | >=20.000 s | 1.32x | 0.0 MB | — | — |
| `subset.perturbation_raw` | `cold` | `bpcells-feature-h5` | >=20.000 s | 1.32x | 35.1 MB | — | — |
| `subset.perturbation_norm_hvg` | `warm` | `bpcells-feature-h5` | 6.707 s | 608.54x | 6.6 MB | — | — |
| `subset.perturbation_norm_hvg` | `cold` | `bpcells-feature-h5` | 12.354 s | 1120.79x | 0.0 MB | amp=0.55x | — |
| `subset.random_4096` | `warm` | `bpcells-feature-h5` | >=20.000 s | 1.30x | 172.6 MB | — | — |
| `subset.random_4096` | `cold` | `bpcells-feature-h5` | >=20.000 s | 1.30x | 198.5 MB | — | — |
| `subset.random_1000` | `warm` | `bpcells-feature-h5` | >=20.000 s | 1.32x | 15.1 MB | — | — |
| `subset.random_1000` | `cold` | `bpcells-feature-h5` | >=20.000 s | 1.32x | 80.9 MB | — | — |
| `subset.all_perturbations_sweep` | `warm` | `bpcells-feature-h5` | >=56788.040 s | 1001.72x | 15.1 MB | — | — |

### 2.3 Tier A — GPU Batch Loading & PyTorch Training (`gpu_loader.*`, `gpu_train.*`)

| Operation | System | Throughput (`cells/s`) | Step/Batch Median | `device B/nnz` | Peak GPU VRAM | PCIe H2D/Batch | Verified |
|---|---|---:|---:|---:|---:|---:|:---:|
| `gpu_loader.dense_hvg_256` | `csr-mem` | 107,005 | 0.24 ms | 0.00 | 3.9 MB | 2.05 MB | — |
| `gpu_loader.dense_hvg_4096` | `csr-mem` | 85,675 | 2.75 ms | 0.00 | 64.0 MB | 32.77 MB | — |
| `gpu_loader.dense_all_4096` | `csr-mem` | 51,605 | 11.13 ms | 0.00 | 257.8 MB | 135.14 MB | — |
| `gpu_loader.perturbation_sets` | `csr-mem` | 28,983 | 37.42 ms | 0.00 | 16.6 MB | 0.00 MB | — |
| `gpu_loader.sparse_csr_4096` | `csr-mem` | 13,912 | 58.97 ms | 0.00 | 200.1 MB | 0.00 MB | — |
| `gpu_loader.tokens_4096` | `csr-mem` | 21,763 | 2.83 ms | 0.00 | 48.0 MB | 33.57 MB | — |
| `gpu_train.count_vae_epoch` | `csr-mem` | 28,122 | 55.28 ms | 0.00 | 704.0 MB | 32.77 MB | — |
| `gpu_train.token_transformer` | `csr-mem` | 160 | 800.20 ms | 0.00 | 16113.6 MB | 1.05 MB | — |
| `gpu_loader.dense_hvg_256` | `cscm-h5ad` | 497,628 | 0.03 ms | 0.56 | 1697.3 MB | 0.00 MB | — |
| `gpu_loader.dense_hvg_4096` | `cscm-h5ad` | 2,732,777 | 0.94 ms | 0.56 | 1873.1 MB | 0.00 MB | — |
| `gpu_loader.dense_hvg_4096_stream` | `cscm-h5ad` | 1,547,902 | 0.78 ms | 0.00 | 215.8 MB | 7.20 MB | — |
| `gpu_loader.dense_all_4096` | `cscm-h5ad` | 1,882,593 | 1.63 ms | 0.56 | 2451.2 MB | 0.00 MB | — |
| `gpu_loader.perturbation_sets` | `cscm-h5ad` | 845,971 | 1.19 ms | 0.56 | 1702.9 MB | 0.00 MB | — |
| `gpu_loader.sparse_csr_4096` | `cscm-h5ad` | 2,146,494 | 0.03 ms | 0.56 | 2381.9 MB | 0.00 MB | — |
| `gpu_loader.tokens_4096` | `cscm-h5ad` | 2,603,250 | 0.03 ms | 0.56 | 1781.6 MB | 0.00 MB | — |
| `gpu_train.count_vae_epoch` | `cscm-h5ad` | 235,091 | 17.41 ms | 0.56 | 2528.3 MB | 0.00 MB | — |
| `gpu_train.token_transformer` | `cscm-h5ad` | 159 | 801.53 ms | 0.56 | 17882.1 MB | 0.00 MB | — |
| `gpu_loader.dense_hvg_256` | `cscm-zarr` | 491,243 | 0.03 ms | 0.56 | 1697.3 MB | 0.00 MB | — |
| `gpu_loader.dense_hvg_4096` | `cscm-zarr` | 2,653,005 | 0.97 ms | 0.56 | 1873.1 MB | 0.00 MB | — |
| `gpu_loader.dense_hvg_4096_stream` | `cscm-zarr` | 1,538,759 | 0.79 ms | 0.00 | 215.8 MB | 7.20 MB | — |
| `gpu_loader.dense_all_4096` | `cscm-zarr` | 1,866,871 | 1.67 ms | 0.56 | 2451.2 MB | 0.00 MB | — |
| `gpu_loader.perturbation_sets` | `cscm-zarr` | 856,219 | 1.21 ms | 0.56 | 1702.9 MB | 0.00 MB | — |
| `gpu_loader.sparse_csr_4096` | `cscm-zarr` | 2,101,506 | 0.03 ms | 0.56 | 2381.9 MB | 0.00 MB | — |
| `gpu_loader.tokens_4096` | `cscm-zarr` | 2,549,432 | 0.03 ms | 0.56 | 1781.6 MB | 0.00 MB | — |
| `gpu_train.count_vae_epoch` | `cscm-zarr` | 232,915 | 17.58 ms | 0.56 | 2528.3 MB | 0.00 MB | — |
| `gpu_train.token_transformer` | `cscm-zarr` | 152 | 841.84 ms | 0.56 | 17882.1 MB | 0.00 MB | — |
| `gpu_loader.dense_hvg_256` | `csr-h5ad` | 3,973 | 0.29 ms | 0.00 | 3.9 MB | 2.05 MB | — |
| `gpu_loader.dense_hvg_4096` | `csr-h5ad` | 4,092 | 2.77 ms | 0.00 | 64.0 MB | 32.77 MB | — |
| `gpu_loader.dense_all_4096` | `csr-h5ad` | 4,055 | 11.06 ms | 0.00 | 257.8 MB | 135.14 MB | — |
| `gpu_train.count_vae_epoch` | `csr-h5ad` | 4,069 | 1055.91 ms | 0.00 | 704.0 MB | 32.77 MB | — |

### 2.4 Tier B — Tie-Breakers (`curation.*`, `stats.*`, `linalg.*`, `transforms.*`, `de.*`)

| Operation | Mode | System | Median Time | vs `csr-mem` | Peak Working RAM | Key Diagnostic / Guardrail | Verified |
|---|---:|---|---:|---:|---:|---|:---:|
| `curation.shuffle_subset_80pct` | `warm` | `csr-mem` | >=180.000 s | 1.00x | 87296.3 MB | ram=87296.3MB<=2048MB | — |
| `curation.concat_8_shards_union` | `warm` | `csr-mem` | >=180.000 s | 1.00x | 44192.6 MB | ram=44192.6MB<=2048MB | — |
| `curation.sort_by_condition` | `warm` | `csr-mem` | >=180.000 s | 1.00x | 72109.7 MB | ram=72109.7MB<=2048MB | — |
| `stats.grouped_all_perturbations` | `warm` | `csr-mem` | >=20.000 s | 1.00x | 27161.9 MB | — | — |
| `linalg.spmm_right_all_64` | `warm` | `csr-mem` | >=20.000 s | 1.00x | 24603.1 MB | R/L=1.00, norm/raw=1.00x | — |
| `linalg.spmm_left_all_64` | `warm` | `csr-mem` | >=20.000 s | 1.00x | 24845.2 MB | R/L=1.00 | — |
| `linalg.spmm_left_subset_0p1pct` | `warm` | `csr-mem` | 147.1 ms | 1.00x | 19.9 MB | prop=0.007 | — |
| `linalg.spmm_left_subset_cluster` | `warm` | `csr-mem` | 1.518 s | 1.00x | 477.3 MB | prop=0.076 | — |
| `linalg.pca_hvg_50` | `warm` | `csr-mem` | >=20.000 s | 1.00x | 9009.3 MB | — | — |
| `linalg.pathway_scores_512` | `warm` | `csr-mem` | >=20.000 s | 1.00x | 6.8 MB | — | — |
| `transforms.tfidf_spmm_64` | `warm` | `csr-mem` | >=20.000 s | 1.00x | 24601.1 MB | — | — |
| `transforms.tfidf_pca_50` | `warm` | `csr-mem` | >=20.000 s | 1.00x | 9009.1 MB | — | — |
| `transforms.control_subtract_spmm_64` | `warm` | `csr-mem` | >=20.000 s | 1.00x | 24601.1 MB | — | — |
| `transforms.control_subtract_batch_hvg` | `warm` | `csr-mem` | 736.1 ms | 1.00x | 0.0 MB | producer=699.0 ms | — |
| `transforms.zscore_spmm_64` | `warm` | `csr-mem` | >=20.000 s | 1.00x | 24601.1 MB | — | — |
| `transforms.zscore_batch_hvg` | `warm` | `csr-mem` | 732.1 ms | 1.00x | 0.0 MB | producer=702.5 ms, scale_hvg=7629 MB | — |
| `curation.shuffle_subset_80pct` | `warm` | `cscm-h5ad` | 6.135 s | 0.03x | 3023.1 MB | ram=3023.1MB<=2048MB | — |
| `curation.concat_8_shards_union` | `warm` | `cscm-h5ad` | 16.603 s | 0.09x | 4804.0 MB | ram=4804.0MB<=2048MB | — |
| `curation.sort_by_condition` | `warm` | `cscm-h5ad` | 7.297 s | 0.04x | 1669.9 MB | ram=1669.9MB<=2048MB | — |
| `stats.subset_0p1pct_raw` | `warm` | `cscm-h5ad` | 7.72 ms | 0.18x | 2.5 MB | prop=0.002 | — |
| `stats.subset_0p1pct_norm` | `warm` | `cscm-h5ad` | 7.71 ms | 0.22x | 0.0 MB | prop=0.006 | — |
| `stats.subset_cluster_norm` | `warm` | `cscm-h5ad` | 91.3 ms | 0.07x | 0.0 MB | prop=0.074 | — |
| `stats.grouped_all_perturbations` | `warm` | `cscm-h5ad` | 5.054 s | 0.25x | 1860.9 MB | — | — |
| `linalg.spmm_right_all_64` | `warm` | `cscm-h5ad` | 3.040 s | 0.15x | 0.1 MB | R/L=0.93, norm/raw=1.09x | — |
| `linalg.spmm_left_all_64` | `warm` | `cscm-h5ad` | 3.257 s | 0.16x | 0.0 MB | R/L=0.93 | — |
| `linalg.spmm_left_subset_0p1pct` | `warm` | `cscm-h5ad` | 8.77 ms | 0.06x | 0.0 MB | prop=0.003 | — |
| `linalg.spmm_left_subset_cluster` | `warm` | `cscm-h5ad` | 44.3 ms | 0.03x | 0.0 MB | prop=0.014 | — |
| `linalg.pca_hvg_50` | `warm` | `cscm-h5ad` | 14.380 s | 0.72x | 393.5 MB | — | — |
| `linalg.pathway_scores_512` | `warm` | `cscm-h5ad` | >=20.000 s | 1.00x | 3434.3 MB | — | — |
| `transforms.tfidf_spmm_64` | `warm` | `cscm-h5ad` | 10.854 s | 0.54x | 0.0 MB | — | — |
| `transforms.tfidf_pca_50` | `warm` | `cscm-h5ad` | >=20.000 s | 1.00x | 377.8 MB | — | — |
| `transforms.control_subtract_pert_means` | `warm` | `cscm-h5ad` | 7.208 s | 0.36x | 2477.4 MB | — | — |
| `transforms.control_subtract_spmm_64` | `warm` | `cscm-h5ad` | 5.558 s | 0.28x | 1220.9 MB | — | — |
| `transforms.control_subtract_batch_hvg` | `warm` | `cscm-h5ad` | 288.0 ms | 0.39x | 0.0 MB | producer=258.7 ms | — |
| `transforms.control_subtract_batch_hvg` | `cold` | `cscm-h5ad` | 4.961 s | 6.74x | 0.0 MB | amp=0.06x | — |
| `transforms.zscore_spmm_64` | `warm` | `cscm-h5ad` | 5.586 s | 0.28x | 1220.7 MB | — | — |
| `transforms.zscore_batch_hvg` | `warm` | `cscm-h5ad` | 310.4 ms | 0.42x | 0.0 MB | producer=284.2 ms | — |
| `transforms.zscore_batch_hvg` | `cold` | `cscm-h5ad` | 4.999 s | 6.83x | 0.0 MB | amp=0.06x | — |
| `de.wilcoxon_cluster_vs_rest` | `warm` | `cscm-h5ad` | 32.424 s | 0.84x | 1117.7 MB | ram=1117.7MB<=2048MB | — |
| `de.wilcoxon_pert_vs_control` | `warm` | `cscm-h5ad` | 33.874 s | 0.44x | 1098.6 MB | ram=1098.6MB<=2048MB | — |
| `de.wilcoxon_pert_vs_rest` | `warm` | `cscm-h5ad` | 32.097 s | 0.38x | 1056.7 MB | ram=1056.7MB<=2048MB | — |
| `curation.shuffle_subset_80pct` | `warm` | `cscm-zarr` | 6.322 s | 0.04x | 3067.6 MB | ram=3067.6MB<=2048MB | — |
| `curation.concat_8_shards_union` | `warm` | `cscm-zarr` | 16.786 s | 0.09x | 4796.7 MB | ram=4796.7MB<=2048MB | — |
| `curation.sort_by_condition` | `warm` | `cscm-zarr` | 6.815 s | 0.04x | 1673.7 MB | ram=1673.7MB<=2048MB | — |
| `stats.subset_0p1pct_raw` | `warm` | `cscm-zarr` | 7.41 ms | 0.17x | 0.0 MB | prop=0.002 | — |
| `stats.subset_0p1pct_norm` | `warm` | `cscm-zarr` | 7.69 ms | 0.22x | 0.0 MB | prop=0.006 | — |
| `stats.subset_cluster_norm` | `warm` | `cscm-zarr` | 90.7 ms | 0.07x | 0.0 MB | prop=0.074 | — |
| `stats.grouped_all_perturbations` | `warm` | `cscm-zarr` | 5.076 s | 0.25x | 1862.1 MB | — | — |
| `linalg.spmm_right_all_64` | `warm` | `cscm-zarr` | 3.045 s | 0.15x | 0.0 MB | R/L=0.94, norm/raw=1.09x | — |
| `linalg.spmm_left_all_64` | `warm` | `cscm-zarr` | 3.243 s | 0.16x | 0.0 MB | R/L=0.94 | — |
| `linalg.spmm_left_subset_0p1pct` | `warm` | `cscm-zarr` | 8.46 ms | 0.06x | 0.0 MB | prop=0.003 | — |
| `linalg.spmm_left_subset_cluster` | `warm` | `cscm-zarr` | 44.0 ms | 0.03x | 0.0 MB | prop=0.014 | — |
| `linalg.pca_hvg_50` | `warm` | `cscm-zarr` | 14.476 s | 0.72x | 378.3 MB | — | — |
| `linalg.pathway_scores_512` | `warm` | `cscm-zarr` | >=20.000 s | 1.00x | 3744.5 MB | — | — |
| `transforms.tfidf_spmm_64` | `warm` | `cscm-zarr` | 10.837 s | 0.54x | 0.0 MB | — | — |
| `transforms.tfidf_pca_50` | `warm` | `cscm-zarr` | 18.999 s | 0.95x | 380.7 MB | — | — |
| `transforms.control_subtract_pert_means` | `warm` | `cscm-zarr` | 7.167 s | 0.36x | 2480.5 MB | — | — |
| `transforms.control_subtract_spmm_64` | `warm` | `cscm-zarr` | 5.648 s | 0.28x | 1222.6 MB | — | — |
| `transforms.control_subtract_batch_hvg` | `warm` | `cscm-zarr` | 277.2 ms | 0.38x | 0.0 MB | producer=256.2 ms | — |
| `transforms.control_subtract_batch_hvg` | `cold` | `cscm-zarr` | >=32.522 s | 44.18x | 0.8 MB | amp=1.00x | — |
| `transforms.zscore_spmm_64` | `warm` | `cscm-zarr` | 5.646 s | 0.28x | 1220.7 MB | — | — |
| `transforms.zscore_batch_hvg` | `warm` | `cscm-zarr` | 309.9 ms | 0.42x | 0.0 MB | producer=287.7 ms | — |
| `transforms.zscore_batch_hvg` | `cold` | `cscm-zarr` | >=33.740 s | 46.09x | 0.0 MB | amp=1.00x | — |
| `de.wilcoxon_cluster_vs_rest` | `warm` | `cscm-zarr` | 32.650 s | 0.84x | 1108.0 MB | ram=1108.0MB<=2048MB | — |
| `de.wilcoxon_pert_vs_control` | `warm` | `cscm-zarr` | 33.947 s | 0.44x | 1098.6 MB | ram=1098.6MB<=2048MB | — |
| `de.wilcoxon_pert_vs_rest` | `warm` | `cscm-zarr` | 32.195 s | 0.38x | 1058.1 MB | ram=1058.1MB<=2048MB | — |
| `transforms.control_subtract_batch_hvg` | `warm` | `csr-gather` | 173.7 ms | 0.24x | 0.0 MB | producer=148.3 ms | — |
| `transforms.zscore_batch_hvg` | `warm` | `csr-gather` | 185.3 ms | 0.25x | 0.0 MB | producer=159.4 ms, scale_hvg=7629 MB | — |
| `curation.shuffle_subset_80pct` | `warm` | `csr-h5ad` | 270.561 s | 1.50x | 48284.7 MB | ram=48284.7MB<=2048MB | — |
| `curation.concat_8_shards_union` | `warm` | `csr-h5ad` | 103.107 s | 0.57x | 668.7 MB | ram=668.7MB<=2048MB | — |
| `curation.sort_by_condition` | `warm` | `csr-h5ad` | >=180.000 s | 1.00x | 20909.1 MB | ram=20909.1MB<=2048MB | — |
| `stats.subset_0p1pct_raw` | `warm` | `csr-h5ad` | 833.0 ms | 19.43x | 78.1 MB | prop=0.042 | — |
| `stats.subset_0p1pct_norm` | `warm` | `csr-h5ad` | 42.0 ms | 1.21x | 0.0 MB | prop=0.013 | — |
| `stats.subset_cluster_norm` | `warm` | `csr-h5ad` | 642.9 ms | 0.51x | 825.7 MB | prop=0.203 | — |
| `stats.grouped_all_perturbations` | `warm` | `csr-h5ad` | >=20.000 s | 1.00x | 21206.5 MB | — | — |
| `linalg.spmm_right_all_64` | `warm` | `csr-h5ad` | >=20.000 s | 1.00x | 24603.2 MB | R/L=1.00, norm/raw=1.00x | — |
| `linalg.spmm_left_all_64` | `warm` | `csr-h5ad` | >=20.000 s | 1.00x | 24845.4 MB | R/L=1.00 | — |
| `linalg.spmm_left_subset_0p1pct` | `warm` | `csr-h5ad` | 137.3 ms | 0.93x | 0.0 MB | prop=0.007 | — |
| `linalg.spmm_left_subset_cluster` | `warm` | `csr-h5ad` | 3.154 s | 2.08x | 1017.0 MB | prop=0.158 | — |
| `linalg.pca_hvg_50` | `warm` | `csr-h5ad` | >=20.000 s | 1.00x | 9009.3 MB | — | — |
| `linalg.pathway_scores_512` | `warm` | `csr-h5ad` | >=20.000 s | 1.00x | 7.4 MB | — | — |
| `transforms.tfidf_spmm_64` | `warm` | `csr-h5ad` | >=20.000 s | 1.00x | 24601.1 MB | — | — |
| `transforms.tfidf_pca_50` | `warm` | `csr-h5ad` | >=20.000 s | 1.00x | 9009.1 MB | — | — |
| `transforms.control_subtract_pert_means` | `warm` | `csr-h5ad` * | 6.082 s | 0.30x | 3149.6 MB | naive_dense=33.0 GB | — |
| `transforms.control_subtract_spmm_64` | `warm` | `csr-h5ad` | >=20.000 s | 1.00x | 24601.1 MB | — | — |
| `transforms.control_subtract_batch_hvg` | `warm` | `csr-h5ad` | >=1820.302 s | 2472.97x | 36167.3 MB | — | — |
| `transforms.control_subtract_batch_hvg` | `cold` | `csr-h5ad` | >=3567.449 s | 4846.56x | 36167.3 MB | amp=0.50x | — |
| `transforms.zscore_spmm_64` | `warm` | `csr-h5ad` | >=20.000 s | 1.00x | 24601.1 MB | — | — |
| `transforms.zscore_batch_hvg` | `warm` | `csr-h5ad` | >=1189.276 s | 1624.48x | 36167.2 MB | scale_hvg=7629 MB | — |
| `transforms.zscore_batch_hvg` | `cold` | `csr-h5ad` | >=3566.899 s | 4872.19x | 36167.3 MB | amp=0.50x, scale_hvg=7629 MB | — |
| `de.wilcoxon_cluster_vs_rest` | `warm` | `csr-h5ad` | 38.793 s | 1.00x | 12830.2 MB | ram=12830.2MB<=2048MB | — |
| `de.wilcoxon_pert_vs_control` | `warm` | `csr-h5ad` | 77.280 s | 1.00x | 4619.4 MB | ram=4619.4MB<=2048MB | — |
| `de.wilcoxon_pert_vs_rest` | `warm` | `csr-h5ad` | 84.157 s | 0.99x | 48132.1 MB | ram=48132.1MB<=2048MB | — |
| `curation.shuffle_subset_80pct` | `warm` | `csr-zarr` | >=180.000 s | 1.00x | 6164.4 MB | ram=6164.4MB<=2048MB | — |
| `curation.concat_8_shards_union` | `warm` | `csr-zarr` | 101.748 s | 0.57x | 603.5 MB | ram=603.5MB<=2048MB | — |
| `curation.sort_by_condition` | `warm` | `csr-zarr` | >=180.000 s | 1.00x | 34136.5 MB | ram=34136.5MB<=2048MB | — |
| `stats.subset_0p1pct_raw` | `warm` | `csr-zarr` | 562.7 ms | 13.13x | 80.0 MB | prop=0.028 | — |
| `stats.subset_0p1pct_norm` | `warm` | `csr-zarr` | 40.9 ms | 1.18x | 0.1 MB | prop=0.055 | — |
| `stats.subset_cluster_norm` | `warm` | `csr-zarr` | 658.3 ms | 0.52x | 826.3 MB | prop=0.880 | — |
| `stats.grouped_all_perturbations` | `warm` | `csr-zarr` | >=20.000 s | 1.00x | 27173.2 MB | — | — |
| `linalg.spmm_right_all_64` | `warm` | `csr-zarr` | >=20.000 s | 1.00x | 24603.1 MB | R/L=1.00, norm/raw=1.00x | — |
| `linalg.spmm_left_all_64` | `warm` | `csr-zarr` | >=20.000 s | 1.00x | 24845.2 MB | R/L=1.00 | — |
| `linalg.spmm_left_subset_0p1pct` | `warm` | `csr-zarr` | 139.8 ms | 0.95x | 0.0 MB | prop=0.007 | — |
| `linalg.spmm_left_subset_cluster` | `warm` | `csr-zarr` | 3.265 s | 2.15x | 1029.8 MB | prop=0.163 | — |
| `linalg.pca_hvg_50` | `warm` | `csr-zarr` | >=20.000 s | 1.00x | 9009.2 MB | — | — |
| `linalg.pathway_scores_512` | `warm` | `csr-zarr` | >=20.000 s | 1.00x | 4.6 MB | — | — |
| `transforms.tfidf_spmm_64` | `warm` | `csr-zarr` | >=20.000 s | 1.00x | 24601.6 MB | — | — |
| `transforms.tfidf_pca_50` | `warm` | `csr-zarr` | >=20.000 s | 1.00x | 9009.5 MB | — | — |
| `transforms.control_subtract_pert_means` | `warm` | `csr-zarr` * | 6.925 s | 0.35x | 3217.9 MB | naive_dense=33.0 GB | — |
| `transforms.control_subtract_spmm_64` | `warm` | `csr-zarr` | >=20.000 s | 1.00x | 24600.8 MB | — | — |
| `transforms.control_subtract_batch_hvg` | `warm` | `csr-zarr` | 17.632 s | 23.95x | 284.9 MB | producer=16.998 s | — |
| `transforms.control_subtract_batch_hvg` | `cold` | `csr-zarr` | >=36.064 s | 48.99x | 15.7 MB | amp=0.18x | — |
| `transforms.zscore_spmm_64` | `warm` | `csr-zarr` | >=20.000 s | 1.00x | 24601.1 MB | — | — |
| `transforms.zscore_batch_hvg` | `warm` | `csr-zarr` | 16.931 s | 23.13x | 0.0 MB | producer=16.885 s, scale_hvg=7629 MB | — |
| `transforms.zscore_batch_hvg` | `cold` | `csr-zarr` | >=36.006 s | 49.18x | 1.8 MB | amp=0.18x, scale_hvg=7629 MB | — |
| `de.wilcoxon_cluster_vs_rest` | `warm` | `csr-zarr` | 38.671 s | 1.00x | 12858.2 MB | ram=12858.2MB<=2048MB | — |
| `de.wilcoxon_pert_vs_control` | `warm` | `csr-zarr` | 77.733 s | 1.00x | 3855.1 MB | ram=3855.1MB<=2048MB | — |
| `de.wilcoxon_pert_vs_rest` | `warm` | `csr-zarr` | 85.735 s | 1.01x | 48918.7 MB | ram=48918.7MB<=2048MB | — |
| `curation.shuffle_subset_80pct` | `warm` | `csc-mem` | 187.185 s | 1.04x | 94084.9 MB | ram=94084.9MB<=2048MB | — |
| `curation.concat_8_shards_union` | `warm` | `csc-mem` * | 115.631 s | 0.64x | 87160.9 MB | ram=87160.9MB<=2048MB | — |
| `curation.sort_by_condition` | `warm` | `csc-mem` | >=180.000 s | 1.00x | 72338.8 MB | ram=72338.8MB<=2048MB | — |
| `stats.subset_0p1pct_raw` | `warm` | `csc-mem` | 9.842 s | 229.62x | 0.1 MB | prop=0.492 | — |
| `stats.subset_0p1pct_norm` | `warm` | `csc-mem` | 9.435 s | 271.96x | 11.4 MB | prop=6.054 | — |
| `stats.subset_cluster_norm` | `warm` | `csc-mem` | 12.607 s | 10.03x | 2097.0 MB | prop=8.089 | — |
| `stats.grouped_all_perturbations` | `warm` | `csc-mem` | >=20.000 s | 1.00x | 27191.1 MB | — | — |
| `linalg.spmm_right_all_64` | `warm` | `csc-mem` | >=20.000 s | 1.00x | 24601.1 MB | R/L=1.00, norm/raw=1.00x | — |
| `linalg.spmm_left_all_64` | `warm` | `csc-mem` | >=20.000 s | 1.00x | 24603.1 MB | R/L=1.00 | — |
| `linalg.spmm_left_subset_0p1pct` | `warm` | `csc-mem` | 10.203 s | 69.35x | 36.2 MB | prop=0.510 | — |
| `linalg.spmm_left_subset_cluster` | `warm` | `csc-mem` | 17.597 s | 11.59x | 1807.0 MB | prop=0.880 | — |
| `linalg.pca_hvg_50` | `warm` | `csc-mem` | >=20.000 s | 1.00x | 18018.3 MB | — | — |
| `linalg.pathway_scores_512` | `warm` | `csc-mem` | >=20.000 s | 1.00x | 0.0 MB | — | — |
| `transforms.tfidf_spmm_64` | `warm` | `csc-mem` | >=20.000 s | 1.00x | 24601.1 MB | — | — |
| `transforms.tfidf_pca_50` | `warm` | `csc-mem` | >=20.000 s | 1.00x | 18018.3 MB | — | — |
| `transforms.control_subtract_pert_means` | `warm` | `csc-mem` * | 12.431 s | 0.62x | 3119.1 MB | naive_dense=33.0 GB | — |
| `transforms.control_subtract_spmm_64` | `warm` | `csc-mem` | >=20.000 s | 1.00x | 24601.1 MB | — | — |
| `transforms.control_subtract_batch_hvg` | `warm` | `csc-mem` | >=589.054 s | 800.26x | 0.0 MB | — | — |
| `transforms.zscore_spmm_64` | `warm` | `csc-mem` | >=20.000 s | 1.00x | 24601.1 MB | — | — |
| `transforms.zscore_batch_hvg` | `warm` | `csc-mem` | >=591.534 s | 808.00x | 0.0 MB | scale_hvg=7629 MB | — |
| `de.wilcoxon_cluster_vs_rest` | `warm` | `csc-mem` | 50.892 s | 1.32x | 25272.2 MB | ram=25272.2MB<=2048MB | — |
| `de.wilcoxon_pert_vs_control` | `warm` | `csc-mem` | 90.966 s | 1.17x | 14985.1 MB | ram=14985.1MB<=2048MB | — |
| `de.wilcoxon_pert_vs_rest` | `warm` | `csc-mem` | 107.457 s | 1.27x | 60138.6 MB | ram=60138.6MB<=2048MB | — |
| `curation.shuffle_subset_80pct` | `warm` | `csc-h5ad` | >=180.000 s | 1.00x | 65009.0 MB | ram=65009.0MB<=2048MB | — |
| `curation.concat_8_shards_union` | `warm` | `csc-h5ad` * | 116.745 s | 0.65x | 85212.2 MB | ram=85212.2MB<=2048MB | — |
| `curation.sort_by_condition` | `warm` | `csc-h5ad` | >=180.000 s | 1.00x | 72338.7 MB | ram=72338.7MB<=2048MB | — |
| `stats.subset_0p1pct_raw` | `warm` | `csc-h5ad` | 9.898 s | 230.93x | 15.3 MB | prop=0.495 | — |
| `stats.subset_0p1pct_norm` | `warm` | `csc-h5ad` | 9.378 s | 270.33x | 60.0 MB | prop=5.446 | — |
| `stats.subset_cluster_norm` | `warm` | `csc-h5ad` | 12.475 s | 9.93x | 1525.2 MB | prop=7.244 | — |
| `stats.grouped_all_perturbations` | `warm` | `csc-h5ad` | >=20.000 s | 1.00x | 27160.7 MB | — | — |
| `linalg.spmm_right_all_64` | `warm` | `csc-h5ad` | >=20.000 s | 1.00x | 24602.5 MB | R/L=1.00, norm/raw=1.00x | — |
| `linalg.spmm_left_all_64` | `warm` | `csc-h5ad` | >=20.000 s | 1.00x | 24843.7 MB | R/L=1.00 | — |
| `linalg.spmm_left_subset_0p1pct` | `warm` | `csc-h5ad` | 9.408 s | 63.95x | 0.0 MB | prop=0.470 | — |
| `linalg.spmm_left_subset_cluster` | `warm` | `csc-h5ad` | 16.098 s | 10.60x | 1599.7 MB | prop=0.805 | — |
| `linalg.pca_hvg_50` | `warm` | `csc-h5ad` | >=20.000 s | 1.00x | 18018.3 MB | — | — |
| `linalg.pathway_scores_512` | `warm` | `csc-h5ad` | >=20.000 s | 1.00x | 1.7 MB | — | — |
| `transforms.tfidf_spmm_64` | `warm` | `csc-h5ad` | >=20.000 s | 1.00x | 24601.1 MB | — | — |
| `transforms.tfidf_pca_50` | `warm` | `csc-h5ad` | >=20.000 s | 1.00x | 18018.3 MB | — | — |
| `transforms.control_subtract_pert_means` | `warm` | `csc-h5ad` * | 12.843 s | 0.64x | 3130.9 MB | naive_dense=33.0 GB | — |
| `transforms.control_subtract_spmm_64` | `warm` | `csc-h5ad` | >=20.000 s | 1.00x | 24601.1 MB | — | — |
| `transforms.control_subtract_batch_hvg` | `warm` | `csc-h5ad` | >=2171.387 s | 2949.94x | 48179.4 MB | — | — |
| `transforms.control_subtract_batch_hvg` | `cold` | `csc-h5ad` | >=3958.665 s | 5378.05x | 48177.8 MB | amp=0.50x | — |
| `transforms.zscore_spmm_64` | `warm` | `csc-h5ad` | >=20.000 s | 1.00x | 24601.1 MB | — | — |
| `transforms.zscore_batch_hvg` | `warm` | `csc-h5ad` | >=1570.861 s | 2145.71x | 48177.8 MB | scale_hvg=7629 MB | — |
| `transforms.zscore_batch_hvg` | `cold` | `csc-h5ad` | >=3958.430 s | 5407.00x | 48179.0 MB | amp=0.50x, scale_hvg=7629 MB | — |
| `de.wilcoxon_cluster_vs_rest` | `warm` | `csc-h5ad` | 51.895 s | 1.34x | 25283.4 MB | ram=25283.4MB<=2048MB | — |
| `de.wilcoxon_pert_vs_control` | `warm` | `csc-h5ad` | 91.749 s | 1.18x | 14962.9 MB | ram=14962.9MB<=2048MB | — |
| `de.wilcoxon_pert_vs_rest` | `warm` | `csc-h5ad` | 112.662 s | 1.33x | 60075.3 MB | ram=60075.3MB<=2048MB | — |
| `curation.shuffle_subset_80pct` | `warm` | `csc-zarr` | >=180.000 s | 1.00x | 65251.1 MB | ram=65251.1MB<=2048MB | — |
| `curation.concat_8_shards_union` | `warm` | `csc-zarr` | >=180.000 s | 1.00x | 99257.0 MB | ram=99257.0MB<=2048MB | — |
| `curation.sort_by_condition` | `warm` | `csc-zarr` | >=180.000 s | 1.00x | 72336.7 MB | ram=72336.7MB<=2048MB | — |
| `stats.subset_0p1pct_raw` | `warm` | `csc-zarr` | 10.329 s | 240.97x | 5.6 MB | prop=0.516 | — |
| `stats.subset_0p1pct_norm` | `warm` | `csc-zarr` | 9.969 s | 287.35x | 16.5 MB | prop=5.581 | — |
| `stats.subset_cluster_norm` | `warm` | `csc-zarr` | 12.444 s | 9.90x | 1140.9 MB | prop=6.967 | — |
| `stats.grouped_all_perturbations` | `warm` | `csc-zarr` | >=20.000 s | 1.00x | 27183.9 MB | — | — |
| `linalg.spmm_right_all_64` | `warm` | `csc-zarr` | >=20.000 s | 1.00x | 24603.0 MB | R/L=1.00, norm/raw=1.00x | — |
| `linalg.spmm_left_all_64` | `warm` | `csc-zarr` | >=20.000 s | 1.00x | 24605.1 MB | R/L=1.00 | — |
| `linalg.spmm_left_subset_0p1pct` | `warm` | `csc-zarr` | 9.733 s | 66.16x | 32.4 MB | prop=0.487 | — |
| `linalg.spmm_left_subset_cluster` | `warm` | `csc-zarr` | 14.308 s | 9.43x | 828.2 MB | prop=0.715 | — |
| `linalg.pca_hvg_50` | `warm` | `csc-zarr` | >=20.000 s | 1.00x | 18018.3 MB | — | — |
| `linalg.pathway_scores_512` | `warm` | `csc-zarr` | >=20.000 s | 1.00x | 0.1 MB | — | — |
| `transforms.tfidf_spmm_64` | `warm` | `csc-zarr` | >=20.000 s | 1.00x | 24601.1 MB | — | — |
| `transforms.tfidf_pca_50` | `warm` | `csc-zarr` | >=20.000 s | 1.00x | 18018.3 MB | — | — |
| `transforms.control_subtract_pert_means` | `warm` | `csc-zarr` * | 12.868 s | 0.64x | 3164.3 MB | naive_dense=33.0 GB | — |
| `transforms.control_subtract_spmm_64` | `warm` | `csc-zarr` | >=20.000 s | 1.00x | 24601.1 MB | — | — |
| `transforms.control_subtract_batch_hvg` | `warm` | `csc-zarr` | >=3346.760 s | 4546.74x | 42299.1 MB | — | — |
| `transforms.control_subtract_batch_hvg` | `cold` | `csc-zarr` | >=4890.956 s | 6644.61x | 40156.1 MB | amp=0.50x | — |
| `transforms.zscore_spmm_64` | `warm` | `csc-zarr` | >=20.000 s | 1.00x | 24601.1 MB | — | — |
| `transforms.zscore_batch_hvg` | `warm` | `csc-zarr` | >=3008.622 s | 4109.61x | 41453.3 MB | scale_hvg=7629 MB | — |
| `transforms.zscore_batch_hvg` | `cold` | `csc-zarr` | >=4788.332 s | 6540.60x | 39865.8 MB | amp=0.50x, scale_hvg=7629 MB | — |
| `de.wilcoxon_cluster_vs_rest` | `warm` | `csc-zarr` | 52.337 s | 1.35x | 25304.0 MB | ram=25304.0MB<=2048MB | — |
| `de.wilcoxon_pert_vs_control` | `warm` | `csc-zarr` | 91.602 s | 1.18x | 15016.4 MB | ram=15016.4MB<=2048MB | — |
| `de.wilcoxon_pert_vs_rest` | `warm` | `csc-zarr` | 110.901 s | 1.31x | 59982.5 MB | ram=59982.5MB<=2048MB | — |
| `curation.shuffle_subset_80pct` | `warm` | `bpcells-cell` | 66.275 s | 0.37x | 12.3 MB | ram=12.3MB<=2048MB | — |
| `curation.concat_8_shards_union` | `warm` | `bpcells-cell` * | 44.481 s | 0.25x | 42192.9 MB | ram=42192.9MB<=2048MB | — |
| `curation.sort_by_condition` | `warm` | `bpcells-cell` | 60.540 s | 0.34x | 113.7 MB | ram=113.7MB<=2048MB | — |
| `stats.subset_0p1pct_raw` | `warm` | `bpcells-cell` | 71.7 ms | 1.67x | 0.0 MB | prop=0.009 | — |
| `stats.subset_0p1pct_norm` | `warm` | `bpcells-cell` | 126.0 ms | 3.63x | 0.0 MB | prop=0.018 | — |
| `stats.subset_cluster_norm` | `warm` | `bpcells-cell` | 1.913 s | 1.52x | 0.0 MB | prop=0.267 | — |
| `stats.grouped_all_perturbations` | `warm` | `bpcells-cell` | >=20.000 s | 1.00x | 2091.5 MB | — | — |
| `linalg.spmm_right_all_64` | `warm` | `bpcells-cell` | 15.282 s | 0.76x | 2008.2 MB | R/L=0.76, norm/raw=1.34x | — |
| `linalg.spmm_left_all_64` | `warm` | `bpcells-cell` | >=20.000 s | 1.00x | 1877.5 MB | R/L=0.76 | — |
| `linalg.spmm_left_subset_0p1pct` | `warm` | `bpcells-cell` | 262.7 ms | 1.79x | 0.0 MB | prop=0.013 | — |
| `linalg.spmm_left_subset_cluster` | `warm` | `bpcells-cell` | 3.715 s | 2.45x | 0.0 MB | prop=0.186 | — |
| `linalg.pca_hvg_50` | `warm` | `bpcells-cell` | >=20.000 s | 1.00x | 688.5 MB | — | — |
| `linalg.pathway_scores_512` | `warm` | `bpcells-cell` | >=20.000 s | 1.00x | 68.4 MB | — | — |
| `transforms.tfidf_spmm_64` | `warm` | `bpcells-cell` | 14.939 s | 0.75x | 1021.5 MB | — | — |
| `transforms.tfidf_pca_50` | `warm` | `bpcells-cell` | >=20.000 s | 1.00x | 827.3 MB | — | — |
| `transforms.control_subtract_pert_means` | `warm` | `bpcells-cell` | >=20.000 s | 1.00x | 0.0 MB | — | — |
| `transforms.control_subtract_spmm_64` | `warm` | `bpcells-cell` | >=20.000 s | 1.00x | 0.0 MB | — | — |
| `transforms.control_subtract_batch_hvg` | `warm` | `bpcells-cell` | 5.467 s | 7.43x | 0.0 MB | — | — |
| `transforms.control_subtract_batch_hvg` | `cold` | `bpcells-cell` | 13.624 s | 18.51x | 73.4 MB | amp=0.30x | — |
| `transforms.zscore_spmm_64` | `warm` | `bpcells-cell` | >=20.000 s | 1.00x | 996.1 MB | — | — |
| `transforms.zscore_batch_hvg` | `warm` | `bpcells-cell` | 5.559 s | 7.59x | 0.0 MB | — | — |
| `transforms.zscore_batch_hvg` | `cold` | `bpcells-cell` | 13.792 s | 18.84x | 73.4 MB | amp=0.30x | — |
| `de.wilcoxon_cluster_vs_rest` | `warm` | `bpcells-cell` * | >=44681.841 s | 1155.98x | 4920.0 MB | ram=4920.0MB<=2048MB | — |
| `de.wilcoxon_pert_vs_control` | `warm` | `bpcells-cell` * | >=1333370.130 s | 17189.44x | 9269.0 MB | ram=9269.0MB<=2048MB | — |
| `de.wilcoxon_pert_vs_rest` | `warm` | `bpcells-cell` * | >=36384.701 s | 429.68x | 5620.5 MB | ram=5620.5MB<=2048MB | — |
| `curation.shuffle_subset_80pct` | `warm` | `bpcells-feature` | >=180.000 s | 1.00x | 4.6 MB | ram=4.6MB<=2048MB | — |
| `stats.subset_0p1pct_raw` | `warm` | `csr-mem` | 42.9 ms | 1.00x | 31.2 MB | prop=0.002 | — |
| `stats.subset_0p1pct_norm` | `warm` | `csr-mem` | 34.7 ms | 1.00x | 4.2 MB | prop=0.013 | — |
| `stats.subset_cluster_norm` | `warm` | `csr-mem` | 1.257 s | 1.00x | 1654.8 MB | prop=0.479 | — |
| `transforms.control_subtract_pert_means` | `warm` | `csr-mem` | >=20.000 s | 1.00x | 12262.9 MB | — | — |
| `de.wilcoxon_cluster_vs_rest` | `warm` | `csr-mem` | 38.653 s | 1.00x | 12843.4 MB | ram=12843.4MB<=2048MB | — |
| `de.wilcoxon_pert_vs_control` | `warm` | `csr-mem` | 77.569 s | 1.00x | 3906.7 MB | ram=3906.7MB<=2048MB | — |
| `de.wilcoxon_pert_vs_rest` | `warm` | `csr-mem` | 84.679 s | 1.00x | 48860.2 MB | ram=48860.2MB<=2048MB | — |
| `curation.concat_8_shards_union` | `warm` | `bpcells-feature` | >=180.000 s | 1.00x | 0.0 MB | ram=0.0MB<=2048MB | — |
| `curation.sort_by_condition` | `warm` | `bpcells-feature` | >=180.000 s | 1.00x | 0.0 MB | ram=0.0MB<=2048MB | — |
| `stats.subset_0p1pct_raw` | `warm` | `bpcells-feature` | 1.303 s | 30.41x | 0.0 MB | prop=0.158 | — |
| `stats.subset_0p1pct_norm` | `warm` | `bpcells-feature` | 1.415 s | 40.79x | 253.5 MB | prop=0.113 | — |
| `stats.subset_cluster_norm` | `warm` | `bpcells-feature` | 2.193 s | 1.75x | 36.1 MB | prop=0.176 | — |
| `stats.grouped_all_perturbations` | `warm` | `bpcells-feature` | >=20.000 s | 1.00x | 3522.0 MB | — | — |
| `linalg.spmm_right_all_64` | `warm` | `bpcells-feature` | >=20.000 s | 1.00x | 7472.9 MB | R/L=1.00, norm/raw=1.00x | — |
| `linalg.spmm_left_all_64` | `warm` | `bpcells-feature` | >=20.000 s | 1.00x | 1464.9 MB | R/L=1.00 | — |
| `linalg.spmm_left_subset_0p1pct` | `warm` | `bpcells-feature` | 1.530 s | 10.40x | 0.0 MB | prop=0.077 | — |
| `linalg.spmm_left_subset_cluster` | `warm` | `bpcells-feature` | 2.335 s | 1.54x | 48.7 MB | prop=0.117 | — |
| `linalg.pca_hvg_50` | `warm` | `bpcells-feature` | >=20.000 s | 1.00x | 5329.2 MB | — | — |
| `linalg.pathway_scores_512` | `warm` | `bpcells-feature` | >=20.000 s | 1.00x | 64.4 MB | — | — |
| `transforms.tfidf_spmm_64` | `warm` | `bpcells-feature` | >=20.000 s | 1.00x | 12262.9 MB | — | — |
| `transforms.tfidf_pca_50` | `warm` | `bpcells-feature` | >=20.000 s | 1.00x | 12258.9 MB | — | — |
| `transforms.control_subtract_pert_means` | `warm` | `bpcells-feature` | >=20.000 s | 1.00x | 12258.9 MB | — | — |
| `transforms.control_subtract_spmm_64` | `warm` | `bpcells-feature` | >=20.000 s | 1.00x | 12262.9 MB | — | — |
| `transforms.control_subtract_batch_hvg` | `warm` | `bpcells-feature` | >=156.597 s | 212.75x | 32752.8 MB | — | — |
| `transforms.control_subtract_batch_hvg` | `cold` | `bpcells-feature` | >=169.594 s | 230.40x | 71.1 MB | amp=0.45x | — |
| `transforms.zscore_spmm_64` | `warm` | `bpcells-feature` | >=20.000 s | 1.00x | 8936.7 MB | — | — |
| `transforms.zscore_batch_hvg` | `warm` | `bpcells-feature` | >=156.404 s | 213.64x | 0.0 MB | — | — |
| `transforms.zscore_batch_hvg` | `cold` | `bpcells-feature` | >=166.869 s | 227.93x | 61.1 MB | amp=0.45x | — |
| `de.wilcoxon_cluster_vs_rest` | `warm` | `bpcells-feature` * | >=29236.455 s | 756.38x | 4943.8 MB | ram=4943.8MB<=2048MB | — |
| `de.wilcoxon_pert_vs_control` | `warm` | `bpcells-feature` * | >=1361924.188 s | 17557.55x | 9237.7 MB | ram=9237.7MB<=2048MB | — |
| `de.wilcoxon_pert_vs_rest` | `warm` | `bpcells-feature` * | >=26152.273 s | 308.84x | 5618.3 MB | ram=5618.3MB<=2048MB | — |
| `curation.shuffle_subset_80pct` | `warm` | `bpcells-cell-h5` | >=180.000 s | 1.00x | 0.0 MB | ram=0.0MB<=2048MB | — |
| `curation.concat_8_shards_union` | `warm` | `bpcells-cell-h5` | >=180.000 s | 1.00x | 0.0 MB | ram=0.0MB<=2048MB | — |
| `curation.sort_by_condition` | `warm` | `bpcells-cell-h5` | >=180.000 s | 1.00x | 0.0 MB | ram=0.0MB<=2048MB | — |
| `stats.subset_0p1pct_raw` | `warm` | `bpcells-cell-h5` | 623.7 ms | 14.55x | 0.0 MB | prop=0.031 | — |
| `stats.subset_0p1pct_norm` | `warm` | `bpcells-cell-h5` | 650.5 ms | 18.75x | 0.0 MB | prop=0.033 | — |
| `stats.subset_cluster_norm` | `warm` | `bpcells-cell-h5` | 12.740 s | 10.14x | 0.0 MB | prop=0.637 | — |
| `stats.grouped_all_perturbations` | `warm` | `bpcells-cell-h5` | >=20.000 s | 1.00x | 1946.7 MB | — | — |
| `linalg.spmm_right_all_64` | `warm` | `bpcells-cell-h5` | >=20.000 s | 1.00x | 0.0 MB | R/L=1.00, norm/raw=1.00x | — |
| `linalg.spmm_left_all_64` | `warm` | `bpcells-cell-h5` | >=20.000 s | 1.00x | 1464.9 MB | R/L=1.00 | — |
| `linalg.spmm_left_subset_0p1pct` | `warm` | `bpcells-cell-h5` | 2.215 s | 15.05x | 0.0 MB | prop=0.111 | — |
| `linalg.spmm_left_subset_cluster` | `warm` | `bpcells-cell-h5` | 18.215 s | 12.00x | 0.0 MB | prop=0.911 | — |
| `linalg.pca_hvg_50` | `warm` | `bpcells-cell-h5` | >=20.000 s | 1.00x | 677.4 MB | — | — |
| `linalg.pathway_scores_512` | `warm` | `bpcells-cell-h5` | >=20.000 s | 1.00x | 64.4 MB | — | — |
| `transforms.tfidf_spmm_64` | `warm` | `bpcells-cell-h5` | >=20.000 s | 1.00x | 0.0 MB | — | — |
| `transforms.tfidf_pca_50` | `warm` | `bpcells-cell-h5` | >=20.000 s | 1.00x | 0.0 MB | — | — |
| `transforms.control_subtract_pert_means` | `warm` | `bpcells-cell-h5` | >=20.000 s | 1.00x | 0.0 MB | — | — |
| `transforms.control_subtract_spmm_64` | `warm` | `bpcells-cell-h5` | >=20.000 s | 1.00x | 0.0 MB | — | — |
| `transforms.control_subtract_batch_hvg` | `warm` | `bpcells-cell-h5` | 15.698 s | 21.33x | 0.0 MB | — | — |
| `transforms.control_subtract_batch_hvg` | `cold` | `bpcells-cell-h5` | >=44.545 s | 60.52x | 0.0 MB | amp=0.56x | — |
| `transforms.zscore_spmm_64` | `warm` | `bpcells-cell-h5` | >=20.000 s | 1.00x | 377.4 MB | — | — |
| `transforms.zscore_batch_hvg` | `warm` | `bpcells-cell-h5` | 18.007 s | 24.60x | 0.0 MB | — | — |
| `transforms.zscore_batch_hvg` | `cold` | `bpcells-cell-h5` | >=43.288 s | 59.13x | 0.0 MB | amp=0.57x | — |
| `de.wilcoxon_cluster_vs_rest` | `warm` | `bpcells-cell-h5` * | >=54640.226 s | 1413.61x | 4925.6 MB | ram=4925.6MB<=2048MB | — |
| `de.wilcoxon_pert_vs_control` | `warm` | `bpcells-cell-h5` * | >=1420754.381 s | 18315.97x | 7924.0 MB | ram=7924.0MB<=2048MB | — |
| `de.wilcoxon_pert_vs_rest` | `warm` | `bpcells-cell-h5` * | >=53304.925 s | 629.50x | 4381.1 MB | ram=4381.1MB<=2048MB | — |
| `curation.shuffle_subset_80pct` | `warm` | `bpcells-feature-h5` | >=180.000 s | 1.00x | 7.6 MB | ram=7.6MB<=2048MB | — |
| `curation.concat_8_shards_union` | `warm` | `bpcells-feature-h5` | >=180.000 s | 1.00x | 0.0 MB | ram=0.0MB<=2048MB | — |
| `curation.sort_by_condition` | `warm` | `bpcells-feature-h5` | >=180.000 s | 1.00x | 0.0 MB | ram=0.0MB<=2048MB | — |
| `stats.subset_0p1pct_raw` | `warm` | `bpcells-feature-h5` | 13.203 s | 308.03x | 14.9 MB | prop=0.660 | — |
| `stats.subset_0p1pct_norm` | `warm` | `bpcells-feature-h5` | 13.462 s | 388.06x | 273.9 MB | prop=0.673 | — |
| `stats.subset_cluster_norm` | `warm` | `bpcells-feature-h5` | 14.162 s | 11.27x | 67.1 MB | prop=0.708 | — |
| `stats.grouped_all_perturbations` | `warm` | `bpcells-feature-h5` | >=20.000 s | 1.00x | 3554.0 MB | — | — |
| `linalg.spmm_right_all_64` | `warm` | `bpcells-feature-h5` | >=20.000 s | 1.00x | 7610.7 MB | R/L=1.00, norm/raw=1.00x | — |
| `linalg.spmm_left_all_64` | `warm` | `bpcells-feature-h5` | >=20.000 s | 1.00x | 1452.9 MB | R/L=1.00 | — |
| `linalg.spmm_left_subset_0p1pct` | `warm` | `bpcells-feature-h5` | >=20.000 s | 135.94x | 15.1 MB | prop=1.000 | — |
| `linalg.spmm_left_subset_cluster` | `warm` | `bpcells-feature-h5` | >=20.000 s | 13.18x | 44.8 MB | prop=1.000 | — |
| `linalg.pca_hvg_50` | `warm` | `bpcells-feature-h5` | >=20.000 s | 1.00x | 7.8 MB | — | — |
| `linalg.pathway_scores_512` | `warm` | `bpcells-feature-h5` | >=20.000 s | 1.00x | 64.4 MB | — | — |
| `transforms.tfidf_spmm_64` | `warm` | `bpcells-feature-h5` | >=20.000 s | 1.00x | 11053.1 MB | — | — |
| `transforms.tfidf_pca_50` | `warm` | `bpcells-feature-h5` | >=20.000 s | 1.00x | 11052.9 MB | — | — |
| `transforms.control_subtract_pert_means` | `warm` | `bpcells-feature-h5` | >=20.000 s | 1.00x | 11053.8 MB | — | — |
| `transforms.control_subtract_spmm_64` | `warm` | `bpcells-feature-h5` | >=20.000 s | 1.00x | 11053.7 MB | — | — |
| `transforms.control_subtract_batch_hvg` | `warm` | `bpcells-feature-h5` | >=260.169 s | 353.45x | 32754.7 MB | — | — |
| `transforms.control_subtract_batch_hvg` | `cold` | `bpcells-feature-h5` | >=433.414 s | 588.81x | 0.0 MB | amp=0.55x | — |
| `transforms.zscore_spmm_64` | `warm` | `bpcells-feature-h5` | >=20.000 s | 1.00x | 8952.3 MB | — | — |
| `transforms.zscore_batch_hvg` | `warm` | `bpcells-feature-h5` | >=265.400 s | 362.52x | 0.0 MB | — | — |
| `transforms.zscore_batch_hvg` | `cold` | `bpcells-feature-h5` | >=435.185 s | 594.44x | 0.0 MB | amp=0.55x | — |
| `de.wilcoxon_cluster_vs_rest` | `warm` | `bpcells-feature-h5` * | >=30079.882 s | 778.21x | 4883.5 MB | ram=4883.5MB<=2048MB | — |
| `de.wilcoxon_pert_vs_control` | `warm` | `bpcells-feature-h5` * | >=1414312.261 s | 18232.92x | 7996.5 MB | ram=7996.5MB<=2048MB | — |
| `de.wilcoxon_pert_vs_rest` | `warm` | `bpcells-feature-h5` * | >=27609.397 s | 326.05x | 4383.7 MB | ram=4383.7MB<=2048MB | — |

### 2.5 Tier C — Guardrails (`storage.materialize_normalized`, `transforms.raw_spmm_64`, `stats.*`, `feature_read.*`)

| Operation | Mode | System | Median Time | vs `csr-mem` | Peak Working RAM | Key Diagnostic / Guardrail | Verified |
|---|---:|---|---:|---:|---:|---|:---:|
| `storage.materialize_normalized` | `warm` | `csr-mem` | 194.451 s | 1.00x | 72396.3 MB | eager_float32_copy | — |
| `subset.all_obs_norm_hvg` | `warm` | `csr-mem` | >=20.000 s | 1.00x | 9032.0 MB | — | — |
| `stats.full_qc_raw` | `warm` | `csr-mem` | >=20.000 s | 1.00x | 24110.2 MB | — | — |
| `stats.grouped_clusters` | `warm` | `csr-mem` | >=20.000 s | 1.00x | 27195.6 MB | — | — |
| `linalg.spmm_left_hvg_64` | `warm` | `csr-mem` | >=20.000 s | 1.00x | 9009.1 MB | — | — |
| `transforms.raw_spmm_64` | `warm` | `csr-mem` | >=20.000 s | 1.00x | 11061.9 MB | norm/raw=1.00x | — |
| `feature_read.single_high` | `warm` | `csr-mem` | 7.932 s | 1.00x | 0.0 MB | warm=7.932s<=0.250s | — |
| `feature_read.single_med` | `warm` | `csr-mem` | 7.883 s | 1.00x | 0.0 MB | warm=7.883s<=0.250s | — |
| `feature_read.single_low` | `warm` | `csr-mem` | 7.871 s | 1.00x | 0.0 MB | warm=7.871s<=0.250s | — |
| `feature_read.markers_64_dense_norm` | `warm` | `csr-mem` | 9.663 s | 1.00x | 197.1 MB | warm=9.663s<=1.000s | — |
| `feature_read.markers_64_sparse_raw` | `warm` | `csr-mem` | >=20.000 s | 1.00x | 36139.3 MB | warm=20.000s<=1.000s | — |
| `storage.materialize_normalized` | `warm` | `cscm-h5ad` | 0.00 ms | 0.00x | 0.0 MB | lazy_on_the_fly | — |
| `subset.all_obs_norm_hvg` | `warm` | `cscm-h5ad` | 4.619 s | 0.23x | 0.0 MB | — | — |
| `subset.all_obs_norm_hvg` | `cold` | `cscm-h5ad` | 8.301 s | 0.42x | 1710.5 MB | amp=1.00x | — |
| `stats.full_qc_raw` | `warm` | `cscm-h5ad` | 3.788 s | 0.19x | 0.0 MB | — | — |
| `stats.full_qc_raw` | `cold` | `cscm-h5ad` | 7.421 s | 0.37x | 1693.4 MB | amp=1.00x | — |
| `stats.full_mean_var_norm` | `warm` | `cscm-h5ad` | 1.229 s | 0.47x | 0.0 MB | — | — |
| `stats.grouped_clusters` | `warm` | `cscm-h5ad` | 1.635 s | 0.08x | 0.0 MB | — | — |
| `stats.grouped_markers_64` | `warm` | `cscm-h5ad` | 1.544 s | 0.13x | 0.0 MB | — | — |
| `linalg.spmm_left_hvg_64` | `warm` | `cscm-h5ad` | 3.342 s | 0.17x | 0.0 MB | — | — |
| `transforms.raw_spmm_64` | `warm` | `cscm-h5ad` | 2.778 s | 0.14x | 0.0 MB | norm/raw=1.09x | — |
| `feature_read.single_high` | `warm` | `cscm-h5ad` | 621.4 ms | 0.08x | 0.0 MB | warm=0.621s<=0.250s | — |
| `feature_read.single_high` | `cold` | `cscm-h5ad` | 4.292 s | 0.54x | 1710.2 MB | amp=1.00x, cold=4.292s<=1.000s | — |
| `feature_read.single_med` | `warm` | `cscm-h5ad` | 624.8 ms | 0.08x | 0.0 MB | warm=0.625s<=0.250s | — |
| `feature_read.single_med` | `cold` | `cscm-h5ad` | 4.293 s | 0.54x | 1709.0 MB | amp=1.00x, cold=4.293s<=1.000s | — |
| `feature_read.single_low` | `warm` | `cscm-h5ad` | 627.9 ms | 0.08x | 0.0 MB | warm=0.628s<=0.250s | — |
| `feature_read.single_low` | `cold` | `cscm-h5ad` | 4.311 s | 0.55x | 1708.2 MB | amp=1.00x, cold=4.311s<=1.000s | — |
| `feature_read.markers_64_dense_norm` | `warm` | `cscm-h5ad` | 1.201 s | 0.12x | 0.0 MB | warm=1.201s<=1.000s | — |
| `feature_read.markers_64_dense_norm` | `cold` | `cscm-h5ad` | 4.877 s | 0.50x | 1711.0 MB | amp=1.00x, cold=4.877s<=2.500s | — |
| `feature_read.markers_64_sparse_raw` | `warm` | `cscm-h5ad` | 1.580 s | 0.08x | 0.0 MB | warm=1.580s<=1.000s | — |
| `feature_read.markers_64_sparse_raw` | `cold` | `cscm-h5ad` | 5.257 s | 0.26x | 1708.1 MB | amp=1.00x, cold=5.257s<=2.500s | — |
| `storage.materialize_normalized` | `warm` | `cscm-zarr` | 0.00 ms | 0.00x | 0.0 MB | lazy_on_the_fly | — |
| `subset.all_obs_norm_hvg` | `warm` | `cscm-zarr` | 4.620 s | 0.23x | 0.0 MB | — | — |
| `subset.all_obs_norm_hvg` | `cold` | `cscm-zarr` | 7.951 s | 0.40x | 1658.9 MB | amp=1.00x | — |
| `stats.full_qc_raw` | `warm` | `cscm-zarr` | 3.696 s | 0.18x | 0.0 MB | — | — |
| `stats.full_qc_raw` | `cold` | `cscm-zarr` | 7.016 s | 0.35x | 1664.4 MB | amp=1.00x | — |
| `stats.full_mean_var_norm` | `warm` | `cscm-zarr` | 1.233 s | 0.47x | 0.0 MB | — | — |
| `stats.grouped_clusters` | `warm` | `cscm-zarr` | 1.631 s | 0.08x | 0.0 MB | — | — |
| `stats.grouped_markers_64` | `warm` | `cscm-zarr` | 1.509 s | 0.13x | 0.0 MB | — | — |
| `linalg.spmm_left_hvg_64` | `warm` | `cscm-zarr` | 3.296 s | 0.16x | 0.0 MB | — | — |
| `transforms.raw_spmm_64` | `warm` | `cscm-zarr` | 2.789 s | 0.14x | 0.0 MB | norm/raw=1.09x | — |
| `feature_read.single_high` | `warm` | `cscm-zarr` | 598.3 ms | 0.08x | 0.0 MB | warm=0.598s<=0.250s | — |
| `feature_read.single_high` | `cold` | `cscm-zarr` | 3.903 s | 0.49x | 1683.5 MB | amp=1.00x, cold=3.903s<=1.000s | — |
| `feature_read.single_med` | `warm` | `cscm-zarr` | 606.4 ms | 0.08x | 0.0 MB | warm=0.606s<=0.250s | — |
| `feature_read.single_med` | `cold` | `cscm-zarr` | 3.925 s | 0.50x | 1666.7 MB | amp=1.00x, cold=3.925s<=1.000s | — |
| `feature_read.single_low` | `warm` | `cscm-zarr` | 607.3 ms | 0.08x | 0.0 MB | warm=0.607s<=0.250s | — |
| `feature_read.single_low` | `cold` | `cscm-zarr` | 3.906 s | 0.50x | 1666.7 MB | amp=1.00x, cold=3.906s<=1.000s | — |
| `feature_read.markers_64_dense_norm` | `warm` | `cscm-zarr` | 1.183 s | 0.12x | 0.0 MB | warm=1.183s<=1.000s | — |
| `feature_read.markers_64_dense_norm` | `cold` | `cscm-zarr` | 4.469 s | 0.46x | 1670.3 MB | amp=1.00x, cold=4.469s<=2.500s | — |
| `feature_read.markers_64_sparse_raw` | `warm` | `cscm-zarr` | 1.569 s | 0.08x | 0.0 MB | warm=1.569s<=1.000s | — |
| `feature_read.markers_64_sparse_raw` | `cold` | `cscm-zarr` | 4.870 s | 0.24x | 1686.6 MB | amp=1.00x, cold=4.870s<=2.500s | — |
| `storage.materialize_normalized` | `warm` | `csr-gather` | 160.226 s | 0.82x | 72334.1 MB | eager_float32_copy | — |
| `subset.all_obs_norm_hvg` | `warm` | `csr-gather` | 1.192 s | 0.06x | 0.0 MB | — | — |
| `storage.materialize_normalized` | `warm` | `csr-h5ad` | 188.459 s | 0.97x | 72405.7 MB | eager_float32_copy | — |
| `subset.all_obs_norm_hvg` | `warm` | `csr-h5ad` | >=20.000 s | 1.00x | 36232.3 MB | — | — |
| `subset.all_obs_norm_hvg` | `cold` | `csr-h5ad` | >=20.000 s | 1.00x | 36168.2 MB | — | — |
| `stats.full_qc_raw` | `warm` | `csr-h5ad` | >=20.000 s | 1.00x | 21164.1 MB | — | — |
| `stats.full_qc_raw` | `cold` | `csr-h5ad` | >=20.000 s | 1.00x | 36268.8 MB | — | — |
| `stats.full_mean_var_norm` | `warm` | `csr-h5ad` | 3.166 s | 1.21x | 56.8 MB | — | — |
| `stats.grouped_clusters` | `warm` | `csr-h5ad` | >=20.000 s | 1.00x | 27177.5 MB | — | — |
| `stats.grouped_markers_64` | `warm` | `csr-h5ad` | 12.196 s | 1.02x | 466.9 MB | — | — |
| `linalg.spmm_left_hvg_64` | `warm` | `csr-h5ad` | >=20.000 s | 1.00x | 9009.1 MB | — | — |
| `transforms.raw_spmm_64` | `warm` | `csr-h5ad` | >=20.000 s | 1.00x | 11019.0 MB | norm/raw=1.00x | — |
| `feature_read.single_high` | `warm` | `csr-h5ad` | >=20.000 s | 2.52x | 36169.2 MB | warm=20.000s<=0.250s | — |
| `feature_read.single_high` | `cold` | `csr-h5ad` | >=20.000 s | 2.52x | 36169.2 MB | cold=20.000s<=1.000s | — |
| `feature_read.single_med` | `warm` | `csr-h5ad` | >=20.000 s | 2.54x | 36169.2 MB | warm=20.000s<=0.250s | — |
| `feature_read.single_med` | `cold` | `csr-h5ad` | >=20.000 s | 2.54x | 36169.2 MB | cold=20.000s<=1.000s | — |
| `feature_read.single_low` | `warm` | `csr-h5ad` | >=20.000 s | 2.54x | 36169.2 MB | warm=20.000s<=0.250s | — |
| `feature_read.single_low` | `cold` | `csr-h5ad` | >=20.000 s | 2.54x | 36169.2 MB | cold=20.000s<=1.000s | — |
| `feature_read.markers_64_dense_norm` | `warm` | `csr-h5ad` | >=20.000 s | 2.07x | 36169.2 MB | warm=20.000s<=1.000s | — |
| `feature_read.markers_64_dense_norm` | `cold` | `csr-h5ad` | >=20.000 s | 2.07x | 36169.2 MB | cold=20.000s<=2.500s | — |
| `feature_read.markers_64_sparse_raw` | `warm` | `csr-h5ad` | >=20.000 s | 1.00x | 36169.2 MB | warm=20.000s<=1.000s | — |
| `feature_read.markers_64_sparse_raw` | `cold` | `csr-h5ad` | >=20.000 s | 1.00x | 36169.2 MB | cold=20.000s<=2.500s | — |
| `storage.materialize_normalized` | `warm` | `csr-zarr` | 160.578 s | 0.83x | 82657.6 MB | eager_float32_copy | — |
| `subset.all_obs_norm_hvg` | `warm` | `csr-zarr` | >=20.000 s | 1.00x | 22337.1 MB | — | — |
| `subset.all_obs_norm_hvg` | `cold` | `csr-zarr` | >=20.000 s | 1.00x | 14482.8 MB | — | — |
| `stats.full_qc_raw` | `warm` | `csr-zarr` | >=20.000 s | 1.00x | 48225.2 MB | — | — |
| `stats.full_qc_raw` | `cold` | `csr-zarr` | >=20.000 s | 1.00x | 15254.6 MB | — | — |
| `stats.full_mean_var_norm` | `warm` | `csr-zarr` | 748.0 ms | 0.29x | 0.0 MB | — | — |
| `stats.grouped_clusters` | `warm` | `csr-zarr` | >=20.000 s | 1.00x | 27172.6 MB | — | — |
| `stats.grouped_markers_64` | `warm` | `csr-zarr` | 10.001 s | 0.84x | 443.5 MB | — | — |
| `linalg.spmm_left_hvg_64` | `warm` | `csr-zarr` | >=20.000 s | 1.00x | 9009.3 MB | — | — |
| `transforms.raw_spmm_64` | `warm` | `csr-zarr` | >=20.000 s | 1.00x | 10694.8 MB | norm/raw=1.00x | — |
| `feature_read.single_high` | `warm` | `csr-zarr` | >=20.000 s | 2.52x | 30757.3 MB | warm=20.000s<=0.250s | — |
| `feature_read.single_high` | `cold` | `csr-zarr` | >=20.000 s | 2.52x | 14928.9 MB | cold=20.000s<=1.000s | — |
| `feature_read.single_med` | `warm` | `csr-zarr` | >=20.000 s | 2.54x | 35255.0 MB | warm=20.000s<=0.250s | — |
| `feature_read.single_med` | `cold` | `csr-zarr` | >=20.000 s | 2.54x | 5448.4 MB | cold=20.000s<=1.000s | — |
| `feature_read.single_low` | `warm` | `csr-zarr` | >=20.000 s | 2.54x | 16496.1 MB | warm=20.000s<=0.250s | — |
| `feature_read.single_low` | `cold` | `csr-zarr` | >=20.000 s | 2.54x | 15725.7 MB | cold=20.000s<=1.000s | — |
| `feature_read.markers_64_dense_norm` | `warm` | `csr-zarr` | >=20.000 s | 2.07x | 33040.5 MB | warm=20.000s<=1.000s | — |
| `feature_read.markers_64_dense_norm` | `cold` | `csr-zarr` | >=20.000 s | 2.07x | 3588.3 MB | cold=20.000s<=2.500s | — |
| `feature_read.markers_64_sparse_raw` | `warm` | `csr-zarr` | >=20.000 s | 1.00x | 19821.2 MB | warm=20.000s<=1.000s | — |
| `feature_read.markers_64_sparse_raw` | `cold` | `csr-zarr` | >=20.000 s | 1.00x | 9069.3 MB | cold=20.000s<=2.500s | — |
| `storage.materialize_normalized` | `warm` | `csc-mem` | 164.317 s | 0.85x | 72339.4 MB | eager_float32_copy | — |
| `subset.all_obs_norm_hvg` | `warm` | `csc-mem` | >=20.000 s | 1.00x | 12017.6 MB | — | — |
| `stats.full_qc_raw` | `warm` | `csc-mem` | >=20.000 s | 1.00x | 24112.8 MB | — | — |
| `stats.full_mean_var_norm` | `warm` | `csc-mem` | 1.558 s | 0.59x | 30.5 MB | — | — |
| `stats.grouped_clusters` | `warm` | `csc-mem` | >=20.000 s | 1.00x | 27185.6 MB | — | — |
| `stats.grouped_markers_64` | `warm` | `csc-mem` | 3.358 s | 0.28x | 487.2 MB | — | — |
| `linalg.spmm_left_hvg_64` | `warm` | `csc-mem` | >=20.000 s | 1.00x | 12500.5 MB | — | — |
| `transforms.raw_spmm_64` | `warm` | `csc-mem` | >=20.000 s | 1.00x | 24602.3 MB | norm/raw=1.00x | — |
| `feature_read.single_high` | `warm` | `csc-mem` | 568.0 ms | 0.07x | 0.0 MB | warm=0.568s<=0.250s | — |
| `feature_read.single_med` | `warm` | `csc-mem` | 566.9 ms | 0.07x | 0.0 MB | warm=0.567s<=0.250s | — |
| `feature_read.single_low` | `warm` | `csc-mem` | 563.7 ms | 0.07x | 0.0 MB | warm=0.564s<=0.250s | — |
| `feature_read.markers_64_dense_norm` | `warm` | `csc-mem` | 793.0 ms | 0.08x | 193.5 MB | warm=0.793s<=1.000s | — |
| `feature_read.markers_64_sparse_raw` | `warm` | `csc-mem` | >=20.000 s | 1.00x | 24112.5 MB | warm=20.000s<=1.000s | — |
| `storage.materialize_normalized` | `warm` | `csc-h5ad` | 216.171 s | 1.11x | 72147.9 MB | eager_float32_copy | — |
| `subset.all_obs_norm_hvg` | `warm` | `csc-h5ad` | >=20.000 s | 1.00x | 45251.5 MB | — | — |
| `subset.all_obs_norm_hvg` | `cold` | `csc-h5ad` | >=20.000 s | 1.00x | 36169.2 MB | — | — |
| `stats.full_qc_raw` | `warm` | `csc-h5ad` | >=20.000 s | 1.00x | 23581.2 MB | — | — |
| `stats.full_qc_raw` | `cold` | `csc-h5ad` | >=20.000 s | 1.00x | 36174.1 MB | — | — |
| `stats.full_mean_var_norm` | `warm` | `csc-h5ad` | 1.722 s | 0.66x | 52.6 MB | — | — |
| `stats.grouped_clusters` | `warm` | `csc-h5ad` | >=20.000 s | 1.00x | 27158.3 MB | — | — |
| `stats.grouped_markers_64` | `warm` | `csc-h5ad` | 3.668 s | 0.31x | 425.6 MB | — | — |
| `linalg.spmm_left_hvg_64` | `warm` | `csc-h5ad` | >=20.000 s | 1.00x | 12500.5 MB | — | — |
| `transforms.raw_spmm_64` | `warm` | `csc-h5ad` | >=20.000 s | 1.00x | 12270.2 MB | norm/raw=1.00x | — |
| `feature_read.single_high` | `warm` | `csc-h5ad` | 579.3 ms | 0.07x | 0.0 MB | warm=0.579s<=0.250s | — |
| `feature_read.single_high` | `cold` | `csc-h5ad` | 589.8 ms | 0.07x | 0.0 MB | amp=0.00x, cold=0.590s<=1.000s | — |
| `feature_read.single_med` | `warm` | `csc-h5ad` | 571.2 ms | 0.07x | 0.0 MB | warm=0.571s<=0.250s | — |
| `feature_read.single_med` | `cold` | `csc-h5ad` | 573.9 ms | 0.07x | 0.0 MB | amp=0.00x, cold=0.574s<=1.000s | — |
| `feature_read.single_low` | `warm` | `csc-h5ad` | 568.3 ms | 0.07x | 0.0 MB | warm=0.568s<=0.250s | — |
| `feature_read.single_low` | `cold` | `csc-h5ad` | 583.9 ms | 0.07x | 0.0 MB | amp=0.00x, cold=0.584s<=1.000s | — |
| `feature_read.markers_64_dense_norm` | `warm` | `csc-h5ad` | 1.443 s | 0.15x | 193.4 MB | warm=1.443s<=1.000s | — |
| `feature_read.markers_64_dense_norm` | `cold` | `csc-h5ad` | 1.435 s | 0.15x | 193.5 MB | amp=0.01x, cold=1.435s<=2.500s | — |
| `feature_read.markers_64_sparse_raw` | `warm` | `csc-h5ad` | 1.371 s | 0.07x | 196.6 MB | warm=1.371s<=1.000s | — |
| `feature_read.markers_64_sparse_raw` | `cold` | `csc-h5ad` | 1.371 s | 0.07x | 197.4 MB | amp=0.01x, cold=1.371s<=2.500s | — |
| `storage.materialize_normalized` | `warm` | `csc-zarr` | 162.076 s | 0.83x | 82258.7 MB | eager_float32_copy | — |
| `subset.all_obs_norm_hvg` | `warm` | `csc-zarr` | >=20.000 s | 1.00x | 53844.9 MB | — | — |
| `subset.all_obs_norm_hvg` | `cold` | `csc-zarr` | >=20.000 s | 1.00x | 14548.5 MB | — | — |
| `stats.full_qc_raw` | `warm` | `csc-zarr` | >=20.000 s | 1.00x | 24112.3 MB | — | — |
| `stats.full_qc_raw` | `cold` | `csc-zarr` | >=20.000 s | 1.00x | 15990.6 MB | — | — |
| `stats.full_mean_var_norm` | `warm` | `csc-zarr` | 1.786 s | 0.68x | 48.5 MB | — | — |
| `stats.grouped_clusters` | `warm` | `csc-zarr` | >=20.000 s | 1.00x | 27195.8 MB | — | — |
| `stats.grouped_markers_64` | `warm` | `csc-zarr` | 3.768 s | 0.32x | 555.5 MB | — | — |
| `linalg.spmm_left_hvg_64` | `warm` | `csc-zarr` | >=20.000 s | 1.00x | 12500.5 MB | — | — |
| `transforms.raw_spmm_64` | `warm` | `csc-zarr` | >=20.000 s | 1.00x | 10834.1 MB | norm/raw=1.00x | — |
| `feature_read.single_high` | `warm` | `csc-zarr` | 42.5 ms | 0.01x | 0.0 MB | warm=0.042s<=0.250s | — |
| `feature_read.single_high` | `cold` | `csc-zarr` | 41.4 ms | 0.01x | 0.0 MB | amp=0.00x, cold=0.041s<=1.000s | — |
| `feature_read.single_med` | `warm` | `csc-zarr` | 18.9 ms | 0.00x | 0.0 MB | warm=0.019s<=0.250s | — |
| `feature_read.single_med` | `cold` | `csc-zarr` | 22.2 ms | 0.00x | 0.0 MB | amp=0.00x, cold=0.022s<=1.000s | — |
| `feature_read.single_low` | `warm` | `csc-zarr` | 15.6 ms | 0.00x | 0.0 MB | warm=0.016s<=0.250s | — |
| `feature_read.single_low` | `cold` | `csc-zarr` | 21.6 ms | 0.00x | 0.0 MB | amp=0.00x, cold=0.022s<=1.000s | — |
| `feature_read.markers_64_dense_norm` | `warm` | `csc-zarr` | 1.785 s | 0.18x | 771.0 MB | warm=1.785s<=1.000s | — |
| `feature_read.markers_64_dense_norm` | `cold` | `csc-zarr` | 1.656 s | 0.17x | 469.3 MB | amp=0.01x, cold=1.656s<=2.500s | — |
| `feature_read.markers_64_sparse_raw` | `warm` | `csc-zarr` | 1.589 s | 0.08x | 505.0 MB | warm=1.589s<=1.000s | — |
| `feature_read.markers_64_sparse_raw` | `cold` | `csc-zarr` | 1.567 s | 0.08x | 493.8 MB | amp=0.01x, cold=1.567s<=2.500s | — |
| `storage.materialize_normalized` | `warm` | `bpcells-cell` | 0.00 ms | 0.00x | 0.0 MB | lazy_on_the_fly | — |
| `subset.all_obs_norm_hvg` | `warm` | `bpcells-cell` | >=20.000 s | 1.00x | 5848.3 MB | — | — |
| `subset.all_obs_norm_hvg` | `cold` | `bpcells-cell` | >=20.000 s | 1.00x | 5872.3 MB | — | — |
| `stats.full_qc_raw` | `warm` | `bpcells-cell` | 7.713 s | 0.39x | 0.0 MB | — | — |
| `stats.full_qc_raw` | `cold` | `bpcells-cell` | 10.214 s | 0.51x | 96.3 MB | amp=1.00x | — |
| `stats.full_mean_var_norm` | `warm` | `bpcells-cell` | 7.154 s | 2.73x | 29.2 MB | — | — |
| `stats.grouped_clusters` | `warm` | `bpcells-cell` | >=20.000 s | 1.00x | 92.1 MB | — | — |
| `stats.grouped_markers_64` | `warm` | `bpcells-cell` | 14.299 s | 1.20x | 0.0 MB | — | — |
| `linalg.spmm_left_hvg_64` | `warm` | `bpcells-cell` | 5.489 s | 0.27x | 1463.9 MB | — | — |
| `transforms.raw_spmm_64` | `warm` | `bpcells-cell` | 11.371 s | 0.57x | 1629.9 MB | norm/raw=1.34x | — |
| `feature_read.single_high` | `warm` | `bpcells-cell` | 9.721 s | 1.23x | 64.0 MB | warm=9.721s<=0.250s | — |
| `feature_read.single_high` | `cold` | `bpcells-cell` | 10.921 s | 1.38x | 103.2 MB | amp=1.00x, cold=10.921s<=1.000s | — |
| `feature_read.single_med` | `warm` | `bpcells-cell` | 9.602 s | 1.22x | 66.2 MB | warm=9.602s<=0.250s | — |
| `feature_read.single_med` | `cold` | `bpcells-cell` | 10.704 s | 1.36x | 57.2 MB | amp=1.00x, cold=10.704s<=1.000s | — |
| `feature_read.single_low` | `warm` | `bpcells-cell` | 9.569 s | 1.22x | 57.2 MB | warm=9.569s<=0.250s | — |
| `feature_read.single_low` | `cold` | `bpcells-cell` | 10.730 s | 1.36x | 58.7 MB | amp=1.00x, cold=10.730s<=1.000s | — |
| `feature_read.markers_64_dense_norm` | `warm` | `bpcells-cell` | 15.309 s | 1.58x | 730.9 MB | warm=15.309s<=1.000s | — |
| `feature_read.markers_64_dense_norm` | `cold` | `bpcells-cell` | 15.705 s | 1.63x | 728.9 MB | amp=1.00x, cold=15.705s<=2.500s | — |
| `feature_read.markers_64_sparse_raw` | `warm` | `bpcells-cell` | 12.716 s | 0.64x | 193.4 MB | warm=12.716s<=1.000s | — |
| `feature_read.markers_64_sparse_raw` | `cold` | `bpcells-cell` | 13.870 s | 0.69x | 194.9 MB | amp=1.00x, cold=13.870s<=2.500s | — |
| `storage.materialize_normalized` | `warm` | `bpcells-feature` | 0.00 ms | 0.00x | 0.0 MB | lazy_on_the_fly | — |
| `subset.all_obs_norm_hvg` | `warm` | `bpcells-feature` | >=20.000 s | 1.00x | 5107.3 MB | — | — |
| `subset.all_obs_norm_hvg` | `cold` | `bpcells-feature` | >=20.000 s | 1.00x | 5167.6 MB | — | — |
| `stats.full_mean_var_norm` | `warm` | `csr-mem` | 2.624 s | 1.00x | 44.8 MB | — | — |
| `stats.grouped_markers_64` | `warm` | `csr-mem` | 11.958 s | 1.00x | 485.3 MB | — | — |
| `stats.full_qc_raw` | `warm` | `bpcells-feature` | 8.240 s | 0.41x | 0.0 MB | — | — |
| `stats.full_qc_raw` | `cold` | `bpcells-feature` | 10.241 s | 0.51x | 1460.6 MB | amp=1.00x | — |
| `stats.full_mean_var_norm` | `warm` | `bpcells-feature` | 12.478 s | 4.76x | 1749.1 MB | — | — |
| `stats.grouped_clusters` | `warm` | `bpcells-feature` | >=20.000 s | 1.00x | 366.1 MB | — | — |
| `stats.grouped_markers_64` | `warm` | `bpcells-feature` | 6.731 s | 0.56x | 0.0 MB | — | — |
| `linalg.spmm_left_hvg_64` | `warm` | `bpcells-feature` | 9.811 s | 0.49x | 1463.9 MB | — | — |
| `transforms.raw_spmm_64` | `warm` | `bpcells-feature` | >=20.000 s | 1.00x | 11480.9 MB | norm/raw=1.00x | — |
| `feature_read.single_high` | `warm` | `bpcells-feature` | 299.5 ms | 0.04x | 119.1 MB | warm=0.300s<=0.250s | — |
| `feature_read.single_high` | `cold` | `bpcells-feature` | 312.8 ms | 0.04x | 117.8 MB | amp=0.00x, cold=0.313s<=1.000s | — |
| `feature_read.single_med` | `warm` | `bpcells-feature` | 237.7 ms | 0.03x | 57.2 MB | warm=0.238s<=0.250s | — |
| `feature_read.single_med` | `cold` | `bpcells-feature` | 241.6 ms | 0.03x | 57.2 MB | amp=0.00x, cold=0.242s<=1.000s | — |
| `feature_read.single_low` | `warm` | `bpcells-feature` | 239.8 ms | 0.03x | 57.2 MB | warm=0.240s<=0.250s | — |
| `feature_read.single_low` | `cold` | `bpcells-feature` | 247.6 ms | 0.03x | 57.2 MB | amp=0.00x, cold=0.248s<=1.000s | — |
| `feature_read.markers_64_dense_norm` | `warm` | `bpcells-feature` | 5.521 s | 0.57x | 728.7 MB | warm=5.521s<=1.000s | — |
| `feature_read.markers_64_dense_norm` | `cold` | `bpcells-feature` | 4.690 s | 0.49x | 728.9 MB | amp=0.02x, cold=4.690s<=2.500s | — |
| `feature_read.markers_64_sparse_raw` | `warm` | `bpcells-feature` | 2.933 s | 0.15x | 195.4 MB | warm=2.933s<=1.000s | — |
| `feature_read.markers_64_sparse_raw` | `cold` | `bpcells-feature` | 3.121 s | 0.16x | 196.9 MB | amp=0.02x, cold=3.121s<=2.500s | — |
| `storage.materialize_normalized` | `warm` | `bpcells-cell-h5` | 0.00 ms | 0.00x | 0.0 MB | lazy_on_the_fly | — |
| `subset.all_obs_norm_hvg` | `warm` | `bpcells-cell-h5` | >=20.000 s | 1.00x | 3151.1 MB | — | — |
| `subset.all_obs_norm_hvg` | `cold` | `bpcells-cell-h5` | >=20.000 s | 1.00x | 2968.7 MB | — | — |
| `stats.full_qc_raw` | `warm` | `bpcells-cell-h5` | >=20.000 s | 1.00x | 0.0 MB | — | — |
| `stats.full_qc_raw` | `cold` | `bpcells-cell-h5` | >=20.000 s | 1.00x | 110.9 MB | — | — |
| `stats.full_mean_var_norm` | `warm` | `bpcells-cell-h5` | >=20.000 s | 7.62x | 0.0 MB | — | — |
| `stats.grouped_clusters` | `warm` | `bpcells-cell-h5` | >=20.000 s | 1.00x | 0.0 MB | — | — |
| `stats.grouped_markers_64` | `warm` | `bpcells-cell-h5` | >=20.000 s | 1.67x | 0.0 MB | — | — |
| `linalg.spmm_left_hvg_64` | `warm` | `bpcells-cell-h5` | >=20.000 s | 1.00x | 1464.9 MB | — | — |
| `transforms.raw_spmm_64` | `warm` | `bpcells-cell-h5` | >=20.000 s | 1.00x | 0.0 MB | norm/raw=1.00x | — |
| `feature_read.single_high` | `warm` | `bpcells-cell-h5` | 15.928 s | 2.01x | 62.7 MB | warm=15.928s<=0.250s | — |
| `feature_read.single_high` | `cold` | `bpcells-cell-h5` | >=20.000 s | 2.52x | 0.0 MB | cold=20.000s<=1.000s | — |
| `feature_read.single_med` | `warm` | `bpcells-cell-h5` | >=20.000 s | 2.54x | 0.0 MB | warm=20.000s<=0.250s | — |
| `feature_read.single_med` | `cold` | `bpcells-cell-h5` | >=20.000 s | 2.54x | 38.8 MB | cold=20.000s<=1.000s | — |
| `feature_read.single_low` | `warm` | `bpcells-cell-h5` | >=20.000 s | 2.54x | 0.0 MB | warm=20.000s<=0.250s | — |
| `feature_read.single_low` | `cold` | `bpcells-cell-h5` | >=20.000 s | 2.54x | 38.9 MB | cold=20.000s<=1.000s | — |
| `feature_read.markers_64_dense_norm` | `warm` | `bpcells-cell-h5` | >=20.000 s | 2.07x | 0.0 MB | warm=20.000s<=1.000s | — |
| `feature_read.markers_64_dense_norm` | `cold` | `bpcells-cell-h5` | >=20.000 s | 2.07x | 288.0 MB | cold=20.000s<=2.500s | — |
| `feature_read.markers_64_sparse_raw` | `warm` | `bpcells-cell-h5` | >=20.000 s | 1.00x | 0.0 MB | warm=20.000s<=1.000s | — |
| `feature_read.markers_64_sparse_raw` | `cold` | `bpcells-cell-h5` | >=20.000 s | 1.00x | 287.8 MB | cold=20.000s<=2.500s | — |
| `storage.materialize_normalized` | `warm` | `bpcells-feature-h5` | 0.00 ms | 0.00x | 0.0 MB | lazy_on_the_fly | — |
| `subset.all_obs_norm_hvg` | `warm` | `bpcells-feature-h5` | >=20.000 s | 1.00x | 5130.6 MB | — | — |
| `subset.all_obs_norm_hvg` | `cold` | `bpcells-feature-h5` | >=20.000 s | 1.00x | 5168.5 MB | — | — |
| `stats.full_qc_raw` | `warm` | `bpcells-feature-h5` | >=20.000 s | 1.00x | 7.6 MB | — | — |
| `stats.full_qc_raw` | `cold` | `bpcells-feature-h5` | >=20.000 s | 1.00x | 60.9 MB | — | — |
| `stats.full_mean_var_norm` | `warm` | `bpcells-feature-h5` | >=20.000 s | 7.62x | 15.1 MB | — | — |
| `stats.grouped_clusters` | `warm` | `bpcells-feature-h5` | >=20.000 s | 1.00x | 15.1 MB | — | — |
| `stats.grouped_markers_64` | `warm` | `bpcells-feature-h5` | 7.125 s | 0.60x | 7.5 MB | — | — |
| `linalg.spmm_left_hvg_64` | `warm` | `bpcells-feature-h5` | 11.114 s | 0.56x | 1463.9 MB | — | — |
| `transforms.raw_spmm_64` | `warm` | `bpcells-feature-h5` | >=20.000 s | 1.00x | 11057.0 MB | norm/raw=1.00x | — |
| `feature_read.single_high` | `warm` | `bpcells-feature-h5` | 325.8 ms | 0.04x | 122.2 MB | warm=0.326s<=0.250s | — |
| `feature_read.single_high` | `cold` | `bpcells-feature-h5` | 337.9 ms | 0.04x | 117.8 MB | amp=0.00x, cold=0.338s<=1.000s | — |
| `feature_read.single_med` | `warm` | `bpcells-feature-h5` | 253.5 ms | 0.03x | 57.2 MB | warm=0.253s<=0.250s | — |
| `feature_read.single_med` | `cold` | `bpcells-feature-h5` | 259.3 ms | 0.03x | 57.2 MB | amp=0.00x, cold=0.259s<=1.000s | — |
| `feature_read.single_low` | `warm` | `bpcells-feature-h5` | 243.2 ms | 0.03x | 57.2 MB | warm=0.243s<=0.250s | — |
| `feature_read.single_low` | `cold` | `bpcells-feature-h5` | 261.7 ms | 0.03x | 57.2 MB | amp=0.00x, cold=0.262s<=1.000s | — |
| `feature_read.markers_64_dense_norm` | `warm` | `bpcells-feature-h5` | 6.122 s | 0.63x | 730.8 MB | warm=6.122s<=1.000s | — |
| `feature_read.markers_64_dense_norm` | `cold` | `bpcells-feature-h5` | 5.031 s | 0.52x | 731.8 MB | amp=0.03x, cold=5.031s<=2.500s | — |
| `feature_read.markers_64_sparse_raw` | `warm` | `bpcells-feature-h5` | 3.049 s | 0.15x | 193.4 MB | warm=3.049s<=1.000s | — |
| `feature_read.markers_64_sparse_raw` | `cold` | `bpcells-feature-h5` | 3.708 s | 0.19x | 192.9 MB | amp=0.03x, cold=3.708s<=2.500s | — |

### 2.6 Diagnostic Operations (`diagnostic.*`, Shown & Never Ranked)

| Operation | Mode | System | Median Time | vs `csr-mem` | Peak Working RAM | Key Diagnostic / Guardrail | Verified |
|---|---:|---|---:|---:|---:|---|:---:|
| `diagnostic.random_1pct_rows` | `warm` | `csr-mem` | 15.601 s | 1.00x | 36416.6 MB | — | — |
| `diagnostic.all_features_blocks_256` | `warm` | `csr-mem` | >=322.755 s | 1.00x | 2275.1 MB | — | — |
| `diagnostic.random_1pct_rows` | `warm` | `cscm-h5ad` | 61.9 ms | 0.00x | 0.0 MB | — | — |
| `diagnostic.all_features_blocks_256` | `warm` | `cscm-h5ad` | >=135.561 s | 0.42x | 1550.6 MB | — | — |
| `diagnostic.all_features_blocks_256` | `cold` | `cscm-h5ad` | >=159.391 s | 0.49x | 3258.5 MB | amp=1.00x | — |
| `diagnostic.random_1pct_rows` | `warm` | `cscm-zarr` | 61.7 ms | 0.00x | 0.0 MB | — | — |
| `diagnostic.all_features_blocks_256` | `warm` | `cscm-zarr` | >=135.104 s | 0.42x | 1550.6 MB | — | — |
| `diagnostic.all_features_blocks_256` | `cold` | `cscm-zarr` | >=156.475 s | 0.48x | 3235.6 MB | amp=1.00x | — |
| `diagnostic.random_1pct_rows` | `warm` | `csr-gather` | >=20.000 s | 1.28x | 36146.2 MB | — | — |
| `diagnostic.random_1pct_rows` | `warm` | `csr-h5ad` | 1.684 s | 0.11x | 238.7 MB | — | — |
| `diagnostic.all_features_blocks_256` | `warm` | `csr-h5ad` | >=2165.186 s | 6.71x | 37017.0 MB | — | — |
| `diagnostic.all_features_blocks_256` | `cold` | `csr-h5ad` | >=2165.257 s | 6.71x | 37017.0 MB | amp=0.50x | — |
| `diagnostic.random_1pct_rows` | `warm` | `csr-zarr` | >=20.000 s | 1.28x | 3391.5 MB | — | — |
| `diagnostic.all_features_blocks_256` | `warm` | `csr-zarr` | >=2424.202 s | 7.51x | 36258.4 MB | — | — |
| `diagnostic.all_features_blocks_256` | `cold` | `csr-zarr` | >=2463.844 s | 7.63x | 38546.6 MB | amp=0.50x | — |
| `diagnostic.random_1pct_rows` | `warm` | `csc-mem` | >=20.000 s | 1.28x | 36169.2 MB | — | — |
| `diagnostic.all_features_blocks_256` | `warm` | `csc-mem` | >=42.497 s | 0.13x | 2360.1 MB | — | — |
| `diagnostic.random_1pct_rows` | `warm` | `csc-h5ad` | >=20.000 s | 1.28x | 36169.2 MB | — | — |
| `diagnostic.all_features_blocks_256` | `warm` | `csc-h5ad` | >=107.034 s | 0.33x | 2512.0 MB | — | — |
| `diagnostic.all_features_blocks_256` | `cold` | `csc-h5ad` | >=107.448 s | 0.33x | 2509.9 MB | amp=0.11x | — |
| `diagnostic.random_1pct_rows` | `warm` | `csc-zarr` | >=20.000 s | 1.28x | 18085.2 MB | — | — |
| `diagnostic.all_features_blocks_256` | `warm` | `csc-zarr` | >=231.590 s | 0.72x | 2983.2 MB | — | — |
| `diagnostic.all_features_blocks_256` | `cold` | `csc-zarr` | >=202.376 s | 0.63x | 4027.9 MB | amp=0.07x | — |
| `diagnostic.random_1pct_rows` | `warm` | `bpcells-cell` | 3.992 s | 0.26x | 240.8 MB | — | — |
| `diagnostic.all_features_blocks_256` | `warm` | `bpcells-cell` | >=917.575 s | 2.84x | 3810.7 MB | — | — |
| `diagnostic.all_features_blocks_256` | `cold` | `bpcells-cell` | >=942.376 s | 2.92x | 3810.8 MB | amp=1.00x | — |
| `diagnostic.random_1pct_rows` | `warm` | `bpcells-feature` | 13.361 s | 0.86x | 240.2 MB | — | — |
| `diagnostic.all_features_blocks_256` | `warm` | `bpcells-feature` | >=542.697 s | 1.68x | 5013.5 MB | — | — |
| `diagnostic.all_features_blocks_256` | `cold` | `bpcells-feature` | >=541.216 s | 1.68x | 4958.7 MB | amp=0.07x | — |
| `diagnostic.random_1pct_rows` | `warm` | `bpcells-cell-h5` | >=20.000 s | 1.28x | 360.8 MB | — | — |
| `diagnostic.all_features_blocks_256` | `warm` | `bpcells-cell-h5` | >=1309.960 s | 4.06x | 2119.2 MB | — | — |
| `diagnostic.all_features_blocks_256` | `cold` | `bpcells-cell-h5` | >=1683.611 s | 5.22x | 4662.1 MB | amp=0.99x | — |
| `diagnostic.random_1pct_rows` | `warm` | `bpcells-feature-h5` | >=20.000 s | 1.28x | 253.2 MB | — | — |
| `diagnostic.all_features_blocks_256` | `warm` | `bpcells-feature-h5` | >=599.146 s | 1.86x | 3116.4 MB | — | — |
| `diagnostic.all_features_blocks_256` | `cold` | `bpcells-feature-h5` | >=660.798 s | 2.05x | 4662.7 MB | amp=0.04x | — |

#### Provenance & Disclosure Notes
- `*` `csr-mem` on `subset.all_perturbations_sweep` executed as `non_native` (generic per-group AnnData slice loop)
- `*` `csr-h5ad` on `subset.all_perturbations_sweep` executed as `non_native` (generic per-group AnnData slice loop)
- `*` `csr-zarr` on `subset.all_perturbations_sweep` executed as `non_native` (generic per-group AnnData slice loop)
- `*` `csc-mem` on `subset.all_perturbations_sweep` executed as `non_native` (generic per-group AnnData slice loop)
- `*` `csc-h5ad` on `subset.all_perturbations_sweep` executed as `non_native` (generic per-group AnnData slice loop)
- `*` `csc-zarr` on `subset.all_perturbations_sweep` executed as `non_native` (generic per-group AnnData slice loop)
- `*` `csr-h5ad` on `transforms.control_subtract_pert_means` executed as `non_native` (algebraic sc.get.aggregate(mean,var) - mu_ntc (naive X_norm - mu_ntc densifies 32.99 GB))
- `*` `csr-zarr` on `transforms.control_subtract_pert_means` executed as `non_native` (algebraic sc.get.aggregate(mean,var) - mu_ntc (naive X_norm - mu_ntc densifies 32.99 GB))
- `*` `csc-mem` on `curation.concat_8_shards_union` executed as `non_native` (streaming CSC union column merge (concat_on_disk lacks CSC) + mem + fsync)
- `*` `csc-mem` on `transforms.control_subtract_pert_means` executed as `non_native` (algebraic sc.get.aggregate(mean,var) - mu_ntc (naive X_norm - mu_ntc densifies 32.99 GB))
- `*` `csc-h5ad` on `curation.concat_8_shards_union` executed as `non_native` (streaming CSC union column merge (concat_on_disk lacks CSC) + h5ad + fsync)
- `*` `csc-h5ad` on `transforms.control_subtract_pert_means` executed as `non_native` (algebraic sc.get.aggregate(mean,var) - mu_ntc (naive X_norm - mu_ntc densifies 32.99 GB))
- `*` `csc-zarr` on `transforms.control_subtract_pert_means` executed as `non_native` (algebraic sc.get.aggregate(mean,var) - mu_ntc (naive X_norm - mu_ntc densifies 32.99 GB))
- `*` `bpcells-cell` on `curation.concat_8_shards_union` executed as `non_native` (native:lazy_rbind_remap + cbind_shards + write_matrix_dir)
- `*` `bpcells-cell` on `de.wilcoxon_cluster_vs_rest` executed as `non_native` (generic-R:ranks(gene_blocks))
- `*` `bpcells-cell` on `de.wilcoxon_pert_vs_control` executed as `non_native` (generic-R:ranks(gene_blocks))
- `*` `bpcells-cell` on `de.wilcoxon_pert_vs_rest` executed as `non_native` (generic-R:ranks(gene_blocks))
- `*` `bpcells-feature` on `de.wilcoxon_cluster_vs_rest` executed as `non_native` (generic-R:ranks(gene_blocks))
- `*` `bpcells-feature` on `de.wilcoxon_pert_vs_control` executed as `non_native` (generic-R:ranks(gene_blocks))
- `*` `bpcells-feature` on `de.wilcoxon_pert_vs_rest` executed as `non_native` (generic-R:ranks(gene_blocks))
- `*` `bpcells-cell-h5` on `de.wilcoxon_cluster_vs_rest` executed as `non_native` (generic-R:ranks(gene_blocks))
- `*` `bpcells-cell-h5` on `de.wilcoxon_pert_vs_control` executed as `non_native` (generic-R:ranks(gene_blocks))
- `*` `bpcells-cell-h5` on `de.wilcoxon_pert_vs_rest` executed as `non_native` (generic-R:ranks(gene_blocks))
- `*` `bpcells-feature-h5` on `de.wilcoxon_cluster_vs_rest` executed as `non_native` (generic-R:ranks(gene_blocks))
- `*` `bpcells-feature-h5` on `de.wilcoxon_pert_vs_control` executed as `non_native` (generic-R:ranks(gene_blocks))
- `*` `bpcells-feature-h5` on `de.wilcoxon_pert_vs_rest` executed as `non_native` (generic-R:ranks(gene_blocks))

---

## Dataset: `gwps_1m_sorted` (`1,000,000 x 8,248`, `nnz = 3,160,512,826`, modality = `screen`)

### 2.1 Compression Floor & Storage Footprint (`storage.footprint_and_open`)

- **Cover (1973) Lossless Combinatorial Two-Part Bounds (`bits/nnz`):** `1D-Col = 3.827` (`Shannon = 3.828`), `Sparsity-Unif = 3.723`, `Cluster-DP = 3.740`, **`Stratified-Best = 3.723`**
- **Generative NB Two-Part Code-Length Floor (`bits/nnz`):** `level_0_global = 4.888`, `level_1_per_feature = 3.822`, **`level_2_feature_plus_depth = 3.588`**

| System / Container | Raw `bits/nnz` | Both States `bits/nnz` | Ratio vs `level_2` Floor | Open RAM Growth | Open Latency (Warm) | Ingest Time (`storage.ingest_chunks`) |
|---|---:|---:|---:|---:|---:|---:|
| `csr-mem` | 96.02 | 192.04 | 26.76x | 36293.4 MB | 56.056 s | 119.844 s |
| `cscm-h5ad` | 4.60 | 4.60 | 1.28x | 1741.9 MB | 1.390 s | 47.575 s |
| `cscm-zarr` | 4.48 | 4.48 | 1.25x | 1790.0 MB | 1.388 s | 47.425 s |
| `csr-gather` | 96.02 | 192.04 | 26.76x | 36193.8 MB | 55.998 s | 141.512 s |
| `csr-h5ad` | 96.17 | 192.34 | 26.80x | 36226.2 MB | 56.717 s | 122.601 s |
| `csr-zarr` | 96.03 | 192.06 | 26.77x | 36946.2 MB | 57.906 s | 143.725 s |
| `csc-mem` | 96.00 | 192.00 | 26.76x | 36169.2 MB | 55.917 s | 478.023 s |
| `csc-h5ad` | 96.15 | 192.30 | 26.80x | 36227.9 MB | 56.780 s | 478.162 s |
| `csc-zarr` | 96.01 | 192.02 | 26.76x | 36863.7 MB | 57.675 s | 472.020 s |
| `bpcells-cell` | 12.43 | 12.43 | 3.47x | 15.3 MB | 129.0 ms | 52.910 s |
| `bpcells-feature` | 8.45 | 8.45 | 2.36x | 42.0 MB | 260.8 ms | 205.938 s |
| `bpcells-cell-h5` | 12.55 | 12.55 | 3.50x | 42.0 MB | 271.3 ms | 47.041 s |
| `bpcells-feature-h5` | 8.53 | 8.53 | 2.38x | 42.0 MB | 267.6 ms | 236.913 s |

### 2.2 Tier A — Decisive CPU/Disk Operations (`batch.*`, `subset.*`, `storage.*`)

| Operation | Mode | System | Median Time | vs `csr-mem` | Peak Working RAM | Key Diagnostic / Guardrail | Verified |
|---|---:|---|---:|---:|---:|---|:---:|
| `storage.ingest_chunks` | `warm` | `csr-mem` | 119.844 s | 1.00x | 60557.2 MB | — | — |
| `storage.footprint_and_open` | `warm` | `csr-mem` | 56.056 s | 1.00x | 0.0 MB | — | — |
| `batch.perturbation_sets` | `warm` | `csr-mem` | >=21.277 s | 1.00x | 28.7 MB | — | — |
| `subset.perturbation_raw` | `warm` | `csr-mem` | >=20.000 s | 1.00x | 24112.0 MB | — | — |
| `subset.perturbation_norm_hvg` | `warm` | `csr-mem` | 7.97 ms | 1.00x | 0.0 MB | — | — |
| `subset.all_perturbations_sweep` | `warm` | `csr-mem` * | >=59.595 s | 1.00x | 27.4 MB | — | — |
| `storage.ingest_chunks` | `warm` | `cscm-h5ad` | 47.575 s | 0.40x | 48233.6 MB | — | — |
| `storage.footprint_and_open` | `warm` | `cscm-h5ad` | 1.390 s | 0.02x | 0.0 MB | — | — |
| `storage.footprint_and_open` | `cold` | `cscm-h5ad` | 3.733 s | 0.07x | 0.0 MB | amp=1.00x | — |
| `batch.perturbation_sets` | `warm` | `cscm-h5ad` | 5.356 s | 0.25x | 0.0 MB | producer=4.789 s | — |
| `subset.perturbation_raw` | `warm` | `cscm-h5ad` | 4.31 ms | 0.00x | 0.0 MB | — | — |
| `subset.perturbation_raw` | `cold` | `cscm-h5ad` | 61.3 ms | 0.00x | 0.0 MB | amp=0.00x | — |
| `subset.perturbation_norm_hvg` | `warm` | `cscm-h5ad` | 5.23 ms | 0.66x | 0.0 MB | — | — |
| `subset.perturbation_norm_hvg` | `cold` | `cscm-h5ad` | 67.0 ms | 8.41x | 0.0 MB | amp=0.01x | — |
| `subset.all_perturbations_sweep` | `warm` | `cscm-h5ad` | >=51.317 s | 0.86x | 0.0 MB | — | — |
| `storage.ingest_chunks` | `warm` | `cscm-zarr` | 47.425 s | 0.40x | 48231.3 MB | — | — |
| `storage.footprint_and_open` | `warm` | `cscm-zarr` | 1.388 s | 0.02x | 0.0 MB | — | — |
| `storage.footprint_and_open` | `cold` | `cscm-zarr` | 3.350 s | 0.06x | 0.0 MB | amp=1.00x | — |
| `batch.perturbation_sets` | `warm` | `cscm-zarr` | 5.202 s | 0.24x | 0.0 MB | producer=4.748 s | — |
| `subset.perturbation_raw` | `warm` | `cscm-zarr` | 4.19 ms | 0.00x | 0.0 MB | — | — |
| `subset.perturbation_raw` | `cold` | `cscm-zarr` | 82.3 ms | 0.00x | 0.0 MB | amp=0.01x | — |
| `subset.perturbation_norm_hvg` | `warm` | `cscm-zarr` | 5.30 ms | 0.66x | 0.0 MB | — | — |
| `subset.perturbation_norm_hvg` | `cold` | `cscm-zarr` | 88.1 ms | 11.05x | 2.9 MB | amp=0.01x | — |
| `subset.all_perturbations_sweep` | `warm` | `cscm-zarr` | >=52.086 s | 0.87x | 0.0 MB | — | — |
| `storage.ingest_chunks` | `warm` | `csr-gather` | 141.512 s | 1.18x | 60550.5 MB | — | — |
| `storage.footprint_and_open` | `warm` | `csr-gather` | 55.998 s | 1.00x | 0.0 MB | — | — |
| `batch.perturbation_sets` | `warm` | `csr-gather` | 2.294 s | 0.11x | 0.0 MB | producer=1.401 s | — |
| `subset.perturbation_raw` | `warm` | `csr-gather` | >=20.000 s | 1.00x | 36168.8 MB | — | — |
| `subset.perturbation_norm_hvg` | `warm` | `csr-gather` | 2.02 ms | 0.25x | 0.0 MB | — | — |
| `subset.all_perturbations_sweep` | `warm` | `csr-gather` | 14.987 s | 0.25x | 223.9 MB | — | — |
| `storage.ingest_chunks` | `warm` | `csr-h5ad` | 122.601 s | 1.02x | 60546.5 MB | — | — |
| `storage.footprint_and_open` | `warm` | `csr-h5ad` | 56.717 s | 1.01x | 0.0 MB | — | — |
| `storage.footprint_and_open` | `cold` | `csr-h5ad` | 56.711 s | 1.01x | 0.0 MB | amp=0.50x | — |
| `batch.perturbation_sets` | `warm` | `csr-h5ad` | >=27924.285 s | 1312.42x | 36217.9 MB | — | — |
| `subset.perturbation_raw` | `warm` | `csr-h5ad` | 18.5 ms | 0.00x | 0.0 MB | — | — |
| `subset.perturbation_raw` | `cold` | `csr-h5ad` | 31.2 ms | 0.00x | 0.0 MB | amp=0.00x | — |
| `subset.perturbation_norm_hvg` | `warm` | `csr-h5ad` | >=20.000 s | 2508.56x | 36169.2 MB | — | — |
| `subset.perturbation_norm_hvg` | `cold` | `csr-h5ad` | >=20.000 s | 2508.56x | 36169.2 MB | — | — |
| `subset.all_perturbations_sweep` | `warm` | `csr-h5ad` * | >=183734.759 s | 3083.06x | 36166.8 MB | — | — |
| `storage.ingest_chunks` | `warm` | `csr-zarr` | 143.725 s | 1.20x | 60548.5 MB | — | — |
| `storage.footprint_and_open` | `warm` | `csr-zarr` | 57.906 s | 1.03x | 0.0 MB | — | — |
| `storage.footprint_and_open` | `cold` | `csr-zarr` | 58.085 s | 1.04x | 0.0 MB | amp=0.50x | — |
| `batch.perturbation_sets` | `warm` | `csr-zarr` | >=165.523 s | 7.78x | 49.3 MB | — | — |
| `subset.perturbation_raw` | `warm` | `csr-zarr` | 28.8 ms | 0.00x | 0.0 MB | — | — |
| `subset.perturbation_raw` | `cold` | `csr-zarr` | 43.2 ms | 0.00x | 0.0 MB | amp=0.00x | — |
| `subset.perturbation_norm_hvg` | `warm` | `csr-zarr` | 44.7 ms | 5.61x | 0.0 MB | — | — |
| `subset.perturbation_norm_hvg` | `cold` | `csr-zarr` | 45.0 ms | 5.64x | 0.0 MB | amp=0.00x | — |
| `subset.all_perturbations_sweep` | `warm` | `csr-zarr` * | >=301.841 s | 5.06x | 0.0 MB | — | — |
| `storage.ingest_chunks` | `warm` | `csc-mem` | 478.023 s | 3.99x | 62148.5 MB | — | — |
| `storage.footprint_and_open` | `warm` | `csc-mem` | 55.917 s | 1.00x | 0.0 MB | — | — |
| `batch.perturbation_sets` | `warm` | `csc-mem` | >=4600.732 s | 216.23x | 0.0 MB | — | — |
| `subset.perturbation_raw` | `warm` | `csc-mem` | >=20.000 s | 1.00x | 36162.8 MB | — | — |
| `subset.perturbation_norm_hvg` | `warm` | `csc-mem` | 9.242 s | 1159.24x | 0.0 MB | — | — |
| `subset.all_perturbations_sweep` | `warm` | `csc-mem` * | >=90271.500 s | 1514.75x | 0.0 MB | — | — |
| `storage.ingest_chunks` | `warm` | `csc-h5ad` | 478.162 s | 3.99x | 61919.1 MB | — | — |
| `storage.footprint_and_open` | `warm` | `csc-h5ad` | 56.780 s | 1.01x | 0.0 MB | — | — |
| `storage.footprint_and_open` | `cold` | `csc-h5ad` | 56.722 s | 1.01x | 0.0 MB | amp=0.50x | — |
| `batch.perturbation_sets` | `warm` | `csc-h5ad` | >=30979.237 s | 1456.01x | 48207.9 MB | — | — |
| `subset.perturbation_raw` | `warm` | `csc-h5ad` | >=20.000 s | 1.00x | 36185.0 MB | — | — |
| `subset.perturbation_raw` | `cold` | `csc-h5ad` | >=20.000 s | 1.00x | 36168.2 MB | — | — |
| `subset.perturbation_norm_hvg` | `warm` | `csc-h5ad` | >=20.000 s | 2508.56x | 36169.2 MB | — | — |
| `subset.perturbation_norm_hvg` | `cold` | `csc-h5ad` | >=20.000 s | 2508.56x | 36169.2 MB | — | — |
| `subset.all_perturbations_sweep` | `warm` | `csc-h5ad` * | >=244428.773 s | 4101.51x | 48178.6 MB | — | — |
| `storage.ingest_chunks` | `warm` | `csc-zarr` | 472.020 s | 3.94x | 62180.8 MB | — | — |
| `storage.footprint_and_open` | `warm` | `csc-zarr` | 57.675 s | 1.03x | 0.0 MB | — | — |
| `storage.footprint_and_open` | `cold` | `csc-zarr` | 57.616 s | 1.03x | 0.0 MB | amp=0.50x | — |
| `batch.perturbation_sets` | `warm` | `csc-zarr` | >=39038.397 s | 1834.78x | 40064.3 MB | — | — |
| `subset.perturbation_raw` | `warm` | `csc-zarr` | >=20.000 s | 1.00x | 31166.1 MB | — | — |
| `subset.perturbation_raw` | `cold` | `csc-zarr` | >=20.000 s | 1.00x | 15027.2 MB | — | — |
| `subset.perturbation_norm_hvg` | `warm` | `csc-zarr` | >=20.000 s | 2508.56x | 15767.9 MB | — | — |
| `subset.perturbation_norm_hvg` | `cold` | `csc-zarr` | >=20.000 s | 2508.56x | 21593.4 MB | — | — |
| `subset.all_perturbations_sweep` | `warm` | `csc-zarr` * | >=772123.526 s | 12956.20x | 18957.7 MB | — | — |
| `storage.ingest_chunks` | `warm` | `bpcells-cell` | 52.910 s | 0.44x | 38619.4 MB | — | — |
| `storage.footprint_and_open` | `warm` | `bpcells-cell` | 129.0 ms | 0.00x | 0.0 MB | — | — |
| `storage.footprint_and_open` | `cold` | `bpcells-cell` | 286.4 ms | 0.01x | 0.0 MB | amp=0.01x | — |
| `batch.perturbation_sets` | `warm` | `bpcells-cell` | >=44.454 s | 2.09x | 109.5 MB | — | — |
| `subset.perturbation_raw` | `warm` | `bpcells-cell` | 31.0 ms | 0.00x | 0.0 MB | — | — |
| `subset.perturbation_raw` | `cold` | `bpcells-cell` | 33.0 ms | 0.00x | 0.0 MB | amp=0.00x | — |
| `subset.perturbation_norm_hvg` | `warm` | `bpcells-cell` | 28.0 ms | 3.51x | 2.5 MB | — | — |
| `subset.perturbation_norm_hvg` | `cold` | `bpcells-cell` | 30.6 ms | 3.84x | 0.0 MB | amp=0.00x | — |
| `subset.all_perturbations_sweep` | `warm` | `bpcells-cell` | >=118.593 s | 1.99x | 44.6 MB | — | — |
| `storage.ingest_chunks` | `warm` | `bpcells-feature` | 205.938 s | 1.72x | 0.0 MB | — | — |
| `storage.footprint_and_open` | `warm` | `bpcells-feature` | 260.8 ms | 0.00x | 0.0 MB | — | — |
| `storage.footprint_and_open` | `cold` | `bpcells-feature` | 281.3 ms | 0.01x | 0.0 MB | amp=0.02x | — |
| `batch.perturbation_sets` | `warm` | `bpcells-feature` | >=1513.183 s | 71.12x | 72.2 MB | — | — |
| `subset.perturbation_raw` | `warm` | `bpcells-feature` | 10.220 s | 0.51x | 0.0 MB | — | — |
| `subset.perturbation_raw` | `cold` | `bpcells-feature` | 9.688 s | 0.48x | 0.0 MB | amp=1.00x | — |
| `subset.perturbation_norm_hvg` | `warm` | `bpcells-feature` | 2.362 s | 296.20x | 10.2 MB | — | — |
| `subset.perturbation_norm_hvg` | `cold` | `bpcells-feature` | 4.069 s | 510.43x | 0.0 MB | amp=0.45x | — |
| `subset.all_perturbations_sweep` | `warm` | `bpcells-feature` | >=26083.339 s | 437.68x | 31.8 MB | — | — |
| `storage.ingest_chunks` | `warm` | `bpcells-cell-h5` | 47.041 s | 0.39x | 0.0 MB | — | — |
| `storage.footprint_and_open` | `warm` | `bpcells-cell-h5` | 271.3 ms | 0.00x | 0.0 MB | — | — |
| `storage.footprint_and_open` | `cold` | `bpcells-cell-h5` | 307.3 ms | 0.01x | 0.0 MB | amp=0.01x | — |
| `batch.perturbation_sets` | `warm` | `bpcells-cell-h5` | >=174.892 s | 8.22x | 116.9 MB | — | — |
| `subset.perturbation_raw` | `warm` | `bpcells-cell-h5` | 40.0 ms | 0.00x | 0.0 MB | — | — |
| `subset.perturbation_raw` | `cold` | `bpcells-cell-h5` | 45.6 ms | 0.00x | 0.0 MB | amp=0.00x | — |
| `subset.perturbation_norm_hvg` | `warm` | `bpcells-cell-h5` | 32.0 ms | 4.02x | 2.5 MB | — | — |
| `subset.perturbation_norm_hvg` | `cold` | `bpcells-cell-h5` | 44.8 ms | 5.62x | 0.0 MB | amp=0.00x | — |
| `subset.all_perturbations_sweep` | `warm` | `bpcells-cell-h5` | >=158.504 s | 2.66x | 42.4 MB | — | — |
| `storage.ingest_chunks` | `warm` | `bpcells-feature-h5` | 236.913 s | 1.98x | 0.0 MB | — | — |
| `storage.footprint_and_open` | `warm` | `bpcells-feature-h5` | 267.6 ms | 0.00x | 0.0 MB | — | — |
| `storage.footprint_and_open` | `cold` | `bpcells-feature-h5` | 306.5 ms | 0.01x | 0.0 MB | amp=0.02x | — |
| `batch.perturbation_sets` | `warm` | `bpcells-feature-h5` | >=5077.225 s | 238.63x | 77.4 MB | — | — |
| `subset.perturbation_raw` | `warm` | `bpcells-feature-h5` | >=20.000 s | 1.00x | 26.3 MB | — | — |
| `subset.perturbation_raw` | `cold` | `bpcells-feature-h5` | >=20.000 s | 1.00x | 33.6 MB | — | — |
| `subset.perturbation_norm_hvg` | `warm` | `bpcells-feature-h5` | 6.332 s | 794.15x | 0.0 MB | — | — |
| `subset.perturbation_norm_hvg` | `cold` | `bpcells-feature-h5` | 12.148 s | 1523.76x | 33.2 MB | amp=0.56x | — |
| `subset.all_perturbations_sweep` | `warm` | `bpcells-feature-h5` | >=46589.536 s | 781.77x | 50.0 MB | — | — |

### 2.4 Tier B — Tie-Breakers (`curation.*`, `stats.*`, `linalg.*`, `transforms.*`, `de.*`)

| Operation | Mode | System | Median Time | vs `csr-mem` | Peak Working RAM | Key Diagnostic / Guardrail | Verified |
|---|---:|---|---:|---:|---:|---|:---:|
| `stats.grouped_all_perturbations` | `warm` | `csr-mem` | >=20.000 s | 1.00x | 27197.5 MB | — | — |
| `transforms.control_subtract_pert_means` | `warm` | `csr-mem` | >=20.000 s | 1.00x | 12082.8 MB | — | — |
| `de.wilcoxon_pert_vs_control` | `warm` | `csr-mem` | 77.893 s | 1.00x | 4366.1 MB | ram=4366.1MB<=2048MB | — |
| `de.wilcoxon_pert_vs_rest` | `warm` | `csr-mem` | 89.054 s | 1.00x | 48792.7 MB | ram=48792.7MB<=2048MB | — |
| `stats.grouped_all_perturbations` | `warm` | `cscm-h5ad` | 5.050 s | 0.25x | 1861.4 MB | — | — |
| `transforms.control_subtract_pert_means` | `warm` | `cscm-h5ad` | >=20.000 s | 1.00x | 12079.6 MB | — | — |
| `de.wilcoxon_pert_vs_control` | `warm` | `cscm-h5ad` | 34.969 s | 0.45x | 1158.3 MB | ram=1158.3MB<=2048MB | — |
| `de.wilcoxon_pert_vs_rest` | `warm` | `cscm-h5ad` | 32.937 s | 0.37x | 1071.9 MB | ram=1071.9MB<=2048MB | — |
| `stats.grouped_all_perturbations` | `warm` | `cscm-zarr` | 4.988 s | 0.25x | 1862.3 MB | — | — |
| `transforms.control_subtract_pert_means` | `warm` | `cscm-zarr` | >=20.000 s | 1.00x | 12082.3 MB | — | — |
| `de.wilcoxon_pert_vs_control` | `warm` | `cscm-zarr` | 34.350 s | 0.44x | 1100.2 MB | ram=1100.2MB<=2048MB | — |
| `de.wilcoxon_pert_vs_rest` | `warm` | `cscm-zarr` | 32.485 s | 0.36x | 1070.1 MB | ram=1070.1MB<=2048MB | — |
| `stats.grouped_all_perturbations` | `warm` | `csr-h5ad` | >=20.000 s | 1.00x | 27157.6 MB | — | — |
| `transforms.control_subtract_pert_means` | `warm` | `csr-h5ad` | >=20.000 s | 1.00x | 12082.2 MB | — | — |
| `de.wilcoxon_pert_vs_control` | `warm` | `csr-h5ad` | 76.087 s | 0.98x | 4092.9 MB | ram=4092.9MB<=2048MB | — |
| `de.wilcoxon_pert_vs_rest` | `warm` | `csr-h5ad` | 84.023 s | 0.94x | 48657.1 MB | ram=48657.1MB<=2048MB | — |
| `stats.grouped_all_perturbations` | `warm` | `csr-zarr` | >=20.000 s | 1.00x | 27172.2 MB | — | — |
| `transforms.control_subtract_pert_means` | `warm` | `csr-zarr` | >=20.000 s | 1.00x | 12078.9 MB | — | — |
| `de.wilcoxon_pert_vs_control` | `warm` | `csr-zarr` | 77.067 s | 0.99x | 3915.4 MB | ram=3915.4MB<=2048MB | — |
| `de.wilcoxon_pert_vs_rest` | `warm` | `csr-zarr` | 82.495 s | 0.93x | 49005.5 MB | ram=49005.5MB<=2048MB | — |
| `stats.grouped_all_perturbations` | `warm` | `csc-mem` | >=20.000 s | 1.00x | 27172.2 MB | — | — |
| `transforms.control_subtract_pert_means` | `warm` | `csc-mem` | >=20.000 s | 1.00x | 12080.5 MB | — | — |
| `de.wilcoxon_pert_vs_control` | `warm` | `csc-mem` | 88.996 s | 1.14x | 14481.3 MB | ram=14481.3MB<=2048MB | — |
| `de.wilcoxon_pert_vs_rest` | `warm` | `csc-mem` | 112.469 s | 1.26x | 57082.1 MB | ram=57082.1MB<=2048MB | — |
| `stats.grouped_all_perturbations` | `warm` | `csc-h5ad` | >=20.000 s | 1.00x | 27173.0 MB | — | — |
| `transforms.control_subtract_pert_means` | `warm` | `csc-h5ad` | >=20.000 s | 1.00x | 12078.5 MB | — | — |
| `de.wilcoxon_pert_vs_control` | `warm` | `csc-h5ad` | 88.362 s | 1.13x | 15355.8 MB | ram=15355.8MB<=2048MB | — |
| `de.wilcoxon_pert_vs_rest` | `warm` | `csc-h5ad` | 108.547 s | 1.22x | 59663.2 MB | ram=59663.2MB<=2048MB | — |
| `stats.grouped_all_perturbations` | `warm` | `csc-zarr` | >=20.000 s | 1.00x | 27170.5 MB | — | — |
| `transforms.control_subtract_pert_means` | `warm` | `csc-zarr` | >=20.000 s | 1.00x | 12082.5 MB | — | — |
| `de.wilcoxon_pert_vs_control` | `warm` | `csc-zarr` | 89.109 s | 1.14x | 15385.9 MB | ram=15385.9MB<=2048MB | — |
| `de.wilcoxon_pert_vs_rest` | `warm` | `csc-zarr` | 108.247 s | 1.22x | 58984.2 MB | ram=58984.2MB<=2048MB | — |
| `stats.grouped_all_perturbations` | `warm` | `bpcells-cell` | >=20.000 s | 1.00x | 1916.2 MB | — | — |
| `transforms.control_subtract_pert_means` | `warm` | `bpcells-cell` | >=20.000 s | 1.00x | 10870.5 MB | — | — |
| `de.wilcoxon_pert_vs_control` | `warm` | `bpcells-cell` * | >=947090.146 s | 12158.89x | 616.7 MB | ram=616.7MB<=2048MB | — |
| `de.wilcoxon_pert_vs_rest` | `warm` | `bpcells-cell` * | >=34342.276 s | 385.63x | 5606.8 MB | ram=5606.8MB<=2048MB | — |
| `stats.grouped_all_perturbations` | `warm` | `bpcells-feature` | >=20.000 s | 1.00x | 3522.0 MB | — | — |
| `transforms.control_subtract_pert_means` | `warm` | `bpcells-feature` | >=20.000 s | 1.00x | 10870.5 MB | — | — |
| `de.wilcoxon_pert_vs_control` | `warm` | `bpcells-feature` * | >=937004.279 s | 12029.41x | 618.7 MB | ram=618.7MB<=2048MB | — |
| `de.wilcoxon_pert_vs_rest` | `warm` | `bpcells-feature` * | >=24616.061 s | 276.42x | 5010.7 MB | ram=5010.7MB<=2048MB | — |
| `stats.grouped_all_perturbations` | `warm` | `bpcells-cell-h5` | >=20.000 s | 1.00x | 1946.2 MB | — | — |
| `transforms.control_subtract_pert_means` | `warm` | `bpcells-cell-h5` | >=20.000 s | 1.00x | 10872.5 MB | — | — |
| `de.wilcoxon_pert_vs_control` | `warm` | `bpcells-cell-h5` * | >=966286.872 s | 12405.34x | 616.7 MB | ram=616.7MB<=2048MB | — |
| `de.wilcoxon_pert_vs_rest` | `warm` | `bpcells-cell-h5` * | >=40843.436 s | 458.64x | 4995.1 MB | ram=4995.1MB<=2048MB | — |
| `stats.grouped_all_perturbations` | `warm` | `bpcells-feature-h5` | >=20.000 s | 1.00x | 3670.8 MB | — | — |
| `transforms.control_subtract_pert_means` | `warm` | `bpcells-feature-h5` | >=20.000 s | 1.00x | 10872.5 MB | — | — |
| `de.wilcoxon_pert_vs_control` | `warm` | `bpcells-feature-h5` * | >=937349.934 s | 12033.85x | 616.7 MB | ram=616.7MB<=2048MB | — |
| `de.wilcoxon_pert_vs_rest` | `warm` | `bpcells-feature-h5` * | >=24960.085 s | 280.28x | 5620.4 MB | ram=5620.4MB<=2048MB | — |

#### Provenance & Disclosure Notes
- `*` `csr-mem` on `subset.all_perturbations_sweep` executed as `non_native` (generic per-group AnnData slice loop)
- `*` `csr-h5ad` on `subset.all_perturbations_sweep` executed as `non_native` (generic per-group AnnData slice loop)
- `*` `csr-zarr` on `subset.all_perturbations_sweep` executed as `non_native` (generic per-group AnnData slice loop)
- `*` `csc-mem` on `subset.all_perturbations_sweep` executed as `non_native` (generic per-group AnnData slice loop)
- `*` `csc-h5ad` on `subset.all_perturbations_sweep` executed as `non_native` (generic per-group AnnData slice loop)
- `*` `csc-zarr` on `subset.all_perturbations_sweep` executed as `non_native` (generic per-group AnnData slice loop)
- `*` `bpcells-cell` on `de.wilcoxon_pert_vs_control` executed as `non_native` (generic-R:ranks(gene_blocks))
- `*` `bpcells-cell` on `de.wilcoxon_pert_vs_rest` executed as `non_native` (generic-R:ranks(gene_blocks))
- `*` `bpcells-feature` on `de.wilcoxon_pert_vs_control` executed as `non_native` (generic-R:ranks(gene_blocks))
- `*` `bpcells-feature` on `de.wilcoxon_pert_vs_rest` executed as `non_native` (generic-R:ranks(gene_blocks))
- `*` `bpcells-cell-h5` on `de.wilcoxon_pert_vs_control` executed as `non_native` (generic-R:ranks(gene_blocks))
- `*` `bpcells-cell-h5` on `de.wilcoxon_pert_vs_rest` executed as `non_native` (generic-R:ranks(gene_blocks))
- `*` `bpcells-feature-h5` on `de.wilcoxon_pert_vs_control` executed as `non_native` (generic-R:ranks(gene_blocks))
- `*` `bpcells-feature-h5` on `de.wilcoxon_pert_vs_rest` executed as `non_native` (generic-R:ranks(gene_blocks))

---

## Dataset: `ts_1m` (`1,025,717 x 60,606`, `nnz = 3,372,448,182`, modality = `atlas`)

### 2.1 Compression Floor & Storage Footprint (`storage.footprint_and_open`)

- **Cover (1973) Lossless Combinatorial Two-Part Bounds (`bits/nnz`):** `1D-Col = 5.305` (`Shannon = 5.423`), `Sparsity-Unif = 5.014`, `Cluster-DP = 4.784`, **`Stratified-Best = 4.784`**
- **Generative NB Two-Part Code-Length Floor (`bits/nnz`):** `level_0_global = 8.052`, `level_1_per_feature = 5.305`, **`level_2_feature_plus_depth = 4.936`**

| System / Container | Raw `bits/nnz` | Both States `bits/nnz` | Ratio vs `level_2` Floor | Open RAM Growth | Open Latency (Warm) | Ingest Time (`storage.ingest_chunks`) |
|---|---:|---:|---:|---:|---:|---:|
| `csr-mem` | 96.02 | 192.04 | 19.45x | 38680.7 MB | 59.746 s | 143.205 s |
| `cscm-h5ad` | 6.42 | 6.42 | 1.30x | 2558.7 MB | 1.574 s | 43.827 s |
| `cscm-zarr` | 6.30 | 6.30 | 1.28x | 2653.2 MB | 1.721 s | 69.980 s |
| `csr-gather` | 96.02 | 192.04 | 19.45x | 38594.8 MB | 59.828 s | 163.718 s |
| `csr-h5ad` | 96.17 | 192.34 | 19.48x | 38606.5 MB | 60.573 s | 139.050 s |
| `csr-zarr` | 96.03 | 192.06 | 19.45x | 39776.4 MB | 61.471 s | 166.086 s |
| `csc-mem` | 96.00 | 192.00 | 19.45x | 38603.5 MB | 59.731 s | 555.807 s |
| `csc-h5ad` | 96.15 | 192.30 | 19.48x | 38621.4 MB | 60.499 s | 517.496 s |
| `csc-zarr` | 96.01 | 192.03 | 19.45x | 38845.1 MB | 61.644 s | 547.816 s |
| `bpcells-cell` | 13.75 | 13.75 | 2.79x | 42.4 MB | 851.7 ms | 51.091 s |
| `bpcells-feature` | 10.99 | 10.99 | 2.23x | 44.7 MB | 886.3 ms | 227.110 s |
| `bpcells-cell-h5` | 13.96 | 13.96 | 2.83x | 0.0 MB | 1.691 s | 53.950 s |
| `bpcells-feature-h5` | 11.18 | 11.18 | 2.26x | 0.0 MB | 1.658 s | 265.309 s |
| `csr-h5ad-gzip4` *(archival)* | 18.59 | — | 3.77x | — | — | 16.850 s |
| `csr-h5ad-lzf` *(archival)* | 43.20 | — | 8.75x | — | — | 6.184 s |
| `csr-zarr-zstd` *(archival)* | 12.40 | — | 2.51x | — | — | 959.4 ms |
| `csr-byteshuffle-zstd22` *(archival)* | 8.33 | — | 1.69x | — | — | 8.898 s |
| `csc-byteshuffle-zstd22` *(archival)* | 7.28 | — | 1.48x | — | — | 9.267 s |
| `csr-lzma-9e` *(archival)* | 8.78 | — | 1.78x | — | — | 27.882 s |
| `csc-lzma-9e` *(archival)* | 8.27 | — | 1.67x | — | — | 27.080 s |

### 2.2 Tier A — Decisive CPU/Disk Operations (`batch.*`, `subset.*`, `storage.*`)

| Operation | Mode | System | Median Time | vs `csr-mem` | Peak Working RAM | Key Diagnostic / Guardrail | Verified |
|---|---:|---|---:|---:|---:|---|:---:|
| `storage.ingest_chunks` | `warm` | `csr-mem` | 143.205 s | 1.00x | 64468.9 MB | — | — |
| `storage.footprint_and_open` | `warm` | `csr-mem` | 59.746 s | 1.00x | 0.0 MB | — | — |
| `batch.epoch_hvg_256` | `warm` | `csr-mem` | >=29.831 s | 1.00x | 0.0 MB | — | — |
| `batch.epoch_all_4096` | `warm` | `csr-mem` | >=8895.669 s | 1.00x | 38731.3 MB | — | — |
| `subset.sample_block` | `warm` | `csr-mem` | 17.433 s | 1.00x | 39284.6 MB | — | — |
| `subset.cluster_raw` | `warm` | `csr-mem` | 16.512 s | 1.00x | 38910.3 MB | — | — |
| `subset.cluster_norm_hvg` | `warm` | `csr-mem` | 301.8 ms | 1.00x | 505.4 MB | — | — |
| `subset.random_4096` | `warm` | `csr-mem` | 16.351 s | 1.00x | 38754.6 MB | — | — |
| `subset.random_1000` | `warm` | `csr-mem` | 16.289 s | 1.00x | 38705.5 MB | — | — |
| `storage.ingest_chunks` | `warm` | `cscm-h5ad` | 43.827 s | 0.31x | 51607.4 MB | — | — |
| `storage.footprint_and_open` | `warm` | `cscm-h5ad` | 1.574 s | 0.03x | 0.0 MB | — | — |
| `storage.footprint_and_open` | `cold` | `cscm-h5ad` | 5.055 s | 0.08x | 0.0 MB | amp=1.00x | — |
| `batch.epoch_hvg_256` | `warm` | `cscm-h5ad` | 18.773 s | 0.63x | 0.0 MB | producer=18.641 s | — |
| `batch.epoch_hvg_256` | `cold` | `cscm-h5ad` | >=361.897 s | 12.13x | 0.0 MB | amp=0.14x | — |
| `batch.epoch_all_4096` | `warm` | `cscm-h5ad` | 9.555 s | 0.00x | 210.1 MB | producer=6.914 s | — |
| `batch.epoch_all_4096` | `cold` | `cscm-h5ad` | >=85.399 s | 0.01x | 205.8 MB | amp=0.60x | — |
| `subset.sample_block` | `warm` | `cscm-h5ad` | 137.3 ms | 0.01x | 0.0 MB | — | — |
| `subset.sample_block` | `cold` | `cscm-h5ad` | 1.293 s | 0.07x | 286.3 MB | amp=0.15x | — |
| `subset.cluster_raw` | `warm` | `cscm-h5ad` | 74.6 ms | 0.00x | 0.0 MB | — | — |
| `subset.cluster_raw` | `cold` | `cscm-h5ad` | 682.1 ms | 0.04x | 0.0 MB | amp=0.06x | — |
| `subset.cluster_norm_hvg` | `warm` | `cscm-h5ad` | 26.0 ms | 0.09x | 0.0 MB | — | — |
| `subset.cluster_norm_hvg` | `cold` | `cscm-h5ad` | 627.9 ms | 2.08x | 0.0 MB | amp=0.06x | — |
| `subset.random_4096` | `warm` | `cscm-h5ad` | 24.5 ms | 0.00x | 0.0 MB | — | — |
| `subset.random_4096` | `cold` | `cscm-h5ad` | 272.1 ms | 0.02x | 0.0 MB | amp=0.02x | — |
| `subset.random_1000` | `warm` | `cscm-h5ad` | 9.00 ms | 0.00x | 0.0 MB | — | — |
| `subset.random_1000` | `cold` | `cscm-h5ad` | 127.6 ms | 0.01x | 0.0 MB | amp=0.01x | — |
| `storage.ingest_chunks` | `warm` | `cscm-zarr` | 69.980 s | 0.49x | 51535.7 MB | — | — |
| `storage.footprint_and_open` | `warm` | `cscm-zarr` | 1.721 s | 0.03x | 0.0 MB | — | — |
| `storage.footprint_and_open` | `cold` | `cscm-zarr` | 4.729 s | 0.08x | 0.0 MB | amp=1.00x | — |
| `batch.epoch_hvg_256` | `warm` | `cscm-zarr` | 18.259 s | 0.61x | 0.0 MB | producer=18.122 s | — |
| `batch.epoch_hvg_256` | `cold` | `cscm-zarr` | >=2277.107 s | 76.33x | 38.2 MB | amp=1.00x | — |
| `batch.epoch_all_4096` | `warm` | `cscm-zarr` | 9.058 s | 0.00x | 46.9 MB | producer=6.494 s | — |
| `batch.epoch_all_4096` | `cold` | `cscm-zarr` | >=1561.893 s | 0.18x | 153.8 MB | amp=1.00x | — |
| `subset.sample_block` | `warm` | `cscm-zarr` | 135.4 ms | 0.01x | 0.0 MB | — | — |
| `subset.sample_block` | `cold` | `cscm-zarr` | >=20.000 s | 1.15x | 276.7 MB | — | — |
| `subset.cluster_raw` | `warm` | `cscm-zarr` | 76.7 ms | 0.00x | 0.0 MB | — | — |
| `subset.cluster_raw` | `cold` | `cscm-zarr` | 14.592 s | 0.88x | 0.0 MB | amp=1.00x | — |
| `subset.cluster_norm_hvg` | `warm` | `cscm-zarr` | 35.2 ms | 0.12x | 0.0 MB | — | — |
| `subset.cluster_norm_hvg` | `cold` | `cscm-zarr` | 14.542 s | 48.18x | 0.0 MB | amp=1.00x | — |
| `subset.random_4096` | `warm` | `cscm-zarr` | 31.4 ms | 0.00x | 0.0 MB | — | — |
| `subset.random_4096` | `cold` | `cscm-zarr` | 7.132 s | 0.44x | 0.0 MB | amp=1.00x | — |
| `subset.random_1000` | `warm` | `cscm-zarr` | 10.5 ms | 0.00x | 0.0 MB | — | — |
| `subset.random_1000` | `cold` | `cscm-zarr` | 3.059 s | 0.19x | 0.0 MB | amp=0.81x | — |
| `storage.ingest_chunks` | `warm` | `csr-gather` | 163.718 s | 1.14x | 64582.9 MB | — | — |
| `storage.footprint_and_open` | `warm` | `csr-gather` | 59.828 s | 1.00x | 0.0 MB | — | — |
| `batch.epoch_hvg_256` | `warm` | `csr-gather` | 8.393 s | 0.28x | 0.0 MB | producer=7.714 s | — |
| `batch.epoch_all_4096` | `warm` | `csr-gather` | >=15058.634 s | 1.69x | 38530.8 MB | — | — |
| `subset.sample_block` | `warm` | `csr-gather` | >=20.000 s | 1.15x | 25726.6 MB | — | — |
| `subset.cluster_raw` | `warm` | `csr-gather` | >=20.000 s | 1.21x | 38594.6 MB | — | — |
| `subset.cluster_norm_hvg` | `warm` | `csr-gather` | 9.66 ms | 0.03x | 0.0 MB | — | — |
| `subset.random_4096` | `warm` | `csr-gather` | >=20.000 s | 1.22x | 25728.6 MB | — | — |
| `subset.random_1000` | `warm` | `csr-gather` | >=20.000 s | 1.23x | 38590.6 MB | — | — |
| `storage.ingest_chunks` | `warm` | `csr-h5ad` | 139.050 s | 0.97x | 64584.0 MB | — | — |
| `storage.footprint_and_open` | `warm` | `csr-h5ad` | 60.573 s | 1.01x | 0.0 MB | — | — |
| `storage.footprint_and_open` | `cold` | `csr-h5ad` | 60.539 s | 1.01x | 0.0 MB | amp=0.50x | — |
| `batch.epoch_hvg_256` | `warm` | `csr-h5ad` | >=540754.673 s | 18127.57x | 38594.4 MB | — | — |
| `batch.epoch_hvg_256` | `cold` | `csr-h5ad` | >=238515.750 s | 7995.70x | 38594.4 MB | amp=0.50x | — |
| `batch.epoch_all_4096` | `warm` | `csr-h5ad` | >=1109.138 s | 0.12x | 308.5 MB | — | — |
| `batch.epoch_all_4096` | `cold` | `csr-h5ad` | >=1108.940 s | 0.12x | 307.6 MB | amp=0.19x | — |
| `subset.sample_block` | `warm` | `csr-h5ad` | 15.546 s | 0.89x | 890.4 MB | — | — |
| `subset.sample_block` | `cold` | `csr-h5ad` | >=20.000 s | 1.15x | 424.0 MB | — | — |
| `subset.cluster_raw` | `warm` | `csr-h5ad` | 8.995 s | 0.54x | 253.5 MB | — | — |
| `subset.cluster_raw` | `cold` | `csr-h5ad` | 15.128 s | 0.92x | 255.8 MB | amp=0.13x | — |
| `subset.cluster_norm_hvg` | `warm` | `csr-h5ad` | >=20.000 s | 66.26x | 39132.2 MB | — | — |
| `subset.cluster_norm_hvg` | `cold` | `csr-h5ad` | >=20.000 s | 66.26x | 38594.7 MB | — | — |
| `subset.random_4096` | `warm` | `csr-h5ad` | 5.366 s | 0.33x | 47.8 MB | — | — |
| `subset.random_4096` | `cold` | `csr-h5ad` | 5.373 s | 0.33x | 51.7 MB | amp=0.05x | — |
| `subset.random_1000` | `warm` | `csr-h5ad` | 1.142 s | 0.07x | 0.0 MB | — | — |
| `subset.random_1000` | `cold` | `csr-h5ad` | 1.407 s | 0.09x | 0.0 MB | amp=0.01x | — |
| `storage.ingest_chunks` | `warm` | `csr-zarr` | 166.086 s | 1.16x | 64656.9 MB | — | — |
| `storage.footprint_and_open` | `warm` | `csr-zarr` | 61.471 s | 1.03x | 0.0 MB | — | — |
| `storage.footprint_and_open` | `cold` | `csr-zarr` | 61.377 s | 1.03x | 0.0 MB | amp=0.50x | — |
| `batch.epoch_hvg_256` | `warm` | `csr-zarr` | >=2395.890 s | 80.32x | 239.0 MB | — | — |
| `batch.epoch_hvg_256` | `cold` | `csr-zarr` | >=2393.760 s | 80.25x | 22.9 MB | amp=0.17x | — |
| `batch.epoch_all_4096` | `warm` | `csr-zarr` | >=3130.816 s | 0.35x | 2152.9 MB | — | — |
| `batch.epoch_all_4096` | `cold` | `csr-zarr` | >=3124.651 s | 0.35x | 668.3 MB | amp=0.21x | — |
| `subset.sample_block` | `warm` | `csr-zarr` | >=20.000 s | 1.15x | 8778.7 MB | — | — |
| `subset.sample_block` | `cold` | `csr-zarr` | >=20.000 s | 1.15x | 4368.2 MB | — | — |
| `subset.cluster_raw` | `warm` | `csr-zarr` | >=20.000 s | 1.21x | 1277.5 MB | — | — |
| `subset.cluster_raw` | `cold` | `csr-zarr` | >=20.000 s | 1.21x | 2926.0 MB | — | — |
| `subset.cluster_norm_hvg` | `warm` | `csr-zarr` | >=20.000 s | 66.26x | 4583.9 MB | — | — |
| `subset.cluster_norm_hvg` | `cold` | `csr-zarr` | >=20.000 s | 66.26x | 265.5 MB | — | — |
| `subset.random_4096` | `warm` | `csr-zarr` | 13.730 s | 0.84x | 0.0 MB | — | — |
| `subset.random_4096` | `cold` | `csr-zarr` | 14.153 s | 0.87x | 307.0 MB | amp=0.12x | — |
| `subset.random_1000` | `warm` | `csr-zarr` | 2.193 s | 0.13x | 0.0 MB | — | — |
| `subset.random_1000` | `cold` | `csr-zarr` | 2.934 s | 0.18x | 0.0 MB | amp=0.03x | — |
| `storage.ingest_chunks` | `warm` | `csc-mem` | 555.807 s | 3.88x | 65817.2 MB | — | — |
| `storage.footprint_and_open` | `warm` | `csc-mem` | 59.731 s | 1.00x | 0.0 MB | — | — |
| `batch.epoch_hvg_256` | `warm` | `csc-mem` | >=51800.830 s | 1736.50x | 0.2 MB | — | — |
| `batch.epoch_all_4096` | `warm` | `csc-mem` | >=18427.561 s | 2.07x | 38661.1 MB | — | — |
| `subset.sample_block` | `warm` | `csc-mem` | >=20.000 s | 1.15x | 25727.7 MB | — | — |
| `subset.cluster_raw` | `warm` | `csc-mem` | >=20.000 s | 1.21x | 38592.6 MB | — | — |
| `subset.cluster_norm_hvg` | `warm` | `csc-mem` | 15.240 s | 50.49x | 619.0 MB | — | — |
| `subset.random_4096` | `warm` | `csc-mem` | >=20.000 s | 1.22x | 25729.8 MB | — | — |
| `subset.random_1000` | `warm` | `csc-mem` | >=20.000 s | 1.23x | 38594.6 MB | — | — |
| `storage.ingest_chunks` | `warm` | `csc-h5ad` | 517.496 s | 3.61x | 65814.8 MB | — | — |
| `storage.footprint_and_open` | `warm` | `csc-h5ad` | 60.499 s | 1.01x | 0.0 MB | — | — |
| `storage.footprint_and_open` | `cold` | `csc-h5ad` | 60.475 s | 1.01x | 0.0 MB | amp=0.50x | — |
| `batch.epoch_hvg_256` | `warm` | `csc-h5ad` | >=242158.209 s | 8117.80x | 39905.8 MB | — | — |
| `batch.epoch_hvg_256` | `cold` | `csc-h5ad` | >=241911.604 s | 8109.53x | 39865.0 MB | amp=0.50x | — |
| `batch.epoch_all_4096` | `warm` | `csc-h5ad` | >=18424.343 s | 2.07x | 38709.7 MB | — | — |
| `batch.epoch_all_4096` | `cold` | `csc-h5ad` | >=18430.553 s | 2.07x | 38695.0 MB | amp=0.50x | — |
| `subset.sample_block` | `warm` | `csc-h5ad` | >=20.000 s | 1.15x | 38594.6 MB | — | — |
| `subset.sample_block` | `cold` | `csc-h5ad` | >=20.000 s | 1.15x | 38594.6 MB | — | — |
| `subset.cluster_raw` | `warm` | `csc-h5ad` | >=20.000 s | 1.21x | 38594.6 MB | — | — |
| `subset.cluster_raw` | `cold` | `csc-h5ad` | >=20.000 s | 1.21x | 38593.6 MB | — | — |
| `subset.cluster_norm_hvg` | `warm` | `csc-h5ad` | >=20.000 s | 66.26x | 38594.6 MB | — | — |
| `subset.cluster_norm_hvg` | `cold` | `csc-h5ad` | >=20.000 s | 66.26x | 38594.6 MB | — | — |
| `subset.random_4096` | `warm` | `csc-h5ad` | >=20.000 s | 1.22x | 38594.6 MB | — | — |
| `subset.random_4096` | `cold` | `csc-h5ad` | >=20.000 s | 1.22x | 38594.6 MB | — | — |
| `subset.random_1000` | `warm` | `csc-h5ad` | >=20.000 s | 1.23x | 38594.6 MB | — | — |
| `subset.random_1000` | `cold` | `csc-h5ad` | >=20.000 s | 1.23x | 38594.6 MB | — | — |
| `storage.ingest_chunks` | `warm` | `csc-zarr` | 547.816 s | 3.83x | 65943.2 MB | — | — |
| `storage.footprint_and_open` | `warm` | `csc-zarr` | 61.644 s | 1.03x | 0.0 MB | — | — |
| `storage.footprint_and_open` | `cold` | `csc-zarr` | 61.416 s | 1.03x | 0.0 MB | amp=0.50x | — |
| `batch.epoch_hvg_256` | `warm` | `csc-zarr` | >=327466.229 s | 10977.56x | 42492.8 MB | — | — |
| `batch.epoch_hvg_256` | `cold` | `csc-zarr` | >=357277.406 s | 11976.91x | 41189.5 MB | amp=0.50x | — |
| `batch.epoch_all_4096` | `warm` | `csc-zarr` | >=22118.388 s | 2.49x | 42541.7 MB | — | — |
| `batch.epoch_all_4096` | `cold` | `csc-zarr` | >=22873.425 s | 2.57x | 41273.0 MB | amp=0.50x | — |
| `subset.sample_block` | `warm` | `csc-zarr` | >=20.000 s | 1.15x | 31874.4 MB | — | — |
| `subset.sample_block` | `cold` | `csc-zarr` | >=20.000 s | 1.15x | 14675.3 MB | — | — |
| `subset.cluster_raw` | `warm` | `csc-zarr` | >=20.000 s | 1.21x | 34882.8 MB | — | — |
| `subset.cluster_raw` | `cold` | `csc-zarr` | >=20.000 s | 1.21x | 4447.6 MB | — | — |
| `subset.cluster_norm_hvg` | `warm` | `csc-zarr` | >=20.000 s | 66.26x | 4009.3 MB | — | — |
| `subset.cluster_norm_hvg` | `cold` | `csc-zarr` | >=20.000 s | 66.26x | 8213.8 MB | — | — |
| `subset.random_4096` | `warm` | `csc-zarr` | >=20.000 s | 1.22x | 15827.5 MB | — | — |
| `subset.random_4096` | `cold` | `csc-zarr` | >=20.000 s | 1.22x | 5096.5 MB | — | — |
| `subset.random_1000` | `warm` | `csc-zarr` | >=20.000 s | 1.23x | 19936.0 MB | — | — |
| `subset.random_1000` | `cold` | `csc-zarr` | >=20.000 s | 1.23x | 16929.3 MB | — | — |
| `storage.ingest_chunks` | `warm` | `bpcells-cell` | 51.091 s | 0.36x | 0.0 MB | — | — |
| `storage.footprint_and_open` | `warm` | `bpcells-cell` | 851.7 ms | 0.01x | 0.0 MB | — | — |
| `storage.footprint_and_open` | `cold` | `bpcells-cell` | 961.7 ms | 0.02x | 0.0 MB | amp=0.01x | — |
| `batch.epoch_hvg_256` | `warm` | `bpcells-cell` | >=596.696 s | 20.00x | 28.3 MB | — | — |
| `batch.epoch_hvg_256` | `cold` | `bpcells-cell` | >=624.314 s | 20.93x | 54.2 MB | amp=0.45x | — |
| `batch.epoch_all_4096` | `warm` | `bpcells-cell` | >=332.639 s | 0.04x | 639.4 MB | — | — |
| `batch.epoch_all_4096` | `cold` | `bpcells-cell` | >=610.604 s | 0.07x | 387.8 MB | amp=0.51x | — |
| `subset.sample_block` | `warm` | `bpcells-cell` | >=20.000 s | 1.15x | 3152.3 MB | — | — |
| `subset.sample_block` | `cold` | `bpcells-cell` | >=20.000 s | 1.15x | 2800.2 MB | — | — |
| `subset.cluster_raw` | `warm` | `bpcells-cell` | >=20.000 s | 1.21x | 0.0 MB | — | — |
| `subset.cluster_raw` | `cold` | `bpcells-cell` | >=20.000 s | 1.21x | 3237.6 MB | — | — |
| `subset.cluster_norm_hvg` | `warm` | `bpcells-cell` | 1.873 s | 6.21x | 0.0 MB | — | — |
| `subset.cluster_norm_hvg` | `cold` | `bpcells-cell` | 11.573 s | 38.34x | 105.4 MB | amp=0.62x | — |
| `subset.random_4096` | `warm` | `bpcells-cell` | 3.778 s | 0.23x | 485.1 MB | — | — |
| `subset.random_4096` | `cold` | `bpcells-cell` | 4.103 s | 0.25x | 362.9 MB | amp=0.11x | — |
| `subset.random_1000` | `warm` | `bpcells-cell` | 796.1 ms | 0.05x | 14.7 MB | — | — |
| `subset.random_1000` | `cold` | `bpcells-cell` | 1.348 s | 0.08x | 55.3 MB | amp=0.04x | — |
| `storage.ingest_chunks` | `warm` | `bpcells-feature` | 227.110 s | 1.59x | 0.0 MB | — | — |
| `storage.footprint_and_open` | `warm` | `bpcells-feature` | 886.3 ms | 0.01x | 0.0 MB | — | — |
| `storage.footprint_and_open` | `cold` | `bpcells-feature` | 949.0 ms | 0.02x | 0.0 MB | amp=0.01x | — |
| `batch.epoch_hvg_256` | `warm` | `bpcells-feature` | >=1772.582 s | 59.42x | 5.0 MB | — | — |
| `batch.epoch_hvg_256` | `cold` | `bpcells-feature` | >=1844.691 s | 61.84x | 77.8 MB | amp=0.10x | — |
| `batch.epoch_all_4096` | `warm` | `bpcells-feature` | >=6424.336 s | 0.72x | 585.5 MB | — | — |
| `batch.epoch_all_4096` | `cold` | `bpcells-feature` | >=6186.975 s | 0.70x | 427.9 MB | amp=1.00x | — |
| `subset.sample_block` | `warm` | `bpcells-feature` | >=20.000 s | 1.15x | 2886.6 MB | — | — |
| `subset.sample_block` | `cold` | `bpcells-feature` | >=20.000 s | 1.15x | 2870.9 MB | — | — |
| `subset.cluster_raw` | `warm` | `bpcells-feature` | >=20.000 s | 1.21x | 0.0 MB | — | — |
| `subset.cluster_raw` | `cold` | `bpcells-feature` | >=20.000 s | 1.21x | 3133.5 MB | — | — |
| `subset.cluster_norm_hvg` | `warm` | `bpcells-feature` | 1.099 s | 3.64x | 7.6 MB | — | — |
| `subset.cluster_norm_hvg` | `cold` | `bpcells-feature` | 2.060 s | 6.83x | 175.3 MB | amp=0.10x | — |
| `subset.random_4096` | `warm` | `bpcells-feature` | 14.558 s | 0.89x | 403.6 MB | — | — |
| `subset.random_4096` | `cold` | `bpcells-feature` | 13.580 s | 0.83x | 365.8 MB | amp=1.00x | — |
| `subset.random_1000` | `warm` | `bpcells-feature` | 10.555 s | 0.65x | 47.6 MB | — | — |
| `subset.random_1000` | `cold` | `bpcells-feature` | 12.031 s | 0.74x | 12.9 MB | amp=1.00x | — |
| `storage.ingest_chunks` | `warm` | `bpcells-cell-h5` | 53.950 s | 0.38x | 7.7 MB | — | — |
| `storage.footprint_and_open` | `warm` | `bpcells-cell-h5` | 1.691 s | 0.03x | 0.0 MB | — | — |
| `storage.footprint_and_open` | `cold` | `bpcells-cell-h5` | 1.939 s | 0.03x | 0.0 MB | amp=0.02x | — |
| `batch.epoch_hvg_256` | `warm` | `bpcells-cell-h5` | >=3012.677 s | 100.99x | 27.5 MB | — | — |
| `batch.epoch_hvg_256` | `cold` | `bpcells-cell-h5` | >=3162.012 s | 106.00x | 7.6 MB | amp=0.44x | — |
| `batch.epoch_all_4096` | `warm` | `bpcells-cell-h5` | >=1458.903 s | 0.16x | 708.6 MB | — | — |
| `batch.epoch_all_4096` | `cold` | `bpcells-cell-h5` | >=3039.199 s | 0.34x | 508.4 MB | amp=0.50x | — |
| `subset.sample_block` | `warm` | `bpcells-cell-h5` | >=20.000 s | 1.15x | 958.7 MB | — | — |
| `subset.sample_block` | `cold` | `bpcells-cell-h5` | >=20.000 s | 1.15x | 633.3 MB | — | — |
| `subset.cluster_raw` | `warm` | `bpcells-cell-h5` | >=20.000 s | 1.21x | 0.0 MB | — | — |
| `subset.cluster_raw` | `cold` | `bpcells-cell-h5` | >=20.000 s | 1.21x | 1062.2 MB | — | — |
| `subset.cluster_norm_hvg` | `warm` | `bpcells-cell-h5` | >=20.000 s | 66.26x | 0.0 MB | — | — |
| `subset.cluster_norm_hvg` | `cold` | `bpcells-cell-h5` | >=20.000 s | 66.26x | 64.0 MB | — | — |
| `subset.random_4096` | `warm` | `bpcells-cell-h5` | 10.211 s | 0.62x | 101.7 MB | — | — |
| `subset.random_4096` | `cold` | `bpcells-cell-h5` | 14.817 s | 0.91x | 409.6 MB | amp=0.33x | — |
| `subset.random_1000` | `warm` | `bpcells-cell-h5` | 2.619 s | 0.16x | 58.8 MB | — | — |
| `subset.random_1000` | `cold` | `bpcells-cell-h5` | 5.204 s | 0.32x | 77.4 MB | amp=0.13x | — |
| `storage.ingest_chunks` | `warm` | `bpcells-feature-h5` | 265.309 s | 1.85x | 0.0 MB | — | — |
| `storage.footprint_and_open` | `warm` | `bpcells-feature-h5` | 1.658 s | 0.03x | 0.0 MB | — | — |
| `storage.footprint_and_open` | `cold` | `bpcells-feature-h5` | 1.876 s | 0.03x | 0.0 MB | amp=0.02x | — |
| `batch.epoch_hvg_256` | `warm` | `bpcells-feature-h5` | >=7678.180 s | 257.39x | 30.6 MB | — | — |
| `batch.epoch_hvg_256` | `cold` | `bpcells-feature-h5` | >=7593.213 s | 254.55x | 0.0 MB | amp=0.17x | — |
| `batch.epoch_all_4096` | `warm` | `bpcells-feature-h5` | >=8995.383 s | 1.01x | 558.9 MB | — | — |
| `batch.epoch_all_4096` | `cold` | `bpcells-feature-h5` | >=13024.571 s | 1.46x | 507.6 MB | amp=0.99x | — |
| `subset.sample_block` | `warm` | `bpcells-feature-h5` | >=20.000 s | 1.15x | 2193.8 MB | — | — |
| `subset.sample_block` | `cold` | `bpcells-feature-h5` | >=20.000 s | 1.15x | 1167.3 MB | — | — |
| `subset.cluster_raw` | `warm` | `bpcells-feature-h5` | >=20.000 s | 1.21x | 5.0 MB | — | — |
| `subset.cluster_raw` | `cold` | `bpcells-feature-h5` | >=20.000 s | 1.21x | 470.2 MB | — | — |
| `subset.cluster_norm_hvg` | `warm` | `bpcells-feature-h5` | 4.534 s | 15.02x | 6.8 MB | — | — |
| `subset.cluster_norm_hvg` | `cold` | `bpcells-feature-h5` | 5.895 s | 19.53x | 28.8 MB | amp=0.17x | — |
| `subset.random_4096` | `warm` | `bpcells-feature-h5` | >=20.000 s | 1.22x | 100.1 MB | — | — |
| `subset.random_4096` | `cold` | `bpcells-feature-h5` | >=20.000 s | 1.22x | 149.5 MB | — | — |
| `subset.random_1000` | `warm` | `bpcells-feature-h5` | >=20.000 s | 1.23x | 0.0 MB | — | — |
| `subset.random_1000` | `cold` | `bpcells-feature-h5` | >=20.000 s | 1.23x | 70.0 MB | — | — |

### 2.3 Tier A — GPU Batch Loading & PyTorch Training (`gpu_loader.*`, `gpu_train.*`)

| Operation | System | Throughput (`cells/s`) | Step/Batch Median | `device B/nnz` | Peak GPU VRAM | PCIe H2D/Batch | Verified |
|---|---|---:|---:|---:|---:|---:|:---:|
| `gpu_loader.dense_hvg_256` | `csr-mem` | 135,494 | 0.24 ms | 0.00 | 3.9 MB | 2.05 MB | — |
| `gpu_loader.dense_hvg_4096` | `csr-mem` | 85,673 | 2.76 ms | 0.00 | 64.0 MB | 32.77 MB | — |
| `gpu_loader.dense_all_4096` | `csr-mem` | 10,656 | 80.69 ms | 0.00 | 1893.9 MB | 992.97 MB | — |
| `gpu_loader.sparse_csr_4096` | `csr-mem` | 8,973 | 100.63 ms | 0.00 | 208.4 MB | 0.00 MB | — |
| `gpu_loader.tokens_4096` | `csr-mem` | 962 | 8.74 ms | 0.00 | 48.0 MB | 33.57 MB | — |
| `gpu_train.count_vae_epoch` | `csr-mem` | 27,008 | 35.27 ms | 0.00 | 704.0 MB | 32.77 MB | — |
| `gpu_train.token_transformer` | `csr-mem` | 157 | 818.17 ms | 0.00 | 16435.9 MB | 1.05 MB | — |
| `gpu_loader.dense_hvg_256` | `cscm-h5ad` | 484,632 | 0.03 ms | 0.78 | 2541.3 MB | 0.00 MB | — |
| `gpu_loader.dense_hvg_4096` | `cscm-h5ad` | 3,607,952 | 0.53 ms | 0.78 | 2717.1 MB | 0.00 MB | — |
| `gpu_loader.dense_hvg_4096_stream` | `cscm-h5ad` | 1,386,522 | 0.48 ms | 0.00 | 228.5 MB | 10.55 MB | — |
| `gpu_loader.dense_all_4096` | `cscm-h5ad` | 556,224 | 6.79 ms | 0.78 | 8203.4 MB | 0.00 MB | — |
| `gpu_loader.sparse_csr_4096` | `cscm-h5ad` | 1,774,791 | 0.03 ms | 0.78 | 3463.5 MB | 0.00 MB | — |
| `gpu_loader.tokens_4096` | `cscm-h5ad` | 2,136,449 | 0.03 ms | 0.78 | 2625.4 MB | 0.00 MB | — |
| `gpu_train.count_vae_epoch` | `cscm-h5ad` | 241,415 | 16.96 ms | 0.78 | 3413.0 MB | 0.00 MB | — |
| `gpu_train.token_transformer` | `cscm-h5ad` | 158 | 811.63 ms | 0.00 | 16439.8 MB | 0.36 MB | — |
| `gpu_loader.dense_hvg_256` | `cscm-zarr` | 475,903 | 0.03 ms | 0.78 | 2541.3 MB | 0.00 MB | — |
| `gpu_loader.dense_hvg_4096` | `cscm-zarr` | 3,649,069 | 0.52 ms | 0.78 | 2717.1 MB | 0.00 MB | — |
| `gpu_loader.dense_hvg_4096_stream` | `cscm-zarr` | 1,404,655 | 0.48 ms | 0.00 | 228.5 MB | 10.55 MB | — |
| `gpu_loader.dense_all_4096` | `cscm-zarr` | 556,891 | 6.79 ms | 0.78 | 8203.4 MB | 0.00 MB | — |
| `gpu_loader.sparse_csr_4096` | `cscm-zarr` | 1,807,299 | 0.03 ms | 0.78 | 3463.5 MB | 0.00 MB | — |
| `gpu_loader.tokens_4096` | `cscm-zarr` | 2,146,782 | 0.03 ms | 0.78 | 2625.4 MB | 0.00 MB | — |
| `gpu_train.count_vae_epoch` | `cscm-zarr` | 241,733 | 16.92 ms | 0.78 | 3413.0 MB | 0.00 MB | — |
| `gpu_train.token_transformer` | `cscm-zarr` | 158 | 808.85 ms | 0.00 | 16439.8 MB | 0.36 MB | — |
| `gpu_loader.dense_hvg_256` | `csr-h5ad` | 4,108 | 0.36 ms | 0.00 | 3.9 MB | 2.05 MB | — |
| `gpu_loader.dense_hvg_4096` | `csr-h5ad` | 3,999 | 2.77 ms | 0.00 | 64.0 MB | 32.77 MB | — |
| `gpu_loader.dense_all_4096` | `csr-h5ad` | 2,769 | 80.61 ms | 0.00 | 1893.9 MB | 992.97 MB | — |
| `gpu_train.count_vae_epoch` | `csr-h5ad` | 4,737 | 928.64 ms | 0.00 | 704.0 MB | 32.77 MB | — |

### 2.4 Tier B — Tie-Breakers (`curation.*`, `stats.*`, `linalg.*`, `transforms.*`, `de.*`)

| Operation | Mode | System | Median Time | vs `csr-mem` | Peak Working RAM | Key Diagnostic / Guardrail | Verified |
|---|---:|---|---:|---:|---:|---|:---:|
| `curation.shuffle_subset_80pct` | `warm` | `csr-mem` | 184.298 s | 1.00x | 100409.4 MB | ram=100409.4MB<=2048MB | — |
| `curation.concat_8_shards_union` | `warm` | `csr-mem` | >=180.000 s | 1.00x | 0.0 MB | ram=0.0MB<=2048MB | — |
| `curation.sort_by_condition` | `warm` | `csr-mem` | 194.688 s | 1.00x | 76862.9 MB | ram=76862.9MB<=2048MB | — |
| `stats.subset_0p1pct_raw` | `warm` | `csr-mem` | 63.5 ms | 1.00x | 18.9 MB | prop=0.003 | — |
| `stats.subset_0p1pct_norm` | `warm` | `csr-mem` | 43.2 ms | 1.00x | 0.0 MB | prop=0.013 | — |
| `stats.subset_cluster_norm` | `warm` | `csr-mem` | 605.4 ms | 1.00x | 753.3 MB | prop=0.184 | — |
| `linalg.spmm_right_all_64` | `warm` | `csr-mem` | >=20.000 s | 1.00x | 26245.4 MB | R/L=1.00, norm/raw=1.00x | — |
| `linalg.spmm_left_all_64` | `warm` | `csr-mem` | >=20.000 s | 1.00x | 26481.0 MB | R/L=1.00 | — |
| `linalg.spmm_left_subset_0p1pct` | `warm` | `csr-mem` | 168.9 ms | 1.00x | 0.0 MB | prop=0.008 | — |
| `linalg.spmm_left_subset_cluster` | `warm` | `csr-mem` | 1.748 s | 1.00x | 482.6 MB | prop=0.087 | — |
| `linalg.pca_hvg_50` | `warm` | `csr-mem` | >=20.000 s | 1.00x | 3874.9 MB | — | — |
| `linalg.pathway_scores_512` | `warm` | `csr-mem` | >=20.000 s | 1.00x | 55.2 MB | — | — |
| `transforms.tfidf_spmm_64` | `warm` | `csr-mem` | >=20.000 s | 1.00x | 26230.6 MB | — | — |
| `transforms.tfidf_pca_50` | `warm` | `csr-mem` | >=20.000 s | 1.00x | 2846.9 MB | — | — |
| `transforms.control_subtract_spmm_64` | `warm` | `csr-mem` | >=20.000 s | 1.00x | 26230.6 MB | — | — |
| `transforms.control_subtract_batch_hvg` | `warm` | `csr-mem` | 528.5 ms | 1.00x | 0.0 MB | producer=505.2 ms | — |
| `transforms.zscore_spmm_64` | `warm` | `csr-mem` | >=20.000 s | 1.00x | 26259.1 MB | — | — |
| `transforms.zscore_batch_hvg` | `warm` | `csr-mem` | 536.4 ms | 1.00x | 0.0 MB | producer=505.4 ms, scale_hvg=7826 MB | — |
| `de.wilcoxon_cluster_vs_rest` | `warm` | `csr-mem` | 48.823 s | 1.00x | 11561.5 MB | ram=11561.5MB<=2048MB | — |
| `curation.shuffle_subset_80pct` | `warm` | `cscm-h5ad` | 8.547 s | 0.05x | 4544.5 MB | ram=4544.5MB<=2048MB | — |
| `curation.concat_8_shards_union` | `warm` | `cscm-h5ad` | >=180.000 s | 1.00x | 0.0 MB | ram=0.0MB<=2048MB | — |
| `curation.sort_by_condition` | `warm` | `cscm-h5ad` | 9.716 s | 0.05x | 2512.0 MB | ram=2512.0MB<=2048MB | — |
| `stats.subset_0p1pct_raw` | `warm` | `cscm-h5ad` | 14.1 ms | 0.22x | 1.4 MB | prop=0.002 | — |
| `stats.subset_0p1pct_norm` | `warm` | `cscm-h5ad` | 14.2 ms | 0.33x | 0.0 MB | prop=0.008 | — |
| `stats.subset_cluster_norm` | `warm` | `cscm-h5ad` | 44.0 ms | 0.07x | 0.0 MB | prop=0.024 | — |
| `linalg.spmm_right_all_64` | `warm` | `cscm-h5ad` | 3.856 s | 0.19x | 0.1 MB | R/L=0.75, norm/raw=1.08x | — |
| `linalg.spmm_left_all_64` | `warm` | `cscm-h5ad` | 5.168 s | 0.26x | 0.0 MB | R/L=0.75 | — |
| `linalg.spmm_left_subset_0p1pct` | `warm` | `cscm-h5ad` | 12.5 ms | 0.07x | 0.0 MB | prop=0.002 | — |
| `linalg.spmm_left_subset_cluster` | `warm` | `cscm-h5ad` | 65.8 ms | 0.04x | 0.0 MB | prop=0.013 | — |
| `linalg.pca_hvg_50` | `warm` | `cscm-h5ad` | 12.048 s | 0.60x | 403.8 MB | — | — |
| `linalg.pathway_scores_512` | `warm` | `cscm-h5ad` | 6.730 s | 0.34x | 0.0 MB | — | — |
| `transforms.tfidf_spmm_64` | `warm` | `cscm-h5ad` | 12.265 s | 0.61x | 0.0 MB | — | — |
| `transforms.tfidf_pca_50` | `warm` | `cscm-h5ad` | 12.033 s | 0.60x | 389.9 MB | — | — |
| `transforms.control_subtract_spmm_64` | `warm` | `cscm-h5ad` | 6.507 s | 0.33x | 1252.3 MB | — | — |
| `transforms.control_subtract_batch_hvg` | `warm` | `cscm-h5ad` | 243.6 ms | 0.46x | 0.0 MB | producer=214.2 ms | — |
| `transforms.control_subtract_batch_hvg` | `cold` | `cscm-h5ad` | 5.970 s | 11.30x | 0.0 MB | amp=0.05x | — |
| `transforms.zscore_spmm_64` | `warm` | `cscm-h5ad` | 6.511 s | 0.33x | 1252.1 MB | — | — |
| `transforms.zscore_batch_hvg` | `warm` | `cscm-h5ad` | 272.5 ms | 0.51x | 0.0 MB | producer=250.8 ms | — |
| `transforms.zscore_batch_hvg` | `cold` | `cscm-h5ad` | 5.965 s | 11.12x | 0.0 MB | amp=0.05x | — |
| `de.wilcoxon_cluster_vs_rest` | `warm` | `cscm-h5ad` | 34.043 s | 0.70x | 1018.6 MB | ram=1018.6MB<=2048MB | — |
| `curation.shuffle_subset_80pct` | `warm` | `cscm-zarr` | 8.697 s | 0.05x | 4575.4 MB | ram=4575.4MB<=2048MB | — |
| `curation.concat_8_shards_union` | `warm` | `cscm-zarr` | >=180.000 s | 1.00x | 0.0 MB | ram=0.0MB<=2048MB | — |
| `curation.sort_by_condition` | `warm` | `cscm-zarr` | 8.948 s | 0.05x | 2522.4 MB | ram=2522.4MB<=2048MB | — |
| `stats.subset_0p1pct_raw` | `warm` | `cscm-zarr` | 14.5 ms | 0.23x | 0.0 MB | prop=0.002 | — |
| `stats.subset_0p1pct_norm` | `warm` | `cscm-zarr` | 15.9 ms | 0.37x | 0.0 MB | prop=0.008 | — |
| `stats.subset_cluster_norm` | `warm` | `cscm-zarr` | 52.5 ms | 0.09x | 0.0 MB | prop=0.028 | — |
| `linalg.spmm_right_all_64` | `warm` | `cscm-zarr` | 3.853 s | 0.19x | 0.0 MB | R/L=0.73, norm/raw=1.07x | — |
| `linalg.spmm_left_all_64` | `warm` | `cscm-zarr` | 5.276 s | 0.26x | 0.0 MB | R/L=0.73 | — |
| `linalg.spmm_left_subset_0p1pct` | `warm` | `cscm-zarr` | 12.8 ms | 0.08x | 0.0 MB | prop=0.002 | — |
| `linalg.spmm_left_subset_cluster` | `warm` | `cscm-zarr` | 69.9 ms | 0.04x | 0.0 MB | prop=0.013 | — |
| `linalg.pca_hvg_50` | `warm` | `cscm-zarr` | 11.980 s | 0.60x | 390.5 MB | — | — |
| `linalg.pathway_scores_512` | `warm` | `cscm-zarr` | 6.734 s | 0.34x | 0.0 MB | — | — |
| `transforms.tfidf_spmm_64` | `warm` | `cscm-zarr` | 12.271 s | 0.61x | 0.0 MB | — | — |
| `transforms.tfidf_pca_50` | `warm` | `cscm-zarr` | 12.046 s | 0.60x | 390.5 MB | — | — |
| `transforms.control_subtract_spmm_64` | `warm` | `cscm-zarr` | 6.498 s | 0.32x | 1252.1 MB | — | — |
| `transforms.control_subtract_batch_hvg` | `warm` | `cscm-zarr` | 257.9 ms | 0.49x | 0.0 MB | producer=224.0 ms | — |
| `transforms.control_subtract_batch_hvg` | `cold` | `cscm-zarr` | >=35.929 s | 67.99x | 10.3 MB | amp=1.00x | — |
| `transforms.zscore_spmm_64` | `warm` | `cscm-zarr` | 6.544 s | 0.33x | 1252.1 MB | — | — |
| `transforms.zscore_batch_hvg` | `warm` | `cscm-zarr` | 265.0 ms | 0.49x | 0.0 MB | producer=240.1 ms | — |
| `transforms.zscore_batch_hvg` | `cold` | `cscm-zarr` | >=36.150 s | 67.39x | 6.2 MB | amp=1.00x | — |
| `de.wilcoxon_cluster_vs_rest` | `warm` | `cscm-zarr` | 33.986 s | 0.70x | 1018.6 MB | ram=1018.6MB<=2048MB | — |
| `transforms.control_subtract_batch_hvg` | `warm` | `csr-gather` | 158.7 ms | 0.30x | 0.0 MB | producer=139.5 ms | — |
| `transforms.zscore_batch_hvg` | `warm` | `csr-gather` | 168.2 ms | 0.31x | 0.0 MB | producer=146.3 ms, scale_hvg=7826 MB | — |
| `curation.shuffle_subset_80pct` | `warm` | `csr-h5ad` | >=180.000 s | 0.98x | 45971.6 MB | ram=45971.6MB<=2048MB | — |
| `curation.concat_8_shards_union` | `warm` | `csr-h5ad` | >=180.000 s | 1.00x | 0.0 MB | ram=0.0MB<=2048MB | — |
| `curation.sort_by_condition` | `warm` | `csr-h5ad` | >=180.000 s | 0.92x | 77088.9 MB | ram=77088.9MB<=2048MB | — |
| `stats.subset_0p1pct_raw` | `warm` | `csr-h5ad` | 62.8 ms | 0.99x | 0.3 MB | prop=0.003 | — |
| `stats.subset_0p1pct_norm` | `warm` | `csr-h5ad` | 40.0 ms | 0.93x | 0.0 MB | prop=0.012 | — |
| `stats.subset_cluster_norm` | `warm` | `csr-h5ad` | 2.122 s | 3.51x | 2738.1 MB | prop=0.633 | — |
| `linalg.spmm_right_all_64` | `warm` | `csr-h5ad` | >=20.000 s | 1.00x | 26245.4 MB | R/L=1.00, norm/raw=1.00x | — |
| `linalg.spmm_left_all_64` | `warm` | `csr-h5ad` | >=20.000 s | 1.00x | 26481.0 MB | R/L=1.00 | — |
| `linalg.spmm_left_subset_0p1pct` | `warm` | `csr-h5ad` | 162.7 ms | 0.96x | 0.0 MB | prop=0.008 | — |
| `linalg.spmm_left_subset_cluster` | `warm` | `csr-h5ad` | 3.264 s | 1.87x | 846.6 MB | prop=0.163 | — |
| `linalg.pca_hvg_50` | `warm` | `csr-h5ad` | >=20.000 s | 1.00x | 4095.4 MB | — | — |
| `linalg.pathway_scores_512` | `warm` | `csr-h5ad` | >=20.000 s | 1.00x | 33.8 MB | — | — |
| `transforms.tfidf_spmm_64` | `warm` | `csr-h5ad` | >=20.000 s | 1.00x | 26230.6 MB | — | — |
| `transforms.tfidf_pca_50` | `warm` | `csr-h5ad` | >=20.000 s | 1.00x | 3150.2 MB | — | — |
| `transforms.control_subtract_spmm_64` | `warm` | `csr-h5ad` | >=20.000 s | 1.00x | 26230.6 MB | — | — |
| `transforms.control_subtract_batch_hvg` | `warm` | `csr-h5ad` | >=1856.476 s | 3513.05x | 38592.7 MB | — | — |
| `transforms.control_subtract_batch_hvg` | `cold` | `csr-h5ad` | >=3806.750 s | 7203.60x | 38592.7 MB | amp=0.50x | — |
| `transforms.zscore_spmm_64` | `warm` | `csr-h5ad` | >=20.000 s | 1.00x | 26260.0 MB | — | — |
| `transforms.zscore_batch_hvg` | `warm` | `csr-h5ad` | >=1258.562 s | 2346.28x | 38592.7 MB | scale_hvg=7826 MB | — |
| `transforms.zscore_batch_hvg` | `cold` | `csr-h5ad` | >=3807.598 s | 7098.34x | 38592.7 MB | amp=0.50x, scale_hvg=7826 MB | — |
| `de.wilcoxon_cluster_vs_rest` | `warm` | `csr-h5ad` | 49.324 s | 1.01x | 11556.4 MB | ram=11556.4MB<=2048MB | — |
| `curation.shuffle_subset_80pct` | `warm` | `csr-zarr` | >=180.000 s | 0.98x | 8547.8 MB | ram=8547.8MB<=2048MB | — |
| `curation.concat_8_shards_union` | `warm` | `csr-zarr` | >=180.000 s | 1.00x | 0.0 MB | ram=0.0MB<=2048MB | — |
| `curation.sort_by_condition` | `warm` | `csr-zarr` | >=180.000 s | 0.92x | 33543.4 MB | ram=33543.4MB<=2048MB | — |
| `stats.subset_0p1pct_raw` | `warm` | `csr-zarr` | 128.0 ms | 2.02x | 34.4 MB | prop=0.006 | — |
| `stats.subset_0p1pct_norm` | `warm` | `csr-zarr` | 126.6 ms | 2.93x | 8.8 MB | prop=0.119 | — |
| `stats.subset_cluster_norm` | `warm` | `csr-zarr` | 3.092 s | 5.11x | 2738.1 MB | prop=2.894 | — |
| `linalg.spmm_right_all_64` | `warm` | `csr-zarr` | >=20.000 s | 1.00x | 26245.4 MB | R/L=1.00, norm/raw=1.00x | — |
| `linalg.spmm_left_all_64` | `warm` | `csr-zarr` | >=20.000 s | 1.00x | 26481.0 MB | R/L=1.00 | — |
| `linalg.spmm_left_subset_0p1pct` | `warm` | `csr-zarr` | 290.5 ms | 1.72x | 0.0 MB | prop=0.015 | — |
| `linalg.spmm_left_subset_cluster` | `warm` | `csr-zarr` | 2.719 s | 1.56x | 846.7 MB | prop=0.136 | — |
| `linalg.pca_hvg_50` | `warm` | `csr-zarr` | >=20.000 s | 1.00x | 3214.3 MB | — | — |
| `linalg.pathway_scores_512` | `warm` | `csr-zarr` | >=20.000 s | 1.00x | 55.7 MB | — | — |
| `transforms.tfidf_spmm_64` | `warm` | `csr-zarr` | >=20.000 s | 1.00x | 26230.6 MB | — | — |
| `transforms.tfidf_pca_50` | `warm` | `csr-zarr` | >=20.000 s | 1.00x | 3117.3 MB | — | — |
| `transforms.control_subtract_spmm_64` | `warm` | `csr-zarr` | >=20.000 s | 1.00x | 26230.6 MB | — | — |
| `transforms.control_subtract_batch_hvg` | `warm` | `csr-zarr` | 19.163 s | 36.26x | 318.8 MB | producer=18.452 s | — |
| `transforms.control_subtract_batch_hvg` | `cold` | `csr-zarr` | >=38.369 s | 72.61x | 29.5 MB | amp=0.17x | — |
| `transforms.zscore_spmm_64` | `warm` | `csr-zarr` | >=20.000 s | 1.00x | 26260.5 MB | — | — |
| `transforms.zscore_batch_hvg` | `warm` | `csr-zarr` | 18.098 s | 33.74x | 2.9 MB | producer=18.574 s, scale_hvg=7826 MB | — |
| `transforms.zscore_batch_hvg` | `cold` | `csr-zarr` | >=38.348 s | 71.49x | 18.1 MB | amp=0.17x, scale_hvg=7826 MB | — |
| `de.wilcoxon_cluster_vs_rest` | `warm` | `csr-zarr` | 51.051 s | 1.05x | 11702.5 MB | ram=11702.5MB<=2048MB | — |
| `curation.shuffle_subset_80pct` | `warm` | `csc-mem` | >=180.000 s | 0.98x | 100296.5 MB | ram=100296.5MB<=2048MB | — |
| `curation.concat_8_shards_union` | `warm` | `csc-mem` | >=180.000 s | 1.00x | 0.0 MB | ram=0.0MB<=2048MB | — |
| `curation.sort_by_condition` | `warm` | `csc-mem` | >=180.000 s | 0.92x | 77186.5 MB | ram=77186.5MB<=2048MB | — |
| `stats.subset_0p1pct_raw` | `warm` | `csc-mem` | 12.838 s | 202.10x | 0.0 MB | prop=0.642 | — |
| `stats.subset_0p1pct_norm` | `warm` | `csc-mem` | 12.743 s | 294.84x | 0.0 MB | prop=7.941 | — |
| `stats.subset_cluster_norm` | `warm` | `csc-mem` | 15.893 s | 26.25x | 1805.9 MB | prop=9.904 | — |
| `linalg.spmm_right_all_64` | `warm` | `csc-mem` | >=20.000 s | 1.00x | 26244.5 MB | R/L=1.00, norm/raw=1.00x | — |
| `linalg.spmm_left_all_64` | `warm` | `csc-mem` | >=20.000 s | 1.00x | 26291.8 MB | R/L=1.00 | — |
| `linalg.spmm_left_subset_0p1pct` | `warm` | `csc-mem` | 12.827 s | 75.95x | 0.0 MB | prop=0.641 | — |
| `linalg.spmm_left_subset_cluster` | `warm` | `csc-mem` | 16.599 s | 9.50x | 743.5 MB | prop=0.830 | — |
| `linalg.pca_hvg_50` | `warm` | `csc-mem` | 14.365 s | 0.72x | 3553.2 MB | — | — |
| `linalg.pathway_scores_512` | `warm` | `csc-mem` | >=20.000 s | 1.00x | 0.1 MB | — | — |
| `transforms.tfidf_spmm_64` | `warm` | `csc-mem` | >=20.000 s | 1.00x | 26230.6 MB | — | — |
| `transforms.tfidf_pca_50` | `warm` | `csc-mem` | 14.160 s | 0.71x | 2470.4 MB | tfidf_build=93.884 s (+40470 MB) | — |
| `transforms.control_subtract_spmm_64` | `warm` | `csc-mem` | >=20.000 s | 1.00x | 26230.5 MB | — | — |
| `transforms.control_subtract_batch_hvg` | `warm` | `csc-mem` | >=809.918 s | 1532.63x | 0.0 MB | — | — |
| `transforms.zscore_spmm_64` | `warm` | `csc-mem` | >=20.000 s | 1.00x | 26230.6 MB | — | — |
| `transforms.zscore_batch_hvg` | `warm` | `csc-mem` | >=826.736 s | 1541.25x | 0.0 MB | scale_hvg=7826 MB | — |
| `de.wilcoxon_cluster_vs_rest` | `warm` | `csc-mem` | 56.927 s | 1.17x | 22992.1 MB | ram=22992.1MB<=2048MB | — |
| `curation.shuffle_subset_80pct` | `warm` | `csc-h5ad` | >=180.000 s | 0.98x | 69542.2 MB | ram=69542.2MB<=2048MB | — |
| `curation.concat_8_shards_union` | `warm` | `csc-h5ad` | >=180.000 s | 1.00x | 0.0 MB | ram=0.0MB<=2048MB | — |
| `curation.sort_by_condition` | `warm` | `csc-h5ad` | >=180.000 s | 0.92x | 77160.1 MB | ram=77160.1MB<=2048MB | — |
| `stats.subset_0p1pct_raw` | `warm` | `csc-h5ad` | 13.168 s | 207.30x | 0.0 MB | prop=0.658 | — |
| `stats.subset_0p1pct_norm` | `warm` | `csc-h5ad` | 12.603 s | 291.60x | 0.0 MB | prop=8.150 | — |
| `stats.subset_cluster_norm` | `warm` | `csc-h5ad` | 15.821 s | 26.13x | 1443.7 MB | prop=10.230 | — |
| `linalg.spmm_right_all_64` | `warm` | `csc-h5ad` | >=20.000 s | 1.00x | 26230.6 MB | R/L=1.00, norm/raw=1.00x | — |
| `linalg.spmm_left_all_64` | `warm` | `csc-h5ad` | >=20.000 s | 1.00x | 26230.6 MB | R/L=1.00 | — |
| `linalg.spmm_left_subset_0p1pct` | `warm` | `csc-h5ad` | 12.960 s | 76.74x | 0.0 MB | prop=0.648 | — |
| `linalg.spmm_left_subset_cluster` | `warm` | `csc-h5ad` | 18.913 s | 10.82x | 1225.5 MB | prop=0.946 | — |
| `linalg.pca_hvg_50` | `warm` | `csc-h5ad` | 14.216 s | 0.71x | 3591.8 MB | — | — |
| `linalg.pathway_scores_512` | `warm` | `csc-h5ad` | >=20.000 s | 1.00x | 0.1 MB | — | — |
| `transforms.tfidf_spmm_64` | `warm` | `csc-h5ad` | >=20.000 s | 1.00x | 26230.6 MB | — | — |
| `transforms.tfidf_pca_50` | `warm` | `csc-h5ad` | 13.815 s | 0.69x | 2557.3 MB | tfidf_build=96.611 s (+40470 MB) | — |
| `transforms.control_subtract_spmm_64` | `warm` | `csc-h5ad` | >=20.000 s | 1.00x | 26259.7 MB | — | — |
| `transforms.control_subtract_batch_hvg` | `warm` | `csc-h5ad` | >=1804.376 s | 3414.46x | 39861.0 MB | — | — |
| `transforms.control_subtract_batch_hvg` | `cold` | `csc-h5ad` | >=3861.447 s | 7307.11x | 39864.6 MB | amp=0.50x | — |
| `transforms.zscore_spmm_64` | `warm` | `csc-h5ad` | >=20.000 s | 1.00x | 26230.6 MB | — | — |
| `transforms.zscore_batch_hvg` | `warm` | `csc-h5ad` | >=1297.389 s | 2418.67x | 39862.9 MB | scale_hvg=7826 MB | — |
| `transforms.zscore_batch_hvg` | `cold` | `csc-h5ad` | >=3860.260 s | 7196.51x | 39863.8 MB | amp=0.50x, scale_hvg=7826 MB | — |
| `de.wilcoxon_cluster_vs_rest` | `warm` | `csc-h5ad` | 55.855 s | 1.14x | 23009.1 MB | ram=23009.1MB<=2048MB | — |
| `curation.shuffle_subset_80pct` | `warm` | `csc-zarr` | >=180.000 s | 0.98x | 70282.9 MB | ram=70282.9MB<=2048MB | — |
| `curation.concat_8_shards_union` | `warm` | `csc-zarr` | >=180.000 s | 1.00x | 0.0 MB | ram=0.0MB<=2048MB | — |
| `curation.sort_by_condition` | `warm` | `csc-zarr` | >=180.000 s | 0.92x | 77193.1 MB | ram=77193.1MB<=2048MB | — |
| `stats.subset_0p1pct_raw` | `warm` | `csc-zarr` | 13.229 s | 208.26x | 0.0 MB | prop=0.661 | — |
| `stats.subset_0p1pct_norm` | `warm` | `csc-zarr` | 13.007 s | 300.95x | 0.0 MB | prop=33.515 | — |
| `stats.subset_cluster_norm` | `warm` | `csc-zarr` | 15.453 s | 25.53x | 1443.7 MB | prop=39.816 | — |
| `linalg.spmm_right_all_64` | `warm` | `csc-zarr` | >=20.000 s | 1.00x | 26230.6 MB | R/L=1.00, norm/raw=1.00x | — |
| `linalg.spmm_left_all_64` | `warm` | `csc-zarr` | >=20.000 s | 1.00x | 26235.4 MB | R/L=1.00 | — |
| `linalg.spmm_left_subset_0p1pct` | `warm` | `csc-zarr` | 13.456 s | 79.67x | 13.7 MB | prop=0.673 | — |
| `linalg.spmm_left_subset_cluster` | `warm` | `csc-zarr` | 18.400 s | 10.53x | 846.7 MB | prop=0.920 | — |
| `linalg.pca_hvg_50` | `warm` | `csc-zarr` | 14.556 s | 0.73x | 3767.9 MB | — | — |
| `linalg.pathway_scores_512` | `warm` | `csc-zarr` | >=20.000 s | 1.00x | 0.1 MB | — | — |
| `transforms.tfidf_spmm_64` | `warm` | `csc-zarr` | >=20.000 s | 1.00x | 26231.1 MB | — | — |
| `transforms.tfidf_pca_50` | `warm` | `csc-zarr` | 13.851 s | 0.69x | 2595.8 MB | tfidf_build=94.394 s (+40470 MB) | — |
| `transforms.control_subtract_spmm_64` | `warm` | `csc-zarr` | >=20.000 s | 1.00x | 26230.3 MB | — | — |
| `transforms.control_subtract_batch_hvg` | `warm` | `csc-zarr` | >=3913.076 s | 7404.80x | 43866.7 MB | — | — |
| `transforms.control_subtract_batch_hvg` | `cold` | `csc-zarr` | >=5740.945 s | 10863.72x | 42132.9 MB | amp=0.50x | — |
| `transforms.zscore_spmm_64` | `warm` | `csc-zarr` | >=20.000 s | 1.00x | 26249.9 MB | — | — |
| `transforms.zscore_batch_hvg` | `warm` | `csc-zarr` | >=3381.636 s | 6304.24x | 43383.6 MB | scale_hvg=7826 MB | — |
| `transforms.zscore_batch_hvg` | `cold` | `csc-zarr` | >=5067.844 s | 9447.76x | 41453.8 MB | amp=0.50x, scale_hvg=7826 MB | — |
| `de.wilcoxon_cluster_vs_rest` | `warm` | `csc-zarr` | 56.199 s | 1.15x | 23043.5 MB | ram=23043.5MB<=2048MB | — |
| `curation.shuffle_subset_80pct` | `warm` | `bpcells-cell` | 48.454 s | 0.26x | 7.8 MB | ram=7.8MB<=2048MB | — |
| `curation.concat_8_shards_union` | `warm` | `bpcells-cell` | >=180.000 s | 1.00x | 0.0 MB | ram=0.0MB<=2048MB | — |
| `curation.sort_by_condition` | `warm` | `bpcells-cell` | 57.597 s | 0.30x | 0.0 MB | ram=0.0MB<=2048MB | — |
| `stats.subset_0p1pct_raw` | `warm` | `bpcells-cell` | 80.2 ms | 1.26x | 0.0 MB | prop=0.009 | — |
| `stats.subset_0p1pct_norm` | `warm` | `bpcells-cell` | 138.8 ms | 3.21x | 0.0 MB | prop=0.019 | — |
| `stats.subset_cluster_norm` | `warm` | `bpcells-cell` | 4.188 s | 6.92x | 0.0 MB | prop=0.576 | — |
| `linalg.spmm_right_all_64` | `warm` | `bpcells-cell` | 17.038 s | 0.85x | 2134.4 MB | R/L=0.85, norm/raw=1.46x | — |
| `linalg.spmm_left_all_64` | `warm` | `bpcells-cell` | >=20.000 s | 1.00x | 2387.0 MB | R/L=0.85 | — |
| `linalg.spmm_left_subset_0p1pct` | `warm` | `bpcells-cell` | 427.9 ms | 2.53x | 29.5 MB | prop=0.021 | — |
| `linalg.spmm_left_subset_cluster` | `warm` | `bpcells-cell` | 4.668 s | 2.67x | 88.7 MB | prop=0.233 | — |
| `linalg.pca_hvg_50` | `warm` | `bpcells-cell` | >=20.000 s | 1.00x | 539.7 MB | — | — |
| `linalg.pathway_scores_512` | `warm` | `bpcells-cell` | >=20.000 s | 1.00x | 476.3 MB | — | — |
| `transforms.tfidf_spmm_64` | `warm` | `bpcells-cell` | 15.710 s | 0.79x | 1231.1 MB | — | — |
| `transforms.tfidf_pca_50` | `warm` | `bpcells-cell` | >=20.000 s | 1.00x | 778.9 MB | — | — |
| `transforms.control_subtract_spmm_64` | `warm` | `bpcells-cell` | >=20.000 s | 1.00x | 88.7 MB | — | — |
| `transforms.control_subtract_batch_hvg` | `warm` | `bpcells-cell` | 5.261 s | 9.95x | 5.6 MB | — | — |
| `transforms.control_subtract_batch_hvg` | `cold` | `bpcells-cell` | 13.230 s | 25.04x | 85.8 MB | amp=0.26x | — |
| `transforms.zscore_spmm_64` | `warm` | `bpcells-cell` | >=20.000 s | 1.00x | 1578.6 MB | — | — |
| `transforms.zscore_batch_hvg` | `warm` | `bpcells-cell` | 5.366 s | 10.00x | 0.0 MB | — | — |
| `transforms.zscore_batch_hvg` | `cold` | `bpcells-cell` | 13.853 s | 25.83x | 52.5 MB | amp=0.26x | — |
| `de.wilcoxon_cluster_vs_rest` | `warm` | `bpcells-cell` * | >=261414.745 s | 5354.39x | 5081.8 MB | ram=5081.8MB<=2048MB | — |
| `curation.shuffle_subset_80pct` | `warm` | `bpcells-feature` | >=180.000 s | 0.98x | 1049.5 MB | ram=1049.5MB<=2048MB | — |
| `curation.concat_8_shards_union` | `warm` | `bpcells-feature` | >=180.000 s | 1.00x | 0.0 MB | ram=0.0MB<=2048MB | — |
| `curation.sort_by_condition` | `warm` | `bpcells-feature` | >=180.000 s | 0.92x | 0.0 MB | ram=0.0MB<=2048MB | — |
| `stats.subset_0p1pct_raw` | `warm` | `bpcells-feature` | 1.635 s | 25.73x | 0.0 MB | prop=0.161 | — |
| `stats.subset_0p1pct_norm` | `warm` | `bpcells-feature` | 1.773 s | 41.03x | 173.3 MB | prop=0.126 | — |
| `stats.subset_cluster_norm` | `warm` | `bpcells-feature` | 2.921 s | 4.82x | 68.7 MB | prop=0.208 | — |
| `linalg.spmm_right_all_64` | `warm` | `bpcells-feature` | >=20.000 s | 1.00x | 8996.5 MB | R/L=1.00, norm/raw=1.00x | — |
| `linalg.spmm_left_all_64` | `warm` | `bpcells-feature` | >=20.000 s | 1.00x | 1510.2 MB | R/L=1.00 | — |
| `linalg.spmm_left_subset_0p1pct` | `warm` | `bpcells-feature` | 2.278 s | 13.49x | 21.8 MB | prop=0.114 | — |
| `linalg.spmm_left_subset_cluster` | `warm` | `bpcells-feature` | 3.029 s | 1.73x | 322.3 MB | prop=0.151 | — |
| `linalg.pca_hvg_50` | `warm` | `bpcells-feature` | >=20.000 s | 1.00x | 3217.8 MB | — | — |
| `linalg.pathway_scores_512` | `warm` | `bpcells-feature` | >=20.000 s | 1.00x | 473.5 MB | — | — |
| `transforms.tfidf_spmm_64` | `warm` | `bpcells-feature` | >=20.000 s | 1.00x | 88.7 MB | — | — |
| `transforms.tfidf_pca_50` | `warm` | `bpcells-feature` | >=20.000 s | 1.00x | 7.7 MB | — | — |
| `transforms.control_subtract_spmm_64` | `warm` | `bpcells-feature` | >=20.000 s | 1.00x | 81.0 MB | — | — |
| `transforms.control_subtract_batch_hvg` | `warm` | `bpcells-feature` | >=28.379 s | 53.70x | 5.7 MB | — | — |
| `transforms.control_subtract_batch_hvg` | `cold` | `bpcells-feature` | >=30.413 s | 57.55x | 52.6 MB | amp=0.10x | — |
| `transforms.zscore_spmm_64` | `warm` | `bpcells-feature` | >=20.000 s | 1.00x | 10374.7 MB | — | — |
| `transforms.zscore_batch_hvg` | `warm` | `bpcells-feature` | >=28.517 s | 53.16x | 5.7 MB | — | — |
| `transforms.zscore_batch_hvg` | `cold` | `bpcells-feature` | >=30.172 s | 56.25x | 50.7 MB | amp=0.10x | — |
| `de.wilcoxon_cluster_vs_rest` | `warm` | `bpcells-feature` * | >=160200.878 s | 3281.29x | 5088.8 MB | ram=5088.8MB<=2048MB | — |
| `curation.shuffle_subset_80pct` | `warm` | `bpcells-cell-h5` | >=180.000 s | 0.98x | 0.0 MB | ram=0.0MB<=2048MB | — |
| `curation.concat_8_shards_union` | `warm` | `bpcells-cell-h5` | >=180.000 s | 1.00x | 0.0 MB | ram=0.0MB<=2048MB | — |
| `curation.sort_by_condition` | `warm` | `bpcells-cell-h5` | >=180.000 s | 0.92x | 0.0 MB | ram=0.0MB<=2048MB | — |
| `stats.subset_0p1pct_raw` | `warm` | `bpcells-cell-h5` | 657.0 ms | 10.34x | 0.0 MB | prop=0.033 | — |
| `stats.subset_0p1pct_norm` | `warm` | `bpcells-cell-h5` | 679.9 ms | 15.73x | 0.0 MB | prop=0.034 | — |
| `stats.subset_cluster_norm` | `warm` | `bpcells-cell-h5` | 16.303 s | 26.93x | 0.0 MB | prop=0.815 | — |
| `linalg.spmm_right_all_64` | `warm` | `bpcells-cell-h5` | >=20.000 s | 1.00x | 81.0 MB | R/L=1.00, norm/raw=1.00x | — |
| `linalg.spmm_left_all_64` | `warm` | `bpcells-cell-h5` | >=20.000 s | 1.00x | 1510.2 MB | R/L=1.00 | — |
| `linalg.spmm_left_subset_0p1pct` | `warm` | `bpcells-cell-h5` | 2.687 s | 15.91x | 21.8 MB | prop=0.134 | — |
| `linalg.spmm_left_subset_cluster` | `warm` | `bpcells-cell-h5` | 16.787 s | 9.60x | 29.5 MB | prop=0.839 | — |
| `linalg.pca_hvg_50` | `warm` | `bpcells-cell-h5` | >=20.000 s | 1.00x | 461.4 MB | — | — |
| `linalg.pathway_scores_512` | `warm` | `bpcells-cell-h5` | >=20.000 s | 1.00x | 473.5 MB | — | — |
| `transforms.tfidf_spmm_64` | `warm` | `bpcells-cell-h5` | >=20.000 s | 1.00x | 0.0 MB | — | — |
| `transforms.tfidf_pca_50` | `warm` | `bpcells-cell-h5` | >=20.000 s | 1.00x | 0.0 MB | — | — |
| `transforms.control_subtract_spmm_64` | `warm` | `bpcells-cell-h5` | >=20.000 s | 1.00x | 0.0 MB | — | — |
| `transforms.control_subtract_batch_hvg` | `warm` | `bpcells-cell-h5` | 17.862 s | 33.80x | 0.0 MB | — | — |
| `transforms.control_subtract_batch_hvg` | `cold` | `bpcells-cell-h5` | >=50.248 s | 95.09x | 0.0 MB | amp=0.44x | — |
| `transforms.zscore_spmm_64` | `warm` | `bpcells-cell-h5` | >=20.000 s | 1.00x | 1153.7 MB | — | — |
| `transforms.zscore_batch_hvg` | `warm` | `bpcells-cell-h5` | >=20.648 s | 38.49x | 5.6 MB | — | — |
| `transforms.zscore_batch_hvg` | `cold` | `bpcells-cell-h5` | >=49.849 s | 92.93x | 0.0 MB | amp=0.44x | — |
| `de.wilcoxon_cluster_vs_rest` | `warm` | `bpcells-cell-h5` * | >=360838.506 s | 7390.82x | 5047.1 MB | ram=5047.1MB<=2048MB | — |
| `curation.shuffle_subset_80pct` | `warm` | `bpcells-feature-h5` | >=180.000 s | 0.98x | 0.0 MB | ram=0.0MB<=2048MB | — |
| `curation.concat_8_shards_union` | `warm` | `bpcells-feature-h5` | >=180.000 s | 1.00x | 0.0 MB | ram=0.0MB<=2048MB | — |
| `curation.sort_by_condition` | `warm` | `bpcells-feature-h5` | >=180.000 s | 0.92x | 0.0 MB | ram=0.0MB<=2048MB | — |
| `stats.subset_0p1pct_raw` | `warm` | `bpcells-feature-h5` | >=20.000 s | 314.86x | 0.0 MB | prop=1.000 | — |
| `stats.subset_0p1pct_norm` | `warm` | `bpcells-feature-h5` | >=20.000 s | 462.74x | 0.0 MB | prop=1.000 | — |
| `stats.subset_cluster_norm` | `warm` | `bpcells-feature-h5` | >=20.000 s | 33.04x | 0.0 MB | prop=1.000 | — |
| `linalg.spmm_right_all_64` | `warm` | `bpcells-feature-h5` | >=20.000 s | 1.00x | 8867.8 MB | R/L=1.00, norm/raw=1.00x | — |
| `linalg.spmm_left_all_64` | `warm` | `bpcells-feature-h5` | >=20.000 s | 1.00x | 1519.0 MB | R/L=1.00 | — |
| `linalg.spmm_left_subset_0p1pct` | `warm` | `bpcells-feature-h5` | >=20.000 s | 118.42x | 0.0 MB | prop=1.000 | — |
| `linalg.spmm_left_subset_cluster` | `warm` | `bpcells-feature-h5` | >=20.000 s | 11.44x | 4.0 MB | prop=1.000 | — |
| `linalg.pca_hvg_50` | `warm` | `bpcells-feature-h5` | >=20.000 s | 1.00x | 0.0 MB | — | — |
| `linalg.pathway_scores_512` | `warm` | `bpcells-feature-h5` | >=20.000 s | 1.00x | 473.5 MB | — | — |
| `transforms.tfidf_spmm_64` | `warm` | `bpcells-feature-h5` | >=20.000 s | 1.00x | 11496.7 MB | — | — |
| `transforms.tfidf_pca_50` | `warm` | `bpcells-feature-h5` | >=20.000 s | 1.00x | 11496.6 MB | — | — |
| `transforms.control_subtract_spmm_64` | `warm` | `bpcells-feature-h5` | >=20.000 s | 1.00x | 11497.6 MB | — | — |
| `transforms.control_subtract_batch_hvg` | `warm` | `bpcells-feature-h5` | >=86.320 s | 163.35x | 34066.5 MB | — | — |
| `transforms.control_subtract_batch_hvg` | `cold` | `bpcells-feature-h5` | >=107.557 s | 203.53x | 0.0 MB | amp=0.17x | — |
| `transforms.zscore_spmm_64` | `warm` | `bpcells-feature-h5` | >=20.000 s | 1.00x | 10177.7 MB | — | — |
| `transforms.zscore_batch_hvg` | `warm` | `bpcells-feature-h5` | >=86.122 s | 160.55x | 13.5 MB | — | — |
| `transforms.zscore_batch_hvg` | `cold` | `bpcells-feature-h5` | >=107.383 s | 200.19x | 0.0 MB | amp=0.17x | — |
| `de.wilcoxon_cluster_vs_rest` | `warm` | `bpcells-feature-h5` * | >=84809.879 s | 1737.11x | 4802.1 MB | ram=4802.1MB<=2048MB | — |

### 2.5 Tier C — Guardrails (`storage.materialize_normalized`, `transforms.raw_spmm_64`, `stats.*`, `feature_read.*`)

| Operation | Mode | System | Median Time | vs `csr-mem` | Peak Working RAM | Key Diagnostic / Guardrail | Verified |
|---|---:|---|---:|---:|---:|---|:---:|
| `storage.materialize_normalized` | `warm` | `csr-mem` | 264.599 s | 1.00x | 77271.1 MB | eager_float32_copy | — |
| `subset.all_obs_norm_hvg` | `warm` | `csr-mem` | 13.302 s | 1.00x | 623.7 MB | — | — |
| `stats.full_qc_raw` | `warm` | `csr-mem` | >=20.000 s | 1.00x | 51457.5 MB | — | — |
| `stats.full_mean_var_norm` | `warm` | `csr-mem` | 3.290 s | 1.00x | 60.5 MB | — | — |
| `stats.grouped_clusters` | `warm` | `csr-mem` | >=20.000 s | 1.00x | 29017.8 MB | — | — |
| `stats.grouped_pseudobulk_sum` | `warm` | `csr-mem` | 4.592 s | 1.00x | 496.3 MB | — | — |
| `stats.grouped_markers_64` | `warm` | `csr-mem` | 12.256 s | 1.00x | 88.9 MB | — | — |
| `linalg.spmm_left_hvg_64` | `warm` | `csr-mem` | 14.942 s | 1.00x | 1772.0 MB | — | — |
| `transforms.raw_spmm_64` | `warm` | `csr-mem` | >=20.000 s | 1.00x | 11504.7 MB | norm/raw=1.00x | — |
| `feature_read.single_high` | `warm` | `csr-mem` | 9.647 s | 1.00x | 3.8 MB | warm=9.647s<=0.250s | — |
| `feature_read.single_med` | `warm` | `csr-mem` | 9.608 s | 1.00x | 3.9 MB | warm=9.608s<=0.250s | — |
| `feature_read.single_low` | `warm` | `csr-mem` | 9.609 s | 1.00x | 0.0 MB | warm=9.609s<=0.250s | — |
| `feature_read.markers_64_dense_norm` | `warm` | `csr-mem` | 9.892 s | 1.00x | 22.6 MB | warm=9.892s<=1.000s | — |
| `feature_read.markers_64_sparse_raw` | `warm` | `csr-mem` | >=20.000 s | 1.00x | 25726.6 MB | warm=20.000s<=1.000s | — |
| `storage.materialize_normalized` | `warm` | `cscm-h5ad` | 0.00 ms | 0.00x | 0.0 MB | lazy_on_the_fly | — |
| `subset.all_obs_norm_hvg` | `warm` | `cscm-h5ad` | 2.153 s | 0.16x | 0.0 MB | — | — |
| `subset.all_obs_norm_hvg` | `cold` | `cscm-h5ad` | 7.252 s | 0.55x | 2531.4 MB | amp=1.00x | — |
| `stats.full_qc_raw` | `warm` | `cscm-h5ad` | 6.107 s | 0.31x | 0.0 MB | — | — |
| `stats.full_qc_raw` | `cold` | `cscm-h5ad` | 11.230 s | 0.56x | 2514.7 MB | amp=1.00x | — |
| `stats.full_mean_var_norm` | `warm` | `cscm-h5ad` | 1.864 s | 0.57x | 0.0 MB | — | — |
| `stats.grouped_clusters` | `warm` | `cscm-h5ad` | 3.948 s | 0.20x | 160.0 MB | — | — |
| `stats.grouped_pseudobulk_sum` | `warm` | `cscm-h5ad` | 2.147 s | 0.47x | 444.8 MB | — | — |
| `stats.grouped_markers_64` | `warm` | `cscm-h5ad` | 1.001 s | 0.08x | 0.0 MB | — | — |
| `linalg.spmm_left_hvg_64` | `warm` | `cscm-h5ad` | 1.803 s | 0.12x | 0.0 MB | — | — |
| `transforms.raw_spmm_64` | `warm` | `cscm-h5ad` | 3.583 s | 0.18x | 0.0 MB | norm/raw=1.08x | — |
| `feature_read.single_high` | `warm` | `cscm-h5ad` | 521.5 ms | 0.05x | 0.0 MB | warm=0.522s<=0.250s | — |
| `feature_read.single_high` | `cold` | `cscm-h5ad` | 5.595 s | 0.58x | 2534.0 MB | amp=1.00x, cold=5.595s<=1.000s | — |
| `feature_read.single_med` | `warm` | `cscm-h5ad` | 526.5 ms | 0.05x | 0.0 MB | warm=0.526s<=0.250s | — |
| `feature_read.single_med` | `cold` | `cscm-h5ad` | 5.572 s | 0.58x | 2532.1 MB | amp=1.00x, cold=5.572s<=1.000s | — |
| `feature_read.single_low` | `warm` | `cscm-h5ad` | 521.3 ms | 0.05x | 0.0 MB | warm=0.521s<=0.250s | — |
| `feature_read.single_low` | `cold` | `cscm-h5ad` | 5.576 s | 0.58x | 2530.2 MB | amp=1.00x, cold=5.576s<=1.000s | — |
| `feature_read.markers_64_dense_norm` | `warm` | `cscm-h5ad` | 790.6 ms | 0.08x | 0.0 MB | warm=0.791s<=1.000s | — |
| `feature_read.markers_64_dense_norm` | `cold` | `cscm-h5ad` | 5.859 s | 0.59x | 2535.1 MB | amp=1.00x, cold=5.859s<=2.500s | — |
| `feature_read.markers_64_sparse_raw` | `warm` | `cscm-h5ad` | 1.049 s | 0.05x | 0.0 MB | warm=1.049s<=1.000s | — |
| `feature_read.markers_64_sparse_raw` | `cold` | `cscm-h5ad` | 6.167 s | 0.31x | 2514.0 MB | amp=1.00x, cold=6.167s<=2.500s | — |
| `storage.materialize_normalized` | `warm` | `cscm-zarr` | 0.00 ms | 0.00x | 0.0 MB | lazy_on_the_fly | — |
| `subset.all_obs_norm_hvg` | `warm` | `cscm-zarr` | 2.133 s | 0.16x | 0.0 MB | — | — |
| `subset.all_obs_norm_hvg` | `cold` | `cscm-zarr` | 6.788 s | 0.51x | 2435.1 MB | amp=1.00x | — |
| `stats.full_qc_raw` | `warm` | `cscm-zarr` | 6.088 s | 0.30x | 0.0 MB | — | — |
| `stats.full_qc_raw` | `cold` | `cscm-zarr` | 10.797 s | 0.54x | 2506.6 MB | amp=1.00x | — |
| `stats.full_mean_var_norm` | `warm` | `cscm-zarr` | 1.876 s | 0.57x | 0.0 MB | — | — |
| `stats.grouped_clusters` | `warm` | `cscm-zarr` | 3.913 s | 0.20x | 159.9 MB | — | — |
| `stats.grouped_pseudobulk_sum` | `warm` | `cscm-zarr` | 2.140 s | 0.47x | 440.5 MB | — | — |
| `stats.grouped_markers_64` | `warm` | `cscm-zarr` | 975.5 ms | 0.08x | 0.0 MB | — | — |
| `linalg.spmm_left_hvg_64` | `warm` | `cscm-zarr` | 1.812 s | 0.12x | 0.0 MB | — | — |
| `transforms.raw_spmm_64` | `warm` | `cscm-zarr` | 3.585 s | 0.18x | 0.0 MB | norm/raw=1.07x | — |
| `feature_read.single_high` | `warm` | `cscm-zarr` | 537.6 ms | 0.06x | 0.0 MB | warm=0.538s<=0.250s | — |
| `feature_read.single_high` | `cold` | `cscm-zarr` | 5.235 s | 0.54x | 2519.9 MB | amp=1.00x, cold=5.235s<=1.000s | — |
| `feature_read.single_med` | `warm` | `cscm-zarr` | 525.2 ms | 0.05x | 0.0 MB | warm=0.525s<=0.250s | — |
| `feature_read.single_med` | `cold` | `cscm-zarr` | 5.230 s | 0.54x | 2516.9 MB | amp=1.00x, cold=5.230s<=1.000s | — |
| `feature_read.single_low` | `warm` | `cscm-zarr` | 532.3 ms | 0.06x | 0.0 MB | warm=0.532s<=0.250s | — |
| `feature_read.single_low` | `cold` | `cscm-zarr` | 5.206 s | 0.54x | 2509.6 MB | amp=1.00x, cold=5.206s<=1.000s | — |
| `feature_read.markers_64_dense_norm` | `warm` | `cscm-zarr` | 801.5 ms | 0.08x | 0.0 MB | warm=0.802s<=1.000s | — |
| `feature_read.markers_64_dense_norm` | `cold` | `cscm-zarr` | 5.501 s | 0.56x | 2523.8 MB | amp=1.00x, cold=5.501s<=2.500s | — |
| `feature_read.markers_64_sparse_raw` | `warm` | `cscm-zarr` | 1.067 s | 0.05x | 0.0 MB | warm=1.067s<=1.000s | — |
| `feature_read.markers_64_sparse_raw` | `cold` | `cscm-zarr` | 5.702 s | 0.29x | 2504.7 MB | amp=1.00x, cold=5.702s<=2.500s | — |
| `storage.materialize_normalized` | `warm` | `csr-gather` | 201.299 s | 0.76x | 77320.3 MB | eager_float32_copy | — |
| `subset.all_obs_norm_hvg` | `warm` | `csr-gather` | 759.4 ms | 0.06x | 0.0 MB | — | — |
| `storage.materialize_normalized` | `warm` | `csr-h5ad` | 436.962 s | 1.65x | 77332.9 MB | eager_float32_copy | — |
| `subset.all_obs_norm_hvg` | `warm` | `csr-h5ad` | >=20.000 s | 1.50x | 38640.2 MB | — | — |
| `subset.all_obs_norm_hvg` | `cold` | `csr-h5ad` | >=20.000 s | 1.50x | 38594.6 MB | — | — |
| `stats.full_qc_raw` | `warm` | `csr-h5ad` | >=20.000 s | 1.00x | 51456.4 MB | — | — |
| `stats.full_qc_raw` | `cold` | `csr-h5ad` | >=20.000 s | 1.00x | 38594.7 MB | — | — |
| `stats.full_mean_var_norm` | `warm` | `csr-h5ad` | 3.352 s | 1.02x | 54.5 MB | — | — |
| `stats.grouped_clusters` | `warm` | `csr-h5ad` | >=20.000 s | 1.00x | 28993.1 MB | — | — |
| `stats.grouped_pseudobulk_sum` | `warm` | `csr-h5ad` | 2.323 s | 0.51x | 489.7 MB | — | — |
| `stats.grouped_markers_64` | `warm` | `csr-h5ad` | 12.375 s | 1.01x | 48.8 MB | — | — |
| `linalg.spmm_left_hvg_64` | `warm` | `csr-h5ad` | 15.146 s | 1.01x | 1772.0 MB | — | — |
| `transforms.raw_spmm_64` | `warm` | `csr-h5ad` | >=20.000 s | 1.00x | 11447.2 MB | norm/raw=1.00x | — |
| `feature_read.single_high` | `warm` | `csr-h5ad` | >=20.000 s | 2.07x | 38594.6 MB | warm=20.000s<=0.250s | — |
| `feature_read.single_high` | `cold` | `csr-h5ad` | >=20.000 s | 2.07x | 38594.6 MB | cold=20.000s<=1.000s | — |
| `feature_read.single_med` | `warm` | `csr-h5ad` | >=20.000 s | 2.08x | 38594.6 MB | warm=20.000s<=0.250s | — |
| `feature_read.single_med` | `cold` | `csr-h5ad` | >=20.000 s | 2.08x | 38594.6 MB | cold=20.000s<=1.000s | — |
| `feature_read.single_low` | `warm` | `csr-h5ad` | >=20.000 s | 2.08x | 38594.6 MB | warm=20.000s<=0.250s | — |
| `feature_read.single_low` | `cold` | `csr-h5ad` | >=20.000 s | 2.08x | 38594.6 MB | cold=20.000s<=1.000s | — |
| `feature_read.markers_64_dense_norm` | `warm` | `csr-h5ad` | >=20.000 s | 2.02x | 38594.6 MB | warm=20.000s<=1.000s | — |
| `feature_read.markers_64_dense_norm` | `cold` | `csr-h5ad` | >=20.000 s | 2.02x | 38594.6 MB | cold=20.000s<=2.500s | — |
| `feature_read.markers_64_sparse_raw` | `warm` | `csr-h5ad` | >=20.000 s | 1.00x | 38594.6 MB | warm=20.000s<=1.000s | — |
| `feature_read.markers_64_sparse_raw` | `cold` | `csr-h5ad` | >=20.000 s | 1.00x | 38594.6 MB | cold=20.000s<=2.500s | — |
| `storage.materialize_normalized` | `warm` | `csr-zarr` | 176.770 s | 0.67x | 87513.9 MB | eager_float32_copy | — |
| `subset.all_obs_norm_hvg` | `warm` | `csr-zarr` | >=20.000 s | 1.50x | 16904.1 MB | — | — |
| `subset.all_obs_norm_hvg` | `cold` | `csr-zarr` | >=20.000 s | 1.50x | 13741.0 MB | — | — |
| `stats.full_qc_raw` | `warm` | `csr-zarr` | >=20.000 s | 1.00x | 25727.8 MB | — | — |
| `stats.full_qc_raw` | `cold` | `csr-zarr` | >=20.000 s | 1.00x | 18516.4 MB | — | — |
| `stats.full_mean_var_norm` | `warm` | `csr-zarr` | 1.069 s | 0.32x | 0.0 MB | — | — |
| `stats.grouped_clusters` | `warm` | `csr-zarr` | >=20.000 s | 1.00x | 28996.1 MB | — | — |
| `stats.grouped_pseudobulk_sum` | `warm` | `csr-zarr` | 1.816 s | 0.40x | 492.2 MB | — | — |
| `stats.grouped_markers_64` | `warm` | `csr-zarr` | 10.177 s | 0.83x | 50.9 MB | — | — |
| `linalg.spmm_left_hvg_64` | `warm` | `csr-zarr` | 15.159 s | 1.01x | 1772.0 MB | — | — |
| `transforms.raw_spmm_64` | `warm` | `csr-zarr` | >=20.000 s | 1.00x | 26230.6 MB | norm/raw=1.00x | — |
| `feature_read.single_high` | `warm` | `csr-zarr` | >=20.000 s | 2.07x | 16777.0 MB | warm=20.000s<=0.250s | — |
| `feature_read.single_high` | `cold` | `csr-zarr` | >=20.000 s | 2.07x | 16236.1 MB | cold=20.000s<=1.000s | — |
| `feature_read.single_med` | `warm` | `csr-zarr` | >=20.000 s | 2.08x | 16853.1 MB | warm=20.000s<=0.250s | — |
| `feature_read.single_med` | `cold` | `csr-zarr` | >=20.000 s | 2.08x | 17483.8 MB | cold=20.000s<=1.000s | — |
| `feature_read.single_low` | `warm` | `csr-zarr` | >=20.000 s | 2.08x | 33070.9 MB | warm=20.000s<=0.250s | — |
| `feature_read.single_low` | `cold` | `csr-zarr` | >=20.000 s | 2.08x | 6388.3 MB | cold=20.000s<=1.000s | — |
| `feature_read.markers_64_dense_norm` | `warm` | `csr-zarr` | >=20.000 s | 2.02x | 31874.9 MB | warm=20.000s<=1.000s | — |
| `feature_read.markers_64_dense_norm` | `cold` | `csr-zarr` | >=20.000 s | 2.02x | 7444.8 MB | cold=20.000s<=2.500s | — |
| `feature_read.markers_64_sparse_raw` | `warm` | `csr-zarr` | >=20.000 s | 1.00x | 9236.9 MB | warm=20.000s<=1.000s | — |
| `feature_read.markers_64_sparse_raw` | `cold` | `csr-zarr` | >=20.000 s | 1.00x | 6211.5 MB | cold=20.000s<=2.500s | — |
| `storage.materialize_normalized` | `warm` | `csc-mem` | 182.527 s | 0.69x | 77199.1 MB | eager_float32_copy | — |
| `subset.all_obs_norm_hvg` | `warm` | `csc-mem` | 5.350 s | 0.40x | 624.5 MB | — | — |
| `stats.full_qc_raw` | `warm` | `csc-mem` | >=20.000 s | 1.00x | 25729.8 MB | — | — |
| `stats.full_mean_var_norm` | `warm` | `csc-mem` | 1.605 s | 0.49x | 38.1 MB | — | — |
| `stats.grouped_clusters` | `warm` | `csc-mem` | >=20.000 s | 1.00x | 28990.4 MB | — | — |
| `stats.grouped_pseudobulk_sum` | `warm` | `csc-mem` | 5.391 s | 1.17x | 486.5 MB | — | — |
| `stats.grouped_markers_64` | `warm` | `csc-mem` | 3.066 s | 0.25x | 46.8 MB | — | — |
| `linalg.spmm_left_hvg_64` | `warm` | `csc-mem` | 10.256 s | 0.69x | 1772.0 MB | — | — |
| `transforms.raw_spmm_64` | `warm` | `csc-mem` | >=20.000 s | 1.00x | 11348.0 MB | norm/raw=1.00x | — |
| `feature_read.single_high` | `warm` | `csc-mem` | 481.8 ms | 0.05x | 0.0 MB | warm=0.482s<=0.250s | — |
| `feature_read.single_med` | `warm` | `csc-mem` | 476.7 ms | 0.05x | 0.0 MB | warm=0.477s<=0.250s | — |
| `feature_read.single_low` | `warm` | `csc-mem` | 477.1 ms | 0.05x | 0.0 MB | warm=0.477s<=0.250s | — |
| `feature_read.markers_64_dense_norm` | `warm` | `csc-mem` | 531.2 ms | 0.05x | 0.0 MB | warm=0.531s<=1.000s | — |
| `feature_read.markers_64_sparse_raw` | `warm` | `csc-mem` | >=20.000 s | 1.00x | 25729.7 MB | warm=20.000s<=1.000s | — |
| `storage.materialize_normalized` | `warm` | `csc-h5ad` | 189.502 s | 0.72x | 77310.0 MB | eager_float32_copy | — |
| `subset.all_obs_norm_hvg` | `warm` | `csc-h5ad` | >=20.000 s | 1.50x | 38594.6 MB | — | — |
| `subset.all_obs_norm_hvg` | `cold` | `csc-h5ad` | >=20.000 s | 1.50x | 38594.6 MB | — | — |
| `stats.full_qc_raw` | `warm` | `csc-h5ad` | >=20.000 s | 1.00x | 25729.7 MB | — | — |
| `stats.full_qc_raw` | `cold` | `csc-h5ad` | >=20.000 s | 1.00x | 38617.9 MB | — | — |
| `stats.full_mean_var_norm` | `warm` | `csc-h5ad` | 1.546 s | 0.47x | 37.4 MB | — | — |
| `stats.grouped_clusters` | `warm` | `csc-h5ad` | >=20.000 s | 1.00x | 28991.7 MB | — | — |
| `stats.grouped_pseudobulk_sum` | `warm` | `csc-h5ad` | 5.108 s | 1.11x | 492.4 MB | — | — |
| `stats.grouped_markers_64` | `warm` | `csc-h5ad` | 2.980 s | 0.24x | 46.5 MB | — | — |
| `linalg.spmm_left_hvg_64` | `warm` | `csc-h5ad` | 10.017 s | 0.67x | 1772.0 MB | — | — |
| `transforms.raw_spmm_64` | `warm` | `csc-h5ad` | >=20.000 s | 1.00x | 11498.1 MB | norm/raw=1.00x | — |
| `feature_read.single_high` | `warm` | `csc-h5ad` | 477.4 ms | 0.05x | 0.0 MB | warm=0.477s<=0.250s | — |
| `feature_read.single_high` | `cold` | `csc-h5ad` | 497.6 ms | 0.05x | 0.0 MB | amp=0.00x, cold=0.498s<=1.000s | — |
| `feature_read.single_med` | `warm` | `csc-h5ad` | 482.6 ms | 0.05x | 0.0 MB | warm=0.483s<=0.250s | — |
| `feature_read.single_med` | `cold` | `csc-h5ad` | 488.8 ms | 0.05x | 0.0 MB | amp=0.00x, cold=0.489s<=1.000s | — |
| `feature_read.single_low` | `warm` | `csc-h5ad` | 478.1 ms | 0.05x | 0.0 MB | warm=0.478s<=0.250s | — |
| `feature_read.single_low` | `cold` | `csc-h5ad` | 479.0 ms | 0.05x | 0.0 MB | amp=0.00x, cold=0.479s<=1.000s | — |
| `feature_read.markers_64_dense_norm` | `warm` | `csc-h5ad` | 688.7 ms | 0.07x | 0.0 MB | warm=0.689s<=1.000s | — |
| `feature_read.markers_64_dense_norm` | `cold` | `csc-h5ad` | 683.5 ms | 0.07x | 0.0 MB | amp=0.00x, cold=0.684s<=2.500s | — |
| `feature_read.markers_64_sparse_raw` | `warm` | `csc-h5ad` | 632.8 ms | 0.03x | 0.0 MB | warm=0.633s<=1.000s | — |
| `feature_read.markers_64_sparse_raw` | `cold` | `csc-h5ad` | 648.8 ms | 0.03x | 0.0 MB | amp=0.00x, cold=0.649s<=2.500s | — |
| `storage.materialize_normalized` | `warm` | `csc-zarr` | 184.525 s | 0.70x | 86604.2 MB | eager_float32_copy | — |
| `subset.all_obs_norm_hvg` | `warm` | `csc-zarr` | >=20.000 s | 1.50x | 13300.8 MB | — | — |
| `subset.all_obs_norm_hvg` | `cold` | `csc-zarr` | >=20.000 s | 1.50x | 18325.0 MB | — | — |
| `stats.full_qc_raw` | `warm` | `csc-zarr` | >=20.000 s | 1.00x | 25729.8 MB | — | — |
| `stats.full_qc_raw` | `cold` | `csc-zarr` | >=20.000 s | 1.00x | 15977.4 MB | — | — |
| `stats.full_mean_var_norm` | `warm` | `csc-zarr` | 388.1 ms | 0.12x | 0.0 MB | — | — |
| `stats.grouped_clusters` | `warm` | `csc-zarr` | >=20.000 s | 1.00x | 28991.5 MB | — | — |
| `stats.grouped_pseudobulk_sum` | `warm` | `csc-zarr` | 4.452 s | 0.97x | 485.3 MB | — | — |
| `stats.grouped_markers_64` | `warm` | `csc-zarr` | 736.4 ms | 0.06x | 46.6 MB | — | — |
| `linalg.spmm_left_hvg_64` | `warm` | `csc-zarr` | 9.900 s | 0.66x | 1772.0 MB | — | — |
| `transforms.raw_spmm_64` | `warm` | `csc-zarr` | >=20.000 s | 1.00x | 11508.0 MB | norm/raw=1.00x | — |
| `feature_read.single_high` | `warm` | `csc-zarr` | 108.7 ms | 0.01x | 3.1 MB | warm=0.109s<=0.250s | — |
| `feature_read.single_high` | `cold` | `csc-zarr` | 46.4 ms | 0.00x | 0.0 MB | amp=0.00x, cold=0.046s<=1.000s | — |
| `feature_read.single_med` | `warm` | `csc-zarr` | 20.5 ms | 0.00x | 0.0 MB | warm=0.020s<=0.250s | — |
| `feature_read.single_med` | `cold` | `csc-zarr` | 23.0 ms | 0.00x | 0.0 MB | amp=0.00x, cold=0.023s<=1.000s | — |
| `feature_read.single_low` | `warm` | `csc-zarr` | 17.2 ms | 0.00x | 0.0 MB | warm=0.017s<=0.250s | — |
| `feature_read.single_low` | `cold` | `csc-zarr` | 21.0 ms | 0.00x | 0.0 MB | amp=0.00x, cold=0.021s<=1.000s | — |
| `feature_read.markers_64_dense_norm` | `warm` | `csc-zarr` | 335.0 ms | 0.03x | 62.0 MB | warm=0.335s<=1.000s | — |
| `feature_read.markers_64_dense_norm` | `cold` | `csc-zarr` | 328.4 ms | 0.03x | 0.0 MB | amp=0.00x, cold=0.328s<=2.500s | — |
| `feature_read.markers_64_sparse_raw` | `warm` | `csc-zarr` | 263.5 ms | 0.01x | 1.3 MB | warm=0.264s<=1.000s | — |
| `feature_read.markers_64_sparse_raw` | `cold` | `csc-zarr` | 281.9 ms | 0.01x | 0.0 MB | amp=0.00x, cold=0.282s<=2.500s | — |
| `storage.materialize_normalized` | `warm` | `bpcells-cell` | 0.00 ms | 0.00x | 0.0 MB | lazy_on_the_fly | — |
| `subset.all_obs_norm_hvg` | `warm` | `bpcells-cell` | >=20.000 s | 1.50x | 1961.4 MB | — | — |
| `subset.all_obs_norm_hvg` | `cold` | `bpcells-cell` | >=20.000 s | 1.50x | 2006.0 MB | — | — |
| `stats.full_qc_raw` | `warm` | `bpcells-cell` | 8.556 s | 0.43x | 166.8 MB | — | — |
| `stats.full_qc_raw` | `cold` | `bpcells-cell` | 11.625 s | 0.58x | 237.3 MB | amp=1.00x | — |
| `stats.full_mean_var_norm` | `warm` | `bpcells-cell` | 7.266 s | 2.21x | 1.0 MB | — | — |
| `stats.grouped_clusters` | `warm` | `bpcells-cell` | >=20.000 s | 1.00x | 249.6 MB | — | — |
| `stats.grouped_pseudobulk_sum` | `warm` | `bpcells-cell` | >=20.000 s | 4.35x | 0.0 MB | — | — |
| `stats.grouped_markers_64` | `warm` | `bpcells-cell` | 14.463 s | 1.18x | 0.0 MB | — | — |
| `linalg.spmm_left_hvg_64` | `warm` | `bpcells-cell` | 3.610 s | 0.24x | 1501.5 MB | — | — |
| `transforms.raw_spmm_64` | `warm` | `bpcells-cell` | 11.682 s | 0.58x | 1756.9 MB | norm/raw=1.46x | — |
| `feature_read.single_high` | `warm` | `bpcells-cell` | 10.676 s | 1.11x | 113.7 MB | warm=10.676s<=0.250s | — |
| `feature_read.single_high` | `cold` | `bpcells-cell` | 11.907 s | 1.23x | 58.7 MB | amp=1.00x, cold=11.907s<=1.000s | — |
| `feature_read.single_med` | `warm` | `bpcells-cell` | 10.417 s | 1.08x | 60.7 MB | warm=10.417s<=0.250s | — |
| `feature_read.single_med` | `cold` | `bpcells-cell` | 11.859 s | 1.23x | 58.7 MB | amp=1.00x, cold=11.859s<=1.000s | — |
| `feature_read.single_low` | `warm` | `bpcells-cell` | 10.415 s | 1.08x | 59.4 MB | warm=10.415s<=0.250s | — |
| `feature_read.single_low` | `cold` | `bpcells-cell` | 11.811 s | 1.23x | 58.7 MB | amp=1.00x, cold=11.811s<=1.000s | — |
| `feature_read.markers_64_dense_norm` | `warm` | `bpcells-cell` | 13.338 s | 1.35x | 2282.1 MB | warm=13.338s<=1.000s | — |
| `feature_read.markers_64_dense_norm` | `cold` | `bpcells-cell` | 14.420 s | 1.46x | 2245.9 MB | amp=1.00x, cold=14.420s<=2.500s | — |
| `feature_read.markers_64_sparse_raw` | `warm` | `bpcells-cell` | 10.633 s | 0.53x | 82.0 MB | warm=10.633s<=1.000s | — |
| `feature_read.markers_64_sparse_raw` | `cold` | `bpcells-cell` | 11.961 s | 0.60x | 34.0 MB | amp=1.00x, cold=11.961s<=2.500s | — |
| `storage.materialize_normalized` | `warm` | `bpcells-feature` | 0.00 ms | 0.00x | 0.0 MB | lazy_on_the_fly | — |
| `subset.all_obs_norm_hvg` | `warm` | `bpcells-feature` | 15.886 s | 1.19x | 2849.8 MB | — | — |
| `subset.all_obs_norm_hvg` | `cold` | `bpcells-feature` | 16.324 s | 1.23x | 2894.0 MB | amp=0.10x | — |
| `stats.full_qc_raw` | `warm` | `bpcells-feature` | 10.184 s | 0.51x | 1502.3 MB | — | — |
| `stats.full_qc_raw` | `cold` | `bpcells-feature` | 14.524 s | 0.73x | 1491.1 MB | amp=1.00x | — |
| `stats.full_mean_var_norm` | `warm` | `bpcells-feature` | 14.052 s | 4.27x | 1606.4 MB | — | — |
| `stats.grouped_clusters` | `warm` | `bpcells-feature` | >=20.000 s | 1.00x | 455.1 MB | — | — |
| `stats.grouped_pseudobulk_sum` | `warm` | `bpcells-feature` | >=20.000 s | 4.35x | 0.0 MB | — | — |
| `stats.grouped_markers_64` | `warm` | `bpcells-feature` | 6.475 s | 0.53x | 0.0 MB | — | — |
| `linalg.spmm_left_hvg_64` | `warm` | `bpcells-feature` | 5.638 s | 0.38x | 1501.5 MB | — | — |
| `transforms.raw_spmm_64` | `warm` | `bpcells-feature` | >=20.000 s | 1.00x | 9261.6 MB | norm/raw=1.00x | — |
| `feature_read.single_high` | `warm` | `bpcells-feature` | 354.1 ms | 0.04x | 129.0 MB | warm=0.354s<=0.250s | — |
| `feature_read.single_high` | `cold` | `bpcells-feature` | 299.2 ms | 0.03x | 58.7 MB | amp=0.00x, cold=0.299s<=1.000s | — |
| `feature_read.single_med` | `warm` | `bpcells-feature` | 270.7 ms | 0.03x | 65.3 MB | warm=0.271s<=0.250s | — |
| `feature_read.single_med` | `cold` | `bpcells-feature` | 274.7 ms | 0.03x | 66.7 MB | amp=0.00x, cold=0.275s<=1.000s | — |
| `feature_read.single_low` | `warm` | `bpcells-feature` | 253.7 ms | 0.03x | 58.7 MB | warm=0.254s<=0.250s | — |
| `feature_read.single_low` | `cold` | `bpcells-feature` | 260.1 ms | 0.03x | 58.7 MB | amp=0.00x, cold=0.260s<=1.000s | — |
| `feature_read.markers_64_dense_norm` | `warm` | `bpcells-feature` | 3.028 s | 0.31x | 2278.2 MB | warm=3.028s<=1.000s | — |
| `feature_read.markers_64_dense_norm` | `cold` | `bpcells-feature` | 2.797 s | 0.28x | 2249.8 MB | amp=0.00x, cold=2.797s<=2.500s | — |
| `feature_read.markers_64_sparse_raw` | `warm` | `bpcells-feature` | 413.1 ms | 0.02x | 34.0 MB | warm=0.413s<=1.000s | — |
| `feature_read.markers_64_sparse_raw` | `cold` | `bpcells-feature` | 499.9 ms | 0.02x | 34.0 MB | amp=0.00x, cold=0.500s<=2.500s | — |
| `storage.materialize_normalized` | `warm` | `bpcells-cell-h5` | 0.00 ms | 0.00x | 0.0 MB | lazy_on_the_fly | — |
| `subset.all_obs_norm_hvg` | `warm` | `bpcells-cell-h5` | >=20.000 s | 1.50x | 694.2 MB | — | — |
| `subset.all_obs_norm_hvg` | `cold` | `bpcells-cell-h5` | >=20.000 s | 1.50x | 748.3 MB | — | — |
| `stats.full_qc_raw` | `warm` | `bpcells-cell-h5` | >=20.000 s | 1.00x | 214.5 MB | — | — |
| `stats.full_qc_raw` | `cold` | `bpcells-cell-h5` | >=20.000 s | 1.00x | 156.2 MB | — | — |
| `stats.full_mean_var_norm` | `warm` | `bpcells-cell-h5` | >=20.000 s | 6.08x | 0.0 MB | — | — |
| `stats.grouped_clusters` | `warm` | `bpcells-cell-h5` | >=20.000 s | 1.00x | 0.0 MB | — | — |
| `stats.grouped_pseudobulk_sum` | `warm` | `bpcells-cell-h5` | >=20.000 s | 4.35x | 0.0 MB | — | — |
| `stats.grouped_markers_64` | `warm` | `bpcells-cell-h5` | >=20.000 s | 1.63x | 0.0 MB | — | — |
| `linalg.spmm_left_hvg_64` | `warm` | `bpcells-cell-h5` | >=20.000 s | 1.34x | 1502.5 MB | — | — |
| `transforms.raw_spmm_64` | `warm` | `bpcells-cell-h5` | >=20.000 s | 1.00x | 29.6 MB | norm/raw=1.00x | — |
| `feature_read.single_high` | `warm` | `bpcells-cell-h5` | 17.738 s | 1.84x | 134.8 MB | warm=17.738s<=0.250s | — |
| `feature_read.single_high` | `cold` | `bpcells-cell-h5` | >=20.000 s | 2.07x | 0.0 MB | cold=20.000s<=1.000s | — |
| `feature_read.single_med` | `warm` | `bpcells-cell-h5` | >=20.000 s | 2.08x | 0.0 MB | warm=20.000s<=0.250s | — |
| `feature_read.single_med` | `cold` | `bpcells-cell-h5` | >=20.000 s | 2.08x | 38.7 MB | cold=20.000s<=1.000s | — |
| `feature_read.single_low` | `warm` | `bpcells-cell-h5` | >=20.000 s | 2.08x | 0.0 MB | warm=20.000s<=0.250s | — |
| `feature_read.single_low` | `cold` | `bpcells-cell-h5` | >=20.000 s | 2.08x | 38.6 MB | cold=20.000s<=1.000s | — |
| `feature_read.markers_64_dense_norm` | `warm` | `bpcells-cell-h5` | >=20.000 s | 2.02x | 0.0 MB | warm=20.000s<=1.000s | — |
| `feature_read.markers_64_dense_norm` | `cold` | `bpcells-cell-h5` | >=20.000 s | 2.02x | 70.7 MB | cold=20.000s<=2.500s | — |
| `feature_read.markers_64_sparse_raw` | `warm` | `bpcells-cell-h5` | >=20.000 s | 1.00x | 0.0 MB | warm=20.000s<=1.000s | — |
| `feature_read.markers_64_sparse_raw` | `cold` | `bpcells-cell-h5` | >=20.000 s | 1.00x | 71.1 MB | cold=20.000s<=2.500s | — |
| `storage.materialize_normalized` | `warm` | `bpcells-feature-h5` | 0.00 ms | 0.00x | 0.0 MB | lazy_on_the_fly | — |
| `subset.all_obs_norm_hvg` | `warm` | `bpcells-feature-h5` | >=20.000 s | 1.50x | 7.8 MB | — | — |
| `subset.all_obs_norm_hvg` | `cold` | `bpcells-feature-h5` | >=20.000 s | 1.50x | 3301.0 MB | — | — |
| `stats.full_qc_raw` | `warm` | `bpcells-feature-h5` | >=20.000 s | 1.00x | 0.0 MB | — | — |
| `stats.full_qc_raw` | `cold` | `bpcells-feature-h5` | >=20.000 s | 1.00x | 38.7 MB | — | — |
| `stats.full_mean_var_norm` | `warm` | `bpcells-feature-h5` | >=20.000 s | 6.08x | 0.0 MB | — | — |
| `stats.grouped_clusters` | `warm` | `bpcells-feature-h5` | >=20.000 s | 1.00x | 0.0 MB | — | — |
| `stats.grouped_pseudobulk_sum` | `warm` | `bpcells-feature-h5` | >=20.000 s | 4.35x | 0.0 MB | — | — |
| `stats.grouped_markers_64` | `warm` | `bpcells-feature-h5` | 6.447 s | 0.53x | 0.0 MB | — | — |
| `linalg.spmm_left_hvg_64` | `warm` | `bpcells-feature-h5` | 7.551 s | 0.51x | 1501.5 MB | — | — |
| `transforms.raw_spmm_64` | `warm` | `bpcells-feature-h5` | >=20.000 s | 1.00x | 11503.3 MB | norm/raw=1.00x | — |
| `feature_read.single_high` | `warm` | `bpcells-feature-h5` | 296.9 ms | 0.03x | 89.9 MB | warm=0.297s<=0.250s | — |
| `feature_read.single_high` | `cold` | `bpcells-feature-h5` | 307.5 ms | 0.03x | 58.7 MB | amp=0.00x, cold=0.308s<=1.000s | — |
| `feature_read.single_med` | `warm` | `bpcells-feature-h5` | 273.1 ms | 0.03x | 71.9 MB | warm=0.273s<=0.250s | — |
| `feature_read.single_med` | `cold` | `bpcells-feature-h5` | 275.8 ms | 0.03x | 71.3 MB | amp=0.00x, cold=0.276s<=1.000s | — |
| `feature_read.single_low` | `warm` | `bpcells-feature-h5` | 252.6 ms | 0.03x | 58.7 MB | warm=0.253s<=0.250s | — |
| `feature_read.single_low` | `cold` | `bpcells-feature-h5` | 256.9 ms | 0.03x | 58.7 MB | amp=0.00x, cold=0.257s<=1.000s | — |
| `feature_read.markers_64_dense_norm` | `warm` | `bpcells-feature-h5` | 3.178 s | 0.32x | 2279.9 MB | warm=3.178s<=1.000s | — |
| `feature_read.markers_64_dense_norm` | `cold` | `bpcells-feature-h5` | 2.999 s | 0.30x | 2301.0 MB | amp=0.01x, cold=2.999s<=2.500s | — |
| `feature_read.markers_64_sparse_raw` | `warm` | `bpcells-feature-h5` | 438.4 ms | 0.02x | 34.0 MB | warm=0.438s<=1.000s | — |
| `feature_read.markers_64_sparse_raw` | `cold` | `bpcells-feature-h5` | 773.9 ms | 0.04x | 34.0 MB | amp=0.01x, cold=0.774s<=2.500s | — |

### 2.6 Diagnostic Operations (`diagnostic.*`, Shown & Never Ranked)

| Operation | Mode | System | Median Time | vs `csr-mem` | Peak Working RAM | Key Diagnostic / Guardrail | Verified |
|---|---:|---|---:|---:|---:|---|:---:|
| `diagnostic.random_1pct_rows` | `warm` | `csr-mem` | >=20.000 s | 1.00x | 25729.5 MB | — | — |
| `diagnostic.all_features_blocks_256` | `warm` | `csr-mem` | >=2569.968 s | 1.00x | 934.7 MB | — | — |
| `diagnostic.random_1pct_rows` | `warm` | `cscm-h5ad` | 54.9 ms | 0.00x | 0.0 MB | — | — |
| `diagnostic.all_features_blocks_256` | `warm` | `cscm-h5ad` | >=1320.319 s | 0.51x | 932.6 MB | — | — |
| `diagnostic.all_features_blocks_256` | `cold` | `cscm-h5ad` | >=1617.445 s | 0.63x | 3465.7 MB | amp=1.00x | — |
| `diagnostic.random_1pct_rows` | `warm` | `cscm-zarr` | 75.2 ms | 0.00x | 0.0 MB | — | — |
| `diagnostic.all_features_blocks_256` | `warm` | `cscm-zarr` | >=1323.994 s | 0.52x | 932.6 MB | — | — |
| `diagnostic.all_features_blocks_256` | `cold` | `cscm-zarr` | >=1665.301 s | 0.65x | 3455.0 MB | amp=1.00x | — |
| `diagnostic.random_1pct_rows` | `warm` | `csr-gather` | >=20.000 s | 1.00x | 25726.6 MB | — | — |
| `diagnostic.random_1pct_rows` | `warm` | `csr-h5ad` | 1.856 s | 0.09x | 250.5 MB | — | — |
| `diagnostic.all_features_blocks_256` | `warm` | `csr-h5ad` | >=16669.317 s | 6.49x | 39023.4 MB | — | — |
| `diagnostic.all_features_blocks_256` | `cold` | `csr-h5ad` | >=16668.865 s | 6.49x | 39023.8 MB | amp=0.50x | — |
| `diagnostic.random_1pct_rows` | `warm` | `csr-zarr` | >=20.000 s | 1.00x | 5731.2 MB | — | — |
| `diagnostic.all_features_blocks_256` | `warm` | `csr-zarr` | >=19019.185 s | 7.40x | 40179.2 MB | — | — |
| `diagnostic.all_features_blocks_256` | `cold` | `csr-zarr` | >=19546.605 s | 7.61x | 40994.1 MB | amp=0.50x | — |
| `diagnostic.random_1pct_rows` | `warm` | `csc-mem` | >=20.000 s | 1.00x | 25727.7 MB | — | — |
| `diagnostic.all_features_blocks_256` | `warm` | `csc-mem` | >=220.946 s | 0.09x | 1578.4 MB | — | — |
| `diagnostic.random_1pct_rows` | `warm` | `csc-h5ad` | >=20.000 s | 1.00x | 38594.6 MB | — | — |
| `diagnostic.all_features_blocks_256` | `warm` | `csc-h5ad` | >=509.367 s | 0.20x | 1683.1 MB | — | — |
| `diagnostic.all_features_blocks_256` | `cold` | `csc-h5ad` | >=508.210 s | 0.20x | 1649.7 MB | amp=0.09x | — |
| `diagnostic.random_1pct_rows` | `warm` | `csc-zarr` | >=20.000 s | 1.00x | 15685.8 MB | — | — |
| `diagnostic.all_features_blocks_256` | `warm` | `csc-zarr` | >=976.059 s | 0.38x | 1245.3 MB | — | — |
| `diagnostic.all_features_blocks_256` | `cold` | `csc-zarr` | >=944.865 s | 0.37x | 3406.7 MB | amp=0.05x | — |
| `diagnostic.random_1pct_rows` | `warm` | `bpcells-cell` | 6.418 s | 0.32x | 1159.9 MB | — | — |
| `diagnostic.all_features_blocks_256` | `warm` | `bpcells-cell` | >=4817.925 s | 1.87x | 2363.3 MB | — | — |
| `diagnostic.all_features_blocks_256` | `cold` | `bpcells-cell` | >=5128.404 s | 2.00x | 2359.3 MB | amp=1.00x | — |
| `diagnostic.random_1pct_rows` | `warm` | `bpcells-feature` | 16.865 s | 0.84x | 1157.9 MB | — | — |
| `diagnostic.all_features_blocks_256` | `warm` | `bpcells-feature` | >=2478.582 s | 0.96x | 3467.1 MB | — | — |
| `diagnostic.all_features_blocks_256` | `cold` | `bpcells-feature` | >=2494.224 s | 0.97x | 3859.1 MB | amp=0.03x | — |
| `diagnostic.random_1pct_rows` | `warm` | `bpcells-cell-h5` | >=20.000 s | 1.00x | 0.0 MB | — | — |
| `diagnostic.all_features_blocks_256` | `warm` | `bpcells-cell-h5` | >=7814.449 s | 3.04x | 1070.2 MB | — | — |
| `diagnostic.all_features_blocks_256` | `cold` | `bpcells-cell-h5` | >=10269.220 s | 4.00x | 2359.5 MB | amp=0.99x | — |
| `diagnostic.random_1pct_rows` | `warm` | `bpcells-feature-h5` | >=20.000 s | 1.00x | 325.0 MB | — | — |
| `diagnostic.all_features_blocks_256` | `warm` | `bpcells-feature-h5` | >=2503.068 s | 0.97x | 1811.5 MB | — | — |
| `diagnostic.all_features_blocks_256` | `cold` | `bpcells-feature-h5` | >=2505.777 s | 0.98x | 3858.5 MB | amp=0.03x | — |

#### Provenance & Disclosure Notes
- `*` `bpcells-cell` on `de.wilcoxon_cluster_vs_rest` executed as `non_native` (generic-R:ranks(gene_blocks))
- `*` `bpcells-feature` on `de.wilcoxon_cluster_vs_rest` executed as `non_native` (generic-R:ranks(gene_blocks))
- `*` `bpcells-cell-h5` on `de.wilcoxon_cluster_vs_rest` executed as `non_native` (generic-R:ranks(gene_blocks))
- `*` `bpcells-feature-h5` on `de.wilcoxon_cluster_vs_rest` executed as `non_native` (generic-R:ranks(gene_blocks))
