# `sscm` v1.0 Verification, Sanitizer, & Benchmark Report

This document summarizes the `v1.0` verification gates, multi-ISA CPU/GPU kernel regression results, and end-to-end PyTorch GPU model training benchmarks for `sscm` (Succinct Sparse Count Matrix; see [`benchmarks/RESULTS.md`](./benchmarks/RESULTS.md) for the full 17-dataset, 1M-cell publication benchmark report).

- **Benchmark Hardware (`g2-standard-16` ephemeral VM, Linux 6.x / glibc 2.39):**
  - **CPU:** 16 vCPU Intel Xeon (`x86-64-v4`, AVX2 + BMI2 + AVX-512F/BW/DQ/VL), 64 GB RAM
  - **GPU:** 1x NVIDIA L4 (`23.66 GB` VRAM, Compute Capability `8.9`, Driver `580.178`, CUDA `13.2`, PyTorch `2.15`, CuPy `13+`)
- **Reproducibility Scripts:**
  - Pure-C11 sanitizer + contention + mutation fuzzer: [`fuzz/fuzz_open_and_decode.c`](./fuzz/fuzz_open_and_decode.c)
  - CUDA hardware sanitizer target: [`benchmarks/gpu_sanitizer_check.py`](./benchmarks/gpu_sanitizer_check.py)
  - Multi-ISA CPU + GPU kernel regression: [`benchmarks/bench_cpu_gpu_regression.py`](./benchmarks/bench_cpu_gpu_regression.py)
  - End-to-end PyTorch GPU training (`CountVAE` + `bf16` FlashAttention Transformer): [`benchmarks/bench_e2e_gpu_training.py`](./benchmarks/bench_e2e_gpu_training.py)

---

## 1. Database-Grade Sanitizer, Concurrency, & Conformance Gates

| Verification Gate | Scope & Configuration | Result |
|---|---|---|
| **Clean-Room Spec Conformance** | Pure-Python reference decoder (`tests/conformance/ref_decoder.py`) vs C11 & CUDA decoders across all 4 position codecs (`CRice-64`, `EF-64`, `Bitmap-64`, `Absent-EF-64`), `0..2` value planes, and `uint32` overflows | **Passed (`0` discrepancies)** |
| **Multi-ISA Bit Identity** | `SSCM_CPU=portable`, `SSCM_CPU=v3` (`AVX2+BMI2`), `SSCM_CPU=v4` (`AVX-512`), and `ARM64 NEON` (`-ffp-contract=off`) | **Passed (`<= 1e-13` f64, bit-exact integer/CSR/CSC)** |
| **`ASan + UBSan` + Fuzzing** | `-fsanitize=address,undefined -fno-sanitize-recover=all`, byte-granular heap redzones (`dlen + SSCM_PAD`), `100,000` structure-aware & havoc mutations exercising both `validate_records=True` and `validate_records=False` across all kernels | **Passed (`0` errors)** |
| **`TSan` + Thread Contention** | `-fsanitize=thread`, 8 concurrent `pthread` caller threads hammering shared `Store`s & `SSCM_POOL` (`800+` concurrent parallel jobs) + `25,000` fuzz inputs + `os.fork()` child worker pool tests | **Passed (`0` data races / errors)** |
| **NVIDIA `compute-sanitizer`** | Hardware L4 runs of `memcheck`, `synccheck`, `initcheck`, and `racecheck` (`--error-exitcode 1`) across all `4w`/`8w`, `f32`/`f64`, `RAW`/`LUT16`/`INLINE`, resident & packed-stream kernels | **Passed (`0` errors, `0` hazards)** |
| **Stateful Property Testing** | `Hypothesis` `RuleBasedStateMachine` + 20 deterministic 20-step trajectories (`400` random transform/offset/slice/transpose/copy/vstack/`.h5ad`/`.zarr`/GPU transitions vs dense float64 oracle) | **Passed (`120 passed, 0 failed`)** |
| **Ecosystem Upstream Suites** | Private `fast-array-utils` (`2,045 passed`), `anndata` (`4,156 passed`), and `scanpy` (`1,121 passed` with `filterwarnings=["error"]`) | **Passed (`0` failures)** |

---

## 2. Compression, I/O, CPU (`x86-64-v4`), & GPU (`NVIDIA L4`) Kernel Regression

Measured via `bench_cpu_gpu_regression.py` (`16` threads on CPU; `B = 4,096` random-row minibatches on NVIDIA L4 GPU; library-size normalized + `log1p` `LUT16` pipeline `N_norm`):

| Dataset (`N x G`, `nnz`) | CSR Size | `sscm` Size (`bits/nnz`, Ratio) | Encode / `.h5ad` Write / Read | CPU `N @ W` (`K=32`) vs SciPy CSR | GPU `T1` (`[4096, 2000]` HVG) vs In-VRAM CuPy CSR | GPU `T4_tok` (`B=4096`) |
|---|---:|---:|---:|---:|---:|---:|
| **`gwps_quick`** (`100k x 8,248`, `315.9M`) | `2,527.5 MB` | **`190.6 MB`** (`4.83 b/nnz`, **`13.26x`**) | `1.88 s` / `0.42 s` / `0.10 s` | **`0.71 s`** vs `2.97 s` (**`4.18x` faster**) | **`1.80 ms` (`2.28M c/s`)** vs `13.16 ms` (**`7.32x` faster**) | **`1.91 ms` (`2.15M c/s`)** |
| **`ts_quick`** (`100k x 60,606`, `328.7M`) | `2,630.1 MB` | **`277.9 MB`** (`6.76 b/nnz`, **`9.46x`**) | `2.34 s` / `0.11 s` / `0.12 s` | **`0.72 s`** vs `3.91 s` (**`5.41x` faster**) | **`2.36 ms` (`1.74M c/s`)** vs `4.03 ms` (**`1.71x` faster**) | **`2.80 ms` (`1.47M c/s`)** |
| **`peaks_atac`** (`11.9k x 143,887`, `104.0M`) | `832.1 MB` | **`88.4 MB`** (`6.80 b/nnz`, **`9.41x`**) | `0.97 s` / `0.04 s` / `0.04 s` | **`0.37 s`** vs `2.05 s` (**`5.52x` faster**) | **`4.30 ms` (`0.95M c/s`)** vs `7.92 ms` (**`1.84x` faster**) | **`8.50 ms` (`0.48M c/s`)** |
| **`visium8_spatial`** (`393.5k x 19,059`, `79.3M`) | `636.3 MB` | **`79.2 MB`** (`7.98 b/nnz`, **`8.04x`**) | `0.55 s` / `0.03 s` / `0.05 s` | **`0.20 s`** vs `0.90 s` (**`4.40x` faster**) | **`1.25 ms` (`3.29M c/s`)** vs `1.75 ms` (**`1.40x` faster**) | **`1.14 ms` (`3.59M c/s`)** |
| **`gwps_1m`** (`1,000k x 8,248`, `3.16B`) | `37,934.2 MB` | **`1,907.0 MB`** (`4.83 b/nnz`, **`19.89x`**) | `18.35 s` / `0.77 s` / `0.83 s` | **`6.99 s`** (`mean_var`: `4.33 s`, `group_mv`: `3.41 s`) | **`3.01 ms` (`1.36M c/s`)**; CuPy CSR **OOMs 24 GB L4** | **`2.97 ms` (`1.38M c/s`)** |

---

## 3. End-to-End PyTorch GPU Model Training (`NVIDIA L4` 24 GB)

Measured via `bench_e2e_gpu_training.py` executing full PyTorch `bf16` mixed-precision forward + Negative-Binomial / masked-token loss + `loss.backward()` + `AdamW.step()` with `nvidia-smi` hardware SM utilization sampling:

### 3.1 Workload 1: `scVI`-Style Negative-Binomial Count VAE (`B = 4,096`, `2,000` HVGs)

#### A. `gwps_1m` (`1,000,000` cells x `8,248` genes, `3.16B` nnz — `37.93 GB` CSR exceeds `24 GB` L4 VRAM)

| DataLoader Pipeline | Throughput (`cells/s`) | Epoch Time (`s/epoch`) | Step Time (`ms`) | Data Stall (`wait / step`) | GPU SM Util (`%`) | Peak GPU VRAM (`MB`) | PCIe H2D / Batch (`MB`) | PCIe H2D / Epoch (`GB`) | Speedup vs `scipy_csr` (`nw=1 / 4 / 8`) |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| **`sscm (residence="vram")`** | **`228,650`** | **`4.37 s`** | **`17.91 ms`** | **`5.0%`** | **`96.7%`** | `2,679 MB` | **`0.00 MB`** | **`0.00 GB`** | **`12.74x` / `3.33x` / `1.95x`** |
| **`sscm (residence="stream", nt=8)`** | **`220,977`** | **`4.53 s`** | **`18.53 ms`** | **`9.5%`** | **`95.5%`** | **`800 MB`** | **`7.93 MB`** | **`1.94 GB`** | **`12.31x` / `3.22x` / `1.88x`** |
| **`sscm (residence="stream", nt=4)`** | **`217,752`** | **`4.59 s`** | **`18.81 ms`** | **`11.0%`** | **`91.9%`** | **`800 MB`** | **`7.93 MB`** | **`1.94 GB`** | **`12.13x` / `3.17x` / `1.85x`** |
| `sscm (residence="cpu", nt=8)` | `101,578` | `9.84 s` | `40.32 ms` | `54.6%` | `46.0%` | `704 MB` | `32.77 MB` | `8.00 GB` | `5.66x` / `1.48x` / `0.86x` |
| `sscm (residence="cpu", nt=4)` | `74,927` | `13.35 s` | `54.66 ms` | `66.6%` | `33.6%` | `704 MB` | `32.77 MB` | `8.00 GB` | `4.17x` / `1.09x` / `0.64x` |
| `scipy_csr (num_workers=1)` | `17,952` | `55.70 s` | `228.16 ms` | `92.0%` | `7.9%` | `704 MB` | `32.77 MB` | `8.00 GB` | `1.00x` |
| `scipy_csr (num_workers=4)` | `68,619` | `14.57 s` | `59.68 ms` | `69.4%` | `29.4%` | `704 MB` | `32.77 MB` | `8.00 GB` | — |
| `scipy_csr (num_workers=8)` | `117,571` | `8.51 s` | `34.83 ms` | `43.7%` | `51.4%` | `704 MB` | `32.77 MB` | `8.00 GB` | — |

#### B. `ts_quick` (`100,000` cells x `60,606` full human genes, `328.7M` nnz — includes NVMe `.h5ad` CSR baseline)

| DataLoader Pipeline | Throughput (`cells/s`) | Epoch Time (`s/epoch`) | Data Stall (`wait / step`) | GPU SM Util (`%`) | Peak GPU VRAM (`MB`) | PCIe H2D / Batch (`MB`) | Speedup vs `h5ad_csr (nw=4)` | Speedup vs `scipy_csr (nw=4)` |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| **`sscm (residence="vram")`** | **`228,270`** | **`0.44 s`** | **`7.1%`** | **`94.8%`** | `1,048 MB` | **`0.00 MB`** | **`7.10x`** | **`2.48x`** |
| **`sscm (residence="stream", nt=8)`** | **`217,728`** | **`0.46 s`** | **`12.0%`** | **`95.0%`** | **`816 MB`** | **`12.13 MB`** | **`6.78x`** | **`2.36x`** |
| **`sscm (residence="stream", nt=4)`** | **`214,265`** | **`0.47 s`** | **`13.8%`** | **`92.9%`** | **`816 MB`** | **`12.13 MB`** | **`6.67x`** | **`2.33x`** |
| `scipy_csr (num_workers=1)` | `25,353` | `3.94 s` | `88.7%` | `10.7%` | `704 MB` | `32.77 MB` | `0.79x` | `0.28x` |
| `scipy_csr (num_workers=4)` | `92,139` | `1.09 s` | `58.4%` | `44.1%` | `704 MB` | `32.77 MB` | `2.87x` | `1.00x` |
| `scipy_csr (num_workers=8)` | `141,253` | `0.71 s` | `32.8%` | `66.4%` | `704 MB` | `32.77 MB` | `4.40x` | `1.53x` |
| `h5ad_csr (num_workers=4, NVMe)` | `32,137` | `3.11 s` | `85.4%` | `13.8%` | `704 MB` | `32.77 MB` | `1.00x` | `0.35x` |

---

### 3.2 Workload 2: Gene-Token Foundation Transformer (`B = 128`, `T = 1,024`, 6-layer `d = 512` `bf16` FlashAttention + `AdamW`)

| Dataset | DataLoader Pipeline | Throughput (`cells/s` / `tok/s`) | Step Time (`ms`) | Data Stall (`wait / step`) | GPU SM Util (`%`) | Peak GPU VRAM (`MB`) | PCIe H2D / Batch (`MB`) | Host Store RAM (`GB`) |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| **`gwps_1m`** | **`sscm (residence="stream", nt=4)`** | **`155.7 c/s` (`159.3k tok/s`)** | **`822.0 ms`** | **`0.19%`** | **`99.8%`** | **`16,117 MB`** | **`0.25 MB`** (`1.95 GB/ep`) | **`1.91 GB`** |
| (`1M x 8,248`) | **`sscm (residence="vram")`** | **`153.9 c/s` (`157.5k tok/s`)** | `831.4 ms` | `0.40%` | `99.5%` | `18,040 MB` | **`0.00 MB`** (`0.00 GB/ep`) | **`1.91 GB`** |
| | `sscm (residence="cpu", nt=4)` | `152.7 c/s` (`156.3k tok/s`) | `837.9 ms` | `1.58%` | `98.3%` | `16,114 MB` | `1.05 MB` (`8.20 GB/ep`) | **`1.91 GB`** |
| | `scipy_csr (num_workers=4)` | `155.9 c/s` (`159.5k tok/s`) | `820.7 ms` | `0.06%` | `99.7%` | `16,114 MB` | `1.05 MB` (`8.20 GB/ep`) | `25.29 GB` (f32) / `37.93 GB` (f64) |
| **`ts_quick`** | **`sscm (residence="vram")`** | **`153.5 c/s` (`156.0k tok/s`)** | **`833.8 ms`** | **`0.18%`** | **`99.7%`** | `16,717 MB` | **`0.00 MB`** (`0.00 GB/ep`) | **`0.28 GB`** |
| (`100k x 60,606`) | **`sscm (residence="stream", nt=4)`** | **`152.7 c/s` (`155.3k tok/s`)** | `837.8 ms` | **`0.20%`** | **`99.7%`** | **`16,440 MB`** | **`0.36 MB`** (`0.28 GB/ep`) | **`0.28 GB`** |
| | `scipy_csr (num_workers=4)` | `152.8 c/s` (`155.4k tok/s`) | `837.5 ms` | `0.06%` | `99.8%` | `16,436 MB` | `1.05 MB` (`0.82 GB/ep`) | `2.63 GB` |

---

### Key Architectural Takeaways from E2E Training

1. **Fast MLP / VAE Training (`CountVAE`, `~17 ms/step`) Is Heavily Data-Bound Under Standard Loaders — and `sscm` Eliminates the Bottleneck:**
   - Standard PyTorch `DataLoader` over in-RAM `SciPy CSR` spends **`92%` (`nw=1`), `69%` (`nw=4`), and `44%` (`nw=8`)** of step time stalled waiting for CPU row slicing + dense scatter + H2D transfer (`7.9%–51.4%` GPU SM utilization), and backed `.h5ad` CSR (`nw=4`) stalls **`85.4%`** of the time (`13.8%` SM utilization).
   - `sscm` keeps the L4 GPU at **`92%–97%` SM utilization** in **both** `residence="vram"` (`228.7k cells/s`, `4.37 s/ep`) and **`residence="stream"` (`221.0k cells/s`, `4.53 s/ep`)** — delivering **`12.1–12.7x` speedup over 1-worker CSR**, **`3.17–3.33x` over 4-worker CSR**, **`1.88–1.95x` over 8-worker CSR**, and **`6.8–7.1x` over 4-worker `.h5ad` CSR**.
2. **Compressed Record Streaming (`residence="stream"`) Matches In-VRAM Speed (`96.6%`) with Zero Resident Store VRAM:**
   - Gathering byte-aligned compressed cell records via `M.pack_batch_records` into double-buffered pinned host memory (`7.93 MB/batch` vs `32.77 MB/batch` dense float32 = **`4.13x` less PCIe traffic**) and decoding on GPU warps on an async CUDA prefetch stream achieves **`220,977 cells/s`** (`vs 228,650 cells/s` in-VRAM) while using only **`800 MB` total GPU VRAM** (`0 B` resident store on GPU) and beating CPU-side decode (`residence="cpu"`) by **`2.18–2.91x`**.
3. **Heavy Sequence-Length Transformer Pretraining (`bf16` FlashAttention, `~825 ms/step`, `16+ GB` Activations/Optimizer) Is Compute-Bound — Where `sscm` Wins on Memory & Multi-GPU Scalability:**
   - At `825 ms/step`, GPU Tensor Cores stay `> 99.5%` utilized across loaders (`data_wait < 0.4%`), while `sscm (residence="stream")` keeps **`0 B` of dataset in VRAM** (leaving full GPU memory for foundation model weights & sequence activations), cuts PCIe H2D traffic **`2.9–4.2x`**, and shrinks host RAM per dataset **`9.5–19.9x`** (`1.91 GB` vs `25.3–37.9 GB` CSR at `1M` cells — critical when running 4–8 DDP processes per node or streaming `10M+`-cell corpora).
