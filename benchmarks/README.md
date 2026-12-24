# `sscm` CI Performance, Streaming Memory, & Sanitizer Checks

This directory holds fast, self-contained **`sscm`-only** performance, bounded-RAM, and GPU kernel sanitizer checks with zero external competitor dependencies:

- **[`bench_cpu_gpu_regression.py`](./bench_cpu_gpu_regression.py)** (`< 15s` default synthetic run):
  1. **Multi-ISA Bit-Identity:** Verifies `SSCM_CPU=portable` matches active SIMD kernels (`neon`, `v3` AVX2+BMI2, `v4` AVX-512) via `sscm.write` / `sscm.read`.
  2. **Bounded-Memory Streaming I/O (`sscm.write` & `sscm.read`):** Streams multi-shard `.h5ad` inputs into `.h5ad`, `.zarr`, and `.sscm` containers and verifies via `tracemalloc` that peak Python allocation stays strictly bounded (`O(1 chunk)`), plus `c_heap_bytes == 0` on memory-mapped `.sscm` stores.
  3. **`SSCMDataLoader` Throughput:** Benchmarks `dense`, `csr`, `tokens`, `residence="stream"` GPU warp-decode emulation (or CUDA `cupy` on GPU hosts), and `backed=True` `shuffle_mode="block"` rolling reservoir shuffling.
  4. **Core Compute Kernels:** Benchmarks lazy normalized `mean_var`, `group_mean_var`, two-way `SpMM` (`N @ W` and `N.T @ U`), zero-centered `sscm.linalg.pca`, and parallel `sscm_methods.wilcoxon`.
- **[`gpu_sanitizer_check.py`](./gpu_sanitizer_check.py)**:
  - Exercises all `4w`/`8w`, `f32`/`f64`, `RAW`/`LUT`/`INLINE`, resident `DeviceStore`, and packed streaming CUDA kernels under `emu` or NVIDIA `compute-sanitizer`.

> **Cross-System Publication Benchmarks:** The full multi-system benchmark suite (`sscm_bench`, comparing `sscm` against `CSR`, `CSC`, `BPCells`, `TileDB-SOMA`, `annbatch`, `scDataset`, and `Dask + Zarr`) lives in the companion manuscript repository under `sscm-paper/benchmarks/`.

## Quickstart

```bash
# Run the self-contained CI performance & bounded-RAM check (< 15s, zero args required)
python benchmarks/bench_cpu_gpu_regression.py

# Optional: write JSON telemetry or run against custom dataset(s)
python benchmarks/bench_cpu_gpu_regression.py --out /tmp/sscm_ci_perf.json

# Run GPU kernel sanitizer check (CPU warp emulator or --backend cupy on CUDA hosts)
python benchmarks/gpu_sanitizer_check.py --backend emu
```
