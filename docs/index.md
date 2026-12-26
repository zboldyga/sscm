# `sscm` — Succinct Sparse Count Matrix (`v0.1.0`)

`sscm` is a succinct sparse non-negative integer count matrix format and compute runtime for Python, `AnnData`, `Scanpy`, CuPy, PyTorch, and downstream C/C++ extensions.

An immutable [`Store`](api/python/matrix.md) partitions an `N x G` matrix of `uint32` counts (`0 <= count <= 4,294,967,295`) into a 2D Tile Grid (`4.4–8.3 bits/nnz`, typically `8–20x` smaller than CSR) across two self-contained, `xxHash64`-checksummed byte streams (`SSCMDAT\x01` + `SSCMAUX\x01`) whose on-disk layout is identical to their zero-copy in-memory representation (`Disk == RAM`, `0 B` unpacked C heap).

---

## Key Capabilities

- **Normalized `uint32` count stores with IEEE-754-faithful lazy pipelines:** All raw count inputs validate to `uint32` (merging duplicate coordinates after per-slot validation without narrow integer wraparound), while [`SSCMMatrix`](api/python/matrix.md) evaluates two-layer lazy transformations `Diag(r_post) * phi_core(X) * Diag(c_post) + Offset` in the exact floating-point order written. See [**Dtypes & Numerical Semantics**](concepts/dtypes-and-numerics.md).
- **Multi-ISA C11 CPU & warp-synchronous GPU execution on the exact same bytes:**
    - **CPU (`sscm._core`):** Portable C11, `ARM64 NEON`, `ARM64 SVE/SVE2`, `x86-64-v3` (`AVX2+BMI2`), and `x86-64-v4` (`AVX-512`), compiled as Python `3.11+` Stable ABI (`abi3`) extensions with `-ffp-contract=off` / `/fp:precise` cross-ISA determinism, a fork-safe persistent arena thread pool, and `20 ms` `SIGINT` responsiveness.
    - **GPU ([`sscm.cuda`](api/python/cuda.md)):** Direct NVRTC/HIPRTC warp-synchronous decode (`read_dense`, `read_csr`, `read_tokens`), compressed `@` (`SpMM` / `rSpMM`), exact reductions, zero-copy DLPack / CuPy / PyTorch interop, and a deterministic C++20 CPU warp emulator (`device="emu"`).
- **Unified `O(1 chunk)` streaming & backed I/O ([`sscm.read` / `sscm.write`](api/python/io.md)):** Read, write, and stream-concatenate `.h5ad`, `.zarr` (v2/v3), and standalone `.sscm` directories without full-matrix CSR inflation, with zero-payload-read [`BackedSSCMMatrix`](api/python/io.md) / [`BackedAnnData`](api/python/io.md) views and shared-`Store` deduplication across `AnnData.layers`.
- **Compressed linear algebra ([`sscm.linalg`](api/python/linalg.md)) & downstream C ABI ([`c_api.h`](api/c/c_api.md)):** Compute exact column-centered PCA and Gustavson sparse-by-sparse products (`spgemm`) directly on compressed tiles, or write external multithreaded C/C++ kernels over [`SSCMMatrix.core_view`](api/python/matrix.md) via `sscm.get_include()` and the `"sscm._C_API"` `PyCapsule`.

---

## Quickstart

```python
import numpy as np
import scipy.sparse as sp
import sscm

# 1. Encode sparse or dense non-negative counts (always normalized to uint32)
counts = sp.random(4096, 2048, density=0.05, format="csr", dtype=np.int32, random_state=0)
counts.data = np.abs(counts.data) % 50 + 1
X = sscm.SSCMMatrix(counts)
assert X.dtype == np.dtype("uint32")

# 2. Build a lazy two-layer pipeline without materializing N x G
size_factors = 1e4 / np.maximum(X.sum(axis=1, dtype=np.float64), 1.0)
X_norm = np.log1p(X.astype(np.float32) * size_factors[:, None])

# 3. Compute exact moments, SpMM, and PCA directly on compressed tiles
col_mean, col_var = X_norm.mean_var(axis=0, correction=1)
pca_res = sscm.linalg.pca(X_norm, n_components=30)

# 4. Persist and reload lazy views or open zero-copy backed slices
sscm.write("counts_norm.h5ad", X_norm, overwrite=True)
X_backed = sscm.read("counts_norm.h5ad", backed=True)
batch_csr = X_backed[:128, :512].to_memory().tocsr()
```

---

## Documentation Map

### Concepts & Specifications

| Guide | Topics Covered |
|---|---|
| [**Dtypes & Numerical Semantics**](concepts/dtypes-and-numerics.md) | `uint32` count normalization, per-slot validation before duplicate merging, `.astype()` precision, `sscm.read` / `sscm.write` dtype rules, checked `uint64` CPU/GPU reductions, and IEEE-754 order preservation across lazy pipelines, offsets, and `SpMM`/`rSpMM`. |
| [**Binary Format Specification (`v1.0`)**](spec/format.md) | Complete wire format for `SSCMDAT\x01`, `SSCMAUX\x01`, `LFOR-64`, `PFOR-64`, `Bitmap-64` / `SEF-64` / `Absent SEF-64` tiles, `0..22`-plane values, `.h5ad` / `.zarr` `IOSpec("sscm_matrix", "1.0.0")`, and `SSCMSV01` direct-addressable scale vectors. |

### Python API Reference

| Module | Primary Symbols |
|---|---|
| [**Matrices & Stores**](api/python/matrix.md) | `SSCMMatrix`, `Store`, `vstack`, `hstack`, `TokenBatch`, `CodecPreset` |
| [**Unified & Backed I/O**](api/python/io.md) | `read`, `write`, `BackedSSCMMatrix`, `BackedAnnData`, `sscm.io.*` |
| [**Lazy Transforms & Offsets**](api/python/transforms.md) | Two-layer pipeline semantics, `LowRankOffset`, `GroupOffset`, `CompositeOffset` |
| [**Sparse Linear Algebra**](api/python/linalg.md) | `sscm.linalg.pca`, `PCAResult`, `gram_matrix`, `as_linear_operator`, `spgemm`, `GramDtype` |
| [**GPU & CUDA Runtime**](api/python/cuda.md) | `DeviceSSCMMatrix`, `DeviceStore`, `CupyBackend`, `EmuBackend`, `StreamDecodeMeta`, `decode_packed_batch` |
| [**Runtime, Memory, Threads & Diagnostics**](api/python/runtime.md) | `num_threads`, `decode_limit`, `available_memory`, `active_isa`, `cpu_features`, `get_include`, `PerformanceReport`, `SSCMError` hierarchy |

### C API & Headless C11 Core Reference

| Reference | Scope |
|---|---|
| [**Downstream C Extension ABI (`c_api.h`)**](api/c/c_api.md) | `PyCapsule` ABI (`sscm_c_api_v1`), `sscm.get_include()`, multithreaded `parallel_for` + `decode_row_f64` walkthrough, and auto-extracted `c_api.h` reference. |
| [**Headless C11 Core Modules**](api/c/core_modules.md) | Pure-C11 engine architecture, multi-ISA unity builds, core structs (`sscm_layout`, `sscm_store`, `sscm_view`, `sscm_rec`, `sscm_vh`, `sscm_row_cursor`), and auto-extracted inventory of `src/sscm/_core/*.{h,c}`. |
