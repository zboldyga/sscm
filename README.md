# `sscm` — Succinct Sparse Count Matrix (`v1.0.0`)

`sscm` (`SSCMMatrix`) is a succinct sparse non-negative integer count matrix format and compute runtime for Python, `AnnData`, `Scanpy`, CuPy, and PyTorch.

**Documentation:** [**Overview & Guides**](./docs/index.md) · [**Dtypes & Numerical Semantics**](./docs/concepts/dtypes-and-numerics.md) · [**Binary Format Spec (`v1.0`)**](./spec/FORMAT.md) · [**Python API**](./docs/api/python/matrix.md) · [**C Extension ABI & C11 Core**](./docs/api/c/c_api.md)

## Count types

> Full reference: [**Dtypes & Numerical Semantics**](./docs/concepts/dtypes-and-numerics.md).

New matrices, including streamed and on-disk conversions, return raw counts as `uint32` by default. Signed and floating inputs are accepted when their values are finite, nonnegative integers in range. SSCM logs these conversions at `INFO`. COO, CSR and CSC inputs may contain unsorted or repeated coordinates. SSCM checks each value before adding duplicates. Sums above 4,294,967,295 raise `OverflowError`.

For example, two `uint8` entries of 200 and 100 at the same coordinate produce 300. To request a different output type, pass `dtype=` or use `.astype(...)`. Explicit casts can narrow counts or round them (`float32` represents every integer only through 16,777,216). Saved SSCM views keep their recorded dtype. Arithmetic has its own promotion rules. For example, `np.log1p(X)` on raw counts returns `float64`, while `np.log1p(X.astype(np.float32))` returns `float32`.

Raw `uint32` counts sum to `uint64` by default. If the total exceeds that range, `.sum()` raises `OverflowError`. Use `.sum(dtype=np.float64)` for a floating-point result. On the GPU, integer sums that could exceed the exact range of `float64` use the host count reduction and return the result to the device.

Lazy scales before powers and square roots execute in the order written. A trailing column scale can still use the row lookup table. A column scale followed by a power uses inline evaluation. Repeated scales count toward the 32-operation pipeline limit. When scaling a low-rank or grouped offset, SSCM can transfer a power of two between its factors. If that retry also loses range, it raises `OverflowError`. Actual floating-point overflow can still produce infinity, and invalid arithmetic can produce NaN.

## Core Capabilities

- **Unified CPU + GPU succinct binary representation (`4.4–8.3 bits/nnz`, `8–20x` smaller than CSR):** Partitions matrices into a 2D grid of Tiles (`Tile Rows` of uniform power-of-2 height `1..64` x variable-width `Tile Columns`) combining frequency-ordered dense `Bitmap-64` tiles with adaptive strict Elias-Fano tiles (`Present SEF-64`, `Absent SEF-64`), transposed `0..22`-plane bit-sliced values (`count == 1` singleton elision + `uint32` overflow stream), and `64`-byte framed `xxHash64`-checksummed streams (`SSCMDAT\x01` + `SSCMAUX\x01`). Full bitstream specification: [`spec/FORMAT.md`](./spec/FORMAT.md).
- **Multi-ISA C11 CPU & CUDA/HIP GPU execution on the exact same bytes:**
  - **CPU (`sscm._core`):** Portable C11, `x86-64-v3` (`AVX2+BMI2`), `x86-64-v4` (`AVX-512`), `ARM64 NEON`, and `ARM64 SVE/SVE2` (`Py_LIMITED_API` `abi3`, fork-safe persistent worker pool, `20 ms` `SIGINT` responsiveness).
  - **GPU (`sscm.cuda` & `sscm.torch`):** Direct warp-synchronous CUDA/HIP decode (`read_dense`, `read_csr`, `read_tokens`, `SpMM`, `rSpMM`, `reduce`) plus `SSCMDataLoader` supporting VRAM-resident (`residence="vram"`), async pinned compressed cell-record streaming (`residence="stream"`, `0 B` resident store in VRAM), and CPU-decoded (`residence="cpu"`) modes.
- **Canonicalizing two-layer lazy transformations:** Evaluates zero-preserving pipelines (`Diag(r_post) * phi_core(X) * Diag(c_post)`) on the fly via per-row lookup tables (combining eager `count == 1`, `< 64` low-count LUT, and vectorized SIMD chunk evaluation) and handles structured additive offsets (`LowRankOffset`, `GroupOffset`) algebraically via BLAS and exact cross-term identities without densifying `N x G`.
- **Self-contained RAM, HDF5/Zarr I/O, & proactive OOM guards:** Owns validated buffers independently of HDF5/Zarr lifetimes, performs cross-platform multithreaded `.h5ad` reads and concurrent `.zarr` v2/v3 chunk I/O, deduplicates shared `Store`s across `adata.layers`, compacts slice views on `.copy()` without CSR intermediates, and checks materializations against `decode_limit`.
- **Three introspection surfaces:**
  - `repr(X)` — concise 2-line summary for interactive exploration.
  - `X.check_performance()` — structured report separating value-preserving actions (`[SAME OUTPUT]`) from order-sensitive mathematical explanations (`[INFO — ORDER MATTERS]`).
  - `X.diagnostics()` — privacy-safe technical bug-report telemetry containing zero feature names, cell IDs, paths, or values.

## Verification & Benchmarks

See [`BENCHMARKS.md`](./BENCHMARKS.md) for `v1.0.0` sanitizer gates (`ASan+UBSan`, `TSan`, NVIDIA `compute-sanitizer`, `Hypothesis` stateful machine, clean-room `ref_decoder.py` conformance), multi-ISA CPU/GPU kernel regressions, and end-to-end PyTorch GPU model training benchmarks.
