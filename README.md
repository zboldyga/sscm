# `cscm` — Compressed Sparse Count Matrix (`v1.0.0`)

`cscm` (`CSCMMatrix` / `Matrix`) is a general-purpose compressed sparse non-negative integer count matrix format (`S2c`) and compute runtime for Python, `AnnData`, `Scanpy`, CuPy, and PyTorch.

## Core Capabilities

- **Unified CPU + GPU `S2c` binary representation (`4.8–8.0 bits/nnz`, `8–20x` smaller than CSR):** Combines frequency-ordered dense bitmap segments (`Bitmap-64`) with adaptive sparse segments (`CRice-64`, `EF-64`, `Absent-EF-64`), transposed 2-plane + `Q2`-checkpointed values (`count == 1` singleton elision + `uint32` overflow patches), and `64`-byte framed `xxHash64`-checksummed streams (`CSCMDAT\x01` + `CSCMAUX\x01`). Full bitstream specification: [`spec/FORMAT.md`](./spec/FORMAT.md).
- **Multi-ISA C11 CPU & CUDA GPU execution on the exact same bytes:**
  - **CPU (`cscm._core`):** Portable C11, `x86-64-v3` (`AVX2+BMI2`), `x86-64-v4` (`AVX-512`), and `ARM64 NEON` (`Py_LIMITED_API` `abi3`, fork-safe persistent worker pool, `20 ms` `SIGINT` responsiveness).
  - **GPU (`cscm.cuda` & `cscm.torch`):** Direct warp-synchronous CUDA decode (`read_dense`, `read_csr`, `read_tokens`, `SpMM`, `rSpMM`, `reduce`) plus `CSCMDataLoader` supporting VRAM-resident (`residence="vram"`), async pinned compressed cell-record streaming (`residence="stream"`, `0 B` resident store in VRAM), and CPU-decoded (`residence="cpu"`) modes.
- **Canonicalizing two-layer lazy transformations:** Evaluates zero-preserving pipelines (`Diag(r_post) * phi_core(X) * Diag(c_post)`) on the fly via per-row 16-entry lookup tables (`LUT16`) and handles structured additive offsets (`LowRankOffset`, `GroupOffset`) algebraically via BLAS and exact cross-term identities without densifying `N x G`.
- **Self-contained RAM, HDF5/Zarr I/O, & proactive OOM guards:** Owns validated buffers independently of HDF5/Zarr lifetimes, performs parallel unfiltered `.h5ad` `pread` and concurrent `.zarr` v2/v3 chunk I/O, deduplicates shared `Store`s across `adata.layers`, compacts slice views on `.copy()` without CSR intermediates, and checks materializations against `decode_limit`.
- **Three introspection surfaces:**
  - `repr(X)` — concise 2-line summary for interactive exploration.
  - `X.check_performance()` — structured report separating value-preserving actions (`[SAME OUTPUT]`) from order-sensitive mathematical explanations (`[INFO — ORDER MATTERS]`).
  - `X.diagnostics()` — privacy-safe technical bug-report telemetry containing zero feature names, cell IDs, paths, or values.

## Verification & Benchmarks

See [`BENCHMARKS.md`](./BENCHMARKS.md) for `v1.0.0` sanitizer gates (`ASan+UBSan`, `TSan`, NVIDIA `compute-sanitizer`, `Hypothesis` stateful machine, clean-room `ref_decoder.py` conformance), multi-ISA CPU/GPU kernel regressions, and end-to-end PyTorch GPU model training benchmarks.
