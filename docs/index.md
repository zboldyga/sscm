# SSCM Usage & API Documentation

Practical usage recipes, full Python API reference, and developer internals for `sscm` (`v0.1.0`, binary format `v1.0`). For the high-level conceptual motivation, empirical benchmarks, and architectural overview, see the repository [`README.md`](https://github.com/zboldyga/sscm/blob/main/README.md).

---

## Python API Reference

| Module | Primary Symbols & Scope |
|---|---|
| [**Matrices & Stores**](api/python/matrix.md) | `SSCMMatrix`, `Store`, `vstack`, `hstack`, `TokenBatch`, `CodecPreset` |
| [**Unified & Backed I/O**](api/python/io.md) | `read`, `write`, `BackedSSCMMatrix`, `BackedAnnData`, `sscm.io.*` (`.h5ad`, `.zarr` v2/v3, `.sscm`) |
| [**Lazy Transforms & Offsets**](api/python/transforms.md) | Two-layer elementwise pipelines, `LowRankOffset`, `GroupOffset`, `CompositeOffset` |
| [**Sparse Linear Algebra**](api/python/linalg.md) | `sscm.linalg.pca`, `PCAResult`, `gram_matrix`, `as_linear_operator`, `spgemm`, `GramDtype` |
| [**GPU & CUDA Runtime**](api/python/cuda.md) | `DeviceSSCMMatrix`, `DeviceStore`, `CupyBackend`, `EmuBackend`, `StreamDecodeMeta`, `decode_packed_batch` |
| [**Runtime, Memory, Threads & Diagnostics**](api/python/runtime.md) | `num_threads`, `decode_limit`, `available_memory`, `active_isa`, `cpu_features`, `get_include`, `PerformanceReport`, `SSCMError` hierarchy |

---

## Usage Examples

### 1. `AnnData` & `Scanpy` Workflows (`sscm-scverse`)

Install `sscm[io]` alongside `sscm-scverse[scverse]` and call `sscm_scverse.enable()` once per session to register `@singledispatch` handlers across `anndata`, `fast-array-utils`, `scanpy`, and `squidpy`, as well as `IOSpec("sscm_matrix", "1.0.0")` persistence for `.h5ad` and `.zarr`.

> **Raw integer count requirement:** SSCM encodes non-negative integer counts (`0 <= count <= 4,294,967,295`) and derives floating-point values lazily. Pre-normalized floating-point matrices cannot be encoded into an SSCM store (raises [`NonCountInputError`](api/python/runtime.md#sscm.NonCountInputError)). If an existing `.h5ad` already stores normalized floats in `adata.X` and raw counts in `layers["counts"]`, read or wrap the raw count layer directly (`sscm.read("file.h5ad", elem="layers/counts")` or `adata.X = sscm.SSCMMatrix(adata.layers["counts"])`).

```python
import anndata as ad
import scanpy as sc
import sscm
import sscm_scverse

sscm_scverse.enable()

# Convert an existing .h5ad / .zarr file on read (streams in bounded chunks)
adata = sscm.read("atlas.h5ad")
adata.layers["counts"] = adata.X  # zero-copy shared count store

# Standard Scanpy preprocessing runs lazily without materializing CSR or dense arrays
sc.pp.normalize_total(adata, target_sum=1e4)
sc.pp.log1p(adata)
sc.pp.highly_variable_genes(adata, n_top_genes=2000)
sc.pp.scale(adata, zero_center=True)  # attaches algebraic LowRankOffset without densifying
sc.pp.pca(adata, n_comps=30)

# Persist SSCM-backed AnnData (.h5ad or .zarr) and reload via AnnData or sscm
adata.write_h5ad("atlas_sscm.h5ad")
reloaded = ad.read_h5ad("atlas_sscm.h5ad")
assert isinstance(reloaded.X, sscm.SSCMMatrix)
```

---

### 2. Standalone `SSCMMatrix`: Construction, Slicing & Reductions

`sscm` requires only `numpy` and `scipy` for in-memory construction and computation. All raw count inputs validate per entry as finite non-negative integers in `[0, 4_294_967_295]` and normalize to `dtype == uint32` (summing duplicate sparse coordinates in checked 64-bit integer arithmetic):

```python
import numpy as np
import scipy.sparse as sp
import sscm

# Construct from SciPy CSR / CSC / COO, 2D NumPy arrays, or chunk iterables
rng = np.random.default_rng(0)
counts = sp.random(4096, 2048, density=0.05, format="csr", dtype=np.int32, random_state=rng)
counts.data = np.abs(counts.data) % 50 + 1
X = sscm.SSCMMatrix(counts)
assert X.dtype == np.dtype("uint32")

# Zero-copy 2D slicing, index arrays, boolean masks, and transposition
sub = X[:512, [0, 10, 25, 100]]
X_t = X.T

# Checked uint64 count reductions (or pass dtype=np.float64 for floating-point accumulation)
cell_totals = X.sum(axis=1)                   # uint64
gene_totals_f64 = X.sum(axis=0, dtype=np.float64)

# Exact moments and grouped per-cluster statistics directly on compressed tiles
gene_mean, gene_var = X.mean_var(axis=0, correction=1)
clusters = rng.integers(0, 8, size=X.shape[0], dtype=np.int32)
grp_mean, grp_var, grp_counts = X.group_mean_var(clusters, n_groups=8, correction=1)
```

For large streams generated chunk by chunk without holding a full CSR matrix in RAM, use [`SSCMMatrix.from_csr_chunks`](api/python/matrix.md#sscm.SSCMMatrix):

```python
def chunk_iter():
    for _ in range(4):
        c = sp.random(1024, 2048, density=0.05, format="csr", dtype=np.uint32, random_state=0)
        yield c

X_streamed = sscm.SSCMMatrix.from_csr_chunks(chunk_iter, n_cols=2048)
```

---

### 3. Lazy Transformations, Centering Offsets & Linear Algebra

Use `.astype(np.float32)` or `.astype(np.float64)` to opt into floating-point views. Zero-preserving operations (`*`, `/`, `np.log1p`, `np.expm1`, `np.sqrt`, `np.arcsinh`, `**`, `.clip`, threshold comparisons `>`) compose lazily on the compressed store, while subtracting column or group baselines attaches an algebraic offset (`LowRankOffset` or `GroupOffset`) without densifying implicit zeros:

```python
import numpy as np
import sscm

# Library-size normalization + log1p in float32 (shares X.store with 0 B duplicated counts)
scale = (1e4 / np.maximum(X.sum(axis=1, dtype=np.float64), 1.0)).astype(np.float32)
Y = np.log1p(X.astype(np.float32) * scale[:, None])
assert Y.store is X.store

# Column centering without densifying N x G (promotes offset-bearing view to float64)
col_mean = Y.mean(axis=0)
Y_centered = Y - col_mean
assert Y_centered.has_offset

# Batch / condition background subtraction via GroupOffset
batch_ids = np.zeros(Y.shape[0], dtype=np.int32)
batch_table = col_mean[None, :]
Y_debatched = Y.add_group_offset(batch_ids, batch_table, subtract=True)

# Matrix multiplication (SpMM / rSpMM), centered PCA, and sparse-by-sparse SpGEMM
W = np.ones((Y.shape[1], 16), dtype=np.float64)
proj = Y_centered @ W
pca_res = sscm.linalg.pca(Y, n_components=30)
```

---

### 4. Streaming Conversion, Multi-Shard Concatenation & Backed Views

[`sscm.write`](api/python/io.md#sscm.write) and [`sscm.read`](api/python/io.md#sscm.read) work uniformly across `.h5ad`, `.zarr` (v2 and v3), and standalone `.sscm` directories (`data.bin` + `aux.bin`):

```python
import sscm

# Persist a raw count store or a lazy transformed SSCMMatrix view
sscm.write("counts_raw.zarr", X, overwrite=True)
sscm.write("counts_norm.zarr", Y, overwrite=True)

# Stream-concatenate multiple raw count .h5ad / .zarr shards in bounded O(1 chunk) RAM
sscm.write(
    "combined_atlas.h5ad",
    ["counts_raw.zarr", "counts_raw.zarr"],
    join="outer",
    overwrite=True,
)

# Open a zero-payload-read backed view and materialize only the requested slice
adata_backed = sscm.read("combined_atlas.h5ad", backed=True)
batch_csr = adata_backed.X[:128, :512].to_memory().tocsr()

# Or read just the matrix element directly without loading obs/var DataFrames
X_only = sscm.read("combined_atlas.h5ad", elem="X")
```

---

### 5. GPU Execution & Token Batches (`sscm.cuda`)

With `sscm[cuda12]` or `sscm[cuda13]` installed (or `device="emu"` on any CPU machine via the built-in deterministic warp emulator), compressed stores and lazy pipelines execute directly on the device:

```python
import numpy as np
import sscm

# Transfer compressed bytes + lazy pipeline metadata (use "cuda" on NVIDIA GPUs, "emu" on CPU)
Y_dev = Y.to("emu")

dev_sums = Y_dev.sum(axis=1)
rhs = np.ones((Y.shape[1], 8), dtype=np.float32)
dev_proj = Y_dev @ rhs

# Pack variable-length nonzero rows into fixed-width padded token sequences for transformers
tokens = Y.pack_tokens(rows=np.arange(64), max_tokens=128, truncate_policy="top_values")
# tokens.col_ids: (64, 128) int32 (-1 pad), tokens.values: (64, 128) float32, tokens.lengths: (64,) int32
```

For multi-worker and multi-GPU DDP PyTorch training (`residence="vram"`, `"stream"`, or `"cpu"`), use `SSCMDataset` and `SSCMDataLoader` from the companion `sscm-torch` package.

---

### 6. Threads, Memory Guardrails & Diagnostics

```python
import sscm

# Scope worker thread count and proactive materialization OOM limits
with sscm.num_threads(8), sscm.decode_limit("4GiB"):
    dense_block = Y[:256, :256].toarray()

# Inspect actionable performance advisories or privacy-safe bug-report telemetry
report = Y.check_performance()
diag = Y.diagnostics()  # contains zero gene names, cell IDs, file paths, or data values
```

---

## Technical & Developer Reference

Supporting specifications and internal architecture documentation for contributors, numerical auditors, and downstream C/C++ extension authors:

| Reference | Scope |
|---|---|
| [**Dtypes & Numerical Semantics**](concepts/dtypes-and-numerics.md) | `uint32` count validation, per-slot duplicate merging, supported view dtypes (`uint32`, `bool`, `float32`, `float64`), `sscm.read` / `sscm.write` dtype rules, checked `uint64` CPU/GPU reductions, and IEEE-754 order preservation. |
| [**Binary Format Specification (`v1.0`)**](spec/format.md) | Complete wire specification for `SSCMDAT\x01`, `SSCMAUX\x01`, `LFOR-64`, `PFOR-64`, `Bitmap-64` / `Present SEF-64` / `Absent SEF-64` tiles, bit-transposed count planes, `.h5ad` / `.zarr` `IOSpec("sscm_matrix", "1.0.0")`, and `SSCMSV01` scale vectors. |
| [**Downstream C Extension ABI (`c_api.h`)**](api/c/c_api.md) | Versioned `"sscm._C_API"` `PyCapsule` dispatch table (`sscm_c_api_v1`), `sscm.get_include()`, multithreaded `parallel_for` + `decode_row_f64` extension walkthrough, and auto-extracted `c_api.h` reference. |
| [**C Core Architecture & Modules**](api/c/core_modules.md) | Pure-C engine architecture under `src/sscm/_core/`, multi-ISA unity compilation, persistent arena worker pool, core structs (`sscm_layout`, `sscm_store`, `sscm_view`, `sscm_rec`, `sscm_vh`, `sscm_row_cursor`), and auto-extracted 25-file module inventory. |

Repository-level verification and benchmark reports: [`VERIFICATION_PLAN.md`](https://github.com/zboldyga/sscm/blob/main/VERIFICATION_PLAN.md) · [`BENCHMARKS.md`](https://github.com/zboldyga/sscm/blob/main/BENCHMARKS.md).
