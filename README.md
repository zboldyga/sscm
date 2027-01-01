# `sscm` — Succinct Sparse Count Matrix

[![DOI](https://zenodo.org/badge/DOI/10.5281/zenodo.25861092.svg)](https://doi.org/10.5281/zenodo.25861092)

> [!NOTE]
> The full manuscript is in progress. This README is an initial rough outline, and the figures are preliminary and subject to change. Code for generating the figures and reproducing the benchmarks will be released with the paper.

Measuring biology at scale often involves sampling discrete counts of molecules or reads, which produces large sparse **count matrices** across single-cell, spatial, chromatin, perturbation, and multi-omics assays. Standard tools hold these matrices in memory as general-purpose sparse arrays (CSR or CSC) and use a separate compression step when moving data between disk and memory.

**SSCM** is built on the observation that sparse count matrices do not need a separate compression step layered onto an uncompressed array: they can be stored in a succinct format and operated on directly, with normalized floating-point values computed on demand from the integer counts. As a result, datasets take up far less space on disk, stream faster from storage, and fit at larger scales in CPU and GPU memory.

SSCM is a general binary format and native C and CUDA engine for any sparse non-negative integer count matrix, though its benchmarks and ecosystem integrations initially target computational biology. This release includes the core engine and Python bindings (`sscm`, in this repository) alongside `sscm-scverse`, `sscm-methods`, and `sscm-torch`, with tentative R integrations for Seurat and Bioconductor under exploration. See [Getting Started](#getting-started) for a quick setup, and the [API & Usage Documentation](https://github.com/zboldyga/sscm/blob/main/docs/index.md) for expanded usage examples and full API reference.

---

## Why Standard Sparse Formats Become a Bottleneck

CSR and CSC store each nonzero entry as a value and an index, grouped by row in CSR and by column in CSC. For large biological count matrices, this layout has three practical drawbacks:

1. **Storage and decompression.** With 32-bit values and 32-bit indices, each nonzero entry occupies 64 bits in memory, excluding row or column pointers. File codecs such as gzip, Zstandard, and Blosc reduce file size on disk, but once decompressed for analysis, the arrays expand back to their full in-memory size.
2. **Raw and normalized expression.** Many workflows keep the original integer counts alongside a normalized floating-point matrix, roughly doubling memory use. Centering each feature introduces a further problem: subtracting a nonzero feature mean turns implicit zeros in that column into nonzero values.
3. **Access by cell or feature.** Computing library sizes and reading batches of cells are fast in CSR. Retrieving individual genes across all cells is fast in CSC. Typical analyses alternate between both access patterns.

To examine how much storage biological count matrices require and how their entries are distributed, an evaluation set of **53 biological datasets across seven assay groups** was analyzed. The collection spans observational and perturbation single-cell RNA sequencing, spatial capture and in-situ imaging, single-cell chromatin and genome profiling, surface-protein and barcode panels, and bulk or pooled sequencing.

**Figure 1a** shows how widely these matrices vary in dimensions and overall density: fewer than 0.1% of entries are nonzero in the Visium HD 2 µm matrix, compared with 91% in a CITE-seq antibody panel. Despite that variation, most nonzero counts are small (**Figure 1b**). Averaged across the 53 datasets, **57.1%** of nonzero entries equal one and **97.6%** are below 64, while larger counts occur more often in full-length RNA sequencing and bulk assays.

Detection frequency also varies sharply within a single matrix. **Figure 1c** orders features from most frequent to rarest by the fraction of observations in which each feature is detected (*column occupancy*). Within the same dataset, some features appear in nearly every observation and others in fewer than one in a thousand. Together, small counts and wide occupancy variation within each matrix leave substantial room for a more tailored representation.

![Figure 1: Structural properties of sparse molecular count matrices across 53 biological datasets](https://raw.githubusercontent.com/zboldyga/sscm/main/docs/assets/figures/Figure_1_Dataset_Properties.png)

*In Figure 1a, dashed circles mark sparse matrices where tiles span multiple observations (`tile_height > 1`); the column-occupancy bands in Figure 1c are illustrative matrix-wide ranges, whereas actual codec selection operates per tile ([How SSCM Works](#how-sscm-works)).*

---

## What SSCM Delivers in Practice

On the same 53 datasets, **Figure 2a,b** compares stored file size and in-memory matrix footprint across SSCM, 32-bit CSR and CSC arrays, standard file codecs, and BPCells. SSCM averaged **6.7 bits per nonzero entry** on disk and occupied the same 6.7 bits per nonzero in memory, roughly one-tenth the space of a 32-bit CSR or CSC matrix. Keeping a normalized expression view alongside the raw counts raised the average footprint only to **6.8 bits per nonzero**, because the view records the normalization parameters and computes floating-point values on demand.

**Figure 2c** compares end-to-end runtimes for quality control (QC), highly variable gene (HVG) selection, principal component analysis (PCA), differential expression, and spatial autocorrelation, both on in-memory datasets and on larger atlases capped at 32 GiB of RAM. Under the 32 GiB RAM limit, SSCM ran from cold file open through QC, HVG selection, and 50-component PCA on 3.4 million cells in **57 seconds**. On a 27.9-million-cell MERFISH spatial dataset, SSCM computed Moran's *I* (a measure of spatial autocorrelation) in **7.1 minutes**, whereas all other tested implementations ran out of memory. In GPU training benchmarks on an NVIDIA H100, SSCM reduced epoch times on data-bound workloads (CellTypist, scVI, and CPA), whereas on compute-bound training (scGPT) runtimes were similar across loaders.

![Figure 2: Cross-modality compression, active RAM footprint, and real-world workflow runtimes](https://raw.githubusercontent.com/zboldyga/sscm/main/docs/assets/figures/Figure_2.png)

---

## How SSCM Works

The patterns in Figure 1 point to two ways of saving space while supporting direct queries: represent small integer counts with few bits, and choose position encodings locally according to density. SSCM partitions the matrix into tiles so these choices happen per region, and keeps the raw integer counts intact when analyses request normalized expression.

### 1. Two-Dimensional Tiling and Storage Layout

Consider a count matrix with $N$ observations (rows) and $G$ features (columns). SSCM orders features of similar detection frequency into adjacent columns, preserving the original feature indices in a column map, and partitions the matrix into rectangular **tiles** (**Figure 3a**).

Across the columns, features are grouped into at most 64 tiles, each with its own width in columns. Along the rows, tiles have a uniform height in observations: typically a height of 1 (so each observation spans at most 64 tiles), or a power-of-two height up to 64 observations in very sparse spatial or chromatin matrices so adjacent observations share indexing overhead (Figure 3a illustrates a tile height of 4). Input observation order is kept intact, so mini-batch shuffling and contiguous row reads require no row permutation. Within each tile, nonzero positions and counts are stored in separate blocks: in the highlighted $4 \times 4$ tile in Figure 3a, numbering positions down each column starting at zero gives positions `[0, 2, 5, 11, 12]` and counts `[1, 1, 5, 1, 2]`.

**Figure 3b** shows how a matrix is arranged on disk and in memory across two byte arrays:

- `aux` stores matrix dimensions, the column map, summary statistics, and byte offsets into `data` for direct record lookup.
- `data` stores the packed tile records (`Record[r]`), each prefixed by a compact tile directory (`tile_mask`, codec tags, and tile bit lengths) that lets queries jump directly to tiles overlapping the requested columns and skip the rest.

Because `aux` and `data` keep the same byte layout on disk and when mapped into memory, reading a batch of observations or a subset of features decodes only the tiles touched by the query.

![Figure 3: SSCM logical tiling and identical in-memory / on-disk binary layout](https://raw.githubusercontent.com/zboldyga/sscm/main/docs/assets/figures/Figure_3_Memory_Layout.png)

### 2. Adaptive Position and Count Encoding

The highlighted tile in Figure 3a has five nonzero entries across 16 positions, giving a *tile occupancy* of $5/16$. Because tile occupancy varies widely across a matrix, SSCM selects one of three position encodings for each tile (**Figure 4a**):

- **Present SEF-64** records the sorted nonzero positions using Strict Elias–Fano encoding, a compact representation for increasing integers.
- **Bitmap-64** assigns one bit per position in the tile to indicate whether a nonzero count is present.
- **Absent SEF-64** records the positions of the zeros instead; a completely full tile requires zero position bits.

At write time, the encoder weighs storage cost against decoding speed. Bitmaps are especially fast to scan and query, so the default `balanced` preset retains `Bitmap-64` at intermediate-to-high occupancies where switching early to `Absent SEF-64` would save few bits (**Figure 4c** shows measured full-tile decode and random column lookup times). Across real datasets, a single matrix often combines all three (**Figure 4b**): in the Allen Brain 10x single-cell RNA-seq dataset, 18% of stored nonzero entries lie in `Present SEF-64` tiles, 48% in `Bitmap-64` tiles, and 34% in `Absent SEF-64` tiles.

Counts are encoded separately, as shown in the lower right of **Figure 3b**. If every nonzero count in a tile equals one, a single flag bit records that fact and no count payload is written. Otherwise, SSCM stores the low-order bits of the counts in transposed bit planes (each plane holding the corresponding bit across every count in the tile) and places occasional large counts in an overflow stream. CPU and GPU kernels execute on the same encoded representation.

![Figure 4: Adaptive per-tile position codecs across occupancy, real datasets, and kernel latency](https://raw.githubusercontent.com/zboldyga/sscm/main/docs/assets/figures/Figure_4_Position_Codecs.png)

### 3. Normalized Expression on Demand

Many analyses use normalized floating-point expression for steps such as PCA while retaining raw integer counts for modeling or differential expression. SSCM serves both from one stored count matrix. Because floating-point views are always evaluated from stored integer counts, SSCM requires raw non-negative integer counts when encoding a matrix and does not accept inputs whose values are already fractional floating-point numbers.

**Figure 5a** illustrates this workflow using `AnnData` and `Scanpy` with `sscm-scverse` enabled on an SSCM-backed matrix. Normalizing each cell to a target sum of 10,000 counts and applying `log1p` records a per-cell scale factor and the sequence of operations to apply, leaving the underlying `uint32` counts untouched. Suppose a gene has a raw count of five in a cell with 20,000 total counts: when that entry is read from the normalized view, SSCM evaluates $\log(1 + 5 \times 10{,}000 / 20{,}000)$, while reading the raw-count layer still returns five.

Normalization and `log1p` leave zeros unchanged. Centering does not. After subtracting a gene's mean, every implicit zero in that column takes the value of the negative mean. SSCM stores feature or group offsets separately (**Figure 5b**) so operations such as matrix multiplication and centered PCA incorporate the offset algebraically without materializing a dense $N \times G$ matrix.

![Figure 5: Lazy pipeline construction and on-demand raw-to-float replay](https://raw.githubusercontent.com/zboldyga/sscm/main/docs/assets/figures/Figure_5_Lazy_Pipeline.png)

---

## Getting Started

```bash
pip install "sscm[io]" "sscm-scverse[scverse]"
```

> **Raw integer count requirement:** SSCM encodes non-negative integer counts (`0, 1, 2, ...`). Matrices whose values are already fractional floating-point numbers (such as pre-normalized `log1p` data) cannot be loaded into an SSCM store; always start from the raw count matrix or raw count layer.

### 1. Convert an existing CSR/CSC `.h5ad` file or matrix

```python
import sscm
import sscm_scverse

sscm_scverse.enable()

# Load a CSR/CSC .h5ad of raw counts into memory as an SSCM-backed AnnData
adata = sscm.read("raw_counts.h5ad")

# Or stream-convert a large CSR/CSC .h5ad directly on disk in bounded memory
sscm.write("atlas_sscm.h5ad", "raw_counts.h5ad")

# Or wrap an existing in-memory SciPy CSR/CSC count matrix directly
X = sscm.SSCMMatrix(csr_counts)
```

### 2. Work with an existing SSCM dataset in `Scanpy` / `AnnData`

```python
import anndata as ad
import scanpy as sc
import sscm
import sscm_scverse

sscm_scverse.enable()

adata = ad.read_h5ad("atlas_sscm.h5ad")  # or sscm.read("atlas_sscm.h5ad", backed=True)
adata.layers["counts"] = adata.X

sc.pp.normalize_total(adata, target_sum=1e4)
sc.pp.log1p(adata)
sc.pp.highly_variable_genes(adata, n_top_genes=2000)
sc.pp.pca(adata, n_comps=30)

# Saves the shared compressed count store alongside the lazy normalized view
adata.write_h5ad("atlas_processed.h5ad")
```

For standalone `SSCMMatrix` operations (without `Scanpy`), multi-file streaming concatenation, GPU execution, and the full API reference, see the [API & Usage Documentation](https://github.com/zboldyga/sscm/blob/main/docs/index.md).

### Initial Release Packages

This repository provides `sscm` version `0.1.0`, implementing version `1.0` of the SSCM binary format. Three separate Python packages connect SSCM to higher-level workflows, and R integrations for Seurat and Bioconductor are being explored:

| Package | Role |
|---|---|
| **`sscm`** | Read and write compressed count matrices, build lazy views, compute statistics and PCA, run GPU kernels, or use the C interface. |
| **`sscm-scverse`** | Use `SSCMMatrix` inside `AnnData` and supported `Scanpy` and `Squidpy` workflows. |
| **`sscm-methods`** | Run accelerated differential expression (`NEBULA`, `MAST`, `SCEPTRE`, `tradeSeq`, `miloDE`, Wilcoxon), spatial autocorrelation, and marker selection. |
| **`sscm-torch`** | Stream compressed cell batches and foundation-model token sequences into PyTorch `Dataset` and `DataLoader` pipelines. |

---

## Verification and Reliability

SSCM is verified to ensure that stored counts are recovered intact and that operations on compressed matrices agree with independent implementations.

- **Count recovery and formal proofs.** Tests compare decoded matrices, random-access lookups, and slices against the original inputs. Automated formal verification tools (`CBMC` model checking and `Alive2` compiler translation checks) also verify all possible inputs within bounded tile and matrix sizes for selected C encoding, decoding, and lookup routines.
- **Numerical accuracy.** Calculations are checked against NumPy, SciPy, and 128-bit reference arithmetic (`GNU MPFR`). For core single-precision math functions, checks cover all $2^{32}$ `float32` bit patterns.
- **Cross-backend and file handling.** Randomized property tests (`Hypothesis`) compare CPU and GPU execution across matrix geometries, slices, lazy views, reductions, matrix products, PCA, and disk round-trips. Separate sanitizer and fuzzing suites test malformed files and check for memory errors and integer overflow.

The proof harnesses and test suites live in [`verify/`](https://github.com/zboldyga/sscm/tree/main/verify) and [`tests/`](https://github.com/zboldyga/sscm/tree/main/tests) and continue to expand in ongoing work.

---

## Contributions and Feedback

This project does not accept external code contributions or pull requests. Feedback, questions, bug reports, and critique from the scientific community are nonetheless deeply valued and appreciated; opening a [GitHub Issue](https://github.com/zboldyga/sscm/issues) is the best way to ask questions or start a conversation.

---

## License and Citation

Distributed under the [BSD 3-Clause License](https://github.com/zboldyga/sscm/blob/main/LICENSE). The software archive is indexed on Zenodo under DOI [`10.5281/zenodo.25861092`](https://doi.org/10.5281/zenodo.25861092); citation details for the accompanying manuscript will be posted here when available.

```bibtex
@software{boldyga_sscm,
  author       = {Boldyga, Zach},
  title        = {{SSCM}: Succinct Sparse Count Matrix},
  year         = {2027},
  publisher    = {Zenodo},
  doi          = {10.5281/zenodo.25861092},
  url          = {https://doi.org/10.5281/zenodo.25861092}
}
```
