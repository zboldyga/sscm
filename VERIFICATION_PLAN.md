# SSCM Formal Verification & Cross-Architecture Equivalence Plan

Status: **Implementation Blueprint (`SSCM v1.0`, Post-Review Revision)**  
Scope: Core `sscm` (`src/sscm/_core/` C11 + SIMD + `c_api.h` `PyCapsule` v1, `src/sscm/cuda/` & `tests/emu.h` CUDA / HIP + CPU Warp Emulator, `src/sscm/` Planner, Layer-2 Algebraic Engine & Streaming I/O, `verify/`, `fuzz/`, and `tests/`), with decoupled companion verification suites in standalone sibling repositories `../sscm-methods`, `../sscm-torch`, and `../sscm-scverse`

---

## 1. Purpose, Architecture & Canonical Specification

`sscm` (Succinct Sparse Count Matrix, specified in [`spec/FORMAT.md`](./spec/FORMAT.md)) is a domain-neutral lossless binary file format and zero-copy in-memory compressed linear-algebra & array engine (`SSCMDAT\x01`, `SSCMAUX\x01`, and `SSCMSV01`) for $N \times G$ (`shape = (n_rows, n_cols)`) non-negative integer count matrices ($0 \le \text{count} \le 2^{32}-1$) paired with lazy two-layer transformations:
$$M = \operatorname{Diag}(r_{\text{post}})\,\phi_{\text{core}}(X)\,\operatorname{Diag}(c_{\text{post}}) + \text{Offset}$$

The ecosystem is organized into **four standalone repositories**, each with its own decoupled verification and test suite (with core `sscm` having zero dependencies on any companion package):
- **`sscm` (`src/sscm/`, `verify/`, `tests/`):** Core format, multi-ISA C11/SIMD engine (`_sscm`, `_sscm_avx2`, `_sscm_avx512`, `_sscm_sve`), `sscm._C_API` (`PyCapsule` row-cursor & thread-pool C-API), `SSCMMatrix` / `Store` / `BackedSSCMMatrix`, linear algebra (`pca`, `gram_matrix`, `spgemm`), streaming HDF5/Zarr/`.sscm` I/O, and CUDA/HIP GPU support.
- **`sscm-torch` (`../sscm-torch/`, `../sscm-torch/verify/`):** PyTorch `SSCMDataset`, multi-worker/DDP `SSCMDataLoader` (`dense`, `csr`, `tokens`), and `pack_tokens`.
- **`sscm-methods` (`../sscm-methods/`, `../sscm-methods/verify/`):** Standalone ISO C11 `abi3` extension (`sscm_methods._ext`) consuming `sscm._C_API` for zero-copy statistical and spatial methods (`wilcoxon`, `morans_i`, `gearys_c`, differential expression, and marker scoring).
- **`sscm-scverse` (`../sscm-scverse/`, `../sscm-scverse/verify/`):** `AnnData` / `BackedAnnData` and `scanpy` integration bridge.

The core runtime executes across **5 CPU instruction-set targets** and **2 GPU warp/wavefront widths**:
- **CPU (`src/sscm/_core/`):** Portable Scalar C11, `AVX2` (`_sscm_avx2`: `AVX2 + BMI1/BMI2 + LZCNT + POPCNT + FMA`), `AVX-512` (`_sscm_avx512`: `AVX-512F/BW/DQ/VL`), `ARM64 NEON` (`_sscm` on `aarch64`), and `ARM64 SVE / SVE2-BITPERM` (`_sscm_sve`).
- **GPU (`src/sscm/cuda/kernels.cu`):** 32-lane warps (NVIDIA CUDA & AMD RDNA) and 64-lane wavefronts (AMD CDNA / Instinct), executable on CPU via the C++20 warp emulator (`tests/emu.h`). *(Note on GPU layout: `DeviceStore` in `src/sscm/cuda/_device_matrix.py:904-905` transcodes `tile_height > 1` stores to an equivalent `tile_height = 1` store on CPU prior to GPU upload; that conversion has its own dedicated equivalence proof obligation in §1.1 Property 3.)*

---

### 1.1 Four Core Mathematical Properties (+ Soundness & Wire Durability)

To keep specifications stable as codecs, dispatch thresholds, and hardware backends evolve, the entire verification effort is organized around **four canonical mathematical properties** and **two system safety invariants**:

#### Property 1: Representation Correctness
$$\operatorname{Decode}(\operatorname{Encode}(X)) = \operatorname{Canonicalize}(X)$$
- **Independent Definition of $\operatorname{Canonicalize}(X)$:** Given any sparse (CSR/CSC/COO) or 2D dense input $X$ of shape $(N, G)$:
  1. Every input value must be a finite integer $\ge 0$ (`SSCM_ENEG` / `NonCountInputError` if $< 0$; `SSCM_ENONINT` / `NonCountInputError` if fractional, `NaN`, or `±Inf`).
  2. COO entries are grouped into CSR rows without merging. Each original value is checked before addition. Duplicate coordinates `(r, c)` are summed in a wider integer type; if any merged coordinate exceeds $2^{32}-1$, encoding fails cleanly with `SSCM_EOVERFLOW` (`OverflowError`).
  3. Explicit zero entries ($v = 0$) are stripped, yielding a unique canonical sparse count matrix $X_{\text{can}} \in \{0, \dots, 2^{32}-1\}^{N \times G}$.
  4. If a single physical tile's compressed bit length reaches $\ge 2^{32}$ bits (exceeding the 32-bit header width ceiling `wl[s] <= 32`), encoding fails cleanly with `SSCM_EOVERFLOW` rather than truncating bit lengths.
- **Output-Representation Contract:**
  - *Default raw dtype & allowed view dtypes:* New matrices from dense (including `float16`), sparse, tuple, and chunked inputs always normalize raw counts to `uint32` on construction and after writing and reopening, independent of source dtype or chunk order. View dtypes on `SSCMMatrix` and `DeviceSSCMMatrix` (`dtype=` and `.astype(...)`) are restricted strictly to `{uint32, bool, float32, float64}` (`uint32` on raw count views only; `bool` on views without additive offsets; `float32` and `float64` on any view; unsupported narrow/signed integer or `float16` view dtypes raise `TypeError`). Every `.astype(np.float32)` step obeys written execution order across materialization, predicates, reductions, and matrix products. The Python integration tests in `tests/test_verification_contracts.py` check this boundary separately from the C encoder.
  - *Lossless Exact-Count Outputs:* Raw `uint32` dense/CSR/CSC materialization, `float64` views, `sscm_c_api_v1.decode_row_f64` cursor streaming, and Store-to-Store subset/concatenation transcoders (`transcode_rows`, `shuffle_copy`) recover $X_{\text{can}}$ **bit-for-bit across the entire $[0, 2^{32}-1]$ range**.
  - *Padded `TokenBatch` Outputs (`pack_csr_tokens` / `read_tokens`):* Token values use IEEE-754 `float32` (`src/sscm/_core/ops_convert.h:1359`, `src/sscm/cuda/_device_matrix.py:854`). Coordinates and lengths `lengths[b] = min(row_nnz, width)` are exact; evaluated values are rounded to `float32` (`round-to-nearest-even`, so raw integer counts $\le 2^{24} = 16{,}777{,}216$ are exact and counts in $(2^{24}, 2^{32}-1]$ round to `float32`); when `row_nnz > width`, `rank_top=True` selects the top `width` entries ordered strictly by `(val_f32 desc, col_id asc)` with non-`NaN` ahead of `NaN` (`rank_top=False` retains the first `width` ascending column IDs); and trailing slots `[lengths[b], width)` are padded with `(id = -1, val = 0.0f)`.

#### Property 2: Random-Access Correctness
$$\operatorname{Lookup}(S, i, j) = \operatorname{Decode}(S)_{i, j} \qquad \forall\, (i, j) \in [0, N) \times [0, G)$$
- Pointwise indexing (`X[i, j]`), sub-chunk position seeking (`sscm_{bitmap,sef64,absef64}_seek_many`, `sscm_sef64_get`, `sscm_sef64_subchunk`), random-access value lookup (`sscm_value_at_vh`), `SSCMAUX\x01` `LFOR-64`/`PFOR-64`/`SOS` random access, `SSCMSV01` DAC scale-vector lookup (`sscm_svec_get_raw`, `sscm_svec_get_block64`), and multi-row tile extraction (`sscm_tr_get_row` with and without L1 bucket caching) agree identically with full sequential decoding across structural zeros, `src_of_stored` column permutations, `row_order` row permutations, 64-element checkpoint boundaries, and final partial multi-row tiles (`N mod tile_height != 0`).

#### Property 3: View & Layout-Transcode Correctness
$$\operatorname{Decode}(\operatorname{View}(S, R, C, \phi)) = \Phi(\operatorname{Decode}(S))[R, C]$$
- For any ordered row selection $R$ and column selection $C$ (slices, negative indices, empty arrays, boolean masks, arbitrary permutations, and duplicate indices with `has_dup_cols == 1`), transpose `.T`, and lazy pipeline $\phi$:
  - Materializing or streaming the view yields the exact Cartesian submatrix $\Phi(\operatorname{Decode}(S))[R, C]$ preserving order, duplicates, and canonical `+0.0` structural zeros.
  - **Multi-Row Tile Transcode Equivalence (including GPU Upload):** For any store $S$ with `tile_height in {2, 4, 8, 16, 32, 64}`, `Store.compact_subset(S, tile_height=1)` (used by `DeviceStore` in `_device_matrix.py:904-905`) satisfies $\operatorname{Decode}(\operatorname{Transcode}_{B \to 1}(S)) = \operatorname{Decode}(S)$ bit-for-bit.

#### Property 4: Compressed Computation & Numerical Accuracy Correctness
$$\operatorname{Op}_{\mathrm{SSCM}}(S, D) \approx_{\mathcal{C}} \operatorname{Op}_{\mathrm{ref}}(\operatorname{Decode}(S), D)$$
Every operation executed directly on the compressed representation agrees with an independent uncompressed reference under an explicit per-operation contract $\mathcal{C}$:
1. **Exact Integer & Order-Independent Kernels (`0-ULP` / Bit-Exact):** `reduce_u64`, `scan_raw`, `scan_store_subset`, `reduce` (`row_nnz`, `col_nnz`, and structural-zero-aware `row_min`, `row_max`, `col_min`, `col_max` under positive, zero, negative, and `NaN` scales), `row_topn`, `pack_csr_tokens`, `pack_grid_rows`, and `shuffle_copy`.
   - *Raw & explicit-integer count sums:* A native `uint64` partial is exact when the number of contributing entries times the maximum count fits in 64 bits. A single row has at most $2^{31}-1$ columns. For a potentially larger column or row reduction, the host limits rows/cols per pass to $\lfloor (2^{64}-1)/\max(X)\rfloor$ and combines partials as Python integers. Matrix totals use the same range test before combining row sums. Default raw `.sum()` returns `uint64` (raising `OverflowError` above $2^{64}-1$), and any explicit integer `dtype=` passed to `.sum(dtype=...)` (e.g., `int64`, `int32`, `uint32`, `uint64`) validates every scalar or axis result against `[iinfo(dtype).min, iinfo(dtype).max]` and raises `OverflowError` rather than wrapping two's-complement integers. A floating output rounds the total without prior integer wrap. Device integer reductions delegate to the checked host reduction whenever transformed, signed-bounded, or `_raw_sum_bound(axis) > min(2^53, iinfo(dtype).max)`.
2. **Layer-1 `count -> float` Tiers & Elementary Functions (`val_eval.h`, `vmath.h`):**
   - *Python operation order:* Check scalar, row and column scales, division by tiny divisors, square roots and powers against eager binary64 operations before comparing evaluation tiers. `tests/test_transforms.py` and `tests/test_verification_contracts.py` include genuine overflow, finite results, subnormals, rounding at comparison thresholds, and repeated scales. These integration and property tests cover the Python optimizer, which is outside the C proofs.
   - *Cross-Tier & Cross-CPU-ISA Parity:* `SSCM_EVAL_RAW`, `SSCM_EVAL_LUT` (64-entry row LUT), hybrid `< 64` LUT + `>= 64` SIMD outlier splitter, and `SSCM_EVAL_INLINE` agree to **0 ULP** across `Scalar C11`, `AVX2`, `AVX-512`, `NEON`, and `SVE` (compiled with `-ffp-contract=off`), canonicalizing `-0.0` on structural zeros to `+0.0` and preserving `NaN`/`±Inf` semantics.
   - *Independent Mathematical Accuracy (vs. 100-digit / 128-bit MPFR Reference, versioned in [`verify/numerical_contract.json`](./verify/numerical_contract.json)):* Verified independently of backend parity, explicitly distinguishing **fractional ULP** ($|\hat{y} - f(x)| / \operatorname{ulp}(\operatorname{RN}(f(x)))$, where $< 1.50$ implies $\le 1$ IEEE-754 lattice step whenever $f(x)$ lies near a midpoint), **integer ULP** ($|\operatorname{bits}(\hat{y}) - \operatorname{bits}(\operatorname{RN}(f(x)))|$), scalar C helpers, and public `SSCMMatrix` paths:
     - `float64` (both `vmath_scalar_*_f64` helpers and public `SSCMMatrix` views): `log1p` ($z \ge 0$) $\le 1.10\text{ frac ULP}$ ($\le 1\text{ int ULP}$); `log1p` ($-1 < z < 0$) $\le 1.15\text{ frac ULP}$ ($\le 1\text{ int ULP}$); `expm1` $\le 1.10\text{ frac ULP}$ ($\le 1\text{ int ULP}$); `pow` ($|p \log_2 x| \le 64$) $\le 1.50\text{ frac ULP}$, full finite domain $\le 2.00\text{ frac ULP}$ ($\le 2\text{ int ULP}$); `asinh` $\le 2.00\text{ frac ULP}$ ($\le 2\text{ int ULP}$); fused `scale_log1p_u32_f64` $\le 1.50\text{ frac ULP}$ ($\le 2\text{ int ULP}$); `sqrt`, `clip`, `gt`, `abs`, `sign`, `floor`, `ceil`, `rint`, `trunc` **`0 ULP`** (IEEE-754 exact).
     - `float32`: Exhaustively verified across all $2^{32}$ binary32 bit patterns: C helpers `vmath_scalar_log1p_f32` ($< 1.50\text{ frac ULP}$, observed `1.4125`, $\le 1\text{ int ULP}$), `vmath_scalar_expm1_f32` ($< 1.50\text{ frac ULP}$, observed `1.2331`, $\le 1\text{ int ULP}$), `vmath_scalar_asinh_f32` ($< 2.00\text{ frac ULP}$, observed `1.7400`, $\le 2\text{ int ULP}$); public `SSCMMatrix(..., dtype=np.float32)` `arcsinh` (`f64 -> f32` rounding) $< 1.50\text{ frac ULP}$ (observed `~0.50`); fused `vmath_scale_log1p_u32_f32` $< 1.50\text{ frac ULP}$ ($\le 1\text{ int ULP}$).
3. **Compressed Linear Algebra & Moment Reductions (`SpMM`, `rSpMM`, `SpGEMM`, `gram_csr`, `reduce` `sum`/`sumsq`, `group_reduce`, `mean_var`, `pca`):**
   - *Proved Exact Fixed-Point Lattice (`0-ULP` Associative Equality):* On inputs drawn from a common fixed-point lattice $k \cdot 2^{-p}$ where every intermediate cast, product, and partial sum's odd integer numerator is proved strictly $< 2^{24}$ (`float32`) or $< 2^{53}$ (`float32` & `float64`) (derived rigorously in §5.3), floating-point arithmetic incurs **zero rounding** and is strictly associative, so all internal traversal orders (`tile_height=1` vs. `tile_height>1`, 1-panel vs. multi-panel `rSpMM` tape, array SPA vs. hash SPA in `SpGEMM`, slot vs. group-major `group_reduce`, CPU vs. GPU `Warp32`/`Wave64`) must equal `dense_oracle` to **`0 ULP`**.
   - *Factored offsets:* The Python regressions in `tests/test_transforms.py` exercise scalar, row and column scaling of reciprocal powers of two in group and low-rank offsets (including mixed-magnitude vectors and genuine IEEE-754 underflow). They require exact finite results when `frexp`/`ldexp` exponent rebalancing succeeds and an explicit `OverflowError` if rebalancing still loses range.
   - *Scale order & single-accumulator fallback near IEEE-754 limits:* Guarded normal-band scale factoring (`[2^-450, 2^+450]` in `float64`, `[2^-40, 2^+40]` in `float32`, proved overflow/underflow/NaN-free in `harness_scaled_matmul_range`) pre-scales `c_post` into `W_st` or separates `count == 1` (`acc1`) from `count >= 2` (`Y`) **only** when both `W_st` and `w1` lie strictly inside the safe normal exponent band; any out-of-band operand or row scale automatically falls back to single-accumulator per-entry evaluation in natural column order so `count == 1` and `count >= 2` terms never regroup into a spurious intermediate `±Inf`.
   - *General IEEE-754 Dot-Product / Matrix-Multiply Error Bound:* Assuming all intermediate products and partial sums remain finite normal IEEE-754 numbers (no overflow or subnormal underflow) and $(k + s) u < 1$, where $k = \max(\text{nnz}_{\text{axis}}, 1)$ is the number of contributing nonzeros and $s = \mathbb{I}[\text{has } r_{\text{post}}] + \mathbb{I}[\text{has } c_{\text{post}}] \in \{0, 1, 2\}$ counts active post-core scale stages (e.g., `W_st` pre-scaling and row/epilogue post-scaling), each core inner product $\hat{y}_{\text{core}}$ satisfies Higham's condition-scaled forward bound:
     $$|\hat{y}_{\text{core}} - y_{\text{core}}| \le \gamma_{k + s} \sum_{t=1}^k |\hat{a}_t|\,|b_t| + (1 + \gamma_{k + s}) \sum_{t=1}^k |\hat{a}_t - a_t|\,|b_t|, \qquad \gamma_m = \frac{m u}{1 - m u}$$
     with $u = 2^{-24}$ (`float32`) or $2^{-53}$ (`float64`). When a structured additive `Offset` ($Y = Y_{\text{core}} + O$) is present (including when large core and offset terms cancel), the combined output $\hat{y} = \operatorname{fl}(\hat{y}_{\text{core}} + \hat{y}_{\text{off}})$ satisfies:
     $$|\hat{y} - (y_{\text{core}} + y_{\text{off}})| \le (1 + u)\,|\hat{y}_{\text{core}} - y_{\text{core}}| + (1 + u)\,|\hat{y}_{\text{off}} - y_{\text{off}}| + u\,\bigl(|y_{\text{core}}| + |y_{\text{off}}|\bigr)$$
   - *Offset Sum, Variance & PCA Cancellation Contract (`sum` / `mean` / `mean_var` / `var` / `linalg.pca`):* Across near-constant high raw counts ($\sim 10^9$ up to `UINT32_MAX`), cancelling Layer-1 vs. Layer-2 scales/shifts (e.g., `X * c - c` at $2^{52}$ and `(X + 10^9) - 10^9`), odd column widths, `vstack` partitions, `CompositeOffset` views, axes `0`, `1`, and `None` (including `.T`), and `correction in {0, 1}`, `SSCMMatrix` and `DeviceSSCMMatrix` refine ill-conditioned slices in bounded `8 MiB` chunks via 106-bit Knuth `two_sum` + `math.fsum` to match an exact `float128` / MPFR reference to relative error `< 1e-10`; `linalg.pca` preserves translation invariance, singular-value/eigenvalue/score-variance consistency, and subspace equivalence under repeated eigenvalues.

#### Invariant 5: Validator Soundness, Memory Safety & OOM Determinism
- Parsing and operating on arbitrary untrusted bytes never triggers C11 Undefined Behavior or reads/writes past `+ SSCM_PAD` (`64` bytes, `format.h:43`).
- **Complete Validator Contract:** If `sscm_open_and_validate_store(..., verify_checksum=1)` (`validate.c:362`) and `sscm_validate_grid_rows(...)` (`validate.c:625`, `Store.validate()`) return `SSCM_OK`, then:
  1. Every grid-row record satisfies exact bit-length framing, zeroed trailing padding bits, monotonic in-range coordinates (`< valid_b` on tail multi-row tiles), valid position/value checkpoints, `decoded_nnz == grid_row_nnz[gr]`, and `decoded_sum == grid_row_sum[gr]`.
  2. **Per-Column Count Consistency (`col_nnz_exact`):** Whenever `SSCM_FLAG_COL_NNZ_EXACT` is set, every stored column `0 <= sid < n_cols` (prior to `src_of_stored` permutation or view slicing) satisfies `decoded_col_nnz[sid] == col_nnz_st[sid]` (`validate.c:663-668`), guaranteeing downstream `tocsc` (`ops_convert.h:1499`) and `axis_nnz(0)` consistency.
  3. No subsequent read or in-memory compute operation on any CPU ISA or GPU backend may report `R.corrupt` or `cache.corrupt`.
- Every allocation failure returns `SSCM_ENOMEM` with zero memory leaks, unfreed mutexes, or double-frees.

#### Invariant 6: Historical `v1.0` Wire-Format Durability
- Future code changes cannot silently alter headerless deterministic parameters (such as `sscm_sef_l` tie-breaking in `bitio.h:93`) or `SSCMAUX\x01` section framing (Sections `0..6`) in a way that passes round-trip tests while breaking previously written `v1.0` files.

---

### 1.2 Why Direct-C Verification + Inductive Block Proofs (Instead of Full-Engine Lean/HOL)

- **Preventing Specification Drift:** Re-writing ~31,200 lines of C11/SIMD/CUDA in Lean/Coq creates a parallel codebase that drifts from production C (e.g., `tests/test_structural_invariants.py:86-95`, where a Python test helper re-implementing `sscm_put_sef64` approximates `l` via `(Z // k).bit_length() - 1`, diverging by 1 bit from `sscm_sef_l` in `bitio.h:93-112`).
- **Direct-C Bounded & Checkpoint-Boundary Verification (`0.1` Scope):** Standard `CBMC` loop unwinding verifies bounded matrix/tile sizes, while periodic 64-element checkpoints carry state across blocks (cumulative ranks, bit offsets, overflow counts, variable checkpoint widths, cross-block ordering). For `0.1`, **§5.2 adds symbolic checkpoint-state & multi-block boundary proofs in `CBMC`** (`b >= 2`, `m = 129..193`, multi-bit `l`, and full `q_base in [0 .. max_hq]` directly against unmodified production C headers), complementing bounded real-byte proofs and production-scale differential testing; completing a mechanized arbitrary-length induction proof across every codec and tail length is tracked for post-`0.1` releases.

### 1.3 Per-Operation Release Contract & Proof-Scope Classification

Every public operation's machine-readable specification, numerical bound, and evidence class is versioned in [`verify/numerical_contract.json`](./verify/numerical_contract.json) and enforced in CI (`tests/test_verification_contracts.py` + `verify/diff_pbt/vmath_mpfr_accuracy.c`). Evidence labels are kept strictly distinct so `0.1` verification scope is stated without overclaiming:
- **`[CHK-CBMC]` Symbolic Checkpoint-State & Format-Bound C Proofs:** Symbolic format-parameter arithmetic (`sscm_sef_l`, `sscm_tile_bits_fit_wl` up to $U \le 2^{31}-1$) and multi-block ($b \ge 2$) checkpoint-boundary random-access/subchunk proofs over bounded suffix windows and multi-bit low fields ($l \in \{0, 1, 2..4\}$). *(Does not yet constitute a complete arbitrary-length proof for all block counts $B$ and widths $l \le 30$; longer checkpoint regimes are exercised by `[DIFF-INT]`.)*
- **`[BND-CBMC]` Bounded Symbolic C Model Checking:** Exhaustive symbolic verification over bounded matrix/tile dimensions (`N <= 5, G <= 6`, 2-block tails `m <= 67`, and `m = 129` witnesses) with `--unwinding-assertions` and harness-scoped `__CPROVER_cover` ID verification. Downstream compute harnesses in `proof_inmem_linalg.c` and `proof_inmem_reduce.c` pair bounded real-byte integration harnesses with conditional `SSCM_VERIFY_ORACLE_TILE` producer-contract harnesses.
- **`[ALIVE2]` LLVM-IR Translation Validation:** Bit-exact SIMD / GPU-lane refinement against Scalar C11 (`-O3 -ffp-contract=off`) over independent symbolic vector lanes and arbitrary output lane selection.
- **`[MPFR]` Independent High-Precision C Helper Audit:** 128-bit MPFR (`binary64`) & exhaustive $2^{32}$ `binary32` verification of C `vmath` elementary helpers against [`verify/numerical_contract.json`](./verify/numerical_contract.json). *(Covers C scalar math helpers; Python pipeline operation ordering, view dtype promotion, and grouped/offset moment stability are verified separately under `[DIFF-INT]`.)*
- **`[DIFF-INT]` Production-Threshold Differential & Multi-Backend Integration:** Native ASan/UBSan/TSan/OOM multi-ISA + `Warp32`/`Wave64` differential testing, COO/HDF5/Zarr/backed I/O boundary checks, grouped/offset 106-bit cancellation suites, and Python optimizer property tests. *(Important distinction: `Warp32`/`Wave64` executes `kernels.cu` warp control-flow and host `libm` on CPU via `tests/emu.h`, and `tv_gpu_lane_units.cpp` verifies single-lane LLVM IR helpers; neither executes NVIDIA `libdevice` / AMD `ocml` device math libraries or physical GPU hardware memory hierarchies, which remain a dedicated CUDA/ROCm hardware-runner obligation under §7.3.)*

| Public Operation | Reference Expression | Postcondition (**Release Blocker** on Exact Items) | Verified Scope & Remaining Assumptions |
|---|---|---|---|
| Raw count ingestion (`Store`, `SSCMMatrix`, `sscm.write`) | $\operatorname{Canonicalize}(X) \in \{0..2^{32}-1\}^{N \times G}$ | **Bit-exact** `uint32` counts or deterministic `NonCountInputError` / `OverflowError` | `[BND-CBMC]` C scan/dedup/codecs + `[CHK-CBMC]` `wl[s] <= 32` guard + `[DIFF-INT]` Python COO/disk/chunk canonicalization |
| Point & seek random access (`X[i, j]`, `seek_many`, `svec_get`) | $\operatorname{Decode}(S)_{i, j}$ | **Bit-exact** match across multi-block checkpoints ($b \ge 2$) & partial tail tiles | `[CHK-CBMC]` symbolic checkpoint-boundary RA ($l \in 0..4$) + `[BND-CBMC]` bridge + `[DIFF-INT]` production lengths |
| Views, slicing, `.T` & `compact_subset` | $\Phi(\operatorname{Decode}(S))[R, C]$ | **Bit-exact** shape, empty axes, duplicate multiplicity, sorted CSR/CSC indices, `B -> 1` upload | `[BND-CBMC]` non-involutive 3-cycle real-byte E2E & view suites + `[DIFF-INT]` memory/backed/HDF5/Zarr/partition views |
| Tokenization (`pack_tokens`, `read_tokens`) | Ordered eval $\to$ `f32`; `first` = smallest $k$ logical `col_id`s; `top_values` = `(val desc, col asc)` | **Bit-exact** `col_ids`, `lengths`, `(-1, 0.0f)` pad, & `float32` values across CPU/`Warp32`/`Wave64` | `[BND-CBMC]` CPU packer + `[DIFF-INT]` `is_monotone_cols` guard & GPU Batcher sorter on `Warp32`/`Wave64` |
| Raw integer reductions (`sum`, `axis_nnz`, count `min`/`max`) | Exact integer reduction over $\mathbb{Z}$ | **Bit-exact** integer or `OverflowError` on `dtype=` / `out=` overflow (GPU delegates to host $> 2^{53}$) | `[BND-CBMC]` `reduce_u64`/`reduce` + `[DIFF-INT]` 64-bit, `out=`, & $2^{53}$ row/col/global windowing |
| Layer-1 transforms ($\phi_{\text{core}}, r_{\text{post}}, c_{\text{post}}$) | Ordered binary64 `((phi_core(x) * r_post) * c_post)` $\to$ `vt` | `0-ULP` across CPU ISAs & 4 tiers; transcendentals $\le$ `numerical_contract.json` ULP limits; exact `bool` masks | `[BND-CBMC]` memoized unconstrained UF + `[ALIVE2]` SIMD `vmath` + `[MPFR]` C helpers + `[DIFF-INT]` Python order & promotion |
| Matrix products (`@`, `rmatmul`, `spgemm`, `gram_matrix`) | Uncompressed product over $\operatorname{Decode}(X)$ | `0-ULP` on $\mathbb{Z}\cdot 2^{-6}$ lattice; general floats $\le \gamma_{k+s}$ core + offset bound; logical-col out-of-band fallback | `[BND-CBMC]` conditional tile-oracle lattice & `[2^-450, 2^450]` guard + `[ALIVE2]` `SpMM` + `[DIFF-INT]` permuted/cliff views |
| Centered & grouped moments & `linalg.pca` | Two-pass Sterbenz-centered `float128` moments & SVD of $(X - \mu)$ | `mean_var` / `var` / `group_mean_var` rel err $< 10^{-10}$; `pca` translation-invariant & score-consistent | `[DIFF-INT]` 133-bit `mpmath` Layer-2 & grouped-stats suite + high-count ($10^9$..`UINT32_MAX`), odd-width, & `CompositeOffset` regressions |

---

## 2. Codebase Audit, Baseline Fixes & Refactor Staging Policy

### 2.1 Architectural Strengths Already Present in `sscm`

1. **Zero `<Python.h>` Coupling in `24,019` LOC of Core C11 & Clean Domain Boundary:** `validate.c` (`686` LOC), `encode.c` (`2,498` LOC), and `ops_impl.h` + its headers (`format.h`, `port.h`, `bitio.h`, `pool.h`, `xxhash64.h`, `decode.h`, `aux_codec.h`, `svec.h`, `vmath.h`, `val_eval.h`, `ops_reduce.h`, `ops_spmm.h`, `ops_spmm_tmpl.h`, `ops_convert.h`, `ops_row_tiles.h`, `ops_cursor.h`) compile as standalone C11 without `<Python.h>` and contain zero domain stats/spatial kernels (`wilcoxon` and `morans_i` live in the standalone `../sscm-methods` repository consuming `src/sscm/_core/c_api.h`). Only `module.c` (`5,112` LOC) touches Python.
2. **Hardware Intrinsics Strictly Isolated to ~14 Stateless Leaf Functions:** Zero architecture `#ifdef`s exist in `ops_*.h`, `val_eval.h`, `encode.c`, `validate.c`, `aux_codec.h`, `svec.h`, `bitio.h`, or `methods_ext.c`. All CPU SIMD intrinsics are isolated in `port.h:46-99`, `decode.h` (`sscm_emit_iota_u32` `L77`, `sscm_ef_unpack_low` `L283`, `sscm_sef_high_scan` `L373`, `sscm_bitmap_ids` `L1025`, `sscm_planes_to_u32` `L1515`, `sscm_vchunk_gt1` `L1786`), and `vmath.h:470-1676`.
3. **Single Concurrency Funnel:** 100% of C multithreading across `sscm` and `sscm-methods` flows through `sscm_parallel_for` in `pool.h:222`.

### 2.2 Baseline Fixes Already Applied vs. Staged Verification Seams

To preserve a clean, trustworthy baseline (and avoid entangling invasive production changes with baseline proof construction), code modifications are strictly separated into **three tiers**:

#### Tier 0 — Baseline Bug Fixes (Already Applied & Regression-Tested)
1. **Per-Column `col_nnz_exact` Deep Validation (`validate.c:338-347, 540-683`):** Added `uint64` overflow-checked `col_nnz_st[g] <= N` header checks and full per-stored-column count verification inside `sscm_validate_grid_rows` whenever `col_nnz_exact != 0`.
2. **High-Count `mean_var` / `var` Cancellation Fix (`_matrix_stats.py:573-768`, `_device_matrix.py:1877-2085`):** Added ill-conditioned variance detection (`z_ss_raw <= 1e-3 * z_s2` or `part_ss <= 1e-3 * scale_s2`) with chunked two-pass centered refinement across CPU, `Warp32`, and `Wave64` (`axis=0, 1, None`, single & multi-partition, with and without offsets) at zero runtime cost on normal sparse matrices.
3. **Latent Variant Guard & Palette Re-Encode Fixes (`aux_codec.h`, `ops_spmm.h`, `svec.h`):** Unified `sscm_sort_u64_asc`'s `n <= 64` insertion-sort comparator (`(a[j-1] >> 32) > (v >> 32)`) with its `n > 64` upper-32-bit radix sort, changed `sscm_hash_spa_grow`'s `nc < 2048u` check to `nc <= hs->cap || nc < 2u` (caught by `CBMC` `proof_inmem_linalg.c`), and fixed `sscm_svec_reencode_or_f64_from_codes_ex` array-mode out-of-range fallback from literal `0u` to `remap[0u]` (`svec.h:1714`, caught by `CBMC` `proof_aux_and_svec.c`).

#### Tier 1 — Minimal Compile-Time-Only `#ifdef` Hooks (`0` Bytes Changed in Default Builds)
Introduced **only** as needed in Phase 3 & Phase 7 so `CBMC` and ARM64 Scalar builds can compile unmodified production headers:
1. **`SSCM_FORCE_SCALAR` (`port.h`, `decode.h`, `vmath.h`):** Forces `VMATH_FORCE_SCALAR = 1`, `SSCM_ARM64_NEON = 0`, and disables BMI2/AVX2/AVX-512/SVE `#if` blocks so ARM64/Apple Silicon hosts compile true Scalar C11 rather than NEON.
2. **`SSCM_VERIFY_SEQ` (`pool.h:222`) & `<Python.h>`-Free Inner Helpers:** Under `#ifdef SSCM_VERIFY_SEQ`, runs `sscm_parallel_for` sequentially on a single local `sscm_arena` without `pthread` primitives; hoists pure-C11 bodies of `capi_decode_row_f64` (`module.c:2203`) and `sscm_pack_grid_rows` (`module.c:4821`) into `<Python.h>`-free headers (`ops_cursor.h`, `ops_convert.h`), while `../sscm-methods` isolates its pure-C11 kernels in `methods_core.h`.
3. **Named Variant Entrypoints & `#ifndef` Threshold Overrides (Phase 3 / Phase 7 `CBMC` Only):** Exposes named sub-functions for hybrid sorts/`SOS`/`svec` variants and guards size/RAM thresholds (`SSCM_BM_CP_MIN_U`, `SSCM_HIST_SLOT_MAX_BYTES`, `SSCM_REDUCE_SLOT_MAX_BYTES`, `SSCM_RMM_PANEL_MAX_COLS`, `SSCM_SPA_ARRAY_MAX_K`, `SSCM_HASH_SPA_INIT_CAP`, `SSCM_GR_FORCE_BY_GROUP`, `SSCM_TOK_STK_CAP`) with `#ifndef` defaults identical to production. *(Phase 2 differential testing always compiles with default production thresholds.)*

#### Tier 2 — Deferred Production & Emulator Upgrades (Evaluated Independently in Phase 7 *After* Baseline Proofs Exist)
None of the following changes are prerequisites for Phases 1–6; each is evaluated as a standalone, gated experiment against the completed verification suite:
1. **Moving `compute_widths` (`_plan.py:108`) into C (`encode.c`):** Deferred. In Phase 3, `CBMC` proves the width upper-bound formula directly in a C harness cross-checked against `_plan.py:compute_widths` on 10,000 test vectors (see §5.1.4). Moving the production function to C is optional cleanup later.
2. **Replacing GPU `libm` with `vmath_scalar` + `--fmad=false` (`kernels.cu`, `_backend.py`):** Deferred until physical CUDA/ROCm benchmarks quantify any throughput cost of `--fmad=false` and custom scalar transcendentals. Phase 2 verifies GPU transcendentals against the independent MPFR ULP contract (§1.1 Property 4) without altering `kernels.cu`.
3. **Persistent Barrier Worker Pool in `tests/emu.h`:** Deferred until baseline `Warp32`/`Wave64` differential tests are frozen and profiling demonstrates `std::thread` creation bottlenecks fuzzing throughput.
4. **Upgrading Opt-In `validate=True` for Out-of-Core Streaming Writes:**
   - Keep **exact coordinate-by-coordinate / CSR comparison** whenever input and output are accessible in memory.
   - For out-of-core multi-chunk streaming writes (`.sscm`, `.h5ad`, `.zarr` in `_unified_io.py:1886` / `_writer.py:621`), verify the flushed file **from disk** prior to `_atomic_replace_path` using `xxHash64` + `sscm_validate_grid_rows` + a **randomized Schwartz-Zippel bivariate polynomial fingerprint over Mersenne prime field $\mathbb{F}_p$ ($p = 2^{61}-1$)**:
     $$P(x, y) = \sum_{(r, c, v)} (v \bmod p)\, x^{r+1} y^{c+1} \bmod p$$
     Drawing two fresh independent evaluation points $(x_1, y_1), (x_2, y_2) \in \mathbb{F}_p^2$ per `validate=True` invocation from `os.urandom(32)` preserves linearity over unsorted/duplicate CSR inputs ($v_1 x^{r+1} y^{c+1} + v_2 x^{r+1} y^{c+1} \equiv (v_1 + v_2) x^{r+1} y^{c+1} \pmod p$, explicit zeros vanish) while guaranteeing by the **Schwartz-Zippel Lemma** that any distinct matrix $A' \neq A$ of dimensions $N, G$ collides with probability at most $\left(\frac{N + G + 2}{2^{61}-1}\right)^2$ (e.g., $< 2^{-80}$ even at $N + G = 2^{20}$).

---

## 3. Verification Directory Layout & Per-Architecture Runner Design

```text
verify/
├── Dockerfile                             # Pinned Ubuntu 24.04 + LLVM/Clang 19 + CBMC 6.x + Bitwuzla + Z3 + Alive2 + QEMU + MPFR
├── Makefile                               # Targets: verify-pr, verify-nightly, alive2-pilot, alive2, cbmc, canaries, diff
├── numerical_contract.json                # Single versioned ULP, gamma_{k+s} dot-product, variance & proof-scope table
├── run_canaries.py                        # Compiles with -DSSCM_CANARY_BUG_1..12 and asserts CBMC/Alive2/Corpus reject every bug
├── corpus_v1_0/
│   ├── generate_once.py                   # One-time generator (frozen after v1.0 commit; never regenerated in CI)
│   ├── manifest.json                      # SHA-256 digests + canonical CSR/dense/provenance digests for 24 v1.0 fixtures
│   └── *.sscm_pair                        # Frozen v1.0 (data, aux, svec) binary fixtures (~50 KB total)
├── common/
│   ├── isa_vtbl.h                         # Uniform C vtable wrapping all Store / View / In-Memory Op / Cursor entrypoints
│   ├── isa_backend_tu.c                   # Includes validate.c + encode.c + ops_impl.h -> exports `sscm_isa_<TAG>`
│   ├── gpu_emu_vtbl.cpp                   # Compiles kernels.cu + tests/emu.h (WARP=32 & WAVE=64) -> exports `sscm_gpu_<TAG>`
│   ├── dense_oracle.h                     # Independent, loop-explicit uncompressed reference oracle (canonicalize + all ops)
│   └── oom_inject.h                       # Deterministic fail-at-kth-allocation malloc/calloc/realloc interposer
├── alive2/
│   ├── intrinsic_models.ll                # Bit-exact LLVM IR models for opaque x86/ARM intrinsics (validated vs QEMU)
│   ├── tv_pilot_units.c                   # Phase-5 pilot: pdep64, sscm_bitmap_ids (with tail), and vmath_log1p_f64
│   ├── tv_decode_units.c                  # Full decode.h & port.h SIMD wrappers
│   ├── tv_vmath_units.c                   # Full vmath.h vector math & mask wrappers
│   ├── tv_spmm_units.c                    # Auto-vectorized ops_spmm_tmpl.h inner loops
│   ├── tv_gpu_lane_units.cpp              # Single-lane kernels.cu primitives vs Scalar C11
│   └── run_alive2.py                      # Cross-compiles .ll, links intrinsic models, logs tool versions/time/RSS/status
├── cbmc/
│   ├── cbmc_common.h                      # Nondet builders, SSCM_PAD redzones, proved fixed-point lattice, dense_oracle
│   ├── run_cbmc.py                        # Two-pass runner: Pass A (--unwinding-assertions) + Pass B (--cover cover)
│   ├── proof_bitio_and_sef_l.c            # Level 0a: Unbounded bit I/O, SSCM_PAD read safety, pdep/ctz!=0, sef_l, SWAR
│   ├── proof_sorts_and_variants.c         # Level 0b: All 3 core hybrid sorts + variant parity
│   ├── proof_pos_codecs.c                 # Level 1a: Bitmap-64, Present SEF-64, Absent SEF-64 (encode/decode/seek/corrupt)
│   ├── proof_vblock_and_widths.c          # Level 1b: 22-plane value blocks + representability-bounded wl[s] theorem
│   ├── proof_aux_and_svec.c               # Level 1c: LFOR-64, PFOR-64, SOS, SSCMAUX Sec 6 & col_nnz_exact, SSCMSV01 DAC
│   ├── proof_inductive_blocks.c           # Level 1d: 4-obligation inductive checkpoint-block transition proofs
│   ├── proof_scan_and_val_eval.c          # Level 1e: Optimistic CSR scan rollback & 4-tier val_eval.h 0-ULP equivalence
│   ├── proof_matrix_indexing.c            # Level 2a: 2D tile-grid permutations, tile_height->1 transcode, cursor & soundness
│   ├── proof_inmem_linalg.c               # Level 2b: SpMM, 4-engine rSpMM, sparse SpMM, array/hash-SPA SpGEMM & gram_csr
│   └── proof_inmem_reduce.c               # Level 2c: reduce, 4-engine group_reduce, row_topn, scanners & packers
└── diff_pbt/
    ├── vmath_mpfr_accuracy.c              # Independent MPFR (80+ bit) accuracy audit + exhaustive 2^32 float32 sweep
    ├── test_golden_corpus.cpp             # Verifies per-arch backends + Warp32/Wave64 against verify/corpus_v1_0/
    ├── test_oom_determinism.cpp           # Sweeps fail_at = 1..N across all encoders/validators/ops under ASan + LSan
    ├── fuzz_roundtrip_and_isa.cpp         # Production-threshold multi-ISA + all-20-GPU-kernel differential harness
    └── test_layer2_algebraic_soundness.py # CPU + Warp32/Wave64 Layer-2 offsets, high-count/offset mean_var & centered PCA
```

### 3.1 Per-Architecture Multi-ISA Executables & Cross-Runner Bridging

Because `x86_64` and `aarch64` object files have distinct machine ISAs, `Makefile` builds **two self-contained architecture binaries** from `isa_backend_tu.c` and `gpu_emu_vtbl.cpp`:

1. **`verify_x86_64` (native x86-64 CI or `qemu-x86_64 -cpu max`):** Links `sscm_isa_scalar`, `sscm_isa_avx2`, `sscm_isa_avx512`, `sscm_gpu_warp32`, and `sscm_gpu_wave64`.
2. **`verify_aarch64` (native ARM64 CI / Apple Silicon or `qemu-aarch64 -cpu max,sve{128,256,512}=on`):** Links `sscm_isa_scalar`, `sscm_isa_neon`, `sscm_isa_sve`, `sscm_gpu_warp32`, and `sscm_gpu_wave64`.
3. **Cross-Architecture Digest Comparison:** Both executables evaluate the shared serialized test corpus (`corpus_v1_0/` and deterministic seeded differential batches) and emit SHA-256 digests of every decoded array and exact-domain compute result. CI asserts `digests(verify_x86_64) == digests(verify_aarch64)`.

---

## 4. Pillar 1: `Alive2` SIMD Refinement Validation (`verify/alive2/`)

### 4.1 Scope, Guarantee & Explicit Boundaries of `Alive2`

`Alive2` (`alive-tv`) proves **LLVM IR refinement** (return values, memory writes, IEEE-754 `NaN`/`-0.0`/subnormals, and `poison`/`undef`/OOB freedom) between Clang-compiled Scalar C11 `.ll` (`-DSSCM_FORCE_SCALAR -ffp-contract=off`) and target SIMD `.ll` (`avx2`, `avx512`, `arm64-neon`) on bounded, loop-unrolled chunk wrappers.

**Explicit boundaries (covered by complementary pillars):**
1. *Handwritten intrinsic models (`intrinsic_models.ll`):* Opaque vendor intrinsics (`@llvm.x86.bmi.pdep.64`, `@llvm.x86.avx512.mask.compress.*`, `@llvm.aarch64.neon.vcnt.*`, `@llvm.aarch64.neon.uaddlv.*`) use pure LLVM IR bit-vector definitions that are **independently validated against hardware/QEMU instruction execution** on exhaustive/random bit-vector suites before running `alive-tv`.
2. *Backend machine-code lowering & interprocedural optimizations:* `Alive2` verifies intraprocedural LLVM IR prior to x86/ARM machine-code emission (`llc`) and cannot verify scalable-length `SVE` or multi-lane GPU warp shuffles (`sscm_shfl`); those obligations are discharged by `verify_x86_64` / `verify_aarch64` (`QEMU` + native hardware) and `Warp32`/`Wave64` + physical GPU `compute-sanitizer` (§7).

### 4.2 Mandatory Phase-5 Pilot Gate (`tv_pilot_units.c`)

Before implementing wrappers for all 14 SIMD units, execute and document a **3-unit pilot**:
1. **Integer Bit-Permute Primitive:** `pdep64` (`port.h:83-99`, Scalar vs. BMI2).
2. **Vector Loop + LUT + Tail Bounds:** `sscm_bitmap_ids` (`decode.h:1025-1151`, symbolic 128-bit bitmap and `max_m in 1..128`, verifying zero vector store overwrite past `ids + max_m` across AVX2, AVX-512, and NEON).
3. **IEEE-754 Vector Floating-Point Kernel:** `vmath_log1p_f64` (`vmath.h:1274`, 1 vector + scalar tail across unrestricted IEEE-754 doubles including `-0.0`, `-1.0`, `< -1.0`, subnormals, `±Inf`, `qNaN`/`sNaN`).

`run_alive2.py` records exact tool versions (`clang`, `alive-tv`, `z3`/`bitwuzla`), input shapes, solver wall-clock time, peak RSS, and strict exit-status accounting (**any timeout, unsupported IR instruction, or inconclusive query is treated as a hard failure, never skipped**).

### 4.3 Full `Alive2` Unit Inventory (Post-Pilot Expansion)

| Wrapper File | Production Function (`file:lines`) | Wrapper Configuration & Key Edge Cases Checked |
|---|---|---|
| `tv_decode_units.c` | `pdep64` (`port.h:83-99`), `popcount64` (`port.h:53-79`) | Full symbolic `(uint64_t val, uint64_t mask)` across portable C11 vs. BMI2 vs. ARM64 `vcnt_u8`. |
| `tv_decode_units.c` | `sscm_emit_iota_u32` (`decode.h:77-132`) | Symbolic `base` and `n in 0..35` (16-wide AVX-512 mask tail, 2x4 NEON + tail, 8-wide AVX2 + tail). |
| `tv_decode_units.c` | `sscm_ef_unpack_low` (`decode.h:283-371`) | Symbolic 64B padded buffer, `low_pos & 7 in 0..7`, `cnt in {0,1,4,7,8,9,15,16,17}`, `l in {0,1,3,7,8,9,15,16,17,28,31}`. |
| `tv_decode_units.c` | `sscm_sef_high_scan` (`decode.h:373-661`) | 1-word and 2-word scans over symbolic `buf`, `k`, unconstrained `Z <= 0x7FFFFFFFu`, `l in 0..30`, proving **both** `seq[0..k)` and `*bad_out` match on valid and corrupt inputs. |
| `tv_decode_units.c` | `sscm_bitmap_ids` (`decode.h:1025-1151`) | Symbolic 128-bit bitmap and `max_m in 1..128`, proving exact `ids[0..got)`, `got`, and zero OOB store past `ids + max_m`. |
| `tv_decode_units.c` | `sscm_planes_to_u32` (`decode.h:1515-1665`) | Symbolic bit-planes `R[0..k-1]`, `E1`, `E2` for `k in {0,1,2,5,8}`, `e in {1,15,16,17,32,64}`. |
| `tv_decode_units.c` | `sscm_vchunk_gt1` (`decode.h:1786-1858`) | Symbolic value chunk (`k = 3 < 5` AVX-512 masked vs. `k = 6 >= 5` transpose, `ovf_mode in {0,1}`). |
| `tv_vmath_units.c` | `vmath_{ge64_mask_u32,or_u32,u32_to_f64,f64_to_f32}` (`vmath.h:1179-1270`) | Symbolic chunks `n in {1..19}` across `0..UINT32_MAX` (including `0 -> +0.0`). |
| `tv_vmath_units.c` | `vmath_{log1p,expm1,asinh,pow,scale_log1p_u32,clip,gt,abs,sign,floor,ceil,rint,trunc,finish_vt}_f64` (`vmath.h:1274-1676`) | 1-vector + tail (`n = 9` AVX-512, `5` AVX2, `3` NEON) with unrestricted IEEE-754 `double` lanes (`0-ULP` vector == scalar parity). |
| `tv_spmm_units.c` | `ops_spmm_tmpl.h` inner FMA/mul-add loops | `-O3 -ffp-contract=off` (`K in {1, 4, 15, 16, 32}`), verifying no FP reassociation or tail OOB read. |
| `tv_gpu_lane_units.cpp` | `rd64`/`rd` (`kernels.cu:193`), `select32` (`L215`), `sef_l` (`L232`), `sef64_get_y_pre` (`L265`), `gpu_f64_to_u64_mod` (`L342`), `gpu_svec_get` (`L422`), `gpu_eval_entry` (`L592`) | Proves pure single-lane GPU device helpers in `kernels.cu` match Scalar C11 (`bitio.h`, `decode.h`, `svec.h`, `val_eval.h`). |

---

## 5. Pillar 2: `CBMC` Compositional & Inductive Proofs (`verify/cbmc/`)

Every `CBMC` harness is executed by `verify/cbmc/run_cbmc.py` in **two separate mandatory passes** (with strict failure on any solver timeout, unsupported operation, or inconclusive status):
1. **Pass A — Safety, Termination & Functional Assertions:**
   ```text
   cbmc --bitwuzla --bounds-check --pointer-check --memory-leak-check \
        --signed-overflow-check --undefined-shift-check --div-by-zero-check \
        --pointer-overflow-check --unwinding-assertions <harness>.c
   ```
2. **Pass B — Explicit Branch & Regime Reachability (`__CPROVER_cover`):**
   ```text
   cbmc --bitwuzla --cover cover <harness>.c
   ```
   *(Run separately from `--unwinding-assertions` per the CBMC coverage specification; `run_cbmc.py` requires the exact set of unique `[<fn>.coverage.<id>]: SATISFIED` goal IDs with zero duplicate IDs, zero `FAILED` goals, and rejects summary-only lines lacking individual goal IDs.)*

#### Compositional Producer-to-Consumer Assumption Discharge (`ORACLE_TILE_CONTRACT` & `CBMC_UF_MEMO_CAP`)
Downstream compute harnesses in `proof_inmem_linalg.c` and `proof_inmem_reduce.c` combine direct real-byte end-to-end integration harnesses with compositional `SSCM_VERIFY_ORACLE_TILE` harnesses (`cbmc_common.h`) and memoized uninterpreted functions (`cbmc_preinclude.h`):
- **Mechanical UF Non-Aliasing (`cbmc_preinclude.h`):** `CBMC_UF_MEMO_CAP = 6` memoizes transcendental UF evaluations per harness and enforces `__CPROVER_assert(slot < CBMC_UF_MEMO_CAP)` under Pass A so distinct transcendental calls can never silently alias.
- **Producer-to-Consumer Tile-Contract Discharge:** Every assumption made by `SSCM_VERIFY_ORACLE_TILE` on a validated `Store` is discharged by an upstream real-bitstream proof:
  1. *Header framing, `tile_end[s]` monotonicity, and `Ls <= sscm_lowmask(wl[s])` (`sscm_tile_bits_fit_wl`):* Discharged by `proof_vblock_and_widths.c` + `proof_matrix_indexing.c` (`sscm_open_and_validate_store` + `sscm_validate_grid_rows`).
  2. *Strictly ascending in-range tile coordinates `0 <= ids[0] < ... < ids[m-1] < U` (`< valid_b` on tail multi-row tiles) across all 3 position codecs and arbitrary checkpoint offsets `q_base in [0 .. max_hq]`:* Discharged by `proof_pos_codecs.c` + `proof_inductive_blocks.c` (including full-range `[0 .. max_hq]` incoming-checkpoint production `sscm_sef64_get` / `sscm_sef64_subchunk` proofs and `SSCM_CANARY_BUG_SEF_MAX_HQ`).
  3. *Non-zero 32-bit counts `1 <= vals[j] <= UINT32_MAX` and `sscm_vchunk_gt1` / `sscm_values_from_vh` parity:* Discharged by `proof_vblock_and_widths.c` + `proof_inductive_blocks.c`.
  4. *End-to-end real-byte bridge without `SSCM_VERIFY_ORACLE_TILE`:* Discharged on bounded multi-tile stores (`3`-cycle non-involutive `src_of_stored`) in `proof_matrix_indexing.c`, `proof_inmem_linalg.c` (`harness_e2e_real_bytes_spmm_rspmm`), and `proof_inmem_reduce.c` (`harness_e2e_real_bytes_reduce_and_tokens`).

---

### 5.1 Core Representation, Random-Access & View Proofs (Phase 3)

1. **`proof_bitio_and_sef_l.c` (Level 0a — Unbounded Bit Primitives & `sef_l` Optimality):**
   - `sscm_put_bits` $\leftrightarrow$ `sscm_get_bits` (`bitio.h:16-90`): Symbolic buffer with `+ SSCM_PAD` (`64B`, `format.h:43`) redzone, `pos & 7 in 0..7`, `n in 0..64`, symbolic prefix bits, and symbolic `uint64_t v`. Proves prefix preservation, exact read-back `v & sscm_lowmask(n)`, zeroed trailing bits, zero overread past `logical_len + 16`, and zero shift-by-64 UB.
   - `pdep64` & `ctz64` precondition (`port.h:46-99`): For all 64-bit `(val, mask)` and `need < popcount64(w)`, proves `pdep64(1ULL << need, w) != 0ULL` (`ctz64` at `decode.h:797` is never called on `0`).
   - `sscm_sef_l` discrete convexity (`bitio.h:93-123`): Over all unconstrained `0 < k < U <= 0x7FFFFFFFu`, proves `l_fast = sscm_sef_l(k, U)` lies in `0..31` and achieves the global minimum bit cost across all `l in 0..31` (and is the smallest minimizing `l`).
   - `sscm_swar_esc_mask` (`svec.h:40-46`): Exhaustive 64-bit SWAR escape-mask equivalence for `b in {1, 2, 4, 8}`.

2. **`proof_sorts_and_variants.c` (Level 0b — Hybrid Sorts & Multi-Variant Equivalences):**
   - Proves multiset permutation, key ordering, stability, and cross-tier equivalence on symbolic arrays ($n \in 0..7$) across:
     - `sscm_csr_sort_u64` (`ops_convert.h:79`: insertion $\equiv$ `merge2` $\equiv$ `radix_u16` $\equiv$ `radix_sz`, plus `uint16_t cnt[256]` bound for `n < 65535u`),
     - `sscm_sort_kv64` + `sscm_dedup_kv64` (`encode.c:91, 132`: insertion $\equiv$ radix, duplicate summation, and `> UINT32_MAX` `SSCM_EOVERFLOW`),
     - `sscm_sort_u64_asc` (`aux_codec.h:1376`: insertion $\equiv$ 4-pass upper-32-bit radix).
   *(Companion `wcx_sort` + `wcx_f64_order_key` is proved separately in `../sscm-methods/verify/cbmc/proof_methods_sorts_and_kernels.c`.)*

3. **`proof_pos_codecs.c` (Level 1a — `Bitmap-64`, `Present SEF-64`, `Absent SEF-64`):**
   - Proves exact bit accounting, `sscm_validate_pos_checkpoints == 1`, `sscm_tile` lossless round-trip, `sscm_sef64_get` / `sscm_sef64_subchunk` / `sscm_*_seek_many` random-access parity (including `a_start == a_end` 0-probe shortcut at `decode.h:1216, 1301`), and validator soundness + OOB-free clamping on unconstrained corrupt bitstreams across single-block and 2-block checkpoint-crossing regimes (`m in 64..67`).

4. **`proof_vblock_and_widths.c` (Level 1b — 22-Plane Value Blocks & Representability-Bounded `wl[s]` Theorem):**
   - **Value Block Round-Trip & Soundness (`encode.c:685-955` $\leftrightarrow$ `decode.h:1302-1858`, `validate.c:411-486`):** Proves `all_ones`, `k in 0..22` (`k_hdr == 7`), `np_u in 0..2` (`q2chk`), `ovf_mode in 0..1` (`ovf_chk`, `val_w in {0, 1..30, 32}`), `sscm_values`, `sscm_value_at_vh`, `sscm_vchunk_gt1`, and `sscm_validate_vblock` soundness (`vmax_base + 1 + ex <= 0xFFFFFFFFULL`) on unconstrained symbolic bytes.
   - **Representability-Bounded Header Bit-Width Theorem (`compute_widths`, `_plan.py:108-181` & `encode.c:1045`):**
     - *Explicit Precondition:* Let `max_bits_ub = pos_max + val_max` be the planner's worst-case tile bit upper bound for `(U, max_grid_row_nnz, max_value, max_grid_row_excess, sef_guard_pct, absef_guard_pct)` (`sef_guard_pct, absef_guard_pct in 1..10000`). Because `wl[s]` is capped at `32` (`_plan.py:180`), single-tile bit lengths are representable iff `max_bits_ub <= 0xFFFFFFFFULL` (and `< (1ULL << wl[s])` when `wl[s] < 32`).
     - *Two Proved Obligations:*
       1. Whenever `max_bits_ub <= 0xFFFFFFFFULL`, for every valid tile `(ids[0..m), vals[0..m))` satisfying the tile summary bounds, `m - 1 < (1ULL << wm[s])` (or `m == 1` when `wm[s] == 0`) and `P.pos_bits + P.vp.bits <= max_bits_ub` (so `SSCM_EOVERFLOW` at `encode.c:1045` is unreachable).
       2. Whenever an actual tile's bit length `P.Ls` exceeds `(1ULL << wl[s]) - 1` (or `0xFFFFFFFFULL` at `wl[s] == 32`, e.g., an unsplit oversized tile with $m \ge 2^{27}$ high-count entries), `encode.c:1045` deterministically rejects encoding with `SSCM_EOVERFLOW` rather than silently truncating `Ls`.
     - *(Cross-checked against `_plan.py:compute_widths` via a 10,000-vector pytest equivalence gate until optional Tier-2 C migration.)*

5. **`proof_aux_and_svec.c` (Level 1c — `SSCMAUX\x01` Sections `0..6` & `SSCMSV01` DAC):**
   - Proves `LFOR-64` (`aux_codec.h:25-260`), `PFOR-64` (`aux_codec.h:265-720`), `SOS` (`RAW_I32`, `SEF64`, `SEF64_DEAD_PACKED`, plus `narrow == wide` subset inversion at `aux_codec.h:1417`), `SSCMAUX\x01` 472B layout table + Section 6 `provenance` framing (`472 + sum(sec_len[0..6]) == aux.payload_bytes`, `reserved2 == {0,0}`, `sec_len[6] % 8 == 0`, `<= 65536`, canonical `0..7` trailing NULs at `validate.c:186-205`), `col_nnz_exact` overflow-safe header bounds (`validate.c:338-347`), and `SSCMSV01` (`CONST`, `FIXED`, `DAC2`, `DAC3`, single-pass == chunked `add_lo` patching at `svec.h:1297`, hash == array re-encoding).

6. **`proof_scan_and_val_eval.c` (Level 1e — Optimistic CSR Scan Rollback & `val_eval.h` 4-Tier Parity):**
   - `harness_dedup_uint32` checks the C merge step with two arbitrary 32-bit counts and a distinct following column. It asserts exact output or overflow against a 64-bit sum. Python COO grouping is checked separately against integer sums and disk round trips in `tests/test_verification_contracts.py`.
   - Proves `sscm_scan_csr_chunk` (`encode.c:210-445`) optimistic rollback zero-residue on unsorted/duplicate/zero/invalid rows across all 11 input dtypes, and proves **0-ULP equivalence** across all 4 `val_eval.h` evaluation tiers (`SSCM_EVAL_RAW`, 64-entry `SSCM_EVAL_LUT`, hybrid `< 64` + `>= 64` splitter, and `SSCM_EVAL_INLINE`).

7. **`proof_matrix_indexing.c` (Level 2a — 2D Views, `tile_height -> 1` Transcode, `c_api.h` Cursor & Complete Validator Soundness):**
   - Symbolic $N \in 0..5, G \in 0..6$, `grid_cols in 0..3`, `src_of_stored`, `row_order`, `tile_height in {1, 2, 4}` (with unaligned tail `N = 5`), and symbolic `(R, C)` view selections (including duplicates and empty axes).
   - Proves Properties 1–3 across `to_dense` (C & Fortran), `to_csr`, `to_csc`, `reduce_u64`, `transcode_rows` (**specifically proving `tile_height > 1 -> tile_height == 1` transcode equivalence for `DeviceStore` GPU upload!**), and `sscm_c_api_v1.decode_row_f64` (`out_vals == NULL` and `!= NULL`).
   - Proves **Invariant 5 (Complete Validator Soundness)**: on symbolic `(data_buf, aux_buf)`, `sscm_open_and_validate_store == SSCM_OK && sscm_validate_grid_rows == SSCM_OK` implies `decoded_col_nnz[sid] == col_nnz_st[sid]` (when `col_nnz_exact`), zero `R.corrupt` / `cache.corrupt` across all materializers (including `tocsc`!), and `dense == csr == csc == cursor`.

---

### 5.2 Multi-Block Checkpoint-Boundary Proofs & Inductive Design (`proof_inductive_blocks.c`, Phase 4)

Because state carries across 64-element block boundaries (cumulative bit offsets, cumulative item/absent/overflow ranks, variable checkpoint field widths, and cross-block strict ordering), checking `m <= 66` from bit `0` alone leaves `b >= 2` checkpoint lookup boundaries under-tested. In `0.1`, `proof_inductive_blocks.c` verifies symbolic checkpoint-index arithmetic up to format limits ($U \le 2^{31}-1$) together with bounded multi-block ($b \in \{1, 2\}$, $k \in \{129..193\}$) production encoder/decoder/seeker harnesses (`SEF-64` across $l \in \{0, 1, 2..4\}$ and full `q_base in [0 .. max_hq]`, `Bitmap-64`, `Absent-SEF-64`, `Q2`/`ovf_mode==1` value blocks, `LFOR-64`, `PFOR-64`, and `SSCMSV01`), structured around four block-boundary obligations (with general unbounded-length induction across all widths $l \le 30$ and arbitrary block counts $B$ reserved for post-`0.1` formalization):

1. **Initialization ($b = 0$):** Starting at bit offset `pos_0`, rank `0`, and `prev_id = -1`, state invariant $\mathcal{I}(0)$ holds.
2. **Inductive Preservation ($b \to b + 1$ from Symbolic State):** Initialize block $b$ ($0 \le b < B_{\max}$) from an **arbitrary symbolic checkpoint state satisfying $\mathcal{I}(b)$** (symbolic `bit_pos`, symbolic cumulative rank `64*b`, symbolic `prev_id < block_ids[0]`, and symbolic valid `l`/`pcw`/`ocw`). Prove that encoding and decoding one full 64-element block `block_ids[0..64)` recovers the exact 64 elements, preserves strict cross-block monotonicity (`prev_id < block_ids[0] < ... < block_ids[63] < U`), produces zero 32/64-bit arithmetic overflow, and establishes $\mathcal{I}(b + 1)$ matching the $(b+1)$-th written checkpoint value.
3. **Random-Access State Equivalence:** Prove that initializing a sub-chunk/element reader directly from checkpoint $b$ (`sscm_sef64_subchunk`, `sscm_bitmap_seek_many`, `sscm_absef64_seek_many`, `sscm_value_at_vh`, `sscm_rbo_pair`, `sscm_pfor64_get`, `sscm_svec_get_raw`) constructs the **exact same observable decoder state** as advancing sequentially through blocks $0 \dots b-1$.
4. **Termination (Final Partial Block $1..64$):** Starting from symbolic $\mathcal{I}(b_{\text{last}})$ with remaining count $r = m - 64 b_{\text{last}} \in [1, 64]$, prove decoding emits exactly $r$ elements, terminates at `end_bit == total_written_bits`, and rejects non-zero byte-alignment padding bits.

---

### 5.3 Rigorous Fixed-Point Lattice & Bounded In-Memory Compute Proofs (Phase 7)

#### Correct Fixed-Point Significand Proof (Replacing the Flawed Dyadic Argument)
To prove order-dependent floating-point kernels (`SpMM`, `rSpMM`, `SpGEMM`, `reduce` `sum`/`sumsq`, `group_reduce`) equal `dense_oracle` to **`0 ULP`** across arbitrary accumulation orders and `float32`/`float64` output types, every intermediate value—**including fractional bits, intermediate `VT_F32` casts, products, and partial sums**—must be an integer multiple of a fixed unit $2^{-P}$ whose integer numerator $|N_{\text{int}}|$ fits strictly inside the target IEEE-754 significand ($< 2^{24}$ for `float32`, $< 2^{53}$ for `float64`):

- **Proved `float32`-Exact & `float64`-Exact Lattice ($N, G \le 6$):**
  - Raw counts: $c \in \{0, 1, \dots, 7\}$ ($c = N_0 \cdot 2^0, |N_0| \le 7$).
  - At most two multiplicative scales (`r_post`, `c_post`, or `OP_MUL`): $s_1 = m_1 \cdot 2^{-2}$ and $s_2 = m_2 \cdot 2^{-2}$ with $m_1, m_2 \in [-7, 7] \cap \mathbb{Z}$.
    - Intermediate product 1: $c \cdot s_1 = (c m_1) \cdot 2^{-2}$ with $|c m_1| \le 49 < 2^6$ (**exact in `float32` & `float64`**).
    - View entry $\hat{a} = (c \cdot s_1) \cdot s_2 = (c m_1 m_2) \cdot 2^{-4}$ with $|c m_1 m_2| \le 343 < 2^9$ (**exact under `VT_F32` cast and `VT_F64`**).
  - Dense/sparse operand entry: $w = m_w \cdot 2^{-2}$ with $m_w \in [-7, 7] \cap \mathbb{Z}$.
    - Term product: $\hat{a} \cdot w = (c m_1 m_2 m_w) \cdot 2^{-6}$ with $|c m_1 m_2 m_w| \le 7^4 = 2{,}401 < 2^{12}$ (**exact in `float32` & `float64`**).
  - Partial sum of up to $K \le 6$ terms (or $N \cdot G \le 36$ terms for full-matrix reductions):
    $$S = \sum_{t=1}^{K} \hat{a}_t w_t = \left(\sum_{t=1}^{K} N_{\text{term}, t}\right) \cdot 2^{-6}, \qquad \left|\sum_{t=1}^{K} N_{\text{term}, t}\right| \le 36 \cdot 2{,}401 = 86{,}436 < 2^{17} \ll 2^{24}$$
  Because every partial sum sits on the fixed grid $\mathbb{Z} \cdot 2^{-6}$ with numerator $< 2^{17} < 2^{24}$, **zero rounding occurs at any cast, multiplication, or addition in either `float32` or `float64`**, even under maximal cancellation!

#### Suite 8: `proof_inmem_linalg.c` (Level 2b — `SpMM`, 4-Engine `rSpMM`, Sparse `SpMM`, `SpGEMM` & `gram_csr`)
- On the proved `float32`/`float64`-exact lattice above ($N \in 0..5, G \in 0..6$, `tile_height in {1, 4}`, `row_order`, sliced & `has_dup_cols` views, non-contiguous 2D strides `ldd, ldy, ldu, ldz > ncols`), proves **`0-ULP` bit-identity (`+0.0`-canonicalized) against `dense_oracle`** across:
  1. `sscm_matmul` (`ops_spmm.h:236`, `ops_row_tiles.h:1320`, `OK_F32` & `OK_F64`, `ncols in {1, 3, 5}`).
  2. All 4 `sscm_rmatmul` engines (`ops_spmm.h:785`, `ops_row_tiles.h:2351`): 1-panel `Z_seg`, multi-panel `(eq1, gt1)` `sscm_rmm_tape` replay (`-DSSCM_RMM_PANEL_MAX_COLS=2 -DSSCM_RMM_PANEL_MIN_KT=2`, `ncols=4`), 3-phase `tile_height=4` bucket scatter (`sscm_rmatmul_tr_fast`), and `!fast_gt1` fallback.
  3. `sscm_matmul_sparse` (`ops_spmm.h:433`) & `sscm_rmatmul_sparse` (`ops_spmm.h:1890`).
  4. `sscm_matmul_sparse_csr` & `sscm_rmatmul_sparse_csr` (`ops_spmm.h:1694, 2100`) across **both** dense-array SPA (`use_array_spa == 1`) and open-addressing hash SPA (`-DSSCM_SPA_ARRAY_MAX_K=2 -DSSCM_HASH_SPA_INIT_CAP=4u`, exercising collisions in `sscm_hash_spa_add` at `ops_spmm.h:1289` and `4 -> 8` table doubling in `sscm_hash_spa_grow` at `ops_spmm.h:1266`; *Note: production `2048 -> 4096` growth is also verified separately in Phase 2*), asserting strictly ascending CSR column indices and exact `nz_only` zero-cancellation filtering.
  5. `sscm_gram_csr` (`ops_spmm.h:1132`).
- Companion $2 \times 3$ **unconstrained IEEE-754 pass** (`NaN`, `±Inf`, `-0.0`, subnormals) proving UB freedom, strided padding preservation, and `NaN` propagation.

#### Suite 9: `proof_inmem_reduce.c` (Level 2c — `reduce`, `group_reduce`, `row_topn`, Scanners & Packers)
- `sscm_reduce` (`ops_reduce.h:879`, `use_slot_col in {0, 1}`): Unconstrained IEEE-754 proof for `nnz` and structural-zero-aware `min`/`max` (sparse positive/negative scales vs. 100%-dense rows/cols vs. `0`-length axes) + fixed-point `0-ULP` proof for `sum`/`sumsq`.
- `sscm_group_reduce` (`ops_reduce.h:2641`): Fixed-point `0-ULP` proof across all 4 engines (`by_group=0` slot, `by_group=0` arena, `by_group=2` `double` slab + `sr_codes` `row_order` remap, and `by_group=2` `can_u32` raw accumulator), `clip_hi`, and `codes[ro] < 0` exclusion.
- `sscm_row_topn` (`ops_reduce.h:1578`), `sscm_scan_raw` (`ops_reduce.h:82`), `sscm_scan_store_subset` (`encode.c:2112`), `sscm_pack_csr_tokens` (`ops_convert.h:1357` with `-DSSCM_TOK_STK_CAP=2u`), `sscm_shuffle_copy` (`encode.c:1904`), and `sscm_pack_grid_rows_core`.
- *(Companion statistical/spatial kernels `wilcoxon_slab`, `morans_i_sparse`, and `csr_morans_slab` are proved independently in `../sscm-methods/verify/cbmc/proof_methods_sorts_and_kernels.c` against a clean mock `sscm_c_api_v1`.)*

---

## 6. Pillar 3: Non-Vacuous Canaries & Frozen `v1.0` Wire Corpus

### 6.1 Canary Mutation Gate (`verify/run_canaries.py`)

Every canary below mutates an active semantic behavior on a valid input (verified to alter output or trigger C11 UB) and must cause its target `CBMC`, `Alive2`, or golden-corpus check to **exit non-zero on its expected functional assertion** (`run_canaries.py` rejects any `.unwind.` / `unwinding assertion` failure or mismatched assertion substring as `INFRA_ERROR`, never `CAUGHT`, including `SSCM_CANARY_BUG_SEF_MAX_HQ` at `decode.h:944` `bs.q_base <= max_hq` -> `< max_hq`):

| Canary Macro | Location | Injected Fault | Must Be Caught By |
|---|---|---|---|
| `SSCM_CANARY_BUG_1` | `bitio.h:22` | Change `sh + n > 64u` to `sh + n >= 64u` (triggers `hi << 64` C11 shift UB when `sh == 0, n == 64`) | `CBMC` (`proof_bitio_and_sef_l`) |
| `SSCM_CANARY_BUG_2` | `decode.h:513` | Drop `over_hq` from `clamp_m` in AVX2 `sscm_sef_high_scan` | `Alive2` (`tv_decode_units` AVX2) |
| `SSCM_CANARY_BUG_3` | `vmath.h:576` | Swap `_mm256_min_pd(a, b)` argument order in AVX2 `clip` | `Alive2` (`tv_vmath_units` AVX2 `NaN`) |
| `SSCM_CANARY_BUG_4` | `decode.h:1117` | Change `m + 8u <= max_m` to `m < max_m` in NEON `sscm_bitmap_ids` | `Alive2` (`tv_decode_units` NEON OOB) |
| `SSCM_CANARY_BUG_5` | `aux_codec.h:47` | Off-by-one `b <= 29u` (instead of `28u`) in `sscm_rbo_pair` single-load fast path (`7 + 2*29 = 65 > 64`) | `CBMC` (`proof_aux_and_svec`) |
| `SSCM_CANARY_BUG_6` | `svec.h:80` | Shift `rke0` by `(wi0 & 3ULL) << 2` instead of `<< 3` in `DAC2` rank lookup | `CBMC` (`proof_aux_and_svec`) |
| `SSCM_CANARY_BUG_7` | `encode.c:219` | Skip `col_nnz[cq]--` on last index `p_stop - 1` in `sscm_scan_csr_row_fallback` | `CBMC` (`proof_scan_and_val_eval`) |
| `SSCM_CANARY_BUG_8` | `validate.c:664` | Skip `obs[c] != sscm_col_nnz_st_at(St, c)` check when `col_nnz_exact` is set | `CBMC` (`proof_matrix_indexing`) |
| `SSCM_CANARY_BUG_9` | `decode.h:2068` | Mask `pid >> tr_shift` with wrong column base in `sscm_tr_get_row` (`!share_next`) | `CBMC` (`proof_matrix_indexing`) |
| `SSCM_CANARY_BUG_10` | `bitio.h:106` | Change `<` to `<=` tie-break in `sscm_sef_l` | `test_golden_corpus` & `ref_decoder.py` |
| `SSCM_CANARY_BUG_11` | `ops_spmm.h:1299` | Break collision probe (`h = (h + 2u) & mask`) in `SpGEMM` `sscm_hash_spa_add` | `CBMC` (`proof_inmem_linalg`) |
| `SSCM_CANARY_BUG_12` | `ops_reduce.h:1015` | Omit `ctx.slot_ccnt[c] < N_out` structural-zero `0.0` clamp in `sscm_reduce` `col_min`/`col_max` | `CBMC` (`proof_inmem_reduce`) |

### 6.2 Frozen `v1.0` Wire-Compatibility Corpus (`verify/corpus_v1_0/`)

Commits 24 frozen binary `(data, aux, svec)` fixtures (~50 KB, never regenerated in CI) covering empty matrices, `grid_cols = 1..64`, all 3 codec presets (`"compact"`, `"balanced"`, `"fast"`), `row_order`, `tile_height in {1, 2, 8, 64}` with unaligned tail `N`, all 3 position tags (with/without checkpoints), all 22-plane/overflow value modes up to `UINT32_MAX`, all `SSCMAUX\x01` Section `0..6` modes (with `provenance` both absent and populated), and all `SSCMSV01` DAC modes—plus negative corrupt fixtures (including swapped `col_nnz_st` under `col_nnz_exact=True` and invalid Section 6 padding).

---

## 7. Pillar 4: Production-Threshold Differential, Numerical Accuracy & 4-Package Integration Suite

1. **Production-Threshold Multi-ISA & All-20-GPU-Kernel Differential Testing (`fuzz_roundtrip_and_isa.cpp`):**
   - Runs `verify_x86_64` and `verify_aarch64` **with unmodified production thresholds**, specifically generating dimensions crossing every real production dispatch cliff:
     - `64` / `128` (`rSpMM` multi-panel `sscm_rmm_tape` at `ncols > 128`),
     - `512` (`pack_csr_tokens` heap buffer `nr > 512`),
     - `1024` (`Bitmap-64` checkpoints `U > 1024, m > 64`),
     - `2048 -> 4096` (`SpGEMM` `sscm_hash_spa_grow` at production `K > 2,097,152` sparse column universe!),
     - `4096` (`rSpMM` multi-window `W_ROWS = 4096`), and
     - `4w` / `8w` GPU warp-splitting across **all 20 `SSCM_KERNEL` entrypoints** in `kernels.cu:1412-2098` (including `DeviceStore` `tile_height > 1 -> 1` upload equivalence).
   - Checks exact equality on integer/sparse/fixed-point-lattice inputs, Higham's $\gamma_k \sum_i |a_i b_i|$ bound on general float products, and zero `ASan`/`UBSan` faults + validator soundness on mutated streams.
2. **Independent Numerical Accuracy & Cancellation Suite (`vmath_mpfr_accuracy.c` + `test_layer2_algebraic_soundness.py`):**
   - **`vmath_mpfr_accuracy.c`:** Audits every `float64` `vmath` function (`log1p`, `expm1`, `asinh`, `pow`, `scale_log1p_u32`) across dense stratified grids + polynomial splice boundaries against GNU MPFR (128-bit precision), enforcing the per-function ULP ceilings in §1.1 Property 4, and exhaustively sweeps all $2^{32}$ `float32` bit patterns in `< 4s`.
   - **`test_layer2_algebraic_soundness.py`:** Tests CPU, `Warp32`, and `Wave64` against an independently centered high-precision (`float128` / `decimal`) reference across:
     1. Near-constant high raw counts (`~10^9` and near `UINT32_MAX`) **with and without** Layer-2 offsets, single and multi-partition (`vstack`), axes `0`, `1`, and `None`, `.T`, and `correction in {0, 1}`.
     2. `LowRankOffset`, `GroupOffset`, and `CompositeOffset` closure under slicing, transpose, scaling, `@`, and `mean_var`.
     3. Implicitly centered `gram_matrix`, `pca` (`float32` & `float64`), and `spgemm`.
3. **Concurrency (`TSan`), OOM Determinism (`test_oom_determinism.cpp`), Physical GPU (`compute-sanitizer`), & Decoupled Per-Package `Hypothesis`:**
   - Multi-caller `SSCM_POOL` + `sscm._C_API` row-cursor contention under `TSan` across `Clang`/`GCC`/`MSVC`.
   - Exhaustive fail-at-$k$ allocation sweep (`ASan + LSan`, `0` leaked bytes, clean `SSCM_ENOMEM`).
   - Physical NVIDIA/AMD GPU execution under `compute-sanitizer --tool {memcheck,racecheck,synccheck,initcheck}`.
   - Stateful `Hypothesis` in core `sscm` (`tests/test_stateful_hypothesis.py`), plus standalone `Hypothesis` suites in `../sscm-methods/verify/`, `../sscm-scverse/verify/`, and `../sscm-torch/verify/` (`SSCMDataLoader` `global`/`block` DDP shuffler bijection).

---

## 8. Staged Implementation Roadmap (Baseline First, Invasive Changes Deferred)

| Phase | Deliverable | Priority & Gate |
|---|---|---|
| **Phase 1** | **Contracts, Frozen `v1.0` Corpus & Baseline Regressions:** Lock in the 4 mathematical properties (§1.1), commit frozen `verify/corpus_v1_0/` (positive + negative corrupt fixtures), and land regression tests for `col_nnz_exact` validation, high-count `mean_var` cancellation, `TokenBatch` `float32` rounding/ranking, `vmath` MPFR ULP ceilings, and `wl[s]` tile-size bounds. *(Zero invasive refactors.)* | **Essential — Baseline Gate** |
| **Phase 2** | **Production-Threshold Differential & Numerical Accuracy Suite:** Build `verify_x86_64` and `verify_aarch64` (`QEMU` + native) + `Warp32`/`Wave64` across all 20 GPU kernels at **unmodified production thresholds** (including `K > 2M` hash-SPA `2048 -> 4096` growth and `DeviceStore` `tile_height > 1 -> 1` transcode equivalence), `vmath_mpfr_accuracy.c`, and `test_layer2_algebraic_soundness.py`. | **Essential** |
| **Phase 3** | **Core `CBMC` Representation, Random-Access & View Proofs:** Add minimal Tier-1 `#ifdef` hooks (`SSCM_FORCE_SCALAR`, `SSCM_VERIFY_SEQ`); implement `run_cbmc.py` (`--unwinding-assertions` + separate `--cover cover`), Suites 1–7 (§5.1: bit I/O, `sef_l`, sorts, position/value codecs, representability-bounded `wl[s]`, `SSCMAUX` Sections `0..6` + `col_nnz_exact`, `SSCMSV01`, scan rollback, `val_eval.h`, 2D views, and `c_api.h` cursor), and Canaries 1 & 5–10. | **Essential** |
| **Phase 4** | **Inductive Multi-Block & Tile-Grid Composition Proofs:** Implement `proof_inductive_blocks.c` (§5.2: Initialization, Preservation from symbolic checkpoint state, Random-Access Equivalence, and Termination) to extend bounded codec proofs to arbitrary supported lengths. | **Essential for General Guarantees** |
| **Phase 5** | **`Alive2` 3-Unit Pilot $\to$ Full SIMD Refinement Suite:** Validate `intrinsic_models.ll` against `QEMU`; run `tv_pilot_units.c` (`pdep64`, `sscm_bitmap_ids`, `vmath_log1p_f64`) and record exact tool versions, assumptions, solver times, and peak RSS; then expand to all 14 units (§4.3) + Canaries 2–4. | **High** |
| **Phase 6** | **Concurrency, OOM Determinism, Physical GPU & Per-Package Property Suites:** Run `TSan` contention, `test_oom_determinism.cpp` (`ASan + LSan`), physical CUDA/ROCm `compute-sanitizer`, and core `Hypothesis` (followed by standalone sibling-repo suites after core `sscm` verification is complete). Measure actual runner timings on CI hardware to set empirical `verify-pr` vs. `verify-nightly` budgets (tracking timeouts/unsupported/inconclusive separately as hard failures). | **High** |
| **Phase 7** | **Bounded `CBMC` Compute Proofs & Optional Tier-2 Production Upgrades:** Implement Suites 8 & 9 (`proof_inmem_linalg.c` on the proved 17-bit fixed-point lattice + `proof_inmem_reduce.c` + Canaries 11–12), then evaluate optional Tier-2 upgrades (C `compute_widths`, GPU `vmath_scalar` + `--fmad=false`, persistent `tests/emu.h` worker pool, and CSPRNG Schwartz-Zippel runtime `validate=True` disk fingerprinting) one at a time against Phases 1–6. | **Incremental** |
