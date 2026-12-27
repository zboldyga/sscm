# Dtypes & Numerical Semantics

SSCM separates **physical count storage** (immutable `uint32` non-negative integer counts in [`Store`](../api/python/matrix.md)) from **logical view types and lazy IEEE-754 arithmetic** ([`SSCMMatrix`](../api/python/matrix.md) and [`DeviceSSCMMatrix`](../api/python/cuda.md)).

This page defines the exact dtype, overflow, rounding, and execution-order guarantees enforced across CPU C11 kernels, SIMD vector math, CUDA/HIP GPU kernels, and on-disk I/O.

---

## 1. Raw Counts Always Normalize to `uint32`

Every SSCM [`Store`](../api/python/matrix.md) encodes finite non-negative integers in the closed range `0 <= x <= 4,294,967,295` (`0 .. 2^32 - 1`).

- **Uniform validation across all ingestion paths:** The same C11 per-slot count validator (`sscm_read_count_entry` in `encode.c`) runs across `CSR`, `CSC`, `COO`, and other `scipy.sparse` matrices/arrays, 2D dense NumPy arrays, streamed CSR chunk iterables (`SSCMMatrix.from_csr_chunks`, `Store.from_csr_chunks`), and external `.h5ad` / `.zarr` conversions via [`sscm.read`](../api/python/io.md) and [`sscm.write`](../api/python/io.md).
- **Accepted input dtypes:** Unsigned integers (`uint8`, `uint16`, `uint32`, `uint64`), booleans (`bool`), signed integers (`int8`, `int16`, `int32`, `int64`), and IEEE-754 floats (`float16`, `float32`, `float64` — including dense `float16` arrays and streamed chunks) are accepted whenever every stored entry is a finite non-negative exact integer `<= 4,294,967,295`.
- **Source dtypes are never preserved on raw ingestion:** Newly encoded count matrices always default to `dtype == np.dtype("uint32")`, regardless of whether the source array was `int64`, `uint8`, or `float32`. When signed or floating-point inputs are validated into `uint32`, SSCM logs the conversion at `INFO` level on logger `sscm._writer`.
- **Strict rejection of non-count or out-of-range values:**
    - Negative numbers, fractional floats (e.g. `1.5`), `NaN`, `+-Inf`, or non-numeric dtypes raise [`sscm.NonCountInputError`](../api/python/runtime.md) (a subclass of `SSCMError`, `TypeError`, and `ValueError`).
    - Integer values `> 4,294,967,295` (such as `int64(5_000_000_000)` or `float64(2**33)`) raise `OverflowError`.

```python
import numpy as np
import scipy.sparse as sp
import sscm

# Signed and float arrays containing exact non-negative integers normalize to uint32
X_from_f32 = sscm.SSCMMatrix(sp.csr_matrix(np.array([[0.0, 7.0], [12.0, 0.0]], dtype=np.float32)))
assert X_from_f32.dtype == np.dtype("uint32")

# Fractional or negative entries raise NonCountInputError
try:
    sscm.SSCMMatrix(np.array([[1.25, 0.0]]))
except sscm.NonCountInputError:
    pass
```

---

## 2. Duplicate Coordinate Merging

Sparse `COO`, `CSR`, and `CSC` inputs may contain unsorted column indices or duplicate `(row, col)` entries. Calling SciPy's `coo.tocsr()` directly performs duplicate summation in the **input dtype**, which can silently wrap narrow unsigned types (`uint8(200) + uint8(100) -> uint8(44)`), round large `float32` counts above `2^24`, or cancel invalid negative entries against positive ones (`-1 + 5 -> 4`).

SSCM avoids source-dtype arithmetic entirely:

1. `COO` and non-CSR sparse inputs are grouped by row without summing duplicate coordinates in the source dtype.
2. Each individual input slot is validated against `0 <= x <= 4,294,967,295` **before** any duplicate summation occurs.
3. Duplicate coordinates within a row are sorted and accumulated in checked 64-bit unsigned arithmetic (`uint64_t`), raising `OverflowError` if any merged coordinate exceeds `4,294,967,295` (`2^32 - 1`).

```python
import numpy as np
import scipy.sparse as sp
import sscm

# Two uint8 entries (200 and 100) at coordinate (0, 0) merge cleanly to uint32(300)
coo = sp.coo_matrix(
    (np.array([200, 100], dtype=np.uint8), ([0, 0], [0, 0])),
    shape=(1, 1),
)
X = sscm.SSCMMatrix(coo)
assert X.dtype == np.dtype("uint32")
assert X[0, 0] == np.uint32(300)

# Sums exceeding 2^32 - 1 raise OverflowError
coo_hi = sp.coo_matrix(
    (np.array([3_000_000_000, 2_000_000_000], dtype=np.uint32), ([0, 0], [0, 0])),
    shape=(1, 1),
)
try:
    sscm.SSCMMatrix(coo_hi)
except OverflowError:
    pass
```

---

## 3. Explicit View Dtypes (`dtype=` and `.astype(...)`)

Because SSCM stores immutable `uint32` raw counts and evaluates lazy floating-point or boolean transformations, `SSCMMatrix` and `DeviceSSCMMatrix` restrict view dtypes (`SSCMMatrix(..., dtype=...)`, `SSCMMatrix.from_csr_chunks(..., dtype=...)`, and `X.astype(dtype)`) strictly to the four canonical sparse count-matrix view types:

| Supported View `dtype` | Valid On | Semantics & Precision Guarantees |
|---|---|---|
| `uint32` *(default on raw counts)* | Raw count views (`X.is_raw`) | Exact 32-bit unsigned stored counts (`0 .. 4,294,967,295`) with zero transformation overhead (`TIER_RAW`). Lazy casts from transformed or float/boolean views back to `uint32` raise `ValueError`. |
| `bool` | Any view without an additive `Offset` | Presence/absence or predicate indicator (`v != 0`; negative and `NaN` transformed entries evaluate to `True`). Disallowed (`ValueError`) once a non-zero additive `Offset` is attached because background zeros are non-zero. |
| `float64` *(default on transformed & offset views)* | Any view | Exact IEEE-754 `binary64` representation for all integers `<= 2^53 = 9,007,199,254,740,992` (covers the entire `uint32` count domain losslessly), full double-precision lazy transformations, and all structured additive `Offset` views (`Layer 1 + Layer 2`). |
| `float32` | Any view without an additive `Offset` | Compact IEEE-754 `binary32` view (`exact` for raw counts `<= 2^24 = 16,777,216`; counts `> 16,777,216` round to nearest-even `binary32`). Obeys written execution order on Layer 1; adding an additive `Offset` preserves any prior `float32` Layer-1 rounding and promotes the view to `float64` (explicit `.astype(np.float32)` on an offset-bearing view raises `ValueError`). |

- **Unsupported view dtypes (`int8`, `uint8`, `int16`, `uint16`, `int32`, `int64`, `uint64`, `float16`, etc.):** Rejected with `TypeError`. SSCM never performs silent lazy two's-complement modular integer truncation on matrix views. When narrow or signed integer arrays are needed for an external consumer, materialize a bounded slice or sparse matrix first (e.g. `X[rows].toarray().astype(np.int32)` or `X.tocsr().astype(np.int64)`), or pass an explicit checked `dtype=` to reductions such as `X.sum(dtype=np.int64)`.
- **Written-order `.astype(np.float32)` consistency:** Every lazy step—including `dtype=np.float32` and `.astype(np.float32)`—takes effect where written:
    - When `X` is raw counts and `X.store.max_value <= 16,777,216` (`2^24`), every stored count is already exact in `float32`, so no extra pipeline operation is emitted.
    - When `X.store.max_value > 16,777,216` or `.astype(np.float32)` is applied to a `float64` pipeline, `V.toarray()`, `V.tocsr()`, `(V > threshold).toarray()`, `V.sum()`, `V.mean()`, `V.var()`, and `V @ rhs` all observe the exact same `float32`-rounded entries (while internal reduction accumulators in `sum`, `mean`, and `var` still accumulate in `float64` to avoid summation drift).

- **Offset-bearing views promote to `float64`:** Because structured additive offsets (`X + c`, `X - mu`, `LowRankOffset`, `GroupOffset`) represent virtually dense `N x G` operators evaluated in `O(nnz)` via factored linear algebra (`(Z + Offset) @ W = Z @ W + Offset @ W`), offset-bearing views always have `dtype == np.float64`. Adding an offset to a `float32` view first bakes the existing `float32` rounding into Layer 1 (`Z`) and promotes the combined view to `float64`; attempting to lazily cast an offset-bearing view to `float32`, `bool`, or `uint32` raises `ValueError` (materialize a bounded slice via `X[rows].toarray().astype(np.float32)` when a dense `float32` chunk is required).

!!! note "Arithmetic promotion on typed views"
    Unary nonlinear operations and multiplicative scaling (`*`, `/`) preserve `float32` when applied to an offset-free `float32` view with `float32`, integer, or boolean operands (for example, `X.astype(np.float32) * 2`, `X.astype(np.float32) / 2`, and `X.astype(np.float32) * np.float32(0.5)` all stay `float32`). Operations with Python `float` / `np.float64` operands (such as `0.5`), operations on `uint32` or `bool` views, and any additive offset (`+`, `-`, `add_offset`, `add_group_offset`) promote to `float64`.

```python
X_f32 = X.astype(np.float32)          # Zero-copy float32 view sharing X.store
assert X_f32.store is X.store
assert np.log1p(X).dtype == np.dtype("float64")
assert np.log1p(X_f32).dtype == np.dtype("float32")
assert (X_f32 * 2).dtype == np.dtype("float32")
assert (X_f32 / 2).dtype == np.dtype("float32")
assert (X_f32 * 0.5).dtype == np.dtype("float64")              # Python float is float64
assert (X_f32 * np.float32(0.5)).dtype == np.dtype("float32")  # Explicit float32 scalar
assert (X_f32 - 1.0).dtype == np.dtype("float64")              # Offsets promote to float64

# Materialize a slice when an explicit signed/narrow integer array is needed downstream
sub_i32 = X[:128].toarray().astype(np.int32)
```

---

## 4. Disk I/O (`sscm.read` & `sscm.write`)

Dtype preservation on disk depends on whether [`sscm.write`](../api/python/io.md) is persisting an existing typed `SSCMMatrix` view or ingesting/concatenating raw count sources:

1. **Single-source `SSCMMatrix` / `AnnData` persistence:** Writing a single `SSCMMatrix` (or an `AnnData` whose `X` / `layers` are `SSCMMatrix` instances) to `.h5ad` or `.zarr` serializes both the underlying `uint32` `Store` and its `pipeline` metadata (`IOSpec("sscm_matrix", "1.0.0")`), preserving explicit `.astype(...)` dtypes, lazy Layer-1 operations, `LowRankOffset` / `GroupOffset` / `CompositeOffset` terms, and multi-formula `vstack` partitions. Reloading with `sscm.read(path)` restores the exact recorded `dtype` and lazy expression.
2. **External count conversion & multi-source streaming concatenation:** Converting raw external CSR/CSC/dense matrices (e.g. an uncompressed `.h5ad` or `.zarr`), writing a standalone `.sscm` store directory (`data.bin` + `aux.bin`), or streaming a sequence of sources via `sscm.write(path, [raw_src1, raw_src2, ...])` normalizes raw count stores to `uint32`. (When concatenating multiple `sscm_matrix` views with pipelines into `.h5ad` / `.zarr`, output `dtype` follows `np.result_type` across the stacked views.)

```python
# Preserves float32 dtype and lazy log1p pipeline in .h5ad / .zarr
Y = np.log1p(X.astype(np.float32) * np.float32(0.5))
sscm.write("view.h5ad", Y, overwrite=True)
Y_reloaded = sscm.read("view.h5ad", elem="X")   # or sscm.read("view.h5ad").X
assert Y_reloaded.dtype == np.dtype("float32")
```

---

## 5. Reductions (`.sum()`, `mean`, `var`, `group_reduce`)

### Checked Integer Count Summations (CPU & GPU)

Reductions never silently wrap two's-complement integers:

- **Default `.sum()` dtypes:** Raw `uint32` count views default to `uint64`; `bool` views default to `int64`; `float32` and `float64` views default to their respective floating-point dtype (accumulated internally in `float64`).
- **Range-checked explicit integer `dtype=` and `out=` buffers:** Whenever an explicit integer `dtype` (`int8`, `uint8`, `int16`, `uint16`, `int32`, `uint32`, `int64`, or `uint64`) is requested on `sum`, `mean`, `nanmean`, `var`, or `std`—or whenever a caller supplies a preallocated integer destination buffer `out=...` to any reduction (`sum`, `mean`, `var`, `std`, `min`, `max`)—floating-point results discard any fractional part via C11 truncation toward zero (`trunc(x)`, so `255.5 -> 255` and `-0.5 -> 0` for `uint8`, while `256.0` and `-1.0` overflow) and validate every integral scalar or axis entry against `[np.iinfo(target).min, np.iinfo(target).max]` **before** narrowing or writing, raising `OverflowError` (and leaving `out` unmodified) if any value is non-finite or falls outside the destination integer type's representable range.
- **Arbitrary-precision windowing above `2^64 - 1`:** When `_raw_sum_bound(axis)` exceeds `2^64 - 1`, `SSCMMatrix.sum()` partitions native C `reduce_u64` passes into overflow-free windows of `floor((2^64 - 1) / max_value)` rows/columns and accumulates partial totals in Python big integers before checking the target `dtype` bounds (or converting to `float64` when `dtype=np.float64`).
- **GPU integer sum delegation:** GPU reduction kernels (`sscm_reduce_4w`) accumulate in `binary64` (`exact` for integers up to `2^53`). Whenever an integer `dtype` is requested on `DeviceSSCMMatrix.sum` and the matrix is transformed, signed-bounded below zero, or `_raw_sum_bound(axis) > min(2^53, iinfo(dtype).max)`, SSCM runs the checked host reduction and uploads only the validated result tensor to the target device.

```python
total_u64 = X.sum()                    # uint64 with checked overflow protection
total_i64 = X.sum(dtype=np.int64)      # int64; raises OverflowError if total > 2^63 - 1
total_f64 = X.sum(dtype=np.float64)    # float64 accumulation for totals > 2^64 - 1
```

### Shift- & Cancellation-Invariant `float64` Moments & PCA (`sum`, `mean`, `mean_var`, `var`, `group_reduce`, `linalg.pca`)

`sum`, `mean`, `mean_var`, `var`, `std`, `group_reduce`, `group_mean_var`, and `linalg.pca` accumulate internal sums and moments in `float64`:

- **Cancellation-guarded signed & offset `sum` and `mean`:** When an additive `Offset` or signed Layer-1 transform cancels against intra-row, intra-column, or cross-partition `vstack` terms (detected in one pass via Cauchy-Schwarz + offset $L_1$ upper bounds `|cand_sum| <= 1e-3 * L1_bound`), `sum` and `mean` (on both CPU and GPU) refine only the affected rows/columns in bounded `8 MiB` blocks using 106-bit Knuth `two_sum` (`(Z + sum_t O_t)`) and an `O(1)`-memory Shewchuk partial-expansion accumulator (`<= 40` non-overlapping `float64` partials per column across chunk and partition boundaries).
- **Two-pass 106-bit `two_sum` & Shewchuk residual refinement (`axis=0`, `axis=1`, `axis=None`, `vstack` partitions, `group_reduce`, and `group_mean_var`):** Centered offset factors subtract their mean in two Sterbenz-compensated passes, and whenever any column, row, global, multi-partition `vstack`, or per-group reduction exhibits cancellation against pre-cancellation Layer-1 or `Offset` energy (including high raw counts up to `UINT32_MAX`, odd column widths, cancelling column scales `X * c - c`, `(X + 10^9) - 10^9`, `CompositeOffset` views, and stacked partitions where one partition contains both large and residual terms cancelled by another partition), `mean_var`, `var`, `group_mean_var`, and `group_reduce` carry unrounded partial expansions across chunk and partition boundaries so relative error remains `< 1e-10` and requesting subsets of `(nnz, sum, sumsq)` never changes the remaining outputs.
- **Condition-guarded centered PCA (`linalg.pca`):** `covariance_eigh`, `arpack`, and `randomized` monitor per-column diagonal cancellation (`ss_diag <= 1e-3 * scale_diag`) at `O(G)` cost (`0.0 ms` overhead on standard sparse count data) and surgically repair ill-conditioned columns via two-pass centered scatter and split `(good_cols, bad_cols)` projection without densifying `N x G`.

---

## 6. Lazy Transforms, Offsets & `SpMM`/`rSpMM` IEEE-754 Semantics

Every lazy `SSCMMatrix` maintains the canonical two-layer decomposition:

```text
Y = Diag(r_post) * phi_core(X) * Diag(c_post) + Offset
```

### Exact Written Execution Order

IEEE-754 floating-point multiplication and nonlinear functions are neither associative nor distributive with respect to rounding, overflow, or underflow. SSCM **never** reorders scales across nonlinearities or pre-multiplies consecutive scales:

- **Scales before powers and roots:** `(X * c) ** p` multiplies each nonzero entry by `c` first and evaluates `pow(x * c, p)` — it is never rewritten into `(X ** p) * (c ** p)` (which can overflow `x ** p` or underflow `c ** p` even when `(x * c) ** p` is well-scaled, or alter rounding across comparison thresholds like `np.sqrt(X * 0.5) > 1.0`).
- **Consecutive scales:** `(X * a) * b` keeps both `mul(a)` and `mul(b)` in execution order rather than folding `a * b` eagerly (since `a * b` could overflow to `Inf` or flush to `0.0` when `a = 1e200, b = 1e200` or `a = 1e-200, b = 1e-200`, whereas `((x * a) * b)` or intermediate scales remain distinct). Each chained operation counts toward the `32`-operation `phi_core` pipeline limit (`SSCM_MAX_OPS = 32`).
- **Composed nonlinearities:** `np.expm1(np.log1p(X))` executes `log1p` followed by `expm1` rather than simplifying algebraically to `X`, matching written IEEE-754 rounding.
- **Trailing post-core scale slots:** Canonicalization peels **only** an exact trailing `[ROWMUL] -> [COLMUL]` suffix into `(r_post, c_post)`, because kernels evaluate `((phi_core(x) * r_post[ro]) * c_post[co])` in that exact order. A `COLMUL` followed by `ROWMUL` keeps `COLMUL` inside `phi_core` and moves only the final `ROWMUL` into `r_post`.

### Range- and Rounding-Safe Kernel Fast Paths

All CPU compilation units (`portable`, `NEON`, `SVE`, `AVX2`, `AVX-512`) compile with `-ffp-contract=off` (GCC/Clang) or `/fp:precise` (MSVC) and share the branchless `vmath.h` polynomial kernels so vector and scalar paths execute identical IEEE-754 operations (`0 ULP` cross-ISA determinism on normal inputs).

Kernel optimizations activate **only** when provably range- and rounding-safe:

1. **Per-row `< 64` Lookup Tables (`TIER_FAST_LUT`):** When `phi_core` contains no column-wise `COLMUL`, each row lazily populates a 64-entry bitmask-memoized `double[64]` LUT for raw integer counts `1 .. 63` and evaluates counts `>= 64` via 64-lane SIMD chunks. When a `COLMUL` precedes a nonlinear op (`TIER_INLINE`), SSCM reports `[INFO — ORDER MATTERS] (COLMUL_BEFORE_NONLINEAR)` in [`X.check_performance()`](../api/python/runtime.md).
2. **`0-ULP` `count == 1` Memoization (`w1`, `w1_dict`, and `col_w1[G]`):** Because `count == 1` frequently comprises `70–90%` of sparse count nonzeros and `1.0 * c === c` bit-for-bit across all $2^{64}$ IEEE-754 `binary64` values, `w1 = phi_row(1)` (for row-LUT views) and `col_w1[g] = phi_core(1, col=g)` (for row-independent transcendental `TIER_INLINE` views such as `(X * c) ** p` or `np.log1p(X * c)`) are memoized with **`0 ULP`** difference from per-entry evaluation.
3. **Exponent-Band-Guarded `SpMM` / `rSpMM` / `SpGEMM` & Sequential Logical-Order Fallback:** In CPU dense and 2D sparse matrix products (`@`, `matmul_sparse`, `rmatmul_sparse`, `matmul_sparse_csr`, `rmatmul_sparse_csr`) and GPU dense matrix products (`DeviceSSCMMatrix @ dense_1d_or_2d`), SSCM checks whether all pipeline stages (`ops` including `expm1` bases `{e, 2, 10}`, `r_post`, `c_post`, `Offset`, `w1`) and operand entries lie within the overflow/underflow-safe normal exponent band (`[2^-450, 2^+450]` in `float64`, `[2^-40, 2^+40]` in `float32`, or `±0.0`). Inside this band, SSCM executes full-speed pre-scaled `W_st`, `count == 1` `w1` factoring, Gustavson SPA `SpGEMM`, multi-partition reductions, and factored `(Z + Offset) @ W = Z @ W + Offset @ W` algebra. Whenever any matrix stage or operand lies outside this band (such as `2^1023` or `10^200` in `float64`, or `2^127` in `float32`), SSCM automatically switches to sequential logical-inner-dimension evaluation (`0 .. K - 1`) without splitting across `vstack` partitions or separating `Z` from `Offset`.
    - **2D CPU sparse operand widening & target-precision evaluation:** CPU sparse operands must be 2D `scipy.sparse` matrices/arrays (`1D` sparse arrays raise `ValueError`; sparse operands passed to `DeviceSSCMMatrix @` raise `TypeError` directing callers to `to_cpu()`). Stored slots widen to `float64` **before** sorting indices and summing duplicate coordinates (preventing narrow-integer wraparound such as `uint8(200) + uint8(100) -> 44`). Each coalesced entry is then evaluated in the product's target floating-point precision (`float32` when both operands are `float32` or `dtype=np.float32`, else `float64`), so a coalesced entry exceeding `finfo(float32).max` overflows to `±Inf` in `float32` products and stays finite when `dtype=np.float64` is requested. Explicit sparse multiplication output `dtype=` is restricted to `{float32, float64}`.

### Tiny-Divisor (`|d| <= 2^-1024`) Split Scaling

Dividing `X / d` converts division into lazy multiplication by the reciprocal. For subnormal IEEE-754 `binary64` divisors with `0 < |d| <= 2^-1024` (down to `2^-1074`), `1.0 / d` exceeds `DBL_MAX` (`~1.7977e308`) and would prematurely overflow to `+-Inf` even if `X` was already scaled down (e.g. `(X * 1e-300) / 1e-310`).

SSCM detects `0 < |d| <= 2^-1024` and decomposes `X / d` into two finite ordered scales:

```text
X / d  -->  (X * 2^54) * (2^-54 / d)
```

Both `2^54` and `2^-54 / d` are finite normal `float64` numbers across the entire `binary64` subnormal range.

### Power-of-2 Exponent Rebalancing on Scaled Offsets

When scaling a structured additive offset (`LowRankOffset(u, v)` or `GroupOffset(group_id, table, row_scale)`), SSCM multiplies the target factor under `np.errstate(over="raise", under="raise")`:

- If multiplying one factor overflows `DBL_MAX` or underflows to `0` (including mixed-magnitude vectors such as `[[1.0], [2**-60]] * 1e300`), SSCM computes the min/max finite binary exponent interval via `np.frexp` and transfers `2**shift` between the two factors via `np.ldexp`, preserving `DictVec` dictionary encoding on `GroupOffset.row_scale` in `O(n_dict)`.
- Genuine IEEE-754 underflow across the full entry product (such as `(1e-200) ** 3 -> 0.0`) flushes cleanly to `+0.0`, while genuine product overflow raises `OverflowError("Cannot represent the scaled lazy offset factors in float64")`.
- By contrast, genuine elementwise floating-point overflow in Layer-1 arithmetic produces `+-Inf`, and invalid arithmetic (such as `0.0 * Inf`) produces `NaN` according to IEEE-754.

### Conservative Finiteness Check (`X.guarantees_finite_values`)

`X.guarantees_finite_values` propagates a closed signed interval starting from `[0, 4,294,967,295]` through every operation in `phi_core`, `r_post`, `c_post`, `Offset`, and the output dtype's finite range (`finfo(float32)` or `finfo(float64)`), returning `True` in `O(n_ops)` time without decoding matrix payloads when every materialized entry is guaranteed to be finite.

---

## 7. Elementary Function ULP & Matrix-Multiply Error Bounds

All numerical accuracy bounds are versioned in `verify/numerical_contract.json` and enforced identically by the 128-bit MPFR C audit (`verify/diff_pbt/vmath_mpfr_accuracy.c`) and Python contract suite (`tests/test_verification_contracts.py`):

| Operation & Precision | Scope | Max Fractional ULP (`|y_hat - f(x)| / ulp(RN(f(x)))`) | Max Integer ULP (`|bits(y_hat) - bits(RN(f(x)))|`) |
|---|---|---:|---:|
| `log1p` (`float64`, `z >= 0`) | `vmath` & public `np.log1p(X)` | `<= 1.10` | `<= 1` |
| `log1p` (`float64`, `-1 < z < 0`) | `vmath` & public `np.log1p(X)` | `<= 1.15` | `<= 1` |
| `expm1` (`float64`) | `vmath` & public `np.expm1(X)` | `<= 1.10` | `<= 1` |
| `pow` (`float64`, `|p log2(x)| <= 64` / `|p log2(x)| > 64`) | `vmath` & public `X ** p` | `<= 1.50` / `<= 2.00` | `<= 1` / `<= 2` |
| `arcsinh` (`float64`) | `vmath` & public `np.arcsinh(X)` | `<= 2.00` | `<= 2` |
| `sqrt`, `clip`, `>`, `abs`, `sign`, `floor`, `ceil`, `rint`, `trunc` | All `float32` & `float64` views | `0.0` (exact) | `0` |
| `log1p` / `expm1` (`float32`, exhaustive `2^32`) | Scalar `vmath` & fused `scale_log1p_u32_f32` | `< 1.50` | `<= 1` |
| `arcsinh` (`float32`, exhaustive `2^32`) | Public `f64 -> f32` view / C scalar helper | `< 1.50` / `< 2.00` | `<= 1` / `<= 2` |

- **Normal-band matrix-multiply forward bound:** For finite normal products with `k = max(nnz_axis, 1)` contributing nonzeros, `s = int(has_r_post) + int(has_c_post) in {0, 1, 2}` active post-core scale stages, and `(k + s) * u < 1` (`u = 2^-53` for `float64`, `2^-24` for `float32`), each core inner product obeys Higham's bound `|y_hat_core - y_core| <= gamma_{k + s} * sum(|a_hat_t| * |b_t|) + (1 + gamma_{k + s}) * sum(|a_hat_t - a_t| * |b_t|)` with `gamma_m = (m * u) / (1 - m * u)`. When an additive `Offset` is attached, `|y_hat - (y_core + y_off)| <= (1 + u) * |y_hat_core - y_core| + (1 + u) * |y_hat_off - y_off| + u * (|y_core| + |y_off|)`.
