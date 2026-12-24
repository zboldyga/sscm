# Lazy Transforms & Offsets

Every [`SSCMMatrix`](./matrix.md) maintains lazy elementwise arithmetic and structured dense shifts in canonical two-layer normal form without allocating an `N x G` dense buffer:

```text
Y = Diag(r_post) * phi_core(X) * Diag(c_post) + Offset
```

---

## Layer 1: Zero-Preserving `phi_core` Pipelines & Post-Core Scales

Layer-1 operations satisfy `op(0) == 0` and execute inside C11/SIMD (`val_eval.h`) and CUDA/HIP (`kernels.cu`) kernels on stored nonzeros in the **exact floating-point order written** (up to `32` chained operations in `phi_core`; see [**Dtypes & Numerical Semantics**](../../concepts/dtypes-and-numerics.md#6-lazy-transforms-offsets-spmmrspmm-ieee-754-semantics)):

| Category | Expressions / `SSCMMatrix` Methods | Evaluation Tier Impact |
|---|---|---|
| **Scalar & row scaling** | `X * alpha`, `X / alpha`, `X * r[:, None]`, `X.multiply(...)`, `-X` | Stays in `TIER_FAST_LUT` (per-row `< 64` lookup table); trailing row scale hoists into `r_post`. Low-cardinality row vectors (`>= 512` rows) automatically compress into `SSCMSV01` direct-addressable dictionary vectors. |
| **Column scaling** | `X * c[None, :]`, `X * c_1d`, `X / c_1d` | Trailing column scale hoists into `c_post` while keeping `phi_core` in `TIER_FAST_LUT`. If a nonlinear op is applied *after* a column scale (e.g. `np.log1p(X * c)`), `phi_core` switches to `TIER_INLINE` to preserve exact nonlinear semantics. |
| **Logarithms, exponentials & roots** | `X.log1p(base=None)`, `np.log1p(X)`, `X.expm1(base=None)`, `np.expm1(X)`, `X.sqrt()`, `np.sqrt(X)`, `X.arcsinh()`, `np.arcsinh(X)` | Evaluated via 0-ULP cross-ISA `vmath.h` kernels (`base=2` and `base=10` supported natively on `log1p` / `expm1`). |
| **Powers & clipping** | `X ** p`, `X.power(p)` (`p > 0`), `X.clip(a_min, a_max)` (`a_min <= 0 <= a_max`) | Preserves structural zeros (`0 ** p == 0`, `clip(0, lo, hi) == 0`). Consecutive clips fold into `[max(lo1, lo2), min(hi1, hi2)]`. |
| **Rounding & sign** | `X.abs()`, `X.sign()`, `X.floor()`, `X.ceil()`, `X.rint()`, `X.trunc()` (and corresponding `np.*` ufuncs) | Zero-preserving elementwise rounding and sign extraction. |
| **Threshold masks** | `X > thr` (`thr >= 0`, scalar or `(N, 1)` row vector), `X >= thr` (`thr > 0`), `X != 0` | Produces a lazy boolean `SSCMMatrix` (`dtype=bool`) when no additive `Offset` is attached. |

---

## Layer 2: Structured Additive Offsets

Adding or subtracting a scalar, row vector `(N, 1)`, column vector `(G,)` / `(1, G)`, [`LowRankOffset`](#sscm.LowRankOffset), or [`GroupOffset`](#sscm.GroupOffset) attaches a structured Layer-2 `Offset` evaluated algebraically across `@` (`SpMM` / `rSpMM`), `sum`, `mean`, `mean_var`, `var`, [`sscm.linalg.gram_matrix`](./linalg.md), and [`sscm.linalg.pca`](./linalg.md) without densifying `N x G`.

- Two `LowRankOffset` terms merge automatically (folding constant-across-row or constant-across-column rank-1 shifts in place without growing rank).
- Adding a global column shift to an unscaled `GroupOffset` folds directly into `GroupOffset.table`.
- Combining a general `LowRankOffset` with a `GroupOffset` forms a [`CompositeOffset`](#sscm.CompositeOffset) with exact pairwise cross-terms.
- Scaling an offset rebalances powers of two (`ldexp`) between its factors when a single factor would overflow or underflow `float64`, raising `OverflowError` only if the product itself cannot be represented.

```python
import numpy as np
import sscm

# Implicit column centering without densifying X:
col_means = X_norm.mean(axis=0)
X_centered = X_norm - col_means  # attaches rank-1 LowRankOffset

# Per-batch background subtraction via GroupOffset:
batch_ids = np.zeros(X_norm.shape[0], dtype=np.int32)
batch_means = np.zeros((1, X_norm.shape[1]), dtype=np.float64)
X_debatched = X_norm.add_group_offset(batch_ids, batch_means, subtract=True)
```

---

::: sscm.LowRankOffset

---

::: sscm.GroupOffset

---

::: sscm.CompositeOffset
