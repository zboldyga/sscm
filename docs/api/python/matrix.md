# Matrices & Stores

Core in-memory matrix, compressed store, stacking, token-batch, and codec-preset types exported at the top level of `sscm`.

- [`SSCMMatrix`](#sscm.SSCMMatrix) wraps an immutable `uint32` [`Store`](#sscm.Store) with zero-copy 2D slice/permutation views, `.T` transposition, explicit `.astype(...)` output types, and canonical two-layer lazy transformations (`Diag(r_post) * phi_core(X) * Diag(c_post) + Offset`).
- See [**Dtypes & Numerical Semantics**](../../concepts/dtypes-and-numerics.md) for count validation, duplicate coordinate summation, and IEEE-754 arithmetic rules, and [**Binary Format Specification**](../../spec/format.md) for the underlying `SSCMDAT\x01` / `SSCMAUX\x01` wire format.

---

::: sscm.SSCMMatrix
    options:
      inherited_members: true

---

::: sscm.Store

---

::: sscm.vstack

---

::: sscm.hstack

---

::: sscm.TokenBatch

---

::: sscm.CodecPreset
