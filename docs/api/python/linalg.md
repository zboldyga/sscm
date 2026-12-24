# Sparse Linear Algebra (`sscm.linalg`)

Offset-aware principal component analysis (`pca`), exact unmaterialized Gram accumulation (`gram_matrix`), SciPy `LinearOperator` wrapping (`as_linear_operator`), and C11 Gustavson sparse-by-sparse matrix multiplication (`spgemm`) operating directly on compressed [`SSCMMatrix`](./matrix.md) tiles.

- All routines respect [`decode_limit`](./runtime.md) and coordinate SSCM's C11 worker pool with BLAS thread limits (`threadpoolctl`) to prevent `2x` thread oversubscription.

---

::: sscm.linalg
    options:
      members: false

---

::: sscm.linalg.pca

---

::: sscm.linalg.PCAResult

---

::: sscm.linalg.gram_matrix

---

::: sscm.linalg.as_linear_operator

---

::: sscm.linalg.spgemm

---

::: sscm.linalg.GramDtype
