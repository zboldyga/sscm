"""Offset-aware compressed PCA and linear operators (`sscm.linalg`).

Computes exact principal components directly on compressed `SSCMMatrix` (including lazy `phi_core`,
`r_post`/`c_post`, `LowRankOffset`, and `GroupOffset`) without ever calling `.toarray()` or exceeding
`decode_limit`. Coordinates C worker pool and BLAS thread counts to prevent `2x` thread oversubscription.
"""

from __future__ import annotations

from contextlib import contextmanager
from dataclasses import dataclass
from typing import Any, Literal

import numpy as np
import scipy.linalg
import scipy.linalg.blas as sp_blas
import scipy.sparse as sp
from scipy.sparse.linalg import LinearOperator, svds

from . import _memory
from ._lib import M
from ._matrix import SSCMMatrix
from ._threads import get_num_threads
from ._transforms import TransformPipeline

GramDtype = Literal["auto", "float32", "float64"]


@contextmanager
def _blas_thread_cap(nthreads: int):
    try:
        from threadpoolctl import threadpool_limits
    except ImportError:
        yield
        return
    with threadpool_limits(limits=max(1, int(nthreads)), user_api="blas"):
        yield


@dataclass(frozen=True)
class PCAResult:
    """Result of `sscm.linalg.pca(X, n_components, ...)`."""

    X_pca: np.ndarray  # [N, k]
    components: np.ndarray  # [k, G]
    variance: np.ndarray  # [k]
    variance_ratio: np.ndarray  # [k]
    singular_values: np.ndarray  # [k]
    mean: np.ndarray | None  # [G] if zero_center else None
    solver: str = "covariance_eigh"

    def __iter__(self):
        yield self.X_pca
        yield self.components
        yield self.variance
        yield self.variance_ratio


def _svd_flip(u: np.ndarray, vt: np.ndarray, *, u_based_decision: bool = False) -> tuple[np.ndarray, np.ndarray]:
    """Deterministic sign canonicalization matching scikit-learn / Scanpy (`u_based_decision=False` -> `vt` rows)."""
    if u_based_decision:
        max_abs_cols = np.argmax(np.abs(u), axis=0)
        signs = np.sign(u[max_abs_cols, np.arange(u.shape[1])])
    else:
        max_abs_rows = np.argmax(np.abs(vt), axis=1)
        signs = np.sign(vt[np.arange(vt.shape[0]), max_abs_rows])
    signs[signs == 0] = 1.0
    return u * signs[None, :], vt * signs[:, None]


def _gram_layer1_single(
    sub: SSCMMatrix,
    *,
    prefer_f32_syrk: bool,
    force_f32_syrk: bool = False,
    force_f64_syrk: bool = False,
) -> tuple[np.ndarray, np.ndarray]:
    """Compute `(Z.T @ Z, col_sum_Z)` (`float64[G, G]`, `float64[G]`) for single-pipeline un-transposed `sub`."""
    assert not sub._T and sub._multi is None
    nr, G = sub._base_rows, sub._base_cols
    gram = np.zeros((G, G), dtype=np.float64)
    col_sum = np.zeros(G, dtype=np.float64)
    if nr == 0 or G == 0:
        return gram, col_sum

    nt = get_num_threads()
    mv_sub = int(sub._store.max_value)
    z_pipe = (
        TransformPipeline(sub._pipe.ops, sub._pipe.r_post, sub._pipe.c_post, None, sub._pipe.dtype)
        ._materialize_quantization(max_value=mv_sub)
        .with_dtype(np.dtype("float64"), max_value=mv_sub)
    )
    cv = z_pipe.build_core_view(
        sub._store.core, nr, G, sub._row_idx, sub._col_idx, force_f64=True, max_value=mv_sub
    )

    # Estimate submatrix density from stored `col_nnz` (`O(G)`) or <= 512 stride-sampled rows
    z_only = SSCMMatrix._from_parts(sub._store, z_pipe, row_idx=sub._row_idx, col_idx=sub._col_idx)
    if sub._row_idx is None and sub._store.col_nnz_exact:
        cn = sub._store.col_nnz
        est_nnz = int(cn.sum()) if sub._col_idx is None else int(cn[sub._col_idx].sum())
    else:
        stride_d = max(1, nr // 512)
        samp_d = z_only[::stride_d]
        est_nnz = round(float(samp_d.axis_nnz(axis=1).sum()) * (nr / max(samp_d.shape[0], 1)))
    density = est_nnz / max(nr * G, 1)

    budget = _memory.chunk_bytes(128 << 20)
    f32_thr = 0.03 if G <= 4096 else 0.12
    f64_thr = 0.04 if G <= 4096 else 0.20

    if force_f32_syrk or (prefer_f32_syrk and density >= f32_thr):
        # Shifted float32 panel decode (`M.to_dense` + in-place shift) + BLAS `ssyrk` + exact float64 unshifting!
        accum_cs = np.zeros(G, dtype=np.float64)
        M.reduce(cv, nz_only=False, nthreads=nt, col_sum=accum_cs)
        a_f32 = (accum_cs / nr).astype(np.float32)
        shift_f64 = a_f32.astype(np.float64)

        step = max(128, min(nr, budget // max(G * 4, 1)))
        c_f32 = np.zeros((G, G), dtype=np.float32, order="F")
        panel_buf = np.empty((step, G), dtype=np.float32)

        with _blas_thread_cap(nt):
            for r0 in range(0, nr, step):
                r1 = min(r0 + step, nr)
                cur_n = r1 - r0
                p_view = panel_buf if cur_n == step else panel_buf[:cur_n]
                sub_cv = z_only[r0:r1]._core_view(force_f64=True)
                M.to_dense(sub_cv, p_view, M.OK_F32, False, nt)
                p_view -= a_f32
                c_f32 = sp_blas.ssyrk(1.0, p_view.T, beta=1.0, c=c_f32, trans=0, lower=0, overwrite_c=1)

        gs = c_f32.astype(np.float64)
        iu_lo = np.tril_indices(G, -1)
        gs[iu_lo] = gs.T[iu_lo]
        gram = (
            gs
            + np.outer(accum_cs, shift_f64)
            + np.outer(shift_f64, accum_cs)
            - float(nr) * np.outer(shift_f64, shift_f64)
        )
        return gram, accum_cs

    if force_f64_syrk or density >= f64_thr:
        # High-density float64 panel decode + BLAS `dsyrk` (accumulating exact `col_sum` from panels in 1 pass)
        step = max(128, min(nr, budget // max(G * 8, 1)))
        c_f64 = np.zeros((G, G), dtype=np.float64, order="F")
        p64_buf = np.empty((step, G), dtype=np.float64)
        with _blas_thread_cap(nt):
            for r0 in range(0, nr, step):
                r1 = min(r0 + step, nr)
                cur_n = r1 - r0
                sub_z = z_only[r0:r1]
                sub_cv = sub_z._core_view(force_f64=True)
                p64 = p64_buf if cur_n == step else p64_buf[:cur_n]
                M.to_dense(sub_cv, p64, M.OK_F64, False, nt)
                col_sum += p64.sum(axis=0)
                c_f64 = sp_blas.dsyrk(1.0, p64.T, beta=1.0, c=c_f64, trans=0, lower=0, overwrite_c=1)
        iu_lo = np.tril_indices(G, -1)
        c_f64[iu_lo] = c_f64.T[iu_lo]
        return np.asarray(c_f64, order="C"), col_sum

    # Sparse float64 path (`density < f64_thr`): bounded CSR row chunks + parallel C `M.gram_csr`!
    M.reduce(cv, nz_only=False, nthreads=nt, col_sum=col_sum)
    for r0, r1 in z_only.chunk_ranges(axis=0):
        sub_z = z_only[r0:r1]
        sub_cv = sub_z._core_view(force_f64=True)
        nz_only = z_pipe.eval_mode != M.EVAL_RAW
        ip = np.empty((r1 - r0) + 1, dtype=np.int64)
        nnz_c = int(M.to_csr_indptr(sub_cv, nz_only, nt, ip))
        if nnz_c == 0:
            continue
        idx = np.empty(nnz_c, dtype=np.int32)
        dat = np.empty(nnz_c, dtype=np.float64)
        M.to_csr_fill(sub_cv, nz_only, ip, idx, 0, dat, M.OK_F64, nt)
        M.gram_csr(r1 - r0, G, ip, idx, dat, False, nt, gram)

    return gram, col_sum


def _as_f64_stats_matrix(X: SSCMMatrix) -> SSCMMatrix:
    """Return a `float64`-evaluating view of `X` preserving any explicit `float32` pipeline quantization."""
    if X.dtype == np.dtype("float64") or X.is_raw:
        return X.astype(np.float64)
    if X._multi is not None:
        return X.astype(np.float64)
    mv = int(X._store.max_value)
    p64 = X._pipe._materialize_quantization(max_value=mv).with_dtype(np.dtype("float64"), max_value=mv)
    return SSCMMatrix._from_parts(X._store, p64, row_idx=X._row_idx, col_idx=X._col_idx, transposed=X._T)


def _gram_matrix_with_scale(
    X: SSCMMatrix,
    *,
    gram_dtype: GramDtype = "auto",
    prefer_f32_syrk: bool | None = None,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Compute `(X.T @ X, X.sum(axis=0), diag_energy_bound)` without materializing `N x G`."""
    if gram_dtype not in ("auto", "float32", "float64"):
        raise ValueError(f"gram_dtype must be 'auto', 'float32', or 'float64', got {gram_dtype!r}")
    if X._T:
        raise ValueError("gram_matrix expects observations on rows (pass un-transposed SSCMMatrix)")
    R, G = X.shape
    total_gram = np.zeros((G, G), dtype=np.float64)
    total_cs = np.zeros(G, dtype=np.float64)
    scale_diag = np.zeros(G, dtype=np.float64)
    if R == 0 or G == 0:
        return total_gram, total_cs, scale_diag

    force_f32 = False
    if prefer_f32_syrk is not None:
        use_f32 = bool(prefer_f32_syrk)
    elif gram_dtype == "float32":
        use_f32 = True
        force_f32 = True
    elif gram_dtype == "float64":
        use_f32 = False
    else:
        use_f32 = X.dtype == np.dtype("float32")

    for sub, _ in X._iter_partitions():
        g_z, cs_z = _gram_layer1_single(sub, prefer_f32_syrk=use_f32, force_f32_syrk=force_f32)
        scale_diag += np.abs(np.diag(g_z))
        if sub._pipe.offset is not None:
            off = sub._pipe.offset
            cs_z = cs_z + off.col_sums()
            z_only = SSCMMatrix._from_parts(
                sub._store,
                TransformPipeline(sub._pipe.ops, sub._pipe.r_post, sub._pipe.c_post, None, np.dtype("float64")),
                row_idx=sub._row_idx,
                col_idx=sub._col_idx,
            )
            g_off = off.gram_terms(
                z_only._layer1_rmatmul,
                lambda gid, B, rs, _z=z_only: X._layer1_group_col_sums(_z, gid, B, rs),
            )
            scale_diag += np.abs(np.diag(g_off))
            g_z = g_z + g_off
        total_gram += g_z
        total_cs += cs_z

    total_gram = 0.5 * (total_gram + total_gram.T)
    scale_diag = np.maximum(scale_diag, np.abs(np.diag(total_gram)))
    return total_gram, total_cs, scale_diag


def gram_matrix(
    X: SSCMMatrix,
    *,
    gram_dtype: GramDtype = "auto",
    prefer_f32_syrk: bool | None = None,
) -> tuple[np.ndarray, np.ndarray]:
    """Compute `(X.T @ X, X.sum(axis=0))` (`float64[G, G]`, `float64[G]`) without materializing `N x G`.

    Parameters
    ----------
    gram_dtype
        `"auto"` (default) uses shifted `float32` `ssyrk` when `X.dtype == float32` (at non-trivial density)
        and `float64` `dsyrk` / `gram_csr` when `X.dtype == float64`.
        `"float64"` forces exact `float64` `dsyrk` / `gram_csr` even on a `float32` view.
        `"float32"` forces shifted `float32` `ssyrk`.
    """
    total_gram, total_cs, _ = _gram_matrix_with_scale(
        X, gram_dtype=gram_dtype, prefer_f32_syrk=prefer_f32_syrk
    )
    return total_gram, total_cs


def _refine_centered_col_means(X_f64: SSCMMatrix, cols: np.ndarray, mu0: np.ndarray) -> np.ndarray:
    """Two-pass Sterbenz-centered mean refinement on `X_f64[:, cols]` in bounded row chunks."""
    N = X_f64.shape[0]
    nb = len(cols)
    if N == 0 or nb == 0:
        return mu0.copy()
    sub_b = X_f64[:, cols]
    step_r = max(128, min(N, _memory.chunk_bytes(32 << 20) // max(nb * 8, 1)))
    mu = np.where(np.isfinite(mu0), mu0, 0.0).astype(np.float64, copy=True)
    s1 = np.zeros(nb, dtype=np.float64)
    for r0 in range(0, N, step_r):
        r1 = min(r0 + step_r, N)
        blk = np.asarray(sub_b[r0:r1].toarray(), dtype=np.float64)
        s1 += (blk - mu[None, :]).sum(axis=0)
    return mu + s1 / float(N)


def _centered_matmul_split(
    X_f64: SSCMMatrix,
    V: np.ndarray,
    col_mean: np.ndarray,
    bad_cols: np.ndarray,
    good_cols: np.ndarray,
) -> np.ndarray:
    """Compute `(X_f64 - 1 * col_mean^T) @ V` avoiding cancellation on high-baseline `bad_cols`."""
    v64 = np.asarray(V, dtype=np.float64)
    is_1d = v64.ndim == 1
    v2 = v64.reshape(-1, 1) if is_1d else v64
    N = X_f64.shape[0]
    k = v2.shape[1]
    if len(bad_cols) == 0:
        y = np.asarray(X_f64 @ v2, dtype=np.float64) - (col_mean @ v2)[None, :]
        return y[:, 0] if is_1d else y

    if len(good_cols) > 0:
        vg = v2[good_cols, :]
        y = np.asarray(X_f64[:, good_cols] @ vg, dtype=np.float64) - (col_mean[good_cols] @ vg)[None, :]
    else:
        y = np.zeros((N, k), dtype=np.float64)

    vb = v2[bad_cols, :]
    mu_b = col_mean[bad_cols]
    sub_b = X_f64[:, bad_cols]
    step_r = max(128, min(N, _memory.chunk_bytes(32 << 20) // max(len(bad_cols) * 8, 1)))
    for r0 in range(0, N, step_r):
        r1 = min(r0 + step_r, N)
        blk = np.asarray(sub_b[r0:r1].toarray(), dtype=np.float64)
        blk -= mu_b[None, :]
        y[r0:r1, :] += blk @ vb
    return y[:, 0] if is_1d else y


def _centered_rmatmul_split(
    X_f64: SSCMMatrix,
    U: np.ndarray,
    col_mean: np.ndarray,
    bad_cols: np.ndarray,
    good_cols: np.ndarray,
) -> np.ndarray:
    """Compute `(X_f64 - 1 * col_mean^T)^T @ U` avoiding cancellation on high-baseline `bad_cols`."""
    u64 = np.asarray(U, dtype=np.float64)
    is_1d = u64.ndim == 1
    u2 = u64.reshape(-1, 1) if is_1d else u64
    N, G = X_f64.shape
    k = u2.shape[1]
    if len(bad_cols) == 0:
        z = np.asarray(X_f64.T @ u2, dtype=np.float64) - col_mean[:, None] * u2.sum(axis=0)[None, :]
        return z[:, 0] if is_1d else z

    z = np.zeros((G, k), dtype=np.float64)
    if len(good_cols) > 0:
        u_sum = u2.sum(axis=0)
        z[good_cols, :] = (
            np.asarray(X_f64[:, good_cols].T @ u2, dtype=np.float64)
            - col_mean[good_cols, None] * u_sum[None, :]
        )

    mu_b = col_mean[bad_cols]
    sub_b = X_f64[:, bad_cols]
    zb = np.zeros((len(bad_cols), k), dtype=np.float64)
    step_r = max(128, min(N, _memory.chunk_bytes(32 << 20) // max(len(bad_cols) * 8, 1)))
    for r0 in range(0, N, step_r):
        r1 = min(r0 + step_r, N)
        blk = np.asarray(sub_b[r0:r1].toarray(), dtype=np.float64)
        blk -= mu_b[None, :]
        zb += blk.T @ u2[r0:r1, :]
    z[bad_cols, :] = zb
    return z[:, 0] if is_1d else z


def as_linear_operator(
    X: SSCMMatrix,
    *,
    center: np.ndarray | None = None,
    _bad_cols: np.ndarray | None = None,
) -> LinearOperator:
    """Wrap `X` (optionally column-centered by `center[G]`) as a `scipy.sparse.linalg.LinearOperator`."""
    R, G = X.shape
    c_vec = None if center is None else np.asarray(center, dtype=np.float64).reshape(-1)
    if c_vec is not None and len(c_vec) != G:
        raise ValueError(f"center length {len(c_vec)} != {G}")

    bad_c = (
        np.empty(0, dtype=np.int64)
        if (c_vec is None or _bad_cols is None or len(_bad_cols) == 0)
        else np.asarray(_bad_cols, dtype=np.int64)
    )
    if len(bad_c) > 0:
        X_f64 = _as_f64_stats_matrix(X)
        mask_g = np.ones(G, dtype=bool)
        mask_g[bad_c] = False
        good_c = np.flatnonzero(mask_g)
        assert c_vec is not None

        def _matvec_s(v: np.ndarray) -> np.ndarray:
            return _centered_matmul_split(X_f64, v, c_vec, bad_c, good_c)

        def _rmatvec_s(u: np.ndarray) -> np.ndarray:
            return _centered_rmatmul_split(X_f64, u, c_vec, bad_c, good_c)

        return LinearOperator(
            shape=(R, G),
            matvec=_matvec_s,
            rmatvec=_rmatvec_s,
            matmat=_matvec_s,
            rmatmat=_rmatvec_s,
            dtype=np.dtype("float64"),
        )

    def _matvec(v: np.ndarray) -> np.ndarray:
        v64 = np.asarray(v, dtype=np.float64)
        y = np.asarray(X @ v64, dtype=np.float64)
        if c_vec is not None:
            shift = c_vec @ v64
            y = y - shift if v64.ndim == 1 else y - shift[None, :]
        return y

    def _rmatvec(u: np.ndarray) -> np.ndarray:
        u64 = np.asarray(u, dtype=np.float64)
        z = np.asarray(X.T @ u64, dtype=np.float64)
        if c_vec is not None:
            z = z - c_vec * float(u64.sum()) if u64.ndim == 1 else z - c_vec[:, None] * u64.sum(axis=0)[None, :]
        return z

    return LinearOperator(
        shape=(R, G),
        matvec=_matvec,
        rmatvec=_rmatvec,
        matmat=_matvec,
        rmatmat=_rmatvec,
        dtype=np.dtype("float64"),
    )


def pca(
    X: SSCMMatrix,
    n_components: int = 50,
    *,
    zero_center: bool = True,
    svd_solver: Literal["auto", "covariance_eigh", "arpack", "randomized"] = "auto",
    gram_dtype: GramDtype = "auto",
    random_state: int | np.random.Generator | None = 0,
    n_oversamples: int = 15,
    n_iter: int = 5,
    dtype: np.dtype | str | None = None,
) -> PCAResult:
    """Compute top `n_components` principal components directly on compressed `SSCMMatrix`.

    Parameters
    ----------
    X
        Input `(N, G)` `SSCMMatrix` (raw counts or lazily transformed with optional `Offset`).
    n_components
        Number of principal components (`1 <= n_components <= min(N, G)`).
    zero_center
        If `True` (default), implicitly center columns by their exact mean without densifying `X`.
    svd_solver
        `"auto"` selects `"covariance_eigh"` when `G <= 8192`, otherwise `"randomized"`.
    gram_dtype
        Precision policy for `"covariance_eigh"` Gram accumulation (`"auto"`, `"float32"`, or `"float64"`).
    """
    if gram_dtype not in ("auto", "float32", "float64"):
        raise ValueError(f"gram_dtype must be 'auto', 'float32', or 'float64', got {gram_dtype!r}")
    if not isinstance(X, SSCMMatrix):
        raise TypeError(f"sscm.linalg.pca expects an SSCMMatrix, got {type(X)!r}")
    if X._T:
        X = X.copy()

    N, G = X.shape
    max_k = min(N - (1 if zero_center and N > 1 else 0), G)
    k = int(n_components)
    if k < 1 or k > max(min(N, G), 0):
        raise ValueError(f"n_components={k} must be in [1, min(N, G)={min(N, G)}] for shape {X.shape}")
    if N < 2:
        raise ValueError(f"PCA requires at least 2 observations, got N={N}")

    out_dt = np.dtype(X.dtype if X.dtype in (np.float32, np.float64) else np.float64) if dtype is None else np.dtype(dtype)
    nt = get_num_threads()
    dof = float(N - 1)

    solver = ("covariance_eigh" if G <= 8192 else "randomized") if svd_solver == "auto" else svd_solver

    if solver == "covariance_eigh":
        gram, col_sum, scale_diag = _gram_matrix_with_scale(X, gram_dtype=gram_dtype)
        col_mean = col_sum / float(N)
        bad_cols = np.empty(0, dtype=np.int64)
        good_cols = np.arange(G, dtype=np.int64)
        X_f64: SSCMMatrix | None = None
        if zero_center:
            ss_raw = gram - float(N) * np.outer(col_mean, col_mean)
            ss_diag = np.diag(ss_raw)
            bad_mask = (scale_diag > 0.0) & (ss_diag <= 1e-3 * scale_diag)
            if bool(np.any(bad_mask)):
                X_f64 = _as_f64_stats_matrix(X)
                bad_cols = np.flatnonzero(bad_mask)
                good_cols = np.flatnonzero(~bad_mask)
                nb = len(bad_cols)
                ng = len(good_cols)
                col_mean = col_mean.copy()
                col_mean[bad_cols] = _refine_centered_col_means(X_f64, bad_cols, col_mean[bad_cols])
                budget = _memory.chunk_bytes(128 << 20)
                if ng > 0 and nb <= 64 and N * nb * 8 <= budget:
                    delta_b = np.asarray(X_f64[:, bad_cols].toarray(), dtype=np.float64)
                    delta_b -= col_mean[None, bad_cols]
                    delta_b -= delta_b.mean(axis=0, keepdims=True)
                    s_bb = delta_b.T @ delta_b
                    s_gb = (
                        np.asarray(X_f64[:, good_cols].T @ delta_b, dtype=np.float64)
                        - np.outer(col_mean[good_cols], delta_b.sum(axis=0))
                    )
                    ss_raw[np.ix_(bad_cols, bad_cols)] = s_bb
                    ss_raw[np.ix_(good_cols, bad_cols)] = s_gb
                    ss_raw[np.ix_(bad_cols, good_cols)] = s_gb.T
                    mat = ss_raw / dof
                else:
                    # Refine all column means and accumulate centered row panels via BLAS `dsyrk`
                    if ng > 0:
                        col_mean[good_cols] = _refine_centered_col_means(X_f64, good_cols, col_mean[good_cols])
                    step = max(128, min(N, budget // max(G * 8, 1)))
                    c_f64 = np.zeros((G, G), dtype=np.float64, order="F")
                    res_s1 = np.zeros(G, dtype=np.float64)
                    p_buf = np.empty((step, G), dtype=np.float64)
                    with _blas_thread_cap(nt):
                        for r0 in range(0, N, step):
                            r1 = min(r0 + step, N)
                            cur_n = r1 - r0
                            p_view = p_buf if cur_n == step else p_buf[:cur_n]
                            X_f64[r0:r1].toarray(out=p_view)
                            p_view -= col_mean[None, :]
                            res_s1 += p_view.sum(axis=0)
                            c_f64 = sp_blas.dsyrk(
                                1.0, p_view.T, beta=1.0, c=c_f64, trans=0, lower=0, overwrite_c=1
                            )
                    iu_lo = np.tril_indices(G, -1)
                    c_f64[iu_lo] = c_f64.T[iu_lo]
                    mat = (np.asarray(c_f64, order="C") - np.outer(res_s1, res_s1) / float(N)) / dof
                    bad_cols = np.arange(G, dtype=np.int64)
                    good_cols = np.empty(0, dtype=np.int64)
            else:
                mat = ss_raw / dof
            total_var = float(np.maximum(np.diag(mat), 0.0).sum())
        else:
            mat = gram / dof
            _, col_vars = X.mean_var(axis=0, correction=0)
            total_var = float(col_vars.sum())

        mat = 0.5 * (mat + mat.T)
        with _blas_thread_cap(nt):
            evals, evecs = scipy.linalg.eigh(mat, subset_by_index=(G - k, G - 1))

        evals = np.maximum(evals[::-1], 0.0)
        vt = evecs[:, ::-1].T.copy()  # [k, G]
        svals = np.sqrt(evals * dof)

        if zero_center and len(bad_cols) > 0:
            assert X_f64 is not None
            scores = _centered_matmul_split(X_f64, vt.T, col_mean, bad_cols, good_cols)
        else:
            scores = np.asarray(X @ vt.T, dtype=np.float64)
            if zero_center:
                scores -= (col_mean @ vt.T)[None, :]

        scores, vt = _svd_flip(scores, vt, u_based_decision=False)
        var = evals if zero_center else np.var(scores, axis=0, ddof=0)
        var_ratio = var / total_var if total_var > 0.0 else np.zeros_like(var)
        return PCAResult(
            X_pca=scores.astype(out_dt, copy=False),
            components=vt.astype(out_dt, copy=False),
            variance=var.astype(out_dt, copy=False),
            variance_ratio=var_ratio.astype(out_dt, copy=False),
            singular_values=svals.astype(out_dt, copy=False),
            mean=col_mean.astype(out_dt, copy=False) if zero_center else None,
            solver="covariance_eigh",
        )

    col_mean_exact, col_vars = X.mean_var(axis=0, correction=1 if zero_center else 0)
    total_var = float(col_vars.sum())
    bad_linop_cols: np.ndarray | None = None
    if zero_center:
        mean_sq = col_mean_exact * col_mean_exact
        bad_linop_mask = (mean_sq > 0.0) & (col_vars <= 1e-3 * mean_sq)
        if bool(np.any(bad_linop_mask)):
            bad_linop_cols = np.flatnonzero(bad_linop_mask)
    linop = as_linear_operator(X, center=col_mean_exact if zero_center else None, _bad_cols=bad_linop_cols)
    rng = (
        random_state
        if isinstance(random_state, (np.random.Generator, np.random.RandomState))
        else np.random.default_rng(random_state)
    )

    if solver == "arpack":
        if k >= min(N, G):
            raise ValueError(
                f"svd_solver='arpack' requires n_components < min(N, G) ({min(N, G)}); use 'covariance_eigh' or 'randomized'"
            )
        v0 = rng.standard_normal(min(N, G))
        with _blas_thread_cap(nt):
            u, svals, vt = svds(linop, k=k, v0=v0)
        order = np.argsort(svals)[::-1]
        u = u[:, order]
        svals = svals[order]
        vt = vt[order, :]
        u, vt = _svd_flip(u, vt, u_based_decision=False)
        scores = u * svals[None, :]
    elif solver == "randomized":
        l_sub = min(min(N, G), k + max(int(n_oversamples), 2))
        omega = rng.standard_normal((G, l_sub))
        with _blas_thread_cap(nt):
            y_proj = linop.matmat(omega)
            q_mat, _ = scipy.linalg.qr(y_proj, mode="economic")
            for _ in range(max(int(n_iter), 0)):
                z_proj = linop.rmatmat(q_mat)
                q_z, _ = scipy.linalg.qr(z_proj, mode="economic")
                y_proj = linop.matmat(q_z)
                q_mat, _ = scipy.linalg.qr(y_proj, mode="economic")
            b_small = linop.rmatmat(q_mat).T  # [l_sub, G]
            u_hat, svals_all, vt_all = scipy.linalg.svd(b_small, full_matrices=False)
        u = q_mat @ u_hat[:, :k]
        svals = svals_all[:k]
        vt = vt_all[:k, :]
        u, vt = _svd_flip(u, vt, u_based_decision=True)
        scores = u * svals[None, :]
    else:
        raise ValueError(
            f"Unknown svd_solver={svd_solver!r}; expected 'auto', 'covariance_eigh', 'arpack', or 'randomized'"
        )

    _ = max_k
    var = (svals * svals) / dof if zero_center else np.var(scores, axis=0, ddof=0)
    var_ratio = var / total_var if total_var > 0.0 else np.zeros_like(var)
    return PCAResult(
        X_pca=scores.astype(out_dt, copy=False),
        components=vt.astype(out_dt, copy=False),
        variance=var.astype(out_dt, copy=False),
        variance_ratio=var_ratio.astype(out_dt, copy=False),
        singular_values=svals.astype(out_dt, copy=False),
        mean=col_mean_exact.astype(out_dt, copy=False) if zero_center else None,
        solver=solver,
    )


def spgemm(
    a: SSCMMatrix | sp.spmatrix | sp.sparray,
    b: SSCMMatrix | sp.spmatrix | sp.sparray,
    *,
    dtype: Any = None,
) -> sp.csr_matrix:
    """Compute sparse × sparse product `a @ b` returning canonical sorted `scipy.sparse.csr_matrix`.

    Supports `SSCMMatrix @ spmatrix/sparray` and `spmatrix/sparray @ SSCMMatrix` directly from
    compressed SSCM tiles via C11 Gustavson sparse accumulators with zero `tocsr()` or dense `[R, K]`
    materialization.
    """
    if isinstance(a, SSCMMatrix) and sp.issparse(b):
        return a.matmul_sparse_csr(b, dtype=dtype)
    if sp.issparse(a) and isinstance(b, SSCMMatrix):
        return b.rmatmul_sparse_csr(a, dtype=dtype)
    if sp.issparse(a) and sp.issparse(b):
        res = (a @ b).tocsr()
        res.sort_indices()
        return res if dtype is None else res.astype(dtype, copy=False)
    raise TypeError(
        f"spgemm expects (SSCMMatrix, scipy.sparse) or (scipy.sparse, SSCMMatrix), got ({type(a)!r}, {type(b)!r})"
    )


__all__ = [
    "GramDtype",
    "PCAResult",
    "as_linear_operator",
    "gram_matrix",
    "pca",
    "spgemm",
]
