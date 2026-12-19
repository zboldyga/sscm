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
    z_pipe = TransformPipeline(
        sub._pipe.ops, sub._pipe.r_post, sub._pipe.c_post, None, sub._pipe.dtype
    )._materialize_quantization().with_dtype(np.dtype("float64"))
    cv = z_pipe.build_core_view(sub._store.core, nr, G, sub._row_idx, sub._col_idx, force_f64=True)

    # Estimate submatrix density from stored `gene_nnz` (`O(G)`) or <= 512 stride-sampled rows
    z_only = SSCMMatrix._from_parts(sub._store, z_pipe, row_idx=sub._row_idx, col_idx=sub._col_idx)
    if sub._row_idx is None and sub._store.gene_nnz_exact:
        gn = sub._store.gene_nnz
        est_nnz = int(gn.sum()) if sub._col_idx is None else int(gn[sub._col_idx].sum())
    else:
        stride_d = max(1, nr // 512)
        samp_d = z_only[::stride_d]
        est_nnz = int(round(float(samp_d.axis_nnz(axis=1).sum()) * (nr / max(samp_d.shape[0], 1))))
    density = est_nnz / max(nr * G, 1)

    budget = _memory.chunk_bytes(128 << 20)
    f32_thr = 0.03 if G <= 4096 else 0.12
    f64_thr = 0.04 if G <= 4096 else 0.20

    if force_f32_syrk or (prefer_f32_syrk and density >= f32_thr):
        # Shifted float32 panel decode (`M.dense_f32_shifted`) + BLAS `ssyrk` + exact float64 unshifting!
        if nr <= 1024:
            M.reduce(cv, nz_only=False, nthreads=nt, col_sum=col_sum)
            a_f32 = (col_sum / nr).astype(np.float32)
        else:
            stride_s = max(1, nr // 1024)
            samp_z = z_only[::stride_s]
            samp_cs = np.zeros(G, dtype=np.float64)
            M.reduce(samp_z._core_view(force_f64=True), nz_only=False, nthreads=nt, col_sum=samp_cs)
            a_f32 = (samp_cs / max(samp_z.shape[0], 1)).astype(np.float32)
        shift_f64 = a_f32.astype(np.float64)

        step = max(128, min(nr, budget // max(G * 4, 1)))
        c_f32 = np.zeros((G, G), dtype=np.float32, order="F")
        accum_cs = np.zeros(G, dtype=np.float64)
        panel_buf = np.empty((step, G), dtype=np.float32)

        with _blas_thread_cap(nt):
            for r0 in range(0, nr, step):
                r1 = min(r0 + step, nr)
                cur_n = r1 - r0
                p_view = panel_buf if cur_n == step else panel_buf[:cur_n]
                M.dense_f32_shifted(cv, r0, r1, shift_f64, nt, p_view, accum_cs)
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
    if gram_dtype not in ("auto", "float32", "float64"):
        raise ValueError(f"gram_dtype must be 'auto', 'float32', or 'float64', got {gram_dtype!r}")
    if X._T:
        raise ValueError("gram_matrix expects observations on rows (pass un-transposed SSCMMatrix)")
    R, G = X.shape
    total_gram = np.zeros((G, G), dtype=np.float64)
    total_cs = np.zeros(G, dtype=np.float64)
    if R == 0 or G == 0:
        return total_gram, total_cs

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
        if sub._pipe.offset is not None:
            off = sub._pipe.offset
            cs_z = cs_z + off.col_sums()
            z_only = SSCMMatrix._from_parts(
                sub._store,
                TransformPipeline(sub._pipe.ops, sub._pipe.r_post, sub._pipe.c_post, None, np.dtype("float64")),
                row_idx=sub._row_idx,
                col_idx=sub._col_idx,
            )
            g_z = g_z + off.gram_terms(
                z_only._layer1_rmatmul,
                lambda gid, B, rs, _z=z_only: X._layer1_group_col_sums(_z, gid, B, rs),
            )
        total_gram += g_z
        total_cs += cs_z

    total_gram = 0.5 * (total_gram + total_gram.T)
    return total_gram, total_cs


def as_linear_operator(X: SSCMMatrix, *, center: np.ndarray | None = None) -> LinearOperator:
    """Wrap `X` (optionally column-centered by `center[G]`) as a `scipy.sparse.linalg.LinearOperator`."""
    R, G = X.shape
    c_vec = None if center is None else np.asarray(center, dtype=np.float64).reshape(-1)
    if c_vec is not None and len(c_vec) != G:
        raise ValueError(f"center length {len(c_vec)} != {G}")

    def _matvec(v: np.ndarray) -> np.ndarray:
        v64 = np.asarray(v, dtype=np.float64)
        y = np.asarray(X @ v64, dtype=np.float64)
        if c_vec is not None:
            shift = c_vec @ v64
            if v64.ndim == 1:
                y = y - shift
            else:
                y = y - shift[None, :]
        return y

    def _rmatvec(u: np.ndarray) -> np.ndarray:
        u64 = np.asarray(u, dtype=np.float64)
        z = np.asarray(X.T @ u64, dtype=np.float64)
        if c_vec is not None:
            if u64.ndim == 1:
                z = z - c_vec * float(u64.sum())
            else:
                z = z - c_vec[:, None] * u64.sum(axis=0)[None, :]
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

    solver = svd_solver
    if solver == "auto":
        if G <= 8192:
            solver = "covariance_eigh"
        else:
            solver = "randomized"

    if solver == "covariance_eigh":
        gram, col_sum = gram_matrix(X, gram_dtype=gram_dtype)
        col_mean = col_sum / float(N)
        if zero_center:
            mat = (gram - float(N) * np.outer(col_mean, col_mean)) / dof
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
    linop = as_linear_operator(X, center=col_mean_exact if zero_center else None)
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


def _prepare_spatial_graph(
    W: sp.spmatrix | sp.sparray,
    n_obs: int,
    *,
    row_normalize: bool = False,
) -> sp.csr_matrix:
    if not sp.issparse(W):
        raise TypeError(f"Expected a scipy.sparse spatial weights matrix W, got {type(W)!r}")
    if W.shape != (n_obs, n_obs):
        raise ValueError(f"Spatial weights matrix W shape {W.shape} must match (n_obs, n_obs)=({n_obs}, {n_obs})")
    w_csr = sp.csr_matrix(W)
    if not w_csr.has_canonical_format:
        w_csr = w_csr.copy()
        w_csr.sum_duplicates()
    if row_normalize and w_csr.nnz > 0:
        row_sums = np.asarray(w_csr.sum(axis=1), dtype=np.float64).ravel()
        inv = np.where(row_sums != 0.0, 1.0 / np.where(row_sums != 0.0, row_sums, 1.0), 0.0)
        counts = np.diff(w_csr.indptr)
        w_dat = w_csr.data.astype(np.float64, copy=True) * np.repeat(inv, counts)
        w_csr = sp.csr_matrix((w_dat, w_csr.indices.copy(), w_csr.indptr.copy()), shape=w_csr.shape)
    return w_csr


def spatial_lag(
    X: SSCMMatrix,
    W: sp.spmatrix | sp.sparray,
    *,
    row_normalize: bool = False,
    dense: bool = False,
    dtype: Any = None,
) -> sp.csr_matrix | np.ndarray:
    """Compute spatial lag `W @ X` (`[N, G]`) directly on compressed `SSCMMatrix`."""
    if not isinstance(X, SSCMMatrix):
        raise TypeError(f"spatial_lag expects X to be an SSCMMatrix, got {type(X)!r}")
    w_csr = _prepare_spatial_graph(W, X.shape[0], row_normalize=row_normalize)
    return X.rmatmul_sparse(w_csr, dense=dense, dtype=dtype)


def _tile_grouped_col_slabs(
    X: SSCMMatrix,
    b_max: int,
    *,
    max_slab_nnz: int | None = None,
    hard_slab_nnz: int | None = None,
) -> list[tuple[np.ndarray, np.ndarray]]:
    """Partition `0..G-1` into slabs `(out_positions, col_selector)` aligned to SSCM Tile Columns.

    Whole Tile Columns are greedily coalesced up to `b_max` columns (and optional `max_slab_nnz`
    expected nonzeros for L3 residency), so every compressed Tile Column is decoded at most once
    across the full Moran's I pass while minimizing `O(N + W.nnz)` per-slab graph passes.
    """
    G = X.shape[1]
    if X._T or X._multi is not None or G == 0:
        return [(np.arange(c0, min(c0 + b_max, G), dtype=np.int64), np.arange(c0, min(c0 + b_max, G), dtype=np.int64)) for c0 in range(0, G, b_max)]

    st = X._store
    cuts = st.tile_col_cuts
    col_nnz_st = st.col_nnz_stored if st.gene_nnz_exact else None
    row_frac = 1.0 if X._row_idx is None else min(1.0, len(X._row_idx) / max(st.n_rows, 1))

    tile_buckets: list[tuple[np.ndarray, int]] = []
    if X._col_idx is None:
        sos = st.src_of_stored
        for s in range(st.n_tile_cols):
            lo, hi = int(cuts[s]), int(cuts[s + 1])
            if lo >= hi:
                continue
            cols_s = np.ascontiguousarray(sos[lo:hi], dtype=np.int64)
            est_nnz = (
                int(col_nnz_st[lo:hi].sum() * row_frac)
                if col_nnz_st is not None
                else int(st.nnz * (hi - lo) * row_frac // max(st.n_cols, 1))
            )
            tile_buckets.append((cols_s, max(0, est_nnz)))
    else:
        cidx = X._col_idx
        sids = st.stored_of_src[cidx]
        tile_ids = np.searchsorted(cuts[1:], sids, side="right")
        order = np.argsort(tile_ids, kind="mergesort")
        sorted_t = tile_ids[order]
        splits = np.flatnonzero(sorted_t[1:] != sorted_t[:-1]) + 1
        for bucket in np.split(order, splits):
            if len(bucket) == 0:
                continue
            pos = np.ascontiguousarray(bucket, dtype=np.int64)
            est_nnz = (
                int(col_nnz_st[sids[pos]].sum() * row_frac)
                if col_nnz_st is not None
                else int(st.nnz * len(pos) * row_frac // max(st.n_cols, 1))
            )
            tile_buckets.append((pos, max(0, est_nnz)))

    slabs: list[tuple[np.ndarray, np.ndarray]] = []
    cur_parts: list[np.ndarray] = []
    cur_cols = 0
    cur_nnz = 0

    def _flush() -> None:
        nonlocal cur_parts, cur_cols, cur_nnz
        if not cur_parts:
            return
        merged = cur_parts[0] if len(cur_parts) == 1 else np.concatenate(cur_parts)
        slabs.append((merged, merged))
        cur_parts = []
        cur_cols = 0
        cur_nnz = 0

    for arr, b_nnz in tile_buckets:
        eff_b = b_max
        if hard_slab_nnz is not None and b_nnz > hard_slab_nnz and len(arr) > 1:
            eff_b = max(1, min(b_max, int((len(arr) * hard_slab_nnz) // max(b_nnz, 1))))
        if len(arr) > eff_b:
            _flush()
            for p in range(0, len(arr), eff_b):
                sub = np.ascontiguousarray(arr[p : p + eff_b], dtype=np.int64)
                slabs.append((sub, sub))
            continue
        if cur_cols > 0 and (
            cur_cols + len(arr) > b_max
            or (max_slab_nnz is not None and cur_nnz + b_nnz > max_slab_nnz)
        ):
            _flush()
        cur_parts.append(arr)
        cur_cols += len(arr)
        cur_nnz += b_nnz
    _flush()
    return slabs


def morans_i(
    X: SSCMMatrix,
    W: sp.spmatrix | sp.sparray,
    *,
    row_normalize: bool = False,
    slab_cols: int | None = None,
) -> np.ndarray:
    """Compute exact per-feature spatial Moran's I (`float64[G]`) in L3-resident Tile-Column slabs.

    Computes
        I_g = (N / S_0) * (sum_{i,j} W_{ij} (X_{ig} - mean_g)(X_{jg} - mean_g)) / sum_i (X_{ig} - mean_g)^2
    without ever materializing `X.tocsr()`, dense `[N, G]`, or dense `[N, G]` `W @ X`, while strictly
    honoring `sscm.decode_limit(...)`. Constant features (`den == 0`) return `np.nan`.
    """
    if not isinstance(X, SSCMMatrix):
        raise TypeError(f"sscm.linalg.morans_i expects an SSCMMatrix, got {type(X)!r}")
    if slab_cols is not None and slab_cols < 1:
        raise ValueError(f"slab_cols must be >= 1, got {slab_cols}")

    N, G = X.shape
    w_csr = _prepare_spatial_graph(W, N, row_normalize=row_normalize)
    if G == 0:
        return np.empty(0, dtype=np.float64)
    if N <= 1 or w_csr.nnz == 0:
        return np.full(G, np.nan, dtype=np.float64)

    s0 = float(np.sum(w_csr.data, dtype=np.float64))
    if s0 == 0.0 or not np.isfinite(s0):
        return np.full(G, np.nan, dtype=np.float64)

    use_f32 = bool(X.dtype == np.dtype("float32") and not X.has_offset)
    slab_dt = np.dtype("float32") if use_f32 else np.dtype("float64")
    elem_sz = 4 if use_f32 else 8
    ok_tag = M.OK_F32 if use_f32 else M.OK_F64
    nt = get_num_threads()
    fast_direct = (not X._T) and (not X.has_offset) and (X._multi is None)

    lim = _memory.get_decode_limit()
    if isinstance(lim, int):
        _memory.check(N * elem_sz, lambda: f"morans_i single-column slab ({N} x 1)")
        max_by_lim = max(1, lim // max(N * elem_sz, 1))
        b_dense_max = max(1, min(int(slab_cols) if slab_cols is not None else 256, int(max_by_lim), G))
        b_sparse_max = b_dense_max
        max_slab_nnz: int | None = max(1, lim // 24)
        hard_slab_nnz: int | None = max_slab_nnz
    else:
        _memory.check(N * elem_sz, lambda: f"morans_i single-column slab ({N} x 1)")
        chunk_b = _memory.chunk_bytes(128 << 20)
        max_by_lim = max(1, chunk_b // max(N * elem_sz, 1))
        b_dense_max = max(1, min(int(slab_cols) if slab_cols is not None else 256, int(max_by_lim), G))
        if fast_direct:
            req_sp = 32768 if slab_cols is None else min(int(slab_cols), 32768)
            b_sparse_max = max(1, min(req_sp, max(b_dense_max, chunk_b // max(68 * (nt + 2), 1)), G))
            max_slab_nnz = max(65536, min(393216, chunk_b // 24)) if slab_cols is None else None
            hard_slab_nnz = 32_000_000 if slab_cols is None else None
        else:
            b_sparse_max = b_dense_max
            max_slab_nnz = None
            hard_slab_nnz = None

    ip = np.ascontiguousarray(w_csr.indptr, dtype=np.int64)
    idx = np.ascontiguousarray(w_csr.indices, dtype=np.int32)
    dat = np.ascontiguousarray(w_csr.data, dtype=np.float64)
    w_nnz = int(len(dat))

    buf_cap = max(b_sparse_max, b_dense_max)
    num_buf = np.empty(buf_cap, dtype=np.float64)
    den_buf = np.empty(buf_cap, dtype=np.float64)
    out = np.full(G, np.nan, dtype=np.float64)
    scale = float(N) / s0

    rc_sum = (
        np.ascontiguousarray(
            np.asarray(w_csr.sum(axis=1), dtype=np.float64).ravel()
            + np.asarray(w_csr.sum(axis=0), dtype=np.float64).ravel(),
            dtype=np.float64,
        )
        if fast_direct
        else None
    )
    flat_buf: np.ndarray | None = None
    w_checked = False
    slabs = _tile_grouped_col_slabs(X, b_sparse_max, max_slab_nnz=max_slab_nnz, hard_slab_nnz=hard_slab_nnz)

    for out_pos, sel_cols in slabs:
        b = len(out_pos)
        x_sub = X[:, sel_cols]
        num_s = num_buf[:b]
        den_s = den_buf[:b]

        done_sparse = False
        if fast_direct and rc_sum is not None and b <= 32768:
            sub_cv = x_sub._core_view(force_f64=(not use_f32))
            done_sparse = bool(
                M.morans_i_sparse(sub_cv, ip, idx, dat, w_nnz, rc_sum, s0, use_f32, nt, num_s, den_s, w_checked)
            )
            if done_sparse:
                w_checked = True
        if not done_sparse:
            if flat_buf is None:
                flat_buf = np.empty(N * b_dense_max, dtype=slab_dt)
            for p in range(0, b, b_dense_max):
                sub_cols = sel_cols[p : p + b_dense_max]
                bp = len(sub_cols)
                x_p = X[:, sub_cols]
                slab_view = flat_buf[: N * bp].reshape(N, bp)
                if fast_direct:
                    sub_cv = x_p._core_view(force_f64=(not use_f32))
                    M.to_dense(sub_cv, slab_view, ok_tag, False, nt)
                else:
                    x_p.toarray(out=slab_view)
                M.csr_morans_slab(N, bp, ip, idx, dat, w_nnz, slab_view, use_f32, nt, num_s[p : p + bp], den_s[p : p + bp])

        valid = den_s > 0.0
        vals = np.full(b, np.nan, dtype=np.float64)
        if np.isfinite(scale) and abs(scale) >= 1e-290:
            vals[valid] = scale * (num_s[valid] / den_s[valid])
        else:
            vals[valid] = float(N) * ((num_s[valid] / s0) / den_s[valid])
        out[out_pos] = vals

    return out


__all__ = [
    "PCAResult",
    "GramDtype",
    "gram_matrix",
    "as_linear_operator",
    "pca",
    "spgemm",
    "spatial_lag",
    "morans_i",
]
