"""Count-matrix-coupled DE & panel-selection kernel helpers for Tier C benchmark operations.

Provides clean, vectorized mathematical building blocks shared across `sscm_bench` adapters:
  - `de.combinatorial_bitmask_2gene` (`COMET` packed `uint64` 2-gene 4-gate contingency & hypergeometric z-score)
  - `de.sparse_hist_split_256` (`NS-Forest` / `Spapros` / `CHOIR` 256-bin sparse-nonzero Gini split loop)
  - `de.hurdle_mast_ols` (`MAST` two-part Hurdle `vech(Z Z^T)` sufficient statistics & positive-cell OLS)
  - `de.nb_irls_weighted_step` (`NEBULA-HL` / `tradeSeq` / `SCEPTRE` zero/nonzero NB working-weight step)
"""

from __future__ import annotations

import math
from typing import Any

import numpy as np
import scipy.sparse as sp
from scipy.special import digamma

MAX_LOG1P_1E4: float = math.log1p(1e4)
MAST_OLS_RIDGE: float = 1e-4


# ---------------------------------------------------------------------------
# 1. `de.combinatorial_bitmask_2gene` (`COMET`)
# ---------------------------------------------------------------------------


def _popcount_u64(arr: np.ndarray) -> np.ndarray:
    """SIMD/hardware popcount on `uint64` arrays via NumPy 2.x `np.bitwise_count` (with SWAR fallback)."""
    if hasattr(np, "bitwise_count"):
        return np.bitwise_count(arr)
    x = arr - ((arr >> np.uint64(1)) & np.uint64(0x5555555555555555))
    x = (x & np.uint64(0x3333333333333333)) + ((x >> np.uint64(2)) & np.uint64(0x3333333333333333))
    x = (x + (x >> np.uint64(4))) & np.uint64(0x0F0F0F0F0F0F0F0F)
    return ((x * np.uint64(0x0101010101010101)) >> np.uint64(56)).astype(np.uint8)


def pack_bool_cols_u64(bool_nm: np.ndarray) -> np.ndarray:
    """Pack a 2D boolean matrix `bool[N, M]` into `uint64[M, ceil(N / 64)]` with zero-padded trailing bits."""
    N, M = bool_nm.shape
    w_words = (N + 63) // 64
    if N == 0 or M == 0:
        return np.zeros((M, w_words), dtype=np.uint64)
    packed_u8 = np.packbits(np.ascontiguousarray(bool_nm.T, dtype=np.uint8), axis=1, bitorder="little")
    target_b = w_words * 8
    if packed_u8.shape[1] < target_b:
        buf = np.zeros((M, target_b), dtype=np.uint8)
        buf[:, : packed_u8.shape[1]] = packed_u8
        packed_u8 = buf
    else:
        packed_u8 = np.ascontiguousarray(packed_u8)
    return packed_u8.view(np.uint64).reshape(M, w_words)


def pack_bool_vec_u64(bool_n: np.ndarray) -> np.ndarray:
    """Pack a 1D boolean vector `bool[N]` into `uint64[ceil(N / 64)]` with zero-padded trailing bits."""
    N = len(bool_n)
    w_words = (N + 63) // 64
    if N == 0:
        return np.zeros(0, dtype=np.uint64)
    packed_u8 = np.packbits(np.asarray(bool_n, dtype=np.uint8), bitorder="little")
    target_b = w_words * 8
    if len(packed_u8) < target_b:
        buf = np.zeros(target_b, dtype=np.uint8)
        buf[: len(packed_u8)] = packed_u8
        packed_u8 = buf
    else:
        packed_u8 = np.ascontiguousarray(packed_u8)
    return packed_u8.view(np.uint64).reshape(w_words)


def hypergeom_enrichment_z(
    tp: np.ndarray,
    pos: np.ndarray,
    n_obs: int,
    k_clust: int,
) -> np.ndarray:
    """Exact one-sided hypergeometric enrichment z-score `- (tp - E[tp]) / SD(tp)` (negative = enriched)."""
    if n_obs <= 1 or k_clust <= 0 or k_clust >= n_obs:
        return np.zeros_like(tp, dtype=np.float64)
    N_f = float(n_obs)
    K_f = float(k_clust)
    pos_f = np.asarray(pos, dtype=np.float64)
    tp_f = np.asarray(tp, dtype=np.float64)
    mu = (K_f / N_f) * pos_f
    var = (K_f * (N_f - K_f) / (N_f * N_f * (N_f - 1.0))) * pos_f * (N_f - pos_f)
    out = np.zeros_like(mu, dtype=np.float64)
    valid = var > 1e-24
    out[valid] = -(tp_f[valid] - mu[valid]) / np.sqrt(var[valid])
    return out


def eval_comet_2gene_bitmasks(
    masks_u64: np.ndarray,
    c_mask_u64: np.ndarray,
    n_obs: int,
    k_clust: int,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Evaluate all `C(M, 2)` 2-gene boolean gates (`++, +-, -+, --`) via `uint64` `AND` + `popcount`."""
    M = masks_u64.shape[0]
    n_pairs = (M * (M - 1)) // 2
    if n_pairs == 0:
        return np.zeros(0, dtype=np.int32), np.zeros(0, dtype=np.int32), np.zeros(0, dtype=np.float64)

    t1 = _popcount_u64(masks_u64).sum(axis=1, dtype=np.int32)
    masks_in_c = masks_u64 & c_mask_u64[None, :]
    c1 = _popcount_u64(masks_in_c).sum(axis=1, dtype=np.int32)

    pos_pp = np.empty(n_pairs, dtype=np.int32)
    tp_pp = np.empty(n_pairs, dtype=np.int32)
    cur = 0
    for i in range(M - 1):
        rem = M - 1 - i
        nxt = cur + rem
        pos_pp[cur:nxt] = _popcount_u64(masks_u64[i + 1 :] & masks_u64[i]).sum(axis=1, dtype=np.int32)
        tp_pp[cur:nxt] = _popcount_u64(masks_in_c[i + 1 :] & masks_in_c[i]).sum(axis=1, dtype=np.int32)
        cur = nxt

    iu_a, iu_b = np.triu_indices(M, k=1)
    t1_a = t1[iu_a]
    t1_b = t1[iu_b]
    c1_a = c1[iu_a]
    c1_b = c1[iu_b]

    pos_pm = t1_a - pos_pp
    tp_pm = c1_a - tp_pp
    pos_mp = t1_b - pos_pp
    tp_mp = c1_b - tp_pp
    pos_mm = np.int32(n_obs) - t1_a - t1_b + pos_pp
    tp_mm = np.int32(k_clust) - c1_a - c1_b + tp_pp

    z_pp = hypergeom_enrichment_z(tp_pp, pos_pp, n_obs, k_clust)
    z_pm = hypergeom_enrichment_z(tp_pm, pos_pm, n_obs, k_clust)
    z_mp = hypergeom_enrichment_z(tp_mp, pos_mp, n_obs, k_clust)
    z_mm = hypergeom_enrichment_z(tp_mm, pos_mm, n_obs, k_clust)
    min_z = np.minimum(np.minimum(z_pp, z_pm), np.minimum(z_mp, z_mm))
    return tp_pp, pos_pp, min_z


# ---------------------------------------------------------------------------
# 2. `de.sparse_hist_split_256` (`NS-Forest` / `Spapros` / `CHOIR`)
# ---------------------------------------------------------------------------


def gini_gain_from_hist_256(
    hist_cnt: np.ndarray,
    hist_pos: np.ndarray,
    n_obs: int,
    n_pos: int,
) -> np.ndarray:
    """Compute best per-feature binary Gini impurity gain across 255 split thresholds (`0|1 .. 254|255`)."""
    G_hvg = hist_cnt.shape[0]
    if G_hvg == 0 or n_obs <= 1 or n_pos <= 0 or n_pos >= n_obs:
        return np.zeros(G_hvg, dtype=np.float64)
    N_f = float(n_obs)
    P_f = float(n_pos)
    cum_n = np.cumsum(hist_cnt[:, :-1], axis=1, dtype=np.float64)
    cum_p = np.cumsum(hist_pos[:, :-1], axis=1, dtype=np.float64)
    rem_n = N_f - cum_n
    rem_p = P_f - cum_p

    valid = (cum_n > 0.0) & (rem_n > 0.0)
    safe_l = np.where(valid, cum_n, 1.0)
    safe_r = np.where(valid, rem_n, 1.0)
    raw_gain = (2.0 / N_f) * ((cum_p * cum_p) / safe_l + (rem_p * rem_p) / safe_r - (P_f * P_f) / N_f)
    gains = np.where(valid, np.maximum(raw_gain, 0.0), 0.0)
    return np.max(gains, axis=1)


def build_sparse_hist_256(
    mat_sp: sp.csr_matrix | sp.csc_matrix,
    y_pos: np.ndarray,
    *,
    max_log1p: float = MAX_LOG1P_1E4,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Build `(hist_cnt[G, 256], hist_pos[G, 256], gini_gain[G])` from sparse nonzeros + zero-bin subtraction."""
    N, G = mat_sp.shape
    n_pos = int(np.count_nonzero(y_pos))
    if G == 0:
        z = np.zeros((0, 256), dtype=np.int64)
        return z, z.copy(), np.zeros(0, dtype=np.float64)

    scale = 255.0 / max(float(max_log1p), 1e-12)
    dat = mat_sp.data
    nz_mask = dat > 0
    if not np.all(nz_mask):
        mat_sp = mat_sp.copy()
        mat_sp.eliminate_zeros()
        dat = mat_sp.data

    if len(dat) == 0:
        hist_cnt = np.zeros((G, 256), dtype=np.int64)
        hist_pos = np.zeros((G, 256), dtype=np.int64)
        hist_cnt[:, 0] = N
        hist_pos[:, 0] = n_pos
        return hist_cnt, hist_pos, np.zeros(G, dtype=np.float64)

    bins = np.clip((dat * scale).astype(np.int32) + 1, 1, 255)
    if sp.isspmatrix_csr(mat_sp):
        row_nnz = np.diff(mat_sp.indptr)
        pos_nz = np.repeat(y_pos, row_nnz)
        col_ids = mat_sp.indices.astype(np.int64, copy=False)
    else:
        mat_csc = sp.csc_matrix(mat_sp)
        col_nnz = np.diff(mat_csc.indptr)
        col_ids = np.repeat(np.arange(G, dtype=np.int64), col_nnz)
        pos_nz = y_pos[mat_csc.indices]

    flat_keys = col_ids * 256 + bins
    total_bins = G * 256
    hist_cnt = np.bincount(flat_keys, minlength=total_bins).reshape(G, 256).astype(np.int64, copy=False)
    hist_pos = np.bincount(flat_keys[pos_nz], minlength=total_bins).reshape(G, 256).astype(np.int64, copy=False)
    hist_cnt[:, 0] = N - hist_cnt[:, 1:].sum(axis=1)
    hist_pos[:, 0] = n_pos - hist_pos[:, 1:].sum(axis=1)
    gain = gini_gain_from_hist_256(hist_cnt, hist_pos, N, n_pos)
    return hist_cnt, hist_pos, gain


def build_sscm_hist_256(
    x_hvg: Any,
    y_pos: np.ndarray,
    *,
    max_log1p: float = MAX_LOG1P_1E4,
    chunk_rows: int = 8192,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Stream bounded L3-resident CSR chunks from `SSCMMatrix` into 256-bin split histograms."""
    from sscm._lib import M
    from sscm._threads import get_num_threads

    N, G = x_hvg.shape
    n_pos = int(np.count_nonzero(y_pos))
    if G == 0:
        z = np.zeros((0, 256), dtype=np.int64)
        return z, z.copy(), np.zeros(0, dtype=np.float64)

    x_f64 = x_hvg.astype(np.float64)
    if x_f64._T or x_f64.has_offset or x_f64._multi is not None:
        return build_sparse_hist_256(x_f64.tocsr(), y_pos, max_log1p=max_log1p)

    nt = get_num_threads()
    scale = 255.0 / max(float(max_log1p), 1e-12)
    total_bins = G * 256
    hist_cnt_flat = np.zeros(total_bins, dtype=np.int64)
    hist_pos_flat = np.zeros(total_bins, dtype=np.int64)

    for r0 in range(0, N, chunk_rows):
        r1 = min(N, r0 + chunk_rows)
        sub = x_f64[r0:r1]
        cv = sub._core_view(force_f64=True)
        nz_only = sub._pipe.eval_mode != M.EVAL_RAW
        ip = np.empty((r1 - r0) + 1, dtype=np.int64)
        nnz_c = int(M.to_csr_indptr(cv, nz_only, nt, ip))
        if nnz_c == 0:
            continue
        idx = np.empty(nnz_c, dtype=np.int32)
        dat = np.empty(nnz_c, dtype=np.float64)
        M.to_csr_fill(cv, nz_only, ip, idx, 0, dat, M.OK_F64, nt)
        bins = np.clip((dat * scale).astype(np.int32) + 1, 1, 255)
        flat_k = idx.astype(np.int64) * 256 + bins
        pos_c = np.repeat(y_pos[r0:r1], np.diff(ip))
        hist_cnt_flat += np.bincount(flat_k, minlength=total_bins)
        if np.any(pos_c):
            hist_pos_flat += np.bincount(flat_k[pos_c], minlength=total_bins)

    hist_cnt = hist_cnt_flat.reshape(G, 256)
    hist_pos = hist_pos_flat.reshape(G, 256)
    hist_cnt[:, 0] = N - hist_cnt[:, 1:].sum(axis=1)
    hist_pos[:, 0] = n_pos - hist_pos[:, 1:].sum(axis=1)
    gain = gini_gain_from_hist_256(hist_cnt, hist_pos, N, n_pos)
    return hist_cnt, hist_pos, gain


# ---------------------------------------------------------------------------
# 3. `de.hurdle_mast_ols` (`MAST` Two-Part Hurdle Regression)
# ---------------------------------------------------------------------------


def build_mast_vech(Z: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Return `(U_vech[N, p*(p+1)//2], tri_i, tri_j)` for design matrix `Z[N, p]` (`Z[:, 0] == 1`)."""
    p = Z.shape[1]
    tri_i, tri_j = np.triu_indices(p)
    u_vech = np.ascontiguousarray(Z[:, tri_i] * Z[:, tri_j], dtype=np.float64)
    return u_vech, tri_i, tri_j


def solve_mast_ols_from_packed(
    G_packed: np.ndarray,
    B_rhs: np.ndarray,
    tri_i: np.ndarray,
    tri_j: np.ndarray,
    *,
    ridge: float = MAST_OLS_RIDGE,
) -> tuple[np.ndarray, np.ndarray]:
    """Unpack `G_g = sum_{x_{ig}>0} z_i z_i^T` from `G_packed` and solve `(G_g + ridge * I) beta_g = b_g`."""
    n_genes, p = B_rhs.shape
    score_part1 = np.array(G_packed[:, :p], dtype=np.float64, copy=True)
    G_mats = np.empty((n_genes, p, p), dtype=np.float64)
    G_mats[:, tri_i, tri_j] = G_packed
    G_mats[:, tri_j, tri_i] = G_packed

    valid = G_packed[:, 0] > float(p)
    betas = np.zeros((n_genes, p), dtype=np.float64)
    if np.any(valid):
        reg = float(ridge) * np.eye(p, dtype=np.float64)[None, :, :]
        betas[valid] = np.linalg.solve(G_mats[valid] + reg, B_rhs[valid, :, None])[..., 0]
    return score_part1, betas


# ---------------------------------------------------------------------------
# 4. `de.nb_irls_weighted_step` (`NEBULA-HL` / `tradeSeq` / `SCEPTRE`)
# ---------------------------------------------------------------------------


def nb_irls_sscm_lut64(
    x_raw_sub: Any,
    Z_nb: np.ndarray,
    s_off: np.ndarray,
    Beta0: np.ndarray,
    alpha0: np.ndarray,
    *,
    chunk_rows: int = 4096,
) -> tuple[np.ndarray, np.ndarray]:
    """1-step non-separable NB GLM score & dispersion gradient via zero/nonzero split + `<64` digamma recurrence LUT."""
    from sscm._lib import M
    from sscm._threads import get_num_threads

    N, M_g = x_raw_sub.shape
    p = Z_nb.shape[1]
    if M_g == 0 or N == 0:
        return np.zeros((M_g, p), dtype=np.float64), np.zeros(M_g, dtype=np.float64)

    theta = 1.0 / alpha0
    # 64-entry recurrence LUT: psi(y + theta_g) - psi(theta_g) = sum_{r=0}^{y-1} 1 / (theta_g + r) for 0 <= y < 64
    r_grid = np.arange(63, dtype=np.float64)[None, :]
    psi_lut = np.zeros((M_g, 64), dtype=np.float64)
    psi_lut[:, 1:] = np.cumsum(1.0 / (theta[:, None] + r_grid), axis=1)

    grad_beta = np.zeros((M_g, p), dtype=np.float64)
    score_theta = np.zeros(M_g, dtype=np.float64)
    nt = get_num_threads()
    x_i32 = x_raw_sub.astype(np.int32)
    direct_c = not (x_i32._T or x_i32.has_offset or x_i32._multi is not None)

    for r0 in range(0, N, chunk_rows):
        r1 = min(N, r0 + chunk_rows)
        nr = r1 - r0
        z_blk = Z_nb[r0:r1]
        mu_blk = s_off[r0:r1, None] * np.exp(z_blk @ Beta0)  # [nr, M_g], L3-resident (~16 MB)
        denom_blk = 1.0 + mu_blk * alpha0[None, :]
        w_blk = mu_blk / denom_blk

        # Dense all-cell contribution (zero count-matrix reads)
        grad_beta -= w_blk.T @ z_blk
        score_theta += np.sum(w_blk * alpha0[None, :] - np.log(denom_blk), axis=0)

        # Sparse positive-count contribution
        if direct_c:
            sub = x_i32[r0:r1]
            cv = sub._core_view()
            ip = np.empty(nr + 1, dtype=np.int64)
            nnz_c = int(M.to_csr_indptr(cv, False, nt, ip))
            if nnz_c == 0:
                continue
            cols_c = np.empty(nnz_c, dtype=np.int32)
            vals_c = np.empty(nnz_c, dtype=np.int32)
            M.to_csr_fill(cv, False, ip, cols_c, 0, vals_c, M.OK_I32, nt)
        else:
            csr_b = x_i32[r0:r1].tocsr()
            if csr_b.nnz == 0:
                continue
            ip = csr_b.indptr
            cols_c = csr_b.indices
            vals_c = csr_b.data

        rows_c = np.repeat(np.arange(nr, dtype=np.int32), np.diff(ip))
        vals_f = vals_c.astype(np.float64)
        scaled_y = vals_f / denom_blk[rows_c, cols_c]
        u_sp = sp.csr_matrix((scaled_y, cols_c, ip), shape=(nr, M_g))
        grad_beta += np.asarray(u_sp.T @ z_blk, dtype=np.float64)

        psi_nz = np.empty(len(vals_c), dtype=np.float64)
        lt64 = vals_c < 64
        psi_nz[lt64] = psi_lut[cols_c[lt64], vals_c[lt64]]
        if not np.all(lt64):
            ge = ~lt64
            tg_ge = theta[cols_c[ge]]
            psi_nz[ge] = digamma(vals_f[ge] + tg_ge) - digamma(tg_ge)
        disp_term = psi_nz - alpha0[cols_c] * scaled_y
        score_theta += np.bincount(cols_c, weights=disp_term, minlength=M_g)

    return grad_beta, score_theta


def nb_irls_scipy_sparse(
    mat_raw_sub: sp.csr_matrix | sp.csc_matrix,
    Z_nb: np.ndarray,
    s_off: np.ndarray,
    Beta0: np.ndarray,
    alpha0: np.ndarray,
    *,
    chunk_rows: int = 4096,
) -> tuple[np.ndarray, np.ndarray]:
    """Baseline sparse zero/nonzero NB GLM working-weight step using `scipy.special.digamma` on nonzeros."""
    N, M_g = mat_raw_sub.shape
    p = Z_nb.shape[1]
    if M_g == 0 or N == 0:
        return np.zeros((M_g, p), dtype=np.float64), np.zeros(M_g, dtype=np.float64)

    csr_sub = sp.csr_matrix(mat_raw_sub)
    theta = 1.0 / alpha0
    psi_theta = digamma(theta)
    grad_beta = np.zeros((M_g, p), dtype=np.float64)
    score_theta = np.zeros(M_g, dtype=np.float64)

    for r0 in range(0, N, chunk_rows):
        r1 = min(N, r0 + chunk_rows)
        nr = r1 - r0
        z_blk = Z_nb[r0:r1]
        mu_blk = s_off[r0:r1, None] * np.exp(z_blk @ Beta0)
        denom_blk = 1.0 + mu_blk * alpha0[None, :]
        w_blk = mu_blk / denom_blk

        grad_beta -= w_blk.T @ z_blk
        score_theta += np.sum(w_blk * alpha0[None, :] - np.log(denom_blk), axis=0)

        p0, p1 = int(csr_sub.indptr[r0]), int(csr_sub.indptr[r1])
        if p1 == p0:
            continue
        sub_ip = csr_sub.indptr[r0 : r1 + 1] - p0
        cols_c = csr_sub.indices[p0:p1]
        vals_f = csr_sub.data[p0:p1].astype(np.float64)
        rows_c = np.repeat(np.arange(nr, dtype=np.int32), np.diff(sub_ip))

        scaled_y = vals_f / denom_blk[rows_c, cols_c]
        u_sp = sp.csr_matrix((scaled_y, cols_c, sub_ip), shape=(nr, M_g))
        grad_beta += np.asarray(u_sp.T @ z_blk, dtype=np.float64)

        tg_c = theta[cols_c]
        psi_nz = digamma(vals_f + tg_c) - psi_theta[cols_c]
        disp_term = psi_nz - alpha0[cols_c] * scaled_y
        score_theta += np.bincount(cols_c, weights=disp_term, minlength=M_g)

    return grad_beta, score_theta
