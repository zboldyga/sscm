"""Self-contained Shannon / enumerative + Negative-Binomial compression-floor models & archival baselines.

Implements the exact two-part code-length hierarchy (`bits/nnz`) matching `bounds/models.py`:
  - `level_0_global`: Global detection rate (enumerative binomial) + global count histogram (multinomial).
  - `level_1_per_feature`: Per-feature Negative-Binomial counts + parameters without cell library-size offsets.
  - `level_2_feature_plus_depth`: Per-feature NB(`mu_g * L_i`, `theta_g`) with explicit cell library-size totals.
  - Optional `level_3_cell_state`: Per-cluster NB(`mu_{k,g} * L_i`, `theta_g`) + enumerative cluster labels.

Every reported level is a realizable two-part code length (`positions + values + params`, divided by `nnz`),
providing an information-theoretic reference yardstick alongside archival container footprints
(`csr-h5ad-gzip4`, `csr-h5ad-lzf`, `csr-zarr-zstd`).
"""

from __future__ import annotations

import os
import tempfile
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import Any

import numpy as np
import scipy.sparse as sp
from scipy.special import gammaln

LN2 = float(np.log(2.0))
LNTH_MIN = float(np.log(1e-3))
LNTH_MAX = float(np.log(1e4))
LNTH_STEP = 1.0 / 16.0
THETA_BITS = float(np.log2(round((LNTH_MAX - LNTH_MIN) / LNTH_STEP) + 1))
LOW_COUNT = 16


# ---------------------------------------------------------------------------
# Universal Integer & Enumerative Code Lengths
# ---------------------------------------------------------------------------


def log2_binom(n: Any, k: Any) -> np.ndarray | float:
    n_f, k_f = np.asarray(n, dtype=np.float64), np.asarray(k, dtype=np.float64)
    return (gammaln(n_f + 1.0) - gammaln(k_f + 1.0) - gammaln(n_f - k_f + 1.0)) / LN2


def log2_multinom(counts: Any) -> float:
    c = np.asarray(counts, dtype=np.float64)
    return float((gammaln(c.sum() + 1.0) - gammaln(c + 1.0).sum()) / LN2)


def _flog2(n: Any) -> np.ndarray:
    arr = np.maximum(np.asarray(n, dtype=np.int64), 1)
    return np.frexp(arr.astype(np.float64))[1] - 1


def elias_gamma(n: Any) -> np.ndarray:
    """Length in bits of Elias gamma code for integers `n >= 1`."""
    return 2 * _flog2(n) + 1


def elias_delta(n: Any) -> np.ndarray:
    """Length in bits of Elias delta code for integers `n >= 1`."""
    b = _flog2(n)
    return b + 2 * _flog2(b + 1) + 1


def zigzag(d: Any) -> np.ndarray:
    arr = np.asarray(d, dtype=np.int64)
    return np.where(arr >= 0, 2 * arr, -2 * arr - 1)


def _bin_entropy(p: Any) -> np.ndarray:
    p_arr = np.asarray(p, dtype=np.float64)
    out = np.zeros_like(p_arr)
    mask = (p_arr > 0.0) & (p_arr < 1.0)
    q = p_arr[mask]
    out[mask] = -(q * np.log2(q) + (1.0 - q) * np.log2(1.0 - q))
    return out


# ---------------------------------------------------------------------------
# Count Matrix Sufficient Statistics (`Counts`)
# ---------------------------------------------------------------------------


class Counts:
    """CSR count matrix wrapper precomputing row and column sufficient statistics."""

    def __init__(self, data: np.ndarray, indices: np.ndarray, indptr: np.ndarray, shape: tuple[int, int]) -> None:
        self.x = np.asarray(data, dtype=np.float64)
        self.idx = np.asarray(indices, dtype=np.int64)
        self.ptr = np.asarray(indptr, dtype=np.int64)
        self.N, self.G = int(shape[0]), int(shape[1])
        self.nnz = int(len(self.x))
        row_nnz = np.diff(self.ptr)
        self.rows = np.repeat(np.arange(self.N, dtype=np.int64), row_nnz) if self.nnz > 0 else np.zeros(0, np.int64)
        self.L = np.bincount(self.rows, weights=self.x, minlength=self.N) if self.nnz > 0 else np.zeros(self.N)
        self.T = np.bincount(self.idx, weights=self.x, minlength=self.G) if self.nnz > 0 else np.zeros(self.G)
        self.k = np.bincount(self.idx, minlength=self.G) if self.nnz > 0 else np.zeros(self.G, dtype=np.int64)

    @classmethod
    def from_csr(cls, csr: sp.spmatrix | sp.sparray) -> Counts:
        csr_c = sp.csr_matrix(csr)
        csr_c.sort_indices()
        return cls(csr_c.data, csr_c.indices, csr_c.indptr, csr_c.shape)

    def subset(self, cells: np.ndarray) -> Counts:
        cells = np.asarray(cells, dtype=np.int64)
        n = np.diff(self.ptr)[cells]
        ptr = np.r_[np.int64(0), np.cumsum(n, dtype=np.int64)]
        take = (
            np.concatenate([np.arange(self.ptr[c], self.ptr[c + 1], dtype=np.int64) for c in cells])
            if len(cells) > 0 and int(ptr[-1]) > 0
            else np.zeros(0, dtype=np.int64)
        )
        return Counts(self.x[take], self.idx[take], ptr, (len(cells), self.G))


# ---------------------------------------------------------------------------
# Level 0, Level 1, and Level 2 Two-Part Code-Length Models
# ---------------------------------------------------------------------------


def global_code(c: Counts) -> dict[str, float]:
    """Level 0: one global detection rate and one global count value histogram."""
    if c.nnz == 0 or c.N == 0 or c.G == 0:
        return {"positions": 0.0, "values": 0.0, "params": 1.0}
    ng = c.N * c.G
    pos = float(log2_binom(ng, c.nnz) + float(elias_delta(c.nnz + 1)))
    vals, cnt = np.unique(np.rint(c.x).astype(np.int64), return_counts=True)
    gaps = np.maximum(np.diff(np.r_[np.int64(0), vals]), 1)
    hist_bits = float(elias_delta(len(vals)) + elias_gamma(gaps).sum() + elias_delta(cnt).sum())
    return {"positions": pos, "values": log2_multinom(cnt), "params": hist_bits}


def per_feature_positions(c: Counts) -> dict[str, float]:
    """Per-feature enumerative position code length."""
    if c.nnz == 0 or c.N == 0 or c.G == 0:
        return {"positions": 0.0, "params": float(c.G), "positions_in_sample_entropy": 0.0}
    k = c.k[c.k > 0]
    data_bits = float(np.sum(log2_binom(c.N, k)))
    param_bits = float(c.G + len(k) * np.log2(max(c.N, 2)))
    ent_bits = float(_bin_entropy(k / c.N).sum() * c.N)
    return {"positions": data_bits, "params": param_bits, "positions_in_sample_entropy": ent_bits}


def per_feature_empirical_code(c: Counts) -> dict[str, float]:
    """Distribution-free independent-column entropy & exact enumerative two-part code.

    Requires zero parametric assumptions (applies identically to UMI RNA, Smart-seq2,
    scATAC-seq, Spatial, and CITE-seq):
      - Shannon plug-in: `sum_g N * H_2(k_g / N) + sum_{g, v>0} c_{g,v} log2(k_g / c_{g,v})`
      - Enumerative two-part: `sum_g log2 C(N, k_g) + sum_g log2(k_g! / prod_v c_{g,v}!)`
        plus explicit Elias codebook bits for column counts and distinct nonzero values.
    """
    if c.nnz == 0 or c.N == 0 or c.G == 0:
        return {
            "shannon_positions": 0.0,
            "shannon_values": 0.0,
            "shannon_total": 0.0,
            "positions": 0.0,
            "values": 0.0,
            "params": float(c.G),
        }
    knz = c.k[c.k > 0]
    shannon_pos = float((_bin_entropy(knz / c.N) * c.N).sum())
    enum_pos = float(np.sum(log2_binom(c.N, knz)))
    pos_hdr = float(c.G + len(knz) * np.log2(max(c.N, 2)))

    vals_i64 = np.maximum(np.rint(c.x).astype(np.int64), 1)
    stride = np.int64(int(vals_i64.max()) + 1)
    uk, cnt = np.unique(c.idx.astype(np.int64) * stride + vals_i64, return_counts=True)
    ug, uv = np.divmod(uk, stride)
    shannon_val = float((cnt * np.log2(c.k[ug] / cnt)).sum())

    enum_val = float((gammaln(knz + 1.0).sum() - gammaln(cnt + 1.0).sum()) / LN2)
    same_g = np.r_[False, ug[1:] == ug[:-1]]
    v_gaps = np.maximum(np.where(same_g, uv - np.r_[np.int64(0), uv[:-1]], uv), 1)
    val_hdr = float(elias_gamma(v_gaps).sum() + elias_delta(cnt).sum())

    return {
        "shannon_positions": shannon_pos,
        "shannon_values": shannon_val,
        "shannon_total": shannon_pos + shannon_val,
        "positions": enum_pos,
        "values": enum_val,
        "val_hdr": val_hdr,
        "params": pos_hdr + val_hdr,
    }


def _sort_rows_by_state_and_depth(c: Counts, *, k_clusters: int = 32) -> tuple[np.ndarray, np.ndarray]:
    """Order cells deterministically by `(PCA+k-means cluster along PC1, row_nnz)` and return natural cutpoints.

    Scale-guarded for `N > 50,000`: fits PCA `Vt` + `k`-means centroids on a deterministic `32,768`-row
    subsample (`< 250 MB` RAM), then projects all `N` rows in `32,768`-row sparse chunks.
    """
    N, G = c.N, c.G
    row_nnz = np.diff(c.ptr)
    if N < 4 or G < 2 or c.nnz == 0:
        r_ord = np.argsort(row_nnz, kind="stable")
        return r_ord, np.array([0, N], dtype=np.int64)

    K = min(int(k_clusters), max(1, N // 64))
    if K <= 1:
        r_ord = np.argsort(row_nnz, kind="stable")
        return r_ord, np.array([0, N], dtype=np.int64)

    top_k = min(2000, G)
    top_g = np.argsort(c.k)[-top_k:]
    csr_all = sp.csr_matrix((c.x.astype(np.float32), c.idx.astype(np.int32), c.ptr), shape=(N, G))
    X_top = csr_all[:, top_g]
    inv_sf = (1e4 / np.maximum(c.L, 1.0)).astype(np.float32)

    rng = np.random.default_rng(0)
    if N <= 50_000:
        X_sub = X_top.multiply(inv_sf[:, None]).tocsr()
        X_sub.data = np.log1p(X_sub.data)
        Xd = X_sub.toarray()
        mu_col = Xd.mean(axis=0, keepdims=True)
        Xd -= mu_col
        nc = max(1, min(24, Xd.shape[0] - 1, Xd.shape[1] - 1))
        Q_mat, _ = np.linalg.qr(Xd @ rng.standard_normal((Xd.shape[1], min(Xd.shape[1], nc + 8))).astype(np.float32))
        Q_mat, _ = np.linalg.qr(Xd @ (Xd.T @ Q_mat))
        _, _, Vt = np.linalg.svd(Q_mat.T @ Xd, full_matrices=False)
        Vt_nc = Vt[:nc]
        Z = Xd @ Vt_nc.T
        Z_fit = Z
    else:
        sub_rows = np.sort(rng.choice(N, size=32_768, replace=False))
        X_sub = X_top[sub_rows].multiply(inv_sf[sub_rows, None]).tocsr()
        X_sub.data = np.log1p(X_sub.data)
        Xd = X_sub.toarray()
        mu_col = Xd.mean(axis=0, keepdims=True)
        Xd -= mu_col
        nc = max(1, min(24, Xd.shape[0] - 1, Xd.shape[1] - 1))
        Q_mat, _ = np.linalg.qr(Xd @ rng.standard_normal((Xd.shape[1], min(Xd.shape[1], nc + 8))).astype(np.float32))
        Q_mat, _ = np.linalg.qr(Xd @ (Xd.T @ Q_mat))
        _, _, Vt = np.linalg.svd(Q_mat.T @ Xd, full_matrices=False)
        Vt_nc = Vt[:nc]
        Z_fit = Xd @ Vt_nc.T
        del Xd

    # Deterministic k-means++ initialization + 20 Lloyd iterations on `Z_fit`
    n_fit = Z_fit.shape[0]
    C = [Z_fit[int(rng.integers(n_fit))].copy()]
    d2 = ((Z_fit - C[0]) ** 2).sum(axis=1)
    for _ in range(1, K):
        d2_sum = float(d2.sum())
        if d2_sum <= 0.0:
            C.append(Z_fit[int(rng.integers(n_fit))].copy())
        else:
            C.append(Z_fit[int(rng.choice(n_fit, p=d2 / d2_sum))].copy())
        d2 = np.minimum(d2, ((Z_fit - C[-1]) ** 2).sum(axis=1))
    C_mat = np.asarray(C, dtype=np.float32)
    for _ in range(20):
        lab_fit = (((Z_fit ** 2).sum(axis=1)[:, None] - 2.0 * (Z_fit @ C_mat.T) + (C_mat ** 2).sum(axis=1)[None, :])).argmin(axis=1)
        for j in range(K):
            m_j = lab_fit == j
            if np.any(m_j):
                C_mat[j] = Z_fit[m_j].mean(axis=0)

    if N <= 50_000:
        lab = (((Z ** 2).sum(axis=1)[:, None] - 2.0 * (Z @ C_mat.T) + (C_mat ** 2).sum(axis=1)[None, :])).argmin(axis=1)
    else:
        lab = np.empty(N, dtype=np.int64)
        shift_z = (mu_col @ Vt_nc.T).astype(np.float32)
        c_norm2 = (C_mat ** 2).sum(axis=1)[None, :]
        # Scale and log1p X_top once in-place (<= nnz elements) then project in 262,144-row CSR blocks
        X_top_c = X_top.tocsr(copy=True)
        r_top = np.repeat(np.arange(N, dtype=np.int64), np.diff(X_top_c.indptr)) if X_top_c.nnz > 0 else np.zeros(0, np.int64)
        if X_top_c.nnz > 0:
            X_top_c.data = np.log1p(X_top_c.data * inv_sf[r_top])
        step = 262_144
        for r0 in range(0, N, step):
            r1 = min(N, r0 + step)
            Zc = np.asarray(X_top_c[r0:r1] @ Vt_nc.T, dtype=np.float32) - shift_z
            lab[r0:r1] = (((Zc ** 2).sum(axis=1)[:, None] - 2.0 * (Zc @ C_mat.T) + c_norm2)).argmin(axis=1)

    cl_ord = np.argsort(C_mat[:, 0], kind="stable")
    cl_rank = np.empty(K, dtype=np.int64)
    cl_rank[cl_ord] = np.arange(K, dtype=np.int64)
    cl_sorted = cl_rank[lab]
    row_ord = np.lexsort((row_nnz, cl_sorted))
    cs = cl_sorted[row_ord]
    cuts = np.r_[0, np.flatnonzero(cs[1:] != cs[:-1]) + 1, N].astype(np.int64)
    return row_ord, cuts


def compute_stratified_enumerative_bounds(c: Counts, emp: dict[str, float]) -> dict[str, Any]:
    """Compute Cover (1973) stratified lossless two-part combinatorial bounds (`bits/nnz`):
      1. `sparsity_uniform_band_two_part` (`Sparsity-Unif`): rows sorted by `row_nnz`, uniform power-of-2 band `w`.
      2. `sparsity_dp_band_two_part` (`Sparsity-DP`): rows sorted by `row_nnz`, optimal variable-height DP bands.
      3. `cluster_dp_band_two_part` (`Cluster-DP`): rows sorted by `(PCA+k-means cluster, row_nnz)`, exact 1D DP.
      4. `stratified_enumerative_best`: `min(Sparsity-Unif, Cluster-DP) + 1/nnz`.
    All bounds include full row-order restoration `log2(N! / prod_b n_b!)` so the exact original unsorted
    `[N, G]` count matrix is losslessly reconstructed.
    """
    N, G, nnz = c.N, c.G, c.nnz
    if nnz == 0 or N == 0 or G == 0:
        return {
            "sparsity_uniform_band_two_part": 0.0,
            "sparsity_uniform_best_w": 0,
            "sparsity_dp_band_two_part": 0.0,
            "sparsity_dp_best_B": 0,
            "cluster_dp_band_two_part": 0.0,
            "cluster_dp_best_B": 0,
            "stratified_enumerative_best": 0.0,
        }

    act = np.flatnonzero(c.k > 0)
    Ga = len(act)
    gm = np.full(G, -1, dtype=np.int64)
    gm[act] = np.arange(Ga, dtype=np.int64)
    ca = gm[c.idx]
    kg_act = c.k[act]
    val_bits = float(emp["values"] + emp["val_hdr"])
    base_const = float(G + elias_delta(kg_act).sum()) + val_bits
    logN_fact = float(gammaln(N + 1.0) / LN2)
    grid_step = 64 if N <= 4096 else max(256, N // 128)

    def _solve_dp(sorted_rows_of_nz: np.ndarray, extra_cuts: np.ndarray | None) -> tuple[float, int]:
        raw_pts = set(range(0, N, grid_step)) | {0, N}
        if extra_cuts is not None:
            raw_pts.update(int(x) for x in extra_cuts if 0 <= int(x) <= N)
        pts = np.array(sorted(raw_pts), dtype=np.int64)
        Q = len(pts) - 1
        seg_id = np.searchsorted(pts[1:], sorted_rows_of_nz, side="right").astype(np.int64)

        # Strip-mine across `Ga` in 65,536-column blocks so peak scratch stays < 90 MB even when Ga > 1.5M
        edge_pos = np.zeros((Q + 1, Q + 1), dtype=np.float64)
        g_blk = 65_536
        if Ga <= g_blk:
            seg_cnt = np.bincount(seg_id * Ga + ca, minlength=Q * Ga).reshape(Q, Ga)
            P = np.zeros((Q + 1, Ga), dtype=np.int32)
            np.cumsum(seg_cnt, axis=0, out=P[1:])
            for p in range(Q):
                widths = (pts[p + 1 :] - pts[p])[:, None]
                ks = P[p + 1 :] - P[p]
                nz_m = ks > 0
                if np.any(nz_m):
                    w_broad = np.broadcast_to(widths, ks.shape)
                    c_mat = np.zeros(ks.shape, dtype=np.float64)
                    c_mat[nz_m] = log2_binom(w_broad[nz_m], ks[nz_m])
                    edge_pos[p, p + 1 :] = c_mat.sum(axis=1)
        else:
            uk_sg, cnt_sg = np.unique(seg_id * np.int64(Ga) + ca, return_counts=True)
            u_seg = uk_sg // np.int64(Ga)
            u_col = uk_sg % np.int64(Ga)
            col_order = np.argsort(u_col, kind="stable")
            u_col_s = u_col[col_order]
            u_seg_s = u_seg[col_order]
            cnt_s = cnt_sg[col_order].astype(np.int32)
            for g0 in range(0, Ga, g_blk):
                g1 = min(Ga, g0 + g_blk)
                bw = g1 - g0
                lo_i = int(np.searchsorted(u_col_s, g0, side="left"))
                hi_i = int(np.searchsorted(u_col_s, g1, side="left"))
                P_b = np.zeros((Q + 1, bw), dtype=np.int32)
                if hi_i > lo_i:
                    P_b[u_seg_s[lo_i:hi_i] + 1, u_col_s[lo_i:hi_i] - g0] = cnt_s[lo_i:hi_i]
                np.cumsum(P_b[1:], axis=0, out=P_b[1:])
                for p in range(Q):
                    widths = (pts[p + 1 :] - pts[p])[:, None]
                    ks = P_b[p + 1 :] - P_b[p]
                    nz_m = ks > 0
                    if np.any(nz_m):
                        w_broad = np.broadcast_to(widths, ks.shape)
                        c_mat = np.zeros(ks.shape, dtype=np.float64)
                        c_mat[nz_m] = log2_binom(w_broad[nz_m], ks[nz_m])
                        edge_pos[p, p + 1 :] += c_mat.sum(axis=1)

        Edge = np.full((Q + 1, Q + 1), np.inf, dtype=np.float64)
        for p in range(Q):
            row_fact = gammaln((pts[p + 1 :] - pts[p]) + 1.0) / LN2
            Edge[p, p + 1 :] = edge_pos[p, p + 1 :] - row_fact

        dp_prev = Edge[0].copy()
        best_bits = (dp_prev[Q] + logN_fact + base_const + 4.0) / nnz
        best_B = 1
        for B in range(2, Q + 1):
            cand = dp_prev[:, None] + Edge
            p_best = np.argmin(cand, axis=0)
            dp_curr = cand[p_best, np.arange(Q + 1)]
            hdr_B = float(np.log2(N + 1.0) + log2_binom(N - 1, B - 1) + np.sum(log2_binom(kg_act + B - 1, B - 1)))
            tot_B = (dp_curr[Q] + logN_fact + base_const + hdr_B) / nnz
            if tot_B < best_bits:
                best_bits = tot_B
                best_B = B
            dp_prev = dp_curr
        return float(best_bits), int(best_B)

    # 1. Sparsity-sorted (`row_nnz`) uniform power-of-2 bands + variable-band DP
    r_sp = np.argsort(np.diff(c.ptr), kind="stable")
    inv_sp = np.empty(N, dtype=np.int64)
    inv_sp[r_sp] = np.arange(N, dtype=np.int64)
    s_rows_sp = inv_sp[c.rows]

    cands_u = sorted({b for b in (64, 128, 256, 512, 1024, 2048, 4096, N) if 1 <= b <= N} | {N})
    best_u_bits = float("inf")
    best_u_w = N
    for br in cands_u:
        u_pts = np.r_[np.arange(0, N, br, dtype=np.int64), N]
        nb = len(u_pts) - 1
        b_id = (s_rows_sp // br).astype(np.int64)
        n_b = np.diff(u_pts)
        # Sparse nonzero `(b, g)` counting: O(nnz) memory even when nb * Ga > 10^10 (e.g. N=42M Stereo-seq)
        if nb * Ga <= 8_000_000:
            k_bg = np.bincount(b_id * Ga + ca, minlength=nb * Ga).reshape(nb, Ga)
            nz_m = k_bg > 0
            pos_data = float(np.sum(log2_binom(np.broadcast_to(n_b[:, None], k_bg.shape)[nz_m], k_bg[nz_m])))
        else:
            uk, k_nz = np.unique(b_id * np.int64(Ga) + ca, return_counts=True)
            b_nz = uk // np.int64(Ga)
            pos_data = float(np.sum(log2_binom(n_b[b_nz], k_nz)))
        split_hdr = 0.0 if nb == 1 else float(np.sum(log2_binom(kg_act + nb - 1, nb - 1)))
        row_restore = 0.0 if nb == 1 else float((gammaln(N + 1.0) - gammaln(n_b + 1.0).sum()) / LN2)
        tot_u = (pos_data + base_const + 4.0 + split_hdr + row_restore) / nnz
        if tot_u < best_u_bits:
            best_u_bits = float(tot_u)
            best_u_w = int(br)

    sp_dp_bits, sp_dp_B = _solve_dp(s_rows_sp, None)

    # 2. Cell-state + depth (`(cluster, row_nnz)`) variable-band DP
    r_cl, cl_cuts = _sort_rows_by_state_and_depth(c, k_clusters=32)
    inv_cl = np.empty(N, dtype=np.int64)
    inv_cl[r_cl] = np.arange(N, dtype=np.int64)
    s_rows_cl = inv_cl[c.rows]
    cl_dp_bits, cl_dp_B = _solve_dp(s_rows_cl, cl_cuts)

    strat_best = min(best_u_bits, cl_dp_bits) + 1.0 / float(nnz)
    return {
        "sparsity_uniform_band_two_part": float(best_u_bits),
        "sparsity_uniform_best_w": int(best_u_w),
        "sparsity_dp_band_two_part": float(sp_dp_bits),
        "sparsity_dp_best_B": int(sp_dp_B),
        "cluster_dp_band_two_part": float(cl_dp_bits),
        "cluster_dp_best_B": int(cl_dp_B),
        "stratified_enumerative_best": float(strat_best),
    }


class NBParams:
    """Fitted Negative-Binomial parameters `NB(mean = mu[k, g] * s[i], theta[g])`."""

    def __init__(self, genes: np.ndarray, mu: np.ndarray, theta: np.ndarray, depth: bool) -> None:
        self.genes = genes
        self.mu = mu
        self.theta = theta
        self.depth = depth


def _offsets(c: Counts, depth: bool) -> np.ndarray:
    return c.L.copy() if depth else np.ones(c.N, dtype=np.float64)


def _nodes(lab: np.ndarray, K: int, s: np.ndarray, nodes: int) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    q_cap = int(np.clip(nodes // max(K, 1), 4, 256))
    node = np.empty(len(s), dtype=np.int64)
    base = 0
    nval, nw, ncl = [], [], []
    for k in range(K):
        cells = np.flatnonzero(lab == k)
        if len(cells) == 0:
            continue
        order = cells[np.argsort(s[cells], kind="stable")]
        q = min(q_cap, len(order))
        grp = (np.arange(len(order), dtype=np.int64) * q) // len(order)
        node[order] = base + grp
        w_k = np.bincount(grp, minlength=q)
        nw.append(w_k)
        # Guard against zero-offset cells (`s == 0`) producing `0 / w_k = 0.0` safely
        nval.append(np.bincount(grp, weights=s[order], minlength=q) / np.maximum(w_k, 1))
        ncl.append(np.full(q, k, dtype=np.int64))
        base += q
    return node, np.concatenate(nval), np.concatenate(nw).astype(np.float64), np.concatenate(ncl)


def _fit_theta(
    c: Counts,
    lab: np.ndarray,
    K: int,
    s: np.ndarray,
    genes: np.ndarray,
    mu: np.ndarray,
    nodes: int,
    threads: int,
) -> np.ndarray:
    if len(genes) == 0:
        return np.zeros(0, dtype=np.float64)
    gpos = np.full(c.G, -1, dtype=np.int64)
    gpos[genes] = np.arange(len(genes), dtype=np.int64)
    node, nval, nw, ncl = _nodes(lab, K, s, nodes)
    nn = len(nval)
    keep = gpos[c.idx] >= 0
    gi = gpos[c.idx[keep]]
    xi = c.x[keep]
    ni = node[c.rows[keep]]
    Xn = np.bincount(ni * len(genes) + gi, weights=xi, minlength=nn * len(genes)).reshape(nn, len(genes))
    max_xi = int(xi.max()) if len(xi) > 0 else 1
    stride = max_xi + 1
    pk_vals, pk_cnts = np.unique(gi * stride + xi.astype(np.int64), return_counts=True)
    pg, px = np.divmod(pk_vals, stride)
    pc = pk_cnts.astype(np.float64)
    M_mat = np.maximum(mu[ncl] * nval[:, None], 1e-30)
    nt = max(1, int(threads))

    def loglik(th: np.ndarray) -> np.ndarray:
        lg = np.bincount(pg, weights=pc * (gammaln(px + th[pg]) - gammaln(th[pg])), minlength=len(genes))

        def part(sl: slice) -> np.ndarray:
            m_s, t_s = M_mat[:, sl], th[sl]
            return -(Xn[:, sl] * np.log(t_s + m_s)).sum(axis=0) - t_s * (nw[:, None] * np.log1p(m_s / t_s)).sum(axis=0)

        if nt == 1 or len(genes) <= 256:
            return lg + part(slice(0, len(genes)))
        out = np.empty(len(genes), dtype=np.float64)
        step = max(1, len(genes) // (4 * nt) + 1)
        sls = [slice(i, i + step) for i in range(0, len(genes), step)]
        with ThreadPoolExecutor(nt) as ex:
            for sl, val in zip(sls, ex.map(part, sls), strict=True):
                out[sl] = val
        return lg + out

    grid = np.linspace(LNTH_MIN, LNTH_MAX, 13)
    vals = np.stack([loglik(np.full(len(genes), np.exp(g))) for g in grid])
    best = vals.argmax(axis=0)
    lo = grid[np.maximum(best - 1, 0)]
    hi = grid[np.minimum(best + 1, len(grid) - 1)]
    r = (np.sqrt(5.0) - 1.0) / 2.0
    a = hi - r * (hi - lo)
    b = lo + r * (hi - lo)
    fa, fb = loglik(np.exp(a)), loglik(np.exp(b))
    for _ in range(16):
        left = fa > fb
        hi = np.where(left, b, hi)
        lo = np.where(left, lo, a)
        b2 = np.where(left, a, lo + r * (hi - lo))
        a2 = np.where(left, hi - r * (hi - lo), b)
        fnew = loglik(np.exp(np.where(left, a2, b2)))
        fa, fb = np.where(left, fnew, fb), np.where(left, fa, fnew)
        a, b = a2, b2
    ln_th = np.clip(np.rint((0.5 * (lo + hi) - LNTH_MIN) / LNTH_STEP) * LNTH_STEP + LNTH_MIN, LNTH_MIN, LNTH_MAX)
    return np.exp(ln_th)


def nb_fit(
    c: Counts,
    lab: np.ndarray,
    K: int,
    depth: bool,
    *,
    heldout: bool = False,
    shrink: float = 1.0,
    nodes: int = 1024,
    threads: int = 4,
) -> tuple[NBParams, dict[str, float]]:
    s = _offsets(c, depth)
    S_tot = max(float(s.sum()), 1e-12)
    bits: dict[str, float] = {}
    if heldout:
        genes = np.arange(c.G, dtype=np.int64)
        Tg = c.T + 0.5
    else:
        genes = np.flatnonzero(c.k > 0)
        Tg = c.T[genes]
        bits["gene_presence"] = float(c.G)
        bits["gene_totals"] = float(elias_delta(np.maximum(np.rint(Tg).astype(np.int64), 1)).sum())
    mu_g = Tg / S_tot
    if K == 1:
        mu = mu_g[None, :]
    else:
        Tk_full = np.bincount(lab[c.rows] * c.G + c.idx, weights=c.x, minlength=K * c.G).reshape(K, c.G)
        Tk = Tk_full[:, genes]
        Sk = np.bincount(lab, weights=s, minlength=K)
        sbar = S_tot / max(c.N, 1)
        if not heldout:
            u = np.rint(2.0 * np.sqrt(Tk))
            pred = np.rint(2.0 * np.sqrt(mu_g[None, :] * Sk[:, None]))
            bits["cluster_corrections"] = float(elias_gamma(zigzag(u - pred) + 1).sum())
            Tk = (u / 2.0) ** 2
        mu = (Tk + shrink * sbar * mu_g[None, :]) / np.maximum(Sk[:, None] + shrink * sbar, 1e-12)
    theta = _fit_theta(c, lab, K, s, genes, mu, nodes, threads)
    if heldout:
        theta = np.where(c.T > 0, theta, 1.0)
    elif len(theta) > 0:
        low = Tg < LOW_COUNT
        if np.any(low):
            theta[low] = np.exp(np.median(np.log(theta[low])))
        bits["dispersions"] = float(THETA_BITS * (int((~low).sum()) + int(np.any(low))))
    else:
        bits["dispersions"] = 0.0
    if depth:
        bits["cell_totals"] = float(elias_delta(np.rint(c.L).astype(np.int64) + 1).sum())
    return NBParams(genes, mu, theta, depth), bits


def nb_eval(c: Counts, p: NBParams, lab: np.ndarray, *, threads: int = 4) -> tuple[np.ndarray, np.ndarray]:
    if c.nnz == 0 or len(p.genes) == 0:
        return np.zeros(c.N, dtype=np.float64), np.zeros(c.N, dtype=np.float64)
    gpos = np.full(c.G, -1, dtype=np.int64)
    gpos[p.genes] = np.arange(len(p.genes), dtype=np.int64)
    if np.any(gpos[c.idx] < 0):
        raise ValueError("Nonzero count encountered in a zero-probability feature")
    s = _offsets(c, p.depth)
    th = p.theta
    nt = max(1, int(threads))

    # Fast exact path when `p.mu` has K == 1 cluster (`level_1` has 1 unique `s`; `level_2` on 42M-bin Stereo-seq
    # has ~250 unique integer library sizes `s` instead of evaluating `N * G = 1.1e12` dense `log1p` terms!)
    if p.mu.shape[0] == 1:
        u_s, inv_s = np.unique(s, return_inverse=True)
        if len(u_s) * 2 <= c.N or c.N * len(p.genes) >= 100_000_000:
            u_step = max(1, int(16_000_000 // max(len(p.genes), 1)))
            allterm_u = np.empty(len(u_s), dtype=np.float64)
            u_ranges = list(range(0, len(u_s), u_step))

            def _u_block(u0: int) -> None:
                u1 = min(len(u_s), u0 + u_step)
                m_u = p.mu[0][None, :] * u_s[u0:u1, None]
                allterm_u[u0:u1] = -(th[None, :] * np.log1p(m_u / th[None, :])).sum(axis=1)

            if nt == 1 or len(u_ranges) == 1:
                for u0 in u_ranges:
                    _u_block(u0)
            else:
                with ThreadPoolExecutor(nt) as ex:
                    list(ex.map(_u_block, u_ranges))

            nz_pos = np.zeros(c.N, dtype=np.float64)
            nz_val = np.zeros(c.N, dtype=np.float64)
            nz_step = 8_000_000
            for q0 in range(0, c.nnz, nz_step):
                q1 = min(c.nnz, q0 + nz_step)
                r = c.rows[q0:q1]
                x = c.x[q0:q1]
                g = gpos[c.idx[q0:q1]]
                t = th[g]
                m_nz = np.maximum(p.mu[0, g] * s[r], 1e-300)
                logp0 = -t * np.log1p(m_nz / t)
                log1m = np.log(np.maximum(-np.expm1(logp0), 1e-300))
                lognb = gammaln(x + t) - gammaln(t) - gammaln(x + 1.0) + logp0 + x * (np.log(m_nz) - np.log(t + m_nz))
                nz_pos += np.bincount(r, weights=logp0 - log1m, minlength=c.N)
                nz_val += np.bincount(r, weights=lognb - log1m, minlength=c.N)

            pos_cell = -(allterm_u[inv_s] - nz_pos) / LN2
            val_cell = -nz_val / LN2
            return pos_cell, val_cell

    pos_cell = np.empty(c.N, dtype=np.float64)
    val_cell = np.empty(c.N, dtype=np.float64)
    step = max(256, int(16_000_000 // max(len(p.genes), 1)))

    def block(c0: int) -> None:
        sl = slice(c0, min(c0 + step, c.N))
        m_dense = p.mu[lab[sl]] * s[sl, None]
        allterm = -(th[None, :] * np.log1p(m_dense / th[None, :])).sum(axis=1)
        q = slice(int(c.ptr[sl.start]), int(c.ptr[sl.stop]))
        r = c.rows[q] - sl.start
        x = c.x[q]
        g = gpos[c.idx[q]]
        t = th[g]
        m_nz = np.maximum(p.mu[lab[c.rows[q]], g] * s[c.rows[q]], 1e-300)
        logp0 = -t * np.log1p(m_nz / t)
        log1m = np.log(np.maximum(-np.expm1(logp0), 1e-300))
        lognb = gammaln(x + t) - gammaln(t) - gammaln(x + 1.0) + logp0 + x * (np.log(m_nz) - np.log(t + m_nz))
        n = sl.stop - sl.start
        pos_cell[sl] = -(allterm - np.bincount(r, weights=logp0 - log1m, minlength=n)) / LN2
        val_cell[sl] = -np.bincount(r, weights=lognb - log1m, minlength=n) / LN2

    ranges = list(range(0, c.N, step))
    if nt == 1 or len(ranges) == 1:
        for r0 in ranges:
            block(r0)
    else:
        with ThreadPoolExecutor(nt) as ex:
            list(ex.map(block, ranges))
    return pos_cell, val_cell


def nb_in_sample(c: Counts, K: int, depth: bool, *, lab: np.ndarray | None = None, threads: int = 4) -> dict[str, Any]:
    if lab is None:
        lab = np.zeros(c.N, dtype=np.int64)
    p, bits = nb_fit(c, lab, K, depth, threads=threads)
    if K > 1:
        n_grp = np.bincount(lab, minlength=K)
        bits["cluster_labels"] = float((K - 1) * np.log2(len(lab) + 1) + log2_multinom(n_grp))
    pos, val = nb_eval(c, p, lab, threads=threads)
    return {
        "positions": float(pos.sum()),
        "values": float(val.sum()),
        "params": float(sum(bits.values())),
        "param_parts": bits,
        "theta_median": float(np.median(p.theta)) if len(p.theta) > 0 else 1.0,
    }


def _per_nnz(r: dict[str, Any], nnz: int) -> dict[str, Any]:
    denom = max(int(nnz), 1)
    out: dict[str, Any] = {k: float(r[k]) / denom for k in ("positions", "values", "params") if k in r}
    out["total_bits_per_nnz"] = float(sum(out[k] for k in ("positions", "values", "params") if k in out))
    if "param_parts" in r:
        out["param_parts"] = {k: float(v) / denom for k, v in r["param_parts"].items()}
    if "theta_median" in r:
        out["theta_median"] = float(r["theta_median"])
    return out


def compute_entropy_floor(
    csr_or_counts: sp.spmatrix | sp.sparray | Counts,
    *,
    threads: int | None = None,
) -> dict[str, Any]:
    """Compute exact two-part Shannon / NB code-length floor (`level_0`, `level_1`, `level_2`) in `bits/nnz`."""
    t0 = time.perf_counter()
    nt = int(threads or min(16, os.cpu_count() or 4))
    c = csr_or_counts if isinstance(csr_or_counts, Counts) else Counts.from_csr(csr_or_counts)
    nnz = max(c.nnz, 1)

    r0 = _per_nnz(global_code(c), nnz)
    p1 = per_feature_positions(c)
    emp = per_feature_empirical_code(c)
    emp_two_part = _per_nnz(emp, nnz)
    strat = compute_stratified_enumerative_bounds(c, emp)
    r1 = _per_nnz(nb_in_sample(c, 1, depth=False, threads=nt), nnz)
    r2 = _per_nnz(nb_in_sample(c, 1, depth=True, threads=nt), nnz)

    nz_per_cell = np.diff(c.ptr)
    return {
        "n_obs": c.N,
        "n_vars": c.G,
        "n_vars_detected": int((c.k > 0).sum()),
        "nnz": c.nnz,
        "density": float(c.nnz / max(c.N * c.G, 1)),
        "median_nnz_per_obs": float(np.median(nz_per_cell)) if c.N > 0 else 0.0,
        "median_counts_per_obs": float(np.median(c.L)) if c.N > 0 else 0.0,
        "frac_values_eq_1": float((c.x == 1).mean()) if c.nnz > 0 else 0.0,
        "frac_values_le_3": float((c.x <= 3).mean()) if c.nnz > 0 else 0.0,
        "max_value": int(c.x.max()) if c.nnz > 0 else 0,
        "column_shannon_entropy": float(emp["shannon_total"] / nnz),
        "column_enumerative_two_part": emp_two_part["total_bits_per_nnz"],
        "sparsity_uniform_band_two_part": strat["sparsity_uniform_band_two_part"],
        "sparsity_dp_band_two_part": strat["sparsity_dp_band_two_part"],
        "cluster_dp_band_two_part": strat["cluster_dp_band_two_part"],
        "stratified_enumerative_best": strat["stratified_enumerative_best"],
        "level_0_global": r0["total_bits_per_nnz"],
        "level_1_per_feature": r1["total_bits_per_nnz"],
        "level_2_feature_plus_depth": r2["total_bits_per_nnz"],
        "per_feature_positions_enumerative": float((p1["positions"] + p1["params"]) / nnz),
        "models": {
            "column_shannon": {
                "positions": float(emp["shannon_positions"] / nnz),
                "values": float(emp["shannon_values"] / nnz),
                "total_bits_per_nnz": float(emp["shannon_total"] / nnz),
            },
            "column_enumerative_two_part": emp_two_part,
            "stratified_enumerative": strat,
            "level_0_global": r0,
            "level_1_per_feature": r1,
            "level_2_feature_plus_depth": r2,
        },
        "elapsed_s": float(time.perf_counter() - t0),
    }


# ---------------------------------------------------------------------------
# Container Size Measurement & Archival Baselines (`gzip-4`, `lzf`, `zstd`)
# ---------------------------------------------------------------------------


def path_total_bytes(path: str | os.PathLike[str]) -> int:
    """Return exact on-disk size in bytes of a file or directory tree (deduplicating hard links by inode)."""
    p = Path(path)
    if not p.exists():
        return 0
    if p.is_file():
        return int(p.stat().st_size)
    seen_inodes: set[tuple[int, int]] = set()
    total = 0
    for root, _, files in os.walk(p):
        for fn in files:
            fp = Path(root) / fn
            try:
                st = fp.stat()
            except OSError:
                continue
            if st.st_nlink > 1 and st.st_ino > 0:
                key = (int(st.st_dev), int(st.st_ino))
                if key in seen_inodes:
                    continue
                seen_inodes.add(key)
            total += int(st.st_size)
    return total


def _fsync_single_file(fp: Path) -> None:
    mode = "r+b" if os.name == "nt" else "rb"
    try:
        with open(fp, mode) as f:
            os.fsync(f.fileno())
    except (OSError, PermissionError):
        pass


def fsync_tree(path: str | os.PathLike[str]) -> None:
    """Fsync a file or every file in a directory tree for durable write timing."""
    p = Path(path)
    if not p.exists():
        return
    if p.is_file():
        _fsync_single_file(p)
        return
    for root, _, files in os.walk(p):
        for fn in files:
            _fsync_single_file(Path(root) / fn)


def write_anndata_zarr_controlled(adata: Any, path: str | os.PathLike[str], *, compression: str = "none") -> None:
    """Write `AnnData` to `.zarr` with explicit `none` or `zstd` codec on `X` and `layers`."""
    import anndata as ad
    import zarr

    z_major = int(str(getattr(zarr, "__version__", "2")).split(".")[0])
    zg = zarr.open_group(str(path), mode="w")

    if z_major >= 3:
        if compression == "none":
            comp_kw: dict[str, Any] = {"compressors": ()}
        elif compression == "zstd":
            from zarr.codecs import BloscCodec

            comp_kw = {"compressors": (BloscCodec(cname="zstd", clevel=3, shuffle="bitshuffle"),)}
        else:
            raise ValueError(f"Unsupported Zarr compression={compression!r}")
    else:
        if compression == "none":
            comp_kw = {"compressor": None}
        elif compression == "zstd":
            import numcodecs

            comp_kw = {"compressor": numcodecs.Blosc(cname="zstd", clevel=3, shuffle=numcodecs.Blosc.BITSHUFFLE)}
        else:
            raise ValueError(f"Unsupported Zarr compression={compression!r}")

    def _cb(write_func, store, elem_name, elem, dataset_kwargs, iospec):
        del iospec
        if elem_name in ("/X", "X") or str(elem_name).startswith(("/layers/", "layers/")):
            dataset_kwargs = {**dataset_kwargs, **comp_kw}
        return write_func(store, elem_name, elem, dataset_kwargs=dataset_kwargs)

    ad.experimental.write_dispatched(zg, "/", adata, callback=_cb)


def _byteshuffle_4b(arr: np.ndarray) -> bytes:
    """Byte-transpose a 1D `int32`/`uint32`/`float32` array (`[n, 4] -> [4, n]`) before entropy coding."""
    c = np.ascontiguousarray(arr)
    if c.size == 0:
        return b""
    return c.view(np.uint8).reshape(-1, c.dtype.itemsize).T.tobytes()


def _zstd22_compress(buf: bytes) -> bytes:
    """Standalone Zstandard `--ultra` `level=22` (bypasses C-Blosc's `clevel <= 9` clamp)."""
    if not buf:
        return b""
    try:
        import numcodecs

        return bytes(numcodecs.Zstd(level=22).encode(buf))
    except Exception:
        import zstandard as zstd

        return zstd.ZstdCompressor(level=22).compress(buf)


def _measure_max_compression_codecs(
    csr_i32: sp.csr_matrix,
    *,
    level2_bits_per_nnz: float | None = None,
    threads: int | None = None,
) -> dict[str, dict[str, Any]]:
    """Measure aggressive max-effort compression baselines (`ByteShuffle + Zstd-22` and `LZMA-9e`)
    on standard `int32` CSR and CSC sparse arrays (`data: int32, indices: int32, indptr: int32`).
    """
    import lzma

    nt = max(1, int(threads or min(16, os.cpu_count() or 4)))
    n_obs, n_vars = csr_i32.shape
    full_nnz = max(int(csr_i32.nnz), 1)

    sampled_rows: int | None = None
    if csr_i32.nnz > 130_000_000 and n_obs > 20_480:
        csr_work = csr_i32[:20_480].tocsr()
        csr_work.sort_indices()
        sampled_rows = int(csr_work.shape[0])
    else:
        csr_work = csr_i32

    work_nnz = max(int(csr_work.nnz), 1)
    scale_factor = float(full_nnz) / float(work_nnz)
    csc_work = csr_work.tocsc()
    csc_work.sort_indices()

    def _build_nnz_chunks(mat: sp.spmatrix, n_major: int, target_nnz: int = 262_144) -> list[tuple[np.ndarray, np.ndarray, np.ndarray]]:
        ip = mat.indptr
        chunks: list[tuple[np.ndarray, np.ndarray, np.ndarray]] = []
        i0 = 0
        while i0 < max(n_major, 1):
            if n_major == 0:
                break
            target_end = int(ip[i0]) + target_nnz
            i1 = int(np.searchsorted(ip, target_end, side="left"))
            i1 = min(n_major, max(i0 + 1, i1))
            p0, p1 = int(ip[i0]), int(ip[i1])
            sub_ip = (ip[i0 : i1 + 1] - p0).astype(np.int32)
            chunks.append(
                (
                    mat.data[p0:p1].astype(np.int32, copy=False),
                    mat.indices[p0:p1].astype(np.int32, copy=False),
                    sub_ip,
                )
            )
            i0 = i1
        return chunks

    # Build ~262,144-nnz (~3.1 MB) row-stripe CSR chunks and column-stripe CSC chunks for even multi-core scaling
    csr_chunks = _build_nnz_chunks(csr_work, csr_work.shape[0], target_nnz=262_144)
    csc_chunks = _build_nnz_chunks(csc_work, csc_work.shape[1], target_nnz=262_144)

    def _zstd22_chunk(trip: tuple[np.ndarray, np.ndarray, np.ndarray]) -> int:
        d, idx, ip = trip
        return (
            len(_zstd22_compress(_byteshuffle_4b(d)))
            + len(_zstd22_compress(_byteshuffle_4b(idx)))
            + len(_zstd22_compress(_byteshuffle_4b(ip)))
            + 24  # 3 x uint64 chunk framing lengths
        )

    def _lzma9e_chunk(trip: tuple[np.ndarray, np.ndarray, np.ndarray]) -> int:
        d, idx, ip = trip
        raw = np.ascontiguousarray(d).tobytes() + np.ascontiguousarray(idx).tobytes() + np.ascontiguousarray(ip).tobytes()
        if not raw:
            return 8
        return len(lzma.compress(raw, preset=9 | lzma.PRESET_EXTREME)) + 8

    res: dict[str, dict[str, Any]] = {}
    with ThreadPoolExecutor(nt) as ex:
        for cname, chunks_in, fn, desc in (
            ("csr-byteshuffle-zstd22", csr_chunks, _zstd22_chunk, "CSR int32 + 4B ByteShuffle + standalone Zstd(level=22)"),
            ("csc-byteshuffle-zstd22", csc_chunks, _zstd22_chunk, "CSC int32 + 4B ByteShuffle + standalone Zstd(level=22)"),
            ("csr-lzma-9e", csr_chunks, _lzma9e_chunk, "CSR int32 + LZMA(preset=9|PRESET_EXTREME)"),
            ("csc-lzma-9e", csc_chunks, _lzma9e_chunk, "CSC int32 + LZMA(preset=9|PRESET_EXTREME)"),
        ):
            t0 = time.perf_counter()
            comp_work_bytes = sum(ex.map(fn, chunks_in)) if chunks_in else 0
            el = time.perf_counter() - t0
            bpn = 8.0 * comp_work_bytes / work_nnz
            est_bytes = int(round(comp_work_bytes * scale_factor))
            entry: dict[str, Any] = {
                "bytes": est_bytes,
                "bits_per_nnz": bpn,
                "write_s": el * scale_factor,
                "array_dtypes": "int32 data + int32 indices + int32 indptr",
                "codec_detail": desc,
            }
            if sampled_rows is not None:
                entry["sampled_rows"] = sampled_rows
            if level2_bits_per_nnz and level2_bits_per_nnz > 0:
                entry["ratio_to_level2_floor"] = bpn / level2_bits_per_nnz
            res[cname] = entry
    return res


def measure_archival_containers(
    csr_counts: sp.csr_matrix,
    *,
    obs: Any = None,
    var: Any = None,
    level2_bits_per_nnz: float | None = None,
    include_sscm: bool = True,
    include_bpcells: bool = False,
    include_max_codecs: bool = True,
    threads: int | None = None,
) -> dict[str, dict[str, Any]]:
    """Build and measure on-disk container sizes (`bytes`, `bits/nnz`, `ratio_to_level2`, `write_s`)."""
    import anndata as ad
    import h5py
    import pandas as pd
    import zarr

    import sscm

    sscm.scverse.register_all()
    csr_i32 = sp.csr_matrix(csr_counts, dtype=np.int32)
    csr_i32.sort_indices()
    n_obs, n_vars = csr_i32.shape
    nnz = max(int(csr_i32.nnz), 1)
    has_meta = obs is not None or var is not None
    obs_df = (obs.copy() if obs is not None else pd.DataFrame(index=[f"c{i}" for i in range(n_obs)])) if has_meta else None
    var_df = (var.copy() if var is not None else pd.DataFrame(index=[f"g{j}" for j in range(n_vars)])) if has_meta else None

    out: dict[str, dict[str, Any]] = {}

    def _rec(name: str, path: Path, elapsed_s: float) -> None:
        sz = path_total_bytes(path)
        bpn = 8.0 * sz / nnz
        entry: dict[str, Any] = {
            "bytes": sz,
            "bits_per_nnz": bpn,
            "write_s": elapsed_s,
        }
        if level2_bits_per_nnz and level2_bits_per_nnz > 0:
            entry["ratio_to_level2_floor"] = bpn / level2_bits_per_nnz
        out[name] = entry

    z_major = int(str(getattr(zarr, "__version__", "2")).split(".")[0])

    def _write_csr_zarr_elem(path: Path, compression: str) -> None:
        zg = zarr.open_group(str(path), mode="w")
        if z_major >= 3:
            if compression == "none":
                comp_kw: dict[str, Any] = {"compressors": ()}
            else:
                from zarr.codecs import BloscCodec

                comp_kw = {"compressors": (BloscCodec(cname="zstd", clevel=3, shuffle="bitshuffle"),)}
        else:
            if compression == "none":
                comp_kw = {"compressor": None}
            else:
                import numcodecs

                comp_kw = {"compressor": numcodecs.Blosc(cname="zstd", clevel=3, shuffle=numcodecs.Blosc.BITSHUFFLE)}

        def _cb(write_func, store, elem_name, elem, dataset_kwargs, iospec):
            del iospec
            if elem_name in ("/X", "X") or str(elem_name).startswith(("/X/", "X/")):
                dataset_kwargs = {**dataset_kwargs, **comp_kw}
            return write_func(store, elem_name, elem, dataset_kwargs=dataset_kwargs)

        ad.experimental.write_dispatched(zg, "X", csr_i32, callback=_cb)

    with tempfile.TemporaryDirectory(prefix="sscm_bench_containers_") as td:
        root = Path(td)
        if include_sscm:
            t0 = time.perf_counter()
            raw_m = sscm.SSCMMatrix(csr_i32, dtype=np.int32)
            p_ch5 = root / "sscm.h5ad"
            if has_meta:
                ac = ad.AnnData(X=raw_m, obs=obs_df, var=var_df)
                ac.write_h5ad(p_ch5)
            else:
                with h5py.File(p_ch5, "w") as hf:
                    ad.io.write_elem(hf, "X", raw_m)
            fsync_tree(p_ch5)
            _rec("sscm-h5ad", p_ch5, time.perf_counter() - t0)

            t0 = time.perf_counter()
            p_czr = root / "sscm.zarr"
            if has_meta:
                ac.write_zarr(p_czr)
            else:
                zg_c = zarr.open_group(str(p_czr), mode="w")
                ad.io.write_elem(zg_c, "X", raw_m)
            fsync_tree(p_czr)
            _rec("sscm-zarr", p_czr, time.perf_counter() - t0)

        a_csr = ad.AnnData(X=csr_i32, obs=obs_df, var=var_df) if has_meta else None

        # Uncompressed h5ad
        t0 = time.perf_counter()
        p_h5 = root / "csr.h5ad"
        if a_csr is not None:
            a_csr.write_h5ad(p_h5)
        else:
            with h5py.File(p_h5, "w") as hf:
                ad.io.write_elem(hf, "X", csr_i32)
        fsync_tree(p_h5)
        _rec("csr-h5ad", p_h5, time.perf_counter() - t0)

        # Archival h5ad gzip-4
        t0 = time.perf_counter()
        p_gz = root / "csr_gzip4.h5ad"
        if a_csr is not None:
            a_csr.write_h5ad(p_gz, compression="gzip", compression_opts=4)
        else:
            with h5py.File(p_gz, "w") as hf:
                ad.io.write_elem(hf, "X", csr_i32, dataset_kwargs={"compression": "gzip", "compression_opts": 4})
        fsync_tree(p_gz)
        _rec("csr-h5ad-gzip4", p_gz, time.perf_counter() - t0)

        # Archival h5ad lzf
        t0 = time.perf_counter()
        p_lzf = root / "csr_lzf.h5ad"
        if a_csr is not None:
            a_csr.write_h5ad(p_lzf, compression="lzf")
        else:
            with h5py.File(p_lzf, "w") as hf:
                ad.io.write_elem(hf, "X", csr_i32, dataset_kwargs={"compression": "lzf"})
        fsync_tree(p_lzf)
        _rec("csr-h5ad-lzf", p_lzf, time.perf_counter() - t0)

        # Uncompressed zarr
        t0 = time.perf_counter()
        p_zr = root / "csr.zarr"
        if a_csr is not None:
            write_anndata_zarr_controlled(a_csr, p_zr, compression="none")
        else:
            _write_csr_zarr_elem(p_zr, compression="none")
        fsync_tree(p_zr)
        _rec("csr-zarr", p_zr, time.perf_counter() - t0)

        # Archival zarr blosc-zstd
        t0 = time.perf_counter()
        p_zstd = root / "csr_zstd.zarr"
        if a_csr is not None:
            write_anndata_zarr_controlled(a_csr, p_zstd, compression="zstd")
        else:
            _write_csr_zarr_elem(p_zstd, compression="zstd")
        fsync_tree(p_zstd)
        _rec("csr-zarr-zstd", p_zstd, time.perf_counter() - t0)

        if include_max_codecs:
            out.update(
                _measure_max_compression_codecs(
                    csr_i32,
                    level2_bits_per_nnz=level2_bits_per_nnz,
                    threads=threads,
                )
            )

        if include_bpcells:
            from .adapters.bpcells import BPCellsWorkerBridge, probe_bpcells_runtime

            ok, _ = probe_bpcells_runtime()
            if ok:
                br = BPCellsWorkerBridge(threads=max(1, int(threads or 4)))
                try:
                    bp_src = root / "_bp_unpacked_src"
                    if csr_i32.nnz >= 1_500_000_000:
                        ch_step = 200_000
                        ch_dirs: list[str] = []
                        for ci, r0 in enumerate(range(0, n_obs, ch_step)):
                            r1 = min(n_obs, r0 + ch_step)
                            sub_c = csr_i32[r0:r1]
                            ch_d = root / f"_bp_ch_{ci}"
                            cip_s = br.write_bin(f"cip_{ci}", sub_c.indptr.astype(np.int32))
                            cidx_s = br.write_bin(f"cidx_{ci}", sub_c.indices.astype(np.int32))
                            cdat_s = br.write_bin(f"cdat_{ci}", sub_c.data.astype(np.float64))
                            try:
                                br.request(
                                    {
                                        "cmd": "stage_source",
                                        "src_dir": str(ch_d),
                                        "indptr": cip_s,
                                        "indices": cidx_s,
                                        "data": cdat_s,
                                        "n_obs": r1 - r0,
                                        "n_vars": n_vars,
                                    }
                                )
                            finally:
                                for ts in (cip_s, cidx_s, cdat_s):
                                    Path(ts["file"]).unlink(missing_ok=True)
                            ch_dirs.append(str(ch_d))
                        br.request({"cmd": "merge_source_chunks", "chunk_dirs": ch_dirs, "src_dir": str(bp_src)})
                    else:
                        ip_s = br.write_bin("src_ip", csr_i32.indptr.astype(np.int32))
                        idx_s = br.write_bin("src_idx", csr_i32.indices.astype(np.int32))
                        dat_s = br.write_bin("src_dat", csr_i32.data.astype(np.float64))
                        try:
                            br.request(
                                {
                                    "cmd": "stage_source",
                                    "src_dir": str(bp_src),
                                    "indptr": ip_s,
                                    "indices": idx_s,
                                    "data": dat_s,
                                    "n_obs": n_obs,
                                    "n_vars": n_vars,
                                }
                            )
                        finally:
                            for ts in (ip_s, idx_s, dat_s):
                                Path(ts["file"]).unlink(missing_ok=True)

                    for sys_name, orient, backend in (
                        ("bpcells-cell", "cell", "dir"),
                        ("bpcells-feature", "feature", "dir"),
                        ("bpcells-cell-h5", "cell", "h5"),
                        ("bpcells-feature-h5", "feature", "h5"),
                    ):
                        st_dir = root / sys_name
                        st_dir.mkdir(parents=True, exist_ok=True)
                        dst_p = st_dir / ("bpcells.h5" if backend == "h5" else "bpcells_dir")
                        _, el, _, _, _ = br.run_timed(
                            "write",
                            {
                                "src_dir": str(bp_src),
                                "dst": str(dst_p),
                                "orient": orient,
                                "backend": backend,
                                "tmp_dir": str(st_dir / "_tmp_w"),
                            },
                        )
                        _rec(sys_name, dst_p, el)
                finally:
                    br.close()

    return out
