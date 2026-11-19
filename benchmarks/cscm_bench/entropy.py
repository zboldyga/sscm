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
    stride = int(vals_i64.max()) + 1
    uk, cnt = np.unique(c.idx * stride + vals_i64, return_counts=True)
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
        "params": pos_hdr + val_hdr,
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
    pos_cell = np.empty(c.N, dtype=np.float64)
    val_cell = np.empty(c.N, dtype=np.float64)
    step = max(1, int(4_000_000 // max(len(p.genes), 1)))
    nt = max(1, int(threads))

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


def measure_archival_containers(
    csr_counts: sp.csr_matrix,
    *,
    obs: Any = None,
    var: Any = None,
    level2_bits_per_nnz: float | None = None,
    include_cscm: bool = True,
    include_bpcells: bool = False,
) -> dict[str, dict[str, Any]]:
    """Build and measure on-disk container sizes (`bytes`, `bits/nnz`, `ratio_to_level2`, `write_s`)."""
    import anndata as ad
    import pandas as pd

    import cscm

    cscm.scverse.register_all()
    csr_i32 = sp.csr_matrix(csr_counts, dtype=np.int32)
    csr_i32.sort_indices()
    n_obs, n_vars = csr_i32.shape
    nnz = max(int(csr_i32.nnz), 1)
    obs_df = obs.copy() if obs is not None else pd.DataFrame(index=[f"c{i}" for i in range(n_obs)])
    var_df = var.copy() if var is not None else pd.DataFrame(index=[f"g{j}" for j in range(n_vars)])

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

    with tempfile.TemporaryDirectory(prefix="cscm_bench_containers_") as td:
        root = Path(td)
        if include_cscm:
            t0 = time.perf_counter()
            raw_m = cscm.CSCMMatrix(csr_i32, dtype=np.int32)
            ac = ad.AnnData(X=raw_m, obs=obs_df, var=var_df)
            p_ch5 = root / "cscm.h5ad"
            ac.write_h5ad(p_ch5)
            fsync_tree(p_ch5)
            _rec("cscm-h5ad", p_ch5, time.perf_counter() - t0)

            t0 = time.perf_counter()
            p_czr = root / "cscm.zarr"
            ac.write_zarr(p_czr)
            fsync_tree(p_czr)
            _rec("cscm-zarr", p_czr, time.perf_counter() - t0)

        a_csr = ad.AnnData(X=csr_i32, obs=obs_df, var=var_df)

        # Uncompressed h5ad
        t0 = time.perf_counter()
        p_h5 = root / "csr.h5ad"
        a_csr.write_h5ad(p_h5)
        fsync_tree(p_h5)
        _rec("csr-h5ad", p_h5, time.perf_counter() - t0)

        # Archival h5ad gzip-4
        t0 = time.perf_counter()
        p_gz = root / "csr_gzip4.h5ad"
        a_csr.write_h5ad(p_gz, compression="gzip", compression_opts=4)
        fsync_tree(p_gz)
        _rec("csr-h5ad-gzip4", p_gz, time.perf_counter() - t0)

        # Archival h5ad lzf
        t0 = time.perf_counter()
        p_lzf = root / "csr_lzf.h5ad"
        a_csr.write_h5ad(p_lzf, compression="lzf")
        fsync_tree(p_lzf)
        _rec("csr-h5ad-lzf", p_lzf, time.perf_counter() - t0)

        # Uncompressed zarr
        t0 = time.perf_counter()
        p_zr = root / "csr.zarr"
        write_anndata_zarr_controlled(a_csr, p_zr, compression="none")
        fsync_tree(p_zr)
        _rec("csr-zarr", p_zr, time.perf_counter() - t0)

        # Archival zarr blosc-zstd
        t0 = time.perf_counter()
        p_zstd = root / "csr_zstd.zarr"
        write_anndata_zarr_controlled(a_csr, p_zstd, compression="zstd")
        fsync_tree(p_zstd)
        _rec("csr-zarr-zstd", p_zstd, time.perf_counter() - t0)

        if include_bpcells:
            from .adapters.bpcells import BPCellsAdapter, probe_bpcells_runtime

            ok, _ = probe_bpcells_runtime()
            if ok:
                from .data import make_ephemeral_bundle_from_csr

                eb = make_ephemeral_bundle_from_csr(csr_i32, root / "ephem_bundle")
                for sys_name in ("bpcells-cell", "bpcells-feature", "bpcells-cell-h5", "bpcells-feature-h5"):
                    adp = BPCellsAdapter(sys_name)
                    try:
                        st_dir = root / sys_name
                        t0 = time.perf_counter()
                        adp.ingest_chunks(eb, st_dir)
                        el = time.perf_counter() - t0
                        _rec(sys_name, st_dir, el)
                    finally:
                        adp.close()

    return out
