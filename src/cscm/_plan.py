"""Write-time adaptive segment & dense-band planner for `cscm` (`S2c` v1.0).

Key properties:
- Adaptive dense bitmap bands (`ndense >= 0`): features enter dense bitmap bands only when their detection rate
  crosses `dense_p` (`~0.28`, where fixed bitmaps beat `CRice-64`/`EF-64`); ultra-sparse spatial and ATAC count
  matrices automatically choose `ndense = 0` (`D = 0`).
- Up to `MAX_SEG = 64` segments with sparse segment span capped so per-segment accumulators stay in L1/L2 cache
  even at `300k–500k+` features.
- Vectorized dynamic-programming cost model accounting for the `S`-bit `seg_mask`, conditional active-segment
  headers, and `CRice-64` + `EF-64` + `Bitmap-64` + `Absent-EF-64` position coding.
- Intra-segment ascending `src_of_stored` (`spec/FORMAT.md` §1.2) and store-wide tight header bit widths
  `(wm[s], wl[s])` so compressed cell records are self-contained and zero-decode byte-relocatable.
"""

from __future__ import annotations

import math
from dataclasses import dataclass

import numpy as np

MAX_SEG = 64


def _bw(x: int) -> int:
    return int(x).bit_length()


def compute_widths(
    seg_lo: np.ndarray | list[int] | tuple[int, ...],
    ndense: int,
    max_row_nnz: int | None = None,
    max_value: int | None = None,
    max_cell_excess: int | None = None,
) -> tuple[np.ndarray, np.ndarray]:
    """Compute provably safe, tight store-wide `(wm[S], wl[S])` bit widths for `S2c` cell headers."""
    seg_lo_arr = np.asarray(seg_lo, dtype=np.int64)
    S = max(0, len(seg_lo_arr) - 1)
    if S == 0:
        return np.zeros(0, dtype=np.uint8), np.zeros(0, dtype=np.uint8)

    wm = np.zeros(S, dtype=np.uint8)
    wl = np.ones(S, dtype=np.uint8)
    m_row = max(1, int(max_row_nnz)) if max_row_nnz is not None else (1 << 30)
    vmax = max(1, int(max_value)) if max_value is not None else (1 << 24)
    emax = max(0, int(max_cell_excess)) if max_cell_excess is not None else (m_row * max(vmax - 1, 0))

    for s in range(S):
        U = max(1, int(seg_lo_arr[s + 1] - seg_lo_arr[s]))
        M = min(U, m_row)
        # Note: spec/FORMAT.md §1.2 requires U <= 2**wm[s], while m in 1..M fits in _bw(M - 1).
        # Using _bw(U - 1) satisfies U <= 2**wm[s] and costs at most a couple bits on active headers,
        # or if m_row < U, wait: validate.c checks U <= (1 << wm[s])!
        wm[s] = 0 if U <= 1 else _bw(U - 1)

        bm_cp = ((M - 1) >> 6) * _bw(U - 1) if (M > 64 and U > 1024) else 0
        bm_max = U + bm_cp
        if s < ndense:
            pos_max = bm_max
        else:
            ef_ub = M * _bw(U) + 2 * M + 2 + ((M - 1) >> 6) * _bw(U)
            pos_max = min(bm_max, ef_ub)

        if vmax <= 1:
            val_max = 1
        elif vmax <= 128:
            k0 = _bw(vmax - 1)
            val_max = 7 + M * k0
        else:
            idx_w = _bw(M - 1) if M > 1 else 0
            raw_vw = _bw(vmax - 129)
            # In encode.c, raw_vw == 31 promotes to 32-bit overflow width (vw_code == 31 -> val_w == 32).
            val_w = 32 if raw_vw >= 31 else raw_vw
            n_ovf_max = min(M, max(1, emax // 128))
            val_max = 7 + 7 * M + idx_w + 5 + n_ovf_max * (idx_w + val_w)

        wl[s] = min(32, max(1, _bw(pos_max + val_max)))
    return wm, wl


def _enforce_intrasegment_ascending(order: np.ndarray, seg_lo: np.ndarray, G: int) -> tuple[np.ndarray, np.ndarray]:
    """Sort `src_of_stored` ascending within each active segment `[seg_lo[s], seg_lo[s+1])` and invert."""
    order = np.array(order, dtype=np.int32, copy=True)
    S = max(0, len(seg_lo) - 1)
    for s in range(S):
        a_s, b_s = int(seg_lo[s]), int(seg_lo[s + 1])
        if b_s - a_s > 1:
            order[a_s:b_s] = np.sort(order[a_s:b_s])
    inv = np.empty(G, dtype=np.int32)
    if G > 0:
        inv[order] = np.arange(G, dtype=np.int32)
    return np.ascontiguousarray(order, dtype=np.int32), np.ascontiguousarray(inv, dtype=np.int32)


@dataclass
class Layout:
    """In-memory segment and column permutation descriptor matching `cscm_layout` in C."""

    n_rows: int
    G: int
    seg_lo: np.ndarray  # int32 [S + 1]
    src_of_stored: np.ndarray  # int32 [G]
    stored_of_src: np.ndarray  # int32 [G]
    RG: int = 2048
    band: int = 256
    max_value: int = 0
    ndense: int = 0
    wm: np.ndarray | None = None
    wl: np.ndarray | None = None
    pos_mode: int = 0
    gene_nnz_exact: bool = True
    has_row_order: bool = False

    def __post_init__(self) -> None:
        self.RG = max(1, int(self.RG))
        self.band = max(1, int(self.band))
        self.max_value = max(0, int(self.max_value))
        self.seg_lo = np.ascontiguousarray(self.seg_lo, dtype=np.int32)
        self.src_of_stored = np.ascontiguousarray(self.src_of_stored, dtype=np.int32)
        self.stored_of_src = np.ascontiguousarray(self.stored_of_src, dtype=np.int32)
        if self.wm is None or self.wl is None:
            wm, wl = compute_widths(self.seg_lo, self.ndense, max_value=max(1, self.max_value))
            if self.wm is None:
                self.wm = wm
            if self.wl is None:
                self.wl = wl
        self.wm = np.ascontiguousarray(self.wm, dtype=np.uint8)
        self.wl = np.ascontiguousarray(self.wl, dtype=np.uint8)

    @property
    def S(self) -> int:
        return max(0, len(self.seg_lo) - 1)

    @property
    def D(self) -> int:
        return int(self.seg_lo[self.ndense]) if (self.S > 0 and self.ndense > 0) else 0

    def c_tuple(self) -> tuple:
        """Return the 12-tuple accepted by `cscm_parse_layout` in `module.c`."""
        return (
            int(self.G),
            int(self.S),
            int(self.ndense),
            int(self.RG),
            int(self.band),
            int(self.max_value),
            int(self.pos_mode),
            1 if self.gene_nnz_exact else 0,
            1 if self.has_row_order else 0,
            tuple(int(x) for x in self.seg_lo),
            tuple(int(x) for x in self.wm),
            tuple(int(x) for x in self.wl),
        )


def _dense_bands_cost(D: int, mbar_total: float, band: int, m_row: int, vmax: int) -> tuple[int, float]:
    """Expected bits per non-empty row across dense bitmap bands covering `[0, D)`."""
    if D <= 0:
        return 0, 0.0
    nb = max(1, -(-D // band))
    val_b = 5 if vmax <= 1 else min(8, _bw(min(vmax, 128) - 1) + 2)
    tot = 0.0
    for i in range(nb):
        b0 = int(round(D * i / nb))
        b1 = int(round(D * (i + 1) / nb))
        U = max(1, b1 - b0)
        mb = mbar_total * (U / D)
        p_act = 1.0 - math.exp(-mb) if mb < 40.0 else 1.0
        M = min(U, max(1, m_row))
        wm_est = 0 if U <= 1 else _bw(U - 1)
        wl_est = max(1, _bw(U + val_b * M + 8))
        tot += 1.0 + p_act * (U + wm_est + wl_est)
    return nb, tot


def _sparse_cost_matrix(
    pts: np.ndarray, cp: np.ndarray, max_span: int, m_row: int, vmax: int, pos_mode: int
) -> np.ndarray:
    """Vectorized upper-triangular expected bit cost `C[a, b]` for sparse segment `[pts[a], pts[b])`."""
    INF = np.inf
    U = pts[None, :] - pts[:, None]
    valid = (U > 0) & (U <= max_span)
    Uf = np.where(valid, U, 1).astype(np.float64)
    Ui = np.where(valid, U, 1).astype(np.int64)
    mbar = np.where(valid, cp[None, :] - cp[:, None], 0.0)

    p_act = np.where(mbar > 40.0, 1.0, -np.expm1(-np.maximum(mbar, 0.0)))
    p_act_safe = np.maximum(p_act, 1e-12)
    m_act = np.clip(mbar / p_act_safe, 1.0, Uf)

    # EF-64
    q_ef = np.maximum(1.0, np.floor(Uf / m_act))
    l_ef = np.maximum(0, np.floor(np.log2(q_ef)).astype(np.int64))
    c_ef = m_act * l_ef + m_act + ((Ui - 1) >> l_ef)

    # Bitmap-64
    c_bm = Uf

    # Absent-EF-64
    z = np.maximum(0.0, Uf - m_act)
    qz = np.maximum(1.0, np.floor(Uf / np.maximum(z, 1.0)))
    lz = np.maximum(0, np.floor(np.log2(qz)).astype(np.int64))
    c_aef = np.where((z >= 1.0) & (Ui <= 1024), z * lz + z + ((Ui - 1) >> lz), INF)

    pos_act = np.minimum(c_ef, np.minimum(c_bm, c_aef))

    if pos_mode == 0:
        gbar = np.maximum(0.0, (Uf - m_act) / m_act)
        k_cr = np.clip(np.floor(np.log2(np.maximum(gbar, 1.0))).astype(np.int64), 0, 15)
        ncp = np.floor(np.maximum(0.0, m_act - 1.0) / 64.0)
        c_cr = 4.0 + 32.0 * ncp + m_act * (k_cr + 1.0) + np.maximum(0.0, Uf - m_act) / np.ldexp(1.0, k_cr)
        pos_act = np.minimum(pos_act, np.where(Ui <= 65535, c_cr, INF))

    M_ub = np.minimum(Ui, max(1, m_row))
    wm = np.where(Ui <= 1, 0.0, np.ceil(np.log2(np.maximum(Ui, 2).astype(np.float64))))
    pos_ub = np.minimum(
        Uf, M_ub * np.maximum(0, np.floor(np.log2(np.maximum(1, Ui // np.maximum(M_ub, 1))))) + 2.0 * M_ub + 2.0
    )
    val_b = 5.0 if vmax <= 1 else float(min(9, _bw(min(vmax, 256) - 1) + 2))
    wl = np.ceil(np.log2(np.maximum(2.0, pos_ub + val_b * M_ub + 8.0)))
    hdr_act = wm + 2.0 + wl

    cost = np.where(mbar <= 1e-15, 1.0, 1.0 + p_act * (pos_act + hdr_act))
    return np.where(valid, cost, INF)


def plan_segments(
    gene_nnz: np.ndarray,
    n_rows: int,
    S: int | None = None,
    D_range: tuple[int, int] | None = None,
    D_step: int = 128,
    RG: int = 2048,
    cuts: str = "dp",
    *,
    band: int = 256,
    dense_p: float = 0.28,
    n_nonempty_rows: int | None = None,
    max_row_nnz: int | None = None,
    max_value: int | None = None,
    max_cell_excess: int | None = None,
    max_seg_span: int | None = None,
    pos_mode: int = 0,
    gene_nnz_exact: bool = True,
    has_row_order: bool = False,
) -> Layout:
    """Choose dense cutoff `D >= 0` and sparse segment boundaries `[D .. Gnz]` via vectorized DP."""
    gene_nnz = np.asarray(gene_nnz, dtype=np.int64)
    G = int(len(gene_nnz))
    RG = max(1, int(RG))
    band = max(1, int(band))
    mv_out = max(0, int(max_value)) if max_value is not None else 0

    if G == 0:
        return Layout(
            n_rows=int(n_rows),
            G=0,
            seg_lo=np.array([0], dtype=np.int32),
            src_of_stored=np.zeros(0, dtype=np.int32),
            stored_of_src=np.zeros(0, dtype=np.int32),
            RG=RG,
            band=band,
            max_value=0,
            ndense=0,
            wm=np.zeros(0, dtype=np.uint8),
            wl=np.zeros(0, dtype=np.uint8),
            pos_mode=pos_mode,
            gene_nnz_exact=gene_nnz_exact,
            has_row_order=has_row_order,
        )

    order = np.lexsort((np.arange(G, dtype=np.int64), -gene_nnz)).astype(np.int32)
    Gnz = int(np.sum(gene_nnz > 0))
    if Gnz == 0:
        inv = np.empty(G, dtype=np.int32)
        inv[order] = np.arange(G, dtype=np.int32)
        return Layout(
            n_rows=int(n_rows),
            G=G,
            seg_lo=np.array([0], dtype=np.int32),
            src_of_stored=order,
            stored_of_src=inv,
            RG=RG,
            band=band,
            max_value=0,
            ndense=0,
            wm=np.zeros(0, dtype=np.uint8),
            wl=np.zeros(0, dtype=np.uint8),
            pos_mode=pos_mode,
            gene_nnz_exact=gene_nnz_exact,
            has_row_order=has_row_order,
        )

    n_ne = max(1, int(n_nonempty_rows if n_nonempty_rows is not None else n_rows))
    m_row = (
        max(1, int(max_row_nnz))
        if max_row_nnz is not None
        else min(max(Gnz, 1), max(1, int(round(float(gene_nnz.sum()) / n_ne * 4.0))))
    )
    vmax = max(1, int(max_value)) if max_value is not None else 256

    p = gene_nnz[order][:Gnz] / n_ne
    cp = np.concatenate([[0.0], np.cumsum(p)])

    if S == 1:
        nd = 1 if (D_range is not None and D_range[0] > 0) else 0
        seg_lo = np.array([0, Gnz], dtype=np.int32)
        order_s, inv_s = _enforce_intrasegment_ascending(order, seg_lo, G)
        wm, wl = compute_widths(seg_lo, nd, max_row_nnz=max_row_nnz, max_value=vmax, max_cell_excess=max_cell_excess)
        return Layout(
            n_rows=int(n_rows),
            G=G,
            seg_lo=seg_lo,
            src_of_stored=order_s,
            stored_of_src=inv_s,
            RG=RG,
            band=band,
            max_value=mv_out,
            ndense=nd,
            wm=wm,
            wl=wl,
            pos_mode=pos_mode,
            gene_nnz_exact=gene_nnz_exact,
            has_row_order=has_row_order,
        )

    if D_range is not None:
        d0, d1 = int(D_range[0]), int(D_range[1])
        if Gnz <= d0 and d0 > 0:
            seg_lo = np.array([0, Gnz], dtype=np.int32)
            order_s, inv_s = _enforce_intrasegment_ascending(order, seg_lo, G)
            wm, wl = compute_widths(seg_lo, 1, max_row_nnz=max_row_nnz, max_value=vmax, max_cell_excess=max_cell_excess)
            return Layout(
                n_rows=int(n_rows),
                G=G,
                seg_lo=seg_lo,
                src_of_stored=order_s,
                stored_of_src=inv_s,
                RG=RG,
                band=band,
                max_value=mv_out,
                ndense=1,
                wm=wm,
                wl=wl,
                pos_mode=pos_mode,
                gene_nnz_exact=gene_nnz_exact,
                has_row_order=has_row_order,
            )
        Ds = [d for d in range(d0, min(d1, Gnz) + 1, max(1, D_step))] or [min(d0, Gnz)]
    else:
        d_cross = int(np.searchsorted(-p, -dense_p, side="right"))
        min_d = max(64, band // 2)
        max_d = min(Gnz, band * 24)
        if d_cross < min_d:
            Ds = [0]
        else:
            lo_d = max(min_d, ((d_cross - 512) // D_step) * D_step)
            hi_d = min(max_d, ((d_cross + 512 + D_step - 1) // D_step) * D_step)
            Ds = [0] + sorted({d for d in range(lo_d, hi_d + 1, D_step) if 0 < d <= max_d} | {min(d_cross, max_d)})

    if cuts == "even":
        D = Ds[-1]
        s_target = S if S is not None else min(MAX_SEG, max(2, math.ceil(max(Gnz - D, 1) / 4096) + (1 if D else 0)))
        s_rem = max(1, s_target - (1 if D else 0))
        if D >= Gnz:
            seg_lo = np.array([0, Gnz], dtype=np.int32)
            nd = 1 if D > 0 else 0
        else:
            rest = np.cumsum(gene_nnz[order][D:Gnz])
            lo = [0, D] if D > 0 else [0]
            for j in range(1, s_rem):
                c = D + int(np.searchsorted(rest, rest[-1] * j / s_rem))
                if lo[-1] < c < Gnz:
                    lo.append(c)
            lo.append(Gnz)
            seg_lo = np.array(sorted(set(lo)), dtype=np.int32)
            nd = 1 if D > 0 else 0
        order_s, inv_s = _enforce_intrasegment_ascending(order, seg_lo, G)
        wm, wl = compute_widths(seg_lo, nd, max_row_nnz=max_row_nnz, max_value=vmax, max_cell_excess=max_cell_excess)
        return Layout(
            n_rows=int(n_rows),
            G=G,
            seg_lo=seg_lo,
            src_of_stored=order_s,
            stored_of_src=inv_s,
            RG=RG,
            band=band,
            max_value=mv_out,
            ndense=nd,
            wm=wm,
            wl=wl,
            pos_mode=pos_mode,
            gene_nnz_exact=gene_nnz_exact,
            has_row_order=has_row_order,
        )

    max_nb = max((max(1, -(-d // band)) if d > 0 else 0) for d in Ds)
    max_s_total = min(MAX_SEG, S) if S is not None else MAX_SEG
    min_s_rem = max(1, max_s_total - max_nb)
    if max_seg_span is not None:
        span_cap = max(int(max_seg_span), math.ceil(Gnz / min_s_rem))
    elif S is not None:
        span_cap = max(4096, math.ceil(Gnz / max(1, S - (1 if max(Ds) > 0 else 0))) * 2)
    else:
        if Gnz <= 4096 * min_s_rem:
            span_cap = 4096
        elif Gnz <= 65535 * min_s_rem:
            span_cap = min(65535, max(8192, math.ceil(Gnz / min_s_rem)))
        else:
            span_cap = max(8192, math.ceil(Gnz / min_s_rem))

    cand = set(Ds) | {Gnz}
    for i in range(1, 64):
        cand.add(int(np.searchsorted(-p, -p[0] * (2.0 ** (-i / 2.0)), side="right")))
    n_grid = min(160, max(48, 2 * math.ceil(Gnz / max(span_cap, 1)) + 4))
    for f in np.linspace(0.0, 1.0, n_grid + 1):
        cand.add(int(round(f * Gnz)))
    raw_pts = sorted(c for c in cand if 0 <= c <= Gnz)
    pts_list = [raw_pts[0]]
    for c in raw_pts[1:]:
        while c - pts_list[-1] > span_cap:
            pts_list.append(pts_list[-1] + span_cap)
        if c > pts_list[-1]:
            pts_list.append(c)
    pts = np.array(pts_list, dtype=np.int64)
    d_to_idx = {int(v): idx for idx, v in enumerate(pts_list)}

    C_full = _sparse_cost_matrix(pts, cp[pts], span_cap, m_row, vmax, pos_mode)

    best: tuple[float, int, list[int]] | None = None
    for D in Ds:
        nb, d_cost = _dense_bands_cost(D, float(cp[D]), band, m_row, vmax)
        if D == Gnz:
            if nb <= MAX_SEG:
                total = d_cost
                if best is None or total < best[0]:
                    best = (total, D, [])
            continue
        if S is not None:
            s_rem = min(MAX_SEG - nb, S - (1 if D > 0 else 0))
        else:
            s_rem = MAX_SEG - nb
        if s_rem < 1:
            continue
        i0 = d_to_idx[D]
        C = C_full[i0:, i0:]
        m = C.shape[0]
        dp = np.full((s_rem + 1, m), np.inf, dtype=np.float64)
        arg = np.full((s_rem + 1, m), -1, dtype=np.int32)
        dp[0, 0] = 0.0
        for j in range(1, s_rem + 1):
            scores = dp[j - 1, :, None] + C
            a_best = np.argmin(scores, axis=0)
            v_best = scores[a_best, np.arange(m)]
            ok = np.isfinite(v_best)
            dp[j, ok] = v_best[ok]
            arg[j, ok] = a_best[ok]
        jbest = int(np.argmin(dp[1:, m - 1])) + 1
        if not np.isfinite(dp[jbest, m - 1]):
            continue
        total = d_cost + float(dp[jbest, m - 1])
        if best is None or total < best[0]:
            cuts_out: list[int] = []
            cur_i, cur_j = m - 1, jbest
            while cur_j > 0 and cur_i > 0:
                cuts_out.append(int(pts[i0 + cur_i]))
                cur_i = int(arg[cur_j, cur_i])
                cur_j -= 1
            best = (total, D, sorted(cuts_out))

    assert best is not None
    _, D_win, sparse_cuts = best
    if D_win > 0:
        seg_lo = np.array(sorted({0, D_win} | set(sparse_cuts)), dtype=np.int32)
        nd = 1
    else:
        seg_lo = np.array(sorted({0} | set(sparse_cuts)), dtype=np.int32)
        nd = 0
    order_s, inv_s = _enforce_intrasegment_ascending(order, seg_lo, G)
    wm, wl = compute_widths(seg_lo, nd, max_row_nnz=max_row_nnz, max_value=vmax, max_cell_excess=max_cell_excess)
    return Layout(
        n_rows=int(n_rows),
        G=G,
        seg_lo=seg_lo,
        src_of_stored=order_s,
        stored_of_src=inv_s,
        RG=RG,
        band=band,
        max_value=mv_out,
        ndense=nd,
        wm=wm,
        wl=wl,
        pos_mode=pos_mode,
        gene_nnz_exact=gene_nnz_exact,
        has_row_order=has_row_order,
    )


def plan_bands(
    gene_nnz: np.ndarray,
    gene_sum: np.ndarray,
    n_rows: int,
    band: int = 256,
    *,
    max_row_nnz: int | None = None,
    max_value: int | None = None,
    max_cell_excess: int | None = None,
    pos_mode: int = 0,
    gene_nnz_exact: bool = True,
    has_row_order: bool = False,
    **kw,
) -> Layout:
    """Plan `S2c` segments; if `D > 0`, sort `[0, D)` by mean count descending and split into `ceil(D / band)` bands."""
    band = max(1, int(band))
    lay = plan_segments(
        gene_nnz,
        n_rows,
        band=band,
        max_row_nnz=max_row_nnz,
        max_value=max_value,
        max_cell_excess=max_cell_excess,
        pos_mode=pos_mode,
        gene_nnz_exact=gene_nnz_exact,
        has_row_order=has_row_order,
        **kw,
    )
    G = lay.G
    if lay.S == 0:
        return lay

    # Reconstruct rank order before dense band split so `[0, D)` can be sorted by `gene_sum`
    gene_nnz_arr = np.asarray(gene_nnz, dtype=np.int64)
    order = np.lexsort((np.arange(G, dtype=np.int64), -gene_nnz_arr)).astype(np.int32)
    if lay.ndense > 0:
        D = int(lay.seg_lo[1])
        if D > 1:
            s0 = order[:D]
            mean = np.asarray(gene_sum, dtype=np.float64)[s0]
            order[:D] = s0[np.lexsort((np.arange(D, dtype=np.int64), -mean))]
        nb = max(1, -(-D // band))
        bands = [int(round(D * i / nb)) for i in range(nb + 1)]
        seg_lo = np.array(bands + [int(x) for x in lay.seg_lo[2:]], dtype=np.int32)
        nd = nb
    else:
        seg_lo = lay.seg_lo
        nd = 0

    if len(seg_lo) - 1 > MAX_SEG:
        raise ValueError(f"Planned {len(seg_lo) - 1} segments, exceeding MAX_SEG={MAX_SEG}")

    order_s, inv_s = _enforce_intrasegment_ascending(order, seg_lo, G)
    vmax = max(1, int(max_value)) if max_value is not None else 256
    mv_out = max(0, int(max_value)) if max_value is not None else 0
    wm, wl = compute_widths(seg_lo, nd, max_row_nnz=max_row_nnz, max_value=vmax, max_cell_excess=max_cell_excess)
    return Layout(
        n_rows=lay.n_rows,
        G=G,
        seg_lo=seg_lo,
        src_of_stored=order_s,
        stored_of_src=inv_s,
        RG=lay.RG,
        band=band,
        max_value=mv_out,
        ndense=nd,
        wm=wm,
        wl=wl,
        pos_mode=pos_mode,
        gene_nnz_exact=gene_nnz_exact,
        has_row_order=has_row_order,
    )
