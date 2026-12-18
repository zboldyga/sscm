"""Write-time scale-aware Tile Row and Tile Column layout planner for `sscm`.

Key properties:
- Physical occupancy regimes (`>= 0.94` and `0.84..0.94` for guarded `Absent-SEF-64`, `0.62..0.84`, `0.42..0.62`,
  and `dense_p..0.42` for `Bitmap-64`, plus half-octave `< dense_p` tiers for `Present-SEF-64`) paired with
  half-octave conditional count-scale stratification (`is_pure1 -> -1`, `floor(2 * log2(mu))`).
- Analytical `log1p`-variance cohort isolation on wide (`Gnz >= 16,384`) matrices: groups top high-variance marker
  columns and sparse variable columns into dedicated tiers from `(gene_nnz, gene_sum, col_sumsq)` alone so selective
  column queries avoid decoding wide background tiles.
- Closed-form 1D Negative Binomial 3-point octave mass split (`P(X == 1)` at octave `0`, mid-scale mass at
  `ceil(log2(mu))`, and tail mass at `ceil(log2(v95))`) reduced directly onto candidate intervals via `bincount`.
- Single-pass backward DP evaluated strictly on valid 1D `(va, vb)` transitions over `[0, Gnz)`, jointly scoring
  `{Bitmap-64, Present-SEF-64, Guarded Absent-SEF-64}`, `k in 0..22` bit-planes, dual-mode overflow, and exact
  `(wm[s], wl[s])` header widths.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Literal

import numpy as np

from ._lib import M as _sscm

MAX_TILE_COLS: int = _sscm.MAX_TILE_COLS
MAX_K: int = _sscm.MAX_K
MAX_TILE_ROW_SHIFT: int = getattr(_sscm, "MAX_TILE_ROW_SHIFT", 6)
MAX_TILE_ROWS: int = getattr(_sscm, "MAX_TILE_ROWS", 1 << MAX_TILE_ROW_SHIFT)
SSCM_MAX_K: int = MAX_K
ABSEF_GUARD_NUM: int = _sscm.ABSEF_GUARD_NUM
ABSEF_GUARD_DEN: int = _sscm.ABSEF_GUARD_DEN
_N_VAL_OCT = SSCM_MAX_K + 3
_K_CANDS = (0, 1, 2, 3, 4, 5, 6, 8, 10, 12, 14, 16, 19, SSCM_MAX_K)
_TILE_DECODE_AMORT_BITS = 6.0
_TR_SPLIT_NNZ_FLOOR = 640.0

CodecPreset = Literal["compact", "balanced", "fast"]
CODEC_PRESETS: dict[str, tuple[int, int, float]] = {
    "compact": (100, 100, 0.28),
    "balanced": (100, 80, 0.28),
    "fast": (74, 50, 0.19),
}


def resolve_codec_preset(codec_preset: CodecPreset = "balanced") -> tuple[int, int, float]:
    """Return `(sef_guard_pct, absef_guard_pct, default_dense_p)` for a named `codec_preset`."""
    if not isinstance(codec_preset, str) or codec_preset not in CODEC_PRESETS:
        valid = ", ".join(repr(k) for k in CODEC_PRESETS)
        raise ValueError(f"codec_preset must be one of {{{valid}}}, got {codec_preset!r}")
    return CODEC_PRESETS[codec_preset]


def _bw(x: int) -> int:
    return int(x).bit_length()


def _tile_row_shift_of(tile_rows: int) -> int:
    tr = int(tile_rows)
    if tr < 1 or tr > MAX_TILE_ROWS or (tr & (tr - 1)) != 0:
        valid = ", ".join(str(1 << k) for k in range(MAX_TILE_ROW_SHIFT + 1))
        raise ValueError(f"tile_rows must be a power of 2 in {{{valid}}}, got {tile_rows!r}")
    return (tr - 1).bit_length()


def choose_tile_rows(
    n_rows: int,
    n_cols: int,
    total_nnz: int,
    *,
    nnz_weighted_row_nnz: float | None = None,
) -> int:
    """Select uniform Tile Row height `tile_rows in {1, 2, 4, 8, 16, 32, 64}` from matrix sparsity."""
    if n_rows < 2048 or n_cols <= 0 or total_nnz <= 0:
        return 1
    mean_nnz = float(total_nnz) / float(n_rows)
    if mean_nnz >= 75.0:
        return 1
    if nnz_weighted_row_nnz is not None and nnz_weighted_row_nnz >= 90.0:
        return 1
    target_tr = max(2.0, 180.0 / max(mean_nnz, 1e-6))
    tr_shift = min(MAX_TILE_ROW_SHIFT, max(1, int(round(math.log2(target_tr)))))
    while tr_shift > 0 and ((int(n_cols) << tr_shift) > 0x7FFFFFFF or (1 << tr_shift) > n_rows):
        tr_shift -= 1
    return 1 << tr_shift


def resolve_tile_rows(
    n_rows: int,
    n_cols: int,
    total_nnz: int,
    tile_rows: int | None = None,
    *,
    nnz_weighted_row_nnz: float | None = None,
) -> int:
    """Validate an explicit `tile_rows` (`1, 2, 4, 8, 16, 32, 64`) or auto-select when `tile_rows is None`."""
    if tile_rows is None:
        return choose_tile_rows(n_rows, n_cols, total_nnz, nnz_weighted_row_nnz=nnz_weighted_row_nnz)
    tr_shift = _tile_row_shift_of(tile_rows)
    if tr_shift == 0 or n_rows <= 0 or n_cols <= 0 or total_nnz <= 0:
        return 1
    if (int(n_cols) << tr_shift) > 0x7FFFFFFF:
        raise ValueError(f"(n_cols * tile_rows) = ({n_cols} * {1 << tr_shift}) exceeds int32 maximum")
    return 1 << tr_shift


def compute_widths(
    tile_col_cuts: np.ndarray | list[int] | tuple[int, ...],
    ndense: int,
    max_row_nnz: int | None = None,
    max_value: int | None = None,
    max_cell_excess: int | None = None,
    *,
    tile_rows: int = 1,
    sef_guard_pct: int = 100,
    absef_guard_pct: int = 80,
) -> tuple[np.ndarray, np.ndarray]:
    """Compute provably safe, tight store-wide `(wm[n_tc], wl[n_tc])` bit widths for Tile Row headers."""
    cuts_arr = np.asarray(tile_col_cuts, dtype=np.int64)
    n_tc = max(0, len(cuts_arr) - 1)
    if n_tc == 0:
        return np.zeros(0, dtype=np.uint8), np.zeros(0, dtype=np.uint8)

    wm = np.zeros(n_tc, dtype=np.uint8)
    wl = np.ones(n_tc, dtype=np.uint8)
    m_row = max(1, int(max_row_nnz)) if max_row_nnz is not None else (1 << 30)
    vmax = max(1, int(max_value)) if max_value is not None else (1 << 30)
    emax = max(0, int(max_cell_excess)) if max_cell_excess is not None else (m_row * max(vmax - 1, 0))
    tr_sh = _tile_row_shift_of(tile_rows)
    sg = int(sef_guard_pct)
    ag = int(absef_guard_pct)
    base_cap = 1 << SSCM_MAX_K

    for s in range(n_tc):
        U = max(1, int(cuts_arr[s + 1] - cuts_arr[s]) << tr_sh)
        M = min(U, m_row)
        wm[s] = 0 if U <= 1 else _bw(U - 1)

        ncp_m = (M - 1) >> 6
        bm_cp = ncp_m * _bw(U - 1) if (M > 64 and U > 1024) else 0
        bm_max = U + bm_cp
        if s < ndense:
            pos_max = bm_max
        elif sg == 100 and ag <= 100:
            bw_u1 = _bw(max(U - 1, 1))
            sef_ub = M * bw_u1 + ncp_m * bw_u1
            pos_max = min(bm_max, sef_ub)
        else:
            bw_u1 = _bw(max(U - 1, 1))
            m_sef = min(M, U >> 1)
            ncp_sef = ((m_sef - 1) >> 6) if m_sef > 64 else 0
            sef_ub_m = m_sef * bw_u1 + ncp_sef * bw_u1
            sef_max = min(sef_ub_m, U + ncp_sef * bw_u1, max(0, sg * bm_max - 1) // 100) if m_sef >= 1 else 0
            absef_max = min(U + (((U - 2) >> 6) if U >= 66 else 0) * bw_u1, (ag * bm_max) // 100) if 2 * M > U else 0
            can_bm = (sef_ub_m * 100 >= sg * U) or (2 * M > U)
            pos_max = max(bm_max if can_bm else 0, sef_max, absef_max)

        if vmax <= 1:
            val_max = 1
        else:
            idx_w = _bw(M - 1) if M > 1 else 0
            n_ovf0 = min(M, max(1, emax))
            raw_vw0 = _bw(vmax - 2) if vmax >= 2 else 0
            val_w0 = 32 if raw_vw0 >= 31 else raw_vw0
            ocw0 = _bw(n_ovf0) if M > 64 else 0
            ovf0_cost = 6 + idx_w + min(n_ovf0 * (idx_w + val_w0), M + ncp_m * ocw0 + n_ovf0 * val_w0)
            c_k0 = 7 + ovf0_cost

            if vmax <= base_cap:
                k0 = _bw(vmax - 1)
                hdr_k0 = 11 if k0 >= 7 else 7
                val_max = min(c_k0, hdr_k0 + M * k0)
            else:
                n_ovf22 = min(M, max(1, emax >> SSCM_MAX_K))
                raw_vw22 = _bw(vmax - base_cap - 1)
                val_w22 = 32 if raw_vw22 >= 31 else raw_vw22
                ocw22 = _bw(n_ovf22) if M > 64 else 0
                ovf22_cost = 6 + idx_w + min(n_ovf22 * (idx_w + val_w22), M + ncp_m * ocw22 + n_ovf22 * val_w22)
                c_k22 = 11 + SSCM_MAX_K * M + ovf22_cost
                val_max = min(c_k0, c_k22)

        wl[s] = min(32, max(1, _bw(pos_max + val_max)))
    return wm, wl


def _enforce_intratile_ascending(order: np.ndarray, tile_col_cuts: np.ndarray, G: int) -> tuple[np.ndarray, np.ndarray]:
    """Sort `src_of_stored` ascending within each active tile column `[tile_col_cuts[s], tile_col_cuts[s+1])` and dead tail `[tile_col_cuts[S], G)`, and invert."""
    order = np.array(order, dtype=np.int32, copy=True)
    n_tc = max(0, len(tile_col_cuts) - 1)
    for s in range(n_tc):
        a_s, b_s = int(tile_col_cuts[s]), int(tile_col_cuts[s + 1])
        if b_s - a_s > 1:
            order[a_s:b_s] = np.sort(order[a_s:b_s])
    a_dead = int(tile_col_cuts[n_tc]) if len(tile_col_cuts) > n_tc else 0
    if G - a_dead > 1:
        order[a_dead:G] = np.sort(order[a_dead:G])
    inv = np.empty(G, dtype=np.int32)
    if G > 0:
        inv[order] = np.arange(G, dtype=np.int32)
    return np.ascontiguousarray(order, dtype=np.int32), np.ascontiguousarray(inv, dtype=np.int32)


@dataclass
class Layout:
    """In-memory Tile grid and column permutation descriptor matching `sscm_layout` in C."""

    n_rows: int
    G: int
    tile_col_cuts: np.ndarray  # int32 [n_tile_cols + 1]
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
    tile_rows: int = 1
    sef_guard_pct: int = 100
    absef_guard_pct: int = 80

    def __post_init__(self) -> None:
        self.RG = max(1, int(self.RG))
        self.band = max(1, int(self.band))
        self.max_value = max(0, int(self.max_value))
        _ = _tile_row_shift_of(self.tile_rows)
        self.tile_rows = int(self.tile_rows)
        self.sef_guard_pct = int(self.sef_guard_pct)
        self.absef_guard_pct = int(self.absef_guard_pct)
        if not (1 <= self.sef_guard_pct <= 10000 and 1 <= self.absef_guard_pct <= 10000):
            raise ValueError("Layout guard percentages must be in 1..10000")
        self.tile_col_cuts = np.ascontiguousarray(self.tile_col_cuts, dtype=np.int32)
        self.src_of_stored = np.ascontiguousarray(self.src_of_stored, dtype=np.int32)
        self.stored_of_src = np.ascontiguousarray(self.stored_of_src, dtype=np.int32)
        if self.wm is None or self.wl is None:
            wm, wl = compute_widths(
                self.tile_col_cuts,
                self.ndense,
                max_value=max(1, self.max_value),
                tile_rows=self.tile_rows,
                sef_guard_pct=self.sef_guard_pct,
                absef_guard_pct=self.absef_guard_pct,
            )
            if self.wm is None:
                self.wm = wm
            if self.wl is None:
                self.wl = wl
        self.wm = np.ascontiguousarray(self.wm, dtype=np.uint8)
        self.wl = np.ascontiguousarray(self.wl, dtype=np.uint8)

    @property
    def tile_row_shift(self) -> int:
        return (int(self.tile_rows) - 1).bit_length()

    @property
    def n_tile_rows(self) -> int:
        return 0 if self.n_rows <= 0 else (((int(self.n_rows) - 1) >> self.tile_row_shift) + 1)

    @property
    def tile_cols(self) -> tuple[int, ...]:
        return tuple(int(self.tile_col_cuts[i + 1] - self.tile_col_cuts[i]) for i in range(self.n_tile_cols))

    @property
    def n_tile_cols(self) -> int:
        return max(0, len(self.tile_col_cuts) - 1)

    @property
    def D(self) -> int:
        return int(self.tile_col_cuts[self.ndense]) if (self.n_tile_cols > 0 and self.ndense > 0) else 0

    @property
    def col_nnz_exact(self) -> bool:
        return bool(self.gene_nnz_exact)

    def c_tuple(self) -> tuple:
        """Return the 12-tuple (or 13-tuple when `tile_rows > 1`) accepted by `sscm_parse_layout` in `module.c`."""
        base = (
            int(self.G),
            int(self.n_tile_cols),
            int(self.ndense),
            int(self.RG),
            int(self.band),
            int(self.max_value),
            int(self.pos_mode),
            1 if self.gene_nnz_exact else 0,
            1 if self.has_row_order else 0,
            tuple(int(x) for x in self.tile_col_cuts),
            tuple(int(x) for x in self.wm),
            tuple(int(x) for x in self.wl),
        )
        tr_sh = self.tile_row_shift
        if self.sef_guard_pct != 100 or self.absef_guard_pct != 80:
            return (*base, int(tr_sh), int(self.sef_guard_pct), int(self.absef_guard_pct))
        return (*base, int(tr_sh)) if tr_sh > 0 else base


def _gene_octaves(mu: np.ndarray, col_std: np.ndarray | None = None) -> np.ndarray:
    """Map conditional nonzero column mean `mu >= 1` (and optional `col_std`) to 95th-percentile count octave `0 .. 24`."""
    is_one = mu <= 1.0 + 1e-12
    v95 = np.where(is_one, 1.0, 1.0 + 2.2 * (mu - 1.0))
    if col_std is not None:
        heavy = (~is_one) & (col_std > 2.0 * (mu - 1.0)) & (col_std > 2.0)
        if np.any(heavy):
            v95 = np.where(heavy, np.maximum(v95, mu + 2.0 * col_std), v95)
    return np.where(
        is_one,
        0,
        np.clip(np.ceil(np.log2(np.maximum(v95, 1.000001))).astype(np.int64), 1, _N_VAL_OCT - 1),
    )


def _nb_octave_masses(
    p_rec: np.ndarray,
    gn_f: np.ndarray,
    gsum_act: np.ndarray | None,
    gssq_act: np.ndarray | None,
    vmax: int,
) -> tuple[int, np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Closed-form 1D Negative Binomial 3-point octave mass split from `(gnnz, gsum, gssq)`."""
    n_oct = min(_N_VAL_OCT, max(2, _bw(max(1, vmax - 1)) + 2))
    Gnz = len(p_rec)
    if vmax <= 1 or Gnz == 0 or gsum_act is None:
        zeros_i = np.zeros(Gnz, dtype=np.int64)
        zeros_f = np.zeros(Gnz, dtype=np.float64)
        return n_oct, p_rec, zeros_i, zeros_f, zeros_i, zeros_f, zeros_i

    mu = np.maximum(1.0, gsum_act / gn_f)
    is_pure1 = gsum_act <= gn_f + 0.5
    lam = np.maximum(0.0, mu - 1.0)
    if gssq_act is not None:
        var = np.maximum(0.0, gssq_act / gn_f - mu * mu)
        std: np.ndarray | None = np.sqrt(var)
    else:
        var = lam * (1.0 + 0.5 * lam)
        std = None

    over = var > lam + 1e-6
    q_nb = np.where(over, np.clip(lam / np.maximum(var, 1e-12), 1e-9, 1.0 - 1e-9), 0.5)
    r_nb = np.where(over, (lam * lam) / np.maximum(var - lam, 1e-9), 1.0)
    f_ones = np.clip(
        np.where(is_pure1 | (lam <= 1e-9), 1.0, np.where(over, np.exp(r_nb * np.log(q_nb)), np.exp(-lam))),
        0.0,
        1.0,
    )

    o_tail = np.minimum(_gene_octaves(mu, std), n_oct - 1)
    o_mid = np.where(
        is_pure1 | (mu <= 1.05), 0, np.clip(np.ceil(np.log2(np.maximum(mu, 1.0001))).astype(np.int64), 1, n_oct - 1)
    )

    f_rem = 1.0 - f_ones
    tail_lvl = np.ldexp(1.0, np.maximum(0, o_tail - 1))
    f_tail = np.minimum(0.14 * f_rem, 0.5 * lam / np.maximum(1.0, tail_lvl))
    f_mid = f_rem - f_tail

    scale_tier = np.where(is_pure1, -1, np.floor(2.0 * np.log2(mu)).astype(np.int64))
    return n_oct, p_rec * f_ones, o_mid, p_rec * f_mid, o_tail, p_rec * f_tail, scale_tier


def _active_value_bits(
    P_oct: np.ndarray, va: np.ndarray, vb: np.ndarray, inv_p_act: np.ndarray, m_act: np.ndarray, vmax: int
) -> np.ndarray:
    """L1-resident 1D expected value-block bit cost evaluated on valid `(va, vb)` interval pairs."""
    if vmax <= 1 or len(m_act) == 0:
        return np.ones_like(m_act, dtype=np.float64)

    n_oct, K = P_oct.shape
    P_above = np.zeros((n_oct + 1, K), dtype=np.float64)
    P_above[:n_oct] = np.cumsum(P_oct[::-1], axis=0)[::-1]

    dP_oct = np.maximum(0.0, P_oct[1:, vb] - P_oct[1:, va]) * inv_p_act[None, :]
    has_oct = dP_oct > 1e-12
    oct_idx = np.arange(1, n_oct, dtype=np.float64)[:, None]
    max_oct = np.max(np.where(has_oct, oct_idx, 0.0), axis=0) if n_oct > 1 else np.zeros_like(m_act)

    idx_w = np.where(m_act <= 1.0, 0.0, np.ceil(np.log2(np.maximum(m_act, 2.0))))
    ncp_m = np.floor(np.maximum(0.0, m_act - 1.0) / 64.0)
    val_w = np.maximum(1.0, max_oct + 1.0)
    idx_plus_vw = idx_w + val_w
    ovf_hdr = 6.0 + idx_w
    ovf1_base = ovf_hdr + m_act

    def _mass_above(o: int) -> np.ndarray | float:
        if o >= n_oct:
            return 0.0
        pa = P_above[o]
        return np.maximum(0.0, pa[vb] - pa[va]) * inv_p_act

    def _overflow_bits(n_ovf: np.ndarray) -> np.ndarray:
        ocw = np.where(m_act > 64.0, np.ceil(np.log2(np.maximum(n_ovf, 1.0) + 1.0)), 0.0)
        return np.minimum(ovf_hdr + n_ovf * idx_plus_vw, ovf1_base + ncp_m * ocw + n_ovf * val_w)

    n_ovf0 = _mass_above(1)
    if isinstance(n_ovf0, np.ndarray):
        p_ovf0 = -np.expm1(-n_ovf0)
        best = 7.0 + p_ovf0 * _overflow_bits(n_ovf0)
    else:
        best = np.full_like(m_act, 7.0, dtype=np.float64)

    k_cap = min(SSCM_MAX_K, _bw(vmax - 1))
    for k in _K_CANDS:
        if k > k_cap and k > 0:
            break
        hdr = 7.0 if k <= 6 else 11.0
        base_c = hdr + m_act * (k + 1.0)
        o2 = k + 2
        if o2 >= n_oct:
            best = np.minimum(best, base_c)
        else:
            n_ovf = _mass_above(o2)
            assert isinstance(n_ovf, np.ndarray)
            p_ovf = -np.expm1(-n_ovf)
            best = np.minimum(best, base_c + p_ovf * _overflow_bits(n_ovf))

        if k >= 1:
            base_c0 = hdr + m_act * float(k)
            o1 = k + 1
            if o1 >= n_oct:
                best = np.minimum(best, base_c0)
            else:
                n_ovf_k0 = _mass_above(o1)
                assert isinstance(n_ovf_k0, np.ndarray)
                p_ovf_k0 = -np.expm1(-n_ovf_k0)
                best = np.minimum(best, base_c0 + p_ovf_k0 * _overflow_bits(n_ovf_k0))

    p_ones = np.exp(-n_ovf0) if isinstance(n_ovf0, np.ndarray) else np.ones_like(m_act, dtype=np.float64)
    return p_ones + (1.0 - p_ones) * best


def _tile_cost_matrix(
    pts: np.ndarray,
    cp_pts: np.ndarray,
    P_oct: np.ndarray,
    max_span: int,
    m_row: int,
    vmax: int,
    *,
    tr_shift: int = 0,
    n_markers: int = 0,
    n_head: int = 0,
    n_var_end: int = 0,
    max_head_u: int = 0,
    Gnz: int = 0,
    max_tc: int = MAX_TILE_COLS,
    max_mu: float = 1.0,
    enforce_tile_caps: bool = True,
    sef_pct: int = 100,
    absef_pct: int = 80,
) -> np.ndarray:
    """Upper-triangular expected bit cost `C[a, b]` evaluated strictly on valid `(va, vb)` transitions."""
    INF = np.inf
    K_pts = len(pts)
    U_2d = pts[None, :] - pts[:, None]
    tr_sh = max(0, int(tr_shift))

    base_min_u = max(1, 64 >> tr_sh)
    base_min_u0 = max(1, 24 >> tr_sh)
    min_u = min(base_min_u, max(1, max_span // 3))
    min_u0 = min(base_min_u0, min_u) if max_mu > 16.0 else min_u
    a_idx = np.arange(K_pts)[:, None]
    b_idx = np.arange(K_pts)[None, :]
    u_req = np.where(a_idx == 0, min_u0, min_u)
    small_rem = (a_idx == 0) & (b_idx == (K_pts - 1)) & (U_2d > 0) & (U_2d < min_u)
    valid = ((U_2d >= u_req) | small_rem) & (U_2d <= max_span)
    mbar_2d = np.maximum(0.0, cp_pts[None, :] - cp_pts[:, None])
    if enforce_tile_caps:
        if Gnz >= 16384 and cp_pts[-1] > 0.0 and max_tc >= 8:
            m_floor = _TR_SPLIT_NNZ_FLOOR if tr_sh > 0 else 0.0
            nnz_cap = max(m_floor, cp_pts[-1] * max(0.105, 1.5 / float(max_tc)))
            valid = valid & ((mbar_2d <= nnz_cap) | (b_idx == a_idx + 1))
        if n_markers >= 64 and max_tc >= 16:
            valid = valid & ~((pts[:, None] < n_markers) & (pts[None, :] > n_markers))
        if max_head_u > 0 and n_head > max_head_u and max_tc >= 16:
            valid = valid & ~((pts[:, None] < n_head) & (pts[None, :] <= n_head) & (U_2d > max_head_u) & (b_idx > a_idx + 1))
        if n_var_end > n_head and max_tc >= 16:
            valid = valid & ~((pts[:, None] < n_var_end) & (pts[None, :] > n_var_end))

    C_out = np.full((K_pts, K_pts), INF, dtype=np.float64)
    va, vb = np.nonzero(valid)
    if len(va) == 0:
        return C_out

    Ui = (pts[vb] - pts[va]).astype(np.int64) << tr_sh
    Uf = Ui.astype(np.float64)
    mbar = mbar_2d[va, vb]
    p_act = np.where(mbar > 40.0, 1.0, -np.expm1(-mbar))
    p_safe = np.maximum(p_act, 1e-12)
    m_act = np.clip(mbar / p_safe, 1.0, Uf)
    ncp_m = np.floor(np.maximum(0.0, m_act - 1.0) / 64.0)

    bw_u = np.where(Ui <= 1, 0.0, np.ceil(np.log2(np.maximum(Ui, 2).astype(np.float64))))
    bm_cp = np.where((m_act > 64.0) & (Uf > 1024.0), ncp_m * bw_u, 0.0)
    c_bm = Uf + bm_cp

    Z = np.maximum(0.0, Uf - m_act)
    q_sef = np.maximum(1.0, np.floor(np.maximum(Z, 1.0) / m_act))
    l_sef = np.maximum(0, np.floor(np.log2(q_sef)).astype(np.int64))
    max_hq = np.floor(Z / np.ldexp(1.0, l_sef))
    pcw_m = np.where((m_act > 64.0) & (max_hq >= 1.0), np.ceil(np.log2(max_hq + 1.0)), 0.0)
    c_sef = np.where(
        Z < 0.5,
        0.0,
        np.minimum(m_act * bw_u, m_act * l_sef + np.where(max_hq >= 1.0, ncp_m * pcw_m + m_act + max_hq, 0.0)),
    )

    qz = np.maximum(1.0, np.floor(m_act / np.maximum(Z, 1.0)))
    lz = np.maximum(0, np.floor(np.log2(qz)).astype(np.int64))
    max_hq_z = np.floor(m_act / np.ldexp(1.0, lz))
    ncp_z = np.floor(np.maximum(0.0, Z - 1.0) / 64.0)
    pcw_z = np.where((Z > 64.0) & (max_hq_z >= 1.0), np.ceil(np.log2(max_hq_z + 1.0)), 0.0)
    aef_cp = np.where(m_act > 64.0, ncp_m * bw_u, 0.0)
    ab_sef = np.minimum(Z * bw_u, Z * lz + np.where(max_hq_z >= 1.0, ncp_z * pcw_z + Z + max_hq_z, 0.0))
    ab_raw = np.where(Z < 0.5, 0.0, aef_cp + ab_sef)
    if sef_pct == 100 and absef_pct == 80:
        c_aef = np.where(ab_raw * float(ABSEF_GUARD_NUM) <= c_bm * float(ABSEF_GUARD_DEN), ab_raw, INF)
        pos_act = np.where(2.0 * m_act <= Uf, np.minimum(c_bm, c_sef), np.minimum(c_bm, c_aef))
    else:
        pos_lo = np.where(c_sef * 100.0 < c_bm * float(sef_pct), c_sef, c_bm)
        pos_hi = np.where(ab_raw * 100.0 <= c_bm * float(absef_pct), ab_raw, c_bm)
        pos_act = np.where(2.0 * m_act <= Uf, pos_lo, pos_hi)
    val_act = _active_value_bits(P_oct, va, vb, 1.0 / p_safe, m_act, vmax)

    M_ub = np.minimum(Ui, max(1, m_row)).astype(np.float64)
    ncp_ub = np.floor(np.maximum(0.0, M_ub - 1.0) / 64.0)
    bm_max = Uf + np.where((M_ub > 64.0) & (Uf > 1024.0), ncp_ub * bw_u, 0.0)
    pos_max = np.minimum(bm_max, M_ub * bw_u + ncp_ub * bw_u)
    if vmax <= 1:
        val_max = np.ones_like(Uf)
    else:
        base_cap = 1 << SSCM_MAX_K
        k0 = min(SSCM_MAX_K, _bw(min(vmax, base_cap) - 1))
        val_max = (11.0 if k0 >= 7 else 7.0) + M_ub * float(k0)
    wl = np.minimum(32.0, np.maximum(1.0, np.ceil(np.log2(np.maximum(2.0, pos_max + val_max + 1.0)))))
    amort = 10.0 if tr_sh > 0 else _TILE_DECODE_AMORT_BITS
    hdr_act = bw_u + 1.0 + wl + amort

    C_out[va, vb] = np.where(mbar <= 1e-15, 1.0, 1.0 + p_act * (pos_act + val_act + hdr_act))
    return C_out


def plan_layout(
    gene_nnz: np.ndarray,
    gene_sum: np.ndarray | None = None,
    n_rows: int = 0,
    band: int = 256,
    *,
    col_sum: np.ndarray | None = None,
    col_sumsq: np.ndarray | None = None,
    RG: int = 2048,
    max_tile_cols: int | None = None,
    D_range: tuple[int, int] | None = None,
    D_step: int = 128,
    cuts: str = "dp",
    dense_p: float = 0.28,
    n_nonempty_rows: int | None = None,
    n_nonempty_tile_rows: int | None = None,
    max_row_nnz: int | None = None,
    max_tile_row_nnz: int | None = None,
    max_value: int | None = None,
    max_cell_excess: int | None = None,
    max_tile_row_excess: int | None = None,
    max_tile_span: int | None = None,
    pos_mode: int = 0,
    gene_nnz_exact: bool = True,
    has_row_order: bool = False,
    tile_rows: int | None = None,
    codec_preset: CodecPreset = "balanced",
) -> Layout:
    """Plan Tile Rows and adaptive Tile Columns in a single pass via scale-aware backward DP."""
    _ = D_step
    sef_pct, absef_pct, preset_dp = resolve_codec_preset(codec_preset)
    eff_dp = preset_dp if (dense_p is None or dense_p == 0.28) else dense_p
    if gene_sum is None and col_sum is not None:
        gene_sum = col_sum
    gene_nnz_arr = np.asarray(gene_nnz, dtype=np.int64)
    G = int(len(gene_nnz_arr))
    if gene_sum is not None and len(gene_sum) != G:
        raise ValueError(f"gene_sum length {len(gene_sum)} != G={G}")
    if col_sumsq is not None and len(col_sumsq) != G:
        raise ValueError(f"col_sumsq length {len(col_sumsq)} != G={G}")

    RG = max(1, int(RG))
    band = max(1, int(band))
    mv_out = max(0, int(max_value)) if max_value is not None else 0
    total_nnz_in = int(gene_nnz_arr.sum()) if G > 0 else 0
    eff_tr = resolve_tile_rows(int(n_rows), G, total_nnz_in, tile_rows)
    eff_b = _tile_row_shift_of(eff_tr)
    B = eff_tr
    vmax = max(1, int(max_value)) if max_value is not None else 256
    eff_max_m = (
        int(max_tile_row_nnz)
        if max_tile_row_nnz is not None
        else ((int(max_row_nnz) << eff_b) if max_row_nnz is not None else None)
    )
    eff_max_exc = (
        int(max_tile_row_excess)
        if max_tile_row_excess is not None
        else ((int(max_cell_excess) << eff_b) if max_cell_excess is not None else None)
    )

    def _build_layout(t_cuts: np.ndarray, col_order: np.ndarray, nd_val: int) -> Layout:
        order_s, inv_s = _enforce_intratile_ascending(col_order, t_cuts, G)
        wm, wl = compute_widths(
            t_cuts,
            nd_val,
            max_row_nnz=eff_max_m,
            max_value=vmax,
            max_cell_excess=eff_max_exc,
            tile_rows=eff_tr,
            sef_guard_pct=sef_pct,
            absef_guard_pct=absef_pct,
        )
        return Layout(
            n_rows=int(n_rows),
            G=G,
            tile_col_cuts=t_cuts,
            src_of_stored=order_s,
            stored_of_src=inv_s,
            RG=RG,
            band=band,
            max_value=mv_out,
            ndense=nd_val,
            wm=wm,
            wl=wl,
            pos_mode=pos_mode,
            gene_nnz_exact=gene_nnz_exact,
            has_row_order=has_row_order,
            tile_rows=eff_tr,
            sef_guard_pct=sef_pct,
            absef_guard_pct=absef_pct,
        )

    if G == 0:
        return Layout(
            n_rows=int(n_rows),
            G=0,
            tile_col_cuts=np.array([0], dtype=np.int32),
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
            tile_rows=1,
            sef_guard_pct=sef_pct,
            absef_guard_pct=absef_pct,
        )

    act = np.flatnonzero(gene_nnz_arr > 0).astype(np.int32)
    dead = np.flatnonzero(gene_nnz_arr == 0).astype(np.int32)
    Gnz = int(len(act))
    if Gnz == 0:
        order = np.concatenate([act, dead]).astype(np.int32)
        inv = np.empty(G, dtype=np.int32)
        inv[order] = np.arange(G, dtype=np.int32)
        return Layout(
            n_rows=int(n_rows),
            G=G,
            tile_col_cuts=np.array([0], dtype=np.int32),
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
            tile_rows=1,
            sef_guard_pct=sef_pct,
            absef_guard_pct=absef_pct,
        )

    # 1. Column statistics & closed-form Negative Binomial count-octave moments
    n_ne = max(1, int(n_nonempty_rows if n_nonempty_rows is not None else n_rows))
    if eff_b > 0:
        n_tr = ((int(n_rows) - 1) >> eff_b) + 1
        if n_nonempty_tile_rows is not None:
            n_ne_rec = max(1, min(n_tr, int(n_nonempty_tile_rows)))
        else:
            q_ne = min(1.0, max(0.0, float(n_ne) / max(1, int(n_rows))))
            p_ne_tr = 1.0 - ((1.0 - q_ne) ** B)
            n_ne_rec = max(1, min(n_tr, int(round(n_tr * max(p_ne_tr, 1e-12)))))
    else:
        n_ne_rec = n_ne

    m_rec_est = float(total_nnz_in) / float(n_ne_rec)
    m_row = (
        max(1, eff_max_m)
        if eff_max_m is not None
        else min(max(Gnz << eff_b, 1), max(1, int(round(m_rec_est * 4.0))))
    )

    gn_act = gene_nnz_arr[act]
    gn_f = gn_act.astype(np.float64)
    p_rec = gn_f / float(n_ne_rec)
    p_slot = np.clip(gn_f / float(n_ne_rec * B), 1e-12, 1.0)
    gsum_act = np.asarray(gene_sum, dtype=np.float64)[act] if gene_sum is not None else None
    gssq_act = np.asarray(col_sumsq, dtype=np.float64)[act] if col_sumsq is not None else None

    n_oct, p_ones, o_mid, p_mid, o_tail, p_tail_mass, scale_tier = _nb_octave_masses(
        p_rec, gn_f, gsum_act, gssq_act, vmax
    )
    tot_mass = max(1e-12, float(p_rec.sum()))
    frac_gt4 = float(p_mid[o_mid >= 3].sum() + p_tail_mass[o_tail >= 3].sum()) / tot_mass if n_oct > 3 else 0.0
    frac_gt2 = float(p_mid[o_mid >= 2].sum() + p_tail_mass[o_tail >= 2].sum()) / tot_mass if n_oct > 2 else 0.0
    max_mu = float((gsum_act / gn_f).max()) if gsum_act is not None else 1.0

    if gsum_act is None or vmax <= 2 or (eff_b >= 4 and frac_gt4 < 0.05) or (frac_gt2 < 0.02 and max_mu <= 3.2):
        has_scale = False
    else:
        has_scale = int(scale_tier.max()) > int(scale_tier.min())

    # 2. Occupancy & scale-aware column ordering (with HVG/marker cohort isolation on wide matrices)
    dp_thr = float(np.clip(eff_dp, 1e-6, 0.83))
    is_top_marker = np.zeros(Gnz, dtype=bool)
    is_sparse_var = np.zeros(Gnz, dtype=bool)
    if has_scale and eff_b == 0 and Gnz >= 16384 and gsum_act is not None:
        mu_v = np.maximum(1.0, gsum_act / gn_f)
        var_v = np.maximum(0.0, gssq_act / gn_f - mu_v * mu_v) if gssq_act is not None else np.zeros_like(mu_v)
        inv1p2 = 1.0 / ((1.0 + mu_v) ** 2)
        vlog = p_slot * (1.0 - np.minimum(p_slot, 0.9999)) * (np.log1p(mu_v) ** 2) + p_slot * np.minimum(
            4.0, var_v * inv1p2
        )
        mrk_cand = p_slot >= 0.04
        n_mc = int(np.sum(mrk_cand))
        k_mrk = min(96, Gnz // 16)
        if k_mrk >= 64 and n_mc > k_mrk:
            thr_m = float(np.partition(vlog[mrk_cand], n_mc - k_mrk)[n_mc - k_mrk])
            if thr_m > 0.0:
                idx_mc = np.flatnonzero(mrk_cand & (vlog >= thr_m))
                if len(idx_mc) > k_mrk:
                    idx_mc = idx_mc[np.argsort(-vlog[idx_mc], kind="stable")[:k_mrk]]
                is_top_marker[idx_mc] = True
        k_var = min(2400, Gnz // 3)
        thr_v = float(np.partition(vlog, Gnz - k_var)[Gnz - k_var])
        sp_mask = (p_slot < dp_thr) & (~is_top_marker)
        if np.any(sp_mask):
            sp_mu_thr = max(1.38, float(np.quantile(mu_v[sp_mask], 0.80)))
            is_sparse_var = sp_mask & (p_slot >= 0.008) & ((vlog >= thr_v) | (mu_v >= sp_mu_thr))

    sp_var_tier = np.where(p_slot >= 0.10, 6, np.where(p_slot >= 0.03, 7, 8))
    sp_bg_tier = 9 + np.maximum(0, np.floor(-2.0 * np.log2(np.maximum(p_slot / dp_thr, 1e-12))).astype(np.int64))
    occ_tier = np.where(is_sparse_var, sp_var_tier, sp_bg_tier)
    occ_tier = np.where(p_slot >= dp_thr, 5, occ_tier)
    occ_tier = np.where(p_slot >= max(dp_thr, 0.42), 4, occ_tier)
    occ_tier = np.where(p_slot >= max(dp_thr, 0.62), 3, occ_tier)
    occ_tier = np.where(p_slot >= 0.84, 2, occ_tier)
    occ_tier = np.where(p_slot >= 0.94, 1, occ_tier)
    occ_tier = np.where(is_top_marker, 0, occ_tier)

    if has_scale:
        _, inv_t = np.unique(occ_tier, return_inverse=True)
        sc_key = np.where((Gnz >= 16384) & (occ_tier >= 9) & ((inv_t & 1) == 1), scale_tier, -scale_tier)
        gn_max = int(gn_act.max())
        if gn_max < (1 << 44):
            sc_packed = np.clip(sc_key + 64, 0, 127)
            t_packed = np.clip(inv_t, 0, 255)
            packed_key = (t_packed << 51) | (sc_packed << 44) | (gn_max - gn_act)
            perm = np.argsort(packed_key, kind="stable")
        else:
            perm = np.lexsort((act, -gn_act, sc_key, inv_t))
        t_ord = inv_t[perm]
        sc_ord = scale_tier[perm]
        chg = (np.flatnonzero((t_ord[1:] != t_ord[:-1]) | (sc_ord[1:] != sc_ord[:-1])) + 1).tolist()
    else:
        perm = np.argsort(-gn_act, kind="stable")
        chg = []

    order = np.concatenate([act[perm], dead]).astype(np.int32)
    ps_ord = p_slot[perm]

    max_tc = min(MAX_TILE_COLS, int(max_tile_cols)) if max_tile_cols is not None else MAX_TILE_COLS
    if max_tc == 1 or (D_range is not None and Gnz <= int(D_range[0]) and int(D_range[0]) > 0):
        nd = 1 if (D_range is not None and int(D_range[0]) > 0) else 0
        single_cut = np.array([0, Gnz], dtype=np.int32)
        return _build_layout(single_cut, order, nd)

    if cuts == "even":
        d_even = min(Gnz, max(0, int(D_range[0]))) if D_range is not None else 0
        base_4k = 8192 if eff_b > 0 else 4096
        s_target = min(max_tc, max(2, math.ceil(max(Gnz - d_even, 1) / base_4k) + (1 if d_even else 0)))
        s_rem = max(1, s_target - (1 if d_even else 0))
        if d_even >= Gnz:
            even_cuts = np.array([0, Gnz], dtype=np.int32)
        else:
            rest = np.cumsum(gene_nnz_arr[order][d_even:Gnz])
            lo = [0, d_even] if d_even > 0 else [0]
            for j in range(1, s_rem):
                c = d_even + int(np.searchsorted(rest, rest[-1] * j / s_rem))
                if lo[-1] < c < Gnz:
                    lo.append(c)
            lo.append(Gnz)
            even_cuts = np.array(sorted(set(lo)), dtype=np.int32)
        return _build_layout(even_cuts, order, 1 if d_even > 0 else 0)

    # 3. Candidate cut generation & single-pass backward DP over valid 1D transitions
    band_log = max(1, band >> eff_b)
    if eff_b == 0:
        if max_tile_span is not None:
            span_cap = max(int(max_tile_span), math.ceil(Gnz / max(1, max_tc)))
        elif max_tile_cols is not None:
            span_cap = max(4096, math.ceil(Gnz / max(1, max_tc)) * 2)
        elif Gnz <= 4096 * max_tc:
            span_cap = 4096
        else:
            span_cap = max(8192, math.ceil(Gnz / max(1, max_tc)))
    else:
        max_u_allowed = max(1, (0x7FFFFFFF >> eff_b))
        if max_tile_span is not None:
            span_cap = min(max_u_allowed, max(int(max_tile_span), math.ceil(Gnz / max(1, max_tc // 2))))
        elif m_rec_est > _TR_SPLIT_NNZ_FLOOR:
            k_span = min(max(1, max_tc // 4), math.ceil(m_rec_est / _TR_SPLIT_NNZ_FLOOR))
            span_cap = min(max_u_allowed, min(Gnz, max(32768, math.ceil(Gnz / k_span))))
        else:
            span_cap = min(max_u_allowed, max(Gnz, 1))

    cand = {0, Gnz}
    d_forced = min(Gnz, max(0, int(D_range[0]))) if (D_range is not None and int(D_range[0]) > 0) else 0
    if d_forced > 0:
        cand.add(d_forced)
    if len(chg) <= 96:
        cand.update(chg)
    else:
        occ_o = occ_tier[perm]
        cand.update((np.flatnonzero(occ_o[1:] != occ_o[:-1]) + 1).tolist())
        bounds_all = np.array([0] + chg + [Gnz], dtype=np.int64)
        cp_tmp = np.concatenate([[0.0], np.cumsum(ps_ord)])
        run_m = cp_tmp[bounds_all[1:]] - cp_tmp[bounds_all[:-1]]
        chg_arr = np.array(chg, dtype=np.int64)
        w_chg = np.maximum(run_m[:-1], run_m[1:]) * np.abs(sc_ord[chg_arr] - sc_ord[chg_arr - 1])
        cand.update(chg_arr[np.argsort(-w_chg)[:80]].tolist())
    n_markers = int(np.sum(is_top_marker)) if has_scale else 0
    n_head = int(np.sum(occ_tier <= 5)) if has_scale else int(np.sum(ps_ord >= dp_thr))
    n_var_end = n_head + int(np.sum(is_sparse_var)) if has_scale else 0
    if n_markers >= 64:
        cand.add(n_markers)
    if n_head > 0:
        cand.add(n_head)
    if n_var_end > n_head and (n_var_end - n_head) >= 64 and (Gnz - n_var_end) >= 64:
        cand.add(n_var_end)
    else:
        n_var_end = 0
    max_head_u = (
        min(span_cap, max(band_log, -(-n_head // 8)))
        if ((eff_b == 0 or m_rec_est > _TR_SPLIT_NNZ_FLOOR) and n_head > 0 and Gnz >= 16384 and max_tc >= 16)
        else 0
    )
    step_h = min(max_head_u if max_head_u > 0 else band_log, max(8, n_head // 8)) if n_head > 0 else band_log
    for c_b in range(step_h, n_head + 1, step_h):
        cand.add(c_b)
    p_tail = ps_ord[n_head:] if n_head < Gnz else ps_ord
    if len(p_tail) > 0:
        p_mono = np.minimum.accumulate(p_tail)
        tail_off = n_head if n_head < Gnz else 0
        for i in range(1, 33):
            cand.add(tail_off + int(np.searchsorted(-p_mono, -p_mono[0] * (2.0 ** (-i / 2.0)), side="right")))
    cs_nnz = np.cumsum(gn_act[perm])
    for qf in np.linspace(0.0, 1.0, 33):
        cand.add(int(np.searchsorted(cs_nnz, qf * cs_nnz[-1])))
    for f in np.linspace(0.0, 1.0, 25):
        cand.add(int(round(f * Gnz)))

    raw_pts = sorted(c for c in cand if 0 <= c <= Gnz)
    pts_list = [raw_pts[0]]
    for c in raw_pts[1:]:
        lim = max_head_u if (max_head_u > 0 and c <= n_head) else span_cap
        while c - pts_list[-1] > lim:
            pts_list.append(pts_list[-1] + lim)
        if c > pts_list[-1]:
            pts_list.append(c)
    pts = np.array(pts_list, dtype=np.int64)

    n_iv = len(pts) - 1
    P_oct = np.zeros((n_oct, len(pts)), dtype=np.float64)
    if n_iv > 0 and Gnz > 0:
        iv_id = np.repeat(np.arange(n_iv, dtype=np.int64), np.diff(pts))
        dP = np.zeros((n_oct, n_iv), dtype=np.float64)
        dP[0] = np.bincount(iv_id, weights=p_ones[perm], minlength=n_iv)
        if vmax > 1 and gsum_act is not None:
            dP += np.bincount(o_mid[perm] * n_iv + iv_id, weights=p_mid[perm], minlength=n_oct * n_iv).reshape(
                n_oct, n_iv
            )
            dP += np.bincount(o_tail[perm] * n_iv + iv_id, weights=p_tail_mass[perm], minlength=n_oct * n_iv).reshape(
                n_oct, n_iv
            )
        np.cumsum(dP, axis=1, out=P_oct[:, 1:])
    cp_pts = P_oct.sum(axis=0)

    def _solve_dp(C_mat: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        K_p = len(pts)
        dp_r = np.full((max_tc + 1, K_p), np.inf, dtype=np.float64)
        nxt_a = np.full((max_tc + 1, K_p), -1, dtype=np.int32)
        dp_r[0, K_p - 1] = 0.0
        sc_m = np.empty((K_p, K_p), dtype=np.float64)
        r_idx = np.arange(K_p)
        for j in range(1, max_tc + 1):
            np.add(C_mat, dp_r[j - 1, None, :], out=sc_m)
            bb = np.argmin(sc_m, axis=1)
            vb = sc_m[r_idx, bb]
            ok = np.isfinite(vb)
            dp_r[j, ok] = vb[ok]
            nxt_a[j, ok] = bb[ok]
        return dp_r, nxt_a

    C_full = _tile_cost_matrix(
        pts,
        cp_pts,
        P_oct,
        span_cap,
        m_row,
        vmax,
        tr_shift=eff_b,
        n_markers=n_markers,
        n_head=n_head,
        n_var_end=n_var_end,
        max_head_u=max_head_u,
        Gnz=Gnz,
        max_tc=max_tc,
        max_mu=max_mu,
        enforce_tile_caps=True,
        sef_pct=sef_pct,
        absef_pct=absef_pct,
    )
    dp_rev, nxt_arg = _solve_dp(C_full)
    if not np.any(np.isfinite(dp_rev[1 : max_tc + 1, 0])):
        C_fb = _tile_cost_matrix(
            pts,
            cp_pts,
            P_oct,
            max(span_cap, Gnz),
            m_row,
            vmax,
            tr_shift=eff_b,
            n_head=n_head,
            Gnz=Gnz,
            max_tc=max_tc,
            max_mu=max_mu,
            enforce_tile_caps=False,
            sef_pct=sef_pct,
            absef_pct=absef_pct,
        )
        dp_rev, nxt_arg = _solve_dp(C_fb)

    if np.any(np.isfinite(dp_rev[1 : max_tc + 1, 0])):
        jbest = int(np.argmin(dp_rev[1 : max_tc + 1, 0])) + 1
        cuts_out = [0]
        cur_i, cur_j = 0, jbest
        while cur_j > 0:
            nxt_i = int(nxt_arg[cur_j, cur_i])
            cuts_out.append(int(pts[nxt_i]))
            cur_i = nxt_i
            cur_j -= 1
        tile_col_cuts = np.array(cuts_out, dtype=np.int32)
    else:
        tile_col_cuts = np.unique(np.linspace(0, Gnz, min(max_tc, Gnz) + 1, dtype=np.int32))
    nd = int(np.sum(tile_col_cuts[1:] <= d_forced)) if d_forced > 0 else 0
    return _build_layout(tile_col_cuts, order, nd)
