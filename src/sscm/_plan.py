"""Write-time scale-aware adaptive tile column & dense-band planner for `sscm` (`2codec-lean`).

Key properties:
- Scale-aware column stratification: when expression scale varies across columns, high-occupancy (`p >= dense_p`)
  and half-octave sparse (`p < dense_p`) tiers are sub-stratified by `floor(2 * log2(gene_mean))` descending
  (`gene_mean = gene_sum / gene_nnz`), isolating expression octaves into tight bit-plane tile columns while preserving
  occupancy homogeneity for `Bitmap-64`, `Present SEF-64`, and speed-guarded `Absent-SEF-64`.
- Homogeneous-scale guard: when features share nearly uniform mean count (e.g., paired-end scATAC-seq around `2`),
  pure descending occupancy order is preserved without noise-induced scale splits.
- Micro-tile column & tile column-proliferation guard: enforces `U >= 64` across sparse tile columns (allowing `U >= 24` at
  `a == 0` when `max_mu > 16` to isolate extreme housekeeping genes, and `[D, Gnz]` when `Gnz - D < 64`) plus a
  `+6.0 * p_act` per-active-tile column decode amortization cost across dense and sparse tile columns.
- L2-resident octave-mass prefix DP + single-sink backward solver jointly accounting for `tile_mask`, 1-bit packed
  sparse `tag_bits`, `(wm[s], wl[s])` headers, `{Bitmap-64, Minority-SEF-64}`, `k in 0..22` bit-planes, and
  dual-mode `{sparse pairs, dense mask}` overflow.
"""

from __future__ import annotations

import math
from dataclasses import dataclass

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
    # Bimodal dilution guard: if a typical nonzero already lives in a >= 90-nnz row (e.g., unsorted unfiltered
    # droplet barcodes mixing ~10k real ~2,000-nnz cells with ~1M empty/ambient droplets), coalescing adjacent
    # rows dilutes real cells across empty sub-rows (+log2(tile_rows) bits/nnz). Keep tile_rows=1 unless overridden.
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
) -> tuple[np.ndarray, np.ndarray]:
    """Compute provably safe, tight store-wide `(wm[max_tc], wl[max_tc])` bit widths for Tile Row headers."""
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

    base_cap = 1 << SSCM_MAX_K  # 4,194,304 at k=22, np_u=0

    for s in range(n_tc):
        U = max(1, int(cuts_arr[s + 1] - cuts_arr[s]) << tr_sh)
        M = min(U, m_row)
        wm[s] = 0 if U <= 1 else _bw(U - 1)

        ncp_m = (M - 1) >> 6
        bm_cp = ncp_m * _bw(U - 1) if (M > 64 and U > 1024) else 0
        bm_max = U + bm_cp
        if s < ndense:
            pos_max = bm_max
        else:
            bw_u1 = _bw(max(U - 1, 1))
            sef_ub = M * bw_u1 + ncp_m * bw_u1
            pos_max = min(bm_max, sef_ub)

        if vmax <= 1:
            val_max = 1
        else:
            idx_w = _bw(M - 1) if M > 1 else 0
            # Candidate (k=0, np_u=0) with dual-mode overflow is always evaluated by `sscm_plan_vblock`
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
                # Candidate (k=22, np_u=0) with dual-mode overflow is always evaluated by `sscm_plan_vblock`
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
    """Sort `src_of_stored` ascending within each active tile column `[tile_col_cuts[s], tile_col_cuts[s+1])` and invert."""
    order = np.array(order, dtype=np.int32, copy=True)
    n_tc = max(0, len(tile_col_cuts) - 1)
    for s in range(n_tc):
        a_s, b_s = int(tile_col_cuts[s]), int(tile_col_cuts[s + 1])
        if b_s - a_s > 1:
            order[a_s:b_s] = np.sort(order[a_s:b_s])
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

    def __post_init__(self) -> None:
        self.RG = max(1, int(self.RG))
        self.band = max(1, int(self.band))
        self.max_value = max(0, int(self.max_value))
        _ = _tile_row_shift_of(self.tile_rows)
        self.tile_rows = int(self.tile_rows)
        self.tile_col_cuts = np.ascontiguousarray(self.tile_col_cuts, dtype=np.int32)
        self.src_of_stored = np.ascontiguousarray(self.src_of_stored, dtype=np.int32)
        self.stored_of_src = np.ascontiguousarray(self.stored_of_src, dtype=np.int32)
        if self.wm is None or self.wl is None:
            wm, wl = compute_widths(
                self.tile_col_cuts, self.ndense, max_value=max(1, self.max_value), tile_rows=self.tile_rows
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
        return (*base, int(tr_sh)) if tr_sh > 0 else base


def _gene_octaves(mu: np.ndarray, col_std: np.ndarray | None = None) -> np.ndarray:
    """Map conditional nonzero column mean `mu >= 1` (and optional `col_std`) to 95th-percentile count octave `0 .. 24`."""
    is_one = mu <= 1.0 + 1e-12
    v95 = np.where(is_one, 1.0, 1.0 + 2.2 * (mu - 1.0))
    if col_std is not None:
        # Heavy-tailed non-biological guard (e.g. Zipf / clickstream counts): when conditional nonzero `std`
        # exceeds `2.0 * (mu - 1.0)` (above the `std > 2.0` discrete shot-noise floor so `1 < mu < 2` UMI counts
        # preserve bit-for-bit identical layouts), lift `v95` to `max(1 + 2.2 * (mu - 1), mu + 2.0 * std)`.
        heavy = (~is_one) & (col_std > 2.0 * (mu - 1.0)) & (col_std > 2.0)
        if np.any(heavy):
            v95 = np.where(heavy, np.maximum(v95, mu + 2.0 * col_std), v95)
    return np.where(
        is_one,
        0,
        np.clip(np.ceil(np.log2(np.maximum(v95, 1.000001))).astype(np.int64), 1, _N_VAL_OCT - 1),
    )


def _val_act_from_oct_masses(m_oct: np.ndarray, m_act: np.ndarray, vmax: int) -> np.ndarray:
    """Expected active value-block bits given `m_oct` of shape `(n_oct, ...)` and `m_act` of shape `(...)`."""
    if vmax <= 1:
        return np.ones_like(m_act, dtype=np.float64)

    n_oct = int(m_oct.shape[0])
    m_above = np.zeros((n_oct + 1,) + m_act.shape, dtype=np.float64)
    for o in range(n_oct - 1, -1, -1):
        m_above[o] = m_above[o + 1] + m_oct[o]

    max_oct = np.zeros(m_act.shape, dtype=np.float64)
    for o in range(1, n_oct):
        max_oct = np.where(m_oct[o] > 1e-12, float(o), max_oct)

    idx_w = np.where(m_act <= 1.0, 0.0, np.ceil(np.log2(np.maximum(m_act, 2.0))))
    ncp_m = np.floor(np.maximum(0.0, m_act - 1.0) / 64.0)
    val_w = np.maximum(1.0, max_oct + 1.0)
    ovf_hdr = 6.0 + idx_w

    def _ovf_min(n_ovf: np.ndarray) -> np.ndarray:
        ovf0 = ovf_hdr + n_ovf * (idx_w + val_w)
        ocw = np.where(m_act > 64.0, np.ceil(np.log2(np.maximum(n_ovf, 1.0) + 1.0)), 0.0)
        ovf1 = ovf_hdr + m_act + ncp_m * ocw + n_ovf * val_w
        return np.minimum(ovf0, ovf1)

    n_ovf0 = m_above[min(n_oct, 1)]
    p_ovf0 = -np.expm1(-np.maximum(n_ovf0, 0.0))
    best = 7.0 + p_ovf0 * _ovf_min(n_ovf0)

    k_cap = min(SSCM_MAX_K, _bw(vmax - 1))
    for k in _K_CANDS:
        if k > k_cap and k > 0:
            break
        hdr = 7.0 if k <= 6 else 11.0
        base_c = hdr + m_act * (k + 1.0)
        n_ovf = m_above[min(n_oct, k + 2)]
        p_ovf = -np.expm1(-np.maximum(n_ovf, 0.0))
        best = np.minimum(best, base_c + p_ovf * _ovf_min(n_ovf))

        if k >= 1:
            base_c0 = hdr + m_act * float(k)
            n_ovf_k0 = m_above[min(n_oct, k + 1)]
            p_ovf_k0 = -np.expm1(-np.maximum(n_ovf_k0, 0.0))
            best = np.minimum(best, base_c0 + p_ovf_k0 * _ovf_min(n_ovf_k0))

    p_ones = np.exp(-np.maximum(n_ovf0, 0.0))
    return p_ones + (1.0 - p_ones) * best


def _val_act_from_prefix_oct(
    P_oct: np.ndarray, inv_p_act: np.ndarray, m_act: np.ndarray, vmax: int
) -> np.ndarray:
    """L2-resident 2D active value-block bit cost from `(n_oct, K)` prefix sums (zero 3D allocations)."""
    if vmax <= 1:
        return np.ones_like(m_act, dtype=np.float64)

    n_oct, K = P_oct.shape
    P_above = np.zeros((n_oct + 1, K), dtype=np.float64)
    P_above[:n_oct] = np.cumsum(P_oct[::-1], axis=0)[::-1]

    max_oct = np.zeros(m_act.shape, dtype=np.float64)
    for o in range(1, n_oct):
        po = P_oct[o]
        max_oct = np.where((po[None, :] - po[:, None]) * inv_p_act > 1e-12, float(o), max_oct)

    idx_w = np.where(m_act <= 1.0, 0.0, np.ceil(np.log2(np.maximum(m_act, 2.0))))
    ncp_m = np.floor(np.maximum(0.0, m_act - 1.0) / 64.0)
    val_w = np.maximum(1.0, max_oct + 1.0)
    idx_plus_vw = idx_w + val_w
    ovf_hdr = 6.0 + idx_w
    ovf1_base = ovf_hdr + m_act

    def _m_above_2d(o: int) -> np.ndarray | float:
        if o >= n_oct:
            return 0.0
        pa = P_above[o]
        return np.maximum(0.0, pa[None, :] - pa[:, None]) * inv_p_act

    def _ovf_min_2d(n_ovf: np.ndarray) -> np.ndarray:
        ocw = np.where(m_act > 64.0, np.ceil(np.log2(np.maximum(n_ovf, 1.0) + 1.0)), 0.0)
        return np.minimum(ovf_hdr + n_ovf * idx_plus_vw, ovf1_base + ncp_m * ocw + n_ovf * val_w)

    n_ovf0 = _m_above_2d(1)
    if isinstance(n_ovf0, np.ndarray):
        p_ovf0 = -np.expm1(-n_ovf0)
        best = 7.0 + p_ovf0 * _ovf_min_2d(n_ovf0)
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
            n_ovf = _m_above_2d(o2)
            assert isinstance(n_ovf, np.ndarray)
            p_ovf = -np.expm1(-n_ovf)
            best = np.minimum(best, base_c + p_ovf * _ovf_min_2d(n_ovf))

        if k >= 1:
            base_c0 = hdr + m_act * float(k)
            o1 = k + 1
            if o1 >= n_oct:
                best = np.minimum(best, base_c0)
            else:
                n_ovf_k0 = _m_above_2d(o1)
                assert isinstance(n_ovf_k0, np.ndarray)
                p_ovf_k0 = -np.expm1(-n_ovf_k0)
                best = np.minimum(best, base_c0 + p_ovf_k0 * _ovf_min_2d(n_ovf_k0))

    p_ones = np.exp(-n_ovf0) if isinstance(n_ovf0, np.ndarray) else np.ones_like(m_act, dtype=np.float64)
    return p_ones + (1.0 - p_ones) * best


def _dense_bands_cost(
    D: int,
    p_prefix: np.ndarray,
    mu_prefix: np.ndarray,
    band: int,
    m_row: int,
    vmax: int,
    std_prefix: np.ndarray | None = None,
    *,
    tr_shift: int = 0,
) -> tuple[int, float]:
    """Expected bits per non-empty Tile Row across dense bitmap bands covering `[0, D)`."""
    if D <= 0:
        return 0, 0.0
    tr_sh = max(0, int(tr_shift))
    band_log = max(1, band >> tr_sh) if tr_sh > 0 else band
    nb = max(1, -(-D // band_log))
    if D > 1:
        ord_d = np.lexsort((np.arange(D, dtype=np.int64), -p_prefix[:D], -mu_prefix[:D]))
        p_d = p_prefix[ord_d]
        mu_d = mu_prefix[ord_d]
        std_d = std_prefix[ord_d] if std_prefix is not None else None
    else:
        p_d = p_prefix[:D]
        mu_d = mu_prefix[:D]
        std_d = std_prefix[:D] if std_prefix is not None else None
    oct_d = _gene_octaves(mu_d, std_d)
    n_oct_d = max(1, int(oct_d.max()) + 1)

    bounds = np.array([int(round(D * i / nb)) for i in range(nb + 1)], dtype=np.int64)
    diffs = np.diff(bounds)
    U_arr = (np.maximum(1, diffs) << tr_sh).astype(np.float64) if tr_sh > 0 else np.maximum(1, diffs).astype(np.float64)
    band_id = np.repeat(np.arange(nb, dtype=np.int64), diffs)
    s_oct = np.bincount(oct_d * nb + band_id, weights=p_d, minlength=n_oct_d * nb).reshape(n_oct_d, nb)
    mb_arr = s_oct.sum(axis=0)
    p_act = np.where(mb_arr > 40.0, 1.0, -np.expm1(-np.maximum(mb_arr, 0.0)))
    p_act_safe = np.maximum(p_act, 1e-12)
    m_act = np.clip(mb_arr / p_act_safe, 1.0, U_arr)
    m_oct = s_oct / p_act_safe[None, :]

    val_act = _val_act_from_oct_masses(m_oct, m_act, vmax)
    tot = 0.0
    val_b_ub = 1 if vmax <= 1 else min(24, _bw(min(vmax, 1 << SSCM_MAX_K) - 1) + 2)
    for i in range(nb):
        U = int(U_arr[i])
        ma = float(m_act[i])
        bm_cp = math.floor(max(0.0, ma - 1.0) / 64.0) * _bw(U - 1) if (ma > 64.0 and U > 1024) else 0.0
        M = min(U, max(1, m_row))
        wm_est = 0 if U <= 1 else _bw(U - 1)
        wl_est = max(1, _bw(U + int(bm_cp) + val_b_ub * M + 16))
        tot += 1.0 + float(p_act[i]) * (U + bm_cp + float(val_act[i]) + wm_est + wl_est + _TILE_DECODE_AMORT_BITS)
    return nb, tot


def _sparse_cost_matrix(
    pts: np.ndarray,
    cp: np.ndarray,
    P_oct: np.ndarray | None,
    max_span: int,
    m_row: int,
    vmax: int,
    pos_mode: int = 0,
    *,
    max_mu: float = 1.0,
    d_start_mask: np.ndarray | None = None,
    tr_shift: int = 0,
) -> np.ndarray:
    """Vectorized upper-triangular expected bit cost `C[a, b]` for sparse Tile Column `[pts[a], pts[b])`."""
    _ = pos_mode
    INF = np.inf
    K_pts = len(pts)
    U = pts[None, :] - pts[:, None]
    tr_sh = max(0, int(tr_shift))

    # Tile Column proliferation & micro-column guard:
    # Enforce U_tile >= 64 on sparse Tile Columns (allowing U_tile >= 24 at `a == 0` when `max_mu > 16` so extreme
    # housekeeping genes don't pollute `k`, and allowing `[D, Gnz]` when `0 < Gnz - D < min_u`).
    base_min_u = max(1, 64 >> tr_sh) if tr_sh > 0 else 64
    base_min_u_a0 = max(1, 24 >> tr_sh) if tr_sh > 0 else 24
    min_u = min(base_min_u, max(1, max_span // 3))
    min_u_a0 = min(base_min_u_a0, min_u) if max_mu > 16.0 else min_u
    a_idx = np.arange(K_pts)[:, None]
    b_idx = np.arange(K_pts)[None, :]
    u_req = np.where(a_idx == 0, min_u_a0, min_u)
    if d_start_mask is not None:
        small_rem = d_start_mask[:, None] & (b_idx == (K_pts - 1)) & (U > 0)
    else:
        small_rem = (a_idx == 0) & (b_idx == (K_pts - 1)) & (U > 0)
    valid = ((U >= u_req) | small_rem) & (U <= max_span)

    if tr_sh > 0:
        Ui = np.where(valid, U.astype(np.int64) << tr_sh, 1)
        Uf = Ui.astype(np.float64)
    else:
        Uf = np.where(valid, U, 1).astype(np.float64)
        Ui = np.where(valid, U, 1).astype(np.int64)
    mbar = np.where(valid, cp[None, :] - cp[:, None], 0.0)

    p_act = np.where(mbar > 40.0, 1.0, -np.expm1(-np.maximum(mbar, 0.0)))
    p_act_safe = np.maximum(p_act, 1e-12)
    m_act = np.clip(mbar / p_act_safe, 1.0, Uf)
    ncp_m = np.floor(np.maximum(0.0, m_act - 1.0) / 64.0)

    # 1. Bitmap-64 (tbit == 0)
    bw_u = np.where(Ui <= 1, 0.0, np.ceil(np.log2(np.maximum(Ui, 2).astype(np.float64))))
    bm_cp = np.where((m_act > 64.0) & (Uf > 1024.0), ncp_m * bw_u, 0.0)
    c_bm = Uf + bm_cp

    # 2. Present SEF-64 (tbit == 1 when 2 * m <= U): Z = U - m
    Z = np.maximum(0.0, Uf - m_act)
    q_sef = np.maximum(1.0, np.floor(np.maximum(Z, 1.0) / m_act))
    l_sef = np.maximum(0, np.floor(np.log2(q_sef)).astype(np.int64))
    max_hq = np.floor(Z / np.ldexp(1.0, l_sef))
    pcw_m = np.where((m_act > 64.0) & (max_hq >= 1.0), np.ceil(np.log2(max_hq + 1.0)), 0.0)
    c_sef_plain = np.minimum(
        m_act * bw_u,
        m_act * l_sef + np.where(max_hq >= 1.0, ncp_m * pcw_m + m_act + max_hq, 0.0),
    )
    c_sef = np.where(Z < 0.5, 0.0, c_sef_plain)

    # 3. Speed-Guarded Absent-SEF-64 (tbit == 1 when 2 * m > U): ABSEF_GUARD_NUM * ab <= ABSEF_GUARD_DEN * bmb
    qz = np.maximum(1.0, np.floor(m_act / np.maximum(Z, 1.0)))
    lz = np.maximum(0, np.floor(np.log2(qz)).astype(np.int64))
    max_hq_z = np.floor(m_act / np.ldexp(1.0, lz))
    ncp_z = np.floor(np.maximum(0.0, Z - 1.0) / 64.0)
    pcw_z = np.where((Z > 64.0) & (max_hq_z >= 1.0), np.ceil(np.log2(max_hq_z + 1.0)), 0.0)
    aef_cp = np.where(m_act > 64.0, ncp_m * bw_u, 0.0)
    ab_sef = np.minimum(
        Z * bw_u,
        Z * lz + np.where(max_hq_z >= 1.0, ncp_z * pcw_z + Z + max_hq_z, 0.0),
    )
    ab_raw = np.where(Z < 0.5, 0.0, aef_cp + ab_sef)
    c_aef = np.where(ab_raw * float(ABSEF_GUARD_NUM) <= c_bm * float(ABSEF_GUARD_DEN), ab_raw, INF)

    pos_act = np.where(2.0 * m_act <= Uf, np.minimum(c_bm, c_sef), np.minimum(c_bm, c_aef))

    if P_oct is not None:
        inv_p_act = np.where(valid, 1.0 / p_act_safe, 0.0)
        val_act = _val_act_from_prefix_oct(P_oct, inv_p_act, m_act, vmax)
    else:
        val_act = 1.0 if vmax <= 1 else (7.0 + m_act * float(min(6, _bw(vmax - 1))))

    M_ub = np.minimum(Ui, max(1, m_row))
    wm = bw_u
    pos_ub = np.minimum(Uf, M_ub * bw_u)
    val_b = 1.0 if vmax <= 1 else float(min(24, _bw(min(vmax, 1 << SSCM_MAX_K) - 1) + 2))
    wl = np.ceil(np.log2(np.maximum(2.0, pos_ub + val_b * M_ub + 16.0)))
    hdr_act = wm + 1.0 + wl

    cost = np.where(
        mbar <= 1e-15,
        1.0,
        1.0 + p_act * (pos_act + val_act + hdr_act + _TILE_DECODE_AMORT_BITS),
    )
    return np.where(valid, cost, INF)


def _compute_scale_aware_order(
    gene_nnz: np.ndarray,
    gene_sum: np.ndarray | None,
    n_ne: int,
    dense_p: float,
    vmax: int,
    col_sumsq: np.ndarray | None = None,
) -> tuple[np.ndarray, int, np.ndarray, np.ndarray | None, list[int]]:
    """Order active columns by `(occupancy_tier, -floor(2*log2(gene_mean)), -gene_nnz, col_id)` when heterogeneous."""
    G = int(len(gene_nnz))
    if gene_sum is not None and len(gene_sum) != G:
        raise ValueError(f"gene_sum length {len(gene_sum)} != G={G}")
    if col_sumsq is not None and len(col_sumsq) != G:
        raise ValueError(f"col_sumsq length {len(col_sumsq)} != G={G}")

    act = np.flatnonzero(gene_nnz > 0).astype(np.int32)
    dead = np.flatnonzero(gene_nnz == 0).astype(np.int32)
    Gnz = int(len(act))
    if Gnz == 0:
        return np.arange(G, dtype=np.int32), 0, np.zeros(0, dtype=np.float64), None, []

    gn_act = gene_nnz[act]
    gn_act_f = gn_act.astype(np.float64)
    p_act_g = np.clip(gn_act_f / max(1, n_ne), 1e-12, 1.0)
    if gene_sum is not None:
        gs_act = np.asarray(gene_sum, dtype=np.float64)[act]
        mu_act = np.maximum(1.0, gs_act / gn_act_f)
        if col_sumsq is not None:
            ssq_act = np.asarray(col_sumsq, dtype=np.float64)[act]
            std_act: np.ndarray | None = np.sqrt(np.maximum(0.0, ssq_act / gn_act_f - mu_act * mu_act))
        else:
            std_act = None
    else:
        mu_act = np.ones(Gnz, dtype=np.float64)
        std_act = None

    # Activate scale stratification when expression scale genuinely varies across columns (`max(mu) > 3.2`
    # or >= 2 half-octaves between 10th and 99th percentile; preserves pure `-gene_nnz` on uniform ATAC matrices!).
    use_scale = False
    if gene_sum is not None and vmax > 2:
        max_mu = float(np.max(mu_act))
        if max_mu > 3.2:
            use_scale = True
        elif max_mu > 1.5 and Gnz >= 4:
            q10, q99 = np.percentile(mu_act, [10.0, 99.0])
            if float(q99) / max(1.0, float(q10)) > 1.6:
                use_scale = True

    if use_scale:
        dp_thr = float(np.clip(dense_p, 1e-6, 0.999999))
        is_dense = p_act_g >= dp_thr
        # High-occupancy tiers >= dense_p (tiers 0..6, keeping >= 0.84 together for Guarded Absent-SEF-64)
        t_dense = np.full(Gnz, 6, dtype=np.int64)
        t_dense = np.where(p_act_g >= max(dp_thr, 0.42), 5, t_dense)
        t_dense = np.where(p_act_g >= max(dp_thr, 0.62), 4, t_dense)
        t_dense = np.where(p_act_g >= max(dp_thr, 0.84), 3, t_dense)
        t_dense = np.where(p_act_g >= max(dp_thr, 0.94), 2, t_dense)
        t_dense = np.where(p_act_g >= max(dp_thr, 0.98), 1, t_dense)
        t_dense = np.where(p_act_g >= 1.0 - 1e-12, 0, t_dense)
        # Half-octave sparse tiers < dense_p (tiers >= 7)
        t_sparse = 7 + np.floor(-2.0 * np.log2(np.maximum(p_act_g / dp_thr, 1e-12))).astype(np.int64)
        occ_tier = np.where(is_dense, t_dense, np.maximum(7, t_sparse))

        scale_tier = np.floor(2.0 * np.log2(mu_act)).astype(np.int64)
        gn_max = int(gn_act.max())
        if gn_max < (1 << 44):
            sc_inv = 64 - np.clip(scale_tier, -15, 64)
            occ_clamped = np.clip(occ_tier, 0, 255)
            packed_key = (occ_clamped << 51) | (sc_inv << 44) | (gn_max - gn_act)
            perm = np.argsort(packed_key, kind="stable")
        else:
            perm = np.lexsort((act, -gn_act, -scale_tier, occ_tier))
        act_ord = act[perm]
        mu_ord = mu_act[perm]
        std_ord = std_act[perm] if std_act is not None else None
        occ_ord = occ_tier[perm]
        sc_ord = scale_tier[perm]

        chg = np.flatnonzero((occ_ord[1:] != occ_ord[:-1]) | (sc_ord[1:] != sc_ord[:-1])) + 1
        if len(chg) > 96:
            occ_chg = set((np.flatnonzero(occ_ord[1:] != occ_ord[:-1]) + 1).tolist())
            sc_only = [int(c) for c in chg if int(c) not in occ_chg]
            if len(occ_chg) >= 96:
                scale_cuts = sorted(occ_chg)[:96]
            else:
                bounds_all = np.array([0] + chg.tolist() + [Gnz], dtype=np.int64)
                p_ord = p_act_g[perm]
                cp_tmp = np.concatenate([[0.0], np.cumsum(p_ord)])
                run_mass = cp_tmp[bounds_all[1:]] - cp_tmp[bounds_all[:-1]]
                c_to_pos = {int(c): k for k, c in enumerate(chg.tolist())}
                scored = []
                for c in sc_only:
                    k = c_to_pos[c]
                    w = min(float(run_mass[k]), float(run_mass[k + 1])) * abs(int(sc_ord[c]) - int(sc_ord[c - 1]))
                    scored.append((w, c))
                scored.sort(reverse=True)
                keep_n = 96 - len(occ_chg)
                scale_cuts = sorted(occ_chg | {c for _, c in scored[:keep_n]})
        else:
            scale_cuts = chg.tolist()
    else:
        perm = np.argsort(-gn_act, kind="stable")
        act_ord = act[perm]
        mu_ord = mu_act[perm]
        std_ord = std_act[perm] if std_act is not None else None
        scale_cuts = []

    order = np.concatenate([act_ord, dead]).astype(np.int32)
    return order, Gnz, mu_ord, std_ord, scale_cuts


def _plan_tile_columns_dp(
    gene_nnz: np.ndarray,
    n_rows: int,
    max_tile_cols: int | None = None,
    D_range: tuple[int, int] | None = None,
    D_step: int = 128,
    RG: int = 2048,
    cuts: str = "dp",
    *,
    gene_sum: np.ndarray | None = None,
    col_sum: np.ndarray | None = None,
    col_sumsq: np.ndarray | None = None,
    band: int = 256,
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
) -> Layout:
    """Choose dense cutoff `D >= 0` and adaptive Tile Column boundaries `[D .. Gnz]` via scale-aware backward DP."""
    max_tc = int(max_tile_cols) if max_tile_cols is not None else None
    if gene_sum is None and col_sum is not None:
        gene_sum = col_sum
    gene_nnz = np.asarray(gene_nnz, dtype=np.int64)
    G = int(len(gene_nnz))
    RG = max(1, int(RG))
    band = max(1, int(band))
    mv_out = max(0, int(max_value)) if max_value is not None else 0
    total_nnz_in = int(gene_nnz.sum()) if G > 0 else 0
    eff_tr = resolve_tile_rows(int(n_rows), G, total_nnz_in, tile_rows)
    eff_b = _tile_row_shift_of(eff_tr)
    B = eff_tr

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
        )

    n_ne = max(1, int(n_nonempty_rows if n_nonempty_rows is not None else n_rows))
    if eff_b > 0:
        n_tr = ((int(n_rows) - 1) >> eff_b) + 1
        if n_nonempty_tile_rows is not None:
            n_ne_rec = max(1, min(n_tr, int(n_nonempty_tile_rows)))
        else:
            q_ne = min(1.0, max(0.0, float(n_ne) / max(1, int(n_rows))))
            p_ne_tr = 1.0 - ((1.0 - q_ne) ** B)
            n_ne_rec = max(1, min(n_tr, int(round(n_tr * max(p_ne_tr, 1e-12)))))
        n_ne_slots = n_ne_rec * B
    else:
        n_ne_rec = n_ne
        n_ne_slots = n_ne

    vmax = max(1, int(max_value)) if max_value is not None else 256
    order, Gnz, mu_ord, std_ord, scale_cuts = _compute_scale_aware_order(
        gene_nnz, gene_sum, n_ne_slots, dense_p, vmax, col_sumsq=col_sumsq
    )
    max_mu = float(np.max(mu_ord)) if len(mu_ord) > 0 else 1.0

    if Gnz == 0:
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
        )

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

    m_row = (
        max(1, eff_max_m)
        if eff_max_m is not None
        else min(max(Gnz << eff_b, 1), max(1, int(round(float(total_nnz_in) / n_ne_rec * 4.0))))
    )

    p = gene_nnz[order][:Gnz] / n_ne_rec
    p_slot = (p / float(B)) if eff_b > 0 else p
    cp = np.concatenate([[0.0], np.cumsum(p)])

    if max_tc == 1:
        nd = 1 if (D_range is not None and D_range[0] > 0) else 0
        tile_col_cuts = np.array([0, Gnz], dtype=np.int32)
        order_s, inv_s = _enforce_intratile_ascending(order, tile_col_cuts, G)
        wm, wl = compute_widths(
            tile_col_cuts, nd, max_row_nnz=eff_max_m, max_value=vmax, max_cell_excess=eff_max_exc, tile_rows=eff_tr
        )
        return Layout(
            n_rows=int(n_rows),
            G=G,
            tile_col_cuts=tile_col_cuts,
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
            tile_rows=eff_tr,
        )

    band_log = max(1, band >> eff_b) if eff_b > 0 else band
    d_step_eff = max(1, D_step >> eff_b) if eff_b > 0 else max(1, D_step)

    if D_range is not None:
        d0, d1 = int(D_range[0]), int(D_range[1])
        if Gnz <= d0 and d0 > 0:
            tile_col_cuts = np.array([0, Gnz], dtype=np.int32)
            order_s, inv_s = _enforce_intratile_ascending(order, tile_col_cuts, G)
            wm, wl = compute_widths(
                tile_col_cuts, 1, max_row_nnz=eff_max_m, max_value=vmax, max_cell_excess=eff_max_exc, tile_rows=eff_tr
            )
            return Layout(
                n_rows=int(n_rows),
                G=G,
                tile_col_cuts=tile_col_cuts,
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
                tile_rows=eff_tr,
            )
        Ds = [d for d in range(d0, min(d1, Gnz) + 1, max(1, D_step))] or [min(d0, Gnz)]
    else:
        d_cross = int(np.sum(p_slot >= dense_p))
        min_d = max(1, max(64, band // 2) >> eff_b) if eff_b > 0 else max(64, band // 2)
        max_d = min(Gnz, band_log * 24)
        if d_cross < min_d:
            Ds = [0]
        else:
            win_d = max(d_step_eff * 4, 512 >> eff_b) if eff_b > 0 else 512
            lo_d = max(min_d, ((d_cross - win_d) // d_step_eff) * d_step_eff)
            hi_d = min(max_d, ((d_cross + win_d + d_step_eff - 1) // d_step_eff) * d_step_eff)
            Ds = [0] + sorted({d for d in range(lo_d, hi_d + 1, d_step_eff) if 0 < d <= max_d} | {min(d_cross, max_d)})

    if cuts == "even":
        D = Ds[-1]
        base_4k = 8192 if eff_b > 0 else 4096
        s_target = max_tc if max_tc is not None else min(MAX_TILE_COLS, max(2, math.ceil(max(Gnz - D, 1) / base_4k) + (1 if D else 0)))
        s_rem = max(1, s_target - (1 if D else 0))
        if D >= Gnz:
            tile_col_cuts = np.array([0, Gnz], dtype=np.int32)
            nd = 1 if D > 0 else 0
        else:
            rest = np.cumsum(gene_nnz[order][D:Gnz])
            lo = [0, D] if D > 0 else [0]
            for j in range(1, s_rem):
                c = D + int(np.searchsorted(rest, rest[-1] * j / s_rem))
                if lo[-1] < c < Gnz:
                    lo.append(c)
            lo.append(Gnz)
            tile_col_cuts = np.array(sorted(set(lo)), dtype=np.int32)
            nd = 1 if D > 0 else 0
        order_s, inv_s = _enforce_intratile_ascending(order, tile_col_cuts, G)
        wm, wl = compute_widths(
            tile_col_cuts, nd, max_row_nnz=eff_max_m, max_value=vmax, max_cell_excess=eff_max_exc, tile_rows=eff_tr
        )
        return Layout(
            n_rows=int(n_rows),
            G=G,
            tile_col_cuts=tile_col_cuts,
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
            tile_rows=eff_tr,
        )

    max_nb = max((max(1, -(-d // band_log)) if d > 0 else 0) for d in Ds)
    max_s_total = min(MAX_TILE_COLS, max_tc) if max_tc is not None else MAX_TILE_COLS
    min_s_rem = max(1, max_s_total - max_nb)
    if eff_b == 0:
        if max_tile_span is not None:
            span_cap = max(int(max_tile_span), math.ceil(Gnz / min_s_rem))
        elif max_tc is not None:
            span_cap = max(4096, math.ceil(Gnz / max(1, max_tc - (1 if max(Ds) > 0 else 0))) * 2)
        else:
            if Gnz <= 4096 * min_s_rem:
                span_cap = 4096
            elif Gnz <= 65535 * min_s_rem:
                span_cap = min(65535, max(8192, math.ceil(Gnz / min_s_rem)))
            else:
                span_cap = max(8192, math.ceil(Gnz / min_s_rem))
    else:
        # SEF-64 supports U_tile up to 2^31 - 1; let backward DP freely choose max_tc >= 1 without an artificial span cap!
        min_span_dp = math.ceil(Gnz / max(1, min_s_rem // 2))
        max_u_allowed = max(1, (0x7FFFFFFF >> eff_b))
        if max_tile_span is not None:
            span_cap = min(max_u_allowed, max(int(max_tile_span), min_span_dp))
        elif max_tc is not None:
            span_cap = min(max_u_allowed, max(Gnz, 1))
        else:
            span_cap = min(max_u_allowed, max(Gnz, 1))

    cand = set(Ds) | {0, Gnz} | set(scale_cuts)
    if max_mu > 16.0:
        for c_hk in (24, 32, 48, 64):
            c_s = max(1, c_hk >> eff_b) if eff_b > 0 else c_hk
            if c_s < Gnz:
                cand.add(c_s)
    p_mono = np.minimum.accumulate(p_slot)
    for i in range(1, 64):
        cand.add(int(np.searchsorted(-p_mono, -p_mono[0] * (2.0 ** (-i / 2.0)), side="right")))
    n_absef = int(np.sum(p_slot >= 0.84))
    aef_thr = max(8, 512 >> eff_b) if eff_b > 0 else 512
    if n_absef > aef_thr:
        step_aef = aef_thr if n_absef <= (16384 >> eff_b) else max(16, 1024 >> eff_b)
        for c_aef in range(step_aef, n_absef + 1, step_aef):
            cand.add(c_aef)
    n_grid = min(Gnz, min(140, max(48, 2 * math.ceil(Gnz / max(span_cap, 1)) + 4)))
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
    d_start_mask = np.zeros(len(pts_list), dtype=bool)
    for d_val in Ds:
        if d_val in d_to_idx:
            d_start_mask[d_to_idx[d_val]] = True

    if gene_sum is not None:
        oct_ord = _gene_octaves(mu_ord, std_ord)
        n_oct = max(1, int(oct_ord.max()) + 1) if len(oct_ord) > 0 else 1
        n_iv = len(pts) - 1
        P_oct: np.ndarray | None = np.zeros((n_oct, len(pts)), dtype=np.float64)
        if n_iv > 0 and Gnz > 0:
            iv_id = np.repeat(np.arange(n_iv, dtype=np.int64), np.diff(pts))
            dP = np.bincount(oct_ord * n_iv + iv_id, weights=p, minlength=n_oct * n_iv).reshape(n_oct, n_iv)
            P_oct[:, 1:] = np.cumsum(dP, axis=1)
    else:
        P_oct = None

    C_full = _sparse_cost_matrix(
        pts,
        cp[pts],
        P_oct,
        span_cap,
        m_row,
        vmax,
        pos_mode,
        max_mu=max_mu,
        d_start_mask=d_start_mask,
        tr_shift=eff_b,
    )

    # Single-sink backward DP to `K_pts - 1` (`Gnz`): solves all `D in Ds` in one O(max_s_rem * K^2) pass!
    K_pts = len(pts)
    max_s_rem = 0
    for D in Ds:
        if D < Gnz:
            nb_d = max(1, -(-D // band_log)) if D > 0 else 0
            sr_d = min(MAX_TILE_COLS - nb_d, max_tc - (1 if D > 0 else 0)) if max_tc is not None else (MAX_TILE_COLS - nb_d)
            if sr_d > max_s_rem:
                max_s_rem = sr_d

    dp_rev = np.full((max_s_rem + 1, K_pts), np.inf, dtype=np.float64)
    nxt_arg = np.full((max_s_rem + 1, K_pts), -1, dtype=np.int32)
    dp_rev[0, K_pts - 1] = 0.0
    if max_s_rem > 0:
        scores = np.empty((K_pts, K_pts), dtype=np.float64)
        row_idx = np.arange(K_pts)
        for j in range(1, max_s_rem + 1):
            np.add(C_full, dp_rev[j - 1, None, :], out=scores)
            b_best = np.argmin(scores, axis=1)
            v_best = scores[row_idx, b_best]
            ok = np.isfinite(v_best)
            dp_rev[j, ok] = v_best[ok]
            nxt_arg[j, ok] = b_best[ok]

    best: tuple[float, int, list[int]] | None = None
    for D in Ds:
        nb, d_cost = _dense_bands_cost(D, p, mu_ord, band, m_row, vmax, std_prefix=std_ord, tr_shift=eff_b)
        if D == Gnz:
            if nb <= MAX_TILE_COLS:
                total = d_cost
                if best is None or total < best[0]:
                    best = (total, D, [])
            continue
        if max_tc is not None:
            s_rem = min(MAX_TILE_COLS - nb, max_tc - (1 if D > 0 else 0))
        else:
            s_rem = MAX_TILE_COLS - nb
        if s_rem < 1:
            continue
        i0 = d_to_idx[D]
        jbest = int(np.argmin(dp_rev[1 : s_rem + 1, i0])) + 1
        if not np.isfinite(dp_rev[jbest, i0]):
            continue
        total = d_cost + float(dp_rev[jbest, i0])
        if best is None or total < best[0]:
            cuts_out: list[int] = []
            cur_i, cur_j = i0, jbest
            while cur_j > 0:
                nxt_i = int(nxt_arg[cur_j, cur_i])
                cuts_out.append(int(pts[nxt_i]))
                cur_i = nxt_i
                cur_j -= 1
            best = (total, D, sorted(cuts_out))

    assert best is not None
    _, D_win, sparse_cuts = best
    if D_win > 0:
        tile_col_cuts = np.array(sorted({0, D_win} | set(sparse_cuts)), dtype=np.int32)
        nd = 1
    else:
        tile_col_cuts = np.array(sorted({0} | set(sparse_cuts)), dtype=np.int32)
        nd = 0
    order_s, inv_s = _enforce_intratile_ascending(order, tile_col_cuts, G)
    wm, wl = compute_widths(
        tile_col_cuts, nd, max_row_nnz=eff_max_m, max_value=vmax, max_cell_excess=eff_max_exc, tile_rows=eff_tr
    )
    return Layout(
        n_rows=int(n_rows),
        G=G,
        tile_col_cuts=tile_col_cuts,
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
        tile_rows=eff_tr,
    )


def plan_layout(
    gene_nnz: np.ndarray,
    gene_sum: np.ndarray,
    n_rows: int,
    band: int = 256,
    *,
    col_sumsq: np.ndarray | None = None,
    n_nonempty_rows: int | None = None,
    n_nonempty_tile_rows: int | None = None,
    dense_p: float = 0.28,
    max_row_nnz: int | None = None,
    max_tile_row_nnz: int | None = None,
    max_value: int | None = None,
    max_cell_excess: int | None = None,
    max_tile_row_excess: int | None = None,
    pos_mode: int = 0,
    gene_nnz_exact: bool = True,
    has_row_order: bool = False,
    tile_rows: int | None = None,
    **kw,
) -> Layout:
    """Plan Tile Columns; if `D > 0`, sort `[0, D)` by conditional mean count descending and split into bands."""
    band = max(1, int(band))
    lay = _plan_tile_columns_dp(
        gene_nnz,
        n_rows,
        gene_sum=gene_sum,
        col_sumsq=col_sumsq,
        band=band,
        dense_p=dense_p,
        n_nonempty_rows=n_nonempty_rows,
        n_nonempty_tile_rows=n_nonempty_tile_rows,
        max_row_nnz=max_row_nnz,
        max_tile_row_nnz=max_tile_row_nnz,
        max_value=max_value,
        max_cell_excess=max_cell_excess,
        max_tile_row_excess=max_tile_row_excess,
        pos_mode=pos_mode,
        gene_nnz_exact=gene_nnz_exact,
        has_row_order=has_row_order,
        tile_rows=tile_rows,
        **kw,
    )
    G = lay.G
    if lay.n_tile_cols == 0 or lay.ndense == 0:
        return lay

    eff_tr = lay.tile_rows
    eff_b = lay.tile_row_shift
    band_log = max(1, band >> eff_b) if eff_b > 0 else band
    gene_nnz_arr = np.asarray(gene_nnz, dtype=np.int64)
    vmax = max(1, int(max_value)) if max_value is not None else 256

    D = int(lay.tile_col_cuts[1])
    order_s = lay.src_of_stored.copy()
    inv_s = lay.stored_of_src.copy()
    if D > 1:
        # `lay.src_of_stored[:D]` is already sorted ascending by column ID, so stable lexsort on `(-gn0, -mu0)`
        # preserves exact ascending column-ID tie-breaking without re-sorting all `G` columns!
        s0 = order_s[:D]
        gn0 = np.maximum(1.0, gene_nnz_arr[s0].astype(np.float64))
        mu0 = np.asarray(gene_sum, dtype=np.float64)[s0] / gn0
        d_sorted = s0[np.lexsort((-gn0, -mu0))]
        nb = max(1, -(-D // band_log))
        bands = [int(round(D * i / nb)) for i in range(nb + 1)]
        for b_idx in range(nb):
            a_b, b_b = bands[b_idx], bands[b_idx + 1]
            if b_b - a_b > 1:
                d_sorted[a_b:b_b] = np.sort(d_sorted[a_b:b_b])
        order_s[:D] = d_sorted
        inv_s[order_s[:D]] = np.arange(D, dtype=np.int32)
    else:
        nb = max(1, -(-D // band_log))
        bands = [int(round(D * i / nb)) for i in range(nb + 1)]
    tile_col_cuts = np.array(bands + [int(x) for x in lay.tile_col_cuts[2:]], dtype=np.int32)
    nd = nb

    if len(tile_col_cuts) - 1 > MAX_TILE_COLS:
        raise ValueError(f"Planned {len(tile_col_cuts) - 1} Tile Columns, exceeding MAX_TILE_COLS={MAX_TILE_COLS}")

    mv_out = max(0, int(max_value)) if max_value is not None else 0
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
    wm, wl = compute_widths(
        tile_col_cuts, nd, max_row_nnz=eff_max_m, max_value=vmax, max_cell_excess=eff_max_exc, tile_rows=eff_tr
    )
    return Layout(
        n_rows=lay.n_rows,
        G=G,
        tile_col_cuts=tile_col_cuts,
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
        tile_rows=eff_tr,
    )



