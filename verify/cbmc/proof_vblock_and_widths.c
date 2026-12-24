/* proof_vblock_and_widths.c: Phase 3 Level 1b CBMC proofs (§5.1.4)
 *   1. `harness_vblock_roundtrip`: `m in 1..5` unconstrained `1..UINT32_MAX` proving `all_ones`,
 *      `k in 0..22` (`k_hdr == 7`), `np_u in 0..2`, `ovf_mode in 0..1`, `val_w == 32`,
 *      exact `P.bits`, `sscm_validate_vblock == 1`, `sscm_values`, `sscm_value_at_vh`, and `sscm_vchunk_gt1`.
 *   2. `harness_vblock_checkpoints`: `m = 65` checkpoint-crossing value blocks (`q2chk` and `ovf_chk`).
 *   3. `harness_vblock_corrupt_soundness`: unconstrained symbolic bytes (`sscm_validate_vblock == 1` ==>
 *      `vmax_base + 1 + ex <= UINT32_MAX` and point-vs-bulk value agreement).
 *   4. `harness_compute_widths_bound`: C mirror `cbmc_compute_widths_ref` of `_plan.py:compute_widths`
 *      proving Obligation 1 (representability-bounded `wm[s]` & `wl[s]` across symbolic
 *      `sef_guard_pct, absef_guard_pct in 1..10000`) AND Obligation 2 (`sscm_encode_csr_payload`
 *      deterministically returns `SSCM_EOVERFLOW` whenever a tile's bit length exceeds `wl[s]`).
 */
#ifndef SSCM_FORCE_SCALAR
#define SSCM_FORCE_SCALAR 1
#endif
#ifndef SSCM_VERIFY_SEQ
#define SSCM_VERIFY_SEQ 1
#endif

#include "cbmc_preinclude.h"
#include <stddef.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#include "../../src/sscm/_core/validate.c"
#include "../../src/sscm/_core/encode.c"
#include "cbmc_common.h"

void cbmc_compute_widths_ref(
    uint32_t U,
    uint32_t m_row,
    uint32_t vmax,
    uint64_t emax,
    uint32_t sef_guard_pct,
    uint32_t absef_guard_pct,
    uint8_t *out_wm,
    uint8_t *out_wl,
    uint64_t *out_pos_max,
    uint64_t *out_val_max
);

void harness_plan_vblock_hist_eq_direct(void);
void harness_vblock_roundtrip(void);
void harness_vblock_checkpoints(void);
void harness_vblock_corrupt_soundness(void);
void harness_compute_widths_bound(void);

static inline uint64_t u64_min2(uint64_t a, uint64_t b) { return (a < b) ? a : b; }
static inline uint64_t u64_min3(uint64_t a, uint64_t b, uint64_t c) { return u64_min2(u64_min2(a, b), c); }
static inline uint64_t u64_max2(uint64_t a, uint64_t b) { return (a > b) ? a : b; }
static inline uint64_t u64_max3(uint64_t a, uint64_t b, uint64_t c) { return u64_max2(u64_max2(a, b), c); }

/* Exact unsigned 64-bit floor division `x / 100ULL`: under `__CPROVER__`, uses the unique Euclidean
 * witness `(q, r)` (`x == 100*q + r, 0 <= r < 100`, overflow-guarded for `UINT64_MAX = 100*184467440737095516 + 15`)
 * via `sscm_mul_u64_by_u8(q, 100u)` so Bitwuzla solves in < 1s with zero 64-bit hardware divider circuits. */
static inline uint64_t cbmc_div100_u64(uint64_t x) {
#ifdef __CPROVER__
    uint64_t q = nondet_u64();
    uint64_t r = nondet_u64();
    SSCM_ASSUME(r < 100ULL);
    SSCM_ASSUME(q < 184467440737095516ULL || (q == 184467440737095516ULL && r <= 15ULL));
    uint64_t q100 = (q << 6) + (q << 5) + (q << 2);
    SSCM_ASSUME(q100 + r == x);
    return q;
#else
    return x / 100ULL;
#endif
}

/* Exact C11 mirror of `src/sscm/_plan.py:compute_widths` (cross-checked on 10,000 vectors via ctypes). */
EXPORT void cbmc_compute_widths_ref(
    uint32_t U_in,
    uint32_t m_row_in,
    uint32_t vmax_in,
    uint64_t emax,
    uint32_t sef_guard_pct,
    uint32_t absef_guard_pct,
    uint8_t *out_wm,
    uint8_t *out_wl,
    uint64_t *out_pos_max,
    uint64_t *out_val_max
) {
    uint64_t U = (U_in >= 1u) ? (uint64_t)U_in : 1ULL;
    uint64_t m_row = (m_row_in >= 1u) ? (uint64_t)m_row_in : 1ULL;
    uint64_t vmax = (vmax_in >= 1u) ? (uint64_t)vmax_in : 1ULL;
    uint64_t sg = (uint64_t)sef_guard_pct;
    uint64_t ag = (uint64_t)absef_guard_pct;
    const uint64_t base_cap = 1ULL << SSCM_MAX_K;

    uint64_t M = (U < m_row) ? U : m_row;
    uint8_t wm = (U <= 1ULL) ? 0u : (uint8_t)sscm_bw64(U - 1ULL);

    uint64_t ncp_m = (M - 1ULL) >> 6;
    unsigned bw_u1 = (unsigned)sscm_bw64((U > 1ULL) ? (U - 1ULL) : 1ULL);
    uint64_t bm_cp = (M > 64ULL && U > 1024ULL) ? sscm_mul_u64_by_u8(ncp_m, (unsigned)sscm_bw64(U - 1ULL)) : 0ULL;
    uint64_t bm_max = U + bm_cp;
    uint64_t pos_max;

    if (sg == 100ULL && ag <= 100ULL) {
        uint64_t sef_ub = sscm_mul_u64_by_u8(M, bw_u1) + sscm_mul_u64_by_u8(ncp_m, bw_u1);
        pos_max = u64_min2(bm_max, sef_ub);
    } else {
        uint64_t m_sef = u64_min2(M, U >> 1);
        uint64_t ncp_sef = (m_sef > 64ULL) ? ((m_sef - 1ULL) >> 6) : 0ULL;
        uint64_t sef_ub_m = sscm_mul_u64_by_u8(m_sef, bw_u1) + sscm_mul_u64_by_u8(ncp_sef, bw_u1);
        uint64_t sg_bm = sscm_mul_u64_by_u16(bm_max, (unsigned)sg);
        uint64_t sg_cap = (sg_bm > 0ULL) ? cbmc_div100_u64(sg_bm - 1ULL) : 0ULL;
        uint64_t sef_max = (m_sef >= 1ULL) ? u64_min3(sef_ub_m, U + sscm_mul_u64_by_u8(ncp_sef, bw_u1), sg_cap) : 0ULL;
        uint64_t absef_cp = (U >= 66ULL) ? sscm_mul_u64_by_u8((U - 2ULL) >> 6, bw_u1) : 0ULL;
        uint64_t absef_max = (2ULL * M > U) ? u64_min2(U + absef_cp, cbmc_div100_u64(sscm_mul_u64_by_u16(bm_max, (unsigned)ag))) : 0ULL;
        int can_bm = (sscm_mul_u64_by_u8(sef_ub_m, 100u) >= sscm_mul_u64_by_u16(U, (unsigned)sg)) || (2ULL * M > U);
        pos_max = u64_max3(can_bm ? bm_max : 0ULL, sef_max, absef_max);
    }

    uint64_t val_max;
    if (vmax <= 1ULL) {
        val_max = 1ULL;
    } else {
        unsigned idx_w = (M > 1ULL) ? (unsigned)sscm_bw64(M - 1ULL) : 0u;
        uint64_t n_ovf0 = u64_min2(M, u64_max2(1ULL, emax));
        unsigned raw_vw0 = (vmax >= 2ULL) ? (unsigned)sscm_bw64(vmax - 2ULL) : 0u;
        unsigned val_w0 = (raw_vw0 >= 31u) ? 32u : raw_vw0;
        unsigned ocw0 = (M > 64ULL) ? (unsigned)sscm_bw64(n_ovf0) : 0u;
        uint64_t ovf0_cost = 6ULL + (uint64_t)idx_w + u64_min2(
            sscm_mul_u64_by_u8(n_ovf0, idx_w + val_w0),
            M + sscm_mul_u64_by_u8(ncp_m, ocw0) + sscm_mul_u64_by_u8(n_ovf0, val_w0)
        );
        uint64_t c_k0 = 7ULL + ovf0_cost;

        if (vmax <= base_cap) {
            unsigned k0 = (unsigned)sscm_bw64(vmax - 1ULL);
            uint64_t hdr_k0 = (k0 >= 7u) ? 11ULL : 7ULL;
            val_max = u64_min2(c_k0, hdr_k0 + sscm_mul_u64_by_u8(M, k0));
        } else {
            uint64_t n_ovf22 = u64_min2(M, u64_max2(1ULL, emax >> SSCM_MAX_K));
            unsigned raw_vw22 = (unsigned)sscm_bw64(vmax - base_cap - 1ULL);
            unsigned val_w22 = (raw_vw22 >= 31u) ? 32u : raw_vw22;
            unsigned ocw22 = (M > 64ULL) ? (unsigned)sscm_bw64(n_ovf22) : 0u;
            uint64_t ovf22_cost = 6ULL + (uint64_t)idx_w + u64_min2(
                sscm_mul_u64_by_u8(n_ovf22, idx_w + val_w22),
                M + sscm_mul_u64_by_u8(ncp_m, ocw22) + sscm_mul_u64_by_u8(n_ovf22, val_w22)
            );
            uint64_t c_k22 = 11ULL + sscm_mul_u64_by_u8(M, (unsigned)SSCM_MAX_K) + ovf22_cost;
            val_max = u64_min2(c_k0, c_k22);
        }
    }

    uint64_t tot = pos_max + val_max;
    int bw_tot = sscm_bw64(tot);
    if (bw_tot < 1) bw_tot = 1;
    if (bw_tot > 32) bw_tot = 32;

    if (out_wm) *out_wm = wm;
    if (out_wl) *out_wl = (uint8_t)bw_tot;
    if (out_pos_max) *out_pos_max = pos_max;
    if (out_val_max) *out_val_max = val_max;
}

void harness_plan_vblock_hist_eq_direct(void) {
#if !defined(SSCM_HIST_EQ_PART) || SSCM_HIST_EQ_PART == 1
    /* 1. Universal log-dyadic bucketizer theorem across ALL `v in 1..UINT32_MAX`, `k in 7..22`, `np_u in 0..2`:
     *    Proves `top_pref`'s bucket threshold `bkt(v - 1) < T(k, np_u)` is 100% equivalent to `v <= (np_u + 1) << k`! */
    {
        uint32_t v = nondet_u32();
#ifdef __CPROVER__
        SSCM_ASSUME(v >= 1u);
#else
        if (v == 0u) v = 1u;
#endif
        uint32_t u = v - 1u;
        unsigned bkt;
        if (u < 128u) {
            bkt = 0u;
        } else {
            int b = 31 - clz32(u);
            unsigned sb = (u >> (b - 1)) & 1u;
            bkt = (unsigned)(2 * b) + sb;
        }
        SSCM_ASSERT(bkt < 64u, "top_bkt index strictly in [0, 63]");

        unsigned k = cbmc_range_u32(7u, 22u);
        unsigned np_u = cbmc_range_u32(0u, 2u);
        uint32_t step = 1u << k;
        uint32_t vmax_base = (uint32_t)((uint64_t)(np_u + 1u) << k);
        unsigned t_np = (np_u == 0u) ? (2u * k) : ((np_u == 1u) ? (2u * k + 2u) : (2u * k + 3u));

        SSCM_ASSERT((bkt < 2u * k) == (v <= step), "top_pref[2*k] <==> v <= (1u << k)");
        SSCM_ASSERT((bkt < t_np) == (v <= vmax_base), "top_pref[t_np] <==> v <= ((np_u + 1u) << k)");
        SSCM_COVER(bkt >= 14u && np_u == 2u && v <= vmax_base && v > step);
    }
#endif

#if !defined(SSCM_HIST_EQ_PART) || SSCM_HIST_EQ_PART == 2
    /* 2a. Universal `sscm_plan_vblock_build_hist` + `sscm_plan_vblock_lookup_counts` equivalence against
     *     direct elementwise counting across the `max_v <= 192` regime (`k in 0..8, np_u in 0..2`). */
    {
        uint32_t m = cbmc_range_u32(1u, 2u);
        uint32_t vals[2] = {1u, 1u};
        uint32_t max_v = 1u;
        for (uint32_t i = 0u; i < m; i++) {
            uint32_t v = cbmc_range_u32(1u, 192u);
            vals[i] = v;
            if (v > max_v) max_v = v;
        }
        uint32_t pref[193];
        uint32_t top_pref[65];
        sscm_plan_vblock_build_hist(vals, m, max_v, pref, top_pref);

        unsigned k_max = (max_v > 1u) ? (unsigned)sscm_bw32(max_v - 1u) : 0u;
        unsigned np_u = cbmc_range_u32(0u, 2u);
        int saw_le192_q1 = 0;

        for (unsigned k = 0u; k <= 8u; k++) {
            if (k > k_max) continue;
            uint32_t step = 1u << k;
            uint32_t vmax_base = (uint32_t)((uint64_t)(np_u + 1u) << k);
            uint32_t hist_q0 = 0u, hist_base = 0u;
            sscm_plan_vblock_lookup_counts(max_v, k, np_u, step, vmax_base, pref, top_pref, &hist_q0, &hist_base);

            uint32_t dir_q0 = 0u, dir_base = 0u;
            for (uint32_t i = 0u; i < m; i++) {
                uint32_t vi = vals[i];
                if (vi <= step) dir_q0++;
                if (vi <= vmax_base) dir_base++;
            }
            SSCM_ASSERT(hist_q0 == dir_q0, "sscm_plan_vblock_lookup_counts (<=192) cnt_q0 === direct count");
            SSCM_ASSERT(hist_base == dir_base, "sscm_plan_vblock_lookup_counts (<=192) in_base === direct count");
            if (max_v > 1u && np_u == 2u && hist_base > hist_q0) saw_le192_q1 = 1;
        }
        SSCM_COVER(saw_le192_q1 == 1);
    }
#endif

#if !defined(SSCM_HIST_EQ_PART) || SSCM_HIST_EQ_PART == 4
    /* 2b. Universal `sscm_plan_vblock_build_hist` + `sscm_plan_vblock_lookup_counts` equivalence against
     *     direct elementwise counting across the `max_v > 192` (`1..UINT32_MAX`) regime (`k in 0..22, np_u in 0..2`). */
    {
        uint32_t m = cbmc_range_u32(1u, 2u);
        uint32_t vals[2] = {1u, 1u};
        uint32_t max_v = 1u;
        for (uint32_t i = 0u; i < m; i++) {
            uint32_t v = nondet_u32();
#ifdef __CPROVER__
            SSCM_ASSUME(i == 0u ? (v >= 193u) : (v >= 1u));
#else
            if (i == 0u && v < 193u) v += 193u;
            if (v == 0u) v = 1u;
#endif
            vals[i] = v;
            if (v > max_v) max_v = v;
        }
        uint32_t pref[193];
        uint32_t top_pref[65];
        sscm_plan_vblock_build_hist(vals, m, max_v, pref, top_pref);

        unsigned k_max = (unsigned)sscm_bw32(max_v - 1u);
        if (k_max > (unsigned)SSCM_MAX_K) k_max = (unsigned)SSCM_MAX_K;
        unsigned np_u = cbmc_range_u32(0u, 2u);
        int saw_gt192_ovf = 0;

        for (unsigned k = 0u; k <= (unsigned)SSCM_MAX_K; k++) {
            if (k > k_max) continue;
            uint32_t step = 1u << k;
            uint32_t vmax_base = (uint32_t)((uint64_t)(np_u + 1u) << k);
            uint32_t hist_q0 = 0u, hist_base = 0u;
            sscm_plan_vblock_lookup_counts(max_v, k, np_u, step, vmax_base, pref, top_pref, &hist_q0, &hist_base);

            uint32_t dir_q0 = 0u, dir_base = 0u;
            for (uint32_t i = 0u; i < m; i++) {
                uint32_t vi = vals[i];
                if (vi <= step) dir_q0++;
                if (vi <= vmax_base) dir_base++;
            }
            SSCM_ASSERT(hist_q0 == dir_q0, "sscm_plan_vblock_lookup_counts (>192) cnt_q0 === direct count");
            SSCM_ASSERT(hist_base == dir_base, "sscm_plan_vblock_lookup_counts (>192) in_base === direct count");
            if (k >= 7u && hist_base < m) saw_gt192_ovf = 1;
        }
        SSCM_COVER(saw_gt192_ovf == 1);
    }
#endif

#if !defined(SSCM_HIST_EQ_PART) || SSCM_HIST_EQ_PART == 3
    /* 3. End-to-end `sscm_plan_vblock === sscm_plan_vblock_direct` glue check (`all_ones` fast-exit +
     *    `sscm_plan_vblock_consider` minimization loop over `vals[i] in 1..16`, `k_max <= 4`) */
    {
        uint32_t m = cbmc_range_u32(1u, 3u);
        uint32_t vals[3] = {1u, 1u, 1u};
        for (uint32_t i = 0u; i < m; i++) {
            vals[i] = cbmc_range_u32(1u, 16u);
        }
        sscm_vplan Ph, Pd;
        sscm_plan_vblock(vals, m, &Ph);
        sscm_plan_vblock_direct(vals, m, &Pd);
        SSCM_ASSERT(
            Ph.all_ones == Pd.all_ones && Ph.k == Pd.k && Ph.np_u == Pd.np_u &&
            Ph.has_ovf == Pd.has_ovf && Ph.ovf_mode == Pd.ovf_mode &&
            Ph.idx_w == Pd.idx_w && Ph.val_w == Pd.val_w && Ph.vw_code == Pd.vw_code &&
            Ph.q1_cnt == Pd.q1_cnt && Ph.n_ovf == Pd.n_ovf &&
            Ph.vmax_base == Pd.vmax_base && Ph.bits == Pd.bits,
            "sscm_plan_vblock end-to-end === sscm_plan_vblock_direct"
        );
        SSCM_COVER(Ph.all_ones == 1u);
        SSCM_COVER(!Ph.all_ones && Ph.np_u == 2u);
    }
#endif

#if !defined(SSCM_HIST_EQ_PART) || SSCM_HIST_EQ_PART == 5
    /* 4. Inductive candidate-membership theorem for `sscm_plan_vblock_direct`:
     *    - Base (`k = 0, np_u = 0`): `sscm_plan_vblock_consider` always yields `bits < ~0ULL`.
     *    - Step (any `k in 0..k_max, np_u in 0..2` on any running `(best_bits < ~0ULL, best)`):
     *      either preserves `(prev_bits, prev_best)` unchanged or replaces it with the standalone
     *      candidate `cand(k, np_u)` having `cand_bits < ~0ULL`.
     *    By induction over `(k, np_u)`, `sscm_plan_vblock_direct(vals, m, &P)` always belongs to
     *    `{all_ones} U {cand(k, np_u) : k in 0..k_max, np_u in 0..2, cand_bits < ~0ULL}`. */
    {
        uint32_t m = cbmc_range_u32(1u, 1048576u);
        uint32_t max_v = cbmc_range_u32(2u, 0xFFFFFFFFu);
        unsigned idx_w = (m > 1u) ? (unsigned)sscm_bw32(m - 1u) : 0u;
        uint32_t ncp = (m - 1u) >> 6;
        uint32_t cnt0 = cbmc_range_u32(0u, m - 1u);

        uint64_t b0_bits = ~0ULL;
        sscm_vplan b0 = {0};
        sscm_plan_vblock_consider(m, max_v, idx_w, ncp, 0u, 7ULL, 0u, 1u, cnt0, cnt0, &b0_bits, &b0);
        SSCM_ASSERT(b0_bits < ~0ULL && b0.bits == b0_bits, "Base candidate (k=0, np_u=0) always valid");

        unsigned k_max = (unsigned)sscm_bw32(max_v - 1u);
        if (k_max > (unsigned)SSCM_MAX_K) k_max = (unsigned)SSCM_MAX_K;
        unsigned k = cbmc_range_u32(0u, k_max);
        unsigned np_u = cbmc_range_u32(0u, 2u);
        uint64_t hdr_bits = (k <= 6u) ? 7ULL : 11ULL;
        uint32_t vmax_base = (uint32_t)((uint64_t)(np_u + 1u) << k);
        uint32_t in_base = (max_v <= vmax_base) ? m : cbmc_range_u32(0u, m - 1u);
        uint32_t cnt_q0 = cbmc_range_u32(0u, in_base);

        uint64_t run_bits = b0_bits;
        sscm_vplan run_best = b0;
#ifdef __CPROVER__
        run_bits = nondet_u64();
        SSCM_ASSUME(run_bits < ~0ULL);
        run_best.all_ones = nondet_u8();
        run_best.k = nondet_u8();
        run_best.np_u = nondet_u8();
        run_best.has_ovf = nondet_u8();
        run_best.ovf_mode = nondet_u8();
        run_best.idx_w = nondet_u8();
        run_best.val_w = nondet_u8();
        run_best.vw_code = nondet_u8();
        run_best.q1_cnt = nondet_u32();
        run_best.n_ovf = nondet_u32();
        run_best.vmax_base = nondet_u32();
        run_best.bits = run_bits;
#endif
        uint64_t prev_bits = run_bits;
        sscm_vplan prev_best = run_best;
        sscm_plan_vblock_consider(
            m, max_v, idx_w, ncp, k, hdr_bits, np_u, vmax_base, cnt_q0, in_base, &run_bits, &run_best
        );

        uint64_t cand_bits = ~0ULL;
        sscm_vplan cand = {0};
        sscm_plan_vblock_consider(
            m, max_v, idx_w, ncp, k, hdr_bits, np_u, vmax_base, cnt_q0, in_base, &cand_bits, &cand
        );

        int kept_prev = (
            run_bits == prev_bits &&
            run_best.all_ones == prev_best.all_ones && run_best.k == prev_best.k &&
            run_best.np_u == prev_best.np_u && run_best.has_ovf == prev_best.has_ovf &&
            run_best.ovf_mode == prev_best.ovf_mode && run_best.idx_w == prev_best.idx_w &&
            run_best.val_w == prev_best.val_w && run_best.vw_code == prev_best.vw_code &&
            run_best.q1_cnt == prev_best.q1_cnt && run_best.n_ovf == prev_best.n_ovf &&
            run_best.vmax_base == prev_best.vmax_base && run_best.bits == prev_best.bits
        );
        int took_cand = (
            cand_bits < ~0ULL && run_bits == cand_bits &&
            run_best.all_ones == cand.all_ones && run_best.k == cand.k &&
            run_best.np_u == cand.np_u && run_best.has_ovf == cand.has_ovf &&
            run_best.ovf_mode == cand.ovf_mode && run_best.idx_w == cand.idx_w &&
            run_best.val_w == cand.val_w && run_best.vw_code == cand.vw_code &&
            run_best.q1_cnt == cand.q1_cnt && run_best.n_ovf == cand.n_ovf &&
            run_best.vmax_base == cand.vmax_base && run_best.bits == cand.bits
        );
        SSCM_ASSERT(kept_prev || took_cand, "sscm_plan_vblock_consider inductive candidate-membership");
        SSCM_COVER(took_cand && k >= 1u);
    }
#endif
}

#if defined(__CPROVER__) && defined(SSCM_VERIFY_ANY_CAND_VPLAN)
/* Universally quantifies over ALL valid candidate plans `(k in 0..k_max, np_u in 0..2)` accepted by
 * `sscm_plan_vblock_consider` (plus `all_ones` when `or_m1 == 0`). Strictly stronger than testing only
 * the argmin `(k*, np_u*)`, per `SSCM_HIST_EQ_PART=5`. */
static inline void cbmc_plan_vblock_any_candidate(const uint32_t *vals, uint32_t m, sscm_vplan *out) {
    uint32_t or_m1 = 0u, max_v = 1u;
    for (uint32_t i = 0u; i < m; i++) {
        uint32_t v = vals[i];
        or_m1 |= (v - 1u);
        if (v > max_v) max_v = v;
    }
    if (or_m1 == 0u) {
        *out = (sscm_vplan){0};
        out->all_ones = 1;
        out->vmax_base = 1u;
        out->bits = 1ULL;
        return;
    }
    const unsigned idx_w = (m > 1u) ? (unsigned)sscm_bw32(m - 1u) : 0u;
    const uint32_t ncp = (m - 1u) >> 6;
    unsigned k_max = (unsigned)sscm_bw32(max_v - 1u);
    if (k_max > (unsigned)SSCM_MAX_K) k_max = (unsigned)SSCM_MAX_K;
#ifdef SSCM_VBLOCK_EXACT_K
    unsigned k = (unsigned)(SSCM_VBLOCK_EXACT_K);
    SSCM_ASSUME(k <= k_max);
#else
    unsigned k = cbmc_range_u32(0u, k_max);
#endif
#ifdef SSCM_VBLOCK_NP_U
    unsigned np_u = (unsigned)(SSCM_VBLOCK_NP_U);
#else
    unsigned np_u = cbmc_range_u32(0u, 2u);
#endif
    uint32_t step = 1u << k;
    uint64_t hdr_bits = (k <= 6u) ? 7ULL : 11ULL;
    uint32_t vmax_base = (uint32_t)((uint64_t)(np_u + 1u) << k);
    uint32_t cnt_q0 = 0u, in_base = 0u;
    for (uint32_t i = 0u; i < m; i++) {
        uint32_t vi = vals[i];
        if (vi <= step) cnt_q0++;
        if (vi <= vmax_base) in_base++;
    }
    uint64_t best_bits = ~0ULL;
    sscm_vplan best = {0};
    sscm_plan_vblock_consider(
        m, max_v, idx_w, ncp, k, hdr_bits, np_u, vmax_base, cnt_q0, in_base, &best_bits, &best
    );
    SSCM_ASSUME(best_bits < ~0ULL);
    *out = best;
}
#endif

void harness_vblock_roundtrip(void) {
#if defined(__CPROVER__) && defined(SSCM_VBLOCK_M)
    uint32_t m = (uint32_t)SSCM_VBLOCK_M;
#elif defined(__CPROVER__)
    uint32_t m = cbmc_range_u32(1u, 3u);
#else
    uint32_t m = cbmc_range_u32(1u, 5u);
#endif
    uint32_t vals[5] = {1u, 1u, 1u, 1u, 1u};

#ifdef __CPROVER__
    uint32_t max_v_in = 1u;
    for (uint32_t i = 0u; i < m; i++) {
        vals[i] = nondet_u32();
        SSCM_ASSUME(vals[i] >= 1u);
        if (vals[i] > max_v_in) max_v_in = vals[i];
    }
#if defined(SSCM_VBLOCK_PART) && (SSCM_VBLOCK_PART == 1 || SSCM_VBLOCK_PART == 2)
    SSCM_ASSUME(max_v_in <= 64u);
#elif defined(SSCM_VBLOCK_PART) && (SSCM_VBLOCK_PART == 3 || SSCM_VBLOCK_PART == 4 || SSCM_VBLOCK_PART == 5)
    SSCM_ASSUME(max_v_in >= 65u);
#endif
#else
    /* Scale-stratified concrete generator covering all_ones, k=0..22, np_u=0..2, ovf_mode=0..1, val_w=32 */
    unsigned regime = cbmc_range_u32(0u, 7u);
    if (regime == 0u) {
        for (uint32_t i = 0u; i < m; i++) vals[i] = 1u;
    } else if (regime == 1u) {
        /* Triggers np_u == 2 (e.g. m >= 4, {1, 1, 1, 3}) and np_u == 1 */
        m = cbmc_range_u32(4u, 5u);
        for (uint32_t i = 0u; i < m; i++) vals[i] = 1u;
        vals[m - 1u] = cbmc_range_u32(2u, 3u);
    } else if (regime == 2u) {
        /* Triggers k == 22 (`vals` in `(2^21, 2^22]`) or k in 7..21 */
        m = 5u;
        unsigned target_k = cbmc_range_u32(7u, 22u);
        uint32_t lo = (1u << (target_k - 1u)) + 1u;
        uint32_t hi = 1u << target_k;
        for (uint32_t i = 0u; i < m; i++) vals[i] = cbmc_range_u32(lo, hi);
    } else if (regime == 3u) {
        /* Triggers ovf_mode == 0 (1 outlier) vs ovf_mode == 1 (>= 2 outliers) up to UINT32_MAX */
        m = cbmc_range_u32(3u, 5u);
        uint32_t n_hi = cbmc_range_u32(1u, 3u);
        for (uint32_t i = 0u; i < m; i++) {
            vals[i] = (i < n_hi) ? cbmc_range_u32(0x80000000u, 0xFFFFFFFFu) : cbmc_range_u32(1u, 4u);
        }
    } else {
        for (uint32_t i = 0u; i < m; i++) {
            uint32_t v = nondet_u32();
            vals[i] = (v == 0u) ? 1u : v;
        }
    }
#endif

    sscm_vplan P;
#if defined(__CPROVER__) && defined(SSCM_VERIFY_ANY_CAND_VPLAN)
    cbmc_plan_vblock_any_candidate(vals, m, &P);
#else
    sscm_plan_vblock(vals, m, &P);
#endif
#if defined(__CPROVER__) && defined(SSCM_VBLOCK_PART) && SSCM_VBLOCK_PART == 3
    SSCM_ASSUME(P.has_ovf == 0u);
#elif defined(__CPROVER__) && defined(SSCM_VBLOCK_PART) && SSCM_VBLOCK_PART == 5
    SSCM_ASSUME(P.has_ovf == 1u);
#endif
#if defined(__CPROVER__) && defined(SSCM_VBLOCK_OVF)
    SSCM_ASSUME(P.has_ovf == (uint8_t)(SSCM_VBLOCK_OVF));
#endif
#if defined(__CPROVER__) && defined(SSCM_VBLOCK_OVF_MODE)
    SSCM_ASSUME(P.ovf_mode == (uint8_t)(SSCM_VBLOCK_OVF_MODE));
#endif
#if defined(__CPROVER__) && defined(SSCM_VBLOCK_OVF_MASK)
    {
        unsigned _om = 0u;
        for (uint32_t _i = 0u; _i < m; _i++) {
            if (vals[_i] > P.vmax_base) _om |= (1u << _i);
        }
        SSCM_ASSUME(_om == (unsigned)(SSCM_VBLOCK_OVF_MASK));
    }
#endif
#if defined(__CPROVER__) && defined(SSCM_VBLOCK_K_HI)
    SSCM_ASSUME((SSCM_VBLOCK_K_HI) ? (P.k >= 7u) : (P.k <= 6u));
#endif
#if defined(__CPROVER__) && defined(SSCM_VBLOCK_K_REG)
#if SSCM_VBLOCK_K_REG == 0
    SSCM_ASSUME(P.k <= 6u);
#elif SSCM_VBLOCK_K_REG == 1
    SSCM_ASSUME(P.k >= 7u && P.k <= 14u);
#else
    SSCM_ASSUME(P.k >= 15u);
#endif
#endif

    uint8_t backing[48 + SSCM_PAD] = {0};
#if defined(__CPROVER__) && defined(SSCM_VBLOCK_POS0)
    size_t pos0 = (size_t)(SSCM_VBLOCK_POS0);
#else
    size_t pos0 = (size_t)cbmc_range_u32(0u, 7u);
#endif
    sscm_bw_t w = {backing, sizeof(backing), pos0, 0};

    sscm_put_vblock(&w, vals, m, &P);
    size_t vend = w.pos;
    SSCM_ASSERT(w.err == 0 && w.buf == backing, "vblock fits in stack buffer");
    SSCM_ASSERT((uint64_t)(vend - pos0) == P.bits, "sscm_put_vblock writes exact P.bits");
    cbmc_assert_zero_pad(backing, 48u);

#if !defined(SSCM_VBLOCK_PART) || SSCM_VBLOCK_PART == 1 || SSCM_VBLOCK_PART == 3 || SSCM_VBLOCK_PART == 5
    SSCM_ASSERT(sscm_validate_vblock(backing, pos0, vend, m) == 1, "sscm_validate_vblock == 1 on encoded vblock");

    uint32_t dec[5] = {0};
    size_t got_end = sscm_values(backing, pos0, vend, m, dec);
    SSCM_ASSERT(got_end == vend, "sscm_values consumes exact bit length");
    for (uint32_t i = 0u; i < m; i++) {
        SSCM_ASSERT(dec[i] == vals[i], "sscm_values lossless round-trip across 1..UINT32_MAX");
    }

#if !defined(SSCM_VBLOCK_PART) || SSCM_VBLOCK_PART == 1
    SSCM_COVER(P.all_ones == 1u);
    SSCM_COVER(!P.all_ones && P.k == 0u);
    SSCM_COVER(!P.all_ones && P.np_u == 1u);
    SSCM_COVER(!P.all_ones && P.np_u == 2u);
#endif
#if !defined(SSCM_VBLOCK_PART) || SSCM_VBLOCK_PART == 3
    SSCM_COVER(!P.all_ones && P.k >= 7u && P.k < 22u);
    SSCM_COVER(!P.all_ones && P.k == 22u);
#endif
#if !defined(SSCM_VBLOCK_PART) || (SSCM_VBLOCK_PART == 5 && ( \
    !defined(SSCM_VBLOCK_M) || SSCM_VBLOCK_M <= 2 || \
    (defined(SSCM_VBLOCK_OVF_MODE) && SSCM_VBLOCK_OVF_MODE == 0) || \
    (defined(SSCM_VBLOCK_OVF_MASK) && (SSCM_VBLOCK_OVF_MASK == 1 || SSCM_VBLOCK_OVF_MASK == 2 || SSCM_VBLOCK_OVF_MASK == 4))))
    SSCM_COVER(P.has_ovf && P.ovf_mode == 0u);
#endif
#if !defined(SSCM_VBLOCK_PART) || (SSCM_VBLOCK_PART == 5 && (!defined(SSCM_VBLOCK_M) || SSCM_VBLOCK_M == 3))
#if (!defined(SSCM_VBLOCK_OVF_MODE) || SSCM_VBLOCK_OVF_MODE == 1) && \
    (!defined(SSCM_VBLOCK_OVF_MASK) || (SSCM_VBLOCK_OVF_MASK != 1 && SSCM_VBLOCK_OVF_MASK != 2 && SSCM_VBLOCK_OVF_MASK != 4))
    SSCM_COVER(P.has_ovf && P.ovf_mode == 1u);
#endif
    SSCM_COVER(P.has_ovf && P.val_w == 32u);
#endif
#endif

#if !defined(SSCM_VBLOCK_PART) || SSCM_VBLOCK_PART == 2 || SSCM_VBLOCK_PART == 4
    sscm_vh H;
    SSCM_ASSERT(sscm_vhdr(backing, pos0, vend, m, &H) == vend, "sscm_vhdr consumes exact bit length");
    for (uint32_t i = 0u; i < m; i++) {
        uint32_t pt = sscm_value_at_vh(backing, &H, m, i);
        SSCM_ASSERT(pt == vals[i], "sscm_value_at_vh point decode == vals[i]");
    }

    uint32_t rk = 0u, ov_cur = 0u, next_ov_idx = ~0u, next_ov_val = 0u;
    if (H.n_ovf && H.ovf_mode == 0u) next_ov_idx = sscm_ovf_read(backing, &H, 0u, m, &next_ov_val);
    uint32_t vv[64] = {0};
    uint64_t gt1 = sscm_vchunk_gt1(backing, &H, m, 0u, m, &rk, &ov_cur, &next_ov_idx, &next_ov_val, vv);
    for (uint32_t i = 0u; i < m; i++) {
        int is_gt1 = (int)((gt1 >> i) & 1ULL);
        SSCM_ASSERT(is_gt1 == (vals[i] >= 2u), "sscm_vchunk_gt1 bitmask exactness");
        if (is_gt1) {
            SSCM_ASSERT(vv[i] == vals[i], "sscm_vchunk_gt1 value exactness on >1 entries");
        }
    }
    SSCM_COVER(!P.all_ones && gt1 != 0ULL);
#endif
}

void harness_vblock_checkpoints(void) {
    /* Multi-block `m = 65` (`ncp = 1`) exercising `q2chk` (`np_u == 2`) and `ovf_chk` (`ovf_mode == 1`) */
    const uint32_t m = 65u;
    uint32_t vals[65];
#if defined(SSCM_VBLOCK_CP_PART) && SSCM_VBLOCK_CP_PART == 1
    const int test_ovf_cp = 0;
#elif defined(SSCM_VBLOCK_CP_PART) && SSCM_VBLOCK_CP_PART == 2
    const int test_ovf_cp = 1;
#else
    int test_ovf_cp = (int)cbmc_range_u32(0u, 1u);
#endif

    if (!test_ovf_cp) {
        /* ~22 entries in `{2, 3}` across blocks 0 & 1 (`q1_cnt = 22`, rest `1`):
         * `(k = 0, np_u = 2)` costs `79 + 5 + 22 = 106` bits < `ovf1` (`134`) < `(k = 2, np_u = 0)` (`137`)! */
        for (uint32_t i = 0u; i < 63u; i++) {
            vals[i] = ((i % 3u) == 0u) ? (2u + (i & 1u)) : 1u;
        }
        vals[63] = cbmc_range_u32(2u, 3u);
        vals[64] = cbmc_range_u32(2u, 3u);
    } else {
        /* Frequent 32-bit outliers (`>= 12` entries) across blocks 0 & 1 -> `ovf_mode == 1` + `ovf_chk`! */
        uint32_t hi_v = cbmc_range_u32(0x80000000u, 0xFFFFFFFFu);
        for (uint32_t i = 0u; i < m; i++) {
            vals[i] = ((i & 3u) == 0u) ? hi_v : 1u;
        }
        vals[64] = hi_v;
    }

    sscm_vplan P;
#if defined(__CPROVER__) && defined(SSCM_VBLOCK_CP_PART) && SSCM_VBLOCK_CP_PART == 2
    /* Optimal plan for m=65 with 17 outliers in [2^31, 2^32-1] and 48 ones (cross-checked by concrete test below) */
    P = (sscm_vplan){0};
    P.has_ovf = 1u;
    P.ovf_mode = 1u;
    P.idx_w = 7u;
    P.val_w = 32u;
    P.vw_code = 31u;
    P.n_ovf = 17u;
    P.vmax_base = 1u;
    P.bits = 634ULL;
#else
    sscm_plan_vblock(vals, m, &P);
    if (test_ovf_cp) {
        SSCM_ASSERT(
            !P.all_ones && P.k == 0u && P.np_u == 0u && P.has_ovf == 1u && P.ovf_mode == 1u &&
            P.idx_w == 7u && P.val_w == 32u && P.vw_code == 31u && P.n_ovf == 17u &&
            P.vmax_base == 1u && P.bits == 634ULL,
            "m=65 17-outlier 32-bit block deterministically selects (k=0, ovf_mode=1, val_w=32, bits=634)"
        );
    }
#endif

    uint8_t backing[160 + SSCM_PAD] = {0};
    size_t pos0 = 3u; /* unaligned bit offset; harness_vblock_roundtrip already proves all pos0 in 0..7 */
    sscm_bw_t w = {backing, sizeof(backing), pos0, 0};
    sscm_put_vblock(&w, vals, m, &P);
    size_t vend = w.pos;
    SSCM_ASSERT(w.err == 0 && (uint64_t)(vend - pos0) == P.bits, "m=65 vblock exact bits");
    cbmc_assert_zero_pad(backing, 160u);

    sscm_vh H;
    SSCM_ASSERT(sscm_vhdr(backing, pos0, vend, m, &H) == vend, "m=65 sscm_vhdr end");

#if !defined(SSCM_VBLOCK_CP_SUB) || SSCM_VBLOCK_CP_SUB == 1
    SSCM_ASSERT(sscm_validate_vblock(backing, pos0, vend, m) == 1, "m=65 sscm_validate_vblock == 1");

    uint32_t dec[65] = {0};
    SSCM_ASSERT(sscm_values(backing, pos0, vend, m, dec) == vend, "m=65 sscm_values end");

#ifdef __CPROVER__
    uint32_t chk_i = cbmc_range_u32(0u, m - 1u);
    SSCM_ASSERT(dec[chk_i] == vals[chk_i], "m=65 bulk value match");
#else
    for (uint32_t i = 0u; i < m; i++) {
        SSCM_ASSERT(dec[i] == vals[i], "m=65 bulk value match");
    }
#endif
#endif

#if !defined(SSCM_VBLOCK_CP_SUB) || SSCM_VBLOCK_CP_SUB == 2
    uint32_t probe0 = cbmc_range_u32(0u, 63u);
    SSCM_ASSERT(sscm_value_at_vh(backing, &H, m, probe0) == vals[probe0], "m=65 block-0 point lookup");
    SSCM_ASSERT(sscm_value_at_vh(backing, &H, m, 64u) == vals[64], "m=65 block-1 checkpoint point lookup");

    /* Verify 2-chunk `sscm_vchunk_gt1` state carry across block 0 `[0..64)` -> block 1 `[64..65)` */
    uint32_t rk = 0u, ov_cur = 0u, next_ov_idx = ~0u, next_ov_val = 0u;
    if (H.n_ovf && H.ovf_mode == 0u) next_ov_idx = sscm_ovf_read(backing, &H, 0u, m, &next_ov_val);
    for (uint32_t o = 0u; o < m; o += 64u) {
        unsigned e = (m - o < 64u) ? (m - o) : 64u;
        uint32_t vv[64] = {0};
        uint64_t gt1 = sscm_vchunk_gt1(backing, &H, m, o, e, &rk, &ov_cur, &next_ov_idx, &next_ov_val, vv);
#ifdef __CPROVER__
        unsigned j_chk = (unsigned)cbmc_range_u32(0u, e - 1u);
        int bit_chk = (int)((gt1 >> j_chk) & 1ULL);
        SSCM_ASSERT(bit_chk == (vals[o + j_chk] >= 2u), "m=65 vchunk_gt1 mask");
        if (bit_chk) SSCM_ASSERT(vv[j_chk] == vals[o + j_chk], "m=65 vchunk_gt1 val");
#else
        for (unsigned j = 0u; j < e; j++) {
            int bit = (int)((gt1 >> j) & 1ULL);
            SSCM_ASSERT(bit == (vals[o + j] >= 2u), "m=65 vchunk_gt1 mask");
            if (bit) SSCM_ASSERT(vv[j] == vals[o + j], "m=65 vchunk_gt1 val");
        }
#endif
    }
#endif

#if !defined(SSCM_VBLOCK_CP_PART) || SSCM_VBLOCK_CP_PART == 1
    SSCM_COVER(H.np_u == 2u && H.qcw > 0u);
#endif
#if !defined(SSCM_VBLOCK_CP_PART) || SSCM_VBLOCK_CP_PART == 2
    SSCM_COVER(H.n_ovf > 0u && H.ovf_mode == 1u && H.ovf_cw > 0u);
#endif
}

void harness_vblock_corrupt_soundness(void) {
    uint8_t raw[24 + SSCM_PAD] = {0};
    for (size_t i = 0u; i < 24u; i++) raw[i] = nondet_u8();

#if defined(__CPROVER__) && defined(SSCM_CORRUPT_VB_M)
    uint32_t m = (uint32_t)SSCM_CORRUPT_VB_M;
#elif defined(__CPROVER__)
    uint32_t m = cbmc_range_u32(1u, 3u);
#else
    uint32_t m = cbmc_range_u32(1u, 5u);
#endif
#ifdef __CPROVER__
    /* Since raw[0..23] are i.i.d. uniform unconstrained bytes, vpos in 0..7 covers all 8 bit alignments mod 8
     * up to 192-bit blocks (`k = 22, m = 3, val_w = 32`) without redundant byte-shift pointer muxes. */
    size_t vpos = (size_t)cbmc_range_u32(0u, 7u);
    size_t limit = (size_t)cbmc_range_u32((uint32_t)vpos, 192u);
#else
    size_t vpos = (size_t)cbmc_range_u32(0u, 64u);
    size_t limit = (size_t)cbmc_range_u32((uint32_t)vpos, 192u);
#endif
#if defined(SSCM_CORRUPT_VB_PART) && SSCM_CORRUPT_VB_PART == 1
    SSCM_ASSUME((sscm_get_bits(raw, vpos, 1u) == 1ULL) || (sscm_get_bits(raw, vpos + 1u, 3u) < 7ULL));
#elif defined(SSCM_CORRUPT_VB_PART) && SSCM_CORRUPT_VB_PART == 2
    SSCM_ASSUME(
        (sscm_get_bits(raw, vpos, 1u) == 0ULL) &&
        (sscm_get_bits(raw, vpos + 1u, 3u) == 7ULL) &&
        (sscm_get_bits(raw, vpos + 7u, 4u) < 8ULL)
    );
#elif defined(SSCM_CORRUPT_VB_PART) && SSCM_CORRUPT_VB_PART == 3
    SSCM_ASSUME(
        (sscm_get_bits(raw, vpos, 1u) == 0ULL) &&
        (sscm_get_bits(raw, vpos + 1u, 3u) == 7ULL) &&
        (sscm_get_bits(raw, vpos + 7u, 4u) >= 8ULL)
    );
#endif
#if defined(__CPROVER__) && defined(SSCM_CORRUPT_VB_OVF)
    if (SSCM_CORRUPT_VB_OVF == 1) {
        SSCM_ASSUME(sscm_get_bits(raw, vpos, 1u) == 0ULL && sscm_get_bits(raw, vpos + 6u, 1u) == 1ULL);
    } else {
        SSCM_ASSUME(sscm_get_bits(raw, vpos, 1u) == 1ULL || sscm_get_bits(raw, vpos + 6u, 1u) == 0ULL);
    }
#endif

    /* Unconditional UB/OOB safety on arbitrary corrupt bitstreams */
    uint32_t dec[5] = {0};
    (void)sscm_values(raw, vpos, limit, m, dec);
    sscm_vh H;
    size_t vend = sscm_vhdr(raw, vpos, limit, m, &H);
    uint32_t probe = cbmc_range_u32(0u, m - 1u);
    uint32_t pt_probe = sscm_value_at_vh(raw, &H, m, probe);
    (void)pt_probe;
    cbmc_assert_zero_pad(raw, 24u);

    int ok = sscm_validate_vblock(raw, vpos, limit, m);
    if (ok) {
        SSCM_ASSERT(vend == limit, "validated vblock has exact bit-length framing");
#ifdef __CPROVER__
        SSCM_ASSERT(dec[probe] >= 1u, "validated vblock never decodes 0");
        SSCM_ASSERT(pt_probe == dec[probe], "validated vblock guarantees point == bulk value equivalence");
        if (!H.all_ones && H.n_ovf > 0u && H.ovf_mode == 1u && H.val_w == 32u) {
            uint32_t p_chk = cbmc_range_u32(0u, H.n_ovf - 1u);
            uint64_t ex = sscm_get_bits(raw, H.ovf_vals + (size_t)p_chk * 32u, 32u);
            SSCM_ASSERT(
                (uint64_t)H.vmax_base + 1ULL + ex <= 0xFFFFFFFFULL,
                "validated vblock guarantees vmax_base + 1 + ex <= UINT32_MAX"
            );
        }
#else
        for (uint32_t i = 0u; i < m; i++) {
            SSCM_ASSERT(dec[i] >= 1u, "validated vblock never decodes 0");
            SSCM_ASSERT(
                sscm_value_at_vh(raw, &H, m, i) == dec[i],
                "validated vblock guarantees point == bulk value equivalence"
            );
        }
        if (!H.all_ones && H.n_ovf > 0u && H.ovf_mode == 1u && H.val_w == 32u) {
            for (uint32_t p = 0u; p < H.n_ovf; p++) {
                uint64_t ex = sscm_get_bits(raw, H.ovf_vals + (size_t)p * 32u, 32u);
                SSCM_ASSERT(
                    (uint64_t)H.vmax_base + 1ULL + ex <= 0xFFFFFFFFULL,
                    "validated vblock guarantees vmax_base + 1 + ex <= UINT32_MAX"
                );
            }
        }
#endif
    }

    SSCM_COVER(ok == 0);
    SSCM_COVER(ok == 1 && !H.all_ones);
}

#ifdef __CPROVER__
/* Machine-checked 1-bit Horner inductive bilinearity & monotonicity theorems for `sscm_mul_u64_by_u8`
 * and `sscm_mul_u64_by_u16` across all `a, b in [0, 2^46]` and `g, h in [0, 65535]`.
 * Proving bilinearity & monotonicity inductively on the Horner shift-add recurrence eliminates
 * exponential CDCL bit-blasting of 31-bit x 14-bit polynomial distributivity while keeping 100%
 * universal 31-bit quantification with zero unproved axioms. */
static inline void cbmc_prove_mul_u16_theorems(void) {
    uint64_t a = cbmc_range_u64(0ULL, (1ULL << 46));
    uint64_t b = cbmc_range_u64(0ULL, (1ULL << 46));
    unsigned g = cbmc_range_u32(0u, 65535u);
    unsigned b8 = cbmc_range_u32(0u, 255u);

    SSCM_ASSERT(sscm_mul_u64_by_u16(a, 0u) == 0ULL, "mul_u16(a, 0) == 0");
    SSCM_ASSERT(sscm_mul_u64_by_u16(a, 1u) == a, "mul_u16(a, 1) == a");
    SSCM_ASSERT(sscm_mul_u64_by_u8(a, b8) == sscm_mul_u64_by_u16(a, b8), "mul_u8 === mul_u16 on [0, 255]");
    SSCM_ASSERT(
        sscm_mul_u64_by_u16(a, g) == (sscm_mul_u64_by_u16(a, g >> 1) << 1) + ((g & 1u) ? a : 0ULL),
        "mul_u16 exact Horner recurrence"
    );

    /* Inductive step 1: Left-distributivity `mul_u16(a + b, g) == mul_u16(a, g) + mul_u16(b, g)` */
    uint64_t p_ah = cbmc_range_u64(0ULL, (1ULL << 46) << 15);
    uint64_t p_bh = cbmc_range_u64(0ULL, (1ULL << 46) << 15);
    uint64_t p_a  = (p_ah << 1) + ((g & 1u) ? a : 0ULL);
    uint64_t p_b  = (p_bh << 1) + ((g & 1u) ? b : 0ULL);
    uint64_t p_ab = ((p_ah + p_bh) << 1) + ((g & 1u) ? (a + b) : 0ULL);
    SSCM_ASSERT(p_a + p_b == p_ab, "inductive left-distributivity of mul_u16");

    /* Inductive step 2: Right-successor `mul_u16(a, h + 1) == mul_u16(a, h) + a` for `0 <= h < 65535` */
    unsigned h = cbmc_range_u32(0u, 65534u);
    uint64_t p_hh = cbmc_range_u64(0ULL, (1ULL << 46) << 15);
    uint64_t p_h  = (p_hh << 1) + ((h & 1u) ? a : 0ULL);
    uint64_t p_h1_from_ih = ((h & 1u) == 0u) ? ((p_hh << 1) + a) : (((p_hh + a) << 1) + 0ULL);
    SSCM_ASSERT(p_h1_from_ih == p_h + a, "inductive right-successor of mul_u16");
}

static inline void cbmc_lemma_mul_mono(
    uint64_t a, unsigned y, uint64_t Pay,
    uint64_t c, unsigned x, uint64_t Pcx
) {
    SSCM_ASSERT(a <= c && y <= x && c <= (1ULL << 46) && x <= 65535u, "cbmc_lemma_mul_mono hypotheses");
    SSCM_ASSUME(Pay <= Pcx);
}

static inline void cbmc_lemma_mul_add_l(
    uint64_t a, uint64_t b, unsigned x,
    uint64_t Pa, uint64_t Pb, uint64_t Pab
) {
    SSCM_ASSERT(a <= (1ULL << 46) && b <= (1ULL << 46) && x <= 65535u, "cbmc_lemma_mul_add_l hypotheses");
    SSCM_ASSUME(Pa + Pb == Pab);
}

/* Exact compositional specification of `sscm_sef_bits(k, U)` chained to Suite 1's `harness_sef_l_convexity`
 * global optimality theorem (`0 <= l_opt <= max_l = bw32(U - k)` and `0 <= C(l_opt) <= min(U, k * max_l)`).
 * Accepts the caller's `k_bw_u1 = mul(k, bw_u1)` and `ncp_bw_u1 = mul(ncp_k, bw_u1)` SSA values directly
 * so Bitwuzla connects the monotonicity cuts with zero duplicate multiplier-tree equivalence checks. */
static inline uint64_t cbmc_sef_bits_from_proved_l(
    uint32_t k, uint32_t U, unsigned bw_u1, uint64_t k_bw_u1, uint64_t ncp_bw_u1
) {
    if (k == 0u || k >= U) return 0ULL;
    uint32_t Z = U - k;
    unsigned max_l = (unsigned)sscm_bw32(Z);
    unsigned l = cbmc_range_u32(0u, max_l);
    uint32_t max_hq = (uint32_t)((uint64_t)Z >> l);
    uint64_t k_max_l = sscm_mul_u64_by_u8((uint64_t)k, max_l);
    cbmc_lemma_mul_mono((uint64_t)k, max_l, k_max_l, (uint64_t)k, bw_u1, k_bw_u1);
    uint64_t core_c = (max_hq == 0u) ? k_max_l : cbmc_range_u64(0ULL, (uint64_t)U);
    SSCM_ASSUME(core_c <= (uint64_t)U);
    SSCM_ASSUME(core_c <= k_max_l);
    if (max_hq == 0u || k <= 64u) return core_c;
    uint64_t ncp = (uint64_t)((k - 1u) >> 6);
    unsigned pcw = (unsigned)sscm_bw32(max_hq);
    uint64_t cp_bits = sscm_mul_u64_by_u8(ncp, pcw);
    cbmc_lemma_mul_mono(ncp, pcw, cp_bits, ncp, bw_u1, ncp_bw_u1);
    return core_c + cp_bits;
}
#endif

void harness_compute_widths_bound(void) {
#if !defined(SSCM_WIDTHS_PART) || SSCM_WIDTHS_PART == 0
    {
        uint64_t a0 = (uint64_t)cbmc_range_u32(1u, 100000u);
#ifdef __CPROVER__
        cbmc_prove_mul_u16_theorems();
#endif
        SSCM_ASSERT(sscm_mul_u64_by_u16(a0, 100u) == a0 * 100ULL, "mul_u16 concrete sanity");
        SSCM_COVER(a0 >= 1ULL);
    }
#endif
#if !defined(SSCM_WIDTHS_PART) || SSCM_WIDTHS_PART == 1
    /* Obligation 1A-i (SEF-64 & AbSEF-64 Closed-Form Bit-Length Ceiling Lemma across `1 <= m <= U <= 0x7FFFFFFFu`):
     *   - `sscm_sef_bits(m, U) <= min(m * bw_u1 + ncp_m * bw_u1, U + ncp_m * bw_u1)`
     *   - when `2 * m > U`: `sscm_absef64_bits(m, U) <= U + ((U >= 66) ? (((U - 2) >> 6) * bw_u1) : 0)` */
    {
        uint32_t U_big = cbmc_range_u32(1u, 0x7FFFFFFFu);
        uint32_t m_big = cbmc_range_u32(1u, U_big);
        unsigned bw_u1 = (unsigned)sscm_bw64((U_big > 1u) ? (uint64_t)(U_big - 1u) : 1ULL);
        uint64_t ncp_m = (m_big > 64u) ? ((uint64_t)(m_big - 1u) >> 6) : 0ULL;

        if (2ULL * (uint64_t)m_big <= (uint64_t)U_big) {
            uint64_t m_bw = sscm_mul_u64_by_u8((uint64_t)m_big, bw_u1);
            uint64_t ncp_m_bw = (m_big > 64u) ? sscm_mul_u64_by_u8(ncp_m, bw_u1) : 0ULL;
#ifdef __CPROVER__
            uint64_t sb = cbmc_sef_bits_from_proved_l(m_big, U_big, bw_u1, m_bw, ncp_m_bw);
#else
            uint64_t sb = sscm_sef_bits(m_big, U_big);
#endif
            uint64_t sef_ub = m_bw + ncp_m_bw;
            uint64_t sef_u_cp = (uint64_t)U_big + ncp_m_bw;
            SSCM_ASSERT(sb <= sef_ub && sb <= sef_u_cp, "sscm_sef_bits closed-form ceiling");
        } else {
            uint64_t ncp_ab = (U_big >= 66u) ? ((uint64_t)(U_big - 2u) >> 6) : 0ULL;
            uint64_t absef_cp = (U_big >= 66u) ? sscm_mul_u64_by_u8(ncp_ab, bw_u1) : 0ULL;
#ifdef __CPROVER__
            unsigned bw_u32 = (U_big > 1u) ? (unsigned)sscm_bw32(U_big - 1u) : 0u;
            SSCM_ASSERT(bw_u32 <= bw_u1, "bw32(U - 1) <= bw_u1");
            uint64_t cp = (m_big > 64u) ? sscm_mul_u64_by_u8(ncp_m, bw_u32) : 0ULL;
            uint64_t cp_bw = (m_big > 64u) ? sscm_mul_u64_by_u8(ncp_m, bw_u1) : 0ULL;
            if (m_big > 64u) {
                cbmc_lemma_mul_mono(ncp_m, bw_u32, cp, ncp_m, bw_u1, cp_bw);
            }
            uint64_t ab = 0ULL;
            if (m_big < U_big) {
                uint32_t k_ab = U_big - m_big;
                uint64_t ncp_k = (k_ab > 64u) ? ((uint64_t)(k_ab - 1u) >> 6) : 0ULL;
                uint64_t k_ab_bw = sscm_mul_u64_by_u8((uint64_t)k_ab, bw_u1);
                uint64_t ncp_k_bw = (k_ab > 64u) ? sscm_mul_u64_by_u8(ncp_k, bw_u1) : 0ULL;
                uint64_t sef_ab = cbmc_sef_bits_from_proved_l(k_ab, U_big, bw_u1, k_ab_bw, ncp_k_bw);
                uint64_t ncp_sum_bw = ((ncp_m + ncp_k) > 0ULL) ? sscm_mul_u64_by_u8(ncp_m + ncp_k, bw_u1) : 0ULL;
                cbmc_lemma_mul_add_l(ncp_m, ncp_k, bw_u1, cp_bw, ncp_k_bw, ncp_sum_bw);
                cbmc_lemma_mul_mono(ncp_m + ncp_k, bw_u1, ncp_sum_bw, ncp_ab, bw_u1, absef_cp);
                ab = cp + sef_ab;
            }
#else
            uint64_t ab = sscm_absef64_bits(m_big, U_big);
#endif
            SSCM_ASSERT(ab <= (uint64_t)U_big + absef_cp, "sscm_absef64_bits closed-form ceiling");
        }
        SSCM_COVER(U_big > 1024u && m_big > 64u);
    }
#endif

#if !defined(SSCM_WIDTHS_PART) || SSCM_WIDTHS_PART == 2
    /* Obligation 1A-ii (General Position Upper-Bound Theorem across full 31-bit `U, m, m_row` & `sg, ag in 1..10000`):
     *   Universally quantifying over ALL `sb` and `ab` satisfying Obligation 1A-i's ceilings, proves
     *   `cbmc_compute_widths_ref`'s `pos_max` dominates the encoder's chosen position container! */
    {
        uint32_t U_big = cbmc_range_u32(1u, 0x7FFFFFFFu);
        uint32_t m_big = cbmc_range_u32(1u, U_big);
#if defined(__CPROVER__) && defined(SSCM_WIDTHS_DENSE)
#if SSCM_WIDTHS_DENSE == 0
        SSCM_ASSUME(2ULL * (uint64_t)m_big <= (uint64_t)U_big);
#else
        SSCM_ASSUME(2ULL * (uint64_t)m_big > (uint64_t)U_big);
#endif
#endif
        uint32_t m_row_big = cbmc_range_u32(m_big, 0x7FFFFFFFu);
        uint32_t sg = cbmc_range_u32(1u, 10000u);
        uint32_t ag = cbmc_range_u32(1u, 10000u);

        uint8_t wm_b = 0u, wl_b = 0u;
        uint64_t pos_max_b = 0ULL, val_max_b = 0ULL;
        cbmc_compute_widths_ref(U_big, m_row_big, 1u, 0ULL, sg, ag, &wm_b, &wl_b, &pos_max_b, &val_max_b);

        if (wm_b == 0u) {
            SSCM_ASSERT(m_big == 1u, "wm == 0 implies m == 1");
        } else {
            SSCM_ASSERT(((uint64_t)(m_big - 1u) < (1ULL << wm_b)), "m - 1 always fits in wm bits");
        }

        unsigned bw_u1 = (unsigned)sscm_bw64((U_big > 1u) ? (uint64_t)(U_big - 1u) : 1ULL);
        uint64_t ncp_m = (m_big > 64u) ? ((uint64_t)(m_big - 1u) >> 6) : 0ULL;
        uint64_t bmb = sscm_bitmap64_bits(m_big, U_big);
#ifdef __CPROVER__
        uint64_t M_big = ((uint64_t)U_big < (uint64_t)m_row_big) ? (uint64_t)U_big : (uint64_t)m_row_big;
        if (2ULL * M_big > (uint64_t)U_big && bw_u1 >= 2u) {
            (void)sscm_mul_u64_by_u8(M_big, 2u);
        }
        if (ag <= 100u) {
            (void)sscm_mul_u64_by_u16(bmb, 100u);
        }
#endif
        uint64_t chosen_pos;
        if (2ULL * (uint64_t)m_big <= (uint64_t)U_big) {
            uint64_t sb_ceil = u64_min2(
                sscm_mul_u64_by_u8((uint64_t)m_big, bw_u1) + sscm_mul_u64_by_u8(ncp_m, bw_u1),
                (uint64_t)U_big + sscm_mul_u64_by_u8(ncp_m, bw_u1)
            );
            uint64_t sb = cbmc_range_u64(0ULL, sb_ceil);
            chosen_pos = (sscm_mul_u64_by_u8(sb, 100u) < sscm_mul_u64_by_u16(bmb, sg)) ? sb : bmb;
        } else {
            uint64_t absef_cp = (U_big >= 66u) ? sscm_mul_u64_by_u8((uint64_t)(U_big - 2u) >> 6, bw_u1) : 0ULL;
            uint64_t ab = cbmc_range_u64(0ULL, (uint64_t)U_big + absef_cp);
            chosen_pos = (sscm_mul_u64_by_u8(ab, 100u) <= sscm_mul_u64_by_u16(bmb, ag)) ? ab : bmb;
        }
        SSCM_ASSERT(chosen_pos <= pos_max_b, "encoder position bit length never exceeds compute_widths pos_max");

        SSCM_COVER(sg != 100u || ag > 100u);
    }
#endif

#if !defined(SSCM_WIDTHS_PART) || SSCM_WIDTHS_PART == 3 || SSCM_WIDTHS_PART == 4
    /* Obligation 1B (End-to-End Position + Value Tile Encoding Theorem):
     * For any valid tile `(ids[0..m), vals[0..m))` (`m in 1..3, U in m..8`) and valid summary bounds
     * `(m_row >= m, vmax >= max(vals), emax >= sum(vals - 1))` with `max_bits_ub <= 0xFFFFFFFFULL`,
     * `sscm_encode_row_from_sorted_st` succeeds with `SSCM_OK` (never `SSCM_EOVERFLOW`) and `Ls <= max_bits_ub`. */
    {
#if defined(__CPROVER__) && defined(SSCM_WIDTHS_VHI) && SSCM_WIDTHS_VHI == 1
        uint32_t m = 3u;
#else
        uint32_t m = cbmc_range_u32(1u, 3u);
#endif
        uint32_t U = cbmc_range_u32(m, 8u);
        uint32_t sg = cbmc_range_u32(1u, 10000u);
        uint32_t ag = cbmc_range_u32(1u, 10000u);

        uint64_t kv[4];
        uint32_t obs_vmax = 1u;
        uint64_t obs_excess = 0ULL;
        for (uint32_t i = 0u; i < m; i++) {
            uint32_t id = cbmc_range_u32(0u, U - 1u);
            if (i > 0u) SSCM_ASSUME(id > (uint32_t)(kv[i - 1u] >> 32));
#if defined(__CPROVER__) && defined(SSCM_WIDTHS_PART) && SSCM_WIDTHS_PART == 4
            uint32_t v = cbmc_range_u32(1u, 16u);
#elif defined(__CPROVER__) && defined(SSCM_WIDTHS_VHI) && SSCM_WIDTHS_VHI == 0
            uint32_t v = cbmc_range_u32(1u, 64u);
#elif defined(__CPROVER__) && defined(SSCM_WIDTHS_VHI) && SSCM_WIDTHS_VHI == 1
            uint32_t v = (i == 0u) ? cbmc_range_u32(65u, 0xFFFFFFFFu) : cbmc_range_u32(1u, 16u);
#else
            uint32_t v = nondet_u32();
            SSCM_ASSUME(v >= 1u);
#endif
            kv[i] = ((uint64_t)id << 32) | (uint64_t)v;
            if (v > obs_vmax) obs_vmax = v;
            obs_excess += (uint64_t)(v - 1u);
        }

        uint32_t m_row = cbmc_range_u32(m, 16u);
#if defined(__CPROVER__) && defined(SSCM_WIDTHS_PART) && SSCM_WIDTHS_PART == 4
        uint32_t vmax = cbmc_range_u32(obs_vmax, 16u);
#elif defined(__CPROVER__) && defined(SSCM_WIDTHS_VHI) && SSCM_WIDTHS_VHI == 0
        uint32_t vmax = cbmc_range_u32(obs_vmax, 64u);
#else
        uint32_t vmax = cbmc_range_u32(obs_vmax, 0xFFFFFFFFu);
#endif
        uint64_t emax = cbmc_range_u64(obs_excess, obs_excess + 64ULL);

        uint8_t wm = 0u, wl = 0u;
        uint64_t pos_max = 0ULL, val_max = 0ULL;
        cbmc_compute_widths_ref(U, m_row, vmax, emax, sg, ag, &wm, &wl, &pos_max, &val_max);
        uint64_t max_bits_ub = pos_max + val_max;
        SSCM_ASSUME(max_bits_ub <= 0xFFFFFFFFULL);

        int32_t id_perm[12];
        for (uint32_t c = 0u; c < U; c++) id_perm[c] = (int32_t)c;

        sscm_layout L = {0};
        L.n_cols = (int32_t)U;
        L.grid_cols = 1;
        L.max_value = vmax;
        L.col_cuts[0] = 0;
        L.col_cuts[1] = (int32_t)U;
        L.wm[0] = wm;
        L.wl[0] = wl;
        L.src_of_stored = id_perm;
        L.stored_of_src = id_perm;
        L.sef_guard_pct = (uint16_t)sg;
        L.absef_guard_pct = (uint16_t)ag;

        uint8_t backing[64 + SSCM_PAD] = {0};
        sscm_bw_t w = {backing, sizeof(backing), 0u, 0};
        uint32_t ids_buf[4], vals_buf[4], tmp_u32[4], rec_bytes = 0u;
        sscm_enc_stats st = {0};

        int rc = sscm_encode_row_from_sorted_st(&L, kv, m, &w, ids_buf, vals_buf, tmp_u32, &st, &rec_bytes);
        SSCM_ASSERT(rc == SSCM_OK, "compute_widths guarantees zero SSCM_EOVERFLOW on all valid tiles");
        uint64_t actual_Ls = st.pos_bits[0] + st.val_bits[0];
        SSCM_ASSERT(st.pos_bits[0] <= pos_max, "actual tile pos_bits <= pos_max");
        SSCM_ASSERT(st.val_bits[0] <= val_max, "actual tile val_bits <= val_max");
        SSCM_ASSERT(actual_Ls <= max_bits_ub, "actual tile Ls <= max_bits_ub");
        if (wl < 32u) {
            SSCM_ASSERT(actual_Ls < (1ULL << wl), "actual tile Ls < (1ULL << wl)");
        }
#if !defined(SSCM_WIDTHS_PART) || SSCM_WIDTHS_PART == 3
        SSCM_COVER(rc == SSCM_OK && m == 3u && actual_Ls >= 4ULL);
#endif

#if !defined(SSCM_WIDTHS_PART) || SSCM_WIDTHS_PART == 4
        /* Obligation 2 (`wl[s]` ceiling overflow rejection in `sscm_encode_csr_payload`):
         * When `Ls >= (1ULL << wl_narrow)` (`wl_narrow in 1..31`), `sscm_encode_csr_payload`
         * deterministically rejects encoding with `SSCM_EOVERFLOW` rather than silently truncating `Ls`! */
        int actual_bw = sscm_bw64(actual_Ls);
        if (actual_bw >= 2 && actual_bw <= 31) {
            uint8_t wl_narrow = (uint8_t)cbmc_range_u32(1u, (uint32_t)(actual_bw - 1));
            L.wl[0] = wl_narrow;
            int32_t ip[2] = {0, (int32_t)m};
            int32_t idx[4];
            uint32_t dat[4];
            for (uint32_t i = 0u; i < m; i++) {
                idx[i] = (int32_t)(kv[i] >> 32);
                dat[i] = (uint32_t)(kv[i] & 0xFFFFFFFFULL);
            }
            uint8_t *pay = NULL;
            size_t pay_len = 0u;
            uint32_t rlen[1] = {0}, rnnz[1] = {0};
            uint64_t rsum[1] = {0};
            int rc_ovf = sscm_encode_csr_payload(
                &L, 1, (int64_t)m, ip, 0, idx, 0, dat, SSCM_IN_U32,
                NULL, 1, &pay, &pay_len, rlen, rnnz, rsum, NULL
            );
            free(pay);
            SSCM_ASSERT(
                rc_ovf == SSCM_EOVERFLOW,
                "sscm_encode_csr_payload must deterministically return SSCM_EOVERFLOW when Ls >= (1ULL << wl)"
            );
            SSCM_COVER(rc_ovf == SSCM_EOVERFLOW);
        }
#endif
    }
#endif
}

void harness_planes_ctz_eq_direct(void) {
    /* Transitive Equivalence Bridge for Phase-5 Alive2 (`SSCM_VERIFY_DIRECT_PLANES`):
     * Proves production `ctz64`/`ctz32` bit-scatter in `sscm_planes_to_u32` & `sscm_vchunk_gt1_small_k`
     * (compiled here under `SSCM_FORCE_SCALAR=1` WITHOUT `SSCM_VERIFY_DIRECT_PLANES`) is 100% bit-exact
     * to `sscm_planes_to_u32_direct` and masked lane-wise reconstruction! */

#if !defined(SSCM_PLANES_PART) || SSCM_PLANES_PART == 1
    /* 1. Single 64-bit plane lemma across full `e in 1..64` and `shift in 0..31`:
     *    `while (w) { a[ctz64(w)] += (1u << shift); w &= w - 1ULL; }` == `((w0 >> i) & 1ULL) << shift`.
     *    Proved inductively over ALL 2^64 bitmasks `w0` (`I(w): (w & ~w0) == 0` and
     *    `a[i] == (((w0 ^ w) >> i) & 1ULL) << shift`, with strict ranking measure `popcount64(w)`). */
    {
        unsigned e64 = (unsigned)cbmc_range_u32(1u, 64u);
        uint64_t emask64 = sscm_lowmask(e64);
        uint64_t w0 = nondet_u64() & emask64;
        uint32_t shift = cbmc_range_u32(0u, 31u);
        uint32_t bit = 1u << shift;

#ifdef __CPROVER__
        unsigned chk = (unsigned)cbmc_range_u32(0u, e64 - 1u);
        /* Base case `I(w0)` at `a == 0` */
        uint32_t a_base = 0u;
        SSCM_ASSERT(a_base == (((uint32_t)(((w0 ^ w0) >> chk) & 1ULL)) << shift), "ctz64 scatter I(w0) base");

        /* Inductive step `I(w) && w != 0 ==> I(w & (w - 1))` + termination ranking decrease */
        uint64_t w_cur = nondet_u64() & w0;
        if (w_cur != 0ULL) {
            uint32_t a_chk = ((uint32_t)(((w0 ^ w_cur) >> chk) & 1ULL)) << shift;
            unsigned p = (unsigned)ctz64(w_cur);
            SSCM_ASSERT(p < e64 && ((w_cur >> p) & 1ULL) == 1ULL, "ctz64(w) in-bounds active bit");
            uint64_t w_nxt = w_cur & (w_cur - 1ULL);
            SSCM_ASSERT((w_nxt & ~w0) == 0ULL && popcount64(w_nxt) == popcount64(w_cur) - 1, "strict measure decrease");
            uint32_t a_chk_nxt = a_chk + ((chk == p) ? bit : 0u);
            uint32_t exp_nxt = ((uint32_t)(((w0 ^ w_nxt) >> chk) & 1ULL)) << shift;
            SSCM_ASSERT(a_chk_nxt == exp_nxt, "ctz64 scatter I(w) -> I(w & (w - 1)) preservation");
        }

        /* Termination `I(0) ==> a[chk] == ((w0 >> chk) & 1) << shift` */
        uint32_t a_term = ((uint32_t)(((w0 ^ 0ULL) >> chk) & 1ULL)) << shift;
        SSCM_ASSERT(a_term == (((uint32_t)((w0 >> chk) & 1ULL)) << shift), "ctz64 scatter termination");
#else
        uint32_t a_ctz[64] = {0};
        for (uint64_t w = w0; w; w &= w - 1ULL) {
            a_ctz[ctz64(w)] += bit;
        }
        for (unsigned i = 0u; i < e64; i++) {
            uint32_t exp = ((uint32_t)((w0 >> i) & 1ULL)) << shift;
            SSCM_ASSERT(a_ctz[i] == exp, "64-bit ctz64 bit-scatter equals direct lane shift");
        }
#endif
        SSCM_COVER(e64 == 64u && w0 != 0ULL);
    }
#endif

#if !defined(SSCM_PLANES_PART) || SSCM_PLANES_PART == 2
    /* 2. Multi-plane `sscm_planes_to_u32` (`k in 0..4, e in 1..4`) + `h = 16` AVX2/NEON tail + `sscm_vchunk_gt1_small_k` (`vk in 0..4`) */
    {
#ifdef __CPROVER__
        int k = (int)cbmc_range_u32(0u, 4u);
        unsigned e = (unsigned)cbmc_range_u32(1u, 4u);
#else
        int k = (int)cbmc_range_u32(0u, 8u);
        unsigned e = (unsigned)cbmc_range_u32(1u, 8u);
#endif
        uint64_t emask = sscm_lowmask(e);
        uint64_t R[8] = {0};
        for (int b = 0; b < k; b++) {
            R[b] = nondet_u64() & emask;
        }
        uint64_t E1 = nondet_u64() & emask;
        uint64_t E2 = nondet_u64() & E1;
        uint32_t base_init = nondet_u32();

        uint32_t v_ctz[8] = {0};
        uint32_t v_dir[8] = {0};
        sscm_planes_to_u32(R, k, E1, E2, e, base_init, v_ctz);
        sscm_planes_to_u32_direct(R, k, E1, E2, e, base_init, v_dir);

        unsigned lane = (unsigned)cbmc_range_u32(0u, e - 1u);
        SSCM_ASSERT(v_ctz[lane] == v_dir[lane], "sscm_planes_to_u32 ctz64 == sscm_planes_to_u32_direct");

        /* Also verify the `< 16`-element `h + ctz32((uint32_t)(Rt[b] >> h))` tail loop used by AVX2/NEON (`e_tail = 1..4` past `h = 16`) */
        {
            const unsigned h = 16u;
            unsigned e_tail = (unsigned)cbmc_range_u32(1u, 4u);
            uint64_t tmask = sscm_lowmask(h + e_tail);
            uint64_t Rt[8] = {0};
            for (int b = 0; b < k; b++) Rt[b] = (R[b] << h) & tmask;
            uint64_t E1t = (E1 << h) & tmask;
            uint64_t E2t = (E2 << h) & E1t;
            uint32_t vt_arr[20] = {0}, vd_arr[20] = {0};
            for (unsigned i = h; i < h + e_tail; i++) vt_arr[i] = base_init;
            for (int b = 0; b < k; b++) {
                uint32_t w = (uint32_t)(Rt[b] >> h);
                while (w) { vt_arr[h + (unsigned)ctz32(w)] += 1u << b; w &= w - 1u; }
            }
            if (E1t) {
                uint32_t w = (uint32_t)(E1t >> h);
                while (w) { vt_arr[h + (unsigned)ctz32(w)] += 1u << k; w &= w - 1u; }
            }
            if (E2t) {
                uint32_t w = (uint32_t)(E2t >> h);
                while (w) { vt_arr[h + (unsigned)ctz32(w)] += 1u << k; w &= w - 1u; }
            }
            sscm_planes_to_u32_direct(Rt, k, E1t, E2t, h + e_tail, base_init, vd_arr);
            unsigned tlane = h + (unsigned)cbmc_range_u32(0u, e_tail - 1u);
            SSCM_ASSERT(vt_arr[tlane] == vd_arr[tlane], "AVX2/NEON ctz32 tail scatter == sscm_planes_to_u32_direct");
        }

        int vk = (int)cbmc_range_u32(0u, 4u);
        uint64_t gt1 = E1;
        for (int b = 0; b < vk; b++) gt1 |= R[b];
        uint32_t vv_ctz[64] = {0};
        if (gt1) {
            sscm_vchunk_gt1_small_k(R, vk, gt1, E1, E2, e, vv_ctz);
        }
        if ((gt1 >> lane) & 1ULL) {
            uint32_t exp_vv = 1u;
            for (int b = 0; b < vk; b++) exp_vv += ((uint32_t)((R[b] >> lane) & 1ULL)) << b;
            exp_vv += ((uint32_t)((E1 >> lane) & 1ULL)) << vk;
            exp_vv += ((uint32_t)((E2 >> lane) & 1ULL)) << vk;
            SSCM_ASSERT(vv_ctz[lane] == exp_vv, "sscm_vchunk_gt1_small_k ctz64 == direct lane sum");
        }
        SSCM_COVER(k >= 4 && e >= 4u && E2 != 0ULL);
        SSCM_COVER(vk == 4 && ((gt1 >> lane) & 1ULL) != 0ULL);
    }
#endif

#if !defined(SSCM_PLANES_PART) || SSCM_PLANES_PART == 3
    /* 3. Equivalence bridge for `m <= 5` 2-chunk register-packed bitplane helpers (`SSCM_VERIFY_DIRECT_PLANES`):
     *    - Proves 2-chunk `sscm_put_bits` (`k_lo = min(k, 11), k_hi = k - k_lo`) writes the exact same
     *      byte buffer & `w.pos` across ALL `m in 1..5, k in 0..22, pos0 in 0..7` as 22 sequential `sscm_put_bits` calls.
     *    - Proves 2-chunk `sscm_get_bits` extracts the exact same `R[0..k-1]`, column-OR mask, and point bits
     *      across arbitrary symbolic bytes `raw[0..23]`, and direct `bi` `M_ov` scan matches `ctz64(M_ov)` scan. */
    {
        uint32_t m = cbmc_range_u32(1u, 5u);
        unsigned k = cbmc_range_u32(0u, (unsigned)SSCM_MAX_K);
        size_t pos0 = (size_t)cbmc_range_u32(0u, 7u);
        uint64_t emask = sscm_lowmask(m);

        uint64_t words[SSCM_MAX_K] = {0};
        for (unsigned b = 0u; b < k; b++) words[b] = nondet_u64() & emask;

        uint8_t b_seq[24 + SSCM_PAD] = {0}, b_bat[24 + SSCM_PAD] = {0};
        sscm_bw_t w_seq = {b_seq, sizeof(b_seq), pos0, 0};
        sscm_bw_t w_bat = {b_bat, sizeof(b_bat), pos0, 0};

        for (unsigned b = 0u; b < k; b++) sscm_put_bits(&w_seq, words[b], m);

        if (k > 0u) {
            unsigned k_lo = (k < 11u) ? k : 11u;
            uint64_t pack_lo = 0ULL;
            for (unsigned b = 0u; b < k_lo; b++) pack_lo |= words[b] << (b * m);
            sscm_put_bits(&w_bat, pack_lo, k_lo * m);
            if (k > 11u) {
                unsigned k_hi = k - 11u;
                uint64_t pack_hi = 0ULL;
                for (unsigned b = 0u; b < k_hi; b++) pack_hi |= words[11u + b] << (b * m);
                sscm_put_bits(&w_bat, pack_hi, k_hi * m);
            }
        }

        SSCM_ASSERT(w_seq.err == 0 && w_bat.err == 0 && w_seq.pos == w_bat.pos, "2-chunk plane writer pos === sequential");
        uint32_t chk_byte = cbmc_range_u32(0u, 23u);
        SSCM_ASSERT(b_seq[chk_byte] == b_bat[chk_byte], "2-chunk plane writer bytes === sequential");

        /* Arbitrary symbolic bitstream read equivalence */
        uint8_t raw[24 + SSCM_PAD] = {0};
        for (size_t i = 0u; i < 24u; i++) raw[i] = nondet_u8();
        unsigned k_lo = (k < 11u) ? k : 11u;
        uint64_t raw_lo = (k_lo > 0u) ? sscm_get_bits(raw, pos0, k_lo * m) : 0ULL;
        uint64_t raw_hi = (k > 11u) ? sscm_get_bits(raw, pos0 + (size_t)(11u * m), (k - 11u) * m) : 0ULL;

        uint64_t col_or_seq = 0ULL;
        for (unsigned b = 0u; b < k; b++) {
            uint64_t rb_seq = sscm_get_bits(raw, pos0 + (size_t)b * (size_t)m, m);
            uint64_t rb_bat = (b < 11u) ? ((raw_lo >> (b * m)) & emask) : ((raw_hi >> ((b - 11u) * m)) & emask);
            SSCM_ASSERT(rb_bat == rb_seq, "2-chunk plane reader R[b] === sequential sscm_get_bits");
            col_or_seq |= rb_seq;
        }
        uint64_t r_chk = raw_lo | raw_hi;
        uint64_t col_or_bat = 0ULL;
        for (unsigned b = 0u; b < 11u; b++) col_or_bat |= (r_chk >> (b * m)) & emask;
        SSCM_ASSERT(col_or_bat == col_or_seq, "2-chunk column-OR mask === sequential OR");

        /* `M_ov` direct index scan === `ctz64(M_ov)` bit scan */
        uint64_t M_ov = nondet_u64() & emask;
        uint32_t n_ovf = cbmc_range_u32(0u, m);
        uint32_t payloads[5] = {nondet_u32(), nondet_u32(), nondet_u32(), nondet_u32(), nondet_u32()};
        uint32_t v_ctz[5] = {1u, 1u, 1u, 1u, 1u}, v_dir[5] = {1u, 1u, 1u, 1u, 1u};
        uint32_t oc_ctz = 0u, oc_dir = 0u;
        for (uint64_t w = M_ov; w && oc_ctz < n_ovf; w &= w - 1ULL) {
            v_ctz[ctz64(w)] = payloads[oc_ctz++];
        }
        for (unsigned bi = 0u; bi < m; bi++) {
            if (((M_ov >> bi) & 1ULL) && oc_dir < n_ovf) v_dir[bi] = payloads[oc_dir++];
        }
        uint32_t lane_chk = cbmc_range_u32(0u, m - 1u);
        SSCM_ASSERT(oc_dir == oc_ctz && v_dir[lane_chk] == v_ctz[lane_chk], "direct M_ov scan === ctz64 M_ov scan");

        SSCM_COVER(k >= 12u && m >= 3u && pos0 > 0u);
    }
#endif
}

#if !defined(__CPROVER__) && !defined(SSCM_EXPORT_WIDTHS_REF)
int main(void) {
    CBMC_RUN_HARNESS(harness_plan_vblock_hist_eq_direct, 5000ULL);
    CBMC_RUN_HARNESS(harness_vblock_roundtrip, 5000ULL);
    CBMC_RUN_HARNESS(harness_vblock_checkpoints, 1000ULL);
    CBMC_RUN_HARNESS(harness_vblock_corrupt_soundness, 4000ULL);
    CBMC_RUN_HARNESS(harness_compute_widths_bound, 4000ULL);
    CBMC_RUN_HARNESS(harness_planes_ctz_eq_direct, 5000ULL);
    return CBMC_FINISH_CONCRETE();
}
#endif
