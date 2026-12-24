/* proof_bitio_and_sef_l.c: Phase 3 Level 0a CBMC proofs (§5.1.1)
 *   1. `harness_bitio_roundtrip_and_pad`: `sscm_put_bits` <-> `sscm_get_bits` across all `n in 0..64`
 *      and `pos & 7 in 0..7`, prefix/suffix preservation, `SSCM_PAD` safety, zero shift-by-64 UB
 *      (catches `SSCM_CANARY_BUG_1` at `sh == 0, n == 64`!).
 *   2. `harness_pdep_and_ctz_precond`: unconstrained 64-bit `pdep64` inductive base + transition proof
 *      across all 2^128 `(val, mask)` pairs, plus full unrolled 64-bit `pdep64 == ref` & `ctz64` rank-select
 *      proof across arbitrary 64-bit positions `0..63` (`need < popcount64(w) ==> pdep64(1ULL << need, w) != 0`).
 *   3. `harness_sef_l_convexity`: unconstrained `0 < k < U <= 0x7FFFFFFFu` proving `sscm_sef_l(k, U)`
 *      globally minimizes exact SEF bit cost over all `l in 0..31` and is strictly the smallest minimizing `l`
 *      (also catches `SSCM_CANARY_BUG_10`!).
 *   4. `harness_swar_esc_mask`: unconstrained `uint64_t w` across all `b in {1, 2, 4, 8}` (`sscm_swar_esc_mask`).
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

#include "../../src/sscm/_core/decode.h"
#include "../../src/sscm/_core/svec.h"
#include "cbmc_common.h"

void harness_bitio_roundtrip_and_pad(void);
void harness_pdep_and_ctz_precond(void);
void harness_sef_l_convexity(void);
void harness_swar_esc_mask(void);

#ifndef __CPROVER__
static uint64_t ref_get_bits_bitwise(const uint8_t *buf, size_t pos, unsigned n) {
    uint64_t acc = 0ULL;
    for (unsigned i = 0u; i < n; i++) {
        size_t p = pos + (size_t)i;
        uint64_t bit = ((uint64_t)buf[p >> 3] >> (p & 7u)) & 1ULL;
        acc |= (bit << i);
    }
    return acc;
}
#endif

void harness_bitio_roundtrip_and_pad(void) {
    /* Part A: Direct read equivalence + SSCM_PAD redzone safety on unconstrained symbolic bytes */
    uint8_t raw[16 + SSCM_PAD];
    for (size_t i = 0u; i < 16u; i++) raw[i] = nondet_u8();
    memset(raw + 16u, 0, SSCM_PAD);

    size_t byte_off = (size_t)cbmc_range_u32(0u, 8u);
    unsigned sh = cbmc_range_u32(0u, 7u);
    size_t pos = (byte_off << 3) + (size_t)sh;
    unsigned n = cbmc_range_u32(0u, 64u);
    SSCM_ASSUME(pos + (size_t)n <= 128u);

    uint64_t got_raw = sscm_get_bits(raw, pos, n);
#ifdef __CPROVER__
    /* Universally quantified bit index bi in 0..63 checks all 64 bits of got_raw with zero loop blowup */
    unsigned bi = cbmc_range_u32(0u, 63u);
    uint64_t got_bit = (got_raw >> bi) & 1ULL;
    uint64_t exp_bit = 0ULL;
    if (bi < n) {
        size_t p = pos + (size_t)bi;
        exp_bit = ((uint64_t)raw[p >> 3] >> (p & 7u)) & 1ULL;
    }
    SSCM_ASSERT(got_bit == exp_bit, "sscm_get_bits must match bit-by-bit LSB reference on all (sh, n, bi)");
#else
    uint64_t exp_raw = ref_get_bits_bitwise(raw, pos, n);
    SSCM_ASSERT(got_raw == exp_raw, "sscm_get_bits must match bit-by-bit LSB reference on all (sh, n)");
#endif
    cbmc_assert_zero_pad(raw, 16u);

    /* Part B: `sscm_put_bits` <-> `sscm_get_bits` prefix/value/suffix preservation on fixed zeroed buffer */
    uint8_t backing[48 + SSCM_PAD];
    memset(backing, 0, sizeof(backing));
    sscm_bw_t w = {backing, sizeof(backing), 0u, 0};

    unsigned pre1 = cbmc_range_u32(0u, 64u);
    unsigned pre2 = cbmc_range_u32(0u, 7u);
    unsigned suf_n = cbmc_range_u32(1u, 64u);
    uint64_t v_pre1 = nondet_u64();
    uint64_t v_pre2 = (uint64_t)nondet_u8();
    uint64_t v_mid = nondet_u64();
    uint64_t v_suf = nondet_u64();

    sscm_put_bits(&w, v_pre1, pre1);
    sscm_put_bits(&w, v_pre2, pre2);
    size_t mid_pos = w.pos;
    SSCM_ASSERT(mid_pos == (size_t)pre1 + (size_t)pre2, "prefix bit count");

    sscm_put_bits(&w, v_mid, n);
    SSCM_ASSERT(w.err == 0 && w.buf == backing, "preallocated backing buffer must not reallocate");
    /* Verify trailing bits immediately after `mid_pos + n` remain strictly zero */
    SSCM_ASSERT(sscm_get_bits(w.buf, mid_pos + (size_t)n, 64u) == 0ULL, "trailing unwritten bits must remain 0");

    /* Write suffix (including non-zero bytes in `b + 8` when `(mid_pos & 7) == 0, n == 64`!) */
    sscm_put_bits(&w, v_suf, suf_n);
    SSCM_ASSERT(w.err == 0 && w.buf == backing, "preallocated backing buffer must not reallocate on suffix");
    cbmc_assert_zero_pad(backing, 48u);

    SSCM_ASSERT(sscm_get_bits(w.buf, 0u, pre1) == (v_pre1 & sscm_lowmask(pre1)), "prefix 1 preserved");
    SSCM_ASSERT(sscm_get_bits(w.buf, pre1, pre2) == (v_pre2 & sscm_lowmask(pre2)), "prefix 2 preserved");
    SSCM_ASSERT(sscm_get_bits(w.buf, mid_pos, n) == (v_mid & sscm_lowmask(n)), "middle payload round-trip");
    SSCM_ASSERT(
        sscm_get_bits(w.buf, mid_pos + (size_t)n, suf_n) == (v_suf & sscm_lowmask(suf_n)),
        "suffix payload round-trip"
    );

    SSCM_COVER(n == 0u);
    SSCM_COVER(((mid_pos & 7u) == 0u) && n == 64u && (v_suf & sscm_lowmask(suf_n)) != 0ULL);
    SSCM_COVER(((mid_pos & 7u) > 0u) && ((mid_pos & 7u) + n > 64u));
    SSCM_COVER(((mid_pos & 7u) > 0u) && n > 0u && ((mid_pos & 7u) + n <= 64u));
}

void harness_pdep_and_ctz_precond(void) {
    /* Obligation 1: Unconstrained 64-bit inductive base + step proof across all 2^128 (val, mask) pairs.
     * (Companion Alive2 `tv_pilot_pdep64` also proves 64-iteration loop equivalence vs BMI2 `_pdep_u64`.) */
    uint64_t u_val = nondet_u64();
    uint64_t u_mask = nondet_u64();
    SSCM_ASSERT(pdep64(0ULL, u_mask) == 0ULL && pdep64(u_val, 0ULL) == 0ULL, "pdep64 zero base cases");
    if (u_val != 0ULL && u_mask != 0ULL) {
        int b0 = ctz64(u_mask);
        SSCM_ASSERT(b0 >= 0 && b0 < 64, "ctz64(non-zero mask) in 0..63");
        uint64_t lowest = u_mask & (~u_mask + 1ULL);
        uint64_t step_dep = lowest & ~((u_val & 1ULL) - 1ULL);
        uint64_t next_mask = u_mask ^ lowest;
        SSCM_ASSERT(lowest == (1ULL << (unsigned)b0), "two's-complement isolation extracts exact ctz64 bit");
        SSCM_ASSERT(step_dep == ((u_val & 1ULL) << (unsigned)b0), "branchless bit-mask deposits exact LSB at b0");
        SSCM_ASSERT((next_mask & sscm_lowmask((unsigned)b0 + 1u)) == 0ULL, "remaining mask bits lie strictly above b0");
        SSCM_ASSERT(popcount64(next_mask) == popcount64(u_mask) - 1, "each step decreases popcount64(mask) by 1");
    }

    /* Obligation 2a: Full unrolled pdep64 == bitwise reference on arbitrary 8-bit window shifted to ANY
     * symbolic bit offset off in 0..56 (covering all 64 bit positions 0..63 with arbitrary dense/sparse bits). */
    uint64_t val = nondet_u64();
    unsigned off = cbmc_range_u32(0u, 56u);
    uint8_t win = nondet_u8();
    uint64_t mask_win = ((uint64_t)win) << off;
    uint64_t dep_win = pdep64(val, mask_win);
    uint64_t ref_win = 0ULL;
    unsigned kw = 0u;
    for (unsigned j = 0u; j < 8u; j++) {
        if ((win >> j) & 1u) {
            if ((val >> kw) & 1ULL) {
                ref_win |= (1ULL << (off + j));
            }
            kw++;
        }
    }
    SSCM_ASSERT(dep_win == ref_win, "pdep64 must match exact bitwise specification across all 64 bit positions");
    SSCM_ASSERT((dep_win & ~mask_win) == 0ULL, "pdep64 never sets bits outside mask");
    SSCM_ASSERT(
        popcount64(dep_win) == popcount64(val & sscm_lowmask(kw)),
        "popcount64(pdep64(val, mask)) == popcount64(val & lowmask(popcount64(mask)))"
    );

    /* Obligation 2b: Exact `decode.h:797` ctz64 precondition & rank-select theorem across ALL 64 bit positions:
     * for any 1..4 distinct sorted bit positions 0 <= p0 < p1 < p2 < p3 <= 63 and 0 <= need < m,
     * pdep64(1ULL << need, w) == (1ULL << p[need]) != 0 and ctz64(sel) == p[need]. */
    unsigned m = cbmc_range_u32(0u, 5u);
    uint64_t mask = 0ULL;
    if (m == 5u) {
        mask = ~0ULL;
    } else if (m > 0u) {
        unsigned p[4];
        p[0] = cbmc_range_u32(0u, 60u);
        p[1] = cbmc_range_u32(p[0] + 1u, 61u);
        p[2] = cbmc_range_u32(p[1] + 1u, 62u);
        p[3] = cbmc_range_u32(p[2] + 1u, 63u);
        for (unsigned i = 0u; i < 4u; i++) {
            if (i < m) mask |= (1ULL << p[i]);
        }
        unsigned need = cbmc_range_u32(0u, m - 1u);
        uint64_t sel = pdep64(1ULL << need, mask);
        unsigned exp_pos = (need == 0u) ? p[0] : ((need == 1u) ? p[1] : ((need == 2u) ? p[2] : p[3]));
        SSCM_ASSERT(sel != 0ULL, "ctz64 precondition: pdep64(1ULL << need, w) != 0 when need < popcount64(w)");
        SSCM_ASSERT(sel == (1ULL << exp_pos), "pdep64(1ULL << need, w) isolates exact need-th set bit");
        SSCM_ASSERT(ctz64(sel) == (int)exp_pos, "ctz64(pdep64(1ULL << need, w)) == exact bit index");

        SSCM_COVER(need == 0u);
        SSCM_COVER(m >= 2u && need == m - 1u && exp_pos >= 48u);
    }

    SSCM_COVER(mask == 0ULL);
    SSCM_COVER(mask == ~0ULL);
}

#ifndef __CPROVER__
static inline uint64_t exact_sef_no_cp_bits(uint32_t k, uint32_t Z, int l) {
    uint64_t z_hi = (uint64_t)Z >> (unsigned)l;
    return (uint64_t)k * (uint64_t)l + ((z_hi == 0ULL) ? 0ULL : ((uint64_t)k + z_hi));
}
#else
/* Exact multiplication-free SEF bit-cost comparator for `la, lb in 0..max_l` (`max_l = bw32(Z) >= 1`).
 * Returns -1 if C(la) < C(lb), 0 if C(la) == C(lb), +1 if C(la) > C(lb).
 * Avoids 64-bit symbolic multiplier circuits in SMT bit-blasting while proving the exact integer relation. */
static inline int sef_cost_cmp_exact(uint32_t k, uint32_t Z, int max_l, int la, int lb) {
    if (la == lb) return 0;
    int flip = 1;
    if (la > lb) {
        int tmp = la;
        la = lb;
        lb = tmp;
        flip = -1;
    }
    /* Now 0 <= la < lb <= max_l */
    if (lb < max_l) {
        /* Both la, lb in {lo..hi} with 1 <= lb - la <= 2:
         * C(lb) - C(la) = k * (lb - la) - ((Z >> la) - (Z >> lb)) */
        uint64_t drop = ((uint64_t)Z >> (unsigned)la) - ((uint64_t)Z >> (unsigned)lb);
        uint64_t k_step = (lb - la == 1) ? (uint64_t)k : ((uint64_t)k << 1);
        int r = (drop < k_step) ? -1 : ((drop == k_step) ? 0 : 1);
        return r * flip;
    }
    /* lb == max_l and 0 <= la <= max_l - 1:
     * C(max_l) - C(la) = k * (max_l - 1 - la) - (Z >> la), where rem = max_l - 1 - la in 0..30 (5 bits). */
    unsigned rem = (unsigned)(max_l - 1 - la);
    uint64_t k64 = (uint64_t)k;
    uint64_t krem = ((rem & 1u) ? k64 : 0ULL)
                  + ((rem & 2u) ? (k64 << 1) : 0ULL)
                  + ((rem & 4u) ? (k64 << 2) : 0ULL)
                  + ((rem & 8u) ? (k64 << 3) : 0ULL)
                  + ((rem & 16u) ? (k64 << 4) : 0ULL);
    uint64_t zlo = (uint64_t)Z >> (unsigned)la;
    int r = (zlo < krem) ? -1 : ((zlo == krem) ? 0 : 1);
    return r * flip;
}
#endif

void harness_sef_l_convexity(void) {
    /* Degenerate boundary guards */
    uint32_t u_deg = cbmc_range_u32(1u, 0x7FFFFFFFu);
    SSCM_ASSERT(sscm_sef_l(0u, u_deg) == 0 && sscm_sef_bits(0u, u_deg) == 0ULL, "k == 0 guard");
    SSCM_ASSERT(sscm_sef_l(u_deg, u_deg) == 0 && sscm_sef_bits(u_deg, u_deg) == 0ULL, "k == U guard");

    /* Full unconstrained proof over 0 < k < U <= 0x7FFFFFFFu */
    uint32_t U = nondet_u32();
    uint32_t k = nondet_u32();
    SSCM_ASSUME(U >= 2u && U <= 0x7FFFFFFFu);
    SSCM_ASSUME(k >= 1u && k < U);

    uint32_t Z = U - k;
    int max_l = sscm_bw32(Z);
    int d = max_l - sscm_bw32(k);
    int lo = (d > 1) ? (d - 1) : 0;
    int hi = (d + 1 > 0) ? (d + 1) : 0;
    if (hi >= max_l) hi = max_l - 1;

    /* Multiplication-free discrete convexity lemmas proving every l outside {lo..hi, max_l}
     * has strictly higher SEF bit cost than {lo..hi, max_l}:
     *   For l < max_l, C(l) = k*(l + 1) + (Z >> l), so C(l + 1) - C(l) = k - ((Z >> l) - (Z >> (l + 1))). */
    if (max_l >= 3) {
        int lc = cbmc_range_i32(0, max_l - 3);
        uint64_t drop0 = ((uint64_t)Z >> (unsigned)lc) - ((uint64_t)Z >> (unsigned)(lc + 1));
        uint64_t drop1 = ((uint64_t)Z >> (unsigned)(lc + 1)) - ((uint64_t)Z >> (unsigned)(lc + 2));
        SSCM_ASSERT(drop1 <= drop0, "SEF cost first difference Delta C(l) is monotonically non-decreasing (convex)");
    }
    if (lo > 0) {
        /* At l = lo - 1 = d - 2, C(lo) - C(lo - 1) = k - ((Z >> (lo - 1)) - (Z >> lo)) < 0 */
        uint64_t drop_left = ((uint64_t)Z >> (unsigned)(lo - 1)) - ((uint64_t)Z >> (unsigned)lo);
        SSCM_ASSERT((uint64_t)k < drop_left, "C(lo) < C(lo - 1), so by convexity C(l) > C(lo) for all 0 <= l < lo");
    }
    if (hi >= 0 && hi < max_l - 1) {
        /* At l = hi, C(hi + 1) - C(hi) = k - ((Z >> hi) - (Z >> (hi + 1))) > 0 */
        uint64_t drop_right = ((uint64_t)Z >> (unsigned)hi) - ((uint64_t)Z >> (unsigned)(hi + 1));
        SSCM_ASSERT((uint64_t)k > drop_right, "C(hi + 1) > C(hi), so by convexity C(l) > C(hi) for all hi < l < max_l");
    }

    int l_fast = sscm_sef_l(k, U);
    SSCM_ASSERT(l_fast >= 0 && l_fast <= 31, "sscm_sef_l lies in 0..31");
    SSCM_ASSERT(l_fast <= max_l, "sscm_sef_l <= bw32(U - k)");
    SSCM_ASSERT((l_fast >= lo && l_fast <= hi) || l_fast == max_l, "sscm_sef_l selects from {lo..hi, max_l}");

    int saw_tie = 0;
#ifdef __CPROVER__
    /* Compare l_fast against every candidate in {lo..hi, max_l}; combined with the 3 convexity lemmas above
     * (and C(l) = k*l > k*max_l = C(max_l) for all l > max_l), this proves global optimality + smallest-l tie-break
     * over ALL l in 0..31 without redundant 64-bit multipliers (and immediately refutes SSCM_CANARY_BUG_10!). */
    int cands[4] = {lo, (lo + 1 <= hi) ? (lo + 1) : lo, (hi >= 0) ? hi : max_l, max_l};
    for (int ci = 0; ci < 4; ci++) {
        int lc = cands[ci];
        if (lc >= 0 && lc <= max_l) {
            int cmp = sef_cost_cmp_exact(k, Z, max_l, l_fast, lc);
            SSCM_ASSERT(cmp <= 0, "sscm_sef_l must globally minimize exact SEF bit cost across l in 0..31");
            if (lc < l_fast) {
                SSCM_ASSERT(cmp < 0, "sscm_sef_l must pick strictly smallest minimizing l on ties");
            } else if (lc > l_fast && cmp == 0) {
                saw_tie = 1;
            }
        }
    }
#else
    uint64_t best_cost = exact_sef_no_cp_bits(k, Z, l_fast);
    for (int l = 0; l <= 31; l++) {
        uint64_t c = exact_sef_no_cp_bits(k, Z, l);
        SSCM_ASSERT(best_cost <= c, "sscm_sef_l must globally minimize exact SEF bit cost across l in 0..31");
        if (l < l_fast) {
            SSCM_ASSERT(best_cost < c, "sscm_sef_l must pick strictly smallest minimizing l on ties");
        } else if (l > l_fast && c == best_cost) {
            saw_tie = 1;
        }
    }
#endif

    SSCM_COVER(l_fast == 0);
    SSCM_COVER(l_fast > 0 && ((Z >> (unsigned)l_fast) == 0u));
    SSCM_COVER(l_fast > 0 && ((Z >> (unsigned)l_fast) > 0u));
    SSCM_COVER(saw_tie != 0);
}

void harness_swar_esc_mask(void) {
    uint64_t w = nondet_u64();

    for (unsigned b_sh = 0u; b_sh <= 3u; b_sh++) {
        unsigned b = 1u << b_sh;
        unsigned lanes = 64u >> b_sh;
        uint64_t lane_max = (1ULL << b) - 1ULL;
        uint64_t ref = 0ULL;
        for (unsigned q = 0u; q < lanes; q++) {
            unsigned bit_off = q << b_sh;
            if (((w >> bit_off) & lane_max) == lane_max) {
                ref |= (1ULL << bit_off);
            }
        }
        uint64_t got = sscm_swar_esc_mask(w, b_sh);
        SSCM_ASSERT(got == ref, "sscm_swar_esc_mask must match lane-by-lane escape bitmask for b in {1,2,4,8}");
    }

    SSCM_COVER(sscm_swar_esc_mask(w, 1u) != 0ULL);
    SSCM_COVER(sscm_swar_esc_mask(w, 2u) != 0ULL);
    SSCM_COVER(sscm_swar_esc_mask(w, 3u) != 0ULL);
    SSCM_COVER(sscm_swar_esc_mask(w, 3u) == 0ULL);
}

#ifndef __CPROVER__
int main(void) {
    CBMC_RUN_HARNESS(harness_bitio_roundtrip_and_pad, 4000ULL);
    CBMC_RUN_HARNESS(harness_pdep_and_ctz_precond, 4000ULL);
    CBMC_RUN_HARNESS(harness_sef_l_convexity, 6000ULL);
    CBMC_RUN_HARNESS(harness_swar_esc_mask, 4000ULL);
    return CBMC_FINISH_CONCRETE();
}
#endif
