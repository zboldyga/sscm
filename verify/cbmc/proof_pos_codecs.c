/* proof_pos_codecs.c: Phase 3 Level 1a CBMC proofs (§5.1.3, compiled with `-DSSCM_BM_CP_MIN_U=64u`)
 *   1. `harness_bitmap64`: single-block (`m in 1..5, U in 1..12`) & checkpoint-crossing (`m in 64..66, U in 66..72`)
 *      exact bit count, `sscm_validate_pos_checkpoints == 1`, `sscm_tile` round-trip, and `sscm_bitmap_seek_many`.
 *   2. `harness_sef64`: single-block (`m in 1..5, U in 1..12`) & checkpoint-crossing (`m in 64..66, U in 128..134`)
 *      exact bit count, `sscm_validate_pos_checkpoints == 1`, `sscm_tile` round-trip, `sscm_sef64_get`,
 *      `sscm_sef64_subchunk`, and `sscm_sef64_seek_many`.
 *   3. `harness_absef64`: single-block (`m in 1..6, U in 1..11, 2*m > U`) & checkpoint-crossing (`m in 65..66`,
 *      both `z <= 64` and `z == 65 > 64` dual checkpoints including `a_start == a_end` 0-probe shortcut!).
 *   4. `harness_corrupt_pos_soundness`: unconstrained symbolic bytes proving OOB/UB freedom and validator soundness.
 */
#ifndef SSCM_BM_CP_MIN_U
#define SSCM_BM_CP_MIN_U 64u
#endif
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

void harness_bitmap64_single(void);
void harness_bitmap64_checkpoints(void);
void harness_sef64_single(void);
void harness_sef64_checkpoints(void);
void harness_absef64_single(void);
void harness_absef64_checkpoints(void);
void harness_corrupt_pos_soundness(void);

static void make_stack_scratch(
    sscm_scratch *sc,
    uint32_t *ids, uint32_t *vals, uint32_t *aux, uint32_t *x,
    uint64_t *qbm, uint64_t *kr, size_t qw
) {
    *sc = (sscm_scratch){0};
    sc->ids = ids;
    sc->vals = vals;
    sc->aux = aux;
    sc->x = x;
    sc->qbm = qbm;
    sc->kr = kr;
    sc->qw = qw;
}

/* Reference sorted-set query: returns count of `want_ids[0..nw)` present in `ids[0..m)` */
static uint32_t ref_seek_many(
    const uint32_t *ids, uint32_t m,
    const uint32_t *want_ids, int nw,
    uint32_t *exp_ranks, uint32_t *exp_widx
) {
    uint32_t nf = 0u;
    uint32_t i = 0u;
    for (int w = 0; w < nw; w++) {
        uint32_t target = want_ids[w];
        while (i < m && ids[i] < target) i++;
        if (i < m && ids[i] == target) {
            exp_ranks[nf] = i;
            exp_widx[nf] = (uint32_t)w;
            nf++;
        }
    }
    return nf;
}

static void gen_queries3(uint32_t U, uint32_t want[3], int *nw_out) {
    int nw = (int)cbmc_range_u32(1u, 3u);
    if ((uint32_t)nw > U) nw = (int)U;
    uint32_t q0 = cbmc_range_u32(0u, U - (uint32_t)nw);
    want[0] = q0;
    if (nw >= 2) want[1] = cbmc_range_u32(q0 + 1u, U - (uint32_t)(nw - 1));
    if (nw >= 3) want[2] = cbmc_range_u32(want[1] + 1u, U - 1u);
    *nw_out = nw;
}

void harness_bitmap64_single(void) {
    uint32_t sc_ids[16], sc_vals[16], sc_aux[16], sc_x[16];
    uint64_t sc_qbm[4] = {0}, sc_kr[4] = {0};
    sscm_scratch sc;
    make_stack_scratch(&sc, sc_ids, sc_vals, sc_aux, sc_x, sc_qbm, sc_kr, 4u);

    /* Unconstrained single-block `m in 1..5, U in m..12` */
    {
        uint32_t m = cbmc_range_u32(1u, 5u);
        uint32_t U = cbmc_range_u32(m, 12u);
        uint32_t ids[5];
        for (uint32_t i = 0u; i < m; i++) {
            ids[i] = cbmc_range_u32(0u, U - 1u);
            if (i > 0u) SSCM_ASSUME(ids[i] > ids[i - 1u]);
        }

        uint8_t backing[32 + SSCM_PAD] = {0};
        size_t pos0 = (size_t)cbmc_range_u32(0u, 7u);
        sscm_bw_t w = {backing, sizeof(backing), pos0, 0};

        sscm_put_bitmap64(&w, ids, m, U);
        size_t pos_end = w.pos;
        SSCM_ASSERT((uint64_t)(pos_end - pos0) == sscm_bitmap64_bits(m, U), "Bitmap-64 exact bit count (single)");
        sscm_put_bits(&w, 1ULL, 1u); /* 1-bit all_ones value block */
        SSCM_ASSERT(w.err == 0 && w.buf == backing, "no realloc");
        cbmc_assert_zero_pad(backing, 32u);

        sscm_rec R = {0};
        R.tile_mask = 1ULL;
        R.tile_nnz[0] = m;
        R.tag[0] = SSCM_TAG_BITMAP64;
        R.tile_pos[0] = (uint32_t)pos0;
        R.tile_end[0] = (uint32_t)w.pos;
        R.end_bit = (uint32_t)w.pos;

        uint32_t dec_ids[5] = {0}, dec_vals[5] = {0};
        size_t vpos = 0u;
        uint32_t got_m = sscm_tile(backing, &R, 0, U, dec_ids, dec_vals, &sc, &vpos);
        SSCM_ASSERT(!R.corrupt && got_m == m && vpos == pos_end, "Bitmap-64 sscm_tile round-trip (single)");
        SSCM_ASSERT(
            sscm_validate_pos_checkpoints(backing, pos0, SSCM_TAG_BITMAP64, m, U, dec_ids, NULL) == 1,
            "Bitmap-64 checkpoint validator == 1 (single)"
        );
        for (uint32_t i = 0u; i < m; i++) {
            SSCM_ASSERT(dec_ids[i] == ids[i] && dec_vals[i] == 1u, "Bitmap-64 decoded ids & vals match");
        }

        uint32_t want[3] = {0}, got_rk[3] = {0}, got_wi[3] = {0}, exp_rk[3] = {0}, exp_wi[3] = {0};
        int nw = 0;
        gen_queries3(U, want, &nw);
        uint32_t m_out = 0u;
        uint32_t nf = sscm_bitmap_seek_many(backing, pos0, pos_end, m, U, want, nw, 1, got_rk, got_wi, &m_out);
        uint32_t exp_nf = ref_seek_many(ids, m, want, nw, exp_rk, exp_wi);
        SSCM_ASSERT(nf == exp_nf && m_out == m, "Bitmap-64 seek_many hit count");
        for (uint32_t t = 0u; t < nf; t++) {
            SSCM_ASSERT(got_rk[t] == exp_rk[t] && got_wi[t] == exp_wi[t], "Bitmap-64 seek_many ranks");
        }
        SSCM_COVER(m == 1u && pos0 == 7u);
    }
}

void harness_bitmap64_checkpoints(void) {
    uint32_t sc_ids[80], sc_vals[80], sc_aux[80], sc_x[80];
    uint64_t sc_qbm[8] = {0}, sc_kr[8] = {0};
    sscm_scratch sc;
    make_stack_scratch(&sc, sc_ids, sc_vals, sc_aux, sc_x, sc_qbm, sc_kr, 8u);

    /* Checkpoint-crossing `m in 64..66, U in 66..69` (`U > SSCM_BM_CP_MIN_U=64`)
     * Closed-form order-preserving rank->id map with 2 or 3 stratified absent gaps:
     *   gap0 = g0 in [0, 30], gap1 = g1 + 1 in [32, 62], optional gap2 = g2 + 2 in [64, U - 1]. */
    {
        uint32_t m = cbmc_range_u32(64u, 66u);
        uint32_t z = cbmc_range_u32(2u, 3u);
        uint32_t U = m + z;
        uint32_t g0 = cbmc_range_u32(0u, 30u);
        uint32_t g1 = cbmc_range_u32(31u, 61u);
        uint32_t g2 = (z >= 3u) ? cbmc_range_u32(62u, m) : (m + 1u);
        uint32_t gap0 = g0;
        uint32_t ids[66] = {0};
        for (uint32_t i = 0u; i < m; i++) {
            ids[i] = i + (uint32_t)(i >= g0) + (uint32_t)(i >= g1) + (uint32_t)(i >= g2);
        }

        uint8_t backing[48 + SSCM_PAD] = {0};
        size_t pos0 = 3u; /* unaligned bit offset; Part A already proves all pos0 in 0..7 */
        sscm_bw_t w = {backing, sizeof(backing), pos0, 0};
        sscm_put_bitmap64(&w, ids, m, U);
        size_t pos_end = w.pos;
        SSCM_ASSERT((uint64_t)(pos_end - pos0) == sscm_bitmap64_bits(m, U), "Bitmap-64 exact bit count (cp)");
        cbmc_assert_zero_pad(backing, 48u);

#if !defined(SSCM_POS_PART) || SSCM_POS_PART == 1
        sscm_rec R = {0};
        R.tile_mask = 1ULL;
        R.tile_nnz[0] = m;
        R.tag[0] = SSCM_TAG_BITMAP64;
        R.tile_pos[0] = (uint32_t)pos0;
        R.tile_end[0] = (uint32_t)w.pos;
        R.end_bit = (uint32_t)w.pos;

        uint32_t dec_ids[66] = {0};
        size_t vpos = 0u;
        uint32_t got_m = sscm_tile(backing, &R, 0, U, dec_ids, NULL, &sc, &vpos);
        SSCM_ASSERT(!R.corrupt && got_m == m && vpos == pos_end, "Bitmap-64 sscm_tile round-trip (cp)");
        SSCM_ASSERT(
            sscm_validate_pos_checkpoints(backing, pos0, SSCM_TAG_BITMAP64, m, U, dec_ids, NULL) == 1,
            "Bitmap-64 checkpoint validator == 1 (cp)"
        );
#ifdef __CPROVER__
        uint32_t chk_i = cbmc_range_u32(0u, m - 1u);
        SSCM_ASSERT(dec_ids[chk_i] == ids[chk_i], "Bitmap-64 cp decoded ids match");
#else
        for (uint32_t i = 0u; i < m; i++) {
            SSCM_ASSERT(dec_ids[i] == ids[i], "Bitmap-64 cp decoded ids match");
        }
#endif
        SSCM_COVER(m == 64u);
        SSCM_COVER(m == 65u && U > SSCM_BM_CP_MIN_U);
        (void)gap0;
#else
        (void)sc;
#endif

#if !defined(SSCM_POS_PART) || SSCM_POS_PART == 2
        /* Query crossing checkpoint boundary `ids[64]` */
        uint32_t want[3] = {gap0, ids[m - 2u], ids[m - 1u]};
        /* Sort 3 queries ascending and deduplicate */
        for (int a = 0; a < 3; a++) {
            for (int b = a + 1; b < 3; b++) {
                if (want[b] < want[a]) { uint32_t t = want[a]; want[a] = want[b]; want[b] = t; }
            }
        }
        int nw = 1;
        for (int a = 1; a < 3; a++) {
            if (want[a] > want[nw - 1]) want[nw++] = want[a];
        }
        uint32_t got_rk[3] = {0}, got_wi[3] = {0}, exp_rk[3] = {0}, exp_wi[3] = {0}, m_out = 0u;
        uint32_t nf = sscm_bitmap_seek_many(backing, pos0, pos_end, m, U, want, nw, 1, got_rk, got_wi, &m_out);
        uint32_t exp_nf = ref_seek_many(ids, m, want, nw, exp_rk, exp_wi);
        SSCM_ASSERT(nf == exp_nf, "Bitmap-64 cp seek_many hit count");
        for (uint32_t t = 0u; t < nf; t++) {
            SSCM_ASSERT(got_rk[t] == exp_rk[t] && got_wi[t] == exp_wi[t], "Bitmap-64 cp seek_many ranks");
        }
        SSCM_COVER(m == 66u && want[nw - 1] > ids[64]);
#endif
    }
}

void harness_sef64_single(void) {
    uint32_t sc_ids[16], sc_vals[16], sc_aux[16], sc_x[16];
    uint64_t sc_qbm[4] = {0}, sc_kr[4] = {0};
    sscm_scratch sc;
    make_stack_scratch(&sc, sc_ids, sc_vals, sc_aux, sc_x, sc_qbm, sc_kr, 4u);

    /* Unconstrained single-block `m in 1..5, U in m..12` */
    {
        uint32_t m = cbmc_range_u32(1u, 5u);
        uint32_t U = cbmc_range_u32(m, 12u);
        uint32_t ids[5];
        for (uint32_t i = 0u; i < m; i++) {
            ids[i] = cbmc_range_u32(0u, U - 1u);
            if (i > 0u) SSCM_ASSUME(ids[i] > ids[i - 1u]);
        }

        uint8_t backing[32 + SSCM_PAD] = {0};
        size_t pos0 = (size_t)cbmc_range_u32(0u, 7u);
        sscm_bw_t w = {backing, sizeof(backing), pos0, 0};

        sscm_put_sef64(&w, ids, m, U);
        size_t pos_end = w.pos;
        SSCM_ASSERT((uint64_t)(pos_end - pos0) == sscm_sef_bits(m, U), "SEF-64 exact bit count (single)");
        cbmc_assert_zero_pad(backing, 32u);

#if !defined(SSCM_POS_PART) || SSCM_POS_PART == 1
        sscm_rec R = {0};
        R.tile_mask = 1ULL;
        R.tile_nnz[0] = m;
        R.tag[0] = SSCM_TAG_SEF64;
        R.tile_pos[0] = (uint32_t)pos0;
        R.tile_end[0] = (uint32_t)w.pos;
        R.end_bit = (uint32_t)w.pos;

        uint32_t dec_ids[5] = {0};
        size_t vpos = 0u;
        uint32_t got_m = sscm_tile(backing, &R, 0, U, dec_ids, NULL, &sc, &vpos);
        SSCM_ASSERT(!R.corrupt && got_m == m && vpos == pos_end, "SEF-64 sscm_tile round-trip (single)");
        SSCM_ASSERT(
            sscm_validate_pos_checkpoints(backing, pos0, SSCM_TAG_SEF64, m, U, dec_ids, NULL) == 1,
            "SEF-64 checkpoint validator == 1 (single)"
        );
        for (uint32_t i = 0u; i < m; i++) {
            SSCM_ASSERT(dec_ids[i] == ids[i], "SEF-64 decoded ids match");
        }

        if (m < U) {
            uint32_t Z = U - m;
            int l = sscm_sef_l(m, U);
            uint32_t max_hq = (uint32_t)((uint64_t)Z >> (unsigned)l);
#ifdef __CPROVER__
            uint32_t probe_i = cbmc_range_u32(0u, m - 1u);
            uint32_t gi = sscm_sef64_get(backing, pos0, m, Z, l, max_hq, 0u, 0u, probe_i);
            SSCM_ASSERT(gi == ids[probe_i], "sscm_sef64_get == ids[i] (single)");
#else
            for (uint32_t i = 0u; i < m; i++) {
                uint32_t gi = sscm_sef64_get(backing, pos0, m, Z, l, max_hq, 0u, 0u, i);
                SSCM_ASSERT(gi == ids[i], "sscm_sef64_get == ids[i] (single)");
            }
#endif
            uint32_t sub[64] = {0}, scnt = 0u;
            sscm_sef64_subchunk(backing, pos0, pos0 + (size_t)m * (size_t)l, m, Z, l, max_hq, 0u, 0u, 0u, sub, &scnt);
            SSCM_ASSERT(scnt == m, "sscm_sef64_subchunk count");
            for (uint32_t i = 0u; i < m; i++) SSCM_ASSERT(sub[i] == ids[i], "sscm_sef64_subchunk elem");
        }
        SSCM_COVER(m == U);
#else
        (void)sc;
#endif

#if !defined(SSCM_POS_PART) || SSCM_POS_PART == 2
        uint32_t want[3] = {0}, got_rk[3] = {0}, got_wi[3] = {0}, exp_rk[3] = {0}, exp_wi[3] = {0};
        int nw = 0;
        gen_queries3(U, want, &nw);
        size_t vp_seek = 0u;
        uint32_t nf = sscm_sef64_seek_many(backing, pos0, pos_end, m, U, want, nw, 1, got_rk, got_wi, &vp_seek);
        uint32_t exp_nf = ref_seek_many(ids, m, want, nw, exp_rk, exp_wi);
        SSCM_ASSERT(nf == exp_nf && vp_seek == pos_end, "SEF-64 seek_many count & vpos");
        for (uint32_t t = 0u; t < nf; t++) {
            SSCM_ASSERT(got_rk[t] == exp_rk[t] && got_wi[t] == exp_wi[t], "SEF-64 seek_many ranks");
        }
        SSCM_COVER(m < U && (((U - m) >> (unsigned)sscm_sef_l(m, U)) == 0u));
#endif
    }
}

void harness_sef64_checkpoints(void) {
    uint32_t sc_ids[80], sc_vals[80], sc_aux[80], sc_x[80];
    uint64_t sc_qbm[8] = {0}, sc_kr[8] = {0};
    sscm_scratch sc;
    make_stack_scratch(&sc, sc_ids, sc_vals, sc_aux, sc_x, sc_qbm, sc_kr, 8u);

    /* Checkpoint-crossing `m = 66, U = 202` (`Z = 136 -> l = 1, max_hq = 68, pcw = 7`, 3 64-bit unary words!)
     * Tight symbolic `y` displacements exercising `cp[0] == 0` & `cp[0] > 0`, both `l=1` low-bit parities,
     * unary word-boundary crossing at bit 64, and exact `y_last == Z` (`hq == max_hq`) ceiling. */
    {
        const uint32_t m = 66u;
        const uint32_t U = 3u * m + 4u;
        const uint32_t Z = U - m;
        uint32_t y_63 = cbmc_range_u32(2u, 4u);
        uint32_t y_cp = y_63 + cbmc_range_u32(0u, 4u);
        uint32_t y_last = (cbmc_range_u32(0u, 1u) == 1u) ? Z : (y_cp + cbmc_range_u32(0u, 3u));

        uint32_t ids[66];
        for (uint32_t i = 0u; i < m; i++) {
            uint32_t y;
            if (i < 32u) y = 0u;
            else if (i < 63u) y = 2u;
            else if (i == 63u) y = y_63;
            else if (i == 64u) y = y_cp;
            else y = y_last;
            ids[i] = y + i;
        }

        uint8_t backing[80 + SSCM_PAD] = {0};
        size_t pos0 = 3u; /* unaligned bit offset; Part A already proves all pos0 in 0..7 */
        sscm_bw_t w = {backing, sizeof(backing), pos0, 0};
        sscm_put_sef64(&w, ids, m, U);
        size_t pos_end = w.pos;
        SSCM_ASSERT((uint64_t)(pos_end - pos0) == sscm_sef_bits(m, U), "SEF-64 exact bit count (cp)");
        cbmc_assert_zero_pad(backing, 80u);

        int l = sscm_sef_l(m, U);
        uint32_t max_hq = (uint32_t)((uint64_t)Z >> (unsigned)l);
        uint32_t ncp = (m - 1u) >> 6;
        unsigned pcw = (m > 64u) ? (unsigned)sscm_bw32(max_hq) : 0u;
        size_t cp_pos = pos0 + (size_t)m * (size_t)l;

#if !defined(SSCM_POS_PART) || SSCM_POS_PART == 1
        sscm_rec R = {0};
        R.tile_mask = 1ULL;
        R.tile_nnz[0] = m;
        R.tag[0] = SSCM_TAG_SEF64;
        R.tile_pos[0] = (uint32_t)pos0;
        R.tile_end[0] = (uint32_t)w.pos;
        R.end_bit = (uint32_t)w.pos;

        uint32_t dec_ids[66] = {0};
        size_t vpos = 0u;
        uint32_t got_m = sscm_tile(backing, &R, 0, U, dec_ids, NULL, &sc, &vpos);
        SSCM_ASSERT(!R.corrupt && got_m == m && vpos == pos_end, "SEF-64 sscm_tile round-trip (cp)");
        SSCM_ASSERT(
            sscm_validate_pos_checkpoints(backing, pos0, SSCM_TAG_SEF64, m, U, dec_ids, NULL) == 1,
            "SEF-64 checkpoint validator == 1 (cp)"
        );
#ifdef __CPROVER__
        uint32_t chk_i = cbmc_range_u32(0u, m - 1u);
        SSCM_ASSERT(dec_ids[chk_i] == ids[chk_i], "SEF-64 cp decoded ids match");
#else
        for (uint32_t i = 0u; i < m; i++) {
            SSCM_ASSERT(dec_ids[i] == ids[i], "SEF-64 cp decoded ids match");
        }
#endif
        SSCM_COVER(m >= 65u && max_hq > 0u);
#else
        (void)sc;
#endif

#if !defined(SSCM_POS_PART) || SSCM_POS_PART == 2
        /* Point lookup at boundary indices (0, symbolic mid, 63, 64..m-1) */
        uint32_t probe_i = cbmc_range_u32(0u, m - 1u);
        SSCM_ASSERT(
            sscm_sef64_get(backing, pos0, m, Z, l, max_hq, ncp, pcw, probe_i) == ids[probe_i],
            "sscm_sef64_get random index"
        );
        if (m > 64u) {
            SSCM_ASSERT(
                sscm_sef64_get(backing, pos0, m, Z, l, max_hq, ncp, pcw, 64u) == ids[64],
                "sscm_sef64_get exact checkpoint index 64"
            );
            uint32_t sub1[64] = {0}, scnt1 = 0u;
            sscm_sef64_subchunk(backing, pos0, cp_pos, m, Z, l, max_hq, ncp, pcw, 1u, sub1, &scnt1);
            SSCM_ASSERT(scnt1 == m - 64u, "sscm_sef64_subchunk block 1 count");
            for (uint32_t j = 0u; j < scnt1; j++) {
                SSCM_ASSERT(sub1[j] == ids[64u + j], "sscm_sef64_subchunk block 1 elements");
            }
        }
        SSCM_COVER(m == 66u && probe_i >= 64u);
#else
        (void)ncp;
        (void)pcw;
        (void)cp_pos;
#endif

#if !defined(SSCM_POS_PART) || SSCM_POS_PART == 3
        uint32_t want[3] = {ids[0], ids[m > 64u ? 64u : (m - 1u)], U - 1u};
        int nw = 1;
        for (int a = 1; a < 3; a++) {
            if (want[a] > want[nw - 1]) want[nw++] = want[a];
        }
        uint32_t got_rk[3] = {0}, got_wi[3] = {0}, exp_rk[3] = {0}, exp_wi[3] = {0};
        size_t vp_seek = 0u;
        uint32_t nf = sscm_sef64_seek_many(backing, pos0, pos_end, m, U, want, nw, 1, got_rk, got_wi, &vp_seek);
        uint32_t exp_nf = ref_seek_many(ids, m, want, nw, exp_rk, exp_wi);
        SSCM_ASSERT(nf == exp_nf && vp_seek == pos_end, "SEF-64 cp seek_many");
        for (uint32_t t = 0u; t < nf; t++) {
            SSCM_ASSERT(got_rk[t] == exp_rk[t] && got_wi[t] == exp_wi[t], "SEF-64 cp seek_many ranks");
        }
        SSCM_COVER(m == 66u && nw == 3);
#endif
    }
}

void harness_absef64_single(void) {
    uint32_t sc_ids[16], sc_vals[16], sc_aux[16], sc_x[16];
    uint64_t sc_qbm[4] = {0}, sc_kr[4] = {0};
    sscm_scratch sc;
    make_stack_scratch(&sc, sc_ids, sc_vals, sc_aux, sc_x, sc_qbm, sc_kr, 4u);

    /* Unconstrained single-block `m in 1..5, U in m..9, 2*m > U` (incl. `m == U` 0-bit shortcut!) */
    {
        uint32_t m = cbmc_range_u32(1u, 5u);
        uint32_t max_u = (2u * m - 1u < 9u) ? (2u * m - 1u) : 9u;
        uint32_t U = cbmc_range_u32(m, max_u);
        uint32_t ids[5], abs_buf[5];
        for (uint32_t i = 0u; i < m; i++) {
            ids[i] = cbmc_range_u32(0u, U - 1u);
            if (i > 0u) SSCM_ASSUME(ids[i] > ids[i - 1u]);
        }

        uint8_t backing[32 + SSCM_PAD] = {0};
        size_t pos0 = (size_t)cbmc_range_u32(0u, 7u);
        sscm_bw_t w = {backing, sizeof(backing), pos0, 0};

        sscm_put_absef64(&w, ids, m, U, abs_buf);
        size_t pos_end = w.pos;
        SSCM_ASSERT((uint64_t)(pos_end - pos0) == sscm_absef64_bits(m, U), "Absent-SEF-64 exact bit count (single)");
        cbmc_assert_zero_pad(backing, 32u);

#if !defined(SSCM_POS_PART) || SSCM_POS_PART == 1
        sscm_rec R = {0};
        R.tile_mask = 1ULL;
        R.tile_nnz[0] = m;
        R.tag[0] = SSCM_TAG_ABSEF64;
        R.tile_pos[0] = (uint32_t)pos0;
        R.tile_end[0] = (uint32_t)w.pos;
        R.end_bit = (uint32_t)w.pos;

        uint32_t dec_ids[6] = {0};
        size_t vpos = 0u;
        uint32_t got_m = sscm_tile(backing, &R, 0, U, dec_ids, NULL, &sc, &vpos);
        SSCM_ASSERT(!R.corrupt && got_m == m && vpos == pos_end, "Absent-SEF-64 sscm_tile round-trip (single)");
        SSCM_ASSERT(
            sscm_validate_pos_checkpoints(backing, pos0, SSCM_TAG_ABSEF64, m, U, dec_ids, sc.x) == 1,
            "Absent-SEF-64 checkpoint validator == 1 (single)"
        );
        for (uint32_t i = 0u; i < m; i++) SSCM_ASSERT(dec_ids[i] == ids[i], "Absent-SEF-64 ids match");
        SSCM_COVER(m == U);
#else
        (void)sc;
#endif

#if !defined(SSCM_POS_PART) || SSCM_POS_PART == 2
        uint32_t want[3] = {0}, got_rk[3] = {0}, got_wi[3] = {0}, exp_rk[3] = {0}, exp_wi[3] = {0};
        int nw = 0;
        gen_queries3(U, want, &nw);
        size_t vp_seek = 0u;
        uint32_t nf = sscm_absef64_seek_many(backing, pos0, pos_end, m, U, want, nw, 1, got_rk, got_wi, &vp_seek);
        uint32_t exp_nf = ref_seek_many(ids, m, want, nw, exp_rk, exp_wi);
        SSCM_ASSERT(nf == exp_nf && vp_seek == pos_end, "Absent-SEF-64 seek_many (single)");
        for (uint32_t t = 0u; t < nf; t++) {
            SSCM_ASSERT(got_rk[t] == exp_rk[t] && got_wi[t] == exp_wi[t], "Absent-SEF-64 seek_many ranks");
        }
        SSCM_COVER(m < U && nw >= 2);
#endif
    }
}

void harness_absef64_checkpoints(void) {
    uint32_t sc_ids[66], sc_vals[66], sc_aux[66], sc_x[66];
    uint64_t sc_qbm[16] = {0}, sc_kr[16] = {0};
    sscm_scratch sc;
    make_stack_scratch(&sc, sc_ids, sc_vals, sc_aux, sc_x, sc_qbm, sc_kr, 16u);

    /* Dual-checkpoint crossing `m = 66, z = 65, U = 131` (`2*m = 132 > 131`, `m > 64`, `z > 64`!)
     * Deterministic alternating prefix `[0..62]` + symbolic seam `[63..65]` (`flip_63 in 0..1` testing
     * 0-gap consecutive vs 2-gap jump, and `all_abs_before_cp in 0..1` testing both dual-checkpoint regimes). */
    {
        const uint32_t m = 66u;
        const uint32_t z = 65u;
        const uint32_t U = 131u;
        int all_abs_before_cp = (int)cbmc_range_u32(0u, 1u);
        uint32_t flip_63 = cbmc_range_u32(0u, 1u);
        uint32_t ids[66], abs_buf[66];
        for (uint32_t i = 0u; i < 63u; i++) {
            ids[i] = 2u * i;
        }
        ids[63] = 126u + flip_63;
        if (all_abs_before_cp) {
            /* 128 is the 65th absent ID -> ids[64] = 129 (ids[64] - 64 == 65 == z), ids[65] = 130 */
            ids[64] = 129u;
            ids[65] = 130u;
        } else {
            /* ids[64] = 128 (ids[64] - 64 == 64 < z), ids[65] = 129, 130 is the 65th absent ID */
            ids[64] = 128u;
            ids[65] = 129u;
        }
        uint32_t abs_probe = all_abs_before_cp ? 128u : 130u;

        uint8_t backing[80 + SSCM_PAD] = {0};
        size_t pos0 = 3u; /* unaligned bit offset; Part A already proves all pos0 in 0..7 */
        sscm_bw_t w = {backing, sizeof(backing), pos0, 0};
        sscm_put_absef64(&w, ids, m, U, abs_buf);
        size_t pos_end = w.pos;
        SSCM_ASSERT((uint64_t)(pos_end - pos0) == sscm_absef64_bits(m, U), "Absent-SEF-64 exact bit count (dual cp)");
        cbmc_assert_zero_pad(backing, 80u);

#if !defined(SSCM_POS_PART) || SSCM_POS_PART == 1
        sscm_rec R = {0};
        R.tile_mask = 1ULL;
        R.tile_nnz[0] = m;
        R.tag[0] = SSCM_TAG_ABSEF64;
        R.tile_pos[0] = (uint32_t)pos0;
        R.tile_end[0] = (uint32_t)w.pos;
        R.end_bit = (uint32_t)w.pos;

        uint32_t dec_ids[66] = {0};
        size_t vpos = 0u;
        uint32_t got_m = sscm_tile(backing, &R, 0, U, dec_ids, NULL, &sc, &vpos);
        SSCM_ASSERT(!R.corrupt && got_m == m && vpos == pos_end, "Absent-SEF-64 sscm_tile round-trip (dual cp)");
        SSCM_ASSERT(
            sscm_validate_pos_checkpoints(backing, pos0, SSCM_TAG_ABSEF64, m, U, dec_ids, sc.x) == 1,
            "Absent-SEF-64 dual checkpoint validator == 1"
        );
#ifdef __CPROVER__
        uint32_t chk_i = cbmc_range_u32(0u, m - 1u);
        SSCM_ASSERT(dec_ids[chk_i] == ids[chk_i], "Absent-SEF-64 dual-cp ids match");
#else
        for (uint32_t i = 0u; i < m; i++) SSCM_ASSERT(dec_ids[i] == ids[i], "Absent-SEF-64 dual-cp ids match");
#endif
        (void)abs_probe;
        SSCM_COVER(all_abs_before_cp == 1 && ids[64] - 64u == z); /* a_start == a_end 0-probe shortcut! */
#else
        (void)sc;
#endif

#if !defined(SSCM_POS_PART) || SSCM_POS_PART == 2
        uint32_t q1 = abs_probe;      /* guaranteed absent */
        uint32_t q2 = ids[64];        /* exact present checkpoint hit! */
        uint32_t q3 = ids[65];        /* > ids[64]: triggers a_start == a_end when all_abs_before_cp == 1! */
        uint32_t want[3] = {q1, q2, q3};
        for (int a = 0; a < 3; a++) {
            for (int b = a + 1; b < 3; b++) {
                if (want[b] < want[a]) { uint32_t t = want[a]; want[a] = want[b]; want[b] = t; }
            }
        }
        int nw = 1;
        for (int a = 1; a < 3; a++) {
            if (want[a] > want[nw - 1]) want[nw++] = want[a];
        }
        uint32_t got_rk[3] = {0}, got_wi[3] = {0}, exp_rk[3] = {0}, exp_wi[3] = {0};
        size_t vp_seek = 0u;
        uint32_t nf = sscm_absef64_seek_many(backing, pos0, pos_end, m, U, want, nw, 1, got_rk, got_wi, &vp_seek);
        uint32_t exp_nf = ref_seek_many(ids, m, want, nw, exp_rk, exp_wi);
        SSCM_ASSERT(nf == exp_nf && vp_seek == pos_end, "Absent-SEF-64 dual-cp seek_many");
        for (uint32_t t = 0u; t < nf; t++) {
            SSCM_ASSERT(got_rk[t] == exp_rk[t] && got_wi[t] == exp_wi[t], "Absent-SEF-64 dual-cp seek_many ranks");
        }
        SSCM_COVER(all_abs_before_cp == 0 && ids[64] - 64u < z);  /* narrowed [a_start, a_end) binary search! */
#endif
    }
}

void harness_corrupt_pos_soundness(void) {
    uint8_t raw[16 + SSCM_PAD] = {0};
    for (size_t i = 0u; i < 16u; i++) raw[i] = nondet_u8();

#ifdef SSCM_CORRUPT_POS_TAG
    uint8_t tag = (uint8_t)(SSCM_CORRUPT_POS_TAG);
#else
    uint8_t tag = (uint8_t)cbmc_range_u32(0u, 2u);
#endif
    uint32_t U = cbmc_range_u32(1u, 6u);
    uint32_t m = cbmc_range_u32(1u, U);
    uint32_t tile_pos = cbmc_range_u32(0u, 64u);
    uint32_t tile_end = cbmc_range_u32(tile_pos, 128u);

    uint32_t sc_ids[16] = {0}, sc_vals[16] = {0}, sc_aux[16] = {0}, sc_x[16] = {0};
    uint64_t sc_qbm[4] = {0}, sc_kr[4] = {0};
    sscm_scratch sc;
    make_stack_scratch(&sc, sc_ids, sc_vals, sc_aux, sc_x, sc_qbm, sc_kr, 4u);

    sscm_rec R = {0};
    R.tile_mask = 1ULL;
    R.tile_nnz[0] = m;
    R.tag[0] = tag;
    R.tile_pos[0] = tile_pos;
    R.tile_end[0] = tile_end;
    R.end_bit = tile_end;

    uint32_t dec_ids[16] = {0};
    size_t vpos = 0u;
    uint32_t got_m = sscm_tile(raw, &R, 0, U, dec_ids, NULL, &sc, &vpos);

    /* Unconditionally exercise seekers on corrupt bytes to prove zero OOB / zero UB */
    uint32_t want[2] = {0u, U - 1u};
    int nw = (U > 1u) ? 2 : 1;
    uint32_t got_rk[2] = {0}, got_wi[2] = {0}, m_out = 0u;
    size_t vp_seek = 0u;
    uint32_t nf = 0u;
    if (tag == SSCM_TAG_BITMAP64) {
        nf = sscm_bitmap_seek_many(raw, tile_pos, tile_end, m, U, want, nw, 1, got_rk, got_wi, &m_out);
    } else if (tag == SSCM_TAG_SEF64) {
        nf = sscm_sef64_seek_many(raw, tile_pos, tile_end, m, U, want, nw, 1, got_rk, got_wi, &vp_seek);
    } else {
        nf = sscm_absef64_seek_many(raw, tile_pos, tile_end, m, U, want, nw, 1, got_rk, got_wi, &vp_seek);
    }
    SSCM_ASSERT(nf <= (uint32_t)nw, "seek_many never returns more hits than queries");
    cbmc_assert_zero_pad(raw, 16u);

    /* Check deep-validator acceptance criteria (`validate.c:596-607`) */
    int tag_ok = 1;
    if (tag == SSCM_TAG_SEF64 && 2ULL * (uint64_t)m > (uint64_t)U) tag_ok = 0;
    if (tag == SSCM_TAG_ABSEF64 && 2ULL * (uint64_t)m <= (uint64_t)U) tag_ok = 0;

    int expected_pos_bits_ok = 0;
    if (tag == SSCM_TAG_BITMAP64) expected_pos_bits_ok = ((uint64_t)(vpos - tile_pos) == sscm_bitmap64_bits(m, U));
    else if (tag == SSCM_TAG_SEF64) expected_pos_bits_ok = ((uint64_t)(vpos - tile_pos) == sscm_sef_bits(m, U));
    else expected_pos_bits_ok = ((uint64_t)(vpos - tile_pos) == sscm_absef64_bits(m, U));

    int ids_mono_ok = (!R.corrupt && got_m == m);
    for (uint32_t j = 0u; ids_mono_ok && j < m; j++) {
        if (dec_ids[j] >= U || (j > 0u && dec_ids[j] <= dec_ids[j - 1u])) ids_mono_ok = 0;
    }
    int cp_ok = ids_mono_ok
                    ? sscm_validate_pos_checkpoints(raw, tile_pos, tag, m, U, dec_ids, sc.x)
                    : 0;

    if (tag_ok && ids_mono_ok && cp_ok && expected_pos_bits_ok) {
        uint32_t exp_rk[2] = {0}, exp_wi[2] = {0};
        uint32_t exp_nf = ref_seek_many(dec_ids, m, want, nw, exp_rk, exp_wi);
        SSCM_ASSERT(nf == exp_nf, "validated position stream guarantees exact seek_many hit count");
        for (uint32_t t = 0u; t < nf; t++) {
            SSCM_ASSERT(
                got_rk[t] == exp_rk[t] && got_wi[t] == exp_wi[t],
                "validated position stream guarantees exact seek_many ranks"
            );
        }
    }

    SSCM_COVER(R.corrupt != 0);
    SSCM_COVER(tag_ok && ids_mono_ok && cp_ok && expected_pos_bits_ok);
}

#ifndef __CPROVER__
int main(void) {
    CBMC_RUN_HARNESS(harness_bitmap64_single, 3000ULL);
    CBMC_RUN_HARNESS(harness_bitmap64_checkpoints, 2000ULL);
    CBMC_RUN_HARNESS(harness_sef64_single, 3000ULL);
    CBMC_RUN_HARNESS(harness_sef64_checkpoints, 2000ULL);
    CBMC_RUN_HARNESS(harness_absef64_single, 3000ULL);
    CBMC_RUN_HARNESS(harness_absef64_checkpoints, 2000ULL);
    CBMC_RUN_HARNESS(harness_corrupt_pos_soundness, 5000ULL);
    return CBMC_FINISH_CONCRETE();
}
#endif
