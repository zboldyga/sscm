/* proof_inmem_reduce.c: Phase 7 Suite 9 CBMC Core Reductions, Scanners & Packers Proofs (§5.3)
 * Compiled with:
 *   `-DSSCM_REDUCE_SLOT_MAX_BYTES=200u -DSSCM_HIST_SLOT_MAX_BYTES=200u -DSSCM_TOK_STK_CAP=2u`
 *
 *   1. `harness_reduce_minmax_nnz_and_moments`: unconstrained IEEE-754 `nnz` & structural-zero-aware
 *      `min`/`max` across sparse positive/negative scales vs 100%-dense vs empty axes, `use_slot_col in {0, 1}`
 *      (catching `SSCM_CANARY_BUG_12`!), plus fixed-point `0-ULP` `sum`/`sumsq`.
 *   2. `harness_group_reduce_4engines`: fixed-point `0-ULP` proof across `by_group=0` slot, `by_group=0` arena
 *      (also tested under `-DSSCM_GR_FORCE_BY_GROUP=0`), `by_group=2` `double` slab + `row_order`,
 *      `by_group=2` `can_u32`, `tile_height=2` `by_group=1`, `clip_hi`, and `codes[ro] < 0` exclusion.
 *   3. `harness_topn_scanners_and_packers`: `sscm_row_topn`, `sscm_scan_raw`, `sscm_scan_store_subset`,
 *      `sscm_pack_csr_tokens` (`-DSSCM_TOK_STK_CAP=2u`), `sscm_shuffle_copy`, and `sscm_pack_grid_rows_core`.
 */
#ifndef SSCM_REDUCE_SLOT_MAX_BYTES
#define SSCM_REDUCE_SLOT_MAX_BYTES 200u
#endif
#ifndef SSCM_HIST_SLOT_MAX_BYTES
#define SSCM_HIST_SLOT_MAX_BYTES 200u
#endif
#ifndef SSCM_TOK_STK_CAP
#define SSCM_TOK_STK_CAP 2u
#endif
#ifndef SSCM_FORCE_SCALAR
#define SSCM_FORCE_SCALAR 1
#endif
#ifndef SSCM_VERIFY_SEQ
#define SSCM_VERIFY_SEQ 1
#endif

#include "cbmc_preinclude.h"
#include <float.h>
#include <math.h>
#include <stddef.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#include "../../src/sscm/_core/validate.c"
#include "../../src/sscm/_core/encode.c"
#include "../../src/sscm/_core/ops_impl.h"
#include "cbmc_common.h"

void harness_reduce_minmax_nnz_and_moments(void);
void harness_reduce_moments_0ulp(void);
void harness_group_reduce_4engines(void);
void harness_topn_scanners_and_packers(void);

void harness_reduce_minmax_nnz_and_moments(void) {
    /* Part A: Structural-zero-aware `min`/`max` & `nnz` across:
     *   - `G = 2` (`n_slots * G * 4 * 8 = 3 * 2 * 4 * 8 = 192 <= 200` -> `use_slot_col == 1`), AND
     *   - `G = 3` (`3 * 3 * 4 * 8 = 288 > 200` -> `use_slot_col == 0`),
     *   - sparse columns (`0 < col_nnz < N`) under positive AND negative scales (catches `SSCM_CANARY_BUG_12`!),
     *   - 100%-dense columns (`col_nnz == N`, where `0.0` MUST NOT be clamped in!),
     *   - empty 0-length axes (`N_out == 0` or `G_out == 0`). */
    {
#ifdef SSCM_RED_EMPTY
        int test_empty = (SSCM_RED_EMPTY != 0);
#else
        int test_empty = (cbmc_range_u32(0u, 7u) == 0u);
#endif
        int64_t N = 3;
#ifdef SSCM_RED_G
        int64_t G = (int64_t)SSCM_RED_G;
#else
        int64_t G = (cbmc_range_u32(0u, 1u) == 0u) ? 2 : 3;
#endif
#ifdef SSCM_TEST_TH
        unsigned th_sh = (unsigned)SSCM_TEST_TH;
#else
        unsigned th_sh = (cbmc_range_u32(0u, 1u) == 0u) ? 0u : 1u;
#endif

        cbmc_dense_oracle orc = {0};
        orc.n_rows = N;
        orc.n_cols = G;
        /* Col 0: sparse (nonzero at row 0, structural zero at row 1 & 2) -> catches Canary 12!
         * Col 1: 100% dense (nonzero at all 3 rows) -> must NOT clamp to 0.0!
         * Col 2 (when G==3): all-zero or sparse! */
#ifdef __CPROVER__
        orc.raw[0][0] = 1u;
        orc.raw[0][1] = 1u;
        orc.raw[1][1] = cbmc_range_u32(2u, 6u);
        orc.raw[2][1] = 1u;
#else
        orc.raw[0][0] = cbmc_range_u32(1u, 6u);
        orc.raw[0][1] = cbmc_range_u32(1u, 6u);
        orc.raw[1][1] = cbmc_range_u32(1u, 6u);
        orc.raw[2][1] = cbmc_range_u32(1u, 6u);
        if (G == 3) {
            orc.raw[1][2] = cbmc_range_u32(0u, 5u);
        }
#endif

        cbmc_built_store bs;
        SSCM_ASSERT(cbmc_build_store_from_oracle(&orc, 2, th_sh, 0, 1, 100u, 80u, &bs) == SSCM_OK, "reduce store");

        /* Finite lattice scales (positive, negative, or zero!) */
        double r_post[3], c_post[3];
#ifdef __CPROVER__
        r_post[0] = cbmc_lattice_scale_pow2();
        r_post[1] = 1.0;
        r_post[2] = 0.5;
        c_post[0] = cbmc_lattice_scale_q4();
        c_post[1] = cbmc_lattice_scale_pow2();
        c_post[2] = 1.0;
#else
        for (int r = 0; r < 3; r++) r_post[r] = cbmc_lattice_scale_q4();
        for (int c = 0; c < 3; c++) c_post[c] = cbmc_lattice_scale_q4();
#endif

        int64_t N_out = test_empty ? 0 : N;
        int64_t G_out = G;
        int64_t empty_rin[1] = {0};

        cbmc_built_view bv;
        cbmc_init_view(
            &bs.St, bs.src_of_stored,
            test_empty ? empty_rin : NULL, N_out, NULL, G_out,
            SSCM_VT_F64, 0, NULL, NULL, NULL, NULL, r_post, c_post, &bv
        );

        double A[CBMC_MAX_N][CBMC_MAX_G] = {{0.0}};
        uint8_t Anz[CBMC_MAX_N][CBMC_MAX_G] = {{0}};
        cbmc_oracle_eval_view(&orc, test_empty ? empty_rin : NULL, N_out, NULL, G_out, &bv.V, NULL, A, Anz);

        int nz_only = (int)cbmc_range_u32(0u, 1u);
        int64_t rnnz[3] = {0}, cnnz[3] = {0};
        double rmin[3] = {0.0}, rmax[3] = {0.0}, cmin[3] = {0.0}, cmax[3] = {0.0};

        SSCM_ASSERT(
            sscm_reduce(&bs.St, &bv.V, nz_only, 1, NULL, NULL, rnnz, rmin, rmax, NULL, NULL, cnnz, cmin, cmax) == SSCM_OK,
            "sscm_reduce minmax/nnz"
        );

        for (int64_t r = 0; r < N_out; r++) {
            int64_t en = 0;
            double emn = INFINITY, emx = -INFINITY;
            for (int64_t c = 0; c < G_out; c++) {
                double v = A[r][c];
                if (nz_only ? (v != 0.0) : (Anz[r][c] != 0u)) en++;
                if (v < emn) emn = v;
                if (v > emx) emx = v;
            }
            SSCM_ASSERT(rnnz[r] == en, "row_nnz exact");
            cbmc_assert_f64_0ulp_allow_negzero(rmin[r], emn, "row_min exact");
            cbmc_assert_f64_0ulp_allow_negzero(rmax[r], emx, "row_max exact");
        }
        for (int64_t c = 0; c < G_out; c++) {
            if (N_out == 0) {
                SSCM_ASSERT(cnnz[c] == 0 && cmin[c] == INFINITY && cmax[c] == -INFINITY, "empty axis identity");
            } else {
                int64_t en = 0;
                double emn = INFINITY, emx = -INFINITY;
                for (int64_t r = 0; r < N_out; r++) {
                    double v = A[r][c];
                    if (nz_only ? (v != 0.0) : (Anz[r][c] != 0u)) en++;
                    if (v < emn) emn = v;
                    if (v > emx) emx = v;
                }
                SSCM_ASSERT(cnnz[c] == en, "col_nnz exact");
                cbmc_assert_f64_0ulp_allow_negzero(cmin[c], emn, "col_min structural-zero-aware exact");
                cbmc_assert_f64_0ulp_allow_negzero(cmax[c], emx, "col_max structural-zero-aware exact");
            }
        }

#if (!defined(SSCM_RED_EMPTY) || SSCM_RED_EMPTY == 0) && (!defined(SSCM_RED_G) || SSCM_RED_G == 2)
        SSCM_COVER(G == 2 && !test_empty && cmin[0] == 0.0 && cmin[1] > 0.0); /* slot col + sparse clamp vs dense! */
#endif
#if (!defined(SSCM_RED_EMPTY) || SSCM_RED_EMPTY == 0) && (!defined(SSCM_RED_G) || SSCM_RED_G == 3)
        SSCM_COVER(G == 3 && !test_empty && cmax[0] == 0.0 && cmax[1] < 0.0); /* shared col + negative scale! */
#endif
#if !defined(SSCM_RED_EMPTY) || SSCM_RED_EMPTY == 1
        SSCM_COVER(test_empty != 0);
#endif
        cbmc_built_store_free(&bs);
    }
}

void harness_reduce_moments_0ulp(void) {
    /* Fixed-point `Z * 2^-6` lattice `0-ULP` proof for `row_sum, row_sumsq, col_sum, col_sumsq` */
    {
        const int64_t N = 4, G = 3;
#ifdef SSCM_TEST_TH
        unsigned th_sh = (unsigned)SSCM_TEST_TH;
        const unsigned exp_th_cov = (unsigned)SSCM_TEST_TH;
#else
        unsigned th_sh = (cbmc_range_u32(0u, 1u) == 0u) ? 0u : 2u;
        const unsigned exp_th_cov = 2u;
#endif
        cbmc_dense_oracle orc = {0};
        orc.n_rows = N;
        orc.n_cols = G;
#ifdef __CPROVER__
        orc.raw[0][0] = 1u;
        orc.raw[0][2] = cbmc_range_u32(2u, 7u);
        orc.raw[3][0] = 1u;
#else
        for (int64_t r = 0; r < N; r++) {
            for (int64_t c = 0; c < G; c++) {
                orc.raw[r][c] = (cbmc_range_u32(0u, 1u) == 0u) ? 0u : cbmc_lattice_count();
            }
        }
#endif
        cbmc_built_store bs;
        SSCM_ASSERT(cbmc_build_store_from_oracle(&orc, 2, th_sh, 1, 1, 100u, 80u, &bs) == SSCM_OK, "moments store");

        double r_post[4] = {0.0, -1.25, 0.75, 1.5};
#ifdef __CPROVER__
        r_post[0] = cbmc_lattice_scale_q4();
#else
        for (int r = 0; r < 4; r++) r_post[r] = cbmc_lattice_scale_q4();
#endif
        cbmc_built_view bv;
        cbmc_init_view(&bs.St, bs.src_of_stored, NULL, N, NULL, G, SSCM_VT_F64,
                       0, NULL, NULL, NULL, NULL, r_post, NULL, &bv);

        double A[CBMC_MAX_N][CBMC_MAX_G] = {{0.0}};
        uint8_t Anz[CBMC_MAX_N][CBMC_MAX_G] = {{0}};
        cbmc_oracle_eval_view(&orc, NULL, N, NULL, G, &bv.V, NULL, A, Anz);

        double rsum[4] = {0.0}, rssq[4] = {0.0}, csum[3] = {0.0}, cssq[3] = {0.0};
#if defined(SSCM_MOM_PART) && SSCM_MOM_PART == 1
        const int do_sum = 1, do_ssq = 0;
#elif defined(SSCM_MOM_PART) && SSCM_MOM_PART == 2
        const int do_sum = 0, do_ssq = 1;
#else
        const int do_sum = 1, do_ssq = 1;
#endif
        SSCM_ASSERT(
            sscm_reduce(
                &bs.St, &bv.V, 0, 1,
                do_sum ? rsum : NULL, do_ssq ? rssq : NULL, NULL, NULL, NULL,
                do_sum ? csum : NULL, do_ssq ? cssq : NULL, NULL, NULL, NULL
            ) == SSCM_OK,
            "sscm_reduce moments"
        );
        for (int64_t r = 0; r < N; r++) {
            double es = 0.0, eq = 0.0;
            for (int64_t c = 0; c < G; c++) {
                if (do_sum) es += A[r][c];
                if (do_ssq) eq += A[r][c] * A[r][c];
            }
            if (do_sum) cbmc_assert_f64_0ulp_allow_negzero(rsum[r], es, "row_sum 0-ULP");
            if (do_ssq) cbmc_assert_f64_0ulp_allow_negzero(rssq[r], eq, "row_sumsq 0-ULP");
        }
        for (int64_t c = 0; c < G; c++) {
            double es = 0.0, eq = 0.0;
            for (int64_t r = 0; r < N; r++) {
                if (do_sum) es += A[r][c];
                if (do_ssq) eq += A[r][c] * A[r][c];
            }
            if (do_sum) cbmc_assert_f64_0ulp_allow_negzero(csum[c], es, "col_sum 0-ULP");
            if (do_ssq) cbmc_assert_f64_0ulp_allow_negzero(cssq[c], eq, "col_sumsq 0-ULP");
        }
        SSCM_COVER(th_sh == exp_th_cov && (cssq[0] > 0.0 || csum[0] > 0.0));
        cbmc_built_store_free(&bs);
    }
}

void harness_group_reduce_4engines(void) {
    /* Exercises all `sscm_group_reduce` engines on the `Z * 2^-6` fixed-point lattice:
     *   - Mode 0: `tile_height=1, n_groups=2, G=2, out_sum only` (`slot_mem = 3*4*1*8 = 96 <= 200` -> `by_group=0` slot!)
     *   - Mode 1: `tile_height=1, n_groups=4, G=3, nnz+sum+sumsq + row_order` (`slot_mem > 200` -> `by_group=2` double + `sr_codes`!
     *             Or when compiled with `-DSSCM_GR_FORCE_BY_GROUP=0`, exercises `by_group=0` arena!)
     *   - Mode 2: `tile_height=1, n_groups=4, G=3, RAW view, out_sum only` -> `by_group=2` `can_u32` raw accumulator!
     *   - Mode 3: `tile_height=2, n_groups=3, G=3, clip_hi + codes[ro] < 0` -> `tile_height > 1` `by_group=1`! */
#ifdef SSCM_GR_MODE
    unsigned mode = (unsigned)SSCM_GR_MODE;
#else
    unsigned mode = cbmc_range_u32(0u, 3u);
#endif
#ifdef __CPROVER__
    const int64_t N = (mode == 3u) ? 5 : 3;
    int32_t K = (mode == 0u || mode == 1u) ? 2 : 3;
#else
    const int64_t N = 5;
    int32_t K = (mode == 0u) ? 2 : ((mode == 3u) ? 3 : 4);
#endif
    int64_t G = (mode == 0u) ? 2 : 3;
    unsigned th_sh = (mode == 3u) ? 1u : 0u;
    int use_ro = (mode == 1u) ? 1 : 0;

    cbmc_dense_oracle orc = {0};
    orc.n_rows = N;
    orc.n_cols = G;
#ifdef __CPROVER__
    orc.raw[0][0] = 1u;
    orc.raw[0][G - 1] = cbmc_range_u32(2u, 7u);
    orc.raw[N - 1][0] = 1u;
#else
    for (int64_t r = 0; r < N; r++) {
        for (int64_t c = 0; c < G; c++) {
            orc.raw[r][c] = (cbmc_range_u32(0u, 1u) == 0u) ? 0u : cbmc_lattice_count();
        }
    }
#endif
    cbmc_built_store bs;
    SSCM_ASSERT(cbmc_build_store_from_oracle(&orc, 2, th_sh, use_ro, 1, 100u, 80u, &bs) == SSCM_OK, "gr store");

    double r_post[5] = {0.0, -1.25, 0.75, 1.5, -0.5};
#ifdef __CPROVER__
    r_post[0] = cbmc_lattice_scale_q4();
#else
    for (int r = 0; r < 5; r++) r_post[r] = cbmc_lattice_scale_q4();
#endif
    int use_rpost = (mode == 2u) ? 0 : 1;

    cbmc_built_view bv;
    cbmc_init_view(&bs.St, bs.src_of_stored, NULL, N, NULL, G, SSCM_VT_F64,
                   0, NULL, NULL, NULL, NULL, use_rpost ? r_post : NULL, NULL, &bv);

    double A[CBMC_MAX_N][CBMC_MAX_G] = {{0.0}};
    uint8_t Anz[CBMC_MAX_N][CBMC_MAX_G] = {{0}};
    cbmc_oracle_eval_view(&orc, NULL, N, NULL, G, &bv.V, NULL, A, Anz);

    int32_t codes[5];
    for (int64_t r = 0; r < N; r++) codes[r] = cbmc_range_i32(-1, K - 1);

    double clip_arr[12];
    for (int i = 0; i < 12; i++) clip_arr[i] = (double)cbmc_range_u32(1u, 6u) * 0.5;
    int use_clip = (mode == 3u) ? 1 : 0;
    int clip_pg = (int)cbmc_range_u32(0u, 1u);

    int64_t out_nnz[16] = {0};
    double out_sum[16] = {0.0};
    double out_ssq[16] = {0.0};
    int want_all3 = (mode == 1u || mode == 3u);
#if defined(SSCM_GR_SUB) && SSCM_GR_SUB == 1
    int do_gr_nnz = want_all3, do_gr_sum = 1, do_gr_ssq = 0;
#elif defined(SSCM_GR_SUB) && SSCM_GR_SUB == 2
    int do_gr_nnz = want_all3, do_gr_sum = 0, do_gr_ssq = want_all3;
#else
    int do_gr_nnz = want_all3, do_gr_sum = 1, do_gr_ssq = want_all3;
#endif

    SSCM_ASSERT(
        sscm_group_reduce(
            &bs.St, &bv.V, codes, K,
            use_clip ? clip_arr : NULL, use_clip ? clip_pg : 0, 0, 1,
            do_gr_nnz ? out_nnz : NULL,
            do_gr_sum ? out_sum : NULL,
            do_gr_ssq ? out_ssq : NULL
        ) == SSCM_OK,
        "sscm_group_reduce"
    );

    for (int32_t g = 0; g < K; g++) {
        for (int64_t c = 0; c < G; c++) {
            int64_t en = 0;
            double es = 0.0, eq = 0.0;
            for (int64_t r = 0; r < N; r++) {
                if (codes[r] != g) continue;
                if (!Anz[r][c]) continue;
                double v = A[r][c];
                if (use_clip) {
                    double hi = clip_pg ? clip_arr[(size_t)g * (size_t)G + (size_t)c] : clip_arr[c];
                    if (v > hi) v = hi;
                }
                en++;
                if (do_gr_sum) es += v;
                if (do_gr_ssq) eq += v * v;
            }
            size_t idx = (size_t)g * (size_t)G + (size_t)c;
            if (do_gr_sum) cbmc_assert_f64_0ulp_allow_negzero(out_sum[idx], es, "group_reduce sum 0-ULP");
            if (do_gr_nnz) SSCM_ASSERT(out_nnz[idx] == en, "group_reduce nnz exact");
            if (do_gr_ssq) cbmc_assert_f64_0ulp_allow_negzero(out_ssq[idx], eq, "group_reduce sumsq 0-ULP");
        }
    }

#if !defined(SSCM_GR_MODE) || SSCM_GR_MODE == 0
    SSCM_COVER(mode == 0u);
#endif
#if !defined(SSCM_GR_MODE) || SSCM_GR_MODE == 1
    SSCM_COVER(mode == 1u && codes[0] == -1);
#endif
#if !defined(SSCM_GR_MODE) || SSCM_GR_MODE == 2
    SSCM_COVER(mode == 2u && bv.V.eval_mode == SSCM_EVAL_RAW);
#endif
#if !defined(SSCM_GR_MODE) || SSCM_GR_MODE == 3
    SSCM_COVER(mode == 3u && use_clip == 1);
#endif
    cbmc_built_store_free(&bs);
}

void harness_topn_scanners_and_packers(void) {
#if !defined(SSCM_PACK_PART) || SSCM_PACK_PART == 1 || SSCM_PACK_PART == 2 || SSCM_PACK_PART == 4
    /* 1. `sscm_row_topn`, `sscm_scan_raw`, `sscm_scan_store_subset`, `sscm_shuffle_copy`, `sscm_pack_grid_rows_core` */
    cbmc_dense_oracle orc = {0};
    orc.n_rows = 3;
    orc.n_cols = 4;
#ifdef __CPROVER__
    orc.raw[0][0] = 1u;
    orc.raw[0][2] = cbmc_range_u32(2u, 7u);
    orc.raw[0][3] = cbmc_range_u32(2u, 7u);
    orc.raw[2][1] = 1u;
#else
    for (int r = 0; r < 3; r++) {
        for (int c = 0; c < 4; c++) orc.raw[r][c] = cbmc_range_u32(0u, 7u);
    }
#endif
#if defined(SSCM_PACK_PART) && SSCM_PACK_PART == 2
    unsigned th_sh = 0u;
    const unsigned exp_pack_th_cov = 0u;
#elif defined(SSCM_TEST_TH)
    unsigned th_sh = (unsigned)SSCM_TEST_TH;
    const unsigned exp_pack_th_cov = (unsigned)SSCM_TEST_TH;
#else
    unsigned th_sh = cbmc_range_u32(0u, 1u);
    const unsigned exp_pack_th_cov = 1u;
#endif
    cbmc_built_store bs;
    SSCM_ASSERT(cbmc_build_store_from_oracle(&orc, 2, th_sh, 1, 1, 100u, 80u, &bs) == SSCM_OK, "packers store");

#if !defined(SSCM_PACK_PART) || SSCM_PACK_PART == 1
    cbmc_built_view bv;
    cbmc_init_view(&bs.St, bs.src_of_stored, NULL, 3, NULL, 4, SSCM_VT_F64,
                   0, NULL, NULL, NULL, NULL, NULL, NULL, &bv);

    /* `sscm_row_topn` */
    int32_t ns[2] = {1, 3};
    double topn_out[6] = {0.0};
    SSCM_ASSERT(sscm_row_topn(&bs.St, &bv.V, ns, 2, 1, topn_out) == SSCM_OK, "row_topn");
    for (int r = 0; r < 3; r++) {
        uint32_t row_v[4] = {orc.raw[r][0], orc.raw[r][1], orc.raw[r][2], orc.raw[r][3]};
        for (int a = 0; a < 4; a++) {
            for (int b = a + 1; b < 4; b++) {
                if (row_v[b] > row_v[a]) { uint32_t t = row_v[a]; row_v[a] = row_v[b]; row_v[b] = t; }
            }
        }
        double e1 = (double)row_v[0];
        double e3 = (double)row_v[0] + (double)row_v[1] + (double)row_v[2];
        cbmc_assert_f64_0ulp_poszero(topn_out[r * 2 + 0], e1, "row_topn n=1");
        cbmc_assert_f64_0ulp_poszero(topn_out[r * 2 + 1], e3, "row_topn n=3");
    }
#endif

#if !defined(SSCM_PACK_PART) || SSCM_PACK_PART == 4
    /* `sscm_scan_raw` (with symbolic source-column mask) */
    uint8_t cmask[4] = {1u, (uint8_t)cbmc_range_u32(0u, 1u), 1u, 0u};
    uint64_t gnnz[4] = {0}, gsum[4] = {0}, rmask_sum[3] = {0};
    double gssq[4] = {0.0};
    SSCM_ASSERT(sscm_scan_raw(&bs.St, cmask, 1, gnnz, gsum, gssq, rmask_sum) == SSCM_OK, "scan_raw");
    for (int c = 0; c < 4; c++) {
        uint64_t en = 0ULL, es = 0ULL;
        double eq = 0.0;
        for (int r = 0; r < 3; r++) {
            uint32_t v = orc.raw[r][c];
            if (v > 0u) { en++; es += v; eq += (double)v * (double)v; }
        }
        SSCM_ASSERT(gnnz[c] == en && gsum[c] == es && gssq[c] == eq, "scan_raw col stats");
    }
    for (int r = 0; r < 3; r++) {
        uint64_t er = 0ULL;
        for (int c = 0; c < 4; c++) if (cmask[c]) er += orc.raw[r][c];
        SSCM_ASSERT(rmask_sum[r] == er, "scan_raw row_mask_sum in logical row order");
    }

    /* `sscm_scan_store_subset` */
    int64_t sub_st_rows[2] = {sscm_stored_of_row_at(&bs.St, 2), sscm_stored_of_row_at(&bs.St, 0)};
    uint64_t sub_gnnz[4] = {0}, sub_gsum[4] = {0};
    double sub_gssq[4] = {0.0};
    uint32_t sub_max = 0u;
    SSCM_ASSERT(
        sscm_scan_store_subset(&bs.St, sub_st_rows, 2, NULL, ~0ULL, 1, sub_gnnz, sub_gsum, sub_gssq, &sub_max) == SSCM_OK,
        "scan_store_subset"
    );
    uint32_t exp_smax = 0u;
    for (int sid = 0; sid < 4; sid++) {
        int sc_c = bs.src_of_stored[sid];
        uint32_t v0 = orc.raw[2][sc_c], v1 = orc.raw[0][sc_c];
        uint64_t en = (uint64_t)(v0 > 0u) + (uint64_t)(v1 > 0u);
        uint64_t es = (uint64_t)v0 + (uint64_t)v1;
        if (v0 > exp_smax) exp_smax = v0;
        if (v1 > exp_smax) exp_smax = v1;
        SSCM_ASSERT(sub_gnnz[sid] == en && sub_gsum[sid] == es, "scan_store_subset stats");
    }
    SSCM_ASSERT(sub_max == exp_smax, "scan_store_subset max_val");
#endif

#if !defined(SSCM_PACK_PART) || SSCM_PACK_PART == 2
    /* `sscm_shuffle_copy` & `sscm_pack_grid_rows_core` (when `tile_height == 1`) */
    if (bs.St.L.tile_height_shift == 0u && bs.St.total_nnz > 0ULL) {
        int64_t batch_rows[2] = {2, 0};
        uint64_t p_rbo[3] = {0};
        uint32_t p_nnz[2] = {0};
        int64_t req_bytes = 0;
        /* Probe required capacity (`out_cap = 0`) */
        SSCM_ASSERT(
            sscm_pack_grid_rows_core(&bs.St, batch_rows, 2u, NULL, 0u, p_rbo, p_nnz, 1, &req_bytes) == SSCM_OK,
            "pack_grid_rows_core size query"
        );
        SSCM_ASSERT(req_bytes < 0 && (-req_bytes) >= 256 && (-req_bytes) <= 512, "negative padded byte query");
        size_t need_cap = (size_t)(-req_bytes);
        uint8_t pbuf[512] = {0};
        int64_t got_bytes = 0;
        SSCM_ASSERT(
            sscm_pack_grid_rows_core(&bs.St, batch_rows, 2u, pbuf, need_cap, p_rbo, p_nnz, 1, &got_bytes) == SSCM_OK,
            "pack_grid_rows_core pack"
        );
        SSCM_ASSERT(got_bytes == -req_bytes, "packed byte count matches query");

        /* Compare against `sscm_shuffle_copy` on the same stored rows */
        int64_t shuf_sr[2] = {sscm_stored_of_row_at(&bs.St, 2), sscm_stored_of_row_at(&bs.St, 0)};
        uint8_t sbuf[512] = {0};
        SSCM_ASSERT(
            sscm_shuffle_copy(&bs.St, bs.St.data, NULL, shuf_sr, 2, sbuf, p_rbo, 1) == SSCM_OK,
            "shuffle_copy"
        );
        if (p_rbo[2] > 0ULL) {
            SSCM_ASSERT(memcmp(pbuf, sbuf, (size_t)p_rbo[2]) == 0, "pack_grid_rows_core == shuffle_copy record bytes");
        }
    }
#endif
#endif

#if !defined(SSCM_PACK_PART) || SSCM_PACK_PART == 3
    /* 2. `sscm_pack_csr_tokens` (`-DSSCM_TOK_STK_CAP=2u` -> tests stack `nr <= 2` AND heap `nr == 4 > 2`,
     *    `rank_top in {0, 1}`, `(val desc, col_id asc)` tie-breaking, `NaN` behind non-`NaN`, and `(-1, 0.0f)` pad!) */
    {
        int64_t tip[3] = {0, 4, 5};
        /* Row 0 (4 entries > width=3 and > SSCM_TOK_STK_CAP=2!): tie at `2.0f` between col 1 & col 3 + `NAN` at col 0!
         * Row 1 (1 entry < width=3): tests `(-1, 0.0f)` tail padding! */
        int32_t tidx[5] = {0, 1, 2, 3, 2};
        float tdat[5] = {(float)NAN, 2.0f, 5.0f, 2.0f, 1.5f};
        int rank_top = (int)cbmc_range_u32(0u, 1u);
        int32_t out_ids[6] = {0};
        float out_vals[6] = {0.0f};
        int32_t out_lens[2] = {0};

        SSCM_ASSERT(
            sscm_pack_csr_tokens(2, 3, tip, tidx, tdat, rank_top, out_ids, out_vals, out_lens) == SSCM_OK,
            "pack_csr_tokens"
        );
        SSCM_ASSERT(out_lens[0] == 3 && out_lens[1] == 1, "token batch lengths min(row_nnz, width)");
        if (rank_top) {
            /* Top 3 of `{(0, NaN), (1, 2.0), (2, 5.0), (3, 2.0)}` must be `(2, 5.0), (1, 2.0), (3, 2.0)` (non-NaN ahead of NaN, col asc on tie!) */
            SSCM_ASSERT(out_ids[0] == 2 && out_vals[0] == 5.0f, "rank_top #0");
            SSCM_ASSERT(out_ids[1] == 1 && out_vals[1] == 2.0f, "rank_top #1 tie col asc");
            SSCM_ASSERT(out_ids[2] == 3 && out_vals[2] == 2.0f, "rank_top #2 tie col asc ahead of NaN");
        } else {
            SSCM_ASSERT(out_ids[0] == 0 && isnan(out_vals[0]) && out_ids[1] == 1 && out_ids[2] == 2, "rank_top=0 prefix");
        }
        /* Row 1 trailing padding slots `[1, 3)` must be `(-1, +0.0f)` */
        SSCM_ASSERT(out_ids[3] == 2 && out_vals[3] == 1.5f, "row 1 active token");
        SSCM_ASSERT(
            out_ids[4] == -1 && cbmc_f32_bits(out_vals[4]) == 0u &&
            out_ids[5] == -1 && cbmc_f32_bits(out_vals[5]) == 0u,
            "TokenBatch trailing slots padded with (-1, +0.0f)"
        );

        SSCM_COVER(rank_top == 1);
        SSCM_COVER(rank_top == 0);
    }
#endif

#if !defined(SSCM_PACK_PART) || SSCM_PACK_PART == 2
    SSCM_COVER(bs.St.L.tile_height_shift == 0u && bs.St.total_nnz > 0ULL);
#endif
#if !defined(SSCM_PACK_PART) || SSCM_PACK_PART == 1 || SSCM_PACK_PART == 4
    SSCM_COVER(bs.St.L.tile_height_shift == exp_pack_th_cov);
#endif
#if !defined(SSCM_PACK_PART) || SSCM_PACK_PART == 1 || SSCM_PACK_PART == 2 || SSCM_PACK_PART == 4
    cbmc_built_store_free(&bs);
#endif
}

#ifndef __CPROVER__
int main(void) {
    CBMC_RUN_HARNESS(harness_reduce_minmax_nnz_and_moments, 2500ULL);
    CBMC_RUN_HARNESS(harness_reduce_moments_0ulp, 2500ULL);
    CBMC_RUN_HARNESS(harness_group_reduce_4engines, 2500ULL);
    CBMC_RUN_HARNESS(harness_topn_scanners_and_packers, 2000ULL);
    return CBMC_FINISH_CONCRETE();
}
#endif
