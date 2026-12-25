/* proof_inmem_linalg.c: Phase 7 Suite 8 CBMC In-Memory Linear Algebra Proofs (§5.3)
 * Compiled with:
 *   `-DSSCM_RMM_PANEL_MAX_COLS=2 -DSSCM_RMM_PANEL_MIN_KT=2`
 *   `-DSSCM_SPA_ARRAY_MAX_K=2 -DSSCM_HASH_SPA_INIT_CAP=4u`
 *
 * Proves `0-ULP` bit-identity (`+0.0`-canonicalized) against `dense_oracle` on the proved
 * `Z * 2^-6` fixed-point lattice (`counts in 0..7`, `s1, s2, w in {-7..7} * 0.25`) across:
 *   - `harness_scaled_matmul_range`: full-scale and subnormal-boundary binary64 products in both directions.
 *   1. `harness_matmul_f32_f64`: `sscm_matmul` (`OK_F32` & `OK_F64`, strided `ldd, ldy`, `tile_height in {1, 4}`).
 *   2. `harness_rmatmul_4engines`: all 4 `sscm_rmatmul` engines (1-panel `Z_seg`, 2-panel `sscm_rmm_tape`,
 *      `tile_height=4` `sscm_rmatmul_tr_fast`, and `!fast_gt1` `has_dup_cols` fallback).
 *   3. `harness_sparse_spmm_and_gram`: `sscm_matmul_sparse`, `rmatmul_sparse`, and `sscm_gram_csr`.
 *   4. `harness_spgemm_array_and_hash_spa`: `sscm_matmul_sparse_csr` & `rmatmul_sparse_csr` across both
 *      `use_array_spa == 1` (`ncols=2`) and `use_array_spa == 0` (`ncols=9`, hash collisions + `4 -> 8`
 *      `sscm_hash_spa_grow`, exact zero-cancellation filtering, catching `SSCM_CANARY_BUG_11`!).
 *   5. `harness_linalg_ieee754_ub_and_nan`: `2 x 3` unconstrained IEEE-754 UB / `NaN` / stride-padding pass.
 */
#ifndef SSCM_RMM_PANEL_MAX_COLS
#define SSCM_RMM_PANEL_MAX_COLS 2
#endif
#ifndef SSCM_RMM_PANEL_MIN_KT
#define SSCM_RMM_PANEL_MIN_KT 2
#endif
#ifndef SSCM_SPA_ARRAY_MAX_K
#define SSCM_SPA_ARRAY_MAX_K 2
#endif
#ifndef SSCM_HASH_SPA_INIT_CAP
#define SSCM_HASH_SPA_INIT_CAP 4u
#endif
#ifndef SSCM_FORCE_SCALAR
#define SSCM_FORCE_SCALAR 1
#endif
#ifndef SSCM_VERIFY_SEQ
#define SSCM_VERIFY_SEQ 1
#endif

#include "cbmc_preinclude.h"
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

void harness_matmul_f32_f64(void);
void harness_scaled_matmul_range(void);
void harness_rmatmul_4engines(void);
void harness_sparse_spmm_and_gram(void);
void harness_spgemm_array_and_hash_spa(void);
void harness_linalg_ieee754_ub_and_nan(void);

static void gen_lattice_store_and_view(
    int64_t N, int64_t G, unsigned th_sh, int use_ro, int force_dup_cols,
    uint8_t vt,
    cbmc_dense_oracle *orc,
    cbmc_built_store *bs,
    cbmc_built_view *bv,
    double r_post[CBMC_MAX_N],
    double c_post[CBMC_MAX_G],
    int64_t cin_buf[CBMC_MAX_G],
    double view_mat[CBMC_MAX_N][CBMC_MAX_G],
    uint8_t view_nz[CBMC_MAX_N][CBMC_MAX_G]
) {
    *orc = (cbmc_dense_oracle){0};
    orc->n_rows = N;
    orc->n_cols = G;
#ifdef __CPROVER__
    /* 3 representative active coordinates with deterministic non-zero structure & symbolic counts:
     *   - (0, 0) = 1 (`count == 1` `acc1` path) & (0, G - 1) in 2..7 (`count >= 2` `gt1` path in same row!)
     *   - (N - 1, 0) = 1 (`H.all_ones == 1` fast path + unaligned `tile_height=4` tail row, while middle rows/cols test structural 0!) */
    orc->raw[0][0] = 1u;
    if (G > 1) orc->raw[0][G - 1] = cbmc_range_u32(2u, 7u);
    if (N > 1) orc->raw[N - 1][0] = 1u;
#else
    for (int64_t r = 0; r < N; r++) {
        for (int64_t c = 0; c < G; c++) {
            orc->raw[r][c] = (cbmc_range_u32(0u, 2u) == 0u) ? 0u : cbmc_lattice_count();
        }
    }
#endif
    int rc = cbmc_build_store_from_oracle(orc, 2, th_sh, use_ro, 1, 100u, 80u, bs);
    SSCM_ASSERT(rc == SSCM_OK, "build lattice store");

    int64_t G_out = G;
    const int64_t *cin_ptr = NULL;
    if (force_dup_cols && G >= 2) {
        for (int64_t c = 0; c < G; c++) cin_buf[c] = c;
        cin_buf[G - 1] = 0; /* duplicate col 0! */
        cin_ptr = cin_buf;
    }

#ifdef __CPROVER__
#ifdef SSCM_SCALE_MODE
    unsigned scale_mode = (unsigned)SSCM_SCALE_MODE; /* 0=RAW, 1=r_post LUT, 2=per-entry c_post */
#else
    unsigned scale_mode = cbmc_range_u32(0u, 2u); /* 0=RAW, 1=r_post LUT, 2=per-entry c_post */
#endif
    int use_r = (scale_mode == 1u);
    int use_c = (scale_mode == 2u);
    static const double fix_rp[5] = {1.0, -0.5, 2.0, -1.0, 1.5};
    static const double fix_cp[6] = {1.0, 2.0, -0.5, 1.5, -1.0, 0.5};
    for (int64_t r = 0; r < N; r++) r_post[r] = fix_rp[r];
    for (int64_t c = 0; c < G_out; c++) c_post[c] = fix_cp[c];
    r_post[0] = cbmc_lattice_scale_pow2();
    c_post[0] = cbmc_lattice_scale_pow2();
#else
    int use_r = (int)cbmc_range_u32(0u, 1u);
    int use_c = (int)cbmc_range_u32(0u, 1u);
    for (int64_t r = 0; r < N; r++) r_post[r] = cbmc_lattice_scale_q4();
    for (int64_t c = 0; c < G_out; c++) c_post[c] = cbmc_lattice_scale_q4();
#endif

    cbmc_init_view(
        &bs->St, bs->src_of_stored,
        NULL, N, cin_ptr, G_out, vt,
        0, NULL, NULL, NULL, NULL,
        use_r ? r_post : NULL,
        use_c ? c_post : NULL,
        bv
    );
#ifdef __CPROVER__
    if (force_dup_cols && G >= 2) {
        SSCM_ASSERT(bv->V.has_dup_cols == 1u, "force_dup_cols sets has_dup_cols == 1");
        bv->V.has_dup_cols = 1u;
    }
#endif
    cbmc_oracle_eval_view(orc, NULL, N, cin_ptr, G_out, &bv->V, NULL, view_mat, view_nz);
}

static double cbmc_in_band_f64(unsigned exp_lo, unsigned exp_hi) {
#ifdef __CPROVER__
    double x = nondet_double();
    SSCM_ASSUME(sscm_f64_zero_or_exp_in(x, exp_lo, exp_hi));
    return x;
#else
    uint64_t r = cbmc_rng_next();
    if ((r & 15ULL) == 0ULL) return ((r >> 4) & 1ULL) ? -0.0 : 0.0;
    unsigned span = exp_hi - exp_lo + 1u;
    unsigned bexp = exp_lo + (unsigned)((r >> 5) % span);
    if ((r & 7ULL) == 1ULL) bexp = exp_lo;
    else if ((r & 7ULL) == 2ULL) bexp = exp_hi;
    uint64_t sign = ((r >> 3) & 1ULL) << 63;
    uint64_t frac = (r >> 11) & 0x000FFFFFFFFFFFFFULL;
    uint64_t bits = sign | ((uint64_t)bexp << 52) | frac;
    double out = 0.0;
    memcpy(&out, &bits, sizeof(out));
    return out;
#endif
}

/* Test production accumulation order and symbolic in-band `[2^-450, 2^450]` IEEE-754 binary64
 * finiteness outside the small fixed-point lattice on a `2 x 3` store whose Row 0 has mixed counts
 * `{1, 2, 1}` (`m = 3`, exercising BOTH `count == 1` `acc1` and `count >= 2` `gt1` in the same row)
 * and Row 1 has `{1, 1, 0}` (`H.all_ones == 1`). */
void harness_scaled_matmul_range(void) {
    cbmc_dense_oracle orc = {0};
    orc.n_rows = 2;
    orc.n_cols = 3;
    orc.raw[0][0] = 1u;
    orc.raw[0][1] = 2u;
    orc.raw[0][2] = 1u;
    orc.raw[1][0] = 1u;
    orc.raw[1][1] = 1u;
    orc.raw[1][2] = 0u;

    cbmc_built_store bs;
    SSCM_ASSERT(cbmc_build_store_from_oracle(&orc, 1, 0u, 0, 1, 100u, 80u, &bs) == SSCM_OK,
                "Build a 2x3 single-tile store with mixed counts {1, 2, 1}");

    /* 0: overflow summing unscaled RHS (`wst_in_band == 0`, `factor_w1 == 0`),
     * 1: overflow pre-scaling RHS (`c * d = 2 * 2^1023 = Inf`, `cpost_in_wst == 0`, `per_entry == 1`),
     * 2: overflow before final column scale (`per_entry == 1`),
     * 3: underflow pre-scaling RHS (`c * d = 2^-512 * 2^-1022 = 0`, `per_entry == 1`),
     * 4: symbolic in-band `[2^-450, 2^450]` fast path (`wst_in_band == 1`, `factor_w1 == 1`, mixed `{1, 2, 1}`),
     * 5: symbolic factored-`c_post` in-band fast path (`cpost_in_wst == 1`, `cpost_in_epilogue == 1`). */
    uint32_t mode = cbmc_range_u32(0u, 5u);
    double rp[2] = {0.0, 0.0};
    double cp[3] = {1.0, 1.0, 1.0};
    double rhs_fwd[3] = {0.0, 0.0, 0.0};
    double rhs_tr[2] = {0.0, 0.0};
    int use_cpost = (mode != 0u && mode != 4u);

    if (mode <= 3u) {
        double r = (mode == 0u || mode == 1u) ? 0.125 : (mode == 2u ? 1.0 : 0x1p512);
        double c = (mode == 1u) ? 2.0 : (mode == 2u ? 0.125 : (mode == 3u ? 0x1p-512 : 1.0));
        double d = (mode == 3u) ? 0x1p-1022 : 0x1p1023;
        rp[0] = rp[1] = r;
        cp[0] = cp[1] = cp[2] = c;
        rhs_fwd[0] = rhs_fwd[1] = rhs_fwd[2] = d;
        rhs_tr[0] = rhs_tr[1] = d;
    } else if (mode == 4u) {
        rp[0] = cbmc_in_band_f64(1023u - 450u, 1023u + 450u);
        rp[1] = cbmc_in_band_f64(1023u - 450u, 1023u + 450u);
        rhs_fwd[0] = cbmc_in_band_f64(1023u - 450u, 1023u + 450u);
        rhs_fwd[1] = cbmc_in_band_f64(1023u - 450u, 1023u + 450u);
        rhs_fwd[2] = cbmc_in_band_f64(1023u - 450u, 1023u + 450u);
        rhs_tr[0] = cbmc_in_band_f64(1023u - 450u, 1023u + 450u);
        rhs_tr[1] = cbmc_in_band_f64(1023u - 450u, 1023u + 450u);
    } else {
        rp[0] = cbmc_in_band_f64(1023u - 300u, 1023u + 268u);
        rp[1] = cbmc_in_band_f64(1023u - 300u, 1023u + 268u);
        cp[0] = cbmc_in_band_f64(1023u - 200u, 1023u + 200u);
        cp[1] = cbmc_in_band_f64(1023u - 200u, 1023u + 200u);
        cp[2] = cbmc_in_band_f64(1023u - 200u, 1023u + 200u);
        rhs_fwd[0] = cbmc_in_band_f64(1023u - 250u, 1023u + 250u);
        rhs_fwd[1] = cbmc_in_band_f64(1023u - 250u, 1023u + 250u);
        rhs_fwd[2] = cbmc_in_band_f64(1023u - 250u, 1023u + 250u);
        rhs_tr[0] = cbmc_in_band_f64(1023u - 350u, 1023u + 350u);
        rhs_tr[1] = cbmc_in_band_f64(1023u - 350u, 1023u + 350u);
    }

    double y[2] = {0.0, 0.0};
    double z[3] = {0.0, 0.0, 0.0};
    cbmc_built_view bv;
    cbmc_init_view(&bs.St, bs.src_of_stored, NULL, 2, NULL, 3, SSCM_VT_F64,
                   0, NULL, NULL, NULL, NULL, rp, use_cpost ? cp : NULL, &bv);
    SSCM_ASSERT(sscm_matmul(&bs.St, &bv.V, rhs_fwd, 1, 1, SSCM_OK_F64, 1, y, 1) == SSCM_OK, "Forward product");
    SSCM_ASSERT(sscm_rmatmul(&bs.St, &bv.V, rhs_tr, 1, 1, SSCM_OK_F64, 1, z, 1) == SSCM_OK, "Transpose product");

    if (mode <= 3u) {
        double unit = (mode == 3u) ? 0x1p-1022 : ((mode == 1u) ? 0x1p1021 : 0x1p1020);
        SSCM_ASSERT(y[0] == 4.0 * unit && y[1] == 2.0 * unit,
                    "Scale each entry before multiplying and summing on mixed {1, 2, 1} row");
        SSCM_ASSERT(z[0] == 2.0 * unit && z[1] == 3.0 * unit && z[2] == 1.0 * unit,
                    "Transpose uses the same scaled values on mixed {1, 2, 1} row");
    } else {
        SSCM_ASSERT(isfinite(y[0]) && isfinite(y[1]),
                    "Symbolic in-band [2^-450, 2^450] forward matmul on mixed {1, 2, 1} stays finite");
        SSCM_ASSERT(isfinite(z[0]) && isfinite(z[1]) && isfinite(z[2]),
                    "Symbolic in-band transpose rmatmul on mixed {1, 2, 1} stays finite");
    }

    SSCM_COVER(mode == 0u);
    SSCM_COVER(mode == 1u);
    SSCM_COVER(mode == 2u);
    SSCM_COVER(mode == 3u);
    SSCM_COVER(mode == 4u && rhs_fwd[0] > 0.0 && rhs_fwd[1] < 0.0);
    SSCM_COVER(mode == 5u && cp[1] != 0.0);
    cbmc_built_store_free(&bs);
}

void harness_matmul_f32_f64(void) {
#ifdef SSCM_MM_TH
    unsigned th_sh = (unsigned)SSCM_MM_TH;
#else
    unsigned th_sh = (cbmc_range_u32(0u, 1u) == 0u) ? 0u : 2u; /* tile_height in {1, 4} */
#endif
#ifdef __CPROVER__
    int64_t N = (th_sh == 2u) ? 5 : 2;
    int64_t G = 3;
#else
    int64_t N = (int64_t)cbmc_range_u32(1u, 5u);
    int64_t G = (int64_t)cbmc_range_u32(1u, 5u);
#endif
#ifdef SSCM_MM_DUP
    int force_dup = (int)(SSCM_MM_DUP);
#else
    int force_dup = (int)cbmc_range_u32(0u, 1u);
#endif
#ifdef SSCM_MM_F32
    int is_f32 = SSCM_MM_F32;
#else
    int is_f32 = (int)cbmc_range_u32(0u, 1u);
#endif
#ifdef __CPROVER__
    int use_ro = (!is_f32 && th_sh == 2u && !force_dup) ? 1 : 0;
#else
    int use_ro = (int)cbmc_range_u32(0u, 1u);
#endif
#ifdef SSCM_MM_NCOLS
    int ncols = (int)(SSCM_MM_NCOLS);
#elif defined(__CPROVER__)
    int ncols = (!is_f32 && th_sh == 0u) ? ((cbmc_range_u32(0u, 1u) == 0u) ? 2 : 5) : 2;
#else
    static const int ncols_opts[3] = {1, 3, 5};
    int ncols = ncols_opts[cbmc_range_u32(0u, 2u)];
#endif
    int64_t ldd = (int64_t)ncols + 1;
    int64_t ldy = (int64_t)ncols + 2;

    cbmc_dense_oracle orc;
    cbmc_built_store bs;
    cbmc_built_view bv;
    double r_post[CBMC_MAX_N], c_post[CBMC_MAX_G];
    int64_t cin_buf[CBMC_MAX_G];
    double A[CBMC_MAX_N][CBMC_MAX_G];
    uint8_t Anz[CBMC_MAX_N][CBMC_MAX_G];

    gen_lattice_store_and_view(
        N, G, th_sh, use_ro, force_dup,
        is_f32 ? SSCM_VT_F32 : SSCM_VT_F64,
        &orc, &bs, &bv, r_post, c_post, cin_buf, A, Anz
    );

    if (!is_f32) {
        double D[CBMC_MAX_G * 7] = {0.0};
        double Y[CBMC_MAX_N * 8];
        for (size_t i = 0u; i < CBMC_MAX_N * 8u; i++) Y[i] = -777.0;
#ifdef __CPROVER__
        for (int64_t k = 0; k < G; k++) {
            for (int j = 0; j < ncols; j++) D[k * ldd + j] = (double)(((k * 3 + j) % 5) - 2) * 0.5;
        }
        D[0 * ldd + 0] = cbmc_lattice_scale_q4();
        D[(G - 1) * ldd + 0] = cbmc_lattice_scale_pow2();
#else
        for (int64_t k = 0; k < G; k++) {
            for (int j = 0; j < ncols; j++) D[k * ldd + j] = cbmc_lattice_scale_q4();
        }
#endif
        SSCM_ASSERT(sscm_matmul(&bs.St, &bv.V, D, ldd, ncols, SSCM_OK_F64, 1, Y, ldy) == SSCM_OK, "matmul f64");
        for (int64_t r = 0; r < N; r++) {
            for (int j = 0; j < ncols; j++) {
                double ref = 0.0;
                for (int64_t k = 0; k < G; k++) ref += A[r][k] * D[k * ldd + j];
                if (ref == 0.0) ref = 0.0;
                cbmc_assert_f64_0ulp_allow_negzero(Y[r * ldy + j], ref, "matmul f64 0-ULP lattice identity");
            }
            SSCM_ASSERT(Y[r * ldy + ncols] == -777.0 && Y[r * ldy + ncols + 1] == -777.0, "matmul f64 stride pad intact");
        }
    } else {
        float D[CBMC_MAX_G * 7] = {0.0f};
        float Y[CBMC_MAX_N * 8];
        for (size_t i = 0u; i < CBMC_MAX_N * 8u; i++) Y[i] = -777.0f;
#ifdef __CPROVER__
        for (int64_t k = 0; k < G; k++) {
            for (int j = 0; j < ncols; j++) D[k * ldd + j] = (float)(((k * 3 + j) % 5) - 2) * 0.5f;
        }
        D[0 * ldd + 0] = cbmc_lattice_scale_q4_f32();
        D[(G - 1) * ldd + 0] = (float)cbmc_lattice_scale_pow2();
#else
        for (int64_t k = 0; k < G; k++) {
            for (int j = 0; j < ncols; j++) D[k * ldd + j] = cbmc_lattice_scale_q4_f32();
        }
#endif
        SSCM_ASSERT(sscm_matmul(&bs.St, &bv.V, D, ldd, ncols, SSCM_OK_F32, 1, Y, ldy) == SSCM_OK, "matmul f32");
        for (int64_t r = 0; r < N; r++) {
            for (int j = 0; j < ncols; j++) {
                float ref = 0.0f;
                for (int64_t k = 0; k < G; k++) ref += (float)A[r][k] * D[k * ldd + j];
                if (ref == 0.0f) ref = 0.0f;
                cbmc_assert_f32_0ulp_allow_negzero(Y[r * ldy + j], ref, "matmul f32 0-ULP lattice identity");
            }
            SSCM_ASSERT(Y[r * ldy + ncols] == -777.0f, "matmul f32 stride pad intact");
        }
    }

#if (!defined(SSCM_MM_F32) || (SSCM_MM_F32 == 0 && (!defined(SSCM_MM_TH) || SSCM_MM_TH == 0))) && (!defined(SSCM_MM_NCOLS) || SSCM_MM_NCOLS == 5)
    SSCM_COVER(!is_f32 && th_sh == 0u && ncols == 5);
#endif
#if !defined(SSCM_MM_F32) || (SSCM_MM_F32 == 1 && (!defined(SSCM_MM_TH) || SSCM_MM_TH == 2))
    SSCM_COVER(is_f32 && th_sh == 2u);
#endif
#if !defined(SSCM_MM_DUP) || SSCM_MM_DUP == 1
    SSCM_COVER(bv.V.has_dup_cols == 1u);
#endif
#if !defined(SSCM_MM_DUP) || SSCM_MM_DUP == 0
    SSCM_COVER(bv.V.has_dup_cols == 0u && bs.St.total_nnz > 0ULL);
#endif
    cbmc_built_store_free(&bs);
}

void harness_rmatmul_4engines(void) {
    /* Select one of the 4 `sscm_rmatmul` engines:
     *   0 = 1-panel `Z_seg` (`tile_height=1, ncols=2 <= SSCM_RMM_PANEL_MAX_COLS=2, !has_dup_cols`)
     *   1 = 2-panel `sscm_rmm_tape` (`tile_height=1, ncols=4 > SSCM_RMM_PANEL_MAX_COLS=2, !has_dup_cols`)
     *   2 = `tile_height=4` 3-phase bucket scatter `sscm_rmatmul_tr_fast` (`!has_dup_cols`)
     *   3 = `!fast_gt1` fallback (`has_dup_cols == 1`) */
#ifdef SSCM_RMM_ENG
    unsigned eng = (unsigned)SSCM_RMM_ENG;
#else
    unsigned eng = cbmc_range_u32(0u, 3u);
#endif
    unsigned th_sh = (eng == 2u) ? 2u : 0u;
    int force_dup = (eng == 3u) ? 1 : 0;
    int ncols = (eng == 1u) ? 4 : 2;
#ifdef SSCM_RMM_F32
    int is_f32 = SSCM_RMM_F32;
#else
    int is_f32 = (int)cbmc_range_u32(0u, 1u);
#endif
#ifdef __CPROVER__
    int64_t N = (eng == 2u) ? 5 : 3;
    int64_t G = (eng == 2u) ? 4 : 3;
#else
    int64_t N = 5;
    int64_t G = 4;
#endif
    int64_t ldu = (int64_t)ncols + 1;
    int64_t ldz = (int64_t)ncols + 1;

    cbmc_dense_oracle orc;
    cbmc_built_store bs;
    cbmc_built_view bv;
    double r_post[CBMC_MAX_N], c_post[CBMC_MAX_G];
    int64_t cin_buf[CBMC_MAX_G];
    double A[CBMC_MAX_N][CBMC_MAX_G];
    uint8_t Anz[CBMC_MAX_N][CBMC_MAX_G];

#ifdef __CPROVER__
    int rmm_ro = (eng == 3u) ? 1 : 0;
#else
    int rmm_ro = (int)cbmc_range_u32(0u, 1u);
#endif
    gen_lattice_store_and_view(
        N, G, th_sh, rmm_ro, force_dup,
        SSCM_VT_F64,
        &orc, &bs, &bv, r_post, c_post, cin_buf, A, Anz
    );

    if (!is_f32) {
        double U_mat[CBMC_MAX_N * 6] = {0.0};
        double Z[CBMC_MAX_G * 6];
        for (size_t i = 0u; i < CBMC_MAX_G * 6u; i++) Z[i] = -555.0;
#ifdef __CPROVER__
        for (int64_t r = 0; r < N; r++) {
            for (int j = 0; j < ncols; j++) U_mat[r * ldu + j] = (double)(((r * 3 + j) % 5) - 2) * 0.5;
        }
        U_mat[0 * ldu + 0] = cbmc_lattice_scale_q4();
        U_mat[(N - 1) * ldu + 0] = cbmc_lattice_scale_pow2();
#else
        for (int64_t r = 0; r < N; r++) {
            for (int j = 0; j < ncols; j++) U_mat[r * ldu + j] = cbmc_lattice_scale_q4();
        }
#endif
        SSCM_ASSERT(sscm_rmatmul(&bs.St, &bv.V, U_mat, ldu, ncols, SSCM_OK_F64, 1, Z, ldz) == SSCM_OK, "rmatmul f64");
        for (int64_t c = 0; c < G; c++) {
            for (int j = 0; j < ncols; j++) {
                double ref = 0.0;
                for (int64_t r = 0; r < N; r++) ref += A[r][c] * U_mat[r * ldu + j];
                cbmc_assert_f64_0ulp_allow_negzero(Z[c * ldz + j], ref, "rmatmul f64 0-ULP lattice identity");
            }
            SSCM_ASSERT(Z[c * ldz + ncols] == -555.0, "rmatmul f64 stride pad intact");
        }
    } else {
        float U_mat[CBMC_MAX_N * 6] = {0.0f};
        float Z[CBMC_MAX_G * 6];
        for (size_t i = 0u; i < CBMC_MAX_G * 6u; i++) Z[i] = -555.0f;
#ifdef __CPROVER__
        for (int64_t r = 0; r < N; r++) {
            for (int j = 0; j < ncols; j++) U_mat[r * ldu + j] = (float)(((r * 3 + j) % 5) - 2) * 0.5f;
        }
        U_mat[0 * ldu + 0] = cbmc_lattice_scale_q4_f32();
        U_mat[(N - 1) * ldu + 0] = (float)cbmc_lattice_scale_pow2();
#else
        for (int64_t r = 0; r < N; r++) {
            for (int j = 0; j < ncols; j++) U_mat[r * ldu + j] = cbmc_lattice_scale_q4_f32();
        }
#endif
        SSCM_ASSERT(sscm_rmatmul(&bs.St, &bv.V, U_mat, ldu, ncols, SSCM_OK_F32, 1, Z, ldz) == SSCM_OK, "rmatmul f32");
        for (int64_t c = 0; c < G; c++) {
            for (int j = 0; j < ncols; j++) {
                float ref = 0.0f;
                for (int64_t r = 0; r < N; r++) ref += (float)A[r][c] * U_mat[r * ldu + j];
                cbmc_assert_f32_0ulp_allow_negzero(Z[c * ldz + j], ref, "rmatmul f32 0-ULP lattice identity");
            }
            SSCM_ASSERT(Z[c * ldz + ncols] == -555.0f, "rmatmul f32 stride pad intact");
        }
    }

#if !defined(SSCM_RMM_ENG) || SSCM_RMM_ENG == 0
    SSCM_COVER(eng == 0u);
#endif
#if !defined(SSCM_RMM_ENG) || SSCM_RMM_ENG == 1
    SSCM_COVER(eng == 1u && bs.St.total_nnz > 0ULL);
#endif
#if !defined(SSCM_RMM_ENG) || SSCM_RMM_ENG == 2
    SSCM_COVER(eng == 2u && bs.St.L.tile_height_shift == 2u);
#endif
#if !defined(SSCM_RMM_ENG) || SSCM_RMM_ENG == 3
    SSCM_COVER(eng == 3u && bv.V.has_dup_cols == 1u);
#endif
    cbmc_built_store_free(&bs);
}

void harness_sparse_spmm_and_gram(void) {
    const int64_t N = 3;
    const int64_t G = 4;
#ifdef SSCM_TEST_TH
    unsigned th_sh = (unsigned)SSCM_TEST_TH;
#else
    unsigned th_sh = (cbmc_range_u32(0u, 1u) == 0u) ? 0u : 2u;
#endif

    cbmc_dense_oracle orc;
    cbmc_built_store bs;
    cbmc_built_view bv;
    double r_post[CBMC_MAX_N], c_post[CBMC_MAX_G];
    int64_t cin_buf[CBMC_MAX_G];
    double A[CBMC_MAX_N][CBMC_MAX_G];
    uint8_t Anz[CBMC_MAX_N][CBMC_MAX_G];

    gen_lattice_store_and_view(
        N, G, th_sh, 0, 0, SSCM_VT_F64,
        &orc, &bs, &bv, r_post, c_post, cin_buf, A, Anz
    );

#if !defined(SSCM_SPMM_PART) || SSCM_SPMM_PART == 1
    /* Right sparse operand W (`G x 3`) for `sscm_matmul_sparse` */
    {
        const int ncols = 3;
        double W[4][3] = {{0.0}};
        int64_t wip[5] = {0};
        int32_t widx[12] = {0};
        double wdat[12] = {0.0};
        int64_t wnnz = 0;
#ifdef __CPROVER__
        W[0][0] = cbmc_lattice_scale_q4();
        W[0][2] = 0.75;
        W[3][0] = cbmc_lattice_scale_pow2();
        for (int64_t k = 0; k < G; k++) {
            for (int j = 0; j < ncols; j++) {
                if (W[k][j] != 0.0) {
                    widx[wnnz] = j;
                    wdat[wnnz] = W[k][j];
                    wnnz++;
                }
            }
            wip[k + 1] = wnnz;
        }
#else
        for (int64_t k = 0; k < G; k++) {
            for (int j = 0; j < ncols; j++) {
                if (cbmc_range_u32(0u, 1u) == 1u) {
                    double v = cbmc_lattice_scale_q4();
                    if (v != 0.0) {
                        W[k][j] = v;
                        widx[wnnz] = j;
                        wdat[wnnz] = v;
                        wnnz++;
                    }
                }
            }
            wip[k + 1] = wnnz;
        }
#endif
        double Y[3 * 4] = {0.0};
        SSCM_ASSERT(
            sscm_matmul_sparse(&bs.St, &bv.V, wip, widx, wdat, wnnz, ncols, SSCM_OK_F64, 1, Y, 4) == SSCM_OK,
            "matmul_sparse"
        );
        for (int64_t r = 0; r < N; r++) {
            for (int j = 0; j < ncols; j++) {
                double ref = 0.0;
                for (int64_t k = 0; k < G; k++) ref += A[r][k] * W[k][j];
                cbmc_assert_f64_0ulp_allow_negzero(Y[r * 4 + j], ref, "matmul_sparse 0-ULP");
            }
        }
    }
#endif

#if !defined(SSCM_SPMM_PART) || SSCM_SPMM_PART == 2
    /* Left sparse operand L (`2 x N`) for `rmatmul_sparse` (`sscm_rspgemm_item_dispatch(..., is_csr_out=0)`) */
    {
        const int64_t M_w = 2;
        double LW[2][3] = {{0.0}};
        int64_t lip[3] = {0};
        int32_t lidx[6] = {0};
        double ldat[6] = {0.0};
        int64_t lnnz = 0;
#ifdef __CPROVER__
        LW[0][0] = cbmc_lattice_scale_q4();
        LW[0][2] = cbmc_lattice_scale_pow2();
        LW[1][0] = -0.5;
        for (int64_t i = 0; i < M_w; i++) {
            for (int64_t r = 0; r < N; r++) {
                if (LW[i][r] != 0.0) {
                    lidx[lnnz] = (int32_t)r;
                    ldat[lnnz] = LW[i][r];
                    lnnz++;
                }
            }
            lip[i + 1] = lnnz;
        }
#else
        for (int64_t i = 0; i < M_w; i++) {
            for (int64_t r = 0; r < N; r++) {
                if (cbmc_range_u32(0u, 1u) == 1u) {
                    double v = cbmc_lattice_scale_q4();
                    if (v != 0.0) {
                        LW[i][r] = v;
                        lidx[lnnz] = (int32_t)r;
                        ldat[lnnz] = v;
                        lnnz++;
                    }
                }
            }
            lip[i + 1] = lnnz;
        }
#endif
        double Y[2 * 5] = {0.0};
        SSCM_ASSERT(
            sscm_rspgemm_item_dispatch(
                &bs.St, &bv.V, M_w, lip, lidx, ldat, lnnz, SSCM_OK_F64, 0, 1,
                Y, 5, NULL, NULL, NULL, NULL, NULL, NULL
            ) == SSCM_OK,
            "rmatmul_sparse"
        );
        for (int64_t i = 0; i < M_w; i++) {
            for (int64_t c = 0; c < G; c++) {
                double ref = 0.0;
                for (int64_t r = 0; r < N; r++) ref += LW[i][r] * A[r][c];
                cbmc_assert_f64_0ulp_allow_negzero(Y[i * 5 + c], ref, "rmatmul_sparse 0-ULP");
            }
        }
    }
#endif

    int gram_f32_cov = 0;
    int64_t gram_nnz_cov = (int64_t)bs.St.total_nnz;
#if !defined(SSCM_SPMM_PART) || SSCM_SPMM_PART == 3
    /* `sscm_gram_csr` (`A^T @ A`) on lattice CSR (`is_f32 in {0, 1}`) */
    {
        int64_t gip[4] = {0};
        int32_t gidx[12] = {0};
        double gdat64[12] = {0.0};
        float gdat32[12] = {0.0f};
        int64_t gnnz = 0;
        for (int64_t r = 0; r < N; r++) {
            for (int64_t c = 0; c < G; c++) {
                if (A[r][c] != 0.0) {
                    gidx[gnnz] = (int32_t)c;
                    gdat64[gnnz] = A[r][c];
                    gdat32[gnnz] = (float)A[r][c];
                    gnnz++;
                }
            }
            gip[r + 1] = gnnz;
        }
#ifdef SSCM_GRAM_F32
        int is_f32 = SSCM_GRAM_F32;
#else
        int is_f32 = (int)cbmc_range_u32(0u, 1u);
#endif
        double gram[16] = {0.0};
        SSCM_ASSERT(
            sscm_gram_csr(N, (int32_t)G, gip, gidx, is_f32 ? (const void *)gdat32 : (const void *)gdat64,
                          is_f32, 1, gram) == SSCM_OK,
            "gram_csr"
        );
        for (int64_t i = 0; i < G; i++) {
            for (int64_t j = 0; j < G; j++) {
                double ref = 0.0;
                for (int64_t r = 0; r < N; r++) ref += A[r][i] * A[r][j];
                cbmc_assert_f64_0ulp_allow_negzero(gram[i * G + j], ref, "gram_csr 0-ULP");
                cbmc_assert_f64_0ulp_allow_negzero(gram[i * G + j], gram[j * G + i], "gram_csr symmetry");
            }
        }
        gram_f32_cov = is_f32;
        gram_nnz_cov = gnnz;
    }
#endif
#if !defined(SSCM_GRAM_F32) || SSCM_GRAM_F32 == 0
    SSCM_COVER(gram_f32_cov == 0 && gram_nnz_cov > 0);
#endif
#if (!defined(SSCM_SPMM_PART) || SSCM_SPMM_PART == 3) && (!defined(SSCM_GRAM_F32) || SSCM_GRAM_F32 == 1)
    SSCM_COVER(gram_f32_cov == 1 && gram_nnz_cov > 0);
#endif

    cbmc_built_store_free(&bs);
}

void harness_spgemm_array_and_hash_spa(void) {
    /* Tests BOTH `use_array_spa == 1` (`ncols = 2 <= SSCM_SPA_ARRAY_MAX_K=2`) AND
     * `use_array_spa == 0` (`ncols = 9 > 2`, `SSCM_HASH_SPA_INIT_CAP=4u`):
     * In hash-SPA mode, `col = 0` and `col = 8` collide mod 4 AND mod 8 (`(col * 2654435761u) & 7 == 0`),
     * triggering `4 -> 8` `sscm_hash_spa_grow` (`+1` linear rehash) followed by repeated `col = 8` accumulation
     * (deterministically catching `SSCM_CANARY_BUG_11`'s `h = (h + 2u) & mask` probe bug!),
     * plus exact zero-cancellation filtering! */
#ifdef SSCM_SPGEMM_HASH
    int use_hash = SSCM_SPGEMM_HASH;
#else
    int use_hash = (int)cbmc_range_u32(0u, 1u);
#endif
#ifdef SSCM_TEST_TH
    unsigned th_sh = (unsigned)SSCM_TEST_TH;
#else
    unsigned th_sh = (cbmc_range_u32(0u, 1u) == 0u) ? 0u : 2u;
#endif

    cbmc_dense_oracle orc = {0};
    orc.n_rows = 2;
    orc.n_cols = 3;
#ifdef __CPROVER__
    orc.raw[0][0] = 1u;
    orc.raw[0][1] = cbmc_range_u32(2u, 3u);
    orc.raw[0][2] = 1u; /* enables exact cancellation test when W[0,c] == -W[2,c]! */
    orc.raw[1][0] = 0u;
    orc.raw[1][2] = use_hash ? 0u : cbmc_range_u32(2u, 3u);
#else
    orc.raw[0][0] = cbmc_range_u32(1u, 3u);
    orc.raw[0][1] = cbmc_range_u32(1u, 3u);
    orc.raw[0][2] = orc.raw[0][0]; /* enables exact cancellation test when W[0,c] == -W[2,c]! */
    orc.raw[1][0] = cbmc_range_u32(0u, 3u);
    orc.raw[1][2] = cbmc_range_u32(1u, 3u);
#endif

    cbmc_built_store bs;
    int spg_perm = (SSCM_CBMC_MODE && use_hash) ? 0 : 1;
    SSCM_ASSERT(cbmc_build_store_from_oracle(&orc, 2, th_sh, 0, spg_perm, 100u, 80u, &bs) == SSCM_OK, "build spgemm store");

    cbmc_built_view bv;
    cbmc_init_view(&bs.St, bs.src_of_stored, NULL, 2, NULL, 3, SSCM_VT_F64,
                   0, NULL, NULL, NULL, NULL, NULL, NULL, &bv);

    int32_t ncols = use_hash ? 9 : 2;
    int64_t W_flat[27] = {0};
    double W[27] = {0.0};
    (void)W_flat;
    if (!use_hash) {
        W[0 * 9 + 0] = 1.25;
        W[0 * 9 + 1] = cbmc_lattice_scale_q4();
        W[1 * 9 + 1] = cbmc_lattice_scale_q4();
        W[2 * 9 + 0] = -1.25; /* exact cancellation on row 0 col 0 (`A[0,0]*1.25 + A[0,2]*(-1.25) == 0`)! */
    } else {
        /* Force `4 -> 8` `sscm_hash_spa_grow` (`(1 + 1) * 2 >= 4` on 2nd distinct key!) AND `0 == 8 (mod 8)`
         * hash collision + repeat accumulation regardless of stored-column permutation (`{0, 1, 2}` or `{2, 0, 1}`):
         * both `k = 0` and `k = 2` insert `{col 0, col 8}` (`wnnz == 5`), so `col = 0` always takes slot 0,
         * `col = 8` takes slot 1 after `4 -> 8` grow, and the second visit to `col = 8` MUST probe `+1` to slot 1! */
        W[0 * 9 + 0] = 1.0;
        W[0 * 9 + 8] = SSCM_CBMC_MODE ? ((cbmc_range_u32(0u, 1u) != 0u) ? 0.75 : 1.25) : cbmc_lattice_pos_scale_q4();
        W[1 * 9 + 2] = SSCM_CBMC_MODE ? 0.0 : -0.75;
        W[2 * 9 + 0] = 0.25;
        W[2 * 9 + 8] = SSCM_CBMC_MODE ? 0.5 : cbmc_lattice_pos_scale_q4();
    }

    int64_t wip[4] = {0};
    int32_t widx[27] = {0};
    double wdat[27] = {0.0};
    int64_t wnnz = 0;
    for (int k = 0; k < 3; k++) {
        for (int32_t j = 0; j < ncols; j++) {
            if (W[k * 9 + j] != 0.0) {
                widx[wnnz] = j;
                wdat[wnnz] = W[k * 9 + j];
                wnnz++;
            }
        }
        wip[k + 1] = wnnz;
    }

    double got_r0_c0 = 0.0;
    int64_t r_nnz_cov = 0;
#if !defined(SSCM_SPGEMM_DIR) || SSCM_SPGEMM_DIR == 0
    int64_t out_ip[3] = {0};
    void *out_idx_buf = NULL;
    uint8_t *out_dat_buf = NULL;
    size_t idx_bytes = 0u, dat_bytes = 0u;
    int is_i64 = 0;

    SSCM_ASSERT(
        sscm_matmul_sparse_csr(
            &bs.St, &bv.V, wip, widx, wdat, wnnz, ncols, SSCM_OK_F64, 1,
            out_ip, &out_idx_buf, &idx_bytes, &is_i64, &out_dat_buf, &dat_bytes
        ) == SSCM_OK,
        "matmul_sparse_csr"
    );
    SSCM_ASSERT(is_i64 == 0, "int32 output indices");

    const int32_t *oidx = (const int32_t *)out_idx_buf;
    const double *odat = (const double *)out_dat_buf;
    double got_mat[18] = {0.0};
    for (int64_t r = 0; r < 2; r++) {
        int32_t prev_c = -1;
        for (int64_t p = out_ip[r]; p < out_ip[r + 1]; p++) {
            int32_t c = oidx[p];
            SSCM_ASSERT(c >= 0 && c < ncols && c > prev_c, "SpGEMM CSR columns must be strictly ascending (no duplicates!)");
            SSCM_ASSERT(odat[p] != 0.0 && cbmc_f64_bits(odat[p]) != 0x8000000000000000ULL, "SpGEMM strips exact zeros");
            prev_c = c;
            got_mat[r * 9 + c] = odat[p];
        }
        for (int32_t j = 0; j < ncols; j++) {
            double ref = 0.0;
            for (int k = 0; k < 3; k++) {
                if (W[k * 9 + j] != 0.0) ref += (double)orc.raw[r][k] * W[k * 9 + j];
            }
            cbmc_assert_f64_0ulp_poszero(got_mat[r * 9 + j], ref, "SpGEMM 0-ULP lattice identity");
        }
    }
    got_r0_c0 = got_mat[0];
    free(out_idx_buf);
    free(out_dat_buf);
#endif

#if !defined(SSCM_SPGEMM_DIR) || SSCM_SPGEMM_DIR == 1
    /* Left `rmatmul_sparse_csr` (`sscm_rspgemm_item_dispatch(..., is_csr_out=1)`):
     * Build a view with `G_out = ncols` (`2` for array SPA, `5` with duplicate cols for hash SPA!) */
    {
        int64_t cin5[5] = {0, 1, 2, 0, 1};
        int64_t g_left = use_hash ? 5 : 2;
        cbmc_built_view lbv;
        cbmc_init_view(&bs.St, bs.src_of_stored, NULL, 2, cin5, g_left, SSCM_VT_F64,
                       0, NULL, NULL, NULL, NULL, NULL, NULL, &lbv);

        int64_t lip[2] = {0, 2};
        int32_t lidx[2] = {0, 1};
        double ldat[2] = {1.0, 0.5};
        int64_t ro_ip[2] = {0};
        void *ro_idx = NULL;
        uint8_t *ro_dat = NULL;
        size_t r_ib = 0u, r_db = 0u;
        int r_i64 = 0;
        SSCM_ASSERT(
            sscm_rspgemm_item_dispatch(
                &bs.St, &lbv.V, 1, lip, lidx, ldat, 2, SSCM_OK_F64, 1, 1,
                NULL, 0, ro_ip, &ro_idx, &r_ib, &r_i64, &ro_dat, &r_db
            ) == SSCM_OK,
            "rmatmul_sparse_csr"
        );
        const int32_t *rci = (const int32_t *)ro_idx;
        const double *rcd = (const double *)ro_dat;
        double rgot[5] = {0.0};
        int32_t prev_c = -1;
        for (int64_t p = ro_ip[0]; p < ro_ip[1]; p++) {
            SSCM_ASSERT(rci[p] > prev_c && rci[p] < g_left && rcd[p] != 0.0, "rmatmul_sparse_csr strictly ascending nz");
            prev_c = rci[p];
            rgot[rci[p]] = rcd[p];
        }
        for (int64_t c = 0; c < g_left; c++) {
            double ref = 1.0 * (double)orc.raw[0][cin5[c]] + 0.5 * (double)orc.raw[1][cin5[c]];
            cbmc_assert_f64_0ulp_poszero(rgot[c], ref, "rmatmul_sparse_csr 0-ULP");
        }
        r_nnz_cov = ro_ip[1];
        free(ro_idx);
        free(ro_dat);
    }
#endif

#if (!defined(SSCM_SPGEMM_DIR) || SSCM_SPGEMM_DIR == 0) && (!defined(SSCM_SPGEMM_HASH) || SSCM_SPGEMM_HASH == 0)
    SSCM_COVER(!use_hash && got_r0_c0 == 0.0); /* right SpGEMM array SPA + exact zero cancellation */
#endif
#if (!defined(SSCM_SPGEMM_DIR) || SSCM_SPGEMM_DIR == 1) && (!defined(SSCM_SPGEMM_HASH) || SSCM_SPGEMM_HASH == 0)
    SSCM_COVER(!use_hash && r_nnz_cov > 0);    /* left rmatmul_sparse_csr array SPA */
#endif
#if (!defined(SSCM_SPGEMM_HASH) || SSCM_SPGEMM_HASH == 1) && (!defined(SSCM_TEST_TH) || SSCM_TEST_TH == 0)
    SSCM_COVER(use_hash && th_sh == 0u);           /* hash SPA + 4 -> 8 grow + collision */
#endif
#if (!defined(SSCM_SPGEMM_HASH) || SSCM_SPGEMM_HASH == 1) && (!defined(SSCM_TEST_TH) || SSCM_TEST_TH == 2)
    SSCM_COVER(use_hash && th_sh == 2u);           /* hash SPA on tile_height=4 */
#endif
    cbmc_built_store_free(&bs);
}

void harness_linalg_ieee754_ub_and_nan(void) {
    /* `2 x 3` unconstrained IEEE-754 pass (`NaN`, `+-Inf`, `-0.0`, subnormals) proving zero UB,
     * intact strided padding sentinels, and IEEE-754 `NaN` propagation! */
    cbmc_dense_oracle orc = {0};
    orc.n_rows = 2;
    orc.n_cols = 3;
    orc.raw[0][0] = 1u;
    orc.raw[0][2] = 2u;
    orc.raw[1][1] = 3u;

    cbmc_built_store bs;
    SSCM_ASSERT(cbmc_build_store_from_oracle(&orc, 1, 0u, 0, 1, 100u, 80u, &bs) == SSCM_OK, "build ieee store");

    double r_post[2] = {nondet_double(), nondet_double()};
    double c_post[3] = {nondet_double(), 1.0, 1.0};
    cbmc_built_view bv;
    cbmc_init_view(&bs.St, bs.src_of_stored, NULL, 2, NULL, 3, SSCM_VT_F64,
                   0, NULL, NULL, NULL, NULL, r_post, c_post, &bv);

    const uint64_t pad_sentinel = 0x7FE123456789ABCDULL;
    double s_val = 0.0;
    memcpy(&s_val, &pad_sentinel, sizeof(s_val));

    double D[3 * 4] = {0.0};
    double Y[2 * 4];
    for (int i = 0; i < 8; i++) Y[i] = s_val;
    for (int k = 0; k < 3; k++) {
        D[k * 4 + 0] = nondet_double();
        D[k * 4 + 1] = nondet_double();
        D[k * 4 + 2] = s_val;
        D[k * 4 + 3] = s_val;
    }

    SSCM_ASSERT(sscm_matmul(&bs.St, &bv.V, D, 4, 2, SSCM_OK_F64, 1, Y, 4) == SSCM_OK, "ieee754 matmul UB-free");
    for (int r = 0; r < 2; r++) {
        SSCM_ASSERT(
            cbmc_f64_bits(Y[r * 4 + 2]) == pad_sentinel && cbmc_f64_bits(Y[r * 4 + 3]) == pad_sentinel,
            "strided output padding columns [ncols..ldy) must never be touched"
        );
    }
    /* Row 1 has single nonzero at col 1 (`c_post[1] = 1.0, count = 3`): if `r_post[1]` is finite != 0 and `D[1,0]` is NaN, `Y[1,0]` is NaN */
    if (isfinite(r_post[1]) && r_post[1] != 0.0 && isnan(D[1 * 4 + 0])) {
        SSCM_ASSERT(isnan(Y[1 * 4 + 0]), "NaN in dense operand propagates to output");
    }

    SSCM_COVER(isnan(D[1 * 4 + 0]) && isfinite(r_post[1]) && r_post[1] != 0.0);
    SSCM_COVER(!isfinite(r_post[0]));
    cbmc_built_store_free(&bs);
}

#ifndef __CPROVER__
int main(void) {
    CBMC_RUN_HARNESS(harness_matmul_f32_f64, 2000ULL);
    CBMC_RUN_HARNESS(harness_scaled_matmul_range, 64ULL);
    CBMC_RUN_HARNESS(harness_rmatmul_4engines, 2000ULL);
    CBMC_RUN_HARNESS(harness_sparse_spmm_and_gram, 1500ULL);
    CBMC_RUN_HARNESS(harness_spgemm_array_and_hash_spa, 2000ULL);
    CBMC_RUN_HARNESS(harness_linalg_ieee754_ub_and_nan, 3000ULL);
    return CBMC_FINISH_CONCRETE();
}
#endif
