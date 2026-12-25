/* proof_scan_and_val_eval.c: Phase 3 Level 1e CBMC proofs (§5.1.6)
 *   1. `harness_scan_csr_rollback`: `sscm_scan_csr_chunk` across both `use_slot_hist == 1` (`G <= 3`)
 *      and `use_slot_hist == 0` (`G == 4`, via `-DSSCM_HIST_SLOT_MAX_BYTES=240u`), unsorted/duplicate/zero
 *      rows, and negative/non-int/NaN/overflow/OOB-col rejection across all 11 input dtypes
 *      (catches `SSCM_CANARY_BUG_7`!).
 *   2. `harness_dedup_uint32`: full-width duplicate addition and transition to the next column.
 *   3. `harness_val_eval_4tier_parity`: `0-ULP` bit-identity and `-0.0 -> +0.0` canonicalization across
 *      all 4 `val_eval.h` evaluation tiers (`SSCM_EVAL_RAW`, 64-entry `< 64` `SSCM_EVAL_LUT`,
 *      hybrid `< 64` + `>= 64` outlier splitter, and `SSCM_EVAL_INLINE`, including `is_scale_log1p`).
 */
#ifndef SSCM_HIST_SLOT_MAX_BYTES
#define SSCM_HIST_SLOT_MAX_BYTES 240u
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

void harness_scan_csr_rollback(void);
void harness_dedup_uint32(void);
void harness_val_eval_4tier_parity(void);
void harness_val_eval_col_w1_parity(void);
void harness_vmath_fastpath_identities(void);

/* A valid running total and the next count can each span all 32 bits.
 * Include a subsequent column to check that flushing a sum preserves its key
 * and leaves the next count independent. No source-dtype restriction here. */
void harness_dedup_uint32(void) {
    uint32_t a = nondet_u32(), b = nondet_u32(), next = nondet_u32();
    const uint64_t key = 1ULL << 32;
    const uint64_t other = (2ULL << 32) | next;
    uint64_t kv[] = {key | a, key | b, other};
    uint32_t n = 0;
    uint64_t sum = (uint64_t)a + (uint64_t)b;
    int rc = sscm_dedup_kv64(kv, 3u, &n);

    SSCM_ASSERT(rc == (sum > UINT32_MAX ? SSCM_EOVERFLOW : SSCM_OK),
                "Duplicate addition rejects exactly the sums outside uint32");
    if (rc == SSCM_OK) {
        SSCM_ASSERT(n == 2u && kv[0] == (key | sum) && kv[1] == other,
                    "Duplicate addition preserves both columns and exact counts");
    }
    SSCM_COVER(a <= 255u && b <= 255u && sum > 255u);
    SSCM_COVER(sum == UINT32_MAX);
    SSCM_COVER(sum > UINT32_MAX);
}

static void pack_int_input(int kind, const int64_t *raw_i, int n, void *dst) {
    for (int i = 0; i < n; i++) {
        int64_t v = raw_i[i];
        switch (kind) {
        case SSCM_IN_I32:  ((int32_t *)dst)[i] = (int32_t)v; break;
        case SSCM_IN_U32:  ((uint32_t *)dst)[i] = (uint32_t)v; break;
        case SSCM_IN_I64:  ((int64_t *)dst)[i] = v; break;
        case SSCM_IN_U64:  ((uint64_t *)dst)[i] = (uint64_t)v; break;
        case SSCM_IN_I16:  ((int16_t *)dst)[i] = (int16_t)v; break;
        case SSCM_IN_U16:  ((uint16_t *)dst)[i] = (uint16_t)v; break;
        case SSCM_IN_I8:   ((int8_t *)dst)[i] = (int8_t)v; break;
        case SSCM_IN_U8:
        case SSCM_IN_BOOL: ((uint8_t *)dst)[i] = (uint8_t)v; break;
        default: break;
        }
    }
}

static void pack_float_input(int kind, const double *raw_v, int n, void *dst) {
    for (int i = 0; i < n; i++) {
        double v = raw_v[i];
        if (kind == SSCM_IN_F32) ((float *)dst)[i] = (float)v;
        else ((double *)dst)[i] = v;
    }
}

void harness_scan_csr_rollback(void) {
    /* `G = 3` -> `3 * 3 * 8 * 3 = 216 <= 240` (`use_slot_hist == 1`);
     * `G = 4` -> `3 * 4 * 8 * 3 = 288 > 240`  (`use_slot_hist == 0`, or `3 * 4 * 8 * 2 = 192` if no csumsq,
     * so we keep `SSCM_HIST_SLOT_MAX_BYTES=240u` when `want_csumsq=1` and `160u` when `want_csumsq=0`?
     * Even simpler: when `G = 4` and `want_csumsq = 0`, `3 * 4 * 8 * 2 = 192 <= 240`, so use `G = 6` (`3 * 6 * 8 * 2 = 288 > 240`)
     * OR pass `SSCM_HIST_SLOT_MAX_BYTES=150u` (`G=3, n_arrs=2 -> 144 <= 150`; `G=4, n_arrs=2 -> 192 > 150`)!
     * Wait: with `SSCM_HIST_SLOT_MAX_BYTES=240u`, at `G=3, want_csumsq=1`: `3*3*8*3 = 216 <= 240` (`use_slot_hist==1`),
     * and at `G=4, want_csumsq=1`: `3*4*8*3 = 288 > 240` (`use_slot_hist==0`), while at `want_csumsq=0`,
     * `G=3` (`144 <= 240` -> `use_slot_hist==1`) and `G=6` (`288 > 240` -> `use_slot_hist==0`)!
     * Better yet: set `SSCM_HIST_SLOT_MAX_BYTES` via `extra_defines` (`150u` for `want_csumsq=0` so `G=3 -> 144 <= 150`
     * is `use_slot_hist==1` and `G=4 -> 192 > 150` is `use_slot_hist==0`!). */
    const int64_t nrows = 2;
#if defined(SSCM_SCAN_PART) && (SSCM_SCAN_PART == 1 || SSCM_SCAN_PART == 3 || SSCM_SCAN_PART == 5)
    const int32_t G = 3;
#elif defined(SSCM_SCAN_PART) && (SSCM_SCAN_PART == 2 || SSCM_SCAN_PART == 4 || SSCM_SCAN_PART == 6)
    const int32_t G = 4;
#else
    int32_t G = (int32_t)cbmc_range_u32(3u, 4u);
#endif

#if defined(SSCM_SCAN_PART) && (SSCM_SCAN_PART == 1 || SSCM_SCAN_PART == 2)
    static const int int_kinds[9] = {
        SSCM_IN_I32, SSCM_IN_U32, SSCM_IN_I64, SSCM_IN_U64,
        SSCM_IN_I16, SSCM_IN_U16, SSCM_IN_I8, SSCM_IN_U8, SSCM_IN_BOOL
    };
    int kind = int_kinds[cbmc_range_u32(0u, 8u)];
    const int want_csumsq = 0;
#elif defined(SSCM_SCAN_PART) && (SSCM_SCAN_PART == 3 || SSCM_SCAN_PART == 4)
    const int kind = SSCM_IN_F32;
    const int want_csumsq = 1;
#elif defined(SSCM_SCAN_PART) && (SSCM_SCAN_PART == 5 || SSCM_SCAN_PART == 6)
    const int kind = SSCM_IN_F64;
    const int want_csumsq = 1;
#else
    int kind = (int)cbmc_range_u32(0u, 10u);
    const int want_csumsq = 1;
#endif
    int is_flt = (kind == SSCM_IN_F32 || kind == SSCM_IN_F64);
#ifdef SSCM_SCAN_IP64
    int ip_i64 = SSCM_SCAN_IP64;
#else
    int ip_i64 = (int)cbmc_range_u32(0u, 1u);
#endif
#ifdef SSCM_SCAN_IDX64
    int idx_i64 = SSCM_SCAN_IDX64;
#else
    int idx_i64 = (int)cbmc_range_u32(0u, 1u);
#endif

    int32_t ip32[3] = {0, 1, 4};
    int64_t ip64[3] = {0, 1, 4};
    int32_t idx32[4];
    int64_t idx64[4];
    int64_t raw_i64[4] = {0, 0, 0, 0};
    double raw_flt[4] = {0.0, 0.0, 0.0, 0.0};

    idx32[0] = (int32_t)cbmc_range_u32(0u, (uint32_t)(G - 1));
    uint32_t v0_u = cbmc_range_u32(1u, 5u);
    raw_i64[0] = (int64_t)v0_u;

    int32_t c_first = (int32_t)cbmc_range_u32(1u, (uint32_t)(G - 1));
    idx32[1] = c_first;
    uint32_t v1_u = cbmc_range_u32(1u, 7u);
    raw_i64[1] = (int64_t)v1_u;

#if defined(SSCM_SCAN_SCEN_MODE) && SSCM_SCAN_SCEN_MODE == 1
    unsigned scenario = 0u;
#elif defined(SSCM_SCAN_SCEN_MODE) && SSCM_SCAN_SCEN_MODE == 2
    unsigned scenario = cbmc_range_u32(1u, 4u);
#else
    unsigned scenario = cbmc_range_u32(0u, 4u);
#endif
    int expect_rc = SSCM_OK;

    if (scenario == 1u && (kind == SSCM_IN_I32 || kind == SSCM_IN_I64 || kind == SSCM_IN_F32 ||
                           kind == SSCM_IN_F64 || kind == SSCM_IN_I16 || kind == SSCM_IN_I8)) {
        idx32[2] = c_first;
        raw_i64[2] = -3;
        raw_flt[2] = -3.0;
        idx32[3] = 0;
        raw_i64[3] = 1;
        raw_flt[3] = 1.0;
        expect_rc = SSCM_ENEG;
    } else if (scenario == 2u && is_flt) {
        idx32[2] = 0;
        raw_flt[2] = (cbmc_range_u32(0u, 1u) == 0u) ? 1.5 : (double)NAN;
        idx32[3] = 0;
        raw_flt[3] = 1.0;
        expect_rc = SSCM_ENONINT;
    } else if (scenario == 3u && (kind == SSCM_IN_U32 || kind == SSCM_IN_U64 ||
                                  kind == SSCM_IN_I64 || kind == SSCM_IN_F64)) {
        if (kind == SSCM_IN_U32) {
            raw_i64[1] = 3000000000LL;
            idx32[2] = c_first;
            raw_i64[2] = 2000000000LL;
            idx32[3] = 0;
            raw_i64[3] = 1;
        } else {
            idx32[2] = c_first;
            raw_i64[2] = 5000000000LL;
            raw_flt[2] = 5000000000.0;
            idx32[3] = 0;
            raw_i64[3] = 1;
            raw_flt[3] = 1.0;
        }
        expect_rc = SSCM_EOVERFLOW;
    } else if (scenario == 4u) {
        idx32[2] = G;
        raw_i64[2] = 2;
        raw_flt[2] = 2.0;
        idx32[3] = 0;
        raw_i64[3] = 1;
        raw_flt[3] = 1.0;
        expect_rc = SSCM_EINVAL;
    } else {
        idx32[2] = (int32_t)cbmc_range_u32(0u, (uint32_t)(c_first - 1));
        raw_i64[2] = (int64_t)cbmc_range_u32(0u, 6u);
        idx32[3] = (cbmc_range_u32(0u, 1u) == 0u) ? c_first : idx32[2];
        raw_i64[3] = (int64_t)cbmc_range_u32(0u, 6u);
        if (kind == SSCM_IN_BOOL) {
            for (int i = 0; i < 4; i++) raw_i64[i] = (raw_i64[i] > 0) ? 1 : 0;
        }
        expect_rc = SSCM_OK;
    }

    if (is_flt) {
        raw_flt[0] = (double)raw_i64[0];
        raw_flt[1] = (double)raw_i64[1];
        if (expect_rc == SSCM_OK) {
            raw_flt[2] = (double)raw_i64[2];
            raw_flt[3] = (double)raw_i64[3];
        }
    }

    for (int i = 0; i < 4; i++) idx64[i] = (int64_t)idx32[i];

    int32_t d_i32[4] = {0};
    uint32_t d_u32[4] = {0};
    int64_t d_i64[4] = {0};
    uint64_t d_u64[4] = {0};
    int16_t d_i16[4] = {0};
    uint16_t d_u16[4] = {0};
    int8_t d_i8[4] = {0};
    uint8_t d_u8[4] = {0};
    float d_f32[4] = {0.0f};
    double d_f64[4] = {0.0};
    const void *data_ptr = d_u32;
    if (is_flt) {
        if (kind == SSCM_IN_F32) {
            pack_float_input(kind, raw_flt, 4, d_f32);
            data_ptr = d_f32;
        } else {
            pack_float_input(kind, raw_flt, 4, d_f64);
            data_ptr = d_f64;
        }
    } else {
        switch (kind) {
        case SSCM_IN_I32:  pack_int_input(kind, raw_i64, 4, d_i32); data_ptr = d_i32; break;
        case SSCM_IN_U32:  pack_int_input(kind, raw_i64, 4, d_u32); data_ptr = d_u32; break;
        case SSCM_IN_I64:  pack_int_input(kind, raw_i64, 4, d_i64); data_ptr = d_i64; break;
        case SSCM_IN_U64:  pack_int_input(kind, raw_i64, 4, d_u64); data_ptr = d_u64; break;
        case SSCM_IN_I16:  pack_int_input(kind, raw_i64, 4, d_i16); data_ptr = d_i16; break;
        case SSCM_IN_U16:  pack_int_input(kind, raw_i64, 4, d_u16); data_ptr = d_u16; break;
        case SSCM_IN_I8:   pack_int_input(kind, raw_i64, 4, d_i8);  data_ptr = d_i8;  break;
        default:           pack_int_input(kind, raw_i64, 4, d_u8);  data_ptr = d_u8;  break;
        }
    }

    uint64_t base_cnnz[4] = {10ULL, 20ULL, 30ULL, 40ULL};
    uint64_t base_csum[4] = {100ULL, 200ULL, 300ULL, 400ULL};
    double base_csumsq[4] = {1000.0, 2000.0, 3000.0, 4000.0};

    uint64_t got_cnnz[4] = {0}, got_csum[4] = {0};
    double got_csumsq[4] = {0.0};
    memcpy(got_cnnz, base_cnnz, sizeof(base_cnnz));
    memcpy(got_csum, base_csum, sizeof(base_csum));
    if (want_csumsq) memcpy(got_csumsq, base_csumsq, sizeof(base_csumsq));
    uint32_t got_rnnz[2] = {99u, 99u};
    uint64_t got_rsum[2] = {99ULL, 99ULL};
    uint32_t got_max = 2u;

    int rc = sscm_scan_csr_chunk(
        nrows, G, 4,
        ip_i64 ? (const void *)ip64 : (const void *)ip32, ip_i64,
        idx_i64 ? (const void *)idx64 : (const void *)idx32, idx_i64,
        data_ptr, kind, 1,
        got_rnnz, got_rsum, got_cnnz, got_csum, want_csumsq ? got_csumsq : NULL, &got_max
    );

    SSCM_ASSERT(rc == expect_rc, "sscm_scan_csr_chunk return code matches specification");

    if (expect_rc == SSCM_OK) {
        uint64_t mat[2][4] = {{0}};
        for (int r = 0; r < 2; r++) {
            for (int p = ip32[r]; p < ip32[r + 1]; p++) {
                uint32_t vp = (uint32_t)raw_i64[p];
                mat[r][idx32[p]] += vp;
            }
        }
        uint32_t exp_max = 2u;
        uint64_t exp_cnnz[4] = {0}, exp_csum[4] = {0};
        double exp_csumsq[4] = {0.0};
        memcpy(exp_cnnz, base_cnnz, sizeof(base_cnnz));
        memcpy(exp_csum, base_csum, sizeof(base_csum));
        if (want_csumsq) memcpy(exp_csumsq, base_csumsq, sizeof(base_csumsq));

        for (int r = 0; r < 2; r++) {
            uint32_t rn = 0u;
            uint64_t rs = 0ULL;
            for (int32_t c = 0; c < G; c++) {
                uint64_t v = mat[r][c];
                if (v > 0ULL) {
                    rn++;
                    rs += v;
                    if ((uint32_t)v > exp_max) exp_max = (uint32_t)v;
                    exp_cnnz[c]++;
                    exp_csum[c] += v;
                    if (want_csumsq) exp_csumsq[c] += (double)v * (double)v;
                }
            }
            SSCM_ASSERT(got_rnnz[r] == rn && got_rsum[r] == rs, "row nnz & sum match canonicalized row");
        }
        SSCM_ASSERT(got_max == exp_max, "accum_max_val matches canonicalized max");
        for (int32_t c = 0; c < G; c++) {
            SSCM_ASSERT(got_cnnz[c] == exp_cnnz[c], "col_nnz matches canonicalized counts (zero rollback residue!)");
            SSCM_ASSERT(got_csum[c] == exp_csum[c], "col_sum matches canonicalized sums (zero rollback residue!)");
            if (want_csumsq) SSCM_ASSERT(got_csumsq[c] == exp_csumsq[c], "col_sumsq matches canonicalized sumsq");
        }
    } else {
        if (G == 3) {
            for (int32_t c = 0; c < G; c++) {
                SSCM_ASSERT(
                    got_cnnz[c] == base_cnnz[c] && got_csum[c] == base_csum[c],
                    "slot-histogram error leaves zero residue in accum_col_*"
                );
                if (want_csumsq) SSCM_ASSERT(got_csumsq[c] == base_csumsq[c], "slot-hist csumsq intact");
            }
        } else {
            uint64_t r0_v = (uint64_t)(uint32_t)raw_i64[0];
            int32_t r0_c = idx32[0];
            for (int32_t c = 0; c < G; c++) {
                uint64_t exp_n = base_cnnz[c] + ((c == r0_c && r0_v > 0ULL) ? 1ULL : 0ULL);
                uint64_t exp_s = base_csum[c] + ((c == r0_c) ? r0_v : 0ULL);
                SSCM_ASSERT(
                    got_cnnz[c] == exp_n && got_csum[c] == exp_s,
                    "shared-histogram rollback removes 100% of failing row's optimistic entries"
                );
                if (want_csumsq) {
                    /* `loc_gsumsq` lives in per-thread scratch and only merges into `shared_csumsq` when `!ctx->err` */
                    SSCM_ASSERT(got_csumsq[c] == base_csumsq[c], "shared-hist loc_gsumsq leaves zero residue on error");
                }
            }
        }
    }

#if !defined(SSCM_SCAN_PART) || SSCM_SCAN_PART == 1 || ((SSCM_SCAN_PART == 3 || SSCM_SCAN_PART == 5) && defined(SSCM_SCAN_SCEN_MODE) && SSCM_SCAN_SCEN_MODE == 1)
    SSCM_COVER(G == 3 && expect_rc == SSCM_OK);  /* use_slot_hist == 1 */
#endif
#if !defined(SSCM_SCAN_PART) || SSCM_SCAN_PART == 1
    SSCM_COVER(expect_rc == SSCM_ENEG);
    SSCM_COVER(expect_rc == SSCM_EOVERFLOW);
#endif
#if !defined(SSCM_SCAN_PART) || SSCM_SCAN_PART == 2 || ((SSCM_SCAN_PART == 4 || SSCM_SCAN_PART == 6) && defined(SSCM_SCAN_SCEN_MODE) && SSCM_SCAN_SCEN_MODE == 1)
    SSCM_COVER(G == 4 && expect_rc == SSCM_OK);  /* use_slot_hist == 0 */
#endif
#if !defined(SSCM_SCAN_PART) || SSCM_SCAN_PART == 2
    SSCM_COVER(G == 4 && expect_rc == SSCM_EINVAL);
#endif
#if !defined(SSCM_SCAN_PART) || ((SSCM_SCAN_PART >= 3) && (!defined(SSCM_SCAN_SCEN_MODE) || SSCM_SCAN_SCEN_MODE == 2))
    SSCM_COVER(expect_rc == SSCM_ENONINT);
#endif
}

/* Independent standalone op-by-op Layer-1 reference interpreter: evaluates the raw caller pipeline
 * specification `(nops, op_codes, op_args, op_args2, op_vecs, r_post, c_post, vt)` directly without
 * touching `sscm_view` (`sscm_init_view_eval`), `sscm_eval_core_only`, `sscm_int_cast_f64`, or `sscm_finish_vt`. */
static uint64_t standalone_ref_f64_mod_u64(double v) {
    uint64_t bits = cbmc_f64_bits(v);
    unsigned bexp = (unsigned)((bits >> 52) & 0x7FFULL);
    if (bexp < 1023u || bexp == 2047u) return 0ULL;
    unsigned e = bexp - 1023u;
    if (e >= 116u) return 0ULL;
    uint64_t sig = (1ULL << 52) | (bits & 0x000FFFFFFFFFFFFFULL);
    uint64_t mag = (e <= 52u) ? (sig >> (52u - e)) : (sig << (e - 52u));
    return (bits >> 63) ? (0ULL - mag) : mag;
}

static double standalone_ref_int_cast_f64(double v, int mode, int keep_tc64) {
    if (mode == 9) return (double)(float)v;
    uint64_t u = standalone_ref_f64_mod_u64(v);
    switch (mode) {
    case 1: return (double)(int8_t)(uint8_t)u;
    case 2: return (double)(uint8_t)u;
    case 3: return (double)(int16_t)(uint16_t)u;
    case 4: return (double)(uint16_t)u;
    case 5: return (double)(int32_t)(uint32_t)u;
    case 6: return (double)(uint32_t)u;
    case 7: return (double)(int64_t)u;
    default:
        return (keep_tc64 && u >= 9223372036854775808ULL) ? (double)(int64_t)u : (double)u;
    }
}

static double standalone_ref_apply_op(
    int32_t code,
    double a,
    double a2,
    const double *vec,
    int is_last_op,
    int has_dup_cols,
    int use_rpost,
    int use_cpost,
    uint8_t vt,
    int64_t ro,
    int32_t co,
    int32_t sid,
    double v
) {
    switch (code) {
    case SSCM_OP_ROWMUL:
        return v * vec[ro];
    case SSCM_OP_COLMUL:
        return v * (has_dup_cols ? vec[co] : vec[sid]);
    case SSCM_OP_MUL:
        return v * a;
    case SSCM_OP_LOG1P: {
        double y = vmath_scalar_log1p_f64(v);
        if (a == 2.0) y *= 1.442695040888963407359924681001892137;
        else if (a == 10.0) y *= 0.434294481903251827651128918916605082;
        return y;
    }
    case SSCM_OP_EXPM1: {
        double x_in = v;
        if (a == 2.0) x_in *= 0.693147180559945309417232121458176568;
        else if (a == 10.0) x_in *= 2.302585092994045684017991454684364208;
        return vmath_scalar_expm1_f64(x_in);
    }
    case SSCM_OP_SQRT:
        return sqrt(v);
    case SSCM_OP_ASINH:
        return vmath_scalar_asinh_f64(v);
    case SSCM_OP_POW:
        return vmath_scalar_pow_f64(v, a);
    case SSCM_OP_CLIP: {
        double y = (v < a) ? a : v;
        return (y > a2) ? a2 : y;
    }
    case SSCM_OP_GT: {
        double thr = (vec != NULL) ? vec[ro] : a;
        return (v > thr) ? 1.0 : 0.0;
    }
    case SSCM_OP_ABS:
        return fabs(v);
    case SSCM_OP_SIGN:
        return (v > 0.0) ? 1.0 : ((v < 0.0) ? -1.0 : 0.0);
    case SSCM_OP_FLOOR:
        return floor(v);
    case SSCM_OP_CEIL:
        return ceil(v);
    case SSCM_OP_RINT:
        return rint(v);
    case SSCM_OP_TRUNC:
        return trunc(v);
    case SSCM_OP_BOOL:
        return (v != 0.0) ? 1.0 : 0.0;
    case SSCM_OP_INT_CAST: {
        int tc64 = (is_last_op && !use_rpost && !use_cpost && vt == SSCM_VT_INT);
        return standalone_ref_int_cast_f64(v, (int)a, tc64);
    }
    default:
        return v;
    }
}

static double standalone_ref_raw_eval_f64(
    int32_t nops,
    const int32_t *op_codes,
    const double *op_args,
    const double *op_args2,
    const double *const *op_vecs,
    int has_dup_cols,
    int use_rpost,
    const double *r_post_arr,
    int use_cpost,
    const double *c_post_arr,
    uint8_t vt,
    int64_t ro,
    int32_t co,
    int32_t sid,
    uint32_t x
) {
    double v = (double)x;
    if (nops > 0) {
        v = standalone_ref_apply_op(
            op_codes[0], op_args[0], op_args2[0], op_vecs[0], (nops == 1),
            has_dup_cols, use_rpost, use_cpost, vt, ro, co, sid, v
        );
    }
    if (nops > 1) {
        v = standalone_ref_apply_op(
            op_codes[1], op_args[1], op_args2[1], op_vecs[1], (nops == 2),
            has_dup_cols, use_rpost, use_cpost, vt, ro, co, sid, v
        );
    }
    if (nops > 2) {
        v = standalone_ref_apply_op(
            op_codes[2], op_args[2], op_args2[2], op_vecs[2], (nops == 3),
            has_dup_cols, use_rpost, use_cpost, vt, ro, co, sid, v
        );
    }
    if (use_rpost) {
        v *= r_post_arr[ro];
    }
    if (use_cpost) {
        v *= has_dup_cols ? c_post_arr[co] : c_post_arr[sid];
    }
    if (vt == SSCM_VT_F32) v = (double)(float)v;
    else if (vt == SSCM_VT_BOOL) v = (v != 0.0) ? 1.0 : 0.0;
    else if (vt == SSCM_VT_INT) v = trunc(v);
    return (v == 0.0) ? 0.0 : v;
}

static double orig_ref_point_eval_f64(const sscm_view *V, int64_t ro, int32_t co, int32_t sid, uint32_t x) {
    double v = sscm_eval_core_only(V, ro, co, sid, x);
    if (V->r_post) v *= sscm_rpost_at(V, ro);
    if (V->c_post) v *= V->has_dup_cols ? V->c_post[co] : V->c_post_st[sid];
    return sscm_finish_vt(V, v);
}

static void check_val_eval_4tier_cfg(
    unsigned e,
    const uint32_t ids[3],
    const int32_t sids[3],
    const uint8_t lrs[3],
    const uint32_t vals[3],
    uint64_t hi_mask,
    const double r_post_arr[2],
    const double c_post_arr[6],
    uint8_t vt,
    int use_rpost,
    int use_cpost,
    unsigned tier_sel,
    int32_t nops,
    const int32_t op_codes[3],
    const double op_args[3],
    const double op_args2[3],
    const double *const op_vecs[3],
    uint8_t *out_eval_mode,
    uint8_t *out_is_scale_log1p,
    int *hit_zero_canon_rneg
) {
    (void)hi_mask;
    sscm_view V = {0};
    V.n_out_rows = 2;
    V.n_out_cols = 6;
    V.is_full_rows = 1u;
    V.is_full_cols = 1u;
    V.is_monotone_cols = 1u;
    V.vt = vt;
    V.nops = nops;
    V.op_codes = (nops > 0) ? op_codes : NULL;
    V.op_args = (nops > 0) ? op_args : NULL;
    V.op_args2 = (nops > 0) ? op_args2 : NULL;
    V.op_vecs = (nops > 0) ? op_vecs : NULL;
    V.r_post = use_rpost ? r_post_arr : NULL;
    V.c_post = use_cpost ? c_post_arr : NULL;
    V.c_post_st = use_cpost ? c_post_arr : NULL;
    sscm_init_view_eval(&V);

    if (tier_sel == 0u) SSCM_ASSERT(V.eval_mode == SSCM_EVAL_RAW, "RAW tier");
    else if (tier_sel <= 2u) SSCM_ASSERT(V.eval_mode == SSCM_EVAL_LUT, "LUT tier");
    else SSCM_ASSERT(V.eval_mode == SSCM_EVAL_INLINE, "INLINE tier");
    if (tier_sel == 1u) SSCM_ASSERT(V.is_scale_log1p == 1u, "is_scale_log1p detected");

    sscm_row_lut lut = {0};
    if (V.eval_mode == SSCM_EVAL_LUT) {
#if defined(SSCM_VAL_EVAL_DIRECT_VEC) && defined(SSCM_VAL_EVAL_DCALL) && (SSCM_VAL_EVAL_DCALL == 2 || SSCM_VAL_EVAL_DCALL == 3)
        sscm_lut_setup_params(&lut, &V, 0);
#elif defined(SSCM_VAL_EVAL_DIRECT_VEC) && defined(SSCM_VAL_EVAL_DCALL) && SSCM_VAL_EVAL_DCALL == 4
        (void)lut;
#else
        sscm_lut_init(&lut, &V, 0);
#endif
    }

    double out_seg[6] = {0.0}, out_sids[6] = {0.0}, out_tr_inl[6] = {0.0}, out_warm[6] = {0.0};
    float out_seg_f32[6] = {0.0f};
    int zero_canon_hit = 0;

    /* Cross-check `sscm_eval_core_only` (`orig_ref_point_eval_f64`) against standalone op-by-op spec! */
#define STANDALONE_REF_EVAL(RO, CO, SID, X) \
    standalone_ref_raw_eval_f64(            \
        nops, op_codes, op_args, op_args2, op_vecs, 0, \
        use_rpost, r_post_arr, use_cpost, c_post_arr, vt, (RO), (CO), (SID), (X))

    cbmc_assert_f64_0ulp_poszero(
        orig_ref_point_eval_f64(&V, 0, 0, 0, vals[0]),
        STANDALONE_REF_EVAL(0, 0, 0, vals[0]),
        "sscm_eval_core_only + sscm_finish_vt == standalone op-by-op spec"
    );

#ifdef SSCM_VAL_EVAL_DIRECT_VEC
    /* Compositional Opcode Equivalence Theorem (`PART=2, 3, 4` across all 16 opcodes):
     * Directly proves `sscm_lut_init` (`w1` at `x=1`), `sscm_lut_compute_miss`, `sscm_eval_lut_vec_u32_f64`,
     * `sscm_eval_lut_vec_u32_f32`, and `sscm_eval_tile_inline_chunk_f64` are 0-ULP bit-identical (+0.0-canonicalized)
     * to `STANDALONE_REF_EVAL` without redundant 14-fold `ctz64` bitmask-array duplication (covered in `PART=6`). */
    {
#if !defined(SSCM_VAL_EVAL_DCALL) || SSCM_VAL_EVAL_DCALL == 1
        double w1_fin = lut.w1;
        if (use_cpost) {
            double p = w1_fin * c_post_arr[0];
            w1_fin = sscm_finish_vt(&V, p);
        }
        cbmc_assert_f64_0ulp_poszero(w1_fin, STANDALONE_REF_EVAL(0, 0, 0, 1u), "lut_init w1 0-ULP");
        for (unsigned j = 0u; j < e; j++) {
            double ref = STANDALONE_REF_EVAL(0, (int32_t)j, (int32_t)j, vals[j]);
            double v_miss = sscm_lut_compute_miss(&lut, &V, vals[j]);
            if (use_cpost) {
                double p = v_miss * c_post_arr[j];
                v_miss = sscm_finish_vt(&V, p);
            }
            cbmc_assert_f64_0ulp_poszero(v_miss, ref, "lut_compute_miss 0-ULP & +0.0 canonicalization");
            if (j == 0u) zero_canon_hit = (v_miss == 0.0);
        }
#endif
#if !defined(SSCM_VAL_EVAL_DCALL) || SSCM_VAL_EVAL_DCALL == 2
        sscm_eval_lut_vec_u32_f64(&lut, &V, vals, out_seg, e);
        for (unsigned j = 0u; j < e; j++) {
            double ref = STANDALONE_REF_EVAL(0, (int32_t)j, (int32_t)j, vals[j]);
            double v_vec = out_seg[j];
            if (use_cpost) {
                double p = v_vec * c_post_arr[j];
                v_vec = sscm_finish_vt(&V, p);
            }
            out_seg[j] = v_vec;
            cbmc_assert_f64_0ulp_poszero(v_vec, ref, "eval_lut_vec_u32_f64 0-ULP & +0.0 canonicalization");
        }
        zero_canon_hit = (out_seg[0] == 0.0);
#endif
#if !defined(SSCM_VAL_EVAL_DCALL) || SSCM_VAL_EVAL_DCALL == 3
#if defined(SSCM_VAL_EVAL_DCALL) && SSCM_VAL_EVAL_DCALL == 3
        SSCM_ASSUME(!use_cpost);
#endif
        if (!use_cpost) {
            sscm_eval_lut_vec_u32_f32(&lut, &V, vals, out_seg_f32, e);
            for (unsigned j = 0u; j < e; j++) {
                double ref = STANDALONE_REF_EVAL(0, (int32_t)j, (int32_t)j, vals[j]);
                cbmc_assert_f32_0ulp_allow_negzero(out_seg_f32[j], (float)ref, "eval_lut_vec_u32_f32 0-ULP parity");
            }
#if defined(SSCM_VAL_EVAL_DCALL) && SSCM_VAL_EVAL_DCALL == 3
            zero_canon_hit = (out_seg_f32[0] == 0.0f);
#endif
        }
#endif
#if !defined(SSCM_VAL_EVAL_DCALL) || SSCM_VAL_EVAL_DCALL == 4
        sscm_eval_tile_inline_chunk_f64(&V, 0, lrs, sids, vals, e, 1, out_tr_inl);
        for (unsigned j = 0u; j < e; j++) {
            double ref = STANDALONE_REF_EVAL(0, (int32_t)j, (int32_t)j, vals[j]);
            cbmc_assert_f64_0ulp_poszero(out_tr_inl[j], ref, "eval_tile_inline_chunk_f64 0-ULP & +0.0 canonicalization");
        }
#if defined(SSCM_VAL_EVAL_DCALL) && SSCM_VAL_EVAL_DCALL == 4
        zero_canon_hit = (out_tr_inl[0] == 0.0);
#endif
#endif
    }
#else
#if !defined(SSCM_VAL_EVAL_CALL) || SSCM_VAL_EVAL_CALL == 1
    sscm_eval_seg_chunk_f64(&V, &lut, 0, 0u, ids, vals, e, 1, out_seg);
    /* Warm re-evaluation on already-populated 64-entry LUT to verify warm == cold 0-ULP parity */
    if (V.eval_mode == SSCM_EVAL_LUT) {
        if (hi_mask == 0ULL || popcount64(hi_mask) < (int)e) {
            uint64_t need_lo = 0ULL;
            for (unsigned j = 0u; j < e; j++) {
                if (vals[j] < 64u) need_lo |= (1ULL << vals[j]);
            }
            SSCM_ASSERT((need_lo & ~lut.valid_mask) == 0ULL, "warm 64-entry LUT has 0 cold misses");
        }
        sscm_eval_seg_chunk_f64(&V, &lut, 0, 0u, ids, vals, e, 1, out_warm);
    }
    for (unsigned j = 0u; j < e; j++) {
        double ref = STANDALONE_REF_EVAL(0, (int32_t)j, (int32_t)j, vals[j]);
        cbmc_assert_f64_0ulp_poszero(out_seg[j], ref, "eval_seg_chunk_f64 0-ULP & +0.0 canonicalization");
        if (V.eval_mode == SSCM_EVAL_LUT) {
            cbmc_assert_f64_0ulp_poszero(out_warm[j], ref, "warm 64-entry LUT 0-ULP parity");
        }
    }
    zero_canon_hit = (out_seg[0] == 0.0);
#endif

#if !defined(SSCM_VAL_EVAL_CALL) || SSCM_VAL_EVAL_CALL == 2
    sscm_eval_sids_chunk_f64(&V, &lut, 0, sids, vals, e, 1, out_sids);
#if !defined(SSCM_VAL_EVAL_PART) || SSCM_VAL_EVAL_PART != 5
    sscm_eval_tile_inline_chunk_f64(&V, 0, lrs, sids, vals, e, 1, out_tr_inl);
#endif
    for (unsigned j = 0u; j < e; j++) {
        double ref = STANDALONE_REF_EVAL(0, (int32_t)j, (int32_t)j, vals[j]);
        cbmc_assert_f64_0ulp_poszero(out_sids[j], ref, "eval_sids_chunk_f64 0-ULP & +0.0 canonicalization");
#if !defined(SSCM_VAL_EVAL_PART) || SSCM_VAL_EVAL_PART != 5
        cbmc_assert_f64_0ulp_poszero(out_tr_inl[j], ref, "eval_tile_inline_chunk_f64 0-ULP & +0.0 canonicalization");
#endif
    }
#if defined(SSCM_VAL_EVAL_CALL) && SSCM_VAL_EVAL_CALL == 2
    zero_canon_hit = (out_sids[0] == 0.0);
#endif
#endif

#if defined(SSCM_VAL_EVAL_CALL) && SSCM_VAL_EVAL_CALL == 5
    sscm_eval_tile_inline_chunk_f64(&V, 0, lrs, sids, vals, e, 1, out_tr_inl);
    for (unsigned j = 0u; j < e; j++) {
        double ref = STANDALONE_REF_EVAL(0, (int32_t)j, (int32_t)j, vals[j]);
        cbmc_assert_f64_0ulp_poszero(out_tr_inl[j], ref, "eval_tile_inline_chunk_f64 0-ULP & +0.0 canonicalization");
    }
    zero_canon_hit = (out_tr_inl[0] == 0.0);
#endif

#if !defined(SSCM_VAL_EVAL_CALL) || SSCM_VAL_EVAL_CALL == 3
    sscm_eval_seg_chunk_f32(&V, &lut, 0, 0u, ids, vals, e, 1, out_seg_f32);
    for (unsigned j = 0u; j < e; j++) {
        double ref = STANDALONE_REF_EVAL(0, (int32_t)j, (int32_t)j, vals[j]);
        cbmc_assert_f32_0ulp_allow_negzero(out_seg_f32[j], (float)ref, "eval_seg_chunk_f32 0-ULP parity");
    }
#if defined(SSCM_VAL_EVAL_CALL) && SSCM_VAL_EVAL_CALL == 3
    zero_canon_hit = (out_seg_f32[0] == 0.0f);
#endif
#endif

#if !defined(SSCM_VAL_EVAL_CALL) || SSCM_VAL_EVAL_CALL == 4
    /* Also verify `sscm_eval_gt1_f64` on `!V.c_post` views */
    if (!use_cpost && V.eval_mode != SSCM_EVAL_INLINE) {
        uint32_t vv64[64] = {0};
        uint64_t gt1 = 0ULL;
        for (unsigned j = 0u; j < e; j++) {
            vv64[j] = vals[j];
            if (vals[j] >= 2u) gt1 |= (1ULL << j);
        }
        uint8_t pos_out[64] = {0};
        double wv_out[64] = {0.0};
        unsigned ng = sscm_eval_gt1_f64(&lut, &V, gt1, e, vv64, pos_out, wv_out);
        SSCM_ASSERT(ng == (unsigned)popcount64(gt1), "sscm_eval_gt1_f64 count");
        for (unsigned k = 0u; k < ng; k++) {
            unsigned u = pos_out[k];
            double ref = STANDALONE_REF_EVAL(0, (int32_t)u, (int32_t)u, vals[u]);
            cbmc_assert_f64_0ulp_poszero(wv_out[k], ref, "sscm_eval_gt1_f64 0-ULP parity");
        }
#if defined(SSCM_VAL_EVAL_CALL) && SSCM_VAL_EVAL_CALL == 4
        zero_canon_hit = (ng > 0u && wv_out[0] == 0.0);
#endif
    }
#endif
#endif /* SSCM_VAL_EVAL_DIRECT_VEC */
#undef STANDALONE_REF_EVAL

    *out_eval_mode = V.eval_mode;
    *out_is_scale_log1p = V.is_scale_log1p;
    if (zero_canon_hit && use_rpost && r_post_arr[0] <= 0.0) {
        *hit_zero_canon_rneg = 1;
    }
}

void harness_val_eval_4tier_parity(void) {
#if defined(__CPROVER__) && defined(SSCM_VERIFY_ELEM_UF)
    cbmc_uf_seed();
#endif
    /* Evaluate `e in 1..3` entries mixing `1` (`L->lut[1]`), `< 64` LUT counts (`2..63`), and `>= 64` outlier counts (`64..50000`) */
#if defined(__CPROVER__) && (defined(SSCM_VAL_EVAL_DIRECT_VEC) || (defined(SSCM_VAL_EVAL_PART) && SSCM_VAL_EVAL_PART == 5))
    const unsigned e = 1u;
#elif defined(__CPROVER__) && defined(SSCM_VAL_EVAL_PART) && SSCM_VAL_EVAL_PART == 6 && defined(SSCM_VAL_EVAL_HI_REGIME) && SSCM_VAL_EVAL_HI_REGIME == 1
    const unsigned e = cbmc_range_u32(2u, 3u);
#elif defined(__CPROVER__)
    const unsigned e = cbmc_range_u32(1u, 2u);
#else
    const unsigned e = cbmc_range_u32(1u, 3u);
#endif
    uint32_t ids[3] = {0}, vals[3] = {0};
    int32_t sids[3] = {0};
    uint8_t lrs[3] = {0};
#if defined(SSCM_VAL_EVAL_HI_REGIME) && SSCM_VAL_EVAL_HI_REGIME == 1
    if (e == 3u) {
        /* 3-entry mixed-regime chunk: `vals = {1, 2..63, 64..50000}` simultaneously exercises
         * pre-seeded `L->lut[1]`, cold `< 64` `sscm_lut_fill_mask`, and `>= 64` `sscm_eval_lut_chunk_hi_*`! */
        ids[0] = 0u; sids[0] = 0; vals[0] = 1u;
        ids[1] = 1u; sids[1] = 1; vals[1] = cbmc_range_u32(2u, 63u);
        ids[2] = 2u; sids[2] = 2; vals[2] = cbmc_range_u32(64u, 50000u);
    } else {
        for (unsigned j = 0u; j < e; j++) {
            ids[j] = j;
            sids[j] = (int32_t)j;
            if (j == 0u && cbmc_range_u32(0u, 1u) == 0u) vals[j] = cbmc_range_u32(2u, 63u);
            else vals[j] = cbmc_range_u32(64u, 50000u);
        }
    }
#else
    int force_mix3 = (!SSCM_CBMC_MODE && e == 3u && cbmc_range_u32(0u, 1u) == 0u);
    if (force_mix3) {
        ids[0] = 0u; sids[0] = 0; vals[0] = 1u;
        ids[1] = 1u; sids[1] = 1; vals[1] = cbmc_range_u32(2u, 63u);
        ids[2] = 2u; sids[2] = 2; vals[2] = cbmc_range_u32(64u, 50000u);
    } else {
        for (unsigned j = 0u; j < e; j++) {
            ids[j] = j;
            sids[j] = (int32_t)j;
#if defined(SSCM_VAL_EVAL_HI_REGIME) && SSCM_VAL_EVAL_HI_REGIME == 0
            vals[j] = cbmc_range_u32(1u, 63u);
#else
            if (cbmc_range_u32(0u, 1u) == 0u) {
                vals[j] = cbmc_range_u32(1u, 63u);
            } else {
                vals[j] = cbmc_range_u32(64u, 50000u);
            }
#endif
        }
    }
#endif

    static const uint8_t vts[4] = {SSCM_VT_F64, SSCM_VT_F32, SSCM_VT_INT, SSCM_VT_BOOL};
#ifdef SSCM_VAL_EVAL_EXACT_VT
    uint8_t vt = vts[SSCM_VAL_EVAL_EXACT_VT];
#elif defined(SSCM_VAL_EVAL_VT_GRP) && SSCM_VAL_EVAL_VT_GRP == 0
    uint8_t vt = (cbmc_range_u32(0u, 1u) == 0u) ? SSCM_VT_F64 : SSCM_VT_INT;
#elif defined(SSCM_VAL_EVAL_VT_GRP) && SSCM_VAL_EVAL_VT_GRP == 1
    uint8_t vt = (cbmc_range_u32(0u, 1u) == 0u) ? SSCM_VT_F32 : SSCM_VT_BOOL;
#else
    uint8_t vt = vts[cbmc_range_u32(0u, 3u)];
#endif
    int use_rpost = (int)cbmc_range_u32(0u, 1u);
#ifdef SSCM_VAL_EVAL_CPOST
    int use_cpost = SSCM_VAL_EVAL_CPOST;
#else
    int use_cpost = (int)cbmc_range_u32(0u, 1u);
#endif

    /* Include negative/zero scales (`-0.0` canonicalization test!) as well as positive scales */
#if defined(__CPROVER__) && defined(SSCM_VERIFY_ELEM_UF) && defined(SSCM_VAL_EVAL_PART) && SSCM_VAL_EVAL_PART == 2
    int32_t rp_i = cbmc_range_i32(-4, 4);
    SSCM_ASSUME(rp_i != 2); /* identity r_post == 1.0 is covered by use_rpost == 0 */
    double r_post_arr[2] = {(double)rp_i * 0.5, 1.25};
    double rvec0[2] = {0.75, 0.5}; /* non-power-of-2 row_scale; row_scale == 1.0 tested explicitly below */
#else
    double r_post_arr[2] = {(double)cbmc_range_i32(-4, 4) * 0.5, 1.25};
    double rvec0[2] = {(double)cbmc_range_u32(1u, 8u) * 0.25, 0.5};
#endif
    double c_post_arr[6] = {1.0, 1.0, 1.0, 1.0, 1.0, 1.0};
    double cvec0[6] = {1.0, 1.0, 1.0, 1.0, 1.0, 1.0};
#ifdef __CPROVER__
    /* Loop-free per-column init so `--unwind 3 --unwinding-assertions` (`PART=1, 3, 4`) adds 0 loop back-edges. */
    if (e >= 1u) {
        c_post_arr[0] = (double)cbmc_range_i32(-4, 4) * 0.5;
        cvec0[0] = (double)cbmc_range_u32(1u, 8u) * 0.25;
    }
    if (e >= 2u) {
        c_post_arr[1] = (double)cbmc_range_i32(-4, 4) * 0.5;
        cvec0[1] = (double)cbmc_range_u32(1u, 8u) * 0.25;
    }
    if (e >= 3u) {
        c_post_arr[2] = (double)cbmc_range_i32(-4, 4) * 0.5;
        cvec0[2] = (double)cbmc_range_u32(1u, 8u) * 0.25;
    }
#else
    for (int c = 0; c < 6; c++) {
        c_post_arr[c] = (double)cbmc_range_i32(-4, 4) * 0.5;
        cvec0[c] = (double)cbmc_range_u32(1u, 8u) * 0.25;
    }
#endif

    /* Choose pipeline tier:
     *   0 = `SSCM_EVAL_RAW` (`nops=0, r_post=NULL, c_post=NULL, vt in {F64, INT}`)
     *   1 = `SSCM_EVAL_LUT` with `is_scale_log1p == 1` (`ROWMUL -> MUL -> LOG1P` across base `0, 2, 10`)
     *   2 = `SSCM_EVAL_LUT` general op (`EXPM1 / SQRT / ASINH / POW / CLIP / GT / SIGN / RINT / INT_CAST`)
     *   3 = `SSCM_EVAL_INLINE` (`ROWMUL -> COLMUL -> LOG1P / ASINH`) */
#if defined(SSCM_VAL_EVAL_PART) && SSCM_VAL_EVAL_PART == 1
    unsigned tier_sel = 0u;
#elif defined(SSCM_VAL_EVAL_PART) && SSCM_VAL_EVAL_PART == 2
    unsigned tier_sel = 1u;
#elif defined(SSCM_VAL_EVAL_PART) && (SSCM_VAL_EVAL_PART == 3 || SSCM_VAL_EVAL_PART == 4)
    unsigned tier_sel = 2u;
#elif defined(SSCM_VAL_EVAL_PART) && SSCM_VAL_EVAL_PART == 5
    unsigned tier_sel = 3u;
#elif defined(SSCM_VAL_EVAL_PART) && SSCM_VAL_EVAL_PART == 6
    unsigned tier_sel = 2u;
#else
    unsigned tier_sel = cbmc_range_u32(0u, 3u);
#endif
    int32_t op_codes[3] = {0, 0, 0};
    double op_args[3] = {0.0, 0.0, 0.0};
    double op_args2[3] = {0.0, 0.0, 0.0};
    const double *op_vecs[3] = {NULL, NULL, NULL};
    int32_t nops = 0;

    if (tier_sel == 0u) {
#if defined(SSCM_VAL_EVAL_VT) && SSCM_VAL_EVAL_VT == 1
        vt = SSCM_VT_INT;
#else
        vt = SSCM_VT_F64;
#endif
        use_rpost = 0;
        use_cpost = 0;
        nops = 0;
    } else if (tier_sel == 1u) {
        static const double bases[3] = {0.0, 2.0, 10.0};
        nops = 3;
        op_codes[0] = SSCM_OP_ROWMUL;
        op_vecs[0] = rvec0;
        op_codes[1] = SSCM_OP_MUL;
        op_args[1] = 0.5;
        op_codes[2] = SSCM_OP_LOG1P;
#ifdef SSCM_VAL_EVAL_BASE_IDX
        op_args[2] = bases[SSCM_VAL_EVAL_BASE_IDX];
#else
        op_args[2] = bases[cbmc_range_u32(0u, 2u)];
#endif
    } else if (tier_sel == 2u) {
#if defined(SSCM_VAL_EVAL_PART) && SSCM_VAL_EVAL_PART == 6
        /* Injective linear `phi_core(x) = 0.125 * x` for end-to-end 64-entry bitmask LUT cold/warm gather,
         * `hi_mask` hybrid `< 64` + `>= 64` splitting, post-axis scaling, `-0.0 -> +0.0` canonicalization,
         * and `sscm_eval_gt1_f64` sparse gather across all 6 chunk/sparse entrypoints! */
        nops = 1;
        op_codes[0] = SSCM_OP_MUL;
        op_args[0] = 0.125;
#else
#ifdef SSCM_VAL_EVAL_GOP
        const int32_t gop = SSCM_VAL_EVAL_GOP;
#elif defined(SSCM_VAL_EVAL_PART) && SSCM_VAL_EVAL_PART == 3
        static const int32_t gen_ops[6] = {
            SSCM_OP_EXPM1, SSCM_OP_SQRT, SSCM_OP_CLIP, SSCM_OP_GT, SSCM_OP_RINT, SSCM_OP_INT_CAST
        };
        int32_t gop = gen_ops[cbmc_range_u32(0u, 5u)];
#elif defined(SSCM_VAL_EVAL_PART) && SSCM_VAL_EVAL_PART == 4
        int32_t gop = (cbmc_range_u32(0u, 1u) == 0u) ? SSCM_OP_ASINH : SSCM_OP_POW;
#else
        static const int32_t gen_ops[14] = {
            SSCM_OP_EXPM1, SSCM_OP_SQRT, SSCM_OP_ASINH, SSCM_OP_POW,
            SSCM_OP_CLIP, SSCM_OP_GT, SSCM_OP_ABS, SSCM_OP_SIGN,
            SSCM_OP_FLOOR, SSCM_OP_CEIL, SSCM_OP_RINT, SSCM_OP_TRUNC,
            SSCM_OP_BOOL, SSCM_OP_INT_CAST
        };
        int32_t gop = gen_ops[cbmc_range_u32(0u, 13u)];
#endif
        nops = 2;
        op_codes[0] = SSCM_OP_MUL;
        op_args[0] = 0.125;
        op_codes[1] = gop;
        if (gop == SSCM_OP_POW) op_args[1] = 1.5;
        else if (gop == SSCM_OP_CLIP) { op_args[1] = -1.0; op_args2[1] = 4.0; }
        else if (gop == SSCM_OP_GT) op_args[1] = 1.0;
        else if (gop == SSCM_OP_INT_CAST) op_args[1] = (double)cbmc_range_u32(1u, 8u);
        else if (gop == SSCM_OP_EXPM1) op_args[1] = (cbmc_range_u32(0u, 1u) == 0u) ? 0.0 : 2.0;
#endif
    } else {
        nops = 3;
        op_codes[0] = SSCM_OP_ROWMUL;
        op_vecs[0] = rvec0;
        op_codes[1] = SSCM_OP_COLMUL;
        op_vecs[1] = cvec0;
#ifdef SSCM_VAL_EVAL_GOP
        op_codes[2] = SSCM_VAL_EVAL_GOP;
#else
        op_codes[2] = (cbmc_range_u32(0u, 1u) == 0u) ? SSCM_OP_LOG1P : SSCM_OP_ASINH;
#endif
    }

    uint64_t hi_mask = vmath_ge64_mask_u32(vals, e);
    uint8_t eval_mode_obs = 0u, is_scale_log1p_obs = 0u;
    int hit_zero_canon_rneg = 0;
#if defined(__CPROVER__) && defined(SSCM_VERIFY_ELEM_UF)
    (void)vts;
    (void)vt;
    (void)use_rpost;
    (void)use_cpost;
#if (defined(SSCM_VAL_EVAL_DIRECT_VEC) && defined(SSCM_VAL_EVAL_DCALL) && SSCM_VAL_EVAL_DCALL == 3) || \
    (defined(SSCM_VAL_EVAL_CALL) && SSCM_VAL_EVAL_CALL == 4)
#define RUN_4T_VT(VT) \
    check_val_eval_4tier_cfg(e, ids, sids, lrs, vals, hi_mask, r_post_arr, c_post_arr, (VT), 0, 0, tier_sel, nops, op_codes, op_args, op_args2, op_vecs, &eval_mode_obs, &is_scale_log1p_obs, &hit_zero_canon_rneg); \
    check_val_eval_4tier_cfg(e, ids, sids, lrs, vals, hi_mask, r_post_arr, c_post_arr, (VT), 1, 0, tier_sel, nops, op_codes, op_args, op_args2, op_vecs, &eval_mode_obs, &is_scale_log1p_obs, &hit_zero_canon_rneg);
#else
#define RUN_4T_VT(VT) \
    check_val_eval_4tier_cfg(e, ids, sids, lrs, vals, hi_mask, r_post_arr, c_post_arr, (VT), 0, 0, tier_sel, nops, op_codes, op_args, op_args2, op_vecs, &eval_mode_obs, &is_scale_log1p_obs, &hit_zero_canon_rneg); \
    check_val_eval_4tier_cfg(e, ids, sids, lrs, vals, hi_mask, r_post_arr, c_post_arr, (VT), 1, 0, tier_sel, nops, op_codes, op_args, op_args2, op_vecs, &eval_mode_obs, &is_scale_log1p_obs, &hit_zero_canon_rneg); \
    check_val_eval_4tier_cfg(e, ids, sids, lrs, vals, hi_mask, r_post_arr, c_post_arr, (VT), 0, 1, tier_sel, nops, op_codes, op_args, op_args2, op_vecs, &eval_mode_obs, &is_scale_log1p_obs, &hit_zero_canon_rneg); \
    check_val_eval_4tier_cfg(e, ids, sids, lrs, vals, hi_mask, r_post_arr, c_post_arr, (VT), 1, 1, tier_sel, nops, op_codes, op_args, op_args2, op_vecs, &eval_mode_obs, &is_scale_log1p_obs, &hit_zero_canon_rneg);
#endif
    RUN_4T_VT(SSCM_VT_F64)
    RUN_4T_VT(SSCM_VT_F32)
    RUN_4T_VT(SSCM_VT_INT)
    RUN_4T_VT(SSCM_VT_BOOL)
#undef RUN_4T_VT
#if defined(SSCM_VAL_EVAL_PART) && SSCM_VAL_EVAL_PART == 2 && (!defined(SSCM_VAL_EVAL_DCALL) || SSCM_VAL_EVAL_DCALL != 3)
    {
        /* Explicitly exercise the `L->row_scale == 1.0` elision branch (`val_eval.h:501`) as well. */
        const uint32_t vals_one[3] = {7u, 0u, 0u};
        const double rvec_one[2] = {1.0, 0.5};
        const double *op_vecs_one[3] = {rvec_one, NULL, NULL};
        check_val_eval_4tier_cfg(e, ids, sids, lrs, vals_one, 0ULL, r_post_arr, c_post_arr, SSCM_VT_F64, 1, 1, tier_sel, nops, op_codes, op_args, op_args2, op_vecs_one, &eval_mode_obs, &is_scale_log1p_obs, &hit_zero_canon_rneg);
        check_val_eval_4tier_cfg(e, ids, sids, lrs, vals_one, 0ULL, r_post_arr, c_post_arr, SSCM_VT_F32, 0, 1, tier_sel, nops, op_codes, op_args, op_args2, op_vecs_one, &eval_mode_obs, &is_scale_log1p_obs, &hit_zero_canon_rneg);
    }
#endif
#else
    check_val_eval_4tier_cfg(
        e, ids, sids, lrs, vals, hi_mask, r_post_arr, c_post_arr,
        vt, use_rpost, use_cpost, tier_sel, nops, op_codes, op_args, op_args2, op_vecs,
        &eval_mode_obs, &is_scale_log1p_obs, &hit_zero_canon_rneg
    );
#endif

#if !defined(SSCM_VAL_EVAL_PART) || SSCM_VAL_EVAL_PART == 1
    SSCM_COVER(eval_mode_obs == SSCM_EVAL_RAW);
#endif
#if !defined(SSCM_VAL_EVAL_PART) || SSCM_VAL_EVAL_PART == 2
    SSCM_COVER(eval_mode_obs == SSCM_EVAL_LUT && is_scale_log1p_obs == 1u && hi_mask == 0ULL);
#endif
#if !defined(SSCM_VAL_EVAL_PART) || SSCM_VAL_EVAL_PART == 2 || (SSCM_VAL_EVAL_PART == 6 && defined(SSCM_VAL_EVAL_HI_REGIME) && SSCM_VAL_EVAL_HI_REGIME == 0)
    SSCM_COVER(hit_zero_canon_rneg);
#endif
#if !defined(SSCM_VAL_EVAL_PART) || SSCM_VAL_EVAL_PART == 3 || SSCM_VAL_EVAL_PART == 4 || (SSCM_VAL_EVAL_PART == 6 && defined(SSCM_VAL_EVAL_HI_REGIME) && SSCM_VAL_EVAL_HI_REGIME == 1)
    SSCM_COVER(eval_mode_obs == SSCM_EVAL_LUT && hi_mask != 0ULL && (e == 1u || hi_mask != sscm_lowmask(e)));
#endif
#if !defined(SSCM_VAL_EVAL_PART) || (SSCM_VAL_EVAL_PART == 6 && defined(SSCM_VAL_EVAL_HI_REGIME) && SSCM_VAL_EVAL_HI_REGIME == 1)
    SSCM_COVER(eval_mode_obs == SSCM_EVAL_LUT && e == 3u && vals[0] == 1u && vals[1] >= 2u && vals[1] < 64u && vals[2] >= 64u);
#endif
#if !defined(SSCM_VAL_EVAL_PART) || SSCM_VAL_EVAL_PART == 5
    SSCM_COVER(eval_mode_obs == SSCM_EVAL_INLINE);
#endif
}

/* 2b. Formal 0-ULP Bit-Identity Proof of `col_w1[G]` Singleton Memoization (`sscm_populate_col_w1`)
 *     across `H.all_ones` (`vals == NULL`), mixed `[1u, x_gt1]` chunks, `r_post`, `c_post`, and `vt`
 *     for `sscm_eval_seg_chunk_f64`, `sscm_eval_sids_chunk_f64`, `sscm_eval_tile_inline_chunk_f64`,
 *     and `sscm_eval_entry`. */
static void check_col_w1_cfg(
    const sscm_store *St,
    const double cvec[2],
    const double r_post_arr[2],
    const double c_post_arr[2],
    int32_t gop,
    uint8_t vt,
    int use_rpost,
    int use_cpost,
    int all_ones,
    uint32_t v1,
    int *hit_cov0,
    int *hit_cov1
) {
    int32_t op_codes[2] = {SSCM_OP_COLMUL, gop};
    double op_args[2] = {0.0, 0.0};
    double op_args2[2] = {0.0, 0.0};
    const double *op_vecs[2] = {cvec, NULL};

    sscm_view V = {0};
    V.n_out_rows = 2;
    V.n_out_cols = 2;
    V.is_full_rows = 1u;
    V.is_full_cols = 1u;
    V.is_monotone_cols = 1u;
    V.want_mask = 1ULL;
    V.vt = vt;
    V.nops = 2;
    V.op_codes = op_codes;
    V.op_args = op_args;
    V.op_args2 = op_args2;
    V.op_vecs = op_vecs;
    V.r_post = use_rpost ? r_post_arr : NULL;
    V.c_post = use_cpost ? c_post_arr : NULL;
    V.c_post_st = use_cpost ? c_post_arr : NULL;
    sscm_init_view_eval(&V);

    int want_col_w1 = (gop == SSCM_OP_LOG1P || gop == SSCM_OP_EXPM1 ||
                       gop == SSCM_OP_ASINH || gop == SSCM_OP_POW);
    SSCM_ASSERT(sscm_can_use_col_w1(St, &V) == want_col_w1, "row-independent transcendental EVAL_INLINE eligible for col_w1");
    double col_w1_buf[2] = {0.0, 0.0};
    sscm_populate_col_w1(St, &V, col_w1_buf);
    SSCM_ASSERT(V.col_w1 == col_w1_buf, "col_w1 attached");
    SSCM_ASSERT(V.col_w1_finished == (uint8_t)(!use_rpost && !use_cpost), "col_w1_finished matches post flags");

    uint32_t ids[2] = {0u, 1u};
    int32_t sids[2] = {0, 1};
    uint8_t lrs[2] = {0u, 1u};
    uint32_t vals[2] = {1u, v1};
    const uint32_t *vptr = all_ones ? NULL : vals;

    double out_seg[2] = {0.0}, out_sids[2] = {0.0}, out_tr[2] = {0.0};
    sscm_eval_seg_chunk_f64(&V, NULL, 0, 0u, ids, vptr, 2u, 1, out_seg);
    sscm_eval_sids_chunk_f64(&V, NULL, 0, sids, vptr, 2u, 1, out_sids);
    sscm_eval_tile_inline_chunk_f64(&V, 0, lrs, sids, vptr, 2u, 1, out_tr);

    for (unsigned j = 0u; j < 2u; j++) {
        uint32_t rx = all_ones ? 1u : vals[j];
        double ref0 = standalone_ref_raw_eval_f64(
            2, op_codes, op_args, op_args2, op_vecs, 0,
            use_rpost, r_post_arr, use_cpost, c_post_arr, vt, 0, (int32_t)j, (int32_t)j, rx
        );
        double ref_lr = standalone_ref_raw_eval_f64(
            2, op_codes, op_args, op_args2, op_vecs, 0,
            use_rpost, r_post_arr, use_cpost, c_post_arr, vt, (int64_t)lrs[j], (int32_t)j, (int32_t)j, rx
        );
        double ent0 = sscm_eval_entry(&V, NULL, 0, (int32_t)j, (int32_t)j, rx);
        cbmc_assert_f64_0ulp_poszero(orig_ref_point_eval_f64(&V, 0, (int32_t)j, (int32_t)j, rx), ref0, "col_w1 orig_ref == standalone spec");
        cbmc_assert_f64_0ulp_poszero(out_seg[j], ref0, "col_w1 eval_seg_chunk_f64 0-ULP");
        cbmc_assert_f64_0ulp_poszero(out_sids[j], ref0, "col_w1 eval_sids_chunk_f64 0-ULP");
        cbmc_assert_f64_0ulp_poszero(out_tr[j], ref_lr, "col_w1 eval_tile_inline_chunk_f64 0-ULP");
        cbmc_assert_f64_0ulp_poszero(ent0, ref0, "col_w1 eval_entry 0-ULP");
    }
    if (V.col_w1_finished == 1u && !all_ones && vals[1] > 1u) *hit_cov0 = 1;
    if (V.col_w1_finished == 0u && all_ones) *hit_cov1 = 1;
}

void harness_val_eval_col_w1_parity(void) {
#if defined(__CPROVER__) && defined(SSCM_VERIFY_ELEM_UF)
    cbmc_uf_seed();
#endif
    int32_t col_cuts[2] = {0, 2};
    sscm_store St = {0};
    St.n_rows = 2;
    St.total_nnz = 4ULL;
    St.L.n_cols = 2;
    St.L.grid_cols = 1;
    St.L.col_cuts[0] = col_cuts[0];
    St.L.col_cuts[1] = col_cuts[1];

    double cvec[2] = {(double)cbmc_range_u32(0u, 8u) * 0.25, (double)cbmc_range_u32(1u, 8u) * 0.25};
#if defined(__CPROVER__) && defined(SSCM_VERIFY_ELEM_UF)
    double r_post_arr[2] = {(double)cbmc_range_i32(-2, 2) * 0.5, -2.0};
    double c_post_arr[2] = {(double)cbmc_range_i32(-2, 2) * 0.5, 0.5};
#else
    double r_post_arr[2] = {(double)cbmc_range_i32(-2, 2) * 0.5, 1.5};
    double c_post_arr[2] = {(double)cbmc_range_i32(-2, 2) * 0.5, 0.75};
#endif

#ifdef SSCM_COLW1_GOP
    int32_t gop = SSCM_COLW1_GOP;
#else
    int32_t gop = (cbmc_range_u32(0u, 1u) == 0u) ? SSCM_OP_SQRT : SSCM_OP_LOG1P;
#endif
    int hit_cov0 = 0, hit_cov1 = 0;

#if defined(__CPROVER__) && defined(SSCM_VERIFY_ELEM_UF)
    uint32_t v1_gt1 = cbmc_range_u32(2u, 16u);
    /* (a) col_w1_finished == 1 (!r_post && !c_post): mixed [1, v1_gt1] across all 4 vt modes + all_ones + ng == 0 */
    check_col_w1_cfg(&St, cvec, r_post_arr, c_post_arr, gop, SSCM_VT_F64,  0, 0, 0, v1_gt1, &hit_cov0, &hit_cov1);
    check_col_w1_cfg(&St, cvec, r_post_arr, c_post_arr, gop, SSCM_VT_F32,  0, 0, 0, v1_gt1, &hit_cov0, &hit_cov1);
    check_col_w1_cfg(&St, cvec, r_post_arr, c_post_arr, gop, SSCM_VT_INT,  0, 0, 0, v1_gt1, &hit_cov0, &hit_cov1);
    check_col_w1_cfg(&St, cvec, r_post_arr, c_post_arr, gop, SSCM_VT_BOOL, 0, 0, 0, v1_gt1, &hit_cov0, &hit_cov1);
    check_col_w1_cfg(&St, cvec, r_post_arr, c_post_arr, gop, SSCM_VT_F64,  0, 0, 1, 1u,     &hit_cov0, &hit_cov1);
    check_col_w1_cfg(&St, cvec, r_post_arr, c_post_arr, gop, SSCM_VT_INT,  0, 0, 0, 1u,     &hit_cov0, &hit_cov1);
    /* (b) col_w1_finished == 0 (r_post, c_post, and r_post+c_post) across all 4 vt modes + all_ones & mixed [1, v1_gt1] */
    check_col_w1_cfg(&St, cvec, r_post_arr, c_post_arr, gop, SSCM_VT_F64,  1, 0, 1, 1u,     &hit_cov0, &hit_cov1);
    check_col_w1_cfg(&St, cvec, r_post_arr, c_post_arr, gop, SSCM_VT_F32,  0, 1, 0, v1_gt1, &hit_cov0, &hit_cov1);
    check_col_w1_cfg(&St, cvec, r_post_arr, c_post_arr, gop, SSCM_VT_INT,  1, 1, 0, v1_gt1, &hit_cov0, &hit_cov1);
    check_col_w1_cfg(&St, cvec, r_post_arr, c_post_arr, gop, SSCM_VT_BOOL, 1, 1, 0, v1_gt1, &hit_cov0, &hit_cov1);
#else
    static const uint8_t vts[4] = {SSCM_VT_F64, SSCM_VT_F32, SSCM_VT_INT, SSCM_VT_BOOL};
    uint8_t vt = vts[cbmc_range_u32(0u, 3u)];
    int use_rpost = (int)cbmc_range_u32(0u, 1u);
    int use_cpost = (int)cbmc_range_u32(0u, 1u);
    int all_ones = (int)cbmc_range_u32(0u, 1u);
    uint32_t v1 = cbmc_range_u32(1u, 16u);
    check_col_w1_cfg(&St, cvec, r_post_arr, c_post_arr, gop, vt, use_rpost, use_cpost, all_ones, v1, &hit_cov0, &hit_cov1);
#endif

    SSCM_COVER(hit_cov0);
    SSCM_COVER(hit_cov1);
}

/* 3. Exact IEEE-754 QF_BVFP proofs closing compositional fast-path specialization identities:
 *    (a) For all binary64 z with u64(z) <= 0x432FFFFFFFFFFFFFULL (+0.0 <= z < 2^52),
 *        vmath_scalar_log1p_nonneg_reduce_f64(z) === vmath_scalar_log1p_reduce_f64(z) bit-for-bit,
 *        and at z == +0.0, vmath_scalar_log1p_poly_f64(+0.0, +0.0, +0.0, 1.0) === +0.0.
 *    (b) For all uint32_t u and binary64 (row_scale, scale2), vmath.h's fast_nonneg predicate
 *        guarantees u64(scaled) <= 0x432FFFFFFFFFFFFFULL (+0.0 <= scaled < 2^52, zero intermediate
 *        overflow/NaN/-0.0), and ((double)u * 1.0) === (double)u bit-for-bit.
 */
void harness_vmath_fastpath_identities(void) {
#if !defined(SSCM_VMATH_FP_PART) || SSCM_VMATH_FP_PART == 1
    uint64_t z_bits = nondet_u64();
#ifdef __CPROVER__
    SSCM_ASSUME(z_bits <= 0x432FFFFFFFFFFFFFULL);
#else
    if (z_bits > 0x432FFFFFFFFFFFFFULL) {
        static const uint64_t k_edges[8] = {
            0x0000000000000000ULL, 0x0000000000000001ULL,
            0x0010000000000000ULL, 0x3FDA827999FCEF32ULL,
            0x3FF0000000000000ULL, 0x4000000000000000ULL,
            0x4320000000000000ULL, 0x432FFFFFFFFFFFFFULL
        };
        z_bits = (z_bits & 1ULL) ? k_edges[(z_bits >> 1) & 7ULL] : (z_bits % 0x4330000000000000ULL);
    }
#endif
    double z = vmath_u64_to_f64(z_bits);
    int is_spec = 0;
    double spec_val = 0.0, fg = 0.0, kg = 0.0, crg = 0.0, scg = 0.0;
    double fn = 0.0, kn = 0.0, crn = 0.0, scn = 0.0;
    vmath_scalar_log1p_reduce_f64(z, &is_spec, &spec_val, &fg, &kg, &crg, &scg);
    vmath_scalar_log1p_nonneg_reduce_f64(z, &fn, &kn, &crn, &scn);

    SSCM_ASSERT(vmath_f64_to_u64(fn) == vmath_f64_to_u64(fg), "log1p nonneg vs general f 0-ULP");
    SSCM_ASSERT(vmath_f64_to_u64(kn) == vmath_f64_to_u64(kg), "log1p nonneg vs general k 0-ULP");
    SSCM_ASSERT(vmath_f64_to_u64(crn) == vmath_f64_to_u64(crg), "log1p nonneg vs general c_raw 0-ULP");
    SSCM_ASSERT(vmath_f64_to_u64(scn) == vmath_f64_to_u64(scg), "log1p nonneg vs general sc_scale 0-ULP");
    if (z_bits == 0ULL) {
        double p0 = vmath_scalar_log1p_poly_f64(fn, kn, crn, scn);
        SSCM_ASSERT(is_spec == 1 && vmath_f64_to_u64(spec_val) == 0ULL, "+0.0 spec_val");
        SSCM_ASSERT(vmath_f64_to_u64(p0) == 0ULL, "log1p poly(+0.0) === +0.0");
    } else {
        SSCM_ASSERT(is_spec == 0, "positive z < 2^52 is non-special");
    }

    uint32_t u0 = nondet_u32();
    double u0_d = (double)u0;
    SSCM_ASSERT(vmath_f64_to_u64(u0_d * 1.0) == vmath_f64_to_u64(u0_d), "(double)u * 1.0 === (double)u");

    SSCM_COVER(z_bits == 0ULL);
    SSCM_COVER(z_bits > 0ULL && kn == 0.0);
    SSCM_COVER(kn > 0.0);
#endif

#if !defined(SSCM_VMATH_FP_PART) || SSCM_VMATH_FP_PART == 2
    /* Part 2A (`has_s2 == 0`): `fast_nonneg` guarantees `u64((double)u * row_scale) <= 0x432FFFFFFFFFFFFFULL`,
     * AND Part 2B (2-factor monotonicity bridge Lemma B1 for `has_s2 == 1`):
     * for all `uint32_t u` and `u64(row_scale) < 0x7CB0000000000000ULL`,
     * `u64((double)u * row_scale) <= u64(4294967296.0 * row_scale)` (`2^32 * row_scale`, exact exponent +32). */
    {
        uint32_t u = nondet_u32();
        double u_d = (double)u;
        uint64_t rs_b = nondet_u64();
#ifndef __CPROVER__
        if ((rs_b & 3ULL) == 0ULL) rs_b = rs_b % 0x4120000000000000ULL;
#endif
        double row_scale = vmath_u64_to_f64(rs_b);
        int rs_ok = (vmath_f64_to_u64(row_scale) < 0x7CB0000000000000ULL);
        if (rs_ok) {
            double p1 = u_d * row_scale;
            double p1_ub = 4294967296.0 * row_scale;
            SSCM_ASSERT(
                vmath_f64_to_u64(p1) <= vmath_f64_to_u64(p1_ub),
                "Lemma B1: +0.0 <= (double)u * row_scale <= 2^32 * row_scale"
            );
            if (row_scale < 1048576.0) {
                SSCM_ASSERT(
                    vmath_f64_to_u64(p1) <= 0x432FFFFFFFFFFFFFULL,
                    "fast_nonneg (has_s2==0) guarantees +0.0 <= scaled < 2^52"
                );
            }
        }
        int fast_nonneg0 = rs_ok && (row_scale < 1048576.0);
        SSCM_COVER(fast_nonneg0 == 0);
    }
#endif

#if !defined(SSCM_VMATH_FP_PART) || SSCM_VMATH_FP_PART == 3
    /* Part 3 (Lemma B2a — Power-of-2 Exponent Shift & `fast_nonneg` Exponent-Sum Invariant for `has_s2 == 1`):
     *   For all `rs_b < 0x7CB0000000000000ULL`:
     *     - if `e_rs == 0` (subnormal/+0.0): `u64(2^32 * row_scale) < 0x0210000000000000ULL` (`< 2^-990`);
     *     - if `e_rs >= 1` (normal): `u64(2^32 * row_scale) == rs_b + 0x0200000000000000ULL` (`e_ub == e_rs + 32`).
     *   Combined with `fast_nonneg` (`e_rs + e_s2 <= 2064`), every `p1_bits <= u64(2^32 * row_scale)` satisfies:
     *     `p1_bits < 0x0210000000000000ULL || e_s2 == 0 || (e_p1 <= 2026 && e_p1 + e_s2 <= 2096)`. */
    {
        uint64_t rs_b = nondet_u64();
        uint64_t s2_b = nondet_u64();
#ifndef __CPROVER__
        if ((rs_b & 3ULL) == 0ULL) {
            rs_b = rs_b % 0x4120000000000000ULL;
            s2_b = 0x3FF0000000000000ULL;
        }
#endif
        double row_scale = vmath_u64_to_f64(rs_b);
        double scale2 = vmath_u64_to_f64(s2_b);
        int rs_ok = (vmath_f64_to_u64(row_scale) < 0x7CB0000000000000ULL);
        uint64_t ub_bits = 0ULL;
        if (rs_ok) {
            ub_bits = vmath_f64_to_u64(4294967296.0 * row_scale);
            uint64_t e_rs = rs_b >> 52;
            if (e_rs == 0ULL) {
                SSCM_ASSERT(ub_bits < 0x0210000000000000ULL, "subnormal row_scale * 2^32 < 2^-990");
            } else {
                SSCM_ASSERT(ub_bits == rs_b + 0x0200000000000000ULL, "normal row_scale * 2^32 exact exponent +32");
            }
        }
        int fast_nonneg1 = rs_ok &&
                           (vmath_f64_to_u64(scale2) < 0x7FF0000000000000ULL) &&
                           (((rs_b >> 52) + (s2_b >> 52)) <= 2064ULL) &&
                           ((row_scale * scale2) < 1048576.0);
        if (fast_nonneg1) {
            uint64_t p1_bits = cbmc_range_u64(0ULL, ub_bits);
            uint64_t e_p1 = p1_bits >> 52;
            uint64_t e_s2 = s2_b >> 52;
            int in_regime = (p1_bits < 0x0210000000000000ULL) ||
                            (e_s2 == 0ULL) ||
                            (e_p1 >= 1ULL && e_p1 <= 2026ULL && e_s2 >= 1ULL && (e_p1 + e_s2 <= 2096ULL));
            SSCM_ASSERT(in_regime, "Lemma B2a: fast_nonneg maps (p1, scale2) into bounded exponent regime");
        }
        SSCM_COVER(fast_nonneg1 == 1);
    }
#endif

#if !defined(SSCM_VMATH_FP_PART) || SSCM_VMATH_FP_PART == 4
    /* Part 4 (Lemma B2b — Single-Multiplier IEEE-754 Product Bound closing Lemma B2 with 0 coupled multipliers):
     *   Across all `(p1_bits, s2_b)` in Lemma B2a's regime (`p1_bits < 0x0210000000000000 || e_s2 == 0 ||
     *   (1 <= e_p1 <= 2026 && 1 <= e_s2 <= 2046 && e_p1 + e_s2 <= 2096)`),
     *   `u64(p1 * scale2) <= 0x432FFFFFFFFFFFFFULL` (`+0.0 <= scaled < 2^52`, zero NaN/-0.0/overflow)! */
    {
        uint64_t p1_bits = nondet_u64();
        uint64_t s2_b = nondet_u64();
#ifdef __CPROVER__
        SSCM_ASSUME(p1_bits < 0x7EB0000000000000ULL && s2_b < 0x7FF0000000000000ULL);
#else
        p1_bits %= 0x4320000000000000ULL;
        s2_b = 0x3FF0000000000000ULL;
#endif
        uint64_t e_p1 = p1_bits >> 52;
        uint64_t e_s2 = s2_b >> 52;
        int in_regime = (p1_bits < 0x0210000000000000ULL) ||
                        (e_s2 == 0ULL) ||
                        (e_p1 >= 1ULL && e_p1 <= 2026ULL && e_s2 >= 1ULL && (e_p1 + e_s2 <= 2096ULL));
        if (in_regime) {
            double scaled = vmath_u64_to_f64(p1_bits) * vmath_u64_to_f64(s2_b);
            SSCM_ASSERT(
                vmath_f64_to_u64(scaled) <= 0x432FFFFFFFFFFFFFULL,
                "Lemma B2b: fast_nonneg (has_s2==1) guarantees +0.0 <= scaled < 2^52"
            );
        }
        SSCM_COVER(in_regime && e_p1 >= 33ULL && (e_p1 + e_s2 <= 2096ULL));
    }
#endif
}

#ifndef __CPROVER__
int main(void) {
    CBMC_RUN_HARNESS(harness_scan_csr_rollback, 6000ULL);
    CBMC_RUN_HARNESS(harness_dedup_uint32, 50000ULL);
    CBMC_RUN_HARNESS(harness_val_eval_4tier_parity, 6000ULL);
    CBMC_RUN_HARNESS(harness_val_eval_col_w1_parity, 3000ULL);
    CBMC_RUN_HARNESS(harness_vmath_fastpath_identities, 10000ULL);
    return CBMC_FINISH_CONCRETE();
}
#endif
