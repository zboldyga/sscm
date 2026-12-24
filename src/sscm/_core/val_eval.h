/* val_eval.h: Zero-preserving Layer-1 nonzero evaluator (`phi_core`) + post-axis scales (`r_post`, `c_post`)
   + per-row 64-entry `< 64` bitmask LUT (`SSCM_EVAL_LUT`) + branchless SIMD chunk evaluators (`vmath.h`)
   + O(n) partition row bucketer. */
#ifndef SSCM_VAL_EVAL_H
#define SSCM_VAL_EVAL_H

#include <math.h>
#include <stdint.h>
#include <stdlib.h>
#include <string.h>
#include "format.h"
#include "svec.h"
#include "vmath.h"

/* Zero-preserving Layer-1 opcodes (`phi_core(0) == 0`) */
#define SSCM_OP_ROWMUL  1  /* v *= vec[ro] */
#define SSCM_OP_COLMUL  2  /* v *= vec_st[sid] (or vec[co] when has_dup_cols) */
#define SSCM_OP_MUL     3  /* v *= arg */
#define SSCM_OP_LOG1P   4  /* arg == 0: log1p(v); arg == 2: log1p(v)/ln(2); arg == 10: log1p(v)/ln(10) */
#define SSCM_OP_EXPM1   5  /* arg == 0: expm1(v); arg == 2: expm1(v*ln(2)); arg == 10: expm1(v*ln(10)) */
#define SSCM_OP_SQRT    6  /* sqrt(v) */
#define SSCM_OP_ASINH   7  /* asinh(v) */
#define SSCM_OP_POW     8  /* pow(v, arg) with arg > 0 */
#define SSCM_OP_CLIP    9  /* fmin(fmax(v, arg), arg2) with arg <= 0 <= arg2 */
#define SSCM_OP_GT     10  /* (double)(v > (vec ? vec[ro] : arg)) with threshold >= 0 */
#define SSCM_OP_ABS    11  /* fabs(v) */
#define SSCM_OP_SIGN   12  /* (v > 0) - (v < 0) */
#define SSCM_OP_FLOOR  13  /* floor(v) */
#define SSCM_OP_CEIL   14  /* ceil(v) */
#define SSCM_OP_RINT   15  /* rint(v) */
#define SSCM_OP_TRUNC    16  /* trunc(v) */
#define SSCM_OP_BOOL     17  /* (v != 0.0) ? 1.0 : 0.0 (including NaN != 0.0 -> 1.0) */
#define SSCM_OP_INT_CAST 18  /* C/NumPy modular integer cast: arg in {1:i8,2:u8,3:i16,4:u16,5:i32,6:u32,7:i64,8:u64} */
#define SSCM_OP_MAX      18

/* Evaluation tiers */
#define SSCM_EVAL_RAW     0  /* nops == 0, r_post == NULL, c_post == NULL, vt != BOOL, vt != F32 */
#define SSCM_EVAL_LUT   1  /* phi_core has no COLMUL -> per-row 64-entry `< 64` LUT + SIMD `>= 64` chunk fallback */
#define SSCM_EVAL_INLINE  2  /* phi_core contains COLMUL -> contiguous SIMD vector tape per chunk */

#define SSCM_INV_LN2  1.442695040888963407359924681001892137
#define SSCM_INV_LN10 0.434294481903251827651128918916605082
#define SSCM_LN2      0.693147180559945309417232121458176568
#define SSCM_LN10     2.302585092994045684017991454684364208

static inline uint8_t sscm_classify_eval_mode(const sscm_view *V) {
    if (V->nops == 0 && !V->r_post && !V->c_post && V->vt != SSCM_VT_BOOL && V->vt != SSCM_VT_F32) {
        return SSCM_EVAL_RAW;
    }
    for (int32_t i = 0; i < V->nops; i++) {
        if (V->op_codes[i] == SSCM_OP_COLMUL) return SSCM_EVAL_INLINE;
    }
    return SSCM_EVAL_LUT;
}

static inline void sscm_init_view_eval(sscm_view *V) {
    V->eval_mode = sscm_classify_eval_mode(V);
    V->is_scale_log1p = 0u;
    V->scale_s1_mode = 0u;
    V->scale_s2_mode = 0u;
    V->log_base_mode = 0u;
    if (V->eval_mode == SSCM_EVAL_LUT && V->nops >= 1 && V->nops <= 3 &&
        V->op_codes[V->nops - 1] == SSCM_OP_LOG1P) {
        int ok = 1;
        uint8_t m0 = 0u, m1 = 0u;
        if (V->nops >= 2) {
            int32_t c0 = V->op_codes[0];
            if (c0 == SSCM_OP_ROWMUL && V->op_vecs && V->op_vecs[0]) m0 = 1u;
            else if (c0 == SSCM_OP_MUL) m0 = 2u;
            else ok = 0;
        }
        if (V->nops == 3 && ok) {
            int32_t c1 = V->op_codes[1];
            if (c1 == SSCM_OP_ROWMUL && V->op_vecs && V->op_vecs[1]) m1 = 1u;
            else if (c1 == SSCM_OP_MUL) m1 = 2u;
            else ok = 0;
        }
        if (ok) {
            double la = V->op_args ? V->op_args[V->nops - 1] : 0.0;
            V->is_scale_log1p = 1u;
            V->scale_s1_mode = m0;
            V->scale_s2_mode = m1;
            V->log_base_mode = (la == 2.0) ? 1u : ((la == 10.0) ? 2u : 0u);
        }
    }
}

SSCM_INLINE int sscm_vt_mode(const sscm_view *V) {
    if (V->vt == SSCM_VT_F32) return 1;
    if (V->vt == SSCM_VT_INT) return 2;
    if (V->vt == SSCM_VT_BOOL) return 3;
    return 0;
}

SSCM_INLINE double sscm_op_rvec_at(const sscm_view *V, int32_t i, int64_t ro) {
    const double *p = V->op_vecs[i];
    uint8_t k = V->op_vec_kinds ? V->op_vec_kinds[i] : SSCM_VEC_RAW;
    if (SSCM_LIKELY(k == SSCM_VEC_RAW)) return p[ro];
    return p[sscm_svec_get((const sscm_svec *)V->op_vec_codes[i], ro)];
}

SSCM_INLINE double sscm_rpost_at(const sscm_view *V, int64_t ro) {
    const double *p = V->r_post;
    if (SSCM_LIKELY(V->r_post_kind == SSCM_VEC_RAW)) return p[ro];
    return p[sscm_svec_get((const sscm_svec *)V->r_post_codes, ro)];
}

SSCM_INLINE uint64_t sscm_f64_to_u64_mod(double v) {
#ifdef __CPROVER__
    /* Exact UB-free IEEE-754 binary64 `trunc(v) mod 2^64` (avoids `fmod` / `floatbv_mod`, unsupported in CBMC SMT2). */
    uint64_t bits = vmath_f64_to_u64(v);
    unsigned biased_exp = (unsigned)((bits >> 52) & 0x7FFULL);
    if (biased_exp < 1023u || biased_exp == 2047u) return 0ULL;
    unsigned exp = biased_exp - 1023u;
    if (exp >= 116u) return 0ULL;
    uint64_t sig = (1ULL << 52) | (bits & 0x000FFFFFFFFFFFFFULL);
    uint64_t mag = (exp <= 52u) ? (sig >> (52u - exp)) : (sig << (exp - 52u));
    return (bits >> 63) ? (0ULL - mag) : mag;
#else
    if (!isfinite(v)) return 0ULL;
    double t = trunc(v);
    if (t >= 0.0 && t < 18446744073709551616.0) {
        return (t < 9223372036854775808.0)
            ? (uint64_t)(int64_t)t
            : ((uint64_t)(int64_t)(t - 9223372036854775808.0) + 9223372036854775808ULL);
    }
    if (t < 0.0 && t >= -9223372036854775808.0) {
        return (uint64_t)(int64_t)t;
    }
    double rem = fmod(t, 18446744073709551616.0);
    if (rem < 0.0) rem += 18446744073709551616.0;
    if (rem >= 18446744073709551616.0) return 0ULL;
    return (rem < 9223372036854775808.0)
        ? (uint64_t)(int64_t)rem
        : ((uint64_t)(int64_t)(rem - 9223372036854775808.0) + 9223372036854775808ULL);
#endif
}

SSCM_INLINE double sscm_int_cast_f64(double v, int mode, int keep_tc64) {
    if (mode == 9) return (double)(float)v;
    uint64_t u = sscm_f64_to_u64_mod(v);
    switch (mode) {
    case 1: return (double)(int8_t)(uint8_t)u;
    case 2: return (double)(uint8_t)u;
    case 3: return (double)(int16_t)(uint16_t)u;
    case 4: return (double)(uint16_t)u;
    case 5: return (double)(int32_t)(uint32_t)u;
    case 6: return (double)(uint32_t)u;
    case 7: return (double)(int64_t)u;
    default:
        /* When `uint64` (`mode == 8`) is the terminal op of an integer view (`keep_tc64`), carry `[2^63, 2^64)`
           via exact signed `(double)(int64_t)u` so `sscm_f64_to_u64_mod` recovers all 64 bits losslessly! */
        return (keep_tc64 && u >= 9223372036854775808ULL) ? (double)(int64_t)u : (double)u;
    }
}

/* Evaluate `phi_core(x; ro, co, sid)` WITHOUT `r_post` / `c_post` / final `vt` cast.
   Uses `vmath_scalar_*_f64` so scalar fallbacks and SIMD chunk evaluations are 0-ULP bit-identical. */
SSCM_INLINE double sscm_eval_core_only(const sscm_view *V, int64_t ro, int32_t co, int32_t sid, uint32_t x) {
    double v = (double)x;
    for (int32_t i = 0; i < V->nops; i++) {
        int32_t code = V->op_codes[i];
        double a = V->op_args[i];
        switch (code) {
        case SSCM_OP_ROWMUL:
            v *= sscm_op_rvec_at(V, i, ro);
            break;
        case SSCM_OP_COLMUL:
            v *= V->has_dup_cols ? V->op_vecs[i][co] : V->op_vecs[i][sid];
            break;
        case SSCM_OP_MUL:
            v *= a;
            break;
        case SSCM_OP_LOG1P:
            v = vmath_scalar_log1p_f64(v);
            if (a == 2.0) v *= SSCM_INV_LN2;
            else if (a == 10.0) v *= SSCM_INV_LN10;
            break;
        case SSCM_OP_EXPM1:
            if (a == 2.0) v *= SSCM_LN2;
            else if (a == 10.0) v *= SSCM_LN10;
            v = vmath_scalar_expm1_f64(v);
            break;
        case SSCM_OP_SQRT:
            v = sqrt(v);
            break;
        case SSCM_OP_ASINH:
            v = vmath_scalar_asinh_f64(v);
            break;
        case SSCM_OP_POW:
            v = vmath_scalar_pow_f64(v, a);
            break;
        case SSCM_OP_CLIP: {
            double hi = V->op_args2[i];
            if (v < a) v = a;
            if (v > hi) v = hi;
            break;
        }
        case SSCM_OP_GT: {
            double thr = V->op_vecs[i] ? sscm_op_rvec_at(V, i, ro) : a;
            v = (v > thr) ? 1.0 : 0.0;
            break;
        }
        case SSCM_OP_ABS:
            v = fabs(v);
            break;
        case SSCM_OP_SIGN:
            v = (v > 0.0) ? 1.0 : ((v < 0.0) ? -1.0 : 0.0);
            break;
        case SSCM_OP_FLOOR:
            v = floor(v);
            break;
        case SSCM_OP_CEIL:
            v = ceil(v);
            break;
        case SSCM_OP_RINT:
            v = rint(v);
            break;
        case SSCM_OP_TRUNC:
            v = trunc(v);
            break;
        case SSCM_OP_BOOL:
            v = (v != 0.0) ? 1.0 : 0.0;
            break;
        case SSCM_OP_INT_CAST: {
            int tc64 = (i + 1 == V->nops && !V->r_post && !V->c_post && V->vt == SSCM_VT_INT);
            v = sscm_int_cast_f64(v, (int)a, tc64);
            break;
        }
        default:
            break;
        }
    }
    return v;
}

SSCM_INLINE double sscm_finish_vt(const sscm_view *V, double v) {
    if (V->vt == SSCM_VT_F32) v = (double)(float)v;
    else if (V->vt == SSCM_VT_BOOL) v = (v != 0.0) ? 1.0 : 0.0;
    else if (V->vt == SSCM_VT_INT) v = trunc(v);
    return (v == 0.0) ? 0.0 : v; /* canonicalize -0.0 -> +0.0 */
}

/* Evaluate `phi_core` across a contiguous vector `buf[0..n)` in L1 using `vmath.h` SIMD primitives.
   For `SSCM_OP_COLMUL` (`!V->has_dup_cols`), pass either `(glo, ids)` (`sid = glo + ids[j]`) or `sids` (`sid = sids[j]`).
   Marked `SSCM_NOINLINE` so all callers share one L1I-resident SIMD opcode dispatcher without spilling outer-loop registers. */
SSCM_NOINLINE void sscm_eval_core_vec_f64(
    const sscm_view *V, int64_t ro, uint32_t glo, const uint32_t *ids, const int32_t *sids,
    double *buf, size_t n
) {
    for (int32_t i = 0; i < V->nops; i++) {
        int32_t code = V->op_codes[i];
        double a = V->op_args[i];
        switch (code) {
        case SSCM_OP_ROWMUL:
            vmath_scale_f64(buf, sscm_op_rvec_at(V, i, ro), n);
            break;
        case SSCM_OP_COLMUL: {
            const double *SSCM_RESTRICT cv = V->op_vecs[i];
            if (ids) {
                const double *SSCM_RESTRICT cseg = cv + glo;
                for (size_t j = 0u; j < n; j++) buf[j] *= cseg[ids[j]];
            } else {
                for (size_t j = 0u; j < n; j++) buf[j] *= cv[sids[j]];
            }
            break;
        }
        case SSCM_OP_MUL:
            vmath_scale_f64(buf, a, n);
            break;
        case SSCM_OP_LOG1P:
            vmath_log1p_f64(buf, buf, n);
            if (a == 2.0) vmath_scale_f64(buf, SSCM_INV_LN2, n);
            else if (a == 10.0) vmath_scale_f64(buf, SSCM_INV_LN10, n);
            break;
        case SSCM_OP_EXPM1:
            if (a == 2.0) vmath_scale_f64(buf, SSCM_LN2, n);
            else if (a == 10.0) vmath_scale_f64(buf, SSCM_LN10, n);
            vmath_expm1_f64(buf, buf, n);
            break;
        case SSCM_OP_SQRT:
            vmath_sqrt_f64(buf, buf, n);
            break;
        case SSCM_OP_ASINH:
            vmath_asinh_f64(buf, buf, n);
            break;
        case SSCM_OP_POW:
            vmath_pow_f64(buf, buf, a, n);
            break;
        case SSCM_OP_CLIP:
            vmath_clip_f64(buf, buf, a, V->op_args2[i], n);
            break;
        case SSCM_OP_GT:
            vmath_gt_f64(buf, buf, V->op_vecs[i] ? sscm_op_rvec_at(V, i, ro) : a, n);
            break;
        case SSCM_OP_ABS:
            vmath_abs_f64(buf, buf, n);
            break;
        case SSCM_OP_SIGN:
            vmath_sign_f64(buf, buf, n);
            break;
        case SSCM_OP_FLOOR:
            vmath_floor_f64(buf, buf, n);
            break;
        case SSCM_OP_CEIL:
            vmath_ceil_f64(buf, buf, n);
            break;
        case SSCM_OP_RINT:
            vmath_rint_f64(buf, buf, n);
            break;
        case SSCM_OP_TRUNC:
            vmath_trunc_f64(buf, buf, n);
            break;
        case SSCM_OP_BOOL:
            for (size_t j = 0u; j < n; j++) buf[j] = (buf[j] != 0.0) ? 1.0 : 0.0;
            break;
        case SSCM_OP_INT_CAST: {
            int im = (int)a;
            int tc64 = (i + 1 == V->nops && !V->r_post && !V->c_post && V->vt == SSCM_VT_INT);
            for (size_t j = 0u; j < n; j++) buf[j] = sscm_int_cast_f64(buf[j], im, tc64);
            break;
        }
        default:
            break;
        }
    }
}

/* Per-row 64-entry `< 64` bitmask LUT (`SSCM_EVAL_LUT`, 584 B — fits comfortably in 32 KB L1D cache):
   - Zero `memset` required on init: `valid_mask = 3ULL` tracks populated `< 64` slots directly.
   - Single `double lut[64]` array (f32 callers convert via 1-cycle register `fcvt`/`vcvtsd2ss`, halving cache footprint).
   - 1-bit adaptive `has_hi` predictor flips to `1` on high-count (`Smart-seq2`/`Bulk`) rows to bypass per-entry `< 64` checks. */
typedef struct {
#if defined(__CPROVER__) && defined(SSCM_VERIFY_DIRECT_VAL_EVAL)
    double lut[2];
#elif defined(__CPROVER__)
    /* Size 65 > CBMC's default field-sensitivity threshold (64) avoids 64-way floatbv scalarization muxes */
    double lut[65];
#else
    double lut[64];
#endif
    uint64_t valid_mask;
    int64_t ro;
    double r_mul;
    double row_scale;
    double scale2;
    double log_mul;
    double w1;
    float w1_f32;
    uint8_t has_r;
    uint8_t has_c;
    uint8_t is_scale_log1p;
    uint8_t has_s2;
    uint8_t has_post_r2;
    uint8_t has_hi;
} sscm_row_lut;

#ifdef __CPROVER__
/* Under `--max-field-sensitivity-array-size 0`, CBMC 6.11's SMT2 backend emits malformed `concat(fp)` on
   arrays of structs containing `float`/`double` fields. Represent `luts[K]` as `K` scalar structs + a pointer array! */
#define SSCM_DECL_ROW_LUTS_KMC(name) \
    sscm_row_lut name##_s0 = {0}, name##_s1 = {0}; \
    sscm_row_lut *const name[2] = {&name##_s0, &name##_s1}
#define SSCM_DECL_ROW_LUTS_TR(name) \
    sscm_row_lut name##_s0 = {0}, name##_s1 = {0}, name##_s2 = {0}, name##_s3 = {0}; \
    sscm_row_lut *const name[4] = {&name##_s0, &name##_s1, &name##_s2, &name##_s3}
#define SSCM_LUT_ARR_T sscm_row_lut *const *
#define SSCM_LUT_AT(name, idx) ((name)[(idx)])
#else
#define SSCM_DECL_ROW_LUTS_KMC(name) sscm_row_lut name[SSCM_KMC] = {0}
#define SSCM_DECL_ROW_LUTS_TR(name)  sscm_row_lut name[SSCM_TR_LUT_CAP] = {0}
#define SSCM_LUT_ARR_T sscm_row_lut *
#define SSCM_LUT_AT(name, idx) (&(name)[(idx)])
#endif

SSCM_NOINLINE double sscm_lut_compute_miss_general(const sscm_row_lut *L, const sscm_view *V, uint32_t x) {
    double v = sscm_eval_core_only(V, L->ro, 0, 0, x);
    if (L->has_r) v *= L->r_mul;
    if (!L->has_c) v = sscm_finish_vt(V, v);
    return v;
}

static inline double sscm_lut_compute_miss(const sscm_row_lut *L, const sscm_view *V, uint32_t x) {
    if (SSCM_LIKELY(V->is_scale_log1p)) {
        double scaled = (double)x * L->row_scale;
        if (L->has_s2) scaled *= L->scale2;
        double v = vmath_scalar_log1p_f64(scaled) * L->log_mul;
        if (L->has_post_r2) v *= L->r_mul;
        if (!L->has_c) v = sscm_finish_vt(V, v);
        return v;
    }
    return sscm_lut_compute_miss_general(L, V, x);
}

static inline void sscm_lut_setup_params(sscm_row_lut *L, const sscm_view *V, int64_t ro) {
    L->ro = ro;
    L->has_r = (V->r_post != NULL);
    L->r_mul = V->r_post ? sscm_rpost_at(V, ro) : 1.0;
    L->has_c = (V->c_post != NULL);
    L->is_scale_log1p = V->is_scale_log1p;
    L->has_hi = 0u;
    if (V->is_scale_log1p) {
        L->row_scale = (V->scale_s1_mode == 1u)
                           ? sscm_op_rvec_at(V, 0, ro)
                           : ((V->scale_s1_mode == 2u) ? V->op_args[0] : 1.0);
        L->has_s2 = (V->scale_s2_mode != 0u);
        L->scale2 = L->has_s2
                        ? ((V->scale_s2_mode == 1u) ? sscm_op_rvec_at(V, 1, ro) : V->op_args[1])
                        : 1.0;
        if (V->log_base_mode == 0u) {
            L->log_mul = L->has_r ? L->r_mul : 1.0;
            L->has_post_r2 = 0u;
        } else {
            L->log_mul = (V->log_base_mode == 1u) ? SSCM_INV_LN2 : SSCM_INV_LN10;
            L->has_post_r2 = L->has_r;
        }
    } else {
        L->row_scale = 1.0;
        L->scale2 = 1.0;
        L->log_mul = 1.0;
        L->has_s2 = 0u;
        L->has_post_r2 = 0u;
    }
}

static inline void sscm_lut_init_with_w1(sscm_row_lut *L, const sscm_view *V, int64_t ro, double w1) {
    sscm_lut_setup_params(L, V, ro);
    L->lut[0] = 0.0;
    L->w1 = w1;
    L->w1_f32 = (float)w1;
    L->lut[1] = w1;
#if defined(__CPROVER__) && defined(SSCM_VERIFY_DIRECT_VAL_EVAL)
    L->valid_mask = 0ULL;
#else
    L->valid_mask = 3ULL;
#endif
}

static inline void sscm_lut_init_from_w1_code(sscm_row_lut *L, const sscm_view *V, int64_t ro, uint32_t c) {
    double rs = V->op_vecs[0][c];
    double w1 = V->w1_dict[c];
    L->ro = ro;
    L->has_r = 0u;
    L->r_mul = 1.0;
    L->has_c = 0u;
    L->is_scale_log1p = V->is_scale_log1p;
    L->has_hi = 0u;
    if (V->is_scale_log1p) {
        L->row_scale = (V->scale_s1_mode == 1u) ? rs : ((V->scale_s1_mode == 2u) ? V->op_args[0] : 1.0);
        L->has_s2 = (V->scale_s2_mode != 0u);
        L->scale2 = L->has_s2 ? V->op_args[1] : 1.0;
        L->log_mul = (V->log_base_mode == 0u) ? 1.0 : ((V->log_base_mode == 1u) ? SSCM_INV_LN2 : SSCM_INV_LN10);
        L->has_post_r2 = 0u;
    } else {
        L->row_scale = 1.0;
        L->scale2 = 1.0;
        L->log_mul = 1.0;
        L->has_s2 = 0u;
        L->has_post_r2 = 0u;
    }
    L->lut[0] = 0.0;
    L->w1 = w1;
    L->w1_f32 = (float)w1;
    L->lut[1] = w1;
#if defined(__CPROVER__) && defined(SSCM_VERIFY_DIRECT_VAL_EVAL)
    L->valid_mask = 0ULL;
#else
    L->valid_mask = 3ULL;
#endif
}

static inline void sscm_lut_init(sscm_row_lut *L, const sscm_view *V, int64_t ro) {
    if (SSCM_LIKELY(V->w1_dict != NULL)) {
        uint32_t c = sscm_svec_get((const sscm_svec *)V->op_vec_codes[0], ro);
        sscm_lut_init_from_w1_code(L, V, ro, c);
        return;
    }
    if (SSCM_LIKELY(V->w1_row != NULL)) {
        sscm_lut_init_with_w1(L, V, ro, V->w1_row[ro]);
        return;
    }
    sscm_lut_setup_params(L, V, ro);
    L->lut[0] = 0.0;
    double w1 = sscm_lut_compute_miss(L, V, 1u);
    L->w1 = w1;
    L->w1_f32 = (float)w1;
    L->lut[1] = w1;
#if defined(__CPROVER__) && defined(SSCM_VERIFY_DIRECT_VAL_EVAL)
    L->valid_mask = 0ULL;
#else
    L->valid_mask = 3ULL; /* slots 0 and 1 are valid */
#endif
}

/* Vector evaluate `xs[0..n)` for row `L` (without `c_post`; with `vt` cast iff `!L->has_c`), 0-ULP identical to `sscm_lut_compute_miss`. */
SSCM_NOINLINE void sscm_eval_lut_vec_u32_f64(
    const sscm_row_lut *L, const sscm_view *V, const uint32_t *xs, double *out, size_t n
) {
    if (L->is_scale_log1p && !L->has_c) {
        vmath_scale_log1p_u32_f64(
            xs, out, n,
            L->row_scale, (int)L->has_s2, L->scale2,
            L->log_mul, (int)L->has_post_r2, L->r_mul, sscm_vt_mode(V)
        );
        return;
    }
    vmath_u32_to_f64(xs, out, n);
    if (L->is_scale_log1p) {
        if (L->row_scale != 1.0) vmath_scale_f64(out, L->row_scale, n);
        if (L->has_s2) vmath_scale_f64(out, L->scale2, n);
        vmath_log1p_f64(out, out, n);
        if (L->log_mul != 1.0) vmath_scale_f64(out, L->log_mul, n);
        if (L->has_post_r2) vmath_scale_f64(out, L->r_mul, n);
    } else {
        sscm_eval_core_vec_f64(V, L->ro, 0u, NULL, NULL, out, n);
        if (L->has_r) vmath_scale_f64(out, L->r_mul, n);
    }
    if (!L->has_c) vmath_finish_vt_f64(out, sscm_vt_mode(V), n);
}

SSCM_NOINLINE void sscm_eval_lut_vec_u32_f32(
    const sscm_row_lut *L, const sscm_view *V, const uint32_t *xs, float *out, size_t n
) {
    if (L->is_scale_log1p && !L->has_c) {
        vmath_scale_log1p_u32_f32(
            xs, out, n,
            L->row_scale, (int)L->has_s2, L->scale2,
            L->log_mul, (int)L->has_post_r2, L->r_mul, sscm_vt_mode(V)
        );
        return;
    }
    double tmp[64];
    sscm_eval_lut_vec_u32_f64(L, V, xs, tmp, n);
    vmath_f64_to_f32(tmp, out, n);
}

/* Populate any cold `< 64` slots requested by `miss` (`miss & ~L->valid_mask`) in one SIMD batch. */
SSCM_NOINLINE void sscm_lut_fill_mask(sscm_row_lut *L, const sscm_view *V, uint64_t miss) {
    uint32_t mx[64] = {0};
    double mv[64];
    unsigned nm = 0u;
    for (uint64_t w = miss; w; w &= w - 1ULL) {
        mx[nm++] = (uint32_t)ctz64(w);
    }
    sscm_eval_lut_vec_u32_f64(L, V, mx, mv, nm);
    for (unsigned i = 0u; i < nm; i++) {
        L->lut[mx[i]] = mv[i];
    }
    L->valid_mask |= miss;
}

SSCM_NOINLINE void sscm_eval_lut_chunk_hi_f64(
    sscm_row_lut *L, const sscm_view *V, const uint32_t *vals, double *out, unsigned e, uint64_t hi_mask
) {
    unsigned nhi = (unsigned)popcount64(hi_mask);
    if (nhi > 4u) L->has_hi = 1u;
    if (nhi <= VMATH_HYBRID_MAX_HI && nhi < e) {
        uint64_t need = 0ULL;
        for (unsigned j = 0u; j < e; j++) {
            uint32_t x = vals[j];
            need |= (1ULL << ((x < 64u) ? x : 0u));
        }
        uint64_t miss = need & ~L->valid_mask;
        if (miss) sscm_lut_fill_mask(L, V, miss);
        const double *SSCM_RESTRICT tbl = L->lut;
        for (unsigned j = 0u; j < e; j++) {
            uint32_t x = vals[j];
            out[j] = tbl[(x < 64u) ? x : 0u];
        }
        uint32_t hi_x[64] = {0};
        uint8_t hi_p[64];
        double hi_v[64];
        unsigned k = 0u;
        for (uint64_t w = hi_mask; w; w &= w - 1ULL) {
            unsigned u = (unsigned)ctz64(w);
            hi_p[k] = (uint8_t)u;
            hi_x[k] = vals[u];
            k++;
        }
        sscm_eval_lut_vec_u32_f64(L, V, hi_x, hi_v, k);
        for (unsigned i = 0u; i < k; i++) out[hi_p[i]] = hi_v[i];
        return;
    }
    sscm_eval_lut_vec_u32_f64(L, V, vals, out, e);
}

SSCM_NOINLINE void sscm_eval_lut_chunk_hi_f32(
    sscm_row_lut *L, const sscm_view *V, const uint32_t *vals, float *out, unsigned e, uint64_t hi_mask
) {
    unsigned nhi = (unsigned)popcount64(hi_mask);
    if (nhi > 4u) L->has_hi = 1u;
    if (nhi <= VMATH_HYBRID_MAX_HI && nhi < e) {
        uint64_t need = 0ULL;
        for (unsigned j = 0u; j < e; j++) {
            uint32_t x = vals[j];
            need |= (1ULL << ((x < 64u) ? x : 0u));
        }
        uint64_t miss = need & ~L->valid_mask;
        if (miss) sscm_lut_fill_mask(L, V, miss);
        const double *SSCM_RESTRICT tbl = L->lut;
        for (unsigned j = 0u; j < e; j++) {
            uint32_t x = vals[j];
            out[j] = (float)tbl[(x < 64u) ? x : 0u];
        }
        uint32_t hi_x[64] = {0};
        uint8_t hi_p[64];
        float hi_v[64];
        unsigned k = 0u;
        for (uint64_t w = hi_mask; w; w &= w - 1ULL) {
            unsigned u = (unsigned)ctz64(w);
            hi_p[k] = (uint8_t)u;
            hi_x[k] = vals[u];
            k++;
        }
        sscm_eval_lut_vec_u32_f32(L, V, hi_x, hi_v, k);
        for (unsigned i = 0u; i < k; i++) out[hi_p[i]] = hi_v[i];
        return;
    }
    sscm_eval_lut_vec_u32_f32(L, V, vals, out, e);
}

/* Chunk-level `SSCM_EVAL_LUT` evaluator (`e <= 64`):
   - `hi_mask == 0` (all `< 64`): tiny inline warm gather, calling `sscm_lut_fill_mask` only on cold slots.
   - `hi_mask != 0`: out-of-line hybrid `< 64` LUT + compact `>= 64` SIMD or full-chunk SIMD `vmath`. */
static inline void sscm_eval_lut_chunk_mask_f64(
    sscm_row_lut *L, const sscm_view *V, const uint32_t *vals, double *out, unsigned e, uint64_t hi_mask
) {
    if (SSCM_LIKELY(hi_mask == 0ULL)) {
        uint64_t need = 0ULL;
        for (unsigned j = 0u; j < e; j++) need |= (1ULL << vals[j]);
        uint64_t miss = need & ~L->valid_mask;
        if (SSCM_UNLIKELY(miss != 0ULL)) sscm_lut_fill_mask(L, V, miss);
        const double *SSCM_RESTRICT tbl = L->lut;
        for (unsigned j = 0u; j < e; j++) out[j] = tbl[vals[j]];
        return;
    }
    sscm_eval_lut_chunk_hi_f64(L, V, vals, out, e, hi_mask);
}

static inline void sscm_eval_lut_chunk_mask_f32(
    sscm_row_lut *L, const sscm_view *V, const uint32_t *vals, float *out, unsigned e, uint64_t hi_mask
) {
    if (SSCM_LIKELY(hi_mask == 0ULL)) {
        uint64_t need = 0ULL;
        for (unsigned j = 0u; j < e; j++) need |= (1ULL << vals[j]);
        uint64_t miss = need & ~L->valid_mask;
        if (SSCM_UNLIKELY(miss != 0ULL)) sscm_lut_fill_mask(L, V, miss);
        const double *SSCM_RESTRICT tbl = L->lut;
        for (unsigned j = 0u; j < e; j++) out[j] = (float)tbl[vals[j]];
        return;
    }
    sscm_eval_lut_chunk_hi_f32(L, V, vals, out, e, hi_mask);
}

static inline void sscm_eval_lut_chunk_f64(
    sscm_row_lut *L, const sscm_view *V, const uint32_t *vals, double *out, unsigned e
) {
#if defined(__CPROVER__) && defined(SSCM_VERIFY_DIRECT_VAL_EVAL)
    for (unsigned j = 0u; j < e; j++) {
        uint32_t rx = vals[j];
        out[j] = (rx == 1u) ? L->w1 : sscm_lut_compute_miss(L, V, rx);
    }
#else
    sscm_eval_lut_chunk_mask_f64(L, V, vals, out, e, vmath_ge64_mask_u32(vals, e));
#endif
}

static inline void sscm_eval_lut_chunk_f32(
    sscm_row_lut *L, const sscm_view *V, const uint32_t *vals, float *out, unsigned e
) {
#if defined(__CPROVER__) && defined(SSCM_VERIFY_DIRECT_VAL_EVAL)
    for (unsigned j = 0u; j < e; j++) {
        uint32_t rx = vals[j];
        out[j] = (rx == 1u) ? L->w1_f32 : (float)sscm_lut_compute_miss(L, V, rx);
    }
#else
    sscm_eval_lut_chunk_mask_f32(L, V, vals, out, e, vmath_ge64_mask_u32(vals, e));
#endif
}

/* Evaluate sparse `gt1` bitmask (`count >= 2` entries of a 64-element chunk) into compact `(pos_out, wv_out)`.
   Never reads uninitialized `L->lut` slots (`valid_mask` checked/populated before any LUT gather). */
SSCM_NOINLINE unsigned sscm_eval_gt1_f64(
    sscm_row_lut *L, const sscm_view *V, uint64_t gt1, unsigned e, const uint32_t vv[64],
    uint8_t pos_out[64], double wv_out[64]
) {
#if defined(__CPROVER__) && defined(SSCM_VERIFY_DIRECT_VAL_EVAL)
    {
        (void)e;
        unsigned ng_d = 0u;
        for (uint64_t w = gt1; w; w &= w - 1ULL) {
            unsigned u = (unsigned)ctz64(w);
            pos_out[ng_d] = (uint8_t)u;
            wv_out[ng_d] = (V->eval_mode == SSCM_EVAL_RAW) ? (double)vv[u] : sscm_lut_compute_miss(L, V, vv[u]);
            ng_d++;
        }
        return ng_d;
    }
#endif
    if (V->eval_mode == SSCM_EVAL_RAW) {
        unsigned ng = 0u;
        for (uint64_t w = gt1; w; w &= w - 1ULL) {
            unsigned u = (unsigned)ctz64(w);
            pos_out[ng] = (uint8_t)u;
            wv_out[ng] = (double)vv[u];
            ng++;
        }
        return ng;
    }
    if (e > 0u && gt1 == ((e == 64u) ? ~0ULL : ((1ULL << e) - 1ULL))) {
        for (unsigned j = 0u; j < e; j++) pos_out[j] = (uint8_t)j;
        sscm_eval_lut_chunk_f64(L, V, vv, wv_out, e);
        return e;
    }
    const double *SSCM_RESTRICT tbl = L->lut;
    unsigned ng = 0u;
    uint64_t hi_mask = 0ULL;
    uint64_t need = 0ULL;
    for (uint64_t w = gt1; w; w &= w - 1ULL) {
        unsigned u = (unsigned)ctz64(w);
        uint32_t x = vv[u];
        pos_out[ng] = (uint8_t)u;
        uint64_t is_hi = (uint64_t)(x >= 64u);
        hi_mask |= (is_hi << ng);
        need |= (1ULL << (is_hi ? 0u : x));
        ng++;
    }
    if (hi_mask == 0ULL) {
        uint64_t miss = need & ~L->valid_mask;
        if (miss) sscm_lut_fill_mask(L, V, miss);
        for (unsigned j = 0u; j < ng; j++) wv_out[j] = tbl[vv[pos_out[j]]];
        return ng;
    }
    unsigned nhi = (unsigned)popcount64(hi_mask);
    if (nhi > 4u) L->has_hi = 1u;
    if (nhi <= VMATH_HYBRID_MAX_HI && nhi < ng) {
        uint64_t miss = need & ~L->valid_mask;
        if (miss) sscm_lut_fill_mask(L, V, miss);
        for (unsigned j = 0u; j < ng; j++) {
            uint32_t x = vv[pos_out[j]];
            wv_out[j] = tbl[(x < 64u) ? x : 0u];
        }
        uint32_t hi_x[64] = {0};
        uint8_t hi_p[64];
        double hi_v[64];
        unsigned k = 0u;
        for (uint64_t w = hi_mask; w; w &= w - 1ULL) {
            unsigned u = (unsigned)ctz64(w);
            hi_p[k] = (uint8_t)u;
            hi_x[k] = vv[pos_out[u]];
            k++;
        }
        sscm_eval_lut_vec_u32_f64(L, V, hi_x, hi_v, k);
        for (unsigned i = 0u; i < k; i++) wv_out[hi_p[i]] = hi_v[i];
        return ng;
    }
    uint32_t xc[64] = {0};
    for (unsigned j = 0u; j < ng; j++) xc[j] = vv[pos_out[j]];
    sscm_eval_lut_vec_u32_f64(L, V, xc, wv_out, ng);
    return ng;
}

SSCM_NOINLINE unsigned sscm_eval_gt1_f32(
    sscm_row_lut *L, const sscm_view *V, uint64_t gt1, unsigned e, const uint32_t vv[64],
    uint8_t pos_out[64], float wv_out[64]
) {
#if defined(__CPROVER__) && defined(SSCM_VERIFY_DIRECT_VAL_EVAL)
    {
        (void)e;
        unsigned ng_d = 0u;
        for (uint64_t w = gt1; w; w &= w - 1ULL) {
            unsigned u = (unsigned)ctz64(w);
            pos_out[ng_d] = (uint8_t)u;
            wv_out[ng_d] = (V->eval_mode == SSCM_EVAL_RAW) ? (float)vv[u] : (float)sscm_lut_compute_miss(L, V, vv[u]);
            ng_d++;
        }
        return ng_d;
    }
#endif
    if (V->eval_mode == SSCM_EVAL_RAW) {
        unsigned ng = 0u;
        for (uint64_t w = gt1; w; w &= w - 1ULL) {
            unsigned u = (unsigned)ctz64(w);
            pos_out[ng] = (uint8_t)u;
            wv_out[ng] = (float)vv[u];
            ng++;
        }
        return ng;
    }
    if (!L->has_c) {
        if (e > 0u && gt1 == ((e == 64u) ? ~0ULL : ((1ULL << e) - 1ULL))) {
            for (unsigned j = 0u; j < e; j++) pos_out[j] = (uint8_t)j;
            sscm_eval_lut_chunk_f32(L, V, vv, wv_out, e);
            return e;
        }
        const double *SSCM_RESTRICT tbl = L->lut;
        unsigned ng = 0u;
        uint64_t hi_mask = 0ULL;
        uint64_t need = 0ULL;
        for (uint64_t w = gt1; w; w &= w - 1ULL) {
            unsigned u = (unsigned)ctz64(w);
            uint32_t x = vv[u];
            pos_out[ng] = (uint8_t)u;
            uint64_t is_hi = (uint64_t)(x >= 64u);
            hi_mask |= (is_hi << ng);
            need |= (1ULL << (is_hi ? 0u : x));
            ng++;
        }
        if (hi_mask == 0ULL) {
            uint64_t miss = need & ~L->valid_mask;
            if (miss) sscm_lut_fill_mask(L, V, miss);
            for (unsigned j = 0u; j < ng; j++) wv_out[j] = (float)tbl[vv[pos_out[j]]];
            return ng;
        }
        unsigned nhi = (unsigned)popcount64(hi_mask);
        if (nhi > 4u) L->has_hi = 1u;
        if (nhi <= VMATH_HYBRID_MAX_HI && nhi < ng) {
            uint64_t miss = need & ~L->valid_mask;
            if (miss) sscm_lut_fill_mask(L, V, miss);
            for (unsigned j = 0u; j < ng; j++) {
                uint32_t x = vv[pos_out[j]];
                wv_out[j] = (float)tbl[(x < 64u) ? x : 0u];
            }
            uint32_t hi_x[64] = {0};
            uint8_t hi_p[64];
            float hi_v[64];
            unsigned k = 0u;
            for (uint64_t w = hi_mask; w; w &= w - 1ULL) {
                unsigned u = (unsigned)ctz64(w);
                hi_p[k] = (uint8_t)u;
                hi_x[k] = vv[pos_out[u]];
                k++;
            }
            sscm_eval_lut_vec_u32_f32(L, V, hi_x, hi_v, k);
            for (unsigned i = 0u; i < k; i++) wv_out[hi_p[i]] = hi_v[i];
            return ng;
        }
        uint32_t xc[64] = {0};
        for (unsigned j = 0u; j < ng; j++) xc[j] = vv[pos_out[j]];
        sscm_eval_lut_vec_u32_f32(L, V, xc, wv_out, ng);
        return ng;
    }
    double tmp[64];
    unsigned ng = sscm_eval_gt1_f64(L, V, gt1, e, vv, pos_out, tmp);
    vmath_f64_to_f32(tmp, wv_out, ng);
    return ng;
}

/* Unified tile-chunk evaluator (`e <= 64`, `!V->has_dup_cols`) for `EVAL_INLINE` and `c_post` paths.
   - `vals` may be `NULL` when `H.all_ones` holds (initializes all lanes to `1.0`).
   - Either `(glo, ids)` or `sids` provides stored column indices.
   - When `apply_c_post == 1`, multiplies by `V->c_post_st[sid]` (if `V->c_post != NULL`) and applies `vt` rounding.
   - When `apply_c_post == 0` (e.g. `SpMM` `W_st` / `rSpMM` epilogue handles `c_post_st`), applies `vt` rounding iff `!V->c_post`. */
static inline void sscm_eval_chunk_ex_f64(
    const sscm_view *V, sscm_row_lut *L, int64_t ro,
    uint32_t glo, const uint32_t *ids, const int32_t *sids, const uint32_t *vals,
    unsigned e, int apply_c_post, double *out
) {
#if defined(__CPROVER__) && defined(SSCM_VERIFY_DIRECT_VAL_EVAL)
    for (unsigned j = 0u; j < e; j++) {
        uint32_t rx = vals ? vals[j] : 1u;
        int32_t sid = ids ? (int32_t)(glo + ids[j]) : (sids ? sids[j] : 0);
        if (V->eval_mode == SSCM_EVAL_RAW) {
            out[j] = (double)rx;
        } else if (V->eval_mode == SSCM_EVAL_LUT && L) {
            double v = (rx == 1u) ? L->w1 : sscm_lut_compute_miss(L, V, rx);
            if (apply_c_post && V->c_post) v = sscm_finish_vt(V, v * V->c_post_st[sid]);
            out[j] = v;
        } else {
            double v = sscm_eval_core_only(V, ro, 0, sid, rx);
            if (V->r_post) v *= sscm_rpost_at(V, ro);
            if (V->c_post) {
                if (apply_c_post) v = sscm_finish_vt(V, v * V->c_post_st[sid]);
            } else {
                v = sscm_finish_vt(V, v);
            }
            out[j] = v;
        }
    }
    return;
#endif
    if (V->eval_mode == SSCM_EVAL_RAW) {
        if (vals) vmath_u32_to_f64(vals, out, e);
        else for (unsigned j = 0u; j < e; j++) out[j] = 1.0;
        return;
    }
    if (V->eval_mode == SSCM_EVAL_LUT && L) {
        if (vals) {
            sscm_eval_lut_chunk_f64(L, V, vals, out, e);
        } else {
            double w1 = L->w1;
            for (unsigned j = 0u; j < e; j++) out[j] = w1;
        }
        if (apply_c_post && L->has_c) {
            const double *SSCM_RESTRICT cp = V->c_post_st;
            if (ids) {
                const double *SSCM_RESTRICT cseg = cp + glo;
                for (unsigned j = 0u; j < e; j++) out[j] *= cseg[ids[j]];
            } else {
                for (unsigned j = 0u; j < e; j++) out[j] *= cp[sids[j]];
            }
            vmath_finish_vt_f64(out, sscm_vt_mode(V), e);
        }
        return;
    }
    /* `SSCM_EVAL_INLINE` vector tape (with 0-ULP `col_w1` singleton memoization when row-independent) */
    if (SSCM_LIKELY(V->col_w1 != NULL)) {
        const double *SSCM_RESTRICT cw1 = V->col_w1;
        if (!vals) {
            if (ids) {
                const double *SSCM_RESTRICT cseg = cw1 + glo;
                for (unsigned j = 0u; j < e; j++) out[j] = cseg[ids[j]];
            } else {
                for (unsigned j = 0u; j < e; j++) out[j] = cw1[sids[j]];
            }
            if (V->col_w1_finished) return;
        } else {
            uint8_t gt_pos[64];
            int32_t gt_sid[64];
            double gt_buf[64];
            unsigned ng = 0u;
            if (ids) {
                const double *SSCM_RESTRICT cseg = cw1 + glo;
                for (unsigned j = 0u; j < e; j++) {
                    uint32_t rx = vals[j];
                    if (SSCM_LIKELY(rx == 1u)) {
                        out[j] = cseg[ids[j]];
                    } else {
                        gt_pos[ng] = (uint8_t)j;
                        gt_sid[ng] = (int32_t)(glo + ids[j]);
                        gt_buf[ng] = (double)rx;
                        ng++;
                    }
                }
            } else {
                for (unsigned j = 0u; j < e; j++) {
                    uint32_t rx = vals[j];
                    int32_t sid = sids[j];
                    if (SSCM_LIKELY(rx == 1u)) {
                        out[j] = cw1[sid];
                    } else {
                        gt_pos[ng] = (uint8_t)j;
                        gt_sid[ng] = sid;
                        gt_buf[ng] = (double)rx;
                        ng++;
                    }
                }
            }
            if (ng > 0u) {
                sscm_eval_core_vec_f64(V, ro, 0u, NULL, gt_sid, gt_buf, ng);
                if (V->col_w1_finished) {
                    vmath_finish_vt_f64(gt_buf, sscm_vt_mode(V), ng);
                    for (unsigned k = 0u; k < ng; k++) out[gt_pos[k]] = gt_buf[k];
                    return;
                }
                for (unsigned k = 0u; k < ng; k++) out[gt_pos[k]] = gt_buf[k];
            } else if (V->col_w1_finished) {
                return;
            }
        }
        if (V->r_post) vmath_scale_f64(out, sscm_rpost_at(V, ro), e);
        if (V->c_post) {
            if (apply_c_post) {
                const double *SSCM_RESTRICT cp = V->c_post_st;
                if (ids) {
                    const double *SSCM_RESTRICT cseg = cp + glo;
                    for (unsigned j = 0u; j < e; j++) out[j] *= cseg[ids[j]];
                } else {
                    for (unsigned j = 0u; j < e; j++) out[j] *= cp[sids[j]];
                }
                vmath_finish_vt_f64(out, sscm_vt_mode(V), e);
            }
        } else {
            vmath_finish_vt_f64(out, sscm_vt_mode(V), e);
        }
        return;
    }
    if (vals) {
        vmath_u32_to_f64(vals, out, e);
    } else {
        for (unsigned j = 0u; j < e; j++) out[j] = 1.0;
    }
    sscm_eval_core_vec_f64(V, ro, glo, ids, sids, out, e);
    if (V->r_post) vmath_scale_f64(out, sscm_rpost_at(V, ro), e);
    if (V->c_post) {
        if (apply_c_post) {
            const double *SSCM_RESTRICT cp = V->c_post_st;
            if (ids) {
                const double *SSCM_RESTRICT cseg = cp + glo;
                for (unsigned j = 0u; j < e; j++) out[j] *= cseg[ids[j]];
            } else {
                for (unsigned j = 0u; j < e; j++) out[j] *= cp[sids[j]];
            }
            vmath_finish_vt_f64(out, sscm_vt_mode(V), e);
        }
    } else {
        vmath_finish_vt_f64(out, sscm_vt_mode(V), e);
    }
}

SSCM_INLINE void sscm_eval_seg_chunk_f64(
    const sscm_view *V, sscm_row_lut *L, int64_t ro, uint32_t glo, const uint32_t *ids, const uint32_t *vals,
    unsigned e, int apply_c_post, double *out
) {
    sscm_eval_chunk_ex_f64(V, L, ro, glo, ids, NULL, vals, e, apply_c_post, out);
}

SSCM_INLINE void sscm_eval_seg_chunk_f32(
    const sscm_view *V, sscm_row_lut *L, int64_t ro, uint32_t glo, const uint32_t *ids, const uint32_t *vals,
    unsigned e, int apply_c_post, float *out
) {
    if (V->eval_mode == SSCM_EVAL_LUT && L && (!L->has_c || !apply_c_post)) {
        if (!L->has_c) {
            if (vals) sscm_eval_lut_chunk_f32(L, V, vals, out, e);
            else { float w1 = L->w1_f32; for (unsigned j = 0u; j < e; j++) out[j] = w1; }
            return;
        }
    }
    double tmp[64];
    sscm_eval_chunk_ex_f64(V, L, ro, glo, ids, NULL, vals, e, apply_c_post, tmp);
    vmath_f64_to_f32(tmp, out, e);
}

SSCM_INLINE void sscm_eval_sids_chunk_f64(
    const sscm_view *V, sscm_row_lut *L, int64_t ro, const int32_t *sids, const uint32_t *vals,
    unsigned e, int apply_c_post, double *out
) {
    sscm_eval_chunk_ex_f64(V, L, ro, 0u, NULL, sids, vals, e, apply_c_post, out);
}

SSCM_INLINE void sscm_eval_sids_chunk_f32(
    const sscm_view *V, sscm_row_lut *L, int64_t ro, const int32_t *sids, const uint32_t *vals,
    unsigned e, int apply_c_post, float *out
) {
    if (V->eval_mode == SSCM_EVAL_LUT && L && !L->has_c) {
        if (vals) sscm_eval_lut_chunk_f32(L, V, vals, out, e);
        else { float w1 = L->w1_f32; for (unsigned j = 0u; j < e; j++) out[j] = w1; }
        return;
    }
    double tmp[64];
    sscm_eval_chunk_ex_f64(V, L, ro, 0u, NULL, sids, vals, e, apply_c_post, tmp);
    vmath_f64_to_f32(tmp, out, e);
}

/* Multi-row Tile chunk evaluator (`e <= 64`, `!V->has_dup_cols`) for direct grid-row streaming (`tile_height > 1`)
   on `SSCM_EVAL_INLINE` (e.g. `TF-IDF`, `CLR(axis=0)`, `log2(TPM+1)`) and `c_post` views.
   Each lane `j in [0, e)` belongs to logical row `ro_base + lrs[j]` (`lrs[j] < 64`) and stored column `sids[j]`.
   Marked `SSCM_NOINLINE` so outer multi-row tile SpMM / reduce / dense loops suffer zero L1I bloat or register spills. */
SSCM_NOINLINE void sscm_eval_tile_inline_chunk_f64(
    const sscm_view *V, int64_t ro_base,
    const uint8_t *lrs, const int32_t *sids, const uint32_t *vals,
    unsigned e, int apply_c_post, double *out
) {
#if defined(__CPROVER__) && defined(SSCM_VERIFY_DIRECT_VAL_EVAL)
    for (unsigned j = 0u; j < e; j++) {
        uint32_t rx = vals ? vals[j] : 1u;
        int64_t ro = ro_base + (int64_t)lrs[j];
        int32_t sid = sids[j];
        double v = sscm_eval_core_only(V, ro, 0, sid, rx);
        if (V->r_post) v *= sscm_rpost_at(V, ro);
        if (V->c_post) {
            if (apply_c_post) v = sscm_finish_vt(V, v * V->c_post_st[sid]);
        } else {
            v = sscm_finish_vt(V, v);
        }
        out[j] = v;
    }
    return;
#endif
    unsigned max_lr = 0u;
    int nb_tr = 1;
    if (SSCM_LIKELY(V->col_w1 != NULL)) {
        const double *SSCM_RESTRICT cw1 = V->col_w1;
        if (!vals) {
            for (unsigned j = 0u; j < e; j++) out[j] = cw1[sids[j]];
            if (V->col_w1_finished) return;
        } else {
            uint8_t gt_pos[64];
            int32_t gt_sid[64];
            double gt_buf[64];
            unsigned ng = 0u;
            for (unsigned j = 0u; j < e; j++) {
                uint32_t rx = vals[j];
                int32_t sid = sids[j];
                if (SSCM_LIKELY(rx == 1u)) {
                    out[j] = cw1[sid];
                } else {
                    gt_pos[ng] = (uint8_t)j;
                    gt_sid[ng] = sid;
                    gt_buf[ng] = (double)rx;
                    ng++;
                }
            }
            if (ng > 0u) {
                sscm_eval_core_vec_f64(V, ro_base, 0u, NULL, gt_sid, gt_buf, ng);
                if (V->col_w1_finished) {
                    vmath_finish_vt_f64(gt_buf, sscm_vt_mode(V), ng);
                    for (unsigned k = 0u; k < ng; k++) out[gt_pos[k]] = gt_buf[k];
                    return;
                }
                for (unsigned k = 0u; k < ng; k++) out[gt_pos[k]] = gt_buf[k];
            } else if (V->col_w1_finished) {
                return;
            }
        }
        if (V->r_post) {
            for (unsigned j = 0u; j < e; j++) {
                if (lrs[j] > max_lr) max_lr = lrs[j];
            }
            nb_tr = (int)max_lr + 1;
        }
        goto tile_inline_post;
    }
    if (vals) {
        vmath_u32_to_f64(vals, out, e);
    } else {
        for (unsigned j = 0u; j < e; j++) out[j] = 1.0;
    }
    for (unsigned j = 0u; j < e; j++) {
        if (lrs[j] > max_lr) max_lr = lrs[j];
    }
    nb_tr = (int)max_lr + 1;
    for (int32_t i = 0; i < V->nops; i++) {
        int32_t code = V->op_codes[i];
        double a = V->op_args[i];
        switch (code) {
        case SSCM_OP_ROWMUL: {
            uint8_t k = V->op_vec_kinds ? V->op_vec_kinds[i] : SSCM_VEC_RAW;
            if (SSCM_LIKELY(k == SSCM_VEC_RAW)) {
                const double *SSCM_RESTRICT rv = V->op_vecs[i] + ro_base;
                for (unsigned j = 0u; j < e; j++) out[j] *= rv[lrs[j]];
            } else {
                const double *SSCM_RESTRICT d = V->op_vecs[i];
                const sscm_svec *sv = (const sscm_svec *)V->op_vec_codes[i];
                uint16_t tr_c[64];
                sscm_svec_get_block64(sv, ro_base, nb_tr, tr_c);
                for (unsigned j = 0u; j < e; j++) out[j] *= d[tr_c[lrs[j]]];
            }
            break;
        }
        case SSCM_OP_COLMUL: {
            const double *SSCM_RESTRICT cv = V->op_vecs[i];
            for (unsigned j = 0u; j < e; j++) out[j] *= cv[sids[j]];
            break;
        }
        case SSCM_OP_MUL:
            vmath_scale_f64(out, a, e);
            break;
        case SSCM_OP_LOG1P:
            vmath_log1p_f64(out, out, e);
            if (a == 2.0) vmath_scale_f64(out, SSCM_INV_LN2, e);
            else if (a == 10.0) vmath_scale_f64(out, SSCM_INV_LN10, e);
            break;
        case SSCM_OP_EXPM1:
            if (a == 2.0) vmath_scale_f64(out, SSCM_LN2, e);
            else if (a == 10.0) vmath_scale_f64(out, SSCM_LN10, e);
            vmath_expm1_f64(out, out, e);
            break;
        case SSCM_OP_SQRT:
            vmath_sqrt_f64(out, out, e);
            break;
        case SSCM_OP_ASINH:
            vmath_asinh_f64(out, out, e);
            break;
        case SSCM_OP_POW:
            vmath_pow_f64(out, out, a, e);
            break;
        case SSCM_OP_CLIP:
            vmath_clip_f64(out, out, a, V->op_args2[i], e);
            break;
        case SSCM_OP_GT:
            if (V->op_vecs[i]) {
                uint8_t k = V->op_vec_kinds ? V->op_vec_kinds[i] : SSCM_VEC_RAW;
                if (SSCM_LIKELY(k == SSCM_VEC_RAW)) {
                    const double *SSCM_RESTRICT tv = V->op_vecs[i] + ro_base;
                    for (unsigned j = 0u; j < e; j++) out[j] = (out[j] > tv[lrs[j]]) ? 1.0 : 0.0;
                } else {
                    const double *SSCM_RESTRICT d = V->op_vecs[i];
                    const sscm_svec *sv = (const sscm_svec *)V->op_vec_codes[i];
                    uint16_t tr_c[64];
                    sscm_svec_get_block64(sv, ro_base, nb_tr, tr_c);
                    for (unsigned j = 0u; j < e; j++) out[j] = (out[j] > d[tr_c[lrs[j]]]) ? 1.0 : 0.0;
                }
            } else {
                vmath_gt_f64(out, out, a, e);
            }
            break;
        case SSCM_OP_ABS:
            vmath_abs_f64(out, out, e);
            break;
        case SSCM_OP_SIGN:
            vmath_sign_f64(out, out, e);
            break;
        case SSCM_OP_FLOOR:
            vmath_floor_f64(out, out, e);
            break;
        case SSCM_OP_CEIL:
            vmath_ceil_f64(out, out, e);
            break;
        case SSCM_OP_RINT:
            vmath_rint_f64(out, out, e);
            break;
        case SSCM_OP_TRUNC:
            vmath_trunc_f64(out, out, e);
            break;
        case SSCM_OP_BOOL:
            for (unsigned j = 0u; j < e; j++) out[j] = (out[j] != 0.0) ? 1.0 : 0.0;
            break;
        case SSCM_OP_INT_CAST: {
            int im = (int)a;
            int tc64 = (i + 1 == V->nops && !V->r_post && !V->c_post && V->vt == SSCM_VT_INT);
            for (unsigned j = 0u; j < e; j++) out[j] = sscm_int_cast_f64(out[j], im, tc64);
            break;
        }
        default:
            break;
        }
    }
tile_inline_post:
    if (V->r_post) {
        if (SSCM_LIKELY(V->r_post_kind == SSCM_VEC_RAW)) {
            const double *SSCM_RESTRICT rp = V->r_post + ro_base;
            for (unsigned j = 0u; j < e; j++) out[j] *= rp[lrs[j]];
        } else {
            const double *SSCM_RESTRICT d = V->r_post;
            const sscm_svec *sv = (const sscm_svec *)V->r_post_codes;
            uint16_t tr_c[64];
            sscm_svec_get_block64(sv, ro_base, nb_tr, tr_c);
            for (unsigned j = 0u; j < e; j++) out[j] *= d[tr_c[lrs[j]]];
        }
    }
    if (V->c_post) {
        if (apply_c_post) {
            const double *SSCM_RESTRICT cp = V->c_post_st;
            for (unsigned j = 0u; j < e; j++) out[j] *= cp[sids[j]];
            vmath_finish_vt_f64(out, sscm_vt_mode(V), e);
        }
    } else {
        vmath_finish_vt_f64(out, sscm_vt_mode(V), e);
    }
}

SSCM_NOINLINE void sscm_eval_tile_inline_chunk_f32(
    const sscm_view *V, int64_t ro_base,
    const uint8_t *lrs, const int32_t *sids, const uint32_t *vals,
    unsigned e, int apply_c_post, float *out
) {
    double tmp[64];
    sscm_eval_tile_inline_chunk_f64(V, ro_base, lrs, sids, vals, e, apply_c_post, tmp);
    vmath_f64_to_f32(tmp, out, e);
}

/* Single-entry evaluators (3-instruction inline LUT hit, `SSCM_NOINLINE` cold miss). */
SSCM_NOINLINE double sscm_lut_eval_row_cold(sscm_row_lut *L, const sscm_view *V, uint32_t x) {
    double v = sscm_lut_compute_miss(L, V, x);
    if (x < 64u) {
        L->lut[x] = v;
        L->valid_mask |= (1ULL << x);
    }
    return v;
}

SSCM_INLINE double sscm_lut_eval_row(sscm_row_lut *L, const sscm_view *V, uint32_t x) {
#if defined(__CPROVER__) && defined(SSCM_VERIFY_DIRECT_VAL_EVAL)
    return (x == 1u) ? L->w1 : sscm_lut_compute_miss(L, V, x);
#else
    if (SSCM_LIKELY(x < 64u && ((L->valid_mask >> x) & 1ULL))) return L->lut[x];
    return sscm_lut_eval_row_cold(L, V, x);
#endif
}

SSCM_INLINE float sscm_lut_eval_row_f32(sscm_row_lut *L, const sscm_view *V, uint32_t x) {
#if defined(__CPROVER__) && defined(SSCM_VERIFY_DIRECT_VAL_EVAL)
    return (x == 1u) ? L->w1_f32 : (float)sscm_lut_compute_miss(L, V, x);
#else
    if (SSCM_LIKELY(x < 64u && ((L->valid_mask >> x) & 1ULL))) return (float)L->lut[x];
    return (float)sscm_lut_eval_row_cold(L, V, x);
#endif
}

/* Fast grid-row LUT entry evaluator using pre-unpacked `tr_codes[64]` (`128 B` on stack):
   - For `rx == 1u` with `V->w1_dict`: reads `V->w1_dict[tr_codes[lr]]` directly without touching the 37 KB `luts[64]` array!
   - For `rx > 1u` with `V->w1_dict`: lazily initializes `luts[lr]` from `tr_codes[lr]`. */
static inline double sscm_eval_tr_lut(
    SSCM_LUT_ARR_T luts, uint64_t *lut_ready, const uint16_t *tr_codes,
    const sscm_view *V, int64_t ro_base, uint32_t lr, uint32_t rx
) {
    sscm_row_lut *L = SSCM_LUT_AT(luts, lr);
    if (SSCM_LIKELY(V->w1_dict != NULL)) {
        uint32_t c = tr_codes[lr];
        if (SSCM_LIKELY(rx == 1u)) return V->w1_dict[c];
        if (!((*lut_ready >> lr) & 1ULL)) {
            sscm_lut_init_from_w1_code(L, V, ro_base + (int64_t)lr, c);
            *lut_ready |= (1ULL << lr);
        }
        return sscm_lut_eval_row(L, V, rx);
    }
    if (!((*lut_ready >> lr) & 1ULL)) {
        sscm_lut_init(L, V, ro_base + (int64_t)lr);
        *lut_ready |= (1ULL << lr);
    }
    return (rx == 1u) ? L->w1 : sscm_lut_eval_row(L, V, rx);
}

SSCM_NOINLINE double sscm_eval_entry_inline_cold(const sscm_view *V, int64_t ro, int32_t co, int32_t sid, uint32_t x) {
    if (x == 1u && V->col_w1 && !V->has_dup_cols) {
        if (V->col_w1_finished) return V->col_w1[sid];
        double v = V->col_w1[sid];
        if (V->r_post) v *= sscm_rpost_at(V, ro);
        if (V->c_post) v *= V->c_post_st[sid];
        return sscm_finish_vt(V, v);
    }
    double v = sscm_eval_core_only(V, ro, co, sid, x);
    if (V->r_post) v *= sscm_rpost_at(V, ro);
    if (V->c_post) v *= (V->has_dup_cols ? V->c_post[co] : V->c_post_st[sid]);
    return sscm_finish_vt(V, v);
}

/* True iff `V` is a row-independent transcendental `SSCM_EVAL_INLINE` view eligible for 0-ULP `col_w1[G]` memoization.
   Non-transcendental inline ops (`SQRT`, `CLIP`, `ABS`, `FLOOR`, etc.) are 1-instruction hardware SIMD ops where
   branchless full-chunk SIMD is faster than per-entry `rx == 1u` scatter. */
static inline int sscm_can_use_col_w1(const sscm_store *St, const sscm_view *V) {
    if (!St || !V || V->eval_mode != SSCM_EVAL_INLINE || V->has_dup_cols) return 0;
    if (St->L.n_cols <= 0 || V->n_out_rows <= 0 || V->n_out_cols <= 0 ||
        St->total_nnz == 0ULL || V->want_mask == 0ULL) {
        return 0;
    }
    if (!V->is_full_rows && (uint64_t)V->n_out_rows * 16ULL < (uint64_t)St->L.n_cols) return 0;
    int has_trans = 0;
    for (int32_t i = 0; i < V->nops; i++) {
        int32_t code = V->op_codes[i];
        if (code == SSCM_OP_ROWMUL) return 0;
        if (code == SSCM_OP_GT && V->op_vecs && V->op_vecs[i] != NULL) return 0;
        if (code == SSCM_OP_LOG1P || code == SSCM_OP_EXPM1 ||
            code == SSCM_OP_ASINH || code == SSCM_OP_POW) {
            has_trans = 1;
        }
    }
    return has_trans;
}

/* Populate `col_w1_buf[0..G)` across active tiles in `V->want_mask` using the exact SIMD `phi_core` tape. */
static inline void sscm_populate_col_w1(const sscm_store *St, sscm_view *V, double *col_w1_buf) {
    static const uint32_t id_seq[64] = {
        0u, 1u, 2u, 3u, 4u, 5u, 6u, 7u, 8u, 9u, 10u, 11u, 12u, 13u, 14u, 15u,
        16u, 17u, 18u, 19u, 20u, 21u, 22u, 23u, 24u, 25u, 26u, 27u, 28u, 29u, 30u, 31u,
        32u, 33u, 34u, 35u, 36u, 37u, 38u, 39u, 40u, 41u, 42u, 43u, 44u, 45u, 46u, 47u,
        48u, 49u, 50u, 51u, 52u, 53u, 54u, 55u, 56u, 57u, 58u, 59u, 60u, 61u, 62u, 63u
    };
    const int finish = (!V->r_post && !V->c_post);
    const int vt_m = sscm_vt_mode(V);
    V->col_w1 = NULL;
    V->col_w1_finished = 0u;
    for (uint64_t mk = V->want_mask; mk; mk &= mk - 1ULL) {
        int s = ctz64(mk);
        uint32_t s0 = (uint32_t)St->L.col_cuts[s];
        uint32_t s1 = (uint32_t)St->L.col_cuts[s + 1];
        for (uint32_t glo = s0; glo < s1; glo += 64u) {
            unsigned e = (s1 - glo < 64u) ? (unsigned)(s1 - glo) : 64u;
            double *dst = col_w1_buf + glo;
            for (unsigned j = 0u; j < e; j++) dst[j] = 1.0;
            sscm_eval_core_vec_f64(V, 0, glo, id_seq, NULL, dst, e);
            if (finish) vmath_finish_vt_f64(dst, vt_m, e);
        }
    }
    V->col_w1 = col_w1_buf;
    V->col_w1_finished = (uint8_t)finish;
}

static inline double sscm_eval_entry(const sscm_view *V, sscm_row_lut *L, int64_t ro, int32_t co, int32_t sid,
                                     uint32_t x) {
    if (V->eval_mode == SSCM_EVAL_RAW) return (double)x;
    if (V->eval_mode == SSCM_EVAL_LUT) {
        double v = (x == 1u) ? L->w1 : sscm_lut_eval_row(L, V, x);
        if (L->has_c) {
            double cm = V->has_dup_cols ? V->c_post[co] : V->c_post_st[sid];
            v = sscm_finish_vt(V, v * cm);
        }
        return v;
    }
    return sscm_eval_entry_inline_cold(V, ro, co, sid, x);
}

/* O(n) single-pass counting-bucket splitter grouping `row_idx[0..n)` by `pipe_of_row[row_idx[i]]` in `[0, n_pipes)`.
   Writes `offsets[0..n_pipes]`, `grouped_rows[0..n)`, and `orig_pos[0..n)`. Returns SSCM_OK or SSCM_EINVAL. */
static inline int sscm_bucket_rows_by_pipe(
    const int32_t *pipe_of_row, int64_t total_rows, int32_t n_pipes,
    const int64_t *row_idx, int64_t n,
    int64_t *offsets, int64_t *grouped_rows, int64_t *orig_pos
) {
    if (n_pipes < 1 || n < 0) return SSCM_EINVAL;
    memset(offsets, 0, sizeof(int64_t) * (size_t)(n_pipes + 1));
    for (int64_t i = 0; i < n; i++) {
        int64_t r = row_idx[i];
        if (r < 0 || r >= total_rows) return SSCM_EINVAL;
        int32_t p = pipe_of_row[r];
        if (p < 0 || p >= n_pipes) return SSCM_EINVAL;
        offsets[p + 1]++;
    }
    for (int32_t p = 0; p < n_pipes; p++) offsets[p + 1] += offsets[p];
    int64_t stack_cur[64];
    int64_t *cur = (n_pipes <= 64) ? stack_cur : (int64_t *)malloc(sizeof(int64_t) * (size_t)n_pipes);
    if (!cur) return SSCM_ENOMEM;
    memcpy(cur, offsets, sizeof(int64_t) * (size_t)n_pipes);
    for (int64_t i = 0; i < n; i++) {
        int64_t r = row_idx[i];
        int32_t p = pipe_of_row[r];
        int64_t dst = cur[p]++;
        grouped_rows[dst] = r;
        orig_pos[dst] = i;
    }
    if (cur != stack_cur) free(cur);
    return SSCM_OK;
}

#endif /* SSCM_VAL_EVAL_H */
