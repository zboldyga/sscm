/* val_eval.h: Zero-preserving Layer-1 nonzero evaluator (`phi_core`) + post-axis scales (`r_post`, `c_post`)
   + per-row lazy/eager 16-entry LUT (`SSCM_EVAL_LUT16`) + O(n) partition row bucketer. */
#ifndef SSCM_VAL_EVAL_H
#define SSCM_VAL_EVAL_H

#include <math.h>
#include <stdint.h>
#include <string.h>
#include "format.h"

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
#define SSCM_OP_TRUNC  16  /* trunc(v) */
#define SSCM_OP_MAX    16

/* Evaluation tiers */
#define SSCM_EVAL_RAW     0  /* nops == 0, r_post == NULL, c_post == NULL, vt != BOOL */
#define SSCM_EVAL_LUT16   1  /* phi_core has no COLMUL -> per-row 16-entry LUT + c == 1 factoring */
#define SSCM_EVAL_INLINE  2  /* phi_core contains COLMUL -> inline register evaluation per entry */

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
    return SSCM_EVAL_LUT16;
}

static inline void sscm_init_view_eval(sscm_view *V) {
    V->eval_mode = sscm_classify_eval_mode(V);
    V->is_scale_log1p = 0u;
    V->scale_s1_mode = 0u;
    V->scale_s2_mode = 0u;
    V->log_base_mode = 0u;
    if (V->eval_mode == SSCM_EVAL_LUT16 && V->nops >= 1 && V->nops <= 3 &&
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

/* Evaluate `phi_core(x; ro, co, sid)` WITHOUT `r_post` / `c_post` / final `vt` cast. */
SSCM_INLINE double sscm_eval_core_only(const sscm_view *V, int64_t ro, int32_t co, int32_t sid, uint32_t x) {
    double v = (double)x;
    for (int32_t i = 0; i < V->nops; i++) {
        int32_t code = V->op_codes[i];
        double a = V->op_args[i];
        switch (code) {
        case SSCM_OP_ROWMUL:
            v *= V->op_vecs[i][ro];
            break;
        case SSCM_OP_COLMUL:
            v *= V->has_dup_cols ? V->op_vecs[i][co] : V->op_vecs[i][sid];
            break;
        case SSCM_OP_MUL:
            v *= a;
            break;
        case SSCM_OP_LOG1P:
            v = log1p(v);
            if (a == 2.0) v *= SSCM_INV_LN2;
            else if (a == 10.0) v *= SSCM_INV_LN10;
            break;
        case SSCM_OP_EXPM1:
            if (a == 2.0) v *= SSCM_LN2;
            else if (a == 10.0) v *= SSCM_LN10;
            v = expm1(v);
            break;
        case SSCM_OP_SQRT:
            v = sqrt(v);
            break;
        case SSCM_OP_ASINH:
            v = asinh(v);
            break;
        case SSCM_OP_POW:
            v = pow(v, a);
            break;
        case SSCM_OP_CLIP: {
            double hi = V->op_args2[i];
            if (v < a) v = a;
            if (v > hi) v = hi;
            break;
        }
        case SSCM_OP_GT: {
            double thr = V->op_vecs[i] ? V->op_vecs[i][ro] : a;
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

/* Per-row 64-entry low LUT (`x < 64`) + 64-slot modulo-64 (`x & 63`) direct-mapped high tag cache (`x >= 64`)
   for `SSCM_EVAL_LUT16`:
   - `sscm_lut_init` clears the high tag cache in O(1) by incrementing `L->gen++` (zero `memset` except on 32-bit
     wraparound every 4.29B rows) and eagerly precomputes `L->w1` / `L->w1_f32` (`x == 1`).
   - Canonical `[ROWMUL|MUL] -> LOG1P` pipelines bypass the opcode switch loop with 0-ULP IEEE-754 parity.
   - `lut_f32` / `hi_val_f32` cache `(float)` outputs when `!L->has_c` to avoid repeated `cvtsd2ss` conversions. */
typedef struct {
    double lut[64];
    float lut_f32[64];
    uint64_t hi_tag[64];
    double hi_val[64];
    float hi_val_f32[64];
    uint64_t valid_mask;
    int64_t ro;
    double r_mul;
    double row_scale;
    double scale2;
    double log_mul;
    double w1;
    float w1_f32;
    uint32_t gen;
    uint8_t has_r;
    uint8_t has_c;
    uint8_t is_scale_log1p;
    uint8_t has_s2;
    uint8_t has_post_r2;
} sscm_row_lut;

SSCM_INLINE double sscm_lut_compute_miss(const sscm_row_lut *L, const sscm_view *V, uint32_t x) {
    double v;
    if (L->is_scale_log1p) {
        double scaled = (double)x * L->row_scale;
        if (L->has_s2) scaled *= L->scale2;
        v = log1p(scaled) * L->log_mul;
        if (L->has_post_r2) v *= L->r_mul;
    } else {
        v = sscm_eval_core_only(V, L->ro, 0, 0, x);
        if (L->has_r) v *= L->r_mul;
    }
    if (!L->has_c) v = sscm_finish_vt(V, v);
    return v;
}

SSCM_INLINE void sscm_lut_init(sscm_row_lut *L, const sscm_view *V, int64_t ro) {
    uint32_t next_gen = L->gen + 1u;
    if (next_gen == 0u) {
        memset(L->hi_tag, 0, sizeof(L->hi_tag));
        next_gen = 1u;
    }
    L->gen = next_gen;
    L->ro = ro;
    L->has_r = (V->r_post != NULL);
    L->r_mul = V->r_post ? V->r_post[ro] : 1.0;
    L->has_c = (V->c_post != NULL);
    L->is_scale_log1p = V->is_scale_log1p;
    if (V->is_scale_log1p) {
        L->row_scale = (V->scale_s1_mode == 1u)
                           ? V->op_vecs[0][ro]
                           : ((V->scale_s1_mode == 2u) ? V->op_args[0] : 1.0);
        L->has_s2 = (V->scale_s2_mode != 0u);
        L->scale2 = L->has_s2
                        ? ((V->scale_s2_mode == 1u) ? V->op_vecs[1][ro] : V->op_args[1])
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
    L->lut[0] = 0.0;
    L->lut_f32[0] = 0.0f;
    double w1 = sscm_lut_compute_miss(L, V, 1u);
    L->w1 = w1;
    L->w1_f32 = (float)w1;
    L->lut[1] = w1;
    L->lut_f32[1] = L->w1_f32;
    L->valid_mask = 3ULL; /* slots 0 and 1 are valid */
}

/* Evaluate `r_post[ro] * phi_core(x; ro)` (without `c_post`; with `vt` cast iff `c_post == NULL`). */
SSCM_INLINE double sscm_lut_eval_row(sscm_row_lut *L, const sscm_view *V, uint32_t x) {
    if (x < 64u) {
        uint64_t bit = 1ULL << x;
        if (L->valid_mask & bit) return L->lut[x];
        double v = sscm_lut_compute_miss(L, V, x);
        L->lut[x] = v;
        L->lut_f32[x] = (float)v;
        L->valid_mask |= bit;
        return v;
    }
    unsigned slot = x & 63u;
    uint64_t tag = ((uint64_t)L->gen << 32) | (uint64_t)x;
    if (L->hi_tag[slot] == tag) return L->hi_val[slot];
    double v = sscm_lut_compute_miss(L, V, x);
    L->hi_tag[slot] = tag;
    L->hi_val[slot] = v;
    L->hi_val_f32[slot] = (float)v;
    return v;
}

/* Float32 counterpart when `!L->has_c` (0-ULP identical to `(float)sscm_lut_eval_row(L, V, x)`). */
SSCM_INLINE float sscm_lut_eval_row_f32(sscm_row_lut *L, const sscm_view *V, uint32_t x) {
    if (x < 64u) {
        uint64_t bit = 1ULL << x;
        if (L->valid_mask & bit) return L->lut_f32[x];
        double v = sscm_lut_compute_miss(L, V, x);
        float vf = (float)v;
        L->lut[x] = v;
        L->lut_f32[x] = vf;
        L->valid_mask |= bit;
        return vf;
    }
    unsigned slot = x & 63u;
    uint64_t tag = ((uint64_t)L->gen << 32) | (uint64_t)x;
    if (L->hi_tag[slot] == tag) return L->hi_val_f32[slot];
    double v = sscm_lut_compute_miss(L, V, x);
    float vf = (float)v;
    L->hi_tag[slot] = tag;
    L->hi_val[slot] = v;
    L->hi_val_f32[slot] = vf;
    return vf;
}

/* Evaluate full Layer-1 + post-axis value `r_post[ro] * phi_core(x; ro, co) * c_post[co]` with `vt` rounding. */
SSCM_INLINE double sscm_eval_entry(const sscm_view *V, sscm_row_lut *L, int64_t ro, int32_t co, int32_t sid,
                                   uint32_t x) {
    if (V->eval_mode == SSCM_EVAL_RAW) return (double)x;
    if (V->eval_mode == SSCM_EVAL_LUT16) {
        double v = (x == 1u) ? L->w1 : sscm_lut_eval_row(L, V, x);
        if (L->has_c) {
            double cm = V->has_dup_cols ? V->c_post[co] : V->c_post_st[sid];
            v = sscm_finish_vt(V, v * cm);
        }
        return v;
    }
    double v = sscm_eval_core_only(V, ro, co, sid, x);
    if (V->r_post) v *= V->r_post[ro];
    if (V->c_post) v *= (V->has_dup_cols ? V->c_post[co] : V->c_post_st[sid]);
    return sscm_finish_vt(V, v);
}

SSCM_INLINE float sscm_eval_entry_f32(const sscm_view *V, sscm_row_lut *L, int64_t ro, int32_t co, int32_t sid,
                                      uint32_t x) {
    if (V->eval_mode == SSCM_EVAL_RAW) return (float)x;
    if (V->eval_mode == SSCM_EVAL_LUT16 && !L->has_c) {
        return (x == 1u) ? L->w1_f32 : sscm_lut_eval_row_f32(L, V, x);
    }
    return (float)sscm_eval_entry(V, L, ro, co, sid, x);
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
    /* Use `grouped_rows` cursor temporarily or stack/heap cursor */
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
