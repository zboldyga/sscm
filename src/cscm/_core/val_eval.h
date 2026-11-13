/* val_eval.h: Zero-preserving Layer-1 nonzero evaluator (`phi_core`) + post-axis scales (`r_post`, `c_post`)
   + per-row lazy/eager 16-entry LUT (`CSCM_EVAL_LUT16`) + O(n) partition row bucketer. */
#ifndef CSCM_VAL_EVAL_H
#define CSCM_VAL_EVAL_H

#include <math.h>
#include <stdint.h>
#include <string.h>
#include "format.h"

/* Zero-preserving Layer-1 opcodes (`phi_core(0) == 0`) */
#define CSCM_OP_ROWMUL  1  /* v *= vec[ro] */
#define CSCM_OP_COLMUL  2  /* v *= vec_st[sid] (or vec[co] when has_dup_cols) */
#define CSCM_OP_MUL     3  /* v *= arg */
#define CSCM_OP_LOG1P   4  /* arg == 0: log1p(v); arg == 2: log1p(v)/ln(2); arg == 10: log1p(v)/ln(10) */
#define CSCM_OP_EXPM1   5  /* arg == 0: expm1(v); arg == 2: expm1(v*ln(2)); arg == 10: expm1(v*ln(10)) */
#define CSCM_OP_SQRT    6  /* sqrt(v) */
#define CSCM_OP_ASINH   7  /* asinh(v) */
#define CSCM_OP_POW     8  /* pow(v, arg) with arg > 0 */
#define CSCM_OP_CLIP    9  /* fmin(fmax(v, arg), arg2) with arg <= 0 <= arg2 */
#define CSCM_OP_GT     10  /* (double)(v > (vec ? vec[ro] : arg)) with threshold >= 0 */
#define CSCM_OP_ABS    11  /* fabs(v) */
#define CSCM_OP_SIGN   12  /* (v > 0) - (v < 0) */
#define CSCM_OP_FLOOR  13  /* floor(v) */
#define CSCM_OP_CEIL   14  /* ceil(v) */
#define CSCM_OP_RINT   15  /* rint(v) */
#define CSCM_OP_TRUNC  16  /* trunc(v) */
#define CSCM_OP_MAX    16

/* Evaluation tiers */
#define CSCM_EVAL_RAW     0  /* nops == 0, r_post == NULL, c_post == NULL, vt != BOOL */
#define CSCM_EVAL_LUT16   1  /* phi_core has no COLMUL -> per-row 16-entry LUT + c == 1 factoring */
#define CSCM_EVAL_INLINE  2  /* phi_core contains COLMUL -> inline register evaluation per entry */

#define CSCM_INV_LN2  1.442695040888963407359924681001892137
#define CSCM_INV_LN10 0.434294481903251827651128918916605082
#define CSCM_LN2      0.693147180559945309417232121458176568
#define CSCM_LN10     2.302585092994045684017991454684364208

static inline uint8_t cscm_classify_eval_mode(const cscm_view *V) {
    if (V->nops == 0 && !V->r_post && !V->c_post && V->vt != CSCM_VT_BOOL && V->vt != CSCM_VT_F32) {
        return CSCM_EVAL_RAW;
    }
    for (int32_t i = 0; i < V->nops; i++) {
        if (V->op_codes[i] == CSCM_OP_COLMUL) return CSCM_EVAL_INLINE;
    }
    return CSCM_EVAL_LUT16;
}

/* Evaluate `phi_core(x; ro, co, sid)` WITHOUT `r_post` / `c_post` / final `vt` cast. */
CSCM_INLINE double cscm_eval_core_only(const cscm_view *V, int64_t ro, int32_t co, int32_t sid, uint32_t x) {
    double v = (double)x;
    for (int32_t i = 0; i < V->nops; i++) {
        int32_t code = V->op_codes[i];
        double a = V->op_args[i];
        switch (code) {
        case CSCM_OP_ROWMUL:
            v *= V->op_vecs[i][ro];
            break;
        case CSCM_OP_COLMUL:
            v *= V->has_dup_cols ? V->op_vecs[i][co] : V->op_vecs[i][sid];
            break;
        case CSCM_OP_MUL:
            v *= a;
            break;
        case CSCM_OP_LOG1P:
            v = log1p(v);
            if (a == 2.0) v *= CSCM_INV_LN2;
            else if (a == 10.0) v *= CSCM_INV_LN10;
            break;
        case CSCM_OP_EXPM1:
            if (a == 2.0) v *= CSCM_LN2;
            else if (a == 10.0) v *= CSCM_LN10;
            v = expm1(v);
            break;
        case CSCM_OP_SQRT:
            v = sqrt(v);
            break;
        case CSCM_OP_ASINH:
            v = asinh(v);
            break;
        case CSCM_OP_POW:
            v = pow(v, a);
            break;
        case CSCM_OP_CLIP: {
            double hi = V->op_args2[i];
            if (v < a) v = a;
            if (v > hi) v = hi;
            break;
        }
        case CSCM_OP_GT: {
            double thr = V->op_vecs[i] ? V->op_vecs[i][ro] : a;
            v = (v > thr) ? 1.0 : 0.0;
            break;
        }
        case CSCM_OP_ABS:
            v = fabs(v);
            break;
        case CSCM_OP_SIGN:
            v = (v > 0.0) ? 1.0 : ((v < 0.0) ? -1.0 : 0.0);
            break;
        case CSCM_OP_FLOOR:
            v = floor(v);
            break;
        case CSCM_OP_CEIL:
            v = ceil(v);
            break;
        case CSCM_OP_RINT:
            v = rint(v);
            break;
        case CSCM_OP_TRUNC:
            v = trunc(v);
            break;
        default:
            break;
        }
    }
    return v;
}

CSCM_INLINE double cscm_finish_vt(const cscm_view *V, double v) {
    if (V->vt == CSCM_VT_F32) v = (double)(float)v;
    else if (V->vt == CSCM_VT_BOOL) v = (v != 0.0) ? 1.0 : 0.0;
    else if (V->vt == CSCM_VT_INT) v = trunc(v);
    return (v == 0.0) ? 0.0 : v; /* canonicalize -0.0 -> +0.0 */
}

/* Lazy per-row 16-entry LUT for `CSCM_EVAL_LUT16` (evaluates `r_post[ro] * phi_core(x; ro)` for `1 <= x < 16`
   on demand; when `c_post == NULL`, `vt` rounding is baked directly into the LUT!). */
typedef struct {
    double lut[16];
    uint16_t valid_mask;
    int64_t ro;
    double r_mul;
    uint8_t has_r;
    uint8_t has_c;
} cscm_row_lut;

CSCM_INLINE void cscm_lut_init(cscm_row_lut *L, const cscm_view *V, int64_t ro) {
    L->lut[0] = 0.0;
    L->valid_mask = 1u; /* slot 0 is valid */
    L->ro = ro;
    L->has_r = (V->r_post != NULL);
    L->r_mul = V->r_post ? V->r_post[ro] : 1.0;
    L->has_c = (V->c_post != NULL);
}

/* Evaluate `r_post[ro] * phi_core(x; ro)` (without `c_post`; with `vt` cast iff `c_post == NULL`). */
CSCM_INLINE double cscm_lut_eval_row(cscm_row_lut *L, const cscm_view *V, uint32_t x) {
    if (x < 16u) {
        uint16_t bit = (uint16_t)(1u << x);
        if (L->valid_mask & bit) return L->lut[x];
        double v = cscm_eval_core_only(V, L->ro, 0, 0, x);
        if (L->has_r) v *= L->r_mul;
        if (!L->has_c) v = cscm_finish_vt(V, v);
        L->lut[x] = v;
        L->valid_mask |= bit;
        return v;
    }
    double v = cscm_eval_core_only(V, L->ro, 0, 0, x);
    if (L->has_r) v *= L->r_mul;
    if (!L->has_c) v = cscm_finish_vt(V, v);
    return v;
}

/* Evaluate full Layer-1 + post-axis value `r_post[ro] * phi_core(x; ro, co) * c_post[co]` with `vt` rounding. */
CSCM_INLINE double cscm_eval_entry(const cscm_view *V, cscm_row_lut *L, int64_t ro, int32_t co, int32_t sid,
                                   uint32_t x) {
    if (V->eval_mode == CSCM_EVAL_RAW) return (double)x;
    if (V->eval_mode == CSCM_EVAL_LUT16) {
        double v = cscm_lut_eval_row(L, V, x);
        if (L->has_c) {
            double cm = V->has_dup_cols ? V->c_post[co] : V->c_post_st[sid];
            v = cscm_finish_vt(V, v * cm);
        }
        return v;
    }
    double v = cscm_eval_core_only(V, ro, co, sid, x);
    if (V->r_post) v *= V->r_post[ro];
    if (V->c_post) v *= (V->has_dup_cols ? V->c_post[co] : V->c_post_st[sid]);
    return cscm_finish_vt(V, v);
}

/* O(n) single-pass counting-bucket splitter grouping `row_idx[0..n)` by `pipe_of_row[row_idx[i]]` in `[0, n_pipes)`.
   Writes `offsets[0..n_pipes]`, `grouped_rows[0..n)`, and `orig_pos[0..n)`. Returns CSCM_OK or CSCM_EINVAL. */
static inline int cscm_bucket_rows_by_pipe(
    const int32_t *pipe_of_row, int64_t total_rows, int32_t n_pipes,
    const int64_t *row_idx, int64_t n,
    int64_t *offsets, int64_t *grouped_rows, int64_t *orig_pos
) {
    if (n_pipes < 1 || n < 0) return CSCM_EINVAL;
    memset(offsets, 0, sizeof(int64_t) * (size_t)(n_pipes + 1));
    for (int64_t i = 0; i < n; i++) {
        int64_t r = row_idx[i];
        if (r < 0 || r >= total_rows) return CSCM_EINVAL;
        int32_t p = pipe_of_row[r];
        if (p < 0 || p >= n_pipes) return CSCM_EINVAL;
        offsets[p + 1]++;
    }
    for (int32_t p = 0; p < n_pipes; p++) offsets[p + 1] += offsets[p];
    /* Use `grouped_rows` cursor temporarily or stack/heap cursor */
    int64_t stack_cur[64];
    int64_t *cur = (n_pipes <= 64) ? stack_cur : (int64_t *)malloc(sizeof(int64_t) * (size_t)n_pipes);
    if (!cur) return CSCM_ENOMEM;
    memcpy(cur, offsets, sizeof(int64_t) * (size_t)n_pipes);
    for (int64_t i = 0; i < n; i++) {
        int64_t r = row_idx[i];
        int32_t p = pipe_of_row[r];
        int64_t dst = cur[p]++;
        grouped_rows[dst] = r;
        orig_pos[dst] = i;
    }
    if (cur != stack_cur) free(cur);
    return CSCM_OK;
}

#endif /* CSCM_VAL_EVAL_H */
