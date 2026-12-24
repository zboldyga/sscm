/* ops_impl.h: Umbrella header for parallel compute, reduction, SpMM, and conversion kernels
   over `sscm_store` and 2-layer `sscm_view` (`pool.h` + `decode.h` + `val_eval.h`). */
#ifndef SSCM_OPS_IMPL_H
#define SSCM_OPS_IMPL_H

#include <float.h>
#include <math.h>
#include <stdlib.h>
#include <string.h>
#include "decode.h"
#include "val_eval.h"

/* ---------------------------------------------------------------- Shared typed writers & monotonicity predicates */

SSCM_INLINE void sscm_write_val(void *out, int out_kind, int64_t idx, double v) {
    switch (out_kind) {
    case SSCM_OK_F64:
        ((double *)out)[idx] = v;
        break;
    case SSCM_OK_F32:
        ((float *)out)[idx] = (float)v;
        break;
    case SSCM_OK_I64:
        ((int64_t *)out)[idx] = (int64_t)sscm_f64_to_u64_mod(v);
        break;
    case SSCM_OK_U64:
        ((uint64_t *)out)[idx] = sscm_f64_to_u64_mod(v);
        break;
    case SSCM_OK_I32:
        ((int32_t *)out)[idx] = (int32_t)(uint32_t)sscm_f64_to_u64_mod(v);
        break;
    case SSCM_OK_U32:
        ((uint32_t *)out)[idx] = (uint32_t)sscm_f64_to_u64_mod(v);
        break;
    case SSCM_OK_BOOL:
        ((uint8_t *)out)[idx] = (uint8_t)(v != 0.0);
        break;
    default:
        break;
    }
}

SSCM_INLINE void sscm_write_u32(void *out, int out_kind, int64_t idx, uint32_t u) {
    switch (out_kind) {
    case SSCM_OK_F64:
        ((double *)out)[idx] = (double)u;
        break;
    case SSCM_OK_F32:
        ((float *)out)[idx] = (float)u;
        break;
    case SSCM_OK_I64:
        ((int64_t *)out)[idx] = (int64_t)u;
        break;
    case SSCM_OK_U64:
        ((uint64_t *)out)[idx] = (uint64_t)u;
        break;
    case SSCM_OK_I32:
        ((int32_t *)out)[idx] = (int32_t)u;
        break;
    case SSCM_OK_U32:
        ((uint32_t *)out)[idx] = u;
        break;
    case SSCM_OK_BOOL:
        ((uint8_t *)out)[idx] = (uint8_t)(u != 0u);
        break;
    default:
        break;
    }
}

SSCM_INLINE void sscm_zero_typed(void *out, int out_kind, size_t off_elems, size_t n_elems) {
    if (n_elems == 0u) return;
#ifdef __CPROVER__
    switch (out_kind) {
    case SSCM_OK_F64: {
        double *p = (double *)out;
        for (size_t i = 0u; i < n_elems; i++) p[off_elems + i] = 0.0;
        break;
    }
    case SSCM_OK_F32: {
        float *p = (float *)out;
        for (size_t i = 0u; i < n_elems; i++) p[off_elems + i] = 0.0f;
        break;
    }
    case SSCM_OK_I64: {
        int64_t *p = (int64_t *)out;
        for (size_t i = 0u; i < n_elems; i++) p[off_elems + i] = 0;
        break;
    }
    case SSCM_OK_U64: {
        uint64_t *p = (uint64_t *)out;
        for (size_t i = 0u; i < n_elems; i++) p[off_elems + i] = 0ULL;
        break;
    }
    case SSCM_OK_I32: {
        int32_t *p = (int32_t *)out;
        for (size_t i = 0u; i < n_elems; i++) p[off_elems + i] = 0;
        break;
    }
    case SSCM_OK_U32: {
        uint32_t *p = (uint32_t *)out;
        for (size_t i = 0u; i < n_elems; i++) p[off_elems + i] = 0u;
        break;
    }
    case SSCM_OK_BOOL: {
        uint8_t *p = (uint8_t *)out;
        for (size_t i = 0u; i < n_elems; i++) p[off_elems + i] = 0u;
        break;
    }
    default:
        break;
    }
#else
    switch (out_kind) {
    case SSCM_OK_F64:
        memset((double *)out + off_elems, 0, n_elems * sizeof(double));
        break;
    case SSCM_OK_F32:
        memset((float *)out + off_elems, 0, n_elems * sizeof(float));
        break;
    case SSCM_OK_I64:
        memset((int64_t *)out + off_elems, 0, n_elems * sizeof(int64_t));
        break;
    case SSCM_OK_U64:
        memset((uint64_t *)out + off_elems, 0, n_elems * sizeof(uint64_t));
        break;
    case SSCM_OK_I32:
        memset((int32_t *)out + off_elems, 0, n_elems * sizeof(int32_t));
        break;
    case SSCM_OK_U32:
        memset((uint32_t *)out + off_elems, 0, n_elems * sizeof(uint32_t));
        break;
    case SSCM_OK_BOOL:
        memset((uint8_t *)out + off_elems, 0, n_elems);
        break;
    default:
        break;
    }
#endif
}

typedef struct {
    int active;
    int has_col_dep;
    int has_row_dep;
    int all_rows_nz;
    double col_min[16];
    double c_post_min;
} sscm_mono_info;

static inline int sscm_row_is_strictly_nonzero_ex(
    const sscm_view *V, const sscm_mono_info *M, sscm_row_lut *lut, int64_t ro
);

static inline void sscm_build_mono_info(const sscm_store *St, const sscm_view *V, sscm_mono_info *M) {
    *M = (sscm_mono_info){0};
    if (V->eval_mode == SSCM_EVAL_RAW) {
        M->active = 1;
        M->all_rows_nz = 1;
        return;
    }
    if (V->nops > 16 || V->has_dup_cols) return;
    const int32_t G = St->L.n_cols;
    for (int32_t i = 0; i < V->nops; i++) {
        int32_t c = V->op_codes[i];
        double a = V->op_args[i];
        switch (c) {
        case SSCM_OP_ROWMUL:
            if (!V->op_vecs[i]) return;
            M->has_row_dep = 1;
            break;
        case SSCM_OP_COLMUL: {
            if (!V->op_vecs[i]) return;
            double mn = INFINITY;
            for (int32_t sid = 0; sid < G; sid++) {
                if (V->col_of_stored && V->col_of_stored[sid] < 0) continue;
                double w = V->op_vecs[i][sid];
                if (!(w > 0.0) || !isfinite(w)) return;
                if (w < mn) mn = w;
            }
            if (!(mn > 0.0) || !isfinite(mn)) return;
            M->col_min[i] = mn;
            M->has_col_dep = 1;
            break;
        }
        case SSCM_OP_MUL:
        case SSCM_OP_POW:
            if (!(a > 0.0) || !isfinite(a)) return;
            break;
        case SSCM_OP_LOG1P:
        case SSCM_OP_EXPM1:
        case SSCM_OP_SQRT:
        case SSCM_OP_ASINH:
        case SSCM_OP_ABS:
            break;
        default:
            return;
        }
    }
    if (V->r_post != NULL) M->has_row_dep = 1;
    if (V->c_post != NULL) {
        double mn = INFINITY;
        for (int32_t sid = 0; sid < G; sid++) {
            if (V->col_of_stored && V->col_of_stored[sid] < 0) continue;
            double w = fabs(V->c_post_st[sid]);
            if (!(w > 0.0) || !isfinite(w)) return;
            if (w < mn) mn = w;
        }
        if (!(mn > 0.0) || !isfinite(mn)) return;
        M->c_post_min = mn;
        M->has_col_dep = 1;
    }
    M->active = 1;
    if (!M->has_row_dep) {
        sscm_row_lut lut0 = {0};
        if (V->eval_mode == SSCM_EVAL_LUT) sscm_lut_init(&lut0, V, 0);
        M->all_rows_nz = sscm_row_is_strictly_nonzero_ex(V, M, &lut0, 0);
    }
}

static inline int sscm_row_is_strictly_nonzero_ex(
    const sscm_view *V, const sscm_mono_info *M, sscm_row_lut *lut, int64_t ro
) {
    if (!M || !M->active) return 0;
    if (M->all_rows_nz || V->eval_mode == SSCM_EVAL_RAW) return 1;
    if (V->r_post) {
        double rp = sscm_rpost_at(V, ro);
        if (!(rp != 0.0 && isfinite(rp))) return 0;
    }
    for (int32_t i = 0; i < V->nops; i++) {
        if (V->op_codes[i] == SSCM_OP_ROWMUL) {
            double rv = sscm_op_rvec_at(V, i, ro);
            if (!(rv > 0.0 && isfinite(rv))) return 0;
        }
    }
    if (!M->has_col_dep) {
        return sscm_lut_eval_row(lut, V, 1u) != 0.0;
    }
    /* Evaluate strictly positive monotone lower bound at `x = 1` and `min_sid` column scales */
    double v = 1.0;
    for (int32_t i = 0; i < V->nops; i++) {
        int32_t code = V->op_codes[i];
        double a = V->op_args[i];
        switch (code) {
        case SSCM_OP_ROWMUL: v *= sscm_op_rvec_at(V, i, ro); break;
        case SSCM_OP_COLMUL: v *= M->col_min[i]; break;
        case SSCM_OP_MUL:    v *= a; break;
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
        case SSCM_OP_SQRT:   v = sqrt(v); break;
        case SSCM_OP_ASINH:  v = vmath_scalar_asinh_f64(v); break;
        case SSCM_OP_POW:    v = vmath_scalar_pow_f64(v, a); break;
        case SSCM_OP_ABS:    v = fabs(v); break;
        default: return 0;
        }
    }
    if (V->r_post) v *= fabs(sscm_rpost_at(V, ro));
    if (V->c_post) v *= M->c_post_min;
    double vf = sscm_finish_vt(V, v);
    return (vf != 0.0) && isfinite(vf);
}

static inline int sscm_is_pos_monotone_chain(const sscm_view *V) {
    if (V->eval_mode != SSCM_EVAL_LUT || V->c_post != NULL) return 0;
    for (int32_t i = 0; i < V->nops; i++) {
        int32_t c = V->op_codes[i];
        double a = V->op_args[i];
        switch (c) {
        case SSCM_OP_ROWMUL:
            if (!V->op_vecs[i]) return 0;
            break;
        case SSCM_OP_MUL:
        case SSCM_OP_POW:
            if (!(a > 0.0)) return 0;
            break;
        case SSCM_OP_LOG1P:
        case SSCM_OP_EXPM1:
        case SSCM_OP_SQRT:
        case SSCM_OP_ASINH:
        case SSCM_OP_ABS:
            break;
        default:
            return 0;
        }
    }
    return 1;
}

static inline int sscm_tr_share_next(
    const sscm_store *St, const sscm_view *V, int64_t ro, int64_t r1, int64_t sr
) {
    if (ro + 1 >= r1) return 0;
    int64_t next_tr = sscm_view_stored_row(St, V, ro + 1);
    return (next_tr >> St->L.tile_height_shift) == (sr >> St->L.tile_height_shift);
}

/* Forward declarations for multi-row tile (`L.tile_height_shift > 0`) worker kernels in `ops_row_tiles.h` */
static void sscm_scan_raw_item_tr(void *vctx, int64_t blk, sscm_scratch *sc);
static void sscm_reduce_item_tr(void *vctx, int64_t blk, sscm_scratch *sc);
static void sscm_reduce_u64_item_tr(void *vctx, int64_t blk, sscm_scratch *sc);
static void sscm_topn_item_tr(void *vctx, int64_t blk, sscm_scratch *sc);
static void sscm_group_reduce_item_tr(void *vctx, int64_t item, sscm_scratch *sc);
static void sscm_matmul_item_tr(void *vctx, int64_t blk, sscm_scratch *sc);
static void sscm_matmul_sparse_item_tr(void *vctx, int64_t blk, sscm_scratch *sc);
static void sscm_spgemm_item_tr(void *vctx, int64_t blk, sscm_scratch *sc);
static void sscm_rmatmul_sparse_item_tr(void *vctx, int64_t blk, sscm_scratch *sc);
static void sscm_rspgemm_item_tr(void *vctx, int64_t blk, sscm_scratch *sc);
static void sscm_rmatmul_item_tr(void *vctx, int64_t blk, sscm_scratch *sc);
static int sscm_rmatmul_tr_fast(
    const sscm_store *St, const sscm_view *V,
    const void *U_mat, int64_t ldu, int ncols, int dtype_tag, int nt,
    int cpost_in_epilogue,
    void *Z, int64_t ldz
);
static void sscm_csr_cnt_item_tr(void *vctx, int64_t blk, sscm_scratch *sc);
static void sscm_csc_win_item_tr(void *vctx, int64_t blk, sscm_scratch *sc);
static void sscm_dense_item_tr(void *vctx, int64_t blk, sscm_scratch *sc);

#include "ops_reduce.h"
#include "ops_spmm.h"
#include "ops_convert.h"
#include "ops_row_tiles.h"
#include "ops_cursor.h"

#endif /* SSCM_OPS_IMPL_H */
