/* ops_impl.h: Umbrella header for parallel compute, reduction, SpMM, conversion, and Wilcoxon kernels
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
        ((int64_t *)out)[idx] = (int64_t)v;
        break;
    case SSCM_OK_U64:
        ((uint64_t *)out)[idx] = (uint64_t)(v >= 0.0 ? v : 0.0);
        break;
    case SSCM_OK_I32:
        ((int32_t *)out)[idx] = (int32_t)v;
        break;
    case SSCM_OK_U32:
        ((uint32_t *)out)[idx] = (uint32_t)(v >= 0.0 ? v : 0.0);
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

static inline int sscm_is_pos_monotone_chain(const sscm_view *V) {
    if (V->eval_mode != SSCM_EVAL_LUT16 || V->c_post != NULL) return 0;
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

static inline int sscm_row_is_strictly_nonzero(const sscm_view *V, sscm_row_lut *lut, int64_t ro) {
    if (V->r_post && !(V->r_post[ro] != 0.0)) return 0;
    for (int32_t i = 0; i < V->nops; i++) {
        if (V->op_codes[i] == SSCM_OP_ROWMUL && !(V->op_vecs[i][ro] > 0.0)) return 0;
    }
    return sscm_lut_eval_row(lut, V, 1u) != 0.0;
}

/* Forward declarations for Power-of-2 Super-Row (`L.b_shift > 0`) worker kernels in `ops_superrow.h` */
static void sscm_scan_raw_item_sr(void *vctx, int64_t blk, sscm_scratch *sc);
static void sscm_reduce_item_sr(void *vctx, int64_t blk, sscm_scratch *sc);
static void sscm_reduce_u64_item_sr(void *vctx, int64_t blk, sscm_scratch *sc);
static void sscm_topn_item_sr(void *vctx, int64_t blk, sscm_scratch *sc);
static void sscm_group_reduce_item_sr(void *vctx, int64_t item, sscm_scratch *sc);
static void sscm_matmul_item_sr(void *vctx, int64_t blk, sscm_scratch *sc);
static void sscm_matmul_sparse_item_sr(void *vctx, int64_t blk, sscm_scratch *sc);
static void sscm_rmatmul_item_sr(void *vctx, int64_t blk, sscm_scratch *sc);
static void sscm_shifted_item_sr(void *vctx, int64_t blk, sscm_scratch *sc);
static void sscm_csr_cnt_item_sr(void *vctx, int64_t blk, sscm_scratch *sc);
static void sscm_csr_fill_item_sr(void *vctx, int64_t blk, sscm_scratch *sc);
static void sscm_csc_win_item_sr(void *vctx, int64_t blk, sscm_scratch *sc);
static void sscm_dense_item_sr(void *vctx, int64_t blk, sscm_scratch *sc);

#include "ops_reduce.h"
#include "ops_spmm.h"
#include "ops_convert.h"
#include "ops_wilcoxon.h"
#include "ops_superrow.h"

#endif /* SSCM_OPS_IMPL_H */
