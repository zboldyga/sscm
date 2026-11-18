/* ops_impl.h: Umbrella header for parallel compute, reduction, SpMM, conversion, and Wilcoxon kernels
   over `cscm_store` and 2-layer `cscm_view` (`pool.h` + `decode.h` + `val_eval.h`). */
#ifndef CSCM_OPS_IMPL_H
#define CSCM_OPS_IMPL_H

#include <float.h>
#include <math.h>
#include <stdlib.h>
#include <string.h>
#include "decode.h"
#include "val_eval.h"

/* ---------------------------------------------------------------- Shared typed writers & monotonicity predicates */

CSCM_INLINE void cscm_write_val(void *out, int out_kind, int64_t idx, double v) {
    switch (out_kind) {
    case CSCM_OK_F64:
        ((double *)out)[idx] = v;
        break;
    case CSCM_OK_F32:
        ((float *)out)[idx] = (float)v;
        break;
    case CSCM_OK_I64:
        ((int64_t *)out)[idx] = (int64_t)v;
        break;
    case CSCM_OK_U64:
        ((uint64_t *)out)[idx] = (uint64_t)(v >= 0.0 ? v : 0.0);
        break;
    case CSCM_OK_I32:
        ((int32_t *)out)[idx] = (int32_t)v;
        break;
    case CSCM_OK_U32:
        ((uint32_t *)out)[idx] = (uint32_t)(v >= 0.0 ? v : 0.0);
        break;
    case CSCM_OK_BOOL:
        ((uint8_t *)out)[idx] = (uint8_t)(v != 0.0);
        break;
    default:
        break;
    }
}

CSCM_INLINE void cscm_write_u32(void *out, int out_kind, int64_t idx, uint32_t u) {
    switch (out_kind) {
    case CSCM_OK_F64:
        ((double *)out)[idx] = (double)u;
        break;
    case CSCM_OK_F32:
        ((float *)out)[idx] = (float)u;
        break;
    case CSCM_OK_I64:
        ((int64_t *)out)[idx] = (int64_t)u;
        break;
    case CSCM_OK_U64:
        ((uint64_t *)out)[idx] = (uint64_t)u;
        break;
    case CSCM_OK_I32:
        ((int32_t *)out)[idx] = (int32_t)u;
        break;
    case CSCM_OK_U32:
        ((uint32_t *)out)[idx] = u;
        break;
    case CSCM_OK_BOOL:
        ((uint8_t *)out)[idx] = (uint8_t)(u != 0u);
        break;
    default:
        break;
    }
}

static inline int cscm_is_pos_monotone_chain(const cscm_view *V) {
    if (V->eval_mode != CSCM_EVAL_LUT16 || V->c_post != NULL) return 0;
    for (int32_t i = 0; i < V->nops; i++) {
        int32_t c = V->op_codes[i];
        double a = V->op_args[i];
        switch (c) {
        case CSCM_OP_ROWMUL:
            if (!V->op_vecs[i]) return 0;
            break;
        case CSCM_OP_MUL:
        case CSCM_OP_POW:
            if (!(a > 0.0)) return 0;
            break;
        case CSCM_OP_LOG1P:
        case CSCM_OP_EXPM1:
        case CSCM_OP_SQRT:
        case CSCM_OP_ASINH:
        case CSCM_OP_ABS:
            break;
        default:
            return 0;
        }
    }
    return 1;
}

static inline int cscm_row_is_strictly_nonzero(const cscm_view *V, cscm_row_lut *lut, int64_t ro) {
    if (V->r_post && !(V->r_post[ro] != 0.0)) return 0;
    for (int32_t i = 0; i < V->nops; i++) {
        if (V->op_codes[i] == CSCM_OP_ROWMUL && !(V->op_vecs[i][ro] > 0.0)) return 0;
    }
    return cscm_lut_eval_row(lut, V, 1u) != 0.0;
}

#include "ops_reduce.h"
#include "ops_spmm.h"
#include "ops_convert.h"
#include "ops_wilcoxon.h"

#endif /* CSCM_OPS_IMPL_H */
