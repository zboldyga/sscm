/* tv_spmm_units.c: Alive2 Refinement Wrappers for ops_spmm_tmpl.h Inner Loops (VERIFICATION_PLAN.md §4.3).
 *
 * Compiled at `-O3 -ffp-contract=off` (Scalar source with `-DSSCM_FORCE_SCALAR -fno-vectorize -fno-slp-vectorize`
 * vs auto-vectorized AVX2, AVX-512, and ARM64 NEON targets) across K in {1, 4, 15, 16, 32} for f64 and f32.
 * Proves zero illegal floating-point reassociation, zero FMA contraction, zero lane permutation/swapping
 * (including same-parity lane swaps such as lane 0 <-> lane 2), and zero vector-tail OOB read/write across:
 *   1. Production SpMM `sscm_spmm_tile_step_{f64,f32}` (both unfactored `factor_w1=0` and factored `factor_w1=1`,
 *      calling `sscm_spmm_accum_eq_row`, `sscm_spmm_madd_row`, and `sscm_spmm_flush_acc1` from `ops_spmm_tmpl.h`),
 *   2. Production rSpMM `sscm_rmm_seg_flush_{f64,f32}` (both `cpost_in_epilogue=0` and `cpost_in_epilogue=1`),
 *   3. Production rSpMM `sscm_rmm_tr_acc_panels_{f64,f32}`.
 *
 * Every input lane `0 .. K-1` (or `0 .. 2*K-1`) is populated with an independent symbolic value from a read-only
 * input struct (copied into exact-sized `[K]` / `[2*K]` stack buffers so any OOB vector load/store past `K` is
 * immediate UB in Alive2), and the output is queried at an arbitrary universally-quantified `uint32_t out_lane`.
 */

#define SSCM_VERIFY_SEQ 1
#include "src/sscm/_core/ops_impl.h"

#if defined(__clang__)
#define TV_NOINLINE __attribute__((noinline))
#define TV_UNROLL_FULL _Pragma("clang loop unroll(full)")
#else
#define TV_NOINLINE
#define TV_UNROLL_FULL
#endif

#define TV_SPMM_CASE1(ARR, LIM, ZERO, I)                                                   \
    case (uint32_t)(I): return ((I) < (LIM)) ? (ARR)[((I) < (LIM)) ? (I) : 0] : (ZERO);
#define TV_SPMM_CASE4(ARR, LIM, ZERO, B)                                                   \
    TV_SPMM_CASE1(ARR, LIM, ZERO, (B) + 0) TV_SPMM_CASE1(ARR, LIM, ZERO, (B) + 1)          \
    TV_SPMM_CASE1(ARR, LIM, ZERO, (B) + 2) TV_SPMM_CASE1(ARR, LIM, ZERO, (B) + 3)
#define TV_SPMM_CASE16(ARR, LIM, ZERO, B)                                                  \
    TV_SPMM_CASE4(ARR, LIM, ZERO, (B) + 0) TV_SPMM_CASE4(ARR, LIM, ZERO, (B) + 4)          \
    TV_SPMM_CASE4(ARR, LIM, ZERO, (B) + 8) TV_SPMM_CASE4(ARR, LIM, ZERO, (B) + 12)
#define TV_SPMM_RETURN_64(ARR, LIM, LANE, ZERO)                                            \
    switch (LANE) {                                                                        \
        TV_SPMM_CASE16(ARR, LIM, ZERO, 0)                                                  \
        TV_SPMM_CASE16(ARR, LIM, ZERO, 16)                                                 \
        TV_SPMM_CASE16(ARR, LIM, ZERO, 32)                                                 \
        TV_SPMM_CASE16(ARR, LIM, ZERO, 48)                                                 \
        default: return (ZERO);                                                            \
    }

#define DEF_TV_SPMM_TYPED_K(SFX, SCALAR, ZERO, KVAL)                                       \
typedef struct {                                                                           \
    SCALAR eq0[(KVAL)];                                                                    \
    SCALAR eq1[(KVAL)];                                                                    \
    SCALAR gt[(KVAL)];                                                                     \
    SCALAR y[(KVAL)];                                                                      \
} tv_spmm_in_##SFX##_k##KVAL;                                                              \
                                                                                           \
typedef struct {                                                                           \
    SCALAR zs[2 * (KVAL)];                                                                 \
    SCALAR dst[2 * (KVAL)];                                                                \
} tv_rspmm_flush_in_##SFX##_k##KVAL;                                                       \
                                                                                           \
typedef struct {                                                                           \
    SCALAR u[2 * (KVAL)];                                                                  \
    SCALAR zout[2 * (KVAL)];                                                               \
} tv_rspmm_tr_in_##SFX##_k##KVAL;                                                          \
                                                                                           \
static TV_NOINLINE void spmm_kern_##SFX##_k##KVAL(                                         \
    const SCALAR *SSCM_RESTRICT l_eq0,                                                     \
    const SCALAR *SSCM_RESTRICT l_eq1,                                                     \
    const SCALAR *SSCM_RESTRICT l_gt,                                                      \
    SCALAR w1,                                                                             \
    SCALAR wv,                                                                             \
    SCALAR *SSCM_RESTRICT l_y                                                              \
) {                                                                                        \
    SCALAR acc1[(KVAL)];                                                                   \
    sscm_spmm_tile_step_##SFX((KVAL), 0, 0, w1, wv, l_eq0, l_eq1, l_gt, acc1, l_y);        \
}                                                                                          \
                                                                                           \
static TV_NOINLINE void spmm_fact_kern_##SFX##_k##KVAL(                                    \
    const SCALAR *SSCM_RESTRICT l_eq0,                                                     \
    const SCALAR *SSCM_RESTRICT l_eq1,                                                     \
    const SCALAR *SSCM_RESTRICT l_gt,                                                      \
    SCALAR w1,                                                                             \
    SCALAR wv,                                                                             \
    SCALAR *SSCM_RESTRICT l_y                                                              \
) {                                                                                        \
    SCALAR acc1[(KVAL)];                                                                   \
    sscm_spmm_tile_step_##SFX((KVAL), 1, 0, w1, wv, l_eq0, l_eq1, l_gt, acc1, l_y);        \
}                                                                                          \
                                                                                           \
TV_NOINLINE SCALAR tv_spmm_inner_##SFX##_k##KVAL(                                          \
    const tv_spmm_in_##SFX##_k##KVAL *in,                                                  \
    SCALAR w1,                                                                             \
    SCALAR wv,                                                                             \
    uint32_t out_lane                                                                      \
) {                                                                                        \
    if (out_lane >= (uint32_t)(KVAL)) return (ZERO);                                       \
    SCALAR l_eq0[(KVAL)], l_eq1[(KVAL)], l_gt[(KVAL)], l_y[(KVAL)];                        \
    TV_UNROLL_FULL for (int i = 0; i < (KVAL); i++) {                                      \
        l_eq0[i] = in->eq0[i];                                                             \
        l_eq1[i] = in->eq1[i];                                                             \
        l_gt[i]  = in->gt[i];                                                              \
        l_y[i]   = in->y[i];                                                               \
    }                                                                                      \
    spmm_kern_##SFX##_k##KVAL(l_eq0, l_eq1, l_gt, w1, wv, l_y);                            \
    TV_SPMM_RETURN_64(l_y, (KVAL), out_lane, (ZERO))                                       \
}                                                                                          \
                                                                                           \
TV_NOINLINE SCALAR tv_spmm_factored_##SFX##_k##KVAL(                                       \
    const tv_spmm_in_##SFX##_k##KVAL *in,                                                  \
    SCALAR w1,                                                                             \
    SCALAR wv,                                                                             \
    uint32_t out_lane                                                                      \
) {                                                                                        \
    if (out_lane >= (uint32_t)(KVAL)) return (ZERO);                                       \
    SCALAR l_eq0[(KVAL)], l_eq1[(KVAL)], l_gt[(KVAL)], l_y[(KVAL)];                        \
    TV_UNROLL_FULL for (int i = 0; i < (KVAL); i++) {                                      \
        l_eq0[i] = in->eq0[i];                                                             \
        l_eq1[i] = in->eq1[i];                                                             \
        l_gt[i]  = in->gt[i];                                                              \
        l_y[i]   = in->y[i];                                                               \
    }                                                                                      \
    spmm_fact_kern_##SFX##_k##KVAL(l_eq0, l_eq1, l_gt, w1, wv, l_y);                       \
    TV_SPMM_RETURN_64(l_y, (KVAL), out_lane, (ZERO))                                       \
}                                                                                          \
                                                                                           \
static TV_NOINLINE void rspmm_flush_kern_##SFX##_k##KVAL(                                  \
    const SCALAR *SSCM_RESTRICT l_Zs,                                                      \
    SCALAR *SSCM_RESTRICT l_dst                                                            \
) {                                                                                        \
    const int32_t tile_sos[2] = {0, 1};                                                    \
    sscm_view V;                                                                           \
    memset(&V, 0, sizeof(V));                                                              \
    sscm_rmm_seg_ctx ctx;                                                                  \
    memset(&ctx, 0, sizeof(ctx));                                                          \
    ctx.Z = l_dst;                                                                         \
    ctx.ldz = (KVAL);                                                                      \
    sscm_rmm_seg_flush_##SFX(&ctx, &V, 0, 0, 0u, 2u, 0, (KVAL), tile_sos, l_Zs);           \
}                                                                                          \
                                                                                           \
static TV_NOINLINE void rspmm_flush_cpost_kern_##SFX##_k##KVAL(                            \
    const SCALAR *SSCM_RESTRICT l_Zs,                                                      \
    double cm0,                                                                            \
    double cm1,                                                                            \
    SCALAR *SSCM_RESTRICT l_dst                                                            \
) {                                                                                        \
    const int32_t tile_sos[2] = {0, 1};                                                    \
    const double cpost_st[2] = {cm0, cm1};                                                 \
    sscm_view V;                                                                           \
    memset(&V, 0, sizeof(V));                                                              \
    V.c_post_st = cpost_st;                                                                \
    sscm_rmm_seg_ctx ctx;                                                                  \
    memset(&ctx, 0, sizeof(ctx));                                                          \
    ctx.Z = l_dst;                                                                         \
    ctx.ldz = (KVAL);                                                                      \
    ctx.cpost_in_epilogue = 1;                                                             \
    sscm_rmm_seg_flush_##SFX(&ctx, &V, 0, 0, 0u, 2u, 0, (KVAL), tile_sos, l_Zs);           \
}                                                                                          \
                                                                                           \
TV_NOINLINE SCALAR tv_rspmm_flush_##SFX##_k##KVAL(                                         \
    const tv_rspmm_flush_in_##SFX##_k##KVAL *in,                                           \
    uint32_t out_lane                                                                      \
) {                                                                                        \
    if (out_lane >= (uint32_t)(2 * (KVAL))) return (ZERO);                                 \
    SCALAR l_Zs[2 * (KVAL)], l_dst[2 * (KVAL)];                                            \
    TV_UNROLL_FULL for (int i = 0; i < 2 * (KVAL); i++) {                                  \
        l_Zs[i]  = in->zs[i];                                                              \
        l_dst[i] = in->dst[i];                                                             \
    }                                                                                      \
    rspmm_flush_kern_##SFX##_k##KVAL(l_Zs, l_dst);                                         \
    TV_SPMM_RETURN_64(l_dst, 2 * (KVAL), out_lane, (ZERO))                                 \
}                                                                                          \
                                                                                           \
TV_NOINLINE SCALAR tv_rspmm_flush_cpost_##SFX##_k##KVAL(                                   \
    const tv_rspmm_flush_in_##SFX##_k##KVAL *in,                                           \
    double cm0,                                                                            \
    double cm1,                                                                            \
    uint32_t out_lane                                                                      \
) {                                                                                        \
    if (out_lane >= (uint32_t)(2 * (KVAL))) return (ZERO);                                 \
    SCALAR l_Zs[2 * (KVAL)], l_dst[2 * (KVAL)];                                            \
    TV_UNROLL_FULL for (int i = 0; i < 2 * (KVAL); i++) {                                  \
        l_Zs[i]  = in->zs[i];                                                              \
        l_dst[i] = in->dst[i];                                                             \
    }                                                                                      \
    rspmm_flush_cpost_kern_##SFX##_k##KVAL(l_Zs, cm0, cm1, l_dst);                         \
    TV_SPMM_RETURN_64(l_dst, 2 * (KVAL), out_lane, (ZERO))                                 \
}                                                                                          \
                                                                                           \
static TV_NOINLINE void rspmm_tr_kern_##SFX##_k##KVAL(                                     \
    const SCALAR *SSCM_RESTRICT l_U,                                                       \
    SCALAR bwv0,                                                                           \
    SCALAR bwv1,                                                                           \
    SCALAR *SSCM_RESTRICT l_Zout,                                                          \
    SCALAR *SSCM_RESTRICT ws                                                               \
) {                                                                                        \
    const int32_t sos[2] = {0, 1};                                                         \
    const uint32_t brc[2] = {(0u << 16) | 0u, (1u << 16) | 1u};                            \
    const SCALAR bwv[2] = {bwv0, bwv1};                                                    \
    sscm_store St;                                                                         \
    memset(&St, 0, sizeof(St));                                                            \
    St.L.src_of_stored = sos;                                                              \
    sscm_view V;                                                                           \
    memset(&V, 0, sizeof(V));                                                              \
    sscm_scratch sc;                                                                       \
    memset(&sc, 0, sizeof(sc));                                                            \
    sscm_rmm_tr_acc_panels_##SFX(                                                          \
        &St, &V, 0u, 2u, (KVAL), 1, 0, 0, 0u, 2u,                                          \
        brc, bwv, l_U, (KVAL), l_Zout, (KVAL), ws, &sc                                     \
    );                                                                                     \
}                                                                                          \
                                                                                           \
TV_NOINLINE SCALAR tv_rspmm_tr_panels_##SFX##_k##KVAL(                                     \
    const tv_rspmm_tr_in_##SFX##_k##KVAL *in,                                              \
    SCALAR bwv0,                                                                           \
    SCALAR bwv1,                                                                           \
    uint32_t out_lane                                                                      \
) {                                                                                        \
    if (out_lane >= (uint32_t)(2 * (KVAL))) return (ZERO);                                 \
    SCALAR l_U[2 * (KVAL)], l_Zout[2 * (KVAL)], ws[2 * (KVAL)];                            \
    TV_UNROLL_FULL for (int i = 0; i < 2 * (KVAL); i++) {                                  \
        l_U[i]    = in->u[i];                                                              \
        l_Zout[i] = in->zout[i];                                                           \
        ws[i]     = (ZERO);                                                                \
    }                                                                                      \
    rspmm_tr_kern_##SFX##_k##KVAL(l_U, bwv0, bwv1, l_Zout, ws);                            \
    TV_SPMM_RETURN_64(l_Zout, 2 * (KVAL), out_lane, (ZERO))                                \
}

#define DEF_TV_SPMM_K(KVAL)                                                                \
    DEF_TV_SPMM_TYPED_K(f64, double, 0.0,  KVAL)                                           \
    DEF_TV_SPMM_TYPED_K(f32, float,  0.0f, KVAL)

DEF_TV_SPMM_K(1)
DEF_TV_SPMM_K(4)
DEF_TV_SPMM_K(15)
DEF_TV_SPMM_K(16)
DEF_TV_SPMM_K(32)
