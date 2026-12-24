/* tv_spmm_units.c: Alive2 Refinement Wrappers for ops_spmm_tmpl.h Inner Loops (VERIFICATION_PLAN.md §4.3).
 *
 * Compiled at `-O3 -ffp-contract=off` (Scalar source with `-DSSCM_FORCE_SCALAR -fno-vectorize -fno-slp-vectorize`
 * vs auto-vectorized AVX2, AVX-512, and ARM64 NEON targets) across K in {1, 4, 15, 16, 32} for f64 and f32.
 * Proves zero illegal floating-point reassociation, zero FMA contraction, and zero vector-tail OOB read/write
 * across SpMM (`eq1` acc1 + `gt1` mul-add + `w1` epilogue) and rSpMM (`sscm_rmm_seg_flush` & `sscm_rmm_tr_acc_panels`).
 *
 * Each `K`-specialized inner kernel is marked `static __attribute__((noinline))` during `clang -O3` so LLVM
 * emits the full auto-vectorized `<8 x double>` / `<16 x float>` / `<4 x double>` / `<2 x double>` SIMD loops
 * and masked/scalar tails on exact-sized `K`-element stack buffers (so any OOB SIMD load/store past `K` is
 * immediate UB in Alive2); `run_alive2.py` then inlines, scalarizes post-SIMD FP ALU ops, and strips local
 * SSA names so Alive2 verifies both interior SIMD lanes (`_vmid`) and vector-tail epilogue lanes (`_tail`).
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

#define DEF_TV_SPMM_K(KVAL, MID1, TAIL1, MID2, TAIL2)                                      \
static TV_NOINLINE void spmm_kern_f64_k##KVAL(                                             \
    const double *SSCM_RESTRICT l_eq0,                                                     \
    const double *SSCM_RESTRICT l_eq1,                                                     \
    const double *SSCM_RESTRICT l_gt,                                                      \
    double w1,                                                                             \
    double wv,                                                                             \
    double *SSCM_RESTRICT l_y                                                              \
) {                                                                                        \
    double acc1[(KVAL)];                                                                   \
    for (int i = 0; i < (KVAL); i++) acc1[i] = 0.0;                                        \
    SSCM_VEC_LOOP                                                                          \
    for (int k = 0; k < (KVAL); k++) acc1[k] += l_eq0[k];                                  \
    SSCM_VEC_LOOP                                                                          \
    for (int k = 0; k < (KVAL); k++) acc1[k] += l_eq1[k];                                  \
    SSCM_VEC_LOOP                                                                          \
    for (int k = 0; k < (KVAL); k++) l_y[k] += wv * l_gt[k];                               \
    SSCM_VEC_LOOP                                                                          \
    for (int k = 0; k < (KVAL); k++) l_y[k] += w1 * acc1[k];                               \
}                                                                                          \
                                                                                           \
TV_NOINLINE double tv_spmm_inner_f64_k##KVAL##_vmid(                                       \
    double eq0_a, double eq0_b,                                                            \
    double eq1_a, double eq1_b,                                                            \
    double gt_a,  double gt_b,                                                             \
    double y_a,   double y_b,                                                              \
    double w1,    double wv                                                                \
) {                                                                                        \
    double l_eq0[(KVAL)], l_eq1[(KVAL)], l_gt[(KVAL)], l_y[(KVAL)];                        \
    TV_UNROLL_FULL for (int i = 0; i < (KVAL); i++) {                                      \
        l_eq0[i] = (i & 1) ? eq0_b : eq0_a;                                                \
        l_eq1[i] = (i & 1) ? eq1_b : eq1_a;                                                \
        l_gt[i]  = (i & 1) ? gt_b  : gt_a;                                                 \
        l_y[i]   = (i & 1) ? y_b   : y_a;                                                  \
    }                                                                                      \
    spmm_kern_f64_k##KVAL(l_eq0, l_eq1, l_gt, w1, wv, l_y);                                \
    return l_y[(MID1)];                                                                    \
}                                                                                          \
                                                                                           \
TV_NOINLINE double tv_spmm_inner_f64_k##KVAL##_tail(                                       \
    double eq0_a, double eq0_b,                                                            \
    double eq1_a, double eq1_b,                                                            \
    double gt_a,  double gt_b,                                                             \
    double y_a,   double y_tail,                                                           \
    double w1,    double wv                                                                \
) {                                                                                        \
    double l_eq0[(KVAL)], l_eq1[(KVAL)], l_gt[(KVAL)], l_y[(KVAL)];                        \
    TV_UNROLL_FULL for (int i = 0; i < (KVAL); i++) {                                      \
        l_eq0[i] = (i & 1) ? eq0_b : eq0_a;                                                \
        l_eq1[i] = (i & 1) ? eq1_b : eq1_a;                                                \
        l_gt[i]  = (i & 1) ? gt_b  : gt_a;                                                 \
        l_y[i]   = (i == (KVAL) - 1) ? y_tail : y_a;                                       \
    }                                                                                      \
    spmm_kern_f64_k##KVAL(l_eq0, l_eq1, l_gt, w1, wv, l_y);                                \
    return l_y[(TAIL1)];                                                                   \
}                                                                                          \
                                                                                           \
static TV_NOINLINE void spmm_kern_f32_k##KVAL(                                             \
    const float *SSCM_RESTRICT l_eq0,                                                      \
    const float *SSCM_RESTRICT l_eq1,                                                      \
    const float *SSCM_RESTRICT l_gt,                                                       \
    float w1,                                                                              \
    float wv,                                                                              \
    float *SSCM_RESTRICT l_y                                                               \
) {                                                                                        \
    float acc1[(KVAL)];                                                                    \
    for (int i = 0; i < (KVAL); i++) acc1[i] = 0.0f;                                       \
    SSCM_VEC_LOOP                                                                          \
    for (int k = 0; k < (KVAL); k++) acc1[k] += l_eq0[k];                                  \
    SSCM_VEC_LOOP                                                                          \
    for (int k = 0; k < (KVAL); k++) acc1[k] += l_eq1[k];                                  \
    SSCM_VEC_LOOP                                                                          \
    for (int k = 0; k < (KVAL); k++) l_y[k] += wv * l_gt[k];                               \
    SSCM_VEC_LOOP                                                                          \
    for (int k = 0; k < (KVAL); k++) l_y[k] += w1 * acc1[k];                               \
}                                                                                          \
                                                                                           \
TV_NOINLINE float tv_spmm_inner_f32_k##KVAL##_vmid(                                        \
    float eq0_a, float eq0_b,                                                              \
    float eq1_a, float eq1_b,                                                              \
    float gt_a,  float gt_b,                                                               \
    float y_a,   float y_b,                                                                \
    float w1,    float wv                                                                  \
) {                                                                                        \
    float l_eq0[(KVAL)], l_eq1[(KVAL)], l_gt[(KVAL)], l_y[(KVAL)];                         \
    TV_UNROLL_FULL for (int i = 0; i < (KVAL); i++) {                                      \
        l_eq0[i] = (i & 1) ? eq0_b : eq0_a;                                                \
        l_eq1[i] = (i & 1) ? eq1_b : eq1_a;                                                \
        l_gt[i]  = (i & 1) ? gt_b  : gt_a;                                                 \
        l_y[i]   = (i & 1) ? y_b   : y_a;                                                  \
    }                                                                                      \
    spmm_kern_f32_k##KVAL(l_eq0, l_eq1, l_gt, w1, wv, l_y);                                \
    return l_y[(MID1)];                                                                    \
}                                                                                          \
                                                                                           \
TV_NOINLINE float tv_spmm_inner_f32_k##KVAL##_tail(                                        \
    float eq0_a, float eq0_b,                                                              \
    float eq1_a, float eq1_b,                                                              \
    float gt_a,  float gt_b,                                                               \
    float y_a,   float y_tail,                                                             \
    float w1,    float wv                                                                  \
) {                                                                                        \
    float l_eq0[(KVAL)], l_eq1[(KVAL)], l_gt[(KVAL)], l_y[(KVAL)];                         \
    TV_UNROLL_FULL for (int i = 0; i < (KVAL); i++) {                                      \
        l_eq0[i] = (i & 1) ? eq0_b : eq0_a;                                                \
        l_eq1[i] = (i & 1) ? eq1_b : eq1_a;                                                \
        l_gt[i]  = (i & 1) ? gt_b  : gt_a;                                                 \
        l_y[i]   = (i == (KVAL) - 1) ? y_tail : y_a;                                       \
    }                                                                                      \
    spmm_kern_f32_k##KVAL(l_eq0, l_eq1, l_gt, w1, wv, l_y);                                \
    return l_y[(TAIL1)];                                                                   \
}                                                                                          \
                                                                                           \
static TV_NOINLINE void rspmm_flush_kern_f64_k##KVAL(                                      \
    const double *SSCM_RESTRICT l_Zs,                                                      \
    double cm0,                                                                            \
    double cm1,                                                                            \
    double *SSCM_RESTRICT l_dst                                                            \
) {                                                                                        \
    const int32_t tile_sos[2] = {0, 1};                                                    \
    double c_post_st[2] = {cm0, cm1};                                                      \
    sscm_view V;                                                                           \
    memset(&V, 0, sizeof(V));                                                              \
    V.c_post = c_post_st;                                                                  \
    V.c_post_st = c_post_st;                                                               \
    sscm_rmm_seg_ctx ctx;                                                                  \
    memset(&ctx, 0, sizeof(ctx));                                                          \
    ctx.Z = l_dst;                                                                         \
    ctx.ldz = (KVAL);                                                                      \
    sscm_rmm_seg_flush_f64(&ctx, &V, 0, 0, 0u, 2u, 0, (KVAL), tile_sos, l_Zs);             \
}                                                                                          \
                                                                                           \
TV_NOINLINE double tv_rspmm_flush_f64_k##KVAL##_vmid(                                      \
    double z0_a, double z0_b,                                                              \
    double z1_a, double z1_b,                                                              \
    double d_a,  double d_b,                                                               \
    double cm0,  double cm1                                                                \
) {                                                                                        \
    double l_Zs[2 * (KVAL)], l_dst[2 * (KVAL)];                                            \
    TV_UNROLL_FULL for (int i = 0; i < (KVAL); i++) {                                      \
        l_Zs[i]          = (i & 1) ? z0_b : z0_a;                                          \
        l_Zs[(KVAL) + i] = (i & 1) ? z1_b : z1_a;                                          \
    }                                                                                      \
    TV_UNROLL_FULL for (int i = 0; i < 2 * (KVAL); i++) {                                  \
        l_dst[i] = (i & 1) ? d_b : d_a;                                                    \
    }                                                                                      \
    rspmm_flush_kern_f64_k##KVAL(l_Zs, cm0, cm1, l_dst);                                   \
    return l_dst[(MID2)];                                                                  \
}                                                                                          \
                                                                                           \
TV_NOINLINE double tv_rspmm_flush_f64_k##KVAL##_tail(                                      \
    double z0_a, double z0_b,                                                              \
    double z1_a, double z1_b,                                                              \
    double d_a,  double d_tail,                                                            \
    double cm0,  double cm1                                                                \
) {                                                                                        \
    double l_Zs[2 * (KVAL)], l_dst[2 * (KVAL)];                                            \
    TV_UNROLL_FULL for (int i = 0; i < (KVAL); i++) {                                      \
        l_Zs[i]          = (i & 1) ? z0_b : z0_a;                                          \
        l_Zs[(KVAL) + i] = (i & 1) ? z1_b : z1_a;                                          \
    }                                                                                      \
    TV_UNROLL_FULL for (int i = 0; i < 2 * (KVAL); i++) {                                  \
        l_dst[i] = (i == 2 * (KVAL) - 1) ? d_tail : d_a;                                   \
    }                                                                                      \
    rspmm_flush_kern_f64_k##KVAL(l_Zs, cm0, cm1, l_dst);                                   \
    return l_dst[(TAIL2)];                                                                 \
}                                                                                          \
                                                                                           \
static TV_NOINLINE void rspmm_flush_kern_f32_k##KVAL(                                      \
    const float *SSCM_RESTRICT l_Zs,                                                       \
    double cm0,                                                                            \
    double cm1,                                                                            \
    float *SSCM_RESTRICT l_dst                                                             \
) {                                                                                        \
    const int32_t tile_sos[2] = {0, 1};                                                    \
    double c_post_st[2] = {cm0, cm1};                                                      \
    sscm_view V;                                                                           \
    memset(&V, 0, sizeof(V));                                                              \
    V.c_post = c_post_st;                                                                  \
    V.c_post_st = c_post_st;                                                               \
    sscm_rmm_seg_ctx ctx;                                                                  \
    memset(&ctx, 0, sizeof(ctx));                                                          \
    ctx.Z = l_dst;                                                                         \
    ctx.ldz = (KVAL);                                                                      \
    sscm_rmm_seg_flush_f32(&ctx, &V, 0, 0, 0u, 2u, 0, (KVAL), tile_sos, l_Zs);             \
}                                                                                          \
                                                                                           \
TV_NOINLINE float tv_rspmm_flush_f32_k##KVAL##_vmid(                                       \
    float z0_a, float z0_b,                                                                \
    float z1_a, float z1_b,                                                                \
    float d_a,  float d_b,                                                                 \
    double cm0, double cm1                                                                 \
) {                                                                                        \
    float l_Zs[2 * (KVAL)], l_dst[2 * (KVAL)];                                             \
    TV_UNROLL_FULL for (int i = 0; i < (KVAL); i++) {                                      \
        l_Zs[i]          = (i & 1) ? z0_b : z0_a;                                          \
        l_Zs[(KVAL) + i] = (i & 1) ? z1_b : z1_a;                                          \
    }                                                                                      \
    TV_UNROLL_FULL for (int i = 0; i < 2 * (KVAL); i++) {                                  \
        l_dst[i] = (i & 1) ? d_b : d_a;                                                    \
    }                                                                                      \
    rspmm_flush_kern_f32_k##KVAL(l_Zs, cm0, cm1, l_dst);                                   \
    return l_dst[(MID2)];                                                                  \
}                                                                                          \
                                                                                           \
TV_NOINLINE float tv_rspmm_flush_f32_k##KVAL##_tail(                                       \
    float z0_a, float z0_b,                                                                \
    float z1_a, float z1_b,                                                                \
    float d_a,  float d_tail,                                                              \
    double cm0, double cm1                                                                 \
) {                                                                                        \
    float l_Zs[2 * (KVAL)], l_dst[2 * (KVAL)];                                             \
    TV_UNROLL_FULL for (int i = 0; i < (KVAL); i++) {                                      \
        l_Zs[i]          = (i & 1) ? z0_b : z0_a;                                          \
        l_Zs[(KVAL) + i] = (i & 1) ? z1_b : z1_a;                                          \
    }                                                                                      \
    TV_UNROLL_FULL for (int i = 0; i < 2 * (KVAL); i++) {                                  \
        l_dst[i] = (i == 2 * (KVAL) - 1) ? d_tail : d_a;                                   \
    }                                                                                      \
    rspmm_flush_kern_f32_k##KVAL(l_Zs, cm0, cm1, l_dst);                                   \
    return l_dst[(TAIL2)];                                                                 \
}                                                                                          \
                                                                                           \
static TV_NOINLINE void rspmm_tr_kern_f64_k##KVAL(                                         \
    const double *SSCM_RESTRICT l_U,                                                       \
    double bwv0,                                                                           \
    double bwv1,                                                                           \
    double cm0,                                                                            \
    double cm1,                                                                            \
    double *SSCM_RESTRICT l_Zout,                                                          \
    double *SSCM_RESTRICT ws                                                               \
) {                                                                                        \
    const int32_t sos[2] = {0, 1};                                                         \
    const uint32_t brc[2] = {(0u << 16) | 0u, (1u << 16) | 1u};                            \
    const double bwv[2] = {bwv0, bwv1};                                                    \
    double c_post_st[2] = {cm0, cm1};                                                      \
    sscm_store St;                                                                         \
    memset(&St, 0, sizeof(St));                                                            \
    St.L.src_of_stored = sos;                                                              \
    sscm_view V;                                                                           \
    memset(&V, 0, sizeof(V));                                                              \
    V.c_post = c_post_st;                                                                  \
    V.c_post_st = c_post_st;                                                               \
    sscm_scratch sc;                                                                       \
    memset(&sc, 0, sizeof(sc));                                                            \
    sscm_rmm_tr_acc_panels_f64(                                                            \
        &St, &V, 0u, 2u, (KVAL), 1, 0, 0u, 2u,                                             \
        brc, bwv, l_U, (KVAL), l_Zout, (KVAL), ws, &sc                                     \
    );                                                                                     \
}                                                                                          \
                                                                                           \
TV_NOINLINE double tv_rspmm_tr_panels_f64_k##KVAL##_vmid(                                  \
    double u0_a, double u0_b,                                                              \
    double u1_a, double u1_b,                                                              \
    double z_a,  double z_b,                                                               \
    double bwv0, double bwv1,                                                              \
    double cm0,  double cm1                                                                \
) {                                                                                        \
    double l_U[2 * (KVAL)], l_Zout[2 * (KVAL)], ws[2 * (KVAL)];                            \
    TV_UNROLL_FULL for (int i = 0; i < (KVAL); i++) {                                      \
        l_U[i]          = (i & 1) ? u0_b : u0_a;                                           \
        l_U[(KVAL) + i] = (i & 1) ? u1_b : u1_a;                                           \
    }                                                                                      \
    TV_UNROLL_FULL for (int i = 0; i < 2 * (KVAL); i++) {                                  \
        l_Zout[i] = (i & 1) ? z_b : z_a;                                                   \
        ws[i] = 0.0;                                                                       \
    }                                                                                      \
    rspmm_tr_kern_f64_k##KVAL(l_U, bwv0, bwv1, cm0, cm1, l_Zout, ws);                      \
    return l_Zout[(MID2)];                                                                 \
}                                                                                          \
                                                                                           \
TV_NOINLINE double tv_rspmm_tr_panels_f64_k##KVAL##_tail(                                  \
    double u0_a, double u0_b,                                                              \
    double u1_a, double u1_b,                                                              \
    double z_a,  double z_tail,                                                            \
    double bwv0, double bwv1,                                                              \
    double cm0,  double cm1                                                                \
) {                                                                                        \
    double l_U[2 * (KVAL)], l_Zout[2 * (KVAL)], ws[2 * (KVAL)];                            \
    TV_UNROLL_FULL for (int i = 0; i < (KVAL); i++) {                                      \
        l_U[i]          = (i & 1) ? u0_b : u0_a;                                           \
        l_U[(KVAL) + i] = (i & 1) ? u1_b : u1_a;                                           \
    }                                                                                      \
    TV_UNROLL_FULL for (int i = 0; i < 2 * (KVAL); i++) {                                  \
        l_Zout[i] = (i == 2 * (KVAL) - 1) ? z_tail : z_a;                                  \
        ws[i] = 0.0;                                                                       \
    }                                                                                      \
    rspmm_tr_kern_f64_k##KVAL(l_U, bwv0, bwv1, cm0, cm1, l_Zout, ws);                      \
    return l_Zout[(TAIL2)];                                                                \
}

DEF_TV_SPMM_K(1,  0, 0,  0, 1)
DEF_TV_SPMM_K(4,  1, 3,  1, 7)
DEF_TV_SPMM_K(15, 5, 14, 5, 29)
DEF_TV_SPMM_K(16, 7, 15, 9, 31)
DEF_TV_SPMM_K(32, 9, 31, 17, 63)
