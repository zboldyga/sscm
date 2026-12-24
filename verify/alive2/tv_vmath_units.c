/* tv_vmath_units.c: Full Alive2 SIMD Refinement Wrappers for vmath.h (VERIFICATION_PLAN.md §4.3).
 *
 * Covers every SIMD primitive and transcendental in `src/sscm/_core/vmath.h` across AVX-512
 * (8 f64 / 16 u32 lanes), AVX2 (4 f64 / 8 u32 lanes), and ARM64 NEON (2 f64 / 4 u32 lanes).
 */

#define SSCM_VERIFY_VMATH_SEAMS 1
#include "src/sscm/_core/vmath.h"

#if defined(__clang__)
#define TV_NOINLINE __attribute__((noinline))
#define TV_UNROLL_FULL _Pragma("clang loop unroll(full)")
#else
#define TV_NOINLINE
#define TV_UNROLL_FULL
#endif

#define TV_SELECT9(ARR, LANE, ZERO)  \
    switch (LANE) {                  \
        case 0u: return (ARR)[0];    \
        case 1u: return (ARR)[1];    \
        case 2u: return (ARR)[2];    \
        case 3u: return (ARR)[3];    \
        case 4u: return (ARR)[4];    \
        case 5u: return (ARR)[5];    \
        case 6u: return (ARR)[6];    \
        case 7u: return (ARR)[7];    \
        case 8u: return (ARR)[8];    \
        default: return (ZERO);      \
    }

/* -------------------------------------------------------------------------
 * 1. Integer Mask, Reduction, Conversion, Scale & Sqrt Primitives
 * ------------------------------------------------------------------------- */

TV_NOINLINE uint64_t tv_vmath_ge64_mask_u32(
    uint32_t u0, uint32_t u1, uint32_t u2, uint32_t u3, uint32_t u_tail
) {
    uint32_t local_src[19] = {
        u0, u1, u2, u3, u0, u1, u2, u3,
        u0, u1, u2, u3, u0, u1, u2, u3,
        u0, u1, u_tail
    };
    return vmath_ge64_mask_u32(local_src, 19u);
}

TV_NOINLINE uint32_t tv_vmath_or_u32(
    uint32_t u0, uint32_t u1, uint32_t u2, uint32_t u3, uint32_t u_tail
) {
    uint32_t local_src[19] = {
        u0, u1, u2, u3, u0, u1, u2, u3,
        u0, u1, u2, u3, u0, u1, u2, u3,
        u0, u1, u_tail
    };
    return vmath_or_u32(local_src, 19u);
}

TV_NOINLINE double tv_vmath_u32_to_f64_vmid(uint32_t u0, uint32_t u1, uint32_t u2, uint32_t u3) {
    uint32_t local_src[9] = {u0, u1, u2, u3, u0, u1, u2, u3, u0};
    double local_dst[9];
    vmath_u32_to_f64(local_src, local_dst, 9u);
    return local_dst[3];
}

TV_NOINLINE double tv_vmath_u32_to_f64_tail(uint32_t u0, uint32_t u_tail) {
    uint32_t local_src[9] = {u0, u0, u0, u0, u0, u0, u0, u0, u_tail};
    double local_dst[9];
    vmath_u32_to_f64(local_src, local_dst, 9u);
    return local_dst[8];
}

TV_NOINLINE float tv_vmath_f64_to_f32_vmid(double x0, double x1) {
    double local_src[9] = {x0, x1, x0, x1, x0, x1, x0, x1, x0};
    float local_dst[9];
    vmath_f64_to_f32(local_src, local_dst, 9u);
    return local_dst[3];
}

TV_NOINLINE float tv_vmath_f64_to_f32_tail(double x0, double x_tail) {
    double local_src[9] = {x0, x0, x0, x0, x0, x0, x0, x0, x_tail};
    float local_dst[9];
    vmath_f64_to_f32(local_src, local_dst, 9u);
    return local_dst[8];
}

TV_NOINLINE double tv_vmath_scale_f64_vmid(double x0, double x1, double s) {
    double dst[9] = {x0, x1, x0, x1, x0, x1, x0, x1, x0};
    vmath_scale_f64(dst, s, 9u);
    return dst[3];
}

TV_NOINLINE double tv_vmath_scale_f64_tail(double x0, double x_tail, double s) {
    double dst[9] = {x0, x0, x0, x0, x0, x0, x0, x0, x_tail};
    vmath_scale_f64(dst, s, 9u);
    return dst[8];
}

TV_NOINLINE double tv_vmath_sqrt_f64_vmid(double x0, double x1) {
    double src[9] = {x0, x1, x0, x1, x0, x1, x0, x1, x0};
    double dst[9];
    vmath_sqrt_f64(src, dst, 9u);
    return dst[3];
}

TV_NOINLINE double tv_vmath_sqrt_f64_tail(double x0, double x_tail) {
    double src[9] = {x0, x0, x0, x0, x0, x0, x0, x0, x_tail};
    double dst[9];
    vmath_sqrt_f64(src, dst, 9u);
    return dst[8];
}

/* -------------------------------------------------------------------------
 * 2. Zero-Gap Compositional Transcendental Proofs (Stage 1 + Stage 2)
 * ------------------------------------------------------------------------- */

/* 2.1 log1p_f64 */
TV_NOINLINE int tv_vmath_log1p_fast_guard(double x0, double x1, double x2, double x3) {
    double src[16] = {
        x0, x1, x2, x3, x0, x1, x2, x3,
        x0, x1, x2, x3, x0, x1, x2, x3
    };
    size_t n_blocks =
#if defined(VMATH_ISA_AVX512)
        1u;
#elif defined(VMATH_ISA_AVX2)
        2u;
#elif defined(VMATH_ISA_NEON)
        4u;
#else
        1u;
#endif
    return vmath_log1p_fast_guard_2vl_f64(src, n_blocks);
}

#define DEF_VMATH_LOG1P_GEN_S1(NAME, ARR_OUT, LANE_IDX)                                    \
TV_NOINLINE double NAME(double x0, double x1, double x_tail, double tok) {                 \
    double src[9] = {x0, x1, x0, x1, x0, x1, x0, x1, x_tail};                              \
    double o_tok[9], o_f[9], o_k[9], o_cr[9], o_sc[9];                                     \
    vmath_log1p_gen_reduce_array_f64(src, tok, o_tok, o_f, o_k, o_cr, o_sc, 9u);           \
    return (ARR_OUT)[(LANE_IDX)];                                                          \
}

DEF_VMATH_LOG1P_GEN_S1(tv_vmath_log1p_gen_s1_tok_vmid, o_tok, 3)
DEF_VMATH_LOG1P_GEN_S1(tv_vmath_log1p_gen_s1_tok_tail, o_tok, 8)
DEF_VMATH_LOG1P_GEN_S1(tv_vmath_log1p_gen_s1_f_vmid,   o_f,   3)
DEF_VMATH_LOG1P_GEN_S1(tv_vmath_log1p_gen_s1_k_vmid,   o_k,   3)
DEF_VMATH_LOG1P_GEN_S1(tv_vmath_log1p_gen_s1_cr_vmid,  o_cr,  3)
DEF_VMATH_LOG1P_GEN_S1(tv_vmath_log1p_gen_s1_sc_vmid,  o_sc,  3)

#define DEF_VMATH_LOG1P_NN_S1(NAME, ARR_OUT, LANE_IDX)                                     \
TV_NOINLINE double NAME(double x0, double x1, double x_tail) {                             \
    double src[9] = {x0, x1, x0, x1, x0, x1, x0, x1, x_tail};                              \
    double o_f[9], o_k[9], o_cr[9], o_sc[9];                                               \
    vmath_log1p_nonneg_reduce_array_f64(src, o_f, o_k, o_cr, o_sc, 9u);                    \
    return (ARR_OUT)[(LANE_IDX)];                                                          \
}

DEF_VMATH_LOG1P_NN_S1(tv_vmath_log1p_nn_s1_f_vmid,  o_f,  3)
DEF_VMATH_LOG1P_NN_S1(tv_vmath_log1p_nn_s1_k_vmid,  o_k,  3)
DEF_VMATH_LOG1P_NN_S1(tv_vmath_log1p_nn_s1_cr_vmid, o_cr, 3)
DEF_VMATH_LOG1P_NN_S1(tv_vmath_log1p_nn_s1_sc_vmid, o_sc, 3)

TV_NOINLINE double tv_vmath_log1p_s2_vmid(
    double f0, double f1, double k0, double k1, double cr0, double cr1, double sc0, double sc1
) {
    double af[9], ak[9], acr[9], asc[9], dst[9];
    TV_UNROLL_FULL for (int i = 0; i < 9; i++) {
        af[i] = (i & 1) ? f1 : f0;
        ak[i] = (i & 1) ? k1 : k0;
        acr[i] = (i & 1) ? cr1 : cr0;
        asc[i] = (i & 1) ? sc1 : sc0;
    }
    vmath_log1p_poly_array_f64(af, ak, acr, asc, dst, 9u);
    return dst[3];
}

TV_NOINLINE double tv_vmath_log1p_s2_tail(
    double f0, double f_t, double k0, double k_t, double cr0, double cr_t, double sc0, double sc_t
) {
    double af[9], ak[9], acr[9], asc[9], dst[9];
    TV_UNROLL_FULL for (int i = 0; i < 8; i++) {
        af[i] = f0; ak[i] = k0; acr[i] = cr0; asc[i] = sc0;
    }
    af[8] = f_t; ak[8] = k_t; acr[8] = cr_t; asc[8] = sc_t;
    vmath_log1p_poly_array_f64(af, ak, acr, asc, dst, 9u);
    return dst[8];
}

/* 2.2 expm1_f64 (Stage 1 special masks & xc clamp [0 FP ALU ops] + Stage 2 degree-13 core & 2^k scale) */
TV_NOINLINE double tv_vmath_expm1_s1_tok_vmid(double x0, double x1, double tok) {
    double src[9] = {x0, x1, x0, x1, x0, x1, x0, x1, x0};
    double o_tok[9], o_xc[9];
    vmath_expm1_stage1_array_f64(src, tok, o_tok, o_xc, 9u);
    return o_tok[3];
}

TV_NOINLINE double tv_vmath_expm1_s1_xc_vmid(double x0, double x1, double tok) {
    double src[9] = {x0, x1, x0, x1, x0, x1, x0, x1, x0};
    double o_tok[9], o_xc[9];
    vmath_expm1_stage1_array_f64(src, tok, o_tok, o_xc, 9u);
    return o_xc[3];
}

TV_NOINLINE double tv_vmath_expm1_s1_tok_tail(double x0, double x_tail, double tok) {
    double src[9] = {x0, x0, x0, x0, x0, x0, x0, x0, x_tail};
    double o_tok[9], o_xc[9];
    vmath_expm1_stage1_array_f64(src, tok, o_tok, o_xc, 9u);
    return o_tok[8];
}

TV_NOINLINE double tv_vmath_expm1_s2_vmid(double xc0, double xc1) {
    double xc[9] = {xc0, xc1, xc0, xc1, xc0, xc1, xc0, xc1, xc0};
    double dst[9];
    vmath_expm1_core_array_f64(xc, dst, 9u);
    return dst[3];
}

TV_NOINLINE double tv_vmath_expm1_s2_tail(double xc0, double xc_tail) {
    double xc[9] = {xc0, xc0, xc0, xc0, xc0, xc0, xc0, xc0, xc_tail};
    double dst[9];
    vmath_expm1_core_array_f64(xc, dst, 9u);
    return dst[8];
}

/* 2.3 asinh_f64 (Stage 1 2*VL fast-normal dispatch + integer bit extraction [0 FP ALU ops], Stage 2a/2b) */
#define DEF_VMATH_ASINH_S1(NAME, NLEN, ARR_OUT, LANE_IDX)                                  \
TV_NOINLINE double NAME(double x0, double x1, double x_1vec, double ntok, double btok) {   \
    double src[(NLEN)], o_tok[(NLEN)], o_ax[(NLEN)], o_m[(NLEN)], o_kp[(NLEN)];            \
    TV_UNROLL_FULL for (int i = 0; i < (NLEN); i++) {                                      \
        src[i] = (i >= ((NLEN) - 9)) ? ((i & 1) ? x0 : x_1vec) : ((i & 1) ? x1 : x0);      \
    }                                                                                      \
    vmath_asinh_stage1_array_f64(                                                          \
        src, fabs(ntok), fabs(btok), o_tok, o_ax, o_m, o_kp, (size_t)(NLEN)                \
    );                                                                                     \
    return (ARR_OUT)[(LANE_IDX)];                                                          \
}

DEF_VMATH_ASINH_S1(tv_vmath_asinh_s1_tok_v0,   25, o_tok, 3)
DEF_VMATH_ASINH_S1(tv_vmath_asinh_s1_tok_v1,   25, o_tok, 9)
DEF_VMATH_ASINH_S1(tv_vmath_asinh_s1_tok_1vec, 25, o_tok, 19)
DEF_VMATH_ASINH_S1(tv_vmath_asinh_s1_n13_1vec, 13, o_tok, 9)
DEF_VMATH_ASINH_S1(tv_vmath_asinh_s1_ax_v0,    25, o_ax,  3)
DEF_VMATH_ASINH_S1(tv_vmath_asinh_s1_m_1vec,   25, o_m,   19)
DEF_VMATH_ASINH_S1(tv_vmath_asinh_s1_kp_1vec,  25, o_kp,  19)

TV_NOINLINE double tv_vmath_asinh_s2_norm_vmid(double ax0, double ax1) {
    double ax[9] = {ax0, ax1, ax0, ax1, ax0, ax1, ax0, ax1, ax0};
    double dst[9];
    vmath_asinh_norm_t_array_f64(ax, dst, 9u);
    return dst[3];
}

TV_NOINLINE double tv_vmath_asinh_s2_norm_tail(double ax0, double ax_tail) {
    double ax[9] = {ax0, ax0, ax0, ax0, ax0, ax0, ax0, ax0, ax_tail};
    double dst[9];
    vmath_asinh_norm_t_array_f64(ax, dst, 9u);
    return dst[8];
}

TV_NOINLINE uint64_t tv_vmath_asinh_s2_norm_zero(void) {
    double ax[8] = {0};
    double dst[8];
    vmath_asinh_norm_t_array_f64(ax, dst, 8u);
    return vmath_f64_to_u64(dst[3]);
}

TV_NOINLINE double tv_vmath_asinh_s2_tbig_vmid(double m0, double m1, double kp0, double kp1, double lv0, double lv1) {
    double am[9] = {m0, m1, m0, m1, m0, m1, m0, m1, m0};
    double akp[9] = {kp0, kp1, kp0, kp1, kp0, kp1, kp0, kp1, kp0};
    double alv[9] = {lv0, lv1, lv0, lv1, lv0, lv1, lv0, lv1, lv0};
    double tb[9], mag[9];
    vmath_asinh_big_sub_and_mag_array_f64(am, akp, alv, tb, mag, 9u);
    return tb[3];
}

TV_NOINLINE double tv_vmath_asinh_s2_big_vmid(double m0, double m1, double kp0, double kp1, double lv0, double lv1) {
    double am[9] = {m0, m1, m0, m1, m0, m1, m0, m1, m0};
    double akp[9] = {kp0, kp1, kp0, kp1, kp0, kp1, kp0, kp1, kp0};
    double alv[9] = {lv0, lv1, lv0, lv1, lv0, lv1, lv0, lv1, lv0};
    double tb[9], mag[9];
    vmath_asinh_big_sub_and_mag_array_f64(am, akp, alv, tb, mag, 9u);
    return mag[3];
}

/* 2.4 pow_f64 (special exponents end-to-end + Stage 1 [0 FP ALU ops] + Stage 2a ln_mul + Stage 2b exp_hl) */
TV_NOINLINE double tv_vmath_pow_a1_vmid(double x0, double x1) {
    double src[9] = {x0, x1, x0, x1, x0, x1, x0, x1, x0};
    double dst[9];
    vmath_pow_f64(src, dst, 1.0, 9u);
    return dst[3];
}

TV_NOINLINE double tv_vmath_pow_a2_vmid(double x0, double x1) {
    double src[9] = {x0, x1, x0, x1, x0, x1, x0, x1, x0};
    double dst[9];
    vmath_pow_f64(src, dst, 2.0, 9u);
    return dst[3];
}

TV_NOINLINE double tv_vmath_pow_ahalf_vmid(double x0, double x1) {
    double src[9] = {x0, x1, x0, x1, x0, x1, x0, x1, x0};
    double dst[9];
    vmath_pow_f64(src, dst, 0.5, 9u);
    return dst[3];
}

TV_NOINLINE double tv_vmath_pow_aqtr_vmid(double x0, double x1) {
    double src[9] = {x0, x1, x0, x1, x0, x1, x0, x1, x0};
    double dst[9];
    vmath_pow_f64(src, dst, 0.25, 9u);
    return dst[3];
}

#define DEF_VMATH_POW_S1(NAME, IS_INT, IS_ODD, ARR_OUT, LANE_IDX)                          \
TV_NOINLINE double NAME(double x0, double x1, double etok) {                               \
    double src[9] = {x0, x1, x0, x1, x0, x1, x0, x1, x1};                                  \
    double o_tok[9], o_xs[9];                                                              \
    vmath_pow_pos_a_stage1_array_f64(src, (IS_INT), (IS_ODD), fabs(etok), o_tok, o_xs, 9u);\
    return (ARR_OUT)[(LANE_IDX)];                                                          \
}

DEF_VMATH_POW_S1(tv_vmath_pow_s1_nonint_tok, 0, 0, o_tok, 3)
DEF_VMATH_POW_S1(tv_vmath_pow_s1_even_tok,   1, 0, o_tok, 3)
DEF_VMATH_POW_S1(tv_vmath_pow_s1_odd_tok,    1, 1, o_tok, 3)
DEF_VMATH_POW_S1(tv_vmath_pow_s1_nonint_xs,  0, 0, o_xs,  3)
DEF_VMATH_POW_S1(tv_vmath_pow_s1_odd_xs,     1, 1, o_xs,  3)

TV_NOINLINE double tv_vmath_pow_s2_phi_vmid(double xs0, double xs1, double a, double a_hi, double a_lo) {
    double xs[9] = {xs0, xs1, xs0, xs1, xs0, xs1, xs0, xs1, xs0};
    double phi[9], plo[9];
    vmath_pow_ln_mul_array_f64(xs, a, a_hi, a_lo, phi, plo, 9u);
    return phi[3];
}

TV_NOINLINE double tv_vmath_pow_s2_plo_vmid(double xs0, double xs1, double a, double a_hi, double a_lo) {
    double xs[9] = {xs0, xs1, xs0, xs1, xs0, xs1, xs0, xs1, xs0};
    double phi[9], plo[9];
    vmath_pow_ln_mul_array_f64(xs, a, a_hi, a_lo, phi, plo, 9u);
    return plo[3];
}

TV_NOINLINE double tv_vmath_exp_hl_s1_tok_vmid(
    double xs0, double xs1, double xh0, double xh1, double xl0, double xl1, double tok
) {
    double xsum[9] = {xs0, xs1, xs0, xs1, xs0, xs1, xs0, xs1, xs0};
    double xh[9] = {xh0, xh1, xh0, xh1, xh0, xh1, xh0, xh1, xh0};
    double xl[9] = {xl0, xl1, xl0, xl1, xl0, xl1, xl0, xl1, xl0};
    double o_tok[9], o_xhs[9], o_xls[9];
    vmath_exp_hl_classify_array_f64(xsum, xh, xl, tok, o_tok, o_xhs, o_xls, 9u);
    return o_tok[3];
}

TV_NOINLINE double tv_vmath_exp_hl_s1_xhs_vmid(
    double xs0, double xs1, double xh0, double xh1, double xl0, double xl1, double tok
) {
    double xsum[9] = {xs0, xs1, xs0, xs1, xs0, xs1, xs0, xs1, xs0};
    double xh[9] = {xh0, xh1, xh0, xh1, xh0, xh1, xh0, xh1, xh0};
    double xl[9] = {xl0, xl1, xl0, xl1, xl0, xl1, xl0, xl1, xl0};
    double o_tok[9], o_xhs[9], o_xls[9];
    vmath_exp_hl_classify_array_f64(xsum, xh, xl, tok, o_tok, o_xhs, o_xls, 9u);
    return o_xhs[3];
}

TV_NOINLINE double tv_vmath_exp_hl_s2_vmid(double xh0, double xh1, double xl0, double xl1) {
    double xh[9] = {xh0, xh1, xh0, xh1, xh0, xh1, xh0, xh1, xh0};
    double xl[9] = {xl0, xl1, xl0, xl1, xl0, xl1, xl0, xl1, xl0};
    double dst[9];
    vmath_exp_hl_core_array_f64(xh, xl, dst, 9u);
    return dst[3];
}

TV_NOINLINE double tv_vmath_exp_hl_s2_tail(double xh0, double xh_t, double xl0, double xl_t) {
    double xh[9] = {xh0, xh0, xh0, xh0, xh0, xh0, xh0, xh0, xh_t};
    double xl[9] = {xl0, xl0, xl0, xl0, xl0, xl0, xl0, xl0, xl_t};
    double dst[9];
    vmath_exp_hl_core_array_f64(xh, xl, dst, 9u);
    return dst[8];
}

/* 2.5 scale_log1p_u32_{f64,f32} SIMD pre-scale & post-scale/vt/store pipelines */
TV_NOINLINE double tv_vmath_sclog_pre_nos1_vmid(double a0, double a1, double scale2) {
    double xs[9] = {a0, a1, a0, a1, a0, a1, a0, a1, a0};
    double dst[9];
    vmath_scale_log1p_mul_pre_from_f64_array_f64(xs, dst, 9u, 0, 1.0, 1, scale2);
    return dst[3];
}

TV_NOINLINE double tv_vmath_sclog_pre_s1s2_vmid(double a0, double a1, double row_scale, double scale2) {
    double xs[9] = {a0, a1, a0, a1, a0, a1, a0, a1, a0};
    double dst[9];
    vmath_scale_log1p_mul_pre_from_f64_array_f64(xs, dst, 9u, 1, row_scale, 1, scale2);
    return dst[3];
}

TV_NOINLINE double tv_vmath_sclog_pre_u32_zero_vmid(uint32_t u0, double row_scale, double scale2) {
    uint32_t xs[9] = {u0, 0u, u0, 0u, u0, 0u, u0, 0u, u0};
    double dst[9];
    vmath_scale_log1p_mul_pre_array_f64(xs, dst, 9u, 1, row_scale, 1, scale2);
    return dst[3];
}

TV_NOINLINE double tv_vmath_sclog_pre_u32_max_vmid(uint32_t u0, double row_scale, double scale2) {
    uint32_t xs[9] = {u0, 0xFFFFFFFFu, u0, 0xFFFFFFFFu, u0, 0xFFFFFFFFu, u0, 0xFFFFFFFFu, u0};
    double dst[9];
    vmath_scale_log1p_mul_pre_array_f64(xs, dst, 9u, 1, row_scale, 1, scale2);
    return dst[3];
}

TV_NOINLINE double tv_vmath_sclog_post_f64_vt0_vmid(double y0, double y1, double log_mul, double r_mul) {
    double ly[9] = {y0, y1, y0, y1, y0, y1, y0, y1, y0};
    double dst[9];
    vmath_scale_log1p_mul_post_array_f64(ly, dst, 9u, 1, log_mul, 1, r_mul, 0);
    return dst[3];
}

TV_NOINLINE double tv_vmath_sclog_post_f64_vt1_vmid(double y0, double y1, double log_mul) {
    double ly[9] = {y0, y1, y0, y1, y0, y1, y0, y1, y0};
    double dst[9];
    vmath_scale_log1p_mul_post_array_f64(ly, dst, 9u, 1, log_mul, 0, 1.0, 1);
    return dst[3];
}

TV_NOINLINE float tv_vmath_sclog_post_f32_vt0_vmid(double y0, double y1, double log_mul, double r_mul) {
    double ly[9] = {y0, y1, y0, y1, y0, y1, y0, y1, y0};
    float dst[9];
    vmath_scale_log1p_mul_post_array_f32(ly, dst, 9u, 1, log_mul, 1, r_mul, 0);
    return dst[3];
}

TV_NOINLINE float tv_vmath_sclog_post_f32_vt1_vmid(double y0, double y1) {
    double ly[9] = {y0, y1, y0, y1, y0, y1, y0, y1, y0};
    float dst[9];
    vmath_scale_log1p_mul_post_array_f32(ly, dst, 9u, 0, 1.0, 0, 1.0, 1);
    return dst[3];
}

/* -------------------------------------------------------------------------
 * 3. Exact IEEE-754 Elementwise Operators (clip, gt, abs, sign, rounding, vt)
 * ------------------------------------------------------------------------- */

#define DEF_TV_VMATH_UNARY_F64(PREFIX, FN)                                                 \
TV_NOINLINE double PREFIX##_vmid(double x0, double x1) {                                   \
    double local_src[9] = {x0, x1, x0, x1, x0, x1, x0, x1, x0};                            \
    double local_dst[9];                                                                   \
    FN(local_src, local_dst, 9u);                                                          \
    return local_dst[3];                                                                   \
}                                                                                          \
TV_NOINLINE double PREFIX##_tail(double x0, double x_tail) {                               \
    double local_src[9] = {x0, x0, x0, x0, x0, x0, x0, x0, x_tail};                        \
    double local_dst[9];                                                                   \
    FN(local_src, local_dst, 9u);                                                          \
    return local_dst[8];                                                                   \
}

/* Catches SSCM_CANARY_BUG_3 (swapped _mm256_min_pd / _mm256_max_pd operand order on NaN in AVX2)! */
TV_NOINLINE double tv_vmath_clip_f64(
    double x0, double x1, double x2, double x3, double x4, double x5, double x6, double x7, double x8,
    double lo, double hi, uint32_t lane
) {
    if (lane >= 9u) return 0.0;
    double local_src[9] = {x0, x1, x2, x3, x4, x5, x6, x7, x8};
    double local_dst[9];
    vmath_clip_f64(local_src, local_dst, lo, hi, 9u);
    TV_SELECT9(local_dst, lane, 0.0)
}

TV_NOINLINE double tv_vmath_gt_f64_vmid(double x0, double x1, double thr) {
    double local_src[9] = {x0, x1, x0, x1, x0, x1, x0, x1, x0};
    double local_dst[9];
    vmath_gt_f64(local_src, local_dst, thr, 9u);
    return local_dst[3];
}

TV_NOINLINE double tv_vmath_gt_f64_tail(double x0, double x_tail, double thr) {
    double local_src[9] = {x0, x0, x0, x0, x0, x0, x0, x0, x_tail};
    double local_dst[9];
    vmath_gt_f64(local_src, local_dst, thr, 9u);
    return local_dst[8];
}

DEF_TV_VMATH_UNARY_F64(tv_vmath_abs_f64, vmath_abs_f64)
DEF_TV_VMATH_UNARY_F64(tv_vmath_sign_f64, vmath_sign_f64)
DEF_TV_VMATH_UNARY_F64(tv_vmath_floor_f64, vmath_floor_f64)
DEF_TV_VMATH_UNARY_F64(tv_vmath_ceil_f64, vmath_ceil_f64)
DEF_TV_VMATH_UNARY_F64(tv_vmath_rint_f64, vmath_rint_f64)
DEF_TV_VMATH_UNARY_F64(tv_vmath_trunc_f64, vmath_trunc_f64)

#define DEF_TV_VMATH_FINISH_VT(MODE)                                                       \
TV_NOINLINE double tv_vmath_finish_vt##MODE##_f64_vmid(double x0, double x1) {             \
    double local_dst[9] = {x0, x1, x0, x1, x0, x1, x0, x1, x0};                            \
    vmath_finish_vt_f64(local_dst, (MODE), 9u);                                            \
    return local_dst[3];                                                                   \
}                                                                                          \
TV_NOINLINE double tv_vmath_finish_vt##MODE##_f64_tail(double x0, double x_tail) {         \
    double local_dst[9] = {x0, x0, x0, x0, x0, x0, x0, x0, x_tail};                        \
    vmath_finish_vt_f64(local_dst, (MODE), 9u);                                            \
    return local_dst[8];                                                                   \
}

DEF_TV_VMATH_FINISH_VT(0)
DEF_TV_VMATH_FINISH_VT(1)
DEF_TV_VMATH_FINISH_VT(2)
DEF_TV_VMATH_FINISH_VT(3)
