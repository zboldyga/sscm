/* tv_pilot_units.c: Phase-5 Mandatory 3-Unit Alive2 Pilot Gate (VERIFICATION_PLAN.md §4.2).
 *
 * Units:
 *   1. tv_pilot_pdep64                  — Integer bit-permute primitive (Scalar C11 vs x86 BMI2 / ARM64 scalar).
 *   2. tv_pilot_bitmap_ids              — Vector loop + 2 KiB byte-LUT + tail bounds (max_m OOB safety;
 *      tv_pilot_bitmap_ids_fast64         catches SSCM_CANARY_BUG_4 on ARM64 NEON!).
 *   3. tv_pilot_log1p_*                 — Zero-gap compositional IEEE-754 vector transcendental kernel:
 *        - fast_guard: 16-lane vmath_any_m64 [+0.0, 2^52) predicate across AVX-512 (1x16), AVX2 (2x8), NEON (4x4)
 *        - gen_s1_*:   special-value masks (-0.0, +0.0, -1.0, < -1.0, +-Inf, NaN) & general range reduction
 *        - nonneg_s1_*: streamlined [+0.0, 2^52) range reduction (paired with CBMC+Bitwuzla nonneg==general proof)
 *        - s2_*:       f/(2+f) + degree-7 Estrin polynomial + compensated reconstruction (_vmid, _tail, +0.0).
 */

#define SSCM_VERIFY_SEQ 1
#define SSCM_VERIFY_VMATH_SEAMS 1
#include "src/sscm/_core/decode.h"
#include "src/sscm/_core/vmath.h"

#if defined(__clang__)
#define TV_NOINLINE __attribute__((noinline))
#define TV_UNROLL_FULL _Pragma("clang loop unroll(full)")
#else
#define TV_NOINLINE
#define TV_UNROLL_FULL
#endif

/* 1. Parallel bit deposit: full 64-bit symbolic (val, mask). */
TV_NOINLINE uint64_t tv_pilot_pdep64(uint64_t val, uint64_t mask) {
    return pdep64(val, mask);
}

/* 2a. Bitmap-64 ID extraction across U = 9 bits (2 bytes) and tail-bounded max_m (1 <= max_m <= 9).
 * Catches SSCM_CANARY_BUG_4 on ARM64 NEON!
 */
TV_NOINLINE uint64_t tv_pilot_bitmap_ids(
    uint64_t bm_word0,
    uint64_t bm_word1,
    uint32_t max_m,
    uint32_t lane
) {
    if (max_m == 0u || max_m > 9u || lane >= 9u) {
        return 0ULL;
    }
    uint8_t local_bm[16u + SSCM_PAD];
    memset(local_bm, 0, sizeof(local_bm));
    store_u64_le(local_bm, bm_word0);
    store_u64_le(local_bm + 8u, bm_word1);

    uint32_t *local_ids = (uint32_t *)__builtin_alloca((size_t)max_m * sizeof(uint32_t));
    uint32_t got = sscm_bitmap_ids(local_bm, 0u, 9u, max_m, local_ids);
    uint32_t elem = (lane < got) ? local_ids[lane] : 0u;
    return ((uint64_t)got << 32) | (uint64_t)elem;
}

/* 2b. Companion fast-path Bitmap-64 wrapper exercising the `m + 64 <= max_m` 8-byte unrolled SIMD loop. */
TV_NOINLINE uint64_t tv_pilot_bitmap_ids_fast64(
    uint64_t bm_word0,
    uint32_t lane
) {
    if (lane >= 9u) {
        return 0ULL;
    }
    uint8_t local_bm[16u + SSCM_PAD];
    memset(local_bm, 0, sizeof(local_bm));
    store_u64_le(local_bm, bm_word0);

    uint32_t local_ids[64];
    uint32_t got = sscm_bitmap_ids(local_bm, 0u, 9u, 64u, local_ids);
    uint32_t elem = (lane < got) ? local_ids[lane] : 0u;
    return ((uint64_t)got << 32) | (uint64_t)elem;
}

/* 3a. 16-lane fast-nonneg vmath_any_m64 guard (1x16 AVX-512, 2x8 AVX2, 4x4 NEON). */
TV_NOINLINE int tv_pilot_log1p_fast_guard(double x0, double x1, double x2, double x3) {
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

/* 3b. General Stage-1 special-value classification & range reduction over all 2^64 IEEE-754 doubles. */
#define DEF_PILOT_LOG1P_GEN_S1(NAME, ARR_OUT, LANE_IDX)                                    \
TV_NOINLINE double NAME(double x0, double x1, double x_tail, double tok) {                 \
    double src[9] = {x0, x1, x0, x1, x0, x1, x0, x1, x_tail};                              \
    double o_tok[9], o_f[9], o_k[9], o_cr[9], o_sc[9];                                     \
    vmath_log1p_gen_reduce_array_f64(src, tok, o_tok, o_f, o_k, o_cr, o_sc, 9u);           \
    return (ARR_OUT)[(LANE_IDX)];                                                          \
}

DEF_PILOT_LOG1P_GEN_S1(tv_pilot_log1p_gen_s1_tok_vmid, o_tok, 3)
DEF_PILOT_LOG1P_GEN_S1(tv_pilot_log1p_gen_s1_tok_tail, o_tok, 8)
DEF_PILOT_LOG1P_GEN_S1(tv_pilot_log1p_gen_s1_f_vmid,   o_f,   3)
DEF_PILOT_LOG1P_GEN_S1(tv_pilot_log1p_gen_s1_k_vmid,   o_k,   3)
DEF_PILOT_LOG1P_GEN_S1(tv_pilot_log1p_gen_s1_cr_vmid,  o_cr,  3)
DEF_PILOT_LOG1P_GEN_S1(tv_pilot_log1p_gen_s1_sc_vmid,  o_sc,  3)

/* 3c. Streamlined non-negative Stage-1 range reduction. */
#define DEF_PILOT_LOG1P_NN_S1(NAME, ARR_OUT, LANE_IDX)                                     \
TV_NOINLINE double NAME(double x0, double x1, double x_tail) {                             \
    double src[9] = {x0, x1, x0, x1, x0, x1, x0, x1, x_tail};                              \
    double o_f[9], o_k[9], o_cr[9], o_sc[9];                                               \
    vmath_log1p_nonneg_reduce_array_f64(src, o_f, o_k, o_cr, o_sc, 9u);                    \
    return (ARR_OUT)[(LANE_IDX)];                                                          \
}

DEF_PILOT_LOG1P_NN_S1(tv_pilot_log1p_nn_s1_f_vmid,  o_f,  3)
DEF_PILOT_LOG1P_NN_S1(tv_pilot_log1p_nn_s1_k_vmid,  o_k,  3)
DEF_PILOT_LOG1P_NN_S1(tv_pilot_log1p_nn_s1_cr_vmid, o_cr, 3)
DEF_PILOT_LOG1P_NN_S1(tv_pilot_log1p_nn_s1_sc_vmid, o_sc, 3)

/* 3d. Stage-2 rational Estrin polynomial & compensated reconstruction. */
TV_NOINLINE double tv_pilot_log1p_s2_vmid(
    double f0, double f1, double k0, double k1, double cr0, double cr1, double sc0, double sc1
) {
    double af[9], ak[9], acr[9], asc[9], dst[9];
    TV_UNROLL_FULL for (int i = 0; i < 9; i++) {
        af[i]  = (i & 1) ? f1  : f0;
        ak[i]  = (i & 1) ? k1  : k0;
        acr[i] = (i & 1) ? cr1 : cr0;
        asc[i] = (i & 1) ? sc1 : sc0;
    }
    vmath_log1p_poly_array_f64(af, ak, acr, asc, dst, 9u);
    return dst[3];
}

TV_NOINLINE double tv_pilot_log1p_s2_tail(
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

TV_NOINLINE uint64_t tv_pilot_log1p_s2_zero(void) {
    double af[8] = {0}, ak[8] = {0}, acr[8] = {0};
    double asc[8] = {1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0};
    double dst[8];
    vmath_log1p_poly_array_f64(af, ak, acr, asc, dst, 8u);
    return vmath_f64_to_u64(dst[3]);
}
