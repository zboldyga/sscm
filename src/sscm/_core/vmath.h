/* vmath.h: Standalone C11 branchless SIMD vector math engine (`f64` & `f32`).
   Zero external or project-specific dependencies (standard C11 + platform SIMD intrinsics only).

   Design invariants:
   - Compiled per translation unit (`AVX-512`, `AVX2`, `ARM64 NEON`, or portable C11 scalar) under
     `-ffp-contract=off` / `/fp:precise` so vector and scalar lanes execute the exact same sequence
     of IEEE-754 operations (`0 ULP` cross-ISA determinism on normal inputs, `< 1 ULP` accuracy vs
     correctly-rounded infinite precision across `log1p`, `expm1`, `asinh`, `pow`, `sqrt`).
   - Branchless per-lane range reduction and special-value masking (`0`, `-0`, `-1`, `< -1`, `+-Inf`, `NaN`). */
#ifndef VMATH_H
#define VMATH_H

#include <math.h>
#include <stddef.h>
#include <stdint.h>
#include <string.h>

#if defined(_MSC_VER) && !defined(__clang__)
#define VMATH_INLINE static __forceinline
#else
#define VMATH_INLINE static inline __attribute__((always_inline))
#endif
#define VMATH_RESTRICT __restrict

#ifdef SSCM_FORCE_SCALAR
#ifndef VMATH_FORCE_SCALAR
#define VMATH_FORCE_SCALAR 1
#endif
#endif

/* Select widest available SIMD backend unless `VMATH_FORCE_SCALAR` is defined. */
#if defined(VMATH_FORCE_SCALAR)
#define VMATH_ISA_SCALAR 1
#elif defined(__AVX512F__) && defined(__AVX512DQ__) && defined(__AVX512VL__)
#include <immintrin.h>
#define VMATH_ISA_AVX512 1
#elif defined(__AVX2__)
#include <immintrin.h>
#define VMATH_ISA_AVX2 1
#elif defined(__aarch64__) || defined(_M_ARM64)
#include <arm_neon.h>
#define VMATH_ISA_NEON 1
#else
#define VMATH_ISA_SCALAR 1
#endif

/* =========================================================================
   1. Scalar Bitcast & Exact IEEE-754 Reference Kernels (also used for tails)
   ========================================================================= */

VMATH_INLINE uint64_t vmath_f64_to_u64(double x) {
#ifdef __CPROVER__
    union { double d; uint64_t u; } conv;
    conv.d = x;
    return conv.u;
#else
    uint64_t u;
    memcpy(&u, &x, sizeof(u));
    return u;
#endif
}

VMATH_INLINE double vmath_u64_to_f64(uint64_t u) {
#ifdef __CPROVER__
    union { uint64_t u; double d; } conv;
    conv.u = u;
    return conv.d;
#else
    double x;
    memcpy(&x, &u, sizeof(x));
    return x;
#endif
}

VMATH_INLINE uint32_t vmath_f32_to_u32(float x) {
#ifdef __CPROVER__
    union { float f; uint32_t u; } conv;
    conv.f = x;
    return conv.u;
#else
    uint32_t u;
    memcpy(&u, &x, sizeof(u));
    return u;
#endif
}

VMATH_INLINE float vmath_u32_to_f32(uint32_t u) {
#ifdef __CPROVER__
    union { uint32_t u; float f; } conv;
    conv.u = u;
    return conv.f;
#else
    float x;
    memcpy(&x, &u, sizeof(x));
    return x;
#endif
}

/* Scalar `log1p` Stage-1 range reduction & special-value classification (0 `fmul`/`fdiv`/`sqrt`). */
VMATH_INLINE void vmath_scalar_log1p_reduce_f64(
    double z, int *is_spec, double *spec_val,
    double *f_out, double *k_out, double *c_raw_m_out, double *sc_scale_out
) {
    const double MAGIC = 6755399441055744.0; /* 3 * 2^51 = 0x4338000000000000 */
    const uint64_t MAGIC_U = 0x4338000000000000ULL;

    int m_invalid = !(z >= -1.0);
    int m_eq_neg1 = (z == -1.0);
    int m_eq_inf = (z == INFINITY);
    int m_eq_zero = (z == 0.0);
    int m_nonfin = m_invalid || m_eq_neg1 || m_eq_inf;
    int m_spec = m_nonfin || m_eq_zero;

    double zs = m_nonfin ? 0.0 : z;
    double az = fabs(zs);
    int huge = (az >= 9007199254740992.0); /* 2^53 */
    double u_sum = 1.0 + zs;
    double u = huge ? az : u_sum;
    double c_hi_z = (1.0 - u_sum) + zs;
    double c_lo_z = zs - (u_sum - 1.0);
    double c_z = (zs >= 1.0) ? c_hi_z : c_lo_z;
    double c_raw = huge ? 0.0 : c_z;

    uint64_t bits = vmath_f64_to_u64(u);
    uint64_t adj = bits + 0x00095f6200000000ULL;
    uint64_t exp_adj = (adj >> 52) & 0x7FFULL;
    uint64_t exp_bits = (bits >> 52) & 0x7FFULL;
    uint64_t k_u = exp_adj - 0x3FFULL;
    uint64_t step = exp_adj - exp_bits;

    int k_zero_small = (k_u == 0ULL) && (az < 1.0);
    uint64_t m_bits = (bits & 0x000FFFFFFFFFFFFFULL) | ((0x3FFULL - step) << 52);
    double f_m1 = vmath_u64_to_f64(m_bits) - 1.0;
    double k_val = vmath_u64_to_f64(k_u + MAGIC_U) - MAGIC;
    double f = k_zero_small ? zs : f_m1;
    double k = k_zero_small ? 0.0 : k_val;

    int64_t sc_e = (int64_t)0x3FF - (int64_t)k_u;
    uint64_t sc_clamped = (sc_e < 1) ? 1ULL : ((sc_e > 0x7FE) ? 0x7FEULL : (uint64_t)sc_e);
    double sc_val = vmath_u64_to_f64(sc_clamped << 52);
    int m_c_zero = m_spec || k_zero_small || huge;

    double sv = z;
    if (m_eq_inf) sv = INFINITY;
    if (m_eq_neg1) sv = -INFINITY;
    if (m_invalid) sv = NAN;

    *is_spec = m_spec;
    *spec_val = sv;
    *f_out = m_spec ? 0.0 : f;
    *k_out = m_spec ? 0.0 : k;
    *c_raw_m_out = m_c_zero ? 0.0 : c_raw;
    *sc_scale_out = m_c_zero ? 1.0 : sc_val;
}

/* Scalar fast-nonneg `log1p` Stage-1 range reduction for `+0.0 <= z < 2^52` (`u64(z) <= 0x432FFFFFFFFFFFFF`). */
VMATH_INLINE void vmath_scalar_log1p_nonneg_reduce_f64(
    double z, double *f_out, double *k_out, double *c_raw_m_out, double *sc_scale_out
) {
    const double MAGIC = 6755399441055744.0;
    const uint64_t MAGIC_U = 0x4338000000000000ULL;

    double u = 1.0 + z;
    uint64_t bits = vmath_f64_to_u64(u);
    uint64_t adj = bits + 0x00095f6200000000ULL;
    uint64_t exp_adj = adj >> 52;
    uint64_t exp_bits = bits >> 52;
    uint64_t k_u = exp_adj - 0x3FFULL;
    uint64_t step = exp_adj - exp_bits;

    int m_kzero = (k_u == 0ULL);
    uint64_t m_bits = (bits & 0x000FFFFFFFFFFFFFULL) | ((0x3FFULL - step) << 52);
    double f_m1 = vmath_u64_to_f64(m_bits) - 1.0;
    *f_out = m_kzero ? z : f_m1;
    *k_out = vmath_u64_to_f64(k_u + MAGIC_U) - MAGIC;

    double c_hi_z = (1.0 - u) + z;
    double c_lo_z = z - (u - 1.0);
    double c_raw = (z >= 1.0) ? c_hi_z : c_lo_z;
    *c_raw_m_out = m_kzero ? 0.0 : c_raw;
    *sc_scale_out = vmath_u64_to_f64((0x3FFULL - k_u) << 52);
}

/* Scalar `log1p` Stage-2 rational Estrin core & compensated reconstruction. */
VMATH_INLINE double vmath_scalar_log1p_poly_f64(double f, double k, double c_raw_m, double sc_scale) {
    const double LN2_HI = 6.93147180369123816490e-01; /* 0x3fe62e42fee00000 */
    const double LN2_LO = 1.90821492927058770002e-10; /* 0x3dea39ef35793c76 */
    const double Lg1 = 6.666666666666735130e-01;
    const double Lg2 = 3.999999999940941908e-01;
    const double Lg3 = 2.857142874366239149e-01;
    const double Lg4 = 2.222219843214978396e-01;
    const double Lg5 = 1.818357216161805012e-01;
    const double Lg6 = 1.531383769920937332e-01;
    const double Lg7 = 1.479819860511658591e-01;

    double c = c_raw_m * sc_scale;
    double s = f / (2.0 + f);
    double w = s * s;
    double w2 = w * w;
    double t1 = w * (Lg1 + w2 * (Lg3 + w2 * (Lg5 + w2 * Lg7)));
    double t2 = w2 * (Lg2 + w2 * (Lg4 + w2 * Lg6));
    double R = t2 + t1;
    double hfsq = 0.5 * (f * f);

    double t = k * LN2_HI;
    double hi = t + f;
    double lo = (f - (hi - t)) + (k * LN2_LO + c) - (hfsq - s * (hfsq + R));
    return hi + lo;
}

/* Scalar branchless-equivalent `log1p(z)` (`< 0.65 ULP` over `(-1, +inf)`). */
VMATH_INLINE double vmath_scalar_log1p_f64(double z) {
#if defined(__CPROVER__) && defined(SSCM_VERIFY_ELEM_UF)
    return cbmc_uf_log1p_f64(z);
#endif
    int is_spec;
    double spec_val, f, k, c_raw_m, sc_scale;
    vmath_scalar_log1p_reduce_f64(z, &is_spec, &spec_val, &f, &k, &c_raw_m, &sc_scale);
    if (is_spec) return spec_val;
    return vmath_scalar_log1p_poly_f64(f, k, c_raw_m, sc_scale);
}

/* Scalar `log1p(z)` in binary32 (`< 0.6 ULP`). */
VMATH_INLINE float vmath_scalar_log1p_f32(float z) {
    const float LN2_HI = 6.9314575195e-01f; /* 0x3f317200 */
    const float LN2_LO = 1.4286067653e-06f; /* 0x35bfbe8e */
    const float Lg1 = 6.6666668653e-01f;
    const float Lg2 = 4.0000072122e-01f;
    const float Lg3 = 2.8568264842e-01f;
    const float Lg4 = 2.3264935613e-01f;

    if (!(z >= -1.0f)) return NAN;
    if (z == -1.0f) return -INFINITY;
    if (z == INFINITY) return INFINITY;

    float az = fabsf(z);
    int huge = (az >= 16777216.0f); /* 2^24 */
    float u = huge ? az : (1.0f + z);
    float c_raw = huge ? 0.0f : ((z >= 1.0f) ? ((1.0f - u) + z) : (z - (u - 1.0f)));

    uint32_t bits = vmath_f32_to_u32(u);
    uint32_t adj = bits + 0x004AFB0Du;
    uint32_t exp_adj = (adj >> 23) & 0xFFu;
    uint32_t exp_bits = (bits >> 23) & 0xFFu;
    int32_t k_i = (int32_t)exp_adj - 0x7F;
    uint32_t step = exp_adj - exp_bits;

    int k_zero_small = (k_i == 0) && (az < 1.0f);
    uint32_t m_bits = (bits & 0x007FFFFFu) | ((0x7Fu - step) << 23);
    float m = vmath_u32_to_f32(m_bits);
    float f = k_zero_small ? z : (m - 1.0f);
    float k = k_zero_small ? 0.0f : (float)k_i;

    int32_t sc_e = 0x7F - k_i;
    uint32_t sc_clamped = (sc_e < 1) ? 1u : ((sc_e > 0xFE) ? 0xFEu : (uint32_t)sc_e);
    float c = (k_zero_small || huge) ? 0.0f : (c_raw * vmath_u32_to_f32(sc_clamped << 23));

    float s = f / (2.0f + f);
    float w = s * s;
    float w2 = w * w;
    float R = w * (Lg1 + w2 * Lg3) + w2 * (Lg2 + w2 * Lg4);
    float hfsq = 0.5f * (f * f);

    float t = k * LN2_HI;
    float hi = t + f;
    float lo = (f - (hi - t)) + (k * LN2_LO + c) - (hfsq - s * (hfsq + R));
    float res = hi + lo;
    return (z == 0.0f) ? z : res;
}

/* Scalar `expm1` Stage-2 branchless polynomial & 2^k reconstruction on clamped `xc`. */
VMATH_INLINE double vmath_scalar_expm1_core_f64(double xc) {
    const double INV_LN2 = 1.44269504088896338700e+00;
    const double LN2_HI = 6.93147180559890330187e-01; /* 0x3fe62e42fefa3800 (11 zero low bits) */
    const double LN2_LO = 5.49792301870837557286e-14;
    const double MAGIC = 6755399441055744.0;
    const uint64_t MAGIC_U = 0x4338000000000000ULL;

    double t_rnd = xc * INV_LN2 + MAGIC;
    int64_t k = (int64_t)(vmath_f64_to_u64(t_rnd) - MAGIC_U);
    double kf = t_rnd - MAGIC;

    double r_hi = xc - kf * LN2_HI;
    double r_lo = kf * LN2_LO;
    double r = r_hi - r_lo;

    const double c3 = 1.66666666666666657415e-01;
    const double c4 = 4.16666666666666643538e-02;
    const double c5 = 8.33333333333333217685e-03;
    const double c6 = 1.38888888888888729934e-03;
    const double c7 = 1.98412698412696489460e-04;
    const double c8 = 2.48015873015870961500e-05;
    const double c9 = 2.75573192239364018842e-06;
    const double c10 = 2.75573192239998916738e-07;
    const double c11 = 2.50521083781017295729e-08;
    const double c12 = 2.08767569816541259168e-09;
    const double c13 = 1.60590438368216133462e-10;

    double r2 = r * r;
    double r4 = r2 * r2;
    double p = ((c3 + r * c4) + r2 * (c5 + r * c6)) +
               (r4 * ((c7 + r * c8) + r2 * (c9 + r * c10)) +
                (r4 * r4) * ((c11 + r * c12) + r2 * c13));
    double q = 0.5 * r2 + (r2 * r) * p - r_lo;
    double er_m1 = r_hi + q;

    uint64_t twomk_u = (k > 54) ? 0ULL : ((0x3FFULL - (uint64_t)k) << 52);
    double base = 1.0 - vmath_u64_to_f64(twomk_u);
    double y_pos = (base + r_hi) + q;
    double y_neg = base + er_m1;
    double y_nz = (k < 0) ? y_neg : y_pos;
    double y = (k == 0) ? er_m1 : y_nz;

    int64_t k1 = (k > 512) ? 512 : k;
    int64_t k2 = (int64_t)((uint64_t)k - (uint64_t)k1);
    double s1 = vmath_u64_to_f64((0x3FFULL + (uint64_t)k1) << 52);
    double s2 = vmath_u64_to_f64((0x3FFULL + (uint64_t)k2) << 52);
    return (y * s1) * s2;
}

/* Scalar `expm1(x)` in binary64 (`< 0.85 ULP`). */
VMATH_INLINE double vmath_scalar_expm1_f64(double x) {
#if defined(__CPROVER__) && defined(SSCM_VERIFY_ELEM_UF)
    return cbmc_uf_expm1_f64(x);
#endif
    if (isnan(x)) return x;
    if (x > 709.78271289338397) return INFINITY;
    if (x <= -37.42994775023705) return -1.0;
    if (x == 0.0) return x;
    double xc = (x < -38.0) ? -38.0 : ((x > 709.78271289338397) ? 709.78271289338397 : x);
    return vmath_scalar_expm1_core_f64(xc);
}

/* Scalar `expm1(x)` in binary32 (`< 0.65 ULP`). */
VMATH_INLINE float vmath_scalar_expm1_f32(float x) {
    const float INV_LN2 = 1.4426950216e+00f;
    const float LN2_HI = 6.9314575195e-01f; /* 0x3f317200 */
    const float LN2_LO = 1.4286067653e-06f;
    const float MAGIC = 12582912.0f;        /* 3 * 2^22 = 0x4b400000 */
    const uint32_t MAGIC_U = 0x4b400000u;

    if (isnan(x)) return x;
    if (x > 88.72283935546875f) return INFINITY;
    if (x <= -17.328679962158203f) return -1.0f;

    float xc = (x < -18.0f) ? -18.0f : ((x > 88.72283935546875f) ? 88.72283935546875f : x);
    float t_rnd = xc * INV_LN2 + MAGIC;
    int32_t k = (int32_t)(vmath_f32_to_u32(t_rnd) - MAGIC_U);
    float kf = t_rnd - MAGIC;

    float r_hi = xc - kf * LN2_HI;
    float r_lo = kf * LN2_LO;
    float r = r_hi - r_lo;

    const float c3 = 1.6666667163e-01f;
    const float c4 = 4.1666667908e-02f;
    const float c5 = 8.3333337680e-03f;
    const float c6 = 1.3888889225e-03f;
    const float c7 = 1.9841270114e-04f;

    float r2 = r * r;
    float r4 = r2 * r2;
    float p = (c3 + r * c4) + r2 * (c5 + r * c6) + r4 * c7;
    float q = 0.5f * r2 + (r2 * r) * p - r_lo;
    float er_m1 = r_hi + q;

    int32_t k_neg = (k > 25) ? 25 : k;
    float twomk = (k > 25) ? 0.0f : vmath_u32_to_f32((uint32_t)(0x7F - k_neg) << 23);
    float base = 1.0f - twomk;
    float y = (k == 0) ? er_m1 : ((k < 0) ? (base + er_m1) : ((base + r_hi) + q));

    int32_t k1 = (k > 64) ? 64 : k;
    int32_t k2 = k - k1;
    float s1 = vmath_u32_to_f32((uint32_t)(0x7F + k1) << 23);
    float s2 = vmath_u32_to_f32((uint32_t)(0x7F + k2) << 23);
    float res = (y * s1) * s2;
    return (x == 0.0f) ? x : res;
}

/* Scalar `asinh` Stage-2a normal-domain `log1p` argument `ax + ax^2 / (1 + sqrt(1 + ax^2))`. */
VMATH_INLINE double vmath_scalar_asinh_norm_t_f64(double ax) {
    double ax2 = ax * ax;
    return ax + ax2 / (1.0 + sqrt(1.0 + ax2));
}

/* Scalar `asinh` Stage-2b large-domain reconstruction `(kp1 * LN2_HI + (log_val + kp1 * LN2_LO))`. */
VMATH_INLINE double vmath_scalar_asinh_big_mag_f64(double kp1, double log_val) {
    const double LN2_HI = 6.93147180369123816490e-01;
    const double LN2_LO = 1.90821492927058770002e-10;
    return kp1 * LN2_HI + (log_val + kp1 * LN2_LO);
}

/* Scalar `asinh(x)` in binary64 (`< 0.9 ULP`). */
VMATH_INLINE double vmath_scalar_asinh_f64(double x) {
#if defined(__CPROVER__) && defined(SSCM_VERIFY_ELEM_UF)
    return cbmc_uf_asinh_f64(x);
#endif
    if (isnan(x) || isinf(x) || x == 0.0) return x;
    uint64_t sign_bit = vmath_f64_to_u64(x) & 0x8000000000000000ULL;
    double ax = fabs(x);
    double mag;
    if (ax >= 268435456.0) { /* 2^28: 1/(4*x^2) < 2^-58 */
        const double MAGIC = 6755399441055744.0;
        const uint64_t MAGIC_U = 0x4338000000000000ULL;
        uint64_t bits = vmath_f64_to_u64(ax);
        uint64_t adj = bits + 0x00095f6200000000ULL;
        uint64_t exp_adj = (adj >> 52) & 0x7FFULL;
        uint64_t exp_bits = (bits >> 52) & 0x7FFULL;
        uint64_t step = exp_adj - exp_bits;
        double m = vmath_u64_to_f64((bits & 0x000FFFFFFFFFFFFFULL) | ((0x3FFULL - step) << 52));
        uint64_t kp1_u = (exp_adj - 0x3FFULL) + 1ULL;
        double kp1 = vmath_u64_to_f64(kp1_u + MAGIC_U) - MAGIC;
        mag = vmath_scalar_asinh_big_mag_f64(kp1, vmath_scalar_log1p_f64(m - 1.0));
    } else {
        double t = vmath_scalar_asinh_norm_t_f64(ax);
        mag = vmath_scalar_log1p_f64(t);
    }
    return vmath_u64_to_f64(vmath_f64_to_u64(mag) | sign_bit);
}

/* Scalar `asinh(x)` in binary32 (`< 0.9 ULP`). */
VMATH_INLINE float vmath_scalar_asinh_f32(float x) {
    if (isnan(x) || isinf(x) || x == 0.0f) return x;
    uint32_t sign_bit = vmath_f32_to_u32(x) & 0x80000000u;
    float ax = fabsf(x);
    float mag;
    if (ax >= 16384.0f) { /* 2^14: 1/(4*x^2) < 2^-30 */
        const float LN2_HI = 6.9314575195e-01f;
        const float LN2_LO = 1.4286067653e-06f;
        uint32_t bits = vmath_f32_to_u32(ax);
        uint32_t adj = bits + 0x004AFB0Du;
        int32_t exp_adj = (int32_t)((adj >> 23) & 0xFFu);
        int32_t exp_bits = (int32_t)((bits >> 23) & 0xFFu);
        uint32_t step = (uint32_t)(exp_adj - exp_bits);
        float m = vmath_u32_to_f32((bits & 0x007FFFFFu) | ((0x7Fu - step) << 23));
        float kp1 = (float)(exp_adj - 0x7F + 1);
        mag = kp1 * LN2_HI + (vmath_scalar_log1p_f32(m - 1.0f) + kp1 * LN2_LO);
    } else {
        float ax2 = ax * ax;
        float t = ax + ax2 / (1.0f + sqrtf(1.0f + ax2));
        mag = vmath_scalar_log1p_f32(t);
    }
    return vmath_u32_to_f32(vmath_f32_to_u32(mag) | sign_bit);
}

/* Split double into 26-bit high + 27-bit low Veltkamp pair (`a == a_hi + a_lo` exact). */
VMATH_INLINE void vmath_split26_f64(double a, double *a_hi, double *a_lo) {
    double c = a * 134217729.0; /* 2^27 + 1 */
    double hi = c - (c - a);
    *a_hi = hi;
    *a_lo = a - hi;
}

/* Scalar `exp_hl` Stage-2 branchless polynomial & 3-factor subnormal-safe reconstruction. */
VMATH_INLINE double vmath_scalar_exp_hl_core_f64(double xh_s, double xl_s) {
    const double INV_LN2 = 1.44269504088896338700e+00;
    const double LN2_HI = 6.93147180559890330187e-01; /* 0x3fe62e42fefa3800 */
    const double LN2_LO = 5.49792301870837557286e-14;
    const double MAGIC = 6755399441055744.0;
    const uint64_t MAGIC_U = 0x4338000000000000ULL;

    double xs = xh_s + xl_s;
    double t_rnd = xs * INV_LN2 + MAGIC;
    int64_t k = (int64_t)(vmath_f64_to_u64(t_rnd) - MAGIC_U);
    double kf = t_rnd - MAGIC;

    double r_hi = xh_s - kf * LN2_HI;
    double r_lo = xl_s - kf * LN2_LO;
    double r = r_hi + r_lo;

    const double c3 = 1.66666666666666657415e-01;
    const double c4 = 4.16666666666666643538e-02;
    const double c5 = 8.33333333333333217685e-03;
    const double c6 = 1.38888888888888729934e-03;
    const double c7 = 1.98412698412696489460e-04;
    const double c8 = 2.48015873015870961500e-05;
    const double c9 = 2.75573192239364018842e-06;
    const double c10 = 2.75573192239998916738e-07;
    const double c11 = 2.50521083781017295729e-08;
    const double c12 = 2.08767569816541259168e-09;
    const double c13 = 1.60590438368216133462e-10;

    double r2 = r * r;
    double r4 = r2 * r2;
    double p = ((c3 + r * c4) + r2 * (c5 + r * c6)) +
               (r4 * ((c7 + r * c8) + r2 * (c9 + r * c10)) +
                (r4 * r4) * ((c11 + r * c12) + r2 * c13));
    double y = 1.0 + (r_hi + (0.5 * r2 + (r2 * r) * p + r_lo));

    /* Split `k = k1 + k2 + k3` with each `k_i in [-512, 512]` so subnormal outputs down to `2^-1074` work cleanly!
       Use wrapping 64-bit unsigned differences/offsets so extreme/NaN bit patterns never trigger signed int64 UB. */
    int64_t k1 = (k > 512) ? 512 : ((k < -512) ? -512 : k);
    int64_t rem = (int64_t)((uint64_t)k - (uint64_t)k1);
    int64_t k2 = (rem > 512) ? 512 : ((rem < -512) ? -512 : rem);
    int64_t k3 = (int64_t)((uint64_t)rem - (uint64_t)k2);
    double s1 = vmath_u64_to_f64((0x3FFULL + (uint64_t)k1) << 52);
    double s2 = vmath_u64_to_f64((0x3FFULL + (uint64_t)k2) << 52);
    double s3 = vmath_u64_to_f64((0x3FFULL + (uint64_t)k3) << 52);
    return ((y * s1) * s2) * s3;
}

/* Scalar extended-precision `exp(hi + lo)` (`|lo| <= 1e-6`, `< 0.65 ULP`) for `< 1 ULP` `pow(x, a)`. */
VMATH_INLINE double vmath_scalar_exp_hl_f64(double x_hi, double x_lo) {
    double x = x_hi + x_lo;
    if (isnan(x)) return x;
    if (x > 709.78271289338397) return INFINITY;
    if (x < -745.13321910194122) return 0.0;
    return vmath_scalar_exp_hl_core_f64(x_hi, x_lo);
}

/* Scalar `pow` Stage-2a branchless extended-precision `a * ln(xs) = p_hi + p_lo` for finite `xs > 0`.
   Uses ~75-bit Veltkamp-compensated `ln(1 + f) = 2 * sum_{j>=0} s^{2j+1}/(2j+1)` + 94-bit `k * ln(2)` so
   `pow(x, a)` stays `< 1.0 ULP` across all `|a * log2(x)| <= 64` and `< 1.2 ULP` across the entire float64 range. */
VMATH_INLINE void vmath_scalar_pow_ln_mul_f64(
    double xs, double a, double a_hi, double a_lo, double *p_hi_out, double *p_lo_out
) {
    const double MAGIC = 6755399441055744.0;
    const uint64_t MAGIC_U = 0x4338000000000000ULL;
    const double LN2_HI = 6.93147180559662956512e-01; /* 0x3fe62e42fefa3000 (41 sig bits: k * LN2_HI exact) */
    const double LN2_LO = 2.82352905630315771226e-13; /* ln(2) - LN2_HI */
    const double C3_HI  = 6.66666671633720397949e-01; /* 0x3fe5555558000000 (26-bit Veltkamp hi of 2/3) */
    const double C3_LO  = -4.96705373128255180761e-09;
    const double C3     = 6.66666666666666629659e-01;
    const double C5     = 4.00000000000000022204e-01;
    const double C7     = 2.85714285714285698425e-01;
    const double C9     = 2.22222222222222209886e-01;
    const double C11    = 1.81818181818181823228e-01;
    const double C13    = 1.53846153846153854694e-01;
    const double C15    = 1.33333333333333331483e-01;
    const double C17    = 1.17647058823529410132e-01;
    const double C19    = 1.05263157894736836262e-01;
    const double C21    = 9.52380952380952328085e-02;
    const double C23    = 8.69565217391304323691e-02;

    int sub = (xs < 2.2250738585072014e-308);
    double xs_scaled = xs * 18014398509481984.0; /* 2^54 */
    double xn = sub ? xs_scaled : xs;
    uint64_t bits = vmath_f64_to_u64(xn);
    uint64_t adj = bits + 0x00095f6200000000ULL;
    uint64_t exp_adj = (adj >> 52) & 0x7FFULL;
    uint64_t exp_bits = (bits >> 52) & 0x7FFULL;
    uint64_t step = exp_adj - exp_bits;
    uint64_t k_u = (exp_adj - 0x3FFULL) - (sub ? 54ULL : 0ULL);
    double k = vmath_u64_to_f64(k_u + MAGIC_U) - MAGIC;
    double m = vmath_u64_to_f64((bits & 0x000FFFFFFFFFFFFFULL) | ((0x3FFULL - step) << 52));
    double f = m - 1.0;

    double d_hi = f + 2.0;
    double d_lo = f - (d_hi - 2.0);
    double s = f / d_hi;
    double s_hi, s_lo, dh_hi, dh_lo;
    vmath_split26_f64(s, &s_hi, &s_lo);
    vmath_split26_f64(d_hi, &dh_hi, &dh_lo);
    double rem = ((f - s_hi * dh_hi) - s_hi * dh_lo) - (s_lo * d_hi + s * d_lo);
    double s_err = rem * ((1.0 - s) * 0.5);
    double s_corr = s_lo + s_err;

    double w = s * s;
    double w_hi = s_hi * s_hi;
    double w_lo = s_lo * (s + s_hi) + (s * 2.0) * s_err;
    double wh_hi, wh_lo;
    vmath_split26_f64(w_hi, &wh_hi, &wh_lo);
    double sw_hi = s_hi * wh_hi;
    double sw_lo = s_hi * (wh_lo + w_lo) + s_corr * (w_hi + w_lo);
    double swh_hi, swh_lo;
    vmath_split26_f64(sw_hi, &swh_hi, &swh_lo);
    double t3_hi = swh_hi * C3_HI;
    double t3_lo = (swh_lo + sw_lo) * C3 + swh_hi * C3_LO;

    double w2 = w * w;
    double w4 = w2 * w2;
    double p5_8   = (C5 + w * C7) + w2 * (C9 + w * C11);
    double p9_12  = (C13 + w * C15) + w2 * (C17 + w * C19);
    double p13_14 = C21 + w * C23;
    double p_tail = s * (w2 * (p5_8 + w4 * (p9_12 + w4 * p13_14)));

    double two_s_hi = s_hi * 2.0;
    double two_s_lo = s_corr * 2.0;
    double u_hi = two_s_hi + t3_hi;
    double u_lo = t3_hi - (u_hi - two_s_hi);
    double t = k * LN2_HI;
    double sum_hi = t + u_hi;
    double sum_lo = (u_hi - (sum_hi - t)) + (((k * LN2_LO + p_tail) + (t3_lo + two_s_lo)) + u_lo);
    double ln_full = sum_hi + sum_lo;
    double ln_rem = (sum_hi - ln_full) + sum_lo;

    double l_hi, l_lo;
    vmath_split26_f64(ln_full, &l_hi, &l_lo);
    l_lo += ln_rem;

    *p_hi_out = a_hi * l_hi;
    *p_lo_out = a_lo * l_hi + a * l_lo;
}

/* Scalar `pow(x, a)` for `a > 0` (`< 1 ULP`). */
VMATH_INLINE double vmath_scalar_pow_f64(double x, double a) {
#if defined(__CPROVER__) && defined(SSCM_VERIFY_ELEM_UF)
    return cbmc_uf_pow_f64(x, a);
#endif
    if (a == 0.0) return 1.0;
    if (isnan(x) || isnan(a)) return NAN;
    if (a == 1.0) return x;
    if (a == 2.0) return x * x;
    if (a == 0.5) return sqrt(x);
    if (a == 0.25) return sqrt(sqrt(x));
    if (x == 0.0) return (a > 0.0) ? 0.0 : INFINITY;
    if (x == 1.0) return 1.0;
    if (isinf(x)) {
        if (x > 0.0) return (a > 0.0) ? INFINITY : 0.0;
        double fa = floor(a);
        if (fa != a) return (a > 0.0) ? INFINITY : 0.0;
        int odd = (fabs(a) < 9007199254740992.0) && (((int64_t)fa & 1) != 0);
        double mag = (a > 0.0) ? INFINITY : 0.0;
        return odd ? -mag : mag;
    }
    uint64_t sign_out = 0ULL;
    if (x < 0.0) {
        double fa = floor(a);
        if (fa != a) return NAN;
        if (fabs(a) < 9007199254740992.0 && (((int64_t)fa & 1) != 0)) {
            sign_out = 0x8000000000000000ULL;
        }
        x = -x;
    }

    double a_hi, a_lo, p_hi, p_lo;
    vmath_split26_f64(a, &a_hi, &a_lo);
    vmath_scalar_pow_ln_mul_f64(x, a, a_hi, a_lo, &p_hi, &p_lo);
    double res = vmath_scalar_exp_hl_f64(p_hi, p_lo);
    return vmath_u64_to_f64(vmath_f64_to_u64(res) | sign_out);
}

VMATH_INLINE float vmath_scalar_pow_f32(float x, float a) {
    if (a == 0.0f) return 1.0f;
    if (a == 1.0f) return x;
    if (a == 2.0f) return x * x;
    if (a == 0.5f) return sqrtf(x);
    if (a == 0.25f) return sqrtf(sqrtf(x));
    /* Use binary64 scalar pow for tail `< 0.5 ULP` in binary32 */
    return (float)vmath_scalar_pow_f64((double)x, (double)a);
}

/* =========================================================================
   2. Portable SIMD Vector Abstraction (`f64`: 8/4/2 lanes; `f32`: 16/8/4)
   ========================================================================= */

#if defined(VMATH_ISA_AVX512)

#define VMATH_VL64 8u
typedef __m512d vmath_vf64;
typedef __m512i vmath_vu64;
typedef __mmask8 vmath_vm64;

VMATH_INLINE vmath_vf64 vmath_set1_f64(double x) { return _mm512_set1_pd(x); }
VMATH_INLINE vmath_vu64 vmath_set1_u64(uint64_t x) { return _mm512_set1_epi64((long long)x); }
VMATH_INLINE vmath_vf64 vmath_load_f64(const double *p) { return _mm512_loadu_pd(p); }
VMATH_INLINE void vmath_store_f64(double *p, vmath_vf64 v) { _mm512_storeu_pd(p, v); }
VMATH_INLINE vmath_vf64 vmath_load_u32_f64(const uint32_t *p) {
    return _mm512_cvtepu32_pd(_mm256_loadu_si256((const __m256i *)p));
}
VMATH_INLINE void vmath_store_f64_to_f32(float *p, vmath_vf64 v) {
    _mm256_storeu_ps(p, _mm512_cvtpd_ps(v));
}
VMATH_INLINE vmath_vf64 vmath_roundtrip_f32_f64(vmath_vf64 v) {
    return _mm512_cvtps_pd(_mm512_cvtpd_ps(v));
}

VMATH_INLINE vmath_vu64 vmath_as_u64(vmath_vf64 v) { return _mm512_castpd_si512(v); }
VMATH_INLINE vmath_vf64 vmath_as_f64(vmath_vu64 v) { return _mm512_castsi512_pd(v); }

VMATH_INLINE vmath_vf64 vmath_add_f64(vmath_vf64 a, vmath_vf64 b) { return _mm512_add_pd(a, b); }
VMATH_INLINE vmath_vf64 vmath_sub_f64(vmath_vf64 a, vmath_vf64 b) { return _mm512_sub_pd(a, b); }
VMATH_INLINE vmath_vf64 vmath_mul_f64(vmath_vf64 a, vmath_vf64 b) { return _mm512_mul_pd(a, b); }
VMATH_INLINE vmath_vf64 vmath_div_f64(vmath_vf64 a, vmath_vf64 b) { return _mm512_div_pd(a, b); }
VMATH_INLINE vmath_vf64 vmath_sqrt_vf64(vmath_vf64 a) { return _mm512_sqrt_pd(a); }
VMATH_INLINE vmath_vf64 vmath_abs_vf64(vmath_vf64 a) {
    return _mm512_castsi512_pd(_mm512_and_epi64(_mm512_castpd_si512(a), _mm512_set1_epi64(0x7FFFFFFFFFFFFFFFLL)));
}
VMATH_INLINE vmath_vf64 vmath_min_nm_f64(vmath_vf64 a, vmath_vf64 b) { return _mm512_min_pd(a, b); }
VMATH_INLINE vmath_vf64 vmath_max_nm_f64(vmath_vf64 a, vmath_vf64 b) { return _mm512_max_pd(a, b); }
VMATH_INLINE vmath_vf64 vmath_floor_vf64(vmath_vf64 a) { return _mm512_floor_pd(a); }
VMATH_INLINE vmath_vf64 vmath_ceil_vf64(vmath_vf64 a) { return _mm512_ceil_pd(a); }
VMATH_INLINE vmath_vf64 vmath_rint_vf64(vmath_vf64 a) {
    return _mm512_roundscale_pd(a, _MM_FROUND_TO_NEAREST_INT | _MM_FROUND_NO_EXC);
}
VMATH_INLINE vmath_vf64 vmath_trunc_vf64(vmath_vf64 a) {
    return _mm512_roundscale_pd(a, _MM_FROUND_TO_ZERO | _MM_FROUND_NO_EXC);
}

VMATH_INLINE vmath_vu64 vmath_add_u64(vmath_vu64 a, vmath_vu64 b) { return _mm512_add_epi64(a, b); }
VMATH_INLINE vmath_vu64 vmath_sub_u64(vmath_vu64 a, vmath_vu64 b) { return _mm512_sub_epi64(a, b); }
VMATH_INLINE vmath_vu64 vmath_and_u64(vmath_vu64 a, vmath_vu64 b) { return _mm512_and_epi64(a, b); }
VMATH_INLINE vmath_vu64 vmath_or_u64(vmath_vu64 a, vmath_vu64 b) { return _mm512_or_epi64(a, b); }
#define vmath_srli_u64(a, imm) _mm512_srli_epi64((a), (imm))
#define vmath_slli_u64(a, imm) _mm512_slli_epi64((a), (imm))

VMATH_INLINE vmath_vm64 vmath_cmpeq_f64(vmath_vf64 a, vmath_vf64 b) { return _mm512_cmp_pd_mask(a, b, _CMP_EQ_OQ); }
VMATH_INLINE vmath_vm64 vmath_cmpgt_f64(vmath_vf64 a, vmath_vf64 b) { return _mm512_cmp_pd_mask(a, b, _CMP_GT_OQ); }
VMATH_INLINE vmath_vm64 vmath_cmpge_f64(vmath_vf64 a, vmath_vf64 b) { return _mm512_cmp_pd_mask(a, b, _CMP_GE_OQ); }
VMATH_INLINE vmath_vm64 vmath_cmplt_f64(vmath_vf64 a, vmath_vf64 b) { return _mm512_cmp_pd_mask(a, b, _CMP_LT_OQ); }
VMATH_INLINE vmath_vm64 vmath_cmple_f64(vmath_vf64 a, vmath_vf64 b) { return _mm512_cmp_pd_mask(a, b, _CMP_LE_OQ); }
VMATH_INLINE vmath_vm64 vmath_cmpnge_f64(vmath_vf64 a, vmath_vf64 b) { return _mm512_cmp_pd_mask(a, b, _CMP_NGE_UQ); }
VMATH_INLINE vmath_vm64 vmath_isnan_f64(vmath_vf64 a) { return _mm512_cmp_pd_mask(a, a, _CMP_UNORD_Q); }
VMATH_INLINE vmath_vm64 vmath_cmpeq_u64(vmath_vu64 a, vmath_vu64 b) { return _mm512_cmpeq_epi64_mask(a, b); }
VMATH_INLINE vmath_vm64 vmath_cmpgt_i64(vmath_vu64 a, vmath_vu64 b) { return _mm512_cmpgt_epi64_mask(a, b); }
VMATH_INLINE vmath_vm64 vmath_cmplt_i64(vmath_vu64 a, vmath_vu64 b) { return _mm512_cmpgt_epi64_mask(b, a); }
VMATH_INLINE vmath_vm64 vmath_and_m64(vmath_vm64 a, vmath_vm64 b) { return (__mmask8)(a & b); }
VMATH_INLINE vmath_vm64 vmath_or_m64(vmath_vm64 a, vmath_vm64 b) { return (__mmask8)(a | b); }

/* Select `t` where `m` is true, `f` where `m` is false */
VMATH_INLINE vmath_vf64 vmath_sel_f64(vmath_vm64 m, vmath_vf64 t, vmath_vf64 f) {
    return _mm512_mask_blend_pd(m, f, t);
}
VMATH_INLINE vmath_vu64 vmath_sel_u64(vmath_vm64 m, vmath_vu64 t, vmath_vu64 f) {
    return _mm512_mask_blend_epi64(m, f, t);
}
VMATH_INLINE int vmath_any_m64(vmath_vm64 m) { return m != 0; }

#elif defined(VMATH_ISA_AVX2)

#define VMATH_VL64 4u
typedef __m256d vmath_vf64;
typedef __m256i vmath_vu64;
typedef __m256d vmath_vm64;

VMATH_INLINE vmath_vf64 vmath_set1_f64(double x) { return _mm256_set1_pd(x); }
VMATH_INLINE vmath_vu64 vmath_set1_u64(uint64_t x) { return _mm256_set1_epi64x((long long)x); }
VMATH_INLINE vmath_vf64 vmath_load_f64(const double *p) { return _mm256_loadu_pd(p); }
VMATH_INLINE void vmath_store_f64(double *p, vmath_vf64 v) { _mm256_storeu_pd(p, v); }
VMATH_INLINE vmath_vf64 vmath_load_u32_f64(const uint32_t *p) {
    __m128i u32 = _mm_loadu_si128((const __m128i *)p);
    __m256i u64 = _mm256_or_si256(_mm256_cvtepu32_epi64(u32), _mm256_set1_epi64x(0x4330000000000000LL));
    return _mm256_sub_pd(_mm256_castsi256_pd(u64), _mm256_set1_pd(4503599627370496.0));
}
VMATH_INLINE void vmath_store_f64_to_f32(float *p, vmath_vf64 v) {
    _mm_storeu_ps(p, _mm256_cvtpd_ps(v));
}
VMATH_INLINE vmath_vf64 vmath_roundtrip_f32_f64(vmath_vf64 v) {
    return _mm256_cvtps_pd(_mm256_cvtpd_ps(v));
}

VMATH_INLINE vmath_vu64 vmath_as_u64(vmath_vf64 v) { return _mm256_castpd_si256(v); }
VMATH_INLINE vmath_vf64 vmath_as_f64(vmath_vu64 v) { return _mm256_castsi256_pd(v); }

VMATH_INLINE vmath_vf64 vmath_add_f64(vmath_vf64 a, vmath_vf64 b) { return _mm256_add_pd(a, b); }
VMATH_INLINE vmath_vf64 vmath_sub_f64(vmath_vf64 a, vmath_vf64 b) { return _mm256_sub_pd(a, b); }
VMATH_INLINE vmath_vf64 vmath_mul_f64(vmath_vf64 a, vmath_vf64 b) { return _mm256_mul_pd(a, b); }
VMATH_INLINE vmath_vf64 vmath_div_f64(vmath_vf64 a, vmath_vf64 b) { return _mm256_div_pd(a, b); }
VMATH_INLINE vmath_vf64 vmath_sqrt_vf64(vmath_vf64 a) { return _mm256_sqrt_pd(a); }
VMATH_INLINE vmath_vf64 vmath_abs_vf64(vmath_vf64 a) {
    return _mm256_and_pd(a, _mm256_castsi256_pd(_mm256_set1_epi64x(0x7FFFFFFFFFFFFFFFLL)));
}
/* Note: `_mm256_min_pd(a, b)` returns `b` when `a` is NaN; make second arg constant bound for clamping! */
#ifdef SSCM_CANARY_BUG_3
VMATH_INLINE vmath_vf64 vmath_min_nm_f64(vmath_vf64 a, vmath_vf64 b) { return _mm256_min_pd(b, a); }
VMATH_INLINE vmath_vf64 vmath_max_nm_f64(vmath_vf64 a, vmath_vf64 b) { return _mm256_max_pd(b, a); }
#else
VMATH_INLINE vmath_vf64 vmath_min_nm_f64(vmath_vf64 a, vmath_vf64 b) { return _mm256_min_pd(a, b); }
VMATH_INLINE vmath_vf64 vmath_max_nm_f64(vmath_vf64 a, vmath_vf64 b) { return _mm256_max_pd(a, b); }
#endif
VMATH_INLINE vmath_vf64 vmath_floor_vf64(vmath_vf64 a) { return _mm256_floor_pd(a); }
VMATH_INLINE vmath_vf64 vmath_ceil_vf64(vmath_vf64 a) { return _mm256_ceil_pd(a); }
VMATH_INLINE vmath_vf64 vmath_rint_vf64(vmath_vf64 a) {
    return _mm256_round_pd(a, _MM_FROUND_TO_NEAREST_INT | _MM_FROUND_NO_EXC);
}
VMATH_INLINE vmath_vf64 vmath_trunc_vf64(vmath_vf64 a) {
    return _mm256_round_pd(a, _MM_FROUND_TO_ZERO | _MM_FROUND_NO_EXC);
}

VMATH_INLINE vmath_vu64 vmath_add_u64(vmath_vu64 a, vmath_vu64 b) { return _mm256_add_epi64(a, b); }
VMATH_INLINE vmath_vu64 vmath_sub_u64(vmath_vu64 a, vmath_vu64 b) { return _mm256_sub_epi64(a, b); }
VMATH_INLINE vmath_vu64 vmath_and_u64(vmath_vu64 a, vmath_vu64 b) { return _mm256_and_si256(a, b); }
VMATH_INLINE vmath_vu64 vmath_or_u64(vmath_vu64 a, vmath_vu64 b) { return _mm256_or_si256(a, b); }
#define vmath_srli_u64(a, imm) _mm256_srli_epi64((a), (imm))
#define vmath_slli_u64(a, imm) _mm256_slli_epi64((a), (imm))

VMATH_INLINE vmath_vm64 vmath_cmpeq_f64(vmath_vf64 a, vmath_vf64 b) { return _mm256_cmp_pd(a, b, _CMP_EQ_OQ); }
VMATH_INLINE vmath_vm64 vmath_cmpgt_f64(vmath_vf64 a, vmath_vf64 b) { return _mm256_cmp_pd(a, b, _CMP_GT_OQ); }
VMATH_INLINE vmath_vm64 vmath_cmpge_f64(vmath_vf64 a, vmath_vf64 b) { return _mm256_cmp_pd(a, b, _CMP_GE_OQ); }
VMATH_INLINE vmath_vm64 vmath_cmplt_f64(vmath_vf64 a, vmath_vf64 b) { return _mm256_cmp_pd(a, b, _CMP_LT_OQ); }
VMATH_INLINE vmath_vm64 vmath_cmple_f64(vmath_vf64 a, vmath_vf64 b) { return _mm256_cmp_pd(a, b, _CMP_LE_OQ); }
VMATH_INLINE vmath_vm64 vmath_cmpnge_f64(vmath_vf64 a, vmath_vf64 b) { return _mm256_cmp_pd(a, b, _CMP_NGE_UQ); }
VMATH_INLINE vmath_vm64 vmath_isnan_f64(vmath_vf64 a) { return _mm256_cmp_pd(a, a, _CMP_UNORD_Q); }
VMATH_INLINE vmath_vm64 vmath_cmpeq_u64(vmath_vu64 a, vmath_vu64 b) {
    return _mm256_castsi256_pd(_mm256_cmpeq_epi64(a, b));
}
VMATH_INLINE vmath_vm64 vmath_cmpgt_i64(vmath_vu64 a, vmath_vu64 b) {
    return _mm256_castsi256_pd(_mm256_cmpgt_epi64(a, b));
}
VMATH_INLINE vmath_vm64 vmath_cmplt_i64(vmath_vu64 a, vmath_vu64 b) {
    return _mm256_castsi256_pd(_mm256_cmpgt_epi64(b, a));
}
VMATH_INLINE vmath_vm64 vmath_and_m64(vmath_vm64 a, vmath_vm64 b) { return _mm256_and_pd(a, b); }
VMATH_INLINE vmath_vm64 vmath_or_m64(vmath_vm64 a, vmath_vm64 b) { return _mm256_or_pd(a, b); }

VMATH_INLINE vmath_vf64 vmath_sel_f64(vmath_vm64 m, vmath_vf64 t, vmath_vf64 f) {
    return _mm256_blendv_pd(f, t, m);
}
VMATH_INLINE vmath_vu64 vmath_sel_u64(vmath_vm64 m, vmath_vu64 t, vmath_vu64 f) {
    return _mm256_blendv_epi8(f, t, _mm256_castpd_si256(m));
}
VMATH_INLINE int vmath_any_m64(vmath_vm64 m) { return _mm256_movemask_pd(m) != 0; }

#elif defined(VMATH_ISA_NEON)

#define VMATH_VL64 2u
typedef float64x2_t vmath_vf64;
typedef uint64x2_t vmath_vu64;
typedef uint64x2_t vmath_vm64;

VMATH_INLINE vmath_vf64 vmath_set1_f64(double x) { return vdupq_n_f64(x); }
VMATH_INLINE vmath_vu64 vmath_set1_u64(uint64_t x) { return vdupq_n_u64(x); }
VMATH_INLINE vmath_vf64 vmath_load_f64(const double *p) { return vld1q_f64(p); }
VMATH_INLINE void vmath_store_f64(double *p, vmath_vf64 v) { vst1q_f64(p, v); }
VMATH_INLINE vmath_vf64 vmath_load_u32_f64(const uint32_t *p) {
    uint32x2_t u32 = vld1_u32(p);
    return vcvtq_f64_u64(vmovl_u32(u32));
}
VMATH_INLINE void vmath_store_f64_to_f32(float *p, vmath_vf64 v) {
    vst1_f32(p, vcvt_f32_f64(v));
}
VMATH_INLINE vmath_vf64 vmath_roundtrip_f32_f64(vmath_vf64 v) {
    return vcvt_f64_f32(vcvt_f32_f64(v));
}

VMATH_INLINE vmath_vu64 vmath_as_u64(vmath_vf64 v) { return vreinterpretq_u64_f64(v); }
VMATH_INLINE vmath_vf64 vmath_as_f64(vmath_vu64 v) { return vreinterpretq_f64_u64(v); }

VMATH_INLINE vmath_vf64 vmath_add_f64(vmath_vf64 a, vmath_vf64 b) { return vaddq_f64(a, b); }
VMATH_INLINE vmath_vf64 vmath_sub_f64(vmath_vf64 a, vmath_vf64 b) { return vsubq_f64(a, b); }
VMATH_INLINE vmath_vf64 vmath_mul_f64(vmath_vf64 a, vmath_vf64 b) { return vmulq_f64(a, b); }
VMATH_INLINE vmath_vf64 vmath_div_f64(vmath_vf64 a, vmath_vf64 b) { return vdivq_f64(a, b); }
VMATH_INLINE vmath_vf64 vmath_sqrt_vf64(vmath_vf64 a) { return vsqrtq_f64(a); }
VMATH_INLINE vmath_vf64 vmath_abs_vf64(vmath_vf64 a) { return vabsq_f64(a); }
VMATH_INLINE vmath_vf64 vmath_min_nm_f64(vmath_vf64 a, vmath_vf64 b) { return vminnmq_f64(a, b); }
VMATH_INLINE vmath_vf64 vmath_max_nm_f64(vmath_vf64 a, vmath_vf64 b) { return vmaxnmq_f64(a, b); }
VMATH_INLINE vmath_vf64 vmath_floor_vf64(vmath_vf64 a) { return vrndmq_f64(a); }
VMATH_INLINE vmath_vf64 vmath_ceil_vf64(vmath_vf64 a) { return vrndpq_f64(a); }
VMATH_INLINE vmath_vf64 vmath_rint_vf64(vmath_vf64 a) { return vrndnq_f64(a); }
VMATH_INLINE vmath_vf64 vmath_trunc_vf64(vmath_vf64 a) { return vrndq_f64(a); }

VMATH_INLINE vmath_vu64 vmath_add_u64(vmath_vu64 a, vmath_vu64 b) { return vaddq_u64(a, b); }
VMATH_INLINE vmath_vu64 vmath_sub_u64(vmath_vu64 a, vmath_vu64 b) { return vsubq_u64(a, b); }
VMATH_INLINE vmath_vu64 vmath_and_u64(vmath_vu64 a, vmath_vu64 b) { return vandq_u64(a, b); }
VMATH_INLINE vmath_vu64 vmath_or_u64(vmath_vu64 a, vmath_vu64 b) { return vorrq_u64(a, b); }
#define vmath_srli_u64(a, imm) vshrq_n_u64((a), (imm))
#define vmath_slli_u64(a, imm) vshlq_n_u64((a), (imm))

VMATH_INLINE vmath_vm64 vmath_cmpeq_f64(vmath_vf64 a, vmath_vf64 b) { return vceqq_f64(a, b); }
VMATH_INLINE vmath_vm64 vmath_cmpgt_f64(vmath_vf64 a, vmath_vf64 b) { return vcgtq_f64(a, b); }
VMATH_INLINE vmath_vm64 vmath_cmpge_f64(vmath_vf64 a, vmath_vf64 b) { return vcgeq_f64(a, b); }
VMATH_INLINE vmath_vm64 vmath_cmplt_f64(vmath_vf64 a, vmath_vf64 b) { return vcltq_f64(a, b); }
VMATH_INLINE vmath_vm64 vmath_cmple_f64(vmath_vf64 a, vmath_vf64 b) { return vcleq_f64(a, b); }
VMATH_INLINE vmath_vm64 vmath_cmpnge_f64(vmath_vf64 a, vmath_vf64 b) {
    return vreinterpretq_u64_u32(vmvnq_u32(vreinterpretq_u32_u64(vcgeq_f64(a, b))));
}
VMATH_INLINE vmath_vm64 vmath_isnan_f64(vmath_vf64 a) {
    return vreinterpretq_u64_u32(vmvnq_u32(vreinterpretq_u32_u64(vceqq_f64(a, a))));
}
VMATH_INLINE vmath_vm64 vmath_cmpeq_u64(vmath_vu64 a, vmath_vu64 b) { return vceqq_u64(a, b); }
VMATH_INLINE vmath_vm64 vmath_cmpgt_i64(vmath_vu64 a, vmath_vu64 b) {
    return vcgtq_s64(vreinterpretq_s64_u64(a), vreinterpretq_s64_u64(b));
}
VMATH_INLINE vmath_vm64 vmath_cmplt_i64(vmath_vu64 a, vmath_vu64 b) {
    return vcltq_s64(vreinterpretq_s64_u64(a), vreinterpretq_s64_u64(b));
}
VMATH_INLINE vmath_vm64 vmath_and_m64(vmath_vm64 a, vmath_vm64 b) { return vandq_u64(a, b); }
VMATH_INLINE vmath_vm64 vmath_or_m64(vmath_vm64 a, vmath_vm64 b) { return vorrq_u64(a, b); }

VMATH_INLINE vmath_vf64 vmath_sel_f64(vmath_vm64 m, vmath_vf64 t, vmath_vf64 f) { return vbslq_f64(m, t, f); }
VMATH_INLINE vmath_vu64 vmath_sel_u64(vmath_vm64 m, vmath_vu64 t, vmath_vu64 f) { return vbslq_u64(m, t, f); }
VMATH_INLINE int vmath_any_m64(vmath_vm64 m) { return vmaxvq_u32(vreinterpretq_u32_u64(m)) != 0u; }

#endif /* SIMD f64 backends */

/* =========================================================================
   3. SIMD Vector Kernels (`f64`) Shared Across AVX-512, AVX2, and NEON
   ========================================================================= */

#if !defined(VMATH_ISA_SCALAR)

VMATH_INLINE void vmath_vec_log1p_reduce_f64(
    vmath_vf64 z,
    vmath_vm64 *m_spec_out, vmath_vf64 *v_spec_out,
    vmath_vf64 *f_out, vmath_vf64 *k_out, vmath_vf64 *c_raw_m_out, vmath_vf64 *sc_scale_out
) {
    const vmath_vf64 v_one = vmath_set1_f64(1.0);
    const vmath_vf64 v_zero = vmath_set1_f64(0.0);
    const vmath_vf64 v_neg1 = vmath_set1_f64(-1.0);
    const vmath_vf64 v_huge = vmath_set1_f64(9007199254740992.0);
    const vmath_vf64 v_inf = vmath_set1_f64(INFINITY);
    const vmath_vf64 v_ninf = vmath_set1_f64(-INFINITY);
    const vmath_vf64 v_nan = vmath_set1_f64(NAN);
    const vmath_vf64 v_magic = vmath_set1_f64(6755399441055744.0);
    const vmath_vu64 u_magic = vmath_set1_u64(0x4338000000000000ULL);
    const vmath_vu64 u_adj = vmath_set1_u64(0x00095f6200000000ULL);
    const vmath_vu64 u_7ff = vmath_set1_u64(0x7FFULL);
    const vmath_vu64 u_3ff = vmath_set1_u64(0x3FFULL);
    const vmath_vu64 u_mant = vmath_set1_u64(0x000FFFFFFFFFFFFFULL);

    vmath_vm64 m_invalid = vmath_cmpnge_f64(z, v_neg1); /* z < -1.0 || isnan(z) */
    vmath_vm64 m_eq_neg1 = vmath_cmpeq_f64(z, v_neg1);
    vmath_vm64 m_eq_inf = vmath_cmpeq_f64(z, v_inf);
    vmath_vm64 m_eq_zero = vmath_cmpeq_f64(z, v_zero);
    vmath_vm64 m_nonfin = vmath_or_m64(vmath_or_m64(m_invalid, m_eq_neg1), m_eq_inf);
    vmath_vm64 m_spec = vmath_or_m64(m_nonfin, m_eq_zero);

    /* Sanitize invalid/extreme lanes so internal `u` is always strictly positive finite */
    vmath_vf64 zs = vmath_sel_f64(m_nonfin, v_zero, z);
    vmath_vf64 az = vmath_abs_vf64(zs);
    vmath_vm64 m_huge = vmath_cmpge_f64(az, v_huge);

    vmath_vf64 u_sum = vmath_add_f64(v_one, zs);
    vmath_vf64 u = vmath_sel_f64(m_huge, az, u_sum);
    vmath_vf64 c_hi_z = vmath_add_f64(vmath_sub_f64(v_one, u_sum), zs);
    vmath_vf64 c_lo_z = vmath_sub_f64(zs, vmath_sub_f64(u_sum, v_one));
    vmath_vf64 c_raw = vmath_sel_f64(m_huge, v_zero, vmath_sel_f64(vmath_cmpge_f64(zs, v_one), c_hi_z, c_lo_z));

    vmath_vu64 bits = vmath_as_u64(u);
    vmath_vu64 adj = vmath_add_u64(bits, u_adj);
    vmath_vu64 exp_adj = vmath_and_u64(vmath_srli_u64(adj, 52), u_7ff);
    vmath_vu64 exp_bits = vmath_and_u64(vmath_srli_u64(bits, 52), u_7ff);
    vmath_vu64 k_u = vmath_sub_u64(exp_adj, u_3ff);
    vmath_vu64 step = vmath_sub_u64(exp_adj, exp_bits);

    vmath_vm64 m_kzero_small = vmath_and_m64(vmath_cmpeq_u64(k_u, vmath_set1_u64(0ULL)), vmath_cmplt_f64(az, v_one));
    vmath_vu64 m_bits = vmath_or_u64(vmath_and_u64(bits, u_mant), vmath_slli_u64(vmath_sub_u64(u_3ff, step), 52));
    vmath_vf64 f = vmath_sel_f64(m_kzero_small, zs, vmath_sub_f64(vmath_as_f64(m_bits), v_one));
    vmath_vf64 k = vmath_sel_f64(m_kzero_small, v_zero, vmath_sub_f64(vmath_as_f64(vmath_add_u64(k_u, u_magic)), v_magic));

    vmath_vu64 sc_e = vmath_sub_u64(u_3ff, k_u);
    vmath_vu64 u_one = vmath_set1_u64(1ULL);
    vmath_vu64 u_7fe = vmath_set1_u64(0x7FEULL);
    vmath_vu64 sc_cl = vmath_sel_u64(vmath_cmplt_i64(sc_e, u_one), u_one,
                                     vmath_sel_u64(vmath_cmpgt_i64(sc_e, u_7fe), u_7fe, sc_e));
    vmath_vm64 m_c_zero = vmath_or_m64(vmath_or_m64(m_spec, m_kzero_small), m_huge);

    vmath_vf64 v_spec = z;
    v_spec = vmath_sel_f64(m_eq_inf, v_inf, v_spec);
    v_spec = vmath_sel_f64(m_eq_neg1, v_ninf, v_spec);
    v_spec = vmath_sel_f64(m_invalid, v_nan, v_spec);

    *m_spec_out = m_spec;
    *v_spec_out = v_spec;
    *f_out = vmath_sel_f64(m_spec, v_zero, f);
    *k_out = vmath_sel_f64(m_spec, v_zero, k);
    *c_raw_m_out = vmath_sel_f64(m_c_zero, v_zero, c_raw);
    *sc_scale_out = vmath_sel_f64(m_c_zero, v_one, vmath_as_f64(vmath_slli_u64(sc_cl, 52)));
}

VMATH_INLINE vmath_vf64 vmath_vec_log1p_poly_f64(
    vmath_vf64 f, vmath_vf64 k, vmath_vf64 c_raw_m, vmath_vf64 sc_scale
) {
    const vmath_vf64 v_two = vmath_set1_f64(2.0);
    const vmath_vf64 v_half = vmath_set1_f64(0.5);
    const vmath_vf64 LN2_HI = vmath_set1_f64(6.93147180369123816490e-01);
    const vmath_vf64 LN2_LO = vmath_set1_f64(1.90821492927058770002e-10);
    const vmath_vf64 Lg1 = vmath_set1_f64(6.666666666666735130e-01);
    const vmath_vf64 Lg2 = vmath_set1_f64(3.999999999940941908e-01);
    const vmath_vf64 Lg3 = vmath_set1_f64(2.857142874366239149e-01);
    const vmath_vf64 Lg4 = vmath_set1_f64(2.222219843214978396e-01);
    const vmath_vf64 Lg5 = vmath_set1_f64(1.818357216161805012e-01);
    const vmath_vf64 Lg6 = vmath_set1_f64(1.531383769920937332e-01);
    const vmath_vf64 Lg7 = vmath_set1_f64(1.479819860511658591e-01);

    vmath_vf64 c = vmath_mul_f64(c_raw_m, sc_scale);
    vmath_vf64 s = vmath_div_f64(f, vmath_add_f64(v_two, f));
    vmath_vf64 w = vmath_mul_f64(s, s);
    vmath_vf64 w2 = vmath_mul_f64(w, w);

    vmath_vf64 p57 = vmath_add_f64(Lg5, vmath_mul_f64(w2, Lg7));
    vmath_vf64 p37 = vmath_add_f64(Lg3, vmath_mul_f64(w2, p57));
    vmath_vf64 t1 = vmath_mul_f64(w, vmath_add_f64(Lg1, vmath_mul_f64(w2, p37)));

    vmath_vf64 p46 = vmath_add_f64(Lg4, vmath_mul_f64(w2, Lg6));
    vmath_vf64 t2 = vmath_mul_f64(w2, vmath_add_f64(Lg2, vmath_mul_f64(w2, p46)));

    vmath_vf64 R = vmath_add_f64(t2, t1);
    vmath_vf64 hfsq = vmath_mul_f64(v_half, vmath_mul_f64(f, f));

    vmath_vf64 t = vmath_mul_f64(k, LN2_HI);
    vmath_vf64 hi = vmath_add_f64(t, f);
    vmath_vf64 two_err = vmath_sub_f64(f, vmath_sub_f64(hi, t));
    vmath_vf64 k_lo_c = vmath_add_f64(vmath_mul_f64(k, LN2_LO), c);
    vmath_vf64 poly_rem = vmath_sub_f64(hfsq, vmath_mul_f64(s, vmath_add_f64(hfsq, R)));
    vmath_vf64 lo = vmath_sub_f64(vmath_add_f64(two_err, k_lo_c), poly_rem);
    return vmath_add_f64(hi, lo);
}

VMATH_INLINE vmath_vf64 vmath_vec_log1p_f64(vmath_vf64 z) {
    vmath_vm64 m_spec;
    vmath_vf64 v_spec, f, k, c_raw_m, sc_scale;
    vmath_vec_log1p_reduce_f64(z, &m_spec, &v_spec, &f, &k, &c_raw_m, &sc_scale);
    return vmath_sel_f64(m_spec, v_spec, vmath_vec_log1p_poly_f64(f, k, c_raw_m, sc_scale));
}

VMATH_INLINE void vmath_vec_log1p_nonneg_reduce_f64(
    vmath_vf64 z,
    vmath_vf64 *f_out, vmath_vf64 *k_out, vmath_vf64 *c_raw_m_out, vmath_vf64 *sc_scale_out
) {
    const vmath_vf64 v_one = vmath_set1_f64(1.0);
    const vmath_vf64 v_zero = vmath_set1_f64(0.0);
    const vmath_vf64 v_magic = vmath_set1_f64(6755399441055744.0);
    const vmath_vu64 u_magic = vmath_set1_u64(0x4338000000000000ULL);
    const vmath_vu64 u_adj = vmath_set1_u64(0x00095f6200000000ULL);
    const vmath_vu64 u_3ff = vmath_set1_u64(0x3FFULL);
    const vmath_vu64 u_mant = vmath_set1_u64(0x000FFFFFFFFFFFFFULL);

    vmath_vf64 u = vmath_add_f64(v_one, z);
    vmath_vu64 bits = vmath_as_u64(u);
    vmath_vu64 adj = vmath_add_u64(bits, u_adj);
    vmath_vu64 exp_adj = vmath_srli_u64(adj, 52);
    vmath_vu64 exp_bits = vmath_srli_u64(bits, 52);
    vmath_vu64 k_u = vmath_sub_u64(exp_adj, u_3ff);
    vmath_vu64 step = vmath_sub_u64(exp_adj, exp_bits);

    vmath_vm64 m_kzero = vmath_cmpeq_u64(k_u, vmath_set1_u64(0ULL));
    vmath_vu64 m_bits = vmath_or_u64(vmath_and_u64(bits, u_mant), vmath_slli_u64(vmath_sub_u64(u_3ff, step), 52));
    *f_out = vmath_sel_f64(m_kzero, z, vmath_sub_f64(vmath_as_f64(m_bits), v_one));
    *k_out = vmath_sub_f64(vmath_as_f64(vmath_add_u64(k_u, u_magic)), v_magic);

    vmath_vf64 c_hi_z = vmath_add_f64(vmath_sub_f64(v_one, u), z);
    vmath_vf64 c_lo_z = vmath_sub_f64(z, vmath_sub_f64(u, v_one));
    vmath_vf64 c_raw = vmath_sel_f64(vmath_cmpge_f64(z, v_one), c_hi_z, c_lo_z);
    *c_raw_m_out = vmath_sel_f64(m_kzero, v_zero, c_raw);
    *sc_scale_out = vmath_as_f64(vmath_slli_u64(vmath_sub_u64(u_3ff, k_u), 52));
}

/* Streamlined `log1p(z)` for lanes known to satisfy `0.0 <= z < 2^52` (finite, non-negative, not `-0.0`).
   Produces 0-ULP bit-identical results to `vmath_vec_log1p_f64(z)` in ~40% fewer instructions. */
VMATH_INLINE vmath_vf64 vmath_vec_log1p_nonneg_f64(vmath_vf64 z) {
    vmath_vf64 f, k, c_raw_m, sc_scale;
    vmath_vec_log1p_nonneg_reduce_f64(z, &f, &k, &c_raw_m, &sc_scale);
    return vmath_vec_log1p_poly_f64(f, k, c_raw_m, sc_scale);
}

VMATH_INLINE vmath_vf64 vmath_vec_expm1_core_f64(vmath_vf64 xc) {
    const vmath_vf64 INV_LN2 = vmath_set1_f64(1.44269504088896338700e+00);
    const vmath_vf64 LN2_HI = vmath_set1_f64(6.93147180559890330187e-01);
    const vmath_vf64 LN2_LO = vmath_set1_f64(5.49792301870837557286e-14);
    const vmath_vf64 v_magic = vmath_set1_f64(6755399441055744.0);
    const vmath_vu64 u_magic = vmath_set1_u64(0x4338000000000000ULL);
    const vmath_vu64 u_3ff = vmath_set1_u64(0x3FFULL);
    const vmath_vf64 v_zero = vmath_set1_f64(0.0);
    const vmath_vf64 v_one = vmath_set1_f64(1.0);
    (void)v_zero;

    vmath_vf64 t_rnd = vmath_add_f64(vmath_mul_f64(xc, INV_LN2), v_magic);
    vmath_vu64 k = vmath_sub_u64(vmath_as_u64(t_rnd), u_magic);
    vmath_vf64 kf = vmath_sub_f64(t_rnd, v_magic);

    vmath_vf64 r_hi = vmath_sub_f64(xc, vmath_mul_f64(kf, LN2_HI));
    vmath_vf64 r_lo = vmath_mul_f64(kf, LN2_LO);
    vmath_vf64 r = vmath_sub_f64(r_hi, r_lo);

    const vmath_vf64 c3 = vmath_set1_f64(1.66666666666666657415e-01);
    const vmath_vf64 c4 = vmath_set1_f64(4.16666666666666643538e-02);
    const vmath_vf64 c5 = vmath_set1_f64(8.33333333333333217685e-03);
    const vmath_vf64 c6 = vmath_set1_f64(1.38888888888888729934e-03);
    const vmath_vf64 c7 = vmath_set1_f64(1.98412698412696489460e-04);
    const vmath_vf64 c8 = vmath_set1_f64(2.48015873015870961500e-05);
    const vmath_vf64 c9 = vmath_set1_f64(2.75573192239364018842e-06);
    const vmath_vf64 c10 = vmath_set1_f64(2.75573192239998916738e-07);
    const vmath_vf64 c11 = vmath_set1_f64(2.50521083781017295729e-08);
    const vmath_vf64 c12 = vmath_set1_f64(2.08767569816541259168e-09);
    const vmath_vf64 c13 = vmath_set1_f64(1.60590438368216133462e-10);

    vmath_vf64 r2 = vmath_mul_f64(r, r);
    vmath_vf64 r4 = vmath_mul_f64(r2, r2);
    vmath_vf64 p34 = vmath_add_f64(c3, vmath_mul_f64(r, c4));
    vmath_vf64 p56 = vmath_add_f64(c5, vmath_mul_f64(r, c6));
    vmath_vf64 p78 = vmath_add_f64(c7, vmath_mul_f64(r, c8));
    vmath_vf64 p910 = vmath_add_f64(c9, vmath_mul_f64(r, c10));
    vmath_vf64 p1112 = vmath_add_f64(c11, vmath_mul_f64(r, c12));
    vmath_vf64 p_lo = vmath_add_f64(p34, vmath_mul_f64(r2, p56));
    vmath_vf64 p_mid = vmath_mul_f64(r4, vmath_add_f64(p78, vmath_mul_f64(r2, p910)));
    vmath_vf64 p_hi = vmath_mul_f64(vmath_mul_f64(r4, r4), vmath_add_f64(p1112, vmath_mul_f64(r2, c13)));
    vmath_vf64 p = vmath_add_f64(p_lo, vmath_add_f64(p_mid, p_hi));

    vmath_vf64 r3 = vmath_mul_f64(r2, r);
    vmath_vf64 q = vmath_sub_f64(vmath_add_f64(vmath_mul_f64(vmath_set1_f64(0.5), r2), vmath_mul_f64(r3, p)), r_lo);
    vmath_vf64 er_m1 = vmath_add_f64(r_hi, q);

    vmath_vu64 u_54 = vmath_set1_u64(54ULL);
    vmath_vu64 u_zero = vmath_set1_u64(0ULL);
    vmath_vm64 m_gt54 = vmath_cmpgt_i64(k, u_54);
    vmath_vu64 twomk_u = vmath_sel_u64(m_gt54, u_zero, vmath_slli_u64(vmath_sub_u64(u_3ff, k), 52));
    vmath_vf64 base = vmath_sub_f64(v_one, vmath_as_f64(twomk_u));

    vmath_vf64 y_pos = vmath_add_f64(vmath_add_f64(base, r_hi), q);
    vmath_vf64 y_neg = vmath_add_f64(base, er_m1);
    vmath_vf64 y = vmath_sel_f64(vmath_cmpeq_u64(k, u_zero), er_m1,
                                 vmath_sel_f64(vmath_cmplt_i64(k, u_zero), y_neg, y_pos));

    vmath_vu64 u_512 = vmath_set1_u64(512ULL);
    vmath_vu64 k1 = vmath_sel_u64(vmath_cmpgt_i64(k, u_512), u_512, k);
    vmath_vu64 k2 = vmath_sub_u64(k, k1);
    vmath_vf64 s1 = vmath_as_f64(vmath_slli_u64(vmath_add_u64(u_3ff, k1), 52));
    vmath_vf64 s2 = vmath_as_f64(vmath_slli_u64(vmath_add_u64(u_3ff, k2), 52));
    return vmath_mul_f64(vmath_mul_f64(y, s1), s2);
}

VMATH_INLINE vmath_vf64 vmath_vec_expm1_f64(vmath_vf64 x) {
    const vmath_vf64 v_zero = vmath_set1_f64(0.0);
    const vmath_vf64 v_neg1 = vmath_set1_f64(-1.0);
    const vmath_vf64 v_inf = vmath_set1_f64(INFINITY);

    vmath_vm64 m_nan = vmath_isnan_f64(x);
    vmath_vm64 m_ovf = vmath_cmpgt_f64(x, vmath_set1_f64(709.78271289338397));
    vmath_vm64 m_udf = vmath_cmple_f64(x, vmath_set1_f64(-37.42994775023705));
    vmath_vm64 m_zero = vmath_cmpeq_f64(x, v_zero);

    vmath_vf64 xs = vmath_sel_f64(m_nan, v_zero, x);
    vmath_vf64 lo_b = vmath_set1_f64(-38.0);
    vmath_vf64 hi_b = vmath_set1_f64(709.78271289338397);
    vmath_vf64 xc = vmath_sel_f64(vmath_cmplt_f64(xs, lo_b), lo_b,
                                  vmath_sel_f64(vmath_cmpgt_f64(xs, hi_b), hi_b, xs));

    vmath_vf64 res = vmath_vec_expm1_core_f64(xc);
    res = vmath_sel_f64(m_zero, x, res);
    res = vmath_sel_f64(m_udf, v_neg1, res);
    res = vmath_sel_f64(m_ovf, v_inf, res);
    res = vmath_sel_f64(m_nan, x, res);
    return res;
}

VMATH_INLINE vmath_vf64 vmath_vec_asinh_norm_t_f64(vmath_vf64 ax) {
    const vmath_vf64 v_one = vmath_set1_f64(1.0);
    vmath_vf64 ax2 = vmath_mul_f64(ax, ax);
    vmath_vf64 denom = vmath_add_f64(v_one, vmath_sqrt_vf64(vmath_add_f64(v_one, ax2)));
    return vmath_add_f64(ax, vmath_div_f64(ax2, denom));
}

VMATH_INLINE vmath_vf64 vmath_vec_asinh_big_mag_f64(vmath_vf64 kp1, vmath_vf64 log_val) {
    const vmath_vf64 LN2_HI = vmath_set1_f64(6.93147180369123816490e-01);
    const vmath_vf64 LN2_LO = vmath_set1_f64(1.90821492927058770002e-10);
    return vmath_add_f64(vmath_mul_f64(kp1, LN2_HI), vmath_add_f64(log_val, vmath_mul_f64(kp1, LN2_LO)));
}

VMATH_INLINE vmath_vf64 vmath_vec_asinh_f64(vmath_vf64 x) {
    const vmath_vf64 v_one = vmath_set1_f64(1.0);
    const vmath_vf64 v_zero = vmath_set1_f64(0.0);
    const vmath_vf64 v_inf = vmath_set1_f64(INFINITY);
    const vmath_vf64 v_big = vmath_set1_f64(268435456.0); /* 2^28 */
    const vmath_vf64 v_magic = vmath_set1_f64(6755399441055744.0);
    const vmath_vu64 u_magic = vmath_set1_u64(0x4338000000000000ULL);
    const vmath_vu64 u_adj = vmath_set1_u64(0x00095f6200000000ULL);
    const vmath_vu64 u_7ff = vmath_set1_u64(0x7FFULL);
    const vmath_vu64 u_3ff = vmath_set1_u64(0x3FFULL);
    const vmath_vu64 u_mant = vmath_set1_u64(0x000FFFFFFFFFFFFFULL);
    const vmath_vu64 u_sign = vmath_set1_u64(0x8000000000000000ULL);

    vmath_vu64 sign_bit = vmath_and_u64(vmath_as_u64(x), u_sign);
    vmath_vf64 ax = vmath_abs_vf64(x);
    vmath_vm64 m_passthrough = vmath_or_m64(vmath_isnan_f64(x),
                                            vmath_or_m64(vmath_cmpeq_f64(ax, v_inf), vmath_cmpeq_f64(ax, v_zero)));
    vmath_vm64 m_big = vmath_cmpge_f64(ax, v_big);

    /* Normal path: ax < 2^28 -> log1p(ax + ax^2 / (1 + sqrt(1 + ax^2))) */
    vmath_vf64 ax_safe = vmath_sel_f64(vmath_or_m64(m_big, m_passthrough), v_one, ax);
    vmath_vf64 t_norm = vmath_vec_asinh_norm_t_f64(ax_safe);

    /* Large path: ax >= 2^28 -> (k + 1) * ln(2) + log1p(m - 1) */
    vmath_vf64 ax_big = vmath_sel_f64(m_passthrough, v_big, ax);
    vmath_vu64 bits = vmath_as_u64(ax_big);
    vmath_vu64 adj = vmath_add_u64(bits, u_adj);
    vmath_vu64 exp_adj = vmath_and_u64(vmath_srli_u64(adj, 52), u_7ff);
    vmath_vu64 exp_bits = vmath_and_u64(vmath_srli_u64(bits, 52), u_7ff);
    vmath_vu64 step = vmath_sub_u64(exp_adj, exp_bits);
    vmath_vu64 m_bits = vmath_or_u64(vmath_and_u64(bits, u_mant), vmath_slli_u64(vmath_sub_u64(u_3ff, step), 52));
    vmath_vf64 t_big = vmath_sub_f64(vmath_as_f64(m_bits), v_one);

    /* Single `vmath_vec_log1p_f64` call serves BOTH normal and big lanes simultaneously! */
    vmath_vf64 log_arg = vmath_sel_f64(m_big, t_big, t_norm);
    vmath_vf64 log_val = vmath_vec_log1p_f64(log_arg);

    vmath_vu64 kp1_u = vmath_add_u64(vmath_sub_u64(exp_adj, u_3ff), vmath_set1_u64(1ULL));
    vmath_vf64 kp1 = vmath_sub_f64(vmath_as_f64(vmath_add_u64(kp1_u, u_magic)), v_magic);
    vmath_vf64 mag_big = vmath_vec_asinh_big_mag_f64(kp1, log_val);

    vmath_vf64 mag = vmath_sel_f64(m_big, mag_big, log_val);
    vmath_vf64 signed_mag = vmath_as_f64(vmath_or_u64(vmath_as_u64(mag), sign_bit));
    return vmath_sel_f64(m_passthrough, x, signed_mag);
}

VMATH_INLINE vmath_vf64 vmath_vec_exp_hl_core_f64(vmath_vf64 xh_s, vmath_vf64 xl_s) {
    const vmath_vf64 INV_LN2 = vmath_set1_f64(1.44269504088896338700e+00);
    const vmath_vf64 LN2_HI = vmath_set1_f64(6.93147180559890330187e-01);
    const vmath_vf64 LN2_LO = vmath_set1_f64(5.49792301870837557286e-14);
    const vmath_vf64 v_magic = vmath_set1_f64(6755399441055744.0);
    const vmath_vu64 u_magic = vmath_set1_u64(0x4338000000000000ULL);
    const vmath_vu64 u_3ff = vmath_set1_u64(0x3FFULL);
    const vmath_vf64 v_one = vmath_set1_f64(1.0);

    vmath_vf64 xs = vmath_add_f64(xh_s, xl_s);
    vmath_vf64 t_rnd = vmath_add_f64(vmath_mul_f64(xs, INV_LN2), v_magic);
    vmath_vu64 k = vmath_sub_u64(vmath_as_u64(t_rnd), u_magic);
    vmath_vf64 kf = vmath_sub_f64(t_rnd, v_magic);

    vmath_vf64 r_hi = vmath_sub_f64(xh_s, vmath_mul_f64(kf, LN2_HI));
    vmath_vf64 r_lo = vmath_sub_f64(xl_s, vmath_mul_f64(kf, LN2_LO));
    vmath_vf64 r = vmath_add_f64(r_hi, r_lo);

    const vmath_vf64 c3 = vmath_set1_f64(1.66666666666666657415e-01);
    const vmath_vf64 c4 = vmath_set1_f64(4.16666666666666643538e-02);
    const vmath_vf64 c5 = vmath_set1_f64(8.33333333333333217685e-03);
    const vmath_vf64 c6 = vmath_set1_f64(1.38888888888888729934e-03);
    const vmath_vf64 c7 = vmath_set1_f64(1.98412698412696489460e-04);
    const vmath_vf64 c8 = vmath_set1_f64(2.48015873015870961500e-05);
    const vmath_vf64 c9 = vmath_set1_f64(2.75573192239364018842e-06);
    const vmath_vf64 c10 = vmath_set1_f64(2.75573192239998916738e-07);
    const vmath_vf64 c11 = vmath_set1_f64(2.50521083781017295729e-08);
    const vmath_vf64 c12 = vmath_set1_f64(2.08767569816541259168e-09);
    const vmath_vf64 c13 = vmath_set1_f64(1.60590438368216133462e-10);

    vmath_vf64 r2 = vmath_mul_f64(r, r);
    vmath_vf64 r4 = vmath_mul_f64(r2, r2);
    vmath_vf64 p34 = vmath_add_f64(c3, vmath_mul_f64(r, c4));
    vmath_vf64 p56 = vmath_add_f64(c5, vmath_mul_f64(r, c6));
    vmath_vf64 p78 = vmath_add_f64(c7, vmath_mul_f64(r, c8));
    vmath_vf64 p910 = vmath_add_f64(c9, vmath_mul_f64(r, c10));
    vmath_vf64 p1112 = vmath_add_f64(c11, vmath_mul_f64(r, c12));
    vmath_vf64 p = vmath_add_f64(
        vmath_add_f64(p34, vmath_mul_f64(r2, p56)),
        vmath_add_f64(vmath_mul_f64(r4, vmath_add_f64(p78, vmath_mul_f64(r2, p910))),
                      vmath_mul_f64(vmath_mul_f64(r4, r4), vmath_add_f64(p1112, vmath_mul_f64(r2, c13)))));

    vmath_vf64 tail = vmath_add_f64(vmath_add_f64(vmath_mul_f64(vmath_set1_f64(0.5), r2),
                                                  vmath_mul_f64(vmath_mul_f64(r2, r), p)),
                                    r_lo);
    vmath_vf64 y = vmath_add_f64(v_one, vmath_add_f64(r_hi, tail));

    vmath_vu64 u_p512 = vmath_set1_u64(512ULL);
    vmath_vu64 u_n512 = vmath_set1_u64((uint64_t)(int64_t)-512);
    vmath_vu64 k1 = vmath_sel_u64(vmath_cmpgt_i64(k, u_p512), u_p512,
                                  vmath_sel_u64(vmath_cmplt_i64(k, u_n512), u_n512, k));
    vmath_vu64 rem = vmath_sub_u64(k, k1);
    vmath_vu64 k2 = vmath_sel_u64(vmath_cmpgt_i64(rem, u_p512), u_p512,
                                  vmath_sel_u64(vmath_cmplt_i64(rem, u_n512), u_n512, rem));
    vmath_vu64 k3 = vmath_sub_u64(rem, k2);

    vmath_vf64 s1 = vmath_as_f64(vmath_slli_u64(vmath_add_u64(u_3ff, k1), 52));
    vmath_vf64 s2 = vmath_as_f64(vmath_slli_u64(vmath_add_u64(u_3ff, k2), 52));
    vmath_vf64 s3 = vmath_as_f64(vmath_slli_u64(vmath_add_u64(u_3ff, k3), 52));
    return vmath_mul_f64(vmath_mul_f64(vmath_mul_f64(y, s1), s2), s3);
}

VMATH_INLINE vmath_vf64 vmath_vec_exp_hl_f64(vmath_vf64 x_hi, vmath_vf64 x_lo) {
    const vmath_vf64 v_zero = vmath_set1_f64(0.0);
    const vmath_vf64 v_inf = vmath_set1_f64(INFINITY);

    vmath_vf64 x = vmath_add_f64(x_hi, x_lo);
    vmath_vm64 m_nan = vmath_isnan_f64(x);
    vmath_vm64 m_ovf = vmath_cmpgt_f64(x, vmath_set1_f64(709.78271289338397));
    vmath_vm64 m_udf = vmath_cmplt_f64(x, vmath_set1_f64(-745.13321910194122));
    vmath_vm64 m_spec = vmath_or_m64(m_nan, vmath_or_m64(m_ovf, m_udf));

    vmath_vf64 xh_s = vmath_sel_f64(m_spec, v_zero, x_hi);
    vmath_vf64 xl_s = vmath_sel_f64(m_spec, v_zero, x_lo);

    vmath_vf64 res = vmath_vec_exp_hl_core_f64(xh_s, xl_s);
    res = vmath_sel_f64(m_udf, v_zero, res);
    res = vmath_sel_f64(m_ovf, v_inf, res);
    res = vmath_sel_f64(m_nan, x, res);
    return res;
}

VMATH_INLINE void vmath_vec_pow_ln_mul_f64(
    vmath_vf64 xs, double a, double a_hi, double a_lo, vmath_vf64 *p_hi_out, vmath_vf64 *p_lo_out
) {
    const vmath_vf64 v_one = vmath_set1_f64(1.0);
    const vmath_vf64 v_two = vmath_set1_f64(2.0);
    const vmath_vf64 v_half = vmath_set1_f64(0.5);
    const vmath_vf64 v_min_norm = vmath_set1_f64(2.2250738585072014e-308);
    const vmath_vf64 v_2p54 = vmath_set1_f64(18014398509481984.0);
    const vmath_vf64 v_split = vmath_set1_f64(134217729.0);
    const vmath_vf64 v_magic = vmath_set1_f64(6755399441055744.0);
    const vmath_vu64 u_magic = vmath_set1_u64(0x4338000000000000ULL);
    const vmath_vu64 u_adj = vmath_set1_u64(0x00095f6200000000ULL);
    const vmath_vu64 u_7ff = vmath_set1_u64(0x7FFULL);
    const vmath_vu64 u_3ff = vmath_set1_u64(0x3FFULL);
    const vmath_vu64 u_mant = vmath_set1_u64(0x000FFFFFFFFFFFFFULL);

    const vmath_vf64 LN2_HI = vmath_set1_f64(6.93147180559662956512e-01);
    const vmath_vf64 LN2_LO = vmath_set1_f64(2.82352905630315771226e-13);
    const vmath_vf64 C3_HI  = vmath_set1_f64(6.66666671633720397949e-01);
    const vmath_vf64 C3_LO  = vmath_set1_f64(-4.96705373128255180761e-09);
    const vmath_vf64 C3     = vmath_set1_f64(6.66666666666666629659e-01);
    const vmath_vf64 C5     = vmath_set1_f64(4.00000000000000022204e-01);
    const vmath_vf64 C7     = vmath_set1_f64(2.85714285714285698425e-01);
    const vmath_vf64 C9     = vmath_set1_f64(2.22222222222222209886e-01);
    const vmath_vf64 C11    = vmath_set1_f64(1.81818181818181823228e-01);
    const vmath_vf64 C13    = vmath_set1_f64(1.53846153846153854694e-01);
    const vmath_vf64 C15    = vmath_set1_f64(1.33333333333333331483e-01);
    const vmath_vf64 C17    = vmath_set1_f64(1.17647058823529410132e-01);
    const vmath_vf64 C19    = vmath_set1_f64(1.05263157894736836262e-01);
    const vmath_vf64 C21    = vmath_set1_f64(9.52380952380952328085e-02);
    const vmath_vf64 C23    = vmath_set1_f64(8.69565217391304323691e-02);

    vmath_vm64 m_sub = vmath_cmplt_f64(xs, v_min_norm);
    vmath_vf64 xn = vmath_sel_f64(m_sub, vmath_mul_f64(xs, v_2p54), xs);

    vmath_vu64 bits = vmath_as_u64(xn);
    vmath_vu64 adj = vmath_add_u64(bits, u_adj);
    vmath_vu64 exp_adj = vmath_and_u64(vmath_srli_u64(adj, 52), u_7ff);
    vmath_vu64 exp_bits = vmath_and_u64(vmath_srli_u64(bits, 52), u_7ff);
    vmath_vu64 step = vmath_sub_u64(exp_adj, exp_bits);
    vmath_vu64 k_sub = vmath_sel_u64(m_sub, vmath_set1_u64(54ULL), vmath_set1_u64(0ULL));
    vmath_vu64 k_u = vmath_sub_u64(vmath_sub_u64(exp_adj, u_3ff), k_sub);
    vmath_vf64 k = vmath_sub_f64(vmath_as_f64(vmath_add_u64(k_u, u_magic)), v_magic);

    vmath_vu64 m_bits = vmath_or_u64(vmath_and_u64(bits, u_mant), vmath_slli_u64(vmath_sub_u64(u_3ff, step), 52));
    vmath_vf64 f = vmath_sub_f64(vmath_as_f64(m_bits), v_one);

    vmath_vf64 d_hi = vmath_add_f64(f, v_two);
    vmath_vf64 d_lo = vmath_sub_f64(f, vmath_sub_f64(d_hi, v_two));
    vmath_vf64 s = vmath_div_f64(f, d_hi);
    vmath_vf64 cs = vmath_mul_f64(s, v_split);
    vmath_vf64 s_hi = vmath_sub_f64(cs, vmath_sub_f64(cs, s));
    vmath_vf64 s_lo = vmath_sub_f64(s, s_hi);
    vmath_vf64 cd = vmath_mul_f64(d_hi, v_split);
    vmath_vf64 dh_hi = vmath_sub_f64(cd, vmath_sub_f64(cd, d_hi));
    vmath_vf64 dh_lo = vmath_sub_f64(d_hi, dh_hi);
    vmath_vf64 rem = vmath_sub_f64(vmath_sub_f64(vmath_sub_f64(f, vmath_mul_f64(s_hi, dh_hi)),
                                                 vmath_mul_f64(s_hi, dh_lo)),
                                   vmath_add_f64(vmath_mul_f64(s_lo, d_hi), vmath_mul_f64(s, d_lo)));
    vmath_vf64 s_err = vmath_mul_f64(rem, vmath_mul_f64(vmath_sub_f64(v_one, s), v_half));
    vmath_vf64 s_corr = vmath_add_f64(s_lo, s_err);

    vmath_vf64 w = vmath_mul_f64(s, s);
    vmath_vf64 w_hi = vmath_mul_f64(s_hi, s_hi);
    vmath_vf64 w_lo = vmath_add_f64(vmath_mul_f64(s_lo, vmath_add_f64(s, s_hi)),
                                    vmath_mul_f64(vmath_mul_f64(s, v_two), s_err));
    vmath_vf64 cw = vmath_mul_f64(w_hi, v_split);
    vmath_vf64 wh_hi = vmath_sub_f64(cw, vmath_sub_f64(cw, w_hi));
    vmath_vf64 wh_lo = vmath_sub_f64(w_hi, wh_hi);
    vmath_vf64 sw_hi = vmath_mul_f64(s_hi, wh_hi);
    vmath_vf64 sw_lo = vmath_add_f64(vmath_mul_f64(s_hi, vmath_add_f64(wh_lo, w_lo)),
                                     vmath_mul_f64(s_corr, vmath_add_f64(w_hi, w_lo)));
    vmath_vf64 csw = vmath_mul_f64(sw_hi, v_split);
    vmath_vf64 swh_hi = vmath_sub_f64(csw, vmath_sub_f64(csw, sw_hi));
    vmath_vf64 swh_lo = vmath_sub_f64(sw_hi, swh_hi);
    vmath_vf64 t3_hi = vmath_mul_f64(swh_hi, C3_HI);
    vmath_vf64 t3_lo = vmath_add_f64(vmath_mul_f64(vmath_add_f64(swh_lo, sw_lo), C3),
                                     vmath_mul_f64(swh_hi, C3_LO));

    vmath_vf64 w2 = vmath_mul_f64(w, w);
    vmath_vf64 w4 = vmath_mul_f64(w2, w2);
    vmath_vf64 p5_8   = vmath_add_f64(vmath_add_f64(C5, vmath_mul_f64(w, C7)),
                                      vmath_mul_f64(w2, vmath_add_f64(C9, vmath_mul_f64(w, C11))));
    vmath_vf64 p9_12  = vmath_add_f64(vmath_add_f64(C13, vmath_mul_f64(w, C15)),
                                      vmath_mul_f64(w2, vmath_add_f64(C17, vmath_mul_f64(w, C19))));
    vmath_vf64 p13_14 = vmath_add_f64(C21, vmath_mul_f64(w, C23));
    vmath_vf64 p_tail = vmath_mul_f64(s, vmath_mul_f64(w2, vmath_add_f64(p5_8, vmath_mul_f64(w4, vmath_add_f64(p9_12, vmath_mul_f64(w4, p13_14))))));

    vmath_vf64 two_s_hi = vmath_mul_f64(s_hi, v_two);
    vmath_vf64 two_s_lo = vmath_mul_f64(s_corr, v_two);
    vmath_vf64 u_hi = vmath_add_f64(two_s_hi, t3_hi);
    vmath_vf64 u_lo = vmath_sub_f64(t3_hi, vmath_sub_f64(u_hi, two_s_hi));
    vmath_vf64 t = vmath_mul_f64(k, LN2_HI);
    vmath_vf64 sum_hi = vmath_add_f64(t, u_hi);
    vmath_vf64 sum_lo = vmath_add_f64(vmath_sub_f64(u_hi, vmath_sub_f64(sum_hi, t)),
                                      vmath_add_f64(vmath_add_f64(vmath_add_f64(vmath_mul_f64(k, LN2_LO), p_tail),
                                                                  vmath_add_f64(t3_lo, two_s_lo)),
                                                    u_lo));
    vmath_vf64 ln_full = vmath_add_f64(sum_hi, sum_lo);
    vmath_vf64 ln_rem = vmath_add_f64(vmath_sub_f64(sum_hi, ln_full), sum_lo);

    vmath_vf64 c_sp = vmath_mul_f64(ln_full, v_split);
    vmath_vf64 l_hi = vmath_sub_f64(c_sp, vmath_sub_f64(c_sp, ln_full));
    vmath_vf64 l_lo = vmath_add_f64(vmath_sub_f64(ln_full, l_hi), ln_rem);

    *p_hi_out = vmath_mul_f64(vmath_set1_f64(a_hi), l_hi);
    *p_lo_out = vmath_add_f64(vmath_mul_f64(vmath_set1_f64(a_lo), l_hi), vmath_mul_f64(vmath_set1_f64(a), l_lo));
}

VMATH_INLINE vmath_vf64 vmath_vec_pow_pos_a_f64(
    vmath_vf64 x_in, double a, double a_hi, double a_lo, int a_is_int, int a_is_odd
) {
    const vmath_vf64 v_zero = vmath_set1_f64(0.0);
    const vmath_vf64 v_one = vmath_set1_f64(1.0);
    (void)v_zero;
    const vmath_vf64 v_inf = vmath_set1_f64(INFINITY);
    const vmath_vf64 v_nan = vmath_set1_f64(NAN);

    vmath_vm64 m_nan = vmath_isnan_f64(x_in);
    vmath_vm64 m_neg = vmath_cmplt_f64(x_in, v_zero);
    vmath_vm64 m_zero = vmath_cmpeq_f64(x_in, v_zero);
    vmath_vm64 m_eq1 = vmath_cmpeq_f64(x_in, v_one);
    vmath_vf64 ax = vmath_abs_vf64(x_in);
    vmath_vm64 m_inf = vmath_cmpeq_f64(ax, v_inf);

    vmath_vm64 m_spec = vmath_or_m64(m_nan, vmath_or_m64(m_zero, vmath_or_m64(m_eq1, m_inf)));
    vmath_vf64 xs = vmath_sel_f64(m_spec, v_one, ax);

    vmath_vf64 p_hi, p_lo;
    vmath_vec_pow_ln_mul_f64(xs, a, a_hi, a_lo, &p_hi, &p_lo);
    vmath_vf64 res = vmath_vec_exp_hl_f64(p_hi, p_lo);

    if (a_is_int) {
        if (a_is_odd) {
            vmath_vu64 neg_sign = vmath_sel_u64(m_neg, vmath_set1_u64(0x8000000000000000ULL), vmath_set1_u64(0ULL));
            res = vmath_as_f64(vmath_or_u64(vmath_as_u64(res), neg_sign));
        }
    } else {
        res = vmath_sel_f64(m_neg, v_nan, res);
    }

    vmath_vf64 inf_res = (a_is_odd) ? vmath_sel_f64(m_neg, vmath_set1_f64(-INFINITY), v_inf) : v_inf;
    res = vmath_sel_f64(m_zero, v_zero, res);
    res = vmath_sel_f64(m_eq1, v_one, res);
    res = vmath_sel_f64(m_inf, inf_res, res);
    res = vmath_sel_f64(m_nan, v_nan, res);
    return res;
}

#endif /* !VMATH_ISA_SCALAR */

/* =========================================================================
   4. Public Contiguous Array Primitives (`f64` & `f32`)
   ========================================================================= */

#if defined(VMATH_ISA_AVX512)
#define VMATH_HYBRID_MAX_HI 16u
#elif defined(VMATH_ISA_AVX2)
#define VMATH_HYBRID_MAX_HI 24u
#elif defined(VMATH_ISA_NEON)
#define VMATH_HYBRID_MAX_HI 32u
#else
#define VMATH_HYBRID_MAX_HI 64u
#endif

/* Compute `e`-bit mask (`e <= 64`) where bit `j` is 1 iff `src[j] >= 64u`.
   Note: `mask == 0ULL` is mathematically identical to `bitwise_or(src[0..e)) < 64u`. */
VMATH_INLINE uint64_t vmath_ge64_mask_u32(const uint32_t *src, unsigned e) {
    unsigned i = 0u;
    uint64_t mask = 0ULL;
#if defined(VMATH_ISA_AVX512)
    const __m512i v64 = _mm512_set1_epi32(64);
    for (; i + 16u <= e; i += 16u) {
        __mmask16 m = _mm512_cmpge_epu32_mask(_mm512_loadu_si512((const void *)(src + i)), v64);
        mask |= ((uint64_t)(uint16_t)m << i);
    }
#elif defined(VMATH_ISA_AVX2)
    const __m256i v_not63 = _mm256_set1_epi32((int)0xFFFFFFC0u);
    const __m256i v0 = _mm256_setzero_si256();
    for (; i + 8u <= e; i += 8u) {
        __m256i v = _mm256_loadu_si256((const __m256i *)(src + i));
        __m256i eq0 = _mm256_cmpeq_epi32(_mm256_and_si256(v, v_not63), v0);
        uint32_t m8 = ((uint32_t)_mm256_movemask_ps(_mm256_castsi256_ps(eq0)) ^ 0xFFu) & 0xFFu;
        mask |= ((uint64_t)m8 << i);
    }
#elif defined(VMATH_ISA_NEON)
    const uint32x4_t v64 = vdupq_n_u32(64u);
    const uint32x4_t bit4 = {1u, 2u, 4u, 8u};
    for (; i + 4u <= e; i += 4u) {
        uint32x4_t m = vandq_u32(vcgeq_u32(vld1q_u32(src + i), v64), bit4);
        mask |= ((uint64_t)vaddvq_u32(m) << i);
    }
#endif
    for (; i < e; i++) {
        mask |= ((uint64_t)(src[i] >= 64u) << i);
    }
    return mask;
}

VMATH_INLINE uint32_t vmath_or_u32(const uint32_t *src, size_t n) {
    size_t i = 0u;
    uint32_t acc = 0u;
#if defined(VMATH_ISA_AVX512)
    __m512i vacc = _mm512_setzero_si512();
    for (; i + 16u <= n; i += 16u) {
        vacc = _mm512_or_si512(vacc, _mm512_loadu_si512((const void *)(src + i)));
    }
    acc = (uint32_t)_mm512_reduce_or_epi32(vacc);
#elif defined(VMATH_ISA_AVX2)
    __m256i vacc = _mm256_setzero_si256();
    for (; i + 8u <= n; i += 8u) {
        vacc = _mm256_or_si256(vacc, _mm256_loadu_si256((const __m256i *)(src + i)));
    }
    __m128i lo = _mm256_castsi256_si128(vacc);
    __m128i hi = _mm256_extracti128_si256(vacc, 1);
    __m128i m = _mm_or_si128(lo, hi);
    m = _mm_or_si128(m, _mm_srli_si128(m, 8));
    m = _mm_or_si128(m, _mm_srli_si128(m, 4));
    acc = (uint32_t)_mm_cvtsi128_si32(m);
#elif defined(VMATH_ISA_NEON)
    uint32x4_t vacc = vdupq_n_u32(0u);
    for (; i + 4u <= n; i += 4u) {
        vacc = vorrq_u32(vacc, vld1q_u32(src + i));
    }
    uint32x2_t p = vorr_u32(vget_low_u32(vacc), vget_high_u32(vacc));
    acc = vget_lane_u32(vpmax_u32(p, p), 0) | vget_lane_u32(p, 0) | vget_lane_u32(p, 1);
#endif
    for (; i < n; i++) acc |= src[i];
    return acc;
}

VMATH_INLINE void vmath_u32_to_f64(const uint32_t *src, double *dst, size_t n) {
    size_t i = 0u;
#if !defined(VMATH_ISA_SCALAR)
    for (; i + VMATH_VL64 <= n; i += VMATH_VL64) {
        vmath_store_f64(dst + i, vmath_load_u32_f64(src + i));
    }
#endif
    for (; i < n; i++) dst[i] = (double)src[i];
}

VMATH_INLINE void vmath_f64_to_f32(const double *src, float *dst, size_t n) {
    size_t i = 0u;
#if !defined(VMATH_ISA_SCALAR)
    for (; i + VMATH_VL64 <= n; i += VMATH_VL64) {
        vmath_store_f64_to_f32(dst + i, vmath_load_f64(src + i));
    }
#endif
    for (; i < n; i++) dst[i] = (float)src[i];
}

VMATH_INLINE void vmath_scale_f64(double *dst, double s, size_t n) {
    size_t i = 0u;
#if !defined(VMATH_ISA_SCALAR)
    vmath_vf64 vs = vmath_set1_f64(s);
    for (; i + VMATH_VL64 <= n; i += VMATH_VL64) {
        vmath_store_f64(dst + i, vmath_mul_f64(vmath_load_f64(dst + i), vs));
    }
#endif
    for (; i < n; i++) dst[i] *= s;
}

VMATH_INLINE void vmath_log1p_f64(const double *src, double *dst, size_t n) {
    size_t i = 0u;
#if !defined(VMATH_ISA_SCALAR)
    const vmath_vu64 u_zero = vmath_set1_u64(0ULL);
    const vmath_vu64 u_lim = vmath_set1_u64(0x432FFFFFFFFFFFFFULL);
    for (; i + 2u * VMATH_VL64 <= n; i += 2u * VMATH_VL64) {
        vmath_vf64 x0 = vmath_load_f64(src + i);
        vmath_vf64 x1 = vmath_load_f64(src + i + VMATH_VL64);
        vmath_vu64 b0 = vmath_as_u64(x0);
        vmath_vu64 b1 = vmath_as_u64(x1);
        vmath_vm64 out0 = vmath_or_m64(vmath_cmplt_i64(b0, u_zero), vmath_cmpgt_i64(b0, u_lim));
        vmath_vm64 out1 = vmath_or_m64(vmath_cmplt_i64(b1, u_zero), vmath_cmpgt_i64(b1, u_lim));
        if (!vmath_any_m64(vmath_or_m64(out0, out1))) {
            vmath_store_f64(dst + i, vmath_vec_log1p_nonneg_f64(x0));
            vmath_store_f64(dst + i + VMATH_VL64, vmath_vec_log1p_nonneg_f64(x1));
        } else {
            vmath_store_f64(dst + i, vmath_vec_log1p_f64(x0));
            vmath_store_f64(dst + i + VMATH_VL64, vmath_vec_log1p_f64(x1));
        }
    }
    for (; i + VMATH_VL64 <= n; i += VMATH_VL64) {
        vmath_store_f64(dst + i, vmath_vec_log1p_f64(vmath_load_f64(src + i)));
    }
#endif
    for (; i < n; i++) dst[i] = vmath_scalar_log1p_f64(src[i]);
}

/* Single-pass register-fused `u32 -> scale -> log1p -> post_mul -> vt` for canonical genomics pipelines. */
#if !defined(VMATH_ISA_SCALAR)
#define VMATH_SCALE_LOG1P_SIMD_BODY(IS_F64, VSTORE_FN)                                                        \
    double eff = has_s2 ? (row_scale * scale2) : row_scale;                                                   \
    int fast_nonneg = (vmath_f64_to_u64(row_scale) < 0x7CB0000000000000ULL) &&                                \
                      (!has_s2 || ((vmath_f64_to_u64(scale2) < 0x7FF0000000000000ULL) &&                      \
                                   ((vmath_f64_to_u64(row_scale) >> 52) +                                     \
                                    (vmath_f64_to_u64(scale2) >> 52) <= 2064ULL))) &&                         \
                      (eff < 1048576.0);                                                                      \
    if ((vt_mode == 0 || vt_mode == 1) && fast_nonneg) {                                                      \
        const int has_s1 = (row_scale != 1.0);                                                                \
        const int has_lm = (log_mul != 1.0);                                                                  \
        const vmath_vf64 vs1 = vmath_set1_f64(row_scale);                                                     \
        const vmath_vf64 vs2 = vmath_set1_f64(scale2);                                                        \
        const vmath_vf64 vlm = vmath_set1_f64(log_mul);                                                       \
        const vmath_vf64 vrm = vmath_set1_f64(r_mul);                                                         \
        const vmath_vf64 v0 = vmath_set1_f64(0.0);                                                            \
        for (; i + 2u * VMATH_VL64 <= n; i += 2u * VMATH_VL64) {                                              \
            vmath_vf64 a0 = vmath_load_u32_f64(xs + i);                                                       \
            vmath_vf64 a1 = vmath_load_u32_f64(xs + i + VMATH_VL64);                                          \
            if (has_s1) { a0 = vmath_mul_f64(a0, vs1); a1 = vmath_mul_f64(a1, vs1); }                         \
            if (has_s2) { a0 = vmath_mul_f64(a0, vs2); a1 = vmath_mul_f64(a1, vs2); }                         \
            a0 = vmath_vec_log1p_nonneg_f64(a0);                                                              \
            a1 = vmath_vec_log1p_nonneg_f64(a1);                                                              \
            if (has_lm) { a0 = vmath_mul_f64(a0, vlm); a1 = vmath_mul_f64(a1, vlm); }                         \
            if (has_post_r2) { a0 = vmath_mul_f64(a0, vrm); a1 = vmath_mul_f64(a1, vrm); }                    \
            if (vt_mode == 1) {                                                                               \
                a0 = vmath_roundtrip_f32_f64(a0);                                                             \
                a1 = vmath_roundtrip_f32_f64(a1);                                                             \
            }                                                                                                 \
            a0 = vmath_sel_f64(vmath_cmpeq_f64(a0, v0), v0, a0);                                              \
            a1 = vmath_sel_f64(vmath_cmpeq_f64(a1, v0), v0, a1);                                              \
            VSTORE_FN(dst + i, a0);                                                                           \
            VSTORE_FN(dst + i + VMATH_VL64, a1);                                                              \
        }                                                                                                     \
        for (; i + VMATH_VL64 <= n; i += VMATH_VL64) {                                                        \
            vmath_vf64 a0 = vmath_load_u32_f64(xs + i);                                                       \
            if (has_s1) a0 = vmath_mul_f64(a0, vs1);                                                          \
            if (has_s2) a0 = vmath_mul_f64(a0, vs2);                                                          \
            a0 = vmath_vec_log1p_nonneg_f64(a0);                                                              \
            if (has_lm) a0 = vmath_mul_f64(a0, vlm);                                                          \
            if (has_post_r2) a0 = vmath_mul_f64(a0, vrm);                                                     \
            if (vt_mode == 1) a0 = vmath_roundtrip_f32_f64(a0);                                               \
            a0 = vmath_sel_f64(vmath_cmpeq_f64(a0, v0), v0, a0);                                              \
            VSTORE_FN(dst + i, a0);                                                                           \
        }                                                                                                     \
    } else if (vt_mode == 0 || vt_mode == 1) {                                                                \
        const int has_s1 = (row_scale != 1.0);                                                                \
        const int has_lm = (log_mul != 1.0);                                                                  \
        const vmath_vf64 vs1 = vmath_set1_f64(row_scale);                                                     \
        const vmath_vf64 vs2 = vmath_set1_f64(scale2);                                                        \
        const vmath_vf64 vlm = vmath_set1_f64(log_mul);                                                       \
        const vmath_vf64 vrm = vmath_set1_f64(r_mul);                                                         \
        const vmath_vf64 v0 = vmath_set1_f64(0.0);                                                            \
        for (; i + VMATH_VL64 <= n; i += VMATH_VL64) {                                                        \
            vmath_vf64 a0 = vmath_load_u32_f64(xs + i);                                                       \
            if (has_s1) a0 = vmath_mul_f64(a0, vs1);                                                          \
            if (has_s2) a0 = vmath_mul_f64(a0, vs2);                                                          \
            a0 = vmath_vec_log1p_f64(a0);                                                                     \
            if (has_lm) a0 = vmath_mul_f64(a0, vlm);                                                          \
            if (has_post_r2) a0 = vmath_mul_f64(a0, vrm);                                                     \
            if (vt_mode == 1) a0 = vmath_roundtrip_f32_f64(a0);                                               \
            a0 = vmath_sel_f64(vmath_cmpeq_f64(a0, v0), v0, a0);                                              \
            VSTORE_FN(dst + i, a0);                                                                           \
        }                                                                                                     \
    }
#else
#define VMATH_SCALE_LOG1P_SIMD_BODY(IS_F64, VSTORE_FN) ((void)0)
#endif

#define VMATH_DEF_SCALE_LOG1P_U32(FNAME, DST_T, IS_F64, VSTORE_FN)                                            \
VMATH_INLINE void FNAME(                                                                                      \
    const uint32_t *xs, DST_T *dst, size_t n,                                                                 \
    double row_scale, int has_s2, double scale2,                                                              \
    double log_mul, int has_post_r2, double r_mul, int vt_mode                                                \
) {                                                                                                           \
    size_t i = 0u;                                                                                            \
    VMATH_SCALE_LOG1P_SIMD_BODY(IS_F64, VSTORE_FN);                                                           \
    for (; i < n; i++) {                                                                                      \
        double scaled = (double)xs[i] * row_scale;                                                            \
        if (has_s2) scaled *= scale2;                                                                         \
        double v = vmath_scalar_log1p_f64(scaled) * log_mul;                                                  \
        if (has_post_r2) v *= r_mul;                                                                          \
        if (vt_mode == 1) v = (double)(float)v;                                                               \
        else if (vt_mode == 2) v = trunc(v);                                                                  \
        else if (vt_mode == 3) v = (v != 0.0) ? 1.0 : 0.0;                                                    \
        dst[i] = (DST_T)((v == 0.0) ? 0.0 : v);                                                               \
    }                                                                                                         \
}

VMATH_DEF_SCALE_LOG1P_U32(vmath_scale_log1p_u32_f64, double, 1, vmath_store_f64)
VMATH_DEF_SCALE_LOG1P_U32(vmath_scale_log1p_u32_f32, float, 0, vmath_store_f64_to_f32)
#undef VMATH_DEF_SCALE_LOG1P_U32
#undef VMATH_SCALE_LOG1P_SIMD_BODY

VMATH_INLINE void vmath_log1p_f32(const float *src, float *dst, size_t n) {
    for (size_t i = 0u; i < n; i++) dst[i] = vmath_scalar_log1p_f32(src[i]);
}

VMATH_INLINE void vmath_expm1_f64(const double *src, double *dst, size_t n) {
    size_t i = 0u;
#if !defined(VMATH_ISA_SCALAR)
    for (; i + 2u * VMATH_VL64 <= n; i += 2u * VMATH_VL64) {
        vmath_vf64 x0 = vmath_load_f64(src + i);
        vmath_vf64 x1 = vmath_load_f64(src + i + VMATH_VL64);
        vmath_store_f64(dst + i, vmath_vec_expm1_f64(x0));
        vmath_store_f64(dst + i + VMATH_VL64, vmath_vec_expm1_f64(x1));
    }
    for (; i + VMATH_VL64 <= n; i += VMATH_VL64) {
        vmath_store_f64(dst + i, vmath_vec_expm1_f64(vmath_load_f64(src + i)));
    }
#endif
    for (; i < n; i++) dst[i] = vmath_scalar_expm1_f64(src[i]);
}

VMATH_INLINE void vmath_expm1_f32(const float *src, float *dst, size_t n) {
    for (size_t i = 0u; i < n; i++) dst[i] = vmath_scalar_expm1_f32(src[i]);
}

VMATH_INLINE void vmath_asinh_f64(const double *src, double *dst, size_t n) {
    size_t i = 0u;
#if !defined(VMATH_ISA_SCALAR)
    const vmath_vf64 v_one = vmath_set1_f64(1.0);
    const vmath_vu64 u_big_m1 = vmath_set1_u64(0x41AFFFFFFFFFFFFFULL); /* < 2^28 (0x41B0000000000000) */
    const vmath_vu64 u_sign = vmath_set1_u64(0x8000000000000000ULL);

    for (; i + 2u * VMATH_VL64 <= n; i += 2u * VMATH_VL64) {
        vmath_vf64 x0 = vmath_load_f64(src + i);
        vmath_vf64 x1 = vmath_load_f64(src + i + VMATH_VL64);
        vmath_vf64 ax0 = vmath_abs_vf64(x0);
        vmath_vf64 ax1 = vmath_abs_vf64(x1);
        /* Fast normal domain: all lanes finite with `|x| < 2^28` (true on ~100% of biological inputs!) */
        if (!vmath_any_m64(vmath_or_m64(vmath_cmpgt_i64(vmath_as_u64(ax0), u_big_m1),
                                        vmath_cmpgt_i64(vmath_as_u64(ax1), u_big_m1)))) {
            vmath_vu64 s0 = vmath_and_u64(vmath_as_u64(x0), u_sign);
            vmath_vu64 s1 = vmath_and_u64(vmath_as_u64(x1), u_sign);
            vmath_vf64 ax2_0 = vmath_mul_f64(ax0, ax0);
            vmath_vf64 ax2_1 = vmath_mul_f64(ax1, ax1);
            vmath_vf64 d0 = vmath_add_f64(v_one, vmath_sqrt_vf64(vmath_add_f64(v_one, ax2_0)));
            vmath_vf64 d1 = vmath_add_f64(v_one, vmath_sqrt_vf64(vmath_add_f64(v_one, ax2_1)));
            vmath_vf64 t0 = vmath_add_f64(ax0, vmath_div_f64(ax2_0, d0));
            vmath_vf64 t1 = vmath_add_f64(ax1, vmath_div_f64(ax2_1, d1));
            vmath_vf64 y0 = vmath_vec_log1p_nonneg_f64(t0);
            vmath_vf64 y1 = vmath_vec_log1p_nonneg_f64(t1);
            vmath_store_f64(dst + i, vmath_as_f64(vmath_or_u64(vmath_as_u64(y0), s0)));
            vmath_store_f64(dst + i + VMATH_VL64, vmath_as_f64(vmath_or_u64(vmath_as_u64(y1), s1)));
        } else {
            vmath_store_f64(dst + i, vmath_vec_asinh_f64(x0));
            vmath_store_f64(dst + i + VMATH_VL64, vmath_vec_asinh_f64(x1));
        }
    }
    for (; i + VMATH_VL64 <= n; i += VMATH_VL64) {
        vmath_store_f64(dst + i, vmath_vec_asinh_f64(vmath_load_f64(src + i)));
    }
#endif
    for (; i < n; i++) dst[i] = vmath_scalar_asinh_f64(src[i]);
}

VMATH_INLINE void vmath_asinh_f32(const float *src, float *dst, size_t n) {
    for (size_t i = 0u; i < n; i++) dst[i] = vmath_scalar_asinh_f32(src[i]);
}

VMATH_INLINE void vmath_sqrt_f64(const double *src, double *dst, size_t n) {
    size_t i = 0u;
#if !defined(VMATH_ISA_SCALAR)
    for (; i + VMATH_VL64 <= n; i += VMATH_VL64) {
        vmath_store_f64(dst + i, vmath_sqrt_vf64(vmath_load_f64(src + i)));
    }
#endif
    for (; i < n; i++) dst[i] = sqrt(src[i]);
}

VMATH_INLINE void vmath_sqrt_f32(const float *src, float *dst, size_t n) {
    for (size_t i = 0u; i < n; i++) dst[i] = sqrtf(src[i]);
}

VMATH_INLINE void vmath_pow_f64(const double *src, double *dst, double a, size_t n) {
    if (a == 1.0) {
        if (src != dst) memcpy(dst, src, sizeof(double) * n);
        return;
    }
    if (a == 2.0) {
        size_t i = 0u;
#if !defined(VMATH_ISA_SCALAR)
        for (; i + VMATH_VL64 <= n; i += VMATH_VL64) {
            vmath_vf64 v = vmath_load_f64(src + i);
            vmath_store_f64(dst + i, vmath_mul_f64(v, v));
        }
#endif
        for (; i < n; i++) { double v = src[i]; dst[i] = v * v; }
        return;
    }
    if (a == 0.5) {
        vmath_sqrt_f64(src, dst, n);
        return;
    }
    if (a == 0.25) {
        size_t i = 0u;
#if !defined(VMATH_ISA_SCALAR)
        for (; i + VMATH_VL64 <= n; i += VMATH_VL64) {
            vmath_store_f64(dst + i, vmath_sqrt_vf64(vmath_sqrt_vf64(vmath_load_f64(src + i))));
        }
#endif
        for (; i < n; i++) dst[i] = sqrt(sqrt(src[i]));
        return;
    }
    if (isnan(a) || a <= 0.0 || isinf(a)) {
        for (size_t i = 0u; i < n; i++) dst[i] = vmath_scalar_pow_f64(src[i], a);
        return;
    }

    size_t i = 0u;
#if !defined(VMATH_ISA_SCALAR)
    double a_hi, a_lo;
    vmath_split26_f64(a, &a_hi, &a_lo);
    double fa = floor(a);
    int a_is_int = (fa == a);
    int a_is_odd = a_is_int && (a < 9007199254740992.0) && (((int64_t)fa & 1) != 0);
    for (; i + VMATH_VL64 <= n; i += VMATH_VL64) {
        vmath_store_f64(dst + i, vmath_vec_pow_pos_a_f64(vmath_load_f64(src + i), a, a_hi, a_lo, a_is_int, a_is_odd));
    }
#endif
    for (; i < n; i++) dst[i] = vmath_scalar_pow_f64(src[i], a);
}

VMATH_INLINE void vmath_pow_f32(const float *src, float *dst, float a, size_t n) {
    for (size_t i = 0u; i < n; i++) dst[i] = vmath_scalar_pow_f32(src[i], a);
}

VMATH_INLINE void vmath_clip_f64(const double *src, double *dst, double lo, double hi, size_t n) {
    size_t i = 0u;
#if !defined(VMATH_ISA_SCALAR)
    vmath_vf64 vlo = vmath_set1_f64(lo);
    vmath_vf64 vhi = vmath_set1_f64(hi);
    for (; i + VMATH_VL64 <= n; i += VMATH_VL64) {
        vmath_vf64 v = vmath_load_f64(src + i);
#if defined(SSCM_CANARY_BUG_3) && defined(VMATH_ISA_AVX2)
        v = _mm256_min_pd(_mm256_max_pd(v, vlo), vhi);
#else
        v = vmath_sel_f64(vmath_cmplt_f64(v, vlo), vlo, v);
        v = vmath_sel_f64(vmath_cmpgt_f64(v, vhi), vhi, v);
#endif
        vmath_store_f64(dst + i, v);
    }
#endif
    for (; i < n; i++) {
        double v = src[i];
        if (v < lo) v = lo;
        if (v > hi) v = hi;
        dst[i] = v;
    }
}

VMATH_INLINE void vmath_gt_f64(const double *src, double *dst, double thr, size_t n) {
    size_t i = 0u;
#if !defined(VMATH_ISA_SCALAR)
    vmath_vf64 vt = vmath_set1_f64(thr);
    vmath_vf64 v1 = vmath_set1_f64(1.0);
    vmath_vf64 v0 = vmath_set1_f64(0.0);
    for (; i + VMATH_VL64 <= n; i += VMATH_VL64) {
        vmath_store_f64(dst + i, vmath_sel_f64(vmath_cmpgt_f64(vmath_load_f64(src + i), vt), v1, v0));
    }
#endif
    for (; i < n; i++) dst[i] = (src[i] > thr) ? 1.0 : 0.0;
}

VMATH_INLINE void vmath_abs_f64(const double *src, double *dst, size_t n) {
    size_t i = 0u;
#if !defined(VMATH_ISA_SCALAR)
    for (; i + VMATH_VL64 <= n; i += VMATH_VL64) {
        vmath_store_f64(dst + i, vmath_abs_vf64(vmath_load_f64(src + i)));
    }
#endif
    for (; i < n; i++) dst[i] = fabs(src[i]);
}

VMATH_INLINE void vmath_sign_f64(const double *src, double *dst, size_t n) {
    size_t i = 0u;
#if !defined(VMATH_ISA_SCALAR)
    vmath_vf64 v0 = vmath_set1_f64(0.0);
    vmath_vf64 v1 = vmath_set1_f64(1.0);
    vmath_vf64 vn1 = vmath_set1_f64(-1.0);
    for (; i + VMATH_VL64 <= n; i += VMATH_VL64) {
        vmath_vf64 v = vmath_load_f64(src + i);
        vmath_vf64 r = vmath_sel_f64(vmath_cmpgt_f64(v, v0), v1, vmath_sel_f64(vmath_cmplt_f64(v, v0), vn1, v0));
        vmath_store_f64(dst + i, r);
    }
#endif
    for (; i < n; i++) {
        double v = src[i];
        dst[i] = (v > 0.0) ? 1.0 : ((v < 0.0) ? -1.0 : 0.0);
    }
}

VMATH_INLINE void vmath_floor_f64(const double *src, double *dst, size_t n) {
    size_t i = 0u;
#if !defined(VMATH_ISA_SCALAR)
    for (; i + VMATH_VL64 <= n; i += VMATH_VL64) {
        vmath_store_f64(dst + i, vmath_floor_vf64(vmath_load_f64(src + i)));
    }
#endif
    for (; i < n; i++) dst[i] = floor(src[i]);
}

VMATH_INLINE void vmath_ceil_f64(const double *src, double *dst, size_t n) {
    size_t i = 0u;
#if !defined(VMATH_ISA_SCALAR)
    for (; i + VMATH_VL64 <= n; i += VMATH_VL64) {
        vmath_store_f64(dst + i, vmath_ceil_vf64(vmath_load_f64(src + i)));
    }
#endif
    for (; i < n; i++) dst[i] = ceil(src[i]);
}

VMATH_INLINE void vmath_rint_f64(const double *src, double *dst, size_t n) {
    size_t i = 0u;
#if !defined(VMATH_ISA_SCALAR)
    for (; i + VMATH_VL64 <= n; i += VMATH_VL64) {
        vmath_store_f64(dst + i, vmath_rint_vf64(vmath_load_f64(src + i)));
    }
#endif
    for (; i < n; i++) dst[i] = rint(src[i]);
}

VMATH_INLINE void vmath_trunc_f64(const double *src, double *dst, size_t n) {
    size_t i = 0u;
#if !defined(VMATH_ISA_SCALAR)
    for (; i + VMATH_VL64 <= n; i += VMATH_VL64) {
        vmath_store_f64(dst + i, vmath_trunc_vf64(vmath_load_f64(src + i)));
    }
#endif
    for (; i < n; i++) dst[i] = trunc(src[i]);
}

/* Branchless canonicalization `-0.0 -> +0.0` (and optional `vt` cast: 1=F32, 2=INT, 3=BOOL, else F64). */
VMATH_INLINE void vmath_finish_vt_f64(double *dst, int vt_mode, size_t n) {
    size_t i = 0u;
    if (vt_mode == 1) { /* F32 roundtrip + canonicalize -0.0 */
#if !defined(VMATH_ISA_SCALAR)
        vmath_vf64 v0 = vmath_set1_f64(0.0);
        for (; i + VMATH_VL64 <= n; i += VMATH_VL64) {
            vmath_vf64 v = vmath_roundtrip_f32_f64(vmath_load_f64(dst + i));
            v = vmath_sel_f64(vmath_cmpeq_f64(v, v0), v0, v);
            vmath_store_f64(dst + i, v);
        }
#endif
        for (; i < n; i++) {
            double v = (double)(float)dst[i];
            dst[i] = (v == 0.0) ? 0.0 : v;
        }
        return;
    }
    if (vt_mode == 2) { /* INT trunc + canonicalize -0.0 */
#if !defined(VMATH_ISA_SCALAR)
        vmath_vf64 v0 = vmath_set1_f64(0.0);
        for (; i + VMATH_VL64 <= n; i += VMATH_VL64) {
            vmath_vf64 v = vmath_trunc_vf64(vmath_load_f64(dst + i));
            v = vmath_sel_f64(vmath_cmpeq_f64(v, v0), v0, v);
            vmath_store_f64(dst + i, v);
        }
#endif
        for (; i < n; i++) {
            double v = trunc(dst[i]);
            dst[i] = (v == 0.0) ? 0.0 : v;
        }
        return;
    }
    if (vt_mode == 3) { /* BOOL (v != 0.0; note NaN != 0.0 is 1.0 in C!) */
        for (; i < n; i++) dst[i] = (dst[i] != 0.0) ? 1.0 : 0.0;
        return;
    }
#if !defined(VMATH_ISA_SCALAR)
    vmath_vf64 v0 = vmath_set1_f64(0.0);
    for (; i + VMATH_VL64 <= n; i += VMATH_VL64) {
        vmath_vf64 v = vmath_load_f64(dst + i);
        vmath_store_f64(dst + i, vmath_sel_f64(vmath_cmpeq_f64(v, v0), v0, v));
    }
#endif
    for (; i < n; i++) {
        double v = dst[i];
        dst[i] = (v == 0.0) ? 0.0 : v;
    }
}

/* =========================================================================
   5. Zero-Gap Compositional Stage-1 / Stage-2 Verification Seams (`Alive2`)
   ========================================================================= */

#ifdef SSCM_VERIFY_VMATH_SEAMS

#if defined(__clang__)
#define VMATH_SEAM_UNROLL _Pragma("clang loop unroll(full)")
#else
#define VMATH_SEAM_UNROLL
#endif

/* 5.1 log1p_f64:
 *   (a) Fast-nonneg 2*VL guard (0 FP ops: proves !vmath_any_m64(out0 | out1) <==> all 2*VL lanes in [+0.0, 2^52))
 *   (b) General range reduction & special-value masks (SIMD vs Scalar over all 2^64 doubles)
 *   (c) Fast-nonneg range reduction (SIMD vs Scalar; CBMC+Bitwuzla proves nonneg == general on [+0.0, 2^52))
 *   (d) Rational/Estrin polynomial & compensated reconstruction (SIMD vs Scalar).
 */
VMATH_INLINE int vmath_log1p_fast_guard_2vl_f64(const double *src, size_t n_blocks_2vl) {
    int all_fast = 1;
#if !defined(VMATH_ISA_SCALAR)
    const vmath_vu64 u_zero = vmath_set1_u64(0ULL);
    const vmath_vu64 u_lim = vmath_set1_u64(0x432FFFFFFFFFFFFFULL);
    VMATH_SEAM_UNROLL for (size_t b = 0u; b < n_blocks_2vl; b++) {
        size_t i = b * 2u * VMATH_VL64;
        vmath_vu64 b0 = vmath_as_u64(vmath_load_f64(src + i));
        vmath_vu64 b1 = vmath_as_u64(vmath_load_f64(src + i + VMATH_VL64));
        vmath_vm64 out0 = vmath_or_m64(vmath_cmplt_i64(b0, u_zero), vmath_cmpgt_i64(b0, u_lim));
        vmath_vm64 out1 = vmath_or_m64(vmath_cmplt_i64(b1, u_zero), vmath_cmpgt_i64(b1, u_lim));
        if (vmath_any_m64(vmath_or_m64(out0, out1))) all_fast = 0;
    }
#else
    VMATH_SEAM_UNROLL for (size_t i = 0u; i < n_blocks_2vl * 16u; i++) {
        int64_t sb = (int64_t)vmath_f64_to_u64(src[i]);
        if (sb < 0 || sb > (int64_t)0x432FFFFFFFFFFFFFULL) all_fast = 0;
    }
#endif
    return all_fast;
}

VMATH_INLINE void vmath_log1p_gen_reduce_array_f64(
    const double *src, double poly_tok,
    double *out_tok, double *out_f, double *out_k, double *out_craw, double *out_sc,
    size_t n
) {
    size_t i = 0u;
#if !defined(VMATH_ISA_SCALAR)
    const vmath_vf64 v_tok = vmath_set1_f64(poly_tok);
    VMATH_SEAM_UNROLL for (; i + VMATH_VL64 <= n; i += VMATH_VL64) {
        vmath_vm64 ms;
        vmath_vf64 vs, f, k, cr, sc;
        vmath_vec_log1p_reduce_f64(vmath_load_f64(src + i), &ms, &vs, &f, &k, &cr, &sc);
        vmath_store_f64(out_tok + i, vmath_sel_f64(ms, vs, v_tok));
        vmath_store_f64(out_f + i, f);
        vmath_store_f64(out_k + i, k);
        vmath_store_f64(out_craw + i, cr);
        vmath_store_f64(out_sc + i, sc);
    }
#endif
    VMATH_SEAM_UNROLL for (; i < n; i++) {
        int is_spec;
        double spec_val, f, k, cr, sc;
        vmath_scalar_log1p_reduce_f64(src[i], &is_spec, &spec_val, &f, &k, &cr, &sc);
        out_tok[i] = is_spec ? spec_val : poly_tok;
        out_f[i] = f;
        out_k[i] = k;
        out_craw[i] = cr;
        out_sc[i] = sc;
    }
}

VMATH_INLINE void vmath_log1p_nonneg_reduce_array_f64(
    const double *src,
    double *out_f, double *out_k, double *out_craw, double *out_sc,
    size_t n
) {
    size_t i = 0u;
#if !defined(VMATH_ISA_SCALAR)
    VMATH_SEAM_UNROLL for (; i + VMATH_VL64 <= n; i += VMATH_VL64) {
        vmath_vf64 f, k, cr, sc;
        vmath_vec_log1p_nonneg_reduce_f64(vmath_load_f64(src + i), &f, &k, &cr, &sc);
        vmath_store_f64(out_f + i, f);
        vmath_store_f64(out_k + i, k);
        vmath_store_f64(out_craw + i, cr);
        vmath_store_f64(out_sc + i, sc);
    }
#endif
    VMATH_SEAM_UNROLL for (; i < n; i++) {
        vmath_scalar_log1p_nonneg_reduce_f64(src[i], &out_f[i], &out_k[i], &out_craw[i], &out_sc[i]);
    }
}

VMATH_INLINE void vmath_log1p_poly_array_f64(
    const double *f, const double *k, const double *c_raw_m, const double *sc_scale,
    double *dst, size_t n
) {
    size_t i = 0u;
#if !defined(VMATH_ISA_SCALAR)
    VMATH_SEAM_UNROLL for (; i + VMATH_VL64 <= n; i += VMATH_VL64) {
        vmath_store_f64(dst + i, vmath_vec_log1p_poly_f64(
            vmath_load_f64(f + i), vmath_load_f64(k + i),
            vmath_load_f64(c_raw_m + i), vmath_load_f64(sc_scale + i)));
    }
#endif
    VMATH_SEAM_UNROLL for (; i < n; i++) {
        dst[i] = vmath_scalar_log1p_poly_f64(f[i], k[i], c_raw_m[i], sc_scale[i]);
    }
}

/* 5.2 expm1_f64 Stage 1 (special-case masks & xc clamping, 0 FP ALU ops) & Stage 2 (core). */
VMATH_INLINE void vmath_expm1_stage1_array_f64(
    const double *src, double core_tok, double *out_tok, double *out_xc, size_t n
) {
    size_t i = 0u;
#if !defined(VMATH_ISA_SCALAR)
    const vmath_vf64 v_zero = vmath_set1_f64(0.0);
    const vmath_vf64 v_neg1 = vmath_set1_f64(-1.0);
    const vmath_vf64 v_inf = vmath_set1_f64(INFINITY);
    const vmath_vf64 lo_b = vmath_set1_f64(-38.0);
    const vmath_vf64 hi_b = vmath_set1_f64(709.78271289338397);
    const vmath_vf64 udf_b = vmath_set1_f64(-37.42994775023705);
    const vmath_vf64 v_tok = vmath_set1_f64(core_tok);
    for (; i + VMATH_VL64 <= n; i += VMATH_VL64) {
        vmath_vf64 x = vmath_load_f64(src + i);
        vmath_vm64 m_nan = vmath_isnan_f64(x);
        vmath_vm64 m_ovf = vmath_cmpgt_f64(x, hi_b);
        vmath_vm64 m_udf = vmath_cmple_f64(x, udf_b);
        vmath_vm64 m_zero = vmath_cmpeq_f64(x, v_zero);
        vmath_vm64 m_spec = vmath_or_m64(m_nan, vmath_or_m64(m_ovf, vmath_or_m64(m_udf, m_zero)));
        vmath_vf64 xs = vmath_sel_f64(m_nan, v_zero, x);
        vmath_vf64 xc = vmath_sel_f64(vmath_cmplt_f64(xs, lo_b), lo_b,
                                      vmath_sel_f64(vmath_cmpgt_f64(xs, hi_b), hi_b, xs));
        vmath_vf64 res = v_tok;
        res = vmath_sel_f64(m_zero, x, res);
        res = vmath_sel_f64(m_udf, v_neg1, res);
        res = vmath_sel_f64(m_ovf, v_inf, res);
        res = vmath_sel_f64(m_nan, x, res);
        vmath_store_f64(out_tok + i, res);
        vmath_store_f64(out_xc + i, vmath_sel_f64(m_spec, v_zero, xc));
    }
#endif
    for (; i < n; i++) {
        double x = src[i];
        if (isnan(x)) { out_tok[i] = x; out_xc[i] = 0.0; }
        else if (x > 709.78271289338397) { out_tok[i] = INFINITY; out_xc[i] = 0.0; }
        else if (x <= -37.42994775023705) { out_tok[i] = -1.0; out_xc[i] = 0.0; }
        else if (x == 0.0) { out_tok[i] = x; out_xc[i] = 0.0; }
        else {
            out_tok[i] = core_tok;
            out_xc[i] = (x < -38.0) ? -38.0 : ((x > 709.78271289338397) ? 709.78271289338397 : x);
        }
    }
}

VMATH_INLINE void vmath_expm1_core_array_f64(const double *xc, double *dst, size_t n) {
    size_t i = 0u;
#if !defined(VMATH_ISA_SCALAR)
    for (; i + VMATH_VL64 <= n; i += VMATH_VL64) {
        vmath_store_f64(dst + i, vmath_vec_expm1_core_f64(vmath_load_f64(xc + i)));
    }
#endif
    for (; i < n; i++) {
        dst[i] = vmath_scalar_expm1_core_f64(xc[i]);
    }
}

/* 5.3 asinh_f64 Stage 1 (0 FP ALU ops: 2*VL fast-normal dispatch + integer mantissa/exponent extraction)
 *     & Stage 2a/2b/2c (m - 1.0, norm_t, big_mag). */
VMATH_INLINE void vmath_asinh_stage1_array_f64(
    const double *src, double norm_tok, double big_tok,
    double *out_tok, double *out_ax_norm, double *out_m_raw, double *out_kp1_raw,
    size_t n
) {
    size_t i = 0u;
#if !defined(VMATH_ISA_SCALAR)
    const vmath_vf64 v_one = vmath_set1_f64(1.0);
    const vmath_vf64 v_zero = vmath_set1_f64(0.0);
    const vmath_vf64 v_inf = vmath_set1_f64(INFINITY);
    const vmath_vf64 v_big = vmath_set1_f64(268435456.0);
    const vmath_vu64 u_magic = vmath_set1_u64(0x4338000000000000ULL);
    const vmath_vu64 u_adj = vmath_set1_u64(0x00095f6200000000ULL);
    const vmath_vu64 u_7ff = vmath_set1_u64(0x7FFULL);
    const vmath_vu64 u_3ff = vmath_set1_u64(0x3FFULL);
    const vmath_vu64 u_mant = vmath_set1_u64(0x000FFFFFFFFFFFFFULL);
    const vmath_vu64 u_sign = vmath_set1_u64(0x8000000000000000ULL);
    const vmath_vu64 u_big_m1 = vmath_set1_u64(0x41AFFFFFFFFFFFFFULL);
    const vmath_vu64 u_zero = vmath_set1_u64(0ULL);
    const vmath_vf64 v_ntok = vmath_set1_f64(norm_tok);
    const vmath_vf64 v_btok = vmath_set1_f64(big_tok);
    const vmath_vf64 v_magic_z = vmath_as_f64(u_magic);

    for (; i + 2u * VMATH_VL64 <= n; i += 2u * VMATH_VL64) {
        vmath_vf64 x0 = vmath_load_f64(src + i);
        vmath_vf64 x1 = vmath_load_f64(src + i + VMATH_VL64);
        vmath_vf64 ax0 = vmath_abs_vf64(x0);
        vmath_vf64 ax1 = vmath_abs_vf64(x1);
        if (!vmath_any_m64(vmath_or_m64(vmath_cmpgt_i64(vmath_as_u64(ax0), u_big_m1),
                                        vmath_cmpgt_i64(vmath_as_u64(ax1), u_big_m1)))) {
            vmath_vu64 s0 = vmath_and_u64(vmath_as_u64(x0), u_sign);
            vmath_vu64 s1 = vmath_and_u64(vmath_as_u64(x1), u_sign);
            vmath_vm64 mz0 = vmath_cmpeq_u64(vmath_as_u64(ax0), u_zero);
            vmath_vm64 mz1 = vmath_cmpeq_u64(vmath_as_u64(ax1), u_zero);
            vmath_vf64 sn0 = vmath_as_f64(vmath_or_u64(vmath_as_u64(v_ntok), s0));
            vmath_vf64 sn1 = vmath_as_f64(vmath_or_u64(vmath_as_u64(v_ntok), s1));
            vmath_store_f64(out_tok + i, vmath_sel_f64(mz0, vmath_as_f64(s0), sn0));
            vmath_store_f64(out_tok + i + VMATH_VL64, vmath_sel_f64(mz1, vmath_as_f64(s1), sn1));
            vmath_store_f64(out_ax_norm + i, vmath_sel_f64(mz0, v_zero, ax0));
            vmath_store_f64(out_ax_norm + i + VMATH_VL64, vmath_sel_f64(mz1, v_zero, ax1));
            vmath_store_f64(out_m_raw + i, v_one);
            vmath_store_f64(out_m_raw + i + VMATH_VL64, v_one);
            vmath_store_f64(out_kp1_raw + i, v_magic_z);
            vmath_store_f64(out_kp1_raw + i + VMATH_VL64, v_magic_z);
        } else {
            for (size_t sub = 0u; sub < 2u * VMATH_VL64; sub += VMATH_VL64) {
                vmath_vf64 x = vmath_load_f64(src + i + sub);
                vmath_vu64 sb = vmath_and_u64(vmath_as_u64(x), u_sign);
                vmath_vf64 ax = vmath_abs_vf64(x);
                vmath_vm64 m_pass = vmath_or_m64(vmath_isnan_f64(x),
                                                 vmath_or_m64(vmath_cmpeq_f64(ax, v_inf), vmath_cmpeq_f64(ax, v_zero)));
                vmath_vm64 m_big = vmath_cmpge_f64(ax, v_big);
                vmath_vm64 m_not_norm = vmath_or_m64(m_big, m_pass);
                vmath_vf64 ax_safe = vmath_sel_f64(m_not_norm, v_zero, ax);
                vmath_vf64 ax_big = vmath_sel_f64(m_pass, v_big, ax);
                vmath_vu64 bits = vmath_as_u64(ax_big);
                vmath_vu64 adj = vmath_add_u64(bits, u_adj);
                vmath_vu64 exp_adj = vmath_and_u64(vmath_srli_u64(adj, 52), u_7ff);
                vmath_vu64 exp_bits = vmath_and_u64(vmath_srli_u64(bits, 52), u_7ff);
                vmath_vu64 step = vmath_sub_u64(exp_adj, exp_bits);
                vmath_vu64 m_bits = vmath_or_u64(vmath_and_u64(bits, u_mant), vmath_slli_u64(vmath_sub_u64(u_3ff, step), 52));
                vmath_vu64 kp1_u = vmath_add_u64(vmath_sub_u64(exp_adj, u_3ff), vmath_set1_u64(1ULL));
                vmath_vf64 m_raw = vmath_as_f64(m_bits);
                vmath_vf64 kp1_raw = vmath_as_f64(vmath_add_u64(kp1_u, u_magic));

                vmath_vf64 mag_tok = vmath_sel_f64(m_big, v_btok, v_ntok);
                vmath_vf64 signed_tok = vmath_as_f64(vmath_or_u64(vmath_as_u64(mag_tok), sb));
                vmath_store_f64(out_tok + i + sub, vmath_sel_f64(m_pass, x, signed_tok));
                vmath_store_f64(out_ax_norm + i + sub, ax_safe);
                vmath_store_f64(out_m_raw + i + sub, vmath_sel_f64(m_pass, v_one, vmath_sel_f64(m_big, m_raw, v_one)));
                vmath_store_f64(out_kp1_raw + i + sub, vmath_sel_f64(m_pass, v_magic_z, vmath_sel_f64(m_big, kp1_raw, v_magic_z)));
            }
        }
    }
    for (; i + VMATH_VL64 <= n; i += VMATH_VL64) {
        vmath_vf64 x = vmath_load_f64(src + i);
        vmath_vu64 sb = vmath_and_u64(vmath_as_u64(x), u_sign);
        vmath_vf64 ax = vmath_abs_vf64(x);
        vmath_vm64 m_pass = vmath_or_m64(vmath_isnan_f64(x),
                                         vmath_or_m64(vmath_cmpeq_f64(ax, v_inf), vmath_cmpeq_f64(ax, v_zero)));
        vmath_vm64 m_big = vmath_cmpge_f64(ax, v_big);
        vmath_vm64 m_not_norm = vmath_or_m64(m_big, m_pass);
        vmath_vf64 ax_safe = vmath_sel_f64(m_not_norm, v_zero, ax);
        vmath_vf64 ax_big = vmath_sel_f64(m_pass, v_big, ax);
        vmath_vu64 bits = vmath_as_u64(ax_big);
        vmath_vu64 adj = vmath_add_u64(bits, u_adj);
        vmath_vu64 exp_adj = vmath_and_u64(vmath_srli_u64(adj, 52), u_7ff);
        vmath_vu64 exp_bits = vmath_and_u64(vmath_srli_u64(bits, 52), u_7ff);
        vmath_vu64 step = vmath_sub_u64(exp_adj, exp_bits);
        vmath_vu64 m_bits = vmath_or_u64(vmath_and_u64(bits, u_mant), vmath_slli_u64(vmath_sub_u64(u_3ff, step), 52));
        vmath_vu64 kp1_u = vmath_add_u64(vmath_sub_u64(exp_adj, u_3ff), vmath_set1_u64(1ULL));
        vmath_vf64 m_raw = vmath_as_f64(m_bits);
        vmath_vf64 kp1_raw = vmath_as_f64(vmath_add_u64(kp1_u, u_magic));

        vmath_vf64 mag_tok = vmath_sel_f64(m_big, v_btok, v_ntok);
        vmath_vf64 signed_tok = vmath_as_f64(vmath_or_u64(vmath_as_u64(mag_tok), sb));
        vmath_store_f64(out_tok + i, vmath_sel_f64(m_pass, x, signed_tok));
        vmath_store_f64(out_ax_norm + i, ax_safe);
        vmath_store_f64(out_m_raw + i, vmath_sel_f64(m_pass, v_one, vmath_sel_f64(m_big, m_raw, v_one)));
        vmath_store_f64(out_kp1_raw + i, vmath_sel_f64(m_pass, v_magic_z, vmath_sel_f64(m_big, kp1_raw, v_magic_z)));
    }
#endif
    for (; i < n; i++) {
        const uint64_t MAGIC_U = 0x4338000000000000ULL;
        const double magic_z = vmath_u64_to_f64(MAGIC_U);
        double x = src[i];
        if (isnan(x) || isinf(x) || x == 0.0) {
            out_tok[i] = x;
            out_ax_norm[i] = 0.0;
            out_m_raw[i] = 1.0;
            out_kp1_raw[i] = magic_z;
        } else {
            uint64_t sign_bit = vmath_f64_to_u64(x) & 0x8000000000000000ULL;
            double ax = fabs(x);
            if (ax >= 268435456.0) {
                uint64_t bits = vmath_f64_to_u64(ax);
                uint64_t adj = bits + 0x00095f6200000000ULL;
                uint64_t exp_adj = (adj >> 52) & 0x7FFULL;
                uint64_t exp_bits = (bits >> 52) & 0x7FFULL;
                uint64_t step = exp_adj - exp_bits;
                double m = vmath_u64_to_f64((bits & 0x000FFFFFFFFFFFFFULL) | ((0x3FFULL - step) << 52));
                uint64_t kp1_u = (exp_adj - 0x3FFULL) + 1ULL;
                out_tok[i] = vmath_u64_to_f64(vmath_f64_to_u64(big_tok) | sign_bit);
                out_ax_norm[i] = 0.0;
                out_m_raw[i] = m;
                out_kp1_raw[i] = vmath_u64_to_f64(kp1_u + MAGIC_U);
            } else {
                out_tok[i] = vmath_u64_to_f64(vmath_f64_to_u64(norm_tok) | sign_bit);
                out_ax_norm[i] = ax;
                out_m_raw[i] = 1.0;
                out_kp1_raw[i] = magic_z;
            }
        }
    }
}

VMATH_INLINE void vmath_asinh_norm_t_array_f64(const double *ax, double *dst, size_t n) {
    size_t i = 0u;
#if !defined(VMATH_ISA_SCALAR)
    for (; i + VMATH_VL64 <= n; i += VMATH_VL64) {
        vmath_store_f64(dst + i, vmath_vec_asinh_norm_t_f64(vmath_load_f64(ax + i)));
    }
#endif
    for (; i < n; i++) {
        dst[i] = vmath_scalar_asinh_norm_t_f64(ax[i]);
    }
}

VMATH_INLINE void vmath_asinh_big_sub_and_mag_array_f64(
    const double *m_raw, const double *kp1_raw, const double *log_val,
    double *out_tbig, double *out_mag, size_t n
) {
    size_t i = 0u;
    const double MAGIC = 6755399441055744.0;
#if !defined(VMATH_ISA_SCALAR)
    const vmath_vf64 v_one = vmath_set1_f64(1.0);
    const vmath_vf64 v_magic = vmath_set1_f64(MAGIC);
    for (; i + VMATH_VL64 <= n; i += VMATH_VL64) {
        vmath_vf64 tb = vmath_sub_f64(vmath_load_f64(m_raw + i), v_one);
        vmath_vf64 kp1 = vmath_sub_f64(vmath_load_f64(kp1_raw + i), v_magic);
        vmath_store_f64(out_tbig + i, tb);
        vmath_store_f64(out_mag + i, vmath_vec_asinh_big_mag_f64(kp1, vmath_load_f64(log_val + i)));
    }
#endif
    for (; i < n; i++) {
        out_tbig[i] = m_raw[i] - 1.0;
        out_mag[i] = vmath_scalar_asinh_big_mag_f64(kp1_raw[i] - MAGIC, log_val[i]);
    }
}

/* 5.4 pow_f64 & exp_hl_f64 Stage 1 (0 FP ALU ops) & Stage 2a/2b. */
VMATH_INLINE void vmath_pow_pos_a_stage1_array_f64(
    const double *src, int a_is_int, int a_is_odd, double exp_tok,
    double *out_tok, double *out_xs, size_t n
) {
    size_t i = 0u;
#if !defined(VMATH_ISA_SCALAR)
    const vmath_vf64 v_zero = vmath_set1_f64(0.0);
    const vmath_vf64 v_one = vmath_set1_f64(1.0);
    (void)v_zero;
    const vmath_vf64 v_inf = vmath_set1_f64(INFINITY);
    const vmath_vf64 v_nan = vmath_set1_f64(NAN);
    const vmath_vf64 v_etok = vmath_set1_f64(exp_tok);
    for (; i + VMATH_VL64 <= n; i += VMATH_VL64) {
        vmath_vf64 x_in = vmath_load_f64(src + i);
        vmath_vm64 m_nan = vmath_isnan_f64(x_in);
        vmath_vm64 m_neg = vmath_cmplt_f64(x_in, v_zero);
        vmath_vm64 m_zero = vmath_cmpeq_f64(x_in, v_zero);
        vmath_vm64 m_eq1 = vmath_cmpeq_f64(x_in, v_one);
        vmath_vf64 ax = vmath_abs_vf64(x_in);
        vmath_vm64 m_inf = vmath_cmpeq_f64(ax, v_inf);
        vmath_vm64 m_spec = vmath_or_m64(m_nan, vmath_or_m64(m_zero, vmath_or_m64(m_eq1, m_inf)));
        vmath_vm64 m_xs_one = a_is_int ? m_spec : vmath_or_m64(m_spec, m_neg);
        vmath_vf64 xs = vmath_sel_f64(m_xs_one, v_one, ax);

        vmath_vf64 res = v_etok;
        if (a_is_int) {
            if (a_is_odd) {
                vmath_vu64 neg_sign = vmath_sel_u64(m_neg, vmath_set1_u64(0x8000000000000000ULL), vmath_set1_u64(0ULL));
                res = vmath_as_f64(vmath_or_u64(vmath_as_u64(res), neg_sign));
            }
        } else {
            res = vmath_sel_f64(m_neg, v_nan, res);
        }
        vmath_vf64 inf_res = (a_is_odd) ? vmath_sel_f64(m_neg, vmath_set1_f64(-INFINITY), v_inf) : v_inf;
        res = vmath_sel_f64(m_zero, v_zero, res);
        res = vmath_sel_f64(m_eq1, v_one, res);
        res = vmath_sel_f64(m_inf, inf_res, res);
        res = vmath_sel_f64(m_nan, v_nan, res);
        vmath_store_f64(out_tok + i, res);
        vmath_store_f64(out_xs + i, xs);
    }
#endif
    for (; i < n; i++) {
        double x = src[i];
        if (isnan(x)) { out_tok[i] = NAN; out_xs[i] = 1.0; }
        else if (x == 0.0) { out_tok[i] = 0.0; out_xs[i] = 1.0; }
        else if (x == 1.0) { out_tok[i] = 1.0; out_xs[i] = 1.0; }
        else if (isinf(x)) {
            out_tok[i] = (x > 0.0) ? INFINITY : (a_is_odd ? -INFINITY : INFINITY);
            out_xs[i] = 1.0;
        } else if (x < 0.0) {
            if (!a_is_int) {
                out_tok[i] = NAN;
                out_xs[i] = 1.0;
            } else {
                uint64_t sign_out = a_is_odd ? 0x8000000000000000ULL : 0ULL;
                out_tok[i] = vmath_u64_to_f64(vmath_f64_to_u64(exp_tok) | sign_out);
                out_xs[i] = fabs(x);
            }
        } else {
            out_tok[i] = exp_tok;
            out_xs[i] = x;
        }
    }
}

VMATH_INLINE void vmath_pow_ln_mul_array_f64(
    const double *xs, double a, double a_hi, double a_lo,
    double *out_phi, double *out_plo, size_t n
) {
    size_t i = 0u;
#if !defined(VMATH_ISA_SCALAR)
    for (; i + VMATH_VL64 <= n; i += VMATH_VL64) {
        vmath_vf64 phi, plo;
        vmath_vec_pow_ln_mul_f64(vmath_load_f64(xs + i), a, a_hi, a_lo, &phi, &plo);
        vmath_store_f64(out_phi + i, phi);
        vmath_store_f64(out_plo + i, plo);
    }
#endif
    for (; i < n; i++) {
        vmath_scalar_pow_ln_mul_f64(xs[i], a, a_hi, a_lo, &out_phi[i], &out_plo[i]);
    }
}

VMATH_INLINE void vmath_exp_hl_classify_array_f64(
    const double *x_sum, const double *x_hi, const double *x_lo, double core_tok,
    double *out_tok, double *out_xhs, double *out_xls, size_t n
) {
    size_t i = 0u;
#if !defined(VMATH_ISA_SCALAR)
    const vmath_vf64 v_zero = vmath_set1_f64(0.0);
    const vmath_vf64 v_inf = vmath_set1_f64(INFINITY);
    const vmath_vf64 v_ovf = vmath_set1_f64(709.78271289338397);
    const vmath_vf64 v_udf = vmath_set1_f64(-745.13321910194122);
    const vmath_vf64 v_tok = vmath_set1_f64(core_tok);
    for (; i + VMATH_VL64 <= n; i += VMATH_VL64) {
        vmath_vf64 x = vmath_load_f64(x_sum + i);
        vmath_vf64 xh = vmath_load_f64(x_hi + i);
        vmath_vf64 xl = vmath_load_f64(x_lo + i);
        vmath_vm64 m_nan = vmath_isnan_f64(x);
        vmath_vm64 m_ovf = vmath_cmpgt_f64(x, v_ovf);
        vmath_vm64 m_udf = vmath_cmplt_f64(x, v_udf);
        vmath_vm64 m_spec = vmath_or_m64(m_nan, vmath_or_m64(m_ovf, m_udf));
        vmath_vf64 res = v_tok;
        res = vmath_sel_f64(m_udf, v_zero, res);
        res = vmath_sel_f64(m_ovf, v_inf, res);
        res = vmath_sel_f64(m_nan, x, res);
        vmath_store_f64(out_tok + i, res);
        vmath_store_f64(out_xhs + i, vmath_sel_f64(m_spec, v_zero, xh));
        vmath_store_f64(out_xls + i, vmath_sel_f64(m_spec, v_zero, xl));
    }
#endif
    for (; i < n; i++) {
        double x = x_sum[i];
        if (isnan(x)) { out_tok[i] = x; out_xhs[i] = 0.0; out_xls[i] = 0.0; }
        else if (x > 709.78271289338397) { out_tok[i] = INFINITY; out_xhs[i] = 0.0; out_xls[i] = 0.0; }
        else if (x < -745.13321910194122) { out_tok[i] = 0.0; out_xhs[i] = 0.0; out_xls[i] = 0.0; }
        else { out_tok[i] = core_tok; out_xhs[i] = x_hi[i]; out_xls[i] = x_lo[i]; }
    }
}

VMATH_INLINE void vmath_exp_hl_core_array_f64(
    const double *xh_s, const double *xl_s, double *dst, size_t n
) {
    size_t i = 0u;
#if !defined(VMATH_ISA_SCALAR)
    for (; i + VMATH_VL64 <= n; i += VMATH_VL64) {
        vmath_store_f64(dst + i, vmath_vec_exp_hl_core_f64(
            vmath_load_f64(xh_s + i), vmath_load_f64(xl_s + i)));
    }
#endif
    for (; i < n; i++) {
        dst[i] = vmath_scalar_exp_hl_core_f64(xh_s[i], xl_s[i]);
    }
}

/* 5.5 scale_log1p_u32_{f64,f32} SIMD pre-scale & post-scale/vt/store pipelines
 *     (paired with `vmath_u32_to_f64` `u32 -> f64` equivalence across all 2^32 u32 values
 *      + CBMC+Bitwuzla proof of `fast_nonneg ==> [+0.0, 2^52)` & `(double)u32 * 1.0 == (double)u32`). */
VMATH_INLINE void vmath_scale_log1p_mul_pre_from_f64_array_f64(
    const double *xs_f64, double *dst_scaled, size_t n,
    int has_s1, double row_scale, int has_s2, double scale2
) {
    size_t i = 0u;
#if !defined(VMATH_ISA_SCALAR)
    const vmath_vf64 vs1 = vmath_set1_f64(row_scale);
    const vmath_vf64 vs2 = vmath_set1_f64(scale2);
    for (; i + VMATH_VL64 <= n; i += VMATH_VL64) {
        vmath_vf64 a0 = vmath_load_f64(xs_f64 + i);
        if (has_s1) a0 = vmath_mul_f64(a0, vs1);
        if (has_s2) a0 = vmath_mul_f64(a0, vs2);
        vmath_store_f64(dst_scaled + i, a0);
    }
#endif
    for (; i < n; i++) {
        double scaled = xs_f64[i];
        if (has_s1) scaled *= row_scale;
        if (has_s2) scaled *= scale2;
        dst_scaled[i] = scaled;
    }
}

VMATH_INLINE void vmath_scale_log1p_mul_pre_array_f64(
    const uint32_t *xs, double *dst_scaled, size_t n,
    int has_s1, double row_scale, int has_s2, double scale2
) {
    size_t i = 0u;
#if !defined(VMATH_ISA_SCALAR)
    const vmath_vf64 vs1 = vmath_set1_f64(row_scale);
    const vmath_vf64 vs2 = vmath_set1_f64(scale2);
    for (; i + VMATH_VL64 <= n; i += VMATH_VL64) {
        vmath_vf64 a0 = vmath_load_u32_f64(xs + i);
        if (has_s1) a0 = vmath_mul_f64(a0, vs1);
        if (has_s2) a0 = vmath_mul_f64(a0, vs2);
        vmath_store_f64(dst_scaled + i, a0);
    }
#endif
    for (; i < n; i++) {
        double scaled = (double)xs[i];
        if (has_s1) scaled *= row_scale;
        if (has_s2) scaled *= scale2;
        dst_scaled[i] = scaled;
    }
}

VMATH_INLINE void vmath_scale_log1p_mul_post_array_f64(
    const double *log_y, double *dst, size_t n,
    int has_lm, double log_mul, int has_post_r2, double r_mul, int vt_mode
) {
    size_t i = 0u;
#if !defined(VMATH_ISA_SCALAR)
    if (vt_mode == 0 || vt_mode == 1) {
        const vmath_vf64 vlm = vmath_set1_f64(log_mul);
        const vmath_vf64 vrm = vmath_set1_f64(r_mul);
        const vmath_vf64 v0 = vmath_set1_f64(0.0);
        for (; i + VMATH_VL64 <= n; i += VMATH_VL64) {
            vmath_vf64 a0 = vmath_load_f64(log_y + i);
            if (has_lm) a0 = vmath_mul_f64(a0, vlm);
            if (has_post_r2) a0 = vmath_mul_f64(a0, vrm);
            if (vt_mode == 1) a0 = vmath_roundtrip_f32_f64(a0);
            a0 = vmath_sel_f64(vmath_cmpeq_f64(a0, v0), v0, a0);
            vmath_store_f64(dst + i, a0);
        }
    }
#endif
    for (; i < n; i++) {
        double v = log_y[i];
        if (has_lm) v *= log_mul;
        if (has_post_r2) v *= r_mul;
        if (vt_mode == 1) v = (double)(float)v;
        else if (vt_mode == 2) v = trunc(v);
        else if (vt_mode == 3) v = (v != 0.0) ? 1.0 : 0.0;
        dst[i] = (v == 0.0) ? 0.0 : v;
    }
}

VMATH_INLINE void vmath_scale_log1p_mul_post_array_f32(
    const double *log_y, float *dst, size_t n,
    int has_lm, double log_mul, int has_post_r2, double r_mul, int vt_mode
) {
    size_t i = 0u;
#if !defined(VMATH_ISA_SCALAR)
    if (vt_mode == 0 || vt_mode == 1) {
        const vmath_vf64 vlm = vmath_set1_f64(log_mul);
        const vmath_vf64 vrm = vmath_set1_f64(r_mul);
        const vmath_vf64 v0 = vmath_set1_f64(0.0);
        for (; i + VMATH_VL64 <= n; i += VMATH_VL64) {
            vmath_vf64 a0 = vmath_load_f64(log_y + i);
            if (has_lm) a0 = vmath_mul_f64(a0, vlm);
            if (has_post_r2) a0 = vmath_mul_f64(a0, vrm);
            if (vt_mode == 1) a0 = vmath_roundtrip_f32_f64(a0);
            a0 = vmath_sel_f64(vmath_cmpeq_f64(a0, v0), v0, a0);
            vmath_store_f64_to_f32(dst + i, a0);
        }
    }
#endif
    for (; i < n; i++) {
        double v = log_y[i];
        if (has_lm) v *= log_mul;
        if (has_post_r2) v *= r_mul;
        if (vt_mode == 1) v = (double)(float)v;
        else if (vt_mode == 2) v = trunc(v);
        else if (vt_mode == 3) v = (v != 0.0) ? 1.0 : 0.0;
        dst[i] = (float)((v == 0.0) ? 0.0 : v);
    }
}

#endif /* SSCM_VERIFY_VMATH_SEAMS */

#endif /* VMATH_H */
