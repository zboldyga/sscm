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
    uint64_t u;
    memcpy(&u, &x, sizeof(u));
    return u;
}

VMATH_INLINE double vmath_u64_to_f64(uint64_t u) {
    double x;
    memcpy(&x, &u, sizeof(x));
    return x;
}

VMATH_INLINE uint32_t vmath_f32_to_u32(float x) {
    uint32_t u;
    memcpy(&u, &x, sizeof(u));
    return u;
}

VMATH_INLINE float vmath_u32_to_f32(uint32_t u) {
    float x;
    memcpy(&x, &u, sizeof(x));
    return x;
}

/* Scalar branchless-equivalent `log1p(z)` (`< 0.65 ULP` over `(-1, +inf)`). */
VMATH_INLINE double vmath_scalar_log1p_f64(double z) {
    const double LN2_HI = 6.93147180369123816490e-01; /* 0x3fe62e42fee00000 */
    const double LN2_LO = 1.90821492927058770002e-10; /* 0x3dea39ef35793c76 */
    const double Lg1 = 6.666666666666735130e-01;
    const double Lg2 = 3.999999999940941908e-01;
    const double Lg3 = 2.857142874366239149e-01;
    const double Lg4 = 2.222219843214978396e-01;
    const double Lg5 = 1.818357216161805012e-01;
    const double Lg6 = 1.531383769920937332e-01;
    const double Lg7 = 1.479819860511658591e-01;
    const double MAGIC = 6755399441055744.0; /* 3 * 2^51 = 0x4338000000000000 */
    const uint64_t MAGIC_U = 0x4338000000000000ULL;

    if (!(z >= -1.0)) return NAN;
    if (z == -1.0) return -INFINITY;
    if (z == INFINITY) return INFINITY;

    double az = fabs(z);
    int huge = (az >= 9007199254740992.0); /* 2^53 */
    double u = huge ? az : (1.0 + z);
    double c_raw = huge ? 0.0 : ((z >= 1.0) ? ((1.0 - u) + z) : (z - (u - 1.0)));

    uint64_t bits = vmath_f64_to_u64(u);
    uint64_t adj = bits + 0x00095f6200000000ULL;
    uint64_t exp_adj = (adj >> 52) & 0x7FFULL;
    uint64_t exp_bits = (bits >> 52) & 0x7FFULL;
    uint64_t k_u = exp_adj - 0x3FFULL;
    uint64_t step = exp_adj - exp_bits;

    int k_zero_small = (k_u == 0ULL) && (az < 1.0);
    uint64_t m_bits = (bits & 0x000FFFFFFFFFFFFFULL) | ((0x3FFULL - step) << 52);
    double m = vmath_u64_to_f64(m_bits);
    double f = k_zero_small ? z : (m - 1.0);
    double k = k_zero_small ? 0.0 : (vmath_u64_to_f64(k_u + MAGIC_U) - MAGIC);

    int64_t sc_e = (int64_t)0x3FF - (int64_t)k_u;
    uint64_t sc_clamped = (sc_e < 1) ? 1ULL : ((sc_e > 0x7FE) ? 0x7FEULL : (uint64_t)sc_e);
    double c = (k_zero_small || huge) ? 0.0 : (c_raw * vmath_u64_to_f64(sc_clamped << 52));

    double s = f / (2.0 + f);
    double w = s * s;
    double w2 = w * w;
    double t1 = w * (Lg1 + w2 * (Lg3 + w2 * (Lg5 + w2 * Lg7)));
    double t2 = w2 * (Lg2 + w2 * (Lg4 + w2 * Lg6));
    double R = t2 + t1;
    double hfsq = 0.5 * f * f;

    double t = k * LN2_HI;
    double hi = t + f;
    double lo = (f - (hi - t)) + (k * LN2_LO + c) - (hfsq - s * (hfsq + R));
    double res = hi + lo;
    return (z == 0.0) ? z : res;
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
    float hfsq = 0.5f * f * f;

    float t = k * LN2_HI;
    float hi = t + f;
    float lo = (f - (hi - t)) + (k * LN2_LO + c) - (hfsq - s * (hfsq + R));
    float res = hi + lo;
    return (z == 0.0f) ? z : res;
}

/* Scalar `expm1(x)` in binary64 (`< 0.85 ULP`). */
VMATH_INLINE double vmath_scalar_expm1_f64(double x) {
    const double INV_LN2 = 1.44269504088896338700e+00;
    const double LN2_HI = 6.93147180559890330187e-01; /* 0x3fe62e42fefa3800 (11 zero low bits) */
    const double LN2_LO = 5.49792301870837557286e-14;
    const double MAGIC = 6755399441055744.0;
    const uint64_t MAGIC_U = 0x4338000000000000ULL;

    if (isnan(x)) return x;
    if (x > 709.78271289338397) return INFINITY;
    if (x <= -37.42994775023705) return -1.0;

    double xc = (x < -38.0) ? -38.0 : ((x > 709.78271289338397) ? 709.78271289338397 : x);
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

    int64_t k_neg = (k > 54) ? 54 : k;
    double twomk = (k > 54) ? 0.0 : vmath_u64_to_f64((uint64_t)(0x3FF - k_neg) << 52);
    double base = 1.0 - twomk;
    double y_pos = (base + r_hi) + q;
    double y_neg = base + er_m1;
    double y = (k == 0) ? er_m1 : ((k < 0) ? y_neg : y_pos);

    int64_t k1 = (k > 512) ? 512 : k;
    int64_t k2 = k - k1;
    double s1 = vmath_u64_to_f64((uint64_t)(0x3FF + k1) << 52);
    double s2 = vmath_u64_to_f64((uint64_t)(0x3FF + k2) << 52);
    double res = (y * s1) * s2;
    return (x == 0.0) ? x : res;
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

/* Scalar `asinh(x)` in binary64 (`< 0.9 ULP`). */
VMATH_INLINE double vmath_scalar_asinh_f64(double x) {
    if (isnan(x) || isinf(x) || x == 0.0) return x;
    uint64_t sign_bit = vmath_f64_to_u64(x) & 0x8000000000000000ULL;
    double ax = fabs(x);
    double mag;
    if (ax >= 268435456.0) { /* 2^28: 1/(4*x^2) < 2^-58 */
        const double LN2_HI = 6.93147180369123816490e-01;
        const double LN2_LO = 1.90821492927058770002e-10;
        uint64_t bits = vmath_f64_to_u64(ax);
        uint64_t adj = bits + 0x00095f6200000000ULL;
        int64_t exp_adj = (int64_t)((adj >> 52) & 0x7FFULL);
        int64_t exp_bits = (int64_t)((bits >> 52) & 0x7FFULL);
        int64_t step = exp_adj - exp_bits;
        double m = vmath_u64_to_f64((bits & 0x000FFFFFFFFFFFFFULL) | ((uint64_t)(0x3FF - step) << 52));
        double kp1 = (double)(exp_adj - 0x3FF + 1);
        mag = kp1 * LN2_HI + (vmath_scalar_log1p_f64(m - 1.0) + kp1 * LN2_LO);
    } else {
        double ax2 = ax * ax;
        double t = ax + ax2 / (1.0 + sqrt(1.0 + ax2));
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

/* Scalar extended-precision `exp(hi + lo)` (`|lo| <= 1e-6`, `< 0.65 ULP`) for `< 1 ULP` `pow(x, a)`. */
VMATH_INLINE double vmath_scalar_exp_hl_f64(double x_hi, double x_lo) {
    const double INV_LN2 = 1.44269504088896338700e+00;
    const double LN2_HI = 6.93147180559890330187e-01; /* 0x3fe62e42fefa3800 */
    const double LN2_LO = 5.49792301870837557286e-14;
    const double MAGIC = 6755399441055744.0;
    const uint64_t MAGIC_U = 0x4338000000000000ULL;

    double x = x_hi + x_lo;
    if (isnan(x)) return x;
    if (x > 709.78271289338397) return INFINITY;
    if (x < -745.13321910194122) return 0.0;

    double t_rnd = x * INV_LN2 + MAGIC;
    int64_t k = (int64_t)(vmath_f64_to_u64(t_rnd) - MAGIC_U);
    double kf = t_rnd - MAGIC;

    double r_hi = x_hi - kf * LN2_HI;
    double r_lo = x_lo - kf * LN2_LO;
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

    /* Split `k = k1 + k2 + k3` with each `k_i in [-512, 512]` so subnormal outputs down to `2^-1074` work cleanly! */
    int64_t k1 = (k > 512) ? 512 : ((k < -512) ? -512 : k);
    int64_t rem = k - k1;
    int64_t k2 = (rem > 512) ? 512 : ((rem < -512) ? -512 : rem);
    int64_t k3 = rem - k2;
    double s1 = vmath_u64_to_f64((uint64_t)(0x3FF + k1) << 52);
    double s2 = vmath_u64_to_f64((uint64_t)(0x3FF + k2) << 52);
    double s3 = vmath_u64_to_f64((uint64_t)(0x3FF + k3) << 52);
    return ((y * s1) * s2) * s3;
}

/* Scalar `pow(x, a)` for `a > 0` (`< 1 ULP`). */
VMATH_INLINE double vmath_scalar_pow_f64(double x, double a) {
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

    /* Extended-precision `ln(x) = ln_hi + ln_lo` (normalize subnormal `x` via `* 2^54`). */
    int sub = (x < 2.2250738585072014e-308);
    double xn = sub ? (x * 18014398509481984.0) : x; /* 2^54 */
    uint64_t bits = vmath_f64_to_u64(xn);
    uint64_t adj = bits + 0x00095f6200000000ULL;
    int64_t exp_adj = (int64_t)((adj >> 52) & 0x7FFULL);
    int64_t exp_bits = (int64_t)((bits >> 52) & 0x7FFULL);
    int64_t step = exp_adj - exp_bits;
    double k = (double)(exp_adj - 0x3FF - (sub ? 54 : 0));
    double m = vmath_u64_to_f64((bits & 0x000FFFFFFFFFFFFFULL) | ((uint64_t)(0x3FF - step) << 52));
    double f = m - 1.0;

    const double LN2_HI = 6.93147180369123816490e-01;
    const double LN2_LO = 1.90821492927058770002e-10;
    const double Lg1 = 6.666666666666735130e-01;
    const double Lg2 = 3.999999999940941908e-01;
    const double Lg3 = 2.857142874366239149e-01;
    const double Lg4 = 2.222219843214978396e-01;
    const double Lg5 = 1.818357216161805012e-01;
    const double Lg6 = 1.531383769920937332e-01;
    const double Lg7 = 1.479819860511658591e-01;

    double s = f / (2.0 + f);
    double w = s * s;
    double w2 = w * w;
    double R = w2 * (Lg2 + w2 * (Lg4 + w2 * Lg6)) + w * (Lg1 + w2 * (Lg3 + w2 * (Lg5 + w2 * Lg7)));
    double hfsq = 0.5 * f * f;

    double t = k * LN2_HI;
    double sum_hi = t + f;
    double sum_lo = (f - (sum_hi - t)) + k * LN2_LO - (hfsq - s * (hfsq + R));
    double ln_full = sum_hi + sum_lo;
    double ln_rem = (sum_hi - ln_full) + sum_lo;

    double l_hi, l_lo, a_hi, a_lo;
    vmath_split26_f64(ln_full, &l_hi, &l_lo);
    l_lo += ln_rem;
    vmath_split26_f64(a, &a_hi, &a_lo);

    double p_hi = a_hi * l_hi;
    double p_lo = a_lo * l_hi + a * l_lo;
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
VMATH_INLINE vmath_vf64 vmath_min_nm_f64(vmath_vf64 a, vmath_vf64 b) { return _mm256_min_pd(a, b); }
VMATH_INLINE vmath_vf64 vmath_max_nm_f64(vmath_vf64 a, vmath_vf64 b) { return _mm256_max_pd(a, b); }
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
    return _mm256_castpd_si256(_mm256_blendv_pd(_mm256_castsi256_pd(f), _mm256_castsi256_pd(t), m));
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

VMATH_INLINE vmath_vf64 vmath_vec_log1p_f64(vmath_vf64 z) {
    const vmath_vf64 v_one = vmath_set1_f64(1.0);
    const vmath_vf64 v_two = vmath_set1_f64(2.0);
    const vmath_vf64 v_half = vmath_set1_f64(0.5);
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

    const vmath_vf64 LN2_HI = vmath_set1_f64(6.93147180369123816490e-01);
    const vmath_vf64 LN2_LO = vmath_set1_f64(1.90821492927058770002e-10);
    const vmath_vf64 Lg1 = vmath_set1_f64(6.666666666666735130e-01);
    const vmath_vf64 Lg2 = vmath_set1_f64(3.999999999940941908e-01);
    const vmath_vf64 Lg3 = vmath_set1_f64(2.857142874366239149e-01);
    const vmath_vf64 Lg4 = vmath_set1_f64(2.222219843214978396e-01);
    const vmath_vf64 Lg5 = vmath_set1_f64(1.818357216161805012e-01);
    const vmath_vf64 Lg6 = vmath_set1_f64(1.531383769920937332e-01);
    const vmath_vf64 Lg7 = vmath_set1_f64(1.479819860511658591e-01);

    vmath_vm64 m_invalid = vmath_cmpnge_f64(z, v_neg1); /* z < -1.0 || isnan(z) */
    vmath_vm64 m_eq_neg1 = vmath_cmpeq_f64(z, v_neg1);
    vmath_vm64 m_eq_inf = vmath_cmpeq_f64(z, v_inf);
    vmath_vm64 m_eq_zero = vmath_cmpeq_f64(z, v_zero);

    /* Sanitize invalid/extreme lanes so internal `u` is always strictly positive finite */
    vmath_vf64 zs = vmath_sel_f64(vmath_or_m64(m_invalid, vmath_or_m64(m_eq_neg1, m_eq_inf)), v_zero, z);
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
    vmath_vf64 c_scaled = vmath_mul_f64(c_raw, vmath_as_f64(vmath_slli_u64(sc_cl, 52)));
    vmath_vf64 c = vmath_sel_f64(vmath_or_m64(m_kzero_small, m_huge), v_zero, c_scaled);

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
    vmath_vf64 res = vmath_add_f64(hi, lo);

    res = vmath_sel_f64(m_eq_zero, z, res);
    res = vmath_sel_f64(m_eq_inf, v_inf, res);
    res = vmath_sel_f64(m_eq_neg1, v_ninf, res);
    res = vmath_sel_f64(m_invalid, v_nan, res);
    return res;
}

/* Streamlined `log1p(z)` for lanes known to satisfy `0.0 <= z < 2^52` (finite, non-negative, not `-0.0`).
   Produces 0-ULP bit-identical results to `vmath_vec_log1p_f64(z)` in ~40% fewer instructions. */
VMATH_INLINE vmath_vf64 vmath_vec_log1p_nonneg_f64(vmath_vf64 z) {
    const vmath_vf64 v_one = vmath_set1_f64(1.0);
    const vmath_vf64 v_two = vmath_set1_f64(2.0);
    const vmath_vf64 v_half = vmath_set1_f64(0.5);
    const vmath_vf64 v_zero = vmath_set1_f64(0.0);
    const vmath_vf64 v_magic = vmath_set1_f64(6755399441055744.0);
    const vmath_vu64 u_magic = vmath_set1_u64(0x4338000000000000ULL);
    const vmath_vu64 u_adj = vmath_set1_u64(0x00095f6200000000ULL);
    const vmath_vu64 u_3ff = vmath_set1_u64(0x3FFULL);
    const vmath_vu64 u_mant = vmath_set1_u64(0x000FFFFFFFFFFFFFULL);

    const vmath_vf64 LN2_HI = vmath_set1_f64(6.93147180369123816490e-01);
    const vmath_vf64 LN2_LO = vmath_set1_f64(1.90821492927058770002e-10);
    const vmath_vf64 Lg1 = vmath_set1_f64(6.666666666666735130e-01);
    const vmath_vf64 Lg2 = vmath_set1_f64(3.999999999940941908e-01);
    const vmath_vf64 Lg3 = vmath_set1_f64(2.857142874366239149e-01);
    const vmath_vf64 Lg4 = vmath_set1_f64(2.222219843214978396e-01);
    const vmath_vf64 Lg5 = vmath_set1_f64(1.818357216161805012e-01);
    const vmath_vf64 Lg6 = vmath_set1_f64(1.531383769920937332e-01);
    const vmath_vf64 Lg7 = vmath_set1_f64(1.479819860511658591e-01);

    vmath_vf64 u = vmath_add_f64(v_one, z);
    vmath_vu64 bits = vmath_as_u64(u);
    vmath_vu64 adj = vmath_add_u64(bits, u_adj);
    vmath_vu64 exp_adj = vmath_srli_u64(adj, 52);
    vmath_vu64 exp_bits = vmath_srli_u64(bits, 52);
    vmath_vu64 k_u = vmath_sub_u64(exp_adj, u_3ff);
    vmath_vu64 step = vmath_sub_u64(exp_adj, exp_bits);

    vmath_vm64 m_kzero = vmath_cmpeq_u64(k_u, vmath_set1_u64(0ULL));
    vmath_vu64 m_bits = vmath_or_u64(vmath_and_u64(bits, u_mant), vmath_slli_u64(vmath_sub_u64(u_3ff, step), 52));
    vmath_vf64 f = vmath_sel_f64(m_kzero, z, vmath_sub_f64(vmath_as_f64(m_bits), v_one));
    vmath_vf64 k = vmath_sub_f64(vmath_as_f64(vmath_add_u64(k_u, u_magic)), v_magic);

    vmath_vf64 c_hi_z = vmath_add_f64(vmath_sub_f64(v_one, u), z);
    vmath_vf64 c_lo_z = vmath_sub_f64(z, vmath_sub_f64(u, v_one));
    vmath_vf64 c_raw = vmath_sel_f64(vmath_cmpge_f64(z, v_one), c_hi_z, c_lo_z);
    vmath_vf64 c_scale = vmath_as_f64(vmath_slli_u64(vmath_sub_u64(u_3ff, k_u), 52));
    vmath_vf64 c = vmath_sel_f64(m_kzero, v_zero, vmath_mul_f64(c_raw, c_scale));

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
    return vmath_add_f64(hi, vmath_sub_f64(vmath_add_f64(two_err, k_lo_c), poly_rem));
}

VMATH_INLINE vmath_vf64 vmath_vec_expm1_f64(vmath_vf64 x) {
    const vmath_vf64 INV_LN2 = vmath_set1_f64(1.44269504088896338700e+00);
    const vmath_vf64 LN2_HI = vmath_set1_f64(6.93147180559890330187e-01);
    const vmath_vf64 LN2_LO = vmath_set1_f64(5.49792301870837557286e-14);
    const vmath_vf64 v_magic = vmath_set1_f64(6755399441055744.0);
    const vmath_vu64 u_magic = vmath_set1_u64(0x4338000000000000ULL);
    const vmath_vu64 u_3ff = vmath_set1_u64(0x3FFULL);
    const vmath_vf64 v_zero = vmath_set1_f64(0.0);
    const vmath_vf64 v_one = vmath_set1_f64(1.0);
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
    vmath_vf64 p = vmath_add_f64(vmath_add_f64(p_lo, p_mid), p_hi);

    vmath_vf64 r3 = vmath_mul_f64(r2, r);
    vmath_vf64 q = vmath_sub_f64(vmath_add_f64(vmath_mul_f64(vmath_set1_f64(0.5), r2), vmath_mul_f64(r3, p)), r_lo);
    vmath_vf64 er_m1 = vmath_add_f64(r_hi, q);

    vmath_vu64 u_54 = vmath_set1_u64(54ULL);
    vmath_vm64 m_gt54 = vmath_cmpgt_i64(k, u_54);
    vmath_vu64 k_neg = vmath_sel_u64(m_gt54, u_54, k);
    vmath_vf64 twomk = vmath_sel_f64(m_gt54, v_zero, vmath_as_f64(vmath_slli_u64(vmath_sub_u64(u_3ff, k_neg), 52)));
    vmath_vf64 base = vmath_sub_f64(v_one, twomk);

    vmath_vu64 u_zero = vmath_set1_u64(0ULL);
    vmath_vf64 y_pos = vmath_add_f64(vmath_add_f64(base, r_hi), q);
    vmath_vf64 y_neg = vmath_add_f64(base, er_m1);
    vmath_vf64 y = vmath_sel_f64(vmath_cmpeq_u64(k, u_zero), er_m1,
                                 vmath_sel_f64(vmath_cmplt_i64(k, u_zero), y_neg, y_pos));

    vmath_vu64 u_512 = vmath_set1_u64(512ULL);
    vmath_vu64 k1 = vmath_sel_u64(vmath_cmpgt_i64(k, u_512), u_512, k);
    vmath_vu64 k2 = vmath_sub_u64(k, k1);
    vmath_vf64 s1 = vmath_as_f64(vmath_slli_u64(vmath_add_u64(u_3ff, k1), 52));
    vmath_vf64 s2 = vmath_as_f64(vmath_slli_u64(vmath_add_u64(u_3ff, k2), 52));
    vmath_vf64 res = vmath_mul_f64(vmath_mul_f64(y, s1), s2);

    res = vmath_sel_f64(m_zero, x, res);
    res = vmath_sel_f64(m_udf, v_neg1, res);
    res = vmath_sel_f64(m_ovf, v_inf, res);
    res = vmath_sel_f64(m_nan, x, res);
    return res;
}

VMATH_INLINE vmath_vf64 vmath_vec_asinh_f64(vmath_vf64 x) {
    const vmath_vf64 v_one = vmath_set1_f64(1.0);
    const vmath_vf64 v_zero = vmath_set1_f64(0.0);
    const vmath_vf64 v_inf = vmath_set1_f64(INFINITY);
    const vmath_vf64 v_big = vmath_set1_f64(268435456.0); /* 2^28 */
    const vmath_vf64 LN2_HI = vmath_set1_f64(6.93147180369123816490e-01);
    const vmath_vf64 LN2_LO = vmath_set1_f64(1.90821492927058770002e-10);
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
    vmath_vf64 ax2 = vmath_mul_f64(ax_safe, ax_safe);
    vmath_vf64 denom = vmath_add_f64(v_one, vmath_sqrt_vf64(vmath_add_f64(v_one, ax2)));
    vmath_vf64 t_norm = vmath_add_f64(ax_safe, vmath_div_f64(ax2, denom));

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
    vmath_vf64 mag_big = vmath_add_f64(vmath_mul_f64(kp1, LN2_HI), vmath_add_f64(log_val, vmath_mul_f64(kp1, LN2_LO)));

    vmath_vf64 mag = vmath_sel_f64(m_big, mag_big, log_val);
    vmath_vf64 signed_mag = vmath_as_f64(vmath_or_u64(vmath_as_u64(mag), sign_bit));
    return vmath_sel_f64(m_passthrough, x, signed_mag);
}

VMATH_INLINE vmath_vf64 vmath_vec_exp_hl_f64(vmath_vf64 x_hi, vmath_vf64 x_lo) {
    const vmath_vf64 INV_LN2 = vmath_set1_f64(1.44269504088896338700e+00);
    const vmath_vf64 LN2_HI = vmath_set1_f64(6.93147180559890330187e-01);
    const vmath_vf64 LN2_LO = vmath_set1_f64(5.49792301870837557286e-14);
    const vmath_vf64 v_magic = vmath_set1_f64(6755399441055744.0);
    const vmath_vu64 u_magic = vmath_set1_u64(0x4338000000000000ULL);
    const vmath_vu64 u_3ff = vmath_set1_u64(0x3FFULL);
    const vmath_vf64 v_zero = vmath_set1_f64(0.0);
    const vmath_vf64 v_one = vmath_set1_f64(1.0);
    const vmath_vf64 v_inf = vmath_set1_f64(INFINITY);

    vmath_vf64 x = vmath_add_f64(x_hi, x_lo);
    vmath_vm64 m_nan = vmath_isnan_f64(x);
    vmath_vm64 m_ovf = vmath_cmpgt_f64(x, vmath_set1_f64(709.78271289338397));
    vmath_vm64 m_udf = vmath_cmplt_f64(x, vmath_set1_f64(-745.13321910194122));
    vmath_vm64 m_spec = vmath_or_m64(m_nan, vmath_or_m64(m_ovf, m_udf));

    vmath_vf64 xh_s = vmath_sel_f64(m_spec, v_zero, x_hi);
    vmath_vf64 xl_s = vmath_sel_f64(m_spec, v_zero, x_lo);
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
    vmath_vf64 res = vmath_mul_f64(vmath_mul_f64(vmath_mul_f64(y, s1), s2), s3);

    res = vmath_sel_f64(m_udf, v_zero, res);
    res = vmath_sel_f64(m_ovf, v_inf, res);
    res = vmath_sel_f64(m_nan, x, res);
    return res;
}

VMATH_INLINE vmath_vf64 vmath_vec_pow_pos_a_f64(
    vmath_vf64 x_in, double a, double a_hi, double a_lo, int a_is_int, int a_is_odd
) {
    const vmath_vf64 v_zero = vmath_set1_f64(0.0);
    const vmath_vf64 v_one = vmath_set1_f64(1.0);
    const vmath_vf64 v_two = vmath_set1_f64(2.0);
    const vmath_vf64 v_half = vmath_set1_f64(0.5);
    const vmath_vf64 v_inf = vmath_set1_f64(INFINITY);
    const vmath_vf64 v_nan = vmath_set1_f64(NAN);
    const vmath_vf64 v_min_norm = vmath_set1_f64(2.2250738585072014e-308);
    const vmath_vf64 v_2p54 = vmath_set1_f64(18014398509481984.0);
    const vmath_vf64 v_split = vmath_set1_f64(134217729.0);
    const vmath_vf64 v_magic = vmath_set1_f64(6755399441055744.0);
    const vmath_vu64 u_magic = vmath_set1_u64(0x4338000000000000ULL);
    const vmath_vu64 u_adj = vmath_set1_u64(0x00095f6200000000ULL);
    const vmath_vu64 u_7ff = vmath_set1_u64(0x7FFULL);
    const vmath_vu64 u_3ff = vmath_set1_u64(0x3FFULL);
    const vmath_vu64 u_mant = vmath_set1_u64(0x000FFFFFFFFFFFFFULL);

    const vmath_vf64 LN2_HI = vmath_set1_f64(6.93147180369123816490e-01);
    const vmath_vf64 LN2_LO = vmath_set1_f64(1.90821492927058770002e-10);
    const vmath_vf64 Lg1 = vmath_set1_f64(6.666666666666735130e-01);
    const vmath_vf64 Lg2 = vmath_set1_f64(3.999999999940941908e-01);
    const vmath_vf64 Lg3 = vmath_set1_f64(2.857142874366239149e-01);
    const vmath_vf64 Lg4 = vmath_set1_f64(2.222219843214978396e-01);
    const vmath_vf64 Lg5 = vmath_set1_f64(1.818357216161805012e-01);
    const vmath_vf64 Lg6 = vmath_set1_f64(1.531383769920937332e-01);
    const vmath_vf64 Lg7 = vmath_set1_f64(1.479819860511658591e-01);

    vmath_vm64 m_nan = vmath_isnan_f64(x_in);
    vmath_vm64 m_neg = vmath_cmplt_f64(x_in, v_zero);
    vmath_vm64 m_zero = vmath_cmpeq_f64(x_in, v_zero);
    vmath_vm64 m_eq1 = vmath_cmpeq_f64(x_in, v_one);
    vmath_vf64 ax = vmath_abs_vf64(x_in);
    vmath_vm64 m_inf = vmath_cmpeq_f64(ax, v_inf);

    vmath_vm64 m_spec = vmath_or_m64(m_nan, vmath_or_m64(m_zero, vmath_or_m64(m_eq1, m_inf)));
    vmath_vf64 xs = vmath_sel_f64(m_spec, v_one, ax);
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

    vmath_vf64 s = vmath_div_f64(f, vmath_add_f64(v_two, f));
    vmath_vf64 w = vmath_mul_f64(s, s);
    vmath_vf64 w2 = vmath_mul_f64(w, w);
    vmath_vf64 t1 = vmath_mul_f64(w, vmath_add_f64(Lg1, vmath_mul_f64(w2, vmath_add_f64(Lg3, vmath_mul_f64(w2, vmath_add_f64(Lg5, vmath_mul_f64(w2, Lg7)))))));
    vmath_vf64 t2 = vmath_mul_f64(w2, vmath_add_f64(Lg2, vmath_mul_f64(w2, vmath_add_f64(Lg4, vmath_mul_f64(w2, Lg6)))));
    vmath_vf64 R = vmath_add_f64(t2, t1);
    vmath_vf64 hfsq = vmath_mul_f64(v_half, vmath_mul_f64(f, f));

    vmath_vf64 t = vmath_mul_f64(k, LN2_HI);
    vmath_vf64 sum_hi = vmath_add_f64(t, f);
    vmath_vf64 sum_lo = vmath_sub_f64(vmath_add_f64(vmath_sub_f64(f, vmath_sub_f64(sum_hi, t)), vmath_mul_f64(k, LN2_LO)),
                                      vmath_sub_f64(hfsq, vmath_mul_f64(s, vmath_add_f64(hfsq, R))));
    vmath_vf64 ln_full = vmath_add_f64(sum_hi, sum_lo);
    vmath_vf64 ln_rem = vmath_add_f64(vmath_sub_f64(sum_hi, ln_full), sum_lo);

    vmath_vf64 c_sp = vmath_mul_f64(ln_full, v_split);
    vmath_vf64 l_hi = vmath_sub_f64(c_sp, vmath_sub_f64(c_sp, ln_full));
    vmath_vf64 l_lo = vmath_add_f64(vmath_sub_f64(ln_full, l_hi), ln_rem);

    vmath_vf64 p_hi = vmath_mul_f64(vmath_set1_f64(a_hi), l_hi);
    vmath_vf64 p_lo = vmath_add_f64(vmath_mul_f64(vmath_set1_f64(a_lo), l_hi), vmath_mul_f64(vmath_set1_f64(a), l_lo));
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
VMATH_INLINE void vmath_scale_log1p_u32_f64(
    const uint32_t *xs, double *dst, size_t n,
    double row_scale, int has_s2, double scale2,
    double log_mul, int has_post_r2, double r_mul, int vt_mode
) {
    size_t i = 0u;
#if !defined(VMATH_ISA_SCALAR)
    double eff = has_s2 ? (row_scale * scale2) : row_scale;
    int fast_nonneg = (row_scale >= 0.0) && (!has_s2 || scale2 >= 0.0) && (eff < 1048576.0) && isfinite(eff);
    if ((vt_mode == 0 || vt_mode == 1) && fast_nonneg) {
        const int has_s1 = (row_scale != 1.0);
        const int has_lm = (log_mul != 1.0);
        const vmath_vf64 vs1 = vmath_set1_f64(row_scale);
        const vmath_vf64 vs2 = vmath_set1_f64(scale2);
        const vmath_vf64 vlm = vmath_set1_f64(log_mul);
        const vmath_vf64 vrm = vmath_set1_f64(r_mul);
        const vmath_vf64 v0 = vmath_set1_f64(0.0);

        for (; i + 2u * VMATH_VL64 <= n; i += 2u * VMATH_VL64) {
            vmath_vf64 a0 = vmath_load_u32_f64(xs + i);
            vmath_vf64 a1 = vmath_load_u32_f64(xs + i + VMATH_VL64);
            if (has_s1) { a0 = vmath_mul_f64(a0, vs1); a1 = vmath_mul_f64(a1, vs1); }
            if (has_s2) { a0 = vmath_mul_f64(a0, vs2); a1 = vmath_mul_f64(a1, vs2); }
            a0 = vmath_vec_log1p_nonneg_f64(a0);
            a1 = vmath_vec_log1p_nonneg_f64(a1);
            if (has_lm) { a0 = vmath_mul_f64(a0, vlm); a1 = vmath_mul_f64(a1, vlm); }
            if (has_post_r2) { a0 = vmath_mul_f64(a0, vrm); a1 = vmath_mul_f64(a1, vrm); }
            if (vt_mode == 1) {
                a0 = vmath_roundtrip_f32_f64(a0);
                a1 = vmath_roundtrip_f32_f64(a1);
            }
            a0 = vmath_sel_f64(vmath_cmpeq_f64(a0, v0), v0, a0);
            a1 = vmath_sel_f64(vmath_cmpeq_f64(a1, v0), v0, a1);
            vmath_store_f64(dst + i, a0);
            vmath_store_f64(dst + i + VMATH_VL64, a1);
        }
        for (; i + VMATH_VL64 <= n; i += VMATH_VL64) {
            vmath_vf64 a0 = vmath_load_u32_f64(xs + i);
            if (has_s1) a0 = vmath_mul_f64(a0, vs1);
            if (has_s2) a0 = vmath_mul_f64(a0, vs2);
            a0 = vmath_vec_log1p_nonneg_f64(a0);
            if (has_lm) a0 = vmath_mul_f64(a0, vlm);
            if (has_post_r2) a0 = vmath_mul_f64(a0, vrm);
            if (vt_mode == 1) a0 = vmath_roundtrip_f32_f64(a0);
            a0 = vmath_sel_f64(vmath_cmpeq_f64(a0, v0), v0, a0);
            vmath_store_f64(dst + i, a0);
        }
    } else if (vt_mode == 0 || vt_mode == 1) {
        const int has_s1 = (row_scale != 1.0);
        const int has_lm = (log_mul != 1.0);
        const vmath_vf64 vs1 = vmath_set1_f64(row_scale);
        const vmath_vf64 vs2 = vmath_set1_f64(scale2);
        const vmath_vf64 vlm = vmath_set1_f64(log_mul);
        const vmath_vf64 vrm = vmath_set1_f64(r_mul);
        const vmath_vf64 v0 = vmath_set1_f64(0.0);

        for (; i + VMATH_VL64 <= n; i += VMATH_VL64) {
            vmath_vf64 a0 = vmath_load_u32_f64(xs + i);
            if (has_s1) a0 = vmath_mul_f64(a0, vs1);
            if (has_s2) a0 = vmath_mul_f64(a0, vs2);
            a0 = vmath_vec_log1p_f64(a0);
            if (has_lm) a0 = vmath_mul_f64(a0, vlm);
            if (has_post_r2) a0 = vmath_mul_f64(a0, vrm);
            if (vt_mode == 1) a0 = vmath_roundtrip_f32_f64(a0);
            a0 = vmath_sel_f64(vmath_cmpeq_f64(a0, v0), v0, a0);
            vmath_store_f64(dst + i, a0);
        }
    }
#endif
    for (; i < n; i++) {
        double scaled = (double)xs[i] * row_scale;
        if (has_s2) scaled *= scale2;
        double v = vmath_scalar_log1p_f64(scaled) * log_mul;
        if (has_post_r2) v *= r_mul;
        if (vt_mode == 1) v = (double)(float)v;
        else if (vt_mode == 2) v = trunc(v);
        else if (vt_mode == 3) v = (v != 0.0) ? 1.0 : 0.0;
        dst[i] = (v == 0.0) ? 0.0 : v;
    }
}

VMATH_INLINE void vmath_scale_log1p_u32_f32(
    const uint32_t *xs, float *dst, size_t n,
    double row_scale, int has_s2, double scale2,
    double log_mul, int has_post_r2, double r_mul, int vt_mode
) {
    size_t i = 0u;
#if !defined(VMATH_ISA_SCALAR)
    double eff = has_s2 ? (row_scale * scale2) : row_scale;
    int fast_nonneg = (row_scale >= 0.0) && (!has_s2 || scale2 >= 0.0) && (eff < 1048576.0) && isfinite(eff);
    if ((vt_mode == 0 || vt_mode == 1) && fast_nonneg) {
        const int has_s1 = (row_scale != 1.0);
        const int has_lm = (log_mul != 1.0);
        const vmath_vf64 vs1 = vmath_set1_f64(row_scale);
        const vmath_vf64 vs2 = vmath_set1_f64(scale2);
        const vmath_vf64 vlm = vmath_set1_f64(log_mul);
        const vmath_vf64 vrm = vmath_set1_f64(r_mul);
        const vmath_vf64 v0 = vmath_set1_f64(0.0);

        for (; i + 2u * VMATH_VL64 <= n; i += 2u * VMATH_VL64) {
            vmath_vf64 a0 = vmath_load_u32_f64(xs + i);
            vmath_vf64 a1 = vmath_load_u32_f64(xs + i + VMATH_VL64);
            if (has_s1) { a0 = vmath_mul_f64(a0, vs1); a1 = vmath_mul_f64(a1, vs1); }
            if (has_s2) { a0 = vmath_mul_f64(a0, vs2); a1 = vmath_mul_f64(a1, vs2); }
            a0 = vmath_vec_log1p_nonneg_f64(a0);
            a1 = vmath_vec_log1p_nonneg_f64(a1);
            if (has_lm) { a0 = vmath_mul_f64(a0, vlm); a1 = vmath_mul_f64(a1, vlm); }
            if (has_post_r2) { a0 = vmath_mul_f64(a0, vrm); a1 = vmath_mul_f64(a1, vrm); }
            a0 = vmath_sel_f64(vmath_cmpeq_f64(a0, v0), v0, a0);
            a1 = vmath_sel_f64(vmath_cmpeq_f64(a1, v0), v0, a1);
            vmath_store_f64_to_f32(dst + i, a0);
            vmath_store_f64_to_f32(dst + i + VMATH_VL64, a1);
        }
        for (; i + VMATH_VL64 <= n; i += VMATH_VL64) {
            vmath_vf64 a0 = vmath_load_u32_f64(xs + i);
            if (has_s1) a0 = vmath_mul_f64(a0, vs1);
            if (has_s2) a0 = vmath_mul_f64(a0, vs2);
            a0 = vmath_vec_log1p_nonneg_f64(a0);
            if (has_lm) a0 = vmath_mul_f64(a0, vlm);
            if (has_post_r2) a0 = vmath_mul_f64(a0, vrm);
            a0 = vmath_sel_f64(vmath_cmpeq_f64(a0, v0), v0, a0);
            vmath_store_f64_to_f32(dst + i, a0);
        }
    } else if (vt_mode == 0 || vt_mode == 1) {
        const int has_s1 = (row_scale != 1.0);
        const int has_lm = (log_mul != 1.0);
        const vmath_vf64 vs1 = vmath_set1_f64(row_scale);
        const vmath_vf64 vs2 = vmath_set1_f64(scale2);
        const vmath_vf64 vlm = vmath_set1_f64(log_mul);
        const vmath_vf64 vrm = vmath_set1_f64(r_mul);
        const vmath_vf64 v0 = vmath_set1_f64(0.0);

        for (; i + VMATH_VL64 <= n; i += VMATH_VL64) {
            vmath_vf64 a0 = vmath_load_u32_f64(xs + i);
            if (has_s1) a0 = vmath_mul_f64(a0, vs1);
            if (has_s2) a0 = vmath_mul_f64(a0, vs2);
            a0 = vmath_vec_log1p_f64(a0);
            if (has_lm) a0 = vmath_mul_f64(a0, vlm);
            if (has_post_r2) a0 = vmath_mul_f64(a0, vrm);
            a0 = vmath_sel_f64(vmath_cmpeq_f64(a0, v0), v0, a0);
            vmath_store_f64_to_f32(dst + i, a0);
        }
    }
#endif
    for (; i < n; i++) {
        double scaled = (double)xs[i] * row_scale;
        if (has_s2) scaled *= scale2;
        double v = vmath_scalar_log1p_f64(scaled) * log_mul;
        if (has_post_r2) v *= r_mul;
        if (vt_mode == 1) v = (double)(float)v;
        else if (vt_mode == 2) v = trunc(v);
        else if (vt_mode == 3) v = (v != 0.0) ? 1.0 : 0.0;
        v = (v == 0.0) ? 0.0 : v;
        dst[i] = (float)v;
    }
}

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
    const vmath_vf64 v_big = vmath_set1_f64(268435456.0); /* 2^28 */
    const vmath_vu64 u_sign = vmath_set1_u64(0x8000000000000000ULL);

    for (; i + 2u * VMATH_VL64 <= n; i += 2u * VMATH_VL64) {
        vmath_vf64 x0 = vmath_load_f64(src + i);
        vmath_vf64 x1 = vmath_load_f64(src + i + VMATH_VL64);
        vmath_vf64 ax0 = vmath_abs_vf64(x0);
        vmath_vf64 ax1 = vmath_abs_vf64(x1);
        /* Fast normal domain: all lanes finite with `|x| < 2^28` (true on ~100% of biological inputs!) */
        if (!vmath_any_m64(vmath_or_m64(vmath_cmpnge_f64(v_big, ax0), vmath_cmpnge_f64(v_big, ax1)))) {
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
        v = vmath_sel_f64(vmath_cmplt_f64(v, vlo), vlo, v);
        v = vmath_sel_f64(vmath_cmpgt_f64(v, vhi), vhi, v);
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

#endif /* VMATH_H */
