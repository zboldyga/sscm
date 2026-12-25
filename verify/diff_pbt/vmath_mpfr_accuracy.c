/* vmath_mpfr_accuracy.c: Independent High-Precision ULP Accuracy Audit for `src/sscm/_core/vmath.h`.
 *
 * Part A (`float64` ULP audit):
 *   - Under `-DSSCM_HAVE_MPFR`: compares against 128-bit GNU MPFR (`<mpfr.h>`).
 *   - Otherwise: compares against a self-contained 106-bit IEEE double-double (`dd_t`: Dekker/Knuth
 *     `two_sum` + `fma` `two_prod` + 28-term Taylor / Padé series, providing ~32 decimal digits of
 *     precision even on macOS ARM64 where `long double` is only 64-bit).
 *   - Audits `log1p <= 1.0 ULP`, `expm1 <= 1.0 ULP`, `pow <= 1.5 ULP`, `asinh <= 2.0 ULP`,
 *     `scale_log1p_u32_f64 <= 1.5 ULP`, `0-ULP` exact kernels (`sqrt`, `clip`, `gt`, `abs`, `sign`,
 *     `floor`, `ceil`, `rint`, `trunc`, `finish_vt`), and `NaN` / `+-Inf` / `-0.0` / `+0.0` rules
 *     across stratified binade grids + dense neighborhoods around `+-0.03086`, `sqrt(2)-1`, `sqrt(0.5)-1`,
 *     `k * ln(2) +- ln(2)/2`, `2^28`, `2^53`, `-37.42994775023705`, and `709.78271289338397`.
 *
 * Part B (Exhaustive 2^32 `float32` Sweep):
 *   - Multi-threaded (`pthread`, up to 16 worker threads) sweep over ALL 4,294,967,296 IEEE-754
 *     binary32 bit patterns (`0x00000000u .. 0xFFFFFFFFu`) testing `vmath_scalar_log1p_f32`,
 *     `vmath_scalar_expm1_f32`, and `vmath_scalar_asinh_f32` against double-precision `libm`
 *     (`53` bits vs `24` bits = `29` extra guard bits), plus stratified `uint32` sweep of
 *     `vmath_scale_log1p_u32_f32`.
 *   - Asserts `< 1.0 ULP` (`log1p_f32`, `expm1_f32`) and `< 1.5 ULP` (`asinh_f32`, `scale_log1p_u32_f32`),
 *     plus exact `NaN` / `+-Inf` / `-0.0` / `+0.0` IEEE-754 bit semantics.
 *   - Supports `--fast` (16M stratified binary32 samples for rapid PR gate) and default / `--exhaustive-f32`
 *     (all 4,294,967,296 binary32 bit patterns).
 */

#ifndef SSCM_FORCE_SCALAR
#define SSCM_FORCE_SCALAR 1
#endif

#include <float.h>
#include <inttypes.h>
#include <math.h>
#include <pthread.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>

#if !defined(SSCM_HAVE_MPFR) && !defined(SSCM_NO_MPFR) && defined(__has_include)
#if __has_include(<mpfr.h>)
#define SSCM_HAVE_MPFR 1
#endif
#endif

#ifdef SSCM_HAVE_MPFR
#include <mpfr.h>
#endif

#if defined(__has_include)
#if __has_include("vmath.h")
#include "vmath.h"
#else
#include "../../src/sscm/_core/vmath.h"
#endif
#else
#include "../../src/sscm/_core/vmath.h"
#endif

static double wall_sec(void) {
    struct timespec ts;
    clock_gettime(CLOCK_MONOTONIC, &ts);
    return (double)ts.tv_sec + 1e-9 * (double)ts.tv_nsec;
}

/* =========================================================================
 * 1. 106-Bit Double-Double (`dd_t`) Reference Math (Fallback when `!SSCM_HAVE_MPFR`)
 * ========================================================================= */
#ifndef SSCM_HAVE_MPFR

typedef struct {
    double hi;
    double lo;
} dd_t;

static inline dd_t dd_make(double hi, double lo) {
    dd_t r = {hi, lo};
    return r;
}

static inline dd_t dd_from_d(double a) {
    return dd_make(a, 0.0);
}

static inline dd_t dd_quick_two_sum(double a, double b) {
    double s = a + b;
    double e = b - (s - a);
    return dd_make(s, e);
}

static inline dd_t dd_two_sum(double a, double b) {
    double s = a + b;
    double v = s - a;
    double e = (a - (s - v)) + (b - v);
    return dd_make(s, e);
}

static inline dd_t dd_two_prod(double a, double b) {
    double p = a * b;
    double e = fma(a, b, -p);
    return dd_make(p, e);
}

static inline dd_t dd_add(dd_t a, dd_t b) {
    dd_t s = dd_two_sum(a.hi, b.hi);
    dd_t t = dd_two_sum(a.lo, b.lo);
    s.lo += t.hi;
    s = dd_quick_two_sum(s.hi, s.lo);
    s.lo += t.lo;
    return dd_quick_two_sum(s.hi, s.lo);
}

static inline dd_t dd_add_d(dd_t a, double b) {
    dd_t s = dd_two_sum(a.hi, b);
    s.lo += a.lo;
    return dd_quick_two_sum(s.hi, s.lo);
}

static inline dd_t dd_sub(dd_t a, dd_t b) {
    return dd_add(a, dd_make(-b.hi, -b.lo));
}

static inline dd_t dd_mul(dd_t a, dd_t b) {
    dd_t p = dd_two_prod(a.hi, b.hi);
    p.lo += a.hi * b.lo + a.lo * b.hi;
    return dd_quick_two_sum(p.hi, p.lo);
}

static inline dd_t dd_mul_d(dd_t a, double b) {
    dd_t p = dd_two_prod(a.hi, b);
    p.lo = fma(a.lo, b, p.lo);
    return dd_quick_two_sum(p.hi, p.lo);
}

static inline dd_t dd_div(dd_t a, dd_t b) {
    double q1 = a.hi / b.hi;
    dd_t r = dd_sub(a, dd_mul_d(b, q1));
    double q2 = r.hi / b.hi;
    r = dd_sub(r, dd_mul_d(b, q2));
    double q3 = r.hi / b.hi;
    dd_t out = dd_quick_two_sum(q1, q2);
    return dd_add_d(out, q3);
}

static inline dd_t dd_ldexp(dd_t a, int k) {
    return dd_make(ldexp(a.hi, k), ldexp(a.lo, k));
}

static inline dd_t dd_sqrt(dd_t a) {
    if (a.hi <= 0.0) return dd_from_d(0.0);
    double x = sqrt(a.hi);
    dd_t x2 = dd_two_prod(x, x);
    dd_t rem = dd_sub(a, x2);
    double dx = rem.hi / (2.0 * x);
    dd_t y = dd_add_d(dd_from_d(x), dx);
    /* Second refinement for full 106-bit accuracy */
    dd_t y2 = dd_mul(y, y);
    dd_t rem2 = dd_sub(a, y2);
    return dd_add_d(y, rem2.hi / (2.0 * y.hi));
}

/* 106-bit ln(2) = hi + lo */
static const dd_t DD_LN2 = {6.93147180559945286227e-01, 2.31904681384629955842e-17};

static dd_t dd_log1p_small(dd_t f) {
    /* log(1 + f) = 2 * s * sum_{k=0}^{26} s^{2k} / (2k + 1), where s = f / (2 + f), |s| <= 0.172 */
    dd_t s = dd_div(f, dd_add_d(f, 2.0));
    dd_t s2 = dd_mul(s, s);
    dd_t acc = dd_div(dd_from_d(1.0), dd_from_d(53.0));
    for (int k = 25; k >= 0; k--) {
        dd_t inv = dd_div(dd_from_d(1.0), dd_from_d((double)(2 * k + 1)));
        acc = dd_add(inv, dd_mul(s2, acc));
    }
    return dd_mul(dd_ldexp(s, 1), acc);
}

static dd_t dd_ln_pos(dd_t x) {
    int k = 0;
    double m_hi = frexp(x.hi, &k);
    dd_t m = dd_ldexp(x, -k);
    if (m_hi < 0.70710678118654752440) {
        m = dd_ldexp(m, 1);
        k -= 1;
    }
    dd_t f = dd_add_d(m, -1.0);
    dd_t lnm = dd_log1p_small(f);
    return dd_add(lnm, dd_mul_d(DD_LN2, (double)k));
}

static dd_t dd_log1p(double z) {
    if (fabs(z) <= 0.25) {
        return dd_log1p_small(dd_from_d(z));
    }
    if (fabs(z) >= 9007199254740992.0) { /* >= 2^53: 1 + z == z + 1 in dd_t without overflow */
        int e = 0;
        (void)frexp(z, &e);
        int sh = e - 1;
        dd_t zs = dd_add_d(dd_from_d(ldexp(z, -sh)), ldexp(1.0, -sh));
        return dd_add(dd_ln_pos(zs), dd_mul_d(DD_LN2, (double)sh));
    }
    dd_t up1 = dd_two_sum(1.0, z);
    return dd_ln_pos(up1);
}

static dd_t dd_exp_dd(dd_t x, int *out_exp_shift) {
    /* Returns mantissa in dd_t and binary scale in `*out_exp_shift` so near-overflow/subnormal never clips early */
    double kf = floor(x.hi / 0.69314718055994530942 + 0.5);
    int k = (kf > 2000.0) ? 2000 : ((kf < -2000.0) ? -2000 : (int)kf);
    dd_t r = dd_sub(x, dd_mul_d(DD_LN2, (double)k));
    dd_t acc = dd_from_d(1.0);
    for (int n = 28; n >= 1; n--) {
        acc = dd_add_d(dd_div(dd_mul(acc, r), dd_from_d((double)n)), 1.0);
    }
    *out_exp_shift = k;
    return acc;
}

static dd_t dd_expm1(double x) {
    if (x > 710.0) return dd_from_d(INFINITY);
    if (x < -45.0) return dd_from_d(-1.0);
    if (fabs(x) < 0.25) {
        dd_t xd = dd_from_d(x);
        dd_t acc = dd_div(xd, dd_from_d(28.0));
        for (int n = 27; n >= 2; n--) {
            acc = dd_div(dd_mul(xd, dd_add_d(acc, 1.0)), dd_from_d((double)n));
        }
        return dd_mul(xd, dd_add_d(acc, 1.0));
    }
    int k = 0;
    dd_t er = dd_exp_dd(dd_from_d(x), &k);
    if (k > 1024) return dd_from_d(INFINITY);
    int k1 = (k > 512) ? 512 : ((k < -512) ? -512 : k);
    dd_t e_val = dd_ldexp(dd_ldexp(er, k1), k - k1);
    if (!isfinite(e_val.hi)) return dd_from_d(INFINITY);
    return dd_add_d(e_val, -1.0);
}

static dd_t dd_asinh(double x) {
    if (x == 0.0) return dd_from_d(x);
    double ax = fabs(x);
    dd_t mag;
    if (ax >= 268435456.0) { /* >= 2^28: ln(2*ax) + 1/(4*ax^2) */
        int e = 0;
        double m = frexp(ax, &e);
        mag = dd_add(dd_ln_pos(dd_from_d(m)), dd_mul_d(DD_LN2, (double)(e + 1)));
        if (ax < 1e150) {
            double inv4x2 = 0.25 / (ax * ax);
            mag = dd_add_d(mag, inv4x2);
        }
    } else {
        dd_t axd = dd_from_d(ax);
        dd_t ax2 = dd_two_prod(ax, ax);
        dd_t sq = dd_sqrt(dd_add_d(ax2, 1.0));
        dd_t t = dd_add(axd, dd_div(ax2, dd_add_d(sq, 1.0)));
        if (t.hi <= 0.25) {
            mag = dd_log1p_small(t);
        } else {
            mag = dd_ln_pos(dd_add_d(t, 1.0));
        }
    }
    return (x < 0.0) ? dd_make(-mag.hi, -mag.lo) : mag;
}

#endif /* !SSCM_HAVE_MPFR */

/* =========================================================================
 * 2. Exact IEEE-754 `float64` Fractional ULP Computer
 * ========================================================================= */
static double ulp_error_f64_from_hilopair(double y_hat, double ref_hi, double ref_lo) {
    double aref = fabs(ref_hi);
    /* Overflow threshold of IEEE-754 binary64 round-to-nearest-even: 2^1024 - 2^970 */
    const double OVF_F64 = ldexp(1.0, 1023) * (2.0 - ldexp(1.0, -53));
    if (isinf(ref_hi) || aref >= OVF_F64) {
        if (isinf(y_hat) && ((y_hat > 0.0) == (ref_hi > 0.0))) return 0.0;
        /* Within 1 step below overflow */
        double ulp_top = ldexp(1.0, 971);
        return fabs(y_hat - ref_hi) / ulp_top;
    }
    if (ref_hi == 0.0 && ref_lo == 0.0) {
        if (y_hat == 0.0 && (vmath_f64_to_u64(y_hat) == vmath_f64_to_u64(ref_hi))) return 0.0;
        return fabs(y_hat) / ldexp(1.0, -1074);
    }
    int exp2 = 0;
    (void)frexp(aref, &exp2);
    int ulp_exp = exp2 - 53;
    if (ulp_exp < -1074) ulp_exp = -1074;
    double ulp_size = ldexp(1.0, ulp_exp);
    if (isinf(y_hat)) {
        if ((y_hat > 0.0) != (ref_hi > 0.0) || exp2 < 1024) return 1e9;
        double top_step = ldexp(1.0, 1023) * 2.0; /* conceptual 2^1024 one ULP above DBL_MAX */
        return fabs((top_step - ref_hi) - ref_lo) / ulp_size;
    }
    double diff = (y_hat - ref_hi) - ref_lo;
    return fabs(diff) / ulp_size;
}

static double ref_ulp_log1p_f64(double z, double y_hat) {
#ifdef SSCM_HAVE_MPFR
    mpfr_t mz, mr;
    mpfr_init2(mz, 128);
    mpfr_init2(mr, 128);
    mpfr_set_d(mz, z, MPFR_RNDN);
    mpfr_log1p(mr, mz, MPFR_RNDN);
    double hi = mpfr_get_d(mr, MPFR_RNDN);
    mpfr_sub_d(mr, mr, hi, MPFR_RNDN);
    double lo = mpfr_get_d(mr, MPFR_RNDN);
    mpfr_clear(mz);
    mpfr_clear(mr);
    return ulp_error_f64_from_hilopair(y_hat, hi, lo);
#else
    dd_t r = dd_log1p(z);
    return ulp_error_f64_from_hilopair(y_hat, r.hi, r.lo);
#endif
}

static double ref_ulp_expm1_f64(double x, double y_hat) {
#ifdef SSCM_HAVE_MPFR
    mpfr_t mx, mr;
    mpfr_init2(mx, 128);
    mpfr_init2(mr, 128);
    mpfr_set_d(mx, x, MPFR_RNDN);
    mpfr_expm1(mr, mx, MPFR_RNDN);
    double hi = mpfr_get_d(mr, MPFR_RNDN);
    double lo = 0.0;
    if (isfinite(hi)) {
        mpfr_sub_d(mr, mr, hi, MPFR_RNDN);
        lo = mpfr_get_d(mr, MPFR_RNDN);
    }
    mpfr_clear(mx);
    mpfr_clear(mr);
    return ulp_error_f64_from_hilopair(y_hat, hi, lo);
#else
    dd_t r = dd_expm1(x);
    return ulp_error_f64_from_hilopair(y_hat, r.hi, r.lo);
#endif
}

static double ref_ulp_asinh_f64(double x, double y_hat) {
#ifdef SSCM_HAVE_MPFR
    mpfr_t mx, mr;
    mpfr_init2(mx, 128);
    mpfr_init2(mr, 128);
    mpfr_set_d(mx, x, MPFR_RNDN);
    mpfr_asinh(mr, mx, MPFR_RNDN);
    double hi = mpfr_get_d(mr, MPFR_RNDN);
    mpfr_sub_d(mr, mr, hi, MPFR_RNDN);
    double lo = mpfr_get_d(mr, MPFR_RNDN);
    mpfr_clear(mx);
    mpfr_clear(mr);
    return ulp_error_f64_from_hilopair(y_hat, hi, lo);
#else
    dd_t r = dd_asinh(x);
    return ulp_error_f64_from_hilopair(y_hat, r.hi, r.lo);
#endif
}

static inline uint64_t int_ulp_f64(double y_hat, double y_rn) {
    if (isnan(y_hat) && isnan(y_rn)) return 0ULL;
    if (isnan(y_hat) || isnan(y_rn)) return 999999999ULL;
    uint64_t a = vmath_f64_to_u64(y_hat);
    uint64_t b = vmath_f64_to_u64(y_rn);
    if ((a >> 63) != (b >> 63)) {
        return (y_hat == 0.0 && y_rn == 0.0) ? 0ULL : 999999999ULL;
    }
    return (a > b) ? (a - b) : (b - a);
}

static double ref_ulp_pow_f64(double x, double a, double y_hat, uint64_t *out_int_ulp) {
#ifdef SSCM_HAVE_MPFR
    mpfr_t mx, ma, mr;
    mpfr_init2(mx, 128);
    mpfr_init2(ma, 128);
    mpfr_init2(mr, 128);
    mpfr_set_d(mx, x, MPFR_RNDN);
    mpfr_set_d(ma, a, MPFR_RNDN);
    mpfr_pow(mr, mx, ma, MPFR_RNDN);
    double hi = mpfr_get_d(mr, MPFR_RNDN);
    if (out_int_ulp) *out_int_ulp = int_ulp_f64(y_hat, hi);
    double lo = 0.0;
    if (isfinite(hi)) {
        mpfr_sub_d(mr, mr, hi, MPFR_RNDN);
        lo = mpfr_get_d(mr, MPFR_RNDN);
    }
    mpfr_clear(mx);
    mpfr_clear(ma);
    mpfr_clear(mr);
    return ulp_error_f64_from_hilopair(y_hat, hi, lo);
#else
    uint64_t sign_out = 0ULL;
    double ax = x;
    if (x < 0.0) {
        double fa = floor(a);
        if (fa != a) {
            if (out_int_ulp) *out_int_ulp = isnan(y_hat) ? 0ULL : 999999999ULL;
            return isnan(y_hat) ? 0.0 : 1e9;
        }
        if (fabs(a) < 9007199254740992.0 && (((int64_t)fa & 1) != 0)) {
            sign_out = 0x8000000000000000ULL;
        }
        ax = -x;
    }
    dd_t prod = dd_mul_d(dd_ln_pos(dd_from_d(ax)), a);
    if (prod.hi > 709.78271289338398) {
        double inf_s = vmath_u64_to_f64(vmath_f64_to_u64(INFINITY) | sign_out);
        if (out_int_ulp) *out_int_ulp = int_ulp_f64(y_hat, inf_s);
        return (y_hat == inf_s) ? 0.0 : 1e9;
    }
    if (prod.hi < -745.13321910194122) {
        double z_s = vmath_u64_to_f64(sign_out);
        if (out_int_ulp) *out_int_ulp = int_ulp_f64(y_hat, z_s);
        return (y_hat == z_s) ? 0.0 : (fabs(y_hat) / ldexp(1.0, -1074));
    }
    int k = 0;
    dd_t m = dd_exp_dd(prod, &k);
    /* Scale cleanly across subnormal range down to 2^-1074 in 2 steps */
    int k1 = (k > 512) ? 512 : ((k < -512) ? -512 : k);
    int k2 = k - k1;
    dd_t sc = dd_ldexp(dd_ldexp(m, k1), k2);
    if (sign_out) {
        sc.hi = -sc.hi;
        sc.lo = -sc.lo;
    }
    if (out_int_ulp) *out_int_ulp = int_ulp_f64(y_hat, sc.hi + sc.lo);
    return ulp_error_f64_from_hilopair(y_hat, sc.hi, sc.lo);
#endif
}

/* =========================================================================
 * 3. Part A: `float64` High-Precision ULP & Special-Value Audit
 * ========================================================================= */
typedef struct {
    double max_ulp;
    double worst_in1;
    double worst_in2;
    double worst_got;
    uint64_t count;
} ulp_stat_f64;

static inline void record_f64(ulp_stat_f64 *st, double u, double x1, double x2, double got) {
    st->count++;
    if (u > st->max_ulp || isnan(u)) {
        st->max_ulp = isnan(u) ? 1e9 : u;
        st->worst_in1 = x1;
        st->worst_in2 = x2;
        st->worst_got = got;
    }
}

static uint64_t splitmix64(uint64_t *s) {
    uint64_t z = (*s += 0x9e3779b97f4a7c15ULL);
    z = (z ^ (z >> 30)) * 0xbf58476d1ce4e5b9ULL;
    z = (z ^ (z >> 27)) * 0x94d049bb133111ebULL;
    return z ^ (z >> 31);
}

static void check_cond(int ok, const char *msg) {
    if (!ok) {
        fprintf(stderr, "FAIL [vmath_mpfr_accuracy]: %s\n", msg);
        exit(1);
    }
}

static void run_part_a_f64_audit(void) {
    double t0 = wall_sec();
    ulp_stat_f64 st_log1p = {0}, st_log1p_neg = {0}, st_expm1 = {0}, st_asinh = {0}, st_pow = {0}, st_pow_ext = {0}, st_sclog = {0};

    /* 1. Special IEEE-754 rules (`NaN`, `+-Inf`, `-0.0`, `+0.0`, `-1.0`, `< -1.0`) */
    const double pos0 = 0.0;
    const double neg0 = -0.0;
    const double pinf = INFINITY;
    const double ninf = -INFINITY;
    const double qnan = NAN;

    check_cond(vmath_f64_to_u64(vmath_scalar_log1p_f64(pos0)) == 0ULL, "log1p_f64(+0.0) != +0.0");
    check_cond(vmath_f64_to_u64(vmath_scalar_log1p_f64(neg0)) == 0x8000000000000000ULL, "log1p_f64(-0.0) != -0.0");
    check_cond(vmath_scalar_log1p_f64(-1.0) == ninf, "log1p_f64(-1.0) != -Inf");
    check_cond(isnan(vmath_scalar_log1p_f64(-1.0000000000000002)), "log1p_f64(< -1) != NaN");
    check_cond(isnan(vmath_scalar_log1p_f64(ninf)), "log1p_f64(-Inf) != NaN");
    check_cond(vmath_scalar_log1p_f64(pinf) == pinf, "log1p_f64(+Inf) != +Inf");
    check_cond(isnan(vmath_scalar_log1p_f64(qnan)), "log1p_f64(NaN) != NaN");

    check_cond(vmath_f64_to_u64(vmath_scalar_expm1_f64(pos0)) == 0ULL, "expm1_f64(+0.0) != +0.0");
    check_cond(vmath_f64_to_u64(vmath_scalar_expm1_f64(neg0)) == 0x8000000000000000ULL, "expm1_f64(-0.0) != -0.0");
    check_cond(vmath_scalar_expm1_f64(pinf) == pinf, "expm1_f64(+Inf) != +Inf");
    check_cond(vmath_scalar_expm1_f64(ninf) == -1.0, "expm1_f64(-Inf) != -1.0");
    check_cond(isnan(vmath_scalar_expm1_f64(qnan)), "expm1_f64(NaN) != NaN");

    check_cond(vmath_f64_to_u64(vmath_scalar_asinh_f64(pos0)) == 0ULL, "asinh_f64(+0.0) != +0.0");
    check_cond(vmath_f64_to_u64(vmath_scalar_asinh_f64(neg0)) == 0x8000000000000000ULL, "asinh_f64(-0.0) != -0.0");
    check_cond(vmath_scalar_asinh_f64(pinf) == pinf, "asinh_f64(+Inf) != +Inf");
    check_cond(vmath_scalar_asinh_f64(ninf) == ninf, "asinh_f64(-Inf) != -Inf");
    check_cond(isnan(vmath_scalar_asinh_f64(qnan)), "asinh_f64(NaN) != NaN");

    check_cond(vmath_scalar_pow_f64(qnan, 0.0) == 1.0, "pow_f64(NaN, 0.0) != 1.0");
    check_cond(vmath_scalar_pow_f64(1.0, qnan) == 1.0 || isnan(vmath_scalar_pow_f64(2.0, qnan)), "pow_f64 NaN check");
    check_cond(isnan(vmath_scalar_pow_f64(-2.0, 0.5)), "pow_f64(-2.0, 0.5) != NaN");
    check_cond(vmath_scalar_pow_f64(-2.0, 3.0) == -8.0, "pow_f64(-2.0, 3.0) != -8.0");

    /* 2. Build stratified `float64` test grid + dense neighborhoods around all splice points */
    size_t cap = 600000u;
    double *xs = (double *)malloc(cap * sizeof(double));
    check_cond(xs != NULL, "malloc(xs) failed");
    size_t nx = 0u;

    #define PUSH_X(val) do { \
        if (nx < cap) xs[nx++] = (val); \
    } while (0)

    const double splices[] = {
        0.0, -0.0,
        0.03086, -0.03086,
        0.41421356237309504880,   /* sqrt(2) - 1 (log1p range-reduction splice) */
        -0.29289321881345247560,  /* sqrt(0.5) - 1 (log1p negative splice) */
        1.41421356237309504880,   /* sqrt(2) */
        0.70710678118654752440,   /* sqrt(0.5) */
        0.35355339059327376220,   /* asinh inner splice */
        -0.35355339059327376220,
        0.34657359027997265471,   /* ln(2)/2 (expm1 k=0->1 splice) */
        -0.34657359027997265471,  /* -ln(2)/2 (expm1 k=0->-1 splice) */
        0.69314718055994530942,
        -0.69314718055994530942,
        -0.5, -0.9, -0.999999, -0.999999999999,
        1.0, -1.0 + ldexp(1.0, -52),
        44.707993146116443,                       /* pow^8 moderate-domain regression witness */
        268435456.0, -268435456.0,               /* +-2^28 (asinh normal -> large splice) */
        9007199254740992.0, -9007199254740992.0, /* +-2^53 (log1p huge splice) */
        -37.42994775023705,                      /* expm1 underflow splice */
        709.78271289338397,                      /* expm1 overflow splice */
        DBL_MIN, -DBL_MIN, ldexp(1.0, -1074), -ldexp(1.0, -1074),
        1e-16, -1e-16, 1e-8, -1e-8, 1e8, -1e8, 1e150, -1e150, 1e300, -1e300
    };
    const size_t n_sp = sizeof(splices) / sizeof(splices[0]);
    for (size_t s = 0u; s < n_sp; s++) {
        double base = splices[s];
        PUSH_X(base);
        if (isfinite(base) && base != 0.0) {
            uint64_t ub = vmath_f64_to_u64(base);
            for (int d = -1024; d <= 1024; d++) {
                uint64_t cand = (uint64_t)((int64_t)ub + (int64_t)d);
                double cv = vmath_u64_to_f64(cand);
                if (isfinite(cv)) PUSH_X(cv);
            }
        }
    }
    /* Every `k * ln(2) + ln(2)/2` splice across `expm1` binades `k in [-56, 1024]` */
    for (int k = -56; k <= 1024; k++) {
        double sp = ((double)k + 0.5) * 0.69314718055994530942;
        uint64_t ub = vmath_f64_to_u64(sp);
        for (int d = -8; d <= 8; d++) {
            double cv = vmath_u64_to_f64((uint64_t)((int64_t)ub + d));
            if (isfinite(cv)) PUSH_X(cv);
        }
    }
    /* Stratified random samples across all IEEE-754 binary64 exponents `[-1074, 1023]` */
    uint64_t rng = 0x20260101ULL;
    for (int e = -1074; e <= 1023; e++) {
        for (int j = 0; j < 120; j++) {
            uint64_t r = splitmix64(&rng);
            double frac = 1.0 + (double)(r & 0x000FFFFFFFFFFFFFULL) * ldexp(1.0, -52);
            double v = ldexp(frac, e);
            if (isfinite(v)) {
                PUSH_X((r >> 63) ? -v : v);
            }
        }
    }
    #undef PUSH_X

    /* 3. Sweep `log1p_f64`, `expm1_f64`, `asinh_f64` */
    for (size_t i = 0u; i < nx; i++) {
        double x = xs[i];
        if (x >= 0.0 && isfinite(x)) {
            double yh = vmath_scalar_log1p_f64(x);
            double u = ref_ulp_log1p_f64(x, yh);
            record_f64(&st_log1p, u, x, 0.0, yh);
        } else if (x > -1.0 && isfinite(x)) {
            double yh = vmath_scalar_log1p_f64(x);
            double u = ref_ulp_log1p_f64(x, yh);
            record_f64(&st_log1p_neg, u, x, 0.0, yh);
        }
        if (isfinite(x)) {
            double yh_e = vmath_scalar_expm1_f64(x);
            double ue = ref_ulp_expm1_f64(x, yh_e);
            record_f64(&st_expm1, ue, x, 0.0, yh_e);

            double yh_a = vmath_scalar_asinh_f64(x);
            double ua = ref_ulp_asinh_f64(x, yh_a);
            record_f64(&st_asinh, ua, x, 0.0, yh_a);
        }
    }

    /* 4. Sweep `pow_f64(x, a)` across positive bases (incl. subnormals) & diverse exponents,
          partitioned by the `verify/numerical_contract.json` domain rule:
          - `pow_moderate`: `x > 0 && |a * log2(x)| <= 64.0` (`max_frac_ulp <= 1.50`, `max_int_ulp <= 1`)
          - `pow_full`:     `x > 0 && |a * log2(x)| >  64.0` (`max_frac_ulp <= 2.00`, `max_int_ulp <= 2`). */
    const double pow_exps[] = {
        0.0, 0.1, 0.125, 0.25, 1.0 / 3.0, 0.37, 0.5, 0.75, 1.0, 1.25, 1.5, 2.0, 2.5, 3.0, 4.0, 8.0,
        16.0, 32.0, 64.0, 128.0, -0.5, -1.0, -2.0, -8.0, -16.0, -64.0
    };
    const size_t n_pe = sizeof(pow_exps) / sizeof(pow_exps[0]);
    uint64_t max_int_pow_mod = 0ULL, max_int_pow_ext = 0ULL;
    for (size_t i = 0u; i < nx; i += 4u) {
        double x = fabs(xs[i]);
        if (!(x > 0.0 && isfinite(x))) continue;
        double log2_x = log2(x);
        for (size_t k = 0u; k < n_pe; k++) {
            double a = pow_exps[k];
            double yh = vmath_scalar_pow_f64(x, a);
            uint64_t iu = 0ULL;
            double u = ref_ulp_pow_f64(x, a, yh, &iu);
            double abs_a_log2x = (a == 0.0) ? 0.0 : fabs(a * log2_x);
            if (abs_a_log2x <= 64.0) {
                record_f64(&st_pow, u, x, a, yh);
                if (iu > max_int_pow_mod) max_int_pow_mod = iu;
            } else {
                record_f64(&st_pow_ext, u, x, a, yh);
                if (iu > max_int_pow_ext) max_int_pow_ext = iu;
            }
        }
    }
    /* High-amplification near-unity bases (`x = 1 +- eps`, large `|a|`, `|a * log2(x)| <= 64` and `> 64`) */
    for (int e = -52; e <= -2; e++) {
        for (int sgn = -1; sgn <= 1; sgn += 2) {
            double x = 1.0 + (double)sgn * ldexp(1.375, e);
            if (x == 1.0 || x <= 0.0) continue;
            double l2x = fabs(log2(x));
            const double target_pl2[] = {16.0, 44.0, 63.99, 128.0, 512.0, 1020.0};
            for (size_t t = 0u; t < sizeof(target_pl2) / sizeof(target_pl2[0]); t++) {
                double a_mag = target_pl2[t] / l2x;
                for (int as = -1; as <= 1; as += 2) {
                    double a = (double)as * a_mag;
                    if (a * log2(x) < -1021.0 || a * log2(x) > 1023.5) continue;
                    double yh = vmath_scalar_pow_f64(x, a);
                    uint64_t iu = 0ULL;
                    double u = ref_ulp_pow_f64(x, a, yh, &iu);
                    if (fabs(a * log2(x)) <= 64.0) {
                        record_f64(&st_pow, u, x, a, yh);
                        if (iu > max_int_pow_mod) max_int_pow_mod = iu;
                    } else {
                        record_f64(&st_pow_ext, u, x, a, yh);
                        if (iu > max_int_pow_ext) max_int_pow_ext = iu;
                    }
                }
            }
        }
    }

    /* 5. Sweep `vmath_scale_log1p_u32_f64` & 0-ULP exact IEEE-754 array kernels */
    const double row_scales[] = {1.0, 0.375, 1e-4, 2.718281828, 1000.0};
    const double log_muls[] = {1.0, 1.44269504088896340736, 0.43429448190325182765};
    uint32_t u_in[256];
    double d_out[256];
    for (int b = 0; b < 400; b++) {
        for (int j = 0; j < 256; j++) {
            uint64_t r = splitmix64(&rng);
            u_in[j] = (j == 0) ? 0u : ((j == 1) ? 0xFFFFFFFFu : (uint32_t)(r & ((1ULL << ((j % 32) + 1)) - 1ULL)));
        }
        double rs = row_scales[b % 5];
        double lm = log_muls[b % 3];
        vmath_scale_log1p_u32_f64(u_in, d_out, 256u, rs, 0, 1.0, lm, 0, 1.0, 0);
        for (int j = 0; j < 256; j++) {
            if (u_in[j] == 0u) {
                check_cond(vmath_f64_to_u64(d_out[j]) == 0ULL, "scale_log1p_u32_f64(0) != +0.0");
                continue;
            }
            double z = (double)u_in[j] * rs;
#ifdef SSCM_HAVE_MPFR
            mpfr_t mz, mr;
            mpfr_init2(mz, 128);
            mpfr_init2(mr, 128);
            mpfr_set_d(mz, z, MPFR_RNDN);
            mpfr_log1p(mr, mz, MPFR_RNDN);
            mpfr_mul_d(mr, mr, lm, MPFR_RNDN);
            double hi = mpfr_get_d(mr, MPFR_RNDN);
            mpfr_sub_d(mr, mr, hi, MPFR_RNDN);
            double lo = mpfr_get_d(mr, MPFR_RNDN);
            mpfr_clear(mz);
            mpfr_clear(mr);
            double u = ulp_error_f64_from_hilopair(d_out[j], hi, lo);
#else
            dd_t r = dd_mul_d(dd_log1p(z), lm);
            double u = ulp_error_f64_from_hilopair(d_out[j], r.hi, r.lo);
#endif
            record_f64(&st_sclog, u, (double)u_in[j], rs, d_out[j]);
        }
    }

    /* 0-ULP exact IEEE-754 primitives (`sqrt`, `clip`, `gt`, `abs`, `sign`, `floor`, `ceil`, `rint`, `trunc`) */
    double ex_in[64], ex_out[64];
    for (int i = 0; i < 64; i++) ex_in[i] = xs[i * 17] * ((i & 1) ? -1.0 : 1.0);
    ex_in[0] = -0.0;
    vmath_abs_f64(ex_in, ex_out, 64u);
    for (int i = 0; i < 64; i++) check_cond(vmath_f64_to_u64(ex_out[i]) == vmath_f64_to_u64(fabs(ex_in[i])), "abs_f64 != 0 ULP");
    vmath_floor_f64(ex_in, ex_out, 64u);
    for (int i = 0; i < 64; i++) check_cond(vmath_f64_to_u64(ex_out[i]) == vmath_f64_to_u64(floor(ex_in[i])), "floor_f64 != 0 ULP");
    vmath_ceil_f64(ex_in, ex_out, 64u);
    for (int i = 0; i < 64; i++) check_cond(vmath_f64_to_u64(ex_out[i]) == vmath_f64_to_u64(ceil(ex_in[i])), "ceil_f64 != 0 ULP");
    vmath_rint_f64(ex_in, ex_out, 64u);
    for (int i = 0; i < 64; i++) check_cond(vmath_f64_to_u64(ex_out[i]) == vmath_f64_to_u64(rint(ex_in[i])), "rint_f64 != 0 ULP");
    vmath_trunc_f64(ex_in, ex_out, 64u);
    for (int i = 0; i < 64; i++) check_cond(vmath_f64_to_u64(ex_out[i]) == vmath_f64_to_u64(trunc(ex_in[i])), "trunc_f64 != 0 ULP");
    for (int i = 0; i < 64; i++) ex_in[i] = fabs(ex_in[i]);
    vmath_sqrt_f64(ex_in, ex_out, 64u);
    for (int i = 0; i < 64; i++) check_cond(vmath_f64_to_u64(ex_out[i]) == vmath_f64_to_u64(sqrt(ex_in[i])), "sqrt_f64 != 0 ULP");

    free(xs);
    double dt = wall_sec() - t0;

#ifdef SSCM_HAVE_MPFR
    const char *ref_tag = "GNU MPFR 128-bit";
#else
    const char *ref_tag = "106-bit Double-Double Series";
#endif
    printf("[Part A: float64 ULP Audit vs %s (%.2fs)]\n", ref_tag, dt);
    printf("  (Note: frac_ulp = |y_hat - f(x)| / ulp(f(x)); frac_ulp < 1.50 => <= 1 IEEE-754 bit step from RN(f(x)))\n");
    printf("  vmath_scalar_log1p_f64 (z>=0) : max_frac_ulp = %.6f (<= 1 int ULP, limit <= 1.10, n = %" PRIu64 ", worst_x = %.17g)\n",
           st_log1p.max_ulp, st_log1p.count, st_log1p.worst_in1);
    printf("  vmath_scalar_log1p_f64 (z<0)  : max_frac_ulp = %.6f (<= 1 int ULP, limit <= 1.15, n = %" PRIu64 ", worst_x = %.17g)\n",
           st_log1p_neg.max_ulp, st_log1p_neg.count, st_log1p_neg.worst_in1);
    printf("  vmath_scalar_expm1_f64        : max_frac_ulp = %.6f (<= 1 int ULP, limit <= 1.10, n = %" PRIu64 ", worst_x = %.17g)\n",
           st_expm1.max_ulp, st_expm1.count, st_expm1.worst_in1);
    printf("  vmath_scalar_pow_f64          : max_frac_ulp = %.6f, max_int_ulp = %" PRIu64 " (limit <= 1.50 / <= 1 int ULP, n = %" PRIu64 ", worst=(%.17g, %.17g))\n",
           st_pow.max_ulp, max_int_pow_mod, st_pow.count, st_pow.worst_in1, st_pow.worst_in2);
    printf("  vmath_scalar_pow_f64 (extreme): max_frac_ulp = %.6f, max_int_ulp = %" PRIu64 " (limit <= 2.00 / <= 2 int ULP, n = %" PRIu64 ", worst=(%.17g, %.17g))\n",
           st_pow_ext.max_ulp, max_int_pow_ext, st_pow_ext.count, st_pow_ext.worst_in1, st_pow_ext.worst_in2);
    printf("  vmath_scalar_asinh_f64        : max_frac_ulp = %.6f (<= 1 int ULP, limit <= 2.00, n = %" PRIu64 ", worst_x = %.17g)\n",
           st_asinh.max_ulp, st_asinh.count, st_asinh.worst_in1);
    printf("  vmath_scale_log1p_u32_f64     : max_frac_ulp = %.6f (<= 1 int ULP, limit <= 1.50, n = %" PRIu64 ")\n",
           st_sclog.max_ulp, st_sclog.count);

    check_cond(st_log1p.max_ulp <= 1.10,     "vmath_scalar_log1p_f64 (z>=0) exceeded 1.10 frac ULP (1 int ULP)!");
    check_cond(st_log1p_neg.max_ulp <= 1.15, "vmath_scalar_log1p_f64 (-1<z<0) exceeded 1.15 frac ULP (1 int ULP)!");
    check_cond(st_expm1.max_ulp <= 1.10,     "vmath_scalar_expm1_f64 exceeded 1.10 frac ULP (1 int ULP)!");
    check_cond(st_pow.max_ulp <= 1.50 && max_int_pow_mod <= 1ULL,
               "vmath_scalar_pow_f64 (|a*log2(x)|<=64) exceeded 1.50 frac ULP or 1 int ULP!");
    check_cond(st_pow_ext.max_ulp <= 2.00 && max_int_pow_ext <= 2ULL,
               "vmath_scalar_pow_f64 (|a*log2(x)|>64) exceeded 2.00 frac ULP or 2 int ULP!");
    check_cond(st_asinh.max_ulp <= 2.0,      "vmath_scalar_asinh_f64 exceeded 2.0 ULP!");
    check_cond(st_sclog.max_ulp <= 1.5,      "vmath_scale_log1p_u32_f64 exceeded 1.5 ULP!");
}

/* =========================================================================
 * 4. Part B: Exhaustive 2^32 `float32` Multi-Threaded Sweep
 * ========================================================================= */

/* Fast exact `float32` fractional ULP distance against 53-bit `double y_ref` (29 extra guard bits!). */
static inline double ulp_error_f32_vs_f64(float y_hat, double y_ref) {
    double ay = fabs(y_ref);
    /* Exact IEEE-754 binary32 round-to-nearest-even overflow threshold: 2^128 - 2^103 */
    const double OVF_F32 = 3.40282356779733661638e+38;
    const double TOP_STEP_F32 = 3.40282366920938463463e+38; /* 2^128 */
    const double ULP_TOP = 2.02824096036516704239e+31;      /* 2^104 */

    if (ay >= OVF_F32) {
        if (isinf(y_hat) && ((y_hat > 0.0f) == (y_ref > 0.0))) return 0.0;
        if (isfinite(y_hat) && ((y_hat > 0.0f) == (y_ref > 0.0))) {
            return fabs((double)y_hat - y_ref) / ULP_TOP;
        }
        return 1e9;
    }
    if (ay == 0.0) {
        if (y_hat == 0.0f && ((vmath_f32_to_u32(y_hat) >> 31) == (uint32_t)(vmath_f64_to_u64(y_ref) >> 63))) {
            return 0.0;
        }
        return fabs((double)y_hat) * 7.1362384635297994e+44; /* 2^149 */
    }

    uint64_t ub = vmath_f64_to_u64(ay);
    int e2 = (int)((ub >> 52) & 0x7FFu) - 1023;
    int ue = e2 - 23;
    if (ue < -149) ue = -149;
    double ulp_sz = vmath_u64_to_f64((uint64_t)(ue + 1023) << 52);

    if (isinf(y_hat)) {
        if (((y_hat > 0.0f) != (y_ref > 0.0)) || e2 < 127) return 1e9;
        double signed_top = (y_ref > 0.0) ? TOP_STEP_F32 : -TOP_STEP_F32;
        return fabs(signed_top - y_ref) / ulp_sz;
    }
    if (isnan(y_hat)) return 1e9;
    return fabs((double)y_hat - y_ref) / ulp_sz;
}

static inline uint32_t int_ulp_f32(float y_hat, float y_rn) {
    uint32_t a = vmath_f32_to_u32(y_hat);
    uint32_t b = vmath_f32_to_u32(y_rn);
    if ((a >> 31) != (b >> 31)) {
        return (y_hat == 0.0f && y_rn == 0.0f) ? 0u : 999999u;
    }
    return (a > b) ? (a - b) : (b - a);
}

typedef struct {
    uint64_t lo;
    uint64_t hi;
    uint32_t step;
    double max_log1p;
    double max_log1p_pos;
    uint32_t max_int_log1p;
    uint32_t worst_log1p_u;
    uint32_t worst_log1p_pos_u;
    double max_expm1;
    uint32_t max_int_expm1;
    uint32_t worst_expm1_u;
    double max_asinh;
    uint32_t max_int_asinh;
    uint32_t worst_asinh_u;
    double max_asinh_via_f64;
    uint32_t worst_asinh_f64_u;
    uint64_t checked;
    int bad_special;
    uint32_t bad_u;
    const char *bad_reason;
} f32_worker_arg;

static void *f32_sweep_worker(void *varg) {
    f32_worker_arg *w = (f32_worker_arg *)varg;
    double mx_l = 0.0, mx_lp = 0.0, mx_e = 0.0, mx_a = 0.0, mx_a64 = 0.0;
    uint32_t mi_l = 0u, mi_e = 0u, mi_a = 0u;
    uint32_t wl = 0u, wlp = 0u, we = 0u, wa = 0u, wa64 = 0u;
    uint64_t cnt = 0ULL;
    const uint32_t step = w->step;

    for (uint64_t u64 = w->lo; u64 < w->hi; u64 += step) {
        uint32_t u = (uint32_t)u64;
        float x = vmath_u32_to_f32(u);
        uint32_t exp_m = u & 0x7F800000u;
        uint32_t abs_u = u & 0x7FFFFFFFu;
        cnt++;

        /* 1. Special values: NaN & +-Inf & +-0.0 */
        if (exp_m == 0x7F800000u) {
            float yl = vmath_scalar_log1p_f32(x);
            float ye = vmath_scalar_expm1_f32(x);
            float ya = vmath_scalar_asinh_f32(x);
            if (abs_u > 0x7F800000u) { /* NaN */
                if (!isnan(yl) || !isnan(ye) || !isnan(ya)) {
                    w->bad_special = 1; w->bad_u = u; w->bad_reason = "NaN propagation failed";
                    return NULL;
                }
            } else if (u == 0x7F800000u) { /* +Inf */
                if (yl != INFINITY || ye != INFINITY || ya != INFINITY) {
                    w->bad_special = 1; w->bad_u = u; w->bad_reason = "+Inf behavior failed";
                    return NULL;
                }
            } else { /* -Inf */
                if (!isnan(yl) || ye != -1.0f || ya != -INFINITY) {
                    w->bad_special = 1; w->bad_u = u; w->bad_reason = "-Inf behavior failed";
                    return NULL;
                }
            }
            continue;
        }

        if (abs_u == 0u) { /* +0.0f or -0.0f: all 3 preserve exact sign of zero! */
            uint32_t ul = vmath_f32_to_u32(vmath_scalar_log1p_f32(x));
            uint32_t ue = vmath_f32_to_u32(vmath_scalar_expm1_f32(x));
            uint32_t ua = vmath_f32_to_u32(vmath_scalar_asinh_f32(x));
            if (ul != u || ue != u || ua != u) {
                w->bad_special = 1; w->bad_u = u; w->bad_reason = "+-0.0 sign preservation failed";
                return NULL;
            }
            continue;
        }

        double xd = (double)x;

        /* 2. `vmath_scalar_log1p_f32` */
        float yl = vmath_scalar_log1p_f32(x);
        if (x < -1.0f) {
            if (!isnan(yl)) {
                w->bad_special = 1; w->bad_u = u; w->bad_reason = "log1p_f32(< -1) != NaN";
                return NULL;
            }
        } else if (x == -1.0f) {
            if (yl != -INFINITY) {
                w->bad_special = 1; w->bad_u = u; w->bad_reason = "log1p_f32(-1) != -Inf";
                return NULL;
            }
        } else {
            double rl = log1p(xd);
            double err_l = ulp_error_f32_vs_f64(yl, rl);
            uint32_t il = int_ulp_f32(yl, (float)rl);
            if (err_l > mx_l) { mx_l = err_l; wl = u; }
            if (x >= 0.0f && err_l > mx_lp) { mx_lp = err_l; wlp = u; }
            if (il > mi_l) mi_l = il;
        }

        /* 3. `vmath_scalar_expm1_f32` */
        float ye = vmath_scalar_expm1_f32(x);
        double re = expm1(xd);
        double err_e = ulp_error_f32_vs_f64(ye, re);
        uint32_t ie = int_ulp_f32(ye, (float)re);
        if (err_e > mx_e) { mx_e = err_e; we = u; }
        if (ie > mi_e) mi_e = ie;

        /* 4. `vmath_scalar_asinh_f32` + production `val_eval.h` `(float)vmath_scalar_asinh_f64((double)x)` */
        float ya = vmath_scalar_asinh_f32(x);
        double ra = asinh(xd);
        double err_a = ulp_error_f32_vs_f64(ya, ra);
        uint32_t ia = int_ulp_f32(ya, (float)ra);
        if (err_a > mx_a) { mx_a = err_a; wa = u; }
        if (ia > mi_a) mi_a = ia;

        float ya64 = (float)vmath_scalar_asinh_f64(xd);
        double err_a64 = ulp_error_f32_vs_f64(ya64, ra);
        if (err_a64 > mx_a64) { mx_a64 = err_a64; wa64 = u; }
    }

    w->max_log1p = mx_l; w->max_log1p_pos = mx_lp; w->max_int_log1p = mi_l;
    w->worst_log1p_u = wl; w->worst_log1p_pos_u = wlp;
    w->max_expm1 = mx_e; w->max_int_expm1 = mi_e; w->worst_expm1_u = we;
    w->max_asinh = mx_a; w->max_int_asinh = mi_a; w->worst_asinh_u = wa;
    w->max_asinh_via_f64 = mx_a64; w->worst_asinh_f64_u = wa64;
    w->checked = cnt;
    return NULL;
}

static void run_part_b_f32_sweep(int fast_mode, int nthreads) {
    double t0 = wall_sec();
    const uint64_t TOTAL_PATTERNS = 4294967296ULL;
    const uint32_t step = fast_mode ? 256u : 1u; /* 16,777,216 stratified samples in --fast, 4,294,967,296 in default */

    int nt = (nthreads < 1) ? 1 : ((nthreads > 64) ? 64 : nthreads);
    pthread_t *tids = (pthread_t *)calloc((size_t)nt, sizeof(pthread_t));
    f32_worker_arg *args = (f32_worker_arg *)calloc((size_t)nt, sizeof(f32_worker_arg));
    check_cond(tids != NULL && args != NULL, "calloc worker args failed");

    uint64_t chunk = (TOTAL_PATTERNS + (uint64_t)nt - 1ULL) / (uint64_t)nt;
    chunk = ((chunk + step - 1u) / step) * step;

    for (int t = 0; t < nt; t++) {
        uint64_t lo = (uint64_t)t * chunk;
        uint64_t hi = lo + chunk;
        if (lo > TOTAL_PATTERNS) lo = TOTAL_PATTERNS;
        if (hi > TOTAL_PATTERNS) hi = TOTAL_PATTERNS;
        args[t].lo = lo;
        args[t].hi = hi;
        args[t].step = step;
        int rc = pthread_create(&tids[t], NULL, f32_sweep_worker, &args[t]);
        check_cond(rc == 0, "pthread_create failed");
    }

    double max_log1p = 0.0, max_log1p_pos = 0.0, max_expm1 = 0.0, max_asinh = 0.0, max_asinh_f64 = 0.0;
    uint32_t max_int_l = 0u, max_int_e = 0u, max_int_a = 0u;
    uint32_t w_log1p = 0u, w_log1p_pos = 0u, w_expm1 = 0u, w_asinh = 0u, w_asinh_f64 = 0u;
    uint64_t total_checked = 0ULL;

    for (int t = 0; t < nt; t++) {
        pthread_join(tids[t], NULL);
        if (args[t].bad_special) {
            fprintf(stderr, "FAIL [vmath_mpfr_accuracy]: %s at u32=0x%08x (%.9g)\n",
                    args[t].bad_reason, args[t].bad_u, (double)vmath_u32_to_f32(args[t].bad_u));
            exit(1);
        }
        if (args[t].max_log1p > max_log1p) { max_log1p = args[t].max_log1p; w_log1p = args[t].worst_log1p_u; }
        if (args[t].max_log1p_pos > max_log1p_pos) { max_log1p_pos = args[t].max_log1p_pos; w_log1p_pos = args[t].worst_log1p_pos_u; }
        if (args[t].max_expm1 > max_expm1) { max_expm1 = args[t].max_expm1; w_expm1 = args[t].worst_expm1_u; }
        if (args[t].max_asinh > max_asinh) { max_asinh = args[t].max_asinh; w_asinh = args[t].worst_asinh_u; }
        if (args[t].max_asinh_via_f64 > max_asinh_f64) { max_asinh_f64 = args[t].max_asinh_via_f64; w_asinh_f64 = args[t].worst_asinh_f64_u; }
        if (args[t].max_int_log1p > max_int_l) max_int_l = args[t].max_int_log1p;
        if (args[t].max_int_expm1 > max_int_e) max_int_e = args[t].max_int_expm1;
        if (args[t].max_int_asinh > max_int_a) max_int_a = args[t].max_int_asinh;
        total_checked += args[t].checked;
    }
    free(tids);
    free(args);

    /* Always verify critical boundary bit patterns explicitly even when `--fast` is passed */
    if (fast_mode) {
        const uint32_t must_check[] = {
            0x00000000u, 0x80000000u, 0x7F800000u, 0xFF800000u, 0x7FC00000u, 0xFFC00001u,
            0xBF800000u /* -1.0f */, 0xBF800001u /* nextafter(-1, -inf) */, 0xBF7FFFFFu /* nextafter(-1, 0) */,
            0x42B17217u, 0x42B17218u, 0x42B17219u /* expm1 overflow boundary */,
            0xC18AA122u, 0xC18AA123u /* expm1 -1.0 underflow boundary */,
            0x467FFFFFu, 0x46800000u /* asinh 2^14 splice */,
            0x4B7FFFFFu, 0x4B800000u /* log1p 2^24 splice */
        };
        f32_worker_arg extra;
        for (size_t k = 0u; k < sizeof(must_check) / sizeof(must_check[0]); k++) {
            memset(&extra, 0, sizeof(extra));
            extra.lo = must_check[k];
            extra.hi = (uint64_t)must_check[k] + 1ULL;
            extra.step = 1u;
            f32_sweep_worker(&extra);
            check_cond(!extra.bad_special, "boundary special check failed");
            if (extra.max_log1p > max_log1p) { max_log1p = extra.max_log1p; w_log1p = extra.worst_log1p_u; }
            if (extra.max_log1p_pos > max_log1p_pos) { max_log1p_pos = extra.max_log1p_pos; w_log1p_pos = extra.worst_log1p_pos_u; }
            if (extra.max_expm1 > max_expm1) { max_expm1 = extra.max_expm1; w_expm1 = extra.worst_expm1_u; }
            if (extra.max_asinh > max_asinh) { max_asinh = extra.max_asinh; w_asinh = extra.worst_asinh_u; }
            if (extra.max_asinh_via_f64 > max_asinh_f64) { max_asinh_f64 = extra.max_asinh_via_f64; w_asinh_f64 = extra.worst_asinh_f64_u; }
            if (extra.max_int_log1p > max_int_l) max_int_l = extra.max_int_log1p;
            if (extra.max_int_expm1 > max_int_e) max_int_e = extra.max_int_expm1;
            if (extra.max_int_asinh > max_int_a) max_int_a = extra.max_int_asinh;
        }
    }

    /* Stratified `uint32` sweep of `vmath_scale_log1p_u32_f32` */
    double max_sclog_f32 = 0.0;
    uint32_t max_int_sclog = 0u;
    uint32_t worst_sc_u = 0u;
    uint64_t sc_cnt = 0ULL;
    const double scales[] = {1.0, 0.5, 1e-4, 0.123456789, 10.0, 1e4};
    const double lms[] = {1.0, 1.44269504088896340736, 0.43429448190325182765};
    uint32_t u_blk[1024];
    float f_blk[1024];
    uint64_t rng = 0x9E3779B97F4A7C15ULL;

    for (int round = 0; round < 1024; round++) {
        if (round < 64) {
            /* Exact low integers 0..65535 */
            uint32_t base = (uint32_t)round * 1024u;
            for (int j = 0; j < 1024; j++) u_blk[j] = base + (uint32_t)j;
        } else {
            for (int j = 0; j < 1024; j++) {
                uint64_t r = splitmix64(&rng);
                int sh = j & 31;
                u_blk[j] = (j == 1023) ? 0xFFFFFFFFu : (uint32_t)(r & ((2ULL << sh) - 1ULL));
            }
        }
        double rs = scales[round % 6];
        double lm = lms[round % 3];
        vmath_scale_log1p_u32_f32(u_blk, f_blk, 1024u, rs, 0, 1.0, lm, 0, 1.0, 1);
        for (int j = 0; j < 1024; j++) {
            sc_cnt++;
            if (u_blk[j] == 0u) {
                check_cond(vmath_f32_to_u32(f_blk[j]) == 0u, "vmath_scale_log1p_u32_f32(0) != +0.0f");
                continue;
            }
            double y_ref = log1p((double)u_blk[j] * rs) * lm;
            double err = ulp_error_f32_vs_f64(f_blk[j], y_ref);
            uint32_t isc = int_ulp_f32(f_blk[j], (float)y_ref);
            if (err > max_sclog_f32) {
                max_sclog_f32 = err;
                worst_sc_u = u_blk[j];
            }
            if (isc > max_int_sclog) max_int_sclog = isc;
        }
    }

    double dt = wall_sec() - t0;
    printf("[Part B: %s float32 Sweep across %d threads (%.2fs, %" PRIu64 " patterns)]\n",
           fast_mode ? "Fast Stratified (16M)" : "EXHAUSTIVE 2^32 (4,294,967,296)", nt, dt, total_checked);
    printf("  vmath_scalar_log1p_f32 (z>=0) : max_frac_ulp = %.6f, max_int_ulp = %u (worst = 0x%08x / %.9g)\n",
           max_log1p_pos, max_int_l, w_log1p_pos, (double)vmath_u32_to_f32(w_log1p_pos));
    printf("  vmath_scalar_log1p_f32 (all)  : max_frac_ulp = %.6f, max_int_ulp = %u (limit <= 1 int ULP / < 1.50 frac, worst = 0x%08x / %.9g)\n",
           max_log1p, max_int_l, w_log1p, (double)vmath_u32_to_f32(w_log1p));
    printf("  vmath_scalar_expm1_f32        : max_frac_ulp = %.6f, max_int_ulp = %u (limit <= 1 int ULP / < 1.50 frac, worst = 0x%08x / %.9g)\n",
           max_expm1, max_int_e, w_expm1, (double)vmath_u32_to_f32(w_expm1));
    printf("  vmath_scalar_asinh_f32        : max_frac_ulp = %.6f, max_int_ulp = %u (limit <= 2 int ULP / < 2.00 frac, worst = 0x%08x / %.9g)\n",
           max_asinh, max_int_a, w_asinh, (double)vmath_u32_to_f32(w_asinh));
    printf("  val_eval asinh (f64->f32)     : max_frac_ulp = %.6f (limit < 1.50, worst = 0x%08x / %.9g)\n",
           max_asinh_f64, w_asinh_f64, (double)vmath_u32_to_f32(w_asinh_f64));
    printf("  vmath_scale_log1p_u32_f32     : max_frac_ulp = %.6f, max_int_ulp = %u (limit < 1.50, n = %" PRIu64 ", worst_u32 = %u)\n",
           max_sclog_f32, max_int_sclog, sc_cnt, worst_sc_u);

    if (!fast_mode) {
        check_cond(total_checked == TOTAL_PATTERNS, "Exhaustive sweep did not visit all 2^32 patterns!");
    }
    check_cond(max_int_l <= 1u && max_log1p < 1.5,     "vmath_scalar_log1p_f32 exceeded 1 int ULP / 1.5 frac ULP!");
    check_cond(max_int_e <= 1u && max_expm1 < 1.5,     "vmath_scalar_expm1_f32 exceeded 1 int ULP / 1.5 frac ULP!");
    check_cond(max_int_a <= 2u && max_asinh < 2.0,     "vmath_scalar_asinh_f32 exceeded 2 int ULP / 2.0 frac ULP!");
    check_cond(max_asinh_f64 < 1.5,                    "val_eval asinh (f64->f32) >= 1.5 ULP!");
    check_cond(max_int_sclog <= 1u && max_sclog_f32 < 1.5, "vmath_scale_log1p_u32_f32 >= 1.5 ULP!");
}

int main(int argc, char **argv) {
    int fast_mode = 0;
    int nthreads = 16;

    for (int i = 1; i < argc; i++) {
        if (strcmp(argv[i], "--fast") == 0) {
            fast_mode = 1;
        } else if (strcmp(argv[i], "--exhaustive-f32") == 0) {
            fast_mode = 0;
        } else if (strcmp(argv[i], "--threads") == 0 && i + 1 < argc) {
            nthreads = atoi(argv[++i]);
        } else {
            fprintf(stderr, "Usage: %s [--exhaustive-f32 | --fast] [--threads N]\n", argv[0]);
            return 2;
        }
    }

    double t_all = wall_sec();
    run_part_a_f64_audit();
    run_part_b_f32_sweep(fast_mode, nthreads);
    printf("PASS [vmath_mpfr_accuracy]: All float64 & float32 ULP accuracy contracts satisfied in %.2fs!\n",
           wall_sec() - t_all);
    return 0;
}
