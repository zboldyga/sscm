/* cbmc_preinclude.h: Pre-included under formal CBMC (`-include verify/cbmc/cbmc_preinclude.h`)
 * so glibc's `<math.h>` `isfinite(x)` (`__builtin_isfinite`, which lacks a body in CBMC 6.11.0)
 * maps cleanly to `!isnan(x) && !isinf(x)` (both natively modeled by CBMC 6.11.0 FPA). */
#ifndef SSCM_CBMC_PREINCLUDE_H
#define SSCM_CBMC_PREINCLUDE_H

#ifdef __CPROVER__
/* Disable macOS SDK `_FORTIFY_SOURCE` macros (`__builtin___memcpy_chk` / `__builtin___memset_chk`)
 * so `<string.h>` resolves directly to our formal `memcpy`/`memset` models in `cbmc_common.h`. */
#ifdef _FORTIFY_SOURCE
#undef _FORTIFY_SOURCE
#endif
#define _FORTIFY_SOURCE 0
#endif

#include <math.h>
#include <stddef.h>
#include <stdint.h>
#include <string.h>

#ifdef __CPROVER__
#ifdef isfinite
#undef isfinite
#endif
#define isfinite(x) (!isnan(x) && !isinf(x))

#ifdef SSCM_VERIFY_ELEM_UF
/* Compositional universally-quantified bit-injective IEEE-754 pure abstractions for the 5 scalar
 * elementary functions (`sqrt`, `log1p`, `expm1`, `asinh`, `pow`) used in pipeline congruence proofs
 * (`harness_val_eval_4tier_parity`):
 *   - Scalar numerical accuracy (< 0.65..0.95 ULP) & 0-UB are proved in Phase 2 (`mpfr_audit.c`) and
 *     `QF_BVFP` Remez fast-path proofs (`harness_vmath_fastpath_identities`, run WITHOUT this flag).
 *   - 0-ULP SIMD vector == scalar equivalence across AVX2/AVX-512/NEON/GPU is proved in Phase 5 (`Alive2`).
 *   - Parameterizing each function by per-trace symbolic `(s_sh, s_esh, s_key)` universally quantifies over
 *     deterministic pure IEEE-754 maps where any 1-bit difference in `x` (or `a`) can flip the top mantissa
 *     bit in `[2.0, 4.0)` (distinguishable across `f64`, `f32`, and `trunc`), while avoiding CBMC 6.11's
 *     nondeterministic `<math.h>` `sqrt` witness inversion and 14-stage Remez multiplier bit-blasting. */
uint32_t nondet_u32(void);
uint64_t nondet_u64(void);

static inline uint64_t cbmc_uf_f64_to_u64(double x) {
    union { double d; uint64_t u; } conv;
    conv.d = x;
    return conv.u;
}

static inline double cbmc_uf_u64_to_f64(uint64_t u) {
    union { uint64_t u; double d; } conv;
    conv.u = u;
    return conv.d;
}

static inline double cbmc_uf_pos_f64(uint64_t tag, uint64_t ax) {
    static int s_init = 0;
    static uint32_t s_sh = 0u;
    static uint32_t s_esh = 0u;
    static uint32_t s_key4 = 0u;
    if (!s_init) {
        s_sh = nondet_u32() & 63u;
        s_esh = nondet_u32() & 3u;
        s_key4 = nondet_u32() & 15u;
        s_init = 1;
    }
    uint64_t rot = ax;
    if (s_sh != 0u) {
        rot = (ax << s_sh) | (ax >> (64u - s_sh));
    }
    /* Universally quantified `s_sh in 0..63` rotates ANY differing bit `b in 0..63` of `ax1 ^ ax2`
     * directly into bit 51 (the MSB of the 4-bit dyadic mantissa `Z * 2^-4`), giving 100% 64-bit
     * bit-injectivity while keeping 48 trailing zero mantissa bits so post-multiplications by
     * 53-bit constants (`SSCM_INV_LN2`, `SSCM_INV_LN10`) solve in seconds instead of minutes. */
    uint64_t top4 = ((rot >> 48) ^ (uint64_t)s_key4 ^ tag ^ (tag >> 19)) & 15ULL;
    uint64_t mant = top4 << 48;
    uint64_t exp_out = 0x3FEULL + (((rot >> 52) + (uint64_t)s_esh) & 3ULL);
    return cbmc_uf_u64_to_f64((exp_out << 52) | mant);
}

static inline double cbmc_uf_sqrt_f64(double x) {
    if (isnan(x)) return NAN;
    if (x == 0.0) return x;
    if (x < 0.0) return NAN;
    if (isinf(x)) return INFINITY;
    return cbmc_uf_pos_f64(0x5351525436345546ULL, cbmc_uf_f64_to_u64(x));
}

static inline double cbmc_uf_log1p_f64(double z) {
    if (!(z >= -1.0)) return NAN;
    if (z == -1.0) return -INFINITY;
    if (z == INFINITY) return INFINITY;
    if (z == 0.0) return z;
    uint64_t bz = cbmc_uf_f64_to_u64(z);
    uint64_t s = bz & 0x8000000000000000ULL;
    uint64_t az = bz & 0x7FFFFFFFFFFFFFFFULL;
    double mag = cbmc_uf_pos_f64(0x4C4F473150363455ULL, az);
    return cbmc_uf_u64_to_f64(cbmc_uf_f64_to_u64(mag) | s);
}

static inline double cbmc_uf_expm1_f64(double x) {
    if (isnan(x)) return NAN;
    if (x > 709.78271289338397) return INFINITY;
    if (x <= -37.42994775023705) return -1.0;
    if (x == 0.0) return x;
    uint64_t bx = cbmc_uf_f64_to_u64(x);
    uint64_t s = bx & 0x8000000000000000ULL;
    uint64_t ax = bx & 0x7FFFFFFFFFFFFFFFULL;
    double mag = cbmc_uf_pos_f64(0x4558504D31363455ULL, ax);
    if (s != 0ULL) {
        uint64_t neg_bits = 0x8000000000000000ULL | (0x3FDULL << 52) | (cbmc_uf_f64_to_u64(mag) & 0x000FFFFFFFFFFFFFULL);
        return cbmc_uf_u64_to_f64(neg_bits);
    }
    return mag;
}

static inline double cbmc_uf_asinh_f64(double x) {
    if (isnan(x) || isinf(x) || x == 0.0) return x;
    uint64_t bx = cbmc_uf_f64_to_u64(x);
    uint64_t s = bx & 0x8000000000000000ULL;
    uint64_t ax = bx & 0x7FFFFFFFFFFFFFFFULL;
    double mag = cbmc_uf_pos_f64(0x4153494E48363455ULL, ax);
    return cbmc_uf_u64_to_f64(cbmc_uf_f64_to_u64(mag) | s);
}

static inline double cbmc_uf_pow_f64(double x, double a) {
    if (a == 0.0) return 1.0;
    if (isnan(x) || isnan(a)) return NAN;
    if (a == 1.0) return x;
    if (a == 2.0) return x * x;
    if (a == 0.5) return cbmc_uf_sqrt_f64(x);
    if (a == 0.25) return cbmc_uf_sqrt_f64(cbmc_uf_sqrt_f64(x));
    if (x == 0.0) return (a > 0.0) ? 0.0 : INFINITY;
    if (x == 1.0) return 1.0;
    if (isinf(x)) return (x > 0.0) ? ((a > 0.0) ? INFINITY : 0.0) : NAN;
    if (x < 0.0) return NAN;
    uint64_t ax = cbmc_uf_f64_to_u64(x);
    uint64_t ba = cbmc_uf_f64_to_u64(a);
    return cbmc_uf_pos_f64(0x504F573634554600ULL ^ ba, ax);
}

#ifdef sqrt
#undef sqrt
#endif
#define sqrt(x) cbmc_uf_sqrt_f64(x)
#endif /* SSCM_VERIFY_ELEM_UF */

void *cbmc_memcpy_const(void *dst, const void *src, size_t n);
void *cbmc_memcpy_dyn(void *dst, const void *src, size_t n);
void *cbmc_memcpy_f64_from_f64(double *dst, const double *src, size_t n);
void *cbmc_memcpy_f64_from_any(double *dst, const void *src, size_t n);
void *cbmc_memcpy_any_from_f64(void *dst, const double *src, size_t n);
void *cbmc_memcpy_f32_from_f32(float *dst, const float *src, size_t n);
void *cbmc_memcpy_f32_from_any(float *dst, const void *src, size_t n);
void *cbmc_memcpy_any_from_f32(void *dst, const float *src, size_t n);
void *cbmc_memcpy_u64(uint64_t *dst, const uint64_t *src, size_t n);
void *cbmc_memcpy_i64(int64_t *dst, const int64_t *src, size_t n);
void *cbmc_memcpy_u32(uint32_t *dst, const uint32_t *src, size_t n);
void *cbmc_memcpy_i32(int32_t *dst, const int32_t *src, size_t n);
void *cbmc_memcpy_u16(uint16_t *dst, const uint16_t *src, size_t n);
void *cbmc_memcpy_i16(int16_t *dst, const int16_t *src, size_t n);
void *cbmc_memset_const(void *dst, int c, size_t n);
void *cbmc_memset_dyn(void *dst, int c, size_t n);
void *cbmc_memset_f64(double *dst, int c, size_t n);
void *cbmc_memset_f32(float *dst, int c, size_t n);
void *cbmc_memset_u64(uint64_t *dst, int c, size_t n);
void *cbmc_memset_i64(int64_t *dst, int c, size_t n);
void *cbmc_memset_u32(uint32_t *dst, int c, size_t n);
void *cbmc_memset_i32(int32_t *dst, int c, size_t n);
void *cbmc_memset_u16(uint16_t *dst, int c, size_t n);
void *cbmc_memset_i16(int16_t *dst, int c, size_t n);

#define CBMC_DECAY(x) (1 ? (x) : (x))

#define CBMC_MEMCPY_BYTES(dst, src, n) \
    (__builtin_constant_p(n) ? cbmc_memcpy_const((dst), (src), (n)) : cbmc_memcpy_dyn((dst), (src), (n)))

#define CBMC_MEMCPY_TO_F64(dst, src, n)                                                       \
    _Generic(CBMC_DECAY(src),                                                                 \
        double *:       cbmc_memcpy_f64_from_f64((double *)(void *)(dst), (const double *)(const void *)(src), (n)), \
        const double *: cbmc_memcpy_f64_from_f64((double *)(void *)(dst), (const double *)(const void *)(src), (n)), \
        default:        cbmc_memcpy_f64_from_any((double *)(void *)(dst), (const void *)(src), (n)))

#define CBMC_MEMCPY_TO_F32(dst, src, n)                                                       \
    _Generic(CBMC_DECAY(src),                                                                 \
        float *:       cbmc_memcpy_f32_from_f32((float *)(void *)(dst), (const float *)(const void *)(src), (n)), \
        const float *: cbmc_memcpy_f32_from_f32((float *)(void *)(dst), (const float *)(const void *)(src), (n)), \
        default:       cbmc_memcpy_f32_from_any((float *)(void *)(dst), (const void *)(src), (n)))

#define CBMC_MEMCPY_TO_ANY(dst, src, n)                                                       \
    _Generic(CBMC_DECAY(src),                                                                 \
        double *:       cbmc_memcpy_any_from_f64((void *)(dst), (const double *)(const void *)(src), (n)), \
        const double *: cbmc_memcpy_any_from_f64((void *)(dst), (const double *)(const void *)(src), (n)), \
        float *:        cbmc_memcpy_any_from_f32((void *)(dst), (const float *)(const void *)(src), (n)),  \
        const float *:  cbmc_memcpy_any_from_f32((void *)(dst), (const float *)(const void *)(src), (n)),  \
        default:        CBMC_MEMCPY_BYTES((dst), (src), (n)))

#define CBMC_MEMCPY_TO_INT(dst, src, n, T, fn)                                                \
    _Generic(CBMC_DECAY(src),                                                                 \
        T *:       fn((T *)(void *)(dst), (const T *)(const void *)(src), (n)),               \
        const T *: fn((T *)(void *)(dst), (const T *)(const void *)(src), (n)),               \
        default:   CBMC_MEMCPY_TO_ANY((dst), (src), (n)))

#ifdef memcpy
#undef memcpy
#endif
#define memcpy(dst, src, n)                                                        \
    _Generic(CBMC_DECAY(dst),                                                      \
        double *:   CBMC_MEMCPY_TO_F64(dst, src, n),                               \
        float *:    CBMC_MEMCPY_TO_F32(dst, src, n),                               \
        uint64_t *: CBMC_MEMCPY_TO_INT(dst, src, n, uint64_t, cbmc_memcpy_u64),    \
        int64_t *:  CBMC_MEMCPY_TO_INT(dst, src, n, int64_t, cbmc_memcpy_i64),     \
        uint32_t *: CBMC_MEMCPY_TO_INT(dst, src, n, uint32_t, cbmc_memcpy_u32),    \
        int32_t *:  CBMC_MEMCPY_TO_INT(dst, src, n, int32_t, cbmc_memcpy_i32),     \
        uint16_t *: CBMC_MEMCPY_TO_INT(dst, src, n, uint16_t, cbmc_memcpy_u16),    \
        int16_t *:  CBMC_MEMCPY_TO_INT(dst, src, n, int16_t, cbmc_memcpy_i16),     \
        default:    CBMC_MEMCPY_TO_ANY(dst, src, n))

#ifdef memset
#undef memset
#endif
#define memset(dst, c, n)                                                      \
    _Generic(CBMC_DECAY(dst),                                                  \
        double *:   cbmc_memset_f64((double *)(void *)(dst), (c), (n)),        \
        float *:    cbmc_memset_f32((float *)(void *)(dst), (c), (n)),         \
        uint64_t *: cbmc_memset_u64((uint64_t *)(void *)(dst), (c), (n)),      \
        int64_t *:  cbmc_memset_i64((int64_t *)(void *)(dst), (c), (n)),       \
        uint32_t *: cbmc_memset_u32((uint32_t *)(void *)(dst), (c), (n)),      \
        int32_t *:  cbmc_memset_i32((int32_t *)(void *)(dst), (c), (n)),       \
        uint16_t *: cbmc_memset_u16((uint16_t *)(void *)(dst), (c), (n)),      \
        int16_t *:  cbmc_memset_i16((int16_t *)(void *)(dst), (c), (n)),       \
        default:    (__builtin_constant_p(n)                                   \
                         ? cbmc_memset_const((dst), (c), (n))                  \
                         : cbmc_memset_dyn((dst), (c), (n))))
static inline void *sscm_cbmc_memchr(const void *s, int c, size_t n) {
    const unsigned char *p = (const unsigned char *)s;
    unsigned char uc = (unsigned char)c;
    for (size_t i = 0u; i < n; i++) {
        if (p[i] == uc) return (void *)(p + i);
    }
    return NULL;
}

#ifdef memchr
#undef memchr
#endif
#define memchr(s, c, n) sscm_cbmc_memchr((s), (c), (n))
#endif

#endif /* SSCM_CBMC_PREINCLUDE_H */
