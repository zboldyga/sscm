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

/* Map `signbit(x)` to `__builtin_signbit(x)` so CBMC lowers it directly to 1-bit SMT-LIB
 * `(fp.isNegative x)` instead of macOS `<math.h>`'s union-bitcast `__inline_signbitd` (`bvfromfloat`). */
#ifdef signbit
#undef signbit
#endif
#define signbit(x) __builtin_signbit(x)

#ifdef SSCM_VERIFY_ELEM_UF
/* Compositional universally-quantified pure-function IEEE-754 abstractions for the 5 scalar
 * elementary functions (`sqrt`, `log1p`, `expm1`, `asinh`, `pow`) used in pipeline congruence proofs
 * (`harness_val_eval_4tier_parity` & `harness_val_eval_col_w1_parity`):
 *   - Scalar numerical accuracy (< 0.65..0.95 ULP) & 0-UB are proved in Phase 2 (`vmath_mpfr_accuracy.c`)
 *     and `QF_BVFP` Remez fast-path proofs (`harness_vmath_fastpath_identities`, run WITHOUT this flag).
 *   - 0-ULP SIMD vector == scalar equivalence across AVX2/AVX-512/NEON/GPU is proved in Phase 5 (`Alive2`).
 *   - Bitwise call-boundary memoization (`cbmc_uf_memo_f64`) compares `(tag, a0, a1)` at the IEEE-754
 *     representation level (`cbmc_uf_f64_same_bits`, distinguishing `+0.0` vs `-0.0`, subnormals, normals,
 *     `+-Inf`, and `NaN` in native FPA without `bvfromfloat` Skolem bitvectors) and binds equal calls in a
 *     trace to the same completely unconstrained IEEE-754 `double` (`nondet_uf_f64()`, admitting `+-0.0`,
 *     subnormals, arbitrary 53-bit rounded significands such as `sqrt(2)`, negatives, extreme normals,
 *     `+-Inf`, and `NaN`) with zero loops and zero `to_fp`/`bvfromfloat` theory overhead. */
uint32_t nondet_u32(void);
uint64_t nondet_u64(void);
double nondet_uf_f64(void);

static inline double cbmc_uf_u64_to_f64(uint64_t u) {
    union { uint64_t u; double d; } conv;
    conv.u = u;
    return conv.d;
}

static inline int cbmc_uf_f64_same_bits(double x, double y) {
    /* Pure branchless FPA bitwise representation equality (zero CFG guards, zero `bvfromfloat`):
     * distinguishes `+0.0` vs `-0.0`, subnormals, normals, `+-Inf`, and matches `NaN` with `NaN`. */
    int nx = (x != x);
    int ny = (y != y);
    int sx = (__builtin_signbit(x) != 0);
    int sy = (__builtin_signbit(y) != 0);
    return (nx & ny) | (((nx | ny) == 0) & (x == y) & (sx == sy));
}

static inline uint64_t cbmc_uf_mux_u64(int cond, uint64_t t, uint64_t f) {
    uint64_t m = 0ULL - (uint64_t)(cond != 0);
    return (t & m) | (f & ~m);
}

#define CBMC_UF_TAG_SQRT  1u
#define CBMC_UF_TAG_LOG1P 2u
#define CBMC_UF_TAG_EXPM1 3u
#define CBMC_UF_TAG_ASINH 4u
#define CBMC_UF_TAG_POW   5u

#ifndef CBMC_UF_MEMO_CAP
#define CBMC_UF_MEMO_CAP 6u
#endif

static inline int cbmc_uf_key_eq(
    uint32_t tag, double a0, double a1,
    uint32_t kt, double ka0, double ka1
) {
    int eq0 = (tag == kt) & cbmc_uf_f64_same_bits(a0, ka0);
    return (tag == CBMC_UF_TAG_POW) ? (eq0 & cbmc_uf_f64_same_bits(a1, ka1)) : eq0;
}

static inline double cbmc_uf_memo_f64(uint32_t tag, double a0, double a1) {
    /* Loop-free `CBMC_UF_MEMO_CAP` (`6`-distinct-call: 5 universal rules + default) bitwise call-memoization
     * table with zero-FPA-ite Pigeonhole capacity guard:
     *   - Return value `out` is a pure straight-line mux over immutable rules seeded once (`!s_init`),
     *     giving up to `CBMC_UF_MEMO_CAP == 6` distinct `(tag, a0, a1)` tuples completely independent
     *     64-bit IEEE-754 results (`nondet_u64()`) with zero FPA phi-merges across repeated calls.
     *   - Mechanical capacity guard seeds 2 extra immutable probe keys (`p_5`, `p_6`) alongside `k_0..k_4`
     *     (`CBMC_UF_MEMO_CAP + 1 == 7` keys total), checks pairwise distinctness `s_all7_distinct` ONCE at
     *     `!s_init`, and accumulates a 7-bit integer `seen_mask`. By symmetry/transitivity of `cbmc_uf_key_eq`
     *     and universal quantification over nondet keys, `s_all7_distinct && seen_mask == 0x7Fu` is reachable
     *     iff some trace executes `> CBMC_UF_MEMO_CAP` (`>= 7`) distinct `(tag, a0, a1)` equivalence classes. */
    _Static_assert(CBMC_UF_MEMO_CAP == 6u, "cbmc_uf_memo_f64 rules sized for CBMC_UF_MEMO_CAP == 6");
    static int s_init = 0;
    static uint32_t k_tag0 = 0u, k_tag1 = 0u, k_tag2 = 0u, k_tag3 = 0u, k_tag4 = 0u;
    static double k_a0_0 = 0.0, k_a0_1 = 0.0, k_a0_2 = 0.0, k_a0_3 = 0.0, k_a0_4 = 0.0;
    static double k_a1_0 = 0.0, k_a1_1 = 0.0, k_a1_2 = 0.0, k_a1_3 = 0.0, k_a1_4 = 0.0;
    static uint64_t k_r0 = 0ULL, k_r1 = 0ULL, k_r2 = 0ULL, k_r3 = 0ULL, k_r4 = 0ULL, k_rdef = 0ULL;

#ifndef SSCM_CBMC_COVER_PASS
    static uint32_t p_tag5 = 0u, p_tag6 = 0u;
    static double p_a0_5 = 0.0, p_a0_6 = 0.0;
    static double p_a1_5 = 0.0, p_a1_6 = 0.0;
    static int s_all7_distinct = 0;
    static uint32_t seen_mask = 0u;
#endif

    if (!s_init) {
        k_tag0 = nondet_u32(); k_a0_0 = nondet_uf_f64(); k_a1_0 = nondet_uf_f64(); k_r0 = nondet_u64();
        k_tag1 = nondet_u32(); k_a0_1 = nondet_uf_f64(); k_a1_1 = nondet_uf_f64(); k_r1 = nondet_u64();
        k_tag2 = nondet_u32(); k_a0_2 = nondet_uf_f64(); k_a1_2 = nondet_uf_f64(); k_r2 = nondet_u64();
        k_tag3 = nondet_u32(); k_a0_3 = nondet_uf_f64(); k_a1_3 = nondet_uf_f64(); k_r3 = nondet_u64();
        k_tag4 = nondet_u32(); k_a0_4 = nondet_uf_f64(); k_a1_4 = nondet_uf_f64(); k_r4 = nondet_u64();
        k_rdef = nondet_u64();
#ifndef SSCM_CBMC_COVER_PASS
        p_tag5 = nondet_u32(); p_a0_5 = nondet_uf_f64(); p_a1_5 = nondet_uf_f64();
        p_tag6 = nondet_u32(); p_a0_6 = nondet_uf_f64(); p_a1_6 = nondet_uf_f64();
        {
#define CBMC_UF_DUP_PAIR(ti, x0i, x1i, tj, x0j, x1j) \
            cbmc_uf_key_eq((ti), (x0i), (x1i), (tj), (x0j), (x1j))
            int any_dup =
                CBMC_UF_DUP_PAIR(k_tag0, k_a0_0, k_a1_0, k_tag1, k_a0_1, k_a1_1) |
                CBMC_UF_DUP_PAIR(k_tag0, k_a0_0, k_a1_0, k_tag2, k_a0_2, k_a1_2) |
                CBMC_UF_DUP_PAIR(k_tag0, k_a0_0, k_a1_0, k_tag3, k_a0_3, k_a1_3) |
                CBMC_UF_DUP_PAIR(k_tag0, k_a0_0, k_a1_0, k_tag4, k_a0_4, k_a1_4) |
                CBMC_UF_DUP_PAIR(k_tag0, k_a0_0, k_a1_0, p_tag5, p_a0_5, p_a1_5) |
                CBMC_UF_DUP_PAIR(k_tag0, k_a0_0, k_a1_0, p_tag6, p_a0_6, p_a1_6) |
                CBMC_UF_DUP_PAIR(k_tag1, k_a0_1, k_a1_1, k_tag2, k_a0_2, k_a1_2) |
                CBMC_UF_DUP_PAIR(k_tag1, k_a0_1, k_a1_1, k_tag3, k_a0_3, k_a1_3) |
                CBMC_UF_DUP_PAIR(k_tag1, k_a0_1, k_a1_1, k_tag4, k_a0_4, k_a1_4) |
                CBMC_UF_DUP_PAIR(k_tag1, k_a0_1, k_a1_1, p_tag5, p_a0_5, p_a1_5) |
                CBMC_UF_DUP_PAIR(k_tag1, k_a0_1, k_a1_1, p_tag6, p_a0_6, p_a1_6) |
                CBMC_UF_DUP_PAIR(k_tag2, k_a0_2, k_a1_2, k_tag3, k_a0_3, k_a1_3) |
                CBMC_UF_DUP_PAIR(k_tag2, k_a0_2, k_a1_2, k_tag4, k_a0_4, k_a1_4) |
                CBMC_UF_DUP_PAIR(k_tag2, k_a0_2, k_a1_2, p_tag5, p_a0_5, p_a1_5) |
                CBMC_UF_DUP_PAIR(k_tag2, k_a0_2, k_a1_2, p_tag6, p_a0_6, p_a1_6) |
                CBMC_UF_DUP_PAIR(k_tag3, k_a0_3, k_a1_3, k_tag4, k_a0_4, k_a1_4) |
                CBMC_UF_DUP_PAIR(k_tag3, k_a0_3, k_a1_3, p_tag5, p_a0_5, p_a1_5) |
                CBMC_UF_DUP_PAIR(k_tag3, k_a0_3, k_a1_3, p_tag6, p_a0_6, p_a1_6) |
                CBMC_UF_DUP_PAIR(k_tag4, k_a0_4, k_a1_4, p_tag5, p_a0_5, p_a1_5) |
                CBMC_UF_DUP_PAIR(k_tag4, k_a0_4, k_a1_4, p_tag6, p_a0_6, p_a1_6) |
                CBMC_UF_DUP_PAIR(p_tag5, p_a0_5, p_a1_5, p_tag6, p_a0_6, p_a1_6);
#undef CBMC_UF_DUP_PAIR
            s_all7_distinct = !any_dup;
        }
#endif
        s_init = 1;
    }
    if (tag == 0u) {
#ifndef SSCM_CBMC_COVER_PASS
        seen_mask = 0u;
#endif
        return 0.0;
    }

    int m0 = cbmc_uf_key_eq(tag, a0, a1, k_tag0, k_a0_0, k_a1_0);
    int m1 = cbmc_uf_key_eq(tag, a0, a1, k_tag1, k_a0_1, k_a1_1);
    int m2 = cbmc_uf_key_eq(tag, a0, a1, k_tag2, k_a0_2, k_a1_2);
    int m3 = cbmc_uf_key_eq(tag, a0, a1, k_tag3, k_a0_3, k_a1_3);
    int m4 = cbmc_uf_key_eq(tag, a0, a1, k_tag4, k_a0_4, k_a1_4);

#ifndef SSCM_CBMC_COVER_PASS
    {
        int m5 = cbmc_uf_key_eq(tag, a0, a1, p_tag5, p_a0_5, p_a1_5);
        int m6 = cbmc_uf_key_eq(tag, a0, a1, p_tag6, p_a0_6, p_a1_6);
        seen_mask |= (uint32_t)(m0 != 0)
                   | ((uint32_t)(m1 != 0) << 1)
                   | ((uint32_t)(m2 != 0) << 2)
                   | ((uint32_t)(m3 != 0) << 3)
                   | ((uint32_t)(m4 != 0) << 4)
                   | ((uint32_t)(m5 != 0) << 5)
                   | ((uint32_t)(m6 != 0) << 6);
        if (s_all7_distinct && seen_mask == 0x7Fu) {
            __CPROVER_assert(0, "CBMC UF memo table capacity exceeded: distinct UF calls would alias");
        }
    }
#endif

    uint64_t out = cbmc_uf_mux_u64(m4, k_r4, k_rdef);
    out = cbmc_uf_mux_u64(m3, k_r3, out);
    out = cbmc_uf_mux_u64(m2, k_r2, out);
    out = cbmc_uf_mux_u64(m1, k_r1, out);
    out = cbmc_uf_mux_u64(m0, k_r0, out);
    return cbmc_uf_u64_to_f64(out);
}

static inline void cbmc_uf_seed(void) {
    (void)cbmc_uf_memo_f64(0u, 0.0, 0.0);
}

static inline double cbmc_uf_sqrt_f64(double x) {
    return cbmc_uf_memo_f64(CBMC_UF_TAG_SQRT, x, 0.0);
}

static inline double cbmc_uf_log1p_f64(double z) {
    return cbmc_uf_memo_f64(CBMC_UF_TAG_LOG1P, z, 0.0);
}

static inline double cbmc_uf_expm1_f64(double x) {
    return cbmc_uf_memo_f64(CBMC_UF_TAG_EXPM1, x, 0.0);
}

static inline double cbmc_uf_asinh_f64(double x) {
    return cbmc_uf_memo_f64(CBMC_UF_TAG_ASINH, x, 0.0);
}

static inline double cbmc_uf_pow_f64(double x, double a) {
    /* Match `vmath_pow_f64`'s 4 direct algebraic exponent fast-paths (`1.0`, `2.0`, `0.5`, `0.25`);
     * all other `(x, a)` pairs bind bitwise to an unconstrained 64-bit IEEE-754 result. */
    if (a == 1.0) return x;
    if (a == 2.0) return x * x;
    if (a == 0.5) return cbmc_uf_sqrt_f64(x);
    if (a == 0.25) return cbmc_uf_sqrt_f64(cbmc_uf_sqrt_f64(x));
    return cbmc_uf_memo_f64(CBMC_UF_TAG_POW, x, a);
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
