/* cbmc_common.h: Dual-mode (`__CPROVER__` formal CBMC vs concrete native ASan/UBSan self-test)
 * harness primitives, `SSCM_PAD` redzones, proved §5.3 Z * 2^-6 fixed-point lattice generators,
 * independent bijection/layout/view builders, and loop-explicit mini `dense_oracle` (`N <= 5, G <= 6`).
 *
 * IMPORTANT: Always `#include "cbmc_common.h"` AFTER all system and `sscm` headers so
 * `CBMC_COVER_BASE` captures the exact `__COUNTER__` baseline for 100% cover-goal accounting.
 */
#ifndef SSCM_CBMC_COMMON_H
#define SSCM_CBMC_COMMON_H

#include <float.h>
#include <math.h>
#include <setjmp.h>
#include <stddef.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#ifdef __CPROVER__

#define SSCM_CBMC_MODE 1

uint8_t nondet_u8(void);
uint16_t nondet_u16(void);
uint32_t nondet_u32(void);
uint64_t nondet_u64(void);
int8_t nondet_i8(void);
int16_t nondet_i16(void);
int32_t nondet_i32(void);
int64_t nondet_i64(void);
size_t nondet_size_t(void);
float nondet_float(void);
double nondet_double(void);

#define SSCM_ASSUME(cond) __CPROVER_assume(cond)
#ifdef SSCM_CBMC_COVER_PASS
/* Pass B executes only after Pass A (--unwinding-assertions) has formally proved 100% of
 * assertions hold on every path satisfying SSCM_ASSUME. Evaluating `(void)(cond)` preserves
 * all side effects without CBMC `--cover cover` rewriting proved assertions into unsliced
 * `__CPROVER_assume` constraints. */
#define SSCM_ASSERT(cond, msg) ((void)(cond))
#define SSCM_COVER(cond) __CPROVER_cover(cond)
#else
#define SSCM_ASSERT(cond, msg) __CPROVER_assert((cond), (msg))
#define SSCM_COVER(cond) ((void)(cond))
#endif

static inline uint32_t cbmc_range_u32(uint32_t lo, uint32_t hi) {
    uint32_t v = nondet_u32();
    __CPROVER_assume(v >= lo && v <= hi);
    return v;
}

static inline uint64_t cbmc_range_u64(uint64_t lo, uint64_t hi) {
    uint64_t v = nondet_u64();
    __CPROVER_assume(v >= lo && v <= hi);
    return v;
}

static inline int32_t cbmc_range_i32(int32_t lo, int32_t hi) {
    int32_t v = nondet_i32();
    __CPROVER_assume(v >= lo && v <= hi);
    return v;
}

static inline int64_t cbmc_range_i64(int64_t lo, int64_t hi) {
    int64_t v = nondet_i64();
    __CPROVER_assume(v >= lo && v <= hi);
    return v;
}

static inline size_t cbmc_range_size(size_t lo, size_t hi) {
    size_t v = nondet_size_t();
    __CPROVER_assume(v >= lo && v <= hi);
    return v;
}

/* CBMC 6.11.0's internal <stdlib.h> does not provide a body for `qsort`; provide an exact,
 * deterministic insertion-sort model for small bounded proof arrays (`svec`, `spgemm`, `topn`). */
#ifdef qsort
#undef qsort
#endif
void qsort(void *base, size_t nmemb, size_t size, int (*compar)(const void *, const void *)) {
    uint8_t *b = (uint8_t *)base;
    uint8_t tmp[32];
#ifndef SSCM_CBMC_COVER_PASS
    __CPROVER_assert(size > 0u && size <= sizeof(tmp), "cbmc qsort element size in [1, 32]");
#endif
    for (size_t i = 1u; i < nmemb; i++) {
        memcpy(tmp, b + i * size, size);
        size_t j = i;
        while (j > 0u && compar(b + (j - 1u) * size, tmp) > 0) {
            memcpy(b + j * size, b + (j - 1u) * size, size);
            j--;
        }
        memcpy(b + j * size, tmp, size);
    }
}

/* CBMC 6.11.0's built-in `memcpy`/`memset`/`realloc` use VLA `ARRAY_REPLACE`, which drops writes
 * on end-of-object symbolic offsets, aborts Bitwuzla on dynamic resizes, and explodes SMT2 array
 * theory on symbolic lengths, while `__CPROVER_array_copy`/`array_set` abort on struct arrays.
 * Split compile-time constant `n` (`cbmc_mem*_const.0:600`, which folds in 0ms in `symex`) from
 * symbolic `n` (`cbmc_mem*_dyn.0:20`, tightly bounded and verified by `--unwinding-assertions`). */
void *cbmc_memcpy_const(void *dst, const void *src, size_t n) {
    if (n == 0u) return dst;
    uint8_t *d = (uint8_t *)dst;
    const uint8_t *s = (const uint8_t *)src;
#ifndef SSCM_CBMC_COVER_PASS
    __CPROVER_assert(__CPROVER_r_ok(s, n), "memcpy source region readable");
    __CPROVER_assert(__CPROVER_w_ok(d, n), "memcpy destination region writeable");
    if (__CPROVER_same_object(d, s)) {
        __CPROVER_assert(s >= d + n || d >= s + n, "memcpy src/dst overlap");
    }
#endif
    size_t i = 0u;
    for (; i + 8u <= n; i += 8u) {
        d[i + 0u] = s[i + 0u]; d[i + 1u] = s[i + 1u]; d[i + 2u] = s[i + 2u]; d[i + 3u] = s[i + 3u];
        d[i + 4u] = s[i + 4u]; d[i + 5u] = s[i + 5u]; d[i + 6u] = s[i + 6u]; d[i + 7u] = s[i + 7u];
    }
    for (; i < n; i++) {
        d[i] = s[i];
    }
    return dst;
}

void *cbmc_memcpy_dyn(void *dst, const void *src, size_t n) {
    if (n == 0u) return dst;
    uint8_t *d = (uint8_t *)dst;
    const uint8_t *s = (const uint8_t *)src;
#ifndef SSCM_CBMC_COVER_PASS
    __CPROVER_assert(__CPROVER_r_ok(s, n), "memcpy source region readable");
    __CPROVER_assert(__CPROVER_w_ok(d, n), "memcpy destination region writeable");
    if (__CPROVER_same_object(d, s)) {
        __CPROVER_assert(s >= d + n || d >= s + n, "memcpy src/dst overlap");
    }
#endif
    size_t i = 0u;
    for (; i + 8u <= n; i += 8u) {
        d[i + 0u] = s[i + 0u]; d[i + 1u] = s[i + 1u]; d[i + 2u] = s[i + 2u]; d[i + 3u] = s[i + 3u];
        d[i + 4u] = s[i + 4u]; d[i + 5u] = s[i + 5u]; d[i + 6u] = s[i + 6u]; d[i + 7u] = s[i + 7u];
    }
    for (; i < n; i++) {
        d[i] = s[i];
    }
    return dst;
}

void *cbmc_memcpy_f64_from_f64(double *dst, const double *src, size_t n) {
    if (n == 0u) return dst;
#ifndef SSCM_CBMC_COVER_PASS
    __CPROVER_assert((n & 7u) == 0u, "f64 memcpy byte count multiple of 8");
    __CPROVER_assert(__CPROVER_r_ok(src, n), "memcpy source region readable");
    __CPROVER_assert(__CPROVER_w_ok(dst, n), "memcpy destination region writeable");
#endif
    size_t cnt = n >> 3;
    for (size_t k = 0u; k < cnt; k++) dst[k] = src[k];
    return dst;
}

void *cbmc_memcpy_f64_from_any(double *dst, const void *src, size_t n) {
    if (n == 0u) return dst;
    const uint8_t *s = (const uint8_t *)src;
#ifndef SSCM_CBMC_COVER_PASS
    __CPROVER_assert((n & 7u) == 0u, "f64 memcpy byte count multiple of 8");
    __CPROVER_assert(__CPROVER_r_ok(s, n), "memcpy source region readable");
    __CPROVER_assert(__CPROVER_w_ok(dst, n), "memcpy destination region writeable");
#endif
    size_t cnt = n >> 3;
    for (size_t k = 0u; k < cnt; k++) {
        const uint8_t *b = s + (k << 3);
        uint64_t u = (uint64_t)b[0] | ((uint64_t)b[1] << 8) | ((uint64_t)b[2] << 16) | ((uint64_t)b[3] << 24) |
                     ((uint64_t)b[4] << 32) | ((uint64_t)b[5] << 40) | ((uint64_t)b[6] << 48) | ((uint64_t)b[7] << 56);
        union { uint64_t u; double d; } conv;
        conv.u = u;
        dst[k] = conv.d;
    }
    return dst;
}

void *cbmc_memcpy_any_from_f64(void *dst, const double *src, size_t n) {
    if (n == 0u) return dst;
    uint8_t *d = (uint8_t *)dst;
#ifndef SSCM_CBMC_COVER_PASS
    __CPROVER_assert((n & 7u) == 0u, "f64 memcpy byte count multiple of 8");
    __CPROVER_assert(__CPROVER_r_ok(src, n), "memcpy source region readable");
    __CPROVER_assert(__CPROVER_w_ok(d, n), "memcpy destination region writeable");
#endif
    size_t cnt = n >> 3;
    for (size_t k = 0u; k < cnt; k++) {
        union { double d; uint64_t u; } conv;
        conv.d = src[k];
        uint64_t v = conv.u;
        uint8_t *b = d + (k << 3);
        b[0] = (uint8_t)v; b[1] = (uint8_t)(v >> 8); b[2] = (uint8_t)(v >> 16); b[3] = (uint8_t)(v >> 24);
        b[4] = (uint8_t)(v >> 32); b[5] = (uint8_t)(v >> 40); b[6] = (uint8_t)(v >> 48); b[7] = (uint8_t)(v >> 56);
    }
    return dst;
}

void *cbmc_memcpy_f32_from_f32(float *dst, const float *src, size_t n) {
    if (n == 0u) return dst;
#ifndef SSCM_CBMC_COVER_PASS
    __CPROVER_assert((n & 3u) == 0u, "f32 memcpy byte count multiple of 4");
    __CPROVER_assert(__CPROVER_r_ok(src, n), "memcpy source region readable");
    __CPROVER_assert(__CPROVER_w_ok(dst, n), "memcpy destination region writeable");
#endif
    size_t cnt = n >> 2;
    for (size_t k = 0u; k < cnt; k++) dst[k] = src[k];
    return dst;
}

void *cbmc_memcpy_f32_from_any(float *dst, const void *src, size_t n) {
    if (n == 0u) return dst;
    const uint8_t *s = (const uint8_t *)src;
#ifndef SSCM_CBMC_COVER_PASS
    __CPROVER_assert((n & 3u) == 0u, "f32 memcpy byte count multiple of 4");
    __CPROVER_assert(__CPROVER_r_ok(s, n), "memcpy source region readable");
    __CPROVER_assert(__CPROVER_w_ok(dst, n), "memcpy destination region writeable");
#endif
    size_t cnt = n >> 2;
    for (size_t k = 0u; k < cnt; k++) {
        const uint8_t *b = s + (k << 2);
        uint32_t u = (uint32_t)b[0] | ((uint32_t)b[1] << 8) | ((uint32_t)b[2] << 16) | ((uint32_t)b[3] << 24);
        union { uint32_t u; float f; } conv;
        conv.u = u;
        dst[k] = conv.f;
    }
    return dst;
}

void *cbmc_memcpy_any_from_f32(void *dst, const float *src, size_t n) {
    if (n == 0u) return dst;
    uint8_t *d = (uint8_t *)dst;
#ifndef SSCM_CBMC_COVER_PASS
    __CPROVER_assert((n & 3u) == 0u, "f32 memcpy byte count multiple of 4");
    __CPROVER_assert(__CPROVER_r_ok(src, n), "memcpy source region readable");
    __CPROVER_assert(__CPROVER_w_ok(d, n), "memcpy destination region writeable");
#endif
    size_t cnt = n >> 2;
    for (size_t k = 0u; k < cnt; k++) {
        union { float f; uint32_t u; } conv;
        conv.f = src[k];
        uint32_t v = conv.u;
        uint8_t *b = d + (k << 2);
        b[0] = (uint8_t)v; b[1] = (uint8_t)(v >> 8); b[2] = (uint8_t)(v >> 16); b[3] = (uint8_t)(v >> 24);
    }
    return dst;
}

void *cbmc_memset_const(void *dst, int c, size_t n) {
    if (n == 0u) return dst;
    uint8_t *d = (uint8_t *)dst;
    uint8_t b = (uint8_t)c;
#ifndef SSCM_CBMC_COVER_PASS
    __CPROVER_assert(__CPROVER_w_ok(d, n), "memset destination region writeable");
#endif
    size_t i = 0u;
    for (; i + 8u <= n; i += 8u) {
        d[i + 0u] = b; d[i + 1u] = b; d[i + 2u] = b; d[i + 3u] = b;
        d[i + 4u] = b; d[i + 5u] = b; d[i + 6u] = b; d[i + 7u] = b;
    }
    for (; i < n; i++) {
        d[i] = b;
    }
    return dst;
}

void *cbmc_memset_dyn(void *dst, int c, size_t n) {
    if (n == 0u) return dst;
    uint8_t *d = (uint8_t *)dst;
    uint8_t b = (uint8_t)c;
#ifndef SSCM_CBMC_COVER_PASS
    __CPROVER_assert(__CPROVER_w_ok(d, n), "memset destination region writeable");
#endif
    size_t i = 0u;
    for (; i + 8u <= n; i += 8u) {
        d[i + 0u] = b; d[i + 1u] = b; d[i + 2u] = b; d[i + 3u] = b;
        d[i + 4u] = b; d[i + 5u] = b; d[i + 6u] = b; d[i + 7u] = b;
    }
    for (; i < n; i++) {
        d[i] = b;
    }
    return dst;
}

void *cbmc_memset_f64(double *dst, int c, size_t n) {
    if (n == 0u) return dst;
#ifndef SSCM_CBMC_COVER_PASS
    __CPROVER_assert((n & 7u) == 0u, "f64 memset byte count multiple of 8");
    __CPROVER_assert(__CPROVER_w_ok(dst, n), "memset destination region writeable");
#endif
    double val = 0.0;
    if ((uint8_t)c != 0u) {
        uint8_t b = (uint8_t)c;
        uint32_t w32 = (uint32_t)b | ((uint32_t)b << 8);
        w32 |= (w32 << 16);
        union { uint64_t u; double d; } conv;
        conv.u = (uint64_t)w32 | ((uint64_t)w32 << 32);
        val = conv.d;
    }
    size_t cnt = n >> 3;
    for (size_t k = 0u; k < cnt; k++) dst[k] = val;
    return dst;
}

void *cbmc_memset_f32(float *dst, int c, size_t n) {
    if (n == 0u) return dst;
#ifndef SSCM_CBMC_COVER_PASS
    __CPROVER_assert((n & 3u) == 0u, "f32 memset byte count multiple of 4");
    __CPROVER_assert(__CPROVER_w_ok(dst, n), "memset destination region writeable");
#endif
    float val = 0.0f;
    if ((uint8_t)c != 0u) {
        uint8_t b = (uint8_t)c;
        uint32_t w32 = (uint32_t)b | ((uint32_t)b << 8);
        w32 |= (w32 << 16);
        union { uint32_t u; float f; } conv;
        conv.u = w32;
        val = conv.f;
    }
    size_t cnt = n >> 2;
    for (size_t k = 0u; k < cnt; k++) dst[k] = val;
    return dst;
}

#ifndef SSCM_CBMC_COVER_PASS
#define CBMC_INT_MEM_ASSERT(cond, msg) __CPROVER_assert((cond), (msg))
#else
#define CBMC_INT_MEM_ASSERT(cond, msg) ((void)0)
#endif

#define CBMC_DEF_INT_MEM(SFX, T, SH, MASK, MUL_ONE)                          \
void *cbmc_memcpy_##SFX(T *dst, const T *src, size_t n) {                    \
    if (n == 0u) return dst;                                                 \
    CBMC_INT_MEM_ASSERT((n & (MASK)) == 0u, "int memcpy byte count aligned");\
    CBMC_INT_MEM_ASSERT(__CPROVER_r_ok(src, n), "memcpy src readable");      \
    CBMC_INT_MEM_ASSERT(__CPROVER_w_ok(dst, n), "memcpy dst writeable");     \
    size_t cnt = n >> (SH);                                                  \
    for (size_t k = 0u; k < cnt; k++) dst[k] = src[k];                       \
    return dst;                                                              \
}                                                                            \
void *cbmc_memset_##SFX(T *dst, int c, size_t n) {                           \
    if (n == 0u) return dst;                                                 \
    CBMC_INT_MEM_ASSERT((n & (MASK)) == 0u, "int memset byte count aligned");\
    CBMC_INT_MEM_ASSERT(__CPROVER_w_ok(dst, n), "memset dst writeable");     \
    uint8_t b = (uint8_t)c;                                                  \
    T val = b ? (T)((uint64_t)b * (MUL_ONE)) : (T)0;                         \
    size_t cnt = n >> (SH);                                                  \
    for (size_t k = 0u; k < cnt; k++) dst[k] = val;                          \
    return dst;                                                              \
}

CBMC_DEF_INT_MEM(u64, uint64_t, 3, 7u, 0x0101010101010101ULL)
CBMC_DEF_INT_MEM(i64, int64_t,  3, 7u, 0x0101010101010101ULL)
CBMC_DEF_INT_MEM(u32, uint32_t, 2, 3u, 0x01010101ULL)
CBMC_DEF_INT_MEM(i32, int32_t,  2, 3u, 0x01010101ULL)
CBMC_DEF_INT_MEM(u16, uint16_t, 1, 1u, 0x0101ULL)
CBMC_DEF_INT_MEM(i16, int16_t,  1, 1u, 0x0101ULL)
#undef CBMC_DEF_INT_MEM

#ifdef realloc
#undef realloc
#endif
void *realloc(void *ptr, size_t new_size) {
    if (ptr == NULL) {
        return malloc(new_size);
    }
    if (new_size == 0u) {
        free(ptr);
        return NULL;
    }
#ifndef SSCM_CBMC_COVER_PASS
    __CPROVER_assert(__CPROVER_POINTER_OFFSET(ptr) == 0, "realloc pointer at base of object");
#endif
    size_t old_sz = __CPROVER_OBJECT_SIZE(ptr);
    void *nb = malloc(new_size);
    if (!nb) return NULL;
    size_t copy_sz = (old_sz < new_size) ? old_sz : new_size;
    cbmc_memcpy_dyn(nb, ptr, copy_sz);
    free(ptr);
    return nb;
}

#else /* !__CPROVER__ : Concrete Native Self-Test Mode */

#define SSCM_CBMC_MODE 0

#define CBMC_MAX_COVERS 512

typedef struct {
    const char *file;
    const char *expr;
    int line;
    uint64_t evals;
    uint64_t hits;
} cbmc_cover_entry;

static uint64_t g_cbmc_rng = 0x202612215353434DULL;
static jmp_buf g_cbmc_jmp_env;
static int g_cbmc_jmp_active = 0;
static const char *g_cbmc_cur_harness = "(init)";
static uint64_t g_cbmc_cur_trial = 0ULL;
static uint64_t g_cbmc_total_trials = 0ULL;
static uint64_t g_cbmc_valid_trials = 0ULL;
static int g_cbmc_harness_count = 0;
static cbmc_cover_entry g_cbmc_covers[CBMC_MAX_COVERS];

static inline uint64_t cbmc_rng_next(void) {
    uint64_t z = (g_cbmc_rng += 0x9E3779B97F4A7C15ULL);
    z = (z ^ (z >> 30)) * 0xBF58476D1CE4E5B9ULL;
    z = (z ^ (z >> 27)) * 0x94D049BB133111EBULL;
    return z ^ (z >> 31);
}

static inline uint8_t nondet_u8(void) {
    uint64_t r = cbmc_rng_next();
    if ((r & 7ULL) == 0ULL) {
        static const uint8_t edges[8] = {0u, 1u, 2u, 7u, 63u, 64u, 127u, 255u};
        return edges[(r >> 3) & 7ULL];
    }
    return (uint8_t)r;
}

static inline uint16_t nondet_u16(void) {
    uint64_t r = cbmc_rng_next();
    if ((r & 7ULL) == 0ULL) {
        static const uint16_t edges[8] = {0u, 1u, 2u, 63u, 64u, 255u, 32767u, 65535u};
        return edges[(r >> 3) & 7ULL];
    }
    return (uint16_t)r;
}

static inline uint32_t nondet_u32(void) {
    static const uint32_t edges[32] = {
        0u, 1u, 2u, 3u, 4u, 7u, 8u, 15u,
        16u, 31u, 32u, 63u, 64u, 65u, 66u, 127u,
        128u, 131u, 192u, 193u, 255u, 256u, 1023u, 1024u,
        1025u, 4096u, 65534u, 65535u, 0x3FFFFFFFu, 0x7FFFFFFEu, 0x7FFFFFFFu, 0xFFFFFFFFu
    };
    uint64_t r = cbmc_rng_next();
    unsigned mode = (unsigned)(r & 7ULL);
    if (mode <= 2u) return edges[(r >> 3) & 31ULL];
    if (mode == 3u) {
        unsigned sh = (unsigned)((r >> 8) & 31ULL);
        uint32_t delta = (uint32_t)((r >> 16) & 7ULL) - 3u;
        return (1u << sh) + delta;
    }
    return (uint32_t)(r >> 16);
}

static inline uint64_t nondet_u64(void) {
    static const uint64_t edges[16] = {
        0ULL, 1ULL, 2ULL, 7ULL, 63ULL, 64ULL, 65ULL, 255ULL,
        0x5555555555555555ULL, 0xAAAAAAAAAAAAAAAAULL,
        0x1111111111111111ULL, 0x0101010101010101ULL,
        0x7FFFFFFFFFFFFFFFULL, 0x8000000000000000ULL,
        0xFFFFFFFFULL, ~0ULL
    };
    uint64_t r = cbmc_rng_next();
    if ((r & 3ULL) == 0ULL) return edges[(r >> 2) & 15ULL];
    if ((r & 3ULL) == 1ULL) {
        unsigned sh = (unsigned)((r >> 8) & 63ULL);
        return (1ULL << sh) ^ ((r >> 20) & 3ULL);
    }
    return cbmc_rng_next();
}

static inline int8_t nondet_i8(void) { return (int8_t)nondet_u8(); }
static inline int16_t nondet_i16(void) { return (int16_t)nondet_u16(); }
static inline int32_t nondet_i32(void) { return (int32_t)nondet_u32(); }
static inline int64_t nondet_i64(void) { return (int64_t)nondet_u64(); }
static inline size_t nondet_size_t(void) { return (size_t)nondet_u64(); }

static inline double nondet_double(void) {
    static const uint64_t special_bits[16] = {
        0x0000000000000000ULL, /* +0.0 */
        0x8000000000000000ULL, /* -0.0 */
        0x3FF0000000000000ULL, /* +1.0 */
        0xBFF0000000000000ULL, /* -1.0 */
        0x3FD0000000000000ULL, /* +0.25 */
        0xBFD0000000000000ULL, /* -0.25 */
        0x0000000000000001ULL, /* smallest +subnormal */
        0x8000000000000001ULL, /* smallest -subnormal */
        0x000FFFFFFFFFFFFFULL, /* largest +subnormal */
        0x0010000000000000ULL, /* DBL_MIN */
        0x7FEFFFFFFFFFFFFFULL, /* DBL_MAX */
        0xFFEFFFFFFFFFFFFFULL, /* -DBL_MAX */
        0x7FF0000000000000ULL, /* +Inf */
        0xFFF0000000000000ULL, /* -Inf */
        0x7FF8000000000000ULL, /* qNaN */
        0xFFF8000000000013ULL  /* signed payload NaN */
    };
    uint64_t r = cbmc_rng_next();
    uint64_t bits;
    unsigned mode = (unsigned)(r & 7ULL);
    if (mode <= 3u) {
        bits = special_bits[(r >> 3) & 15ULL];
    } else if (mode <= 5u) {
        double v = ((double)(int32_t)((r >> 8) % 2001ULL) - 1000.0) * 0.125;
        memcpy(&bits, &v, sizeof(bits));
    } else {
        bits = cbmc_rng_next();
    }
    double out = 0.0;
    memcpy(&out, &bits, sizeof(out));
    return out;
}

static inline float nondet_float(void) {
    static const uint32_t special_bits[12] = {
        0x00000000u, /* +0.0f */
        0x80000000u, /* -0.0f */
        0x3F800000u, /* +1.0f */
        0xBF800000u, /* -1.0f */
        0x00000001u, /* +subnormal */
        0x80000001u, /* -subnormal */
        0x00800000u, /* FLT_MIN */
        0x7F7FFFFFu, /* FLT_MAX */
        0x7F800000u, /* +Inf */
        0xFF800000u, /* -Inf */
        0x7FC00000u, /* qNaN */
        0xFFC00007u  /* -qNaN */
    };
    uint64_t r = cbmc_rng_next();
    uint32_t bits;
    if ((r & 3ULL) <= 1ULL) {
        bits = special_bits[(r >> 2) & 15ULL % 12ULL];
    } else if ((r & 3ULL) == 2ULL) {
        float v = ((float)(int32_t)((r >> 8) % 513ULL) - 256.0f) * 0.25f;
        memcpy(&bits, &v, sizeof(bits));
    } else {
        bits = (uint32_t)(r >> 16);
    }
    float out = 0.0f;
    memcpy(&out, &bits, sizeof(out));
    return out;
}

static inline uint32_t cbmc_range_u32(uint32_t lo, uint32_t hi) {
    if (lo >= hi) return lo;
    uint64_t r = cbmc_rng_next();
    unsigned mode = (unsigned)(r & 7ULL);
    if (mode == 0u) return lo;
    if (mode == 1u) return hi;
    if (mode == 2u && hi - lo >= 2u) return ((r >> 3) & 1ULL) ? (lo + 1u) : (hi - 1u);
    uint64_t span = (uint64_t)hi - (uint64_t)lo + 1ULL;
    return lo + (uint32_t)((r >> 8) % span);
}

static inline uint64_t cbmc_range_u64(uint64_t lo, uint64_t hi) {
    if (lo >= hi) return lo;
    uint64_t r = cbmc_rng_next();
    unsigned mode = (unsigned)(r & 7ULL);
    if (mode == 0u) return lo;
    if (mode == 1u) return hi;
    uint64_t span = hi - lo;
    if (span == ~0ULL) return cbmc_rng_next();
    return lo + (cbmc_rng_next() % (span + 1ULL));
}

static inline int32_t cbmc_range_i32(int32_t lo, int32_t hi) {
    if (lo >= hi) return lo;
    uint64_t r = cbmc_rng_next();
    unsigned mode = (unsigned)(r & 7ULL);
    if (mode == 0u) return lo;
    if (mode == 1u) return hi;
    if (mode == 2u && lo <= 0 && hi >= 0) return 0;
    uint64_t span = (uint64_t)(int64_t)hi - (uint64_t)(int64_t)lo + 1ULL;
    return (int32_t)((int64_t)lo + (int64_t)((r >> 8) % span));
}

static inline int64_t cbmc_range_i64(int64_t lo, int64_t hi) {
    if (lo >= hi) return lo;
    uint64_t r = cbmc_rng_next();
    if ((r & 7ULL) == 0ULL) return lo;
    if ((r & 7ULL) == 1ULL) return hi;
    if ((r & 7ULL) == 2ULL && lo <= 0 && hi >= 0) return 0;
    uint64_t span = (uint64_t)hi - (uint64_t)lo + 1ULL;
    return lo + (int64_t)((r >> 8) % span);
}

static inline size_t cbmc_range_size(size_t lo, size_t hi) {
    return (size_t)cbmc_range_u64((uint64_t)lo, (uint64_t)hi);
}

static inline void cbmc_assume_impl(int cond) {
    if (!cond) {
        if (g_cbmc_jmp_active) {
            longjmp(g_cbmc_jmp_env, 1);
        }
        fprintf(stderr, "[CBMC-CONCRETE FAIL] Assumption failed outside harness!\n");
        abort();
    }
}

static inline void cbmc_assert_impl(int cond, const char *file, int line, const char *msg) {
    if (!cond) {
        fprintf(
            stderr,
            "[CBMC-CONCRETE FAIL] %s:%d (harness=%s, trial=%llu): %s\n",
            file, line, g_cbmc_cur_harness, (unsigned long long)g_cbmc_cur_trial, msg
        );
        fflush(stderr);
        abort();
    }
}

static inline void cbmc_record_cover(int id, const char *file, int line, const char *expr, int hit) {
    if (id < 0 || id >= CBMC_MAX_COVERS) {
        fprintf(stderr, "[CBMC-CONCRETE FAIL] Cover ID %d out of range [0, %d)\n", id, CBMC_MAX_COVERS);
        abort();
    }
    cbmc_cover_entry *e = &g_cbmc_covers[id];
    if (!e->expr) {
        e->file = file;
        e->line = line;
        e->expr = expr;
    }
    e->evals++;
    if (hit) e->hits++;
}

#if defined(__GNUC__) || defined(__clang__)
__attribute__((noinline))
#endif
static void cbmc_run_harness(void (*fn)(void), const char *name, uint64_t n_trials) {
    g_cbmc_cur_harness = name;
    g_cbmc_harness_count++;
    volatile uint64_t name_hash = 14695981039346656037ULL;
    for (const char *p = name; *p; p++) {
        name_hash = (name_hash ^ (uint64_t)(uint8_t)(*p)) * 1099511628211ULL;
    }
    for (volatile uint64_t t = 0ULL; t < n_trials; t++) {
        uint64_t cur_t = t;
        g_cbmc_cur_trial = cur_t;
        g_cbmc_total_trials++;
        g_cbmc_rng = name_hash ^ (cur_t * 0x9E3779B97F4A7C15ULL + 0xD1B54A32D192ED03ULL);
        g_cbmc_jmp_active = 1;
        if (setjmp(g_cbmc_jmp_env) == 0) {
            fn();
            g_cbmc_valid_trials++;
        }
        g_cbmc_jmp_active = 0;
    }
}

static inline int cbmc_finish_concrete(const char *file, int total_covers) {
    if (total_covers < 0 || total_covers > CBMC_MAX_COVERS) {
        fprintf(stderr, "[CBMC-CONCRETE FAIL] Invalid total_covers=%d in %s\n", total_covers, file);
        return 1;
    }
    int hit_covers = 0;
    int missing = 0;
    for (int id = 0; id < total_covers; id++) {
        if (g_cbmc_covers[id].hits > 0ULL) {
            hit_covers++;
        } else {
            missing++;
            if (g_cbmc_covers[id].expr) {
                fprintf(
                    stderr,
                    "[CBMC-CONCRETE UNREACHED COVER] #%d at %s:%d: %s (evals=%llu, hits=0)\n",
                    id, g_cbmc_covers[id].file, g_cbmc_covers[id].line, g_cbmc_covers[id].expr,
                    (unsigned long long)g_cbmc_covers[id].evals
                );
            } else {
                fprintf(
                    stderr,
                    "[CBMC-CONCRETE UNREACHED COVER] #%d in %s (never reached at runtime!)\n",
                    id, file
                );
            }
        }
    }
    if (missing > 0 || g_cbmc_valid_trials == 0ULL) {
        fprintf(
            stderr,
            "[CBMC-CONCRETE FAIL] file=%s harnesses=%d valid_trials=%llu/%llu covers_hit=%d/%d\n",
            file, g_cbmc_harness_count,
            (unsigned long long)g_cbmc_valid_trials,
            (unsigned long long)g_cbmc_total_trials,
            hit_covers, total_covers
        );
        return 1;
    }
    printf(
        "[CBMC-CONCRETE PASS] file=%s harnesses=%d valid_trials=%llu/%llu covers_hit=%d/%d\n",
        file, g_cbmc_harness_count,
        (unsigned long long)g_cbmc_valid_trials,
        (unsigned long long)g_cbmc_total_trials,
        hit_covers, total_covers
    );
    fflush(stdout);
    return 0;
}

#define SSCM_ASSUME(cond) cbmc_assume_impl((cond) ? 1 : 0)
#define SSCM_ASSERT(cond, msg) cbmc_assert_impl((cond) ? 1 : 0, __FILE__, __LINE__, (msg))
#define SSCM_COVER_AT(cond, cnt) \
    cbmc_record_cover((int)((cnt) - CBMC_COVER_BASE), __FILE__, __LINE__, #cond, (cond) ? 1 : 0)
#define SSCM_COVER(cond) SSCM_COVER_AT((cond), __COUNTER__)
#define CBMC_RUN_HARNESS(fn, trials) cbmc_run_harness((fn), #fn, (trials))
#define CBMC_FINISH_CONCRETE() cbmc_finish_concrete(__FILE__, (int)(__COUNTER__ - CBMC_COVER_BASE))

#endif /* __CPROVER__ */

/* ---------------------------------------------------------------- IEEE-754 Bit-Identity & Redzone Helpers */

static inline uint64_t cbmc_f64_bits(double x) {
#ifdef __CPROVER__
    union { double d; uint64_t u; } conv;
    conv.d = x;
    return conv.u;
#else
    uint64_t b = 0ULL;
    memcpy(&b, &x, sizeof(b));
    return b;
#endif
}

static inline uint32_t cbmc_f32_bits(float x) {
#ifdef __CPROVER__
    union { float f; uint32_t u; } conv;
    conv.f = x;
    return conv.u;
#else
    uint32_t b = 0u;
    memcpy(&b, &x, sizeof(b));
    return b;
#endif
}

static inline uint64_t cbmc_f64_canon_zero_bits(double x) {
    if (x == 0.0) return 0ULL;
    return cbmc_f64_bits(x);
}

static inline uint32_t cbmc_f32_canon_zero_bits(float x) {
    if (x == 0.0f) return 0u;
    return cbmc_f32_bits(x);
}

/* Assert 0-ULP bit-identity with canonical `+0.0` check on `got` (`got == 0.0 ==> !signbit(got)`).
 * Note: For all non-NaN IEEE-754 floats, `got == ref` (`fp.eq`) holds iff `got` and `ref` have identical
 * sign/exponent/mantissa bits or are both `+-0.0`; checking `!signbit(got)` when `got == 0.0` enforces `+0.0`
 * without introducing existential `bvfromfloat` bit-vector Skolem variables on every non-zero output. */
static inline void cbmc_assert_f64_0ulp_poszero(double got, double ref, const char *msg) {
#ifdef __CPROVER__
    (void)msg;
    if (isnan(ref)) {
        SSCM_ASSERT(isnan(got), "cbmc_assert_f64_0ulp_poszero: expected NaN");
        return;
    }
    SSCM_ASSERT(!isnan(got), "cbmc_assert_f64_0ulp_poszero: unexpected NaN");
    if (got == 0.0) {
        SSCM_ASSERT(!signbit(got), "cbmc_assert_f64_0ulp_poszero: expected canonical +0.0");
    }
    SSCM_ASSERT(got == ref, "cbmc_assert_f64_0ulp_poszero: 0-ULP f64 mismatch");
#else
    if (isnan(ref)) {
        SSCM_ASSERT(isnan(got), msg);
        return;
    }
    SSCM_ASSERT(!isnan(got), msg);
    if (got == 0.0) {
        SSCM_ASSERT(cbmc_f64_bits(got) == 0ULL, msg);
    }
    SSCM_ASSERT(cbmc_f64_canon_zero_bits(got) == cbmc_f64_canon_zero_bits(ref), msg);
#endif
}

static inline void cbmc_assert_f64_0ulp_allow_negzero(double got, double ref, const char *msg) {
#ifdef __CPROVER__
    (void)msg;
    if (isnan(ref)) {
        SSCM_ASSERT(isnan(got), "cbmc_assert_f64_0ulp_allow_negzero: expected NaN");
        return;
    }
    SSCM_ASSERT(!isnan(got), "cbmc_assert_f64_0ulp_allow_negzero: unexpected NaN");
    SSCM_ASSERT(got == ref, "cbmc_assert_f64_0ulp_allow_negzero: 0-ULP f64 mismatch");
#else
    if (isnan(ref)) {
        SSCM_ASSERT(isnan(got), msg);
        return;
    }
    SSCM_ASSERT(!isnan(got), msg);
    SSCM_ASSERT(cbmc_f64_canon_zero_bits(got) == cbmc_f64_canon_zero_bits(ref), msg);
#endif
}

static inline void cbmc_assert_f32_0ulp_allow_negzero(float got, float ref, const char *msg) {
#ifdef __CPROVER__
    (void)msg;
    if (isnan(ref)) {
        SSCM_ASSERT(isnan(got), "cbmc_assert_f32_0ulp_allow_negzero: expected NaN");
        return;
    }
    SSCM_ASSERT(!isnan(got), "cbmc_assert_f32_0ulp_allow_negzero: unexpected NaN");
    SSCM_ASSERT(got == ref, "cbmc_assert_f32_0ulp_allow_negzero: 0-ULP f32 mismatch");
#else
    if (isnan(ref)) {
        SSCM_ASSERT(isnan(got), msg);
        return;
    }
    SSCM_ASSERT(!isnan(got), msg);
    SSCM_ASSERT(cbmc_f32_canon_zero_bits(got) == cbmc_f32_canon_zero_bits(ref), msg);
#endif
}

#ifdef SSCM_PAD
static inline void cbmc_assert_zero_pad(const uint8_t *buf, size_t logical_len) {
#ifdef __CPROVER__
    size_t k = cbmc_range_size(0u, (size_t)SSCM_PAD - 1u);
    SSCM_ASSERT(buf[logical_len + k] == 0u, "SSCM_PAD trailing 64-byte redzone must remain zero");
#else
    for (size_t k = 0u; k < (size_t)SSCM_PAD; k++) {
        SSCM_ASSERT(buf[logical_len + k] == 0u, "SSCM_PAD trailing 64-byte redzone must remain zero");
    }
#endif
}
#endif

/* ---------------------------------------------------------------- Proved §5.3 Z * 2^-6 Fixed-Point Lattice */
/* Raw count c in {0..7}, scales s1, s2 in {-7..7} * 2^-2, operand w in {-7..7} * 2^-2:
 * Every intermediate product/cast/sum up to 36 terms sits on Z * 2^-6 with |numerator| <= 86,436 < 2^17 < 2^24,
 * guaranteeing ZERO IEEE-754 rounding in both float32 and float64 across all accumulation orders!
 */
static inline uint32_t cbmc_lattice_count(void) {
    return cbmc_range_u32(0u, 7u);
}

static inline double cbmc_lattice_scale_q4(void) {
#ifdef __CPROVER__
    int32_t k = cbmc_range_i32(-7, 7);
    if (k <= 0) {
        if (k <= -4) return (k <= -6) ? ((k == -7) ? -1.75 : -1.5) : ((k == -5) ? -1.25 : -1.0);
        return (k <= -2) ? ((k == -3) ? -0.75 : -0.5) : ((k == -1) ? -0.25 : 0.0);
    }
    if (k <= 4) return (k <= 2) ? ((k == 1) ? 0.25 : 0.5) : ((k == 3) ? 0.75 : 1.0);
    return (k <= 6) ? ((k == 5) ? 1.25 : 1.5) : 1.75;
#else
    return (double)cbmc_range_i32(-7, 7) * 0.25;
#endif
}

static inline double cbmc_lattice_pos_scale_q4(void) {
#ifdef __CPROVER__
    int32_t k = cbmc_range_i32(1, 7);
    if (k <= 4) return (k <= 2) ? ((k == 1) ? 0.25 : 0.5) : ((k == 3) ? 0.75 : 1.0);
    return (k <= 6) ? ((k == 5) ? 1.25 : 1.5) : 1.75;
#else
    return (double)cbmc_range_i32(1, 7) * 0.25;
#endif
}

static inline float cbmc_lattice_scale_q4_f32(void) {
#ifdef __CPROVER__
    int32_t k = cbmc_range_i32(-7, 7);
    if (k <= 0) {
        if (k <= -4) return (k <= -6) ? ((k == -7) ? -1.75f : -1.5f) : ((k == -5) ? -1.25f : -1.0f);
        return (k <= -2) ? ((k == -3) ? -0.75f : -0.5f) : ((k == -1) ? -0.25f : 0.0f);
    }
    if (k <= 4) return (k <= 2) ? ((k == 1) ? 0.25f : 0.5f) : ((k == 3) ? 0.75f : 1.0f);
    return (k <= 6) ? ((k == 5) ? 1.25f : 1.5f) : 1.75f;
#else
    return (float)cbmc_range_i32(-7, 7) * 0.25f;
#endif
}

/* Signed power-of-two + zero axis post-scales `{-2.0, -1.0, -0.5, 0.0, 0.5, 1.0, 2.0}` (`subset of Z * 2^-2`):
 * Preserves negative/zero/sub-unit/super-unit post-scale coverage (while dense/sparse operands use full odd-mantissa `q4`),
 * avoiding 3-way 53x53x53-bit Wallace-tree multiplier explosion across `N * ncols` simultaneous dot-products. */
static inline double cbmc_lattice_scale_pow2(void) {
    int32_t k = cbmc_range_i32(-3, 3);
    if (k <= 0) return (k <= -2) ? ((k == -3) ? -2.0 : -1.0) : ((k == -1) ? -0.5 : 0.0);
    return (k <= 2) ? ((k == 1) ? 0.5 : 1.0) : 2.0;
}

static inline double cbmc_lattice_pos_scale_pow2(void) {
    int32_t k = cbmc_range_i32(1, 3);
    return (k == 1) ? 0.5 : ((k == 2) ? 1.0 : 2.0);
}

/* ---------------------------------------------------------------- Loop-Explicit Mini `dense_oracle` (N <= 5, G <= 6) */

#define CBMC_MAX_N 6
#define CBMC_MAX_G 6

typedef struct {
    int64_t n_rows;
    int64_t n_cols;
    uint32_t raw[CBMC_MAX_N][CBMC_MAX_G];
} cbmc_dense_oracle;

/* Generate a symbolic bijection `perm[0..n)` over `{0..n-1}` (`n <= 7`). */
static inline void cbmc_gen_perm_i32(int32_t n, int32_t *perm, int32_t *inv) {
#if defined(__CPROVER__) && defined(SSCM_VERIFY_FAST_PERM)
    /* Non-involutive cyclic shift (`perm[i] = (i + 1) % n`, so `perm != inv` on every index for `n >= 3`,
     * and `[1, 0]` for `n == 2`) for Phase-7 SymFPU proofs (`Suites 9 & 10`), avoiding `G!` symbolic
     * coordinate scatter while catching any `p` vs `p^-1` direction swap; full `S_G x S_N` universal
     * permutation algebra is proved over all `G! x N!` bijections in `Suite 8`. */
    for (int32_t i = 0; i < n; i++) {
        perm[i] = (i + 1 < n) ? (i + 1) : 0;
        if (inv) inv[i] = (i > 0) ? (i - 1) : (n - 1);
    }
    return;
#elif defined(__CPROVER__)
    /* Flat constant-index universal quantification over ALL `n!` bijections in `S_n` (eliminates
     * Fisher-Yates nested symbolic-index `WITH` trees while covering 100% of `S_n`). */
    uint32_t seen_mask = 0u;
    for (int32_t i = 0; i < n; i++) {
        uint32_t v = cbmc_range_u32(0u, (uint32_t)(n - 1));
        SSCM_ASSUME(((seen_mask >> v) & 1u) == 0u);
        seen_mask |= (1u << v);
        perm[i] = (int32_t)v;
    }
    if (inv) {
        for (int32_t c = 0; c < n; c++) {
            int32_t pos = 0;
            for (int32_t i = 0; i < n; i++) {
                if (perm[i] == c) pos = i;
            }
            inv[c] = pos;
        }
    }
    return;
#else
    for (int32_t i = 0; i < n; i++) perm[i] = i;
    for (int32_t i = n - 1; i > 0; i--) {
        uint32_t j = cbmc_range_u32(0u, (uint32_t)i);
        int32_t t = perm[i];
        perm[i] = perm[j];
        perm[j] = t;
    }
    if (inv) {
        for (int32_t i = 0; i < n; i++) inv[perm[i]] = i;
    }
#endif
}

static inline void cbmc_gen_perm_i64(int64_t n, int64_t *perm) {
#if defined(__CPROVER__) && defined(SSCM_VERIFY_FAST_PERM)
    for (int64_t i = 0; i < n; i++) perm[i] = (i + 1 < n) ? (i + 1) : 0;
    return;
#elif defined(__CPROVER__)
    uint32_t seen_mask = 0u;
    for (int64_t i = 0; i < n; i++) {
        uint32_t v = cbmc_range_u32(0u, (uint32_t)(n - 1));
        SSCM_ASSUME(((seen_mask >> v) & 1u) == 0u);
        seen_mask |= (1u << v);
        perm[i] = (int64_t)v;
    }
    return;
#else
    for (int64_t i = 0; i < n; i++) perm[i] = i;
    for (int64_t i = n - 1; i > 0; i--) {
        uint32_t j = cbmc_range_u32(0u, (uint32_t)i);
        int64_t t = perm[i];
        perm[i] = perm[j];
        perm[j] = t;
    }
#endif
}

/* Sort `perm[lo..hi)` ascending in-place (enforces intra-tile ascending `src_of_stored`). */
static inline void cbmc_sort_range_i32(int32_t *perm, int32_t lo, int32_t hi) {
    int32_t n = hi - lo;
    if (n <= 1) return;
    if (n <= 6) {
        int32_t *a = perm + lo;
        #define CBMC_CSWAP_I32(i, j) do { if (a[(i)] > a[(j)]) { int32_t t_ = a[(i)]; a[(i)] = a[(j)]; a[(j)] = t_; } } while (0)
        CBMC_CSWAP_I32(0, 1);
        if (n == 2) return;
        CBMC_CSWAP_I32(1, 2); CBMC_CSWAP_I32(0, 1);
        if (n == 3) return;
        CBMC_CSWAP_I32(2, 3); CBMC_CSWAP_I32(1, 2); CBMC_CSWAP_I32(0, 1);
        if (n == 4) return;
        CBMC_CSWAP_I32(3, 4); CBMC_CSWAP_I32(2, 3); CBMC_CSWAP_I32(1, 2); CBMC_CSWAP_I32(0, 1);
        if (n == 5) return;
        CBMC_CSWAP_I32(4, 5); CBMC_CSWAP_I32(3, 4); CBMC_CSWAP_I32(2, 3); CBMC_CSWAP_I32(1, 2); CBMC_CSWAP_I32(0, 1);
        #undef CBMC_CSWAP_I32
        return;
    }
#ifdef __CPROVER__
    SSCM_ASSERT(n <= 6, "small-store tile width <= 6");
    return;
#else
    for (int32_t i = lo + 1; i < hi; i++) {
        int32_t x = perm[i];
        int32_t j = i;
        while (j > lo && perm[j - 1] > x) {
            perm[j] = perm[j - 1];
            j--;
        }
        perm[j] = x;
    }
#endif
}

#if defined(SSCM_ENCODE_C) && defined(SSCM_VALIDATE_C)

typedef struct {
    sscm_store St;
    sscm_store_owned ow;
    uint8_t *framed_data;
    size_t framed_data_len;
    uint8_t *framed_aux;
    size_t framed_aux_len;
    int32_t src_of_stored[CBMC_MAX_G + 1];
    int32_t stored_of_src[CBMC_MAX_G + 1];
    int64_t row_order[CBMC_MAX_N + 1];
    uint8_t sec_rbo_bits[32];
    uint8_t sec_gr_nnz_bits[32];
    uint8_t sec_gr_exc_bits[32];
    uint8_t sec_col_nnz_bits[32];
    uint8_t sec_rord_bits[32];
    uint8_t sec_sos_raw[64];
    uint32_t sec_stored_of_row[CBMC_MAX_N + 1];
} cbmc_built_store;

static inline void cbmc_built_store_free(cbmc_built_store *bs) {
    sscm_store_owned_free(&bs->ow);
    free(bs->framed_data);
    free(bs->framed_aux);
    *bs = (cbmc_built_store){0};
}

/* Encode `orc` (`N <= 5, G <= 6`) into a framed, validated `sscm_store` with symbolic layout parameters. */
static inline int cbmc_build_store_from_oracle(
    const cbmc_dense_oracle *orc,
    int grid_cols_req,
    unsigned th_shift_req,
    int use_row_order,
    int col_nnz_exact,
    uint16_t sef_guard_pct,
    uint16_t absef_guard_pct,
    cbmc_built_store *bs
) {
    *bs = (cbmc_built_store){0};
    const int64_t N = orc->n_rows;
    const int32_t G = (int32_t)orc->n_cols;

    /* Convert oracle dense counts to canonical CSR */
    int32_t indptr[CBMC_MAX_N + 1];
    int32_t indices[CBMC_MAX_N * CBMC_MAX_G + 1];
    uint32_t data[CBMC_MAX_N * CBMC_MAX_G + 1];
    uint64_t col_nnz_src[CBMC_MAX_G + 1] = {0};
    uint32_t max_val = 0u;
    int32_t nnz = 0;
    int has_any_nz = 0;
    indptr[0] = 0;
    for (int64_t r = 0; r < N; r++) {
        for (int32_t c = 0; c < G; c++) {
            uint32_t v = orc->raw[r][c];
            if (v > 0u) {
                has_any_nz = 1;
                indices[nnz] = c;
                data[nnz] = v;
                nnz++;
                col_nnz_src[c]++;
                if (v > max_val) max_val = v;
            }
        }
        indptr[r + 1] = nnz;
    }

    /* Partition columns: active columns in `[0, gnz)` if dead columns exist, or all `G` columns */
#ifdef __CPROVER__
    int32_t n_act_c = 0, n_dead_c = 0;
    for (int32_t c = 0; c < G; c++) {
        if (col_nnz_src[c] > 0ULL) n_act_c++;
        else n_dead_c++;
    }
    int S = 0;
    int32_t gnz = G;
    if (has_any_nz && G > 0) {
#ifndef SSCM_VERIFY_FAST_PERM
        if (n_dead_c > 0 && n_act_c > 0 && (cbmc_range_u32(0u, 1u) == 1u)) {
            gnz = n_act_c;
        }
#endif
        S = grid_cols_req;
        if (S < 1) S = 1;
        if (S > gnz) S = gnz;
    }
    SSCM_ASSUME(S >= 0 && S <= 3);

    sscm_layout L = {0};
    L.n_cols = G;
    L.grid_cols = S;
    L.max_value = has_any_nz ? max_val : 0u;
    L.col_nnz_exact = (uint8_t)(col_nnz_exact != 0);
    unsigned eff_th = (th_shift_req == 0u) ? 0u : ((has_any_nz && N > 0) ? th_shift_req : 0u);
    L.tile_height_shift = (uint8_t)eff_th;
    L.sef_guard_pct = sef_guard_pct;
    L.absef_guard_pct = absef_guard_pct;

    L.col_cuts[0] = 0;
    for (int s = 0; s < S; s++) {
        int32_t num = (int32_t)(s + 1) * gnz;
        L.col_cuts[s + 1] = (S == 1) ? gnz : ((S == 2) ? (num >> 1) : ((num * 43) >> 7));
        if (L.col_cuts[s + 1] <= L.col_cuts[s]) L.col_cuts[s + 1] = L.col_cuts[s] + 1;
    }
    if (S > 0) L.col_cuts[S] = gnz;

#ifdef SSCM_VERIFY_FAST_PERM
    /* Closed-form cross-tile non-involutive bijection (`0` sorting loops, strictly ascending inside every tile!).
     * - When `S >= 2` and `2 * w0 != gnz` (including all `S >= 3` and odd `gnz >= 3`), cyclic shift by `-w0`
     *   (`g in [0, w0) -> gnz - w0 + g`, `g in [w0, gnz) -> g - w0`) rotates tile assignments and satisfies
     *   `src_of_stored[g] != stored_of_src[g]` on EVERY `g in [0, gnz)` whenever `gnz >= 3`!
     * - When `S == 2` and `2 * w0 == gnz` with `gnz >= 4` (`col_cuts = {0, w0, 2*w0}`), odd/even interleave
     *   (`Tile 0 -> 2*g + 1`, `Tile 1 -> 2*(g - w0)`) stays strictly ascending inside each tile while satisfying
     *   `src_of_stored[g] != stored_of_src[g]` on EVERY `g in [0, gnz)`! */
    if (S >= 2) {
        int32_t w0 = L.col_cuts[1];
        int use_interleave = (S == 2 && (w0 << 1) == gnz && gnz >= 4);
        for (int32_t g = 0; g < gnz; g++) {
            int32_t sc = use_interleave
                             ? ((g < w0) ? ((g << 1) + 1) : ((g - w0) << 1))
                             : ((g < w0) ? (gnz - w0 + g) : (g - w0));
            bs->src_of_stored[g] = sc;
            bs->stored_of_src[sc] = g;
        }
        for (int32_t g = gnz; g < G; g++) {
            bs->src_of_stored[g] = g;
            bs->stored_of_src[g] = g;
        }
    } else {
        for (int32_t g = 0; g < G; g++) {
            bs->src_of_stored[g] = g;
            bs->stored_of_src[g] = g;
        }
    }
#else
    cbmc_gen_perm_i32(G, bs->src_of_stored, bs->stored_of_src);
    for (int32_t g = gnz; g < G; g++) {
        SSCM_ASSUME(col_nnz_src[bs->src_of_stored[g]] == 0ULL);
    }
    for (int s = 0; s < S; s++) {
        for (int32_t g = L.col_cuts[s] + 1; g < L.col_cuts[s + 1]; g++) {
            SSCM_ASSUME(bs->src_of_stored[g] > bs->src_of_stored[g - 1]);
        }
    }
#endif
#else
    cbmc_gen_perm_i32(G, bs->src_of_stored, bs->stored_of_src);
    /* Ensure all columns with `col_nnz_src[c] > 0` precede any dead tail if `grid_cols_req` leaves dead tail */
    int32_t active_list[CBMC_MAX_G + 1];
    int32_t dead_list[CBMC_MAX_G + 1];
    int32_t n_act_c = 0, n_dead_c = 0;
    for (int32_t i = 0; i < G; i++) {
        int32_t sc = bs->src_of_stored[i];
        if (col_nnz_src[sc] > 0ULL) active_list[n_act_c++] = sc;
        else dead_list[n_dead_c++] = sc;
    }
    for (int32_t i = 0; i < n_act_c; i++) bs->src_of_stored[i] = active_list[i];
    for (int32_t i = 0; i < n_dead_c; i++) bs->src_of_stored[n_act_c + i] = dead_list[i];

    int S = 0;
    int32_t gnz = G;
    if (has_any_nz && G > 0) {
        /* Optionally trim 1 dead column into `[col_cuts[S]..G)` when `n_dead_c > 0` */
        if (n_dead_c > 0 && n_act_c > 0 && (cbmc_range_u32(0u, 1u) == 1u)) {
            gnz = n_act_c;
        }
        S = grid_cols_req;
        if (S < 1) S = 1;
        if (S > gnz) S = gnz;
    }
#ifdef __CPROVER__
    SSCM_ASSUME(S >= 0 && S <= 3);
#endif

    sscm_layout L = {0};
    L.n_cols = G;
    L.grid_cols = S;
    L.max_value = has_any_nz ? max_val : 0u;
    L.col_nnz_exact = (uint8_t)(col_nnz_exact != 0);
    unsigned eff_th = (th_shift_req == 0u) ? 0u : ((has_any_nz && N > 0) ? th_shift_req : 0u);
    L.tile_height_shift = (uint8_t)eff_th;
    L.sef_guard_pct = sef_guard_pct;
    L.absef_guard_pct = absef_guard_pct;

    L.col_cuts[0] = 0;
    for (int s = 0; s < S; s++) {
        int32_t num = (int32_t)(s + 1) * gnz;
        L.col_cuts[s + 1] = (S == 1) ? gnz : ((S == 2) ? (num >> 1) : ((S == 3) ? ((num * 43) >> 7) : (num / S)));
        if (L.col_cuts[s + 1] <= L.col_cuts[s]) L.col_cuts[s + 1] = L.col_cuts[s + 1] < L.col_cuts[s] + 1 ? L.col_cuts[s] + 1 : L.col_cuts[s + 1];
        cbmc_sort_range_i32(bs->src_of_stored, L.col_cuts[s], L.col_cuts[s + 1]);
    }
    if (S > 0) L.col_cuts[S] = gnz;
    for (int32_t sid = 0; sid < G; sid++) bs->stored_of_src[bs->src_of_stored[sid]] = sid;
#endif

    for (int s = 0; s < S; s++) {
        uint32_t u_s = (uint32_t)(L.col_cuts[s + 1] - L.col_cuts[s]) << eff_th;
        L.wm[s] = (u_s <= 1u) ? 0u : (uint8_t)sscm_bw32(u_s - 1u);
        L.wl[s] = 16u; /* safe upper bound for tiny `u_s <= 24` tiles (`max bits < 1024 < 2^16`) */
    }
    L.src_of_stored = (G > 0) ? bs->src_of_stored : NULL;
    L.stored_of_src = (G > 0) ? bs->stored_of_src : NULL;

    const int64_t *ro_ptr = NULL;
    if (use_row_order && N > 0) {
#if defined(__CPROVER__) && defined(SSCM_VERIFY_FAST_PERM)
        /* Non-involutive cyclic shift `(0 -> 1 -> ... -> N-1 -> 0)` (`row_order != stored_of_row` on every index
         * whenever `N >= 3`; in particular `row_order = {1, 2, 0}` and `stored_of_row = {2, 0, 1}` for `N == 3`). */
        for (int64_t r = 0; r < N; r++) bs->row_order[r] = (r + 1 < N) ? (r + 1) : 0;
#else
        cbmc_gen_perm_i64(N, bs->row_order);
#endif
        L.has_row_order = 1u;
        ro_ptr = bs->row_order;
    }

    int64_t grid_rows = sscm_calc_grid_rows(N, eff_th);
    uint32_t row_len[CBMC_MAX_N + 1] = {0};
    uint32_t gr_nnz[CBMC_MAX_N + 1] = {0};
    uint64_t gr_sum[CBMC_MAX_N + 1] = {0};
    uint8_t *pay = NULL;
    size_t pay_len = 0u;

#if defined(__CPROVER__) && defined(SSCM_VERIFY_ORACLE_TILE_CONTRACT)
    (void)indptr; (void)indices; (void)data; (void)pay;
    g_sscm_vrec_seq = 0u;
    unsigned v_sl = 0u;
    __CPROVER_havoc_object(g_sscm_vrec_ids);
    __CPROVER_havoc_object(g_sscm_vrec_vals);
    bs->framed_data = (uint8_t *)calloc(SSCM_HEADER_BYTES + 64u + SSCM_PAD, 1u);
    const int64_t B_th = (int64_t)1 << eff_th;
    const unsigned sg_eff = sef_guard_pct ? (unsigned)sef_guard_pct : 100u;
    const unsigned ag_eff = absef_guard_pct ? (unsigned)absef_guard_pct : 80u;
    for (int64_t ps = 0; ps < grid_rows; ps++) {
        unsigned ups = (unsigned)ps;
        int64_t ro_base = ps << eff_th;
        int64_t b_cnt = (N - ro_base < B_th) ? (N - ro_base) : B_th;
        uint64_t tmask = 0ULL;
        uint32_t ps_nnz = 0u;
        uint64_t ps_sum = 0ULL;
        for (int s = 0; s < S; s++) {
            int32_t glo = L.col_cuts[s], ghi = L.col_cuts[s + 1];
            uint32_t m_s = 0u, or_m1 = 0u;
            unsigned ts = SSCM_VREC_TSLOT(v_sl, ups, s);
            unsigned ebase = SSCM_VREC_ESLOT(v_sl, ups, s, 0u);
            if (eff_th == 0u) {
                int64_t src_r = ro_ptr ? ro_ptr[ps] : ps;
                for (int32_t st_col = glo; st_col < ghi; st_col++) {
                    uint32_t v = orc->raw[src_r][bs->src_of_stored[st_col]];
                    if (v > 0u) {
                        g_sscm_vrec_ids[ebase + m_s] = (uint32_t)(st_col - glo);
                        g_sscm_vrec_vals[ebase + m_s] = v;
                        or_m1 |= (v - 1u);
                        m_s++;
                        ps_nnz++;
                        ps_sum += v;
                    }
                }
            } else {
                SSCM_ASSERT(ps < 3, "eff_th >= 1 on N <= 6 implies grid_rows <= 3");
                if (ps < 3) {
                    for (int32_t st_col = glo; st_col < ghi; st_col++) {
                        int32_t src_c = bs->src_of_stored[st_col];
                        for (int64_t lr_sub = 0; lr_sub < b_cnt; lr_sub++) {
                            int64_t sr = ro_base + lr_sub;
                            int64_t src_r = ro_ptr ? ro_ptr[sr] : sr;
                            uint32_t v = orc->raw[src_r][src_c];
                            if (v > 0u) {
                                g_sscm_vrec_ids[ebase + m_s] = ((uint32_t)(st_col - glo) << eff_th) | (uint32_t)lr_sub;
                                g_sscm_vrec_vals[ebase + m_s] = v;
                                or_m1 |= (v - 1u);
                                m_s++;
                                ps_nnz++;
                                ps_sum += v;
                            }
                        }
                    }
                }
            }
            g_sscm_vrec_nnz[ts] = m_s;
            if (m_s > 0u) {
                tmask |= (1ULL << s);
                g_sscm_vrec_ones[ts] = (uint8_t)(or_m1 == 0u);
                uint32_t U_phys = (uint32_t)(ghi - glo) << eff_th;
                uint64_t bmb = (uint64_t)U_phys;
                /* Exact loop-free SEF-64 cost over `l in 0..5` (`U_phys <= 32`, `ncp == 0`) */
                if (2ULL * (uint64_t)m_s <= (uint64_t)U_phys) {
                    uint32_t Z = U_phys - m_s;
                    uint64_t c0 = (Z == 0u) ? 0ULL : (uint64_t)(m_s + Z);
                    uint64_t c1 = (uint64_t)m_s + (((Z >> 1) == 0u) ? 0ULL : (uint64_t)(m_s + (Z >> 1)));
                    uint64_t c2 = 2ULL * m_s + (((Z >> 2) == 0u) ? 0ULL : (uint64_t)(m_s + (Z >> 2)));
                    uint64_t c3 = 3ULL * m_s + (((Z >> 3) == 0u) ? 0ULL : (uint64_t)(m_s + (Z >> 3)));
                    uint64_t c4 = 4ULL * m_s + (((Z >> 4) == 0u) ? 0ULL : (uint64_t)(m_s + (Z >> 4)));
                    uint64_t c5 = 5ULL * m_s;
                    uint64_t sb = c0;
                    if (c1 < sb) sb = c1;
                    if (c2 < sb) sb = c2;
                    if (c3 < sb) sb = c3;
                    if (c4 < sb) sb = c4;
                    if (c5 < sb) sb = c5;
                    uint64_t sb100 = (sb << 6) + (sb << 5) + (sb << 2);
                    uint64_t bmb_sg = (sg_eff == 100u)
                                          ? ((bmb << 6) + (bmb << 5) + (bmb << 2))
                                          : ((sg_eff == 50u) ? ((bmb << 5) + (bmb << 4) + (bmb << 1))
                                                             : ((bmb << 7) + (bmb << 4) + (bmb << 2) + (bmb << 1)));
                    g_sscm_vrec_tag[ts] = (sb100 < bmb_sg) ? SSCM_TAG_SEF64 : SSCM_TAG_BITMAP64;
                } else {
                    uint32_t k_ab = U_phys - m_s;
                    uint64_t ab_bits = 0ULL;
                    if (k_ab > 0u) {
                        uint32_t Z = m_s;
                        uint64_t c0 = (uint64_t)(k_ab + Z);
                        uint64_t c1 = (uint64_t)k_ab + (((Z >> 1) == 0u) ? 0ULL : (uint64_t)(k_ab + (Z >> 1)));
                        uint64_t c2 = 2ULL * k_ab + (((Z >> 2) == 0u) ? 0ULL : (uint64_t)(k_ab + (Z >> 2)));
                        uint64_t c3 = 3ULL * k_ab + (((Z >> 3) == 0u) ? 0ULL : (uint64_t)(k_ab + (Z >> 3)));
                        uint64_t c4 = 4ULL * k_ab + (((Z >> 4) == 0u) ? 0ULL : (uint64_t)(k_ab + (Z >> 4)));
                        uint64_t c5 = 5ULL * k_ab;
                        ab_bits = c0;
                        if (c1 < ab_bits) ab_bits = c1;
                        if (c2 < ab_bits) ab_bits = c2;
                        if (c3 < ab_bits) ab_bits = c3;
                        if (c4 < ab_bits) ab_bits = c4;
                        if (c5 < ab_bits) ab_bits = c5;
                    }
                    uint64_t ab100 = (ab_bits << 6) + (ab_bits << 5) + (ab_bits << 2);
                    uint64_t bmb_ag = (ag_eff == 80u)
                                          ? ((bmb << 6) + (bmb << 4))
                                          : ((ag_eff == 100u)
                                                 ? ((bmb << 6) + (bmb << 5) + (bmb << 2))
                                                 : ((ag_eff == 50u) ? ((bmb << 5) + (bmb << 4) + (bmb << 1))
                                                                    : ((bmb << 7) + (bmb << 4) + (bmb << 2) + (bmb << 1))));
                    g_sscm_vrec_tag[ts] = (ab100 <= bmb_ag) ? SSCM_TAG_ABSEF64 : SSCM_TAG_BITMAP64;
                }
            }
        }
        g_sscm_vrec_mask[ups & 7u] = tmask;
        gr_nnz[ps] = ps_nnz;
        gr_sum[ps] = ps_sum;
        if (tmask != 0ULL) {
            bs->framed_data[SSCM_HEADER_BYTES + pay_len] = (uint8_t)(tmask ^ (ps_nnz << 2) ^ (ps_sum << 4));
            row_len[ps] = 8u;
            pay_len += 8u;
        }
    }
    bs->framed_data_len = SSCM_HEADER_BYTES + pay_len;
#else
    int rc = sscm_encode_csr_payload(
        &L, N, nnz, indptr, 0, indices, 0, data, SSCM_IN_U32,
        ro_ptr, 1, &pay, &pay_len, row_len, gr_nnz, gr_sum, NULL
    );
#if defined(__CPROVER__) && defined(SSCM_SKIP_ORACLE_DEEP_VALIDATE)
#ifndef SSCM_CBMC_COVER_PASS
    __CPROVER_assert(rc == SSCM_OK, "Phase-7 oracle CSR payload encode succeeds");
#endif
    __CPROVER_assume(rc == SSCM_OK);
#endif
    if (rc != SSCM_OK) {
        free(pay);
        return rc;
    }
#endif

    uint64_t col_nnz_st[CBMC_MAX_G + 1] = {0};
    for (int32_t sid = 0; sid < G; sid++) col_nnz_st[sid] = col_nnz_src[bs->src_of_stored[sid]];

#if defined(__CPROVER__) && (defined(SSCM_SKIP_ORACLE_DEEP_VALIDATE) || defined(SSCM_VERIFY_ORACLE_TILE_CONTRACT))
    /* Compositional O(1) store population for Phase-7 in-memory compute proofs (`Suites 9 & 10`),
     * where `SSCMDAT`/`SSCMAUX` framing, `xxHash64`, `LFOR-64`, `PFOR-64`, `SOS`, and validator
     * soundness are already proved end-to-end in Phase-3 `Suites 5 & 8`. Constructs valid in-memory
     * `LFOR-64` (`b=16, step=0`), `PFOR-64` (`U24, b_base=16`), and `SOS` (`RAW_I32`) sections. */
#ifndef SSCM_VERIFY_ORACLE_TILE_CONTRACT
#ifndef SSCM_CBMC_COVER_PASS
    __CPROVER_assert(pay_len <= 256u, "Phase-7 small-store pay_len <= 256");
#endif
    __CPROVER_assume(pay_len <= 256u);
    bs->framed_data_len = SSCM_HEADER_BYTES + pay_len;
    bs->framed_data = (uint8_t *)calloc(SSCM_HEADER_BYTES + 256u + SSCM_PAD, 1u);
    if (pay_len > 0u) memcpy(bs->framed_data + SSCM_HEADER_BYTES, pay, pay_len);
    free(pay);
#endif

    /* Read-only constant headers (`B_blk=0, b=16, step=0` for LFOR-64; `bit_off=0, b_base=16, has_exc=0, mn=0`
     * for PFOR-64 U24) stored in disjoint `static const` objects so CBMC constant-folds `step=0, b=16, has_exc=0`
     * at every `sscm_rbo_pair` and `sscm_pfor64_get` callsite with zero 64-bit `bvmul`s! */
    static const uint8_t k_cbmc_lfor_b16_hdr[16] = {
        0u, 0u, 0u, 0u, 0u, 0u, 0u, 0u,
        0u, 0u, 0u, 0u, 0u, 0x20u, 0u, 0u
    };
    static const uint8_t k_cbmc_pfor_b16_hdr[16] = {
        0u, 0u, 0u, 0u, 0x20u, 0u, 0u, 0u,
        0u, 0u, 0u, 0u, 0u, 0u, 0u, 0u
    };
#ifdef SSCM_VERIFY_ORACLE_TILE_CONTRACT
    (void)v_sl;
#endif
    bs->framed_aux = NULL;
    bs->framed_aux_len = 0u;

    uint64_t pref = 0ULL;
    store_u16_le(bs->sec_rbo_bits + 0u, 0u);
    for (int64_t gr = 0; gr < grid_rows; gr++) {
        pref += (uint64_t)row_len[gr];
        __CPROVER_assert(pref <= 65535ULL, "Phase-7 small-store payload <= 65535B");
        store_u16_le(bs->sec_rbo_bits + (size_t)(gr + 1) * 2u, (uint16_t)pref);
    }

    uint32_t max_gr_nnz = 0u;
    for (int64_t gr = 0; gr < grid_rows; gr++) {
        if (gr_nnz[gr] > max_gr_nnz) max_gr_nnz = gr_nnz[gr];
        uint64_t exc = gr_sum[gr] - (uint64_t)gr_nnz[gr];
        __CPROVER_assert(gr_nnz[gr] <= 65535u && exc <= 65535ULL, "Phase-7 gr stats fit in U24 b=16");
        store_u16_le(bs->sec_gr_nnz_bits + (size_t)gr * 2u, (uint16_t)gr_nnz[gr]);
        store_u16_le(bs->sec_gr_exc_bits + (size_t)gr * 2u, (uint16_t)exc);
    }
    for (int32_t sid = 0; sid < G; sid++) {
        store_u16_le(bs->sec_col_nnz_bits + (size_t)sid * 2u, (uint16_t)col_nnz_st[sid]);
    }
    if (ro_ptr && N > 0) {
        for (int64_t sr = 0; sr < N; sr++) {
            store_u16_le(bs->sec_rord_bits + (size_t)sr * 2u, (uint16_t)ro_ptr[sr]);
            bs->sec_stored_of_row[ro_ptr[sr]] = (uint32_t)sr;
        }
    }

    store_u64_le(bs->sec_sos_raw + 0u, (uint64_t)(uint32_t)G);
    bs->sec_sos_raw[8u] = SSCM_SOS_RAW_I32;
    for (int32_t sid = 0; sid < G; sid++) {
        store_u32_le(bs->sec_sos_raw + 16u + (size_t)sid * 4u, (uint32_t)bs->src_of_stored[sid]);
    }

    uint32_t max_u = 0u;
    for (int s = 0; s < S; s++) {
        uint32_t u = (uint32_t)(L.col_cuts[s + 1] - L.col_cuts[s]) << eff_th;
        if (u > max_u) max_u = u;
    }

    sscm_store *St = &bs->St;
    St->L = L;
    St->L.src_of_stored = (G > 0) ? bs->src_of_stored : NULL;
    St->L.stored_of_src = NULL;
    St->n_rows = N;
    St->grid_rows = grid_rows;
    St->n_cols = G;
    St->total_nnz = (uint64_t)nnz;
    St->payload_bytes = (uint64_t)pay_len;
    St->ng = (grid_rows > 0) ? 1 : 0;
    St->max_tile_cap = max_u;
    St->max_grid_row_nnz = max_gr_nnz;
    St->data = bs->framed_data + SSCM_HEADER_BYTES;
    St->aux = bs->sec_sos_raw;

    St->rbo.hdr = (grid_rows > 0) ? k_cbmc_lfor_b16_hdr : NULL;
    St->rbo.bits = (grid_rows > 0) ? bs->sec_rbo_bits : NULL;
    St->rbo.n_rows = (uint64_t)grid_rows;
    St->rbo.total_bytes = (uint64_t)pay_len;
    St->rbo.bit_limit = 256ULL;

    St->gr_nnz_pfor.hdr = (grid_rows > 0) ? k_cbmc_pfor_b16_hdr : NULL;
    St->gr_nnz_pfor.bits = (grid_rows > 0) ? bs->sec_gr_nnz_bits : NULL;
    St->gr_nnz_pfor.n_total = (uint64_t)grid_rows;
    St->gr_nnz_pfor.n_stored = (uint64_t)grid_rows;
    St->gr_nnz_pfor.bit_limit = 192ULL;
    St->gr_nnz_pfor.mode = SSCM_PFOR_U24;

    St->gr_exc_pfor.hdr = (grid_rows > 0) ? k_cbmc_pfor_b16_hdr : NULL;
    St->gr_exc_pfor.bits = (grid_rows > 0) ? bs->sec_gr_exc_bits : NULL;
    St->gr_exc_pfor.n_total = (uint64_t)grid_rows;
    St->gr_exc_pfor.n_stored = (uint64_t)grid_rows;
    St->gr_exc_pfor.bit_limit = 192ULL;
    St->gr_exc_pfor.mode = SSCM_PFOR_U24;

    St->col_nnz_pfor.hdr = (G > 0) ? k_cbmc_pfor_b16_hdr : NULL;
    St->col_nnz_pfor.bits = (G > 0) ? bs->sec_col_nnz_bits : NULL;
    St->col_nnz_pfor.n_total = (uint64_t)(uint32_t)G;
    St->col_nnz_pfor.n_stored = (uint64_t)(uint32_t)G;
    St->col_nnz_pfor.bit_limit = 192ULL;
    St->col_nnz_pfor.mode = SSCM_PFOR_U24;

    St->sos_sec.base = (G > 0) ? bs->sec_sos_raw : NULL;
    St->sos_sec.n_cols = G;
    St->sos_sec.mode = SSCM_SOS_RAW_I32;

    if (ro_ptr && N > 0) {
        St->rord_pfor.hdr = k_cbmc_pfor_b16_hdr;
        St->rord_pfor.bits = bs->sec_rord_bits;
        St->rord_pfor.n_total = (uint64_t)N;
        St->rord_pfor.n_stored = (uint64_t)N;
        St->rord_pfor.bit_limit = 192ULL;
        St->rord_pfor.mode = SSCM_PFOR_U24;
        St->stored_of_row_u32 = bs->sec_stored_of_row;
    } else {
        St->stored_of_row_u32 = NULL;
    }
    St->stored_of_row_i64 = NULL;
    return SSCM_OK;
#else
    const uint8_t *chunks[1] = {pay};
    size_t clens[1] = {pay_len};
    rc = sscm_frame_data_chunks(
        &L, (uint64_t)N, (uint64_t)nnz,
        pay_len > 0u ? chunks : NULL, pay_len > 0u ? clens : NULL, pay_len > 0u ? 1u : 0u,
        &bs->framed_data, &bs->framed_data_len
    );
    free(pay);
    if (rc != SSCM_OK) return rc;
    (void)grid_rows;

    const uint8_t *prov_ptr = (const uint8_t *)"{\"src\":\"cbmc\"}";
    const size_t prov_sz = 14u;
    rc = sscm_build_aux(
        &L, N, (uint64_t)nnz, row_len, gr_nnz, gr_sum, col_nnz_st,
        ro_ptr, prov_ptr, prov_sz,
        &bs->framed_aux, &bs->framed_aux_len
    );
    if (rc != SSCM_OK) {
        cbmc_built_store_free(bs);
        return rc;
    }

#ifdef __CPROVER__
#ifdef SSCM_SKIP_BUILD_XXH
    const int build_vxxh = 0;
#else
    const int build_vxxh = 1;
#endif
#else
    const int build_vxxh = 1;
#endif
    rc = sscm_open_and_validate_store(
        bs->framed_data, bs->framed_data_len + SSCM_PAD,
        bs->framed_aux, bs->framed_aux_len + SSCM_PAD,
        build_vxxh, &bs->St, &bs->ow
    );
    if (rc != SSCM_OK) {
        cbmc_built_store_free(bs);
        return rc;
    }
    int64_t bad_row = -1;
    rc = sscm_validate_grid_rows(&bs->St, 1, &bad_row);
    if (rc != SSCM_OK) {
        cbmc_built_store_free(bs);
        return rc;
    }
    return SSCM_OK;
#endif
}

#endif /* SSCM_ENCODE_C && SSCM_VALIDATE_C */

#if defined(SSCM_OPS_IMPL_H)

typedef struct {
    sscm_view V;
    int64_t st_rows_buf[CBMC_MAX_N + 1];
    int32_t col_of_stored_buf[CBMC_MAX_G + 1];
    int64_t dup_ptr_buf[CBMC_MAX_G + 2];
    int32_t dup_out_buf[CBMC_MAX_G + 2];
    double c_post_st_buf[CBMC_MAX_G + 1];
    double colmul_st_buf[CBMC_MAX_G + 1];
    const double *op_vecs_ptrs[4];
} cbmc_built_view;

/* Populate a valid `sscm_view` matching `CoreStore_get_or_build_col_map` & `CoreView_new` invariants. */
static inline void cbmc_init_view(
    const sscm_store *St,
    const int32_t *src_of_stored_known,
    const int64_t *rin, int64_t n_out_rows,
    const int64_t *cin, int64_t n_out_cols,
    uint8_t vt,
    int32_t nops, const int32_t *op_codes, const double *op_args, const double *op_args2,
    const double *const *logical_op_vecs, /* logical row order [n_out_rows] or logical col order [n_out_cols] */
    const double *r_post,
    const double *c_post,
    cbmc_built_view *bv
) {
    *bv = (cbmc_built_view){0};
    sscm_view *V = &bv->V;
    const int64_t N = St->n_rows;
    const int32_t G = St->L.n_cols;
    const int S = St->L.grid_cols;

    V->n_out_rows = n_out_rows;
    V->n_out_cols = n_out_cols;
    V->vt = vt;

    /* Row selection */
    int full_rows = (rin == NULL);
    if (rin != NULL && n_out_rows == N) {
        full_rows = 1;
        for (int64_t r = 0; r < N; r++) {
            if (rin[r] != r) { full_rows = 0; break; }
        }
    }
    if (full_rows) {
        V->st_rows = NULL;
        V->is_full_rows = 1u;
    } else {
        for (int64_t ro = 0; ro < n_out_rows; ro++) {
            bv->st_rows_buf[ro] = sscm_stored_of_row_at(St, rin[ro]);
        }
        V->st_rows = bv->st_rows_buf;
        V->is_full_rows = 0u;
    }

    /* Column selection */
    int full_cols = (cin == NULL);
    int monotone = 1;
    if (cin != NULL) {
        full_cols = (n_out_cols == (int64_t)G);
        int64_t prev = -1;
        for (int64_t co = 0; co < n_out_cols; co++) {
            if (cin[co] != co) full_cols = 0;
            if (cin[co] <= prev) monotone = 0;
            prev = cin[co];
        }
    }
    if (full_cols) {
        V->col_of_stored = NULL;
        V->is_full_cols = 1u;
        V->is_monotone_cols = 1u;
        V->has_dup_cols = 0u;
        V->want_mask = (S == 64) ? ~0ULL : ((S > 0) ? ((1ULL << S) - 1ULL) : 0ULL);
        for (int s = 0; s < S; s++) V->tile_col_all[s] = 1u;
    } else {
        for (int32_t sid = 0; sid < G; sid++) bv->col_of_stored_buf[sid] = -1;
        int32_t counts[CBMC_MAX_G + 1] = {0};
        int32_t stored_of_src_loc[CBMC_MAX_G + 1] = {0};
        for (int32_t sid = 0; sid < G; sid++) {
            stored_of_src_loc[src_of_stored_known[sid]] = sid;
        }
        int has_dup = 0;
        for (int64_t co = 0; co < n_out_cols; co++) {
            int32_t sid = stored_of_src_loc[cin[co]];
            if (counts[sid] == 0) bv->col_of_stored_buf[sid] = (int32_t)co;
            else has_dup = 1;
            counts[sid]++;
        }
        V->col_of_stored = bv->col_of_stored_buf;
        V->is_full_cols = 0u;
        V->has_dup_cols = (uint8_t)has_dup;
        V->is_monotone_cols = (uint8_t)(has_dup ? 0 : monotone);
        if (has_dup) {
            bv->dup_ptr_buf[0] = 0;
            for (int32_t sid = 0; sid < G; sid++) {
                bv->dup_ptr_buf[sid + 1] = bv->dup_ptr_buf[sid] + counts[sid];
            }
            int64_t cur[CBMC_MAX_G + 1];
            for (int32_t sid = 0; sid < G; sid++) cur[sid] = bv->dup_ptr_buf[sid];
            for (int64_t co = 0; co < n_out_cols; co++) {
                int32_t sid = stored_of_src_loc[cin[co]];
                bv->dup_out_buf[cur[sid]++] = (int32_t)co;
            }
            V->col_dup_ptr = bv->dup_ptr_buf;
            V->col_dup_out = bv->dup_out_buf;
        }
        uint64_t wmask = 0ULL;
        for (int s = 0; s < S; s++) {
            int32_t glo = St->L.col_cuts[s], ghi = St->L.col_cuts[s + 1];
            int any = 0, all = !has_dup;
            for (int32_t sid = glo; sid < ghi; sid++) {
                if (bv->col_of_stored_buf[sid] >= 0) any = 1;
                else all = 0;
            }
            if (any) wmask |= (1ULL << s);
            V->tile_col_all[s] = (uint8_t)(any && all);
        }
        V->want_mask = wmask;
    }

    V->nops = nops;
    V->op_codes = op_codes;
    V->op_args = op_args;
    V->op_args2 = op_args2;
    if (nops > 0 && logical_op_vecs) {
        for (int32_t i = 0; i < nops; i++) {
            if (op_codes[i] == SSCM_OP_COLMUL && logical_op_vecs[i] && !V->has_dup_cols) {
                for (int32_t sid = 0; sid < G; sid++) {
                    int32_t co = V->col_of_stored ? V->col_of_stored[sid] : src_of_stored_known[sid];
                    bv->colmul_st_buf[sid] = (co >= 0) ? logical_op_vecs[i][co] : 0.0;
                }
                bv->op_vecs_ptrs[i] = bv->colmul_st_buf;
            } else {
                bv->op_vecs_ptrs[i] = logical_op_vecs[i];
            }
        }
        V->op_vecs = bv->op_vecs_ptrs;
    }

    V->r_post = r_post;
    V->c_post = c_post;
    if (c_post && !V->has_dup_cols) {
        for (int32_t sid = 0; sid < G; sid++) {
            int32_t co = V->col_of_stored ? V->col_of_stored[sid] : src_of_stored_known[sid];
            bv->c_post_st_buf[sid] = (co >= 0) ? c_post[co] : 0.0;
        }
        V->c_post_st = bv->c_post_st_buf;
    }

    sscm_init_view_eval(V);
}

/* Independent loop-explicit uncompressed view evaluator over `cbmc_dense_oracle`. */
static inline void cbmc_oracle_eval_view(
    const cbmc_dense_oracle *orc,
    const int64_t *rin, int64_t n_out_rows,
    const int64_t *cin, int64_t n_out_cols,
    const sscm_view *V,
    const double *const *logical_op_vecs,
    double out_val[CBMC_MAX_N][CBMC_MAX_G],
    uint8_t out_struct_nz[CBMC_MAX_N][CBMC_MAX_G]
) {
    for (int64_t ro = 0; ro < n_out_rows; ro++) {
        int64_t lr = rin ? rin[ro] : ro;
        for (int64_t co = 0; co < n_out_cols; co++) {
            int64_t sc = cin ? cin[co] : co;
            uint32_t x = orc->raw[lr][sc];
            if (x == 0u) {
                out_struct_nz[ro][co] = 0u;
                out_val[ro][co] = 0.0;
                continue;
            }
            out_struct_nz[ro][co] = 1u;
            double v = (double)x;
            for (int32_t i = 0; i < V->nops; i++) {
                int32_t code = V->op_codes[i];
                double a = V->op_args ? V->op_args[i] : 0.0;
                switch (code) {
                case SSCM_OP_ROWMUL: v *= logical_op_vecs[i][ro]; break;
                case SSCM_OP_COLMUL: v *= logical_op_vecs[i][co]; break;
                case SSCM_OP_MUL:    v *= a; break;
                case SSCM_OP_LOG1P:
                    v = vmath_scalar_log1p_f64(v);
                    if (a == 2.0) v *= SSCM_INV_LN2;
                    else if (a == 10.0) v *= SSCM_INV_LN10;
                    break;
                case SSCM_OP_EXPM1:
                    if (a == 2.0) v *= SSCM_LN2;
                    else if (a == 10.0) v *= SSCM_LN10;
                    v = vmath_scalar_expm1_f64(v);
                    break;
                case SSCM_OP_SQRT:   v = sqrt(v); break;
                case SSCM_OP_ASINH:  v = vmath_scalar_asinh_f64(v); break;
                case SSCM_OP_POW:    v = vmath_scalar_pow_f64(v, a); break;
                case SSCM_OP_CLIP: {
                    double hi = V->op_args2[i];
                    if (v < a) v = a;
                    if (v > hi) v = hi;
                    break;
                }
                case SSCM_OP_GT: {
                    double thr = (logical_op_vecs && logical_op_vecs[i]) ? logical_op_vecs[i][ro] : a;
                    v = (v > thr) ? 1.0 : 0.0;
                    break;
                }
                case SSCM_OP_ABS:   v = fabs(v); break;
                case SSCM_OP_SIGN:  v = (v > 0.0) ? 1.0 : ((v < 0.0) ? -1.0 : 0.0); break;
                case SSCM_OP_FLOOR: v = floor(v); break;
                case SSCM_OP_CEIL:  v = ceil(v); break;
                case SSCM_OP_RINT:  v = rint(v); break;
                case SSCM_OP_TRUNC: v = trunc(v); break;
                case SSCM_OP_BOOL:  v = (v != 0.0) ? 1.0 : 0.0; break;
                case SSCM_OP_INT_CAST: {
                    int tc64 = (i + 1 == V->nops && !V->r_post && !V->c_post && V->vt == SSCM_VT_INT);
                    v = sscm_int_cast_f64(v, (int)a, tc64);
                    break;
                }
                default: break;
                }
            }
            if (V->r_post) v *= V->r_post[ro];
            if (V->c_post) v *= V->c_post[co];
            out_val[ro][co] = sscm_finish_vt(V, v);
        }
    }
}

#endif /* SSCM_OPS_IMPL_H */

#ifndef __CPROVER__
enum { CBMC_COVER_BASE = __COUNTER__ + 1 };
#endif

#endif /* SSCM_CBMC_COMMON_H */
