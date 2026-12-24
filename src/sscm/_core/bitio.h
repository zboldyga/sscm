/* bitio.h: UB-free little-endian LSB-first bit-stream reader, growable writer, BMI2/portable
   bit-extract helpers, and Elias-Fano parameter calculations. */
#ifndef SSCM_BITIO_H
#define SSCM_BITIO_H

#include <stdlib.h>
#include <string.h>
#include "port.h"

static inline int sscm_bw32(uint32_t x) { return x ? 32 - clz32(x) : 0; }
static inline int sscm_bw64(uint64_t x) { return x ? 64 - clz64(x) : 0; }
static inline uint64_t sscm_lowmask(unsigned n) { return n >= 64u ? ~0ULL : ((1ULL << n) - 1ULL); }

/* Exact modulo-2^64 multiplication of `uint64_t` by an 8-bit (`<= 255`) or 16-bit (`<= 65535`) factor.
   Under `__CPROVER__`, expands to shift-and-add so SMT bit-blasting avoids 64x64 multiplier circuits
   on bounded bit-width / percentage calculations while preserving 100% bit-exact semantics. */
#if defined(__CPROVER__) && defined(SSCM_VERIFY_ABSTRACT_MUL)
/* Sound over-approximating monotone/congruent product abstraction for `WIDTHS_PART=2` (31-bit `compute_widths`
 * `pos_max` dominance over `sg, ag in 1..10000`), backed by the machine-checked Horner bilinearity &
 * monotonicity theorem `cbmc_prove_mul_u16_theorems` proved on the real shift-add circuits in `WIDTHS_PART=1`. */
uint64_t nondet_u64(void);
static unsigned g_sscm_abs_mul_n = 0u;
static uint64_t g_sscm_abs_mul_x[24];
static unsigned g_sscm_abs_mul_g[24];
static uint64_t g_sscm_abs_mul_r[24];

static inline uint64_t sscm_cbmc_abstract_mul_u16(uint64_t x, unsigned g) {
#ifndef SSCM_CBMC_COVER_PASS
    __CPROVER_assert(x <= (1ULL << 46) && g <= 65535u, "abstract_mul_u16 domain in [0, 2^46] x [0, 65535]");
    __CPROVER_assert(g_sscm_abs_mul_n < 24u, "abstract_mul_u16 call count < 24");
#endif
    uint64_t r;
    if (x == 0ULL || g == 0u) {
        r = 0ULL;
    } else if (g == 1u) {
        r = x;
    } else if (g == 2u) {
        r = x << 1;
    } else if (g == 100u) {
        r = (x << 6) + (x << 5) + (x << 2);
    } else {
        r = nondet_u64();
        uint64_t r_ub = (g <= 32u)    ? (x << 5) :
                        (g <= 256u)   ? (x << 8) :
                        (g <= 16384u) ? (x << 14) : (x << 16);
        __CPROVER_assume(r >= x && r <= r_ub);
        if (g >= 2u) __CPROVER_assume(r >= (x << 1));
        if (g >= 100u) __CPROVER_assume(r >= (x << 6) + (x << 5) + (x << 2));
        if (g <= 100u) __CPROVER_assume(r <= (x << 6) + (x << 5) + (x << 2));
    }
    unsigned idx = g_sscm_abs_mul_n;
    for (unsigned i = 0u; i < 24u; i++) {
        if (i < idx) {
            uint64_t xi = g_sscm_abs_mul_x[i];
            unsigned gi = g_sscm_abs_mul_g[i];
            uint64_t ri = g_sscm_abs_mul_r[i];
            if (xi <= x && gi <= g) __CPROVER_assume(ri <= r);
            if (x <= xi && g <= gi) __CPROVER_assume(r <= ri);
        }
    }
    g_sscm_abs_mul_x[idx] = x;
    g_sscm_abs_mul_g[idx] = g;
    g_sscm_abs_mul_r[idx] = r;
    g_sscm_abs_mul_n = idx + 1u;
    return r;
}
#endif

static inline uint64_t sscm_mul_u64_by_u8(uint64_t x, unsigned b) {
#ifdef __CPROVER__
#ifndef SSCM_CBMC_COVER_PASS
    __CPROVER_assert(b <= 255u, "sscm_mul_u64_by_u8: factor <= 255");
#endif
#ifdef SSCM_VERIFY_ABSTRACT_MUL
    return sscm_cbmc_abstract_mul_u16(x, b);
#else
    uint64_t r = (b & 128u) ? x : 0ULL;
    r = (r << 1) + ((b &  64u) ? x : 0ULL);
    r = (r << 1) + ((b &  32u) ? x : 0ULL);
    r = (r << 1) + ((b &  16u) ? x : 0ULL);
    r = (r << 1) + ((b &   8u) ? x : 0ULL);
    r = (r << 1) + ((b &   4u) ? x : 0ULL);
    r = (r << 1) + ((b &   2u) ? x : 0ULL);
    r = (r << 1) + ((b &   1u) ? x : 0ULL);
    return r;
#endif
#else
    return x * (uint64_t)b;
#endif
}

static inline uint64_t sscm_mul_u64_by_u16(uint64_t x, unsigned g) {
#ifdef __CPROVER__
#ifndef SSCM_CBMC_COVER_PASS
    __CPROVER_assert(g <= 65535u, "sscm_mul_u64_by_u16: factor <= 65535");
#endif
#ifdef SSCM_VERIFY_ABSTRACT_MUL
    return sscm_cbmc_abstract_mul_u16(x, g);
#else
    uint64_t r = sscm_mul_u64_by_u8(x, (g >> 8) & 255u);
    r = (r << 1) + ((g & 128u) ? x : 0ULL);
    r = (r << 1) + ((g &  64u) ? x : 0ULL);
    r = (r << 1) + ((g &  32u) ? x : 0ULL);
    r = (r << 1) + ((g &  16u) ? x : 0ULL);
    r = (r << 1) + ((g &   8u) ? x : 0ULL);
    r = (r << 1) + ((g &   4u) ? x : 0ULL);
    r = (r << 1) + ((g &   2u) ? x : 0ULL);
    r = (r << 1) + ((g &   1u) ? x : 0ULL);
    return r;
#endif
#else
    return x * (uint64_t)g;
#endif
}

/* Read `n` (`0 <= n <= 64`) bits at bit offset `pos` from `buf` (padded by >= SSCM_PAD=64 bytes).
   Guards `sh > 0` before `hi << (64 - sh)` so `64 - sh` is strictly in `[1, 63]` (zero C11 shift UB). */
SSCM_INLINE uint64_t sscm_get_bits(const uint8_t *buf, size_t pos, unsigned n) {
    if (n == 0u) return 0ULL;
    const uint8_t *b = buf + (pos >> 3);
    unsigned sh = (unsigned)(pos & 7u);
    uint64_t lo = load_u64_le(b);
    uint64_t v = lo >> sh;
#ifdef SSCM_CANARY_BUG_1
    if (sh + n >= 64u) {
#else
    if (sh > 0u && sh + n > 64u) {
#endif
        uint64_t hi = load_u64_le(b + 8);
        v |= hi << (64u - sh);
    }
    return v & sscm_lowmask(n);
}

/* Growable zero-initialized LSB-first bitstream writer */
typedef struct {
    uint8_t *buf;
    size_t cap; /* allocated bytes */
    size_t pos; /* written bits */
    int err;
} sscm_bw_t;

#ifndef SSCM_BW_INIT_CAP
#define SSCM_BW_INIT_CAP 4096u
#endif

static inline void sscm_bw_reserve(sscm_bw_t *w, size_t extra_bits) {
#if defined(__CPROVER__) && defined(SSCM_VERIFY_BW_NO_REALLOC)
#ifndef SSCM_CBMC_COVER_PASS
    __CPROVER_assert(!w->err, "sscm_bw_reserve: writer has zero sticky error under pre-allocated capacity");
    __CPROVER_assert(extra_bits <= (~(size_t)0) - w->pos - 256u, "sscm_bw_reserve: bit count does not overflow size_t");
#endif
    size_t need_cbmc = ((w->pos + extra_bits) >> 3) + 32u;
    if (w->buf != NULL) {
#ifndef SSCM_CBMC_COVER_PASS
        __CPROVER_assert(need_cbmc <= w->cap, "sscm_bw_reserve: pre-allocated capacity is strictly sufficient");
#else
        (void)need_cbmc;
#endif
        return;
    }
    size_t nc0 = (size_t)SSCM_BW_INIT_CAP;
#ifndef SSCM_CBMC_COVER_PASS
    __CPROVER_assert(need_cbmc <= nc0, "sscm_bw_reserve: initial capacity is strictly sufficient");
#else
    (void)need_cbmc;
#endif
    w->buf = (uint8_t *)calloc(1u, nc0);
    w->cap = nc0;
    return;
#endif
    if (w->err) return;
    if (extra_bits > (~(size_t)0) - w->pos - 256u) {
        w->err = 1;
        return;
    }
    size_t need = ((w->pos + extra_bits) >> 3) + 32u;
    if (need <= w->cap) return;
    size_t nc = w->cap ? w->cap : (size_t)SSCM_BW_INIT_CAP;
    while (nc < need) {
        if (nc > (~(size_t)0) / 2u) {
            nc = need;
            break;
        }
        nc *= 2u;
    }
    uint8_t *nb = (uint8_t *)realloc(w->buf, nc);
    if (!nb) {
        w->err = 1;
        return;
    }
    memset(nb + w->cap, 0, nc - w->cap);
    w->buf = nb;
    w->cap = nc;
}

SSCM_INLINE void sscm_put_bits(sscm_bw_t *w, uint64_t v, unsigned n) {
#if defined(__CPROVER__) && defined(SSCM_VERIFY_BW_NO_REALLOC)
    if (w->buf == NULL) sscm_bw_reserve(w, 0u);
#endif
    if (n == 0u) return;
    sscm_bw_reserve(w, n);
    if (w->err) return;
    v &= sscm_lowmask(n);
    uint8_t *b = w->buf + (w->pos >> 3);
    unsigned sh = (unsigned)(w->pos & 7u);
    uint64_t lo = load_u64_le(b);
    lo |= v << sh;
    store_u64_le(b, lo);
    if (sh > 0u && sh + n > 64u) {
        uint64_t hi = load_u64_le(b + 8);
        hi |= v >> (64u - sh);
        store_u64_le(b + 8, hi);
    }
    w->pos += n;
}

static inline void sscm_put_zeros(sscm_bw_t *w, uint64_t n) {
    if (n == 0ULL) return;
    sscm_bw_reserve(w, (size_t)n);
    if (w->err) return;
    /* Buffer tail is already zeroed by `sscm_bw_reserve` (or caller reset), so advancing `pos` suffices! */
    w->pos += (size_t)n;
}

/* Deterministic Strict Elias-Fano (`SEF-64`) low-bit width `l in 0..bw32(U - k)` (`0` header bits),
   minimizing `k * l + (((Z >> l) == 0) ? 0 : (k + (Z >> l)))` for `Z = U - k` (lowest `l` on ties).
   By discrete convexity of `k * (l + 1) + (Z >> l)` on `0 .. bw32(Z) - 1`, the lowest-`l` minimizer is
   guaranteed to lie in `max(0, d - 1) .. min(max_l - 1, max(0, d + 1))` (`d = max_l - bw32(k)`) or `max_l`. */
static inline int sscm_sef_l(uint32_t k, uint32_t U) {
    if (k == 0u || k >= U) return 0;
    uint32_t Z = U - k;
    int max_l = sscm_bw32(Z);
    int d = max_l - sscm_bw32(k);
    int lo = (d > 1) ? (d - 1) : 0;
    int hi = (d + 1 > 0) ? (d + 1) : 0;
    if (hi >= max_l) hi = max_l - 1;
    int best_l = lo;
    uint64_t best_cost = ~0ULL;
    for (int l = lo; l <= hi; l++) {
        uint64_t cost = sscm_mul_u64_by_u8((uint64_t)k, (unsigned)(l + 1)) + ((uint64_t)Z >> l);
#ifdef SSCM_CANARY_BUG_10
        if (cost <= best_cost) {
#else
        if (cost < best_cost) {
#endif
            best_cost = cost;
            best_l = l;
        }
    }
#ifdef SSCM_CANARY_BUG_10
    if (sscm_mul_u64_by_u8((uint64_t)k, (unsigned)max_l) <= best_cost) best_l = max_l;
#else
    if (sscm_mul_u64_by_u8((uint64_t)k, (unsigned)max_l) < best_cost) best_l = max_l;
#endif
    return best_l;
}

static inline uint64_t sscm_sef_bits(uint32_t k, uint32_t U) {
    if (k == 0u || k >= U) return 0ULL;
    uint32_t Z = U - k;
    int l = sscm_sef_l(k, U);
    uint32_t max_hq = (uint32_t)((uint64_t)Z >> l);
    if (max_hq == 0u) return sscm_mul_u64_by_u8((uint64_t)k, (unsigned)l);
    uint32_t ncp = (k - 1u) >> 6;
    unsigned pcw = (k > 64u) ? (unsigned)sscm_bw32(max_hq) : 0u;
    return sscm_mul_u64_by_u8((uint64_t)k, (unsigned)l) +
           sscm_mul_u64_by_u8((uint64_t)ncp, pcw) +
           (uint64_t)k + (uint64_t)max_hq;
}

static inline void sscm_put_sef64(sscm_bw_t *w, const uint32_t *seq, uint32_t k, uint32_t U) {
    if (k == 0u || k >= U) return;
    uint32_t Z = U - k;
    int l = sscm_sef_l(k, U);
    uint32_t max_hq = (uint32_t)((uint64_t)Z >> l);
    if (l > 0) {
        uint32_t lmask = (uint32_t)sscm_lowmask((unsigned)l);
        for (uint32_t i = 0; i < k; i++) {
            sscm_put_bits(w, (uint64_t)((seq[i] - i) & lmask), (unsigned)l);
        }
    }
    if (max_hq == 0u) return;
    uint32_t ncp = (k - 1u) >> 6;
    unsigned pcw = (k > 64u) ? (unsigned)sscm_bw32(max_hq) : 0u;
    if (k > 64u && pcw > 0u) {
        for (uint32_t c = 0; c < ncp; c++) {
            uint32_t idx = 64u * (c + 1u);
            sscm_put_bits(w, (uint64_t)((seq[idx] - idx) >> l), pcw);
        }
    }
    uint64_t hlen = (uint64_t)k + (uint64_t)max_hq;
    uint64_t cur = 0ULL;
    for (uint32_t i = 0; i < k; i++) {
        uint64_t target = (uint64_t)((seq[i] - i) >> l) + (uint64_t)i;
        sscm_put_zeros(w, target - cur);
        sscm_put_bits(w, 1ULL, 1u);
        cur = target + 1ULL;
    }
    if (cur < hlen) sscm_put_zeros(w, hlen - cur);
}

#endif /* SSCM_BITIO_H */
