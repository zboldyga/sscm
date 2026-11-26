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

static inline uint64_t sscm_pext64(uint64_t src, uint64_t mask) {
#if (defined(__BMI2__) && (defined(__x86_64__) || defined(_M_X64))) || (SSCM_MSVC && defined(_M_X64) && defined(__AVX2__))
    return _pext_u64(src, mask);
#elif defined(__ARM_FEATURE_SVE2_BITPERM)
    return svlasta_u64(svptrue_b64(), svbext_u64(svdup_n_u64(src), svdup_n_u64(mask)));
#else
    uint64_t r = 0;
    for (uint64_t bb = 1; mask != 0; bb <<= 1) {
        uint64_t lowest = mask & (~mask + 1ULL);
        r |= bb & ~(((src & lowest) != 0ULL) - 1ULL);
        mask ^= lowest;
    }
    return r;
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
    if (sh > 0u && sh + n > 64u) {
        uint64_t hi = load_u64_le(b + 8);
        v |= hi << (64u - sh);
    }
    return v & sscm_lowmask(n);
}

/* Bounds-checked bit read used by `validate.c` and `sscm_unpack_u32` on untrusted inputs before
   `SSCM_PAD` padding is established. Returns -1 if `pos + n > bit_limit`, else 0. */
SSCM_INLINE int sscm_get_bits_safe(const uint8_t *buf, size_t byte_len, size_t bit_limit, size_t pos, unsigned n,
                                   uint64_t *out) {
    if (n > 64u || pos > bit_limit || n > bit_limit - pos) return -1;
    if (n == 0u) {
        *out = 0ULL;
        return 0;
    }
    size_t b0 = pos >> 3;
    unsigned sh = (unsigned)(pos & 7u);
    if (b0 + 16u <= byte_len) {
        uint64_t lo = load_u64_le(buf + b0);
        uint64_t v = lo >> sh;
        if (sh > 0u && sh + n > 64u) {
            uint64_t hi = load_u64_le(buf + b0 + 8);
            v |= hi << (64u - sh);
        }
        *out = v & sscm_lowmask(n);
        return 0;
    }
    size_t b1 = (pos + n + 7u) >> 3;
    if (b1 > byte_len) return -1;
    uint8_t tmp[16] = {0};
    memcpy(tmp, buf + b0, b1 - b0);
    uint64_t lo = load_u64_le(tmp);
    uint64_t v = lo >> sh;
    if (sh > 0u && sh + n > 64u) {
        uint64_t hi = load_u64_le(tmp + 8);
        v |= hi << (64u - sh);
    }
    *out = v & sscm_lowmask(n);
    return 0;
}

/* Growable zero-initialized LSB-first bitstream writer */
typedef struct {
    uint8_t *buf;
    size_t cap; /* allocated bytes */
    size_t pos; /* written bits */
    int err;
} sscm_bw_t;

static inline void sscm_bw_reserve(sscm_bw_t *w, size_t extra_bits) {
    if (w->err) return;
    if (extra_bits > (~(size_t)0) - w->pos - 256u) {
        w->err = 1;
        return;
    }
    size_t need = ((w->pos + extra_bits) >> 3) + 32u;
    if (need <= w->cap) return;
    size_t nc = w->cap ? w->cap : 4096u;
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

static inline void sscm_bitcopy(sscm_bw_t *w, const uint8_t *src, size_t sp, uint64_t n) {
    while (n >= 56ULL) {
        sscm_put_bits(w, sscm_get_bits(src, sp, 56u), 56u);
        sp += 56u;
        n -= 56ULL;
    }
    if (n) sscm_put_bits(w, sscm_get_bits(src, sp, (unsigned)n), (unsigned)n);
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
        uint64_t cost = (uint64_t)k * (uint64_t)(l + 1) + ((uint64_t)Z >> l);
        if (cost < best_cost) {
            best_cost = cost;
            best_l = l;
        }
    }
    if ((uint64_t)k * (uint64_t)max_l < best_cost) best_l = max_l;
    return best_l;
}

static inline uint64_t sscm_sef_bits(uint32_t k, uint32_t U) {
    if (k == 0u || k >= U) return 0ULL;
    uint32_t Z = U - k;
    int l = sscm_sef_l(k, U);
    uint32_t max_hq = (uint32_t)((uint64_t)Z >> l);
    if (max_hq == 0u) return (uint64_t)k * (uint64_t)l;
    uint32_t ncp = (k - 1u) >> 6;
    unsigned pcw = (k > 64u) ? (unsigned)sscm_bw32(max_hq) : 0u;
    return (uint64_t)k * (uint64_t)l + (uint64_t)ncp * (uint64_t)pcw + (uint64_t)k + (uint64_t)max_hq;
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
