/* bitio.h: UB-free little-endian LSB-first bit-stream reader, growable writer, BMI2/portable
   bit-extract helpers, and Elias-Fano parameter calculations. */
#ifndef CSCM_BITIO_H
#define CSCM_BITIO_H

#include <stdlib.h>
#include <string.h>
#include "port.h"

static inline int cscm_bw32(uint32_t x) { return x ? 32 - clz32(x) : 0; }
static inline int cscm_bw64(uint64_t x) { return x ? 64 - clz64(x) : 0; }
static inline uint64_t cscm_lowmask(unsigned n) { return n >= 64u ? ~0ULL : ((1ULL << n) - 1ULL); }

static inline uint64_t cscm_pext64(uint64_t src, uint64_t mask) {
#if (defined(__BMI2__) && (defined(__x86_64__) || defined(_M_X64))) || (CSCM_MSVC && defined(__AVX2__))
    return _pext_u64(src, mask);
#else
    uint64_t r = 0;
    for (uint64_t bb = 1; mask != 0; bb <<= 1) {
        uint64_t lowest = mask & (0ULL - mask);
        if (src & lowest) r |= bb;
        mask ^= lowest;
    }
    return r;
#endif
}

/* Read `n` (`0 <= n <= 64`) bits at bit offset `pos` from `buf` (padded by >= CSCM_PAD=64 bytes).
   Guards `sh > 0` before `hi << (64 - sh)` so `64 - sh` is strictly in `[1, 63]` (zero C11 shift UB). */
CSCM_INLINE uint64_t cscm_get_bits(const uint8_t *buf, size_t pos, unsigned n) {
    if (n == 0u) return 0ULL;
    const uint8_t *b = buf + (pos >> 3);
    unsigned sh = (unsigned)(pos & 7u);
    uint64_t lo = load_u64_le(b);
    uint64_t v = lo >> sh;
    if (sh > 0u && sh + n > 64u) {
        uint64_t hi = load_u64_le(b + 8);
        v |= hi << (64u - sh);
    }
    return v & cscm_lowmask(n);
}

/* Bounds-checked bit read used by `validate.c` and `cscm_unpack_u32` on untrusted inputs before
   `CSCM_PAD` padding is established. Returns -1 if `pos + n > bit_limit`, else 0. */
CSCM_INLINE int cscm_get_bits_safe(const uint8_t *buf, size_t byte_len, size_t bit_limit, size_t pos, unsigned n,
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
        *out = v & cscm_lowmask(n);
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
    *out = v & cscm_lowmask(n);
    return 0;
}

/* Growable zero-initialized LSB-first bitstream writer */
typedef struct {
    uint8_t *buf;
    size_t cap; /* allocated bytes */
    size_t pos; /* written bits */
    int err;
} cscm_bw_t;

static inline void cscm_bw_reserve(cscm_bw_t *w, size_t extra_bits) {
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

CSCM_INLINE void cscm_put_bits(cscm_bw_t *w, uint64_t v, unsigned n) {
    if (n == 0u) return;
    cscm_bw_reserve(w, n);
    if (w->err) return;
    v &= cscm_lowmask(n);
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

static inline void cscm_put_zeros(cscm_bw_t *w, uint64_t n) {
    if (n == 0ULL) return;
    cscm_bw_reserve(w, (size_t)n);
    if (w->err) return;
    /* Buffer tail is already zeroed by `cscm_bw_reserve` (or caller reset), so advancing `pos` suffices! */
    w->pos += (size_t)n;
}

static inline void cscm_bitcopy(cscm_bw_t *w, const uint8_t *src, size_t sp, uint64_t n) {
    while (n >= 56ULL) {
        cscm_put_bits(w, cscm_get_bits(src, sp, 56u), 56u);
        sp += 56u;
        n -= 56ULL;
    }
    if (n) cscm_put_bits(w, cscm_get_bits(src, sp, (unsigned)n), (unsigned)n);
}

/* Elias-Fano low-bit width `l = max(0, floor(log2(u / m)))`, safe for all `m, u` including `m == 0` or `u <= m`. */
static inline int cscm_ef_l(uint32_t m, uint32_t u) {
    if (m == 0u || u <= m) return 0;
    int b = cscm_bw32(u / m);
    return b > 0 ? b - 1 : 0;
}

static inline uint64_t cscm_ef_bits(uint32_t m, uint32_t u) {
    if (m == 0u || u == 0u) return 0ULL;
    int l = cscm_ef_l(m, u);
    return (uint64_t)m * (uint64_t)l + (uint64_t)m + (uint64_t)((u - 1u) >> l);
}

#endif /* CSCM_BITIO_H */
