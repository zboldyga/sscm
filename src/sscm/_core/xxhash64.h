/* xxhash64.h: Self-contained, clean-room implementation of Yann Collet's xxHash64 algorithm
   (https://github.com/Cyan4973/xxHash/blob/dev/doc/xxhash_spec.md) for fast structural & payload
   integrity verification on little-endian hosts. */
#ifndef SSCM_XXHASH64_H
#define SSCM_XXHASH64_H

#include "port.h"

#define SSCM_XXH_P1 11400714785074694791ULL
#define SSCM_XXH_P2 14029467366897019727ULL
#define SSCM_XXH_P3  1609587929392839161ULL
#define SSCM_XXH_P4  9650029242287828579ULL
#define SSCM_XXH_P5  2870177450012600261ULL

static inline uint64_t sscm_rotl64(uint64_t x, int r) {
    return (x << r) | (x >> (64 - r));
}

static inline uint64_t sscm_xxh64_round(uint64_t acc, uint64_t input) {
    acc += input * SSCM_XXH_P2;
    acc = sscm_rotl64(acc, 31);
    acc *= SSCM_XXH_P1;
    return acc;
}

static inline uint64_t sscm_xxh64_merge_round(uint64_t acc, uint64_t val) {
    val = sscm_xxh64_round(0, val);
    acc ^= val;
    acc = acc * SSCM_XXH_P1 + SSCM_XXH_P4;
    return acc;
}

static inline uint64_t sscm_xxh64_merge_accs(uint64_t v1, uint64_t v2, uint64_t v3, uint64_t v4) {
    uint64_t h64 = sscm_rotl64(v1, 1) + sscm_rotl64(v2, 7) + sscm_rotl64(v3, 12) + sscm_rotl64(v4, 18);
    h64 = sscm_xxh64_merge_round(h64, v1);
    h64 = sscm_xxh64_merge_round(h64, v2);
    h64 = sscm_xxh64_merge_round(h64, v3);
    return sscm_xxh64_merge_round(h64, v4);
}

static inline uint64_t sscm_xxh64_finalize(uint64_t h64, const uint8_t *p, const uint8_t *b_end) {
    while (p + 8 <= b_end) {
        h64 ^= sscm_xxh64_round(0, load_u64_le(p));
        h64 = sscm_rotl64(h64, 27) * SSCM_XXH_P1 + SSCM_XXH_P4;
        p += 8;
    }
    if (p + 4 <= b_end) {
        h64 ^= (uint64_t)load_u32_le(p) * SSCM_XXH_P1;
        h64 = sscm_rotl64(h64, 23) * SSCM_XXH_P2 + SSCM_XXH_P3;
        p += 4;
    }
    while (p < b_end) {
        h64 ^= ((uint64_t)(*p)) * SSCM_XXH_P5;
        h64 = sscm_rotl64(h64, 11) * SSCM_XXH_P1;
        p++;
    }
    h64 ^= h64 >> 33;
    h64 *= SSCM_XXH_P2;
    h64 ^= h64 >> 29;
    h64 *= SSCM_XXH_P3;
    h64 ^= h64 >> 32;
    return h64;
}

static inline uint64_t sscm_xxh64(const void *data, size_t len, uint64_t seed) {
#if defined(__CPROVER__) && defined(SSCM_SKIP_ORACLE_DEEP_VALIDATE)
    (void)data;
    (void)len;
    (void)seed;
    return 0ULL;
#endif
    const uint8_t *p = (const uint8_t *)data;
    const uint8_t *const b_end = p + len;
    uint64_t h64;
    if (len >= 32) {
        const uint8_t *const limit = b_end - 32;
        uint64_t v1 = seed + SSCM_XXH_P1 + SSCM_XXH_P2, v2 = seed + SSCM_XXH_P2;
        uint64_t v3 = seed, v4 = seed - SSCM_XXH_P1;
        do {
            v1 = sscm_xxh64_round(v1, load_u64_le(p)); p += 8;
            v2 = sscm_xxh64_round(v2, load_u64_le(p)); p += 8;
            v3 = sscm_xxh64_round(v3, load_u64_le(p)); p += 8;
            v4 = sscm_xxh64_round(v4, load_u64_le(p)); p += 8;
        } while (p <= limit);
        h64 = sscm_xxh64_merge_accs(v1, v2, v3, v4);
    } else {
        h64 = seed + SSCM_XXH_P5;
    }
    return sscm_xxh64_finalize(h64 + (uint64_t)len, p, b_end);
}

typedef struct {
    uint64_t total_len, seed, v1, v2, v3, v4;
    uint8_t mem[32];
    uint32_t memsize;
} sscm_xxh64_state;

static inline void sscm_xxh64_init(sscm_xxh64_state *st, uint64_t seed) {
    st->total_len = 0ULL;
    st->seed = seed;
    st->v1 = seed + SSCM_XXH_P1 + SSCM_XXH_P2;
    st->v2 = seed + SSCM_XXH_P2;
    st->v3 = seed;
    st->v4 = seed - SSCM_XXH_P1;
    st->memsize = 0u;
}

static inline void sscm_xxh64_update(sscm_xxh64_state *st, const void *data, size_t len) {
#if defined(__CPROVER__) && defined(SSCM_SKIP_ORACLE_DEEP_VALIDATE)
    (void)st;
    (void)data;
    (void)len;
    return;
#endif
    if (len == 0u) return;
    const uint8_t *p = (const uint8_t *)data;
    const uint8_t *const b_end = p + len;
    st->total_len += (uint64_t)len;
    if (st->memsize + len < 32u) {
        memcpy(st->mem + st->memsize, p, len);
        st->memsize += (uint32_t)len;
        return;
    }
    if (st->memsize > 0u) {
        size_t fill = 32u - st->memsize;
        memcpy(st->mem + st->memsize, p, fill);
        st->v1 = sscm_xxh64_round(st->v1, load_u64_le(st->mem + 0));
        st->v2 = sscm_xxh64_round(st->v2, load_u64_le(st->mem + 8));
        st->v3 = sscm_xxh64_round(st->v3, load_u64_le(st->mem + 16));
        st->v4 = sscm_xxh64_round(st->v4, load_u64_le(st->mem + 24));
        p += fill;
        st->memsize = 0u;
    }
    if (p + 32 <= b_end) {
        const uint8_t *const limit = b_end - 32;
        uint64_t v1 = st->v1, v2 = st->v2, v3 = st->v3, v4 = st->v4;
        do {
            v1 = sscm_xxh64_round(v1, load_u64_le(p)); p += 8;
            v2 = sscm_xxh64_round(v2, load_u64_le(p)); p += 8;
            v3 = sscm_xxh64_round(v3, load_u64_le(p)); p += 8;
            v4 = sscm_xxh64_round(v4, load_u64_le(p)); p += 8;
        } while (p <= limit);
        st->v1 = v1; st->v2 = v2; st->v3 = v3; st->v4 = v4;
    }
    if (p < b_end) {
        size_t rem = (size_t)(b_end - p);
        memcpy(st->mem, p, rem);
        st->memsize = (uint32_t)rem;
    }
}

static inline uint64_t sscm_xxh64_digest(const sscm_xxh64_state *st) {
#if defined(__CPROVER__) && defined(SSCM_SKIP_ORACLE_DEEP_VALIDATE)
    (void)st;
    return 0ULL;
#endif
    uint64_t h64 = (st->total_len >= 32ULL) ? sscm_xxh64_merge_accs(st->v1, st->v2, st->v3, st->v4)
                                            : (st->seed + SSCM_XXH_P5);
    return sscm_xxh64_finalize(h64 + st->total_len, st->mem, st->mem + st->memsize);
}

#endif /* SSCM_XXHASH64_H */
