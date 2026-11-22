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

static inline uint64_t sscm_xxh64(const void *data, size_t len, uint64_t seed) {
    const uint8_t *p = (const uint8_t *)data;
    const uint8_t *const b_end = p + len;
    uint64_t h64;

    if (len >= 32) {
        const uint8_t *const limit = b_end - 32;
        uint64_t v1 = seed + SSCM_XXH_P1 + SSCM_XXH_P2;
        uint64_t v2 = seed + SSCM_XXH_P2;
        uint64_t v3 = seed + 0;
        uint64_t v4 = seed - SSCM_XXH_P1;
        do {
            v1 = sscm_xxh64_round(v1, load_u64_le(p));      p += 8;
            v2 = sscm_xxh64_round(v2, load_u64_le(p));      p += 8;
            v3 = sscm_xxh64_round(v3, load_u64_le(p));      p += 8;
            v4 = sscm_xxh64_round(v4, load_u64_le(p));      p += 8;
        } while (p <= limit);

        h64 = sscm_rotl64(v1, 1) + sscm_rotl64(v2, 7) + sscm_rotl64(v3, 12) + sscm_rotl64(v4, 18);
        h64 = sscm_xxh64_merge_round(h64, v1);
        h64 = sscm_xxh64_merge_round(h64, v2);
        h64 = sscm_xxh64_merge_round(h64, v3);
        h64 = sscm_xxh64_merge_round(h64, v4);
    } else {
        h64 = seed + SSCM_XXH_P5;
    }

    h64 += (uint64_t)len;

    while (p + 8 <= b_end) {
        uint64_t k1 = sscm_xxh64_round(0, load_u64_le(p));
        h64 ^= k1;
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

#endif /* SSCM_XXHASH64_H */
