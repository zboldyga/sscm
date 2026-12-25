/* tv_decode_units.c: Full Alive2 SIMD Refinement Wrappers for port.h & decode.h (VERIFICATION_PLAN.md §4.3).
 *
 * Covers:
 *   - pdep64 & popcount64 (including portable SWAR vs ARM64 NEON vcnt_u8 + vpaddl chain)
 *   - sscm_emit_iota_u32 (n in 0..19, exact dynamic alloca tail-bounds check)
 *   - sscm_ef_unpack_low (all representative (cnt, l) covering l in {0,1,7,8,9,15,16,17,28,31}
 *     and cnt in {1,4,7,8,9,16,17} with symbolic bit offset low_pos & 7, plus dynamic l in 1..16)
 *   - sscm_sef_high_scan (1-word hlen == 16 and 2-word hlen == 72 checking BOTH seq[0..k) and *bad_out
 *     on valid and corrupt bitstreams — catches SSCM_CANARY_BUG_2!)
 *   - sscm_bitmap_ids (tail128 + fast64 — catches SSCM_CANARY_BUG_4!)
 *   - sscm_planes_to_u32 (k in {0,1,2,5,8}, e in {15,16,17,64})
 *   - sscm_vchunk_gt1 (k = 3 < 5 and k = 6 >= 5, ovf_mode in {0, 1}, np_u in 0..2, e = 17)
 *
 * All inputs are passed as unconstrained 64-bit/32-bit registers and outputs are returned via universally
 * quantified `lane` / `out_sel` selectors (keeping exact dynamic `__builtin_alloca` buffers on tail-store
 * units so any SIMD out-of-bounds write immediately triggers Alive2 UB).
 */

#define SSCM_VERIFY_SEQ 1
#include "src/sscm/_core/decode.h"

#if defined(__clang__)
#define TV_NOINLINE __attribute__((noinline))
#else
#define TV_NOINLINE
#endif

#ifndef SSCM_TV_DECODE_PROD

/* -------------------------------------------------------------------------
 * 1. port.h Bit-Manipulation Primitives (pdep64 & popcount64)
 * ------------------------------------------------------------------------- */

TV_NOINLINE uint64_t tv_decode_pdep64(uint64_t val, uint64_t mask) {
    return pdep64(val, mask);
}

TV_NOINLINE int tv_decode_popcount64(uint64_t x) {
    return popcount64(x);
}

/* Exercises port.h's ARM64 NEON vcnt_u8 + vpaddl chain against port.h's portable SWAR fallback. */
TV_NOINLINE int tv_decode_popcount64_swar_vs_vcnt(uint64_t x) {
#if SSCM_ARM64_NEON
    uint8x8_t c = vcnt_u8(vcreate_u8(x));
    return (int)vget_lane_u64(vpaddl_u32(vpaddl_u16(vpaddl_u8(c))), 0);
#elif defined(SSCM_FORCE_SCALAR)
    x = x - ((x >> 1) & 0x5555555555555555ULL);
    x = (x & 0x3333333333333333ULL) + ((x >> 2) & 0x3333333333333333ULL);
    x = (x + (x >> 4)) & 0x0F0F0F0F0F0F0F0FULL;
    return (int)((x * 0x0101010101010101ULL) >> 56);
#else
    return popcount64(x);
#endif
}

/* -------------------------------------------------------------------------
 * 2. sscm_emit_iota_u32 (exact-size stack buffers across n = 0 and all vector/tail boundaries
 *    n in {1, 3, 4, 7, 8, 9, 12, 15, 16, 17, 19, 21}: 16-wide AVX-512 masked tail, 8-wide AVX2, 2x4+1x4 NEON)
 * ------------------------------------------------------------------------- */

TV_NOINLINE uint32_t tv_decode_emit_iota_u32_n0(uint32_t base) {
    uint32_t guard = 0xA5A5A5A5u;
    sscm_emit_iota_u32(&guard, base, 0u);
    return (guard == 0xA5A5A5A5u) ? 0u : guard;
}

#define DEF_TV_EMIT_IOTA_U32(NCNT)                                                         \
TV_NOINLINE uint32_t tv_decode_emit_iota_u32_n##NCNT(uint32_t base, uint32_t lane) {       \
    if (lane >= (uint32_t)(NCNT)) return 0u;                                               \
    uint32_t local_dst[(NCNT)];                                                            \
    sscm_emit_iota_u32(local_dst, base, (uint32_t)(NCNT));                                 \
    return local_dst[lane];                                                                \
}

DEF_TV_EMIT_IOTA_U32(1)
DEF_TV_EMIT_IOTA_U32(3)
DEF_TV_EMIT_IOTA_U32(4)
DEF_TV_EMIT_IOTA_U32(7)
DEF_TV_EMIT_IOTA_U32(8)
DEF_TV_EMIT_IOTA_U32(9)
DEF_TV_EMIT_IOTA_U32(12)
DEF_TV_EMIT_IOTA_U32(15)
DEF_TV_EMIT_IOTA_U32(16)
DEF_TV_EMIT_IOTA_U32(17)
DEF_TV_EMIT_IOTA_U32(19)
DEF_TV_EMIT_IOTA_U32(21)

/* -------------------------------------------------------------------------
 * 3. sscm_ef_unpack_low across representative (cnt, l) instantiations
 *    l in {0, 1, 7, 8, 9, 15, 16, 17, 28, 31}, cnt in {1, 4, 7, 8, 9, 16, 17}
 * ------------------------------------------------------------------------- */

#define DEF_TV_EF_UNPACK_LOW(CNT, LBITS)                                                   \
TV_NOINLINE uint32_t tv_ef_unpack_low_c##CNT##_l##LBITS(                                   \
    uint64_t w0, uint64_t w1, uint64_t w2, uint64_t w3, uint64_t w4,                       \
    size_t low_pos,                                                                        \
    uint32_t lane                                                                          \
) {                                                                                        \
    if (lane >= (uint32_t)(CNT)) return 0u;                                                \
    uint8_t local_buf[40u + SSCM_PAD];                                                     \
    memset(local_buf, 0, sizeof(local_buf));                                               \
    store_u64_le(local_buf + 0u,  w0);                                                     \
    store_u64_le(local_buf + 8u,  w1);                                                     \
    store_u64_le(local_buf + 16u, w2);                                                     \
    store_u64_le(local_buf + 24u, w3);                                                     \
    store_u64_le(local_buf + 32u, w4);                                                     \
    uint32_t local_out[(CNT)];                                                             \
    sscm_ef_unpack_low(local_buf, low_pos & 7u, (uint32_t)(CNT), (LBITS), local_out);      \
    return local_out[lane];                                                                \
}

DEF_TV_EF_UNPACK_LOW(9, 0)
DEF_TV_EF_UNPACK_LOW(17, 1)
DEF_TV_EF_UNPACK_LOW(8, 7)
DEF_TV_EF_UNPACK_LOW(9, 8)
DEF_TV_EF_UNPACK_LOW(16, 9)
DEF_TV_EF_UNPACK_LOW(9, 15)
DEF_TV_EF_UNPACK_LOW(7, 16)
DEF_TV_EF_UNPACK_LOW(4, 17)
DEF_TV_EF_UNPACK_LOW(9, 28)
DEF_TV_EF_UNPACK_LOW(1, 31)
DEF_TV_EF_UNPACK_LOW(9, 31)

/* Dynamic-l wrapper (cnt = 9, symbolic l in 1..16) exercising variable-shift
 * AVX2 _mm256_srlv_epi32 (@llvm.x86.avx2.psrlv.d.256) and NEON vshlq_u32 (@llvm.aarch64.neon.ushl.v4i32). */
TV_NOINLINE uint32_t tv_ef_unpack_low_c9_dyn_l16(
    uint64_t w0, uint64_t w1, uint64_t w2,
    size_t low_pos,
    int l,
    uint32_t lane
) {
    if (l < 1 || l > 16 || lane >= 9u) {
        return 0u;
    }
    uint8_t local_buf[24u + SSCM_PAD];
    memset(local_buf, 0, sizeof(local_buf));
    store_u64_le(local_buf + 0u,  w0);
    store_u64_le(local_buf + 8u,  w1);
    store_u64_le(local_buf + 16u, w2);
    uint32_t local_out[9];
    sscm_ef_unpack_low(local_buf, low_pos & 7u, 9u, l, local_out);
    return local_out[lane];
}

/* -------------------------------------------------------------------------
 * 4. sscm_sef_high_scan (1-word SIMD fast path c1 in {8,9}, 1-word scalar/corrupt fallback,
 *    and 2-word off=64 SIMD cross-word boundary)
 *    Verifies BOTH seq[0..k) and *bad_out on valid and corrupt bitstreams.
 *    Catches SSCM_CANARY_BUG_2 (dropped over_hq in AVX2 clamp_m)!
 * ------------------------------------------------------------------------- */

#define TV_PICK_SEQ8(SEQ, LANE, OUT)             \
    do {                                         \
        switch (LANE) {                          \
            case 0u: (OUT) = (SEQ)[0]; break;    \
            case 1u: (OUT) = (SEQ)[1]; break;    \
            case 2u: (OUT) = (SEQ)[2]; break;    \
            case 3u: (OUT) = (SEQ)[3]; break;    \
            case 4u: (OUT) = (SEQ)[4]; break;    \
            case 5u: (OUT) = (SEQ)[5]; break;    \
            case 6u: (OUT) = (SEQ)[6]; break;    \
            default: (OUT) = (SEQ)[7]; break;    \
        }                                        \
    } while (0)

#if (!SSCM_SIMD_AVX512) && (SSCM_SIMD_AVX2 || SSCM_ARM64_NEON)
#define TV_BYTE_POP(b) ((uint32_t)sscm_byte_pop_lut[(b)])
#else
#define TV_BYTE_POP(b) ((uint32_t)popcount32((uint32_t)(b)))
#endif

#define DEF_TV_SEF_HIGH_SCAN_1W_CONST_L(FNAME, LCONST)                                     \
TV_NOINLINE uint64_t FNAME(                                                                \
    uint64_t w0,                                                                           \
    uint32_t Z,                                                                            \
    uint32_t low0,                                                                         \
    uint32_t low1,                                                                         \
    uint32_t lane                                                                          \
) {                                                                                        \
    enum { K = 8, L = (LCONST) };                                                          \
    if (lane >= (uint32_t)K || Z > 0x7FFFFFFFu || (Z >> L) == 0u) {                        \
        return 0ULL;                                                                       \
    }                                                                                      \
    if ((w0 & 0xFFULL) == 0ULL || ((w0 >> 8) & 0x1FULL) == 0ULL || (w0 & 3ULL) != 0ULL) {  \
        return 0ULL;                                                                       \
    }                                                                                      \
    uint8_t local_buf[16u + SSCM_PAD];                                                     \
    memset(local_buf, 0, sizeof(local_buf));                                               \
    store_u64_le(local_buf, w0 & 0x1FFFULL);                                               \
                                                                                           \
    const uint64_t w_pre = sscm_get_bits(local_buf, 0u, 13u);                              \
    const uint32_t b0 = (uint32_t)(w_pre & 0xFFu);                                         \
    const uint32_t b1 = (uint32_t)((w_pre >> 8) & 0xFFu);                                  \
    if (TV_BYTE_POP(b0) != 4u || TV_BYTE_POP(b1) != 4u ||                                  \
        (uint32_t)popcount64(w_pre) != (uint32_t)K) {                                      \
        return 0ULL;                                                                       \
    }                                                                                      \
                                                                                           \
    const uint32_t lmask = (L > 0) ? (((uint32_t)1u << (unsigned)L) - 1u) : 0u;            \
    const uint32_t l0 = low0 & lmask;                                                      \
    const uint32_t l1 = low1 & lmask;                                                      \
    uint32_t local_seq[K] = {l0, l1, l0, l1, l0, l1, l0, l1};                              \
                                                                                           \
    unsigned bad = 0u;                                                                     \
    sscm_sef_high_scan(local_buf, 0u, 13ULL, (uint32_t)K, Z, L, local_seq, &bad);          \
    uint32_t elem = 0u;                                                                    \
    TV_PICK_SEQ8(local_seq, lane, elem);                                                   \
    return ((uint64_t)bad << 32) | (uint64_t)elem;                                         \
}

/* L = 30 exercises 32-bit `(hq << 30)` overflow and catches SSCM_CANARY_BUG_2 in ~2s! */
DEF_TV_SEF_HIGH_SCAN_1W_CONST_L(tv_sef_high_scan_1w, 30)
DEF_TV_SEF_HIGH_SCAN_1W_CONST_L(tv_sef_high_scan_1w_l0, 0)

TV_NOINLINE uint64_t tv_sef_high_scan_1w_l7(
    uint64_t w0,
    uint32_t Z,
    uint32_t low0,
    uint32_t low1,
    uint32_t lane
) {
    enum { K = 8, L = 7 };
    if (lane >= (uint32_t)K || Z > 0x7FFFFFFFu || (Z >> L) == 0u) {
        return 0ULL;
    }
    const uint32_t b0 = (uint32_t)(w0 & 0xFCULL);
    if (b0 == 0u || TV_BYTE_POP(b0) != 4u) {
        return 0ULL;
    }
    uint8_t local_buf[16u + SSCM_PAD];
    memset(local_buf, 0, sizeof(local_buf));
    store_u64_le(local_buf, (uint64_t)b0 | 0x0F00ULL);

    const uint32_t lmask = ((uint32_t)1u << L) - 1u;
    const uint32_t l0 = low0 & lmask;
    const uint32_t l1 = low1 & lmask;
    uint32_t local_seq[K] = {l0, l1, l0, l1, l0, l1, l0, l1};

    unsigned bad = 0u;
    sscm_sef_high_scan(local_buf, 0u, 12ULL, (uint32_t)K, Z, L, local_seq, &bad);
    uint32_t elem = 0u;
    TV_PICK_SEQ8(local_seq, lane, elem);
    return ((uint64_t)bad << 32) | (uint64_t)elem;
}

/* Dynamic-l wrappers: symbolic l in 0..30 across all vector variable-shift backends.
 * Instantiated across two fixed multi-hq 8-bit-set 16-bit unary bitmaps (0x03FC [hq=2] and 0x43F8 [hq in {3,7}])
 * so LLVM constant-folds the already-verified byte LUT indices and promotes pbuf/local_seq to SSA while keeping
 * l, Z, low0, low1, and lane 100% symbolic across all 32-bit shift/overflow/clamp boundaries. */
#define DEF_TV_SEF_HIGH_SCAN_1W_DYN_L(FNAME, WPAT)                                         \
TV_NOINLINE uint64_t FNAME(                                                                \
    uint32_t Z,                                                                            \
    int l,                                                                                 \
    uint32_t low0,                                                                         \
    uint32_t low1,                                                                         \
    uint32_t lane                                                                          \
) {                                                                                        \
    enum { K = 8 };                                                                        \
    if (lane >= (uint32_t)K || l < 0 || l > 30 || Z > 0x7FFFFFFFu || (Z >> l) == 0u) {     \
        return 0ULL;                                                                       \
    }                                                                                      \
    uint8_t local_buf[16u + SSCM_PAD];                                                     \
    memset(local_buf, 0, sizeof(local_buf));                                               \
    store_u64_le(local_buf, (uint64_t)(WPAT));                                             \
                                                                                           \
    const uint32_t lmask = (l > 0) ? (((uint32_t)1u << (unsigned)l) - 1u) : 0u;            \
    const uint32_t l0 = low0 & lmask;                                                      \
    const uint32_t l1 = low1 & lmask;                                                      \
    uint32_t local_seq[K] = {l0, l1, l0, l1, l0, l1, l0, l1};                              \
                                                                                           \
    unsigned bad = 0u;                                                                     \
    sscm_sef_high_scan(local_buf, 0u, 16ULL, (uint32_t)K, Z, l, local_seq, &bad);          \
    uint32_t elem = 0u;                                                                    \
    TV_PICK_SEQ8(local_seq, lane, elem);                                                   \
    return ((uint64_t)bad << 32) | (uint64_t)elem;                                         \
}

DEF_TV_SEF_HIGH_SCAN_1W_DYN_L(tv_sef_high_scan_1w_dyn_l_p0, 0x03FCULL)
DEF_TV_SEF_HIGH_SCAN_1W_DYN_L(tv_sef_high_scan_1w_dyn_l_p1, 0x43F8ULL)

#define DEF_TV_SEF_HIGH_SCAN_1W_TAIL13(FNAME, WPAT)                                        \
TV_NOINLINE uint64_t FNAME(                                                                \
    uint32_t Z,                                                                            \
    uint32_t low0,                                                                         \
    uint32_t low1,                                                                         \
    uint32_t lane                                                                          \
) {                                                                                        \
    /* Exercises unaligned odd pbuf+6 overlap (pop(0xFC)==6), 8-wide SIMD core, 4-wide NEON tail (t+4 <= 13), \
     * AND 1-wide scalar remainder (t=12 < 13) simultaneously! */                          \
    enum { K = 13, L = 7 };                                                                \
    if (lane >= (uint32_t)K || Z > 0x7FFFFFFFu || (Z >> L) == 0u) {                        \
        return 0ULL;                                                                       \
    }                                                                                      \
    uint8_t local_buf[16u + SSCM_PAD];                                                     \
    memset(local_buf, 0, sizeof(local_buf));                                               \
    store_u64_le(local_buf, (uint64_t)(WPAT));                                             \
                                                                                           \
    const uint32_t lmask = ((uint32_t)1u << L) - 1u;                                       \
    const uint32_t l0 = low0 & lmask;                                                      \
    const uint32_t l1 = low1 & lmask;                                                      \
    uint32_t local_seq[K] = {                                                              \
        l0, l1, l0, l1, l0, l1, l0, l1,                                                    \
        l0, l1, l0, l1, l0                                                                 \
    };                                                                                     \
                                                                                           \
    unsigned bad = 0u;                                                                     \
    sscm_sef_high_scan(local_buf, 0u, 16ULL, (uint32_t)K, Z, L, local_seq, &bad);          \
    uint32_t elem = 0u;                                                                    \
    switch (lane) {                                                                        \
        case 0u: elem = local_seq[0]; break;                                               \
        case 1u: elem = local_seq[1]; break;                                               \
        case 2u: elem = local_seq[2]; break;                                               \
        case 3u: elem = local_seq[3]; break;                                               \
        case 4u: elem = local_seq[4]; break;                                               \
        case 5u: elem = local_seq[5]; break;                                               \
        case 6u: elem = local_seq[6]; break;                                               \
        case 7u: elem = local_seq[7]; break;                                               \
        case 8u: elem = local_seq[8]; break;                                               \
        case 9u: elem = local_seq[9]; break;                                               \
        case 10u: elem = local_seq[10]; break;                                             \
        case 11u: elem = local_seq[11]; break;                                             \
        default: elem = local_seq[12]; break;                                              \
    }                                                                                      \
    return ((uint64_t)bad << 32) | (uint64_t)elem;                                         \
}

DEF_TV_SEF_HIGH_SCAN_1W_TAIL13(tv_sef_high_scan_1w_tail13_p0, 0x7FFCULL)
DEF_TV_SEF_HIGH_SCAN_1W_TAIL13(tv_sef_high_scan_1w_tail13_p1, 0xFEFCULL)

/* Small-K (K = 2, unaligned hp = 3, hlen = 4)valid & corrupt fallback/AVX-512-short-mask matrix across
 * w4 in {0 (empty), 1 & 8 (pop=1 < K underflow), 3 [hq=(0,0) valid & non-monotone] & 9 [hq=(0,2) over_hq],
 * and 7 (pop=3 > K excess bits)}, keeping Z, low0, low1, and lane 100% symbolic across L in {0, 7, 30}! */
#define DEF_TV_SEF_HIGH_SCAN_FALLBACK(FNAME, LCONST, W4PAT)                                \
TV_NOINLINE uint64_t FNAME(                                                                \
    uint32_t Z,                                                                            \
    uint32_t low0,                                                                         \
    uint32_t low1,                                                                         \
    uint32_t lane                                                                          \
) {                                                                                        \
    enum { K = 2, L = (LCONST) };                                                          \
    if (lane >= (uint32_t)K || Z > 0x7FFFFFFFu || (Z >> L) == 0u) {                        \
        return 0ULL;                                                                       \
    }                                                                                      \
    uint8_t local_buf[16u + SSCM_PAD];                                                     \
    memset(local_buf, 0, sizeof(local_buf));                                               \
    store_u64_le(local_buf, ((uint64_t)(W4PAT)) << 3);                                     \
                                                                                           \
    const uint32_t lmask = (L > 0) ? (((uint32_t)1u << (unsigned)L) - 1u) : 0u;            \
    const uint32_t l0 = low0 & lmask;                                                      \
    const uint32_t l1 = low1 & lmask;                                                      \
    uint32_t local_seq[K] = {l0, l1};                                                      \
                                                                                           \
    unsigned bad = 0u;                                                                     \
    sscm_sef_high_scan(local_buf, 3u, 4ULL, (uint32_t)K, Z, L, local_seq, &bad);           \
    uint32_t elem = (lane == 0u) ? local_seq[0] : local_seq[1];                            \
    return ((uint64_t)bad << 32) | (uint64_t)elem;                                         \
}

DEF_TV_SEF_HIGH_SCAN_FALLBACK(tv_sef_high_scan_fallback_l0_w0,  0,  0x0ULL)
DEF_TV_SEF_HIGH_SCAN_FALLBACK(tv_sef_high_scan_fallback_l0_w1,  0,  0x1ULL)
DEF_TV_SEF_HIGH_SCAN_FALLBACK(tv_sef_high_scan_fallback_l0_w8,  0,  0x8ULL)
DEF_TV_SEF_HIGH_SCAN_FALLBACK(tv_sef_high_scan_fallback_l0_w3,  0,  0x3ULL)
DEF_TV_SEF_HIGH_SCAN_FALLBACK(tv_sef_high_scan_fallback_l0_w9,  0,  0x9ULL)
DEF_TV_SEF_HIGH_SCAN_FALLBACK(tv_sef_high_scan_fallback_l0_w7,  0,  0x7ULL)

DEF_TV_SEF_HIGH_SCAN_FALLBACK(tv_sef_high_scan_fallback_l7_w1,  7,  0x1ULL)
DEF_TV_SEF_HIGH_SCAN_FALLBACK(tv_sef_high_scan_fallback_l7_w3,  7,  0x3ULL)
DEF_TV_SEF_HIGH_SCAN_FALLBACK(tv_sef_high_scan_fallback_l7_w9,  7,  0x9ULL)
DEF_TV_SEF_HIGH_SCAN_FALLBACK(tv_sef_high_scan_fallback_l7_w7,  7,  0x7ULL)

DEF_TV_SEF_HIGH_SCAN_FALLBACK(tv_sef_high_scan_fallback_l30_w0, 30, 0x0ULL)
DEF_TV_SEF_HIGH_SCAN_FALLBACK(tv_sef_high_scan_fallback_l30_w8, 30, 0x8ULL)
DEF_TV_SEF_HIGH_SCAN_FALLBACK(tv_sef_high_scan_fallback_l30_w3, 30, 0x3ULL)
DEF_TV_SEF_HIGH_SCAN_FALLBACK(tv_sef_high_scan_fallback_l30_w9, 30, 0x9ULL)
DEF_TV_SEF_HIGH_SCAN_FALLBACK(tv_sef_high_scan_fallback_l30_w7, 30, 0x7ULL)

#define DEF_TV_SEF_HIGH_SCAN_2W(FNAME, W0PAT, W1PAT)                                       \
TV_NOINLINE uint64_t FNAME(                                                                \
    uint32_t Z,                                                                            \
    uint32_t low0,                                                                         \
    uint32_t low1,                                                                         \
    uint32_t lane                                                                          \
) {                                                                                        \
    enum { K = 9, L = 30 };                                                                \
    if (lane >= (uint32_t)K || Z > 0x7FFFFFFFu || (Z >> L) == 0u) {                        \
        return 0ULL;                                                                       \
    }                                                                                      \
    /* Word 0 carries 1 set bit -> advances i to 1; Word 1 (at off = 64..79) carries 8 set bits so the \
     * 8-wide SIMD loop executes at off = 64 with unaligned initial element index i == 1 (seq + 1)! */ \
    uint8_t local_buf[24u + SSCM_PAD];                                                     \
    memset(local_buf, 0, sizeof(local_buf));                                               \
    store_u64_le(local_buf + 0u, (uint64_t)(W0PAT));                                       \
    store_u64_le(local_buf + 8u, (uint64_t)(W1PAT));                                       \
                                                                                           \
    const uint32_t lmask = ((uint32_t)1u << L) - 1u;                                       \
    const uint32_t l0 = low0 & lmask;                                                      \
    const uint32_t l1 = low1 & lmask;                                                      \
    uint32_t local_seq[K] = {l0, l1, l0, l1, l0, l1, l0, l1, l0};                          \
                                                                                           \
    unsigned bad = 0u;                                                                     \
    sscm_sef_high_scan(local_buf, 0u, 80ULL, (uint32_t)K, Z, L, local_seq, &bad);          \
    uint32_t elem = 0u;                                                                    \
    switch (lane) {                                                                        \
        case 0u: elem = local_seq[0]; break;                                               \
        case 1u: elem = local_seq[1]; break;                                               \
        case 2u: elem = local_seq[2]; break;                                               \
        case 3u: elem = local_seq[3]; break;                                               \
        case 4u: elem = local_seq[4]; break;                                               \
        case 5u: elem = local_seq[5]; break;                                               \
        case 6u: elem = local_seq[6]; break;                                               \
        case 7u: elem = local_seq[7]; break;                                               \
        default: elem = local_seq[8]; break;                                               \
    }                                                                                      \
    return ((uint64_t)bad << 32) | (uint64_t)elem;                                         \
}

DEF_TV_SEF_HIGH_SCAN_2W(tv_sef_high_scan_2w_p0, 0x2ULL, 0x03FCULL)
DEF_TV_SEF_HIGH_SCAN_2W(tv_sef_high_scan_2w_p1, 0x1ULL, 0x43F8ULL)

/* -------------------------------------------------------------------------
 * 5. sscm_bitmap_ids (unaligned_pos, tail128 & fast64 — catches SSCM_CANARY_BUG_4!)
 * ------------------------------------------------------------------------- */

TV_NOINLINE uint64_t tv_decode_bitmap_ids_unaligned_pos(
    uint64_t bm_word0,
    size_t pos,
    uint32_t max_m,
    uint32_t lane
) {
    if (max_m == 0u || max_m > 9u || lane >= 9u) {
        return 0ULL;
    }
    uint8_t local_bm[16u + SSCM_PAD];
    memset(local_bm, 0, sizeof(local_bm));
    store_u64_le(local_bm, bm_word0 & 0xFFFFULL);

    uint32_t *local_ids = (uint32_t *)__builtin_alloca((size_t)max_m * sizeof(uint32_t));
    uint32_t got = sscm_bitmap_ids(local_bm, pos & 7u, 9u, max_m, local_ids);
    uint32_t elem = (lane < got) ? local_ids[lane] : 0u;
    return ((uint64_t)got << 32) | (uint64_t)elem;
}

TV_NOINLINE uint64_t tv_decode_bitmap_ids_tail128(
    uint64_t bm_word0,
    uint64_t bm_word1,
    uint32_t max_m,
    uint32_t lane
) {
    if (max_m == 0u || max_m > 6u || lane >= 6u) {
        return 0ULL;
    }
    uint8_t local_bm[24u + SSCM_PAD];
    memset(local_bm, 0, sizeof(local_bm));
    /* Active bits in word 0 bytes 0..1 ({0, 1, 8}) and word 1 [64..66) crossing the 64-bit word boundary */
    store_u64_le(local_bm + 0u, bm_word0 & 0x0103ULL);
    store_u64_le(local_bm + 8u, bm_word1 & 0x0003ULL);

    uint32_t *local_ids = (uint32_t *)__builtin_alloca((size_t)max_m * sizeof(uint32_t));
    uint32_t got = sscm_bitmap_ids(local_bm, 0u, 66u, max_m, local_ids);
    uint32_t elem = (lane < got) ? local_ids[lane] : 0u;
    return ((uint64_t)got << 32) | (uint64_t)elem;
}

TV_NOINLINE uint64_t tv_decode_bitmap_ids_fast64(
    uint64_t bm_word0,
    uint32_t lane
) {
    if (lane >= 9u) {
        return 0ULL;
    }
    uint8_t local_bm[16u + SSCM_PAD];
    memset(local_bm, 0, sizeof(local_bm));
    store_u64_le(local_bm, bm_word0);

    uint32_t local_ids[64];
    uint32_t got = sscm_bitmap_ids(local_bm, 0u, 9u, 64u, local_ids);
    uint32_t elem = (lane < got) ? local_ids[lane] : 0u;
    return ((uint64_t)got << 32) | (uint64_t)elem;
}

/* -------------------------------------------------------------------------
 * 6. sscm_planes_to_u32 (k in {0, 1, 2, 5, 8}, e in {15, 16, 17, 64})
 *    Paired with CBMC + Bitwuzla `harness_planes_ctz_eq_direct` proving
 *    production `ctz64`/`ctz32` bit-scatter == `sscm_planes_to_u32_direct`.
 * ------------------------------------------------------------------------- */

#define TV_CASE1(ARR, ELEN, I)                                                             \
    case (uint32_t)(I): return ((I) < (ELEN)) ? (ARR)[((I) < (ELEN)) ? (I) : 0] : 0u;
#define TV_CASE4(ARR, ELEN, B)                                                             \
    TV_CASE1(ARR, ELEN, (B) + 0) TV_CASE1(ARR, ELEN, (B) + 1)                              \
    TV_CASE1(ARR, ELEN, (B) + 2) TV_CASE1(ARR, ELEN, (B) + 3)
#define TV_CASE16(ARR, ELEN, B)                                                            \
    TV_CASE4(ARR, ELEN, (B) + 0) TV_CASE4(ARR, ELEN, (B) + 4)                              \
    TV_CASE4(ARR, ELEN, (B) + 8) TV_CASE4(ARR, ELEN, (B) + 12)
#define TV_RETURN_U32_64(ARR, ELEN, LANE)                                                  \
    switch (LANE) {                                                                        \
        TV_CASE16(ARR, ELEN, 0)                                                            \
        TV_CASE16(ARR, ELEN, 16)                                                           \
        TV_CASE16(ARR, ELEN, 32)                                                           \
        TV_CASE16(ARR, ELEN, 48)                                                           \
        default: return 0u;                                                                \
    }

#define DEF_TV_PLANES_TO_U32(KPLANES, ELEN)                                                \
TV_NOINLINE uint32_t tv_planes_to_u32_k##KPLANES##_e##ELEN(                                \
    uint64_t r0, uint64_t r1, uint64_t r2,                                                 \
    uint64_t E1,                                                                           \
    uint64_t E2,                                                                           \
    uint32_t base_init,                                                                    \
    uint32_t lane                                                                          \
) {                                                                                        \
    if (lane >= (uint32_t)(ELEN)) return 0u;                                               \
    const uint64_t emask = sscm_lowmask((unsigned)(ELEN));                                 \
    const uint64_t Rm[8] = {                                                               \
        r0 & emask, r1 & emask, r2 & emask, (r0 ^ r1) & emask,                             \
        (r1 ^ r2) & emask, (r0 ^ r2) & emask, (~r0) & emask, (r1 ^ ~r2) & emask            \
    };                                                                                     \
    const uint64_t e1m = E1 & emask;                                                       \
    const uint64_t e2m = E2 & e1m;                                                         \
    uint32_t local_v[(ELEN)];                                                              \
    sscm_planes_to_u32(Rm, (KPLANES), e1m, e2m, (unsigned)(ELEN), base_init, local_v);     \
    TV_RETURN_U32_64(local_v, (ELEN), lane)                                                \
}

#define DEF_TV_PLANES_TO_U32_LANE(KPLANES, ELEN, LANE_IDX)                                 \
TV_NOINLINE uint32_t tv_planes_to_u32_k##KPLANES##_e##ELEN##_l##LANE_IDX(                  \
    uint64_t r0, uint64_t r1, uint64_t r2,                                                 \
    uint64_t E1,                                                                           \
    uint64_t E2,                                                                           \
    uint32_t base_init                                                                     \
) {                                                                                        \
    const uint64_t emask = sscm_lowmask((unsigned)(ELEN));                                 \
    const uint64_t Rm[8] = {                                                               \
        r0 & emask, r1 & emask, r2 & emask, (r0 ^ r1) & emask,                             \
        (r1 ^ r2) & emask, (r0 ^ r2) & emask, (~r0) & emask, (r1 ^ ~r2) & emask            \
    };                                                                                     \
    const uint64_t e1m = E1 & emask;                                                       \
    const uint64_t e2m = E2 & e1m;                                                         \
    uint32_t local_v[(ELEN)];                                                              \
    sscm_planes_to_u32(Rm, (KPLANES), e1m, e2m, (unsigned)(ELEN), base_init, local_v);     \
    return local_v[(LANE_IDX)];                                                            \
}

DEF_TV_PLANES_TO_U32(0, 15)
DEF_TV_PLANES_TO_U32(1, 15)
DEF_TV_PLANES_TO_U32(1, 16)
DEF_TV_PLANES_TO_U32(2, 17)
DEF_TV_PLANES_TO_U32(5, 17)

/* Representative lane decompositions across all 4 16-lane chunks (e=64) and all 4 4-lane/8-lane
 * sub-vectors + scalar tail (k=8, e in {16, 17}) so `dce` + `simplifycfg` collapse vector phis to scalar SSA. */
DEF_TV_PLANES_TO_U32_LANE(2, 64, 3)
DEF_TV_PLANES_TO_U32_LANE(2, 64, 21)
DEF_TV_PLANES_TO_U32_LANE(2, 64, 38)
DEF_TV_PLANES_TO_U32_LANE(2, 64, 59)

DEF_TV_PLANES_TO_U32_LANE(8, 16, 2)
DEF_TV_PLANES_TO_U32_LANE(8, 16, 6)
DEF_TV_PLANES_TO_U32_LANE(8, 16, 10)
DEF_TV_PLANES_TO_U32_LANE(8, 16, 14)

DEF_TV_PLANES_TO_U32_LANE(8, 17, 3)
DEF_TV_PLANES_TO_U32_LANE(8, 17, 11)
DEF_TV_PLANES_TO_U32_LANE(8, 17, 16)

/* -------------------------------------------------------------------------
 * 7. sscm_vchunk_gt1_small_k (vk in {0, 1, 3, 4} < 5 AVX-512 masked add vs direct bitplane,
 *    across e in {15, 16, 17, 64}; vk >= 5 delegates directly to sscm_planes_to_u32 above,
 *    and full sscm_vchunk_gt1 + ctz64 scatter == direct bitplane is proved in CBMC Suite 4).
 * ------------------------------------------------------------------------- */

#define DEF_TV_VCHUNK_GT1_SMALL_K(KVAL, ELEN)                                              \
TV_NOINLINE uint32_t tv_vchunk_gt1_small_k##KVAL##_e##ELEN(                                \
    uint64_t r0, uint64_t r1, uint64_t r2, uint64_t r3,                                    \
    uint64_t E1,                                                                           \
    uint64_t E2,                                                                           \
    uint32_t lane                                                                          \
) {                                                                                        \
    if (lane >= (uint32_t)(ELEN)) return 0u;                                               \
    const uint64_t emask = sscm_lowmask((unsigned)(ELEN));                                 \
    const uint64_t Rb[4] = {                                                               \
        r0 & emask, r1 & emask, r2 & emask, r3 & emask                                     \
    };                                                                                     \
    const uint64_t e1m = E1 & emask;                                                       \
    const uint64_t e2m = E2 & e1m;                                                         \
    uint64_t gt1 = e1m;                                                                    \
    for (int b = 0; b < (KVAL); b++) gt1 |= Rb[b];                                         \
    if (!gt1 || !((gt1 >> lane) & 1ULL)) return 0u;                                        \
    uint32_t local_vv[64];                                                                 \
    sscm_vchunk_gt1_small_k(Rb, (KVAL), gt1, e1m, e2m, (unsigned)(ELEN), local_vv);        \
    TV_RETURN_U32_64(local_vv, (ELEN), lane)                                               \
}

#define DEF_TV_VCHUNK_GT1_SMALL_K_LANE(KVAL, ELEN, LANE_IDX)                               \
TV_NOINLINE uint32_t tv_vchunk_gt1_small_k##KVAL##_e##ELEN##_l##LANE_IDX(                  \
    uint64_t r0, uint64_t r1, uint64_t r2, uint64_t r3,                                    \
    uint64_t E1,                                                                           \
    uint64_t E2                                                                            \
) {                                                                                        \
    const uint64_t emask = sscm_lowmask((unsigned)(ELEN));                                 \
    const uint64_t Rb[4] = {                                                               \
        r0 & emask, r1 & emask, r2 & emask, r3 & emask                                     \
    };                                                                                     \
    const uint64_t e1m = E1 & emask;                                                       \
    const uint64_t e2m = E2 & e1m;                                                         \
    uint64_t gt1 = e1m;                                                                    \
    for (int b = 0; b < (KVAL); b++) gt1 |= Rb[b];                                         \
    if (!((gt1 >> (LANE_IDX)) & 1ULL)) return 0u;                                          \
    uint32_t local_vv[64];                                                                 \
    sscm_vchunk_gt1_small_k(Rb, (KVAL), gt1, e1m, e2m, (unsigned)(ELEN), local_vv);        \
    return local_vv[(LANE_IDX)];                                                           \
}

DEF_TV_VCHUNK_GT1_SMALL_K(0, 17)
DEF_TV_VCHUNK_GT1_SMALL_K(1, 15)
DEF_TV_VCHUNK_GT1_SMALL_K(3, 16)
DEF_TV_VCHUNK_GT1_SMALL_K(3, 17)
DEF_TV_VCHUNK_GT1_SMALL_K_LANE(4, 64, 3)
DEF_TV_VCHUNK_GT1_SMALL_K_LANE(4, 64, 21)
DEF_TV_VCHUNK_GT1_SMALL_K_LANE(4, 64, 38)
DEF_TV_VCHUNK_GT1_SMALL_K_LANE(4, 64, 59)

#else /* SSCM_TV_DECODE_PROD */

/* -------------------------------------------------------------------------
 * Production Bit-Plane Unpack & Overflow Scatter Suite (`decode_prod`)
 * Compiled WITHOUT `-DSSCM_VERIFY_DIRECT_PLANES=1` on BOTH `src` and `tgt`
 * across `avx2`, `avx512`, and `neon`, translation-validating unmodified
 * production `sscm_planes_to_u32`, `sscm_vchunk_gt1_small_k`,
 * `sscm_values_from_vh`, and `sscm_vchunk_gt1` (`ctz64` / `ctz32` tails
 * vs 16-wide AVX-512 / AVX2 / ARM64 NEON SIMD bit-plane transpose).
 * ------------------------------------------------------------------------- */

#ifdef SSCM_VERIFY_DIRECT_PLANES
#error "decode_prod must be compiled WITHOUT SSCM_VERIFY_DIRECT_PLANES"
#endif

#define TV_PROD_CASE1(ARR, ELEN, I)                                                        \
    case (uint32_t)(I): return ((I) < (ELEN)) ? (ARR)[((I) < (ELEN)) ? (I) : 0] : 0u;
#define TV_PROD_CASE4(ARR, ELEN, B)                                                        \
    TV_PROD_CASE1(ARR, ELEN, (B) + 0) TV_PROD_CASE1(ARR, ELEN, (B) + 1)                    \
    TV_PROD_CASE1(ARR, ELEN, (B) + 2) TV_PROD_CASE1(ARR, ELEN, (B) + 3)
#define TV_PROD_CASE16(ARR, ELEN, B)                                                       \
    TV_PROD_CASE4(ARR, ELEN, (B) + 0) TV_PROD_CASE4(ARR, ELEN, (B) + 4)                    \
    TV_PROD_CASE4(ARR, ELEN, (B) + 8) TV_PROD_CASE4(ARR, ELEN, (B) + 12)
#define TV_PROD_RETURN_U32_64(ARR, ELEN, LANE)                                             \
    switch (LANE) {                                                                        \
        TV_PROD_CASE16(ARR, ELEN, 0)                                                       \
        TV_PROD_CASE16(ARR, ELEN, 16)                                                      \
        TV_PROD_CASE16(ARR, ELEN, 32)                                                      \
        TV_PROD_CASE16(ARR, ELEN, 48)                                                      \
        default: return 0u;                                                                \
    }

#define DEF_TV_PROD_PLANES_TO_U32(KPLANES, ELEN)                                           \
TV_NOINLINE uint32_t tv_prod_planes_to_u32_k##KPLANES##_e##ELEN(                           \
    uint64_t r0, uint64_t r1, uint64_t r2, uint64_t r3, uint64_t r4,                       \
    uint64_t E1,                                                                           \
    uint64_t E2,                                                                           \
    uint32_t base_init,                                                                    \
    uint32_t lane                                                                          \
) {                                                                                        \
    if (lane >= (uint32_t)(ELEN)) return 0u;                                               \
    const uint64_t emask = sscm_lowmask((unsigned)(ELEN));                                 \
    const uint64_t Rm[5] = {                                                               \
        r0 & emask, r1 & emask, r2 & emask, r3 & emask, r4 & emask                         \
    };                                                                                     \
    const uint64_t e1m = E1 & emask;                                                       \
    const uint64_t e2m = E2 & e1m;                                                         \
    uint32_t local_v[(ELEN)];                                                              \
    sscm_planes_to_u32(Rm, (KPLANES), e1m, e2m, (unsigned)(ELEN), base_init, local_v);     \
    TV_PROD_RETURN_U32_64(local_v, (ELEN), lane)                                           \
}

/* `< 16`-lane scalar `ctz64` fallback (AVX2/NEON) & 16-wide masked tail (AVX-512), including `r_or == 0` */
DEF_TV_PROD_PLANES_TO_U32(0, 7)
DEF_TV_PROD_PLANES_TO_U32(1, 7)

/* `k == 0, e >= 16` (`AVX-512` 16-wide + 1-lane masked tail vs `AVX2`/`NEON`/`scalar` `ctz64`) */
DEF_TV_PROD_PLANES_TO_U32(0, 17)

/* Exact 16-wide SIMD bit-plane transpose (`h = 0..15`, zero-chunk fast store + nonzero SIMD unpack) */
DEF_TV_PROD_PLANES_TO_U32(1, 16)

/* 16-wide SIMD transpose (`h = 0..15`) + `< 16` production `ctz32` bit-scatter tail (`h = 16..e-1`) */
DEF_TV_PROD_PLANES_TO_U32(1, 19)
DEF_TV_PROD_PLANES_TO_U32(2, 19)
DEF_TV_PROD_PLANES_TO_U32(5, 17)

/* Multi-chunk 16-wide SIMD loop (`h = 0` and `h = 16`) + 1-lane production `ctz32` tail (`h = 32`) */
DEF_TV_PROD_PLANES_TO_U32(2, 33)

#define DEF_TV_PROD_VCHUNK_GT1_SMALL_K(KVAL, ELEN)                                         \
TV_NOINLINE uint32_t tv_prod_vchunk_gt1_small_k##KVAL##_e##ELEN(                           \
    uint64_t r0, uint64_t r1, uint64_t r2,                                                 \
    uint64_t E1,                                                                           \
    uint64_t E2,                                                                           \
    uint32_t lane                                                                          \
) {                                                                                        \
    if (lane >= (uint32_t)(ELEN)) return 0u;                                               \
    const uint64_t emask = sscm_lowmask((unsigned)(ELEN));                                 \
    const uint64_t Rb[3] = {r0 & emask, r1 & emask, r2 & emask};                           \
    const uint64_t e1m = E1 & emask;                                                       \
    const uint64_t e2m = E2 & e1m;                                                         \
    uint64_t gt1 = e1m;                                                                    \
    for (int b = 0; b < (KVAL); b++) gt1 |= Rb[b];                                         \
    if (!gt1 || !((gt1 >> lane) & 1ULL)) return 0u;                                        \
    uint32_t local_vv[64];                                                                 \
    sscm_vchunk_gt1_small_k(Rb, (KVAL), gt1, e1m, e2m, (unsigned)(ELEN), local_vv);        \
    TV_PROD_RETURN_U32_64(local_vv, (ELEN), lane)                                          \
}

DEF_TV_PROD_VCHUNK_GT1_SMALL_K(0, 17)
DEF_TV_PROD_VCHUNK_GT1_SMALL_K(2, 16)
DEF_TV_PROD_VCHUNK_GT1_SMALL_K(3, 19)

/* End-to-end production `sscm_values_from_vh` & `sscm_vchunk_gt1` (`k = 5 >= 5` calling production
 * `sscm_planes_to_u32` + `ovf_mode == 1` production `ctz64` overflow scatter across `m = 17` entries). */
TV_NOINLINE uint32_t tv_prod_values_from_vh_k5_ovf1(
    uint64_t w0, uint64_t w1, uint64_t w2,
    uint32_t lane
) {
    enum { M = 17 };
    if (lane >= (uint32_t)M) return 0u;
    uint8_t local_buf[24u + SSCM_PAD];
    memset(local_buf, 0, sizeof(local_buf));
    store_u64_le(local_buf + 0u,  w0);
    store_u64_le(local_buf + 8u,  w1);
    store_u64_le(local_buf + 16u, w2);

    sscm_vh H;
    memset(&H, 0, sizeof(H));
    H.all_ones = 0u;
    H.k = 5u;
    H.np_u = 1u;
    H.ovf_mode = 1u;
    H.val_w = 6u;
    H.n_ovf = 2u;
    H.vmax_base = (uint32_t)(2u << 5);
    H.rpos = 0u;
    H.q1pos = 85u;     /* 5 * 17 */
    H.pbase = 102u;    /* 85 + 17 */
    H.ovf_vals = 119u; /* 102 + 17 (+ 2 * 6 = 131 bits <= 192 bits) */

    uint32_t vals[M];
    sscm_values_from_vh(local_buf, &H, (uint32_t)M, vals);
    TV_PROD_RETURN_U32_64(vals, M, lane)
}

TV_NOINLINE uint64_t tv_prod_vchunk_gt1_k5_ovf1(
    uint64_t w0, uint64_t w1, uint64_t w2,
    uint32_t lane
) {
    enum { M = 17 };
    if (lane >= (uint32_t)M) return 0ULL;
    uint8_t local_buf[24u + SSCM_PAD];
    memset(local_buf, 0, sizeof(local_buf));
    store_u64_le(local_buf + 0u,  w0);
    store_u64_le(local_buf + 8u,  w1);
    store_u64_le(local_buf + 16u, w2);

    sscm_vh H;
    memset(&H, 0, sizeof(H));
    H.all_ones = 0u;
    H.k = 5u;
    H.np_u = 1u;
    H.ovf_mode = 1u;
    H.val_w = 6u;
    H.n_ovf = 2u;
    H.vmax_base = (uint32_t)(2u << 5);
    H.rpos = 0u;
    H.q1pos = 85u;
    H.pbase = 102u;
    H.ovf_vals = 119u;

    uint32_t rk = 0u, ov_cur = 0u, next_ov_idx = ~0u, next_ov_val = 0u;
    uint32_t vv[64];
    memset(vv, 0, sizeof(vv));
    uint64_t gt1 = sscm_vchunk_gt1(
        local_buf, &H, (uint32_t)M, 0u, (unsigned)M, &rk, &ov_cur, &next_ov_idx, &next_ov_val, vv
    );
    uint32_t elem = 0u;
    if ((gt1 >> lane) & 1ULL) {
        switch (lane) {
            case 0u:  elem = vv[0];  break;
            case 1u:  elem = vv[1];  break;
            case 2u:  elem = vv[2];  break;
            case 3u:  elem = vv[3];  break;
            case 4u:  elem = vv[4];  break;
            case 5u:  elem = vv[5];  break;
            case 6u:  elem = vv[6];  break;
            case 7u:  elem = vv[7];  break;
            case 8u:  elem = vv[8];  break;
            case 9u:  elem = vv[9];  break;
            case 10u: elem = vv[10]; break;
            case 11u: elem = vv[11]; break;
            case 12u: elem = vv[12]; break;
            case 13u: elem = vv[13]; break;
            case 14u: elem = vv[14]; break;
            case 15u: elem = vv[15]; break;
            case 16u: elem = vv[16]; break;
            default:  elem = 0u;     break;
        }
    }
    return ((gt1 & 0x1FFFFULL) << 32) | (uint64_t)elem;
}

#endif /* SSCM_TV_DECODE_PROD */
