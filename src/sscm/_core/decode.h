/* decode.h: Memory-safe grid-row chunk & tile decoders ({0: Bitmap-64, 1: Present SEF-64,
   2: Absent SEF-64}, k <= 22 transposed planes + dual-mode sparse/checkpointed-mask overflow value blocks,
   O(log) sub-chunk seeks, and count=1 chunk factoring) across Portable C11, ARM64 NEON, ARM64 SVE/SVE2,
   AVX2+BMI2, and AVX-512 / AVX10.1-512. */
#ifndef SSCM_DECODE_H
#define SSCM_DECODE_H

#include "format.h"
#include "bitio.h"
#include "pool.h"

#if SSCM_SIMD_AVX2 || SSCM_SIMD_AVX512
#include <immintrin.h>
#endif
#if SSCM_SIMD_SVE
#include <arm_sve.h>
#endif
#if SSCM_ARM64_NEON
#if SSCM_MSVC && defined(_M_ARM64)
#include <arm64_neon.h>
#else
#include <arm_neon.h>
#endif
#endif

#if (SSCM_SIMD_AVX2 && !SSCM_SIMD_AVX512) || \
    (SSCM_ARM64_NEON && !SSCM_SIMD_SVE)
/* Shared L1-hot 2 KiB lookup table mapping a byte `b in 0..255` to its ascending set-bit positions `0..7`. */
static const uint8_t sscm_byte_bit_lut[256][8] = {
    {0,0,0,0,0,0,0,0}, {0,0,0,0,0,0,0,0}, {1,0,0,0,0,0,0,0}, {0,1,0,0,0,0,0,0}, {2,0,0,0,0,0,0,0}, {0,2,0,0,0,0,0,0}, {1,2,0,0,0,0,0,0}, {0,1,2,0,0,0,0,0},
    {3,0,0,0,0,0,0,0}, {0,3,0,0,0,0,0,0}, {1,3,0,0,0,0,0,0}, {0,1,3,0,0,0,0,0}, {2,3,0,0,0,0,0,0}, {0,2,3,0,0,0,0,0}, {1,2,3,0,0,0,0,0}, {0,1,2,3,0,0,0,0},
    {4,0,0,0,0,0,0,0}, {0,4,0,0,0,0,0,0}, {1,4,0,0,0,0,0,0}, {0,1,4,0,0,0,0,0}, {2,4,0,0,0,0,0,0}, {0,2,4,0,0,0,0,0}, {1,2,4,0,0,0,0,0}, {0,1,2,4,0,0,0,0},
    {3,4,0,0,0,0,0,0}, {0,3,4,0,0,0,0,0}, {1,3,4,0,0,0,0,0}, {0,1,3,4,0,0,0,0}, {2,3,4,0,0,0,0,0}, {0,2,3,4,0,0,0,0}, {1,2,3,4,0,0,0,0}, {0,1,2,3,4,0,0,0},
    {5,0,0,0,0,0,0,0}, {0,5,0,0,0,0,0,0}, {1,5,0,0,0,0,0,0}, {0,1,5,0,0,0,0,0}, {2,5,0,0,0,0,0,0}, {0,2,5,0,0,0,0,0}, {1,2,5,0,0,0,0,0}, {0,1,2,5,0,0,0,0},
    {3,5,0,0,0,0,0,0}, {0,3,5,0,0,0,0,0}, {1,3,5,0,0,0,0,0}, {0,1,3,5,0,0,0,0}, {2,3,5,0,0,0,0,0}, {0,2,3,5,0,0,0,0}, {1,2,3,5,0,0,0,0}, {0,1,2,3,5,0,0,0},
    {4,5,0,0,0,0,0,0}, {0,4,5,0,0,0,0,0}, {1,4,5,0,0,0,0,0}, {0,1,4,5,0,0,0,0}, {2,4,5,0,0,0,0,0}, {0,2,4,5,0,0,0,0}, {1,2,4,5,0,0,0,0}, {0,1,2,4,5,0,0,0},
    {3,4,5,0,0,0,0,0}, {0,3,4,5,0,0,0,0}, {1,3,4,5,0,0,0,0}, {0,1,3,4,5,0,0,0}, {2,3,4,5,0,0,0,0}, {0,2,3,4,5,0,0,0}, {1,2,3,4,5,0,0,0}, {0,1,2,3,4,5,0,0},
    {6,0,0,0,0,0,0,0}, {0,6,0,0,0,0,0,0}, {1,6,0,0,0,0,0,0}, {0,1,6,0,0,0,0,0}, {2,6,0,0,0,0,0,0}, {0,2,6,0,0,0,0,0}, {1,2,6,0,0,0,0,0}, {0,1,2,6,0,0,0,0},
    {3,6,0,0,0,0,0,0}, {0,3,6,0,0,0,0,0}, {1,3,6,0,0,0,0,0}, {0,1,3,6,0,0,0,0}, {2,3,6,0,0,0,0,0}, {0,2,3,6,0,0,0,0}, {1,2,3,6,0,0,0,0}, {0,1,2,3,6,0,0,0},
    {4,6,0,0,0,0,0,0}, {0,4,6,0,0,0,0,0}, {1,4,6,0,0,0,0,0}, {0,1,4,6,0,0,0,0}, {2,4,6,0,0,0,0,0}, {0,2,4,6,0,0,0,0}, {1,2,4,6,0,0,0,0}, {0,1,2,4,6,0,0,0},
    {3,4,6,0,0,0,0,0}, {0,3,4,6,0,0,0,0}, {1,3,4,6,0,0,0,0}, {0,1,3,4,6,0,0,0}, {2,3,4,6,0,0,0,0}, {0,2,3,4,6,0,0,0}, {1,2,3,4,6,0,0,0}, {0,1,2,3,4,6,0,0},
    {5,6,0,0,0,0,0,0}, {0,5,6,0,0,0,0,0}, {1,5,6,0,0,0,0,0}, {0,1,5,6,0,0,0,0}, {2,5,6,0,0,0,0,0}, {0,2,5,6,0,0,0,0}, {1,2,5,6,0,0,0,0}, {0,1,2,5,6,0,0,0},
    {3,5,6,0,0,0,0,0}, {0,3,5,6,0,0,0,0}, {1,3,5,6,0,0,0,0}, {0,1,3,5,6,0,0,0}, {2,3,5,6,0,0,0,0}, {0,2,3,5,6,0,0,0}, {1,2,3,5,6,0,0,0}, {0,1,2,3,5,6,0,0},
    {4,5,6,0,0,0,0,0}, {0,4,5,6,0,0,0,0}, {1,4,5,6,0,0,0,0}, {0,1,4,5,6,0,0,0}, {2,4,5,6,0,0,0,0}, {0,2,4,5,6,0,0,0}, {1,2,4,5,6,0,0,0}, {0,1,2,4,5,6,0,0},
    {3,4,5,6,0,0,0,0}, {0,3,4,5,6,0,0,0}, {1,3,4,5,6,0,0,0}, {0,1,3,4,5,6,0,0}, {2,3,4,5,6,0,0,0}, {0,2,3,4,5,6,0,0}, {1,2,3,4,5,6,0,0}, {0,1,2,3,4,5,6,0},
    {7,0,0,0,0,0,0,0}, {0,7,0,0,0,0,0,0}, {1,7,0,0,0,0,0,0}, {0,1,7,0,0,0,0,0}, {2,7,0,0,0,0,0,0}, {0,2,7,0,0,0,0,0}, {1,2,7,0,0,0,0,0}, {0,1,2,7,0,0,0,0},
    {3,7,0,0,0,0,0,0}, {0,3,7,0,0,0,0,0}, {1,3,7,0,0,0,0,0}, {0,1,3,7,0,0,0,0}, {2,3,7,0,0,0,0,0}, {0,2,3,7,0,0,0,0}, {1,2,3,7,0,0,0,0}, {0,1,2,3,7,0,0,0},
    {4,7,0,0,0,0,0,0}, {0,4,7,0,0,0,0,0}, {1,4,7,0,0,0,0,0}, {0,1,4,7,0,0,0,0}, {2,4,7,0,0,0,0,0}, {0,2,4,7,0,0,0,0}, {1,2,4,7,0,0,0,0}, {0,1,2,4,7,0,0,0},
    {3,4,7,0,0,0,0,0}, {0,3,4,7,0,0,0,0}, {1,3,4,7,0,0,0,0}, {0,1,3,4,7,0,0,0}, {2,3,4,7,0,0,0,0}, {0,2,3,4,7,0,0,0}, {1,2,3,4,7,0,0,0}, {0,1,2,3,4,7,0,0},
    {5,7,0,0,0,0,0,0}, {0,5,7,0,0,0,0,0}, {1,5,7,0,0,0,0,0}, {0,1,5,7,0,0,0,0}, {2,5,7,0,0,0,0,0}, {0,2,5,7,0,0,0,0}, {1,2,5,7,0,0,0,0}, {0,1,2,5,7,0,0,0},
    {3,5,7,0,0,0,0,0}, {0,3,5,7,0,0,0,0}, {1,3,5,7,0,0,0,0}, {0,1,3,5,7,0,0,0}, {2,3,5,7,0,0,0,0}, {0,2,3,5,7,0,0,0}, {1,2,3,5,7,0,0,0}, {0,1,2,3,5,7,0,0},
    {4,5,7,0,0,0,0,0}, {0,4,5,7,0,0,0,0}, {1,4,5,7,0,0,0,0}, {0,1,4,5,7,0,0,0}, {2,4,5,7,0,0,0,0}, {0,2,4,5,7,0,0,0}, {1,2,4,5,7,0,0,0}, {0,1,2,4,5,7,0,0},
    {3,4,5,7,0,0,0,0}, {0,3,4,5,7,0,0,0}, {1,3,4,5,7,0,0,0}, {0,1,3,4,5,7,0,0}, {2,3,4,5,7,0,0,0}, {0,2,3,4,5,7,0,0}, {1,2,3,4,5,7,0,0}, {0,1,2,3,4,5,7,0},
    {6,7,0,0,0,0,0,0}, {0,6,7,0,0,0,0,0}, {1,6,7,0,0,0,0,0}, {0,1,6,7,0,0,0,0}, {2,6,7,0,0,0,0,0}, {0,2,6,7,0,0,0,0}, {1,2,6,7,0,0,0,0}, {0,1,2,6,7,0,0,0},
    {3,6,7,0,0,0,0,0}, {0,3,6,7,0,0,0,0}, {1,3,6,7,0,0,0,0}, {0,1,3,6,7,0,0,0}, {2,3,6,7,0,0,0,0}, {0,2,3,6,7,0,0,0}, {1,2,3,6,7,0,0,0}, {0,1,2,3,6,7,0,0},
    {4,6,7,0,0,0,0,0}, {0,4,6,7,0,0,0,0}, {1,4,6,7,0,0,0,0}, {0,1,4,6,7,0,0,0}, {2,4,6,7,0,0,0,0}, {0,2,4,6,7,0,0,0}, {1,2,4,6,7,0,0,0}, {0,1,2,4,6,7,0,0},
    {3,4,6,7,0,0,0,0}, {0,3,4,6,7,0,0,0}, {1,3,4,6,7,0,0,0}, {0,1,3,4,6,7,0,0}, {2,3,4,6,7,0,0,0}, {0,2,3,4,6,7,0,0}, {1,2,3,4,6,7,0,0}, {0,1,2,3,4,6,7,0},
    {5,6,7,0,0,0,0,0}, {0,5,6,7,0,0,0,0}, {1,5,6,7,0,0,0,0}, {0,1,5,6,7,0,0,0}, {2,5,6,7,0,0,0,0}, {0,2,5,6,7,0,0,0}, {1,2,5,6,7,0,0,0}, {0,1,2,5,6,7,0,0},
    {3,5,6,7,0,0,0,0}, {0,3,5,6,7,0,0,0}, {1,3,5,6,7,0,0,0}, {0,1,3,5,6,7,0,0}, {2,3,5,6,7,0,0,0}, {0,2,3,5,6,7,0,0}, {1,2,3,5,6,7,0,0}, {0,1,2,3,5,6,7,0},
    {4,5,6,7,0,0,0,0}, {0,4,5,6,7,0,0,0}, {1,4,5,6,7,0,0,0}, {0,1,4,5,6,7,0,0}, {2,4,5,6,7,0,0,0}, {0,2,4,5,6,7,0,0}, {1,2,4,5,6,7,0,0}, {0,1,2,4,5,6,7,0},
    {3,4,5,6,7,0,0,0}, {0,3,4,5,6,7,0,0}, {1,3,4,5,6,7,0,0}, {0,1,3,4,5,6,7,0}, {2,3,4,5,6,7,0,0}, {0,2,3,4,5,6,7,0}, {1,2,3,4,5,6,7,0}, {0,1,2,3,4,5,6,7}
};

static const uint8_t sscm_byte_pop_lut[256] = {
    0,1,1,2,1,2,2,3,1,2,2,3,2,3,3,4, 1,2,2,3,2,3,3,4,2,3,3,4,3,4,4,5,
    1,2,2,3,2,3,3,4,2,3,3,4,3,4,4,5, 2,3,3,4,3,4,4,5,3,4,4,5,4,5,5,6,
    1,2,2,3,2,3,3,4,2,3,3,4,3,4,4,5, 2,3,3,4,3,4,4,5,3,4,4,5,4,5,5,6,
    2,3,3,4,3,4,4,5,3,4,4,5,4,5,5,6, 3,4,4,5,4,5,5,6,4,5,5,6,5,6,6,7,
    1,2,2,3,2,3,3,4,2,3,3,4,3,4,4,5, 2,3,3,4,3,4,4,5,3,4,4,5,4,5,5,6,
    2,3,3,4,3,4,4,5,3,4,4,5,4,5,5,6, 3,4,4,5,4,5,5,6,4,5,5,6,5,6,6,7,
    2,3,3,4,3,4,4,5,3,4,4,5,4,5,5,6, 3,4,4,5,4,5,5,6,4,5,5,6,5,6,6,7,
    3,4,4,5,4,5,5,6,4,5,5,6,5,6,6,7, 4,5,5,6,5,6,6,7,5,6,6,7,6,7,7,8
};
#endif

/* Emit contiguous ascending run `[base, base + n)` into `dst[0..n)` using 16-wide / 8-wide / SVE iota stores. */
SSCM_INLINE void sscm_emit_iota_u32(uint32_t *SSCM_RESTRICT dst, uint32_t base, uint32_t n) {
    uint32_t t = 0u;
#if SSCM_SIMD_AVX512
    const __m512i iota16 = _mm512_setr_epi32(0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15);
    if (n >= 16u) {
        __m512i vcur = _mm512_add_epi32(iota16, _mm512_set1_epi32((int)base));
        const __m512i vstep = _mm512_set1_epi32(16);
        for (; t + 16u <= n; t += 16u) {
            _mm512_storeu_si512((void *)(dst + t), vcur);
            vcur = _mm512_add_epi32(vcur, vstep);
        }
    }
    if (t < n) {
        __mmask16 mk = (__mmask16)sscm_lowmask(n - t);
        _mm512_mask_storeu_epi32((void *)(dst + t), mk, _mm512_add_epi32(iota16, _mm512_set1_epi32((int)(base + t))));
        return;
    }
#elif SSCM_SIMD_SVE
    const uint32_t vl = (uint32_t)svcntw();
    while (t < n) {
        svbool_t pg = svwhilelt_b32_u32(t, n);
        svst1_u32(pg, dst + t, svindex_u32(base + t, 1u));
        t += vl;
    }
    return;
#elif SSCM_SIMD_AVX2
    if (n >= 8u) {
        const __m256i iota8 = _mm256_setr_epi32(0, 1, 2, 3, 4, 5, 6, 7);
        __m256i vcur = _mm256_add_epi32(iota8, _mm256_set1_epi32((int)base));
        const __m256i vstep = _mm256_set1_epi32(8);
        for (; t + 8u <= n; t += 8u) {
            _mm256_storeu_si256((__m256i *)(dst + t), vcur);
            vcur = _mm256_add_epi32(vcur, vstep);
        }
    }
#elif SSCM_ARM64_NEON
    if (n >= 4u) {
        static const uint32_t iota_arr[8] = {0u, 1u, 2u, 3u, 4u, 5u, 6u, 7u};
        uint32x4_t v0 = vaddq_u32(vld1q_u32(iota_arr), vdupq_n_u32(base));
        uint32x4_t v1 = vaddq_u32(vld1q_u32(iota_arr + 4), vdupq_n_u32(base));
        const uint32x4_t vstep8 = vdupq_n_u32(8u);
        for (; t + 8u <= n; t += 8u) {
            vst1q_u32(dst + t, v0);
            vst1q_u32(dst + t + 4u, v1);
            v0 = vaddq_u32(v0, vstep8);
            v1 = vaddq_u32(v1, vstep8);
        }
        if (t + 4u <= n) {
            vst1q_u32(dst + t, v0);
            t += 4u;
        }
    }
#endif
    for (; t < n; t++) dst[t] = base + t;
}

/* Carve aligned worker buffers from persistent `sscm_arena` (`pool.h` forward declaration). */
static int sscm_scratch_carve(sscm_arena *a, const sscm_scratch_spec *spec, sscm_scratch *s) {
    uint32_t B = spec->tile_buf ? spec->tile_buf : 256u;
#ifdef __CPROVER__
    if (B < 32u) B = 32u;
    size_t qw = (B == 32u) ? 5u : ((size_t)(B + 63u) / 64u + 4u);
    size_t b_ext = (spec->extra_bytes + 63u) & ~(size_t)63u;
    size_t alloc_ext = (b_ext <= 256u) ? 256u : ((b_ext <= 1024u) ? 1024u : b_ext);
    sscm_arena_free(a);
    a->c_ids = (uint32_t *)malloc((size_t)B * sizeof(uint32_t));
    a->c_vals = (uint32_t *)malloc((size_t)B * sizeof(uint32_t));
    a->c_aux = (uint32_t *)malloc((size_t)B * sizeof(uint32_t));
    a->c_x = (uint32_t *)malloc((size_t)B * sizeof(uint32_t));
    a->c_qbm = (uint64_t *)malloc(qw * sizeof(uint64_t));
    a->c_kr = (uint64_t *)malloc(qw * sizeof(uint64_t));
    a->c_extra = b_ext ? (double *)malloc(alloc_ext) : NULL;
    s->ids = a->c_ids;
    s->vals = a->c_vals;
    s->aux = a->c_aux;
    s->x = a->c_x;
    s->qbm = a->c_qbm;
    s->kr = a->c_kr;
    s->extra = (void *)a->c_extra;
    s->qw = qw;
    return SSCM_OK;
#else
    size_t qw = (size_t)(B + 63u) / 64u + 4u;
    size_t b_u32 = (((size_t)B * sizeof(uint32_t)) + 63u) & ~(size_t)63u;
    size_t b_u64 = ((qw * sizeof(uint64_t)) + 63u) & ~(size_t)63u;
    size_t b_ext = (spec->extra_bytes + 63u) & ~(size_t)63u;
    size_t total = 4u * b_u32 + 2u * b_u64 + b_ext + 64u;
    if (sscm_arena_reserve(a, total) != 0) return SSCM_ENOMEM;
    char *p = sscm_align_ptr64(a->p);
    s->ids = (uint32_t *)p;   p += b_u32;
    s->vals = (uint32_t *)p;  p += b_u32;
    s->aux = (uint32_t *)p;   p += b_u32;
    s->x = (uint32_t *)p;     p += b_u32;
    s->qbm = (uint64_t *)p;   p += b_u64;
    s->kr = (uint64_t *)p;    p += b_u64;
    s->extra = b_ext ? (void *)p : NULL;
    s->qw = qw;
    return SSCM_OK;
#endif
}

#if defined(__CPROVER__) && defined(SSCM_VERIFY_ORACLE_TILE_CONTRACT)
/* Compositional direct-array tile-contract tables for Phase-7 in-memory compute proofs (`Suites 9 & 10`)
 * and `Suite 8` view/materialization algebra proofs. Encodes `(slot, gr, s)` directly in `tile_pos[s]`
 * (`(slot << 15) | (gr << 12) | (s << 8)`), completely eliminating byte-addressed pointer dereference /
 * `byte_extract` trees while preserving 100% observational equivalence to real `SSCMDAT` bitstreams
 * (proved by Phase-3 `Suites 1, 3, 4, 5, 6` and `Suite 8` `harness_tile_contract_bridge`). */
#define SSCM_VREC_SLOTS 1u
#define SSCM_VREC_MAX_GR 8u
#define SSCM_VREC_MAX_S 4u
#define SSCM_VREC_MAX_M 16u
#define SSCM_VREC_TSLOT(sl, gr, s) ((((unsigned)(sl) & 0u) << 5) | (((unsigned)(gr) & 7u) << 2) | ((unsigned)(s) & 3u))
#define SSCM_VREC_ESLOT(sl, gr, s, j) ((SSCM_VREC_TSLOT((sl), (gr), (s)) << 4) | ((unsigned)(j) & 15u))

/* Compact 512-entry O(1) SMT array tables (`> 64` so CBMC models `ids`/`vals` as native SMT Arrays,
 * havoced per store so `goto_symex` starts from a 1-node array symbol rather than a 4,096-element literal). */
static unsigned g_sscm_vrec_seq = 0u;
static uint64_t g_sscm_vrec_mask[8];
static uint32_t g_sscm_vrec_nnz[32];
static uint8_t  g_sscm_vrec_tag[32];
static uint8_t  g_sscm_vrec_ones[32];
static uint32_t g_sscm_vrec_ids[512];
static uint32_t g_sscm_vrec_vals[512];

static inline uint32_t sscm_vrec_seek_many(
    size_t tile_pos, uint32_t m, uint32_t U,
    const uint32_t *want_ids, int nw, int need_aux,
    uint32_t *out_ranks, uint32_t *out_widx, size_t *vpos_out, uint32_t *m_out
) {
    if (m_out) *m_out = m;
    if (nw <= 0 || m == 0u || m > U) return 0u;
    unsigned sl = 0u;
    unsigned gr = (unsigned)((tile_pos >> 12) & 7u);
    unsigned s  = (unsigned)((tile_pos >> 8) & 3u);
    unsigned ebase = SSCM_VREC_ESLOT(sl, gr, s, 0u);
    if (vpos_out && need_aux) *vpos_out = tile_pos;
    uint32_t j = 0u, nf = 0u;
    for (int w = 0; w < nw; w++) {
        uint32_t target = want_ids[w];
        while (j < m && g_sscm_vrec_ids[ebase + j] < target) j++;
        if (j < m && g_sscm_vrec_ids[ebase + j] == target) {
            if (out_ranks && need_aux) out_ranks[nf] = j;
            out_widx[nf] = (uint32_t)w;
            nf++;
            j++;
        }
    }
    return nf;
}
#endif

/* Parsed Zone-0 directory for one horizontal grid row */
typedef struct {
    uint64_t tile_mask;                     /* bit t == 1 iff tile t is active */
    uint32_t tile_nnz[SSCM_MAX_GRID_COLS];  /* 1 <= tile_nnz[t] <= U_t */
    uint8_t tag[SSCM_MAX_GRID_COLS];        /* SSCM_TAG_{BITMAP64=0, SEF64=1, ABSEF64=2} */
    uint32_t tile_pos[SSCM_MAX_GRID_COLS];  /* payload start bit offset from grid-row byte 0 */
    uint32_t tile_end[SSCM_MAX_GRID_COLS];  /* payload end bit offset from grid-row byte 0 */
    uint32_t end_bit;                       /* total bits before 0..7 byte-alignment pad */
    uint8_t corrupt;                        /* 1 iff header/bounds invariant violated */
} sscm_rec;

SSCM_INLINE void sscm_rbo_pair(const sscm_store *St, int64_t r, uint64_t *b0_out, uint64_t *b1_out);

/* Open grid-row chunk `gr` (`0 <= gr < St->grid_rows`), skipping Zone-0 parse completely if empty
   or disjoint from `want_mask`. Reads all `n_act = popcount64(mask)` 1-bit tags in a single 64-bit load and
   maps each active tile tag branchlessly via `tbit + (tbit & (2*m > U))`. */
SSCM_INLINE const uint8_t *sscm_rec_open_impl(
    const sscm_store *St, int64_t gr, uint64_t want_mask, unsigned th_shift, sscm_rec *R
) {
#if defined(__CPROVER__) && defined(SSCM_VERIFY_ORACLE_TILE_CONTRACT)
    {
        const uint8_t *buf = St->data;
        (void)th_shift;
        R->corrupt = 0;
        if (St->L.grid_cols <= 0 || gr < 0 || gr >= St->grid_rows || gr >= (int64_t)SSCM_VREC_MAX_GR) {
            R->tile_mask = 0ULL;
            R->end_bit = 0u;
            return buf;
        }
        unsigned sl = 0u;
        unsigned ugr = (unsigned)gr;
        uint64_t mask = g_sscm_vrec_mask[ugr & 7u];
        if (!(mask & want_mask)) {
            R->tile_mask = 0ULL;
            R->end_bit = 0u;
            return buf;
        }
        R->tile_mask = mask;
        const int S = St->L.grid_cols;
        uint32_t base_p = (ugr << 12);
        for (int s = 0; s < S; s++) {
            if ((mask >> s) & 1ULL) {
                unsigned ts = SSCM_VREC_TSLOT(sl, ugr, s);
#ifndef SSCM_CBMC_COVER_PASS
                __CPROVER_assert(g_sscm_vrec_nnz[ts] <= 15u, "cbmc tile_contract nnz <= 15");
#endif
                R->tile_nnz[s] = g_sscm_vrec_nnz[ts] & 15u;
                R->tag[s] = g_sscm_vrec_tag[ts];
                R->tile_pos[s] = base_p | ((uint32_t)s << 8);
                R->tile_end[s] = R->tile_pos[s] + 128u;
            }
        }
        R->end_bit = base_p | ((uint32_t)S << 8);
        return buf;
    }
#else
    uint64_t b0, b1;
    sscm_rbo_pair(St, gr, &b0, &b1);
    const uint8_t *buf = St->data + b0;
    R->corrupt = 0;
    if (b0 >= b1 || St->L.grid_cols <= 0) {
        R->tile_mask = 0ULL;
        R->end_bit = 0u;
        return buf;
    }
    const sscm_layout *L = &St->L;
    const int S = L->grid_cols;
    const size_t rec_bits = (size_t)(b1 - b0) * 8u;
    if ((size_t)S > rec_bits) {
        R->tile_mask = 0ULL;
        R->end_bit = 0u;
        R->corrupt = 1;
        return buf;
    }
    uint64_t mask = sscm_get_bits(buf, 0, (unsigned)S);
    if (mask == 0ULL) {
        R->tile_mask = 0ULL;
        R->end_bit = 0u;
        R->corrupt = 1;
        return buf;
    }
    if (!(mask & want_mask)) {
        R->tile_mask = 0ULL;
        R->end_bit = 0u;
        return buf;
    }
    R->tile_mask = mask;

    const unsigned n_act = (unsigned)popcount64(mask);
    if ((size_t)n_act > rec_bits - (size_t)S) {
        R->tile_mask = 0ULL;
        R->end_bit = 0u;
        R->corrupt = 1;
        return buf;
    }
    const uint64_t tag_bits = sscm_get_bits(buf, (size_t)S, n_act);
    size_t p = (size_t)S + (size_t)n_act;

    unsigned j_act = 0u;
    for (uint64_t mk = mask; mk; mk &= mk - 1ULL) {
        int s = ctz64(mk);
        unsigned wm = L->wm[s];
        unsigned wl = L->wl[s];
        size_t hdr_bits = (size_t)wm + (size_t)wl;
        if (hdr_bits > rec_bits - p) {
            R->tile_mask = 0ULL;
            R->end_bit = 0u;
            R->corrupt = 1;
            return buf;
        }
        uint32_t ms, Ls;
        if (wm + wl <= 56u) {
            uint64_t ml = sscm_get_bits(buf, p, wm + wl);
            p += wm + wl;
            ms = wm ? ((uint32_t)(ml & sscm_lowmask(wm)) + 1u) : 1u;
            Ls = (uint32_t)((ml >> wm) & sscm_lowmask(wl));
        } else {
            ms = wm ? ((uint32_t)sscm_get_bits(buf, p, wm) + 1u) : 1u;
            p += wm;
            Ls = (uint32_t)sscm_get_bits(buf, p, wl);
            p += wl;
        }
        uint32_t Us = (uint32_t)(L->col_cuts[s + 1] - L->col_cuts[s]) << th_shift;
        if (ms == 0u || ms > Us || ms > St->max_grid_row_nnz) {
            R->tile_mask = 0ULL;
            R->end_bit = 0u;
            R->corrupt = 1;
            return buf;
        }
        R->tile_nnz[s] = ms;
        R->tile_pos[s] = Ls;
        unsigned tbit = (unsigned)((tag_bits >> j_act) & 1ULL);
        j_act++;
        R->tag[s] = (uint8_t)(tbit + (tbit & (unsigned)(2ULL * (uint64_t)ms > (uint64_t)Us)));
    }

    size_t cur = p;
    for (uint64_t mk = mask; mk; mk &= mk - 1ULL) {
        int s = ctz64(mk);
        uint32_t Ls = R->tile_pos[s];
        if ((size_t)Ls > rec_bits - cur) {
            R->tile_mask = 0ULL;
            R->end_bit = 0u;
            R->corrupt = 1;
            return buf;
        }
        R->tile_pos[s] = (uint32_t)cur;
        cur += Ls;
        R->tile_end[s] = (uint32_t)cur;
    }
    R->end_bit = (uint32_t)cur;
    return buf;
#endif
}

SSCM_INLINE const uint8_t *sscm_rec_open_mask(const sscm_store *St, int64_t r, uint64_t want_mask, sscm_rec *R) {
    return sscm_rec_open_impl(St, r, want_mask, 0u, R);
}

SSCM_INLINE const uint8_t *sscm_rec_open(const sscm_store *St, int64_t r, sscm_rec *R) {
    return sscm_rec_open_mask(St, r, ~0ULL, R);
}

/* ---------------------------------------------------------------- Strict-EF-64 (`SEF-64`) */

/* Vectorized `l`-bit low-stream unpacker (`AVX2` 8-wide, `ARM64 NEON` 2x4-wide, 4x/2x/1x scalar fallback). */
static inline void sscm_ef_unpack_low(const uint8_t *buf, size_t low_pos, uint32_t cnt, int l, uint32_t *out) {
    if (cnt == 0u) return;
    if (l <= 0) {
#ifdef __CPROVER__
        for (uint32_t z_i = 0u; z_i < cnt; z_i++) out[z_i] = 0u;
#else
        memset(out, 0, sizeof(uint32_t) * (size_t)cnt);
#endif
        return;
    }
    uint32_t t = 0u;
    const uint32_t lmask = (uint32_t)sscm_lowmask((unsigned)l);
#if SSCM_SIMD_AVX2
    if (l <= 8 && cnt >= 8u) {
        const __m256i vshift = _mm256_setr_epi32(0, l, 2 * l, 3 * l, 0, l, 2 * l, 3 * l);
        const __m256i vmask = _mm256_set1_epi32((int)lmask);
        for (; t + 8u <= cnt; t += 8u) {
            uint64_t rw = sscm_get_bits(buf, low_pos + (size_t)t * (size_t)l, (unsigned)(8 * l));
            uint32_t w0 = (uint32_t)rw;
            uint32_t w1 = (uint32_t)(rw >> (4 * l));
            __m256i raw = _mm256_inserti128_si256(_mm256_castsi128_si256(_mm_set1_epi32((int)w0)),
                                                  _mm_set1_epi32((int)w1), 1);
            __m256i lv = _mm256_and_si256(_mm256_srlv_epi32(raw, vshift), vmask);
            _mm256_storeu_si256((__m256i *)(out + t), lv);
        }
    } else if (l <= 16 && cnt >= 8u) {
        const __m256i vshift = _mm256_setr_epi32(0, l, 0, l, 0, l, 0, l);
        const __m256i vmask = _mm256_set1_epi32((int)lmask);
        for (; t + 8u <= cnt; t += 8u) {
            uint64_t rw0 = sscm_get_bits(buf, low_pos + (size_t)t * (size_t)l, (unsigned)(4 * l));
            uint64_t rw1 = sscm_get_bits(buf, low_pos + (size_t)(t + 4u) * (size_t)l, (unsigned)(4 * l));
            int w00 = (int)(uint32_t)rw0, w01 = (int)(uint32_t)(rw0 >> (2 * l));
            int w10 = (int)(uint32_t)rw1, w11 = (int)(uint32_t)(rw1 >> (2 * l));
            __m256i raw = _mm256_setr_epi32(w00, w00, w01, w01, w10, w10, w11, w11);
            __m256i lv = _mm256_and_si256(_mm256_srlv_epi32(raw, vshift), vmask);
            _mm256_storeu_si256((__m256i *)(out + t), lv);
        }
    }
#elif SSCM_ARM64_NEON
    if (l <= 8 && cnt >= 4u) {
        const int32_t sh_arr[4] = {0, -l, -2 * l, -3 * l};
        const int32x4_t vshift = vld1q_s32(sh_arr);
        const uint32x4_t vmask = vdupq_n_u32(lmask);
        for (; t + 8u <= cnt; t += 8u) {
            uint64_t rw = sscm_get_bits(buf, low_pos + (size_t)t * (size_t)l, (unsigned)(8 * l));
            uint32_t w0 = (uint32_t)rw;
            uint32_t w1 = (uint32_t)(rw >> (4 * l));
            uint32x4_t lv0 = vandq_u32(vshlq_u32(vdupq_n_u32(w0), vshift), vmask);
            uint32x4_t lv1 = vandq_u32(vshlq_u32(vdupq_n_u32(w1), vshift), vmask);
            vst1q_u32(out + t, lv0);
            vst1q_u32(out + t + 4u, lv1);
        }
        if (t + 4u <= cnt) {
            uint32_t w0 = (uint32_t)sscm_get_bits(buf, low_pos + (size_t)t * (size_t)l, (unsigned)(4 * l));
            uint32x4_t lv = vandq_u32(vshlq_u32(vdupq_n_u32(w0), vshift), vmask);
            vst1q_u32(out + t, lv);
            t += 4u;
        }
    } else if (l <= 16 && cnt >= 4u) {
        const int32_t sh_arr[4] = {0, -l, 0, -l};
        const int32x4_t vshift = vld1q_s32(sh_arr);
        const uint32x4_t vmask = vdupq_n_u32(lmask);
        for (; t + 4u <= cnt; t += 4u) {
            uint64_t rw = sscm_get_bits(buf, low_pos + (size_t)t * (size_t)l, (unsigned)(4 * l));
            uint32_t w0 = (uint32_t)rw;
            uint32_t w1 = (uint32_t)(rw >> (2 * l));
            uint32x4_t raw = vcombine_u32(vdup_n_u32(w0), vdup_n_u32(w1));
            vst1q_u32(out + t, vandq_u32(vshlq_u32(raw, vshift), vmask));
        }
    }
#endif
    if (l <= 16) {
        for (; t + 4u <= cnt; t += 4u) {
            uint64_t rw = sscm_get_bits(buf, low_pos + (size_t)t * (size_t)l, (unsigned)(4 * l));
            out[t + 0u] = (uint32_t)rw & lmask;
            out[t + 1u] = (uint32_t)(rw >> l) & lmask;
            out[t + 2u] = (uint32_t)(rw >> (2 * l)) & lmask;
            out[t + 3u] = (uint32_t)(rw >> (3 * l)) & lmask;
        }
    } else if (l <= 28) {
        for (; t + 2u <= cnt; t += 2u) {
            uint64_t rw = sscm_get_bits(buf, low_pos + (size_t)t * (size_t)l, (unsigned)(2 * l));
            out[t + 0u] = (uint32_t)rw & lmask;
            out[t + 1u] = (uint32_t)(rw >> l) & lmask;
        }
    }
    for (; t < cnt; t++) {
        out[t] = (uint32_t)sscm_get_bits(buf, low_pos + (size_t)t * (size_t)l, (unsigned)l);
    }
}

/* Scan unary high bit-array `hp[0..hlen)` of `SEF-64` (`max_hq > 0`, `0 <= l <= 31`) and combine
   with pre-unpacked low bits in `seq[0..k)` (`seq[i] = y[i] + i`), using AVX-512 `vpcompressd`,
   ARM64 SVE `svcompact_u32`, or AVX2 / ARM64 NEON 2 KiB byte-LUT unpacking. */
static inline void sscm_sef_high_scan(const uint8_t *buf, size_t hp, uint64_t hlen, uint32_t k, uint32_t Z,
                                      int l, uint32_t *seq, unsigned *bad_out) {
#if defined(__clang__) && defined(SSCM_VERIFY_DIRECT_PLANES)
#define SSCM_VERIFY_UNROLL  _Pragma("clang loop unroll(full)")
#define SSCM_VERIFY_UNROLL2 _Pragma("clang loop unroll_count(2)")
#define SSCM_VERIFY_UNROLL4 _Pragma("clang loop unroll_count(4)")
#else
#define SSCM_VERIFY_UNROLL
#define SSCM_VERIFY_UNROLL2
#define SSCM_VERIFY_UNROLL4
#endif

    unsigned bad = 0u;
    uint32_t i = 0u;
    uint64_t off = 0ULL;
    const uint32_t max_hq = Z >> l;
#if SSCM_SIMD_AVX512
    const __m512i iota = _mm512_setr_epi32(0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15);
    const __m512i vZ = _mm512_set1_epi32((int)Z);
    const __m512i vMaxHq = _mm512_set1_epi32((int)max_hq);
    SSCM_VERIFY_UNROLL2 for (; off < hlen && i < k; off += 64ULL) {
        unsigned nb = hlen - off < 64ULL ? (unsigned)(hlen - off) : 64u;
        uint64_t w = sscm_get_bits(buf, hp + (size_t)off, nb);
        if (!w) continue;
        uint32_t c1 = (uint32_t)popcount64(w);
        if (i + c1 <= k && (off + 64ULL) <= 0x7FFFFFFFULL) {
            uint64_t x = w;
            SSCM_VERIFY_UNROLL4 for (int h = 0; h < 4 && x; h++, x >>= 16) {
                __mmask16 km = (__mmask16)(x & 0xFFFFu);
                if (!km) continue;
                unsigned cnt16 = (unsigned)popcount32((uint32_t)km);
                __mmask16 lmk = (__mmask16)((1u << cnt16) - 1u);
                __m512i vp = _mm512_maskz_compress_epi32(
                    km, _mm512_add_epi32(iota, _mm512_set1_epi32((int)((uint32_t)off + 16u * (uint32_t)h))));
                __m512i vi = _mm512_add_epi32(iota, _mm512_set1_epi32((int)i));
                __mmask16 under = _mm512_mask_cmplt_epu32_mask(lmk, vp, vi);
                __m512i vhq = _mm512_sub_epi32(vp, vi);
                __mmask16 over_hq = _mm512_mask_cmpgt_epu32_mask(lmk, vhq, vMaxHq);
                __m512i vlo = _mm512_maskz_loadu_epi32(lmk, seq + i);
                __m512i vy = _mm512_or_si512(_mm512_slli_epi32(vhq, (unsigned)l), vlo);
                __mmask16 over_y = _mm512_mask_cmpgt_epu32_mask(lmk, vy, vZ);
                __mmask16 clamp_m = under | over_hq | over_y;
                if (clamp_m) {
                    bad = 1u;
                    vy = _mm512_mask_mov_epi32(vy, clamp_m, vZ);
                }
                _mm512_mask_storeu_epi32(seq + i, lmk, _mm512_add_epi32(vy, vi));
                i += cnt16;
            }
            continue;
        }
        while (w && i < k) {
            uint64_t p = off + (uint64_t)ctz64(w);
            uint64_t hq = (p >= (uint64_t)i) ? (p - (uint64_t)i) : ((uint64_t)max_hq + 1ULL);
            uint64_t y64 = (hq <= (uint64_t)max_hq) ? ((uint64_t)seq[i] | (hq << l)) : ((uint64_t)Z + 1ULL);
            if (y64 > (uint64_t)Z) { y64 = (uint64_t)Z; bad = 1u; }
            seq[i] = (uint32_t)y64 + i;
            i++;
            w &= w - 1ULL;
        }
        if (w) bad = 1u;
    }
    for (uint32_t t = 1u; t < i; t++) {
        if (seq[t] <= seq[t - 1u]) { bad = 1u; break; }
    }
#elif SSCM_SIMD_SVE
    uint32_t step = (uint32_t)svcntw();
    if (step > 32u) step = 32u;
    const svbool_t pg = svwhilelt_b32_u32(0u, step);
    const svuint32_t idx = svindex_u32(0u, 1u);
    const svuint32_t bit = svlsl_u32_x(pg, svdup_n_u32(1u), idx);
    const svuint32_t vZ = svdup_n_u32(Z);
    const svuint32_t vMaxHq = svdup_n_u32(max_hq);
    const svuint32_t vsh_l = svdup_n_u32((uint32_t)l);
    const uint32_t step_mask = (step == 32u) ? ~0u : ((1u << step) - 1u);
    for (; off < hlen && i < k; off += 64ULL) {
        unsigned nb = hlen - off < 64ULL ? (unsigned)(hlen - off) : 64u;
        uint64_t w = sscm_get_bits(buf, hp + (size_t)off, nb);
        if (!w) continue;
        uint32_t c1 = (uint32_t)popcount64(w);
        if (i + c1 <= k && (off + 64ULL) <= 0x7FFFFFFFULL) {
            for (uint32_t bit_off = 0u; bit_off < 64u && (w >> bit_off); bit_off += step) {
                uint32_t sub_w = ((uint32_t)(w >> bit_off)) & step_mask;
                if (!sub_w) continue;
                svbool_t mask = svcmpne_n_u32(pg, svand_u32_x(pg, svdup_n_u32(sub_w), bit), 0u);
                uint32_t cnt = (uint32_t)svcntp_b32(pg, mask);
                svbool_t lmk = svwhilelt_b32_u32(0u, cnt);
                svuint32_t vp = svcompact_u32(mask, svadd_n_u32_x(pg, idx, (uint32_t)off + bit_off));
                svuint32_t vi = svadd_n_u32_x(lmk, idx, i);
                svbool_t under = svcmplt_u32(lmk, vp, vi);
                svuint32_t vhq = svsub_u32_x(lmk, vp, vi);
                svbool_t over_hq = svcmpgt_u32(lmk, vhq, vMaxHq);
                svuint32_t vlo = svld1_u32(lmk, seq + i);
                svuint32_t vy = svorr_u32_x(lmk, svlsl_u32_x(lmk, vhq, vsh_l), vlo);
                svbool_t over_y = svcmpgt_u32(lmk, vy, vZ);
                svbool_t clamp_m = svorr_b_z(lmk, svorr_b_z(lmk, under, over_hq), over_y);
                if (svptest_any(lmk, clamp_m)) {
                    bad = 1u;
                    vy = svsel_u32(clamp_m, vZ, vy);
                }
                svst1_u32(lmk, seq + i, svadd_u32_x(lmk, vy, vi));
                i += cnt;
            }
            continue;
        }
        while (w && i < k) {
            uint64_t p = off + (uint64_t)ctz64(w);
            uint64_t hq = (p >= (uint64_t)i) ? (p - (uint64_t)i) : ((uint64_t)max_hq + 1ULL);
            uint64_t y64 = (hq <= (uint64_t)max_hq) ? ((uint64_t)seq[i] | (hq << l)) : ((uint64_t)Z + 1ULL);
            if (y64 > (uint64_t)Z) { y64 = (uint64_t)Z; bad = 1u; }
            seq[i] = (uint32_t)y64 + i;
            i++;
            w &= w - 1ULL;
        }
        if (w) bad = 1u;
    }
    for (uint32_t t = 1u; t < i; t++) {
        if (seq[t] <= seq[t - 1u]) { bad = 1u; break; }
    }
#elif SSCM_SIMD_AVX2
    const __m256i iota8 = _mm256_setr_epi32(0, 1, 2, 3, 4, 5, 6, 7);
    const __m256i vZ = _mm256_set1_epi32((int)Z);
    const __m256i vMaxHq = _mm256_set1_epi32((int)max_hq);
    const __m128i vsh_l = _mm_cvtsi32_si128(l);
    uint32_t pbuf[72];
    SSCM_VERIFY_UNROLL2 for (; off < hlen && i < k; off += 64ULL) {
        unsigned nb = hlen - off < 64ULL ? (unsigned)(hlen - off) : 64u;
        uint64_t w = sscm_get_bits(buf, hp + (size_t)off, nb);
        if (!w) continue;
        uint32_t c1 = (uint32_t)popcount64(w);
        if (c1 >= 8u && i + c1 <= k && (off + 64ULL) <= 0x7FFFFFFFULL && Z <= 0x7FFFFFFFu && k <= 0x7FFFFFFFu) {
            uint32_t np = 0u;
            SSCM_VERIFY_UNROLL for (unsigned b = 0u; b < 64u; b += 8u) {
                uint32_t byte = (uint32_t)((w >> b) & 0xFFu);
                if (!byte) continue;
                __m256i vp_b = _mm256_add_epi32(
                    _mm256_cvtepu8_epi32(_mm_loadl_epi64((const __m128i *)sscm_byte_bit_lut[byte])),
                    _mm256_set1_epi32((int)((uint32_t)off + b)));
                _mm256_storeu_si256((__m256i *)(pbuf + np), vp_b);
                np += sscm_byte_pop_lut[byte];
            }
            uint32_t t = 0u;
            for (; t + 8u <= np; t += 8u, i += 8u) {
                __m256i vp = _mm256_loadu_si256((const __m256i *)(pbuf + t));
                __m256i vi = _mm256_add_epi32(iota8, _mm256_set1_epi32((int)i));
                __m256i under = _mm256_cmpgt_epi32(vi, vp);
                __m256i vhq = _mm256_sub_epi32(vp, vi);
                __m256i over_hq = _mm256_cmpgt_epi32(vhq, vMaxHq);
                __m256i vlo = _mm256_loadu_si256((const __m256i *)(seq + i));
                __m256i vy = _mm256_or_si256(_mm256_sll_epi32(vhq, vsh_l), vlo);
                __m256i over_y = _mm256_cmpgt_epi32(vy, vZ);
#ifdef SSCM_CANARY_BUG_2
                (void)over_hq;
                __m256i clamp_m = _mm256_or_si256(under, over_y);
#else
                __m256i clamp_m = _mm256_or_si256(_mm256_or_si256(under, over_hq), over_y);
#endif
                if (!_mm256_testz_si256(clamp_m, clamp_m)) {
                    bad = 1u;
                    vy = _mm256_blendv_epi8(vy, vZ, clamp_m);
                }
                _mm256_storeu_si256((__m256i *)(seq + i), _mm256_add_epi32(vy, vi));
            }
            for (; t < np; t++, i++) {
                uint64_t p = (uint64_t)pbuf[t];
                uint64_t hq = (p >= (uint64_t)i) ? (p - (uint64_t)i) : ((uint64_t)max_hq + 1ULL);
                uint64_t y64 = (hq <= (uint64_t)max_hq) ? ((uint64_t)seq[i] | (hq << l)) : ((uint64_t)Z + 1ULL);
                if (y64 > (uint64_t)Z) { y64 = (uint64_t)Z; bad = 1u; }
                seq[i] = (uint32_t)y64 + i;
            }
            continue;
        }
        while (w && i < k) {
            uint64_t p = off + (uint64_t)ctz64(w);
            uint64_t hq = (p >= (uint64_t)i) ? (p - (uint64_t)i) : ((uint64_t)max_hq + 1ULL);
            uint64_t y64 = (hq <= (uint64_t)max_hq) ? ((uint64_t)seq[i] | (hq << l)) : ((uint64_t)Z + 1ULL);
            if (y64 > (uint64_t)Z) { y64 = (uint64_t)Z; bad = 1u; }
            seq[i] = (uint32_t)y64 + i;
            i++;
            w &= w - 1ULL;
        }
        if (w) bad = 1u;
    }
    for (uint32_t t = 1u; t < i; t++) {
        if (seq[t] <= seq[t - 1u]) { bad = 1u; break; }
    }
#elif SSCM_ARM64_NEON
    static const uint32_t iota_arr[8] = {0u, 1u, 2u, 3u, 4u, 5u, 6u, 7u};
    const uint32x4_t iota_lo = vld1q_u32(iota_arr);
    const uint32x4_t iota_hi = vld1q_u32(iota_arr + 4);
    const int32x4_t vsh_l = vdupq_n_s32(l);
    const uint32x4_t vMaxHq = vdupq_n_u32(max_hq);
    const uint32x4_t vZ = vdupq_n_u32(Z);
    uint32_t pbuf[72];
    SSCM_VERIFY_UNROLL2 for (; off < hlen && i < k; off += 64ULL) {
        unsigned nb = hlen - off < 64ULL ? (unsigned)(hlen - off) : 64u;
        uint64_t w = sscm_get_bits(buf, hp + (size_t)off, nb);
        if (!w) continue;
        uint32_t c1 = (uint32_t)popcount64(w);
        if (c1 >= 8u && i + c1 <= k && (off + 64ULL) <= 0x7FFFFFFFULL) {
            uint32_t np = 0u;
            SSCM_VERIFY_UNROLL for (unsigned b = 0u; b < 64u; b += 8u) {
                uint32_t byte = (uint32_t)((w >> b) & 0xFFu);
                if (!byte) continue;
                uint16x8_t b16 = vmovl_u8(vld1_u8(sscm_byte_bit_lut[byte]));
                uint32x4_t vbase = vdupq_n_u32((uint32_t)off + b);
                vst1q_u32(pbuf + np, vaddq_u32(vmovl_u16(vget_low_u16(b16)), vbase));
                vst1q_u32(pbuf + np + 4u, vaddq_u32(vmovl_u16(vget_high_u16(b16)), vbase));
                np += sscm_byte_pop_lut[byte];
            }
            uint32_t t = 0u;
            for (; t + 8u <= np; t += 8u, i += 8u) {
                uint32x4_t vi_base = vdupq_n_u32(i);
                uint32x4_t vp0 = vld1q_u32(pbuf + t);
                uint32x4_t vi0 = vaddq_u32(iota_lo, vi_base);
                uint32x4_t under0 = vcltq_u32(vp0, vi0);
                uint32x4_t vhq0 = vsubq_u32(vp0, vi0);
                uint32x4_t over_hq0 = vcgtq_u32(vhq0, vMaxHq);
                uint32x4_t vlo0 = vld1q_u32(seq + i);
                uint32x4_t vy0 = vorrq_u32(vshlq_u32(vhq0, vsh_l), vlo0);
                uint32x4_t over_y0 = vcgtq_u32(vy0, vZ);
                uint32x4_t clamp0 = vorrq_u32(vorrq_u32(under0, over_hq0), over_y0);

                uint32x4_t vp1 = vld1q_u32(pbuf + t + 4u);
                uint32x4_t vi1 = vaddq_u32(iota_hi, vi_base);
                uint32x4_t under1 = vcltq_u32(vp1, vi1);
                uint32x4_t vhq1 = vsubq_u32(vp1, vi1);
                uint32x4_t over_hq1 = vcgtq_u32(vhq1, vMaxHq);
                uint32x4_t vlo1 = vld1q_u32(seq + i + 4u);
                uint32x4_t vy1 = vorrq_u32(vshlq_u32(vhq1, vsh_l), vlo1);
                uint32x4_t over_y1 = vcgtq_u32(vy1, vZ);
                uint32x4_t clamp1 = vorrq_u32(vorrq_u32(under1, over_hq1), over_y1);

                uint64x2_t c_any = vreinterpretq_u64_u32(vorrq_u32(clamp0, clamp1));
                if ((vgetq_lane_u64(c_any, 0) | vgetq_lane_u64(c_any, 1)) != 0ULL) {
                    bad = 1u;
                    vy0 = vbslq_u32(clamp0, vZ, vy0);
                    vy1 = vbslq_u32(clamp1, vZ, vy1);
                }
                vst1q_u32(seq + i, vaddq_u32(vy0, vi0));
                vst1q_u32(seq + i + 4u, vaddq_u32(vy1, vi1));
            }
            if (t + 4u <= np) {
                uint32x4_t vp0 = vld1q_u32(pbuf + t);
                uint32x4_t vi0 = vaddq_u32(iota_lo, vdupq_n_u32(i));
                uint32x4_t under0 = vcltq_u32(vp0, vi0);
                uint32x4_t vhq0 = vsubq_u32(vp0, vi0);
                uint32x4_t over_hq0 = vcgtq_u32(vhq0, vMaxHq);
                uint32x4_t vlo0 = vld1q_u32(seq + i);
                uint32x4_t vy0 = vorrq_u32(vshlq_u32(vhq0, vsh_l), vlo0);
                uint32x4_t over_y0 = vcgtq_u32(vy0, vZ);
                uint32x4_t clamp0 = vorrq_u32(vorrq_u32(under0, over_hq0), over_y0);
                uint64x2_t c_any = vreinterpretq_u64_u32(clamp0);
                if ((vgetq_lane_u64(c_any, 0) | vgetq_lane_u64(c_any, 1)) != 0ULL) {
                    bad = 1u;
                    vy0 = vbslq_u32(clamp0, vZ, vy0);
                }
                vst1q_u32(seq + i, vaddq_u32(vy0, vi0));
                t += 4u;
                i += 4u;
            }
            for (; t < np; t++, i++) {
                uint64_t p = (uint64_t)pbuf[t];
                uint64_t hq = (p >= (uint64_t)i) ? (p - (uint64_t)i) : ((uint64_t)max_hq + 1ULL);
                uint64_t y64 = (hq <= (uint64_t)max_hq) ? ((uint64_t)seq[i] | (hq << l)) : ((uint64_t)Z + 1ULL);
                if (y64 > (uint64_t)Z) { y64 = (uint64_t)Z; bad = 1u; }
                seq[i] = (uint32_t)y64 + i;
            }
            continue;
        }
        while (w && i < k) {
            uint64_t p = off + (uint64_t)ctz64(w);
            uint64_t hq = (p >= (uint64_t)i) ? (p - (uint64_t)i) : ((uint64_t)max_hq + 1ULL);
            uint64_t y64 = (hq <= (uint64_t)max_hq) ? ((uint64_t)seq[i] | (hq << l)) : ((uint64_t)Z + 1ULL);
            if (y64 > (uint64_t)Z) { y64 = (uint64_t)Z; bad = 1u; }
            seq[i] = (uint32_t)y64 + i;
            i++;
            w &= w - 1ULL;
        }
        if (w) bad = 1u;
    }
    for (uint32_t t = 1u; t < i; t++) {
        if (seq[t] <= seq[t - 1u]) { bad = 1u; break; }
    }
#else
    uint32_t prev_y = 0u;
    SSCM_VERIFY_UNROLL2 for (; off < hlen && i < k; off += 64ULL) {
        unsigned nb = hlen - off < 64ULL ? (unsigned)(hlen - off) : 64u;
        uint64_t w = sscm_get_bits(buf, hp + (size_t)off, nb);
        if (!w) continue;
        if (i + (uint32_t)popcount64(w) <= k) {
            while (w) {
                uint64_t p = off + (uint64_t)ctz64(w);
                uint64_t hq = (p >= (uint64_t)i) ? (p - (uint64_t)i) : ((uint64_t)max_hq + 1ULL);
                uint64_t y64 = (hq <= (uint64_t)max_hq) ? ((uint64_t)seq[i] | (hq << l)) : ((uint64_t)Z + 1ULL);
                bad |= (unsigned)(y64 < (uint64_t)prev_y);
                if (y64 > (uint64_t)Z) { y64 = (uint64_t)Z; bad = 1u; }
                uint32_t y = (uint32_t)y64;
                prev_y = y;
                seq[i] = y + i;
                i++;
                w &= w - 1ULL;
            }
        } else {
            while (w && i < k) {
                uint64_t p = off + (uint64_t)ctz64(w);
                uint64_t hq = (p >= (uint64_t)i) ? (p - (uint64_t)i) : ((uint64_t)max_hq + 1ULL);
                uint64_t y64 = (hq <= (uint64_t)max_hq) ? ((uint64_t)seq[i] | (hq << l)) : ((uint64_t)Z + 1ULL);
                bad |= (unsigned)(y64 < (uint64_t)prev_y);
                if (y64 > (uint64_t)Z) { y64 = (uint64_t)Z; bad = 1u; }
                uint32_t y = (uint32_t)y64;
                prev_y = y;
                seq[i] = y + i;
                i++;
                w &= w - 1ULL;
            }
            if (w) bad = 1u;
        }
    }
#endif
    for (; off < hlen; off += 64ULL) {
        unsigned nb = hlen - off < 64ULL ? (unsigned)(hlen - off) : 64u;
        if (sscm_get_bits(buf, hp + (size_t)off, nb)) { bad = 1u; break; }
    }
    if (i < k) {
        bad = 1u;
        for (; i < k; i++) seq[i] = Z + i;
    }
    *bad_out = bad;
}

/* Decode checkpointed `SEF-64(ids, m, U)` (`0` bits when `m == U`). */
static inline size_t sscm_sef64_decode(const uint8_t *buf, size_t pos, size_t bit_limit, uint32_t m, uint32_t U,
                                       uint32_t *ids, uint8_t *corrupt) {
    if (m == 0u) return pos;
    if (m == U) {
        sscm_emit_iota_u32(ids, 0u, m);
        return pos;
    }
    if (m > U) {
        if (corrupt) *corrupt = 1;
        for (uint32_t i = 0; i < m; i++) ids[i] = (i < U) ? i : (U ? (U - 1u) : 0u);
        return pos;
    }
    const uint32_t Z = U - m;
    const int l = sscm_sef_l(m, U);
    const uint32_t max_hq = (uint32_t)((uint64_t)Z >> l);
    const size_t low_bits = (size_t)m * (size_t)l;

    if (max_hq == 0u) {
        if (pos > bit_limit || low_bits > bit_limit - pos) {
            if (corrupt) *corrupt = 1;
            for (uint32_t t = 0; t < m; t++) ids[t] = t;
            return bit_limit;
        }
        sscm_ef_unpack_low(buf, pos, m, l, ids);
        uint32_t prev_y = 0u;
        unsigned bad = 0u;
        for (uint32_t i = 0; i < m; i++) {
            uint32_t y = ids[i];
            bad |= (unsigned)(y < prev_y);
            if (y > Z) { y = Z; bad = 1u; }
            prev_y = y;
            ids[i] = y + i;
        }
        if (bad && corrupt) *corrupt = 1;
        return pos + low_bits;
    }

    const uint32_t ncp = (m - 1u) >> 6;
    const unsigned pcw = (m > 64u) ? (unsigned)sscm_bw32(max_hq) : 0u;
    const size_t cp_bits = (size_t)ncp * (size_t)pcw;
    const uint64_t hlen = (uint64_t)m + (uint64_t)max_hq;
    if (pos > bit_limit || low_bits > bit_limit - pos || cp_bits > bit_limit - (pos + low_bits) ||
        hlen > (uint64_t)(bit_limit - (pos + low_bits + cp_bits))) {
        if (corrupt) *corrupt = 1;
        for (uint32_t t = 0; t < m; t++) ids[t] = t;
        return bit_limit;
    }

    const size_t hp = pos + low_bits + cp_bits;
    sscm_ef_unpack_low(buf, pos, m, l, ids);
    unsigned bad = 0u;
    sscm_sef_high_scan(buf, hp, hlen, m, Z, l, ids, &bad);
    if (bad && corrupt) *corrupt = 1;
    return hp + (size_t)hlen;
}

/* Read `SEF-64` unary high-quotient checkpoint `cp[b - 1]` for 64-entry block `b` (`0u` when `b == 0 || pcw == 0`). */
static inline uint32_t sscm_sef64_read_cp(const uint8_t *buf, size_t cp_pos, unsigned pcw, uint32_t b) {
    return (b == 0u || pcw == 0u)
               ? 0u
               : (uint32_t)sscm_get_bits(buf, cp_pos + (size_t)(b - 1u) * (size_t)pcw, pcw);
}

/* Shared 64-entry `SEF-64` block-step / subchunk state initialized from checkpoint `b - 1` (`0` at `b == 0`). */
typedef struct {
    uint32_t base_idx;
    uint32_t cnt;
    uint32_t q_base;
    size_t hp;
    uint64_t hlen;
    uint64_t start_bit;
} sscm_sef64_bstate;

static inline void sscm_sef64_bstate_init(
    sscm_sef64_bstate *st, const uint8_t *buf, size_t cp_pos, uint32_t k,
    uint32_t max_hq, uint32_t ncp, unsigned pcw, uint32_t b
) {
    const uint32_t base_idx = b << 6;
    const uint32_t rem = (k > base_idx) ? (k - base_idx) : 0u;
    const uint32_t q_base = sscm_sef64_read_cp(buf, cp_pos, max_hq ? pcw : 0u, b);
    st->base_idx = base_idx;
    st->cnt = (rem < 64u) ? rem : 64u;
    st->q_base = q_base;
    st->hp = cp_pos + (size_t)ncp * (size_t)pcw;
    st->hlen = (uint64_t)k + (uint64_t)max_hq;
    st->start_bit = (uint64_t)q_base + (uint64_t)base_idx;
}

static inline uint32_t sscm_sef64_cp_seq(const uint8_t *buf, size_t pos, size_t cp_pos, int l, unsigned pcw,
                                         uint32_t c, uint32_t Z) {
    const uint32_t max_hq = Z >> l;
    sscm_sef64_bstate bs;
    sscm_sef64_bstate_init(&bs, buf, cp_pos, 0u, max_hq, 0u, pcw, c + 1u);
    uint32_t lo_v = l ? (uint32_t)sscm_get_bits(buf, pos + (size_t)bs.base_idx * (size_t)l, (unsigned)l) : 0u;
    uint64_t y64 = (bs.q_base <= max_hq) ? (((uint64_t)bs.q_base << l) | (uint64_t)lo_v) : ((uint64_t)Z + 1ULL);
    uint32_t y = (y64 <= (uint64_t)Z) ? (uint32_t)y64 : Z;
    return y + bs.base_idx;
}

/* Locate the 64-element sub-chunk index `b in [b_lo, ncp]` containing `target` via `SEF-64` checkpoints. */
static inline uint32_t sscm_sef_locate_chunk(const uint8_t *buf, size_t pos, size_t cp_pos, int l, unsigned pcw,
                                             uint32_t ncp, uint32_t Z, uint32_t b_lo, uint32_t target) {
    uint32_t lo = b_lo, hi = ncp;
    while (lo < hi) {
        uint32_t md = (lo + hi) >> 1;
        if (sscm_sef64_cp_seq(buf, pos, cp_pos, l, pcw, md, Z) <= target) lo = md + 1u;
        else hi = md;
    }
    return lo;
}

/* `O(1)` checkpointed point access `seq[idx]` (`0 <= idx < k`) on `SEF-64(seq, k, U)` (`1 <= k < U`). */
static inline uint32_t sscm_sef64_get(const uint8_t *buf, size_t pos, uint32_t k, uint32_t Z, int l,
                                      uint32_t max_hq, uint32_t ncp, unsigned pcw, uint32_t idx) {
    uint32_t lo_v = l ? (uint32_t)sscm_get_bits(buf, pos + (size_t)idx * (size_t)l, (unsigned)l) : 0u;
    if (max_hq == 0u) {
        uint32_t y = (lo_v <= Z) ? lo_v : Z;
        return y + idx;
    }
    const size_t cp_pos = pos + (size_t)k * (size_t)l;
    const uint32_t b = idx >> 6;
    sscm_sef64_bstate bs;
    sscm_sef64_bstate_init(&bs, buf, cp_pos, k, max_hq, ncp, pcw, b);
    if (idx == bs.base_idx && b > 0u) {
#ifdef SSCM_CANARY_BUG_SEF_MAX_HQ
        const int q_base_ok = (bs.q_base < max_hq);
#else
        const int q_base_ok = (bs.q_base <= max_hq);
#endif
#ifdef SSCM_CANARY_BUG_SEF_LO_MASK
        const uint32_t lo_eff = (lo_v & 1u);
#else
        const uint32_t lo_eff = lo_v;
#endif
        uint64_t y64 = q_base_ok ? (((uint64_t)bs.q_base << l) | (uint64_t)lo_eff) : (uint64_t)Z;
        uint32_t y = (y64 <= (uint64_t)Z) ? (uint32_t)y64 : Z;
        return y + idx;
    }
    uint32_t need = idx - bs.base_idx;
    for (uint64_t off = bs.start_bit; off < bs.hlen; off += 64ULL) {
        unsigned nb = bs.hlen - off < 64ULL ? (unsigned)(bs.hlen - off) : 64u;
        uint64_t w = sscm_get_bits(buf, bs.hp + (size_t)off, nb);
        uint32_t c1 = (uint32_t)popcount64(w);
        if (need < c1) {
            uint64_t p = off + (uint64_t)ctz64(pdep64(1ULL << need, w));
            uint64_t hq = (p >= (uint64_t)idx) ? (p - (uint64_t)idx) : ((uint64_t)max_hq + 1ULL);
            uint64_t y64 = (hq <= (uint64_t)max_hq) ? ((hq << l) | (uint64_t)lo_v) : (uint64_t)Z;
            uint32_t y = (y64 <= (uint64_t)Z) ? (uint32_t)y64 : Z;
            return y + idx;
        }
        need -= c1;
    }
    return Z + idx;
}

static inline void sscm_sef64_subchunk(const uint8_t *buf, size_t pos, size_t cp_pos, uint32_t k, uint32_t Z,
                                       int l, uint32_t max_hq, uint32_t ncp, unsigned pcw, uint32_t b,
                                       uint32_t sub[64], uint32_t *cnt_out) {
    sscm_sef64_bstate bs;
    sscm_sef64_bstate_init(&bs, buf, cp_pos, k, max_hq, ncp, pcw, b);
    const uint32_t base_idx = bs.base_idx;
    const uint32_t cnt = bs.cnt;
    *cnt_out = cnt;
    sscm_ef_unpack_low(buf, pos + (size_t)base_idx * (size_t)l, cnt, l, sub);
    if (max_hq == 0u) {
        for (uint32_t j = 0; j < cnt; j++) {
            uint32_t y = (sub[j] <= Z) ? sub[j] : Z;
            sub[j] = y + base_idx + j;
        }
        return;
    }
    const size_t hp = bs.hp;
    const uint64_t hlen = bs.hlen;
    const uint64_t start_bit = bs.start_bit;
    uint32_t j = 0u;
    for (uint64_t off = start_bit; off < hlen && j < cnt; off += 64ULL) {
        unsigned nb = hlen - off < 64ULL ? (unsigned)(hlen - off) : 64u;
        uint64_t w = sscm_get_bits(buf, hp + (size_t)off, nb);
        while (w && j < cnt) {
            uint64_t p = off + (uint64_t)ctz64(w);
            uint32_t idx = base_idx + j;
            uint64_t hq = (p >= (uint64_t)idx) ? (p - (uint64_t)idx) : ((uint64_t)max_hq + 1ULL);
            uint64_t y64 = (hq <= (uint64_t)max_hq) ? ((uint64_t)sub[j] | (hq << l)) : (uint64_t)Z;
            uint32_t y = (y64 <= (uint64_t)Z) ? (uint32_t)y64 : Z;
            sub[j] = y + idx;
            j++;
            w &= w - 1ULL;
        }
    }
    for (; j < cnt; j++) sub[j] = Z + base_idx + j;
}

static inline int sscm_sef64_find_in_subchunk(const uint8_t *buf, size_t pos, size_t cp_pos, uint32_t k, uint32_t Z,
                                              int l, uint32_t max_hq, uint32_t ncp, unsigned pcw, uint32_t b,
                                              uint32_t target, uint32_t *rank_out) {
    sscm_sef64_bstate bs;
    sscm_sef64_bstate_init(&bs, buf, cp_pos, k, max_hq, ncp, pcw, b);
    const uint32_t base_idx = bs.base_idx;
    const uint32_t cnt = bs.cnt;
    const size_t hp = bs.hp;
    const uint64_t hlen = bs.hlen;
    const uint64_t start_bit = bs.start_bit;
    const uint64_t lmask = sscm_lowmask((unsigned)l);
    uint32_t j = 0u;
    for (uint64_t off = start_bit; off < hlen && j < cnt; off += 64ULL) {
        unsigned nb = hlen - off < 64ULL ? (unsigned)(hlen - off) : 64u;
        uint64_t w = sscm_get_bits(buf, hp + (size_t)off, nb);
        if (!w) continue;
        uint32_t c1 = (uint32_t)popcount64(w);
        if (c1 <= cnt - j) {
            uint64_t p_last = off + 63ULL - (uint64_t)clz64(w);
            uint32_t idx_last = base_idx + j + c1 - 1u;
            uint64_t hq_last = (p_last >= (uint64_t)idx_last) ? (p_last - (uint64_t)idx_last) : ((uint64_t)max_hq + 1ULL);
            uint64_t y_hi = (hq_last <= (uint64_t)max_hq) ? ((hq_last << l) | lmask) : (uint64_t)Z;
            if (y_hi > (uint64_t)Z) y_hi = (uint64_t)Z;
            if (y_hi + (uint64_t)idx_last < (uint64_t)target) {
                j += c1;
                continue;
            }
        }
        while (w && j < cnt) {
            uint64_t p = off + (uint64_t)ctz64(w);
            uint32_t idx = base_idx + j;
            if (p >= (uint64_t)idx && (p - (uint64_t)idx) <= (uint64_t)max_hq) {
                uint64_t hq_sh = (p - (uint64_t)idx) << l;
                if (hq_sh <= (uint64_t)Z) {
                    if (hq_sh + (uint64_t)idx > (uint64_t)target) return 0;
                    if (hq_sh + lmask + (uint64_t)idx >= (uint64_t)target) {
                        uint32_t lo_v = l ? (uint32_t)sscm_get_bits(buf, pos + (size_t)idx * (size_t)l, (unsigned)l) : 0u;
                        uint64_t y64 = hq_sh | (uint64_t)lo_v;
                        uint32_t y = (y64 <= (uint64_t)Z) ? (uint32_t)y64 : Z;
                        uint32_t id = y + idx;
                        if (id == target) { *rank_out = idx; return 1; }
                        if (id > target) return 0;
                    }
                } else {
                    if ((uint64_t)Z + (uint64_t)idx == (uint64_t)target) { *rank_out = idx; return 1; }
                    if ((uint64_t)Z + (uint64_t)idx > (uint64_t)target) return 0;
                }
            } else {
                if ((uint64_t)Z + (uint64_t)idx == (uint64_t)target) { *rank_out = idx; return 1; }
                if ((uint64_t)Z + (uint64_t)idx > (uint64_t)target) return 0;
            }
            j++;
            w &= w - 1ULL;
        }
    }
    for (; j < cnt; j++) {
        uint32_t idx = base_idx + j;
        if (Z + idx == target) { *rank_out = idx; return 1; }
        if (Z + idx > target) return 0;
    }
    return 0;
}

/* `O(log(m/64))` checkpointed sub-chunk seek across sorted `want_ids[0..nw)` for `Present SEF-64`. */
static inline uint32_t sscm_sef64_seek_many(const uint8_t *buf, size_t tile_pos, size_t bit_limit, uint32_t m,
                                            uint32_t U, const uint32_t *want_ids, int nw, int need_vpos,
                                            uint32_t *out_ranks, uint32_t *out_widx, size_t *vpos_out) {
#if defined(__CPROVER__) && defined(SSCM_VERIFY_ORACLE_TILE_CONTRACT)
    (void)buf; (void)bit_limit;
    return sscm_vrec_seek_many(tile_pos, m, U, want_ids, nw, need_vpos, out_ranks, out_widx, vpos_out, NULL);
#else
    if (nw <= 0 || m == 0u || m > U) return 0u;
    if (m == U) {
        if (tile_pos > bit_limit) return 0u;
        if (need_vpos) *vpos_out = tile_pos;
        for (int w = 0; w < nw; w++) {
            out_ranks[w] = want_ids[w];
            out_widx[w] = (uint32_t)w;
        }
        return (uint32_t)nw;
    }
    const uint32_t Z = U - m;
    const int l = sscm_sef_l(m, U);
    const uint32_t max_hq = (uint32_t)((uint64_t)Z >> l);
    if (max_hq == 0u) {
        const uint64_t pbits = (uint64_t)m * (uint64_t)l;
        if (tile_pos > bit_limit || pbits > (uint64_t)(bit_limit - tile_pos)) return 0u;
        if (need_vpos) *vpos_out = tile_pos + (size_t)pbits;
        uint32_t idx_lo = 0u, nf = 0u;
        for (int w = 0; w < nw && idx_lo < m; w++) {
            uint32_t target = want_ids[w];
            uint32_t lo = idx_lo, hi = m;
            while (lo < hi) {
                uint32_t md = (lo + hi) >> 1;
                uint32_t y_md = l ? (uint32_t)sscm_get_bits(buf, tile_pos + (size_t)md * (size_t)l, (unsigned)l) : 0u;
                if (y_md > Z) y_md = Z;
                if (y_md + md < target) lo = md + 1u;
                else hi = md;
            }
            idx_lo = lo;
            if (lo == m) break;
            uint32_t y_lo = l ? (uint32_t)sscm_get_bits(buf, tile_pos + (size_t)lo * (size_t)l, (unsigned)l) : 0u;
            if (y_lo > Z) y_lo = Z;
            if (y_lo + lo == target) {
                out_ranks[nf] = lo;
                out_widx[nf] = (uint32_t)w;
                nf++;
                idx_lo = lo + 1u;
            }
        }
        return nf;
    }

    const uint32_t ncp = (m - 1u) >> 6;
    const unsigned pcw = (m > 64u) ? (unsigned)sscm_bw32(max_hq) : 0u;
    const uint64_t pbits = (uint64_t)m * (uint64_t)l + (uint64_t)ncp * (uint64_t)pcw + (uint64_t)m + (uint64_t)max_hq;
    if (tile_pos > bit_limit || pbits > (uint64_t)(bit_limit - tile_pos)) return 0u;
    if (need_vpos) *vpos_out = tile_pos + (size_t)pbits;
    const size_t cp_pos = tile_pos + (size_t)m * (size_t)l;

    int cur_b = -1;
    uint32_t cur_cnt = 0u, b_lo = 0u, nf = 0u;
    uint32_t sub[64];
    for (int w = 0; w < nw; w++) {
        uint32_t target = want_ids[w];
        uint32_t lo = sscm_sef_locate_chunk(buf, tile_pos, cp_pos, l, pcw, ncp, Z, b_lo, target);
        b_lo = lo;
        if (lo > 0u && sscm_sef64_cp_seq(buf, tile_pos, cp_pos, l, pcw, lo - 1u, Z) == target) {
            out_ranks[nf] = 64u * lo;
            out_widx[nf] = (uint32_t)w;
            nf++;
            continue;
        }
        int b = (int)lo;
        int multi_in_b = (b == cur_b) ||
                         (w + 1 < nw && ((uint32_t)b == ncp ||
                          want_ids[w + 1] < sscm_sef64_cp_seq(buf, tile_pos, cp_pos, l, pcw, (uint32_t)b, Z)));
        if (!multi_in_b) {
            uint32_t rk = 0u;
            if (sscm_sef64_find_in_subchunk(buf, tile_pos, cp_pos, m, Z, l, max_hq, ncp, pcw, (uint32_t)b, target, &rk)) {
                out_ranks[nf] = rk;
                out_widx[nf] = (uint32_t)w;
                nf++;
            }
            continue;
        }
        if (b != cur_b) {
            cur_b = b;
            sscm_sef64_subchunk(buf, tile_pos, cp_pos, m, Z, l, max_hq, ncp, pcw, (uint32_t)b, sub, &cur_cnt);
        }
        if ((uint32_t)b == ncp && target > sub[cur_cnt - 1u]) break;
        uint32_t sl = 0u, sh = cur_cnt;
        while (sl < sh) {
            uint32_t sm = (sl + sh) >> 1;
            if (sub[sm] < target) sl = sm + 1u;
            else sh = sm;
        }
        if (sl < cur_cnt && sub[sl] == target) {
            out_ranks[nf] = 64u * (uint32_t)b + sl;
            out_widx[nf] = (uint32_t)w;
            nf++;
        }
    }
    return nf;
#endif
}

/* ---------------------------------------------------------------- Bitmap-64 & Absent-SEF-64 helpers */

#ifndef SSCM_BM_CP_MIN_U
#define SSCM_BM_CP_MIN_U 1024u
#endif

static inline size_t sscm_bitmap_bpos(size_t tile_pos, uint32_t m, uint32_t U) {
    if (m > 64u && U > SSCM_BM_CP_MIN_U) {
        uint32_t ncp = (m - 1u) >> 6;
        return tile_pos + (size_t)ncp * (size_t)sscm_bw32(U - 1u);
    }
    return tile_pos;
}

static inline size_t sscm_absef_sefpos(size_t tile_pos, uint32_t m, uint32_t U) {
    if (m < U && m > 64u) {
        uint32_t ncp = (m - 1u) >> 6;
        return tile_pos + (size_t)ncp * (size_t)sscm_bw32(U - 1u);
    }
    return tile_pos;
}

static inline uint32_t sscm_bitmap_ids(const uint8_t *buf, size_t pos, uint32_t U, uint32_t max_m, uint32_t *ids) {
    uint32_t m = 0u;
#if SSCM_SIMD_AVX512
    const __m512i iota = _mm512_setr_epi32(0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15);
    SSCM_VERIFY_UNROLL2 for (uint32_t o = 0; o < U && m < max_m; o += 64u) {
        unsigned e = U - o < 64u ? U - o : 64u;
        uint64_t x = sscm_get_bits(buf, pos + o, e);
        if (m + (uint32_t)popcount64(x) <= max_m) {
            SSCM_VERIFY_UNROLL4 for (int h = 0; h < 4 && x; h++, x >>= 16) {
                __mmask16 k = (__mmask16)(x & 0xFFFFu);
                if (!k) continue;
                __m512i v = _mm512_add_epi32(iota, _mm512_set1_epi32((int)(o + 16u * (uint32_t)h)));
                _mm512_mask_compressstoreu_epi32(ids + m, k, v);
                m += (uint32_t)popcount32((uint32_t)k);
            }
        } else {
            while (x && m < max_m) { ids[m++] = o + (uint32_t)ctz64(x); x &= x - 1ULL; }
        }
    }
#elif SSCM_SIMD_SVE
    uint32_t step = (uint32_t)svcntw();
    if (step > 32u) step = 32u;
    const svbool_t pg = svwhilelt_b32_u32(0u, step);
    const svuint32_t idx = svindex_u32(0u, 1u);
    const svuint32_t bit = svlsl_u32_x(pg, svdup_n_u32(1u), idx);
    const uint32_t step_mask = (step == 32u) ? ~0u : ((1u << step) - 1u);
    for (uint32_t o = 0; o < U && m < max_m; o += 64u) {
        unsigned e = U - o < 64u ? U - o : 64u;
        uint64_t x = sscm_get_bits(buf, pos + o, e);
        if (m + (uint32_t)popcount64(x) <= max_m) {
            for (uint32_t bit_off = 0u; bit_off < 64u && (x >> bit_off); bit_off += step) {
                uint32_t sub_x = ((uint32_t)(x >> bit_off)) & step_mask;
                if (!sub_x) continue;
                svbool_t mask = svcmpne_n_u32(pg, svand_u32_x(pg, svdup_n_u32(sub_x), bit), 0u);
                uint32_t cnt = (uint32_t)svcntp_b32(pg, mask);
                svuint32_t v = svcompact_u32(mask, svadd_n_u32_x(pg, idx, o + bit_off));
                svst1_u32(svwhilelt_b32_u32(0u, cnt), ids + m, v);
                m += cnt;
            }
        } else {
            while (x && m < max_m) { ids[m++] = o + (uint32_t)ctz64(x); x &= x - 1ULL; }
        }
    }
#elif SSCM_SIMD_AVX2
    SSCM_VERIFY_UNROLL2 for (uint32_t o = 0; o < U && m < max_m; o += 64u) {
        unsigned e = U - o < 64u ? U - o : 64u;
        uint64_t x = sscm_get_bits(buf, pos + o, e);
        if (!x) continue;
        if (m + 64u <= max_m) {
            SSCM_VERIFY_UNROLL for (unsigned b = 0u; b < 64u; b += 8u) {
                uint32_t byte = (uint32_t)((x >> b) & 0xFFu);
                if (!byte) continue;
                __m256i v = _mm256_add_epi32(
                    _mm256_cvtepu8_epi32(_mm_loadl_epi64((const __m128i *)sscm_byte_bit_lut[byte])),
                    _mm256_set1_epi32((int)(o + b)));
                _mm256_storeu_si256((__m256i *)(ids + m), v);
                m += sscm_byte_pop_lut[byte];
            }
            continue;
        }
        while (x && m + 8u <= max_m) {
            unsigned bshift = (unsigned)ctz64(x) & ~7u;
            uint32_t byte = (uint32_t)((x >> bshift) & 0xFFu);
            __m256i v = _mm256_add_epi32(
                _mm256_cvtepu8_epi32(_mm_loadl_epi64((const __m128i *)sscm_byte_bit_lut[byte])),
                _mm256_set1_epi32((int)(o + bshift)));
            _mm256_storeu_si256((__m256i *)(ids + m), v);
            m += sscm_byte_pop_lut[byte];
            x &= ~(0xFFULL << bshift);
        }
        while (x && m < max_m) {
            ids[m++] = o + (uint32_t)ctz64(x);
            x &= x - 1ULL;
        }
    }
#elif SSCM_ARM64_NEON
    SSCM_VERIFY_UNROLL2 for (uint32_t o = 0; o < U && m < max_m; o += 64u) {
        unsigned e = U - o < 64u ? U - o : 64u;
        uint64_t x = sscm_get_bits(buf, pos + o, e);
        if (!x) continue;
        if (m + 64u <= max_m) {
            SSCM_VERIFY_UNROLL for (unsigned b = 0u; b < 64u; b += 8u) {
                uint32_t byte = (uint32_t)((x >> b) & 0xFFu);
                if (!byte) continue;
                uint16x8_t b16 = vmovl_u8(vld1_u8(sscm_byte_bit_lut[byte]));
                uint32x4_t vbase = vdupq_n_u32(o + b);
                vst1q_u32(ids + m, vaddq_u32(vmovl_u16(vget_low_u16(b16)), vbase));
                vst1q_u32(ids + m + 4u, vaddq_u32(vmovl_u16(vget_high_u16(b16)), vbase));
                m += sscm_byte_pop_lut[byte];
            }
            continue;
        }
#ifdef SSCM_CANARY_BUG_4
        while (x && m < max_m) {
#else
        while (x && m + 8u <= max_m) {
#endif
            unsigned bshift = (unsigned)ctz64(x) & ~7u;
            uint32_t byte = (uint32_t)((x >> bshift) & 0xFFu);
            uint16x8_t b16 = vmovl_u8(vld1_u8(sscm_byte_bit_lut[byte]));
            uint32x4_t vbase = vdupq_n_u32(o + bshift);
            vst1q_u32(ids + m, vaddq_u32(vmovl_u16(vget_low_u16(b16)), vbase));
            vst1q_u32(ids + m + 4u, vaddq_u32(vmovl_u16(vget_high_u16(b16)), vbase));
            m += sscm_byte_pop_lut[byte];
            x &= ~(0xFFULL << bshift);
        }
        while (x && m < max_m) {
            ids[m++] = o + (uint32_t)ctz64(x);
            x &= x - 1ULL;
        }
    }
#else
    SSCM_VERIFY_UNROLL2 for (uint32_t o = 0; o < U && m < max_m; o += 64u) {
        unsigned e = U - o < 64u ? U - o : 64u;
        uint64_t x = sscm_get_bits(buf, pos + o, e);
        while (x && m < max_m) {
            ids[m++] = o + (uint32_t)ctz64(x);
            x &= x - 1ULL;
        }
    }
#endif
    return m;
}

static inline uint32_t sscm_bitmap_pop_range(const uint8_t *buf, size_t bpos, uint32_t p0, uint32_t p1) {
    uint32_t acc = 0u, cur = p0;
    while (cur < p1) {
        unsigned nb = (p1 - cur < 64u) ? (unsigned)(p1 - cur) : 64u;
        acc += (uint32_t)popcount64(sscm_get_bits(buf, bpos + cur, nb));
        cur += nb;
    }
    return acc;
}

static inline uint32_t sscm_bitmap_seek_many(const uint8_t *buf, size_t tile_pos, size_t bit_limit, uint32_t m,
                                             uint32_t U, const uint32_t *want_ids, int nw, int need_ranks,
                                             uint32_t *out_ranks, uint32_t *out_widx, uint32_t *m_out) {
#if defined(__CPROVER__) && defined(SSCM_VERIFY_ORACLE_TILE_CONTRACT)
    (void)buf; (void)bit_limit;
    return sscm_vrec_seek_many(tile_pos, m, U, want_ids, nw, need_ranks, out_ranks, out_widx, NULL, m_out);
#else
    size_t bpos = sscm_bitmap_bpos(tile_pos, m, U);
    if (bpos > bit_limit || (size_t)U > bit_limit - bpos) {
        *m_out = 0u;
        return 0u;
    }
    uint32_t nf = 0u;
    for (int w = 0; w < nw; w++) {
        if (sscm_get_bits(buf, bpos + want_ids[w], 1u)) out_widx[nf++] = (uint32_t)w;
    }
    *m_out = m;
    if (!nf || !need_ranks) return nf;
    if (m > 64u && U > SSCM_BM_CP_MIN_U) {
        uint32_t ncp = (m - 1u) >> 6;
        unsigned pcw = (unsigned)sscm_bw32(U - 1u);
        uint32_t c_lo = 0u;
        for (uint32_t t = 0u; t < nf; t++) {
            uint32_t target = want_ids[out_widx[t]];
            uint32_t lo = c_lo, hi = ncp;
            while (lo < hi) {
                uint32_t md = (lo + hi) >> 1;
                uint32_t cp_v = (uint32_t)sscm_get_bits(buf, tile_pos + (size_t)md * (size_t)pcw, pcw);
                if (cp_v <= target) lo = md + 1u;
                else hi = md;
            }
            c_lo = lo;
            uint32_t rk;
            if (lo == 0u) {
                rk = sscm_bitmap_pop_range(buf, bpos, 0u, target);
            } else {
                uint32_t g0 = (uint32_t)sscm_get_bits(buf, tile_pos + (size_t)(lo - 1u) * (size_t)pcw, pcw);
                if (g0 >= U) g0 = U - 1u;
                if (target <= g0) {
                    rk = 64u * lo;
                } else {
                    rk = 64u * lo + 1u + sscm_bitmap_pop_range(buf, bpos, g0 + 1u, target);
                }
            }
            out_ranks[t] = rk < m ? rk : (m - 1u);
        }
        return nf;
    }
    uint32_t acc = 0u, t = 0u;
    for (uint32_t o = 0; o < U && t < nf; o += 64u) {
        unsigned e = U - o < 64u ? U - o : 64u;
        uint64_t x = sscm_get_bits(buf, bpos + o, e);
        while (t < nf && want_ids[out_widx[t]] < o + e) {
            unsigned bit = want_ids[out_widx[t]] - o;
            uint32_t rk = acc + (uint32_t)popcount64(x & sscm_lowmask(bit));
            out_ranks[t] = rk < m ? rk : (m - 1u);
            t++;
        }
        acc += (uint32_t)popcount64(x);
    }
    return nf;
#endif
}

/* Checkpointed `O(log(m/64))` sub-chunk seek on `Absent SEF-64` without materializing full tile!
   Uses the `ncp = (m - 1) >> 6` present-column checkpoints to narrow `abs_ids` to `[a_start, a_end)`
   (with `O(1)` 0-probe resolution whenever `a_start == a_end`!), then binary searches `SEF-64(abs_ids, z, U)`. */
static inline uint32_t sscm_absef64_seek_many(const uint8_t *buf, size_t tile_pos, size_t bit_limit, uint32_t m,
                                              uint32_t U, const uint32_t *want_ids, int nw, int need_vpos,
                                              uint32_t *out_ranks, uint32_t *out_widx, size_t *vpos_out) {
#if defined(__CPROVER__) && defined(SSCM_VERIFY_ORACLE_TILE_CONTRACT)
    (void)buf; (void)bit_limit;
    return sscm_vrec_seek_many(tile_pos, m, U, want_ids, nw, need_vpos, out_ranks, out_widx, vpos_out, NULL);
#else
    if (nw <= 0 || m == 0u || m > U) return 0u;
    const uint32_t z = U - m;
    if (z == 0u) {
        if (tile_pos > bit_limit) return 0u;
        if (need_vpos) *vpos_out = tile_pos;
        for (int w = 0; w < nw; w++) {
            out_ranks[w] = want_ids[w];
            out_widx[w] = (uint32_t)w;
        }
        return (uint32_t)nw;
    }
    const size_t ef_pos = sscm_absef_sefpos(tile_pos, m, U);
    const uint64_t pbits = sscm_sef_bits(z, U);
    if (ef_pos > bit_limit || pbits > (uint64_t)(bit_limit - ef_pos)) return 0u;
    if (need_vpos) *vpos_out = ef_pos + (size_t)pbits;

    /* Fast path when `z <= 64`: decode all `z` absent positions in one SIMD pass and merge in O(nw + z)! */
    if (z <= 64u) {
        uint32_t abs_ids[64];
        uint8_t cor = 0u;
        sscm_sef64_decode(buf, ef_pos, bit_limit, z, U, abs_ids, &cor);
        if (cor) return 0u;
        uint32_t a = 0u, nf_fast = 0u;
        for (int w = 0; w < nw; w++) {
            uint32_t target = want_ids[w];
            while (a < z && abs_ids[a] < target) a++;
            if (a < z && abs_ids[a] == target) {
                a++;
                continue;
            }
            uint32_t rk = (target >= a) ? (target - a) : 0u;
            if (rk >= m) rk = m - 1u;
            out_ranks[nf_fast] = rk;
            out_widx[nf_fast] = (uint32_t)w;
            nf_fast++;
        }
        return nf_fast;
    }

    const int l_a = sscm_sef_l(z, U);
    const uint32_t max_hq_a = (uint32_t)((uint64_t)m >> l_a);
    const uint32_t ncp_a = (z - 1u) >> 6;
    const unsigned pcw_a = (z > 64u && max_hq_a > 0u) ? (unsigned)sscm_bw32(max_hq_a) : 0u;
    const uint32_t ncp_p = (m - 1u) >> 6;
    const unsigned pcw_p = (m > 64u) ? (unsigned)sscm_bw32(U - 1u) : 0u;

    uint32_t c_lo = 0u, a_lo = 0u, nf = 0u;
    uint32_t cached_idx = ~0u, cached_val = 0u;

    for (int w = 0; w < nw; w++) {
        uint32_t target = want_ids[w];
        uint32_t lo = a_lo, hi = z;

        if (ncp_p > 0u && pcw_p > 0u) {
            uint32_t cl = c_lo, ch = ncp_p;
            while (cl < ch) {
                uint32_t cm = (cl + ch) >> 1;
                uint32_t cp_v = (uint32_t)sscm_get_bits(buf, tile_pos + (size_t)cm * (size_t)pcw_p, pcw_p);
                if (cp_v <= target) cl = cm + 1u;
                else ch = cm;
            }
            c_lo = cl;
            uint32_t g_lo = (cl == 0u)
                                ? 0u
                                : (uint32_t)sscm_get_bits(buf, tile_pos + (size_t)(cl - 1u) * (size_t)pcw_p, pcw_p);
            if (cl > 0u && g_lo == target) {
                uint32_t rk = 64u * cl;
                out_ranks[nf] = rk < m ? rk : (m - 1u);
                out_widx[nf] = (uint32_t)w;
                nf++;
                continue;
            }
            uint32_t g_hi = (cl < ncp_p)
                                ? (uint32_t)sscm_get_bits(buf, tile_pos + (size_t)cl * (size_t)pcw_p, pcw_p)
                                : U;
            uint32_t o_lo = 64u * cl;
            uint32_t o_hi = (cl < ncp_p) ? (o_lo + 64u) : m;
            if ((cl == 0u || g_lo >= o_lo) && g_hi >= o_hi && g_hi >= g_lo && g_hi <= U) {
                uint32_t a_start = (cl == 0u) ? 0u : (g_lo - o_lo);
                uint32_t a_end = (cl < ncp_p) ? (g_hi - o_hi) : z;
                if (a_start <= a_end && a_end <= z) {
                    if (a_start == a_end) {
                        uint32_t rk = (target >= a_start) ? (target - a_start) : 0u;
                        out_ranks[nf] = rk < m ? rk : (m - 1u);
                        out_widx[nf] = (uint32_t)w;
                        nf++;
                        a_lo = a_start;
                        continue;
                    }
                    if (a_start > lo) lo = a_start;
                    if (a_end < hi) hi = a_end;
                }
            }
        }

        while (lo < hi) {
            uint32_t md = (lo + hi) >> 1;
            uint32_t vmd;
            if (md == cached_idx) {
                vmd = cached_val;
            } else {
                vmd = sscm_sef64_get(buf, ef_pos, z, m, l_a, max_hq_a, ncp_a, pcw_a, md);
                cached_idx = md;
                cached_val = vmd;
            }
            if (vmd < target) lo = md + 1u;
            else hi = md;
        }
        a_lo = lo;
        if (lo < z) {
            uint32_t vlo;
            if (lo == cached_idx) {
                vlo = cached_val;
            } else {
                vlo = sscm_sef64_get(buf, ef_pos, z, m, l_a, max_hq_a, ncp_a, pcw_a, lo);
                cached_idx = lo;
                cached_val = vlo;
            }
            if (vlo == target) {
                a_lo = lo + 1u;
                continue;
            }
        }
        uint32_t rk = (target >= lo) ? (target - lo) : 0u;
        if (rk >= m) rk = m - 1u;
        out_ranks[nf] = rk;
        out_widx[nf] = (uint32_t)w;
        nf++;
    }
    return nf;
#endif
}

/* ---------------------------------------------------------------- Lean Multimodal Value Engine (`k <= 22`, `ovf_mode in {0, 1}`) */

typedef struct {
    uint8_t all_ones;
    uint8_t k;
    uint8_t np_u;
    uint8_t ovf_mode;   /* 0 = sparse (idx_w, val_w) pairs, 1 = dense m-bit mask + checkpoints + val_w values */
    uint8_t idx_w;
    uint8_t val_w;
    uint8_t qcw;
    uint8_t ovf_cw;
    uint32_t q1_cnt;
    uint32_t n_ovf;
    uint32_t vmax_base; /* (np_u + 1) << k */
    size_t rpos;
    size_t q1pos;
    size_t q2chk;
    size_t q2pos;
    size_t pbase;       /* ovf_mode == 0: packed pairs; ovf_mode == 1: m-bit ovf_mask */
    size_t ovf_chk;     /* ovf_mode == 1: ncp * ovf_cw checkpoints */
    size_t ovf_vals;    /* ovf_mode == 1: n_ovf * val_w packed excess values */
} sscm_vh;

static inline size_t sscm_vhdr_fallback_ones(sscm_vh *H, size_t end_ret) {
    *H = (sscm_vh){0};
    H->all_ones = 1;
    H->vmax_base = 1u;
    return end_ret;
}

static inline size_t sscm_vhdr(const uint8_t *buf, size_t pos, size_t bit_limit, uint32_t m, sscm_vh *H) {
#if defined(__CPROVER__) && defined(SSCM_VERIFY_ORACLE_TILE_CONTRACT)
    {
        (void)buf; (void)m;
        unsigned sl = 0u;
        unsigned gr = (unsigned)((pos >> 12) & 7u);
        unsigned s  = (unsigned)((pos >> 8) & 3u);
        *H = (sscm_vh){0};
        H->all_ones = g_sscm_vrec_ones[SSCM_VREC_TSLOT(sl, gr, s)];
        H->k = H->all_ones ? 0u : 4u;
        H->vmax_base = H->all_ones ? 1u : 16u;
        H->rpos = pos & ~(size_t)255u;
        return bit_limit;
    }
#else
    if (pos >= bit_limit) return sscm_vhdr_fallback_ones(H, bit_limit + 1u);
    unsigned rem_hdr = (bit_limit - pos < 7u) ? (unsigned)(bit_limit - pos) : 7u;
    unsigned vhdr = (unsigned)sscm_get_bits(buf, pos, rem_hdr);
    if (vhdr & 1u) {
        *H = (sscm_vh){0};
        H->all_ones = 1;
        H->vmax_base = 1u;
        H->rpos = pos + 1u;
        H->pbase = pos + 1u;
        return pos + 1u;
    }
    if (bit_limit - pos < 7u) return sscm_vhdr_fallback_ones(H, bit_limit + 1u);
    unsigned k_hdr = (vhdr >> 1) & 7u;
    unsigned np_u = (vhdr >> 4) & 3u;
    if (np_u > 2u) return sscm_vhdr_fallback_ones(H, bit_limit + 1u);
    unsigned has_ovf = (vhdr >> 6) & 1u;
    unsigned idx_w = (m > 1u) ? (unsigned)sscm_bw32(m - 1u) : 0u;
    unsigned k = k_hdr;
    size_t rpos = pos + 7u;
    if (k_hdr == 7u) {
        if (bit_limit - pos < 11u) return sscm_vhdr_fallback_ones(H, bit_limit + 1u);
        k = 7u + (unsigned)sscm_get_bits(buf, pos + 7u, 4u); /* 7 .. 22 */
        rpos = pos + 11u;
    }
    if ((size_t)k * (size_t)m > bit_limit - rpos) return sscm_vhdr_fallback_ones(H, bit_limit + 1u);
    H->all_ones = 0;
    H->k = (uint8_t)k;
    H->np_u = (uint8_t)np_u;
    H->ovf_mode = 0u;
    H->idx_w = (uint8_t)idx_w;
    H->ovf_cw = 0u;
    H->vmax_base = (uint32_t)((uint64_t)(np_u + 1u) << k);
    H->rpos = rpos;
    size_t qpos = rpos + (size_t)k * (size_t)m;
    size_t opos = qpos;
    H->q1_cnt = 0u;
    H->qcw = 0u;
    H->q1pos = 0u;
    H->q2chk = 0u;
    H->q2pos = 0u;
    H->ovf_chk = 0u;
    H->ovf_vals = 0u;
    if (np_u == 1u) {
        if ((size_t)m > bit_limit - qpos) return sscm_vhdr_fallback_ones(H, bit_limit + 1u);
        H->q1pos = qpos;
        opos = qpos + (size_t)m;
    } else if (np_u == 2u) {
        if ((size_t)idx_w > bit_limit - qpos) return sscm_vhdr_fallback_ones(H, bit_limit + 1u);
        uint32_t q1_cnt = (idx_w ? (uint32_t)sscm_get_bits(buf, qpos, idx_w) : 0u) + 1u;
        if (q1_cnt > m) return sscm_vhdr_fallback_ones(H, bit_limit + 1u);
        size_t q1pos = qpos + idx_w;
        uint32_t ncp = (m - 1u) >> 6;
        unsigned qcw = (m > 64u) ? (unsigned)sscm_bw32(q1_cnt) : 0u;
        size_t need_q = (size_t)m + (size_t)ncp * (size_t)qcw + (size_t)q1_cnt;
        if (need_q > bit_limit - q1pos) return sscm_vhdr_fallback_ones(H, bit_limit + 1u);
        size_t q2chk = q1pos + (size_t)m;
        size_t q2pos = q2chk + (size_t)ncp * (size_t)qcw;
        H->q1_cnt = q1_cnt;
        H->qcw = (uint8_t)qcw;
        H->q1pos = q1pos;
        H->q2chk = q2chk;
        H->q2pos = q2pos;
        opos = q2pos + (size_t)q1_cnt;
    }
    if (has_ovf) {
        if (1u + (size_t)idx_w + 5u > bit_limit - opos) return sscm_vhdr_fallback_ones(H, bit_limit + 1u);
        unsigned ovf_mode = (unsigned)sscm_get_bits(buf, opos, 1u);
        uint32_t n_ovf = (idx_w ? (uint32_t)sscm_get_bits(buf, opos + 1u, idx_w) : 0u) + 1u;
        if (n_ovf > m) return sscm_vhdr_fallback_ones(H, bit_limit + 1u);
        unsigned vw_code = (unsigned)sscm_get_bits(buf, opos + 1u + idx_w, 5u);
        unsigned val_w = (vw_code == 31u) ? 32u : vw_code;
        size_t pbase = opos + 1u + idx_w + 5u;
        H->ovf_mode = (uint8_t)ovf_mode;
        H->n_ovf = n_ovf;
        H->val_w = (uint8_t)val_w;
        H->pbase = pbase;
        if (ovf_mode == 0u) {
            size_t pay = (size_t)n_ovf * (size_t)(idx_w + val_w);
            if (pay > bit_limit - pbase) return sscm_vhdr_fallback_ones(H, bit_limit + 1u);
            return pbase + pay;
        } else {
            uint32_t ncp = (m - 1u) >> 6;
            unsigned ovf_cw = (m > 64u) ? (unsigned)sscm_bw32(n_ovf) : 0u;
            size_t meta = (size_t)m + (size_t)ncp * (size_t)ovf_cw;
            size_t pay = (size_t)n_ovf * (size_t)val_w;
            if (meta > bit_limit - pbase || pay > bit_limit - (pbase + meta)) {
                return sscm_vhdr_fallback_ones(H, bit_limit + 1u);
            }
            H->ovf_cw = (uint8_t)ovf_cw;
            H->ovf_chk = pbase + (size_t)m;
            H->ovf_vals = H->ovf_chk + (size_t)ncp * (size_t)ovf_cw;
            return H->ovf_vals + pay;
        }
    }
    H->n_ovf = 0u;
    H->val_w = 0u;
    H->pbase = opos;
    return opos;
#endif
}

static inline uint32_t sscm_ovf_read(const uint8_t *buf, const sscm_vh *H, uint32_t p, uint32_t m, uint32_t *val_out) {
    unsigned iw = H->idx_w, vw = H->val_w;
    size_t bit_p = H->pbase + (size_t)p * (size_t)(iw + vw);
    uint32_t li, ex;
    if (iw + vw <= 56u) {
        uint64_t raw = (iw + vw) ? sscm_get_bits(buf, bit_p, iw + vw) : 0ULL;
        li = iw ? (uint32_t)(raw & sscm_lowmask(iw)) : 0u;
        ex = vw ? (uint32_t)((raw >> iw) & sscm_lowmask(vw)) : 0u;
    } else {
        li = iw ? (uint32_t)sscm_get_bits(buf, bit_p, iw) : 0u;
        ex = vw ? (uint32_t)sscm_get_bits(buf, bit_p + iw, vw) : 0u;
    }
    uint64_t v64 = (uint64_t)H->vmax_base + 1ULL + (uint64_t)ex;
    *val_out = (v64 <= 0xFFFFFFFFULL) ? (uint32_t)v64 : 0xFFFFFFFFu;
    return li < m ? li : (m - 1u);
}

static inline uint32_t sscm_ovf_lower_bound(const uint8_t *buf, const sscm_vh *H, uint32_t target_idx) {
    if (!H->n_ovf || H->ovf_mode != 0u || target_idx == 0u) return 0u;
    unsigned pe = (unsigned)H->idx_w + (unsigned)H->val_w;
    uint32_t lo = 0u, hi = H->n_ovf;
    while (lo < hi) {
        uint32_t mid = (lo + hi) >> 1;
        uint32_t mid_idx = H->idx_w ? (uint32_t)sscm_get_bits(buf, H->pbase + (size_t)mid * (size_t)pe, H->idx_w) : 0u;
        if (mid_idx < target_idx) lo = mid + 1u;
        else hi = mid;
    }
    return lo;
}

static inline void sscm_planes_to_u32_direct(const uint64_t *R, int k, uint64_t E1, uint64_t E2, unsigned e,
                                             uint32_t base_init, uint32_t *v) {
    SSCM_VERIFY_UNROLL for (unsigned i = 0; i < e; i++) {
        uint32_t acc = base_init;
        SSCM_VERIFY_UNROLL for (int b = 0; b < k; b++) acc += ((uint32_t)((R[b] >> i) & 1ULL)) << b;
        acc += ((uint32_t)((E1 >> i) & 1ULL)) << k;
        acc += ((uint32_t)((E2 >> i) & 1ULL)) << k;
        v[i] = acc;
    }
}

/* Reconstruct `v[0..e)` from transposed planes `R[0..k-1]`, `E1`, `E2` with baseline `base_init` (`1u`).
   Uses 16-wide SIMD transpose across AVX-512, AVX2 (`k >= 1`), and ARM64 NEON (`k >= 1`). */
static inline void sscm_planes_to_u32(const uint64_t *R, int k, uint64_t E1, uint64_t E2, unsigned e,
                                      uint32_t base_init, uint32_t *v) {
    uint64_t r_or = E1 | E2;
    SSCM_VERIFY_UNROLL for (int b = 0; b < k; b++) r_or |= R[b];
    if (r_or == 0ULL) {
        SSCM_VERIFY_UNROLL for (unsigned i = 0; i < e; i++) v[i] = base_init;
        return;
    }
#if SSCM_SIMD_AVX512
    const __m512i vinit = _mm512_set1_epi32((int)base_init);
    const __m512i inc = _mm512_set1_epi32((int)(1u << k));
    SSCM_VERIFY_UNROLL for (unsigned h = 0; h < e; h += 16u) {
        __m512i x = vinit;
        if ((r_or >> h) & 0xFFFFu) {
            SSCM_VERIFY_UNROLL for (int b = 0; b < k; b++) {
                __mmask16 mb = (__mmask16)(R[b] >> h);
                if (mb) x = _mm512_mask_add_epi32(x, mb, x, _mm512_set1_epi32((int)(1u << b)));
            }
            if (E1) x = _mm512_mask_add_epi32(x, (__mmask16)(E1 >> h), x, inc);
            if (E2) x = _mm512_mask_add_epi32(x, (__mmask16)(E2 >> h), x, inc);
        }
        if (e - h >= 16u) _mm512_storeu_si512((void *)(v + h), x);
        else _mm512_mask_storeu_epi32((void *)(v + h), (__mmask16)sscm_lowmask(e - h), x);
    }
#elif SSCM_SIMD_AVX2
    if (k >= 1 && e >= 16u) {
        const __m256i bsel0 = _mm256_setr_epi32(1, 2, 4, 8, 16, 32, 64, 128);
        const __m256i bsel1 = _mm256_setr_epi32(256, 512, 1024, 2048, 4096, 8192, 16384, 32768);
        const __m256i vinit = _mm256_set1_epi32((int)base_init);
        const __m256i vinc = _mm256_set1_epi32((int)(1u << k));
        unsigned h = 0u;
        SSCM_VERIFY_UNROLL for (; h + 16u <= e; h += 16u) {
            if (!((r_or >> h) & 0xFFFFu)) {
                _mm256_storeu_si256((__m256i *)(v + h), vinit);
                _mm256_storeu_si256((__m256i *)(v + h + 8u), vinit);
                continue;
            }
            __m256i x0 = _mm256_setzero_si256();
            __m256i x1 = _mm256_setzero_si256();
            SSCM_VERIFY_UNROLL for (int b = 0; b < k; b++) {
                uint32_t m16 = (uint32_t)((R[b] >> h) & 0xFFFFu);
                if (!m16) continue;
                __m256i vm = _mm256_set1_epi32((int)m16);
                __m256i vb = _mm256_set1_epi32((int)(1u << b));
                x0 = _mm256_or_si256(x0, _mm256_and_si256(_mm256_cmpeq_epi32(_mm256_and_si256(vm, bsel0), bsel0), vb));
                x1 = _mm256_or_si256(x1, _mm256_and_si256(_mm256_cmpeq_epi32(_mm256_and_si256(vm, bsel1), bsel1), vb));
            }
            x0 = _mm256_add_epi32(x0, vinit);
            x1 = _mm256_add_epi32(x1, vinit);
            uint32_t e1_16 = (uint32_t)((E1 >> h) & 0xFFFFu);
            if (e1_16) {
                __m256i vm = _mm256_set1_epi32((int)e1_16);
                x0 = _mm256_add_epi32(x0, _mm256_and_si256(_mm256_cmpeq_epi32(_mm256_and_si256(vm, bsel0), bsel0), vinc));
                x1 = _mm256_add_epi32(x1, _mm256_and_si256(_mm256_cmpeq_epi32(_mm256_and_si256(vm, bsel1), bsel1), vinc));
            }
            uint32_t e2_16 = (uint32_t)((E2 >> h) & 0xFFFFu);
            if (e2_16) {
                __m256i vm = _mm256_set1_epi32((int)e2_16);
                x0 = _mm256_add_epi32(x0, _mm256_and_si256(_mm256_cmpeq_epi32(_mm256_and_si256(vm, bsel0), bsel0), vinc));
                x1 = _mm256_add_epi32(x1, _mm256_and_si256(_mm256_cmpeq_epi32(_mm256_and_si256(vm, bsel1), bsel1), vinc));
            }
            _mm256_storeu_si256((__m256i *)(v + h), x0);
            _mm256_storeu_si256((__m256i *)(v + h + 8u), x1);
        }
        if (h < e) {
#if defined(SSCM_VERIFY_DIRECT_PLANES)
            SSCM_VERIFY_UNROLL for (unsigned i = h; i < e; i++) {
                uint32_t acc = base_init;
                SSCM_VERIFY_UNROLL for (int b = 0; b < k; b++) acc += ((uint32_t)((R[b] >> i) & 1ULL)) << b;
                acc += ((uint32_t)((E1 >> i) & 1ULL)) << k;
                acc += ((uint32_t)((E2 >> i) & 1ULL)) << k;
                v[i] = acc;
            }
#else
            for (unsigned i = h; i < e; i++) v[i] = base_init;
            for (int b = 0; b < k; b++) {
                uint32_t w = (uint32_t)(R[b] >> h);
                while (w) { v[h + (unsigned)ctz32(w)] += 1u << b; w &= w - 1u; }
            }
            if (E1) { uint32_t w = (uint32_t)(E1 >> h); while (w) { v[h + (unsigned)ctz32(w)] += 1u << k; w &= w - 1u; } }
            if (E2) { uint32_t w = (uint32_t)(E2 >> h); while (w) { v[h + (unsigned)ctz32(w)] += 1u << k; w &= w - 1u; } }
#endif
        }
        return;
    }
#if defined(SSCM_VERIFY_DIRECT_PLANES)
    sscm_planes_to_u32_direct(R, k, E1, E2, e, base_init, v);
#else
    for (unsigned i = 0; i < e; i++) v[i] = base_init;
    for (int b = 0; b < k; b++) { uint64_t w = R[b]; while (w) { v[ctz64(w)] += 1u << b; w &= w - 1ULL; } }
    if (E1) { uint64_t w = E1; while (w) { v[ctz64(w)] += 1u << k; w &= w - 1ULL; } }
    if (E2) { uint64_t w = E2; while (w) { v[ctz64(w)] += 1u << k; w &= w - 1ULL; } }
#endif
#elif SSCM_ARM64_NEON
    if (k >= 1 && e >= 16u) {
        static const uint32_t bsel_arr[16] = {
            1u, 2u, 4u, 8u, 16u, 32u, 64u, 128u,
            256u, 512u, 1024u, 2048u, 4096u, 8192u, 16384u, 32768u
        };
        const uint32x4_t bsel0 = vld1q_u32(bsel_arr + 0);
        const uint32x4_t bsel1 = vld1q_u32(bsel_arr + 4);
        const uint32x4_t bsel2 = vld1q_u32(bsel_arr + 8);
        const uint32x4_t bsel3 = vld1q_u32(bsel_arr + 12);
        const uint32x4_t vinit = vdupq_n_u32(base_init);
        const uint32x4_t vinc = vdupq_n_u32(1u << k);
        unsigned h = 0u;
        SSCM_VERIFY_UNROLL for (; h + 16u <= e; h += 16u) {
            if (!((r_or >> h) & 0xFFFFu)) {
                vst1q_u32(v + h, vinit);
                vst1q_u32(v + h + 4u, vinit);
                vst1q_u32(v + h + 8u, vinit);
                vst1q_u32(v + h + 12u, vinit);
                continue;
            }
            uint32x4_t x0 = vdupq_n_u32(0u), x1 = vdupq_n_u32(0u), x2 = vdupq_n_u32(0u), x3 = vdupq_n_u32(0u);
            SSCM_VERIFY_UNROLL for (int b = 0; b < k; b++) {
                uint32_t m16 = (uint32_t)((R[b] >> h) & 0xFFFFu);
                if (!m16) continue;
                uint32x4_t vm = vdupq_n_u32(m16);
                uint32x4_t vb = vdupq_n_u32(1u << b);
                x0 = vorrq_u32(x0, vandq_u32(vtstq_u32(vm, bsel0), vb));
                x1 = vorrq_u32(x1, vandq_u32(vtstq_u32(vm, bsel1), vb));
                x2 = vorrq_u32(x2, vandq_u32(vtstq_u32(vm, bsel2), vb));
                x3 = vorrq_u32(x3, vandq_u32(vtstq_u32(vm, bsel3), vb));
            }
            x0 = vaddq_u32(x0, vinit);
            x1 = vaddq_u32(x1, vinit);
            x2 = vaddq_u32(x2, vinit);
            x3 = vaddq_u32(x3, vinit);
            uint32_t e1_16 = (uint32_t)((E1 >> h) & 0xFFFFu);
            if (e1_16) {
                uint32x4_t vm = vdupq_n_u32(e1_16);
                x0 = vaddq_u32(x0, vandq_u32(vtstq_u32(vm, bsel0), vinc));
                x1 = vaddq_u32(x1, vandq_u32(vtstq_u32(vm, bsel1), vinc));
                x2 = vaddq_u32(x2, vandq_u32(vtstq_u32(vm, bsel2), vinc));
                x3 = vaddq_u32(x3, vandq_u32(vtstq_u32(vm, bsel3), vinc));
            }
            uint32_t e2_16 = (uint32_t)((E2 >> h) & 0xFFFFu);
            if (e2_16) {
                uint32x4_t vm = vdupq_n_u32(e2_16);
                x0 = vaddq_u32(x0, vandq_u32(vtstq_u32(vm, bsel0), vinc));
                x1 = vaddq_u32(x1, vandq_u32(vtstq_u32(vm, bsel1), vinc));
                x2 = vaddq_u32(x2, vandq_u32(vtstq_u32(vm, bsel2), vinc));
                x3 = vaddq_u32(x3, vandq_u32(vtstq_u32(vm, bsel3), vinc));
            }
            vst1q_u32(v + h, x0);
            vst1q_u32(v + h + 4u, x1);
            vst1q_u32(v + h + 8u, x2);
            vst1q_u32(v + h + 12u, x3);
        }
        if (h < e) {
#if defined(SSCM_VERIFY_DIRECT_PLANES)
            SSCM_VERIFY_UNROLL for (unsigned i = h; i < e; i++) {
                uint32_t acc = base_init;
                SSCM_VERIFY_UNROLL for (int b = 0; b < k; b++) acc += ((uint32_t)((R[b] >> i) & 1ULL)) << b;
                acc += ((uint32_t)((E1 >> i) & 1ULL)) << k;
                acc += ((uint32_t)((E2 >> i) & 1ULL)) << k;
                v[i] = acc;
            }
#else
            for (unsigned i = h; i < e; i++) v[i] = base_init;
            for (int b = 0; b < k; b++) {
                uint32_t w = (uint32_t)(R[b] >> h);
                while (w) { v[h + (unsigned)ctz32(w)] += 1u << b; w &= w - 1u; }
            }
            if (E1) { uint32_t w = (uint32_t)(E1 >> h); while (w) { v[h + (unsigned)ctz32(w)] += 1u << k; w &= w - 1u; } }
            if (E2) { uint32_t w = (uint32_t)(E2 >> h); while (w) { v[h + (unsigned)ctz32(w)] += 1u << k; w &= w - 1u; } }
#endif
        }
        return;
    }
#if defined(SSCM_VERIFY_DIRECT_PLANES)
    sscm_planes_to_u32_direct(R, k, E1, E2, e, base_init, v);
#else
    for (unsigned i = 0; i < e; i++) v[i] = base_init;
    for (int b = 0; b < k; b++) { uint64_t w = R[b]; while (w) { v[ctz64(w)] += 1u << b; w &= w - 1ULL; } }
    if (E1) { uint64_t w = E1; while (w) { v[ctz64(w)] += 1u << k; w &= w - 1ULL; } }
    if (E2) { uint64_t w = E2; while (w) { v[ctz64(w)] += 1u << k; w &= w - 1ULL; } }
#endif
#else
#if defined(SSCM_FORCE_SCALAR) && defined(SSCM_VERIFY_DIRECT_PLANES)
    sscm_planes_to_u32_direct(R, k, E1, E2, e, base_init, v);
#else
    for (unsigned i = 0; i < e; i++) v[i] = base_init;
    for (int b = 0; b < k; b++) { uint64_t w = R[b]; while (w) { v[ctz64(w)] += 1u << b; w &= w - 1ULL; } }
    if (E1) { uint64_t w = E1; while (w) { v[ctz64(w)] += 1u << k; w &= w - 1ULL; } }
    if (E2) { uint64_t w = E2; while (w) { v[ctz64(w)] += 1u << k; w &= w - 1ULL; } }
#endif
#endif
}

#if defined(__CPROVER__) && defined(SSCM_VERIFY_DIRECT_PLANES)
static inline void sscm_read_planes_small_m(
    const uint8_t *buf, size_t rpos, uint32_t m, int k, uint64_t R[SSCM_MAX_K]
) {
    uint64_t emask = sscm_lowmask(m);
    unsigned uk = (unsigned)k;
    unsigned k_lo = (uk < 11u) ? uk : 11u;
    uint64_t raw_lo = (k_lo > 0u) ? sscm_get_bits(buf, rpos, k_lo * m) : 0ULL;
    for (unsigned b = 0u; b < k_lo; b++) R[b] = (raw_lo >> (b * m)) & emask;
    if (uk > 11u) {
        unsigned k_hi = uk - 11u;
        uint64_t raw_hi = sscm_get_bits(buf, rpos + (size_t)(11u * m), k_hi * m);
        for (unsigned b = 0u; b < k_hi; b++) R[11u + b] = (raw_hi >> (b * m)) & emask;
    }
}

static inline uint64_t sscm_read_planes_and_or_small_m(
    const uint8_t *buf, size_t rpos, uint32_t m, int k, uint64_t R[SSCM_MAX_K]
) {
    sscm_read_planes_small_m(buf, rpos, m, k, R);
    uint64_t r_or = 0ULL;
    for (int b = 0; b < k; b++) r_or |= R[b];
    return r_or;
}

static inline uint32_t sscm_read_plane_point_small_m(
    const uint8_t *buf, size_t rpos, uint32_t m, int k, uint32_t i
) {
    uint64_t R_pt[SSCM_MAX_K];
    sscm_read_planes_small_m(buf, rpos, m, k, R_pt);
    uint32_t r = 0u;
    for (int b = 0; b < k; b++) r |= (uint32_t)((R_pt[b] >> i) & 1ULL) << b;
    return r;
}

static inline uint64_t sscm_read_planes_col_or_small_m(
    const uint8_t *buf, size_t rpos, uint32_t m, unsigned uk
) {
    unsigned k_lo = (uk < 11u) ? uk : 11u;
    uint64_t raw_lo = (k_lo > 0u) ? sscm_get_bits(buf, rpos, k_lo * m) : 0ULL;
    uint64_t raw_hi = (uk > 11u) ? sscm_get_bits(buf, rpos + (size_t)(11u * m), (uk - 11u) * m) : 0ULL;
    uint64_t r_chk = raw_lo | raw_hi;
    uint64_t emask = sscm_lowmask(m);
    uint64_t acc = 0ULL;
    for (unsigned b = 0u; b < 11u; b++) acc |= (r_chk >> (b * m)) & emask;
    return acc;
}

static inline void sscm_apply_mov_small_m(
    const uint8_t *buf, const sscm_vh *H, uint64_t M_ov, unsigned e, uint32_t *ov_cur, uint32_t *v
) {
    const unsigned vw = H->val_w;
    const uint64_t vmb1 = (uint64_t)H->vmax_base + 1ULL;
    for (unsigned bi = 0u; bi < e; bi++) {
        if (((M_ov >> bi) & 1ULL) && *ov_cur < H->n_ovf) {
            uint64_t ex = vw ? sscm_get_bits(buf, H->ovf_vals + (size_t)(*ov_cur) * (size_t)vw, vw) : 0ULL;
            uint64_t v64 = vmb1 + ex;
            v[bi] = (v64 <= 0xFFFFFFFFULL) ? (uint32_t)v64 : 0xFFFFFFFFu;
            (*ov_cur)++;
        }
    }
}
#endif

static inline void sscm_values_from_vh(const uint8_t *buf, const sscm_vh *H, uint32_t m, uint32_t *vals) {
#if defined(__CPROVER__) && defined(SSCM_VERIFY_ORACLE_TILE_CONTRACT)
    {
        (void)buf;
        if (H->all_ones) {
            for (uint32_t i = 0; i < m; i++) vals[i] = 1u;
            return;
        }
        unsigned sl = 0u;
        unsigned gr = (unsigned)((H->rpos >> 12) & 7u);
        unsigned s  = (unsigned)((H->rpos >> 8) & 3u);
        unsigned ebase = SSCM_VREC_ESLOT(sl, gr, s, 0u);
        for (uint32_t i = 0; i < m; i++) vals[i] = g_sscm_vrec_vals[ebase + i];
        return;
    }
#else
    if (H->all_ones) {
        for (uint32_t i = 0; i < m; i++) vals[i] = 1u;
        return;
    }
    const int k = H->k, np_u = H->np_u;
    const size_t rpos = H->rpos;
    uint32_t rk = 0u;
    uint32_t ov_cur = 0u, next_ov_idx = ~0u, next_ov_val = 0u;
    if (H->n_ovf && H->ovf_mode == 0u) next_ov_idx = sscm_ovf_read(buf, H, 0u, m, &next_ov_val);

    for (uint32_t o = 0; o < m; o += 64u) {
        unsigned e = m - o < 64u ? m - o : 64u;
        uint64_t R[SSCM_MAX_K];
#if defined(__CPROVER__) && defined(SSCM_VERIFY_DIRECT_PLANES)
        if (m <= 5u && o == 0u) {
            sscm_read_planes_small_m(buf, rpos, m, k, R);
        } else
#endif
        for (int b = 0; b < k; b++) R[b] = sscm_get_bits(buf, rpos + (size_t)b * (size_t)m + o, e);
        uint64_t E1 = (np_u >= 1) ? sscm_get_bits(buf, H->q1pos + o, e) : 0ULL;
        uint64_t E2 = 0ULL;
        if (np_u == 2 && E1) {
            unsigned n1 = (unsigned)popcount64(E1);
            if (rk < H->q1_cnt) {
                unsigned nr = H->q1_cnt - rk < n1 ? (unsigned)(H->q1_cnt - rk) : n1;
                uint64_t X2 = sscm_get_bits(buf, H->q2pos + rk, nr);
                E2 = pdep64(X2, E1);
            }
            rk += n1;
        }
        uint32_t *v = vals + o;
        sscm_planes_to_u32(R, k, E1, E2, e, 1u, v);
        if (H->n_ovf) {
            if (H->ovf_mode == 1u) {
                uint64_t M_ov = sscm_get_bits(buf, H->pbase + o, e);
                const unsigned vw = H->val_w;
                const uint64_t vmb1 = (uint64_t)H->vmax_base + 1ULL;
#if defined(__CPROVER__) && defined(SSCM_VERIFY_DIRECT_PLANES)
                sscm_apply_mov_small_m(buf, H, M_ov, e, &ov_cur, v);
#else
                for (uint64_t w = M_ov; w && ov_cur < H->n_ovf; w &= w - 1ULL) {
                    unsigned bi = (unsigned)ctz64(w);
                    uint64_t ex = vw ? sscm_get_bits(buf, H->ovf_vals + (size_t)ov_cur * (size_t)vw, vw) : 0ULL;
                    uint64_t v64 = vmb1 + ex;
                    v[bi] = (v64 <= 0xFFFFFFFFULL) ? (uint32_t)v64 : 0xFFFFFFFFu;
                    ov_cur++;
                }
#endif
            } else {
                while (ov_cur < H->n_ovf && next_ov_idx < o + e) {
                    if (next_ov_idx >= o) vals[next_ov_idx] = next_ov_val;
                    ov_cur++;
                    next_ov_idx = (ov_cur < H->n_ovf) ? sscm_ovf_read(buf, H, ov_cur, m, &next_ov_val) : ~0u;
                }
            }
        }
    }
#endif
}

static inline size_t sscm_values(const uint8_t *buf, size_t pos, size_t bit_limit, uint32_t m, uint32_t *vals) {
    sscm_vh H;
    size_t end_pos = sscm_vhdr(buf, pos, bit_limit, m, &H);
    sscm_values_from_vh(buf, &H, m, vals);
    return end_pos;
}

/* Point value decode at rank `i` (`0 <= i < m`) given a pre-parsed `sscm_vh *H` (amortizes `sscm_vhdr` across `nf` hits!). */
static inline uint32_t sscm_value_at_vh(const uint8_t *buf, const sscm_vh *H, uint32_t m, uint32_t i) {
#if defined(__CPROVER__) && defined(SSCM_VERIFY_ORACLE_TILE_CONTRACT)
    {
        (void)buf; (void)m;
        if (H->all_ones) return 1u;
        unsigned sl = 0u;
        unsigned gr = (unsigned)((H->rpos >> 12) & 7u);
        unsigned s  = (unsigned)((H->rpos >> 8) & 3u);
        return g_sscm_vrec_vals[SSCM_VREC_ESLOT(sl, gr, s, i)];
    }
#else
    if (H->all_ones) return 1u;
    if (H->n_ovf) {
        if (H->ovf_mode == 1u) {
            if (sscm_get_bits(buf, H->pbase + i, 1u)) {
                uint32_t c = i >> 6;
                uint32_t o = c << 6;
                uint32_t ov_rk = (c == 0u || H->ovf_cw == 0u)
                                     ? 0u
                                     : (uint32_t)sscm_get_bits(buf, H->ovf_chk + (size_t)(c - 1u) * H->ovf_cw, H->ovf_cw);
                if (i > o) {
                    ov_rk += (uint32_t)popcount64(sscm_get_bits(buf, H->pbase + o, i - o));
                }
                uint64_t ex = (H->val_w && ov_rk < H->n_ovf)
                                  ? sscm_get_bits(buf, H->ovf_vals + (size_t)ov_rk * (size_t)H->val_w, H->val_w)
                                  : 0ULL;
                uint64_t v64 = (uint64_t)H->vmax_base + 1ULL + ex;
                return (v64 <= 0xFFFFFFFFULL) ? (uint32_t)v64 : 0xFFFFFFFFu;
            }
        } else {
            uint32_t p = sscm_ovf_lower_bound(buf, H, i);
            if (p < H->n_ovf) {
                uint32_t ov_val = 0u;
                uint32_t ov_idx = sscm_ovf_read(buf, H, p, m, &ov_val);
                if (ov_idx == i) return ov_val;
            }
        }
    }
    uint32_t r = 0u;
#if defined(__CPROVER__) && defined(SSCM_VERIFY_DIRECT_PLANES)
    if (m <= 5u && H->k > 0u) {
        r = sscm_read_plane_point_small_m(buf, H->rpos, m, (int)H->k, i);
    } else
#endif
    for (int b = 0; b < (int)H->k; b++) r |= (uint32_t)sscm_get_bits(buf, H->rpos + (size_t)b * (size_t)m + i, 1u) << b;
    uint32_t q = 0u;
    if (H->np_u == 1u) {
        q = (uint32_t)sscm_get_bits(buf, H->q1pos + i, 1u);
    } else if (H->np_u == 2u) {
        if (sscm_get_bits(buf, H->q1pos + i, 1u)) {
            uint32_t c = i >> 6;
            uint32_t o = c << 6;
            uint32_t rk = (c == 0u || H->qcw == 0u)
                              ? 0u
                              : (uint32_t)sscm_get_bits(buf, H->q2chk + (size_t)(c - 1u) * H->qcw, H->qcw);
            if (i > o) {
                uint64_t w1 = sscm_get_bits(buf, H->q1pos + o, i - o);
                rk += (uint32_t)popcount64(w1);
            }
            q = 1u + (rk < H->q1_cnt ? (uint32_t)sscm_get_bits(buf, H->q2pos + rk, 1u) : 0u);
        }
    }
    return 1u + r + (q << H->k);
#endif
}

/* Decode one 64-element value chunk `[o, o + e)` for `count == 1` algebraic factoring (`matmul` / `rmatmul`):
   returns bitmask `gt1` (`bits in 0..e-1` where `count >= 2`), filling `vv[bi]` ONLY for set bits `bi` of `gt1`.
   Guard #2: uses parallel SIMD `sscm_planes_to_u32` when `H->k >= 5` and fast sparse bit-scan when `H->k < 5`. */
static inline void sscm_vchunk_gt1_small_k(const uint64_t *Rb, int vk, uint64_t gt1, uint64_t E1, uint64_t E2,
                                           unsigned e, uint32_t vv[64]) {
#if SSCM_SIMD_AVX512
    const __m512i inc = _mm512_set1_epi32(1 << vk);
    SSCM_VERIFY_UNROLL for (unsigned h = 0; h < e; h += 16u) {
        if (!((gt1 >> h) & 0xFFFFu)) continue;
        __m512i x = _mm512_set1_epi32(1);
        SSCM_VERIFY_UNROLL for (int b = 0; b < vk; b++)
            x = _mm512_mask_add_epi32(x, (__mmask16)(Rb[b] >> h), x, _mm512_set1_epi32(1 << b));
        if (E1) x = _mm512_mask_add_epi32(x, (__mmask16)(E1 >> h), x, inc);
        if (E2) x = _mm512_mask_add_epi32(x, (__mmask16)(E2 >> h), x, inc);
        _mm512_storeu_si512((void *)(vv + h), x);
    }
#elif defined(SSCM_VERIFY_DIRECT_PLANES)
    SSCM_VERIFY_UNROLL for (unsigned i = 0; i < e; i++) {
        if ((gt1 >> i) & 1ULL) {
            uint32_t acc = 1u;
            SSCM_VERIFY_UNROLL for (int b = 0; b < vk; b++) acc += ((uint32_t)((Rb[b] >> i) & 1ULL)) << b;
            acc += ((uint32_t)((E1 >> i) & 1ULL)) << vk;
            acc += ((uint32_t)((E2 >> i) & 1ULL)) << vk;
            vv[i] = acc;
        }
    }
#else
    (void)e;
    for (uint64_t w = gt1; w; w &= w - 1ULL) vv[ctz64(w)] = 1u;
    for (int b = 0; b < vk; b++) { uint64_t w = Rb[b]; while (w) { vv[ctz64(w)] += 1u << b; w &= w - 1ULL; } }
    if (E1) { uint64_t w = E1; while (w) { vv[ctz64(w)] += 1u << vk; w &= w - 1ULL; } }
    if (E2) { uint64_t w = E2; while (w) { vv[ctz64(w)] += 1u << vk; w &= w - 1ULL; } }
#endif
}

static inline uint64_t sscm_vchunk_gt1(const uint8_t *buf, const sscm_vh *H, uint32_t m, uint32_t o, unsigned e,
                                       uint32_t *rk, uint32_t *ov_cur, uint32_t *next_ov_idx, uint32_t *next_ov_val,
                                       uint32_t vv[64]) {
#if defined(__CPROVER__) && defined(SSCM_VERIFY_ORACLE_TILE_CONTRACT)
    {
        (void)buf; (void)m; (void)rk; (void)ov_cur; (void)next_ov_idx; (void)next_ov_val;
        if (H->all_ones) return 0ULL;
        unsigned sl = 0u;
        unsigned gr = (unsigned)((H->rpos >> 12) & 7u);
        unsigned s  = (unsigned)((H->rpos >> 8) & 3u);
        unsigned ebase = SSCM_VREC_ESLOT(sl, gr, s, o);
        uint64_t gt1 = 0ULL;
        for (unsigned j = 0; j < e; j++) {
            uint32_t v = g_sscm_vrec_vals[ebase + j];
            if (v > 1u) {
                vv[j] = v;
                gt1 |= (1ULL << j);
            }
        }
        return gt1;
    }
#else
    if (H->all_ones) return 0ULL;
    const int vk = H->k, np_u = H->np_u;
    const uint64_t emask = sscm_lowmask(e);
    uint64_t Rb[SSCM_MAX_K], r_or = 0ULL;
#if defined(__CPROVER__) && defined(SSCM_VERIFY_DIRECT_PLANES)
    if (m <= 5u && o == 0u) {
        r_or = sscm_read_planes_and_or_small_m(buf, H->rpos, m, vk, Rb);
    } else
#endif
    for (int b = 0; b < vk; b++) {
        Rb[b] = sscm_get_bits(buf, H->rpos + (size_t)b * (size_t)m + o, e);
        r_or |= Rb[b];
    }
    uint64_t E1 = (np_u >= 1) ? sscm_get_bits(buf, H->q1pos + o, e) : 0ULL;
    uint64_t E2 = 0ULL;
    if (np_u == 2 && E1) {
        unsigned n1 = (unsigned)popcount64(E1);
        if (*rk < H->q1_cnt) {
            unsigned nr = H->q1_cnt - *rk < n1 ? (unsigned)(H->q1_cnt - *rk) : n1;
            uint64_t X2 = sscm_get_bits(buf, H->q2pos + *rk, nr);
            E2 = pdep64(X2, E1);
        }
        *rk += n1;
    }
    uint64_t gt1 = (r_or | E1) & emask;
    uint64_t M_ov = (H->n_ovf && H->ovf_mode == 1u) ? (sscm_get_bits(buf, H->pbase + o, e) & emask) : 0ULL;
    const int has_ov0 = (H->n_ovf && H->ovf_mode == 0u && *ov_cur < H->n_ovf && *next_ov_idx < o + e);
    if (!gt1 && !M_ov && !has_ov0) return 0ULL;

    if (gt1) {
        if (vk >= 5) {
            sscm_planes_to_u32(Rb, vk, E1, E2, e, 1u, vv);
        } else {
            sscm_vchunk_gt1_small_k(Rb, vk, gt1, E1, E2, e, vv);
        }
    }

    if (M_ov) {
        const unsigned vw = H->val_w;
        const uint64_t vmb1 = (uint64_t)H->vmax_base + 1ULL;
        gt1 |= M_ov;
#if defined(__CPROVER__) && defined(SSCM_VERIFY_DIRECT_PLANES)
        sscm_apply_mov_small_m(buf, H, M_ov, e, ov_cur, vv);
#else
        for (uint64_t w = M_ov; w && *ov_cur < H->n_ovf; w &= w - 1ULL) {
            unsigned bi = (unsigned)ctz64(w);
            uint64_t ex = vw ? sscm_get_bits(buf, H->ovf_vals + (size_t)(*ov_cur) * (size_t)vw, vw) : 0ULL;
            uint64_t v64 = vmb1 + ex;
            vv[bi] = (v64 <= 0xFFFFFFFFULL) ? (uint32_t)v64 : 0xFFFFFFFFu;
            (*ov_cur)++;
        }
#endif
    } else if (has_ov0) {
        while (*ov_cur < H->n_ovf && *next_ov_idx < o + e) {
            if (*next_ov_idx >= o) {
                unsigned bi = (unsigned)(*next_ov_idx - o);
                vv[bi] = *next_ov_val;
                gt1 |= (1ULL << bi);
            }
            (*ov_cur)++;
            *next_ov_idx = (*ov_cur < H->n_ovf) ? sscm_ovf_read(buf, H, *ov_cur, m, next_ov_val) : ~0u;
        }
    }
    return gt1 & emask;
#endif
}

/* Decode positions `ids[0..m)` and optionally `vals[0..m)` for tile `s` of grid-row chunk `R`. */
static inline uint32_t sscm_tile(const uint8_t *buf, sscm_rec *R, int s, uint32_t U, uint32_t *ids, uint32_t *vals,
                                sscm_scratch *sc, size_t *vpos) {
#if defined(__CPROVER__) && defined(SSCM_VERIFY_ORACLE_TILE_CONTRACT)
    {
        (void)buf; (void)U; (void)sc;
        if (!((R->tile_mask >> s) & 1ULL)) {
            if (vpos) *vpos = 0u;
            return 0u;
        }
        unsigned sl = 0u;
        unsigned gr = (unsigned)((R->tile_pos[s] >> 12) & 7u);
        unsigned ebase = SSCM_VREC_ESLOT(sl, gr, s, 0u);
        uint32_t m = R->tile_nnz[s];
        for (uint32_t j = 0; j < m; j++) ids[j] = g_sscm_vrec_ids[ebase + j];
        if (vals) {
            for (uint32_t j = 0; j < m; j++) vals[j] = g_sscm_vrec_vals[ebase + j];
        }
        if (vpos) *vpos = R->tile_pos[s];
        return m;
    }
#else
    if (!((R->tile_mask >> s) & 1ULL)) {
        if (vpos) *vpos = 0u;
        return 0u;
    }
    size_t pos = R->tile_pos[s];
    size_t limit = R->tile_end[s];
    uint32_t m = R->tile_nnz[s];
    int tag = R->tag[s];
    if (tag == SSCM_TAG_BITMAP64) {
        size_t bpos = sscm_bitmap_bpos(pos, m, U);
        if (bpos > limit || (size_t)U > limit - bpos) {
            R->corrupt = 1;
            if (vpos) *vpos = limit;
            return 0u;
        }
        uint32_t got = sscm_bitmap_ids(buf, bpos, U, m, ids);
        if (got < m) {
            R->corrupt = 1;
            for (; got < m; got++) ids[got] = U - 1u;
        }
        pos = bpos + U;
    } else if (tag == SSCM_TAG_SEF64) {
        pos = sscm_sef64_decode(buf, pos, limit, m, U, ids, &R->corrupt);
    } else if (tag == SSCM_TAG_ABSEF64) {
        uint32_t z = U - m;
        if (z == 0u) {
            sscm_emit_iota_u32(ids, 0u, U);
        } else {
            pos = sscm_absef_sefpos(pos, m, U);
            uint8_t abs_corrupt = 0;
            pos = sscm_sef64_decode(buf, pos, limit, z, U, sc->x, &abs_corrupt);
            if (!abs_corrupt) {
                /* Bitmap-free contiguous ascending run emission (`[cur, xa)` between sorted absent IDs) */
                const uint32_t *ax = sc->x;
                uint32_t cur = 0u, got = 0u;
                for (uint32_t a = 0; a < z; a++) {
                    uint32_t xa = ax[a];
                    if (xa >= U || xa < cur) {
                        abs_corrupt = 1;
                        break;
                    }
                    uint32_t run = xa - cur;
                    if (run > m - got) {
                        abs_corrupt = 1;
                        break;
                    }
                    if (run) sscm_emit_iota_u32(ids + got, cur, run);
                    got += run;
                    cur = xa + 1u;
                }
                if (!abs_corrupt) {
                    uint32_t tail = U - cur;
                    if (tail != m - got) {
                        abs_corrupt = 1;
                    } else if (tail) {
                        sscm_emit_iota_u32(ids + got, cur, tail);
                    }
                }
            }
            if (abs_corrupt) {
                R->corrupt = 1;
                sscm_emit_iota_u32(ids, 0u, m);
            }
        }
    } else {
        R->corrupt = 1;
        if (vpos) *vpos = limit;
        return 0u;
    }
    if (vpos) *vpos = pos;
    if (vals && m) {
        size_t vend = sscm_values(buf, pos, limit, m, vals);
        if (vend != limit) R->corrupt = 1;
    }
    return m;
#endif
}

/* ---------------------------------------------------------------- Multi-Row Tile Grid (`L.tile_height_shift > 0`) Zone-0 & L1 Bucket Cache */

/* Open grid-row chunk `ps` (`0 <= ps < St->grid_rows`) where tile `s` has physical universe
   `Us = (col_cuts[s + 1] - col_cuts[s]) << L->tile_height_shift`. */
SSCM_INLINE const uint8_t *sscm_rec_open_tr(const sscm_store *St, int64_t ps, uint64_t want_mask, sscm_rec *R) {
    return sscm_rec_open_impl(St, ps, want_mask, St->L.tile_height_shift, R);
}

#ifndef SSCM_TR_MAX_B
#ifdef __CPROVER__
#define SSCM_TR_MAX_B 8u
#else
#define SSCM_TR_MAX_B 64u
#endif
#endif

typedef struct {
    int64_t ps;
    uint64_t mask;
    uint8_t has_vals;
    uint8_t corrupt;
    uint8_t mem_err;
    uint32_t off[SSCM_TR_MAX_B + 1u];
    int32_t *sids;
    uint32_t *vals;
    int32_t *tmp_sid;
    uint32_t *tmp_val;
    uint8_t *tmp_lr;
    uint32_t cap;
#ifdef __CPROVER__
    int32_t row_sids[32];
    uint32_t row_vals[32];
#endif
} sscm_tr_cache;

static inline void sscm_tr_cache_init(sscm_tr_cache *C) {
    *C = (sscm_tr_cache){0};
    C->ps = -1;
}

static inline void sscm_tr_cache_free(sscm_tr_cache *C) {
    free(C->sids);
    free(C->vals);
    free(C->tmp_sid);
    free(C->tmp_val);
    free(C->tmp_lr);
    *C = (sscm_tr_cache){0};
    C->ps = -1;
}

static inline int sscm_tr_cache_reserve(sscm_tr_cache *C, uint32_t need) {
    if (need <= C->cap) return SSCM_OK;
#ifdef __CPROVER__
#ifndef SSCM_CBMC_COVER_PASS
    __CPROVER_assert(need <= 32u, "cbmc small-store tr_cache need <= 32");
#endif
    if (C->cap >= 32u) return SSCM_OK;
    free(C->sids); free(C->vals); free(C->tmp_sid); free(C->tmp_val); free(C->tmp_lr);
    C->sids = (int32_t *)malloc(32u * sizeof(int32_t));
    C->vals = (uint32_t *)malloc(32u * sizeof(uint32_t));
    C->tmp_sid = (int32_t *)malloc(32u * sizeof(int32_t));
    C->tmp_val = (uint32_t *)malloc(32u * sizeof(uint32_t));
    C->tmp_lr = (uint8_t *)malloc(32u * sizeof(uint8_t));
    C->cap = 32u;
    return SSCM_OK;
#else
    size_t nc = (size_t)need + ((size_t)need >> 1) + 256u;
    int32_t *ns = (int32_t *)realloc(C->sids, sizeof(int32_t) * nc);
    uint32_t *nv = (uint32_t *)realloc(C->vals, sizeof(uint32_t) * nc);
    int32_t *nts = (int32_t *)realloc(C->tmp_sid, sizeof(int32_t) * nc);
    uint32_t *ntv = (uint32_t *)realloc(C->tmp_val, sizeof(uint32_t) * nc);
    uint8_t *ntl = (uint8_t *)realloc(C->tmp_lr, sizeof(uint8_t) * nc);
    if (ns) C->sids = ns;
    if (nv) C->vals = nv;
    if (nts) C->tmp_sid = nts;
    if (ntv) C->tmp_val = ntv;
    if (ntl) C->tmp_lr = ntl;
    if (!ns || !nv || !nts || !ntv || !ntl) {
        C->mem_err = 1;
        return SSCM_ENOMEM;
    }
    C->cap = (uint32_t)nc;
    return SSCM_OK;
#endif
}

/* Retrieve strictly ascending `(sids[0..m), vals[0..m))` for stored row `sr` (`0 <= sr < St->n_rows`)
   inside a multi-row tile store (`St->L.tile_height_shift > 0`). When `share_next != 0`, buckets all `B` rows of `ps`
   into L1 cache so subsequent rows in `ps` return in 3 instructions; when `share_next == 0`, extracts
   only `lr = sr & (B - 1)` directly using `sscm_value_at_vh` without decoding unused tile value blocks! */
static inline int sscm_tr_get_row(
    sscm_tr_cache *C,
    const sscm_store *St,
    int64_t sr,
    uint64_t want_mask,
    int need_vals,
    int share_next,
    sscm_scratch *sc,
    const int32_t **out_sids,
    const uint32_t **out_vals,
    uint32_t *out_m
) {
    const unsigned tr_shift = St->L.tile_height_shift;
    const uint32_t B = 1u << tr_shift;
    const uint32_t tr_mask = B - 1u;
#if defined(__CPROVER__) && !defined(SSCM_CBMC_COVER_PASS)
    __CPROVER_assert(B <= SSCM_TR_MAX_B, "cbmc tr_get_row B <= SSCM_TR_MAX_B");
#endif
    const int64_t ps = sr >> tr_shift;
    const uint32_t lr = (uint32_t)sr & tr_mask;

    if (C->ps == ps && C->mask == want_mask && (!need_vals || C->has_vals)) {
        uint32_t i0 = C->off[lr], i1 = C->off[lr + 1u];
#ifdef __CPROVER__
        uint32_t m_hit = i1 - i0;
        for (uint32_t q = 0u; q < m_hit; q++) {
            C->row_sids[q] = C->sids[i0 + q];
            if (need_vals) C->row_vals[q] = C->vals[i0 + q];
        }
        *out_sids = C->row_sids;
        *out_vals = C->row_vals;
        *out_m = m_hit;
#else
        *out_sids = C->sids + i0;
        *out_vals = C->vals + i0;
        *out_m = i1 - i0;
#endif
        return SSCM_OK;
    }

    sscm_rec R;
    const uint8_t *buf = sscm_rec_open_tr(St, ps, want_mask, &R);
    C->corrupt |= R.corrupt;
    uint64_t mk = R.tile_mask & want_mask;

    if (!share_next) {
        C->ps = -1;
        if (!mk) {
            *out_sids = C->sids;
            *out_vals = C->vals;
            *out_m = 0u;
            return SSCM_OK;
        }
        uint64_t ub64 = 0ULL;
        for (uint64_t t = mk; t; t &= t - 1ULL) ub64 += R.tile_nnz[ctz64(t)];
        if (ub64 > 0x3FFFFFFFULL) {
            C->corrupt = 1;
            *out_m = 0u;
            return SSCM_OK;
        }
        if (sscm_tr_cache_reserve(C, (uint32_t)(ub64 > 0ULL ? ub64 : 1ULL)) != SSCM_OK) {
            *out_m = 0u;
            return SSCM_ENOMEM;
        }
        uint32_t m_out = 0u;
        for (; mk; mk &= mk - 1ULL) {
            int s = ctz64(mk);
            uint32_t glo = (uint32_t)St->L.col_cuts[s];
            uint32_t U_phys = sscm_tile_width(St, s) << tr_shift;
            size_t vpos = 0u;
            uint32_t ms = sscm_tile(buf, &R, s, U_phys, sc->ids, NULL, sc, &vpos);
            C->corrupt |= R.corrupt;
            if (!ms) continue;
            uint32_t seg_hits = 0u;
            for (uint32_t j = 0; j < ms; j++) {
                uint32_t pid = sc->ids[j];
                if ((pid & tr_mask) == lr) {
#ifdef SSCM_CANARY_BUG_9
                    (void)glo;
                    C->sids[m_out + seg_hits] = (int32_t)(pid >> tr_shift);
#else
                    C->sids[m_out + seg_hits] = (int32_t)(glo + (pid >> tr_shift));
#endif
                    sc->aux[seg_hits] = j;
                    seg_hits++;
                }
            }
            if (seg_hits && need_vals) {
                sscm_vh H;
                size_t vend = sscm_vhdr(buf, vpos, R.tile_end[s], ms, &H);
                if (vend != R.tile_end[s]) C->corrupt = 1;
                if (H.all_ones) {
                    for (uint32_t h = 0; h < seg_hits; h++) C->vals[m_out + h] = 1u;
                } else if (seg_hits <= 8u || (uint64_t)seg_hits * 8ULL < (uint64_t)ms) {
                    for (uint32_t h = 0; h < seg_hits; h++) {
                        C->vals[m_out + h] = sscm_value_at_vh(buf, &H, ms, sc->aux[h]);
                    }
                } else {
                    sscm_values_from_vh(buf, &H, ms, sc->vals);
                    for (uint32_t h = 0; h < seg_hits; h++) C->vals[m_out + h] = sc->vals[sc->aux[h]];
                }
            }
            m_out += seg_hits;
        }
        *out_sids = C->sids;
        *out_vals = C->vals;
        *out_m = m_out;
        return SSCM_OK;
    }

    if (!mk) {
        memset(C->off, 0, sizeof(uint32_t) * ((size_t)B + 1u));
        C->ps = ps;
        C->mask = want_mask;
        C->has_vals = 1;
        *out_sids = C->sids;
        *out_vals = C->vals;
        *out_m = 0u;
        return SSCM_OK;
    }

    uint64_t ub64 = 0ULL;
    for (uint64_t t = mk; t; t &= t - 1ULL) ub64 += R.tile_nnz[ctz64(t)];
    if (ub64 > 0x3FFFFFFFULL) {
        C->corrupt = 1;
        memset(C->off, 0, sizeof(uint32_t) * ((size_t)B + 1u));
        *out_m = 0u;
        return SSCM_OK;
    }
    if (sscm_tr_cache_reserve(C, (uint32_t)(ub64 > 0ULL ? ub64 : 1ULL)) != SSCM_OK) {
        *out_m = 0u;
        return SSCM_ENOMEM;
    }

    uint32_t cnt[SSCM_TR_MAX_B] = {0};
    uint32_t tot = 0u;
    for (; mk; mk &= mk - 1ULL) {
        int s = ctz64(mk);
        uint32_t glo = (uint32_t)St->L.col_cuts[s];
        uint32_t U_phys = sscm_tile_width(St, s) << tr_shift;
        uint32_t ms = sscm_tile(buf, &R, s, U_phys, sc->ids, need_vals ? sc->vals : NULL, sc, NULL);
        C->corrupt |= R.corrupt;
        if (need_vals) {
            for (uint32_t j = 0; j < ms; j++) {
                uint32_t pid = sc->ids[j];
                uint8_t l = (uint8_t)(pid & tr_mask);
                C->tmp_sid[tot] = (int32_t)(glo + (pid >> tr_shift));
                C->tmp_lr[tot] = l;
                C->tmp_val[tot] = sc->vals[j];
                cnt[l]++;
                tot++;
            }
        } else {
            for (uint32_t j = 0; j < ms; j++) {
                uint32_t pid = sc->ids[j];
                uint8_t l = (uint8_t)(pid & tr_mask);
                C->tmp_sid[tot] = (int32_t)(glo + (pid >> tr_shift));
                C->tmp_lr[tot] = l;
                cnt[l]++;
                tot++;
            }
        }
    }

    uint32_t cur[SSCM_TR_MAX_B] = {0};
    uint32_t acc = 0u;
    for (uint32_t b = 0u; b < B; b++) {
        C->off[b] = acc;
        cur[b] = acc;
        acc += cnt[b];
    }
    C->off[B] = acc;

    if (need_vals) {
        for (uint32_t k = 0u; k < tot; k++) {
            uint32_t d = cur[C->tmp_lr[k]]++;
            C->sids[d] = C->tmp_sid[k];
            C->vals[d] = C->tmp_val[k];
        }
    } else {
        for (uint32_t k = 0u; k < tot; k++) {
            uint32_t d = cur[C->tmp_lr[k]]++;
            C->sids[d] = C->tmp_sid[k];
        }
    }

    C->ps = ps;
    C->mask = want_mask;
    C->has_vals = (uint8_t)(need_vals != 0);
    uint32_t i0 = C->off[lr], i1 = C->off[lr + 1u];
#ifdef __CPROVER__
    uint32_t m_ret = i1 - i0;
    for (uint32_t q = 0u; q < m_ret; q++) {
        C->row_sids[q] = C->sids[i0 + q];
        if (need_vals) C->row_vals[q] = C->vals[i0 + q];
    }
    *out_sids = C->row_sids;
    *out_vals = C->row_vals;
    *out_m = m_ret;
#else
    *out_sids = C->sids + i0;
    *out_vals = C->vals + i0;
    *out_m = i1 - i0;
#endif
    return SSCM_OK;
}

#include "aux_codec.h"

#endif /* SSCM_DECODE_H */
