/* decode.h: Memory-safe S2c cell-record & segment decoders (CRice-64, EF-64, Bitmap-64, Absent-EF-64,
   transposed 2-plane + compact overflow value blocks, sub-segment seeks, and count=1 chunk factoring)
   across Portable C11, ARM64 NEON, x86-64-v3 (AVX2+BMI2), and x86-64-v4 (AVX-512). */
#ifndef CSCM_DECODE_H
#define CSCM_DECODE_H

#include "format.h"
#include "bitio.h"
#include "pool.h"

#if defined(__AVX2__) || (defined(__AVX512F__) && defined(__AVX512BW__))
#include <immintrin.h>
#endif
#if CSCM_ARM64_NEON
#include <arm_neon.h>
#endif

/* Carve aligned worker buffers from persistent `cscm_arena` (`pool.h` forward declaration). */
static int cscm_scratch_carve(cscm_arena *a, const cscm_scratch_spec *spec, cscm_scratch *s) {
    uint32_t B = spec->seg_buf ? spec->seg_buf : 256u;
    size_t qw = (size_t)(B + 63u) / 64u + 4u;
    size_t b_u32 = (((size_t)B * sizeof(uint32_t)) + 63u) & ~(size_t)63u;
    size_t b_u64 = ((qw * sizeof(uint64_t)) + 63u) & ~(size_t)63u;
    size_t b_ext = (spec->extra_bytes + 63u) & ~(size_t)63u;
    size_t total = 4u * b_u32 + 2u * b_u64 + b_ext + 64u;
    if (cscm_arena_reserve(a, total) != 0) return CSCM_ENOMEM;
    uintptr_t raw = ((uintptr_t)a->p + 63u) & ~(uintptr_t)63u;
    char *p = (char *)raw;
    s->ids = (uint32_t *)p;   p += b_u32;
    s->vals = (uint32_t *)p;  p += b_u32;
    s->aux = (uint32_t *)p;   p += b_u32;
    s->x = (uint32_t *)p;     p += b_u32;
    s->qbm = (uint64_t *)p;   p += b_u64;
    s->kr = (uint64_t *)p;    p += b_u64;
    s->extra = b_ext ? (void *)p : NULL;
    s->qw = qw;
    return CSCM_OK;
}

/* Parsed Zone-0 record directory for one stored row */
typedef struct {
    uint64_t seg_mask;                /* bit s == 1 iff segment s is active */
    uint32_t m[CSCM_MAX_SEG];         /* 1 <= m[s] <= U_s */
    uint8_t tag[CSCM_MAX_SEG];        /* CSCM_TAG_* */
    uint32_t seg[CSCM_MAX_SEG];       /* payload start bit offset from record byte 0 */
    uint32_t seg_end[CSCM_MAX_SEG];   /* payload end bit offset from record byte 0 */
    uint32_t end_bit;                 /* total bits before 0..7 byte-alignment pad */
    uint8_t corrupt;                  /* 1 iff header/bounds invariant violated */
} cscm_rec;

/* Open stored row `r` (`0 <= r < S->n_rows`), skipping Zone-0 parse completely if empty or disjoint
   from `want_mask`. Enforces `1 <= m_s <= U_s` and `end_bit <= rec_bits` so downstream decoders can
   never overflow `U_s` or read beyond the record. */
CSCM_INLINE const uint8_t *cscm_rec_open_mask(const cscm_store *St, int64_t r, uint64_t want_mask, cscm_rec *R) {
    uint64_t b0 = St->row_byte_off[r], b1 = St->row_byte_off[r + 1];
    const uint8_t *buf = St->data + b0;
    R->corrupt = 0;
    if (b0 >= b1 || St->L.S <= 0) {
        R->seg_mask = 0ULL;
        R->end_bit = 0u;
        return buf;
    }
    const cscm_layout *L = &St->L;
    const int S = L->S, nd = L->ndense;
    const size_t rec_bits = (size_t)(b1 - b0) * 8u;
    if ((size_t)S > rec_bits) {
        R->seg_mask = 0ULL;
        R->end_bit = 0u;
        R->corrupt = 1;
        return buf;
    }
    uint64_t mask = cscm_get_bits(buf, 0, (unsigned)S);
    if (mask == 0ULL) {
        R->seg_mask = 0ULL;
        R->end_bit = 0u;
        R->corrupt = 1;
        return buf;
    }
    if (!(mask & want_mask)) {
        R->seg_mask = 0ULL;
        R->end_bit = 0u;
        return buf;
    }
    R->seg_mask = mask;
    size_t p = (size_t)S;
    for (uint64_t mk = mask; mk; mk &= mk - 1ULL) {
        int s = ctz64(mk);
        unsigned wm = L->wm[s];
        unsigned wl = L->wl[s];
        size_t hdr_bits = (size_t)wm + (size_t)(s >= nd ? 2u : 0u) + (size_t)wl;
        if (hdr_bits > rec_bits - p) {
            R->seg_mask = 0ULL;
            R->end_bit = 0u;
            R->corrupt = 1;
            return buf;
        }
        uint32_t ms = wm ? ((uint32_t)cscm_get_bits(buf, p, wm) + 1u) : 1u;
        p += wm;
        uint32_t Us = (uint32_t)(L->seg_lo[s + 1] - L->seg_lo[s]);
        if (ms == 0u || ms > Us) {
            R->seg_mask = 0ULL;
            R->end_bit = 0u;
            R->corrupt = 1;
            return buf;
        }
        R->m[s] = ms;
        if (s >= nd) {
            unsigned dt = (unsigned)cscm_get_bits(buf, p, 2u);
            p += 2u;
            R->tag[s] = dt ? (uint8_t)dt : CSCM_TAG_CRICE64;
        } else {
            R->tag[s] = CSCM_TAG_BITMAP64;
        }
        uint32_t Ls = (uint32_t)cscm_get_bits(buf, p, wl);
        p += wl;
        R->seg[s] = Ls;
    }
    size_t cur = p;
    for (uint64_t mk = mask; mk; mk &= mk - 1ULL) {
        int s = ctz64(mk);
        uint32_t Ls = R->seg[s];
        if ((size_t)Ls > rec_bits - cur) {
            R->seg_mask = 0ULL;
            R->end_bit = 0u;
            R->corrupt = 1;
            return buf;
        }
        R->seg[s] = (uint32_t)cur;
        cur += Ls;
        R->seg_end[s] = (uint32_t)cur;
    }
    R->end_bit = (uint32_t)cur;
    return buf;
}

CSCM_INLINE const uint8_t *cscm_rec_open(const cscm_store *St, int64_t r, cscm_rec *R) {
    return cscm_rec_open_mask(St, r, ~0ULL, R);
}

/* ---------------------------------------------------------------- Plain EF(m, u) & EF-64(m, u) */

static inline size_t cscm_ef_plain_decode(const uint8_t *buf, size_t pos, size_t bit_limit, uint32_t m, uint32_t u,
                                          uint32_t *x, uint8_t *corrupt) {
    if (m == 0u) return pos;
    int l = cscm_ef_l(m, u);
    uint32_t max_hq = (u - 1u) >> l;
    size_t hp = pos + (size_t)m * (size_t)l;
    uint64_t len = (uint64_t)m + (uint64_t)max_hq;
    if (hp > bit_limit || len > (uint64_t)(bit_limit - hp)) {
        if (corrupt) *corrupt = 1;
        for (uint32_t t = 0; t < m; t++) x[t] = t < u ? t : 0u;
        return bit_limit;
    }
    if (l) {
        for (uint32_t t = 0; t < m; t++) x[t] = (uint32_t)cscm_get_bits(buf, pos + (size_t)t * (size_t)l, (unsigned)l);
    } else {
        memset(x, 0, sizeof(uint32_t) * (size_t)m);
    }
    uint32_t i = 0;
    for (uint64_t off = 0; off < len && i < m; off += 64ULL) {
        unsigned nb = len - off < 64ULL ? (unsigned)(len - off) : 64u;
        uint64_t w = cscm_get_bits(buf, hp + (size_t)off, nb);
        while (w && i < m) {
            uint64_t p = off + (uint64_t)ctz64(w);
            uint64_t val64 = (uint64_t)x[i] | ((p - i) << l);
            x[i] = val64 < (uint64_t)u ? (uint32_t)val64 : (u - 1u);
            if (val64 >= (uint64_t)u && corrupt) *corrupt = 1;
            i++;
            w &= w - 1ULL;
        }
    }
    if (i < m) {
        if (corrupt) *corrupt = 1;
        for (; i < m; i++) x[i] = u - 1u;
    }
    return hp + (size_t)len;
}

static inline uint32_t cscm_ef_plain_get(const uint8_t *buf, size_t pos, size_t bit_limit, uint32_t m, uint32_t u,
                                         uint32_t i) {
    int l = cscm_ef_l(m, u);
    uint32_t lo = l ? (uint32_t)cscm_get_bits(buf, pos + (size_t)i * (size_t)l, (unsigned)l) : 0u;
    size_t hp = pos + (size_t)m * (size_t)l;
    uint64_t len = (uint64_t)m + (uint64_t)((u - 1u) >> l);
    if (hp > bit_limit) return 0u;
    if (len > (uint64_t)(bit_limit - hp)) len = (uint64_t)(bit_limit - hp);
    uint32_t need = i;
    for (uint64_t o = 0; o < len; o += 64ULL) {
        unsigned nb = len - o < 64ULL ? (unsigned)(len - o) : 64u;
        uint64_t w = cscm_get_bits(buf, hp + (size_t)o, nb);
        uint32_t c = (uint32_t)popcount64(w);
        if (need < c) {
            uint64_t p = o + (uint64_t)ctz64(pdep64(1ULL << need, w));
            uint32_t v = (uint32_t)((p - i) << l) | lo;
            return v < u ? v : (u - 1u);
        }
        need -= c;
    }
    return u - 1u;
}

static inline uint64_t cscm_ef64_bits(uint32_t m, uint32_t u) {
    int l = cscm_ef_l(m, u);
    uint32_t max_hq = (u - 1u) >> l;
    uint32_t ncp = (m - 1u) >> 6;
    unsigned pcw = (m > 64u) ? (unsigned)cscm_bw32(max_hq) : 0u;
    return (uint64_t)m * (uint64_t)l + (uint64_t)ncp * (uint64_t)pcw + (uint64_t)m + (uint64_t)max_hq;
}

static inline size_t cscm_ef64_decode(const uint8_t *buf, size_t pos, size_t bit_limit, uint32_t m, uint32_t u,
                                      uint32_t *x, uint8_t *corrupt) {
    int l = cscm_ef_l(m, u);
    uint32_t max_hq = (u - 1u) >> l;
    uint32_t ncp = (m - 1u) >> 6;
    unsigned pcw = (m > 64u) ? (unsigned)cscm_bw32(max_hq) : 0u;
    size_t hp = pos + (size_t)m * (size_t)l + (size_t)ncp * (size_t)pcw;
    uint64_t len = (uint64_t)m + (uint64_t)max_hq;
    if (hp > bit_limit || len > (uint64_t)(bit_limit - hp)) {
        if (corrupt) *corrupt = 1;
        for (uint32_t t = 0; t < m; t++) x[t] = t < u ? t : (u - 1u);
        return bit_limit;
    }
    if (l) {
        for (uint32_t t = 0; t < m; t++) x[t] = (uint32_t)cscm_get_bits(buf, pos + (size_t)t * (size_t)l, (unsigned)l);
    } else {
        memset(x, 0, sizeof(uint32_t) * (size_t)m);
    }
    uint32_t i = 0;
    for (uint64_t off = 0; off < len && i < m; off += 64ULL) {
        unsigned nb = len - off < 64ULL ? (unsigned)(len - off) : 64u;
        uint64_t w = cscm_get_bits(buf, hp + (size_t)off, nb);
        while (w && i < m) {
            uint64_t p = off + (uint64_t)ctz64(w);
            uint64_t val64 = (uint64_t)x[i] | ((p - i) << l);
            x[i] = val64 < (uint64_t)u ? (uint32_t)val64 : (u - 1u);
            if (val64 >= (uint64_t)u && corrupt) *corrupt = 1;
            i++;
            w &= w - 1ULL;
        }
    }
    if (i < m) {
        if (corrupt) *corrupt = 1;
        for (; i < m; i++) x[i] = u - 1u;
    }
    return hp + (size_t)len;
}

static inline uint32_t cscm_ef64_get(const uint8_t *buf, size_t pos, size_t bit_limit, uint32_t m, uint32_t u,
                                     uint32_t i) {
    int l = cscm_ef_l(m, u);
    uint32_t max_hq = (u - 1u) >> l;
    uint32_t ncp = (m - 1u) >> 6;
    unsigned pcw = (m > 64u) ? (unsigned)cscm_bw32(max_hq) : 0u;
    uint32_t lo = l ? (uint32_t)cscm_get_bits(buf, pos + (size_t)i * (size_t)l, (unsigned)l) : 0u;
    size_t cp_pos = pos + (size_t)m * (size_t)l;
    size_t hp = cp_pos + (size_t)ncp * (size_t)pcw;
    uint64_t len = (uint64_t)m + (uint64_t)max_hq;
    if (hp > bit_limit) return 0u;
    if (len > (uint64_t)(bit_limit - hp)) len = (uint64_t)(bit_limit - hp);
    uint32_t c = i >> 6;
    uint32_t o_base = c << 6;
    uint32_t q_base = (c == 0u || pcw == 0u) ? 0u
                      : (uint32_t)cscm_get_bits(buf, cp_pos + (size_t)(c - 1u) * (size_t)pcw, pcw);
    uint64_t start_bit = (uint64_t)q_base + (uint64_t)o_base;
    uint32_t need = i - o_base;
    for (uint64_t o = start_bit; o < len; o += 64ULL) {
        unsigned nb = len - o < 64ULL ? (unsigned)(len - o) : 64u;
        uint64_t w = cscm_get_bits(buf, hp + (size_t)o, nb);
        uint32_t cnt = (uint32_t)popcount64(w);
        if (need < cnt) {
            uint64_t p = o + (uint64_t)ctz64(pdep64(1ULL << need, w));
            uint32_t v = (uint32_t)((p - i) << l) | lo;
            return v < u ? v : (u - 1u);
        }
        need -= cnt;
    }
    return u - 1u;
}

static inline size_t cscm_ef64_range(const uint8_t *buf, size_t pos, size_t bit_limit, uint32_t m, uint32_t u,
                                     uint32_t la, uint32_t lb, uint32_t *ids, uint32_t *j0_out, uint32_t *nsub_out) {
    int l = cscm_ef_l(m, u);
    uint32_t max_hq = (u - 1u) >> l;
    uint32_t ncp = (m - 1u) >> 6;
    unsigned pcw = (m > 64u) ? (unsigned)cscm_bw32(max_hq) : 0u;
    size_t hp = pos + (size_t)m * (size_t)l + (size_t)ncp * (size_t)pcw;
    uint64_t len = (uint64_t)m + (uint64_t)max_hq;
    if (hp > bit_limit || len > (uint64_t)(bit_limit - hp) || m == 0u || la >= lb) {
        *j0_out = 0u;
        *nsub_out = 0u;
        return hp <= bit_limit ? (hp + (size_t)len <= bit_limit ? hp + (size_t)len : bit_limit) : bit_limit;
    }
    const uint32_t ba = la >> l, bb = (lb - 1u) >> l;
    uint32_t ones = 0u, j0 = 0u, nsub = 0u;
    for (uint64_t off = 0; off < len && ones < m; off += 64ULL) {
        uint64_t zeros = off - ones;
        if (zeros > bb) break;
        unsigned nb = len - off < 64ULL ? (unsigned)(len - off) : 64u;
        uint64_t w = cscm_get_bits(buf, hp + (size_t)off, nb);
        uint32_t c1 = (uint32_t)popcount64(w);
        uint64_t c0 = (uint64_t)nb - c1;
        if (zeros + c0 < ba) {
            j0 += c1;
            ones += c1;
            continue;
        }
        while (w && ones < m) {
            uint64_t p = off + (uint64_t)ctz64(w);
            uint32_t b = (uint32_t)(p - ones);
            if (b > bb) goto ef_range_done;
            if (b < ba) {
                j0++;
                ones++;
                w &= w - 1ULL;
                continue;
            }
            uint32_t lo_v = l ? (uint32_t)cscm_get_bits(buf, pos + (size_t)ones * (size_t)l, (unsigned)l) : 0u;
            uint32_t val = (b << l) | lo_v;
            ones++;
            w &= w - 1ULL;
            if (val < la) j0++;
            else if (val < lb) ids[nsub++] = val;
            else goto ef_range_done;
        }
    }
ef_range_done:
    *j0_out = j0;
    *nsub_out = nsub;
    return hp + (size_t)len;
}

/* ---------------------------------------------------------------- Bitmap-64 & Absent-EF-64 helpers */

static inline size_t cscm_bitmap_bpos(size_t seg_pos, uint32_t m, uint32_t U) {
    if (m > 64u && U > 1024u) {
        uint32_t ncp = (m - 1u) >> 6;
        return seg_pos + (size_t)ncp * (size_t)cscm_bw32(U - 1u);
    }
    return seg_pos;
}

static inline size_t cscm_absef_efpos(size_t seg_pos, uint32_t m, uint32_t U) {
    if (m < U && m > 64u) {
        uint32_t ncp = (m - 1u) >> 6;
        return seg_pos + (size_t)ncp * (size_t)cscm_bw32(U - 1u);
    }
    return seg_pos;
}

static inline uint32_t cscm_bitmap_ids(const uint8_t *buf, size_t pos, uint32_t U, uint32_t max_m, uint32_t *ids) {
    uint32_t m = 0u;
#if defined(__AVX512F__) && defined(__AVX512BW__)
    const __m512i iota = _mm512_setr_epi32(0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15);
    for (uint32_t o = 0; o < U && m < max_m; o += 64u) {
        unsigned e = U - o < 64u ? U - o : 64u;
        uint64_t x = cscm_get_bits(buf, pos + o, e);
        if (m + (uint32_t)popcount64(x) <= max_m) {
            for (int h = 0; h < 4 && x; h++, x >>= 16) {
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
#else
    for (uint32_t o = 0; o < U && m < max_m; o += 64u) {
        unsigned e = U - o < 64u ? U - o : 64u;
        uint64_t x = cscm_get_bits(buf, pos + o, e);
        while (x && m < max_m) {
            ids[m++] = o + (uint32_t)ctz64(x);
            x &= x - 1ULL;
        }
    }
#endif
    return m;
}

static inline uint32_t cscm_words_to_ids(const uint64_t *bm, uint32_t nw, uint32_t max_m, uint32_t *ids) {
    uint32_t m = 0u;
#if defined(__AVX512F__) && defined(__AVX512BW__)
    const __m512i iota = _mm512_setr_epi32(0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15);
    for (uint32_t w = 0; w < nw && m < max_m; w++) {
        uint64_t x = bm[w];
        uint32_t o = 64u * w;
        if (m + (uint32_t)popcount64(x) <= max_m) {
            for (int h = 0; h < 4 && x; h++, x >>= 16) {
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
#else
    for (uint32_t w = 0; w < nw && m < max_m; w++) {
        uint64_t x = bm[w];
        uint32_t o = 64u * w;
        while (x && m < max_m) {
            ids[m++] = o + (uint32_t)ctz64(x);
            x &= x - 1ULL;
        }
    }
#endif
    return m;
}

static inline uint32_t cscm_bitmap_seek_many(const uint8_t *buf, size_t seg_pos, size_t bit_limit, uint32_t m,
                                             uint32_t U, const uint32_t *want_ids, int nw, int need_ranks,
                                             uint32_t *out_ranks, uint32_t *out_widx, uint32_t *m_out) {
    size_t bpos = cscm_bitmap_bpos(seg_pos, m, U);
    if (bpos > bit_limit || (size_t)U > bit_limit - bpos) {
        *m_out = 0u;
        return 0u;
    }
    uint32_t nf = 0u;
    for (int w = 0; w < nw; w++) {
        if (cscm_get_bits(buf, bpos + want_ids[w], 1u)) out_widx[nf++] = (uint32_t)w;
    }
    *m_out = m;
    if (!nf || !need_ranks) return nf;
    uint32_t acc = 0u, t = 0u;
    for (uint32_t o = 0; o < U && t < nf; o += 64u) {
        unsigned e = U - o < 64u ? U - o : 64u;
        uint64_t x = cscm_get_bits(buf, bpos + o, e);
        while (t < nf && want_ids[out_widx[t]] < o + e) {
            unsigned bit = want_ids[out_widx[t]] - o;
            uint32_t rk = acc + (uint32_t)popcount64(x & cscm_lowmask(bit));
            out_ranks[t] = rk < m ? rk : (m - 1u);
            t++;
        }
        acc += (uint32_t)popcount64(x);
    }
    return nf;
}

/* ---------------------------------------------------------------- CRice-64 decode & sub-block seek */

static inline size_t cscm_after_nth_one(const uint8_t *buf, size_t u_pos, size_t bit_limit, uint32_t cnt) {
    uint64_t off = 0ULL;
    while (u_pos + (size_t)off < bit_limit) {
        size_t rem_bits = bit_limit - (u_pos + (size_t)off);
        unsigned nb = rem_bits < 64u ? (unsigned)rem_bits : 64u;
        uint64_t w = cscm_get_bits(buf, u_pos + (size_t)off, nb);
        if (w) {
            uint32_t c = (uint32_t)popcount64(w);
            if (cnt <= c) {
                if (cnt < c) w = pdep64((1ULL << cnt) - 1ULL, w);
                return u_pos + (size_t)off + (size_t)(64 - clz64(w));
            }
            cnt -= c;
        }
        off += 64ULL;
    }
    return bit_limit;
}

static inline size_t cscm_crice_subblock(const uint8_t *buf, size_t low_pos, size_t u_pos, size_t bit_limit,
                                         uint32_t cnt, int k, uint32_t prev_id, uint32_t U, uint32_t *out,
                                         uint8_t *corrupt) {
    if (low_pos > bit_limit || u_pos > bit_limit || (size_t)cnt * (size_t)k > u_pos - low_pos) {
        if (corrupt) *corrupt = 1;
        for (uint32_t z = 0; z < cnt; z++) out[z] = U ? (U - 1u) : 0u;
        return bit_limit;
    }
    uint32_t i = 0u;
    uint64_t off = 0ULL;
    size_t u_end = u_pos;
    const uint32_t k0_base = (k == 0) ? (prev_id + 1u) : 0u;
#if defined(__AVX512F__) && defined(__AVX512BW__)
    const __m512i iota = _mm512_setr_epi32(0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15);
    while (i < cnt && u_pos + (size_t)off < bit_limit) {
        size_t rem_bits = bit_limit - (u_pos + (size_t)off);
        unsigned nb = rem_bits < 64u ? (unsigned)rem_bits : 64u;
        uint64_t w = cscm_get_bits(buf, u_pos + (size_t)off, nb);
        if (!w) { off += 64ULL; continue; }
        uint32_t c = (uint32_t)popcount64(w);
        if (i + c >= cnt) {
            uint32_t need = cnt - i;
            if (need < c) w = pdep64((1ULL << need) - 1ULL, w);
            u_end = u_pos + (size_t)off + (size_t)(64 - clz64(w));
        }
        uint64_t x = w;
        for (int h = 0; h < 4 && x; h++, x >>= 16) {
            __mmask16 km = (__mmask16)(x & 0xFFFFu);
            if (!km) continue;
            __m512i v = _mm512_add_epi32(iota, _mm512_set1_epi32((int)((uint32_t)off + 16u * (uint32_t)h + k0_base)));
            _mm512_mask_compressstoreu_epi32(out + i, km, v);
            i += (uint32_t)popcount32((uint32_t)km);
        }
        off += 64ULL;
    }
#else
    while (i < cnt && u_pos + (size_t)off < bit_limit) {
        size_t rem_bits = bit_limit - (u_pos + (size_t)off);
        unsigned nb = rem_bits < 64u ? (unsigned)rem_bits : 64u;
        uint64_t w = cscm_get_bits(buf, u_pos + (size_t)off, nb);
        if (!w) { off += 64ULL; continue; }
        uint32_t c = (uint32_t)popcount64(w);
        if (i + c >= cnt) {
            uint32_t need = cnt - i;
            if (need < c) w = pdep64((1ULL << need) - 1ULL, w);
            u_end = u_pos + (size_t)off + (size_t)(64 - clz64(w));
        }
        uint32_t base = (uint32_t)off + k0_base;
        while (w) { out[i++] = base + (uint32_t)ctz64(w); w &= w - 1ULL; }
        off += 64ULL;
    }
#endif
    if (i < cnt) {
        if (corrupt) *corrupt = 1;
        for (; i < cnt; i++) out[i] = i;
        u_end = bit_limit;
    }
    if (k > 0) {
        uint32_t j = 0u;
        uint32_t rsum = prev_id + 1u;
        const uint32_t kmask = (1u << k) - 1u;
#if defined(__AVX2__)
        if (k <= 8 && cnt >= 8u) {
            const __m256i vshift = _mm256_setr_epi32(0, k, 2 * k, 3 * k, 0, k, 2 * k, 3 * k);
            const __m256i vmask = _mm256_set1_epi32((int)kmask);
            const __m256i viota = _mm256_setr_epi32(0, 1, 2, 3, 4, 5, 6, 7);
            const __m256i vzero = _mm256_setzero_si256();
            for (; j + 8u <= cnt; j += 8u) {
                uint32_t w0 = (uint32_t)cscm_get_bits(buf, low_pos + (size_t)j * (size_t)k, (unsigned)(4 * k));
                uint32_t w1 = (uint32_t)cscm_get_bits(buf, low_pos + (size_t)(j + 4u) * (size_t)k, (unsigned)(4 * k));
                __m256i raw = _mm256_inserti128_si256(_mm256_castsi128_si256(_mm_set1_epi32((int)w0)),
                                                      _mm_set1_epi32((int)w1), 1);
                __m256i rv = _mm256_and_si256(_mm256_srlv_epi32(raw, vshift), vmask);
                rv = _mm256_add_epi32(rv, _mm256_bslli_epi128(rv, 4));
                rv = _mm256_add_epi32(rv, _mm256_bslli_epi128(rv, 8));
                __m256i lo_sum = _mm256_shuffle_epi32(_mm256_permute2x128_si256(rv, rv, 0x00), 0xFF);
                rv = _mm256_add_epi32(rv, _mm256_blend_epi32(vzero, lo_sum, 0xF0));
                __m256i tv = _mm256_loadu_si256((const __m256i *)(out + j));
                __m256i jv = _mm256_add_epi32(_mm256_set1_epi32((int)j), viota);
                __m256i qv = _mm256_slli_epi32(_mm256_sub_epi32(tv, jv), k);
                __m256i res = _mm256_add_epi32(_mm256_add_epi32(_mm256_set1_epi32((int)rsum), rv),
                                               _mm256_add_epi32(jv, qv));
                _mm256_storeu_si256((__m256i *)(out + j), res);
                rsum += (uint32_t)_mm256_extract_epi32(rv, 7);
            }
        }
#elif CSCM_ARM64_NEON
        if (k <= 8 && cnt >= 4u) {
            const int32x4_t vshift = {0, -k, -2 * k, -3 * k};
            const uint32x4_t vmask = vdupq_n_u32(kmask);
            const uint32x4_t viota = {0u, 1u, 2u, 3u};
            const uint32x4_t vzero = vdupq_n_u32(0u);
            for (; j + 4u <= cnt; j += 4u) {
                uint32_t w0 = (uint32_t)cscm_get_bits(buf, low_pos + (size_t)j * (size_t)k, (unsigned)(4 * k));
                uint32x4_t rv = vandq_u32(vshlq_u32(vdupq_n_u32(w0), vshift), vmask);
                rv = vaddq_u32(rv, vextq_u32(vzero, rv, 3));
                rv = vaddq_u32(rv, vextq_u32(vzero, rv, 2));
                uint32x4_t tv = vld1q_u32(out + j);
                uint32x4_t jv = vaddq_u32(vdupq_n_u32(j), viota);
                uint32x4_t qv = vshlq_u32(vsubq_u32(tv, jv), vdupq_n_s32(k));
                uint32x4_t res = vaddq_u32(vaddq_u32(vdupq_n_u32(rsum), rv), vaddq_u32(jv, qv));
                vst1q_u32(out + j, res);
                rsum += vgetq_lane_u32(rv, 3);
            }
        }
#endif
        for (; j + 4u <= cnt; j += 4u) {
            uint64_t rw = cscm_get_bits(buf, low_pos + (size_t)j * (size_t)k, (unsigned)(4 * k));
            for (uint32_t u = 0; u < 4u; u++, rw >>= k) {
                uint32_t idx = j + u;
                rsum += (uint32_t)rw & kmask;
                out[idx] = rsum + idx + ((out[idx] - idx) << k);
            }
        }
        for (; j < cnt; j++) {
            rsum += (uint32_t)cscm_get_bits(buf, low_pos + (size_t)j * (size_t)k, (unsigned)k);
            out[j] = rsum + j + ((out[j] - j) << k);
        }
    }
    for (uint32_t z = 0; z < cnt; z++) {
        if (out[z] >= U) {
            out[z] = U ? (U - 1u) : 0u;
            if (corrupt) *corrupt = 1;
        }
    }
    return u_end;
}

static inline size_t cscm_crice_decode(const uint8_t *buf, size_t pos, size_t bit_limit, uint32_t m, uint32_t U,
                                       uint32_t *ids, uint8_t *corrupt) {
    if (pos + 4u > bit_limit) {
        if (corrupt) *corrupt = 1;
        for (uint32_t z = 0; z < m; z++) ids[z] = U ? (U - 1u) : 0u;
        return bit_limit;
    }
    int k = (int)cscm_get_bits(buf, pos, 4u);
    uint32_t ncp = (m - 1u) >> 6;
    size_t cp_pos = pos + 4u + (m > 64u ? 16u : 0u);
    size_t low_pos = cp_pos + 32u * (size_t)ncp;
    size_t u_pos = low_pos + (size_t)m * (size_t)k;
    return cscm_crice_subblock(buf, low_pos, u_pos, bit_limit, m, k, (uint32_t)-1, U, ids, corrupt);
}

static inline uint32_t cscm_crice_seek_many(const uint8_t *buf, size_t seg_pos, size_t bit_limit, uint32_t m,
                                            uint32_t U, const uint32_t *want_ids, int nw, int need_vpos,
                                            uint32_t *out_ranks, uint32_t *out_widx, size_t *vpos_out) {
    if (seg_pos + 4u > bit_limit) return 0u;
    int k = (int)cscm_get_bits(buf, seg_pos, 4u);
    uint32_t u_tot = (m > 64u) ? (uint32_t)cscm_get_bits(buf, seg_pos + 4u, 16u) : 0u;
    uint32_t ncp = (m - 1u) >> 6;
    size_t cp_pos = seg_pos + 4u + (m > 64u ? 16u : 0u);
    size_t low_pos = cp_pos + 32u * (size_t)ncp;
    size_t u_pos = low_pos + (size_t)m * (size_t)k;
    if (u_pos > bit_limit) return 0u;
    int cur_b = -1;
    uint32_t cur_cnt = 0u, b_lo = 0u, nf = 0u;
    size_t last_u_end = 0u;
    uint32_t sub[64];
    uint8_t dummy_corrupt = 0;
    for (int w = 0; w < nw; w++) {
        uint32_t target = want_ids[w];
        uint32_t lo = b_lo, hi = ncp;
        while (lo < hi) {
            uint32_t md = (lo + hi) >> 1;
            uint32_t p_md = (uint32_t)cscm_get_bits(buf, cp_pos + 32u * (size_t)md, 16u);
            if (p_md < target) lo = md + 1u;
            else hi = md;
        }
        b_lo = lo;
        if (lo < ncp && (uint32_t)cscm_get_bits(buf, cp_pos + 32u * (size_t)lo, 16u) == target) {
            out_ranks[nf] = 64u * (lo + 1u) - 1u;
            out_widx[nf] = (uint32_t)w;
            nf++;
            continue;
        }
        int b = (int)lo;
        if (b != cur_b) {
            cur_b = b;
            uint32_t base_idx = 64u * (uint32_t)b;
            cur_cnt = m - base_idx < 64u ? m - base_idx : 64u;
            uint32_t prev_id = (uint32_t)-1;
            size_t u_sub = u_pos;
            if (b > 0) {
                uint32_t cp = (uint32_t)cscm_get_bits(buf, cp_pos + 32u * (size_t)(b - 1), 32u);
                prev_id = cp & 0xFFFFu;
                u_sub = u_pos + (cp >> 16);
            }
            size_t ue = cscm_crice_subblock(buf, low_pos + (size_t)base_idx * (size_t)k, u_sub, bit_limit,
                                            cur_cnt, k, prev_id, U, sub, &dummy_corrupt);
            if ((uint32_t)b == ncp) last_u_end = ue;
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
    if (nf && need_vpos) {
        if (m > 64u) *vpos_out = u_pos + u_tot <= bit_limit ? u_pos + u_tot : bit_limit;
        else if (last_u_end) *vpos_out = last_u_end;
        else *vpos_out = cscm_after_nth_one(buf, u_pos, bit_limit, m);
    }
    return nf;
}

/* ---------------------------------------------------------------- Unified S2c value block decoder */

typedef struct {
    uint8_t all_ones;
    uint8_t k;
    uint8_t np_u;
    uint8_t idx_w;
    uint8_t val_w;
    uint8_t qcw;
    uint32_t q1_cnt;
    uint32_t n_ovf;
    uint32_t vmax_base;
    size_t rpos;
    size_t q1pos;
    size_t q2chk;
    size_t q2pos;
    size_t pbase;
} cscm_vh;

static inline size_t cscm_vhdr_fallback_ones(cscm_vh *H, size_t end_ret) {
    memset(H, 0, sizeof(*H));
    H->all_ones = 1;
    H->vmax_base = 1u;
    return end_ret;
}

static inline size_t cscm_vhdr(const uint8_t *buf, size_t pos, size_t bit_limit, uint32_t m, cscm_vh *H) {
    if (pos >= bit_limit) return cscm_vhdr_fallback_ones(H, bit_limit + 1u);
    uint32_t vhdr = (uint32_t)cscm_get_bits(buf, pos, bit_limit - pos < 7u ? (unsigned)(bit_limit - pos) : 7u);
    if (vhdr & 1u) {
        memset(H, 0, sizeof(*H));
        H->all_ones = 1;
        H->vmax_base = 1u;
        H->rpos = pos + 1u;
        H->pbase = pos + 1u;
        return pos + 1u;
    }
    if (bit_limit - pos < 7u) return cscm_vhdr_fallback_ones(H, bit_limit + 1u);
    unsigned k = (vhdr >> 1) & 7u;
    unsigned np_u = (vhdr >> 4) & 3u;
    if (np_u > 2u) np_u = 2u;
    unsigned has_ovf = (vhdr >> 6) & 1u;
    unsigned idx_w = (m > 1u) ? (unsigned)cscm_bw32(m - 1u) : 0u;
    size_t rpos = pos + 7u;
    if ((size_t)k * (size_t)m > bit_limit - rpos) return cscm_vhdr_fallback_ones(H, bit_limit + 1u);
    H->all_ones = 0;
    H->k = (uint8_t)k;
    H->np_u = (uint8_t)np_u;
    H->idx_w = (uint8_t)idx_w;
    H->vmax_base = (uint32_t)(np_u + 1u) << k;
    H->rpos = rpos;
    size_t qpos = rpos + (size_t)k * (size_t)m;
    size_t opos = qpos;
    H->q1_cnt = 0u;
    H->qcw = 0u;
    H->q1pos = 0u;
    H->q2chk = 0u;
    H->q2pos = 0u;
    if (np_u == 1u) {
        if ((size_t)m > bit_limit - qpos) return cscm_vhdr_fallback_ones(H, bit_limit + 1u);
        H->q1pos = qpos;
        opos = qpos + (size_t)m;
    } else if (np_u == 2u) {
        if ((size_t)idx_w > bit_limit - qpos) return cscm_vhdr_fallback_ones(H, bit_limit + 1u);
        uint32_t q1_cnt = (idx_w ? (uint32_t)cscm_get_bits(buf, qpos, idx_w) : 0u) + 1u;
        if (q1_cnt > m) q1_cnt = m;
        size_t q1pos = qpos + idx_w;
        uint32_t ncp = (m - 1u) >> 6;
        unsigned qcw = (m > 64u) ? (unsigned)cscm_bw32(q1_cnt) : 0u;
        size_t need_q = (size_t)m + (size_t)ncp * (size_t)qcw + (size_t)q1_cnt;
        if (need_q > bit_limit - q1pos) return cscm_vhdr_fallback_ones(H, bit_limit + 1u);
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
        if ((size_t)idx_w + 5u > bit_limit - opos) return cscm_vhdr_fallback_ones(H, bit_limit + 1u);
        uint32_t n_ovf = (idx_w ? (uint32_t)cscm_get_bits(buf, opos, idx_w) : 0u) + 1u;
        if (n_ovf > m) n_ovf = m;
        unsigned vw_code = (unsigned)cscm_get_bits(buf, opos + idx_w, 5u);
        unsigned val_w = (vw_code == 31u) ? 32u : vw_code;
        size_t pbase = opos + idx_w + 5u;
        if ((size_t)n_ovf * (size_t)(idx_w + val_w) > bit_limit - pbase) {
            return cscm_vhdr_fallback_ones(H, bit_limit + 1u);
        }
        H->n_ovf = n_ovf;
        H->val_w = (uint8_t)val_w;
        H->pbase = pbase;
        return pbase + (size_t)n_ovf * (size_t)(idx_w + val_w);
    }
    H->n_ovf = 0u;
    H->val_w = 0u;
    H->pbase = opos;
    return opos;
}

static inline uint32_t cscm_ovf_read(const uint8_t *buf, const cscm_vh *H, uint32_t p, uint32_t m, uint32_t *val_out) {
    unsigned pe = (unsigned)H->idx_w + (unsigned)H->val_w;
    uint64_t raw = pe ? cscm_get_bits(buf, H->pbase + (size_t)p * (size_t)pe, pe) : 0ULL;
    uint32_t li = H->idx_w ? (uint32_t)(raw & cscm_lowmask(H->idx_w)) : 0u;
    uint32_t ex = H->val_w ? (uint32_t)((raw >> H->idx_w) & cscm_lowmask(H->val_w)) : 0u;
    *val_out = H->vmax_base + 1u + ex;
    return li < m ? li : (m - 1u);
}

static inline uint32_t cscm_ovf_lower_bound(const uint8_t *buf, const cscm_vh *H, uint32_t target_idx) {
    if (!H->n_ovf || target_idx == 0u) return 0u;
    unsigned pe = (unsigned)H->idx_w + (unsigned)H->val_w;
    uint32_t lo = 0u, hi = H->n_ovf;
    while (lo < hi) {
        uint32_t mid = (lo + hi) >> 1;
        uint32_t mid_idx = H->idx_w ? (uint32_t)cscm_get_bits(buf, H->pbase + (size_t)mid * (size_t)pe, H->idx_w) : 0u;
        if (mid_idx < target_idx) lo = mid + 1u;
        else hi = mid;
    }
    return lo;
}

static inline size_t cscm_values(const uint8_t *buf, size_t pos, size_t bit_limit, uint32_t m, uint32_t *vals) {
    cscm_vh H;
    size_t end_pos = cscm_vhdr(buf, pos, bit_limit, m, &H);
    if (H.all_ones) {
        for (uint32_t i = 0; i < m; i++) vals[i] = 1u;
        return end_pos;
    }
    const int k = H.k, np_u = H.np_u;
    const size_t rpos = H.rpos;
    uint32_t rk = 0u;
    uint32_t ov_cur = 0u, next_ov_idx = ~0u, next_ov_val = 0u;
    if (H.n_ovf) next_ov_idx = cscm_ovf_read(buf, &H, 0u, m, &next_ov_val);

    for (uint32_t o = 0; o < m; o += 64u) {
        unsigned e = m - o < 64u ? m - o : 64u;
        uint64_t R[CSCM_MAX_K];
        for (int b = 0; b < k; b++) R[b] = cscm_get_bits(buf, rpos + (size_t)b * (size_t)m + o, e);
        uint64_t E1 = (np_u >= 1) ? cscm_get_bits(buf, H.q1pos + o, e) : 0ULL;
        uint64_t E2 = 0ULL;
        if (np_u == 2 && E1) {
            unsigned n1 = (unsigned)popcount64(E1);
            if (rk < H.q1_cnt) {
                unsigned nr = H.q1_cnt - rk < n1 ? (unsigned)(H.q1_cnt - rk) : n1;
                uint64_t X2 = cscm_get_bits(buf, H.q2pos + rk, nr);
                E2 = pdep64(X2, E1);
            }
            rk += n1;
        }
        uint32_t *v = vals + o;
#if defined(__AVX512F__) && defined(__AVX512BW__)
        const __m512i inc = _mm512_set1_epi32(1 << k);
        for (unsigned h = 0; h < e; h += 16u) {
            __m512i x = _mm512_set1_epi32(1);
            for (int b = 0; b < k; b++)
                x = _mm512_mask_add_epi32(x, (__mmask16)(R[b] >> h), x, _mm512_set1_epi32(1 << b));
            if (E1) x = _mm512_mask_add_epi32(x, (__mmask16)(E1 >> h), x, inc);
            if (E2) x = _mm512_mask_add_epi32(x, (__mmask16)(E2 >> h), x, inc);
            if (e - h >= 16u) _mm512_storeu_si512((void *)(v + h), x);
            else _mm512_mask_storeu_epi32((void *)(v + h), (__mmask16)cscm_lowmask(e - h), x);
        }
#else
        for (unsigned i = 0; i < e; i++) v[i] = 1u;
        for (int b = 0; b < k; b++) { uint64_t w = R[b]; while (w) { v[ctz64(w)] += 1u << b; w &= w - 1ULL; } }
        if (E1) { uint64_t w = E1; while (w) { v[ctz64(w)] += 1u << k; w &= w - 1ULL; } }
        if (E2) { uint64_t w = E2; while (w) { v[ctz64(w)] += 1u << k; w &= w - 1ULL; } }
#endif
        while (ov_cur < H.n_ovf && next_ov_idx < o + e) {
            if (next_ov_idx >= o) vals[next_ov_idx] = next_ov_val;
            ov_cur++;
            next_ov_idx = (ov_cur < H.n_ovf) ? cscm_ovf_read(buf, &H, ov_cur, m, &next_ov_val) : ~0u;
        }
    }
    return end_pos;
}

static inline const uint32_t *cscm_values_sub(const uint8_t *buf, size_t vpos, size_t bit_limit, uint32_t m,
                                              uint32_t j0, uint32_t j1, uint32_t *vals) {
    if (j0 == 0u && j1 == m) {
        cscm_values(buf, vpos, bit_limit, m, vals);
        return vals;
    }
    cscm_vh H;
    cscm_vhdr(buf, vpos, bit_limit, m, &H);
    if (H.all_ones) {
        uint32_t n = j1 - j0;
        for (uint32_t i = 0; i < n; i++) vals[i] = 1u;
        return vals;
    }
    const int vk = H.k, np_u = H.np_u;
    const size_t rpos = H.rpos;
    const uint32_t c_idx = j0 >> 6;
    const uint32_t c0 = c_idx << 6;
    uint32_t rk = (np_u == 2 && c_idx > 0u && H.qcw > 0u)
                      ? (uint32_t)cscm_get_bits(buf, H.q2chk + (size_t)(c_idx - 1u) * H.qcw, H.qcw)
                      : 0u;
    uint32_t ov_cur = 0u, next_ov_idx = ~0u, next_ov_val = 0u;
    if (H.n_ovf) {
        ov_cur = cscm_ovf_lower_bound(buf, &H, c0);
        if (ov_cur < H.n_ovf) next_ov_idx = cscm_ovf_read(buf, &H, ov_cur, m, &next_ov_val);
    }
    for (uint32_t o = c0; o < j1; o += 64u) {
        unsigned e = m - o < 64u ? m - o : 64u;
        uint64_t Rb[CSCM_MAX_K];
        for (int b = 0; b < vk; b++) Rb[b] = cscm_get_bits(buf, rpos + (size_t)b * (size_t)m + o, e);
        uint64_t E1 = (np_u >= 1) ? cscm_get_bits(buf, H.q1pos + o, e) : 0ULL;
        uint64_t E2 = 0ULL;
        if (np_u == 2 && E1) {
            unsigned n1 = (unsigned)popcount64(E1);
            if (rk < H.q1_cnt) {
                unsigned nr = H.q1_cnt - rk < n1 ? (unsigned)(H.q1_cnt - rk) : n1;
                uint64_t X2 = cscm_get_bits(buf, H.q2pos + rk, nr);
                E2 = pdep64(X2, E1);
            }
            rk += n1;
        }
        uint32_t *v = vals + (o - c0);
#if defined(__AVX512F__) && defined(__AVX512BW__)
        const __m512i inc = _mm512_set1_epi32(1 << vk);
        for (unsigned h = 0; h < e; h += 16u) {
            __m512i x = _mm512_set1_epi32(1);
            for (int b = 0; b < vk; b++)
                x = _mm512_mask_add_epi32(x, (__mmask16)(Rb[b] >> h), x, _mm512_set1_epi32(1 << b));
            if (E1) x = _mm512_mask_add_epi32(x, (__mmask16)(E1 >> h), x, inc);
            if (E2) x = _mm512_mask_add_epi32(x, (__mmask16)(E2 >> h), x, inc);
            if (e - h >= 16u) _mm512_storeu_si512((void *)(v + h), x);
            else _mm512_mask_storeu_epi32((void *)(v + h), (__mmask16)cscm_lowmask(e - h), x);
        }
#else
        for (unsigned i = 0; i < e; i++) v[i] = 1u;
        for (int b = 0; b < vk; b++) { uint64_t w = Rb[b]; while (w) { v[ctz64(w)] += 1u << b; w &= w - 1ULL; } }
        if (E1) { uint64_t w = E1; while (w) { v[ctz64(w)] += 1u << vk; w &= w - 1ULL; } }
        if (E2) { uint64_t w = E2; while (w) { v[ctz64(w)] += 1u << vk; w &= w - 1ULL; } }
#endif
        while (ov_cur < H.n_ovf && next_ov_idx < o + e) {
            if (next_ov_idx >= o) v[next_ov_idx - o] = next_ov_val;
            ov_cur++;
            next_ov_idx = (ov_cur < H.n_ovf) ? cscm_ovf_read(buf, &H, ov_cur, m, &next_ov_val) : ~0u;
        }
    }
    return vals + (j0 - c0);
}

static inline uint32_t cscm_value_at(const uint8_t *buf, size_t pos, size_t bit_limit, uint32_t m, uint32_t i) {
    cscm_vh H;
    cscm_vhdr(buf, pos, bit_limit, m, &H);
    if (H.all_ones) return 1u;
    if (H.n_ovf) {
        uint32_t p = cscm_ovf_lower_bound(buf, &H, i);
        if (p < H.n_ovf) {
            uint32_t ov_val = 0u;
            uint32_t ov_idx = cscm_ovf_read(buf, &H, p, m, &ov_val);
            if (ov_idx == i) return ov_val;
        }
    }
    uint32_t r = 0u;
    for (int b = 0; b < (int)H.k; b++) r |= (uint32_t)cscm_get_bits(buf, H.rpos + (size_t)b * (size_t)m + i, 1u) << b;
    uint32_t q = 0u;
    if (H.np_u == 1u) {
        q = (uint32_t)cscm_get_bits(buf, H.q1pos + i, 1u);
    } else if (H.np_u == 2u) {
        if (cscm_get_bits(buf, H.q1pos + i, 1u)) {
            uint32_t c = i >> 6;
            uint32_t o = c << 6;
            uint32_t rk = (c == 0u || H.qcw == 0u)
                              ? 0u
                              : (uint32_t)cscm_get_bits(buf, H.q2chk + (size_t)(c - 1u) * H.qcw, H.qcw);
            if (i > o) {
                uint64_t w1 = cscm_get_bits(buf, H.q1pos + o, i - o);
                rk += (uint32_t)popcount64(w1);
            }
            q = 1u + (rk < H.q1_cnt ? (uint32_t)cscm_get_bits(buf, H.q2pos + rk, 1u) : 0u);
        }
    }
    return 1u + r + (q << H.k);
}

/* Decode one 64-element value chunk `[o, o + e)` for `count == 1` algebraic factoring (`matmul` / `rmatmul`):
   returns bitmask `gt1` (`bits in 0..e-1` where `count >= 2`), filling `vv[bi]` ONLY for set bits `bi` of `gt1`. */
static inline uint64_t cscm_vchunk_gt1(const uint8_t *buf, const cscm_vh *H, uint32_t m, uint32_t o, unsigned e,
                                       uint32_t *rk, uint32_t *ov_cur, uint32_t *next_ov_idx, uint32_t *next_ov_val,
                                       uint32_t vv[64]) {
    if (H->all_ones) return 0ULL;
    const int vk = H->k, np_u = H->np_u;
    const uint64_t emask = cscm_lowmask(e);
    uint64_t Rb[CSCM_MAX_K], r_or = 0ULL;
    for (int b = 0; b < vk; b++) {
        Rb[b] = cscm_get_bits(buf, H->rpos + (size_t)b * (size_t)m + o, e);
        r_or |= Rb[b];
    }
    uint64_t E1 = (np_u >= 1) ? cscm_get_bits(buf, H->q1pos + o, e) : 0ULL;
    uint64_t E2 = 0ULL;
    if (np_u == 2 && E1) {
        unsigned n1 = (unsigned)popcount64(E1);
        if (*rk < H->q1_cnt) {
            unsigned nr = H->q1_cnt - *rk < n1 ? (unsigned)(H->q1_cnt - *rk) : n1;
            uint64_t X2 = cscm_get_bits(buf, H->q2pos + *rk, nr);
            E2 = pdep64(X2, E1);
        }
        *rk += n1;
    }
    uint64_t gt1 = (r_or | E1) & emask;
    const int has_ov = (*ov_cur < H->n_ovf && *next_ov_idx < o + e);
    if (!gt1 && !has_ov) return 0ULL;
    if (gt1) {
#if defined(__AVX512F__) && defined(__AVX512BW__)
        const __m512i inc = _mm512_set1_epi32(1 << vk);
        for (unsigned h = 0; h < e; h += 16u) {
            if (!((gt1 >> h) & 0xFFFFu)) continue;
            __m512i x = _mm512_set1_epi32(1);
            for (int b = 0; b < vk; b++)
                x = _mm512_mask_add_epi32(x, (__mmask16)(Rb[b] >> h), x, _mm512_set1_epi32(1 << b));
            if (E1) x = _mm512_mask_add_epi32(x, (__mmask16)(E1 >> h), x, inc);
            if (E2) x = _mm512_mask_add_epi32(x, (__mmask16)(E2 >> h), x, inc);
            _mm512_storeu_si512((void *)(vv + h), x);
        }
#else
        for (uint64_t w = gt1; w; w &= w - 1ULL) vv[ctz64(w)] = 1u;
        for (int b = 0; b < vk; b++) { uint64_t w = Rb[b]; while (w) { vv[ctz64(w)] += 1u << b; w &= w - 1ULL; } }
        if (E1) { uint64_t w = E1; while (w) { vv[ctz64(w)] += 1u << vk; w &= w - 1ULL; } }
        if (E2) { uint64_t w = E2; while (w) { vv[ctz64(w)] += 1u << vk; w &= w - 1ULL; } }
#endif
    }
    while (*ov_cur < H->n_ovf && *next_ov_idx < o + e) {
        if (*next_ov_idx >= o) {
            unsigned bi = (unsigned)(*next_ov_idx - o);
            vv[bi] = *next_ov_val;
            gt1 |= (1ULL << bi);
        }
        (*ov_cur)++;
        *next_ov_idx = (*ov_cur < H->n_ovf) ? cscm_ovf_read(buf, H, *ov_cur, m, next_ov_val) : ~0u;
    }
    return gt1 & emask;
}

/* Decode positions `ids[0..m)` and optionally `vals[0..m)` for segment `s` of record `R`. */
static inline uint32_t cscm_seg(const uint8_t *buf, cscm_rec *R, int s, uint32_t U, uint32_t *ids, uint32_t *vals,
                                cscm_scratch *sc, size_t *vpos) {
    if (!((R->seg_mask >> s) & 1ULL)) {
        if (vpos) *vpos = 0u;
        return 0u;
    }
    size_t pos = R->seg[s];
    size_t limit = R->seg_end[s];
    uint32_t m = R->m[s];
    int tag = R->tag[s];
    if (tag == CSCM_TAG_BITMAP64) {
        size_t bpos = cscm_bitmap_bpos(pos, m, U);
        if (bpos + U > limit) {
            R->corrupt = 1;
            if (vpos) *vpos = limit;
            return 0u;
        }
        uint32_t got = cscm_bitmap_ids(buf, bpos, U, m, ids);
        if (got < m) {
            R->corrupt = 1;
            for (; got < m; got++) ids[got] = U - 1u;
        }
        pos = bpos + U;
    } else if (tag == CSCM_TAG_CRICE64) {
        pos = cscm_crice_decode(buf, pos, limit, m, U, ids, &R->corrupt);
    } else if (tag == CSCM_TAG_EF64) {
        pos = cscm_ef64_decode(buf, pos, limit, m, U, ids, &R->corrupt);
    } else if (tag == CSCM_TAG_ABSEF64) {
        uint32_t z = U - m;
        if (z == 0u) {
            for (uint32_t g = 0; g < U; g++) ids[g] = g;
        } else {
            pos = cscm_absef_efpos(pos, m, U);
            pos = cscm_ef_plain_decode(buf, pos, limit, z, U, sc->x, &R->corrupt);
            uint32_t nw = (U + 63u) >> 6;
            uint64_t *bm = sc->qbm;
            for (uint32_t w = 0; w < nw; w++) bm[w] = ~0ULL;
            if (U & 63u) bm[nw - 1u] = cscm_lowmask(U & 63u);
            for (uint32_t a = 0; a < z; a++) {
                uint32_t xa = sc->x[a];
                if (xa < U) bm[xa >> 6] &= ~(1ULL << (xa & 63u));
            }
            uint32_t got = cscm_words_to_ids(bm, nw, m, ids);
            if (got < m) {
                R->corrupt = 1;
                for (; got < m; got++) ids[got] = U - 1u;
            }
        }
    } else {
        R->corrupt = 1;
        if (vpos) *vpos = limit;
        return 0u;
    }
    if (vpos) *vpos = pos;
    if (vals && m) {
        size_t vend = cscm_values(buf, pos, limit, m, vals);
        if (vend != limit) R->corrupt = 1;
    }
    return m;
}

#endif /* CSCM_DECODE_H */
