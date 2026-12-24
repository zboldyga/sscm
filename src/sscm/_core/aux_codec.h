/* aux_codec.h: Unified Succinct `SSCMAUX\x01` (`In-Memory == On-Disk`) codecs & O(1) accessors.
 *
 * All 6 metadata sections in `SSCMAUX\x01` (`536 .. 64 + payload_bytes`) are 8-byte aligned
 * (`sec_len[i] % 8 == 0`, `0` when empty) and followed by `>= SSCM_PAD` (`64`) zeroed tail bytes
 * so every section is directly addressable zero-copy in RAM with 0 unpacked heap bytes on open:
 *   - Section 0 (`sscm_lfor64`) : Linear Frame-of-Reference (`LFOR-64`) over `grid_row_byte_off[0..grid_rows]`
 *   - Section 1 (`sscm_pfor64`) : Patched Frame-of-Reference (`PFOR-64`) over `grid_row_nnz[grid_rows]`
 *   - Section 2 (`sscm_pfor64`) : Patched Frame-of-Reference (`PFOR-64`) over `grid_row_excess[grid_rows]`
 *   - Section 3 (`sscm_pfor64`) : Patched Frame-of-Reference (`PFOR-64`) over `col_nnz_st[n_cols]`
 *   - Section 4 (`sscm_sos_sec`): Tile-wise `SEF-64` (`MODE_TILE_SEF64=0` / `DEAD_PACKED=1`) or `RAW_I32=2`
 *   - Section 5 (`sscm_pfor64`) : Patched Frame-of-Reference (`PFOR-64`) over `row_order[N]`
 */
#ifndef SSCM_AUX_CODEC_H
#define SSCM_AUX_CODEC_H

#include <stdint.h>
#include <stdlib.h>
#include <string.h>
#include "bitio.h"
#include "format.h"
#include "pool.h"

/* ---------------------------------------------------------------- 1. Section 0: `sscm_lfor64` (`grid_row_byte_off`) */

SSCM_INLINE void sscm_rbo_pair(const sscm_store *St, int64_t r, uint64_t *b0_out, uint64_t *b1_out) {
    if (SSCM_UNLIKELY((uint64_t)r >= St->rbo.n_rows)) {
        *b0_out = 0ULL;
        *b1_out = 0ULL;
        return;
    }
    uint64_t blk = (uint64_t)r >> 6;
    unsigned j = (unsigned)r & 63u;
    const uint8_t *hp = St->rbo.hdr + (blk << 4);
    uint64_t B_blk = load_u64_le(hp);
    uint64_t m = load_u64_le(hp + 8u);
    unsigned b = (unsigned)((m >> 41) & 0x7Fu);
    uint32_t sc = (uint32_t)(m >> 48);
    uint64_t step = (uint64_t)(sc & 0x7FFu) << (sc >> 11);
    uint64_t base_j = B_blk + (uint64_t)j * step;
    uint64_t pos = (m & ((1ULL << 41) - 1ULL)) + (uint64_t)j * (uint64_t)b;
    if (SSCM_UNLIKELY(b > 64u || pos > St->rbo.bit_limit || 2ULL * (uint64_t)b > St->rbo.bit_limit - pos)) {
        *b0_out = 0ULL;
        *b1_out = 0ULL;
        return;
    }
    uint64_t d0, d1;
#ifdef SSCM_CANARY_BUG_5
    if (SSCM_LIKELY(b <= 29u)) {
#else
    if (SSCM_LIKELY(b <= 28u)) {
#endif
        uint64_t raw = load_u64_le(St->rbo.bits + (pos >> 3)) >> (pos & 7u);
        uint64_t mask = (1ULL << b) - 1ULL;
        d0 = raw & mask;
        d1 = (raw >> b) & mask;
    } else {
        d0 = sscm_get_bits(St->rbo.bits, (size_t)pos, b);
        d1 = sscm_get_bits(St->rbo.bits, (size_t)(pos + b), b);
    }
    uint64_t b0 = base_j + d0;
    uint64_t b1 = base_j + step + d1;
    if (SSCM_UNLIKELY(b1 < b0 || b1 > St->payload_bytes)) {
        b0 = 0ULL;
        b1 = 0ULL;
    }
    *b0_out = b0;
    *b1_out = b1;
}

static inline void sscm_rbo_unpack_all(const sscm_store *St, uint64_t *out) {
    uint64_t Np = St->rbo.n_rows;
    out[0] = 0ULL;
    if (Np == 0ULL) return;
    uint64_t n_blk = (Np + 63ULL) >> 6;
    for (uint64_t blk = 0ULL; blk < n_blk; blk++) {
        uint64_t i0 = blk << 6;
        unsigned cnt = (unsigned)((Np - i0 < 64ULL) ? (Np - i0) : 64ULL);
        const uint8_t *hp = St->rbo.hdr + (blk << 4);
        uint64_t B_blk = load_u64_le(hp);
        uint64_t m = load_u64_le(hp + 8u);
        unsigned b = (unsigned)((m >> 41) & 0x7Fu);
        uint32_t sc = (uint32_t)(m >> 48);
        uint64_t step = (uint64_t)(sc & 0x7FFu) << (sc >> 11);
        uint64_t bit_off = m & ((1ULL << 41) - 1ULL);
        if (SSCM_UNLIKELY(b > 64u || bit_off > St->rbo.bit_limit ||
                          (uint64_t)(cnt + 1u) * (uint64_t)b > St->rbo.bit_limit - bit_off)) {
            uint64_t pv = (i0 > 0ULL) ? out[i0] : 0ULL;
            for (unsigned j = 0u; j <= cnt; j++) out[i0 + j] = pv;
            continue;
        }
        if (b == 0u) {
            for (unsigned j = 0u; j <= cnt; j++) {
                out[i0 + j] = B_blk + (uint64_t)j * step;
            }
        } else {
            for (unsigned j = 0u; j <= cnt; j++) {
                uint64_t dj = sscm_get_bits(St->rbo.bits, (size_t)(bit_off + (uint64_t)j * b), b);
                out[i0 + j] = B_blk + (uint64_t)j * step + dj;
            }
        }
    }
}

static inline int sscm_lfor64_encode(const uint32_t *row_byte_len, int64_t Np, uint8_t **out_buf, size_t *out_len) {
    *out_buf = NULL;
    *out_len = 0u;
    if (Np < 0) return SSCM_EINVAL;
    if (Np == 0) return SSCM_OK;

    uint64_t n_blk = ((uint64_t)Np + 63ULL) >> 6;
    if (n_blk > ((~(size_t)0) - 64u) / 16u) return SSCM_ENOMEM;
    size_t hdr_bytes = 16u + 16u * (size_t)n_blk;
    uint8_t *hdr_tmp = (uint8_t *)calloc(hdr_bytes, 1u);
    if (!hdr_tmp) return SSCM_ENOMEM;

    sscm_bw_t w = {NULL, 0u, 0u, 0};
    sscm_bw_reserve(&w, (size_t)n_blk * 256u);
    if (w.err) {
        free(hdr_tmp);
        return SSCM_ENOMEM;
    }

    uint64_t cur_off = 0ULL;
    uint64_t off_blk[65];
    int64_t s_arr[65];

    for (uint64_t blk = 0ULL; blk < n_blk; blk++) {
        int64_t i0 = (int64_t)(blk << 6);
        unsigned cnt = (unsigned)((Np - i0 < 64) ? (Np - i0) : 64);
        off_blk[0] = cur_off;
        for (unsigned j = 0u; j < cnt; j++) {
            uint64_t nxt = cur_off + (uint64_t)row_byte_len[i0 + (int64_t)j];
            if (nxt < cur_off || nxt > (1ULL << 62)) {
                free(w.buf);
                free(hdr_tmp);
                return SSCM_EOVERFLOW;
            }
            cur_off = nxt;
            off_blk[j + 1u] = cur_off;
        }
        uint64_t span = off_blk[cnt] - off_blk[0];
        uint64_t raw_step = span / (uint64_t)cnt;
        uint32_t mant, sh;
        if (raw_step < 2048ULL) {
            sh = 0u;
            mant = (uint32_t)raw_step;
        } else {
            sh = (unsigned)(sscm_bw64(raw_step) - 11);
            if (sh > 31u) sh = 31u;
            mant = (uint32_t)((raw_step >> sh) & 0x7FFu);
        }
        uint16_t step_code = (uint16_t)(mant | (sh << 11));
        uint64_t step = (uint64_t)mant << sh;

        int64_t s_min = 0, s_max = 0;
        for (unsigned j = 0u; j <= cnt; j++) {
            int64_t sj = (int64_t)(off_blk[j] - off_blk[0]) - (int64_t)((uint64_t)j * step);
            s_arr[j] = sj;
            if (sj < s_min) s_min = sj;
            if (sj > s_max) s_max = sj;
        }
        uint64_t max_d = (uint64_t)s_max - (uint64_t)s_min;
        unsigned b = (unsigned)sscm_bw64(max_d);
        uint64_t B_blk = off_blk[0] + (uint64_t)s_min;
        uint64_t bit_off = (uint64_t)w.pos;
        if (bit_off >= (1ULL << 41)) {
            free(w.buf);
            free(hdr_tmp);
            return SSCM_EOVERFLOW;
        }

        uint8_t *hp = hdr_tmp + 16u + (size_t)(blk << 4);
        store_u64_le(hp, B_blk);
        store_u64_le(hp + 8u, bit_off | ((uint64_t)b << 41) | ((uint64_t)step_code << 48));

        if (b > 0u) {
            for (unsigned j = 0u; j <= cnt; j++) {
                uint64_t dj = (uint64_t)s_arr[j] - (uint64_t)s_min;
                sscm_put_bits(&w, dj, b);
            }
            if (w.err) {
                free(w.buf);
                free(hdr_tmp);
                return SSCM_ENOMEM;
            }
        }
    }

    store_u64_le(hdr_tmp + 0u, (uint64_t)Np);
    store_u64_le(hdr_tmp + 8u, cur_off);

    size_t bits_bytes = ((w.pos + 63u) >> 6) * 8u;
    size_t raw_bits_bytes = (w.pos + 7u) >> 3;
    size_t sec_len = hdr_bytes + bits_bytes;
    uint8_t *sec = (uint8_t *)calloc(sec_len, 1u);
    if (!sec) {
        free(w.buf);
        free(hdr_tmp);
        return SSCM_ENOMEM;
    }
    memcpy(sec, hdr_tmp, hdr_bytes);
    if (raw_bits_bytes > 0u) memcpy(sec + hdr_bytes, w.buf, raw_bits_bytes);
    free(w.buf);
    free(hdr_tmp);
    *out_buf = sec;
    *out_len = sec_len;
    return SSCM_OK;
}

static inline int sscm_lfor64_init(sscm_lfor64 *lf, const uint8_t *sec, size_t sec_len,
                                   int64_t expected_Np, uint64_t expected_total_bytes, int full_check) {
    *lf = (sscm_lfor64){0};
    if (expected_Np < 0 || (sec_len & 7u) != 0u) return SSCM_ECORRUPT;
    if (expected_Np == 0) {
        return (sec_len == 0u && expected_total_bytes == 0ULL) ? SSCM_OK : SSCM_ECORRUPT;
    }
    if (sec_len < 32u) return SSCM_ECORRUPT;

    uint64_t n_rows = load_u64_le(sec + 0u);
    uint64_t tot_bytes = load_u64_le(sec + 8u);
    if (n_rows != (uint64_t)expected_Np || tot_bytes != expected_total_bytes) return SSCM_ECORRUPT;

    uint64_t n_blk = (n_rows + 63ULL) >> 6;
    if (n_blk > (sec_len - 16u) / 16u) return SSCM_ECORRUPT;
    size_t hdr_end = 16u + 16u * (size_t)n_blk;
    size_t bits_len = sec_len - hdr_end;
    size_t bit_limit = bits_len * 8u;

    /* O(1) endpoint sanity checks even when `full_check == 0` */
    {
        uint64_t m0 = load_u64_le(sec + 16u + 8u);
        if ((m0 & ((1ULL << 41) - 1ULL)) != 0ULL || ((m0 >> 41) & 0x7Fu) > 64u) return SSCM_ECORRUPT;
        uint64_t last_blk = n_blk - 1ULL;
        unsigned last_cnt = (unsigned)((n_rows - (last_blk << 6) < 64ULL) ? (n_rows - (last_blk << 6)) : 64ULL);
        uint64_t ml = load_u64_le(sec + 16u + (size_t)(last_blk << 4) + 8u);
        uint64_t bo_l = ml & ((1ULL << 41) - 1ULL);
        unsigned b_l = (unsigned)((ml >> 41) & 0x7Fu);
        if (b_l > 64u || bo_l > bit_limit || (uint64_t)(last_cnt + 1u) * (uint64_t)b_l > bit_limit - bo_l) {
            return SSCM_ECORRUPT;
        }
    }

    lf->hdr = sec + 16u;
    lf->bits = sec + hdr_end;
    lf->n_rows = n_rows;
    lf->total_bytes = tot_bytes;
    lf->bit_limit = (uint64_t)bit_limit;

    if (full_check) {
        uint64_t cur_bit = 0ULL;
        uint64_t prev_seam = 0ULL;
        for (uint64_t blk = 0ULL; blk < n_blk; blk++) {
            uint64_t i0 = blk << 6;
            unsigned cnt = (unsigned)((n_rows - i0 < 64ULL) ? (n_rows - i0) : 64ULL);
            const uint8_t *hp = lf->hdr + (blk << 4);
            uint64_t B_blk = load_u64_le(hp);
            uint64_t m = load_u64_le(hp + 8u);
            uint64_t bit_off = m & ((1ULL << 41) - 1ULL);
            unsigned b = (unsigned)((m >> 41) & 0x7Fu);
            if (b > 64u || bit_off != cur_bit) return SSCM_ECORRUPT;
            uint64_t need_bits = (uint64_t)(cnt + 1u) * (uint64_t)b;
            if (need_bits > bit_limit - (size_t)cur_bit) return SSCM_ECORRUPT;
            uint32_t sc = (uint32_t)(m >> 48);
            uint64_t step = (uint64_t)(sc & 0x7FFu) << (sc >> 11);
            uint64_t prev_off = 0ULL;
            for (unsigned j = 0u; j <= cnt; j++) {
                uint64_t dj = b ? sscm_get_bits(lf->bits, (size_t)(cur_bit + (uint64_t)j * b), b) : 0ULL;
                uint64_t oj = B_blk + (uint64_t)j * step + dj;
                if (j == 0u) {
                    if (oj != prev_seam) return SSCM_ECORRUPT;
                } else {
                    if (oj < prev_off) return SSCM_ECORRUPT;
                }
                prev_off = oj;
            }
            prev_seam = prev_off;
            cur_bit += need_bits;
        }
        if (prev_seam != tot_bytes) return SSCM_ECORRUPT;
        size_t exp_bits_bytes = (((size_t)cur_bit + 63u) >> 6) * 8u;
        if (exp_bits_bytes != bits_len) return SSCM_ECORRUPT;
        unsigned rem = (unsigned)(bit_limit - (size_t)cur_bit);
        if (rem > 0u && sscm_get_bits(lf->bits, (size_t)cur_bit, rem) != 0ULL) return SSCM_ECORRUPT;
    }

    return SSCM_OK;
}

/* ---------------------------------------------------------------- 2. Sections 1, 2, 3, 5: `sscm_pfor64` */

SSCM_INLINE uint64_t sscm_pfor64_get(const sscm_pfor64 *p, int64_t idx) {
    if (SSCM_UNLIKELY((uint64_t)idx >= p->n_stored)) return 0ULL;
    if (p->mode == SSCM_PFOR_CONST) return p->const_val;
    uint64_t blk = (uint64_t)idx >> 6;
    unsigned j = (unsigned)idx & 63u;
    uint64_t mn, bit_off;
    unsigned b_base, has_exc;
    if (SSCM_LIKELY(p->mode == SSCM_PFOR_U24)) {
        uint64_t h = load_u64_le(p->hdr + (blk << 3));
        bit_off = h & ((1ULL << 33) - 1ULL);
        b_base = (unsigned)((h >> 33) & 0x3Fu);
        has_exc = (unsigned)((h >> 39) & 1ULL);
        mn = h >> 40;
        if (SSCM_LIKELY(!has_exc)) {
            uint64_t pos = bit_off + (uint64_t)j * (uint64_t)b_base;
            if (SSCM_UNLIKELY(b_base > 32u || pos > p->bit_limit || (uint64_t)b_base > p->bit_limit - pos)) return 0ULL;
            return mn + sscm_get_bits(p->bits, (size_t)pos, b_base);
        }
    } else {
        const uint8_t *hp = p->hdr + (blk << 4);
        mn = load_u64_le(hp);
        uint64_t w1 = load_u64_le(hp + 8u);
        bit_off = w1 & ((1ULL << 48) - 1ULL);
        b_base = (unsigned)((w1 >> 48) & 0x7Fu);
        has_exc = (unsigned)((w1 >> 55) & 1ULL);
        if (SSCM_LIKELY(!has_exc)) {
            uint64_t pos = bit_off + (uint64_t)j * (uint64_t)b_base;
            if (SSCM_UNLIKELY(b_base > 64u || pos > p->bit_limit || (uint64_t)b_base > p->bit_limit - pos)) return 0ULL;
            return mn + sscm_get_bits(p->bits, (size_t)pos, b_base);
        }
    }
    if (SSCM_UNLIKELY(b_base > 64u || bit_off > p->bit_limit || 70ULL > p->bit_limit - bit_off)) return 0ULL;
    uint64_t emask = sscm_get_bits(p->bits, (size_t)bit_off, 64u);
    if (SSCM_LIKELY(!((emask >> j) & 1ULL))) {
        uint64_t pos = bit_off + 70ULL + (uint64_t)j * (uint64_t)b_base;
        if (SSCM_UNLIKELY(pos > p->bit_limit || (uint64_t)b_base > p->bit_limit - pos)) return 0ULL;
        return mn + sscm_get_bits(p->bits, (size_t)pos, b_base);
    }
    unsigned b_exc = (unsigned)sscm_get_bits(p->bits, (size_t)(bit_off + 64ULL), 6u) + 1u;
    uint64_t rem = p->n_stored - (blk << 6);
    uint64_t cnt = (rem < 64ULL) ? rem : 64ULL;
    unsigned rank = (unsigned)popcount64(emask & ((1ULL << j) - 1ULL));
    uint64_t epos64 = bit_off + 70ULL + cnt * (uint64_t)b_base + (uint64_t)rank * (uint64_t)b_exc;
    if (SSCM_UNLIKELY(epos64 > p->bit_limit || (uint64_t)b_exc > p->bit_limit - epos64)) return 0ULL;
    return mn + sscm_get_bits(p->bits, (size_t)epos64, b_exc);
}

SSCM_INLINE uint32_t sscm_grid_row_nnz_at(const sscm_store *St, int64_t gr) {
    return (uint32_t)sscm_pfor64_get(&St->gr_nnz_pfor, gr);
}

SSCM_INLINE uint64_t sscm_grid_row_sum_at(const sscm_store *St, int64_t gr) {
    return (uint64_t)sscm_grid_row_nnz_at(St, gr) + sscm_pfor64_get(&St->gr_exc_pfor, gr);
}

SSCM_INLINE uint64_t sscm_col_nnz_st_at(const sscm_store *St, int64_t sid) {
    return sscm_pfor64_get(&St->col_nnz_pfor, sid);
}

SSCM_INLINE int64_t sscm_row_of_stored_at(const sscm_store *St, int64_t sr) {
    return St->L.has_row_order ? (int64_t)sscm_pfor64_get(&St->rord_pfor, sr) : sr;
}

#define SSCM_DEF_PFOR64_UNPACK(FNAME, OUT_T, ZERO_V)                                                      \
static inline void FNAME(const sscm_pfor64 *p, OUT_T *out) {                                                  \
    uint64_t n = p->n_total;                                                                                  \
    if (n == 0ULL) return;                                                                                    \
    if (p->mode == SSCM_PFOR_CONST) {                                                                         \
        OUT_T cv = (OUT_T)p->const_val;                                                                       \
        if (cv == (ZERO_V)) {                                                                                 \
            memset(out, 0, (size_t)n * sizeof(OUT_T));                                                        \
        } else {                                                                                              \
            for (uint64_t i = 0ULL; i < n; i++) out[i] = cv;                                                  \
        }                                                                                                     \
        return;                                                                                               \
    }                                                                                                         \
    uint64_t n_st = p->n_stored;                                                                              \
    uint64_t n_blk = (n_st + 63ULL) >> 6;                                                                     \
    for (uint64_t blk = 0ULL; blk < n_blk; blk++) {                                                           \
        uint64_t i0 = blk << 6;                                                                               \
        unsigned cnt = (unsigned)((n_st - i0 < 64ULL) ? (n_st - i0) : 64ULL);                                 \
        uint64_t mn, bit_off;                                                                                 \
        unsigned b_base, has_exc;                                                                             \
        if (SSCM_LIKELY(p->mode == SSCM_PFOR_U24)) {                                                          \
            uint64_t h = load_u64_le(p->hdr + (blk << 3));                                                    \
            bit_off = h & ((1ULL << 33) - 1ULL);                                                              \
            b_base = (unsigned)((h >> 33) & 0x3Fu);                                                           \
            has_exc = (unsigned)((h >> 39) & 1ULL);                                                           \
            mn = h >> 40;                                                                                     \
        } else {                                                                                              \
            const uint8_t *hp = p->hdr + (blk << 4);                                                          \
            mn = load_u64_le(hp);                                                                             \
            uint64_t w1 = load_u64_le(hp + 8u);                                                               \
            bit_off = w1 & ((1ULL << 48) - 1ULL);                                                             \
            b_base = (unsigned)((w1 >> 48) & 0x7Fu);                                                          \
            has_exc = (unsigned)((w1 >> 55) & 1ULL);                                                          \
        }                                                                                                     \
        uint64_t min_need = (has_exc ? 70ULL : 0ULL) + (uint64_t)cnt * (uint64_t)b_base;                      \
        if (SSCM_UNLIKELY(b_base > 64u || bit_off > p->bit_limit || min_need > p->bit_limit - bit_off)) {     \
            memset(out + i0, 0, (size_t)cnt * sizeof(OUT_T));                                                 \
            continue;                                                                                         \
        }                                                                                                     \
        OUT_T mnv = (OUT_T)mn;                                                                                \
        size_t bpos = (size_t)(has_exc ? (bit_off + 70ULL) : bit_off);                                        \
        if (b_base == 0u) {                                                                                   \
            for (unsigned j = 0u; j < cnt; j++) out[i0 + j] = mnv;                                            \
        } else if (cnt == 64u) {                                                                              \
            for (unsigned j = 0u; j < 64u; j += 4u) {                                                         \
                out[i0 + j + 0u] = mnv + (OUT_T)sscm_get_bits(p->bits, bpos, b_base);                         \
                out[i0 + j + 1u] = mnv + (OUT_T)sscm_get_bits(p->bits, bpos + b_base, b_base);                \
                out[i0 + j + 2u] = mnv + (OUT_T)sscm_get_bits(p->bits, bpos + 2u * b_base, b_base);           \
                out[i0 + j + 3u] = mnv + (OUT_T)sscm_get_bits(p->bits, bpos + 3u * b_base, b_base);           \
                bpos += 4u * b_base;                                                                          \
            }                                                                                                 \
        } else {                                                                                              \
            for (unsigned j = 0u; j < cnt; j++) {                                                             \
                out[i0 + j] = mnv + (OUT_T)sscm_get_bits(p->bits, bpos + (size_t)j * b_base, b_base);         \
            }                                                                                                 \
        }                                                                                                     \
        if (has_exc) {                                                                                        \
            uint64_t emask = sscm_get_bits(p->bits, (size_t)bit_off, 64u);                                    \
            unsigned b_exc = (unsigned)sscm_get_bits(p->bits, (size_t)(bit_off + 64ULL), 6u) + 1u;            \
            if (SSCM_UNLIKELY((uint64_t)popcount64(emask) * (uint64_t)b_exc > p->bit_limit - bit_off - min_need)) { \
                continue;                                                                                     \
            }                                                                                                 \
            size_t epos = (size_t)(bit_off + 70ULL + (uint64_t)cnt * (uint64_t)b_base);                       \
            for (uint64_t m = emask; m; m &= m - 1ULL) {                                                      \
                unsigned lane = (unsigned)ctz64(m);                                                           \
                if (SSCM_LIKELY(lane < cnt)) {                                                                \
                    out[i0 + lane] = mnv + (OUT_T)sscm_get_bits(p->bits, epos, b_exc);                        \
                }                                                                                             \
                epos += b_exc;                                                                                \
            }                                                                                                 \
        }                                                                                                     \
    }                                                                                                         \
    if (n_st < n) {                                                                                           \
        for (uint64_t z = n_st; z < n; z++) out[z] = (ZERO_V);                                                \
    }                                                                                                         \
}

SSCM_DEF_PFOR64_UNPACK(sscm_pfor64_unpack_u32, uint32_t, 0u)
SSCM_DEF_PFOR64_UNPACK(sscm_pfor64_unpack_u64, uint64_t, 0ULL)
#undef SSCM_DEF_PFOR64_UNPACK

typedef struct {
    uint64_t mn;
    uint64_t bit_off;
    uint8_t b_base;
    uint8_t has_exc;
} sscm_pfor_blk_meta;

static inline int sscm_pfor64_encode_any(const void *data, int is_u64, int64_t n,
                                         uint8_t **out_buf, size_t *out_len) {
    *out_buf = NULL;
    *out_len = 0u;
    if (n < 0) return SSCM_EINVAL;
    if (n == 0) return SSCM_OK;

    const uint64_t *a64 = (const uint64_t *)data;
    const uint32_t *a32 = (const uint32_t *)data;
    #define SSCM_PFOR_VAL(idx) (is_u64 ? a64[(idx)] : (uint64_t)a32[(idx)])

    uint64_t v0 = SSCM_PFOR_VAL(0);
    int all_same = 1;
    for (int64_t i = 1; i < n; i++) {
        if (SSCM_PFOR_VAL(i) != v0) {
            all_same = 0;
            break;
        }
    }
    if (all_same) {
        uint8_t *buf = (uint8_t *)calloc(32u, 1u);
        if (!buf) return SSCM_ENOMEM;
        store_u64_le(buf + 0u, (uint64_t)n);
        store_u64_le(buf + 8u, (uint64_t)n);
        store_u64_le(buf + 16u, v0);
        buf[24] = SSCM_PFOR_CONST;
        *out_buf = buf;
        *out_len = 32u;
        return SSCM_OK;
    }

    int64_t n_stored = n;
    while (n_stored > 1 && SSCM_PFOR_VAL(n_stored - 1) == 0ULL) n_stored--;
    uint64_t n_blk = ((uint64_t)n_stored + 63ULL) >> 6;
    if (n_blk > ((~(size_t)0) - 64u) / sizeof(sscm_pfor_blk_meta)) return SSCM_ENOMEM;

    sscm_pfor_blk_meta *meta = (sscm_pfor_blk_meta *)malloc((size_t)n_blk * sizeof(sscm_pfor_blk_meta));
    if (!meta) return SSCM_ENOMEM;

    sscm_bw_t w = {NULL, 0u, 0u, 0};
    sscm_bw_reserve(&w, (size_t)n_blk * 256u);
    if (w.err) {
        free(meta);
        return SSCM_ENOMEM;
    }

    uint64_t max_mn = 0ULL;
    unsigned max_fb = 0u;
    uint64_t d_arr[64];

    for (uint64_t blk = 0ULL; blk < n_blk; blk++) {
        int64_t i0 = (int64_t)(blk << 6);
        unsigned cnt = (unsigned)((n_stored - i0 < 64) ? (n_stored - i0) : 64);
        uint64_t mn = SSCM_PFOR_VAL(i0);
        uint64_t mx = mn;
        for (unsigned j = 1u; j < cnt; j++) {
            uint64_t v = SSCM_PFOR_VAL(i0 + (int64_t)j);
            if (v < mn) mn = v;
            if (v > mx) mx = v;
        }
        if (mn > max_mn) max_mn = mn;
        unsigned fb = (unsigned)sscm_bw64(mx - mn);
        if (fb > max_fb) max_fb = fb;

        for (unsigned j = 0u; j < cnt; j++) {
            d_arr[j] = SSCM_PFOR_VAL(i0 + (int64_t)j) - mn;
        }

        uint64_t unpatched_bits = (uint64_t)cnt * (uint64_t)fb;
        unsigned b_base = fb;
        unsigned has_exc = 0u;

        if (n >= 16 && fb >= 4u && cnt >= 16u) {
            unsigned bw_hist[65] = {0};
            for (unsigned j = 0u; j < cnt; j++) {
                bw_hist[(unsigned)sscm_bw64(d_arr[j])]++;
            }
            unsigned n_exc = 0u;
            uint64_t best_patched = ~0ULL;
            unsigned best_bb = fb;
            for (int bb = (int)fb - 1; bb >= 0; bb--) {
                n_exc += bw_hist[bb + 1];
                if (n_exc >= 1u) {
                    uint64_t cost = 70ULL + (uint64_t)cnt * (uint64_t)bb + (uint64_t)n_exc * (uint64_t)fb;
                    if (cost <= best_patched) {
                        best_patched = cost;
                        best_bb = (unsigned)bb;
                    }
                }
            }
            if (best_patched < ~0ULL && best_patched + 32ULL <= unpatched_bits) {
                has_exc = 1u;
                b_base = best_bb;
            }
        }

        uint64_t bit_off = (uint64_t)w.pos;
        if (bit_off >= (1ULL << 48)) {
            free(w.buf);
            free(meta);
            return SSCM_EOVERFLOW;
        }
        meta[blk].mn = mn;
        meta[blk].bit_off = bit_off;
        meta[blk].b_base = (uint8_t)b_base;
        meta[blk].has_exc = (uint8_t)has_exc;

        if (!has_exc) {
            if (b_base > 0u) {
                for (unsigned j = 0u; j < cnt; j++) {
                    sscm_put_bits(&w, d_arr[j], b_base);
                }
            }
        } else {
            uint64_t thresh = 1ULL << b_base;
            uint64_t emask = 0ULL;
            for (unsigned j = 0u; j < cnt; j++) {
                if (d_arr[j] >= thresh) emask |= (1ULL << j);
            }
            sscm_put_bits(&w, emask, 64u);
            sscm_put_bits(&w, (uint64_t)(fb - 1u), 6u);
            if (b_base > 0u) {
                for (unsigned j = 0u; j < cnt; j++) {
                    sscm_put_bits(&w, ((emask >> j) & 1ULL) ? 0ULL : d_arr[j], b_base);
                }
            }
            for (unsigned j = 0u; j < cnt; j++) {
                if ((emask >> j) & 1ULL) sscm_put_bits(&w, d_arr[j], fb);
            }
        }
        if (w.err) {
            free(w.buf);
            free(meta);
            return SSCM_ENOMEM;
        }
    }
    #undef SSCM_PFOR_VAL

    uint64_t total_bits = (uint64_t)w.pos;
    uint8_t mode = (max_mn < (1ULL << 24) && max_fb <= 32u && total_bits < (1ULL << 33))
                       ? SSCM_PFOR_U24
                       : SSCM_PFOR_U64;
    size_t hsz = (mode == SSCM_PFOR_U24) ? 8u : 16u;
    size_t bits_byte_off = 32u + (size_t)n_blk * hsz;
    size_t bits_bytes = (((size_t)total_bits + 63u) >> 6) * 8u;
    size_t raw_bits_bytes = ((size_t)total_bits + 7u) >> 3;
    size_t sec_len = bits_byte_off + bits_bytes;

    uint8_t *sec = (uint8_t *)calloc(sec_len, 1u);
    if (!sec) {
        free(w.buf);
        free(meta);
        return SSCM_ENOMEM;
    }

    store_u64_le(sec + 0u, (uint64_t)n);
    store_u64_le(sec + 8u, (uint64_t)n_stored);
    store_u64_le(sec + 16u, (uint64_t)bits_byte_off);
    sec[24] = mode;

    uint8_t *hp = sec + 32u;
    if (mode == SSCM_PFOR_U24) {
        for (uint64_t blk = 0ULL; blk < n_blk; blk++) {
            uint64_t hw = meta[blk].bit_off |
                          ((uint64_t)meta[blk].b_base << 33) |
                          ((uint64_t)meta[blk].has_exc << 39) |
                          (meta[blk].mn << 40);
            store_u64_le(hp + (size_t)(blk << 3), hw);
        }
    } else {
        for (uint64_t blk = 0ULL; blk < n_blk; blk++) {
            store_u64_le(hp + (size_t)(blk << 4), meta[blk].mn);
            uint64_t hw1 = meta[blk].bit_off |
                           ((uint64_t)meta[blk].b_base << 48) |
                           ((uint64_t)meta[blk].has_exc << 55);
            store_u64_le(hp + (size_t)(blk << 4) + 8u, hw1);
        }
    }

    if (raw_bits_bytes > 0u) memcpy(sec + bits_byte_off, w.buf, raw_bits_bytes);
    free(w.buf);
    free(meta);
    *out_buf = sec;
    *out_len = sec_len;
    return SSCM_OK;
}

static inline int sscm_pfor64_encode_u32(const uint32_t *a, int64_t n, uint8_t **out_buf, size_t *out_len) {
    return sscm_pfor64_encode_any(a, 0, n, out_buf, out_len);
}

static inline int sscm_pfor64_encode_u64(const uint64_t *a, int64_t n, uint8_t **out_buf, size_t *out_len) {
    return sscm_pfor64_encode_any(a, 1, n, out_buf, out_len);
}

static inline int sscm_pfor64_init(sscm_pfor64 *p, const uint8_t *sec, size_t sec_len,
                                   int64_t expected_n, uint64_t max_allowed_val, int full_check) {
    *p = (sscm_pfor64){0};
    if (expected_n < 0 || (sec_len & 7u) != 0u) return SSCM_ECORRUPT;
    if (expected_n == 0) {
        return (sec_len == 0u) ? SSCM_OK : SSCM_ECORRUPT;
    }
    if (sec_len < 32u) return SSCM_ECORRUPT;

    uint64_t n_tot = load_u64_le(sec + 0u);
    uint64_t n_st = load_u64_le(sec + 8u);
    uint64_t v_or_off = load_u64_le(sec + 16u);
    uint8_t mode = sec[24];
#ifdef __CPROVER__
    int hdr_z_ok = 1;
    for (int k = 25; k < 32; k++) {
        if (sec[k] != 0u) hdr_z_ok = 0;
    }
    if (!hdr_z_ok) return SSCM_ECORRUPT;
#else
    for (int k = 25; k < 32; k++) {
        if (sec[k] != 0u) return SSCM_ECORRUPT;
    }
#endif
    if (n_tot != (uint64_t)expected_n) return SSCM_ECORRUPT;

    if (mode == SSCM_PFOR_CONST) {
        if (sec_len != 32u || n_st != n_tot || v_or_off > max_allowed_val) return SSCM_ECORRUPT;
        p->n_total = n_tot;
        p->n_stored = n_st;
        p->const_val = v_or_off;
        p->mode = SSCM_PFOR_CONST;
        return SSCM_OK;
    }
    if (mode != SSCM_PFOR_U24 && mode != SSCM_PFOR_U64) return SSCM_ECORRUPT;
    if (n_st == 0ULL || n_st > n_tot) return SSCM_ECORRUPT;

    uint64_t n_blk = (n_st + 63ULL) >> 6;
    unsigned hsh = (mode == SSCM_PFOR_U24) ? 3u : 4u;
    size_t hsz = (size_t)1u << hsh;
    if (n_blk > ((sec_len - 32u) >> hsh)) return SSCM_ECORRUPT;
    size_t exp_bits_off = 32u + (size_t)n_blk * hsz;
    if (v_or_off != (uint64_t)exp_bits_off || exp_bits_off > sec_len) return SSCM_ECORRUPT;

    size_t bits_len = sec_len - exp_bits_off;
    size_t bit_limit = bits_len * 8u;

    p->hdr = sec + 32u;
    p->bits = sec + exp_bits_off;
    p->n_total = n_tot;
    p->n_stored = n_st;
    p->bit_limit = (uint64_t)bit_limit;
    p->mode = mode;

    /* O(1) first & last block bounds checks even when `full_check == 0` */
    {
        uint64_t bo0, bb0;
        if (mode == SSCM_PFOR_U24) {
            uint64_t h0 = load_u64_le(p->hdr);
            bo0 = h0 & ((1ULL << 33) - 1ULL);
            bb0 = (h0 >> 33) & 0x3Fu;
            if (bb0 > 32ULL) return SSCM_ECORRUPT;
        } else {
            uint64_t w1 = load_u64_le(p->hdr + 8u);
            bo0 = w1 & ((1ULL << 48) - 1ULL);
            bb0 = (w1 >> 48) & 0x7Fu;
            if (bb0 > 64ULL || (w1 >> 56) != 0ULL) return SSCM_ECORRUPT;
        }
        if (bo0 != 0ULL) return SSCM_ECORRUPT;

        uint64_t last_blk = n_blk - 1ULL;
        unsigned last_cnt = (unsigned)((n_st - (last_blk << 6) < 64ULL) ? (n_st - (last_blk << 6)) : 64ULL);
        uint64_t bol, bbl, hel;
        if (mode == SSCM_PFOR_U24) {
            uint64_t hl = load_u64_le(p->hdr + (size_t)(last_blk << 3));
            bol = hl & ((1ULL << 33) - 1ULL);
            bbl = (hl >> 33) & 0x3Fu;
            hel = (hl >> 39) & 1ULL;
            if (bbl > 32ULL) return SSCM_ECORRUPT;
        } else {
            uint64_t wl = load_u64_le(p->hdr + (size_t)(last_blk << 4) + 8u);
            bol = wl & ((1ULL << 48) - 1ULL);
            bbl = (wl >> 48) & 0x7Fu;
            hel = (wl >> 55) & 1ULL;
            if (bbl > 64ULL || (wl >> 56) != 0ULL) return SSCM_ECORRUPT;
        }
        uint64_t min_need = (hel ? 70ULL : 0ULL) + (uint64_t)last_cnt * bbl;
        if (bol > bit_limit || min_need > bit_limit - bol) return SSCM_ECORRUPT;
    }

    if (full_check) {
#ifdef __CPROVER__
        int fc_ok = 1;
        uint64_t cur_bit = 0ULL;
        for (uint64_t blk = 0ULL; blk < n_blk; blk++) {
            uint64_t i0 = blk << 6;
            unsigned cnt = (unsigned)((n_st - i0 < 64ULL) ? (n_st - i0) : 64ULL);
            uint64_t mn = 0ULL, bit_off = 0ULL;
            unsigned b_base = 0u, has_exc = 0u;
            if (mode == SSCM_PFOR_U24) {
                uint64_t h = load_u64_le(p->hdr + (size_t)(blk << 3));
                bit_off = h & ((1ULL << 33) - 1ULL);
                b_base = (unsigned)((h >> 33) & 0x3Fu);
                has_exc = (unsigned)((h >> 39) & 1ULL);
                mn = h >> 40;
                if (b_base > 32u) fc_ok = 0;
            } else {
                const uint8_t *hp = p->hdr + (size_t)(blk << 4);
                mn = load_u64_le(hp);
                uint64_t w1 = load_u64_le(hp + 8u);
                if ((w1 >> 56) != 0ULL) fc_ok = 0;
                bit_off = w1 & ((1ULL << 48) - 1ULL);
                b_base = (unsigned)((w1 >> 48) & 0x7Fu);
                has_exc = (unsigned)((w1 >> 55) & 1ULL);
                if (b_base > 64u) fc_ok = 0;
            }
            if (bit_off != cur_bit || mn > max_allowed_val) fc_ok = 0;
            uint64_t max_delta_allowed = (mn <= max_allowed_val) ? (max_allowed_val - mn) : 0ULL;

            if (!has_exc) {
                uint64_t need_bits = (uint64_t)cnt * (uint64_t)b_base;
                if (cur_bit > bit_limit || need_bits > bit_limit - (size_t)cur_bit) fc_ok = 0;
                uint64_t max_possible_d = (b_base <= 64u) ? sscm_lowmask(b_base) : ~0ULL;
                if (fc_ok && max_possible_d > max_delta_allowed) {
                    for (unsigned j = 0u; j < cnt; j++) {
                        uint64_t dj = sscm_get_bits(p->bits, (size_t)(cur_bit + (uint64_t)j * b_base), b_base);
                        if (dj > max_delta_allowed) fc_ok = 0;
                    }
                }
                if (fc_ok) cur_bit += need_bits;
            } else {
                if (cur_bit > bit_limit || 70ULL > bit_limit - (size_t)cur_bit) fc_ok = 0;
                uint64_t emask = fc_ok ? sscm_get_bits(p->bits, (size_t)cur_bit, 64u) : 0ULL;
                if (cnt < 64u && (emask >> cnt) != 0ULL) fc_ok = 0;
                unsigned n_exc = (unsigned)popcount64(emask);
                if (n_exc == 0u) fc_ok = 0;
                unsigned b_exc = fc_ok ? ((unsigned)sscm_get_bits(p->bits, (size_t)(cur_bit + 64ULL), 6u) + 1u) : 1u;
                if (b_base >= b_exc || (mode == SSCM_PFOR_U24 && b_exc > 32u)) fc_ok = 0;
                uint64_t need_bits = 70ULL + (uint64_t)cnt * (uint64_t)b_base + (uint64_t)n_exc * (uint64_t)b_exc;
                if (fc_ok && need_bits > bit_limit - (size_t)cur_bit) fc_ok = 0;

                if (fc_ok) {
                    size_t bpos = (size_t)(cur_bit + 70ULL);
                    for (unsigned j = 0u; j < cnt; j++) {
                        uint64_t dj = b_base ? sscm_get_bits(p->bits, bpos + (size_t)j * b_base, b_base) : 0ULL;
                        if ((emask >> j) & 1ULL) {
                            if (dj != 0ULL) fc_ok = 0;
                        } else if (dj > max_delta_allowed) {
                            fc_ok = 0;
                        }
                    }
                    size_t epos = bpos + (size_t)cnt * (size_t)b_base;
                    uint64_t min_exc_d = 1ULL << b_base;
                    for (unsigned r = 0u; r < n_exc; r++) {
                        uint64_t de = sscm_get_bits(p->bits, epos + (size_t)r * b_exc, b_exc);
                        if (de < min_exc_d || de > max_delta_allowed) fc_ok = 0;
                    }
                    cur_bit += need_bits;
                }
            }
        }
        if (!fc_ok) return SSCM_ECORRUPT;
        size_t exp_bits_bytes = (((size_t)cur_bit + 63u) >> 6) * 8u;
        if (exp_bits_bytes != bits_len) return SSCM_ECORRUPT;
        unsigned rem = (unsigned)(bit_limit - (size_t)cur_bit);
        if (rem > 0u && sscm_get_bits(p->bits, (size_t)cur_bit, rem) != 0ULL) return SSCM_ECORRUPT;
#else
        uint64_t cur_bit = 0ULL;
        for (uint64_t blk = 0ULL; blk < n_blk; blk++) {
            uint64_t i0 = blk << 6;
            unsigned cnt = (unsigned)((n_st - i0 < 64ULL) ? (n_st - i0) : 64ULL);
            uint64_t mn, bit_off;
            unsigned b_base, has_exc;
            if (mode == SSCM_PFOR_U24) {
                uint64_t h = load_u64_le(p->hdr + (size_t)(blk << 3));
                bit_off = h & ((1ULL << 33) - 1ULL);
                b_base = (unsigned)((h >> 33) & 0x3Fu);
                has_exc = (unsigned)((h >> 39) & 1ULL);
                mn = h >> 40;
                if (b_base > 32u) return SSCM_ECORRUPT;
            } else {
                const uint8_t *hp = p->hdr + (size_t)(blk << 4);
                mn = load_u64_le(hp);
                uint64_t w1 = load_u64_le(hp + 8u);
                if ((w1 >> 56) != 0ULL) return SSCM_ECORRUPT;
                bit_off = w1 & ((1ULL << 48) - 1ULL);
                b_base = (unsigned)((w1 >> 48) & 0x7Fu);
                has_exc = (unsigned)((w1 >> 55) & 1ULL);
                if (b_base > 64u) return SSCM_ECORRUPT;
            }
            if (bit_off != cur_bit || mn > max_allowed_val) return SSCM_ECORRUPT;
            uint64_t max_delta_allowed = max_allowed_val - mn;

            if (!has_exc) {
                uint64_t need_bits = (uint64_t)cnt * (uint64_t)b_base;
                if (need_bits > bit_limit - (size_t)cur_bit) return SSCM_ECORRUPT;
                uint64_t max_possible_d = sscm_lowmask(b_base);
                if (max_possible_d > max_delta_allowed) {
                    for (unsigned j = 0u; j < cnt; j++) {
                        uint64_t dj = sscm_get_bits(p->bits, (size_t)(cur_bit + (uint64_t)j * b_base), b_base);
                        if (dj > max_delta_allowed) return SSCM_ECORRUPT;
                    }
                }
                cur_bit += need_bits;
            } else {
                if (70ULL > bit_limit - (size_t)cur_bit) return SSCM_ECORRUPT;
                uint64_t emask = sscm_get_bits(p->bits, (size_t)cur_bit, 64u);
                if (cnt < 64u && (emask >> cnt) != 0ULL) return SSCM_ECORRUPT;
                unsigned n_exc = (unsigned)popcount64(emask);
                if (n_exc == 0u) return SSCM_ECORRUPT;
                unsigned b_exc = (unsigned)sscm_get_bits(p->bits, (size_t)(cur_bit + 64ULL), 6u) + 1u;
                if (b_base >= b_exc || (mode == SSCM_PFOR_U24 && b_exc > 32u)) return SSCM_ECORRUPT;
                uint64_t need_bits = 70ULL + (uint64_t)cnt * (uint64_t)b_base + (uint64_t)n_exc * (uint64_t)b_exc;
                if (need_bits > bit_limit - (size_t)cur_bit) return SSCM_ECORRUPT;

                size_t bpos = (size_t)(cur_bit + 70ULL);
                for (unsigned j = 0u; j < cnt; j++) {
                    uint64_t dj = b_base ? sscm_get_bits(p->bits, bpos + (size_t)j * b_base, b_base) : 0ULL;
                    if ((emask >> j) & 1ULL) {
                        if (dj != 0ULL) return SSCM_ECORRUPT;
                    } else if (dj > max_delta_allowed) {
                        return SSCM_ECORRUPT;
                    }
                }
                size_t epos = bpos + (size_t)cnt * (size_t)b_base;
                uint64_t min_exc_d = 1ULL << b_base;
                for (unsigned r = 0u; r < n_exc; r++) {
                    uint64_t de = sscm_get_bits(p->bits, epos + (size_t)r * b_exc, b_exc);
                    if (de < min_exc_d || de > max_delta_allowed) return SSCM_ECORRUPT;
                }
                cur_bit += need_bits;
            }
        }
        size_t exp_bits_bytes = (((size_t)cur_bit + 63u) >> 6) * 8u;
        if (exp_bits_bytes != bits_len) return SSCM_ECORRUPT;
        unsigned rem = (unsigned)(bit_limit - (size_t)cur_bit);
        if (rem > 0u && sscm_get_bits(p->bits, (size_t)cur_bit, rem) != 0ULL) return SSCM_ECORRUPT;
#endif
    }

    return SSCM_OK;
}

/* ---------------------------------------------------------------- 3. Section 4: `sscm_sos_sec` (`src_of_stored[G]`) */

static inline int sscm_env_sos_raw(void) {
    const char *e = getenv("SSCM_AUX_SOS_MODE");
    if (!e || !e[0]) return 0;
    return (e[0] == 'r' || e[0] == 'R') &&
           (e[1] == 'a' || e[1] == 'A') &&
           (e[2] == 'w' || e[2] == 'W') && e[3] == '\0';
}

static inline int sscm_sos_encode_with_mode(
    const sscm_layout *L, uint8_t **out_buf, size_t *out_len, int mode_override
) {
    *out_buf = NULL;
    *out_len = 0u;
    if (mode_override < -1 || mode_override > 2) return SSCM_EINVAL;
    const int32_t G = L->n_cols;
    if (G < 0) return SSCM_EINVAL;
    if (G == 0) return SSCM_OK;
    if (!L->src_of_stored) return SSCM_EINVAL;

    for (int32_t g = 0; g < G; g++) {
        if (L->src_of_stored[g] < 0 || L->src_of_stored[g] >= G) return SSCM_EINVAL;
    }

    if (mode_override == SSCM_SOS_RAW_I32 || (mode_override < 0 && (G <= 64 || sscm_env_sos_raw()))) {
        size_t pay = ((size_t)G * 4u + 7u) & ~(size_t)7u;
        size_t sec_len = 16u + pay;
        uint8_t *sec = (uint8_t *)calloc(sec_len, 1u);
        if (!sec) return SSCM_ENOMEM;
        sec[0] = SSCM_SOS_RAW_I32;
        for (int32_t g = 0; g < G; g++) {
            store_u32_le(sec + 16u + (size_t)g * 4u, (uint32_t)L->src_of_stored[g]);
        }
        *out_buf = sec;
        *out_len = sec_len;
        return SSCM_OK;
    }

    const int S = L->grid_cols;
    const int32_t gnz = L->col_cuts[S];
    for (int s = 0; s < S; s++) {
        for (int32_t g = L->col_cuts[s] + 1; g < L->col_cuts[s + 1]; g++) {
            if (L->src_of_stored[g] <= L->src_of_stored[g - 1]) return SSCM_EINVAL;
        }
    }
    int dead_sorted = 1;
    for (int32_t g = gnz + 1; g < G; g++) {
        if (L->src_of_stored[g] <= L->src_of_stored[g - 1]) {
            dead_sorted = 0;
            break;
        }
    }

    uint8_t mode;
    if (mode_override == SSCM_SOS_SEF64) {
        if (!dead_sorted) return SSCM_EINVAL;
        mode = SSCM_SOS_SEF64;
    } else if (mode_override == SSCM_SOS_SEF64_DEAD_PACKED) {
        if (G <= gnz) return SSCM_EINVAL;
        mode = SSCM_SOS_SEF64_DEAD_PACKED;
    } else {
        mode = dead_sorted ? SSCM_SOS_SEF64 : SSCM_SOS_SEF64_DEAD_PACKED;
    }

    int use_dead_packed = (mode == SSCM_SOS_SEF64_DEAD_PACKED);
    int n_runs = use_dead_packed ? S : (S + (G > gnz ? 1 : 0));
    unsigned dead_bw = (use_dead_packed && G > 1) ? (unsigned)sscm_bw32((uint32_t)(G - 1)) : 0u;
    uint64_t roff[SSCM_MAX_GRID_COLS + 2] = {0};

    sscm_bw_t w = {NULL, 0u, 0u, 0};
    sscm_bw_reserve(&w, (size_t)G * 4u + 256u);
    if (w.err) return SSCM_ENOMEM;

    for (int r = 0; r < n_runs; r++) {
        roff[r] = (uint64_t)w.pos;
        int32_t rlo = (r < S) ? L->col_cuts[r] : gnz;
        int32_t rhi = (r < S) ? L->col_cuts[r + 1] : G;
        sscm_put_sef64(&w, (const uint32_t *)(L->src_of_stored + rlo), (uint32_t)(rhi - rlo), (uint32_t)G);
        if (w.err) {
            free(w.buf);
            return SSCM_ENOMEM;
        }
    }
    roff[n_runs] = (uint64_t)w.pos;

    if (use_dead_packed && dead_bw > 0u) {
        for (int32_t g = gnz; g < G; g++) {
            sscm_put_bits(&w, (uint64_t)(uint32_t)L->src_of_stored[g], dead_bw);
        }
        if (w.err) {
            free(w.buf);
            return SSCM_ENOMEM;
        }
    }

    uint64_t total_bits = (uint64_t)w.pos;
    size_t roff_end = 16u + 8u * (size_t)(n_runs + 1);
    size_t bits_bytes = (((size_t)total_bits + 63u) >> 6) * 8u;
    size_t raw_bits_bytes = ((size_t)total_bits + 7u) >> 3;
    size_t sec_len = roff_end + bits_bytes;

    uint8_t *sec = (uint8_t *)calloc(sec_len, 1u);
    if (!sec) {
        free(w.buf);
        return SSCM_ENOMEM;
    }
    sec[0] = mode;
    sec[1] = (uint8_t)n_runs;
    sec[2] = (uint8_t)dead_bw;
    store_u64_le(sec + 8u, total_bits);
    for (int r = 0; r <= n_runs; r++) {
        store_u64_le(sec + 16u + 8u * (size_t)r, roff[r]);
    }
    if (raw_bits_bytes > 0u) memcpy(sec + roff_end, w.buf, raw_bits_bytes);
    free(w.buf);
    *out_buf = sec;
    *out_len = sec_len;
    return SSCM_OK;
}

static inline int sscm_sos_encode(const sscm_layout *L, uint8_t **out_buf, size_t *out_len) {
    return sscm_sos_encode_with_mode(L, out_buf, out_len, -1);
}

static inline int sscm_sos_check_sef_cp(const uint8_t *buf, size_t pos, uint32_t k, uint32_t U, const uint32_t *seq) {
    if (k <= 64u || k >= U) return 1;
    uint32_t Z = U - k;
    int l = sscm_sef_l(k, U);
    uint32_t max_hq = (uint32_t)((uint64_t)Z >> l);
    if (max_hq == 0u) return 1;
    uint32_t ncp = (k - 1u) >> 6;
    unsigned pcw = (unsigned)sscm_bw32(max_hq);
    if (pcw == 0u) return 1;
    size_t cp_pos = pos + (size_t)k * (size_t)l;
#ifdef __CPROVER__
    int cp_ok = 1;
    for (uint32_t c = 0u; c < ncp; c++) {
        uint32_t idx = 64u * (c + 1u);
        uint32_t got = (uint32_t)sscm_get_bits(buf, cp_pos + (size_t)c * (size_t)pcw, pcw);
        if (got != ((seq[idx] - idx) >> l)) cp_ok = 0;
    }
    return cp_ok;
#else
    for (uint32_t c = 0u; c < ncp; c++) {
        uint32_t idx = 64u * (c + 1u);
        uint32_t got = (uint32_t)sscm_get_bits(buf, cp_pos + (size_t)c * (size_t)pcw, pcw);
        if (got != ((seq[idx] - idx) >> l)) return 0;
    }
    return 1;
#endif
}

static inline int sscm_sos_init(sscm_sos_sec *sos, const uint8_t *sec, size_t sec_len,
                                int32_t G, int S, const int32_t *col_cuts, int full_check) {
    *sos = (sscm_sos_sec){0};
    if (G < 0 || (sec_len & 7u) != 0u) return SSCM_ECORRUPT;
    if (G == 0) {
        return (sec_len == 0u) ? SSCM_OK : SSCM_ECORRUPT;
    }
    if (sec_len < 16u) return SSCM_ECORRUPT;

    uint8_t mode = sec[0];
    sos->base = sec;
    sos->n_cols = G;
    sos->mode = mode;

#ifdef __CPROVER__
    /* Straight-line boolean accumulation (100% semantically identical to `#else` below;
     * eliminates CBMC 6.11's 12.6M-node `goto_symex::\guard` DNF blowup across 12 unrolled loops). */
    if (mode == SSCM_SOS_RAW_I32) {
        int raw_ok = 1;
        for (int k = 1; k < 16; k++) {
            if (sec[k] != 0u) raw_ok = 0;
        }
        size_t exp_len = 16u + (((size_t)G * 4u + 7u) & ~(size_t)7u);
        if (!raw_ok || sec_len != exp_len) return SSCM_ECORRUPT;
        if ((G & 1) != 0 && load_u32_le(sec + 16u + (size_t)G * 4u) != 0u) return SSCM_ECORRUPT;
        const uint8_t *rp = sec + 16u;
        for (int32_t g = 0; g < G; g++) {
            if (load_u32_le(rp + (size_t)g * 4u) >= (uint32_t)G) raw_ok = 0;
        }
        if (!raw_ok) return SSCM_ECORRUPT;
    } else if (mode == SSCM_SOS_SEF64 || mode == SSCM_SOS_SEF64_DEAD_PACKED) {
        int32_t gnz = col_cuts[S];
        int exp_runs = (mode == SSCM_SOS_SEF64) ? (S + (G > gnz ? 1 : 0)) : S;
        unsigned exp_bw = 0u;
        if (mode == SSCM_SOS_SEF64_DEAD_PACKED) {
            if (G <= gnz) return SSCM_ECORRUPT;
            exp_bw = (G > 1) ? (unsigned)sscm_bw32((uint32_t)(G - 1)) : 0u;
        }
        if (sec[1] != (uint8_t)exp_runs || sec[2] != (uint8_t)exp_bw) return SSCM_ECORRUPT;
        int hdr_ok = 1;
        for (int k = 3; k < 8; k++) {
            if (sec[k] != 0u) hdr_ok = 0;
        }
        uint64_t total_bits = load_u64_le(sec + 8u);
        size_t roff_end = 16u + 8u * (size_t)(exp_runs + 1);
        if (!hdr_ok || sec_len < roff_end) return SSCM_ECORRUPT;
        size_t bits_len = sec_len - roff_end;
        if (total_bits > (uint64_t)bits_len * 8ULL) return SSCM_ECORRUPT;
        if ((((size_t)total_bits + 63u) >> 6) * 8u != bits_len) return SSCM_ECORRUPT;

        for (int r = 0; r <= exp_runs; r++) {
            sos->run_bit_off[r] = load_u64_le(sec + 16u + 8u * (size_t)r);
        }
        if (sos->run_bit_off[0] != 0ULL) hdr_ok = 0;
        for (int r = 0; r < exp_runs; r++) {
            int32_t rlo = (r < S) ? col_cuts[r] : gnz;
            int32_t rhi = (r < S) ? col_cuts[r + 1] : G;
            uint64_t exp_rbits = sscm_sef_bits((uint32_t)(rhi - rlo), (uint32_t)G);
            if (sos->run_bit_off[r + 1] < sos->run_bit_off[r] ||
                (sos->run_bit_off[r + 1] - sos->run_bit_off[r]) != exp_rbits) {
                hdr_ok = 0;
            }
        }
        uint64_t exp_total = sos->run_bit_off[exp_runs];
        if (mode == SSCM_SOS_SEF64_DEAD_PACKED) {
            exp_total += (uint64_t)(G - gnz) * (uint64_t)exp_bw;
        }
        if (!hdr_ok || exp_total != total_bits) return SSCM_ECORRUPT;

        sos->sef_base = sec + roff_end;
        sos->total_bits = total_bits;
        sos->n_runs = (uint8_t)exp_runs;
        sos->dead_bw = (uint8_t)exp_bw;
    } else {
        return SSCM_ECORRUPT;
    }

    if (full_check) {
        size_t nw = ((size_t)G + 63u) >> 6;
        uint64_t *seen = (uint64_t *)calloc(nw, sizeof(uint64_t));
        if (!seen) return SSCM_ENOMEM;
        int fc_ok = 1;

        if (mode == SSCM_SOS_RAW_I32) {
            const uint8_t *rp = sec + 16u;
            for (int32_t g = 0; g < G; g++) {
                int32_t sg = (int32_t)load_u32_le(rp + (size_t)g * 4u);
                if (sg < 0 || sg >= G) {
                    fc_ok = 0;
                } else {
                    uint64_t bit = 1ULL << (sg & 63);
                    if (seen[(uint32_t)sg >> 6] & bit) fc_ok = 0;
                    seen[(uint32_t)sg >> 6] |= bit;
                }
            }
            for (int s = 0; s < S; s++) {
                int32_t prev = -1;
                for (int32_t g = col_cuts[s]; g < col_cuts[s + 1]; g++) {
                    int32_t sg = (int32_t)load_u32_le(rp + (size_t)g * 4u);
                    if (sg <= prev) fc_ok = 0;
                    prev = sg;
                }
            }
        } else {
            size_t roff_end = 16u + 8u * (size_t)(sos->n_runs + 1u);
            size_t bits_len = sec_len - roff_end;
            unsigned rem = (unsigned)(bits_len * 8u - (size_t)sos->total_bits);
            if (rem > 0u && sscm_get_bits(sos->sef_base, (size_t)sos->total_bits, rem) != 0ULL) {
                fc_ok = 0;
            }

            int32_t gnz = col_cuts[S];
            int32_t max_rlen = 1;
            for (int r = 0; r < (int)sos->n_runs; r++) {
                int32_t rlo = (r < S) ? col_cuts[r] : gnz;
                int32_t rhi = (r < S) ? col_cuts[r + 1] : G;
                if (rhi - rlo > max_rlen) max_rlen = rhi - rlo;
            }
            uint32_t *rbuf = (uint32_t *)malloc((size_t)max_rlen * sizeof(uint32_t));
            if (!rbuf) {
                free(seen);
                return SSCM_ENOMEM;
            }
            for (int r = 0; r < (int)sos->n_runs; r++) {
                int32_t rlo = (r < S) ? col_cuts[r] : gnz;
                int32_t rhi = (r < S) ? col_cuts[r + 1] : G;
                uint32_t k = (uint32_t)(rhi - rlo);
                uint8_t corrupt = 0u;
                size_t end_p = sscm_sef64_decode(sos->sef_base, (size_t)sos->run_bit_off[r],
                                                 (size_t)sos->run_bit_off[r + 1], k, (uint32_t)G, rbuf, &corrupt);
                if (corrupt || end_p != (size_t)sos->run_bit_off[r + 1] ||
                    !sscm_sos_check_sef_cp(sos->sef_base, (size_t)sos->run_bit_off[r], k, (uint32_t)G, rbuf)) {
                    fc_ok = 0;
                }
                for (uint32_t j = 0u; j < k; j++) {
                    uint32_t sg = rbuf[j];
                    if (sg >= (uint32_t)G || (j > 0u && sg <= rbuf[j - 1u])) {
                        fc_ok = 0;
                    } else {
                        uint64_t bit = 1ULL << (sg & 63u);
                        if (seen[sg >> 6] & bit) fc_ok = 0;
                        seen[sg >> 6] |= bit;
                    }
                }
            }
            free(rbuf);

            if (mode == SSCM_SOS_SEF64_DEAD_PACKED) {
                size_t dpos = (size_t)sos->run_bit_off[S];
                unsigned bw = sos->dead_bw;
                for (int32_t g = gnz; g < G; g++) {
                    uint32_t sg = bw ? (uint32_t)sscm_get_bits(sos->sef_base, dpos, bw) : 0u;
                    dpos += bw;
                    if (sg >= (uint32_t)G) {
                        fc_ok = 0;
                    } else {
                        uint64_t bit = 1ULL << (sg & 63u);
                        if (seen[sg >> 6] & bit) fc_ok = 0;
                        seen[sg >> 6] |= bit;
                    }
                }
            }
        }
        free(seen);
        if (!fc_ok) return SSCM_ECORRUPT;
    }

    return SSCM_OK;
#else
    if (mode == SSCM_SOS_RAW_I32) {
        for (int k = 1; k < 16; k++) {
            if (sec[k] != 0u) return SSCM_ECORRUPT;
        }
        size_t exp_len = 16u + (((size_t)G * 4u + 7u) & ~(size_t)7u);
        if (sec_len != exp_len) return SSCM_ECORRUPT;
        if ((G & 1) != 0 && load_u32_le(sec + 16u + (size_t)G * 4u) != 0u) return SSCM_ECORRUPT;
        /* Always verify `0 <= src_of_stored[g] < G` before zero-copy aliasing `St->L.src_of_stored`! */
        const uint8_t *rp = sec + 16u;
        for (int32_t g = 0; g < G; g++) {
            if (load_u32_le(rp + (size_t)g * 4u) >= (uint32_t)G) return SSCM_ECORRUPT;
        }
    } else if (mode == SSCM_SOS_SEF64 || mode == SSCM_SOS_SEF64_DEAD_PACKED) {
        int32_t gnz = col_cuts[S];
        int exp_runs = (mode == SSCM_SOS_SEF64) ? (S + (G > gnz ? 1 : 0)) : S;
        unsigned exp_bw = 0u;
        if (mode == SSCM_SOS_SEF64_DEAD_PACKED) {
            if (G <= gnz) return SSCM_ECORRUPT;
            exp_bw = (G > 1) ? (unsigned)sscm_bw32((uint32_t)(G - 1)) : 0u;
        }
        if (sec[1] != (uint8_t)exp_runs || sec[2] != (uint8_t)exp_bw) return SSCM_ECORRUPT;
        for (int k = 3; k < 8; k++) {
            if (sec[k] != 0u) return SSCM_ECORRUPT;
        }
        uint64_t total_bits = load_u64_le(sec + 8u);
        size_t roff_end = 16u + 8u * (size_t)(exp_runs + 1);
        if (sec_len < roff_end) return SSCM_ECORRUPT;
        size_t bits_len = sec_len - roff_end;
        if (total_bits > (uint64_t)bits_len * 8ULL) return SSCM_ECORRUPT;
        if ((((size_t)total_bits + 63u) >> 6) * 8u != bits_len) return SSCM_ECORRUPT;

        for (int r = 0; r <= exp_runs; r++) {
            sos->run_bit_off[r] = load_u64_le(sec + 16u + 8u * (size_t)r);
        }
        if (sos->run_bit_off[0] != 0ULL) return SSCM_ECORRUPT;
        for (int r = 0; r < exp_runs; r++) {
            int32_t rlo = (r < S) ? col_cuts[r] : gnz;
            int32_t rhi = (r < S) ? col_cuts[r + 1] : G;
            uint64_t exp_rbits = sscm_sef_bits((uint32_t)(rhi - rlo), (uint32_t)G);
            if (sos->run_bit_off[r + 1] < sos->run_bit_off[r] ||
                (sos->run_bit_off[r + 1] - sos->run_bit_off[r]) != exp_rbits) {
                return SSCM_ECORRUPT;
            }
        }
        uint64_t exp_total = sos->run_bit_off[exp_runs];
        if (mode == SSCM_SOS_SEF64_DEAD_PACKED) {
            exp_total += (uint64_t)(G - gnz) * (uint64_t)exp_bw;
        }
        if (exp_total != total_bits) return SSCM_ECORRUPT;

        sos->sef_base = sec + roff_end;
        sos->total_bits = total_bits;
        sos->n_runs = (uint8_t)exp_runs;
        sos->dead_bw = (uint8_t)exp_bw;
    } else {
        return SSCM_ECORRUPT;
    }

    if (full_check) {
        size_t nw = ((size_t)G + 63u) >> 6;
        uint64_t *seen = (uint64_t *)calloc(nw, sizeof(uint64_t));
        if (!seen) return SSCM_ENOMEM;

        if (mode == SSCM_SOS_RAW_I32) {
            const uint8_t *rp = sec + 16u;
            for (int32_t g = 0; g < G; g++) {
                int32_t sg = (int32_t)load_u32_le(rp + (size_t)g * 4u);
                if (sg < 0 || sg >= G) { free(seen); return SSCM_ECORRUPT; }
                uint64_t bit = 1ULL << (sg & 63);
                if (seen[(uint32_t)sg >> 6] & bit) { free(seen); return SSCM_ECORRUPT; }
                seen[(uint32_t)sg >> 6] |= bit;
            }
            for (int s = 0; s < S; s++) {
                int32_t prev = -1;
                for (int32_t g = col_cuts[s]; g < col_cuts[s + 1]; g++) {
                    int32_t sg = (int32_t)load_u32_le(rp + (size_t)g * 4u);
                    if (sg <= prev) { free(seen); return SSCM_ECORRUPT; }
                    prev = sg;
                }
            }
        } else {
            size_t roff_end = 16u + 8u * (size_t)(sos->n_runs + 1u);
            size_t bits_len = sec_len - roff_end;
            unsigned rem = (unsigned)(bits_len * 8u - (size_t)sos->total_bits);
            if (rem > 0u && sscm_get_bits(sos->sef_base, (size_t)sos->total_bits, rem) != 0ULL) {
                free(seen);
                return SSCM_ECORRUPT;
            }

            int32_t gnz = col_cuts[S];
            int32_t max_rlen = 1;
            for (int r = 0; r < (int)sos->n_runs; r++) {
                int32_t rlo = (r < S) ? col_cuts[r] : gnz;
                int32_t rhi = (r < S) ? col_cuts[r + 1] : G;
                if (rhi - rlo > max_rlen) max_rlen = rhi - rlo;
            }
            uint32_t *rbuf = (uint32_t *)malloc((size_t)max_rlen * sizeof(uint32_t));
            if (!rbuf) {
                free(seen);
                return SSCM_ENOMEM;
            }
            for (int r = 0; r < (int)sos->n_runs; r++) {
                int32_t rlo = (r < S) ? col_cuts[r] : gnz;
                int32_t rhi = (r < S) ? col_cuts[r + 1] : G;
                uint32_t k = (uint32_t)(rhi - rlo);
                uint8_t corrupt = 0u;
                size_t end_p = sscm_sef64_decode(sos->sef_base, (size_t)sos->run_bit_off[r],
                                                 (size_t)sos->run_bit_off[r + 1], k, (uint32_t)G, rbuf, &corrupt);
                if (corrupt || end_p != (size_t)sos->run_bit_off[r + 1] ||
                    !sscm_sos_check_sef_cp(sos->sef_base, (size_t)sos->run_bit_off[r], k, (uint32_t)G, rbuf)) {
                    free(rbuf);
                    free(seen);
                    return SSCM_ECORRUPT;
                }
                for (uint32_t j = 0u; j < k; j++) {
                    uint32_t sg = rbuf[j];
                    if (sg >= (uint32_t)G || (j > 0u && sg <= rbuf[j - 1u])) {
                        free(rbuf);
                        free(seen);
                        return SSCM_ECORRUPT;
                    }
                    uint64_t bit = 1ULL << (sg & 63u);
                    if (seen[sg >> 6] & bit) {
                        free(rbuf);
                        free(seen);
                        return SSCM_ECORRUPT;
                    }
                    seen[sg >> 6] |= bit;
                }
            }
            free(rbuf);

            if (mode == SSCM_SOS_SEF64_DEAD_PACKED) {
                size_t dpos = (size_t)sos->run_bit_off[S];
                unsigned bw = sos->dead_bw;
                for (int32_t g = gnz; g < G; g++) {
                    uint32_t sg = bw ? (uint32_t)sscm_get_bits(sos->sef_base, dpos, bw) : 0u;
                    dpos += bw;
                    if (sg >= (uint32_t)G) { free(seen); return SSCM_ECORRUPT; }
                    uint64_t bit = 1ULL << (sg & 63u);
                    if (seen[sg >> 6] & bit) { free(seen); return SSCM_ECORRUPT; }
                    seen[sg >> 6] |= bit;
                }
            }
        }
        free(seen);
    }

    return SSCM_OK;
#endif
}

static inline void sscm_sos_decode_tile(const sscm_store *St, int s, int32_t *out) {
    int32_t rlo = St->L.col_cuts[s];
    int32_t rhi = St->L.col_cuts[s + 1];
    uint32_t k = (uint32_t)(rhi - rlo);
    if (k == 0u) return;
    if (St->L.src_of_stored) {
        memcpy(out, St->L.src_of_stored + rlo, (size_t)k * sizeof(int32_t));
        return;
    }
    uint32_t U = (uint32_t)St->L.n_cols;
    if (St->sos_sec.mode == SSCM_SOS_RAW_I32) {
        const uint8_t *rp = St->sos_sec.base + 16u + (size_t)rlo * 4u;
        for (uint32_t j = 0u; j < k; j++) {
            uint32_t v = load_u32_le(rp + (size_t)j * 4u);
            out[j] = (v < U) ? (int32_t)v : 0;
        }
        return;
    }
    uint8_t corrupt = 0u;
    (void)sscm_sef64_decode(St->sos_sec.sef_base, (size_t)St->sos_sec.run_bit_off[s],
                            (size_t)St->sos_sec.run_bit_off[s + 1], k, U, (uint32_t *)out, &corrupt);
    if (SSCM_UNLIKELY(corrupt)) memset(out, 0, (size_t)k * sizeof(int32_t));
}

typedef struct {
    const sscm_store *St;
    int32_t n_cols;
    int32_t *out;
} sscm_sos_par_ctx;

static void sscm_sos_decode_run_item(void *vctx, int64_t r64, sscm_scratch *sc) {
    (void)sc;
    const sscm_sos_par_ctx *ctx = (const sscm_sos_par_ctx *)vctx;
    const sscm_store *St = ctx->St;
    int r = (int)r64;
    const int S = St->L.grid_cols;
    int32_t gnz = St->L.col_cuts[S];
    int32_t rlo = (r < S) ? St->L.col_cuts[r] : gnz;
    int32_t rhi = (r < S) ? St->L.col_cuts[r + 1] : St->L.n_cols;
    if (rlo >= ctx->n_cols) return;
    uint32_t U = (uint32_t)St->L.n_cols;
    if (rhi <= ctx->n_cols) {
        uint32_t k = (uint32_t)(rhi - rlo);
        uint8_t corrupt = 0u;
        (void)sscm_sef64_decode(St->sos_sec.sef_base, (size_t)St->sos_sec.run_bit_off[r],
                                (size_t)St->sos_sec.run_bit_off[r + 1], k,
                                U, (uint32_t *)(ctx->out + rlo), &corrupt);
        if (SSCM_UNLIKELY(corrupt)) memset(ctx->out + rlo, 0, (size_t)k * sizeof(int32_t));
    } else {
        int32_t want = ctx->n_cols - rlo;
        uint32_t k = (uint32_t)(rhi - rlo);
        if (k >= U) {
            sscm_emit_iota_u32((uint32_t *)(ctx->out + rlo), 0u, (uint32_t)want);
            return;
        }
        memset(ctx->out + rlo, 0, (size_t)want * sizeof(int32_t));
        uint32_t Z = U - k;
        int l = sscm_sef_l(k, U);
        uint32_t max_hq = (uint32_t)((uint64_t)Z >> l);
        uint32_t ncp = (k - 1u) >> 6;
        unsigned pcw = (k > 64u) ? (unsigned)sscm_bw32(max_hq) : 0u;
        size_t pos = (size_t)St->sos_sec.run_bit_off[r];
        size_t cp_pos = pos + (size_t)k * (size_t)l;
        uint32_t sub[64];
        for (int32_t off = 0; off < want; off += 64) {
            uint32_t scnt = 0u;
            sscm_sef64_subchunk(St->sos_sec.sef_base, pos, cp_pos, k, Z, l, max_hq, ncp, pcw,
                                (uint32_t)(off >> 6), sub, &scnt);
            int32_t take = (want - off < (int32_t)scnt) ? (want - off) : (int32_t)scnt;
            for (int32_t j = 0; j < take; j++) {
                uint32_t v = sub[j];
                ctx->out[rlo + off + j] = (v < U) ? (int32_t)v : 0;
            }
        }
    }
}

static inline void sscm_sos_decode_range(const sscm_store *St, int32_t n_cols, int nthreads, int32_t *out) {
    if (n_cols <= 0) return;
    const int32_t G = St->L.n_cols;
    if (n_cols > G) n_cols = G;
    if (St->L.src_of_stored) {
        memcpy(out, St->L.src_of_stored, (size_t)n_cols * sizeof(int32_t));
        return;
    }
    if (St->sos_sec.mode == SSCM_SOS_RAW_I32) {
        const uint8_t *rp = St->sos_sec.base + 16u;
        for (int32_t g = 0; g < n_cols; g++) {
            uint32_t v = load_u32_le(rp + (size_t)g * 4u);
            out[g] = (v < (uint32_t)G) ? (int32_t)v : 0;
        }
        return;
    }

    int n_runs = (int)St->sos_sec.n_runs;
    const int S = St->L.grid_cols;
    int32_t gnz = St->L.col_cuts[S];
    sscm_sos_par_ctx ctx = {St, n_cols, out};

    if (n_cols >= 131072 && nthreads > 1 && n_runs > 1) {
        int nt = (nthreads < n_runs) ? nthreads : n_runs;
        if (nt > SSCM_MAXT) nt = SSCM_MAXT;
        (void)sscm_parallel_for(n_runs, nt, sscm_sos_decode_run_item, &ctx, NULL);
    } else {
        for (int r = 0; r < n_runs; r++) {
            sscm_sos_decode_run_item(&ctx, r, NULL);
        }
    }

    if (St->sos_sec.mode == SSCM_SOS_SEF64_DEAD_PACKED && n_cols > gnz) {
        size_t dpos = (size_t)St->sos_sec.run_bit_off[S];
        unsigned bw = St->sos_sec.dead_bw;
        for (int32_t g = gnz; g < n_cols; g++) {
            uint32_t v = bw ? (uint32_t)sscm_get_bits(St->sos_sec.sef_base, dpos, bw) : 0u;
            dpos += bw;
            out[g] = (v < (uint32_t)G) ? (int32_t)v : 0;
        }
    }
}

/* Zero-heap chunked iterator over `src_of_stored[0 .. limit)` (`limit <= G`).
   Yields pointers directly into `St->L.src_of_stored` when available, or decodes up to 4096 columns
   at a time into `it->buf` on the stack (full SIMD `sscm_sef64_decode` whenever a tile has `<= 4096` cols). */
#ifndef SSCM_SOS_ITER_CAP
#ifdef __CPROVER__
#define SSCM_SOS_ITER_CAP 16
#else
#define SSCM_SOS_ITER_CAP 4096
#endif
#endif

typedef struct {
    int32_t buf[SSCM_SOS_ITER_CAP];
    const sscm_store *St;
    int32_t pos;
    int32_t limit;
    int run_idx;
    int32_t *heap_buf;
    int32_t heap_cap;
} sscm_sos_iter;

static inline void sscm_sos_iter_init(sscm_sos_iter *it, const sscm_store *St, int32_t limit) {
    it->St = St;
    it->pos = 0;
    it->limit = (limit > St->L.n_cols) ? St->L.n_cols : limit;
    it->run_idx = 0;
    it->heap_buf = NULL;
    it->heap_cap = 0;
}

static inline void sscm_sos_iter_free(sscm_sos_iter *it) {
    free(it->heap_buf);
    it->heap_buf = NULL;
    it->heap_cap = 0;
}

static inline int sscm_sos_iter_next(sscm_sos_iter *it, const int32_t **out_ptr, int32_t *out_sid0, int32_t *out_cnt) {
    const sscm_store *St = it->St;
    if (it->pos >= it->limit) {
        sscm_sos_iter_free(it);
        return 0;
    }

    if (St->L.src_of_stored) {
        *out_ptr = St->L.src_of_stored + it->pos;
        *out_sid0 = it->pos;
        *out_cnt = it->limit - it->pos;
        it->pos = it->limit;
        return 1;
    }

    const int32_t G = St->L.n_cols;
    if (St->sos_sec.mode == SSCM_SOS_RAW_I32) {
        int32_t cnt = (it->limit - it->pos < SSCM_SOS_ITER_CAP) ? (it->limit - it->pos) : SSCM_SOS_ITER_CAP;
        const uint8_t *rp = St->sos_sec.base + 16u + (size_t)it->pos * 4u;
        for (int32_t i = 0; i < cnt; i++) {
            uint32_t v = load_u32_le(rp + (size_t)i * 4u);
            it->buf[i] = (v < (uint32_t)G) ? (int32_t)v : 0;
        }
        *out_ptr = it->buf;
        *out_sid0 = it->pos;
        *out_cnt = cnt;
        it->pos += cnt;
        return 1;
    }

    const int S = St->L.grid_cols;
    const int32_t gnz = St->L.col_cuts[S];
    const int n_runs = (int)St->sos_sec.n_runs;

    while (it->run_idx < n_runs) {
        int r = it->run_idx;
        int32_t rlo = (r < S) ? St->L.col_cuts[r] : gnz;
        int32_t rhi = (r < S) ? St->L.col_cuts[r + 1] : G;
        if (it->pos >= rhi) {
            it->run_idx++;
            continue;
        }
        int32_t k_run = rhi - rlo;
        int32_t end_in_run = (rhi < it->limit) ? rhi : it->limit;
        if (it->pos == rlo && end_in_run == rhi) {
            int32_t *dst = it->buf;
            if (k_run > SSCM_SOS_ITER_CAP) {
                if (k_run > it->heap_cap) {
                    int32_t *nb = (int32_t *)realloc(it->heap_buf, (size_t)k_run * sizeof(int32_t));
                    if (nb) {
                        it->heap_buf = nb;
                        it->heap_cap = k_run;
                        dst = nb;
                    } else {
                        dst = NULL;
                    }
                } else {
                    dst = it->heap_buf;
                }
            }
            if (SSCM_LIKELY(dst != NULL)) {
                uint8_t corrupt = 0u;
#ifdef __CPROVER__
                uint32_t ubuf[SSCM_SOS_ITER_CAP] = {0};
                (void)sscm_sef64_decode(St->sos_sec.sef_base, (size_t)St->sos_sec.run_bit_off[r],
                                        (size_t)St->sos_sec.run_bit_off[r + 1], (uint32_t)k_run,
                                        (uint32_t)G, ubuf, &corrupt);
                for (int32_t j = 0; j < k_run; j++) dst[j] = corrupt ? 0 : (int32_t)ubuf[j];
#else
                (void)sscm_sef64_decode(St->sos_sec.sef_base, (size_t)St->sos_sec.run_bit_off[r],
                                        (size_t)St->sos_sec.run_bit_off[r + 1], (uint32_t)k_run,
                                        (uint32_t)G, (uint32_t *)dst, &corrupt);
                if (SSCM_UNLIKELY(corrupt)) memset(dst, 0, (size_t)k_run * sizeof(int32_t));
#endif
                *out_ptr = dst;
                *out_sid0 = rlo;
                *out_cnt = k_run;
                it->pos = rhi;
                it->run_idx++;
                return 1;
            }
        }
        int32_t rem = end_in_run - it->pos;
        int32_t cnt = (rem < SSCM_SOS_ITER_CAP) ? rem : SSCM_SOS_ITER_CAP;
        uint32_t k = (uint32_t)k_run;
        uint32_t U = (uint32_t)G;
        uint32_t rel0 = (uint32_t)(it->pos - rlo);
        if (k >= U) {
            sscm_emit_iota_u32((uint32_t *)it->buf, rel0, (uint32_t)cnt);
        } else {
            uint32_t Z = U - k;
            int l = sscm_sef_l(k, U);
            uint32_t max_hq = (uint32_t)((uint64_t)Z >> l);
            uint32_t ncp = (k - 1u) >> 6;
            unsigned pcw = (k > 64u) ? (unsigned)sscm_bw32(max_hq) : 0u;
            size_t pos = (size_t)St->sos_sec.run_bit_off[r];
            size_t cp_pos = pos + (size_t)k * (size_t)l;
            uint32_t sub[64];
            int32_t filled = 0;
            while (filled < cnt) {
                uint32_t cur_rel = rel0 + (uint32_t)filled;
                uint32_t b = cur_rel >> 6;
                uint32_t off_in_b = cur_rel & 63u;
                uint32_t scnt = 0u;
                sscm_sef64_subchunk(St->sos_sec.sef_base, pos, cp_pos, k, Z, l, max_hq, ncp, pcw, b, sub, &scnt);
                uint32_t avail = (scnt > off_in_b) ? (scnt - off_in_b) : 0u;
                int32_t take = (cnt - filled < (int32_t)avail) ? (cnt - filled) : (int32_t)avail;
                if (take <= 0) break;
                for (int32_t j = 0; j < take; j++) {
                    uint32_t v = sub[off_in_b + (uint32_t)j];
                    it->buf[filled + j] = (v < U) ? (int32_t)v : 0;
                }
                filled += take;
            }
            if (SSCM_UNLIKELY(filled < cnt)) memset(it->buf + filled, 0, (size_t)(cnt - filled) * sizeof(int32_t));
        }
        *out_ptr = it->buf;
        *out_sid0 = it->pos;
        *out_cnt = cnt;
        it->pos += cnt;
        if (it->pos >= rhi) it->run_idx++;
        return 1;
    }

    /* Dead-packed tail (`mode == SSCM_SOS_SEF64_DEAD_PACKED`, `it->pos >= gnz`) */
    int32_t cnt = (it->limit - it->pos < SSCM_SOS_ITER_CAP) ? (it->limit - it->pos) : SSCM_SOS_ITER_CAP;
    unsigned bw = St->sos_sec.dead_bw;
    size_t dpos = (size_t)(St->sos_sec.run_bit_off[S] + (uint64_t)(uint32_t)(it->pos - gnz) * bw);
    for (int32_t i = 0; i < cnt; i++) {
        uint32_t v = bw ? (uint32_t)sscm_get_bits(St->sos_sec.sef_base, dpos, bw) : 0u;
        dpos += bw;
        it->buf[i] = (v < (uint32_t)G) ? (int32_t)v : 0;
    }
    *out_ptr = it->buf;
    *out_sid0 = it->pos;
    *out_cnt = cnt;
    it->pos += cnt;
    return 1;
}

static inline int sscm_store_with_sos(const sscm_store *St, int need, int32_t n_cols, int nthreads,
                                      sscm_store *St_out, int32_t **owned_sos) {
    *St_out = *St;
    *owned_sos = NULL;
    if (!need || St->L.src_of_stored != NULL || n_cols <= 0) return SSCM_OK;
    int32_t *tmp = (int32_t *)malloc(sizeof(int32_t) * (size_t)n_cols);
    if (!tmp) return SSCM_ENOMEM;
    sscm_sos_decode_range(St, n_cols, nthreads, tmp);
    St_out->L.src_of_stored = tmp;
    *owned_sos = tmp;
    return SSCM_OK;
}

static inline void sscm_sort_u64_by_hi32_insertion(uint64_t *a, size_t n) {
    for (size_t i = 1u; i < n; i++) {
        uint64_t v = a[i];
        uint32_t vk = (uint32_t)(v >> 32);
        size_t j = i;
        while (j > 0u && (uint32_t)(a[j - 1u] >> 32) > vk) {
            a[j] = a[j - 1u];
            j--;
        }
        a[j] = v;
    }
}

#ifndef SSCM_RADIX_BITS
#define SSCM_RADIX_BITS 8u
#endif
#ifndef SSCM_RADIX_PASSES32
#define SSCM_RADIX_PASSES32 ((32u + SSCM_RADIX_BITS - 1u) / SSCM_RADIX_BITS)
#endif

static inline void sscm_sort_u64_by_hi32_radix(uint64_t *a, uint64_t *tmp, size_t n) {
    if (n <= 1u) return;
    uint64_t *src = a;
    uint64_t *dst = tmp;
    const unsigned r_bkts = 1u << SSCM_RADIX_BITS;
    const unsigned r_mask = r_bkts - 1u;
    const unsigned n_passes = SSCM_RADIX_PASSES32;
    for (unsigned pass = 0u; pass < n_passes; pass++) {
        unsigned sh = 32u + pass * SSCM_RADIX_BITS;
        size_t cnt[1u << SSCM_RADIX_BITS] = {0};
        for (size_t i = 0u; i < n; i++) cnt[(src[i] >> sh) & r_mask]++;
        size_t off = 0u;
        for (unsigned b = 0u; b < r_bkts; b++) {
            size_t c = cnt[b];
            cnt[b] = off;
            off += c;
        }
        for (size_t i = 0u; i < n; i++) {
            uint64_t v = src[i];
            dst[cnt[(v >> sh) & r_mask]++] = v;
        }
        uint64_t *sw = src;
        src = dst;
        dst = sw;
    }
    if (src != a) memcpy(a, src, sizeof(uint64_t) * n);
}

static inline void sscm_sort_u64_asc(uint64_t *a, uint64_t *tmp, size_t n) {
    if (n <= 1u) return;
#ifdef __CPROVER__
    __CPROVER_assert(n <= 64u, "cbmc sscm_sort_u64_asc n <= 64 (radix proved == insertion in Suite 2)");
    sscm_sort_u64_by_hi32_insertion(a, n);
    (void)tmp;
    return;
#endif
    if (n <= 64u) {
        sscm_sort_u64_by_hi32_insertion(a, n);
        return;
    }
    sscm_sort_u64_by_hi32_radix(a, tmp, n);
}

/* Invert column subset `cin[0..G_out)` (`0 <= cin[co] < G`) into `col_of_stored[0..G)` (and optional
   `col_dup_ptr` / `col_dup_out` when duplicate columns exist) with ZERO persistent `stored_of_src[G]`:
   - Narrow subset (`mode_override == 0`, or `mode_override == -1` with `G_out * (S + 1) * 128 <= G` and sorted runs):
     checkpointed sub-chunk `SEF-64` search (~25 us on 1.59M cols!)
   - Wide subset (`mode_override == 1`, or `mode_override == -1` with wide/`DEAD_PACKED`):
     transient `sos[G]` + `sts[G]` freed immediately. */
static inline int sscm_sos_invert_subset_with_mode(
    const sscm_store *St, const int64_t *cin, int64_t G_out,
    int32_t *col_of_stored, int *out_has_dup,
    int64_t **out_dup_ptr, int32_t **out_dup_out,
    int mode_override
) {
    if (mode_override < -1 || mode_override > 1) return SSCM_EINVAL;
    const int32_t G = St->L.n_cols;
    *out_has_dup = 0;
    *out_dup_ptr = NULL;
    *out_dup_out = NULL;
    if (G > 0) memset(col_of_stored, 0xFF, (size_t)G * sizeof(int32_t));
    if (G <= 0 || G_out <= 0) return SSCM_OK;

    int use_narrow = (mode_override == 0) ||
                     (mode_override < 0 &&
                      (uint64_t)G_out * (uint64_t)(St->L.grid_cols + 1) * 128ULL <= (uint64_t)G &&
                      St->sos_sec.mode != SSCM_SOS_SEF64_DEAD_PACKED);

    if (use_narrow) {
        size_t m = (size_t)G_out;
        uint64_t *q = (uint64_t *)malloc(m * sizeof(uint64_t));
        uint64_t *q_tmp = (m > 64u) ? (uint64_t *)malloc(m * sizeof(uint64_t)) : NULL;
        uint32_t *u_src = (uint32_t *)malloc(m * sizeof(uint32_t));
        size_t *u_first = (size_t *)malloc((m + 1u) * sizeof(size_t));
        int32_t *u_sid = (int32_t *)malloc(m * sizeof(int32_t));
        if (!q || (m > 64u && !q_tmp) || !u_src || !u_first || !u_sid) {
            free(q); free(q_tmp); free(u_src); free(u_first); free(u_sid);
            return SSCM_ENOMEM;
        }
        for (size_t co = 0u; co < m; co++) {
            q[co] = ((uint64_t)(uint32_t)cin[co] << 32) | (uint64_t)(uint32_t)co;
        }
        sscm_sort_u64_asc(q, q_tmp, m);
        free(q_tmp);

        size_t n_u = 0u;
        for (size_t i = 0u; i < m; ) {
            uint32_t sc = (uint32_t)(q[i] >> 32);
            u_src[n_u] = sc;
            u_first[n_u] = i;
            u_sid[n_u] = -1;
            n_u++;
            i++;
            while (i < m && (uint32_t)(q[i] >> 32) == sc) i++;
        }
        u_first[n_u] = m;

        const int S = St->L.grid_cols;
        const int32_t gnz = St->L.col_cuts[S];
        const int has_raw = (St->L.src_of_stored != NULL || St->sos_sec.mode == SSCM_SOS_RAW_I32);
        const uint8_t *raw_base = (St->L.src_of_stored != NULL)
                                      ? (const uint8_t *)St->L.src_of_stored
                                      : (St->sos_sec.base + 16u);
        int n_runs = has_raw ? (S + (G > gnz ? 1 : 0)) : (int)St->sos_sec.n_runs;

        for (int r = 0; r < n_runs; r++) {
            int32_t rlo = (r < S) ? St->L.col_cuts[r] : gnz;
            int32_t rhi = (r < S) ? St->L.col_cuts[r + 1] : G;
            uint32_t k = (uint32_t)(rhi - rlo);
            if (k == 0u) continue;

            if (has_raw && r < S) {
                uint32_t v_first = load_u32_le(raw_base + (size_t)rlo * 4u);
                uint32_t v_last = load_u32_le(raw_base + (size_t)(rhi - 1) * 4u);
                if (u_src[n_u - 1u] < v_first || u_src[0] > v_last) continue;
                uint32_t lo = 0u;
                for (size_t ui = 0u; ui < n_u; ui++) {
                    if (u_sid[ui] >= 0) continue;
                    uint32_t target = u_src[ui];
                    if (target < v_first) continue;
                    if (target > v_last) break;
                    uint32_t hi = k;
                    while (lo < hi) {
                        uint32_t md = (lo + hi) >> 1;
                        if (load_u32_le(raw_base + (size_t)(rlo + (int32_t)md) * 4u) < target) lo = md + 1u;
                        else hi = md;
                    }
                    if (lo < k && load_u32_le(raw_base + (size_t)(rlo + (int32_t)lo) * 4u) == target) {
                        u_sid[ui] = rlo + (int32_t)lo;
                    }
                }
            } else if (has_raw) {
                /* Dead tail `[gnz..G)` in RAW_I32 may or may not be sorted: check sorted first, else linear scan */
                int d_sorted = 1;
                for (int32_t g = rlo + 1; g < rhi; g++) {
                    if ((int32_t)load_u32_le(raw_base + (size_t)g * 4u) <=
                        (int32_t)load_u32_le(raw_base + (size_t)(g - 1) * 4u)) {
                        d_sorted = 0;
                        break;
                    }
                }
                if (d_sorted) {
                    uint32_t lo = 0u;
                    for (size_t ui = 0u; ui < n_u; ui++) {
                        if (u_sid[ui] >= 0) continue;
                        uint32_t target = u_src[ui];
                        uint32_t hi = k;
                        while (lo < hi) {
                            uint32_t md = (lo + hi) >> 1;
                            if (load_u32_le(raw_base + (size_t)(rlo + (int32_t)md) * 4u) < target) lo = md + 1u;
                            else hi = md;
                        }
                        if (lo < k && load_u32_le(raw_base + (size_t)(rlo + (int32_t)lo) * 4u) == target) {
                            u_sid[ui] = rlo + (int32_t)lo;
                        }
                    }
                } else {
                    for (int32_t g = rlo; g < rhi; g++) {
                        uint32_t v = load_u32_le(raw_base + (size_t)g * 4u);
                        size_t lo = 0u, hi = n_u;
                        while (lo < hi) {
                            size_t md = (lo + hi) >> 1;
                            if (u_src[md] < v) lo = md + 1u;
                            else hi = md;
                        }
                        if (lo < n_u && u_src[lo] == v) u_sid[lo] = g;
                    }
                }
            } else if (k >= (uint32_t)G) {
                for (size_t ui = 0u; ui < n_u; ui++) {
                    if (u_src[ui] < (uint32_t)G) u_sid[ui] = (int32_t)u_src[ui];
                }
                break;
            } else {
                uint32_t U = (uint32_t)G;
                uint32_t Z = U - k;
                int l = sscm_sef_l(k, U);
                uint32_t max_hq = (uint32_t)((uint64_t)Z >> l);
                uint32_t ncp = (k - 1u) >> 6;
                unsigned pcw = (k > 64u) ? (unsigned)sscm_bw32(max_hq) : 0u;
                size_t pos = (size_t)St->sos_sec.run_bit_off[r];
                size_t cp_pos = pos + (size_t)k * (size_t)l;
                uint32_t b_lo = 0u;
                uint32_t cached_b = ~0u;
                uint32_t sub[64];
                uint32_t sub_cnt = 0u;

                for (size_t ui = 0u; ui < n_u; ui++) {
                    if (u_sid[ui] >= 0) continue;
                    uint32_t target = u_src[ui];
                    uint32_t b = (ncp > 0u)
                                     ? sscm_sef_locate_chunk(St->sos_sec.sef_base, pos, cp_pos, l, pcw, ncp, Z, b_lo, target)
                                     : 0u;
                    b_lo = b;
                    if (b != cached_b) {
                        sscm_sef64_subchunk(St->sos_sec.sef_base, pos, cp_pos, k, Z, l, max_hq, ncp, pcw,
                                            b, sub, &sub_cnt);
                        cached_b = b;
                    }
                    if (sub_cnt == 0u || target < sub[0]) continue;
                    if (target > sub[sub_cnt - 1u]) {
                        if (b == ncp) break;
                        continue;
                    }
                    uint32_t lo = 0u, hi = sub_cnt;
                    while (lo < hi) {
                        uint32_t md = (lo + hi) >> 1;
                        if (sub[md] < target) lo = md + 1u;
                        else hi = md;
                    }
                    if (lo < sub_cnt && sub[lo] == target) {
                        u_sid[ui] = rlo + (int32_t)(64u * b + lo);
                    }
                }
            }
        }

        if (!has_raw && St->sos_sec.mode == SSCM_SOS_SEF64_DEAD_PACKED && G > gnz) {
            size_t dpos = (size_t)St->sos_sec.run_bit_off[S];
            unsigned bw = St->sos_sec.dead_bw;
            for (int32_t g = gnz; g < G; g++) {
                uint32_t v = bw ? (uint32_t)sscm_get_bits(St->sos_sec.sef_base, dpos, bw) : 0u;
                dpos += bw;
                size_t lo = 0u, hi = n_u;
                while (lo < hi) {
                    size_t md = (lo + hi) >> 1;
                    if (u_src[md] < v) lo = md + 1u;
                    else hi = md;
                }
                if (lo < n_u && u_src[lo] == v) u_sid[lo] = g;
            }
        }

        int has_dup = 0;
        for (size_t ui = 0u; ui < n_u; ui++) {
            int32_t sid = u_sid[ui];
            if (sid < 0 || sid >= G) continue;
            for (size_t k = u_first[ui]; k < u_first[ui + 1u]; k++) {
                int32_t co = (int32_t)(uint32_t)q[k];
                if (col_of_stored[sid] != -1) has_dup = 1;
                col_of_stored[sid] = co;
            }
        }

        if (has_dup) {
            int32_t *sid_of_co = (int32_t *)malloc(m * sizeof(int32_t));
            int64_t *dup_ptr = (int64_t *)calloc((size_t)G + 1u, sizeof(int64_t));
            int32_t *dup_out = (int32_t *)malloc(m * sizeof(int32_t));
            int64_t *cur = (int64_t *)malloc((size_t)G * sizeof(int64_t));
            if (!sid_of_co || !dup_ptr || !dup_out || !cur) {
                free(sid_of_co); free(dup_ptr); free(dup_out); free(cur);
                free(q); free(u_src); free(u_first); free(u_sid);
                return SSCM_ENOMEM;
            }
            for (size_t co = 0u; co < m; co++) sid_of_co[co] = -1;
            for (size_t ui = 0u; ui < n_u; ui++) {
                int32_t sid = u_sid[ui];
                if (sid < 0 || sid >= G) continue;
                for (size_t k = u_first[ui]; k < u_first[ui + 1u]; k++) {
                    sid_of_co[(uint32_t)q[k]] = sid;
                }
            }
            for (size_t co = 0u; co < m; co++) {
                int32_t sid = sid_of_co[co];
                if (sid >= 0) dup_ptr[sid + 1]++;
            }
            for (int32_t sid = 0; sid < G; sid++) dup_ptr[sid + 1] += dup_ptr[sid];
            memcpy(cur, dup_ptr, (size_t)G * sizeof(int64_t));
            for (size_t co = 0u; co < m; co++) {
                int32_t sid = sid_of_co[co];
                if (sid >= 0) dup_out[cur[sid]++] = (int32_t)co;
            }
            free(sid_of_co);
            free(cur);
            *out_has_dup = 1;
            *out_dup_ptr = dup_ptr;
            *out_dup_out = dup_out;
        }

        free(q);
        free(u_src);
        free(u_first);
        free(u_sid);
        return SSCM_OK;
    }

    /* Wide subset or `DEAD_PACKED`: parallel SIMD `sscm_sos_decode_range` + `sts[G]` freed immediately */
    int32_t *sts = (int32_t *)malloc((size_t)G * sizeof(int32_t));
    if (!sts) return SSCM_ENOMEM;
    memset(sts, 0xFF, (size_t)G * sizeof(int32_t));
    if (St->L.src_of_stored != NULL) {
        const int32_t *sos = St->L.src_of_stored;
        for (int32_t sid = 0; sid < G; sid++) {
            int32_t sg = sos[sid];
            if ((uint32_t)sg < (uint32_t)G) sts[sg] = sid;
        }
    } else {
        int32_t *sos_tmp = (int32_t *)malloc((size_t)G * sizeof(int32_t));
        if (!sos_tmp) {
            free(sts);
            return SSCM_ENOMEM;
        }
        sscm_sos_decode_range(St, G, 8, sos_tmp);
        for (int32_t sid = 0; sid < G; sid++) {
            int32_t sg = sos_tmp[sid];
            if ((uint32_t)sg < (uint32_t)G) sts[sg] = sid;
        }
        free(sos_tmp);
    }

    int has_dup = 0;
    for (int64_t co = 0; co < G_out; co++) {
        int32_t sid = sts[cin[co]];
        if (sid < 0) continue;
        if (col_of_stored[sid] != -1) has_dup = 1;
        col_of_stored[sid] = (int32_t)co;
    }
    if (has_dup) {
        int64_t *dup_ptr = (int64_t *)calloc((size_t)G + 1u, sizeof(int64_t));
        int32_t *dup_out = (int32_t *)malloc((size_t)G_out * sizeof(int32_t));
        int64_t *cur = (int64_t *)malloc((size_t)G * sizeof(int64_t));
        if (!dup_ptr || !dup_out || !cur) {
            free(dup_ptr); free(dup_out); free(cur); free(sts);
            return SSCM_ENOMEM;
        }
        for (int64_t co = 0; co < G_out; co++) {
            int32_t sid = sts[cin[co]];
            if (sid >= 0) dup_ptr[sid + 1]++;
        }
        for (int32_t sid = 0; sid < G; sid++) dup_ptr[sid + 1] += dup_ptr[sid];
        memcpy(cur, dup_ptr, (size_t)G * sizeof(int64_t));
        for (int64_t co = 0; co < G_out; co++) {
            int32_t sid = sts[cin[co]];
            if (sid >= 0) dup_out[cur[sid]++] = (int32_t)co;
        }
        free(cur);
        *out_has_dup = 1;
        *out_dup_ptr = dup_ptr;
        *out_dup_out = dup_out;
    }
    free(sts);
    return SSCM_OK;
}

static inline int sscm_sos_invert_subset(
    const sscm_store *St, const int64_t *cin, int64_t G_out,
    int32_t *col_of_stored, int *out_has_dup,
    int64_t **out_dup_ptr, int32_t **out_dup_out
) {
    return sscm_sos_invert_subset_with_mode(St, cin, G_out, col_of_stored, out_has_dup, out_dup_ptr, out_dup_out, -1);
}

#endif /* SSCM_AUX_CODEC_H */
