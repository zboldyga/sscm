/* svec.h: Unified Succinct Scale Vector (`SSCMSV01` — Multi-Level SWAR-Popcount Direct-Addressable Codes).
 *
 * Binary layout (all little-endian, all section offsets 8-byte aligned, + 64B zero tail pad included in blob):
 *   [0..8)   : magic "SSCMSV01"
 *   [8..16)  : uint64_t n_rows (N)
 *   [16..20) : uint32_t n_dict (U, 1 <= U <= 65536)
 *   [20]     : uint8_t mode (0=CONST, 1=FIXED, 2=DAC2, 3=DAC3)
 *   [21]     : uint8_t b0 (0 for CONST, k in 1..16 for FIXED, {1,2,4,8} for DAC2, {1,2,4} for DAC3)
 *   [22]     : uint8_t b1 (0 for CONST/FIXED, k1 in 1..16 for DAC2, {1,2,4,8} for DAC3)
 *   [23]     : uint8_t b2 (0 for CONST/FIXED/DAC2, k2 in 1..16 for DAC3)
 *   [24..32) : uint64_t n1 (Level-0 escaped count)
 *   [32..40) : uint64_t n2 (Level-1 escaped count)
 *   [40..48) : uint64_t l0_off (== 64 + U*8; dict_vals is ALWAYS at [64 .. 64 + U*8))
 *   [48..56) : uint64_t rk0_off (== l0_off + bw0*8)
 *   [56..64) : uint64_t l1_off (== rk0_off + rkw0*8; followed by rk1_off, l2_off, and 64B zero pad)
 */
#ifndef SSCM_SVEC_H
#define SSCM_SVEC_H

#include <stdint.h>
#include <stdlib.h>
#include <string.h>
#include "bitio.h"
#include "format.h"
#include "pool.h"

/* ---------------------------------------------------------------- 1. Core Bit / SWAR Primitives */

SSCM_INLINE double sscm_svec_dict_at(const sscm_svec *sv, uint32_t c) {
    double v;
    memcpy(&v, sv->dict_bytes + (size_t)c * 8u, sizeof(v));
    return v;
}

SSCM_INLINE unsigned sscm_svec_b_shift(unsigned b) {
    return (b == 1u) ? 0u : ((b == 2u) ? 1u : ((b == 4u) ? 2u : 3u));
}

/* Sets bit `lane * b` to 1 iff the `b`-bit lane (`b in {1,2,4,8}`) equals `(1<<b)-1`, all other bits 0. */
SSCM_INLINE uint64_t sscm_swar_esc_mask(uint64_t w, unsigned b_shift) {
    if (b_shift == 0u) return w;
    if (b_shift == 1u) return w & (w >> 1) & 0x5555555555555555ULL;
    if (b_shift == 2u) {
        uint64_t t = w & (w >> 1);
        return t & (t >> 2) & 0x1111111111111111ULL;
    }
    uint64_t t = w & (w >> 1);
    t &= (t >> 2);
    return t & (t >> 4) & 0x0101010101010101ULL;
}

/* Read `k`-bit (`1 <= k <= 16`) item `idx` from `base` (padded by >= 64 zero bytes).
   Since `(pos & 7) + k <= 7 + 16 = 23 <= 32`, a single 32-bit load suffices with zero branches! */
SSCM_INLINE uint32_t sscm_svec_fixed_get(const uint8_t *base, uint64_t idx, unsigned k) {
    if (k == 8u) return (uint32_t)base[idx];
    if (k == 16u) return (uint32_t)load_u16_le(base + (idx << 1));
    uint64_t pos = idx * (uint64_t)k;
    uint32_t raw = load_u32_le(base + (pos >> 3));
    return (raw >> (pos & 7u)) & ((1u << k) - 1u);
}

/* Fast O(1) zero-loop random-access code lookup on physical blob index (`0 <= raw_ro < sv->n_rows`). */
SSCM_INLINE uint32_t sscm_svec_get_raw(const sscm_svec *sv, int64_t raw_ro) {
    uint8_t mode = sv->mode;
    if (mode == SSCM_SVEC_CONST) return 0u;
    if (mode == SSCM_SVEC_FIXED) {
        uint32_t c = sscm_svec_fixed_get(sv->l0, (uint64_t)raw_ro, sv->b0);
        return SSCM_LIKELY(c < sv->n_dict) ? c : 0u;
    }

    uint64_t wi0 = (uint64_t)raw_ro >> sv->w0_shift;
    unsigned lane_sh0 = (unsigned)(((uint64_t)raw_ro & ((1ULL << sv->w0_shift) - 1ULL)) << sv->b0_shift);
    uint64_t w0 = load_u64_le(sv->l0 + (wi0 << 3));
    uint32_t v0 = (uint32_t)(w0 >> lane_sh0) & sv->esc0;
    if (SSCM_LIKELY(v0 < sv->esc0)) {
        return SSCM_LIKELY(v0 < sv->n_dict) ? v0 : 0u;
    }

    uint64_t rke0 = load_u64_le(sv->rk0 + ((wi0 >> 2) << 3));
#ifdef SSCM_CANARY_BUG_6
    uint32_t base0 = (uint32_t)rke0 + ((uint32_t)(rke0 >> (32u + ((wi0 & 3ULL) << 2))) & 0xFFu);
#else
    uint32_t base0 = (uint32_t)rke0 + ((uint32_t)(rke0 >> (32u + ((wi0 & 3ULL) << 3))) & 0xFFu);
#endif
    uint64_t idx1 = (uint64_t)(base0 + (uint32_t)popcount64(sscm_swar_esc_mask(w0, sv->b0_shift) & ((1ULL << lane_sh0) - 1ULL)));
    if (SSCM_UNLIKELY(idx1 >= sv->n1)) return 0u;

    if (mode == SSCM_SVEC_DAC2) {
        uint32_t c = sv->esc0 + sscm_svec_fixed_get(sv->l1, idx1, sv->b1);
        return SSCM_LIKELY(c < sv->n_dict) ? c : 0u;
    }

    /* SSCM_SVEC_DAC3 */
    uint64_t wi1 = idx1 >> sv->w1_shift;
    unsigned lane_sh1 = (unsigned)((idx1 & ((1ULL << sv->w1_shift) - 1ULL)) << sv->b1_shift);
    uint64_t w1 = load_u64_le(sv->l1 + (wi1 << 3));
    uint32_t v1 = (uint32_t)(w1 >> lane_sh1) & sv->esc1;
    if (SSCM_LIKELY(v1 < sv->esc1)) {
        uint32_t c = sv->esc0 + v1;
        return SSCM_LIKELY(c < sv->n_dict) ? c : 0u;
    }
    uint64_t rke1 = load_u64_le(sv->rk1 + ((wi1 >> 2) << 3));
    uint32_t base1 = (uint32_t)rke1 + ((uint32_t)(rke1 >> (32u + ((wi1 & 3ULL) << 3))) & 0xFFu);
    uint64_t idx2 = (uint64_t)(base1 + (uint32_t)popcount64(sscm_swar_esc_mask(w1, sv->b1_shift) & ((1ULL << lane_sh1) - 1ULL)));
    if (SSCM_UNLIKELY(idx2 >= sv->n2)) return 0u;
    uint32_t c = sv->esc0 + sv->esc1 + sscm_svec_fixed_get(sv->l2, idx2, sv->b2);
    return SSCM_LIKELY(c < sv->n_dict) ? c : 0u;
}

SSCM_INLINE uint32_t sscm_svec_get_code(const sscm_svec *sv, int64_t raw_ro) {
    return sscm_svec_get_raw(sv, raw_ro);
}

/* View-aware O(1) random-access code lookup (`ro` in view coordinates). */
SSCM_INLINE uint32_t sscm_svec_get(const sscm_svec *sv, int64_t ro) {
    if (sv->mode == SSCM_SVEC_CONST) return 0u;
    int64_t raw_ro = sv->row_idx ? sv->row_idx[ro] : (ro + sv->row_off);
    return sscm_svec_get_raw(sv, raw_ro);
}

SSCM_INLINE uint32_t sscm_svec_dac3_resolve_l1(const sscm_svec *sv, uint64_t idx1) {
    if (SSCM_UNLIKELY(idx1 >= sv->n1)) return 0u;
    uint64_t wi1 = idx1 >> sv->w1_shift;
    unsigned lane_sh1 = (unsigned)((idx1 & ((1ULL << sv->w1_shift) - 1ULL)) << sv->b1_shift);
    uint64_t w1 = load_u64_le(sv->l1 + (wi1 << 3));
    uint32_t v1 = (uint32_t)(w1 >> lane_sh1) & sv->esc1;
    if (SSCM_LIKELY(v1 < sv->esc1)) {
        uint32_t c = sv->esc0 + v1;
        return SSCM_LIKELY(c < sv->n_dict) ? c : 0u;
    }
    uint64_t rke1 = load_u64_le(sv->rk1 + ((wi1 >> 2) << 3));
    uint32_t base1 = (uint32_t)rke1 + ((uint32_t)(rke1 >> (32u + ((wi1 & 3ULL) << 3))) & 0xFFu);
    uint64_t idx2 = (uint64_t)(base1 + (uint32_t)popcount64(sscm_swar_esc_mask(w1, sv->b1_shift) & ((1ULL << lane_sh1) - 1ULL)));
    if (SSCM_UNLIKELY(idx2 >= sv->n2)) return 0u;
    uint32_t c = sv->esc0 + sv->esc1 + sscm_svec_fixed_get(sv->l2, idx2, sv->b2);
    return SSCM_LIKELY(c < sv->n_dict) ? c : 0u;
}

/* Fast 64-row block unpacker (`0 <= nb <= 64`):
   When `sv->row_idx == NULL` and `((ro0 + sv->row_off) & 63) == 0`, unpacks whole 64-bit words of `l0`
   and patches escaped lanes via `ctz64`, reading `rk0` AT MOST ONCE for the first escaped word in the 64-row block! */
SSCM_INLINE void sscm_svec_get_block64(const sscm_svec *sv, int64_t ro0, int nb, uint16_t *out_codes) {
    if (nb <= 0) return;
    uint8_t mode = sv->mode;
    uint32_t nd = sv->n_dict;
    if (mode == SSCM_SVEC_CONST) {
        memset(out_codes, 0, sizeof(uint16_t) * (size_t)nb);
        return;
    }
    if (sv->row_idx) {
        const int64_t *ri = sv->row_idx + ro0;
        for (int i = 0; i < nb; i++) {
            out_codes[i] = (uint16_t)sscm_svec_get_raw(sv, ri[i]);
        }
        return;
    }
    ro0 += sv->row_off;
    if (mode == SSCM_SVEC_FIXED) {
        unsigned k = sv->b0;
        if (k == 8u) {
            const uint8_t *p = sv->l0 + ro0;
            for (int i = 0; i < nb; i++) {
                uint32_t c = p[i];
                out_codes[i] = (uint16_t)(SSCM_LIKELY(c < nd) ? c : 0u);
            }
            return;
        }
        if (k == 16u) {
            const uint8_t *p = sv->l0 + ((size_t)ro0 << 1);
            for (int i = 0; i < nb; i++) {
                uint32_t c = load_u16_le(p + ((size_t)i << 1));
                out_codes[i] = (uint16_t)(SSCM_LIKELY(c < nd) ? c : 0u);
            }
            return;
        }
        uint32_t kmask = (1u << k) - 1u;
        uint64_t bit_p = (uint64_t)ro0 * (uint64_t)k;
        for (int i = 0; i < nb; i++, bit_p += k) {
            uint32_t c = (load_u32_le(sv->l0 + (bit_p >> 3)) >> (bit_p & 7ULL)) & kmask;
            out_codes[i] = (uint16_t)(SSCM_LIKELY(c < nd) ? c : 0u);
        }
        return;
    }

    /* DAC2 / DAC3 word-aligned block (`lanes_per_w` = 64/b0 in {64, 32, 16, 8}) */
    unsigned b0_sh = sv->b0_shift;
    unsigned w0_sh = sv->w0_shift;
    int lanes_per_w = 1 << w0_sh;
    if (SSCM_UNLIKELY((ro0 & (lanes_per_w - 1)) != 0)) {
        for (int i = 0; i < nb; i++) out_codes[i] = (uint16_t)sscm_svec_get_raw(sv, ro0 + i);
        return;
    }
    uint64_t wi0 = (uint64_t)ro0 >> w0_sh;
    uint32_t esc0 = sv->esc0;
    int have_idx1 = 0;
    uint64_t cur_idx1 = 0ULL;

    for (int base_lane = 0, w_idx = 0; base_lane < nb; base_lane += lanes_per_w, w_idx++) {
        int cnt = (nb - base_lane < lanes_per_w) ? (nb - base_lane) : lanes_per_w;
        uint64_t wi = wi0 + (uint64_t)w_idx;
        uint64_t w = load_u64_le(sv->l0 + (wi << 3));

        if (SSCM_LIKELY(cnt == lanes_per_w)) {
            if (b0_sh == 0u) {
                for (int j = 0; j < 64; j++) out_codes[base_lane + j] = (uint16_t)((w >> j) & 1u);
            } else if (b0_sh == 1u) {
                for (int j = 0; j < 32; j++) out_codes[base_lane + j] = (uint16_t)((w >> (j * 2)) & 3u);
            } else if (b0_sh == 2u) {
                for (int j = 0; j < 16; j++) out_codes[base_lane + j] = (uint16_t)((w >> (j * 4)) & 15u);
            } else {
                for (int j = 0; j < 8; j++) out_codes[base_lane + j] = (uint16_t)((w >> (j * 8)) & 255u);
            }
        } else {
            if (b0_sh == 0u) {
                for (int j = 0; j < cnt; j++) out_codes[base_lane + j] = (uint16_t)((w >> j) & 1u);
            } else if (b0_sh == 1u) {
                for (int j = 0; j < cnt; j++) out_codes[base_lane + j] = (uint16_t)((w >> (j * 2)) & 3u);
            } else if (b0_sh == 2u) {
                for (int j = 0; j < cnt; j++) out_codes[base_lane + j] = (uint16_t)((w >> (j * 4)) & 15u);
            } else {
                for (int j = 0; j < cnt; j++) out_codes[base_lane + j] = (uint16_t)((w >> (j * 8)) & 255u);
            }
        }

        if (SSCM_UNLIKELY(esc0 > nd)) {
            for (int j = 0; j < cnt; j++) {
                uint32_t c = out_codes[base_lane + j];
                if (c < esc0 && c >= nd) out_codes[base_lane + j] = 0u;
            }
        }

        uint64_t em = sscm_swar_esc_mask(w, b0_sh);
        if (cnt < lanes_per_w) {
            em &= (1ULL << ((unsigned)cnt << b0_sh)) - 1ULL;
        }
        if (em == 0ULL) continue;

        if (!have_idx1) {
            uint64_t rke = load_u64_le(sv->rk0 + ((wi >> 2) << 3));
            cur_idx1 = (uint64_t)((uint32_t)rke + ((uint32_t)(rke >> (32u + ((wi & 3ULL) << 3))) & 0xFFu));
            have_idx1 = 1;
        }

        if (mode == SSCM_SVEC_DAC2) {
            unsigned k1 = sv->b1;
            const uint8_t *l1 = sv->l1;
            uint64_t n1 = sv->n1;
            for (; em; em &= em - 1ULL) {
                int pos = base_lane + ((int)ctz64(em) >> b0_sh);
                uint32_t c = 0u;
                if (SSCM_LIKELY(cur_idx1 < n1)) {
                    c = esc0 + sscm_svec_fixed_get(l1, cur_idx1, k1);
                    if (SSCM_UNLIKELY(c >= nd)) c = 0u;
                }
                cur_idx1++;
                out_codes[pos] = (uint16_t)c;
            }
        } else {
            for (; em; em &= em - 1ULL) {
                int pos = base_lane + ((int)ctz64(em) >> b0_sh);
                out_codes[pos] = (uint16_t)sscm_svec_dac3_resolve_l1(sv, cur_idx1++);
            }
        }
    }
}

/* ---------------------------------------------------------------- 2. Layout Computation & Full Validation */

typedef struct {
    uint64_t l0_off;
    uint64_t rk0_off;
    uint64_t l1_off;
    uint64_t rk1_off;
    uint64_t l2_off;
    uint64_t logical_bytes;
    uint64_t total_bytes;
    uint64_t bw0;
    uint64_t rkw0;
    uint64_t bw1;
    uint64_t rkw1;
    uint64_t bw2;
} sscm_svec_layout;

static inline int sscm_svec_compute_layout(
    uint64_t n_rows, uint32_t n_dict, uint8_t mode,
    uint8_t b0, uint8_t b1, uint8_t b2,
    uint64_t n1, uint64_t n2,
    sscm_svec_layout *out
) {
    *out = (sscm_svec_layout){0};
    if (n_rows > (1ULL << 48) || n_dict < 1u || n_dict > 65536u) return SSCM_ECORRUPT;
    uint64_t l0_off = 64ULL + (uint64_t)n_dict * 8ULL;

    if (mode == SSCM_SVEC_CONST) {
        if (n_dict != 1u || b0 != 0u || b1 != 0u || b2 != 0u || n1 != 0ULL || n2 != 0ULL) return SSCM_ECORRUPT;
        out->l0_off = l0_off;
        out->rk0_off = l0_off;
        out->l1_off = l0_off;
        out->rk1_off = l0_off;
        out->l2_off = l0_off;
        out->logical_bytes = l0_off;
        out->total_bytes = l0_off + SSCM_PAD;
        return SSCM_OK;
    }
    if (mode == SSCM_SVEC_FIXED) {
        if (b0 < 1u || b0 > 16u || b1 != 0u || b2 != 0u || n1 != 0ULL || n2 != 0ULL) return SSCM_ECORRUPT;
        uint64_t bw0 = (n_rows == 0ULL) ? 0ULL : ((n_rows * (uint64_t)b0 + 63ULL) >> 6);
        uint64_t end0 = l0_off + bw0 * 8ULL;
        out->bw0 = bw0;
        out->l0_off = l0_off;
        out->rk0_off = end0;
        out->l1_off = end0;
        out->rk1_off = end0;
        out->l2_off = end0;
        out->logical_bytes = end0;
        out->total_bytes = end0 + SSCM_PAD;
        return SSCM_OK;
    }
    if (mode == SSCM_SVEC_DAC2) {
        if (!(b0 == 1u || b0 == 2u || b0 == 4u || b0 == 8u) ||
            b1 < 1u || b1 > 16u || b2 != 0u || n1 > n_rows || n2 != 0ULL || n_rows > 0xFFFFFFFFULL) {
            return SSCM_ECORRUPT;
        }
        uint64_t bw0 = (n_rows == 0ULL) ? 0ULL : ((n_rows * (uint64_t)b0 + 63ULL) >> 6);
        uint64_t rkw0 = (bw0 + 3ULL) >> 2;
        uint64_t bw1 = (n1 == 0ULL) ? 0ULL : ((n1 * (uint64_t)b1 + 63ULL) >> 6);
        out->bw0 = bw0;
        out->rkw0 = rkw0;
        out->bw1 = bw1;
        out->l0_off = l0_off;
        out->rk0_off = l0_off + bw0 * 8ULL;
        out->l1_off = out->rk0_off + rkw0 * 8ULL;
        out->rk1_off = out->l1_off + bw1 * 8ULL;
        out->l2_off = out->rk1_off;
        out->logical_bytes = out->l2_off;
        out->total_bytes = out->logical_bytes + SSCM_PAD;
        return SSCM_OK;
    }
    if (mode == SSCM_SVEC_DAC3) {
        if (!(b0 == 1u || b0 == 2u || b0 == 4u) ||
            !(b1 == 1u || b1 == 2u || b1 == 4u || b1 == 8u) ||
            b2 < 1u || b2 > 16u || n1 > n_rows || n2 > n1 || n_rows > 0xFFFFFFFFULL) {
            return SSCM_ECORRUPT;
        }
        uint64_t bw0 = (n_rows == 0ULL) ? 0ULL : ((n_rows * (uint64_t)b0 + 63ULL) >> 6);
        uint64_t rkw0 = (bw0 + 3ULL) >> 2;
        uint64_t bw1 = (n1 == 0ULL) ? 0ULL : ((n1 * (uint64_t)b1 + 63ULL) >> 6);
        uint64_t rkw1 = (bw1 + 3ULL) >> 2;
        uint64_t bw2 = (n2 == 0ULL) ? 0ULL : ((n2 * (uint64_t)b2 + 63ULL) >> 6);
        out->bw0 = bw0;
        out->rkw0 = rkw0;
        out->bw1 = bw1;
        out->rkw1 = rkw1;
        out->bw2 = bw2;
        out->l0_off = l0_off;
        out->rk0_off = l0_off + bw0 * 8ULL;
        out->l1_off = out->rk0_off + rkw0 * 8ULL;
        out->rk1_off = out->l1_off + bw1 * 8ULL;
        out->l2_off = out->rk1_off + rkw1 * 8ULL;
        out->logical_bytes = out->l2_off + bw2 * 8ULL;
        out->total_bytes = out->logical_bytes + SSCM_PAD;
        return SSCM_OK;
    }
    return SSCM_ECORRUPT;
}

static inline int sscm_svec_check_fixed_section(
    const uint8_t *base, uint64_t count, unsigned k, uint64_t bw, uint32_t max_excl
) {
    if (count == 0ULL) return SSCM_OK;
    unsigned rem_bits = (unsigned)((count * (uint64_t)k) & 63ULL);
    if (rem_bits != 0u && bw > 0ULL) {
        uint64_t last_w = load_u64_le(base + ((bw - 1ULL) << 3));
        if ((last_w >> rem_bits) != 0ULL) return SSCM_ECORRUPT;
    }
    if ((1u << k) > max_excl) {
#ifdef __CPROVER__
        int ok = 1;
        for (uint64_t i = 0ULL; i < count; i++) {
            if (sscm_svec_fixed_get(base, i, k) >= max_excl) ok = 0;
        }
        if (!ok) return SSCM_ECORRUPT;
#else
        for (uint64_t i = 0ULL; i < count; i++) {
            if (sscm_svec_fixed_get(base, i, k) >= max_excl) return SSCM_ECORRUPT;
        }
#endif
    }
    return SSCM_OK;
}

static inline int sscm_svec_check_dac_plane(
    const uint8_t *l_ptr, const uint8_t *rk_ptr,
    uint64_t count, unsigned b, uint64_t bw, uint64_t rkw,
    uint64_t expected_esc, uint32_t max_non_esc_excl
) {
    unsigned b_sh = sscm_svec_b_shift(b);
    unsigned w_sh = 6u - b_sh;
    uint32_t esc = (1u << b) - 1u;

    if (count > 0ULL && bw > 0ULL) {
        unsigned rem_bits = (unsigned)((count * (uint64_t)b) & 63ULL);
        if (rem_bits != 0u) {
            uint64_t last_w = load_u64_le(l_ptr + ((bw - 1ULL) << 3));
            if ((last_w >> rem_bits) != 0ULL) return SSCM_ECORRUPT;
        }
    }

#ifdef __CPROVER__
    int ok = 1;
    uint64_t cum = 0ULL;
    for (uint64_t s = 0ULL; s < rkw; s++) {
        uint32_t lo32 = (uint32_t)cum;
        uint32_t hi_b[4] = {0u, 0u, 0u, 0u};
        uint32_t sub = 0u;
        for (unsigned j = 0u; j < 4u; j++) {
            uint64_t wi = (s << 2) + (uint64_t)j;
            hi_b[j] = sub;
            if (wi < bw) {
                uint64_t w = load_u64_le(l_ptr + (wi << 3));
                uint32_t c_esc = (uint32_t)popcount64(sscm_swar_esc_mask(w, b_sh));
                if (esc > max_non_esc_excl) {
                    unsigned lanes = 1u << w_sh;
                    uint64_t base_r = wi << w_sh;
                    unsigned cnt = (count - base_r < lanes) ? (unsigned)(count - base_r) : lanes;
                    for (unsigned q = 0u; q < cnt; q++) {
                        uint32_t v = (uint32_t)(w >> (q << b_sh)) & esc;
                        if (v < esc && v >= max_non_esc_excl) ok = 0;
                    }
                }
                sub += c_esc;
                cum += (uint64_t)c_esc;
            }
        }
        uint64_t exp_rke = (uint64_t)lo32 | ((uint64_t)hi_b[1] << 40) |
                           ((uint64_t)hi_b[2] << 48) | ((uint64_t)hi_b[3] << 56);
        uint64_t got_rke = load_u64_le(rk_ptr + (s << 3));
        if (got_rke != exp_rke) ok = 0;
    }
    if (!ok || cum != expected_esc) return SSCM_ECORRUPT;
    return SSCM_OK;
#else
    uint64_t cum = 0ULL;
    for (uint64_t s = 0ULL; s < rkw; s++) {
        uint32_t lo32 = (uint32_t)cum;
        uint32_t hi_b[4] = {0u, 0u, 0u, 0u};
        uint32_t sub = 0u;
        for (unsigned j = 0u; j < 4u; j++) {
            uint64_t wi = (s << 2) + (uint64_t)j;
            hi_b[j] = sub;
            if (wi < bw) {
                uint64_t w = load_u64_le(l_ptr + (wi << 3));
                uint32_t c_esc = (uint32_t)popcount64(sscm_swar_esc_mask(w, b_sh));
                if (esc > max_non_esc_excl) {
                    unsigned lanes = 1u << w_sh;
                    uint64_t base_r = wi << w_sh;
                    unsigned cnt = (count - base_r < lanes) ? (unsigned)(count - base_r) : lanes;
                    for (unsigned q = 0u; q < cnt; q++) {
                        uint32_t v = (uint32_t)(w >> (q << b_sh)) & esc;
                        if (v < esc && v >= max_non_esc_excl) return SSCM_ECORRUPT;
                    }
                }
                sub += c_esc;
                cum += (uint64_t)c_esc;
            }
        }
        uint64_t exp_rke = (uint64_t)lo32 | ((uint64_t)hi_b[1] << 40) |
                           ((uint64_t)hi_b[2] << 48) | ((uint64_t)hi_b[3] << 56);
        uint64_t got_rke = load_u64_le(rk_ptr + (s << 3));
        if (got_rke != exp_rke) return SSCM_ECORRUPT;
    }
    if (cum != expected_esc) return SSCM_ECORRUPT;
    return SSCM_OK;
#endif
}

static inline int sscm_svec_init(sscm_svec *sv, const uint8_t *blob, size_t blob_len, int full_check) {
    *sv = (sscm_svec){0};
    if (!blob || blob_len < 136u) return SSCM_ECORRUPT;
    if (memcmp(blob, SSCM_MAGIC_SVEC, 8u) != 0) return SSCM_ECORRUPT;

    uint64_t n_rows = load_u64_le(blob + 8u);
    uint32_t n_dict = load_u32_le(blob + 16u);
    uint8_t mode = blob[20u];
    uint8_t b0 = blob[21u];
    uint8_t b1 = blob[22u];
    uint8_t b2 = blob[23u];
    uint64_t n1 = load_u64_le(blob + 24u);
    uint64_t n2 = load_u64_le(blob + 32u);
    uint64_t hdr_l0 = load_u64_le(blob + 40u);
    uint64_t hdr_rk0 = load_u64_le(blob + 48u);
    uint64_t hdr_l1 = load_u64_le(blob + 56u);

    sscm_svec_layout lay;
    if (sscm_svec_compute_layout(n_rows, n_dict, mode, b0, b1, b2, n1, n2, &lay) != SSCM_OK) {
        return SSCM_ECORRUPT;
    }
    if (hdr_l0 != lay.l0_off || hdr_rk0 != lay.rk0_off || hdr_l1 != lay.l1_off) {
        return SSCM_ECORRUPT;
    }
    if ((uint64_t)blob_len != lay.total_bytes) {
        return SSCM_ECORRUPT;
    }

    sv->dict_bytes = blob + 64u;
    sv->l0 = blob + lay.l0_off;
    sv->rk0 = blob + lay.rk0_off;
    sv->l1 = blob + lay.l1_off;
    sv->rk1 = blob + lay.rk1_off;
    sv->l2 = blob + lay.l2_off;
    sv->n_rows = n_rows;
    sv->n1 = n1;
    sv->n2 = n2;
    sv->n_dict = n_dict;
    sv->mode = mode;
    sv->b0 = b0;
    sv->b1 = b1;
    sv->b2 = b2;
    if (mode == SSCM_SVEC_DAC2 || mode == SSCM_SVEC_DAC3) {
        sv->b0_shift = (uint8_t)sscm_svec_b_shift(b0);
        sv->w0_shift = (uint8_t)(6u - sv->b0_shift);
        sv->esc0 = (1u << b0) - 1u;
    }
    if (mode == SSCM_SVEC_DAC3) {
        sv->b1_shift = (uint8_t)sscm_svec_b_shift(b1);
        sv->w1_shift = (uint8_t)(6u - sv->b1_shift);
        sv->esc1 = (1u << b1) - 1u;
    }

    if (!full_check) return SSCM_OK;

    const uint8_t *pad = blob + lay.logical_bytes;
#ifdef __CPROVER__
    int pad_ok = 1;
    for (size_t k = 0u; k < SSCM_PAD; k++) {
        if (pad[k] != 0u) pad_ok = 0;
    }
    if (!pad_ok) return SSCM_ECORRUPT;
#else
    for (size_t k = 0u; k < SSCM_PAD; k++) {
        if (pad[k] != 0u) return SSCM_ECORRUPT;
    }
#endif

    if (mode == SSCM_SVEC_FIXED) {
        return sscm_svec_check_fixed_section(sv->l0, n_rows, b0, lay.bw0, n_dict);
    }
    if (mode == SSCM_SVEC_DAC2) {
        if (sscm_svec_check_dac_plane(sv->l0, sv->rk0, n_rows, b0, lay.bw0, lay.rkw0, n1, n_dict) != SSCM_OK) {
            return SSCM_ECORRUPT;
        }
        if (n1 > 0ULL && n_dict <= sv->esc0) return SSCM_ECORRUPT;
        uint32_t rem_u = (n_dict > sv->esc0) ? (n_dict - sv->esc0) : 0u;
        return sscm_svec_check_fixed_section(sv->l1, n1, b1, lay.bw1, rem_u);
    }
    if (mode == SSCM_SVEC_DAC3) {
        if (sscm_svec_check_dac_plane(sv->l0, sv->rk0, n_rows, b0, lay.bw0, lay.rkw0, n1, n_dict) != SSCM_OK) {
            return SSCM_ECORRUPT;
        }
        if (n1 > 0ULL && n_dict <= sv->esc0) return SSCM_ECORRUPT;
        uint32_t rem_u1 = (n_dict > sv->esc0) ? (n_dict - sv->esc0) : 0u;
        if (sscm_svec_check_dac_plane(sv->l1, sv->rk1, n1, b1, lay.bw1, lay.rkw1, n2, rem_u1) != SSCM_OK) {
            return SSCM_ECORRUPT;
        }
        if (n2 > 0ULL && rem_u1 <= sv->esc1) return SSCM_ECORRUPT;
        uint32_t rem_u2 = (rem_u1 > sv->esc1) ? (rem_u1 - sv->esc1) : 0u;
        return sscm_svec_check_fixed_section(sv->l2, n2, b2, lay.bw2, rem_u2);
    }
    return SSCM_OK;
}

/* ---------------------------------------------------------------- 3. Cost Optimizer & Parallel Encoder */

SSCM_INLINE uint64_t sscm_mix64_svec(uint64_t x) {
    x ^= x >> 30;
    x *= 0xbf58476d1ce4e5b9ULL;
    x ^= x >> 27;
    x *= 0x94d049bb133111ebULL;
    x ^= x >> 31;
    return x;
}

typedef struct {
    uint64_t bits;
    uint64_t count;
} sscm_svec_dict_entry;

SSCM_UNUSED static int sscm_svec_dict_entry_cmp(const void *pa, const void *pb) {
    const sscm_svec_dict_entry *a = (const sscm_svec_dict_entry *)pa;
    const sscm_svec_dict_entry *b = (const sscm_svec_dict_entry *)pb;
    if (a->count != b->count) return (a->count > b->count) ? -1 : 1;
    if (a->bits != b->bits) return (a->bits < b->bits) ? -1 : 1;
    return 0;
}

static inline void sscm_svec_sort_dict_entries(sscm_svec_dict_entry *ents, size_t n) {
#ifdef __CPROVER__
#ifndef SSCM_CBMC_COVER_PASS
    __CPROVER_assert(n <= 64u, "cbmc svec dict <= 64");
#endif
#else
    if (n > 64u) {
        qsort(ents, n, sizeof(sscm_svec_dict_entry), sscm_svec_dict_entry_cmp);
        return;
    }
#endif
    for (size_t i = 1u; i < n; i++) {
        sscm_svec_dict_entry x = ents[i];
        size_t j = i;
        while (j > 0u &&
               (x.count > ents[j - 1u].count ||
                (x.count == ents[j - 1u].count && x.bits < ents[j - 1u].bits))) {
            ents[j] = ents[j - 1u];
            j--;
        }
        ents[j] = x;
    }
}

typedef struct {
    uint8_t mode;
    uint8_t b0;
    uint8_t b1;
    uint8_t b2;
    uint64_t n1;
    uint64_t n2;
    sscm_svec_layout lay;
} sscm_svec_plan;

static inline void sscm_svec_choose_plan(
    uint64_t n_rows, uint32_t U, const uint64_t *suf, sscm_svec_plan *best
) {
    *best = (sscm_svec_plan){0};
    if (U <= 1u || n_rows == 0ULL) {
        best->mode = SSCM_SVEC_CONST;
        (void)sscm_svec_compute_layout(n_rows, 1u, SSCM_SVEC_CONST, 0u, 0u, 0u, 0ULL, 0ULL, &best->lay);
        return;
    }

    uint8_t k_fix = (uint8_t)sscm_bw32(U - 1u);
    best->mode = SSCM_SVEC_FIXED;
    best->b0 = k_fix;
    (void)sscm_svec_compute_layout(n_rows, U, SSCM_SVEC_FIXED, k_fix, 0u, 0u, 0ULL, 0ULL, &best->lay);
    /* Speed-aware succinct cost: penalize each escaped element by 2 virtual bits (`>> 2` bytes) so DAC
       levels are chosen iff they yield genuine byte savings without high-rate branch-escape churn. */
    uint64_t best_score = best->lay.total_bytes;

    if (n_rows <= 8ULL) return;
    if (n_rows > 0xFFFFFFFFULL) return;

    static const uint8_t b0_dac2[4] = {1u, 2u, 4u, 8u};
    for (int i = 0; i < 4; i++) {
        uint8_t b0 = b0_dac2[i];
        uint32_t esc0 = (1u << b0) - 1u;
        if (U <= esc0) continue;
        uint64_t n1 = suf[esc0];
        uint32_t max_rem = (U - 1u) - esc0;
        uint8_t k1 = (max_rem > 0u) ? (uint8_t)sscm_bw32(max_rem) : 1u;
        sscm_svec_layout cand;
        if (sscm_svec_compute_layout(n_rows, U, SSCM_SVEC_DAC2, b0, k1, 0u, n1, 0ULL, &cand) == SSCM_OK) {
            uint64_t sc = cand.total_bytes + (n1 >> 2);
            if (sc < best_score && cand.total_bytes < best->lay.total_bytes) {
                best_score = sc;
                best->mode = SSCM_SVEC_DAC2;
                best->b0 = b0;
                best->b1 = k1;
                best->b2 = 0u;
                best->n1 = n1;
                best->n2 = 0ULL;
                best->lay = cand;
            }
        }
    }

    static const uint8_t b0_dac3[3] = {1u, 2u, 4u};
    static const uint8_t b1_dac3[4] = {1u, 2u, 4u, 8u};
    for (int i = 0; i < 3; i++) {
        uint8_t b0 = b0_dac3[i];
        uint32_t esc0 = (1u << b0) - 1u;
        for (int j = 0; j < 4; j++) {
            uint8_t b1 = b1_dac3[j];
            uint32_t esc1 = (1u << b1) - 1u;
            if (U <= esc0 + esc1) continue;
            uint64_t n1 = suf[esc0];
            uint64_t n2 = suf[esc0 + esc1];
            uint32_t max_rem2 = (U - 1u) - esc0 - esc1;
            uint8_t k2 = (max_rem2 > 0u) ? (uint8_t)sscm_bw32(max_rem2) : 1u;
            sscm_svec_layout cand;
            if (sscm_svec_compute_layout(n_rows, U, SSCM_SVEC_DAC3, b0, b1, k2, n1, n2, &cand) == SSCM_OK) {
                uint64_t sc = cand.total_bytes + ((n1 + n2) >> 2);
                if (sc < best_score && cand.total_bytes < best->lay.total_bytes) {
                    best_score = sc;
                    best->mode = SSCM_SVEC_DAC3;
                    best->b0 = b0;
                    best->b1 = b1;
                    best->b2 = k2;
                    best->n1 = n1;
                    best->n2 = n2;
                    best->lay = cand;
                }
            }
        }
    }
}

static inline void sscm_svec_write_header_and_dict(
    uint8_t *blob, uint64_t n_rows, uint32_t U, const uint64_t *dict_bits, const sscm_svec_plan *P
) {
    memcpy(blob, SSCM_MAGIC_SVEC, 8u);
    store_u64_le(blob + 8u, n_rows);
    store_u32_le(blob + 16u, U);
    blob[20u] = P->mode;
    blob[21u] = P->b0;
    blob[22u] = P->b1;
    blob[23u] = P->b2;
    store_u64_le(blob + 24u, P->n1);
    store_u64_le(blob + 32u, P->n2);
    store_u64_le(blob + 40u, P->lay.l0_off);
    store_u64_le(blob + 48u, P->lay.rk0_off);
    store_u64_le(blob + 56u, P->lay.l1_off);
    for (uint32_t u = 0u; u < U; u++) {
        store_u64_le(blob + 64u + (size_t)u * 8u, dict_bits[u]);
    }
}

/* Pack `vals[r0 .. r1)` (`r0` multiple of 256) into `k`-bit fixed stream `dst_base` (`1 <= k <= 16`).
   Pure register 64-bit accumulator: zero cross-worker memory overlap! */
static inline void sscm_svec_pack_fixed_range_u16(
    uint8_t *dst_base, const uint16_t *vals, uint64_t r0, uint64_t r1, unsigned k
) {
    if (r0 >= r1) return;
    if (k == 8u) {
        uint8_t *d = dst_base + r0;
        for (uint64_t r = r0; r < r1; r++) d[r - r0] = (uint8_t)vals[r];
        return;
    }
    if (k == 16u) {
        uint8_t *d = dst_base + (r0 << 1);
        for (uint64_t r = r0; r < r1; r++) store_u16_le(d + ((r - r0) << 1), vals[r]);
        return;
    }
    uint8_t *out_p = dst_base + ((r0 * (uint64_t)k) >> 3);
    uint64_t bit_acc = 0ULL;
    unsigned bit_cnt = 0u;
    for (uint64_t r = r0; r < r1; r++) {
        uint64_t v = (uint64_t)vals[r];
        bit_acc |= (v << bit_cnt);
        if (bit_cnt + k >= 64u) {
            store_u64_le(out_p, bit_acc);
            out_p += 8u;
            unsigned rem = 64u - bit_cnt;
            bit_acc = (rem < 64u) ? (v >> rem) : 0ULL;
            bit_cnt = (bit_cnt + k) - 64u;
        } else {
            bit_cnt += k;
        }
    }
    if (bit_cnt > 0u) {
        store_u64_le(out_p, bit_acc);
    }
}

/* Pack `vals[0 .. n)` (`uint16_t`) into a DAC plane (`l_ptr`, `rk_ptr`) and write escaped residuals `c - esc`
   into `esc_out[0 .. n_esc)`. Returns exact `n_esc`. */
static inline uint64_t sscm_svec_pack_dac_u16(
    uint8_t *l_ptr, uint8_t *rk_ptr, const uint16_t *vals, uint64_t n, unsigned b, uint16_t *esc_out
) {
    if (n == 0ULL) return 0ULL;
    unsigned b_sh = sscm_svec_b_shift(b);
    unsigned w_sh = 6u - b_sh;
    unsigned lanes = 1u << w_sh;
    uint32_t esc = (1u << b) - 1u;
    uint64_t bw = (n * (uint64_t)b + 63ULL) >> 6;
    uint64_t rkw = (bw + 3ULL) >> 2;
    uint64_t n_esc = 0ULL;

    for (uint64_t s = 0ULL; s < rkw; s++) {
        uint32_t lo32 = (uint32_t)n_esc;
        uint32_t hi_b[4] = {0u, 0u, 0u, 0u};
        uint32_t sub = 0u;
        for (unsigned j = 0u; j < 4u; j++) {
            uint64_t wi = (s << 2) + (uint64_t)j;
            hi_b[j] = sub;
            if (wi >= bw) continue;
            uint64_t base_r = wi << w_sh;
            unsigned cnt = (n - base_r < lanes) ? (unsigned)(n - base_r) : lanes;
            uint64_t w = 0ULL;
            uint32_t w_esc = 0u;
            const uint16_t *vp = vals + base_r;
            for (unsigned q = 0u; q < cnt; q++) {
                uint32_t c = vp[q];
                if (c < esc) {
                    w |= (uint64_t)c << (q << b_sh);
                } else {
                    w |= (uint64_t)esc << (q << b_sh);
                    esc_out[n_esc + w_esc] = (uint16_t)(c - esc);
                    w_esc++;
                }
            }
            store_u64_le(l_ptr + (wi << 3), w);
            sub += w_esc;
            n_esc += (uint64_t)w_esc;
        }
        uint64_t rke = (uint64_t)lo32 | ((uint64_t)hi_b[1] << 40) |
                       ((uint64_t)hi_b[2] << 48) | ((uint64_t)hi_b[3] << 56);
        store_u64_le(rk_ptr + (s << 3), rke);
    }
    return n_esc;
}

/* Assemble a complete `SSCMSV01` blob from `(dict_bits[0..U), plan, codes[0..N))`. */
static inline int sscm_svec_pack_from_u16_codes(
    const uint64_t *dict_bits, uint32_t U, const uint16_t *codes, uint64_t n_rows,
    const sscm_svec_plan *P, uint8_t **out_blob, size_t *out_len
) {
    size_t tot = (size_t)P->lay.total_bytes;
    uint8_t *blob = (uint8_t *)calloc(tot, 1u);
    if (!blob) return SSCM_ENOMEM;
    sscm_svec_write_header_and_dict(blob, n_rows, U, dict_bits, P);

#ifdef __CPROVER__
    if (n_rows <= 8ULL) {
#ifndef SSCM_CBMC_COVER_PASS
        __CPROVER_assert(P->mode <= SSCM_SVEC_FIXED, "n_rows <= 8 never chooses DAC2/DAC3");
#endif
    }
#endif
    if (P->mode == SSCM_SVEC_FIXED) {
        sscm_svec_pack_fixed_range_u16(blob + P->lay.l0_off, codes, 0ULL, n_rows, P->b0);
    } else if (n_rows > 8ULL && P->mode == SSCM_SVEC_DAC2) {
        uint16_t *esc1 = (uint16_t *)malloc(sizeof(uint16_t) * (size_t)(P->n1 > 0ULL ? P->n1 : 1ULL));
        if (!esc1) { free(blob); return SSCM_ENOMEM; }
        uint64_t got1 = sscm_svec_pack_dac_u16(blob + P->lay.l0_off, blob + P->lay.rk0_off, codes, n_rows, P->b0, esc1);
        if (got1 != P->n1) { free(esc1); free(blob); return SSCM_ECORRUPT; }
        sscm_svec_pack_fixed_range_u16(blob + P->lay.l1_off, esc1, 0ULL, P->n1, P->b1);
        free(esc1);
    } else if (n_rows > 8ULL && P->mode == SSCM_SVEC_DAC3) {
        uint16_t *esc1 = (uint16_t *)malloc(sizeof(uint16_t) * (size_t)(P->n1 > 0ULL ? P->n1 : 1ULL));
        uint16_t *esc2 = (uint16_t *)malloc(sizeof(uint16_t) * (size_t)(P->n2 > 0ULL ? P->n2 : 1ULL));
        if (!esc1 || !esc2) { free(esc1); free(esc2); free(blob); return SSCM_ENOMEM; }
        uint64_t got1 = sscm_svec_pack_dac_u16(blob + P->lay.l0_off, blob + P->lay.rk0_off, codes, n_rows, P->b0, esc1);
        uint64_t got2 = sscm_svec_pack_dac_u16(blob + P->lay.l1_off, blob + P->lay.rk1_off, esc1, P->n1, P->b1, esc2);
        free(esc1);
        if (got1 != P->n1 || got2 != P->n2) { free(esc2); free(blob); return SSCM_ECORRUPT; }
        sscm_svec_pack_fixed_range_u16(blob + P->lay.l2_off, esc2, 0ULL, P->n2, P->b2);
        free(esc2);
    }

    *out_blob = blob;
    *out_len = tot;
    return SSCM_OK;
}

/* Dynamic SplitMix64 open-addressing hash table for frequency-sorted dictionary discovery */
typedef struct {
    int32_t *slots;   /* [cap], -1 = empty, else index in 0..n_uniq-1 */
    uint64_t *keys;   /* [kcap] */
    uint64_t *counts; /* [kcap] */
    uint32_t cap;
    uint32_t n_uniq;
    uint32_t max_u;
} sscm_svec_ht;

#ifndef SSCM_SVEC_HT_INIT_CAP
#define SSCM_SVEC_HT_INIT_CAP 2048u
#endif
#ifndef SSCM_SVEC_HT_W_INIT_CAP
#define SSCM_SVEC_HT_W_INIT_CAP 512u
#endif
#ifndef SSCM_SVEC_HT_G_INIT_CAP
#define SSCM_SVEC_HT_G_INIT_CAP 1024u
#endif
#ifndef SSCM_SVEC_GCAP_INIT
#define SSCM_SVEC_GCAP_INIT 256u
#endif

static inline int sscm_svec_ht_init(sscm_svec_ht *ht, uint32_t init_cap, uint32_t max_u) {
    *ht = (sscm_svec_ht){0};
    ht->cap = init_cap;
    ht->max_u = max_u;
    uint32_t kcap = (init_cap / 2u < max_u + 1u) ? (init_cap / 2u) : (max_u + 1u);
    if (kcap < 16u) kcap = 16u;
    ht->slots = (int32_t *)malloc(sizeof(int32_t) * (size_t)init_cap);
    ht->keys = (uint64_t *)malloc(sizeof(uint64_t) * (size_t)kcap);
    ht->counts = (uint64_t *)malloc(sizeof(uint64_t) * (size_t)kcap);
    if (!ht->slots || !ht->keys || !ht->counts) {
        free(ht->slots); free(ht->keys); free(ht->counts);
        *ht = (sscm_svec_ht){0};
        return SSCM_ENOMEM;
    }
    for (uint32_t i = 0u; i < init_cap; i++) ht->slots[i] = -1;
    return SSCM_OK;
}

static inline void sscm_svec_ht_free(sscm_svec_ht *ht) {
    free(ht->slots);
    free(ht->keys);
    free(ht->counts);
    *ht = (sscm_svec_ht){0};
}

static inline int sscm_svec_ht_grow(sscm_svec_ht *ht) {
    uint32_t new_cap = ht->cap * 4u;
    if (new_cap > 262144u) new_cap = 262144u;
    uint32_t new_kcap = (new_cap / 2u < ht->max_u + 1u) ? (new_cap / 2u) : (ht->max_u + 1u);
    int32_t *ns = (int32_t *)malloc(sizeof(int32_t) * (size_t)new_cap);
#ifdef __CPROVER__
    uint64_t *nk = (uint64_t *)malloc(sizeof(uint64_t) * (size_t)new_kcap);
    uint64_t *nc = (uint64_t *)malloc(sizeof(uint64_t) * (size_t)new_kcap);
    if (!ns || !nk || !nc) { free(ns); free(nk); free(nc); return SSCM_ENOMEM; }
    for (uint32_t u = 0u; u < ht->n_uniq; u++) {
        nk[u] = ht->keys[u];
        nc[u] = ht->counts[u];
    }
    free(ht->keys);
    free(ht->counts);
    ht->keys = nk;
    ht->counts = nc;
#else
    uint64_t *nk = (uint64_t *)realloc(ht->keys, sizeof(uint64_t) * (size_t)new_kcap);
    if (!nk) { free(ns); return SSCM_ENOMEM; }
    ht->keys = nk;
    uint64_t *nc = (uint64_t *)realloc(ht->counts, sizeof(uint64_t) * (size_t)new_kcap);
    if (!nc || !ns) { free(ns); ht->counts = nc ? nc : ht->counts; return SSCM_ENOMEM; }
    ht->counts = nc;
#endif
    for (uint32_t i = 0u; i < new_cap; i++) ns[i] = -1;
    uint32_t mask = new_cap - 1u;
    for (uint32_t u = 0u; u < ht->n_uniq; u++) {
        uint32_t p = (uint32_t)sscm_mix64_svec(ht->keys[u]) & mask;
        while (ns[p] >= 0) p = (p + 1u) & mask;
        ns[p] = (int32_t)u;
    }
    free(ht->slots);
    ht->slots = ns;
    ht->cap = new_cap;
    return SSCM_OK;
}

SSCM_INLINE int32_t sscm_svec_ht_add(sscm_svec_ht *ht, uint64_t key, uint64_t add_cnt) {
    uint32_t mask = ht->cap - 1u;
    uint32_t p = (uint32_t)sscm_mix64_svec(key) & mask;
    for (;;) {
        int32_t id = ht->slots[p];
        if (id < 0) break;
        if (ht->keys[id] == key) {
            ht->counts[id] += add_cnt;
            return id;
        }
        p = (p + 1u) & mask;
    }
    if (ht->n_uniq >= ht->max_u) return -1;
    uint32_t kcap = (ht->cap / 2u < ht->max_u + 1u) ? (ht->cap / 2u) : (ht->max_u + 1u);
    if (kcap < 16u) kcap = 16u;
    if (ht->n_uniq >= kcap || (ht->n_uniq + 1u) * 2u > ht->cap) {
        if (sscm_svec_ht_grow(ht) != SSCM_OK) return SSCM_ENOMEM;
        mask = ht->cap - 1u;
        p = (uint32_t)sscm_mix64_svec(key) & mask;
        while (ht->slots[p] >= 0) p = (p + 1u) & mask;
    }
    int32_t nid = (int32_t)ht->n_uniq++;
    ht->slots[p] = nid;
    ht->keys[nid] = key;
    ht->counts[nid] = add_cnt;
    return nid;
}

typedef struct {
    const uint8_t *in_bytes;
    int64_t N;
    int32_t n_workers;
    uint32_t max_u;
    sscm_svec_ht *w_hts;
    atomic_i32 abort_flag;
} sscm_svec_p1_ctx;

SSCM_UNUSED static void sscm_svec_p1_item(void *vctx, int64_t item, sscm_scratch *sc) {
    sscm_svec_p1_ctx *ctx = (sscm_svec_p1_ctx *)vctx;
    int64_t w = item;
    int64_t r0 = (ctx->N * w) / ctx->n_workers;
    int64_t r1 = (ctx->N * (w + 1)) / ctx->n_workers;
    sscm_svec_ht *ht = &ctx->w_hts[w];
    if (sscm_svec_ht_init(ht, SSCM_SVEC_HT_W_INIT_CAP, ctx->max_u) != SSCM_OK) {
        atomic_claim32(&ctx->abort_flag, SSCM_ENOMEM);
        return;
    }
    const uint8_t *in_b = ctx->in_bytes;
    for (int64_t r = r0; r < r1; r++) {
        if ((r & 4095) == 0) {
            if (atomic_get32(&ctx->abort_flag) != 0 || sscm_job_stop_often(sc)) return;
        }
        int32_t id = sscm_svec_ht_add(ht, load_u64_le(in_b + (size_t)r * 8u), 1u);
        if (id < 0) {
            atomic_claim32(&ctx->abort_flag, (id == -1) ? 1 : SSCM_ENOMEM);
            return;
        }
    }
}

typedef struct {
    const uint8_t *in_bytes;
    int64_t N;
    int64_t chunk_rows; /* multiple of 256 */
    const int32_t *g_slots;
    const uint64_t *g_keys;
    uint32_t g_mask;
    const sscm_svec_plan *P;
    uint8_t *blob;
    uint16_t **w_esc1;
    uint64_t *w_n1;
    atomic_i32 err_rc;
} sscm_svec_p2_ctx;

SSCM_UNUSED static void sscm_svec_p2_item(void *vctx, int64_t item, sscm_scratch *sc) {
    sscm_svec_p2_ctx *ctx = (sscm_svec_p2_ctx *)vctx;
    int64_t r0 = item * ctx->chunk_rows;
    if (r0 >= ctx->N) return;
    int64_t r1 = r0 + ctx->chunk_rows;
    if (r1 > ctx->N) r1 = ctx->N;

    const uint8_t *in_b = ctx->in_bytes;
    const int32_t *gs = ctx->g_slots;
    const uint64_t *gk = ctx->g_keys;
    uint32_t gmask = ctx->g_mask;
    const sscm_svec_plan *P = ctx->P;
    uint8_t *l0_ptr = ctx->blob + P->lay.l0_off;

    if (P->mode == SSCM_SVEC_FIXED) {
        unsigned k = P->b0;
        if (k == 8u) {
            uint8_t *dst = l0_ptr + r0;
            for (int64_t r = r0; r < r1; r++) {
                if ((r & 16383) == 0 && sscm_job_stop_often(sc)) return;
                uint64_t key = load_u64_le(in_b + (size_t)r * 8u);
                uint32_t p = (uint32_t)sscm_mix64_svec(key) & gmask;
                while (gk[gs[p]] != key) p = (p + 1u) & gmask;
                dst[r - r0] = (uint8_t)gs[p];
            }
            return;
        }
        if (k == 16u) {
            uint8_t *dst = l0_ptr + ((uint64_t)r0 << 1);
            for (int64_t r = r0; r < r1; r++) {
                if ((r & 16383) == 0 && sscm_job_stop_often(sc)) return;
                uint64_t key = load_u64_le(in_b + (size_t)r * 8u);
                uint32_t p = (uint32_t)sscm_mix64_svec(key) & gmask;
                while (gk[gs[p]] != key) p = (p + 1u) & gmask;
                store_u16_le(dst + ((uint64_t)(r - r0) << 1), (uint16_t)gs[p]);
            }
            return;
        }
        uint8_t *out_p = l0_ptr + (((uint64_t)r0 * (uint64_t)k) >> 3);
        uint64_t bit_acc = 0ULL;
        unsigned bit_cnt = 0u;
        for (int64_t r = r0; r < r1; r++) {
            if ((r & 16383) == 0 && sscm_job_stop_often(sc)) return;
            uint64_t key = load_u64_le(in_b + (size_t)r * 8u);
            uint32_t p = (uint32_t)sscm_mix64_svec(key) & gmask;
            while (gk[gs[p]] != key) p = (p + 1u) & gmask;
            uint64_t v = (uint64_t)(uint32_t)gs[p];
            bit_acc |= (v << bit_cnt);
            if (bit_cnt + k >= 64u) {
                store_u64_le(out_p, bit_acc);
                out_p += 8u;
                unsigned rem = 64u - bit_cnt;
                bit_acc = (rem < 64u) ? (v >> rem) : 0ULL;
                bit_cnt = (bit_cnt + k) - 64u;
            } else {
                bit_cnt += k;
            }
        }
        if (bit_cnt > 0u) store_u64_le(out_p, bit_acc);
        return;
    }

    /* DAC2 / DAC3 parallel Level-0 + local superblock rank + per-worker escape vector */
    unsigned b0 = P->b0;
    unsigned b_sh = sscm_svec_b_shift(b0);
    unsigned w_sh = 6u - b_sh;
    unsigned lanes = 1u << w_sh;
    uint32_t esc0 = (1u << b0) - 1u;
    uint8_t *rk0_ptr = ctx->blob + P->lay.rk0_off;

    uint64_t wi_start = (uint64_t)r0 >> w_sh;
    uint64_t wi_end = ((uint64_t)r1 * (uint64_t)b0 + 63ULL) >> 6;
    uint64_t s_start = wi_start >> 2;
    uint64_t s_end = (wi_end + 3ULL) >> 2;

    size_t esc_cap = 1024u;
    uint16_t *esc_buf = (uint16_t *)malloc(sizeof(uint16_t) * esc_cap);
    if (!esc_buf) {
        atomic_claim32(&ctx->err_rc, SSCM_ENOMEM);
        return;
    }
    uint64_t local_esc = 0ULL;

    for (uint64_t s = s_start; s < s_end; s++) {
        if ((s & 255ULL) == 0ULL && (atomic_get32(&ctx->err_rc) != 0 || sscm_job_stop_often(sc))) {
            free(esc_buf);
            return;
        }
        if (local_esc + 256ULL > esc_cap) {
            size_t new_cap = esc_cap * 2u;
            uint16_t *nbuf = (uint16_t *)realloc(esc_buf, sizeof(uint16_t) * new_cap);
            if (!nbuf) {
                free(esc_buf);
                atomic_claim32(&ctx->err_rc, SSCM_ENOMEM);
                return;
            }
            esc_buf = nbuf;
            esc_cap = new_cap;
        }
        uint32_t lo32 = (uint32_t)local_esc;
        uint32_t hi_b[4] = {0u, 0u, 0u, 0u};
        uint32_t sub = 0u;
        for (unsigned j = 0u; j < 4u; j++) {
            uint64_t wi = (s << 2) + (uint64_t)j;
            hi_b[j] = sub;
            if (wi >= wi_end) continue;
            uint64_t base_r = wi << w_sh;
            unsigned cnt = ((uint64_t)r1 - base_r < lanes) ? (unsigned)((uint64_t)r1 - base_r) : lanes;
            uint64_t w = 0ULL;
            uint32_t w_esc = 0u;
            for (unsigned q = 0u; q < cnt; q++) {
                uint64_t key = load_u64_le(in_b + (size_t)(base_r + q) * 8u);
                uint32_t p = (uint32_t)sscm_mix64_svec(key) & gmask;
                while (gk[gs[p]] != key) p = (p + 1u) & gmask;
                uint32_t c = (uint32_t)gs[p];
                if (c < esc0) {
                    w |= (uint64_t)c << (q << b_sh);
                } else {
                    w |= (uint64_t)esc0 << (q << b_sh);
                    esc_buf[local_esc + w_esc] = (uint16_t)(c - esc0);
                    w_esc++;
                }
            }
            store_u64_le(l0_ptr + (wi << 3), w);
            sub += w_esc;
            local_esc += (uint64_t)w_esc;
        }
        uint64_t rke = (uint64_t)lo32 | ((uint64_t)hi_b[1] << 40) |
                       ((uint64_t)hi_b[2] << 48) | ((uint64_t)hi_b[3] << 56);
        store_u64_le(rk0_ptr + (s << 3), rke);
    }

    ctx->w_esc1[item] = esc_buf;
    ctx->w_n1[item] = local_esc;
}

/* Encode `in_bytes` (`N` IEEE-754 `float64`s) into a self-contained `SSCMSV01` buffer iff
   `best_total_bytes <= (N * 8 * 3) / 4` (or unconditionally when `skip_ratio_check != 0`).
   Overrides (`0` = production defaults): `chunk_thresh_override`, `min_rows_override`, `skip_ratio_check`. */
SSCM_UNUSED static int sscm_encode_svec_f64_ex(
    const uint8_t *in_bytes, int64_t N, int nthreads,
    int64_t chunk_thresh_override, int min_rows_override, int skip_ratio_check,
    uint8_t **out_blob, size_t *out_len
) {
    *out_blob = NULL;
    *out_len = 0u;
    int64_t min_rows = (min_rows_override > 0) ? (int64_t)min_rows_override : 32;
    if (N < min_rows) return SSCM_OK;

    uint32_t max_u = skip_ratio_check
                         ? (uint32_t)(N < 65535 ? N : 65535)
                         : (uint32_t)((N / 2 < 65535) ? (N / 2) : 65535);
    if (max_u < 1u) max_u = 1u;

    /* Stack-only birthday-paradox pre-screen (~1.5-3 us bailout on continuous float64 arrays) */
    if (!skip_ratio_check && N >= 131072) {
        int16_t p_slots[4096];
        uint64_t p_keys[2048];
        for (int i = 0; i < 4096; i++) p_slots[i] = -1;
        int n_dist = 0;
        int64_t step = N >> 11;
        for (int i = 0; i < 2048; i++) {
            uint64_t k = load_u64_le(in_bytes + (size_t)((int64_t)i * step) * 8u);
            uint32_t p = (uint32_t)sscm_mix64_svec(k) & 4095u;
            int found = 0;
            while (p_slots[p] >= 0) {
                if (p_keys[p_slots[p]] == k) { found = 1; break; }
                p = (p + 1u) & 4095u;
            }
            if (!found) {
                p_slots[p] = (int16_t)n_dist;
                p_keys[n_dist++] = k;
            }
        }
        if (2048 - n_dist <= 6) return SSCM_OK;
    } else if (!skip_ratio_check && N >= 8192) {
        int16_t p_slots[1024];
        uint64_t p_keys[512];
        for (int i = 0; i < 1024; i++) p_slots[i] = -1;
        int n_dist = 0;
        int64_t step = N >> 9;
        for (int i = 0; i < 512; i++) {
            uint64_t k = load_u64_le(in_bytes + (size_t)((int64_t)i * step) * 8u);
            uint32_t p = (uint32_t)sscm_mix64_svec(k) & 1023u;
            int found = 0;
            while (p_slots[p] >= 0) {
                if (p_keys[p_slots[p]] == k) { found = 1; break; }
                p = (p + 1u) & 1023u;
            }
            if (!found) {
                p_slots[p] = (int16_t)n_dist;
                p_keys[n_dist++] = k;
            }
        }
        if (512 - n_dist <= 3) return SSCM_OK;
    }

    uint64_t threshold_bytes = skip_ratio_check ? ~0ULL : (((uint64_t)N * 8ULL * 3ULL) / 4ULL);
    int64_t path_b_thresh = (chunk_thresh_override > 0) ? chunk_thresh_override : 262144;

    /* Path A: Single-threaded for N < path_b_thresh or nthreads <= 1 */
    if (N < path_b_thresh || nthreads <= 1) {
        sscm_svec_ht ht;
        uint16_t *raw_ids = (uint16_t *)malloc(sizeof(uint16_t) * (size_t)N);
        if (!raw_ids || sscm_svec_ht_init(&ht, SSCM_SVEC_HT_INIT_CAP, max_u) != SSCM_OK) {
            free(raw_ids);
            sscm_svec_ht_free(&ht);
            return SSCM_ENOMEM;
        }
        int compressible = 1;
        int rc = SSCM_OK;
        for (int64_t r = 0; r < N; r++) {
            int32_t id = sscm_svec_ht_add(&ht, load_u64_le(in_bytes + (size_t)r * 8u), 1u);
            if (id < 0) {
                if (id == -1) compressible = 0;
                else rc = SSCM_ENOMEM;
                break;
            }
            raw_ids[r] = (uint16_t)id;
        }
        if (rc == SSCM_OK && compressible) {
            uint32_t U = ht.n_uniq;
            sscm_svec_dict_entry *ents = (sscm_svec_dict_entry *)malloc(sizeof(sscm_svec_dict_entry) * (size_t)U);
            uint64_t *suf = (uint64_t *)malloc(sizeof(uint64_t) * (size_t)(U + 1u));
            uint64_t *dict_bits = (uint64_t *)malloc(sizeof(uint64_t) * (size_t)U);
            uint16_t *remap = (uint16_t *)malloc(sizeof(uint16_t) * (size_t)U);
            if (!ents || !suf || !dict_bits || !remap) {
                rc = SSCM_ENOMEM;
            } else {
                for (uint32_t u = 0u; u < U; u++) {
                    ents[u].bits = ht.keys[u];
                    ents[u].count = ht.counts[u];
                }
                sscm_svec_sort_dict_entries(ents, (size_t)U);
                suf[U] = 0ULL;
                for (uint32_t c = U; c > 0u; c--) suf[c - 1u] = suf[c] + ents[c - 1u].count;

                sscm_svec_plan P;
                sscm_svec_choose_plan((uint64_t)N, U, suf, &P);
                if (P.lay.total_bytes <= threshold_bytes) {
                    uint32_t mask = ht.cap - 1u;
                    for (uint32_t nc = 0u; nc < U; nc++) {
                        uint64_t k = ents[nc].bits;
                        dict_bits[nc] = k;
                        uint32_t p = (uint32_t)sscm_mix64_svec(k) & mask;
                        while (ht.keys[ht.slots[p]] != k) p = (p + 1u) & mask;
                        remap[ht.slots[p]] = (uint16_t)nc;
                    }
                    if (P.mode != SSCM_SVEC_CONST) {
                        for (int64_t r = 0; r < N; r++) raw_ids[r] = remap[raw_ids[r]];
                    }
                    rc = sscm_svec_pack_from_u16_codes(dict_bits, U, raw_ids, (uint64_t)N, &P, out_blob, out_len);
                }
            }
            free(ents);
            free(suf);
            free(dict_bits);
            free(remap);
        }
        sscm_svec_ht_free(&ht);
        free(raw_ids);
        return rc;
    }

    /* Path B: Multi-threaded discovery + parallel SSCMSV01 packing */
    int32_t W = nthreads > 32 ? 32 : nthreads;
    int64_t min_p1_per_w = (chunk_thresh_override > 0) ? chunk_thresh_override : 65536;
    if (min_p1_per_w < 1) min_p1_per_w = 1;
    if (N / W < min_p1_per_w) W = (int32_t)(N / min_p1_per_w);
    if (W < 1) W = 1;

    sscm_svec_ht *w_hts = (sscm_svec_ht *)calloc((size_t)W, sizeof(sscm_svec_ht));
    if (!w_hts) return SSCM_ENOMEM;

    sscm_svec_p1_ctx p1 = {in_bytes, N, W, max_u, w_hts, 0};
    int prc = sscm_parallel_for(W, nthreads, sscm_svec_p1_item, &p1, NULL);
    int32_t ab = atomic_get32(&p1.abort_flag);
    int compressible = 1;
    int rc = SSCM_OK;
    if (ab == 1) compressible = 0;
    else if (ab != 0) rc = ab;
    else if (prc != SSCM_OK) rc = prc;

    sscm_svec_ht g_ht = {0};
    if (rc == SSCM_OK && compressible) {
        if (sscm_svec_ht_init(&g_ht, SSCM_SVEC_HT_G_INIT_CAP, max_u) != SSCM_OK) {
            rc = SSCM_ENOMEM;
        } else {
            for (int32_t w = 0; w < W && rc == SSCM_OK && compressible; w++) {
                for (uint32_t u = 0u; u < w_hts[w].n_uniq; u++) {
                    int32_t id = sscm_svec_ht_add(&g_ht, w_hts[w].keys[u], w_hts[w].counts[u]);
                    if (id < 0) {
                        if (id == -1) compressible = 0;
                        else rc = SSCM_ENOMEM;
                        break;
                    }
                }
            }
        }
    }
    for (int32_t w = 0; w < W; w++) sscm_svec_ht_free(&w_hts[w]);
    free(w_hts);

    if (rc != SSCM_OK || !compressible) {
        sscm_svec_ht_free(&g_ht);
        return rc;
    }

    uint32_t U = g_ht.n_uniq;
    sscm_svec_dict_entry *ents = (sscm_svec_dict_entry *)malloc(sizeof(sscm_svec_dict_entry) * (size_t)U);
    uint64_t *suf = (uint64_t *)malloc(sizeof(uint64_t) * (size_t)(U + 1u));
    uint64_t *dict_bits = (uint64_t *)malloc(sizeof(uint64_t) * (size_t)U);
    if (!ents || !suf || !dict_bits) {
        free(ents); free(suf); free(dict_bits);
        sscm_svec_ht_free(&g_ht);
        return SSCM_ENOMEM;
    }
    for (uint32_t u = 0u; u < U; u++) {
        ents[u].bits = g_ht.keys[u];
        ents[u].count = g_ht.counts[u];
    }
    sscm_svec_ht_free(&g_ht);

    sscm_svec_sort_dict_entries(ents, (size_t)U);
    suf[U] = 0ULL;
    for (uint32_t c = U; c > 0u; c--) suf[c - 1u] = suf[c] + ents[c - 1u].count;

    sscm_svec_plan P;
    sscm_svec_choose_plan((uint64_t)N, U, suf, &P);
    free(suf);

    if (P.lay.total_bytes > threshold_bytes) {
        free(ents);
        free(dict_bits);
        return SSCM_OK;
    }

    for (uint32_t nc = 0u; nc < U; nc++) dict_bits[nc] = ents[nc].bits;
    free(ents);

    if (P.mode == SSCM_SVEC_CONST) {
        size_t tot = (size_t)P.lay.total_bytes;
        uint8_t *blob = (uint8_t *)calloc(tot, 1u);
        if (!blob) { free(dict_bits); return SSCM_ENOMEM; }
        sscm_svec_write_header_and_dict(blob, (uint64_t)N, 1u, dict_bits, &P);
        free(dict_bits);
        *out_blob = blob;
        *out_len = tot;
        return SSCM_OK;
    }

    uint32_t g_cap = SSCM_SVEC_GCAP_INIT;
    while (g_cap < U * 2u) g_cap <<= 1;
    int32_t *g_slots = (int32_t *)malloc(sizeof(int32_t) * (size_t)g_cap);
    size_t tot = (size_t)P.lay.total_bytes;
    uint8_t *blob = (uint8_t *)calloc(tot, 1u);
    if (!g_slots || !blob) {
        free(g_slots); free(blob); free(dict_bits);
        return SSCM_ENOMEM;
    }
    for (uint32_t i = 0u; i < g_cap; i++) g_slots[i] = -1;
    uint32_t g_mask = g_cap - 1u;
    for (uint32_t nc = 0u; nc < U; nc++) {
        uint64_t k = dict_bits[nc];
        uint32_t p = (uint32_t)sscm_mix64_svec(k) & g_mask;
        while (g_slots[p] >= 0) p = (p + 1u) & g_mask;
        g_slots[p] = (int32_t)nc;
    }
    sscm_svec_write_header_and_dict(blob, (uint64_t)N, U, dict_bits, &P);

    int64_t align_rows = (chunk_thresh_override > 0)
                             ? ((P.mode == SSCM_SVEC_FIXED) ? 64 : (int64_t)(256u / (unsigned)P.b0))
                             : 256;
    int64_t chunk_rows = (((N + W - 1) / W) + (align_rows - 1)) & ~(align_rows - 1);
    if (chunk_rows < align_rows) chunk_rows = align_rows;
    int64_t n_tasks = (N + chunk_rows - 1) / chunk_rows;

    uint16_t **w_esc1 = (uint16_t **)calloc((size_t)n_tasks, sizeof(uint16_t *));
    uint64_t *w_n1 = (uint64_t *)calloc((size_t)n_tasks, sizeof(uint64_t));
    if (!w_esc1 || !w_n1) {
        free(w_esc1); free(w_n1); free(g_slots); free(blob); free(dict_bits);
        return SSCM_ENOMEM;
    }

    sscm_svec_p2_ctx p2 = {in_bytes, N, chunk_rows, g_slots, dict_bits, g_mask, &P, blob, w_esc1, w_n1, 0};
    int prc2 = sscm_parallel_for(n_tasks, nthreads, sscm_svec_p2_item, &p2, NULL);
    free(g_slots);
    free(dict_bits);

    int32_t erc2 = atomic_get32(&p2.err_rc);
    if (erc2 != 0) rc = erc2;
    else if (prc2 != SSCM_OK) rc = prc2;

    if (rc == SSCM_OK && (P.mode == SSCM_SVEC_DAC2 || P.mode == SSCM_SVEC_DAC3)) {
        /* Adjust rk0 superblock lo32 offsets by per-worker escape prefix sums & merge esc1 */
        unsigned b0 = P.b0;
        unsigned w_sh = 6u - sscm_svec_b_shift(b0);
        uint8_t *rk0_ptr = blob + P.lay.rk0_off;
        uint16_t *all_esc1 = (uint16_t *)malloc(sizeof(uint16_t) * (size_t)(P.n1 > 0ULL ? P.n1 : 1ULL));
        if (!all_esc1) {
            rc = SSCM_ENOMEM;
        } else {
            uint64_t cum1 = 0ULL;
            for (int64_t t = 0; t < n_tasks; t++) {
                int64_t r0 = t * chunk_rows;
                if (r0 >= N) break;
                int64_t r1 = (r0 + chunk_rows < N) ? (r0 + chunk_rows) : N;
                uint64_t wi_start = (uint64_t)r0 >> w_sh;
                uint64_t wi_end = ((uint64_t)r1 * (uint64_t)b0 + 63ULL) >> 6;
                uint64_t s_start = wi_start >> 2;
                uint64_t s_end = (wi_end + 3ULL) >> 2;
                if (cum1 > 0ULL) {
                    uint64_t add_lo = (uint64_t)(uint32_t)cum1;
                    for (uint64_t s = s_start; s < s_end; s++) {
                        uint64_t rke = load_u64_le(rk0_ptr + (s << 3));
                        store_u64_le(rk0_ptr + (s << 3), rke + add_lo);
                    }
                }
                if (w_n1[t] > 0ULL) {
                    memcpy(all_esc1 + cum1, w_esc1[t], sizeof(uint16_t) * (size_t)w_n1[t]);
                    cum1 += w_n1[t];
                }
            }
            if (cum1 != P.n1) {
                rc = SSCM_ECORRUPT;
            } else if (P.mode == SSCM_SVEC_DAC2) {
                if (P.n1 > 0ULL) sscm_svec_pack_fixed_range_u16(blob + P.lay.l1_off, all_esc1, 0ULL, P.n1, P.b1);
            } else {
                uint16_t *esc2 = (uint16_t *)malloc(sizeof(uint16_t) * (size_t)(P.n2 > 0ULL ? P.n2 : 1ULL));
                if (!esc2) {
                    rc = SSCM_ENOMEM;
                } else {
                    uint64_t got2 = sscm_svec_pack_dac_u16(blob + P.lay.l1_off, blob + P.lay.rk1_off, all_esc1, P.n1, P.b1, esc2);
                    if (got2 != P.n2) rc = SSCM_ECORRUPT;
                    else if (P.n2 > 0ULL) sscm_svec_pack_fixed_range_u16(blob + P.lay.l2_off, esc2, 0ULL, P.n2, P.b2);
                    free(esc2);
                }
            }
            free(all_esc1);
        }
    }

    for (int64_t t = 0; t < n_tasks; t++) free(w_esc1[t]);
    free(w_esc1);
    free(w_n1);

    if (rc != SSCM_OK) {
        free(blob);
        return rc;
    }
    *out_blob = blob;
    *out_len = tot;
    return SSCM_OK;
}

SSCM_UNUSED static int sscm_encode_svec_f64(
    const uint8_t *in_bytes, int64_t N, int nthreads, uint8_t **out_blob, size_t *out_len
) {
    return sscm_encode_svec_f64_ex(in_bytes, N, nthreads, 0, 0, 0, out_blob, out_len);
}

/* ---------------------------------------------------------------- 4. Fast Materialize, Gather & Re-encode Helpers */

typedef struct {
    const sscm_svec *sv;
    const uint8_t *dict_bytes;
    double *out;
    int64_t view_len;
    int64_t block_rows; /* multiple of 64 */
} sscm_svec_mat_ctx;

SSCM_UNUSED static void sscm_svec_mat_item(void *vctx, int64_t blk, sscm_scratch *sc) {
    (void)sc;
    const sscm_svec_mat_ctx *ctx = (const sscm_svec_mat_ctx *)vctx;
    const sscm_svec *sv = ctx->sv;
    const uint8_t *db = ctx->dict_bytes;
    int64_t r0 = blk * ctx->block_rows;
    int64_t n_rows = ctx->view_len;
    int64_t r1 = (r0 + ctx->block_rows < n_rows) ? (r0 + ctx->block_rows) : n_rows;
    double *dst = ctx->out;

    if (sv->mode == SSCM_SVEC_CONST) {
        double v0;
        memcpy(&v0, db, sizeof(v0));
        for (int64_t r = r0; r < r1; r++) dst[r] = v0;
        return;
    }
    uint16_t codes[64];
    for (int64_t cb = r0; cb < r1; cb += 64) {
        int nb = (int)((r1 - cb < 64) ? (r1 - cb) : 64);
        sscm_svec_get_block64(sv, cb, nb, codes);
        for (int i = 0; i < nb; i++) {
            double v;
            memcpy(&v, db + (size_t)codes[i] * 8u, sizeof(v));
            dst[cb + i] = v;
        }
    }
}

SSCM_UNUSED static int sscm_svec_view_to_f64(
    const sscm_svec *sv, const uint8_t *dict_bytes, int64_t view_len, int nthreads, double *out
) {
    if (view_len <= 0) return SSCM_OK;
    const uint8_t *db = dict_bytes ? dict_bytes : sv->dict_bytes;
    if (view_len < 65536 || nthreads <= 1) {
        sscm_svec_mat_ctx ctx = {sv, db, out, view_len, (view_len + 63) & ~(int64_t)63};
        sscm_svec_mat_item(&ctx, 0, NULL);
        return SSCM_OK;
    }
    int nt = nthreads > SSCM_MAXT ? SSCM_MAXT : nthreads;
    int64_t block_rows = (((view_len + (int64_t)nt * 4 - 1) / ((int64_t)nt * 4)) + 63) & ~(int64_t)63;
    if (block_rows < 4096) block_rows = 4096;
    int64_t n_blocks = (view_len + block_rows - 1) / block_rows;
    sscm_svec_mat_ctx ctx = {sv, db, out, view_len, block_rows};
    sscm_scratch_spec spec = {0u, 0u};
    return sscm_parallel_for(n_blocks, nt, sscm_svec_mat_item, &ctx, &spec);
}

SSCM_UNUSED static int sscm_svec_to_f64(const sscm_svec *sv, int nthreads, double *out) {
    return sscm_svec_view_to_f64(sv, sv->dict_bytes, (int64_t)sv->n_rows, nthreads, out);
}

/* Re-encoder from known `(dict_bytes[U*8], U, codes[0..m))` (`m >= 512`, or forced via `mode_override` in `{0, 1}`):
   - `mode_override == 0` (or `-1` with `m < U`): counts active codes and remaps in strictly `O(m)` time and `O(m)`
     space via an open-addressing hash table (never allocating `O(U)` `freq` or `remap` buffers!).
   - `mode_override == 1` (or `-1` with `m >= U`): uses direct `O(U)` array counting.
   - If `best_total_bytes <= (m * 8 * 3) / 4`, writes new `SSCMSV01` blob (`*out_is_svec = 1`),
     else materializes raw `float64[m]` (`*out_is_svec = 0`). */
SSCM_UNUSED static int sscm_svec_reencode_or_f64_from_codes_ex(
    const uint8_t *dict_bytes, uint32_t U, uint16_t *codes, int64_t m,
    int *out_is_svec, uint8_t **out_buf, size_t *out_len, int mode_override
) {
    *out_is_svec = 0;
    *out_buf = NULL;
    *out_len = 0u;
    if (mode_override < -1 || mode_override > 1) return SSCM_EINVAL;

    if (m <= 0 || U == 0u || (mode_override < 0 && m < 512)) {
        size_t nb = (size_t)(m > 0 ? m : 0) * 8u;
        uint8_t *fbuf = (uint8_t *)malloc(nb > 0u ? nb : 1u);
        if (!fbuf) return SSCM_ENOMEM;
        for (int64_t i = 0; i < m; i++) {
            uint32_t c = codes[i];
            uint64_t bits = (c < U) ? load_u64_le(dict_bytes + (size_t)c * 8u) : 0ULL;
            store_u64_le(fbuf + (size_t)i * 8u, bits);
        }
        *out_buf = fbuf;
        *out_len = nb;
        return SSCM_OK;
    }

    int use_hash = (mode_override < 0) ? ((uint64_t)m < (uint64_t)U) : (mode_override == 0);
    uint32_t max_new_u = (mode_override >= 0 && m < 512) ? 65535u : (uint32_t)(m / 2);
    uint64_t threshold_bytes = (mode_override >= 0 && m < 512) ? ~0ULL : (((uint64_t)m * 8ULL * 3ULL) / 4ULL);

    if (use_hash) {
        /* Strictly O(m) time & O(m) space active-code frequency counter & remapper (`m < U <= 65,536`). */
        uint32_t cap = (mode_override >= 0 && m < 512) ? 16u : 1024u;
        while ((uint64_t)cap < (uint64_t)m * 2ULL) cap <<= 1;
        uint32_t mask = cap - 1u;
        int32_t *ht_slot = (int32_t *)malloc(sizeof(int32_t) * (size_t)cap);
        sscm_svec_dict_entry *ents = (sscm_svec_dict_entry *)malloc(sizeof(sscm_svec_dict_entry) * (size_t)m);
        uint16_t *pos_id = (uint16_t *)malloc(sizeof(uint16_t) * (size_t)m);
        if (!ht_slot || !ents || !pos_id) {
            free(ht_slot); free(ents); free(pos_id);
            return SSCM_ENOMEM;
        }
        memset(ht_slot, 0xFF, sizeof(int32_t) * (size_t)cap); /* -1 in all slots */

        uint32_t new_U = 0u;
        for (int64_t i = 0; i < m; i++) {
            uint32_t c = codes[i];
            if (c >= U) c = 0u;
            uint32_t p = ((c * 2654435761u) >> 12) & mask;
            for (;;) {
                int32_t id = ht_slot[p];
                if (id < 0) {
                    id = (int32_t)new_U++;
                    ht_slot[p] = id;
                    /* Pack `(oc << 32) | id` so `sscm_svec_dict_entry_cmp` tie-breaks identically by `oc`! */
                    ents[id].bits = ((uint64_t)c << 32) | (uint64_t)(uint32_t)id;
                    ents[id].count = 1ULL;
                    pos_id[i] = (uint16_t)id;
                    break;
                }
                if ((uint32_t)(ents[id].bits >> 32) == c) {
                    ents[id].count++;
                    pos_id[i] = (uint16_t)id;
                    break;
                }
                p = (p + 1u) & mask;
            }
        }
        free(ht_slot);

        if (new_U > 0u && new_U <= 65535u && new_U <= max_new_u) {
            uint64_t *suf = (uint64_t *)malloc(sizeof(uint64_t) * (size_t)(new_U + 1u));
            uint64_t *new_dict = (uint64_t *)malloc(sizeof(uint64_t) * (size_t)new_U);
            uint16_t *remap_id = (uint16_t *)malloc(sizeof(uint16_t) * (size_t)new_U);
            if (!suf || !new_dict || !remap_id) {
                free(suf); free(new_dict); free(remap_id); free(ents); free(pos_id);
                return SSCM_ENOMEM;
            }
            sscm_svec_sort_dict_entries(ents, (size_t)new_U);
            suf[new_U] = 0ULL;
            for (uint32_t nc = new_U; nc > 0u; nc--) suf[nc - 1u] = suf[nc] + ents[nc - 1u].count;

            sscm_svec_plan P;
            sscm_svec_choose_plan((uint64_t)m, new_U, suf, &P);
            free(suf);

            if (P.lay.total_bytes <= threshold_bytes) {
                for (uint32_t nc = 0u; nc < new_U; nc++) {
                    uint32_t oc = (uint32_t)(ents[nc].bits >> 32);
                    uint32_t orig_id = (uint32_t)ents[nc].bits;
                    new_dict[nc] = load_u64_le(dict_bytes + (size_t)oc * 8u);
                    remap_id[orig_id] = (uint16_t)nc;
                }
                free(ents);
                if (P.mode != SSCM_SVEC_CONST) {
                    for (int64_t i = 0; i < m; i++) {
                        codes[i] = remap_id[pos_id[i]];
                    }
                }
                free(remap_id);
                free(pos_id);
                int rc = sscm_svec_pack_from_u16_codes(new_dict, new_U, codes, (uint64_t)m, &P, out_buf, out_len);
                free(new_dict);
                if (rc == SSCM_OK) *out_is_svec = 1;
                return rc;
            }
            free(new_dict);
            free(remap_id);
        }
        free(ents);
        free(pos_id);

        size_t nb = (size_t)m * 8u;
        uint8_t *fbuf = (uint8_t *)malloc(nb);
        if (!fbuf) return SSCM_ENOMEM;
        for (int64_t i = 0; i < m; i++) {
            uint32_t c = codes[i];
            uint64_t bits = (c < U) ? load_u64_le(dict_bytes + (size_t)c * 8u) : 0ULL;
            store_u64_le(fbuf + (size_t)i * 8u, bits);
        }
        *out_buf = fbuf;
        *out_len = nb;
        return SSCM_OK;
    }

    uint64_t *freq = (uint64_t *)calloc((size_t)U, sizeof(uint64_t));
    if (!freq) return SSCM_ENOMEM;
    for (int64_t i = 0; i < m; i++) {
        uint32_t c = codes[i];
        if (c < U) freq[c]++;
        else freq[0]++;
    }

    /* Count active palette entries (`freq[c] > 0`, bounded by `U <= 65,536`). */
    uint32_t new_U = 0u;
    for (uint32_t c = 0u; c < U; c++) {
        if (freq[c] > 0ULL) new_U++;
    }
    if (new_U == 0u) new_U = 1u;

    if (new_U <= 65535u && new_U <= max_new_u) {
        sscm_svec_dict_entry *ents = (sscm_svec_dict_entry *)malloc(sizeof(sscm_svec_dict_entry) * (size_t)new_U);
        uint64_t *suf = (uint64_t *)malloc(sizeof(uint64_t) * (size_t)(new_U + 1u));
        uint64_t *new_dict = (uint64_t *)malloc(sizeof(uint64_t) * (size_t)new_U);
        uint16_t *remap = (uint16_t *)calloc((size_t)U, sizeof(uint16_t));
        if (!ents || !suf || !new_dict || !remap) {
            free(ents); free(suf); free(new_dict); free(remap); free(freq);
            return SSCM_ENOMEM;
        }
        /* Pack index into `ents` — sort by descending count, tie-breaking by original code `c` via `bits`. */
        uint32_t k = 0u;
        for (uint32_t c = 0u; c < U; c++) {
            if (freq[c] > 0ULL) {
                ents[k].bits = (uint64_t)c;
                ents[k].count = freq[c];
                k++;
            }
        }
        free(freq);
        sscm_svec_sort_dict_entries(ents, (size_t)new_U);
        suf[new_U] = 0ULL;
        for (uint32_t nc = new_U; nc > 0u; nc--) suf[nc - 1u] = suf[nc] + ents[nc - 1u].count;

        sscm_svec_plan P;
        sscm_svec_choose_plan((uint64_t)m, new_U, suf, &P);
        free(suf);

        if (P.lay.total_bytes <= threshold_bytes) {
            for (uint32_t nc = 0u; nc < new_U; nc++) {
                uint32_t oc = (uint32_t)ents[nc].bits;
                new_dict[nc] = load_u64_le(dict_bytes + (size_t)oc * 8u);
                remap[oc] = (uint16_t)nc;
            }
            free(ents);
            if (P.mode != SSCM_SVEC_CONST) {
                for (int64_t i = 0; i < m; i++) {
                    uint32_t c = codes[i];
                    codes[i] = (c < U) ? remap[c] : remap[0u];
                }
            }
            free(remap);
            int rc = sscm_svec_pack_from_u16_codes(new_dict, new_U, codes, (uint64_t)m, &P, out_buf, out_len);
            free(new_dict);
            if (rc == SSCM_OK) *out_is_svec = 1;
            return rc;
        }
        free(ents);
        free(new_dict);
        free(remap);
    } else {
        free(freq);
    }

    size_t nb = (size_t)m * 8u;
    uint8_t *fbuf = (uint8_t *)malloc(nb);
    if (!fbuf) return SSCM_ENOMEM;
    for (int64_t i = 0; i < m; i++) {
        uint32_t c = codes[i];
        uint64_t bits = (c < U) ? load_u64_le(dict_bytes + (size_t)c * 8u) : 0ULL;
        store_u64_le(fbuf + (size_t)i * 8u, bits);
    }
    *out_buf = fbuf;
    *out_len = nb;
    return SSCM_OK;
}

SSCM_UNUSED static int sscm_svec_reencode_or_f64_from_codes(
    const uint8_t *dict_bytes, uint32_t U, uint16_t *codes, int64_t m,
    int *out_is_svec, uint8_t **out_buf, size_t *out_len
) {
    return sscm_svec_reencode_or_f64_from_codes_ex(dict_bytes, U, codes, m, out_is_svec, out_buf, out_len, -1);
}

#endif /* SSCM_SVEC_H */
