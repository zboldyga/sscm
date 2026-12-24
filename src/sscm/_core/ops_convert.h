/* ops_convert.h: Canonical CSR (`sscm_to_csr`), CSC (`sscm_to_csc`), dense (`sscm_to_dense`),
   and padded token-batch (`sscm_pack_csr_tokens`) materializers. */
#ifndef SSCM_OPS_CONVERT_H
#define SSCM_OPS_CONVERT_H

static size_t sscm_kind_elem_size(int out_kind) {
    switch (out_kind) {
    case SSCM_OK_F64:
    case SSCM_OK_I64:
    case SSCM_OK_U64:
        return 8u;
    case SSCM_OK_F32:
    case SSCM_OK_I32:
    case SSCM_OK_U32:
        return 4u;
    case SSCM_OK_BOOL:
        return 1u;
    default:
        return 8u;
    }
}

/* ---------------------------------------------------------------- 1. CSR Conversion (`sscm_to_csr`) */

SSCM_INLINE uint32_t sscm_pack_f32_bits(float vf) {
    uint32_t b;
    memcpy(&b, &vf, sizeof(uint32_t));
    return b;
}

SSCM_INLINE uint32_t sscm_pack_u32_bits(uint32_t u, int out_kind) {
    if (out_kind == SSCM_OK_F32) return sscm_pack_f32_bits((float)u);
    if (out_kind == SSCM_OK_BOOL) return (uint32_t)(u != 0u);
    return u;
}

SSCM_INLINE uint32_t sscm_pack_val32_bits(double vd, int out_kind) {
    if (out_kind == SSCM_OK_F32) return sscm_pack_f32_bits((float)vd);
    if (out_kind == SSCM_OK_I32) return (uint32_t)(int32_t)(uint32_t)sscm_f64_to_u64_mod(vd);
    if (out_kind == SSCM_OK_U32) return (uint32_t)sscm_f64_to_u64_mod(vd);
    return (uint32_t)(vd != 0.0);
}

SSCM_INLINE uint64_t sscm_pack_u32_bits64(uint32_t u, int out_kind) {
    if (out_kind == SSCM_OK_F64) {
        double d = (double)u;
        uint64_t b;
        memcpy(&b, &d, sizeof(uint64_t));
        return b;
    }
    return (uint64_t)u;
}

SSCM_INLINE uint64_t sscm_pack_val64_bits(double vd, int out_kind) {
    if (out_kind == SSCM_OK_F64) {
        uint64_t b;
        memcpy(&b, &vd, sizeof(uint64_t));
        return b;
    }
    return sscm_f64_to_u64_mod(vd);
}

/* Sort `uint64_t` keys `((uint64_t)co << 32) | payload32` by high 32-bit `co`.
   Returns pointer (`a` or `tmp`) holding the final sorted run so callers never pay a redundant copy. */
SSCM_INLINE void sscm_csr_insertion_sort_u64(uint64_t *a, size_t n) {
    for (size_t i = 1u; i < n; i++) {
        uint64_t x = a[i];
        uint32_t xco = (uint32_t)(x >> 32);
        if (SSCM_LIKELY((uint32_t)(a[i - 1u] >> 32) <= xco)) continue;
        size_t j = i;
        do {
            a[j] = a[j - 1u];
            j--;
        } while (j > 0u && (uint32_t)(a[j - 1u] >> 32) > xco);
        a[j] = x;
    }
}

/* Fast O(n) single-pass merge when 2 monotone intra-tile runs exist (`a[0..run1_end)` + `a[run1_end..n)`). */
SSCM_UNUSED static const uint64_t *sscm_csr_merge2_u64(
    const uint64_t *a, uint64_t *tmp, size_t n, size_t run1_end
) {
    size_t i = 0u, j = run1_end, k = 0u;
    while (i < run1_end && j < n) {
        uint64_t xi = a[i], xj = a[j];
        if ((xi >> 32) <= (xj >> 32)) { tmp[k++] = xi; i++; }
        else { tmp[k++] = xj; j++; }
    }
    if (i < run1_end) memcpy(tmp + k, a + i, (run1_end - i) * sizeof(uint64_t));
    else if (j < n) memcpy(tmp + k, a + j, (n - j) * sizeof(uint64_t));
    return tmp;
}

#ifndef SSCM_RADIX_BITS
#define SSCM_RADIX_BITS 8u
#endif

SSCM_UNUSED static const uint64_t *sscm_csr_radix_u16_u64(
    uint64_t *a, uint64_t *tmp, size_t n, uint32_t max_co, int n_passes
) {
    if (n <= 1u) return a;
    uint64_t *src = a, *dst = tmp;
    const unsigned r_bkts = 1u << SSCM_RADIX_BITS;
    const unsigned r_mask = r_bkts - 1u;
    uint16_t cnt[1u << SSCM_RADIX_BITS];
    for (int p = 0; p < n_passes; p++) {
        unsigned sh = 32u + SSCM_RADIX_BITS * (unsigned)p;
        uint32_t hi_b = max_co >> (SSCM_RADIX_BITS * (unsigned)p);
        int nb = (hi_b < r_mask) ? ((int)hi_b + 1) : (int)r_bkts;
        if (nb <= 1) break;
        memset(cnt, 0, (size_t)nb * sizeof(uint16_t));
        for (size_t i = 0u; i < n; i++) cnt[(src[i] >> sh) & r_mask]++;
        if (cnt[(src[0] >> sh) & r_mask] == (uint16_t)n) continue;
        uint16_t off = 0u;
        for (int b = 0; b < nb; b++) {
            uint16_t c = cnt[b];
            cnt[b] = off;
            off = (uint16_t)(off + c);
        }
        for (size_t i = 0u; i < n; i++) dst[cnt[(src[i] >> sh) & r_mask]++] = src[i];
        uint64_t *sw = src; src = dst; dst = sw;
    }
    return src;
}

SSCM_UNUSED static const uint64_t *sscm_csr_radix_sz_u64(
    uint64_t *a, uint64_t *tmp, size_t n, uint32_t max_co, int n_passes
) {
    if (n <= 1u) return a;
    uint64_t *src = a, *dst = tmp;
    const unsigned r_bkts = 1u << SSCM_RADIX_BITS;
    const unsigned r_mask = r_bkts - 1u;
    size_t cnt[1u << SSCM_RADIX_BITS];
    for (int p = 0; p < n_passes; p++) {
        unsigned sh = 32u + SSCM_RADIX_BITS * (unsigned)p;
        uint32_t hi_b = max_co >> (SSCM_RADIX_BITS * (unsigned)p);
        int nb = (hi_b < r_mask) ? ((int)hi_b + 1) : (int)r_bkts;
        if (nb <= 1) break;
        memset(cnt, 0, (size_t)nb * sizeof(size_t));
        for (size_t i = 0u; i < n; i++) cnt[(src[i] >> sh) & r_mask]++;
        if (cnt[(src[0] >> sh) & r_mask] == n) continue;
        size_t off = 0u;
        for (int b = 0; b < nb; b++) {
            size_t c = cnt[b];
            cnt[b] = off;
            off += c;
        }
        for (size_t i = 0u; i < n; i++) dst[cnt[(src[i] >> sh) & r_mask]++] = src[i];
        uint64_t *sw = src; src = dst; dst = sw;
    }
    return src;
}

static const uint64_t *sscm_csr_sort_u64(
    uint64_t *a, uint64_t *tmp, size_t n, int n_runs, size_t run1_end, uint32_t max_co, int n_passes
) {
#ifdef __CPROVER__
    __CPROVER_assert(n <= 64u, "cbmc sscm_csr_sort_u64 n <= 64 (merge2 & radix proved == insertion in Suite 2)");
    sscm_csr_insertion_sort_u64(a, n);
    (void)tmp; (void)n_runs; (void)run1_end; (void)max_co; (void)n_passes;
    return a;
#endif
    if (n <= 64u) {
        sscm_csr_insertion_sort_u64(a, n);
        return a;
    }
    if (n_runs == 2 && run1_end > 0u && run1_end < n) {
        return sscm_csr_merge2_u64(a, tmp, n, run1_end);
    }
    if (n < 65535u) {
        return sscm_csr_radix_u16_u64(a, tmp, n, max_co, n_passes);
    }
    return sscm_csr_radix_sz_u64(a, tmp, n, max_co, n_passes);
}

SSCM_INLINE void sscm_csr_unpack_row(
    const uint64_t *SSCM_RESTRICT keys, const uint64_t *SSCM_RESTRICT vbuf64,
    size_t cnt, int sorted_orig, int use_pack32, int idx_i64, int out_kind,
    void *SSCM_RESTRICT dst_idx_base, void *SSCM_RESTRICT dst_dat_base, size_t dst_off
) {
    if (idx_i64) {
        int64_t *SSCM_RESTRICT oi = (int64_t *)dst_idx_base;
        for (size_t i = 0u; i < cnt; i++) oi[dst_off + i] = (int64_t)(int32_t)(keys[i] >> 32);
    } else {
        int32_t *SSCM_RESTRICT oi = (int32_t *)dst_idx_base;
        for (size_t i = 0u; i < cnt; i++) oi[dst_off + i] = (int32_t)(keys[i] >> 32);
    }
    if (use_pack32) {
        if (out_kind == SSCM_OK_BOOL) {
            uint8_t *SSCM_RESTRICT od = (uint8_t *)dst_dat_base;
            for (size_t i = 0u; i < cnt; i++) od[dst_off + i] = (uint8_t)keys[i];
        } else {
            uint32_t *SSCM_RESTRICT od = (uint32_t *)dst_dat_base;
            for (size_t i = 0u; i < cnt; i++) od[dst_off + i] = (uint32_t)keys[i];
        }
    } else if (sorted_orig) {
        uint64_t *SSCM_RESTRICT od = (uint64_t *)dst_dat_base;
        for (size_t i = 0u; i < cnt; i++) od[dst_off + i] = vbuf64[i];
    } else {
        uint64_t *SSCM_RESTRICT od = (uint64_t *)dst_dat_base;
        for (size_t i = 0u; i < cnt; i++) od[dst_off + i] = vbuf64[(uint32_t)keys[i]];
    }
}

SSCM_INLINE void sscm_csr_emit_ones(
    const int32_t *SSCM_RESTRICT co_base, uint32_t glo, const uint32_t *SSCM_RESTRICT ids, uint32_t n,
    int use_pack32, int mono_cols, uint32_t w1_b32, uint64_t w1_b64,
    uint64_t *SSCM_RESTRICT pbuf, uint64_t *SSCM_RESTRICT vbuf64,
    size_t *io_cnt, int32_t *io_prev_co, int *io_sorted, int *io_n_runs, size_t *io_run1_end
) {
    size_t cnt = *io_cnt, cnt0 = cnt;
    int32_t prev_co = *io_prev_co;
    int sorted = *io_sorted;
    if (use_pack32 && mono_cols) {
        if (ids) {
            for (uint32_t j = 0; j < n; j++) pbuf[cnt + j] = ((uint64_t)(uint32_t)co_base[glo + ids[j]] << 32) | (uint64_t)w1_b32;
        } else {
            for (uint32_t j = 0; j < n; j++) pbuf[cnt + j] = ((uint64_t)(uint32_t)co_base[glo + j] << 32) | (uint64_t)w1_b32;
        }
        cnt += n;
    } else if (use_pack32) {
        for (uint32_t j = 0; j < n; j++) {
            int32_t co = ids ? co_base[glo + ids[j]] : co_base[glo + j];
            if (co <= prev_co) { sorted = 0; *io_n_runs = 3; }
            prev_co = co;
            pbuf[cnt++] = ((uint64_t)(uint32_t)co << 32) | (uint64_t)w1_b32;
        }
    } else {
        for (uint32_t j = 0; j < n; j++) {
            int32_t co = ids ? co_base[glo + ids[j]] : co_base[glo + j];
            if (!mono_cols) { if (co <= prev_co) { sorted = 0; *io_n_runs = 3; } prev_co = co; }
            vbuf64[cnt] = w1_b64;
            pbuf[cnt] = ((uint64_t)(uint32_t)co << 32) | (uint32_t)cnt;
            cnt++;
        }
    }
    if (mono_cols && cnt > cnt0) {
        if ((int32_t)(pbuf[cnt0] >> 32) <= prev_co) {
            sorted = 0;
            if (*io_n_runs == 1) *io_run1_end = cnt0;
            if (*io_n_runs < 3) (*io_n_runs)++;
        }
        prev_co = (int32_t)(pbuf[cnt - 1u] >> 32);
    }
    *io_cnt = cnt;
    *io_prev_co = prev_co;
    *io_sorted = sorted;
}

/* Unified <=64-element CSR chunk evaluator & key packer shared across full tiles, subset tiles, and `tile_height > 1`.
   Always-inlined so `mono_chunk`, `use_pack32`, `is_raw`, and `fast_f32_lut` constant-fold into SIMD-packed loops! */
SSCM_INLINE void sscm_csr_emit_chunk(
    const sscm_view *V, sscm_row_lut *lut, int64_t ro,
    int filter_zero, int out_kind, int use_pack32, int row_uniform_one, int is_raw, int fast_f32_lut,
    const int32_t *SSCM_RESTRICT co_base, const uint32_t *SSCM_RESTRICT ids, const int32_t *SSCM_RESTRICT sids,
    uint32_t glo, const uint32_t *SSCM_RESTRICT vals, unsigned e, int mono_chunk,
    uint64_t *SSCM_RESTRICT pbuf, uint64_t *SSCM_RESTRICT vbuf64,
    size_t *io_cnt, int32_t *io_prev_co, int *io_sorted, int *io_n_runs, size_t *io_run1_end
) {
    int32_t co_tmp[64];
    const int32_t *SSCM_RESTRICT co_arr = co_base;
    if (ids) {
        for (unsigned j = 0; j < e; j++) co_tmp[j] = co_base[glo + ids[j]];
        co_arr = co_tmp;
    }

    size_t cnt = *io_cnt;
    const size_t cnt0 = cnt;
    int32_t prev_co = *io_prev_co;
    int sorted = *io_sorted;

    #define SSCM_EMIT_KV32(co_val, b32_val) do { \
        int32_t _co = (co_val); \
        uint32_t _b32 = (b32_val); \
        if (!mono_chunk) { if (_co <= prev_co) { sorted = 0; *io_n_runs = 3; } prev_co = _co; } \
        pbuf[cnt++] = ((uint64_t)(uint32_t)_co << 32) | (uint64_t)_b32; \
    } while (0)

    #define SSCM_EMIT_KV64(co_val, b64_val) do { \
        int32_t _co = (co_val); \
        uint64_t _b64 = (b64_val); \
        if (!mono_chunk) { if (_co <= prev_co) { sorted = 0; *io_n_runs = 3; } prev_co = _co; } \
        vbuf64[cnt] = _b64; \
        pbuf[cnt] = ((uint64_t)(uint32_t)_co << 32) | (uint32_t)cnt; \
        cnt++; \
    } while (0)

    if (row_uniform_one) {
        if (is_raw) {
            if (use_pack32 && mono_chunk && (out_kind == SSCM_OK_I32 || out_kind == SSCM_OK_U32)) {
                for (unsigned j = 0; j < e; j++) pbuf[cnt + j] = ((uint64_t)(uint32_t)co_arr[j] << 32) | (uint64_t)vals[j];
                cnt += e;
            } else if (use_pack32) {
                for (unsigned j = 0; j < e; j++) SSCM_EMIT_KV32(co_arr[j], sscm_pack_u32_bits(vals[j], out_kind));
            } else {
                for (unsigned j = 0; j < e; j++) SSCM_EMIT_KV64(co_arr[j], sscm_pack_u32_bits64(vals[j], out_kind));
            }
        } else if (fast_f32_lut) {
            float vf[64];
            sscm_eval_lut_chunk_f32(lut, V, vals, vf, e);
            if (!filter_zero && mono_chunk) {
                uint32_t vb[64];
                memcpy(vb, vf, (size_t)e * sizeof(uint32_t));
                for (unsigned j = 0; j < e; j++) pbuf[cnt + j] = ((uint64_t)(uint32_t)co_arr[j] << 32) | (uint64_t)vb[j];
                cnt += e;
            } else if (!filter_zero) {
                for (unsigned j = 0; j < e; j++) SSCM_EMIT_KV32(co_arr[j], sscm_pack_f32_bits(vf[j]));
            } else {
                for (unsigned j = 0; j < e; j++) {
                    if (vf[j] != 0.0f) SSCM_EMIT_KV32(co_arr[j], sscm_pack_f32_bits(vf[j]));
                }
            }
        } else {
            double vd[64];
            sscm_eval_lut_chunk_f64(lut, V, vals, vd, e);
            if (use_pack32) {
                for (unsigned j = 0; j < e; j++) {
                    if (!filter_zero || vd[j] != 0.0) SSCM_EMIT_KV32(co_arr[j], sscm_pack_val32_bits(vd[j], out_kind));
                }
            } else {
                for (unsigned j = 0; j < e; j++) {
                    if (!filter_zero || vd[j] != 0.0) SSCM_EMIT_KV64(co_arr[j], sscm_pack_val64_bits(vd[j], out_kind));
                }
            }
        }
    } else {
        double vd[64];
        sscm_eval_chunk_ex_f64(V, lut, ro, glo, ids, sids, vals, e, 1, vd);
        if (use_pack32) {
            for (unsigned j = 0; j < e; j++) {
                if (!filter_zero || vd[j] != 0.0) SSCM_EMIT_KV32(co_arr[j], sscm_pack_val32_bits(vd[j], out_kind));
            }
        } else {
            for (unsigned j = 0; j < e; j++) {
                if (!filter_zero || vd[j] != 0.0) SSCM_EMIT_KV64(co_arr[j], sscm_pack_val64_bits(vd[j], out_kind));
            }
        }
    }

    #undef SSCM_EMIT_KV32
    #undef SSCM_EMIT_KV64

    if (mono_chunk && cnt > cnt0) {
        if ((int32_t)(pbuf[cnt0] >> 32) <= prev_co) {
            sorted = 0;
            if (*io_n_runs == 1) *io_run1_end = cnt0;
            if (*io_n_runs < 3) (*io_n_runs)++;
        }
        prev_co = (int32_t)(pbuf[cnt - 1u] >> 32);
    }

    *io_cnt = cnt;
    *io_prev_co = prev_co;
    *io_sorted = sorted;
}

SSCM_INLINE void sscm_csr_emit_dup_entry(
    const sscm_view *V, sscm_row_lut *lut, int64_t ro, int32_t sid, uint32_t rx,
    int filter_zero, int out_kind, int use_pack32, int is_raw,
    uint64_t *SSCM_RESTRICT pbuf, uint64_t *SSCM_RESTRICT vbuf64,
    size_t *io_cnt, int32_t *io_prev_co, int *io_sorted, int *io_n_runs
) {
    int64_t d0 = V->col_dup_ptr[sid], d1 = V->col_dup_ptr[sid + 1];
    if (d1 <= d0) return;
    size_t cnt = *io_cnt;
    int32_t prev_co = *io_prev_co;
    int sorted = *io_sorted;

    if (is_raw) {
        uint32_t b32 = use_pack32 ? sscm_pack_u32_bits(rx, out_kind) : 0u;
        uint64_t b64 = use_pack32 ? 0ULL : sscm_pack_u32_bits64(rx, out_kind);
        for (int64_t d = d0; d < d1; d++) {
            int32_t co = V->col_dup_out[d];
            if (co <= prev_co) { sorted = 0; *io_n_runs = 3; }
            prev_co = co;
            if (use_pack32) pbuf[cnt++] = ((uint64_t)(uint32_t)co << 32) | (uint64_t)b32;
            else { vbuf64[cnt] = b64; pbuf[cnt] = ((uint64_t)(uint32_t)co << 32) | (uint32_t)cnt; cnt++; }
        }
    } else {
        for (int64_t d = d0; d < d1; d++) {
            int32_t co = V->col_dup_out[d];
            double vd = sscm_eval_entry(V, lut, ro, co, sid, rx);
            if (filter_zero && vd == 0.0) continue;
            if (co <= prev_co) { sorted = 0; *io_n_runs = 3; }
            prev_co = co;
            if (use_pack32) {
                pbuf[cnt++] = ((uint64_t)(uint32_t)co << 32) | (uint64_t)sscm_pack_val32_bits(vd, out_kind);
            } else {
                vbuf64[cnt] = sscm_pack_val64_bits(vd, out_kind);
                pbuf[cnt] = ((uint64_t)(uint32_t)co << 32) | (uint32_t)cnt;
                cnt++;
            }
        }
    }
    *io_cnt = cnt;
    *io_prev_co = prev_co;
    *io_sorted = sorted;
}

/* Decode one row (`tr == 1`) into `(pbuf, vbuf64)` without per-element capacity checks (`pbuf` has `>= row_ub` slots). */
static size_t sscm_csr_decode_row_b1(
    const sscm_store *St, const sscm_view *V, const sscm_mono_info *mono,
    int nz_only, int out_kind, int use_pack32, int row_uniform_one, int is_raw, int fast_f32_lut,
    sscm_scratch *sc, sscm_row_lut *lut, int64_t ro,
    const uint8_t *buf, sscm_rec *R, uint64_t mk,
    uint64_t *SSCM_RESTRICT pbuf, uint64_t *SSCM_RESTRICT vbuf64,
    int *out_sorted, int *out_n_runs, size_t *out_run1_end
) {
    if (mk && V->eval_mode == SSCM_EVAL_LUT) sscm_lut_init(lut, V, ro);
    int row_nz = (!nz_only) || (mk && sscm_row_is_strictly_nonzero_ex(V, mono, lut, ro));
    int filter_zero = nz_only && !row_nz;
    double w1_d = is_raw ? 1.0 : (mk ? lut->w1 : 0.0);
    int w1_nz = (!filter_zero || w1_d != 0.0);
    uint32_t w1_b32 = 0u;
    uint64_t w1_b64 = 0ULL;
    if (mk && row_uniform_one) {
        if (use_pack32) {
            w1_b32 = is_raw ? sscm_pack_u32_bits(1u, out_kind)
                            : (fast_f32_lut ? sscm_pack_f32_bits(lut->w1_f32)
                                            : sscm_pack_val32_bits(w1_d, out_kind));
        } else {
            w1_b64 = is_raw ? sscm_pack_u32_bits64(1u, out_kind) : sscm_pack_val64_bits(w1_d, out_kind);
        }
    }

    size_t cnt = 0u, run1_end = 0u;
    int sorted = 1, n_runs = 1;
    int32_t prev_co = -1;
    const int mono_cols = (int)V->is_monotone_cols;
    int32_t inl_co[64], inl_sid[64];
    uint32_t inl_v[64];
    unsigned inl_n = 0u;

    for (; mk; mk &= mk - 1ULL) {
        int s = ctz64(mk);
        uint32_t glo = (uint32_t)St->L.col_cuts[s];
        uint32_t U = sscm_tile_width(St, s);

        if (V->has_dup_cols) {
            uint32_t m = sscm_tile(buf, R, s, U, sc->ids, sc->vals, sc, NULL);
            for (uint32_t j = 0; j < m; j++) {
                sscm_csr_emit_dup_entry(V, lut, ro, (int32_t)(glo + sc->ids[j]), sc->vals[j],
                                        filter_zero, out_kind, use_pack32, is_raw,
                                        pbuf, vbuf64, &cnt, &prev_co, &sorted, &n_runs);
            }
            continue;
        }

        size_t vpos = 0u;
        uint32_t m = sscm_tile(buf, R, s, U, sc->ids, NULL, sc, &vpos);
        if (!m) continue;
        sscm_vh H;
        size_t vend = sscm_vhdr(buf, vpos, R->tile_end[s], m, &H);
        if (vend != R->tile_end[s]) R->corrupt = 1;

        if (!V->col_of_stored || V->tile_col_all[s]) {
            const int32_t *SSCM_RESTRICT cmap_base = V->col_of_stored ? V->col_of_stored : St->L.src_of_stored;
            if (row_uniform_one && H.all_ones) {
                if (w1_nz) {
                    sscm_csr_emit_ones(cmap_base, glo, sc->ids, m, use_pack32, mono_cols, w1_b32, w1_b64,
                                       pbuf, vbuf64, &cnt, &prev_co, &sorted, &n_runs, &run1_end);
                }
                continue;
            }
            if (inl_n > 0u) {
                sscm_csr_emit_chunk(V, lut, ro, filter_zero, out_kind, use_pack32, 0, is_raw, 0,
                                    inl_co, NULL, inl_sid, 0u, inl_v, inl_n, 0,
                                    pbuf, vbuf64, &cnt, &prev_co, &sorted, &n_runs, &run1_end);
                inl_n = 0u;
            }
            if (!H.all_ones) sscm_values_from_vh(buf, &H, m, sc->vals);
            for (uint32_t o = 0; o < m; o += 64u) {
                unsigned e = (m - o < 64u) ? (m - o) : 64u;
                sscm_csr_emit_chunk(V, lut, ro, filter_zero, out_kind, use_pack32, row_uniform_one, is_raw, fast_f32_lut,
                                    cmap_base, sc->ids + o, NULL, glo, H.all_ones ? NULL : (sc->vals + o), e, mono_cols,
                                    pbuf, vbuf64, &cnt, &prev_co, &sorted, &n_runs, &run1_end);
            }
            continue;
        }

        /* Partial column subset in tile `s` (`!V->has_dup_cols && !V->tile_col_all[s]`) */
        const int32_t *SSCM_RESTRICT cos_base = V->col_of_stored;
        int32_t *SSCM_RESTRICT hit_co = (int32_t *)sc->x;
        uint32_t *SSCM_RESTRICT hit_j = sc->aux;
        uint32_t hits = 0u;
        for (uint32_t j = 0; j < m; j++) {
            int32_t co = cos_base[glo + sc->ids[j]];
            if (co >= 0) {
                hit_co[hits] = co;
                hit_j[hits] = j;
                hits++;
            }
        }
        if (!hits) continue;

        if (row_uniform_one && H.all_ones) {
            if (w1_nz) {
                sscm_csr_emit_ones(hit_co, 0u, NULL, hits, use_pack32, mono_cols, w1_b32, w1_b64,
                                   pbuf, vbuf64, &cnt, &prev_co, &sorted, &n_runs, &run1_end);
            }
            continue;
        }

        if (!H.all_ones) {
            if (hits <= 8u || (uint64_t)hits * 8ULL < (uint64_t)m) {
                for (uint32_t h = 0; h < hits; h++) sc->vals[h] = sscm_value_at_vh(buf, &H, m, hit_j[h]);
            } else {
                sscm_values_from_vh(buf, &H, m, sc->vals);
                if (hits < m) {
                    for (uint32_t h = 0; h < hits; h++) sc->vals[h] = sc->vals[hit_j[h]];
                }
            }
        }
        if (!row_uniform_one) {
            for (uint32_t h = 0; h < hits; h++) {
                inl_co[inl_n] = hit_co[h];
                inl_sid[inl_n] = (int32_t)(glo + sc->ids[hit_j[h]]);
                inl_v[inl_n] = H.all_ones ? 1u : sc->vals[h];
                if (++inl_n == 64u) {
                    sscm_csr_emit_chunk(V, lut, ro, filter_zero, out_kind, use_pack32, 0, is_raw, 0,
                                        inl_co, NULL, inl_sid, 0u, inl_v, 64u, 0,
                                        pbuf, vbuf64, &cnt, &prev_co, &sorted, &n_runs, &run1_end);
                    inl_n = 0u;
                }
            }
            continue;
        }
        for (uint32_t o = 0; o < hits; o += 64u) {
            unsigned e = (hits - o < 64u) ? (hits - o) : 64u;
            sscm_csr_emit_chunk(V, lut, ro, filter_zero, out_kind, use_pack32, 1, is_raw, fast_f32_lut,
                                hit_co + o, NULL, NULL, 0u, H.all_ones ? NULL : (sc->vals + o), e, mono_cols,
                                pbuf, vbuf64, &cnt, &prev_co, &sorted, &n_runs, &run1_end);
        }
    }

    if (inl_n > 0u) {
        sscm_csr_emit_chunk(V, lut, ro, filter_zero, out_kind, use_pack32, 0, is_raw, 0,
                            inl_co, NULL, inl_sid, 0u, inl_v, inl_n, 0,
                            pbuf, vbuf64, &cnt, &prev_co, &sorted, &n_runs, &run1_end);
    }

    *out_sorted = sorted;
    *out_n_runs = n_runs;
    *out_run1_end = run1_end;
    return cnt;
}

/* Decode one row (`tr > 1`) from `(sids[0..m), vals[0..m))` into `(pbuf, vbuf64)` using stack 64-chunks. */
static size_t sscm_csr_decode_row_tr(
    const sscm_store *St, const sscm_view *V, const sscm_mono_info *mono,
    int nz_only, int out_kind, int use_pack32, int row_uniform_one, int is_raw, int fast_f32_lut,
    sscm_row_lut *lut, int64_t ro, const int32_t *sids, const uint32_t *vals, uint32_t m,
    uint64_t *SSCM_RESTRICT pbuf, uint64_t *SSCM_RESTRICT vbuf64, int *out_sorted
) {
    if (m && V->eval_mode == SSCM_EVAL_LUT) sscm_lut_init(lut, V, ro);
    int row_nz = (!nz_only) || (m && sscm_row_is_strictly_nonzero_ex(V, mono, lut, ro));
    int filter_zero = nz_only && !row_nz;

    size_t cnt = 0u, run1_end = 0u;
    int sorted = 1, n_runs = 3;
    int32_t prev_co = -1;

    if (V->has_dup_cols) {
        for (uint32_t j = 0; j < m; j++) {
            sscm_csr_emit_dup_entry(V, lut, ro, sids[j], vals[j], filter_zero, out_kind, use_pack32, is_raw,
                                    pbuf, vbuf64, &cnt, &prev_co, &sorted, &n_runs);
        }
        *out_sorted = sorted;
        return cnt;
    }

    int32_t sel_co[64], sel_sid[64];
    uint32_t sel_v[64];
    if (!V->col_of_stored) {
        const int32_t *SSCM_RESTRICT sos = St->L.src_of_stored;
        for (uint32_t o = 0; o < m; o += 64u) {
            unsigned e = (m - o < 64u) ? (m - o) : 64u;
            for (unsigned j = 0; j < e; j++) sel_co[j] = sos[sids[o + j]];
            sscm_csr_emit_chunk(V, lut, ro, filter_zero, out_kind, use_pack32, row_uniform_one, is_raw, fast_f32_lut,
                                sel_co, NULL, sids + o, 0u, vals + o, e, 0,
                                pbuf, vbuf64, &cnt, &prev_co, &sorted, &n_runs, &run1_end);
        }
    } else {
        const int32_t *SSCM_RESTRICT cos = V->col_of_stored;
        unsigned ns = 0u;
        for (uint32_t j = 0; j < m; j++) {
            int32_t sid = sids[j], co = cos[sid];
            if (co < 0) continue;
            sel_co[ns] = co;
            sel_sid[ns] = sid;
            sel_v[ns] = vals[j];
            if (++ns == 64u) {
                sscm_csr_emit_chunk(V, lut, ro, filter_zero, out_kind, use_pack32, row_uniform_one, is_raw, fast_f32_lut,
                                    sel_co, NULL, sel_sid, 0u, sel_v, 64u, 0,
                                    pbuf, vbuf64, &cnt, &prev_co, &sorted, &n_runs, &run1_end);
                ns = 0u;
            }
        }
        if (ns > 0u) {
            sscm_csr_emit_chunk(V, lut, ro, filter_zero, out_kind, use_pack32, row_uniform_one, is_raw, fast_f32_lut,
                                sel_co, NULL, sel_sid, 0u, sel_v, ns, 0,
                                pbuf, vbuf64, &cnt, &prev_co, &sorted, &n_runs, &run1_end);
        }
    }
    *out_sorted = sorted;
    return cnt;
}

typedef struct {
    void *idx_buf;
    void *dat_buf;
    size_t idx_cap_bytes;
    size_t dat_cap_bytes;
    size_t len;
    int64_t off;
} sscm_csr_stage_blk;

static int sscm_csr_stage_reserve(
    sscm_csr_stage_blk *b, size_t need_elems, size_t init_elems, size_t idx_esz, size_t dat_esz
) {
#ifdef __CPROVER__
    (void)init_elems;
#ifndef SSCM_CBMC_COVER_PASS
    __CPROVER_assert(need_elems <= 32u, "cbmc small-store csr_stage need_elems <= 32");
#endif
    if (!b->idx_buf) {
        b->idx_buf = (idx_esz == 8u) ? (void *)malloc(32u * sizeof(int64_t)) : (void *)malloc(32u * sizeof(int32_t));
        b->idx_cap_bytes = 32u * idx_esz;
    }
    if (!b->dat_buf) {
        b->dat_buf = (dat_esz == 8u) ? (void *)malloc(32u * sizeof(uint64_t))
                                     : ((dat_esz == 4u) ? (void *)malloc(32u * sizeof(uint32_t))
                                                        : (void *)malloc(32u));
        b->dat_cap_bytes = 32u * dat_esz;
    }
    return (!b->idx_buf || !b->dat_buf) ? SSCM_ENOMEM : SSCM_OK;
#else
    size_t max_esz = (idx_esz > dat_esz) ? idx_esz : dat_esz;
    if (need_elems > ((size_t)-1) / max_esz) return SSCM_ENOMEM;
    size_t init_e = (init_elems > 256u) ? init_elems : 256u;
    if (init_e > ((size_t)-1) / max_esz) init_e = need_elems;
    size_t need_ib = need_elems * idx_esz;
    size_t need_db = need_elems * dat_esz;
    if (need_ib > b->idx_cap_bytes) {
        size_t nc = b->idx_cap_bytes ? (b->idx_cap_bytes + (b->idx_cap_bytes >> 1)) : (init_e * idx_esz);
        if (nc < need_ib) nc = need_ib + (need_ib >> 2) + (64u * idx_esz);
        void *ni = realloc(b->idx_buf, nc);
        if (!ni) return SSCM_ENOMEM;
        b->idx_buf = ni;
        b->idx_cap_bytes = nc;
    }
    if (need_db > b->dat_cap_bytes) {
        size_t nc = b->dat_cap_bytes ? (b->dat_cap_bytes + (b->dat_cap_bytes >> 1)) : (init_e * dat_esz);
        if (nc < need_db) nc = need_db + (need_db >> 2) + (64u * dat_esz);
        void *nd = realloc(b->dat_buf, nc);
        if (!nd) return SSCM_ENOMEM;
        b->dat_buf = nd;
        b->dat_cap_bytes = nc;
    }
    return SSCM_OK;
#endif
}

/* Unified CSR worker handling BOTH direct-write (`indptr != NULL`) and 1-pass staged (`indptr == NULL`)
   across BOTH `tile_height == 1` and `tile_height > 1`. */
typedef struct {
    const sscm_store *St;
    const sscm_view *V;
    const sscm_mono_info *mono;
    int nz_only;
    int out_kind;
    int idx_i64;
    int out_idx_i64;
    int64_t block_rows;
    size_t max_dup;
    size_t sc_cap;
    size_t init_blk_elems;
    const int64_t *indptr;      /* non-NULL -> direct write into `out_indices`/`out_data` */
    int64_t *row_cnt;           /* non-NULL when `indptr == NULL` */
    sscm_csr_stage_blk *blks;   /* non-NULL when `indptr == NULL` */
    void *out_indices;
    void *out_data;
    atomic_i32 err;
} sscm_csr_worker_ctx;

static void sscm_csr_worker_item(void *vctx, int64_t blk, sscm_scratch *sc) {
    sscm_csr_worker_ctx *ctx = (sscm_csr_worker_ctx *)vctx;
    if (atomic_get32(&ctx->err)) return;
    const sscm_store *St = ctx->St;
    const sscm_view *V = ctx->V;
    const int is_raw = (V->eval_mode == SSCM_EVAL_RAW);
    const int out_kind = ctx->out_kind;
    const int idx_i64 = ctx->idx_i64;
    const size_t idx_esz = idx_i64 ? 8u : 4u;
    const size_t dat_esz = sscm_kind_elem_size(out_kind);
    const int use_pack32 = (out_kind == SSCM_OK_F32 || out_kind == SSCM_OK_I32 ||
                            out_kind == SSCM_OK_U32 || out_kind == SSCM_OK_BOOL);
    const int row_uniform_one = (V->eval_mode != SSCM_EVAL_INLINE && !V->c_post);
    const int fast_f32_lut = (row_uniform_one && !is_raw && out_kind == SSCM_OK_F32 &&
                              (!ctx->nz_only || V->vt == SSCM_VT_F32));
    const int64_t G_out = V->n_out_cols;
    const uint32_t max_co = (G_out > 0) ? (uint32_t)(G_out - 1) : 0u;
    const int n_passes = (G_out <= 256) ? 1 : ((G_out <= 65536) ? 2 : ((G_out <= 16777216) ? 3 : 4));
    const int64_t r0 = blk * ctx->block_rows;
    const int64_t r1 = (r0 + ctx->block_rows < V->n_out_rows) ? (r0 + ctx->block_rows) : V->n_out_rows;
    const int is_tr = (St->L.tile_height_shift > 0u);

    uint64_t *pbuf = NULL, *ptmp = NULL, *vbuf64 = NULL;
    uint64_t *heap_buf = NULL;
    size_t ecap = 0u;
#ifdef __CPROVER__
    uint64_t stk_pbuf[32], stk_ptmp[32], stk_vbuf64[32];
    ecap = 32u;
    pbuf = stk_pbuf;
    ptmp = stk_ptmp;
    vbuf64 = use_pack32 ? NULL : stk_vbuf64;
#else
    if (sc->extra && ctx->sc_cap > 0u) {
        ecap = ctx->sc_cap;
        pbuf = (uint64_t *)sc->extra;
        ptmp = pbuf + ecap;
        vbuf64 = use_pack32 ? NULL : (ptmp + ecap);
    }
#endif

    sscm_row_lut lut = {0};
    sscm_tr_cache tr_cache;
    if (is_tr) sscm_tr_cache_init(&tr_cache);
    sscm_csr_stage_blk *B = ctx->blks ? &ctx->blks[blk] : NULL;

    for (int64_t ro = r0; ro < r1; ro++) {
        int64_t p0 = 0;
        size_t need = 0u;
        if (ctx->indptr) {
            p0 = ctx->indptr[ro];
            need = (size_t)(ctx->indptr[ro + 1] - p0);
            if (need == 0u) continue;
        }

        int64_t sr = sscm_view_stored_row(St, V, ro);
        sscm_rec R;
        const uint8_t *buf = NULL;
        uint64_t mk = 0ULL;
        const int32_t *tr_sids = NULL;
        const uint32_t *tr_vals = NULL;
        uint32_t tr_m = 0u;
        size_t row_ub = 0u;

        if (!is_tr) {
            buf = sscm_rec_open_mask(St, sr, V->want_mask, &R);
            mk = R.tile_mask & V->want_mask;
            if (!ctx->indptr && !mk) {
                ctx->row_cnt[ro] = 0;
                if (R.corrupt) { atomic_claim32(&ctx->err, SSCM_ECORRUPT); break; }
                if (sscm_job_stop_often(sc)) break;
                continue;
            }
            for (uint64_t t = mk; t; t &= t - 1ULL) row_ub += (size_t)R.tile_nnz[ctz64(t)];
        } else {
            int share = sscm_tr_share_next(St, V, ro, r1, sr);
            if (sscm_tr_get_row(&tr_cache, St, sr, V->want_mask, 1, share, sc, &tr_sids, &tr_vals, &tr_m) != SSCM_OK) {
                atomic_claim32(&ctx->err, SSCM_ENOMEM);
                break;
            }
            if (!ctx->indptr && tr_cache.corrupt) { atomic_claim32(&ctx->err, SSCM_ECORRUPT); break; }
            if (!ctx->indptr && !tr_m) {
                ctx->row_cnt[ro] = 0;
                if (sscm_job_stop_often(sc)) break;
                continue;
            }
            row_ub = (size_t)tr_m;
        }

        if (ctx->max_dup > 1u) {
            if (row_ub > ((size_t)-1) / ctx->max_dup) { atomic_claim32(&ctx->err, SSCM_ENOMEM); break; }
            row_ub *= ctx->max_dup;
        }
        size_t req_cap = (need > row_ub) ? need : row_ub;
        if (SSCM_UNLIKELY(req_cap > ecap)) {
            size_t nc = req_cap + (req_cap >> 1) + 64u;
            size_t words_per_elem = use_pack32 ? 2u : 3u;
            uint64_t *nb = (uint64_t *)realloc(heap_buf, words_per_elem * nc * sizeof(uint64_t));
            if (!nb) { atomic_claim32(&ctx->err, SSCM_ENOMEM); break; }
            heap_buf = nb;
            ecap = nc;
            pbuf = nb;
            ptmp = pbuf + nc;
            vbuf64 = use_pack32 ? NULL : (ptmp + nc);
        }

        if (!ctx->indptr) {
            size_t stage_ub = (!V->has_dup_cols && (size_t)G_out < row_ub) ? (size_t)G_out : row_ub;
            size_t need_elems = B->len + stage_ub;
            if (SSCM_UNLIKELY(need_elems * idx_esz > B->idx_cap_bytes || need_elems * dat_esz > B->dat_cap_bytes)) {
                if (sscm_csr_stage_reserve(B, need_elems, ctx->init_blk_elems, idx_esz, dat_esz) != SSCM_OK) {
                    atomic_claim32(&ctx->err, SSCM_ENOMEM);
                    break;
                }
            }
        }

        int sorted = 1, n_runs = 1;
        size_t run1_end = 0u;
        size_t cnt = !is_tr
            ? sscm_csr_decode_row_b1(St, V, ctx->mono, ctx->nz_only, out_kind, use_pack32,
                                     row_uniform_one, is_raw, fast_f32_lut, sc, &lut, ro,
                                     buf, &R, mk, pbuf, vbuf64, &sorted, &n_runs, &run1_end)
            : sscm_csr_decode_row_tr(St, V, ctx->mono, ctx->nz_only, out_kind, use_pack32,
                                     row_uniform_one, is_raw, fast_f32_lut, &lut, ro,
                                     tr_sids, tr_vals, tr_m, pbuf, vbuf64, &sorted);

        int row_corrupt = is_tr ? (int)tr_cache.corrupt : (int)R.corrupt;
        if (ctx->indptr) {
            if (row_corrupt || cnt != need) {
                for (size_t z = cnt; z < need; z++) {
                    pbuf[z] = 0ULL;
                    if (!use_pack32) vbuf64[z] = 0ULL;
                }
                cnt = need;
                sorted = 0;
                n_runs = 3;
                atomic_claim32(&ctx->err, SSCM_ECORRUPT);
            }
        } else if (row_corrupt || (!is_tr && !V->col_of_stored && !ctx->nz_only && cnt != (size_t)sscm_grid_row_nnz_at(St, sr))) {
            atomic_claim32(&ctx->err, SSCM_ECORRUPT);
            break;
        }

        void *dst_idx_base = ctx->indptr ? ctx->out_indices : B->idx_buf;
        void *dst_dat_base = ctx->indptr ? ctx->out_data : B->dat_buf;
        size_t dst_off = ctx->indptr ? (size_t)p0 : B->len;

        if (!sorted && n_runs >= 3 && cnt > 64u && G_out <= 4096 && !V->has_dup_cols && !row_corrupt &&
            use_pack32 && !idx_i64 && out_kind != SSCM_OK_BOOL) {
            uint64_t bmap[64];
            uint32_t val_by_co[4096];
            uint32_t nw = (uint32_t)((G_out + 63) >> 6);
            memset(bmap, 0, (size_t)nw * sizeof(uint64_t));
            for (size_t i = 0u; i < cnt; i++) {
                uint64_t kv = pbuf[i];
                uint32_t co = (uint32_t)(kv >> 32);
                bmap[co >> 6] |= 1ULL << (co & 63u);
                val_by_co[co] = (uint32_t)kv;
            }
            int32_t *SSCM_RESTRICT oi = (int32_t *)dst_idx_base;
            uint32_t *SSCM_RESTRICT od = (uint32_t *)dst_dat_base;
            size_t out_k = 0u;
            for (uint32_t w = 0u; w < nw; w++) {
                for (uint64_t bits = bmap[w]; bits; bits &= bits - 1ULL) {
                    uint32_t co = (w << 6) + (uint32_t)ctz64(bits);
                    oi[dst_off + out_k] = (int32_t)co;
                    od[dst_off + out_k] = val_by_co[co];
                    out_k++;
                }
            }
        } else {
            const uint64_t *final_keys = (!sorted && cnt > 1u)
                ? sscm_csr_sort_u64(pbuf, ptmp, cnt, n_runs, run1_end, max_co, n_passes)
                : pbuf;
            sscm_csr_unpack_row(final_keys, vbuf64, cnt, sorted || cnt <= 1u, use_pack32, idx_i64, out_kind, dst_idx_base, dst_dat_base, dst_off);
        }

        if (!ctx->indptr) {
            B->len += cnt;
            ctx->row_cnt[ro] = (int64_t)cnt;
        }
        if (sscm_job_stop_often(sc)) break;
    }

    if (is_tr) sscm_tr_cache_free(&tr_cache);
    free(heap_buf);
}

static void sscm_csr_stage_copy_item(void *vctx, int64_t blk, sscm_scratch *sc) {
    (void)sc;
    sscm_csr_worker_ctx *ctx = (sscm_csr_worker_ctx *)vctx;
    const sscm_csr_stage_blk *B = &ctx->blks[blk];
    if (B->len == 0u) return;
    size_t dat_esz = sscm_kind_elem_size(ctx->out_kind);
#ifdef __CPROVER__
    size_t boff = (size_t)B->off;
    if (dat_esz == 8u) {
        uint64_t *dd = (uint64_t *)ctx->out_data;
        const uint64_t *sd = (const uint64_t *)B->dat_buf;
        for (size_t i = 0u; i < B->len; i++) dd[boff + i] = sd[i];
    } else if (dat_esz == 4u) {
        uint32_t *dd = (uint32_t *)ctx->out_data;
        const uint32_t *sd = (const uint32_t *)B->dat_buf;
        for (size_t i = 0u; i < B->len; i++) dd[boff + i] = sd[i];
    } else {
        uint8_t *dd = (uint8_t *)ctx->out_data;
        const uint8_t *sd = (const uint8_t *)B->dat_buf;
        for (size_t i = 0u; i < B->len; i++) dd[boff + i] = sd[i];
    }
    if (ctx->idx_i64 == ctx->out_idx_i64) {
        if (ctx->out_idx_i64) {
            int64_t *di = (int64_t *)ctx->out_indices;
            const int64_t *si = (const int64_t *)B->idx_buf;
            for (size_t i = 0u; i < B->len; i++) di[boff + i] = si[i];
        } else {
            int32_t *di = (int32_t *)ctx->out_indices;
            const int32_t *si = (const int32_t *)B->idx_buf;
            for (size_t i = 0u; i < B->len; i++) di[boff + i] = si[i];
        }
    } else {
        const int64_t *SSCM_RESTRICT si = (const int64_t *)B->idx_buf;
        int32_t *SSCM_RESTRICT di = (int32_t *)ctx->out_indices;
        for (size_t i = 0u; i < B->len; i++) di[boff + i] = (int32_t)si[i];
    }
#else
    memcpy((char *)ctx->out_data + (size_t)B->off * dat_esz, B->dat_buf, B->len * dat_esz);
    if (ctx->idx_i64 == ctx->out_idx_i64) {
        size_t idx_esz = ctx->out_idx_i64 ? 8u : 4u;
        memcpy((char *)ctx->out_indices + (size_t)B->off * idx_esz, B->idx_buf, B->len * idx_esz);
    } else {
        const int64_t *SSCM_RESTRICT si = (const int64_t *)B->idx_buf;
        int32_t *SSCM_RESTRICT di = (int32_t *)ctx->out_indices + B->off;
        for (size_t i = 0u; i < B->len; i++) di[i] = (int32_t)si[i];
    }
#endif
}

typedef struct {
    const sscm_store *St;
    const sscm_view *V;
    int nz_only;
    const sscm_mono_info *mono;
    int64_t block_rows;
    int64_t *row_cnt;
    atomic_i32 err;
} sscm_csr_cnt_ctx;

static void sscm_csr_cnt_item(void *vctx, int64_t blk, sscm_scratch *sc) {
    sscm_csr_cnt_ctx *ctx = (sscm_csr_cnt_ctx *)vctx;
    const sscm_store *St = ctx->St;
    const sscm_view *V = ctx->V;
    const int64_t r0 = blk * ctx->block_rows;
    const int64_t r1 = (r0 + ctx->block_rows < V->n_out_rows) ? (r0 + ctx->block_rows) : V->n_out_rows;
    sscm_row_lut lut = {0};

    for (int64_t ro = r0; ro < r1; ro++) {
        int64_t sr = sscm_view_stored_row(St, V, ro);
        if (!ctx->nz_only && !V->col_of_stored) {
            ctx->row_cnt[ro + 1] = (int64_t)sscm_grid_row_nnz_at(St, sr);
            continue;
        }
        if (ctx->nz_only && V->eval_mode == SSCM_EVAL_LUT) sscm_lut_init(&lut, V, ro);
        int row_nz = (!ctx->nz_only) || sscm_row_is_strictly_nonzero_ex(V, ctx->mono, &lut, ro);
        if (row_nz && !V->col_of_stored) {
            ctx->row_cnt[ro + 1] = (int64_t)sscm_grid_row_nnz_at(St, sr);
            continue;
        }
        sscm_rec R;
        const uint8_t *buf = sscm_rec_open_mask(St, sr, V->want_mask, &R);
        uint64_t mk = R.tile_mask & V->want_mask;
        int64_t cnt = 0;

        for (; mk; mk &= mk - 1ULL) {
            int s = ctz64(mk);
            if (row_nz && !V->has_dup_cols && (V->col_of_stored == NULL || V->tile_col_all[s])) {
                cnt += (int64_t)R.tile_nnz[s];
                continue;
            }
            uint32_t glo = (uint32_t)St->L.col_cuts[s];
            uint32_t U = sscm_tile_width(St, s);
            uint32_t m = sscm_tile(buf, &R, s, U, sc->ids, (!row_nz) ? sc->vals : NULL, sc, NULL);
            for (uint32_t j = 0; j < m; j++) {
                int32_t sid = (int32_t)(glo + sc->ids[j]);
                if (!V->col_of_stored) {
                    int32_t co = St->L.src_of_stored[sid];
                    if (sscm_eval_entry(V, &lut, ro, co, sid, sc->vals[j]) != 0.0) cnt++;
                } else if (!V->has_dup_cols) {
                    int32_t co = V->col_of_stored[sid];
                    if (co >= 0 && (row_nz || sscm_eval_entry(V, &lut, ro, co, sid, sc->vals[j]) != 0.0)) cnt++;
                } else {
                    int64_t d0 = V->col_dup_ptr[sid], d1 = V->col_dup_ptr[sid + 1];
                    if (row_nz) cnt += (d1 - d0);
                    else {
                        for (int64_t d = d0; d < d1; d++) {
                            if (sscm_eval_entry(V, &lut, ro, V->col_dup_out[d], sid, sc->vals[j]) != 0.0) cnt++;
                        }
                    }
                }
            }
        }
        ctx->row_cnt[ro + 1] = cnt;
        if (sscm_job_stop_often(sc)) return;
    }
}

/* Check whether every non-empty output row in `V` (`!St->L.tile_height_shift && !V->col_of_stored`)
   is guaranteed strictly nonzero, enabling O(N_out) metadata `indptr` at any matrix size. */
static int sscm_all_nonempty_rows_strictly_nz(
    const sscm_store *St, const sscm_view *V, const sscm_mono_info *mono
) {
    if (V->all_rows_strictly_nz || mono->all_rows_nz) return 1;
    if (!mono->active) return 0;
    if (V->w1_dict && !mono->has_col_dep && V->op_vec_codes && V->op_vec_codes[0]) {
        const sscm_svec *sv = (const sscm_svec *)V->op_vec_codes[0];
        int all_dict_nz = 1;
        for (uint32_t c = 0u; c < sv->n_dict; c++) {
            double rv = V->op_vecs[0][c];
            if (!(rv > 0.0 && isfinite(rv) && V->w1_dict[c] != 0.0)) { all_dict_nz = 0; break; }
        }
        if (all_dict_nz) return 1;
    }
    sscm_row_lut lut = {0};
    for (int64_t ro = 0; ro < V->n_out_rows; ro++) {
        int64_t sr = sscm_view_stored_row(St, V, ro);
        if (sscm_grid_row_nnz_at(St, sr) == 0u) continue;
        if (V->eval_mode == SSCM_EVAL_LUT) sscm_lut_init(&lut, V, ro);
        if (!sscm_row_is_strictly_nonzero_ex(V, mono, &lut, ro)) return 0;
    }
    return 1;
}

static void sscm_csr_scratch_plan(const sscm_store *St, const sscm_view *V, int out_kind, size_t *out_cap, size_t *out_bytes) {
    const int use_pack32 = (out_kind == SSCM_OK_F32 || out_kind == SSCM_OK_I32 ||
                            out_kind == SSCM_OK_U32 || out_kind == SSCM_OK_BOOL);
    size_t sc_cap = 0u, extra_bytes = 0u;
    if (!V->has_dup_cols && V->n_out_cols > 0 && V->n_out_cols <= 131072) {
        sc_cap = (size_t)V->n_out_cols;
        if (!St->L.tile_height_shift && (size_t)St->max_grid_row_nnz < sc_cap) sc_cap = (size_t)St->max_grid_row_nnz;
        if (sc_cap < 64u) sc_cap = 64u;
        extra_bytes = (use_pack32 ? 2u : 3u) * sc_cap * sizeof(uint64_t);
    }
    *out_cap = sc_cap;
    *out_bytes = extra_bytes;
}

static size_t sscm_csr_max_dup(const sscm_store *St, const sscm_view *V) {
    size_t max_dup = 1u;
    if (V->has_dup_cols) {
        for (int32_t sid = 0; sid < St->L.n_cols; sid++) {
            size_t d = (size_t)(V->col_dup_ptr[sid + 1] - V->col_dup_ptr[sid]);
            if (d > max_dup) max_dup = d;
        }
    }
    return max_dup;
}

static int sscm_to_csr_indptr(
    const sscm_store *St, const sscm_view *V, int nz_only, int nthreads, int64_t *out_indptr
) {
    const int64_t N_out = V->n_out_rows;
    out_indptr[0] = 0;
    if (N_out == 0) return SSCM_OK;
    if (V->n_out_cols == 0 || St->total_nnz == 0ULL || V->want_mask == 0ULL) {
        memset(out_indptr, 0, sizeof(int64_t) * ((size_t)N_out + 1u));
        return SSCM_OK;
    }
    sscm_mono_info mono = {0};
    if (nz_only) sscm_build_mono_info(St, V, &mono);

    if (!St->L.tile_height_shift && !V->col_of_stored &&
        (!nz_only || sscm_all_nonempty_rows_strictly_nz(St, V, &mono))) {
        int64_t acc = 0;
        for (int64_t ro = 0; ro < N_out; ro++) {
            acc += (int64_t)sscm_grid_row_nnz_at(St, sscm_view_stored_row(St, V, ro));
            out_indptr[ro + 1] = acc;
        }
        return SSCM_OK;
    }

    int nt = nthreads < 1 ? 1 : (nthreads > SSCM_MAXT ? SSCM_MAXT : nthreads);
    int64_t block_rows = 1024;
    if (N_out / block_rows < (int64_t)nt * 2) {
        block_rows = N_out / ((int64_t)nt * 2);
        if (block_rows < 16) block_rows = 16;
    }
    int64_t n_blocks = (N_out + block_rows - 1) / block_rows;
    if ((int64_t)nt > n_blocks) nt = (int)(n_blocks > 0 ? n_blocks : 1);
    sscm_store St_loc;
    int32_t *tmp_sos = NULL;
    int rc = sscm_store_with_sos(St, !V->col_of_stored && nz_only, St->L.col_cuts[St->L.grid_cols], nt, &St_loc, &tmp_sos);
    if (rc != SSCM_OK) return rc;
    sscm_csr_cnt_ctx ctx = {&St_loc, V, nz_only, &mono, block_rows, out_indptr, 0};
    sscm_scratch_spec spec = {sscm_tile_buf_len(&St_loc), 0u};
    rc = St_loc.L.tile_height_shift
             ? sscm_parallel_for(n_blocks, nt, sscm_csr_cnt_item_tr, &ctx, &spec)
             : sscm_parallel_for(n_blocks, nt, sscm_csr_cnt_item, &ctx, &spec);
    free(tmp_sos);
    int err = atomic_get32(&ctx.err);
    if (rc == SSCM_OK && err != 0) rc = err;
    if (rc != SSCM_OK) return rc;
    for (int64_t ro = 0; ro < N_out; ro++) out_indptr[ro + 1] += out_indptr[ro];
    return SSCM_OK;
}

static int sscm_to_csr_fill(
    const sscm_store *St, const sscm_view *V, int nz_only,
    const int64_t *indptr, void *out_indices, int idx_i64, void *out_data, int out_kind, int nthreads
) {
    const int64_t N_out = V->n_out_rows;
    if (N_out == 0 || indptr[N_out] == 0) return SSCM_OK;
    int nt = nthreads < 1 ? 1 : (nthreads > SSCM_MAXT ? SSCM_MAXT : nthreads);
    int64_t block_rows = 512;
    if (N_out / block_rows < (int64_t)nt * 2) {
        block_rows = N_out / ((int64_t)nt * 2);
        if (block_rows < 16) block_rows = 16;
    }
    if (St->L.tile_height_shift > 0u && !V->st_rows && !St->L.has_row_order) {
        int64_t tr_align = (int64_t)1 << St->L.tile_height_shift;
        block_rows = (block_rows + tr_align - 1) & ~(tr_align - 1);
    }
    int64_t n_blocks = (N_out + block_rows - 1) / block_rows;
    if ((int64_t)nt > n_blocks) nt = (int)(n_blocks > 0 ? n_blocks : 1);

    sscm_store St_loc;
    int32_t *tmp_sos = NULL;
    int rc = sscm_store_with_sos(St, !V->col_of_stored, St->L.col_cuts[St->L.grid_cols], nt, &St_loc, &tmp_sos);
    if (rc != SSCM_OK) return rc;

    sscm_mono_info mono = {0};
    if (nz_only) sscm_build_mono_info(&St_loc, V, &mono);
    size_t sc_cap = 0u, extra_bytes = 0u;
    sscm_csr_scratch_plan(&St_loc, V, out_kind, &sc_cap, &extra_bytes);
    size_t max_dup = sscm_csr_max_dup(&St_loc, V);

    sscm_csr_worker_ctx ctx = {
        &St_loc, V, &mono, nz_only, out_kind, idx_i64, idx_i64, block_rows, max_dup, sc_cap, 0u,
        indptr, NULL, NULL, out_indices, out_data, 0
    };
    sscm_scratch_spec spec = {sscm_tile_buf_len(&St_loc), extra_bytes};
    rc = sscm_parallel_for(n_blocks, nt, sscm_csr_worker_item, &ctx, &spec);
    free(tmp_sos);
    int err = atomic_get32(&ctx.err);
    return (rc == SSCM_OK && err != 0) ? err : rc;
}

static int sscm_alloc_csr_bufs(
    int64_t N_out, int64_t G_out, int64_t total_nnz, size_t dat_esz, int want_ip64, int64_t max_bytes,
    int *out_idx_i64, int *out_over_limit,
    uint8_t **out_ip, size_t *out_ip_bytes,
    uint8_t **out_idx, size_t *out_idx_bytes,
    uint8_t **out_dat, size_t *out_dat_bytes
) {
    int idx_i64 = (total_nnz >= 0x7FFFFFFFLL || G_out >= 0x7FFFFFFFLL) ? 1 : 0;
    size_t ip_esz = (want_ip64 || idx_i64) ? 8u : 4u;
    size_t idx_esz = idx_i64 ? 8u : 4u;
    size_t ip_bytes = ((size_t)N_out + 1u) * ip_esz;
    size_t idx_bytes = (size_t)total_nnz * idx_esz;
    size_t dat_bytes = (size_t)total_nnz * dat_esz;
    *out_idx_i64 = idx_i64;
    *out_ip_bytes = ip_bytes;
    *out_idx_bytes = idx_bytes;
    *out_dat_bytes = dat_bytes;
    *out_over_limit = 0;

    if (max_bytes >= 0) {
        uint64_t tot_b = (uint64_t)ip_bytes + (uint64_t)idx_bytes + (uint64_t)dat_bytes;
        if (tot_b > (uint64_t)max_bytes) {
            *out_over_limit = 1;
            return SSCM_OK;
        }
    }
    uint8_t *ip = (uint8_t *)malloc(ip_bytes > 0u ? ip_bytes : 1u);
    uint8_t *idx = (uint8_t *)malloc(idx_bytes > 0u ? idx_bytes : 1u);
    uint8_t *dat = (uint8_t *)malloc(dat_bytes > 0u ? dat_bytes : 1u);
    if (!ip || !idx || !dat) {
        free(ip); free(idx); free(dat);
        return SSCM_ENOMEM;
    }
    *out_ip = ip;
    *out_idx = idx;
    *out_dat = dat;
    return SSCM_OK;
}

#define SSCM_CSR_POOL_BLKS 64
#define SSCM_CSR_KEEP_BLK_BYTES ((size_t)512 << 10)
#ifndef SSCM_VERIFY_SEQ
static atomic_i32 sscm_csr_pool_busy = 0;
static sscm_csr_stage_blk sscm_csr_pool_blks[SSCM_CSR_POOL_BLKS];
#endif

/* Unified single-entrypoint CSR materializer for ALL matrix sizes (`R = 1` .. `10,000,000+`):
   1. Exact metadata `indptr` + 1-pass direct fill when `!tile_height_shift && !col_of_stored && strictly_nz` (`0` extra RAM, `1` pass).
   2. Single-pass block-staged decode when expected output fits `<= 64 MiB` (`1` tile decode across minibatches, clusters, and medium subsets, reusing bounded L2/L3-warm staging blocks).
   3. Exact `1.0x` RAM `indptr + fill` fallback for `> 64 MiB` column-subset materializations. */
SSCM_UNUSED static int sscm_to_csr(
    const sscm_store *St, const sscm_view *V, int nz_only, int out_kind, int nthreads,
    int want_ip64, int64_t max_bytes,
    int *out_idx_i64, int64_t *out_nnz, int *out_over_limit,
    uint8_t **out_ip, size_t *out_ip_bytes,
    uint8_t **out_idx, size_t *out_idx_bytes,
    uint8_t **out_dat, size_t *out_dat_bytes
) {
    const int64_t N_out = V->n_out_rows;
    const int64_t G_out = V->n_out_cols;
    const size_t dat_esz = sscm_kind_elem_size(out_kind);
    *out_idx_i64 = (G_out >= 0x7FFFFFFFLL) ? 1 : 0;
    *out_nnz = 0;
    *out_over_limit = 0;
    *out_ip = *out_idx = *out_dat = NULL;
    *out_ip_bytes = *out_idx_bytes = *out_dat_bytes = 0u;

    if (N_out == 0 || G_out == 0 || St->total_nnz == 0ULL || V->want_mask == 0ULL) {
        int rc = sscm_alloc_csr_bufs(N_out, G_out, 0, dat_esz, want_ip64, max_bytes, out_idx_i64, out_over_limit,
                                     out_ip, out_ip_bytes, out_idx, out_idx_bytes, out_dat, out_dat_bytes);
        if (rc == SSCM_OK && !*out_over_limit) memset(*out_ip, 0, *out_ip_bytes);
        return rc;
    }

    sscm_mono_info mono = {0};
    if (nz_only) sscm_build_mono_info(St, V, &mono);

    /* Path 1: O(N_out) metadata `indptr` + 1-pass direct fill (0 staging RAM, works at any R) */
    if (!St->L.tile_height_shift && !V->col_of_stored &&
        (!nz_only || sscm_all_nonempty_rows_strictly_nz(St, V, &mono))) {
        int64_t ip_stk[1025];
        int64_t *ip64 = (N_out <= 1024) ? ip_stk : (int64_t *)malloc(((size_t)N_out + 1u) * sizeof(int64_t));
        if (!ip64) return SSCM_ENOMEM;
        ip64[0] = 0;
        int64_t acc = 0;
        for (int64_t ro = 0; ro < N_out; ro++) {
            acc += (int64_t)sscm_grid_row_nnz_at(St, sscm_view_stored_row(St, V, ro));
            ip64[ro + 1] = acc;
        }
        *out_nnz = acc;
        int rc = sscm_alloc_csr_bufs(N_out, G_out, acc, dat_esz, want_ip64, max_bytes, out_idx_i64, out_over_limit,
                                     out_ip, out_ip_bytes, out_idx, out_idx_bytes, out_dat, out_dat_bytes);
        if (rc == SSCM_OK && !*out_over_limit) {
            if (acc > 0) rc = sscm_to_csr_fill(St, V, nz_only, ip64, *out_idx, *out_idx_i64, *out_dat, out_kind, nthreads);
            if (rc == SSCM_OK) {
                if (want_ip64 || *out_idx_i64) memcpy(*out_ip, ip64, *out_ip_bytes);
                else {
                    int32_t *ip32 = (int32_t *)(*out_ip);
                    for (int64_t ro = 0; ro <= N_out; ro++) ip32[ro] = (int32_t)ip64[ro];
                }
            } else {
                free(*out_ip); free(*out_idx); free(*out_dat);
                *out_ip = *out_idx = *out_dat = NULL;
            }
        }
        if (ip64 != ip_stk) free(ip64);
        return rc;
    }

    /* Estimate expected output nonzeros to choose 1-pass staged (`<= 64 MiB`) vs 1.0x-RAM 2-pass (`> 64 MiB`) */
    size_t max_dup = sscm_csr_max_dup(St, V);
    uint64_t exp_nnz = 0ULL;
    if (!St->L.tile_height_shift && N_out <= 65536) {
        uint64_t raw_sum = 0ULL, cap_sum = 0ULL, cap_g = (uint64_t)G_out;
        for (int64_t ro = 0; ro < N_out; ro++) {
            uint64_t cn = (uint64_t)sscm_grid_row_nnz_at(St, sscm_view_stored_row(St, V, ro)) * (uint64_t)max_dup;
            raw_sum += cn;
            cap_sum += (!V->has_dup_cols && cap_g < cn) ? cap_g : cn;
        }
        if (!V->has_dup_cols && G_out < St->L.n_cols && St->L.n_cols > 0) {
            double cf = ((double)G_out / (double)St->L.n_cols) * 1.75;
            if (cf > 1.0) cf = 1.0;
            uint64_t sc_est = (uint64_t)((double)raw_sum * cf) + 256ULL;
            exp_nnz = (sc_est < cap_sum) ? sc_est : cap_sum;
        } else {
            exp_nnz = cap_sum;
        }
    } else {
        double row_frac = (St->n_rows > 0) ? ((double)N_out / (double)St->n_rows) : 0.0;
        double col_frac = (!V->has_dup_cols && St->L.n_cols > 0) ? ((double)G_out / (double)St->L.n_cols) : (double)max_dup;
        double cf = (col_frac < 1.0) ? ((col_frac * 1.75 < 1.0) ? col_frac * 1.75 : 1.0) : col_frac;
        exp_nnz = (uint64_t)((double)St->total_nnz * row_frac * cf) + 256ULL;
    }

    if (exp_nnz * (uint64_t)(4u + dat_esz) > ((uint64_t)64 << 20)) {
        /* Path 3: Large (>64 MiB) slice -> 1.0x peak RAM via exact `indptr` + direct `fill` */
        int64_t *ip64 = (int64_t *)malloc(((size_t)N_out + 1u) * sizeof(int64_t));
        if (!ip64) return SSCM_ENOMEM;
        int rc = sscm_to_csr_indptr(St, V, nz_only, nthreads, ip64);
        int64_t total_nnz = (rc == SSCM_OK) ? ip64[N_out] : 0;
        *out_nnz = total_nnz;
        if (rc == SSCM_OK) {
            rc = sscm_alloc_csr_bufs(N_out, G_out, total_nnz, dat_esz, want_ip64, max_bytes, out_idx_i64, out_over_limit,
                                     out_ip, out_ip_bytes, out_idx, out_idx_bytes, out_dat, out_dat_bytes);
        }
        if (rc == SSCM_OK && !*out_over_limit) {
            if (total_nnz > 0) rc = sscm_to_csr_fill(St, V, nz_only, ip64, *out_idx, *out_idx_i64, *out_dat, out_kind, nthreads);
            if (rc == SSCM_OK) {
                if (want_ip64 || *out_idx_i64) memcpy(*out_ip, ip64, *out_ip_bytes);
                else {
                    int32_t *ip32 = (int32_t *)(*out_ip);
                    for (int64_t ro = 0; ro <= N_out; ro++) ip32[ro] = (int32_t)ip64[ro];
                }
            } else {
                free(*out_ip); free(*out_idx); free(*out_dat);
                *out_ip = *out_idx = *out_dat = NULL;
            }
        }
        free(ip64);
        return rc;
    }

    /* Path 2: Single-pass block-staged CSR across all `nt` persistent pool workers */
    int nt = nthreads < 1 ? 1 : (nthreads > SSCM_MAXT ? SSCM_MAXT : nthreads);
    if (exp_nnz < 2048ULL || N_out < 16) nt = 1;
    int64_t block_rows = 256;
    if (N_out / block_rows < (int64_t)nt * 2) {
        block_rows = N_out / ((int64_t)nt * 2);
        if (block_rows < 16) block_rows = 16;
    }
    if (St->L.tile_height_shift > 0u && !V->st_rows && !St->L.has_row_order) {
        int64_t tr_align = (int64_t)1 << St->L.tile_height_shift;
        block_rows = (block_rows + tr_align - 1) & ~(tr_align - 1);
    }
    int64_t n_blocks = (N_out + block_rows - 1) / block_rows;
    if ((int64_t)nt > n_blocks) nt = (int)(n_blocks > 0 ? n_blocks : 1);

    int pre_idx_i64 = (G_out >= 0x7FFFFFFFLL) ? 1 : 0;
    if (!pre_idx_i64) {
        uint64_t max_row = (uint64_t)G_out;
        if (max_dup > 1u) {
            if (max_row > 0x7FFFFFFFULL / (uint64_t)max_dup) pre_idx_i64 = 1;
            else max_row *= (uint64_t)max_dup;
        }
        if (!pre_idx_i64 && (uint64_t)N_out > 0x7FFFFFFFULL / (max_row > 0ULL ? max_row : 1ULL)) pre_idx_i64 = 1;
    }

    sscm_store St_loc;
    int32_t *tmp_sos = NULL;
    int rc = sscm_store_with_sos(St, !V->col_of_stored, St->L.col_cuts[St->L.grid_cols], nt, &St_loc, &tmp_sos);
    if (rc != SSCM_OK) return rc;

    int64_t rcnt_stk[512];
    int64_t *row_cnt = (N_out <= 512) ? rcnt_stk : (int64_t *)malloc((size_t)N_out * sizeof(int64_t));
    if (!row_cnt) { free(tmp_sos); return SSCM_ENOMEM; }

    sscm_csr_stage_blk blks_stk[SSCM_CSR_POOL_BLKS];
    sscm_csr_stage_blk *blks = NULL;
#ifdef SSCM_VERIFY_SEQ
    int own_pool = 0;
    (void)own_pool;
    if (n_blocks <= SSCM_CSR_POOL_BLKS) {
#else
    int own_pool = (n_blocks <= SSCM_CSR_POOL_BLKS) ? atomic_claim32(&sscm_csr_pool_busy, 1) : 0;
    if (own_pool) {
        blks = sscm_csr_pool_blks;
        for (int64_t b = 0; b < n_blocks; b++) { blks[b].len = 0u; blks[b].off = 0; }
    } else if (n_blocks <= SSCM_CSR_POOL_BLKS) {
#endif
        blks = blks_stk;
        memset(blks_stk, 0, (size_t)n_blocks * sizeof(sscm_csr_stage_blk));
    } else {
        blks = (sscm_csr_stage_blk *)calloc((size_t)n_blocks, sizeof(sscm_csr_stage_blk));
        if (!blks) {
            if (row_cnt != rcnt_stk) free(row_cnt);
            free(tmp_sos);
            return SSCM_ENOMEM;
        }
    }

    size_t sc_cap = 0u, extra_bytes = 0u;
    sscm_csr_scratch_plan(&St_loc, V, out_kind, &sc_cap, &extra_bytes);
    size_t init_blk_elems = (size_t)(exp_nnz / (uint64_t)(n_blocks > 0 ? n_blocks : 1)) + 256u;

    sscm_csr_worker_ctx wctx = {
        &St_loc, V, &mono, nz_only, out_kind, pre_idx_i64, 0, block_rows, max_dup, sc_cap, init_blk_elems,
        NULL, row_cnt, blks, NULL, NULL, 0
    };
    sscm_scratch_spec spec = {sscm_tile_buf_len(&St_loc), extra_bytes};
    rc = sscm_parallel_for(n_blocks, nt, sscm_csr_worker_item, &wctx, &spec);
    free(tmp_sos);
    int err = atomic_get32(&wctx.err);
    if (rc == SSCM_OK && err != 0) rc = err;

    int64_t total_nnz = 0;
    if (rc == SSCM_OK) {
        for (int64_t b = 0; b < n_blocks; b++) {
            blks[b].off = total_nnz;
            total_nnz += (int64_t)blks[b].len;
        }
        *out_nnz = total_nnz;
        rc = sscm_alloc_csr_bufs(N_out, G_out, total_nnz, dat_esz, want_ip64, max_bytes, out_idx_i64, out_over_limit,
                                 out_ip, out_ip_bytes, out_idx, out_idx_bytes, out_dat, out_dat_bytes);
    }
    if (rc == SSCM_OK && !*out_over_limit) {
        if (want_ip64 || *out_idx_i64) {
            int64_t *ip64 = (int64_t *)(*out_ip);
            int64_t acc = 0;
            ip64[0] = 0;
            for (int64_t ro = 0; ro < N_out; ro++) { acc += row_cnt[ro]; ip64[ro + 1] = acc; }
        } else {
            int32_t *ip32 = (int32_t *)(*out_ip);
            int32_t acc = 0;
            ip32[0] = 0;
            for (int64_t ro = 0; ro < N_out; ro++) { acc += (int32_t)row_cnt[ro]; ip32[ro + 1] = acc; }
        }
        if (total_nnz > 0) {
            wctx.out_indices = *out_idx;
            wctx.out_idx_i64 = *out_idx_i64;
            wctx.out_data = *out_dat;
            if (total_nnz >= 262144 && nt > 1 && n_blocks > 1) {
                sscm_scratch_spec u_spec = {0u, 0u};
                rc = sscm_parallel_for(n_blocks, nt, sscm_csr_stage_copy_item, &wctx, &u_spec);
                if (rc != SSCM_OK) {
                    free(*out_ip); free(*out_idx); free(*out_dat);
                    *out_ip = *out_idx = *out_dat = NULL;
                }
            } else {
                for (int64_t b = 0; b < n_blocks; b++) sscm_csr_stage_copy_item(&wctx, b, NULL);
            }
        }
    }

#ifndef SSCM_VERIFY_SEQ
    if (own_pool) {
        for (int64_t b = 0; b < n_blocks; b++) {
            if (blks[b].idx_cap_bytes > SSCM_CSR_KEEP_BLK_BYTES) {
                free(blks[b].idx_buf); blks[b].idx_buf = NULL; blks[b].idx_cap_bytes = 0u;
            }
            if (blks[b].dat_cap_bytes > SSCM_CSR_KEEP_BLK_BYTES) {
                free(blks[b].dat_buf); blks[b].dat_buf = NULL; blks[b].dat_cap_bytes = 0u;
            }
        }
        atomic_set32(&sscm_csr_pool_busy, 0);
    } else
#endif
    {
        for (int64_t b = 0; b < n_blocks; b++) {
            free(blks[b].idx_buf);
            free(blks[b].dat_buf);
        }
        if (blks != blks_stk) free(blks);
    }
    if (row_cnt != rcnt_stk) free(row_cnt);
    return rc;
}

typedef struct {
    float val;
    int32_t col;
} sscm_tok_pair;

static inline int sscm_tok_better(float aval, int32_t acol, float bval, int32_t bcol) {
    int na = isnan(aval), nb = isnan(bval);
    if (na != nb) return nb; /* non-NaN before NaN */
    if (aval > bval) return 1;
    if (aval < bval) return 0;
    return acol < bcol;
}

static void sscm_tok_sort_desc(sscm_tok_pair *arr, size_t n) {
    for (size_t g = n >> 1; g > 0u; g >>= 1) {
        for (size_t i = g; i < n; i++) {
            float tval = arr[i].val;
            int32_t tcol = arr[i].col;
            size_t j = i;
            while (j >= g && sscm_tok_better(tval, tcol, arr[j - g].val, arr[j - g].col)) {
                arr[j] = arr[j - g];
                j -= g;
            }
            arr[j].val = tval;
            arr[j].col = tcol;
        }
    }
}

/* Single-pass C packer converting CSR `(indptr, indices, data_f32)` into `[B, width]` padded token arrays.
   When `raw_len > width` and `rank_top != 0`, selects the top `width` tokens ranked by `(value desc, col_id asc)`
   so `max_tokens` never silently biases toward low column indices! */
#ifndef SSCM_TOK_STK_CAP
#define SSCM_TOK_STK_CAP 512u
#endif

SSCM_UNUSED static int sscm_pack_csr_tokens(
    int64_t B, int64_t width, const int64_t *SSCM_RESTRICT indptr,
    const int32_t *SSCM_RESTRICT indices, const float *SSCM_RESTRICT data_f32,
    int rank_top,
    int32_t *SSCM_RESTRICT out_ids, float *SSCM_RESTRICT out_vals, int32_t *SSCM_RESTRICT out_lens
) {
    sscm_tok_pair stk_buf[(SSCM_TOK_STK_CAP > 0u) ? SSCM_TOK_STK_CAP : 1u];
    sscm_tok_pair *heap_buf = NULL;
    size_t heap_cap = 0u;

    for (int64_t b = 0; b < B; b++) {
        int64_t s0 = indptr[b];
        int64_t raw_len = indptr[b + 1] - s0;
        int64_t L = (raw_len < width) ? raw_len : width;
        if (L < 0) L = 0;
        out_lens[b] = (int32_t)L;
        if (width > 0) {
            int32_t *SSCM_RESTRICT row_i = out_ids + b * width;
            float *SSCM_RESTRICT row_v = out_vals + b * width;
            if (L > 0) {
                if (raw_len > width && rank_top) {
                    size_t nr = (size_t)raw_len;
                    sscm_tok_pair *buf = stk_buf;
                    if (nr > (size_t)SSCM_TOK_STK_CAP) {
                        if (nr > heap_cap) {
                            sscm_tok_pair *nb = (sscm_tok_pair *)realloc(heap_buf, nr * sizeof(sscm_tok_pair));
                            if (!nb) {
                                free(heap_buf);
                                return SSCM_ENOMEM;
                            }
                            heap_buf = nb;
                            heap_cap = nr;
                        }
                        buf = heap_buf;
                    }
                    for (size_t j = 0u; j < nr; j++) {
                        buf[j].val = data_f32[s0 + (int64_t)j];
                        buf[j].col = indices[s0 + (int64_t)j];
                    }
                    sscm_tok_sort_desc(buf, nr);
                    for (int64_t j = 0; j < L; j++) {
                        row_i[j] = buf[j].col;
                        row_v[j] = buf[j].val;
                    }
                } else {
                    memcpy(row_i, indices + s0, (size_t)L * sizeof(int32_t));
                    memcpy(row_v, data_f32 + s0, (size_t)L * sizeof(float));
                }
            }
            for (int64_t j = L; j < width; j++) row_i[j] = -1;
            if (L < width) memset(row_v + L, 0, (size_t)(width - L) * sizeof(float));
        }
    }
    free(heap_buf);
    return SSCM_OK;
}

/* ---------------------------------------------------------------- 2. CSC Conversion (`sscm_to_csc`) */

#ifdef __CPROVER__
#define SSCM_CSC_SEEK_GRID_CAP 4
#define SSCM_CSC_SEEK_COL_CAP 8
#else
#define SSCM_CSC_SEEK_GRID_CAP (SSCM_MAX_GRID_COLS + 1)
#define SSCM_CSC_SEEK_COL_CAP 65
#endif

/* Sub-tile seek table when extracting `<= 64` columns without decoding full tiles! */
typedef struct {
    int nw[SSCM_CSC_SEEK_GRID_CAP];
    uint32_t want_local[SSCM_CSC_SEEK_GRID_CAP][SSCM_CSC_SEEK_COL_CAP];
    int32_t want_co[SSCM_CSC_SEEK_GRID_CAP][SSCM_CSC_SEEK_COL_CAP];
} sscm_csc_seek_plan;

static void sscm_build_csc_seek_plan(const sscm_store *St, const sscm_view *V, sscm_csc_seek_plan *P) {
    *P = (sscm_csc_seek_plan){0};
    for (uint64_t mk = V->want_mask; mk; mk &= mk - 1ULL) {
        int s = ctz64(mk);
#if defined(__CPROVER__) && !defined(SSCM_CBMC_COVER_PASS)
        __CPROVER_assert(s >= 0 && s < SSCM_CSC_SEEK_GRID_CAP, "cbmc seek_plan grid col in bounds");
#endif
        int32_t glo = St->L.col_cuts[s], ghi = St->L.col_cuts[s + 1];
        int nw = 0;
        for (int32_t sid = glo; sid < ghi; sid++) {
            int32_t co = V->col_of_stored ? V->col_of_stored[sid] : St->L.src_of_stored[sid];
            if (co >= 0 && nw < 64) {
#if defined(__CPROVER__) && !defined(SSCM_CBMC_COVER_PASS)
                __CPROVER_assert(nw < SSCM_CSC_SEEK_COL_CAP, "cbmc seek_plan col cap sufficient");
#endif
                P->want_local[s][nw] = (uint32_t)(sid - glo);
                P->want_co[s][nw] = co;
                nw++;
            }
        }
        P->nw[s] = nw;
    }
}

static inline uint32_t sscm_seek_seg_entries(
    const uint8_t *buf, sscm_rec *R, int s, uint32_t glo, uint32_t U,
    const sscm_csc_seek_plan *P, int need_vals, sscm_scratch *sc,
    int32_t *out_co, int32_t *out_sid, uint32_t *out_vals
) {
    (void)sc;
    int nw = P->nw[s];
    if (nw <= 0) return 0u;
#ifdef __CPROVER__
    /* Materialize 1D `wl_loc` and read `P->want_co[s][wi]` directly so CBMC 6.11 `--slice-formula`
     * never loses 2D struct subarray aliasing on `P->want_co[s]`. */
    uint32_t wl_loc[SSCM_CSC_SEEK_COL_CAP];
    for (int w = 0; w < nw; w++) wl_loc[w] = P->want_local[s][w];
    const uint32_t *wl = wl_loc;
#else
    const uint32_t *wl = P->want_local[s];
    const int32_t *wc = P->want_co[s];
#endif
    uint32_t m = R->tile_nnz[s];
    int tag = R->tag[s];
    uint32_t ranks[64], widx[64];
    size_t vpos = 0u;
    uint32_t nf = 0u;

    if (tag == SSCM_TAG_BITMAP64) {
        uint32_t m_out = 0u;
        nf = sscm_bitmap_seek_many(buf, R->tile_pos[s], R->tile_end[s], m, U, wl, nw, need_vals, ranks, widx, &m_out);
        if (m_out == 0u) R->corrupt = 1;
        if (nf && need_vals) vpos = sscm_bitmap_bpos(R->tile_pos[s], m, U) + U;
    } else if (tag == SSCM_TAG_SEF64) {
        nf = sscm_sef64_seek_many(buf, R->tile_pos[s], R->tile_end[s], m, U, wl, nw, need_vals, ranks, widx, &vpos);
    } else {
        nf = sscm_absef64_seek_many(buf, R->tile_pos[s], R->tile_end[s], m, U, wl, nw, need_vals, ranks, widx, &vpos);
    }

    if (nf && need_vals) {
        sscm_vh H;
        size_t end_pos = sscm_vhdr(buf, vpos, R->tile_end[s], m, &H);
        if (end_pos != R->tile_end[s]) R->corrupt = 1;
        for (uint32_t t = 0; t < nf; t++) {
            uint32_t wi = widx[t];
#ifdef __CPROVER__
            out_co[t] = P->want_co[s][wi];
            out_sid[t] = (int32_t)(glo + P->want_local[s][wi]);
#else
            out_co[t] = wc[wi];
            out_sid[t] = (int32_t)(glo + wl[wi]);
#endif
            out_vals[t] = sscm_value_at_vh(buf, &H, m, ranks[t]);
        }
    } else {
        for (uint32_t t = 0; t < nf; t++) {
            uint32_t wi = widx[t];
#ifdef __CPROVER__
            out_co[t] = P->want_co[s][wi];
            out_sid[t] = (int32_t)(glo + P->want_local[s][wi]);
#else
            out_co[t] = wc[wi];
            out_sid[t] = (int32_t)(glo + wl[wi]);
#endif
        }
    }
    return nf;
}

SSCM_UNUSED static int sscm_to_csc_indptr(
    const sscm_store *St, const sscm_view *V, int nz_only, int nthreads, int64_t *out_indptr
) {
    const int64_t N_out = V->n_out_rows;
    const int64_t G_out = V->n_out_cols;
    out_indptr[0] = 0;
    if (G_out == 0) return SSCM_OK;
    if (N_out == 0 || St->total_nnz == 0ULL || V->want_mask == 0ULL) {
        memset(out_indptr, 0, sizeof(int64_t) * ((size_t)G_out + 1u));
        return SSCM_OK;
    }
    if (!nz_only && V->is_full_rows && St->L.col_nnz_exact) {
        memset(out_indptr, 0, sizeof(int64_t) * ((size_t)G_out + 1u));
        if (!V->col_of_stored) {
            sscm_sos_iter it;
            sscm_sos_iter_init(&it, St, St->L.col_cuts[St->L.grid_cols]);
            const int32_t *chunk;
            int32_t sid0, cnt;
            while (sscm_sos_iter_next(&it, &chunk, &sid0, &cnt)) {
                for (int32_t i = 0; i < cnt; i++) {
                    int64_t gn = (int64_t)sscm_col_nnz_st_at(St, sid0 + i);
                    if (gn) out_indptr[chunk[i] + 1] = gn;
                }
            }
            sscm_sos_iter_free(&it);
        } else {
            int32_t gnz = St->L.col_cuts[St->L.grid_cols];
            for (int32_t sid = 0; sid < gnz; sid++) {
                int64_t gn = (int64_t)sscm_col_nnz_st_at(St, sid);
                if (!gn) continue;
                if (!V->has_dup_cols) {
                    int32_t co = V->col_of_stored[sid];
                    if (co >= 0) out_indptr[co + 1] = gn;
                } else {
                    for (int64_t d = V->col_dup_ptr[sid]; d < V->col_dup_ptr[sid + 1]; d++) {
                        out_indptr[V->col_dup_out[d] + 1] += gn;
                    }
                }
            }
        }
        for (int64_t c = 0; c < G_out; c++) out_indptr[c + 1] += out_indptr[c];
        return SSCM_OK;
    }
#ifdef __CPROVER__
    int64_t ccnt_tmp[32] = {0};
    int rc = sscm_reduce(St, V, nz_only, nthreads, NULL, NULL, NULL, NULL, NULL,
                         NULL, NULL, ccnt_tmp, NULL, NULL);
    if (rc != SSCM_OK) return rc;
    for (int64_t c = 0; c < G_out; c++) out_indptr[c + 1] = out_indptr[c] + ccnt_tmp[c];
    return SSCM_OK;
#else
    int rc = sscm_reduce(St, V, nz_only, nthreads, NULL, NULL, NULL, NULL, NULL,
                         NULL, NULL, out_indptr + 1, NULL, NULL);
    if (rc != SSCM_OK) return rc;
    for (int64_t c = 0; c < G_out; c++) out_indptr[c + 1] += out_indptr[c];
    return SSCM_OK;
#endif
}

typedef struct {
    const sscm_store *St;
    const sscm_view *V;
    int nz_only;
    const sscm_mono_info *mono;
    int use_seek;
    const sscm_csc_seek_plan *seek_plan;
    int32_t c_lo;
    int32_t c_hi;
    int64_t block_rows;
    uint32_t *blk_cnt;
    int64_t *blk_cur;
    void *out_indices;
    int idx_i64;
    void *out_data;
    int out_kind;
    int pass;
    atomic_i32 err;
} sscm_csc_win_ctx;

static void sscm_csc_win_item(void *vctx, int64_t blk, sscm_scratch *sc) {
    sscm_csc_win_ctx *ctx = (sscm_csc_win_ctx *)vctx;
    if (atomic_get32(&ctx->err)) return;
    const sscm_store *St = ctx->St;
    const sscm_view *V = ctx->V;
    const int is_raw = (V->eval_mode == SSCM_EVAL_RAW);
    const int32_t c_lo = ctx->c_lo, c_hi = ctx->c_hi;
    const size_t win_w = (size_t)(c_hi - c_lo);
    const int64_t r0 = blk * ctx->block_rows;
    const int64_t r1 = (r0 + ctx->block_rows < V->n_out_rows) ? (r0 + ctx->block_rows) : V->n_out_rows;

    const size_t row_off = (size_t)blk * win_w;
    sscm_row_lut lut = {0};
    int32_t seek_co[64], seek_sid[64];
    uint32_t seek_v[64];

    for (int64_t ro = r0; ro < r1; ro++) {
        int64_t sr = sscm_view_stored_row(St, V, ro);
        sscm_rec R;
        const uint8_t *buf = sscm_rec_open_mask(St, sr, V->want_mask, &R);
        uint64_t mk = R.tile_mask & V->want_mask;
        if (!mk) {
            if (R.corrupt) { atomic_claim32(&ctx->err, SSCM_ECORRUPT); return; }
            if (sscm_job_stop_often(sc)) return;
            continue;
        }
        if ((ctx->pass == 1 || ctx->nz_only) && V->eval_mode == SSCM_EVAL_LUT) sscm_lut_init(&lut, V, ro);
        int row_nz = (!ctx->nz_only) || sscm_row_is_strictly_nonzero_ex(V, ctx->mono, &lut, ro);
        int need_v = (ctx->pass == 1 || !row_nz);

        for (; mk; mk &= mk - 1ULL) {
            int s = ctz64(mk);
            uint32_t glo = (uint32_t)St->L.col_cuts[s];
            uint32_t U = sscm_tile_width(St, s);

            if (ctx->use_seek) {
                uint32_t nf = sscm_seek_seg_entries(buf, &R, s, glo, U, ctx->seek_plan, need_v, sc,
                                                    seek_co, seek_sid, seek_v);
                for (uint32_t t = 0; t < nf; t++) {
                    int32_t co = seek_co[t];
                    if (co < c_lo || co >= c_hi) continue;
                    int32_t sid = seek_sid[t];
                    if (ctx->pass == 0) {
                        if (row_nz || sscm_eval_entry(V, &lut, ro, co, sid, seek_v[t]) != 0.0) ctx->blk_cnt[row_off + (size_t)(co - c_lo)]++;
                    } else if (is_raw) {
                        int64_t pos = ctx->blk_cur[row_off + (size_t)(co - c_lo)]++;
                        if (ctx->idx_i64) ((int64_t *)ctx->out_indices)[pos] = ro;
                        else ((int32_t *)ctx->out_indices)[pos] = (int32_t)ro;
                        sscm_write_u32(ctx->out_data, ctx->out_kind, pos, seek_v[t]);
                    } else {
                        double vd = sscm_eval_entry(V, &lut, ro, co, sid, seek_v[t]);
                        if (ctx->nz_only && vd == 0.0) continue;
                        int64_t pos = ctx->blk_cur[row_off + (size_t)(co - c_lo)]++;
                        if (ctx->idx_i64) ((int64_t *)ctx->out_indices)[pos] = ro;
                        else ((int32_t *)ctx->out_indices)[pos] = (int32_t)ro;
                        sscm_write_val(ctx->out_data, ctx->out_kind, pos, vd);
                    }
                }
                continue;
            }

            if (!V->has_dup_cols) {
                size_t vpos = 0u;
                uint32_t m = sscm_tile(buf, &R, s, U, sc->ids, NULL, sc, &vpos);
                if (!m) continue;
                const int32_t *SSCM_RESTRICT cmap = V->col_of_stored ? V->col_of_stored : St->L.src_of_stored;
                if (ctx->pass == 0 && row_nz) {
                    for (uint32_t j = 0; j < m; j++) {
                        int32_t co = cmap[glo + sc->ids[j]];
                        if (co >= c_lo && co < c_hi) ctx->blk_cnt[row_off + (size_t)(co - c_lo)]++;
                    }
                    continue;
                }
                sscm_vh H;
                size_t vend = sscm_vhdr(buf, vpos, R.tile_end[s], m, &H);
                if (vend != R.tile_end[s]) R.corrupt = 1;
                if (!H.all_ones) sscm_values_from_vh(buf, &H, m, sc->vals);
                if (ctx->pass == 1 && is_raw) {
                    for (uint32_t j = 0; j < m; j++) {
                        int32_t co = cmap[glo + sc->ids[j]];
                        if (co < c_lo || co >= c_hi) continue;
                        int64_t pos = ctx->blk_cur[row_off + (size_t)(co - c_lo)]++;
                        if (ctx->idx_i64) ((int64_t *)ctx->out_indices)[pos] = ro;
                        else ((int32_t *)ctx->out_indices)[pos] = (int32_t)ro;
                        sscm_write_u32(ctx->out_data, ctx->out_kind, pos, H.all_ones ? 1u : sc->vals[j]);
                    }
                    continue;
                }
                int32_t sel_co[64], sel_sid[64];
                uint32_t sel_v[64];
                double vchunk_d[64];
                unsigned ns = 0u;
                for (uint32_t j = 0; j <= m; j++) {
                    if (j < m) {
                        int32_t sid = (int32_t)(glo + sc->ids[j]);
                        int32_t co = cmap[sid];
                        if (co < c_lo || co >= c_hi) continue;
                        sel_co[ns] = co;
                        sel_sid[ns] = sid;
                        if (!H.all_ones) sel_v[ns] = sc->vals[j];
                        if (++ns < 64u) continue;
                    } else if (ns == 0u) {
                        break;
                    }
                    sscm_eval_sids_chunk_f64(V, &lut, ro, sel_sid, H.all_ones ? NULL : sel_v, ns, 1, vchunk_d);
                    for (unsigned u = 0; u < ns; u++) {
                        double vd = vchunk_d[u];
                        if (ctx->nz_only && vd == 0.0) continue;
                        int32_t c = sel_co[u];
                        if (ctx->pass == 0) {
                            ctx->blk_cnt[row_off + (size_t)(c - c_lo)]++;
                        } else {
                            int64_t pos = ctx->blk_cur[row_off + (size_t)(c - c_lo)]++;
                            if (ctx->idx_i64) ((int64_t *)ctx->out_indices)[pos] = ro;
                            else ((int32_t *)ctx->out_indices)[pos] = (int32_t)ro;
                            sscm_write_val(ctx->out_data, ctx->out_kind, pos, vd);
                        }
                    }
                    ns = 0u;
                }
                continue;
            }

            uint32_t m = sscm_tile(buf, &R, s, U, sc->ids, need_v ? sc->vals : NULL, sc, NULL);
            for (uint32_t j = 0; j < m; j++) {
                int32_t sid = (int32_t)(glo + sc->ids[j]);
                uint32_t rx = (ctx->pass == 1 || ctx->nz_only) ? sc->vals[j] : 1u;
                for (int64_t d = V->col_dup_ptr[sid]; d < V->col_dup_ptr[sid + 1]; d++) {
                    int32_t co = V->col_dup_out[d];
                    if (co < c_lo || co >= c_hi) continue;
                    if (ctx->pass == 0) {
                        if (!ctx->nz_only || sscm_eval_entry(V, &lut, ro, co, sid, rx) != 0.0) ctx->blk_cnt[row_off + (size_t)(co - c_lo)]++;
                    } else if (is_raw) {
                        int64_t pos = ctx->blk_cur[row_off + (size_t)(co - c_lo)]++;
                        if (ctx->idx_i64) ((int64_t *)ctx->out_indices)[pos] = ro;
                        else ((int32_t *)ctx->out_indices)[pos] = (int32_t)ro;
                        sscm_write_u32(ctx->out_data, ctx->out_kind, pos, rx);
                    } else {
                        double vd = sscm_eval_entry(V, &lut, ro, co, sid, rx);
                        if (ctx->nz_only && vd == 0.0) continue;
                        int64_t pos = ctx->blk_cur[row_off + (size_t)(co - c_lo)]++;
                        if (ctx->idx_i64) ((int64_t *)ctx->out_indices)[pos] = ro;
                        else ((int32_t *)ctx->out_indices)[pos] = (int32_t)ro;
                        sscm_write_val(ctx->out_data, ctx->out_kind, pos, vd);
                    }
                }
            }
        }
        if (R.corrupt) { atomic_claim32(&ctx->err, SSCM_ECORRUPT); return; }
        if (sscm_job_stop_often(sc)) return;
    }
}

SSCM_UNUSED static int sscm_to_csc_fill(
    const sscm_store *St, const sscm_view *V, int nz_only,
    const int64_t *indptr, void *out_indices, int idx_i64, void *out_data, int out_kind, int nthreads
) {
    const int64_t N_out = V->n_out_rows;
    const int64_t G_out = V->n_out_cols;
    if (N_out == 0 || G_out == 0 || indptr[G_out] == 0) return SSCM_OK;

    int nt = nthreads < 1 ? 1 : (nthreads > SSCM_MAXT ? SSCM_MAXT : nthreads);
    int64_t block_rows = 4096;
    if (N_out / block_rows < (int64_t)nt * 2) {
        block_rows = N_out / ((int64_t)nt * 4);
        if (block_rows < 64) block_rows = 64;
    }
    if (block_rows > 32768) block_rows = 32768;
    if (St->L.tile_height_shift > 0u) {
        int64_t tr_align = (int64_t)1 << St->L.tile_height_shift;
        block_rows = (block_rows + tr_align - 1) & ~(tr_align - 1);
    }
    int64_t n_blocks = (N_out + block_rows - 1) / block_rows;

#if defined(__CPROVER__) && defined(SSCM_VAL_CSC_FULL_TILE)
    int use_seek = 0;
#else
    int use_seek = (!St->L.tile_height_shift && G_out <= 64 && !V->has_dup_cols);
#endif
    sscm_store St_loc;
    int32_t *tmp_sos = NULL;
    int rc = sscm_store_with_sos(St, !V->col_of_stored, St->L.n_cols, nt, &St_loc, &tmp_sos);
    if (rc != SSCM_OK) return rc;
    St = &St_loc;

    sscm_csc_seek_plan seek_plan;
    if (use_seek) sscm_build_csc_seek_plan(St, V, &seek_plan);
    sscm_mono_info mono = {0};
    if (nz_only) sscm_build_mono_info(St, V, &mono);

    size_t max_win = ((size_t)48 << 20) / ((size_t)n_blocks * sizeof(int64_t));
    if (max_win < 64u) max_win = 64u;
    if (max_win > (size_t)G_out) max_win = (size_t)G_out;

    uint32_t *blk_cnt = (uint32_t *)malloc((size_t)n_blocks * max_win * sizeof(uint32_t));
    int64_t *blk_cur = (int64_t *)malloc((size_t)n_blocks * max_win * sizeof(int64_t));
    if (!blk_cnt || !blk_cur) { free(tmp_sos); free(blk_cnt); free(blk_cur); return SSCM_ENOMEM; }

    sscm_scratch_spec spec = {sscm_tile_buf_len(St), 0u};

    for (int64_t c0 = 0; c0 < G_out; c0 += (int64_t)max_win) {
        int64_t c1 = (c0 + (int64_t)max_win < G_out) ? (c0 + (int64_t)max_win) : G_out;
        if (indptr[c1] == indptr[c0]) continue;
        size_t win_w = (size_t)(c1 - c0);
        memset(blk_cnt, 0, (size_t)n_blocks * win_w * sizeof(uint32_t));

        sscm_csc_win_ctx ctx = {
            St, V, nz_only, &mono, use_seek, use_seek ? &seek_plan : NULL,
            (int32_t)c0, (int32_t)c1, block_rows, blk_cnt, blk_cur,
            out_indices, idx_i64, out_data, out_kind, 0, 0
        };
        rc = St->L.tile_height_shift
                 ? sscm_parallel_for(n_blocks, nt, sscm_csc_win_item_tr, &ctx, &spec)
                 : sscm_parallel_for(n_blocks, nt, sscm_csc_win_item, &ctx, &spec);
        int err = atomic_get32(&ctx.err);
        if (rc == SSCM_OK && err != 0) rc = err;
        if (rc != SSCM_OK) break;

        int mismatch = 0;
        for (size_t w = 0u; w < win_w; w++) {
            int64_t acc = indptr[c0 + (int64_t)w];
            for (int64_t b = 0; b < n_blocks; b++) {
                blk_cur[(size_t)b * win_w + w] = acc;
                acc += (int64_t)blk_cnt[(size_t)b * win_w + w];
            }
            if (acc != indptr[c0 + (int64_t)w + 1]) { mismatch = 1; break; }
        }
        if (mismatch) { rc = SSCM_ECORRUPT; break; }

        ctx.pass = 1;
        rc = St->L.tile_height_shift
                 ? sscm_parallel_for(n_blocks, nt, sscm_csc_win_item_tr, &ctx, &spec)
                 : sscm_parallel_for(n_blocks, nt, sscm_csc_win_item, &ctx, &spec);
        err = atomic_get32(&ctx.err);
        if (rc == SSCM_OK && err != 0) rc = err;
        if (rc != SSCM_OK) break;
    }

    free(tmp_sos);
    free(blk_cnt);
    free(blk_cur);
    return rc;
}

/* ---------------------------------------------------------------- 3. Dense Fill (`sscm_to_dense`) */

typedef struct {
    const sscm_store *St;
    const sscm_view *V;
    int use_seek;
    const sscm_csc_seek_plan *seek_plan;
    void *out;
    int out_kind;
    int col_major; /* 0 = C row-major, 1 = F col-major */
    int64_t block_rows;
    atomic_i32 err;
} sscm_dense_ctx;

static void sscm_dense_item(void *vctx, int64_t blk, sscm_scratch *sc) {
    sscm_dense_ctx *ctx = (sscm_dense_ctx *)vctx;
    const sscm_store *St = ctx->St;
    const sscm_view *V = ctx->V;
    const int64_t N_out = V->n_out_rows;
    const int64_t G_out = V->n_out_cols;
    const int is_raw = (V->eval_mode == SSCM_EVAL_RAW);
    const int out_kind = ctx->out_kind;
    const int row_uniform_one = (V->eval_mode != SSCM_EVAL_INLINE && !V->c_post);
    const int64_t r0 = blk * ctx->block_rows;
    const int64_t r1 = (r0 + ctx->block_rows < N_out) ? (r0 + ctx->block_rows) : N_out;

    if (!ctx->col_major) {
        sscm_zero_typed(ctx->out, out_kind, (size_t)(r0 * G_out), (size_t)((r1 - r0) * G_out));
    }

    sscm_row_lut lut = {0};
    int32_t seek_co[64], seek_sid[64];
    uint32_t seek_v[64];

    for (int64_t ro = r0; ro < r1; ro++) {
        int64_t sr = sscm_view_stored_row(St, V, ro);
        sscm_rec R;
        const uint8_t *buf = sscm_rec_open_mask(St, sr, V->want_mask, &R);
        uint64_t mk = R.tile_mask & V->want_mask;
        if (!mk) {
            if (sscm_job_stop_often(sc)) return;
            continue;
        }
        if (V->eval_mode == SSCM_EVAL_LUT) sscm_lut_init(&lut, V, ro);
        double w1_d = is_raw ? 1.0 : lut.w1;
        float w1_f32 = is_raw ? 1.0f : lut.w1_f32;

        for (; mk; mk &= mk - 1ULL) {
            int s = ctz64(mk);
            uint32_t glo = (uint32_t)St->L.col_cuts[s];
            uint32_t U = sscm_tile_width(St, s);

            if (ctx->use_seek) {
                uint32_t nf = sscm_seek_seg_entries(buf, &R, s, glo, U, ctx->seek_plan, 1, sc,
                                                    seek_co, seek_sid, seek_v);
                for (uint32_t t = 0; t < nf; t++) {
                    int32_t co = seek_co[t];
                    int64_t dst = ctx->col_major ? ((int64_t)co * N_out + ro) : (ro * G_out + (int64_t)co);
                    if (is_raw) sscm_write_u32(ctx->out, out_kind, dst, seek_v[t]);
                    else sscm_write_val(ctx->out, out_kind, dst, sscm_eval_entry(V, &lut, ro, co, seek_sid[t], seek_v[t]));
                }
                continue;
            }

            if (V->has_dup_cols) {
                uint32_t m = sscm_tile(buf, &R, s, U, sc->ids, sc->vals, sc, NULL);
                for (uint32_t j = 0; j < m; j++) {
                    int32_t sid = (int32_t)(glo + sc->ids[j]);
                    uint32_t rx = sc->vals[j];
                    for (int64_t d = V->col_dup_ptr[sid]; d < V->col_dup_ptr[sid + 1]; d++) {
                        int32_t co = V->col_dup_out[d];
                        int64_t dst = ctx->col_major ? ((int64_t)co * N_out + ro) : (ro * G_out + (int64_t)co);
                        if (is_raw) sscm_write_u32(ctx->out, out_kind, dst, rx);
                        else sscm_write_val(ctx->out, out_kind, dst, sscm_eval_entry(V, &lut, ro, co, sid, rx));
                    }
                }
                continue;
            }

            size_t vpos = 0u;
            uint32_t m = sscm_tile(buf, &R, s, U, sc->ids, NULL, sc, &vpos);
            if (!m) continue;
            sscm_vh H;
            sscm_vhdr(buf, vpos, R.tile_end[s], m, &H);
            const int full_seg = (!V->col_of_stored || V->tile_col_all[s]);
            const int32_t *SSCM_RESTRICT cmap_base = V->col_of_stored ? V->col_of_stored : St->L.src_of_stored;

            /* Zero-staging fast path when all entries in tile `s` have value 1 under a row-uniform transform */
            if (row_uniform_one && H.all_ones) {
                if (!ctx->col_major && out_kind == SSCM_OK_F32) {
                    float *SSCM_RESTRICT out_f = (float *)ctx->out;
                    int64_t rbase = ro * G_out;
                    if (full_seg) for (uint32_t j = 0; j < m; j++) out_f[rbase + cmap_base[glo + sc->ids[j]]] = w1_f32;
                    else for (uint32_t j = 0; j < m; j++) { int32_t co = cmap_base[glo + sc->ids[j]]; if (co >= 0) out_f[rbase + co] = w1_f32; }
                } else if (!ctx->col_major && out_kind == SSCM_OK_F64) {
                    double *SSCM_RESTRICT out_d = (double *)ctx->out;
                    int64_t rbase = ro * G_out;
                    if (full_seg) for (uint32_t j = 0; j < m; j++) out_d[rbase + cmap_base[glo + sc->ids[j]]] = w1_d;
                    else for (uint32_t j = 0; j < m; j++) { int32_t co = cmap_base[glo + sc->ids[j]]; if (co >= 0) out_d[rbase + co] = w1_d; }
                } else {
                    for (uint32_t j = 0; j < m; j++) {
                        int32_t co = cmap_base[glo + sc->ids[j]];
                        if (co < 0) continue;
                        int64_t dst = ctx->col_major ? ((int64_t)co * N_out + ro) : (ro * G_out + (int64_t)co);
                        if (is_raw) sscm_write_u32(ctx->out, out_kind, dst, 1u);
                        else sscm_write_val(ctx->out, out_kind, dst, w1_d);
                    }
                }
                continue;
            }

            int32_t *SSCM_RESTRICT hit_co = (int32_t *)sc->x;
            uint32_t *SSCM_RESTRICT hit_j = sc->aux;
            uint32_t hits = 0u;
            if (full_seg) {
                for (uint32_t j = 0; j < m; j++) hit_co[j] = cmap_base[glo + sc->ids[j]];
                hits = m;
                if (!H.all_ones) sscm_values_from_vh(buf, &H, m, sc->vals);
                if (!row_uniform_one) {
                    int32_t *SSCM_RESTRICT hit_sid = (int32_t *)sc->aux;
                    for (uint32_t j = 0; j < m; j++) hit_sid[j] = (int32_t)(glo + sc->ids[j]);
                }
            } else {
                for (uint32_t j = 0; j < m; j++) {
                    int32_t co = cmap_base[glo + sc->ids[j]];
                    if (co >= 0) { hit_co[hits] = co; hit_j[hits] = j; hits++; }
                }
                if (!hits) continue;
                if (!H.all_ones) {
                    if (hits <= 8u || (uint64_t)hits * 8ULL < (uint64_t)m) {
                        for (uint32_t h = 0; h < hits; h++) sc->vals[h] = sscm_value_at_vh(buf, &H, m, hit_j[h]);
                    } else {
                        sscm_values_from_vh(buf, &H, m, sc->vals);
                        if (hits < m) for (uint32_t h = 0; h < hits; h++) sc->vals[h] = sc->vals[hit_j[h]];
                    }
                }
                if (!row_uniform_one) {
                    int32_t *SSCM_RESTRICT hit_sid = (int32_t *)sc->aux;
                    for (uint32_t h = 0; h < hits; h++) hit_sid[h] = (int32_t)(glo + sc->ids[hit_j[h]]);
                }
            }

            if (row_uniform_one) {
                if (!ctx->col_major && out_kind == SSCM_OK_F32) {
                    float *SSCM_RESTRICT out_f = (float *)ctx->out;
                    int64_t rbase = ro * G_out;
                    if (is_raw) {
                        for (uint32_t h = 0; h < hits; h++) out_f[rbase + hit_co[h]] = (float)sc->vals[h];
                    } else {
                        float vchunk_f[64];
                        for (uint32_t o = 0; o < hits; o += 64u) {
                            unsigned e = (hits - o < 64u) ? (hits - o) : 64u;
                            sscm_eval_lut_chunk_f32(&lut, V, sc->vals + o, vchunk_f, e);
                            for (unsigned u = 0; u < e; u++) out_f[rbase + hit_co[o + u]] = vchunk_f[u];
                        }
                    }
                } else if (!ctx->col_major && out_kind == SSCM_OK_F64) {
                    double *SSCM_RESTRICT out_d = (double *)ctx->out;
                    int64_t rbase = ro * G_out;
                    if (is_raw) {
                        for (uint32_t h = 0; h < hits; h++) out_d[rbase + hit_co[h]] = (double)sc->vals[h];
                    } else {
                        double vchunk_d[64];
                        for (uint32_t o = 0; o < hits; o += 64u) {
                            unsigned e = (hits - o < 64u) ? (hits - o) : 64u;
                            sscm_eval_lut_chunk_f64(&lut, V, sc->vals + o, vchunk_d, e);
                            for (unsigned u = 0; u < e; u++) out_d[rbase + hit_co[o + u]] = vchunk_d[u];
                        }
                    }
                } else {
                    double vchunk_d[64];
                    for (uint32_t o = 0; o < hits; o += 64u) {
                        unsigned e = (hits - o < 64u) ? (hits - o) : 64u;
                        if (!is_raw) sscm_eval_lut_chunk_f64(&lut, V, sc->vals + o, vchunk_d, e);
                        for (unsigned u = 0; u < e; u++) {
                            int32_t co = hit_co[o + u];
                            int64_t dst = ctx->col_major ? ((int64_t)co * N_out + ro) : (ro * G_out + (int64_t)co);
                            if (is_raw) sscm_write_u32(ctx->out, out_kind, dst, sc->vals[o + u]);
                            else sscm_write_val(ctx->out, out_kind, dst, vchunk_d[u]);
                        }
                    }
                }
            } else {
                const int32_t *SSCM_RESTRICT hit_sid = (const int32_t *)sc->aux;
                double vchunk_d[64];
                for (uint32_t o = 0; o < hits; o += 64u) {
                    unsigned e = (hits - o < 64u) ? (hits - o) : 64u;
                    sscm_eval_sids_chunk_f64(V, &lut, ro, hit_sid + o, H.all_ones ? NULL : (sc->vals + o), e, 1, vchunk_d);
                    if (!ctx->col_major && out_kind == SSCM_OK_F32) {
                        float *SSCM_RESTRICT out_f = (float *)ctx->out;
                        int64_t rbase = ro * G_out;
                        for (unsigned u = 0; u < e; u++) out_f[rbase + hit_co[o + u]] = (float)vchunk_d[u];
                    } else if (!ctx->col_major && out_kind == SSCM_OK_F64) {
                        double *SSCM_RESTRICT out_d = (double *)ctx->out;
                        int64_t rbase = ro * G_out;
                        for (unsigned u = 0; u < e; u++) out_d[rbase + hit_co[o + u]] = vchunk_d[u];
                    } else {
                        for (unsigned u = 0; u < e; u++) {
                            int32_t c = hit_co[o + u];
                            int64_t dst = ctx->col_major ? ((int64_t)c * N_out + ro) : (ro * G_out + (int64_t)c);
                            sscm_write_val(ctx->out, out_kind, dst, vchunk_d[u]);
                        }
                    }
                }
            }
        }
        if (sscm_job_stop_often(sc)) return;
    }
}

SSCM_UNUSED static int sscm_to_dense(
    const sscm_store *St, const sscm_view *V, void *out, int out_kind, int col_major, int nthreads
) {
    const int64_t N_out = V->n_out_rows;
    const int64_t G_out = V->n_out_cols;
    if (N_out == 0 || G_out == 0) return SSCM_OK;
    if (col_major || St->total_nnz == 0ULL || V->want_mask == 0ULL) {
        sscm_zero_typed(out, out_kind, 0u, (size_t)N_out * (size_t)G_out);
        if (St->total_nnz == 0ULL || V->want_mask == 0ULL) return SSCM_OK;
    }
    int nt = nthreads < 1 ? 1 : (nthreads > SSCM_MAXT ? SSCM_MAXT : nthreads);
    int64_t block_rows = 256;
    if (N_out / block_rows < (int64_t)nt * 2) {
        block_rows = N_out / ((int64_t)nt * 4);
        if (block_rows < 32) block_rows = 32;
    }
    if (St->L.tile_height_shift > 0u) {
        int64_t tr_align = (int64_t)1 << St->L.tile_height_shift;
        block_rows = (block_rows + tr_align - 1) & ~(tr_align - 1);
    }
    int64_t n_blocks = (N_out + block_rows - 1) / block_rows;
    int use_seek = (!St->L.tile_height_shift && G_out <= 64 && V->col_of_stored != NULL && !V->has_dup_cols && St->L.n_cols > 128);
    sscm_store St_loc;
    int32_t *tmp_sos = NULL;
    int rc = sscm_store_with_sos(St, !V->col_of_stored, St->L.col_cuts[St->L.grid_cols], nt, &St_loc, &tmp_sos);
    if (rc != SSCM_OK) return rc;
    sscm_csc_seek_plan seek_plan;
    if (use_seek) sscm_build_csc_seek_plan(&St_loc, V, &seek_plan);
    sscm_dense_ctx ctx = {&St_loc, V, use_seek, use_seek ? &seek_plan : NULL, out, out_kind, col_major, block_rows, 0};
    sscm_scratch_spec spec = {sscm_tile_buf_len(&St_loc), 0u};
    rc = St_loc.L.tile_height_shift
             ? sscm_parallel_for(n_blocks, nt, sscm_dense_item_tr, &ctx, &spec)
             : sscm_parallel_for(n_blocks, nt, sscm_dense_item, &ctx, &spec);
    free(tmp_sos);
    int err = atomic_get32(&ctx.err);
    return (rc == SSCM_OK && err != 0) ? err : rc;
}

/* ---------------------------------------------------------------- 4. Compressed Grid-Row Batch Packer (`sscm_pack_grid_rows_core`) */

typedef struct {
    const sscm_store *St;
    const int64_t *rows;
    const uint64_t *dst_off;
    uint8_t *dst;
    int64_t n;
    int64_t block;
} sscm_pack_batch_ctx;

static void sscm_pack_batch_item(void *vctx, int64_t blk, sscm_scratch *sc) {
    (void)sc;
    const sscm_pack_batch_ctx *ctx = (const sscm_pack_batch_ctx *)vctx;
    const sscm_store *St = ctx->St;
    int64_t i0 = blk * ctx->block;
    int64_t i1 = i0 + ctx->block < ctx->n ? (i0 + ctx->block) : ctx->n;
    for (int64_t i = i0; i < i1; i++) {
        int64_t r = ctx->rows[i];
        int64_t sr = sscm_stored_of_row_at(St, r);
        uint64_t s0, s1;
        sscm_rbo_pair(St, sr, &s0, &s1);
        if (s1 > s0) {
            memcpy(ctx->dst + ctx->dst_off[i], St->data + s0, (size_t)(s1 - s0));
        }
    }
}

SSCM_UNUSED static int sscm_pack_grid_rows_core(
    const sscm_store *St,
    const int64_t *rows,
    size_t B,
    uint8_t *out_buf,
    size_t out_cap,
    uint64_t *out_rbo,
    uint32_t *out_gr_nnz,
    int nthreads,
    int64_t *out_bytes
) {
    if (!St || !out_bytes || !out_rbo || (B > 0u && (!rows || !out_gr_nnz)) || St->L.tile_height_shift > 0u) {
        return SSCM_EINVAL;
    }
    const int64_t N = St->n_rows;
    uint64_t cur = 0ULL;
    out_rbo[0] = 0ULL;
    for (size_t i = 0u; i < B; i++) {
        int64_t r = rows[i];
        if (r < 0 || r >= N) return SSCM_EINVAL;
        int64_t sr = sscm_stored_of_row_at(St, r);
        uint64_t s0, s1;
        sscm_rbo_pair(St, sr, &s0, &s1);
        cur += (s1 - s0);
        out_rbo[i + 1u] = cur;
        out_gr_nnz[i] = sscm_grid_row_nnz_at(St, sr);
    }

    uint64_t aligned = (cur + 7ULL) & ~7ULL;
    uint64_t padded = aligned + 256ULL;
    if ((uint64_t)out_cap < padded || !out_buf) {
        *out_bytes = -(int64_t)padded;
        return SSCM_OK;
    }

    int rc = SSCM_OK;
    if (B > 0u && cur > 0ULL) {
        if (nthreads <= 1 || B < 256u || cur < (256ULL << 10)) {
            sscm_pack_batch_ctx ctx = {St, rows, out_rbo, out_buf, (int64_t)B, (int64_t)B};
            sscm_pack_batch_item(&ctx, 0, NULL);
        } else {
            int nt = nthreads > SSCM_MAXT ? SSCM_MAXT : nthreads;
            int64_t block = ((int64_t)B + (int64_t)nt * 4 - 1) / ((int64_t)nt * 4);
            if (block < 64) block = 64;
            int64_t nblk = ((int64_t)B + block - 1) / block;
            sscm_pack_batch_ctx ctx = {St, rows, out_rbo, out_buf, (int64_t)B, block};
            sscm_scratch_spec spec = {0u, 0u};
            rc = sscm_parallel_for(nblk, nt, sscm_pack_batch_item, &ctx, &spec);
        }
    }
    memset(out_buf + cur, 0, (size_t)(padded - cur));
    *out_bytes = (int64_t)padded;
    return rc;
}

#endif /* SSCM_OPS_CONVERT_H */
