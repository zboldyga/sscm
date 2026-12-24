/* ops_row_tiles.h: Multi-row tile (`L.tile_height_shift in 1..6`, `B = 1 << tr_shift`) compute,
   reduction, SpMM, and conversion worker kernels for ultra-sparse count matrices.
   Included at the end of `ops_impl.h` so zero instructions or branches are added inside any `B == 1` loop. */
#if defined(SSCM_TR_SCALAR)

SSCM_INLINE void SSCM_TR_SFX(sscm_tr_matmul_tile_fast)(
    const sscm_view *V, int is_raw, int is_inline, int apply_c_post, unsigned tr_shift, uint32_t tr_mask,
    int64_t ro_base, int64_t b_cnt, uint32_t glo, uint32_t m, int all_ones,
    const uint32_t *SSCM_RESTRICT ids, const uint32_t *SSCM_RESTRICT vals,
    SSCM_LUT_ARR_T luts, uint64_t *lut_ready, const uint16_t *tr_codes,
    const SSCM_TR_SCALAR *SSCM_RESTRICT W_st, int K,
    SSCM_TR_SCALAR *SSCM_RESTRICT Y, int64_t ldy
) {
    if (!is_inline) {
        for (uint32_t j = 0; j < m; j++) {
            uint32_t pid = ids[j];
            uint32_t lr = pid & tr_mask;
            if ((int64_t)lr >= b_cnt) continue;
            int32_t sid = (int32_t)(glo + (pid >> tr_shift));
            if (V->col_of_stored && V->col_of_stored[sid] < 0) continue;
            uint32_t rx = all_ones ? 1u : vals[j];
            double vd = is_raw ? (double)rx : sscm_eval_tr_lut(luts, lut_ready, tr_codes, V, ro_base, lr, rx);
            SSCM_TR_SCALAR v = (SSCM_TR_SCALAR)((apply_c_post && V->c_post) ? vd * V->c_post_st[sid] : vd);
            size_t y_off = (size_t)((ro_base + (int64_t)lr) * ldy);
            size_t w_off = (size_t)sid * (size_t)K;
            SSCM_VEC_LOOP
            for (int k = 0; k < K; k++) Y[y_off + (size_t)k] += v * W_st[w_off + (size_t)k];
        }
        return;
    }
    uint8_t c_lr[64];
    int32_t c_sid[64];
    uint32_t c_val[64];
    SSCM_TR_SCALAR c_wv[64];
    unsigned nc = 0u;
    for (uint32_t j = 0; j <= m; j++) {
        if (j < m) {
            uint32_t pid = ids[j];
            uint32_t lr = pid & tr_mask;
            if ((int64_t)lr >= b_cnt) continue;
            int32_t sid = (int32_t)(glo + (pid >> tr_shift));
            if (V->col_of_stored && V->col_of_stored[sid] < 0) continue;
            c_lr[nc] = (uint8_t)lr;
            c_sid[nc] = sid;
            if (!all_ones) c_val[nc] = vals[j];
            if (++nc < 64u) continue;
        } else if (nc == 0u) {
            break;
        }
        SSCM_TR_EVAL_TILE_INLINE(V, ro_base, c_lr, c_sid, all_ones ? NULL : c_val, nc, apply_c_post, c_wv);
        for (unsigned u = 0u; u < nc; u++) {
            SSCM_TR_SCALAR v = c_wv[u];
            size_t y_off = (size_t)((ro_base + (int64_t)c_lr[u]) * ldy);
            size_t w_off = (size_t)c_sid[u] * (size_t)K;
            SSCM_VEC_LOOP
            for (int k = 0; k < K; k++) Y[y_off + (size_t)k] += v * W_st[w_off + (size_t)k];
        }
        nc = 0u;
    }
}

SSCM_INLINE void SSCM_TR_SFX(sscm_tr_matmul_row_fast)(
    const sscm_view *V, sscm_row_lut *lut, int64_t ro, int apply_c_post,
    const int32_t *SSCM_RESTRICT sids, const uint32_t *SSCM_RESTRICT vals, uint32_t m,
    const SSCM_TR_SCALAR *SSCM_RESTRICT W_st, int K, SSCM_TR_SCALAR *SSCM_RESTRICT Y_base, size_t y_off
) {
    SSCM_TR_SCALAR wv[64];
    if (!V->col_of_stored) {
        for (uint32_t o = 0; o < m; o += 64u) {
            unsigned e = (m - o < 64u) ? (m - o) : 64u;
            SSCM_TR_EVAL_SIDS_CHUNK(V, lut, ro, sids + o, vals + o, e, apply_c_post, wv);
            for (unsigned j = 0; j < e; j++) {
                SSCM_TR_SCALAR v = wv[j];
                size_t w_off = (size_t)sids[o + j] * (size_t)K;
                for (int k = 0; k < K; k++) Y_base[y_off + (size_t)k] += v * W_st[w_off + (size_t)k];
            }
        }
        return;
    }
    int32_t sel_sid[64];
    uint32_t sel_v[64];
    unsigned ns = 0u;
    for (uint32_t j = 0; j <= m; j++) {
        if (j < m) {
            int32_t sid = sids[j];
            if (V->col_of_stored[sid] < 0) continue;
            sel_sid[ns] = sid;
            sel_v[ns] = vals[j];
            if (++ns < 64u) continue;
        } else if (ns == 0u) {
            break;
        }
        SSCM_TR_EVAL_SIDS_CHUNK(V, lut, ro, sel_sid, sel_v, ns, apply_c_post, wv);
        for (unsigned u = 0; u < ns; u++) {
            SSCM_TR_SCALAR v = wv[u];
            size_t w_off = (size_t)sel_sid[u] * (size_t)K;
            for (int k = 0; k < K; k++) Y_base[y_off + (size_t)k] += v * W_st[w_off + (size_t)k];
        }
        ns = 0u;
    }
}

SSCM_INLINE void SSCM_TR_SFX(sscm_tr_spmm_sparse_row_fast)(
    const sscm_view *V, sscm_row_lut *lut, int64_t ro,
    const int32_t *SSCM_RESTRICT sids, const uint32_t *SSCM_RESTRICT vals, uint32_t m,
    const int64_t *SSCM_RESTRICT st_ptr, const int32_t *SSCM_RESTRICT st_col,
    const SSCM_TR_SCALAR *SSCM_RESTRICT st_val, SSCM_TR_SCALAR *SSCM_RESTRICT Y_base, size_t y_off
) {
    SSCM_TR_SCALAR wv[64];
    for (uint32_t o = 0; o < m; o += 64u) {
        unsigned e = (m - o < 64u) ? (m - o) : 64u;
        SSCM_TR_EVAL_SIDS_CHUNK(V, lut, ro, sids + o, vals + o, e, 1, wv);
        for (unsigned j = 0; j < e; j++) {
            int32_t sid = sids[o + j];
            int64_t p0 = st_ptr[sid], p1 = st_ptr[sid + 1];
            if (p0 >= p1) continue;
            SSCM_TR_SCALAR v = wv[j];
            for (int64_t p = p0; p < p1; p++) Y_base[y_off + (size_t)st_col[p]] += v * st_val[p];
        }
    }
}

SSCM_INLINE void SSCM_TR_SFX(sscm_tr_rmatmul_tile_fast)(
    const sscm_view *V, int is_raw, int is_inline, unsigned tr_shift, uint32_t tr_mask,
    int64_t ro_base, int64_t b_cnt, uint32_t glo, uint32_t m, int all_ones,
    const uint32_t *SSCM_RESTRICT ids, const uint32_t *SSCM_RESTRICT vals,
    SSCM_LUT_ARR_T luts, uint64_t *lut_ready, const uint16_t *tr_codes,
    const SSCM_TR_SCALAR *SSCM_RESTRICT U_mat, int64_t ldu, int k0, int kt,
    SSCM_TR_SCALAR *SSCM_RESTRICT Z_base, size_t z_slot_off
) {
    if (!is_inline) {
        for (uint32_t j = 0; j < m; j++) {
            uint32_t pid = ids[j];
            uint32_t lr = pid & tr_mask;
            if ((int64_t)lr >= b_cnt) continue;
            int32_t sid = (int32_t)(glo + (pid >> tr_shift));
            if (V->col_of_stored && V->col_of_stored[sid] < 0) continue;
            uint32_t rx = all_ones ? 1u : vals[j];
            double vd = is_raw ? (double)rx : sscm_eval_tr_lut(luts, lut_ready, tr_codes, V, ro_base, lr, rx);
            SSCM_TR_SCALAR v = (SSCM_TR_SCALAR)(V->c_post ? vd * V->c_post_st[sid] : vd);
            size_t z_off = z_slot_off + (size_t)sid * (size_t)kt;
            size_t u_off = (size_t)((ro_base + (int64_t)lr) * ldu + k0);
            SSCM_VEC_LOOP
            for (int k = 0; k < kt; k++) Z_base[z_off + (size_t)k] += v * U_mat[u_off + (size_t)k];
        }
        return;
    }
    uint8_t c_lr[64];
    int32_t c_sid[64];
    uint32_t c_val[64];
    SSCM_TR_SCALAR c_wv[64];
    unsigned nc = 0u;
    for (uint32_t j = 0; j <= m; j++) {
        if (j < m) {
            uint32_t pid = ids[j];
            uint32_t lr = pid & tr_mask;
            if ((int64_t)lr >= b_cnt) continue;
            int32_t sid = (int32_t)(glo + (pid >> tr_shift));
            if (V->col_of_stored && V->col_of_stored[sid] < 0) continue;
            c_lr[nc] = (uint8_t)lr;
            c_sid[nc] = sid;
            if (!all_ones) c_val[nc] = vals[j];
            if (++nc < 64u) continue;
        } else if (nc == 0u) {
            break;
        }
        SSCM_TR_EVAL_TILE_INLINE(V, ro_base, c_lr, c_sid, all_ones ? NULL : c_val, nc, 1, c_wv);
        for (unsigned u = 0u; u < nc; u++) {
            SSCM_TR_SCALAR v = c_wv[u];
            size_t z_off = z_slot_off + (size_t)c_sid[u] * (size_t)kt;
            size_t u_off = (size_t)((ro_base + (int64_t)c_lr[u]) * ldu + k0);
            SSCM_VEC_LOOP
            for (int k = 0; k < kt; k++) Z_base[z_off + (size_t)k] += v * U_mat[u_off + (size_t)k];
        }
        nc = 0u;
    }
}

SSCM_INLINE void SSCM_TR_SFX(sscm_tr_rmatmul_row_fast)(
    const sscm_view *V, sscm_row_lut *lut, int64_t ro,
    const int32_t *SSCM_RESTRICT sids, const uint32_t *SSCM_RESTRICT vals, uint32_t m,
    const SSCM_TR_SCALAR *SSCM_RESTRICT U_base, size_t u_off, int kt,
    SSCM_TR_SCALAR *SSCM_RESTRICT Z_base, size_t z_slot_off
) {
    SSCM_TR_SCALAR wv[64];
    if (!V->col_of_stored) {
        for (uint32_t o = 0; o < m; o += 64u) {
            unsigned e = (m - o < 64u) ? (m - o) : 64u;
            SSCM_TR_EVAL_SIDS_CHUNK(V, lut, ro, sids + o, vals + o, e, 1, wv);
            for (unsigned j = 0; j < e; j++) {
                SSCM_TR_SCALAR v = wv[j];
                size_t z_off = z_slot_off + (size_t)sids[o + j] * (size_t)kt;
                for (int k = 0; k < kt; k++) Z_base[z_off + (size_t)k] += v * U_base[u_off + (size_t)k];
            }
        }
        return;
    }
    int32_t sel_sid[64];
    uint32_t sel_v[64];
    unsigned ns = 0u;
    for (uint32_t j = 0; j <= m; j++) {
        if (j < m) {
            int32_t sid = sids[j];
            if (V->col_of_stored[sid] < 0) continue;
            sel_sid[ns] = sid;
            sel_v[ns] = vals[j];
            if (++ns < 64u) continue;
        } else if (ns == 0u) {
            break;
        }
        SSCM_TR_EVAL_SIDS_CHUNK(V, lut, ro, sel_sid, sel_v, ns, 1, wv);
        for (unsigned u = 0; u < ns; u++) {
            SSCM_TR_SCALAR v = wv[u];
            size_t z_off = z_slot_off + (size_t)sel_sid[u] * (size_t)kt;
            for (int k = 0; k < kt; k++) Z_base[z_off + (size_t)k] += v * U_base[u_off + (size_t)k];
        }
        ns = 0u;
    }
}

SSCM_INLINE void SSCM_TR_SFX(sscm_tr_dense_row_uniform)(
    const sscm_store *St, const sscm_view *V, sscm_row_lut *lut, int is_raw,
    const int32_t *SSCM_RESTRICT sids, const uint32_t *SSCM_RESTRICT vals, uint32_t m,
    SSCM_TR_SCALAR *SSCM_RESTRICT rptr
) {
    SSCM_TR_SCALAR vchunk[64];
    if (!V->col_of_stored) {
        const int32_t *SSCM_RESTRICT sos = St->L.src_of_stored;
        if (is_raw) {
            for (uint32_t j = 0; j < m; j++) rptr[sos[sids[j]]] = (SSCM_TR_SCALAR)vals[j];
        } else {
            for (uint32_t o = 0; o < m; o += 64u) {
                unsigned e = (m - o < 64u) ? (m - o) : 64u;
                SSCM_TR_EVAL_LUT_CHUNK(lut, V, vals + o, vchunk, e);
                for (unsigned j = 0; j < e; j++) rptr[sos[sids[o + j]]] = vchunk[j];
            }
        }
        return;
    }
    if (is_raw) {
        for (uint32_t j = 0; j < m; j++) {
            int32_t co = V->col_of_stored[sids[j]];
            if (co >= 0) rptr[co] = (SSCM_TR_SCALAR)vals[j];
        }
        return;
    }
    int32_t sel_co[64];
    uint32_t sel_v[64];
    unsigned ns = 0u;
    for (uint32_t j = 0; j <= m; j++) {
        if (j < m) {
            int32_t co = V->col_of_stored[sids[j]];
            if (co < 0) continue;
            sel_co[ns] = co;
            sel_v[ns] = vals[j];
            if (++ns < 64u) continue;
        } else if (ns == 0u) {
            break;
        }
        SSCM_TR_EVAL_LUT_CHUNK(lut, V, sel_v, vchunk, ns);
        for (unsigned u = 0; u < ns; u++) rptr[sel_co[u]] = vchunk[u];
        ns = 0u;
    }
}

#undef SSCM_TR_SCALAR
#undef SSCM_TR_SFX
#undef SSCM_TR_EVAL_TILE_INLINE
#undef SSCM_TR_EVAL_SIDS_CHUNK
#undef SSCM_TR_EVAL_LUT_CHUNK

#else /* !defined(SSCM_TR_SCALAR) */

#ifndef SSCM_OPS_ROW_TILES_H
#define SSCM_OPS_ROW_TILES_H

#ifndef SSCM_TR_LUT_CAP
#ifdef __CPROVER__
#define SSCM_TR_LUT_CAP 4
#else
#define SSCM_TR_LUT_CAP 64
#endif
#endif

#define SSCM_TR_SCALAR float
#define SSCM_TR_SFX(name) name##_f32
#define SSCM_TR_EVAL_TILE_INLINE sscm_eval_tile_inline_chunk_f32
#define SSCM_TR_EVAL_SIDS_CHUNK  sscm_eval_sids_chunk_f32
#define SSCM_TR_EVAL_LUT_CHUNK   sscm_eval_lut_chunk_f32
#include "ops_row_tiles.h"

#define SSCM_TR_SCALAR double
#define SSCM_TR_SFX(name) name##_f64
#define SSCM_TR_EVAL_TILE_INLINE sscm_eval_tile_inline_chunk_f64
#define SSCM_TR_EVAL_SIDS_CHUNK  sscm_eval_sids_chunk_f64
#define SSCM_TR_EVAL_LUT_CHUNK   sscm_eval_lut_chunk_f64
#include "ops_row_tiles.h"

/* ---------------------------------------------------------------- Shared Multi-Row Tile Helpers */

SSCM_INLINE int sscm_tr_fetch_row(
    sscm_tr_cache *cache, const sscm_store *St, int64_t sr, uint64_t mask,
    int need_vals, int share, sscm_scratch *sc, atomic_i32 *err_ptr,
    const int32_t **out_sids, const uint32_t **out_vals, uint32_t *out_m
) {
    int rc = sscm_tr_get_row(cache, St, sr, mask, need_vals, share, sc, out_sids, out_vals, out_m);
    if (SSCM_UNLIKELY(rc != SSCM_OK)) {
        atomic_claim32(err_ptr, rc);
        return rc;
    }
    if (SSCM_UNLIKELY(cache->corrupt)) {
        atomic_claim32(err_ptr, SSCM_ECORRUPT);
        return SSCM_ECORRUPT;
    }
    return SSCM_OK;
}

SSCM_INLINE int64_t sscm_tr_sid_cols(
    const sscm_store *St, const sscm_view *V, int32_t sid,
    int32_t *single_co, const int32_t **out_cols
) {
    if (!V->col_of_stored) {
        *single_co = St->L.src_of_stored[sid];
        *out_cols = single_co;
        return 1;
    }
    if (!V->has_dup_cols) {
        int32_t co = V->col_of_stored[sid];
        if (co < 0) return 0;
        *single_co = co;
        *out_cols = single_co;
        return 1;
    }
    int64_t d0 = V->col_dup_ptr[sid], d1 = V->col_dup_ptr[sid + 1];
#ifdef __CPROVER__
    static int32_t cbmc_dup_cols_buf[16];
    int64_t dc = d1 - d0;
#ifndef SSCM_CBMC_COVER_PASS
    __CPROVER_assert(dc >= 0 && dc <= 16, "cbmc tr_sid_cols dup <= 16");
#endif
    for (int64_t d = 0; d < dc; d++) cbmc_dup_cols_buf[d] = V->col_dup_out[d0 + d];
    *out_cols = cbmc_dup_cols_buf;
    return dc;
#else
    *out_cols = V->col_dup_out + d0;
    return d1 - d0;
#endif
}

/* ---------------------------------------------------------------- 0. Lazy Per-Row Metadata Extractor */

typedef struct {
    const sscm_store *St;
    uint32_t *out_cnnz; /* [N] or NULL */
    uint64_t *out_ctot; /* [N] or NULL */
    int64_t block_phys;
    atomic_i32 err;
} sscm_fill_stats_tr_ctx;

static void sscm_fill_stats_tr_item(void *vctx, int64_t blk, sscm_scratch *sc) {
    sscm_fill_stats_tr_ctx *ctx = (sscm_fill_stats_tr_ctx *)vctx;
    if (atomic_get32(&ctx->err)) return;
    const sscm_store *St = ctx->St;
    const unsigned tr_shift = St->L.tile_height_shift;
    const int64_t B = (int64_t)1 << tr_shift;
    const uint32_t tr_mask = (uint32_t)B - 1u;
    const int64_t ps0 = blk * ctx->block_phys;
    const int64_t ps1 = (ps0 + ctx->block_phys < St->grid_rows) ? (ps0 + ctx->block_phys) : St->grid_rows;

    for (int64_t ps = ps0; ps < ps1; ps++) {
        if (sscm_grid_row_nnz_at(St, ps) == 0u) continue;
        sscm_rec R;
        const uint8_t *buf = sscm_rec_open_tr(St, ps, ~0ULL, &R);
        if (R.corrupt) { atomic_claim32(&ctx->err, SSCM_ECORRUPT); return; }
        uint32_t l_nnz[64] = {0};
        uint64_t l_tot[64] = {0};

        for (uint64_t mk = R.tile_mask; mk; mk &= mk - 1ULL) {
            int s = ctz64(mk);
            uint32_t U_phys = sscm_tile_width(St, s) << tr_shift;
            uint32_t m = sscm_tile(buf, &R, s, U_phys, sc->ids, ctx->out_ctot ? sc->vals : NULL, sc, NULL);
            if (R.corrupt) { atomic_claim32(&ctx->err, SSCM_ECORRUPT); return; }
            if (ctx->out_ctot) {
                for (uint32_t j = 0; j < m; j++) {
                    uint32_t lr = sc->ids[j] & tr_mask;
                    l_nnz[lr]++;
                    l_tot[lr] += sc->vals[j];
                }
            } else {
                for (uint32_t j = 0; j < m; j++) l_nnz[sc->ids[j] & tr_mask]++;
            }
        }
        int64_t sr_base = ps << tr_shift;
        int64_t b_cnt = (St->n_rows - sr_base < B) ? (St->n_rows - sr_base) : B;
        if (ctx->out_cnnz) {
            for (int64_t lr = 0; lr < b_cnt; lr++) ctx->out_cnnz[sr_base + lr] = l_nnz[lr];
        }
        if (ctx->out_ctot) {
            for (int64_t lr = 0; lr < b_cnt; lr++) ctx->out_ctot[sr_base + lr] = l_tot[lr];
        }
        if (sscm_job_stop_often(sc)) return;
    }
}

SSCM_UNUSED static int sscm_fill_row_stats_tr(
    const sscm_store *St, int nthreads, uint32_t *out_cnnz, uint64_t *out_ctot
) {
    const int64_t N = St->n_rows;
    if (out_cnnz && N > 0) memset(out_cnnz, 0, sizeof(uint32_t) * (size_t)N);
    if (out_ctot && N > 0) memset(out_ctot, 0, sizeof(uint64_t) * (size_t)N);
    if (N == 0 || St->total_nnz == 0ULL || (!out_cnnz && !out_ctot)) return SSCM_OK;

    int nt = nthreads < 1 ? 1 : (nthreads > SSCM_MAXT ? SSCM_MAXT : nthreads);
    int64_t block_phys = 512;
    if (St->grid_rows / block_phys < (int64_t)nt * 2) {
        block_phys = St->grid_rows / ((int64_t)nt * 4);
        if (block_phys < 16) block_phys = 16;
    }
    int64_t n_blocks = (St->grid_rows + block_phys - 1) / block_phys;
    sscm_fill_stats_tr_ctx ctx = {St, out_cnnz, out_ctot, block_phys, 0};
    sscm_scratch_spec spec = {sscm_tile_buf_len(St), 0u};
    int rc = sscm_parallel_for(n_blocks, nt, sscm_fill_stats_tr_item, &ctx, &spec);
    int err = atomic_get32(&ctx.err);
    return (rc == SSCM_OK && err != 0) ? err : rc;
}

/* ---------------------------------------------------------------- 1. Raw QC Scanner (`sscm_scan_raw`) */

static void sscm_scan_raw_item_tr(void *vctx, int64_t blk, sscm_scratch *sc) {
    sscm_scan_raw_ctx *ctx = (sscm_scan_raw_ctx *)vctx;
    if (atomic_get32(&ctx->err)) return;
    const sscm_store *St = ctx->St;
    const unsigned tr_shift = St->L.tile_height_shift;
    const int64_t B = (int64_t)1 << tr_shift;
    const uint32_t tr_mask = (uint32_t)B - 1u;
    const int32_t G = St->L.n_cols;
    const int64_t ps0 = blk * ctx->block_rows;
    const int64_t ps1 = (ps0 + ctx->block_rows < St->grid_rows) ? (ps0 + ctx->block_rows) : St->grid_rows;

    uint64_t *gnnz = NULL;
    uint64_t *gsum = NULL;
    double *gsumsq = NULL;
    if (ctx->use_slot && sc->slot < ctx->n_slots) {
        size_t base = (size_t)sc->slot * (size_t)G;
        if (ctx->slot_gnnz) gnnz = ctx->slot_gnnz + base;
        if (ctx->slot_gsum) gsum = ctx->slot_gsum + base;
        if (ctx->slot_gsumsq) gsumsq = ctx->slot_gsumsq + base;
    } else if (sc->extra) {
        char *p = (char *)sc->extra;
        size_t bg64 = (((size_t)G * sizeof(uint64_t)) + 63u) & ~(size_t)63u;
        if (ctx->out_gnnz_st) { gnnz = (uint64_t *)p; memset(gnnz, 0, (size_t)G * sizeof(uint64_t)); p += bg64; }
        if (ctx->out_gsum_st) { gsum = (uint64_t *)p; memset(gsum, 0, (size_t)G * sizeof(uint64_t)); p += bg64; }
        if (ctx->out_gsumsq_st) { gsumsq = (double *)p; memset(gsumsq, 0, (size_t)G * sizeof(double)); }
    }

    for (int64_t ps = ps0; ps < ps1; ps++) {
        uint64_t msum[64] = {0};
        sscm_rec R;
        const uint8_t *buf = sscm_rec_open_tr(St, ps, ~0ULL, &R);
        if (R.corrupt) { atomic_claim32(&ctx->err, SSCM_ECORRUPT); return; }
        for (uint64_t mk = R.tile_mask; mk; mk &= mk - 1ULL) {
            int s = ctz64(mk);
            uint32_t glo = (uint32_t)St->L.col_cuts[s];
            uint32_t U_phys = sscm_tile_width(St, s) << tr_shift;
            uint32_t m = sscm_tile(buf, &R, s, U_phys, sc->ids, sc->vals, sc, NULL);
            if (R.corrupt) { atomic_claim32(&ctx->err, SSCM_ECORRUPT); return; }
            for (uint32_t j = 0; j < m; j++) {
                uint32_t pid = sc->ids[j];
                uint32_t sid = glo + (pid >> tr_shift);
                uint32_t v = sc->vals[j];
                if (gnnz) gnnz[sid]++;
                if (gsum) gsum[sid] += v;
                if (gsumsq) {
                    double vd = (double)v;
                    gsumsq[sid] += vd * vd;
                }
                if (ctx->col_mask_st && ctx->col_mask_st[sid]) msum[pid & tr_mask] += v;
            }
        }
        if (ctx->out_row_mask_sum) {
            int64_t sr_base = ps << tr_shift;
            int64_t b_cnt = (St->n_rows - sr_base < B) ? (St->n_rows - sr_base) : B;
            for (int64_t lr = 0; lr < b_cnt; lr++) {
                ctx->out_row_mask_sum[sscm_row_of_stored_at(St, sr_base + lr)] = msum[lr];
            }
        }
        if (sscm_job_stop_often(sc)) return;
    }

    if (!ctx->use_slot && sc->extra && !atomic_get32(&ctx->err)) {
        mutex_lock(&ctx->merge_mu);
        if (gnnz) for (int32_t g = 0; g < G; g++) ctx->out_gnnz_st[g] += gnnz[g];
        if (gsum) for (int32_t g = 0; g < G; g++) ctx->out_gsum_st[g] += gsum[g];
        if (gsumsq) for (int32_t g = 0; g < G; g++) ctx->out_gsumsq_st[g] += gsumsq[g];
        mutex_unlock(&ctx->merge_mu);
    }
}

/* ---------------------------------------------------------------- 2. General & Exact Reductions */

SSCM_INLINE void sscm_tr_reduce_accum(
    const sscm_reduce_ctx *ctx, double v, int32_t co,
    double *rsum, double *rsumsq, int64_t *rnnz, int64_t *rcnt, double *rmin, double *rmax,
    double *csum, double *csumsq, int64_t *cnnz, int64_t *ccnt, double *cmin, double *cmax
) {
    *rsum += v;
    if (ctx->row_sumsq) *rsumsq += v * v;
    if (!ctx->nz_only || v != 0.0) (*rnnz)++;
    (*rcnt)++;
    if (ctx->row_min && v < *rmin) *rmin = v;
    if (ctx->row_max && v > *rmax) *rmax = v;
    if (ctx->want_col) sscm_accum_col_entry(v, co, ctx->nz_only, csum, csumsq, cnnz, ccnt, cmin, cmax);
}

SSCM_INLINE void sscm_reduce_proc_row_sids(
    const sscm_reduce_ctx *ctx, const sscm_view *V, sscm_row_lut *lut, int64_t ro,
    int want_row, int need_vals, int row_uniform_one, int is_raw,
    const int32_t *SSCM_RESTRICT sids, const uint32_t *SSCM_RESTRICT vals, uint32_t m,
    double *csum, double *csumsq, int64_t *cnnz, int64_t *ccnt, double *cmin, double *cmax
) {
    if (V->eval_mode == SSCM_EVAL_LUT) sscm_lut_init(lut, V, ro);
    double w1 = is_raw ? 1.0 : lut->w1;
    double rsum = 0.0, rsumsq = 0.0, rmin = INFINITY, rmax = -INFINITY;
    int64_t rnnz = 0, rcnt = 0;

    if (!need_vals) {
        if (!V->col_of_stored) {
            rnnz = rcnt = (int64_t)m;
            if (cnnz) for (uint32_t j = 0; j < m; j++) cnnz[sids[j]]++;
        } else if (!V->has_dup_cols) {
            for (uint32_t j = 0; j < m; j++) {
                int32_t co = V->col_of_stored[sids[j]];
                if (co >= 0) { rnnz++; rcnt++; if (cnnz) cnnz[co]++; }
            }
        } else {
            for (uint32_t j = 0; j < m; j++) {
                int32_t sid = sids[j];
                int64_t d0 = V->col_dup_ptr[sid], d1 = V->col_dup_ptr[sid + 1];
                rnnz += (d1 - d0); rcnt += (d1 - d0);
                if (cnnz) for (int64_t d = d0; d < d1; d++) cnnz[V->col_dup_out[d]]++;
            }
        }
    } else if (row_uniform_one && !V->has_dup_cols) {
        double vchunk[64];
        if (!V->col_of_stored) {
            for (uint32_t o = 0; o < m; o += 64u) {
                unsigned e = (m - o < 64u) ? (m - o) : 64u;
                if (is_raw) vmath_u32_to_f64(vals + o, vchunk, e);
                else sscm_eval_lut_chunk_f64(lut, V, vals + o, vchunk, e);
                if (!want_row && ctx->want_col) {
                    for (unsigned j = 0; j < e; j++) {
                        sscm_accum_col_entry(vchunk[j], sids[o + j], ctx->nz_only, csum, csumsq, cnnz, ccnt, cmin, cmax);
                    }
                } else {
                    for (unsigned j = 0; j < e; j++) {
                        sscm_tr_reduce_accum(ctx, vchunk[j], sids[o + j], &rsum, &rsumsq, &rnnz, &rcnt, &rmin, &rmax,
                                             csum, csumsq, cnnz, ccnt, cmin, cmax);
                    }
                }
            }
        } else {
            int32_t sel_co[64];
            uint32_t sel_v[64];
            unsigned ns = 0u;
            for (uint32_t j = 0; j <= m; j++) {
                if (j < m) {
                    int32_t co = V->col_of_stored[sids[j]];
                    if (co < 0) continue;
                    sel_co[ns] = co;
                    sel_v[ns] = vals[j];
                    if (++ns < 64u) continue;
                } else if (ns == 0u) {
                    break;
                }
                if (is_raw) vmath_u32_to_f64(sel_v, vchunk, ns);
                else sscm_eval_lut_chunk_f64(lut, V, sel_v, vchunk, ns);
                for (unsigned u = 0; u < ns; u++) {
                    sscm_tr_reduce_accum(ctx, vchunk[u], sel_co[u], &rsum, &rsumsq, &rnnz, &rcnt, &rmin, &rmax,
                                         csum, csumsq, cnnz, ccnt, cmin, cmax);
                }
                ns = 0u;
            }
        }
    } else if (row_uniform_one) {
        for (uint32_t j = 0; j < m; j++) {
            int32_t sid = sids[j];
            uint32_t rx = vals[j];
            double v = (rx == 1u) ? w1 : (is_raw ? (double)rx : sscm_lut_eval_row(lut, V, rx));
            for (int64_t d = V->col_dup_ptr[sid]; d < V->col_dup_ptr[sid + 1]; d++) {
                sscm_tr_reduce_accum(ctx, v, V->col_dup_out[d], &rsum, &rsumsq, &rnnz, &rcnt, &rmin, &rmax,
                                     csum, csumsq, cnnz, ccnt, cmin, cmax);
            }
        }
    } else {
        for (uint32_t j = 0; j < m; j++) {
            int32_t sid = sids[j];
            uint32_t rx = vals[j];
            if (!V->col_of_stored) {
                sscm_tr_reduce_accum(ctx, sscm_eval_entry(V, lut, ro, 0, sid, rx), sid,
                                     &rsum, &rsumsq, &rnnz, &rcnt, &rmin, &rmax,
                                     csum, csumsq, cnnz, ccnt, cmin, cmax);
            } else if (!V->has_dup_cols) {
                int32_t co = V->col_of_stored[sid];
                if (co >= 0) {
                    sscm_tr_reduce_accum(ctx, sscm_eval_entry(V, lut, ro, co, sid, rx), co,
                                         &rsum, &rsumsq, &rnnz, &rcnt, &rmin, &rmax,
                                         csum, csumsq, cnnz, ccnt, cmin, cmax);
                }
            } else {
                for (int64_t d = V->col_dup_ptr[sid]; d < V->col_dup_ptr[sid + 1]; d++) {
                    int32_t co = V->col_dup_out[d];
                    sscm_tr_reduce_accum(ctx, sscm_eval_entry(V, lut, ro, co, sid, rx), co,
                                         &rsum, &rsumsq, &rnnz, &rcnt, &rmin, &rmax,
                                         csum, csumsq, cnnz, ccnt, cmin, cmax);
                }
            }
        }
    }

    if (rcnt < V->n_out_cols) {
        if (0.0 < rmin) rmin = 0.0;
        if (0.0 > rmax) rmax = 0.0;
    }
    if (ctx->row_sum) ctx->row_sum[ro] = rsum;
    if (ctx->row_sumsq) ctx->row_sumsq[ro] = rsumsq;
    if (ctx->row_nnz) ctx->row_nnz[ro] = rnnz;
    if (ctx->row_min) ctx->row_min[ro] = rmin;
    if (ctx->row_max) ctx->row_max[ro] = rmax;
}

static void sscm_reduce_item_tr(void *vctx, int64_t blk, sscm_scratch *sc) {
    sscm_reduce_ctx *ctx = (sscm_reduce_ctx *)vctx;
    if (atomic_get32(&ctx->err)) return;
    const sscm_store *St = ctx->St;
    const sscm_view *V = ctx->V;
    const int64_t G_out = V->n_out_cols;
    const int64_t r0 = blk * ctx->block_rows;
    const int64_t r1 = (r0 + ctx->block_rows < V->n_out_rows) ? (r0 + ctx->block_rows) : V->n_out_rows;

    double *SSCM_RESTRICT csum = NULL, *SSCM_RESTRICT csumsq = NULL, *SSCM_RESTRICT cmin = NULL, *SSCM_RESTRICT cmax = NULL;
    int64_t *SSCM_RESTRICT cnnz = NULL, *SSCM_RESTRICT ccnt = NULL;

    if (ctx->want_col) {
        if (ctx->use_slot_col && sc->slot < ctx->n_slots) {
            size_t base = (size_t)sc->slot * (size_t)G_out;
            if (ctx->slot_csum) csum = ctx->slot_csum + base;
            if (ctx->slot_csumsq) csumsq = ctx->slot_csumsq + base;
            if (ctx->slot_cnnz) cnnz = ctx->slot_cnnz + base;
            if (ctx->slot_ccnt) ccnt = ctx->slot_ccnt + base;
            if (ctx->slot_cmin) cmin = ctx->slot_cmin + base;
            if (ctx->slot_cmax) cmax = ctx->slot_cmax + base;
        } else if (sc->extra) {
            char *p = (char *)sc->extra;
            size_t b8 = (((size_t)G_out * 8u) + 63u) & ~(size_t)63u;
            if (ctx->col_sum) { csum = (double *)p; memset(csum, 0, (size_t)G_out * 8u); p += b8; }
            if (ctx->col_sumsq) { csumsq = (double *)p; memset(csumsq, 0, (size_t)G_out * 8u); p += b8; }
            if (ctx->col_nnz) { cnnz = (int64_t *)p; memset(cnnz, 0, (size_t)G_out * 8u); p += b8; }
            if (ctx->col_cnt) { ccnt = (int64_t *)p; memset(ccnt, 0, (size_t)G_out * 8u); p += b8; }
            if (ctx->col_min) { cmin = (double *)p; for (int64_t c = 0; c < G_out; c++) cmin[c] = INFINITY; p += b8; }
            if (ctx->col_max) { cmax = (double *)p; for (int64_t c = 0; c < G_out; c++) cmax[c] = -INFINITY; }
        }
    }

    const int want_row = (ctx->row_sum || ctx->row_sumsq || ctx->row_nnz || ctx->row_min || ctx->row_max);
    const int row_uniform_one = (V->eval_mode != SSCM_EVAL_INLINE && !V->c_post);
    const int is_raw = (V->eval_mode == SSCM_EVAL_RAW);
    const int need_vals = (ctx->nz_only || ctx->row_sum || ctx->row_sumsq || ctx->row_min || ctx->row_max ||
                           ctx->col_sum || ctx->col_sumsq || ctx->col_min || ctx->col_max);
    const unsigned tr_shift = St->L.tile_height_shift;
    const int64_t B = (int64_t)1 << tr_shift;
    const uint32_t tr_mask = (uint32_t)B - 1u;

    /* Fast direct multi-row tile streaming path when rows are sequential in physical order and no min/max/dups! */
    if (!V->st_rows && !St->L.has_row_order && !V->has_dup_cols &&
        !ctx->row_min && !ctx->row_max && !ctx->col_min && !ctx->col_max &&
        ((r0 & (B - 1)) == 0) && (r1 == V->n_out_rows || ((r1 & (B - 1)) == 0))) {
        const int64_t ps0 = r0 >> tr_shift;
        const int64_t ps1 = sscm_calc_grid_rows(r1, tr_shift);
        SSCM_DECL_ROW_LUTS_TR(luts);

        for (int64_t ps = ps0; ps < ps1; ps++) {
            int64_t ro_base = ps << tr_shift;
            int64_t b_cnt = (r1 - ro_base < B) ? (r1 - ro_base) : B;
            double rsum_tr[64] = {0};
            double rsumsq_tr[64] = {0};
            int64_t rnnz_tr[64] = {0};
            uint64_t lut_ready = 0ULL;

            sscm_rec R;
            const uint8_t *buf = sscm_rec_open_tr(St, ps, V->want_mask, &R);
            if (R.corrupt) { atomic_claim32(&ctx->err, SSCM_ECORRUPT); return; }
            uint64_t mk = R.tile_mask & V->want_mask;
            uint16_t tr_codes[64];
            if (mk && need_vals && V->w1_dict) {
                sscm_svec_get_block64((const sscm_svec *)V->op_vec_codes[0], ro_base, (int)b_cnt, tr_codes);
            }
            for (; mk; mk &= mk - 1ULL) {
                int s = ctz64(mk);
                uint32_t glo = (uint32_t)St->L.col_cuts[s];
                uint32_t U_phys = sscm_tile_width(St, s) << tr_shift;
                size_t vpos = 0u;
                uint32_t m = sscm_tile(buf, &R, s, U_phys, sc->ids, NULL, sc, &vpos);
                if (R.corrupt) { atomic_claim32(&ctx->err, SSCM_ECORRUPT); return; }
                if (!m) continue;

                if (!need_vals) {
                    for (uint32_t j = 0; j < m; j++) {
                        uint32_t pid = sc->ids[j];
                        uint32_t lr = pid & tr_mask;
                        if ((int64_t)lr >= b_cnt) continue;
                        int32_t sid = (int32_t)(glo + (pid >> tr_shift));
                        int32_t co = V->col_of_stored ? V->col_of_stored[sid] : sid;
                        if (co < 0) continue;
                        rnnz_tr[lr]++;
                        if (cnnz) cnnz[co]++;
                    }
                    continue;
                }

                sscm_vh H;
                if (sscm_vhdr(buf, vpos, R.tile_end[s], m, &H) != R.tile_end[s]) {
                    atomic_claim32(&ctx->err, SSCM_ECORRUPT);
                    return;
                }
                if (!H.all_ones) sscm_values_from_vh(buf, &H, m, sc->vals);

                if (row_uniform_one) {
                    for (uint32_t j = 0; j < m; j++) {
                        uint32_t pid = sc->ids[j];
                        uint32_t lr = pid & tr_mask;
                        if ((int64_t)lr >= b_cnt) continue;
                        int32_t sid = (int32_t)(glo + (pid >> tr_shift));
                        int32_t co = V->col_of_stored ? V->col_of_stored[sid] : sid;
                        if (co < 0) continue;
                        uint32_t rx = H.all_ones ? 1u : sc->vals[j];
                        double v = is_raw ? (double)rx : sscm_eval_tr_lut(luts, &lut_ready, tr_codes, V, ro_base, lr, rx);
                        if (want_row) {
                            rsum_tr[lr] += v;
                            if (ctx->row_sumsq) rsumsq_tr[lr] += v * v;
                            if (!ctx->nz_only || v != 0.0) rnnz_tr[lr]++;
                        }
                        if (ctx->want_col) {
                            if (csum) csum[co] += v;
                            if (csumsq) csumsq[co] += v * v;
                            if (cnnz && (!ctx->nz_only || v != 0.0)) cnnz[co]++;
                        }
                    }
                } else {
                    uint8_t c_lr[64];
                    int32_t c_co[64], c_sid[64];
                    uint32_t c_val[64];
                    double c_wv[64];
                    unsigned nc = 0u;
                    for (uint32_t j = 0; j <= m; j++) {
                        if (j < m) {
                            uint32_t pid = sc->ids[j];
                            uint32_t lr = pid & tr_mask;
                            if ((int64_t)lr >= b_cnt) continue;
                            int32_t sid = (int32_t)(glo + (pid >> tr_shift));
                            int32_t co = V->col_of_stored ? V->col_of_stored[sid] : sid;
                            if (co < 0) continue;
                            c_lr[nc] = (uint8_t)lr;
                            c_co[nc] = co;
                            c_sid[nc] = sid;
                            if (!H.all_ones) c_val[nc] = sc->vals[j];
                            if (++nc < 64u) continue;
                        } else if (nc == 0u) {
                            break;
                        }
                        sscm_eval_tile_inline_chunk_f64(V, ro_base, c_lr, c_sid, H.all_ones ? NULL : c_val, nc, 1, c_wv);
                        for (unsigned u = 0u; u < nc; u++) {
                            double v = c_wv[u];
                            uint32_t ulr = c_lr[u];
                            int32_t uco = c_co[u];
                            if (want_row) {
                                rsum_tr[ulr] += v;
                                if (ctx->row_sumsq) rsumsq_tr[ulr] += v * v;
                                if (!ctx->nz_only || v != 0.0) rnnz_tr[ulr]++;
                            }
                            if (ctx->want_col) {
                                if (csum) csum[uco] += v;
                                if (csumsq) csumsq[uco] += v * v;
                                if (cnnz && (!ctx->nz_only || v != 0.0)) cnnz[uco]++;
                            }
                        }
                        nc = 0u;
                    }
                }
            }
            if (want_row) {
                for (int64_t lr = 0; lr < b_cnt; lr++) {
                    int64_t ro = ro_base + lr;
                    if (ctx->row_sum) ctx->row_sum[ro] = rsum_tr[lr];
                    if (ctx->row_sumsq) ctx->row_sumsq[ro] = rsumsq_tr[lr];
                    if (ctx->row_nnz) ctx->row_nnz[ro] = rnnz_tr[lr];
                }
            }
            if (sscm_job_stop_often(sc)) break;
        }
        if (ctx->want_col && !ctx->use_slot_col && sc->extra && !atomic_get32(&ctx->err)) {
            mutex_lock(&ctx->col_mu);
            if (csum) for (int64_t c = 0; c < G_out; c++) ctx->col_sum[c] += csum[c];
            if (csumsq) for (int64_t c = 0; c < G_out; c++) ctx->col_sumsq[c] += csumsq[c];
            if (cnnz) for (int64_t c = 0; c < G_out; c++) ctx->col_nnz[c] += cnnz[c];
            mutex_unlock(&ctx->col_mu);
        }
        return;
    }

    sscm_tr_cache cache;
    sscm_tr_cache_init(&cache);
    sscm_row_lut lut = {0};

    for (int64_t ro = r0; ro < r1; ro++) {
        int64_t sr = sscm_view_stored_row(St, V, ro);
        int share = sscm_tr_share_next(St, V, ro, r1, sr);
        const int32_t *sids = NULL;
        const uint32_t *vals = NULL;
        uint32_t m = 0u;
        if (sscm_tr_fetch_row(&cache, St, sr, V->want_mask, need_vals, share, sc, &ctx->err, &sids, &vals, &m) != SSCM_OK) break;
        sscm_reduce_proc_row_sids(ctx, V, &lut, ro, want_row, need_vals, row_uniform_one, is_raw,
                                  sids, vals, m, csum, csumsq, cnnz, ccnt, cmin, cmax);
        if (sscm_job_stop_often(sc)) break;
    }

    sscm_tr_cache_free(&cache);

    if (ctx->want_col && !ctx->use_slot_col && sc->extra && !atomic_get32(&ctx->err)) {
        mutex_lock(&ctx->col_mu);
        if (csum) for (int64_t c = 0; c < G_out; c++) ctx->col_sum[c] += csum[c];
        if (csumsq) for (int64_t c = 0; c < G_out; c++) ctx->col_sumsq[c] += csumsq[c];
        if (cnnz) for (int64_t c = 0; c < G_out; c++) ctx->col_nnz[c] += cnnz[c];
        if (ccnt) for (int64_t c = 0; c < G_out; c++) ctx->col_cnt[c] += ccnt[c];
        if (cmin) for (int64_t c = 0; c < G_out; c++) if (cmin[c] < ctx->col_min[c]) ctx->col_min[c] = cmin[c];
        if (cmax) for (int64_t c = 0; c < G_out; c++) if (cmax[c] > ctx->col_max[c]) ctx->col_max[c] = cmax[c];
        mutex_unlock(&ctx->col_mu);
    }
}

static void sscm_reduce_u64_item_tr(void *vctx, int64_t blk, sscm_scratch *sc) {
    sscm_reduce_u64_ctx *ctx = (sscm_reduce_u64_ctx *)vctx;
    if (atomic_get32(&ctx->err)) return;
    const sscm_store *St = ctx->St;
    const sscm_view *V = ctx->V;
    const int64_t G_out = V->n_out_cols;
    const int64_t r0 = blk * ctx->block_rows;
    const int64_t r1 = (r0 + ctx->block_rows < V->n_out_rows) ? (r0 + ctx->block_rows) : V->n_out_rows;

    uint64_t *csum = NULL;
    int64_t *cnnz = NULL;
    uint32_t *cmin = NULL, *cmax = NULL;
    if (ctx->want_col) {
        if (ctx->use_slot_col && sc->slot < ctx->n_slots) {
            size_t b = (size_t)sc->slot * (size_t)G_out;
            if (ctx->slot_csum) csum = ctx->slot_csum + b;
            if (ctx->slot_cnnz) cnnz = ctx->slot_cnnz + b;
            if (ctx->slot_cmin) cmin = ctx->slot_cmin + b;
            if (ctx->slot_cmax) cmax = ctx->slot_cmax + b;
        } else if (sc->extra) {
            char *p = (char *)sc->extra;
            size_t b8 = (((size_t)G_out * 8u) + 63u) & ~(size_t)63u;
            size_t b4 = (((size_t)G_out * 4u) + 63u) & ~(size_t)63u;
            if (ctx->col_sum) { csum = (uint64_t *)p; memset(csum, 0, (size_t)G_out * 8u); p += b8; }
            if (ctx->col_nnz) { cnnz = (int64_t *)p; memset(cnnz, 0, (size_t)G_out * 8u); p += b8; }
            if (ctx->col_min) { cmin = (uint32_t *)p; memset(cmin, 0xFF, (size_t)G_out * 4u); p += b4; }
            if (ctx->col_max) { cmax = (uint32_t *)p; memset(cmax, 0, (size_t)G_out * 4u); }
        }
    }

    const int need_vals = (ctx->row_sum || ctx->row_min || ctx->row_max ||
                           ctx->col_sum || ctx->col_min || ctx->col_max);
    sscm_tr_cache cache;
    sscm_tr_cache_init(&cache);

    for (int64_t ro = r0; ro < r1; ro++) {
        int64_t sr = sscm_view_stored_row(St, V, ro);
        int share = sscm_tr_share_next(St, V, ro, r1, sr);
        const int32_t *sids = NULL;
        const uint32_t *vals = NULL;
        uint32_t m = 0u;
        if (sscm_tr_fetch_row(&cache, St, sr, V->want_mask, need_vals, share, sc, &ctx->err, &sids, &vals, &m) != SSCM_OK) break;

        uint64_t rsum = 0ULL;
        int64_t rnnz = 0;
        uint32_t rmin = ~0u, rmax = 0u;

        if (!V->col_of_stored && !need_vals) {
            rnnz = (int64_t)m;
            if (cnnz) for (uint32_t j = 0; j < m; j++) cnnz[sids[j]]++;
        } else {
            for (uint32_t j = 0; j < m; j++) {
                int32_t sid = sids[j];
                uint32_t v = need_vals ? vals[j] : 1u;
                int32_t sco;
                const int32_t *cos;
                int64_t dc = !V->col_of_stored ? (sco = sid, cos = &sco, 1) : sscm_tr_sid_cols(St, V, sid, &sco, &cos);
                for (int64_t d = 0; d < dc; d++) {
                    int32_t co = cos[d];
                    rnnz++;
                    if (need_vals) {
                        rsum += v;
                        if (v < rmin) rmin = v;
                        if (v > rmax) rmax = v;
                        if (csum) csum[co] += v;
                        if (cmin && v < cmin[co]) cmin[co] = v;
                        if (cmax && v > cmax[co]) cmax[co] = v;
                    }
                    if (cnnz) cnnz[co]++;
                }
            }
        }
        if (rnnz < G_out) rmin = 0u;
        if (ctx->row_sum) ctx->row_sum[ro] = rsum;
        if (ctx->row_nnz) ctx->row_nnz[ro] = rnnz;
        if (ctx->row_min) ctx->row_min[ro] = rmin;
        if (ctx->row_max) ctx->row_max[ro] = rmax;
        if (sscm_job_stop_often(sc)) break;
    }

    sscm_tr_cache_free(&cache);

    if (ctx->want_col && !ctx->use_slot_col && sc->extra && !atomic_get32(&ctx->err)) {
        mutex_lock(&ctx->col_mu);
        if (csum) for (int64_t c = 0; c < G_out; c++) ctx->col_sum[c] += csum[c];
        if (cnnz) for (int64_t c = 0; c < G_out; c++) ctx->col_nnz[c] += cnnz[c];
        if (cmin) for (int64_t c = 0; c < G_out; c++) if (cmin[c] < ctx->col_min[c]) ctx->col_min[c] = cmin[c];
        if (cmax) for (int64_t c = 0; c < G_out; c++) if (cmax[c] > ctx->col_max[c]) ctx->col_max[c] = cmax[c];
        mutex_unlock(&ctx->col_mu);
    }
}

/* ---------------------------------------------------------------- 3. Row Top-N Sums */

SSCM_INLINE int sscm_topn_proc_row_sids(
    const sscm_topn_ctx *ctx, const sscm_store *St, const sscm_view *V, sscm_row_lut *lut, int64_t ro,
    const int32_t *SSCM_RESTRICT sids, const uint32_t *SSCM_RESTRICT vals, uint32_t m,
    uint32_t **big_u32, size_t *big_cap, double **row_vals, size_t *rval_cap, double *out_base, size_t out_off
) {
    const int64_t G_out = V->n_out_cols;
    const int32_t nn = ctx->nn;
    if (m == 0u) {
        for (int32_t q = 0; q < nn; q++) out_base[out_off + (size_t)q] = 0.0;
        return SSCM_OK;
    }
    if (V->eval_mode == SSCM_EVAL_RAW) {
        uint32_t hist[64] = {0};
        size_t n_big = 0u;
        for (uint32_t j = 0; j < m; j++) {
            int32_t sid = sids[j];
            int64_t mult = 1;
            if (V->col_of_stored) {
                if (!V->has_dup_cols) { if (V->col_of_stored[sid] < 0) continue; }
                else { mult = V->col_dup_ptr[sid + 1] - V->col_dup_ptr[sid]; if (mult <= 0) continue; }
            }
            uint32_t v = vals[j];
            if (v < 64u) {
                hist[v] += (uint32_t)mult;
            } else {
#ifdef __CPROVER__
#ifndef SSCM_CBMC_COVER_PASS
                __CPROVER_assert(n_big + (size_t)mult <= *big_cap, "cbmc topn tr big_cap <= 32");
#endif
#else
                if (n_big + (size_t)mult > *big_cap) {
                    size_t nc = (n_big + (size_t)mult) * 2u + 64u;
                    uint32_t *nb = (uint32_t *)realloc(*big_u32, sizeof(uint32_t) * nc);
                    if (!nb) return SSCM_ENOMEM;
                    *big_u32 = nb; *big_cap = nc;
                }
#endif
                for (int64_t d = 0; d < mult; d++) (*big_u32)[n_big++] = v;
            }
        }
        if (n_big > 1u) sscm_sort_u32_desc_small(*big_u32, n_big);
        for (int32_t q = 0; q < nn; q++) {
            int64_t need = ctx->ns[q];
            if (need <= 0) { out_base[out_off + (size_t)q] = 0.0; continue; }
            if (need > G_out) need = G_out;
            uint64_t acc = 0ULL;
            size_t take_b = ((size_t)need < n_big) ? (size_t)need : n_big;
            for (size_t i = 0; i < take_b; i++) acc += (*big_u32)[i];
            need -= (int64_t)take_b;
            for (int b = 63; b >= 1 && need > 0; b--) {
                uint32_t c = hist[b];
                if (!c) continue;
                int64_t take = (need < (int64_t)c) ? need : (int64_t)c;
                acc += (uint64_t)take * (uint64_t)b;
                need -= take;
            }
            out_base[out_off + (size_t)q] = (double)acc;
        }
        return SSCM_OK;
    }

    if (V->eval_mode == SSCM_EVAL_LUT) sscm_lut_init(lut, V, ro);
    size_t cnt = 0u;
    for (uint32_t j = 0; j < m; j++) {
        int32_t sid = sids[j], sco;
        const int32_t *cos;
        int64_t dc = sscm_tr_sid_cols(St, V, sid, &sco, &cos);
        if (dc <= 0) continue;
#ifdef __CPROVER__
#ifndef SSCM_CBMC_COVER_PASS
        __CPROVER_assert(cnt + (size_t)dc <= *rval_cap, "cbmc topn tr rval_cap <= 32");
#endif
#else
        if (cnt + (size_t)dc > *rval_cap) {
            size_t nc = (cnt + (size_t)dc) * 2u + 256u;
            double *nb = (double *)realloc(*row_vals, sizeof(double) * nc);
            if (!nb) return SSCM_ENOMEM;
            *row_vals = nb; *rval_cap = nc;
        }
#endif
        for (int64_t d = 0; d < dc; d++) {
            (*row_vals)[cnt++] = sscm_eval_entry(V, lut, ro, cos[d], sid, vals[j]);
        }
    }
    double *rv = *row_vals;
    if (cnt > 1u) sscm_sort_f64_desc_small(rv, cnt);
    size_t n_pos = 0u;
    while (n_pos < cnt && rv[n_pos] > 0.0) n_pos++;
    int64_t n_implicit_zeros = G_out - (int64_t)cnt;
    for (int32_t q = 0; q < nn; q++) {
        int64_t need = ctx->ns[q];
        if (need <= 0) { out_base[out_off + (size_t)q] = 0.0; continue; }
        if (need > G_out) need = G_out;
        double acc = 0.0;
        size_t take_p = ((size_t)need < n_pos) ? (size_t)need : n_pos;
        for (size_t i = 0; i < take_p; i++) acc += rv[i];
        need -= (int64_t)take_p;
        size_t idx = n_pos;
        while (idx < cnt && rv[idx] == 0.0 && need > 0) { idx++; need--; }
        if (need <= n_implicit_zeros) { out_base[out_off + (size_t)q] = acc; continue; }
        need -= n_implicit_zeros;
        for (; idx < cnt && need > 0; idx++, need--) acc += rv[idx];
        out_base[out_off + (size_t)q] = acc;
    }
    return SSCM_OK;
}

static void sscm_topn_item_tr(void *vctx, int64_t blk, sscm_scratch *sc) {
    sscm_topn_ctx *ctx = (sscm_topn_ctx *)vctx;
    if (atomic_get32(&ctx->err)) return;
    const sscm_store *St = ctx->St;
    const sscm_view *V = ctx->V;
    const int64_t r0 = blk * ctx->block_rows;
    const int64_t r1 = (r0 + ctx->block_rows < V->n_out_rows) ? (r0 + ctx->block_rows) : V->n_out_rows;

#ifdef __CPROVER__
    uint32_t stk_big[32] = {0};
    double stk_rvals[32] = {0.0};
    uint32_t *big_u32 = stk_big;
    size_t big_cap = 32u;
    double *row_vals = stk_rvals;
    size_t rval_cap = 32u;
#else
    uint32_t *big_u32 = NULL;
    size_t big_cap = 0u;
    double *row_vals = NULL;
    size_t rval_cap = 0u;
#endif
    sscm_row_lut lut = {0};
    sscm_tr_cache cache;
    sscm_tr_cache_init(&cache);

    for (int64_t ro = r0; ro < r1; ro++) {
        int64_t sr = sscm_view_stored_row(St, V, ro);
        int share = sscm_tr_share_next(St, V, ro, r1, sr);
        const int32_t *sids = NULL;
        const uint32_t *vals = NULL;
        uint32_t m = 0u;
        if (sscm_tr_fetch_row(&cache, St, sr, V->want_mask, 1, share, sc, &ctx->err, &sids, &vals, &m) != SSCM_OK) break;
        if (sscm_topn_proc_row_sids(ctx, St, V, &lut, ro, sids, vals, m, &big_u32, &big_cap,
                                    &row_vals, &rval_cap, ctx->out, (size_t)(ro * (int64_t)ctx->nn)) != SSCM_OK) {
            atomic_claim32(&ctx->err, SSCM_ENOMEM);
            break;
        }
        if (sscm_job_stop_often(sc)) break;
    }

    sscm_tr_cache_free(&cache);
#ifndef __CPROVER__
    free(big_u32);
    free(row_vals);
#endif
}

/* ---------------------------------------------------------------- 4. Grouped Aggregations (`Spot -> Cell` / Pseudobulk) */

static void sscm_group_reduce_row_tr(
    const sscm_store *St, const sscm_view *V, int64_t ro, int32_t g, int use_sid,
    const double *clip_hi, int clip_per_group, int nz_only,
    int share_next, sscm_tr_cache *cache, sscm_scratch *sc, sscm_row_lut *lut, atomic_i32 *err_ptr,
    int64_t *gnnz, double *gsum, double *gsumsq
) {
    const int64_t G_out = V->n_out_cols;
    int64_t sr = sscm_view_stored_row(St, V, ro);
    const int need_vals = (gsum != NULL || gsumsq != NULL || clip_hi != NULL || nz_only);
    const int32_t *sids = NULL;
    const uint32_t *vals = NULL;
    uint32_t m = 0u;
    if (sscm_tr_fetch_row(cache, St, sr, V->want_mask, need_vals, share_next, sc, err_ptr, &sids, &vals, &m) != SSCM_OK || !m) {
        return;
    }

    if (!need_vals) {
        int64_t *SSCM_RESTRICT gn = gnnz + (size_t)g * (size_t)G_out;
        if (!V->col_of_stored && use_sid) {
            for (uint32_t j = 0; j < m; j++) gn[sids[j]]++;
            return;
        }
        for (uint32_t j = 0; j < m; j++) {
            int32_t sco; const int32_t *cos;
            int64_t dc = sscm_tr_sid_cols(St, V, sids[j], &sco, &cos);
            for (int64_t d = 0; d < dc; d++) gn[cos[d]]++;
        }
        return;
    }

    if (V->eval_mode == SSCM_EVAL_LUT) sscm_lut_init(lut, V, ro);
    const int row_uniform_one = (V->eval_mode != SSCM_EVAL_INLINE && !V->c_post);
    const int is_raw = (V->eval_mode == SSCM_EVAL_RAW);
    double w1 = is_raw ? 1.0 : lut->w1;

    if (!V->col_of_stored && use_sid && row_uniform_one && !clip_hi) {
        size_t gb = (size_t)g * (size_t)G_out;
        int64_t *SSCM_RESTRICT gn = gnnz ? (gnnz + gb) : NULL;
        double *SSCM_RESTRICT gs = gsum ? (gsum + gb) : NULL;
        double *SSCM_RESTRICT gss = gsumsq ? (gsumsq + gb) : NULL;
        for (uint32_t j = 0; j < m; j++) {
            int32_t sid = sids[j];
            uint32_t rx = vals[j];
            double v = (rx == 1u) ? w1 : (is_raw ? (double)rx : sscm_lut_eval_row(lut, V, rx));
            if (gn && (!nz_only || v != 0.0)) gn[sid]++;
            if (gs) gs[sid] += v;
            if (gss) gss[sid] += v * v;
        }
        return;
    }

    const double *eff_clip = (!V->col_of_stored && use_sid) ? NULL : clip_hi;
    for (uint32_t j = 0; j < m; j++) {
        int32_t sid = sids[j], sco;
        uint32_t rx = vals[j];
        const int32_t *cos;
        int64_t dc = (!V->col_of_stored && use_sid) ? (sco = sid, cos = &sco, 1)
                                                    : sscm_tr_sid_cols(St, V, sid, &sco, &cos);
        if (dc <= 0) continue;
        if (row_uniform_one) {
            double v = (rx == 1u) ? w1 : (is_raw ? (double)rx : sscm_lut_eval_row(lut, V, rx));
            for (int64_t d = 0; d < dc; d++) {
                sscm_group_accum_one(v, g, cos[d], G_out, eff_clip, clip_per_group, nz_only, gnnz, gsum, gsumsq);
            }
        } else {
            for (int64_t d = 0; d < dc; d++) {
                int32_t co = cos[d];
                double v = sscm_eval_entry(V, lut, ro, (!V->col_of_stored && use_sid) ? 0 : co, sid, rx);
                sscm_group_accum_one(v, g, co, G_out, eff_clip, clip_per_group, nz_only, gnnz, gsum, gsumsq);
            }
        }
    }
}

static void sscm_group_reduce_item_tr(void *vctx, int64_t item, sscm_scratch *sc) {
    sscm_group_reduce_ctx *ctx = (sscm_group_reduce_ctx *)vctx;
    if (atomic_get32(&ctx->err)) return;
    const sscm_store *St = ctx->St;
    const sscm_view *V = ctx->V;
    const unsigned tr_shift = St->L.tile_height_shift;
    const int64_t G_out = V->n_out_cols;
    const int can_sid = (!V->col_of_stored && !ctx->clip_hi);
    sscm_row_lut lut = {0};
    sscm_tr_cache cache;
    sscm_tr_cache_init(&cache);

    if (ctx->by_group == 2) {
        const int64_t B = (int64_t)1 << tr_shift;
        const uint32_t tr_mask = (uint32_t)B - 1u;
        const int32_t g0 = (int32_t)(item * (int64_t)ctx->g_batch);
        const int32_t g1 = (g0 + ctx->g_batch < ctx->n_groups) ? (g0 + ctx->g_batch) : ctx->n_groups;
        if (g0 >= g1) { sscm_tr_cache_free(&cache); return; }
        const int use_sid = (can_sid && sc->extra != NULL);
        const int is_raw = (V->eval_mode == SSCM_EVAL_RAW);
        SSCM_DECL_ROW_LUTS_TR(luts);

        for (int64_t ps = 0; ps < St->grid_rows; ps++) {
            int64_t ro_base = ps << tr_shift;
            int64_t b_cnt = (V->n_out_rows - ro_base < B) ? (V->n_out_rows - ro_base) : B;
            uint64_t active_sub = 0ULL;
            int32_t sub_g[64];
            for (int64_t lr = 0; lr < b_cnt; lr++) {
                int32_t g = ctx->codes[ro_base + lr];
                if (g >= g0 && g < g1) { active_sub |= (1ULL << lr); sub_g[lr] = g; }
            }
            if (!active_sub) continue;

            sscm_rec R;
            const uint8_t *buf = sscm_rec_open_tr(St, ps, V->want_mask, &R);
            if (R.corrupt) { atomic_claim32(&ctx->err, SSCM_ECORRUPT); sscm_tr_cache_free(&cache); return; }
            uint64_t mk = R.tile_mask & V->want_mask;
            if (!mk) continue;

            uint64_t lut_ready = 0ULL;
            for (; mk; mk &= mk - 1ULL) {
                int s = ctz64(mk);
                uint32_t glo = (uint32_t)St->L.col_cuts[s];
                uint32_t U_phys = sscm_tile_width(St, s) << tr_shift;
                size_t vpos = 0u;
                uint32_t m = sscm_tile(buf, &R, s, U_phys, sc->ids, NULL, sc, &vpos);
                if (R.corrupt) { atomic_claim32(&ctx->err, SSCM_ECORRUPT); sscm_tr_cache_free(&cache); return; }
                if (!m) continue;

                uint32_t hits = 0u;
                const int32_t *SSCM_RESTRICT cos = (!V->has_dup_cols) ? V->col_of_stored : NULL;
                for (uint32_t j = 0; j < m; j++) {
                    uint32_t pid = sc->ids[j];
                    if (!((active_sub >> (pid & tr_mask)) & 1ULL)) continue;
                    if (cos && cos[glo + (pid >> tr_shift)] < 0) continue;
                    sc->aux[hits++] = j;
                }
                if (!hits) continue;

                sscm_vh H;
                if (sscm_vhdr(buf, vpos, R.tile_end[s], m, &H) != R.tile_end[s]) {
                    atomic_claim32(&ctx->err, SSCM_ECORRUPT);
                    sscm_tr_cache_free(&cache);
                    return;
                }
                int unpack_all = 0;
                if (!H.all_ones && !(hits <= 8u || (uint64_t)hits * 8ULL < (uint64_t)m)) {
                    sscm_values_from_vh(buf, &H, m, sc->vals);
                    unpack_all = 1;
                }

                for (uint32_t h = 0; h < hits; h++) {
                    uint32_t j = sc->aux[h];
                    uint32_t pid = sc->ids[j];
                    uint32_t lr = pid & tr_mask;
                    int32_t g = sub_g[lr];
                    int32_t sid = (int32_t)(glo + (pid >> tr_shift));
                    uint32_t rx = H.all_ones ? 1u : (unpack_all ? sc->vals[j] : sscm_value_at_vh(buf, &H, m, j));
                    int64_t ro = ro_base + (int64_t)lr;

                    sscm_row_lut *lp = SSCM_LUT_AT(luts, lr);
                    if (V->eval_mode == SSCM_EVAL_LUT && !((lut_ready >> lr) & 1ULL)) {
                        sscm_lut_init(lp, V, ro);
                        lut_ready |= (1ULL << lr);
                    }

                    if (!V->col_of_stored && use_sid) {
                        double v = is_raw ? (double)rx
                            : ((V->eval_mode == SSCM_EVAL_LUT && !V->c_post)
                                   ? ((rx == 1u) ? lp->w1 : sscm_lut_eval_row(lp, V, rx))
                                   : sscm_eval_entry(V, lp, ro, St->L.src_of_stored[sid], sid, rx));
                        sscm_group_accum_one(v, g, sid, G_out, NULL, ctx->clip_per_group, ctx->nz_only,
                                             ctx->out_nnz, ctx->out_sum, ctx->out_sumsq);
                    } else {
                        int32_t sco; const int32_t *dcos;
                        int64_t dc = sscm_tr_sid_cols(St, V, sid, &sco, &dcos);
                        for (int64_t d = 0; d < dc; d++) {
                            int32_t co = dcos[d];
                            double v = is_raw ? (double)rx
                                : ((!V->col_of_stored && V->eval_mode == SSCM_EVAL_LUT && !V->c_post)
                                       ? ((rx == 1u) ? lp->w1 : sscm_lut_eval_row(lp, V, rx))
                                       : sscm_eval_entry(V, lp, ro, co, sid, rx));
                            sscm_group_accum_one(v, g, co, G_out, ctx->clip_hi, ctx->clip_per_group, ctx->nz_only,
                                                 ctx->out_nnz, ctx->out_sum, ctx->out_sumsq);
                        }
                    }
                }
            }
            if (sscm_job_stop_often(sc)) { sscm_tr_cache_free(&cache); return; }
        }
        if (use_sid && !atomic_get32(&ctx->err)) {
            const int32_t *s2o = St->L.src_of_stored;
            int64_t *ti = (int64_t *)sc->extra;
            double *td = (double *)sc->extra;
            for (int32_t g = g0; g < g1; g++) {
                size_t gb = (size_t)g * (size_t)G_out;
                if (ctx->out_nnz) {
                    memcpy(ti, ctx->out_nnz + gb, (size_t)G_out * sizeof(int64_t));
                    for (int64_t c = 0; c < G_out; c++) ctx->out_nnz[gb + s2o[c]] = ti[c];
                }
                if (ctx->out_sum) {
                    memcpy(td, ctx->out_sum + gb, (size_t)G_out * sizeof(double));
                    for (int64_t c = 0; c < G_out; c++) ctx->out_sum[gb + s2o[c]] = td[c];
                }
                if (ctx->out_sumsq) {
                    memcpy(td, ctx->out_sumsq + gb, (size_t)G_out * sizeof(double));
                    for (int64_t c = 0; c < G_out; c++) ctx->out_sumsq[gb + s2o[c]] = td[c];
                }
            }
        }
        sscm_tr_cache_free(&cache);
        return;
    }

    if (ctx->by_group) {
        int32_t g = (int32_t)item;
        int64_t p0 = ctx->grp_offsets[g], p1 = ctx->grp_offsets[g + 1];
        if (p0 >= p1) { sscm_tr_cache_free(&cache); return; }
        if (can_sid && sc->extra) {
            char *p = (char *)sc->extra;
            size_t b8 = (((size_t)G_out * 8u) + 63u) & ~(size_t)63u;
            int64_t *lnnz = NULL;
            double *lsum = NULL, *lsumsq = NULL;
            if (ctx->out_nnz) { lnnz = (int64_t *)p; memset(lnnz, 0, (size_t)G_out * 8u); p += b8; }
            if (ctx->out_sum) { lsum = (double *)p; memset(lsum, 0, (size_t)G_out * 8u); p += b8; }
            if (ctx->out_sumsq) { lsumsq = (double *)p; memset(lsumsq, 0, (size_t)G_out * 8u); }
            for (int64_t pi = p0; pi < p1; pi++) {
                int64_t ro = ctx->grp_rows[pi];
                int64_t sr = sscm_view_stored_row(St, V, ro);
                int share = (pi + 1 < p1) &&
                            ((sscm_view_stored_row(St, V, ctx->grp_rows[pi + 1]) >> tr_shift) == (sr >> tr_shift));
                sscm_group_reduce_row_tr(St, V, ro, 0, 1, NULL, 0, ctx->nz_only, share, &cache, sc, &lut, &ctx->err,
                                         lnnz, lsum, lsumsq);
                if (atomic_get32(&ctx->err) || sscm_job_stop_often(sc)) { sscm_tr_cache_free(&cache); return; }
            }
            const int32_t *s2o = St->L.src_of_stored;
            size_t gb = (size_t)g * (size_t)G_out;
            if (lnnz) for (int64_t c = 0; c < G_out; c++) ctx->out_nnz[gb + s2o[c]] = lnnz[c];
            if (lsum) for (int64_t c = 0; c < G_out; c++) ctx->out_sum[gb + s2o[c]] = lsum[c];
            if (lsumsq) for (int64_t c = 0; c < G_out; c++) ctx->out_sumsq[gb + s2o[c]] = lsumsq[c];
            sscm_tr_cache_free(&cache);
            return;
        }
        for (int64_t p = p0; p < p1; p++) {
            int64_t ro = ctx->grp_rows[p];
            int64_t sr = sscm_view_stored_row(St, V, ro);
            int share = (p + 1 < p1) &&
                        ((sscm_view_stored_row(St, V, ctx->grp_rows[p + 1]) >> tr_shift) == (sr >> tr_shift));
            sscm_group_reduce_row_tr(St, V, ro, g, 0, ctx->clip_hi, ctx->clip_per_group, ctx->nz_only,
                                     share, &cache, sc, &lut, &ctx->err, ctx->out_nnz, ctx->out_sum, ctx->out_sumsq);
            if (atomic_get32(&ctx->err) || sscm_job_stop_often(sc)) break;
        }
        sscm_tr_cache_free(&cache);
        return;
    }

    const size_t KG = (size_t)ctx->n_groups * (size_t)G_out;
    int64_t *gnnz = NULL;
    double *gsum = NULL, *gsumsq = NULL;
    if (ctx->use_slot && sc->slot < ctx->n_slots) {
        size_t b = (size_t)sc->slot * KG;
        if (ctx->slot_nnz) gnnz = ctx->slot_nnz + b;
        if (ctx->slot_sum) gsum = ctx->slot_sum + b;
        if (ctx->slot_sumsq) gsumsq = ctx->slot_sumsq + b;
    } else if (sc->extra) {
        char *p = (char *)sc->extra;
        size_t b8 = ((KG * 8u) + 63u) & ~(size_t)63u;
        if (ctx->out_nnz) { gnnz = (int64_t *)p; memset(gnnz, 0, KG * 8u); p += b8; }
        if (ctx->out_sum) { gsum = (double *)p; memset(gsum, 0, KG * 8u); p += b8; }
        if (ctx->out_sumsq) { gsumsq = (double *)p; memset(gsumsq, 0, KG * 8u); }
    }

    int64_t r0 = item * ctx->block_rows;
    int64_t r1 = (r0 + ctx->block_rows < V->n_out_rows) ? (r0 + ctx->block_rows) : V->n_out_rows;
    const int64_t B_gr = (int64_t)1 << tr_shift;
    const uint32_t tr_mask_gr = (uint32_t)B_gr - 1u;

    if (!V->st_rows && !St->L.has_row_order && !V->has_dup_cols &&
        ((r0 & (B_gr - 1)) == 0) && (r1 == V->n_out_rows || ((r1 & (B_gr - 1)) == 0))) {
        const int64_t ps0 = r0 >> tr_shift;
        const int64_t ps1 = sscm_calc_grid_rows(r1, tr_shift);
        const int is_raw = (V->eval_mode == SSCM_EVAL_RAW);
        SSCM_DECL_ROW_LUTS_TR(luts);

        for (int64_t ps = ps0; ps < ps1; ps++) {
            int64_t ro_base = ps << tr_shift;
            int64_t b_cnt = (r1 - ro_base < B_gr) ? (r1 - ro_base) : B_gr;
            uint64_t active_sub = 0ULL;
            int32_t sub_g[64];
            for (int64_t lr = 0; lr < b_cnt; lr++) {
                int32_t g = ctx->codes[ro_base + lr];
                if (g >= 0 && g < ctx->n_groups) { active_sub |= (1ULL << lr); sub_g[lr] = g; }
            }
            if (!active_sub) continue;

            sscm_rec R;
            const uint8_t *buf = sscm_rec_open_tr(St, ps, V->want_mask, &R);
            if (R.corrupt) { atomic_claim32(&ctx->err, SSCM_ECORRUPT); sscm_tr_cache_free(&cache); return; }
            uint64_t mk = R.tile_mask & V->want_mask;
            if (!mk) continue;

            uint64_t lut_ready = 0ULL;
            uint16_t tr_codes[64];
            if (V->w1_dict) {
                sscm_svec_get_block64((const sscm_svec *)V->op_vec_codes[0], ro_base, (int)b_cnt, tr_codes);
            }
            for (; mk; mk &= mk - 1ULL) {
                int s = ctz64(mk);
                uint32_t glo = (uint32_t)St->L.col_cuts[s];
                uint32_t U_phys = sscm_tile_width(St, s) << tr_shift;
                size_t vpos = 0u;
                uint32_t m = sscm_tile(buf, &R, s, U_phys, sc->ids, NULL, sc, &vpos);
                if (R.corrupt) { atomic_claim32(&ctx->err, SSCM_ECORRUPT); sscm_tr_cache_free(&cache); return; }
                if (!m) continue;
                sscm_vh H;
                if (sscm_vhdr(buf, vpos, R.tile_end[s], m, &H) != R.tile_end[s]) {
                    atomic_claim32(&ctx->err, SSCM_ECORRUPT);
                    sscm_tr_cache_free(&cache);
                    return;
                }
                if (!H.all_ones) sscm_values_from_vh(buf, &H, m, sc->vals);

                for (uint32_t j = 0; j < m; j++) {
                    uint32_t pid = sc->ids[j];
                    uint32_t lr = pid & tr_mask_gr;
                    if (!((active_sub >> lr) & 1ULL)) continue;
                    int32_t g = sub_g[lr];
                    int32_t sid = (int32_t)(glo + (pid >> tr_shift));
                    int32_t co = V->col_of_stored ? V->col_of_stored[sid] : (can_sid ? sid : St->L.src_of_stored[sid]);
                    if (co < 0) continue;
                    uint32_t rx = H.all_ones ? 1u : sc->vals[j];
                    int64_t ro = ro_base + (int64_t)lr;
                    double v;
                    if (is_raw) v = (double)rx;
                    else if (V->eval_mode == SSCM_EVAL_LUT) {
                        if (!V->c_post) {
                            v = sscm_eval_tr_lut(luts, &lut_ready, tr_codes, V, ro_base, lr, rx);
                        } else {
                            sscm_row_lut *lp = SSCM_LUT_AT(luts, lr);
                            if (!((lut_ready >> lr) & 1ULL)) {
                                sscm_lut_init(lp, V, ro);
                                lut_ready |= (1ULL << lr);
                            }
                            v = sscm_eval_entry(V, lp, ro, V->col_of_stored ? co : St->L.src_of_stored[sid], sid, rx);
                        }
                    } else {
                        v = sscm_eval_entry(V, SSCM_LUT_AT(luts, 0), ro, V->col_of_stored ? co : St->L.src_of_stored[sid], sid, rx);
                    }
                    sscm_group_accum_one(v, g, co, G_out, can_sid ? NULL : ctx->clip_hi,
                                         ctx->clip_per_group, ctx->nz_only, gnnz, gsum, gsumsq);
                }
            }
            if (sscm_job_stop_often(sc)) { sscm_tr_cache_free(&cache); return; }
        }
        sscm_tr_cache_free(&cache);
    } else {
        for (int64_t ro = r0; ro < r1; ro++) {
            int32_t g = ctx->codes[ro];
            if (g < 0 || g >= ctx->n_groups) continue;
            int64_t sr = sscm_view_stored_row(St, V, ro);
            int share = 0;
            for (int64_t nxt = ro + 1; nxt < r1; nxt++) {
                if (ctx->codes[nxt] >= 0 && ctx->codes[nxt] < ctx->n_groups) {
                    share = ((sscm_view_stored_row(St, V, nxt) >> tr_shift) == (sr >> tr_shift));
                    break;
                }
            }
            sscm_group_reduce_row_tr(St, V, ro, g, can_sid, ctx->clip_hi, ctx->clip_per_group, ctx->nz_only,
                                     share, &cache, sc, &lut, &ctx->err, gnnz, gsum, gsumsq);
            if (atomic_get32(&ctx->err) || sscm_job_stop_often(sc)) { sscm_tr_cache_free(&cache); return; }
        }
        sscm_tr_cache_free(&cache);
    }

    if (!ctx->use_slot && sc->extra && !atomic_get32(&ctx->err)) {
        const int32_t *s2o = can_sid ? St->L.src_of_stored : NULL;
        mutex_lock(&ctx->merge_mu);
        if (!s2o) {
            if (gnnz) for (size_t i = 0; i < KG; i++) ctx->out_nnz[i] += gnnz[i];
            if (gsum) for (size_t i = 0; i < KG; i++) ctx->out_sum[i] += gsum[i];
            if (gsumsq) for (size_t i = 0; i < KG; i++) ctx->out_sumsq[i] += gsumsq[i];
        } else {
            for (int32_t g = 0; g < ctx->n_groups; g++) {
                size_t gb = (size_t)g * (size_t)G_out;
                if (gnnz) for (int64_t c = 0; c < G_out; c++) ctx->out_nnz[gb + s2o[c]] += gnnz[gb + c];
                if (gsum) for (int64_t c = 0; c < G_out; c++) ctx->out_sum[gb + s2o[c]] += gsum[gb + c];
                if (gsumsq) for (int64_t c = 0; c < G_out; c++) ctx->out_sumsq[gb + s2o[c]] += gsumsq[gb + c];
            }
        }
        mutex_unlock(&ctx->merge_mu);
    }
}

/* ---------------------------------------------------------------- 5. SpMM, Sparse-RHS SpMM, SpGEMM, & RMatmul */

static void sscm_matmul_item_tr(void *vctx, int64_t blk, sscm_scratch *sc) {
    sscm_matmul_ctx *ctx = (sscm_matmul_ctx *)vctx;
    if (atomic_get32(&ctx->err)) return;
    const sscm_store *St = ctx->St;
    const sscm_view *V = ctx->V;
    const unsigned tr_shift = St->L.tile_height_shift;
    const int64_t B = (int64_t)1 << tr_shift;
    const uint32_t tr_mask = (uint32_t)B - 1u;
    const int K = ctx->ncols;
    const int64_t r0 = blk * ctx->block_rows;
    const int64_t r1 = (r0 + ctx->block_rows < V->n_out_rows) ? (r0 + ctx->block_rows) : V->n_out_rows;
    const int is_raw = (V->eval_mode == SSCM_EVAL_RAW);

    /* Fast direct L1 grid-row streaming path when rows are sequential in physical order! */
    if (ctx->fast_gt1 && !V->st_rows && !St->L.has_row_order &&
        ((r0 & (B - 1)) == 0) && (r1 == St->n_rows || ((r1 & (B - 1)) == 0))) {
        const int64_t ps0 = r0 >> tr_shift;
        const int64_t ps1 = sscm_calc_grid_rows(r1, tr_shift);
        const int is_inline = (V->eval_mode == SSCM_EVAL_INLINE);
        SSCM_DECL_ROW_LUTS_TR(luts);

        for (int64_t ps = ps0; ps < ps1; ps++) {
            int64_t ro_base = ps << tr_shift;
            int64_t b_cnt = (r1 - ro_base < B) ? (r1 - ro_base) : B;
            for (int64_t lr = 0; lr < b_cnt; lr++) {
                int64_t ro = ro_base + lr;
                sscm_zero_typed(ctx->Y, ctx->dtype_tag, (size_t)(ro * ctx->ldy), (size_t)K);
            }
            sscm_rec R;
            const uint8_t *buf = sscm_rec_open_tr(St, ps, V->want_mask, &R);
            if (R.corrupt) { atomic_claim32(&ctx->err, SSCM_ECORRUPT); return; }
            uint64_t mk = R.tile_mask & V->want_mask;
            if (!mk) continue;

            uint64_t lut_ready = 0ULL;
            uint16_t tr_codes[64];
            if (V->w1_dict) {
                sscm_svec_get_block64((const sscm_svec *)V->op_vec_codes[0], ro_base, (int)b_cnt, tr_codes);
            }

            for (; mk; mk &= mk - 1ULL) {
                int s = ctz64(mk);
                uint32_t glo = (uint32_t)St->L.col_cuts[s];
                uint32_t U_phys = sscm_tile_width(St, s) << tr_shift;
                size_t vpos = 0u;
                uint32_t m = sscm_tile(buf, &R, s, U_phys, sc->ids, NULL, sc, &vpos);
                if (R.corrupt) { atomic_claim32(&ctx->err, SSCM_ECORRUPT); return; }
                if (!m) continue;
                sscm_vh H;
                if (sscm_vhdr(buf, vpos, R.tile_end[s], m, &H) != R.tile_end[s]) {
                    atomic_claim32(&ctx->err, SSCM_ECORRUPT);
                    return;
                }
                if (!H.all_ones) sscm_values_from_vh(buf, &H, m, sc->vals);

                if (ctx->dtype_tag == SSCM_OK_F32) {
                    sscm_tr_matmul_tile_fast_f32(V, is_raw, is_inline, !ctx->cpost_in_wst, tr_shift, tr_mask, ro_base, b_cnt, glo, m,
                                                 (int)H.all_ones, sc->ids, sc->vals, luts, &lut_ready, tr_codes,
                                                 (const float *)ctx->W_st, K, (float *)ctx->Y, ctx->ldy);
                } else {
                    sscm_tr_matmul_tile_fast_f64(V, is_raw, is_inline, !ctx->cpost_in_wst, tr_shift, tr_mask, ro_base, b_cnt, glo, m,
                                                 (int)H.all_ones, sc->ids, sc->vals, luts, &lut_ready, tr_codes,
                                                 (const double *)ctx->W_st, K, (double *)ctx->Y, ctx->ldy);
                }
            }
            if (sscm_job_stop_often(sc)) return;
        }
        return;
    }

    sscm_tr_cache cache;
    sscm_tr_cache_init(&cache);
    sscm_row_lut lut = {0};

    for (int64_t ro = r0; ro < r1; ro++) {
        int64_t sr = sscm_view_stored_row(St, V, ro);
        int share = sscm_tr_share_next(St, V, ro, r1, sr);
        size_t y_off = (size_t)(ro * ctx->ldy);
        sscm_zero_typed(ctx->Y, ctx->dtype_tag, y_off, (size_t)K);

        const int32_t *sids = NULL;
        const uint32_t *vals = NULL;
        uint32_t m = 0u;
        if (sscm_tr_fetch_row(&cache, St, sr, V->want_mask, 1, share, sc, &ctx->err, &sids, &vals, &m) != SSCM_OK) break;
        if (!m) { if (sscm_job_stop_often(sc)) break; continue; }
        if (V->eval_mode == SSCM_EVAL_LUT) sscm_lut_init(&lut, V, ro);

        if (ctx->fast_gt1) {
            if (ctx->dtype_tag == SSCM_OK_F32) {
                sscm_tr_matmul_row_fast_f32(V, &lut, ro, !ctx->cpost_in_wst, sids, vals, m,
                                            (const float *)ctx->W_st, K, (float *)ctx->Y, y_off);
            } else {
                sscm_tr_matmul_row_fast_f64(V, &lut, ro, !ctx->cpost_in_wst, sids, vals, m,
                                            (const double *)ctx->W_st, K, (double *)ctx->Y, y_off);
            }
        } else {
            for (uint32_t j = 0; j < m; j++) {
                int32_t sid = sids[j], sco;
                uint32_t raw_x = vals[j];
                const int32_t *cos;
                int64_t dc = sscm_tr_sid_cols(St, V, sid, &sco, &cos);
                for (int64_t d = 0; d < dc; d++) {
                    int32_t co = cos[d];
                    size_t d_off = (size_t)((int64_t)co * ctx->ldd);
                    if (ctx->dtype_tag == SSCM_OK_I64) {
                        int64_t vi = is_raw ? (int64_t)raw_x : (int64_t)sscm_eval_entry(V, &lut, ro, co, sid, raw_x);
                        int64_t *yb = (int64_t *)ctx->Y;
                        const int64_t *db = (const int64_t *)ctx->D;
                        for (int k = 0; k < K; k++) yb[y_off + (size_t)k] += vi * db[d_off + (size_t)k];
                    } else if (ctx->dtype_tag == SSCM_OK_F32) {
                        float vf = (float)sscm_eval_entry(V, &lut, ro, co, sid, raw_x);
                        float *yb = (float *)ctx->Y;
                        const float *db = (const float *)ctx->D;
                        for (int k = 0; k < K; k++) yb[y_off + (size_t)k] += vf * db[d_off + (size_t)k];
                    } else {
                        double vd = sscm_eval_entry(V, &lut, ro, co, sid, raw_x);
                        double *yb = (double *)ctx->Y;
                        const double *db = (const double *)ctx->D;
                        for (int k = 0; k < K; k++) yb[y_off + (size_t)k] += vd * db[d_off + (size_t)k];
                    }
                }
            }
        }
        if (sscm_job_stop_often(sc)) break;
    }

    sscm_tr_cache_free(&cache);
}

static void sscm_matmul_sparse_item_tr(void *vctx, int64_t blk, sscm_scratch *sc) {
    sscm_sp_matmul_ctx *ctx = (sscm_sp_matmul_ctx *)vctx;
    if (atomic_get32(&ctx->err)) return;
    const sscm_store *St = ctx->St;
    const sscm_view *V = ctx->V;
    const int K = ctx->ncols;
    const int64_t r0 = blk * ctx->block_rows;
    const int64_t r1 = (r0 + ctx->block_rows < V->n_out_rows) ? (r0 + ctx->block_rows) : V->n_out_rows;
    const uint64_t mask = ctx->fast_gt1 ? ctx->w_mask : V->want_mask;

    sscm_tr_cache cache;
    sscm_tr_cache_init(&cache);
    sscm_row_lut lut = {0};

    for (int64_t ro = r0; ro < r1; ro++) {
        int64_t sr = sscm_view_stored_row(St, V, ro);
        int share = sscm_tr_share_next(St, V, ro, r1, sr);
        size_t y_off = (size_t)(ro * ctx->ldy);
        sscm_zero_typed(ctx->Y, ctx->dtype_tag, y_off, (size_t)K);

        const int32_t *sids = NULL;
        const uint32_t *vals = NULL;
        uint32_t m = 0u;
        if (sscm_tr_fetch_row(&cache, St, sr, mask, 1, share, sc, &ctx->err, &sids, &vals, &m) != SSCM_OK) break;
        if (!m) { if (sscm_job_stop_often(sc)) break; continue; }
        if (V->eval_mode == SSCM_EVAL_LUT) sscm_lut_init(&lut, V, ro);

        if (ctx->fast_gt1) {
            if (ctx->dtype_tag == SSCM_OK_F32) {
                sscm_tr_spmm_sparse_row_fast_f32(V, &lut, ro, sids, vals, m,
                                                 ctx->st_ptr, ctx->st_col, ctx->st_val_f,
                                                 (float *)ctx->Y, y_off);
            } else {
                sscm_tr_spmm_sparse_row_fast_f64(V, &lut, ro, sids, vals, m,
                                                 ctx->st_ptr, ctx->st_col, ctx->st_val_d,
                                                 (double *)ctx->Y, y_off);
            }
        } else {
            for (uint32_t j = 0; j < m; j++) {
                int32_t sid = sids[j], sco;
                uint32_t rx = vals[j];
                const int32_t *cos;
                int64_t dc = sscm_tr_sid_cols(St, V, sid, &sco, &cos);
                for (int64_t d = 0; d < dc; d++) {
                    int32_t co = cos[d];
                    double vd = sscm_eval_entry(V, &lut, ro, co, sid, rx);
                    int64_t p0 = ctx->w_indptr[co], p1 = ctx->w_indptr[co + 1];
                    if (ctx->dtype_tag == SSCM_OK_F32) {
                        float *yb = (float *)ctx->Y;
                        float vf = (float)vd;
                        for (int64_t p = p0; p < p1; p++) yb[y_off + (size_t)ctx->w_indices[p]] += vf * (float)ctx->w_data[p];
                    } else {
                        double *yb = (double *)ctx->Y;
                        for (int64_t p = p0; p < p1; p++) yb[y_off + (size_t)ctx->w_indices[p]] += vd * ctx->w_data[p];
                    }
                }
            }
        }
        if (sscm_job_stop_often(sc)) break;
    }

    sscm_tr_cache_free(&cache);
}

static void sscm_spgemm_item_tr(void *vctx, int64_t blk, sscm_scratch *sc) {
    sscm_spgemm_ctx *ctx = (sscm_spgemm_ctx *)vctx;
    if (atomic_get32(&ctx->err)) return;
    const sscm_store *St = ctx->St;
    const sscm_view *V = ctx->V;
    const int32_t K = ctx->ncols;
    const int64_t r0 = blk * ctx->block_rows;
    const int64_t r1 = (r0 + ctx->block_rows < V->n_out_rows) ? (r0 + ctx->block_rows) : V->n_out_rows;
    const uint64_t mask = ctx->fast_st ? ctx->m_want_mask : V->want_mask;
    sscm_spgemm_blk_buf *bb = &ctx->blks[blk];

    double *acc = NULL;
    uint32_t *mark = NULL;
    int32_t *nz_cols = NULL, *nz_tmp = NULL;
    uint32_t tag = 1u;
    sscm_hash_spa hspa;
    memset(&hspa, 0, sizeof(hspa));
#ifdef __CPROVER__
    double stk_acc[16] = {0.0};
    uint32_t stk_mark[16] = {0u};
    int32_t stk_nzc[16] = {0};
#endif

    if (ctx->use_array_spa) {
#ifdef __CPROVER__
        if (K <= 16) {
            acc = stk_acc; mark = stk_mark; nz_cols = stk_nzc; nz_tmp = NULL;
        } else
#endif
        sscm_spgemm_carve_spa(sc, K, &acc, &mark, &nz_cols, &nz_tmp);
    } else if (sscm_hash_spa_init(&hspa, SSCM_HASH_SPA_INIT_CAP) != SSCM_OK) {
        atomic_claim32(&ctx->err, SSCM_ENOMEM);
        return;
    }

    sscm_tr_cache cache;
    sscm_tr_cache_init(&cache);
    sscm_row_lut lut = {0};

    for (int64_t ro = r0; ro < r1; ro++) {
        int64_t sr = sscm_view_stored_row(St, V, ro);
        int share = sscm_tr_share_next(St, V, ro, r1, sr);
        const int32_t *sids = NULL;
        const uint32_t *vals = NULL;
        uint32_t m = 0u;
        if (sscm_tr_fetch_row(&cache, St, sr, mask, 1, share, sc, &ctx->err, &sids, &vals, &m) != SSCM_OK) break;
        if (!m) {
            ctx->row_nnz_out[ro + 1] = 0;
            if (sscm_job_stop_often(sc)) break;
            continue;
        }
        if (V->eval_mode == SSCM_EVAL_LUT) sscm_lut_init(&lut, V, ro);

        int32_t n_nz = 0;
        if (ctx->use_array_spa && ++tag == 0u) {
            memset(mark, 0, sizeof(uint32_t) * (size_t)K);
            tag = 1u;
        }

        if (ctx->fast_st && ctx->use_array_spa) {
            double wv_d[64];
            for (uint32_t o = 0; o < m; o += 64u) {
                unsigned e = (m - o < 64u) ? (m - o) : 64u;
                sscm_eval_sids_chunk_f64(V, &lut, ro, sids + o, vals + o, e, 1, wv_d);
                for (unsigned j = 0; j < e; j++) {
                    int32_t sid = sids[o + j];
                    int64_t p0 = ctx->st_ptr[sid], p1 = ctx->st_ptr[sid + 1];
                    if (p0 < p1) sscm_spa_scatter_row(nz_cols, &n_nz, mark, tag, acc, ctx->st_col, ctx->st_val, p0, p1, wv_d[j]);
                }
            }
        } else {
            for (uint32_t j = 0; j < m; j++) {
                int32_t sid = sids[j], sco;
                uint32_t rx = vals[j];
                const int32_t *cos;
                int64_t dc = sscm_tr_sid_cols(St, V, sid, &sco, &cos);
                for (int64_t d = 0; d < dc; d++) {
                    int32_t co = cos[d];
                    double xv = sscm_eval_entry(V, &lut, ro, co, sid, rx);
                    if (xv == 0.0) continue;
                    int64_t p0 = ctx->m_indptr[co], p1 = ctx->m_indptr[co + 1];
                    if (ctx->use_array_spa) {
                        sscm_spa_scatter_row(nz_cols, &n_nz, mark, tag, acc, ctx->m_indices, ctx->m_data, p0, p1, xv);
                    } else {
                        for (int64_t p = p0; p < p1; p++) {
                            if (sscm_hash_spa_add(&hspa, ctx->m_indices[p], xv * ctx->m_data[p]) != SSCM_OK) {
                                atomic_claim32(&ctx->err, SSCM_ENOMEM);
                                sscm_tr_cache_free(&cache);
                                sscm_hash_spa_free(&hspa);
                                return;
                            }
                        }
                    }
                }
            }
        }

        int64_t kept = 0;
        if (sscm_spgemm_flush_row(bb, ctx->dtype_tag, K, ctx->use_array_spa, nz_cols, nz_tmp, n_nz, acc, &hspa, &kept) != SSCM_OK) {
            atomic_claim32(&ctx->err, SSCM_ENOMEM);
            break;
        }
        ctx->row_nnz_out[ro + 1] = kept;
        if (sscm_job_stop_often(sc)) break;
    }

    sscm_tr_cache_free(&cache);
    if (!ctx->use_array_spa) sscm_hash_spa_free(&hspa);
}

SSCM_INLINE int sscm_rsp_accum_prod(
    const sscm_rsp_ctx *ctx, int64_t row_i, int32_t co, double prod,
    double *acc, uint32_t *mark, uint32_t tag, int32_t *nz_cols, int32_t *n_nz, sscm_hash_spa *hspa
) {
    if (prod == 0.0) return SSCM_OK;
    if (ctx->is_csr_out) {
        if (ctx->use_array_spa) {
            if (mark[co] != tag) { mark[co] = tag; acc[co] = prod; nz_cols[(*n_nz)++] = co; }
            else acc[co] += prod;
        } else if (sscm_hash_spa_add(hspa, co, prod) != SSCM_OK) {
            return SSCM_ENOMEM;
        }
    } else if (acc) {
        acc[co] += prod;
    } else if (ctx->dtype_tag == SSCM_OK_F32) {
        ((float *)ctx->Y)[(size_t)(row_i * ctx->ldy) + (size_t)co] += (float)prod;
    } else {
        ((double *)ctx->Y)[(size_t)(row_i * ctx->ldy) + (size_t)co] += prod;
    }
    return SSCM_OK;
}

static void sscm_rsp_tr_core(sscm_rsp_ctx *ctx, int64_t blk, sscm_scratch *sc) {
    if (atomic_get32(&ctx->err)) return;
    const sscm_store *St = ctx->St;
    const sscm_view *V = ctx->V;
    const unsigned tr_shift = St->L.tile_height_shift;
    const int32_t C = (int32_t)V->n_out_cols;
    const int64_t i0 = blk * ctx->block_rows;
    const int64_t i1 = (i0 + ctx->block_rows < ctx->m_rows) ? (i0 + ctx->block_rows) : ctx->m_rows;
    const int fast_st = (!V->has_dup_cols &&
                         (V->vt == SSCM_VT_F64 ||
                          (!V->c_post && (V->vt == SSCM_VT_INT || V->vt == SSCM_VT_F32 || V->vt == SSCM_VT_BOOL))));

    double *acc = NULL;
    uint32_t *mark = NULL;
    int32_t *nz_cols = NULL, *nz_tmp = NULL;
    uint32_t tag = 1u;
    sscm_hash_spa hspa;
    memset(&hspa, 0, sizeof(hspa));
#ifdef __CPROVER__
    double stk_acc[16] = {0.0};
    uint32_t stk_mark[16] = {0u};
    int32_t stk_nzc[16] = {0};
#endif

    if (ctx->is_csr_out) {
        if (ctx->use_array_spa) {
#ifdef __CPROVER__
            if (C <= 16) {
                acc = stk_acc; mark = stk_mark; nz_cols = stk_nzc; nz_tmp = NULL;
            } else
#endif
            sscm_spgemm_carve_spa(sc, C, &acc, &mark, &nz_cols, &nz_tmp);
        }
        else if (sscm_hash_spa_init(&hspa, SSCM_HASH_SPA_INIT_CAP) != SSCM_OK) { atomic_claim32(&ctx->err, SSCM_ENOMEM); return; }
    } else if (ctx->use_array_spa) {
#ifdef __CPROVER__
        if (C <= 16) acc = stk_acc;
        else
#endif
        acc = (double *)sc->extra;
    }

    sscm_tr_cache cache;
    sscm_tr_cache_init(&cache);
    sscm_row_lut lut = {0};

    for (int64_t i = i0; i < i1; i++) {
        int64_t wp0 = ctx->w_indptr[i], wp1 = ctx->w_indptr[i + 1];
        size_t y_off = (size_t)(i * ctx->ldy);
        if (!ctx->is_csr_out) {
            if (wp0 >= wp1) {
                sscm_zero_typed(ctx->Y, ctx->dtype_tag, y_off, (size_t)C);
                continue;
            }
            if (acc) memset(acc, 0, sizeof(double) * (size_t)C);
            else sscm_zero_typed(ctx->Y, ctx->dtype_tag, y_off, (size_t)C);
        } else {
            if (wp0 >= wp1) { ctx->row_nnz_out[i + 1] = 0; continue; }
            if (ctx->use_array_spa && ++tag == 0u) { memset(mark, 0, sizeof(uint32_t) * (size_t)C); tag = 1u; }
        }

        int32_t n_nz = 0;
        for (int64_t wp = wp0; wp < wp1; wp++) {
            double wv = ctx->w_data[wp];
            if (wv == 0.0) continue;
            int64_t ro = ctx->w_indices[wp];
            int64_t sr = sscm_view_stored_row(St, V, ro);
            int share = (wp + 1 < wp1) &&
                        ((sscm_view_stored_row(St, V, ctx->w_indices[wp + 1]) >> tr_shift) == (sr >> tr_shift));
            const int32_t *sids = NULL;
            const uint32_t *vals = NULL;
            uint32_t m = 0u;
            if (sscm_tr_fetch_row(&cache, St, sr, V->want_mask, 1, share, sc, &ctx->err, &sids, &vals, &m) != SSCM_OK) {
                goto done;
            }
            if (!m) continue;
            if (V->eval_mode == SSCM_EVAL_LUT) sscm_lut_init(&lut, V, ro);

            if (fast_st) {
                double wv_d[64];
                for (uint32_t o = 0; o < m; o += 64u) {
                    unsigned e = (m - o < 64u) ? (m - o) : 64u;
                    sscm_eval_sids_chunk_f64(V, &lut, ro, sids + o, vals + o, e, 1, wv_d);
                    for (unsigned j = 0; j < e; j++) {
                        int32_t sid = sids[o + j];
                        int32_t co = V->col_of_stored ? V->col_of_stored[sid] : St->L.src_of_stored[sid];
                        if (co >= 0 && sscm_rsp_accum_prod(ctx, i, co, wv * wv_d[j], acc, mark, tag, nz_cols, &n_nz, &hspa) != SSCM_OK) {
                            atomic_claim32(&ctx->err, SSCM_ENOMEM);
                            goto done;
                        }
                    }
                }
            } else {
                for (uint32_t j = 0; j < m; j++) {
                    int32_t sid = sids[j], sco;
                    uint32_t rx = vals[j];
                    const int32_t *cos;
                    int64_t dc = sscm_tr_sid_cols(St, V, sid, &sco, &cos);
                    for (int64_t d = 0; d < dc; d++) {
                        int32_t co = cos[d];
                        if (sscm_rsp_accum_prod(ctx, i, co, wv * sscm_eval_entry(V, &lut, ro, co, sid, rx),
                                                acc, mark, tag, nz_cols, &n_nz, &hspa) != SSCM_OK) {
                            atomic_claim32(&ctx->err, SSCM_ENOMEM);
                            goto done;
                        }
                    }
                }
            }
        }

        if (ctx->is_csr_out) {
            int64_t kept = 0;
            if (sscm_spgemm_flush_row(&ctx->blks[blk], ctx->dtype_tag, C, ctx->use_array_spa, nz_cols, nz_tmp, n_nz, acc, &hspa, &kept) != SSCM_OK) {
                atomic_claim32(&ctx->err, SSCM_ENOMEM);
                break;
            }
            ctx->row_nnz_out[i + 1] = kept;
        } else if (acc) {
            if (ctx->dtype_tag == SSCM_OK_F32) {
                float *yb = (float *)ctx->Y;
                for (int32_t c = 0; c < C; c++) yb[y_off + (size_t)c] = (float)acc[c];
            } else {
                double *yb = (double *)ctx->Y;
                for (int32_t c = 0; c < C; c++) yb[y_off + (size_t)c] = acc[c];
            }
        }
        if (sscm_job_stop_often(sc)) break;
    }

done:
    sscm_tr_cache_free(&cache);
    if (ctx->is_csr_out && !ctx->use_array_spa) sscm_hash_spa_free(&hspa);
}

static void sscm_rmatmul_sparse_item_tr(void *vctx, int64_t blk, sscm_scratch *sc) {
    sscm_rsp_tr_core((sscm_rsp_ctx *)vctx, blk, sc);
}

static void sscm_rspgemm_item_tr(void *vctx, int64_t blk, sscm_scratch *sc) {
    sscm_rsp_tr_core((sscm_rsp_ctx *)vctx, blk, sc);
}

static void sscm_rmatmul_item_tr(void *vctx, int64_t blk, sscm_scratch *sc) {
    sscm_rmatmul_ctx *ctx = (sscm_rmatmul_ctx *)vctx;
    if (atomic_get32(&ctx->err) || sc->slot >= ctx->n_slots) return;
    const sscm_store *St = ctx->St;
    const sscm_view *V = ctx->V;
    const unsigned tr_shift = St->L.tile_height_shift;
    const int64_t B = (int64_t)1 << tr_shift;
    const uint32_t tr_mask = (uint32_t)B - 1u;
    const int kt = ctx->kt;
    const int k0 = ctx->k0;
    const int64_t r0 = blk * ctx->block_rows;
    const int64_t r1 = (r0 + ctx->block_rows < V->n_out_rows) ? (r0 + ctx->block_rows) : V->n_out_rows;
    size_t z_slot_off = (size_t)sc->slot * (size_t)ctx->slot_rows * (size_t)kt;
    const int is_raw = (V->eval_mode == SSCM_EVAL_RAW);

    /* Direct grid-row streaming into `Z_loc[sid, 0..kt)` when physical rows align! */
    if (ctx->fast_gt1 && !V->st_rows && !St->L.has_row_order &&
        ((r0 & (B - 1)) == 0) && (r1 == St->n_rows || ((r1 & (B - 1)) == 0))) {
        const int64_t ps0 = r0 >> tr_shift;
        const int64_t ps1 = sscm_calc_grid_rows(r1, tr_shift);
        const int is_inline = (V->eval_mode == SSCM_EVAL_INLINE);
        SSCM_DECL_ROW_LUTS_TR(luts);

        for (int64_t ps = ps0; ps < ps1; ps++) {
            sscm_rec R;
            const uint8_t *buf = sscm_rec_open_tr(St, ps, V->want_mask, &R);
            if (R.corrupt) { atomic_claim32(&ctx->err, SSCM_ECORRUPT); return; }
            uint64_t mk = R.tile_mask & V->want_mask;
            if (!mk) continue;

            int64_t ro_base = ps << tr_shift;
            int64_t b_cnt = (r1 - ro_base < B) ? (r1 - ro_base) : B;
            uint64_t lut_ready = 0ULL;
            uint16_t tr_codes[64];
            if (V->w1_dict) {
                sscm_svec_get_block64((const sscm_svec *)V->op_vec_codes[0], ro_base, (int)b_cnt, tr_codes);
            }

            for (; mk; mk &= mk - 1ULL) {
                int s = ctz64(mk);
                uint32_t glo = (uint32_t)St->L.col_cuts[s];
                uint32_t U_phys = sscm_tile_width(St, s) << tr_shift;
                size_t vpos = 0u;
                uint32_t m = sscm_tile(buf, &R, s, U_phys, sc->ids, NULL, sc, &vpos);
                if (R.corrupt) { atomic_claim32(&ctx->err, SSCM_ECORRUPT); return; }
                if (!m) continue;
                sscm_vh H;
                if (sscm_vhdr(buf, vpos, R.tile_end[s], m, &H) != R.tile_end[s]) {
                    atomic_claim32(&ctx->err, SSCM_ECORRUPT);
                    return;
                }
                if (!H.all_ones) sscm_values_from_vh(buf, &H, m, sc->vals);

                if (ctx->dtype_tag == SSCM_OK_F32) {
                    sscm_tr_rmatmul_tile_fast_f32(V, is_raw, is_inline, tr_shift, tr_mask, ro_base, b_cnt, glo, m,
                                                  (int)H.all_ones, sc->ids, sc->vals, luts, &lut_ready, tr_codes,
                                                  (const float *)ctx->U_mat, ctx->ldu, k0, kt, (float *)ctx->slot_Z, z_slot_off);
                } else {
                    sscm_tr_rmatmul_tile_fast_f64(V, is_raw, is_inline, tr_shift, tr_mask, ro_base, b_cnt, glo, m,
                                                  (int)H.all_ones, sc->ids, sc->vals, luts, &lut_ready, tr_codes,
                                                  (const double *)ctx->U_mat, ctx->ldu, k0, kt, (double *)ctx->slot_Z, z_slot_off);
                }
            }
            if (sscm_job_stop_often(sc)) return;
        }
        return;
    }

    sscm_tr_cache cache;
    sscm_tr_cache_init(&cache);
    sscm_row_lut lut = {0};

    for (int64_t ro = r0; ro < r1; ro++) {
        int64_t sr = sscm_view_stored_row(St, V, ro);
        int share = sscm_tr_share_next(St, V, ro, r1, sr);
        const int32_t *sids = NULL;
        const uint32_t *vals = NULL;
        uint32_t m = 0u;
        if (sscm_tr_fetch_row(&cache, St, sr, V->want_mask, 1, share, sc, &ctx->err, &sids, &vals, &m) != SSCM_OK) break;
        if (!m) { if (sscm_job_stop_often(sc)) break; continue; }
        if (V->eval_mode == SSCM_EVAL_LUT) sscm_lut_init(&lut, V, ro);
        size_t u_off = (size_t)(ro * ctx->ldu + k0);

        if (ctx->fast_gt1) {
            if (ctx->dtype_tag == SSCM_OK_F32) {
                sscm_tr_rmatmul_row_fast_f32(V, &lut, ro, sids, vals, m,
                                             (const float *)ctx->U_mat, u_off, kt, (float *)ctx->slot_Z, z_slot_off);
            } else {
                sscm_tr_rmatmul_row_fast_f64(V, &lut, ro, sids, vals, m,
                                             (const double *)ctx->U_mat, u_off, kt, (double *)ctx->slot_Z, z_slot_off);
            }
        } else {
            for (uint32_t j = 0; j < m; j++) {
                int32_t sid = sids[j], sco;
                uint32_t raw_x = vals[j];
                const int32_t *cos;
                int64_t dc = sscm_tr_sid_cols(St, V, sid, &sco, &cos);
                for (int64_t d = 0; d < dc; d++) {
                    int32_t co = cos[d];
                    size_t z_off = z_slot_off + (size_t)co * (size_t)kt;
                    if (ctx->dtype_tag == SSCM_OK_I64) {
                        int64_t vi = is_raw ? (int64_t)raw_x : (int64_t)sscm_eval_entry(V, &lut, ro, co, sid, raw_x);
                        int64_t *zb = (int64_t *)ctx->slot_Z;
                        const int64_t *ub = (const int64_t *)ctx->U_mat;
                        for (int k = 0; k < kt; k++) zb[z_off + (size_t)k] += vi * ub[u_off + (size_t)k];
                    } else if (ctx->dtype_tag == SSCM_OK_F32) {
                        float vf = (float)sscm_eval_entry(V, &lut, ro, co, sid, raw_x);
                        float *zb = (float *)ctx->slot_Z;
                        const float *ub = (const float *)ctx->U_mat;
                        for (int k = 0; k < kt; k++) zb[z_off + (size_t)k] += vf * ub[u_off + (size_t)k];
                    } else {
                        double vd = sscm_eval_entry(V, &lut, ro, co, sid, raw_x);
                        double *zb = (double *)ctx->slot_Z;
                        const double *ub = (const double *)ctx->U_mat;
                        for (int k = 0; k < kt; k++) zb[z_off + (size_t)k] += vd * ub[u_off + (size_t)k];
                    }
                }
            }
        }
        if (sscm_job_stop_often(sc)) break;
    }

    sscm_tr_cache_free(&cache);
}

/* 1-decode L2-slab-bucketed multi-row tile `rSpMM` (`tile_height > 1`, `fast_gt1`) */
typedef struct {
    void *flat_wv;
    void *bkt_wv;
    uint32_t *flat_rc;
    uint32_t *bkt_rc;
    uint16_t *flat_slab;
    size_t *blk_slab_cnt;
    size_t *blk_slab_dst;
    size_t *slab_off;
} sscm_rmm_tr_bufs;

typedef struct {
    const sscm_store *St;
    const sscm_view *V;
    int dtype_tag;
    int direct_tr;
    unsigned slab_shift;
    uint32_t slab_mask;
    int32_t n_slabs;
    int64_t ro_w0;
    const int64_t *blk_lim;
    const size_t *blk_base;
    size_t *blk_emit;
    sscm_rmm_tr_bufs B;
    int ncols;
    int n_panels;
    int cpost_in_epilogue;
    const void *U_mat;
    int64_t ldu;
    void *Z;
    int64_t ldz;
    void *ws_pool;
    int n_ws_slots;
    size_t ws_stride;
    atomic_i32 err;
} sscm_rmm_tr_fast_ctx;

static inline size_t sscm_rmm_tr_carve(
    void *raw, size_t cap_e, size_t elem_sz, int max_blks, int32_t n_slabs, sscm_rmm_tr_bufs *B
) {
    size_t s_wv  = (cap_e * elem_sz + 63u) & ~(size_t)63u;
    size_t s_rc  = (cap_e * sizeof(uint32_t) + 63u) & ~(size_t)63u;
    size_t s_sl  = (cap_e * sizeof(uint16_t) + 63u) & ~(size_t)63u;
    size_t s_bs  = ((size_t)max_blks * (size_t)n_slabs * sizeof(size_t) + 63u) & ~(size_t)63u;
    size_t s_off = (((size_t)n_slabs + 1u) * sizeof(size_t) + 63u) & ~(size_t)63u;
    size_t total = 2u * s_wv + 2u * s_rc + s_sl + 2u * s_bs + s_off + 64u;
    if (!raw) return total;
    char *p = sscm_align_ptr64(raw);
    B->flat_wv      = (void *)p;     p += s_wv;
    B->bkt_wv       = (void *)p;     p += s_wv;
    B->flat_rc      = (uint32_t *)p; p += s_rc;
    B->bkt_rc       = (uint32_t *)p; p += s_rc;
    B->flat_slab    = (uint16_t *)p; p += s_sl;
    B->blk_slab_cnt = (size_t *)p;   p += s_bs;
    B->blk_slab_dst = (size_t *)p;   p += s_bs;
    B->slab_off     = (size_t *)p;
    return total;
}

static inline size_t sscm_rmm_tr_plan_win(
    const sscm_store *St, const sscm_view *V, const uint32_t *SSCM_RESTRICT cnnz, int direct_tr,
    int64_t total_len, int64_t max_span, uint64_t nnz_win_cap, int max_blks,
    int64_t w0, int64_t *out_w1, int *out_n_blks,
    int64_t blk_lim[65], size_t blk_base[65]
) {
    const unsigned tr_shift = St->L.tile_height_shift;
    int64_t w1 = w0;
    uint64_t wn = 0ULL;
    if (direct_tr) {
        while (w1 < total_len && (w1 - w0) < max_span && (wn == 0ULL || wn + cnnz[w1] <= nnz_win_cap)) {
            wn += cnnz[w1++];
        }
    } else {
        int64_t prev_ps = -1, prev_sr = -1;
        while (w1 < total_len && (w1 - w0) < max_span) {
            int64_t sr = sscm_view_stored_row(St, V, w1);
            int64_t ps = sr >> tr_shift;
            uint64_t add = (ps != prev_ps || sr <= prev_sr) ? (uint64_t)cnnz[ps] : 0ULL;
            if (wn > 0ULL && wn + add > nnz_win_cap) break;
            wn += add;
            prev_ps = ps; prev_sr = sr; w1++;
        }
    }
    *out_w1 = w1;
    int64_t span = w1 - w0;
    if (span <= 0 || wn == 0ULL) { *out_n_blks = 0; return 0u; }
    int n_blks = ((int64_t)max_blks < span) ? max_blks : (int)span;
    if (n_blks < 1) n_blks = 1;
    blk_lim[0] = w0;
    blk_base[0] = 0u;
    for (int b = 0; b < n_blks; b++) {
        int64_t lo = w0 + ((int64_t)b * span) / n_blks;
        int64_t hi = w0 + ((int64_t)(b + 1) * span) / n_blks;
        blk_lim[b + 1] = hi;
        size_t sb = 0u;
        if (direct_tr) {
            for (int64_t p = lo; p < hi; p++) sb += (size_t)cnnz[p];
        } else {
            int64_t prev_ps = -1, prev_sr = -1;
            for (int64_t ro = lo; ro < hi; ro++) {
                int64_t sr = sscm_view_stored_row(St, V, ro);
                int64_t ps = sr >> tr_shift;
                if (ps != prev_ps || sr <= prev_sr) sb += (size_t)cnnz[ps];
                prev_ps = ps; prev_sr = sr;
            }
        }
        blk_base[b + 1] = blk_base[b] + sb;
    }
    *out_n_blks = n_blks;
    return blk_base[n_blks];
}

static void sscm_rmm_tr_dec_item(void *vctx, int64_t blk, sscm_scratch *sc) {
    sscm_rmm_tr_fast_ctx *ctx = (sscm_rmm_tr_fast_ctx *)vctx;
    if (atomic_get32(&ctx->err)) { ctx->blk_emit[blk] = 0u; return; }
    const sscm_store *St = ctx->St;
    const sscm_view *V = ctx->V;
    const unsigned tr_shift = St->L.tile_height_shift;
    const unsigned sl_sh = ctx->slab_shift;
    const uint32_t sl_mk = ctx->slab_mask;
    const int is_raw = (V->eval_mode == SSCM_EVAL_RAW);
    const int is_inline = (V->eval_mode == SSCM_EVAL_INLINE);
    const int is_f32 = (ctx->dtype_tag == SSCM_OK_F32);
    const int apply_c_post = !ctx->cpost_in_epilogue;
    size_t cnt_off = (size_t)blk * (size_t)ctx->n_slabs;
    const size_t base = ctx->blk_base[blk];
    const size_t emit_cap = ctx->blk_base[blk + 1] - base;
    size_t emit = 0u;
    float *SSCM_RESTRICT fwv_f_base = (float *)ctx->B.flat_wv;
    double *SSCM_RESTRICT fwv_d_base = (double *)ctx->B.flat_wv;

    if (!ctx->direct_tr) {
        const int64_t r0 = ctx->blk_lim[blk], r1 = ctx->blk_lim[blk + 1];
        sscm_tr_cache cache;
        sscm_tr_cache_init(&cache);
        sscm_row_lut lut = {0};
        for (int64_t ro = r0; ro < r1 && emit < emit_cap; ro++) {
            int64_t sr = sscm_view_stored_row(St, V, ro);
            int share = sscm_tr_share_next(St, V, ro, r1, sr);
            const int32_t *sids = NULL;
            const uint32_t *vals = NULL;
            uint32_t m = 0u;
            if (sscm_tr_fetch_row(&cache, St, sr, V->want_mask, 1, share, sc, &ctx->err, &sids, &vals, &m) != SSCM_OK) {
                break;
            }
            if (!m) { if (sscm_job_stop_often(sc)) break; continue; }
            if (V->eval_mode == SSCM_EVAL_LUT) sscm_lut_init(&lut, V, ro);
            uint32_t ro_rel = (uint32_t)(ro - ctx->ro_w0) << 16;
            float wv_f[64];
            double wv_d[64];
            uint32_t j = 0u;
            while (j < m && emit < emit_cap) {
                int32_t sel_sid[64];
                uint32_t sel_v[64];
                unsigned nc = 0u;
                const int32_t *chunk_sid = sids + j;
                const uint32_t *chunk_val = vals + j;
                size_t rem = emit_cap - emit;
                unsigned max_nc = (rem < 64u) ? (unsigned)rem : 64u;
                if (!V->col_of_stored) {
                    nc = (m - j < max_nc) ? (m - j) : max_nc;
                    j += nc;
                } else {
                    for (; j < m && nc < max_nc; j++) {
                        int32_t sid = sids[j];
                        if (V->col_of_stored[sid] < 0) continue;
                        sel_sid[nc] = sid; sel_v[nc] = vals[j]; nc++;
                    }
                    if (!nc) break;
                    chunk_sid = sel_sid; chunk_val = sel_v;
                }
                if (is_f32) sscm_eval_sids_chunk_f32(V, &lut, ro, chunk_sid, chunk_val, nc, apply_c_post, wv_f);
                else sscm_eval_sids_chunk_f64(V, &lut, ro, chunk_sid, chunk_val, nc, apply_c_post, wv_d);
                for (unsigned u = 0u; u < nc; u++) {
                    uint32_t usid = (uint32_t)chunk_sid[u];
                    uint16_t sl = (uint16_t)(usid >> sl_sh);
                    size_t idx = base + emit;
                    ctx->B.flat_rc[idx] = ro_rel | (usid & sl_mk);
                    ctx->B.flat_slab[idx] = sl;
                    if (is_f32) fwv_f_base[idx] = wv_f[u]; else fwv_d_base[idx] = wv_d[u];
                    ctx->B.blk_slab_cnt[cnt_off + sl]++;
                    emit++;
                }
            }
            if (sscm_job_stop_often(sc)) break;
        }
        sscm_tr_cache_free(&cache);
        ctx->blk_emit[blk] = emit;
        return;
    }

    const int64_t B = (int64_t)1 << tr_shift;
    const uint32_t tr_mask = (uint32_t)B - 1u;
    const int64_t M = V->n_out_rows;
    const int64_t ps0 = ctx->blk_lim[blk], ps1 = ctx->blk_lim[blk + 1];
    SSCM_DECL_ROW_LUTS_TR(luts);

    for (int64_t ps = ps0; ps < ps1 && emit < emit_cap; ps++) {
        sscm_rec R;
        const uint8_t *buf = sscm_rec_open_tr(St, ps, V->want_mask, &R);
        if (R.corrupt) { atomic_claim32(&ctx->err, SSCM_ECORRUPT); break; }
        uint64_t mk = R.tile_mask & V->want_mask;
        if (!mk) continue;

        int64_t ro_base = ps << tr_shift;
        int64_t b_cnt = (M - ro_base < B) ? (M - ro_base) : B;
        uint32_t ro_rel_base = (uint32_t)(ro_base - ctx->ro_w0);
        uint64_t lut_ready = 0ULL;
        uint16_t tr_codes[64];
        if (V->w1_dict) {
            sscm_svec_get_block64((const sscm_svec *)V->op_vec_codes[0], ro_base, (int)b_cnt, tr_codes);
        }

        for (; mk && emit < emit_cap; mk &= mk - 1ULL) {
            int s = ctz64(mk);
            uint32_t glo = (uint32_t)St->L.col_cuts[s];
            uint32_t U_phys = sscm_tile_width(St, s) << tr_shift;
            size_t vpos = 0u;
            uint32_t m = sscm_tile(buf, &R, s, U_phys, sc->ids, NULL, sc, &vpos);
            if (R.corrupt) { atomic_claim32(&ctx->err, SSCM_ECORRUPT); goto out_emit; }
            if (!m) continue;
            sscm_vh H;
            if (sscm_vhdr(buf, vpos, R.tile_end[s], m, &H) != R.tile_end[s]) {
                atomic_claim32(&ctx->err, SSCM_ECORRUPT);
                goto out_emit;
            }
            if (!H.all_ones) sscm_values_from_vh(buf, &H, m, sc->vals);

            if (!is_inline) {
                for (uint32_t j = 0; j < m && emit < emit_cap; j++) {
                    uint32_t pid = sc->ids[j];
                    uint32_t lr = pid & tr_mask;
                    if ((int64_t)lr >= b_cnt) continue;
                    uint32_t sid = glo + (pid >> tr_shift);
                    if (V->col_of_stored && V->col_of_stored[sid] < 0) continue;
                    uint32_t rx = H.all_ones ? 1u : sc->vals[j];
                    double vd = is_raw ? (double)rx : sscm_eval_tr_lut(luts, &lut_ready, tr_codes, V, ro_base, lr, rx);
                    if (apply_c_post && V->c_post) vd *= V->c_post_st[sid];
                    uint16_t sl = (uint16_t)(sid >> sl_sh);
                    size_t idx = base + emit;
                    ctx->B.flat_rc[idx] = ((ro_rel_base + lr) << 16) | (sid & sl_mk);
                    ctx->B.flat_slab[idx] = sl;
                    if (is_f32) fwv_f_base[idx] = (float)vd; else fwv_d_base[idx] = vd;
                    ctx->B.blk_slab_cnt[cnt_off + sl]++;
                    emit++;
                }
            } else {
                uint8_t c_lr[64];
                int32_t c_sid[64];
                uint32_t c_val[64];
                float c_wvf[64];
                double c_wvd[64];
                uint32_t j = 0u;
                while (j < m && emit < emit_cap) {
                    unsigned nc = 0u;
                    size_t rem = emit_cap - emit;
                    unsigned max_nc = (rem < 64u) ? (unsigned)rem : 64u;
                    for (; j < m && nc < max_nc; j++) {
                        uint32_t pid = sc->ids[j];
                        uint32_t lr = pid & tr_mask;
                        if ((int64_t)lr >= b_cnt) continue;
                        int32_t sid = (int32_t)(glo + (pid >> tr_shift));
                        if (V->col_of_stored && V->col_of_stored[sid] < 0) continue;
                        c_lr[nc] = (uint8_t)lr;
                        c_sid[nc] = sid;
                        if (!H.all_ones) c_val[nc] = sc->vals[j];
                        nc++;
                    }
                    if (!nc) break;
                    if (is_f32) sscm_eval_tile_inline_chunk_f32(V, ro_base, c_lr, c_sid, H.all_ones ? NULL : c_val, nc, apply_c_post, c_wvf);
                    else sscm_eval_tile_inline_chunk_f64(V, ro_base, c_lr, c_sid, H.all_ones ? NULL : c_val, nc, apply_c_post, c_wvd);
                    for (unsigned u = 0u; u < nc; u++) {
                        uint32_t usid = (uint32_t)c_sid[u];
                        uint16_t sl = (uint16_t)(usid >> sl_sh);
                        size_t idx = base + emit;
                        ctx->B.flat_rc[idx] = ((ro_rel_base + c_lr[u]) << 16) | (usid & sl_mk);
                        ctx->B.flat_slab[idx] = sl;
                        if (is_f32) fwv_f_base[idx] = c_wvf[u]; else fwv_d_base[idx] = c_wvd[u];
                        ctx->B.blk_slab_cnt[cnt_off + sl]++;
                        emit++;
                    }
                }
            }
        }
        if (sscm_job_stop_often(sc)) break;
    }
out_emit:
    ctx->blk_emit[blk] = emit;
}

static void sscm_rmm_tr_scat_item(void *vctx, int64_t blk, sscm_scratch *sc) {
    (void)sc;
    sscm_rmm_tr_fast_ctx *ctx = (sscm_rmm_tr_fast_ctx *)vctx;
    size_t dst_off = (size_t)blk * (size_t)ctx->n_slabs;
    const size_t base = ctx->blk_base[blk];
    const size_t n = ctx->blk_emit[blk];
    uint32_t *SSCM_RESTRICT brc = ctx->B.bkt_rc;
    if (ctx->dtype_tag == SSCM_OK_F32) {
        const float *SSCM_RESTRICT fwv = (const float *)ctx->B.flat_wv;
        float *SSCM_RESTRICT bwv = (float *)ctx->B.bkt_wv;
        for (size_t j = 0u; j < n; j++) {
            size_t d = ctx->B.blk_slab_dst[dst_off + ctx->B.flat_slab[base + j]]++;
            brc[d] = ctx->B.flat_rc[base + j];
            bwv[d] = fwv[base + j];
        }
    } else {
        const double *SSCM_RESTRICT fwv = (const double *)ctx->B.flat_wv;
        double *SSCM_RESTRICT bwv = (double *)ctx->B.bkt_wv;
        for (size_t j = 0u; j < n; j++) {
            size_t d = ctx->B.blk_slab_dst[dst_off + ctx->B.flat_slab[base + j]]++;
            brc[d] = ctx->B.flat_rc[base + j];
            bwv[d] = fwv[base + j];
        }
    }
}

static void sscm_rmm_tr_acc_item(void *vctx, int64_t sl_idx, sscm_scratch *sc) {
    sscm_rmm_tr_fast_ctx *ctx = (sscm_rmm_tr_fast_ctx *)vctx;
    const size_t e0 = ctx->B.slab_off[sl_idx], e1 = ctx->B.slab_off[sl_idx + 1];
    if (e0 >= e1) return;

    const sscm_store *St = ctx->St;
    const sscm_view *V = ctx->V;
    const uint32_t slab_w = ctx->slab_mask + 1u;
    const uint32_t glo = (uint32_t)sl_idx << ctx->slab_shift;
    const uint32_t U = ((int32_t)(glo + slab_w) <= St->L.n_cols) ? slab_w : (uint32_t)(St->L.n_cols - (int32_t)glo);

#ifdef __CPROVER__
#ifndef SSCM_CBMC_COVER_PASS
    __CPROVER_assert((size_t)U * (size_t)ctx->ncols <= 32u, "cbmc rmm_tr_acc stack workspace <= 32");
#endif
    if (ctx->dtype_tag == SSCM_OK_F32) {
        float z_stk[32];
        sscm_rmm_tr_acc_panels_f32(
            St, V, glo, U, ctx->ncols, ctx->n_panels, ctx->cpost_in_epilogue, ctx->ro_w0,
            e0, e1, ctx->B.bkt_rc, ctx->B.bkt_wv,
            ctx->U_mat, ctx->ldu, ctx->Z, ctx->ldz, z_stk, sc
        );
    } else {
        double z_stk[32];
        sscm_rmm_tr_acc_panels_f64(
            St, V, glo, U, ctx->ncols, ctx->n_panels, ctx->cpost_in_epilogue, ctx->ro_w0,
            e0, e1, ctx->B.bkt_rc, ctx->B.bkt_wv,
            ctx->U_mat, ctx->ldu, ctx->Z, ctx->ldz, z_stk, sc
        );
    }
#else
    char *ws_base = NULL;
    char *ws_heap_raw = NULL;
    if (!ctx->ws_pool) {
        ws_base = (char *)sc->extra;
    } else if (sc->slot < ctx->n_ws_slots) {
        ws_base = (char *)ctx->ws_pool + (size_t)sc->slot * ctx->ws_stride;
    } else {
        ws_heap_raw = (char *)malloc(ctx->ws_stride + 64u);
        if (!ws_heap_raw) {
            if (sc->job) atomic_claim32(&sc->job->cancel, SSCM_ENOMEM);
            return;
        }
        ws_base = sscm_align_ptr64(ws_heap_raw);
    }

    if (ctx->dtype_tag == SSCM_OK_F32) {
        sscm_rmm_tr_acc_panels_f32(
            St, V, glo, U, ctx->ncols, ctx->n_panels, ctx->cpost_in_epilogue, ctx->ro_w0,
            e0, e1, ctx->B.bkt_rc, ctx->B.bkt_wv,
            ctx->U_mat, ctx->ldu, ctx->Z, ctx->ldz, ws_base, sc
        );
    } else {
        sscm_rmm_tr_acc_panels_f64(
            St, V, glo, U, ctx->ncols, ctx->n_panels, ctx->cpost_in_epilogue, ctx->ro_w0,
            e0, e1, ctx->B.bkt_rc, ctx->B.bkt_wv,
            ctx->U_mat, ctx->ldu, ctx->Z, ctx->ldz, ws_base, sc
        );
    }
    free(ws_heap_raw);
#endif
}

static int sscm_rmatmul_tr_fast(
    const sscm_store *St, const sscm_view *V,
    const void *U_mat, int64_t ldu, int ncols, int dtype_tag, int nt,
    int cpost_in_epilogue,
    void *Z, int64_t ldz
) {
    const unsigned tr_shift = St->L.tile_height_shift;
    const int direct_tr = (!V->st_rows && !St->L.has_row_order);
    const int64_t total_len = direct_tr ? sscm_calc_grid_rows(V->n_out_rows, tr_shift) : V->n_out_rows;
    if (total_len <= 0 || St->L.n_cols <= 0) return SSCM_OK;

    uint32_t *cnnz = (uint32_t *)malloc((size_t)(St->grid_rows > 0 ? St->grid_rows : 1) * sizeof(uint32_t));
    if (!cnnz) return SSCM_ENOMEM;
    sscm_pfor64_unpack_u32(&St->gr_nnz_pfor, cnnz);

    const size_t elem_sz = (dtype_tag == SSCM_OK_F32) ? 4u : 8u;
    const unsigned slab_shift = (St->L.n_cols >= 65536) ? 11u : ((St->L.n_cols >= 8192) ? 9u : ((St->L.n_cols >= 2048) ? 7u : 5u));
    const uint32_t slab_w = 1u << slab_shift;
    const uint32_t slab_mask = slab_w - 1u;
    const int32_t n_slabs = (St->L.n_cols + (int32_t)slab_w - 1) >> slab_shift;

    const size_t zslab_cap = (size_t)1536 << 10;
    int kt_cap = (int)(zslab_cap / ((size_t)slab_w * elem_sz));
    if (kt_cap < 1) kt_cap = 1;
    if (kt_cap > 128) kt_cap = 128;
    const int n_panels = (ncols + kt_cap - 1) / kt_cap;
    const int kt_max = (ncols + n_panels - 1) / n_panels;
    const size_t ws_stride = (((size_t)slab_w * (size_t)kt_max * elem_sz) + 63u) & ~(size_t)63u;

    const int64_t max_span = direct_tr ? ((int64_t)65536 >> tr_shift) : (int64_t)65536;
    const uint64_t nnz_win_cap = 768000ULL;
    const int max_blks = (nt * 2 > 64) ? 64 : (nt * 2 < 1 ? 1 : nt * 2);

    int64_t blk_lim[65];
    size_t blk_base[65];
    size_t blk_emit[64];
    size_t cap_e = 0u;
    for (int64_t w0 = 0, w1 = 0; w0 < total_len; w0 = w1) {
        int nb = 0;
        size_t need = sscm_rmm_tr_plan_win(
            St, V, cnnz, direct_tr, total_len, max_span, nnz_win_cap, max_blks,
            w0, &w1, &nb, blk_lim, blk_base
        );
        if (need > cap_e) cap_e = need;
    }
    if (cap_e == 0u) { free(cnnz); return SSCM_OK; }

    int use_pool_extra = (ws_stride <= ((size_t)4 << 20));
    int n_ws_slots = use_pool_extra ? 0 : (nt + 2);
    void *ws_pool_raw = NULL, *ws_pool = NULL;
    if (!use_pool_extra) {
        ws_pool_raw = malloc((size_t)n_ws_slots * ws_stride + 64u);
        if (!ws_pool_raw) { free(cnnz); return SSCM_ENOMEM; }
        ws_pool = (void *)sscm_align_ptr64(ws_pool_raw);
    }

    sscm_rmm_tr_bufs B = {0};
    void *buf_raw = NULL;
#ifdef __CPROVER__
#ifndef SSCM_CBMC_COVER_PASS
    __CPROVER_assert(cap_e <= 32u && (size_t)max_blks * (size_t)n_slabs <= 16u && n_slabs <= 8,
                     "cbmc small-store rmm_tr_fast bounds");
#endif
    if (dtype_tag == SSCM_OK_F32) {
        B.flat_wv = (void *)(float *)calloc(32u, sizeof(float));
        B.bkt_wv  = (void *)(float *)calloc(32u, sizeof(float));
    } else {
        B.flat_wv = (void *)(double *)calloc(32u, sizeof(double));
        B.bkt_wv  = (void *)(double *)calloc(32u, sizeof(double));
    }
    B.flat_rc      = (uint32_t *)calloc(32u, sizeof(uint32_t));
    B.bkt_rc       = (uint32_t *)calloc(32u, sizeof(uint32_t));
    B.flat_slab    = (uint16_t *)calloc(32u, sizeof(uint16_t));
    B.blk_slab_cnt = (size_t *)calloc(16u, sizeof(size_t));
    B.blk_slab_dst = (size_t *)calloc(16u, sizeof(size_t));
    B.slab_off     = (size_t *)calloc(16u, sizeof(size_t));
#else
    buf_raw = malloc(sscm_rmm_tr_carve(NULL, cap_e, elem_sz, max_blks, n_slabs, NULL));
    if (!buf_raw) { free(ws_pool_raw); free(cnnz); return SSCM_ENOMEM; }
    sscm_rmm_tr_carve(buf_raw, cap_e, elem_sz, max_blks, n_slabs, &B);
#endif

    sscm_scratch_spec dec_spec = {sscm_tile_buf_len(St), 0u};
    sscm_scratch_spec acc_spec = {0u, use_pool_extra ? (ws_stride + 64u) : 0u};

    int rc = SSCM_OK;
    for (int64_t w0 = 0, w1 = 0; w0 < total_len; w0 = w1) {
        int n_blks = 0;
        size_t win_ub = sscm_rmm_tr_plan_win(
            St, V, cnnz, direct_tr, total_len, max_span, nnz_win_cap, max_blks,
            w0, &w1, &n_blks, blk_lim, blk_base
        );
        if (n_blks <= 0 || win_ub == 0u) continue;
        memset(B.blk_slab_cnt, 0, sizeof(size_t) * (size_t)n_blks * (size_t)n_slabs);

        sscm_rmm_tr_fast_ctx fctx = {
            St, V, dtype_tag, direct_tr, slab_shift, slab_mask, n_slabs,
            direct_tr ? (w0 << tr_shift) : w0,
            blk_lim, blk_base, blk_emit, B,
            ncols, n_panels, cpost_in_epilogue, U_mat, ldu, Z, ldz,
            ws_pool, n_ws_slots, ws_stride, 0
        };

        int nt_dec = (nt < n_blks) ? nt : n_blks;
        rc = sscm_parallel_for(n_blks, nt_dec, sscm_rmm_tr_dec_item, &fctx, &dec_spec);
        int err = atomic_get32(&fctx.err);
        if (rc == SSCM_OK && err != 0) rc = err;
        if (rc != SSCM_OK) break;

        size_t cur = 0u;
        for (int32_t s = 0; s < n_slabs; s++) {
            B.slab_off[s] = cur;
            for (int b = 0; b < n_blks; b++) {
                size_t idx = (size_t)b * (size_t)n_slabs + (size_t)s;
                B.blk_slab_dst[idx] = cur;
                cur += B.blk_slab_cnt[idx];
            }
        }
        B.slab_off[n_slabs] = cur;
        if (cur == 0u) continue;

        rc = sscm_parallel_for(n_blks, nt_dec, sscm_rmm_tr_scat_item, &fctx, NULL);
        if (rc != SSCM_OK) break;

        int nt_acc = (nt < (int)n_slabs) ? nt : (int)n_slabs;
        rc = sscm_parallel_for(n_slabs, nt_acc, sscm_rmm_tr_acc_item, &fctx, &acc_spec);
        if (rc != SSCM_OK) break;
    }

#ifdef __CPROVER__
    free(B.flat_wv); free(B.bkt_wv); free(B.flat_rc); free(B.bkt_rc);
    free(B.flat_slab); free(B.blk_slab_cnt); free(B.blk_slab_dst); free(B.slab_off);
    (void)buf_raw;
#else
    free(buf_raw);
#endif
    free(ws_pool_raw);
    free(cnnz);
    return rc;
}

/* ---------------------------------------------------------------- 6. CSR, CSC, & Dense Conversions */

static void sscm_csr_cnt_item_tr(void *vctx, int64_t blk, sscm_scratch *sc) {
    sscm_csr_cnt_ctx *ctx = (sscm_csr_cnt_ctx *)vctx;
    if (atomic_get32(&ctx->err)) return;
    const sscm_store *St = ctx->St;
    const sscm_view *V = ctx->V;
    const int64_t r0 = blk * ctx->block_rows;
    const int64_t r1 = (r0 + ctx->block_rows < V->n_out_rows) ? (r0 + ctx->block_rows) : V->n_out_rows;
    sscm_row_lut lut = {0};
    sscm_tr_cache cache;
    sscm_tr_cache_init(&cache);

    for (int64_t ro = r0; ro < r1; ro++) {
        int64_t sr = sscm_view_stored_row(St, V, ro);
        int share = sscm_tr_share_next(St, V, ro, r1, sr);
        if (ctx->nz_only && V->eval_mode == SSCM_EVAL_LUT) sscm_lut_init(&lut, V, ro);
        int row_nz = (!ctx->nz_only) || sscm_row_is_strictly_nonzero_ex(V, ctx->mono, &lut, ro);

        const int32_t *sids = NULL;
        const uint32_t *vals = NULL;
        uint32_t m = 0u;
        if (sscm_tr_fetch_row(&cache, St, sr, V->want_mask, !row_nz, share, sc, &ctx->err, &sids, &vals, &m) != SSCM_OK) break;

        if (row_nz && !V->col_of_stored) {
            ctx->row_cnt[ro + 1] = (int64_t)m;
            if (sscm_job_stop_often(sc)) break;
            continue;
        }
        int64_t cnt = 0;
        for (uint32_t j = 0; j < m; j++) {
            int32_t sid = sids[j], sco;
            const int32_t *cos;
            int64_t dc = sscm_tr_sid_cols(St, V, sid, &sco, &cos);
            if (row_nz) {
                cnt += dc;
            } else {
                for (int64_t d = 0; d < dc; d++) {
                    if (sscm_eval_entry(V, &lut, ro, cos[d], sid, vals[j]) != 0.0) cnt++;
                }
            }
        }
        ctx->row_cnt[ro + 1] = cnt;
        if (sscm_job_stop_often(sc)) break;
    }

    sscm_tr_cache_free(&cache);
}

SSCM_INLINE void sscm_csc_win_emit_entry(
    const sscm_csc_win_ctx *ctx, const sscm_view *V, sscm_row_lut *lut, int is_raw,
    int64_t ro, int32_t co, int32_t sid, uint32_t rx,
    size_t row_off
) {
    if (ctx->pass == 0) {
        if (!ctx->nz_only || sscm_eval_entry(V, lut, ro, co, sid, rx) != 0.0) ctx->blk_cnt[row_off + (size_t)(co - ctx->c_lo)]++;
    } else if (is_raw) {
        int64_t pos = ctx->blk_cur[row_off + (size_t)(co - ctx->c_lo)]++;
        if (ctx->idx_i64) ((int64_t *)ctx->out_indices)[pos] = ro;
        else ((int32_t *)ctx->out_indices)[pos] = (int32_t)ro;
        sscm_write_u32(ctx->out_data, ctx->out_kind, pos, rx);
    } else {
        double vd = sscm_eval_entry(V, lut, ro, co, sid, rx);
        if (ctx->nz_only && vd == 0.0) return;
        int64_t pos = ctx->blk_cur[row_off + (size_t)(co - ctx->c_lo)]++;
        if (ctx->idx_i64) ((int64_t *)ctx->out_indices)[pos] = ro;
        else ((int32_t *)ctx->out_indices)[pos] = (int32_t)ro;
        sscm_write_val(ctx->out_data, ctx->out_kind, pos, vd);
    }
}

static void sscm_csc_win_item_tr(void *vctx, int64_t blk, sscm_scratch *sc) {
    sscm_csc_win_ctx *ctx = (sscm_csc_win_ctx *)vctx;
    if (atomic_get32(&ctx->err)) return;
    const sscm_store *St = ctx->St;
    const sscm_view *V = ctx->V;
    const int is_raw = (V->eval_mode == SSCM_EVAL_RAW);
    const int32_t c_lo = ctx->c_lo, c_hi = ctx->c_hi;
    const size_t win_w = (size_t)(c_hi - c_lo);
    const int64_t r0 = blk * ctx->block_rows;
    const int64_t r1 = (r0 + ctx->block_rows < V->n_out_rows) ? (r0 + ctx->block_rows) : V->n_out_rows;
    const int need_vals = (ctx->pass == 1 || ctx->nz_only);

    const size_t row_off = (size_t)blk * win_w;
    const unsigned tr_shift = St->L.tile_height_shift;
    const int64_t B = (int64_t)1 << tr_shift;
    const uint32_t tr_mask = (uint32_t)B - 1u;

    /* Direct column-major grid-row streaming for CSC! */
    if (!V->st_rows && !St->L.has_row_order && !V->has_dup_cols &&
        ((r0 & (B - 1)) == 0) && (r1 == V->n_out_rows || ((r1 & (B - 1)) == 0))) {
        const int64_t ps0 = r0 >> tr_shift;
        const int64_t ps1 = sscm_calc_grid_rows(r1, tr_shift);
        SSCM_DECL_ROW_LUTS_TR(luts);

        for (int64_t ps = ps0; ps < ps1; ps++) {
            int64_t ro_base = ps << tr_shift;
            int64_t b_cnt = (r1 - ro_base < B) ? (r1 - ro_base) : B;
            sscm_rec R;
            const uint8_t *buf = sscm_rec_open_tr(St, ps, V->want_mask, &R);
            if (R.corrupt) { atomic_claim32(&ctx->err, SSCM_ECORRUPT); return; }
            uint64_t mk = R.tile_mask & V->want_mask;
            if (!mk) continue;

            uint64_t lut_ready = 0ULL;
            const int32_t *SSCM_RESTRICT cmap = V->col_of_stored ? V->col_of_stored : St->L.src_of_stored;
            for (; mk; mk &= mk - 1ULL) {
                int s = ctz64(mk);
                uint32_t glo = (uint32_t)St->L.col_cuts[s];
                uint32_t U_phys = sscm_tile_width(St, s) << tr_shift;
                size_t vpos = 0u;
                uint32_t m = sscm_tile(buf, &R, s, U_phys, sc->ids, NULL, sc, &vpos);
                if (R.corrupt) { atomic_claim32(&ctx->err, SSCM_ECORRUPT); return; }
                if (!m) continue;

                uint32_t hits = 0u;
                for (uint32_t j = 0; j < m; j++) {
                    uint32_t pid = sc->ids[j];
                    if ((int64_t)(pid & tr_mask) >= b_cnt) continue;
                    int32_t co = cmap[glo + (pid >> tr_shift)];
                    if (co >= c_lo && co < c_hi) sc->aux[hits++] = j;
                }
                if (!hits) continue;

                sscm_vh H;
                int unpack_all = 0;
                if (need_vals) {
                    if (sscm_vhdr(buf, vpos, R.tile_end[s], m, &H) != R.tile_end[s]) {
                        atomic_claim32(&ctx->err, SSCM_ECORRUPT);
                        return;
                    }
                    if (!H.all_ones && !(hits <= 8u || (uint64_t)hits * 8ULL < (uint64_t)m)) {
                        sscm_values_from_vh(buf, &H, m, sc->vals);
                        unpack_all = 1;
                    }
                }

                for (uint32_t h = 0; h < hits; h++) {
                    uint32_t j = sc->aux[h];
                    uint32_t pid = sc->ids[j];
                    uint32_t lr = pid & tr_mask;
                    int64_t ro = ro_base + (int64_t)lr;
                    int32_t sid = (int32_t)(glo + (pid >> tr_shift));
                    int32_t co = cmap[sid];
                    uint32_t rx = !need_vals ? 1u
                                  : (H.all_ones ? 1u
                                     : (unpack_all ? sc->vals[j] : sscm_value_at_vh(buf, &H, m, j)));
                    sscm_row_lut *lp = SSCM_LUT_AT(luts, lr);
                    if (need_vals && V->eval_mode == SSCM_EVAL_LUT && !((lut_ready >> lr) & 1ULL)) {
                        sscm_lut_init(lp, V, ro);
                        lut_ready |= (1ULL << lr);
                    }
                    sscm_csc_win_emit_entry(ctx, V, lp, is_raw, ro, co, sid, rx, row_off);
                }
            }
            if (sscm_job_stop_often(sc)) return;
        }
        return;
    }

    sscm_row_lut lut = {0};
    sscm_tr_cache cache;
    sscm_tr_cache_init(&cache);

    for (int64_t ro = r0; ro < r1; ro++) {
        int64_t sr = sscm_view_stored_row(St, V, ro);
        int share = sscm_tr_share_next(St, V, ro, r1, sr);
        const int32_t *sids = NULL;
        const uint32_t *vals = NULL;
        uint32_t m = 0u;
        if (sscm_tr_fetch_row(&cache, St, sr, V->want_mask, need_vals, share, sc, &ctx->err, &sids, &vals, &m) != SSCM_OK) break;
        if (!m) continue;
        if (need_vals && V->eval_mode == SSCM_EVAL_LUT) sscm_lut_init(&lut, V, ro);

        for (uint32_t j = 0; j < m; j++) {
            int32_t sid = sids[j], sco;
            uint32_t rx = need_vals ? vals[j] : 1u;
            const int32_t *cos;
            int64_t dc = sscm_tr_sid_cols(St, V, sid, &sco, &cos);
            for (int64_t d = 0; d < dc; d++) {
                int32_t co = cos[d];
                if (co >= c_lo && co < c_hi) {
                    sscm_csc_win_emit_entry(ctx, V, &lut, is_raw, ro, co, sid, rx, row_off);
                }
            }
        }
        if (sscm_job_stop_often(sc)) break;
    }

    sscm_tr_cache_free(&cache);
}

static void sscm_dense_item_tr(void *vctx, int64_t blk, sscm_scratch *sc) {
    sscm_dense_ctx *ctx = (sscm_dense_ctx *)vctx;
    if (atomic_get32(&ctx->err)) return;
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

    const unsigned tr_shift = St->L.tile_height_shift;
    const int64_t B = (int64_t)1 << tr_shift;
    const uint32_t tr_mask = (uint32_t)B - 1u;

    /* Direct grid-row streaming for dense materialization (`X.toarray()` and `X[:, markers].toarray()`)! */
    if (!V->st_rows && !St->L.has_row_order && !V->has_dup_cols &&
        ((r0 & (B - 1)) == 0) && (r1 == N_out || ((r1 & (B - 1)) == 0))) {
        const int64_t ps0 = r0 >> tr_shift;
        const int64_t ps1 = sscm_calc_grid_rows(r1, tr_shift);
        SSCM_DECL_ROW_LUTS_TR(luts);

        for (int64_t ps = ps0; ps < ps1; ps++) {
            int64_t ro_base = ps << tr_shift;
            int64_t b_cnt = (r1 - ro_base < B) ? (r1 - ro_base) : B;
            sscm_rec R;
            const uint8_t *buf = sscm_rec_open_tr(St, ps, V->want_mask, &R);
            if (R.corrupt) { atomic_claim32(&ctx->err, SSCM_ECORRUPT); return; }
            uint64_t mk = R.tile_mask & V->want_mask;
            if (!mk) continue;

            uint64_t lut_ready = 0ULL;
            uint16_t tr_codes[64];
            if (V->w1_dict) {
                sscm_svec_get_block64((const sscm_svec *)V->op_vec_codes[0], ro_base, (int)b_cnt, tr_codes);
            }
            for (; mk; mk &= mk - 1ULL) {
                int s = ctz64(mk);
                uint32_t glo = (uint32_t)St->L.col_cuts[s];
                uint32_t U_phys = sscm_tile_width(St, s) << tr_shift;
                size_t vpos = 0u;
                uint32_t m = sscm_tile(buf, &R, s, U_phys, sc->ids, NULL, sc, &vpos);
                if (R.corrupt) { atomic_claim32(&ctx->err, SSCM_ECORRUPT); return; }
                if (!m) continue;

                uint32_t hits = 0u;
                if (V->col_of_stored) {
                    const int32_t *SSCM_RESTRICT cos = V->col_of_stored;
                    for (uint32_t j = 0; j < m; j++) {
                        uint32_t pid = sc->ids[j];
                        if ((int64_t)(pid & tr_mask) >= b_cnt) continue;
                        if (cos[glo + (pid >> tr_shift)] >= 0) sc->aux[hits++] = j;
                    }
                    if (!hits) continue;
                } else {
                    hits = m;
                }

                sscm_vh H;
                if (sscm_vhdr(buf, vpos, R.tile_end[s], m, &H) != R.tile_end[s]) {
                    atomic_claim32(&ctx->err, SSCM_ECORRUPT);
                    return;
                }
                int unpack_all = 0;
                if (!H.all_ones && (!V->col_of_stored || !(hits <= 8u || (uint64_t)hits * 8ULL < (uint64_t)m))) {
                    sscm_values_from_vh(buf, &H, m, sc->vals);
                    unpack_all = 1;
                }

                uint32_t n_iter = V->col_of_stored ? hits : m;
#if !defined(__CPROVER__) || !defined(SSCM_VERIFY_DIRECT_VAL_EVAL)
                if (!is_raw && row_uniform_one && !ctx->col_major && out_kind == SSCM_OK_F32 && !V->col_of_stored) {
                    float *SSCM_RESTRICT out_base = (float *)ctx->out + ro_base * G_out;
                    const int32_t *SSCM_RESTRICT sos = St->L.src_of_stored + glo;
                    if (H.all_ones) {
                        for (uint32_t j = 0; j < m; j++) {
                            uint32_t pid = sc->ids[j];
                            uint32_t lr = pid & tr_mask;
                            if ((int64_t)lr >= b_cnt) continue;
                            out_base[(int64_t)lr * G_out + sos[pid >> tr_shift]] =
                                (float)sscm_eval_tr_lut(luts, &lut_ready, tr_codes, V, ro_base, lr, 1u);
                        }
                    } else {
                        uint64_t need_lr[64] = {0};
                        uint64_t touch_mask = 0ULL;
                        for (uint32_t j = 0; j < m; j++) {
                            uint32_t lr = sc->ids[j] & tr_mask;
                            if ((int64_t)lr >= b_cnt) continue;
                            uint32_t rx = sc->vals[j];
                            touch_mask |= (1ULL << lr);
                            if (rx < 64u) need_lr[lr] |= (1ULL << rx);
                        }
                        for (uint64_t tm = touch_mask; tm; tm &= tm - 1ULL) {
                            unsigned lr = (unsigned)ctz64(tm);
                            sscm_row_lut *lp = SSCM_LUT_AT(luts, lr);
                            if (!((lut_ready >> lr) & 1ULL)) {
                                sscm_lut_init(lp, V, ro_base + (int64_t)lr);
                                lut_ready |= (1ULL << lr);
                            }
                            uint64_t miss = need_lr[lr] & ~lp->valid_mask;
                            if (miss) sscm_lut_fill_mask(lp, V, miss);
                        }
                        for (uint32_t j = 0; j < m; j++) {
                            uint32_t pid = sc->ids[j];
                            uint32_t lr = pid & tr_mask;
                            if ((int64_t)lr >= b_cnt) continue;
                            uint32_t rx = sc->vals[j];
                            sscm_row_lut *lp = SSCM_LUT_AT(luts, lr);
                            float vf = SSCM_LIKELY(rx < 64u) ? (float)lp->lut[rx] : sscm_lut_eval_row_f32(lp, V, rx);
                            out_base[(int64_t)lr * G_out + sos[pid >> tr_shift]] = vf;
                        }
                    }
                } else
#endif
                if (is_raw || row_uniform_one) {
                    const int32_t *SSCM_RESTRICT cmap = V->col_of_stored ? V->col_of_stored : St->L.src_of_stored;
                    for (uint32_t idx = 0; idx < n_iter; idx++) {
                        uint32_t j = V->col_of_stored ? sc->aux[idx] : idx;
                        uint32_t pid = sc->ids[j];
                        uint32_t lr = pid & tr_mask;
                        if (!V->col_of_stored && (int64_t)lr >= b_cnt) continue;
                        int64_t ro = ro_base + (int64_t)lr;
                        int32_t co = cmap[glo + (pid >> tr_shift)];
                        uint32_t rx = H.all_ones ? 1u : (unpack_all ? sc->vals[j] : sscm_value_at_vh(buf, &H, m, j));
                        int64_t dst = ctx->col_major ? ((int64_t)co * N_out + ro) : (ro * G_out + (int64_t)co);
                        if (is_raw) sscm_write_u32(ctx->out, out_kind, dst, rx);
                        else sscm_write_val(ctx->out, out_kind, dst, sscm_eval_tr_lut(luts, &lut_ready, tr_codes, V, ro_base, lr, rx));
                    }
                } else {
                    const int32_t *SSCM_RESTRICT cmap = V->col_of_stored ? V->col_of_stored : St->L.src_of_stored;
                    uint8_t c_lr[64];
                    int32_t c_sid[64];
                    uint32_t c_val[64];
                    int64_t c_dst[64];
                    double c_wv[64];
                    unsigned nc = 0u;
                    for (uint32_t idx = 0; idx <= n_iter; idx++) {
                        if (idx < n_iter) {
                            uint32_t j = V->col_of_stored ? sc->aux[idx] : idx;
                            uint32_t pid = sc->ids[j];
                            uint32_t lr = pid & tr_mask;
                            if (!V->col_of_stored && (int64_t)lr >= b_cnt) continue;
                            int64_t ro = ro_base + (int64_t)lr;
                            int32_t sid = (int32_t)(glo + (pid >> tr_shift));
                            int32_t co = cmap[sid];
                            c_lr[nc] = (uint8_t)lr;
                            c_sid[nc] = sid;
                            c_dst[nc] = ctx->col_major ? ((int64_t)co * N_out + ro) : (ro * G_out + (int64_t)co);
                            if (!H.all_ones) c_val[nc] = unpack_all ? sc->vals[j] : sscm_value_at_vh(buf, &H, m, j);
                            if (++nc < 64u) continue;
                        } else if (nc == 0u) {
                            break;
                        }
                        sscm_eval_tile_inline_chunk_f64(V, ro_base, c_lr, c_sid, H.all_ones ? NULL : c_val, nc, 1, c_wv);
                        for (unsigned u = 0u; u < nc; u++) sscm_write_val(ctx->out, out_kind, c_dst[u], c_wv[u]);
                        nc = 0u;
                    }
                }
            }
            if (sscm_job_stop_often(sc)) return;
        }
        return;
    }

    sscm_tr_cache cache;
    sscm_tr_cache_init(&cache);
    sscm_row_lut lut = {0};

    for (int64_t ro = r0; ro < r1; ro++) {
        int64_t sr = sscm_view_stored_row(St, V, ro);
        int share = sscm_tr_share_next(St, V, ro, r1, sr);
        const int32_t *sids = NULL;
        const uint32_t *vals = NULL;
        uint32_t m = 0u;
        if (sscm_tr_fetch_row(&cache, St, sr, V->want_mask, 1, share, sc, &ctx->err, &sids, &vals, &m) != SSCM_OK) break;
        if (!m) { if (sscm_job_stop_often(sc)) break; continue; }
        if (V->eval_mode == SSCM_EVAL_LUT) sscm_lut_init(&lut, V, ro);

        if (row_uniform_one && !ctx->col_major && out_kind == SSCM_OK_F32 && !V->has_dup_cols) {
            sscm_tr_dense_row_uniform_f32(St, V, &lut, is_raw, sids, vals, m, (float *)ctx->out + ro * G_out);
        } else if (row_uniform_one && !ctx->col_major && out_kind == SSCM_OK_F64 && !V->has_dup_cols) {
            sscm_tr_dense_row_uniform_f64(St, V, &lut, is_raw, sids, vals, m, (double *)ctx->out + ro * G_out);
        } else {
            for (uint32_t j = 0; j < m; j++) {
                int32_t sid = sids[j], sco;
                uint32_t rx = vals[j];
                const int32_t *cos;
                int64_t dc = sscm_tr_sid_cols(St, V, sid, &sco, &cos);
                for (int64_t d = 0; d < dc; d++) {
                    int32_t co = cos[d];
                    int64_t dst = ctx->col_major ? ((int64_t)co * N_out + ro) : (ro * G_out + (int64_t)co);
                    if (is_raw) sscm_write_u32(ctx->out, out_kind, dst, rx);
                    else sscm_write_val(ctx->out, out_kind, dst, sscm_eval_entry(V, &lut, ro, co, sid, rx));
                }
            }
        }
        if (sscm_job_stop_often(sc)) break;
    }

    sscm_tr_cache_free(&cache);
}

#endif /* SSCM_OPS_ROW_TILES_H */
#endif /* SSCM_TR_SCALAR */
