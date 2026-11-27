/* ops_row_tiles.h: Power-of-2 Tile Row (`L.tile_row_shift in 1..6`, `B = 1 << tr_shift`) compute,
   reduction, SpMM, conversion, and Wilcoxon worker kernels for ultra-sparse count matrices.
   Included at the end of `ops_impl.h` so zero instructions or branches are added inside any `B == 1` loop. */
#ifndef SSCM_OPS_ROW_TILES_H
#define SSCM_OPS_ROW_TILES_H

/* ---------------------------------------------------------------- 0. Lazy Per-Row Metadata Extractor */

typedef struct {
    const sscm_store *St;
    uint32_t *out_cnnz; /* [N] or NULL */
    uint64_t *out_ctot; /* [N] or NULL */
    int64_t block_phys;
} sscm_fill_stats_tr_ctx;

static void sscm_fill_stats_tr_item(void *vctx, int64_t blk, sscm_scratch *sc) {
    sscm_fill_stats_tr_ctx *ctx = (sscm_fill_stats_tr_ctx *)vctx;
    const sscm_store *St = ctx->St;
    const unsigned tr_shift = St->L.tile_row_shift;
    const int64_t B = (int64_t)1 << tr_shift;
    const uint32_t tr_mask = (uint32_t)B - 1u;
    const int64_t ps0 = blk * ctx->block_phys;
    const int64_t ps1 = (ps0 + ctx->block_phys < St->n_tile_rows) ? (ps0 + ctx->block_phys) : St->n_tile_rows;

    for (int64_t ps = ps0; ps < ps1; ps++) {
        if (sscm_cell_nnz_at(St, ps) == 0u) continue;
        sscm_rec R;
        const uint8_t *buf = sscm_rec_open_tr(St, ps, ~0ULL, &R);
        uint32_t l_nnz[64] = {0};
        uint64_t l_tot[64] = {0};

        for (uint64_t mk = R.tile_mask; mk; mk &= mk - 1ULL) {
            int s = ctz64(mk);
            uint32_t U_phys = sscm_tile_cols(St, s) << tr_shift;
            if (ctx->out_ctot) {
                uint32_t m = sscm_tile(buf, &R, s, U_phys, sc->ids, sc->vals, sc, NULL);
                for (uint32_t j = 0; j < m; j++) {
                    uint32_t lr = sc->ids[j] & tr_mask;
                    l_nnz[lr]++;
                    l_tot[lr] += sc->vals[j];
                }
            } else {
                uint32_t m = sscm_tile(buf, &R, s, U_phys, sc->ids, NULL, sc, NULL);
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

static int sscm_fill_row_stats_tr(
    const sscm_store *St, int nthreads, uint32_t *out_cnnz, uint64_t *out_ctot
) {
    const int64_t N = St->n_rows;
    if (out_cnnz && N > 0) memset(out_cnnz, 0, sizeof(uint32_t) * (size_t)N);
    if (out_ctot && N > 0) memset(out_ctot, 0, sizeof(uint64_t) * (size_t)N);
    if (N == 0 || St->total_nnz == 0ULL || (!out_cnnz && !out_ctot)) return SSCM_OK;

    int nt = nthreads < 1 ? 1 : (nthreads > SSCM_MAXT ? SSCM_MAXT : nthreads);
    int64_t block_phys = 512;
    if (St->n_tile_rows / block_phys < (int64_t)nt * 2) {
        block_phys = St->n_tile_rows / ((int64_t)nt * 4);
        if (block_phys < 16) block_phys = 16;
    }
    int64_t n_blocks = (St->n_tile_rows + block_phys - 1) / block_phys;
    sscm_fill_stats_tr_ctx ctx = {St, out_cnnz, out_ctot, block_phys};
    sscm_scratch_spec spec = {sscm_tile_buf_len(St), 0u};
    return sscm_parallel_for(n_blocks, nt, sscm_fill_stats_tr_item, &ctx, &spec);
}

/* ---------------------------------------------------------------- 1. Raw QC Scanner (`sscm_scan_raw`) */

static void sscm_scan_raw_item_tr(void *vctx, int64_t blk, sscm_scratch *sc) {
    sscm_scan_raw_ctx *ctx = (sscm_scan_raw_ctx *)vctx;
    const sscm_store *St = ctx->St;
    const unsigned tr_shift = St->L.tile_row_shift;
    const int64_t B = (int64_t)1 << tr_shift;
    const uint32_t tr_mask = (uint32_t)B - 1u;
    const int32_t G = St->L.G;
    const int64_t ps0 = blk * ctx->block_rows;
    const int64_t ps1 = (ps0 + ctx->block_rows < St->n_tile_rows) ? (ps0 + ctx->block_rows) : St->n_tile_rows;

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
        for (uint64_t mk = R.tile_mask; mk; mk &= mk - 1ULL) {
            int s = ctz64(mk);
            uint32_t glo = (uint32_t)St->L.tile_col_cuts[s];
            uint32_t U_phys = sscm_tile_cols(St, s) << tr_shift;
            uint32_t m = sscm_tile(buf, &R, s, U_phys, sc->ids, sc->vals, sc, NULL);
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
                int64_t sr = sr_base + lr;
                int64_t log_r = sscm_row_of_stored_at(St, sr);
                ctx->out_row_mask_sum[log_r] = msum[lr];
            }
        }
        if (sscm_job_stop_often(sc)) return;
    }

    if (!ctx->use_slot && sc->extra) {
        mutex_lock(&ctx->merge_mu);
        if (gnnz) for (int32_t g = 0; g < G; g++) ctx->out_gnnz_st[g] += gnnz[g];
        if (gsum) for (int32_t g = 0; g < G; g++) ctx->out_gsum_st[g] += gsum[g];
        if (gsumsq) for (int32_t g = 0; g < G; g++) ctx->out_gsumsq_st[g] += gsumsq[g];
        mutex_unlock(&ctx->merge_mu);
    }
}

/* ---------------------------------------------------------------- 2. General & Exact Reductions */

static void sscm_reduce_item_tr(void *vctx, int64_t blk, sscm_scratch *sc) {
    sscm_reduce_ctx *ctx = (sscm_reduce_ctx *)vctx;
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
            if (ctx->col_min) {
                cmin = (double *)p;
                for (int64_t c = 0; c < G_out; c++) cmin[c] = INFINITY;
                p += b8;
            }
            if (ctx->col_max) {
                cmax = (double *)p;
                for (int64_t c = 0; c < G_out; c++) cmax[c] = -INFINITY;
            }
        }
    }

    const int want_row = (ctx->row_sum || ctx->row_sumsq || ctx->row_nnz || ctx->row_min || ctx->row_max);
    const int row_uniform_one = (V->eval_mode != SSCM_EVAL_INLINE && !V->c_post);
    const int is_raw = (V->eval_mode == SSCM_EVAL_RAW);
    const int need_vals = (ctx->nz_only || ctx->row_sum || ctx->row_sumsq || ctx->row_min || ctx->row_max ||
                           ctx->col_sum || ctx->col_sumsq || ctx->col_min || ctx->col_max);
    const unsigned tr_shift = St->L.tile_row_shift;
    const int64_t B = (int64_t)1 << tr_shift;
    const uint32_t tr_mask = (uint32_t)B - 1u;

    /* Fast direct Tile-Row streaming path when rows are sequential in physical order and no min/max/dups! */
    if (!V->st_rows && !St->L.has_row_order && !V->has_dup_cols &&
        !ctx->row_min && !ctx->row_max && !ctx->col_min && !ctx->col_max &&
        ((r0 & (B - 1)) == 0) && (r1 == V->n_out_rows || ((r1 & (B - 1)) == 0))) {
        const int64_t ps0 = r0 >> tr_shift;
        const int64_t ps1 = sscm_calc_n_tile_rows(r1, tr_shift);
        sscm_row_lut luts[64];

        for (int64_t ps = ps0; ps < ps1; ps++) {
            int64_t ro_base = ps << tr_shift;
            int64_t b_cnt = (r1 - ro_base < B) ? (r1 - ro_base) : B;
            double rsum_tr[64] = {0};
            double rsumsq_tr[64] = {0};
            int64_t rnnz_tr[64] = {0};
            uint64_t lut_ready = 0ULL;

            sscm_rec R;
            const uint8_t *buf = sscm_rec_open_tr(St, ps, V->want_mask, &R);
            uint64_t mk = R.tile_mask & V->want_mask;
            uint16_t tr_codes[64];
            if (mk && need_vals && V->w1_dict) {
                sscm_svec_get_block64((const sscm_svec *)V->op_vec_codes[0], ro_base, (int)b_cnt, tr_codes);
            }
            for (; mk; mk &= mk - 1ULL) {
                int s = ctz64(mk);
                uint32_t glo = (uint32_t)St->L.tile_col_cuts[s];
                uint32_t U_phys = sscm_tile_cols(St, s) << tr_shift;
                size_t vpos = 0u;
                uint32_t m = sscm_tile(buf, &R, s, U_phys, sc->ids, NULL, sc, &vpos);
                if (!m) continue;

                if (!need_vals) {
                    if (!V->col_of_stored) {
                        for (uint32_t j = 0; j < m; j++) {
                            uint32_t pid = sc->ids[j];
                            uint32_t lr = pid & tr_mask;
                            if ((int64_t)lr >= b_cnt) continue;
                            rnnz_tr[lr]++;
                            if (cnnz) cnnz[glo + (pid >> tr_shift)]++;
                        }
                    } else {
                        const int32_t *SSCM_RESTRICT cos = V->col_of_stored;
                        for (uint32_t j = 0; j < m; j++) {
                            uint32_t pid = sc->ids[j];
                            uint32_t lr = pid & tr_mask;
                            if ((int64_t)lr >= b_cnt) continue;
                            int32_t co = cos[glo + (pid >> tr_shift)];
                            if (co < 0) continue;
                            rnnz_tr[lr]++;
                            if (cnnz) cnnz[co]++;
                        }
                    }
                    continue;
                }

                sscm_vh H;
                sscm_vhdr(buf, vpos, R.tile_end[s], m, &H);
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
                        double v;
                        if (is_raw) {
                            v = (double)rx;
                        } else {
                            v = sscm_eval_tr_lut16(luts, &lut_ready, tr_codes, V, ro_base, lr, rx);
                        }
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
                    int32_t c_co[64];
                    int32_t c_sid[64];
                    uint32_t c_val[64];
                    double c_wv[64];
                    unsigned nc = 0u;
                    for (uint32_t j = 0; j < m; j++) {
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
                        if (++nc == 64u) {
                            sscm_eval_tile_inline_chunk_f64(V, ro_base, c_lr, c_sid, H.all_ones ? NULL : c_val, 64u, 1, c_wv);
                            for (unsigned u = 0u; u < 64u; u++) {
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
                    if (nc > 0u) {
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
        if (ctx->want_col && !ctx->use_slot_col && sc->extra) {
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
        if (sscm_tr_get_row(&cache, St, sr, V->want_mask, need_vals, share, sc, &sids, &vals, &m) != SSCM_OK) break;

        if (V->eval_mode == SSCM_EVAL_LUT16) sscm_lut_init(&lut, V, ro);
        double w1 = is_raw ? 1.0 : lut.w1;

        double rsum = 0.0, rsumsq = 0.0;
        int64_t rnnz = 0, rcnt = 0;
        double rmin = INFINITY, rmax = -INFINITY;

        if (!need_vals) {
            if (!V->col_of_stored) {
                rnnz = (int64_t)m;
                rcnt = (int64_t)m;
                if (cnnz) for (uint32_t j = 0; j < m; j++) cnnz[sids[j]]++;
            } else if (!V->has_dup_cols) {
                for (uint32_t j = 0; j < m; j++) {
                    int32_t co = V->col_of_stored[sids[j]];
                    if (co < 0) continue;
                    rnnz++; rcnt++;
                    if (cnnz) cnnz[co]++;
                }
            } else {
                for (uint32_t j = 0; j < m; j++) {
                    int32_t sid = sids[j];
                    int64_t d0 = V->col_dup_ptr[sid], d1 = V->col_dup_ptr[sid + 1];
                    rnnz += (d1 - d0);
                    rcnt += (d1 - d0);
                    if (cnnz) for (int64_t d = d0; d < d1; d++) cnnz[V->col_dup_out[d]]++;
                }
            }
        } else if (row_uniform_one) {
            double vchunk[64];
            if (!V->col_of_stored) {
                for (uint32_t o = 0; o < m; o += 64u) {
                    unsigned e = (m - o < 64u) ? (m - o) : 64u;
                    if (is_raw) vmath_u32_to_f64(vals + o, vchunk, e);
                    else sscm_eval_lut_chunk_f64(&lut, V, vals + o, vchunk, e);
                    if (!want_row && ctx->want_col) {
                        for (unsigned j = 0; j < e; j++) {
                            sscm_accum_col_entry(vchunk[j], sids[o + j], ctx->nz_only, csum, csumsq, cnnz, ccnt, cmin, cmax);
                        }
                    } else {
                        for (unsigned j = 0; j < e; j++) {
                            int32_t sid = sids[o + j];
                            double v = vchunk[j];
                            rsum += v;
                            if (ctx->row_sumsq) rsumsq += v * v;
                            if (!ctx->nz_only || v != 0.0) rnnz++;
                            rcnt++;
                            if (ctx->row_min && v < rmin) rmin = v;
                            if (ctx->row_max && v > rmax) rmax = v;
                            if (ctx->want_col) sscm_accum_col_entry(v, sid, ctx->nz_only, csum, csumsq, cnnz, ccnt, cmin, cmax);
                        }
                    }
                }
            } else if (!V->has_dup_cols) {
                int32_t sel_co[64];
                uint32_t sel_v[64];
                unsigned ns = 0u;
                for (uint32_t j = 0; j < m; j++) {
                    int32_t co = V->col_of_stored[sids[j]];
                    if (co < 0) continue;
                    sel_co[ns] = co;
                    sel_v[ns] = vals[j];
                    if (++ns == 64u) {
                        if (is_raw) vmath_u32_to_f64(sel_v, vchunk, 64u);
                        else sscm_eval_lut_chunk_f64(&lut, V, sel_v, vchunk, 64u);
                        for (unsigned u = 0; u < 64u; u++) {
                            int32_t c = sel_co[u];
                            double v = vchunk[u];
                            rsum += v;
                            if (ctx->row_sumsq) rsumsq += v * v;
                            if (!ctx->nz_only || v != 0.0) rnnz++;
                            rcnt++;
                            if (ctx->row_min && v < rmin) rmin = v;
                            if (ctx->row_max && v > rmax) rmax = v;
                            if (ctx->want_col) sscm_accum_col_entry(v, c, ctx->nz_only, csum, csumsq, cnnz, ccnt, cmin, cmax);
                        }
                        ns = 0u;
                    }
                }
                if (ns > 0u) {
                    if (is_raw) vmath_u32_to_f64(sel_v, vchunk, ns);
                    else sscm_eval_lut_chunk_f64(&lut, V, sel_v, vchunk, ns);
                    for (unsigned u = 0; u < ns; u++) {
                        int32_t c = sel_co[u];
                        double v = vchunk[u];
                        rsum += v;
                        if (ctx->row_sumsq) rsumsq += v * v;
                        if (!ctx->nz_only || v != 0.0) rnnz++;
                        rcnt++;
                        if (ctx->row_min && v < rmin) rmin = v;
                        if (ctx->row_max && v > rmax) rmax = v;
                        if (ctx->want_col) sscm_accum_col_entry(v, c, ctx->nz_only, csum, csumsq, cnnz, ccnt, cmin, cmax);
                    }
                }
            } else {
                for (uint32_t j = 0; j < m; j++) {
                    int32_t sid = sids[j];
                    uint32_t rx = vals[j];
                    double v = (rx == 1u) ? w1 : (is_raw ? (double)rx : sscm_lut_eval_row(&lut, V, rx));
                    for (int64_t d = V->col_dup_ptr[sid]; d < V->col_dup_ptr[sid + 1]; d++) {
                        int32_t co = V->col_dup_out[d];
                        rsum += v;
                        if (ctx->row_sumsq) rsumsq += v * v;
                        if (!ctx->nz_only || v != 0.0) rnnz++;
                        rcnt++;
                        if (ctx->row_min && v < rmin) rmin = v;
                        if (ctx->row_max && v > rmax) rmax = v;
                        if (ctx->want_col) sscm_accum_col_entry(v, co, ctx->nz_only, csum, csumsq, cnnz, ccnt, cmin, cmax);
                    }
                }
            }
        } else {
            if (!V->col_of_stored) {
                for (uint32_t j = 0; j < m; j++) {
                    int32_t sid = sids[j];
                    double v = sscm_eval_entry(V, &lut, ro, 0, sid, vals[j]);
                    rsum += v;
                    if (ctx->row_sumsq) rsumsq += v * v;
                    if (!ctx->nz_only || v != 0.0) rnnz++;
                    rcnt++;
                    if (ctx->row_min && v < rmin) rmin = v;
                    if (ctx->row_max && v > rmax) rmax = v;
                    if (ctx->want_col) sscm_accum_col_entry(v, sid, ctx->nz_only, csum, csumsq, cnnz, ccnt, cmin, cmax);
                }
            } else if (!V->has_dup_cols) {
                for (uint32_t j = 0; j < m; j++) {
                    int32_t sid = sids[j];
                    int32_t co = V->col_of_stored[sid];
                    if (co < 0) continue;
                    double v = sscm_eval_entry(V, &lut, ro, co, sid, vals[j]);
                    rsum += v;
                    if (ctx->row_sumsq) rsumsq += v * v;
                    if (!ctx->nz_only || v != 0.0) rnnz++;
                    rcnt++;
                    if (ctx->row_min && v < rmin) rmin = v;
                    if (ctx->row_max && v > rmax) rmax = v;
                    if (ctx->want_col) sscm_accum_col_entry(v, co, ctx->nz_only, csum, csumsq, cnnz, ccnt, cmin, cmax);
                }
            } else {
                for (uint32_t j = 0; j < m; j++) {
                    int32_t sid = sids[j];
                    uint32_t raw_x = vals[j];
                    for (int64_t d = V->col_dup_ptr[sid]; d < V->col_dup_ptr[sid + 1]; d++) {
                        int32_t co = V->col_dup_out[d];
                        double v = sscm_eval_entry(V, &lut, ro, co, sid, raw_x);
                        rsum += v;
                        if (ctx->row_sumsq) rsumsq += v * v;
                        if (!ctx->nz_only || v != 0.0) rnnz++;
                        rcnt++;
                        if (ctx->row_min && v < rmin) rmin = v;
                        if (ctx->row_max && v > rmax) rmax = v;
                        if (ctx->want_col) sscm_accum_col_entry(v, co, ctx->nz_only, csum, csumsq, cnnz, ccnt, cmin, cmax);
                    }
                }
            }
        }

        if (rcnt < G_out) {
            if (0.0 < rmin) rmin = 0.0;
            if (0.0 > rmax) rmax = 0.0;
        }
        if (ctx->row_sum) ctx->row_sum[ro] = rsum;
        if (ctx->row_sumsq) ctx->row_sumsq[ro] = rsumsq;
        if (ctx->row_nnz) ctx->row_nnz[ro] = rnnz;
        if (ctx->row_min) ctx->row_min[ro] = rmin;
        if (ctx->row_max) ctx->row_max[ro] = rmax;
        if (sscm_job_stop_often(sc)) break;
    }

    sscm_tr_cache_free(&cache);

    if (ctx->want_col && !ctx->use_slot_col && sc->extra) {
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
        if (sscm_tr_get_row(&cache, St, sr, V->want_mask, need_vals, share, sc, &sids, &vals, &m) != SSCM_OK) break;

        uint64_t rsum = 0ULL;
        int64_t rnnz = 0;
        uint32_t rmin = ~0u, rmax = 0u;

        if (!V->col_of_stored) {
            rnnz = (int64_t)m;
            if (need_vals) {
                for (uint32_t j = 0; j < m; j++) {
                    int32_t sid = sids[j];
                    uint32_t v = vals[j];
                    rsum += v;
                    if (v < rmin) rmin = v;
                    if (v > rmax) rmax = v;
                    if (csum) csum[sid] += v;
                    if (cnnz) cnnz[sid]++;
                    if (cmin && v < cmin[sid]) cmin[sid] = v;
                    if (cmax && v > cmax[sid]) cmax[sid] = v;
                }
            } else if (cnnz) {
                for (uint32_t j = 0; j < m; j++) cnnz[sids[j]]++;
            }
        } else if (!V->has_dup_cols) {
            for (uint32_t j = 0; j < m; j++) {
                int32_t co = V->col_of_stored[sids[j]];
                if (co < 0) continue;
                rnnz++;
                if (need_vals) {
                    uint32_t v = vals[j];
                    rsum += v;
                    if (v < rmin) rmin = v;
                    if (v > rmax) rmax = v;
                    if (csum) csum[co] += v;
                    if (cmin && v < cmin[co]) cmin[co] = v;
                    if (cmax && v > cmax[co]) cmax[co] = v;
                }
                if (cnnz) cnnz[co]++;
            }
        } else {
            for (uint32_t j = 0; j < m; j++) {
                int32_t sid = sids[j];
                uint32_t v = need_vals ? vals[j] : 1u;
                for (int64_t d = V->col_dup_ptr[sid]; d < V->col_dup_ptr[sid + 1]; d++) {
                    int32_t co = V->col_dup_out[d];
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

    if (ctx->want_col && !ctx->use_slot_col && sc->extra) {
        mutex_lock(&ctx->col_mu);
        if (csum) for (int64_t c = 0; c < G_out; c++) ctx->col_sum[c] += csum[c];
        if (cnnz) for (int64_t c = 0; c < G_out; c++) ctx->col_nnz[c] += cnnz[c];
        if (cmin) for (int64_t c = 0; c < G_out; c++) if (cmin[c] < ctx->col_min[c]) ctx->col_min[c] = cmin[c];
        if (cmax) for (int64_t c = 0; c < G_out; c++) if (cmax[c] > ctx->col_max[c]) ctx->col_max[c] = cmax[c];
        mutex_unlock(&ctx->col_mu);
    }
}

/* ---------------------------------------------------------------- 3. Row Top-N Sums */

static void sscm_topn_item_tr(void *vctx, int64_t blk, sscm_scratch *sc) {
    sscm_topn_ctx *ctx = (sscm_topn_ctx *)vctx;
    if (atomic_get32(&ctx->err)) return;
    const sscm_store *St = ctx->St;
    const sscm_view *V = ctx->V;
    const int64_t G_out = V->n_out_cols;
    const int32_t nn = ctx->nn;
    const int64_t r0 = blk * ctx->block_rows;
    const int64_t r1 = (r0 + ctx->block_rows < V->n_out_rows) ? (r0 + ctx->block_rows) : V->n_out_rows;

    uint32_t *big_u32 = NULL;
    size_t big_cap = 0u;
    double *row_vals = NULL;
    size_t rval_cap = 0u;
    sscm_row_lut lut = {0};
    sscm_tr_cache cache;
    sscm_tr_cache_init(&cache);

    for (int64_t ro = r0; ro < r1; ro++) {
        int64_t sr = sscm_view_stored_row(St, V, ro);
        int share = sscm_tr_share_next(St, V, ro, r1, sr);
        const int32_t *sids = NULL;
        const uint32_t *vals = NULL;
        uint32_t m = 0u;
        if (sscm_tr_get_row(&cache, St, sr, V->want_mask, 1, share, sc, &sids, &vals, &m) != SSCM_OK) {
            atomic_claim32(&ctx->err, SSCM_ENOMEM);
            goto done;
        }
        double *out_row = ctx->out + ro * (int64_t)nn;
        if (m == 0u) {
            for (int32_t q = 0; q < nn; q++) out_row[q] = 0.0;
            continue;
        }

        if (V->eval_mode == SSCM_EVAL_RAW) {
            uint32_t hist[64] = {0};
            size_t n_big = 0u;
            for (uint32_t j = 0; j < m; j++) {
                int32_t sid = sids[j];
                int64_t mult = 1;
                if (V->col_of_stored) {
                    if (!V->has_dup_cols) {
                        if (V->col_of_stored[sid] < 0) continue;
                    } else {
                        mult = V->col_dup_ptr[sid + 1] - V->col_dup_ptr[sid];
                        if (mult <= 0) continue;
                    }
                }
                uint32_t v = vals[j];
                if (v < 64u) {
                    hist[v] += (uint32_t)mult;
                } else {
                    if (n_big + (size_t)mult > big_cap) {
                        size_t nc = (n_big + (size_t)mult) * 2u + 64u;
                        uint32_t *nb = (uint32_t *)realloc(big_u32, sizeof(uint32_t) * nc);
                        if (!nb) { atomic_claim32(&ctx->err, SSCM_ENOMEM); goto done; }
                        big_u32 = nb;
                        big_cap = nc;
                    }
                    for (int64_t d = 0; d < mult; d++) big_u32[n_big++] = v;
                }
            }
            if (n_big > 1u) qsort(big_u32, n_big, sizeof(uint32_t), sscm_cmp_u32_desc);
            for (int32_t q = 0; q < nn; q++) {
                int64_t need = ctx->ns[q];
                if (need <= 0) { out_row[q] = 0.0; continue; }
                if (need > G_out) need = G_out;
                uint64_t acc = 0ULL;
                size_t take_b = ((size_t)need < n_big) ? (size_t)need : n_big;
                for (size_t i = 0; i < take_b; i++) acc += big_u32[i];
                need -= (int64_t)take_b;
                for (int b = 63; b >= 1 && need > 0; b--) {
                    uint32_t c = hist[b];
                    if (!c) continue;
                    int64_t take = (need < (int64_t)c) ? need : (int64_t)c;
                    acc += (uint64_t)take * (uint64_t)b;
                    need -= take;
                }
                out_row[q] = (double)acc;
            }
        } else {
            if (V->eval_mode == SSCM_EVAL_LUT16) sscm_lut_init(&lut, V, ro);
            size_t cnt = 0u;
            for (uint32_t j = 0; j < m; j++) {
                int32_t sid = sids[j];
                if (!V->col_of_stored) {
                    int32_t co = St->L.src_of_stored[sid];
                    if (cnt >= rval_cap) {
                        size_t nc = rval_cap * 2u + 256u;
                        double *nb = (double *)realloc(row_vals, sizeof(double) * nc);
                        if (!nb) { atomic_claim32(&ctx->err, SSCM_ENOMEM); goto done; }
                        row_vals = nb; rval_cap = nc;
                    }
                    row_vals[cnt++] = sscm_eval_entry(V, &lut, ro, co, sid, vals[j]);
                } else if (!V->has_dup_cols) {
                    int32_t co = V->col_of_stored[sid];
                    if (co < 0) continue;
                    if (cnt >= rval_cap) {
                        size_t nc = rval_cap * 2u + 256u;
                        double *nb = (double *)realloc(row_vals, sizeof(double) * nc);
                        if (!nb) { atomic_claim32(&ctx->err, SSCM_ENOMEM); goto done; }
                        row_vals = nb; rval_cap = nc;
                    }
                    row_vals[cnt++] = sscm_eval_entry(V, &lut, ro, co, sid, vals[j]);
                } else {
                    int64_t d0 = V->col_dup_ptr[sid], d1 = V->col_dup_ptr[sid + 1];
                    if (cnt + (size_t)(d1 - d0) > rval_cap) {
                        size_t nc = (cnt + (size_t)(d1 - d0)) * 2u + 256u;
                        double *nb = (double *)realloc(row_vals, sizeof(double) * nc);
                        if (!nb) { atomic_claim32(&ctx->err, SSCM_ENOMEM); goto done; }
                        row_vals = nb; rval_cap = nc;
                    }
                    for (int64_t d = d0; d < d1; d++) {
                        int32_t co = V->col_dup_out[d];
                        row_vals[cnt++] = sscm_eval_entry(V, &lut, ro, co, sid, vals[j]);
                    }
                }
            }
            if (cnt > 1u) qsort(row_vals, cnt, sizeof(double), sscm_cmp_f64_desc);
            size_t n_pos = 0u;
            while (n_pos < cnt && row_vals[n_pos] > 0.0) n_pos++;
            int64_t n_implicit_zeros = G_out - (int64_t)cnt;

            for (int32_t q = 0; q < nn; q++) {
                int64_t need = ctx->ns[q];
                if (need <= 0) { out_row[q] = 0.0; continue; }
                if (need > G_out) need = G_out;
                double acc = 0.0;
                size_t take_p = ((size_t)need < n_pos) ? (size_t)need : n_pos;
                for (size_t i = 0; i < take_p; i++) acc += row_vals[i];
                need -= (int64_t)take_p;
                size_t idx = n_pos;
                while (idx < cnt && row_vals[idx] == 0.0 && need > 0) { idx++; need--; }
                if (need <= n_implicit_zeros) {
                    out_row[q] = acc;
                    continue;
                }
                need -= n_implicit_zeros;
                for (; idx < cnt && need > 0; idx++, need--) acc += row_vals[idx];
                out_row[q] = acc;
            }
        }
        if (sscm_job_stop_often(sc)) break;
    }

done:
    sscm_tr_cache_free(&cache);
    free(big_u32);
    free(row_vals);
}

/* ---------------------------------------------------------------- 4. Grouped Aggregations (`Spot -> Cell` / Pseudobulk) */

static void sscm_group_reduce_row_tr(
    const sscm_store *St, const sscm_view *V, int64_t ro, int32_t g, int use_sid,
    const double *clip_hi, int clip_per_group, int nz_only,
    int share_next, sscm_tr_cache *cache, sscm_scratch *sc, sscm_row_lut *lut,
    int64_t *gnnz, double *gsum, double *gsumsq
) {
    const int64_t G_out = V->n_out_cols;
    int64_t sr = sscm_view_stored_row(St, V, ro);
    const int need_vals = (gsum != NULL || gsumsq != NULL || clip_hi != NULL || nz_only);
    const int32_t *sids = NULL;
    const uint32_t *vals = NULL;
    uint32_t m = 0u;
    if (sscm_tr_get_row(cache, St, sr, V->want_mask, need_vals, share_next, sc, &sids, &vals, &m) != SSCM_OK || !m) {
        return;
    }

    if (!need_vals) {
        size_t gb = (size_t)g * (size_t)G_out;
        int64_t *SSCM_RESTRICT gn = gnnz + gb;
        if (!V->col_of_stored) {
            if (use_sid) {
                for (uint32_t j = 0; j < m; j++) gn[sids[j]]++;
            } else {
                const int32_t *sos = St->L.src_of_stored;
                for (uint32_t j = 0; j < m; j++) gn[sos[sids[j]]]++;
            }
        } else if (!V->has_dup_cols) {
            for (uint32_t j = 0; j < m; j++) {
                int32_t co = V->col_of_stored[sids[j]];
                if (co >= 0) gn[co]++;
            }
        } else {
            for (uint32_t j = 0; j < m; j++) {
                int32_t sid = sids[j];
                for (int64_t d = V->col_dup_ptr[sid]; d < V->col_dup_ptr[sid + 1]; d++) gn[V->col_dup_out[d]]++;
            }
        }
        return;
    }

    if (V->eval_mode == SSCM_EVAL_LUT16) sscm_lut_init(lut, V, ro);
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

    if (row_uniform_one) {
        if (!V->col_of_stored) {
            for (uint32_t j = 0; j < m; j++) {
                int32_t co = use_sid ? sids[j] : St->L.src_of_stored[sids[j]];
                uint32_t rx = vals[j];
                double v = (rx == 1u) ? w1 : (is_raw ? (double)rx : sscm_lut_eval_row(lut, V, rx));
                sscm_group_accum_one(v, g, co, G_out, use_sid ? NULL : clip_hi, clip_per_group, nz_only, gnnz, gsum, gsumsq);
            }
        } else if (!V->has_dup_cols) {
            for (uint32_t j = 0; j < m; j++) {
                int32_t co = V->col_of_stored[sids[j]];
                if (co < 0) continue;
                uint32_t rx = vals[j];
                double v = (rx == 1u) ? w1 : (is_raw ? (double)rx : sscm_lut_eval_row(lut, V, rx));
                sscm_group_accum_one(v, g, co, G_out, clip_hi, clip_per_group, nz_only, gnnz, gsum, gsumsq);
            }
        } else {
            for (uint32_t j = 0; j < m; j++) {
                int32_t sid = sids[j];
                uint32_t rx = vals[j];
                double v = (rx == 1u) ? w1 : (is_raw ? (double)rx : sscm_lut_eval_row(lut, V, rx));
                for (int64_t d = V->col_dup_ptr[sid]; d < V->col_dup_ptr[sid + 1]; d++) {
                    int32_t co = V->col_dup_out[d];
                    sscm_group_accum_one(v, g, co, G_out, clip_hi, clip_per_group, nz_only, gnnz, gsum, gsumsq);
                }
            }
        }
        return;
    }

    if (!V->col_of_stored) {
        for (uint32_t j = 0; j < m; j++) {
            int32_t sid = sids[j];
            int32_t co = use_sid ? sid : St->L.src_of_stored[sid];
            double v = sscm_eval_entry(V, lut, ro, use_sid ? 0 : co, sid, vals[j]);
            sscm_group_accum_one(v, g, co, G_out, use_sid ? NULL : clip_hi, clip_per_group, nz_only, gnnz, gsum, gsumsq);
        }
    } else if (!V->has_dup_cols) {
        for (uint32_t j = 0; j < m; j++) {
            int32_t sid = sids[j];
            int32_t co = V->col_of_stored[sid];
            if (co < 0) continue;
            double v = sscm_eval_entry(V, lut, ro, co, sid, vals[j]);
            sscm_group_accum_one(v, g, co, G_out, clip_hi, clip_per_group, nz_only, gnnz, gsum, gsumsq);
        }
    } else {
        for (uint32_t j = 0; j < m; j++) {
            int32_t sid = sids[j];
            uint32_t rx = vals[j];
            for (int64_t d = V->col_dup_ptr[sid]; d < V->col_dup_ptr[sid + 1]; d++) {
                int32_t co = V->col_dup_out[d];
                double v = sscm_eval_entry(V, lut, ro, co, sid, rx);
                sscm_group_accum_one(v, g, co, G_out, clip_hi, clip_per_group, nz_only, gnnz, gsum, gsumsq);
            }
        }
    }
}

static void sscm_group_reduce_item_tr(void *vctx, int64_t item, sscm_scratch *sc) {
    sscm_group_reduce_ctx *ctx = (sscm_group_reduce_ctx *)vctx;
    const sscm_store *St = ctx->St;
    const sscm_view *V = ctx->V;
    const unsigned tr_shift = St->L.tile_row_shift;
    const int64_t G_out = V->n_out_cols;
    const int can_sid = (!V->col_of_stored && !ctx->clip_hi);
    sscm_row_lut lut = {0};
    sscm_tr_cache cache;
    sscm_tr_cache_init(&cache);

    if (ctx->by_group == 2) {
        /* Disjoint group-window Tile-Row streaming: zero extra heap RAM, zero 64-way bucket sort,
           and at most ~1..2 sequential scans of compressed Tile Rows per worker thread! */
        const int64_t B = (int64_t)1 << tr_shift;
        const uint32_t tr_mask = (uint32_t)B - 1u;
        const int32_t g0 = (int32_t)(item * (int64_t)ctx->g_batch);
        const int32_t g1 = (g0 + ctx->g_batch < ctx->n_groups) ? (g0 + ctx->g_batch) : ctx->n_groups;
        if (g0 >= g1) { sscm_tr_cache_free(&cache); return; }
        const int use_sid = (can_sid && sc->extra != NULL);
        const int is_raw = (V->eval_mode == SSCM_EVAL_RAW);
        sscm_row_lut luts[64];

        for (int64_t ps = 0; ps < St->n_tile_rows; ps++) {
            int64_t ro_base = ps << tr_shift;
            int64_t b_cnt = (V->n_out_rows - ro_base < B) ? (V->n_out_rows - ro_base) : B;
            uint64_t active_sub = 0ULL;
            int32_t sub_g[64];
            for (int64_t lr = 0; lr < b_cnt; lr++) {
                int32_t g = ctx->codes[ro_base + lr];
                if (g >= g0 && g < g1) {
                    active_sub |= (1ULL << lr);
                    sub_g[lr] = g;
                }
            }
            if (!active_sub) continue;

            sscm_rec R;
            const uint8_t *buf = sscm_rec_open_tr(St, ps, V->want_mask, &R);
            uint64_t mk = R.tile_mask & V->want_mask;
            if (!mk) continue;

            uint64_t lut_ready = 0ULL;
            for (; mk; mk &= mk - 1ULL) {
                int s = ctz64(mk);
                uint32_t glo = (uint32_t)St->L.tile_col_cuts[s];
                uint32_t U_phys = sscm_tile_cols(St, s) << tr_shift;
                size_t vpos = 0u;
                uint32_t m = sscm_tile(buf, &R, s, U_phys, sc->ids, NULL, sc, &vpos);
                if (!m) continue;

                uint32_t hits = 0u;
                if (!V->col_of_stored) {
                    for (uint32_t j = 0; j < m; j++) {
                        if ((active_sub >> (sc->ids[j] & tr_mask)) & 1ULL) sc->aux[hits++] = j;
                    }
                } else if (!V->has_dup_cols) {
                    const int32_t *SSCM_RESTRICT cos = V->col_of_stored;
                    for (uint32_t j = 0; j < m; j++) {
                        uint32_t pid = sc->ids[j];
                        if (((active_sub >> (pid & tr_mask)) & 1ULL) && cos[glo + (pid >> tr_shift)] >= 0) {
                            sc->aux[hits++] = j;
                        }
                    }
                } else {
                    for (uint32_t j = 0; j < m; j++) {
                        if ((active_sub >> (sc->ids[j] & tr_mask)) & 1ULL) sc->aux[hits++] = j;
                    }
                }
                if (!hits) continue;

                sscm_vh H;
                sscm_vhdr(buf, vpos, R.tile_end[s], m, &H);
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

                    if (V->eval_mode == SSCM_EVAL_LUT16 && !((lut_ready >> lr) & 1ULL)) {
                        sscm_lut_init(&luts[lr], V, ro);
                        lut_ready |= (1ULL << lr);
                    }

                    if (!V->col_of_stored) {
                        int32_t co = use_sid ? sid : St->L.src_of_stored[sid];
                        double v;
                        if (is_raw) v = (double)rx;
                        else if (V->eval_mode == SSCM_EVAL_LUT16 && !V->c_post) {
                            v = (rx == 1u) ? luts[lr].w1 : sscm_lut_eval_row(&luts[lr], V, rx);
                        } else {
                            v = sscm_eval_entry(V, &luts[lr], ro, use_sid ? St->L.src_of_stored[sid] : co, sid, rx);
                        }
                        sscm_group_accum_one(v, g, co, G_out, use_sid ? NULL : ctx->clip_hi,
                                             ctx->clip_per_group, ctx->nz_only,
                                             ctx->out_nnz, ctx->out_sum, ctx->out_sumsq);
                    } else if (!V->has_dup_cols) {
                        int32_t co = V->col_of_stored[sid];
                        if (co < 0) continue;
                        double v = is_raw ? (double)rx : sscm_eval_entry(V, &luts[lr], ro, co, sid, rx);
                        sscm_group_accum_one(v, g, co, G_out, ctx->clip_hi, ctx->clip_per_group, ctx->nz_only,
                                             ctx->out_nnz, ctx->out_sum, ctx->out_sumsq);
                    } else {
                        for (int64_t d = V->col_dup_ptr[sid]; d < V->col_dup_ptr[sid + 1]; d++) {
                            int32_t co = V->col_dup_out[d];
                            double v = is_raw ? (double)rx : sscm_eval_entry(V, &luts[lr], ro, co, sid, rx);
                            sscm_group_accum_one(v, g, co, G_out, ctx->clip_hi, ctx->clip_per_group, ctx->nz_only,
                                                 ctx->out_nnz, ctx->out_sum, ctx->out_sumsq);
                        }
                    }
                }
            }
            if (sscm_job_stop_often(sc)) { sscm_tr_cache_free(&cache); return; }
        }
        if (use_sid) {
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
                sscm_group_reduce_row_tr(St, V, ro, 0, 1, NULL, 0, ctx->nz_only, share, &cache, sc, &lut,
                                         lnnz, lsum, lsumsq);
                if (sscm_job_stop_often(sc)) { sscm_tr_cache_free(&cache); return; }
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
                                     share, &cache, sc, &lut, ctx->out_nnz, ctx->out_sum, ctx->out_sumsq);
            if (sscm_job_stop_often(sc)) break;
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
        const int64_t ps1 = sscm_calc_n_tile_rows(r1, tr_shift);
        const int is_raw = (V->eval_mode == SSCM_EVAL_RAW);
        sscm_row_lut luts[64];

        for (int64_t ps = ps0; ps < ps1; ps++) {
            int64_t ro_base = ps << tr_shift;
            int64_t b_cnt = (r1 - ro_base < B_gr) ? (r1 - ro_base) : B_gr;
            uint64_t active_sub = 0ULL;
            int32_t sub_g[64];
            for (int64_t lr = 0; lr < b_cnt; lr++) {
                int32_t g = ctx->codes[ro_base + lr];
                if (g >= 0 && g < ctx->n_groups) {
                    active_sub |= (1ULL << lr);
                    sub_g[lr] = g;
                }
            }
            if (!active_sub) continue;

            sscm_rec R;
            const uint8_t *buf = sscm_rec_open_tr(St, ps, V->want_mask, &R);
            uint64_t mk = R.tile_mask & V->want_mask;
            if (!mk) continue;

            uint64_t lut_ready = 0ULL;
            uint16_t tr_codes[64];
            if (V->w1_dict) {
                sscm_svec_get_block64((const sscm_svec *)V->op_vec_codes[0], ro_base, (int)b_cnt, tr_codes);
            }
            for (; mk; mk &= mk - 1ULL) {
                int s = ctz64(mk);
                uint32_t glo = (uint32_t)St->L.tile_col_cuts[s];
                uint32_t U_phys = sscm_tile_cols(St, s) << tr_shift;
                size_t vpos = 0u;
                uint32_t m = sscm_tile(buf, &R, s, U_phys, sc->ids, NULL, sc, &vpos);
                if (!m) continue;
                sscm_vh H;
                sscm_vhdr(buf, vpos, R.tile_end[s], m, &H);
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
                    else if (V->eval_mode == SSCM_EVAL_LUT16) {
                        if (!V->c_post) {
                            v = sscm_eval_tr_lut16(luts, &lut_ready, tr_codes, V, ro_base, lr, rx);
                        } else {
                            if (!((lut_ready >> lr) & 1ULL)) {
                                sscm_lut_init(&luts[lr], V, ro);
                                lut_ready |= (1ULL << lr);
                            }
                            v = sscm_eval_entry(V, &luts[lr], ro, V->col_of_stored ? co : St->L.src_of_stored[sid], sid, rx);
                        }
                    } else {
                        v = sscm_eval_entry(V, &luts[0], ro, V->col_of_stored ? co : St->L.src_of_stored[sid], sid, rx);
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
                                     share, &cache, sc, &lut, gnnz, gsum, gsumsq);
            if (sscm_job_stop_often(sc)) { sscm_tr_cache_free(&cache); return; }
        }
        sscm_tr_cache_free(&cache);
    }

    if (!ctx->use_slot && sc->extra) {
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

/* ---------------------------------------------------------------- 5. SpMM, Sparse-RHS SpMM, RMatmul, Shifted F32 */

static void sscm_matmul_item_tr(void *vctx, int64_t blk, sscm_scratch *sc) {
    sscm_matmul_ctx *ctx = (sscm_matmul_ctx *)vctx;
    const sscm_store *St = ctx->St;
    const sscm_view *V = ctx->V;
    const unsigned tr_shift = St->L.tile_row_shift;
    const int64_t B = (int64_t)1 << tr_shift;
    const uint32_t tr_mask = (uint32_t)B - 1u;
    const int K = ctx->ncols;
    const int64_t r0 = blk * ctx->block_rows;
    const int64_t r1 = (r0 + ctx->block_rows < V->n_out_rows) ? (r0 + ctx->block_rows) : V->n_out_rows;
    const int is_raw = (V->eval_mode == SSCM_EVAL_RAW);

    /* Fast direct L1 Tile Row streaming path when rows are sequential in physical order! */
    if (ctx->fast_gt1 && !V->st_rows && !St->L.has_row_order &&
        ((r0 & (B - 1)) == 0) && (r1 == St->n_rows || ((r1 & (B - 1)) == 0))) {
        const int64_t ps0 = r0 >> tr_shift;
        const int64_t ps1 = sscm_calc_n_tile_rows(r1, tr_shift);
        const int is_inline = (V->eval_mode == SSCM_EVAL_INLINE);
        sscm_row_lut luts[64];

        for (int64_t ps = ps0; ps < ps1; ps++) {
            int64_t ro_base = ps << tr_shift;
            int64_t b_cnt = (r1 - ro_base < B) ? (r1 - ro_base) : B;
            for (int64_t lr = 0; lr < b_cnt; lr++) {
                int64_t ro = ro_base + lr;
                if (ctx->dtype_tag == SSCM_OK_F32) {
                    memset((float *)ctx->Y + ro * ctx->ldy, 0, sizeof(float) * (size_t)K);
                } else {
                    memset((double *)ctx->Y + ro * ctx->ldy, 0, sizeof(double) * (size_t)K);
                }
            }
            sscm_rec R;
            const uint8_t *buf = sscm_rec_open_tr(St, ps, V->want_mask, &R);
            uint64_t mk = R.tile_mask & V->want_mask;
            if (!mk) continue;

            uint64_t lut_ready = 0ULL;
            uint16_t tr_codes[64];
            if (V->w1_dict) {
                sscm_svec_get_block64((const sscm_svec *)V->op_vec_codes[0], ro_base, (int)b_cnt, tr_codes);
            }

            for (; mk; mk &= mk - 1ULL) {
                int s = ctz64(mk);
                uint32_t glo = (uint32_t)St->L.tile_col_cuts[s];
                uint32_t U_phys = sscm_tile_cols(St, s) << tr_shift;
                size_t vpos = 0u;
                uint32_t m = sscm_tile(buf, &R, s, U_phys, sc->ids, NULL, sc, &vpos);
                if (!m) continue;
                sscm_vh H;
                sscm_vhdr(buf, vpos, R.tile_end[s], m, &H);
                if (!H.all_ones) sscm_values_from_vh(buf, &H, m, sc->vals);

                if (!is_inline) {
                    if (ctx->dtype_tag == SSCM_OK_F32) {
                        const float *SSCM_RESTRICT W_st = (const float *)ctx->W_st;
                        for (uint32_t j = 0; j < m; j++) {
                            uint32_t pid = sc->ids[j];
                            uint32_t lr = pid & tr_mask;
                            if ((int64_t)lr >= b_cnt) continue;
                            int32_t sid = (int32_t)(glo + (pid >> tr_shift));
                            if (V->col_of_stored && V->col_of_stored[sid] < 0) continue;
                            uint32_t rx = H.all_ones ? 1u : sc->vals[j];
                            int64_t ro = ro_base + (int64_t)lr;
                            float vf;
                            if (is_raw) {
                                vf = (float)rx;
                            } else {
                                vf = (float)sscm_eval_tr_lut16(luts, &lut_ready, tr_codes, V, ro_base, lr, rx);
                            }
                            float *SSCM_RESTRICT yr = (float *)ctx->Y + ro * ctx->ldy;
                            const float *SSCM_RESTRICT wr = W_st + (size_t)sid * (size_t)K;
                            SSCM_VEC_LOOP
                            for (int k = 0; k < K; k++) yr[k] += vf * wr[k];
                        }
                    } else {
                        const double *SSCM_RESTRICT W_st = (const double *)ctx->W_st;
                        for (uint32_t j = 0; j < m; j++) {
                            uint32_t pid = sc->ids[j];
                            uint32_t lr = pid & tr_mask;
                            if ((int64_t)lr >= b_cnt) continue;
                            int32_t sid = (int32_t)(glo + (pid >> tr_shift));
                            if (V->col_of_stored && V->col_of_stored[sid] < 0) continue;
                            uint32_t rx = H.all_ones ? 1u : sc->vals[j];
                            int64_t ro = ro_base + (int64_t)lr;
                            double vd;
                            if (is_raw) {
                                vd = (double)rx;
                            } else {
                                vd = sscm_eval_tr_lut16(luts, &lut_ready, tr_codes, V, ro_base, lr, rx);
                            }
                            double *SSCM_RESTRICT yr = (double *)ctx->Y + ro * ctx->ldy;
                            const double *SSCM_RESTRICT wr = W_st + (size_t)sid * (size_t)K;
                            SSCM_VEC_LOOP
                            for (int k = 0; k < K; k++) yr[k] += vd * wr[k];
                        }
                    }
                } else if (ctx->dtype_tag == SSCM_OK_F32) {
                    const float *SSCM_RESTRICT W_st = (const float *)ctx->W_st;
                    uint8_t c_lr[64];
                    int32_t c_sid[64];
                    uint32_t c_val[64];
                    float c_wv[64];
                    unsigned nc = 0u;
                    for (uint32_t j = 0; j < m; j++) {
                        uint32_t pid = sc->ids[j];
                        uint32_t lr = pid & tr_mask;
                        if ((int64_t)lr >= b_cnt) continue;
                        int32_t sid = (int32_t)(glo + (pid >> tr_shift));
                        if (V->col_of_stored && V->col_of_stored[sid] < 0) continue;
                        c_lr[nc] = (uint8_t)lr;
                        c_sid[nc] = sid;
                        if (!H.all_ones) c_val[nc] = sc->vals[j];
                        if (++nc == 64u) {
                            sscm_eval_tile_inline_chunk_f32(V, ro_base, c_lr, c_sid, H.all_ones ? NULL : c_val, 64u, 0, c_wv);
                            for (unsigned u = 0u; u < 64u; u++) {
                                float vf = c_wv[u];
                                float *SSCM_RESTRICT yr = (float *)ctx->Y + (ro_base + (int64_t)c_lr[u]) * ctx->ldy;
                                const float *SSCM_RESTRICT wr = W_st + (size_t)c_sid[u] * (size_t)K;
                                SSCM_VEC_LOOP
                                for (int k = 0; k < K; k++) yr[k] += vf * wr[k];
                            }
                            nc = 0u;
                        }
                    }
                    if (nc > 0u) {
                        sscm_eval_tile_inline_chunk_f32(V, ro_base, c_lr, c_sid, H.all_ones ? NULL : c_val, nc, 0, c_wv);
                        for (unsigned u = 0u; u < nc; u++) {
                            float vf = c_wv[u];
                            float *SSCM_RESTRICT yr = (float *)ctx->Y + (ro_base + (int64_t)c_lr[u]) * ctx->ldy;
                            const float *SSCM_RESTRICT wr = W_st + (size_t)c_sid[u] * (size_t)K;
                            SSCM_VEC_LOOP
                            for (int k = 0; k < K; k++) yr[k] += vf * wr[k];
                        }
                    }
                } else {
                    const double *SSCM_RESTRICT W_st = (const double *)ctx->W_st;
                    uint8_t c_lr[64];
                    int32_t c_sid[64];
                    uint32_t c_val[64];
                    double c_wv[64];
                    unsigned nc = 0u;
                    for (uint32_t j = 0; j < m; j++) {
                        uint32_t pid = sc->ids[j];
                        uint32_t lr = pid & tr_mask;
                        if ((int64_t)lr >= b_cnt) continue;
                        int32_t sid = (int32_t)(glo + (pid >> tr_shift));
                        if (V->col_of_stored && V->col_of_stored[sid] < 0) continue;
                        c_lr[nc] = (uint8_t)lr;
                        c_sid[nc] = sid;
                        if (!H.all_ones) c_val[nc] = sc->vals[j];
                        if (++nc == 64u) {
                            sscm_eval_tile_inline_chunk_f64(V, ro_base, c_lr, c_sid, H.all_ones ? NULL : c_val, 64u, 0, c_wv);
                            for (unsigned u = 0u; u < 64u; u++) {
                                double vd = c_wv[u];
                                double *SSCM_RESTRICT yr = (double *)ctx->Y + (ro_base + (int64_t)c_lr[u]) * ctx->ldy;
                                const double *SSCM_RESTRICT wr = W_st + (size_t)c_sid[u] * (size_t)K;
                                SSCM_VEC_LOOP
                                for (int k = 0; k < K; k++) yr[k] += vd * wr[k];
                            }
                            nc = 0u;
                        }
                    }
                    if (nc > 0u) {
                        sscm_eval_tile_inline_chunk_f64(V, ro_base, c_lr, c_sid, H.all_ones ? NULL : c_val, nc, 0, c_wv);
                        for (unsigned u = 0u; u < nc; u++) {
                            double vd = c_wv[u];
                            double *SSCM_RESTRICT yr = (double *)ctx->Y + (ro_base + (int64_t)c_lr[u]) * ctx->ldy;
                            const double *SSCM_RESTRICT wr = W_st + (size_t)c_sid[u] * (size_t)K;
                            SSCM_VEC_LOOP
                            for (int k = 0; k < K; k++) yr[k] += vd * wr[k];
                        }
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
        if (ctx->dtype_tag == SSCM_OK_F32) memset((float *)ctx->Y + ro * ctx->ldy, 0, sizeof(float) * (size_t)K);
        else if (ctx->dtype_tag == SSCM_OK_I64) memset((int64_t *)ctx->Y + ro * ctx->ldy, 0, sizeof(int64_t) * (size_t)K);
        else memset((double *)ctx->Y + ro * ctx->ldy, 0, sizeof(double) * (size_t)K);

        const int32_t *sids = NULL;
        const uint32_t *vals = NULL;
        uint32_t m = 0u;
        if (sscm_tr_get_row(&cache, St, sr, V->want_mask, 1, share, sc, &sids, &vals, &m) != SSCM_OK || !m) {
            if (sscm_job_stop_often(sc)) break;
            continue;
        }
        if (V->eval_mode == SSCM_EVAL_LUT16) sscm_lut_init(&lut, V, ro);

        if (ctx->fast_gt1) {
            if (ctx->dtype_tag == SSCM_OK_F32) {
                float *SSCM_RESTRICT yr = (float *)ctx->Y + ro * ctx->ldy;
                const float *SSCM_RESTRICT W_st = (const float *)ctx->W_st;
                float wv_f[64];
                if (!V->col_of_stored) {
                    for (uint32_t o = 0; o < m; o += 64u) {
                        unsigned e = (m - o < 64u) ? (m - o) : 64u;
                        sscm_eval_sids_chunk_f32(V, &lut, ro, sids + o, vals + o, e, 0, wv_f);
                        for (unsigned j = 0; j < e; j++) {
                            float vf = wv_f[j];
                            const float *SSCM_RESTRICT wr = W_st + (size_t)sids[o + j] * (size_t)K;
                            for (int k = 0; k < K; k++) yr[k] += vf * wr[k];
                        }
                    }
                } else {
                    int32_t sel_sid[64];
                    uint32_t sel_v[64];
                    unsigned ns = 0u;
                    for (uint32_t j = 0; j < m; j++) {
                        int32_t sid = sids[j];
                        if (V->col_of_stored[sid] < 0) continue;
                        sel_sid[ns] = sid;
                        sel_v[ns] = vals[j];
                        if (++ns == 64u) {
                            sscm_eval_sids_chunk_f32(V, &lut, ro, sel_sid, sel_v, 64u, 0, wv_f);
                            for (unsigned u = 0; u < 64u; u++) {
                                float vf = wv_f[u];
                                const float *SSCM_RESTRICT wr = W_st + (size_t)sel_sid[u] * (size_t)K;
                                for (int k = 0; k < K; k++) yr[k] += vf * wr[k];
                            }
                            ns = 0u;
                        }
                    }
                    if (ns > 0u) {
                        sscm_eval_sids_chunk_f32(V, &lut, ro, sel_sid, sel_v, ns, 0, wv_f);
                        for (unsigned u = 0; u < ns; u++) {
                            float vf = wv_f[u];
                            const float *SSCM_RESTRICT wr = W_st + (size_t)sel_sid[u] * (size_t)K;
                            for (int k = 0; k < K; k++) yr[k] += vf * wr[k];
                        }
                    }
                }
            } else {
                double *SSCM_RESTRICT yr = (double *)ctx->Y + ro * ctx->ldy;
                const double *SSCM_RESTRICT W_st = (const double *)ctx->W_st;
                double wv_d[64];
                if (!V->col_of_stored) {
                    for (uint32_t o = 0; o < m; o += 64u) {
                        unsigned e = (m - o < 64u) ? (m - o) : 64u;
                        sscm_eval_sids_chunk_f64(V, &lut, ro, sids + o, vals + o, e, 0, wv_d);
                        for (unsigned j = 0; j < e; j++) {
                            double vd = wv_d[j];
                            const double *SSCM_RESTRICT wr = W_st + (size_t)sids[o + j] * (size_t)K;
                            for (int k = 0; k < K; k++) yr[k] += vd * wr[k];
                        }
                    }
                } else {
                    int32_t sel_sid[64];
                    uint32_t sel_v[64];
                    unsigned ns = 0u;
                    for (uint32_t j = 0; j < m; j++) {
                        int32_t sid = sids[j];
                        if (V->col_of_stored[sid] < 0) continue;
                        sel_sid[ns] = sid;
                        sel_v[ns] = vals[j];
                        if (++ns == 64u) {
                            sscm_eval_sids_chunk_f64(V, &lut, ro, sel_sid, sel_v, 64u, 0, wv_d);
                            for (unsigned u = 0; u < 64u; u++) {
                                double vd = wv_d[u];
                                const double *SSCM_RESTRICT wr = W_st + (size_t)sel_sid[u] * (size_t)K;
                                for (int k = 0; k < K; k++) yr[k] += vd * wr[k];
                            }
                            ns = 0u;
                        }
                    }
                    if (ns > 0u) {
                        sscm_eval_sids_chunk_f64(V, &lut, ro, sel_sid, sel_v, ns, 0, wv_d);
                        for (unsigned u = 0; u < ns; u++) {
                            double vd = wv_d[u];
                            const double *SSCM_RESTRICT wr = W_st + (size_t)sel_sid[u] * (size_t)K;
                            for (int k = 0; k < K; k++) yr[k] += vd * wr[k];
                        }
                    }
                }
            }
        } else {
            for (uint32_t j = 0; j < m; j++) {
                int32_t sid = sids[j];
                uint32_t raw_x = vals[j];
                int64_t d_cnt = 1;
                const int32_t *dup_co = NULL;
                int32_t single_co = 0;
                if (!V->col_of_stored) single_co = St->L.src_of_stored[sid];
                else if (!V->has_dup_cols) { single_co = V->col_of_stored[sid]; if (single_co < 0) continue; }
                else {
                    int64_t d0 = V->col_dup_ptr[sid], d1 = V->col_dup_ptr[sid + 1];
                    d_cnt = d1 - d0;
                    if (d_cnt <= 0) continue;
                    dup_co = V->col_dup_out + d0;
                }
                for (int64_t d = 0; d < d_cnt; d++) {
                    int32_t co = dup_co ? dup_co[d] : single_co;
                    if (ctx->dtype_tag == SSCM_OK_I64) {
                        int64_t vi = is_raw ? (int64_t)raw_x : (int64_t)sscm_eval_entry(V, &lut, ro, co, sid, raw_x);
                        int64_t *yr = (int64_t *)ctx->Y + ro * ctx->ldy;
                        const int64_t *dr = (const int64_t *)ctx->D + (int64_t)co * ctx->ldd;
                        for (int k = 0; k < K; k++) yr[k] += vi * dr[k];
                    } else if (ctx->dtype_tag == SSCM_OK_F32) {
                        float vf = (float)sscm_eval_entry(V, &lut, ro, co, sid, raw_x);
                        float *yr = (float *)ctx->Y + ro * ctx->ldy;
                        const float *dr = (const float *)ctx->D + (int64_t)co * ctx->ldd;
                        for (int k = 0; k < K; k++) yr[k] += vf * dr[k];
                    } else {
                        double vd = sscm_eval_entry(V, &lut, ro, co, sid, raw_x);
                        double *yr = (double *)ctx->Y + ro * ctx->ldy;
                        const double *dr = (const double *)ctx->D + (int64_t)co * ctx->ldd;
                        for (int k = 0; k < K; k++) yr[k] += vd * dr[k];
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
        if (ctx->dtype_tag == SSCM_OK_F32) memset((float *)ctx->Y + ro * ctx->ldy, 0, sizeof(float) * (size_t)K);
        else memset((double *)ctx->Y + ro * ctx->ldy, 0, sizeof(double) * (size_t)K);

        const int32_t *sids = NULL;
        const uint32_t *vals = NULL;
        uint32_t m = 0u;
        if (sscm_tr_get_row(&cache, St, sr, mask, 1, share, sc, &sids, &vals, &m) != SSCM_OK || !m) {
            if (sscm_job_stop_often(sc)) break;
            continue;
        }
        if (V->eval_mode == SSCM_EVAL_LUT16) sscm_lut_init(&lut, V, ro);

        if (ctx->fast_gt1) {
            if (ctx->dtype_tag == SSCM_OK_F32) {
                float *SSCM_RESTRICT yr = (float *)ctx->Y + ro * ctx->ldy;
                float wv_f[64];
                for (uint32_t o = 0; o < m; o += 64u) {
                    unsigned e = (m - o < 64u) ? (m - o) : 64u;
                    sscm_eval_sids_chunk_f32(V, &lut, ro, sids + o, vals + o, e, 0, wv_f);
                    for (unsigned j = 0; j < e; j++) {
                        int32_t sid = sids[o + j];
                        int64_t p0 = ctx->st_ptr[sid], p1 = ctx->st_ptr[sid + 1];
                        if (p0 >= p1) continue;
                        float vf = wv_f[j];
                        for (int64_t p = p0; p < p1; p++) yr[ctx->st_col[p]] += vf * ctx->st_val_f[p];
                    }
                }
            } else {
                double *SSCM_RESTRICT yr = (double *)ctx->Y + ro * ctx->ldy;
                double wv_d[64];
                for (uint32_t o = 0; o < m; o += 64u) {
                    unsigned e = (m - o < 64u) ? (m - o) : 64u;
                    sscm_eval_sids_chunk_f64(V, &lut, ro, sids + o, vals + o, e, 0, wv_d);
                    for (unsigned j = 0; j < e; j++) {
                        int32_t sid = sids[o + j];
                        int64_t p0 = ctx->st_ptr[sid], p1 = ctx->st_ptr[sid + 1];
                        if (p0 >= p1) continue;
                        double vd = wv_d[j];
                        for (int64_t p = p0; p < p1; p++) yr[ctx->st_col[p]] += vd * ctx->st_val_d[p];
                    }
                }
            }
        } else {
            for (uint32_t j = 0; j < m; j++) {
                int32_t sid = sids[j];
                uint32_t rx = vals[j];
                int64_t d_cnt = 1;
                const int32_t *dup_co = NULL;
                int32_t single_co = 0;
                if (!V->col_of_stored) single_co = St->L.src_of_stored[sid];
                else if (!V->has_dup_cols) { single_co = V->col_of_stored[sid]; if (single_co < 0) continue; }
                else {
                    int64_t d0 = V->col_dup_ptr[sid], d1 = V->col_dup_ptr[sid + 1];
                    d_cnt = d1 - d0;
                    if (d_cnt <= 0) continue;
                    dup_co = V->col_dup_out + d0;
                }
                for (int64_t d = 0; d < d_cnt; d++) {
                    int32_t co = dup_co ? dup_co[d] : single_co;
                    double vd = sscm_eval_entry(V, &lut, ro, co, sid, rx);
                    int64_t p0 = ctx->w_indptr[co], p1 = ctx->w_indptr[co + 1];
                    if (ctx->dtype_tag == SSCM_OK_F32) {
                        float *yr = (float *)ctx->Y + ro * ctx->ldy;
                        float vf = (float)vd;
                        for (int64_t p = p0; p < p1; p++) yr[ctx->w_indices[p]] += vf * (float)ctx->w_data[p];
                    } else {
                        double *yr = (double *)ctx->Y + ro * ctx->ldy;
                        for (int64_t p = p0; p < p1; p++) yr[ctx->w_indices[p]] += vd * ctx->w_data[p];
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

    if (ctx->use_array_spa) {
        sscm_spgemm_carve_spa(sc, K, &acc, &mark, &nz_cols, &nz_tmp);
    } else if (sscm_hash_spa_init(&hspa, 2048u) != SSCM_OK) {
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
        if (sscm_tr_get_row(&cache, St, sr, mask, 1, share, sc, &sids, &vals, &m) != SSCM_OK) {
            atomic_claim32(&ctx->err, SSCM_ENOMEM);
            break;
        }
        if (!m) {
            ctx->row_nnz_out[ro + 1] = 0;
            if (sscm_job_stop_often(sc)) break;
            continue;
        }
        if (V->eval_mode == SSCM_EVAL_LUT16) sscm_lut_init(&lut, V, ro);

        int32_t n_nz = 0;
        if (ctx->use_array_spa && ++tag == 0u) {
            memset(mark, 0, sizeof(uint32_t) * (size_t)K);
            tag = 1u;
        }

        if (ctx->fast_st && ctx->use_array_spa) {
            double wv_d[64];
            for (uint32_t o = 0; o < m; o += 64u) {
                unsigned e = (m - o < 64u) ? (m - o) : 64u;
                sscm_eval_sids_chunk_f64(V, &lut, ro, sids + o, vals + o, e, 0, wv_d);
                for (unsigned j = 0; j < e; j++) {
                    int32_t sid = sids[o + j];
                    int64_t p0 = ctx->st_ptr[sid], p1 = ctx->st_ptr[sid + 1];
                    if (p0 < p1) sscm_spa_scatter_row(nz_cols, &n_nz, mark, tag, acc, ctx->st_col, ctx->st_val, p0, p1, wv_d[j]);
                }
            }
        } else {
            for (uint32_t j = 0; j < m; j++) {
                int32_t sid = sids[j];
                uint32_t rx = vals[j];
                int64_t d_cnt = 1;
                const int32_t *dup_co = NULL;
                int32_t single_co = 0;
                if (!V->col_of_stored) single_co = St->L.src_of_stored[sid];
                else if (!V->has_dup_cols) { single_co = V->col_of_stored[sid]; if (single_co < 0) continue; }
                else {
                    int64_t d0 = V->col_dup_ptr[sid], d1 = V->col_dup_ptr[sid + 1];
                    d_cnt = d1 - d0;
                    if (d_cnt <= 0) continue;
                    dup_co = V->col_dup_out + d0;
                }
                for (int64_t d = 0; d < d_cnt; d++) {
                    int32_t co = dup_co ? dup_co[d] : single_co;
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

static void sscm_rsp_tr_core(sscm_rsp_ctx *ctx, int64_t blk, sscm_scratch *sc) {
    if (atomic_get32(&ctx->err)) return;
    const sscm_store *St = ctx->St;
    const sscm_view *V = ctx->V;
    const unsigned tr_shift = St->L.tile_row_shift;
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

    if (ctx->is_csr_out) {
        if (ctx->use_array_spa) sscm_spgemm_carve_spa(sc, C, &acc, &mark, &nz_cols, &nz_tmp);
        else if (sscm_hash_spa_init(&hspa, 2048u) != SSCM_OK) { atomic_claim32(&ctx->err, SSCM_ENOMEM); return; }
    } else if (ctx->use_array_spa) {
        acc = (double *)sc->extra;
    }

    sscm_tr_cache cache;
    sscm_tr_cache_init(&cache);
    sscm_row_lut lut = {0};

    for (int64_t i = i0; i < i1; i++) {
        int64_t wp0 = ctx->w_indptr[i], wp1 = ctx->w_indptr[i + 1];
        if (!ctx->is_csr_out) {
            if (wp0 >= wp1) {
                if (ctx->dtype_tag == SSCM_OK_F32) memset((float *)ctx->Y + i * ctx->ldy, 0, sizeof(float) * (size_t)C);
                else memset((double *)ctx->Y + i * ctx->ldy, 0, sizeof(double) * (size_t)C);
                continue;
            }
            if (acc) memset(acc, 0, sizeof(double) * (size_t)C);
            else if (ctx->dtype_tag == SSCM_OK_F32) memset((float *)ctx->Y + i * ctx->ldy, 0, sizeof(float) * (size_t)C);
            else memset((double *)ctx->Y + i * ctx->ldy, 0, sizeof(double) * (size_t)C);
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
            if (sscm_tr_get_row(&cache, St, sr, V->want_mask, 1, share, sc, &sids, &vals, &m) != SSCM_OK) {
                atomic_claim32(&ctx->err, SSCM_ENOMEM);
                goto done;
            }
            if (!m) continue;
            if (V->eval_mode == SSCM_EVAL_LUT16) sscm_lut_init(&lut, V, ro);

            if (fast_st) {
                double wv_d[64];
                for (uint32_t o = 0; o < m; o += 64u) {
                    unsigned e = (m - o < 64u) ? (m - o) : 64u;
                    sscm_eval_sids_chunk_f64(V, &lut, ro, sids + o, vals + o, e, 1, wv_d);
                    for (unsigned j = 0; j < e; j++) {
                        int32_t sid = sids[o + j];
                        int32_t co = V->col_of_stored ? V->col_of_stored[sid] : St->L.src_of_stored[sid];
                        if (co < 0) continue;
                        double prod = wv * wv_d[j];
                        if (prod == 0.0) continue;
                        if (ctx->is_csr_out) {
                            if (ctx->use_array_spa) {
                                if (mark[co] != tag) { mark[co] = tag; acc[co] = prod; nz_cols[n_nz++] = co; }
                                else acc[co] += prod;
                            } else if (sscm_hash_spa_add(&hspa, co, prod) != SSCM_OK) {
                                atomic_claim32(&ctx->err, SSCM_ENOMEM);
                                goto done;
                            }
                        } else if (acc) acc[co] += prod;
                        else if (ctx->dtype_tag == SSCM_OK_F32) ((float *)ctx->Y + i * ctx->ldy)[co] += (float)prod;
                        else ((double *)ctx->Y + i * ctx->ldy)[co] += prod;
                    }
                }
            } else {
                for (uint32_t j = 0; j < m; j++) {
                    int32_t sid = sids[j];
                    uint32_t rx = vals[j];
                    int64_t d_cnt = 1;
                    const int32_t *dup_co = NULL;
                    int32_t single_co = 0;
                    if (!V->col_of_stored) single_co = St->L.src_of_stored[sid];
                    else if (!V->has_dup_cols) { single_co = V->col_of_stored[sid]; if (single_co < 0) continue; }
                    else {
                        int64_t d0 = V->col_dup_ptr[sid], d1 = V->col_dup_ptr[sid + 1];
                        d_cnt = d1 - d0;
                        if (d_cnt <= 0) continue;
                        dup_co = V->col_dup_out + d0;
                    }
                    for (int64_t d = 0; d < d_cnt; d++) {
                        int32_t co = dup_co ? dup_co[d] : single_co;
                        double prod = wv * sscm_eval_entry(V, &lut, ro, co, sid, rx);
                        if (prod == 0.0) continue;
                        if (ctx->is_csr_out) {
                            if (ctx->use_array_spa) {
                                if (mark[co] != tag) { mark[co] = tag; acc[co] = prod; nz_cols[n_nz++] = co; }
                                else acc[co] += prod;
                            } else if (sscm_hash_spa_add(&hspa, co, prod) != SSCM_OK) {
                                atomic_claim32(&ctx->err, SSCM_ENOMEM);
                                goto done;
                            }
                        } else if (acc) acc[co] += prod;
                        else if (ctx->dtype_tag == SSCM_OK_F32) ((float *)ctx->Y + i * ctx->ldy)[co] += (float)prod;
                        else ((double *)ctx->Y + i * ctx->ldy)[co] += prod;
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
                float *yr = (float *)ctx->Y + i * ctx->ldy;
                for (int32_t c = 0; c < C; c++) yr[c] = (float)acc[c];
            } else {
                memcpy((double *)ctx->Y + i * ctx->ldy, acc, sizeof(double) * (size_t)C);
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

static void sscm_moran_sp_extract_item_tr(void *vctx, int64_t blk, sscm_scratch *sc) {
    sscm_moran_sp_ctx *ctx = (sscm_moran_sp_ctx *)vctx;
    if (atomic_get32(&ctx->err) || sc->slot >= ctx->n_slots) return;
    const sscm_store *St = ctx->St;
    const sscm_view *V = ctx->V;
    const int32_t B = ctx->B;
    const int64_t r0 = blk * ctx->block_rows;
    const int64_t r1 = (r0 + ctx->block_rows < V->n_out_rows) ? (r0 + ctx->block_rows) : V->n_out_rows;
    sscm_moran_sp_blk *bb = &ctx->blks[blk];

    size_t sb = (size_t)sc->slot * (size_t)B;
    int64_t *SSCM_RESTRICT lnnz = ctx->slot_nnz + sb;
    double *SSCM_RESTRICT lsum = ctx->slot_sum + sb;
    double *SSCM_RESTRICT lssq = ctx->slot_sumsq + sb;
    double *SSCM_RESTRICT lcrs = ctx->slot_cross + sb;
    double *SSCM_RESTRICT lmin = ctx->slot_min_nz + sb;
    double *SSCM_RESTRICT lmax = ctx->slot_max_nz + sb;

    sscm_tr_cache cache;
    sscm_tr_cache_init(&cache);
    sscm_row_lut lut = {0};

    for (int64_t ro = r0; ro < r1; ro++) {
        int64_t sr = sscm_view_stored_row(St, V, ro);
        int share = sscm_tr_share_next(St, V, ro, r1, sr);
        const int32_t *sids = NULL;
        const uint32_t *vals = NULL;
        uint32_t m = 0u;
        if (sscm_tr_get_row(&cache, St, sr, V->want_mask, 1, share, sc, &sids, &vals, &m) != SSCM_OK) {
            atomic_claim32(&ctx->err, SSCM_ENOMEM);
            break;
        }
        if (!m) {
            ctx->row_cnt[ro + 1] = 0;
            if (sscm_job_stop_often(sc)) break;
            continue;
        }
        if (V->eval_mode == SSCM_EVAL_LUT16) sscm_lut_init(&lut, V, ro);
        double rcw = ctx->rc_sum[ro];
        size_t before = bb->len;

        double vchunk[64];
        for (uint32_t o = 0; o < m; o += 64u) {
            unsigned e = (m - o < 64u) ? (m - o) : 64u;
            sscm_eval_sids_chunk_f64(V, &lut, ro, sids + o, vals + o, e, 1, vchunk);
            for (unsigned j = 0; j < e; j++) {
                int32_t sid = sids[o + j];
                int32_t co = V->col_of_stored ? V->col_of_stored[sid] : St->L.src_of_stored[sid];
                if (co < 0) continue;
                double vd = ctx->is_f32 ? (double)(float)vchunk[j] : vchunk[j];
                if (vd == 0.0) continue;
                if (sscm_moran_sp_push(bb, (uint16_t)co, vd) != SSCM_OK) {
                    atomic_claim32(&ctx->err, SSCM_ENOMEM);
                    sscm_tr_cache_free(&cache);
                    return;
                }
                lnnz[co]++;
                lsum[co] += vd;
                lssq[co] += vd * vd;
                lcrs[co] += rcw * vd;
                if (vd < lmin[co]) lmin[co] = vd;
                if (vd > lmax[co]) lmax[co] = vd;
            }
        }
        ctx->row_cnt[ro + 1] = (int64_t)(bb->len - before);
        if (sscm_job_stop_often(sc)) break;
    }

    sscm_tr_cache_free(&cache);
}

static void sscm_rmatmul_item_tr(void *vctx, int64_t blk, sscm_scratch *sc) {
    sscm_rmatmul_ctx *ctx = (sscm_rmatmul_ctx *)vctx;
    if (sc->slot >= ctx->n_slots) return;
    const sscm_store *St = ctx->St;
    const sscm_view *V = ctx->V;
    const unsigned tr_shift = St->L.tile_row_shift;
    const int64_t B = (int64_t)1 << tr_shift;
    const uint32_t tr_mask = (uint32_t)B - 1u;
    const int kt = ctx->kt;
    const int k0 = ctx->k0;
    const int64_t r0 = blk * ctx->block_rows;
    const int64_t r1 = (r0 + ctx->block_rows < V->n_out_rows) ? (r0 + ctx->block_rows) : V->n_out_rows;
    size_t elem_sz = (ctx->dtype_tag == SSCM_OK_F32) ? 4u : 8u;
    void *Z_loc = (char *)ctx->slot_Z + (size_t)sc->slot * (size_t)ctx->slot_rows * (size_t)kt * elem_sz;
    const int is_raw = (V->eval_mode == SSCM_EVAL_RAW);

    /* Direct Tile Row streaming into `Z_loc[sid, 0..kt)` when physical rows align! */
    if (ctx->fast_gt1 && !V->st_rows && !St->L.has_row_order &&
        ((r0 & (B - 1)) == 0) && (r1 == St->n_rows || ((r1 & (B - 1)) == 0))) {
        const int64_t ps0 = r0 >> tr_shift;
        const int64_t ps1 = sscm_calc_n_tile_rows(r1, tr_shift);
        const int is_inline = (V->eval_mode == SSCM_EVAL_INLINE);
        sscm_row_lut luts[64];

        for (int64_t ps = ps0; ps < ps1; ps++) {
            sscm_rec R;
            const uint8_t *buf = sscm_rec_open_tr(St, ps, V->want_mask, &R);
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
                uint32_t glo = (uint32_t)St->L.tile_col_cuts[s];
                uint32_t U_phys = sscm_tile_cols(St, s) << tr_shift;
                size_t vpos = 0u;
                uint32_t m = sscm_tile(buf, &R, s, U_phys, sc->ids, NULL, sc, &vpos);
                if (!m) continue;
                sscm_vh H;
                sscm_vhdr(buf, vpos, R.tile_end[s], m, &H);
                if (!H.all_ones) sscm_values_from_vh(buf, &H, m, sc->vals);

                if (!is_inline) {
                    if (ctx->dtype_tag == SSCM_OK_F32) {
                        float *SSCM_RESTRICT Zf = (float *)Z_loc;
                        for (uint32_t j = 0; j < m; j++) {
                            uint32_t pid = sc->ids[j];
                            uint32_t lr = pid & tr_mask;
                            if ((int64_t)lr >= b_cnt) continue;
                            int32_t sid = (int32_t)(glo + (pid >> tr_shift));
                            if (V->col_of_stored && V->col_of_stored[sid] < 0) continue;
                            uint32_t rx = H.all_ones ? 1u : sc->vals[j];
                            float vf;
                            if (is_raw) {
                                vf = (float)rx;
                            } else {
                                vf = (float)sscm_eval_tr_lut16(luts, &lut_ready, tr_codes, V, ro_base, lr, rx);
                            }
                            float *SSCM_RESTRICT zr = Zf + (size_t)sid * (size_t)kt;
                            const float *SSCM_RESTRICT ur = (const float *)ctx->U_mat + (ro_base + (int64_t)lr) * ctx->ldu + k0;
                            SSCM_VEC_LOOP
                            for (int k = 0; k < kt; k++) zr[k] += vf * ur[k];
                        }
                    } else {
                        double *SSCM_RESTRICT Zd = (double *)Z_loc;
                        for (uint32_t j = 0; j < m; j++) {
                            uint32_t pid = sc->ids[j];
                            uint32_t lr = pid & tr_mask;
                            if ((int64_t)lr >= b_cnt) continue;
                            int32_t sid = (int32_t)(glo + (pid >> tr_shift));
                            if (V->col_of_stored && V->col_of_stored[sid] < 0) continue;
                            uint32_t rx = H.all_ones ? 1u : sc->vals[j];
                            double vd;
                            if (is_raw) {
                                vd = (double)rx;
                            } else {
                                vd = sscm_eval_tr_lut16(luts, &lut_ready, tr_codes, V, ro_base, lr, rx);
                            }
                            double *SSCM_RESTRICT zr = Zd + (size_t)sid * (size_t)kt;
                            const double *SSCM_RESTRICT ur = (const double *)ctx->U_mat + (ro_base + (int64_t)lr) * ctx->ldu + k0;
                            SSCM_VEC_LOOP
                            for (int k = 0; k < kt; k++) zr[k] += vd * ur[k];
                        }
                    }
                } else if (ctx->dtype_tag == SSCM_OK_F32) {
                    float *SSCM_RESTRICT Zf = (float *)Z_loc;
                    uint8_t c_lr[64];
                    int32_t c_sid[64];
                    uint32_t c_val[64];
                    float c_wv[64];
                    unsigned nc = 0u;
                    for (uint32_t j = 0; j < m; j++) {
                        uint32_t pid = sc->ids[j];
                        uint32_t lr = pid & tr_mask;
                        if ((int64_t)lr >= b_cnt) continue;
                        int32_t sid = (int32_t)(glo + (pid >> tr_shift));
                        if (V->col_of_stored && V->col_of_stored[sid] < 0) continue;
                        c_lr[nc] = (uint8_t)lr;
                        c_sid[nc] = sid;
                        if (!H.all_ones) c_val[nc] = sc->vals[j];
                        if (++nc == 64u) {
                            sscm_eval_tile_inline_chunk_f32(V, ro_base, c_lr, c_sid, H.all_ones ? NULL : c_val, 64u, 0, c_wv);
                            for (unsigned u = 0u; u < 64u; u++) {
                                float vf = c_wv[u];
                                float *SSCM_RESTRICT zr = Zf + (size_t)c_sid[u] * (size_t)kt;
                                const float *SSCM_RESTRICT ur = (const float *)ctx->U_mat + (ro_base + (int64_t)c_lr[u]) * ctx->ldu + k0;
                                SSCM_VEC_LOOP
                                for (int k = 0; k < kt; k++) zr[k] += vf * ur[k];
                            }
                            nc = 0u;
                        }
                    }
                    if (nc > 0u) {
                        sscm_eval_tile_inline_chunk_f32(V, ro_base, c_lr, c_sid, H.all_ones ? NULL : c_val, nc, 0, c_wv);
                        for (unsigned u = 0u; u < nc; u++) {
                            float vf = c_wv[u];
                            float *SSCM_RESTRICT zr = Zf + (size_t)c_sid[u] * (size_t)kt;
                            const float *SSCM_RESTRICT ur = (const float *)ctx->U_mat + (ro_base + (int64_t)c_lr[u]) * ctx->ldu + k0;
                            SSCM_VEC_LOOP
                            for (int k = 0; k < kt; k++) zr[k] += vf * ur[k];
                        }
                    }
                } else {
                    double *SSCM_RESTRICT Zd = (double *)Z_loc;
                    uint8_t c_lr[64];
                    int32_t c_sid[64];
                    uint32_t c_val[64];
                    double c_wv[64];
                    unsigned nc = 0u;
                    for (uint32_t j = 0; j < m; j++) {
                        uint32_t pid = sc->ids[j];
                        uint32_t lr = pid & tr_mask;
                        if ((int64_t)lr >= b_cnt) continue;
                        int32_t sid = (int32_t)(glo + (pid >> tr_shift));
                        if (V->col_of_stored && V->col_of_stored[sid] < 0) continue;
                        c_lr[nc] = (uint8_t)lr;
                        c_sid[nc] = sid;
                        if (!H.all_ones) c_val[nc] = sc->vals[j];
                        if (++nc == 64u) {
                            sscm_eval_tile_inline_chunk_f64(V, ro_base, c_lr, c_sid, H.all_ones ? NULL : c_val, 64u, 0, c_wv);
                            for (unsigned u = 0u; u < 64u; u++) {
                                double vd = c_wv[u];
                                double *SSCM_RESTRICT zr = Zd + (size_t)c_sid[u] * (size_t)kt;
                                const double *SSCM_RESTRICT ur = (const double *)ctx->U_mat + (ro_base + (int64_t)c_lr[u]) * ctx->ldu + k0;
                                SSCM_VEC_LOOP
                                for (int k = 0; k < kt; k++) zr[k] += vd * ur[k];
                            }
                            nc = 0u;
                        }
                    }
                    if (nc > 0u) {
                        sscm_eval_tile_inline_chunk_f64(V, ro_base, c_lr, c_sid, H.all_ones ? NULL : c_val, nc, 0, c_wv);
                        for (unsigned u = 0u; u < nc; u++) {
                            double vd = c_wv[u];
                            double *SSCM_RESTRICT zr = Zd + (size_t)c_sid[u] * (size_t)kt;
                            const double *SSCM_RESTRICT ur = (const double *)ctx->U_mat + (ro_base + (int64_t)c_lr[u]) * ctx->ldu + k0;
                            SSCM_VEC_LOOP
                            for (int k = 0; k < kt; k++) zr[k] += vd * ur[k];
                        }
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
        if (sscm_tr_get_row(&cache, St, sr, V->want_mask, 1, share, sc, &sids, &vals, &m) != SSCM_OK || !m) {
            if (sscm_job_stop_often(sc)) break;
            continue;
        }
        if (V->eval_mode == SSCM_EVAL_LUT16) sscm_lut_init(&lut, V, ro);

        if (ctx->fast_gt1) {
            if (ctx->dtype_tag == SSCM_OK_F32) {
                float *SSCM_RESTRICT Zf = (float *)Z_loc;
                const float *SSCM_RESTRICT ur = (const float *)ctx->U_mat + ro * ctx->ldu + k0;
                float wv_f[64];
                if (!V->col_of_stored) {
                    for (uint32_t o = 0; o < m; o += 64u) {
                        unsigned e = (m - o < 64u) ? (m - o) : 64u;
                        sscm_eval_sids_chunk_f32(V, &lut, ro, sids + o, vals + o, e, 0, wv_f);
                        for (unsigned j = 0; j < e; j++) {
                            float vf = wv_f[j];
                            float *SSCM_RESTRICT zr = Zf + (size_t)sids[o + j] * (size_t)kt;
                            for (int k = 0; k < kt; k++) zr[k] += vf * ur[k];
                        }
                    }
                } else {
                    int32_t sel_sid[64];
                    uint32_t sel_v[64];
                    unsigned ns = 0u;
                    for (uint32_t j = 0; j < m; j++) {
                        int32_t sid = sids[j];
                        if (V->col_of_stored[sid] < 0) continue;
                        sel_sid[ns] = sid;
                        sel_v[ns] = vals[j];
                        if (++ns == 64u) {
                            sscm_eval_sids_chunk_f32(V, &lut, ro, sel_sid, sel_v, 64u, 0, wv_f);
                            for (unsigned u = 0; u < 64u; u++) {
                                float vf = wv_f[u];
                                float *SSCM_RESTRICT zr = Zf + (size_t)sel_sid[u] * (size_t)kt;
                                for (int k = 0; k < kt; k++) zr[k] += vf * ur[k];
                            }
                            ns = 0u;
                        }
                    }
                    if (ns > 0u) {
                        sscm_eval_sids_chunk_f32(V, &lut, ro, sel_sid, sel_v, ns, 0, wv_f);
                        for (unsigned u = 0; u < ns; u++) {
                            float vf = wv_f[u];
                            float *SSCM_RESTRICT zr = Zf + (size_t)sel_sid[u] * (size_t)kt;
                            for (int k = 0; k < kt; k++) zr[k] += vf * ur[k];
                        }
                    }
                }
            } else {
                double *SSCM_RESTRICT Zd = (double *)Z_loc;
                const double *SSCM_RESTRICT ur = (const double *)ctx->U_mat + ro * ctx->ldu + k0;
                double wv_d[64];
                if (!V->col_of_stored) {
                    for (uint32_t o = 0; o < m; o += 64u) {
                        unsigned e = (m - o < 64u) ? (m - o) : 64u;
                        sscm_eval_sids_chunk_f64(V, &lut, ro, sids + o, vals + o, e, 0, wv_d);
                        for (unsigned j = 0; j < e; j++) {
                            double vd = wv_d[j];
                            double *SSCM_RESTRICT zr = Zd + (size_t)sids[o + j] * (size_t)kt;
                            for (int k = 0; k < kt; k++) zr[k] += vd * ur[k];
                        }
                    }
                } else {
                    int32_t sel_sid[64];
                    uint32_t sel_v[64];
                    unsigned ns = 0u;
                    for (uint32_t j = 0; j < m; j++) {
                        int32_t sid = sids[j];
                        if (V->col_of_stored[sid] < 0) continue;
                        sel_sid[ns] = sid;
                        sel_v[ns] = vals[j];
                        if (++ns == 64u) {
                            sscm_eval_sids_chunk_f64(V, &lut, ro, sel_sid, sel_v, 64u, 0, wv_d);
                            for (unsigned u = 0; u < 64u; u++) {
                                double vd = wv_d[u];
                                double *SSCM_RESTRICT zr = Zd + (size_t)sel_sid[u] * (size_t)kt;
                                for (int k = 0; k < kt; k++) zr[k] += vd * ur[k];
                            }
                            ns = 0u;
                        }
                    }
                    if (ns > 0u) {
                        sscm_eval_sids_chunk_f64(V, &lut, ro, sel_sid, sel_v, ns, 0, wv_d);
                        for (unsigned u = 0; u < ns; u++) {
                            double vd = wv_d[u];
                            double *SSCM_RESTRICT zr = Zd + (size_t)sel_sid[u] * (size_t)kt;
                            for (int k = 0; k < kt; k++) zr[k] += vd * ur[k];
                        }
                    }
                }
            }
        } else {
            for (uint32_t j = 0; j < m; j++) {
                int32_t sid = sids[j];
                uint32_t raw_x = vals[j];
                int64_t d_cnt = 1;
                const int32_t *dup_co = NULL;
                int32_t single_co = 0;
                if (!V->col_of_stored) single_co = St->L.src_of_stored[sid];
                else if (!V->has_dup_cols) { single_co = V->col_of_stored[sid]; if (single_co < 0) continue; }
                else {
                    int64_t d0 = V->col_dup_ptr[sid], d1 = V->col_dup_ptr[sid + 1];
                    d_cnt = d1 - d0;
                    if (d_cnt <= 0) continue;
                    dup_co = V->col_dup_out + d0;
                }
                for (int64_t d = 0; d < d_cnt; d++) {
                    int32_t co = dup_co ? dup_co[d] : single_co;
                    if (ctx->dtype_tag == SSCM_OK_I64) {
                        int64_t vi = is_raw ? (int64_t)raw_x : (int64_t)sscm_eval_entry(V, &lut, ro, co, sid, raw_x);
                        int64_t *zr = (int64_t *)Z_loc + (size_t)co * (size_t)kt;
                        const int64_t *ur = (const int64_t *)ctx->U_mat + ro * ctx->ldu + k0;
                        for (int k = 0; k < kt; k++) zr[k] += vi * ur[k];
                    } else if (ctx->dtype_tag == SSCM_OK_F32) {
                        float vf = (float)sscm_eval_entry(V, &lut, ro, co, sid, raw_x);
                        float *zr = (float *)Z_loc + (size_t)co * (size_t)kt;
                        const float *ur = (const float *)ctx->U_mat + ro * ctx->ldu + k0;
                        for (int k = 0; k < kt; k++) zr[k] += vf * ur[k];
                    } else {
                        double vd = sscm_eval_entry(V, &lut, ro, co, sid, raw_x);
                        double *zr = (double *)Z_loc + (size_t)co * (size_t)kt;
                        const double *ur = (const double *)ctx->U_mat + ro * ctx->ldu + k0;
                        for (int k = 0; k < kt; k++) zr[k] += vd * ur[k];
                    }
                }
            }
        }
        if (sscm_job_stop_often(sc)) break;
    }

    sscm_tr_cache_free(&cache);
}

/* 1-decode L2-slab-bucketed Tile-Row `rSpMM` (`tile_rows > 1`, `fast_gt1`):
   supports both direct sequential Tile Rows (`!V->st_rows && !St->L.has_row_order`) and arbitrary row subsets /
   permutations (`sscm_tr_get_row` + `sscm_tr_share_next`), decoding compressed bitstreams + `LUT16`/`INLINE`
   strictly 1x into `[slab_w <= 2048]` buckets and accumulating balanced `k`-panels inside L2-resident `Z_slab`. */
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
    const void *U_mat;
    int64_t ldu;
    void *Z;
    int64_t ldz;
    void *ws_pool;
    int n_ws_slots;
    size_t ws_stride;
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
    char *p = (char *)(((uintptr_t)raw + 63u) & ~(uintptr_t)63u);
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
    const unsigned tr_shift = St->L.tile_row_shift;
    int64_t w1 = w0;
    uint64_t wn = 0ULL;
    if (direct_tr) {
        while (w1 < total_len && (w1 - w0) < max_span &&
               (wn == 0ULL || wn + cnnz[w1] <= nnz_win_cap)) {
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
            prev_ps = ps;
            prev_sr = sr;
            w1++;
        }
    }
    *out_w1 = w1;
    int64_t span = w1 - w0;
    if (span <= 0 || wn == 0ULL) {
        *out_n_blks = 0;
        return 0u;
    }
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
                prev_ps = ps;
                prev_sr = sr;
            }
        }
        blk_base[b + 1] = blk_base[b] + sb;
    }
    *out_n_blks = n_blks;
    return blk_base[n_blks];
}

static void sscm_rmm_tr_dec_item(void *vctx, int64_t blk, sscm_scratch *sc) {
    sscm_rmm_tr_fast_ctx *ctx = (sscm_rmm_tr_fast_ctx *)vctx;
    const sscm_store *St = ctx->St;
    const sscm_view *V = ctx->V;
    const unsigned tr_shift = St->L.tile_row_shift;
    const unsigned sl_sh = ctx->slab_shift;
    const uint32_t sl_mk = ctx->slab_mask;
    const int is_raw = (V->eval_mode == SSCM_EVAL_RAW);
    const int is_inline = (V->eval_mode == SSCM_EVAL_INLINE);
    const int is_f32 = (ctx->dtype_tag == SSCM_OK_F32);
    size_t *SSCM_RESTRICT cnt_b = ctx->B.blk_slab_cnt + (size_t)blk * (size_t)ctx->n_slabs;
    const size_t base = ctx->blk_base[blk];
    size_t emit = 0u;
    float *SSCM_RESTRICT fwv_f = is_f32 ? ((float *)ctx->B.flat_wv + base) : NULL;
    double *SSCM_RESTRICT fwv_d = is_f32 ? NULL : ((double *)ctx->B.flat_wv + base);
    uint32_t *SSCM_RESTRICT frc = ctx->B.flat_rc + base;
    uint16_t *SSCM_RESTRICT fsl = ctx->B.flat_slab + base;

    if (!ctx->direct_tr) {
        const int64_t r0 = ctx->blk_lim[blk], r1 = ctx->blk_lim[blk + 1];
        sscm_tr_cache cache;
        sscm_tr_cache_init(&cache);
        sscm_row_lut lut = {0};
        for (int64_t ro = r0; ro < r1; ro++) {
            int64_t sr = sscm_view_stored_row(St, V, ro);
            int share = sscm_tr_share_next(St, V, ro, r1, sr);
            const int32_t *sids = NULL;
            const uint32_t *vals = NULL;
            uint32_t m = 0u;
            int grc = sscm_tr_get_row(&cache, St, sr, V->want_mask, 1, share, sc, &sids, &vals, &m);
            if (grc != SSCM_OK) {
                if (sc->job) atomic_claim32(&sc->job->cancel, grc);
                break;
            }
            if (!m) {
                if (sscm_job_stop_often(sc)) break;
                continue;
            }
            if (V->eval_mode == SSCM_EVAL_LUT16) sscm_lut_init(&lut, V, ro);
            uint32_t ro_rel = (uint32_t)(ro - ctx->ro_w0) << 16;
            float wv_f[64];
            double wv_d[64];
            uint32_t j = 0u;
            while (j < m) {
                int32_t sel_sid[64];
                uint32_t sel_v[64];
                unsigned nc = 0u;
                const int32_t *chunk_sid = sids + j;
                const uint32_t *chunk_val = vals + j;
                if (!V->col_of_stored) {
                    nc = (m - j < 64u) ? (m - j) : 64u;
                    j += nc;
                } else {
                    for (; j < m && nc < 64u; j++) {
                        int32_t sid = sids[j];
                        if (V->col_of_stored[sid] < 0) continue;
                        sel_sid[nc] = sid;
                        sel_v[nc] = vals[j];
                        nc++;
                    }
                    if (!nc) break;
                    chunk_sid = sel_sid;
                    chunk_val = sel_v;
                }
                if (is_f32) sscm_eval_sids_chunk_f32(V, &lut, ro, chunk_sid, chunk_val, nc, 0, wv_f);
                else sscm_eval_sids_chunk_f64(V, &lut, ro, chunk_sid, chunk_val, nc, 0, wv_d);
                for (unsigned u = 0u; u < nc; u++) {
                    uint32_t usid = (uint32_t)chunk_sid[u];
                    uint16_t sl = (uint16_t)(usid >> sl_sh);
                    frc[emit] = ro_rel | (usid & sl_mk);
                    fsl[emit] = sl;
                    if (is_f32) fwv_f[emit] = wv_f[u];
                    else fwv_d[emit] = wv_d[u];
                    cnt_b[sl]++;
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
    sscm_row_lut luts[64];

    for (int64_t ps = ps0; ps < ps1; ps++) {
        sscm_rec R;
        const uint8_t *buf = sscm_rec_open_tr(St, ps, V->want_mask, &R);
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

        for (; mk; mk &= mk - 1ULL) {
            int s = ctz64(mk);
            uint32_t glo = (uint32_t)St->L.tile_col_cuts[s];
            uint32_t U_phys = sscm_tile_cols(St, s) << tr_shift;
            size_t vpos = 0u;
            uint32_t m = sscm_tile(buf, &R, s, U_phys, sc->ids, NULL, sc, &vpos);
            if (!m) continue;
            sscm_vh H;
            sscm_vhdr(buf, vpos, R.tile_end[s], m, &H);
            if (!H.all_ones) sscm_values_from_vh(buf, &H, m, sc->vals);

            if (!is_inline) {
                for (uint32_t j = 0; j < m; j++) {
                    uint32_t pid = sc->ids[j];
                    uint32_t lr = pid & tr_mask;
                    if ((int64_t)lr >= b_cnt) continue;
                    uint32_t sid = glo + (pid >> tr_shift);
                    if (V->col_of_stored && V->col_of_stored[sid] < 0) continue;
                    uint32_t rx = H.all_ones ? 1u : sc->vals[j];
                    double vd = is_raw ? (double)rx : sscm_eval_tr_lut16(luts, &lut_ready, tr_codes, V, ro_base, lr, rx);
                    uint16_t sl = (uint16_t)(sid >> sl_sh);
                    frc[emit] = ((ro_rel_base + lr) << 16) | (sid & sl_mk);
                    fsl[emit] = sl;
                    if (is_f32) fwv_f[emit] = (float)vd;
                    else fwv_d[emit] = vd;
                    cnt_b[sl]++;
                    emit++;
                }
            } else {
                uint8_t c_lr[64];
                int32_t c_sid[64];
                uint32_t c_val[64];
                float c_wvf[64];
                double c_wvd[64];
                uint32_t j = 0u;
                while (j < m) {
                    unsigned nc = 0u;
                    for (; j < m && nc < 64u; j++) {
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
                    if (is_f32) sscm_eval_tile_inline_chunk_f32(V, ro_base, c_lr, c_sid, H.all_ones ? NULL : c_val, nc, 0, c_wvf);
                    else sscm_eval_tile_inline_chunk_f64(V, ro_base, c_lr, c_sid, H.all_ones ? NULL : c_val, nc, 0, c_wvd);
                    for (unsigned u = 0u; u < nc; u++) {
                        uint32_t usid = (uint32_t)c_sid[u];
                        uint16_t sl = (uint16_t)(usid >> sl_sh);
                        frc[emit] = ((ro_rel_base + c_lr[u]) << 16) | (usid & sl_mk);
                        fsl[emit] = sl;
                        if (is_f32) fwv_f[emit] = c_wvf[u];
                        else fwv_d[emit] = c_wvd[u];
                        cnt_b[sl]++;
                        emit++;
                    }
                }
            }
        }
        if (sscm_job_stop_often(sc)) break;
    }
    ctx->blk_emit[blk] = emit;
}

static void sscm_rmm_tr_scat_item(void *vctx, int64_t blk, sscm_scratch *sc) {
    (void)sc;
    sscm_rmm_tr_fast_ctx *ctx = (sscm_rmm_tr_fast_ctx *)vctx;
    size_t *SSCM_RESTRICT dst_b = ctx->B.blk_slab_dst + (size_t)blk * (size_t)ctx->n_slabs;
    const size_t base = ctx->blk_base[blk];
    const size_t n = ctx->blk_emit[blk];
    const uint32_t *SSCM_RESTRICT frc = ctx->B.flat_rc + base;
    const uint16_t *SSCM_RESTRICT fsl = ctx->B.flat_slab + base;
    uint32_t *SSCM_RESTRICT brc = ctx->B.bkt_rc;
    if (ctx->dtype_tag == SSCM_OK_F32) {
        const float *SSCM_RESTRICT fwv = (const float *)ctx->B.flat_wv + base;
        float *SSCM_RESTRICT bwv = (float *)ctx->B.bkt_wv;
        for (size_t j = 0u; j < n; j++) { size_t d = dst_b[fsl[j]]++; brc[d] = frc[j]; bwv[d] = fwv[j]; }
    } else {
        const double *SSCM_RESTRICT fwv = (const double *)ctx->B.flat_wv + base;
        double *SSCM_RESTRICT bwv = (double *)ctx->B.bkt_wv;
        for (size_t j = 0u; j < n; j++) { size_t d = dst_b[fsl[j]]++; brc[d] = frc[j]; bwv[d] = fwv[j]; }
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
    const uint32_t U = ((int32_t)(glo + slab_w) <= St->L.G) ? slab_w : (uint32_t)(St->L.G - (int32_t)glo);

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
        ws_base = (char *)(((uintptr_t)ws_heap_raw + 63u) & ~(uintptr_t)63u);
    }

    if (ctx->dtype_tag == SSCM_OK_F32) {
        sscm_rmm_tr_acc_panels_f32(
            St, V, glo, U, ctx->ncols, ctx->n_panels, ctx->ro_w0,
            e0, e1, ctx->B.bkt_rc, ctx->B.bkt_wv,
            ctx->U_mat, ctx->ldu, ctx->Z, ctx->ldz, ws_base, sc
        );
    } else {
        sscm_rmm_tr_acc_panels_f64(
            St, V, glo, U, ctx->ncols, ctx->n_panels, ctx->ro_w0,
            e0, e1, ctx->B.bkt_rc, ctx->B.bkt_wv,
            ctx->U_mat, ctx->ldu, ctx->Z, ctx->ldz, ws_base, sc
        );
    }
    free(ws_heap_raw);
}

static int sscm_rmatmul_tr_fast(
    const sscm_store *St, const sscm_view *V,
    const void *U_mat, int64_t ldu, int ncols, int dtype_tag, int nt,
    void *Z, int64_t ldz
) {
    const unsigned tr_shift = St->L.tile_row_shift;
    const int direct_tr = (!V->st_rows && !St->L.has_row_order);
    const int64_t total_len = direct_tr ? sscm_calc_n_tile_rows(V->n_out_rows, tr_shift) : V->n_out_rows;
    if (total_len <= 0 || St->L.G <= 0) return SSCM_OK;

    uint32_t *cnnz = (uint32_t *)malloc((size_t)(St->n_tile_rows > 0 ? St->n_tile_rows : 1) * sizeof(uint32_t));
    if (!cnnz) return SSCM_ENOMEM;
    sscm_pfor64_unpack_u32(&St->cnnz_pfor, cnnz);

    const size_t elem_sz = (dtype_tag == SSCM_OK_F32) ? 4u : 8u;
    const unsigned slab_shift = (St->L.G >= 65536) ? 11u : ((St->L.G >= 8192) ? 9u : ((St->L.G >= 2048) ? 7u : 5u));
    const uint32_t slab_w = 1u << slab_shift;
    const uint32_t slab_mask = slab_w - 1u;
    const int32_t n_slabs = (St->L.G + (int32_t)slab_w - 1) >> slab_shift;

    const size_t zslab_cap = (size_t)1536 << 10; /* 1.5 MiB L2-resident slab accumulator */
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
    if (cap_e == 0u) {
        free(cnnz);
        return SSCM_OK;
    }

    int use_pool_extra = (ws_stride <= ((size_t)4 << 20));
    int n_ws_slots = use_pool_extra ? 0 : (nt + 2);
    void *ws_pool_raw = NULL;
    void *ws_pool = NULL;
    if (!use_pool_extra) {
        ws_pool_raw = malloc((size_t)n_ws_slots * ws_stride + 64u);
        if (!ws_pool_raw) {
            free(cnnz);
            return SSCM_ENOMEM;
        }
        ws_pool = (void *)(((uintptr_t)ws_pool_raw + 63u) & ~(uintptr_t)63u);
    }

    sscm_rmm_tr_bufs B;
    void *buf_raw = malloc(sscm_rmm_tr_carve(NULL, cap_e, elem_sz, max_blks, n_slabs, NULL));
    if (!buf_raw) {
        free(ws_pool_raw);
        free(cnnz);
        return SSCM_ENOMEM;
    }
    sscm_rmm_tr_carve(buf_raw, cap_e, elem_sz, max_blks, n_slabs, &B);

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
            ncols, n_panels, U_mat, ldu, Z, ldz,
            ws_pool, n_ws_slots, ws_stride
        };

        int nt_dec = (nt < n_blks) ? nt : n_blks;
        rc = sscm_parallel_for(n_blks, nt_dec, sscm_rmm_tr_dec_item, &fctx, &dec_spec);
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

    free(buf_raw);
    free(ws_pool_raw);
    free(cnnz);
    return rc;
}

static void sscm_shifted_item_tr(void *vctx, int64_t blk, sscm_scratch *sc) {
    sscm_shifted_ctx *ctx = (sscm_shifted_ctx *)vctx;
    const sscm_store *St = ctx->St;
    const sscm_view *V = ctx->V;
    const int64_t G_out = V->n_out_cols;
    const int row_uniform_one = (V->eval_mode != SSCM_EVAL_INLINE && !V->c_post);
    const int is_raw = (V->eval_mode == SSCM_EVAL_RAW);
    const int64_t ro0 = ctx->r_start + blk * ctx->block_rows;
    const int64_t ro1 = (ro0 + ctx->block_rows < ctx->r_end) ? (ro0 + ctx->block_rows) : ctx->r_end;
    double *csum = (ctx->slot_csum && sc->slot < ctx->n_slots) ? (ctx->slot_csum + (size_t)sc->slot * (size_t)G_out) : NULL;

    sscm_tr_cache cache;
    sscm_tr_cache_init(&cache);
    sscm_row_lut lut = {0};

    for (int64_t ro = ro0; ro < ro1; ro++) {
        float *row_p = ctx->out_f32 + (ro - ctx->r_start) * G_out;
        if (ctx->neg_shift) memcpy(row_p, ctx->neg_shift, sizeof(float) * (size_t)G_out);
        else memset(row_p, 0, sizeof(float) * (size_t)G_out);

        int64_t sr = sscm_view_stored_row(St, V, ro);
        int share = sscm_tr_share_next(St, V, ro, ro1, sr);
        const int32_t *sids = NULL;
        const uint32_t *vals = NULL;
        uint32_t m = 0u;
        if (sscm_tr_get_row(&cache, St, sr, V->want_mask, 1, share, sc, &sids, &vals, &m) != SSCM_OK || !m) {
            if (sscm_job_stop_often(sc)) break;
            continue;
        }
        if (V->eval_mode == SSCM_EVAL_LUT16) sscm_lut_init(&lut, V, ro);
        double w1_d = is_raw ? 1.0 : lut.w1;
        float w1_f32 = is_raw ? 1.0f : lut.w1_f32;

        if (row_uniform_one) {
            if (!V->col_of_stored) {
                const int32_t *sos = St->L.src_of_stored;
                if (!csum) {
                    for (uint32_t j = 0; j < m; j++) {
                        uint32_t rx = vals[j];
                        float vf = (rx == 1u) ? w1_f32 : (is_raw ? (float)rx : sscm_lut_eval_row_f32(&lut, V, rx));
                        row_p[sos[sids[j]]] += vf;
                    }
                } else {
                    for (uint32_t j = 0; j < m; j++) {
                        int32_t sid = sids[j];
                        uint32_t rx = vals[j];
                        double vd = (rx == 1u) ? w1_d : (is_raw ? (double)rx : sscm_lut_eval_row(&lut, V, rx));
                        row_p[sos[sid]] += (float)vd;
                        csum[sid] += vd;
                    }
                }
            } else if (!V->has_dup_cols) {
                for (uint32_t j = 0; j < m; j++) {
                    int32_t co = V->col_of_stored[sids[j]];
                    if (co < 0) continue;
                    uint32_t rx = vals[j];
                    if (!csum) {
                        float vf = (rx == 1u) ? w1_f32 : (is_raw ? (float)rx : sscm_lut_eval_row_f32(&lut, V, rx));
                        row_p[co] += vf;
                    } else {
                        double vd = (rx == 1u) ? w1_d : (is_raw ? (double)rx : sscm_lut_eval_row(&lut, V, rx));
                        row_p[co] += (float)vd;
                        csum[co] += vd;
                    }
                }
            } else {
                for (uint32_t j = 0; j < m; j++) {
                    int32_t sid = sids[j];
                    uint32_t rx = vals[j];
                    double vd = (rx == 1u) ? w1_d : (is_raw ? (double)rx : sscm_lut_eval_row(&lut, V, rx));
                    for (int64_t d = V->col_dup_ptr[sid]; d < V->col_dup_ptr[sid + 1]; d++) {
                        int32_t co = V->col_dup_out[d];
                        row_p[co] += (float)vd;
                        if (csum) csum[co] += vd;
                    }
                }
            }
        } else {
            for (uint32_t j = 0; j < m; j++) {
                int32_t sid = sids[j];
                uint32_t rx = vals[j];
                if (!V->col_of_stored) {
                    int32_t co = St->L.src_of_stored[sid];
                    double vd = sscm_eval_entry(V, &lut, ro, co, sid, rx);
                    row_p[co] += (float)vd;
                    if (csum) csum[sid] += vd;
                } else if (!V->has_dup_cols) {
                    int32_t co = V->col_of_stored[sid];
                    if (co < 0) continue;
                    double vd = sscm_eval_entry(V, &lut, ro, co, sid, rx);
                    row_p[co] += (float)vd;
                    if (csum) csum[co] += vd;
                } else {
                    for (int64_t d = V->col_dup_ptr[sid]; d < V->col_dup_ptr[sid + 1]; d++) {
                        int32_t co = V->col_dup_out[d];
                        double vd = sscm_eval_entry(V, &lut, ro, co, sid, rx);
                        row_p[co] += (float)vd;
                        if (csum) csum[co] += vd;
                    }
                }
            }
        }
        if (sscm_job_stop_often(sc)) break;
    }

    sscm_tr_cache_free(&cache);
}

/* ---------------------------------------------------------------- 6. CSR, CSC, & Dense Conversions */

static void sscm_csr_cnt_item_tr(void *vctx, int64_t blk, sscm_scratch *sc) {
    sscm_csr_cnt_ctx *ctx = (sscm_csr_cnt_ctx *)vctx;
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
        if (ctx->nz_only && V->eval_mode == SSCM_EVAL_LUT16) sscm_lut_init(&lut, V, ro);
        int row_nz = (!ctx->nz_only) || sscm_row_is_strictly_nonzero_ex(V, ctx->mono, &lut, ro);
        int need_vals = !row_nz;

        const int32_t *sids = NULL;
        const uint32_t *vals = NULL;
        uint32_t m = 0u;
        if (sscm_tr_get_row(&cache, St, sr, V->want_mask, need_vals, share, sc, &sids, &vals, &m) != SSCM_OK) break;

        if (row_nz && !V->col_of_stored) {
            ctx->row_cnt[ro] = (int64_t)m;
            if (sscm_job_stop_often(sc)) break;
            continue;
        }
        int64_t cnt = 0;
        for (uint32_t j = 0; j < m; j++) {
            int32_t sid = sids[j];
            if (!V->col_of_stored) {
                int32_t co = St->L.src_of_stored[sid];
                if (sscm_eval_entry(V, &lut, ro, co, sid, vals[j]) != 0.0) cnt++;
            } else if (!V->has_dup_cols) {
                int32_t co = V->col_of_stored[sid];
                if (co < 0) continue;
                if (row_nz || sscm_eval_entry(V, &lut, ro, co, sid, vals[j]) != 0.0) cnt++;
            } else {
                int64_t d0 = V->col_dup_ptr[sid], d1 = V->col_dup_ptr[sid + 1];
                if (row_nz) cnt += (d1 - d0);
                else {
                    for (int64_t d = d0; d < d1; d++) {
                        int32_t co = V->col_dup_out[d];
                        if (sscm_eval_entry(V, &lut, ro, co, sid, vals[j]) != 0.0) cnt++;
                    }
                }
            }
        }
        ctx->row_cnt[ro] = cnt;
        if (sscm_job_stop_often(sc)) break;
    }

    sscm_tr_cache_free(&cache);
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

    uint32_t *cnt_row = (ctx->pass == 0) ? (ctx->blk_cnt + (size_t)blk * win_w) : NULL;
    int64_t *cur_row = (ctx->pass == 1) ? (ctx->blk_cur + (size_t)blk * win_w) : NULL;
    const unsigned tr_shift = St->L.tile_row_shift;
    const int64_t B = (int64_t)1 << tr_shift;
    const uint32_t tr_mask = (uint32_t)B - 1u;

    /* Direct column-major Tile-Row streaming for CSC!
       Because `pid = (c_loc << tr_shift) | lr` orders `lr = 0..B-1` ascending within each column `c_loc`,
       iterating Tile Rows `ps` sequentially emits row indices `ro = (ps << tr_shift) + lr` in strictly
       ascending canonical CSC order with zero 64-way bucket sorting and selective value extraction! */
    if (!V->st_rows && !St->L.has_row_order && !V->has_dup_cols &&
        ((r0 & (B - 1)) == 0) && (r1 == V->n_out_rows || ((r1 & (B - 1)) == 0))) {
        const int64_t ps0 = r0 >> tr_shift;
        const int64_t ps1 = sscm_calc_n_tile_rows(r1, tr_shift);
        sscm_row_lut luts[64];

        for (int64_t ps = ps0; ps < ps1; ps++) {
            int64_t ro_base = ps << tr_shift;
            int64_t b_cnt = (r1 - ro_base < B) ? (r1 - ro_base) : B;
            sscm_rec R;
            const uint8_t *buf = sscm_rec_open_tr(St, ps, V->want_mask, &R);
            if (R.corrupt) { atomic_claim32(&ctx->err, SSCM_ECORRUPT); return; }
            uint64_t mk = R.tile_mask & V->want_mask;
            if (!mk) continue;

            uint64_t lut_ready = 0ULL;
            for (; mk; mk &= mk - 1ULL) {
                int s = ctz64(mk);
                uint32_t glo = (uint32_t)St->L.tile_col_cuts[s];
                uint32_t U_phys = sscm_tile_cols(St, s) << tr_shift;
                size_t vpos = 0u;
                uint32_t m = sscm_tile(buf, &R, s, U_phys, sc->ids, NULL, sc, &vpos);
                if (R.corrupt) { atomic_claim32(&ctx->err, SSCM_ECORRUPT); return; }
                if (!m) continue;

                uint32_t hits = 0u;
                if (!V->col_of_stored) {
                    const int32_t *SSCM_RESTRICT sos = St->L.src_of_stored;
                    for (uint32_t j = 0; j < m; j++) {
                        uint32_t pid = sc->ids[j];
                        if ((int64_t)(pid & tr_mask) >= b_cnt) continue;
                        int32_t co = sos[glo + (pid >> tr_shift)];
                        if (co >= c_lo && co < c_hi) sc->aux[hits++] = j;
                    }
                } else {
                    const int32_t *SSCM_RESTRICT cos = V->col_of_stored;
                    for (uint32_t j = 0; j < m; j++) {
                        uint32_t pid = sc->ids[j];
                        if ((int64_t)(pid & tr_mask) >= b_cnt) continue;
                        int32_t co = cos[glo + (pid >> tr_shift)];
                        if (co >= c_lo && co < c_hi) sc->aux[hits++] = j;
                    }
                }
                if (!hits) continue;

                sscm_vh H;
                int unpack_all = 0;
                if (need_vals) {
                    size_t vend = sscm_vhdr(buf, vpos, R.tile_end[s], m, &H);
                    if (vend != R.tile_end[s]) { atomic_claim32(&ctx->err, SSCM_ECORRUPT); return; }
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
                    int32_t co = V->col_of_stored ? V->col_of_stored[sid] : St->L.src_of_stored[sid];
                    uint32_t rx = !need_vals ? 1u
                                  : (H.all_ones ? 1u
                                     : (unpack_all ? sc->vals[j] : sscm_value_at_vh(buf, &H, m, j)));
                    if (need_vals && V->eval_mode == SSCM_EVAL_LUT16 && !((lut_ready >> lr) & 1ULL)) {
                        sscm_lut_init(&luts[lr], V, ro);
                        lut_ready |= (1ULL << lr);
                    }
                    if (ctx->pass == 0) {
                        if (!ctx->nz_only || sscm_eval_entry(V, &luts[lr], ro, co, sid, rx) != 0.0) {
                            cnt_row[co - c_lo]++;
                        }
                    } else if (is_raw) {
                        int64_t pos = cur_row[co - c_lo]++;
                        if (ctx->idx_i64) ((int64_t *)ctx->out_indices)[pos] = ro;
                        else ((int32_t *)ctx->out_indices)[pos] = (int32_t)ro;
                        sscm_write_u32(ctx->out_data, ctx->out_kind, pos, rx);
                    } else {
                        double vd = sscm_eval_entry(V, &luts[lr], ro, co, sid, rx);
                        if (ctx->nz_only && vd == 0.0) continue;
                        int64_t pos = cur_row[co - c_lo]++;
                        if (ctx->idx_i64) ((int64_t *)ctx->out_indices)[pos] = ro;
                        else ((int32_t *)ctx->out_indices)[pos] = (int32_t)ro;
                        sscm_write_val(ctx->out_data, ctx->out_kind, pos, vd);
                    }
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
        if (sscm_tr_get_row(&cache, St, sr, V->want_mask, need_vals, share, sc, &sids, &vals, &m) != SSCM_OK) {
            atomic_claim32(&ctx->err, SSCM_ENOMEM);
            break;
        }
        if (cache.corrupt) {
            atomic_claim32(&ctx->err, SSCM_ECORRUPT);
            break;
        }
        if (!m) continue;
        if (need_vals && V->eval_mode == SSCM_EVAL_LUT16) sscm_lut_init(&lut, V, ro);

        for (uint32_t j = 0; j < m; j++) {
            int32_t sid = sids[j];
            uint32_t rx = need_vals ? vals[j] : 1u;
            int64_t d_cnt = 1;
            const int32_t *dup_co = NULL;
            int32_t single_co = 0;
            if (!V->col_of_stored) single_co = St->L.src_of_stored[sid];
            else if (!V->has_dup_cols) { single_co = V->col_of_stored[sid]; if (single_co < 0) continue; }
            else {
                int64_t d0 = V->col_dup_ptr[sid], d1 = V->col_dup_ptr[sid + 1];
                d_cnt = d1 - d0;
                if (d_cnt <= 0) continue;
                dup_co = V->col_dup_out + d0;
            }
            for (int64_t d = 0; d < d_cnt; d++) {
                int32_t co = dup_co ? dup_co[d] : single_co;
                if (co < c_lo || co >= c_hi) continue;
                if (ctx->pass == 0) {
                    if (!ctx->nz_only || sscm_eval_entry(V, &lut, ro, co, sid, rx) != 0.0) {
                        cnt_row[co - c_lo]++;
                    }
                } else if (is_raw) {
                    int64_t pos = cur_row[co - c_lo]++;
                    if (ctx->idx_i64) ((int64_t *)ctx->out_indices)[pos] = ro;
                    else ((int32_t *)ctx->out_indices)[pos] = (int32_t)ro;
                    sscm_write_u32(ctx->out_data, ctx->out_kind, pos, rx);
                } else {
                    double vd = sscm_eval_entry(V, &lut, ro, co, sid, rx);
                    if (ctx->nz_only && vd == 0.0) continue;
                    int64_t pos = cur_row[co - c_lo]++;
                    if (ctx->idx_i64) ((int64_t *)ctx->out_indices)[pos] = ro;
                    else ((int32_t *)ctx->out_indices)[pos] = (int32_t)ro;
                    sscm_write_val(ctx->out_data, ctx->out_kind, pos, vd);
                }
            }
        }
        if (sscm_job_stop_often(sc)) break;
    }

    sscm_tr_cache_free(&cache);
}

static void sscm_dense_item_tr(void *vctx, int64_t blk, sscm_scratch *sc) {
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
    size_t esz = sscm_kind_elem_size(out_kind);

    if (!ctx->col_major) {
        memset((char *)ctx->out + (size_t)(r0 * G_out) * esz, 0, (size_t)((r1 - r0) * G_out) * esz);
    }

    const unsigned tr_shift = St->L.tile_row_shift;
    const int64_t B = (int64_t)1 << tr_shift;
    const uint32_t tr_mask = (uint32_t)B - 1u;

    /* Direct Tile-Row streaming for dense materialization (`X.toarray()` and `X[:, markers].toarray()`)! */
    if (!V->st_rows && !St->L.has_row_order && !V->has_dup_cols &&
        ((r0 & (B - 1)) == 0) && (r1 == N_out || ((r1 & (B - 1)) == 0))) {
        const int64_t ps0 = r0 >> tr_shift;
        const int64_t ps1 = sscm_calc_n_tile_rows(r1, tr_shift);
        sscm_row_lut luts[64];

        for (int64_t ps = ps0; ps < ps1; ps++) {
            int64_t ro_base = ps << tr_shift;
            int64_t b_cnt = (r1 - ro_base < B) ? (r1 - ro_base) : B;
            sscm_rec R;
            const uint8_t *buf = sscm_rec_open_tr(St, ps, V->want_mask, &R);
            uint64_t mk = R.tile_mask & V->want_mask;
            if (!mk) continue;

            uint64_t lut_ready = 0ULL;
            uint16_t tr_codes[64];
            if (V->w1_dict) {
                sscm_svec_get_block64((const sscm_svec *)V->op_vec_codes[0], ro_base, (int)b_cnt, tr_codes);
            }
            for (; mk; mk &= mk - 1ULL) {
                int s = ctz64(mk);
                uint32_t glo = (uint32_t)St->L.tile_col_cuts[s];
                uint32_t U_phys = sscm_tile_cols(St, s) << tr_shift;
                size_t vpos = 0u;
                uint32_t m = sscm_tile(buf, &R, s, U_phys, sc->ids, NULL, sc, &vpos);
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
                sscm_vhdr(buf, vpos, R.tile_end[s], m, &H);
                int unpack_all = 0;
                if (!H.all_ones) {
                    if (!V->col_of_stored || !(hits <= 8u || (uint64_t)hits * 8ULL < (uint64_t)m)) {
                        sscm_values_from_vh(buf, &H, m, sc->vals);
                        unpack_all = 1;
                    }
                }

                uint32_t n_iter = V->col_of_stored ? hits : m;
                if (!is_raw && row_uniform_one && !ctx->col_major && out_kind == SSCM_OK_F32 && !V->col_of_stored) {
                    float *SSCM_RESTRICT out_base = (float *)ctx->out + ro_base * G_out;
                    const int32_t *SSCM_RESTRICT sos = St->L.src_of_stored + glo;
                    if (H.all_ones) {
                        for (uint32_t j = 0; j < m; j++) {
                            uint32_t pid = sc->ids[j];
                            uint32_t lr = pid & tr_mask;
                            if ((int64_t)lr >= b_cnt) continue;
                            float vf = (float)sscm_eval_tr_lut16(luts, &lut_ready, tr_codes, V, ro_base, lr, 1u);
                            out_base[(int64_t)lr * G_out + sos[pid >> tr_shift]] = vf;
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
                            if (!((lut_ready >> lr) & 1ULL)) {
                                sscm_lut_init(&luts[lr], V, ro_base + (int64_t)lr);
                                lut_ready |= (1ULL << lr);
                            }
                            uint64_t miss = need_lr[lr] & ~luts[lr].valid_mask;
                            if (miss) sscm_lut_fill_mask(&luts[lr], V, miss);
                        }
                        for (uint32_t j = 0; j < m; j++) {
                            uint32_t pid = sc->ids[j];
                            uint32_t lr = pid & tr_mask;
                            if ((int64_t)lr >= b_cnt) continue;
                            uint32_t rx = sc->vals[j];
                            float vf = SSCM_LIKELY(rx < 64u) ? (float)luts[lr].lut[rx] : sscm_lut_eval_row_f32(&luts[lr], V, rx);
                            out_base[(int64_t)lr * G_out + sos[pid >> tr_shift]] = vf;
                        }
                    }
                } else if (is_raw || row_uniform_one) {
                    for (uint32_t idx = 0; idx < n_iter; idx++) {
                        uint32_t j = V->col_of_stored ? sc->aux[idx] : idx;
                        uint32_t pid = sc->ids[j];
                        uint32_t lr = pid & tr_mask;
                        if (!V->col_of_stored && (int64_t)lr >= b_cnt) continue;
                        int64_t ro = ro_base + (int64_t)lr;
                        int32_t sid = (int32_t)(glo + (pid >> tr_shift));
                        int32_t co = V->col_of_stored ? V->col_of_stored[sid] : St->L.src_of_stored[sid];
                        uint32_t rx = H.all_ones ? 1u : (unpack_all ? sc->vals[j] : sscm_value_at_vh(buf, &H, m, j));
                        int64_t dst = ctx->col_major ? ((int64_t)co * N_out + ro) : (ro * G_out + (int64_t)co);

                        if (is_raw) {
                            sscm_write_u32(ctx->out, out_kind, dst, rx);
                        } else {
                            double vd = sscm_eval_tr_lut16(luts, &lut_ready, tr_codes, V, ro_base, lr, rx);
                            sscm_write_val(ctx->out, out_kind, dst, vd);
                        }
                    }
                } else {
                    uint8_t c_lr[64];
                    int32_t c_sid[64];
                    uint32_t c_val[64];
                    int64_t c_dst[64];
                    double c_wv[64];
                    unsigned nc = 0u;
                    for (uint32_t idx = 0; idx < n_iter; idx++) {
                        uint32_t j = V->col_of_stored ? sc->aux[idx] : idx;
                        uint32_t pid = sc->ids[j];
                        uint32_t lr = pid & tr_mask;
                        if (!V->col_of_stored && (int64_t)lr >= b_cnt) continue;
                        int64_t ro = ro_base + (int64_t)lr;
                        int32_t sid = (int32_t)(glo + (pid >> tr_shift));
                        int32_t co = V->col_of_stored ? V->col_of_stored[sid] : St->L.src_of_stored[sid];
                        c_lr[nc] = (uint8_t)lr;
                        c_sid[nc] = sid;
                        c_dst[nc] = ctx->col_major ? ((int64_t)co * N_out + ro) : (ro * G_out + (int64_t)co);
                        if (!H.all_ones) c_val[nc] = unpack_all ? sc->vals[j] : sscm_value_at_vh(buf, &H, m, j);
                        if (++nc == 64u) {
                            sscm_eval_tile_inline_chunk_f64(V, ro_base, c_lr, c_sid, H.all_ones ? NULL : c_val, 64u, 1, c_wv);
                            for (unsigned u = 0u; u < 64u; u++) sscm_write_val(ctx->out, out_kind, c_dst[u], c_wv[u]);
                            nc = 0u;
                        }
                    }
                    if (nc > 0u) {
                        sscm_eval_tile_inline_chunk_f64(V, ro_base, c_lr, c_sid, H.all_ones ? NULL : c_val, nc, 1, c_wv);
                        for (unsigned u = 0u; u < nc; u++) sscm_write_val(ctx->out, out_kind, c_dst[u], c_wv[u]);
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
        if (sscm_tr_get_row(&cache, St, sr, V->want_mask, 1, share, sc, &sids, &vals, &m) != SSCM_OK || !m) {
            if (sscm_job_stop_often(sc)) break;
            continue;
        }
        if (V->eval_mode == SSCM_EVAL_LUT16) sscm_lut_init(&lut, V, ro);

        if (row_uniform_one && !ctx->col_major && out_kind == SSCM_OK_F32 && !V->has_dup_cols) {
            float *rptr = (float *)ctx->out + ro * G_out;
            float vchunk_f[64];
            if (!V->col_of_stored) {
                const int32_t *sos = St->L.src_of_stored;
                if (is_raw) {
                    for (uint32_t j = 0; j < m; j++) rptr[sos[sids[j]]] = (float)vals[j];
                } else {
                    for (uint32_t o = 0; o < m; o += 64u) {
                        unsigned e = (m - o < 64u) ? (m - o) : 64u;
                        sscm_eval_lut_chunk_f32(&lut, V, vals + o, vchunk_f, e);
                        for (unsigned j = 0; j < e; j++) rptr[sos[sids[o + j]]] = vchunk_f[j];
                    }
                }
            } else {
                if (is_raw) {
                    for (uint32_t j = 0; j < m; j++) {
                        int32_t co = V->col_of_stored[sids[j]];
                        if (co >= 0) rptr[co] = (float)vals[j];
                    }
                } else {
                    int32_t sel_co[64];
                    uint32_t sel_v[64];
                    unsigned ns = 0u;
                    for (uint32_t j = 0; j < m; j++) {
                        int32_t co = V->col_of_stored[sids[j]];
                        if (co < 0) continue;
                        sel_co[ns] = co;
                        sel_v[ns] = vals[j];
                        if (++ns == 64u) {
                            sscm_eval_lut_chunk_f32(&lut, V, sel_v, vchunk_f, 64u);
                            for (unsigned u = 0; u < 64u; u++) rptr[sel_co[u]] = vchunk_f[u];
                            ns = 0u;
                        }
                    }
                    if (ns > 0u) {
                        sscm_eval_lut_chunk_f32(&lut, V, sel_v, vchunk_f, ns);
                        for (unsigned u = 0; u < ns; u++) rptr[sel_co[u]] = vchunk_f[u];
                    }
                }
            }
        } else if (row_uniform_one && !ctx->col_major && out_kind == SSCM_OK_F64 && !V->has_dup_cols) {
            double *rptr = (double *)ctx->out + ro * G_out;
            double vchunk_d[64];
            if (!V->col_of_stored) {
                const int32_t *sos = St->L.src_of_stored;
                if (is_raw) {
                    for (uint32_t j = 0; j < m; j++) rptr[sos[sids[j]]] = (double)vals[j];
                } else {
                    for (uint32_t o = 0; o < m; o += 64u) {
                        unsigned e = (m - o < 64u) ? (m - o) : 64u;
                        sscm_eval_lut_chunk_f64(&lut, V, vals + o, vchunk_d, e);
                        for (unsigned j = 0; j < e; j++) rptr[sos[sids[o + j]]] = vchunk_d[j];
                    }
                }
            } else {
                if (is_raw) {
                    for (uint32_t j = 0; j < m; j++) {
                        int32_t co = V->col_of_stored[sids[j]];
                        if (co >= 0) rptr[co] = (double)vals[j];
                    }
                } else {
                    int32_t sel_co[64];
                    uint32_t sel_v[64];
                    unsigned ns = 0u;
                    for (uint32_t j = 0; j < m; j++) {
                        int32_t co = V->col_of_stored[sids[j]];
                        if (co < 0) continue;
                        sel_co[ns] = co;
                        sel_v[ns] = vals[j];
                        if (++ns == 64u) {
                            sscm_eval_lut_chunk_f64(&lut, V, sel_v, vchunk_d, 64u);
                            for (unsigned u = 0; u < 64u; u++) rptr[sel_co[u]] = vchunk_d[u];
                            ns = 0u;
                        }
                    }
                    if (ns > 0u) {
                        sscm_eval_lut_chunk_f64(&lut, V, sel_v, vchunk_d, ns);
                        for (unsigned u = 0; u < ns; u++) rptr[sel_co[u]] = vchunk_d[u];
                    }
                }
            }
        } else {
            for (uint32_t j = 0; j < m; j++) {
                int32_t sid = sids[j];
                uint32_t rx = vals[j];
                int64_t d_cnt = 1;
                const int32_t *dup_co = NULL;
                int32_t single_co = 0;
                if (!V->col_of_stored) single_co = St->L.src_of_stored[sid];
                else if (!V->has_dup_cols) { single_co = V->col_of_stored[sid]; if (single_co < 0) continue; }
                else {
                    int64_t d0 = V->col_dup_ptr[sid], d1 = V->col_dup_ptr[sid + 1];
                    d_cnt = d1 - d0;
                    if (d_cnt <= 0) continue;
                    dup_co = V->col_dup_out + d0;
                }
                for (int64_t d = 0; d < d_cnt; d++) {
                    int32_t co = dup_co ? dup_co[d] : single_co;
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

/* ---------------------------------------------------------------- 7. Wilcoxon Row Pass */

static void sscm_wcx_row_pass_tr(sscm_wcx_ctx *ctx, int64_t blk, sscm_scratch *sc) {
    const sscm_store *St = ctx->St;
    const sscm_view *V = ctx->V;
    const unsigned tr_shift = St->L.tile_row_shift;
    const int32_t c_lo = ctx->c_lo;
    const int32_t c_hi = c_lo + ctx->M_win;
    const size_t M = (size_t)ctx->M_win;
    const int64_t r0 = blk * ctx->block_rows;
    const int64_t r1 = (r0 + ctx->block_rows < V->n_out_rows) ? (r0 + ctx->block_rows) : V->n_out_rows;
    const int row_const_one = (!V->c_post && (V->eval_mode == SSCM_EVAL_RAW || V->eval_mode == SSCM_EVAL_LUT16));

    uint32_t *cnt = (ctx->pass == 0) ? (ctx->blk_cnt + (size_t)blk * M) : NULL;
    int64_t *cur = (ctx->pass == 1) ? (ctx->blk_cur + (size_t)blk * M) : NULL;
    sscm_row_lut lut = {0};
    sscm_tr_cache cache;
    sscm_tr_cache_init(&cache);

    for (int64_t ro = r0; ro < r1; ro++) {
        int32_t g = ctx->group_id[ro];
        if (g >= ctx->K) g = -1;
        if (ctx->ref_group >= 0 && g < 0) continue;

        int64_t sr = sscm_view_stored_row(St, V, ro);
        if (V->eval_mode == SSCM_EVAL_LUT16) sscm_lut_init(&lut, V, ro);
        int pos_only = (ctx->by_sid && ctx->pass == 0 && sscm_row_is_strictly_nonzero_ex(V, ctx->mono, &lut, ro));

        int share = 0;
        for (int64_t nxt = ro + 1; nxt < r1; nxt++) {
            int32_t ng = ctx->group_id[nxt];
            if (ng >= ctx->K) ng = -1;
            if (ctx->ref_group >= 0 && ng < 0) continue;
            share = ((sscm_view_stored_row(St, V, nxt) >> tr_shift) == (sr >> tr_shift));
            break;
        }

        const int32_t *sids = NULL;
        const uint32_t *vals = NULL;
        uint32_t m = 0u;
        if (sscm_tr_get_row(&cache, St, sr, ctx->win_want_mask, !pos_only, share, sc, &sids, &vals, &m) != SSCM_OK) {
            atomic_claim32(&ctx->err, SSCM_ENOMEM);
            break;
        }
        if (!m) continue;

        if (pos_only) {
            if (!V->col_of_stored) {
                for (uint32_t j = 0; j < m; j++) {
                    int32_t sid = sids[j];
                    if (sid >= c_lo && sid < c_hi) cnt[sid - c_lo]++;
                }
            } else {
                for (uint32_t j = 0; j < m; j++) {
                    int32_t sid = sids[j];
                    if (sid >= c_lo && sid < c_hi && V->col_of_stored[sid] >= 0) cnt[sid - c_lo]++;
                }
            }
            if (sscm_job_stop_often(sc)) break;
            continue;
        }

        double y1 = 0.0;
        uint64_t key1 = 0ULL;
        if (row_const_one) {
            y1 = (V->eval_mode == SSCM_EVAL_RAW) ? sscm_finish_vt(V, 1.0) : sscm_lut_eval_row(&lut, V, 1u);
            if (ctx->pass == 1 && y1 != 0.0) key1 = sscm_f64_order_key(y1);
        }

        for (uint32_t j = 0; j < m; j++) {
            int32_t sid = sids[j];
            uint32_t rx = vals[j];
            if (ctx->by_sid) {
                if (sid < c_lo || sid >= c_hi) continue;
                int32_t co = V->col_of_stored ? V->col_of_stored[sid] : St->L.src_of_stored[sid];
                if (co < 0) continue;
                if (row_const_one && rx == 1u) {
                    if (y1 == 0.0) continue;
                    if (ctx->pass == 0) cnt[sid - c_lo]++;
                    else {
                        int64_t pos = cur[sid - c_lo]++;
                        ctx->entries[pos].key = key1;
                        ctx->entries[pos].grp = g;
                        ctx->entries[pos].pad = 0;
                    }
                    continue;
                }
                double y = sscm_eval_entry(V, &lut, ro, co, sid, rx);
                if (y == 0.0) continue;
                if (ctx->pass == 0) cnt[sid - c_lo]++;
                else {
                    int64_t pos = cur[sid - c_lo]++;
                    ctx->entries[pos].key = sscm_f64_order_key(y);
                    ctx->entries[pos].grp = g;
                    ctx->entries[pos].pad = 0;
                }
                continue;
            }
            int64_t d_cnt = 1;
            const int32_t *dup_co = NULL;
            int32_t single_co = 0;
            if (!V->col_of_stored) single_co = St->L.src_of_stored[sid];
            else if (!V->has_dup_cols) { single_co = V->col_of_stored[sid]; if (single_co < 0) continue; }
            else {
                int64_t d0 = V->col_dup_ptr[sid], d1 = V->col_dup_ptr[sid + 1];
                d_cnt = d1 - d0;
                if (d_cnt <= 0) continue;
                dup_co = V->col_dup_out + d0;
            }
            for (int64_t d = 0; d < d_cnt; d++) {
                int32_t co = dup_co ? dup_co[d] : single_co;
                if (co < c_lo || co >= c_hi) continue;
                double y = sscm_eval_entry(V, &lut, ro, co, sid, rx);
                if (y == 0.0) continue;
                if (ctx->pass == 0) cnt[co - c_lo]++;
                else {
                    int64_t pos = cur[co - c_lo]++;
                    ctx->entries[pos].key = sscm_f64_order_key(y);
                    ctx->entries[pos].grp = g;
                    ctx->entries[pos].pad = 0;
                }
            }
        }
        if (sscm_job_stop_often(sc)) break;
    }

    sscm_tr_cache_free(&cache);
}

#endif /* SSCM_OPS_ROW_TILES_H */
