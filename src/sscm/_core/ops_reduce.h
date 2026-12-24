/* ops_reduce.h: Raw QC scanner, general/exact reductions, row top-N sums, and grouped aggregations. */
#ifndef SSCM_OPS_REDUCE_H
#define SSCM_OPS_REDUCE_H

#ifndef SSCM_REDUCE_SLOT_MAX_BYTES
#define SSCM_REDUCE_SLOT_MAX_BYTES ((size_t)48 << 20)
#endif

#ifndef SSCM_GR_FORCE_BY_GROUP
#define SSCM_GR_FORCE_BY_GROUP (-1)
#endif

/* ---------------------------------------------------------------- 1. Raw QC & HVG scanner (`sscm_scan_raw`) */

typedef struct {
    const sscm_store *St;
    const uint8_t *col_mask_st; /* [G] in stored-col order, or NULL */
    uint64_t *out_row_mask_sum; /* [N] in logical row order, or NULL */
    int64_t block_rows;
    int use_slot;
    int n_slots;
    uint64_t *slot_gnnz;        /* [n_slots * G] */
    uint64_t *slot_gsum;        /* [n_slots * G] */
    double *slot_gsumsq;        /* [n_slots * G] */
    sscm_mutex merge_mu;
    uint64_t *out_gnnz_st;
    uint64_t *out_gsum_st;
    double *out_gsumsq_st;
    atomic_i32 err;
} sscm_scan_raw_ctx;

static void sscm_scan_raw_item(void *vctx, int64_t blk, sscm_scratch *sc) {
    sscm_scan_raw_ctx *ctx = (sscm_scan_raw_ctx *)vctx;
    const sscm_store *St = ctx->St;
    const int32_t G = St->L.n_cols;
    const int64_t r0 = blk * ctx->block_rows;
    const int64_t r1 = (r0 + ctx->block_rows < St->n_rows) ? (r0 + ctx->block_rows) : St->n_rows;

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

    for (int64_t sr = r0; sr < r1; sr++) {
        int64_t lr = sscm_row_of_stored_at(St, sr);
        uint64_t msum = 0ULL;
        sscm_rec R;
        const uint8_t *buf = sscm_rec_open(St, sr, &R);
        for (uint64_t mk = R.tile_mask; mk; mk &= mk - 1ULL) {
            int s = ctz64(mk);
            uint32_t glo = (uint32_t)St->L.col_cuts[s];
            uint32_t U = sscm_tile_width(St, s);
            uint32_t m = sscm_tile(buf, &R, s, U, sc->ids, sc->vals, sc, NULL);
            for (uint32_t j = 0; j < m; j++) {
                uint32_t sid = glo + sc->ids[j];
                uint32_t v = sc->vals[j];
                if (gnnz) gnnz[sid]++;
                if (gsum) gsum[sid] += v;
                if (gsumsq) {
                    double vd = (double)v;
                    gsumsq[sid] += vd * vd;
                }
                if (ctx->col_mask_st && ctx->col_mask_st[sid]) msum += v;
            }
        }
        if (ctx->out_row_mask_sum) ctx->out_row_mask_sum[lr] = msum;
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

SSCM_UNUSED static int sscm_scan_raw(
    const sscm_store *St,
    const uint8_t *col_mask_src, /* [G] in source-col order, or NULL */
    int nthreads,
    uint64_t *out_gnnz_src,      /* [G] in source-col order, or NULL */
    uint64_t *out_gsum_src,      /* [G] in source-col order, or NULL */
    double *out_gsumsq_src,      /* [G] in source-col order, or NULL */
    uint64_t *out_row_mask_sum   /* [N] in logical row order, or NULL */
) {
    const int32_t G = St->L.n_cols;
    const int64_t N = St->n_rows;
    if (out_gnnz_src && G > 0) memset(out_gnnz_src, 0, sizeof(uint64_t) * (size_t)G);
    if (out_gsum_src && G > 0) memset(out_gsum_src, 0, sizeof(uint64_t) * (size_t)G);
    if (out_gsumsq_src && G > 0) memset(out_gsumsq_src, 0, sizeof(double) * (size_t)G);
    if (out_row_mask_sum && N > 0) memset(out_row_mask_sum, 0, sizeof(uint64_t) * (size_t)N);
    if (N == 0 || G == 0 || St->total_nnz == 0ULL) return SSCM_OK;

    int nt = nthreads < 1 ? 1 : (nthreads > SSCM_MAXT ? SSCM_MAXT : nthreads);
    int n_slots = nt + 2;
    int n_arrs = (out_gnnz_src != NULL) + (out_gsum_src != NULL) + (out_gsumsq_src != NULL);

    uint8_t *mask_st = NULL;
    if (col_mask_src) {
        mask_st = (uint8_t *)malloc((size_t)G);
        if (!mask_st) return SSCM_ENOMEM;
        sscm_sos_iter it;
        sscm_sos_iter_init(&it, St, G);
        const int32_t *chunk;
        int32_t sid0, cnt;
        while (sscm_sos_iter_next(&it, &chunk, &sid0, &cnt)) {
            for (int32_t i = 0; i < cnt; i++) mask_st[sid0 + i] = col_mask_src[chunk[i]];
        }
        sscm_sos_iter_free(&it);
    }

    uint64_t *gnnz_st = out_gnnz_src ? (uint64_t *)calloc((size_t)G, sizeof(uint64_t)) : NULL;
    uint64_t *gsum_st = out_gsum_src ? (uint64_t *)calloc((size_t)G, sizeof(uint64_t)) : NULL;
    double *gsumsq_st = out_gsumsq_src ? (double *)calloc((size_t)G, sizeof(double)) : NULL;
    if ((out_gnnz_src && !gnnz_st) || (out_gsum_src && !gsum_st) || (out_gsumsq_src && !gsumsq_st)) {
        free(mask_st); free(gnnz_st); free(gsum_st); free(gsumsq_st);
        return SSCM_ENOMEM;
    }

    int use_slot = (n_arrs > 0 && (size_t)n_slots * (size_t)G * (size_t)n_arrs * 8u <= SSCM_REDUCE_SLOT_MAX_BYTES);
    sscm_scan_raw_ctx ctx = {0};
    ctx.St = St;
    ctx.col_mask_st = mask_st;
    ctx.out_row_mask_sum = out_row_mask_sum;
    ctx.use_slot = use_slot;
    ctx.n_slots = n_slots;
    ctx.out_gnnz_st = gnnz_st;
    ctx.out_gsum_st = gsum_st;
    ctx.out_gsumsq_st = gsumsq_st;
    mutex_init(&ctx.merge_mu);

    size_t extra_bytes = 0u;
    if (use_slot) {
        if (out_gnnz_src) {
            ctx.slot_gnnz = (uint64_t *)calloc((size_t)n_slots * (size_t)G, sizeof(uint64_t));
            if (!ctx.slot_gnnz) {
                mutex_destroy(&ctx.merge_mu);
                free(mask_st); free(gnnz_st); free(gsum_st); free(gsumsq_st);
                return SSCM_ENOMEM;
            }
        }
        if (out_gsum_src) {
            ctx.slot_gsum = (uint64_t *)calloc((size_t)n_slots * (size_t)G, sizeof(uint64_t));
            if (!ctx.slot_gsum) {
                mutex_destroy(&ctx.merge_mu);
                free(ctx.slot_gnnz); free(mask_st); free(gnnz_st); free(gsum_st); free(gsumsq_st);
                return SSCM_ENOMEM;
            }
        }
        if (out_gsumsq_src) {
            ctx.slot_gsumsq = (double *)calloc((size_t)n_slots * (size_t)G, sizeof(double));
            if (!ctx.slot_gsumsq) {
                mutex_destroy(&ctx.merge_mu);
                free(ctx.slot_gnnz); free(ctx.slot_gsum); free(mask_st);
                free(gnnz_st); free(gsum_st); free(gsumsq_st);
                return SSCM_ENOMEM;
            }
        }
    } else if (n_arrs > 0) {
        size_t bg64 = (((size_t)G * sizeof(uint64_t)) + 63u) & ~(size_t)63u;
        extra_bytes = (size_t)n_arrs * bg64;
    }

    const int64_t n_iter = St->L.tile_height_shift ? St->grid_rows : N;
    int64_t block_rows = SSCM_ROW_GROUP;
    if (use_slot && n_iter / block_rows < (int64_t)nt * 2) {
        block_rows = n_iter / ((int64_t)nt * 4);
        if (block_rows < 64) block_rows = 64;
    }
    ctx.block_rows = block_rows;
    int64_t n_blocks = (n_iter + block_rows - 1) / block_rows;

    sscm_scratch_spec spec = {sscm_tile_buf_len(St), extra_bytes};
    int rc = St->L.tile_height_shift
                 ? sscm_parallel_for(n_blocks, nt, sscm_scan_raw_item_tr, &ctx, &spec)
                 : sscm_parallel_for(n_blocks, nt, sscm_scan_raw_item, &ctx, &spec);
    int err = atomic_get32(&ctx.err);
    if (rc == 0 && err != 0) rc = err;
    if (rc == 0) {
        if (use_slot) {
            for (int s = 0; s < n_slots; s++) {
                size_t base = (size_t)s * (size_t)G;
                if (ctx.slot_gnnz) for (int32_t g = 0; g < G; g++) gnnz_st[g] += ctx.slot_gnnz[base + g];
                if (ctx.slot_gsum) for (int32_t g = 0; g < G; g++) gsum_st[g] += ctx.slot_gsum[base + g];
                if (ctx.slot_gsumsq) for (int32_t g = 0; g < G; g++) gsumsq_st[g] += ctx.slot_gsumsq[base + g];
            }
        }
        if (n_arrs > 0) {
            sscm_sos_iter it;
            sscm_sos_iter_init(&it, St, G);
            const int32_t *chunk;
            int32_t sid0, cnt;
            while (sscm_sos_iter_next(&it, &chunk, &sid0, &cnt)) {
                for (int32_t i = 0; i < cnt; i++) {
                    int32_t sid = sid0 + i;
                    int32_t src = chunk[i];
                    if (out_gnnz_src) out_gnnz_src[src] = gnnz_st[sid];
                    if (out_gsum_src) out_gsum_src[src] = gsum_st[sid];
                    if (out_gsumsq_src) out_gsumsq_src[src] = gsumsq_st[sid];
                }
            }
            sscm_sos_iter_free(&it);
        }
    }

    mutex_destroy(&ctx.merge_mu);
    free(ctx.slot_gnnz);
    free(ctx.slot_gsum);
    free(ctx.slot_gsumsq);
    free(mask_st);
    free(gnnz_st);
    free(gsum_st);
    free(gsumsq_st);
    return rc;
}

/* ---------------------------------------------------------------- 2. General & Exact Reductions (`sscm_reduce`, `sscm_reduce_u64`) */

typedef struct {
    const sscm_store *St;
    const sscm_view *V;
    int nz_only;
    int64_t block_rows;
    double *row_sum;
    double *row_sumsq;
    int64_t *row_nnz;
    double *row_min;
    double *row_max;
    int want_col;
    int use_slot_col;
    int n_slots;
    double *slot_csum;
    double *slot_csumsq;
    int64_t *slot_cnnz;
    int64_t *slot_ccnt; /* structural count per output col for implicit-zero min/max check */
    double *slot_cmin;
    double *slot_cmax;
    sscm_mutex col_mu;
    double *col_sum;
    double *col_sumsq;
    int64_t *col_nnz;
    int64_t *col_cnt;
    double *col_min;
    double *col_max;
    atomic_i32 err;
} sscm_reduce_ctx;

static inline void sscm_accum_col_entry(
    double v, int32_t co, int nz_only,
    double *csum, double *csumsq, int64_t *cnnz, int64_t *ccnt, double *cmin, double *cmax
) {
    if (csum) csum[co] += v;
    if (csumsq) csumsq[co] += v * v;
    if (cnnz && (!nz_only || v != 0.0)) cnnz[co]++;
    if (ccnt) ccnt[co]++;
    if (cmin && v < cmin[co]) cmin[co] = v;
    if (cmax && v > cmax[co]) cmax[co] = v;
}

static void sscm_reduce_item(void *vctx, int64_t blk, sscm_scratch *sc) {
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
    const int fast_col_mv = (!want_row && ctx->want_col &&
                             !V->col_of_stored && !ctx->col_min && !ctx->col_max && !ctx->col_cnt &&
                             !V->c_post &&
                             (csum != NULL || csumsq != NULL || cnnz != NULL));

    if (fast_col_mv) {
        /* 64-row tile-tiled + `all_ones` / `gt1` algebraic factoring + adaptive register/SIMD evaluation */
#ifndef SSCM_KMC
#define SSCM_KMC 64
#endif
        const int is_inline = (V->eval_mode == SSCM_EVAL_INLINE);
        const int is_raw_mv = (V->eval_mode == SSCM_EVAL_RAW);
        sscm_rec Rs[SSCM_KMC] = {0};
        const uint8_t *bufs[SSCM_KMC] = {0};
        SSCM_DECL_ROW_LUTS_KMC(luts);
        double w1_arr[SSCM_KMC] = {0.0};
        uint32_t vv[64];
        uint8_t gpos[64];
        double wv_arr[64];

        for (int64_t cb0 = r0; cb0 < r1; cb0 += SSCM_KMC) {
            int nb = (int)((r1 - cb0 < SSCM_KMC) ? (r1 - cb0) : SSCM_KMC);
            uint64_t any_mask = 0ULL;
            uint16_t blk_codes[SSCM_KMC];
            if (V->w1_dict && !is_raw_mv && !is_inline) {
                sscm_svec_get_block64((const sscm_svec *)V->op_vec_codes[0], cb0, nb, blk_codes);
            }
            for (int bi = 0; bi < nb; bi++) {
                int64_t ro = cb0 + bi;
                int64_t sr = sscm_view_stored_row(St, V, ro);
                bufs[bi] = sscm_rec_open_mask(St, sr, V->want_mask, &Rs[bi]);
                uint64_t rmk = Rs[bi].tile_mask & V->want_mask;
                any_mask |= rmk;
                if (is_raw_mv) {
                    w1_arr[bi] = 1.0;
                } else if (rmk && !is_inline) {
                    sscm_row_lut *lp = SSCM_LUT_AT(luts, bi);
                    if (SSCM_LIKELY(V->w1_dict != NULL)) {
                        sscm_lut_init_from_w1_code(lp, V, ro, blk_codes[bi]);
                    } else {
                        sscm_lut_init(lp, V, ro);
                    }
                    w1_arr[bi] = lp->w1;
                } else {
                    w1_arr[bi] = 0.0;
                }
            }
            if (!any_mask) continue;

            for (uint64_t smk = any_mask; smk; smk &= smk - 1ULL) {
                int s = ctz64(smk);
                uint32_t glo = (uint32_t)St->L.col_cuts[s];
                uint32_t U = sscm_tile_width(St, s);
                for (int bi = 0; bi < nb; bi++) {
                    if (!((Rs[bi].tile_mask >> s) & 1ULL)) continue;
                    size_t vpos = 0u;
                    uint32_t m = sscm_tile(bufs[bi], &Rs[bi], s, U, sc->ids, NULL, sc, &vpos);
                    if (!m) continue;
                    sscm_vh H;
                    sscm_vhdr(bufs[bi], vpos, Rs[bi].tile_end[s], m, &H);

                    if (is_inline) {
                        int64_t ro = cb0 + bi;
                        if (!H.all_ones) sscm_values_from_vh(bufs[bi], &H, m, sc->vals);
                        for (uint32_t o = 0; o < m; o += 64u) {
                            unsigned e = (m - o < 64u) ? (m - o) : 64u;
                            const uint32_t *id = sc->ids + o;
                            const uint32_t *vc = H.all_ones ? NULL : (sc->vals + o);
                            sscm_eval_seg_chunk_f64(V, NULL, ro, glo, id, vc, e, 0, wv_arr);
                            if (csum && csumsq && !cnnz) {
                                for (unsigned j = 0; j < e; j++) {
                                    uint32_t sid = glo + id[j];
                                    double wv = wv_arr[j];
                                    csum[sid] += wv;
                                    csumsq[sid] += wv * wv;
                                }
                            } else {
                                for (unsigned j = 0; j < e; j++) {
                                    uint32_t sid = glo + id[j];
                                    double wv = wv_arr[j];
                                    if (csum) csum[sid] += wv;
                                    if (csumsq) csumsq[sid] += wv * wv;
                                    if (cnnz && (!ctx->nz_only || wv != 0.0)) cnnz[sid]++;
                                }
                            }
                        }
                        continue;
                    }

                    double w1 = w1_arr[bi];
                    double w1_sq = w1 * w1;
                    int nz1 = (!ctx->nz_only || w1 != 0.0);

                    if (H.all_ones) {
                        if (csum && csumsq && !cnnz) {
                            for (uint32_t j = 0; j < m; j++) {
                                uint32_t sid = glo + sc->ids[j];
                                csum[sid] += w1;
                                csumsq[sid] += w1_sq;
                            }
                        } else {
                            for (uint32_t j = 0; j < m; j++) {
                                uint32_t sid = glo + sc->ids[j];
                                if (csum) csum[sid] += w1;
                                if (csumsq) csumsq[sid] += w1_sq;
                                if (cnnz && nz1) cnnz[sid]++;
                            }
                        }
                        continue;
                    }

                    uint32_t rk = 0u, ov_cur = 0u, next_ov_idx = ~0u, next_ov_val = 0u;
                    if (H.n_ovf && H.ovf_mode == 0u) next_ov_idx = sscm_ovf_read(bufs[bi], &H, 0u, m, &next_ov_val);

                    for (uint32_t o = 0; o < m; o += 64u) {
                        unsigned e = (m - o < 64u) ? (m - o) : 64u;
                        const uint32_t *id = sc->ids + o;
                        uint64_t gt1 = sscm_vchunk_gt1(bufs[bi], &H, m, o, e, &rk, &ov_cur, &next_ov_idx, &next_ov_val, vv);
                        if (gt1 == 0ULL) {
                            if (csum && csumsq && !cnnz) {
                                for (unsigned j = 0; j < e; j++) {
                                    uint32_t sid = glo + id[j];
                                    csum[sid] += w1;
                                    csumsq[sid] += w1_sq;
                                }
                            } else {
                                for (unsigned j = 0; j < e; j++) {
                                    uint32_t sid = glo + id[j];
                                    if (csum) csum[sid] += w1;
                                    if (csumsq) csumsq[sid] += w1_sq;
                                    if (cnnz && nz1) cnnz[sid]++;
                                }
                            }
                        } else {
                            uint64_t eq = (~gt1) & sscm_lowmask(e);
                            if (csum && csumsq && !cnnz) {
                                for (; eq; eq &= eq - 1ULL) {
                                    uint32_t sid = glo + id[(unsigned)ctz64(eq)];
                                    csum[sid] += w1;
                                    csumsq[sid] += w1_sq;
                                }
                                if (is_raw_mv) {
                                    for (; gt1; gt1 &= gt1 - 1ULL) {
                                        unsigned u = (unsigned)ctz64(gt1);
                                        uint32_t sid = glo + id[u];
                                        double wv = (double)vv[u];
                                        csum[sid] += wv;
                                        csumsq[sid] += wv * wv;
                                    }
                                } else {
                                    sscm_row_lut *lp = SSCM_LUT_AT(luts, bi);
                                    uint64_t cold = gt1;
                                    if (!lp->has_hi) {
                                        uint64_t vm = lp->valid_mask;
                                        const double *SSCM_RESTRICT tbl = lp->lut;
                                        cold = 0ULL;
                                        for (uint64_t w = gt1; w; w &= w - 1ULL) {
                                            unsigned u = (unsigned)ctz64(w);
                                            uint32_t x = vv[u];
                                            if (SSCM_LIKELY(x < 64u && ((vm >> x) & 1ULL))) {
                                                uint32_t sid = glo + id[u];
                                                double wv = tbl[x];
                                                csum[sid] += wv;
                                                csumsq[sid] += wv * wv;
                                            } else {
                                                cold |= (1ULL << u);
                                            }
                                        }
                                    }
                                    if (cold) {
                                        unsigned ng = sscm_eval_gt1_f64(lp, V, cold, e, vv, gpos, wv_arr);
                                        for (unsigned gi = 0; gi < ng; gi++) {
                                            uint32_t sid = glo + id[gpos[gi]];
                                            double wv = wv_arr[gi];
                                            csum[sid] += wv;
                                            csumsq[sid] += wv * wv;
                                        }
                                    }
                                }
                            } else {
                                for (; eq; eq &= eq - 1ULL) {
                                    uint32_t sid = glo + id[(unsigned)ctz64(eq)];
                                    if (csum) csum[sid] += w1;
                                    if (csumsq) csumsq[sid] += w1_sq;
                                    if (cnnz && nz1) cnnz[sid]++;
                                }
                                if (is_raw_mv) {
                                    for (; gt1; gt1 &= gt1 - 1ULL) {
                                        unsigned u = (unsigned)ctz64(gt1);
                                        uint32_t sid = glo + id[u];
                                        double wv = (double)vv[u];
                                        if (csum) csum[sid] += wv;
                                        if (csumsq) csumsq[sid] += wv * wv;
                                        if (cnnz && (!ctx->nz_only || wv != 0.0)) cnnz[sid]++;
                                    }
                                } else {
                                    sscm_row_lut *lp = SSCM_LUT_AT(luts, bi);
                                    uint64_t cold = gt1;
                                    if (!lp->has_hi) {
                                        uint64_t vm = lp->valid_mask;
                                        const double *SSCM_RESTRICT tbl = lp->lut;
                                        cold = 0ULL;
                                        for (uint64_t w = gt1; w; w &= w - 1ULL) {
                                            unsigned u = (unsigned)ctz64(w);
                                            uint32_t x = vv[u];
                                            if (SSCM_LIKELY(x < 64u && ((vm >> x) & 1ULL))) {
                                                uint32_t sid = glo + id[u];
                                                double wv = tbl[x];
                                                if (csum) csum[sid] += wv;
                                                if (csumsq) csumsq[sid] += wv * wv;
                                                if (cnnz && (!ctx->nz_only || wv != 0.0)) cnnz[sid]++;
                                            } else {
                                                cold |= (1ULL << u);
                                            }
                                        }
                                    }
                                    if (cold) {
                                        unsigned ng = sscm_eval_gt1_f64(lp, V, cold, e, vv, gpos, wv_arr);
                                        for (unsigned gi = 0; gi < ng; gi++) {
                                            uint32_t sid = glo + id[gpos[gi]];
                                            double wv = wv_arr[gi];
                                            if (csum) csum[sid] += wv;
                                            if (csumsq) csumsq[sid] += wv * wv;
                                            if (cnnz && (!ctx->nz_only || wv != 0.0)) cnnz[sid]++;
                                        }
                                    }
                                }
                            }
                        }
                    }
                }
            }
            if (sscm_job_stop_often(sc)) return;
        }
        if (!ctx->use_slot_col && sc->extra) {
            mutex_lock(&ctx->col_mu);
            if (csum) for (int64_t c = 0; c < G_out; c++) ctx->col_sum[c] += csum[c];
            if (csumsq) for (int64_t c = 0; c < G_out; c++) ctx->col_sumsq[c] += csumsq[c];
            if (cnnz) for (int64_t c = 0; c < G_out; c++) ctx->col_nnz[c] += cnnz[c];
            mutex_unlock(&ctx->col_mu);
        }
        return;
    }

    const int row_uniform_one = (V->eval_mode != SSCM_EVAL_INLINE && !V->c_post);
    const int is_raw = (V->eval_mode == SSCM_EVAL_RAW);
    sscm_row_lut lut = {0};
    for (int64_t ro = r0; ro < r1; ro++) {
        int64_t sr = sscm_view_stored_row(St, V, ro);
        sscm_rec R;
        const uint8_t *buf = sscm_rec_open_mask(St, sr, V->want_mask, &R);
        uint64_t mk = R.tile_mask & V->want_mask;
        if (mk && V->eval_mode == SSCM_EVAL_LUT) sscm_lut_init(&lut, V, ro);
        double w1 = is_raw ? 1.0 : (mk ? lut.w1 : 0.0);
        double w1_sq = w1 * w1;

        double rsum = 0.0, rsumsq = 0.0;
        int64_t rnnz = 0, rcnt = 0;
        double rmin = INFINITY, rmax = -INFINITY;

        for (; mk; mk &= mk - 1ULL) {
            int s = ctz64(mk);
            uint32_t glo = (uint32_t)St->L.col_cuts[s];
            uint32_t U = sscm_tile_width(St, s);

            if (row_uniform_one) {
                size_t vpos = 0u;
                uint32_t m = sscm_tile(buf, &R, s, U, sc->ids, NULL, sc, &vpos);
                if (!m) continue;
                sscm_vh H;
                sscm_vhdr(buf, vpos, R.tile_end[s], m, &H);

                if (H.all_ones) {
                    if (!V->col_of_stored) {
                        if (!want_row && ctx->want_col) {
                            for (uint32_t j = 0; j < m; j++) {
                                int32_t sid = (int32_t)(glo + sc->ids[j]);
                                sscm_accum_col_entry(w1, sid, ctx->nz_only, csum, csumsq, cnnz, ccnt, cmin, cmax);
                            }
                        } else {
                            rsum += (double)m * w1;
                            if (ctx->row_sumsq) rsumsq += (double)m * w1_sq;
                            if (!ctx->nz_only || w1 != 0.0) rnnz += (int64_t)m;
                            rcnt += (int64_t)m;
                            if (ctx->row_min && w1 < rmin) rmin = w1;
                            if (ctx->row_max && w1 > rmax) rmax = w1;
                            if (ctx->want_col) {
                                for (uint32_t j = 0; j < m; j++) {
                                    int32_t sid = (int32_t)(glo + sc->ids[j]);
                                    sscm_accum_col_entry(w1, sid, ctx->nz_only, csum, csumsq, cnnz, ccnt, cmin, cmax);
                                }
                            }
                        }
                    } else if (!V->has_dup_cols) {
                        int64_t kept = 0;
                        for (uint32_t j = 0; j < m; j++) {
                            int32_t co = V->col_of_stored[glo + sc->ids[j]];
                            if (co < 0) continue;
                            kept++;
                            if (ctx->want_col) sscm_accum_col_entry(w1, co, ctx->nz_only, csum, csumsq, cnnz, ccnt, cmin, cmax);
                        }
                        if (kept > 0) {
                            rsum += (double)kept * w1;
                            if (ctx->row_sumsq) rsumsq += (double)kept * w1_sq;
                            if (!ctx->nz_only || w1 != 0.0) rnnz += kept;
                            rcnt += kept;
                            if (ctx->row_min && w1 < rmin) rmin = w1;
                            if (ctx->row_max && w1 > rmax) rmax = w1;
                        }
                    } else {
                        for (uint32_t j = 0; j < m; j++) {
                            int32_t sid = (int32_t)(glo + sc->ids[j]);
                            int64_t d0 = V->col_dup_ptr[sid], d1 = V->col_dup_ptr[sid + 1];
                            for (int64_t d = d0; d < d1; d++) {
                                int32_t co = V->col_dup_out[d];
                                rsum += w1;
                                if (ctx->row_sumsq) rsumsq += w1_sq;
                                if (!ctx->nz_only || w1 != 0.0) rnnz++;
                                rcnt++;
                                if (ctx->row_min && w1 < rmin) rmin = w1;
                                if (ctx->row_max && w1 > rmax) rmax = w1;
                                if (ctx->want_col) sscm_accum_col_entry(w1, co, ctx->nz_only, csum, csumsq, cnnz, ccnt, cmin, cmax);
                            }
                        }
                    }
                    continue;
                }

                sscm_values_from_vh(buf, &H, m, sc->vals);
                double vchunk[64];
                if (!V->col_of_stored) {
                    if (!want_row && ctx->want_col) {
                        for (uint32_t o = 0; o < m; o += 64u) {
                            unsigned e = (m - o < 64u) ? (m - o) : 64u;
                            if (is_raw) vmath_u32_to_f64(sc->vals + o, vchunk, e);
                            else sscm_eval_lut_chunk_f64(&lut, V, sc->vals + o, vchunk, e);
                            for (unsigned j = 0; j < e; j++) {
                                sscm_accum_col_entry(vchunk[j], (int32_t)(glo + sc->ids[o + j]), ctx->nz_only, csum, csumsq, cnnz, ccnt, cmin, cmax);
                            }
                        }
                    } else {
                        for (uint32_t o = 0; o < m; o += 64u) {
                            unsigned e = (m - o < 64u) ? (m - o) : 64u;
                            if (is_raw) vmath_u32_to_f64(sc->vals + o, vchunk, e);
                            else sscm_eval_lut_chunk_f64(&lut, V, sc->vals + o, vchunk, e);
                            for (unsigned j = 0; j < e; j++) {
                                int32_t sid = (int32_t)(glo + sc->ids[o + j]);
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
                    const int32_t *SSCM_RESTRICT cos = V->col_of_stored;
                    int32_t sel_co[64];
                    uint32_t sel_v[64];
                    unsigned ns = 0u;
                    for (uint32_t j = 0; j < m; j++) {
                        int32_t co = cos[glo + sc->ids[j]];
                        if (co < 0) continue;
                        sel_co[ns] = co;
                        sel_v[ns] = sc->vals[j];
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
                        int32_t sid = (int32_t)(glo + sc->ids[j]);
                        int64_t d0 = V->col_dup_ptr[sid], d1 = V->col_dup_ptr[sid + 1];
                        uint32_t rx = sc->vals[j];
                        double v = (rx == 1u) ? w1 : (is_raw ? (double)rx : sscm_lut_eval_row(&lut, V, rx));
                        for (int64_t d = d0; d < d1; d++) {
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
                continue;
            }

            if (!V->has_dup_cols) {
                size_t vpos = 0u;
                uint32_t m = sscm_tile(buf, &R, s, U, sc->ids, NULL, sc, &vpos);
                if (!m) continue;
                sscm_vh H;
                sscm_vhdr(buf, vpos, R.tile_end[s], m, &H);
                if (!H.all_ones) sscm_values_from_vh(buf, &H, m, sc->vals);
                double vchunk[64];
                if (!V->col_of_stored) {
                    for (uint32_t o = 0; o < m; o += 64u) {
                        unsigned e = (m - o < 64u) ? (m - o) : 64u;
                        const uint32_t *id = sc->ids + o;
                        const uint32_t *vc = H.all_ones ? NULL : (sc->vals + o);
                        sscm_eval_seg_chunk_f64(V, &lut, ro, glo, id, vc, e, 1, vchunk);
                        if (!want_row && ctx->want_col) {
                            for (unsigned j = 0; j < e; j++) {
                                sscm_accum_col_entry(vchunk[j], (int32_t)(glo + id[j]), ctx->nz_only, csum, csumsq, cnnz, ccnt, cmin, cmax);
                            }
                        } else {
                            for (unsigned j = 0; j < e; j++) {
                                int32_t sid = (int32_t)(glo + id[j]);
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
                } else {
                    const int32_t *SSCM_RESTRICT cos = V->col_of_stored;
                    int32_t sel_co[64];
                    int32_t sel_sid[64];
                    uint32_t sel_v[64];
                    unsigned ns = 0u;
                    for (uint32_t j = 0; j < m; j++) {
                        int32_t sid = (int32_t)(glo + sc->ids[j]);
                        int32_t co = cos[sid];
                        if (co < 0) continue;
                        sel_co[ns] = co;
                        sel_sid[ns] = sid;
                        if (!H.all_ones) sel_v[ns] = sc->vals[j];
                        if (++ns == 64u) {
                            sscm_eval_sids_chunk_f64(V, &lut, ro, sel_sid, H.all_ones ? NULL : sel_v, 64u, 1, vchunk);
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
                        sscm_eval_sids_chunk_f64(V, &lut, ro, sel_sid, H.all_ones ? NULL : sel_v, ns, 1, vchunk);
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
                }
                continue;
            }

            uint32_t m = sscm_tile(buf, &R, s, U, sc->ids, sc->vals, sc, NULL);

            if (!V->col_of_stored) {
                /* Accumulate in monotonic stored order `sid`; unpermuted once after parallel pass! */
                if (!want_row && ctx->want_col) {
                    for (uint32_t j = 0; j < m; j++) {
                        int32_t sid = (int32_t)(glo + sc->ids[j]);
                        double v = sscm_eval_entry(V, &lut, ro, 0, sid, sc->vals[j]);
                        sscm_accum_col_entry(v, sid, ctx->nz_only, csum, csumsq, cnnz, ccnt, cmin, cmax);
                    }
                } else {
                    for (uint32_t j = 0; j < m; j++) {
                        int32_t sid = (int32_t)(glo + sc->ids[j]);
                        double v = sscm_eval_entry(V, &lut, ro, 0, sid, sc->vals[j]);
                        rsum += v;
                        if (ctx->row_sumsq) rsumsq += v * v;
                        if (!ctx->nz_only || v != 0.0) rnnz++;
                        rcnt++;
                        if (ctx->row_min && v < rmin) rmin = v;
                        if (ctx->row_max && v > rmax) rmax = v;
                        if (ctx->want_col) sscm_accum_col_entry(v, sid, ctx->nz_only, csum, csumsq, cnnz, ccnt, cmin, cmax);
                    }
                }
            } else if (!V->has_dup_cols) {
                for (uint32_t j = 0; j < m; j++) {
                    int32_t sid = (int32_t)(glo + sc->ids[j]);
                    int32_t co = V->col_of_stored[sid];
                    if (co < 0) continue;
                    double v = sscm_eval_entry(V, &lut, ro, co, sid, sc->vals[j]);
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
                    int32_t sid = (int32_t)(glo + sc->ids[j]);
                    int64_t d0 = V->col_dup_ptr[sid], d1 = V->col_dup_ptr[sid + 1];
                    uint32_t raw_x = sc->vals[j];
                    for (int64_t d = d0; d < d1; d++) {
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
        if (sscm_job_stop_often(sc)) return;
    }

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

SSCM_UNUSED static int sscm_reduce(
    const sscm_store *St, const sscm_view *V, int nz_only, int nthreads,
    double *row_sum, double *row_sumsq, int64_t *row_nnz, double *row_min, double *row_max,
    double *col_sum, double *col_sumsq, int64_t *col_nnz, double *col_min, double *col_max
) {
    const int64_t N_out = V->n_out_rows;
    const int64_t G_out = V->n_out_cols;

    if (col_sum && G_out > 0) memset(col_sum, 0, sizeof(double) * (size_t)G_out);
    if (col_sumsq && G_out > 0) memset(col_sumsq, 0, sizeof(double) * (size_t)G_out);
    if (col_nnz && G_out > 0) memset(col_nnz, 0, sizeof(int64_t) * (size_t)G_out);
    if (col_min) {
        double init_v = (N_out > 0) ? 0.0 : INFINITY;
        for (int64_t c = 0; c < G_out; c++) col_min[c] = (N_out > 0) ? INFINITY : init_v;
    }
    if (col_max) {
        double init_v = (N_out > 0) ? 0.0 : -INFINITY;
        for (int64_t c = 0; c < G_out; c++) col_max[c] = (N_out > 0) ? -INFINITY : init_v;
    }

    if (N_out == 0) return SSCM_OK;
    if (G_out == 0 || St->total_nnz == 0ULL || V->want_mask == 0ULL) {
        if (row_sum) memset(row_sum, 0, sizeof(double) * (size_t)N_out);
        if (row_sumsq) memset(row_sumsq, 0, sizeof(double) * (size_t)N_out);
        if (row_nnz) memset(row_nnz, 0, sizeof(int64_t) * (size_t)N_out);
        if (row_min) {
            double v0 = (G_out > 0) ? 0.0 : INFINITY;
            for (int64_t r = 0; r < N_out; r++) row_min[r] = v0;
        }
        if (row_max) {
            double v0 = (G_out > 0) ? 0.0 : -INFINITY;
            for (int64_t r = 0; r < N_out; r++) row_max[r] = v0;
        }
        if (col_min && N_out > 0) for (int64_t c = 0; c < G_out; c++) col_min[c] = 0.0;
        if (col_max && N_out > 0) for (int64_t c = 0; c < G_out; c++) col_max[c] = 0.0;
        return SSCM_OK;
    }

    int want_col = (col_sum || col_sumsq || col_nnz || col_min || col_max);
    int need_ccnt = (col_min || col_max);
    int n_col_arrs = (col_sum != NULL) + (col_sumsq != NULL) + (col_nnz != NULL) + need_ccnt +
                     (col_min != NULL) + (col_max != NULL);

    int nt = nthreads < 1 ? 1 : (nthreads > SSCM_MAXT ? SSCM_MAXT : nthreads);
    int64_t block_rows = 1024;
    if (N_out / block_rows < (int64_t)nt * 2) {
        block_rows = N_out / ((int64_t)nt * 4);
        if (block_rows < 64) block_rows = 64;
    }
    if (St->L.tile_height_shift > 0u) {
        int64_t tr_align = (int64_t)1 << St->L.tile_height_shift;
        block_rows = (block_rows + tr_align - 1) & ~(tr_align - 1);
    }
    int64_t n_blocks = (N_out + block_rows - 1) / block_rows;
    if ((int64_t)nt > n_blocks) nt = (int)(n_blocks > 0 ? n_blocks : 1);
    int n_slots = nt + 2;

    sscm_reduce_ctx ctx = {0};
    ctx.St = St;
    ctx.V = V;
    ctx.nz_only = nz_only;
    ctx.block_rows = block_rows;
    ctx.row_sum = row_sum;
    ctx.row_sumsq = row_sumsq;
    ctx.row_nnz = row_nnz;
    ctx.row_min = row_min;
    ctx.row_max = row_max;
    ctx.want_col = want_col;
    ctx.n_slots = n_slots;
    ctx.col_sum = col_sum;
    ctx.col_sumsq = col_sumsq;
    ctx.col_nnz = col_nnz;
    ctx.col_min = col_min;
    ctx.col_max = col_max;
    mutex_init(&ctx.col_mu);

    if (need_ccnt) {
        ctx.col_cnt = (int64_t *)calloc((size_t)G_out, sizeof(int64_t));
        if (!ctx.col_cnt) {
            mutex_destroy(&ctx.col_mu);
            return SSCM_ENOMEM;
        }
    }

    void *unperm = NULL;
    size_t extra_bytes = 0u;
    if (want_col) {
        ctx.use_slot_col = ((size_t)n_slots * (size_t)G_out * (size_t)n_col_arrs * 8u <= SSCM_REDUCE_SLOT_MAX_BYTES);
        if (ctx.use_slot_col) {
            size_t tot = (size_t)n_slots * (size_t)G_out;
#ifdef __CPROVER__
#ifndef SSCM_CBMC_COVER_PASS
            __CPROVER_assert(tot <= 24u, "cbmc small-store slot_col tot <= 24");
#endif
            const size_t alloc_tot = 24u;
#else
            const size_t alloc_tot = tot;
#endif
            if (col_sum && !(ctx.slot_csum = (double *)calloc(alloc_tot, sizeof(double)))) goto oom;
            if (col_sumsq && !(ctx.slot_csumsq = (double *)calloc(alloc_tot, sizeof(double)))) goto oom;
            if (col_nnz && !(ctx.slot_cnnz = (int64_t *)calloc(alloc_tot, sizeof(int64_t)))) goto oom;
            if (need_ccnt && !(ctx.slot_ccnt = (int64_t *)calloc(alloc_tot, sizeof(int64_t)))) goto oom;
            if (col_min) {
                if (!(ctx.slot_cmin = (double *)malloc(alloc_tot * sizeof(double)))) goto oom;
                for (size_t i = 0; i < tot; i++) ctx.slot_cmin[i] = INFINITY;
            }
            if (col_max) {
                if (!(ctx.slot_cmax = (double *)malloc(alloc_tot * sizeof(double)))) goto oom;
                for (size_t i = 0; i < tot; i++) ctx.slot_cmax[i] = -INFINITY;
            }
        } else {
            size_t b8 = (((size_t)G_out * 8u) + 63u) & ~(size_t)63u;
            extra_bytes = (size_t)n_col_arrs * b8;
            if (!V->col_of_stored && !(unperm = malloc((size_t)G_out * 8u))) goto oom;
        }
    }

    sscm_scratch_spec spec = {sscm_tile_buf_len(St), extra_bytes};
    int rc = St->L.tile_height_shift
                 ? sscm_parallel_for(n_blocks, nt, sscm_reduce_item_tr, &ctx, &spec)
                 : sscm_parallel_for(n_blocks, nt, sscm_reduce_item, &ctx, &spec);
    int err = atomic_get32(&ctx.err);
    if (rc == 0 && err != 0) rc = err;
    if (rc == 0 && want_col) {
        if (ctx.use_slot_col) {
            for (int s = 1; s < n_slots; s++) {
                size_t b = (size_t)s * (size_t)G_out;
                if (col_sum) for (int64_t c = 0; c < G_out; c++) ctx.slot_csum[c] += ctx.slot_csum[b + c];
                if (col_sumsq) for (int64_t c = 0; c < G_out; c++) ctx.slot_csumsq[c] += ctx.slot_csumsq[b + c];
                if (col_nnz) for (int64_t c = 0; c < G_out; c++) ctx.slot_cnnz[c] += ctx.slot_cnnz[b + c];
                if (need_ccnt) for (int64_t c = 0; c < G_out; c++) ctx.slot_ccnt[c] += ctx.slot_ccnt[b + c];
                if (col_min) for (int64_t c = 0; c < G_out; c++) if (ctx.slot_cmin[b + c] < ctx.slot_cmin[c]) ctx.slot_cmin[c] = ctx.slot_cmin[b + c];
                if (col_max) for (int64_t c = 0; c < G_out; c++) if (ctx.slot_cmax[b + c] > ctx.slot_cmax[c]) ctx.slot_cmax[c] = ctx.slot_cmax[b + c];
            }
#ifndef SSCM_CANARY_BUG_12
            if (need_ccnt) {
                for (int64_t c = 0; c < G_out; c++) {
                    if (ctx.slot_ccnt[c] < N_out) {
                        if (col_min && 0.0 < ctx.slot_cmin[c]) ctx.slot_cmin[c] = 0.0;
                        if (col_max && 0.0 > ctx.slot_cmax[c]) ctx.slot_cmax[c] = 0.0;
                    }
                }
            }
#endif
            if (V->col_of_stored) {
                if (col_sum) memcpy(col_sum, ctx.slot_csum, (size_t)G_out * sizeof(double));
                if (col_sumsq) memcpy(col_sumsq, ctx.slot_csumsq, (size_t)G_out * sizeof(double));
                if (col_nnz) memcpy(col_nnz, ctx.slot_cnnz, (size_t)G_out * sizeof(int64_t));
                if (col_min) memcpy(col_min, ctx.slot_cmin, (size_t)G_out * sizeof(double));
                if (col_max) memcpy(col_max, ctx.slot_cmax, (size_t)G_out * sizeof(double));
            } else {
                sscm_sos_iter it;
                sscm_sos_iter_init(&it, St, (int32_t)G_out);
                const int32_t *s2o;
                int32_t c0, cnt;
                while (sscm_sos_iter_next(&it, &s2o, &c0, &cnt)) {
                    if (col_sum) for (int32_t i = 0; i < cnt; i++) col_sum[s2o[i]] = ctx.slot_csum[c0 + i];
                    if (col_sumsq) for (int32_t i = 0; i < cnt; i++) col_sumsq[s2o[i]] = ctx.slot_csumsq[c0 + i];
                    if (col_nnz) for (int32_t i = 0; i < cnt; i++) col_nnz[s2o[i]] = ctx.slot_cnnz[c0 + i];
                    if (col_min) for (int32_t i = 0; i < cnt; i++) col_min[s2o[i]] = ctx.slot_cmin[c0 + i];
                    if (col_max) for (int32_t i = 0; i < cnt; i++) col_max[s2o[i]] = ctx.slot_cmax[c0 + i];
                }
                sscm_sos_iter_free(&it);
            }
        } else {
#ifndef SSCM_CANARY_BUG_12
            if (need_ccnt) {
                for (int64_t c = 0; c < G_out; c++) {
                    if (ctx.col_cnt[c] < N_out) {
                        if (col_min && 0.0 < col_min[c]) col_min[c] = 0.0;
                        if (col_max && 0.0 > col_max[c]) col_max[c] = 0.0;
                    }
                }
            }
#endif
            if (!V->col_of_stored) {
                #define SSCM_UNPERM_COL(arr, T) do { \
                    memcpy(unperm, (arr), (size_t)G_out * sizeof(T)); \
                    const T *_u = (const T *)unperm; \
                    sscm_sos_iter _it; \
                    sscm_sos_iter_init(&_it, St, (int32_t)G_out); \
                    const int32_t *_s2o; int32_t _c0, _cnt; \
                    while (sscm_sos_iter_next(&_it, &_s2o, &_c0, &_cnt)) { \
                        for (int32_t _i = 0; _i < _cnt; _i++) (arr)[_s2o[_i]] = _u[_c0 + _i]; \
                    } \
                    sscm_sos_iter_free(&_it); \
                } while (0)
                if (col_sum) SSCM_UNPERM_COL(col_sum, double);
                if (col_sumsq) SSCM_UNPERM_COL(col_sumsq, double);
                if (col_nnz) SSCM_UNPERM_COL(col_nnz, int64_t);
                if (col_min) SSCM_UNPERM_COL(col_min, double);
                if (col_max) SSCM_UNPERM_COL(col_max, double);
                #undef SSCM_UNPERM_COL
            }
        }
    }

    mutex_destroy(&ctx.col_mu);
    free(unperm);
    free(ctx.slot_csum);
    free(ctx.slot_csumsq);
    free(ctx.slot_cnnz);
    free(ctx.slot_ccnt);
    free(ctx.slot_cmin);
    free(ctx.slot_cmax);
    free(ctx.col_cnt);
    return rc;

oom:
    mutex_destroy(&ctx.col_mu);
    free(unperm);
    free(ctx.slot_csum);
    free(ctx.slot_csumsq);
    free(ctx.slot_cnnz);
    free(ctx.slot_ccnt);
    free(ctx.slot_cmin);
    free(ctx.slot_cmax);
    free(ctx.col_cnt);
    return SSCM_ENOMEM;
}

/* Exact `uint64` raw count reducer (`V->eval_mode == SSCM_EVAL_RAW`) so counts > 2^53 never lose 1-ULP precision. */
typedef struct {
    const sscm_store *St;
    const sscm_view *V;
    int64_t block_rows;
    uint64_t *row_sum;
    int64_t *row_nnz;
    uint32_t *row_min;
    uint32_t *row_max;
    int want_col;
    int use_slot_col;
    int n_slots;
    uint64_t *slot_csum;
    int64_t *slot_cnnz;
    uint32_t *slot_cmin;
    uint32_t *slot_cmax;
    sscm_mutex col_mu;
    uint64_t *col_sum;
    int64_t *col_nnz;
    uint32_t *col_min;
    uint32_t *col_max;
    atomic_i32 err;
} sscm_reduce_u64_ctx;

static void sscm_reduce_u64_item(void *vctx, int64_t blk, sscm_scratch *sc) {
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

    for (int64_t ro = r0; ro < r1; ro++) {
        int64_t sr = sscm_view_stored_row(St, V, ro);
        /* Fast metadata shortcut when no column subsetting & no column stats needed */
        if (!V->col_of_stored && !ctx->want_col && !ctx->row_min && !ctx->row_max) {
            if (ctx->row_sum) ctx->row_sum[ro] = sscm_grid_row_sum_at(St, sr);
            if (ctx->row_nnz) ctx->row_nnz[ro] = (int64_t)sscm_grid_row_nnz_at(St, sr);
            continue;
        }
        uint64_t rsum = 0ULL;
        int64_t rnnz = 0;
        uint32_t rmin = ~0u, rmax = 0u;

        sscm_rec R;
        const uint8_t *buf = sscm_rec_open_mask(St, sr, V->want_mask, &R);
        uint64_t mk = R.tile_mask & V->want_mask;
        for (; mk; mk &= mk - 1ULL) {
            int s = ctz64(mk);
            uint32_t glo = (uint32_t)St->L.col_cuts[s];
            uint32_t U = sscm_tile_width(St, s);
            uint32_t m = sscm_tile(buf, &R, s, U, sc->ids, sc->vals, sc, NULL);

            if (!V->col_of_stored) {
                for (uint32_t j = 0; j < m; j++) {
                    int32_t sid = (int32_t)(glo + sc->ids[j]);
                    uint32_t v = sc->vals[j];
                    rsum += v; rnnz++;
                    if (v < rmin) rmin = v;
                    if (v > rmax) rmax = v;
                    if (csum) csum[sid] += v;
                    if (cnnz) cnnz[sid]++;
                    if (cmin && v < cmin[sid]) cmin[sid] = v;
                    if (cmax && v > cmax[sid]) cmax[sid] = v;
                }
            } else if (!V->has_dup_cols) {
                for (uint32_t j = 0; j < m; j++) {
                    int32_t sid = (int32_t)(glo + sc->ids[j]);
                    int32_t co = V->col_of_stored[sid];
                    if (co < 0) continue;
                    uint32_t v = sc->vals[j];
                    rsum += v; rnnz++;
                    if (v < rmin) rmin = v;
                    if (v > rmax) rmax = v;
                    if (csum) csum[co] += v;
                    if (cnnz) cnnz[co]++;
                    if (cmin && v < cmin[co]) cmin[co] = v;
                    if (cmax && v > cmax[co]) cmax[co] = v;
                }
            } else {
                for (uint32_t j = 0; j < m; j++) {
                    int32_t sid = (int32_t)(glo + sc->ids[j]);
                    uint32_t v = sc->vals[j];
                    int64_t d0 = V->col_dup_ptr[sid], d1 = V->col_dup_ptr[sid + 1];
                    for (int64_t d = d0; d < d1; d++) {
                        int32_t co = V->col_dup_out[d];
                        rsum += v; rnnz++;
                        if (v < rmin) rmin = v;
                        if (v > rmax) rmax = v;
                        if (csum) csum[co] += v;
                        if (cnnz) cnnz[co]++;
                        if (cmin && v < cmin[co]) cmin[co] = v;
                        if (cmax && v > cmax[co]) cmax[co] = v;
                    }
                }
            }
        }
        if (rnnz < G_out) rmin = 0u;
        if (ctx->row_sum) ctx->row_sum[ro] = rsum;
        if (ctx->row_nnz) ctx->row_nnz[ro] = rnnz;
        if (ctx->row_min) ctx->row_min[ro] = rmin;
        if (ctx->row_max) ctx->row_max[ro] = rmax;
        if (sscm_job_stop_often(sc)) return;
    }

    if (ctx->want_col && !ctx->use_slot_col && sc->extra) {
        mutex_lock(&ctx->col_mu);
        if (csum) for (int64_t c = 0; c < G_out; c++) ctx->col_sum[c] += csum[c];
        if (cnnz) for (int64_t c = 0; c < G_out; c++) ctx->col_nnz[c] += cnnz[c];
        if (cmin) for (int64_t c = 0; c < G_out; c++) if (cmin[c] < ctx->col_min[c]) ctx->col_min[c] = cmin[c];
        if (cmax) for (int64_t c = 0; c < G_out; c++) if (cmax[c] > ctx->col_max[c]) ctx->col_max[c] = cmax[c];
        mutex_unlock(&ctx->col_mu);
    }
}

SSCM_UNUSED static int sscm_reduce_u64(
    const sscm_store *St, const sscm_view *V, int nthreads,
    uint64_t *row_sum, int64_t *row_nnz, uint32_t *row_min, uint32_t *row_max,
    uint64_t *col_sum, int64_t *col_nnz, uint32_t *col_min, uint32_t *col_max
) {
    const int64_t N_out = V->n_out_rows;
    const int64_t G_out = V->n_out_cols;
    if (col_sum && G_out > 0) memset(col_sum, 0, sizeof(uint64_t) * (size_t)G_out);
    if (col_nnz && G_out > 0) memset(col_nnz, 0, sizeof(int64_t) * (size_t)G_out);
    if (col_min && G_out > 0) memset(col_min, 0xFF, sizeof(uint32_t) * (size_t)G_out);
    if (col_max && G_out > 0) memset(col_max, 0, sizeof(uint32_t) * (size_t)G_out);
    if (N_out == 0) return SSCM_OK;
    if (G_out == 0 || St->total_nnz == 0ULL || V->want_mask == 0ULL) {
        if (row_sum) memset(row_sum, 0, sizeof(uint64_t) * (size_t)N_out);
        if (row_nnz) memset(row_nnz, 0, sizeof(int64_t) * (size_t)N_out);
        if (row_min) memset(row_min, 0, sizeof(uint32_t) * (size_t)N_out);
        if (row_max) memset(row_max, 0, sizeof(uint32_t) * (size_t)N_out);
        if (col_min && G_out > 0) memset(col_min, 0, sizeof(uint32_t) * (size_t)G_out);
        return SSCM_OK;
    }

    int need_cnnz = (col_nnz != NULL || col_min != NULL);
    int64_t *tmp_cnnz = (!col_nnz && col_min) ? (int64_t *)calloc((size_t)G_out, sizeof(int64_t)) : col_nnz;
    if (!col_nnz && col_min && !tmp_cnnz) return SSCM_ENOMEM;

    int want_col = (col_sum || need_cnnz || col_max);
    int nt = nthreads < 1 ? 1 : (nthreads > SSCM_MAXT ? SSCM_MAXT : nthreads);
    int64_t block_rows = 1024;
    if (N_out / block_rows < (int64_t)nt * 2) {
        block_rows = N_out / ((int64_t)nt * 4);
        if (block_rows < 64) block_rows = 64;
    }
    if (St->L.tile_height_shift > 0u) {
        int64_t tr_align = (int64_t)1 << St->L.tile_height_shift;
        block_rows = (block_rows + tr_align - 1) & ~(tr_align - 1);
    }
    int64_t n_blocks = (N_out + block_rows - 1) / block_rows;
    if ((int64_t)nt > n_blocks) nt = (int)(n_blocks > 0 ? n_blocks : 1);
    int n_slots = nt + 2;

    sscm_reduce_u64_ctx ctx = {0};
    ctx.St = St;
    ctx.V = V;
    ctx.block_rows = block_rows;
    ctx.row_sum = row_sum;
    ctx.row_nnz = row_nnz;
    ctx.row_min = row_min;
    ctx.row_max = row_max;
    ctx.want_col = want_col;
    ctx.n_slots = n_slots;
    ctx.col_sum = col_sum;
    ctx.col_nnz = tmp_cnnz;
    ctx.col_min = col_min;
    ctx.col_max = col_max;
    mutex_init(&ctx.col_mu);

    void *unperm = NULL;
    size_t extra_bytes = 0u;
    if (want_col) {
        ctx.use_slot_col = ((size_t)n_slots * (size_t)G_out * 24u <= SSCM_REDUCE_SLOT_MAX_BYTES);
        if (ctx.use_slot_col) {
            size_t tot = (size_t)n_slots * (size_t)G_out;
            if (col_sum && !(ctx.slot_csum = (uint64_t *)calloc(tot, sizeof(uint64_t)))) goto oom;
            if (need_cnnz && !(ctx.slot_cnnz = (int64_t *)calloc(tot, sizeof(int64_t)))) goto oom;
            if (col_min) {
                if (!(ctx.slot_cmin = (uint32_t *)malloc(tot * sizeof(uint32_t)))) goto oom;
                memset(ctx.slot_cmin, 0xFF, tot * sizeof(uint32_t));
            }
            if (col_max && !(ctx.slot_cmax = (uint32_t *)calloc(tot, sizeof(uint32_t)))) goto oom;
        } else {
            size_t b8 = (((size_t)G_out * 8u) + 63u) & ~(size_t)63u;
            extra_bytes = 3u * b8;
            if (!V->col_of_stored && !(unperm = malloc((size_t)G_out * 8u))) goto oom;
        }
    }

    sscm_scratch_spec spec = {sscm_tile_buf_len(St), extra_bytes};
    int rc = St->L.tile_height_shift
                 ? sscm_parallel_for(n_blocks, nt, sscm_reduce_u64_item_tr, &ctx, &spec)
                 : sscm_parallel_for(n_blocks, nt, sscm_reduce_u64_item, &ctx, &spec);
    int err = atomic_get32(&ctx.err);
    if (rc == 0 && err != 0) rc = err;
    if (rc == 0 && want_col) {
        if (ctx.use_slot_col) {
            for (int s = 1; s < n_slots; s++) {
                size_t b = (size_t)s * (size_t)G_out;
                if (col_sum) for (int64_t c = 0; c < G_out; c++) ctx.slot_csum[c] += ctx.slot_csum[b + c];
                if (need_cnnz) for (int64_t c = 0; c < G_out; c++) ctx.slot_cnnz[c] += ctx.slot_cnnz[b + c];
                if (col_min) for (int64_t c = 0; c < G_out; c++) if (ctx.slot_cmin[b + c] < ctx.slot_cmin[c]) ctx.slot_cmin[c] = ctx.slot_cmin[b + c];
                if (col_max) for (int64_t c = 0; c < G_out; c++) if (ctx.slot_cmax[b + c] > ctx.slot_cmax[c]) ctx.slot_cmax[c] = ctx.slot_cmax[b + c];
            }
            if (col_min) {
                for (int64_t c = 0; c < G_out; c++) if (ctx.slot_cnnz[c] < N_out) ctx.slot_cmin[c] = 0u;
            }
            if (V->col_of_stored) {
                if (col_sum) memcpy(col_sum, ctx.slot_csum, (size_t)G_out * sizeof(uint64_t));
                if (col_nnz) memcpy(col_nnz, ctx.slot_cnnz, (size_t)G_out * sizeof(int64_t));
                if (col_min) memcpy(col_min, ctx.slot_cmin, (size_t)G_out * sizeof(uint32_t));
                if (col_max) memcpy(col_max, ctx.slot_cmax, (size_t)G_out * sizeof(uint32_t));
            } else {
                sscm_sos_iter it;
                sscm_sos_iter_init(&it, St, (int32_t)G_out);
                const int32_t *s2o;
                int32_t c0, cnt;
                while (sscm_sos_iter_next(&it, &s2o, &c0, &cnt)) {
                    if (col_sum) for (int32_t i = 0; i < cnt; i++) col_sum[s2o[i]] = ctx.slot_csum[c0 + i];
                    if (col_nnz) for (int32_t i = 0; i < cnt; i++) col_nnz[s2o[i]] = ctx.slot_cnnz[c0 + i];
                    if (col_min) for (int32_t i = 0; i < cnt; i++) col_min[s2o[i]] = ctx.slot_cmin[c0 + i];
                    if (col_max) for (int32_t i = 0; i < cnt; i++) col_max[s2o[i]] = ctx.slot_cmax[c0 + i];
                }
                sscm_sos_iter_free(&it);
            }
        } else {
            if (col_min) {
                for (int64_t c = 0; c < G_out; c++) if (tmp_cnnz[c] < N_out) col_min[c] = 0u;
            }
            if (!V->col_of_stored) {
                #define SSCM_UNPERM_U64(arr, T) do { \
                    memcpy(unperm, (arr), (size_t)G_out * sizeof(T)); \
                    const T *_u = (const T *)unperm; \
                    sscm_sos_iter _it; \
                    sscm_sos_iter_init(&_it, St, (int32_t)G_out); \
                    const int32_t *_s2o; int32_t _c0, _cnt; \
                    while (sscm_sos_iter_next(&_it, &_s2o, &_c0, &_cnt)) { \
                        for (int32_t _i = 0; _i < _cnt; _i++) (arr)[_s2o[_i]] = _u[_c0 + _i]; \
                    } \
                    sscm_sos_iter_free(&_it); \
                } while (0)
                if (col_sum) SSCM_UNPERM_U64(col_sum, uint64_t);
                if (col_nnz) SSCM_UNPERM_U64(col_nnz, int64_t);
                if (col_min) SSCM_UNPERM_U64(col_min, uint32_t);
                if (col_max) SSCM_UNPERM_U64(col_max, uint32_t);
                #undef SSCM_UNPERM_U64
            }
        }
    }
    mutex_destroy(&ctx.col_mu);
    free(unperm);
    free(ctx.slot_csum);
    free(ctx.slot_cnnz);
    free(ctx.slot_cmin);
    free(ctx.slot_cmax);
    if (tmp_cnnz != col_nnz) free(tmp_cnnz);
    return rc;

oom:
    mutex_destroy(&ctx.col_mu);
    free(unperm);
    free(ctx.slot_csum);
    free(ctx.slot_cnnz);
    free(ctx.slot_cmin);
    free(ctx.slot_cmax);
    if (tmp_cnnz != col_nnz) free(tmp_cnnz);
    return SSCM_ENOMEM;
}

/* ---------------------------------------------------------------- 3. Row Top-N Sums (`sscm_row_topn`) */

static int sscm_cmp_u32_desc(const void *a, const void *b) {
    uint32_t x = *(const uint32_t *)a, y = *(const uint32_t *)b;
    return (x < y) - (x > y);
}

static int sscm_cmp_f64_desc(const void *a, const void *b) {
    double x = *(const double *)a, y = *(const double *)b;
    return (x < y) - (x > y);
}

static inline void sscm_sort_u32_desc_small(uint32_t *a, size_t n) {
    if (n <= 1u) return;
#ifdef __CPROVER__
#ifndef SSCM_CBMC_COVER_PASS
    __CPROVER_assert(n <= 48u, "cbmc topn u32 <= 48");
#endif
#else
    if (n > 48u) {
        qsort(a, n, sizeof(uint32_t), sscm_cmp_u32_desc);
        return;
    }
#endif
    for (size_t i = 1u; i < n; i++) {
        uint32_t x = a[i];
        size_t j = i;
        while (j > 0u && a[j - 1u] < x) {
            a[j] = a[j - 1u];
            j--;
        }
        a[j] = x;
    }
}

static inline void sscm_sort_f64_desc_small(double *a, size_t n) {
    if (n <= 1u) return;
#ifdef __CPROVER__
#ifndef SSCM_CBMC_COVER_PASS
    __CPROVER_assert(n <= 48u, "cbmc topn f64 <= 48");
#endif
#else
    if (n > 48u) {
        qsort(a, n, sizeof(double), sscm_cmp_f64_desc);
        return;
    }
#endif
    for (size_t i = 1u; i < n; i++) {
        double x = a[i];
        size_t j = i;
        while (j > 0u && a[j - 1u] < x) {
            a[j] = a[j - 1u];
            j--;
        }
        a[j] = x;
    }
}

typedef struct {
    const sscm_store *St;
    const sscm_view *V;
    const int32_t *ns;
    int32_t nn;
    int64_t block_rows;
    double *out; /* [n_out_rows * nn] */
    atomic_i32 err;
} sscm_topn_ctx;

static void sscm_topn_item(void *vctx, int64_t blk, sscm_scratch *sc) {
    sscm_topn_ctx *ctx = (sscm_topn_ctx *)vctx;
    if (atomic_get32(&ctx->err)) return;
    const sscm_store *St = ctx->St;
    const sscm_view *V = ctx->V;
    const int64_t G_out = V->n_out_cols;
    const int32_t nn = ctx->nn;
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
    double *out_base = ctx->out;

    for (int64_t ro = r0; ro < r1; ro++) {
        int64_t sr = sscm_view_stored_row(St, V, ro);
        sscm_rec R;
        const uint8_t *buf = sscm_rec_open_mask(St, sr, V->want_mask, &R);
        uint64_t mk = R.tile_mask & V->want_mask;
        size_t out_off = (size_t)(ro * (int64_t)nn);

        if (mk == 0ULL) {
            for (int32_t q = 0; q < nn; q++) out_base[out_off + (size_t)q] = 0.0;
            continue;
        }

        if (V->eval_mode == SSCM_EVAL_RAW) {
            /* Ultra-fast L1 64-bin count histogram + overflow tail */
            uint32_t hist[64] = {0};
            size_t n_big = 0u;
            for (; mk; mk &= mk - 1ULL) {
                int s = ctz64(mk);
                uint32_t glo = (uint32_t)St->L.col_cuts[s];
                uint32_t U = sscm_tile_width(St, s);
                uint32_t m = sscm_tile(buf, &R, s, U, sc->ids, sc->vals, sc, NULL);
                for (uint32_t j = 0; j < m; j++) {
                    int32_t sid = (int32_t)(glo + sc->ids[j]);
                    int64_t mult = 1;
                    if (V->col_of_stored) {
                        if (!V->has_dup_cols) {
                            if (V->col_of_stored[sid] < 0) continue;
                        } else {
                            mult = V->col_dup_ptr[sid + 1] - V->col_dup_ptr[sid];
                            if (mult <= 0) continue;
                        }
                    }
                    uint32_t v = sc->vals[j];
                    if (v < 64u) {
                        hist[v] += (uint32_t)mult;
                    } else {
#ifdef __CPROVER__
#ifndef SSCM_CBMC_COVER_PASS
                        __CPROVER_assert(n_big + (size_t)mult <= big_cap, "cbmc topn big_cap <= 32");
#endif
#else
                        if (n_big + (size_t)mult > big_cap) {
                            size_t nc = (n_big + (size_t)mult) * 2u + 64u;
                            uint32_t *nb = (uint32_t *)realloc(big_u32, sizeof(uint32_t) * nc);
                            if (!nb) { atomic_claim32(&ctx->err, SSCM_ENOMEM); goto done; }
                            big_u32 = nb;
                            big_cap = nc;
                        }
#endif
                        for (int64_t d = 0; d < mult; d++) big_u32[n_big++] = v;
                    }
                }
            }
            if (n_big > 1u) sscm_sort_u32_desc_small(big_u32, n_big);
            for (int32_t q = 0; q < nn; q++) {
                int64_t need = ctx->ns[q];
                if (need <= 0) { out_base[out_off + (size_t)q] = 0.0; continue; }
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
                out_base[out_off + (size_t)q] = (double)acc;
            }
        } else {
            if (V->eval_mode == SSCM_EVAL_LUT) sscm_lut_init(&lut, V, ro);
            size_t cnt = 0u;
            double vchunk[64];
            for (; mk; mk &= mk - 1ULL) {
                int s = ctz64(mk);
                uint32_t glo = (uint32_t)St->L.col_cuts[s];
                uint32_t U = sscm_tile_width(St, s);
                if (!V->has_dup_cols) {
                    size_t vpos = 0u;
                    uint32_t m = sscm_tile(buf, &R, s, U, sc->ids, NULL, sc, &vpos);
                    if (!m) continue;
                    sscm_vh H;
                    sscm_vhdr(buf, vpos, R.tile_end[s], m, &H);
                    if (!H.all_ones) sscm_values_from_vh(buf, &H, m, sc->vals);
#ifdef __CPROVER__
#ifndef SSCM_CBMC_COVER_PASS
                    __CPROVER_assert(cnt + (size_t)m <= rval_cap, "cbmc topn rval_cap <= 32");
#endif
#else
                    if (cnt + (size_t)m > rval_cap) {
                        size_t nc = (cnt + (size_t)m) * 2u + 256u;
                        double *nb = (double *)realloc(row_vals, sizeof(double) * nc);
                        if (!nb) { atomic_claim32(&ctx->err, SSCM_ENOMEM); goto done; }
                        row_vals = nb; rval_cap = nc;
                    }
#endif
                    if (!V->col_of_stored) {
                        for (uint32_t o = 0; o < m; o += 64u) {
                            unsigned e = (m - o < 64u) ? (m - o) : 64u;
                            sscm_eval_seg_chunk_f64(V, &lut, ro, glo, sc->ids + o, H.all_ones ? NULL : (sc->vals + o), e, 1, vchunk);
                            for (unsigned u = 0u; u < e; u++) row_vals[cnt + u] = vchunk[u];
                            cnt += e;
                        }
                    } else {
                        int32_t sel_sid[64];
                        uint32_t sel_v[64];
                        unsigned ns = 0u;
                        for (uint32_t j = 0; j < m; j++) {
                            int32_t sid = (int32_t)(glo + sc->ids[j]);
                            if (V->col_of_stored[sid] < 0) continue;
                            sel_sid[ns] = sid;
                            if (!H.all_ones) sel_v[ns] = sc->vals[j];
                            if (++ns == 64u) {
                                sscm_eval_sids_chunk_f64(V, &lut, ro, sel_sid, H.all_ones ? NULL : sel_v, 64u, 1, vchunk);
                                for (unsigned u = 0u; u < 64u; u++) row_vals[cnt + u] = vchunk[u];
                                cnt += 64u;
                                ns = 0u;
                            }
                        }
                        if (ns > 0u) {
                            sscm_eval_sids_chunk_f64(V, &lut, ro, sel_sid, H.all_ones ? NULL : sel_v, ns, 1, vchunk);
                            for (unsigned u = 0u; u < ns; u++) row_vals[cnt + u] = vchunk[u];
                            cnt += ns;
                        }
                    }
                    continue;
                }
                uint32_t m = sscm_tile(buf, &R, s, U, sc->ids, sc->vals, sc, NULL);
                for (uint32_t j = 0; j < m; j++) {
                    int32_t sid = (int32_t)(glo + sc->ids[j]);
                    int64_t d0 = V->col_dup_ptr[sid], d1 = V->col_dup_ptr[sid + 1];
#ifdef __CPROVER__
#ifndef SSCM_CBMC_COVER_PASS
                    __CPROVER_assert(cnt + (size_t)(d1 - d0) <= rval_cap, "cbmc topn dup rval_cap <= 32");
#endif
#else
                    if (cnt + (size_t)(d1 - d0) > rval_cap) {
                        size_t nc = (cnt + (size_t)(d1 - d0)) * 2u + 256u;
                        double *nb = (double *)realloc(row_vals, sizeof(double) * nc);
                        if (!nb) { atomic_claim32(&ctx->err, SSCM_ENOMEM); goto done; }
                        row_vals = nb; rval_cap = nc;
                    }
#endif
                    for (int64_t d = d0; d < d1; d++) {
                        int32_t co = V->col_dup_out[d];
                        row_vals[cnt++] = sscm_eval_entry(V, &lut, ro, co, sid, sc->vals[j]);
                    }
                }
            }
            if (cnt > 1u) sscm_sort_f64_desc_small(row_vals, cnt);
            size_t n_pos = 0u;
            while (n_pos < cnt && row_vals[n_pos] > 0.0) n_pos++;
            int64_t n_implicit_zeros = G_out - (int64_t)cnt;

            for (int32_t q = 0; q < nn; q++) {
                int64_t need = ctx->ns[q];
                if (need <= 0) { out_base[out_off + (size_t)q] = 0.0; continue; }
                if (need > G_out) need = G_out;
                double acc = 0.0;
                size_t take_p = ((size_t)need < n_pos) ? (size_t)need : n_pos;
                for (size_t i = 0; i < take_p; i++) acc += row_vals[i];
                need -= (int64_t)take_p;
                /* Next largest values are stored zeros + `n_implicit_zeros` implicit zeros */
                size_t idx = n_pos;
                while (idx < cnt && row_vals[idx] == 0.0 && need > 0) { idx++; need--; }
                if (need <= n_implicit_zeros) {
                    out_base[out_off + (size_t)q] = acc;
                    continue;
                }
                need -= n_implicit_zeros;
                for (; idx < cnt && need > 0; idx++, need--) acc += row_vals[idx];
                out_base[out_off + (size_t)q] = acc;
            }
        }
        if (sscm_job_stop_often(sc)) break;
    }

#ifndef __CPROVER__
done:
    free(big_u32);
    free(row_vals);
#endif
}

SSCM_UNUSED static int sscm_row_topn(
    const sscm_store *St, const sscm_view *V,
    const int32_t *ns, int32_t nn, int nthreads,
    double *out
) {
    if (nn <= 0 || V->n_out_rows <= 0) return SSCM_OK;
    if (V->n_out_cols == 0 || St->total_nnz == 0ULL || V->want_mask == 0ULL) {
        memset(out, 0, sizeof(double) * (size_t)V->n_out_rows * (size_t)nn);
        return SSCM_OK;
    }
    int nt = nthreads < 1 ? 1 : (nthreads > SSCM_MAXT ? SSCM_MAXT : nthreads);
    int64_t block_rows = 512;
    if (V->n_out_rows / block_rows < (int64_t)nt * 2) {
        block_rows = V->n_out_rows / ((int64_t)nt * 4);
        if (block_rows < 32) block_rows = 32;
    }
    int64_t n_blocks = (V->n_out_rows + block_rows - 1) / block_rows;
    int need_sos = (St->L.tile_height_shift > 0u && V->eval_mode != SSCM_EVAL_RAW && !V->col_of_stored);
    sscm_store St_loc;
    int32_t *tmp_sos = NULL;
    int rc = sscm_store_with_sos(St, need_sos, St->L.col_cuts[St->L.grid_cols], nt, &St_loc, &tmp_sos);
    if (rc != SSCM_OK) return rc;
    sscm_topn_ctx ctx = {&St_loc, V, ns, nn, block_rows, out, 0};
    sscm_scratch_spec spec = {sscm_tile_buf_len(&St_loc), 0u};
    rc = St_loc.L.tile_height_shift
             ? sscm_parallel_for(n_blocks, nt, sscm_topn_item_tr, &ctx, &spec)
             : sscm_parallel_for(n_blocks, nt, sscm_topn_item, &ctx, &spec);
    free(tmp_sos);
    int err = atomic_get32(&ctx.err);
    return (rc == 0 && err != 0) ? err : rc;
}

/* ---------------------------------------------------------------- 4. Grouped Aggregations (`sscm_group_reduce`) */

typedef struct {
    const sscm_store *St;
    const sscm_view *V;
    const int32_t *codes;       /* [n_out_rows] */
    const int64_t *ros;         /* optional [n_rows] unpacked row_of_stored when `!V->st_rows && St->L.has_row_order` */
    const int32_t *sr_codes;    /* optional [n_rows] in stored-row order when `!V->st_rows && St->L.has_row_order` */
    const uint32_t *grp_cnt;    /* optional [n_groups] row count per group g */
    int32_t n_groups;
    const double *clip_hi;      /* NULL, [n_out_cols], or [n_groups * n_out_cols] */
    int clip_per_group;
    int nz_only;
    int can_u32_sum;            /* 1 iff `EVAL_RAW` sum-only `can_sid` fits without uint32 overflow */
    /* Group-bucketed mode (`by_group == 1`, or `by_group == 2` disjoint group-window streaming) */
    int by_group;
    int32_t g_batch;
    const int64_t *grp_offsets; /* [n_groups + 1] */
    const int64_t *grp_rows;    /* [n_valid_rows] */
    /* Row-block mode (`by_group == 0`) */
    int64_t block_rows;
    int use_slot;
    int n_slots;
    int64_t *slot_nnz;          /* [n_slots * n_groups * n_out_cols] */
    double *slot_sum;
    double *slot_sumsq;
    uint8_t slot_used[SSCM_MAXT + 2];
    int n_act_slots;
    int act_slots[SSCM_MAXT + 2];
    sscm_mutex merge_mu;
    int64_t *out_nnz;           /* [n_groups * n_out_cols] or NULL */
    double *out_sum;            /* [n_groups * n_out_cols] or NULL */
    double *out_sumsq;          /* [n_groups * n_out_cols] or NULL */
    atomic_i32 err;
} sscm_group_reduce_ctx;

static inline void sscm_group_accum_one(
    double v, int32_t g, int32_t co, int64_t G_out,
    const double *clip_hi, int clip_per_group, int nz_only,
    int64_t *gnnz, double *gsum, double *gsumsq
) {
    size_t idx = (size_t)g * (size_t)G_out + (size_t)co;
    if (clip_hi) {
        double hi = clip_per_group ? clip_hi[idx] : clip_hi[co];
        if (v > hi) v = hi;
    }
    if (gnnz && (!nz_only || v != 0.0)) gnnz[idx]++;
    if (gsum) gsum[idx] += v;
    if (gsumsq) gsumsq[idx] += v * v;
}

/* Specialized `uint32_t` raw count row accumulator for `EVAL_RAW` `sum`-only (`use_sid == 1`, overflow-checked):
   halves L1D/L2 working set (`4 B` vs `8 B`), eliminates per-nonzero `uint32 -> double` conversion, and auto-vectorizes
   contiguous `m == U` dense tiles via SIMD integer addition. */
static inline void sscm_group_reduce_row_raw_u32(
    const sscm_store *St, const sscm_view *V, int64_t sr,
    sscm_scratch *sc, uint32_t *SSCM_RESTRICT gu
) {
    sscm_rec R;
    const uint8_t *buf = sscm_rec_open_mask(St, sr, V->want_mask, &R);
    uint64_t mk = R.tile_mask & V->want_mask;
    for (; mk; mk &= mk - 1ULL) {
        int s = ctz64(mk);
        uint32_t glo = (uint32_t)St->L.col_cuts[s];
        uint32_t U = sscm_tile_width(St, s);
        uint32_t *SSCM_RESTRICT gu_t = gu + glo;

        if (R.tile_nnz[s] == U && R.tag[s] == SSCM_TAG_ABSEF64) {
            sscm_vh H;
            sscm_vhdr(buf, R.tile_pos[s], R.tile_end[s], U, &H);
            if (H.all_ones) {
                for (uint32_t j = 0; j < U; j++) gu_t[j] += 1u;
            } else {
                sscm_values_from_vh(buf, &H, U, sc->vals);
                const uint32_t *SSCM_RESTRICT vl = sc->vals;
                for (uint32_t j = 0; j < U; j++) gu_t[j] += vl[j];
            }
            continue;
        }

        size_t vpos = 0u;
        uint32_t m = sscm_tile(buf, &R, s, U, sc->ids, NULL, sc, &vpos);
        if (!m) continue;
        sscm_vh H;
        sscm_vhdr(buf, vpos, R.tile_end[s], m, &H);
        const uint32_t *SSCM_RESTRICT id = sc->ids;
        if (m == U && !R.corrupt) {
            if (H.all_ones) {
                for (uint32_t j = 0; j < U; j++) gu_t[j] += 1u;
            } else {
                sscm_values_from_vh(buf, &H, U, sc->vals);
                const uint32_t *SSCM_RESTRICT vl = sc->vals;
                for (uint32_t j = 0; j < U; j++) gu_t[j] += vl[j];
            }
            continue;
        }
        if (H.all_ones) {
            uint32_t j = 0u;
            for (; j + 4u <= m; j += 4u) {
                gu_t[id[j]] += 1u;
                gu_t[id[j + 1u]] += 1u;
                gu_t[id[j + 2u]] += 1u;
                gu_t[id[j + 3u]] += 1u;
            }
            for (; j < m; j++) gu_t[id[j]] += 1u;
        } else {
            sscm_values_from_vh(buf, &H, m, sc->vals);
            const uint32_t *SSCM_RESTRICT vl = sc->vals;
            uint32_t j = 0u;
            for (; j + 4u <= m; j += 4u) {
                gu_t[id[j]] += vl[j];
                gu_t[id[j + 1u]] += vl[j + 1u];
                gu_t[id[j + 2u]] += vl[j + 2u];
                gu_t[id[j + 3u]] += vl[j + 3u];
            }
            for (; j < m; j++) gu_t[id[j]] += vl[j];
        }
    }
}

static void sscm_group_reduce_row(
    const sscm_store *St, const sscm_view *V, int64_t sr, int64_t ro, int32_t g, int use_sid,
    const double *clip_hi, int clip_per_group, int nz_only,
    sscm_scratch *sc, sscm_row_lut *lut,
    int64_t *gnnz, double *gsum, double *gsumsq
) {
    const int64_t G_out = V->n_out_cols;
    sscm_rec R;
    const uint8_t *buf = sscm_rec_open_mask(St, sr, V->want_mask, &R);
    uint64_t mk = R.tile_mask & V->want_mask;
    if (!mk) return;

    if (!V->col_of_stored && use_sid && !V->c_post) {
        size_t gb = (size_t)g * (size_t)G_out;

        if (V->eval_mode == SSCM_EVAL_RAW) {
            if (!gnnz && gsum && !gsumsq) {
                for (; mk; mk &= mk - 1ULL) {
                    int s = ctz64(mk);
                    uint32_t glo = (uint32_t)St->L.col_cuts[s];
                    uint32_t U = sscm_tile_width(St, s);
                    size_t vpos = 0u;
                    uint32_t m = sscm_tile(buf, &R, s, U, sc->ids, NULL, sc, &vpos);
                    if (!m) continue;
                    sscm_vh H;
                    sscm_vhdr(buf, vpos, R.tile_end[s], m, &H);
                    size_t gbo = gb + (size_t)glo;
                    const uint32_t *SSCM_RESTRICT id = sc->ids;
                    if (m == U && !R.corrupt) {
                        if (H.all_ones) {
                            for (uint32_t j = 0; j < U; j++) gsum[gbo + j] += 1.0;
                        } else {
                            sscm_values_from_vh(buf, &H, U, sc->vals);
                            const uint32_t *SSCM_RESTRICT vl = sc->vals;
                            for (uint32_t j = 0; j < U; j++) gsum[gbo + j] += (double)vl[j];
                        }
                        continue;
                    }
                    if (H.all_ones) {
                        uint32_t j = 0u;
                        for (; j + 4u <= m; j += 4u) {
                            gsum[gbo + id[j]] += 1.0;
                            gsum[gbo + id[j + 1u]] += 1.0;
                            gsum[gbo + id[j + 2u]] += 1.0;
                            gsum[gbo + id[j + 3u]] += 1.0;
                        }
                        for (; j < m; j++) gsum[gbo + id[j]] += 1.0;
                    } else {
                        sscm_values_from_vh(buf, &H, m, sc->vals);
                        const uint32_t *SSCM_RESTRICT vl = sc->vals;
                        uint32_t j = 0u;
                        for (; j + 4u <= m; j += 4u) {
                            gsum[gbo + id[j]] += (double)vl[j];
                            gsum[gbo + id[j + 1u]] += (double)vl[j + 1u];
                            gsum[gbo + id[j + 2u]] += (double)vl[j + 2u];
                            gsum[gbo + id[j + 3u]] += (double)vl[j + 3u];
                        }
                        for (; j < m; j++) gsum[gbo + id[j]] += (double)vl[j];
                    }
                }
                return;
            }
            if (gnnz && !gsum && !gsumsq) {
                for (; mk; mk &= mk - 1ULL) {
                    int s = ctz64(mk);
                    uint32_t glo = (uint32_t)St->L.col_cuts[s];
                    uint32_t U = sscm_tile_width(St, s);
                    uint32_t m = sscm_tile(buf, &R, s, U, sc->ids, NULL, sc, NULL);
                    size_t gbo = gb + (size_t)glo;
                    const uint32_t *SSCM_RESTRICT id = sc->ids;
                    for (uint32_t j = 0; j < m; j++) gnnz[gbo + id[j]]++;
                }
                return;
            }
            for (; mk; mk &= mk - 1ULL) {
                int s = ctz64(mk);
                uint32_t glo = (uint32_t)St->L.col_cuts[s];
                uint32_t U = sscm_tile_width(St, s);
                size_t vpos = 0u;
                uint32_t m = sscm_tile(buf, &R, s, U, sc->ids, NULL, sc, &vpos);
                if (!m) continue;
                sscm_vh H;
                sscm_vhdr(buf, vpos, R.tile_end[s], m, &H);
                const uint32_t *SSCM_RESTRICT id = sc->ids;
                size_t gbo = gb + (size_t)glo;
                if (H.all_ones) {
                    if (gnnz && gsum && gsumsq) {
                        for (uint32_t j = 0; j < m; j++) {
                            size_t idx = gbo + id[j];
                            gnnz[idx]++;
                            gsum[idx] += 1.0;
                            gsumsq[idx] += 1.0;
                        }
                    } else {
                        for (uint32_t j = 0; j < m; j++) {
                            size_t sid = gbo + id[j];
                            if (gnnz) gnnz[sid]++;
                            if (gsum) gsum[sid] += 1.0;
                            if (gsumsq) gsumsq[sid] += 1.0;
                        }
                    }
                } else {
                    sscm_values_from_vh(buf, &H, m, sc->vals);
                    const uint32_t *SSCM_RESTRICT vl = sc->vals;
                    if (gnnz && gsum && gsumsq) {
                        for (uint32_t j = 0; j < m; j++) {
                            size_t idx = gbo + id[j];
                            double wv = (double)vl[j];
                            gnnz[idx]++;
                            gsum[idx] += wv;
                            gsumsq[idx] += wv * wv;
                        }
                    } else {
                        for (uint32_t j = 0; j < m; j++) {
                            size_t sid = gbo + id[j];
                            double wv = (double)vl[j];
                            if (gnnz) gnnz[sid]++;
                            if (gsum) gsum[sid] += wv;
                            if (gsumsq) gsumsq[sid] += wv * wv;
                        }
                    }
                }
            }
            return;
        }

        if (V->eval_mode == SSCM_EVAL_LUT) sscm_lut_init(lut, V, ro);
        const int is_inline = (V->eval_mode == SSCM_EVAL_INLINE);
        double w1 = is_inline ? 0.0 : lut->w1;
        double w1_sq = w1 * w1;
        int nz1 = (!nz_only || w1 != 0.0);
        double wv_arr[64];
        double wv_chunk[64];

        for (; mk; mk &= mk - 1ULL) {
            int s = ctz64(mk);
            uint32_t glo = (uint32_t)St->L.col_cuts[s];
            uint32_t U = sscm_tile_width(St, s);
            size_t vpos = 0u;
            uint32_t m = sscm_tile(buf, &R, s, U, sc->ids, NULL, sc, &vpos);
            if (!m) continue;
            sscm_vh H;
            sscm_vhdr(buf, vpos, R.tile_end[s], m, &H);
            size_t gbo = gb + (size_t)glo;

            if (is_inline) {
                if (!H.all_ones) sscm_values_from_vh(buf, &H, m, sc->vals);
                for (uint32_t o = 0; o < m; o += 64u) {
                    unsigned e = (m - o < 64u) ? (m - o) : 64u;
                    const uint32_t *id = sc->ids + o;
                    const uint32_t *vc = H.all_ones ? NULL : (sc->vals + o);
                    sscm_eval_seg_chunk_f64(V, NULL, ro, glo, id, vc, e, 0, wv_arr);
                    for (unsigned j = 0; j < e; j++) {
                        size_t sid = gbo + id[j];
                        double wv = wv_arr[j];
                        if (gnnz && (!nz_only || wv != 0.0)) gnnz[sid]++;
                        if (gsum) gsum[sid] += wv;
                        if (gsumsq) gsumsq[sid] += wv * wv;
                    }
                }
                continue;
            }

            if (H.all_ones) {
                if (gnnz && gsum && gsumsq && nz1) {
                    const uint32_t *SSCM_RESTRICT id = sc->ids;
                    for (uint32_t j = 0; j < m; j++) {
                        size_t idx = gbo + id[j];
                        gnnz[idx]++;
                        gsum[idx] += w1;
                        gsumsq[idx] += w1_sq;
                    }
                } else if (gsum && !gsumsq && !gnnz) {
                    const uint32_t *SSCM_RESTRICT id = sc->ids;
                    for (uint32_t j = 0; j < m; j++) gsum[gbo + id[j]] += w1;
                } else {
                    for (uint32_t j = 0; j < m; j++) {
                        size_t sid = gbo + sc->ids[j];
                        if (gnnz && nz1) gnnz[sid]++;
                        if (gsum) gsum[sid] += w1;
                        if (gsumsq) gsumsq[sid] += w1_sq;
                    }
                }
                continue;
            }

            sscm_values_from_vh(buf, &H, m, sc->vals);
            for (uint32_t o = 0; o < m; o += 64u) {
                unsigned e = (m - o < 64u) ? (m - o) : 64u;
                const uint32_t *SSCM_RESTRICT id = sc->ids + o;
                sscm_eval_lut_chunk_f64(lut, V, sc->vals + o, wv_chunk, e);
                if (gnnz && gsum && gsumsq && !nz_only) {
                    for (unsigned j = 0; j < e; j++) {
                        size_t idx = gbo + id[j];
                        double wv = wv_chunk[j];
                        gnnz[idx]++;
                        gsum[idx] += wv;
                        gsumsq[idx] += wv * wv;
                    }
                } else if (gnnz && gsum && gsumsq) {
                    for (unsigned j = 0; j < e; j++) {
                        size_t idx = gbo + id[j];
                        double wv = wv_chunk[j];
                        gnnz[idx] += (wv != 0.0);
                        gsum[idx] += wv;
                        gsumsq[idx] += wv * wv;
                    }
                } else if (gsum && !gsumsq && !gnnz) {
                    for (unsigned j = 0; j < e; j++) gsum[gbo + id[j]] += wv_chunk[j];
                } else {
                    for (unsigned j = 0; j < e; j++) {
                        size_t sid = gbo + id[j];
                        double wv = wv_chunk[j];
                        if (gnnz && (!nz_only || wv != 0.0)) gnnz[sid]++;
                        if (gsum) gsum[sid] += wv;
                        if (gsumsq) gsumsq[sid] += wv * wv;
                    }
                }
            }
        }
        return;
    }

    const int is_raw = (V->eval_mode == SSCM_EVAL_RAW);

    /* Branchless `EVAL_RAW` `sum`-only fast path for `!use_sid` (full cols without scratch, or sliced non-dup cols) */
    if (is_raw && !gnnz && gsum && !gsumsq && !clip_hi && !V->has_dup_cols) {
        double *SSCM_RESTRICT gs = gsum + (size_t)g * (size_t)G_out;
        for (; mk; mk &= mk - 1ULL) {
            int s = ctz64(mk);
            uint32_t glo = (uint32_t)St->L.col_cuts[s];
            uint32_t U = sscm_tile_width(St, s);
            size_t vpos = 0u;
            uint32_t m = sscm_tile(buf, &R, s, U, sc->ids, NULL, sc, &vpos);
            if (!m) continue;
            const uint32_t *SSCM_RESTRICT id = sc->ids;
            if (!V->col_of_stored || V->tile_col_all[s]) {
                const int32_t *SSCM_RESTRICT map = (V->col_of_stored ? V->col_of_stored : St->L.src_of_stored) + glo;
                sscm_vh H;
                sscm_vhdr(buf, vpos, R.tile_end[s], m, &H);
                if (H.all_ones) {
                    for (uint32_t j = 0; j < m; j++) gs[map[id[j]]] += 1.0;
                } else {
                    sscm_values_from_vh(buf, &H, m, sc->vals);
                    const uint32_t *SSCM_RESTRICT vl = sc->vals;
                    for (uint32_t j = 0; j < m; j++) gs[map[id[j]]] += (double)vl[j];
                }
            } else {
                const int32_t *SSCM_RESTRICT cos = V->col_of_stored + glo;
                uint32_t hits = 0u;
                for (uint32_t j = 0; j < m; j++) {
                    if (cos[id[j]] >= 0) sc->aux[hits++] = j;
                }
                if (!hits) continue;
                sscm_vh H;
                sscm_vhdr(buf, vpos, R.tile_end[s], m, &H);
                if (H.all_ones) {
                    for (uint32_t h = 0; h < hits; h++) gs[cos[id[sc->aux[h]]]] += 1.0;
                } else if (hits <= 8u || (uint64_t)hits * 8ULL < (uint64_t)m) {
                    for (uint32_t h = 0; h < hits; h++) {
                        uint32_t j = sc->aux[h];
                        gs[cos[id[j]]] += (double)sscm_value_at_vh(buf, &H, m, j);
                    }
                } else {
                    sscm_values_from_vh(buf, &H, m, sc->vals);
                    const uint32_t *SSCM_RESTRICT vl = sc->vals;
                    for (uint32_t h = 0; h < hits; h++) {
                        uint32_t j = sc->aux[h];
                        gs[cos[id[j]]] += (double)vl[j];
                    }
                }
            }
        }
        return;
    }

    const int row_uniform_one = (V->eval_mode != SSCM_EVAL_INLINE && !V->c_post);
    int lut_ready = (V->eval_mode != SSCM_EVAL_LUT);
    if (!V->col_of_stored && !lut_ready) {
        sscm_lut_init(lut, V, ro);
        lut_ready = 1;
    }
    double w1 = is_raw ? 1.0 : (lut_ready ? lut->w1 : 0.0);

    for (; mk; mk &= mk - 1ULL) {
        int s = ctz64(mk);
        uint32_t glo = (uint32_t)St->L.col_cuts[s];
        uint32_t U = sscm_tile_width(St, s);
        if (row_uniform_one) {
            size_t vpos = 0u;
            uint32_t m = sscm_tile(buf, &R, s, U, sc->ids, NULL, sc, &vpos);
            if (!m) continue;
            sscm_vh H;
            sscm_vhdr(buf, vpos, R.tile_end[s], m, &H);
            if (H.all_ones) {
                if (!V->col_of_stored) {
                    if (use_sid) {
                        for (uint32_t j = 0; j < m; j++) {
                            int32_t sid = (int32_t)(glo + sc->ids[j]);
                            sscm_group_accum_one(w1, g, sid, G_out, NULL, 0, nz_only, gnnz, gsum, gsumsq);
                        }
                    } else if (!clip_hi && gnnz && gsum && gsumsq && (!nz_only || w1 != 0.0)) {
                        size_t gb = (size_t)g * (size_t)G_out;
                        int64_t *SSCM_RESTRICT gn = gnnz + gb;
                        double *SSCM_RESTRICT gs = gsum + gb;
                        double *SSCM_RESTRICT gss = gsumsq + gb;
                        const int32_t *SSCM_RESTRICT s2o = St->L.src_of_stored + glo;
                        const uint32_t *SSCM_RESTRICT id = sc->ids;
                        double w1_sq = w1 * w1;
                        for (uint32_t j = 0; j < m; j++) {
                            int32_t co = s2o[id[j]];
                            gn[co]++;
                            gs[co] += w1;
                            gss[co] += w1_sq;
                        }
                    } else {
                        for (uint32_t j = 0; j < m; j++) {
                            int32_t co = St->L.src_of_stored[glo + sc->ids[j]];
                            sscm_group_accum_one(w1, g, co, G_out, clip_hi, clip_per_group, nz_only, gnnz, gsum, gsumsq);
                        }
                    }
                } else if (!V->has_dup_cols) {
                    for (uint32_t j = 0; j < m; j++) {
                        int32_t co = V->col_of_stored[glo + sc->ids[j]];
                        if (co < 0) continue;
                        if (!lut_ready) { sscm_lut_init(lut, V, ro); w1 = lut->w1; lut_ready = 1; }
                        sscm_group_accum_one(w1, g, co, G_out, clip_hi, clip_per_group, nz_only, gnnz, gsum, gsumsq);
                    }
                } else {
                    for (uint32_t j = 0; j < m; j++) {
                        int32_t sid = (int32_t)(glo + sc->ids[j]);
                        int64_t d0 = V->col_dup_ptr[sid], d1 = V->col_dup_ptr[sid + 1];
                        if (d0 < d1 && !lut_ready) { sscm_lut_init(lut, V, ro); w1 = lut->w1; lut_ready = 1; }
                        for (int64_t d = d0; d < d1; d++) {
                            int32_t co = V->col_dup_out[d];
                            sscm_group_accum_one(w1, g, co, G_out, clip_hi, clip_per_group, nz_only, gnnz, gsum, gsumsq);
                        }
                    }
                }
                continue;
            }
            sscm_values_from_vh(buf, &H, m, sc->vals);
            double vchunk[64];
            if (!V->col_of_stored) {
                const int fast_3stat = (!use_sid && !clip_hi && gnnz && gsum && gsumsq && !nz_only);
                size_t gb = (size_t)g * (size_t)G_out;
                const int32_t *SSCM_RESTRICT s2o = St->L.src_of_stored + glo;
                for (uint32_t o = 0; o < m; o += 64u) {
                    unsigned e = (m - o < 64u) ? (m - o) : 64u;
                    if (is_raw) vmath_u32_to_f64(sc->vals + o, vchunk, e);
                    else sscm_eval_lut_chunk_f64(lut, V, sc->vals + o, vchunk, e);
                    if (use_sid) {
                        for (unsigned j = 0; j < e; j++) {
                            sscm_group_accum_one(vchunk[j], g, (int32_t)(glo + sc->ids[o + j]), G_out, NULL, 0, nz_only, gnnz, gsum, gsumsq);
                        }
                    } else if (fast_3stat) {
                        int64_t *SSCM_RESTRICT gn = gnnz + gb;
                        double *SSCM_RESTRICT gs = gsum + gb;
                        double *SSCM_RESTRICT gss = gsumsq + gb;
                        const uint32_t *SSCM_RESTRICT id = sc->ids + o;
                        for (unsigned j = 0; j < e; j++) {
                            int32_t co = s2o[id[j]];
                            double wv = vchunk[j];
                            gn[co]++;
                            gs[co] += wv;
                            gss[co] += wv * wv;
                        }
                    } else {
                        for (unsigned j = 0; j < e; j++) {
                            int32_t co = St->L.src_of_stored[glo + sc->ids[o + j]];
                            sscm_group_accum_one(vchunk[j], g, co, G_out, clip_hi, clip_per_group, nz_only, gnnz, gsum, gsumsq);
                        }
                    }
                }
            } else if (!V->has_dup_cols) {
                int32_t sel_co[64];
                uint32_t sel_v[64];
                unsigned ns = 0u;
                for (uint32_t j = 0; j < m; j++) {
                    int32_t co = V->col_of_stored[glo + sc->ids[j]];
                    if (co < 0) continue;
                    sel_co[ns] = co;
                    sel_v[ns] = sc->vals[j];
                    if (++ns == 64u) {
                        if (!lut_ready) { sscm_lut_init(lut, V, ro); w1 = lut->w1; lut_ready = 1; }
                        if (is_raw) vmath_u32_to_f64(sel_v, vchunk, 64u);
                        else sscm_eval_lut_chunk_f64(lut, V, sel_v, vchunk, 64u);
                        for (unsigned u = 0; u < 64u; u++) {
                            sscm_group_accum_one(vchunk[u], g, sel_co[u], G_out, clip_hi, clip_per_group, nz_only, gnnz, gsum, gsumsq);
                        }
                        ns = 0u;
                    }
                }
                if (ns > 0u) {
                    if (!lut_ready) { sscm_lut_init(lut, V, ro); w1 = lut->w1; lut_ready = 1; }
                    if (ns <= 4u) {
                        for (unsigned u = 0; u < ns; u++) {
                            uint32_t rx = sel_v[u];
                            double v = (rx == 1u) ? w1 : (is_raw ? (double)rx : sscm_lut_eval_row(lut, V, rx));
                            sscm_group_accum_one(v, g, sel_co[u], G_out, clip_hi, clip_per_group, nz_only, gnnz, gsum, gsumsq);
                        }
                    } else {
                        if (is_raw) vmath_u32_to_f64(sel_v, vchunk, ns);
                        else sscm_eval_lut_chunk_f64(lut, V, sel_v, vchunk, ns);
                        for (unsigned u = 0; u < ns; u++) {
                            sscm_group_accum_one(vchunk[u], g, sel_co[u], G_out, clip_hi, clip_per_group, nz_only, gnnz, gsum, gsumsq);
                        }
                    }
                }
            } else {
                for (uint32_t j = 0; j < m; j++) {
                    int32_t sid = (int32_t)(glo + sc->ids[j]);
                    int64_t d0 = V->col_dup_ptr[sid], d1 = V->col_dup_ptr[sid + 1];
                    if (d0 >= d1) continue;
                    if (!lut_ready) { sscm_lut_init(lut, V, ro); w1 = lut->w1; lut_ready = 1; }
                    uint32_t rx = sc->vals[j];
                    double v = (rx == 1u) ? w1 : (is_raw ? (double)rx : sscm_lut_eval_row(lut, V, rx));
                    for (int64_t d = d0; d < d1; d++) {
                        int32_t co = V->col_dup_out[d];
                        sscm_group_accum_one(v, g, co, G_out, clip_hi, clip_per_group, nz_only, gnnz, gsum, gsumsq);
                    }
                }
            }
            continue;
        }
        if (!lut_ready) { sscm_lut_init(lut, V, ro); lut_ready = 1; }
        uint32_t m = sscm_tile(buf, &R, s, U, sc->ids, sc->vals, sc, NULL);
        if (!V->col_of_stored) {
            if (use_sid) {
                for (uint32_t j = 0; j < m; j++) {
                    int32_t sid = (int32_t)(glo + sc->ids[j]);
                    double v = sscm_eval_entry(V, lut, ro, 0, sid, sc->vals[j]);
                    sscm_group_accum_one(v, g, sid, G_out, NULL, 0, nz_only, gnnz, gsum, gsumsq);
                }
            } else {
                for (uint32_t j = 0; j < m; j++) {
                    int32_t sid = (int32_t)(glo + sc->ids[j]);
                    int32_t co = St->L.src_of_stored[sid];
                    double v = sscm_eval_entry(V, lut, ro, co, sid, sc->vals[j]);
                    sscm_group_accum_one(v, g, co, G_out, clip_hi, clip_per_group, nz_only, gnnz, gsum, gsumsq);
                }
            }
        } else if (!V->has_dup_cols) {
            for (uint32_t j = 0; j < m; j++) {
                int32_t sid = (int32_t)(glo + sc->ids[j]);
                int32_t co = V->col_of_stored[sid];
                if (co < 0) continue;
                double v = sscm_eval_entry(V, lut, ro, co, sid, sc->vals[j]);
                sscm_group_accum_one(v, g, co, G_out, clip_hi, clip_per_group, nz_only, gnnz, gsum, gsumsq);
            }
        } else {
            for (uint32_t j = 0; j < m; j++) {
                int32_t sid = (int32_t)(glo + sc->ids[j]);
                int64_t d0 = V->col_dup_ptr[sid], d1 = V->col_dup_ptr[sid + 1];
                uint32_t rx = sc->vals[j];
                for (int64_t d = d0; d < d1; d++) {
                    int32_t co = V->col_dup_out[d];
                    double v = sscm_eval_entry(V, lut, ro, co, sid, rx);
                    sscm_group_accum_one(v, g, co, G_out, clip_hi, clip_per_group, nz_only, gnnz, gsum, gsumsq);
                }
            }
        }
    }
}

#define SSCM_GR_MERGE_CHUNK 4096u

static void sscm_group_merge_slots_item(void *vctx, int64_t item, sscm_scratch *Py_UNUSED_sc) {
    (void)Py_UNUSED_sc;
    sscm_group_reduce_ctx *ctx = (sscm_group_reduce_ctx *)vctx;
    const size_t KG = (size_t)ctx->n_groups * (size_t)ctx->V->n_out_cols;
    const size_t i0 = (size_t)item * SSCM_GR_MERGE_CHUNK;
    if (i0 >= KG) return;
    const size_t len = (KG - i0 < SSCM_GR_MERGE_CHUNK) ? (KG - i0) : SSCM_GR_MERGE_CHUNK;
    const int can_sid = (!ctx->V->col_of_stored && !ctx->clip_hi);
    const int n_act = ctx->n_act_slots;
    const int s0 = ctx->act_slots[0];

    if (!can_sid) {
        if (ctx->out_nnz) {
            int64_t *SSCM_RESTRICT dst = ctx->out_nnz + i0;
            memcpy(dst, ctx->slot_nnz + (size_t)s0 * KG + i0, len * sizeof(int64_t));
            for (int a = 1; a < n_act; a++) {
                const int64_t *SSCM_RESTRICT src = ctx->slot_nnz + (size_t)ctx->act_slots[a] * KG + i0;
                for (size_t k = 0; k < len; k++) dst[k] += src[k];
            }
        }
        if (ctx->out_sum) {
            double *SSCM_RESTRICT dst = ctx->out_sum + i0;
            memcpy(dst, ctx->slot_sum + (size_t)s0 * KG + i0, len * sizeof(double));
            for (int a = 1; a < n_act; a++) {
                const double *SSCM_RESTRICT src = ctx->slot_sum + (size_t)ctx->act_slots[a] * KG + i0;
                for (size_t k = 0; k < len; k++) dst[k] += src[k];
            }
        }
        if (ctx->out_sumsq) {
            double *SSCM_RESTRICT dst = ctx->out_sumsq + i0;
            memcpy(dst, ctx->slot_sumsq + (size_t)s0 * KG + i0, len * sizeof(double));
            for (int a = 1; a < n_act; a++) {
                const double *SSCM_RESTRICT src = ctx->slot_sumsq + (size_t)ctx->act_slots[a] * KG + i0;
                for (size_t k = 0; k < len; k++) dst[k] += src[k];
            }
        }
        return;
    }

    if (ctx->slot_nnz) {
        int64_t *SSCM_RESTRICT dst = ctx->slot_nnz + (size_t)s0 * KG + i0;
        for (int a = 1; a < n_act; a++) {
            const int64_t *SSCM_RESTRICT src = ctx->slot_nnz + (size_t)ctx->act_slots[a] * KG + i0;
            for (size_t k = 0; k < len; k++) dst[k] += src[k];
        }
    }
    if (ctx->slot_sum) {
        double *SSCM_RESTRICT dst = ctx->slot_sum + (size_t)s0 * KG + i0;
        for (int a = 1; a < n_act; a++) {
            const double *SSCM_RESTRICT src = ctx->slot_sum + (size_t)ctx->act_slots[a] * KG + i0;
            for (size_t k = 0; k < len; k++) dst[k] += src[k];
        }
    }
    if (ctx->slot_sumsq) {
        double *SSCM_RESTRICT dst = ctx->slot_sumsq + (size_t)s0 * KG + i0;
        for (int a = 1; a < n_act; a++) {
            const double *SSCM_RESTRICT src = ctx->slot_sumsq + (size_t)ctx->act_slots[a] * KG + i0;
            for (size_t k = 0; k < len; k++) dst[k] += src[k];
        }
    }
}

static void sscm_group_permute_item(void *vctx, int64_t item, sscm_scratch *Py_UNUSED_sc) {
    (void)Py_UNUSED_sc;
    sscm_group_reduce_ctx *ctx = (sscm_group_reduce_ctx *)vctx;
    const int64_t G_out = ctx->V->n_out_cols;
    const size_t KG = (size_t)ctx->n_groups * (size_t)G_out;
    const size_t i0 = (size_t)item * SSCM_GR_MERGE_CHUNK;
    if (i0 >= KG) return;
    const size_t i1 = (KG - i0 < SSCM_GR_MERGE_CHUNK) ? KG : (i0 + SSCM_GR_MERGE_CHUNK);
    const int32_t *SSCM_RESTRICT o2s = ctx->St->L.stored_of_src;
    const size_t b0 = (size_t)ctx->act_slots[0] * KG;

    int64_t g = (i0 == 0u) ? 0 : (int64_t)(i0 / (size_t)G_out);
    int64_t co = (i0 == 0u) ? 0 : (int64_t)(i0 % (size_t)G_out);
    for (size_t idx = i0; idx < i1; ) {
        int64_t rem = G_out - co;
        size_t run = (i1 - idx < (size_t)rem) ? (i1 - idx) : (size_t)rem;
        size_t gb = b0 + (size_t)g * (size_t)G_out;
        if (ctx->out_nnz) {
            for (size_t k = 0; k < run; k++) ctx->out_nnz[idx + k] = ctx->slot_nnz[gb + (size_t)o2s[co + (int64_t)k]];
        }
        if (ctx->out_sum) {
            for (size_t k = 0; k < run; k++) ctx->out_sum[idx + k] = ctx->slot_sum[gb + (size_t)o2s[co + (int64_t)k]];
        }
        if (ctx->out_sumsq) {
            for (size_t k = 0; k < run; k++) ctx->out_sumsq[idx + k] = ctx->slot_sumsq[gb + (size_t)o2s[co + (int64_t)k]];
        }
        idx += run;
        g++;
        co = 0;
    }
}

static void sscm_group_zero_item(void *vctx, int64_t item, sscm_scratch *Py_UNUSED_sc) {
    (void)Py_UNUSED_sc;
    sscm_group_reduce_ctx *ctx = (sscm_group_reduce_ctx *)vctx;
    const size_t KG = (size_t)ctx->n_groups * (size_t)ctx->V->n_out_cols;
    const size_t i0 = (size_t)item * 16384u;
    if (i0 >= KG) return;
    const size_t len = (KG - i0 < 16384u) ? (KG - i0) : 16384u;
    if (ctx->out_nnz) memset(ctx->out_nnz + i0, 0, len * sizeof(int64_t));
    if (ctx->out_sum) memset(ctx->out_sum + i0, 0, len * sizeof(double));
    if (ctx->out_sumsq) memset(ctx->out_sumsq + i0, 0, len * sizeof(double));
}

static void sscm_group_reduce_item(void *vctx, int64_t item, sscm_scratch *sc) {
    sscm_group_reduce_ctx *ctx = (sscm_group_reduce_ctx *)vctx;
    const sscm_store *St = ctx->St;
    const sscm_view *V = ctx->V;
    const int64_t G_out = V->n_out_cols;
    const int can_sid = (!V->col_of_stored && !ctx->clip_hi);
    sscm_row_lut lut = {0};

    if (ctx->by_group == 2) {
        const int32_t g0 = (int32_t)(item * (int64_t)ctx->g_batch);
        const int32_t g1 = (g0 + ctx->g_batch < ctx->n_groups) ? (g0 + ctx->g_batch) : ctx->n_groups;
        if (g0 >= g1) return;
        const uint32_t g_span = (uint32_t)(g1 - g0);
        const size_t slab_off = (size_t)g0 * (size_t)G_out;
        const size_t slab_len = (size_t)g_span * (size_t)G_out;
        const int use_sid = (can_sid && sc->extra != NULL);
        const int use_u32 = (use_sid && ctx->can_u32_sum);

        int any = 1;
        if (ctx->grp_cnt) {
            any = 0;
            for (int32_t g = g0; g < g1; g++) {
                if (ctx->grp_cnt[g]) { any = 1; break; }
            }
        }
        if (!any) {
            if (ctx->out_nnz) memset(ctx->out_nnz + slab_off, 0, slab_len * sizeof(int64_t));
            if (ctx->out_sum) memset(ctx->out_sum + slab_off, 0, slab_len * sizeof(double));
            if (ctx->out_sumsq) memset(ctx->out_sumsq + slab_off, 0, slab_len * sizeof(double));
            return;
        }

        const int32_t *SSCM_RESTRICT scan_codes = ctx->sr_codes ? ctx->sr_codes : ctx->codes;
        const int64_t N_out = V->n_out_rows;
        const uint32_t u_g0 = (uint32_t)g0;

        if (use_u32) {
#ifdef __CPROVER__
#ifndef SSCM_CBMC_COVER_PASS
            __CPROVER_assert(slab_len <= 32u, "cbmc small-store group_reduce u32 slab_len <= 32");
#endif
            uint32_t stk_u_slab[32] = {0};
            uint32_t *SSCM_RESTRICT u_slab = stk_u_slab;
#else
            uint32_t *SSCM_RESTRICT u_slab = (uint32_t *)sc->extra;
            memset(u_slab, 0, slab_len * sizeof(uint32_t));
#endif
            if (!V->st_rows && !St->L.has_row_order) {
                for (int64_t r_blk = 0; r_blk < N_out; r_blk += 4096) {
                    int64_t r_end = (N_out - r_blk < 4096) ? N_out : (r_blk + 4096);
                    for (int64_t ro = r_blk; ro < r_end; ro++) {
                        uint32_t dg = (uint32_t)scan_codes[ro] - u_g0;
                        if (SSCM_LIKELY(dg >= g_span)) continue;
                        sscm_group_reduce_row_raw_u32(St, V, ro, sc, u_slab + (size_t)dg * (size_t)G_out);
                        if (sscm_job_stop_often(sc)) return;
                    }
                    if (sscm_job_stop(sc)) return;
                }
            } else if (ctx->sr_codes) {
                for (int64_t r_blk = 0; r_blk < N_out; r_blk += 4096) {
                    int64_t r_end = (N_out - r_blk < 4096) ? N_out : (r_blk + 4096);
                    for (int64_t sr = r_blk; sr < r_end; sr++) {
                        uint32_t dg = (uint32_t)scan_codes[sr] - u_g0;
                        if (SSCM_LIKELY(dg >= g_span)) continue;
                        sscm_group_reduce_row_raw_u32(St, V, sr, sc, u_slab + (size_t)dg * (size_t)G_out);
                        if (sscm_job_stop_often(sc)) return;
                    }
                    if (sscm_job_stop(sc)) return;
                }
            } else {
                for (int64_t r_blk = 0; r_blk < N_out; r_blk += 4096) {
                    int64_t r_end = (N_out - r_blk < 4096) ? N_out : (r_blk + 4096);
                    for (int64_t ro = r_blk; ro < r_end; ro++) {
                        uint32_t dg = (uint32_t)scan_codes[ro] - u_g0;
                        if (SSCM_LIKELY(dg >= g_span)) continue;
                        int64_t sr = sscm_view_stored_row(St, V, ro);
                        sscm_group_reduce_row_raw_u32(St, V, sr, sc, u_slab + (size_t)dg * (size_t)G_out);
                        if (sscm_job_stop_often(sc)) return;
                    }
                    if (sscm_job_stop(sc)) return;
                }
            }
            const int32_t *SSCM_RESTRICT o2s = St->L.stored_of_src;
            for (uint32_t dg = 0u; dg < g_span; dg++) {
                int32_t g = g0 + (int32_t)dg;
                double *SSCM_RESTRICT dst = ctx->out_sum + (size_t)g * (size_t)G_out;
                if (ctx->grp_cnt && !ctx->grp_cnt[g]) {
                    memset(dst, 0, (size_t)G_out * sizeof(double));
                    continue;
                }
                const uint32_t *SSCM_RESTRICT su = u_slab + (size_t)dg * (size_t)G_out;
                for (int64_t co = 0; co < G_out; co++) dst[co] = (double)su[o2s[co]];
            }
            return;
        }

        if (use_sid) {
#ifdef __CPROVER__
#ifndef SSCM_CBMC_COVER_PASS
            __CPROVER_assert(slab_len <= 32u, "cbmc small-store group_reduce f64 slab_len <= 32");
#endif
            int64_t stk_nnz[32] = {0};
            double stk_sum[32] = {0.0};
            double stk_sumsq[32] = {0.0};
            int64_t *s_nnz = ctx->out_nnz ? stk_nnz : NULL;
            double *s_sum = ctx->out_sum ? stk_sum : NULL;
            double *s_sumsq = ctx->out_sumsq ? stk_sumsq : NULL;
#else
            size_t arr_bytes = (((size_t)ctx->g_batch * (size_t)G_out * sizeof(double)) + 63u) & ~(size_t)63u;
            char *sp = (char *)sc->extra;
            int64_t *s_nnz = NULL;
            double *s_sum = NULL, *s_sumsq = NULL;
            if (ctx->out_nnz) { s_nnz = (int64_t *)sp; memset(s_nnz, 0, slab_len * sizeof(int64_t)); sp += arr_bytes; }
            if (ctx->out_sum) { s_sum = (double *)sp; memset(s_sum, 0, slab_len * sizeof(double)); sp += arr_bytes; }
            if (ctx->out_sumsq) { s_sumsq = (double *)sp; memset(s_sumsq, 0, slab_len * sizeof(double)); }
#endif

            if (!V->st_rows && !St->L.has_row_order) {
                for (int64_t r_blk = 0; r_blk < N_out; r_blk += 4096) {
                    int64_t r_end = (N_out - r_blk < 4096) ? N_out : (r_blk + 4096);
                    for (int64_t ro = r_blk; ro < r_end; ro++) {
                        uint32_t dg = (uint32_t)scan_codes[ro] - u_g0;
                        if (SSCM_LIKELY(dg >= g_span)) continue;
                        sscm_group_reduce_row(St, V, ro, ro, (int32_t)dg, 1,
                                                 NULL, 0, ctx->nz_only, sc, &lut, s_nnz, s_sum, s_sumsq);
                        if (sscm_job_stop_often(sc)) return;
                    }
                    if (sscm_job_stop(sc)) return;
                }
            } else if (ctx->sr_codes) {
                const int64_t *SSCM_RESTRICT ros = ctx->ros;
                for (int64_t r_blk = 0; r_blk < N_out; r_blk += 4096) {
                    int64_t r_end = (N_out - r_blk < 4096) ? N_out : (r_blk + 4096);
                    for (int64_t sr = r_blk; sr < r_end; sr++) {
                        uint32_t dg = (uint32_t)scan_codes[sr] - u_g0;
                        if (SSCM_LIKELY(dg >= g_span)) continue;
                        sscm_group_reduce_row(St, V, sr, ros[sr], (int32_t)dg, 1,
                                                 NULL, 0, ctx->nz_only, sc, &lut, s_nnz, s_sum, s_sumsq);
                        if (sscm_job_stop_often(sc)) return;
                    }
                    if (sscm_job_stop(sc)) return;
                }
            } else {
                for (int64_t r_blk = 0; r_blk < N_out; r_blk += 4096) {
                    int64_t r_end = (N_out - r_blk < 4096) ? N_out : (r_blk + 4096);
                    for (int64_t ro = r_blk; ro < r_end; ro++) {
                        uint32_t dg = (uint32_t)scan_codes[ro] - u_g0;
                        if (SSCM_LIKELY(dg >= g_span)) continue;
                        int64_t sr = sscm_view_stored_row(St, V, ro);
                        sscm_group_reduce_row(St, V, sr, ro, (int32_t)dg, 1,
                                                 NULL, 0, ctx->nz_only, sc, &lut, s_nnz, s_sum, s_sumsq);
                        if (sscm_job_stop_often(sc)) return;
                    }
                    if (sscm_job_stop(sc)) return;
                }
            }

            const int32_t *SSCM_RESTRICT o2s = St->L.stored_of_src;
            for (uint32_t dg = 0u; dg < g_span; dg++) {
                int32_t g = g0 + (int32_t)dg;
                size_t dst_b = (size_t)g * (size_t)G_out;
                size_t src_b = (size_t)dg * (size_t)G_out;
                if (ctx->grp_cnt && !ctx->grp_cnt[g]) {
                    if (ctx->out_nnz) memset(ctx->out_nnz + dst_b, 0, (size_t)G_out * sizeof(int64_t));
                    if (ctx->out_sum) memset(ctx->out_sum + dst_b, 0, (size_t)G_out * sizeof(double));
                    if (ctx->out_sumsq) memset(ctx->out_sumsq + dst_b, 0, (size_t)G_out * sizeof(double));
                    continue;
                }
                if (ctx->out_nnz) {
                    int64_t *SSCM_RESTRICT dn = ctx->out_nnz + dst_b;
                    const int64_t *SSCM_RESTRICT sn = s_nnz + src_b;
                    for (int64_t co = 0; co < G_out; co++) dn[co] = sn[o2s[co]];
                }
                if (ctx->out_sum) {
                    double *SSCM_RESTRICT ds = ctx->out_sum + dst_b;
                    const double *SSCM_RESTRICT ss = s_sum + src_b;
                    for (int64_t co = 0; co < G_out; co++) ds[co] = ss[o2s[co]];
                }
                if (ctx->out_sumsq) {
                    double *SSCM_RESTRICT dss = ctx->out_sumsq + dst_b;
                    const double *SSCM_RESTRICT sss = s_sumsq + src_b;
                    for (int64_t co = 0; co < G_out; co++) dss[co] = sss[o2s[co]];
                }
            }
            return;
        }

        if (ctx->out_nnz) memset(ctx->out_nnz + slab_off, 0, slab_len * sizeof(int64_t));
        if (ctx->out_sum) memset(ctx->out_sum + slab_off, 0, slab_len * sizeof(double));
        if (ctx->out_sumsq) memset(ctx->out_sumsq + slab_off, 0, slab_len * sizeof(double));

        if (!V->st_rows && !St->L.has_row_order) {
            for (int64_t r_blk = 0; r_blk < N_out; r_blk += 4096) {
                int64_t r_end = (N_out - r_blk < 4096) ? N_out : (r_blk + 4096);
                for (int64_t ro = r_blk; ro < r_end; ro++) {
                    uint32_t dg = (uint32_t)scan_codes[ro] - u_g0;
                    if (SSCM_LIKELY(dg >= g_span)) continue;
                    sscm_group_reduce_row(St, V, ro, ro, (int32_t)(u_g0 + dg), 0,
                                             ctx->clip_hi, ctx->clip_per_group, ctx->nz_only,
                                             sc, &lut, ctx->out_nnz, ctx->out_sum, ctx->out_sumsq);
                    if (sscm_job_stop_often(sc)) return;
                }
                if (sscm_job_stop(sc)) return;
            }
        } else if (ctx->sr_codes) {
            const int64_t *SSCM_RESTRICT ros = ctx->ros;
            for (int64_t r_blk = 0; r_blk < N_out; r_blk += 4096) {
                int64_t r_end = (N_out - r_blk < 4096) ? N_out : (r_blk + 4096);
                for (int64_t sr = r_blk; sr < r_end; sr++) {
                    uint32_t dg = (uint32_t)scan_codes[sr] - u_g0;
                    if (SSCM_LIKELY(dg >= g_span)) continue;
                    sscm_group_reduce_row(St, V, sr, ros[sr], (int32_t)(u_g0 + dg), 0,
                                             ctx->clip_hi, ctx->clip_per_group, ctx->nz_only,
                                             sc, &lut, ctx->out_nnz, ctx->out_sum, ctx->out_sumsq);
                    if (sscm_job_stop_often(sc)) return;
                }
                if (sscm_job_stop(sc)) return;
            }
        } else {
            for (int64_t r_blk = 0; r_blk < N_out; r_blk += 4096) {
                int64_t r_end = (N_out - r_blk < 4096) ? N_out : (r_blk + 4096);
                for (int64_t ro = r_blk; ro < r_end; ro++) {
                    uint32_t dg = (uint32_t)scan_codes[ro] - u_g0;
                    if (SSCM_LIKELY(dg >= g_span)) continue;
                    int64_t sr = sscm_view_stored_row(St, V, ro);
                    sscm_group_reduce_row(St, V, sr, ro, (int32_t)(u_g0 + dg), 0,
                                             ctx->clip_hi, ctx->clip_per_group, ctx->nz_only,
                                             sc, &lut, ctx->out_nnz, ctx->out_sum, ctx->out_sumsq);
                    if (sscm_job_stop_often(sc)) return;
                }
                if (sscm_job_stop(sc)) return;
            }
        }
        return;
    }

    if (ctx->by_group) {
        int32_t g = (int32_t)item;
        int64_t p0 = ctx->grp_offsets[g], p1 = ctx->grp_offsets[g + 1];
        if (p0 >= p1) return;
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
                sscm_group_reduce_row(St, V, sscm_view_stored_row(St, V, ro), ro, 0, 1, NULL, 0, ctx->nz_only,
                                         sc, &lut, lnnz, lsum, lsumsq);
                if (sscm_job_stop_often(sc)) return;
            }
            const int32_t *SSCM_RESTRICT o2s = St->L.stored_of_src;
            size_t gb = (size_t)g * (size_t)G_out;
            if (lnnz) for (int64_t co = 0; co < G_out; co++) ctx->out_nnz[gb + co] = lnnz[o2s[co]];
            if (lsum) for (int64_t co = 0; co < G_out; co++) ctx->out_sum[gb + co] = lsum[o2s[co]];
            if (lsumsq) for (int64_t co = 0; co < G_out; co++) ctx->out_sumsq[gb + co] = lsumsq[o2s[co]];
            return;
        }
        for (int64_t p = p0; p < p1; p++) {
            int64_t ro = ctx->grp_rows[p];
            sscm_group_reduce_row(St, V, sscm_view_stored_row(St, V, ro), ro, g, 0,
                                     ctx->clip_hi, ctx->clip_per_group, ctx->nz_only, sc, &lut,
                                     ctx->out_nnz, ctx->out_sum, ctx->out_sumsq);
            if (sscm_job_stop_often(sc)) return;
        }
        return;
    }

    const size_t KG = (size_t)ctx->n_groups * (size_t)G_out;
    int64_t *gnnz = NULL;
    double *gsum = NULL, *gsumsq = NULL;
    if (ctx->use_slot && sc->slot < ctx->n_slots) {
        size_t b = (size_t)sc->slot * KG;
        if (!ctx->slot_used[sc->slot]) {
            if (ctx->slot_nnz) memset(ctx->slot_nnz + b, 0, KG * sizeof(int64_t));
            if (ctx->slot_sum) memset(ctx->slot_sum + b, 0, KG * sizeof(double));
            if (ctx->slot_sumsq) memset(ctx->slot_sumsq + b, 0, KG * sizeof(double));
            ctx->slot_used[sc->slot] = 1u;
        }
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
    for (int64_t ro = r0; ro < r1; ro++) {
        int32_t g = ctx->codes[ro];
        if ((uint32_t)g >= (uint32_t)ctx->n_groups) continue;
        sscm_group_reduce_row(St, V, sscm_view_stored_row(St, V, ro), ro, g, can_sid,
                                 ctx->clip_hi, ctx->clip_per_group, ctx->nz_only, sc, &lut,
                                 gnnz, gsum, gsumsq);
        if (sscm_job_stop_often(sc)) return;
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

static void sscm_group_zero_outputs(sscm_group_reduce_ctx *ctx, size_t KG, int nt) {
    if (KG == 0u) return;
    if (KG >= 65536u && nt > 1) {
        int64_t nz_tasks = (int64_t)((KG + 16383u) / 16384u);
        sscm_parallel_for(nz_tasks, nt, sscm_group_zero_item, ctx, NULL);
        return;
    }
    if (ctx->out_nnz) memset(ctx->out_nnz, 0, sizeof(int64_t) * KG);
    if (ctx->out_sum) memset(ctx->out_sum, 0, sizeof(double) * KG);
    if (ctx->out_sumsq) memset(ctx->out_sumsq, 0, sizeof(double) * KG);
}

SSCM_UNUSED static int sscm_group_reduce(
    const sscm_store *St, const sscm_view *V,
    const int32_t *codes, int32_t n_groups,
    const double *clip_hi, int clip_per_group, int nz_only, int nthreads,
    int64_t *out_nnz, double *out_sum, double *out_sumsq
) {
    if (n_groups <= 0) return SSCM_OK;
    const int64_t N_out = V->n_out_rows;
    const int64_t G_out = V->n_out_cols;
    const size_t KG = (size_t)n_groups * (size_t)G_out;
    int nt = nthreads < 1 ? 1 : (nthreads > SSCM_MAXT ? SSCM_MAXT : nthreads);
    int n_arrs = (out_nnz != NULL) + (out_sum != NULL) + (out_sumsq != NULL);
    if (n_arrs == 0 || KG == 0u) return SSCM_OK;

    sscm_group_reduce_ctx ctx = {0};
    ctx.St = St;
    ctx.V = V;
    ctx.codes = codes;
    ctx.n_groups = n_groups;
    ctx.clip_hi = clip_hi;
    ctx.clip_per_group = clip_per_group;
    ctx.nz_only = nz_only;
    ctx.n_slots = nt + 2;
    ctx.out_nnz = out_nnz;
    ctx.out_sum = out_sum;
    ctx.out_sumsq = out_sumsq;
    mutex_init(&ctx.merge_mu);

    if (N_out == 0 || St->total_nnz == 0ULL || V->want_mask == 0ULL) {
        sscm_group_zero_outputs(&ctx, KG, nt);
        mutex_destroy(&ctx.merge_mu);
        return SSCM_OK;
    }

    const int n_slots = ctx.n_slots;
    const int can_sid = (!V->col_of_stored && !clip_hi);
    size_t slot_mem = (size_t)n_slots * KG * (size_t)n_arrs * 8u;

    /* Use zero-extra-RAM L2/L3-slabbed group ownership (`by_group == 2`) whenever:
       - `tile_height == 1` and (`n_groups >= nt * 4` or `slot_mem > SSCM_REDUCE_SLOT_MAX_BYTES`), or
       - `tile_height > 1` and `slot_mem > 64 MiB` (unless overridden via `SSCM_GR_FORCE_BY_GROUP`). */
#if SSCM_GR_FORCE_BY_GROUP == 0
    int want_by_group = 0;
#elif SSCM_GR_FORCE_BY_GROUP == 1
    int want_by_group = 1;
#else
    int want_by_group = St->L.tile_height_shift
                        ? (slot_mem > (SSCM_REDUCE_SLOT_MAX_BYTES < ((size_t)48 << 20)
                                           ? SSCM_REDUCE_SLOT_MAX_BYTES
                                           : ((size_t)64 << 20)))
                        : (n_groups >= nt * 4 || slot_mem > SSCM_REDUCE_SLOT_MAX_BYTES);
#endif

    sscm_store St_loc;
    int32_t *tmp_sos = NULL;
    int32_t *tmp_o2s = NULL;
    if (sscm_store_with_sos(St, !V->col_of_stored, St->L.n_cols, nt, &St_loc, &tmp_sos) != SSCM_OK) {
        mutex_destroy(&ctx.merge_mu);
        return SSCM_ENOMEM;
    }
    if (can_sid && !St_loc.L.stored_of_src) {
        const int32_t G = St_loc.L.n_cols;
        tmp_o2s = (int32_t *)calloc((size_t)(G > 0 ? G : 1), sizeof(int32_t));
        if (!tmp_o2s) {
            mutex_destroy(&ctx.merge_mu);
            free(tmp_sos);
            return SSCM_ENOMEM;
        }
        const int32_t *s2o = St_loc.L.src_of_stored;
        for (int32_t sid = 0; sid < G; sid++) tmp_o2s[s2o[sid]] = sid;
        St_loc.L.stored_of_src = tmp_o2s;
    }
    ctx.St = &St_loc;

    if (want_by_group) {
        if (St_loc.L.tile_height_shift == 0u) {
            uint32_t *grp_cnt = (uint32_t *)calloc((size_t)n_groups, sizeof(uint32_t));
            if (!grp_cnt) { mutex_destroy(&ctx.merge_mu); free(tmp_o2s); free(tmp_sos); return SSCM_ENOMEM; }
            uint32_t max_cnt = 0u;
            int32_t n_nonempty = 0;
            for (int64_t ro = 0; ro < N_out; ro++) {
                uint32_t g = (uint32_t)codes[ro];
                if (g < (uint32_t)n_groups) {
                    uint32_t c = ++grp_cnt[g];
                    if (c == 1u) n_nonempty++;
                    if (c > max_cnt) max_cnt = c;
                }
            }
            if (n_nonempty == 0) {
                free(grp_cnt);
                free(tmp_o2s);
                free(tmp_sos);
                sscm_group_zero_outputs(&ctx, KG, nt);
                mutex_destroy(&ctx.merge_mu);
                return SSCM_OK;
            }
            int64_t *tmp_ros = NULL;
            int32_t *sr_codes = NULL;
            if (!V->st_rows && St_loc.L.has_row_order) {
                tmp_ros = (int64_t *)malloc(sizeof(int64_t) * (size_t)N_out);
                sr_codes = (int32_t *)malloc(sizeof(int32_t) * (size_t)N_out);
                if (tmp_ros && sr_codes) {
                    sscm_pfor64_unpack_u64(&St_loc.rord_pfor, (uint64_t *)tmp_ros);
                    for (int64_t sr = 0; sr < N_out; sr++) sr_codes[sr] = codes[tmp_ros[sr]];
                } else {
                    free(tmp_ros);
                    free(sr_codes);
                    tmp_ros = NULL;
                    sr_codes = NULL;
                }
            }
            uint64_t perm_work = (uint64_t)n_nonempty * (uint64_t)G_out * (uint64_t)n_arrs;
            int can_sid_slab = (can_sid && St_loc.total_nnz * 2ULL >= perm_work);
            int can_u32 = (can_sid_slab && V->eval_mode == SSCM_EVAL_RAW && !V->c_post &&
                           !out_nnz && out_sum && !out_sumsq &&
                           (uint64_t)max_cnt * (uint64_t)St_loc.L.max_value <= 0xFFFFFFFFULL);
            size_t elem_sz = can_u32 ? sizeof(uint32_t) : sizeof(double);
            size_t row_bytes = (size_t)G_out * (size_t)n_arrs * elem_sz;
            size_t eff_slab = !can_sid_slab ? ((size_t)6 << 20)
                              : (can_u32 ? ((size_t)1536 << 10) : ((size_t)3 << 20));
            int32_t max_g = (int32_t)(eff_slab / (row_bytes > 0u ? row_bytes : 1u));
            if (max_g < 1) max_g = 1;
            int64_t min_tasks = (n_groups >= nt * 4) ? (nt * 4) : ((n_groups >= nt * 2) ? (nt * 2) : nt);
            int64_t raw_tasks = ((size_t)n_groups * (size_t)G_out * (size_t)n_arrs * 8u <= ((size_t)1536 << 10))
                                    ? 1
                                    : (((int64_t)n_groups + (int64_t)max_g - 1) / (int64_t)max_g);
            if (raw_tasks < min_tasks) raw_tasks = min_tasks;
            int64_t want_tasks = ((raw_tasks + (int64_t)nt - 1) / (int64_t)nt) * (int64_t)nt;
            if (want_tasks > (int64_t)n_groups) want_tasks = (int64_t)n_groups;
            if (want_tasks < 1) want_tasks = 1;
            int32_t g_batch = (int32_t)(((int64_t)n_groups + want_tasks - 1) / want_tasks);
            if (g_batch < 1) g_batch = 1;
            int64_t n_tasks = ((int64_t)n_groups + (int64_t)g_batch - 1) / (int64_t)g_batch;

            ctx.by_group = 2;
            ctx.g_batch = g_batch;
            ctx.grp_cnt = grp_cnt;
            ctx.ros = tmp_ros;
            ctx.sr_codes = sr_codes;
            ctx.can_u32_sum = can_u32;
            size_t b_scratch = 0u;
            if (can_sid_slab) {
                size_t arr_b = (((size_t)g_batch * (size_t)G_out * elem_sz) + 63u) & ~(size_t)63u;
                size_t tot_b = can_u32 ? arr_b : ((size_t)n_arrs * arr_b);
                if ((size_t)nt * tot_b <= ((size_t)80 << 20)) b_scratch = tot_b;
            }
            sscm_scratch_spec spec = {sscm_tile_buf_len(&St_loc), b_scratch};
            int rc = sscm_parallel_for(n_tasks, nt, sscm_group_reduce_item, &ctx, &spec);
            int err = atomic_get32(&ctx.err);
            if (rc == 0 && err != 0) rc = err;
            mutex_destroy(&ctx.merge_mu);
            free(sr_codes);
            free(tmp_ros);
            free(grp_cnt);
            free(tmp_o2s);
            free(tmp_sos);
            return rc;
        }

        sscm_group_zero_outputs(&ctx, KG, nt);
        if (!V->st_rows && !St_loc.L.has_row_order) {
            size_t row_bytes = (size_t)G_out * (size_t)n_arrs * 8u;
            int32_t max_g = (int32_t)(((size_t)16 << 20) / (row_bytes > 0u ? row_bytes : 1u));
            if (max_g < 8) max_g = 8;
            int32_t per_t = (n_groups + nt - 1) / nt;
            int32_t g_batch = (per_t < max_g) ? per_t : max_g;
            if (g_batch < 1) g_batch = 1;
            int64_t n_tasks = ((int64_t)n_groups + (int64_t)g_batch - 1) / (int64_t)g_batch;
            ctx.by_group = 2;
            ctx.g_batch = g_batch;
            size_t b8 = (((size_t)G_out * 8u) + 63u) & ~(size_t)63u;
            size_t grp_extra = (can_sid && (size_t)nt * b8 <= ((size_t)64 << 20)) ? b8 : 0u;
            sscm_scratch_spec spec = {sscm_tile_buf_len(&St_loc), grp_extra};
            int rc = sscm_parallel_for(n_tasks, nt, sscm_group_reduce_item_tr, &ctx, &spec);
            int err = atomic_get32(&ctx.err);
            if (rc == 0 && err != 0) rc = err;
            mutex_destroy(&ctx.merge_mu);
            free(tmp_o2s);
            free(tmp_sos);
            return rc;
        }
        int64_t *offsets = (int64_t *)calloc((size_t)n_groups + 1u, sizeof(int64_t));
        if (!offsets) { mutex_destroy(&ctx.merge_mu); free(tmp_o2s); free(tmp_sos); return SSCM_ENOMEM; }
        int64_t valid = 0;
        for (int64_t ro = 0; ro < N_out; ro++) {
            int32_t g = codes[ro];
            if (g >= 0 && g < n_groups) { offsets[g + 1]++; valid++; }
        }
        if (valid == 0) { mutex_destroy(&ctx.merge_mu); free(offsets); free(tmp_o2s); free(tmp_sos); return SSCM_OK; }
        for (int32_t g = 0; g < n_groups; g++) offsets[g + 1] += offsets[g];
        int64_t *grp_rows = (int64_t *)malloc(sizeof(int64_t) * (size_t)valid);
        int64_t *cur = (int64_t *)malloc(sizeof(int64_t) * (size_t)n_groups);
        if (!grp_rows || !cur) {
            mutex_destroy(&ctx.merge_mu);
            free(offsets); free(grp_rows); free(cur); free(tmp_o2s); free(tmp_sos);
            return SSCM_ENOMEM;
        }
        memcpy(cur, offsets, sizeof(int64_t) * (size_t)n_groups);
        for (int64_t ro = 0; ro < N_out; ro++) {
            int32_t g = codes[ro];
            if (g >= 0 && g < n_groups) grp_rows[cur[g]++] = ro;
        }
        free(cur);
        ctx.by_group = 1;
        ctx.grp_offsets = offsets;
        ctx.grp_rows = grp_rows;
        size_t b8 = (((size_t)G_out * 8u) + 63u) & ~(size_t)63u;
        size_t grp_extra = (can_sid && (size_t)nt * (size_t)n_arrs * b8 <= ((size_t)64 << 20))
                           ? ((size_t)n_arrs * b8) : 0u;
        sscm_scratch_spec spec = {sscm_tile_buf_len(&St_loc), grp_extra};
        int rc = sscm_parallel_for(n_groups, nt, sscm_group_reduce_item_tr, &ctx, &spec);
        int err = atomic_get32(&ctx.err);
        if (rc == 0 && err != 0) rc = err;
        mutex_destroy(&ctx.merge_mu);
        free(offsets);
        free(grp_rows);
        free(tmp_o2s);
        free(tmp_sos);
        return rc;
    }

    ctx.use_slot = St_loc.L.tile_height_shift
                   ? (SSCM_REDUCE_SLOT_MAX_BYTES >= ((size_t)48 << 20) || slot_mem <= SSCM_REDUCE_SLOT_MAX_BYTES)
                   : (slot_mem <= SSCM_REDUCE_SLOT_MAX_BYTES);
    size_t gr_extra_bytes = 0u;
    if (ctx.use_slot) {
        size_t tot = (size_t)n_slots * KG;
#ifdef __CPROVER__
#ifndef SSCM_CBMC_COVER_PASS
        __CPROVER_assert(tot <= 48u, "cbmc small-store group_reduce slot tot <= 48");
#endif
        const size_t alloc_tot = 48u;
#else
        const size_t alloc_tot = tot;
#endif
        if (St_loc.L.tile_height_shift > 0u) {
            if (out_nnz && !(ctx.slot_nnz = (int64_t *)calloc(alloc_tot, sizeof(int64_t)))) goto oom;
            if (out_sum && !(ctx.slot_sum = (double *)calloc(alloc_tot, sizeof(double)))) goto oom;
            if (out_sumsq && !(ctx.slot_sumsq = (double *)calloc(alloc_tot, sizeof(double)))) goto oom;
        } else {
            if (out_nnz && !(ctx.slot_nnz = (int64_t *)malloc(alloc_tot * sizeof(int64_t)))) goto oom;
            if (out_sum && !(ctx.slot_sum = (double *)malloc(alloc_tot * sizeof(double)))) goto oom;
            if (out_sumsq && !(ctx.slot_sumsq = (double *)malloc(alloc_tot * sizeof(double)))) goto oom;
        }
    } else {
        sscm_group_zero_outputs(&ctx, KG, nt);
        size_t b8 = ((KG * 8u) + 63u) & ~(size_t)63u;
        gr_extra_bytes = (size_t)n_arrs * b8;
    }

    ctx.block_rows = (St_loc.L.tile_height_shift > 0u) ? 1024 : 256;
    if (N_out / ctx.block_rows < (int64_t)nt * 4) {
        ctx.block_rows = N_out / ((int64_t)nt * 4);
        if (ctx.block_rows < 64) ctx.block_rows = 64;
    }
    if (St_loc.L.tile_height_shift > 0u) {
        int64_t tr_align = (int64_t)1 << St_loc.L.tile_height_shift;
        ctx.block_rows = (ctx.block_rows + tr_align - 1) & ~(tr_align - 1);
    }
    int64_t n_blocks = (N_out + ctx.block_rows - 1) / ctx.block_rows;
    sscm_scratch_spec spec = {sscm_tile_buf_len(&St_loc), gr_extra_bytes};
    int rc = St_loc.L.tile_height_shift
                 ? sscm_parallel_for(n_blocks, nt, sscm_group_reduce_item_tr, &ctx, &spec)
                 : sscm_parallel_for(n_blocks, nt, sscm_group_reduce_item, &ctx, &spec);
    int err = atomic_get32(&ctx.err);
    if (rc == 0 && err != 0) rc = err;
    if (rc == 0 && ctx.use_slot) {
        int n_act = 0;
        if (St_loc.L.tile_height_shift > 0u) {
            for (int s = 0; s < n_slots; s++) ctx.act_slots[n_act++] = s;
        } else {
            for (int s = 0; s < n_slots; s++) {
                if (ctx.slot_used[s]) ctx.act_slots[n_act++] = s;
            }
        }
        ctx.n_act_slots = n_act;
        if (n_act == 0) {
            sscm_group_zero_outputs(&ctx, KG, nt);
        } else {
            int64_t n_mchunks = (int64_t)((KG + SSCM_GR_MERGE_CHUNK - 1u) / SSCM_GR_MERGE_CHUNK);
            int m_nt = (KG >= 32768u && nt > 1) ? nt : 1;
            if (!can_sid || n_act > 1) {
                rc = sscm_parallel_for(n_mchunks, m_nt, sscm_group_merge_slots_item, &ctx, NULL);
            }
            if (rc == 0 && can_sid) {
                rc = sscm_parallel_for(n_mchunks, m_nt, sscm_group_permute_item, &ctx, NULL);
            }
        }
    }
    mutex_destroy(&ctx.merge_mu);
    free(tmp_o2s);
    free(tmp_sos);
    free(ctx.slot_nnz);
    free(ctx.slot_sum);
    free(ctx.slot_sumsq);
    return rc;

oom:
    mutex_destroy(&ctx.merge_mu);
    free(tmp_o2s);
    free(tmp_sos);
    free(ctx.slot_nnz);
    free(ctx.slot_sum);
    free(ctx.slot_sumsq);
    return SSCM_ENOMEM;
}

#endif /* SSCM_OPS_REDUCE_H */
