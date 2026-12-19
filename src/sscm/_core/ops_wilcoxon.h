/* ops_wilcoxon.h: Bounded-RAM tie-corrected Mann-Whitney-Wilcoxon rank-sum test (`sscm_wilcoxon`). */
#ifndef SSCM_OPS_WILCOXON_H
#define SSCM_OPS_WILCOXON_H

typedef struct {
    uint64_t key;
    int32_t grp; /* -1 = unselected remainder row (participates in vs_rest rank only), 0..K-1 = group */
    int32_t pad;
} sscm_wcx_ent;

static void sscm_wcx_sort(sscm_wcx_ent *a, sscm_wcx_ent *tmp, size_t n) {
    if (n <= 48u) {
        for (size_t i = 1u; i < n; i++) {
            sscm_wcx_ent x = a[i];
            size_t j = i;
            while (j > 0u && a[j - 1u].key > x.key) { a[j] = a[j - 1u]; j--; }
            a[j] = x;
        }
        return;
    }
    sscm_wcx_ent *src = a, *dst = tmp;
#if SIZE_MAX > 0xFFFFFFFFu
    if (n <= (size_t)0xFFFFFFFFu)
#endif
    {
        uint32_t cnt[256] = {0};
        const uint64_t k0 = src[0].key;
        uint64_t diff = 0ULL;
        for (size_t i = 0u; i < n; i++) {
            uint64_t k = src[i].key;
            diff |= (k ^ k0);
            cnt[k & 0xFFu]++;
        }
        if (diff == 0ULL) return;
        if ((diff & 0xFFULL) != 0ULL) {
            uint32_t off = 0u;
            for (int b = 0; b < 256; b++) {
                uint32_t c = cnt[b];
                cnt[b] = off;
                off += c;
            }
            for (size_t i = 0u; i < n; i++) dst[cnt[src[i].key & 0xFFu]++] = src[i];
            sscm_wcx_ent *sw = src; src = dst; dst = sw;
        }
        for (int p = 1; p < 8; p++) {
            unsigned sh = 8u * (unsigned)p;
            if (((diff >> sh) & 0xFFULL) == 0ULL) continue;
            memset(cnt, 0, sizeof(cnt));
            for (size_t i = 0u; i < n; i++) cnt[(src[i].key >> sh) & 0xFFu]++;
            uint32_t off = 0u;
            for (int b = 0; b < 256; b++) {
                uint32_t c = cnt[b];
                cnt[b] = off;
                off += c;
            }
            for (size_t i = 0u; i < n; i++) dst[cnt[(src[i].key >> sh) & 0xFFu]++] = src[i];
            sscm_wcx_ent *sw = src; src = dst; dst = sw;
        }
    }
#if SIZE_MAX > 0xFFFFFFFFu
    else {
        uint64_t diff = 0ULL;
        const uint64_t k0 = src[0].key;
        for (size_t i = 1u; i < n; i++) diff |= (src[i].key ^ k0);
        if (diff == 0ULL) return;
        for (int p = 0; p < 8; p++) {
            unsigned sh = 8u * (unsigned)p;
            if (((diff >> sh) & 0xFFULL) == 0ULL) continue;
            size_t cnt[256] = {0};
            for (size_t i = 0u; i < n; i++) cnt[(src[i].key >> sh) & 0xFFu]++;
            size_t off = 0u;
            for (int b = 0; b < 256; b++) {
                size_t c = cnt[b];
                cnt[b] = off;
                off += c;
            }
            for (size_t i = 0u; i < n; i++) dst[cnt[(src[i].key >> sh) & 0xFFu]++] = src[i];
            sscm_wcx_ent *sw = src; src = dst; dst = sw;
        }
    }
#endif
    if (src != a) memcpy(a, src, sizeof(sscm_wcx_ent) * n);
}

#define SSCM_F64_NAN_KEY (~0ULL)

static inline uint64_t sscm_f64_order_key(double y) {
    if (isnan(y)) return SSCM_F64_NAN_KEY;
    if (y == 0.0) y = 0.0;
    uint64_t u = 0ULL;
    memcpy(&u, &y, 8u);
    return (u >> 63) ? ~u : (u ^ (1ULL << 63));
}

static const uint64_t SSCM_F64_ZERO_KEY = (1ULL << 63);

typedef struct {
    const sscm_store *St;
    const sscm_view *V;
    const int32_t *group_id; /* [n_out_rows], < 0 = unselected */
    int32_t K;
    int32_t ref_group;       /* < 0 = vs_rest, 0..K-1 = vs_reference */
    int tie_correct;
    int64_t total_ranked_rows;/* N_out in vs_rest */
    const int64_t *grp_n;    /* [K] cells per group */
    int by_sid;              /* 1 = window over stored cols [c_lo, c_lo + M_win), 0 = output cols */
    const sscm_mono_info *mono;
    int32_t c_lo;
    int32_t M_win;
    uint64_t win_want_mask;
    int64_t block_rows;
    int64_t n_blocks;
    uint32_t *blk_cnt;       /* [n_blocks * M_win] */
    int64_t *col_off;        /* [M_win + 1] */
    int64_t *blk_cur;        /* [n_blocks * M_win] */
    sscm_wcx_ent *entries;   /* [col_off[M_win]] */
    int n_slots;             /* scoped Pass-2 slot count (`nt + 2`) */
    char **slot_bufs;        /* [n_slots] per-slot Pass-2 scratch owned & freed by `sscm_wilcoxon` */
    size_t *slot_caps;       /* [n_slots] per-slot byte capacities */
    int pass;                /* 0 = count, 1 = scatter, 2 = rank & score per col */
    double *out_z;           /* [K * G_out] */
    atomic_i32 err;
} sscm_wcx_ctx;

static void sscm_wcx_row_pass(sscm_wcx_ctx *ctx, int64_t blk, sscm_scratch *sc) {
    const sscm_store *St = ctx->St;
    const sscm_view *V = ctx->V;
    const int32_t c_lo = ctx->c_lo;
    const int32_t c_hi = c_lo + ctx->M_win;
    const size_t M = (size_t)ctx->M_win;
    const int64_t r0 = blk * ctx->block_rows;
    const int64_t r1 = (r0 + ctx->block_rows < V->n_out_rows) ? (r0 + ctx->block_rows) : V->n_out_rows;
    const int row_const_one = (!V->c_post && (V->eval_mode == SSCM_EVAL_RAW || V->eval_mode == SSCM_EVAL_LUT16));

    uint32_t *cnt = (ctx->pass == 0) ? (ctx->blk_cnt + (size_t)blk * M) : NULL;
    int64_t *cur = (ctx->pass == 1) ? (ctx->blk_cur + (size_t)blk * M) : NULL;
    sscm_row_lut lut = {0};

    for (int64_t ro = r0; ro < r1; ro++) {
        int32_t g = ctx->group_id[ro];
        /* Rows outside `0..K-1` (`g == -1`) are excluded in both `vs_rest` and `vs_reference`! */
        if (g < 0 || g >= ctx->K) continue;

        int64_t sr = sscm_view_stored_row(St, V, ro);
        sscm_rec R;
        const uint8_t *buf = sscm_rec_open_mask(St, sr, ctx->win_want_mask, &R);
        uint64_t mk = R.tile_mask & ctx->win_want_mask;
        if (!mk) continue;

        if (V->eval_mode == SSCM_EVAL_LUT16) sscm_lut_init(&lut, V, ro);

        /* Fast position-only pass 0 when strictly positive monotone chain holds on row `ro`! */
        if (ctx->by_sid && ctx->pass == 0 && sscm_row_is_strictly_nonzero_ex(V, ctx->mono, &lut, ro)) {
            for (; mk; mk &= mk - 1ULL) {
                int s = ctz64(mk);
                uint32_t glo = (uint32_t)St->L.tile_col_cuts[s];
                uint32_t U = sscm_tile_cols(St, s);
                uint32_t m = sscm_tile(buf, &R, s, U, sc->ids, NULL, sc, NULL);
                if (!V->col_of_stored) {
                    for (uint32_t j = 0; j < m; j++) {
                        int32_t sid = (int32_t)(glo + sc->ids[j]);
                        if (sid >= c_lo && sid < c_hi) cnt[sid - c_lo]++;
                    }
                } else {
                    for (uint32_t j = 0; j < m; j++) {
                        int32_t sid = (int32_t)(glo + sc->ids[j]);
                        if (sid >= c_lo && sid < c_hi && V->col_of_stored[sid] >= 0) cnt[sid - c_lo]++;
                    }
                }
            }
            if (sscm_job_stop_often(sc)) return;
            continue;
        }

        if (ctx->by_sid && !V->has_dup_cols) {
            int32_t sel_sid[64];
            uint32_t sel_v[64];
            double vchunk_d[64];
            for (; mk; mk &= mk - 1ULL) {
                int s = ctz64(mk);
                uint32_t glo = (uint32_t)St->L.tile_col_cuts[s];
                uint32_t U = sscm_tile_cols(St, s);
                size_t vpos = 0u;
                uint32_t m = sscm_tile(buf, &R, s, U, sc->ids, NULL, sc, &vpos);
                if (!m) continue;
                sscm_vh H;
                sscm_vhdr(buf, vpos, R.tile_end[s], m, &H);
                if (H.all_ones && row_const_one) {
                    double y1 = (V->eval_mode == SSCM_EVAL_RAW) ? sscm_finish_vt(V, 1.0) : lut.w1;
                    if (y1 == 0.0) continue;
                    uint64_t key1 = (ctx->pass == 1) ? sscm_f64_order_key(y1) : 0ULL;
                    for (uint32_t j = 0; j < m; j++) {
                        int32_t sid = (int32_t)(glo + sc->ids[j]);
                        if (sid < c_lo || sid >= c_hi) continue;
                        if (V->col_of_stored && V->col_of_stored[sid] < 0) continue;
                        if (ctx->pass == 0) cnt[sid - c_lo]++;
                        else {
                            int64_t pos = cur[sid - c_lo]++;
                            ctx->entries[pos].key = key1;
                            ctx->entries[pos].grp = g;
                            ctx->entries[pos].pad = 0;
                        }
                    }
                    continue;
                }
                if (!H.all_ones) sscm_values_from_vh(buf, &H, m, sc->vals);
                unsigned ns = 0u;
                for (uint32_t j = 0; j < m; j++) {
                    int32_t sid = (int32_t)(glo + sc->ids[j]);
                    if (sid < c_lo || sid >= c_hi) continue;
                    if (V->col_of_stored && V->col_of_stored[sid] < 0) continue;
                    sel_sid[ns] = sid;
                    if (!H.all_ones) sel_v[ns] = sc->vals[j];
                    if (++ns == 64u) {
                        sscm_eval_sids_chunk_f64(V, &lut, ro, sel_sid, H.all_ones ? NULL : sel_v, 64u, 1, vchunk_d);
                        for (unsigned u = 0; u < 64u; u++) {
                            double y = vchunk_d[u];
                            if (y == 0.0) continue;
                            int32_t widx = sel_sid[u] - c_lo;
                            if (ctx->pass == 0) cnt[widx]++;
                            else {
                                int64_t pos = cur[widx]++;
                                ctx->entries[pos].key = sscm_f64_order_key(y);
                                ctx->entries[pos].grp = g;
                                ctx->entries[pos].pad = 0;
                            }
                        }
                        ns = 0u;
                    }
                }
                if (ns > 0u) {
                    sscm_eval_sids_chunk_f64(V, &lut, ro, sel_sid, H.all_ones ? NULL : sel_v, ns, 1, vchunk_d);
                    for (unsigned u = 0; u < ns; u++) {
                        double y = vchunk_d[u];
                        if (y == 0.0) continue;
                        int32_t widx = sel_sid[u] - c_lo;
                        if (ctx->pass == 0) cnt[widx]++;
                        else {
                            int64_t pos = cur[widx]++;
                            ctx->entries[pos].key = sscm_f64_order_key(y);
                            ctx->entries[pos].grp = g;
                            ctx->entries[pos].pad = 0;
                        }
                    }
                }
            }
            if (sscm_job_stop_often(sc)) return;
            continue;
        }

        double y1 = 0.0;
        uint64_t key1 = 0ULL;
        if (row_const_one) {
            y1 = (V->eval_mode == SSCM_EVAL_RAW) ? sscm_finish_vt(V, 1.0) : sscm_lut_eval_row(&lut, V, 1u);
            if (ctx->pass == 1 && y1 != 0.0) key1 = sscm_f64_order_key(y1);
        }

        for (; mk; mk &= mk - 1ULL) {
            int s = ctz64(mk);
            uint32_t glo = (uint32_t)St->L.tile_col_cuts[s];
            uint32_t U = sscm_tile_cols(St, s);
            uint32_t m = sscm_tile(buf, &R, s, U, sc->ids, sc->vals, sc, NULL);
            for (uint32_t j = 0; j < m; j++) {
                int32_t sid = (int32_t)(glo + sc->ids[j]);
                uint32_t rx = sc->vals[j];
                if (ctx->by_sid) {
                    if (sid < c_lo || sid >= c_hi) continue;
                    int32_t co = V->col_of_stored ? V->col_of_stored[sid] : St->L.src_of_stored[sid];
                    if (co < 0) continue;
                    if (row_const_one && rx == 1u) {
                        if (y1 == 0.0) continue;
                        if (ctx->pass == 0) {
                            cnt[sid - c_lo]++;
                        } else {
                            int64_t pos = cur[sid - c_lo]++;
                            ctx->entries[pos].key = key1;
                            ctx->entries[pos].grp = g;
                            ctx->entries[pos].pad = 0;
                        }
                        continue;
                    }
                    double y = sscm_eval_entry(V, &lut, ro, co, sid, rx);
                    if (y == 0.0) continue;
                    if (ctx->pass == 0) {
                        cnt[sid - c_lo]++;
                    } else {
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
                if (!V->col_of_stored) {
                    single_co = St->L.src_of_stored[sid];
                } else if (!V->has_dup_cols) {
                    single_co = V->col_of_stored[sid];
                    if (single_co < 0) continue;
                } else {
                    int64_t d0 = V->col_dup_ptr[sid], d1 = V->col_dup_ptr[sid + 1];
                    d_cnt = d1 - d0;
                    if (d_cnt <= 0) continue;
                    dup_co = V->col_dup_out + d0;
                }
                for (int64_t d = 0; d < d_cnt; d++) {
                    int32_t co = dup_co ? dup_co[d] : single_co;
                    if (co < c_lo || co >= c_hi) continue;
                    double y = sscm_eval_entry(V, &lut, ro, co, sid, rx);
                    if (y == 0.0) continue; /* Merge stored zeros seamlessly into implicit zero block */
                    if (ctx->pass == 0) {
                        cnt[co - c_lo]++;
                    } else {
                        int64_t pos = cur[co - c_lo]++;
                        ctx->entries[pos].key = sscm_f64_order_key(y);
                        ctx->entries[pos].grp = g;
                        ctx->entries[pos].pad = 0;
                    }
                }
            }
        }
        if (sscm_job_stop_often(sc)) return;
    }
}

static void sscm_wcx_score_col(sscm_wcx_ctx *ctx, int32_t w, sscm_scratch *sc) {
    if (atomic_get32(&ctx->err)) return;
    const int32_t K = ctx->K;
    const int64_t G_out = ctx->V->n_out_cols;
    int64_t col = (int64_t)ctx->c_lo + (int64_t)w;
    if (ctx->by_sid) {
        int32_t sid = ctx->c_lo + w;
        int32_t co = ctx->V->col_of_stored ? ctx->V->col_of_stored[sid] : ctx->St->L.src_of_stored[sid];
        if (co < 0) return;
        col = (int64_t)co;
    }
    int64_t p0 = ctx->col_off[w], p1 = ctx->col_off[w + 1];
    size_t nnz = (size_t)(p1 - p0);

    if (nnz == 0u) {
        for (int32_t g = 0; g < K; g++) ctx->out_z[(size_t)g * (size_t)G_out + (size_t)col] = 0.0;
        return;
    }

    const size_t b_tmp = (nnz > 48u) ? (((nnz * sizeof(sscm_wcx_ent)) + 15u) & ~(size_t)15u) : 0u;
    const size_t b_kd = (((size_t)K * sizeof(double)) + 15u) & ~(size_t)15u;
    const size_t b_ki64 = (((size_t)K * sizeof(int64_t)) + 15u) & ~(size_t)15u;
    const size_t b_ki32 = (((size_t)K * sizeof(int32_t)) + 15u) & ~(size_t)15u;
    const size_t col_need = b_tmp + ((ctx->ref_group < 0) ? (b_kd + b_ki64) : (2u * b_kd + b_ki64 + 2u * b_ki32));
    const int slot = (sc != NULL) ? sc->slot : -1;
    char *sbuf = (slot >= 0 && slot < ctx->n_slots && ctx->slot_caps[slot] >= col_need) ? ctx->slot_bufs[slot] : NULL;
    const int use_slot = (sbuf != NULL);

    sscm_wcx_ent *arr = ctx->entries + p0;
    if (nnz > 48u) {
        sscm_wcx_ent *tmp = use_slot ? (sscm_wcx_ent *)sbuf : (sscm_wcx_ent *)malloc(sizeof(sscm_wcx_ent) * nnz);
        if (!tmp) { atomic_claim32(&ctx->err, SSCM_ENOMEM); return; }
        sscm_wcx_sort(arr, tmp, nnz);
        if (!use_slot) free(tmp);
    } else {
        sscm_wcx_sort(arr, NULL, nnz);
    }

    size_t nnz_all = nnz;
    while (nnz > 0u && arr[nnz - 1u].key == SSCM_F64_NAN_KEY) nnz--;
    if (nnz < nnz_all) {
        if (ctx->ref_group < 0) {
            for (int32_t g = 0; g < K; g++) ctx->out_z[(size_t)g * (size_t)G_out + (size_t)col] = NAN;
            return;
        }
        int ref_has_nan = 0;
        for (size_t u = nnz; u < nnz_all; u++) {
            if (arr[u].grp == ctx->ref_group) {
                ref_has_nan = 1;
                break;
            }
        }
        if (ref_has_nan) {
            for (int32_t g = 0; g < K; g++) {
                ctx->out_z[(size_t)g * (size_t)G_out + (size_t)col] =
                    (g == ctx->ref_group || ctx->grp_n[g] == 0) ? 0.0 : NAN;
            }
            return;
        }
    }

    if (ctx->ref_group < 0) {
        /* One-vs-Rest across all `N = ctx->total_ranked_rows` rows */
        const int64_t N = ctx->total_ranked_rows;
        double *rsum = NULL;
        int64_t *gnnz = NULL;
        if (use_slot) {
            char *ap = sbuf + b_tmp;
            rsum = (double *)ap; ap += b_kd;
            gnnz = (int64_t *)ap;
            memset(rsum, 0, sizeof(double) * (size_t)K);
            memset(gnnz, 0, sizeof(int64_t) * (size_t)K);
        } else {
            rsum = (double *)calloc((size_t)K, sizeof(double));
            gnnz = (int64_t *)calloc((size_t)K, sizeof(int64_t));
            if (!rsum || !gnnz) { free(rsum); free(gnnz); atomic_claim32(&ctx->err, SSCM_ENOMEM); return; }
        }

        size_t n_neg = 0u;
        while (n_neg < nnz && arr[n_neg].key < SSCM_F64_ZERO_KEY) n_neg++;
        int64_t n_zeros = N - (int64_t)nnz;
        double tie_sum = ctx->tie_correct
                             ? ((double)n_zeros * ((double)n_zeros * (double)n_zeros - 1.0))
                             : 0.0;

        /* 1. Negative nonzeros: 1-based ranks `1 .. n_neg` */
        size_t i = 0u;
        while (i < n_neg) {
            size_t j = i + 1u;
            while (j < n_neg && arr[j].key == arr[i].key) j++;
            size_t t = j - i;
            double midrank = 0.5 * ((double)(i + 1u) + (double)j);
            if (ctx->tie_correct && t > 1u) {
                double td = (double)t;
                tie_sum += td * (td * td - 1.0);
            }
            for (size_t u = i; u < j; u++) {
                int32_t g = arr[u].grp;
                if (g >= 0) { rsum[g] += midrank; gnnz[g]++; }
            }
            i = j;
        }

        /* 2. Positive nonzeros: 1-based ranks `n_neg + n_zeros + 1 .. N` */
        double pos_offset = (double)n_zeros;
        while (i < nnz) {
            size_t j = i + 1u;
            while (j < nnz && arr[j].key == arr[i].key) j++;
            size_t t = j - i;
            double midrank = pos_offset + 0.5 * ((double)(i + 1u) + (double)j);
            if (ctx->tie_correct && t > 1u) {
                double td = (double)t;
                tie_sum += td * (td * td - 1.0);
            }
            for (size_t u = i; u < j; u++) {
                int32_t g = arr[u].grp;
                if (g >= 0) { rsum[g] += midrank; gnnz[g]++; }
            }
            i = j;
        }

        /* 3. Add implicit zeros (`midrank_zero = n_neg + (n_zeros + 1) / 2`) & compute z-scores */
        double zero_mid = (double)n_neg + 0.5 * ((double)n_zeros + 1.0);
        double tc = 1.0;
        if (ctx->tie_correct && N >= 2) {
            double nd = (double)N;
            tc = 1.0 - tie_sum / (nd * (nd * nd - 1.0));
            if (tc < 0.0) tc = 0.0;
        }

        for (int32_t g = 0; g < K; g++) {
            int64_t n1 = ctx->grp_n[g];
            int64_t n2 = N - n1;
            int64_t z_g = n1 - gnnz[g];
            double W = rsum[g] + (double)z_g * zero_mid;
            double denom_var = tc * (double)n1 * (double)n2 * ((double)N + 1.0) / 12.0;
            double z = 0.0;
            if (n1 > 0 && n2 > 0 && denom_var > 0.0) {
                z = (W - 0.5 * (double)n1 * ((double)N + 1.0)) / sqrt(denom_var);
            }
            ctx->out_z[(size_t)g * (size_t)G_out + (size_t)col] = z;
        }
        if (!use_slot) {
            free(rsum);
            free(gnnz);
        }
    } else {
        /* Single-pass `O(nnz + K)` exact pairwise Mann-Whitney U against `ref = ctx->ref_group`! */
        const int32_t ref = ctx->ref_group;
        const int64_t n_r = ctx->grp_n[ref];
        double *U_gr = NULL;
        double *T_gr = NULL;
        int64_t *gnnz = NULL;
        int32_t *run_cnt = NULL;
        int32_t *run_grps = NULL;
        if (use_slot) {
            char *ap = sbuf + b_tmp;
            U_gr = (double *)ap; ap += b_kd;
            T_gr = (double *)ap; ap += b_kd;
            gnnz = (int64_t *)ap; ap += b_ki64;
            run_cnt = (int32_t *)ap; ap += b_ki32;
            run_grps = (int32_t *)ap;
            memset(U_gr, 0, sizeof(double) * (size_t)K);
            memset(T_gr, 0, sizeof(double) * (size_t)K);
            memset(gnnz, 0, sizeof(int64_t) * (size_t)K);
            memset(run_cnt, 0, sizeof(int32_t) * (size_t)K);
        } else {
            U_gr = (double *)calloc((size_t)K, sizeof(double));
            T_gr = (double *)calloc((size_t)K, sizeof(double));
            gnnz = (int64_t *)calloc((size_t)K, sizeof(int64_t));
            run_cnt = (int32_t *)calloc((size_t)K, sizeof(int32_t));
            run_grps = (int32_t *)malloc(sizeof(int32_t) * (size_t)K);
            if (!U_gr || !T_gr || !gnnz || !run_cnt || !run_grps) {
                free(U_gr); free(T_gr); free(gnnz); free(run_cnt); free(run_grps);
                atomic_claim32(&ctx->err, SSCM_ENOMEM);
                return;
            }
        }

        size_t n_neg = 0u;
        int64_t r_neg_tot = 0, r_pos_tot = 0;
        for (size_t u = 0u; u < nnz; u++) {
            if (arr[u].key < SSCM_F64_ZERO_KEY) {
                n_neg++;
                if (arr[u].grp == ref) r_neg_tot++;
            } else if (arr[u].grp == ref) {
                r_pos_tot++;
            }
        }
        const int64_t z_r = n_r - r_neg_tot - r_pos_tot;

        double T_r_only = 0.0;
        int64_t r_seen_neg = 0;
        size_t i = 0u;
        while (i < n_neg) {
            size_t j = i + 1u;
            while (j < n_neg && arr[j].key == arr[i].key) j++;
            int32_t n_touch = 0;
            for (size_t u = i; u < j; u++) {
                int32_t g = arr[u].grp;
                if (g < 0) continue;
                if (run_cnt[g] == 0) run_grps[n_touch++] = g;
                run_cnt[g]++;
                gnnz[g]++;
            }
            double c_r = (double)run_cnt[ref];
            if (c_r > 1.0) T_r_only += c_r * (c_r * c_r - 1.0);
            double r_base = (double)r_seen_neg + 0.5 * c_r;
            for (int32_t t = 0; t < n_touch; t++) {
                int32_t g = run_grps[t];
                double cg = (double)run_cnt[g];
                run_cnt[g] = 0;
                if (g == ref) continue;
                U_gr[g] += cg * r_base;
                if (ctx->tie_correct) T_gr[g] += cg * (cg * cg - 1.0) + 3.0 * cg * c_r * (cg + c_r);
            }
            r_seen_neg += (int64_t)c_r;
            i = j;
        }

        int64_t r_seen_pos = 0;
        while (i < nnz) {
            size_t j = i + 1u;
            while (j < nnz && arr[j].key == arr[i].key) j++;
            int32_t n_touch = 0;
            for (size_t u = i; u < j; u++) {
                int32_t g = arr[u].grp;
                if (g < 0) continue;
                if (run_cnt[g] == 0) run_grps[n_touch++] = g;
                run_cnt[g]++;
                gnnz[g]++;
            }
            double c_r = (double)run_cnt[ref];
            if (c_r > 1.0) T_r_only += c_r * (c_r * c_r - 1.0);
            double r_base = (double)(r_neg_tot + z_r + r_seen_pos) + 0.5 * c_r;
            for (int32_t t = 0; t < n_touch; t++) {
                int32_t g = run_grps[t];
                double cg = (double)run_cnt[g];
                run_cnt[g] = 0;
                if (g == ref) continue;
                U_gr[g] += cg * r_base;
                if (ctx->tie_correct) T_gr[g] += cg * (cg * cg - 1.0) + 3.0 * cg * c_r * (cg + c_r);
            }
            r_seen_pos += (int64_t)c_r;
            i = j;
        }

        double zero_r_base = (double)r_neg_tot + 0.5 * (double)z_r;
        for (int32_t g = 0; g < K; g++) {
            if (g == ref) {
                ctx->out_z[(size_t)g * (size_t)G_out + (size_t)col] = 0.0;
                continue;
            }
            int64_t n_g = ctx->grp_n[g];
            int64_t z_g = n_g - gnnz[g];
            int64_t N_pair = n_g + n_r;
            double U_val = U_gr[g] + (double)z_g * zero_r_base;
            double tc = 1.0;
            if (ctx->tie_correct && N_pair >= 2) {
                double t0 = (double)(z_g + z_r);
                double T_tot = T_r_only + T_gr[g] + t0 * (t0 * t0 - 1.0);
                double npd = (double)N_pair;
                tc = 1.0 - T_tot / (npd * (npd * npd - 1.0));
                if (tc < 0.0) tc = 0.0;
            }
            double denom_var = tc * (double)n_g * (double)n_r * ((double)N_pair + 1.0) / 12.0;
            double z = 0.0;
            if (n_g > 0 && n_r > 0 && denom_var > 0.0) {
                z = (U_val - 0.5 * (double)n_g * (double)n_r) / sqrt(denom_var);
            }
            ctx->out_z[(size_t)g * (size_t)G_out + (size_t)col] = z;
        }
        if (nnz < nnz_all) {
            for (size_t u = nnz; u < nnz_all; u++) {
                int32_t g = arr[u].grp;
                if (g >= 0 && g < K && g != ref && n_r > 0) {
                    ctx->out_z[(size_t)g * (size_t)G_out + (size_t)col] = NAN;
                }
            }
        }

        if (!use_slot) {
            free(U_gr);
            free(T_gr);
            free(gnnz);
            free(run_cnt);
            free(run_grps);
        }
    }
}

static void sscm_wcx_row_pass_tr(sscm_wcx_ctx *ctx, int64_t blk, sscm_scratch *sc);

static void sscm_wcx_item(void *vctx, int64_t item, sscm_scratch *sc) {
    sscm_wcx_ctx *ctx = (sscm_wcx_ctx *)vctx;
    if (ctx->pass < 2) {
        if (ctx->St->L.tile_row_shift) sscm_wcx_row_pass_tr(ctx, item, sc);
        else sscm_wcx_row_pass(ctx, item, sc);
    } else {
        sscm_wcx_score_col(ctx, (int32_t)item, sc);
    }
}

static int sscm_wilcoxon(
    const sscm_store *St, const sscm_view *V,
    const int32_t *group_id, int32_t K, int32_t ref_group, int tie_correct,
    int nthreads, double *out_z /* [K * n_out_cols] */
) {
    const int64_t N_out = V->n_out_rows;
    const int64_t G_out = V->n_out_cols;
    if (K <= 0 || ref_group < -1 || ref_group >= K) return SSCM_EINVAL;
    if (G_out > 0) memset(out_z, 0, sizeof(double) * (size_t)K * (size_t)G_out);
    if (N_out == 0 || G_out == 0) return SSCM_OK;

    int64_t *grp_n = (int64_t *)calloc((size_t)K, sizeof(int64_t));
    if (!grp_n) return SSCM_ENOMEM;
    int64_t N_valid = 0;
    for (int64_t ro = 0; ro < N_out; ro++) {
        int32_t g = group_id[ro];
        if (g < -1 || g >= K) {
            free(grp_n);
            return SSCM_EINVAL;
        }
        if (g >= 0) {
            grp_n[g]++;
            N_valid++;
        }
    }
    if (N_valid == 0 || St->total_nnz == 0ULL || V->want_mask == 0ULL) {
        free(grp_n);
        return SSCM_OK;
    }

    int nt = nthreads < 1 ? 1 : (nthreads > SSCM_MAXT ? SSCM_MAXT : nthreads);
    sscm_store St_loc;
    int32_t *tmp_sos = NULL;
    if (sscm_store_with_sos(St, !V->col_of_stored, St->L.G, nt, &St_loc, &tmp_sos) != SSCM_OK) {
        free(grp_n);
        return SSCM_ENOMEM;
    }
    St = &St_loc;

    int64_t block_rows = 2048;
    if (N_out / block_rows < (int64_t)nt * 2) {
        block_rows = N_out / ((int64_t)nt * 4);
        if (block_rows < 64) block_rows = 64;
    }
    int64_t n_blocks = (N_out + block_rows - 1) / block_rows;

    /* Bound per-window `blk_cur` (`<= 20 MiB`) AND `entries` (`<= 512 MiB` = `32M` entries)! */
    const int by_sid = (!V->has_dup_cols && St->L.G > 0);
    const int64_t W_tot = by_sid ? (int64_t)St->L.G : G_out;
    int32_t M_max = 4096;
    size_t max_by_mem = ((size_t)20 << 20) / ((size_t)n_blocks * sizeof(int64_t));
    if (max_by_mem < 64u) max_by_mem = 64u;
    if ((int64_t)max_by_mem < (int64_t)M_max) M_max = (int32_t)max_by_mem;
    if ((int64_t)M_max > W_tot) M_max = (int32_t)W_tot;
    if (M_max < 1) M_max = 1;

    uint32_t *blk_cnt = (uint32_t *)malloc((size_t)n_blocks * (size_t)M_max * sizeof(uint32_t));
    int64_t *blk_cur = (int64_t *)malloc((size_t)n_blocks * (size_t)M_max * sizeof(int64_t));
    int64_t *col_off = (int64_t *)malloc(((size_t)M_max + 1u) * sizeof(int64_t));
    if (!blk_cnt || !blk_cur || !col_off) {
        free(tmp_sos); free(grp_n); free(blk_cnt); free(blk_cur); free(col_off);
        return SSCM_ENOMEM;
    }

    sscm_wcx_ent *entries = NULL;
    size_t ent_cap = 0u;
    const int n_slots = nt + 2;
    char *slot_bufs[SSCM_MAXT + 2] = {0};
    size_t slot_caps[SSCM_MAXT + 2] = {0};
    const uint64_t MAX_WIN_NNZ = 72000000ULL; /* <= 1.15 GiB `entries` buffer (< 2 GB cap) even at 1M+ cells */
    sscm_mono_info mono;
    sscm_build_mono_info(St, V, &mono);
    sscm_scratch_spec spec = {sscm_tile_buf_len(St), 0u};
    int rc = SSCM_OK;

    int64_t c0 = 0;
    while (c0 < W_tot) {
        int32_t M_win = 0;
        if (by_sid) {
            uint64_t acc_nnz = 0ULL;
            int64_t lim = (W_tot - c0 > M_max) ? (c0 + M_max) : W_tot;
            int64_t cur_s = c0;
            while (cur_s < lim) {
                int32_t co = V->col_of_stored ? V->col_of_stored[cur_s] : St->L.src_of_stored[cur_s];
                uint64_t g_nnz = (co >= 0) ? sscm_gene_nnz_st_at(St, cur_s) : 0ULL;
                if (cur_s > c0 && acc_nnz + g_nnz > MAX_WIN_NNZ) break;
                acc_nnz += g_nnz;
                cur_s++;
            }
            M_win = (int32_t)(cur_s - c0);
        } else {
            M_win = (int32_t)((W_tot - c0 < M_max) ? (W_tot - c0) : M_max);
        }

        /* Compute tight `win_want_mask` restricted to `[c0, c0 + M_win)`! */
        uint64_t win_mask = 0ULL;
        if (by_sid) {
            int32_t s_lo = (int32_t)c0, s_hi = (int32_t)c0 + M_win;
            for (uint64_t mk = V->want_mask; mk; mk &= mk - 1ULL) {
                int s = ctz64(mk);
                int32_t glo = St->L.tile_col_cuts[s], ghi = St->L.tile_col_cuts[s + 1];
                if (ghi <= s_lo || glo >= s_hi) continue;
                int32_t a = (glo > s_lo) ? glo : s_lo;
                int32_t b = (ghi < s_hi) ? ghi : s_hi;
                if (!V->col_of_stored) {
                    if (a < b) win_mask |= (1ULL << s);
                } else {
                    for (int32_t sid = a; sid < b; sid++) {
                        if (V->col_of_stored[sid] >= 0) { win_mask |= (1ULL << s); break; }
                    }
                }
            }
        } else {
            for (uint64_t mk = V->want_mask; mk; mk &= mk - 1ULL) {
                int s = ctz64(mk);
                int32_t glo = St->L.tile_col_cuts[s], ghi = St->L.tile_col_cuts[s + 1];
                for (int32_t sid = glo; sid < ghi; sid++) {
                    int hit = 0;
                    for (int64_t d = V->col_dup_ptr[sid]; d < V->col_dup_ptr[sid + 1]; d++) {
                        int32_t co = V->col_dup_out[d];
                        if (co >= c0 && co < c0 + M_win) { hit = 1; break; }
                    }
                    if (hit) { win_mask |= (1ULL << s); break; }
                }
            }
        }
        if (!win_mask) { c0 += M_win; continue; }

        memset(blk_cnt, 0, (size_t)n_blocks * (size_t)M_win * sizeof(uint32_t));
        sscm_wcx_ctx ctx = {
            St, V, group_id, K, ref_group, tie_correct, N_valid, grp_n,
            by_sid, &mono, (int32_t)c0, M_win, win_mask, block_rows, n_blocks,
            blk_cnt, col_off, blk_cur, NULL, n_slots, slot_bufs, slot_caps, 0, out_z, 0
        };

        rc = sscm_parallel_for(n_blocks, nt, sscm_wcx_item, &ctx, &spec);
        if (rc != SSCM_OK) break;

        col_off[0] = 0;
        size_t max_col_nnz = 0u;
        for (int32_t w = 0; w < M_win; w++) {
            int64_t s = col_off[w];
            for (int64_t b = 0; b < n_blocks; b++) {
                blk_cur[(size_t)b * (size_t)M_win + (size_t)w] = s;
                s += (int64_t)blk_cnt[(size_t)b * (size_t)M_win + (size_t)w];
            }
            col_off[w + 1] = s;
            size_t cnnz = (size_t)(s - col_off[w]);
            if (cnnz > max_col_nnz) max_col_nnz = cnnz;
        }
        size_t tot_nnz = (size_t)col_off[M_win];
        if (tot_nnz == 0u) { c0 += M_win; continue; }
        if (tot_nnz > ent_cap) {
            size_t nc = tot_nnz + (tot_nnz >> 2) + 1024u;
            sscm_wcx_ent *nb = (sscm_wcx_ent *)realloc(entries, sizeof(sscm_wcx_ent) * nc);
            if (!nb) { rc = SSCM_ENOMEM; break; }
            entries = nb;
            ent_cap = nc;
        }
        ctx.entries = entries;
        ctx.pass = 1;
        rc = sscm_parallel_for(n_blocks, nt, sscm_wcx_item, &ctx, &spec);
        if (rc != SSCM_OK) break;

        /* Grow scoped Pass-2 per-slot buffers on demand (`<= 32 MiB`/slot and `<= 256 MiB` total; freed on exit) */
        int nt_p2 = ((int64_t)nt < (int64_t)M_win) ? nt : (int)M_win;
        if (nt_p2 < 1) nt_p2 = 1;
        const size_t b_tmp_max = (max_col_nnz > 48u) ? (((max_col_nnz * sizeof(sscm_wcx_ent)) + 15u) & ~(size_t)15u) : 0u;
        const size_t b_kd = (((size_t)K * sizeof(double)) + 15u) & ~(size_t)15u;
        const size_t b_ki64 = (((size_t)K * sizeof(int64_t)) + 15u) & ~(size_t)15u;
        const size_t b_ki32 = (((size_t)K * sizeof(int32_t)) + 15u) & ~(size_t)15u;
        const size_t col_aux = (ref_group < 0) ? (b_kd + b_ki64) : (2u * b_kd + b_ki64 + 2u * b_ki32);
        const size_t need_extra = b_tmp_max + col_aux;
        size_t max_per_slot = ((size_t)256 << 20) / (size_t)nt_p2;
        if (max_per_slot > ((size_t)32 << 20)) max_per_slot = ((size_t)32 << 20);
        size_t target_cap = (need_extra <= max_per_slot) ? need_extra : max_per_slot;
        if (target_cap > 0u) {
            for (int s = 0; s < nt_p2; s++) {
                if (slot_caps[s] < target_cap) {
                    size_t nc = target_cap + (target_cap >> 3) + 64u;
                    if (nc > max_per_slot) nc = max_per_slot;
                    char *nb = (char *)realloc(slot_bufs[s], nc);
                    if (nb) {
                        slot_bufs[s] = nb;
                        slot_caps[s] = nc;
                    }
                }
            }
        }

        ctx.pass = 2;
        rc = sscm_parallel_for(M_win, nt_p2, sscm_wcx_item, &ctx, NULL);
        int err = atomic_get32(&ctx.err);
        if (rc == 0 && err != 0) rc = err;
        if (rc != SSCM_OK) break;
        c0 += M_win;
    }

    for (int s = 0; s < n_slots; s++) free(slot_bufs[s]);
    free(entries);
    free(tmp_sos);
    free(grp_n);
    free(blk_cnt);
    free(blk_cur);
    free(col_off);
    return rc;
}

#endif /* SSCM_OPS_WILCOXON_H */
