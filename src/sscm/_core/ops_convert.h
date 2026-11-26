/* ops_convert.h: Canonical CSR (`sscm_to_csr`), CSC (`sscm_to_csc`), and dense (`sscm_to_dense`) materializers. */
#ifndef SSCM_OPS_CONVERT_H
#define SSCM_OPS_CONVERT_H

/* ---------------------------------------------------------------- 1. CSR Conversion (`sscm_to_csr`) */

typedef struct {
    int32_t co;
    uint32_t raw_u;
    double val_d;
} sscm_csr_ent;

static void sscm_csr_radix_sort(sscm_csr_ent *a, sscm_csr_ent *tmp, size_t n, int n_passes) {
    sscm_csr_ent *src = a, *dst = tmp;
    for (int p = 0; p < n_passes; p++) {
        unsigned sh = 8u * (unsigned)p;
        size_t cnt[256] = {0};
        for (size_t i = 0u; i < n; i++) cnt[((uint32_t)src[i].co >> sh) & 0xFFu]++;
        int trivial = 0;
        for (int b = 0; b < 256; b++) {
            if (cnt[b] == n) { trivial = 1; break; }
        }
        if (trivial) continue;
        size_t off = 0u;
        for (int b = 0; b < 256; b++) {
            size_t c = cnt[b];
            cnt[b] = off;
            off += c;
        }
        for (size_t i = 0u; i < n; i++) dst[cnt[((uint32_t)src[i].co >> sh) & 0xFFu]++] = src[i];
        sscm_csr_ent *sw = src; src = dst; dst = sw;
    }
    if (src != a) memcpy(a, src, sizeof(sscm_csr_ent) * n);
}

static void sscm_csr_radix_sort_u64(uint64_t *a, uint64_t *tmp, size_t n, int n_passes) {
    uint64_t *src = a, *dst = tmp;
    for (int p = 0; p < n_passes; p++) {
        unsigned sh = 32u + 8u * (unsigned)p;
        size_t cnt[256] = {0};
        for (size_t i = 0u; i < n; i++) cnt[(src[i] >> sh) & 0xFFu]++;
        int trivial = 0;
        for (int b = 0; b < 256; b++) {
            if (cnt[b] == n) { trivial = 1; break; }
        }
        if (trivial) continue;
        size_t off = 0u;
        for (int b = 0; b < 256; b++) {
            size_t c = cnt[b];
            cnt[b] = off;
            off += c;
        }
        for (size_t i = 0u; i < n; i++) dst[cnt[(src[i] >> sh) & 0xFFu]++] = src[i];
        uint64_t *sw = src; src = dst; dst = sw;
    }
    if (src != a) memcpy(a, src, sizeof(uint64_t) * n);
}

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
    if (out_kind == SSCM_OK_I32) return (uint32_t)(int32_t)vd;
    if (out_kind == SSCM_OK_U32) return (uint32_t)(vd >= 0.0 ? vd : 0.0);
    return (uint32_t)(vd != 0.0);
}

typedef struct {
    const sscm_store *St;
    const sscm_view *V;
    int nz_only;
    const sscm_mono_info *mono;
    int64_t block_rows;
    int64_t *row_cnt; /* [n_out_rows] */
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
            ctx->row_cnt[ro] = (int64_t)sscm_cell_nnz_at(St, sr);
            continue;
        }
        if (ctx->nz_only && V->eval_mode == SSCM_EVAL_LUT16) sscm_lut_init(&lut, V, ro);
        int row_nz = (!ctx->nz_only) || sscm_row_is_strictly_nonzero_ex(V, ctx->mono, &lut, ro);
        if (row_nz && !V->col_of_stored) {
            ctx->row_cnt[ro] = (int64_t)sscm_cell_nnz_at(St, sr);
            continue;
        }
        sscm_rec R;
        const uint8_t *buf = sscm_rec_open_mask(St, sr, V->want_mask, &R);
        uint64_t mk = R.tile_mask & V->want_mask;
        int64_t cnt = 0;

        for (; mk; mk &= mk - 1ULL) {
            int s = ctz64(mk);
            if (row_nz && !V->has_dup_cols && (V->col_of_stored == NULL || V->tile_col_all[s])) {
                cnt += (int64_t)R.m[s];
                continue;
            }
            uint32_t glo = (uint32_t)St->L.tile_col_cuts[s];
            uint32_t U = sscm_tile_cols(St, s);
            uint32_t m = sscm_tile(buf, &R, s, U, sc->ids, (!row_nz) ? sc->vals : NULL, sc, NULL);
            for (uint32_t j = 0; j < m; j++) {
                int32_t sid = (int32_t)(glo + sc->ids[j]);
                if (!V->col_of_stored) {
                    int32_t co = St->L.src_of_stored[sid];
                    double v = sscm_eval_entry(V, &lut, ro, co, sid, sc->vals[j]);
                    if (v != 0.0) cnt++;
                } else if (!V->has_dup_cols) {
                    int32_t co = V->col_of_stored[sid];
                    if (co < 0) continue;
                    if (row_nz || sscm_eval_entry(V, &lut, ro, co, sid, sc->vals[j]) != 0.0) cnt++;
                } else {
                    int64_t d0 = V->col_dup_ptr[sid], d1 = V->col_dup_ptr[sid + 1];
                    if (row_nz) {
                        cnt += (d1 - d0);
                    } else {
                        for (int64_t d = d0; d < d1; d++) {
                            int32_t co = V->col_dup_out[d];
                            if (sscm_eval_entry(V, &lut, ro, co, sid, sc->vals[j]) != 0.0) cnt++;
                        }
                    }
                }
            }
        }
        ctx->row_cnt[ro] = cnt;
        if (sscm_job_stop_often(sc)) return;
    }
}

typedef struct {
    const sscm_store *St;
    const sscm_view *V;
    int nz_only;
    const int64_t *indptr;
    void *out_indices;
    int idx_i64;
    void *out_data;
    int out_kind;
    int64_t block_rows;
    atomic_i32 err;
} sscm_csr_fill_ctx;

static void sscm_csr_fill_item(void *vctx, int64_t blk, sscm_scratch *sc) {
    sscm_csr_fill_ctx *ctx = (sscm_csr_fill_ctx *)vctx;
    if (atomic_get32(&ctx->err)) return;
    const sscm_store *St = ctx->St;
    const sscm_view *V = ctx->V;
    const int is_raw = (V->eval_mode == SSCM_EVAL_RAW);
    const int out_kind = ctx->out_kind;
    const int use_pack64 = (out_kind == SSCM_OK_F32 || out_kind == SSCM_OK_I32 ||
                            out_kind == SSCM_OK_U32 || out_kind == SSCM_OK_BOOL);
    const int row_uniform_one = (V->eval_mode != SSCM_EVAL_INLINE && !V->c_post);
    const int fast_f32_lut = (row_uniform_one && !is_raw && out_kind == SSCM_OK_F32 &&
                              (!ctx->nz_only || V->vt == SSCM_VT_F32));
    const int64_t G_out = V->n_out_cols;
    const int n_passes = (G_out <= 256) ? 1 : ((G_out <= 65536) ? 2 : ((G_out <= 16777216) ? 3 : 4));
    const int64_t r0 = blk * ctx->block_rows;
    const int64_t r1 = (r0 + ctx->block_rows < V->n_out_rows) ? (r0 + ctx->block_rows) : V->n_out_rows;

    uint64_t *pbuf = NULL;
    uint64_t *ptmp = NULL;
    sscm_csr_ent *ebuf = NULL;
    sscm_csr_ent *etmp = NULL;
    size_t ecap = 0u;
    size_t tcap = 0u;
    sscm_row_lut lut = {0};

    for (int64_t ro = r0; ro < r1; ro++) {
        int64_t p0 = ctx->indptr[ro];
        int64_t p1 = ctx->indptr[ro + 1];
        size_t need = (size_t)(p1 - p0);
        if (need == 0u) continue;
        if (need > ecap) {
            size_t nc = need + (need >> 1) + 64u;
            if (use_pack64) {
                uint64_t *nb = (uint64_t *)realloc(pbuf, sizeof(uint64_t) * nc);
                if (!nb) { atomic_claim32(&ctx->err, SSCM_ENOMEM); break; }
                pbuf = nb;
            } else {
                sscm_csr_ent *nb = (sscm_csr_ent *)realloc(ebuf, sizeof(sscm_csr_ent) * nc);
                if (!nb) { atomic_claim32(&ctx->err, SSCM_ENOMEM); break; }
                ebuf = nb;
            }
            ecap = nc;
        }

        int64_t sr = sscm_view_stored_row(St, V, ro);
        sscm_rec R;
        const uint8_t *buf = sscm_rec_open_mask(St, sr, V->want_mask, &R);
        uint64_t mk = R.tile_mask & V->want_mask;

        if (mk && V->eval_mode == SSCM_EVAL_LUT16) sscm_lut_init(&lut, V, ro);
        double w1_d = is_raw ? 1.0 : (mk ? lut.w1 : 0.0);
        int w1_nz = (!ctx->nz_only || is_raw || w1_d != 0.0);
        uint32_t w1_b32 = 0u;
        if (mk && use_pack64 && row_uniform_one) {
            w1_b32 = is_raw ? sscm_pack_u32_bits(1u, out_kind)
                            : (fast_f32_lut ? sscm_pack_f32_bits(lut.w1_f32)
                                            : sscm_pack_val32_bits(w1_d, out_kind));
        }

        size_t cnt = 0u, raw_emitted = 0u;
        int sorted = 1;
        int32_t prev_co = -1;

        for (; mk; mk &= mk - 1ULL) {
            int s = ctz64(mk);
            uint32_t glo = (uint32_t)St->L.tile_col_cuts[s];
            uint32_t U = sscm_tile_cols(St, s);

            if (row_uniform_one) {
                size_t vpos = 0u;
                uint32_t m = sscm_tile(buf, &R, s, U, sc->ids, NULL, sc, &vpos);
                if (!m) continue;
                sscm_vh H;
                size_t vend = sscm_vhdr(buf, vpos, R.tile_end[s], m, &H);
                if (vend != R.tile_end[s]) R.corrupt = 1;

                if (H.all_ones) {
                    if (!w1_nz) continue;
                    if (use_pack64 && !V->col_of_stored && cnt + (size_t)m <= need) {
                        const int32_t *SSCM_RESTRICT sos = St->L.src_of_stored;
                        for (uint32_t j = 0; j < m; j++) {
                            int32_t co = sos[glo + sc->ids[j]];
                            if (co <= prev_co) sorted = 0;
                            prev_co = co;
                            pbuf[cnt++] = ((uint64_t)(uint32_t)co << 32) | (uint64_t)w1_b32;
                        }
                        raw_emitted += m;
                    } else if (use_pack64 && !V->has_dup_cols && cnt + (size_t)m <= need) {
                        const int32_t *SSCM_RESTRICT cos = V->col_of_stored;
                        for (uint32_t j = 0; j < m; j++) {
                            int32_t co = cos[glo + sc->ids[j]];
                            if (co < 0) continue;
                            if (co <= prev_co) sorted = 0;
                            prev_co = co;
                            pbuf[cnt++] = ((uint64_t)(uint32_t)co << 32) | (uint64_t)w1_b32;
                            raw_emitted++;
                        }
                    } else {
                        for (uint32_t j = 0; j < m; j++) {
                            int32_t sid = (int32_t)(glo + sc->ids[j]);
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
                                if (co <= prev_co) sorted = 0;
                                prev_co = co;
                                raw_emitted++;
                                if (cnt < need) {
                                    if (use_pack64) {
                                        pbuf[cnt++] = ((uint64_t)(uint32_t)co << 32) | (uint64_t)w1_b32;
                                    } else {
                                        ebuf[cnt].co = co;
                                        if (is_raw) ebuf[cnt].raw_u = 1u;
                                        else ebuf[cnt].val_d = w1_d;
                                        cnt++;
                                    }
                                }
                            }
                        }
                    }
                    continue;
                }

                sscm_values_from_vh(buf, &H, m, sc->vals);
                if (use_pack64 && !V->col_of_stored && cnt + (size_t)m <= need) {
                    const int32_t *SSCM_RESTRICT sos = St->L.src_of_stored;
                    float vchunk_f[64];
                    double vchunk_d[64];
                    for (uint32_t o = 0; o < m; o += 64u) {
                        unsigned e = (m - o < 64u) ? (m - o) : 64u;
                        const uint32_t *id = sc->ids + o;
                        const uint32_t *vc = sc->vals + o;
                        if (is_raw) {
                            for (unsigned j = 0; j < e; j++) {
                                int32_t co = sos[glo + id[j]];
                                uint32_t b32 = sscm_pack_u32_bits(vc[j], out_kind);
                                if (co <= prev_co) sorted = 0;
                                prev_co = co;
                                pbuf[cnt++] = ((uint64_t)(uint32_t)co << 32) | (uint64_t)b32;
                            }
                            raw_emitted += e;
                        } else if (fast_f32_lut) {
                            sscm_eval_lut_chunk_f32(&lut, V, vc, vchunk_f, e);
                            for (unsigned j = 0; j < e; j++) {
                                float vf = vchunk_f[j];
                                if (ctx->nz_only && vf == 0.0f) continue;
                                int32_t co = sos[glo + id[j]];
                                if (co <= prev_co) sorted = 0;
                                prev_co = co;
                                pbuf[cnt++] = ((uint64_t)(uint32_t)co << 32) | (uint64_t)sscm_pack_f32_bits(vf);
                                raw_emitted++;
                            }
                        } else {
                            sscm_eval_lut_chunk_f64(&lut, V, vc, vchunk_d, e);
                            for (unsigned j = 0; j < e; j++) {
                                double vd = vchunk_d[j];
                                if (ctx->nz_only && vd == 0.0) continue;
                                int32_t co = sos[glo + id[j]];
                                if (co <= prev_co) sorted = 0;
                                prev_co = co;
                                pbuf[cnt++] = ((uint64_t)(uint32_t)co << 32) | (uint64_t)sscm_pack_val32_bits(vd, out_kind);
                                raw_emitted++;
                            }
                        }
                    }
                    continue;
                }

                if (use_pack64 && V->col_of_stored && !V->has_dup_cols) {
                    const int32_t *SSCM_RESTRICT cos = V->col_of_stored;
                    int32_t sel_co[64];
                    uint32_t sel_v[64];
                    float vchunk_f[64];
                    double vchunk_d[64];
                    unsigned ns = 0u;
                    for (uint32_t j = 0; j < m; j++) {
                        int32_t co = cos[glo + sc->ids[j]];
                        if (co < 0) continue;
                        sel_co[ns] = co;
                        sel_v[ns] = sc->vals[j];
                        if (++ns == 64u) {
                            if (is_raw) {
                                for (unsigned u = 0; u < 64u; u++) {
                                    int32_t c = sel_co[u];
                                    if (c <= prev_co) sorted = 0;
                                    prev_co = c;
                                    raw_emitted++;
                                    if (cnt < need) pbuf[cnt++] = ((uint64_t)(uint32_t)c << 32) | (uint64_t)sscm_pack_u32_bits(sel_v[u], out_kind);
                                }
                            } else if (fast_f32_lut) {
                                sscm_eval_lut_chunk_f32(&lut, V, sel_v, vchunk_f, 64u);
                                for (unsigned u = 0; u < 64u; u++) {
                                    float vf = vchunk_f[u];
                                    if (ctx->nz_only && vf == 0.0f) continue;
                                    int32_t c = sel_co[u];
                                    if (c <= prev_co) sorted = 0;
                                    prev_co = c;
                                    raw_emitted++;
                                    if (cnt < need) pbuf[cnt++] = ((uint64_t)(uint32_t)c << 32) | (uint64_t)sscm_pack_f32_bits(vf);
                                }
                            } else {
                                sscm_eval_lut_chunk_f64(&lut, V, sel_v, vchunk_d, 64u);
                                for (unsigned u = 0; u < 64u; u++) {
                                    double vd = vchunk_d[u];
                                    if (ctx->nz_only && vd == 0.0) continue;
                                    int32_t c = sel_co[u];
                                    if (c <= prev_co) sorted = 0;
                                    prev_co = c;
                                    raw_emitted++;
                                    if (cnt < need) pbuf[cnt++] = ((uint64_t)(uint32_t)c << 32) | (uint64_t)sscm_pack_val32_bits(vd, out_kind);
                                }
                            }
                            ns = 0u;
                        }
                    }
                    if (ns > 0u) {
                        if (is_raw) {
                            for (unsigned u = 0; u < ns; u++) {
                                int32_t c = sel_co[u];
                                if (c <= prev_co) sorted = 0;
                                prev_co = c;
                                raw_emitted++;
                                if (cnt < need) pbuf[cnt++] = ((uint64_t)(uint32_t)c << 32) | (uint64_t)sscm_pack_u32_bits(sel_v[u], out_kind);
                            }
                        } else if (fast_f32_lut) {
                            sscm_eval_lut_chunk_f32(&lut, V, sel_v, vchunk_f, ns);
                            for (unsigned u = 0; u < ns; u++) {
                                float vf = vchunk_f[u];
                                if (ctx->nz_only && vf == 0.0f) continue;
                                int32_t c = sel_co[u];
                                if (c <= prev_co) sorted = 0;
                                prev_co = c;
                                raw_emitted++;
                                if (cnt < need) pbuf[cnt++] = ((uint64_t)(uint32_t)c << 32) | (uint64_t)sscm_pack_f32_bits(vf);
                            }
                        } else {
                            sscm_eval_lut_chunk_f64(&lut, V, sel_v, vchunk_d, ns);
                            for (unsigned u = 0; u < ns; u++) {
                                double vd = vchunk_d[u];
                                if (ctx->nz_only && vd == 0.0) continue;
                                int32_t c = sel_co[u];
                                if (c <= prev_co) sorted = 0;
                                prev_co = c;
                                raw_emitted++;
                                if (cnt < need) pbuf[cnt++] = ((uint64_t)(uint32_t)c << 32) | (uint64_t)sscm_pack_val32_bits(vd, out_kind);
                            }
                        }
                    }
                    continue;
                }

                for (uint32_t j = 0; j < m; j++) {
                    int32_t sid = (int32_t)(glo + sc->ids[j]);
                    uint32_t rx = sc->vals[j];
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
                    if (use_pack64) {
                        uint32_t b32;
                        if (rx == 1u) {
                            if (!w1_nz) continue;
                            b32 = w1_b32;
                        } else if (is_raw) {
                            b32 = sscm_pack_u32_bits(rx, out_kind);
                        } else if (fast_f32_lut) {
                            float vf = sscm_lut_eval_row_f32(&lut, V, rx);
                            if (ctx->nz_only && vf == 0.0f) continue;
                            b32 = sscm_pack_f32_bits(vf);
                        } else {
                            double vd = sscm_lut_eval_row(&lut, V, rx);
                            if (ctx->nz_only && vd == 0.0) continue;
                            b32 = sscm_pack_val32_bits(vd, out_kind);
                        }
                        for (int64_t d = 0; d < d_cnt; d++) {
                            int32_t co = dup_co ? dup_co[d] : single_co;
                            if (co <= prev_co) sorted = 0;
                            prev_co = co;
                            raw_emitted++;
                            if (cnt < need) pbuf[cnt++] = ((uint64_t)(uint32_t)co << 32) | (uint64_t)b32;
                        }
                    } else {
                        double vd = 0.0;
                        if (!is_raw) {
                            vd = (rx == 1u) ? w1_d : sscm_lut_eval_row(&lut, V, rx);
                            if (ctx->nz_only && vd == 0.0) continue;
                        }
                        for (int64_t d = 0; d < d_cnt; d++) {
                            int32_t co = dup_co ? dup_co[d] : single_co;
                            if (co <= prev_co) sorted = 0;
                            prev_co = co;
                            raw_emitted++;
                            if (cnt < need) {
                                ebuf[cnt].co = co;
                                if (is_raw) ebuf[cnt].raw_u = rx;
                                else ebuf[cnt].val_d = vd;
                                cnt++;
                            }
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
                size_t vend = sscm_vhdr(buf, vpos, R.tile_end[s], m, &H);
                if (vend != R.tile_end[s]) R.corrupt = 1;
                if (!H.all_ones) sscm_values_from_vh(buf, &H, m, sc->vals);
                double vchunk_d[64];
                if (!V->col_of_stored) {
                    const int32_t *SSCM_RESTRICT sos = St->L.src_of_stored;
                    for (uint32_t o = 0; o < m; o += 64u) {
                        unsigned e = (m - o < 64u) ? (m - o) : 64u;
                        const uint32_t *id = sc->ids + o;
                        const uint32_t *vc = H.all_ones ? NULL : (sc->vals + o);
                        sscm_eval_seg_chunk_f64(V, &lut, ro, glo, id, vc, e, 1, vchunk_d);
                        if (use_pack64 && cnt + (size_t)e <= need) {
                            for (unsigned j = 0; j < e; j++) {
                                double vd = vchunk_d[j];
                                if (ctx->nz_only && vd == 0.0) continue;
                                int32_t co = sos[glo + id[j]];
                                if (co <= prev_co) sorted = 0;
                                prev_co = co;
                                pbuf[cnt++] = ((uint64_t)(uint32_t)co << 32) | (uint64_t)sscm_pack_val32_bits(vd, out_kind);
                                raw_emitted++;
                            }
                        } else {
                            for (unsigned j = 0; j < e; j++) {
                                int32_t co = sos[glo + id[j]];
                                double vd = vchunk_d[j];
                                if (ctx->nz_only && vd == 0.0) continue;
                                if (co <= prev_co) sorted = 0;
                                prev_co = co;
                                raw_emitted++;
                                if (cnt < need) {
                                    if (use_pack64) {
                                        pbuf[cnt++] = ((uint64_t)(uint32_t)co << 32) | (uint64_t)sscm_pack_val32_bits(vd, out_kind);
                                    } else {
                                        ebuf[cnt].co = co;
                                        ebuf[cnt].val_d = vd;
                                        cnt++;
                                    }
                                }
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
                            sscm_eval_sids_chunk_f64(V, &lut, ro, sel_sid, H.all_ones ? NULL : sel_v, 64u, 1, vchunk_d);
                            for (unsigned u = 0; u < 64u; u++) {
                                double vd = vchunk_d[u];
                                if (ctx->nz_only && vd == 0.0) continue;
                                int32_t c = sel_co[u];
                                if (c <= prev_co) sorted = 0;
                                prev_co = c;
                                raw_emitted++;
                                if (cnt < need) {
                                    if (use_pack64) pbuf[cnt++] = ((uint64_t)(uint32_t)c << 32) | (uint64_t)sscm_pack_val32_bits(vd, out_kind);
                                    else { ebuf[cnt].co = c; ebuf[cnt].val_d = vd; cnt++; }
                                }
                            }
                            ns = 0u;
                        }
                    }
                    if (ns > 0u) {
                        sscm_eval_sids_chunk_f64(V, &lut, ro, sel_sid, H.all_ones ? NULL : sel_v, ns, 1, vchunk_d);
                        for (unsigned u = 0; u < ns; u++) {
                            double vd = vchunk_d[u];
                            if (ctx->nz_only && vd == 0.0) continue;
                            int32_t c = sel_co[u];
                            if (c <= prev_co) sorted = 0;
                            prev_co = c;
                            raw_emitted++;
                            if (cnt < need) {
                                if (use_pack64) pbuf[cnt++] = ((uint64_t)(uint32_t)c << 32) | (uint64_t)sscm_pack_val32_bits(vd, out_kind);
                                else { ebuf[cnt].co = c; ebuf[cnt].val_d = vd; cnt++; }
                            }
                        }
                    }
                }
                continue;
            }

            uint32_t m = sscm_tile(buf, &R, s, U, sc->ids, sc->vals, sc, NULL);
            for (uint32_t j = 0; j < m; j++) {
                int32_t sid = (int32_t)(glo + sc->ids[j]);
                uint32_t rx = sc->vals[j];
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
                    if (ctx->nz_only && vd == 0.0) continue;
                    if (co <= prev_co) sorted = 0;
                    prev_co = co;
                    raw_emitted++;
                    if (cnt < need) {
                        if (use_pack64) {
                            uint32_t b32 = sscm_pack_val32_bits(vd, out_kind);
                            pbuf[cnt++] = ((uint64_t)(uint32_t)co << 32) | (uint64_t)b32;
                        } else {
                            ebuf[cnt].co = co;
                            ebuf[cnt].val_d = vd;
                            cnt++;
                        }
                    }
                }
            }
        }
        if (R.corrupt || raw_emitted != need) {
            if (use_pack64) {
                for (size_t z = cnt; z < need; z++) pbuf[z] = 0ULL;
            } else {
                for (size_t z = cnt; z < need; z++) { ebuf[z].co = 0; ebuf[z].raw_u = 0u; ebuf[z].val_d = 0.0; }
            }
            cnt = need;
            atomic_claim32(&ctx->err, SSCM_ECORRUPT);
        }

        if (use_pack64) {
            if (!sorted && cnt > 1u) {
                if (cnt <= 32u) {
                    for (size_t i = 1u; i < cnt; i++) {
                        uint64_t x = pbuf[i];
                        uint32_t xco = (uint32_t)(x >> 32);
                        size_t j = i;
                        while (j > 0u && (uint32_t)(pbuf[j - 1u] >> 32) > xco) {
                            pbuf[j] = pbuf[j - 1u];
                            j--;
                        }
                        pbuf[j] = x;
                    }
                } else {
                    if (cnt > tcap) {
                        size_t nc = cnt + (cnt >> 1) + 64u;
                        uint64_t *nt = (uint64_t *)realloc(ptmp, sizeof(uint64_t) * nc);
                        if (!nt) { atomic_claim32(&ctx->err, SSCM_ENOMEM); break; }
                        ptmp = nt;
                        tcap = nc;
                    }
                    sscm_csr_radix_sort_u64(pbuf, ptmp, cnt, n_passes);
                }
            }
            if (ctx->idx_i64) {
                int64_t *SSCM_RESTRICT oi = (int64_t *)ctx->out_indices + p0;
                for (size_t i = 0u; i < cnt; i++) oi[i] = (int64_t)(int32_t)(pbuf[i] >> 32);
            } else {
                int32_t *SSCM_RESTRICT oi = (int32_t *)ctx->out_indices + p0;
                for (size_t i = 0u; i < cnt; i++) oi[i] = (int32_t)(pbuf[i] >> 32);
            }
            if (out_kind == SSCM_OK_BOOL) {
                uint8_t *SSCM_RESTRICT od = (uint8_t *)ctx->out_data + p0;
                for (size_t i = 0u; i < cnt; i++) od[i] = (uint8_t)pbuf[i];
            } else {
                uint32_t *SSCM_RESTRICT od = (uint32_t *)ctx->out_data + p0;
                for (size_t i = 0u; i < cnt; i++) od[i] = (uint32_t)pbuf[i];
            }
        } else {
            if (!sorted && cnt > 1u) {
                if (cnt <= 32u) {
                    for (size_t i = 1u; i < cnt; i++) {
                        sscm_csr_ent x = ebuf[i];
                        size_t j = i;
                        while (j > 0u && ebuf[j - 1u].co > x.co) { ebuf[j] = ebuf[j - 1u]; j--; }
                        ebuf[j] = x;
                    }
                } else {
                    if (cnt > tcap) {
                        size_t nc = cnt + (cnt >> 1) + 64u;
                        sscm_csr_ent *nt = (sscm_csr_ent *)realloc(etmp, sizeof(sscm_csr_ent) * nc);
                        if (!nt) { atomic_claim32(&ctx->err, SSCM_ENOMEM); break; }
                        etmp = nt;
                        tcap = nc;
                    }
                    sscm_csr_radix_sort(ebuf, etmp, cnt, n_passes);
                }
            }
            if (ctx->idx_i64) {
                int64_t *SSCM_RESTRICT oi = (int64_t *)ctx->out_indices + p0;
                for (size_t i = 0u; i < cnt; i++) oi[i] = (int64_t)ebuf[i].co;
            } else {
                int32_t *SSCM_RESTRICT oi = (int32_t *)ctx->out_indices + p0;
                for (size_t i = 0u; i < cnt; i++) oi[i] = ebuf[i].co;
            }
            if (is_raw) {
                for (size_t i = 0u; i < cnt; i++) sscm_write_u32(ctx->out_data, out_kind, p0 + (int64_t)i, ebuf[i].raw_u);
            } else {
                for (size_t i = 0u; i < cnt; i++) sscm_write_val(ctx->out_data, out_kind, p0 + (int64_t)i, ebuf[i].val_d);
            }
        }
        if (sscm_job_stop_often(sc)) break;
    }

    free(ptmp);
    free(pbuf);
    free(etmp);
    free(ebuf);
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
    if (!St->L.tile_row_shift && !nz_only && !V->col_of_stored) {
        int64_t acc = 0;
        for (int64_t ro = 0; ro < N_out; ro++) {
            int64_t sr = sscm_view_stored_row(St, V, ro);
            acc += (int64_t)sscm_cell_nnz_at(St, sr);
            out_indptr[ro + 1] = acc;
        }
        return SSCM_OK;
    }
    sscm_mono_info mono;
    if (nz_only) sscm_build_mono_info(St, V, &mono);
    else memset(&mono, 0, sizeof(mono));
    if (!St->L.tile_row_shift && mono.active && !V->col_of_stored && (N_out <= 4096 || nthreads <= 1)) {
        sscm_row_lut lut = {0};
        int64_t acc = 0;
        int all_fast = 1;
        for (int64_t ro = 0; ro < N_out; ro++) {
            if (V->eval_mode == SSCM_EVAL_LUT16) sscm_lut_init(&lut, V, ro);
            if (!sscm_row_is_strictly_nonzero_ex(V, &mono, &lut, ro)) { all_fast = 0; break; }
            int64_t sr = sscm_view_stored_row(St, V, ro);
            acc += (int64_t)sscm_cell_nnz_at(St, sr);
            out_indptr[ro + 1] = acc;
        }
        if (all_fast) return SSCM_OK;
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
    int rc = sscm_store_with_sos(St, !V->col_of_stored && nz_only, St->L.tile_col_cuts[St->L.n_tile_cols], nt, &St_loc, &tmp_sos);
    if (rc != SSCM_OK) return rc;
    sscm_csr_cnt_ctx ctx = {&St_loc, V, nz_only, &mono, block_rows, out_indptr + 1};
    sscm_scratch_spec spec = {sscm_tile_buf_len(&St_loc), 0u};
    rc = sscm_parallel_for(n_blocks, nt, St_loc.L.tile_row_shift ? sscm_csr_cnt_item_tr : sscm_csr_cnt_item, &ctx, &spec);
    free(tmp_sos);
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
    int64_t n_blocks = (N_out + block_rows - 1) / block_rows;
    if ((int64_t)nt > n_blocks) nt = (int)(n_blocks > 0 ? n_blocks : 1);
    sscm_store St_loc;
    int32_t *tmp_sos = NULL;
    int rc = sscm_store_with_sos(St, !V->col_of_stored, St->L.tile_col_cuts[St->L.n_tile_cols], nt, &St_loc, &tmp_sos);
    if (rc != SSCM_OK) return rc;
    sscm_csr_fill_ctx ctx = {&St_loc, V, nz_only, indptr, out_indices, idx_i64, out_data, out_kind, block_rows, 0};
    sscm_scratch_spec spec = {sscm_tile_buf_len(&St_loc), 0u};
    rc = sscm_parallel_for(n_blocks, nt, St_loc.L.tile_row_shift ? sscm_csr_fill_item_tr : sscm_csr_fill_item, &ctx, &spec);
    free(tmp_sos);
    int err = atomic_get32(&ctx.err);
    return (rc == 0 && err != 0) ? err : rc;
}

/* ---------------------------------------------------------------- 2. CSC Conversion (`sscm_to_csc`) */

/* Sub-tile seek table when extracting `<= 64` columns without decoding full tiles! */
typedef struct {
    int nw[SSCM_MAX_TILE_COLS];
    uint32_t want_local[SSCM_MAX_TILE_COLS][64];
    int32_t want_co[SSCM_MAX_TILE_COLS][64];
} sscm_csc_seek_plan;

static void sscm_build_csc_seek_plan(const sscm_store *St, const sscm_view *V, sscm_csc_seek_plan *P) {
    memset(P, 0, sizeof(*P));
    for (uint64_t mk = V->want_mask; mk; mk &= mk - 1ULL) {
        int s = ctz64(mk);
        int32_t glo = St->L.tile_col_cuts[s], ghi = St->L.tile_col_cuts[s + 1];
        int nw = 0;
        for (int32_t sid = glo; sid < ghi; sid++) {
            int32_t co = V->col_of_stored ? V->col_of_stored[sid] : St->L.src_of_stored[sid];
            if (co >= 0 && nw < 64) {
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
    const uint32_t *wl = P->want_local[s];
    const int32_t *wc = P->want_co[s];
    uint32_t m = R->m[s];
    int tag = R->tag[s];
    uint32_t ranks[64], widx[64];
    size_t vpos = 0u;
    uint32_t nf = 0u;

    if (tag == SSCM_TAG_BITMAP64) {
        uint32_t m_out = 0u;
        nf = sscm_bitmap_seek_many(buf, R->tile_off[s], R->tile_end[s], m, U, wl, nw, need_vals, ranks, widx, &m_out);
        if (m_out == 0u) R->corrupt = 1;
        if (nf && need_vals) vpos = sscm_bitmap_bpos(R->tile_off[s], m, U) + U;
    } else if (tag == SSCM_TAG_SEF64) {
        nf = sscm_sef64_seek_many(buf, R->tile_off[s], R->tile_end[s], m, U, wl, nw, need_vals, ranks, widx, &vpos);
    } else {
        nf = sscm_absef64_seek_many(buf, R->tile_off[s], R->tile_end[s], m, U, wl, nw, need_vals, ranks, widx, &vpos);
    }

    if (nf && need_vals) {
        sscm_vh H;
        size_t end_pos = sscm_vhdr(buf, vpos, R->tile_end[s], m, &H);
        if (end_pos != R->tile_end[s]) R->corrupt = 1;
        for (uint32_t t = 0; t < nf; t++) {
            uint32_t wi = widx[t];
            out_co[t] = wc[wi];
            out_sid[t] = (int32_t)(glo + wl[wi]);
            out_vals[t] = sscm_value_at_vh(buf, &H, m, ranks[t]);
        }
    } else {
        for (uint32_t t = 0; t < nf; t++) {
            uint32_t wi = widx[t];
            out_co[t] = wc[wi];
            out_sid[t] = (int32_t)(glo + wl[wi]);
        }
    }
    return nf;
}

static int sscm_to_csc_indptr(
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
    /* O(G) metadata fast path when all rows are selected and `gene_nnz_exact` holds! */
    if (!nz_only && V->is_full_rows && St->L.gene_nnz_exact) {
        int64_t *col_cnt = out_indptr + 1;
        memset(col_cnt, 0, sizeof(int64_t) * (size_t)G_out);
        if (!V->col_of_stored) {
            sscm_sos_iter it;
            sscm_sos_iter_init(&it, St, St->L.tile_col_cuts[St->L.n_tile_cols]);
            const int32_t *chunk;
            int32_t sid0, cnt;
            while (sscm_sos_iter_next(&it, &chunk, &sid0, &cnt)) {
                for (int32_t i = 0; i < cnt; i++) {
                    int64_t gn = (int64_t)sscm_gene_nnz_st_at(St, sid0 + i);
                    if (gn) col_cnt[chunk[i]] = gn;
                }
            }
        } else {
            int32_t gnz = St->L.tile_col_cuts[St->L.n_tile_cols];
            for (int32_t sid = 0; sid < gnz; sid++) {
                int64_t gn = (int64_t)sscm_gene_nnz_st_at(St, sid);
                if (!gn) continue;
                if (!V->has_dup_cols) {
                    int32_t co = V->col_of_stored[sid];
                    if (co >= 0) col_cnt[co] = gn;
                } else {
                    for (int64_t d = V->col_dup_ptr[sid]; d < V->col_dup_ptr[sid + 1]; d++) {
                        col_cnt[V->col_dup_out[d]] += gn;
                    }
                }
            }
        }
        for (int64_t c = 0; c < G_out; c++) out_indptr[c + 1] += out_indptr[c];
        return SSCM_OK;
    }
    int rc = sscm_reduce(St, V, nz_only, nthreads, NULL, NULL, NULL, NULL, NULL,
                         NULL, NULL, out_indptr + 1, NULL, NULL);
    if (rc != SSCM_OK) return rc;
    for (int64_t c = 0; c < G_out; c++) out_indptr[c + 1] += out_indptr[c];
    return SSCM_OK;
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
    uint32_t *blk_cnt;     /* [n_blocks * win_cols] in pass 0 */
    int64_t *blk_cur;      /* [n_blocks * win_cols] in pass 1 */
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

    uint32_t *cnt_row = (ctx->pass == 0) ? (ctx->blk_cnt + (size_t)blk * win_w) : NULL;
    int64_t *cur_row = (ctx->pass == 1) ? (ctx->blk_cur + (size_t)blk * win_w) : NULL;
    sscm_row_lut lut = {0};
    int32_t seek_co[64];
    int32_t seek_sid[64];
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
        if ((ctx->pass == 1 || ctx->nz_only) && V->eval_mode == SSCM_EVAL_LUT16) sscm_lut_init(&lut, V, ro);
        int row_nz = (!ctx->nz_only) || sscm_row_is_strictly_nonzero_ex(V, ctx->mono, &lut, ro);
        int need_v = (ctx->pass == 1 || !row_nz);

        for (; mk; mk &= mk - 1ULL) {
            int s = ctz64(mk);
            uint32_t glo = (uint32_t)St->L.tile_col_cuts[s];
            uint32_t U = sscm_tile_cols(St, s);

            if (ctx->use_seek) {
                uint32_t nf = sscm_seek_seg_entries(buf, &R, s, glo, U, ctx->seek_plan, need_v, sc,
                                                    seek_co, seek_sid, seek_v);
                for (uint32_t t = 0; t < nf; t++) {
                    int32_t co = seek_co[t];
                    if (co < c_lo || co >= c_hi) continue;
                    int32_t sid = seek_sid[t];
                    if (ctx->pass == 0) {
                        if (row_nz || sscm_eval_entry(V, &lut, ro, co, sid, seek_v[t]) != 0.0) {
                            cnt_row[co - c_lo]++;
                        }
                    } else if (is_raw) {
                        int64_t pos = cur_row[co - c_lo]++;
                        if (ctx->idx_i64) ((int64_t *)ctx->out_indices)[pos] = ro;
                        else ((int32_t *)ctx->out_indices)[pos] = (int32_t)ro;
                        sscm_write_u32(ctx->out_data, ctx->out_kind, pos, seek_v[t]);
                    } else {
                        double vd = sscm_eval_entry(V, &lut, ro, co, sid, seek_v[t]);
                        if (ctx->nz_only && vd == 0.0) continue;
                        int64_t pos = cur_row[co - c_lo]++;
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
                if (ctx->pass == 0 && row_nz) {
                    if (!V->col_of_stored) {
                        const int32_t *SSCM_RESTRICT sos = St->L.src_of_stored;
                        for (uint32_t j = 0; j < m; j++) {
                            int32_t co = sos[glo + sc->ids[j]];
                            if (co >= c_lo && co < c_hi) cnt_row[co - c_lo]++;
                        }
                    } else {
                        const int32_t *SSCM_RESTRICT cos = V->col_of_stored;
                        for (uint32_t j = 0; j < m; j++) {
                            int32_t co = cos[glo + sc->ids[j]];
                            if (co >= c_lo && co < c_hi) cnt_row[co - c_lo]++;
                        }
                    }
                    continue;
                }
                sscm_vh H;
                size_t vend = sscm_vhdr(buf, vpos, R.tile_end[s], m, &H);
                if (vend != R.tile_end[s]) R.corrupt = 1;
                if (!H.all_ones) sscm_values_from_vh(buf, &H, m, sc->vals);
                if (ctx->pass == 1 && is_raw) {
                    const int32_t *SSCM_RESTRICT cmap = V->col_of_stored ? V->col_of_stored : St->L.src_of_stored;
                    for (uint32_t j = 0; j < m; j++) {
                        int32_t co = cmap[glo + sc->ids[j]];
                        if (co < c_lo || co >= c_hi) continue;
                        int64_t pos = cur_row[co - c_lo]++;
                        if (ctx->idx_i64) ((int64_t *)ctx->out_indices)[pos] = ro;
                        else ((int32_t *)ctx->out_indices)[pos] = (int32_t)ro;
                        sscm_write_u32(ctx->out_data, ctx->out_kind, pos, H.all_ones ? 1u : sc->vals[j]);
                    }
                    continue;
                }
                const int32_t *SSCM_RESTRICT cmap = V->col_of_stored ? V->col_of_stored : St->L.src_of_stored;
                int32_t sel_co[64];
                int32_t sel_sid[64];
                uint32_t sel_v[64];
                double vchunk_d[64];
                unsigned ns = 0u;
                for (uint32_t j = 0; j < m; j++) {
                    int32_t sid = (int32_t)(glo + sc->ids[j]);
                    int32_t co = cmap[sid];
                    if (co < c_lo || co >= c_hi) continue;
                    sel_co[ns] = co;
                    sel_sid[ns] = sid;
                    if (!H.all_ones) sel_v[ns] = sc->vals[j];
                    if (++ns == 64u) {
                        sscm_eval_sids_chunk_f64(V, &lut, ro, sel_sid, H.all_ones ? NULL : sel_v, 64u, 1, vchunk_d);
                        for (unsigned u = 0; u < 64u; u++) {
                            double vd = vchunk_d[u];
                            if (ctx->nz_only && vd == 0.0) continue;
                            int32_t c = sel_co[u];
                            if (ctx->pass == 0) {
                                cnt_row[c - c_lo]++;
                            } else {
                                int64_t pos = cur_row[c - c_lo]++;
                                if (ctx->idx_i64) ((int64_t *)ctx->out_indices)[pos] = ro;
                                else ((int32_t *)ctx->out_indices)[pos] = (int32_t)ro;
                                sscm_write_val(ctx->out_data, ctx->out_kind, pos, vd);
                            }
                        }
                        ns = 0u;
                    }
                }
                if (ns > 0u) {
                    sscm_eval_sids_chunk_f64(V, &lut, ro, sel_sid, H.all_ones ? NULL : sel_v, ns, 1, vchunk_d);
                    for (unsigned u = 0; u < ns; u++) {
                        double vd = vchunk_d[u];
                        if (ctx->nz_only && vd == 0.0) continue;
                        int32_t c = sel_co[u];
                        if (ctx->pass == 0) {
                            cnt_row[c - c_lo]++;
                        } else {
                            int64_t pos = cur_row[c - c_lo]++;
                            if (ctx->idx_i64) ((int64_t *)ctx->out_indices)[pos] = ro;
                            else ((int32_t *)ctx->out_indices)[pos] = (int32_t)ro;
                            sscm_write_val(ctx->out_data, ctx->out_kind, pos, vd);
                        }
                    }
                }
                continue;
            }

            uint32_t m = sscm_tile(buf, &R, s, U, sc->ids, need_v ? sc->vals : NULL, sc, NULL);
            for (uint32_t j = 0; j < m; j++) {
                int32_t sid = (int32_t)(glo + sc->ids[j]);
                uint32_t rx = (ctx->pass == 1 || ctx->nz_only) ? sc->vals[j] : 1u;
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
        }
        if (R.corrupt) {
            atomic_claim32(&ctx->err, SSCM_ECORRUPT);
            return;
        }
        if (sscm_job_stop_often(sc)) return;
    }
}

static int sscm_to_csc_fill(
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
    if (St->L.tile_row_shift > 0u) {
        int64_t tr_align = (int64_t)1 << St->L.tile_row_shift;
        block_rows = (block_rows + tr_align - 1) & ~(tr_align - 1);
    }
    int64_t n_blocks = (N_out + block_rows - 1) / block_rows;

    int use_seek = (!St->L.tile_row_shift && G_out <= 64 && !V->has_dup_cols);
    sscm_store St_loc;
    int32_t *tmp_sos = NULL;
    int rc = sscm_store_with_sos(St, !V->col_of_stored, St->L.G, nt, &St_loc, &tmp_sos);
    if (rc != SSCM_OK) return rc;
    St = &St_loc;

    sscm_csc_seek_plan seek_plan;
    if (use_seek) sscm_build_csc_seek_plan(St, V, &seek_plan);
    sscm_mono_info mono;
    if (nz_only) sscm_build_mono_info(St, V, &mono);
    else memset(&mono, 0, sizeof(mono));

    /* Cap `blk_cur` (`8 B` per `(block, col)`) to `<= 48 MiB` via column windowing if `n_blocks * G_out` is huge */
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
        rc = sscm_parallel_for(n_blocks, nt, St->L.tile_row_shift ? sscm_csc_win_item_tr : sscm_csc_win_item, &ctx, &spec);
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
        rc = sscm_parallel_for(n_blocks, nt, St->L.tile_row_shift ? sscm_csc_win_item_tr : sscm_csc_win_item, &ctx, &spec);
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
} sscm_dense_ctx;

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
    size_t esz = sscm_kind_elem_size(out_kind);

    if (!ctx->col_major) {
        memset((char *)ctx->out + (size_t)(r0 * G_out) * esz, 0, (size_t)((r1 - r0) * G_out) * esz);
    }

    sscm_row_lut lut = {0};
    int32_t seek_co[64];
    int32_t seek_sid[64];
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
        if (V->eval_mode == SSCM_EVAL_LUT16) sscm_lut_init(&lut, V, ro);
        double w1_d = is_raw ? 1.0 : lut.w1;
        float w1_f32 = is_raw ? 1.0f : lut.w1_f32;
        for (; mk; mk &= mk - 1ULL) {
            int s = ctz64(mk);
            uint32_t glo = (uint32_t)St->L.tile_col_cuts[s];
            uint32_t U = sscm_tile_cols(St, s);
            if (ctx->use_seek) {
                uint32_t nf = sscm_seek_seg_entries(buf, &R, s, glo, U, ctx->seek_plan, 1, sc,
                                                    seek_co, seek_sid, seek_v);
                for (uint32_t t = 0; t < nf; t++) {
                    int32_t co = seek_co[t];
                    int32_t sid = seek_sid[t];
                    int64_t dst = ctx->col_major ? ((int64_t)co * N_out + ro) : (ro * G_out + (int64_t)co);
                    if (is_raw) sscm_write_u32(ctx->out, out_kind, dst, seek_v[t]);
                    else sscm_write_val(ctx->out, out_kind, dst, sscm_eval_entry(V, &lut, ro, co, sid, seek_v[t]));
                }
                continue;
            }
            if (row_uniform_one) {
                size_t vpos = 0u;
                uint32_t m = sscm_tile(buf, &R, s, U, sc->ids, NULL, sc, &vpos);
                if (!m) continue;
                sscm_vh H;
                sscm_vhdr(buf, vpos, R.tile_end[s], m, &H);
                if (H.all_ones) {
                    if (!ctx->col_major && out_kind == SSCM_OK_F32 && !V->has_dup_cols) {
                        float *SSCM_RESTRICT rptr = (float *)ctx->out + ro * G_out;
                        if (!V->col_of_stored) {
                            const int32_t *SSCM_RESTRICT sos = St->L.src_of_stored;
                            for (uint32_t j = 0; j < m; j++) rptr[sos[glo + sc->ids[j]]] = w1_f32;
                        } else {
                            const int32_t *SSCM_RESTRICT cos = V->col_of_stored;
                            for (uint32_t j = 0; j < m; j++) {
                                int32_t co = cos[glo + sc->ids[j]];
                                if (co >= 0) rptr[co] = w1_f32;
                            }
                        }
                    } else if (!ctx->col_major && out_kind == SSCM_OK_F64 && !V->has_dup_cols) {
                        double *SSCM_RESTRICT rptr = (double *)ctx->out + ro * G_out;
                        if (!V->col_of_stored) {
                            const int32_t *SSCM_RESTRICT sos = St->L.src_of_stored;
                            for (uint32_t j = 0; j < m; j++) rptr[sos[glo + sc->ids[j]]] = w1_d;
                        } else {
                            const int32_t *SSCM_RESTRICT cos = V->col_of_stored;
                            for (uint32_t j = 0; j < m; j++) {
                                int32_t co = cos[glo + sc->ids[j]];
                                if (co >= 0) rptr[co] = w1_d;
                            }
                        }
                    } else {
                        for (uint32_t j = 0; j < m; j++) {
                            int32_t sid = (int32_t)(glo + sc->ids[j]);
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
                                if (is_raw) sscm_write_u32(ctx->out, out_kind, dst, 1u);
                                else sscm_write_val(ctx->out, out_kind, dst, w1_d);
                            }
                        }
                    }
                    continue;
                }
                sscm_values_from_vh(buf, &H, m, sc->vals);
                if (!ctx->col_major && out_kind == SSCM_OK_F32 && !V->has_dup_cols) {
                    float *SSCM_RESTRICT rptr = (float *)ctx->out + ro * G_out;
                    float vchunk_f[64];
                    if (!V->col_of_stored) {
                        const int32_t *SSCM_RESTRICT sos = St->L.src_of_stored;
                        for (uint32_t o = 0; o < m; o += 64u) {
                            unsigned e = (m - o < 64u) ? (m - o) : 64u;
                            if (is_raw) {
                                for (unsigned j = 0; j < e; j++) rptr[sos[glo + sc->ids[o + j]]] = (float)sc->vals[o + j];
                            } else {
                                sscm_eval_lut_chunk_f32(&lut, V, sc->vals + o, vchunk_f, e);
                                for (unsigned j = 0; j < e; j++) rptr[sos[glo + sc->ids[o + j]]] = vchunk_f[j];
                            }
                        }
                    } else {
                        const int32_t *SSCM_RESTRICT cos = V->col_of_stored;
                        if (is_raw) {
                            for (uint32_t j = 0; j < m; j++) {
                                int32_t co = cos[glo + sc->ids[j]];
                                if (co >= 0) rptr[co] = (float)sc->vals[j];
                            }
                        } else {
                            int32_t sel_co[64];
                            uint32_t sel_v[64];
                            unsigned ns = 0u;
                            for (uint32_t j = 0; j < m; j++) {
                                int32_t co = cos[glo + sc->ids[j]];
                                if (co < 0) continue;
                                sel_co[ns] = co;
                                sel_v[ns] = sc->vals[j];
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
                    continue;
                }
                if (!ctx->col_major && out_kind == SSCM_OK_F64 && !V->has_dup_cols) {
                    double *SSCM_RESTRICT rptr = (double *)ctx->out + ro * G_out;
                    double vchunk_d[64];
                    if (!V->col_of_stored) {
                        const int32_t *SSCM_RESTRICT sos = St->L.src_of_stored;
                        for (uint32_t o = 0; o < m; o += 64u) {
                            unsigned e = (m - o < 64u) ? (m - o) : 64u;
                            if (is_raw) vmath_u32_to_f64(sc->vals + o, vchunk_d, e);
                            else sscm_eval_lut_chunk_f64(&lut, V, sc->vals + o, vchunk_d, e);
                            for (unsigned j = 0; j < e; j++) rptr[sos[glo + sc->ids[o + j]]] = vchunk_d[j];
                        }
                    } else {
                        const int32_t *SSCM_RESTRICT cos = V->col_of_stored;
                        if (is_raw) {
                            for (uint32_t j = 0; j < m; j++) {
                                int32_t co = cos[glo + sc->ids[j]];
                                if (co >= 0) rptr[co] = (double)sc->vals[j];
                            }
                        } else {
                            int32_t sel_co[64];
                            uint32_t sel_v[64];
                            unsigned ns = 0u;
                            for (uint32_t j = 0; j < m; j++) {
                                int32_t co = cos[glo + sc->ids[j]];
                                if (co < 0) continue;
                                sel_co[ns] = co;
                                sel_v[ns] = sc->vals[j];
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
                    continue;
                }
                for (uint32_t j = 0; j < m; j++) {
                    int32_t sid = (int32_t)(glo + sc->ids[j]);
                    uint32_t rx = sc->vals[j];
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
                    double vd = (!is_raw) ? ((rx == 1u) ? w1_d : sscm_lut_eval_row(&lut, V, rx)) : 0.0;
                    for (int64_t d = 0; d < d_cnt; d++) {
                        int32_t co = dup_co ? dup_co[d] : single_co;
                        int64_t dst = ctx->col_major ? ((int64_t)co * N_out + ro) : (ro * G_out + (int64_t)co);
                        if (is_raw) sscm_write_u32(ctx->out, out_kind, dst, rx);
                        else sscm_write_val(ctx->out, out_kind, dst, vd);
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
                double vchunk_d[64];
                if (!V->col_of_stored) {
                    const int32_t *SSCM_RESTRICT sos = St->L.src_of_stored;
                    for (uint32_t o = 0; o < m; o += 64u) {
                        unsigned e = (m - o < 64u) ? (m - o) : 64u;
                        const uint32_t *id = sc->ids + o;
                        const uint32_t *vc = H.all_ones ? NULL : (sc->vals + o);
                        sscm_eval_seg_chunk_f64(V, &lut, ro, glo, id, vc, e, 1, vchunk_d);
                        if (!ctx->col_major && out_kind == SSCM_OK_F32) {
                            float *SSCM_RESTRICT rptr = (float *)ctx->out + ro * G_out;
                            for (unsigned j = 0; j < e; j++) rptr[sos[glo + id[j]]] = (float)vchunk_d[j];
                        } else if (!ctx->col_major && out_kind == SSCM_OK_F64) {
                            double *SSCM_RESTRICT rptr = (double *)ctx->out + ro * G_out;
                            for (unsigned j = 0; j < e; j++) rptr[sos[glo + id[j]]] = vchunk_d[j];
                        } else {
                            for (unsigned j = 0; j < e; j++) {
                                int32_t co = sos[glo + id[j]];
                                int64_t dst = ctx->col_major ? ((int64_t)co * N_out + ro) : (ro * G_out + (int64_t)co);
                                sscm_write_val(ctx->out, out_kind, dst, vchunk_d[j]);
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
                            sscm_eval_sids_chunk_f64(V, &lut, ro, sel_sid, H.all_ones ? NULL : sel_v, 64u, 1, vchunk_d);
                            if (!ctx->col_major && out_kind == SSCM_OK_F32) {
                                float *SSCM_RESTRICT rptr = (float *)ctx->out + ro * G_out;
                                for (unsigned u = 0; u < 64u; u++) rptr[sel_co[u]] = (float)vchunk_d[u];
                            } else if (!ctx->col_major && out_kind == SSCM_OK_F64) {
                                double *SSCM_RESTRICT rptr = (double *)ctx->out + ro * G_out;
                                for (unsigned u = 0; u < 64u; u++) rptr[sel_co[u]] = vchunk_d[u];
                            } else {
                                for (unsigned u = 0; u < 64u; u++) {
                                    int32_t c = sel_co[u];
                                    int64_t dst = ctx->col_major ? ((int64_t)c * N_out + ro) : (ro * G_out + (int64_t)c);
                                    sscm_write_val(ctx->out, out_kind, dst, vchunk_d[u]);
                                }
                            }
                            ns = 0u;
                        }
                    }
                    if (ns > 0u) {
                        sscm_eval_sids_chunk_f64(V, &lut, ro, sel_sid, H.all_ones ? NULL : sel_v, ns, 1, vchunk_d);
                        if (!ctx->col_major && out_kind == SSCM_OK_F32) {
                            float *SSCM_RESTRICT rptr = (float *)ctx->out + ro * G_out;
                            for (unsigned u = 0; u < ns; u++) rptr[sel_co[u]] = (float)vchunk_d[u];
                        } else if (!ctx->col_major && out_kind == SSCM_OK_F64) {
                            double *SSCM_RESTRICT rptr = (double *)ctx->out + ro * G_out;
                            for (unsigned u = 0; u < ns; u++) rptr[sel_co[u]] = vchunk_d[u];
                        } else {
                            for (unsigned u = 0; u < ns; u++) {
                                int32_t c = sel_co[u];
                                int64_t dst = ctx->col_major ? ((int64_t)c * N_out + ro) : (ro * G_out + (int64_t)c);
                                sscm_write_val(ctx->out, out_kind, dst, vchunk_d[u]);
                            }
                        }
                    }
                }
                continue;
            }
            uint32_t m = sscm_tile(buf, &R, s, U, sc->ids, sc->vals, sc, NULL);
            for (uint32_t j = 0; j < m; j++) {
                int32_t sid = (int32_t)(glo + sc->ids[j]);
                uint32_t rx = sc->vals[j];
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
                    int64_t dst = ctx->col_major ? ((int64_t)co * N_out + ro) : (ro * G_out + (int64_t)co);
                    if (is_raw) sscm_write_u32(ctx->out, out_kind, dst, rx);
                    else sscm_write_val(ctx->out, out_kind, dst, sscm_eval_entry(V, &lut, ro, co, sid, rx));
                }
            }
        }
        if (sscm_job_stop_often(sc)) return;
    }
}

static int sscm_to_dense(
    const sscm_store *St, const sscm_view *V, void *out, int out_kind, int col_major, int nthreads
) {
    const int64_t N_out = V->n_out_rows;
    const int64_t G_out = V->n_out_cols;
    if (N_out == 0 || G_out == 0) return SSCM_OK;
    size_t esz = sscm_kind_elem_size(out_kind);
    if (col_major || St->total_nnz == 0ULL || V->want_mask == 0ULL) {
        memset(out, 0, (size_t)N_out * (size_t)G_out * esz);
        if (St->total_nnz == 0ULL || V->want_mask == 0ULL) return SSCM_OK;
    }
    int nt = nthreads < 1 ? 1 : (nthreads > SSCM_MAXT ? SSCM_MAXT : nthreads);
    int64_t block_rows = 256;
    if (N_out / block_rows < (int64_t)nt * 2) {
        block_rows = N_out / ((int64_t)nt * 4);
        if (block_rows < 32) block_rows = 32;
    }
    if (St->L.tile_row_shift > 0u) {
        int64_t tr_align = (int64_t)1 << St->L.tile_row_shift;
        block_rows = (block_rows + tr_align - 1) & ~(tr_align - 1);
    }
    int64_t n_blocks = (N_out + block_rows - 1) / block_rows;
    int use_seek = (!St->L.tile_row_shift && G_out <= 64 && V->col_of_stored != NULL && !V->has_dup_cols && St->L.G > 128);
    sscm_store St_loc;
    int32_t *tmp_sos = NULL;
    int rc = sscm_store_with_sos(St, !V->col_of_stored, St->L.tile_col_cuts[St->L.n_tile_cols], nt, &St_loc, &tmp_sos);
    if (rc != SSCM_OK) return rc;
    sscm_csc_seek_plan seek_plan;
    if (use_seek) sscm_build_csc_seek_plan(&St_loc, V, &seek_plan);
    sscm_dense_ctx ctx = {&St_loc, V, use_seek, use_seek ? &seek_plan : NULL, out, out_kind, col_major, block_rows};
    sscm_scratch_spec spec = {sscm_tile_buf_len(&St_loc), 0u};
    rc = sscm_parallel_for(n_blocks, nt, St_loc.L.tile_row_shift ? sscm_dense_item_tr : sscm_dense_item, &ctx, &spec);
    free(tmp_sos);
    return rc;
}

#endif /* SSCM_OPS_CONVERT_H */
