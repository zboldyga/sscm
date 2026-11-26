/* ops_spmm_tmpl.h: Type-generic C11 include-template instantiated for `float` (`_f32`) and `double` (`_f64`)
   inside `ops_spmm.h`. Eliminates duplicated `SSCM_OK_F32` / `SSCM_OK_F64` SpMM & rSpMM inner loops with
   zero runtime dispatch overhead and identical `-ffp-contract=off` IEEE-754 rounding semantics. */

#if !defined(SSCM_SCALAR) || !defined(SSCM_SFX)
#error "ops_spmm_tmpl.h must be included with SSCM_SCALAR and SSCM_SFX defined"
#endif

#ifndef SSCM_VEC_LOOP
#if defined(__clang__)
#if defined(__has_feature)
#if __has_feature(address_sanitizer) || __has_feature(thread_sanitizer) || defined(__SANITIZE_ADDRESS__)
#define SSCM_VEC_LOOP
#endif
#endif
#ifndef SSCM_VEC_LOOP
#define SSCM_VEC_LOOP _Pragma("clang loop vectorize(enable)")
#endif
#elif defined(__GNUC__)
#define SSCM_VEC_LOOP _Pragma("GCC ivdep")
#else
#define SSCM_VEC_LOOP
#endif
#endif

SSCM_INLINE unsigned SSCM_SFX(sscm_spmm_eval_gt1)(
    sscm_row_lut *L, const sscm_view *V, uint64_t gt1, unsigned e, const uint32_t vv[64],
    uint8_t pos_out[64], SSCM_SCALAR wv_out[64]
) {
    if (sizeof(SSCM_SCALAR) == sizeof(float)) {
        return sscm_eval_gt1_f32(L, V, gt1, e, vv, pos_out, (float *)wv_out);
    }
    return sscm_eval_gt1_f64(L, V, gt1, e, vv, pos_out, (double *)wv_out);
}

SSCM_INLINE void SSCM_SFX(sscm_spmm_inline_chunk)(
    const sscm_view *V, int64_t ro, uint32_t glo, const uint32_t *ids, const uint32_t *vals,
    unsigned e, SSCM_SCALAR wv_out[64]
) {
    if (sizeof(SSCM_SCALAR) == sizeof(float)) {
        sscm_eval_seg_chunk_f32(V, NULL, ro, glo, ids, vals, e, 0, (float *)wv_out);
    } else {
        sscm_eval_seg_chunk_f64(V, NULL, ro, glo, ids, vals, e, 0, (double *)wv_out);
    }
}

SSCM_INLINE void SSCM_SFX(sscm_spmm_inline_sids_chunk)(
    const sscm_view *V, int64_t ro, const int32_t *sids, const uint32_t *vals,
    unsigned e, SSCM_SCALAR wv_out[64]
) {
    if (sizeof(SSCM_SCALAR) == sizeof(float)) {
        sscm_eval_sids_chunk_f32(V, NULL, ro, sids, vals, e, 0, (float *)wv_out);
    } else {
        sscm_eval_sids_chunk_f64(V, NULL, ro, sids, vals, e, 0, (double *)wv_out);
    }
}

static inline void SSCM_SFX(sscm_matmul_fast_tile)(
    const sscm_matmul_ctx *ctx, const sscm_store *St, const sscm_view *V,
    sscm_rec *Rs, const uint8_t *const *bufs, sscm_row_lut *luts, const double *w1_d,
    int64_t cb0, int nb, uint64_t any_mask, sscm_scratch *sc
) {
    const int K = ctx->ncols;
    const SSCM_SCALAR *SSCM_RESTRICT W_st = (const SSCM_SCALAR *)ctx->W_st;
    SSCM_SCALAR *SSCM_RESTRICT acc1 = (SSCM_SCALAR *)sc->extra;
    const int is_inline = (V->eval_mode == SSCM_EVAL_INLINE);
    uint32_t vv[64];
    uint8_t gpos[64];
    SSCM_SCALAR wv_arr[64];

    for (uint64_t smk = any_mask; smk; smk &= smk - 1ULL) {
        int s = ctz64(smk);
        uint32_t glo = (uint32_t)St->L.tile_col_cuts[s];
        uint32_t U = sscm_tile_cols(St, s);
        const int tile_col_all = V->col_of_stored ? V->tile_col_all[s] : 1;

        for (int bi = 0; bi < nb; bi++) {
            if (!((Rs[bi].tile_mask >> s) & 1ULL)) continue;
            size_t vpos = 0u;
            uint32_t m = sscm_tile(bufs[bi], &Rs[bi], s, U, sc->ids, NULL, sc, &vpos);
            if (!m) continue;
            sscm_vh H;
            sscm_vhdr(bufs[bi], vpos, Rs[bi].tile_end[s], m, &H);

            int64_t ro = cb0 + bi;
            SSCM_SCALAR *SSCM_RESTRICT yrow = (SSCM_SCALAR *)ctx->Y + ro * ctx->ldy;

            if (is_inline) {
                if (!H.all_ones) sscm_values_from_vh(bufs[bi], &H, m, sc->vals);
                if (tile_col_all) {
                    for (uint32_t o = 0; o < m; o += 64u) {
                        unsigned e = (m - o < 64u) ? (m - o) : 64u;
                        const uint32_t *id = sc->ids + o;
                        const uint32_t *vc = H.all_ones ? NULL : (sc->vals + o);
                        SSCM_SFX(sscm_spmm_inline_chunk)(V, ro, glo, id, vc, e, wv_arr);
                        for (unsigned j = 0; j < e; j++) {
                            SSCM_SCALAR wv = wv_arr[j];
                            const SSCM_SCALAR *SSCM_RESTRICT wr = W_st + (size_t)(glo + id[j]) * (size_t)K;
                            SSCM_VEC_LOOP
                            for (int k = 0; k < K; k++) yrow[k] += wv * wr[k];
                        }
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
                            SSCM_SFX(sscm_spmm_inline_sids_chunk)(V, ro, sel_sid, H.all_ones ? NULL : sel_v, 64u, wv_arr);
                            for (unsigned u = 0; u < 64u; u++) {
                                SSCM_SCALAR wv = wv_arr[u];
                                const SSCM_SCALAR *SSCM_RESTRICT wr = W_st + (size_t)sel_sid[u] * (size_t)K;
                                SSCM_VEC_LOOP
                                for (int k = 0; k < K; k++) yrow[k] += wv * wr[k];
                            }
                            ns = 0u;
                        }
                    }
                    if (ns > 0u) {
                        SSCM_SFX(sscm_spmm_inline_sids_chunk)(V, ro, sel_sid, H.all_ones ? NULL : sel_v, ns, wv_arr);
                        for (unsigned u = 0; u < ns; u++) {
                            SSCM_SCALAR wv = wv_arr[u];
                            const SSCM_SCALAR *SSCM_RESTRICT wr = W_st + (size_t)sel_sid[u] * (size_t)K;
                            SSCM_VEC_LOOP
                            for (int k = 0; k < K; k++) yrow[k] += wv * wr[k];
                        }
                    }
                }
                continue;
            }

            SSCM_SCALAR w1 = (SSCM_SCALAR)w1_d[bi];
            memset(acc1, 0, sizeof(SSCM_SCALAR) * (size_t)K);

            if (H.all_ones) {
                if (tile_col_all) {
                    for (uint32_t j = 0; j < m; j++) {
                        const SSCM_SCALAR *SSCM_RESTRICT wr = W_st + (size_t)(glo + sc->ids[j]) * (size_t)K;
                        SSCM_VEC_LOOP
                        for (int k = 0; k < K; k++) acc1[k] += wr[k];
                    }
                } else {
                    for (uint32_t j = 0; j < m; j++) {
                        uint32_t sid = glo + sc->ids[j];
                        if (V->col_of_stored[sid] < 0) continue;
                        const SSCM_SCALAR *SSCM_RESTRICT wr = W_st + (size_t)sid * (size_t)K;
                        SSCM_VEC_LOOP
                        for (int k = 0; k < K; k++) acc1[k] += wr[k];
                    }
                }
                SSCM_VEC_LOOP
                for (int k = 0; k < K; k++) yrow[k] += w1 * acc1[k];
                continue;
            }

            uint32_t rk = 0u, ov_cur = 0u, next_ov_idx = ~0u, next_ov_val = 0u;
            if (H.n_ovf && H.ovf_mode == 0u) next_ov_idx = sscm_ovf_read(bufs[bi], &H, 0u, m, &next_ov_val);

            for (uint32_t o = 0; o < m; o += 64u) {
                unsigned e = (m - o < 64u) ? (m - o) : 64u;
                const uint32_t *id = sc->ids + o;
                uint64_t gt1 = sscm_vchunk_gt1(bufs[bi], &H, m, o, e, &rk, &ov_cur, &next_ov_idx, &next_ov_val, vv);
                if (gt1 == 0ULL) {
                    if (tile_col_all) {
                        for (unsigned j = 0; j < e; j++) {
                            const SSCM_SCALAR *SSCM_RESTRICT wr = W_st + (size_t)(glo + id[j]) * (size_t)K;
                            SSCM_VEC_LOOP
                            for (int k = 0; k < K; k++) acc1[k] += wr[k];
                        }
                    } else {
                        for (unsigned j = 0; j < e; j++) {
                            uint32_t sid = glo + id[j];
                            if (V->col_of_stored[sid] < 0) continue;
                            const SSCM_SCALAR *SSCM_RESTRICT wr = W_st + (size_t)sid * (size_t)K;
                            SSCM_VEC_LOOP
                            for (int k = 0; k < K; k++) acc1[k] += wr[k];
                        }
                    }
                } else {
                    uint64_t eq = (~gt1) & sscm_lowmask(e);
                    if (tile_col_all) {
                        for (; eq; eq &= eq - 1ULL) {
                            unsigned u = (unsigned)ctz64(eq);
                            const SSCM_SCALAR *SSCM_RESTRICT wr = W_st + (size_t)(glo + id[u]) * (size_t)K;
                            SSCM_VEC_LOOP
                            for (int k = 0; k < K; k++) acc1[k] += wr[k];
                        }
                    } else {
                        for (; eq; eq &= eq - 1ULL) {
                            unsigned u = (unsigned)ctz64(eq);
                            uint32_t sid = glo + id[u];
                            if (V->col_of_stored[sid] < 0) continue;
                            const SSCM_SCALAR *SSCM_RESTRICT wr = W_st + (size_t)sid * (size_t)K;
                            SSCM_VEC_LOOP
                            for (int k = 0; k < K; k++) acc1[k] += wr[k];
                        }
                        for (uint64_t w = gt1; w; w &= w - 1ULL) {
                            unsigned u = (unsigned)ctz64(w);
                            if (V->col_of_stored[glo + id[u]] < 0) gt1 &= ~(1ULL << u);
                        }
                        if (!gt1) continue;
                    }
                    if (V->eval_mode == SSCM_EVAL_RAW) {
                        for (; gt1; gt1 &= gt1 - 1ULL) {
                            unsigned u = (unsigned)ctz64(gt1);
                            uint32_t sid = glo + id[u];
                            SSCM_SCALAR wv = (SSCM_SCALAR)vv[u];
                            const SSCM_SCALAR *SSCM_RESTRICT wr = W_st + (size_t)sid * (size_t)K;
                            SSCM_VEC_LOOP
                            for (int k = 0; k < K; k++) yrow[k] += wv * wr[k];
                        }
                    } else {
                        uint64_t cold = gt1;
                        if (!luts[bi].has_hi && !luts[bi].has_c) {
                            uint64_t vm = luts[bi].valid_mask;
                            const double *SSCM_RESTRICT tbl = luts[bi].lut;
                            cold = 0ULL;
                            for (uint64_t w = gt1; w; w &= w - 1ULL) {
                                unsigned u = (unsigned)ctz64(w);
                                uint32_t x = vv[u];
                                if (SSCM_LIKELY(x < 64u && ((vm >> x) & 1ULL))) {
                                    uint32_t sid = glo + id[u];
                                    SSCM_SCALAR wv = (SSCM_SCALAR)tbl[x];
                                    const SSCM_SCALAR *SSCM_RESTRICT wr = W_st + (size_t)sid * (size_t)K;
                                    SSCM_VEC_LOOP
                                    for (int k = 0; k < K; k++) yrow[k] += wv * wr[k];
                                } else {
                                    cold |= (1ULL << u);
                                }
                            }
                        }
                        if (cold) {
                            unsigned ng = SSCM_SFX(sscm_spmm_eval_gt1)(&luts[bi], V, cold, e, vv, gpos, wv_arr);
                            for (unsigned gi = 0; gi < ng; gi++) {
                                uint32_t sid = glo + id[gpos[gi]];
                                SSCM_SCALAR wv = wv_arr[gi];
                                const SSCM_SCALAR *SSCM_RESTRICT wr = W_st + (size_t)sid * (size_t)K;
                                SSCM_VEC_LOOP
                                for (int k = 0; k < K; k++) yrow[k] += wv * wr[k];
                            }
                        }
                    }
                }
            }
            SSCM_VEC_LOOP
            for (int k = 0; k < K; k++) yrow[k] += w1 * acc1[k];
        }
    }
}

static inline void SSCM_SFX(sscm_matmul_sparse_fast_row)(
    const sscm_sp_matmul_ctx *ctx, const sscm_store *St, const sscm_view *V,
    const uint8_t *buf, sscm_rec *R, uint64_t mk, double w1_d,
    sscm_row_lut *lut, int64_t ro, const SSCM_SCALAR *sv, sscm_scratch *sc
) {
    const int64_t *st_ptr = ctx->st_ptr;
    const int32_t *st_col = ctx->st_col;
    SSCM_SCALAR *yr = (SSCM_SCALAR *)ctx->Y + ro * ctx->ldy;
    const int is_inline = (V->eval_mode == SSCM_EVAL_INLINE);
    SSCM_SCALAR w1 = (SSCM_SCALAR)w1_d;
    uint32_t vv[64];
    uint8_t gpos[64];
    SSCM_SCALAR wv_arr[64];

    for (; mk; mk &= mk - 1ULL) {
        int s = ctz64(mk);
        uint32_t glo = (uint32_t)St->L.tile_col_cuts[s];
        uint32_t U = sscm_tile_cols(St, s);
        size_t vpos = 0u;
        uint32_t m = sscm_tile(buf, R, s, U, sc->ids, NULL, sc, &vpos);
        if (!m) continue;
        sscm_vh H;
        sscm_vhdr(buf, vpos, R->tile_end[s], m, &H);

        if (is_inline) {
            if (!H.all_ones) sscm_values_from_vh(buf, &H, m, sc->vals);
            for (uint32_t o = 0; o < m; o += 64u) {
                unsigned e = (m - o < 64u) ? (m - o) : 64u;
                const uint32_t *id = sc->ids + o;
                const uint32_t *vc = H.all_ones ? NULL : (sc->vals + o);
                SSCM_SFX(sscm_spmm_inline_chunk)(V, ro, glo, id, vc, e, wv_arr);
                for (unsigned j = 0; j < e; j++) {
                    uint32_t sid = glo + id[j];
                    SSCM_SCALAR wv = wv_arr[j];
                    for (int64_t p = st_ptr[sid]; p < st_ptr[sid + 1]; p++) yr[st_col[p]] += wv * sv[p];
                }
            }
            continue;
        }

        if (H.all_ones) {
            for (uint32_t j = 0; j < m; j++) {
                uint32_t sid = glo + sc->ids[j];
                for (int64_t p = st_ptr[sid]; p < st_ptr[sid + 1]; p++) yr[st_col[p]] += w1 * sv[p];
            }
            continue;
        }
        uint32_t rk = 0u, ov_cur = 0u, next_ov_idx = ~0u, next_ov_val = 0u;
        if (H.n_ovf && H.ovf_mode == 0u) next_ov_idx = sscm_ovf_read(buf, &H, 0u, m, &next_ov_val);
        for (uint32_t o = 0; o < m; o += 64u) {
            unsigned e = (m - o < 64u) ? (m - o) : 64u;
            const uint32_t *id = sc->ids + o;
            uint64_t gt1 = sscm_vchunk_gt1(buf, &H, m, o, e, &rk, &ov_cur, &next_ov_idx, &next_ov_val, vv);
            if (gt1 == 0ULL) {
                for (unsigned j = 0; j < e; j++) {
                    uint32_t sid = glo + id[j];
                    for (int64_t p = st_ptr[sid]; p < st_ptr[sid + 1]; p++) yr[st_col[p]] += w1 * sv[p];
                }
            } else {
                uint64_t eq = (~gt1) & sscm_lowmask(e);
                for (; eq; eq &= eq - 1ULL) {
                    uint32_t sid = glo + id[(unsigned)ctz64(eq)];
                    for (int64_t p = st_ptr[sid]; p < st_ptr[sid + 1]; p++) yr[st_col[p]] += w1 * sv[p];
                }
                unsigned ng = SSCM_SFX(sscm_spmm_eval_gt1)(lut, V, gt1, e, vv, gpos, wv_arr);
                for (unsigned gi = 0; gi < ng; gi++) {
                    uint32_t sid = glo + id[gpos[gi]];
                    SSCM_SCALAR wv = wv_arr[gi];
                    for (int64_t p = st_ptr[sid]; p < st_ptr[sid + 1]; p++) yr[st_col[p]] += wv * sv[p];
                }
            }
        }
    }
}

static inline void SSCM_SFX(sscm_rmatmul_fast_row)(
    const sscm_rmatmul_ctx *ctx, const sscm_store *St, const sscm_view *V,
    const uint8_t *buf, sscm_rec *R, uint64_t mk, double w1_d,
    sscm_row_lut *lut, int64_t ro, void *Z_loc, sscm_scratch *sc
) {
    const int kt = ctx->kt;
    const int k0 = ctx->k0;
    const int is_inline = (V->eval_mode == SSCM_EVAL_INLINE);
    SSCM_SCALAR *SSCM_RESTRICT Zs = (SSCM_SCALAR *)Z_loc;
    const SSCM_SCALAR *SSCM_RESTRICT ur = (const SSCM_SCALAR *)ctx->U_mat + ro * ctx->ldu + k0;
    SSCM_SCALAR *SSCM_RESTRICT u_w1 = (SSCM_SCALAR *)sc->extra;
    SSCM_SCALAR w1 = (SSCM_SCALAR)w1_d;
    uint32_t vv[64];
    uint8_t gpos[64];
    SSCM_SCALAR wv_arr[64];

    if (!is_inline) {
        SSCM_VEC_LOOP
        for (int k = 0; k < kt; k++) u_w1[k] = ur[k] * w1;
    }

    for (; mk; mk &= mk - 1ULL) {
        int s = ctz64(mk);
        uint32_t glo = (uint32_t)St->L.tile_col_cuts[s];
        uint32_t U = sscm_tile_cols(St, s);
        const int tile_col_all = V->col_of_stored ? V->tile_col_all[s] : 1;
        size_t vpos = 0u;
        uint32_t m = sscm_tile(buf, R, s, U, sc->ids, NULL, sc, &vpos);
        if (!m) continue;
        sscm_vh H;
        sscm_vhdr(buf, vpos, R->tile_end[s], m, &H);

        if (is_inline) {
            if (!H.all_ones) sscm_values_from_vh(buf, &H, m, sc->vals);
            if (tile_col_all) {
                for (uint32_t o = 0; o < m; o += 64u) {
                    unsigned e = (m - o < 64u) ? (m - o) : 64u;
                    const uint32_t *id = sc->ids + o;
                    const uint32_t *vc = H.all_ones ? NULL : (sc->vals + o);
                    SSCM_SFX(sscm_spmm_inline_chunk)(V, ro, glo, id, vc, e, wv_arr);
                    for (unsigned j = 0; j < e; j++) {
                        uint32_t sid = glo + id[j];
                        SSCM_SCALAR wv = wv_arr[j];
                        SSCM_SCALAR *SSCM_RESTRICT zr = Zs + (size_t)sid * (size_t)kt;
                        SSCM_VEC_LOOP
                        for (int k = 0; k < kt; k++) zr[k] += wv * ur[k];
                    }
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
                        SSCM_SFX(sscm_spmm_inline_sids_chunk)(V, ro, sel_sid, H.all_ones ? NULL : sel_v, 64u, wv_arr);
                        for (unsigned u = 0; u < 64u; u++) {
                            SSCM_SCALAR wv = wv_arr[u];
                            SSCM_SCALAR *SSCM_RESTRICT zr = Zs + (size_t)sel_sid[u] * (size_t)kt;
                            SSCM_VEC_LOOP
                            for (int k = 0; k < kt; k++) zr[k] += wv * ur[k];
                        }
                        ns = 0u;
                    }
                }
                if (ns > 0u) {
                    SSCM_SFX(sscm_spmm_inline_sids_chunk)(V, ro, sel_sid, H.all_ones ? NULL : sel_v, ns, wv_arr);
                    for (unsigned u = 0; u < ns; u++) {
                        SSCM_SCALAR wv = wv_arr[u];
                        SSCM_SCALAR *SSCM_RESTRICT zr = Zs + (size_t)sel_sid[u] * (size_t)kt;
                        SSCM_VEC_LOOP
                        for (int k = 0; k < kt; k++) zr[k] += wv * ur[k];
                    }
                }
            }
            continue;
        }

        if (H.all_ones) {
            for (uint32_t j = 0; j < m; j++) {
                uint32_t sid = glo + sc->ids[j];
                if (!tile_col_all && V->col_of_stored[sid] < 0) continue;
                SSCM_SCALAR *SSCM_RESTRICT zr = Zs + (size_t)sid * (size_t)kt;
                SSCM_VEC_LOOP
                for (int k = 0; k < kt; k++) zr[k] += u_w1[k];
            }
            continue;
        }

        uint32_t rk = 0u, ov_cur = 0u, next_ov_idx = ~0u, next_ov_val = 0u;
        if (H.n_ovf && H.ovf_mode == 0u) next_ov_idx = sscm_ovf_read(buf, &H, 0u, m, &next_ov_val);

        for (uint32_t o = 0; o < m; o += 64u) {
            unsigned e = (m - o < 64u) ? (m - o) : 64u;
            const uint32_t *id = sc->ids + o;
            uint64_t gt1 = sscm_vchunk_gt1(buf, &H, m, o, e, &rk, &ov_cur, &next_ov_idx, &next_ov_val, vv);
            if (gt1 == 0ULL) {
                for (unsigned j = 0; j < e; j++) {
                    uint32_t sid = glo + id[j];
                    if (!tile_col_all && V->col_of_stored[sid] < 0) continue;
                    SSCM_SCALAR *SSCM_RESTRICT zr = Zs + (size_t)sid * (size_t)kt;
                    SSCM_VEC_LOOP
                    for (int k = 0; k < kt; k++) zr[k] += u_w1[k];
                }
            } else {
                uint64_t eq = (~gt1) & sscm_lowmask(e);
                for (; eq; eq &= eq - 1ULL) {
                    unsigned u = (unsigned)ctz64(eq);
                    uint32_t sid = glo + id[u];
                    if (!tile_col_all && V->col_of_stored[sid] < 0) continue;
                    SSCM_SCALAR *SSCM_RESTRICT zr = Zs + (size_t)sid * (size_t)kt;
                    SSCM_VEC_LOOP
                    for (int k = 0; k < kt; k++) zr[k] += u_w1[k];
                }
                if (!tile_col_all) {
                    for (uint64_t w = gt1; w; w &= w - 1ULL) {
                        unsigned u = (unsigned)ctz64(w);
                        if (V->col_of_stored[glo + id[u]] < 0) gt1 &= ~(1ULL << u);
                    }
                    if (!gt1) continue;
                }
                if (V->eval_mode == SSCM_EVAL_RAW) {
                    for (; gt1; gt1 &= gt1 - 1ULL) {
                        unsigned u = (unsigned)ctz64(gt1);
                        uint32_t sid = glo + id[u];
                        SSCM_SCALAR wv = (SSCM_SCALAR)vv[u];
                        SSCM_SCALAR *SSCM_RESTRICT zr = Zs + (size_t)sid * (size_t)kt;
                        SSCM_VEC_LOOP
                        for (int k = 0; k < kt; k++) zr[k] += wv * ur[k];
                    }
                } else {
                    uint64_t cold = gt1;
                    if (!lut->has_hi && !lut->has_c) {
                        uint64_t vm = lut->valid_mask;
                        const double *SSCM_RESTRICT tbl = lut->lut;
                        cold = 0ULL;
                        for (uint64_t w = gt1; w; w &= w - 1ULL) {
                            unsigned u = (unsigned)ctz64(w);
                            uint32_t x = vv[u];
                            if (SSCM_LIKELY(x < 64u && ((vm >> x) & 1ULL))) {
                                uint32_t sid = glo + id[u];
                                SSCM_SCALAR wv = (SSCM_SCALAR)tbl[x];
                                SSCM_SCALAR *SSCM_RESTRICT zr = Zs + (size_t)sid * (size_t)kt;
                                SSCM_VEC_LOOP
                                for (int k = 0; k < kt; k++) zr[k] += wv * ur[k];
                            } else {
                                cold |= (1ULL << u);
                            }
                        }
                    }
                    if (cold) {
                        unsigned ng = SSCM_SFX(sscm_spmm_eval_gt1)(lut, V, cold, e, vv, gpos, wv_arr);
                        for (unsigned gi = 0; gi < ng; gi++) {
                            uint32_t sid = glo + id[gpos[gi]];
                            SSCM_SCALAR wv = wv_arr[gi];
                            SSCM_SCALAR *SSCM_RESTRICT zr = Zs + (size_t)sid * (size_t)kt;
                            SSCM_VEC_LOOP
                            for (int k = 0; k < kt; k++) zr[k] += wv * ur[k];
                        }
                    }
                }
            }
        }
    }
}

static inline void SSCM_SFX(sscm_rmm_seg_run)(
    const sscm_rmm_seg_ctx *ctx, const sscm_store *St, const sscm_view *V,
    const sscm_rmm_task *tk, uint32_t glo, uint32_t U, int tile_col_all, int use_zseg,
    void *u_w1_buf, void *Z_seg, sscm_scratch *sc
) {
    const int s = tk->s;
    const int64_t i0 = tk->i0, i1 = tk->i1;
    const int kt = ctx->kt;
    const int k0 = ctx->k0;
    const int is_inline = (V->eval_mode == SSCM_EVAL_INLINE);
    SSCM_SCALAR *SSCM_RESTRICT u_w1 = (SSCM_SCALAR *)u_w1_buf;
    sscm_row_lut lut;
    int64_t lut_ro = -1;
    uint32_t vv[64];
    uint8_t gpos[64];
    SSCM_SCALAR wv_arr[64];

    int32_t tile_sos_buf[SSCM_RMM_SEG_CAP];
    const int32_t *tile_sos = NULL;
    if (!V->col_of_stored) {
        if (St->L.src_of_stored) {
            tile_sos = St->L.src_of_stored + glo;
        } else {
            sscm_sos_decode_tile(St, s, tile_sos_buf);
            tile_sos = tile_sos_buf;
        }
    }

    if (use_zseg) {
        SSCM_SCALAR *SSCM_RESTRICT Zs = (SSCM_SCALAR *)Z_seg;
        for (int64_t i = i0; i < i1; i++) {
            if (!((ctx->win_R[i].tile_mask >> s) & 1ULL)) continue;
            int64_t ro = ctx->w0 + i;
            size_t vpos = 0u;
            uint32_t m = sscm_seg_ro(ctx->win_buf[i], &ctx->win_R[i], s, U, sc->ids, sc, &vpos);
            if (!m) continue;
            sscm_vh H;
            sscm_vhdr(ctx->win_buf[i], vpos, ctx->win_R[i].tile_end[s], m, &H);

            const SSCM_SCALAR *SSCM_RESTRICT ur = (const SSCM_SCALAR *)ctx->U_mat + ro * ctx->ldu + k0;

            if (is_inline) {
                if (!H.all_ones) sscm_values_from_vh(ctx->win_buf[i], &H, m, sc->vals);
                if (tile_col_all) {
                    for (uint32_t o = 0; o < m; o += 64u) {
                        unsigned e = (m - o < 64u) ? (m - o) : 64u;
                        const uint32_t *id = sc->ids + o;
                        const uint32_t *vc = H.all_ones ? NULL : (sc->vals + o);
                        SSCM_SFX(sscm_spmm_inline_chunk)(V, ro, glo, id, vc, e, wv_arr);
                        for (unsigned j = 0; j < e; j++) {
                            SSCM_SCALAR wv = wv_arr[j];
                            SSCM_SCALAR *SSCM_RESTRICT zr = Zs + (size_t)id[j] * (size_t)kt;
                            SSCM_VEC_LOOP
                            for (int k = 0; k < kt; k++) zr[k] += wv * ur[k];
                        }
                    }
                } else {
                    int32_t sel_sid[64];
                    uint32_t sel_id[64];
                    uint32_t sel_v[64];
                    unsigned ns = 0u;
                    for (uint32_t j = 0; j < m; j++) {
                        uint32_t idj = sc->ids[j];
                        int32_t sid = (int32_t)(glo + idj);
                        if (V->col_of_stored[sid] < 0) continue;
                        sel_sid[ns] = sid;
                        sel_id[ns] = idj;
                        if (!H.all_ones) sel_v[ns] = sc->vals[j];
                        if (++ns == 64u) {
                            SSCM_SFX(sscm_spmm_inline_sids_chunk)(V, ro, sel_sid, H.all_ones ? NULL : sel_v, 64u, wv_arr);
                            for (unsigned u = 0; u < 64u; u++) {
                                SSCM_SCALAR wv = wv_arr[u];
                                SSCM_SCALAR *SSCM_RESTRICT zr = Zs + (size_t)sel_id[u] * (size_t)kt;
                                SSCM_VEC_LOOP
                                for (int k = 0; k < kt; k++) zr[k] += wv * ur[k];
                            }
                            ns = 0u;
                        }
                    }
                    if (ns > 0u) {
                        SSCM_SFX(sscm_spmm_inline_sids_chunk)(V, ro, sel_sid, H.all_ones ? NULL : sel_v, ns, wv_arr);
                        for (unsigned u = 0; u < ns; u++) {
                            SSCM_SCALAR wv = wv_arr[u];
                            SSCM_SCALAR *SSCM_RESTRICT zr = Zs + (size_t)sel_id[u] * (size_t)kt;
                            SSCM_VEC_LOOP
                            for (int k = 0; k < kt; k++) zr[k] += wv * ur[k];
                        }
                    }
                }
                if (sscm_job_stop_often(sc)) return;
                continue;
            }

            SSCM_SCALAR w1 = (SSCM_SCALAR)ctx->win_w1[i];
            SSCM_VEC_LOOP
            for (int k = 0; k < kt; k++) u_w1[k] = ur[k] * w1;

            if (H.all_ones) {
                if (tile_col_all) {
                    for (uint32_t j = 0; j < m; j++) {
                        SSCM_SCALAR *SSCM_RESTRICT zr = Zs + (size_t)sc->ids[j] * (size_t)kt;
                        SSCM_VEC_LOOP
                        for (int k = 0; k < kt; k++) zr[k] += u_w1[k];
                    }
                } else {
                    for (uint32_t j = 0; j < m; j++) {
                        uint32_t idj = sc->ids[j];
                        if (V->col_of_stored[glo + idj] < 0) continue;
                        SSCM_SCALAR *SSCM_RESTRICT zr = Zs + (size_t)idj * (size_t)kt;
                        SSCM_VEC_LOOP
                        for (int k = 0; k < kt; k++) zr[k] += u_w1[k];
                    }
                }
                if (sscm_job_stop_often(sc)) return;
                continue;
            }

            uint32_t rk = 0u, ov_cur = 0u, next_ov_idx = ~0u, next_ov_val = 0u;
            if (H.n_ovf && H.ovf_mode == 0u) next_ov_idx = sscm_ovf_read(ctx->win_buf[i], &H, 0u, m, &next_ov_val);

            for (uint32_t o = 0; o < m; o += 64u) {
                unsigned e = (m - o < 64u) ? (m - o) : 64u;
                const uint32_t *id = sc->ids + o;
                uint64_t gt1 = sscm_vchunk_gt1(ctx->win_buf[i], &H, m, o, e, &rk, &ov_cur, &next_ov_idx, &next_ov_val, vv);
                if (gt1 == 0ULL) {
                    if (tile_col_all) {
                        for (unsigned j = 0; j < e; j++) {
                            SSCM_SCALAR *SSCM_RESTRICT zr = Zs + (size_t)id[j] * (size_t)kt;
                            SSCM_VEC_LOOP
                            for (int k = 0; k < kt; k++) zr[k] += u_w1[k];
                        }
                    } else {
                        for (unsigned j = 0; j < e; j++) {
                            uint32_t idj = id[j];
                            if (V->col_of_stored[glo + idj] < 0) continue;
                            SSCM_SCALAR *SSCM_RESTRICT zr = Zs + (size_t)idj * (size_t)kt;
                            SSCM_VEC_LOOP
                            for (int k = 0; k < kt; k++) zr[k] += u_w1[k];
                        }
                    }
                } else {
                    uint64_t eq = (~gt1) & sscm_lowmask(e);
                    if (tile_col_all) {
                        for (; eq; eq &= eq - 1ULL) {
                            SSCM_SCALAR *SSCM_RESTRICT zr = Zs + (size_t)id[(unsigned)ctz64(eq)] * (size_t)kt;
                            SSCM_VEC_LOOP
                            for (int k = 0; k < kt; k++) zr[k] += u_w1[k];
                        }
                    } else {
                        for (; eq; eq &= eq - 1ULL) {
                            uint32_t idu = id[(unsigned)ctz64(eq)];
                            if (V->col_of_stored[glo + idu] < 0) continue;
                            SSCM_SCALAR *SSCM_RESTRICT zr = Zs + (size_t)idu * (size_t)kt;
                            SSCM_VEC_LOOP
                            for (int k = 0; k < kt; k++) zr[k] += u_w1[k];
                        }
                        for (uint64_t w = gt1; w; w &= w - 1ULL) {
                            unsigned u = (unsigned)ctz64(w);
                            if (V->col_of_stored[glo + id[u]] < 0) gt1 &= ~(1ULL << u);
                        }
                        if (!gt1) continue;
                    }
                    if (V->eval_mode == SSCM_EVAL_RAW) {
                        for (; gt1; gt1 &= gt1 - 1ULL) {
                            unsigned u = (unsigned)ctz64(gt1);
                            SSCM_SCALAR wv = (SSCM_SCALAR)vv[u];
                            SSCM_SCALAR *SSCM_RESTRICT zr = Zs + (size_t)id[u] * (size_t)kt;
                            SSCM_VEC_LOOP
                            for (int k = 0; k < kt; k++) zr[k] += wv * ur[k];
                        }
                    } else {
                        if (V->eval_mode == SSCM_EVAL_LUT16 && lut_ro != ro) {
                            sscm_lut_init_with_w1(&lut, V, ro, ctx->win_w1[i]);
                            lut_ro = ro;
                        }
                        uint64_t cold = gt1;
                        if (!lut.has_hi && !lut.has_c) {
                            uint64_t vm = lut.valid_mask;
                            const double *SSCM_RESTRICT tbl = lut.lut;
                            cold = 0ULL;
                            for (uint64_t w = gt1; w; w &= w - 1ULL) {
                                unsigned u = (unsigned)ctz64(w);
                                uint32_t x = vv[u];
                                if (SSCM_LIKELY(x < 64u && ((vm >> x) & 1ULL))) {
                                    SSCM_SCALAR wv = (SSCM_SCALAR)tbl[x];
                                    SSCM_SCALAR *SSCM_RESTRICT zr = Zs + (size_t)id[u] * (size_t)kt;
                                    SSCM_VEC_LOOP
                                    for (int k = 0; k < kt; k++) zr[k] += wv * ur[k];
                                } else {
                                    cold |= (1ULL << u);
                                }
                            }
                        }
                        if (cold) {
                            unsigned ng = SSCM_SFX(sscm_spmm_eval_gt1)(&lut, V, cold, e, vv, gpos, wv_arr);
                            for (unsigned gi = 0; gi < ng; gi++) {
                                uint32_t idu = id[gpos[gi]];
                                SSCM_SCALAR wv = wv_arr[gi];
                                SSCM_SCALAR *SSCM_RESTRICT zr = Zs + (size_t)idu * (size_t)kt;
                                SSCM_VEC_LOOP
                                for (int k = 0; k < kt; k++) zr[k] += wv * ur[k];
                            }
                        }
                    }
                }
            }
            if (sscm_job_stop_often(sc)) return;
        }
        if (tk->needs_lock) mutex_lock(&ctx->seg_mu[s]);
        for (uint32_t id = 0; id < U; id++) {
            int32_t sid = (int32_t)(glo + id);
            int32_t co = V->col_of_stored ? V->col_of_stored[sid] : tile_sos[id];
            if (co < 0) continue;
            SSCM_SCALAR cm = V->c_post ? (SSCM_SCALAR)V->c_post_st[sid] : (SSCM_SCALAR)1.0;
            SSCM_SCALAR *SSCM_RESTRICT dst = (SSCM_SCALAR *)ctx->Z + (int64_t)co * ctx->ldz + k0;
            const SSCM_SCALAR *SSCM_RESTRICT src = Zs + (size_t)id * (size_t)kt;
            SSCM_VEC_LOOP
            for (int k = 0; k < kt; k++) dst[k] += src[k] * cm;
        }
        if (tk->needs_lock) mutex_unlock(&ctx->seg_mu[s]);
    } else {
        for (int64_t i = i0; i < i1; i++) {
            if (!((ctx->win_R[i].tile_mask >> s) & 1ULL)) continue;
            int64_t ro = ctx->w0 + i;
            size_t vpos = 0u;
            uint32_t m = sscm_seg_ro(ctx->win_buf[i], &ctx->win_R[i], s, U, sc->ids, sc, &vpos);
            if (!m) continue;
            sscm_vh H;
            sscm_vhdr(ctx->win_buf[i], vpos, ctx->win_R[i].tile_end[s], m, &H);

            const SSCM_SCALAR *SSCM_RESTRICT ur = (const SSCM_SCALAR *)ctx->U_mat + ro * ctx->ldu + k0;

            if (is_inline) {
                if (!H.all_ones) sscm_values_from_vh(ctx->win_buf[i], &H, m, sc->vals);
                for (uint32_t o = 0; o < m; o += 64u) {
                    unsigned e = (m - o < 64u) ? (m - o) : 64u;
                    const uint32_t *id = sc->ids + o;
                    const uint32_t *vc = H.all_ones ? NULL : (sc->vals + o);
                    SSCM_SFX(sscm_spmm_inline_chunk)(V, ro, glo, id, vc, e, wv_arr);
                    for (unsigned j = 0; j < e; j++) {
                        uint32_t idj = id[j];
                        int32_t sid = (int32_t)(glo + idj);
                        int32_t co = V->col_of_stored ? V->col_of_stored[sid] : tile_sos[idj];
                        if (co < 0) continue;
                        SSCM_SCALAR wv = wv_arr[j];
                        if (V->c_post) wv *= (SSCM_SCALAR)V->c_post_st[sid];
                        SSCM_SCALAR *SSCM_RESTRICT dst = (SSCM_SCALAR *)ctx->Z + (int64_t)co * ctx->ldz + k0;
                        SSCM_VEC_LOOP
                        for (int k = 0; k < kt; k++) dst[k] += wv * ur[k];
                    }
                }
                if (sscm_job_stop_often(sc)) return;
                continue;
            }

            SSCM_SCALAR w1 = (SSCM_SCALAR)ctx->win_w1[i];
            SSCM_VEC_LOOP
            for (int k = 0; k < kt; k++) u_w1[k] = ur[k] * w1;

            if (H.all_ones) {
                for (uint32_t j = 0; j < m; j++) {
                    uint32_t idj = sc->ids[j];
                    int32_t sid = (int32_t)(glo + idj);
                    int32_t co = V->col_of_stored ? V->col_of_stored[sid] : tile_sos[idj];
                    if (co < 0) continue;
                    SSCM_SCALAR cm = V->c_post ? (SSCM_SCALAR)V->c_post_st[sid] : (SSCM_SCALAR)1.0;
                    SSCM_SCALAR *SSCM_RESTRICT dst = (SSCM_SCALAR *)ctx->Z + (int64_t)co * ctx->ldz + k0;
                    SSCM_VEC_LOOP
                    for (int k = 0; k < kt; k++) dst[k] += u_w1[k] * cm;
                }
                if (sscm_job_stop_often(sc)) return;
                continue;
            }

            uint32_t rk = 0u, ov_cur = 0u, next_ov_idx = ~0u, next_ov_val = 0u;
            if (H.n_ovf && H.ovf_mode == 0u) next_ov_idx = sscm_ovf_read(ctx->win_buf[i], &H, 0u, m, &next_ov_val);

            for (uint32_t o = 0; o < m; o += 64u) {
                unsigned e = (m - o < 64u) ? (m - o) : 64u;
                const uint32_t *id = sc->ids + o;
                uint64_t gt1 = sscm_vchunk_gt1(ctx->win_buf[i], &H, m, o, e, &rk, &ov_cur, &next_ov_idx, &next_ov_val, vv);
                if (gt1 == 0ULL) {
                    for (unsigned j = 0; j < e; j++) {
                        uint32_t idj = id[j];
                        int32_t sid = (int32_t)(glo + idj);
                        int32_t co = V->col_of_stored ? V->col_of_stored[sid] : tile_sos[idj];
                        if (co < 0) continue;
                        SSCM_SCALAR cm = V->c_post ? (SSCM_SCALAR)V->c_post_st[sid] : (SSCM_SCALAR)1.0;
                        SSCM_SCALAR *SSCM_RESTRICT dst = (SSCM_SCALAR *)ctx->Z + (int64_t)co * ctx->ldz + k0;
                        SSCM_VEC_LOOP
                        for (int k = 0; k < kt; k++) dst[k] += u_w1[k] * cm;
                    }
                } else {
                    uint64_t eq = (~gt1) & sscm_lowmask(e);
                    for (; eq; eq &= eq - 1ULL) {
                        uint32_t idu = id[(unsigned)ctz64(eq)];
                        int32_t sid = (int32_t)(glo + idu);
                        int32_t co = V->col_of_stored ? V->col_of_stored[sid] : tile_sos[idu];
                        if (co < 0) continue;
                        SSCM_SCALAR cm = V->c_post ? (SSCM_SCALAR)V->c_post_st[sid] : (SSCM_SCALAR)1.0;
                        SSCM_SCALAR *SSCM_RESTRICT dst = (SSCM_SCALAR *)ctx->Z + (int64_t)co * ctx->ldz + k0;
                        SSCM_VEC_LOOP
                        for (int k = 0; k < kt; k++) dst[k] += u_w1[k] * cm;
                    }
                    if (V->eval_mode == SSCM_EVAL_LUT16 && lut_ro != ro) {
                        sscm_lut_init_with_w1(&lut, V, ro, ctx->win_w1[i]);
                        lut_ro = ro;
                    }
                    unsigned ng = SSCM_SFX(sscm_spmm_eval_gt1)(&lut, V, gt1, e, vv, gpos, wv_arr);
                    for (unsigned gi = 0; gi < ng; gi++) {
                        uint32_t idu = id[gpos[gi]];
                        int32_t sid = (int32_t)(glo + idu);
                        int32_t co = V->col_of_stored ? V->col_of_stored[sid] : tile_sos[idu];
                        if (co < 0) continue;
                        SSCM_SCALAR wv = wv_arr[gi];
                        if (V->c_post) wv *= (SSCM_SCALAR)V->c_post_st[sid];
                        SSCM_SCALAR *SSCM_RESTRICT dst = (SSCM_SCALAR *)ctx->Z + (int64_t)co * ctx->ldz + k0;
                        SSCM_VEC_LOOP
                        for (int k = 0; k < kt; k++) dst[k] += wv * ur[k];
                    }
                }
            }
            if (sscm_job_stop_often(sc)) return;
        }
    }
}

#undef SSCM_SCALAR
#undef SSCM_SFX
