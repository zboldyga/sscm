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

SSCM_INLINE void SSCM_SFX(sscm_spmm_eval_chunk)(
    const sscm_view *V, sscm_row_lut *lut, int64_t ro, uint32_t glo, const uint32_t *ids, const uint32_t *vals,
    unsigned e, int apply_c_post, SSCM_SCALAR wv_out[64]
) {
    if (sizeof(SSCM_SCALAR) == sizeof(float)) {
        sscm_eval_seg_chunk_f32(V, lut, ro, glo, ids, vals, e, apply_c_post, (float *)wv_out);
    } else {
        sscm_eval_seg_chunk_f64(V, lut, ro, glo, ids, vals, e, apply_c_post, (double *)wv_out);
    }
}

SSCM_INLINE void SSCM_SFX(sscm_spmm_eval_sids_chunk)(
    const sscm_view *V, sscm_row_lut *lut, int64_t ro, const int32_t *sids, const uint32_t *vals,
    unsigned e, int apply_c_post, SSCM_SCALAR wv_out[64]
) {
    if (sizeof(SSCM_SCALAR) == sizeof(float)) {
        sscm_eval_sids_chunk_f32(V, lut, ro, sids, vals, e, apply_c_post, (float *)wv_out);
    } else {
        sscm_eval_sids_chunk_f64(V, lut, ro, sids, vals, e, apply_c_post, (double *)wv_out);
    }
}

SSCM_INLINE int SSCM_SFX(sscm_spmm_w1_in_band)(SSCM_SCALAR w1) {
    if (sizeof(SSCM_SCALAR) == sizeof(float)) {
        return sscm_f32_zero_or_exp_in((float)w1, 127u - 40u, 127u + 40u);
    }
    return sscm_f64_zero_or_exp_in((double)w1, 1023u - 450u, 1023u + 450u);
}

static inline void SSCM_SFX(sscm_spmm_add_row)(
    int K, SSCM_SCALAR *SSCM_RESTRICT dst, const SSCM_SCALAR *SSCM_RESTRICT src
) {
    SSCM_VEC_LOOP
    for (int k = 0; k < K; k++) dst[k] += src[k];
}

static inline void SSCM_SFX(sscm_spmm_madd_row)(
    int K, SSCM_SCALAR *SSCM_RESTRICT dst, SSCM_SCALAR w, const SSCM_SCALAR *SSCM_RESTRICT src
) {
    SSCM_VEC_LOOP
    for (int k = 0; k < K; k++) dst[k] += w * src[k];
}

static inline void SSCM_SFX(sscm_spmm_accum_eq_row)(
    int K, int factor_w1, SSCM_SCALAR w1,
    SSCM_SCALAR *SSCM_RESTRICT acc1, const SSCM_SCALAR *SSCM_RESTRICT w_row
) {
    if (factor_w1) {
        SSCM_SFX(sscm_spmm_add_row)(K, acc1, w_row);
    } else {
        SSCM_SFX(sscm_spmm_madd_row)(K, acc1, w1, w_row);
    }
}

static inline void SSCM_SFX(sscm_spmm_flush_acc1)(
    int K, int factor_w1, int unit_w1, SSCM_SCALAR w1,
    const SSCM_SCALAR *SSCM_RESTRICT acc1, SSCM_SCALAR *SSCM_RESTRICT y_row
) {
    if (factor_w1 && !unit_w1) {
        SSCM_SFX(sscm_spmm_madd_row)(K, y_row, w1, acc1);
    } else {
        SSCM_SFX(sscm_spmm_add_row)(K, y_row, acc1);
    }
}

static inline void SSCM_SFX(sscm_spmm_tile_step)(
    int K, int factor_w1, int unit_w1,
    SSCM_SCALAR w1, SSCM_SCALAR wv,
    const SSCM_SCALAR *SSCM_RESTRICT w_eq0,
    const SSCM_SCALAR *SSCM_RESTRICT w_eq1,
    const SSCM_SCALAR *SSCM_RESTRICT w_gt,
    SSCM_SCALAR *SSCM_RESTRICT acc1,
    SSCM_SCALAR *SSCM_RESTRICT y_row
) {
    memset(acc1, 0, sizeof(SSCM_SCALAR) * (size_t)K);
    SSCM_SFX(sscm_spmm_accum_eq_row)(K, factor_w1, w1, acc1, w_eq0);
    SSCM_SFX(sscm_spmm_accum_eq_row)(K, factor_w1, w1, acc1, w_eq1);
    SSCM_SFX(sscm_spmm_madd_row)(K, y_row, wv, w_gt);
    SSCM_SFX(sscm_spmm_flush_acc1)(K, factor_w1, unit_w1, w1, acc1, y_row);
}

static inline void SSCM_SFX(sscm_matmul_fast_tile)(
    const sscm_matmul_ctx *ctx, const sscm_store *St, const sscm_view *V,
    sscm_rec *Rs, const uint8_t *const *bufs, SSCM_LUT_ARR_T luts, const double *w1_d,
    int64_t cb0, int nb, uint64_t any_mask, sscm_scratch *sc
) {
    const int K = ctx->ncols;
    const SSCM_SCALAR *SSCM_RESTRICT W_st = (const SSCM_SCALAR *)ctx->W_st;
    SSCM_SCALAR *SSCM_RESTRICT Y_base = (SSCM_SCALAR *)ctx->Y;
    SSCM_SCALAR acc1_stk[16];
    SSCM_SCALAR *SSCM_RESTRICT acc1 = (K <= 16) ? acc1_stk : (SSCM_SCALAR *)sc->extra;
    const int per_entry_view = (!ctx->wst_in_band || V->eval_mode == SSCM_EVAL_INLINE || (V->c_post && !ctx->cpost_in_wst));
    uint32_t vv[64];
    uint8_t gpos[64];
    SSCM_SCALAR wv_arr[64];

    for (uint64_t smk = any_mask; smk; smk &= smk - 1ULL) {
        int s = ctz64(smk);
        uint32_t glo = (uint32_t)St->L.col_cuts[s];
        uint32_t U = sscm_tile_width(St, s);
        const int tile_col_all = V->col_of_stored ? V->tile_col_all[s] : 1;

        for (int bi = 0; bi < nb; bi++) {
            if (!((Rs[bi].tile_mask >> s) & 1ULL)) continue;
            size_t vpos = 0u;
            uint32_t m = sscm_tile(bufs[bi], &Rs[bi], s, U, sc->ids, NULL, sc, &vpos);
            if (!m) continue;
            sscm_vh H;
            sscm_vhdr(bufs[bi], vpos, Rs[bi].tile_end[s], m, &H);

            int64_t ro = cb0 + bi;
            size_t y_off = (size_t)(ro * ctx->ldy);
            SSCM_SCALAR w1 = per_entry_view ? (SSCM_SCALAR)0 : (SSCM_SCALAR)w1_d[bi];
            const int unit_w1 = (!per_entry_view && w1 == (SSCM_SCALAR)1);
            const int factor_w1 = (!per_entry_view && (unit_w1 || (ctx->wst_in_band && SSCM_SFX(sscm_spmm_w1_in_band)(w1))));

            if (per_entry_view || !factor_w1) {
                sscm_row_lut *lut = (V->eval_mode == SSCM_EVAL_LUT) ? SSCM_LUT_AT(luts, bi) : NULL;
                if (!H.all_ones) sscm_values_from_vh(bufs[bi], &H, m, sc->vals);
                if (tile_col_all) {
                    for (uint32_t o = 0; o < m; o += 64u) {
                        unsigned e = (m - o < 64u) ? (m - o) : 64u;
                        const uint32_t *id = sc->ids + o;
                        const uint32_t *vc = H.all_ones ? NULL : (sc->vals + o);
                        SSCM_SFX(sscm_spmm_eval_chunk)(V, lut, ro, glo, id, vc, e, !ctx->cpost_in_wst, wv_arr);
                        for (unsigned j = 0; j < e; j++) {
                            SSCM_SCALAR wv = wv_arr[j];
                            size_t w_off = (size_t)(glo + id[j]) * (size_t)K;
                            SSCM_SFX(sscm_spmm_madd_row)(K, Y_base + y_off, wv, W_st + w_off);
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
                            SSCM_SFX(sscm_spmm_eval_sids_chunk)(V, lut, ro, sel_sid, H.all_ones ? NULL : sel_v, 64u, !ctx->cpost_in_wst, wv_arr);
                            for (unsigned u = 0; u < 64u; u++) {
                                SSCM_SCALAR wv = wv_arr[u];
                                size_t w_off = (size_t)sel_sid[u] * (size_t)K;
                                SSCM_SFX(sscm_spmm_madd_row)(K, Y_base + y_off, wv, W_st + w_off);
                            }
                            ns = 0u;
                        }
                    }
                    if (ns > 0u) {
                        SSCM_SFX(sscm_spmm_eval_sids_chunk)(V, lut, ro, sel_sid, H.all_ones ? NULL : sel_v, ns, !ctx->cpost_in_wst, wv_arr);
                        for (unsigned u = 0; u < ns; u++) {
                            SSCM_SCALAR wv = wv_arr[u];
                            size_t w_off = (size_t)sel_sid[u] * (size_t)K;
                            SSCM_SFX(sscm_spmm_madd_row)(K, Y_base + y_off, wv, W_st + w_off);
                        }
                    }
                }
                continue;
            }

            const int zero_w1 = (ctx->wst_in_band && w1 == (SSCM_SCALAR)0);

            if (H.all_ones) {
                if (zero_w1) continue;
                memset(acc1, 0, sizeof(SSCM_SCALAR) * (size_t)K);
                if (factor_w1) {
                    if (tile_col_all) {
                        for (uint32_t j = 0; j < m; j++) {
                            size_t w_off = (size_t)(glo + sc->ids[j]) * (size_t)K;
                            SSCM_SFX(sscm_spmm_accum_eq_row)(K, 1, w1, acc1, W_st + w_off);
                        }
                    } else {
                        for (uint32_t j = 0; j < m; j++) {
                            uint32_t sid = glo + sc->ids[j];
                            if (V->col_of_stored[sid] < 0) continue;
                            size_t w_off = (size_t)sid * (size_t)K;
                            SSCM_SFX(sscm_spmm_accum_eq_row)(K, 1, w1, acc1, W_st + w_off);
                        }
                    }
                    SSCM_SFX(sscm_spmm_flush_acc1)(K, 1, unit_w1, w1, acc1, Y_base + y_off);
                } else {
                    if (tile_col_all) {
                        for (uint32_t j = 0; j < m; j++) {
                            size_t w_off = (size_t)(glo + sc->ids[j]) * (size_t)K;
                            SSCM_SFX(sscm_spmm_accum_eq_row)(K, 0, w1, acc1, W_st + w_off);
                        }
                    } else {
                        for (uint32_t j = 0; j < m; j++) {
                            uint32_t sid = glo + sc->ids[j];
                            if (V->col_of_stored[sid] < 0) continue;
                            size_t w_off = (size_t)sid * (size_t)K;
                            SSCM_SFX(sscm_spmm_accum_eq_row)(K, 0, w1, acc1, W_st + w_off);
                        }
                    }
                    SSCM_SFX(sscm_spmm_flush_acc1)(K, 0, 0, w1, acc1, Y_base + y_off);
                }
                continue;
            }

            if (!zero_w1) memset(acc1, 0, sizeof(SSCM_SCALAR) * (size_t)K);
            uint32_t rk = 0u, ov_cur = 0u, next_ov_idx = ~0u, next_ov_val = 0u;
            if (H.n_ovf && H.ovf_mode == 0u) next_ov_idx = sscm_ovf_read(bufs[bi], &H, 0u, m, &next_ov_val);

            for (uint32_t o = 0; o < m; o += 64u) {
                unsigned e = (m - o < 64u) ? (m - o) : 64u;
                const uint32_t *id = sc->ids + o;
                uint64_t gt1 = sscm_vchunk_gt1(bufs[bi], &H, m, o, e, &rk, &ov_cur, &next_ov_idx, &next_ov_val, vv);
                if (gt1 == 0ULL) {
                    if (zero_w1) continue;
                    if (factor_w1) {
                        if (tile_col_all) {
                            for (unsigned j = 0; j < e; j++) {
                                size_t w_off = (size_t)(glo + id[j]) * (size_t)K;
                                SSCM_SFX(sscm_spmm_accum_eq_row)(K, 1, w1, acc1, W_st + w_off);
                            }
                        } else {
                            for (unsigned j = 0; j < e; j++) {
                                uint32_t sid = glo + id[j];
                                if (V->col_of_stored[sid] < 0) continue;
                                size_t w_off = (size_t)sid * (size_t)K;
                                SSCM_SFX(sscm_spmm_accum_eq_row)(K, 1, w1, acc1, W_st + w_off);
                            }
                        }
                    } else {
                        if (tile_col_all) {
                            for (unsigned j = 0; j < e; j++) {
                                size_t w_off = (size_t)(glo + id[j]) * (size_t)K;
                                SSCM_SFX(sscm_spmm_accum_eq_row)(K, 0, w1, acc1, W_st + w_off);
                            }
                        } else {
                            for (unsigned j = 0; j < e; j++) {
                                uint32_t sid = glo + id[j];
                                if (V->col_of_stored[sid] < 0) continue;
                                size_t w_off = (size_t)sid * (size_t)K;
                                SSCM_SFX(sscm_spmm_accum_eq_row)(K, 0, w1, acc1, W_st + w_off);
                            }
                        }
                    }
                } else {
                    if (!zero_w1) {
                        uint64_t eq = (~gt1) & sscm_lowmask(e);
                        if (factor_w1) {
                            if (tile_col_all) {
                                for (; eq; eq &= eq - 1ULL) {
                                    unsigned u = (unsigned)ctz64(eq);
                                    size_t w_off = (size_t)(glo + id[u]) * (size_t)K;
                                    SSCM_SFX(sscm_spmm_accum_eq_row)(K, 1, w1, acc1, W_st + w_off);
                                }
                            } else {
                                for (; eq; eq &= eq - 1ULL) {
                                    unsigned u = (unsigned)ctz64(eq);
                                    uint32_t sid = glo + id[u];
                                    if (V->col_of_stored[sid] < 0) continue;
                                    size_t w_off = (size_t)sid * (size_t)K;
                                    SSCM_SFX(sscm_spmm_accum_eq_row)(K, 1, w1, acc1, W_st + w_off);
                                }
                            }
                        } else {
                            if (tile_col_all) {
                                for (; eq; eq &= eq - 1ULL) {
                                    unsigned u = (unsigned)ctz64(eq);
                                    size_t w_off = (size_t)(glo + id[u]) * (size_t)K;
                                    SSCM_SFX(sscm_spmm_accum_eq_row)(K, 0, w1, acc1, W_st + w_off);
                                }
                            } else {
                                for (; eq; eq &= eq - 1ULL) {
                                    unsigned u = (unsigned)ctz64(eq);
                                    uint32_t sid = glo + id[u];
                                    if (V->col_of_stored[sid] < 0) continue;
                                    size_t w_off = (size_t)sid * (size_t)K;
                                    SSCM_SFX(sscm_spmm_accum_eq_row)(K, 0, w1, acc1, W_st + w_off);
                                }
                            }
                        }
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
                            size_t w_off = (size_t)sid * (size_t)K;
                            SSCM_SFX(sscm_spmm_madd_row)(K, Y_base + y_off, wv, W_st + w_off);
                        }
                    } else {
                        sscm_row_lut *lp = SSCM_LUT_AT(luts, bi);
                        uint64_t cold = gt1;
                        if (!lp->has_hi && (!lp->has_c || ctx->cpost_in_wst)) {
                            uint64_t vm = lp->valid_mask;
                            const double *SSCM_RESTRICT tbl = lp->lut;
                            cold = 0ULL;
                            for (uint64_t w = gt1; w; w &= w - 1ULL) {
                                unsigned u = (unsigned)ctz64(w);
                                uint32_t x = vv[u];
                                if (SSCM_LIKELY(x < 64u && ((vm >> x) & 1ULL))) {
                                    uint32_t sid = glo + id[u];
                                    SSCM_SCALAR wv = (SSCM_SCALAR)tbl[x];
                                    size_t w_off = (size_t)sid * (size_t)K;
                                    SSCM_SFX(sscm_spmm_madd_row)(K, Y_base + y_off, wv, W_st + w_off);
                                } else {
                                    cold |= (1ULL << u);
                                }
                            }
                        }
                        if (cold) {
                            unsigned ng = SSCM_SFX(sscm_spmm_eval_gt1)(lp, V, cold, e, vv, gpos, wv_arr);
                            for (unsigned gi = 0; gi < ng; gi++) {
                                uint32_t sid = glo + id[gpos[gi]];
                                SSCM_SCALAR wv = wv_arr[gi];
                                size_t w_off = (size_t)sid * (size_t)K;
                                SSCM_SFX(sscm_spmm_madd_row)(K, Y_base + y_off, wv, W_st + w_off);
                            }
                        }
                    }
                }
            }
            if (!zero_w1) {
                SSCM_SFX(sscm_spmm_flush_acc1)(K, factor_w1, unit_w1, w1, acc1, Y_base + y_off);
            }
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
    SSCM_SCALAR *Y_base = (SSCM_SCALAR *)ctx->Y;
    size_t y_off = (size_t)(ro * ctx->ldy);
    const int per_entry_view = (!ctx->sv_in_band || V->eval_mode == SSCM_EVAL_INLINE || V->c_post);
    SSCM_SCALAR w1 = (SSCM_SCALAR)w1_d;
    const int factor_w1 = (!per_entry_view && (w1 == (SSCM_SCALAR)1 || (ctx->sv_in_band && SSCM_SFX(sscm_spmm_w1_in_band)(w1))));
    const int per_entry = (per_entry_view || !factor_w1);
    uint32_t vv[64];
    uint8_t gpos[64];
    SSCM_SCALAR wv_arr[64];

    for (; mk; mk &= mk - 1ULL) {
        int s = ctz64(mk);
        uint32_t glo = (uint32_t)St->L.col_cuts[s];
        uint32_t U = sscm_tile_width(St, s);
        size_t vpos = 0u;
        uint32_t m = sscm_tile(buf, R, s, U, sc->ids, NULL, sc, &vpos);
        if (!m) continue;
        sscm_vh H;
        sscm_vhdr(buf, vpos, R->tile_end[s], m, &H);

        if (per_entry) {
            sscm_row_lut *lp = (V->eval_mode == SSCM_EVAL_LUT) ? lut : NULL;
            if (!H.all_ones) sscm_values_from_vh(buf, &H, m, sc->vals);
            for (uint32_t o = 0; o < m; o += 64u) {
                unsigned e = (m - o < 64u) ? (m - o) : 64u;
                const uint32_t *id = sc->ids + o;
                const uint32_t *vc = H.all_ones ? NULL : (sc->vals + o);
                SSCM_SFX(sscm_spmm_eval_chunk)(V, lp, ro, glo, id, vc, e, 1, wv_arr);
                for (unsigned j = 0; j < e; j++) {
                    uint32_t sid = glo + id[j];
                    SSCM_SCALAR wv = wv_arr[j];
                    for (int64_t p = st_ptr[sid]; p < st_ptr[sid + 1]; p++) Y_base[y_off + (size_t)st_col[p]] += wv * sv[p];
                }
            }
            continue;
        }

        if (H.all_ones) {
            for (uint32_t j = 0; j < m; j++) {
                uint32_t sid = glo + sc->ids[j];
                for (int64_t p = st_ptr[sid]; p < st_ptr[sid + 1]; p++) Y_base[y_off + (size_t)st_col[p]] += w1 * sv[p];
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
                    for (int64_t p = st_ptr[sid]; p < st_ptr[sid + 1]; p++) Y_base[y_off + (size_t)st_col[p]] += w1 * sv[p];
                }
            } else {
                uint64_t eq = (~gt1) & sscm_lowmask(e);
                for (; eq; eq &= eq - 1ULL) {
                    uint32_t sid = glo + id[(unsigned)ctz64(eq)];
                    for (int64_t p = st_ptr[sid]; p < st_ptr[sid + 1]; p++) Y_base[y_off + (size_t)st_col[p]] += w1 * sv[p];
                }
                unsigned ng = SSCM_SFX(sscm_spmm_eval_gt1)(lut, V, gt1, e, vv, gpos, wv_arr);
                for (unsigned gi = 0; gi < ng; gi++) {
                    uint32_t sid = glo + id[gpos[gi]];
                    SSCM_SCALAR wv = wv_arr[gi];
                    for (int64_t p = st_ptr[sid]; p < st_ptr[sid + 1]; p++) Y_base[y_off + (size_t)st_col[p]] += wv * sv[p];
                }
            }
        }
    }
}

static inline void SSCM_SFX(sscm_rmatmul_fast_row)(
    const sscm_rmatmul_ctx *ctx, const sscm_store *St, const sscm_view *V,
    const uint8_t *buf, sscm_rec *R, uint64_t mk, double w1_d,
    sscm_row_lut *lut, int64_t ro, size_t z_slot_off, sscm_scratch *sc
) {
    const int kt = ctx->kt;
    const int k0 = ctx->k0;
    const int per_entry = (V->eval_mode == SSCM_EVAL_INLINE || V->c_post);
    SSCM_SCALAR *SSCM_RESTRICT Z_base = (SSCM_SCALAR *)ctx->slot_Z;
    const SSCM_SCALAR *SSCM_RESTRICT U_base = (const SSCM_SCALAR *)ctx->U_mat;
    size_t u_off = (size_t)(ro * ctx->ldu + k0);
    SSCM_SCALAR u_w1_stk[64];
    SSCM_SCALAR *SSCM_RESTRICT u_w1 = (kt <= 64) ? u_w1_stk : (SSCM_SCALAR *)sc->extra;
    SSCM_SCALAR w1 = (SSCM_SCALAR)w1_d;
    uint32_t vv[64];
    uint8_t gpos[64];
    SSCM_SCALAR wv_arr[64];

    if (!per_entry) {
        SSCM_VEC_LOOP
        for (int k = 0; k < kt; k++) u_w1[k] = U_base[u_off + (size_t)k] * w1;
    }

    for (; mk; mk &= mk - 1ULL) {
        int s = ctz64(mk);
        uint32_t glo = (uint32_t)St->L.col_cuts[s];
        uint32_t U = sscm_tile_width(St, s);
        const int tile_col_all = V->col_of_stored ? V->tile_col_all[s] : 1;
        size_t vpos = 0u;
        uint32_t m = sscm_tile(buf, R, s, U, sc->ids, NULL, sc, &vpos);
        if (!m) continue;
        sscm_vh H;
        sscm_vhdr(buf, vpos, R->tile_end[s], m, &H);

        if (per_entry) {
            if (!H.all_ones) sscm_values_from_vh(buf, &H, m, sc->vals);
            if (tile_col_all) {
                for (uint32_t o = 0; o < m; o += 64u) {
                    unsigned e = (m - o < 64u) ? (m - o) : 64u;
                    const uint32_t *id = sc->ids + o;
                    const uint32_t *vc = H.all_ones ? NULL : (sc->vals + o);
                    SSCM_SFX(sscm_spmm_eval_chunk)(V, lut, ro, glo, id, vc, e, 1, wv_arr);
                    for (unsigned j = 0; j < e; j++) {
                        uint32_t sid = glo + id[j];
                        SSCM_SCALAR wv = wv_arr[j];
                        size_t z_off = z_slot_off + (size_t)sid * (size_t)kt;
                        SSCM_VEC_LOOP
                        for (int k = 0; k < kt; k++) Z_base[z_off + (size_t)k] += wv * U_base[u_off + (size_t)k];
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
                        SSCM_SFX(sscm_spmm_eval_sids_chunk)(V, lut, ro, sel_sid, H.all_ones ? NULL : sel_v, 64u, 1, wv_arr);
                        for (unsigned u = 0; u < 64u; u++) {
                            SSCM_SCALAR wv = wv_arr[u];
                            size_t z_off = z_slot_off + (size_t)sel_sid[u] * (size_t)kt;
                            SSCM_VEC_LOOP
                            for (int k = 0; k < kt; k++) Z_base[z_off + (size_t)k] += wv * U_base[u_off + (size_t)k];
                        }
                        ns = 0u;
                    }
                }
                if (ns > 0u) {
                    SSCM_SFX(sscm_spmm_eval_sids_chunk)(V, lut, ro, sel_sid, H.all_ones ? NULL : sel_v, ns, 1, wv_arr);
                    for (unsigned u = 0; u < ns; u++) {
                        SSCM_SCALAR wv = wv_arr[u];
                        size_t z_off = z_slot_off + (size_t)sel_sid[u] * (size_t)kt;
                        SSCM_VEC_LOOP
                        for (int k = 0; k < kt; k++) Z_base[z_off + (size_t)k] += wv * U_base[u_off + (size_t)k];
                    }
                }
            }
            continue;
        }

        if (H.all_ones) {
            for (uint32_t j = 0; j < m; j++) {
                uint32_t sid = glo + sc->ids[j];
                if (!tile_col_all && V->col_of_stored[sid] < 0) continue;
                size_t z_off = z_slot_off + (size_t)sid * (size_t)kt;
                SSCM_VEC_LOOP
                for (int k = 0; k < kt; k++) Z_base[z_off + (size_t)k] += u_w1[k];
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
                    size_t z_off = z_slot_off + (size_t)sid * (size_t)kt;
                    SSCM_VEC_LOOP
                    for (int k = 0; k < kt; k++) Z_base[z_off + (size_t)k] += u_w1[k];
                }
            } else {
                uint64_t eq = (~gt1) & sscm_lowmask(e);
                for (; eq; eq &= eq - 1ULL) {
                    unsigned u = (unsigned)ctz64(eq);
                    uint32_t sid = glo + id[u];
                    if (!tile_col_all && V->col_of_stored[sid] < 0) continue;
                    size_t z_off = z_slot_off + (size_t)sid * (size_t)kt;
                    SSCM_VEC_LOOP
                    for (int k = 0; k < kt; k++) Z_base[z_off + (size_t)k] += u_w1[k];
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
                        size_t z_off = z_slot_off + (size_t)sid * (size_t)kt;
                        SSCM_VEC_LOOP
                        for (int k = 0; k < kt; k++) Z_base[z_off + (size_t)k] += wv * U_base[u_off + (size_t)k];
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
                                size_t z_off = z_slot_off + (size_t)sid * (size_t)kt;
                                SSCM_VEC_LOOP
                                for (int k = 0; k < kt; k++) Z_base[z_off + (size_t)k] += wv * U_base[u_off + (size_t)k];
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
                            size_t z_off = z_slot_off + (size_t)sid * (size_t)kt;
                            SSCM_VEC_LOOP
                            for (int k = 0; k < kt; k++) Z_base[z_off + (size_t)k] += wv * U_base[u_off + (size_t)k];
                        }
                    }
                }
            }
        }
    }
}

static inline void SSCM_SFX(sscm_rmm_seg_flush)(
    const sscm_rmm_seg_ctx *ctx, const sscm_view *V,
    int s, int needs_lock, uint32_t glo, uint32_t U, int k0, int kt,
    const int32_t *tile_sos, const SSCM_SCALAR *SSCM_RESTRICT Zs
) {
    if (needs_lock) mutex_lock(&ctx->seg_mu[s]);
    SSCM_SCALAR *SSCM_RESTRICT Z_base = (SSCM_SCALAR *)ctx->Z;
    for (uint32_t id = 0; id < U; id++) {
        int32_t sid = (int32_t)(glo + id);
        int32_t co = V->col_of_stored ? V->col_of_stored[sid] : tile_sos[id];
        if (co < 0) continue;
        size_t d_off = (size_t)((int64_t)co * ctx->ldz + k0);
        size_t s_off = (size_t)id * (size_t)kt;
        if (ctx->cpost_in_epilogue) {
            SSCM_SCALAR cm = (SSCM_SCALAR)V->c_post_st[sid];
            SSCM_VEC_LOOP
            for (int k = 0; k < kt; k++) Z_base[d_off + (size_t)k] += cm * Zs[s_off + (size_t)k];
        } else {
            SSCM_VEC_LOOP
            for (int k = 0; k < kt; k++) Z_base[d_off + (size_t)k] += Zs[s_off + (size_t)k];
        }
    }
    if (needs_lock) mutex_unlock(&ctx->seg_mu[s]);
}

SSCM_INLINE void SSCM_SFX(sscm_rmm_seg_row)(
    const sscm_rmm_seg_ctx *ctx, const sscm_view *V,
    int s, int64_t i, uint32_t glo, uint32_t U, int tile_col_all, int per_entry, int kt,
    SSCM_SCALAR *SSCM_RESTRICT u_w1, SSCM_SCALAR *SSCM_RESTRICT Zs, sscm_scratch *sc,
    const int record_tape, sscm_rmm_tape *tp, uint32_t *p_n_act, uint32_t *p_eq_cnt, uint32_t *p_gt_cnt
) {
    if (!((ctx->win_R[i].tile_mask >> s) & 1ULL)) return;
    size_t vpos = 0u;
    uint32_t m = sscm_seg_ro(ctx->win_buf[i], &ctx->win_R[i], s, U, sc->ids, sc, &vpos);
    if (!m) return;
    sscm_vh H;
    sscm_vhdr(ctx->win_buf[i], vpos, ctx->win_R[i].tile_end[s], m, &H);

    int64_t ro = ctx->w0 + i;
    const SSCM_SCALAR *SSCM_RESTRICT U_base = (const SSCM_SCALAR *)ctx->U_mat;
    size_t u_off = (size_t)(ro * ctx->ldu);
    uint32_t eq_start = record_tape ? *p_eq_cnt : 0u;
    uint32_t gt_start = record_tape ? *p_gt_cnt : 0u;
    SSCM_SCALAR *SSCM_RESTRICT gt_vals = record_tape ? (SSCM_SCALAR *)tp->gt_vals : NULL;
    uint32_t vv[64];
    uint8_t gpos[64];
    SSCM_SCALAR wv_arr[64];

    if (per_entry) {
        sscm_row_lut row_lut;
        sscm_row_lut *lut = NULL;
        if (V->eval_mode == SSCM_EVAL_LUT) {
            lut = &row_lut;
            sscm_lut_init_with_w1(lut, V, ro, ctx->win_w1[i]);
        }
        if (!H.all_ones) sscm_values_from_vh(ctx->win_buf[i], &H, m, sc->vals);
        if (tile_col_all) {
            for (uint32_t o = 0; o < m; o += 64u) {
                unsigned e = (m - o < 64u) ? (m - o) : 64u;
                const uint32_t *id = sc->ids + o;
                const uint32_t *vc = H.all_ones ? NULL : (sc->vals + o);
                SSCM_SFX(sscm_spmm_eval_chunk)(V, lut, ro, glo, id, vc, e, 1, wv_arr);
                for (unsigned j = 0; j < e; j++) {
                    uint32_t idj = id[j];
                    SSCM_SCALAR wv = wv_arr[j];
                    if (record_tape) {
                        uint32_t g = (*p_gt_cnt)++;
                        tp->gt_ids[g] = (uint16_t)idj;
                        gt_vals[g] = wv;
                    }
                    size_t z_off = (size_t)idj * (size_t)kt;
                    SSCM_VEC_LOOP
                    for (int k = 0; k < kt; k++) Zs[z_off + (size_t)k] += wv * U_base[u_off + (size_t)k];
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
                    SSCM_SFX(sscm_spmm_eval_sids_chunk)(V, lut, ro, sel_sid, H.all_ones ? NULL : sel_v, 64u, 1, wv_arr);
                    for (unsigned u = 0; u < 64u; u++) {
                        uint32_t idu = sel_id[u];
                        SSCM_SCALAR wv = wv_arr[u];
                        if (record_tape) {
                            uint32_t g = (*p_gt_cnt)++;
                            tp->gt_ids[g] = (uint16_t)idu;
                            gt_vals[g] = wv;
                        }
                        size_t z_off = (size_t)idu * (size_t)kt;
                        SSCM_VEC_LOOP
                        for (int k = 0; k < kt; k++) Zs[z_off + (size_t)k] += wv * U_base[u_off + (size_t)k];
                    }
                    ns = 0u;
                }
            }
            if (ns > 0u) {
                SSCM_SFX(sscm_spmm_eval_sids_chunk)(V, lut, ro, sel_sid, H.all_ones ? NULL : sel_v, ns, 1, wv_arr);
                for (unsigned u = 0; u < ns; u++) {
                    uint32_t idu = sel_id[u];
                    SSCM_SCALAR wv = wv_arr[u];
                    if (record_tape) {
                        uint32_t g = (*p_gt_cnt)++;
                        tp->gt_ids[g] = (uint16_t)idu;
                        gt_vals[g] = wv;
                    }
                    size_t z_off = (size_t)idu * (size_t)kt;
                    SSCM_VEC_LOOP
                    for (int k = 0; k < kt; k++) Zs[z_off + (size_t)k] += wv * U_base[u_off + (size_t)k];
                }
            }
        }
    } else {
        SSCM_SCALAR w1 = (SSCM_SCALAR)ctx->win_w1[i];
        SSCM_VEC_LOOP
        for (int k = 0; k < kt; k++) u_w1[k] = U_base[u_off + (size_t)k] * w1;

        if (H.all_ones) {
            if (tile_col_all) {
                for (uint32_t j = 0; j < m; j++) {
                    uint32_t idj = sc->ids[j];
                    if (record_tape) tp->eq_ids[(*p_eq_cnt)++] = (uint16_t)idj;
                    size_t z_off = (size_t)idj * (size_t)kt;
                    SSCM_VEC_LOOP
                    for (int k = 0; k < kt; k++) Zs[z_off + (size_t)k] += u_w1[k];
                }
            } else {
                for (uint32_t j = 0; j < m; j++) {
                    uint32_t idj = sc->ids[j];
                    if (V->col_of_stored[glo + idj] < 0) continue;
                    if (record_tape) tp->eq_ids[(*p_eq_cnt)++] = (uint16_t)idj;
                    size_t z_off = (size_t)idj * (size_t)kt;
                    SSCM_VEC_LOOP
                    for (int k = 0; k < kt; k++) Zs[z_off + (size_t)k] += u_w1[k];
                }
            }
        } else {
            sscm_row_lut lut;
            int lut_ready = 0;
            uint32_t rk = 0u, ov_cur = 0u, next_ov_idx = ~0u, next_ov_val = 0u;
            if (H.n_ovf && H.ovf_mode == 0u) next_ov_idx = sscm_ovf_read(ctx->win_buf[i], &H, 0u, m, &next_ov_val);

            for (uint32_t o = 0; o < m; o += 64u) {
                unsigned e = (m - o < 64u) ? (m - o) : 64u;
                const uint32_t *id = sc->ids + o;
                uint64_t gt1 = sscm_vchunk_gt1(ctx->win_buf[i], &H, m, o, e, &rk, &ov_cur, &next_ov_idx, &next_ov_val, vv);
                if (gt1 == 0ULL) {
                    if (tile_col_all) {
                        for (unsigned j = 0; j < e; j++) {
                            uint32_t idj = id[j];
                            if (record_tape) tp->eq_ids[(*p_eq_cnt)++] = (uint16_t)idj;
                            size_t z_off = (size_t)idj * (size_t)kt;
                            SSCM_VEC_LOOP
                            for (int k = 0; k < kt; k++) Zs[z_off + (size_t)k] += u_w1[k];
                        }
                    } else {
                        for (unsigned j = 0; j < e; j++) {
                            uint32_t idj = id[j];
                            if (V->col_of_stored[glo + idj] < 0) continue;
                            if (record_tape) tp->eq_ids[(*p_eq_cnt)++] = (uint16_t)idj;
                            size_t z_off = (size_t)idj * (size_t)kt;
                            SSCM_VEC_LOOP
                            for (int k = 0; k < kt; k++) Zs[z_off + (size_t)k] += u_w1[k];
                        }
                    }
                } else {
                    uint64_t eq = (~gt1) & sscm_lowmask(e);
                    if (tile_col_all) {
                        for (; eq; eq &= eq - 1ULL) {
                            uint32_t idu = id[(unsigned)ctz64(eq)];
                            if (record_tape) tp->eq_ids[(*p_eq_cnt)++] = (uint16_t)idu;
                            size_t z_off = (size_t)idu * (size_t)kt;
                            SSCM_VEC_LOOP
                            for (int k = 0; k < kt; k++) Zs[z_off + (size_t)k] += u_w1[k];
                        }
                    } else {
                        for (; eq; eq &= eq - 1ULL) {
                            uint32_t idu = id[(unsigned)ctz64(eq)];
                            if (V->col_of_stored[glo + idu] < 0) continue;
                            if (record_tape) tp->eq_ids[(*p_eq_cnt)++] = (uint16_t)idu;
                            size_t z_off = (size_t)idu * (size_t)kt;
                            SSCM_VEC_LOOP
                            for (int k = 0; k < kt; k++) Zs[z_off + (size_t)k] += u_w1[k];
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
                            uint32_t idu = id[u];
                            SSCM_SCALAR wv = (SSCM_SCALAR)vv[u];
                            if (record_tape) {
                                uint32_t g = (*p_gt_cnt)++;
                                tp->gt_ids[g] = (uint16_t)idu;
                                gt_vals[g] = wv;
                            }
                            size_t z_off = (size_t)idu * (size_t)kt;
                            SSCM_VEC_LOOP
                            for (int k = 0; k < kt; k++) Zs[z_off + (size_t)k] += wv * U_base[u_off + (size_t)k];
                        }
                    } else {
                        if (V->eval_mode == SSCM_EVAL_LUT && !lut_ready) {
                            sscm_lut_init_with_w1(&lut, V, ro, ctx->win_w1[i]);
                            lut_ready = 1;
                        }
                        uint64_t cold = gt1;
                        if (!lut.has_hi && (!lut.has_c || ctx->cpost_in_epilogue)) {
                            uint64_t vm = lut.valid_mask;
                            const double *SSCM_RESTRICT tbl = lut.lut;
                            cold = 0ULL;
                            for (uint64_t w = gt1; w; w &= w - 1ULL) {
                                unsigned u = (unsigned)ctz64(w);
                                uint32_t x = vv[u];
                                if (SSCM_LIKELY(x < 64u && ((vm >> x) & 1ULL))) {
                                    uint32_t idu = id[u];
                                    SSCM_SCALAR wv = (SSCM_SCALAR)tbl[x];
                                    if (record_tape) {
                                        uint32_t g = (*p_gt_cnt)++;
                                        tp->gt_ids[g] = (uint16_t)idu;
                                        gt_vals[g] = wv;
                                    }
                                    size_t z_off = (size_t)idu * (size_t)kt;
                                    SSCM_VEC_LOOP
                                    for (int k = 0; k < kt; k++) Zs[z_off + (size_t)k] += wv * U_base[u_off + (size_t)k];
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
                                if (record_tape) {
                                    uint32_t g = (*p_gt_cnt)++;
                                    tp->gt_ids[g] = (uint16_t)idu;
                                    gt_vals[g] = wv;
                                }
                                size_t z_off = (size_t)idu * (size_t)kt;
                                SSCM_VEC_LOOP
                                for (int k = 0; k < kt; k++) Zs[z_off + (size_t)k] += wv * U_base[u_off + (size_t)k];
                            }
                        }
                    }
                }
            }
        }
    }

    if (record_tape && (*p_eq_cnt > eq_start || *p_gt_cnt > gt_start)) {
        uint32_t r = *p_n_act;
        tp->act_i[r] = (uint16_t)i;
        tp->row_eq[r + 1u] = *p_eq_cnt;
        tp->row_gt[r + 1u] = *p_gt_cnt;
        *p_n_act = r + 1u;
    }
}

static inline void SSCM_SFX(sscm_rmm_seg_run)(
    const sscm_rmm_seg_ctx *ctx, const sscm_store *St, const sscm_view *V,
    const sscm_rmm_task *tk, uint32_t glo, uint32_t U, int tile_col_all, int use_zseg,
    void *u_w1_buf, void *Z_seg, sscm_rmm_tape *tp, sscm_scratch *sc
) {
    const int s = tk->s;
    const int64_t i0 = tk->i0, i1 = tk->i1;
    const int ncols = ctx->ncols;
    const int per_entry = (V->eval_mode == SSCM_EVAL_INLINE || (V->c_post && !ctx->cpost_in_epilogue));
    SSCM_SCALAR *SSCM_RESTRICT u_w1 = (SSCM_SCALAR *)u_w1_buf;

    int32_t tile_sos_buf[SSCM_RMM_SEG_CAP];
    const int32_t *tile_sos = NULL;
    if (!V->col_of_stored) {
        if (St->L.src_of_stored) {
#ifdef __CPROVER__
            for (uint32_t j = 0u; j < U; j++) tile_sos_buf[j] = St->L.src_of_stored[glo + j];
            tile_sos = tile_sos_buf;
#else
            tile_sos = St->L.src_of_stored + glo;
#endif
        } else {
            sscm_sos_decode_tile(St, s, tile_sos_buf);
            tile_sos = tile_sos_buf;
        }
    }

    if (use_zseg) {
        SSCM_SCALAR *SSCM_RESTRICT Zs = (SSCM_SCALAR *)Z_seg;
        if (ctx->n_panels == 1) {
            memset(Zs, 0, (size_t)U * (size_t)ncols * sizeof(SSCM_SCALAR));
            for (int64_t i = i0; i < i1; i++) {
                SSCM_SFX(sscm_rmm_seg_row)(
                    ctx, V, s, i, glo, U, tile_col_all, per_entry, ncols, u_w1, Zs, sc,
                    0, NULL, NULL, NULL, NULL
                );
                if (sscm_job_stop_often(sc)) return;
            }
            SSCM_SFX(sscm_rmm_seg_flush)(ctx, V, s, tk->needs_lock, glo, U, 0, ncols, tile_sos, Zs);
            return;
        }

        const int kt0 = (int)((int64_t)ncols / ctx->n_panels);
        const SSCM_SCALAR *SSCM_RESTRICT gt_vals = (const SSCM_SCALAR *)tp->gt_vals;
        for (int64_t ib0 = i0, ib1 = i0; ib0 < i1; ib0 = ib1) {
            uint32_t m_sum = 0u;
            while (ib1 < i1 && (uint32_t)(ib1 - ib0) < SSCM_RMM_TAPE_ROWS) {
                if ((ctx->win_R[ib1].tile_mask >> s) & 1ULL) {
                    uint32_t ms = ctx->win_R[ib1].tile_nnz[s];
                    if (ms > SSCM_RMM_TAPE_NNZ) ms = SSCM_RMM_TAPE_NNZ;
                    if (m_sum > 0u && m_sum + ms > SSCM_RMM_TAPE_NNZ) break;
                    m_sum += ms;
                }
                ib1++;
            }
            if (m_sum == 0u) continue;

            memset(Zs, 0, (size_t)U * (size_t)kt0 * sizeof(SSCM_SCALAR));
            uint32_t n_act = 0u, eq_cnt = 0u, gt_cnt = 0u;
            tp->row_eq[0] = 0u;
            tp->row_gt[0] = 0u;

            for (int64_t i = ib0; i < ib1; i++) {
                SSCM_SFX(sscm_rmm_seg_row)(
                    ctx, V, s, i, glo, U, tile_col_all, per_entry, kt0, u_w1, Zs, sc,
                    1, tp, &n_act, &eq_cnt, &gt_cnt
                );
                if (sscm_job_stop_often(sc)) return;
            }
            if (n_act == 0u) continue;

            SSCM_SFX(sscm_rmm_seg_flush)(ctx, V, s, tk->needs_lock, glo, U, 0, kt0, tile_sos, Zs);

            for (int p = 1; p < ctx->n_panels; p++) {
                int k0 = (int)(((int64_t)p * ncols) / ctx->n_panels);
                int k1 = (int)(((int64_t)(p + 1) * ncols) / ctx->n_panels);
                int kt = k1 - k0;
                memset(Zs, 0, (size_t)U * (size_t)kt * sizeof(SSCM_SCALAR));
                for (uint32_t r = 0u; r < n_act; r++) {
                    int64_t i = (int64_t)tp->act_i[r];
                    const SSCM_SCALAR *SSCM_RESTRICT U_base = (const SSCM_SCALAR *)ctx->U_mat;
                    size_t u_off = (size_t)((ctx->w0 + i) * ctx->ldu + k0);
                    uint32_t e0 = tp->row_eq[r], e1 = tp->row_eq[r + 1u];
                    if (e0 < e1) {
                        SSCM_SCALAR w1 = (SSCM_SCALAR)ctx->win_w1[i];
                        SSCM_VEC_LOOP
                        for (int k = 0; k < kt; k++) u_w1[k] = U_base[u_off + (size_t)k] * w1;
                        for (uint32_t e = e0; e < e1; e++) {
                            size_t z_off = (size_t)tp->eq_ids[e] * (size_t)kt;
                            SSCM_VEC_LOOP
                            for (int k = 0; k < kt; k++) Zs[z_off + (size_t)k] += u_w1[k];
                        }
                    }
                    uint32_t g0 = tp->row_gt[r], g1 = tp->row_gt[r + 1u];
                    for (uint32_t g = g0; g < g1; g++) {
                        SSCM_SCALAR wv = gt_vals[g];
                        size_t z_off = (size_t)tp->gt_ids[g] * (size_t)kt;
                        SSCM_VEC_LOOP
                        for (int k = 0; k < kt; k++) Zs[z_off + (size_t)k] += wv * U_base[u_off + (size_t)k];
                    }
                    if ((r & 63u) == 63u && sscm_job_stop_often(sc)) return;
                }
                SSCM_SFX(sscm_rmm_seg_flush)(ctx, V, s, tk->needs_lock, glo, U, k0, kt, tile_sos, Zs);
            }
        }
        return;
    }

    /* Direct unbuffered 1-pass scatter across `0 .. ncols` (`Ps == 1`, disjoint output columns) */
    sscm_row_lut lut;
    SSCM_SCALAR wv_arr[64];
    for (int64_t i = i0; i < i1; i++) {
        if (!((ctx->win_R[i].tile_mask >> s) & 1ULL)) continue;
        int64_t ro = ctx->w0 + i;
        size_t vpos = 0u;
        uint32_t m = sscm_seg_ro(ctx->win_buf[i], &ctx->win_R[i], s, U, sc->ids, sc, &vpos);
        if (!m) continue;
        sscm_vh H;
        sscm_vhdr(ctx->win_buf[i], vpos, ctx->win_R[i].tile_end[s], m, &H);
        if (!H.all_ones) sscm_values_from_vh(ctx->win_buf[i], &H, m, sc->vals);
        if (V->eval_mode == SSCM_EVAL_LUT) sscm_lut_init_with_w1(&lut, V, ro, ctx->win_w1[i]);
        const SSCM_SCALAR *SSCM_RESTRICT U_base = (const SSCM_SCALAR *)ctx->U_mat;
        size_t u_off = (size_t)(ro * ctx->ldu);
        SSCM_SCALAR *SSCM_RESTRICT Z_base = (SSCM_SCALAR *)ctx->Z;

        for (uint32_t o = 0; o < m; o += 64u) {
            unsigned e = (m - o < 64u) ? (m - o) : 64u;
            const uint32_t *id = sc->ids + o;
            const uint32_t *vc = H.all_ones ? NULL : (sc->vals + o);
            if (sizeof(SSCM_SCALAR) == sizeof(float)) {
                sscm_eval_seg_chunk_f32(V, &lut, ro, glo, id, vc, e, 1, (float *)wv_arr);
            } else {
                sscm_eval_seg_chunk_f64(V, &lut, ro, glo, id, vc, e, 1, (double *)wv_arr);
            }
            for (unsigned j = 0; j < e; j++) {
                uint32_t idj = id[j];
                int32_t sid = (int32_t)(glo + idj);
                int32_t co = V->col_of_stored ? V->col_of_stored[sid] : tile_sos[idj];
                if (co < 0) continue;
                SSCM_SCALAR wv = wv_arr[j];
                size_t d_off = (size_t)((int64_t)co * ctx->ldz);
                SSCM_VEC_LOOP
                for (int k = 0; k < ncols; k++) Z_base[d_off + (size_t)k] += wv * U_base[u_off + (size_t)k];
            }
        }
        if (sscm_job_stop_often(sc)) return;
    }
}

static inline void SSCM_SFX(sscm_rmm_tr_acc_panels)(
    const sscm_store *St, const sscm_view *V,
    uint32_t glo, uint32_t U, int ncols, int n_panels, int cpost_in_epilogue, int64_t ro_w0,
    size_t e0, size_t e1, const uint32_t *SSCM_RESTRICT brc, const void *bkt_wv,
    const void *U_mat, int64_t ldu, void *Z, int64_t ldz,
    void *ws_base, sscm_scratch *sc
) {
    SSCM_SCALAR *SSCM_RESTRICT Zs = (SSCM_SCALAR *)ws_base;
    const SSCM_SCALAR *SSCM_RESTRICT bwv = (const SSCM_SCALAR *)bkt_wv;
    const SSCM_SCALAR *SSCM_RESTRICT U_base = (const SSCM_SCALAR *)U_mat;
    SSCM_SCALAR *SSCM_RESTRICT Z_base = (SSCM_SCALAR *)Z;
    for (int p = 0; p < n_panels; p++) {
        int k0 = (int)(((int64_t)p * ncols) / n_panels);
        int k1 = (int)(((int64_t)(p + 1) * ncols) / n_panels);
        int kt = k1 - k0;
        memset(Zs, 0, (size_t)U * (size_t)kt * sizeof(SSCM_SCALAR));
        for (size_t e = e0; e < e1; e++) {
            uint32_t rc = brc[e];
            int64_t ro = ro_w0 + (int64_t)(rc >> 16);
            SSCM_SCALAR wv = bwv[e];
            size_t z_off = (size_t)(rc & 0xFFFFu) * (size_t)kt;
            size_t u_off = (size_t)(ro * ldu + k0);
            SSCM_VEC_LOOP
            for (int k = 0; k < kt; k++) Zs[z_off + (size_t)k] += wv * U_base[u_off + (size_t)k];
            if ((e & 4095u) == 4095u && sscm_job_stop_often(sc)) return;
        }
        for (uint32_t id = 0; id < U; id++) {
            int32_t sid = (int32_t)(glo + id);
            int32_t co = V->col_of_stored ? V->col_of_stored[sid] : St->L.src_of_stored[sid];
            if (co < 0) continue;
            size_t d_off = (size_t)((int64_t)co * ldz + k0);
            size_t s_off = (size_t)id * (size_t)kt;
            if (cpost_in_epilogue) {
                SSCM_SCALAR cm = (SSCM_SCALAR)V->c_post_st[sid];
                SSCM_VEC_LOOP
                for (int k = 0; k < kt; k++) Z_base[d_off + (size_t)k] += cm * Zs[s_off + (size_t)k];
            } else {
                SSCM_VEC_LOOP
                for (int k = 0; k < kt; k++) Z_base[d_off + (size_t)k] += Zs[s_off + (size_t)k];
            }
        }
    }
}

#undef SSCM_SCALAR
#undef SSCM_SFX
