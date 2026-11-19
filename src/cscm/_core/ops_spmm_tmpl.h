/* ops_spmm_tmpl.h: Type-generic C11 include-template instantiated for `float` (`_f32`) and `double` (`_f64`)
   inside `ops_spmm.h`. Eliminates duplicated `CSCM_OK_F32` / `CSCM_OK_F64` SpMM & rSpMM inner loops with
   zero runtime dispatch overhead and identical `-ffp-contract=off` IEEE-754 rounding semantics. */

#if !defined(CSCM_SCALAR) || !defined(CSCM_SFX)
#error "ops_spmm_tmpl.h must be included with CSCM_SCALAR and CSCM_SFX defined"
#endif

#ifndef CSCM_VEC_LOOP
#if defined(__clang__)
#define CSCM_VEC_LOOP _Pragma("clang loop vectorize(enable)")
#elif defined(__GNUC__)
#define CSCM_VEC_LOOP _Pragma("GCC ivdep")
#else
#define CSCM_VEC_LOOP
#endif
#endif

CSCM_INLINE CSCM_SCALAR CSCM_SFX(cscm_spmm_lut_row)(cscm_row_lut *L, const cscm_view *V, uint32_t x) {
    if (sizeof(CSCM_SCALAR) == sizeof(float) && !L->has_c) {
        return (CSCM_SCALAR)cscm_lut_eval_row_f32(L, V, x);
    }
    return (CSCM_SCALAR)cscm_lut_eval_row(L, V, x);
}

static inline void CSCM_SFX(cscm_matmul_fast_tile)(
    const cscm_matmul_ctx *ctx, const cscm_store *St, const cscm_view *V,
    cscm_rec *Rs, const uint8_t *const *bufs, cscm_row_lut *luts, const double *w1_d,
    int64_t cb0, int nb, uint64_t any_mask, cscm_scratch *sc
) {
    const int K = ctx->ncols;
    const CSCM_SCALAR *CSCM_RESTRICT W_st = (const CSCM_SCALAR *)ctx->W_st;
    CSCM_SCALAR *CSCM_RESTRICT acc1 = (CSCM_SCALAR *)sc->extra;
    uint32_t vv[64];

    for (uint64_t smk = any_mask; smk; smk &= smk - 1ULL) {
        int s = ctz64(smk);
        uint32_t glo = (uint32_t)St->L.seg_lo[s];
        uint32_t U = cscm_seg_u(St, s);
        const int seg_all = V->col_of_stored ? V->seg_all[s] : 1;

        for (int bi = 0; bi < nb; bi++) {
            if (!((Rs[bi].seg_mask >> s) & 1ULL)) continue;
            size_t vpos = 0u;
            uint32_t m = cscm_seg(bufs[bi], &Rs[bi], s, U, sc->ids, NULL, sc, &vpos);
            if (!m) continue;
            cscm_vh H;
            cscm_vhdr(bufs[bi], vpos, Rs[bi].seg_end[s], m, &H);

            CSCM_SCALAR *CSCM_RESTRICT yrow = (CSCM_SCALAR *)ctx->Y + (cb0 + bi) * ctx->ldy;
            CSCM_SCALAR w1 = (CSCM_SCALAR)w1_d[bi];
            memset(acc1, 0, sizeof(CSCM_SCALAR) * (size_t)K);

            if (H.all_ones) {
                if (seg_all) {
                    for (uint32_t j = 0; j < m; j++) {
                        const CSCM_SCALAR *CSCM_RESTRICT wr = W_st + (size_t)(glo + sc->ids[j]) * (size_t)K;
                        CSCM_VEC_LOOP
                        for (int k = 0; k < K; k++) acc1[k] += wr[k];
                    }
                } else {
                    for (uint32_t j = 0; j < m; j++) {
                        uint32_t sid = glo + sc->ids[j];
                        if (V->col_of_stored[sid] < 0) continue;
                        const CSCM_SCALAR *CSCM_RESTRICT wr = W_st + (size_t)sid * (size_t)K;
                        CSCM_VEC_LOOP
                        for (int k = 0; k < K; k++) acc1[k] += wr[k];
                    }
                }
                CSCM_VEC_LOOP
                for (int k = 0; k < K; k++) yrow[k] += w1 * acc1[k];
                continue;
            }

            uint32_t rk = 0u, ov_cur = 0u, next_ov_idx = ~0u, next_ov_val = 0u;
            if (H.n_ovf && H.ovf_mode == 0u) next_ov_idx = cscm_ovf_read(bufs[bi], &H, 0u, m, &next_ov_val);

            for (uint32_t o = 0; o < m; o += 64u) {
                unsigned e = (m - o < 64u) ? (m - o) : 64u;
                const uint32_t *id = sc->ids + o;
                uint64_t gt1 = cscm_vchunk_gt1(bufs[bi], &H, m, o, e, &rk, &ov_cur, &next_ov_idx, &next_ov_val, vv);
                if (gt1 == 0ULL) {
                    if (seg_all) {
                        for (unsigned j = 0; j < e; j++) {
                            const CSCM_SCALAR *CSCM_RESTRICT wr = W_st + (size_t)(glo + id[j]) * (size_t)K;
                            CSCM_VEC_LOOP
                            for (int k = 0; k < K; k++) acc1[k] += wr[k];
                        }
                    } else {
                        for (unsigned j = 0; j < e; j++) {
                            uint32_t sid = glo + id[j];
                            if (V->col_of_stored[sid] < 0) continue;
                            const CSCM_SCALAR *CSCM_RESTRICT wr = W_st + (size_t)sid * (size_t)K;
                            CSCM_VEC_LOOP
                            for (int k = 0; k < K; k++) acc1[k] += wr[k];
                        }
                    }
                } else {
                    uint64_t eq = (~gt1) & cscm_lowmask(e);
                    if (seg_all) {
                        for (; eq; eq &= eq - 1ULL) {
                            unsigned u = (unsigned)ctz64(eq);
                            const CSCM_SCALAR *CSCM_RESTRICT wr = W_st + (size_t)(glo + id[u]) * (size_t)K;
                            CSCM_VEC_LOOP
                            for (int k = 0; k < K; k++) acc1[k] += wr[k];
                        }
                    } else {
                        for (; eq; eq &= eq - 1ULL) {
                            unsigned u = (unsigned)ctz64(eq);
                            uint32_t sid = glo + id[u];
                            if (V->col_of_stored[sid] < 0) continue;
                            const CSCM_SCALAR *CSCM_RESTRICT wr = W_st + (size_t)sid * (size_t)K;
                            CSCM_VEC_LOOP
                            for (int k = 0; k < K; k++) acc1[k] += wr[k];
                        }
                    }
                    for (; gt1; gt1 &= gt1 - 1ULL) {
                        unsigned u = (unsigned)ctz64(gt1);
                        uint32_t sid = glo + id[u];
                        if (!seg_all && V->col_of_stored[sid] < 0) continue;
                        CSCM_SCALAR wv = (V->eval_mode == CSCM_EVAL_RAW)
                                             ? (CSCM_SCALAR)vv[u]
                                             : CSCM_SFX(cscm_spmm_lut_row)(&luts[bi], V, vv[u]);
                        const CSCM_SCALAR *CSCM_RESTRICT wr = W_st + (size_t)sid * (size_t)K;
                        CSCM_VEC_LOOP
                        for (int k = 0; k < K; k++) yrow[k] += wv * wr[k];
                    }
                }
            }
            CSCM_VEC_LOOP
            for (int k = 0; k < K; k++) yrow[k] += w1 * acc1[k];
        }
    }
}

static inline void CSCM_SFX(cscm_matmul_sparse_fast_row)(
    const cscm_sp_matmul_ctx *ctx, const cscm_store *St, const cscm_view *V,
    const uint8_t *buf, cscm_rec *R, uint64_t mk, double w1_d,
    cscm_row_lut *lut, int64_t ro, const CSCM_SCALAR *sv, cscm_scratch *sc
) {
    const int64_t *st_ptr = ctx->st_ptr;
    const int32_t *st_col = ctx->st_col;
    CSCM_SCALAR *yr = (CSCM_SCALAR *)ctx->Y + ro * ctx->ldy;
    CSCM_SCALAR w1 = (CSCM_SCALAR)w1_d;
    uint32_t vv[64];

    for (; mk; mk &= mk - 1ULL) {
        int s = ctz64(mk);
        uint32_t glo = (uint32_t)St->L.seg_lo[s];
        uint32_t U = cscm_seg_u(St, s);
        size_t vpos = 0u;
        uint32_t m = cscm_seg(buf, R, s, U, sc->ids, NULL, sc, &vpos);
        if (!m) continue;
        cscm_vh H;
        cscm_vhdr(buf, vpos, R->seg_end[s], m, &H);

        if (H.all_ones) {
            for (uint32_t j = 0; j < m; j++) {
                uint32_t sid = glo + sc->ids[j];
                for (int64_t p = st_ptr[sid]; p < st_ptr[sid + 1]; p++) yr[st_col[p]] += w1 * sv[p];
            }
            continue;
        }
        uint32_t rk = 0u, ov_cur = 0u, next_ov_idx = ~0u, next_ov_val = 0u;
        if (H.n_ovf && H.ovf_mode == 0u) next_ov_idx = cscm_ovf_read(buf, &H, 0u, m, &next_ov_val);
        for (uint32_t o = 0; o < m; o += 64u) {
            unsigned e = (m - o < 64u) ? (m - o) : 64u;
            const uint32_t *id = sc->ids + o;
            uint64_t gt1 = cscm_vchunk_gt1(buf, &H, m, o, e, &rk, &ov_cur, &next_ov_idx, &next_ov_val, vv);
            if (gt1 == 0ULL) {
                for (unsigned j = 0; j < e; j++) {
                    uint32_t sid = glo + id[j];
                    for (int64_t p = st_ptr[sid]; p < st_ptr[sid + 1]; p++) yr[st_col[p]] += w1 * sv[p];
                }
            } else {
                uint64_t eq = (~gt1) & cscm_lowmask(e);
                for (; eq; eq &= eq - 1ULL) {
                    uint32_t sid = glo + id[(unsigned)ctz64(eq)];
                    for (int64_t p = st_ptr[sid]; p < st_ptr[sid + 1]; p++) yr[st_col[p]] += w1 * sv[p];
                }
                for (; gt1; gt1 &= gt1 - 1ULL) {
                    unsigned u = (unsigned)ctz64(gt1);
                    uint32_t sid = glo + id[u];
                    CSCM_SCALAR wv = (V->eval_mode == CSCM_EVAL_RAW)
                                         ? (CSCM_SCALAR)vv[u]
                                         : CSCM_SFX(cscm_spmm_lut_row)(lut, V, vv[u]);
                    for (int64_t p = st_ptr[sid]; p < st_ptr[sid + 1]; p++) yr[st_col[p]] += wv * sv[p];
                }
            }
        }
    }
}

static inline void CSCM_SFX(cscm_rmatmul_fast_row)(
    const cscm_rmatmul_ctx *ctx, const cscm_store *St, const cscm_view *V,
    const uint8_t *buf, cscm_rec *R, uint64_t mk, double w1_d,
    cscm_row_lut *lut, int64_t ro, void *Z_loc, cscm_scratch *sc
) {
    const int kt = ctx->kt;
    const int k0 = ctx->k0;
    CSCM_SCALAR *CSCM_RESTRICT Zs = (CSCM_SCALAR *)Z_loc;
    const CSCM_SCALAR *CSCM_RESTRICT ur = (const CSCM_SCALAR *)ctx->U_mat + ro * ctx->ldu + k0;
    CSCM_SCALAR *CSCM_RESTRICT u_w1 = (CSCM_SCALAR *)sc->extra;
    CSCM_SCALAR w1 = (CSCM_SCALAR)w1_d;
    uint32_t vv[64];

    CSCM_VEC_LOOP
    for (int k = 0; k < kt; k++) u_w1[k] = ur[k] * w1;

    for (; mk; mk &= mk - 1ULL) {
        int s = ctz64(mk);
        uint32_t glo = (uint32_t)St->L.seg_lo[s];
        uint32_t U = cscm_seg_u(St, s);
        const int seg_all = V->col_of_stored ? V->seg_all[s] : 1;
        size_t vpos = 0u;
        uint32_t m = cscm_seg(buf, R, s, U, sc->ids, NULL, sc, &vpos);
        if (!m) continue;
        cscm_vh H;
        cscm_vhdr(buf, vpos, R->seg_end[s], m, &H);

        if (H.all_ones) {
            for (uint32_t j = 0; j < m; j++) {
                uint32_t sid = glo + sc->ids[j];
                if (!seg_all && V->col_of_stored[sid] < 0) continue;
                CSCM_SCALAR *CSCM_RESTRICT zr = Zs + (size_t)sid * (size_t)kt;
                CSCM_VEC_LOOP
                for (int k = 0; k < kt; k++) zr[k] += u_w1[k];
            }
            continue;
        }

        uint32_t rk = 0u, ov_cur = 0u, next_ov_idx = ~0u, next_ov_val = 0u;
        if (H.n_ovf && H.ovf_mode == 0u) next_ov_idx = cscm_ovf_read(buf, &H, 0u, m, &next_ov_val);

        for (uint32_t o = 0; o < m; o += 64u) {
            unsigned e = (m - o < 64u) ? (m - o) : 64u;
            const uint32_t *id = sc->ids + o;
            uint64_t gt1 = cscm_vchunk_gt1(buf, &H, m, o, e, &rk, &ov_cur, &next_ov_idx, &next_ov_val, vv);
            if (gt1 == 0ULL) {
                for (unsigned j = 0; j < e; j++) {
                    uint32_t sid = glo + id[j];
                    if (!seg_all && V->col_of_stored[sid] < 0) continue;
                    CSCM_SCALAR *CSCM_RESTRICT zr = Zs + (size_t)sid * (size_t)kt;
                    CSCM_VEC_LOOP
                    for (int k = 0; k < kt; k++) zr[k] += u_w1[k];
                }
            } else {
                uint64_t eq = (~gt1) & cscm_lowmask(e);
                for (; eq; eq &= eq - 1ULL) {
                    unsigned u = (unsigned)ctz64(eq);
                    uint32_t sid = glo + id[u];
                    if (!seg_all && V->col_of_stored[sid] < 0) continue;
                    CSCM_SCALAR *CSCM_RESTRICT zr = Zs + (size_t)sid * (size_t)kt;
                    CSCM_VEC_LOOP
                    for (int k = 0; k < kt; k++) zr[k] += u_w1[k];
                }
                for (; gt1; gt1 &= gt1 - 1ULL) {
                    unsigned u = (unsigned)ctz64(gt1);
                    uint32_t sid = glo + id[u];
                    if (!seg_all && V->col_of_stored[sid] < 0) continue;
                    CSCM_SCALAR wv = (V->eval_mode == CSCM_EVAL_RAW)
                                         ? (CSCM_SCALAR)vv[u]
                                         : CSCM_SFX(cscm_spmm_lut_row)(lut, V, vv[u]);
                    CSCM_SCALAR *CSCM_RESTRICT zr = Zs + (size_t)sid * (size_t)kt;
                    CSCM_VEC_LOOP
                    for (int k = 0; k < kt; k++) zr[k] += wv * ur[k];
                }
            }
        }
    }
}

static inline void CSCM_SFX(cscm_rmm_seg_run)(
    const cscm_rmm_seg_ctx *ctx, const cscm_store *St, const cscm_view *V,
    const cscm_rmm_task *tk, uint32_t glo, uint32_t U, int seg_all, int use_zseg,
    void *u_w1_buf, void *Z_seg, cscm_scratch *sc
) {
    const int s = tk->s;
    const int64_t i0 = tk->i0, i1 = tk->i1;
    const int kt = ctx->kt;
    const int k0 = ctx->k0;
    CSCM_SCALAR *CSCM_RESTRICT u_w1 = (CSCM_SCALAR *)u_w1_buf;
    cscm_row_lut lut = {0};
    int64_t lut_ro = -1;
    uint32_t vv[64];

    if (use_zseg) {
        CSCM_SCALAR *CSCM_RESTRICT Zs = (CSCM_SCALAR *)Z_seg;
        for (int64_t i = i0; i < i1; i++) {
            if (!((ctx->win_R[i].seg_mask >> s) & 1ULL)) continue;
            int64_t ro = ctx->w0 + i;
            size_t vpos = 0u;
            uint32_t m = cscm_seg_ro(ctx->win_buf[i], &ctx->win_R[i], s, U, sc->ids, sc, &vpos);
            if (!m) continue;
            cscm_vh H;
            cscm_vhdr(ctx->win_buf[i], vpos, ctx->win_R[i].seg_end[s], m, &H);

            const CSCM_SCALAR *CSCM_RESTRICT ur = (const CSCM_SCALAR *)ctx->U_mat + ro * ctx->ldu + k0;
            CSCM_SCALAR w1 = (CSCM_SCALAR)ctx->win_w1[i];
            CSCM_VEC_LOOP
            for (int k = 0; k < kt; k++) u_w1[k] = ur[k] * w1;

            if (H.all_ones) {
                if (seg_all) {
                    for (uint32_t j = 0; j < m; j++) {
                        CSCM_SCALAR *CSCM_RESTRICT zr = Zs + (size_t)sc->ids[j] * (size_t)kt;
                        CSCM_VEC_LOOP
                        for (int k = 0; k < kt; k++) zr[k] += u_w1[k];
                    }
                } else {
                    for (uint32_t j = 0; j < m; j++) {
                        uint32_t idj = sc->ids[j];
                        if (V->col_of_stored[glo + idj] < 0) continue;
                        CSCM_SCALAR *CSCM_RESTRICT zr = Zs + (size_t)idj * (size_t)kt;
                        CSCM_VEC_LOOP
                        for (int k = 0; k < kt; k++) zr[k] += u_w1[k];
                    }
                }
                if (cscm_job_stop_often(sc)) return;
                continue;
            }

            uint32_t rk = 0u, ov_cur = 0u, next_ov_idx = ~0u, next_ov_val = 0u;
            if (H.n_ovf && H.ovf_mode == 0u) next_ov_idx = cscm_ovf_read(ctx->win_buf[i], &H, 0u, m, &next_ov_val);

            for (uint32_t o = 0; o < m; o += 64u) {
                unsigned e = (m - o < 64u) ? (m - o) : 64u;
                const uint32_t *id = sc->ids + o;
                uint64_t gt1 = cscm_vchunk_gt1(ctx->win_buf[i], &H, m, o, e, &rk, &ov_cur, &next_ov_idx, &next_ov_val, vv);
                if (gt1 == 0ULL) {
                    if (seg_all) {
                        for (unsigned j = 0; j < e; j++) {
                            CSCM_SCALAR *CSCM_RESTRICT zr = Zs + (size_t)id[j] * (size_t)kt;
                            CSCM_VEC_LOOP
                            for (int k = 0; k < kt; k++) zr[k] += u_w1[k];
                        }
                    } else {
                        for (unsigned j = 0; j < e; j++) {
                            uint32_t idj = id[j];
                            if (V->col_of_stored[glo + idj] < 0) continue;
                            CSCM_SCALAR *CSCM_RESTRICT zr = Zs + (size_t)idj * (size_t)kt;
                            CSCM_VEC_LOOP
                            for (int k = 0; k < kt; k++) zr[k] += u_w1[k];
                        }
                    }
                } else {
                    uint64_t eq = (~gt1) & cscm_lowmask(e);
                    if (seg_all) {
                        for (; eq; eq &= eq - 1ULL) {
                            CSCM_SCALAR *CSCM_RESTRICT zr = Zs + (size_t)id[(unsigned)ctz64(eq)] * (size_t)kt;
                            CSCM_VEC_LOOP
                            for (int k = 0; k < kt; k++) zr[k] += u_w1[k];
                        }
                    } else {
                        for (; eq; eq &= eq - 1ULL) {
                            uint32_t idu = id[(unsigned)ctz64(eq)];
                            if (V->col_of_stored[glo + idu] < 0) continue;
                            CSCM_SCALAR *CSCM_RESTRICT zr = Zs + (size_t)idu * (size_t)kt;
                            CSCM_VEC_LOOP
                            for (int k = 0; k < kt; k++) zr[k] += u_w1[k];
                        }
                    }
                    if (V->eval_mode != CSCM_EVAL_RAW && lut_ro != ro) {
                        cscm_lut_init(&lut, V, ro);
                        lut_ro = ro;
                    }
                    for (; gt1; gt1 &= gt1 - 1ULL) {
                        unsigned u = (unsigned)ctz64(gt1);
                        uint32_t idu = id[u];
                        if (!seg_all && V->col_of_stored[glo + idu] < 0) continue;
                        CSCM_SCALAR wv = (V->eval_mode == CSCM_EVAL_RAW)
                                             ? (CSCM_SCALAR)vv[u]
                                             : CSCM_SFX(cscm_spmm_lut_row)(&lut, V, vv[u]);
                        CSCM_SCALAR *CSCM_RESTRICT zr = Zs + (size_t)idu * (size_t)kt;
                        CSCM_VEC_LOOP
                        for (int k = 0; k < kt; k++) zr[k] += wv * ur[k];
                    }
                }
            }
            if (cscm_job_stop_often(sc)) return;
        }
        if (tk->needs_lock) mutex_lock(&ctx->seg_mu[s]);
        for (uint32_t id = 0; id < U; id++) {
            int32_t sid = (int32_t)(glo + id);
            int32_t co = V->col_of_stored ? V->col_of_stored[sid] : St->L.src_of_stored[sid];
            if (co < 0) continue;
            CSCM_SCALAR cm = V->c_post ? (CSCM_SCALAR)V->c_post_st[sid] : (CSCM_SCALAR)1.0;
            CSCM_SCALAR *CSCM_RESTRICT dst = (CSCM_SCALAR *)ctx->Z + (int64_t)co * ctx->ldz + k0;
            const CSCM_SCALAR *CSCM_RESTRICT src = Zs + (size_t)id * (size_t)kt;
            CSCM_VEC_LOOP
            for (int k = 0; k < kt; k++) dst[k] += src[k] * cm;
        }
        if (tk->needs_lock) mutex_unlock(&ctx->seg_mu[s]);
    } else {
        for (int64_t i = i0; i < i1; i++) {
            if (!((ctx->win_R[i].seg_mask >> s) & 1ULL)) continue;
            int64_t ro = ctx->w0 + i;
            size_t vpos = 0u;
            uint32_t m = cscm_seg_ro(ctx->win_buf[i], &ctx->win_R[i], s, U, sc->ids, sc, &vpos);
            if (!m) continue;
            cscm_vh H;
            cscm_vhdr(ctx->win_buf[i], vpos, ctx->win_R[i].seg_end[s], m, &H);

            const CSCM_SCALAR *CSCM_RESTRICT ur = (const CSCM_SCALAR *)ctx->U_mat + ro * ctx->ldu + k0;
            CSCM_SCALAR w1 = (CSCM_SCALAR)ctx->win_w1[i];
            CSCM_VEC_LOOP
            for (int k = 0; k < kt; k++) u_w1[k] = ur[k] * w1;

            if (H.all_ones) {
                for (uint32_t j = 0; j < m; j++) {
                    int32_t sid = (int32_t)(glo + sc->ids[j]);
                    int32_t co = V->col_of_stored ? V->col_of_stored[sid] : St->L.src_of_stored[sid];
                    if (co < 0) continue;
                    CSCM_SCALAR cm = V->c_post ? (CSCM_SCALAR)V->c_post_st[sid] : (CSCM_SCALAR)1.0;
                    CSCM_SCALAR *CSCM_RESTRICT dst = (CSCM_SCALAR *)ctx->Z + (int64_t)co * ctx->ldz + k0;
                    CSCM_VEC_LOOP
                    for (int k = 0; k < kt; k++) dst[k] += u_w1[k] * cm;
                }
                if (cscm_job_stop_often(sc)) return;
                continue;
            }

            uint32_t rk = 0u, ov_cur = 0u, next_ov_idx = ~0u, next_ov_val = 0u;
            if (H.n_ovf && H.ovf_mode == 0u) next_ov_idx = cscm_ovf_read(ctx->win_buf[i], &H, 0u, m, &next_ov_val);

            for (uint32_t o = 0; o < m; o += 64u) {
                unsigned e = (m - o < 64u) ? (m - o) : 64u;
                const uint32_t *id = sc->ids + o;
                uint64_t gt1 = cscm_vchunk_gt1(ctx->win_buf[i], &H, m, o, e, &rk, &ov_cur, &next_ov_idx, &next_ov_val, vv);
                if (gt1 == 0ULL) {
                    for (unsigned j = 0; j < e; j++) {
                        int32_t sid = (int32_t)(glo + id[j]);
                        int32_t co = V->col_of_stored ? V->col_of_stored[sid] : St->L.src_of_stored[sid];
                        if (co < 0) continue;
                        CSCM_SCALAR cm = V->c_post ? (CSCM_SCALAR)V->c_post_st[sid] : (CSCM_SCALAR)1.0;
                        CSCM_SCALAR *CSCM_RESTRICT dst = (CSCM_SCALAR *)ctx->Z + (int64_t)co * ctx->ldz + k0;
                        CSCM_VEC_LOOP
                        for (int k = 0; k < kt; k++) dst[k] += u_w1[k] * cm;
                    }
                } else {
                    uint64_t eq = (~gt1) & cscm_lowmask(e);
                    for (; eq; eq &= eq - 1ULL) {
                        int32_t sid = (int32_t)(glo + id[(unsigned)ctz64(eq)]);
                        int32_t co = V->col_of_stored ? V->col_of_stored[sid] : St->L.src_of_stored[sid];
                        if (co < 0) continue;
                        CSCM_SCALAR cm = V->c_post ? (CSCM_SCALAR)V->c_post_st[sid] : (CSCM_SCALAR)1.0;
                        CSCM_SCALAR *CSCM_RESTRICT dst = (CSCM_SCALAR *)ctx->Z + (int64_t)co * ctx->ldz + k0;
                        CSCM_VEC_LOOP
                        for (int k = 0; k < kt; k++) dst[k] += u_w1[k] * cm;
                    }
                    if (V->eval_mode != CSCM_EVAL_RAW && lut_ro != ro) {
                        cscm_lut_init(&lut, V, ro);
                        lut_ro = ro;
                    }
                    for (; gt1; gt1 &= gt1 - 1ULL) {
                        unsigned u = (unsigned)ctz64(gt1);
                        int32_t sid = (int32_t)(glo + id[u]);
                        int32_t co = V->col_of_stored ? V->col_of_stored[sid] : St->L.src_of_stored[sid];
                        if (co < 0) continue;
                        CSCM_SCALAR wv = (V->eval_mode == CSCM_EVAL_RAW)
                                             ? (CSCM_SCALAR)vv[u]
                                             : CSCM_SFX(cscm_spmm_lut_row)(&lut, V, vv[u]);
                        if (V->c_post) wv *= (CSCM_SCALAR)V->c_post_st[sid];
                        CSCM_SCALAR *CSCM_RESTRICT dst = (CSCM_SCALAR *)ctx->Z + (int64_t)co * ctx->ldz + k0;
                        CSCM_VEC_LOOP
                        for (int k = 0; k < kt; k++) dst[k] += wv * ur[k];
                    }
                }
            }
            if (cscm_job_stop_often(sc)) return;
        }
    }
}

#undef CSCM_SCALAR
#undef CSCM_SFX
