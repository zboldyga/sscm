/* ops_impl.h: Parallel compute, reduction, conversion, SpMM, Gram, and Wilcoxon kernels
   over `cscm_store` and 2-layer `cscm_view` (`pool.h` + `decode.h` + `val_eval.h`). */
#ifndef CSCM_OPS_IMPL_H
#define CSCM_OPS_IMPL_H

#include <float.h>
#include <math.h>
#include <stdlib.h>
#include <string.h>
#include "decode.h"
#include "val_eval.h"

/* ---------------------------------------------------------------- Typed element writers */

CSCM_INLINE void cscm_write_val(void *out, int out_kind, int64_t idx, double v) {
    switch (out_kind) {
    case CSCM_OK_F64:
        ((double *)out)[idx] = v;
        break;
    case CSCM_OK_F32:
        ((float *)out)[idx] = (float)v;
        break;
    case CSCM_OK_I64:
        ((int64_t *)out)[idx] = (int64_t)v;
        break;
    case CSCM_OK_U64:
        ((uint64_t *)out)[idx] = (uint64_t)(v >= 0.0 ? v : 0.0);
        break;
    case CSCM_OK_I32:
        ((int32_t *)out)[idx] = (int32_t)v;
        break;
    case CSCM_OK_U32:
        ((uint32_t *)out)[idx] = (uint32_t)(v >= 0.0 ? v : 0.0);
        break;
    case CSCM_OK_BOOL:
        ((uint8_t *)out)[idx] = (uint8_t)(v != 0.0);
        break;
    default:
        break;
    }
}

CSCM_INLINE void cscm_write_u32(void *out, int out_kind, int64_t idx, uint32_t u) {
    switch (out_kind) {
    case CSCM_OK_F64:
        ((double *)out)[idx] = (double)u;
        break;
    case CSCM_OK_F32:
        ((float *)out)[idx] = (float)u;
        break;
    case CSCM_OK_I64:
        ((int64_t *)out)[idx] = (int64_t)u;
        break;
    case CSCM_OK_U64:
        ((uint64_t *)out)[idx] = (uint64_t)u;
        break;
    case CSCM_OK_I32:
        ((int32_t *)out)[idx] = (int32_t)u;
        break;
    case CSCM_OK_U32:
        ((uint32_t *)out)[idx] = u;
        break;
    case CSCM_OK_BOOL:
        ((uint8_t *)out)[idx] = (uint8_t)(u != 0u);
        break;
    default:
        break;
    }
}

/* ---------------------------------------------------------------- 1. Raw QC & HVG scanner (`cscm_scan_raw`) */

typedef struct {
    const cscm_store *St;
    const uint8_t *col_mask_st; /* [G] in stored-col order, or NULL */
    uint64_t *out_row_mask_sum; /* [N] in logical row order, or NULL */
    int64_t block_rows;
    int use_slot;
    int n_slots;
    uint64_t *slot_gnnz;        /* [n_slots * G] */
    uint64_t *slot_gsum;        /* [n_slots * G] */
    double *slot_gsumsq;        /* [n_slots * G] */
    cscm_mutex merge_mu;
    uint64_t *out_gnnz_st;
    uint64_t *out_gsum_st;
    double *out_gsumsq_st;
} cscm_scan_raw_ctx;

static void cscm_scan_raw_item(void *vctx, int64_t blk, cscm_scratch *sc) {
    cscm_scan_raw_ctx *ctx = (cscm_scan_raw_ctx *)vctx;
    const cscm_store *St = ctx->St;
    const int32_t G = St->L.G;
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
        int64_t lr = St->row_of_stored ? St->row_of_stored[sr] : sr;
        uint64_t msum = 0ULL;
        cscm_rec R;
        const uint8_t *buf = cscm_rec_open(St, sr, &R);
        for (uint64_t mk = R.seg_mask; mk; mk &= mk - 1ULL) {
            int s = ctz64(mk);
            uint32_t glo = (uint32_t)St->L.seg_lo[s];
            uint32_t U = cscm_seg_u(St, s);
            uint32_t m = cscm_seg(buf, &R, s, U, sc->ids, sc->vals, sc, NULL);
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
        if (cscm_job_stop_often(sc)) return;
    }

    if (!ctx->use_slot && sc->extra) {
        mutex_lock(&ctx->merge_mu);
        if (gnnz) for (int32_t g = 0; g < G; g++) ctx->out_gnnz_st[g] += gnnz[g];
        if (gsum) for (int32_t g = 0; g < G; g++) ctx->out_gsum_st[g] += gsum[g];
        if (gsumsq) for (int32_t g = 0; g < G; g++) ctx->out_gsumsq_st[g] += gsumsq[g];
        mutex_unlock(&ctx->merge_mu);
    }
}

static int cscm_scan_raw(
    const cscm_store *St,
    const uint8_t *col_mask_src, /* [G] in source-col order, or NULL */
    int nthreads,
    uint64_t *out_gnnz_src,      /* [G] in source-col order, or NULL */
    uint64_t *out_gsum_src,      /* [G] in source-col order, or NULL */
    double *out_gsumsq_src,      /* [G] in source-col order, or NULL */
    uint64_t *out_row_mask_sum   /* [N] in logical row order, or NULL */
) {
    const int32_t G = St->L.G;
    const int64_t N = St->n_rows;
    if (out_gnnz_src && G > 0) memset(out_gnnz_src, 0, sizeof(uint64_t) * (size_t)G);
    if (out_gsum_src && G > 0) memset(out_gsum_src, 0, sizeof(uint64_t) * (size_t)G);
    if (out_gsumsq_src && G > 0) memset(out_gsumsq_src, 0, sizeof(double) * (size_t)G);
    if (out_row_mask_sum && N > 0) memset(out_row_mask_sum, 0, sizeof(uint64_t) * (size_t)N);
    if (N == 0 || G == 0 || St->total_nnz == 0ULL) return CSCM_OK;

    int nt = nthreads < 1 ? 1 : (nthreads > CSCM_MAXT ? CSCM_MAXT : nthreads);
    int n_slots = nt + 2;
    int n_arrs = (out_gnnz_src != NULL) + (out_gsum_src != NULL) + (out_gsumsq_src != NULL);

    uint8_t *mask_st = NULL;
    if (col_mask_src) {
        mask_st = (uint8_t *)malloc((size_t)G);
        if (!mask_st) return CSCM_ENOMEM;
        for (int32_t sid = 0; sid < G; sid++) mask_st[sid] = col_mask_src[St->L.src_of_stored[sid]];
    }

    uint64_t *gnnz_st = out_gnnz_src ? (uint64_t *)calloc((size_t)G, sizeof(uint64_t)) : NULL;
    uint64_t *gsum_st = out_gsum_src ? (uint64_t *)calloc((size_t)G, sizeof(uint64_t)) : NULL;
    double *gsumsq_st = out_gsumsq_src ? (double *)calloc((size_t)G, sizeof(double)) : NULL;
    if ((out_gnnz_src && !gnnz_st) || (out_gsum_src && !gsum_st) || (out_gsumsq_src && !gsumsq_st)) {
        free(mask_st); free(gnnz_st); free(gsum_st); free(gsumsq_st);
        return CSCM_ENOMEM;
    }

    int use_slot = (n_arrs > 0 && (size_t)n_slots * (size_t)G * (size_t)n_arrs * 8u <= ((size_t)48 << 20));
    cscm_scan_raw_ctx ctx;
    memset(&ctx, 0, sizeof(ctx));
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
            if (!ctx.slot_gnnz) { free(mask_st); free(gnnz_st); free(gsum_st); free(gsumsq_st); return CSCM_ENOMEM; }
        }
        if (out_gsum_src) {
            ctx.slot_gsum = (uint64_t *)calloc((size_t)n_slots * (size_t)G, sizeof(uint64_t));
            if (!ctx.slot_gsum) {
                free(ctx.slot_gnnz); free(mask_st); free(gnnz_st); free(gsum_st); free(gsumsq_st);
                return CSCM_ENOMEM;
            }
        }
        if (out_gsumsq_src) {
            ctx.slot_gsumsq = (double *)calloc((size_t)n_slots * (size_t)G, sizeof(double));
            if (!ctx.slot_gsumsq) {
                free(ctx.slot_gnnz); free(ctx.slot_gsum); free(mask_st);
                free(gnnz_st); free(gsum_st); free(gsumsq_st);
                return CSCM_ENOMEM;
            }
        }
    } else if (n_arrs > 0) {
        size_t bg64 = (((size_t)G * sizeof(uint64_t)) + 63u) & ~(size_t)63u;
        extra_bytes = (size_t)n_arrs * bg64;
    }

    int64_t block_rows = St->L.RG;
    if (use_slot && N / block_rows < (int64_t)nt * 2) {
        block_rows = N / ((int64_t)nt * 4);
        if (block_rows < 64) block_rows = 64;
    }
    ctx.block_rows = block_rows;
    int64_t n_blocks = (N + block_rows - 1) / block_rows;

    cscm_scratch_spec spec = {cscm_seg_buf_len(St), extra_bytes};
    int rc = cscm_parallel_for(n_blocks, nt, cscm_scan_raw_item, &ctx, &spec);
    if (rc == 0) {
        if (use_slot) {
            for (int s = 0; s < n_slots; s++) {
                size_t base = (size_t)s * (size_t)G;
                if (ctx.slot_gnnz) for (int32_t g = 0; g < G; g++) gnnz_st[g] += ctx.slot_gnnz[base + g];
                if (ctx.slot_gsum) for (int32_t g = 0; g < G; g++) gsum_st[g] += ctx.slot_gsum[base + g];
                if (ctx.slot_gsumsq) for (int32_t g = 0; g < G; g++) gsumsq_st[g] += ctx.slot_gsumsq[base + g];
            }
        }
        for (int32_t sid = 0; sid < G; sid++) {
            int32_t src = St->L.src_of_stored[sid];
            if (out_gnnz_src) out_gnnz_src[src] = gnnz_st[sid];
            if (out_gsum_src) out_gsum_src[src] = gsum_st[sid];
            if (out_gsumsq_src) out_gsumsq_src[src] = gsumsq_st[sid];
        }
    }

    free(ctx.slot_gnnz);
    free(ctx.slot_gsum);
    free(ctx.slot_gsumsq);
    free(mask_st);
    free(gnnz_st);
    free(gsum_st);
    free(gsumsq_st);
    return rc;
}

/* ---------------------------------------------------------------- 2. General & Exact Reductions (`cscm_reduce`, `cscm_reduce_int`) */

typedef struct {
    const cscm_store *St;
    const cscm_view *V;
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
    cscm_mutex col_mu;
    double *col_sum;
    double *col_sumsq;
    int64_t *col_nnz;
    int64_t *col_cnt;
    double *col_min;
    double *col_max;
} cscm_reduce_ctx;

static inline void cscm_accum_col_entry(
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

static void cscm_reduce_item(void *vctx, int64_t blk, cscm_scratch *sc) {
    cscm_reduce_ctx *ctx = (cscm_reduce_ctx *)vctx;
    const cscm_store *St = ctx->St;
    const cscm_view *V = ctx->V;
    const int64_t G_out = V->n_out_cols;
    const int64_t r0 = blk * ctx->block_rows;
    const int64_t r1 = (r0 + ctx->block_rows < V->n_out_rows) ? (r0 + ctx->block_rows) : V->n_out_rows;

    double *csum = NULL, *csumsq = NULL, *cmin = NULL, *cmax = NULL;
    int64_t *cnnz = NULL, *ccnt = NULL;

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
                             !V->c_post && V->eval_mode != CSCM_EVAL_INLINE &&
                             (csum != NULL || csumsq != NULL || cnnz != NULL));

    if (fast_col_mv) {
        /* 64-row segment-tiled + `all_ones` / `gt1` algebraic factoring in L1/L2 cache */
        cscm_rec Rs[64];
        const uint8_t *bufs[64];
        cscm_row_lut luts[64];
        if (V->eval_mode != CSCM_EVAL_RAW) memset(luts, 0, sizeof(luts));
        double w1_arr[64];
        uint32_t vv[64];

        for (int64_t cb0 = r0; cb0 < r1; cb0 += 64) {
            int nb = (int)((r1 - cb0 < 64) ? (r1 - cb0) : 64);
            uint64_t any_mask = 0ULL;
            for (int bi = 0; bi < nb; bi++) {
                int64_t ro = cb0 + bi;
                int64_t sr = cscm_view_stored_row(St, V, ro);
                bufs[bi] = cscm_rec_open_mask(St, sr, V->want_mask, &Rs[bi]);
                any_mask |= (Rs[bi].seg_mask & V->want_mask);
                if (V->eval_mode == CSCM_EVAL_RAW) {
                    w1_arr[bi] = 1.0;
                } else {
                    cscm_lut_init(&luts[bi], V, ro);
                    w1_arr[bi] = cscm_lut_eval_row(&luts[bi], V, 1u);
                }
            }
            if (!any_mask) continue;

            for (uint64_t smk = any_mask; smk; smk &= smk - 1ULL) {
                int s = ctz64(smk);
                uint32_t glo = (uint32_t)St->L.seg_lo[s];
                uint32_t U = cscm_seg_u(St, s);
                for (int bi = 0; bi < nb; bi++) {
                    if (!((Rs[bi].seg_mask >> s) & 1ULL)) continue;
                    size_t vpos = 0u;
                    uint32_t m = cscm_seg(bufs[bi], &Rs[bi], s, U, sc->ids, NULL, sc, &vpos);
                    if (!m) continue;
                    cscm_vh H;
                    cscm_vhdr(bufs[bi], vpos, Rs[bi].seg_end[s], m, &H);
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
                    if (H.n_ovf && H.ovf_mode == 0u) next_ov_idx = cscm_ovf_read(bufs[bi], &H, 0u, m, &next_ov_val);

                    for (uint32_t o = 0; o < m; o += 64u) {
                        unsigned e = (m - o < 64u) ? (m - o) : 64u;
                        const uint32_t *id = sc->ids + o;
                        uint64_t gt1 = cscm_vchunk_gt1(bufs[bi], &H, m, o, e, &rk, &ov_cur, &next_ov_idx, &next_ov_val, vv);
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
                            uint64_t eq = (~gt1) & cscm_lowmask(e);
                            if (csum && csumsq && !cnnz) {
                                for (; eq; eq &= eq - 1ULL) {
                                    uint32_t sid = glo + id[(unsigned)ctz64(eq)];
                                    csum[sid] += w1;
                                    csumsq[sid] += w1_sq;
                                }
                                for (; gt1; gt1 &= gt1 - 1ULL) {
                                    unsigned u = (unsigned)ctz64(gt1);
                                    uint32_t sid = glo + id[u];
                                    double wv = (V->eval_mode == CSCM_EVAL_RAW)
                                                    ? (double)vv[u]
                                                    : cscm_lut_eval_row(&luts[bi], V, vv[u]);
                                    csum[sid] += wv;
                                    csumsq[sid] += wv * wv;
                                }
                            } else {
                                for (; eq; eq &= eq - 1ULL) {
                                    uint32_t sid = glo + id[(unsigned)ctz64(eq)];
                                    if (csum) csum[sid] += w1;
                                    if (csumsq) csumsq[sid] += w1_sq;
                                    if (cnnz && nz1) cnnz[sid]++;
                                }
                                for (; gt1; gt1 &= gt1 - 1ULL) {
                                    unsigned u = (unsigned)ctz64(gt1);
                                    uint32_t sid = glo + id[u];
                                    double wv = (V->eval_mode == CSCM_EVAL_RAW)
                                                    ? (double)vv[u]
                                                    : cscm_lut_eval_row(&luts[bi], V, vv[u]);
                                    if (csum) csum[sid] += wv;
                                    if (csumsq) csumsq[sid] += wv * wv;
                                    if (cnnz && (!ctx->nz_only || wv != 0.0)) cnnz[sid]++;
                                }
                            }
                        }
                    }
                }
            }
            if (cscm_job_stop_often(sc)) return;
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

    cscm_row_lut lut = {0};
    for (int64_t ro = r0; ro < r1; ro++) {
        int64_t sr = cscm_view_stored_row(St, V, ro);
        if (V->eval_mode == CSCM_EVAL_LUT16) cscm_lut_init(&lut, V, ro);

        double rsum = 0.0, rsumsq = 0.0;
        int64_t rnnz = 0, rcnt = 0;
        double rmin = INFINITY, rmax = -INFINITY;

        cscm_rec R;
        const uint8_t *buf = cscm_rec_open_mask(St, sr, V->want_mask, &R);
        uint64_t mk = R.seg_mask & V->want_mask;
        for (; mk; mk &= mk - 1ULL) {
            int s = ctz64(mk);
            uint32_t glo = (uint32_t)St->L.seg_lo[s];
            uint32_t U = cscm_seg_u(St, s);
            uint32_t m = cscm_seg(buf, &R, s, U, sc->ids, sc->vals, sc, NULL);

            if (!V->col_of_stored) {
                /* Accumulate in monotonic stored order `sid`; unpermuted once after parallel pass! */
                if (!want_row && ctx->want_col) {
                    for (uint32_t j = 0; j < m; j++) {
                        int32_t sid = (int32_t)(glo + sc->ids[j]);
                        double v = cscm_eval_entry(V, &lut, ro, 0, sid, sc->vals[j]);
                        cscm_accum_col_entry(v, sid, ctx->nz_only, csum, csumsq, cnnz, ccnt, cmin, cmax);
                    }
                } else {
                    for (uint32_t j = 0; j < m; j++) {
                        int32_t sid = (int32_t)(glo + sc->ids[j]);
                        double v = cscm_eval_entry(V, &lut, ro, 0, sid, sc->vals[j]);
                        rsum += v;
                        if (ctx->row_sumsq) rsumsq += v * v;
                        if (!ctx->nz_only || v != 0.0) rnnz++;
                        rcnt++;
                        if (ctx->row_min && v < rmin) rmin = v;
                        if (ctx->row_max && v > rmax) rmax = v;
                        if (ctx->want_col) cscm_accum_col_entry(v, sid, ctx->nz_only, csum, csumsq, cnnz, ccnt, cmin, cmax);
                    }
                }
            } else if (!V->has_dup_cols) {
                for (uint32_t j = 0; j < m; j++) {
                    int32_t sid = (int32_t)(glo + sc->ids[j]);
                    int32_t co = V->col_of_stored[sid];
                    if (co < 0) continue;
                    double v = cscm_eval_entry(V, &lut, ro, co, sid, sc->vals[j]);
                    rsum += v;
                    if (ctx->row_sumsq) rsumsq += v * v;
                    if (!ctx->nz_only || v != 0.0) rnnz++;
                    rcnt++;
                    if (ctx->row_min && v < rmin) rmin = v;
                    if (ctx->row_max && v > rmax) rmax = v;
                    if (ctx->want_col) cscm_accum_col_entry(v, co, ctx->nz_only, csum, csumsq, cnnz, ccnt, cmin, cmax);
                }
            } else {
                for (uint32_t j = 0; j < m; j++) {
                    int32_t sid = (int32_t)(glo + sc->ids[j]);
                    int64_t d0 = V->col_dup_ptr[sid], d1 = V->col_dup_ptr[sid + 1];
                    uint32_t raw_x = sc->vals[j];
                    for (int64_t d = d0; d < d1; d++) {
                        int32_t co = V->col_dup_out[d];
                        double v = cscm_eval_entry(V, &lut, ro, co, sid, raw_x);
                        rsum += v;
                        if (ctx->row_sumsq) rsumsq += v * v;
                        if (!ctx->nz_only || v != 0.0) rnnz++;
                        rcnt++;
                        if (ctx->row_min && v < rmin) rmin = v;
                        if (ctx->row_max && v > rmax) rmax = v;
                        if (ctx->want_col) cscm_accum_col_entry(v, co, ctx->nz_only, csum, csumsq, cnnz, ccnt, cmin, cmax);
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
        if (cscm_job_stop_often(sc)) return;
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

static int cscm_reduce(
    const cscm_store *St, const cscm_view *V, int nz_only, int nthreads,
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

    if (N_out == 0) return CSCM_OK;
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
        return CSCM_OK;
    }

    int want_col = (col_sum || col_sumsq || col_nnz || col_min || col_max);
    int need_ccnt = (col_min || col_max);
    int n_col_arrs = (col_sum != NULL) + (col_sumsq != NULL) + (col_nnz != NULL) + need_ccnt +
                     (col_min != NULL) + (col_max != NULL);

    int nt = nthreads < 1 ? 1 : (nthreads > CSCM_MAXT ? CSCM_MAXT : nthreads);
    int64_t block_rows = 1024;
    if (N_out / block_rows < (int64_t)nt * 2) {
        block_rows = N_out / ((int64_t)nt * 4);
        if (block_rows < 64) block_rows = 64;
    }
    int64_t n_blocks = (N_out + block_rows - 1) / block_rows;
    if ((int64_t)nt > n_blocks) nt = (int)(n_blocks > 0 ? n_blocks : 1);
    int n_slots = nt + 2;

    cscm_reduce_ctx ctx;
    memset(&ctx, 0, sizeof(ctx));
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
        if (!ctx.col_cnt) return CSCM_ENOMEM;
    }

    void *unperm = NULL;
    size_t extra_bytes = 0u;
    if (want_col) {
        ctx.use_slot_col = ((size_t)n_slots * (size_t)G_out * (size_t)n_col_arrs * 8u <= ((size_t)48 << 20));
        if (ctx.use_slot_col) {
            size_t tot = (size_t)n_slots * (size_t)G_out;
            if (col_sum && !(ctx.slot_csum = (double *)calloc(tot, sizeof(double)))) goto oom;
            if (col_sumsq && !(ctx.slot_csumsq = (double *)calloc(tot, sizeof(double)))) goto oom;
            if (col_nnz && !(ctx.slot_cnnz = (int64_t *)calloc(tot, sizeof(int64_t)))) goto oom;
            if (need_ccnt && !(ctx.slot_ccnt = (int64_t *)calloc(tot, sizeof(int64_t)))) goto oom;
            if (col_min) {
                if (!(ctx.slot_cmin = (double *)malloc(tot * sizeof(double)))) goto oom;
                for (size_t i = 0; i < tot; i++) ctx.slot_cmin[i] = INFINITY;
            }
            if (col_max) {
                if (!(ctx.slot_cmax = (double *)malloc(tot * sizeof(double)))) goto oom;
                for (size_t i = 0; i < tot; i++) ctx.slot_cmax[i] = -INFINITY;
            }
        } else {
            size_t b8 = (((size_t)G_out * 8u) + 63u) & ~(size_t)63u;
            extra_bytes = (size_t)n_col_arrs * b8;
            if (!V->col_of_stored && !(unperm = malloc((size_t)G_out * 8u))) goto oom;
        }
    }

    cscm_scratch_spec spec = {cscm_seg_buf_len(St), extra_bytes};
    int rc = cscm_parallel_for(n_blocks, nt, cscm_reduce_item, &ctx, &spec);
    if (rc == 0 && want_col) {
        const int32_t *s2o = V->col_of_stored ? NULL : St->L.src_of_stored;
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
            if (need_ccnt) {
                for (int64_t c = 0; c < G_out; c++) {
                    if (ctx.slot_ccnt[c] < N_out) {
                        if (col_min && 0.0 < ctx.slot_cmin[c]) ctx.slot_cmin[c] = 0.0;
                        if (col_max && 0.0 > ctx.slot_cmax[c]) ctx.slot_cmax[c] = 0.0;
                    }
                }
            }
            if (!s2o) {
                if (col_sum) memcpy(col_sum, ctx.slot_csum, (size_t)G_out * sizeof(double));
                if (col_sumsq) memcpy(col_sumsq, ctx.slot_csumsq, (size_t)G_out * sizeof(double));
                if (col_nnz) memcpy(col_nnz, ctx.slot_cnnz, (size_t)G_out * sizeof(int64_t));
                if (col_min) memcpy(col_min, ctx.slot_cmin, (size_t)G_out * sizeof(double));
                if (col_max) memcpy(col_max, ctx.slot_cmax, (size_t)G_out * sizeof(double));
            } else {
                if (col_sum) for (int64_t c = 0; c < G_out; c++) col_sum[s2o[c]] = ctx.slot_csum[c];
                if (col_sumsq) for (int64_t c = 0; c < G_out; c++) col_sumsq[s2o[c]] = ctx.slot_csumsq[c];
                if (col_nnz) for (int64_t c = 0; c < G_out; c++) col_nnz[s2o[c]] = ctx.slot_cnnz[c];
                if (col_min) for (int64_t c = 0; c < G_out; c++) col_min[s2o[c]] = ctx.slot_cmin[c];
                if (col_max) for (int64_t c = 0; c < G_out; c++) col_max[s2o[c]] = ctx.slot_cmax[c];
            }
        } else {
            if (need_ccnt) {
                for (int64_t c = 0; c < G_out; c++) {
                    if (ctx.col_cnt[c] < N_out) {
                        if (col_min && 0.0 < col_min[c]) col_min[c] = 0.0;
                        if (col_max && 0.0 > col_max[c]) col_max[c] = 0.0;
                    }
                }
            }
            if (s2o) {
                if (col_sum) {
                    memcpy(unperm, col_sum, (size_t)G_out * sizeof(double));
                    const double *u = (const double *)unperm;
                    for (int64_t c = 0; c < G_out; c++) col_sum[s2o[c]] = u[c];
                }
                if (col_sumsq) {
                    memcpy(unperm, col_sumsq, (size_t)G_out * sizeof(double));
                    const double *u = (const double *)unperm;
                    for (int64_t c = 0; c < G_out; c++) col_sumsq[s2o[c]] = u[c];
                }
                if (col_nnz) {
                    memcpy(unperm, col_nnz, (size_t)G_out * sizeof(int64_t));
                    const int64_t *u = (const int64_t *)unperm;
                    for (int64_t c = 0; c < G_out; c++) col_nnz[s2o[c]] = u[c];
                }
                if (col_min) {
                    memcpy(unperm, col_min, (size_t)G_out * sizeof(double));
                    const double *u = (const double *)unperm;
                    for (int64_t c = 0; c < G_out; c++) col_min[s2o[c]] = u[c];
                }
                if (col_max) {
                    memcpy(unperm, col_max, (size_t)G_out * sizeof(double));
                    const double *u = (const double *)unperm;
                    for (int64_t c = 0; c < G_out; c++) col_max[s2o[c]] = u[c];
                }
            }
        }
    }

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
    free(unperm);
    free(ctx.slot_csum);
    free(ctx.slot_csumsq);
    free(ctx.slot_cnnz);
    free(ctx.slot_ccnt);
    free(ctx.slot_cmin);
    free(ctx.slot_cmax);
    free(ctx.col_cnt);
    return CSCM_ENOMEM;
}

/* Exact `uint64` raw count reducer (`V->eval_mode == CSCM_EVAL_RAW`) so counts > 2^53 never lose 1-ULP precision. */
typedef struct {
    const cscm_store *St;
    const cscm_view *V;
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
    cscm_mutex col_mu;
    uint64_t *col_sum;
    int64_t *col_nnz;
    uint32_t *col_min;
    uint32_t *col_max;
} cscm_reduce_u64_ctx;

static void cscm_reduce_u64_item(void *vctx, int64_t blk, cscm_scratch *sc) {
    cscm_reduce_u64_ctx *ctx = (cscm_reduce_u64_ctx *)vctx;
    const cscm_store *St = ctx->St;
    const cscm_view *V = ctx->V;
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
        int64_t sr = cscm_view_stored_row(St, V, ro);
        /* Fast metadata shortcut when no column subsetting & no column stats needed */
        if (!V->col_of_stored && !ctx->want_col && !ctx->row_min && !ctx->row_max) {
            if (ctx->row_sum) ctx->row_sum[ro] = St->cell_total[sr];
            if (ctx->row_nnz) ctx->row_nnz[ro] = (int64_t)St->cell_nnz[sr];
            continue;
        }
        uint64_t rsum = 0ULL;
        int64_t rnnz = 0;
        uint32_t rmin = ~0u, rmax = 0u;

        cscm_rec R;
        const uint8_t *buf = cscm_rec_open_mask(St, sr, V->want_mask, &R);
        uint64_t mk = R.seg_mask & V->want_mask;
        for (; mk; mk &= mk - 1ULL) {
            int s = ctz64(mk);
            uint32_t glo = (uint32_t)St->L.seg_lo[s];
            uint32_t U = cscm_seg_u(St, s);
            uint32_t m = cscm_seg(buf, &R, s, U, sc->ids, sc->vals, sc, NULL);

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
        if (cscm_job_stop_often(sc)) return;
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

static int cscm_reduce_u64(
    const cscm_store *St, const cscm_view *V, int nthreads,
    uint64_t *row_sum, int64_t *row_nnz, uint32_t *row_min, uint32_t *row_max,
    uint64_t *col_sum, int64_t *col_nnz, uint32_t *col_min, uint32_t *col_max
) {
    const int64_t N_out = V->n_out_rows;
    const int64_t G_out = V->n_out_cols;
    if (col_sum && G_out > 0) memset(col_sum, 0, sizeof(uint64_t) * (size_t)G_out);
    if (col_nnz && G_out > 0) memset(col_nnz, 0, sizeof(int64_t) * (size_t)G_out);
    if (col_min && G_out > 0) memset(col_min, 0xFF, sizeof(uint32_t) * (size_t)G_out);
    if (col_max && G_out > 0) memset(col_max, 0, sizeof(uint32_t) * (size_t)G_out);
    if (N_out == 0) return CSCM_OK;
    if (G_out == 0 || St->total_nnz == 0ULL || V->want_mask == 0ULL) {
        if (row_sum) memset(row_sum, 0, sizeof(uint64_t) * (size_t)N_out);
        if (row_nnz) memset(row_nnz, 0, sizeof(int64_t) * (size_t)N_out);
        if (row_min) memset(row_min, 0, sizeof(uint32_t) * (size_t)N_out);
        if (row_max) memset(row_max, 0, sizeof(uint32_t) * (size_t)N_out);
        if (col_min && G_out > 0) memset(col_min, 0, sizeof(uint32_t) * (size_t)G_out);
        return CSCM_OK;
    }

    int need_cnnz = (col_nnz != NULL || col_min != NULL);
    int64_t *tmp_cnnz = (!col_nnz && col_min) ? (int64_t *)calloc((size_t)G_out, sizeof(int64_t)) : col_nnz;
    if (!col_nnz && col_min && !tmp_cnnz) return CSCM_ENOMEM;

    int want_col = (col_sum || need_cnnz || col_max);
    int nt = nthreads < 1 ? 1 : (nthreads > CSCM_MAXT ? CSCM_MAXT : nthreads);
    int64_t block_rows = 1024;
    if (N_out / block_rows < (int64_t)nt * 2) {
        block_rows = N_out / ((int64_t)nt * 4);
        if (block_rows < 64) block_rows = 64;
    }
    int64_t n_blocks = (N_out + block_rows - 1) / block_rows;
    if ((int64_t)nt > n_blocks) nt = (int)(n_blocks > 0 ? n_blocks : 1);
    int n_slots = nt + 2;

    cscm_reduce_u64_ctx ctx;
    memset(&ctx, 0, sizeof(ctx));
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
        ctx.use_slot_col = ((size_t)n_slots * (size_t)G_out * 24u <= ((size_t)48 << 20));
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

    cscm_scratch_spec spec = {cscm_seg_buf_len(St), extra_bytes};
    int rc = cscm_parallel_for(n_blocks, nt, cscm_reduce_u64_item, &ctx, &spec);
    if (rc == 0 && want_col) {
        const int32_t *s2o = V->col_of_stored ? NULL : St->L.src_of_stored;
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
            if (!s2o) {
                if (col_sum) memcpy(col_sum, ctx.slot_csum, (size_t)G_out * sizeof(uint64_t));
                if (col_nnz) memcpy(col_nnz, ctx.slot_cnnz, (size_t)G_out * sizeof(int64_t));
                if (col_min) memcpy(col_min, ctx.slot_cmin, (size_t)G_out * sizeof(uint32_t));
                if (col_max) memcpy(col_max, ctx.slot_cmax, (size_t)G_out * sizeof(uint32_t));
            } else {
                if (col_sum) for (int64_t c = 0; c < G_out; c++) col_sum[s2o[c]] = ctx.slot_csum[c];
                if (col_nnz) for (int64_t c = 0; c < G_out; c++) col_nnz[s2o[c]] = ctx.slot_cnnz[c];
                if (col_min) for (int64_t c = 0; c < G_out; c++) col_min[s2o[c]] = ctx.slot_cmin[c];
                if (col_max) for (int64_t c = 0; c < G_out; c++) col_max[s2o[c]] = ctx.slot_cmax[c];
            }
        } else {
            if (col_min) {
                for (int64_t c = 0; c < G_out; c++) if (tmp_cnnz[c] < N_out) col_min[c] = 0u;
            }
            if (s2o) {
                if (col_sum) {
                    memcpy(unperm, col_sum, (size_t)G_out * sizeof(uint64_t));
                    const uint64_t *u = (const uint64_t *)unperm;
                    for (int64_t c = 0; c < G_out; c++) col_sum[s2o[c]] = u[c];
                }
                if (col_nnz) {
                    memcpy(unperm, col_nnz, (size_t)G_out * sizeof(int64_t));
                    const int64_t *u = (const int64_t *)unperm;
                    for (int64_t c = 0; c < G_out; c++) col_nnz[s2o[c]] = u[c];
                }
                if (col_min) {
                    memcpy(unperm, col_min, (size_t)G_out * sizeof(uint32_t));
                    const uint32_t *u = (const uint32_t *)unperm;
                    for (int64_t c = 0; c < G_out; c++) col_min[s2o[c]] = u[c];
                }
                if (col_max) {
                    memcpy(unperm, col_max, (size_t)G_out * sizeof(uint32_t));
                    const uint32_t *u = (const uint32_t *)unperm;
                    for (int64_t c = 0; c < G_out; c++) col_max[s2o[c]] = u[c];
                }
            }
        }
    }
    free(unperm);
    free(ctx.slot_csum);
    free(ctx.slot_cnnz);
    free(ctx.slot_cmin);
    free(ctx.slot_cmax);
    if (tmp_cnnz != col_nnz) free(tmp_cnnz);
    return rc;

oom:
    free(unperm);
    free(ctx.slot_csum);
    free(ctx.slot_cnnz);
    free(ctx.slot_cmin);
    free(ctx.slot_cmax);
    if (tmp_cnnz != col_nnz) free(tmp_cnnz);
    return CSCM_ENOMEM;
}

/* ---------------------------------------------------------------- 3. Row Top-N Sums (`cscm_row_topn`) */

static int cscm_cmp_u32_desc(const void *a, const void *b) {
    uint32_t x = *(const uint32_t *)a, y = *(const uint32_t *)b;
    return (x < y) - (x > y);
}

static int cscm_cmp_f64_desc(const void *a, const void *b) {
    double x = *(const double *)a, y = *(const double *)b;
    return (x < y) - (x > y);
}

typedef struct {
    const cscm_store *St;
    const cscm_view *V;
    const int32_t *ns;
    int32_t nn;
    int64_t block_rows;
    double *out; /* [n_out_rows * nn] */
    atomic_i32 err;
} cscm_topn_ctx;

static void cscm_topn_item(void *vctx, int64_t blk, cscm_scratch *sc) {
    cscm_topn_ctx *ctx = (cscm_topn_ctx *)vctx;
    if (atomic_get32(&ctx->err)) return;
    const cscm_store *St = ctx->St;
    const cscm_view *V = ctx->V;
    const int64_t G_out = V->n_out_cols;
    const int32_t nn = ctx->nn;
    const int64_t r0 = blk * ctx->block_rows;
    const int64_t r1 = (r0 + ctx->block_rows < V->n_out_rows) ? (r0 + ctx->block_rows) : V->n_out_rows;

    uint32_t *big_u32 = NULL;
    size_t big_cap = 0u;
    double *row_vals = NULL;
    size_t rval_cap = 0u;
    cscm_row_lut lut = {0};

    for (int64_t ro = r0; ro < r1; ro++) {
        int64_t sr = cscm_view_stored_row(St, V, ro);
        cscm_rec R;
        const uint8_t *buf = cscm_rec_open_mask(St, sr, V->want_mask, &R);
        uint64_t mk = R.seg_mask & V->want_mask;
        double *out_row = ctx->out + ro * (int64_t)nn;

        if (mk == 0ULL) {
            for (int32_t q = 0; q < nn; q++) out_row[q] = 0.0;
            continue;
        }

        if (V->eval_mode == CSCM_EVAL_RAW) {
            /* Ultra-fast L1 64-bin count histogram + overflow tail */
            uint32_t hist[64] = {0};
            size_t n_big = 0u;
            for (; mk; mk &= mk - 1ULL) {
                int s = ctz64(mk);
                uint32_t glo = (uint32_t)St->L.seg_lo[s];
                uint32_t U = cscm_seg_u(St, s);
                uint32_t m = cscm_seg(buf, &R, s, U, sc->ids, sc->vals, sc, NULL);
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
                        if (n_big + (size_t)mult > big_cap) {
                            size_t nc = (n_big + (size_t)mult) * 2u + 64u;
                            uint32_t *nb = (uint32_t *)realloc(big_u32, sizeof(uint32_t) * nc);
                            if (!nb) { atomic_claim32(&ctx->err, CSCM_ENOMEM); goto done; }
                            big_u32 = nb;
                            big_cap = nc;
                        }
                        for (int64_t d = 0; d < mult; d++) big_u32[n_big++] = v;
                    }
                }
            }
            if (n_big > 1u) qsort(big_u32, n_big, sizeof(uint32_t), cscm_cmp_u32_desc);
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
            if (V->eval_mode == CSCM_EVAL_LUT16) cscm_lut_init(&lut, V, ro);
            size_t cnt = 0u;
            for (; mk; mk &= mk - 1ULL) {
                int s = ctz64(mk);
                uint32_t glo = (uint32_t)St->L.seg_lo[s];
                uint32_t U = cscm_seg_u(St, s);
                uint32_t m = cscm_seg(buf, &R, s, U, sc->ids, sc->vals, sc, NULL);
                for (uint32_t j = 0; j < m; j++) {
                    int32_t sid = (int32_t)(glo + sc->ids[j]);
                    if (!V->col_of_stored) {
                        int32_t co = St->L.src_of_stored[sid];
                        if (cnt >= rval_cap) {
                            size_t nc = rval_cap * 2u + 256u;
                            double *nb = (double *)realloc(row_vals, sizeof(double) * nc);
                            if (!nb) { atomic_claim32(&ctx->err, CSCM_ENOMEM); goto done; }
                            row_vals = nb; rval_cap = nc;
                        }
                        row_vals[cnt++] = cscm_eval_entry(V, &lut, ro, co, sid, sc->vals[j]);
                    } else if (!V->has_dup_cols) {
                        int32_t co = V->col_of_stored[sid];
                        if (co < 0) continue;
                        if (cnt >= rval_cap) {
                            size_t nc = rval_cap * 2u + 256u;
                            double *nb = (double *)realloc(row_vals, sizeof(double) * nc);
                            if (!nb) { atomic_claim32(&ctx->err, CSCM_ENOMEM); goto done; }
                            row_vals = nb; rval_cap = nc;
                        }
                        row_vals[cnt++] = cscm_eval_entry(V, &lut, ro, co, sid, sc->vals[j]);
                    } else {
                        int64_t d0 = V->col_dup_ptr[sid], d1 = V->col_dup_ptr[sid + 1];
                        if (cnt + (size_t)(d1 - d0) > rval_cap) {
                            size_t nc = (cnt + (size_t)(d1 - d0)) * 2u + 256u;
                            double *nb = (double *)realloc(row_vals, sizeof(double) * nc);
                            if (!nb) { atomic_claim32(&ctx->err, CSCM_ENOMEM); goto done; }
                            row_vals = nb; rval_cap = nc;
                        }
                        for (int64_t d = d0; d < d1; d++) {
                            int32_t co = V->col_dup_out[d];
                            row_vals[cnt++] = cscm_eval_entry(V, &lut, ro, co, sid, sc->vals[j]);
                        }
                    }
                }
            }
            if (cnt > 1u) qsort(row_vals, cnt, sizeof(double), cscm_cmp_f64_desc);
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
                /* Next largest values are stored zeros + `n_implicit_zeros` implicit zeros */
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
        if (cscm_job_stop_often(sc)) break;
    }

done:
    free(big_u32);
    free(row_vals);
}

static int cscm_row_topn(
    const cscm_store *St, const cscm_view *V,
    const int32_t *ns, int32_t nn, int nthreads,
    double *out
) {
    if (nn <= 0 || V->n_out_rows <= 0) return CSCM_OK;
    if (V->n_out_cols == 0 || St->total_nnz == 0ULL || V->want_mask == 0ULL) {
        memset(out, 0, sizeof(double) * (size_t)V->n_out_rows * (size_t)nn);
        return CSCM_OK;
    }
    int nt = nthreads < 1 ? 1 : (nthreads > CSCM_MAXT ? CSCM_MAXT : nthreads);
    int64_t block_rows = 512;
    if (V->n_out_rows / block_rows < (int64_t)nt * 2) {
        block_rows = V->n_out_rows / ((int64_t)nt * 4);
        if (block_rows < 32) block_rows = 32;
    }
    int64_t n_blocks = (V->n_out_rows + block_rows - 1) / block_rows;
    cscm_topn_ctx ctx = {St, V, ns, nn, block_rows, out, 0};
    cscm_scratch_spec spec = {cscm_seg_buf_len(St), 0u};
    int rc = cscm_parallel_for(n_blocks, nt, cscm_topn_item, &ctx, &spec);
    int err = atomic_get32(&ctx.err);
    return (rc == 0 && err != 0) ? err : rc;
}

/* ---------------------------------------------------------------- 4. Grouped Aggregations (`cscm_group_reduce`) */

typedef struct {
    const cscm_store *St;
    const cscm_view *V;
    const int32_t *codes;      /* [n_out_rows] */
    int32_t n_groups;
    const double *clip_hi;     /* NULL, [n_out_cols], or [n_groups * n_out_cols] */
    int clip_per_group;
    int nz_only;
    /* Group-bucketed mode (`by_group == 1`, zero thread-local memory!) */
    int by_group;
    const int64_t *grp_offsets;/* [n_groups + 1] */
    const int64_t *grp_rows;   /* [n_valid_rows] */
    /* Row-block mode (`by_group == 0`) */
    int64_t block_rows;
    int use_slot;
    int n_slots;
    int64_t *slot_nnz;         /* [n_slots * n_groups * n_out_cols] */
    double *slot_sum;
    double *slot_sumsq;
    cscm_mutex merge_mu;
    int64_t *out_nnz;          /* [n_groups * n_out_cols] or NULL */
    double *out_sum;           /* [n_groups * n_out_cols] or NULL */
    double *out_sumsq;         /* [n_groups * n_out_cols] or NULL */
} cscm_group_reduce_ctx;

static inline void cscm_group_accum_one(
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

static void cscm_group_reduce_row(
    const cscm_store *St, const cscm_view *V, int64_t ro, int32_t g, int use_sid,
    const double *clip_hi, int clip_per_group, int nz_only,
    cscm_scratch *sc, cscm_row_lut *lut,
    int64_t *gnnz, double *gsum, double *gsumsq
) {
    const int64_t G_out = V->n_out_cols;
    int64_t sr = cscm_view_stored_row(St, V, ro);
    if (V->eval_mode == CSCM_EVAL_LUT16) cscm_lut_init(lut, V, ro);
    cscm_rec R;
    const uint8_t *buf = cscm_rec_open_mask(St, sr, V->want_mask, &R);
    uint64_t mk = R.seg_mask & V->want_mask;

    if (!V->col_of_stored && use_sid && !V->c_post && V->eval_mode != CSCM_EVAL_INLINE) {
        size_t gb = (size_t)g * (size_t)G_out;
        int64_t *gn = gnnz ? (gnnz + gb) : NULL;
        double *gs = gsum ? (gsum + gb) : NULL;
        double *gss = gsumsq ? (gsumsq + gb) : NULL;
        double w1 = (V->eval_mode == CSCM_EVAL_RAW) ? 1.0 : cscm_lut_eval_row(lut, V, 1u);
        double w1_sq = w1 * w1;
        int nz1 = (!nz_only || w1 != 0.0);
        uint32_t vv[64];

        for (; mk; mk &= mk - 1ULL) {
            int s = ctz64(mk);
            uint32_t glo = (uint32_t)St->L.seg_lo[s];
            uint32_t U = cscm_seg_u(St, s);
            size_t vpos = 0u;
            uint32_t m = cscm_seg(buf, &R, s, U, sc->ids, NULL, sc, &vpos);
            if (!m) continue;
            cscm_vh H;
            cscm_vhdr(buf, vpos, R.seg_end[s], m, &H);

            if (H.all_ones) {
                if (gn && gs && gss && nz1) {
                    for (uint32_t j = 0; j < m; j++) {
                        uint32_t sid = glo + sc->ids[j];
                        gn[sid]++;
                        gs[sid] += w1;
                        gss[sid] += w1_sq;
                    }
                } else if (gs && !gss && !gn) {
                    for (uint32_t j = 0; j < m; j++) gs[glo + sc->ids[j]] += w1;
                } else {
                    for (uint32_t j = 0; j < m; j++) {
                        uint32_t sid = glo + sc->ids[j];
                        if (gn && nz1) gn[sid]++;
                        if (gs) gs[sid] += w1;
                        if (gss) gss[sid] += w1_sq;
                    }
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
                    if (gn && gs && gss && nz1) {
                        for (unsigned j = 0; j < e; j++) {
                            uint32_t sid = glo + id[j];
                            gn[sid]++;
                            gs[sid] += w1;
                            gss[sid] += w1_sq;
                        }
                    } else if (gs && !gss && !gn) {
                        for (unsigned j = 0; j < e; j++) gs[glo + id[j]] += w1;
                    } else {
                        for (unsigned j = 0; j < e; j++) {
                            uint32_t sid = glo + id[j];
                            if (gn && nz1) gn[sid]++;
                            if (gs) gs[sid] += w1;
                            if (gss) gss[sid] += w1_sq;
                        }
                    }
                } else {
                    uint64_t eq = (~gt1) & cscm_lowmask(e);
                    for (; eq; eq &= eq - 1ULL) {
                        uint32_t sid = glo + id[(unsigned)ctz64(eq)];
                        if (gn && nz1) gn[sid]++;
                        if (gs) gs[sid] += w1;
                        if (gss) gss[sid] += w1_sq;
                    }
                    for (; gt1; gt1 &= gt1 - 1ULL) {
                        unsigned u = (unsigned)ctz64(gt1);
                        uint32_t sid = glo + id[u];
                        double wv = (V->eval_mode == CSCM_EVAL_RAW)
                                        ? (double)vv[u]
                                        : cscm_lut_eval_row(lut, V, vv[u]);
                        if (gn && (!nz_only || wv != 0.0)) gn[sid]++;
                        if (gs) gs[sid] += wv;
                        if (gss) gss[sid] += wv * wv;
                    }
                }
            }
        }
        return;
    }

    for (; mk; mk &= mk - 1ULL) {
        int s = ctz64(mk);
        uint32_t glo = (uint32_t)St->L.seg_lo[s];
        uint32_t U = cscm_seg_u(St, s);
        uint32_t m = cscm_seg(buf, &R, s, U, sc->ids, sc->vals, sc, NULL);
        if (!V->col_of_stored) {
            if (use_sid) {
                for (uint32_t j = 0; j < m; j++) {
                    int32_t sid = (int32_t)(glo + sc->ids[j]);
                    double v = cscm_eval_entry(V, lut, ro, 0, sid, sc->vals[j]);
                    cscm_group_accum_one(v, g, sid, G_out, NULL, 0, nz_only, gnnz, gsum, gsumsq);
                }
            } else {
                for (uint32_t j = 0; j < m; j++) {
                    int32_t sid = (int32_t)(glo + sc->ids[j]);
                    int32_t co = St->L.src_of_stored[sid];
                    double v = cscm_eval_entry(V, lut, ro, co, sid, sc->vals[j]);
                    cscm_group_accum_one(v, g, co, G_out, clip_hi, clip_per_group, nz_only, gnnz, gsum, gsumsq);
                }
            }
        } else if (!V->has_dup_cols) {
            for (uint32_t j = 0; j < m; j++) {
                int32_t sid = (int32_t)(glo + sc->ids[j]);
                int32_t co = V->col_of_stored[sid];
                if (co < 0) continue;
                double v = cscm_eval_entry(V, lut, ro, co, sid, sc->vals[j]);
                cscm_group_accum_one(v, g, co, G_out, clip_hi, clip_per_group, nz_only, gnnz, gsum, gsumsq);
            }
        } else {
            for (uint32_t j = 0; j < m; j++) {
                int32_t sid = (int32_t)(glo + sc->ids[j]);
                int64_t d0 = V->col_dup_ptr[sid], d1 = V->col_dup_ptr[sid + 1];
                uint32_t rx = sc->vals[j];
                for (int64_t d = d0; d < d1; d++) {
                    int32_t co = V->col_dup_out[d];
                    double v = cscm_eval_entry(V, lut, ro, co, sid, rx);
                    cscm_group_accum_one(v, g, co, G_out, clip_hi, clip_per_group, nz_only, gnnz, gsum, gsumsq);
                }
            }
        }
    }
}

static void cscm_group_reduce_item(void *vctx, int64_t item, cscm_scratch *sc) {
    cscm_group_reduce_ctx *ctx = (cscm_group_reduce_ctx *)vctx;
    const cscm_store *St = ctx->St;
    const cscm_view *V = ctx->V;
    const int64_t G_out = V->n_out_cols;
    const int can_sid = (!V->col_of_stored && !ctx->clip_hi);
    cscm_row_lut lut = {0};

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
                cscm_group_reduce_row(St, V, ro, 0, 1, NULL, 0, ctx->nz_only, sc, &lut, lnnz, lsum, lsumsq);
                if (cscm_job_stop_often(sc)) return;
            }
            const int32_t *s2o = St->L.src_of_stored;
            size_t gb = (size_t)g * (size_t)G_out;
            if (lnnz) for (int64_t c = 0; c < G_out; c++) ctx->out_nnz[gb + s2o[c]] = lnnz[c];
            if (lsum) for (int64_t c = 0; c < G_out; c++) ctx->out_sum[gb + s2o[c]] = lsum[c];
            if (lsumsq) for (int64_t c = 0; c < G_out; c++) ctx->out_sumsq[gb + s2o[c]] = lsumsq[c];
            return;
        }
        for (int64_t p = p0; p < p1; p++) {
            int64_t ro = ctx->grp_rows[p];
            cscm_group_reduce_row(St, V, ro, g, 0, ctx->clip_hi, ctx->clip_per_group, ctx->nz_only, sc, &lut,
                                  ctx->out_nnz, ctx->out_sum, ctx->out_sumsq);
            if (cscm_job_stop_often(sc)) return;
        }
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
    for (int64_t ro = r0; ro < r1; ro++) {
        int32_t g = ctx->codes[ro];
        if (g < 0 || g >= ctx->n_groups) continue;
        cscm_group_reduce_row(St, V, ro, g, can_sid, ctx->clip_hi, ctx->clip_per_group, ctx->nz_only, sc, &lut,
                              gnnz, gsum, gsumsq);
        if (cscm_job_stop_often(sc)) return;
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

static int cscm_group_reduce(
    const cscm_store *St, const cscm_view *V,
    const int32_t *codes, int32_t n_groups,
    const double *clip_hi, int clip_per_group, int nz_only, int nthreads,
    int64_t *out_nnz, double *out_sum, double *out_sumsq
) {
    if (n_groups <= 0) return CSCM_OK;
    const int64_t N_out = V->n_out_rows;
    const int64_t G_out = V->n_out_cols;
    const size_t KG = (size_t)n_groups * (size_t)G_out;
    if (out_nnz && KG > 0u) memset(out_nnz, 0, sizeof(int64_t) * KG);
    if (out_sum && KG > 0u) memset(out_sum, 0, sizeof(double) * KG);
    if (out_sumsq && KG > 0u) memset(out_sumsq, 0, sizeof(double) * KG);
    if (N_out == 0 || G_out == 0 || St->total_nnz == 0ULL || V->want_mask == 0ULL) return CSCM_OK;

    int nt = nthreads < 1 ? 1 : (nthreads > CSCM_MAXT ? CSCM_MAXT : nthreads);
    int n_slots = nt + 2;
    int n_arrs = (out_nnz != NULL) + (out_sum != NULL) + (out_sumsq != NULL);
    if (n_arrs == 0) return CSCM_OK;
    const int can_sid = (!V->col_of_stored && !clip_hi);

    cscm_group_reduce_ctx ctx;
    memset(&ctx, 0, sizeof(ctx));
    ctx.St = St;
    ctx.V = V;
    ctx.codes = codes;
    ctx.n_groups = n_groups;
    ctx.clip_hi = clip_hi;
    ctx.clip_per_group = clip_per_group;
    ctx.nz_only = nz_only;
    ctx.n_slots = n_slots;
    ctx.out_nnz = out_nnz;
    ctx.out_sum = out_sum;
    ctx.out_sumsq = out_sumsq;
    mutex_init(&ctx.merge_mu);

    size_t slot_mem = (size_t)n_slots * KG * (size_t)n_arrs * 8u;
    /* Use zero-extra-RAM group ownership whenever `n_groups >= nt * 2` or `slot_mem > 48 MiB` */
    if (n_groups >= nt * 2 || slot_mem > ((size_t)48 << 20)) {
        int64_t *offsets = (int64_t *)calloc((size_t)n_groups + 1u, sizeof(int64_t));
        if (!offsets) return CSCM_ENOMEM;
        int64_t valid = 0;
        for (int64_t ro = 0; ro < N_out; ro++) {
            int32_t g = codes[ro];
            if (g >= 0 && g < n_groups) { offsets[g + 1]++; valid++; }
        }
        if (valid == 0) { free(offsets); return CSCM_OK; }
        for (int32_t g = 0; g < n_groups; g++) offsets[g + 1] += offsets[g];
        int64_t *grp_rows = (int64_t *)malloc(sizeof(int64_t) * (size_t)valid);
        int64_t *cur = (int64_t *)malloc(sizeof(int64_t) * (size_t)n_groups);
        if (!grp_rows || !cur) { free(offsets); free(grp_rows); free(cur); return CSCM_ENOMEM; }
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
        cscm_scratch_spec spec = {cscm_seg_buf_len(St), grp_extra};
        int rc = cscm_parallel_for(n_groups, nt, cscm_group_reduce_item, &ctx, &spec);
        free(offsets);
        free(grp_rows);
        return rc;
    }

    ctx.use_slot = 1;
    size_t tot = (size_t)n_slots * KG;
    if (out_nnz && !(ctx.slot_nnz = (int64_t *)calloc(tot, sizeof(int64_t)))) goto oom;
    if (out_sum && !(ctx.slot_sum = (double *)calloc(tot, sizeof(double)))) goto oom;
    if (out_sumsq && !(ctx.slot_sumsq = (double *)calloc(tot, sizeof(double)))) goto oom;

    ctx.block_rows = 1024;
    if (N_out / ctx.block_rows < (int64_t)nt * 2) {
        ctx.block_rows = N_out / ((int64_t)nt * 4);
        if (ctx.block_rows < 64) ctx.block_rows = 64;
    }
    int64_t n_blocks = (N_out + ctx.block_rows - 1) / ctx.block_rows;
    cscm_scratch_spec spec = {cscm_seg_buf_len(St), 0u};
    int rc = cscm_parallel_for(n_blocks, nt, cscm_group_reduce_item, &ctx, &spec);
    if (rc == 0) {
        const int32_t *s2o = can_sid ? St->L.src_of_stored : NULL;
        for (int s = 1; s < n_slots; s++) {
            size_t b = (size_t)s * KG;
            if (out_nnz) for (size_t i = 0; i < KG; i++) ctx.slot_nnz[i] += ctx.slot_nnz[b + i];
            if (out_sum) for (size_t i = 0; i < KG; i++) ctx.slot_sum[i] += ctx.slot_sum[b + i];
            if (out_sumsq) for (size_t i = 0; i < KG; i++) ctx.slot_sumsq[i] += ctx.slot_sumsq[b + i];
        }
        if (!s2o) {
            if (out_nnz) memcpy(out_nnz, ctx.slot_nnz, KG * sizeof(int64_t));
            if (out_sum) memcpy(out_sum, ctx.slot_sum, KG * sizeof(double));
            if (out_sumsq) memcpy(out_sumsq, ctx.slot_sumsq, KG * sizeof(double));
        } else {
            for (int32_t g = 0; g < n_groups; g++) {
                size_t gb = (size_t)g * (size_t)G_out;
                if (out_nnz) for (int64_t c = 0; c < G_out; c++) out_nnz[gb + s2o[c]] = ctx.slot_nnz[gb + c];
                if (out_sum) for (int64_t c = 0; c < G_out; c++) out_sum[gb + s2o[c]] = ctx.slot_sum[gb + c];
                if (out_sumsq) for (int64_t c = 0; c < G_out; c++) out_sumsq[gb + s2o[c]] = ctx.slot_sumsq[gb + c];
            }
        }
    }
    free(ctx.slot_nnz);
    free(ctx.slot_sum);
    free(ctx.slot_sumsq);
    return rc;

oom:
    free(ctx.slot_nnz);
    free(ctx.slot_sum);
    free(ctx.slot_sumsq);
    return CSCM_ENOMEM;
}

/* ---------------------------------------------------------------- 5. SpMM (`cscm_matmul`: Y = V @ D) & RMatmul (`Z = V^T @ U`) */

#define CSCM_KMC 64

typedef struct {
    const cscm_store *St;
    const cscm_view *V;
    int dtype_tag;        /* CSCM_OK_F64, CSCM_OK_F32, or CSCM_OK_I64 */
    int ncols;
    int fast_gt1;
    const void *D;        /* [n_out_cols * ldd] */
    int64_t ldd;
    const void *W_st;     /* [G * ncols] pre-permuted & c_post-scaled when fast_gt1 == 1 */
    void *Y;              /* [n_out_rows * ldy] */
    int64_t ldy;
    int64_t block_rows;
} cscm_matmul_ctx;

static void cscm_matmul_item(void *vctx, int64_t blk, cscm_scratch *sc) {
    cscm_matmul_ctx *ctx = (cscm_matmul_ctx *)vctx;
    const cscm_store *St = ctx->St;
    const cscm_view *V = ctx->V;
    const int K = ctx->ncols;
    const int64_t r0 = blk * ctx->block_rows;
    const int64_t r1 = (r0 + ctx->block_rows < V->n_out_rows) ? (r0 + ctx->block_rows) : V->n_out_rows;

    if (ctx->fast_gt1) {
        /* KM_C = 64 L2 segment-tiled + single-load `count == 1` (`eq = ~gt1`) algebraic factoring */
        cscm_rec Rs[CSCM_KMC];
        const uint8_t *bufs[CSCM_KMC];
        cscm_row_lut luts[CSCM_KMC];
        if (V->eval_mode != CSCM_EVAL_RAW) memset(luts, 0, sizeof(luts));
        double w1_d[CSCM_KMC];
        uint32_t vv[64];

        for (int64_t cb0 = r0; cb0 < r1; cb0 += CSCM_KMC) {
            int nb = (int)(r1 - cb0 < CSCM_KMC ? r1 - cb0 : CSCM_KMC);
            uint64_t any_mask = 0ULL;

            for (int bi = 0; bi < nb; bi++) {
                int64_t ro = cb0 + bi;
                int64_t sr = cscm_view_stored_row(St, V, ro);
                bufs[bi] = cscm_rec_open_mask(St, sr, V->want_mask, &Rs[bi]);
                any_mask |= (Rs[bi].seg_mask & V->want_mask);
                if (V->eval_mode == CSCM_EVAL_RAW) {
                    w1_d[bi] = 1.0;
                } else {
                    cscm_lut_init(&luts[bi], V, ro);
                    w1_d[bi] = cscm_lut_eval_row(&luts[bi], V, 1u);
                }
                if (ctx->dtype_tag == CSCM_OK_F32) {
                    memset((float *)ctx->Y + ro * ctx->ldy, 0, sizeof(float) * (size_t)K);
                } else {
                    memset((double *)ctx->Y + ro * ctx->ldy, 0, sizeof(double) * (size_t)K);
                }
            }
            if (!any_mask) continue;

            if (ctx->dtype_tag == CSCM_OK_F32) {
                const float *W_st = (const float *)ctx->W_st;
                float *acc1 = (float *)sc->extra;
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

                        float *yrow = (float *)ctx->Y + (cb0 + bi) * ctx->ldy;
                        float w1f = (float)w1_d[bi];
                        memset(acc1, 0, sizeof(float) * (size_t)K);

                        if (H.all_ones) {
                            if (seg_all) {
                                for (uint32_t j = 0; j < m; j++) {
                                    const float *wr = W_st + (size_t)(glo + sc->ids[j]) * (size_t)K;
                                    for (int k = 0; k < K; k++) acc1[k] += wr[k];
                                }
                            } else {
                                for (uint32_t j = 0; j < m; j++) {
                                    uint32_t sid = glo + sc->ids[j];
                                    if (V->col_of_stored[sid] < 0) continue;
                                    const float *wr = W_st + (size_t)sid * (size_t)K;
                                    for (int k = 0; k < K; k++) acc1[k] += wr[k];
                                }
                            }
                            for (int k = 0; k < K; k++) yrow[k] += w1f * acc1[k];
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
                                        const float *wr = W_st + (size_t)(glo + id[j]) * (size_t)K;
                                        for (int k = 0; k < K; k++) acc1[k] += wr[k];
                                    }
                                } else {
                                    for (unsigned j = 0; j < e; j++) {
                                        uint32_t sid = glo + id[j];
                                        if (V->col_of_stored[sid] < 0) continue;
                                        const float *wr = W_st + (size_t)sid * (size_t)K;
                                        for (int k = 0; k < K; k++) acc1[k] += wr[k];
                                    }
                                }
                            } else {
                                uint64_t eq = (~gt1) & cscm_lowmask(e);
                                if (seg_all) {
                                    for (; eq; eq &= eq - 1ULL) {
                                        unsigned u = (unsigned)ctz64(eq);
                                        const float *wr = W_st + (size_t)(glo + id[u]) * (size_t)K;
                                        for (int k = 0; k < K; k++) acc1[k] += wr[k];
                                    }
                                } else {
                                    for (; eq; eq &= eq - 1ULL) {
                                        unsigned u = (unsigned)ctz64(eq);
                                        uint32_t sid = glo + id[u];
                                        if (V->col_of_stored[sid] < 0) continue;
                                        const float *wr = W_st + (size_t)sid * (size_t)K;
                                        for (int k = 0; k < K; k++) acc1[k] += wr[k];
                                    }
                                }
                                for (; gt1; gt1 &= gt1 - 1ULL) {
                                    unsigned u = (unsigned)ctz64(gt1);
                                    uint32_t sid = glo + id[u];
                                    if (!seg_all && V->col_of_stored[sid] < 0) continue;
                                    float wv = (V->eval_mode == CSCM_EVAL_RAW)
                                                   ? (float)vv[u]
                                                   : (float)cscm_lut_eval_row(&luts[bi], V, vv[u]);
                                    const float *wr = W_st + (size_t)sid * (size_t)K;
                                    for (int k = 0; k < K; k++) yrow[k] += wv * wr[k];
                                }
                            }
                        }
                        for (int k = 0; k < K; k++) yrow[k] += w1f * acc1[k];
                    }
                }
            } else {
                const double *W_st = (const double *)ctx->W_st;
                double *acc1 = (double *)sc->extra;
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

                        double *yrow = (double *)ctx->Y + (cb0 + bi) * ctx->ldy;
                        double w1 = w1_d[bi];
                        memset(acc1, 0, sizeof(double) * (size_t)K);

                        if (H.all_ones) {
                            if (seg_all) {
                                for (uint32_t j = 0; j < m; j++) {
                                    const double *wr = W_st + (size_t)(glo + sc->ids[j]) * (size_t)K;
                                    for (int k = 0; k < K; k++) acc1[k] += wr[k];
                                }
                            } else {
                                for (uint32_t j = 0; j < m; j++) {
                                    uint32_t sid = glo + sc->ids[j];
                                    if (V->col_of_stored[sid] < 0) continue;
                                    const double *wr = W_st + (size_t)sid * (size_t)K;
                                    for (int k = 0; k < K; k++) acc1[k] += wr[k];
                                }
                            }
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
                                        const double *wr = W_st + (size_t)(glo + id[j]) * (size_t)K;
                                        for (int k = 0; k < K; k++) acc1[k] += wr[k];
                                    }
                                } else {
                                    for (unsigned j = 0; j < e; j++) {
                                        uint32_t sid = glo + id[j];
                                        if (V->col_of_stored[sid] < 0) continue;
                                        const double *wr = W_st + (size_t)sid * (size_t)K;
                                        for (int k = 0; k < K; k++) acc1[k] += wr[k];
                                    }
                                }
                            } else {
                                uint64_t eq = (~gt1) & cscm_lowmask(e);
                                if (seg_all) {
                                    for (; eq; eq &= eq - 1ULL) {
                                        unsigned u = (unsigned)ctz64(eq);
                                        const double *wr = W_st + (size_t)(glo + id[u]) * (size_t)K;
                                        for (int k = 0; k < K; k++) acc1[k] += wr[k];
                                    }
                                } else {
                                    for (; eq; eq &= eq - 1ULL) {
                                        unsigned u = (unsigned)ctz64(eq);
                                        uint32_t sid = glo + id[u];
                                        if (V->col_of_stored[sid] < 0) continue;
                                        const double *wr = W_st + (size_t)sid * (size_t)K;
                                        for (int k = 0; k < K; k++) acc1[k] += wr[k];
                                    }
                                }
                                for (; gt1; gt1 &= gt1 - 1ULL) {
                                    unsigned u = (unsigned)ctz64(gt1);
                                    uint32_t sid = glo + id[u];
                                    if (!seg_all && V->col_of_stored[sid] < 0) continue;
                                    double wv = (V->eval_mode == CSCM_EVAL_RAW)
                                                    ? (double)vv[u]
                                                    : cscm_lut_eval_row(&luts[bi], V, vv[u]);
                                    const double *wr = W_st + (size_t)sid * (size_t)K;
                                    for (int k = 0; k < K; k++) yrow[k] += wv * wr[k];
                                }
                            }
                        }
                        for (int k = 0; k < K; k++) yrow[k] += w1 * acc1[k];
                    }
                }
            }
            if (cscm_job_stop_often(sc)) return;
        }
        return;
    }

    /* General exact path (`has_dup_cols`, `CSCM_EVAL_INLINE`, `CSCM_OK_I64`, `CSCM_VT_BOOL`, etc.) */
    cscm_row_lut lut = {0};
    for (int64_t ro = r0; ro < r1; ro++) {
        int64_t sr = cscm_view_stored_row(St, V, ro);
        if (V->eval_mode == CSCM_EVAL_LUT16) cscm_lut_init(&lut, V, ro);
        if (ctx->dtype_tag == CSCM_OK_F32) memset((float *)ctx->Y + ro * ctx->ldy, 0, sizeof(float) * (size_t)K);
        else if (ctx->dtype_tag == CSCM_OK_I64) memset((int64_t *)ctx->Y + ro * ctx->ldy, 0, sizeof(int64_t) * (size_t)K);
        else memset((double *)ctx->Y + ro * ctx->ldy, 0, sizeof(double) * (size_t)K);

        cscm_rec R;
        const uint8_t *buf = cscm_rec_open_mask(St, sr, V->want_mask, &R);
        uint64_t mk = R.seg_mask & V->want_mask;
        for (; mk; mk &= mk - 1ULL) {
            int s = ctz64(mk);
            uint32_t glo = (uint32_t)St->L.seg_lo[s];
            uint32_t U = cscm_seg_u(St, s);
            uint32_t m = cscm_seg(buf, &R, s, U, sc->ids, sc->vals, sc, NULL);
            for (uint32_t j = 0; j < m; j++) {
                int32_t sid = (int32_t)(glo + sc->ids[j]);
                uint32_t raw_x = sc->vals[j];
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
                    if (ctx->dtype_tag == CSCM_OK_I64) {
                        int64_t vi = (V->eval_mode == CSCM_EVAL_RAW)
                                         ? (int64_t)raw_x
                                         : (int64_t)cscm_eval_entry(V, &lut, ro, co, sid, raw_x);
                        int64_t *yr = (int64_t *)ctx->Y + ro * ctx->ldy;
                        const int64_t *dr = (const int64_t *)ctx->D + (int64_t)co * ctx->ldd;
                        for (int k = 0; k < K; k++) yr[k] += vi * dr[k];
                    } else if (ctx->dtype_tag == CSCM_OK_F32) {
                        float vf = (float)cscm_eval_entry(V, &lut, ro, co, sid, raw_x);
                        float *yr = (float *)ctx->Y + ro * ctx->ldy;
                        const float *dr = (const float *)ctx->D + (int64_t)co * ctx->ldd;
                        for (int k = 0; k < K; k++) yr[k] += vf * dr[k];
                    } else {
                        double vd = cscm_eval_entry(V, &lut, ro, co, sid, raw_x);
                        double *yr = (double *)ctx->Y + ro * ctx->ldy;
                        const double *dr = (const double *)ctx->D + (int64_t)co * ctx->ldd;
                        for (int k = 0; k < K; k++) yr[k] += vd * dr[k];
                    }
                }
            }
        }
        if (cscm_job_stop_often(sc)) return;
    }
}

static int cscm_matmul(
    const cscm_store *St, const cscm_view *V,
    const void *D, int64_t ldd, int ncols, int dtype_tag, int nthreads,
    void *Y, int64_t ldy
) {
    const int64_t M = V->n_out_rows;
    const int64_t K_cols = V->n_out_cols;
    if (M <= 0 || ncols <= 0) return CSCM_OK;
    size_t elem_sz = (dtype_tag == CSCM_OK_F32) ? 4u : 8u;
    if (K_cols == 0 || St->total_nnz == 0ULL || V->want_mask == 0ULL) {
        for (int64_t r = 0; r < M; r++) memset((char *)Y + (size_t)(r * ldy) * elem_sz, 0, elem_sz * (size_t)ncols);
        return CSCM_OK;
    }

    int fast_gt1 = (!V->has_dup_cols &&
                    V->eval_mode != CSCM_EVAL_INLINE &&
                    (dtype_tag == CSCM_OK_F32 || dtype_tag == CSCM_OK_F64) &&
                    (V->vt == CSCM_VT_F64 || V->vt == CSCM_VT_INT || (V->vt == CSCM_VT_F32 && !V->c_post)));

    void *W_st = NULL;
    if (fast_gt1) {
        const int32_t G = St->L.G;
        W_st = calloc((size_t)(G > 0 ? G : 1) * (size_t)ncols, elem_sz);
        if (!W_st) return CSCM_ENOMEM;
        for (int32_t sid = 0; sid < G; sid++) {
            int32_t co = V->col_of_stored ? V->col_of_stored[sid] : St->L.src_of_stored[sid];
            if (co < 0) continue;
            double cm = V->c_post ? V->c_post_st[sid] : 1.0;
            if (dtype_tag == CSCM_OK_F32) {
                float *dst = (float *)W_st + (size_t)sid * (size_t)ncols;
                const float *src = (const float *)D + (int64_t)co * ldd;
                float cmf = (float)cm;
                for (int k = 0; k < ncols; k++) dst[k] = src[k] * cmf;
            } else {
                double *dst = (double *)W_st + (size_t)sid * (size_t)ncols;
                const double *src = (const double *)D + (int64_t)co * ldd;
                for (int k = 0; k < ncols; k++) dst[k] = src[k] * cm;
            }
        }
    }

    int nt = nthreads < 1 ? 1 : (nthreads > CSCM_MAXT ? CSCM_MAXT : nthreads);
    int64_t block_rows = 256;
    if (M / block_rows < (int64_t)nt * 2) {
        block_rows = ((M / ((int64_t)nt * 4)) + 63) & ~(int64_t)63;
        if (block_rows < 64) block_rows = 64;
    }
    int64_t n_blocks = (M + block_rows - 1) / block_rows;

    cscm_matmul_ctx ctx;
    memset(&ctx, 0, sizeof(ctx));
    ctx.St = St;
    ctx.V = V;
    ctx.dtype_tag = dtype_tag;
    ctx.ncols = ncols;
    ctx.fast_gt1 = fast_gt1;
    ctx.D = D;
    ctx.ldd = ldd;
    ctx.W_st = W_st;
    ctx.Y = Y;
    ctx.ldy = ldy;
    ctx.block_rows = block_rows;

    cscm_scratch_spec spec = {cscm_seg_buf_len(St), fast_gt1 ? ((size_t)ncols * elem_sz + 64u) : 0u};
    int rc = cscm_parallel_for(n_blocks, nt, cscm_matmul_item, &ctx, &spec);
    free(W_st);
    return rc;
}

/* Sparse-RHS SpMM (`Y_dense = V @ W_csr`, `P6` `score_genes`): pre-permutes `W_csr` into stored-column CSR `W_st`
   (`~0.8 MB` in L2 cache for `512` pathways) + active-segment pruning + `all_ones` / `gt1` factoring. */
typedef struct {
    const cscm_store *St;
    const cscm_view *V;
    int dtype_tag;
    int ncols;
    int fast_gt1;
    uint64_t w_mask;
    const int64_t *w_indptr;
    const int32_t *w_indices;
    const double *w_data;
    const int64_t *st_ptr;
    const int32_t *st_col;
    const double *st_val_d;
    const float *st_val_f;
    void *Y;
    int64_t ldy;
    int64_t block_rows;
} cscm_sp_matmul_ctx;

static void cscm_matmul_sparse_item(void *vctx, int64_t blk, cscm_scratch *sc) {
    cscm_sp_matmul_ctx *ctx = (cscm_sp_matmul_ctx *)vctx;
    const cscm_store *St = ctx->St;
    const cscm_view *V = ctx->V;
    const int K = ctx->ncols;
    const int64_t r0 = blk * ctx->block_rows;
    const int64_t r1 = (r0 + ctx->block_rows < V->n_out_rows) ? (r0 + ctx->block_rows) : V->n_out_rows;
    cscm_row_lut lut = {0};
    uint32_t vv[64];

    if (ctx->fast_gt1) {
        const int64_t *st_ptr = ctx->st_ptr;
        const int32_t *st_col = ctx->st_col;
        for (int64_t ro = r0; ro < r1; ro++) {
            int64_t sr = cscm_view_stored_row(St, V, ro);
            if (ctx->dtype_tag == CSCM_OK_F32) {
                memset((float *)ctx->Y + ro * ctx->ldy, 0, sizeof(float) * (size_t)K);
            } else {
                memset((double *)ctx->Y + ro * ctx->ldy, 0, sizeof(double) * (size_t)K);
            }
            cscm_rec R;
            const uint8_t *buf = cscm_rec_open_mask(St, sr, ctx->w_mask, &R);
            uint64_t mk = R.seg_mask & ctx->w_mask;
            if (!mk) continue;

            double w1_d = 1.0;
            if (V->eval_mode != CSCM_EVAL_RAW) {
                cscm_lut_init(&lut, V, ro);
                w1_d = cscm_lut_eval_row(&lut, V, 1u);
            }

            if (ctx->dtype_tag == CSCM_OK_F32) {
                float *yr = (float *)ctx->Y + ro * ctx->ldy;
                const float *sv = ctx->st_val_f;
                float w1f = (float)w1_d;
                for (; mk; mk &= mk - 1ULL) {
                    int s = ctz64(mk);
                    uint32_t glo = (uint32_t)St->L.seg_lo[s];
                    uint32_t U = cscm_seg_u(St, s);
                    size_t vpos = 0u;
                    uint32_t m = cscm_seg(buf, &R, s, U, sc->ids, NULL, sc, &vpos);
                    if (!m) continue;
                    cscm_vh H;
                    cscm_vhdr(buf, vpos, R.seg_end[s], m, &H);

                    if (H.all_ones) {
                        for (uint32_t j = 0; j < m; j++) {
                            uint32_t sid = glo + sc->ids[j];
                            for (int64_t p = st_ptr[sid]; p < st_ptr[sid + 1]; p++) yr[st_col[p]] += w1f * sv[p];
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
                                for (int64_t p = st_ptr[sid]; p < st_ptr[sid + 1]; p++) yr[st_col[p]] += w1f * sv[p];
                            }
                        } else {
                            uint64_t eq = (~gt1) & cscm_lowmask(e);
                            for (; eq; eq &= eq - 1ULL) {
                                uint32_t sid = glo + id[(unsigned)ctz64(eq)];
                                for (int64_t p = st_ptr[sid]; p < st_ptr[sid + 1]; p++) yr[st_col[p]] += w1f * sv[p];
                            }
                            for (; gt1; gt1 &= gt1 - 1ULL) {
                                unsigned u = (unsigned)ctz64(gt1);
                                uint32_t sid = glo + id[u];
                                float wv = (V->eval_mode == CSCM_EVAL_RAW) ? (float)vv[u] : (float)cscm_lut_eval_row(&lut, V, vv[u]);
                                for (int64_t p = st_ptr[sid]; p < st_ptr[sid + 1]; p++) yr[st_col[p]] += wv * sv[p];
                            }
                        }
                    }
                }
            } else {
                double *yr = (double *)ctx->Y + ro * ctx->ldy;
                const double *sv = ctx->st_val_d;
                for (; mk; mk &= mk - 1ULL) {
                    int s = ctz64(mk);
                    uint32_t glo = (uint32_t)St->L.seg_lo[s];
                    uint32_t U = cscm_seg_u(St, s);
                    size_t vpos = 0u;
                    uint32_t m = cscm_seg(buf, &R, s, U, sc->ids, NULL, sc, &vpos);
                    if (!m) continue;
                    cscm_vh H;
                    cscm_vhdr(buf, vpos, R.seg_end[s], m, &H);

                    if (H.all_ones) {
                        for (uint32_t j = 0; j < m; j++) {
                            uint32_t sid = glo + sc->ids[j];
                            for (int64_t p = st_ptr[sid]; p < st_ptr[sid + 1]; p++) yr[st_col[p]] += w1_d * sv[p];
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
                                for (int64_t p = st_ptr[sid]; p < st_ptr[sid + 1]; p++) yr[st_col[p]] += w1_d * sv[p];
                            }
                        } else {
                            uint64_t eq = (~gt1) & cscm_lowmask(e);
                            for (; eq; eq &= eq - 1ULL) {
                                uint32_t sid = glo + id[(unsigned)ctz64(eq)];
                                for (int64_t p = st_ptr[sid]; p < st_ptr[sid + 1]; p++) yr[st_col[p]] += w1_d * sv[p];
                            }
                            for (; gt1; gt1 &= gt1 - 1ULL) {
                                unsigned u = (unsigned)ctz64(gt1);
                                uint32_t sid = glo + id[u];
                                double wv = (V->eval_mode == CSCM_EVAL_RAW) ? (double)vv[u] : cscm_lut_eval_row(&lut, V, vv[u]);
                                for (int64_t p = st_ptr[sid]; p < st_ptr[sid + 1]; p++) yr[st_col[p]] += wv * sv[p];
                            }
                        }
                    }
                }
            }
            if (cscm_job_stop_often(sc)) return;
        }
        return;
    }

    for (int64_t ro = r0; ro < r1; ro++) {
        int64_t sr = cscm_view_stored_row(St, V, ro);
        if (ctx->dtype_tag == CSCM_OK_F32) memset((float *)ctx->Y + ro * ctx->ldy, 0, sizeof(float) * (size_t)K);
        else memset((double *)ctx->Y + ro * ctx->ldy, 0, sizeof(double) * (size_t)K);
        if (V->eval_mode == CSCM_EVAL_LUT16) cscm_lut_init(&lut, V, ro);
        cscm_rec R;
        const uint8_t *buf = cscm_rec_open_mask(St, sr, V->want_mask, &R);
        uint64_t mk = R.seg_mask & V->want_mask;
        for (; mk; mk &= mk - 1ULL) {
            int s = ctz64(mk);
            uint32_t glo = (uint32_t)St->L.seg_lo[s];
            uint32_t U = cscm_seg_u(St, s);
            uint32_t m = cscm_seg(buf, &R, s, U, sc->ids, sc->vals, sc, NULL);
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
                    double vd = cscm_eval_entry(V, &lut, ro, co, sid, rx);
                    int64_t p0 = ctx->w_indptr[co], p1 = ctx->w_indptr[co + 1];
                    if (ctx->dtype_tag == CSCM_OK_F32) {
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
        if (cscm_job_stop_often(sc)) return;
    }
}

static int cscm_matmul_sparse(
    const cscm_store *St, const cscm_view *V,
    const int64_t *w_indptr, const int32_t *w_indices, const double *w_data, int64_t w_nnz,
    int ncols, int dtype_tag, int nthreads,
    void *Y, int64_t ldy
) {
    const int64_t M = V->n_out_rows;
    const int64_t K_cols = V->n_out_cols;
    if (M <= 0 || ncols <= 0) return CSCM_OK;
    size_t elem_sz = (dtype_tag == CSCM_OK_F32) ? 4u : 8u;
    if (K_cols <= 0 || w_nnz <= 0 || St->total_nnz == 0ULL || V->want_mask == 0ULL) {
        for (int64_t r = 0; r < M; r++) memset((char *)Y + (size_t)(r * ldy) * elem_sz, 0, elem_sz * (size_t)ncols);
        return CSCM_OK;
    }
    if (w_indptr[0] < 0 || w_indptr[K_cols] > w_nnz) return CSCM_EINVAL;
    for (int64_t c = 0; c < K_cols; c++) {
        if (w_indptr[c] > w_indptr[c + 1]) return CSCM_EINVAL;
    }
    int64_t used_nnz = w_indptr[K_cols];
    for (int64_t p = 0; p < used_nnz; p++) {
        if (w_indices[p] < 0 || w_indices[p] >= ncols) return CSCM_EINVAL;
    }

    int fast_gt1 = (!V->has_dup_cols &&
                    V->eval_mode != CSCM_EVAL_INLINE &&
                    (dtype_tag == CSCM_OK_F32 || dtype_tag == CSCM_OK_F64) &&
                    (V->vt == CSCM_VT_F64 || V->vt == CSCM_VT_INT || (V->vt == CSCM_VT_F32 && !V->c_post)));

    int64_t *st_ptr = NULL;
    int32_t *st_col = NULL;
    double *st_val_d = NULL;
    float *st_val_f = NULL;
    uint64_t w_mask = V->want_mask;

    if (fast_gt1) {
        const int32_t G = St->L.G;
        st_ptr = (int64_t *)calloc((size_t)(G + 1), sizeof(int64_t));
        if (!st_ptr) return CSCM_ENOMEM;
        int64_t tot = 0;
        for (int32_t sid = 0; sid < G; sid++) {
            int32_t co = V->col_of_stored ? V->col_of_stored[sid] : St->L.src_of_stored[sid];
            int64_t deg = (co >= 0) ? (w_indptr[co + 1] - w_indptr[co]) : 0;
            st_ptr[sid] = tot;
            tot += deg;
        }
        st_ptr[G] = tot;
        if (tot == 0) {
            free(st_ptr);
            for (int64_t r = 0; r < M; r++) memset((char *)Y + (size_t)(r * ldy) * elem_sz, 0, elem_sz * (size_t)ncols);
            return CSCM_OK;
        }
        st_col = (int32_t *)malloc(sizeof(int32_t) * (size_t)tot);
        if (dtype_tag == CSCM_OK_F32) st_val_f = (float *)malloc(sizeof(float) * (size_t)tot);
        else st_val_d = (double *)malloc(sizeof(double) * (size_t)tot);
        if (!st_col || (dtype_tag == CSCM_OK_F32 ? !st_val_f : !st_val_d)) {
            free(st_ptr); free(st_col); free(st_val_d); free(st_val_f);
            return CSCM_ENOMEM;
        }
        for (int32_t sid = 0; sid < G; sid++) {
            int32_t co = V->col_of_stored ? V->col_of_stored[sid] : St->L.src_of_stored[sid];
            if (co < 0) continue;
            int64_t p0 = w_indptr[co], p1 = w_indptr[co + 1];
            if (p0 >= p1) continue;
            double cm = V->c_post ? V->c_post_st[sid] : 1.0;
            int64_t dst = st_ptr[sid];
            for (int64_t p = p0; p < p1; p++, dst++) {
                st_col[dst] = w_indices[p];
                if (dtype_tag == CSCM_OK_F32) st_val_f[dst] = (float)(w_data[p] * cm);
                else st_val_d[dst] = w_data[p] * cm;
            }
        }
        w_mask = 0ULL;
        for (int s = 0; s < St->L.S; s++) {
            if (st_ptr[St->L.seg_lo[s + 1]] > st_ptr[St->L.seg_lo[s]]) w_mask |= (1ULL << s);
        }
        w_mask &= V->want_mask;
    }

    int nt = nthreads < 1 ? 1 : (nthreads > CSCM_MAXT ? CSCM_MAXT : nthreads);
    int64_t block_rows = 256;
    if (M / block_rows < (int64_t)nt * 2) {
        block_rows = ((M / ((int64_t)nt * 4)) + 63) & ~(int64_t)63;
        if (block_rows < 64) block_rows = 64;
    }
    int64_t n_blocks = (M + block_rows - 1) / block_rows;

    cscm_sp_matmul_ctx ctx = {
        St, V, dtype_tag, ncols, fast_gt1, w_mask,
        w_indptr, w_indices, w_data,
        st_ptr, st_col, st_val_d, st_val_f,
        Y, ldy, block_rows
    };
    cscm_scratch_spec spec = {cscm_seg_buf_len(St), 0u};
    int rc = cscm_parallel_for(n_blocks, nt, cscm_matmul_sparse_item, &ctx, &spec);

    free(st_ptr);
    free(st_col);
    free(st_val_d);
    free(st_val_f);
    return rc;
}

/* RMatmul (`Z = V^T @ U_mat`): panel-tiled across `ncols` so thread-local `Z_slot` stays bounded `<= 48 MiB`. */
typedef struct {
    const cscm_store *St;
    const cscm_view *V;
    int dtype_tag;
    int k0;
    int kt;
    int fast_gt1;
    const void *U_mat;
    int64_t ldu;
    int n_slots;
    int64_t slot_rows; /* G when fast_gt1 else n_out_cols */
    void *slot_Z;      /* [n_slots * slot_rows * kt] */
    int64_t block_rows;
} cscm_rmatmul_ctx;

static void cscm_rmatmul_item(void *vctx, int64_t blk, cscm_scratch *sc) {
    cscm_rmatmul_ctx *ctx = (cscm_rmatmul_ctx *)vctx;
    if (sc->slot >= ctx->n_slots) return;
    const cscm_store *St = ctx->St;
    const cscm_view *V = ctx->V;
    const int kt = ctx->kt;
    const int k0 = ctx->k0;
    const int64_t r0 = blk * ctx->block_rows;
    const int64_t r1 = (r0 + ctx->block_rows < V->n_out_rows) ? (r0 + ctx->block_rows) : V->n_out_rows;
    size_t elem_sz = (ctx->dtype_tag == CSCM_OK_F32) ? 4u : 8u;
    void *Z_loc = (char *)ctx->slot_Z + (size_t)sc->slot * (size_t)ctx->slot_rows * (size_t)kt * elem_sz;

    cscm_row_lut lut = {0};
    uint32_t vv[64];

    if (ctx->fast_gt1) {
        for (int64_t ro = r0; ro < r1; ro++) {
            int64_t sr = cscm_view_stored_row(St, V, ro);
            cscm_rec R;
            const uint8_t *buf = cscm_rec_open_mask(St, sr, V->want_mask, &R);
            uint64_t mk = R.seg_mask & V->want_mask;
            if (!mk) continue;

            double w1_d = 1.0;
            if (V->eval_mode != CSCM_EVAL_RAW) {
                cscm_lut_init(&lut, V, ro);
                w1_d = cscm_lut_eval_row(&lut, V, 1u);
            }

            if (ctx->dtype_tag == CSCM_OK_F32) {
                float *Zf = (float *)Z_loc;
                const float *ur = (const float *)ctx->U_mat + ro * ctx->ldu + k0;
                float *u_w1 = (float *)sc->extra;
                float w1f = (float)w1_d;
                for (int k = 0; k < kt; k++) u_w1[k] = ur[k] * w1f;

                for (; mk; mk &= mk - 1ULL) {
                    int s = ctz64(mk);
                    uint32_t glo = (uint32_t)St->L.seg_lo[s];
                    uint32_t U = cscm_seg_u(St, s);
                    const int seg_all = V->col_of_stored ? V->seg_all[s] : 1;
                    size_t vpos = 0u;
                    uint32_t m = cscm_seg(buf, &R, s, U, sc->ids, NULL, sc, &vpos);
                    if (!m) continue;
                    cscm_vh H;
                    cscm_vhdr(buf, vpos, R.seg_end[s], m, &H);

                    if (H.all_ones) {
                        for (uint32_t j = 0; j < m; j++) {
                            uint32_t sid = glo + sc->ids[j];
                            if (!seg_all && V->col_of_stored[sid] < 0) continue;
                            float *zr = Zf + (size_t)sid * (size_t)kt;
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
                                float *zr = Zf + (size_t)sid * (size_t)kt;
                                for (int k = 0; k < kt; k++) zr[k] += u_w1[k];
                            }
                        } else {
                            uint64_t eq = (~gt1) & cscm_lowmask(e);
                            for (; eq; eq &= eq - 1ULL) {
                                unsigned u = (unsigned)ctz64(eq);
                                uint32_t sid = glo + id[u];
                                if (!seg_all && V->col_of_stored[sid] < 0) continue;
                                float *zr = Zf + (size_t)sid * (size_t)kt;
                                for (int k = 0; k < kt; k++) zr[k] += u_w1[k];
                            }
                            for (; gt1; gt1 &= gt1 - 1ULL) {
                                unsigned u = (unsigned)ctz64(gt1);
                                uint32_t sid = glo + id[u];
                                if (!seg_all && V->col_of_stored[sid] < 0) continue;
                                float wv = (V->eval_mode == CSCM_EVAL_RAW)
                                               ? (float)vv[u]
                                               : (float)cscm_lut_eval_row(&lut, V, vv[u]);
                                float *zr = Zf + (size_t)sid * (size_t)kt;
                                for (int k = 0; k < kt; k++) zr[k] += wv * ur[k];
                            }
                        }
                    }
                }
            } else {
                double *Zd = (double *)Z_loc;
                const double *ur = (const double *)ctx->U_mat + ro * ctx->ldu + k0;
                double *u_w1 = (double *)sc->extra;
                for (int k = 0; k < kt; k++) u_w1[k] = ur[k] * w1_d;

                for (; mk; mk &= mk - 1ULL) {
                    int s = ctz64(mk);
                    uint32_t glo = (uint32_t)St->L.seg_lo[s];
                    uint32_t U = cscm_seg_u(St, s);
                    const int seg_all = V->col_of_stored ? V->seg_all[s] : 1;
                    size_t vpos = 0u;
                    uint32_t m = cscm_seg(buf, &R, s, U, sc->ids, NULL, sc, &vpos);
                    if (!m) continue;
                    cscm_vh H;
                    cscm_vhdr(buf, vpos, R.seg_end[s], m, &H);

                    if (H.all_ones) {
                        for (uint32_t j = 0; j < m; j++) {
                            uint32_t sid = glo + sc->ids[j];
                            if (!seg_all && V->col_of_stored[sid] < 0) continue;
                            double *zr = Zd + (size_t)sid * (size_t)kt;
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
                                double *zr = Zd + (size_t)sid * (size_t)kt;
                                for (int k = 0; k < kt; k++) zr[k] += u_w1[k];
                            }
                        } else {
                            uint64_t eq = (~gt1) & cscm_lowmask(e);
                            for (; eq; eq &= eq - 1ULL) {
                                unsigned u = (unsigned)ctz64(eq);
                                uint32_t sid = glo + id[u];
                                if (!seg_all && V->col_of_stored[sid] < 0) continue;
                                double *zr = Zd + (size_t)sid * (size_t)kt;
                                for (int k = 0; k < kt; k++) zr[k] += u_w1[k];
                            }
                            for (; gt1; gt1 &= gt1 - 1ULL) {
                                unsigned u = (unsigned)ctz64(gt1);
                                uint32_t sid = glo + id[u];
                                if (!seg_all && V->col_of_stored[sid] < 0) continue;
                                double wv = (V->eval_mode == CSCM_EVAL_RAW)
                                                ? (double)vv[u]
                                                : cscm_lut_eval_row(&lut, V, vv[u]);
                                double *zr = Zd + (size_t)sid * (size_t)kt;
                                for (int k = 0; k < kt; k++) zr[k] += wv * ur[k];
                            }
                        }
                    }
                }
            }
            if (cscm_job_stop_often(sc)) return;
        }
        return;
    }

    /* General exact path into `Z_loc[n_out_cols, kt]` */
    for (int64_t ro = r0; ro < r1; ro++) {
        int64_t sr = cscm_view_stored_row(St, V, ro);
        if (V->eval_mode == CSCM_EVAL_LUT16) cscm_lut_init(&lut, V, ro);
        cscm_rec R;
        const uint8_t *buf = cscm_rec_open_mask(St, sr, V->want_mask, &R);
        uint64_t mk = R.seg_mask & V->want_mask;
        for (; mk; mk &= mk - 1ULL) {
            int s = ctz64(mk);
            uint32_t glo = (uint32_t)St->L.seg_lo[s];
            uint32_t U = cscm_seg_u(St, s);
            uint32_t m = cscm_seg(buf, &R, s, U, sc->ids, sc->vals, sc, NULL);
            for (uint32_t j = 0; j < m; j++) {
                int32_t sid = (int32_t)(glo + sc->ids[j]);
                uint32_t raw_x = sc->vals[j];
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
                    if (ctx->dtype_tag == CSCM_OK_I64) {
                        int64_t vi = (V->eval_mode == CSCM_EVAL_RAW)
                                         ? (int64_t)raw_x
                                         : (int64_t)cscm_eval_entry(V, &lut, ro, co, sid, raw_x);
                        int64_t *zr = (int64_t *)Z_loc + (size_t)co * (size_t)kt;
                        const int64_t *ur = (const int64_t *)ctx->U_mat + ro * ctx->ldu + k0;
                        for (int k = 0; k < kt; k++) zr[k] += vi * ur[k];
                    } else if (ctx->dtype_tag == CSCM_OK_F32) {
                        float vf = (float)cscm_eval_entry(V, &lut, ro, co, sid, raw_x);
                        float *zr = (float *)Z_loc + (size_t)co * (size_t)kt;
                        const float *ur = (const float *)ctx->U_mat + ro * ctx->ldu + k0;
                        for (int k = 0; k < kt; k++) zr[k] += vf * ur[k];
                    } else {
                        double vd = cscm_eval_entry(V, &lut, ro, co, sid, raw_x);
                        double *zr = (double *)Z_loc + (size_t)co * (size_t)kt;
                        const double *ur = (const double *)ctx->U_mat + ro * ctx->ldu + k0;
                        for (int k = 0; k < kt; k++) zr[k] += vd * ur[k];
                    }
                }
            }
        }
        if (cscm_job_stop_often(sc)) return;
    }
}

typedef struct {
    const cscm_store *St;
    const cscm_view *V;
    int64_t w0;
    int64_t nw;
    cscm_rec *win_R;
    const uint8_t **win_buf;
    double *win_w1;
    uint64_t *blk_masks;
} cscm_rmm_open_ctx;

static void cscm_rmm_open_item(void *vctx, int64_t blk, cscm_scratch *sc) {
    (void)sc;
    cscm_rmm_open_ctx *ctx = (cscm_rmm_open_ctx *)vctx;
    const cscm_store *St = ctx->St;
    const cscm_view *V = ctx->V;
    int64_t i0 = blk * 64;
    int64_t i1 = (i0 + 64 < ctx->nw) ? (i0 + 64) : ctx->nw;
    uint64_t m_or = 0ULL;
    cscm_row_lut lut = {0};

    for (int64_t i = i0; i < i1; i++) {
        int64_t ro = ctx->w0 + i;
        int64_t sr = cscm_view_stored_row(St, V, ro);
        ctx->win_buf[i] = cscm_rec_open_mask(St, sr, V->want_mask, &ctx->win_R[i]);
        uint64_t mk = ctx->win_R[i].seg_mask & V->want_mask;
        m_or |= mk;
        if (!mk || V->eval_mode == CSCM_EVAL_RAW) {
            ctx->win_w1[i] = 1.0;
        } else {
            cscm_lut_init(&lut, V, ro);
            ctx->win_w1[i] = cscm_lut_eval_row(&lut, V, 1u);
        }
    }
    ctx->blk_masks[blk] = m_or;
}

#define CSCM_RMM_SEG_CAP 4096u

typedef struct {
    int32_t s;
    int32_t needs_lock;
    int64_t i0;
    int64_t i1;
} cscm_rmm_task;

typedef struct {
    const cscm_store *St;
    const cscm_view *V;
    int dtype_tag;
    int k0;
    int kt;
    int64_t w0;
    const cscm_rec *win_R;
    const uint8_t *const *win_buf;
    const double *win_w1;
    const void *U_mat;
    int64_t ldu;
    void *Z;
    int64_t ldz;
    const cscm_rmm_task *tasks;
    cscm_mutex *seg_mu;
} cscm_rmm_seg_ctx;

static inline uint32_t cscm_seg_ro(const uint8_t *buf, const cscm_rec *R, int s, uint32_t U,
                                   uint32_t *ids, cscm_scratch *sc, size_t *vpos) {
    cscm_rec Rloc;
    Rloc.seg_mask = R->seg_mask;
    Rloc.corrupt = R->corrupt;
    Rloc.seg[s] = R->seg[s];
    Rloc.seg_end[s] = R->seg_end[s];
    Rloc.m[s] = R->m[s];
    Rloc.tag[s] = R->tag[s];
    return cscm_seg(buf, &Rloc, s, U, ids, NULL, sc, vpos);
}

static void cscm_rmm_seg_item(void *vctx, int64_t tid, cscm_scratch *sc) {
    cscm_rmm_seg_ctx *ctx = (cscm_rmm_seg_ctx *)vctx;
    const cscm_store *St = ctx->St;
    const cscm_view *V = ctx->V;
    const cscm_rmm_task *tk = &ctx->tasks[tid];
    const int s = tk->s;
    const int64_t i0 = tk->i0, i1 = tk->i1;
    if (i0 >= i1) return;

    const int kt = ctx->kt;
    const int k0 = ctx->k0;
    const uint32_t glo = (uint32_t)St->L.seg_lo[s];
    const uint32_t U = cscm_seg_u(St, s);
    const int seg_all = V->col_of_stored ? V->seg_all[s] : 1;
    const size_t elem_sz = (ctx->dtype_tag == CSCM_OK_F32) ? 4u : 8u;
    const int use_zseg = (U <= CSCM_RMM_SEG_CAP) && (tk->needs_lock || (uint32_t)(i1 - i0) >= (U >> 3));

    void *u_w1_buf = sc->extra;
    void *Z_seg = (char *)sc->extra + 512u;
    if (use_zseg) memset(Z_seg, 0, (size_t)U * (size_t)kt * elem_sz);

    cscm_row_lut lut = {0};
    int64_t lut_ro = -1;
    uint32_t vv[64];

    if (ctx->dtype_tag == CSCM_OK_F32) {
        float *u_w1 = (float *)u_w1_buf;
        if (use_zseg) {
            float *Zf = (float *)Z_seg;
            for (int64_t i = i0; i < i1; i++) {
                if (!((ctx->win_R[i].seg_mask >> s) & 1ULL)) continue;
                int64_t ro = ctx->w0 + i;
                size_t vpos = 0u;
                uint32_t m = cscm_seg_ro(ctx->win_buf[i], &ctx->win_R[i], s, U, sc->ids, sc, &vpos);
                if (!m) continue;
                cscm_vh H;
                cscm_vhdr(ctx->win_buf[i], vpos, ctx->win_R[i].seg_end[s], m, &H);

                const float *ur = (const float *)ctx->U_mat + ro * ctx->ldu + k0;
                float w1f = (float)ctx->win_w1[i];
                for (int k = 0; k < kt; k++) u_w1[k] = ur[k] * w1f;

                if (H.all_ones) {
                    if (seg_all) {
                        for (uint32_t j = 0; j < m; j++) {
                            float *zr = Zf + (size_t)sc->ids[j] * (size_t)kt;
                            for (int k = 0; k < kt; k++) zr[k] += u_w1[k];
                        }
                    } else {
                        for (uint32_t j = 0; j < m; j++) {
                            uint32_t idj = sc->ids[j];
                            if (V->col_of_stored[glo + idj] < 0) continue;
                            float *zr = Zf + (size_t)idj * (size_t)kt;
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
                                float *zr = Zf + (size_t)id[j] * (size_t)kt;
                                for (int k = 0; k < kt; k++) zr[k] += u_w1[k];
                            }
                        } else {
                            for (unsigned j = 0; j < e; j++) {
                                uint32_t idj = id[j];
                                if (V->col_of_stored[glo + idj] < 0) continue;
                                float *zr = Zf + (size_t)idj * (size_t)kt;
                                for (int k = 0; k < kt; k++) zr[k] += u_w1[k];
                            }
                        }
                    } else {
                        uint64_t eq = (~gt1) & cscm_lowmask(e);
                        if (seg_all) {
                            for (; eq; eq &= eq - 1ULL) {
                                float *zr = Zf + (size_t)id[(unsigned)ctz64(eq)] * (size_t)kt;
                                for (int k = 0; k < kt; k++) zr[k] += u_w1[k];
                            }
                        } else {
                            for (; eq; eq &= eq - 1ULL) {
                                uint32_t idu = id[(unsigned)ctz64(eq)];
                                if (V->col_of_stored[glo + idu] < 0) continue;
                                float *zr = Zf + (size_t)idu * (size_t)kt;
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
                            float wv = (V->eval_mode == CSCM_EVAL_RAW)
                                           ? (float)vv[u]
                                           : (float)cscm_lut_eval_row(&lut, V, vv[u]);
                            float *zr = Zf + (size_t)idu * (size_t)kt;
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
                float cmf = V->c_post ? (float)V->c_post_st[sid] : 1.0f;
                float *dst = (float *)ctx->Z + (int64_t)co * ctx->ldz + k0;
                const float *src = Zf + (size_t)id * (size_t)kt;
                for (int k = 0; k < kt; k++) dst[k] += src[k] * cmf;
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

                const float *ur = (const float *)ctx->U_mat + ro * ctx->ldu + k0;
                float w1f = (float)ctx->win_w1[i];
                for (int k = 0; k < kt; k++) u_w1[k] = ur[k] * w1f;

                if (H.all_ones) {
                    for (uint32_t j = 0; j < m; j++) {
                        int32_t sid = (int32_t)(glo + sc->ids[j]);
                        int32_t co = V->col_of_stored ? V->col_of_stored[sid] : St->L.src_of_stored[sid];
                        if (co < 0) continue;
                        float cmf = V->c_post ? (float)V->c_post_st[sid] : 1.0f;
                        float *dst = (float *)ctx->Z + (int64_t)co * ctx->ldz + k0;
                        for (int k = 0; k < kt; k++) dst[k] += u_w1[k] * cmf;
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
                            float cmf = V->c_post ? (float)V->c_post_st[sid] : 1.0f;
                            float *dst = (float *)ctx->Z + (int64_t)co * ctx->ldz + k0;
                            for (int k = 0; k < kt; k++) dst[k] += u_w1[k] * cmf;
                        }
                    } else {
                        uint64_t eq = (~gt1) & cscm_lowmask(e);
                        for (; eq; eq &= eq - 1ULL) {
                            int32_t sid = (int32_t)(glo + id[(unsigned)ctz64(eq)]);
                            int32_t co = V->col_of_stored ? V->col_of_stored[sid] : St->L.src_of_stored[sid];
                            if (co < 0) continue;
                            float cmf = V->c_post ? (float)V->c_post_st[sid] : 1.0f;
                            float *dst = (float *)ctx->Z + (int64_t)co * ctx->ldz + k0;
                            for (int k = 0; k < kt; k++) dst[k] += u_w1[k] * cmf;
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
                            float wv = (V->eval_mode == CSCM_EVAL_RAW)
                                           ? (float)vv[u]
                                           : (float)cscm_lut_eval_row(&lut, V, vv[u]);
                            if (V->c_post) wv *= (float)V->c_post_st[sid];
                            float *dst = (float *)ctx->Z + (int64_t)co * ctx->ldz + k0;
                            for (int k = 0; k < kt; k++) dst[k] += wv * ur[k];
                        }
                    }
                }
                if (cscm_job_stop_often(sc)) return;
            }
        }
    } else {
        double *u_w1 = (double *)u_w1_buf;
        if (use_zseg) {
            double *Zd = (double *)Z_seg;
            for (int64_t i = i0; i < i1; i++) {
                if (!((ctx->win_R[i].seg_mask >> s) & 1ULL)) continue;
                int64_t ro = ctx->w0 + i;
                size_t vpos = 0u;
                uint32_t m = cscm_seg_ro(ctx->win_buf[i], &ctx->win_R[i], s, U, sc->ids, sc, &vpos);
                if (!m) continue;
                cscm_vh H;
                cscm_vhdr(ctx->win_buf[i], vpos, ctx->win_R[i].seg_end[s], m, &H);

                const double *ur = (const double *)ctx->U_mat + ro * ctx->ldu + k0;
                double w1d = ctx->win_w1[i];
                for (int k = 0; k < kt; k++) u_w1[k] = ur[k] * w1d;

                if (H.all_ones) {
                    if (seg_all) {
                        for (uint32_t j = 0; j < m; j++) {
                            double *zr = Zd + (size_t)sc->ids[j] * (size_t)kt;
                            for (int k = 0; k < kt; k++) zr[k] += u_w1[k];
                        }
                    } else {
                        for (uint32_t j = 0; j < m; j++) {
                            uint32_t idj = sc->ids[j];
                            if (V->col_of_stored[glo + idj] < 0) continue;
                            double *zr = Zd + (size_t)idj * (size_t)kt;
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
                                double *zr = Zd + (size_t)id[j] * (size_t)kt;
                                for (int k = 0; k < kt; k++) zr[k] += u_w1[k];
                            }
                        } else {
                            for (unsigned j = 0; j < e; j++) {
                                uint32_t idj = id[j];
                                if (V->col_of_stored[glo + idj] < 0) continue;
                                double *zr = Zd + (size_t)idj * (size_t)kt;
                                for (int k = 0; k < kt; k++) zr[k] += u_w1[k];
                            }
                        }
                    } else {
                        uint64_t eq = (~gt1) & cscm_lowmask(e);
                        if (seg_all) {
                            for (; eq; eq &= eq - 1ULL) {
                                double *zr = Zd + (size_t)id[(unsigned)ctz64(eq)] * (size_t)kt;
                                for (int k = 0; k < kt; k++) zr[k] += u_w1[k];
                            }
                        } else {
                            for (; eq; eq &= eq - 1ULL) {
                                uint32_t idu = id[(unsigned)ctz64(eq)];
                                if (V->col_of_stored[glo + idu] < 0) continue;
                                double *zr = Zd + (size_t)idu * (size_t)kt;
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
                            double wv = (V->eval_mode == CSCM_EVAL_RAW)
                                            ? (double)vv[u]
                                            : cscm_lut_eval_row(&lut, V, vv[u]);
                            double *zr = Zd + (size_t)idu * (size_t)kt;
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
                double cm = V->c_post ? V->c_post_st[sid] : 1.0;
                double *dst = (double *)ctx->Z + (int64_t)co * ctx->ldz + k0;
                const double *src = Zd + (size_t)id * (size_t)kt;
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

                const double *ur = (const double *)ctx->U_mat + ro * ctx->ldu + k0;
                double w1d = ctx->win_w1[i];
                for (int k = 0; k < kt; k++) u_w1[k] = ur[k] * w1d;

                if (H.all_ones) {
                    for (uint32_t j = 0; j < m; j++) {
                        int32_t sid = (int32_t)(glo + sc->ids[j]);
                        int32_t co = V->col_of_stored ? V->col_of_stored[sid] : St->L.src_of_stored[sid];
                        if (co < 0) continue;
                        double cm = V->c_post ? V->c_post_st[sid] : 1.0;
                        double *dst = (double *)ctx->Z + (int64_t)co * ctx->ldz + k0;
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
                            double cm = V->c_post ? V->c_post_st[sid] : 1.0;
                            double *dst = (double *)ctx->Z + (int64_t)co * ctx->ldz + k0;
                            for (int k = 0; k < kt; k++) dst[k] += u_w1[k] * cm;
                        }
                    } else {
                        uint64_t eq = (~gt1) & cscm_lowmask(e);
                        for (; eq; eq &= eq - 1ULL) {
                            int32_t sid = (int32_t)(glo + id[(unsigned)ctz64(eq)]);
                            int32_t co = V->col_of_stored ? V->col_of_stored[sid] : St->L.src_of_stored[sid];
                            if (co < 0) continue;
                            double cm = V->c_post ? V->c_post_st[sid] : 1.0;
                            double *dst = (double *)ctx->Z + (int64_t)co * ctx->ldz + k0;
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
                            double wv = (V->eval_mode == CSCM_EVAL_RAW)
                                            ? (double)vv[u]
                                            : cscm_lut_eval_row(&lut, V, vv[u]);
                            if (V->c_post) wv *= V->c_post_st[sid];
                            double *dst = (double *)ctx->Z + (int64_t)co * ctx->ldz + k0;
                            for (int k = 0; k < kt; k++) dst[k] += wv * ur[k];
                        }
                    }
                }
                if (cscm_job_stop_often(sc)) return;
            }
        }
    }
}

static int cscm_rmatmul(
    const cscm_store *St, const cscm_view *V,
    const void *U_mat, int64_t ldu, int ncols, int dtype_tag, int nthreads,
    void *Z, int64_t ldz
) {
    const int64_t M = V->n_out_rows;
    const int64_t K_cols = V->n_out_cols;
    if (K_cols <= 0 || ncols <= 0) return CSCM_OK;
    size_t elem_sz = (dtype_tag == CSCM_OK_F32) ? 4u : 8u;
    for (int64_t c = 0; c < K_cols; c++) memset((char *)Z + (size_t)(c * ldz) * elem_sz, 0, elem_sz * (size_t)ncols);
    if (M == 0 || St->total_nnz == 0ULL || V->want_mask == 0ULL) return CSCM_OK;

    int fast_gt1 = (!V->has_dup_cols &&
                    V->eval_mode != CSCM_EVAL_INLINE &&
                    (dtype_tag == CSCM_OK_F32 || dtype_tag == CSCM_OK_F64) &&
                    (V->vt == CSCM_VT_F64 || V->vt == CSCM_VT_INT || (V->vt == CSCM_VT_F32 && !V->c_post)));

    int nt = nthreads < 1 ? 1 : (nthreads > CSCM_MAXT ? CSCM_MAXT : nthreads);

    if (fast_gt1) {
        /* Windowed single-pass segment-owned `rSpMM`: decodes store 1x for all `ncols <= 64` regardless of `G`! */
        const int64_t W_ROWS = 4096;
        int64_t nw_cap = (M < W_ROWS) ? M : W_ROWS;
        int kt_max = (ncols <= 64) ? ncols : 64;
        uint32_t U_buf = (St->max_seg_u < CSCM_RMM_SEG_CAP) ? St->max_seg_u : CSCM_RMM_SEG_CAP;

        cscm_rec *win_R = (cscm_rec *)malloc(sizeof(cscm_rec) * (size_t)nw_cap);
        const uint8_t **win_buf = (const uint8_t **)malloc(sizeof(const uint8_t *) * (size_t)nw_cap);
        double *win_w1 = (double *)malloc(sizeof(double) * (size_t)nw_cap);
        int max_p = (nt <= 32) ? nt : 32;
        if (max_p < 1) max_p = 1;
        cscm_rmm_task *tasks = (cscm_rmm_task *)malloc(sizeof(cscm_rmm_task) * (size_t)(CSCM_MAX_SEG * max_p));
        if (!win_R || !win_buf || !win_w1 || !tasks) {
            free(win_R); free((void *)win_buf); free(win_w1); free(tasks);
            return CSCM_ENOMEM;
        }

        cscm_mutex seg_mu[CSCM_MAX_SEG];
        for (int s = 0; s < CSCM_MAX_SEG; s++) mutex_init(&seg_mu[s]);
        uint64_t blk_masks[64];

        cscm_scratch_spec seg_spec = {
            cscm_seg_buf_len(St),
            512u + (size_t)U_buf * (size_t)kt_max * elem_sz + 64u
        };

        int rc = CSCM_OK;
        for (int64_t w0 = 0; w0 < M; w0 += W_ROWS) {
            int64_t nw = (M - w0 < W_ROWS) ? (M - w0) : W_ROWS;
            int64_t n_open_blks = (nw + 63) / 64;
            int nt_open = ((int64_t)nt < n_open_blks) ? nt : (int)n_open_blks;
            if (nt_open < 1) nt_open = 1;

            cscm_rmm_open_ctx octx = {St, V, w0, nw, win_R, win_buf, win_w1, blk_masks};
            rc = cscm_parallel_for(n_open_blks, nt_open, cscm_rmm_open_item, &octx, NULL);
            if (rc != CSCM_OK) break;

            uint64_t win_mask = 0ULL;
            for (int64_t b = 0; b < n_open_blks; b++) win_mask |= blk_masks[b];
            if (!win_mask) continue;

            int n_act = popcount64(win_mask);
            int P_base = 1;
            if (nw >= 256 && nt > 1) {
                P_base = (nt * 3 + n_act - 1) / n_act;
                if (P_base < 1) P_base = 1;
                if (P_base > max_p) P_base = max_p;
                if ((int64_t)P_base > nw / 128) P_base = (int)(nw / 128);
                if (P_base < 1) P_base = 1;
            }

            int64_t n_tasks = 0;
            for (uint64_t mk = win_mask; mk; mk &= mk - 1ULL) {
                int s = ctz64(mk);
                uint32_t U = cscm_seg_u(St, s);
                int Ps = (U <= CSCM_RMM_SEG_CAP) ? P_base : 1;
                int64_t chunk = (nw + Ps - 1) / Ps;
                for (int p = 0; p < Ps; p++) {
                    int64_t i0 = (int64_t)p * chunk;
                    int64_t i1 = (i0 + chunk < nw) ? (i0 + chunk) : nw;
                    if (i0 >= i1) break;
                    tasks[n_tasks].s = s;
                    tasks[n_tasks].needs_lock = (Ps > 1) ? 1 : 0;
                    tasks[n_tasks].i0 = i0;
                    tasks[n_tasks].i1 = i1;
                    n_tasks++;
                }
            }

            int nt_seg = ((int64_t)nt < n_tasks) ? nt : (int)n_tasks;
            if (nt_seg < 1) nt_seg = 1;

            for (int k0 = 0; k0 < ncols; k0 += kt_max) {
                int kt = (ncols - k0 < kt_max) ? (ncols - k0) : kt_max;
                cscm_rmm_seg_ctx sctx = {
                    St, V, dtype_tag, k0, kt, w0,
                    win_R, win_buf, win_w1,
                    U_mat, ldu, Z, ldz,
                    tasks, seg_mu
                };
                rc = cscm_parallel_for(n_tasks, nt_seg, cscm_rmm_seg_item, &sctx, &seg_spec);
                if (rc != CSCM_OK) break;
            }
            if (rc != CSCM_OK) break;
        }

        free(win_R);
        free((void *)win_buf);
        free(win_w1);
        free(tasks);
        return rc;
    }

    int n_slots = nt + 2;
    int64_t slot_rows = fast_gt1 ? (int64_t)St->L.G : K_cols;
    if (slot_rows < 1) slot_rows = 1;

    /* Choose column-panel width `kt_max` so `n_slots * slot_rows * kt_max * elem_sz <= 48 MiB` */
    size_t bytes_per_col = (size_t)n_slots * (size_t)slot_rows * elem_sz;
    int kt_max = (bytes_per_col > 0u) ? (int)(((size_t)48 << 20) / bytes_per_col) : ncols;
    if (kt_max < 1) kt_max = 1;
    if (kt_max > ncols) kt_max = ncols;

    void *slot_Z = malloc(bytes_per_col * (size_t)kt_max);
    if (!slot_Z) return CSCM_ENOMEM;

    int64_t block_rows = 1024;
    if (M / block_rows < (int64_t)nt * 2) {
        block_rows = M / ((int64_t)nt * 4);
        if (block_rows < 64) block_rows = 64;
    }
    int64_t n_blocks = (M + block_rows - 1) / block_rows;

    int rc = CSCM_OK;
    for (int k0 = 0; k0 < ncols; k0 += kt_max) {
        int kt = (ncols - k0 < kt_max) ? (ncols - k0) : kt_max;
        memset(slot_Z, 0, bytes_per_col * (size_t)kt);

        cscm_rmatmul_ctx ctx;
        memset(&ctx, 0, sizeof(ctx));
        ctx.St = St;
        ctx.V = V;
        ctx.dtype_tag = dtype_tag;
        ctx.k0 = k0;
        ctx.kt = kt;
        ctx.fast_gt1 = fast_gt1;
        ctx.U_mat = U_mat;
        ctx.ldu = ldu;
        ctx.n_slots = n_slots;
        ctx.slot_rows = slot_rows;
        ctx.slot_Z = slot_Z;
        ctx.block_rows = block_rows;

        cscm_scratch_spec spec = {cscm_seg_buf_len(St), fast_gt1 ? ((size_t)kt * elem_sz + 64u) : 0u};
        rc = cscm_parallel_for(n_blocks, nt, cscm_rmatmul_item, &ctx, &spec);
        if (rc != CSCM_OK) break;

        /* Reduce across slots & scatter/scale to `Z[:, k0 .. k0 + kt)` */
        if (fast_gt1) {
            const int32_t G = St->L.G;
            for (int32_t sid = 0; sid < G; sid++) {
                int32_t co = V->col_of_stored ? V->col_of_stored[sid] : St->L.src_of_stored[sid];
                if (co < 0) continue;
                double cm = V->c_post ? V->c_post_st[sid] : 1.0;
                if (dtype_tag == CSCM_OK_F32) {
                    float *dst = (float *)Z + (int64_t)co * ldz + k0;
                    float cmf = (float)cm;
                    for (int s = 0; s < n_slots; s++) {
                        const float *src = (const float *)slot_Z + ((size_t)s * (size_t)slot_rows + (size_t)sid) * (size_t)kt;
                        for (int k = 0; k < kt; k++) dst[k] += src[k] * cmf;
                    }
                } else {
                    double *dst = (double *)Z + (int64_t)co * ldz + k0;
                    for (int s = 0; s < n_slots; s++) {
                        const double *src = (const double *)slot_Z + ((size_t)s * (size_t)slot_rows + (size_t)sid) * (size_t)kt;
                        for (int k = 0; k < kt; k++) dst[k] += src[k] * cm;
                    }
                }
            }
        } else {
            for (int64_t co = 0; co < K_cols; co++) {
                if (dtype_tag == CSCM_OK_I64) {
                    int64_t *dst = (int64_t *)Z + co * ldz + k0;
                    for (int s = 0; s < n_slots; s++) {
                        const int64_t *src = (const int64_t *)slot_Z + ((size_t)s * (size_t)slot_rows + (size_t)co) * (size_t)kt;
                        for (int k = 0; k < kt; k++) dst[k] += src[k];
                    }
                } else if (dtype_tag == CSCM_OK_F32) {
                    float *dst = (float *)Z + co * ldz + k0;
                    for (int s = 0; s < n_slots; s++) {
                        const float *src = (const float *)slot_Z + ((size_t)s * (size_t)slot_rows + (size_t)co) * (size_t)kt;
                        for (int k = 0; k < kt; k++) dst[k] += src[k];
                    }
                } else {
                    double *dst = (double *)Z + co * ldz + k0;
                    for (int s = 0; s < n_slots; s++) {
                        const double *src = (const double *)slot_Z + ((size_t)s * (size_t)slot_rows + (size_t)co) * (size_t)kt;
                        for (int k = 0; k < kt; k++) dst[k] += src[k];
                    }
                }
            }
        }
    }

    free(slot_Z);
    return rc;
}

/* ---------------------------------------------------------------- 6. CSR Conversion (`cscm_to_csr`) */

typedef struct {
    int32_t co;
    uint32_t raw_u;
    double val_d;
} cscm_csr_ent;

static void cscm_csr_radix_sort(cscm_csr_ent *a, cscm_csr_ent *tmp, size_t n) {
    cscm_csr_ent *src = a, *dst = tmp;
    for (int p = 0; p < 4; p++) {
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
        cscm_csr_ent *sw = src; src = dst; dst = sw;
    }
    if (src != a) memcpy(a, src, sizeof(cscm_csr_ent) * n);
}

typedef struct {
    const cscm_store *St;
    const cscm_view *V;
    int nz_only;
    int mono_chain;
    int64_t block_rows;
    int64_t *row_cnt; /* [n_out_rows] */
} cscm_csr_cnt_ctx;

static int cscm_is_pos_monotone_chain(const cscm_view *V) {
    if (V->eval_mode != CSCM_EVAL_LUT16 || V->c_post != NULL) return 0;
    for (int32_t i = 0; i < V->nops; i++) {
        int32_t c = V->op_codes[i];
        double a = V->op_args[i];
        switch (c) {
        case CSCM_OP_ROWMUL:
            if (!V->op_vecs[i]) return 0;
            break;
        case CSCM_OP_MUL:
        case CSCM_OP_POW:
            if (!(a > 0.0)) return 0;
            break;
        case CSCM_OP_LOG1P:
        case CSCM_OP_EXPM1:
        case CSCM_OP_SQRT:
        case CSCM_OP_ASINH:
        case CSCM_OP_ABS:
            break;
        default:
            return 0;
        }
    }
    return 1;
}

static inline int cscm_row_is_strictly_nonzero(const cscm_view *V, cscm_row_lut *lut, int64_t ro) {
    if (V->r_post && !(V->r_post[ro] != 0.0)) return 0;
    for (int32_t i = 0; i < V->nops; i++) {
        if (V->op_codes[i] == CSCM_OP_ROWMUL && !(V->op_vecs[i][ro] > 0.0)) return 0;
    }
    return cscm_lut_eval_row(lut, V, 1u) != 0.0;
}

static void cscm_csr_cnt_item(void *vctx, int64_t blk, cscm_scratch *sc) {
    cscm_csr_cnt_ctx *ctx = (cscm_csr_cnt_ctx *)vctx;
    const cscm_store *St = ctx->St;
    const cscm_view *V = ctx->V;
    const int64_t r0 = blk * ctx->block_rows;
    const int64_t r1 = (r0 + ctx->block_rows < V->n_out_rows) ? (r0 + ctx->block_rows) : V->n_out_rows;
    cscm_row_lut lut = {0};

    for (int64_t ro = r0; ro < r1; ro++) {
        int64_t sr = cscm_view_stored_row(St, V, ro);
        if (!ctx->nz_only && !V->col_of_stored) {
            ctx->row_cnt[ro] = (int64_t)St->cell_nnz[sr];
            continue;
        }
        if (ctx->nz_only && V->eval_mode == CSCM_EVAL_LUT16) cscm_lut_init(&lut, V, ro);
        int row_nz = (!ctx->nz_only) || (ctx->mono_chain && cscm_row_is_strictly_nonzero(V, &lut, ro));
        if (row_nz && !V->col_of_stored) {
            ctx->row_cnt[ro] = (int64_t)St->cell_nnz[sr];
            continue;
        }
        cscm_rec R;
        const uint8_t *buf = cscm_rec_open_mask(St, sr, V->want_mask, &R);
        uint64_t mk = R.seg_mask & V->want_mask;
        int64_t cnt = 0;

        for (; mk; mk &= mk - 1ULL) {
            int s = ctz64(mk);
            if (row_nz && !V->has_dup_cols && (V->col_of_stored == NULL || V->seg_all[s])) {
                cnt += (int64_t)R.m[s];
                continue;
            }
            uint32_t glo = (uint32_t)St->L.seg_lo[s];
            uint32_t U = cscm_seg_u(St, s);
            uint32_t m = cscm_seg(buf, &R, s, U, sc->ids, (!row_nz) ? sc->vals : NULL, sc, NULL);
            for (uint32_t j = 0; j < m; j++) {
                int32_t sid = (int32_t)(glo + sc->ids[j]);
                if (!V->col_of_stored) {
                    int32_t co = St->L.src_of_stored[sid];
                    double v = cscm_eval_entry(V, &lut, ro, co, sid, sc->vals[j]);
                    if (v != 0.0) cnt++;
                } else if (!V->has_dup_cols) {
                    int32_t co = V->col_of_stored[sid];
                    if (co < 0) continue;
                    if (row_nz || cscm_eval_entry(V, &lut, ro, co, sid, sc->vals[j]) != 0.0) cnt++;
                } else {
                    int64_t d0 = V->col_dup_ptr[sid], d1 = V->col_dup_ptr[sid + 1];
                    if (row_nz) {
                        cnt += (d1 - d0);
                    } else {
                        for (int64_t d = d0; d < d1; d++) {
                            int32_t co = V->col_dup_out[d];
                            if (cscm_eval_entry(V, &lut, ro, co, sid, sc->vals[j]) != 0.0) cnt++;
                        }
                    }
                }
            }
        }
        ctx->row_cnt[ro] = cnt;
        if (cscm_job_stop_often(sc)) return;
    }
}

typedef struct {
    const cscm_store *St;
    const cscm_view *V;
    int nz_only;
    const int64_t *indptr;
    void *out_indices;
    int idx_i64;
    void *out_data;
    int out_kind;
    int64_t block_rows;
    atomic_i32 err;
} cscm_csr_fill_ctx;

static void cscm_csr_fill_item(void *vctx, int64_t blk, cscm_scratch *sc) {
    cscm_csr_fill_ctx *ctx = (cscm_csr_fill_ctx *)vctx;
    if (atomic_get32(&ctx->err)) return;
    const cscm_store *St = ctx->St;
    const cscm_view *V = ctx->V;
    const int is_raw = (V->eval_mode == CSCM_EVAL_RAW);
    const int64_t r0 = blk * ctx->block_rows;
    const int64_t r1 = (r0 + ctx->block_rows < V->n_out_rows) ? (r0 + ctx->block_rows) : V->n_out_rows;

    cscm_csr_ent *ebuf = NULL;
    cscm_csr_ent *etmp = NULL;
    size_t ecap = 0u;
    size_t tcap = 0u;
    cscm_row_lut lut = {0};

    for (int64_t ro = r0; ro < r1; ro++) {
        int64_t p0 = ctx->indptr[ro];
        int64_t p1 = ctx->indptr[ro + 1];
        size_t need = (size_t)(p1 - p0);
        if (need == 0u) continue;
        if (need > ecap) {
            size_t nc = need + (need >> 1) + 64u;
            cscm_csr_ent *nb = (cscm_csr_ent *)realloc(ebuf, sizeof(cscm_csr_ent) * nc);
            if (!nb) { atomic_claim32(&ctx->err, CSCM_ENOMEM); break; }
            ebuf = nb;
            ecap = nc;
        }

        int64_t sr = cscm_view_stored_row(St, V, ro);
        if (V->eval_mode == CSCM_EVAL_LUT16) cscm_lut_init(&lut, V, ro);
        cscm_rec R;
        const uint8_t *buf = cscm_rec_open_mask(St, sr, V->want_mask, &R);
        uint64_t mk = R.seg_mask & V->want_mask;

        size_t cnt = 0u, raw_emitted = 0u;
        int sorted = 1;
        int32_t prev_co = -1;

        for (; mk; mk &= mk - 1ULL) {
            int s = ctz64(mk);
            uint32_t glo = (uint32_t)St->L.seg_lo[s];
            uint32_t U = cscm_seg_u(St, s);
            uint32_t m = cscm_seg(buf, &R, s, U, sc->ids, sc->vals, sc, NULL);
            for (uint32_t j = 0; j < m; j++) {
                int32_t sid = (int32_t)(glo + sc->ids[j]);
                uint32_t rx = sc->vals[j];
                if (!V->col_of_stored) {
                    int32_t co = St->L.src_of_stored[sid];
                    if (is_raw) {
                        if (co <= prev_co) sorted = 0;
                        prev_co = co;
                        raw_emitted++;
                        if (cnt < need) { ebuf[cnt].co = co; ebuf[cnt].raw_u = rx; cnt++; }
                    } else {
                        double vd = cscm_eval_entry(V, &lut, ro, co, sid, rx);
                        if (ctx->nz_only && vd == 0.0) continue;
                        if (co <= prev_co) sorted = 0;
                        prev_co = co;
                        raw_emitted++;
                        if (cnt < need) { ebuf[cnt].co = co; ebuf[cnt].val_d = vd; cnt++; }
                    }
                } else if (!V->has_dup_cols) {
                    int32_t co = V->col_of_stored[sid];
                    if (co < 0) continue;
                    if (is_raw) {
                        if (co <= prev_co) sorted = 0;
                        prev_co = co;
                        raw_emitted++;
                        if (cnt < need) { ebuf[cnt].co = co; ebuf[cnt].raw_u = rx; cnt++; }
                    } else {
                        double vd = cscm_eval_entry(V, &lut, ro, co, sid, rx);
                        if (ctx->nz_only && vd == 0.0) continue;
                        if (co <= prev_co) sorted = 0;
                        prev_co = co;
                        raw_emitted++;
                        if (cnt < need) { ebuf[cnt].co = co; ebuf[cnt].val_d = vd; cnt++; }
                    }
                } else {
                    int64_t d0 = V->col_dup_ptr[sid], d1 = V->col_dup_ptr[sid + 1];
                    for (int64_t d = d0; d < d1; d++) {
                        int32_t co = V->col_dup_out[d];
                        if (is_raw) {
                            if (co <= prev_co) sorted = 0;
                            prev_co = co;
                            raw_emitted++;
                            if (cnt < need) { ebuf[cnt].co = co; ebuf[cnt].raw_u = rx; cnt++; }
                        } else {
                            double vd = cscm_eval_entry(V, &lut, ro, co, sid, rx);
                            if (ctx->nz_only && vd == 0.0) continue;
                            if (co <= prev_co) sorted = 0;
                            prev_co = co;
                            raw_emitted++;
                            if (cnt < need) { ebuf[cnt].co = co; ebuf[cnt].val_d = vd; cnt++; }
                        }
                    }
                }
            }
        }
        if (R.corrupt || raw_emitted != need) {
            for (size_t z = cnt; z < need; z++) { ebuf[z].co = 0; ebuf[z].raw_u = 0u; ebuf[z].val_d = 0.0; }
            cnt = need;
            atomic_claim32(&ctx->err, CSCM_ECORRUPT);
        }

        if (!sorted && cnt > 1u) {
            if (cnt <= 32u) {
                for (size_t i = 1u; i < cnt; i++) {
                    cscm_csr_ent x = ebuf[i];
                    size_t j = i;
                    while (j > 0u && ebuf[j - 1u].co > x.co) { ebuf[j] = ebuf[j - 1u]; j--; }
                    ebuf[j] = x;
                }
            } else {
                if (cnt > tcap) {
                    size_t nc = cnt + (cnt >> 1) + 64u;
                    cscm_csr_ent *nt = (cscm_csr_ent *)realloc(etmp, sizeof(cscm_csr_ent) * nc);
                    if (!nt) { atomic_claim32(&ctx->err, CSCM_ENOMEM); break; }
                    etmp = nt;
                    tcap = nc;
                }
                cscm_csr_radix_sort(ebuf, etmp, cnt);
            }
        }

        if (ctx->idx_i64) {
            int64_t *oi = (int64_t *)ctx->out_indices + p0;
            for (size_t i = 0u; i < cnt; i++) oi[i] = (int64_t)ebuf[i].co;
        } else {
            int32_t *oi = (int32_t *)ctx->out_indices + p0;
            for (size_t i = 0u; i < cnt; i++) oi[i] = ebuf[i].co;
        }
        if (is_raw) {
            for (size_t i = 0u; i < cnt; i++) cscm_write_u32(ctx->out_data, ctx->out_kind, p0 + (int64_t)i, ebuf[i].raw_u);
        } else {
            for (size_t i = 0u; i < cnt; i++) cscm_write_val(ctx->out_data, ctx->out_kind, p0 + (int64_t)i, ebuf[i].val_d);
        }
        if (cscm_job_stop_often(sc)) break;
    }

    free(etmp);
    free(ebuf);
}

static int cscm_to_csr_indptr(
    const cscm_store *St, const cscm_view *V, int nz_only, int nthreads, int64_t *out_indptr
) {
    const int64_t N_out = V->n_out_rows;
    out_indptr[0] = 0;
    if (N_out == 0) return CSCM_OK;
    if (V->n_out_cols == 0 || St->total_nnz == 0ULL || V->want_mask == 0ULL) {
        memset(out_indptr, 0, sizeof(int64_t) * ((size_t)N_out + 1u));
        return CSCM_OK;
    }
    if (!nz_only && !V->col_of_stored) {
        int64_t acc = 0;
        for (int64_t ro = 0; ro < N_out; ro++) {
            int64_t sr = cscm_view_stored_row(St, V, ro);
            acc += (int64_t)St->cell_nnz[sr];
            out_indptr[ro + 1] = acc;
        }
        return CSCM_OK;
    }
    int mono_chain = nz_only ? cscm_is_pos_monotone_chain(V) : 0;
    if (mono_chain && !V->col_of_stored && N_out <= 4096) {
        cscm_row_lut lut = {0};
        int64_t acc = 0;
        int all_fast = 1;
        for (int64_t ro = 0; ro < N_out; ro++) {
            cscm_lut_init(&lut, V, ro);
            if (!cscm_row_is_strictly_nonzero(V, &lut, ro)) { all_fast = 0; break; }
            int64_t sr = cscm_view_stored_row(St, V, ro);
            acc += (int64_t)St->cell_nnz[sr];
            out_indptr[ro + 1] = acc;
        }
        if (all_fast) return CSCM_OK;
    }
    int nt = nthreads < 1 ? 1 : (nthreads > CSCM_MAXT ? CSCM_MAXT : nthreads);
    int64_t block_rows = 1024;
    if (N_out / block_rows < (int64_t)nt * 2) {
        block_rows = N_out / ((int64_t)nt * 2);
        if (block_rows < 16) block_rows = 16;
    }
    int64_t n_blocks = (N_out + block_rows - 1) / block_rows;
    if ((int64_t)nt > n_blocks) nt = (int)(n_blocks > 0 ? n_blocks : 1);
    cscm_csr_cnt_ctx ctx = {St, V, nz_only, mono_chain, block_rows, out_indptr + 1};
    cscm_scratch_spec spec = {cscm_seg_buf_len(St), 0u};
    int rc = cscm_parallel_for(n_blocks, nt, cscm_csr_cnt_item, &ctx, &spec);
    if (rc != CSCM_OK) return rc;
    for (int64_t ro = 0; ro < N_out; ro++) out_indptr[ro + 1] += out_indptr[ro];
    return CSCM_OK;
}

static int cscm_to_csr_fill(
    const cscm_store *St, const cscm_view *V, int nz_only,
    const int64_t *indptr, void *out_indices, int idx_i64, void *out_data, int out_kind, int nthreads
) {
    const int64_t N_out = V->n_out_rows;
    if (N_out == 0 || indptr[N_out] == 0) return CSCM_OK;
    int nt = nthreads < 1 ? 1 : (nthreads > CSCM_MAXT ? CSCM_MAXT : nthreads);
    int64_t block_rows = 512;
    if (N_out / block_rows < (int64_t)nt * 2) {
        block_rows = N_out / ((int64_t)nt * 2);
        if (block_rows < 16) block_rows = 16;
    }
    int64_t n_blocks = (N_out + block_rows - 1) / block_rows;
    if ((int64_t)nt > n_blocks) nt = (int)(n_blocks > 0 ? n_blocks : 1);
    cscm_csr_fill_ctx ctx = {St, V, nz_only, indptr, out_indices, idx_i64, out_data, out_kind, block_rows, 0};
    cscm_scratch_spec spec = {cscm_seg_buf_len(St), 0u};
    int rc = cscm_parallel_for(n_blocks, nt, cscm_csr_fill_item, &ctx, &spec);
    int err = atomic_get32(&ctx.err);
    return (rc == 0 && err != 0) ? err : rc;
}

/* ---------------------------------------------------------------- 7. CSC Conversion (`cscm_to_csc`) */

/* Sub-segment seek table when extracting `<= 64` columns without decoding full segments! */
typedef struct {
    int nw[CSCM_MAX_SEG];
    uint32_t want_local[CSCM_MAX_SEG][64];
    int32_t want_co[CSCM_MAX_SEG][64];
} cscm_csc_seek_plan;

static void cscm_build_csc_seek_plan(const cscm_store *St, const cscm_view *V, cscm_csc_seek_plan *P) {
    memset(P, 0, sizeof(*P));
    for (uint64_t mk = V->want_mask; mk; mk &= mk - 1ULL) {
        int s = ctz64(mk);
        int32_t glo = St->L.seg_lo[s], ghi = St->L.seg_lo[s + 1];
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

static inline uint32_t cscm_seek_seg_entries(
    const uint8_t *buf, cscm_rec *R, int s, uint32_t glo, uint32_t U,
    const cscm_csc_seek_plan *P, int need_vals, cscm_scratch *sc,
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

    if (tag == CSCM_TAG_BITMAP64) {
        uint32_t m_out = 0u;
        nf = cscm_bitmap_seek_many(buf, R->seg[s], R->seg_end[s], m, U, wl, nw, need_vals, ranks, widx, &m_out);
        if (m_out == 0u) R->corrupt = 1;
        if (nf && need_vals) vpos = cscm_bitmap_bpos(R->seg[s], m, U) + U;
    } else if (tag == CSCM_TAG_SEF64) {
        nf = cscm_sef64_seek_many(buf, R->seg[s], R->seg_end[s], m, U, wl, nw, need_vals, ranks, widx, &vpos);
    } else {
        nf = cscm_absef64_seek_many(buf, R->seg[s], R->seg_end[s], m, U, wl, nw, need_vals, ranks, widx, &vpos);
    }

    if (nf && need_vals) {
        cscm_vh H;
        size_t end_pos = cscm_vhdr(buf, vpos, R->seg_end[s], m, &H);
        if (end_pos != R->seg_end[s]) R->corrupt = 1;
        for (uint32_t t = 0; t < nf; t++) {
            uint32_t wi = widx[t];
            out_co[t] = wc[wi];
            out_sid[t] = (int32_t)(glo + wl[wi]);
            out_vals[t] = cscm_value_at_vh(buf, &H, m, ranks[t]);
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

static int cscm_to_csc_indptr(
    const cscm_store *St, const cscm_view *V, int nz_only, int nthreads, int64_t *out_indptr
) {
    const int64_t N_out = V->n_out_rows;
    const int64_t G_out = V->n_out_cols;
    out_indptr[0] = 0;
    if (G_out == 0) return CSCM_OK;
    if (N_out == 0 || St->total_nnz == 0ULL || V->want_mask == 0ULL) {
        memset(out_indptr, 0, sizeof(int64_t) * ((size_t)G_out + 1u));
        return CSCM_OK;
    }
    /* O(G) metadata fast path when all rows are selected and `gene_nnz_exact` holds! */
    if (!nz_only && V->is_full_rows && St->L.gene_nnz_exact) {
        int64_t *col_cnt = out_indptr + 1;
        memset(col_cnt, 0, sizeof(int64_t) * (size_t)G_out);
        for (int32_t sid = 0; sid < St->L.G; sid++) {
            int64_t gn = (int64_t)St->gene_nnz_st[sid];
            if (!gn) continue;
            if (!V->col_of_stored) {
                col_cnt[St->L.src_of_stored[sid]] = gn;
            } else if (!V->has_dup_cols) {
                int32_t co = V->col_of_stored[sid];
                if (co >= 0) col_cnt[co] = gn;
            } else {
                for (int64_t d = V->col_dup_ptr[sid]; d < V->col_dup_ptr[sid + 1]; d++) {
                    col_cnt[V->col_dup_out[d]] += gn;
                }
            }
        }
        for (int64_t c = 0; c < G_out; c++) out_indptr[c + 1] += out_indptr[c];
        return CSCM_OK;
    }
    int rc = cscm_reduce(St, V, nz_only, nthreads, NULL, NULL, NULL, NULL, NULL,
                         NULL, NULL, out_indptr + 1, NULL, NULL);
    if (rc != CSCM_OK) return rc;
    for (int64_t c = 0; c < G_out; c++) out_indptr[c + 1] += out_indptr[c];
    return CSCM_OK;
}

typedef struct {
    const cscm_store *St;
    const cscm_view *V;
    int nz_only;
    int use_seek;
    const cscm_csc_seek_plan *seek_plan;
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
} cscm_csc_win_ctx;

static void cscm_csc_win_item(void *vctx, int64_t blk, cscm_scratch *sc) {
    cscm_csc_win_ctx *ctx = (cscm_csc_win_ctx *)vctx;
    if (atomic_get32(&ctx->err)) return;
    const cscm_store *St = ctx->St;
    const cscm_view *V = ctx->V;
    const int is_raw = (V->eval_mode == CSCM_EVAL_RAW);
    const int32_t c_lo = ctx->c_lo, c_hi = ctx->c_hi;
    const size_t win_w = (size_t)(c_hi - c_lo);
    const int64_t r0 = blk * ctx->block_rows;
    const int64_t r1 = (r0 + ctx->block_rows < V->n_out_rows) ? (r0 + ctx->block_rows) : V->n_out_rows;

    uint32_t *cnt_row = (ctx->pass == 0) ? (ctx->blk_cnt + (size_t)blk * win_w) : NULL;
    int64_t *cur_row = (ctx->pass == 1) ? (ctx->blk_cur + (size_t)blk * win_w) : NULL;
    cscm_row_lut lut = {0};
    int32_t seek_co[64];
    int32_t seek_sid[64];
    uint32_t seek_v[64];

    for (int64_t ro = r0; ro < r1; ro++) {
        int64_t sr = cscm_view_stored_row(St, V, ro);
        if ((ctx->pass == 1 || ctx->nz_only) && V->eval_mode == CSCM_EVAL_LUT16) cscm_lut_init(&lut, V, ro);
        cscm_rec R;
        const uint8_t *buf = cscm_rec_open_mask(St, sr, V->want_mask, &R);
        uint64_t mk = R.seg_mask & V->want_mask;

        for (; mk; mk &= mk - 1ULL) {
            int s = ctz64(mk);
            uint32_t glo = (uint32_t)St->L.seg_lo[s];
            uint32_t U = cscm_seg_u(St, s);

            if (ctx->use_seek) {
                int need_v = (ctx->pass == 1 || ctx->nz_only);
                uint32_t nf = cscm_seek_seg_entries(buf, &R, s, glo, U, ctx->seek_plan, need_v, sc,
                                                    seek_co, seek_sid, seek_v);
                for (uint32_t t = 0; t < nf; t++) {
                    int32_t co = seek_co[t];
                    if (co < c_lo || co >= c_hi) continue;
                    int32_t sid = seek_sid[t];
                    if (ctx->pass == 0) {
                        if (!ctx->nz_only || cscm_eval_entry(V, &lut, ro, co, sid, seek_v[t]) != 0.0) {
                            cnt_row[co - c_lo]++;
                        }
                    } else if (is_raw) {
                        int64_t pos = cur_row[co - c_lo]++;
                        if (ctx->idx_i64) ((int64_t *)ctx->out_indices)[pos] = ro;
                        else ((int32_t *)ctx->out_indices)[pos] = (int32_t)ro;
                        cscm_write_u32(ctx->out_data, ctx->out_kind, pos, seek_v[t]);
                    } else {
                        double vd = cscm_eval_entry(V, &lut, ro, co, sid, seek_v[t]);
                        if (ctx->nz_only && vd == 0.0) continue;
                        int64_t pos = cur_row[co - c_lo]++;
                        if (ctx->idx_i64) ((int64_t *)ctx->out_indices)[pos] = ro;
                        else ((int32_t *)ctx->out_indices)[pos] = (int32_t)ro;
                        cscm_write_val(ctx->out_data, ctx->out_kind, pos, vd);
                    }
                }
                continue;
            }

            uint32_t m = cscm_seg(buf, &R, s, U, sc->ids, (ctx->pass == 1 || ctx->nz_only) ? sc->vals : NULL, sc, NULL);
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
                        if (!ctx->nz_only || cscm_eval_entry(V, &lut, ro, co, sid, rx) != 0.0) {
                            cnt_row[co - c_lo]++;
                        }
                    } else if (is_raw) {
                        int64_t pos = cur_row[co - c_lo]++;
                        if (ctx->idx_i64) ((int64_t *)ctx->out_indices)[pos] = ro;
                        else ((int32_t *)ctx->out_indices)[pos] = (int32_t)ro;
                        cscm_write_u32(ctx->out_data, ctx->out_kind, pos, rx);
                    } else {
                        double vd = cscm_eval_entry(V, &lut, ro, co, sid, rx);
                        if (ctx->nz_only && vd == 0.0) continue;
                        int64_t pos = cur_row[co - c_lo]++;
                        if (ctx->idx_i64) ((int64_t *)ctx->out_indices)[pos] = ro;
                        else ((int32_t *)ctx->out_indices)[pos] = (int32_t)ro;
                        cscm_write_val(ctx->out_data, ctx->out_kind, pos, vd);
                    }
                }
            }
        }
        if (R.corrupt) {
            atomic_claim32(&ctx->err, CSCM_ECORRUPT);
            return;
        }
        if (cscm_job_stop_often(sc)) return;
    }
}

static int cscm_to_csc_fill(
    const cscm_store *St, const cscm_view *V, int nz_only,
    const int64_t *indptr, void *out_indices, int idx_i64, void *out_data, int out_kind, int nthreads
) {
    const int64_t N_out = V->n_out_rows;
    const int64_t G_out = V->n_out_cols;
    if (N_out == 0 || G_out == 0 || indptr[G_out] == 0) return CSCM_OK;

    int nt = nthreads < 1 ? 1 : (nthreads > CSCM_MAXT ? CSCM_MAXT : nthreads);
    int64_t block_rows = 4096;
    if (N_out / block_rows < (int64_t)nt * 2) {
        block_rows = N_out / ((int64_t)nt * 4);
        if (block_rows < 64) block_rows = 64;
    }
    if (block_rows > 32768) block_rows = 32768;
    int64_t n_blocks = (N_out + block_rows - 1) / block_rows;

    int use_seek = (G_out <= 64 && !V->has_dup_cols);
    cscm_csc_seek_plan seek_plan;
    if (use_seek) cscm_build_csc_seek_plan(St, V, &seek_plan);

    /* Cap `blk_cur` (`8 B` per `(block, col)`) to `<= 48 MiB` via column windowing if `n_blocks * G_out` is huge */
    size_t max_win = ((size_t)48 << 20) / ((size_t)n_blocks * sizeof(int64_t));
    if (max_win < 64u) max_win = 64u;
    if (max_win > (size_t)G_out) max_win = (size_t)G_out;

    uint32_t *blk_cnt = (uint32_t *)malloc((size_t)n_blocks * max_win * sizeof(uint32_t));
    int64_t *blk_cur = (int64_t *)malloc((size_t)n_blocks * max_win * sizeof(int64_t));
    if (!blk_cnt || !blk_cur) { free(blk_cnt); free(blk_cur); return CSCM_ENOMEM; }

    cscm_scratch_spec spec = {cscm_seg_buf_len(St), 0u};
    int rc = CSCM_OK;

    for (int64_t c0 = 0; c0 < G_out; c0 += (int64_t)max_win) {
        int64_t c1 = (c0 + (int64_t)max_win < G_out) ? (c0 + (int64_t)max_win) : G_out;
        if (indptr[c1] == indptr[c0]) continue;
        size_t win_w = (size_t)(c1 - c0);
        memset(blk_cnt, 0, (size_t)n_blocks * win_w * sizeof(uint32_t));

        cscm_csc_win_ctx ctx = {
            St, V, nz_only, use_seek, use_seek ? &seek_plan : NULL,
            (int32_t)c0, (int32_t)c1, block_rows, blk_cnt, blk_cur,
            out_indices, idx_i64, out_data, out_kind, 0, 0
        };
        rc = cscm_parallel_for(n_blocks, nt, cscm_csc_win_item, &ctx, &spec);
        int err = atomic_get32(&ctx.err);
        if (rc == CSCM_OK && err != 0) rc = err;
        if (rc != CSCM_OK) break;

        int mismatch = 0;
        for (size_t w = 0u; w < win_w; w++) {
            int64_t acc = indptr[c0 + (int64_t)w];
            for (int64_t b = 0; b < n_blocks; b++) {
                blk_cur[(size_t)b * win_w + w] = acc;
                acc += (int64_t)blk_cnt[(size_t)b * win_w + w];
            }
            if (acc != indptr[c0 + (int64_t)w + 1]) { mismatch = 1; break; }
        }
        if (mismatch) { rc = CSCM_ECORRUPT; break; }

        ctx.pass = 1;
        rc = cscm_parallel_for(n_blocks, nt, cscm_csc_win_item, &ctx, &spec);
        err = atomic_get32(&ctx.err);
        if (rc == CSCM_OK && err != 0) rc = err;
        if (rc != CSCM_OK) break;
    }

    free(blk_cnt);
    free(blk_cur);
    return rc;
}

/* ---------------------------------------------------------------- 8. Dense Fill & Shifted F32 (`cscm_to_dense`, `cscm_dense_f32_shifted`) */

typedef struct {
    const cscm_store *St;
    const cscm_view *V;
    int use_seek;
    const cscm_csc_seek_plan *seek_plan;
    void *out;
    int out_kind;
    int col_major; /* 0 = C row-major, 1 = F col-major */
    int64_t block_rows;
} cscm_dense_ctx;

static size_t cscm_kind_elem_size(int out_kind) {
    switch (out_kind) {
    case CSCM_OK_F64:
    case CSCM_OK_I64:
    case CSCM_OK_U64:
        return 8u;
    case CSCM_OK_F32:
    case CSCM_OK_I32:
    case CSCM_OK_U32:
        return 4u;
    case CSCM_OK_BOOL:
        return 1u;
    default:
        return 8u;
    }
}

static void cscm_dense_item(void *vctx, int64_t blk, cscm_scratch *sc) {
    cscm_dense_ctx *ctx = (cscm_dense_ctx *)vctx;
    const cscm_store *St = ctx->St;
    const cscm_view *V = ctx->V;
    const int64_t N_out = V->n_out_rows;
    const int64_t G_out = V->n_out_cols;
    const int is_raw = (V->eval_mode == CSCM_EVAL_RAW);
    const int64_t r0 = blk * ctx->block_rows;
    const int64_t r1 = (r0 + ctx->block_rows < N_out) ? (r0 + ctx->block_rows) : N_out;
    size_t esz = cscm_kind_elem_size(ctx->out_kind);

    if (!ctx->col_major) {
        memset((char *)ctx->out + (size_t)(r0 * G_out) * esz, 0, (size_t)((r1 - r0) * G_out) * esz);
    }

    cscm_row_lut lut = {0};
    int32_t seek_co[64];
    int32_t seek_sid[64];
    uint32_t seek_v[64];
    for (int64_t ro = r0; ro < r1; ro++) {
        int64_t sr = cscm_view_stored_row(St, V, ro);
        if (V->eval_mode == CSCM_EVAL_LUT16) cscm_lut_init(&lut, V, ro);
        cscm_rec R;
        const uint8_t *buf = cscm_rec_open_mask(St, sr, V->want_mask, &R);
        uint64_t mk = R.seg_mask & V->want_mask;
        for (; mk; mk &= mk - 1ULL) {
            int s = ctz64(mk);
            uint32_t glo = (uint32_t)St->L.seg_lo[s];
            uint32_t U = cscm_seg_u(St, s);
            if (ctx->use_seek) {
                uint32_t nf = cscm_seek_seg_entries(buf, &R, s, glo, U, ctx->seek_plan, 1, sc,
                                                    seek_co, seek_sid, seek_v);
                for (uint32_t t = 0; t < nf; t++) {
                    int32_t co = seek_co[t];
                    int32_t sid = seek_sid[t];
                    int64_t dst = ctx->col_major ? ((int64_t)co * N_out + ro) : (ro * G_out + (int64_t)co);
                    if (is_raw) cscm_write_u32(ctx->out, ctx->out_kind, dst, seek_v[t]);
                    else cscm_write_val(ctx->out, ctx->out_kind, dst, cscm_eval_entry(V, &lut, ro, co, sid, seek_v[t]));
                }
                continue;
            }
            uint32_t m = cscm_seg(buf, &R, s, U, sc->ids, sc->vals, sc, NULL);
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
                    if (is_raw) cscm_write_u32(ctx->out, ctx->out_kind, dst, rx);
                    else cscm_write_val(ctx->out, ctx->out_kind, dst, cscm_eval_entry(V, &lut, ro, co, sid, rx));
                }
            }
        }
        if (cscm_job_stop_often(sc)) return;
    }
}

static int cscm_to_dense(
    const cscm_store *St, const cscm_view *V, void *out, int out_kind, int col_major, int nthreads
) {
    const int64_t N_out = V->n_out_rows;
    const int64_t G_out = V->n_out_cols;
    if (N_out == 0 || G_out == 0) return CSCM_OK;
    size_t esz = cscm_kind_elem_size(out_kind);
    if (col_major || St->total_nnz == 0ULL || V->want_mask == 0ULL) {
        memset(out, 0, (size_t)N_out * (size_t)G_out * esz);
        if (St->total_nnz == 0ULL || V->want_mask == 0ULL) return CSCM_OK;
    }
    int nt = nthreads < 1 ? 1 : (nthreads > CSCM_MAXT ? CSCM_MAXT : nthreads);
    int64_t block_rows = 256;
    if (N_out / block_rows < (int64_t)nt * 2) {
        block_rows = N_out / ((int64_t)nt * 4);
        if (block_rows < 32) block_rows = 32;
    }
    int64_t n_blocks = (N_out + block_rows - 1) / block_rows;
    int use_seek = (G_out <= 64 && V->col_of_stored != NULL && !V->has_dup_cols && St->L.G > 128);
    cscm_csc_seek_plan seek_plan;
    if (use_seek) cscm_build_csc_seek_plan(St, V, &seek_plan);
    cscm_dense_ctx ctx = {St, V, use_seek, use_seek ? &seek_plan : NULL, out, out_kind, col_major, block_rows};
    cscm_scratch_spec spec = {cscm_seg_buf_len(St), 0u};
    return cscm_parallel_for(n_blocks, nt, cscm_dense_item, &ctx, &spec);
}

/* Shifted dense `float32` chunk materializer for out-of-core `SSYRK` PCA:
   fills `out_f32[(ro - r_start) * G_out + co] = V[ro, co] - shift[co]` for `ro in [r_start, r_end)`
   and optionally accumulates exact `float64` `out_col_sum[G_out]` of `V[ro, co]` (unshifted). */
typedef struct {
    const cscm_store *St;
    const cscm_view *V;
    int64_t r_start;
    int64_t r_end;
    const float *neg_shift; /* [G_out] `-shift[co]`, or NULL */
    float *out_f32;
    int n_slots;
    double *slot_csum;      /* [n_slots * G_out] or NULL */
    int64_t block_rows;
} cscm_shifted_ctx;

static void cscm_shifted_item(void *vctx, int64_t blk, cscm_scratch *sc) {
    cscm_shifted_ctx *ctx = (cscm_shifted_ctx *)vctx;
    const cscm_store *St = ctx->St;
    const cscm_view *V = ctx->V;
    const int64_t G_out = V->n_out_cols;
    const int64_t ro0 = ctx->r_start + blk * ctx->block_rows;
    const int64_t ro1 = (ro0 + ctx->block_rows < ctx->r_end) ? (ro0 + ctx->block_rows) : ctx->r_end;
    double *csum = (ctx->slot_csum && sc->slot < ctx->n_slots) ? (ctx->slot_csum + (size_t)sc->slot * (size_t)G_out) : NULL;

    cscm_row_lut lut = {0};
    for (int64_t ro = ro0; ro < ro1; ro++) {
        float *row_p = ctx->out_f32 + (ro - ctx->r_start) * G_out;
        if (ctx->neg_shift) {
            memcpy(row_p, ctx->neg_shift, sizeof(float) * (size_t)G_out);
        } else {
            memset(row_p, 0, sizeof(float) * (size_t)G_out);
        }
        int64_t sr = cscm_view_stored_row(St, V, ro);
        if (V->eval_mode == CSCM_EVAL_LUT16) cscm_lut_init(&lut, V, ro);
        cscm_rec R;
        const uint8_t *buf = cscm_rec_open_mask(St, sr, V->want_mask, &R);
        uint64_t mk = R.seg_mask & V->want_mask;
        for (; mk; mk &= mk - 1ULL) {
            int s = ctz64(mk);
            uint32_t glo = (uint32_t)St->L.seg_lo[s];
            uint32_t U = cscm_seg_u(St, s);
            uint32_t m = cscm_seg(buf, &R, s, U, sc->ids, sc->vals, sc, NULL);
            for (uint32_t j = 0; j < m; j++) {
                int32_t sid = (int32_t)(glo + sc->ids[j]);
                uint32_t rx = sc->vals[j];
                if (!V->col_of_stored) {
                    int32_t co = St->L.src_of_stored[sid];
                    double vd = cscm_eval_entry(V, &lut, ro, co, sid, rx);
                    row_p[co] += (float)vd;
                    if (csum) csum[sid] += vd;
                } else if (!V->has_dup_cols) {
                    int32_t co = V->col_of_stored[sid];
                    if (co < 0) continue;
                    double vd = cscm_eval_entry(V, &lut, ro, co, sid, rx);
                    row_p[co] += (float)vd;
                    if (csum) csum[co] += vd;
                } else {
                    for (int64_t d = V->col_dup_ptr[sid]; d < V->col_dup_ptr[sid + 1]; d++) {
                        int32_t co = V->col_dup_out[d];
                        double vd = cscm_eval_entry(V, &lut, ro, co, sid, rx);
                        row_p[co] += (float)vd;
                        if (csum) csum[co] += vd;
                    }
                }
            }
        }
        if (cscm_job_stop_often(sc)) return;
    }
}

static int cscm_dense_f32_shifted(
    const cscm_store *St, const cscm_view *V,
    int64_t r_start, int64_t r_end,
    const double *shift, /* [G_out] or NULL */
    int nthreads,
    float *out_f32,      /* [(r_end - r_start) * G_out] */
    double *accum_col_sum/* [G_out] accumulated, or NULL */
) {
    const int64_t G_out = V->n_out_cols;
    if (r_start < 0 || r_end < r_start || r_end > V->n_out_rows) return CSCM_EINVAL;
    int64_t nrows = r_end - r_start;
    if (nrows == 0 || G_out == 0) return CSCM_OK;

    float *neg_shift = NULL;
    if (shift) {
        neg_shift = (float *)malloc(sizeof(float) * (size_t)G_out);
        if (!neg_shift) return CSCM_ENOMEM;
        for (int64_t c = 0; c < G_out; c++) neg_shift[c] = (float)(-shift[c]);
    }

    int nt = nthreads < 1 ? 1 : (nthreads > CSCM_MAXT ? CSCM_MAXT : nthreads);
    int n_slots = nt + 2;
    double *slot_csum = NULL;
    if (accum_col_sum) {
        slot_csum = (double *)calloc((size_t)n_slots * (size_t)G_out, sizeof(double));
        if (!slot_csum) { free(neg_shift); return CSCM_ENOMEM; }
    }

    int64_t block_rows = 128;
    if (nrows / block_rows < (int64_t)nt * 2) {
        block_rows = nrows / ((int64_t)nt * 4);
        if (block_rows < 16) block_rows = 16;
    }
    int64_t n_blocks = (nrows + block_rows - 1) / block_rows;
    cscm_shifted_ctx ctx = {St, V, r_start, r_end, neg_shift, out_f32, n_slots, slot_csum, block_rows};
    cscm_scratch_spec spec = {cscm_seg_buf_len(St), 0u};
    int rc = cscm_parallel_for(n_blocks, nt, cscm_shifted_item, &ctx, &spec);
    if (rc == 0 && accum_col_sum) {
        for (int s = 1; s < n_slots; s++) {
            const double *src = slot_csum + (size_t)s * (size_t)G_out;
            for (int64_t c = 0; c < G_out; c++) slot_csum[c] += src[c];
        }
        if (!V->col_of_stored) {
            const int32_t *src_of = St->L.src_of_stored;
            for (int64_t sid = 0; sid < G_out; sid++) accum_col_sum[src_of[sid]] += slot_csum[sid];
        } else {
            for (int64_t c = 0; c < G_out; c++) accum_col_sum[c] += slot_csum[c];
        }
    }
    free(slot_csum);
    free(neg_shift);
    return rc;
}

/* ---------------------------------------------------------------- 9. Sparse Upper-Triangle Gram (`cscm_gram_csr`) */

/* Accumulates `out_gram += X^T @ X` (upper triangle `i <= j`, then mirrored by caller) in `float64`
   without contention by partitioning output row intervals `[c0, c1)` across worker items! */
typedef struct {
    int64_t nrows;
    int32_t ncols;
    const int64_t *indptr;
    const int32_t *indices;
    const void *data;
    int is_f32;
    int32_t tile_cols;
    double *out_gram; /* [ncols * ncols] */
} cscm_gram_csr_ctx;

static void cscm_gram_csr_item(void *vctx, int64_t tile, cscm_scratch *sc) {
    cscm_gram_csr_ctx *ctx = (cscm_gram_csr_ctx *)vctx;
    const int32_t G = ctx->ncols;
    const int32_t c_lo = (int32_t)(tile * ctx->tile_cols);
    const int32_t c_hi = (c_lo + ctx->tile_cols < G) ? (c_lo + ctx->tile_cols) : G;

    for (int64_t r = 0; r < ctx->nrows; r++) {
        int64_t p0 = ctx->indptr[r], p1 = ctx->indptr[r + 1];
        if (p0 >= p1) continue;
        /* Binary-search first entry `>= c_lo` in sorted CSR row `r` */
        int64_t lo = p0, hi = p1;
        while (lo < hi) {
            int64_t md = (lo + hi) >> 1;
            if (ctx->indices[md] < c_lo) lo = md + 1;
            else hi = md;
        }
        if (ctx->is_f32) {
            const float *d = (const float *)ctx->data;
            for (int64_t a = lo; a < p1; a++) {
                int32_t ci = ctx->indices[a];
                if (ci >= c_hi) break;
                double vi = (double)d[a];
                double *grow = ctx->out_gram + (size_t)ci * (size_t)G;
                for (int64_t b = a; b < p1; b++) {
                    grow[ctx->indices[b]] += vi * (double)d[b];
                }
            }
        } else {
            const double *d = (const double *)ctx->data;
            for (int64_t a = lo; a < p1; a++) {
                int32_t ci = ctx->indices[a];
                if (ci >= c_hi) break;
                double vi = d[a];
                double *grow = ctx->out_gram + (size_t)ci * (size_t)G;
                for (int64_t b = a; b < p1; b++) {
                    grow[ctx->indices[b]] += vi * d[b];
                }
            }
        }
        if ((r & 255) == 0 && cscm_job_stop_often(sc)) return;
    }
}

static int cscm_gram_csr(
    int64_t nrows, int32_t ncols,
    const int64_t *indptr, const int32_t *indices, const void *data, int is_f32,
    int nthreads, double *accum_gram /* [ncols * ncols] */
) {
    if (nrows <= 0 || ncols <= 0) return CSCM_OK;
    int nt = nthreads < 1 ? 1 : (nthreads > CSCM_MAXT ? CSCM_MAXT : nthreads);
    int32_t tile_cols = ncols / (nt * 8);
    if (tile_cols < 8) tile_cols = 8;
    if (tile_cols > 128) tile_cols = 128;
    int64_t n_tiles = (ncols + tile_cols - 1) / tile_cols;
    cscm_gram_csr_ctx ctx = {nrows, ncols, indptr, indices, data, is_f32, tile_cols, accum_gram};
    int rc = cscm_parallel_for(n_tiles, nt, cscm_gram_csr_item, &ctx, NULL);
    if (rc != CSCM_OK) return rc;
    for (int32_t i = 0; i < ncols; i++) {
        for (int32_t j = 0; j < i; j++) {
            accum_gram[(size_t)i * (size_t)ncols + (size_t)j] = accum_gram[(size_t)j * (size_t)ncols + (size_t)i];
        }
    }
    return CSCM_OK;
}

/* ---------------------------------------------------------------- 10. Sparse Wilcoxon Rank-Sum (`cscm_wilcoxon`) */

typedef struct {
    uint64_t key;
    int32_t grp; /* -1 = unselected remainder row (participates in vs_rest rank only), 0..K-1 = group */
    int32_t pad;
} cscm_wcx_ent;

static void cscm_wcx_sort(cscm_wcx_ent *a, cscm_wcx_ent *tmp, size_t n) {
    if (n <= 32u) {
        for (size_t i = 1u; i < n; i++) {
            cscm_wcx_ent x = a[i];
            size_t j = i;
            while (j > 0u && a[j - 1u].key > x.key) { a[j] = a[j - 1u]; j--; }
            a[j] = x;
        }
        return;
    }
    cscm_wcx_ent *src = a, *dst = tmp;
    for (int p = 0; p < 8; p++) {
        unsigned sh = 8u * (unsigned)p;
        size_t cnt[256] = {0};
        for (size_t i = 0u; i < n; i++) cnt[(src[i].key >> sh) & 0xFFu]++;
        /* Skip pass if all entries share the same byte! */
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
        for (size_t i = 0u; i < n; i++) dst[cnt[(src[i].key >> sh) & 0xFFu]++] = src[i];
        cscm_wcx_ent *sw = src; src = dst; dst = sw;
    }
    if (src != a) memcpy(a, src, sizeof(cscm_wcx_ent) * n);
}

static inline uint64_t cscm_f64_order_key(double y) {
    if (y == 0.0) y = 0.0;
    uint64_t u = 0ULL;
    memcpy(&u, &y, 8u);
    return (u >> 63) ? ~u : (u ^ (1ULL << 63));
}

static const uint64_t CSCM_F64_ZERO_KEY = (1ULL << 63);

typedef struct {
    const cscm_store *St;
    const cscm_view *V;
    const int32_t *group_id; /* [n_out_rows], < 0 = unselected */
    int32_t K;
    int32_t ref_group;       /* < 0 = vs_rest, 0..K-1 = vs_reference */
    int tie_correct;
    int64_t total_ranked_rows;/* N_out in vs_rest */
    const int64_t *grp_n;    /* [K] cells per group */
    int by_sid;              /* 1 = window over stored cols [c_lo, c_lo + M_win), 0 = output cols */
    int pos_mono;            /* 1 = cscm_is_pos_monotone_chain(V) */
    int32_t c_lo;
    int32_t M_win;
    uint64_t win_want_mask;
    int64_t block_rows;
    int64_t n_blocks;
    uint32_t *blk_cnt;       /* [n_blocks * M_win] */
    int64_t *col_off;        /* [M_win + 1] */
    int64_t *blk_cur;        /* [n_blocks * M_win] */
    cscm_wcx_ent *entries;   /* [col_off[M_win]] */
    int pass;                /* 0 = count, 1 = scatter, 2 = rank & score per col */
    double *out_z;           /* [K * G_out] */
    atomic_i32 err;
} cscm_wcx_ctx;

static void cscm_wcx_row_pass(cscm_wcx_ctx *ctx, int64_t blk, cscm_scratch *sc) {
    const cscm_store *St = ctx->St;
    const cscm_view *V = ctx->V;
    const int32_t c_lo = ctx->c_lo;
    const int32_t c_hi = c_lo + ctx->M_win;
    const size_t M = (size_t)ctx->M_win;
    const int64_t r0 = blk * ctx->block_rows;
    const int64_t r1 = (r0 + ctx->block_rows < V->n_out_rows) ? (r0 + ctx->block_rows) : V->n_out_rows;
    const int row_const_one = (!V->c_post && (V->eval_mode == CSCM_EVAL_RAW || V->eval_mode == CSCM_EVAL_LUT16));

    uint32_t *cnt = (ctx->pass == 0) ? (ctx->blk_cnt + (size_t)blk * M) : NULL;
    int64_t *cur = (ctx->pass == 1) ? (ctx->blk_cur + (size_t)blk * M) : NULL;
    cscm_row_lut lut = {0};

    for (int64_t ro = r0; ro < r1; ro++) {
        int32_t g = ctx->group_id[ro];
        if (g >= ctx->K) g = -1;
        /* In `vs_reference`, rows outside `0..K-1` never participate in any `(g, ref)` pair! */
        if (ctx->ref_group >= 0 && g < 0) continue;

        int64_t sr = cscm_view_stored_row(St, V, ro);
        cscm_rec R;
        const uint8_t *buf = cscm_rec_open_mask(St, sr, ctx->win_want_mask, &R);
        uint64_t mk = R.seg_mask & ctx->win_want_mask;
        if (!mk) continue;

        /* Fast position-only pass 0 when strictly positive monotone chain holds on row `ro`! */
        if (ctx->by_sid && ctx->pass == 0 && ctx->pos_mono && cscm_row_is_strictly_nonzero(V, &lut, ro)) {
            for (; mk; mk &= mk - 1ULL) {
                int s = ctz64(mk);
                uint32_t glo = (uint32_t)St->L.seg_lo[s];
                uint32_t U = cscm_seg_u(St, s);
                uint32_t m = cscm_seg(buf, &R, s, U, sc->ids, NULL, sc, NULL);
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
            if (cscm_job_stop_often(sc)) return;
            continue;
        }

        if (V->eval_mode == CSCM_EVAL_LUT16) cscm_lut_init(&lut, V, ro);
        double y1 = 0.0;
        uint64_t key1 = 0ULL;
        if (row_const_one) {
            y1 = (V->eval_mode == CSCM_EVAL_RAW) ? 1.0 : cscm_lut_eval_row(&lut, V, 1u);
            if (ctx->pass == 1 && y1 != 0.0) key1 = cscm_f64_order_key(y1);
        }

        for (; mk; mk &= mk - 1ULL) {
            int s = ctz64(mk);
            uint32_t glo = (uint32_t)St->L.seg_lo[s];
            uint32_t U = cscm_seg_u(St, s);
            uint32_t m = cscm_seg(buf, &R, s, U, sc->ids, sc->vals, sc, NULL);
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
                    double y = cscm_eval_entry(V, &lut, ro, co, sid, rx);
                    if (y == 0.0) continue;
                    if (ctx->pass == 0) {
                        cnt[sid - c_lo]++;
                    } else {
                        int64_t pos = cur[sid - c_lo]++;
                        ctx->entries[pos].key = cscm_f64_order_key(y);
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
                    double y = cscm_eval_entry(V, &lut, ro, co, sid, rx);
                    if (y == 0.0) continue; /* Merge stored zeros seamlessly into implicit zero block */
                    if (ctx->pass == 0) {
                        cnt[co - c_lo]++;
                    } else {
                        int64_t pos = cur[co - c_lo]++;
                        ctx->entries[pos].key = cscm_f64_order_key(y);
                        ctx->entries[pos].grp = g;
                        ctx->entries[pos].pad = 0;
                    }
                }
            }
        }
        if (cscm_job_stop_often(sc)) return;
    }
}

static void cscm_wcx_score_col(cscm_wcx_ctx *ctx, int32_t w, cscm_scratch *sc) {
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

    cscm_wcx_ent *arr = ctx->entries + p0;
    cscm_wcx_ent *tmp = (cscm_wcx_ent *)malloc(sizeof(cscm_wcx_ent) * nnz);
    if (!tmp) { atomic_claim32(&ctx->err, CSCM_ENOMEM); return; }
    cscm_wcx_sort(arr, tmp, nnz);
    free(tmp);

    if (ctx->ref_group < 0) {
        /* One-vs-Rest across all `N = ctx->total_ranked_rows` rows */
        const int64_t N = ctx->total_ranked_rows;
        double *rsum = (double *)calloc((size_t)K, sizeof(double));
        int64_t *gnnz = (int64_t *)calloc((size_t)K, sizeof(int64_t));
        if (!rsum || !gnnz) { free(rsum); free(gnnz); atomic_claim32(&ctx->err, CSCM_ENOMEM); return; }

        size_t n_neg = 0u;
        while (n_neg < nnz && arr[n_neg].key < CSCM_F64_ZERO_KEY) n_neg++;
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
        free(rsum);
        free(gnnz);
    } else {
        /* Single-pass `O(nnz + K)` exact pairwise Mann-Whitney U against `ref = ctx->ref_group`! */
        const int32_t ref = ctx->ref_group;
        const int64_t n_r = ctx->grp_n[ref];
        double *U_gr = (double *)calloc((size_t)K, sizeof(double));
        double *T_gr = (double *)calloc((size_t)K, sizeof(double));
        int64_t *gnnz = (int64_t *)calloc((size_t)K, sizeof(int64_t));
        int32_t *run_cnt = (int32_t *)calloc((size_t)K, sizeof(int32_t));
        int32_t *run_grps = (int32_t *)malloc(sizeof(int32_t) * (size_t)K);
        if (!U_gr || !T_gr || !gnnz || !run_cnt || !run_grps) {
            free(U_gr); free(T_gr); free(gnnz); free(run_cnt); free(run_grps);
            atomic_claim32(&ctx->err, CSCM_ENOMEM);
            return;
        }

        size_t n_neg = 0u;
        int64_t r_neg_tot = 0, r_pos_tot = 0;
        for (size_t u = 0u; u < nnz; u++) {
            if (arr[u].key < CSCM_F64_ZERO_KEY) {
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

        free(U_gr);
        free(T_gr);
        free(gnnz);
        free(run_cnt);
        free(run_grps);
    }
    (void)sc;
}

static void cscm_wcx_item(void *vctx, int64_t item, cscm_scratch *sc) {
    cscm_wcx_ctx *ctx = (cscm_wcx_ctx *)vctx;
    if (ctx->pass < 2) cscm_wcx_row_pass(ctx, item, sc);
    else cscm_wcx_score_col(ctx, (int32_t)item, sc);
}

static int cscm_wilcoxon(
    const cscm_store *St, const cscm_view *V,
    const int32_t *group_id, int32_t K, int32_t ref_group, int tie_correct,
    int nthreads, double *out_z /* [K * n_out_cols] */
) {
    const int64_t N_out = V->n_out_rows;
    const int64_t G_out = V->n_out_cols;
    if (K <= 0) return CSCM_EINVAL;
    if (G_out > 0) memset(out_z, 0, sizeof(double) * (size_t)K * (size_t)G_out);
    if (N_out == 0 || G_out == 0 || St->total_nnz == 0ULL || V->want_mask == 0ULL) return CSCM_OK;
    if (ref_group >= K) return CSCM_EINVAL;

    int64_t *grp_n = (int64_t *)calloc((size_t)K, sizeof(int64_t));
    if (!grp_n) return CSCM_ENOMEM;
    for (int64_t ro = 0; ro < N_out; ro++) {
        int32_t g = group_id[ro];
        if (g >= 0 && g < K) grp_n[g]++;
    }

    int nt = nthreads < 1 ? 1 : (nthreads > CSCM_MAXT ? CSCM_MAXT : nthreads);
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
        free(grp_n); free(blk_cnt); free(blk_cur); free(col_off);
        return CSCM_ENOMEM;
    }

    cscm_wcx_ent *entries = NULL;
    size_t ent_cap = 0u;
    const uint64_t MAX_WIN_NNZ = 72000000ULL; /* <= 1.15 GiB `entries` buffer (< 2 GB cap) even at 1M+ cells */
    const int pos_mono = cscm_is_pos_monotone_chain(V);
    cscm_scratch_spec spec = {cscm_seg_buf_len(St), 0u};
    int rc = CSCM_OK;

    int64_t c0 = 0;
    while (c0 < W_tot) {
        int32_t M_win = 0;
        if (by_sid) {
            uint64_t acc_nnz = 0ULL;
            int64_t lim = (W_tot - c0 > M_max) ? (c0 + M_max) : W_tot;
            int64_t cur_s = c0;
            while (cur_s < lim) {
                int32_t co = V->col_of_stored ? V->col_of_stored[cur_s] : St->L.src_of_stored[cur_s];
                uint64_t g_nnz = (co >= 0 && St->gene_nnz_st) ? St->gene_nnz_st[cur_s] : 0ULL;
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
                int32_t glo = St->L.seg_lo[s], ghi = St->L.seg_lo[s + 1];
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
                int32_t glo = St->L.seg_lo[s], ghi = St->L.seg_lo[s + 1];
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
        cscm_wcx_ctx ctx = {
            St, V, group_id, K, ref_group, tie_correct, N_out, grp_n,
            by_sid, pos_mono, (int32_t)c0, M_win, win_mask, block_rows, n_blocks,
            blk_cnt, col_off, blk_cur, NULL, 0, out_z, 0
        };

        rc = cscm_parallel_for(n_blocks, nt, cscm_wcx_item, &ctx, &spec);
        if (rc != CSCM_OK) break;

        col_off[0] = 0;
        for (int32_t w = 0; w < M_win; w++) {
            int64_t s = col_off[w];
            for (int64_t b = 0; b < n_blocks; b++) {
                blk_cur[(size_t)b * (size_t)M_win + (size_t)w] = s;
                s += (int64_t)blk_cnt[(size_t)b * (size_t)M_win + (size_t)w];
            }
            col_off[w + 1] = s;
        }
        size_t tot_nnz = (size_t)col_off[M_win];
        if (tot_nnz == 0u) { c0 += M_win; continue; }
        if (tot_nnz > ent_cap) {
            size_t nc = tot_nnz + (tot_nnz >> 2) + 1024u;
            cscm_wcx_ent *nb = (cscm_wcx_ent *)realloc(entries, sizeof(cscm_wcx_ent) * nc);
            if (!nb) { rc = CSCM_ENOMEM; break; }
            entries = nb;
            ent_cap = nc;
        }
        ctx.entries = entries;
        ctx.pass = 1;
        rc = cscm_parallel_for(n_blocks, nt, cscm_wcx_item, &ctx, &spec);
        if (rc != CSCM_OK) break;

        ctx.pass = 2;
        rc = cscm_parallel_for(M_win, nt, cscm_wcx_item, &ctx, NULL);
        int err = atomic_get32(&ctx.err);
        if (rc == 0 && err != 0) rc = err;
        if (rc != CSCM_OK) break;
        c0 += M_win;
    }

    free(entries);
    free(grp_n);
    free(blk_cnt);
    free(blk_cur);
    free(col_off);
    return rc;
}

#endif /* CSCM_OPS_IMPL_H */
