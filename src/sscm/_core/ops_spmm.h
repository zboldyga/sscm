/* ops_spmm.h: SpMM (`sscm_matmul`), sparse-RHS SpMM (`sscm_matmul_sparse`), transposed rSpMM (`sscm_rmatmul`),
   shifted `float32` PCA panel decode (`sscm_dense_f32_shifted`), and symmetric CSR Gram (`sscm_gram_csr`). */
#ifndef SSCM_OPS_SPMM_H
#define SSCM_OPS_SPMM_H

#define SSCM_KMC 64
#define SSCM_RMM_SEG_CAP 4096u

typedef struct {
    const sscm_store *St;
    const sscm_view *V;
    int dtype_tag;        /* SSCM_OK_F64, SSCM_OK_F32, or SSCM_OK_I64 */
    int ncols;
    int fast_gt1;
    const void *D;        /* [n_out_cols * ldd] */
    int64_t ldd;
    const void *W_st;     /* [G * ncols] pre-permuted & c_post-scaled when fast_gt1 == 1 */
    void *Y;              /* [n_out_rows * ldy] */
    int64_t ldy;
    int64_t block_rows;
} sscm_matmul_ctx;

typedef struct {
    const sscm_store *St;
    const sscm_view *V;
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
} sscm_sp_matmul_ctx;

typedef struct {
    const sscm_store *St;
    const sscm_view *V;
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
} sscm_rmatmul_ctx;

typedef struct {
    int32_t s;
    int32_t needs_lock;
    int64_t i0;
    int64_t i1;
} sscm_rmm_task;

typedef struct {
    const sscm_store *St;
    const sscm_view *V;
    int dtype_tag;
    int k0;
    int kt;
    int64_t w0;
    const sscm_rec *win_R;
    const uint8_t *const *win_buf;
    const double *win_w1;
    const void *U_mat;
    int64_t ldu;
    void *Z;
    int64_t ldz;
    const sscm_rmm_task *tasks;
    sscm_mutex *seg_mu;
} sscm_rmm_seg_ctx;

static inline uint32_t sscm_seg_ro(const uint8_t *buf, const sscm_rec *R, int s, uint32_t U,
                                   uint32_t *ids, sscm_scratch *sc, size_t *vpos) {
    sscm_rec Rloc;
    Rloc.tile_mask = R->tile_mask;
    Rloc.corrupt = R->corrupt;
    Rloc.tile_off[s] = R->tile_off[s];
    Rloc.tile_end[s] = R->tile_end[s];
    Rloc.m[s] = R->m[s];
    Rloc.tag[s] = R->tag[s];
    return sscm_tile(buf, &Rloc, s, U, ids, NULL, sc, vpos);
}

#define SSCM_SCALAR float
#define SSCM_SFX(name) name##_f32
#include "ops_spmm_tmpl.h"

#define SSCM_SCALAR double
#define SSCM_SFX(name) name##_f64
#include "ops_spmm_tmpl.h"

/* ---------------------------------------------------------------- 1. SpMM (`sscm_matmul`: Y = V @ D) */

static void sscm_matmul_item(void *vctx, int64_t blk, sscm_scratch *sc) {
    sscm_matmul_ctx *ctx = (sscm_matmul_ctx *)vctx;
    const sscm_store *St = ctx->St;
    const sscm_view *V = ctx->V;
    const int K = ctx->ncols;
    const int64_t r0 = blk * ctx->block_rows;
    const int64_t r1 = (r0 + ctx->block_rows < V->n_out_rows) ? (r0 + ctx->block_rows) : V->n_out_rows;

    if (ctx->fast_gt1) {
        /* KM_C = 64 L2 tile-tiled + single-load `count == 1` (`eq = ~gt1`) algebraic factoring */
        sscm_rec Rs[SSCM_KMC];
        const uint8_t *bufs[SSCM_KMC];
        sscm_row_lut luts[SSCM_KMC];
        double w1_d[SSCM_KMC];

        for (int64_t cb0 = r0; cb0 < r1; cb0 += SSCM_KMC) {
            int nb = (int)(r1 - cb0 < SSCM_KMC ? r1 - cb0 : SSCM_KMC);
            uint64_t any_mask = 0ULL;

            for (int bi = 0; bi < nb; bi++) {
                int64_t ro = cb0 + bi;
                int64_t sr = sscm_view_stored_row(St, V, ro);
                bufs[bi] = sscm_rec_open_mask(St, sr, V->want_mask, &Rs[bi]);
                uint64_t rmk = Rs[bi].tile_mask & V->want_mask;
                any_mask |= rmk;
                if (V->eval_mode == SSCM_EVAL_RAW) {
                    w1_d[bi] = 1.0;
                } else if (rmk && V->eval_mode == SSCM_EVAL_LUT16) {
                    sscm_lut_init(&luts[bi], V, ro);
                    w1_d[bi] = luts[bi].w1;
                } else {
                    w1_d[bi] = 0.0;
                }
                if (ctx->dtype_tag == SSCM_OK_F32) {
                    memset((float *)ctx->Y + ro * ctx->ldy, 0, sizeof(float) * (size_t)K);
                } else {
                    memset((double *)ctx->Y + ro * ctx->ldy, 0, sizeof(double) * (size_t)K);
                }
            }
            if (!any_mask) continue;

            if (ctx->dtype_tag == SSCM_OK_F32) {
                sscm_matmul_fast_tile_f32(ctx, St, V, Rs, bufs, luts, w1_d, cb0, nb, any_mask, sc);
            } else {
                sscm_matmul_fast_tile_f64(ctx, St, V, Rs, bufs, luts, w1_d, cb0, nb, any_mask, sc);
            }
            if (sscm_job_stop_often(sc)) return;
        }
        return;
    }

    /* General exact path (`has_dup_cols`, `SSCM_EVAL_INLINE`, `SSCM_OK_I64`, `SSCM_VT_BOOL`, etc.) */
    sscm_row_lut lut = {0};
    for (int64_t ro = r0; ro < r1; ro++) {
        int64_t sr = sscm_view_stored_row(St, V, ro);
        if (V->eval_mode == SSCM_EVAL_LUT16) sscm_lut_init(&lut, V, ro);
        if (ctx->dtype_tag == SSCM_OK_F32) memset((float *)ctx->Y + ro * ctx->ldy, 0, sizeof(float) * (size_t)K);
        else if (ctx->dtype_tag == SSCM_OK_I64) memset((int64_t *)ctx->Y + ro * ctx->ldy, 0, sizeof(int64_t) * (size_t)K);
        else memset((double *)ctx->Y + ro * ctx->ldy, 0, sizeof(double) * (size_t)K);

        sscm_rec R;
        const uint8_t *buf = sscm_rec_open_mask(St, sr, V->want_mask, &R);
        uint64_t mk = R.tile_mask & V->want_mask;
        for (; mk; mk &= mk - 1ULL) {
            int s = ctz64(mk);
            uint32_t glo = (uint32_t)St->L.tile_col_cuts[s];
            uint32_t U = sscm_tile_cols(St, s);
            uint32_t m = sscm_tile(buf, &R, s, U, sc->ids, sc->vals, sc, NULL);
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
                    if (ctx->dtype_tag == SSCM_OK_I64) {
                        int64_t vi = (V->eval_mode == SSCM_EVAL_RAW)
                                         ? (int64_t)raw_x
                                         : (int64_t)sscm_eval_entry(V, &lut, ro, co, sid, raw_x);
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
        if (sscm_job_stop_often(sc)) return;
    }
}

static int sscm_matmul(
    const sscm_store *St, const sscm_view *V,
    const void *D, int64_t ldd, int ncols, int dtype_tag, int nthreads,
    void *Y, int64_t ldy
) {
    const int64_t M = V->n_out_rows;
    const int64_t K_cols = V->n_out_cols;
    if (M <= 0 || ncols <= 0) return SSCM_OK;
    size_t elem_sz = (dtype_tag == SSCM_OK_F32) ? 4u : 8u;
    if (K_cols == 0 || St->total_nnz == 0ULL || V->want_mask == 0ULL) {
        for (int64_t r = 0; r < M; r++) memset((char *)Y + (size_t)(r * ldy) * elem_sz, 0, elem_sz * (size_t)ncols);
        return SSCM_OK;
    }

    int fast_gt1 = (!V->has_dup_cols &&
                    (dtype_tag == SSCM_OK_F32 || dtype_tag == SSCM_OK_F64) &&
                    (V->vt == SSCM_VT_F64 ||
                     (!V->c_post && (V->vt == SSCM_VT_INT || V->vt == SSCM_VT_F32))));

    int nt = nthreads < 1 ? 1 : (nthreads > SSCM_MAXT ? SSCM_MAXT : nthreads);
    sscm_store St_loc;
    int32_t *tmp_sos = NULL;
    if (sscm_store_with_sos(St, !fast_gt1 && !V->col_of_stored,
                            St->L.tile_col_cuts[St->L.n_tile_cols], nt, &St_loc, &tmp_sos) != SSCM_OK) {
        return SSCM_ENOMEM;
    }

    void *W_st = NULL;
    if (fast_gt1) {
        const int32_t G = St_loc.L.G;
        W_st = calloc((size_t)(G > 0 ? G : 1) * (size_t)ncols, elem_sz);
        if (!W_st) { free(tmp_sos); return SSCM_ENOMEM; }
        if (V->col_of_stored) {
            for (int32_t sid = 0; sid < G; sid++) {
                int32_t co = V->col_of_stored[sid];
                if (co < 0) continue;
                double cm = V->c_post ? V->c_post_st[sid] : 1.0;
                if (dtype_tag == SSCM_OK_F32) {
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
        } else {
            sscm_sos_iter it;
            sscm_sos_iter_init(&it, &St_loc, G);
            const int32_t *chunk;
            int32_t sid0, cnt;
            while (sscm_sos_iter_next(&it, &chunk, &sid0, &cnt)) {
                for (int32_t i = 0; i < cnt; i++) {
                    int32_t sid = sid0 + i;
                    int32_t co = chunk[i];
                    double cm = V->c_post ? V->c_post_st[sid] : 1.0;
                    if (dtype_tag == SSCM_OK_F32) {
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
        }
    }

    int64_t block_rows = 256;
    if (M / block_rows < (int64_t)nt * 2) {
        block_rows = ((M / ((int64_t)nt * 4)) + 63) & ~(int64_t)63;
        if (block_rows < 64) block_rows = 64;
    }
    int64_t n_blocks = (M + block_rows - 1) / block_rows;

    sscm_matmul_ctx ctx;
    memset(&ctx, 0, sizeof(ctx));
    ctx.St = &St_loc;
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

    sscm_scratch_spec spec = {sscm_tile_buf_len(&St_loc), fast_gt1 ? ((size_t)ncols * elem_sz + 64u) : 0u};
    int rc = sscm_parallel_for(n_blocks, nt, St_loc.L.tile_row_shift ? sscm_matmul_item_tr : sscm_matmul_item, &ctx, &spec);
    free(tmp_sos);
    free(W_st);
    return rc;
}

/* ---------------------------------------------------------------- 2. Sparse-RHS SpMM (`sscm_matmul_sparse`) */

static void sscm_matmul_sparse_item(void *vctx, int64_t blk, sscm_scratch *sc) {
    sscm_sp_matmul_ctx *ctx = (sscm_sp_matmul_ctx *)vctx;
    const sscm_store *St = ctx->St;
    const sscm_view *V = ctx->V;
    const int K = ctx->ncols;
    const int64_t r0 = blk * ctx->block_rows;
    const int64_t r1 = (r0 + ctx->block_rows < V->n_out_rows) ? (r0 + ctx->block_rows) : V->n_out_rows;
    sscm_row_lut lut = {0};

    if (ctx->fast_gt1) {
        for (int64_t ro = r0; ro < r1; ro++) {
            int64_t sr = sscm_view_stored_row(St, V, ro);
            if (ctx->dtype_tag == SSCM_OK_F32) {
                memset((float *)ctx->Y + ro * ctx->ldy, 0, sizeof(float) * (size_t)K);
            } else {
                memset((double *)ctx->Y + ro * ctx->ldy, 0, sizeof(double) * (size_t)K);
            }
            sscm_rec R;
            const uint8_t *buf = sscm_rec_open_mask(St, sr, ctx->w_mask, &R);
            uint64_t mk = R.tile_mask & ctx->w_mask;
            if (!mk) continue;

            double w1_d = 1.0;
            if (V->eval_mode == SSCM_EVAL_LUT16) {
                sscm_lut_init(&lut, V, ro);
                w1_d = lut.w1;
            }

            if (ctx->dtype_tag == SSCM_OK_F32) {
                sscm_matmul_sparse_fast_row_f32(ctx, St, V, buf, &R, mk, w1_d, &lut, ro, ctx->st_val_f, sc);
            } else {
                sscm_matmul_sparse_fast_row_f64(ctx, St, V, buf, &R, mk, w1_d, &lut, ro, ctx->st_val_d, sc);
            }
            if (sscm_job_stop_often(sc)) return;
        }
        return;
    }

    for (int64_t ro = r0; ro < r1; ro++) {
        int64_t sr = sscm_view_stored_row(St, V, ro);
        if (ctx->dtype_tag == SSCM_OK_F32) memset((float *)ctx->Y + ro * ctx->ldy, 0, sizeof(float) * (size_t)K);
        else memset((double *)ctx->Y + ro * ctx->ldy, 0, sizeof(double) * (size_t)K);
        if (V->eval_mode == SSCM_EVAL_LUT16) sscm_lut_init(&lut, V, ro);
        sscm_rec R;
        const uint8_t *buf = sscm_rec_open_mask(St, sr, V->want_mask, &R);
        uint64_t mk = R.tile_mask & V->want_mask;
        for (; mk; mk &= mk - 1ULL) {
            int s = ctz64(mk);
            uint32_t glo = (uint32_t)St->L.tile_col_cuts[s];
            uint32_t U = sscm_tile_cols(St, s);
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
        if (sscm_job_stop_often(sc)) return;
    }
}

static int sscm_matmul_sparse(
    const sscm_store *St, const sscm_view *V,
    const int64_t *w_indptr, const int32_t *w_indices, const double *w_data, int64_t w_nnz,
    int ncols, int dtype_tag, int nthreads,
    void *Y, int64_t ldy
) {
    const int64_t M = V->n_out_rows;
    const int64_t K_cols = V->n_out_cols;
    if (M <= 0 || ncols <= 0) return SSCM_OK;
    size_t elem_sz = (dtype_tag == SSCM_OK_F32) ? 4u : 8u;
    if (K_cols <= 0 || w_nnz <= 0 || St->total_nnz == 0ULL || V->want_mask == 0ULL) {
        for (int64_t r = 0; r < M; r++) memset((char *)Y + (size_t)(r * ldy) * elem_sz, 0, elem_sz * (size_t)ncols);
        return SSCM_OK;
    }
    if (w_indptr[0] < 0 || w_indptr[K_cols] > w_nnz) return SSCM_EINVAL;
    for (int64_t c = 0; c < K_cols; c++) {
        if (w_indptr[c] > w_indptr[c + 1]) return SSCM_EINVAL;
    }
    int64_t used_nnz = w_indptr[K_cols];
    for (int64_t p = 0; p < used_nnz; p++) {
        if (w_indices[p] < 0 || w_indices[p] >= ncols) return SSCM_EINVAL;
    }

    int fast_gt1 = (!V->has_dup_cols &&
                    (dtype_tag == SSCM_OK_F32 || dtype_tag == SSCM_OK_F64) &&
                    (V->vt == SSCM_VT_F64 ||
                     (!V->c_post && (V->vt == SSCM_VT_INT || V->vt == SSCM_VT_F32))));

    int nt = nthreads < 1 ? 1 : (nthreads > SSCM_MAXT ? SSCM_MAXT : nthreads);
    sscm_store St_loc;
    int32_t *tmp_sos = NULL;
    if (sscm_store_with_sos(St, !fast_gt1 && !V->col_of_stored,
                            St->L.tile_col_cuts[St->L.n_tile_cols], nt, &St_loc, &tmp_sos) != SSCM_OK) {
        return SSCM_ENOMEM;
    }

    int64_t *st_ptr = NULL;
    int32_t *st_col = NULL;
    double *st_val_d = NULL;
    float *st_val_f = NULL;
    uint64_t w_mask = V->want_mask;

    if (fast_gt1) {
        const int32_t G = St_loc.L.G;
        st_ptr = (int64_t *)calloc((size_t)(G + 1), sizeof(int64_t));
        if (!st_ptr) { free(tmp_sos); return SSCM_ENOMEM; }
        int64_t tot = 0;
        if (V->col_of_stored) {
            for (int32_t sid = 0; sid < G; sid++) {
                int32_t co = V->col_of_stored[sid];
                int64_t deg = (co >= 0) ? (w_indptr[co + 1] - w_indptr[co]) : 0;
                st_ptr[sid] = tot;
                tot += deg;
            }
        } else {
            sscm_sos_iter it;
            sscm_sos_iter_init(&it, &St_loc, G);
            const int32_t *chunk;
            int32_t sid0, cnt;
            while (sscm_sos_iter_next(&it, &chunk, &sid0, &cnt)) {
                for (int32_t i = 0; i < cnt; i++) {
                    int32_t co = chunk[i];
                    int64_t deg = w_indptr[co + 1] - w_indptr[co];
                    st_ptr[sid0 + i] = tot;
                    tot += deg;
                }
            }
        }
        st_ptr[G] = tot;
        if (tot == 0) {
            free(st_ptr);
            free(tmp_sos);
            for (int64_t r = 0; r < M; r++) memset((char *)Y + (size_t)(r * ldy) * elem_sz, 0, elem_sz * (size_t)ncols);
            return SSCM_OK;
        }
        st_col = (int32_t *)malloc(sizeof(int32_t) * (size_t)tot);
        if (dtype_tag == SSCM_OK_F32) st_val_f = (float *)malloc(sizeof(float) * (size_t)tot);
        else st_val_d = (double *)malloc(sizeof(double) * (size_t)tot);
        if (!st_col || (dtype_tag == SSCM_OK_F32 ? !st_val_f : !st_val_d)) {
            free(st_ptr); free(st_col); free(st_val_d); free(st_val_f); free(tmp_sos);
            return SSCM_ENOMEM;
        }
        if (V->col_of_stored) {
            for (int32_t sid = 0; sid < G; sid++) {
                int32_t co = V->col_of_stored[sid];
                if (co < 0) continue;
                int64_t p0 = w_indptr[co], p1 = w_indptr[co + 1];
                if (p0 >= p1) continue;
                double cm = V->c_post ? V->c_post_st[sid] : 1.0;
                int64_t dst = st_ptr[sid];
                for (int64_t p = p0; p < p1; p++, dst++) {
                    st_col[dst] = w_indices[p];
                    if (dtype_tag == SSCM_OK_F32) st_val_f[dst] = (float)(w_data[p] * cm);
                    else st_val_d[dst] = w_data[p] * cm;
                }
            }
        } else {
            sscm_sos_iter it;
            sscm_sos_iter_init(&it, &St_loc, G);
            const int32_t *chunk;
            int32_t sid0, cnt;
            while (sscm_sos_iter_next(&it, &chunk, &sid0, &cnt)) {
                for (int32_t i = 0; i < cnt; i++) {
                    int32_t sid = sid0 + i;
                    int32_t co = chunk[i];
                    int64_t p0 = w_indptr[co], p1 = w_indptr[co + 1];
                    if (p0 >= p1) continue;
                    double cm = V->c_post ? V->c_post_st[sid] : 1.0;
                    int64_t dst = st_ptr[sid];
                    for (int64_t p = p0; p < p1; p++, dst++) {
                        st_col[dst] = w_indices[p];
                        if (dtype_tag == SSCM_OK_F32) st_val_f[dst] = (float)(w_data[p] * cm);
                        else st_val_d[dst] = w_data[p] * cm;
                    }
                }
            }
        }
        w_mask = 0ULL;
        for (int s = 0; s < St_loc.L.n_tile_cols; s++) {
            if (st_ptr[St_loc.L.tile_col_cuts[s + 1]] > st_ptr[St_loc.L.tile_col_cuts[s]]) w_mask |= (1ULL << s);
        }
        w_mask &= V->want_mask;
    }

    int64_t block_rows = 256;
    if (M / block_rows < (int64_t)nt * 2) {
        block_rows = ((M / ((int64_t)nt * 4)) + 63) & ~(int64_t)63;
        if (block_rows < 64) block_rows = 64;
    }
    int64_t n_blocks = (M + block_rows - 1) / block_rows;

    sscm_sp_matmul_ctx ctx = {
        &St_loc, V, dtype_tag, ncols, fast_gt1, w_mask,
        w_indptr, w_indices, w_data,
        st_ptr, st_col, st_val_d, st_val_f,
        Y, ldy, block_rows
    };
    sscm_scratch_spec spec = {sscm_tile_buf_len(&St_loc), 0u};
    int rc = sscm_parallel_for(n_blocks, nt, St_loc.L.tile_row_shift ? sscm_matmul_sparse_item_tr : sscm_matmul_sparse_item, &ctx, &spec);

    free(tmp_sos);
    free(st_ptr);
    free(st_col);
    free(st_val_d);
    free(st_val_f);
    return rc;
}

/* ---------------------------------------------------------------- 3. RMatmul (`sscm_rmatmul`: Z = V^T @ U) */

static void sscm_rmatmul_item(void *vctx, int64_t blk, sscm_scratch *sc) {
    sscm_rmatmul_ctx *ctx = (sscm_rmatmul_ctx *)vctx;
    if (sc->slot >= ctx->n_slots) return;
    const sscm_store *St = ctx->St;
    const sscm_view *V = ctx->V;
    const int kt = ctx->kt;
    const int k0 = ctx->k0;
    const int64_t r0 = blk * ctx->block_rows;
    const int64_t r1 = (r0 + ctx->block_rows < V->n_out_rows) ? (r0 + ctx->block_rows) : V->n_out_rows;
    size_t elem_sz = (ctx->dtype_tag == SSCM_OK_F32) ? 4u : 8u;
    void *Z_loc = (char *)ctx->slot_Z + (size_t)sc->slot * (size_t)ctx->slot_rows * (size_t)kt * elem_sz;

    sscm_row_lut lut = {0};

    if (ctx->fast_gt1) {
        for (int64_t ro = r0; ro < r1; ro++) {
            int64_t sr = sscm_view_stored_row(St, V, ro);
            sscm_rec R;
            const uint8_t *buf = sscm_rec_open_mask(St, sr, V->want_mask, &R);
            uint64_t mk = R.tile_mask & V->want_mask;
            if (!mk) continue;

            double w1_d = 1.0;
            if (V->eval_mode == SSCM_EVAL_LUT16) {
                sscm_lut_init(&lut, V, ro);
                w1_d = lut.w1;
            }

            if (ctx->dtype_tag == SSCM_OK_F32) {
                sscm_rmatmul_fast_row_f32(ctx, St, V, buf, &R, mk, w1_d, &lut, ro, Z_loc, sc);
            } else {
                sscm_rmatmul_fast_row_f64(ctx, St, V, buf, &R, mk, w1_d, &lut, ro, Z_loc, sc);
            }
            if (sscm_job_stop_often(sc)) return;
        }
        return;
    }

    /* General exact path into `Z_loc[n_out_cols, kt]` */
    for (int64_t ro = r0; ro < r1; ro++) {
        int64_t sr = sscm_view_stored_row(St, V, ro);
        if (V->eval_mode == SSCM_EVAL_LUT16) sscm_lut_init(&lut, V, ro);
        sscm_rec R;
        const uint8_t *buf = sscm_rec_open_mask(St, sr, V->want_mask, &R);
        uint64_t mk = R.tile_mask & V->want_mask;
        for (; mk; mk &= mk - 1ULL) {
            int s = ctz64(mk);
            uint32_t glo = (uint32_t)St->L.tile_col_cuts[s];
            uint32_t U = sscm_tile_cols(St, s);
            uint32_t m = sscm_tile(buf, &R, s, U, sc->ids, sc->vals, sc, NULL);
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
                    if (ctx->dtype_tag == SSCM_OK_I64) {
                        int64_t vi = (V->eval_mode == SSCM_EVAL_RAW)
                                         ? (int64_t)raw_x
                                         : (int64_t)sscm_eval_entry(V, &lut, ro, co, sid, raw_x);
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
        if (sscm_job_stop_often(sc)) return;
    }
}

typedef struct {
    const sscm_store *St;
    const sscm_view *V;
    int64_t w0;
    int64_t nw;
    sscm_rec *win_R;
    const uint8_t **win_buf;
    double *win_w1;
    uint64_t *blk_masks;
} sscm_rmm_open_ctx;

static void sscm_rmm_open_item(void *vctx, int64_t blk, sscm_scratch *sc) {
    (void)sc;
    sscm_rmm_open_ctx *ctx = (sscm_rmm_open_ctx *)vctx;
    const sscm_store *St = ctx->St;
    const sscm_view *V = ctx->V;
    int64_t i0 = blk * 64;
    int64_t i1 = (i0 + 64 < ctx->nw) ? (i0 + 64) : ctx->nw;
    uint64_t m_or = 0ULL;
    sscm_row_lut lut = {0};
    uint16_t blk_codes[64];
    if (V->w1_dict && V->eval_mode == SSCM_EVAL_LUT16) {
        sscm_svec_get_block64((const sscm_svec *)V->op_vec_codes[0], ctx->w0 + i0, (int)(i1 - i0), blk_codes);
    }

    for (int64_t i = i0; i < i1; i++) {
        int64_t ro = ctx->w0 + i;
        int64_t sr = sscm_view_stored_row(St, V, ro);
        ctx->win_buf[i] = sscm_rec_open_mask(St, sr, V->want_mask, &ctx->win_R[i]);
        uint64_t mk = ctx->win_R[i].tile_mask & V->want_mask;
        m_or |= mk;
        if (!mk || V->eval_mode != SSCM_EVAL_LUT16) {
            ctx->win_w1[i] = 1.0;
        } else if (SSCM_LIKELY(V->w1_dict != NULL)) {
            ctx->win_w1[i] = V->w1_dict[blk_codes[i - i0]];
        } else {
            sscm_lut_init(&lut, V, ro);
            ctx->win_w1[i] = lut.w1;
        }
    }
    ctx->blk_masks[blk] = m_or;
}

static void sscm_rmm_seg_item(void *vctx, int64_t tid, sscm_scratch *sc) {
    sscm_rmm_seg_ctx *ctx = (sscm_rmm_seg_ctx *)vctx;
    const sscm_store *St = ctx->St;
    const sscm_view *V = ctx->V;
    const sscm_rmm_task *tk = &ctx->tasks[tid];
    const int s = tk->s;
    const int64_t i0 = tk->i0, i1 = tk->i1;
    if (i0 >= i1) return;

    const int kt = ctx->kt;
    const uint32_t glo = (uint32_t)St->L.tile_col_cuts[s];
    const uint32_t U = sscm_tile_cols(St, s);
    const int tile_col_all = V->col_of_stored ? V->tile_col_all[s] : 1;
    const size_t elem_sz = (ctx->dtype_tag == SSCM_OK_F32) ? 4u : 8u;
    const int use_zseg = (U <= SSCM_RMM_SEG_CAP) && (tk->needs_lock || (uint32_t)(i1 - i0) >= (U >> 3));

    void *u_w1_buf = sc->extra;
    void *Z_seg = (char *)sc->extra + 512u;
    if (use_zseg) memset(Z_seg, 0, (size_t)U * (size_t)kt * elem_sz);

    if (ctx->dtype_tag == SSCM_OK_F32) {
        sscm_rmm_seg_run_f32(ctx, St, V, tk, glo, U, tile_col_all, use_zseg, u_w1_buf, Z_seg, sc);
    } else {
        sscm_rmm_seg_run_f64(ctx, St, V, tk, glo, U, tile_col_all, use_zseg, u_w1_buf, Z_seg, sc);
    }
}

static int sscm_rmatmul(
    const sscm_store *St, const sscm_view *V,
    const void *U_mat, int64_t ldu, int ncols, int dtype_tag, int nthreads,
    void *Z, int64_t ldz
) {
    const int64_t M = V->n_out_rows;
    const int64_t K_cols = V->n_out_cols;
    if (K_cols <= 0 || ncols <= 0) return SSCM_OK;
    size_t elem_sz = (dtype_tag == SSCM_OK_F32) ? 4u : 8u;
    for (int64_t c = 0; c < K_cols; c++) memset((char *)Z + (size_t)(c * ldz) * elem_sz, 0, elem_sz * (size_t)ncols);
    if (M == 0 || St->total_nnz == 0ULL || V->want_mask == 0ULL) return SSCM_OK;

    int fast_gt1 = (!V->has_dup_cols &&
                    (dtype_tag == SSCM_OK_F32 || dtype_tag == SSCM_OK_F64) &&
                    (V->vt == SSCM_VT_F64 ||
                     (!V->c_post && (V->vt == SSCM_VT_INT || V->vt == SSCM_VT_F32))));

    int nt = nthreads < 1 ? 1 : (nthreads > SSCM_MAXT ? SSCM_MAXT : nthreads);
    int need_rmm_sos = (!V->col_of_stored) &&
                       ((!St->L.tile_row_shift && fast_gt1) ? (St->max_tile_u > SSCM_RMM_SEG_CAP) : (!fast_gt1));
    sscm_store St_loc;
    int32_t *tmp_sos = NULL;
    if (sscm_store_with_sos(St, need_rmm_sos, St->L.tile_col_cuts[St->L.n_tile_cols], nt, &St_loc, &tmp_sos) != SSCM_OK) {
        return SSCM_ENOMEM;
    }
    St = &St_loc;

    if (!St->L.tile_row_shift && fast_gt1) {
        /* Windowed single-pass tile-owned `rSpMM`: decodes store 1x for all `ncols <= 64` regardless of `G`! */
        const int64_t W_ROWS = 4096;
        int64_t nw_cap = (M < W_ROWS) ? M : W_ROWS;
        int kt_max = (ncols <= 64) ? ncols : 64;
        uint32_t U_buf = (St->max_tile_u < SSCM_RMM_SEG_CAP) ? St->max_tile_u : SSCM_RMM_SEG_CAP;

        sscm_rec *win_R = (sscm_rec *)malloc(sizeof(sscm_rec) * (size_t)nw_cap);
        const uint8_t **win_buf = (const uint8_t **)malloc(sizeof(const uint8_t *) * (size_t)nw_cap);
        double *win_w1 = (double *)malloc(sizeof(double) * (size_t)nw_cap);
        int max_p = (nt <= 32) ? nt : 32;
        if (max_p < 1) max_p = 1;
        sscm_rmm_task *tasks = (sscm_rmm_task *)malloc(sizeof(sscm_rmm_task) * (size_t)(SSCM_MAX_TILE_COLS * max_p));
        if (!win_R || !win_buf || !win_w1 || !tasks) {
            free(win_R); free((void *)win_buf); free(win_w1); free(tasks); free(tmp_sos);
            return SSCM_ENOMEM;
        }

        sscm_mutex seg_mu[SSCM_MAX_TILE_COLS];
        for (int s = 0; s < SSCM_MAX_TILE_COLS; s++) mutex_init(&seg_mu[s]);
        uint64_t blk_masks[64];

        sscm_scratch_spec seg_spec = {
            sscm_tile_buf_len(St),
            512u + (size_t)U_buf * (size_t)kt_max * elem_sz + 64u
        };

        int rc = SSCM_OK;
        for (int64_t w0 = 0; w0 < M; w0 += W_ROWS) {
            int64_t nw = (M - w0 < W_ROWS) ? (M - w0) : W_ROWS;
            int64_t n_open_blks = (nw + 63) / 64;
            int nt_open = ((int64_t)nt < n_open_blks) ? nt : (int)n_open_blks;
            if (nt_open < 1) nt_open = 1;

            sscm_rmm_open_ctx octx = {St, V, w0, nw, win_R, win_buf, win_w1, blk_masks};
            rc = sscm_parallel_for(n_open_blks, nt_open, sscm_rmm_open_item, &octx, NULL);
            if (rc != SSCM_OK) break;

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
                uint32_t U = sscm_tile_cols(St, s);
                int Ps = (U <= SSCM_RMM_SEG_CAP) ? P_base : 1;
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
                sscm_rmm_seg_ctx sctx = {
                    St, V, dtype_tag, k0, kt, w0,
                    win_R, win_buf, win_w1,
                    U_mat, ldu, Z, ldz,
                    tasks, seg_mu
                };
                rc = sscm_parallel_for(n_tasks, nt_seg, sscm_rmm_seg_item, &sctx, &seg_spec);
                if (rc != SSCM_OK) break;
            }
            if (rc != SSCM_OK) break;
        }

        free(win_R);
        free((void *)win_buf);
        free(win_w1);
        free(tasks);
        free(tmp_sos);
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
    if (!slot_Z) { free(tmp_sos); return SSCM_ENOMEM; }

    int64_t block_rows = 1024;
    if (M / block_rows < (int64_t)nt * 2) {
        block_rows = M / ((int64_t)nt * 4);
        if (St->L.tile_row_shift > 0) block_rows = (block_rows + 63) & ~(int64_t)63;
        if (block_rows < 64) block_rows = 64;
    }
    int64_t n_blocks = (M + block_rows - 1) / block_rows;

    int rc = SSCM_OK;
    for (int k0 = 0; k0 < ncols; k0 += kt_max) {
        int kt = (ncols - k0 < kt_max) ? (ncols - k0) : kt_max;
        memset(slot_Z, 0, bytes_per_col * (size_t)kt);

        sscm_rmatmul_ctx ctx;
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

        sscm_scratch_spec spec = {sscm_tile_buf_len(St), fast_gt1 ? ((size_t)kt * elem_sz + 64u) : 0u};
        rc = sscm_parallel_for(n_blocks, nt, St->L.tile_row_shift ? sscm_rmatmul_item_tr : sscm_rmatmul_item, &ctx, &spec);
        if (rc != SSCM_OK) break;

        /* Reduce across slots & scatter/scale to `Z[:, k0 .. k0 + kt)` */
        if (fast_gt1) {
            const int32_t G = St->L.G;
            if (V->col_of_stored) {
                for (int32_t sid = 0; sid < G; sid++) {
                    int32_t co = V->col_of_stored[sid];
                    if (co < 0) continue;
                    double cm = V->c_post ? V->c_post_st[sid] : 1.0;
                    if (dtype_tag == SSCM_OK_F32) {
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
                sscm_sos_iter it;
                sscm_sos_iter_init(&it, St, G);
                const int32_t *chunk;
                int32_t sid0, cnt;
                while (sscm_sos_iter_next(&it, &chunk, &sid0, &cnt)) {
                    for (int32_t i = 0; i < cnt; i++) {
                        int32_t sid = sid0 + i;
                        int32_t co = chunk[i];
                        double cm = V->c_post ? V->c_post_st[sid] : 1.0;
                        if (dtype_tag == SSCM_OK_F32) {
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
                }
            }
        } else {
            for (int64_t co = 0; co < K_cols; co++) {
                if (dtype_tag == SSCM_OK_I64) {
                    int64_t *dst = (int64_t *)Z + co * ldz + k0;
                    for (int s = 0; s < n_slots; s++) {
                        const int64_t *src = (const int64_t *)slot_Z + ((size_t)s * (size_t)slot_rows + (size_t)co) * (size_t)kt;
                        for (int k = 0; k < kt; k++) dst[k] += src[k];
                    }
                } else if (dtype_tag == SSCM_OK_F32) {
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

    free(tmp_sos);
    free(slot_Z);
    return rc;
}

/* ---------------------------------------------------------------- 4. Shifted F32 PCA Panel (`sscm_dense_f32_shifted`) */

/* Shifted dense `float32` chunk materializer for out-of-core `SSYRK` PCA:
   fills `out_f32[(ro - r_start) * G_out + co] = V[ro, co] - shift[co]` for `ro in [r_start, r_end)`
   and optionally accumulates exact `float64` `out_col_sum[G_out]` of `V[ro, co]` (unshifted). */
typedef struct {
    const sscm_store *St;
    const sscm_view *V;
    int64_t r_start;
    int64_t r_end;
    const float *neg_shift; /* [G_out] `-shift[co]`, or NULL */
    float *out_f32;
    int n_slots;
    double *slot_csum;      /* [n_slots * G_out] or NULL */
    int64_t block_rows;
} sscm_shifted_ctx;

static void sscm_shifted_item(void *vctx, int64_t blk, sscm_scratch *sc) {
    sscm_shifted_ctx *ctx = (sscm_shifted_ctx *)vctx;
    const sscm_store *St = ctx->St;
    const sscm_view *V = ctx->V;
    const int64_t G_out = V->n_out_cols;
    const int row_uniform_one = (V->eval_mode != SSCM_EVAL_INLINE && !V->c_post);
    const int is_raw = (V->eval_mode == SSCM_EVAL_RAW);
    const int64_t ro0 = ctx->r_start + blk * ctx->block_rows;
    const int64_t ro1 = (ro0 + ctx->block_rows < ctx->r_end) ? (ro0 + ctx->block_rows) : ctx->r_end;
    double *csum = (ctx->slot_csum && sc->slot < ctx->n_slots) ? (ctx->slot_csum + (size_t)sc->slot * (size_t)G_out) : NULL;

    sscm_row_lut lut = {0};
    for (int64_t ro = ro0; ro < ro1; ro++) {
        float *row_p = ctx->out_f32 + (ro - ctx->r_start) * G_out;
        if (ctx->neg_shift) {
            memcpy(row_p, ctx->neg_shift, sizeof(float) * (size_t)G_out);
        } else {
            memset(row_p, 0, sizeof(float) * (size_t)G_out);
        }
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
            if (row_uniform_one) {
                size_t vpos = 0u;
                uint32_t m = sscm_tile(buf, &R, s, U, sc->ids, NULL, sc, &vpos);
                if (!m) continue;
                sscm_vh H;
                sscm_vhdr(buf, vpos, R.tile_end[s], m, &H);
                if (H.all_ones) {
                    if (!V->col_of_stored) {
                        const int32_t *SSCM_RESTRICT sos = St->L.src_of_stored;
                        for (uint32_t j = 0; j < m; j++) {
                            int32_t sid = (int32_t)(glo + sc->ids[j]);
                            row_p[sos[sid]] += w1_f32;
                            if (csum) csum[sid] += w1_d;
                        }
                    } else if (!V->has_dup_cols) {
                        const int32_t *SSCM_RESTRICT cos = V->col_of_stored;
                        for (uint32_t j = 0; j < m; j++) {
                            int32_t co = cos[glo + sc->ids[j]];
                            if (co < 0) continue;
                            row_p[co] += w1_f32;
                            if (csum) csum[co] += w1_d;
                        }
                    } else {
                        for (uint32_t j = 0; j < m; j++) {
                            int32_t sid = (int32_t)(glo + sc->ids[j]);
                            for (int64_t d = V->col_dup_ptr[sid]; d < V->col_dup_ptr[sid + 1]; d++) {
                                int32_t co = V->col_dup_out[d];
                                row_p[co] += w1_f32;
                                if (csum) csum[co] += w1_d;
                            }
                        }
                    }
                    continue;
                }
                sscm_values_from_vh(buf, &H, m, sc->vals);
                if (!V->col_of_stored) {
                    const int32_t *SSCM_RESTRICT sos = St->L.src_of_stored;
                    if (!csum) {
                        float vchunk_f[64];
                        for (uint32_t o = 0; o < m; o += 64u) {
                            unsigned e = (m - o < 64u) ? (m - o) : 64u;
                            if (is_raw) {
                                for (unsigned j = 0; j < e; j++) row_p[sos[glo + sc->ids[o + j]]] += (float)sc->vals[o + j];
                            } else {
                                sscm_eval_lut_chunk_f32(&lut, V, sc->vals + o, vchunk_f, e);
                                for (unsigned j = 0; j < e; j++) row_p[sos[glo + sc->ids[o + j]]] += vchunk_f[j];
                            }
                        }
                    } else {
                        double vchunk_d[64];
                        for (uint32_t o = 0; o < m; o += 64u) {
                            unsigned e = (m - o < 64u) ? (m - o) : 64u;
                            if (is_raw) vmath_u32_to_f64(sc->vals + o, vchunk_d, e);
                            else sscm_eval_lut_chunk_f64(&lut, V, sc->vals + o, vchunk_d, e);
                            for (unsigned j = 0; j < e; j++) {
                                int32_t sid = (int32_t)(glo + sc->ids[o + j]);
                                double vd = vchunk_d[j];
                                row_p[sos[sid]] += (float)vd;
                                csum[sid] += vd;
                            }
                        }
                    }
                } else if (!V->has_dup_cols) {
                    const int32_t *SSCM_RESTRICT cos = V->col_of_stored;
                    int32_t sel_co[64];
                    uint32_t sel_v[64];
                    double vchunk_d[64];
                    float vchunk_f[64];
                    if (!csum) {
                        if (is_raw) {
                            for (uint32_t j = 0; j < m; j++) {
                                int32_t co = cos[glo + sc->ids[j]];
                                if (co >= 0) row_p[co] += (float)sc->vals[j];
                            }
                        } else {
                            unsigned ns = 0u;
                            for (uint32_t j = 0; j < m; j++) {
                                int32_t co = cos[glo + sc->ids[j]];
                                if (co < 0) continue;
                                sel_co[ns] = co;
                                sel_v[ns] = sc->vals[j];
                                if (++ns == 64u) {
                                    sscm_eval_lut_chunk_f32(&lut, V, sel_v, vchunk_f, 64u);
                                    for (unsigned u = 0; u < 64u; u++) row_p[sel_co[u]] += vchunk_f[u];
                                    ns = 0u;
                                }
                            }
                            if (ns > 0u) {
                                sscm_eval_lut_chunk_f32(&lut, V, sel_v, vchunk_f, ns);
                                for (unsigned u = 0; u < ns; u++) row_p[sel_co[u]] += vchunk_f[u];
                            }
                        }
                    } else {
                        if (is_raw) {
                            for (uint32_t j = 0; j < m; j++) {
                                int32_t co = cos[glo + sc->ids[j]];
                                if (co < 0) continue;
                                double vd = (double)sc->vals[j];
                                row_p[co] += (float)vd;
                                csum[co] += vd;
                            }
                        } else {
                            unsigned ns = 0u;
                            for (uint32_t j = 0; j < m; j++) {
                                int32_t co = cos[glo + sc->ids[j]];
                                if (co < 0) continue;
                                sel_co[ns] = co;
                                sel_v[ns] = sc->vals[j];
                                if (++ns == 64u) {
                                    sscm_eval_lut_chunk_f64(&lut, V, sel_v, vchunk_d, 64u);
                                    for (unsigned u = 0; u < 64u; u++) {
                                        int32_t c = sel_co[u];
                                        double vd = vchunk_d[u];
                                        row_p[c] += (float)vd;
                                        csum[c] += vd;
                                    }
                                    ns = 0u;
                                }
                            }
                            if (ns > 0u) {
                                sscm_eval_lut_chunk_f64(&lut, V, sel_v, vchunk_d, ns);
                                for (unsigned u = 0; u < ns; u++) {
                                    int32_t c = sel_co[u];
                                    double vd = vchunk_d[u];
                                    row_p[c] += (float)vd;
                                    csum[c] += vd;
                                }
                            }
                        }
                    }
                } else {
                    for (uint32_t j = 0; j < m; j++) {
                        int32_t sid = (int32_t)(glo + sc->ids[j]);
                        uint32_t rx = sc->vals[j];
                        double vd = (rx == 1u) ? w1_d : (is_raw ? (double)rx : sscm_lut_eval_row(&lut, V, rx));
                        for (int64_t d = V->col_dup_ptr[sid]; d < V->col_dup_ptr[sid + 1]; d++) {
                            int32_t co = V->col_dup_out[d];
                            row_p[co] += (float)vd;
                            if (csum) csum[co] += vd;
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
                double vchunk_d[64];
                if (!V->col_of_stored) {
                    const int32_t *SSCM_RESTRICT sos = St->L.src_of_stored;
                    for (uint32_t o = 0; o < m; o += 64u) {
                        unsigned e = (m - o < 64u) ? (m - o) : 64u;
                        const uint32_t *id = sc->ids + o;
                        const uint32_t *vc = H.all_ones ? NULL : (sc->vals + o);
                        sscm_eval_seg_chunk_f64(V, &lut, ro, glo, id, vc, e, 1, vchunk_d);
                        for (unsigned j = 0; j < e; j++) {
                            int32_t sid = (int32_t)(glo + id[j]);
                            double vd = vchunk_d[j];
                            row_p[sos[sid]] += (float)vd;
                            if (csum) csum[sid] += vd;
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
                                int32_t c = sel_co[u];
                                double vd = vchunk_d[u];
                                row_p[c] += (float)vd;
                                if (csum) csum[c] += vd;
                            }
                            ns = 0u;
                        }
                    }
                    if (ns > 0u) {
                        sscm_eval_sids_chunk_f64(V, &lut, ro, sel_sid, H.all_ones ? NULL : sel_v, ns, 1, vchunk_d);
                        for (unsigned u = 0; u < ns; u++) {
                            int32_t c = sel_co[u];
                            double vd = vchunk_d[u];
                            row_p[c] += (float)vd;
                            if (csum) csum[c] += vd;
                        }
                    }
                }
                continue;
            }
            uint32_t m = sscm_tile(buf, &R, s, U, sc->ids, sc->vals, sc, NULL);
            for (uint32_t j = 0; j < m; j++) {
                int32_t sid = (int32_t)(glo + sc->ids[j]);
                uint32_t rx = sc->vals[j];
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
        if (sscm_job_stop_often(sc)) return;
    }
}

static int sscm_dense_f32_shifted(
    const sscm_store *St, const sscm_view *V,
    int64_t r_start, int64_t r_end,
    const double *shift, /* [G_out] or NULL */
    int nthreads,
    float *out_f32,      /* [(r_end - r_start) * G_out] */
    double *accum_col_sum/* [G_out] accumulated, or NULL */
) {
    const int64_t G_out = V->n_out_cols;
    if (r_start < 0 || r_end < r_start || r_end > V->n_out_rows) return SSCM_EINVAL;
    int64_t nrows = r_end - r_start;
    if (nrows == 0 || G_out == 0) return SSCM_OK;

    float *neg_shift = NULL;
    if (shift) {
        neg_shift = (float *)malloc(sizeof(float) * (size_t)G_out);
        if (!neg_shift) return SSCM_ENOMEM;
        for (int64_t c = 0; c < G_out; c++) neg_shift[c] = (float)(-shift[c]);
    }

    int nt = nthreads < 1 ? 1 : (nthreads > SSCM_MAXT ? SSCM_MAXT : nthreads);
    sscm_store St_loc;
    int32_t *tmp_sos = NULL;
    if (sscm_store_with_sos(St, !V->col_of_stored, (int32_t)G_out, nt, &St_loc, &tmp_sos) != SSCM_OK) {
        free(neg_shift);
        return SSCM_ENOMEM;
    }

    int n_slots = nt + 2;
    double *slot_csum = NULL;
    if (accum_col_sum) {
        slot_csum = (double *)calloc((size_t)n_slots * (size_t)G_out, sizeof(double));
        if (!slot_csum) { free(tmp_sos); free(neg_shift); return SSCM_ENOMEM; }
    }

    int64_t block_rows = 128;
    if (nrows / block_rows < (int64_t)nt * 2) {
        block_rows = nrows / ((int64_t)nt * 4);
        if (block_rows < 16) block_rows = 16;
    }
    int64_t n_blocks = (nrows + block_rows - 1) / block_rows;
    sscm_shifted_ctx ctx = {&St_loc, V, r_start, r_end, neg_shift, out_f32, n_slots, slot_csum, block_rows};
    sscm_scratch_spec spec = {sscm_tile_buf_len(&St_loc), 0u};
    int rc = sscm_parallel_for(n_blocks, nt, St_loc.L.tile_row_shift ? sscm_shifted_item_tr : sscm_shifted_item, &ctx, &spec);
    if (rc == 0 && accum_col_sum) {
        for (int s = 1; s < n_slots; s++) {
            const double *src = slot_csum + (size_t)s * (size_t)G_out;
            for (int64_t c = 0; c < G_out; c++) slot_csum[c] += src[c];
        }
        if (!V->col_of_stored) {
            const int32_t *src_of = St_loc.L.src_of_stored;
            for (int64_t sid = 0; sid < G_out; sid++) accum_col_sum[src_of[sid]] += slot_csum[sid];
        } else {
            for (int64_t c = 0; c < G_out; c++) accum_col_sum[c] += slot_csum[c];
        }
    }
    free(tmp_sos);
    free(slot_csum);
    free(neg_shift);
    return rc;
}

/* ---------------------------------------------------------------- 5. Sparse Upper-Triangle Gram (`sscm_gram_csr`) */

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
} sscm_gram_csr_ctx;

static void sscm_gram_csr_item(void *vctx, int64_t tile, sscm_scratch *sc) {
    sscm_gram_csr_ctx *ctx = (sscm_gram_csr_ctx *)vctx;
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
        if ((r & 255) == 0 && sscm_job_stop_often(sc)) return;
    }
}

static int sscm_gram_csr(
    int64_t nrows, int32_t ncols,
    const int64_t *indptr, const int32_t *indices, const void *data, int is_f32,
    int nthreads, double *accum_gram /* [ncols * ncols] */
) {
    if (nrows <= 0 || ncols <= 0) return SSCM_OK;
    int nt = nthreads < 1 ? 1 : (nthreads > SSCM_MAXT ? SSCM_MAXT : nthreads);
    int32_t tile_cols = ncols / (nt * 8);
    if (tile_cols < 8) tile_cols = 8;
    if (tile_cols > 128) tile_cols = 128;
    int64_t n_tiles = (ncols + tile_cols - 1) / tile_cols;
    sscm_gram_csr_ctx ctx = {nrows, ncols, indptr, indices, data, is_f32, tile_cols, accum_gram};
    int rc = sscm_parallel_for(n_tiles, nt, sscm_gram_csr_item, &ctx, NULL);
    if (rc != SSCM_OK) return rc;
    for (int32_t i = 0; i < ncols; i++) {
        for (int32_t j = 0; j < i; j++) {
            accum_gram[(size_t)i * (size_t)ncols + (size_t)j] = accum_gram[(size_t)j * (size_t)ncols + (size_t)i];
        }
    }
    return SSCM_OK;
}

#endif /* SSCM_OPS_SPMM_H */
