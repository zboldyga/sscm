/* ops_spmm.h: SpMM (`sscm_matmul`), sparse-RHS SpMM (`sscm_matmul_sparse`), transposed rSpMM (`sscm_rmatmul`),
   shifted `float32` PCA panel decode (`sscm_dense_f32_shifted`), and symmetric CSR Gram (`sscm_gram_csr`). */
#ifndef SSCM_OPS_SPMM_H
#define SSCM_OPS_SPMM_H

#define SSCM_KMC 64
#define SSCM_RMM_SEG_CAP 16384u
#define SSCM_RMM_TAPE_ROWS 4096u
#define SSCM_RMM_TAPE_NNZ 65536u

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
    uint16_t *act_i;   /* [SSCM_RMM_TAPE_ROWS] */
    uint32_t *row_eq;  /* [SSCM_RMM_TAPE_ROWS + 1] */
    uint32_t *row_gt;  /* [SSCM_RMM_TAPE_ROWS + 1] */
    uint16_t *eq_ids;  /* [SSCM_RMM_TAPE_NNZ] */
    uint16_t *gt_ids;  /* [SSCM_RMM_TAPE_NNZ] */
    void *gt_vals;     /* [SSCM_RMM_TAPE_NNZ * elem_sz] */
} sscm_rmm_tape;

typedef struct {
    const sscm_store *St;
    const sscm_view *V;
    int dtype_tag;
    int ncols;
    int kt_max;
    int n_panels;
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
    void *ws_pool;
    int n_ws_slots;
    size_t ws_stride;
    size_t u_w1_bytes;
    size_t zseg_bytes;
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
        W_st = malloc((size_t)(G > 0 ? G : 1) * (size_t)ncols * elem_sz);
        if (!W_st) { free(tmp_sos); return SSCM_ENOMEM; }
        int32_t tile_sos_stk[4096];
        int32_t *tile_sos_heap = NULL;
        size_t tile_sos_cap = 4096u;
        for (uint64_t mk = V->want_mask; mk; mk &= mk - 1ULL) {
            int s = ctz64(mk);
            int32_t s0 = St_loc.L.tile_col_cuts[s], s1 = St_loc.L.tile_col_cuts[s + 1];
            int32_t u_s = s1 - s0;
            if (u_s <= 0) continue;
            const int32_t *tile_sos = NULL;
            if (!V->col_of_stored) {
                int32_t *dst_sos = tile_sos_heap ? tile_sos_heap : tile_sos_stk;
                if ((size_t)u_s > tile_sos_cap) {
                    int32_t *nb = (int32_t *)realloc(tile_sos_heap, (size_t)u_s * sizeof(int32_t));
                    if (!nb) {
                        free(tile_sos_heap);
                        free(W_st);
                        free(tmp_sos);
                        return SSCM_ENOMEM;
                    }
                    tile_sos_heap = nb;
                    tile_sos_cap = (size_t)u_s;
                    dst_sos = nb;
                }
                sscm_sos_decode_tile(&St_loc, s, dst_sos);
                tile_sos = dst_sos;
            }
            for (int32_t sid = s0; sid < s1; sid++) {
                int32_t co = V->col_of_stored ? V->col_of_stored[sid] : tile_sos[sid - s0];
                void *dst = (char *)W_st + (size_t)sid * (size_t)ncols * elem_sz;
                if (co < 0) {
                    memset(dst, 0, (size_t)ncols * elem_sz);
                    continue;
                }
                double cm = V->c_post ? V->c_post_st[sid] : 1.0;
                if (dtype_tag == SSCM_OK_F32) {
                    float *df = (float *)dst;
                    const float *src = (const float *)D + (int64_t)co * ldd;
                    float cmf = (float)cm;
                    for (int k = 0; k < ncols; k++) df[k] = src[k] * cmf;
                } else {
                    double *dd = (double *)dst;
                    const double *src = (const double *)D + (int64_t)co * ldd;
                    for (int k = 0; k < ncols; k++) dd[k] = src[k] * cm;
                }
            }
        }
        free(tile_sos_heap);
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

static inline size_t sscm_rmm_tape_bytes(size_t elem_sz) {
    return ((SSCM_RMM_TAPE_ROWS * sizeof(uint16_t) + 63u) & ~(size_t)63u) +
           2u * (((SSCM_RMM_TAPE_ROWS + 1u) * sizeof(uint32_t) + 63u) & ~(size_t)63u) +
           2u * ((SSCM_RMM_TAPE_NNZ * sizeof(uint16_t) + 63u) & ~(size_t)63u) +
           ((SSCM_RMM_TAPE_NNZ * elem_sz + 63u) & ~(size_t)63u);
}

static inline void sscm_rmm_carve_tape(char *p, sscm_rmm_tape *tp) {
    tp->act_i = (uint16_t *)p;  p += (SSCM_RMM_TAPE_ROWS * sizeof(uint16_t) + 63u) & ~(size_t)63u;
    tp->row_eq = (uint32_t *)p; p += ((SSCM_RMM_TAPE_ROWS + 1u) * sizeof(uint32_t) + 63u) & ~(size_t)63u;
    tp->row_gt = (uint32_t *)p; p += ((SSCM_RMM_TAPE_ROWS + 1u) * sizeof(uint32_t) + 63u) & ~(size_t)63u;
    tp->eq_ids = (uint16_t *)p; p += (SSCM_RMM_TAPE_NNZ * sizeof(uint16_t) + 63u) & ~(size_t)63u;
    tp->gt_ids = (uint16_t *)p; p += (SSCM_RMM_TAPE_NNZ * sizeof(uint16_t) + 63u) & ~(size_t)63u;
    tp->gt_vals = (void *)p;
}

static void sscm_rmm_seg_item(void *vctx, int64_t tid, sscm_scratch *sc) {
    sscm_rmm_seg_ctx *ctx = (sscm_rmm_seg_ctx *)vctx;
    const sscm_store *St = ctx->St;
    const sscm_view *V = ctx->V;
    const sscm_rmm_task *tk = &ctx->tasks[tid];
    const int s = tk->s;
    const int64_t i0 = tk->i0, i1 = tk->i1;
    if (i0 >= i1) return;

    const uint32_t glo = (uint32_t)St->L.tile_col_cuts[s];
    const uint32_t U = sscm_tile_cols(St, s);
    const int tile_col_all = V->col_of_stored ? V->tile_col_all[s] : 1;
    const int use_zseg = (U <= SSCM_RMM_SEG_CAP) && (tk->needs_lock || (uint32_t)(i1 - i0) >= (U >> 3));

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

    void *u_w1_buf = (void *)ws_base;
    void *Z_seg = (void *)(ws_base + ctx->u_w1_bytes);
    sscm_rmm_tape tp;
    memset(&tp, 0, sizeof(tp));
    if (use_zseg && ctx->n_panels > 1) {
        sscm_rmm_carve_tape(ws_base + ctx->u_w1_bytes + ctx->zseg_bytes, &tp);
    }

    if (ctx->dtype_tag == SSCM_OK_F32) {
        sscm_rmm_seg_run_f32(ctx, St, V, tk, glo, U, tile_col_all, use_zseg, u_w1_buf, Z_seg, &tp, sc);
    } else {
        sscm_rmm_seg_run_f64(ctx, St, V, tk, glo, U, tile_col_all, use_zseg, u_w1_buf, Z_seg, &tp, sc);
    }
    free(ws_heap_raw);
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
                       ((!St->L.tile_row_shift && fast_gt1) ? (St->max_tile_u > SSCM_RMM_SEG_CAP) : 1);
    int32_t rmm_sos_cols = (St->L.tile_row_shift > 0 && fast_gt1)
                           ? St->L.G
                           : St->L.tile_col_cuts[St->L.n_tile_cols];
    sscm_store St_loc;
    int32_t *tmp_sos = NULL;
    if (sscm_store_with_sos(St, need_rmm_sos, rmm_sos_cols, nt, &St_loc, &tmp_sos) != SSCM_OK) {
        return SSCM_ENOMEM;
    }
    St = &St_loc;

    if (!St->L.tile_row_shift && fast_gt1) {
        /* Windowed 1-decode tile-owned `rSpMM` across all `ncols >= 1`:
           - `n_panels == 1` (`U_buf * ncols * elem_sz <= 2.125 MiB` & `ncols <= 128`): direct L2 `Z_seg` pass.
           - `n_panels > 1`: fused Panel-0 decode + compact L2 `(eq1, gt1)` sub-block tape replayed across balanced panels. */
        const int64_t W_ROWS = 4096;
        int64_t nw_cap = (M < W_ROWS) ? M : W_ROWS;
        uint32_t U_buf = (St->max_tile_u < SSCM_RMM_SEG_CAP) ? St->max_tile_u : SSCM_RMM_SEG_CAP;
        if (U_buf < 1u) U_buf = 1u;

        const size_t zseg_single_cap = (size_t)2176 << 10; /* 2.125 MiB (`>= 4096 * 65 * 8`) for 1-pass */
        const size_t zseg_multi_cap = (size_t)1024 << 10;  /* 1.0 MiB per worker when multi-panel so all cores fit in L2 */
        int n_panels = 1;
        if (ncols > 128 || (size_t)U_buf * (size_t)ncols * elem_sz > zseg_single_cap) {
            int kt_cap = (int)(zseg_multi_cap / ((size_t)U_buf * elem_sz));
            if (kt_cap < 16) kt_cap = 16;
            if (kt_cap > 96) kt_cap = 96;
            n_panels = (ncols + kt_cap - 1) / kt_cap;
            if (n_panels < 2) n_panels = 2;
        }
        int kt_max = (ncols + n_panels - 1) / n_panels;

        size_t u_w1_bytes = (((size_t)ncols * elem_sz) + 63u) & ~(size_t)63u;
        size_t zseg_bytes = (((size_t)U_buf * (size_t)kt_max * elem_sz) + 63u) & ~(size_t)63u;
        size_t tape_bytes = (n_panels > 1) ? sscm_rmm_tape_bytes(elem_sz) : 0u;
        size_t ws_stride = u_w1_bytes + zseg_bytes + tape_bytes;

        int use_pool_extra = (ws_stride <= ((size_t)4 << 20));
        int n_ws_slots = use_pool_extra ? 0 : (nt + 2);
        void *ws_pool_raw = NULL;
        void *ws_pool = NULL;
        if (!use_pool_extra) {
            ws_pool_raw = malloc((size_t)n_ws_slots * ws_stride + 64u);
            if (!ws_pool_raw) { free(tmp_sos); return SSCM_ENOMEM; }
            ws_pool = (void *)(((uintptr_t)ws_pool_raw + 63u) & ~(uintptr_t)63u);
        }

        sscm_rec *win_R = (sscm_rec *)malloc(sizeof(sscm_rec) * (size_t)nw_cap);
        const uint8_t **win_buf = (const uint8_t **)malloc(sizeof(const uint8_t *) * (size_t)nw_cap);
        double *win_w1 = (double *)malloc(sizeof(double) * (size_t)nw_cap);
        int max_p = (nt <= 32) ? nt : 32;
        if (max_p < 1) max_p = 1;
        sscm_rmm_task *tasks = (sscm_rmm_task *)malloc(sizeof(sscm_rmm_task) * (size_t)(SSCM_MAX_TILE_COLS * max_p));
        if (!win_R || !win_buf || !win_w1 || !tasks) {
            free(ws_pool_raw); free(win_R); free((void *)win_buf); free(win_w1); free(tasks); free(tmp_sos);
            return SSCM_ENOMEM;
        }

        sscm_mutex seg_mu[SSCM_MAX_TILE_COLS];
        for (int s = 0; s < SSCM_MAX_TILE_COLS; s++) mutex_init(&seg_mu[s]);
        uint64_t blk_masks[64];

        sscm_scratch_spec seg_spec = {
            sscm_tile_buf_len(St),
            use_pool_extra ? (ws_stride + 64u) : 0u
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

            sscm_rmm_seg_ctx sctx = {
                St, V, dtype_tag, ncols, kt_max, n_panels, w0,
                win_R, win_buf, win_w1,
                U_mat, ldu, Z, ldz,
                tasks, seg_mu,
                ws_pool, n_ws_slots, ws_stride, u_w1_bytes, zseg_bytes
            };
            rc = sscm_parallel_for(n_tasks, nt_seg, sscm_rmm_seg_item, &sctx, &seg_spec);
            if (rc != SSCM_OK) break;
        }

        free(ws_pool_raw);
        free(win_R);
        free((void *)win_buf);
        free(win_w1);
        free(tasks);
        free(tmp_sos);
        return rc;
    }

    if (St->L.tile_row_shift > 0 && fast_gt1) {
        int rc = sscm_rmatmul_tr_fast(St, V, U_mat, ldu, ncols, dtype_tag, nt, Z, ldz);
        free(tmp_sos);
        return rc;
    }

    int n_slots = nt + 2;
    int64_t slot_rows = fast_gt1 ? (int64_t)St->L.G : K_cols;
    if (slot_rows < 1) slot_rows = 1;
    size_t bytes_per_col = (size_t)n_slots * (size_t)slot_rows * elem_sz;

    /* Choose balanced column-panel width `kt_max` so `n_slots * slot_rows * kt_max * elem_sz <= 48 MiB` */
    int kt_cap = (bytes_per_col > 0u) ? (int)(((size_t)48 << 20) / bytes_per_col) : ncols;
    if (kt_cap < 1) kt_cap = 1;
    if (kt_cap > ncols) kt_cap = ncols;
    int n_fb_panels = (ncols + kt_cap - 1) / kt_cap;
    int kt_max = (ncols + n_fb_panels - 1) / n_fb_panels;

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

/* ---------------------------------------------------------------- 6. Sparse x Sparse SpGEMM (`sscm_matmul_sparse_csr` & `sscm_rmatmul_sparse*`) */

#define SSCM_SPA_ARRAY_MAX_K 2097152

static int sscm_cmp_i32_asc_spgemm(const void *pa, const void *pb) {
    int32_t a = *(const int32_t *)pa;
    int32_t b = *(const int32_t *)pb;
    return (a > b) - (a < b);
}

static inline void sscm_sort_spa_cols(int32_t *cols, int32_t *tmp, int32_t n, int32_t max_col_excl) {
    if (n <= 1) return;
    if (n <= 48) {
        for (int32_t i = 1; i < n; i++) {
            int32_t key = cols[i];
            int32_t j = i - 1;
            while (j >= 0 && cols[j] > key) {
                cols[j + 1] = cols[j];
                j--;
            }
            cols[j + 1] = key;
        }
        return;
    }
    if (!tmp) {
        qsort(cols, (size_t)n, sizeof(int32_t), sscm_cmp_i32_asc_spgemm);
        return;
    }
    if (max_col_excl <= 65536) {
        uint32_t c0[256] = {0}, c1[256] = {0};
        for (int32_t i = 0; i < n; i++) {
            uint32_t u = (uint32_t)cols[i];
            c0[u & 0xFFu]++;
            c1[(u >> 8) & 0xFFu]++;
        }
        uint32_t p0 = 0u, p1 = 0u;
        for (int b = 0; b < 256; b++) {
            uint32_t t0 = c0[b]; c0[b] = p0; p0 += t0;
            uint32_t t1 = c1[b]; c1[b] = p1; p1 += t1;
        }
        for (int32_t i = 0; i < n; i++) {
            uint32_t u = (uint32_t)cols[i];
            tmp[c0[u & 0xFFu]++] = (int32_t)u;
        }
        for (int32_t i = 0; i < n; i++) {
            uint32_t u = (uint32_t)tmp[i];
            cols[c1[(u >> 8) & 0xFFu]++] = (int32_t)u;
        }
        return;
    }
    if (max_col_excl <= 16777216) {
        uint32_t c0[256] = {0}, c1[256] = {0}, c2[256] = {0};
        for (int32_t i = 0; i < n; i++) {
            uint32_t u = (uint32_t)cols[i];
            c0[u & 0xFFu]++;
            c1[(u >> 8) & 0xFFu]++;
            c2[(u >> 16) & 0xFFu]++;
        }
        uint32_t p0 = 0u, p1 = 0u, p2 = 0u;
        for (int b = 0; b < 256; b++) {
            uint32_t t0 = c0[b]; c0[b] = p0; p0 += t0;
            uint32_t t1 = c1[b]; c1[b] = p1; p1 += t1;
            uint32_t t2 = c2[b]; c2[b] = p2; p2 += t2;
        }
        for (int32_t i = 0; i < n; i++) {
            uint32_t u = (uint32_t)cols[i];
            tmp[c0[u & 0xFFu]++] = (int32_t)u;
        }
        for (int32_t i = 0; i < n; i++) {
            uint32_t u = (uint32_t)tmp[i];
            cols[c1[(u >> 8) & 0xFFu]++] = (int32_t)u;
        }
        for (int32_t i = 0; i < n; i++) {
            uint32_t u = (uint32_t)cols[i];
            tmp[c2[(u >> 16) & 0xFFu]++] = (int32_t)u;
        }
        memcpy(cols, tmp, sizeof(int32_t) * (size_t)n);
        return;
    }
    qsort(cols, (size_t)n, sizeof(int32_t), sscm_cmp_i32_asc_spgemm);
}

/* Dynamic open-addressing hash SPA fallback when `K > SSCM_SPA_ARRAY_MAX_K` (> 2M columns). */
typedef struct {
    int32_t *slots; /* [cap], -1 = empty, else index into cols/vals */
    int32_t *cols;  /* [cap/2] */
    double *vals;   /* [cap/2] */
    uint32_t cap;
    int32_t len;
} sscm_hash_spa;

static int sscm_hash_spa_init(sscm_hash_spa *hs, uint32_t init_cap) {
    memset(hs, 0, sizeof(*hs));
    hs->cap = init_cap;
    size_t ec = (size_t)(init_cap >> 1);
    hs->slots = (int32_t *)malloc(sizeof(int32_t) * (size_t)init_cap);
    hs->cols = (int32_t *)malloc(sizeof(int32_t) * ec);
    hs->vals = (double *)malloc(sizeof(double) * ec);
    if (!hs->slots || !hs->cols || !hs->vals) {
        free(hs->slots); free(hs->cols); free(hs->vals);
        memset(hs, 0, sizeof(*hs));
        return SSCM_ENOMEM;
    }
    memset(hs->slots, 0xFF, sizeof(int32_t) * (size_t)init_cap);
    return SSCM_OK;
}

static void sscm_hash_spa_free(sscm_hash_spa *hs) {
    free(hs->slots); free(hs->cols); free(hs->vals);
    memset(hs, 0, sizeof(*hs));
}

static int sscm_hash_spa_grow(sscm_hash_spa *hs) {
    uint32_t nc = hs->cap << 1;
    if (nc < 2048u) return SSCM_ENOMEM;
    size_t nec = (size_t)(nc >> 1);
    int32_t *ns = (int32_t *)malloc(sizeof(int32_t) * (size_t)nc);
    int32_t *nk = (int32_t *)realloc(hs->cols, sizeof(int32_t) * nec);
    if (nk) hs->cols = nk;
    double *nv = (double *)realloc(hs->vals, sizeof(double) * nec);
    if (nv) hs->vals = nv;
    if (!ns || !nk || !nv) { free(ns); return SSCM_ENOMEM; }
    memset(ns, 0xFF, sizeof(int32_t) * (size_t)nc);
    uint32_t mask = nc - 1u;
    for (int32_t i = 0; i < hs->len; i++) {
        uint32_t h = ((uint32_t)hs->cols[i] * 2654435761u) & mask;
        while (ns[h] >= 0) h = (h + 1u) & mask;
        ns[h] = i;
    }
    free(hs->slots);
    hs->slots = ns;
    hs->cap = nc;
    return SSCM_OK;
}

SSCM_INLINE int sscm_hash_spa_add(sscm_hash_spa *hs, int32_t col, double val) {
    uint32_t mask = hs->cap - 1u;
    uint32_t h = ((uint32_t)col * 2654435761u) & mask;
    for (;;) {
        int32_t id = hs->slots[h];
        if (id < 0) break;
        if (hs->cols[id] == col) {
            hs->vals[id] += val;
            return SSCM_OK;
        }
        h = (h + 1u) & mask;
    }
    if ((uint32_t)(hs->len + 1) * 2u >= hs->cap) {
        if (sscm_hash_spa_grow(hs) != SSCM_OK) return SSCM_ENOMEM;
        mask = hs->cap - 1u;
        h = ((uint32_t)col * 2654435761u) & mask;
        while (hs->slots[h] >= 0) h = (h + 1u) & mask;
    }
    int32_t nid = hs->len++;
    hs->slots[h] = nid;
    hs->cols[nid] = col;
    hs->vals[nid] = val;
    return SSCM_OK;
}

SSCM_INLINE void sscm_hash_spa_clear(sscm_hash_spa *hs) {
    if ((uint32_t)hs->len * 8u < hs->cap) {
        uint32_t mask = hs->cap - 1u;
        for (int32_t i = 0; i < hs->len; i++) {
            uint32_t h = ((uint32_t)hs->cols[i] * 2654435761u) & mask;
            while (hs->slots[h] >= 0) {
                hs->slots[h] = -1;
                h = (h + 1u) & mask;
            }
        }
    } else {
        memset(hs->slots, 0xFF, sizeof(int32_t) * (size_t)hs->cap);
    }
    hs->len = 0;
}

typedef struct {
    int32_t *idx;
    uint8_t *dat;
    size_t len;
    size_t cap;
} sscm_spgemm_blk_buf;

static int sscm_spgemm_blk_reserve(sscm_spgemm_blk_buf *b, size_t add_n, size_t esz) {
    size_t need = b->len + add_n;
    if (need <= b->cap) return SSCM_OK;
    size_t nc = b->cap ? (b->cap + (b->cap >> 1) + add_n + 64u) : (add_n < 256u ? 256u : add_n * 2u);
    int32_t *ni = (int32_t *)realloc(b->idx, sizeof(int32_t) * nc);
    if (ni) b->idx = ni;
    uint8_t *nd = (uint8_t *)realloc(b->dat, esz * nc);
    if (nd) b->dat = nd;
    if (!ni || !nd) return SSCM_ENOMEM;
    b->cap = nc;
    return SSCM_OK;
}

typedef struct {
    const sscm_store *St;
    const sscm_view *V;
    int dtype_tag; /* SSCM_OK_F32 or SSCM_OK_F64 */
    int32_t ncols; /* K */
    int use_array_spa;
    int fast_st;
    uint64_t m_want_mask;
    const int64_t *m_indptr;
    const int32_t *m_indices;
    const double *m_data;
    const int64_t *st_ptr;
    const int32_t *st_col;
    const double *st_val;
    int64_t block_rows;
    int64_t *row_nnz_out; /* [M + 1], worker writes row_nnz_out[ro + 1] */
    sscm_spgemm_blk_buf *blks;
    atomic_i32 err;
} sscm_spgemm_ctx;

SSCM_INLINE void sscm_spa_scatter_row(
    int32_t *SSCM_RESTRICT nz_cols, int32_t *n_nz,
    uint32_t *SSCM_RESTRICT mark, uint32_t tag,
    double *SSCM_RESTRICT acc,
    const int32_t *SSCM_RESTRICT m_col, const double *SSCM_RESTRICT m_val,
    int64_t p0, int64_t p1, double xv
) {
    if (xv == 0.0) return;
    int32_t cnt = *n_nz;
    for (int64_t p = p0; p < p1; p++) {
        int32_t c = m_col[p];
        double prod = xv * m_val[p];
        if (mark[c] != tag) {
            mark[c] = tag;
            acc[c] = prod;
            nz_cols[cnt++] = c;
        } else {
            acc[c] += prod;
        }
    }
    *n_nz = cnt;
}

static int sscm_spgemm_flush_row(
    sscm_spgemm_blk_buf *bb, int dtype_tag, int32_t K,
    int use_array_spa, int32_t *nz_cols, int32_t *nz_tmp, int32_t n_nz, const double *acc,
    sscm_hash_spa *hspa, int64_t *out_kept
) {
    size_t esz = (dtype_tag == SSCM_OK_F32) ? 4u : 8u;
    if (use_array_spa) {
        if (n_nz == 0) { *out_kept = 0; return SSCM_OK; }
        sscm_sort_spa_cols(nz_cols, nz_tmp, n_nz, K);
        if (sscm_spgemm_blk_reserve(bb, (size_t)n_nz, esz) != SSCM_OK) return SSCM_ENOMEM;
        int32_t *dst_i = bb->idx + bb->len;
        int64_t kept = 0;
        if (dtype_tag == SSCM_OK_F32) {
            float *dst_f = (float *)(bb->dat + bb->len * 4u);
            for (int32_t t = 0; t < n_nz; t++) {
                int32_t c = nz_cols[t];
                float fv = (float)acc[c];
                if (fv != 0.0f) {
                    dst_i[kept] = c;
                    dst_f[kept] = fv;
                    kept++;
                }
            }
        } else {
            double *dst_d = (double *)(bb->dat + bb->len * 8u);
            for (int32_t t = 0; t < n_nz; t++) {
                int32_t c = nz_cols[t];
                double dv = acc[c];
                if (dv != 0.0) {
                    dst_i[kept] = c;
                    dst_d[kept] = dv;
                    kept++;
                }
            }
        }
        bb->len += (size_t)kept;
        *out_kept = kept;
        return SSCM_OK;
    }

    int32_t hn = hspa->len;
    if (hn == 0) { *out_kept = 0; return SSCM_OK; }
    if (sscm_spgemm_blk_reserve(bb, (size_t)hn, esz) != SSCM_OK) return SSCM_ENOMEM;
    /* Sort `0..hn-1` indices by column via insertion/qsort on cols */
    int32_t *ord = (int32_t *)malloc(sizeof(int32_t) * (size_t)hn);
    if (!ord) return SSCM_ENOMEM;
    for (int32_t i = 0; i < hn; i++) ord[i] = hspa->cols[i];
    qsort(ord, (size_t)hn, sizeof(int32_t), sscm_cmp_i32_asc_spgemm);

    int32_t *dst_i = bb->idx + bb->len;
    int64_t kept = 0;
    uint32_t mask = hspa->cap - 1u;
    for (int32_t t = 0; t < hn; t++) {
        int32_t c = ord[t];
        uint32_t h = ((uint32_t)c * 2654435761u) & mask;
        while (hspa->cols[hspa->slots[h]] != c) h = (h + 1u) & mask;
        double dv = hspa->vals[hspa->slots[h]];
        if (dtype_tag == SSCM_OK_F32) {
            float fv = (float)dv;
            if (fv != 0.0f) {
                dst_i[kept] = c;
                ((float *)(bb->dat + bb->len * 4u))[kept] = fv;
                kept++;
            }
        } else if (dv != 0.0) {
            dst_i[kept] = c;
            ((double *)(bb->dat + bb->len * 8u))[kept] = dv;
            kept++;
        }
    }
    free(ord);
    sscm_hash_spa_clear(hspa);
    bb->len += (size_t)kept;
    *out_kept = kept;
    return SSCM_OK;
}

static void sscm_spgemm_carve_spa(
    sscm_scratch *sc, int32_t K, double **acc, uint32_t **mark, int32_t **nz_cols, int32_t **nz_tmp
) {
    char *p = (char *)sc->extra;
    size_t b_acc = (((size_t)K * sizeof(double)) + 63u) & ~(size_t)63u;
    size_t b_mrk = (((size_t)K * sizeof(uint32_t)) + 63u) & ~(size_t)63u;
    size_t b_col = (((size_t)K * sizeof(int32_t)) + 63u) & ~(size_t)63u;
    *acc = (double *)p; p += b_acc;
    *mark = (uint32_t *)p; p += b_mrk;
    *nz_cols = (int32_t *)p; p += b_col;
    *nz_tmp = (K > 48) ? (int32_t *)p : NULL;
    memset(*mark, 0, sizeof(uint32_t) * (size_t)K);
}

static size_t sscm_spgemm_spa_extra_bytes(int32_t K) {
    if (K <= 0 || K > SSCM_SPA_ARRAY_MAX_K) return 0u;
    size_t b_acc = (((size_t)K * sizeof(double)) + 63u) & ~(size_t)63u;
    size_t b_mrk = (((size_t)K * sizeof(uint32_t)) + 63u) & ~(size_t)63u;
    size_t b_col = (((size_t)K * sizeof(int32_t)) + 63u) & ~(size_t)63u;
    size_t b_tmp = (K > 48) ? b_col : 0u;
    return b_acc + b_mrk + b_col + b_tmp;
}

static void sscm_spgemm_item(void *vctx, int64_t blk, sscm_scratch *sc) {
    sscm_spgemm_ctx *ctx = (sscm_spgemm_ctx *)vctx;
    if (atomic_get32(&ctx->err)) return;
    const sscm_store *St = ctx->St;
    const sscm_view *V = ctx->V;
    const int32_t K = ctx->ncols;
    const int64_t r0 = blk * ctx->block_rows;
    const int64_t r1 = (r0 + ctx->block_rows < V->n_out_rows) ? (r0 + ctx->block_rows) : V->n_out_rows;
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

    sscm_row_lut lut = {0};
    const int is_raw = (V->eval_mode == SSCM_EVAL_RAW);
    const int is_lut = (V->eval_mode == SSCM_EVAL_LUT16);

    for (int64_t ro = r0; ro < r1; ro++) {
        int64_t sr = sscm_view_stored_row(St, V, ro);
        uint64_t wmask = ctx->fast_st ? ctx->m_want_mask : V->want_mask;
        sscm_rec R;
        const uint8_t *buf = sscm_rec_open_mask(St, sr, wmask, &R);
        uint64_t mk = R.tile_mask & wmask;
        if (!mk) {
            ctx->row_nnz_out[ro + 1] = 0;
            continue;
        }
        if (is_lut) sscm_lut_init(&lut, V, ro);
        double w1 = is_raw ? 1.0 : lut.w1;

        int32_t n_nz = 0;
        if (ctx->use_array_spa) {
            if (++tag == 0u) {
                memset(mark, 0, sizeof(uint32_t) * (size_t)K);
                tag = 1u;
            }
        }

        if (ctx->fast_st && ctx->use_array_spa) {
            for (; mk; mk &= mk - 1ULL) {
                int s = ctz64(mk);
                uint32_t glo = (uint32_t)St->L.tile_col_cuts[s];
                uint32_t U = sscm_tile_cols(St, s);
                size_t vpos = 0u;
                uint32_t m = sscm_tile(buf, &R, s, U, sc->ids, NULL, sc, &vpos);
                if (!m) continue;
                sscm_vh H;
                sscm_vhdr(buf, vpos, R.tile_end[s], m, &H);
                if (H.all_ones && (is_raw || is_lut)) {
                    if (w1 != 0.0) {
                        for (uint32_t j = 0; j < m; j++) {
                            int32_t sid = (int32_t)(glo + sc->ids[j]);
                            int64_t p0 = ctx->st_ptr[sid], p1 = ctx->st_ptr[sid + 1];
                            if (p0 < p1) sscm_spa_scatter_row(nz_cols, &n_nz, mark, tag, acc, ctx->st_col, ctx->st_val, p0, p1, w1);
                        }
                    }
                    continue;
                }
                if (!H.all_ones) sscm_values_from_vh(buf, &H, m, sc->vals);
                double vchunk[64];
                const uint32_t *vsrc = H.all_ones ? NULL : sc->vals;
                for (uint32_t o = 0; o < m; o += 64u) {
                    unsigned e = (m - o < 64u) ? (m - o) : 64u;
                    sscm_eval_seg_chunk_f64(V, &lut, ro, glo, sc->ids + o, vsrc ? (vsrc + o) : NULL, e, 0, vchunk);
                    for (unsigned j = 0; j < e; j++) {
                        int32_t sid = (int32_t)(glo + sc->ids[o + j]);
                        int64_t p0 = ctx->st_ptr[sid], p1 = ctx->st_ptr[sid + 1];
                        if (p0 < p1) sscm_spa_scatter_row(nz_cols, &n_nz, mark, tag, acc, ctx->st_col, ctx->st_val, p0, p1, vchunk[j]);
                    }
                }
            }
        } else {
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
                        double xv = sscm_eval_entry(V, &lut, ro, co, sid, rx);
                        if (xv == 0.0) continue;
                        int64_t p0 = ctx->m_indptr[co], p1 = ctx->m_indptr[co + 1];
                        if (ctx->use_array_spa) {
                            sscm_spa_scatter_row(nz_cols, &n_nz, mark, tag, acc, ctx->m_indices, ctx->m_data, p0, p1, xv);
                        } else {
                            for (int64_t p = p0; p < p1; p++) {
                                if (sscm_hash_spa_add(&hspa, ctx->m_indices[p], xv * ctx->m_data[p]) != SSCM_OK) {
                                    atomic_claim32(&ctx->err, SSCM_ENOMEM);
                                    sscm_hash_spa_free(&hspa);
                                    return;
                                }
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

    if (!ctx->use_array_spa) sscm_hash_spa_free(&hspa);
}

typedef struct {
    const sscm_spgemm_blk_buf *blks;
    const int64_t *indptr;
    int64_t n_rows;
    int64_t block_rows;
    size_t esz;
    int use_i64_idx;
    void *out_idx;
    uint8_t *out_dat;
} sscm_spgemm_copy_ctx;

static void sscm_spgemm_copy_item(void *vctx, int64_t blk, sscm_scratch *sc) {
    (void)sc;
    const sscm_spgemm_copy_ctx *ctx = (const sscm_spgemm_copy_ctx *)vctx;
    int64_t r0 = blk * ctx->block_rows;
    int64_t r1 = (r0 + ctx->block_rows < ctx->n_rows) ? (r0 + ctx->block_rows) : ctx->n_rows;
    int64_t dst_off = ctx->indptr[r0];
    size_t n = (size_t)(ctx->indptr[r1] - dst_off);
    if (n == 0u) return;
    const sscm_spgemm_blk_buf *bb = &ctx->blks[blk];
    if (ctx->use_i64_idx) {
        int64_t *di = (int64_t *)ctx->out_idx + dst_off;
        for (size_t i = 0; i < n; i++) di[i] = (int64_t)bb->idx[i];
    } else {
        memcpy((int32_t *)ctx->out_idx + dst_off, bb->idx, sizeof(int32_t) * n);
    }
    memcpy(ctx->out_dat + (size_t)dst_off * ctx->esz, bb->dat, ctx->esz * n);
}

static int sscm_assemble_spgemm_csr(
    int64_t M, int64_t n_blocks, int64_t block_rows, int dtype_tag, int nt,
    sscm_spgemm_blk_buf *blks, int64_t *indptr,
    void **out_idx_buf, size_t *out_idx_bytes, int *out_is_i64,
    uint8_t **out_dat_buf, size_t *out_dat_bytes
) {
    indptr[0] = 0;
    for (int64_t r = 0; r < M; r++) indptr[r + 1] += indptr[r];
    int64_t total_nnz = indptr[M];
    int is_i64 = (total_nnz >= 0x7FFFFFFFLL) ? 1 : 0;
    size_t idx_esz = is_i64 ? 8u : 4u;
    size_t dat_esz = (dtype_tag == SSCM_OK_F32) ? 4u : 8u;
    size_t idx_nb = (size_t)total_nnz * idx_esz;
    size_t dat_nb = (size_t)total_nnz * dat_esz;

    void *ibuf = malloc(idx_nb > 0u ? idx_nb : 1u);
    uint8_t *dbuf = (uint8_t *)malloc(dat_nb > 0u ? dat_nb : 1u);
    if (!ibuf || !dbuf) {
        free(ibuf); free(dbuf);
        return SSCM_ENOMEM;
    }
    if (total_nnz > 0) {
        sscm_spgemm_copy_ctx cctx = {blks, indptr, M, block_rows, dat_esz, is_i64, ibuf, dbuf};
        int rc = sscm_parallel_for(n_blocks, nt, sscm_spgemm_copy_item, &cctx, NULL);
        if (rc != SSCM_OK) {
            free(ibuf); free(dbuf);
            return rc;
        }
    }
    *out_idx_buf = ibuf;
    *out_idx_bytes = idx_nb;
    *out_is_i64 = is_i64;
    *out_dat_buf = dbuf;
    *out_dat_bytes = dat_nb;
    return SSCM_OK;
}

static int sscm_matmul_sparse_csr(
    const sscm_store *St, const sscm_view *V,
    const int64_t *m_indptr, const int32_t *m_indices, const double *m_data, int64_t m_nnz,
    int32_t ncols, int dtype_tag, int nthreads,
    int64_t *out_indptr, /* [V->n_out_rows + 1] caller-allocated */
    void **out_idx_buf, size_t *out_idx_bytes, int *out_is_i64,
    uint8_t **out_dat_buf, size_t *out_dat_bytes
) {
    const int64_t M = V->n_out_rows;
    const int64_t K_cols = V->n_out_cols;
    *out_idx_buf = NULL; *out_idx_bytes = 0u; *out_is_i64 = 0;
    *out_dat_buf = NULL; *out_dat_bytes = 0u;
    if (M < 0 || ncols < 0 || (dtype_tag != SSCM_OK_F32 && dtype_tag != SSCM_OK_F64)) return SSCM_EINVAL;

    if (M == 0 || ncols == 0 || K_cols <= 0 || m_nnz <= 0 || St->total_nnz == 0ULL || V->want_mask == 0ULL) {
        memset(out_indptr, 0, sizeof(int64_t) * (size_t)(M + 1));
        *out_idx_buf = malloc(1u);
        *out_dat_buf = (uint8_t *)malloc(1u);
        if (!*out_idx_buf || !*out_dat_buf) { free(*out_idx_buf); free(*out_dat_buf); return SSCM_ENOMEM; }
        return SSCM_OK;
    }

    if (m_indptr[0] < 0 || m_indptr[K_cols] > m_nnz) return SSCM_EINVAL;
    for (int64_t c = 0; c < K_cols; c++) {
        if (m_indptr[c] > m_indptr[c + 1]) return SSCM_EINVAL;
    }
    int64_t used_nnz = m_indptr[K_cols];
    for (int64_t p = 0; p < used_nnz; p++) {
        if (m_indices[p] < 0 || m_indices[p] >= ncols) return SSCM_EINVAL;
    }

    int nt = nthreads < 1 ? 1 : (nthreads > SSCM_MAXT ? SSCM_MAXT : nthreads);
    int use_array_spa = (ncols <= SSCM_SPA_ARRAY_MAX_K) ? 1 : 0;
    int fast_st = (!V->has_dup_cols &&
                   (V->vt == SSCM_VT_F64 ||
                    (!V->c_post && (V->vt == SSCM_VT_INT || V->vt == SSCM_VT_F32 || V->vt == SSCM_VT_BOOL))));

    sscm_store St_loc;
    int32_t *tmp_sos = NULL;
    if (sscm_store_with_sos(St, (!V->col_of_stored) && (!fast_st || !use_array_spa),
                            St->L.tile_col_cuts[St->L.n_tile_cols], nt, &St_loc, &tmp_sos) != SSCM_OK) {
        return SSCM_ENOMEM;
    }

    int64_t *st_ptr = NULL;
    int32_t *st_col = NULL;
    double *st_val = NULL;
    uint64_t m_want_mask = V->want_mask;

    if (fast_st) {
        const int32_t G = St_loc.L.G;
        st_ptr = (int64_t *)calloc((size_t)(G + 1), sizeof(int64_t));
        if (!st_ptr) { free(tmp_sos); return SSCM_ENOMEM; }
        int64_t tot = 0;
        if (V->col_of_stored) {
            for (int32_t sid = 0; sid < G; sid++) {
                int32_t co = V->col_of_stored[sid];
                int64_t deg = (co >= 0) ? (m_indptr[co + 1] - m_indptr[co]) : 0;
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
                    int32_t sid = sid0 + i;
                    int32_t co = chunk[i];
                    st_ptr[sid] = tot;
                    tot += (co >= 0) ? (m_indptr[co + 1] - m_indptr[co]) : 0;
                }
            }
        }
        st_ptr[G] = tot;
        if (tot == 0) {
            free(st_ptr);
            free(tmp_sos);
            memset(out_indptr, 0, sizeof(int64_t) * (size_t)(M + 1));
            *out_idx_buf = malloc(1u);
            *out_dat_buf = (uint8_t *)malloc(1u);
            if (!*out_idx_buf || !*out_dat_buf) { free(*out_idx_buf); free(*out_dat_buf); return SSCM_ENOMEM; }
            return SSCM_OK;
        }
        st_col = (int32_t *)malloc(sizeof(int32_t) * (size_t)tot);
        st_val = (double *)malloc(sizeof(double) * (size_t)tot);
        if (!st_col || !st_val) {
            free(st_ptr); free(st_col); free(st_val); free(tmp_sos);
            return SSCM_ENOMEM;
        }
        if (V->col_of_stored) {
            for (int32_t sid = 0; sid < G; sid++) {
                int32_t co = V->col_of_stored[sid];
                if (co < 0) continue;
                int64_t p0 = m_indptr[co], p1 = m_indptr[co + 1];
                if (p0 >= p1) continue;
                double cm = V->c_post ? V->c_post_st[sid] : 1.0;
                int64_t dst = st_ptr[sid];
                for (int64_t p = p0; p < p1; p++, dst++) {
                    st_col[dst] = m_indices[p];
                    st_val[dst] = m_data[p] * cm;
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
                    if (co < 0) continue;
                    int64_t p0 = m_indptr[co], p1 = m_indptr[co + 1];
                    if (p0 >= p1) continue;
                    double cm = V->c_post ? V->c_post_st[sid] : 1.0;
                    int64_t dst = st_ptr[sid];
                    for (int64_t p = p0; p < p1; p++, dst++) {
                        st_col[dst] = m_indices[p];
                        st_val[dst] = m_data[p] * cm;
                    }
                }
            }
        }
        m_want_mask = 0ULL;
        for (int s = 0; s < St_loc.L.n_tile_cols; s++) {
            if (st_ptr[St_loc.L.tile_col_cuts[s + 1]] > st_ptr[St_loc.L.tile_col_cuts[s]]) m_want_mask |= (1ULL << s);
        }
        m_want_mask &= V->want_mask;
        if (m_want_mask == 0ULL) {
            free(st_ptr); free(st_col); free(st_val); free(tmp_sos);
            memset(out_indptr, 0, sizeof(int64_t) * (size_t)(M + 1));
            *out_idx_buf = malloc(1u);
            *out_dat_buf = (uint8_t *)malloc(1u);
            if (!*out_idx_buf || !*out_dat_buf) { free(*out_idx_buf); free(*out_dat_buf); return SSCM_ENOMEM; }
            return SSCM_OK;
        }
    }

    int64_t min_blk = use_array_spa ? (int64_t)(ncols / 16) : 256;
    if (min_blk < 256) min_blk = 256;
    if (min_blk > 2048) min_blk = 2048;
    int64_t block_rows = min_blk;
    if (M / block_rows < (int64_t)nt * 2) {
        block_rows = ((M / ((int64_t)nt * 4)) + 63) & ~(int64_t)63;
        if (block_rows < 64) block_rows = 64;
    }
    int64_t n_blocks = (M + block_rows - 1) / block_rows;
    sscm_spgemm_blk_buf *blks = (sscm_spgemm_blk_buf *)calloc((size_t)n_blocks, sizeof(sscm_spgemm_blk_buf));
    if (!blks) {
        free(st_ptr); free(st_col); free(st_val); free(tmp_sos);
        return SSCM_ENOMEM;
    }
    memset(out_indptr, 0, sizeof(int64_t) * (size_t)(M + 1));

    sscm_spgemm_ctx ctx;
    memset(&ctx, 0, sizeof(ctx));
    ctx.St = &St_loc;
    ctx.V = V;
    ctx.dtype_tag = dtype_tag;
    ctx.ncols = ncols;
    ctx.use_array_spa = use_array_spa;
    ctx.fast_st = fast_st;
    ctx.m_want_mask = m_want_mask;
    ctx.m_indptr = m_indptr;
    ctx.m_indices = m_indices;
    ctx.m_data = m_data;
    ctx.st_ptr = st_ptr;
    ctx.st_col = st_col;
    ctx.st_val = st_val;
    ctx.block_rows = block_rows;
    ctx.row_nnz_out = out_indptr;
    ctx.blks = blks;

    sscm_scratch_spec spec = {sscm_tile_buf_len(&St_loc), use_array_spa ? sscm_spgemm_spa_extra_bytes(ncols) : 0u};
    int rc = sscm_parallel_for(n_blocks, nt, St_loc.L.tile_row_shift ? sscm_spgemm_item_tr : sscm_spgemm_item, &ctx, &spec);
    free(tmp_sos);
    int werr = atomic_get32(&ctx.err);
    if (werr != 0) rc = werr;

    if (rc == SSCM_OK) {
        rc = sscm_assemble_spgemm_csr(
            M, n_blocks, block_rows, dtype_tag, nt, blks, out_indptr,
            out_idx_buf, out_idx_bytes, out_is_i64, out_dat_buf, out_dat_bytes
        );
    }

    for (int64_t b = 0; b < n_blocks; b++) {
        free(blks[b].idx);
        free(blks[b].dat);
    }
    free(blks);
    free(st_ptr);
    free(st_col);
    free(st_val);
    return rc;
}

/* Left Sparse Multiply: `Y = W_csr @ View` (`[M_w, V->n_out_rows] @ [V->n_out_rows, C] -> dense or CSR [M_w, C]`) */
typedef struct {
    const sscm_store *St;
    const sscm_view *V;
    int64_t m_rows;
    int dtype_tag;
    int is_csr_out;
    int use_array_spa;
    const int64_t *w_indptr;
    const int32_t *w_indices;
    const double *w_data;
    int64_t block_rows;
    void *Y;
    int64_t ldy;
    int64_t *row_nnz_out;
    sscm_spgemm_blk_buf *blks;
    atomic_i32 err;
} sscm_rsp_ctx;

static void sscm_rmatmul_sparse_item(void *vctx, int64_t blk, sscm_scratch *sc) {
    sscm_rsp_ctx *ctx = (sscm_rsp_ctx *)vctx;
    if (atomic_get32(&ctx->err)) return;
    const sscm_store *St = ctx->St;
    const sscm_view *V = ctx->V;
    const int32_t C = (int32_t)V->n_out_cols;
    const int64_t i0 = blk * ctx->block_rows;
    const int64_t i1 = (i0 + ctx->block_rows < ctx->m_rows) ? (i0 + ctx->block_rows) : ctx->m_rows;
    const int is_lut = (V->eval_mode == SSCM_EVAL_LUT16);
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
        if (ctx->use_array_spa) {
            sscm_spgemm_carve_spa(sc, C, &acc, &mark, &nz_cols, &nz_tmp);
        } else if (sscm_hash_spa_init(&hspa, 2048u) != SSCM_OK) {
            atomic_claim32(&ctx->err, SSCM_ENOMEM);
            return;
        }
    } else if (ctx->use_array_spa) {
        acc = (double *)sc->extra;
    }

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
            if (wp0 >= wp1) {
                ctx->row_nnz_out[i + 1] = 0;
                continue;
            }
            if (ctx->use_array_spa && ++tag == 0u) {
                memset(mark, 0, sizeof(uint32_t) * (size_t)C);
                tag = 1u;
            }
        }

        int32_t n_nz = 0;
        for (int64_t wp = wp0; wp < wp1; wp++) {
            double wv = ctx->w_data[wp];
            if (wv == 0.0) continue;
            int64_t ro = ctx->w_indices[wp];
            int64_t sr = sscm_view_stored_row(St, V, ro);
            sscm_rec R;
            const uint8_t *buf = sscm_rec_open_mask(St, sr, V->want_mask, &R);
            uint64_t mk = R.tile_mask & V->want_mask;
            if (!mk) continue;
            if (is_lut) sscm_lut_init(&lut, V, ro);

            for (; mk; mk &= mk - 1ULL) {
                int s = ctz64(mk);
                uint32_t glo = (uint32_t)St->L.tile_col_cuts[s];
                uint32_t U = sscm_tile_cols(St, s);
                size_t vpos = 0u;
                uint32_t m = sscm_tile(buf, &R, s, U, sc->ids, NULL, sc, &vpos);
                if (!m) continue;
                sscm_vh H;
                sscm_vhdr(buf, vpos, R.tile_end[s], m, &H);
                if (!H.all_ones) sscm_values_from_vh(buf, &H, m, sc->vals);

                if (fast_st) {
                    double vchunk[64];
                    const uint32_t *vsrc = H.all_ones ? NULL : sc->vals;
                    for (uint32_t o = 0; o < m; o += 64u) {
                        unsigned e = (m - o < 64u) ? (m - o) : 64u;
                        sscm_eval_seg_chunk_f64(V, &lut, ro, glo, sc->ids + o, vsrc ? (vsrc + o) : NULL, e, 1, vchunk);
                        for (unsigned j = 0; j < e; j++) {
                            int32_t sid = (int32_t)(glo + sc->ids[o + j]);
                            int32_t co = V->col_of_stored ? V->col_of_stored[sid] : St->L.src_of_stored[sid];
                            if (co < 0) continue;
                            double prod = wv * vchunk[j];
                            if (prod == 0.0) continue;
                            if (ctx->is_csr_out) {
                                if (ctx->use_array_spa) {
                                    if (mark[co] != tag) { mark[co] = tag; acc[co] = prod; nz_cols[n_nz++] = co; }
                                    else acc[co] += prod;
                                } else if (sscm_hash_spa_add(&hspa, co, prod) != SSCM_OK) {
                                    atomic_claim32(&ctx->err, SSCM_ENOMEM);
                                    sscm_hash_spa_free(&hspa);
                                    return;
                                }
                            } else if (acc) {
                                acc[co] += prod;
                            } else if (ctx->dtype_tag == SSCM_OK_F32) {
                                ((float *)ctx->Y + i * ctx->ldy)[co] += (float)prod;
                            } else {
                                ((double *)ctx->Y + i * ctx->ldy)[co] += prod;
                            }
                        }
                    }
                } else {
                    for (uint32_t j = 0; j < m; j++) {
                        int32_t sid = (int32_t)(glo + sc->ids[j]);
                        uint32_t rx = H.all_ones ? 1u : sc->vals[j];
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
                                    sscm_hash_spa_free(&hspa);
                                    return;
                                }
                            } else if (acc) {
                                acc[co] += prod;
                            } else if (ctx->dtype_tag == SSCM_OK_F32) {
                                ((float *)ctx->Y + i * ctx->ldy)[co] += (float)prod;
                            } else {
                                ((double *)ctx->Y + i * ctx->ldy)[co] += prod;
                            }
                        }
                    }
                }
            }
            if ((wp & 31) == 0 && sscm_job_stop_often(sc)) break;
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

    if (ctx->is_csr_out && !ctx->use_array_spa) sscm_hash_spa_free(&hspa);
}

static int sscm_rspgemm_item_dispatch(
    const sscm_store *St, const sscm_view *V,
    int64_t m_rows, const int64_t *w_indptr, const int32_t *w_indices, const double *w_data, int64_t w_nnz,
    int dtype_tag, int is_csr_out, int nthreads,
    void *Y, int64_t ldy,
    int64_t *out_indptr,
    void **out_idx_buf, size_t *out_idx_bytes, int *out_is_i64,
    uint8_t **out_dat_buf, size_t *out_dat_bytes
) {
    const int64_t N_x = V->n_out_rows;
    const int32_t C = (int32_t)V->n_out_cols;
    if (is_csr_out) {
        *out_idx_buf = NULL; *out_idx_bytes = 0u; *out_is_i64 = 0;
        *out_dat_buf = NULL; *out_dat_bytes = 0u;
    }
    if (m_rows < 0 || (dtype_tag != SSCM_OK_F32 && dtype_tag != SSCM_OK_F64)) return SSCM_EINVAL;
    size_t elem_sz = (dtype_tag == SSCM_OK_F32) ? 4u : 8u;

    if (m_rows == 0 || C <= 0 || N_x <= 0 || w_nnz <= 0 || St->total_nnz == 0ULL || V->want_mask == 0ULL) {
        if (is_csr_out) {
            memset(out_indptr, 0, sizeof(int64_t) * (size_t)(m_rows + 1));
            *out_idx_buf = malloc(1u);
            *out_dat_buf = (uint8_t *)malloc(1u);
            if (!*out_idx_buf || !*out_dat_buf) { free(*out_idx_buf); free(*out_dat_buf); return SSCM_ENOMEM; }
        } else if (m_rows > 0 && C > 0) {
            for (int64_t r = 0; r < m_rows; r++) memset((char *)Y + (size_t)(r * ldy) * elem_sz, 0, elem_sz * (size_t)C);
        }
        return SSCM_OK;
    }

    if (w_indptr[0] < 0 || w_indptr[m_rows] > w_nnz) return SSCM_EINVAL;
    for (int64_t i = 0; i < m_rows; i++) {
        if (w_indptr[i] > w_indptr[i + 1]) return SSCM_EINVAL;
    }
    int64_t used_nnz = w_indptr[m_rows];
    for (int64_t p = 0; p < used_nnz; p++) {
        if (w_indices[p] < 0 || w_indices[p] >= N_x) return SSCM_EINVAL;
    }

    int nt = nthreads < 1 ? 1 : (nthreads > SSCM_MAXT ? SSCM_MAXT : nthreads);
    sscm_store St_loc;
    int32_t *tmp_sos = NULL;
    if (sscm_store_with_sos(St, !V->col_of_stored, St->L.tile_col_cuts[St->L.n_tile_cols], nt, &St_loc, &tmp_sos) != SSCM_OK) {
        return SSCM_ENOMEM;
    }
    int use_array_spa = (C <= SSCM_SPA_ARRAY_MAX_K) ? 1 : 0;
    int64_t block_rows = 128;
    if (is_csr_out && use_array_spa && C / 16 > block_rows) block_rows = C / 16;
    if (block_rows > 1024) block_rows = 1024;
    if (m_rows / block_rows < (int64_t)nt * 2) {
        block_rows = ((m_rows / ((int64_t)nt * 4)) + 15) & ~(int64_t)15;
        if (block_rows < 16) block_rows = 16;
    }
    int64_t n_blocks = (m_rows + block_rows - 1) / block_rows;
    sscm_spgemm_blk_buf *blks = NULL;
    if (is_csr_out) {
        blks = (sscm_spgemm_blk_buf *)calloc((size_t)n_blocks, sizeof(sscm_spgemm_blk_buf));
        if (!blks) { free(tmp_sos); return SSCM_ENOMEM; }
        memset(out_indptr, 0, sizeof(int64_t) * (size_t)(m_rows + 1));
    }

    sscm_rsp_ctx ctx;
    memset(&ctx, 0, sizeof(ctx));
    ctx.St = &St_loc;
    ctx.V = V;
    ctx.m_rows = m_rows;
    ctx.dtype_tag = dtype_tag;
    ctx.is_csr_out = is_csr_out;
    ctx.use_array_spa = use_array_spa;
    ctx.w_indptr = w_indptr;
    ctx.w_indices = w_indices;
    ctx.w_data = w_data;
    ctx.block_rows = block_rows;
    ctx.Y = Y;
    ctx.ldy = ldy;
    ctx.row_nnz_out = out_indptr;
    ctx.blks = blks;

    size_t extra = 0u;
    if (is_csr_out && use_array_spa) extra = sscm_spgemm_spa_extra_bytes(C);
    else if (!is_csr_out && use_array_spa) extra = (((size_t)C * sizeof(double)) + 63u) & ~(size_t)63u;
    sscm_scratch_spec spec = {sscm_tile_buf_len(&St_loc), extra};

    void (*fn)(void *, int64_t, sscm_scratch *) = St_loc.L.tile_row_shift
        ? (is_csr_out ? sscm_rspgemm_item_tr : sscm_rmatmul_sparse_item_tr)
        : sscm_rmatmul_sparse_item;
    int rc = sscm_parallel_for(n_blocks, nt, fn, &ctx, &spec);
    free(tmp_sos);
    int werr = atomic_get32(&ctx.err);
    if (werr != 0) rc = werr;

    if (is_csr_out) {
        if (rc == SSCM_OK) {
            rc = sscm_assemble_spgemm_csr(
                m_rows, n_blocks, block_rows, dtype_tag, nt, blks, out_indptr,
                out_idx_buf, out_idx_bytes, out_is_i64, out_dat_buf, out_dat_bytes
            );
        }
        for (int64_t b = 0; b < n_blocks; b++) {
            free(blks[b].idx);
            free(blks[b].dat);
        }
        free(blks);
    }
    return rc;
}

/* ---------------------------------------------------------------- 7. Multi-Threaded Slabbed Spatial Moran's I (`sscm_csr_morans_slab`) */

typedef struct {
    int64_t N;
    int32_t B;
    void *slab;
    int is_f32;
    int64_t block_rows;
    int n_slots;
    double *slot_sum;
    double *slot_min;
    double *slot_max;
    const double *mu;
    const uint8_t *is_const;
    double *slot_den;
    const int64_t *w_indptr;
    const int32_t *w_indices;
    const double *w_data;
    double *slot_num;
} sscm_moran_ctx;

static void sscm_moran_sum_item(void *vctx, int64_t blk, sscm_scratch *sc) {
    sscm_moran_ctx *ctx = (sscm_moran_ctx *)vctx;
    if (sc->slot >= ctx->n_slots) return;
    const int32_t B = ctx->B;
    const int64_t r0 = blk * ctx->block_rows;
    const int64_t r1 = (r0 + ctx->block_rows < ctx->N) ? (r0 + ctx->block_rows) : ctx->N;
    double *SSCM_RESTRICT lsum = ctx->slot_sum + (size_t)sc->slot * (size_t)B;
    double *SSCM_RESTRICT lmin = ctx->slot_min + (size_t)sc->slot * (size_t)B;
    double *SSCM_RESTRICT lmax = ctx->slot_max + (size_t)sc->slot * (size_t)B;

    if (ctx->is_f32) {
        const float *S = (const float *)ctx->slab;
        for (int64_t i = r0; i < r1; i++) {
            const float *SSCM_RESTRICT xi = S + (size_t)i * (size_t)B;
            for (int32_t c = 0; c < B; c++) {
                double v = (double)xi[c];
                lsum[c] += v;
                if (v < lmin[c]) lmin[c] = v;
                if (v > lmax[c]) lmax[c] = v;
            }
        }
    } else {
        const double *S = (const double *)ctx->slab;
        for (int64_t i = r0; i < r1; i++) {
            const double *SSCM_RESTRICT xi = S + (size_t)i * (size_t)B;
            for (int32_t c = 0; c < B; c++) {
                double v = xi[c];
                lsum[c] += v;
                if (v < lmin[c]) lmin[c] = v;
                if (v > lmax[c]) lmax[c] = v;
            }
        }
    }
}

static void sscm_moran_center_item(void *vctx, int64_t blk, sscm_scratch *sc) {
    sscm_moran_ctx *ctx = (sscm_moran_ctx *)vctx;
    if (sc->slot >= ctx->n_slots) return;
    const int32_t B = ctx->B;
    const int64_t r0 = blk * ctx->block_rows;
    const int64_t r1 = (r0 + ctx->block_rows < ctx->N) ? (r0 + ctx->block_rows) : ctx->N;
    const double *SSCM_RESTRICT mu = ctx->mu;
    const uint8_t *SSCM_RESTRICT ic = ctx->is_const;
    double *SSCM_RESTRICT lden = ctx->slot_den + (size_t)sc->slot * (size_t)B;

    if (ctx->is_f32) {
        float *S = (float *)ctx->slab;
        for (int64_t i = r0; i < r1; i++) {
            float *SSCM_RESTRICT xi = S + (size_t)i * (size_t)B;
            for (int32_t c = 0; c < B; c++) {
                if (ic[c]) {
                    xi[c] = 0.0f;
                } else {
                    double z = (double)xi[c] - mu[c];
                    lden[c] += z * z;
                    xi[c] = (float)z;
                }
            }
        }
    } else {
        double *S = (double *)ctx->slab;
        for (int64_t i = r0; i < r1; i++) {
            double *SSCM_RESTRICT xi = S + (size_t)i * (size_t)B;
            for (int32_t c = 0; c < B; c++) {
                if (ic[c]) {
                    xi[c] = 0.0;
                } else {
                    double z = xi[c] - mu[c];
                    lden[c] += z * z;
                    xi[c] = z;
                }
            }
        }
    }
}

static void sscm_moran_lag_item(void *vctx, int64_t blk, sscm_scratch *sc) {
    sscm_moran_ctx *ctx = (sscm_moran_ctx *)vctx;
    if (sc->slot >= ctx->n_slots) return;
    const int32_t B = ctx->B;
    const int64_t r0 = blk * ctx->block_rows;
    const int64_t r1 = (r0 + ctx->block_rows < ctx->N) ? (r0 + ctx->block_rows) : ctx->N;
    double *SSCM_RESTRICT lnum = ctx->slot_num + (size_t)sc->slot * (size_t)B;

    if (ctx->is_f32) {
        const float *S = (const float *)ctx->slab;
        double *SSCM_RESTRICT lag = (double *)sc->extra;
        for (int64_t i = r0; i < r1; i++) {
            int64_t p0 = ctx->w_indptr[i], p1 = ctx->w_indptr[i + 1];
            if (p0 >= p1) continue;
            const float *SSCM_RESTRICT zi = S + (size_t)i * (size_t)B;
            int64_t p = p0;
            {
                double w0 = ctx->w_data[p];
                const float *SSCM_RESTRICT z0 = S + (size_t)ctx->w_indices[p] * (size_t)B;
                for (int32_t c = 0; c < B; c++) lag[c] = w0 * (double)z0[c];
                p++;
            }
            for (; p < p1; p++) {
                double wij = ctx->w_data[p];
                const float *SSCM_RESTRICT zj = S + (size_t)ctx->w_indices[p] * (size_t)B;
                for (int32_t c = 0; c < B; c++) lag[c] += wij * (double)zj[c];
            }
            for (int32_t c = 0; c < B; c++) {
                lnum[c] += (double)zi[c] * lag[c];
            }
            if ((i & 255) == 0 && sscm_job_stop_often(sc)) return;
        }
    } else {
        const double *S = (const double *)ctx->slab;
        double *SSCM_RESTRICT lag = (double *)sc->extra;
        for (int64_t i = r0; i < r1; i++) {
            int64_t p0 = ctx->w_indptr[i], p1 = ctx->w_indptr[i + 1];
            if (p0 >= p1) continue;
            const double *SSCM_RESTRICT zi = S + (size_t)i * (size_t)B;
            int64_t p = p0;
            {
                double w0 = ctx->w_data[p];
                const double *SSCM_RESTRICT z0 = S + (size_t)ctx->w_indices[p] * (size_t)B;
                for (int32_t c = 0; c < B; c++) lag[c] = w0 * z0[c];
                p++;
            }
            for (; p < p1; p++) {
                double wij = ctx->w_data[p];
                const double *SSCM_RESTRICT zj = S + (size_t)ctx->w_indices[p] * (size_t)B;
                for (int32_t c = 0; c < B; c++) lag[c] += wij * zj[c];
            }
            for (int32_t c = 0; c < B; c++) {
                lnum[c] += zi[c] * lag[c];
            }
            if ((i & 255) == 0 && sscm_job_stop_often(sc)) return;
        }
    }
}

static int sscm_csr_morans_slab(
    int64_t N, int32_t B_cols,
    const int64_t *w_indptr, const int32_t *w_indices, const double *w_data, int64_t w_nnz,
    void *slab_buf, int is_f32, int nthreads,
    double *out_num, double *out_den
) {
    if (N <= 0 || B_cols <= 0) return SSCM_OK;
    if (w_indptr[0] < 0 || w_indptr[N] > w_nnz) return SSCM_EINVAL;
    for (int64_t i = 0; i < N; i++) {
        if (w_indptr[i] > w_indptr[i + 1]) return SSCM_EINVAL;
    }
    int64_t used_nnz = w_indptr[N];
    for (int64_t p = 0; p < used_nnz; p++) {
        if (w_indices[p] < 0 || w_indices[p] >= N) return SSCM_EINVAL;
    }

    int nt = nthreads < 1 ? 1 : (nthreads > SSCM_MAXT ? SSCM_MAXT : nthreads);
    int n_slots = nt + 2;
    int64_t block_rows = 512;
    if (N / block_rows < (int64_t)nt * 2) {
        block_rows = ((N / ((int64_t)nt * 4)) + 31) & ~(int64_t)31;
        if (block_rows < 32) block_rows = 32;
    }
    int64_t n_blocks = (N + block_rows - 1) / block_rows;
    size_t sb_len = (size_t)n_slots * (size_t)B_cols;

    double *buf = (double *)calloc(sb_len * 5u + (size_t)B_cols, sizeof(double));
    uint8_t *is_const = (uint8_t *)calloc((size_t)B_cols, 1u);
    if (!buf || !is_const) {
        free(buf); free(is_const);
        return SSCM_ENOMEM;
    }
    double *slot_sum = buf;
    double *slot_min = slot_sum + sb_len;
    double *slot_max = slot_min + sb_len;
    double *slot_den = slot_max + sb_len;
    double *slot_num = slot_den + sb_len;
    double *mu = slot_num + sb_len;
    for (size_t i = 0; i < sb_len; i++) {
        slot_min[i] = INFINITY;
        slot_max[i] = -INFINITY;
    }

    sscm_moran_ctx ctx;
    memset(&ctx, 0, sizeof(ctx));
    ctx.N = N;
    ctx.B = B_cols;
    ctx.slab = slab_buf;
    ctx.is_f32 = is_f32;
    ctx.block_rows = block_rows;
    ctx.n_slots = n_slots;
    ctx.slot_sum = slot_sum;
    ctx.slot_min = slot_min;
    ctx.slot_max = slot_max;
    ctx.mu = mu;
    ctx.is_const = is_const;
    ctx.slot_den = slot_den;
    ctx.w_indptr = w_indptr;
    ctx.w_indices = w_indices;
    ctx.w_data = w_data;
    ctx.slot_num = slot_num;

    int rc = sscm_parallel_for(n_blocks, nt, sscm_moran_sum_item, &ctx, NULL);
    if (rc == SSCM_OK) {
        for (int32_t c = 0; c < B_cols; c++) {
            double s = 0.0, mn = INFINITY, mx = -INFINITY;
            for (int k = 0; k < n_slots; k++) {
                size_t idx = (size_t)k * (size_t)B_cols + (size_t)c;
                s += slot_sum[idx];
                if (slot_min[idx] < mn) mn = slot_min[idx];
                if (slot_max[idx] > mx) mx = slot_max[idx];
            }
            mu[c] = s / (double)N;
            /* Match Scanpy `_vals_heterogeneous` exact constant check (including float32 precision) */
            if (!(mx > mn) || (is_f32 && (float)(mx - mn) == 0.0f)) is_const[c] = 1u;
        }
        rc = sscm_parallel_for(n_blocks, nt, sscm_moran_center_item, &ctx, NULL);
    }
    if (rc == SSCM_OK && used_nnz > 0) {
        size_t lag_bytes = (((size_t)B_cols * sizeof(double)) + 63u) & ~(size_t)63u;
        sscm_scratch_spec spec = {0u, lag_bytes};
        rc = sscm_parallel_for(n_blocks, nt, sscm_moran_lag_item, &ctx, &spec);
    }
    if (rc == SSCM_OK) {
        memset(out_num, 0, sizeof(double) * (size_t)B_cols);
        memset(out_den, 0, sizeof(double) * (size_t)B_cols);
        for (int k = 0; k < n_slots; k++) {
            const double *dn = slot_den + (size_t)k * (size_t)B_cols;
            const double *nm = slot_num + (size_t)k * (size_t)B_cols;
            for (int32_t c = 0; c < B_cols; c++) {
                out_den[c] += dn[c];
                out_num[c] += nm[c];
            }
        }
        for (int32_t c = 0; c < B_cols; c++) {
            if (is_const[c]) {
                out_den[c] = 0.0;
                out_num[c] = 0.0;
            }
        }
    }

    free(is_const);
    free(buf);
    return rc;
}

/* ---------------------------------------------------------------- 8. Tile-Column Sparse Moran's I (`sscm_morans_i_sparse`) */

#define SSCM_MORAN_FALLBACK_DENSE (-99)

typedef struct {
    uint16_t *col;
    double *val;
    size_t len;
    size_t cap;
} sscm_moran_sp_blk;

static inline int sscm_moran_sp_push(sscm_moran_sp_blk *b, uint16_t c, double v) {
    if (SSCM_UNLIKELY(b->len == b->cap)) {
        size_t ncap = b->cap ? (b->cap * 2u) : 256u;
        uint16_t *nc = (uint16_t *)realloc(b->col, ncap * sizeof(uint16_t));
        if (!nc) return SSCM_ENOMEM;
        b->col = nc;
        double *nv = (double *)realloc(b->val, ncap * sizeof(double));
        if (!nv) return SSCM_ENOMEM;
        b->val = nv;
        b->cap = ncap;
    }
    b->col[b->len] = c;
    b->val[b->len] = v;
    b->len++;
    return SSCM_OK;
}

typedef struct {
    const sscm_store *St;
    const sscm_view *V;
    int32_t B;
    int is_f32;
    int64_t block_rows;
    int n_slots;
    const double *rc_sum;
    int64_t *row_cnt;
    sscm_moran_sp_blk *blks;
    int64_t *slot_nnz;
    double *slot_sum;
    double *slot_sumsq;
    double *slot_cross;
    double *slot_min_nz;
    double *slot_max_nz;
    const int64_t *ip;
    uint16_t *flat_col;
    double *flat_val;
    const int64_t *w_indptr;
    const int32_t *w_indices;
    const double *w_data;
    double *slot_xwx;
    double *slot_row_x;
    uint32_t *slot_mark;
    atomic_i32 err;
} sscm_moran_sp_ctx;

static void sscm_moran_sp_extract_item(void *vctx, int64_t blk, sscm_scratch *sc) {
    sscm_moran_sp_ctx *ctx = (sscm_moran_sp_ctx *)vctx;
    if (atomic_get32(&ctx->err) || sc->slot >= ctx->n_slots) return;
    const sscm_store *St = ctx->St;
    const sscm_view *V = ctx->V;
    const int32_t B = ctx->B;
    const int is_raw = (V->eval_mode == SSCM_EVAL_RAW);
    const int is_lut = (V->eval_mode == SSCM_EVAL_LUT16);
    const int row_uniform_one = (V->eval_mode != SSCM_EVAL_INLINE && !V->c_post);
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

    sscm_row_lut lut = {0};
    for (int64_t ro = r0; ro < r1; ro++) {
        int64_t sr = sscm_view_stored_row(St, V, ro);
        sscm_rec R;
        const uint8_t *buf = sscm_rec_open_mask(St, sr, V->want_mask, &R);
        uint64_t mk = R.tile_mask & V->want_mask;
        if (!mk) {
            ctx->row_cnt[ro + 1] = 0;
            continue;
        }
        if (is_lut) sscm_lut_init(&lut, V, ro);
        double w1 = is_raw ? 1.0 : lut.w1;
        if (ctx->is_f32) w1 = (double)(float)w1;
        double rcw = ctx->rc_sum[ro];
        size_t before = bb->len;

        for (; mk; mk &= mk - 1ULL) {
            int s = ctz64(mk);
            uint32_t glo = (uint32_t)St->L.tile_col_cuts[s];
            uint32_t U = sscm_tile_cols(St, s);
            size_t vpos = 0u;
            uint32_t m = sscm_tile(buf, &R, s, U, sc->ids, NULL, sc, &vpos);
            if (!m) continue;
            sscm_vh H;
            sscm_vhdr(buf, vpos, R.tile_end[s], m, &H);
            if (!H.all_ones) sscm_values_from_vh(buf, &H, m, sc->vals);

            if (row_uniform_one && H.all_ones) {
                if (w1 == 0.0) continue;
                for (uint32_t j = 0; j < m; j++) {
                    int32_t sid = (int32_t)(glo + sc->ids[j]);
                    int32_t co = V->col_of_stored ? V->col_of_stored[sid] : St->L.src_of_stored[sid];
                    if (co < 0) continue;
                    if (sscm_moran_sp_push(bb, (uint16_t)co, w1) != SSCM_OK) {
                        atomic_claim32(&ctx->err, SSCM_ENOMEM);
                        return;
                    }
                    lnnz[co]++;
                    lsum[co] += w1;
                    lssq[co] += w1 * w1;
                    lcrs[co] += rcw * w1;
                    if (w1 < lmin[co]) lmin[co] = w1;
                    if (w1 > lmax[co]) lmax[co] = w1;
                }
            } else {
                double vchunk[64];
                const uint32_t *vsrc = H.all_ones ? NULL : sc->vals;
                for (uint32_t o = 0; o < m; o += 64u) {
                    unsigned e = (m - o < 64u) ? (m - o) : 64u;
                    sscm_eval_seg_chunk_f64(V, &lut, ro, glo, sc->ids + o, vsrc ? (vsrc + o) : NULL, e, 1, vchunk);
                    for (unsigned j = 0; j < e; j++) {
                        int32_t sid = (int32_t)(glo + sc->ids[o + j]);
                        int32_t co = V->col_of_stored ? V->col_of_stored[sid] : St->L.src_of_stored[sid];
                        if (co < 0) continue;
                        double vd = ctx->is_f32 ? (double)(float)vchunk[j] : vchunk[j];
                        if (vd == 0.0) continue;
                        if (sscm_moran_sp_push(bb, (uint16_t)co, vd) != SSCM_OK) {
                            atomic_claim32(&ctx->err, SSCM_ENOMEM);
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
            }
        }
        ctx->row_cnt[ro + 1] = (int64_t)(bb->len - before);
        if (sscm_job_stop_often(sc)) return;
    }
}

static void sscm_moran_sp_copy_item(void *vctx, int64_t blk, sscm_scratch *sc SSCM_UNUSED) {
    sscm_moran_sp_ctx *ctx = (sscm_moran_sp_ctx *)vctx;
    sscm_moran_sp_blk *bb = &ctx->blks[blk];
    if (bb->len == 0u) return;
    int64_t r0 = blk * ctx->block_rows;
    int64_t dst = ctx->ip[r0];
    memcpy(ctx->flat_col + dst, bb->col, bb->len * sizeof(uint16_t));
    memcpy(ctx->flat_val + dst, bb->val, bb->len * sizeof(double));
}

static void sscm_moran_sp_lag_item(void *vctx, int64_t blk, sscm_scratch *sc) {
    sscm_moran_sp_ctx *ctx = (sscm_moran_sp_ctx *)vctx;
    if (sc->slot >= ctx->n_slots) return;
    const int32_t B = ctx->B;
    const int64_t r0 = blk * ctx->block_rows;
    const int64_t r1 = (r0 + ctx->block_rows < ctx->V->n_out_rows) ? (r0 + ctx->block_rows) : ctx->V->n_out_rows;
    size_t sb = (size_t)sc->slot * (size_t)B;
    double *SSCM_RESTRICT lxwx = ctx->slot_xwx + sb;
    double *SSCM_RESTRICT row_x = ctx->slot_row_x + sb;
    uint32_t *SSCM_RESTRICT mark = ctx->slot_mark + sb;
    memset(mark, 0, (size_t)B * sizeof(uint32_t));
    uint32_t tag = 1u;

    const int64_t *SSCM_RESTRICT ip = ctx->ip;
    const uint16_t *SSCM_RESTRICT fcol = ctx->flat_col;
    const double *SSCM_RESTRICT fval = ctx->flat_val;

    for (int64_t i = r0; i < r1; i++) {
        int64_t a0 = ip[i], a1 = ip[i + 1];
        if (a0 == a1) continue;
        int64_t wp0 = ctx->w_indptr[i], wp1 = ctx->w_indptr[i + 1];
        if (wp0 == wp1) continue;
        if (++tag == 0u) {
            memset(mark, 0, (size_t)B * sizeof(uint32_t));
            tag = 1u;
        }
        for (int64_t a = a0; a < a1; a++) {
            uint16_t c = fcol[a];
            mark[c] = tag;
            row_x[c] = fval[a];
        }
        for (int64_t wp = wp0; wp < wp1; wp++) {
            int32_t j = ctx->w_indices[wp];
            int64_t b0 = ip[j], b1 = ip[j + 1];
            if (b0 == b1) continue;
            double wij = ctx->w_data[wp];
            for (int64_t b = b0; b < b1; b++) {
                uint16_t c = fcol[b];
                if (mark[c] == tag) {
                    lxwx[c] += wij * row_x[c] * fval[b];
                }
            }
        }
        if ((i & 255) == 0 && sscm_job_stop_often(sc)) return;
    }
}

static int sscm_morans_i_sparse(
    const sscm_store *St, const sscm_view *V,
    const int64_t *w_indptr, const int32_t *w_indices, const double *w_data, int64_t w_nnz,
    const double *rc_sum, double s0, int is_f32, int w_checked, int nthreads,
    double *out_num, double *out_den
) {
    const int64_t N = V->n_out_rows;
    const int32_t B = (int32_t)V->n_out_cols;
    if (N <= 0 || B <= 0) return SSCM_OK;
    if (V->has_dup_cols || B > 32768) return SSCM_MORAN_FALLBACK_DENSE;

    if (w_indptr[0] < 0 || w_indptr[N] > w_nnz) return SSCM_EINVAL;
    int64_t used_nnz = w_indptr[N];
    if (!w_checked) {
        for (int64_t i = 0; i < N; i++) {
            if (w_indptr[i] > w_indptr[i + 1]) return SSCM_EINVAL;
        }
        for (int64_t p = 0; p < used_nnz; p++) {
            if (w_indices[p] < 0 || w_indices[p] >= N) return SSCM_EINVAL;
        }
    }
    if (St->total_nnz == 0ULL || V->want_mask == 0ULL || used_nnz == 0) {
        memset(out_num, 0, (size_t)B * sizeof(double));
        memset(out_den, 0, (size_t)B * sizeof(double));
        return SSCM_OK;
    }

    int nt = nthreads < 1 ? 1 : (nthreads > SSCM_MAXT ? SSCM_MAXT : nthreads);
    sscm_store St_loc;
    int32_t *tmp_sos = NULL;
    if (sscm_store_with_sos(St, !V->col_of_stored, St->L.tile_col_cuts[St->L.n_tile_cols], nt, &St_loc, &tmp_sos) != SSCM_OK) {
        return SSCM_ENOMEM;
    }
    int n_slots = nt + 2;
    int64_t block_rows = 512;
    if (N / block_rows < (int64_t)nt * 2) {
        block_rows = ((N / ((int64_t)nt * 4)) + 31) & ~(int64_t)31;
        if (block_rows < 32) block_rows = 32;
    }
    int64_t n_blocks = (N + block_rows - 1) / block_rows;
    size_t sb_len = (size_t)n_slots * (size_t)B;

    int64_t *ip = (int64_t *)calloc((size_t)(N + 1), sizeof(int64_t));
    sscm_moran_sp_blk *blks = (sscm_moran_sp_blk *)calloc((size_t)n_blocks, sizeof(sscm_moran_sp_blk));
    int64_t *slot_nnz = (int64_t *)calloc(sb_len, sizeof(int64_t));
    double *dbuf = (double *)calloc(sb_len * 7u, sizeof(double));
    uint32_t *slot_mark = (uint32_t *)malloc(sb_len * sizeof(uint32_t));
    if (!ip || !blks || !slot_nnz || !dbuf || !slot_mark) {
        free(ip); free(blks); free(slot_nnz); free(dbuf); free(slot_mark); free(tmp_sos);
        return SSCM_ENOMEM;
    }
    double *slot_sum = dbuf;
    double *slot_sumsq = slot_sum + sb_len;
    double *slot_cross = slot_sumsq + sb_len;
    double *slot_min_nz = slot_cross + sb_len;
    double *slot_max_nz = slot_min_nz + sb_len;
    double *slot_xwx = slot_max_nz + sb_len;
    double *slot_row_x = slot_xwx + sb_len;
    for (size_t i = 0; i < sb_len; i++) {
        slot_min_nz[i] = INFINITY;
        slot_max_nz[i] = -INFINITY;
    }

    sscm_moran_sp_ctx ctx;
    memset(&ctx, 0, sizeof(ctx));
    ctx.St = &St_loc;
    ctx.V = V;
    ctx.B = B;
    ctx.is_f32 = is_f32;
    ctx.block_rows = block_rows;
    ctx.n_slots = n_slots;
    ctx.rc_sum = rc_sum;
    ctx.row_cnt = ip;
    ctx.blks = blks;
    ctx.slot_nnz = slot_nnz;
    ctx.slot_sum = slot_sum;
    ctx.slot_sumsq = slot_sumsq;
    ctx.slot_cross = slot_cross;
    ctx.slot_min_nz = slot_min_nz;
    ctx.slot_max_nz = slot_max_nz;
    ctx.ip = ip;
    ctx.w_indptr = w_indptr;
    ctx.w_indices = w_indices;
    ctx.w_data = w_data;
    ctx.slot_xwx = slot_xwx;
    ctx.slot_row_x = slot_row_x;
    ctx.slot_mark = slot_mark;

    sscm_scratch_spec spec1 = {sscm_tile_buf_len(&St_loc), 0u};
    int rc = sscm_parallel_for(
        n_blocks, nt,
        St_loc.L.tile_row_shift ? sscm_moran_sp_extract_item_tr : sscm_moran_sp_extract_item,
        &ctx, &spec1
    );
    free(tmp_sos);
    int werr = atomic_get32(&ctx.err);
    if (werr != 0) rc = werr;

    uint16_t *flat_col = NULL;
    double *flat_val = NULL;
    if (rc == SSCM_OK) {
        for (int64_t i = 0; i < N; i++) ip[i + 1] += ip[i];
        int64_t total_m = ip[N];
        if (total_m == 0) {
            memset(out_num, 0, (size_t)B * sizeof(double));
            memset(out_den, 0, (size_t)B * sizeof(double));
            goto cleanup;
        }
        /* Check for ultra-rare 100%-dense near-constant column needing centered fallback */
        for (int32_t c = 0; c < B; c++) {
            int64_t cnnz = 0;
            double s = 0.0, ssq = 0.0, mn = INFINITY, mx = -INFINITY;
            for (int k = 0; k < n_slots; k++) {
                size_t idx = (size_t)k * (size_t)B + (size_t)c;
                cnnz += slot_nnz[idx];
                s += slot_sum[idx];
                ssq += slot_sumsq[idx];
                if (slot_min_nz[idx] < mn) mn = slot_min_nz[idx];
                if (slot_max_nz[idx] > mx) mx = slot_max_nz[idx];
            }
            if (cnnz == N && mx > mn && !(is_f32 && (float)(mx - mn) == 0.0f)) {
                double mu_c = s / (double)N;
                double den_c = ssq - (double)N * mu_c * mu_c;
                if (den_c <= 1e-6 * ssq) {
                    rc = SSCM_MORAN_FALLBACK_DENSE;
                    goto cleanup;
                }
            }
        }
        /* If slab density > 25%, dense SIMD slab is faster than sparse intersection */
        if (total_m > (N * (int64_t)B) / 4) {
            rc = SSCM_MORAN_FALLBACK_DENSE;
            goto cleanup;
        }

        flat_col = (uint16_t *)malloc((size_t)total_m * sizeof(uint16_t));
        flat_val = (double *)malloc((size_t)total_m * sizeof(double));
        if (!flat_col || !flat_val) {
            rc = SSCM_ENOMEM;
            goto cleanup;
        }
        ctx.flat_col = flat_col;
        ctx.flat_val = flat_val;
        rc = sscm_parallel_for(n_blocks, nt, sscm_moran_sp_copy_item, &ctx, NULL);
        for (int64_t b = 0; b < n_blocks; b++) {
            free(blks[b].col); blks[b].col = NULL;
            free(blks[b].val); blks[b].val = NULL;
        }
    }

    if (rc == SSCM_OK) {
        rc = sscm_parallel_for(n_blocks, nt, sscm_moran_sp_lag_item, &ctx, NULL);
    }

    if (rc == SSCM_OK) {
        for (int32_t c = 0; c < B; c++) {
            int64_t cnnz = 0;
            double s = 0.0, ssq = 0.0, crs = 0.0, xwx = 0.0, mn_nz = INFINITY, mx_nz = -INFINITY;
            for (int k = 0; k < n_slots; k++) {
                size_t idx = (size_t)k * (size_t)B + (size_t)c;
                cnnz += slot_nnz[idx];
                s += slot_sum[idx];
                ssq += slot_sumsq[idx];
                crs += slot_cross[idx];
                xwx += slot_xwx[idx];
                if (slot_min_nz[idx] < mn_nz) mn_nz = slot_min_nz[idx];
                if (slot_max_nz[idx] > mx_nz) mx_nz = slot_max_nz[idx];
            }
            double mn, mx;
            if (cnnz == 0) {
                mn = 0.0; mx = 0.0;
            } else if (cnnz < N) {
                mn = (mn_nz < 0.0) ? mn_nz : 0.0;
                mx = (mx_nz > 0.0) ? mx_nz : 0.0;
            } else {
                mn = mn_nz; mx = mx_nz;
            }
            if (!(mx > mn) || (is_f32 && (float)(mx - mn) == 0.0f)) {
                out_num[c] = 0.0;
                out_den[c] = 0.0;
            } else {
                double mu_c = s / (double)N;
                double den_c = ssq - (double)N * mu_c * mu_c;
                if (den_c <= 0.0) {
                    out_num[c] = 0.0;
                    out_den[c] = 0.0;
                } else {
                    out_num[c] = xwx - mu_c * crs + s0 * mu_c * mu_c;
                    out_den[c] = den_c;
                }
            }
        }
    }

cleanup:
    free(flat_col);
    free(flat_val);
    for (int64_t b = 0; b < n_blocks; b++) {
        free(blks[b].col);
        free(blks[b].val);
    }
    free(blks);
    free(ip);
    free(slot_nnz);
    free(dbuf);
    free(slot_mark);
    return rc;
}

#endif /* SSCM_OPS_SPMM_H */
