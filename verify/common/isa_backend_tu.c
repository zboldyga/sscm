/* isa_backend_tu.c: Standalone `<Python.h>`-free C11 unity translation unit exporting
 * `extern const sscm_isa_vtbl SSCM_VTBL_SYM;`.
 *
 * Compile targets:
 *   - Scalar C11 : `-O2 -std=gnu11 -ffp-contract=off -DSSCM_FORCE_SCALAR -DSSCM_VTBL_SYM=sscm_isa_scalar -DSSCM_VTBL_NAME='"scalar"'`
 *   - ARM64 NEON : `-O3 -std=gnu11 -ffp-contract=off -DSSCM_VTBL_SYM=sscm_isa_neon -DSSCM_VTBL_NAME='"neon"'`
 *   - ARM64 SVE2 : `-O3 -std=gnu11 -ffp-contract=off -march=armv8.2-a+sve+sve2-bitperm -DSSCM_VTBL_SYM=sscm_isa_sve -DSSCM_VTBL_NAME='"sve"'`
 *   - x86 AVX2   : `-O3 -std=gnu11 -ffp-contract=off -mavx2 -mbmi -mbmi2 -mlzcnt -mpopcnt -mfma -DSSCM_VTBL_SYM=sscm_isa_avx2 -DSSCM_VTBL_NAME='"avx2"'`
 *   - x86 AVX512 : `-O3 -std=gnu11 -ffp-contract=off -mavx2 -mbmi -mbmi2 -mlzcnt -mpopcnt -mfma -mavx512f -mavx512bw -mavx512dq -mavx512vl -DSSCM_VTBL_SYM=sscm_isa_avx512 -DSSCM_VTBL_NAME='"avx512"'`
 */

#if defined(SSCM_FORCE_SCALAR) || defined(SSCM_ISA_SCALAR) || defined(SSCM_ENABLE_OOM_INJECT)
#ifndef SSCM_OOM_IMPLEMENTATION
#define SSCM_OOM_IMPLEMENTATION 1
#endif
#define SSCM_OOM_INTERPOSE_MACROS 1
#include "oom_inject.h"
#endif

#if defined(__has_include)
#if __has_include("validate.c")
#include "validate.c"
#include "encode.c"
#include "ops_impl.h"
#else
#include "../../src/sscm/_core/validate.c"
#include "../../src/sscm/_core/encode.c"
#include "../../src/sscm/_core/ops_impl.h"
#endif
#else
#include "../../src/sscm/_core/validate.c"
#include "../../src/sscm/_core/encode.c"
#include "../../src/sscm/_core/ops_impl.h"
#endif

#include "isa_vtbl.h"

#ifndef SSCM_VTBL_SYM
#if defined(SSCM_FORCE_SCALAR) || defined(SSCM_ISA_SCALAR)
#define SSCM_VTBL_SYM  sscm_isa_scalar
#ifndef SSCM_VTBL_NAME
#define SSCM_VTBL_NAME "scalar"
#endif
#elif defined(SSCM_ISA_AVX512) || (defined(__AVX512F__) && defined(__AVX512BW__))
#define SSCM_VTBL_SYM  sscm_isa_avx512
#ifndef SSCM_VTBL_NAME
#define SSCM_VTBL_NAME "avx512"
#endif
#elif defined(SSCM_ISA_AVX2) || defined(__AVX2__)
#define SSCM_VTBL_SYM  sscm_isa_avx2
#ifndef SSCM_VTBL_NAME
#define SSCM_VTBL_NAME "avx2"
#endif
#elif defined(SSCM_ISA_SVE) || defined(__ARM_FEATURE_SVE)
#define SSCM_VTBL_SYM  sscm_isa_sve
#ifndef SSCM_VTBL_NAME
#define SSCM_VTBL_NAME "sve"
#endif
#elif defined(SSCM_ISA_NEON) || defined(__aarch64__) || defined(_M_ARM64)
#define SSCM_VTBL_SYM  sscm_isa_neon
#ifndef SSCM_VTBL_NAME
#define SSCM_VTBL_NAME "neon"
#endif
#else
#define SSCM_VTBL_SYM  sscm_isa_scalar
#ifndef SSCM_VTBL_NAME
#define SSCM_VTBL_NAME "scalar"
#endif
#endif
#endif

#define SSCM_VTBL_STR2(x) #x
#define SSCM_VTBL_STR(x)  SSCM_VTBL_STR2(x)
#ifndef SSCM_VTBL_NAME
#define SSCM_VTBL_NAME SSCM_VTBL_STR(SSCM_VTBL_SYM)
#endif

static void vtbl_buf_free(void *ptr) {
    free(ptr);
}

static int vtbl_extract_store_meta(
    const sscm_store *St,
    uint64_t *out_rbo,
    uint32_t *out_gr_nnz,
    uint64_t *out_gr_sum,
    uint64_t *out_col_nnz_st,
    int32_t *out_src_of_stored,
    int64_t *out_row_order
) {
    if (!St) return SSCM_EINVAL;
    int64_t gr = St->grid_rows;
    int32_t G = St->L.n_cols;
    if (out_rbo) {
        out_rbo[0] = 0ULL;
        for (int64_t r = 0; r < gr; r++) {
            uint64_t b0 = 0ULL, b1 = 0ULL;
            sscm_rbo_pair(St, r, &b0, &b1);
            out_rbo[r] = b0;
            out_rbo[r + 1] = b1;
        }
    }
    if (out_gr_nnz) {
        for (int64_t r = 0; r < gr; r++) out_gr_nnz[r] = sscm_grid_row_nnz_at(St, r);
    }
    if (out_gr_sum) {
        for (int64_t r = 0; r < gr; r++) out_gr_sum[r] = sscm_grid_row_sum_at(St, r);
    }
    if (out_col_nnz_st) {
        for (int32_t g = 0; g < G; g++) out_col_nnz_st[g] = sscm_col_nnz_st_at(St, g);
    }
    if (out_src_of_stored && G > 0) {
        if (St->L.src_of_stored) {
            memcpy(out_src_of_stored, St->L.src_of_stored, (size_t)G * sizeof(int32_t));
        } else {
            sscm_sos_decode_range(St, G, 1, out_src_of_stored);
        }
    }
    if (out_row_order && St->L.has_row_order) {
        for (int64_t r = 0; r < St->n_rows; r++) {
            out_row_order[r] = (int64_t)sscm_pfor64_get(&St->rord_pfor, r);
        }
    }
    return SSCM_OK;
}

static int vtbl_extract_provenance(
    const sscm_store *St,
    const uint8_t **out_prov,
    size_t *out_prov_len
) {
    if (!St || !out_prov || !out_prov_len) return SSCM_EINVAL;
    *out_prov = NULL;
    *out_prov_len = 0u;
    if (!St->aux) return SSCM_OK;
    const uint8_t *atab = St->aux + SSCM_HEADER_BYTES;
    size_t off = SSCM_AUX_SEC_OFFSET;
    for (int i = 0; i < 6; i++) {
        off += (size_t)load_u64_le(atab + 400 + 8 * i);
    }
    size_t n6 = (size_t)load_u64_le(atab + 400 + 8 * 6);
    if (n6 == 0u) return SSCM_OK;
    const uint8_t *sec6 = St->aux + off;
    const uint8_t *nul = (const uint8_t *)memchr(sec6, 0, n6);
    *out_prov = sec6;
    *out_prov_len = nul ? (size_t)(nul - sec6) : n6;
    return SSCM_OK;
}

static uint32_t vtbl_svec_get_raw(const sscm_svec *sv, int64_t raw_ro) {
    return sscm_svec_get_raw(sv, raw_ro);
}

static void vtbl_svec_get_block64(const sscm_svec *sv, int64_t ro0, int nb, uint16_t *out_codes) {
    sscm_svec_get_block64(sv, ro0, nb, out_codes);
}

static int vtbl_svec_init(sscm_svec *sv, const uint8_t *blob, size_t blob_len, int full_check) {
    return sscm_svec_init(sv, blob, blob_len, full_check);
}

static int vtbl_to_csc(
    const sscm_store *St, const sscm_view *V, int nz_only, int out_kind, int nthreads,
    int64_t *out_nnz,
    int64_t **out_ip,
    int32_t **out_idx,
    uint8_t **out_dat,
    size_t *out_dat_bytes
) {
    if (!St || !V || !out_nnz || !out_ip || !out_idx || !out_dat || !out_dat_bytes) return SSCM_EINVAL;
    *out_nnz = 0;
    *out_ip = NULL;
    *out_idx = NULL;
    *out_dat = NULL;
    *out_dat_bytes = 0u;

    const int64_t G_out = V->n_out_cols;
    int64_t *ip = (int64_t *)calloc((size_t)G_out + 1u, sizeof(int64_t));
    if (!ip) return SSCM_ENOMEM;

    int rc = sscm_to_csc_indptr(St, V, nz_only, nthreads, ip);
    if (rc != SSCM_OK) {
        free(ip);
        return rc;
    }

    int64_t nnz = ip[G_out];
    size_t esz = sscm_kind_elem_size(out_kind);
    size_t idx_bytes = (nnz > 0) ? ((size_t)nnz * sizeof(int32_t)) : sizeof(int32_t);
    size_t dat_bytes = (nnz > 0) ? ((size_t)nnz * esz) : esz;

    int32_t *idx = (int32_t *)malloc(idx_bytes);
    uint8_t *dat = (uint8_t *)malloc(dat_bytes);
    if (!idx || !dat) {
        free(idx);
        free(dat);
        free(ip);
        return SSCM_ENOMEM;
    }

    if (nnz > 0) {
        rc = sscm_to_csc_fill(St, V, nz_only, ip, idx, 0, dat, out_kind, nthreads);
        if (rc != SSCM_OK) {
            free(idx);
            free(dat);
            free(ip);
            return rc;
        }
    }

    *out_nnz = nnz;
    *out_ip = ip;
    *out_idx = idx;
    *out_dat = dat;
    *out_dat_bytes = (size_t)nnz * esz;
    return SSCM_OK;
}

typedef struct {
    int64_t N_out;
    int want_vals;
    size_t row_cap;
    int64_t block_rows;
    int n_slots;
    int32_t *slot_cols;
    double *slot_vals;
    int64_t *row_cnts;
    const int64_t *indptr;
    int32_t *out_indices;
    double *out_data;
    int pass;
} vtbl_cursor_decode_ctx;

static void vtbl_cursor_decode_item(
    void *vctx, int64_t blk, int slot, sscm_row_cursor *cursor, void *extra_scratch
) {
    (void)extra_scratch;
    vtbl_cursor_decode_ctx *ctx = (vtbl_cursor_decode_ctx *)vctx;
    if (slot < 0 || slot >= ctx->n_slots || !cursor) {
        SSCM_HEADLESS_C_API_V1.set_error(cursor, SSCM_EINVAL);
        return;
    }
    int64_t r0 = blk * ctx->block_rows;
    int64_t r1 = (r0 + ctx->block_rows < ctx->N_out) ? (r0 + ctx->block_rows) : ctx->N_out;
    int32_t *lcols = ctx->slot_cols + (size_t)slot * ctx->row_cap;
    double *lvals = ctx->want_vals ? (ctx->slot_vals + (size_t)slot * ctx->row_cap) : NULL;

    for (int64_t ro = r0; ro < r1; ro++) {
        size_t m = SSCM_HEADLESS_C_API_V1.decode_row_f64(cursor, ro, lcols, lvals);
        if (m == (size_t)-1) {
            return;
        }
        if (ctx->pass == 0) {
            ctx->row_cnts[ro] = (int64_t)m;
        } else {
            int64_t p0 = ctx->indptr[ro];
            int64_t exp_m = ctx->indptr[ro + 1] - p0;
            if ((int64_t)m != exp_m) {
                SSCM_HEADLESS_C_API_V1.set_error(cursor, SSCM_ECORRUPT);
                return;
            }
            if (m > 0u) {
                memcpy(ctx->out_indices + p0, lcols, m * sizeof(int32_t));
                if (ctx->want_vals && ctx->out_data) {
                    memcpy(ctx->out_data + p0, lvals, m * sizeof(double));
                }
            }
        }
        if (((ro - r0) & 15) == 15 && SSCM_HEADLESS_C_API_V1.should_stop(cursor)) return;
    }
}

static int vtbl_decode_rows_via_c_api(
    const sscm_store *St, const sscm_view *V,
    int want_vals, int nthreads,
    int64_t **out_indptr,
    int32_t **out_indices,
    double **out_data
) {
    if (!St || !V || !out_indptr || !out_indices || (want_vals && !out_data)) return SSCM_EINVAL;
    *out_indptr = NULL;
    *out_indices = NULL;
    if (out_data) *out_data = NULL;

    sscm_headless_view_pair pair = {St, V};
    const sscm_view_handle *handle = NULL;
    int64_t N_out = 0, G_out = 0;
    int max_slots = 0, has_dup = 0;
    if (SSCM_HEADLESS_C_API_V1.unwrap_view((PyObject *)&pair, &handle, &N_out, &G_out, &max_slots, &has_dup) != 0) {
        return SSCM_EINVAL;
    }

    int64_t *ip = (int64_t *)calloc((size_t)N_out + 1u, sizeof(int64_t));
    if (!ip) return SSCM_ENOMEM;
    if (N_out == 0 || G_out == 0) {
        int32_t *idx = (int32_t *)malloc(sizeof(int32_t));
        double *dat = want_vals ? (double *)malloc(sizeof(double)) : NULL;
        if (!idx || (want_vals && !dat)) {
            free(idx);
            free(dat);
            free(ip);
            return SSCM_ENOMEM;
        }
        *out_indptr = ip;
        *out_indices = idx;
        if (out_data) *out_data = dat;
        return SSCM_OK;
    }

    int nt = nthreads < 1 ? 1 : (nthreads > SSCM_MAXT ? SSCM_MAXT : nthreads);
    int n_slots = nt + 2;
    if (n_slots > max_slots) n_slots = max_slots;
    size_t row_cap = SSCM_HEADLESS_C_API_V1.row_buf_cap(handle);
    if (row_cap < 1u) row_cap = 1u;

    int64_t block_rows = 256;
    if (N_out / block_rows < (int64_t)nt * 2) {
        block_rows = N_out / ((int64_t)nt * 4);
        if (block_rows < 4) block_rows = 4;
    }
    int64_t n_blocks = (N_out + block_rows - 1) / block_rows;

    int32_t *slot_cols = (int32_t *)malloc((size_t)n_slots * row_cap * sizeof(int32_t));
    double *slot_vals = want_vals ? (double *)malloc((size_t)n_slots * row_cap * sizeof(double)) : NULL;
    if (!slot_cols || (want_vals && !slot_vals)) {
        free(slot_cols);
        free(slot_vals);
        free(ip);
        return SSCM_ENOMEM;
    }

    vtbl_cursor_decode_ctx ctx;
    memset(&ctx, 0, sizeof(ctx));
    ctx.N_out = N_out;
    ctx.want_vals = want_vals;
    ctx.row_cap = row_cap;
    ctx.block_rows = block_rows;
    ctx.n_slots = n_slots;
    ctx.slot_cols = slot_cols;
    ctx.slot_vals = slot_vals;
    ctx.row_cnts = ip + 1;
    ctx.pass = 0;

    int rc = SSCM_HEADLESS_C_API_V1.parallel_for(handle, n_blocks, nt, 0u, vtbl_cursor_decode_item, &ctx);
    if (rc != SSCM_OK) {
        free(slot_cols);
        free(slot_vals);
        free(ip);
        return rc;
    }

    for (int64_t r = 0; r < N_out; r++) ip[r + 1] += ip[r];
    int64_t nnz = ip[N_out];
    int32_t *idx = (int32_t *)malloc((nnz > 0 ? (size_t)nnz : 1u) * sizeof(int32_t));
    double *dat = want_vals ? (double *)malloc((nnz > 0 ? (size_t)nnz : 1u) * sizeof(double)) : NULL;
    if (!idx || (want_vals && !dat)) {
        free(idx);
        free(dat);
        free(slot_cols);
        free(slot_vals);
        free(ip);
        return SSCM_ENOMEM;
    }

    if (nnz > 0) {
        ctx.indptr = ip;
        ctx.out_indices = idx;
        ctx.out_data = dat;
        ctx.pass = 1;
        rc = SSCM_HEADLESS_C_API_V1.parallel_for(handle, n_blocks, nt, 0u, vtbl_cursor_decode_item, &ctx);
        if (rc != SSCM_OK) {
            free(idx);
            free(dat);
            free(slot_cols);
            free(slot_vals);
            free(ip);
            return rc;
        }
    }

    free(slot_cols);
    free(slot_vals);
    *out_indptr = ip;
    *out_indices = idx;
    if (out_data) *out_data = dat;
    return SSCM_OK;
}

static int vtbl_rmatmul_sparse(
    const sscm_store *St, const sscm_view *V,
    int64_t m_rows, const int64_t *w_indptr, const int32_t *w_indices, const double *w_data, int64_t w_nnz,
    int dtype_tag, int nthreads,
    void *Y, int64_t ldy
) {
    return sscm_rspgemm_item_dispatch(
        St, V, m_rows, w_indptr, w_indices, w_data, w_nnz,
        dtype_tag, 0, nthreads, Y, ldy,
        NULL, NULL, NULL, NULL, NULL, NULL
    );
}

static int vtbl_rmatmul_sparse_csr(
    const sscm_store *St, const sscm_view *V,
    int64_t m_rows, const int64_t *w_indptr, const int32_t *w_indices, const double *w_data, int64_t w_nnz,
    int dtype_tag, int nthreads,
    int64_t *out_indptr,
    void **out_idx_buf, size_t *out_idx_bytes, int *out_is_i64,
    uint8_t **out_dat_buf, size_t *out_dat_bytes
) {
    return sscm_rspgemm_item_dispatch(
        St, V, m_rows, w_indptr, w_indices, w_data, w_nnz,
        dtype_tag, 1, nthreads, NULL, 0,
        out_indptr, out_idx_buf, out_idx_bytes, out_is_i64, out_dat_buf, out_dat_bytes
    );
}

static void vtbl_purge_caches(void) {
#ifndef SSCM_VERIFY_SEQ
    for (int b = 0; b < SSCM_CSR_POOL_BLKS; b++) {
        free(sscm_csr_pool_blks[b].idx_buf);
        free(sscm_csr_pool_blks[b].dat_buf);
        memset(&sscm_csr_pool_blks[b], 0, sizeof(sscm_csr_stage_blk));
    }
    atomic_set32(&sscm_csr_pool_busy, 0);

    mutex_lock(&SSCM_POOL.mu);
    if (SSCM_POOL.total == 0 && SSCM_POOL.workers == 0) {
        sscm_arena *cur = SSCM_POOL.all;
        while (cur) {
            sscm_arena *nxt = cur->next_all;
            free(cur->p);
            free(cur);
            cur = nxt;
        }
        SSCM_POOL.all = NULL;
        SSCM_POOL.spare = NULL;
    }
    mutex_unlock(&SSCM_POOL.mu);
#endif
}

EXPORT const sscm_isa_vtbl SSCM_VTBL_SYM = {
    SSCM_VTBL_NAME,
    vtbl_buf_free,
    vtbl_purge_caches,

    /* 1. Store open/validate */
    sscm_open_and_validate_store,
    sscm_validate_grid_rows,
    sscm_store_owned_free,
    vtbl_extract_store_meta,
    vtbl_extract_provenance,

    /* 2. Encoding & transcoders */
    sscm_scan_csr_chunk,
    sscm_encode_csr_payload,
    sscm_frame_data_chunks,
    sscm_build_aux,
    sscm_scan_store_subset,
    sscm_transcode_rows,
    sscm_shuffle_copy,
    sscm_pack_grid_rows_core,

    /* 3. SSCMSV01 */
    sscm_encode_svec_f64,
    vtbl_svec_init,
    vtbl_svec_get_raw,
    vtbl_svec_get_block64,

    /* 4. Materializers */
    sscm_to_dense,
    sscm_to_csr,
    vtbl_to_csc,
    sscm_pack_csr_tokens,

    /* 5. Headless C-API v1 cursor */
    &SSCM_HEADLESS_C_API_V1,
    vtbl_decode_rows_via_c_api,

    /* 6. Reductions */
    sscm_reduce,
    sscm_reduce_u64,
    sscm_group_reduce,
    sscm_row_topn,
    sscm_scan_raw,

    /* 7. Linear algebra */
    sscm_matmul,
    sscm_rmatmul,
    sscm_matmul_sparse,
    vtbl_rmatmul_sparse,
    sscm_matmul_sparse_csr,
    vtbl_rmatmul_sparse_csr,
    sscm_gram_csr
};
