/* encode.c: Parallel S2c encoder, CSR Pass-1 scanner,
   stream framer (`SSCMDAT\x01` + `SSCMAUX\x01` + xxHash64), and Store->Store transcoder. */
#ifndef SSCM_ENCODE_C
#define SSCM_ENCODE_C

#include <math.h>
#include <stdlib.h>
#include <string.h>
#include "xxhash64.h"
#include "decode.h"

/* ---------------------------------------------------------------- Input CSR count reader & sorter */

static inline int sscm_read_count_entry(const void *data, int data_kind, int64_t idx, uint32_t *out) {
    switch (data_kind) {
    case SSCM_IN_U32:
        *out = ((const uint32_t *)data)[idx];
        return SSCM_OK;
    case SSCM_IN_I32: {
        int32_t v = ((const int32_t *)data)[idx];
        if (SSCM_UNLIKELY(v < 0)) return SSCM_ENEG;
        *out = (uint32_t)v;
        return SSCM_OK;
    }
    case SSCM_IN_I64: {
        int64_t v = ((const int64_t *)data)[idx];
        if (SSCM_UNLIKELY((uint64_t)v > 0xFFFFFFFFULL)) return (v < 0) ? SSCM_ENEG : SSCM_EOVERFLOW;
        *out = (uint32_t)v;
        return SSCM_OK;
    }
    case SSCM_IN_U64: {
        uint64_t v = ((const uint64_t *)data)[idx];
        if (SSCM_UNLIKELY(v > 0xFFFFFFFFULL)) return SSCM_EOVERFLOW;
        *out = (uint32_t)v;
        return SSCM_OK;
    }
    case SSCM_IN_F32: {
        float vf = ((const float *)data)[idx];
        if (SSCM_LIKELY(vf >= 0.0f && vf < 4294967296.0f)) {
            uint32_t u = (uint32_t)vf;
            if (SSCM_LIKELY((float)u == vf)) {
                *out = u;
                return SSCM_OK;
            }
            return SSCM_ENONINT;
        }
        if (!isfinite(vf) || (double)vf != floor((double)vf)) return SSCM_ENONINT;
        if (vf < 0.0f) return SSCM_ENEG;
        return SSCM_EOVERFLOW;
    }
    case SSCM_IN_F64: {
        double vd = ((const double *)data)[idx];
        if (SSCM_LIKELY(vd >= 0.0 && vd <= 4294967295.0)) {
            uint32_t u = (uint32_t)vd;
            if (SSCM_LIKELY((double)u == vd)) {
                *out = u;
                return SSCM_OK;
            }
            return SSCM_ENONINT;
        }
        if (!isfinite(vd) || vd != floor(vd)) return SSCM_ENONINT;
        if (vd < 0.0) return SSCM_ENEG;
        return SSCM_EOVERFLOW;
    }
    case SSCM_IN_I16: {
        int16_t v = ((const int16_t *)data)[idx];
        if (SSCM_UNLIKELY(v < 0)) return SSCM_ENEG;
        *out = (uint32_t)v;
        return SSCM_OK;
    }
    case SSCM_IN_U16:
        *out = (uint32_t)((const uint16_t *)data)[idx];
        return SSCM_OK;
    case SSCM_IN_I8: {
        int8_t v = ((const int8_t *)data)[idx];
        if (SSCM_UNLIKELY(v < 0)) return SSCM_ENEG;
        *out = (uint32_t)v;
        return SSCM_OK;
    }
    case SSCM_IN_U8:
    case SSCM_IN_BOOL:
        *out = (uint32_t)((const uint8_t *)data)[idx];
        return SSCM_OK;
    default:
        return SSCM_EINVAL;
    }
}

#ifndef SSCM_HIST_SLOT_MAX_BYTES
#define SSCM_HIST_SLOT_MAX_BYTES ((size_t)32 << 20)
#endif

/* Sort `(key = high 32 bits? no: key in low/high)` -- pack `(uint64_t)col << 32 | val` so standard
   unsigned `uint64_t` comparison sorts strictly by ascending `col`! */
SSCM_UNUSED static void sscm_sort_kv64_insertion(uint64_t *a, uint32_t n) {
    for (uint32_t i = 1u; i < n; i++) {
        uint64_t x = a[i];
        uint32_t j = i;
        while (j > 0u && (a[j - 1u] >> 32) > (x >> 32)) {
            a[j] = a[j - 1u];
            j--;
        }
        a[j] = x;
    }
}

#ifndef SSCM_RADIX_BITS
#define SSCM_RADIX_BITS 8u
#endif

/* Multi-pass LSB radix sort on the upper 32-bit key (`bits 32..63`, 8-bit digits in production) */
SSCM_UNUSED static void sscm_sort_kv64_radix(uint64_t *a, uint64_t *tmp, uint32_t n) {
    if (n <= 1u) return;
    uint64_t *src = a, *dst = tmp;
    const unsigned r_bkts = 1u << SSCM_RADIX_BITS;
    const unsigned r_mask = r_bkts - 1u;
    uint32_t max_k = 0u;
    for (uint32_t i = 0; i < n; i++) {
        uint32_t k = (uint32_t)(a[i] >> 32);
        if (k > max_k) max_k = k;
    }
    int passes = (int)(((unsigned)sscm_bw32(max_k) + SSCM_RADIX_BITS - 1u) / SSCM_RADIX_BITS);
    if (passes < 1) passes = 1;
    for (int p = 0; p < passes; p++) {
        unsigned sh = 32u + SSCM_RADIX_BITS * (unsigned)p;
        uint32_t cnt[1u << SSCM_RADIX_BITS] = {0};
        for (uint32_t i = 0; i < n; i++) cnt[(src[i] >> sh) & r_mask]++;
        uint32_t off = 0u;
        for (int b = 0; b < (int)r_bkts; b++) {
            uint32_t c = cnt[b];
            cnt[b] = off;
            off += c;
        }
        for (uint32_t i = 0; i < n; i++) dst[cnt[(src[i] >> sh) & r_mask]++] = src[i];
        uint64_t *sw = src;
        src = dst;
        dst = sw;
    }
    if (src != a) memcpy(a, src, sizeof(uint64_t) * (size_t)n);
}

static void sscm_sort_kv64(uint64_t *a, uint64_t *tmp, uint32_t n) {
#ifdef __CPROVER__
    __CPROVER_assert(n <= 32u, "cbmc sscm_sort_kv64 n <= 32 (radix proved == insertion in Suite 2)");
    sscm_sort_kv64_insertion(a, n);
    (void)tmp;
    return;
#endif
    if (n <= 32u) {
        sscm_sort_kv64_insertion(a, n);
        return;
    }
    sscm_sort_kv64_radix(a, tmp, n);
}

/* Merge duplicate keys `(col << 32) | val` in-place, checking `<= 0xFFFFFFFFULL` sum overflow. */
static inline int sscm_dedup_kv64(uint64_t *kv, uint32_t n, uint32_t *out_n) {
    if (n == 0u) {
        *out_n = 0u;
        return SSCM_OK;
    }
    uint32_t w = 0u;
    uint32_t cur_col = (uint32_t)(kv[0] >> 32);
    uint64_t cur_sum = kv[0] & 0xFFFFFFFFULL;
    for (uint32_t i = 1u; i < n; i++) {
        uint32_t c = (uint32_t)(kv[i] >> 32);
        uint32_t v = (uint32_t)(kv[i] & 0xFFFFFFFFULL);
        if (c == cur_col) {
            cur_sum += v;
            if (cur_sum > 0xFFFFFFFFULL) return SSCM_EOVERFLOW;
        } else {
            kv[w++] = ((uint64_t)cur_col << 32) | cur_sum;
            cur_col = c;
            cur_sum = v;
        }
    }
    kv[w++] = ((uint64_t)cur_col << 32) | cur_sum;
    *out_n = w;
    return SSCM_OK;
}

/* ---------------------------------------------------------------- Pass-1 CSR chunk scanner */

typedef struct {
    int64_t nrows;
    int32_t n_cols;
    int64_t nnz_cap;
    const void *indptr;
    int indptr_i64;
    const void *indices;
    int indices_i64;
    const void *data;
    int data_kind;
    int64_t block_rows;
    int use_slot_hist;
    int n_slots;
    uint64_t *slot_cnnz;     /* [n_slots * n_cols] when use_slot_hist, else shared atomic target */
    uint64_t *slot_csum;     /* [n_slots * n_cols] when use_slot_hist && want_csum, else NULL/atomic */
    double *slot_csumsq;     /* [n_slots * n_cols] when use_slot_hist && want_csumsq, else NULL */
    uint32_t *slot_max;      /* [n_slots] */
    uint32_t *out_row_nnz;   /* [nrows] */
    uint64_t *out_row_sum;   /* [nrows] */
    uint64_t *shared_cnnz;
    uint64_t *shared_csum;
    double *shared_csumsq;
    sscm_mutex merge_mu;
    int has_merge_mu;
    atomic_i32 err;
} sscm_scan_csr_ctx;

static inline int64_t sscm_csr_ptr(const void *indptr, int is_i64, int64_t r) {
    return is_i64 ? ((const int64_t *)indptr)[r] : (int64_t)((const int32_t *)indptr)[r];
}

static inline int64_t sscm_csr_col(const void *indices, int is_i64, int64_t p) {
    return is_i64 ? ((const int64_t *)indices)[p] : (int64_t)((const int32_t *)indices)[p];
}

static inline void sscm_scan_atomic_add_u64(uint64_t *p, uint64_t v) {
#ifdef SSCM_VERIFY_SEQ
    *p += v;
#elif SSCM_MSVC
    atomic_add64((atomic_i64 *)p, (int64_t)v);
#else
    __atomic_fetch_add(p, v, __ATOMIC_RELAXED);
#endif
}

static inline void sscm_scan_atomic_sub_u64(uint64_t *p, uint64_t v) {
#ifdef SSCM_VERIFY_SEQ
    *p -= v;
#elif SSCM_MSVC
    atomic_add64((atomic_i64 *)p, -(int64_t)v);
#else
    __atomic_fetch_sub(p, v, __ATOMIC_RELAXED);
#endif
}

SSCM_NOINLINE int sscm_scan_csr_row_fallback(
    sscm_scan_csr_ctx *ctx,
    int64_t r, int64_t p0, int64_t p1, int64_t p_stop, int err_rc,
    uint64_t *gnnz, uint64_t *gsum, double *gsumsq, double *loc_gsumsq,
    uint32_t *io_local_max,
    uint64_t **io_kv, uint64_t **io_kv_tmp, size_t *io_kv_cap
) {
    /* Roll back optimistic histogram accumulations in [p0, p_stop) */
#ifdef SSCM_CANARY_BUG_7
    for (int64_t q = p0; q + 1 < p_stop; q++) {
#else
    for (int64_t q = p0; q < p_stop; q++) {
#endif
        uint32_t vq = 0u;
        sscm_read_count_entry(ctx->data, ctx->data_kind, q, &vq);
        if (vq == 0u) continue;
        int32_t cq = (int32_t)sscm_csr_col(ctx->indices, ctx->indices_i64, q);
        if (gnnz) {
            gnnz[cq]--;
            if (gsum) gsum[cq] -= vq;
            if (gsumsq) {
                double dv = (double)vq;
                gsumsq[cq] -= dv * dv;
            }
        } else {
            if (ctx->shared_cnnz) sscm_scan_atomic_sub_u64(&ctx->shared_cnnz[cq], 1ULL);
            if (ctx->shared_csum) sscm_scan_atomic_sub_u64(&ctx->shared_csum[cq], (uint64_t)vq);
            if (loc_gsumsq) {
                double dv = (double)vq;
                loc_gsumsq[cq] -= dv * dv;
            }
        }
    }
    if (err_rc != SSCM_OK) {
        atomic_claim32(&ctx->err, err_rc);
        return -1;
    }

    const int32_t G = ctx->n_cols;
    size_t raw_len = (size_t)(p1 - p0);
    uint64_t *kv = *io_kv;
    uint64_t *kv_tmp = *io_kv_tmp;
    if (raw_len > *io_kv_cap) {
#ifdef __CPROVER__
        size_t nc = raw_len + 8u;
        free(kv);
        free(kv_tmp);
        *io_kv = kv = NULL;
        *io_kv_tmp = kv_tmp = NULL;
        *io_kv_cap = 0u;
        uint64_t *nb1 = (uint64_t *)malloc(sizeof(uint64_t) * nc);
        uint64_t *nb2 = (uint64_t *)malloc(sizeof(uint64_t) * nc);
#else
        size_t nc = raw_len + (raw_len >> 1) + 64u;
        uint64_t *nb1 = (uint64_t *)realloc(kv, sizeof(uint64_t) * nc);
        uint64_t *nb2 = (uint64_t *)realloc(kv_tmp, sizeof(uint64_t) * nc);
#endif
        if (!nb1 || !nb2) {
            if (nb1) kv = nb1;
            if (nb2) kv_tmp = nb2;
            *io_kv = kv;
            *io_kv_tmp = kv_tmp;
            atomic_claim32(&ctx->err, SSCM_ENOMEM);
            return -1;
        }
        *io_kv = kv = nb1;
        *io_kv_tmp = kv_tmp = nb2;
        *io_kv_cap = nc;
    }

    uint32_t m = 0u;
    for (int64_t p = p0; p < p1; p++) {
        int64_t col = sscm_csr_col(ctx->indices, ctx->indices_i64, p);
        if (col < 0 || col >= G) {
            atomic_claim32(&ctx->err, SSCM_EINVAL);
            return -1;
        }
        uint32_t v = 0u;
        int rc = sscm_read_count_entry(ctx->data, ctx->data_kind, p, &v);
        if (rc != SSCM_OK) {
            atomic_claim32(&ctx->err, rc);
            return -1;
        }
        if (v == 0u) continue;
        kv[m++] = ((uint64_t)(uint32_t)col << 32) | (uint64_t)v;
    }
    sscm_sort_kv64(kv, kv_tmp, m);
    uint32_t uniq_m = 0u;
    int rc = sscm_dedup_kv64(kv, m, &uniq_m);
    if (rc != SSCM_OK) {
        atomic_claim32(&ctx->err, rc);
        return -1;
    }
    uint64_t utot = 0ULL;
    uint32_t lmax = *io_local_max;
    for (uint32_t i = 0; i < uniq_m; i++) {
        int32_t c = (int32_t)(kv[i] >> 32);
        uint32_t v = (uint32_t)(kv[i] & 0xFFFFFFFFULL);
        utot += v;
        if (v > lmax) lmax = v;
        if (gnnz) {
            gnnz[c]++;
            if (gsum) gsum[c] += v;
            if (gsumsq) {
                double dv = (double)v;
                gsumsq[c] += dv * dv;
            }
        } else {
            if (ctx->shared_cnnz) sscm_scan_atomic_add_u64(&ctx->shared_cnnz[c], 1ULL);
            if (ctx->shared_csum) sscm_scan_atomic_add_u64(&ctx->shared_csum[c], (uint64_t)v);
            if (loc_gsumsq) {
                double dv = (double)v;
                loc_gsumsq[c] += dv * dv;
            }
        }
    }
    *io_local_max = lmax;
    ctx->out_row_nnz[r] = uniq_m;
    ctx->out_row_sum[r] = utot;
    return 0;
}

SSCM_INLINE int sscm_scan_fast_read(const void *SSCM_RESTRICT dat_p, int kind, int64_t p, uint32_t *out) {
    if (kind == SSCM_IN_U32) {
        *out = ((const uint32_t *)dat_p)[p];
        return SSCM_OK;
    }
    if (kind == SSCM_IN_I32) {
        int32_t vi = ((const int32_t *)dat_p)[p];
        if (SSCM_LIKELY(vi >= 0)) {
            *out = (uint32_t)vi;
            return SSCM_OK;
        }
        *out = 0u;
        return SSCM_ENEG;
    }
    if (kind == SSCM_IN_F32) {
        float vf = ((const float *)dat_p)[p];
        if (SSCM_LIKELY(vf >= 0.0f && vf < 4294967296.0f)) {
            uint32_t vu = (uint32_t)vf;
            if (SSCM_LIKELY((float)vu == vf)) {
                *out = vu;
                return SSCM_OK;
            }
            *out = 0u;
            return SSCM_ENONINT;
        }
        *out = 0u;
        return sscm_read_count_entry(dat_p, SSCM_IN_F32, p, out);
    }
    double vd = ((const double *)dat_p)[p];
    if (SSCM_LIKELY(vd >= 0.0 && vd <= 4294967295.0)) {
        uint32_t vu = (uint32_t)vd;
        if (SSCM_LIKELY((double)vu == vd)) {
            *out = vu;
            return SSCM_OK;
        }
        *out = 0u;
        return SSCM_ENONINT;
    }
    *out = 0u;
    return sscm_read_count_entry(dat_p, SSCM_IN_F64, p, out);
}

SSCM_INLINE void sscm_scan_csr_loop(
    sscm_scan_csr_ctx *ctx, sscm_scratch *sc, int64_t r0, int64_t r1,
    uint64_t *SSCM_RESTRICT gnnz_r, uint64_t *SSCM_RESTRICT gsum_r,
    double *SSCM_RESTRICT gsumsq_r, double *SSCM_RESTRICT loc_gsumsq,
    uint32_t *io_local_max, uint64_t **io_kv, uint64_t **io_kv_tmp, size_t *io_kv_cap,
    const int fast_kind
) {
    const uint64_t uG = (uint64_t)(uint32_t)ctx->n_cols;
    const int64_t nnz_cap = ctx->nnz_cap;
    const int ip_i64 = ctx->indptr_i64;
    const int idx_i64 = ctx->indices_i64;
    const int data_kind = ctx->data_kind;
    const int64_t *ip64 = (const int64_t *)ctx->indptr;
    const int32_t *ip32 = (const int32_t *)ctx->indptr;
    const int32_t *SSCM_RESTRICT idx32 = (const int32_t *)ctx->indices;
    const void *SSCM_RESTRICT dat_p = ctx->data;
    uint32_t *out_rnnz = ctx->out_row_nnz;
    uint64_t *out_rsum = ctx->out_row_sum;
    uint32_t local_max = *io_local_max;

    for (int64_t r = r0; r < r1; r++) {
        int64_t p0 = ip_i64 ? ip64[r] : (int64_t)ip32[r];
        int64_t p1 = ip_i64 ? ip64[r + 1] : (int64_t)ip32[r + 1];
        if (SSCM_UNLIKELY(p0 < 0 || p1 < p0 || p1 > nnz_cap)) {
            atomic_claim32(&ctx->err, SSCM_EINVAL);
            break;
        }
        if (p0 == p1) {
            out_rnnz[r] = 0u;
            out_rsum[r] = 0ULL;
            continue;
        }
        int64_t prev_c = -1;
        uint32_t rnnz = 0u;
        uint64_t rtot = 0ULL;
        uint32_t rmax = 0u;
        int fallback_done = 0;
        for (int64_t p = p0; p < p1; p++) {
            int64_t col = (fast_kind >= 0) ? (int64_t)idx32[p] : sscm_csr_col(ctx->indices, idx_i64, p);
            if (SSCM_UNLIKELY((uint64_t)col >= uG)) {
                sscm_scan_csr_row_fallback(
                    ctx, r, p0, p1, p, SSCM_EINVAL,
                    gnnz_r, gsum_r, gsumsq_r, loc_gsumsq, &local_max, io_kv, io_kv_tmp, io_kv_cap
                );
                goto out;
            }
            uint32_t v = 0u;
            int rc = (fast_kind >= 0) ? sscm_scan_fast_read(dat_p, fast_kind, p, &v)
                                      : sscm_read_count_entry(dat_p, data_kind, p, &v);
            if (SSCM_UNLIKELY(rc != SSCM_OK)) {
                sscm_scan_csr_row_fallback(
                    ctx, r, p0, p1, p, rc,
                    gnnz_r, gsum_r, gsumsq_r, loc_gsumsq, &local_max, io_kv, io_kv_tmp, io_kv_cap
                );
                goto out;
            }
            if (SSCM_UNLIKELY(v == 0u)) continue;
            if (SSCM_UNLIKELY(col <= prev_c)) {
                if (sscm_scan_csr_row_fallback(
                        ctx, r, p0, p1, p, SSCM_OK,
                        gnnz_r, gsum_r, gsumsq_r, loc_gsumsq, &local_max, io_kv, io_kv_tmp, io_kv_cap
                    ) != 0) {
                    goto out;
                }
                fallback_done = 1;
                break;
            }
            prev_c = col;
            rnnz++;
            rtot += v;
            if (v > rmax) rmax = v;
            if (fast_kind >= 0) {
                gnnz_r[col]++;
                gsum_r[col] += v;
                double dv = (double)v;
                gsumsq_r[col] += dv * dv;
            } else if (gnnz_r) {
                gnnz_r[col]++;
                if (gsum_r) gsum_r[col] += v;
                if (gsumsq_r) {
                    double dv = (double)v;
                    gsumsq_r[col] += dv * dv;
                }
            } else {
                if (ctx->shared_cnnz) sscm_scan_atomic_add_u64(&ctx->shared_cnnz[col], 1ULL);
                if (ctx->shared_csum) sscm_scan_atomic_add_u64(&ctx->shared_csum[col], (uint64_t)v);
                if (loc_gsumsq) {
                    double dv = (double)v;
                    loc_gsumsq[col] += dv * dv;
                }
            }
        }
        if (SSCM_LIKELY(!fallback_done)) {
            out_rnnz[r] = rnnz;
            out_rsum[r] = rtot;
            if (rmax > local_max) local_max = rmax;
        }
        if (sscm_job_stop_often(sc)) break;
    }
out:
    *io_local_max = local_max;
}

static void sscm_scan_csr_item(void *vctx, int64_t blk, sscm_scratch *sc) {
    sscm_scan_csr_ctx *ctx = (sscm_scan_csr_ctx *)vctx;
    if (atomic_get32(&ctx->err)) return;
    const int64_t r0 = blk * ctx->block_rows;
    const int64_t r1 = (r0 + ctx->block_rows < ctx->nrows) ? (r0 + ctx->block_rows) : ctx->nrows;
    const int32_t G = ctx->n_cols;
    const int slot = sc->slot;

    uint64_t *gnnz = (ctx->use_slot_hist && slot < ctx->n_slots) ? (ctx->slot_cnnz + (size_t)slot * (size_t)G) : NULL;
    uint64_t *gsum = (ctx->use_slot_hist && ctx->slot_csum && slot < ctx->n_slots) ? (ctx->slot_csum + (size_t)slot * (size_t)G) : NULL;
    double *gsumsq = (ctx->use_slot_hist && ctx->slot_csumsq && slot < ctx->n_slots) ? (ctx->slot_csumsq + (size_t)slot * (size_t)G) : NULL;
    double *loc_gsumsq = (!ctx->use_slot_hist && ctx->shared_csumsq && G > 0) ? (double *)sc->extra : NULL;
    if (loc_gsumsq) memset(loc_gsumsq, 0, sizeof(double) * (size_t)G);
    uint32_t local_max = 0u;
    uint64_t *kv = NULL, *kv_tmp = NULL;
    size_t kv_cap = 0u;

    /* Fast specialized 1-pass optimistic path (4 instantiations) for int32 indices + per-thread slot histograms */
    if (gnnz && gsum && gsumsq && !ctx->indices_i64) {
        switch (ctx->data_kind) {
        case SSCM_IN_U32:
            sscm_scan_csr_loop(ctx, sc, r0, r1, gnnz, gsum, gsumsq, NULL, &local_max, &kv, &kv_tmp, &kv_cap, SSCM_IN_U32);
            goto done;
        case SSCM_IN_I32:
            sscm_scan_csr_loop(ctx, sc, r0, r1, gnnz, gsum, gsumsq, NULL, &local_max, &kv, &kv_tmp, &kv_cap, SSCM_IN_I32);
            goto done;
        case SSCM_IN_F32:
            sscm_scan_csr_loop(ctx, sc, r0, r1, gnnz, gsum, gsumsq, NULL, &local_max, &kv, &kv_tmp, &kv_cap, SSCM_IN_F32);
            goto done;
        case SSCM_IN_F64:
            sscm_scan_csr_loop(ctx, sc, r0, r1, gnnz, gsum, gsumsq, NULL, &local_max, &kv, &kv_tmp, &kv_cap, SSCM_IN_F64);
            goto done;
        default:
            break;
        }
    }
    /* Single generic 1-pass optimistic instantiation for i64 indices, rare dtypes, optional csumsq, or atomic shared hist */
    sscm_scan_csr_loop(ctx, sc, r0, r1, gnnz, gsum, gsumsq, loc_gsumsq, &local_max, &kv, &kv_tmp, &kv_cap, -1);

done:
    if (loc_gsumsq && !atomic_get32(&ctx->err)) {
        mutex_lock(&ctx->merge_mu);
        for (int32_t g = 0; g < G; g++) ctx->shared_csumsq[g] += loc_gsumsq[g];
        mutex_unlock(&ctx->merge_mu);
    }
    if (slot < ctx->n_slots && local_max > ctx->slot_max[slot]) ctx->slot_max[slot] = local_max;
    free(kv);
    free(kv_tmp);
}

SSCM_UNUSED static int sscm_scan_csr_chunk(
    int64_t nrows, int32_t G, int64_t nnz_cap,
    const void *indptr, int indptr_i64,
    const void *indices, int indices_i64,
    const void *data, int data_kind,
    int nthreads,
    uint32_t *out_row_nnz,
    uint64_t *out_row_sum,
    uint64_t *accum_col_nnz,
    uint64_t *accum_col_sum,
    double *accum_col_sumsq,
    uint32_t *accum_max_val
) {
    if (nrows < 0 || G < 0 || nnz_cap < 0) return SSCM_EINVAL;
    if (nrows == 0) return SSCM_OK;
    int nt = nthreads < 1 ? 1 : (nthreads > SSCM_MAXT ? SSCM_MAXT : nthreads);
    int64_t block_rows = 2048;
    if (nrows / block_rows < (int64_t)nt * 2) {
        block_rows = nrows / ((int64_t)nt * 4);
        if (block_rows < 64) block_rows = 64;
    }
    int64_t n_blocks = (nrows + block_rows - 1) / block_rows;
    int n_slots = nt + 2;

    size_t hist_elems = (size_t)n_slots * (size_t)(G > 0 ? G : 1);
    unsigned n_arrs = 1u + (accum_col_sum ? 1u : 0u) + (accum_col_sumsq ? 1u : 0u);
    int use_slot_hist = (G > 0 && hist_elems * sizeof(uint64_t) * n_arrs <= SSCM_HIST_SLOT_MAX_BYTES);

    sscm_scan_csr_ctx ctx = {0};
    ctx.nrows = nrows;
    ctx.n_cols = G;
    ctx.nnz_cap = nnz_cap;
    ctx.indptr = indptr;
    ctx.indptr_i64 = indptr_i64;
    ctx.indices = indices;
    ctx.indices_i64 = indices_i64;
    ctx.data = data;
    ctx.data_kind = data_kind;
    ctx.block_rows = block_rows;
    ctx.use_slot_hist = use_slot_hist;
    ctx.n_slots = n_slots;
    ctx.out_row_nnz = out_row_nnz;
    ctx.out_row_sum = out_row_sum;
    ctx.shared_cnnz = accum_col_nnz;
    ctx.shared_csum = accum_col_sum;
    ctx.shared_csumsq = accum_col_sumsq;
    ctx.slot_max = (uint32_t *)calloc((size_t)n_slots, sizeof(uint32_t));
    if (!ctx.slot_max) return SSCM_ENOMEM;

    if (use_slot_hist) {
        ctx.slot_cnnz = (uint64_t *)calloc(hist_elems, sizeof(uint64_t));
        if (!ctx.slot_cnnz) {
            free(ctx.slot_max);
            return SSCM_ENOMEM;
        }
        if (accum_col_sum) {
            ctx.slot_csum = (uint64_t *)calloc(hist_elems, sizeof(uint64_t));
            if (!ctx.slot_csum) {
                free(ctx.slot_cnnz);
                free(ctx.slot_max);
                return SSCM_ENOMEM;
            }
        }
        if (accum_col_sumsq) {
            ctx.slot_csumsq = (double *)calloc(hist_elems, sizeof(double));
            if (!ctx.slot_csumsq) {
                free(ctx.slot_csum);
                free(ctx.slot_cnnz);
                free(ctx.slot_max);
                return SSCM_ENOMEM;
            }
        }
    } else if (accum_col_sumsq && G > 0) {
        mutex_init(&ctx.merge_mu);
        ctx.has_merge_mu = 1;
    }

    sscm_scratch_spec spec = {0u, (!use_slot_hist && accum_col_sumsq && G > 0) ? (sizeof(double) * (size_t)G) : 0u};
    int rc = sscm_parallel_for(n_blocks, nt, sscm_scan_csr_item, &ctx, &spec);
    int err = atomic_get32(&ctx.err);
    if (rc == 0 && err != 0) rc = err;

    if (rc == 0) {
        for (int s = 0; s < n_slots; s++) {
            if (ctx.slot_max[s] > *accum_max_val) *accum_max_val = ctx.slot_max[s];
            if (use_slot_hist) {
                const uint64_t *gn = ctx.slot_cnnz + (size_t)s * (size_t)G;
                for (int32_t g = 0; g < G; g++) accum_col_nnz[g] += gn[g];
                if (accum_col_sum && ctx.slot_csum) {
                    const uint64_t *gs = ctx.slot_csum + (size_t)s * (size_t)G;
                    for (int32_t g = 0; g < G; g++) accum_col_sum[g] += gs[g];
                }
                if (accum_col_sumsq && ctx.slot_csumsq) {
                    const double *gssq = ctx.slot_csumsq + (size_t)s * (size_t)G;
                    for (int32_t g = 0; g < G; g++) accum_col_sumsq[g] += gssq[g];
                }
            }
        }
    }

    if (ctx.has_merge_mu) mutex_destroy(&ctx.merge_mu);
    free(ctx.slot_csumsq);
    free(ctx.slot_csum);
    free(ctx.slot_cnnz);
    free(ctx.slot_max);
    return rc;
}

/* ---------------------------------------------------------------- Tile position & value encoders */

static inline uint64_t sscm_bitmap64_bits(uint32_t m, uint32_t U) {
    uint64_t cp = (m > 64u && U > SSCM_BM_CP_MIN_U)
                      ? sscm_mul_u64_by_u8((uint64_t)((m - 1u) >> 6), (unsigned)sscm_bw32(U - 1u))
                      : 0ULL;
    return cp + (uint64_t)U;
}

static inline void sscm_put_bitmap64(sscm_bw_t *w, const uint32_t *ids, uint32_t m, uint32_t U) {
    if (m > 64u && U > SSCM_BM_CP_MIN_U) {
        uint32_t ncp = (m - 1u) >> 6;
        unsigned pcw = (unsigned)sscm_bw32(U - 1u);
        for (uint32_t c = 0; c < ncp; c++) sscm_put_bits(w, (uint64_t)ids[64u * (c + 1u)], pcw);
    }
    uint32_t idx = 0u;
    for (uint32_t o = 0; o < U; o += 64u) {
        unsigned nb = (U - o < 64u) ? (U - o) : 64u;
        uint64_t word = 0ULL;
        while (idx < m && ids[idx] < o + nb) {
            word |= 1ULL << (ids[idx] - o);
            idx++;
        }
        sscm_put_bits(w, word, nb);
    }
}

static inline uint64_t sscm_absef64_bits(uint32_t m, uint32_t U) {
    if (m >= U) return 0ULL;
    uint64_t cp = (m > 64u)
                      ? sscm_mul_u64_by_u8((uint64_t)((m - 1u) >> 6), (unsigned)sscm_bw32(U - 1u))
                      : 0ULL;
    return cp + sscm_sef_bits(U - m, U);
}

static inline void sscm_put_absef64(sscm_bw_t *w, const uint32_t *ids, uint32_t m, uint32_t U, uint32_t *abs_buf) {
    if (m >= U) return;
    if (m > 64u) {
        uint32_t ncp = (m - 1u) >> 6;
        unsigned pcw = (unsigned)sscm_bw32(U - 1u);
        for (uint32_t c = 0; c < ncp; c++) sscm_put_bits(w, (uint64_t)ids[64u * (c + 1u)], pcw);
    }
    uint32_t z = 0u, cur = 0u;
    for (uint32_t i = 0; i < m; i++) {
        uint32_t p = ids[i];
        while (cur < p) abs_buf[z++] = cur++;
        cur = p + 1u;
    }
    while (cur < U) abs_buf[z++] = cur++;
#if defined(__CPROVER__) && !defined(SSCM_CBMC_COVER_PASS)
    __CPROVER_assert(z == U - m, "sscm_put_absef64: complement cardinality equals U - m");
#endif
    (void)z;
    sscm_put_sef64(w, abs_buf, U - m, U);
}

/* Lean Multimodal value block planner & writer (`k in 0..22`, `ovf_mode in {0, 1}`). */
typedef struct {
    uint8_t all_ones;
    uint8_t k;
    uint8_t np_u;
    uint8_t has_ovf;
    uint8_t ovf_mode;
    uint8_t idx_w;
    uint8_t val_w;
    uint8_t vw_code;
    uint32_t q1_cnt;
    uint32_t n_ovf;
    uint32_t vmax_base;
    uint64_t bits;
} sscm_vplan;

static inline void sscm_plan_vblock_consider(
    uint32_t m,
    uint32_t max_v,
    unsigned idx_w,
    uint32_t ncp,
    unsigned k,
    uint64_t hdr_bits,
    unsigned np_u,
    uint32_t vmax_base,
    uint32_t cnt_q0,
    uint32_t in_base,
    uint64_t *io_best_bits,
    sscm_vplan *io_best
) {
    uint32_t n_ovf = m - in_base;
    uint32_t q1_cnt = in_base - cnt_q0; /* entries in base with q >= 1 */

    if (np_u == 2u && q1_cnt == 0u) return; /* `np_u == 0` strictly dominates when `q1_cnt == 0` */

    uint64_t bits = hdr_bits + sscm_mul_u64_by_u8((uint64_t)m, k);
    if (np_u == 1u) {
        bits += (uint64_t)m;
    } else if (np_u == 2u) {
        unsigned qcw = (m > 64u) ? (unsigned)sscm_bw32(q1_cnt) : 0u;
        bits += (uint64_t)idx_w + (uint64_t)m + sscm_mul_u64_by_u8((uint64_t)ncp, qcw) + (uint64_t)q1_cnt;
    }

    unsigned val_w = 0u, vw_code = 0u, ovf_mode = 0u;
    if (n_ovf > 0u) {
        uint32_t max_ext = max_v - vmax_base - 1u;
        unsigned raw_vw = (unsigned)sscm_bw32(max_ext);
        val_w = (raw_vw >= 31u) ? 32u : raw_vw;
        vw_code = (val_w == 32u) ? 31u : val_w;
        uint64_t ovf0 = 1ULL + (uint64_t)idx_w + 5ULL + sscm_mul_u64_by_u8((uint64_t)n_ovf, idx_w + val_w);
        unsigned ovf_cw = (m > 64u) ? (unsigned)sscm_bw32(n_ovf) : 0u;
        uint64_t ovf1 = 1ULL + (uint64_t)idx_w + 5ULL + (uint64_t)m +
                        sscm_mul_u64_by_u8((uint64_t)ncp, ovf_cw) + sscm_mul_u64_by_u8((uint64_t)n_ovf, val_w);
        if (ovf1 <= ovf0) {
            ovf_mode = 1u;
            bits += ovf1;
        } else {
            ovf_mode = 0u;
            bits += ovf0;
        }
    }

    if (bits < *io_best_bits) {
        *io_best_bits = bits;
        io_best->all_ones = 0;
        io_best->k = (uint8_t)k;
        io_best->np_u = (uint8_t)np_u;
        io_best->has_ovf = (uint8_t)(n_ovf > 0u);
        io_best->ovf_mode = (uint8_t)ovf_mode;
        io_best->idx_w = (uint8_t)idx_w;
        io_best->val_w = (uint8_t)val_w;
        io_best->vw_code = (uint8_t)vw_code;
        io_best->q1_cnt = q1_cnt;
        io_best->n_ovf = n_ovf;
        io_best->vmax_base = vmax_base;
        io_best->bits = bits;
    }
}

static inline void sscm_plan_vblock_direct(const uint32_t *vals, uint32_t m, sscm_vplan *out) {
    uint32_t or_m1 = 0u, max_v = 1u;
    for (uint32_t i = 0; i < m; i++) {
        uint32_t v = vals[i];
        or_m1 |= (v - 1u);
        if (v > max_v) max_v = v;
    }
    if (or_m1 == 0u) {
        *out = (sscm_vplan){0};
        out->all_ones = 1;
        out->vmax_base = 1u;
        out->bits = 1ULL;
        return;
    }

    const unsigned idx_w = (m > 1u) ? (unsigned)sscm_bw32(m - 1u) : 0u;
    const uint32_t ncp = (m - 1u) >> 6;
    unsigned k_max = (unsigned)sscm_bw32(max_v - 1u);
    if (k_max > (unsigned)SSCM_MAX_K) k_max = (unsigned)SSCM_MAX_K;

#if defined(__CPROVER__) && defined(SSCM_VERIFY_FAST_VPLAN)
    /* O(1) valid value-block plan (`all_ones=0, k=k_max, np_u=0, has_ovf=0` when `max_v <= (1u << SSCM_MAX_K)`)
     * for Phase-7 in-memory compute proofs (`Suites 9 & 10`), where full multimodal `sscm_plan_vblock` /
     * `sscm_vchunk_gt1` (`np_u in 0..2, ovf_mode in 0..1`) is already proved in Phase-3 `Suites 4, 6, 8`. */
    (void)ncp;
#ifndef SSCM_CBMC_COVER_PASS
    __CPROVER_assert(max_v <= (1u << (unsigned)SSCM_MAX_K), "Phase-7 small-store counts <= 2^SSCM_MAX_K");
#endif
    *out = (sscm_vplan){0};
    out->k = (uint8_t)k_max;
    out->idx_w = (uint8_t)idx_w;
    out->vmax_base = 1u << k_max;
    out->bits = ((k_max <= 6u) ? 7ULL : 11ULL) + sscm_mul_u64_by_u8((uint64_t)m, k_max);
    return;
#endif

    uint64_t best_bits = ~0ULL;
    sscm_vplan best = {0};

    for (unsigned k = 0u; k <= k_max; k++) {
        uint32_t step = 1u << k;
        uint64_t hdr_bits = (k <= 6u) ? 7ULL : 11ULL;
        for (unsigned np_u = 0u; np_u <= 2u; np_u++) {
            uint32_t vmax_base = (uint32_t)((uint64_t)(np_u + 1u) << k);
            uint32_t cnt_q0 = 0u, in_base = 0u;
            for (uint32_t i = 0u; i < m; i++) {
                uint32_t vi = vals[i];
                if (vi <= step) cnt_q0++;
                if (vi <= vmax_base) in_base++;
            }
            sscm_plan_vblock_consider(
                m, max_v, idx_w, ncp, k, hdr_bits, np_u, vmax_base, cnt_q0, in_base, &best_bits, &best
            );
        }
    }
    *out = best;
}

static inline void sscm_plan_vblock_build_hist(
    const uint32_t *vals,
    uint32_t m,
    uint32_t max_v,
    uint32_t pref[193],
    uint32_t top_pref[65]
) {
    uint32_t hist[193];
    memset(hist, 0, sizeof(hist));
    for (uint32_t i = 0; i < m; i++) {
        uint32_t v = vals[i];
        if (v <= 192u) hist[v]++;
    }
    pref[0] = 0u;
    for (int v = 1; v <= 192; v++) pref[v] = pref[v - 1] + hist[v];

    if (max_v > 192u) {
        uint32_t top_bkt[65];
        memset(top_bkt, 0, sizeof(top_bkt));
        for (uint32_t i = 0; i < m; i++) {
            uint32_t u = vals[i] - 1u;
            if (u < 128u) {
                top_bkt[0]++;
            } else {
                int b = 31 - clz32(u);
                unsigned sb = (u >> (b - 1)) & 1u;
                top_bkt[(unsigned)(2 * b) + sb]++;
            }
        }
        top_pref[0] = 0u;
        for (int t = 0; t < 64; t++) top_pref[t + 1] = top_pref[t] + top_bkt[t];
    }
}

static inline void sscm_plan_vblock_lookup_counts(
    uint32_t max_v,
    unsigned k,
    unsigned np_u,
    uint32_t step,
    uint32_t vmax_base,
    const uint32_t pref[193],
    const uint32_t top_pref[65],
    uint32_t *out_cnt_q0,
    uint32_t *out_in_base
) {
    uint32_t cnt_q0, in_base;
    if (max_v <= 192u) {
        cnt_q0 = pref[step <= 192u ? step : 192u];
        in_base = pref[vmax_base <= 192u ? vmax_base : 192u];
    } else if (k <= 6u) {
        cnt_q0 = pref[step];
        in_base = pref[vmax_base];
    } else {
        cnt_q0 = top_pref[2u * k];
        if (np_u == 0u) in_base = top_pref[2u * k];
        else if (np_u == 1u) in_base = top_pref[2u * k + 2u];
        else in_base = top_pref[2u * k + 3u];
    }
    *out_cnt_q0 = cnt_q0;
    *out_in_base = in_base;
}

static inline void sscm_plan_vblock(const uint32_t *vals, uint32_t m, sscm_vplan *out) {
#if defined(__CPROVER__) && !defined(SSCM_VERIFY_HIST_VPLAN)
    sscm_plan_vblock_direct(vals, m, out);
    return;
#endif
    /* Fast register pre-scan: skips histogram zeroing completely when all entries are 1! */
    uint32_t or_m1 = 0u, max_v = 1u;
    for (uint32_t i = 0; i < m; i++) {
        uint32_t v = vals[i];
        or_m1 |= (v - 1u);
        if (v > max_v) max_v = v;
    }
    if (or_m1 == 0u) {
        *out = (sscm_vplan){0};
        out->all_ones = 1;
        out->vmax_base = 1u;
        out->bits = 1ULL;
        return;
    }

    uint32_t pref[193];
    uint32_t top_pref[65];
    sscm_plan_vblock_build_hist(vals, m, max_v, pref, top_pref);

    const unsigned idx_w = (m > 1u) ? (unsigned)sscm_bw32(m - 1u) : 0u;
    const uint32_t ncp = (m - 1u) >> 6;
    unsigned k_max = (unsigned)sscm_bw32(max_v - 1u);
    if (k_max > (unsigned)SSCM_MAX_K) k_max = (unsigned)SSCM_MAX_K;

#if defined(__CPROVER__) && defined(SSCM_VERIFY_FAST_VPLAN)
    /* O(1) valid value-block plan (`all_ones=0, k=k_max, np_u=0, has_ovf=0` when `max_v <= (1u << SSCM_MAX_K)`)
     * for Phase-7 in-memory compute proofs (`Suites 9 & 10`), where full multimodal `sscm_plan_vblock` /
     * `sscm_vchunk_gt1` (`np_u in 0..2, ovf_mode in 0..1`) is already proved in Phase-3 `Suites 4, 6, 8`. */
    (void)ncp;
#ifndef SSCM_CBMC_COVER_PASS
    __CPROVER_assert(max_v <= (1u << (unsigned)SSCM_MAX_K), "Phase-7 small-store counts <= 2^SSCM_MAX_K");
#endif
    *out = (sscm_vplan){0};
    out->k = (uint8_t)k_max;
    out->idx_w = (uint8_t)idx_w;
    out->vmax_base = 1u << k_max;
    out->bits = ((k_max <= 6u) ? 7ULL : 11ULL) + sscm_mul_u64_by_u8((uint64_t)m, k_max);
    return;
#endif

    uint64_t best_bits = ~0ULL;
    sscm_vplan best = {0};

    for (unsigned k = 0u; k <= k_max; k++) {
        uint32_t step = 1u << k;
        uint64_t hdr_bits = (k <= 6u) ? 7ULL : 11ULL;
        for (unsigned np_u = 0u; np_u <= 2u; np_u++) {
            uint32_t vmax_base = (uint32_t)((uint64_t)(np_u + 1u) << k);
            uint32_t cnt_q0 = 0u, in_base = 0u;
            sscm_plan_vblock_lookup_counts(
                max_v, k, np_u, step, vmax_base, pref, top_pref, &cnt_q0, &in_base
            );
            sscm_plan_vblock_consider(
                m, max_v, idx_w, ncp, k, hdr_bits, np_u, vmax_base, cnt_q0, in_base, &best_bits, &best
            );
        }
    }
    *out = best;
}

#if defined(__CPROVER__) && defined(SSCM_VERIFY_DIRECT_PLANES)
static inline void sscm_put_planes_small_m(
    sscm_bw_t *w, const uint32_t *vals, uint32_t m, unsigned k, uint32_t vmax_base
) {
    if (k == 0u || m == 0u) return;
    unsigned k_lo = (k < 11u) ? k : 11u;
    uint64_t pack_lo = 0ULL;
    for (unsigned b = 0u; b < k_lo; b++) {
        uint64_t word = 0ULL;
        for (unsigned j = 0u; j < m; j++) {
            uint32_t v = vals[j];
            if (v <= vmax_base && (((v - 1u) >> b) & 1u)) word |= 1ULL << j;
        }
        pack_lo |= word << (b * m);
    }
    sscm_put_bits(w, pack_lo, k_lo * m);
    if (k > 11u) {
        unsigned k_hi = k - 11u;
        uint64_t pack_hi = 0ULL;
        for (unsigned b = 0u; b < k_hi; b++) {
            unsigned bb = 11u + b;
            uint64_t word = 0ULL;
            for (unsigned j = 0u; j < m; j++) {
                uint32_t v = vals[j];
                if (v <= vmax_base && (((v - 1u) >> bb) & 1u)) word |= 1ULL << j;
            }
            pack_hi |= word << (b * m);
        }
        sscm_put_bits(w, pack_hi, k_hi * m);
    }
}
#endif

static inline void sscm_put_vblock(sscm_bw_t *w, const uint32_t *vals, uint32_t m, const sscm_vplan *P) {
    if (P->all_ones) {
        sscm_put_bits(w, 1ULL, 1u);
        return;
    }
    const unsigned k = P->k;
    const unsigned k_hdr = (k >= 7u) ? 7u : k;
    unsigned vhdr = (k_hdr << 1) | ((unsigned)P->np_u << 4) | ((unsigned)P->has_ovf << 6);
    sscm_put_bits(w, (uint64_t)vhdr, 7u);
    if (k >= 7u) {
        sscm_put_bits(w, (uint64_t)(k - 7u), 4u);
    }

    const uint32_t vmax_base = P->vmax_base;

    /* 1. k transposed remainder bit-planes R[0..k-1] of m bits each */
#if defined(__CPROVER__) && defined(SSCM_VERIFY_DIRECT_PLANES)
    if (m <= 5u) {
        sscm_put_planes_small_m(w, vals, m, k, vmax_base);
    } else
#endif
    for (unsigned b = 0u; b < k; b++) {
        for (uint32_t o = 0; o < m; o += 64u) {
            unsigned nb = (m - o < 64u) ? (m - o) : 64u;
            uint64_t word = 0ULL;
            for (unsigned j = 0; j < nb; j++) {
                uint32_t v = vals[o + j];
                if (v <= vmax_base && (((v - 1u) >> b) & 1u)) word |= 1ULL << j;
            }
            sscm_put_bits(w, word, nb);
        }
    }

    /* 2. Quotient planes */
    if (P->np_u == 1u) {
        for (uint32_t o = 0; o < m; o += 64u) {
            unsigned nb = (m - o < 64u) ? (m - o) : 64u;
            uint64_t word = 0ULL;
            for (unsigned j = 0; j < nb; j++) {
                uint32_t v = vals[o + j];
                if (v <= vmax_base && (((v - 1u) >> k) >= 1u)) word |= 1ULL << j;
            }
            sscm_put_bits(w, word, nb);
        }
    } else if (P->np_u == 2u) {
        if (P->idx_w > 0u) sscm_put_bits(w, (uint64_t)(P->q1_cnt - 1u), P->idx_w);
        /* Emit E1 (`m` bits) */
        for (uint32_t o = 0; o < m; o += 64u) {
            unsigned nb = (m - o < 64u) ? (m - o) : 64u;
            uint64_t word = 0ULL;
            for (unsigned j = 0; j < nb; j++) {
                uint32_t v = vals[o + j];
                if (v <= vmax_base && (((v - 1u) >> k) >= 1u)) word |= 1ULL << j;
            }
            sscm_put_bits(w, word, nb);
        }
        /* Emit Q2 checkpoints (`ncp` * `qcw` bits) if `m > 64` */
        if (m > 64u) {
            uint32_t ncp = (m - 1u) >> 6;
            unsigned qcw = (unsigned)sscm_bw32(P->q1_cnt);
            if (qcw > 0u) {
                uint32_t running = 0u;
                for (uint32_t c = 0; c < ncp; c++) {
                    uint32_t base = 64u * c;
                    for (uint32_t j = 0; j < 64u; j++) {
                        uint32_t v = vals[base + j];
                        if (v <= vmax_base && (((v - 1u) >> k) >= 1u)) running++;
                    }
                    sscm_put_bits(w, (uint64_t)running, qcw);
                }
            }
        }
        /* Emit X2 (`q1_cnt` bits: `1` iff `q == 2` among entries with `q >= 1`) */
        uint64_t x2_word = 0ULL;
        unsigned x2_nb = 0u;
        for (uint32_t i = 0; i < m; i++) {
            uint32_t v = vals[i];
            if (v <= vmax_base) {
                uint32_t q = (v - 1u) >> k;
                if (q >= 1u) {
                    if (q >= 2u) x2_word |= 1ULL << x2_nb;
                    if (++x2_nb == 64u) {
                        sscm_put_bits(w, x2_word, 64u);
                        x2_word = 0ULL;
                        x2_nb = 0u;
                    }
                }
            }
        }
        if (x2_nb > 0u) sscm_put_bits(w, x2_word, x2_nb);
    }

    /* 3. Overflow patch table (`ovf_mode == 0` sparse index pairs vs `ovf_mode == 1` dense mask + checkpoints) */
    if (P->has_ovf) {
        sscm_put_bits(w, (uint64_t)P->ovf_mode, 1u);
        if (P->idx_w > 0u) sscm_put_bits(w, (uint64_t)(P->n_ovf - 1u), P->idx_w);
        sscm_put_bits(w, (uint64_t)P->vw_code, 5u);
        if (P->ovf_mode == 1u) {
            for (uint32_t o = 0; o < m; o += 64u) {
                unsigned nb = (m - o < 64u) ? (m - o) : 64u;
                uint64_t word = 0ULL;
                for (unsigned j = 0; j < nb; j++) {
                    if (vals[o + j] > vmax_base) word |= 1ULL << j;
                }
                sscm_put_bits(w, word, nb);
            }
            if (m > 64u) {
                uint32_t ncp = (m - 1u) >> 6;
                unsigned ovf_cw = (unsigned)sscm_bw32(P->n_ovf);
                if (ovf_cw > 0u) {
                    uint32_t running = 0u;
                    for (uint32_t c = 0; c < ncp; c++) {
                        uint32_t base = 64u * c;
                        for (uint32_t j = 0; j < 64u; j++) {
                            if (vals[base + j] > vmax_base) running++;
                        }
                        sscm_put_bits(w, (uint64_t)running, ovf_cw);
                    }
                }
            }
            if (P->val_w > 0u) {
                for (uint32_t i = 0; i < m; i++) {
                    uint32_t v = vals[i];
                    if (v > vmax_base) {
                        uint32_t ex = v - vmax_base - 1u;
                        sscm_put_bits(w, (uint64_t)ex, P->val_w);
                    }
                }
            }
        } else {
            unsigned iw = P->idx_w, vw = P->val_w;
            unsigned pe = iw + vw;
            if (pe > 0u) {
                if (pe <= 56u) {
                    for (uint32_t i = 0; i < m; i++) {
                        uint32_t v = vals[i];
                        if (v > vmax_base) {
                            uint32_t ex = v - vmax_base - 1u;
                            uint64_t packed = ((uint64_t)i) | ((uint64_t)ex << iw);
                            sscm_put_bits(w, packed, pe);
                        }
                    }
                } else {
                    for (uint32_t i = 0; i < m; i++) {
                        uint32_t v = vals[i];
                        if (v > vmax_base) {
                            uint32_t ex = v - vmax_base - 1u;
                            if (iw) sscm_put_bits(w, (uint64_t)i, iw);
                            if (vw) sscm_put_bits(w, (uint64_t)ex, vw);
                        }
                    }
                }
            }
        }
    }
}

/* ---------------------------------------------------------------- Grid-row chunk encoder */

typedef struct {
    uint8_t tag;           /* SSCM_TAG_{BITMAP64=0, SEF64=1, ABSEF64=2} */
    uint32_t m;
    uint32_t i0;
    uint64_t pos_bits;
    sscm_vplan vp;
    uint64_t Ls;
} sscm_tile_plan;

/* Encode one horizontal grid row whose nonzeros `kv[0..nnz)` are strictly sorted by ascending stored coordinate
   (`col = kv[i] >> 32`, `val = kv[i] & 0xFFFFFFFF >= 1`). Appends byte-aligned chunk to `w`
   and sets `*out_rec_bytes`. */
static int sscm_encode_row_from_sorted_st(
    const sscm_layout *L,
    const uint64_t *kv, uint32_t nnz,
    sscm_bw_t *w,
    uint32_t *ids_buf,   /* [>= nnz] */
    uint32_t *vals_buf,  /* [>= nnz] */
    uint32_t *tmp_u32,   /* [>= nnz] (only used by Absent SEF-64 when 2*m > U -> z = U - m < m <= nnz) */
    sscm_enc_stats *st,
    uint32_t *out_rec_bytes
) {
    if (nnz == 0u) {
        *out_rec_bytes = 0u;
        return SSCM_OK;
    }
    const int S = L->grid_cols;
    if (S <= 0) return SSCM_EINVAL;

    size_t start_bit = w->pos;
    uint64_t tile_mask = 0ULL;
    sscm_tile_plan sp[SSCM_MAX_GRID_COLS] = {{0}};

    /* Unpack kv into local tile IDs and values */
    uint32_t cur = 0u;
    for (int s = 0; s < S && cur < nnz; s++) {
        uint32_t glo = (uint32_t)L->col_cuts[s];
        uint32_t ghi = (uint32_t)L->col_cuts[s + 1];
        uint32_t first_col = (uint32_t)(kv[cur] >> 32);
        if (first_col >= ghi) continue;
        uint32_t i0 = cur;
        while (cur < nnz) {
            uint32_t c = (uint32_t)(kv[cur] >> 32);
            if (c >= ghi) break;
            ids_buf[cur] = c - glo;
            vals_buf[cur] = (uint32_t)(kv[cur] & 0xFFFFFFFFULL);
            cur++;
        }
        uint32_t m = cur - i0;
        uint32_t U = ghi - glo;
        tile_mask |= 1ULL << s;

        sscm_tile_plan *P = &sp[s];
        P->m = m;
        P->i0 = i0;

        /* Pick position container (`Bitmap-64` vs `Guarded Minority-SEF-64`) */
        uint64_t bmb = sscm_bitmap64_bits(m, U);
        if (2ULL * (uint64_t)m <= (uint64_t)U) {
            uint64_t sb = sscm_sef_bits(m, U);
            unsigned sg = L->sef_guard_pct ? (unsigned)L->sef_guard_pct : 100u;
            if (sscm_mul_u64_by_u8(sb, 100u) < sscm_mul_u64_by_u16(bmb, sg)) {
                P->tag = SSCM_TAG_SEF64;
                P->pos_bits = sb;
            } else {
                P->tag = SSCM_TAG_BITMAP64;
                P->pos_bits = bmb;
            }
        } else {
            uint64_t ab = sscm_absef64_bits(m, U);
            unsigned ag = L->absef_guard_pct ? (unsigned)L->absef_guard_pct : 80u;
            if (sscm_mul_u64_by_u8(ab, 100u) <= sscm_mul_u64_by_u16(bmb, ag)) {
                P->tag = SSCM_TAG_ABSEF64;
                P->pos_bits = ab;
            } else {
                P->tag = SSCM_TAG_BITMAP64;
                P->pos_bits = bmb;
            }
        }

        sscm_plan_vblock(vals_buf + i0, m, &P->vp);
        P->Ls = P->pos_bits + P->vp.bits;
        if (L->wl[s] < 32u && P->Ls >= (1ULL << L->wl[s])) return SSCM_EOVERFLOW;
        if (L->wl[s] == 32u && P->Ls > 0xFFFFFFFFULL) return SSCM_EOVERFLOW;
    }
    if (cur != nnz || tile_mask == 0ULL) return SSCM_EINVAL;

    /* 1. Emit `tile_mask` (`S` bits) + packed `n_act`-bit `tag_word` + `(m_s - 1, L_s)` Zone-0 directory */
    sscm_put_bits(w, tile_mask, (unsigned)S);
    if (st) st->tab_mask += (uint64_t)S;

    uint64_t tag_word = 0ULL;
    unsigned n_act = 0u;
    for (int s = 0; s < S; s++) {
        if (!((tile_mask >> s) & 1ULL)) continue;
        if (sp[s].tag != SSCM_TAG_BITMAP64) tag_word |= 1ULL << n_act;
        n_act++;
    }
    sscm_put_bits(w, tag_word, n_act);

    for (int s = 0; s < S; s++) {
        if (!((tile_mask >> s) & 1ULL)) continue;
        const sscm_tile_plan *P = &sp[s];
        if (L->wm[s] > 0u) sscm_put_bits(w, (uint64_t)(P->m - 1u), L->wm[s]);
        sscm_put_bits(w, P->Ls, L->wl[s]);
        if (st) {
            st->tab_m[s] += L->wm[s];
            st->tab_tag[s] += 1ULL;
            st->tab_L[s] += L->wl[s];
            st->grid_col_nnz[s] += P->m;
            st->n_tag[s][P->tag]++;
            st->pos_bits[s] += P->pos_bits;
            st->val_bits[s] += P->vp.bits;
            st->n_vblocks++;
            if (P->vp.all_ones) st->n_all_ones++;
            else if (P->vp.k >= 7u) st->n_k_ext++;
            if (P->vp.has_ovf) {
                if (P->vp.ovf_mode == 1u) st->n_ovf_mode1++;
                else st->n_ovf_mode0++;
            }
            st->n_ovf_entries += P->vp.n_ovf;
        }
    }

    /* 2. Emit Zone 1 payloads */
    for (int s = 0; s < S; s++) {
        if (!((tile_mask >> s) & 1ULL)) continue;
        const sscm_tile_plan *P = &sp[s];
        uint32_t U = (uint32_t)(L->col_cuts[s + 1] - L->col_cuts[s]);
        const uint32_t *s_ids = ids_buf + P->i0;
        const uint32_t *s_vals = vals_buf + P->i0;
        size_t p_before = w->pos;

        if (P->tag == SSCM_TAG_BITMAP64) {
            sscm_put_bitmap64(w, s_ids, P->m, U);
        } else if (P->tag == SSCM_TAG_SEF64) {
            sscm_put_sef64(w, s_ids, P->m, U);
        } else {
            sscm_put_absef64(w, s_ids, P->m, U, tmp_u32);
        }
        sscm_put_vblock(w, s_vals, P->m, &P->vp);
        if (w->err) return SSCM_ENOMEM;
        if ((uint64_t)(w->pos - p_before) != P->Ls) return SSCM_ECORRUPT;
    }

    /* 3. Byte-align record */
    unsigned pad = (unsigned)((8u - (w->pos & 7u)) & 7u);
    if (pad) {
        sscm_put_zeros(w, pad);
        if (st) st->pad_bits += pad;
    }
    if (w->err) return SSCM_ENOMEM;
    size_t nbytes = (w->pos - start_bit) >> 3;
    if (nbytes > 0xFFFFFFFFULL) return SSCM_EOVERFLOW;
    *out_rec_bytes = (uint32_t)nbytes;
    return SSCM_OK;
}

/* ---------------------------------------------------------------- Parallel CSR payload encoder */

typedef struct {
    const sscm_layout *L;
    int64_t nrows;
    int64_t nnz_cap;
    const void *indptr;
    int indptr_i64;
    const void *indices;
    int indices_i64;
    const void *data;
    int data_kind;
    const int64_t *src_rows; /* optional [nrows] row permutation (`NULL` = 0..nrows-1) */
    int64_t block_rows;
    uint8_t **chunk_bufs;
    size_t *chunk_lens;
    sscm_enc_stats *chunk_stats;
    uint32_t *out_row_len;
    uint32_t *out_gr_nnz;
    uint64_t *out_gr_sum;
    atomic_i32 err;
} sscm_enc_csr_ctx;

static void sscm_enc_csr_item(void *vctx, int64_t blk, sscm_scratch *sc) {
    sscm_enc_csr_ctx *ctx = (sscm_enc_csr_ctx *)vctx;
    if (atomic_get32(&ctx->err)) return;
    const sscm_layout *L = ctx->L;
    const int32_t G = L->n_cols;
    const int64_t r0 = blk * ctx->block_rows;
    const int64_t r1 = (r0 + ctx->block_rows < ctx->nrows) ? (r0 + ctx->block_rows) : ctx->nrows;

    sscm_bw_t w = {NULL, 0u, 0u, 0};
    sscm_bw_reserve(&w, ((size_t)SSCM_BW_INIT_CAP > 64u) ? (((size_t)SSCM_BW_INIT_CAP - 32u) * 8u) : 256u);
#ifdef __CPROVER__
    size_t row_cap = 64u;
#else
    size_t row_cap = (size_t)(G > 0 && G < 4096 ? G : 4096);
    if (row_cap < 256u) row_cap = 256u;
#endif
    uint64_t *kv = (uint64_t *)malloc(sizeof(uint64_t) * row_cap);
    uint64_t *kv_tmp = (uint64_t *)malloc(sizeof(uint64_t) * row_cap);
    uint32_t *ids_buf = (uint32_t *)malloc(sizeof(uint32_t) * row_cap);
    uint32_t *vals_buf = (uint32_t *)malloc(sizeof(uint32_t) * row_cap);
    uint32_t *tmp_u32 = (uint32_t *)malloc(sizeof(uint32_t) * row_cap);
    if (w.err || !tmp_u32 || !kv || !kv_tmp || !ids_buf || !vals_buf) {
        atomic_claim32(&ctx->err, SSCM_ENOMEM);
        goto cleanup;
    }

    sscm_enc_stats *st = ctx->chunk_stats ? &ctx->chunk_stats[blk] : NULL;

    for (int64_t ro = r0; ro < r1; ro++) {
        int64_t sr = ctx->src_rows ? ctx->src_rows[ro] : ro;
        int64_t p0 = sscm_csr_ptr(ctx->indptr, ctx->indptr_i64, sr);
        int64_t p1 = sscm_csr_ptr(ctx->indptr, ctx->indptr_i64, sr + 1);
        if (p0 < 0 || p1 < p0 || p1 > ctx->nnz_cap) {
            atomic_claim32(&ctx->err, SSCM_EINVAL);
            goto cleanup;
        }
        size_t raw_len = (size_t)(p1 - p0);
        if (raw_len == 0u) {
            ctx->out_row_len[ro] = 0u;
            ctx->out_gr_nnz[ro] = 0u;
            ctx->out_gr_sum[ro] = 0ULL;
            continue;
        }
#ifdef __CPROVER__
        __CPROVER_assert(raw_len <= row_cap, "cbmc sscm_enc_csr_item initial row_cap sufficient");
#else
        if (raw_len > row_cap) {
            size_t nc = raw_len + (raw_len >> 1) + 64u;
            uint64_t *nkv = (uint64_t *)realloc(kv, sizeof(uint64_t) * nc);
            uint64_t *nkvt = (uint64_t *)realloc(kv_tmp, sizeof(uint64_t) * nc);
            uint32_t *nids = (uint32_t *)realloc(ids_buf, sizeof(uint32_t) * nc);
            uint32_t *nvals = (uint32_t *)realloc(vals_buf, sizeof(uint32_t) * nc);
            uint32_t *ntmp = (uint32_t *)realloc(tmp_u32, sizeof(uint32_t) * nc);
            if (!nkv || !nkvt || !nids || !nvals || !ntmp) {
                if (nkv) kv = nkv;
                if (nkvt) kv_tmp = nkvt;
                if (nids) ids_buf = nids;
                if (nvals) vals_buf = nvals;
                if (ntmp) tmp_u32 = ntmp;
                atomic_claim32(&ctx->err, SSCM_ENOMEM);
                goto cleanup;
            }
            kv = nkv;
            kv_tmp = nkvt;
            ids_buf = nids;
            vals_buf = nvals;
            tmp_u32 = ntmp;
            row_cap = nc;
        }
#endif

        uint32_t m = 0u;
        int sorted_st = 1;
        int32_t prev_st = -1;
        for (int64_t p = p0; p < p1; p++) {
            int64_t src_col = sscm_csr_col(ctx->indices, ctx->indices_i64, p);
            if (src_col < 0 || src_col >= G) {
                atomic_claim32(&ctx->err, SSCM_EINVAL);
                goto cleanup;
            }
            uint32_t v = 0u;
            int rc = sscm_read_count_entry(ctx->data, ctx->data_kind, p, &v);
            if (rc != SSCM_OK) {
                atomic_claim32(&ctx->err, rc);
                goto cleanup;
            }
            if (v == 0u) continue;
            int32_t st_col = L->stored_of_src[src_col];
            if (st_col <= prev_st) sorted_st = 0;
            prev_st = st_col;
            kv[m++] = ((uint64_t)(uint32_t)st_col << 32) | (uint64_t)v;
        }
        if (m == 0u) {
            ctx->out_row_len[ro] = 0u;
            ctx->out_gr_nnz[ro] = 0u;
            ctx->out_gr_sum[ro] = 0ULL;
            continue;
        }
        if (!sorted_st) {
            sscm_sort_kv64(kv, kv_tmp, m);
            int rc = sscm_dedup_kv64(kv, m, &m);
            if (rc != SSCM_OK) {
                atomic_claim32(&ctx->err, rc);
                goto cleanup;
            }
        }
        uint64_t rtot = 0ULL;
        for (uint32_t i = 0; i < m; i++) rtot += (kv[i] & 0xFFFFFFFFULL);

        uint32_t rec_bytes = 0u;
        int rc = sscm_encode_row_from_sorted_st(L, kv, m, &w, ids_buf, vals_buf, tmp_u32, st, &rec_bytes);
        if (rc != SSCM_OK) {
            atomic_claim32(&ctx->err, rc);
            goto cleanup;
        }
        ctx->out_row_len[ro] = rec_bytes;
        ctx->out_gr_nnz[ro] = m;
        ctx->out_gr_sum[ro] = rtot;
        if (sscm_job_stop_often(sc)) goto cleanup;
    }

    ctx->chunk_bufs[blk] = w.buf;
    ctx->chunk_lens[blk] = w.pos >> 3;
    w.buf = NULL;

cleanup:
    free(w.buf);
    free(tmp_u32);
    free(kv);
    free(kv_tmp);
    free(ids_buf);
    free(vals_buf);
}

static void sscm_merge_enc_stats(sscm_enc_stats *dst, const sscm_enc_stats *src) {
    dst->tab_mask += src->tab_mask;
    for (int s = 0; s < SSCM_MAX_GRID_COLS; s++) {
        dst->tab_m[s] += src->tab_m[s];
        dst->tab_tag[s] += src->tab_tag[s];
        dst->tab_L[s] += src->tab_L[s];
        dst->pos_bits[s] += src->pos_bits[s];
        dst->val_bits[s] += src->val_bits[s];
        dst->grid_col_nnz[s] += src->grid_col_nnz[s];
        for (int t = 0; t < 3; t++) dst->n_tag[s][t] += src->n_tag[s][t];
    }
    dst->pad_bits += src->pad_bits;
    dst->n_vblocks += src->n_vblocks;
    dst->n_all_ones += src->n_all_ones;
    dst->n_k_ext += src->n_k_ext;
    dst->n_ovf_mode0 += src->n_ovf_mode0;
    dst->n_ovf_mode1 += src->n_ovf_mode1;
    dst->n_ovf_entries += src->n_ovf_entries;
}

typedef struct {
    const sscm_layout *L;
    sscm_layout Lp;
    int64_t nrows;
    int64_t grid_rows;
    int64_t nnz_cap;
    const void *indptr;
    int indptr_i64;
    const void *indices;
    int indices_i64;
    const void *data;
    int data_kind;
    const int64_t *src_rows;
    int64_t block_phys;
    uint8_t **chunk_bufs;
    size_t *chunk_lens;
    sscm_enc_stats *chunk_stats;
    uint32_t *out_row_len;
    uint32_t *out_gr_nnz;
    uint64_t *out_gr_sum;
    atomic_i32 err;
} sscm_enc_csr_gr_ctx;

static void sscm_enc_csr_gr_item(void *vctx, int64_t blk, sscm_scratch *sc) {
    sscm_enc_csr_gr_ctx *ctx = (sscm_enc_csr_gr_ctx *)vctx;
    if (atomic_get32(&ctx->err)) return;
    const sscm_layout *L = ctx->L;
    const sscm_layout *Lp = &ctx->Lp;
    const unsigned th_shift = L->tile_height_shift;
    const int64_t B = (int64_t)1 << th_shift;
    const int32_t G = L->n_cols;
    const int64_t ps0 = blk * ctx->block_phys;
    const int64_t ps1 = (ps0 + ctx->block_phys < ctx->grid_rows) ? (ps0 + ctx->block_phys) : ctx->grid_rows;

    sscm_bw_t w = {NULL, 0u, 0u, 0};
    sscm_bw_reserve(&w, ((size_t)SSCM_BW_INIT_CAP > 64u) ? (((size_t)SSCM_BW_INIT_CAP - 32u) * 8u) : 256u);
#ifdef __CPROVER__
    size_t row_cap = 64u;
#else
    size_t row_cap = 4096u;
#endif
    uint64_t *kv = (uint64_t *)malloc(sizeof(uint64_t) * row_cap);
    uint64_t *kv_tmp = (uint64_t *)malloc(sizeof(uint64_t) * row_cap);
    uint32_t *ids_buf = (uint32_t *)malloc(sizeof(uint32_t) * row_cap);
    uint32_t *vals_buf = (uint32_t *)malloc(sizeof(uint32_t) * row_cap);
    uint32_t *tmp_u32 = (uint32_t *)malloc(sizeof(uint32_t) * row_cap);
    if (w.err || !tmp_u32 || !kv || !kv_tmp || !ids_buf || !vals_buf) {
        atomic_claim32(&ctx->err, SSCM_ENOMEM);
        goto cleanup;
    }

    sscm_enc_stats *st = ctx->chunk_stats ? &ctx->chunk_stats[blk] : NULL;

    for (int64_t ps = ps0; ps < ps1; ps++) {
        int64_t ro_base = ps << th_shift;
        int64_t b_cnt = (ctx->nrows - ro_base < B) ? (ctx->nrows - ro_base) : B;

        size_t raw_tot = 0u;
        for (int64_t lr = 0; lr < b_cnt; lr++) {
            int64_t ro = ro_base + lr;
            int64_t sr = ctx->src_rows ? ctx->src_rows[ro] : ro;
            int64_t p0 = sscm_csr_ptr(ctx->indptr, ctx->indptr_i64, sr);
            int64_t p1 = sscm_csr_ptr(ctx->indptr, ctx->indptr_i64, sr + 1);
            if (p0 < 0 || p1 < p0 || p1 > ctx->nnz_cap) {
                atomic_claim32(&ctx->err, SSCM_EINVAL);
                goto cleanup;
            }
            raw_tot += (size_t)(p1 - p0);
        }
        if (raw_tot == 0u) {
            ctx->out_row_len[ps] = 0u;
            ctx->out_gr_nnz[ps] = 0u;
            ctx->out_gr_sum[ps] = 0ULL;
            continue;
        }
#ifdef __CPROVER__
        __CPROVER_assert(raw_tot <= row_cap, "cbmc sscm_enc_csr_gr_item initial row_cap sufficient");
#else
        if (raw_tot > row_cap) {
            size_t nc = raw_tot + (raw_tot >> 1) + 64u;
            uint64_t *nkv = (uint64_t *)realloc(kv, sizeof(uint64_t) * nc);
            uint64_t *nkvt = (uint64_t *)realloc(kv_tmp, sizeof(uint64_t) * nc);
            uint32_t *nids = (uint32_t *)realloc(ids_buf, sizeof(uint32_t) * nc);
            uint32_t *nvals = (uint32_t *)realloc(vals_buf, sizeof(uint32_t) * nc);
            uint32_t *ntmp = (uint32_t *)realloc(tmp_u32, sizeof(uint32_t) * nc);
            if (!nkv || !nkvt || !nids || !nvals || !ntmp) {
                if (nkv) kv = nkv;
                if (nkvt) kv_tmp = nkvt;
                if (nids) ids_buf = nids;
                if (nvals) vals_buf = nvals;
                if (ntmp) tmp_u32 = ntmp;
                atomic_claim32(&ctx->err, SSCM_ENOMEM);
                goto cleanup;
            }
            kv = nkv;
            kv_tmp = nkvt;
            ids_buf = nids;
            vals_buf = nvals;
            tmp_u32 = ntmp;
            row_cap = nc;
        }
#endif

        uint32_t m = 0u;
        for (int64_t lr = 0; lr < b_cnt; lr++) {
            int64_t ro = ro_base + lr;
            int64_t sr = ctx->src_rows ? ctx->src_rows[ro] : ro;
            int64_t p0 = sscm_csr_ptr(ctx->indptr, ctx->indptr_i64, sr);
            int64_t p1 = sscm_csr_ptr(ctx->indptr, ctx->indptr_i64, sr + 1);
            for (int64_t p = p0; p < p1; p++) {
                int64_t src_col = sscm_csr_col(ctx->indices, ctx->indices_i64, p);
                if (src_col < 0 || src_col >= G) {
                    atomic_claim32(&ctx->err, SSCM_EINVAL);
                    goto cleanup;
                }
                uint32_t v = 0u;
                int rc = sscm_read_count_entry(ctx->data, ctx->data_kind, p, &v);
                if (rc != SSCM_OK) {
                    atomic_claim32(&ctx->err, rc);
                    goto cleanup;
                }
                if (v == 0u) continue;
                uint32_t st_col = (uint32_t)L->stored_of_src[src_col];
                uint32_t pcol = (st_col << th_shift) | (uint32_t)lr;
                kv[m++] = ((uint64_t)pcol << 32) | (uint64_t)v;
            }
        }
        if (m == 0u) {
            ctx->out_row_len[ps] = 0u;
            ctx->out_gr_nnz[ps] = 0u;
            ctx->out_gr_sum[ps] = 0ULL;
            continue;
        }
        sscm_sort_kv64(kv, kv_tmp, m);
        {
            int rc = sscm_dedup_kv64(kv, m, &m);
            if (rc != SSCM_OK) {
                atomic_claim32(&ctx->err, rc);
                goto cleanup;
            }
        }
        uint64_t rtot = 0ULL;
        for (uint32_t i = 0; i < m; i++) rtot += (kv[i] & 0xFFFFFFFFULL);

        uint32_t rec_bytes = 0u;
        int rc = sscm_encode_row_from_sorted_st(Lp, kv, m, &w, ids_buf, vals_buf, tmp_u32, st, &rec_bytes);
        if (rc != SSCM_OK) {
            atomic_claim32(&ctx->err, rc);
            goto cleanup;
        }
        ctx->out_row_len[ps] = rec_bytes;
        ctx->out_gr_nnz[ps] = m;
        ctx->out_gr_sum[ps] = rtot;
        if (sscm_job_stop_often(sc)) goto cleanup;
    }

    ctx->chunk_bufs[blk] = w.buf;
    ctx->chunk_lens[blk] = w.pos >> 3;
    w.buf = NULL;

cleanup:
    free(w.buf);
    free(tmp_u32);
    free(kv);
    free(kv_tmp);
    free(ids_buf);
    free(vals_buf);
}

static int sscm_encode_csr_payload_tr(
    const sscm_layout *L,
    int64_t nrows, int64_t nnz_cap,
    const void *indptr, int indptr_i64,
    const void *indices, int indices_i64,
    const void *data, int data_kind,
    const int64_t *src_rows,
    int nthreads,
    uint8_t **out_payload, size_t *out_payload_len,
    uint32_t *out_row_len,
    uint32_t *out_gr_nnz,
    uint64_t *out_gr_sum,
    sscm_enc_stats *out_stats
) {
    *out_payload = NULL;
    *out_payload_len = 0u;
    if (nrows < 0 || nnz_cap < 0) return SSCM_EINVAL;
    const unsigned th_shift = L->tile_height_shift;
    const int64_t grid_rows = sscm_calc_grid_rows(nrows, th_shift);
    if (nrows == 0 || L->grid_cols == 0) {
        if (grid_rows > 0) {
            memset(out_row_len, 0, sizeof(uint32_t) * (size_t)grid_rows);
            memset(out_gr_nnz, 0, sizeof(uint32_t) * (size_t)grid_rows);
            memset(out_gr_sum, 0, sizeof(uint64_t) * (size_t)grid_rows);
        }
        return SSCM_OK;
    }

    int nt = nthreads < 1 ? 1 : (nthreads > SSCM_MAXT ? SSCM_MAXT : nthreads);
    int64_t block_phys = 512;
    if (grid_rows / block_phys < (int64_t)nt * 2) {
        block_phys = grid_rows / ((int64_t)nt * 4);
        if (block_phys < 16) block_phys = 16;
    }
    int64_t n_blocks = (grid_rows + block_phys - 1) / block_phys;

    sscm_enc_csr_gr_ctx ctx = {0};
    ctx.L = L;
    ctx.Lp = *L;
    ctx.Lp.tile_height_shift = 0u;
    for (int i = 0; i <= L->grid_cols; i++) ctx.Lp.col_cuts[i] = L->col_cuts[i] << th_shift;
    ctx.nrows = nrows;
    ctx.grid_rows = grid_rows;
    ctx.nnz_cap = nnz_cap;
    ctx.indptr = indptr;
    ctx.indptr_i64 = indptr_i64;
    ctx.indices = indices;
    ctx.indices_i64 = indices_i64;
    ctx.data = data;
    ctx.data_kind = data_kind;
    ctx.src_rows = src_rows;
    ctx.block_phys = block_phys;
    ctx.out_row_len = out_row_len;
    ctx.out_gr_nnz = out_gr_nnz;
    ctx.out_gr_sum = out_gr_sum;
    ctx.chunk_bufs = (uint8_t **)calloc((size_t)n_blocks, sizeof(uint8_t *));
    ctx.chunk_lens = (size_t *)calloc((size_t)n_blocks, sizeof(size_t));
    if (out_stats) ctx.chunk_stats = (sscm_enc_stats *)calloc((size_t)n_blocks, sizeof(sscm_enc_stats));
    if (!ctx.chunk_bufs || !ctx.chunk_lens || (out_stats && !ctx.chunk_stats)) {
        free(ctx.chunk_bufs);
        free(ctx.chunk_lens);
        free(ctx.chunk_stats);
        return SSCM_ENOMEM;
    }

    int rc = sscm_parallel_for(n_blocks, nt, sscm_enc_csr_gr_item, &ctx, NULL);
    int err = atomic_get32(&ctx.err);
    if (rc == 0 && err != 0) rc = err;

    if (rc == 0) {
        size_t total = 0u;
        for (int64_t b = 0; b < n_blocks; b++) {
            if (ctx.chunk_lens[b] > (~(size_t)0) - total) {
                rc = SSCM_ENOMEM;
                break;
            }
            total += ctx.chunk_lens[b];
            if (out_stats) sscm_merge_enc_stats(out_stats, &ctx.chunk_stats[b]);
        }
        if (rc == 0 && total > 0u) {
            uint8_t *cat = (uint8_t *)malloc(total);
            if (!cat) {
                rc = SSCM_ENOMEM;
            } else {
                size_t off = 0u;
                for (int64_t b = 0; b < n_blocks; b++) {
                    if (ctx.chunk_lens[b] > 0u) {
                        memcpy(cat + off, ctx.chunk_bufs[b], ctx.chunk_lens[b]);
                        off += ctx.chunk_lens[b];
                    }
                    free(ctx.chunk_bufs[b]);
                    ctx.chunk_bufs[b] = NULL;
                }
                *out_payload = cat;
                *out_payload_len = total;
            }
        }
    }

    for (int64_t b = 0; b < n_blocks; b++) free(ctx.chunk_bufs[b]);
    free(ctx.chunk_bufs);
    free(ctx.chunk_lens);
    free(ctx.chunk_stats);
    return rc;
}

SSCM_UNUSED static int sscm_encode_csr_payload(
    const sscm_layout *L,
    int64_t nrows, int64_t nnz_cap,
    const void *indptr, int indptr_i64,
    const void *indices, int indices_i64,
    const void *data, int data_kind,
    const int64_t *src_rows,
    int nthreads,
    uint8_t **out_payload, size_t *out_payload_len,
    uint32_t *out_row_len,
    uint32_t *out_gr_nnz,
    uint64_t *out_gr_sum,
    sscm_enc_stats *out_stats
) {
    if (L->tile_height_shift > 0u) {
        return sscm_encode_csr_payload_tr(
            L, nrows, nnz_cap, indptr, indptr_i64, indices, indices_i64, data, data_kind,
            src_rows, nthreads, out_payload, out_payload_len, out_row_len, out_gr_nnz, out_gr_sum, out_stats
        );
    }
    *out_payload = NULL;
    *out_payload_len = 0u;
    if (nrows < 0 || nnz_cap < 0) return SSCM_EINVAL;
    if (nrows == 0 || L->grid_cols == 0) {
        if (nrows > 0) {
            memset(out_row_len, 0, sizeof(uint32_t) * (size_t)nrows);
            memset(out_gr_nnz, 0, sizeof(uint32_t) * (size_t)nrows);
            memset(out_gr_sum, 0, sizeof(uint64_t) * (size_t)nrows);
        }
        return SSCM_OK;
    }

    int nt = nthreads < 1 ? 1 : (nthreads > SSCM_MAXT ? SSCM_MAXT : nthreads);
    int64_t block_rows = 1024;
    if (nrows / block_rows < (int64_t)nt * 2) {
        block_rows = nrows / ((int64_t)nt * 4);
        if (block_rows < 32) block_rows = 32;
    }
    int64_t n_blocks = (nrows + block_rows - 1) / block_rows;

    sscm_enc_csr_ctx ctx = {0};
    ctx.L = L;
    ctx.nrows = nrows;
    ctx.nnz_cap = nnz_cap;
    ctx.indptr = indptr;
    ctx.indptr_i64 = indptr_i64;
    ctx.indices = indices;
    ctx.indices_i64 = indices_i64;
    ctx.data = data;
    ctx.data_kind = data_kind;
    ctx.src_rows = src_rows;
    ctx.block_rows = block_rows;
    ctx.out_row_len = out_row_len;
    ctx.out_gr_nnz = out_gr_nnz;
    ctx.out_gr_sum = out_gr_sum;
    ctx.chunk_bufs = (uint8_t **)calloc((size_t)n_blocks, sizeof(uint8_t *));
    ctx.chunk_lens = (size_t *)calloc((size_t)n_blocks, sizeof(size_t));
    if (out_stats) ctx.chunk_stats = (sscm_enc_stats *)calloc((size_t)n_blocks, sizeof(sscm_enc_stats));
    if (!ctx.chunk_bufs || !ctx.chunk_lens || (out_stats && !ctx.chunk_stats)) {
        free(ctx.chunk_bufs);
        free(ctx.chunk_lens);
        free(ctx.chunk_stats);
        return SSCM_ENOMEM;
    }

    int rc = sscm_parallel_for(n_blocks, nt, sscm_enc_csr_item, &ctx, NULL);
    int err = atomic_get32(&ctx.err);
    if (rc == 0 && err != 0) rc = err;

    if (rc == 0) {
        size_t total = 0u;
        for (int64_t b = 0; b < n_blocks; b++) {
            if (ctx.chunk_lens[b] > (~(size_t)0) - total) {
                rc = SSCM_ENOMEM;
                break;
            }
            total += ctx.chunk_lens[b];
            if (out_stats) sscm_merge_enc_stats(out_stats, &ctx.chunk_stats[b]);
        }
        if (rc == 0 && total > 0u) {
            uint8_t *cat = (uint8_t *)malloc(total);
            if (!cat) {
                rc = SSCM_ENOMEM;
            } else {
                size_t off = 0u;
                for (int64_t b = 0; b < n_blocks; b++) {
                    if (ctx.chunk_lens[b] > 0u) {
                        memcpy(cat + off, ctx.chunk_bufs[b], ctx.chunk_lens[b]);
                        off += ctx.chunk_lens[b];
                    }
                    free(ctx.chunk_bufs[b]);
                    ctx.chunk_bufs[b] = NULL;
                }
                *out_payload = cat;
                *out_payload_len = total;
            }
        }
    }

    for (int64_t b = 0; b < n_blocks; b++) free(ctx.chunk_bufs[b]);
    free(ctx.chunk_bufs);
    free(ctx.chunk_lens);
    free(ctx.chunk_stats);
    return rc;
}

/* ---------------------------------------------------------------- Stream Framing (`SSCMDAT\x01` & `SSCMAUX\x01`) */

static void sscm_write_stream_header_prehashed(
    uint8_t *hdr, const uint8_t magic[8], uint8_t S, uint8_t flags,
    uint64_t n_rows, uint64_t n_cols, uint64_t total_nnz,
    uint64_t payload_bytes, uint64_t payload_xxh
) {
    memset(hdr, 0, SSCM_HEADER_BYTES);
    memcpy(hdr, magic, 8u);
    uint16_t vmin = SSCM_VERSION_MINOR;
    hdr[8] = (uint8_t)(SSCM_VERSION_MAJOR & 0xFFu);
    hdr[9] = (uint8_t)((SSCM_VERSION_MAJOR >> 8) & 0xFFu);
    hdr[10] = (uint8_t)(vmin & 0xFFu);
    hdr[11] = (uint8_t)((vmin >> 8) & 0xFFu);
    hdr[12] = 1u; /* little-endian */
    hdr[13] = S;
    hdr[14] = 0u; /* reserved0 */
    hdr[15] = flags;
    store_u64_le(hdr + 16, n_rows);
    store_u64_le(hdr + 24, n_cols);
    store_u64_le(hdr + 32, total_nnz);
    store_u64_le(hdr + 40, payload_bytes);
    store_u64_le(hdr + 48, payload_xxh);
    uint64_t h_xxh = sscm_xxh64(hdr, 56u, 0ULL);
    store_u64_le(hdr + 56, h_xxh);
}

static void sscm_write_stream_header(
    uint8_t *hdr, const uint8_t magic[8], uint8_t S, uint8_t flags,
    uint64_t n_rows, uint64_t n_cols, uint64_t total_nnz,
    const uint8_t *payload, uint64_t payload_bytes
) {
#if defined(__CPROVER__) && defined(SSCM_SKIP_BUILD_XXH)
    (void)payload;
    uint64_t p_xxh = 0ULL;
#else
    uint64_t p_xxh = sscm_xxh64(payload, (size_t)payload_bytes, 0ULL);
#endif
    sscm_write_stream_header_prehashed(hdr, magic, S, flags, n_rows, n_cols, total_nnz, payload_bytes, p_xxh);
}

/* Allocate a framed `SSCMDAT\x01` buffer (`64 + sum(chunk_lens) + SSCM_PAD` bytes, with `SSCM_PAD` zeroed)
   from `n_chunks` payload buffers. Note: `*out_framed_len` reports `64 + payload_bytes` (the logical stream
   byte length for disk I/O), while the buffer itself has `+ SSCM_PAD` trailing zero bytes allocated! */
SSCM_UNUSED static int sscm_frame_data_chunks(
    const sscm_layout *L, uint64_t n_rows, uint64_t total_nnz,
    const uint8_t *const *chunks, const size_t *chunk_lens, size_t n_chunks,
    uint8_t **out_buf, size_t *out_framed_len
) {
    *out_buf = NULL;
    *out_framed_len = 0u;
    size_t payload_bytes = 0u;
    for (size_t i = 0; i < n_chunks; i++) {
        if (chunk_lens[i] > (~(size_t)0) - payload_bytes - SSCM_HEADER_BYTES - SSCM_PAD) return SSCM_ENOMEM;
        payload_bytes += chunk_lens[i];
    }
    size_t alloc_bytes = SSCM_HEADER_BYTES + payload_bytes + SSCM_PAD;
    uint8_t *buf = (uint8_t *)malloc(alloc_bytes);
    if (!buf) return SSCM_ENOMEM;

    size_t off = SSCM_HEADER_BYTES;
    for (size_t i = 0; i < n_chunks; i++) {
        if (chunk_lens[i] > 0u) {
            memcpy(buf + off, chunks[i], chunk_lens[i]);
            off += chunk_lens[i];
        }
    }
    memset(buf + off, 0, SSCM_PAD);

    uint8_t flags = (L->tile_height_shift > 0u && n_rows > 0ULL && total_nnz > 0ULL) ? SSCM_FLAG_MULTIROW_TILES : 0u;
    sscm_write_stream_header(buf, SSCM_MAGIC_DATA, (uint8_t)L->grid_cols, flags,
                             n_rows, (uint64_t)L->n_cols, total_nnz, buf + SSCM_HEADER_BYTES, (uint64_t)payload_bytes);
    *out_buf = buf;
    *out_framed_len = SSCM_HEADER_BYTES + payload_bytes;
    return SSCM_OK;
}

/* Build complete Unified Succinct `SSCMAUX\x01` byte stream (`64 + 472 + sum(sec_len[0..6])` logical bytes,
   allocated with `+ SSCM_PAD` zeroed tail bytes for zero-copy `CoreStore` pinning). */
SSCM_UNUSED static int sscm_build_aux(
    const sscm_layout *L,
    int64_t N, uint64_t total_nnz,
    const uint32_t *row_byte_len,   /* [grid_rows] */
    const uint32_t *grid_row_nnz,   /* [grid_rows] */
    const uint64_t *grid_row_sum,   /* [grid_rows] */
    const uint64_t *col_nnz_st,     /* [n_cols] */
    const int64_t *row_order,       /* [N] or NULL */
    const uint8_t *prov_bytes,      /* [prov_len] or NULL */
    size_t prov_len,
    uint8_t **out_aux, size_t *out_aux_len
) {
    *out_aux = NULL;
    *out_aux_len = 0u;
    if (prov_len > 0u) {
        if (!prov_bytes || prov_len > SSCM_AUX_MAX_PROV_BYTES) return SSCM_EINVAL;
        if (memchr(prov_bytes, 0, prov_len) != NULL) return SSCM_EINVAL;
    }
    const int32_t G = L->n_cols;
    const unsigned th_shift = (L->tile_height_shift > 0u && N > 0 && total_nnz > 0ULL) ? L->tile_height_shift : 0u;
    const int64_t grid_rows = sscm_calc_grid_rows(N, th_shift);

    uint8_t *sec_buf[6] = {NULL, NULL, NULL, NULL, NULL, NULL};
    size_t sec_len[7] = {0, 0, 0, 0, 0, 0, (prov_len > 0u) ? ((prov_len + 7u) & ~(size_t)7u) : 0u};
    uint64_t *tmp_u64 = NULL;

    int rc = SSCM_OK;
    uint8_t flags = L->col_nnz_exact ? SSCM_FLAG_COL_NNZ_EXACT : 0u;
    if (th_shift > 0u) flags |= SSCM_FLAG_MULTIROW_TILES;

    uint32_t max_grid_row_nnz = 0u;
    if (total_nnz == 0ULL && L->tile_height_shift > 0u) {
        /* All-zero store (`th_shift == 0`, `grid_rows == N`): pack `N` zeros cleanly */
        uint32_t zero_u32 = 0u;
        uint32_t *zbuf = (grid_rows > 0) ? (uint32_t *)calloc((size_t)grid_rows, sizeof(uint32_t)) : &zero_u32;
        if (!zbuf) return SSCM_ENOMEM;
        rc = sscm_lfor64_encode(zbuf, grid_rows, &sec_buf[0], &sec_len[0]);
        if (rc == SSCM_OK) rc = sscm_pfor64_encode_u32(zbuf, grid_rows, &sec_buf[1], &sec_len[1]);
        if (rc == SSCM_OK) rc = sscm_pfor64_encode_u32(zbuf, grid_rows, &sec_buf[2], &sec_len[2]);
        if (grid_rows > 0) free(zbuf);
        if (rc != SSCM_OK) goto fail;
    } else {
        for (int64_t r = 0; r < grid_rows; r++) {
            if (grid_row_nnz[r] > max_grid_row_nnz) max_grid_row_nnz = grid_row_nnz[r];
        }
        /* Sec 0: LFOR-64 `grid_row_byte_off[0..grid_rows]` */
        rc = sscm_lfor64_encode(row_byte_len, grid_rows, &sec_buf[0], &sec_len[0]);
        if (rc != SSCM_OK) goto fail;

        /* Sec 1: PFOR-64 `grid_row_nnz[grid_rows]` */
        rc = sscm_pfor64_encode_u32(grid_row_nnz, grid_rows, &sec_buf[1], &sec_len[1]);
        if (rc != SSCM_OK) goto fail;

        /* Sec 2: PFOR-64 `grid_row_excess = grid_row_sum - grid_row_nnz` (`[grid_rows]`) */
        if (grid_rows > 0) {
            tmp_u64 = (uint64_t *)malloc(sizeof(uint64_t) * (size_t)grid_rows);
            if (!tmp_u64) { rc = SSCM_ENOMEM; goto fail; }
            for (int64_t r = 0; r < grid_rows; r++) {
                if (grid_row_sum[r] < (uint64_t)grid_row_nnz[r]) { rc = SSCM_EINVAL; goto fail; }
                tmp_u64[r] = grid_row_sum[r] - (uint64_t)grid_row_nnz[r];
            }
        }
        rc = sscm_pfor64_encode_u64(tmp_u64, grid_rows, &sec_buf[2], &sec_len[2]);
        free(tmp_u64);
        tmp_u64 = NULL;
        if (rc != SSCM_OK) goto fail;
    }

    /* Sec 3: PFOR-64 `col_nnz_st[n_cols]` */
    rc = sscm_pfor64_encode_u64(col_nnz_st, G, &sec_buf[3], &sec_len[3]);
    if (rc != SSCM_OK) goto fail;

    /* Sec 4: Tile-SEF-64 / RAW_I32 `src_of_stored[n_cols]` */
    rc = sscm_sos_encode(L, &sec_buf[4], &sec_len[4]);
    if (rc != SSCM_OK) goto fail;

    /* Sec 5: optional PFOR-64 `row_order[N]` */
    if (row_order) {
        flags |= SSCM_FLAG_HAS_ROW_ORDER;
        for (int64_t r = 0; r < N; r++) {
            if (row_order[r] < 0 || row_order[r] >= N) { rc = SSCM_EINVAL; goto fail; }
        }
        rc = sscm_pfor64_encode_u64((const uint64_t *)row_order, N, &sec_buf[5], &sec_len[5]);
        if (rc != SSCM_OK) goto fail;
    }

    size_t payload_bytes = SSCM_AUX_TABLE_BYTES;
    for (int i = 0; i < 7; i++) {
        if ((sec_len[i] & 7u) != 0u) { rc = SSCM_EINVAL; goto fail; }
        payload_bytes += sec_len[i];
    }
    size_t total_aux = SSCM_HEADER_BYTES + payload_bytes;
#ifdef __CPROVER__
    uint8_t *aux = (uint8_t *)calloc(total_aux + SSCM_PAD + 8u, 1u);
#else
    uint8_t *aux = (uint8_t *)calloc(total_aux + SSCM_PAD, 1u);
#endif
    if (!aux) { rc = SSCM_ENOMEM; goto fail; }

    /* Populate 472-byte fixed layout table at `aux + 64` */
    uint8_t *atab = aux + SSCM_HEADER_BYTES;
    store_u32_le(atab + 0, L->max_value);
    store_u32_le(atab + 4, (uint32_t)th_shift);
    for (int i = 0; i <= L->grid_cols; i++) store_u32_le(atab + 8 + 4 * i, (uint32_t)L->col_cuts[i]);
    for (int s = 0; s < L->grid_cols; s++) {
        atab[268 + s] = L->wm[s];
        atab[332 + s] = L->wl[s];
    }
    store_u32_le(atab + 396, max_grid_row_nnz);
    size_t cur_off = SSCM_AUX_SEC_OFFSET;
    for (int i = 0; i < 6; i++) {
        store_u64_le(atab + 400 + 8 * i, (uint64_t)sec_len[i]);
        if (sec_len[i] > 0u) {
            memcpy(aux + cur_off, sec_buf[i], sec_len[i]);
            cur_off += sec_len[i];
        }
    }
    store_u64_le(atab + 400 + 8 * 6, (uint64_t)sec_len[6]);
    if (prov_len > 0u) {
        memcpy(aux + cur_off, prov_bytes, prov_len);
        cur_off += sec_len[6];
    }

#if defined(__CPROVER__) && defined(SSCM_SKIP_AUX_XXH)
    memset(aux, 0, SSCM_HEADER_BYTES);
    memcpy(aux, SSCM_MAGIC_AUX, 8u);
    aux[8] = (uint8_t)(SSCM_VERSION_MAJOR & 0xFFu);
    aux[9] = (uint8_t)((SSCM_VERSION_MAJOR >> 8) & 0xFFu);
    aux[10] = (uint8_t)(SSCM_VERSION_MINOR & 0xFFu);
    aux[11] = (uint8_t)((SSCM_VERSION_MINOR >> 8) & 0xFFu);
    aux[12] = 1u;
    aux[13] = (uint8_t)L->grid_cols;
    aux[14] = 0u;
    aux[15] = flags;
    store_u64_le(aux + 16, (uint64_t)N);
    store_u64_le(aux + 24, (uint64_t)G);
    store_u64_le(aux + 32, total_nnz);
    store_u64_le(aux + 40, (uint64_t)payload_bytes);
#else
    sscm_write_stream_header(aux, SSCM_MAGIC_AUX, (uint8_t)L->grid_cols, flags,
                             (uint64_t)N, (uint64_t)G, total_nnz, aux + SSCM_HEADER_BYTES, (uint64_t)payload_bytes);
#endif

    for (int i = 0; i < 6; i++) free(sec_buf[i]);
    *out_aux = aux;
    *out_aux_len = total_aux;
    return SSCM_OK;

fail:
    for (int i = 0; i < 6; i++) free(sec_buf[i]);
    free(tmp_u64);
    return rc;
}

/* ---------------------------------------------------------------- Parallel grid-row gather & Store->Store transcoder */

typedef struct {
    const sscm_store *src_St;
    const uint8_t *src_data;
    const uint64_t *src_off;
    const int64_t *src_rows; /* [n_out_rows] */
    uint8_t *dst_data;
    const uint64_t *dst_off;
    int64_t n_out_rows;
    int64_t block_rows;
} sscm_shuffle_ctx;

static void sscm_shuffle_item(void *vctx, int64_t blk, sscm_scratch *sc) {
    sscm_shuffle_ctx *ctx = (sscm_shuffle_ctx *)vctx;
    int64_t r0 = blk * ctx->block_rows;
    int64_t r1 = (r0 + ctx->block_rows < ctx->n_out_rows) ? (r0 + ctx->block_rows) : ctx->n_out_rows;
    for (int64_t ro = r0; ro < r1; ro++) {
        int64_t sr = ctx->src_rows[ro];
        uint64_t sb0, sb1;
        if (ctx->src_St) {
            sscm_rbo_pair(ctx->src_St, sr, &sb0, &sb1);
        } else {
            sb0 = ctx->src_off[sr];
            sb1 = ctx->src_off[sr + 1];
        }
        uint64_t slen = sb1 - sb0;
        if (slen > 0ULL) memcpy(ctx->dst_data + ctx->dst_off[ro], ctx->src_data + sb0, (size_t)slen);
        if (sscm_job_stop_often(sc)) return;
    }
}

SSCM_UNUSED static int sscm_shuffle_copy(
    const sscm_store *src_St,
    const uint8_t *src_data, const uint64_t *src_off,
    const int64_t *src_rows, int64_t n_out_rows,
    uint8_t *dst_data, const uint64_t *dst_off,
    int nthreads
) {
    if (n_out_rows <= 0) return SSCM_OK;
    int nt = nthreads < 1 ? 1 : (nthreads > SSCM_MAXT ? SSCM_MAXT : nthreads);
    int64_t block_rows = 2048;
    if (n_out_rows / block_rows < (int64_t)nt * 2) {
        block_rows = n_out_rows / ((int64_t)nt * 4);
        if (block_rows < 64) block_rows = 64;
    }
    int64_t n_blocks = (n_out_rows + block_rows - 1) / block_rows;
    sscm_shuffle_ctx ctx = {src_St, src_data, src_off, src_rows, dst_data, dst_off, n_out_rows, block_rows};
    return sscm_parallel_for(n_blocks, nt, sscm_shuffle_item, &ctx, NULL);
}

/* Pass-1 compressed subset scanner (`X[rows, cols].copy()`): scans selected stored rows & columns of `St`
   to compute exact `col_nnz_old_st[OldG]`, `col_sum_old_st[OldG]`, and `max_value` without CSR materialization. */
typedef struct {
    const sscm_store *St;
    const int64_t *st_rows;   /* [n_out_rows], or NULL for 0..N-1 in stored order */
    int64_t n_out_rows;
    const uint8_t *keep_col;  /* [OldG] 1 = kept, or NULL for all kept */
    uint64_t want_mask;
    int64_t block_rows;
    int use_slot_hist;
    int n_slots;
    uint64_t *slot_gnnz;
    uint64_t *slot_gsum;
    double *slot_gsumsq;
    uint32_t *slot_max;
    uint64_t *shared_gnnz;
    uint64_t *shared_gsum;
    double *shared_gsumsq;
    sscm_mutex sumsq_mu;
    int has_sumsq_mu;
    int full_phys;
    atomic_i32 err;
} sscm_scan_sub_ctx;

static void sscm_scan_sub_item(void *vctx, int64_t blk, sscm_scratch *sc) {
    sscm_scan_sub_ctx *ctx = (sscm_scan_sub_ctx *)vctx;
    if (atomic_get32(&ctx->err)) return;
    const sscm_store *St = ctx->St;
    const unsigned th_shift = St->L.tile_height_shift;
    const int32_t G = St->L.n_cols;
    const int slot = sc->slot;
    const size_t bg64 = (((size_t)(G > 0 ? G : 1) * sizeof(uint64_t)) + 63u) & ~(size_t)63u;
    uint64_t *gnnz = NULL;
    uint64_t *gsum = NULL;
    double *gssq = NULL;
    int merge_extra = 0;
    if (ctx->use_slot_hist && slot < ctx->n_slots) {
        gnnz = ctx->slot_gnnz + (size_t)slot * (size_t)G;
        gsum = ctx->slot_gsum + (size_t)slot * (size_t)G;
        if (ctx->shared_gsumsq && ctx->slot_gsumsq) {
            gssq = ctx->slot_gsumsq + (size_t)slot * (size_t)G;
        }
    } else if (sc && sc->extra && G > 0) {
        char *ep = (char *)sc->extra;
        gnnz = (uint64_t *)ep;
        ep += bg64;
        gsum = (uint64_t *)ep;
        ep += bg64;
        memset(gnnz, 0, (size_t)G * sizeof(uint64_t));
        memset(gsum, 0, (size_t)G * sizeof(uint64_t));
        if (ctx->shared_gsumsq) {
            gssq = (double *)ep;
            memset(gssq, 0, (size_t)G * sizeof(double));
        }
        merge_extra = 1;
    }
    uint32_t lmax = 0u;

    int64_t r0 = blk * ctx->block_rows;
    int64_t r1 = (r0 + ctx->block_rows < ctx->n_out_rows) ? (r0 + ctx->block_rows) : ctx->n_out_rows;

    if (ctx->full_phys) {
        /* Full-store scan: `r0..r1` indexes horizontal grid rows `0..St->grid_rows` directly! */
        for (int64_t ps = r0; ps < r1; ps++) {
            sscm_rec R;
            const uint8_t *buf = sscm_rec_open_impl(St, ps, ctx->want_mask, th_shift, &R);
            if (R.corrupt) { atomic_claim32(&ctx->err, SSCM_ECORRUPT); return; }
            uint64_t mk = R.tile_mask & ctx->want_mask;
            for (; mk; mk &= mk - 1ULL) {
                int s = ctz64(mk);
                uint32_t glo = (uint32_t)St->L.col_cuts[s];
                uint32_t U = sscm_tile_width(St, s) << th_shift;
                uint32_t m = sscm_tile(buf, &R, s, U, sc->ids, sc->vals, sc, NULL);
                if (R.corrupt) { atomic_claim32(&ctx->err, SSCM_ECORRUPT); return; }
                for (uint32_t j = 0; j < m; j++) {
                    uint32_t sid = glo + (sc->ids[j] >> th_shift);
                    if (ctx->keep_col && !ctx->keep_col[sid]) continue;
                    uint32_t v = sc->vals[j];
                    if (v > lmax) lmax = v;
                    if (gnnz) {
                        gnnz[sid]++;
                        gsum[sid] += v;
                    }
                    if (gssq) {
                        double vd = (double)v;
                        gssq[sid] += vd * vd;
                    }
                }
            }
            if (sscm_job_stop_often(sc)) break;
        }
    } else if (th_shift == 0u) {
        for (int64_t ro = r0; ro < r1; ro++) {
            int64_t sr = ctx->st_rows ? ctx->st_rows[ro] : sscm_stored_of_row_at(St, ro);
            sscm_rec R;
            const uint8_t *buf = sscm_rec_open_mask(St, sr, ctx->want_mask, &R);
            if (R.corrupt) { atomic_claim32(&ctx->err, SSCM_ECORRUPT); return; }
            uint64_t mk = R.tile_mask & ctx->want_mask;
            for (; mk; mk &= mk - 1ULL) {
                int s = ctz64(mk);
                uint32_t glo = (uint32_t)St->L.col_cuts[s];
                uint32_t U = sscm_tile_width(St, s);
                uint32_t m = sscm_tile(buf, &R, s, U, sc->ids, sc->vals, sc, NULL);
                if (R.corrupt) { atomic_claim32(&ctx->err, SSCM_ECORRUPT); return; }
                for (uint32_t j = 0; j < m; j++) {
                    uint32_t sid = glo + sc->ids[j];
                    if (ctx->keep_col && !ctx->keep_col[sid]) continue;
                    uint32_t v = sc->vals[j];
                    if (v > lmax) lmax = v;
                    if (gnnz) {
                        gnnz[sid]++;
                        gsum[sid] += v;
                    }
                    if (gssq) {
                        double vd = (double)v;
                        gssq[sid] += vd * vd;
                    }
                }
            }
            if (sscm_job_stop_often(sc)) break;
        }
    } else {
        sscm_tr_cache cache;
        sscm_tr_cache_init(&cache);
        for (int64_t ro = r0; ro < r1; ro++) {
            int64_t sr = ctx->st_rows[ro];
            int share = (ro + 1 < r1) && ((ctx->st_rows[ro + 1] >> th_shift) == (sr >> th_shift));
            const int32_t *sids = NULL;
            const uint32_t *vals = NULL;
            uint32_t m = 0u;
            int rc = sscm_tr_get_row(&cache, St, sr, ctx->want_mask, 1, share, sc, &sids, &vals, &m);
            if (rc != SSCM_OK) {
                atomic_claim32(&ctx->err, rc);
                sscm_tr_cache_free(&cache);
                return;
            }
            if (cache.corrupt) {
                atomic_claim32(&ctx->err, SSCM_ECORRUPT);
                sscm_tr_cache_free(&cache);
                return;
            }
            for (uint32_t j = 0; j < m; j++) {
                uint32_t sid = (uint32_t)sids[j];
                if (ctx->keep_col && !ctx->keep_col[sid]) continue;
                uint32_t v = vals[j];
                if (v > lmax) lmax = v;
                if (gnnz) {
                    gnnz[sid]++;
                    gsum[sid] += v;
                }
                if (gssq) {
                    double vd = (double)v;
                    gssq[sid] += vd * vd;
                }
            }
            if (sscm_job_stop_often(sc)) break;
        }
        if (cache.corrupt) {
            atomic_claim32(&ctx->err, SSCM_ECORRUPT);
            sscm_tr_cache_free(&cache);
            return;
        }
        sscm_tr_cache_free(&cache);
    }
    if (slot < ctx->n_slots && lmax > ctx->slot_max[slot]) ctx->slot_max[slot] = lmax;
    if (merge_extra && ctx->has_sumsq_mu && !atomic_get32(&ctx->err)) {
        mutex_lock(&ctx->sumsq_mu);
        for (int32_t g = 0; g < G; g++) {
            ctx->shared_gnnz[g] += gnnz[g];
            ctx->shared_gsum[g] += gsum[g];
        }
        if (gssq) {
            for (int32_t g = 0; g < G; g++) ctx->shared_gsumsq[g] += gssq[g];
        }
        mutex_unlock(&ctx->sumsq_mu);
    }
}

SSCM_UNUSED static int sscm_scan_store_subset(
    const sscm_store *St,
    const int64_t *st_rows, int64_t n_out_rows,
    const uint8_t *keep_col, uint64_t want_mask,
    int nthreads,
    uint64_t *out_gnnz_st, /* [OldG], zero-initialized by caller */
    uint64_t *out_gsum_st, /* [OldG], zero-initialized by caller */
    double *out_gsumsq_st, /* [OldG] or NULL, zero-initialized by caller */
    uint32_t *out_max_val
) {
    *out_max_val = 0u;
    if (n_out_rows <= 0 || St->total_nnz == 0ULL || want_mask == 0ULL) return SSCM_OK;
    const int has_multirow_tiles = (St->L.tile_height_shift > 0u);
    const int full_phys = (!st_rows && (has_multirow_tiles || n_out_rows == St->n_rows));
    const int64_t n_iter = full_phys ? St->grid_rows : n_out_rows;
    int nt = nthreads < 1 ? 1 : (nthreads > SSCM_MAXT ? SSCM_MAXT : nthreads);
    int64_t block_rows = has_multirow_tiles && !st_rows ? 512 : 1024;
    if (n_iter / block_rows < (int64_t)nt * 2) {
        block_rows = n_iter / ((int64_t)nt * 4);
        if (block_rows < 32) block_rows = 32;
    }
    int64_t n_blocks = (n_iter + block_rows - 1) / block_rows;
    int n_slots = nt + 2;
    int32_t G = St->L.n_cols;
    size_t hist_elems = (size_t)n_slots * (size_t)(G > 0 ? G : 1);
    size_t per_elem_bytes = sizeof(uint64_t) * 2u + (out_gsumsq_st ? sizeof(double) : 0u);
    int use_slot_hist = (G > 0 && hist_elems * per_elem_bytes <= SSCM_HIST_SLOT_MAX_BYTES);

    sscm_scan_sub_ctx ctx = {0};
    ctx.St = St;
    ctx.st_rows = st_rows;
    ctx.n_out_rows = n_iter;
    ctx.keep_col = keep_col;
    ctx.want_mask = want_mask;
    ctx.block_rows = block_rows;
    ctx.use_slot_hist = use_slot_hist;
    ctx.n_slots = n_slots;
    ctx.shared_gnnz = out_gnnz_st;
    ctx.shared_gsum = out_gsum_st;
    ctx.shared_gsumsq = out_gsumsq_st;
    ctx.full_phys = full_phys;
    ctx.slot_max = (uint32_t *)calloc((size_t)n_slots, sizeof(uint32_t));
    if (!ctx.slot_max) return SSCM_ENOMEM;

    size_t extra_bytes = 0u;
    if (use_slot_hist) {
        ctx.slot_gnnz = (uint64_t *)calloc(hist_elems, sizeof(uint64_t));
        ctx.slot_gsum = (uint64_t *)calloc(hist_elems, sizeof(uint64_t));
        if (out_gsumsq_st) ctx.slot_gsumsq = (double *)calloc(hist_elems, sizeof(double));
        if (!ctx.slot_gnnz || !ctx.slot_gsum || (out_gsumsq_st && !ctx.slot_gsumsq)) {
            free(ctx.slot_gnnz);
            free(ctx.slot_gsum);
            free(ctx.slot_gsumsq);
            free(ctx.slot_max);
            return SSCM_ENOMEM;
        }
    } else if (G > 0) {
        mutex_init(&ctx.sumsq_mu);
        ctx.has_sumsq_mu = 1;
        size_t bg64 = (((size_t)G * sizeof(uint64_t)) + 63u) & ~(size_t)63u;
        extra_bytes = bg64 * (out_gsumsq_st ? 3u : 2u);
    }

    sscm_scratch_spec spec = {sscm_tile_buf_len(St), extra_bytes};
    int rc = sscm_parallel_for(n_blocks, nt, sscm_scan_sub_item, &ctx, &spec);
    int err = atomic_get32(&ctx.err);
    if (rc == 0 && err != 0) rc = err;
    if (rc == 0) {
        for (int s = 0; s < n_slots; s++) {
            if (ctx.slot_max[s] > *out_max_val) *out_max_val = ctx.slot_max[s];
            if (use_slot_hist) {
                const uint64_t *gn = ctx.slot_gnnz + (size_t)s * (size_t)G;
                const uint64_t *gs = ctx.slot_gsum + (size_t)s * (size_t)G;
                for (int32_t g = 0; g < G; g++) {
                    out_gnnz_st[g] += gn[g];
                    out_gsum_st[g] += gs[g];
                }
                if (out_gsumsq_st && ctx.slot_gsumsq) {
                    const double *gq = ctx.slot_gsumsq + (size_t)s * (size_t)G;
                    for (int32_t g = 0; g < G; g++) out_gsumsq_st[g] += gq[g];
                }
            }
        }
    }
    if (ctx.has_sumsq_mu) mutex_destroy(&ctx.sumsq_mu);
    free(ctx.slot_gnnz);
    free(ctx.slot_gsum);
    free(ctx.slot_gsumsq);
    free(ctx.slot_max);
    return rc;
}

/* Pass-2 parallel Store->Store transcoder (`sscm_transcode_rows`): re-encodes selected rows & columns
   from `St` directly into `DstL` without intermediate CSR. Supports `new_st_of_old_st` (`-1` drops a column)
   or `col_dup_ptr`/`col_dup_new_st` when duplicate columns are materialized into distinct output columns,
   across all `(src_b, dst_b)` tile-height shift combinations! */
typedef struct {
    const sscm_store *St;
    const sscm_layout *DstL;
    sscm_layout DstLp;
    const int64_t *st_rows;
    int64_t n_out_rows;
    int64_t n_dst_phys;
    const int32_t *new_st_of_old;
    const int64_t *dup_ptr;
    const int32_t *dup_new_st;
    uint64_t want_mask;
    int64_t block_phys;
    uint8_t **chunk_bufs;
    size_t *chunk_lens;
    uint32_t *out_row_len;
    uint32_t *out_gr_nnz;
    uint64_t *out_gr_sum;
    atomic_i32 err;
} sscm_transcode_ctx;

static int sscm_tr_grow_bufs(
    size_t need, size_t *row_cap,
    uint64_t **kv, uint64_t **kv_tmp, uint32_t **ids_buf, uint32_t **vals_buf, uint32_t **tmp_u32
) {
#ifdef __CPROVER__
    __CPROVER_assert(need <= *row_cap, "cbmc sscm_transcode_item initial row_cap sufficient");
    (void)kv; (void)kv_tmp; (void)ids_buf; (void)vals_buf; (void)tmp_u32;
    return SSCM_OK;
#endif
    if (need <= *row_cap) return SSCM_OK;
    size_t nc = need + (need >> 1) + 64u;
    uint64_t *nkv = (uint64_t *)realloc(*kv, sizeof(uint64_t) * nc);
    uint64_t *nkvt = (uint64_t *)realloc(*kv_tmp, sizeof(uint64_t) * nc);
    uint32_t *nids = (uint32_t *)realloc(*ids_buf, sizeof(uint32_t) * nc);
    uint32_t *nvals = (uint32_t *)realloc(*vals_buf, sizeof(uint32_t) * nc);
    uint32_t *ntmp = (uint32_t *)realloc(*tmp_u32, sizeof(uint32_t) * nc);
    if (nkv) *kv = nkv;
    if (nkvt) *kv_tmp = nkvt;
    if (nids) *ids_buf = nids;
    if (nvals) *vals_buf = nvals;
    if (ntmp) *tmp_u32 = ntmp;
    if (!nkv || !nkvt || !nids || !nvals || !ntmp) return SSCM_ENOMEM;
    *row_cap = nc;
    return SSCM_OK;
}

static void sscm_transcode_item(void *vctx, int64_t blk, sscm_scratch *sc) {
    sscm_transcode_ctx *ctx = (sscm_transcode_ctx *)vctx;
    if (atomic_get32(&ctx->err)) return;
    const sscm_store *St = ctx->St;
    const sscm_layout *DstL = ctx->DstL;
    const sscm_layout *DstLp = &ctx->DstLp;
    const unsigned src_b = St->L.tile_height_shift;
    const unsigned dst_b = DstL->tile_height_shift;
    const int64_t dst_B = (int64_t)1 << dst_b;
    const int64_t ps0 = blk * ctx->block_phys;
    const int64_t ps1 = (ps0 + ctx->block_phys < ctx->n_dst_phys) ? (ps0 + ctx->block_phys) : ctx->n_dst_phys;

    sscm_bw_t w = {NULL, 0u, 0u, 0};
    sscm_bw_reserve(&w, ((size_t)SSCM_BW_INIT_CAP > 64u) ? (((size_t)SSCM_BW_INIT_CAP - 32u) * 8u) : 256u);
#ifdef __CPROVER__
    size_t row_cap = 64u;
#else
    size_t row_cap = (dst_b == 0u && DstL->n_cols > 0 && DstL->n_cols < 4096) ? (size_t)DstL->n_cols : 4096u;
    if (row_cap < 256u) row_cap = 256u;
#endif
    uint64_t *kv = (uint64_t *)malloc(sizeof(uint64_t) * row_cap);
    uint64_t *kv_tmp = (uint64_t *)malloc(sizeof(uint64_t) * row_cap);
    uint32_t *ids_buf = (uint32_t *)malloc(sizeof(uint32_t) * row_cap);
    uint32_t *vals_buf = (uint32_t *)malloc(sizeof(uint32_t) * row_cap);
    uint32_t *tmp_u32 = (uint32_t *)malloc(sizeof(uint32_t) * row_cap);
    sscm_tr_cache cache;
    sscm_tr_cache_init(&cache);

    if (w.err || !kv || !kv_tmp || !ids_buf || !vals_buf || !tmp_u32) {
        atomic_claim32(&ctx->err, SSCM_ENOMEM);
        goto cleanup;
    }

    for (int64_t ps = ps0; ps < ps1; ps++) {
        int64_t ro_base = ps << dst_b;
        int64_t b_cnt = (ctx->n_out_rows - ro_base < dst_B) ? (ctx->n_out_rows - ro_base) : dst_B;
        uint32_t m_out = 0u;
        uint64_t rtot = 0ULL;
        int sorted = (dst_b == 0u);
        int32_t prev_key = -1;

        for (int64_t lr = 0; lr < b_cnt; lr++) {
            int64_t ro = ro_base + lr;
            int64_t sr = ctx->st_rows ? ctx->st_rows[ro] : sscm_stored_of_row_at(St, ro);

            if (src_b == 0u) {
                sscm_rec R;
                const uint8_t *buf = sscm_rec_open_mask(St, sr, ctx->want_mask, &R);
                if (R.corrupt) { atomic_claim32(&ctx->err, SSCM_ECORRUPT); goto cleanup; }
                uint64_t mk = R.tile_mask & ctx->want_mask;
                for (; mk; mk &= mk - 1ULL) {
                    int s = ctz64(mk);
                    uint32_t glo = (uint32_t)St->L.col_cuts[s];
                    uint32_t U = sscm_tile_width(St, s);
                    uint32_t m = sscm_tile(buf, &R, s, U, sc->ids, sc->vals, sc, NULL);
                    if (R.corrupt) { atomic_claim32(&ctx->err, SSCM_ECORRUPT); goto cleanup; }
                    for (uint32_t j = 0; j < m; j++) {
                        uint32_t old_sid = glo + sc->ids[j];
                        uint32_t v = sc->vals[j];
                        if (ctx->dup_ptr) {
                            int64_t d0 = ctx->dup_ptr[old_sid], d1 = ctx->dup_ptr[old_sid + 1];
                            if (d0 >= d1) continue;
                            if (sscm_tr_grow_bufs((size_t)m_out + (size_t)(d1 - d0), &row_cap,
                                                  &kv, &kv_tmp, &ids_buf, &vals_buf, &tmp_u32) != SSCM_OK) {
                                atomic_claim32(&ctx->err, SSCM_ENOMEM);
                                goto cleanup;
                            }
                            for (int64_t d = d0; d < d1; d++) {
                                uint32_t pcol = ((uint32_t)ctx->dup_new_st[d] << dst_b) | (uint32_t)lr;
                                if ((int32_t)pcol <= prev_key) sorted = 0;
                                prev_key = (int32_t)pcol;
                                kv[m_out++] = ((uint64_t)pcol << 32) | (uint64_t)v;
                                rtot += v;
                            }
                        } else {
                            int32_t nst = ctx->new_st_of_old[old_sid];
                            if (nst < 0) continue;
                            if (sscm_tr_grow_bufs((size_t)m_out + 1u, &row_cap,
                                                  &kv, &kv_tmp, &ids_buf, &vals_buf, &tmp_u32) != SSCM_OK) {
                                atomic_claim32(&ctx->err, SSCM_ENOMEM);
                                goto cleanup;
                            }
                            uint32_t pcol = ((uint32_t)nst << dst_b) | (uint32_t)lr;
                            if ((int32_t)pcol <= prev_key) sorted = 0;
                            prev_key = (int32_t)pcol;
                            kv[m_out++] = ((uint64_t)pcol << 32) | (uint64_t)v;
                            rtot += v;
                        }
                    }
                }
            } else {
                int64_t next_ro = ro + 1;
                int share = 0;
                if (next_ro < ro_base + b_cnt || next_ro < ps1 * dst_B) {
                    if (next_ro < ctx->n_out_rows) {
                        int64_t next_tr = ctx->st_rows ? ctx->st_rows[next_ro]
                                                       : sscm_stored_of_row_at(St, next_ro);
                        share = ((next_tr >> src_b) == (sr >> src_b));
                    }
                }
                const int32_t *sids = NULL;
                const uint32_t *vals = NULL;
                uint32_t m = 0u;
                int rc = sscm_tr_get_row(&cache, St, sr, ctx->want_mask, 1, share, sc, &sids, &vals, &m);
                if (rc != SSCM_OK) {
                    atomic_claim32(&ctx->err, rc);
                    goto cleanup;
                }
                for (uint32_t j = 0; j < m; j++) {
                    uint32_t old_sid = (uint32_t)sids[j];
                    uint32_t v = vals[j];
                    if (ctx->dup_ptr) {
                        int64_t d0 = ctx->dup_ptr[old_sid], d1 = ctx->dup_ptr[old_sid + 1];
                        if (d0 >= d1) continue;
                        if (sscm_tr_grow_bufs((size_t)m_out + (size_t)(d1 - d0), &row_cap,
                                              &kv, &kv_tmp, &ids_buf, &vals_buf, &tmp_u32) != SSCM_OK) {
                            atomic_claim32(&ctx->err, SSCM_ENOMEM);
                            goto cleanup;
                        }
                        for (int64_t d = d0; d < d1; d++) {
                            uint32_t pcol = ((uint32_t)ctx->dup_new_st[d] << dst_b) | (uint32_t)lr;
                            if ((int32_t)pcol <= prev_key) sorted = 0;
                            prev_key = (int32_t)pcol;
                            kv[m_out++] = ((uint64_t)pcol << 32) | (uint64_t)v;
                            rtot += v;
                        }
                    } else {
                        int32_t nst = ctx->new_st_of_old[old_sid];
                        if (nst < 0) continue;
                        if (sscm_tr_grow_bufs((size_t)m_out + 1u, &row_cap,
                                              &kv, &kv_tmp, &ids_buf, &vals_buf, &tmp_u32) != SSCM_OK) {
                            atomic_claim32(&ctx->err, SSCM_ENOMEM);
                            goto cleanup;
                        }
                        uint32_t pcol = ((uint32_t)nst << dst_b) | (uint32_t)lr;
                        if ((int32_t)pcol <= prev_key) sorted = 0;
                        prev_key = (int32_t)pcol;
                        kv[m_out++] = ((uint64_t)pcol << 32) | (uint64_t)v;
                        rtot += v;
                    }
                }
            }
        }

        if (m_out == 0u) {
            ctx->out_row_len[ps] = 0u;
            ctx->out_gr_nnz[ps] = 0u;
            ctx->out_gr_sum[ps] = 0ULL;
            continue;
        }
        if (!sorted) sscm_sort_kv64(kv, kv_tmp, m_out);
        uint32_t rec_bytes = 0u;
        int rc = sscm_encode_row_from_sorted_st(DstLp, kv, m_out, &w, ids_buf, vals_buf, tmp_u32, NULL, &rec_bytes);
        if (rc != SSCM_OK) {
            atomic_claim32(&ctx->err, rc);
            goto cleanup;
        }
        ctx->out_row_len[ps] = rec_bytes;
        ctx->out_gr_nnz[ps] = m_out;
        ctx->out_gr_sum[ps] = rtot;
        if (sscm_job_stop_often(sc)) goto cleanup;
    }

    if (cache.corrupt) {
        atomic_claim32(&ctx->err, SSCM_ECORRUPT);
        goto cleanup;
    }
    ctx->chunk_bufs[blk] = w.buf;
    ctx->chunk_lens[blk] = w.pos >> 3;
    w.buf = NULL;

cleanup:
    sscm_tr_cache_free(&cache);
    free(w.buf);
    free(kv);
    free(kv_tmp);
    free(ids_buf);
    free(vals_buf);
    free(tmp_u32);
}

SSCM_UNUSED static int sscm_transcode_rows(
    const sscm_store *St,
    const sscm_layout *DstL,
    const int64_t *st_rows, int64_t n_out_rows,
    const int32_t *new_st_of_old,
    const int64_t *dup_ptr, const int32_t *dup_new_st,
    uint64_t want_mask,
    int nthreads,
    uint8_t **out_framed_data, size_t *out_framed_len,
    uint32_t *out_row_len,
    uint32_t *out_gr_nnz,
    uint64_t *out_gr_sum
) {
    *out_framed_data = NULL;
    *out_framed_len = 0u;
    if (n_out_rows < 0) return SSCM_EINVAL;
    const unsigned dst_b = DstL->tile_height_shift;
    const int64_t n_dst_phys = sscm_calc_grid_rows(n_out_rows, dst_b);
    if (n_out_rows == 0 || DstL->grid_cols == 0 || St->total_nnz == 0ULL || want_mask == 0ULL) {
        if (n_dst_phys > 0) {
            memset(out_row_len, 0, sizeof(uint32_t) * (size_t)n_dst_phys);
            memset(out_gr_nnz, 0, sizeof(uint32_t) * (size_t)n_dst_phys);
            memset(out_gr_sum, 0, sizeof(uint64_t) * (size_t)n_dst_phys);
        }
        return sscm_frame_data_chunks(DstL, (uint64_t)n_out_rows, 0ULL, NULL, NULL, 0u,
                                      out_framed_data, out_framed_len);
    }

    int nt = nthreads < 1 ? 1 : (nthreads > SSCM_MAXT ? SSCM_MAXT : nthreads);
    int64_t block_phys = (dst_b > 0u) ? 512 : 1024;
    if (n_dst_phys / block_phys < (int64_t)nt * 2) {
        block_phys = n_dst_phys / ((int64_t)nt * 4);
        int64_t min_blk = (dst_b > 0u) ? 16 : 32;
        if (block_phys < min_blk) block_phys = min_blk;
    }
    int64_t n_blocks = (n_dst_phys + block_phys - 1) / block_phys;

    sscm_transcode_ctx ctx = {0};
    ctx.St = St;
    ctx.DstL = DstL;
    ctx.DstLp = *DstL;
    ctx.DstLp.tile_height_shift = 0u;
    for (int i = 0; i <= DstL->grid_cols; i++) ctx.DstLp.col_cuts[i] = DstL->col_cuts[i] << dst_b;
    ctx.st_rows = st_rows;
    ctx.n_out_rows = n_out_rows;
    ctx.n_dst_phys = n_dst_phys;
    ctx.new_st_of_old = new_st_of_old;
    ctx.dup_ptr = dup_ptr;
    ctx.dup_new_st = dup_new_st;
    ctx.want_mask = want_mask;
    ctx.block_phys = block_phys;
    ctx.out_row_len = out_row_len;
    ctx.out_gr_nnz = out_gr_nnz;
    ctx.out_gr_sum = out_gr_sum;
    ctx.chunk_bufs = (uint8_t **)calloc((size_t)n_blocks, sizeof(uint8_t *));
    ctx.chunk_lens = (size_t *)calloc((size_t)n_blocks, sizeof(size_t));
    if (!ctx.chunk_bufs || !ctx.chunk_lens) {
        free(ctx.chunk_bufs);
        free(ctx.chunk_lens);
        return SSCM_ENOMEM;
    }

    sscm_scratch_spec spec = {sscm_tile_buf_len(St), 0u};
    int rc = sscm_parallel_for(n_blocks, nt, sscm_transcode_item, &ctx, &spec);
    int err = atomic_get32(&ctx.err);
    if (rc == 0 && err != 0) rc = err;

    if (rc == 0) {
        uint64_t total_nnz = 0ULL;
        for (int64_t ps = 0; ps < n_dst_phys; ps++) total_nnz += out_gr_nnz[ps];
        rc = sscm_frame_data_chunks(DstL, (uint64_t)n_out_rows, total_nnz,
                                    (const uint8_t *const *)ctx.chunk_bufs, ctx.chunk_lens, (size_t)n_blocks,
                                    out_framed_data, out_framed_len);
    }

    for (int64_t b = 0; b < n_blocks; b++) free(ctx.chunk_bufs[b]);
    free(ctx.chunk_bufs);
    free(ctx.chunk_lens);
    return rc;
}

#endif /* SSCM_ENCODE_C */
