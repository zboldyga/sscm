/* encode.c: Parallel S2c encoder, CSR Pass-1 scanner, FOR-256/Rice metadata packer,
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

/* Sort `(key = high 32 bits? no: key in low/high)` -- pack `(uint64_t)col << 32 | val` so standard
   unsigned `uint64_t` comparison sorts strictly by ascending `col`! */
static void sscm_sort_kv64(uint64_t *a, uint64_t *tmp, uint32_t n) {
    if (n <= 32u) {
        for (uint32_t i = 1u; i < n; i++) {
            uint64_t x = a[i];
            uint32_t j = i;
            while (j > 0u && (a[j - 1u] >> 32) > (x >> 32)) {
                a[j] = a[j - 1u];
                j--;
            }
            a[j] = x;
        }
        return;
    }
    /* 4-pass 8-bit LSB radix sort on the upper 32-bit key (`bits 32..63`) */
    uint64_t *src = a, *dst = tmp;
    uint32_t max_k = 0u;
    for (uint32_t i = 0; i < n; i++) {
        uint32_t k = (uint32_t)(a[i] >> 32);
        if (k > max_k) max_k = k;
    }
    int passes = (sscm_bw32(max_k) + 7) >> 3;
    if (passes < 1) passes = 1;
    for (int p = 0; p < passes; p++) {
        unsigned sh = 32u + 8u * (unsigned)p;
        uint32_t cnt[256] = {0};
        for (uint32_t i = 0; i < n; i++) cnt[(src[i] >> sh) & 0xFFu]++;
        uint32_t off = 0u;
        for (int b = 0; b < 256; b++) {
            uint32_t c = cnt[b];
            cnt[b] = off;
            off += c;
        }
        for (uint32_t i = 0; i < n; i++) dst[cnt[(src[i] >> sh) & 0xFFu]++] = src[i];
        uint64_t *sw = src;
        src = dst;
        dst = sw;
    }
    if (src != a) memcpy(a, src, sizeof(uint64_t) * (size_t)n);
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
    int32_t G;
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
    uint64_t *slot_gnnz;     /* [n_slots * G] when use_slot_hist, else shared atomic target */
    uint64_t *slot_gsum;     /* [n_slots * G] when use_slot_hist && want_gsum, else NULL/atomic */
    double *slot_gsumsq;     /* [n_slots * G] when use_slot_hist && want_gsumsq, else NULL */
    uint32_t *slot_max;      /* [n_slots] */
    uint32_t *out_row_nnz;   /* [nrows] */
    uint64_t *out_cell_tot;  /* [nrows] */
    uint64_t *shared_gnnz;
    uint64_t *shared_gsum;
    double *shared_gsumsq;
    sscm_mutex merge_mu;
    atomic_i32 err;
} sscm_scan_csr_ctx;

static inline int64_t sscm_csr_ptr(const void *indptr, int is_i64, int64_t r) {
    return is_i64 ? ((const int64_t *)indptr)[r] : (int64_t)((const int32_t *)indptr)[r];
}

static inline int64_t sscm_csr_col(const void *indices, int is_i64, int64_t p) {
    return is_i64 ? ((const int64_t *)indices)[p] : (int64_t)((const int32_t *)indices)[p];
}

static inline void sscm_scan_atomic_add_u64(uint64_t *p, uint64_t v) {
#if SSCM_MSVC
    atomic_add64((atomic_i64 *)p, (int64_t)v);
#else
    __atomic_fetch_add(p, v, __ATOMIC_RELAXED);
#endif
}

static inline void sscm_scan_atomic_sub_u64(uint64_t *p, uint64_t v) {
#if SSCM_MSVC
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
    for (int64_t q = p0; q < p_stop; q++) {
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
            if (ctx->shared_gnnz) sscm_scan_atomic_sub_u64(&ctx->shared_gnnz[cq], 1ULL);
            if (ctx->shared_gsum) sscm_scan_atomic_sub_u64(&ctx->shared_gsum[cq], (uint64_t)vq);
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

    const int32_t G = ctx->G;
    size_t raw_len = (size_t)(p1 - p0);
    uint64_t *kv = *io_kv;
    uint64_t *kv_tmp = *io_kv_tmp;
    if (raw_len > *io_kv_cap) {
        size_t nc = raw_len + (raw_len >> 1) + 64u;
        uint64_t *nb1 = (uint64_t *)realloc(kv, sizeof(uint64_t) * nc);
        uint64_t *nb2 = (uint64_t *)realloc(kv_tmp, sizeof(uint64_t) * nc);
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
            if (ctx->shared_gnnz) sscm_scan_atomic_add_u64(&ctx->shared_gnnz[c], 1ULL);
            if (ctx->shared_gsum) sscm_scan_atomic_add_u64(&ctx->shared_gsum[c], (uint64_t)v);
            if (loc_gsumsq) {
                double dv = (double)v;
                loc_gsumsq[c] += dv * dv;
            }
        }
    }
    *io_local_max = lmax;
    ctx->out_row_nnz[r] = uniq_m;
    ctx->out_cell_tot[r] = utot;
    return 0;
}

#define SSCM_READ_U32(dat_p, p, v, rc)          \
    do {                                        \
        (v) = ((const uint32_t *)(dat_p))[p];   \
        (rc) = SSCM_OK;                         \
    } while (0)

#define SSCM_READ_I32(dat_p, p, v, rc)          \
    do {                                        \
        int32_t _vi = ((const int32_t *)(dat_p))[p]; \
        if (SSCM_LIKELY(_vi >= 0)) {            \
            (v) = (uint32_t)_vi;                \
            (rc) = SSCM_OK;                     \
        } else {                                \
            (v) = 0u;                           \
            (rc) = SSCM_ENEG;                   \
        }                                       \
    } while (0)

#define SSCM_READ_I64(dat_p, p, v, rc)          \
    do {                                        \
        int64_t _vl = ((const int64_t *)(dat_p))[p]; \
        if (SSCM_LIKELY((uint64_t)_vl <= 0xFFFFFFFFULL)) { \
            (v) = (uint32_t)_vl;                \
            (rc) = SSCM_OK;                     \
        } else {                                \
            (v) = 0u;                           \
            (rc) = (_vl < 0) ? SSCM_ENEG : SSCM_EOVERFLOW; \
        }                                       \
    } while (0)

#define SSCM_READ_F32(dat_p, p, v, rc)          \
    do {                                        \
        float _vf = ((const float *)(dat_p))[p];\
        if (SSCM_LIKELY(_vf >= 0.0f && _vf < 4294967296.0f)) { \
            uint32_t _vu = (uint32_t)_vf;       \
            if (SSCM_LIKELY((float)_vu == _vf)) { \
                (v) = _vu;                      \
                (rc) = SSCM_OK;                 \
            } else {                            \
                (v) = 0u;                       \
                (rc) = SSCM_ENONINT;            \
            }                                   \
        } else {                                \
            (v) = 0u;                           \
            (rc) = sscm_read_count_entry((dat_p), SSCM_IN_F32, (p), &(v)); \
        }                                       \
    } while (0)

#define SSCM_READ_F64(dat_p, p, v, rc)          \
    do {                                        \
        double _vd = ((const double *)(dat_p))[p]; \
        if (SSCM_LIKELY(_vd >= 0.0 && _vd <= 4294967295.0)) { \
            uint32_t _vu = (uint32_t)_vd;       \
            if (SSCM_LIKELY((double)_vu == _vd)) { \
                (v) = _vu;                      \
                (rc) = SSCM_OK;                 \
            } else {                            \
                (v) = 0u;                       \
                (rc) = SSCM_ENONINT;            \
            }                                   \
        } else {                                \
            (v) = 0u;                           \
            (rc) = sscm_read_count_entry((dat_p), SSCM_IN_F64, (p), &(v)); \
        }                                       \
    } while (0)

#define SSCM_HIST_SLOT_FULL(c, val)             \
    do {                                        \
        gnnz_r[c]++;                            \
        gsum_r[c] += (val);                     \
        double _dv = (double)(val);             \
        gsumsq_r[c] += _dv * _dv;               \
    } while (0)

#define SSCM_HIST_SHARED_FULL(c, val)           \
    do {                                        \
        sscm_scan_atomic_add_u64(&sh_gnnz[c], 1ULL); \
        sscm_scan_atomic_add_u64(&sh_gsum[c], (uint64_t)(val)); \
        double _dv = (double)(val);             \
        loc_gssq_r[c] += _dv * _dv;             \
    } while (0)

#define SSCM_HIST_GENERIC(c, val)               \
    do {                                        \
        if (gnnz_r) {                           \
            gnnz_r[c]++;                        \
            if (gsum_r) gsum_r[c] += (val);     \
            if (gsumsq_r) {                     \
                double _dv = (double)(val);     \
                gsumsq_r[c] += _dv * _dv;       \
            }                                   \
        } else {                                \
            if (sh_gnnz) sscm_scan_atomic_add_u64(&sh_gnnz[c], 1ULL); \
            if (sh_gsum) sscm_scan_atomic_add_u64(&sh_gsum[c], (uint64_t)(val)); \
            if (loc_gssq_r) {                   \
                double _dv = (double)(val);     \
                loc_gssq_r[c] += _dv * _dv;     \
            }                                   \
        }                                       \
    } while (0)

#define SSCM_SCAN_CSR_BLOCK_LOOP(IDX_T, READ_V_OP, HIST_OP)                       \
    do {                                                                          \
        const IDX_T *SSCM_RESTRICT idx_p = (const IDX_T *)ctx->indices;           \
        const void *SSCM_RESTRICT dat_p = ctx->data;                              \
        for (int64_t r = r0; r < r1; r++) {                                       \
            int64_t p0 = ip_i64 ? ip64[r] : (int64_t)ip32[r];                     \
            int64_t p1 = ip_i64 ? ip64[r + 1] : (int64_t)ip32[r + 1];             \
            if (SSCM_UNLIKELY(p0 < 0 || p1 < p0 || p1 > nnz_cap)) {               \
                atomic_claim32(&ctx->err, SSCM_EINVAL);                           \
                goto done;                                                        \
            }                                                                     \
            if (p0 == p1) {                                                       \
                out_rnnz[r] = 0u;                                                 \
                out_ctot[r] = 0ULL;                                               \
                continue;                                                         \
            }                                                                     \
            int64_t prev_c = -1;                                                  \
            uint32_t rnnz = 0u;                                                   \
            uint64_t rtot = 0ULL;                                                 \
            uint32_t rmax = 0u;                                                   \
            int fallback_done = 0;                                                \
            for (int64_t p = p0; p < p1; p++) {                                   \
                int64_t col = (int64_t)idx_p[p];                                  \
                if (SSCM_UNLIKELY((uint64_t)col >= uG)) {                         \
                    sscm_scan_csr_row_fallback(                                   \
                        ctx, r, p0, p1, p, SSCM_EINVAL,                           \
                        gnnz_r, gsum_r, gsumsq_r, loc_gssq_r,                     \
                        &local_max, &kv, &kv_tmp, &kv_cap                         \
                    );                                                            \
                    goto done;                                                    \
                }                                                                 \
                uint32_t v;                                                       \
                int rc;                                                           \
                READ_V_OP(dat_p, p, v, rc);                                       \
                if (SSCM_UNLIKELY(rc != SSCM_OK)) {                               \
                    sscm_scan_csr_row_fallback(                                   \
                        ctx, r, p0, p1, p, rc,                                    \
                        gnnz_r, gsum_r, gsumsq_r, loc_gssq_r,                     \
                        &local_max, &kv, &kv_tmp, &kv_cap                         \
                    );                                                            \
                    goto done;                                                    \
                }                                                                 \
                if (SSCM_UNLIKELY(v == 0u)) continue;                             \
                if (SSCM_UNLIKELY(col <= prev_c)) {                               \
                    if (sscm_scan_csr_row_fallback(                               \
                            ctx, r, p0, p1, p, SSCM_OK,                           \
                            gnnz_r, gsum_r, gsumsq_r, loc_gssq_r,                 \
                            &local_max, &kv, &kv_tmp, &kv_cap                     \
                        ) != 0) {                                                 \
                        goto done;                                                \
                    }                                                             \
                    fallback_done = 1;                                            \
                    break;                                                        \
                }                                                                 \
                prev_c = col;                                                     \
                rnnz++;                                                           \
                rtot += v;                                                        \
                if (v > rmax) rmax = v;                                           \
                HIST_OP(col, v);                                                  \
            }                                                                     \
            if (SSCM_LIKELY(!fallback_done)) {                                    \
                out_rnnz[r] = rnnz;                                               \
                out_ctot[r] = rtot;                                               \
                if (rmax > local_max) local_max = rmax;                           \
            }                                                                     \
            if (sscm_job_stop_often(sc)) goto done;                               \
        }                                                                         \
    } while (0)

#define SSCM_SCAN_DISPATCH_DTYPE(IDX_T, HIST_OP)                                  \
    switch (data_kind) {                                                          \
    case SSCM_IN_U32: SSCM_SCAN_CSR_BLOCK_LOOP(IDX_T, SSCM_READ_U32, HIST_OP); break; \
    case SSCM_IN_I32: SSCM_SCAN_CSR_BLOCK_LOOP(IDX_T, SSCM_READ_I32, HIST_OP); break; \
    case SSCM_IN_I64: SSCM_SCAN_CSR_BLOCK_LOOP(IDX_T, SSCM_READ_I64, HIST_OP); break; \
    case SSCM_IN_F32: SSCM_SCAN_CSR_BLOCK_LOOP(IDX_T, SSCM_READ_F32, HIST_OP); break; \
    case SSCM_IN_F64: SSCM_SCAN_CSR_BLOCK_LOOP(IDX_T, SSCM_READ_F64, HIST_OP); break; \
    default:          goto generic_loop;                                          \
    }

static void sscm_scan_csr_item(void *vctx, int64_t blk, sscm_scratch *sc) {
    sscm_scan_csr_ctx *ctx = (sscm_scan_csr_ctx *)vctx;
    if (atomic_get32(&ctx->err)) return;
    const int64_t r0 = blk * ctx->block_rows;
    const int64_t r1 = (r0 + ctx->block_rows < ctx->nrows) ? (r0 + ctx->block_rows) : ctx->nrows;
    const int32_t G = ctx->G;
    const uint64_t uG = (uint64_t)(uint32_t)G;
    const int64_t nnz_cap = ctx->nnz_cap;
    const int ip_i64 = ctx->indptr_i64;
    const int64_t *ip64 = (const int64_t *)ctx->indptr;
    const int32_t *ip32 = (const int32_t *)ctx->indptr;
    const int data_kind = ctx->data_kind;
    const int slot = sc->slot;

    uint64_t *gnnz = (ctx->use_slot_hist && slot < ctx->n_slots)
                         ? (ctx->slot_gnnz + (size_t)slot * (size_t)G)
                         : NULL;
    uint64_t *gsum = (ctx->use_slot_hist && ctx->slot_gsum && slot < ctx->n_slots)
                         ? (ctx->slot_gsum + (size_t)slot * (size_t)G)
                         : NULL;
    double *gsumsq = (ctx->use_slot_hist && ctx->slot_gsumsq && slot < ctx->n_slots)
                         ? (ctx->slot_gsumsq + (size_t)slot * (size_t)G)
                         : NULL;
    double *loc_gsumsq = (!ctx->use_slot_hist && ctx->shared_gsumsq && G > 0)
                             ? (double *)sc->extra
                             : NULL;
    if (loc_gsumsq) memset(loc_gsumsq, 0, sizeof(double) * (size_t)G);
    uint32_t local_max = 0u;

    uint64_t *SSCM_RESTRICT gnnz_r = gnnz;
    uint64_t *SSCM_RESTRICT gsum_r = gsum;
    double *SSCM_RESTRICT gsumsq_r = gsumsq;
    double *SSCM_RESTRICT loc_gssq_r = loc_gsumsq;
    uint64_t *sh_gnnz = ctx->shared_gnnz;
    uint64_t *sh_gsum = ctx->shared_gsum;
    uint32_t *out_rnnz = ctx->out_row_nnz;
    uint64_t *out_ctot = ctx->out_cell_tot;

    uint64_t *kv = NULL, *kv_tmp = NULL;
    size_t kv_cap = 0u;

    /* Fast specialized 1-pass optimistic loops for sorted CSR */
    if (gnnz_r && gsum_r && gsumsq_r) {
        if (!ctx->indices_i64) {
            SSCM_SCAN_DISPATCH_DTYPE(int32_t, SSCM_HIST_SLOT_FULL);
        } else {
            SSCM_SCAN_DISPATCH_DTYPE(int64_t, SSCM_HIST_SLOT_FULL);
        }
        goto done;
    }
    if (!gnnz_r && sh_gnnz && sh_gsum && loc_gssq_r) {
        if (!ctx->indices_i64) {
            SSCM_SCAN_DISPATCH_DTYPE(int32_t, SSCM_HIST_SHARED_FULL);
        } else {
            SSCM_SCAN_DISPATCH_DTYPE(int64_t, SSCM_HIST_SHARED_FULL);
        }
        goto done;
    }

generic_loop:;
    #define SSCM_READ_GEN(dat_p, p, v, rc)                                        \
        do {                                                                      \
            (v) = 0u;                                                             \
            (rc) = sscm_read_count_entry((dat_p), data_kind, (p), &(v));          \
        } while (0)
    if (!ctx->indices_i64) {
        SSCM_SCAN_CSR_BLOCK_LOOP(int32_t, SSCM_READ_GEN, SSCM_HIST_GENERIC);
    } else {
        SSCM_SCAN_CSR_BLOCK_LOOP(int64_t, SSCM_READ_GEN, SSCM_HIST_GENERIC);
    }
    #undef SSCM_READ_GEN

done:
    if (loc_gsumsq && !atomic_get32(&ctx->err)) {
        mutex_lock(&ctx->merge_mu);
        for (int32_t g = 0; g < G; g++) ctx->shared_gsumsq[g] += loc_gsumsq[g];
        mutex_unlock(&ctx->merge_mu);
    }
    if (slot < ctx->n_slots && local_max > ctx->slot_max[slot]) ctx->slot_max[slot] = local_max;
    free(kv);
    free(kv_tmp);
}

#undef SSCM_SCAN_DISPATCH_DTYPE
#undef SSCM_SCAN_CSR_BLOCK_LOOP
#undef SSCM_HIST_GENERIC
#undef SSCM_HIST_SHARED_FULL
#undef SSCM_HIST_SLOT_FULL
#undef SSCM_READ_F64
#undef SSCM_READ_F32
#undef SSCM_READ_I64
#undef SSCM_READ_I32
#undef SSCM_READ_U32

static int sscm_scan_csr_chunk(
    int64_t nrows, int32_t G, int64_t nnz_cap,
    const void *indptr, int indptr_i64,
    const void *indices, int indices_i64,
    const void *data, int data_kind,
    int nthreads,
    uint32_t *out_row_nnz,
    uint64_t *out_cell_tot,
    uint64_t *accum_gene_nnz,
    uint64_t *accum_gene_sum,
    double *accum_gene_sumsq,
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
    unsigned n_arrs = 1u + (accum_gene_sum ? 1u : 0u) + (accum_gene_sumsq ? 1u : 0u);
    int use_slot_hist = (G > 0 && hist_elems * sizeof(uint64_t) * n_arrs <= ((size_t)32 << 20));

    sscm_scan_csr_ctx ctx;
    memset(&ctx, 0, sizeof(ctx));
    ctx.nrows = nrows;
    ctx.G = G;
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
    ctx.out_cell_tot = out_cell_tot;
    ctx.shared_gnnz = accum_gene_nnz;
    ctx.shared_gsum = accum_gene_sum;
    ctx.shared_gsumsq = accum_gene_sumsq;
    ctx.slot_max = (uint32_t *)calloc((size_t)n_slots, sizeof(uint32_t));
    if (!ctx.slot_max) return SSCM_ENOMEM;

    if (use_slot_hist) {
        ctx.slot_gnnz = (uint64_t *)calloc(hist_elems, sizeof(uint64_t));
        if (!ctx.slot_gnnz) {
            free(ctx.slot_max);
            return SSCM_ENOMEM;
        }
        if (accum_gene_sum) {
            ctx.slot_gsum = (uint64_t *)calloc(hist_elems, sizeof(uint64_t));
            if (!ctx.slot_gsum) {
                free(ctx.slot_gnnz);
                free(ctx.slot_max);
                return SSCM_ENOMEM;
            }
        }
        if (accum_gene_sumsq) {
            ctx.slot_gsumsq = (double *)calloc(hist_elems, sizeof(double));
            if (!ctx.slot_gsumsq) {
                free(ctx.slot_gsum);
                free(ctx.slot_gnnz);
                free(ctx.slot_max);
                return SSCM_ENOMEM;
            }
        }
    } else if (accum_gene_sumsq && G > 0) {
        mutex_init(&ctx.merge_mu);
    }

    sscm_scratch_spec spec = {0u, (!use_slot_hist && accum_gene_sumsq && G > 0) ? (sizeof(double) * (size_t)G) : 0u};
    int rc = sscm_parallel_for(n_blocks, nt, sscm_scan_csr_item, &ctx, &spec);
    int err = atomic_get32(&ctx.err);
    if (rc == 0 && err != 0) rc = err;

    if (rc == 0) {
        for (int s = 0; s < n_slots; s++) {
            if (ctx.slot_max[s] > *accum_max_val) *accum_max_val = ctx.slot_max[s];
            if (use_slot_hist) {
                const uint64_t *gn = ctx.slot_gnnz + (size_t)s * (size_t)G;
                for (int32_t g = 0; g < G; g++) accum_gene_nnz[g] += gn[g];
                if (accum_gene_sum && ctx.slot_gsum) {
                    const uint64_t *gs = ctx.slot_gsum + (size_t)s * (size_t)G;
                    for (int32_t g = 0; g < G; g++) accum_gene_sum[g] += gs[g];
                }
                if (accum_gene_sumsq && ctx.slot_gsumsq) {
                    const double *gssq = ctx.slot_gsumsq + (size_t)s * (size_t)G;
                    for (int32_t g = 0; g < G; g++) accum_gene_sumsq[g] += gssq[g];
                }
            }
        }
    }

    free(ctx.slot_gsumsq);
    free(ctx.slot_gsum);
    free(ctx.slot_gnnz);
    free(ctx.slot_max);
    return rc;
}

/* ---------------------------------------------------------------- FOR-256 / Rice-256 metadata packer */

static int sscm_pack_u32(const uint32_t *a, int64_t n, uint8_t **out_buf, size_t *out_len) {
    *out_buf = NULL;
    *out_len = 0u;
    if (n < 0) return SSCM_EINVAL;
    if (n == 0) return SSCM_OK;

    sscm_bw_t w = {NULL, 0u, 0u, 0};
    sscm_bw_reserve(&w, (size_t)n * 8u + 256u);
    if (w.err) return SSCM_ENOMEM;

    uint32_t d[256];
    for (int64_t i0 = 0; i0 < n; i0 += 256) {
        int cnt = (int)(n - i0 < 256 ? n - i0 : 256);
        uint32_t mn = a[i0], mx = a[i0];
        for (int i = 1; i < cnt; i++) {
            uint32_t v = a[i0 + i];
            if (v < mn) mn = v;
            if (v > mx) mx = v;
        }
        if (mn == 0u) {
            sscm_put_bits(&w, 0ULL, 1u);
        } else {
            unsigned bmn = (unsigned)sscm_bw32(mn);
            sscm_put_bits(&w, 1ULL, 1u);
            sscm_put_bits(&w, (uint64_t)(bmn - 1u), 5u);
            sscm_put_bits(&w, (uint64_t)mn, bmn);
        }
        uint32_t max_d = mx - mn;
        if (max_d == 0u) {
            sscm_put_bits(&w, 0ULL, 6u);
            continue;
        }
        for (int i = 0; i < cnt; i++) d[i] = a[i0 + i] - mn;

        unsigned fb = (unsigned)sscm_bw32(max_d);
        uint64_t best_bits = (uint64_t)cnt * (uint64_t)fb;
        unsigned best_mode = fb; /* 1..32 = FOR-fb */

        /* Evaluate Rice-k for k in 0..22 whenever max quotient <= 65536 */
        int k_lo = 0;
        if (max_d > 65536u) {
            k_lo = sscm_bw32((max_d - 1u) >> 16);
            if ((max_d >> k_lo) > 65536u) k_lo++;
        }
        for (int k = k_lo; k <= 22 && k <= (int)fb; k++) {
            uint64_t qsum = 0ULL;
            for (int i = 0; i < cnt; i++) qsum += (uint64_t)(d[i] >> k) + 1ULL;
            uint64_t rbits = (uint64_t)cnt * (uint64_t)k + qsum;
            if (rbits < best_bits) {
                best_bits = rbits;
                best_mode = (unsigned)(33 + k);
            }
        }

        sscm_put_bits(&w, (uint64_t)best_mode, 6u);
        if (best_mode <= 32u) {
            unsigned b = best_mode;
            for (int i = 0; i < cnt; i++) sscm_put_bits(&w, (uint64_t)d[i], b);
        } else {
            unsigned k = best_mode - 33u;
            if (k > 0u) {
                uint32_t kmask = (1u << k) - 1u;
                for (int i = 0; i < cnt; i++) sscm_put_bits(&w, (uint64_t)(d[i] & kmask), k);
            }
            for (int i = 0; i < cnt; i++) {
                uint32_t q = d[i] >> k;
                sscm_put_zeros(&w, (uint64_t)q);
                sscm_put_bits(&w, 1ULL, 1u);
            }
        }
        if (w.err) {
            free(w.buf);
            return SSCM_ENOMEM;
        }
    }

    unsigned pad = (unsigned)((8u - (w.pos & 7u)) & 7u);
    if (pad) sscm_put_zeros(&w, pad);
    if (w.err) {
        free(w.buf);
        return SSCM_ENOMEM;
    }
    *out_buf = w.buf;
    *out_len = w.pos >> 3;
    return SSCM_OK;
}

/* ---------------------------------------------------------------- 2codec-lean tile position & value encoders */

static inline void sscm_put_sef64(sscm_bw_t *w, const uint32_t *seq, uint32_t k, uint32_t U) {
    if (k == 0u || k >= U) return;
    uint32_t Z = U - k;
    int l = sscm_sef_l(k, U);
    uint32_t max_hq = (uint32_t)((uint64_t)Z >> l);
    if (l > 0) {
        uint32_t lmask = (uint32_t)sscm_lowmask((unsigned)l);
        for (uint32_t i = 0; i < k; i++) {
            sscm_put_bits(w, (uint64_t)((seq[i] - i) & lmask), (unsigned)l);
        }
    }
    if (max_hq == 0u) return;
    uint32_t ncp = (k - 1u) >> 6;
    unsigned pcw = (k > 64u) ? (unsigned)sscm_bw32(max_hq) : 0u;
    if (k > 64u && pcw > 0u) {
        for (uint32_t c = 0; c < ncp; c++) {
            uint32_t idx = 64u * (c + 1u);
            sscm_put_bits(w, (uint64_t)((seq[idx] - idx) >> l), pcw);
        }
    }
    uint64_t hlen = (uint64_t)k + (uint64_t)max_hq;
    uint64_t cur = 0ULL;
    for (uint32_t i = 0; i < k; i++) {
        uint64_t target = (uint64_t)((seq[i] - i) >> l) + (uint64_t)i;
        sscm_put_zeros(w, target - cur);
        sscm_put_bits(w, 1ULL, 1u);
        cur = target + 1ULL;
    }
    if (cur < hlen) sscm_put_zeros(w, hlen - cur);
}

static inline uint64_t sscm_bitmap64_bits(uint32_t m, uint32_t U) {
    uint64_t cp = (m > 64u && U > 1024u) ? (uint64_t)((m - 1u) >> 6) * (uint64_t)sscm_bw32(U - 1u) : 0ULL;
    return cp + (uint64_t)U;
}

static inline void sscm_put_bitmap64(sscm_bw_t *w, const uint32_t *ids, uint32_t m, uint32_t U) {
    if (m > 64u && U > 1024u) {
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
    uint64_t cp = (m > 64u) ? (uint64_t)((m - 1u) >> 6) * (uint64_t)sscm_bw32(U - 1u) : 0ULL;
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
    sscm_put_sef64(w, abs_buf, z, U);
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

static inline void sscm_plan_vblock(const uint32_t *vals, uint32_t m, sscm_vplan *out) {
    /* Fast register pre-scan: skips histogram zeroing completely when all entries are 1! */
    uint32_t or_m1 = 0u, max_v = 1u;
    for (uint32_t i = 0; i < m; i++) {
        uint32_t v = vals[i];
        or_m1 |= (v - 1u);
        if (v > max_v) max_v = v;
    }
    if (or_m1 == 0u) {
        memset(out, 0, sizeof(*out));
        out->all_ones = 1;
        out->vmax_base = 1u;
        out->bits = 1ULL;
        return;
    }

    uint32_t hist[193];
    memset(hist, 0, sizeof(hist));
    for (uint32_t i = 0; i < m; i++) {
        uint32_t v = vals[i];
        if (v <= 192u) hist[v]++;
    }
    uint32_t pref[193];
    pref[0] = 0u;
    for (int v = 1; v <= 192; v++) pref[v] = pref[v - 1] + hist[v];

    uint32_t top_pref[65];
    if (max_v > 192u) {
        uint32_t top_bkt[64];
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

    const unsigned idx_w = (m > 1u) ? (unsigned)sscm_bw32(m - 1u) : 0u;
    const uint32_t ncp = (m - 1u) >> 6;
    unsigned k_max = (unsigned)sscm_bw32(max_v - 1u);
    if (k_max > (unsigned)SSCM_MAX_K) k_max = (unsigned)SSCM_MAX_K;

    uint64_t best_bits = ~0ULL;
    sscm_vplan best;
    memset(&best, 0, sizeof(best));

    for (unsigned k = 0u; k <= k_max; k++) {
        uint32_t step = 1u << k;
        uint64_t hdr_bits = (k <= 6u) ? 7ULL : 11ULL;
        for (unsigned np_u = 0u; np_u <= 2u; np_u++) {
            uint64_t vmax_base64 = (uint64_t)(np_u + 1u) << k;
            uint32_t vmax_base = (uint32_t)vmax_base64;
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
            uint32_t n_ovf = m - in_base;
            uint32_t q1_cnt = in_base - cnt_q0; /* entries in base with q >= 1 */

            if (np_u == 2u && q1_cnt == 0u) continue; /* `np_u == 0` strictly dominates when `q1_cnt == 0` */

            uint64_t bits = hdr_bits + (uint64_t)k * (uint64_t)m;
            if (np_u == 1u) {
                bits += (uint64_t)m;
            } else if (np_u == 2u) {
                unsigned qcw = (m > 64u) ? (unsigned)sscm_bw32(q1_cnt) : 0u;
                bits += (uint64_t)idx_w + (uint64_t)m + (uint64_t)ncp * (uint64_t)qcw + (uint64_t)q1_cnt;
            }

            unsigned val_w = 0u, vw_code = 0u, ovf_mode = 0u;
            if (n_ovf > 0u) {
                uint32_t max_ext = max_v - vmax_base - 1u;
                unsigned raw_vw = (unsigned)sscm_bw32(max_ext);
                val_w = (raw_vw >= 31u) ? 32u : raw_vw;
                vw_code = (val_w == 32u) ? 31u : val_w;
                uint64_t ovf0 = 1ULL + (uint64_t)idx_w + 5ULL + (uint64_t)n_ovf * (uint64_t)(idx_w + val_w);
                unsigned ovf_cw = (m > 64u) ? (unsigned)sscm_bw32(n_ovf) : 0u;
                uint64_t ovf1 = 1ULL + (uint64_t)idx_w + 5ULL + (uint64_t)m +
                                (uint64_t)ncp * (uint64_t)ovf_cw + (uint64_t)n_ovf * (uint64_t)val_w;
                if (ovf1 <= ovf0) {
                    ovf_mode = 1u;
                    bits += ovf1;
                } else {
                    ovf_mode = 0u;
                    bits += ovf0;
                }
            }

            if (bits < best_bits) {
                best_bits = bits;
                best.all_ones = 0;
                best.k = (uint8_t)k;
                best.np_u = (uint8_t)np_u;
                best.has_ovf = (uint8_t)(n_ovf > 0u);
                best.ovf_mode = (uint8_t)ovf_mode;
                best.idx_w = (uint8_t)idx_w;
                best.val_w = (uint8_t)val_w;
                best.vw_code = (uint8_t)vw_code;
                best.q1_cnt = q1_cnt;
                best.n_ovf = n_ovf;
                best.vmax_base = vmax_base;
                best.bits = bits;
            }
        }
    }
    *out = best;
}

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

/* ---------------------------------------------------------------- Single-row 2codec-lean record encoder */

typedef struct {
    uint8_t tag;           /* SSCM_TAG_{BITMAP64=0, SEF64=1, ABSEF64=2} */
    uint32_t m;
    uint32_t i0;
    uint64_t pos_bits;
    sscm_vplan vp;
    uint64_t Ls;
} sscm_tile_plan;

/* Encode one row whose nonzeros `kv[0..nnz)` are strictly sorted by ascending stored column ID
   (`col = kv[i] >> 32`, `val = kv[i] & 0xFFFFFFFF >= 1`). Appends byte-aligned record to `w`
   and sets `*out_rec_bytes`. */
static int sscm_encode_row_from_sorted_st(
    const sscm_layout *L,
    const uint64_t *kv, uint32_t nnz,
    sscm_bw_t *w,
    uint32_t *ids_buf,   /* [>= nnz] */
    uint32_t *vals_buf,  /* [>= nnz] */
    uint32_t *tmp_u32,   /* [>= nnz] (only used by Absent-SEF when 2*m > U -> z = U - m < m <= nnz) */
    sscm_enc_stats *st,
    uint32_t *out_rec_bytes
) {
    if (nnz == 0u) {
        *out_rec_bytes = 0u;
        return SSCM_OK;
    }
    const int S = L->n_tile_cols;
    if (S <= 0) return SSCM_EINVAL;

    size_t start_bit = w->pos;
    uint64_t tile_mask = 0ULL;
    sscm_tile_plan sp[SSCM_MAX_TILE_COLS];

    /* Unpack kv into local tile IDs and values */
    uint32_t cur = 0u;
    for (int s = 0; s < S && cur < nnz; s++) {
        uint32_t glo = (uint32_t)L->tile_col_cuts[s];
        uint32_t ghi = (uint32_t)L->tile_col_cuts[s + 1];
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
        if (s < L->ndense) {
            P->tag = SSCM_TAG_BITMAP64;
            P->pos_bits = bmb;
        } else if (2ULL * (uint64_t)m <= (uint64_t)U) {
            uint64_t sb = sscm_sef_bits(m, U);
            if (sb < bmb) {
                P->tag = SSCM_TAG_SEF64;
                P->pos_bits = sb;
            } else {
                P->tag = SSCM_TAG_BITMAP64;
                P->pos_bits = bmb;
            }
        } else {
            uint64_t ab = sscm_absef64_bits(m, U);
            if (ab * (uint64_t)SSCM_ABSEF_GUARD_NUM <= bmb * (uint64_t)SSCM_ABSEF_GUARD_DEN) {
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

    /* 1. Emit `tile_mask` (`S` bits) + packed `n_sp`-bit `tag_word` + `(m_s - 1, L_s)` Zone-0 directory */
    sscm_put_bits(w, tile_mask, (unsigned)S);
    if (st) st->tab_mask += (uint64_t)S;

    uint64_t tag_word = 0ULL;
    unsigned n_sp = 0u;
    for (uint64_t mk = tile_mask; mk; mk &= mk - 1ULL) {
        int s = ctz64(mk);
        if (s >= L->ndense) {
            if (sp[s].tag != SSCM_TAG_BITMAP64) tag_word |= 1ULL << n_sp;
            n_sp++;
        }
    }
    if (n_sp) sscm_put_bits(w, tag_word, n_sp);

    for (uint64_t mk = tile_mask; mk; mk &= mk - 1ULL) {
        int s = ctz64(mk);
        const sscm_tile_plan *P = &sp[s];
        if (L->wm[s] > 0u) sscm_put_bits(w, (uint64_t)(P->m - 1u), L->wm[s]);
        sscm_put_bits(w, P->Ls, L->wl[s]);
        if (st) {
            st->tab_m[s] += L->wm[s];
            if (s >= L->ndense) st->tab_tag[s] += 1ULL;
            st->tab_L[s] += L->wl[s];
            st->tile_col_nnz[s] += P->m;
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
    for (uint64_t mk = tile_mask; mk; mk &= mk - 1ULL) {
        int s = ctz64(mk);
        const sscm_tile_plan *P = &sp[s];
        uint32_t U = (uint32_t)(L->tile_col_cuts[s + 1] - L->tile_col_cuts[s]);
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
    uint32_t *out_cell_nnz;
    uint64_t *out_cell_tot;
    atomic_i32 err;
} sscm_enc_csr_ctx;

static void sscm_enc_csr_item(void *vctx, int64_t blk, sscm_scratch *sc) {
    sscm_enc_csr_ctx *ctx = (sscm_enc_csr_ctx *)vctx;
    if (atomic_get32(&ctx->err)) return;
    const sscm_layout *L = ctx->L;
    const int32_t G = L->G;
    const int64_t r0 = blk * ctx->block_rows;
    const int64_t r1 = (r0 + ctx->block_rows < ctx->nrows) ? (r0 + ctx->block_rows) : ctx->nrows;

    sscm_bw_t w = {NULL, 0u, 0u, 0};
    sscm_bw_reserve(&w, 32768u);
    size_t row_cap = (size_t)(G > 0 && G < 4096 ? G : 4096);
    if (row_cap < 256u) row_cap = 256u;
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
            ctx->out_cell_nnz[ro] = 0u;
            ctx->out_cell_tot[ro] = 0ULL;
            continue;
        }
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
            ctx->out_cell_nnz[ro] = 0u;
            ctx->out_cell_tot[ro] = 0ULL;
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
        ctx->out_cell_nnz[ro] = m;
        ctx->out_cell_tot[ro] = rtot;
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
    for (int s = 0; s < SSCM_MAX_TILE_COLS; s++) {
        dst->tab_m[s] += src->tab_m[s];
        dst->tab_tag[s] += src->tab_tag[s];
        dst->tab_L[s] += src->tab_L[s];
        dst->pos_bits[s] += src->pos_bits[s];
        dst->val_bits[s] += src->val_bits[s];
        dst->tile_col_nnz[s] += src->tile_col_nnz[s];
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
    int64_t n_tile_rows;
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
    uint32_t *out_cell_nnz;
    uint64_t *out_cell_tot;
    atomic_i32 err;
} sscm_enc_csr_sr_ctx;

static void sscm_enc_csr_sr_item(void *vctx, int64_t blk, sscm_scratch *sc) {
    sscm_enc_csr_sr_ctx *ctx = (sscm_enc_csr_sr_ctx *)vctx;
    if (atomic_get32(&ctx->err)) return;
    const sscm_layout *L = ctx->L;
    const sscm_layout *Lp = &ctx->Lp;
    const unsigned tr_shift = L->tile_row_shift;
    const int64_t B = (int64_t)1 << tr_shift;
    const int32_t G = L->G;
    const int64_t ps0 = blk * ctx->block_phys;
    const int64_t ps1 = (ps0 + ctx->block_phys < ctx->n_tile_rows) ? (ps0 + ctx->block_phys) : ctx->n_tile_rows;

    sscm_bw_t w = {NULL, 0u, 0u, 0};
    sscm_bw_reserve(&w, 32768u);
    size_t row_cap = 4096u;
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
        int64_t ro_base = ps << tr_shift;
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
            ctx->out_cell_nnz[ps] = 0u;
            ctx->out_cell_tot[ps] = 0ULL;
            continue;
        }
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
                uint32_t pcol = (st_col << tr_shift) | (uint32_t)lr;
                kv[m++] = ((uint64_t)pcol << 32) | (uint64_t)v;
            }
        }
        if (m == 0u) {
            ctx->out_row_len[ps] = 0u;
            ctx->out_cell_nnz[ps] = 0u;
            ctx->out_cell_tot[ps] = 0ULL;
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
        ctx->out_cell_nnz[ps] = m;
        ctx->out_cell_tot[ps] = rtot;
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
    uint32_t *out_cell_nnz,
    uint64_t *out_cell_tot,
    sscm_enc_stats *out_stats
) {
    *out_payload = NULL;
    *out_payload_len = 0u;
    if (nrows < 0 || nnz_cap < 0) return SSCM_EINVAL;
    const unsigned tr_shift = L->tile_row_shift;
    const int64_t n_tile_rows = sscm_calc_n_tile_rows(nrows, tr_shift);
    if (nrows == 0 || L->n_tile_cols == 0) {
        if (n_tile_rows > 0) {
            memset(out_row_len, 0, sizeof(uint32_t) * (size_t)n_tile_rows);
            memset(out_cell_nnz, 0, sizeof(uint32_t) * (size_t)n_tile_rows);
            memset(out_cell_tot, 0, sizeof(uint64_t) * (size_t)n_tile_rows);
        }
        return SSCM_OK;
    }

    int nt = nthreads < 1 ? 1 : (nthreads > SSCM_MAXT ? SSCM_MAXT : nthreads);
    int64_t block_phys = 512;
    if (n_tile_rows / block_phys < (int64_t)nt * 2) {
        block_phys = n_tile_rows / ((int64_t)nt * 4);
        if (block_phys < 16) block_phys = 16;
    }
    int64_t n_blocks = (n_tile_rows + block_phys - 1) / block_phys;

    sscm_enc_csr_sr_ctx ctx;
    memset(&ctx, 0, sizeof(ctx));
    ctx.L = L;
    ctx.Lp = *L;
    ctx.Lp.tile_row_shift = 0u;
    for (int i = 0; i <= L->n_tile_cols; i++) ctx.Lp.tile_col_cuts[i] = L->tile_col_cuts[i] << tr_shift;
    ctx.nrows = nrows;
    ctx.n_tile_rows = n_tile_rows;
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
    ctx.out_cell_nnz = out_cell_nnz;
    ctx.out_cell_tot = out_cell_tot;
    ctx.chunk_bufs = (uint8_t **)calloc((size_t)n_blocks, sizeof(uint8_t *));
    ctx.chunk_lens = (size_t *)calloc((size_t)n_blocks, sizeof(size_t));
    if (out_stats) ctx.chunk_stats = (sscm_enc_stats *)calloc((size_t)n_blocks, sizeof(sscm_enc_stats));
    if (!ctx.chunk_bufs || !ctx.chunk_lens || (out_stats && !ctx.chunk_stats)) {
        free(ctx.chunk_bufs);
        free(ctx.chunk_lens);
        free(ctx.chunk_stats);
        return SSCM_ENOMEM;
    }

    int rc = sscm_parallel_for(n_blocks, nt, sscm_enc_csr_sr_item, &ctx, NULL);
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

static int sscm_encode_csr_payload(
    const sscm_layout *L,
    int64_t nrows, int64_t nnz_cap,
    const void *indptr, int indptr_i64,
    const void *indices, int indices_i64,
    const void *data, int data_kind,
    const int64_t *src_rows,
    int nthreads,
    uint8_t **out_payload, size_t *out_payload_len,
    uint32_t *out_row_len,
    uint32_t *out_cell_nnz,
    uint64_t *out_cell_tot,
    sscm_enc_stats *out_stats
) {
    if (L->tile_row_shift > 0u) {
        return sscm_encode_csr_payload_tr(
            L, nrows, nnz_cap, indptr, indptr_i64, indices, indices_i64, data, data_kind,
            src_rows, nthreads, out_payload, out_payload_len, out_row_len, out_cell_nnz, out_cell_tot, out_stats
        );
    }
    *out_payload = NULL;
    *out_payload_len = 0u;
    if (nrows < 0 || nnz_cap < 0) return SSCM_EINVAL;
    if (nrows == 0 || L->n_tile_cols == 0) {
        if (nrows > 0) {
            memset(out_row_len, 0, sizeof(uint32_t) * (size_t)nrows);
            memset(out_cell_nnz, 0, sizeof(uint32_t) * (size_t)nrows);
            memset(out_cell_tot, 0, sizeof(uint64_t) * (size_t)nrows);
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

    sscm_enc_csr_ctx ctx;
    memset(&ctx, 0, sizeof(ctx));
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
    ctx.out_cell_nnz = out_cell_nnz;
    ctx.out_cell_tot = out_cell_tot;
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

static void sscm_write_stream_header(
    uint8_t *hdr, const uint8_t magic[8], uint8_t S, uint8_t ndense, uint8_t flags,
    uint64_t n_rows, uint64_t n_cols, uint64_t total_nnz,
    const uint8_t *payload, uint64_t payload_bytes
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
    hdr[14] = ndense;
    hdr[15] = flags;
    store_u64_le(hdr + 16, n_rows);
    store_u64_le(hdr + 24, n_cols);
    store_u64_le(hdr + 32, total_nnz);
    store_u64_le(hdr + 40, payload_bytes);
    uint64_t p_xxh = sscm_xxh64(payload, (size_t)payload_bytes, 0ULL);
    store_u64_le(hdr + 48, p_xxh);
    uint64_t h_xxh = sscm_xxh64(hdr, 56u, 0ULL);
    store_u64_le(hdr + 56, h_xxh);
}

/* Allocate a framed `SSCMDAT\x01` buffer (`64 + sum(chunk_lens) + SSCM_PAD` bytes, with `SSCM_PAD` zeroed)
   from `n_chunks` payload buffers. Note: `*out_framed_len` reports `64 + payload_bytes` (the logical stream
   byte length for disk I/O), while the buffer itself has `+ SSCM_PAD` trailing zero bytes allocated! */
static int sscm_frame_data_chunks(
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

    uint8_t flags = L->pos_mode ? SSCM_FLAG_POS_MODE : 0u;
    if (L->tile_row_shift > 0u && n_rows > 0ULL && total_nnz > 0ULL) flags |= SSCM_FLAG_ROW_TILES;
    sscm_write_stream_header(buf, SSCM_MAGIC_DATA, (uint8_t)L->n_tile_cols, (uint8_t)L->ndense, flags,
                             n_rows, (uint64_t)L->G, total_nnz, buf + SSCM_HEADER_BYTES, (uint64_t)payload_bytes);
    *out_buf = buf;
    *out_framed_len = SSCM_HEADER_BYTES + payload_bytes;
    return SSCM_OK;
}

/* Build complete `SSCMAUX\x01` byte stream (`64 + 480 + sum(sec_len[0..5])` bytes). */
static int sscm_build_aux(
    const sscm_layout *L,
    int64_t N, uint64_t total_nnz,
    const uint32_t *row_byte_len,   /* [n_tile_rows] */
    const uint32_t *cell_nnz,       /* [n_tile_rows] */
    const uint64_t *cell_total,     /* [n_tile_rows] */
    const uint64_t *gene_nnz_st,    /* [G] */
    const int64_t *row_order,       /* [N] or NULL */
    uint8_t **out_aux, size_t *out_aux_len
) {
    *out_aux = NULL;
    *out_aux_len = 0u;
    const int32_t G = L->G;
    const unsigned tr_shift = (L->tile_row_shift > 0u && N > 0 && total_nnz > 0ULL) ? L->tile_row_shift : 0u;
    const int64_t n_tile_rows = sscm_calc_n_tile_rows(N, tr_shift);

    uint8_t *sec_buf[6] = {NULL, NULL, NULL, NULL, NULL, NULL};
    size_t sec_len[6] = {0, 0, 0, 0, 0, 0};
    uint32_t *tmp = NULL;
    size_t max_ng = (size_t)(n_tile_rows > G ? n_tile_rows : G);
    if ((size_t)N > max_ng) max_ng = (size_t)N;
    if (max_ng == 0u) max_ng = 1u;
    tmp = (uint32_t *)malloc(sizeof(uint32_t) * max_ng);
    if (!tmp) return SSCM_ENOMEM;

    int rc = SSCM_OK;
    uint8_t flags = 0u;
    if (L->pos_mode) flags |= SSCM_FLAG_POS_MODE;
    if (L->gene_nnz_exact) flags |= SSCM_FLAG_GENE_NNZ_EXACT;
    if (tr_shift > 0u) flags |= SSCM_FLAG_ROW_TILES;

    if (total_nnz == 0ULL && L->tile_row_shift > 0u) {
        /* All-zero store (`tr_shift == 0`, `n_tile_rows == N`): pack `N` zeros safely */
        if (n_tile_rows > 0) memset(tmp, 0, sizeof(uint32_t) * (size_t)n_tile_rows);
        for (int sec = 0; sec < 3; sec++) {
            rc = sscm_pack_u32(tmp, n_tile_rows, &sec_buf[sec], &sec_len[sec]);
            if (rc != SSCM_OK) goto fail;
        }
    } else {
        /* Sec 0: row_byte_len (`[n_tile_rows]`) */
        rc = sscm_pack_u32(row_byte_len, n_tile_rows, &sec_buf[0], &sec_len[0]);
        if (rc != SSCM_OK) goto fail;

        /* Sec 1: cell_nnz (`[n_tile_rows]`) */
        rc = sscm_pack_u32(cell_nnz, n_tile_rows, &sec_buf[1], &sec_len[1]);
        if (rc != SSCM_OK) goto fail;

        /* Sec 2: cell_excess = cell_total - cell_nnz (`[n_tile_rows]`) */
        int exc_u64 = 0;
        for (int64_t r = 0; r < n_tile_rows; r++) {
            if (cell_total[r] < (uint64_t)cell_nnz[r]) { rc = SSCM_EINVAL; goto fail; }
            uint64_t ex = cell_total[r] - (uint64_t)cell_nnz[r];
            if (ex > 0xFFFFFFFFULL) { exc_u64 = 1; break; }
            tmp[r] = (uint32_t)ex;
        }
        if (exc_u64) {
            flags |= SSCM_FLAG_CELL_EXC_U64;
            sec_len[2] = (size_t)n_tile_rows * 8u;
            sec_buf[2] = (uint8_t *)malloc(sec_len[2] > 0u ? sec_len[2] : 1u);
            if (!sec_buf[2]) { rc = SSCM_ENOMEM; goto fail; }
            for (int64_t r = 0; r < n_tile_rows; r++) {
                store_u64_le(sec_buf[2] + (size_t)r * 8u, cell_total[r] - (uint64_t)cell_nnz[r]);
            }
        } else {
            rc = sscm_pack_u32(tmp, n_tile_rows, &sec_buf[2], &sec_len[2]);
            if (rc != SSCM_OK) goto fail;
        }
    }

    /* Sec 3: gene_nnz_st */
    int gnnz_u64 = 0;
    for (int32_t g = 0; g < G; g++) {
        if (gene_nnz_st[g] > 0xFFFFFFFFULL) { gnnz_u64 = 1; break; }
        tmp[g] = (uint32_t)gene_nnz_st[g];
    }
    if (gnnz_u64) {
        flags |= SSCM_FLAG_GENE_NNZ_U64;
        sec_len[3] = (size_t)G * 8u;
        sec_buf[3] = (uint8_t *)malloc(sec_len[3] > 0u ? sec_len[3] : 1u);
        if (!sec_buf[3]) { rc = SSCM_ENOMEM; goto fail; }
        for (int32_t g = 0; g < G; g++) store_u64_le(sec_buf[3] + (size_t)g * 8u, gene_nnz_st[g]);
    } else {
        rc = sscm_pack_u32(tmp, G, &sec_buf[3], &sec_len[3]);
        if (rc != SSCM_OK) goto fail;
    }

    /* Sec 4: src_of_stored */
    for (int32_t g = 0; g < G; g++) tmp[g] = (uint32_t)L->src_of_stored[g];
    rc = sscm_pack_u32(tmp, G, &sec_buf[4], &sec_len[4]);
    if (rc != SSCM_OK) goto fail;

    /* Sec 5: optional row_order */
    if (row_order) {
        flags |= SSCM_FLAG_HAS_ROW_ORDER;
        if ((uint64_t)N > 0xFFFFFFFFULL) {
            flags |= SSCM_FLAG_ROW_ORDER_U64;
            sec_len[5] = (size_t)N * 8u;
            sec_buf[5] = (uint8_t *)malloc(sec_len[5] > 0u ? sec_len[5] : 1u);
            if (!sec_buf[5]) { rc = SSCM_ENOMEM; goto fail; }
            for (int64_t r = 0; r < N; r++) store_u64_le(sec_buf[5] + (size_t)r * 8u, (uint64_t)row_order[r]);
        } else {
            for (int64_t r = 0; r < N; r++) tmp[r] = (uint32_t)row_order[r];
            rc = sscm_pack_u32(tmp, N, &sec_buf[5], &sec_len[5]);
            if (rc != SSCM_OK) goto fail;
        }
    }

    size_t payload_bytes = SSCM_AUX_TABLE_BYTES;
    for (int i = 0; i < 6; i++) payload_bytes += sec_len[i];
    size_t total_aux = SSCM_HEADER_BYTES + payload_bytes;
    uint8_t *aux = (uint8_t *)calloc(total_aux, 1u);
    if (!aux) { rc = SSCM_ENOMEM; goto fail; }

    /* Populate 480-byte fixed layout table at `aux + 64` */
    uint8_t *atab = aux + SSCM_HEADER_BYTES;
    store_u32_le(atab + 0, (uint32_t)L->RG);
    store_u32_le(atab + 4, (uint32_t)L->band);
    store_u32_le(atab + 8, L->max_value);
    store_u32_le(atab + 12, (uint32_t)tr_shift);
    for (int i = 0; i <= L->n_tile_cols; i++) store_u32_le(atab + 16 + 4 * i, (uint32_t)L->tile_col_cuts[i]);
    for (int s = 0; s < L->n_tile_cols; s++) {
        atab[276 + s] = L->wm[s];
        atab[340 + s] = L->wl[s];
    }
    store_u32_le(atab + 404, 0u);
    size_t cur_off = SSCM_AUX_SEC_OFFSET;
    for (int i = 0; i < 6; i++) {
        store_u64_le(atab + 408 + 8 * i, (uint64_t)sec_len[i]);
        if (sec_len[i] > 0u) {
            memcpy(aux + cur_off, sec_buf[i], sec_len[i]);
            cur_off += sec_len[i];
        }
    }

    sscm_write_stream_header(aux, SSCM_MAGIC_AUX, (uint8_t)L->n_tile_cols, (uint8_t)L->ndense, flags,
                             (uint64_t)N, (uint64_t)G, total_nnz, aux + SSCM_HEADER_BYTES, (uint64_t)payload_bytes);

    for (int i = 0; i < 6; i++) free(sec_buf[i]);
    free(tmp);
    *out_aux = aux;
    *out_aux_len = total_aux;
    return SSCM_OK;

fail:
    for (int i = 0; i < 6; i++) free(sec_buf[i]);
    free(tmp);
    return rc;
}

/* ---------------------------------------------------------------- Parallel record gather & Store->Store transcoder */

typedef struct {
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
        uint64_t sb0 = ctx->src_off[sr];
        uint64_t slen = ctx->src_off[sr + 1] - sb0;
        if (slen > 0ULL) memcpy(ctx->dst_data + ctx->dst_off[ro], ctx->src_data + sb0, (size_t)slen);
        if (sscm_job_stop_often(sc)) return;
    }
}

static int sscm_shuffle_copy(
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
    sscm_shuffle_ctx ctx = {src_data, src_off, src_rows, dst_data, dst_off, n_out_rows, block_rows};
    return sscm_parallel_for(n_blocks, nt, sscm_shuffle_item, &ctx, NULL);
}

/* Pass-1 compressed subset scanner (`X[rows, cols].copy()`): scans selected stored rows & columns of `St`
   to compute exact `gene_nnz_old_st[OldG]`, `gene_sum_old_st[OldG]`, and `max_value` without CSR materialization. */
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
    uint32_t *slot_max;
    uint64_t *shared_gnnz;
    uint64_t *shared_gsum;
} sscm_scan_sub_ctx;

static void sscm_scan_sub_item(void *vctx, int64_t blk, sscm_scratch *sc) {
    sscm_scan_sub_ctx *ctx = (sscm_scan_sub_ctx *)vctx;
    const sscm_store *St = ctx->St;
    const int32_t G = St->L.G;
    const int slot = sc->slot;
    uint64_t *gnnz = (ctx->use_slot_hist && slot < ctx->n_slots) ? (ctx->slot_gnnz + (size_t)slot * (size_t)G) : NULL;
    uint64_t *gsum = (ctx->use_slot_hist && slot < ctx->n_slots) ? (ctx->slot_gsum + (size_t)slot * (size_t)G) : NULL;
    uint32_t lmax = 0u;

    int64_t r0 = blk * ctx->block_rows;
    int64_t r1 = (r0 + ctx->block_rows < ctx->n_out_rows) ? (r0 + ctx->block_rows) : ctx->n_out_rows;

    for (int64_t ro = r0; ro < r1; ro++) {
        int64_t sr = ctx->st_rows ? ctx->st_rows[ro] : (St->stored_of_row ? St->stored_of_row[ro] : ro);
        sscm_rec R;
        const uint8_t *buf = sscm_rec_open_mask(St, sr, ctx->want_mask, &R);
        uint64_t mk = R.tile_mask & ctx->want_mask;
        for (; mk; mk &= mk - 1ULL) {
            int s = ctz64(mk);
            uint32_t glo = (uint32_t)St->L.tile_col_cuts[s];
            uint32_t U = sscm_tile_cols(St, s);
            uint32_t m = sscm_tile(buf, &R, s, U, sc->ids, sc->vals, sc, NULL);
            for (uint32_t j = 0; j < m; j++) {
                uint32_t sid = glo + sc->ids[j];
                if (ctx->keep_col && !ctx->keep_col[sid]) continue;
                uint32_t v = sc->vals[j];
                if (v > lmax) lmax = v;
                if (gnnz) {
                    gnnz[sid]++;
                    gsum[sid] += v;
                } else {
                    atomic_add64((atomic_i64 *)&ctx->shared_gnnz[sid], 1);
                    atomic_add64((atomic_i64 *)&ctx->shared_gsum[sid], (int64_t)v);
                }
            }
        }
        if (sscm_job_stop_often(sc)) break;
    }
    if (slot < ctx->n_slots && lmax > ctx->slot_max[slot]) ctx->slot_max[slot] = lmax;
}

static void sscm_scan_sub_sr_item(void *vctx, int64_t blk, sscm_scratch *sc) {
    sscm_scan_sub_ctx *ctx = (sscm_scan_sub_ctx *)vctx;
    const sscm_store *St = ctx->St;
    const unsigned tr_shift = St->L.tile_row_shift;
    const int32_t G = St->L.G;
    const int slot = sc->slot;
    uint64_t *gnnz = (ctx->use_slot_hist && slot < ctx->n_slots) ? (ctx->slot_gnnz + (size_t)slot * (size_t)G) : NULL;
    uint64_t *gsum = (ctx->use_slot_hist && slot < ctx->n_slots) ? (ctx->slot_gsum + (size_t)slot * (size_t)G) : NULL;
    uint32_t lmax = 0u;

    int64_t r0 = blk * ctx->block_rows;
    int64_t r1 = (r0 + ctx->block_rows < ctx->n_out_rows) ? (r0 + ctx->block_rows) : ctx->n_out_rows;

    if (!ctx->st_rows) {
        /* Full-store scan: `r0..r1` indexes physical Tile Rows `0..St->n_tile_rows` directly! */
        for (int64_t ps = r0; ps < r1; ps++) {
            sscm_rec R;
            const uint8_t *buf = sscm_rec_open_tr(St, ps, ctx->want_mask, &R);
            uint64_t mk = R.tile_mask & ctx->want_mask;
            for (; mk; mk &= mk - 1ULL) {
                int s = ctz64(mk);
                uint32_t glo = (uint32_t)St->L.tile_col_cuts[s];
                uint32_t U = sscm_tile_cols(St, s) << tr_shift;
                uint32_t m = sscm_tile(buf, &R, s, U, sc->ids, sc->vals, sc, NULL);
                for (uint32_t j = 0; j < m; j++) {
                    uint32_t sid = glo + (sc->ids[j] >> tr_shift);
                    if (ctx->keep_col && !ctx->keep_col[sid]) continue;
                    uint32_t v = sc->vals[j];
                    if (v > lmax) lmax = v;
                    if (gnnz) {
                        gnnz[sid]++;
                        gsum[sid] += v;
                    } else {
                        atomic_add64((atomic_i64 *)&ctx->shared_gnnz[sid], 1);
                        atomic_add64((atomic_i64 *)&ctx->shared_gsum[sid], (int64_t)v);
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
            int share = (ro + 1 < r1) && ((ctx->st_rows[ro + 1] >> tr_shift) == (sr >> tr_shift));
            const int32_t *sids = NULL;
            const uint32_t *vals = NULL;
            uint32_t m = 0u;
            if (sscm_tr_get_row(&cache, St, sr, ctx->want_mask, 1, share, sc, &sids, &vals, &m) != SSCM_OK) break;
            for (uint32_t j = 0; j < m; j++) {
                uint32_t sid = (uint32_t)sids[j];
                if (ctx->keep_col && !ctx->keep_col[sid]) continue;
                uint32_t v = vals[j];
                if (v > lmax) lmax = v;
                if (gnnz) {
                    gnnz[sid]++;
                    gsum[sid] += v;
                } else {
                    atomic_add64((atomic_i64 *)&ctx->shared_gnnz[sid], 1);
                    atomic_add64((atomic_i64 *)&ctx->shared_gsum[sid], (int64_t)v);
                }
            }
            if (sscm_job_stop_often(sc)) break;
        }
        sscm_tr_cache_free(&cache);
    }
    if (slot < ctx->n_slots && lmax > ctx->slot_max[slot]) ctx->slot_max[slot] = lmax;
}

static int sscm_scan_store_subset(
    const sscm_store *St,
    const int64_t *st_rows, int64_t n_out_rows,
    const uint8_t *keep_col, uint64_t want_mask,
    int nthreads,
    uint64_t *out_gnnz_st, /* [OldG], zero-initialized by caller */
    uint64_t *out_gsum_st, /* [OldG], zero-initialized by caller */
    uint32_t *out_max_val
) {
    *out_max_val = 0u;
    if (n_out_rows <= 0 || St->total_nnz == 0ULL || want_mask == 0ULL) return SSCM_OK;
    const int has_row_tiles = (St->L.tile_row_shift > 0u);
    const int64_t n_iter = (has_row_tiles && !st_rows) ? St->n_tile_rows : n_out_rows;
    int nt = nthreads < 1 ? 1 : (nthreads > SSCM_MAXT ? SSCM_MAXT : nthreads);
    int64_t block_rows = has_row_tiles && !st_rows ? 512 : 1024;
    if (n_iter / block_rows < (int64_t)nt * 2) {
        block_rows = n_iter / ((int64_t)nt * 4);
        if (block_rows < 32) block_rows = 32;
    }
    int64_t n_blocks = (n_iter + block_rows - 1) / block_rows;
    int n_slots = nt + 2;
    int32_t G = St->L.G;
    size_t hist_elems = (size_t)n_slots * (size_t)(G > 0 ? G : 1);
    int use_slot_hist = (G > 0 && hist_elems * sizeof(uint64_t) * 2u <= ((size_t)32 << 20));

    sscm_scan_sub_ctx ctx;
    memset(&ctx, 0, sizeof(ctx));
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
    ctx.slot_max = (uint32_t *)calloc((size_t)n_slots, sizeof(uint32_t));
    if (!ctx.slot_max) return SSCM_ENOMEM;

    if (use_slot_hist) {
        ctx.slot_gnnz = (uint64_t *)calloc(hist_elems, sizeof(uint64_t));
        ctx.slot_gsum = (uint64_t *)calloc(hist_elems, sizeof(uint64_t));
        if (!ctx.slot_gnnz || !ctx.slot_gsum) {
            free(ctx.slot_gnnz);
            free(ctx.slot_gsum);
            free(ctx.slot_max);
            return SSCM_ENOMEM;
        }
    }

    sscm_scratch_spec spec = {sscm_tile_buf_len(St), 0u};
    int rc = sscm_parallel_for(n_blocks, nt, has_row_tiles ? sscm_scan_sub_sr_item : sscm_scan_sub_item, &ctx, &spec);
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
            }
        }
    }
    free(ctx.slot_gnnz);
    free(ctx.slot_gsum);
    free(ctx.slot_max);
    return rc;
}

/* Pass-2 parallel Store->Store transcoder (`sscm_transcode_rows`): re-encodes selected rows & columns
   from `St` directly into `DstL` without intermediate CSR. Supports `new_st_of_old_st` (`-1` drops a column)
   or `col_dup_ptr`/`col_dup_new_st` when duplicate columns are materialized into distinct output columns! */
typedef struct {
    const sscm_store *St;
    const sscm_layout *DstL;
    const int64_t *st_rows;         /* [n_out_rows] or NULL */
    int64_t n_out_rows;
    const int32_t *new_st_of_old;   /* [OldG] -> new stored col (`-1` = drop), or NULL when dup_ptr != NULL */
    const int64_t *dup_ptr;         /* [OldG + 1] or NULL */
    const int32_t *dup_new_st;      /* [dup_ptr[OldG]] new stored col IDs when duplicate cols exist */
    uint64_t want_mask;
    int64_t block_rows;
    uint8_t **chunk_bufs;
    size_t *chunk_lens;
    uint32_t *out_row_len;
    uint32_t *out_cell_nnz;
    uint64_t *out_cell_tot;
    atomic_i32 err;
} sscm_transcode_ctx;

static int sscm_tr_grow_bufs(
    size_t need, size_t *row_cap,
    uint64_t **kv, uint64_t **kv_tmp, uint32_t **ids_buf, uint32_t **vals_buf, uint32_t **tmp_u32
) {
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
    int64_t r0 = blk * ctx->block_rows;
    int64_t r1 = (r0 + ctx->block_rows < ctx->n_out_rows) ? (r0 + ctx->block_rows) : ctx->n_out_rows;

    sscm_bw_t w = {NULL, 0u, 0u, 0};
    sscm_bw_reserve(&w, 32768u);
    size_t row_cap = (size_t)(DstL->G > 0 && DstL->G < 4096 ? DstL->G : 4096);
    if (row_cap < 256u) row_cap = 256u;
    uint64_t *kv = (uint64_t *)malloc(sizeof(uint64_t) * row_cap);
    uint64_t *kv_tmp = (uint64_t *)malloc(sizeof(uint64_t) * row_cap);
    uint32_t *ids_buf = (uint32_t *)malloc(sizeof(uint32_t) * row_cap);
    uint32_t *vals_buf = (uint32_t *)malloc(sizeof(uint32_t) * row_cap);
    uint32_t *tmp_u32 = (uint32_t *)malloc(sizeof(uint32_t) * row_cap);
    if (w.err || !kv || !kv_tmp || !ids_buf || !vals_buf || !tmp_u32) {
        atomic_claim32(&ctx->err, SSCM_ENOMEM);
        goto cleanup;
    }

    for (int64_t ro = r0; ro < r1; ro++) {
        int64_t sr = ctx->st_rows ? ctx->st_rows[ro] : (St->stored_of_row ? St->stored_of_row[ro] : ro);
        sscm_rec R;
        const uint8_t *buf = sscm_rec_open_mask(St, sr, ctx->want_mask, &R);
        uint64_t mk = R.tile_mask & ctx->want_mask;
        if (mk == 0ULL) {
            ctx->out_row_len[ro] = 0u;
            ctx->out_cell_nnz[ro] = 0u;
            ctx->out_cell_tot[ro] = 0ULL;
            continue;
        }
        uint32_t m_out = 0u;
        uint64_t rtot = 0ULL;
        int sorted = 1;
        int32_t prev_nst = -1;

        for (; mk; mk &= mk - 1ULL) {
            int s = ctz64(mk);
            uint32_t glo = (uint32_t)St->L.tile_col_cuts[s];
            uint32_t U = sscm_tile_cols(St, s);
            uint32_t m = sscm_tile(buf, &R, s, U, sc->ids, sc->vals, sc, NULL);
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
                        int32_t nst = ctx->dup_new_st[d];
                        if (nst <= prev_nst) sorted = 0;
                        prev_nst = nst;
                        kv[m_out++] = ((uint64_t)(uint32_t)nst << 32) | (uint64_t)v;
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
                    if (nst <= prev_nst) sorted = 0;
                    prev_nst = nst;
                    kv[m_out++] = ((uint64_t)(uint32_t)nst << 32) | (uint64_t)v;
                    rtot += v;
                }
            }
        }
        if (m_out == 0u) {
            ctx->out_row_len[ro] = 0u;
            ctx->out_cell_nnz[ro] = 0u;
            ctx->out_cell_tot[ro] = 0ULL;
            continue;
        }
        if (!sorted) sscm_sort_kv64(kv, kv_tmp, m_out);
        uint32_t rec_bytes = 0u;
        int rc = sscm_encode_row_from_sorted_st(DstL, kv, m_out, &w, ids_buf, vals_buf, tmp_u32, NULL, &rec_bytes);
        if (rc != SSCM_OK) {
            atomic_claim32(&ctx->err, rc);
            goto cleanup;
        }
        ctx->out_row_len[ro] = rec_bytes;
        ctx->out_cell_nnz[ro] = m_out;
        ctx->out_cell_tot[ro] = rtot;
        if (sscm_job_stop_often(sc)) goto cleanup;
    }

    ctx->chunk_bufs[blk] = w.buf;
    ctx->chunk_lens[blk] = w.pos >> 3;
    w.buf = NULL;

cleanup:
    free(w.buf);
    free(kv);
    free(kv_tmp);
    free(ids_buf);
    free(vals_buf);
    free(tmp_u32);
}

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
    uint32_t *out_cell_nnz;
    uint64_t *out_cell_tot;
    atomic_i32 err;
} sscm_transcode_sr_ctx;

static void sscm_transcode_sr_item(void *vctx, int64_t blk, sscm_scratch *sc) {
    sscm_transcode_sr_ctx *ctx = (sscm_transcode_sr_ctx *)vctx;
    if (atomic_get32(&ctx->err)) return;
    const sscm_store *St = ctx->St;
    const sscm_layout *DstL = ctx->DstL;
    const sscm_layout *DstLp = &ctx->DstLp;
    const unsigned src_b = St->L.tile_row_shift;
    const unsigned dst_b = DstL->tile_row_shift;
    const int64_t dst_B = (int64_t)1 << dst_b;
    const int64_t ps0 = blk * ctx->block_phys;
    const int64_t ps1 = (ps0 + ctx->block_phys < ctx->n_dst_phys) ? (ps0 + ctx->block_phys) : ctx->n_dst_phys;

    sscm_bw_t w = {NULL, 0u, 0u, 0};
    sscm_bw_reserve(&w, 32768u);
    size_t row_cap = 4096u;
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
            int64_t sr = ctx->st_rows ? ctx->st_rows[ro] : (St->stored_of_row ? St->stored_of_row[ro] : ro);

            if (src_b == 0u) {
                sscm_rec R;
                const uint8_t *buf = sscm_rec_open_mask(St, sr, ctx->want_mask, &R);
                uint64_t mk = R.tile_mask & ctx->want_mask;
                for (; mk; mk &= mk - 1ULL) {
                    int s = ctz64(mk);
                    uint32_t glo = (uint32_t)St->L.tile_col_cuts[s];
                    uint32_t U = sscm_tile_cols(St, s);
                    uint32_t m = sscm_tile(buf, &R, s, U, sc->ids, sc->vals, sc, NULL);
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
                                                       : (St->stored_of_row ? St->stored_of_row[next_ro] : next_ro);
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
            ctx->out_cell_nnz[ps] = 0u;
            ctx->out_cell_tot[ps] = 0ULL;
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
        ctx->out_cell_nnz[ps] = m_out;
        ctx->out_cell_tot[ps] = rtot;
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

static int sscm_transcode_rows_tr(
    const sscm_store *St,
    const sscm_layout *DstL,
    const int64_t *st_rows, int64_t n_out_rows,
    const int32_t *new_st_of_old,
    const int64_t *dup_ptr, const int32_t *dup_new_st,
    uint64_t want_mask,
    int nthreads,
    uint8_t **out_framed_data, size_t *out_framed_len,
    uint32_t *out_row_len,
    uint32_t *out_cell_nnz,
    uint64_t *out_cell_tot
) {
    *out_framed_data = NULL;
    *out_framed_len = 0u;
    if (n_out_rows < 0) return SSCM_EINVAL;
    const unsigned dst_b = DstL->tile_row_shift;
    const int64_t n_dst_phys = sscm_calc_n_tile_rows(n_out_rows, dst_b);
    if (n_out_rows == 0 || DstL->n_tile_cols == 0 || St->total_nnz == 0ULL || want_mask == 0ULL) {
        if (n_dst_phys > 0) {
            memset(out_row_len, 0, sizeof(uint32_t) * (size_t)n_dst_phys);
            memset(out_cell_nnz, 0, sizeof(uint32_t) * (size_t)n_dst_phys);
            memset(out_cell_tot, 0, sizeof(uint64_t) * (size_t)n_dst_phys);
        }
        return sscm_frame_data_chunks(DstL, (uint64_t)n_out_rows, 0ULL, NULL, NULL, 0u,
                                      out_framed_data, out_framed_len);
    }

    int nt = nthreads < 1 ? 1 : (nthreads > SSCM_MAXT ? SSCM_MAXT : nthreads);
    int64_t block_phys = (dst_b > 0u) ? 512 : 1024;
    if (n_dst_phys / block_phys < (int64_t)nt * 2) {
        block_phys = n_dst_phys / ((int64_t)nt * 4);
        if (block_phys < 16) block_phys = 16;
    }
    int64_t n_blocks = (n_dst_phys + block_phys - 1) / block_phys;

    sscm_transcode_sr_ctx ctx;
    memset(&ctx, 0, sizeof(ctx));
    ctx.St = St;
    ctx.DstL = DstL;
    ctx.DstLp = *DstL;
    ctx.DstLp.tile_row_shift = 0u;
    for (int i = 0; i <= DstL->n_tile_cols; i++) ctx.DstLp.tile_col_cuts[i] = DstL->tile_col_cuts[i] << dst_b;
    ctx.st_rows = st_rows;
    ctx.n_out_rows = n_out_rows;
    ctx.n_dst_phys = n_dst_phys;
    ctx.new_st_of_old = new_st_of_old;
    ctx.dup_ptr = dup_ptr;
    ctx.dup_new_st = dup_new_st;
    ctx.want_mask = want_mask;
    ctx.block_phys = block_phys;
    ctx.out_row_len = out_row_len;
    ctx.out_cell_nnz = out_cell_nnz;
    ctx.out_cell_tot = out_cell_tot;
    ctx.chunk_bufs = (uint8_t **)calloc((size_t)n_blocks, sizeof(uint8_t *));
    ctx.chunk_lens = (size_t *)calloc((size_t)n_blocks, sizeof(size_t));
    if (!ctx.chunk_bufs || !ctx.chunk_lens) {
        free(ctx.chunk_bufs);
        free(ctx.chunk_lens);
        return SSCM_ENOMEM;
    }

    sscm_scratch_spec spec = {sscm_tile_buf_len(St), 0u};
    int rc = sscm_parallel_for(n_blocks, nt, sscm_transcode_sr_item, &ctx, &spec);
    int err = atomic_get32(&ctx.err);
    if (rc == 0 && err != 0) rc = err;

    if (rc == 0) {
        uint64_t total_nnz = 0ULL;
        for (int64_t ps = 0; ps < n_dst_phys; ps++) total_nnz += out_cell_nnz[ps];
        rc = sscm_frame_data_chunks(DstL, (uint64_t)n_out_rows, total_nnz,
                                    (const uint8_t *const *)ctx.chunk_bufs, ctx.chunk_lens, (size_t)n_blocks,
                                    out_framed_data, out_framed_len);
    }

    for (int64_t b = 0; b < n_blocks; b++) free(ctx.chunk_bufs[b]);
    free(ctx.chunk_bufs);
    free(ctx.chunk_lens);
    return rc;
}

static int sscm_transcode_rows(
    const sscm_store *St,
    const sscm_layout *DstL,
    const int64_t *st_rows, int64_t n_out_rows,
    const int32_t *new_st_of_old,
    const int64_t *dup_ptr, const int32_t *dup_new_st,
    uint64_t want_mask,
    int nthreads,
    uint8_t **out_framed_data, size_t *out_framed_len,
    uint32_t *out_row_len,
    uint32_t *out_cell_nnz,
    uint64_t *out_cell_tot
) {
    if (St->L.tile_row_shift > 0u || DstL->tile_row_shift > 0u) {
        return sscm_transcode_rows_tr(
            St, DstL, st_rows, n_out_rows, new_st_of_old, dup_ptr, dup_new_st, want_mask,
            nthreads, out_framed_data, out_framed_len, out_row_len, out_cell_nnz, out_cell_tot
        );
    }
    *out_framed_data = NULL;
    *out_framed_len = 0u;
    if (n_out_rows < 0) return SSCM_EINVAL;
    if (n_out_rows == 0 || DstL->n_tile_cols == 0 || St->total_nnz == 0ULL || want_mask == 0ULL) {
        if (n_out_rows > 0) {
            memset(out_row_len, 0, sizeof(uint32_t) * (size_t)n_out_rows);
            memset(out_cell_nnz, 0, sizeof(uint32_t) * (size_t)n_out_rows);
            memset(out_cell_tot, 0, sizeof(uint64_t) * (size_t)n_out_rows);
        }
        return sscm_frame_data_chunks(DstL, (uint64_t)n_out_rows, 0ULL, NULL, NULL, 0u,
                                      out_framed_data, out_framed_len);
    }

    int nt = nthreads < 1 ? 1 : (nthreads > SSCM_MAXT ? SSCM_MAXT : nthreads);
    int64_t block_rows = 1024;
    if (n_out_rows / block_rows < (int64_t)nt * 2) {
        block_rows = n_out_rows / ((int64_t)nt * 4);
        if (block_rows < 32) block_rows = 32;
    }
    int64_t n_blocks = (n_out_rows + block_rows - 1) / block_rows;

    sscm_transcode_ctx ctx;
    memset(&ctx, 0, sizeof(ctx));
    ctx.St = St;
    ctx.DstL = DstL;
    ctx.st_rows = st_rows;
    ctx.n_out_rows = n_out_rows;
    ctx.new_st_of_old = new_st_of_old;
    ctx.dup_ptr = dup_ptr;
    ctx.dup_new_st = dup_new_st;
    ctx.want_mask = want_mask;
    ctx.block_rows = block_rows;
    ctx.out_row_len = out_row_len;
    ctx.out_cell_nnz = out_cell_nnz;
    ctx.out_cell_tot = out_cell_tot;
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
        for (int64_t ro = 0; ro < n_out_rows; ro++) total_nnz += out_cell_nnz[ro];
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
