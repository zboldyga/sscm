/* fuzz_open_and_decode.c: Pure-C11 sanitizer, concurrency stress, and libFuzzer / mutation-fuzzing
 * harness for `sscm` v1.0 (`validate.c`, `encode.c`, `decode.h`, `val_eval.h`, `ops_impl.h`, `pool.h`).
 *
 * Build modes:
 *   1. ASan + UBSan standalone self-test + 8-thread stress + 60k mutation fuzz:
 *        clang -O1 -g -std=gnu11 -pthread -fsanitize=address,undefined -fno-omit-frame-pointer \
 *              -fno-sanitize-recover=all -Wall -Wextra -Werror -Wno-unused-function \
 *              -Isscm/src/sscm/_core sscm/fuzz/fuzz_open_and_decode.c -lm -o /tmp/sscm_asan
 *   2. TSan standalone self-test + 8-thread contention + mutation fuzz:
 *        clang -O1 -g -std=gnu11 -pthread -fsanitize=thread -fno-omit-frame-pointer \
 *              -Wall -Wextra -Werror -Wno-unused-function \
 *              -Isscm/src/sscm/_core sscm/fuzz/fuzz_open_and_decode.c -lm -o /tmp/sscm_tsan
 *   3. LLVM libFuzzer (`-DSSCM_LIBFUZZER`):
 *        clang -O1 -g -std=gnu11 -pthread -DSSCM_LIBFUZZER -fsanitize=fuzzer,address,undefined \
 *              -Isscm/src/sscm/_core sscm/fuzz/fuzz_open_and_decode.c -lm -o /tmp/sscm_fuzzer
 */

#include <assert.h>
#include <math.h>
#include <pthread.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#if defined(__clang__)
#pragma clang diagnostic push
#pragma clang diagnostic ignored "-Wunused-function"
#elif defined(__GNUC__)
#pragma GCC diagnostic push
#pragma GCC diagnostic ignored "-Wunused-function"
#endif

#include "validate.c"
#include "encode.c"
#include "ops_impl.h"

#if defined(__clang__)
#pragma clang diagnostic pop
#elif defined(__GNUC__)
#pragma GCC diagnostic pop
#endif

static void init_full_raw_view(const sscm_store *St, sscm_view *V) {
    memset(V, 0, sizeof(*V));
    V->n_out_rows = St->n_rows;
    V->n_out_cols = St->n_cols;
    V->want_mask = (St->L.grid_cols == 64) ? ~0ULL : ((1ULL << St->L.grid_cols) - 1ULL);
    for (int s = 0; s < St->L.grid_cols; s++) V->tile_col_all[s] = 1u;
    V->is_full_rows = 1u;
    V->is_full_cols = 1u;
    V->eval_mode = SSCM_EVAL_RAW;
    V->vt = SSCM_VT_F64;
}

/* Exercise read/decode kernels on a header-validated `sscm_store`, EVEN IF grid-row chunks are corrupt!
 * All kernels must cleanly handle corrupt chunks (`R.corrupt` / bounds clamping) without any
 * out-of-bounds access, undefined shift, uninitialized read, or crash. */
static void exercise_store_kernels(const sscm_store *St, int nt, uint32_t selector) {
    int64_t bad_row = -1;
    (void)sscm_validate_grid_rows(St, nt, &bad_row);

    const int64_t N = St->n_rows;
    const int64_t G = St->n_cols;
    if (N < 0 || G < 0 || N > 2048 || G > 2048 || St->total_nnz > 131072ULL) return;
    if ((uint64_t)N * (uint64_t)G > 262144ULL) return;

    size_t n_alloc = (size_t)(N > 0 ? N : 1);
    size_t g_alloc = (size_t)(G > 0 ? G : 1);

    /* 1. Raw scan */
    {
        uint64_t *gnnz = (uint64_t *)calloc(g_alloc, sizeof(uint64_t));
        uint64_t *gsum = (uint64_t *)calloc(g_alloc, sizeof(uint64_t));
        double *gssq = (double *)calloc(g_alloc, sizeof(double));
        uint64_t *rmsum = (uint64_t *)calloc(n_alloc, sizeof(uint64_t));
        uint8_t *cmask = (uint8_t *)malloc(g_alloc);
        if (gnnz && gsum && gssq && rmsum && cmask) {
            for (int64_t c = 0; c < G; c++) cmask[c] = (uint8_t)((c & 1) == 0);
            (void)sscm_scan_raw(St, (selector & 1u) ? cmask : NULL, nt, gnnz, gsum, gssq, rmsum);
        }
        free(gnnz);
        free(gsum);
        free(gssq);
        free(rmsum);
        free(cmask);
    }

    sscm_view V;
    init_full_raw_view(St, &V);

    /* Optionally attach a LUT or INLINE transform pipeline (raw float64 or SSCMSV01 FIXED/DAC2/DAC3) */
    int32_t op_codes[3] = {SSCM_OP_ROWMUL, SSCM_OP_LOG1P, SSCM_OP_COLMUL};
    double op_args[3] = {0.0, 0.0, 0.0};
    double op_args2[3] = {0.0, 0.0, 0.0};
    double *rvec = NULL, *cvec = NULL, *rpost = NULL, *cpost = NULL, *cpost_st = NULL;
    uint16_t *rcodes16 = NULL;
    uint8_t *svec_blob = NULL;
    sscm_svec svec_view = {0};
    const double *op_vecs[3] = {NULL, NULL, NULL};
    const void *op_vec_codes[3] = {NULL, NULL, NULL};
    uint8_t op_vec_kinds[3] = {0u, 0u, 0u};
    double dict_tab[32];
    uint64_t dict_bits[32];
    double w1_dict_tab[32];
    for (int d = 0; d < 32; d++) {
        dict_tab[d] = 0.5 + 0.01 * (double)d;
        memcpy(&dict_bits[d], &dict_tab[d], 8u);
        w1_dict_tab[d] = log1p(dict_tab[d]);
    }

    uint32_t mode_pick = (selector >> 1) & 3u;
    uint32_t dict_pick = (selector >> 5) & 3u;
    uint32_t w1_pick = (selector >> 7) & 1u;
    if (mode_pick == 1u || mode_pick == 2u) {
        rvec = (double *)malloc(sizeof(double) * n_alloc);
        cvec = (double *)malloc(sizeof(double) * g_alloc);
        rpost = (double *)malloc(sizeof(double) * n_alloc);
        cpost = (double *)malloc(sizeof(double) * g_alloc);
        cpost_st = (double *)malloc(sizeof(double) * g_alloc);
        rcodes16 = (uint16_t *)malloc(sizeof(uint16_t) * n_alloc);
        if (rvec && cvec && rpost && cpost && cpost_st && rcodes16) {
            for (int64_t r = 0; r < N; r++) {
                /* Skewed codes in 0..31 so DAC2 (4b->5b) and DAC3 (2b->4b->5b) both get exercised! */
                uint16_t cd = (uint16_t)(((r & 7) == 7) ? (15 + (r & 15)) : (r & 3));
                rvec[r] = dict_tab[cd];
                rcodes16[r] = cd;
                rpost[r] = 1.25;
            }
            for (int64_t c = 0; c < G; c++) {
                cvec[c] = 0.75 + 0.02 * (double)(c & 7);
                cpost[c] = 0.5;
            }
            int32_t *tmp_sos = (int32_t *)malloc(sizeof(int32_t) * g_alloc);
            if (tmp_sos) {
                if (G > 0) sscm_sos_decode_range(St, (int32_t)G, 1, tmp_sos);
                for (int64_t sid = 0; sid < G; sid++) {
                    cpost_st[sid] = cpost[tmp_sos[sid]];
                }
                free(tmp_sos);
            } else {
                for (int64_t sid = 0; sid < G; sid++) cpost_st[sid] = cpost[sid];
            }
            int have_svec = 0;
            if (dict_pick >= 1u && N > 0) {
                sscm_svec_plan P;
                memset(&P, 0, sizeof(P));
                if (dict_pick == 1u) {
                    P.mode = SSCM_SVEC_FIXED;
                    P.b0 = 5u;
                } else if (dict_pick == 2u) {
                    P.mode = SSCM_SVEC_DAC2;
                    P.b0 = 4u;
                    P.b1 = 5u;
                    for (int64_t r = 0; r < N; r++) if (rcodes16[r] >= 15u) P.n1++;
                } else {
                    P.mode = SSCM_SVEC_DAC3;
                    P.b0 = 2u;
                    P.b1 = 4u;
                    P.b2 = 5u;
                    for (int64_t r = 0; r < N; r++) {
                        if (rcodes16[r] >= 3u) P.n1++;
                        if (rcodes16[r] >= 18u) P.n2++;
                    }
                }
                if (sscm_svec_compute_layout((uint64_t)N, 32u, P.mode, P.b0, P.b1, P.b2, P.n1, P.n2, &P.lay) == SSCM_OK) {
                    size_t slen = 0u;
                    if (sscm_svec_pack_from_u16_codes(dict_bits, 32u, rcodes16, (uint64_t)N, &P, &svec_blob, &slen) == SSCM_OK &&
                        sscm_svec_init(&svec_view, svec_blob, slen, 1) == SSCM_OK) {
                        have_svec = 1;
                    }
                }
            }
            if (have_svec) {
                memcpy(dict_tab, svec_view.dict_bytes, sizeof(double) * 32u);
                op_vecs[0] = dict_tab;
                op_vec_codes[0] = &svec_view;
                op_vec_kinds[0] = SSCM_VEC_SVEC;
            } else {
                op_vecs[0] = rvec;
            }
            op_vecs[2] = (mode_pick == 2u) ? cvec : NULL;
            V.nops = (mode_pick == 1u) ? 2 : 3;
            V.op_codes = op_codes;
            V.op_args = op_args;
            V.op_args2 = op_args2;
            V.op_vecs = op_vecs;
            V.op_vec_codes = op_vec_codes;
            V.op_vec_kinds = op_vec_kinds;
            if (mode_pick == 1u && w1_pick && have_svec) {
                V.r_post = NULL;
                V.c_post = NULL;
                V.c_post_st = NULL;
                sscm_init_view_eval(&V);
                V.w1_dict = w1_dict_tab;
            } else {
                V.r_post = rpost;
                V.c_post = cpost;
                V.c_post_st = cpost_st;
                sscm_init_view_eval(&V);
            }
        }
    }

    /* 2. Reductions (`f64` and `u64`) */
    {
        double *rsum = (double *)calloc(n_alloc, sizeof(double));
        double *rssq = (double *)calloc(n_alloc, sizeof(double));
        int64_t *rnnz = (int64_t *)calloc(n_alloc, sizeof(int64_t));
        double *rmin = (double *)calloc(n_alloc, sizeof(double));
        double *rmax = (double *)calloc(n_alloc, sizeof(double));
        double *csum = (double *)calloc(g_alloc, sizeof(double));
        double *cssq = (double *)calloc(g_alloc, sizeof(double));
        int64_t *cnnz = (int64_t *)calloc(g_alloc, sizeof(int64_t));
        double *cmin = (double *)calloc(g_alloc, sizeof(double));
        double *cmax = (double *)calloc(g_alloc, sizeof(double));
        if (rsum && rssq && rnnz && rmin && rmax && csum && cssq && cnnz && cmin && cmax) {
            (void)sscm_reduce(St, &V, 0, nt, rsum, rssq, rnnz, rmin, rmax, csum, cssq, cnnz, cmin, cmax);
        }
        free(rsum); free(rssq); free(rnnz); free(rmin); free(rmax);
        free(csum); free(cssq); free(cnnz); free(cmin); free(cmax);
    }

    if (V.eval_mode == SSCM_EVAL_RAW) {
        uint64_t *rsum = (uint64_t *)calloc(n_alloc, sizeof(uint64_t));
        int64_t *rnnz = (int64_t *)calloc(n_alloc, sizeof(int64_t));
        uint32_t *rmin = (uint32_t *)calloc(n_alloc, sizeof(uint32_t));
        uint32_t *rmax = (uint32_t *)calloc(n_alloc, sizeof(uint32_t));
        uint64_t *csum = (uint64_t *)calloc(g_alloc, sizeof(uint64_t));
        int64_t *cnnz = (int64_t *)calloc(g_alloc, sizeof(int64_t));
        uint32_t *cmin = (uint32_t *)calloc(g_alloc, sizeof(uint32_t));
        uint32_t *cmax = (uint32_t *)calloc(g_alloc, sizeof(uint32_t));
        if (rsum && rnnz && rmin && rmax && csum && cnnz && cmin && cmax) {
            (void)sscm_reduce_u64(St, &V, nt, rsum, rnnz, rmin, rmax, csum, cnnz, cmin, cmax);
        }
        free(rsum); free(rnnz); free(rmin); free(rmax);
        free(csum); free(cnnz); free(cmin); free(cmax);
    }

    /* 3. Row top-n + Group reduce */
    if ((selector & 8u) != 0u) {
        int32_t ns[2] = {1, 5};
        double *top_out = (double *)calloc(n_alloc * 2u, sizeof(double));
        if (top_out) (void)sscm_row_topn(St, &V, ns, 2, nt, top_out);
        free(top_out);

        int32_t *codes = (int32_t *)malloc(sizeof(int32_t) * n_alloc);
        int64_t *gnnz = (int64_t *)calloc(3u * g_alloc, sizeof(int64_t));
        double *gsum = (double *)calloc(3u * g_alloc, sizeof(double));
        double *gssq = (double *)calloc(3u * g_alloc, sizeof(double));
        if (codes && gnnz && gsum && gssq) {
            for (int64_t r = 0; r < N; r++) codes[r] = (r % 4 == 3) ? -1 : (int32_t)(r % 3);
            (void)sscm_group_reduce(St, &V, codes, 3, NULL, 0, 0, nt, gnnz, gsum, gssq);
        }
        free(codes); free(gnnz); free(gsum); free(gssq);
    }

    /* 4. SpMM (`matmul`) & transposed SpMM (`rmatmul`) */
    if ((selector & 16u) != 0u) {
        const int K = 4;
        double *D = (double *)calloc(g_alloc * (size_t)K, sizeof(double));
        double *Y = (double *)calloc(n_alloc * (size_t)K, sizeof(double));
        double *U_mat = (double *)calloc(n_alloc * (size_t)K, sizeof(double));
        double *Z = (double *)calloc(g_alloc * (size_t)K, sizeof(double));
        if (D && Y && U_mat && Z) {
            for (size_t i = 0; i < g_alloc * (size_t)K; i++) D[i] = 0.1 * (double)((i & 7u) + 1u);
            for (size_t i = 0; i < n_alloc * (size_t)K; i++) U_mat[i] = 0.2 * (double)((i & 3u) + 1u);
            (void)sscm_matmul(St, &V, D, K, K, SSCM_OK_F64, nt, Y, K);
            (void)sscm_rmatmul(St, &V, U_mat, K, K, SSCM_OK_F64, nt, Z, K);
        }
        free(D); free(Y); free(U_mat); free(Z);
    }

    /* 5. CSR, CSC, Dense, Shifted Dense, Wilcoxon, and Transcode */
    if ((selector & 32u) != 0u) {
        int64_t *indptr = (int64_t *)calloc((size_t)(N + 1), sizeof(int64_t));
        if (indptr && sscm_to_csr_indptr(St, &V, 0, nt, indptr) == SSCM_OK) {
            int64_t tot = indptr[N];
            if (tot >= 0 && tot <= 262144) {
                size_t ta = (size_t)(tot > 0 ? tot : 1);
                int32_t *indices = (int32_t *)malloc(sizeof(int32_t) * ta);
                double *vals = (double *)malloc(sizeof(double) * ta);
                if (indices && vals) {
                    (void)sscm_to_csr_fill(St, &V, 0, indptr, indices, 0, vals, SSCM_OK_F64, nt);
                }
                free(indices);
                free(vals);
            }
        }
        free(indptr);

        int64_t *cindptr = (int64_t *)calloc((size_t)(G + 1), sizeof(int64_t));
        if (cindptr && sscm_to_csc_indptr(St, &V, 0, nt, cindptr) == SSCM_OK) {
            int64_t tot = cindptr[G];
            if (tot >= 0 && tot <= 262144) {
                size_t ta = (size_t)(tot > 0 ? tot : 1);
                int32_t *cindices = (int32_t *)malloc(sizeof(int32_t) * ta);
                double *cvals = (double *)malloc(sizeof(double) * ta);
                if (cindices && cvals) {
                    (void)sscm_to_csc_fill(St, &V, 0, cindptr, cindices, 0, cvals, SSCM_OK_F64, nt);
                }
                free(cindices);
                free(cvals);
            }
        }
        free(cindptr);

        size_t dense_elems = (size_t)(N * G > 0 ? N * G : 1);
        double *dense = (double *)calloc(dense_elems, sizeof(double));
        if (dense) (void)sscm_to_dense(St, &V, dense, SSCM_OK_F64, (int)(selector & 1u), nt);
        free(dense);
    }

    free(rvec); free(cvec); free(rpost); free(cpost); free(cpost_st);
    free(rcodes16); free(svec_blob);
}

int LLVMFuzzerTestOneInput(const uint8_t *data, size_t size) {
    if (size < 8u) return 0;

    uint32_t raw_dlen = load_u32_le(data);
    uint32_t selector = load_u32_le(data + 4);
    const uint8_t *body = data + 8u;
    size_t body_len = size - 8u;

    size_t dlen = (size_t)raw_dlen;
    if (dlen > body_len) dlen = body_len / 2u;
    size_t alen = body_len - dlen;

    /* Allocate exact byte-granular ASan redzones around `dbuf` (`dlen + SSCM_PAD`) and `abuf` (`alen + SSCM_PAD`). */
    uint8_t *dbuf = (uint8_t *)malloc(dlen + SSCM_PAD);
    uint8_t *abuf = (uint8_t *)malloc(alen + SSCM_PAD);
    if (!dbuf || !abuf) {
        free(dbuf);
        free(abuf);
        return 0;
    }
    if (dlen > 0u) memcpy(dbuf, body, dlen);
    memset(dbuf + dlen, 0, SSCM_PAD);
    if (alen > 0u) memcpy(abuf, body + dlen, alen);
    memset(abuf + alen, 0, SSCM_PAD);

    /* Also fuzz `sscm_svec_init` + random/block access directly against arbitrary (including odd-aligned!) byte streams! */
    if (dlen + SSCM_PAD >= 137u) {
        sscm_svec sv_f;
        size_t off_unaligned = (selector & 256u) ? 1u : 0u;
        if (sscm_svec_init(&sv_f, dbuf + off_unaligned, dlen + SSCM_PAD - off_unaligned, (selector & 64u) ? 1 : 0) == SSCM_OK &&
            sv_f.n_rows <= 4096ULL) {
            uint64_t acc = 0ULL;
            for (uint64_t r = 0ULL; r < sv_f.n_rows; r++) acc += sscm_svec_get(&sv_f, (int64_t)r);
            uint16_t bcodes[64];
            for (uint64_t r = 0ULL; r < sv_f.n_rows; r += 64ULL) {
                int nb = (int)((sv_f.n_rows - r < 64ULL) ? (sv_f.n_rows - r) : 64ULL);
                sscm_svec_get_block64(&sv_f, (int64_t)r, nb, bcodes);
                for (int i = 0; i < nb; i++) acc += bcodes[i];
            }
            (void)acc;
        }
    }

    sscm_store St;
    sscm_store_owned ow;
    int verify_cksum = (selector & 64u) ? 1 : 0;
    int rc = sscm_open_and_validate_store(dbuf, dlen + SSCM_PAD, abuf, alen + SSCM_PAD, verify_cksum, &St, &ow);
    if (rc == SSCM_OK) {
        int nt = ((selector & 128u) != 0u) ? 2 : 1;
        exercise_store_kernels(&St, nt, selector);
        sscm_store_owned_free(&ow);
    }

    free(dbuf);
    free(abuf);
    return 0;
}

#ifndef SSCM_LIBFUZZER

/* ---------------------------------------------------------------- Seed Corpus & Sanitizer Suite */

typedef struct {
    uint8_t *data;      /* framed data (`data_len` bytes, allocated with `+ SSCM_PAD` zeroed) */
    size_t data_len;    /* `64 + payload_bytes` */
    uint8_t *aux;       /* framed aux (`aux_len` bytes) */
    size_t aux_len;
} seed_pair;

static uint64_t splitmix64(uint64_t *state) {
    uint64_t z = (*state += 0x9E3779B97F4A7C15ULL);
    z = (z ^ (z >> 30)) * 0xBF58476D1CE4E5B9ULL;
    z = (z ^ (z >> 27)) * 0x94D049BB133111EBULL;
    return z ^ (z >> 31);
}

static void build_csr_seed_ex(
    int64_t N, int32_t G, int32_t S,
    int with_row_order, int dense_heavy, int huge_vals, uint8_t tr_shift,
    seed_pair *out
) {
    memset(out, 0, sizeof(*out));
    uint64_t rng = 0x123456789ABCDEF0ULL ^ ((uint64_t)N << 16) ^ (uint64_t)G ^ ((uint64_t)dense_heavy << 40);

    size_t cap = (size_t)(N * G + 1);
    int64_t *indptr = (int64_t *)calloc((size_t)(N + 1), sizeof(int64_t));
    int32_t *indices = (int32_t *)malloc(sizeof(int32_t) * cap);
    uint32_t *vals = (uint32_t *)malloc(sizeof(uint32_t) * cap);
    assert(indptr && indices && vals);

    int64_t nnz = 0;
    uint32_t max_val = 0u;
    uint64_t *col_nnz_src = (uint64_t *)calloc((size_t)(G > 0 ? G : 1), sizeof(uint64_t));
    assert(col_nnz_src);

    for (int64_t r = 0; r < N; r++) {
        indptr[r] = nnz;
        if (S == 0 || r == 3) continue; /* explicit zero-nnz store or empty row */
        for (int32_t c = 0; c < G; c++) {
            uint64_t u = splitmix64(&rng) % 1000ULL;
            uint64_t thresh = 80ULL;
            if (dense_heavy) {
                if (c < G / 3) thresh = 940ULL;            /* triggers Absent SEF-64 */
                else if (c < (2 * G) / 3) thresh = 450ULL; /* triggers Bitmap-64 */
                else thresh = 60ULL;                       /* triggers Present SEF-64 */
            } else {
                if (c < G / 4) thresh = 350ULL;
                else thresh = 45ULL;
            }
            if (u < thresh) {
                uint32_t v = 1u;
                if (r % 5 != 0) {
                    v = (uint32_t)(1u + (splitmix64(&rng) % 24ULL));
                    if (huge_vals && (splitmix64(&rng) % 37ULL == 0ULL)) {
                        v = 3000000005u; /* > 2^31: exercises uint32 overflow & grid_row_excess */
                    }
                }
                indices[nnz] = c;
                vals[nnz] = v;
                nnz++;
                col_nnz_src[c]++;
                if (v > max_val) max_val = v;
            }
        }
    }
    indptr[N] = nnz;

    sscm_layout L;
    memset(&L, 0, sizeof(L));
    L.n_cols = G;
    L.grid_cols = (nnz == 0) ? 0 : S;
    L.max_value = max_val;
    L.col_nnz_exact = 1u;
    L.tile_height_shift = (nnz == 0) ? 0u : tr_shift;

    int32_t *src_of_stored = (int32_t *)malloc(sizeof(int32_t) * (size_t)(G > 0 ? G : 1));
    int32_t *stored_of_src = (int32_t *)malloc(sizeof(int32_t) * (size_t)(G > 0 ? G : 1));
    uint64_t *col_nnz_st = (uint64_t *)calloc((size_t)(G > 0 ? G : 1), sizeof(uint64_t));
    assert(src_of_stored && stored_of_src && col_nnz_st);

    if (L.grid_cols > 0) {
        for (int s = 0; s <= L.grid_cols; s++) {
            L.col_cuts[s] = (int32_t)(((int64_t)G * s) / L.grid_cols);
        }
        /* Keep canonical ascending source columns within each tile */
        for (int32_t g = 0; g < G; g++) {
            src_of_stored[g] = g;
            stored_of_src[g] = g;
            col_nnz_st[g] = col_nnz_src[g];
        }
        for (int s = 0; s < L.grid_cols; s++) {
            uint32_t u = (uint32_t)(L.col_cuts[s + 1] - L.col_cuts[s]) << L.tile_height_shift;
            L.wm[s] = (uint8_t)sscm_bw32(u);
            L.wl[s] = 28u;
        }
    } else {
        for (int32_t g = 0; g < G; g++) {
            src_of_stored[g] = g;
            stored_of_src[g] = g;
        }
    }
    L.src_of_stored = src_of_stored;
    L.stored_of_src = stored_of_src;

    int64_t n_gr = sscm_calc_grid_rows(N, L.tile_height_shift);
    size_t n_meta = (size_t)(n_gr > 0 ? n_gr : 1);
    uint32_t *row_len = (uint32_t *)calloc(n_meta, sizeof(uint32_t));
    uint32_t *gr_nnz = (uint32_t *)calloc(n_meta, sizeof(uint32_t));
    uint64_t *gr_sum = (uint64_t *)calloc(n_meta, sizeof(uint64_t));
    assert(row_len && gr_nnz && gr_sum);

    uint8_t *payload = NULL;
    size_t payload_len = 0u;
    sscm_enc_stats stats;
    memset(&stats, 0, sizeof(stats));

    int rc = sscm_encode_csr_payload(
        &L, N, nnz, indptr, 1, indices, 0, vals, SSCM_IN_U32, NULL,
        4, &payload, &payload_len, row_len, gr_nnz, gr_sum, &stats
    );
    assert(rc == SSCM_OK);

    const uint8_t *chunks[1] = {payload};
    size_t chunk_lens[1] = {payload_len};
    rc = sscm_frame_data_chunks(&L, (uint64_t)N, (uint64_t)nnz,
                                payload ? chunks : NULL, payload ? chunk_lens : NULL,
                                payload ? 1u : 0u, &out->data, &out->data_len);
    assert(rc == SSCM_OK);

    int64_t *row_order = NULL;
    if (with_row_order && N > 0) {
        row_order = (int64_t *)malloc(sizeof(int64_t) * (size_t)N);
        assert(row_order);
        for (int64_t r = 0; r < N; r++) row_order[r] = N - 1 - r;
    }

    static const char prov_json[] = "{\"producer\":\"sscm-fuzz\",\"version\":\"1.0\"}";
    const uint8_t *prov_ptr = (dense_heavy || tr_shift > 0u) ? (const uint8_t *)prov_json : NULL;
    size_t prov_len = prov_ptr ? (sizeof(prov_json) - 1u) : 0u;
    rc = sscm_build_aux(&L, N, (uint64_t)nnz, row_len, gr_nnz, gr_sum, col_nnz_st,
                        row_order, prov_ptr, prov_len, &out->aux, &out->aux_len);
    assert(rc == SSCM_OK);
    if (N == 0 && G == 0) {
        static const uint8_t bad_nul[5] = {'{', 'a', 0u, 'b', '}'};
        uint8_t *bad_aux = NULL;
        size_t bad_len = 0u;
        assert(sscm_build_aux(&L, N, 0ULL, row_len, gr_nnz, gr_sum, col_nnz_st,
                              NULL, bad_nul, sizeof(bad_nul), &bad_aux, &bad_len) == SSCM_EINVAL);
    }

    /* Verify round-trip open + deep grid-row chunk validation */
    sscm_store St;
    sscm_store_owned ow;
    rc = sscm_open_and_validate_store(out->data, out->data_len + SSCM_PAD, out->aux, out->aux_len + SSCM_PAD, 1, &St, &ow);
    assert(rc == SSCM_OK);
    if (!with_row_order) {
        assert(ow.heap_bytes == 0u);
    }
    int64_t bad_row = -1;
    rc = sscm_validate_grid_rows(&St, 4, &bad_row);
    assert(rc == SSCM_OK && bad_row == -1);
    exercise_store_kernels(&St, 4, 0xFFu);

    /* Also exercise transcode_rows & shuffle_copy on non-empty stores */
    if (N >= 8 && G >= 8 && L.grid_cols > 0) {
        int64_t n_sub = N / 2;
        int64_t n_sub_gr = sscm_calc_grid_rows(n_sub, St.L.tile_height_shift);
        int64_t *st_rows = (int64_t *)malloc(sizeof(int64_t) * (size_t)n_sub);
        int32_t *new_st = (int32_t *)malloc(sizeof(int32_t) * (size_t)G);
        uint32_t *tr_len = (uint32_t *)calloc((size_t)n_sub_gr, sizeof(uint32_t));
        uint32_t *tr_nnz = (uint32_t *)calloc((size_t)n_sub_gr, sizeof(uint32_t));
        uint64_t *tr_tot = (uint64_t *)calloc((size_t)n_sub_gr, sizeof(uint64_t));
        assert(st_rows && new_st && tr_len && tr_nnz && tr_tot);
        for (int64_t r = 0; r < n_sub; r++) st_rows[r] = r * 2;
        for (int32_t g = 0; g < G; g++) new_st[g] = (g % 3 == 0) ? -1 : g;
        uint8_t *tr_data = NULL;
        size_t tr_dlen = 0u;
        uint64_t wmask = (L.grid_cols == 64) ? ~0ULL : ((1ULL << L.grid_cols) - 1ULL);
        rc = sscm_transcode_rows(&St, &St.L, st_rows, n_sub, new_st, NULL, NULL, wmask,
                                 2, &tr_data, &tr_dlen, tr_len, tr_nnz, tr_tot);
        assert(rc == SSCM_OK);
        free(tr_data);
        free(st_rows); free(new_st); free(tr_len); free(tr_nnz); free(tr_tot);
    }

    sscm_store_owned_free(&ow);
    free(row_order);
    free(payload);
    free(row_len); free(gr_nnz); free(gr_sum);
    free(src_of_stored); free(stored_of_src); free(col_nnz_st);
    free(col_nnz_src);
    free(indptr); free(indices); free(vals);
}

static void build_csr_seed(
    int64_t N, int32_t G, int32_t S,
    int with_row_order, int dense_heavy, int huge_vals,
    seed_pair *out
) {
    build_csr_seed_ex(N, G, S, with_row_order, dense_heavy, huge_vals, 0u, out);
}

/* ---------------------------------------------------------------- 8-Thread TSan / ASan Contention Suite */

typedef struct {
    const sscm_store *St;
    double expected_total;
    int tid;
    int iters;
} thread_stress_arg;

static void *thread_stress_worker(void *varg) {
    thread_stress_arg *arg = (thread_stress_arg *)varg;
    const sscm_store *St = arg->St;
    const int64_t N = St->n_rows;
    const int64_t G = St->n_cols;

    sscm_view V;
    init_full_raw_view(St, &V);

    double *rsum = (double *)malloc(sizeof(double) * (size_t)N);
    double *csum = (double *)malloc(sizeof(double) * (size_t)G);
    double *D = (double *)malloc(sizeof(double) * (size_t)G * 4u);
    double *Y = (double *)malloc(sizeof(double) * (size_t)N * 4u);
    double *Z = (double *)malloc(sizeof(double) * (size_t)G * 4u);
    int64_t *indptr = (int64_t *)malloc(sizeof(int64_t) * (size_t)(N + 1));
    assert(rsum && csum && D && Y && Z && indptr);

    for (int64_t i = 0; i < G * 4; i++) D[i] = 1.0;

    for (int it = 0; it < arg->iters; it++) {
        int nt = (it % 3 == 0) ? 1 : 4; /* contends heavily on SSCM_POOL lock! */
        memset(rsum, 0, sizeof(double) * (size_t)N);
        memset(csum, 0, sizeof(double) * (size_t)G);
        int rc = sscm_reduce(St, &V, 0, nt, rsum, NULL, NULL, NULL, NULL, csum, NULL, NULL, NULL, NULL);
        assert(rc == SSCM_OK);

        double tot_r = 0.0, tot_c = 0.0;
        for (int64_t r = 0; r < N; r++) tot_r += rsum[r];
        for (int64_t c = 0; c < G; c++) tot_c += csum[c];
        assert(fabs(tot_r - arg->expected_total) == 0.0);
        assert(fabs(tot_c - arg->expected_total) == 0.0);

        rc = sscm_matmul(St, &V, D, 4, 4, SSCM_OK_F64, nt, Y, 4);
        assert(rc == SSCM_OK);
        double tot_y = 0.0;
        for (int64_t r = 0; r < N; r++) tot_y += Y[r * 4];
        assert(fabs(tot_y - arg->expected_total) == 0.0);

        rc = sscm_rmatmul(St, &V, Y, 4, 4, SSCM_OK_F64, nt, Z, 4);
        assert(rc == SSCM_OK);

        rc = sscm_to_csr_indptr(St, &V, 0, nt, indptr);
        assert(rc == SSCM_OK);
        assert((uint64_t)indptr[N] == St->total_nnz);

        int64_t bad_row = -1;
        rc = sscm_validate_grid_rows(St, nt, &bad_row);
        assert(rc == SSCM_OK && bad_row == -1);
    }

    free(rsum); free(csum); free(D); free(Y); free(Z); free(indptr);
    return NULL;
}

static uint8_t *pack_fuzz_input(const uint8_t *d, size_t dlen, const uint8_t *a, size_t alen,
                                uint32_t selector, size_t *out_len) {
    size_t tot = 8u + dlen + alen;
    uint8_t *buf = (uint8_t *)malloc(tot);
    assert(buf);
    store_u32_le(buf, (uint32_t)dlen);
    store_u32_le(buf + 4, selector);
    if (dlen > 0u) memcpy(buf + 8u, d, dlen);
    if (alen > 0u) memcpy(buf + 8u + dlen, a, alen);
    *out_len = tot;
    return buf;
}

int main(int argc, char **argv) {
    int fuzz_iters = 60000;
    if (argc > 1) {
        int v = atoi(argv[1]);
        if (v > 0) fuzz_iters = v;
    }

    printf("[1/3] Building & validating pure-C11 seed corpus across all codecs...\n");
    enum { N_SEEDS = 8 };
    seed_pair seeds[N_SEEDS];
    build_csr_seed(0, 0, 0, 0, 0, 0, &seeds[0]);
    build_csr_seed(24, 48, 0, 0, 0, 0, &seeds[1]); /* zero-nnz non-empty shape */
    build_csr_seed(96, 192, 4, 1, 0, 0, &seeds[2]); /* SEF-64 + row_order */
    build_csr_seed(80, 320, 4, 0, 1, 1, &seeds[3]); /* Bitmap-64 + Absent SEF-64 + >2^31 overflow */
    build_csr_seed(48, 768, 3, 1, 1, 0, &seeds[4]); /* Wide U=256 Absent SEF-64 */
    build_csr_seed(64, 96, 6, 0, 0, 1, &seeds[5]);  /* Multi-tile mixed planes */
    build_csr_seed_ex(99, 192, 4, 0, 0, 1, 4u, &seeds[6]); /* tile_height=16 unaligned N=99 */
    build_csr_seed_ex(70, 256, 3, 1, 1, 0, 2u, &seeds[7]); /* tile_height=4 + row_order */

    printf("[2/3] Running 8-thread concurrent caller + SSCM_POOL contention stress test...\n");
    for (int st_idx = 0; st_idx < 2; st_idx++) {
        int s_pick = (st_idx == 0) ? 3 : 6;
        sscm_store St;
        sscm_store_owned ow;
        int rc = sscm_open_and_validate_store(
            seeds[s_pick].data, seeds[s_pick].data_len + SSCM_PAD,
            seeds[s_pick].aux, seeds[s_pick].aux_len + SSCM_PAD, 1, &St, &ow
        );
        assert(rc == SSCM_OK);
        double expected = 0.0;
        for (int64_t gr = 0; gr < St.grid_rows; gr++) expected += (double)sscm_grid_row_sum_at(&St, gr);

        enum { N_CALLERS = 8 };
        pthread_t th[N_CALLERS];
        thread_stress_arg args[N_CALLERS];
        for (int t = 0; t < N_CALLERS; t++) {
            args[t].St = &St;
            args[t].expected_total = expected;
            args[t].tid = t;
            args[t].iters = 60;
            int prc = pthread_create(&th[t], NULL, thread_stress_worker, &args[t]);
            assert(prc == 0);
        }
        for (int t = 0; t < N_CALLERS; t++) {
            int prc = pthread_join(th[t], NULL);
            assert(prc == 0);
        }
        sscm_store_owned_free(&ow);
    }

    printf("[3/3] Running %d structure-aware + havoc mutation fuzz iterations...\n", fuzz_iters);
    uint64_t rng = 0xCAFEBABE87654321ULL;
    size_t max_in = 0u;
    uint8_t *seed_inputs[N_SEEDS];
    size_t seed_lens[N_SEEDS];
    for (int i = 0; i < N_SEEDS; i++) {
        seed_inputs[i] = pack_fuzz_input(seeds[i].data, seeds[i].data_len, seeds[i].aux, seeds[i].aux_len,
                                         0x3Fu, &seed_lens[i]);
        if (seed_lens[i] > max_in) max_in = seed_lens[i];
        (void)LLVMFuzzerTestOneInput(seed_inputs[i], seed_lens[i]);
    }

    uint8_t *mut = (uint8_t *)malloc(max_in + 256u);
    assert(mut);

    for (int it = 0; it < fuzz_iters; it++) {
        int sidx = (int)(splitmix64(&rng) % (uint64_t)N_SEEDS);
        size_t len = seed_lens[sidx];
        memcpy(mut, seed_inputs[sidx], len);

        /* Vary kernel selector & clear verify_checksum most of the time so mutations penetrate past xxHash64 */
        uint32_t sel = (uint32_t)(splitmix64(&rng) & 0xBFu);
        if ((it & 31) == 0) sel |= 64u;
        store_u32_le(mut + 4, sel);

        uint64_t kind = splitmix64(&rng) % 10ULL;
        if (kind <= 3ULL && len > 8u) {
            /* 1..6 bit flips inside data or aux stream */
            int nflips = 1 + (int)(splitmix64(&rng) % 6ULL);
            for (int f = 0; f < nflips; f++) {
                size_t pos = 8u + (size_t)(splitmix64(&rng) % (uint64_t)(len - 8u));
                mut[pos] ^= (uint8_t)(1u << (splitmix64(&rng) & 7ULL));
            }
        } else if (kind <= 6ULL && len > 8u) {
            /* Interesting byte/u32 overwrites (`0x00`, `0xFF`, `0x7F`, `0x80`, random) */
            int nwrites = 1 + (int)(splitmix64(&rng) % 4ULL);
            for (int w = 0; w < nwrites; w++) {
                size_t pos = 8u + (size_t)(splitmix64(&rng) % (uint64_t)(len - 8u));
                static const uint8_t specials[6] = {0x00u, 0xFFu, 0x7Fu, 0x80u, 0x01u, 0x40u};
                uint64_t r = splitmix64(&rng);
                mut[pos] = ((r & 1ULL) != 0ULL) ? specials[r % 6ULL] : (uint8_t)(r >> 8);
            }
        } else if (kind == 7ULL && len > 12u) {
            /* Truncate stream at random offset or corrupt dlen split */
            if ((splitmix64(&rng) & 1ULL) != 0ULL) {
                len = 8u + (size_t)(splitmix64(&rng) % (uint64_t)(len - 8u));
            } else {
                uint32_t new_dlen = (uint32_t)(splitmix64(&rng) % (uint64_t)len);
                store_u32_le(mut, new_dlen);
            }
        } else if (kind == 8ULL) {
            /* Havoc: 8..24 random mutations */
            int nhav = 8 + (int)(splitmix64(&rng) % 17ULL);
            for (int h = 0; h < nhav && len > 8u; h++) {
                size_t pos = 8u + (size_t)(splitmix64(&rng) % (uint64_t)(len - 8u));
                mut[pos] = (uint8_t)splitmix64(&rng);
            }
        } else {
            /* Pure random short/medium buffer */
            len = 8u + (size_t)(splitmix64(&rng) % 512ULL);
            for (size_t b = 0; b < len; b++) mut[b] = (uint8_t)splitmix64(&rng);
        }

        (void)LLVMFuzzerTestOneInput(mut, len);
    }

    free(mut);
    for (int i = 0; i < N_SEEDS; i++) {
        free(seed_inputs[i]);
        free(seeds[i].data);
        free(seeds[i].aux);
    }

    printf("PASS: Pure-C11 sanitizer + 8-thread contention + %d mutation fuzz inputs completed with 0 errors.\n",
           fuzz_iters);
    return 0;
}

#endif /* !SSCM_LIBFUZZER */
