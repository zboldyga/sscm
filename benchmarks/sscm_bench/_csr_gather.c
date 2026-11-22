/* Multi-threaded C11/C17 CSR row gather kernel (`csr-gather` companion baseline).
 *
 * Provides two-pass lock-free parallel row gathering from an in-memory CSR matrix with optional
 * column subset remapping (`col_map[col] >= 0`), supporting int32/int64 indptr & indices and
 * 4-byte or 8-byte data payloads across POSIX (`pthread`) and Windows (`_beginthreadex`).
 */

#include <stdint.h>
#include <stdlib.h>
#include <string.h>

#ifdef _WIN32
#ifndef WIN32_LEAN_AND_MEAN
#define WIN32_LEAN_AND_MEAN
#endif
#include <windows.h>
#include <process.h>
#define SSCM_BENCH_EXPORT __declspec(dllexport)
#else
#include <pthread.h>
#define SSCM_BENCH_EXPORT
#endif

#ifdef _MSC_VER
#define SSCM_BENCH_INLINE static __forceinline
#else
#define SSCM_BENCH_INLINE static inline
#endif

typedef struct {
    int64_t r0;
    int64_t r1;
    const void *indptr;
    int ip_i64;
    const void *indices;
    int idx_i64;
    const uint8_t *data;
    int elem_bytes;
    const int64_t *sel_rows;
    const int32_t *col_map;
    const int64_t *global_cols; /* optional: map local col_map id back to global col id, or NULL */
    int64_t *out_counts;
    const int64_t *out_indptr;
    int32_t *out_indices;
    uint8_t *out_data;
} gather_job_t;

SSCM_BENCH_INLINE int64_t read_ip(const void *ip, int ip_i64, int64_t i) {
    return ip_i64 ? ((const int64_t *)ip)[i] : (int64_t)((const int32_t *)ip)[i];
}

SSCM_BENCH_INLINE int64_t read_idx(const void *idx, int idx_i64, int64_t p) {
    return idx_i64 ? ((const int64_t *)idx)[p] : (int64_t)((const int32_t *)idx)[p];
}

static void *count_worker(void *arg) {
    gather_job_t *j = (gather_job_t *)arg;
    for (int64_t k = j->r0; k < j->r1; ++k) {
        int64_t r = j->sel_rows[k];
        int64_t p0 = read_ip(j->indptr, j->ip_i64, r);
        int64_t p1 = read_ip(j->indptr, j->ip_i64, r + 1);
        if (j->col_map == NULL) {
            j->out_counts[k] = p1 - p0;
        } else {
            int64_t c = 0;
            for (int64_t p = p0; p < p1; ++p) {
                int64_t col = read_idx(j->indices, j->idx_i64, p);
                if (j->col_map[col] >= 0) {
                    ++c;
                }
            }
            j->out_counts[k] = c;
        }
    }
    return NULL;
}

static void *scatter_worker(void *arg) {
    gather_job_t *j = (gather_job_t *)arg;
    const int eb = j->elem_bytes;
    for (int64_t k = j->r0; k < j->r1; ++k) {
        int64_t r = j->sel_rows[k];
        int64_t p0 = read_ip(j->indptr, j->ip_i64, r);
        int64_t p1 = read_ip(j->indptr, j->ip_i64, r + 1);
        int64_t q = j->out_indptr[k];
        int64_t len = p1 - p0;
        if (len <= 0) {
            continue;
        }
        if (j->col_map == NULL) {
            if (!j->idx_i64) {
                memcpy(j->out_indices + q, ((const int32_t *)j->indices) + p0, (size_t)len * sizeof(int32_t));
            } else {
                const int64_t *src_i = ((const int64_t *)j->indices) + p0;
                for (int64_t t = 0; t < len; ++t) {
                    j->out_indices[q + t] = (int32_t)src_i[t];
                }
            }
            memcpy(j->out_data + (size_t)q * (size_t)eb, j->data + (size_t)p0 * (size_t)eb, (size_t)len * (size_t)eb);
        } else {
            int64_t w = q;
            if (eb == 4) {
                const uint32_t *sd = (const uint32_t *)j->data;
                uint32_t *dd = (uint32_t *)j->out_data;
                for (int64_t p = p0; p < p1; ++p) {
                    int64_t col = read_idx(j->indices, j->idx_i64, p);
                    int32_t mc = j->col_map[col];
                    if (mc >= 0) {
                        j->out_indices[w] = j->global_cols ? (int32_t)j->global_cols[mc] : mc;
                        dd[w] = sd[p];
                        ++w;
                    }
                }
            } else {
                const uint64_t *sd = (const uint64_t *)j->data;
                uint64_t *dd = (uint64_t *)j->out_data;
                for (int64_t p = p0; p < p1; ++p) {
                    int64_t col = read_idx(j->indices, j->idx_i64, p);
                    int32_t mc = j->col_map[col];
                    if (mc >= 0) {
                        j->out_indices[w] = j->global_cols ? (int32_t)j->global_cols[mc] : mc;
                        dd[w] = sd[p];
                        ++w;
                    }
                }
            }
        }
    }
    return NULL;
}

#ifdef _WIN32
typedef struct {
    void *(*fn)(void *);
    gather_job_t *job;
} win_worker_ctx_t;

static unsigned __stdcall win_worker_entry(void *arg) {
    win_worker_ctx_t *ctx = (win_worker_ctx_t *)arg;
    ctx->fn(ctx->job);
    return 0;
}
#endif

static void run_parallel(void *(*fn)(void *), gather_job_t *proto, int64_t n_rows, int nthreads) {
    if (n_rows <= 0) {
        return;
    }
    int nt = nthreads < 1 ? 1 : (nthreads > 64 ? 64 : nthreads);
    if (n_rows < 64 || nt == 1) {
        gather_job_t single = *proto;
        single.r0 = 0;
        single.r1 = n_rows;
        fn(&single);
        return;
    }
    if (nt > n_rows) {
        nt = (int)n_rows;
    }
    gather_job_t jobs[64];
#ifdef _WIN32
    HANDLE handles[64];
    win_worker_ctx_t ctxs[64];
    DWORD n_spawned = 0;
    for (int t = 0; t < nt; ++t) {
        jobs[t] = *proto;
        jobs[t].r0 = (n_rows * t) / nt;
        jobs[t].r1 = (n_rows * (t + 1)) / nt;
        if (t > 0) {
            ctxs[t].fn = fn;
            ctxs[t].job = &jobs[t];
            uintptr_t h = _beginthreadex(NULL, 0, win_worker_entry, &ctxs[t], 0, NULL);
            if (h != 0) {
                handles[n_spawned++] = (HANDLE)h;
            } else {
                fn(&jobs[t]);
            }
        }
    }
    fn(&jobs[0]);
    if (n_spawned > 0) {
        WaitForMultipleObjects(n_spawned, handles, TRUE, INFINITE);
        for (DWORD i = 0; i < n_spawned; ++i) {
            CloseHandle(handles[i]);
        }
    }
#else
    pthread_t threads[64];
    int spawned[64];
    for (int t = 0; t < nt; ++t) {
        jobs[t] = *proto;
        jobs[t].r0 = (n_rows * t) / nt;
        jobs[t].r1 = (n_rows * (t + 1)) / nt;
        spawned[t] = 0;
        if (t > 0) {
            if (pthread_create(&threads[t], NULL, fn, &jobs[t]) == 0) {
                spawned[t] = 1;
            } else {
                fn(&jobs[t]);
            }
        }
    }
    fn(&jobs[0]);
    for (int t = 1; t < nt; ++t) {
        if (spawned[t]) {
            pthread_join(threads[t], NULL);
        }
    }
#endif
}

SSCM_BENCH_EXPORT int64_t sscm_bench_csr_count(
    const void *indptr,
    int ip_i64,
    const void *indices,
    int idx_i64,
    const int64_t *sel_rows,
    int64_t n_sel,
    const int32_t *col_map,
    int nthreads,
    int64_t *out_indptr
) {
    out_indptr[0] = 0;
    if (n_sel <= 0) {
        return 0;
    }
    gather_job_t proto;
    memset(&proto, 0, sizeof(proto));
    proto.indptr = indptr;
    proto.ip_i64 = ip_i64;
    proto.indices = indices;
    proto.idx_i64 = idx_i64;
    proto.sel_rows = sel_rows;
    proto.col_map = col_map;
    proto.out_counts = out_indptr + 1;
    run_parallel(count_worker, &proto, n_sel, nthreads);

    int64_t acc = 0;
    for (int64_t k = 0; k < n_sel; ++k) {
        acc += out_indptr[k + 1];
        out_indptr[k + 1] = acc;
    }
    return acc;
}

SSCM_BENCH_EXPORT void sscm_bench_csr_scatter(
    const void *indptr,
    int ip_i64,
    const void *indices,
    int idx_i64,
    const void *data,
    int elem_bytes,
    const int64_t *sel_rows,
    int64_t n_sel,
    const int32_t *col_map,
    const int64_t *global_cols,
    int nthreads,
    const int64_t *out_indptr,
    int32_t *out_indices,
    void *out_data
) {
    if (n_sel <= 0 || out_indptr[n_sel] <= 0) {
        return;
    }
    gather_job_t proto;
    memset(&proto, 0, sizeof(proto));
    proto.indptr = indptr;
    proto.ip_i64 = ip_i64;
    proto.indices = indices;
    proto.idx_i64 = idx_i64;
    proto.data = (const uint8_t *)data;
    proto.elem_bytes = elem_bytes;
    proto.sel_rows = sel_rows;
    proto.col_map = col_map;
    proto.global_cols = global_cols;
    proto.out_indptr = out_indptr;
    proto.out_indices = out_indices;
    proto.out_data = (uint8_t *)out_data;
    run_parallel(scatter_worker, &proto, n_sel, nthreads);
}
