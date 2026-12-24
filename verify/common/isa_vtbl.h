/* isa_vtbl.h: Uniform C/C++-compatible vtable interface across CPU ISAs (Scalar C11, NEON, SVE,
 * AVX2, AVX-512) and GPU Warp/Wavefront emulators (Warp32, Wave64).
 */
#ifndef SSCM_VERIFY_ISA_VTBL_H
#define SSCM_VERIFY_ISA_VTBL_H

#include <stddef.h>
#include <stdint.h>

#if defined(__has_include)
#if __has_include("format.h")
#include "format.h"
#include "c_api.h"
#else
#include "../../src/sscm/_core/format.h"
#include "../../src/sscm/_core/c_api.h"
#endif
#else
#include "../../src/sscm/_core/format.h"
#include "../../src/sscm/_core/c_api.h"
#endif

#ifdef __cplusplus
extern "C" {
#endif

#ifndef SSCM_VALIDATE_C
typedef struct {
    uint32_t *stored_of_row_u32;
    int64_t *stored_of_row_i64;
    size_t heap_bytes;
} sscm_store_owned;
#endif

/*Layer-1 opcode constants (mirroring `val_eval.h` & `kernels.cu` for standalone C++ callers).*/
#ifndef SSCM_OP_ROWMUL
#define SSCM_OP_ROWMUL   1
#define SSCM_OP_COLMUL   2
#define SSCM_OP_MUL      3
#define SSCM_OP_LOG1P    4
#define SSCM_OP_EXPM1    5
#define SSCM_OP_SQRT     6
#define SSCM_OP_ASINH    7
#define SSCM_OP_POW      8
#define SSCM_OP_CLIP     9
#define SSCM_OP_GT      10
#define SSCM_OP_ABS     11
#define SSCM_OP_SIGN    12
#define SSCM_OP_FLOOR   13
#define SSCM_OP_CEIL    14
#define SSCM_OP_RINT    15
#define SSCM_OP_TRUNC    16
#define SSCM_OP_BOOL     17
#define SSCM_OP_INT_CAST 18
#endif

#ifndef SSCM_EVAL_RAW
#define SSCM_EVAL_RAW    0
#define SSCM_EVAL_LUT    1
#define SSCM_EVAL_INLINE 2
#endif

typedef struct sscm_isa_vtbl {
    const char *name;

    /* Deallocator matching this TU's allocator + cache purger (supports `oom_inject.h` interposition). */
    void (*buf_free)(void *ptr);
    void (*purge_caches)(void);

    /* 1. Store open, deep validation, metadata extraction & teardown */
    int (*open_and_validate_store)(
        const uint8_t *data_buf, size_t data_len,
        const uint8_t *aux_buf, size_t aux_len,
        int verify_checksum, sscm_store *St, sscm_store_owned *ow
    );
    int (*validate_grid_rows)(const sscm_store *St, int nthreads, int64_t *bad_row_out);
    void (*store_free)(sscm_store_owned *ow);
    int (*extract_store_meta)(
        const sscm_store *St,
        uint64_t *out_rbo,           /* [grid_rows + 1] or NULL */
        uint32_t *out_gr_nnz,        /* [grid_rows] or NULL */
        uint64_t *out_gr_sum,        /* [grid_rows] or NULL */
        uint64_t *out_col_nnz_st,    /* [n_cols] or NULL */
        int32_t *out_src_of_stored,  /* [n_cols] or NULL */
        int64_t *out_row_order       /* [n_rows] if has_row_order, or NULL */
    );
    int (*extract_provenance)(
        const sscm_store *St,
        const uint8_t **out_prov,
        size_t *out_prov_len
    );

    /* 2. Encoding, framing & Store-to-Store transcoders */
    int (*scan_csr_chunk)(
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
    );
    int (*encode_csr_payload)(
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
    );
    int (*frame_data_chunks)(
        const sscm_layout *L, uint64_t n_rows, uint64_t total_nnz,
        const uint8_t *const *chunks, const size_t *chunk_lens, size_t n_chunks,
        uint8_t **out_buf, size_t *out_framed_len
    );
    int (*build_aux)(
        const sscm_layout *L,
        int64_t N, uint64_t total_nnz,
        const uint32_t *row_byte_len,
        const uint32_t *grid_row_nnz,
        const uint64_t *grid_row_sum,
        const uint64_t *col_nnz_st,
        const int64_t *row_order,
        const uint8_t *prov_bytes,
        size_t prov_len,
        uint8_t **out_aux, size_t *out_aux_len
    );
    int (*scan_store_subset)(
        const sscm_store *St,
        const int64_t *st_rows, int64_t n_out_rows,
        const uint8_t *keep_col, uint64_t want_mask,
        int nthreads,
        uint64_t *out_gnnz_st,
        uint64_t *out_gsum_st,
        double *out_gsumsq_st,
        uint32_t *out_max_val
    );
    int (*transcode_rows)(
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
    );
    int (*shuffle_copy)(
        const sscm_store *src_St,
        const uint8_t *src_data, const uint64_t *src_off,
        const int64_t *src_rows, int64_t n_out_rows,
        uint8_t *dst_data, const uint64_t *dst_off,
        int nthreads
    );
    int (*pack_grid_rows_core)(
        const sscm_store *St,
        const int64_t *rows,
        size_t B,
        uint8_t *out_buf,
        size_t out_cap,
        uint64_t *out_rbo,
        uint32_t *out_gr_nnz,
        int nthreads,
        int64_t *out_bytes
    );

    /* 3. Succinct Scale Vector (`SSCMSV01`) */
    int (*encode_svec_f64)(
        const uint8_t *in_bytes, int64_t N, int nthreads, uint8_t **out_blob, size_t *out_len
    );
    int (*svec_init)(sscm_svec *sv, const uint8_t *blob, size_t blob_len, int full_check);
    uint32_t (*svec_get_raw)(const sscm_svec *sv, int64_t raw_ro);
    void (*svec_get_block64)(const sscm_svec *sv, int64_t ro0, int nb, uint16_t *out_codes);

    /* 4. Materializers & Token Packers */
    int (*to_dense)(
        const sscm_store *St, const sscm_view *V, void *out, int out_kind, int col_major, int nthreads
    );
    int (*to_csr)(
        const sscm_store *St, const sscm_view *V, int nz_only, int out_kind, int nthreads,
        int want_ip64, int64_t max_bytes,
        int *out_idx_i64, int64_t *out_nnz, int *out_over_limit,
        uint8_t **out_ip, size_t *out_ip_bytes,
        uint8_t **out_idx, size_t *out_idx_bytes,
        uint8_t **out_dat, size_t *out_dat_bytes
    );
    int (*to_csc)(
        const sscm_store *St, const sscm_view *V, int nz_only, int out_kind, int nthreads,
        int64_t *out_nnz,
        int64_t **out_ip,       /* [n_out_cols + 1] allocated by callee */
        int32_t **out_idx,      /* [nnz] allocated by callee */
        uint8_t **out_dat,      /* [nnz * elem_size] allocated by callee */
        size_t *out_dat_bytes
    );
    int (*pack_csr_tokens)(
        int64_t B, int64_t width, const int64_t *indptr,
        const int32_t *indices, const float *data_f32,
        int rank_top,
        int32_t *out_ids, float *out_vals, int32_t *out_lens
    );

    /* 5. Headless Row Cursor (`SSCM_HEADLESS_C_API_V1`) */
    const sscm_c_api_v1 *c_api;
    int (*decode_rows_via_c_api)(
        const sscm_store *St, const sscm_view *V,
        int want_vals, int nthreads,
        int64_t **out_indptr,   /* [n_out_rows + 1] allocated by callee */
        int32_t **out_indices,  /* [nnz] allocated by callee */
        double **out_data       /* [nnz] allocated by callee when want_vals != 0, else NULL */
    );

    /* 6. Compressed Reductions & Row Top-N */
    int (*reduce)(
        const sscm_store *St, const sscm_view *V, int nz_only, int nthreads,
        double *row_sum, double *row_sumsq, int64_t *row_nnz, double *row_min, double *row_max,
        double *col_sum, double *col_sumsq, int64_t *col_nnz, double *col_min, double *col_max
    );
    int (*reduce_u64)(
        const sscm_store *St, const sscm_view *V, int nthreads,
        uint64_t *row_sum, int64_t *row_nnz, uint32_t *row_min, uint32_t *row_max,
        uint64_t *col_sum, int64_t *col_nnz, uint32_t *col_min, uint32_t *col_max
    );
    int (*group_reduce)(
        const sscm_store *St, const sscm_view *V,
        const int32_t *codes, int32_t n_groups,
        const double *clip_hi, int clip_per_group, int nz_only, int nthreads,
        int64_t *out_nnz, double *out_sum, double *out_sumsq
    );
    int (*row_topn)(
        const sscm_store *St, const sscm_view *V,
        const int32_t *ns, int32_t nn, int nthreads,
        double *out
    );
    int (*scan_raw)(
        const sscm_store *St,
        const uint8_t *col_mask_src,
        int nthreads,
        uint64_t *out_gnnz_src,
        uint64_t *out_gsum_src,
        double *out_gsumsq_src,
        uint64_t *out_row_mask_sum
    );

    /* 7. Compressed Linear Algebra (`SpMM`, `rSpMM`, Sparse `SpMM`, `SpGEMM`, `gram_csr`) */
    int (*matmul)(
        const sscm_store *St, const sscm_view *V,
        const void *D, int64_t ldd, int ncols, int dtype_tag, int nthreads,
        void *Y, int64_t ldy
    );
    int (*rmatmul)(
        const sscm_store *St, const sscm_view *V,
        const void *U_mat, int64_t ldu, int ncols, int dtype_tag, int nthreads,
        void *Z, int64_t ldz
    );
    int (*matmul_sparse)(
        const sscm_store *St, const sscm_view *V,
        const int64_t *w_indptr, const int32_t *w_indices, const double *w_data, int64_t w_nnz,
        int ncols, int dtype_tag, int nthreads,
        void *Y, int64_t ldy
    );
    int (*rmatmul_sparse)(
        const sscm_store *St, const sscm_view *V,
        int64_t m_rows, const int64_t *w_indptr, const int32_t *w_indices, const double *w_data, int64_t w_nnz,
        int dtype_tag, int nthreads,
        void *Y, int64_t ldy
    );
    int (*matmul_sparse_csr)(
        const sscm_store *St, const sscm_view *V,
        const int64_t *m_indptr, const int32_t *m_indices, const double *m_data, int64_t m_nnz,
        int32_t ncols, int dtype_tag, int nthreads,
        int64_t *out_indptr,
        void **out_idx_buf, size_t *out_idx_bytes, int *out_is_i64,
        uint8_t **out_dat_buf, size_t *out_dat_bytes
    );
    int (*rmatmul_sparse_csr)(
        const sscm_store *St, const sscm_view *V,
        int64_t m_rows, const int64_t *w_indptr, const int32_t *w_indices, const double *w_data, int64_t w_nnz,
        int dtype_tag, int nthreads,
        int64_t *out_indptr,
        void **out_idx_buf, size_t *out_idx_bytes, int *out_is_i64,
        uint8_t **out_dat_buf, size_t *out_dat_bytes
    );
    int (*gram_csr)(
        int64_t nrows, int32_t ncols,
        const int64_t *indptr, const int32_t *indices, const void *data, int is_f32,
        int nthreads, double *accum_gram
    );
} sscm_isa_vtbl;

/* GPU Warp / Wavefront emulator vtable covering all 20 `SSCM_KERNEL` entrypoints in `kernels.cu`
 * plus CPU `tile_height > 1 -> 1` transcode matching `DeviceStore` (`_device_matrix.py:904-905`). */
typedef struct sscm_gpu_vtbl {
    const char *name;
    int warp_size; /* 32 for NVIDIA/RDNA Warp32, 64 for AMD CDNA Wave64 */

    void (*buf_free)(void *ptr);

    /* Kernels 1..4: `sscm_dense_{4w,8w}_{f32,f64}` */
    int (*to_dense)(
        const sscm_store *St, const sscm_view *V,
        const int32_t *rows_sel, int32_t nslot, /* rows_sel == NULL -> all V->n_out_rows */
        int is_f32, int nwarps, int split_y, int force_u64_rbo,
        void *out_dense, int32_t *out_gpu_err
    );

    /* Kernels 5..8: `sscm_csr_{4w,8w}_{f32,f64}` (unfiltered store columns, optional post-sort) */
    int (*to_csr_full)(
        const sscm_store *St, const sscm_view *V,
        const int32_t *rows_sel, int32_t nslot,
        int is_f32, int nwarps, int split_y, int sort_cols,
        int64_t **out_indptr, int32_t **out_indices, void **out_data, int64_t *out_nnz,
        int32_t *out_gpu_err
    );

    /* Kernels 9..11: `sscm_csr_sub_count_4w` + `sscm_csr_sub_fill_4w_{f32,f64}` */
    int (*to_csr_sub)(
        const sscm_store *St, const sscm_view *V,
        const int32_t *rows_sel, int32_t nslot,
        int nz_only, int is_f32, int sort_cols,
        int64_t **out_indptr, int32_t **out_indices, void **out_data, int64_t *out_nnz,
        int32_t *out_gpu_err
    );

    /* Kernel 12: `sscm_max_tok` */
    int (*max_tok)(
        const uint32_t *row_nnz, int32_t n_store_rows,
        const int32_t *rows_sel, int32_t nslot, int32_t cap_tok,
        int32_t *out_max_tok, int32_t *out_gpu_err
    );

    /* Kernels 12..14 + 21: `sscm_max_tok` (when `max_tokens <= 0`), `sscm_tok_{4w,8w}_f32` (monotone cols),
       and `sscm_pack_csr_tokens_4w` (permuted cols / `rank_top != 0`) */
    int (*read_tokens)(
        const sscm_store *St, const sscm_view *V,
        const int32_t *rows_sel, int32_t nslot,
        int32_t max_tokens, int32_t cap_tok, int nwarps, int split_y, int rank_top,
        int32_t *out_width, int32_t **out_ids, float **out_vals, int32_t **out_lengths,
        int32_t *out_gpu_err
    );

    /* Kernels 15..16: `sscm_spmm_4w_{f32,f64}` */
    int (*spmm)(
        const sscm_store *St, const sscm_view *V,
        const int32_t *rows_sel, int32_t nslot,
        const void *rhs, int32_t K, int is_f32,
        void *out_y, int32_t *out_gpu_err
    );

    /* Kernel 17: `sscm_rspmm_4w_f64` */
    int (*rspmm_f64)(
        const sscm_store *St, const sscm_view *V,
        const int32_t *rows_sel, int32_t nslot,
        const double *lhs_u, int32_t K,
        double *out_z, int32_t *out_gpu_err
    );

    /* Kernel 18: `sscm_reduce_4w` */
    int (*reduce)(
        const sscm_store *St, const sscm_view *V,
        const int32_t *rows_sel, int32_t nslot, int nz_only,
        double *row_sum, double *row_sumsq, int64_t *row_nnz,
        double *col_sum, double *col_sumsq, int64_t *col_nnz,
        int32_t *out_gpu_err
    );

    /* Kernels 19..20: `sscm_add_group_offset_{f32,f64}` */
    int (*add_group_offset)(
        void *io_dense, int32_t nslot, int64_t ncol,
        const int32_t *group_id, int32_t n_groups,
        const double *row_scale, const double *table,
        int is_f32
    );
} sscm_gpu_vtbl;

extern const sscm_isa_vtbl sscm_isa_scalar;
extern const sscm_isa_vtbl sscm_isa_neon;
extern const sscm_isa_vtbl sscm_isa_sve;
extern const sscm_isa_vtbl sscm_isa_avx2;
extern const sscm_isa_vtbl sscm_isa_avx512;

extern const sscm_gpu_vtbl sscm_gpu_warp32;
extern const sscm_gpu_vtbl sscm_gpu_wave64;

#if defined(__x86_64__) && (defined(__GNUC__) || defined(__clang__))
static inline void sscm_verify_cpuid_count(uint32_t leaf, uint32_t sub, uint32_t *eax, uint32_t *ebx, uint32_t *ecx, uint32_t *edx) {
    __asm__ volatile("cpuid" : "=a"(*eax), "=b"(*ebx), "=c"(*ecx), "=d"(*edx) : "a"(leaf), "c"(sub));
}
static inline uint64_t sscm_verify_xgetbv0(void) {
    uint32_t eax = 0u, edx = 0u;
    __asm__ volatile(".byte 0x0f, 0x01, 0xd0" : "=a"(eax), "=d"(edx) : "c"(0u));
    return ((uint64_t)edx << 32) | (uint64_t)eax;
}
static inline int sscm_runtime_has_avx2(void) {
    uint32_t a = 0u, b = 0u, c = 0u, d = 0u;
    sscm_verify_cpuid_count(0u, 0u, &a, &b, &c, &d);
    if (a < 7u) return 0;
    sscm_verify_cpuid_count(1u, 0u, &a, &b, &c, &d);
    /* OSXSAVE (bit 27), AVX (bit 28), FMA (bit 12), POPCNT (bit 23) */
    if ((c & ((1u << 27) | (1u << 28) | (1u << 12) | (1u << 23))) != ((1u << 27) | (1u << 28) | (1u << 12) | (1u << 23))) return 0;
    if ((sscm_verify_xgetbv0() & 0x6ULL) != 0x6ULL) return 0;
    sscm_verify_cpuid_count(7u, 0u, &a, &b, &c, &d);
    /* BMI1 (bit 3), AVX2 (bit 5), BMI2 (bit 8) */
    return ((b & ((1u << 3) | (1u << 5) | (1u << 8))) == ((1u << 3) | (1u << 5) | (1u << 8))) ? 1 : 0;
}
static inline int sscm_runtime_has_avx512(void) {
    if (!sscm_runtime_has_avx2()) return 0;
    if ((sscm_verify_xgetbv0() & 0xE6ULL) != 0xE6ULL) return 0;
    uint32_t a = 0u, b = 0u, c = 0u, d = 0u;
    sscm_verify_cpuid_count(7u, 0u, &a, &b, &c, &d);
    /* AVX512F (16), AVX512DQ (17), AVX512BW (30), AVX512VL (31) */
    const uint32_t need = (1u << 16) | (1u << 17) | (1u << 30) | (1u << 31);
    return ((b & need) == need) ? 1 : 0;
}
#else
static inline int sscm_runtime_has_avx2(void) { return 1; }
static inline int sscm_runtime_has_avx512(void) { return 1; }
#endif

#ifdef __cplusplus
}
#endif

#endif /* SSCM_VERIFY_ISA_VTBL_H */
