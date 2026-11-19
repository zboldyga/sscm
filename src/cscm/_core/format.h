/* format.h: Core constants, stream layout structures, Store, View, and worker scratch definitions
   for CSCM v1.0 (`spec/FORMAT.md`). */
#ifndef CSCM_FORMAT_H
#define CSCM_FORMAT_H

#include <stddef.h>
#include <stdint.h>
#include "port.h"

#define CSCM_ABI_VERSION      1
#define CSCM_VERSION_MAJOR    1
#define CSCM_VERSION_MINOR    0

/* Error codes returned by C11 core functions */
#define CSCM_OK               0
#define CSCM_EINVAL          -1
#define CSCM_ENOMEM          -2
#define CSCM_ECORRUPT        -3
#define CSCM_EINTR           -4
#define CSCM_EOVERFLOW       -5
#define CSCM_ENEG            -6
#define CSCM_ENONINT         -7

/* Input element kinds for `cscm_scan_csr_chunk` / `cscm_encode_csr` */
#define CSCM_IN_I32   0
#define CSCM_IN_U32   1
#define CSCM_IN_I64   2
#define CSCM_IN_U64   3
#define CSCM_IN_F32   4
#define CSCM_IN_F64   5
#define CSCM_IN_I16   6
#define CSCM_IN_U16   7
#define CSCM_IN_I8    8
#define CSCM_IN_U8    9
#define CSCM_IN_BOOL 10

/* Framing & bitstream limits (`spec/FORMAT.md`) */
#define CSCM_HEADER_BYTES     64
#define CSCM_AUX_TABLE_BYTES  480
#define CSCM_AUX_SEC_OFFSET   544
#define CSCM_PAD              64
#define CSCM_MAX_SEG          64
#define CSCM_MAX_K            22
#define CSCM_MAX_OPS          32

/* In-memory segment container tags (active segments gated by `R->seg_mask`) */
#define CSCM_TAG_BITMAP64     0
#define CSCM_TAG_SEF64        1  /* Present Strict-EF-64 (`2 * m <= U`, 0 bits when `m == U`) */
#define CSCM_TAG_ABSEF64      2  /* Absent Strict-EF-64 (`2 * m > U`, 0 bits when `m == U`) */

/* Speed guard for `Absent-SEF-64`: selected iff `ab * CSCM_ABSEF_GUARD_NUM <= bmb * CSCM_ABSEF_GUARD_DEN` */
#define CSCM_ABSEF_GUARD_NUM  5
#define CSCM_ABSEF_GUARD_DEN  4

/* Stream header flags (`spec/FORMAT.md` §1.1 & §1.2) */
#define CSCM_FLAG_POS_MODE        0x01u
#define CSCM_FLAG_GENE_NNZ_EXACT  0x02u
#define CSCM_FLAG_HAS_ROW_ORDER   0x04u
#define CSCM_FLAG_ROW_ORDER_U64   0x08u
#define CSCM_FLAG_CELL_EXC_U64    0x10u
#define CSCM_FLAG_GENE_NNZ_U64    0x20u
#define CSCM_DATA_FLAG_MASK       0x01u
#define CSCM_AUX_FLAG_MASK        0x3Fu

/* Output element kinds (`to_csr`, `to_csc`, `to_dense`) */
#define CSCM_OK_F64  0
#define CSCM_OK_F32  1
#define CSCM_OK_I64  2
#define CSCM_OK_U64  3
#define CSCM_OK_I32  4
#define CSCM_OK_U32  5
#define CSCM_OK_BOOL 6

/* Logical view value semantics */
#define CSCM_VT_F64  0
#define CSCM_VT_F32  1
#define CSCM_VT_INT  2
#define CSCM_VT_BOOL 3

static const uint8_t CSCM_MAGIC_DATA[8] = {'C', 'S', 'C', 'M', 'D', 'A', 'T', 0x01};
static const uint8_t CSCM_MAGIC_AUX[8]  = {'C', 'S', 'C', 'M', 'A', 'U', 'X', 0x01};

typedef struct {
    int32_t G;
    int32_t S;
    int32_t ndense;
    int32_t RG;
    int32_t band;
    uint32_t max_value;
    uint8_t pos_mode;
    uint8_t gene_nnz_exact;
    uint8_t has_row_order;
    int32_t seg_lo[CSCM_MAX_SEG + 1];
    uint8_t wm[CSCM_MAX_SEG];
    uint8_t wl[CSCM_MAX_SEG];
    const int32_t *src_of_stored; /* [G] stored col -> logical source col */
    const int32_t *stored_of_src; /* [G] logical source col -> stored col */
} cscm_layout;

typedef struct {
    cscm_layout L;
    int64_t n_rows;               /* N */
    int64_t n_cols;               /* G */
    uint64_t total_nnz;
    uint64_t payload_bytes;
    int64_t ng;                   /* ceil(N / RG) */
    uint32_t max_seg_u;           /* max_{0 <= s < S} (seg_lo[s+1] - seg_lo[s]) */
    const uint8_t *data;          /* points to record payload (64B after CSCMDAT header), followed by >= 64 zero bytes */
    const uint64_t *row_byte_off; /* [N + 1] */
    const uint32_t *cell_nnz;     /* [N] per stored row */
    const uint64_t *cell_total;   /* [N] per stored row */
    const uint64_t *gene_nnz_st;  /* [G] per stored column */
    const int64_t *row_of_stored; /* [N] stored row -> logical row, or NULL when identity */
    const int64_t *stored_of_row; /* [N] logical row -> stored row, or NULL when identity */
} cscm_store;

/* Zero-preserving Layer-1 + post-axis scale view over a `cscm_store`:
 *   value(ro, co) = r_post[ro] * phi_core(count(sr, sid); ro, co) * c_post[co]
 * where `sr` is the stored row for output row `ro` (`0 <= ro < n_out_rows`) and `sid` is the stored column
 * for output column `co` (`0 <= co < n_out_cols`). */
typedef struct {
    int64_t n_out_rows;
    int64_t n_out_cols;
    const int64_t *st_rows;       /* [n_out_rows] output row -> stored row in [0, N), or NULL when full logical rows */
    const int32_t *col_of_stored; /* [G] stored col -> output col in [0, n_out_cols) (-1 = dropped), or NULL when full cols */
    const int64_t *col_dup_ptr;   /* [G + 1] when has_dup_cols == 1, else NULL */
    const int32_t *col_dup_out;   /* [n_out_cols] output column indices per stored col when has_dup_cols == 1, else NULL */
    uint64_t want_mask;           /* bit s == 1 iff segment s contains >= 1 selected stored column */
    uint8_t seg_all[CSCM_MAX_SEG];/* 1 iff every stored col in segment s is selected exactly once */
    uint8_t is_full_rows;         /* 1 iff st_rows == NULL (all N rows in logical order) */
    uint8_t is_full_cols;         /* 1 iff all G columns in identity source order 0..G-1 */
    uint8_t has_dup_cols;         /* 1 iff >= 1 stored column maps to >= 2 output columns */
    uint8_t eval_mode;            /* CSCM_EVAL_RAW, CSCM_EVAL_LUT16, or CSCM_EVAL_INLINE */
    uint8_t vt;                   /* CSCM_VT_* logical dtype rounding semantics */
    uint8_t is_scale_log1p;       /* 1 iff eval_mode == LUT16 and phi_core is [ROWMUL|MUL]{0..2} -> LOG1P */
    uint8_t scale_s1_mode;        /* 0 = 1.0, 1 = op_vecs[0][ro], 2 = op_args[0] */
    uint8_t scale_s2_mode;        /* 0 = none, 1 = op_vecs[1][ro], 2 = op_args[1] */
    uint8_t log_base_mode;        /* 0 = natural ln, 1 = base 2, 2 = base 10 */

    int32_t nops;
    const int32_t *op_codes;      /* [nops] CSCM_OP_* */
    const double *op_args;        /* [nops] primary scalar parameter */
    const double *op_args2;       /* [nops] secondary scalar parameter (e.g. clip hi) */
    const double *const *op_vecs; /* [nops] per-op vector: [n_out_rows] for row ops, [G] (stored order!) for col ops when !has_dup_cols else [n_out_cols] */

    const double *r_post;         /* [n_out_rows] post-core row scale, or NULL */
    const double *c_post;         /* [n_out_cols] post-core col scale (logical output order), or NULL */
    const double *c_post_st;      /* [G] post-core col scale in stored-column order (when !has_dup_cols && c_post != NULL), else NULL */
} cscm_view;

/* Optional compression diagnostics accumulated during encoding */
typedef struct {
    uint64_t tab_mask;
    uint64_t tab_m[CSCM_MAX_SEG];
    uint64_t tab_tag[CSCM_MAX_SEG];
    uint64_t tab_L[CSCM_MAX_SEG];
    uint64_t pos_bits[CSCM_MAX_SEG];
    uint64_t val_bits[CSCM_MAX_SEG];
    uint64_t seg_nnz[CSCM_MAX_SEG];
    uint64_t n_tag[CSCM_MAX_SEG][3];
    uint64_t pad_bits;
    uint64_t n_vblocks;
    uint64_t n_all_ones;
    uint64_t n_k_ext;
    uint64_t n_ovf_mode0;
    uint64_t n_ovf_mode1;
    uint64_t n_ovf_entries;
} cscm_enc_stats;

/* Per-worker-thread scratch carved in O(1) from the persistent 64 MiB `cscm_arena` in `pool.h` */
typedef struct {
    uint32_t seg_buf;    /* >= max_seg_u + 128 (0 if unused) */
    size_t extra_bytes;  /* additional 64-byte-aligned bytes carved into `s->extra` */
} cscm_scratch_spec;

struct cscm_job;

typedef struct {
    uint32_t *ids;       /* [seg_buf] decoded local IDs */
    uint32_t *vals;      /* [seg_buf] decoded uint32 counts */
    uint32_t *aux;       /* [seg_buf] auxiliary uint32 workspace */
    uint32_t *x;         /* [seg_buf] Absent-EF absent IDs */
    uint64_t *qbm;       /* [(seg_buf + 63)/64 + 4] Absent-EF complement word bitmap */
    uint64_t *kr;        /* [(seg_buf + 63)/64 + 4] kept-rank mask */
    void *extra;         /* 64-byte-aligned kernel-specific scratch (`spec->extra_bytes`) */
    size_t qw;
    struct cscm_job *job;
    int caller;
    int slot;
    uint32_t ticks;
} cscm_scratch;

static inline uint32_t cscm_seg_u(const cscm_store *S, int s) {
    return (uint32_t)(S->L.seg_lo[s + 1] - S->L.seg_lo[s]);
}

static inline uint32_t cscm_seg_buf_len(const cscm_store *S) {
    uint32_t u = S->max_seg_u + 128u;
    return u < 256u ? 256u : u;
}

static inline int64_t cscm_view_stored_row(const cscm_store *S, const cscm_view *V, int64_t ro) {
    if (V->st_rows) return V->st_rows[ro];
    return S->stored_of_row ? S->stored_of_row[ro] : ro;
}

#endif /* CSCM_FORMAT_H */
