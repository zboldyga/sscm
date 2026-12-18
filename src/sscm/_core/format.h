/* format.h: Core constants, stream layout structures, Store, View, and worker scratch definitions
   for SSCM v1.0 (`spec/FORMAT.md`). */
#ifndef SSCM_FORMAT_H
#define SSCM_FORMAT_H

#include <stddef.h>
#include <stdint.h>
#include "port.h"

#define SSCM_ABI_VERSION      1
#define SSCM_VERSION_MAJOR    1
#define SSCM_VERSION_MINOR    0

/* Error codes returned by C11 core functions */
#define SSCM_OK               0
#define SSCM_EINVAL          -1
#define SSCM_ENOMEM          -2
#define SSCM_ECORRUPT        -3
#define SSCM_EINTR           -4
#define SSCM_EOVERFLOW       -5
#define SSCM_ENEG            -6
#define SSCM_ENONINT         -7

/* Input element kinds for `sscm_scan_csr_chunk` / `sscm_encode_csr` */
#define SSCM_IN_I32   0
#define SSCM_IN_U32   1
#define SSCM_IN_I64   2
#define SSCM_IN_U64   3
#define SSCM_IN_F32   4
#define SSCM_IN_F64   5
#define SSCM_IN_I16   6
#define SSCM_IN_U16   7
#define SSCM_IN_I8    8
#define SSCM_IN_U8    9
#define SSCM_IN_BOOL 10

/* Framing & bitstream limits (`spec/FORMAT.md`) */
#define SSCM_HEADER_BYTES     64
#define SSCM_AUX_TABLE_BYTES  480
#define SSCM_AUX_SEC_OFFSET   544
#define SSCM_PAD              64
#define SSCM_MAX_TILE_COLS    64
#define SSCM_MAX_K            22
#define SSCM_MAX_OPS          32

/* In-memory tile position container tags (active tile columns gated by `R->tile_mask`) */
#define SSCM_TAG_BITMAP64     0
#define SSCM_TAG_SEF64        1  /* Present Strict-EF-64 (`2 * m <= U`, 0 bits when `m == U`) */
#define SSCM_TAG_ABSEF64      2  /* Absent Strict-EF-64 (`2 * m > U`, 0 bits when `m == U`) */

/* Speed guard for `Absent-SEF-64`: selected iff `ab * SSCM_ABSEF_GUARD_NUM <= bmb * SSCM_ABSEF_GUARD_DEN` */
#define SSCM_ABSEF_GUARD_NUM  5
#define SSCM_ABSEF_GUARD_DEN  4

/* Stream header flags (`spec/FORMAT.md` §1.1 & §1.2) */
#define SSCM_FLAG_POS_MODE        0x01u
#define SSCM_FLAG_GENE_NNZ_EXACT  0x02u
#define SSCM_FLAG_HAS_ROW_ORDER   0x04u
#define SSCM_FLAG_ROW_TILES       0x40u
#define SSCM_DATA_FLAG_MASK       0x41u
#define SSCM_AUX_FLAG_MASK        0x47u
#define SSCM_MAX_TILE_ROW_SHIFT   6u
#define SSCM_MAX_TILE_ROWS        (1u << SSCM_MAX_TILE_ROW_SHIFT)

/* Unified Succinct `SSCMAUX\x01` section modes (`aux_codec.h`) */
#define SSCM_PFOR_CONST           0u
#define SSCM_PFOR_U24             1u
#define SSCM_PFOR_U64             2u

#define SSCM_SOS_SEF64             0u
#define SSCM_SOS_SEF64_DEAD_PACKED 1u
#define SSCM_SOS_RAW_I32           2u

/* Output element kinds (`to_csr`, `to_csc`, `to_dense`) */
#define SSCM_OK_F64  0
#define SSCM_OK_F32  1
#define SSCM_OK_I64  2
#define SSCM_OK_U64  3
#define SSCM_OK_I32  4
#define SSCM_OK_U32  5
#define SSCM_OK_BOOL 6

/* Logical view value semantics */
#define SSCM_VT_F64  0
#define SSCM_VT_F32  1
#define SSCM_VT_INT  2
#define SSCM_VT_BOOL 3

/* Row-scale vector storage kinds in `sscm_view` */
#define SSCM_VEC_RAW     0u
#define SSCM_VEC_SVEC    1u

/* Succinct Direct-Addressable Scale Vector (`SSCMSV01`) modes */
#define SSCM_SVEC_CONST  0u
#define SSCM_SVEC_FIXED  1u
#define SSCM_SVEC_DAC2   2u
#define SSCM_SVEC_DAC3   3u

static const uint8_t SSCM_MAGIC_DATA[8] = {'S', 'S', 'C', 'M', 'D', 'A', 'T', 0x01};
static const uint8_t SSCM_MAGIC_AUX[8]  = {'S', 'S', 'C', 'M', 'A', 'U', 'X', 0x01};
static const uint8_t SSCM_MAGIC_SVEC[8] = {'S', 'S', 'C', 'M', 'S', 'V', '0', '1'};

typedef struct {
    const uint8_t *dict_bytes; /* [n_dict * 8] IEEE-754 float64 LE palette (`blob + 64`) */
    const uint8_t *l0;         /* Level 0 packed words (`blob + l0_off`, followed by >= 64B zero pad) */
    const uint8_t *rk0;        /* Level 0 4-word superblock rank directory (`blob + rk0_off`) */
    const uint8_t *l1;         /* Level 1 packed words (`blob + l1_off`, followed by >= 64B zero pad) */
    const uint8_t *rk1;        /* Level 1 4-word superblock rank directory (`blob + rk1_off`) */
    const uint8_t *l2;         /* Level 2 packed words (`blob + l2_off`, followed by >= 64B zero pad) */
    uint64_t n_rows;           /* N */
    uint64_t n1;               /* escaped items from Level 0 */
    uint64_t n2;               /* escaped items from Level 1 */
    uint32_t n_dict;           /* U in 1..65536 */
    uint8_t mode;              /* SSCM_SVEC_{CONST,FIXED,DAC2,DAC3} */
    uint8_t b0;                /* 0 (CONST), 1..16 (FIXED), {1,2,4,8} (DAC2), {1,2,4} (DAC3) */
    uint8_t b1;                /* 0 (CONST/FIXED), 1..16 (DAC2), {1,2,4,8} (DAC3) */
    uint8_t b2;                /* 0 (CONST/FIXED/DAC2), 1..16 (DAC3) */
    uint8_t b0_shift;          /* log2(b0) in {0,1,2,3} for DAC2/DAC3 */
    uint8_t w0_shift;          /* 6 - b0_shift in {6,5,4,3} (lanes_per_u64 = 1 << w0_shift) */
    uint8_t b1_shift;          /* log2(b1) in {0,1,2,3} for DAC3 */
    uint8_t w1_shift;          /* 6 - b1_shift in {6,5,4,3} for DAC3 */
    uint32_t esc0;             /* (1u << b0) - 1u */
    uint32_t esc1;             /* (1u << b1) - 1u */
    int64_t row_off;           /* contiguous view start offset in [0, n_rows] when row_idx == NULL */
    const int64_t *row_idx;    /* [view_len] indirection into [0, n_rows), or NULL when contiguous */
} sscm_svec;

typedef struct {
    const uint8_t *hdr;           /* [16 * n_blk] block headers (`sec0 + 16`), or NULL when n_rows == 0 */
    const uint8_t *bits;          /* bitstream (`sec0 + 16 + 16 * n_blk`, followed by >= 64B zero pad) */
    uint64_t n_rows;              /* Np */
    uint64_t total_bytes;         /* off[Np] == data.payload_bytes */
    uint64_t bit_limit;           /* readable bit capacity of `bits` */
} sscm_lfor64;

typedef struct {
    const uint8_t *hdr;           /* block headers (`sec + 32`), or NULL when CONST or empty */
    const uint8_t *bits;          /* bitstream (`sec + bits_byte_off`, followed by >= 64B zero pad) */
    uint64_t n_total;             /* logical length n */
    uint64_t n_stored;            /* non-zero prefix length (0 <= n_stored <= n_total) */
    uint64_t const_val;           /* v0 when mode == SSCM_PFOR_CONST */
    uint64_t bit_limit;           /* readable bit capacity of `bits` */
    uint8_t mode;                 /* SSCM_PFOR_{CONST=0, U24=1, U64=2} */
} sscm_pfor64;

typedef struct {
    const uint8_t *base;          /* section 4 start (`sec4`), or NULL when G == 0 */
    const uint8_t *sef_base;      /* bitstream start (`sec4 + 16 + 8 * (n_runs + 1)`) for modes 0 & 1 */
    uint64_t run_bit_off[SSCM_MAX_TILE_COLS + 2]; /* [0..n_runs] bit offsets from sef_base */
    uint64_t total_bits;          /* total bitstream bits from sef_base */
    int32_t G;                    /* total columns */
    uint8_t mode;                 /* SSCM_SOS_{SEF64=0, SEF64_DEAD_PACKED=1, RAW_I32=2} */
    uint8_t n_runs;               /* 1..65 for mode 0; 0..64 for mode 1; 0 for mode 2 */
    uint8_t dead_bw;              /* bw32(G - 1) for mode 1, else 0 */
} sscm_sos_sec;

typedef struct {
    int32_t G;
    int32_t n_tile_cols;          /* active Tile Columns (<= SSCM_MAX_TILE_COLS) */
    int32_t ndense;
    int32_t RG;
    int32_t band;
    uint32_t max_value;
    uint8_t pos_mode;
    uint8_t gene_nnz_exact;
    uint8_t has_row_order;
    uint8_t tile_row_shift;       /* log2(tile_rows) in 0..6 (0 -> tile_rows=1, 1..6 -> tile_rows = 1 << tile_row_shift) */
    int32_t tile_col_cuts[SSCM_MAX_TILE_COLS + 1];
    uint8_t wm[SSCM_MAX_TILE_COLS];
    uint8_t wl[SSCM_MAX_TILE_COLS];
    const int32_t *src_of_stored; /* [G] stored col -> logical source col (NULL in Pure SEF mode) */
    const int32_t *stored_of_src; /* [G] encoder-only logical source col -> stored col (NULL on open) */
    uint16_t sef_guard_pct;       /* encoder-only: SEF-64 iff 100*sb < sef_guard_pct*bmb (0/100 -> 1.00) */
    uint16_t absef_guard_pct;     /* encoder-only: ABSEF-64 iff 100*ab <= absef_guard_pct*bmb (0/80 -> 0.80) */
} sscm_layout;

typedef struct {
    sscm_layout L;
    int64_t n_rows;               /* N logical rows */
    int64_t n_tile_rows;          /* ceil(N / tile_rows) Tile Row records (== N when L.tile_row_shift == 0) */
    int64_t n_cols;               /* G */
    uint64_t total_nnz;
    uint64_t payload_bytes;
    int64_t ng;                   /* ceil(n_tile_rows / RG) */
    uint32_t max_tile_u;          /* max_{0 <= s < n_tile_cols} ((tile_col_cuts[s+1] - tile_col_cuts[s]) << L.tile_row_shift) */
    uint32_t max_tile_row_nnz;    /* max_{0 <= tr < n_tile_rows} cell_nnz[tr] */
    const uint8_t *data;          /* points to record payload (64B after SSCMDAT header), followed by >= 64 zero bytes */
    const uint8_t *aux;           /* points to 64B SSCMAUX header, followed by payload + >= 64 zero bytes */
    sscm_lfor64 rbo;              /* Section 0: succinct LFOR-64 tile_row_byte_off[0 .. n_tile_rows] */
    sscm_pfor64 cnnz_pfor;        /* Section 1: succinct PFOR-64 cell_nnz[0 .. n_tile_rows) */
    sscm_pfor64 cexc_pfor;        /* Section 2: succinct PFOR-64 cell_excess[0 .. n_tile_rows) */
    sscm_pfor64 gnnz_pfor;        /* Section 3: succinct PFOR-64 gene_nnz_st[0 .. G) */
    sscm_sos_sec sos_sec;         /* Section 4: succinct Tile-SEF-64 / RAW_I32 src_of_stored[0 .. G) */
    sscm_pfor64 rord_pfor;        /* Section 5: succinct PFOR-64 row_of_stored[0 .. N) when L.has_row_order == 1 */
    const uint32_t *stored_of_row_u32; /* [N] logical row -> stored row when L.has_row_order && N <= 0xFFFFFFFF */
    const int64_t *stored_of_row_i64;  /* [N] logical row -> stored row when L.has_row_order && N > 0xFFFFFFFF */
} sscm_store;

/* Zero-preserving Layer-1 + post-axis scale view over a `sscm_store`:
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
    uint64_t want_mask;           /* bit s == 1 iff Tile Column s contains >= 1 selected stored column */
    uint8_t tile_col_all[SSCM_MAX_TILE_COLS];/* 1 iff every stored col in Tile Column s is selected exactly once */
    uint8_t is_full_rows;         /* 1 iff st_rows == NULL (all N rows in logical order) */
    uint8_t is_full_cols;         /* 1 iff all G columns in identity source order 0..G-1 */
    uint8_t has_dup_cols;         /* 1 iff >= 1 stored column maps to >= 2 output columns */
    uint8_t is_monotone_cols;     /* 1 iff selected columns are strictly ascending in source order (intra-tile order preserved) */
    uint8_t eval_mode;            /* SSCM_EVAL_RAW, SSCM_EVAL_LUT16, or SSCM_EVAL_INLINE */
    uint8_t vt;                   /* SSCM_VT_* logical dtype rounding semantics */
    uint8_t is_scale_log1p;       /* 1 iff eval_mode == LUT16 and phi_core is [ROWMUL|MUL]{0..2} -> LOG1P */
    uint8_t scale_s1_mode;        /* 0 = 1.0, 1 = op_vecs[0][ro], 2 = op_args[0] */
    uint8_t scale_s2_mode;        /* 0 = none, 1 = op_vecs[1][ro], 2 = op_args[1] */
    uint8_t log_base_mode;        /* 0 = natural ln, 1 = base 2, 2 = base 10 */

    int32_t nops;
    const int32_t *op_codes;      /* [nops] SSCM_OP_* */
    const double *op_args;        /* [nops] primary scalar parameter */
    const double *op_args2;       /* [nops] secondary scalar parameter (e.g. clip hi) */
    const double *const *op_vecs; /* [nops] per-op vector: [n_out_rows] for row ops, [G] (stored order!) for col ops when !has_dup_cols else [n_out_cols] */

    const double *r_post;         /* [n_out_rows] post-core row scale (or dict[n_dict] when r_post_kind != 0), or NULL */
    const double *c_post;         /* [n_out_cols] post-core col scale (logical output order), or NULL */
    const double *c_post_st;      /* [G] post-core col scale in stored-column order (when !has_dup_cols && c_post != NULL), else NULL */

    const void *const *op_vec_codes; /* [nops] `const sscm_svec *` when `op_vec_kinds[i] == SSCM_VEC_SVEC` */
    const uint8_t *op_vec_kinds;     /* [nops] SSCM_VEC_* (NULL -> all SSCM_VEC_RAW) */
    const void *r_post_codes;        /* `const sscm_svec *` when `r_post_kind == SSCM_VEC_SVEC` */
    uint8_t r_post_kind;             /* SSCM_VEC_* */
    uint8_t all_rows_strictly_nz;    /* 1 iff monotone positive chain with strictly nonzero row scales on all `n_out_rows` */
    const double *w1_dict;           /* optional [U] precomputed LUT16 `w1` for single dict-coded `op_vecs[0]` */
    const double *w1_row;            /* optional [n_out_rows] precomputed LUT16 `w1` for small minibatches (`<= 4096` rows) */
} sscm_view;

/* Optional compression diagnostics accumulated during encoding */
typedef struct {
    uint64_t tab_mask;
    uint64_t tab_m[SSCM_MAX_TILE_COLS];
    uint64_t tab_tag[SSCM_MAX_TILE_COLS];
    uint64_t tab_L[SSCM_MAX_TILE_COLS];
    uint64_t pos_bits[SSCM_MAX_TILE_COLS];
    uint64_t val_bits[SSCM_MAX_TILE_COLS];
    uint64_t tile_col_nnz[SSCM_MAX_TILE_COLS];
    uint64_t n_tag[SSCM_MAX_TILE_COLS][3];
    uint64_t pad_bits;
    uint64_t n_vblocks;
    uint64_t n_all_ones;
    uint64_t n_k_ext;
    uint64_t n_ovf_mode0;
    uint64_t n_ovf_mode1;
    uint64_t n_ovf_entries;
} sscm_enc_stats;

/* Per-worker-thread scratch carved in O(1) from the persistent 64 MiB `sscm_arena` in `pool.h` */
typedef struct {
    uint32_t tile_buf;    /* >= min(max_tile_row_nnz, max_tile_u) + 128 (0 if unused) */
    size_t extra_bytes;  /* additional 64-byte-aligned bytes carved into `s->extra` */
} sscm_scratch_spec;

struct sscm_job;

typedef struct {
    uint32_t *ids;       /* [tile_buf] decoded local IDs */
    uint32_t *vals;      /* [tile_buf] decoded uint32 counts */
    uint32_t *aux;       /* [tile_buf] auxiliary uint32 workspace */
    uint32_t *x;         /* [tile_buf] Absent-EF absent IDs */
    uint64_t *qbm;       /* [(tile_buf + 63)/64 + 4] Absent-EF complement word bitmap */
    uint64_t *kr;        /* [(tile_buf + 63)/64 + 4] kept-rank mask */
    void *extra;         /* 64-byte-aligned kernel-specific scratch (`spec->extra_bytes`) */
    size_t qw;
    struct sscm_job *job;
    int caller;
    int slot;
    uint32_t ticks;
} sscm_scratch;

static inline uint32_t sscm_tile_cols(const sscm_store *St, int s) {
    return (uint32_t)(St->L.tile_col_cuts[s + 1] - St->L.tile_col_cuts[s]);
}

static inline uint32_t sscm_tile_buf_len(const sscm_store *S) {
    uint32_t bound = (S->max_tile_row_nnz < S->max_tile_u) ? S->max_tile_row_nnz : S->max_tile_u;
    uint64_t u64 = (uint64_t)bound + 128ULL;
    if (u64 < 256ULL) u64 = 256ULL;
    if (u64 > 0x7FFFFFFFULL) u64 = 0x7FFFFFFFULL;
    return (uint32_t)u64;
}

static inline int64_t sscm_calc_n_tile_rows(int64_t n_rows, unsigned tile_row_shift) {
    return (n_rows > 0) ? (((n_rows - 1) >> tile_row_shift) + 1) : 0;
}

static inline int64_t sscm_stored_of_row_at(const sscm_store *S, int64_t lr) {
    if (S->stored_of_row_u32) return (int64_t)S->stored_of_row_u32[lr];
    if (S->stored_of_row_i64) return S->stored_of_row_i64[lr];
    return lr;
}

static inline int64_t sscm_view_stored_row(const sscm_store *S, const sscm_view *V, int64_t ro) {
    if (V->st_rows) return V->st_rows[ro];
    return sscm_stored_of_row_at(S, ro);
}

#endif /* SSCM_FORMAT_H */
