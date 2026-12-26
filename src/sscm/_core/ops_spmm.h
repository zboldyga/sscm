/* ops_spmm.h: SpMM (`sscm_matmul`), sparse-RHS SpMM (`sscm_matmul_sparse` & `sscm_matmul_sparse_csr`),
   transposed rSpMM (`sscm_rmatmul`), left-sparse rSpMM (`sscm_rspgemm_item_dispatch`), and symmetric CSR Gram (`sscm_gram_csr`). */
#ifndef SSCM_OPS_SPMM_H
#define SSCM_OPS_SPMM_H

#ifndef SSCM_KMC
#define SSCM_KMC 64
#endif
#ifndef SSCM_RMM_SEG_CAP
#define SSCM_RMM_SEG_CAP 16384u
#endif
#ifndef SSCM_RMM_TAPE_ROWS
#define SSCM_RMM_TAPE_ROWS 4096u
#endif
#ifndef SSCM_RMM_TAPE_NNZ
#define SSCM_RMM_TAPE_NNZ 65536u
#endif

typedef struct {
    const sscm_store *St;
    const sscm_view *V;
    int dtype_tag;        /* SSCM_OK_F64, SSCM_OK_F32, or SSCM_OK_I64 */
    int ncols;
    int fast_gt1;
    int cpost_in_wst;
    int wst_in_band;
    const void *D;        /* [n_out_cols * ldd] */
    int64_t ldd;
    const void *W_st;     /* [G * ncols] permuted RHS (pre-scaled by `c_post_st` iff `cpost_in_wst == 1`) */
    void *Y;              /* [n_out_rows * ldy] */
    int64_t ldy;
    int64_t block_rows;
    atomic_i32 err;
} sscm_matmul_ctx;

typedef struct {
    const sscm_store *St;
    const sscm_view *V;
    int dtype_tag;
    int ncols;
    int fast_gt1;
    int sv_in_band;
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
    atomic_i32 err;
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
    atomic_i32 err;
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
    int cpost_in_epilogue;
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
    Rloc.tile_pos[s] = R->tile_pos[s];
    Rloc.tile_end[s] = R->tile_end[s];
    Rloc.tile_nnz[s] = R->tile_nnz[s];
    Rloc.tag[s] = R->tag[s];
    return sscm_tile(buf, &Rloc, s, U, ids, NULL, sc, vpos);
}

/* IEEE-754 biased-exponent range predicates (pure integer bit-checks: zero FP traps, zero CBMC FPA overhead). */
SSCM_INLINE int sscm_f64_zero_or_exp_in(double x, unsigned exp_lo, unsigned exp_hi) {
    uint64_t u = vmath_f64_to_u64(x) & 0x7FFFFFFFFFFFFFFFULL;
    if (u == 0ULL) return 1;
    unsigned bexp = (unsigned)(u >> 52);
    return (bexp >= exp_lo) && (bexp <= exp_hi);
}

SSCM_INLINE int sscm_f64_pos_or_zero_exp_in(double x, unsigned exp_lo, unsigned exp_hi) {
    uint64_t u = vmath_f64_to_u64(x);
    if ((u & 0x7FFFFFFFFFFFFFFFULL) == 0ULL) return 1;
    if (u >> 63) return 0;
    unsigned bexp = (unsigned)((u >> 52) & 0x7FFULL);
    return (bexp >= exp_lo) && (bexp <= exp_hi);
}

SSCM_INLINE int sscm_f32_zero_or_exp_in(float x, unsigned exp_lo, unsigned exp_hi) {
    uint32_t u = vmath_f32_to_u32(x) & 0x7FFFFFFFu;
    if (u == 0u) return 1;
    unsigned bexp = (unsigned)(u >> 23);
    return (bexp >= exp_lo) && (bexp <= exp_hi);
}

static inline int sscm_rvec_exp_check(
    const double *ptr, uint8_t kind, const void *codes, int64_t n_rows,
    unsigned exp_lo, unsigned exp_hi, int require_nonneg
) {
    if (!ptr) return 1;
    int64_t len = (kind == SSCM_VEC_SVEC && codes)
                      ? (int64_t)((const sscm_svec *)codes)->n_dict
                      : n_rows;
    for (int64_t i = 0; i < len; i++) {
        int ok = require_nonneg
                     ? sscm_f64_pos_or_zero_exp_in(ptr[i], exp_lo, exp_hi)
                     : sscm_f64_zero_or_exp_in(ptr[i], exp_lo, exp_hi);
        if (!ok) return 0;
    }
    return 1;
}

/* Sound IEEE-754 binary64 precondition for factoring `V->c_post_st` into `W_st` (`SpMM`) or the
 * output epilogue (`rSpMM`): active `c_post_st` in `{0} U [2^-200, 2^201)` and pre-`c_post` values
 * `phi_core(x) * r_post` in `{0} U [2^-300, 2^301)`, preventing any overflow, subnormal underflow, or `0 * Inf`. */
static inline int sscm_can_factor_cpost_view(const sscm_store *St, const sscm_view *V) {
    if (!V->c_post || !V->c_post_st || V->eval_mode == SSCM_EVAL_INLINE ||
        V->has_dup_cols || V->vt != SSCM_VT_F64) {
        return 0;
    }
    for (uint64_t mk = V->want_mask; mk; mk &= mk - 1ULL) {
        int s = ctz64(mk);
        int32_t s0 = St->L.col_cuts[s], s1 = St->L.col_cuts[s + 1];
        for (int32_t sid = s0; sid < s1; sid++) {
            if (V->col_of_stored && V->col_of_stored[sid] < 0) continue;
            if (!sscm_f64_zero_or_exp_in(V->c_post_st[sid], 1023u - 200u, 1023u + 200u)) return 0;
        }
    }
    const int64_t N = V->n_out_rows;
    if (V->nops == 0) {
        return sscm_rvec_exp_check(V->r_post, V->r_post_kind, V->r_post_codes, N,
                                   1023u - 300u, 1023u + 268u, 0);
    }
    if (V->is_scale_log1p) {
        if (V->scale_s1_mode == 1u) {
            uint8_t k0 = V->op_vec_kinds ? V->op_vec_kinds[0] : SSCM_VEC_RAW;
            const void *c0 = V->op_vec_codes ? V->op_vec_codes[0] : NULL;
            if (!sscm_rvec_exp_check(V->op_vecs[0], k0, c0, N, 1023u - 120u, 1023u + 120u, 1)) return 0;
        } else if (V->scale_s1_mode == 2u) {
            if (!sscm_f64_pos_or_zero_exp_in(V->op_args[0], 1023u - 120u, 1023u + 120u)) return 0;
        }
        if (V->scale_s2_mode == 1u) {
            uint8_t k1 = V->op_vec_kinds ? V->op_vec_kinds[1] : SSCM_VEC_RAW;
            const void *c1 = V->op_vec_codes ? V->op_vec_codes[1] : NULL;
            if (!sscm_rvec_exp_check(V->op_vecs[1], k1, c1, N, 1023u - 120u, 1023u + 120u, 1)) return 0;
        } else if (V->scale_s2_mode == 2u) {
            if (!sscm_f64_pos_or_zero_exp_in(V->op_args[1], 1023u - 120u, 1023u + 120u)) return 0;
        }
        return sscm_rvec_exp_check(V->r_post, V->r_post_kind, V->r_post_codes, N,
                                   1023u - 50u, 1023u + 250u, 0);
    }
    if (V->nops == 1) {
        int32_t c0 = V->op_codes[0];
        double a0 = V->op_args[0];
        if (c0 == SSCM_OP_SQRT || c0 == SSCM_OP_ASINH || c0 == SSCM_OP_LOG1P ||
            (c0 == SSCM_OP_POW && isfinite(a0) && a0 > 0.0 && a0 <= 8.0)) {
            return sscm_rvec_exp_check(V->r_post, V->r_post_kind, V->r_post_codes, N,
                                       1023u - 290u, 1023u + 40u, 0);
        }
    }
    return 0;
}

static inline int sscm_umat_f64_in_band(const double *U_mat, int64_t ldu, int64_t n_rows, int ncols) {
    for (int64_t r = 0; r < n_rows; r++) {
        size_t off = (size_t)(r * ldu);
        for (int k = 0; k < ncols; k++) {
            if (!sscm_f64_zero_or_exp_in(U_mat[off + (size_t)k], 1023u - 350u, 1023u + 350u)) return 0;
        }
    }
    return 1;
}

static inline int sscm_spmm_rvec_max_bexp(
    const double *ptr, uint8_t kind, const void *codes, int64_t n_rows, int *out_all_zero
) {
    *out_all_zero = 1;
    if (!ptr) { *out_all_zero = 0; return 1023; }
    int64_t len = (kind == SSCM_VEC_SVEC && codes)
                      ? (int64_t)((const sscm_svec *)codes)->n_dict
                      : n_rows;
    unsigned mx = 0u;
    for (int64_t i = 0; i < len; i++) {
        uint64_t u = vmath_f64_to_u64(ptr[i]) & 0x7FFFFFFFFFFFFFFFULL;
        if (u == 0ULL) continue;
        unsigned bexp = (unsigned)(u >> 52);
        if (bexp == 2047u) return -1;
        if (bexp == 0u) bexp = 1u;
        if (*out_all_zero || bexp > mx) mx = bexp;
        *out_all_zero = 0;
    }
    return (int)mx;
}

static inline int sscm_spmm_cpost_max_bexp(
    const sscm_store *St, const sscm_view *V, int *out_all_zero
) {
    *out_all_zero = 1;
    if (!V->c_post) { *out_all_zero = 0; return 1023; }
    unsigned mx = 0u;
    if (V->has_dup_cols || !V->c_post_st) {
        for (int64_t co = 0; co < V->n_out_cols; co++) {
            uint64_t u = vmath_f64_to_u64(V->c_post[co]) & 0x7FFFFFFFFFFFFFFFULL;
            if (u == 0ULL) continue;
            unsigned bexp = (unsigned)(u >> 52);
            if (bexp == 2047u) return -1;
            if (bexp == 0u) bexp = 1u;
            if (*out_all_zero || bexp > mx) mx = bexp;
            *out_all_zero = 0;
        }
        return (int)mx;
    }
    for (uint64_t mk = V->want_mask; mk; mk &= mk - 1ULL) {
        int s = ctz64(mk);
        int32_t s0 = St->L.col_cuts[s], s1 = St->L.col_cuts[s + 1];
        for (int32_t sid = s0; sid < s1; sid++) {
            if (V->col_of_stored && V->col_of_stored[sid] < 0) continue;
            uint64_t u = vmath_f64_to_u64(V->c_post_st[sid]) & 0x7FFFFFFFFFFFFFFFULL;
            if (u == 0ULL) continue;
            unsigned bexp = (unsigned)(u >> 52);
            if (bexp == 2047u) return -1;
            if (bexp == 0u) bexp = 1u;
            if (*out_all_zero || bexp > mx) mx = bexp;
            *out_all_zero = 0;
        }
    }
    return (int)mx;
}

static inline int sscm_spmm_rvec_minmax(
    const double *ptr, uint8_t kind, const void *codes, int64_t n_rows,
    double *out_lo, double *out_hi
) {
    if (!ptr) return 0;
    int64_t len = (kind == SSCM_VEC_SVEC && codes)
                      ? (int64_t)((const sscm_svec *)codes)->n_dict
                      : n_rows;
    if (len <= 0) { *out_lo = 0.0; *out_hi = 0.0; return 1; }
    double mn = ptr[0], mx = ptr[0];
    if (!isfinite(mn)) return 0;
    for (int64_t i = 1; i < len; i++) {
        double v = ptr[i];
        if (!isfinite(v)) return 0;
        if (v < mn) mn = v;
        if (v > mx) mx = v;
    }
    *out_lo = mn;
    *out_hi = mx;
    return 1;
}

static inline int sscm_spmm_cvec_minmax(
    const sscm_store *St, const sscm_view *V, const double *vec, int vec_is_logical,
    double *out_lo, double *out_hi
) {
    if (!vec) return 0;
    int any = 0;
    double mn = 0.0, mx = 0.0;
    if (vec_is_logical) {
        for (int64_t co = 0; co < V->n_out_cols; co++) {
            double v = vec[co];
            if (!isfinite(v)) return 0;
            if (!any) { mn = mx = v; any = 1; }
            else { if (v < mn) mn = v; if (v > mx) mx = v; }
        }
    } else {
        for (uint64_t mk = V->want_mask; mk; mk &= mk - 1ULL) {
            int s = ctz64(mk);
            int32_t s0 = St->L.col_cuts[s], s1 = St->L.col_cuts[s + 1];
            for (int32_t sid = s0; sid < s1; sid++) {
                if (V->col_of_stored && V->col_of_stored[sid] < 0) continue;
                double v = vec[sid];
                if (!isfinite(v)) return 0;
                if (!any) { mn = mx = v; any = 1; }
                else { if (v < mn) mn = v; if (v > mx) mx = v; }
            }
        }
    }
    *out_lo = mn;
    *out_hi = mx;
    return 1;
}

static inline int sscm_spmm_mul_interval(double *lo, double *hi, double b_lo, double b_hi) {
    if (!isfinite(b_lo) || !isfinite(b_hi)) return 0;
    double p0 = (*lo) * b_lo;
    double p1 = (*lo) * b_hi;
    double p2 = (*hi) * b_lo;
    double p3 = (*hi) * b_hi;
    if (!isfinite(p0) || !isfinite(p1) || !isfinite(p2) || !isfinite(p3)) return 0;
    double mn = p0, mx = p0;
    if (p1 < mn) mn = p1;
    if (p1 > mx) mx = p1;
    if (p2 < mn) mn = p2;
    if (p2 > mx) mx = p2;
    if (p3 < mn) mn = p3;
    if (p3 > mx) mx = p3;
    *lo = mn;
    *hi = mx;
    return 1;
}

/* Sound upper-amplitude check guaranteeing that when RHS entries are in-band (`|b_t| < 2^451` in `f64`,
 * `|b_t| < 2^41` in `f32`), every evaluated View entry `a_t` is finite with `|a_t| <= 2^499` (`f64`) or
 * `<= 2^54` (`f32`), so `sum_{t=1}^k |a_t b_t| < 2^982 << DBL_MAX` (`f64`) / `< 2^119 << FLT_MAX` (`f32`)
 * cannot overflow in ANY column permutation or `acc1` accumulation order. */
static inline int sscm_spmm_view_amp_ok(const sscm_store *St, const sscm_view *V, int dtype_tag) {
    if (dtype_tag == SSCM_OK_F32) {
        if ((uint64_t)V->n_out_cols >= (1ULL << 24) || (uint32_t)St->L.n_cols >= (1u << 24)) return 0;
    } else if (dtype_tag == SSCM_OK_F64) {
        if ((uint64_t)V->n_out_cols >= (1ULL << 31)) return 0;
    } else {
        return 1;
    }

    if (V->nops == 0) {
        if (!V->r_post && !V->c_post) return 1;
        int rz = 0, cz = 0;
        int rb = sscm_spmm_rvec_max_bexp(V->r_post, V->r_post_kind, V->r_post_codes, V->n_out_rows, &rz);
        if (rb < 0) return 0;
        int cb = sscm_spmm_cpost_max_bexp(St, V, &cz);
        if (cb < 0) return 0;
        if ((V->r_post && rz) || (V->c_post && cz)) return 1;
        uint32_t max_v = (St->L.max_value >= 1u) ? St->L.max_value : 0xFFFFFFFFu;
        int eb_x = (int)sscm_bw32(max_v);
        int r_term = V->r_post ? (rb - 1023 + 1) : 0;
        int c_term = V->c_post ? (cb - 1023 + 1) : 0;
        if (V->r_post && (eb_x + r_term > 1020)) return 0;
        int tot_exp = eb_x + r_term + c_term;
        int lim_exp = (dtype_tag == SSCM_OK_F32) ? 54 : ((V->vt == SSCM_VT_F32) ? 126 : 499);
        return tot_exp <= lim_exp;
    }

    double lo = 1.0;
    double hi = (St->L.max_value >= 1u) ? (double)St->L.max_value : 4294967295.0;
    for (int32_t i = 0; i < V->nops; i++) {
        int32_t code = V->op_codes[i];
        double a = V->op_args ? V->op_args[i] : 0.0;
        switch (code) {
        case SSCM_OP_ROWMUL: {
            if (!V->op_vecs) return 0;
            uint8_t k = V->op_vec_kinds ? V->op_vec_kinds[i] : SSCM_VEC_RAW;
            const void *c = V->op_vec_codes ? V->op_vec_codes[i] : NULL;
            double vlo = 0.0, vhi = 0.0;
            if (!sscm_spmm_rvec_minmax(V->op_vecs[i], k, c, V->n_out_rows, &vlo, &vhi)) return 0;
            if (!sscm_spmm_mul_interval(&lo, &hi, vlo, vhi)) return 0;
            break;
        }
        case SSCM_OP_COLMUL: {
            if (!V->op_vecs) return 0;
            double vlo = 0.0, vhi = 0.0;
            if (!sscm_spmm_cvec_minmax(St, V, V->op_vecs[i], (int)V->has_dup_cols, &vlo, &vhi)) return 0;
            if (!sscm_spmm_mul_interval(&lo, &hi, vlo, vhi)) return 0;
            break;
        }
        case SSCM_OP_MUL:
            if (!sscm_spmm_mul_interval(&lo, &hi, a, a)) return 0;
            break;
        case SSCM_OP_LOG1P: {
            if (!(lo > -1.0)) return 0;
            double y0 = vmath_scalar_log1p_f64(lo);
            double y1 = vmath_scalar_log1p_f64(hi);
            if (a == 2.0) { y0 *= SSCM_INV_LN2; y1 *= SSCM_INV_LN2; }
            else if (a == 10.0) { y0 *= SSCM_INV_LN10; y1 *= SSCM_INV_LN10; }
            if (!isfinite(y0) || !isfinite(y1)) return 0;
            lo = y0 - (1e-12 * fabs(y0) + 1e-15);
            hi = y1 + (1e-12 * fabs(y1) + 1e-15);
            break;
        }
        case SSCM_OP_EXPM1: {
            double s0 = lo, s1 = hi;
            if (a == 2.0) { s0 *= SSCM_LN2; s1 *= SSCM_LN2; }
            else if (a == 10.0) { s0 *= SSCM_LN10; s1 *= SSCM_LN10; }
            if (!isfinite(s0) || !isfinite(s1) || s1 > 700.0) return 0;
            double y0 = vmath_scalar_expm1_f64(s0);
            double y1 = vmath_scalar_expm1_f64(s1);
            if (!isfinite(y0) || !isfinite(y1)) return 0;
            lo = y0 - (1e-12 * fabs(y0) + 1e-15);
            hi = y1 + (1e-12 * fabs(y1) + 1e-15);
            break;
        }
        case SSCM_OP_SQRT:
            if (lo < 0.0) return 0;
            lo = sqrt(lo);
            hi = sqrt(hi);
            break;
        case SSCM_OP_ASINH: {
            double y0 = vmath_scalar_asinh_f64(lo);
            double y1 = vmath_scalar_asinh_f64(hi);
            if (!isfinite(y0) || !isfinite(y1)) return 0;
            lo = y0 - (1e-12 * fabs(y0) + 1e-15);
            hi = y1 + (1e-12 * fabs(y1) + 1e-15);
            break;
        }
        case SSCM_OP_POW: {
            if (!(a > 0.0) || !isfinite(a) || lo < 0.0) return 0;
            double y0 = (lo == 0.0) ? 0.0 : vmath_scalar_pow_f64(lo, a);
            double y1 = (hi == 0.0) ? 0.0 : vmath_scalar_pow_f64(hi, a);
            if (!isfinite(y0) || !isfinite(y1)) return 0;
            lo = 0.0;
            if (y0 > 0.0) lo = y0 * (1.0 - 1e-12);
            hi = y1 * (1.0 + 1e-12) + 1e-15;
            break;
        }
        case SSCM_OP_CLIP: {
            double c_hi = V->op_args2 ? V->op_args2[i] : 0.0;
            if (isnan(a) || isnan(c_hi)) return 0;
            if (lo < a) lo = a;
            if (hi < a) hi = a;
            if (lo > c_hi) lo = c_hi;
            if (hi > c_hi) hi = c_hi;
            if (!isfinite(lo) || !isfinite(hi)) return 0;
            break;
        }
        case SSCM_OP_GT:
        case SSCM_OP_BOOL:
            lo = 0.0;
            hi = 1.0;
            break;
        case SSCM_OP_ABS: {
            double m0 = fabs(lo), m1 = fabs(hi);
            double n_hi = (m0 >= m1) ? m0 : m1;
            double n_lo = (lo <= 0.0 && hi >= 0.0) ? 0.0 : ((m0 <= m1) ? m0 : m1);
            lo = n_lo;
            hi = n_hi;
            break;
        }
        case SSCM_OP_SIGN:
            lo = -1.0;
            hi = 1.0;
            break;
        case SSCM_OP_FLOOR:
            lo = floor(lo);
            hi = floor(hi);
            break;
        case SSCM_OP_CEIL:
            lo = ceil(lo);
            hi = ceil(hi);
            break;
        case SSCM_OP_RINT:
        case SSCM_OP_TRUNC:
            lo = floor(lo);
            hi = ceil(hi);
            break;
        case SSCM_OP_INT_CAST: {
            int im = (int)a;
            if (im == 9) {
                if (!(fabs(lo) <= 0x1p126 && fabs(hi) <= 0x1p126)) return 0;
                lo -= 1e-6 * fabs(lo);
                hi += 1e-6 * fabs(hi);
            } else if (im >= 1 && im <= 6) {
                lo = -4294967296.0;
                hi = 4294967296.0;
            } else if (im == 7 || im == 8) {
                lo = -18446744073709551616.0;
                hi = 18446744073709551616.0;
            } else {
                return 0;
            }
            break;
        }
        default:
            return 0;
        }
        if (!isfinite(lo) || !isfinite(hi)) return 0;
    }

    if (V->r_post) {
        double rlo = 0.0, rhi = 0.0;
        if (!sscm_spmm_rvec_minmax(V->r_post, V->r_post_kind, V->r_post_codes, V->n_out_rows, &rlo, &rhi)) return 0;
        if (!sscm_spmm_mul_interval(&lo, &hi, rlo, rhi)) return 0;
    }
    if (V->c_post) {
        const double *cv = (V->has_dup_cols || !V->c_post_st) ? V->c_post : V->c_post_st;
        double clo = 0.0, chi = 0.0;
        if (!sscm_spmm_cvec_minmax(St, V, cv, (int)(V->has_dup_cols || !V->c_post_st), &clo, &chi)) return 0;
        if (!sscm_spmm_mul_interval(&lo, &hi, clo, chi)) return 0;
    }

    double max_abs = (fabs(lo) >= fabs(hi)) ? fabs(lo) : fabs(hi);
    if (!isfinite(max_abs)) return 0;
    if (dtype_tag == SSCM_OK_F32) return max_abs <= 0x1p54;
    if (V->vt == SSCM_VT_F32 && !(max_abs <= 0x1p126)) return 0;
    return max_abs <= 0x1p499;
}

static inline int sscm_spmm_stored_is_logical_asc(const sscm_store *St, const sscm_view *V) {
    if (V->has_dup_cols) return 0;
    int32_t prev_co = -1;
    for (uint64_t mk = V->want_mask; mk; mk &= mk - 1ULL) {
        int s = ctz64(mk);
        int32_t s0 = St->L.col_cuts[s], s1 = St->L.col_cuts[s + 1];
        for (int32_t sid = s0; sid < s1; sid++) {
            int32_t co = V->col_of_stored ? V->col_of_stored[sid] : St->L.src_of_stored[sid];
            if (co < 0) continue;
            if (co <= prev_co) return 0;
            prev_co = co;
        }
    }
    return 1;
}

static inline int sscm_spmm_dense_rhs_in_band(
    const void *D, int64_t ldd, int64_t n_out_cols, int ncols, int32_t G, int dtype_tag
) {
    if (dtype_tag == SSCM_OK_F32) {
        if (G >= (1 << 24) || n_out_cols >= (1LL << 24)) return 0;
        const float *src = (const float *)D;
        for (int64_t co = 0; co < n_out_cols; co++) {
            size_t off = (size_t)(co * ldd);
            for (int k = 0; k < ncols; k++) {
                if (!sscm_f32_zero_or_exp_in(src[off + (size_t)k], 127u - 40u, 127u + 40u)) return 0;
            }
        }
        return 1;
    }
    const double *src = (const double *)D;
    for (int64_t co = 0; co < n_out_cols; co++) {
        size_t off = (size_t)(co * ldd);
        for (int k = 0; k < ncols; k++) {
            if (!sscm_f64_zero_or_exp_in(src[off + (size_t)k], 1023u - 450u, 1023u + 450u)) return 0;
        }
    }
    return 1;
}

static inline int sscm_spmm_sparse_rhs_in_band(
    const double *w_data, int64_t used_nnz, int32_t G, int dtype_tag
) {
    if (dtype_tag == SSCM_OK_F32) {
        if (G >= (1 << 24)) return 0;
        for (int64_t p = 0; p < used_nnz; p++) {
            if (!sscm_f32_zero_or_exp_in((float)w_data[p], 127u - 40u, 127u + 40u)) return 0;
        }
        return 1;
    }
    for (int64_t p = 0; p < used_nnz; p++) {
        if (!sscm_f64_zero_or_exp_in(w_data[p], 1023u - 450u, 1023u + 450u)) return 0;
    }
    return 1;
}

static inline int sscm_spmm_nonfast_needs_logical_order(
    const sscm_store *St, const sscm_view *V, const void *D, int64_t ldd, int ncols, int dtype_tag
) {
    if (dtype_tag != SSCM_OK_F32 && dtype_tag != SSCM_OK_F64) return 0;
    if (sscm_spmm_stored_is_logical_asc(St, V)) return 0;
    if (sscm_spmm_dense_rhs_in_band(D, ldd, V->n_out_cols, ncols, St->L.n_cols, dtype_tag) &&
        sscm_spmm_view_amp_ok(St, V, dtype_tag)) {
        return 0;
    }
    return 1;
}

static inline int sscm_spmm_sparse_nonfast_needs_logical_order(
    const sscm_store *St, const sscm_view *V, const double *w_data, int64_t used_nnz, int dtype_tag
) {
    if (dtype_tag != SSCM_OK_F32 && dtype_tag != SSCM_OK_F64) return 0;
    if (sscm_spmm_stored_is_logical_asc(St, V)) return 0;
    if (sscm_spmm_sparse_rhs_in_band(w_data, used_nnz, St->L.n_cols, dtype_tag) &&
        sscm_spmm_view_amp_ok(St, V, dtype_tag)) {
        return 0;
    }
    return 1;
}

#define SSCM_SCALAR float
#define SSCM_SFX(name) name##_f32
#include "ops_spmm_tmpl.h"

#define SSCM_SCALAR double
#define SSCM_SFX(name) name##_f64
#include "ops_spmm_tmpl.h"

/* ---------------------------------------------------------------- 1. SpMM (`sscm_matmul`: Y = V @ D) */

typedef struct {
    const sscm_store *St;
    const sscm_view *V;
    int dtype_tag;
    int is_sparse_rhs;
    int ncols;
    const void *D;
    int64_t ldd;
    const int64_t *w_indptr;
    const int32_t *w_indices;
    const double *w_data;
    void *Y;
    int64_t ldy;
    int64_t block_rows;
    atomic_i32 err;
} sscm_spmm_logical_ctx;

static inline int sscm_spmm_logical_grow(
    uint64_t **p_keys, const uint64_t *stk_k,
    uint64_t **p_tmp, const uint64_t *stk_t,
    double **p_vals, const double *stk_v,
    size_t *p_cap, size_t cur_n, size_t need
) {
    if (need <= *p_cap) return SSCM_OK;
#ifdef __CPROVER__
    (void)p_keys; (void)stk_k; (void)p_tmp; (void)stk_t; (void)p_vals; (void)stk_v; (void)cur_n;
#ifndef SSCM_CBMC_COVER_PASS
    __CPROVER_assert(need <= *p_cap, "cbmc small-store spmm logical entries <= 64");
#endif
    return SSCM_OK;
#else
    size_t nc = (*p_cap < 256u) ? 256u : (*p_cap + (*p_cap >> 1));
    if (nc < need) nc = need;
    uint64_t *nk = (*p_keys == stk_k) ? (uint64_t *)malloc(nc * sizeof(uint64_t))
                                      : (uint64_t *)realloc(*p_keys, nc * sizeof(uint64_t));
    if (nk) {
        if (*p_keys == stk_k && cur_n > 0u) memcpy(nk, stk_k, cur_n * sizeof(uint64_t));
        *p_keys = nk;
    }
    uint64_t *nt = (*p_tmp == stk_t) ? (uint64_t *)malloc(nc * sizeof(uint64_t))
                                     : (uint64_t *)realloc(*p_tmp, nc * sizeof(uint64_t));
    if (nt) *p_tmp = nt;
    double *nv = (*p_vals == stk_v) ? (double *)malloc(nc * sizeof(double))
                                    : (double *)realloc(*p_vals, nc * sizeof(double));
    if (nv) {
        if (*p_vals == stk_v && cur_n > 0u) memcpy(nv, stk_v, cur_n * sizeof(double));
        *p_vals = nv;
    }
    if (!nk || !nt || !nv) return SSCM_ENOMEM;
    *p_cap = nc;
    return SSCM_OK;
#endif
}

static inline int sscm_spmm_logical_emit(
    const sscm_spmm_logical_ctx *ctx, sscm_row_lut *lut, int64_t ro, int32_t sid, uint32_t rx,
    uint64_t **p_keys, const uint64_t *stk_k,
    uint64_t **p_tmp, const uint64_t *stk_t,
    double **p_vals, const double *stk_v,
    size_t *p_cap, size_t *io_n, int32_t *io_prev_co, int *io_sorted
) {
    const sscm_store *St = ctx->St;
    const sscm_view *V = ctx->V;
    int64_t d_cnt = 1, d0 = 0;
    int use_dup = 0;
    int32_t single_co = 0;
    if (!V->col_of_stored) {
        single_co = St->L.src_of_stored[sid];
    } else if (!V->has_dup_cols) {
        single_co = V->col_of_stored[sid];
        if (single_co < 0) return SSCM_OK;
    } else {
        int64_t d1 = V->col_dup_ptr[sid + 1];
        d0 = V->col_dup_ptr[sid];
        d_cnt = d1 - d0;
        if (d_cnt <= 0) return SSCM_OK;
        use_dup = 1;
    }

    size_t n_ent = *io_n;
    if (sscm_spmm_logical_grow(p_keys, stk_k, p_tmp, stk_t, p_vals, stk_v, p_cap, n_ent, n_ent + (size_t)d_cnt) != SSCM_OK) {
        return SSCM_ENOMEM;
    }
    uint64_t *keys = *p_keys;
    double *vals_d = *p_vals;
    int32_t prev_co = *io_prev_co;
    int sorted = *io_sorted;

    for (int64_t d = 0; d < d_cnt; d++) {
        int32_t co = use_dup ? V->col_dup_out[d0 + d] : single_co;
        if (ctx->is_sparse_rhs && ctx->w_indptr[co] >= ctx->w_indptr[co + 1]) continue;
        double vd = sscm_eval_entry(V, lut, ro, co, sid, rx);
        if (co <= prev_co) sorted = 0;
        prev_co = co;
        vals_d[n_ent] = vd;
        keys[n_ent] = ((uint64_t)(uint32_t)co << 32) | (uint32_t)n_ent;
        n_ent++;
    }
    *io_n = n_ent;
    *io_prev_co = prev_co;
    *io_sorted = sorted;
    return SSCM_OK;
}

#ifdef __CPROVER__
enum { SSCM_LOGICAL_SMALL_COLS = 8 };
#else
enum { SSCM_LOGICAL_SMALL_COLS = 64 };
#endif

static inline void sscm_spmm_logical_emit_small64(
    const sscm_spmm_logical_ctx *ctx, sscm_row_lut *lut, int64_t ro, int32_t sid, uint32_t rx,
    uint64_t *io_mask, double row_wv[SSCM_LOGICAL_SMALL_COLS]
) {
    const sscm_store *St = ctx->St;
    const sscm_view *V = ctx->V;
    const int32_t K_cols = (int32_t)V->n_out_cols;
    if (!V->col_of_stored) {
        int32_t co = St->L.src_of_stored[sid];
        if ((uint32_t)co >= (uint32_t)K_cols) return;
        if (ctx->is_sparse_rhs && ctx->w_indptr[co] >= ctx->w_indptr[co + 1]) return;
        row_wv[co] = sscm_eval_entry(V, lut, ro, co, sid, rx);
        *io_mask |= (1ULL << (uint32_t)co);
        return;
    }
    if (!V->has_dup_cols) {
        int32_t co = V->col_of_stored[sid];
        if (co < 0 || co >= K_cols) return;
        if (ctx->is_sparse_rhs && ctx->w_indptr[co] >= ctx->w_indptr[co + 1]) return;
        row_wv[co] = sscm_eval_entry(V, lut, ro, co, sid, rx);
        *io_mask |= (1ULL << (uint32_t)co);
        return;
    }
    int64_t d0 = V->col_dup_ptr[sid], d1 = V->col_dup_ptr[sid + 1];
    for (int64_t d = d0; d < d1; d++) {
        int32_t co = V->col_dup_out[d];
        if ((uint32_t)co >= (uint32_t)K_cols) continue;
        if (ctx->is_sparse_rhs && ctx->w_indptr[co] >= ctx->w_indptr[co + 1]) continue;
        row_wv[co] = sscm_eval_entry(V, lut, ro, co, sid, rx);
        *io_mask |= (1ULL << (uint32_t)co);
    }
}

static void sscm_spmm_logical_item(void *vctx, int64_t blk, sscm_scratch *sc) {
    sscm_spmm_logical_ctx *ctx = (sscm_spmm_logical_ctx *)vctx;
    if (atomic_get32(&ctx->err)) return;
    const sscm_store *St = ctx->St;
    const sscm_view *V = ctx->V;
    const int K = ctx->ncols;
    const int64_t r0 = blk * ctx->block_rows;
    const int64_t r1 = (r0 + ctx->block_rows < V->n_out_rows) ? (r0 + ctx->block_rows) : V->n_out_rows;
    const int use_tr = (St->L.tile_height_shift != 0u);

    sscm_tr_cache cache;
    sscm_tr_cache_init(&cache);
    sscm_row_lut lut = {0};

    /* Zero-sort small-column bitmask direct-order path (`V->n_out_cols <= SSCM_LOGICAL_SMALL_COLS`):
     * O(1) scatter into `row_wv[co]` + exact ascending `co = 0 .. n_out_cols - 1` traversal! */
    if (V->n_out_cols <= (int64_t)SSCM_LOGICAL_SMALL_COLS) {
        const int32_t K_cols = (int32_t)V->n_out_cols;
        double row_wv[SSCM_LOGICAL_SMALL_COLS];
        for (int64_t ro = r0; ro < r1; ro++) {
            size_t y_off = (size_t)(ro * ctx->ldy);
            sscm_zero_typed(ctx->Y, ctx->dtype_tag, y_off, (size_t)K);
            int64_t sr = sscm_view_stored_row(St, V, ro);
            uint64_t pmask = 0ULL;

            if (!use_tr) {
                sscm_rec R;
                const uint8_t *buf = sscm_rec_open_mask(St, sr, V->want_mask, &R);
                uint64_t mk = R.tile_mask & V->want_mask;
                if (!mk) { if (sscm_job_stop_often(sc)) break; continue; }
                if (V->eval_mode == SSCM_EVAL_LUT) sscm_lut_init(&lut, V, ro);
                for (; mk; mk &= mk - 1ULL) {
                    int s = ctz64(mk);
                    uint32_t glo = (uint32_t)St->L.col_cuts[s];
                    uint32_t U = sscm_tile_width(St, s);
                    uint32_t m = sscm_tile(buf, &R, s, U, sc->ids, sc->vals, sc, NULL);
                    for (uint32_t j = 0; j < m; j++) {
                        sscm_spmm_logical_emit_small64(ctx, &lut, ro, (int32_t)(glo + sc->ids[j]), sc->vals[j], &pmask, row_wv);
                    }
                }
            } else {
                int share = sscm_tr_share_next(St, V, ro, r1, sr);
                const int32_t *sids = NULL;
                const uint32_t *vals = NULL;
                uint32_t m = 0u;
                int tr_rc = sscm_tr_get_row(&cache, St, sr, V->want_mask, 1, share, sc, &sids, &vals, &m);
                if (tr_rc != SSCM_OK) { atomic_claim32(&ctx->err, tr_rc); break; }
                if (cache.corrupt) { atomic_claim32(&ctx->err, SSCM_ECORRUPT); break; }
                if (!m) { if (sscm_job_stop_often(sc)) break; continue; }
                if (V->eval_mode == SSCM_EVAL_LUT) sscm_lut_init(&lut, V, ro);
                for (uint32_t j = 0; j < m; j++) {
                    sscm_spmm_logical_emit_small64(ctx, &lut, ro, sids[j], vals[j], &pmask, row_wv);
                }
            }

            if (!pmask) { if (sscm_job_stop_often(sc)) break; continue; }
            for (int32_t co = 0; co < K_cols; co++) {
                if (!((pmask >> (uint32_t)co) & 1ULL)) continue;
                double vd = row_wv[co];
                if (!ctx->is_sparse_rhs) {
                    size_t d_off = (size_t)((int64_t)co * ctx->ldd);
                    if (ctx->dtype_tag == SSCM_OK_F32) {
                        float vf = (float)vd;
                        float *yb = (float *)ctx->Y;
                        const float *db = (const float *)ctx->D;
                        for (int k = 0; k < K; k++) yb[y_off + (size_t)k] += vf * db[d_off + (size_t)k];
                    } else {
                        double *yb = (double *)ctx->Y;
                        const double *db = (const double *)ctx->D;
                        for (int k = 0; k < K; k++) yb[y_off + (size_t)k] += vd * db[d_off + (size_t)k];
                    }
                } else {
                    int64_t p0 = ctx->w_indptr[co], p1 = ctx->w_indptr[co + 1];
                    if (ctx->dtype_tag == SSCM_OK_F32) {
                        float vf = (float)vd;
                        float *yb = (float *)ctx->Y;
                        for (int64_t p = p0; p < p1; p++) yb[y_off + (size_t)ctx->w_indices[p]] += vf * (float)ctx->w_data[p];
                    } else {
                        double *yb = (double *)ctx->Y;
                        for (int64_t p = p0; p < p1; p++) yb[y_off + (size_t)ctx->w_indices[p]] += vd * ctx->w_data[p];
                    }
                }
            }
            if (sscm_job_stop_often(sc)) break;
        }
        sscm_tr_cache_free(&cache);
        return;
    }

#ifdef __CPROVER__
#ifndef SSCM_CBMC_COVER_PASS
    __CPROVER_assert(V->n_out_cols <= (int64_t)SSCM_LOGICAL_SMALL_COLS, "cbmc small-store n_out_cols <= 8");
#endif
    sscm_tr_cache_free(&cache);
    return;
#else
    enum { SSCM_LOGICAL_STK_CAP = 64 };
    uint64_t stk_keys[SSCM_LOGICAL_STK_CAP];
    uint64_t stk_tmp[SSCM_LOGICAL_STK_CAP];
    double stk_vals[SSCM_LOGICAL_STK_CAP];
    uint64_t *keys = stk_keys;
    uint64_t *keys_tmp = stk_tmp;
    double *vals_d = stk_vals;
    size_t cap = (size_t)SSCM_LOGICAL_STK_CAP;

    for (int64_t ro = r0; ro < r1; ro++) {
        size_t y_off = (size_t)(ro * ctx->ldy);
        sscm_zero_typed(ctx->Y, ctx->dtype_tag, y_off, (size_t)K);
        int64_t sr = sscm_view_stored_row(St, V, ro);
        size_t n_ent = 0u;
        int32_t prev_co = -1;
        int sorted = 1;

        if (!use_tr) {
            sscm_rec R;
            const uint8_t *buf = sscm_rec_open_mask(St, sr, V->want_mask, &R);
            uint64_t mk = R.tile_mask & V->want_mask;
            if (!mk) { if (sscm_job_stop_often(sc)) break; continue; }
            if (V->eval_mode == SSCM_EVAL_LUT) sscm_lut_init(&lut, V, ro);
            for (; mk; mk &= mk - 1ULL) {
                int s = ctz64(mk);
                uint32_t glo = (uint32_t)St->L.col_cuts[s];
                uint32_t U = sscm_tile_width(St, s);
                uint32_t m = sscm_tile(buf, &R, s, U, sc->ids, sc->vals, sc, NULL);
                for (uint32_t j = 0; j < m; j++) {
                    if (sscm_spmm_logical_emit(ctx, &lut, ro, (int32_t)(glo + sc->ids[j]), sc->vals[j],
                                               &keys, stk_keys, &keys_tmp, stk_tmp, &vals_d, stk_vals,
                                               &cap, &n_ent, &prev_co, &sorted) != SSCM_OK) {
                        atomic_claim32(&ctx->err, SSCM_ENOMEM);
                        goto cleanup;
                    }
                }
            }
        } else {
            int share = sscm_tr_share_next(St, V, ro, r1, sr);
            const int32_t *sids = NULL;
            const uint32_t *vals = NULL;
            uint32_t m = 0u;
            int tr_rc = sscm_tr_get_row(&cache, St, sr, V->want_mask, 1, share, sc, &sids, &vals, &m);
            if (tr_rc != SSCM_OK) { atomic_claim32(&ctx->err, tr_rc); break; }
            if (cache.corrupt) { atomic_claim32(&ctx->err, SSCM_ECORRUPT); break; }
            if (!m) { if (sscm_job_stop_often(sc)) break; continue; }
            if (V->eval_mode == SSCM_EVAL_LUT) sscm_lut_init(&lut, V, ro);
            for (uint32_t j = 0; j < m; j++) {
                if (sscm_spmm_logical_emit(ctx, &lut, ro, sids[j], vals[j],
                                           &keys, stk_keys, &keys_tmp, stk_tmp, &vals_d, stk_vals,
                                           &cap, &n_ent, &prev_co, &sorted) != SSCM_OK) {
                    atomic_claim32(&ctx->err, SSCM_ENOMEM);
                    goto cleanup;
                }
            }
        }

        if (!sorted && n_ent > 1u) {
            sscm_sort_u64_asc(keys, keys_tmp, n_ent);
        }

        if (!ctx->is_sparse_rhs) {
            if (ctx->dtype_tag == SSCM_OK_F32) {
                float *yb = (float *)ctx->Y;
                const float *db = (const float *)ctx->D;
                for (size_t t = 0u; t < n_ent; t++) {
                    int32_t co = (int32_t)(uint32_t)(keys[t] >> 32);
                    float vf = (float)vals_d[(uint32_t)keys[t]];
                    size_t d_off = (size_t)((int64_t)co * ctx->ldd);
                    for (int k = 0; k < K; k++) yb[y_off + (size_t)k] += vf * db[d_off + (size_t)k];
                }
            } else {
                double *yb = (double *)ctx->Y;
                const double *db = (const double *)ctx->D;
                for (size_t t = 0u; t < n_ent; t++) {
                    int32_t co = (int32_t)(uint32_t)(keys[t] >> 32);
                    double vd = vals_d[(uint32_t)keys[t]];
                    size_t d_off = (size_t)((int64_t)co * ctx->ldd);
                    for (int k = 0; k < K; k++) yb[y_off + (size_t)k] += vd * db[d_off + (size_t)k];
                }
            }
        } else {
            if (ctx->dtype_tag == SSCM_OK_F32) {
                float *yb = (float *)ctx->Y;
                for (size_t t = 0u; t < n_ent; t++) {
                    int32_t co = (int32_t)(uint32_t)(keys[t] >> 32);
                    float vf = (float)vals_d[(uint32_t)keys[t]];
                    int64_t p0 = ctx->w_indptr[co], p1 = ctx->w_indptr[co + 1];
                    for (int64_t p = p0; p < p1; p++) yb[y_off + (size_t)ctx->w_indices[p]] += vf * (float)ctx->w_data[p];
                }
            } else {
                double *yb = (double *)ctx->Y;
                for (size_t t = 0u; t < n_ent; t++) {
                    int32_t co = (int32_t)(uint32_t)(keys[t] >> 32);
                    double vd = vals_d[(uint32_t)keys[t]];
                    int64_t p0 = ctx->w_indptr[co], p1 = ctx->w_indptr[co + 1];
                    for (int64_t p = p0; p < p1; p++) yb[y_off + (size_t)ctx->w_indices[p]] += vd * ctx->w_data[p];
                }
            }
        }

        if (sscm_job_stop_often(sc)) break;
    }

cleanup:
    sscm_tr_cache_free(&cache);
    if (keys != stk_keys) free(keys);
    if (keys_tmp != stk_tmp) free(keys_tmp);
    if (vals_d != stk_vals) free(vals_d);
#endif
}

static int sscm_matmul_logical_order(
    const sscm_store *St, const sscm_view *V,
    const void *D, int64_t ldd, int ncols, int dtype_tag, int nt,
    void *Y, int64_t ldy
) {
    const int64_t M = V->n_out_rows;
    sscm_store St_loc;
    int32_t *tmp_sos = NULL;
    if (sscm_store_with_sos(St, !V->col_of_stored, St->L.col_cuts[St->L.grid_cols], nt, &St_loc, &tmp_sos) != SSCM_OK) {
        return SSCM_ENOMEM;
    }
    int64_t block_rows = 256;
    if (M / block_rows < (int64_t)nt * 2) {
        block_rows = ((M / ((int64_t)nt * 4)) + 63) & ~(int64_t)63;
        if (block_rows < 64) block_rows = 64;
    }
    int64_t n_blocks = (M + block_rows - 1) / block_rows;
    sscm_spmm_logical_ctx ctx = {
        &St_loc, V, dtype_tag, 0, ncols, D, ldd, NULL, NULL, NULL, Y, ldy, block_rows, 0
    };
    sscm_scratch_spec spec = {sscm_tile_buf_len(&St_loc), 0u};
    int rc = sscm_parallel_for(n_blocks, nt, sscm_spmm_logical_item, &ctx, &spec);
    int err = atomic_get32(&ctx.err);
    if (rc == SSCM_OK && err != 0) rc = err;
    free(tmp_sos);
    return rc;
}

static int sscm_matmul_sparse_logical_order(
    const sscm_store *St, const sscm_view *V,
    const int64_t *w_indptr, const int32_t *w_indices, const double *w_data,
    int ncols, int dtype_tag, int nt,
    void *Y, int64_t ldy
) {
    const int64_t M = V->n_out_rows;
    sscm_store St_loc;
    int32_t *tmp_sos = NULL;
    if (sscm_store_with_sos(St, !V->col_of_stored, St->L.col_cuts[St->L.grid_cols], nt, &St_loc, &tmp_sos) != SSCM_OK) {
        return SSCM_ENOMEM;
    }
    int64_t block_rows = 256;
    if (M / block_rows < (int64_t)nt * 2) {
        block_rows = ((M / ((int64_t)nt * 4)) + 63) & ~(int64_t)63;
        if (block_rows < 64) block_rows = 64;
    }
    int64_t n_blocks = (M + block_rows - 1) / block_rows;
    sscm_spmm_logical_ctx ctx = {
        &St_loc, V, dtype_tag, 1, ncols, NULL, 0, w_indptr, w_indices, w_data, Y, ldy, block_rows, 0
    };
    sscm_scratch_spec spec = {sscm_tile_buf_len(&St_loc), 0u};
    int rc = sscm_parallel_for(n_blocks, nt, sscm_spmm_logical_item, &ctx, &spec);
    int err = atomic_get32(&ctx.err);
    if (rc == SSCM_OK && err != 0) rc = err;
    free(tmp_sos);
    return rc;
}

static void sscm_matmul_item(void *vctx, int64_t blk, sscm_scratch *sc) {
    sscm_matmul_ctx *ctx = (sscm_matmul_ctx *)vctx;
    const sscm_store *St = ctx->St;
    const sscm_view *V = ctx->V;
    const int K = ctx->ncols;
    const int64_t r0 = blk * ctx->block_rows;
    const int64_t r1 = (r0 + ctx->block_rows < V->n_out_rows) ? (r0 + ctx->block_rows) : V->n_out_rows;

    if (ctx->fast_gt1) {
        /* Reuse the weight of count 1 within a row, applying it before summation. */
        sscm_rec Rs[SSCM_KMC] = {0};
        const uint8_t *bufs[SSCM_KMC] = {0};
        SSCM_DECL_ROW_LUTS_KMC(luts);
        double w1_d[SSCM_KMC] = {0.0};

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
                } else if (rmk && V->eval_mode == SSCM_EVAL_LUT) {
                    sscm_row_lut *lp = SSCM_LUT_AT(luts, bi);
                    sscm_lut_init(lp, V, ro);
                    w1_d[bi] = lp->w1;
                } else {
                    w1_d[bi] = 0.0;
                }
                sscm_zero_typed(ctx->Y, ctx->dtype_tag, (size_t)(ro * ctx->ldy), (size_t)K);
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
        if (V->eval_mode == SSCM_EVAL_LUT) sscm_lut_init(&lut, V, ro);
        size_t y_off = (size_t)(ro * ctx->ldy);
        sscm_zero_typed(ctx->Y, ctx->dtype_tag, y_off, (size_t)K);

        sscm_rec R;
        const uint8_t *buf = sscm_rec_open_mask(St, sr, V->want_mask, &R);
        uint64_t mk = R.tile_mask & V->want_mask;
        for (; mk; mk &= mk - 1ULL) {
            int s = ctz64(mk);
            uint32_t glo = (uint32_t)St->L.col_cuts[s];
            uint32_t U = sscm_tile_width(St, s);
            uint32_t m = sscm_tile(buf, &R, s, U, sc->ids, sc->vals, sc, NULL);
            for (uint32_t j = 0; j < m; j++) {
                int32_t sid = (int32_t)(glo + sc->ids[j]);
                uint32_t raw_x = sc->vals[j];
                int64_t d_cnt = 1, d0 = 0;
                int use_dup = 0;
                int32_t single_co = 0;
                if (!V->col_of_stored) {
                    single_co = St->L.src_of_stored[sid];
                } else if (!V->has_dup_cols) {
                    single_co = V->col_of_stored[sid];
                    if (single_co < 0) continue;
                } else {
                    int64_t d1 = V->col_dup_ptr[sid + 1];
                    d0 = V->col_dup_ptr[sid];
                    d_cnt = d1 - d0;
                    if (d_cnt <= 0) continue;
                    use_dup = 1;
                }
                for (int64_t d = 0; d < d_cnt; d++) {
                    int32_t co = use_dup ? V->col_dup_out[d0 + d] : single_co;
                    size_t d_off = (size_t)((int64_t)co * ctx->ldd);
                    if (ctx->dtype_tag == SSCM_OK_I64) {
                        int64_t vi = (V->eval_mode == SSCM_EVAL_RAW)
                                         ? (int64_t)raw_x
                                         : (int64_t)sscm_eval_entry(V, &lut, ro, co, sid, raw_x);
                        int64_t *yb = (int64_t *)ctx->Y;
                        const int64_t *db = (const int64_t *)ctx->D;
                        for (int k = 0; k < K; k++) yb[y_off + (size_t)k] += vi * db[d_off + (size_t)k];
                    } else if (ctx->dtype_tag == SSCM_OK_F32) {
                        float vf = (float)sscm_eval_entry(V, &lut, ro, co, sid, raw_x);
                        float *yb = (float *)ctx->Y;
                        const float *db = (const float *)ctx->D;
                        for (int k = 0; k < K; k++) yb[y_off + (size_t)k] += vf * db[d_off + (size_t)k];
                    } else {
                        double vd = sscm_eval_entry(V, &lut, ro, co, sid, raw_x);
                        double *yb = (double *)ctx->Y;
                        const double *db = (const double *)ctx->D;
                        for (int k = 0; k < K; k++) yb[y_off + (size_t)k] += vd * db[d_off + (size_t)k];
                    }
                }
            }
        }
        if (sscm_job_stop_often(sc)) return;
    }
}

SSCM_UNUSED static int sscm_matmul(
    const sscm_store *St, const sscm_view *V,
    const void *D, int64_t ldd, int ncols, int dtype_tag, int nthreads,
    void *Y, int64_t ldy
) {
    const int64_t M = V->n_out_rows;
    const int64_t K_cols = V->n_out_cols;
    if (M <= 0 || ncols <= 0) return SSCM_OK;
    size_t elem_sz = (dtype_tag == SSCM_OK_F32) ? 4u : 8u;
    if (K_cols == 0 || St->total_nnz == 0ULL || V->want_mask == 0ULL) {
        for (int64_t r = 0; r < M; r++) sscm_zero_typed(Y, dtype_tag, (size_t)(r * ldy), (size_t)ncols);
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
                            St->L.col_cuts[St->L.grid_cols], nt, &St_loc, &tmp_sos) != SSCM_OK) {
        return SSCM_ENOMEM;
    }

    void *W_st = NULL;
    int cpost_in_wst = 0;
    int wst_in_band = 0;
    if (fast_gt1) {
        const int32_t G = St_loc.L.n_cols;
        size_t wst_cnt = (size_t)(G > 0 ? G : 1) * (size_t)ncols;
#ifdef __CPROVER__
#ifndef SSCM_CBMC_COVER_PASS
        __CPROVER_assert(wst_cnt <= 32u, "cbmc small-store W_st <= 32");
#endif
        const size_t wst_alloc = 32u;
#else
        const size_t wst_alloc = wst_cnt;
#endif
        if (dtype_tag == SSCM_OK_F32) W_st = (void *)(float *)malloc(wst_alloc * sizeof(float));
        else W_st = (void *)(double *)malloc(wst_alloc * sizeof(double));
        if (!W_st) { free(tmp_sos); return SSCM_ENOMEM; }

        int try_cpost = (dtype_tag == SSCM_OK_F64) && sscm_can_factor_cpost_view(&St_loc, V);
#ifdef __CPROVER__
        enum { SSCM_TILE_SOS_STK = 64 };
#else
        enum { SSCM_TILE_SOS_STK = 4096 };
#endif
        int32_t tile_sos_stk[SSCM_TILE_SOS_STK];
        int32_t *tile_sos_heap = NULL;
        size_t tile_sos_cap = (size_t)SSCM_TILE_SOS_STK;

        int raw_band_ok = (dtype_tag == SSCM_OK_F32) ? (G < (1 << 24)) : 1;
        int d_cpost_ok = 1;
        int stored_is_logical_asc = 1;
        int32_t prev_active_co = -1;
        for (uint64_t mk = V->want_mask; mk; mk &= mk - 1ULL) {
            int s = ctz64(mk);
            int32_t s0 = St_loc.L.col_cuts[s], s1 = St_loc.L.col_cuts[s + 1];
            int32_t u_s = s1 - s0;
            if (u_s <= 0) continue;
            const int32_t *tile_sos = NULL;
            if (!V->col_of_stored) {
                int32_t *dst_sos = tile_sos_heap ? tile_sos_heap : tile_sos_stk;
#ifdef __CPROVER__
#ifndef SSCM_CBMC_COVER_PASS
                __CPROVER_assert((size_t)u_s <= tile_sos_cap, "cbmc small-store tile width <= 64");
#endif
#else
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
#endif
                sscm_sos_decode_tile(&St_loc, s, dst_sos);
                tile_sos = dst_sos;
            }
            for (int32_t sid = s0; sid < s1; sid++) {
                int32_t co = V->col_of_stored ? V->col_of_stored[sid] : tile_sos[sid - s0];
                size_t w_off = (size_t)sid * (size_t)ncols;
                if (co < 0) {
                    sscm_zero_typed(W_st, dtype_tag, w_off, (size_t)ncols);
                    continue;
                }
                if (co <= prev_active_co) stored_is_logical_asc = 0;
                prev_active_co = co;
                if (dtype_tag == SSCM_OK_F32) {
                    float *wf = (float *)W_st;
                    const float *src = (const float *)D;
                    size_t s_off = (size_t)((int64_t)co * ldd);
                    for (int k = 0; k < ncols; k++) {
                        float v = src[s_off + (size_t)k];
                        wf[w_off + (size_t)k] = v;
                        if (raw_band_ok && !sscm_f32_zero_or_exp_in(v, 127u - 40u, 127u + 40u)) raw_band_ok = 0;
                    }
                } else {
                    double *wd = (double *)W_st;
                    const double *src = (const double *)D;
                    size_t s_off = (size_t)((int64_t)co * ldd);
                    for (int k = 0; k < ncols; k++) {
                        double v = src[s_off + (size_t)k];
                        wd[w_off + (size_t)k] = v;
                        if (raw_band_ok && !sscm_f64_zero_or_exp_in(v, 1023u - 450u, 1023u + 450u)) raw_band_ok = 0;
                        if (try_cpost && d_cpost_ok && !sscm_f64_zero_or_exp_in(v, 1023u - 350u, 1023u + 350u)) {
                            d_cpost_ok = 0;
                        }
                    }
                }
            }
        }
        free(tile_sos_heap);

        if (try_cpost && d_cpost_ok) {
            double *wd = (double *)W_st;
            int cp_band_ok = 1;
            for (int32_t sid = 0; sid < G; sid++) {
                double cp = V->c_post_st[sid];
                size_t w_off = (size_t)sid * (size_t)ncols;
                for (int k = 0; k < ncols; k++) {
                    double wv = wd[w_off + (size_t)k] * cp;
                    wd[w_off + (size_t)k] = wv;
                    if (cp_band_ok && !sscm_f64_zero_or_exp_in(wv, 1023u - 450u, 1023u + 450u)) cp_band_ok = 0;
                }
            }
            cpost_in_wst = 1;
            wst_in_band = cp_band_ok;
        } else {
            cpost_in_wst = 0;
            wst_in_band = raw_band_ok;
        }

        if (wst_in_band && !sscm_spmm_view_amp_ok(&St_loc, V, dtype_tag)) {
            wst_in_band = 0;
        }
        if (!stored_is_logical_asc && !wst_in_band) {
            free(W_st);
            free(tmp_sos);
            return sscm_matmul_logical_order(St, V, D, ldd, ncols, dtype_tag, nt, Y, ldy);
        }
    } else if (sscm_spmm_nonfast_needs_logical_order(&St_loc, V, D, ldd, ncols, dtype_tag)) {
        free(tmp_sos);
        return sscm_matmul_logical_order(St, V, D, ldd, ncols, dtype_tag, nt, Y, ldy);
    }

    int64_t block_rows = 256;
    if (M / block_rows < (int64_t)nt * 2) {
        block_rows = ((M / ((int64_t)nt * 4)) + 63) & ~(int64_t)63;
        if (block_rows < 64) block_rows = 64;
    }
    int64_t n_blocks = (M + block_rows - 1) / block_rows;

    sscm_matmul_ctx ctx = {0};
    ctx.St = &St_loc;
    ctx.V = V;
    ctx.dtype_tag = dtype_tag;
    ctx.ncols = ncols;
    ctx.fast_gt1 = fast_gt1;
    ctx.cpost_in_wst = cpost_in_wst;
    ctx.wst_in_band = wst_in_band;
    ctx.D = D;
    ctx.ldd = ldd;
    ctx.W_st = W_st;
    ctx.Y = Y;
    ctx.ldy = ldy;
    ctx.block_rows = block_rows;

    sscm_scratch_spec spec = {sscm_tile_buf_len(&St_loc), fast_gt1 ? ((size_t)ncols * elem_sz + 64u) : 0u};
    int rc = St_loc.L.tile_height_shift
                 ? sscm_parallel_for(n_blocks, nt, sscm_matmul_item_tr, &ctx, &spec)
                 : sscm_parallel_for(n_blocks, nt, sscm_matmul_item, &ctx, &spec);
    int err = atomic_get32(&ctx.err);
    if (rc == SSCM_OK && err != 0) rc = err;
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
            sscm_zero_typed(ctx->Y, ctx->dtype_tag, (size_t)(ro * ctx->ldy), (size_t)K);
            sscm_rec R;
            const uint8_t *buf = sscm_rec_open_mask(St, sr, ctx->w_mask, &R);
            uint64_t mk = R.tile_mask & ctx->w_mask;
            if (!mk) continue;

            double w1_d = 1.0;
            if (V->eval_mode == SSCM_EVAL_LUT) {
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
        size_t y_off = (size_t)(ro * ctx->ldy);
        sscm_zero_typed(ctx->Y, ctx->dtype_tag, y_off, (size_t)K);
        if (V->eval_mode == SSCM_EVAL_LUT) sscm_lut_init(&lut, V, ro);
        sscm_rec R;
        const uint8_t *buf = sscm_rec_open_mask(St, sr, V->want_mask, &R);
        uint64_t mk = R.tile_mask & V->want_mask;
        for (; mk; mk &= mk - 1ULL) {
            int s = ctz64(mk);
            uint32_t glo = (uint32_t)St->L.col_cuts[s];
            uint32_t U = sscm_tile_width(St, s);
            uint32_t m = sscm_tile(buf, &R, s, U, sc->ids, sc->vals, sc, NULL);
            for (uint32_t j = 0; j < m; j++) {
                int32_t sid = (int32_t)(glo + sc->ids[j]);
                uint32_t rx = sc->vals[j];
                int64_t d_cnt = 1, d0 = 0;
                int use_dup = 0;
                int32_t single_co = 0;
                if (!V->col_of_stored) single_co = St->L.src_of_stored[sid];
                else if (!V->has_dup_cols) { single_co = V->col_of_stored[sid]; if (single_co < 0) continue; }
                else {
                    int64_t d1 = V->col_dup_ptr[sid + 1];
                    d0 = V->col_dup_ptr[sid];
                    d_cnt = d1 - d0;
                    if (d_cnt <= 0) continue;
                    use_dup = 1;
                }
                for (int64_t d = 0; d < d_cnt; d++) {
                    int32_t co = use_dup ? V->col_dup_out[d0 + d] : single_co;
                    double vd = sscm_eval_entry(V, &lut, ro, co, sid, rx);
                    int64_t p0 = ctx->w_indptr[co], p1 = ctx->w_indptr[co + 1];
                    if (ctx->dtype_tag == SSCM_OK_F32) {
                        float *yb = (float *)ctx->Y;
                        float vf = (float)vd;
                        for (int64_t p = p0; p < p1; p++) yb[y_off + (size_t)ctx->w_indices[p]] += vf * (float)ctx->w_data[p];
                    } else {
                        double *yb = (double *)ctx->Y;
                        for (int64_t p = p0; p < p1; p++) yb[y_off + (size_t)ctx->w_indices[p]] += vd * ctx->w_data[p];
                    }
                }
            }
        }
        if (sscm_job_stop_often(sc)) return;
    }
}

SSCM_UNUSED static int sscm_matmul_sparse(
    const sscm_store *St, const sscm_view *V,
    const int64_t *w_indptr, const int32_t *w_indices, const double *w_data, int64_t w_nnz,
    int ncols, int dtype_tag, int nthreads,
    void *Y, int64_t ldy
) {
    const int64_t M = V->n_out_rows;
    const int64_t K_cols = V->n_out_cols;
    if (M <= 0 || ncols <= 0) return SSCM_OK;
    if (K_cols <= 0 || w_nnz <= 0 || St->total_nnz == 0ULL || V->want_mask == 0ULL) {
        for (int64_t r = 0; r < M; r++) sscm_zero_typed(Y, dtype_tag, (size_t)(r * ldy), (size_t)ncols);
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
                            St->L.col_cuts[St->L.grid_cols], nt, &St_loc, &tmp_sos) != SSCM_OK) {
        return SSCM_ENOMEM;
    }

    int64_t *st_ptr = NULL;
    int32_t *st_col = NULL;
    double *st_val_d = NULL;
    float *st_val_f = NULL;
    uint64_t w_mask = V->want_mask;
    int sv_in_band = 0;

    if (fast_gt1) {
        const int32_t G = St_loc.L.n_cols;
        sv_in_band = (dtype_tag == SSCM_OK_F32) ? (G < (1 << 24)) : 1;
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
            sscm_sos_iter_free(&it);
        }
        st_ptr[G] = tot;
        if (tot == 0) {
            free(st_ptr);
            free(tmp_sos);
            for (int64_t r = 0; r < M; r++) sscm_zero_typed(Y, dtype_tag, (size_t)(r * ldy), (size_t)ncols);
            return SSCM_OK;
        }
#ifdef __CPROVER__
#ifndef SSCM_CBMC_COVER_PASS
        __CPROVER_assert((size_t)tot <= 16u, "cbmc small-store spmm st_alloc <= 16");
#endif
        const size_t st_alloc = 16u;
#else
        const size_t st_alloc = (size_t)tot;
#endif
        st_col = (int32_t *)malloc(sizeof(int32_t) * st_alloc);
        if (dtype_tag == SSCM_OK_F32) st_val_f = (float *)malloc(sizeof(float) * st_alloc);
        else st_val_d = (double *)malloc(sizeof(double) * st_alloc);
        if (!st_col || (dtype_tag == SSCM_OK_F32 ? !st_val_f : !st_val_d)) {
            free(st_ptr); free(st_col); free(st_val_d); free(st_val_f); free(tmp_sos);
            return SSCM_ENOMEM;
        }
        const int32_t gnz = St_loc.L.col_cuts[St_loc.L.grid_cols];
        int stored_is_logical_asc = 1;
        int32_t prev_active_co = -1;
        if (V->col_of_stored) {
            for (int32_t sid = 0; sid < G; sid++) {
                int32_t co = V->col_of_stored[sid];
                if (co < 0) continue;
                if (sid < gnz) {
                    if (co <= prev_active_co) stored_is_logical_asc = 0;
                    prev_active_co = co;
                }
                int64_t p0 = w_indptr[co], p1 = w_indptr[co + 1];
                if (p0 >= p1) continue;
                int64_t dst = st_ptr[sid];
                for (int64_t p = p0; p < p1; p++, dst++) {
                    st_col[dst] = w_indices[p];
                    if (dtype_tag == SSCM_OK_F32) {
                        float fv = (float)w_data[p];
                        st_val_f[dst] = fv;
                        if (sv_in_band && !sscm_f32_zero_or_exp_in(fv, 127u - 40u, 127u + 40u)) sv_in_band = 0;
                    } else {
                        double dv = w_data[p];
                        st_val_d[dst] = dv;
                        if (sv_in_band && !sscm_f64_zero_or_exp_in(dv, 1023u - 450u, 1023u + 450u)) sv_in_band = 0;
                    }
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
                    if (sid < gnz) {
                        if (co <= prev_active_co) stored_is_logical_asc = 0;
                        prev_active_co = co;
                    }
                    int64_t p0 = w_indptr[co], p1 = w_indptr[co + 1];
                    if (p0 >= p1) continue;
                    int64_t dst = st_ptr[sid];
                    for (int64_t p = p0; p < p1; p++, dst++) {
                        st_col[dst] = w_indices[p];
                        if (dtype_tag == SSCM_OK_F32) {
                            float fv = (float)w_data[p];
                            st_val_f[dst] = fv;
                            if (sv_in_band && !sscm_f32_zero_or_exp_in(fv, 127u - 40u, 127u + 40u)) sv_in_band = 0;
                        } else {
                            double dv = w_data[p];
                            st_val_d[dst] = dv;
                            if (sv_in_band && !sscm_f64_zero_or_exp_in(dv, 1023u - 450u, 1023u + 450u)) sv_in_band = 0;
                        }
                    }
                }
            }
            sscm_sos_iter_free(&it);
        }
        w_mask = 0ULL;
        for (int s = 0; s < St_loc.L.grid_cols; s++) {
            if (st_ptr[St_loc.L.col_cuts[s + 1]] > st_ptr[St_loc.L.col_cuts[s]]) w_mask |= (1ULL << s);
        }
        w_mask &= V->want_mask;

        if (sv_in_band && !sscm_spmm_view_amp_ok(&St_loc, V, dtype_tag)) {
            sv_in_band = 0;
        }
        if (!stored_is_logical_asc && !sv_in_band) {
            free(st_ptr);
            free(st_col);
            free(st_val_d);
            free(st_val_f);
            free(tmp_sos);
            return sscm_matmul_sparse_logical_order(St, V, w_indptr, w_indices, w_data, ncols, dtype_tag, nt, Y, ldy);
        }
    } else if (sscm_spmm_sparse_nonfast_needs_logical_order(&St_loc, V, w_data, used_nnz, dtype_tag)) {
        free(tmp_sos);
        return sscm_matmul_sparse_logical_order(St, V, w_indptr, w_indices, w_data, ncols, dtype_tag, nt, Y, ldy);
    }

    int64_t block_rows = 256;
    if (M / block_rows < (int64_t)nt * 2) {
        block_rows = ((M / ((int64_t)nt * 4)) + 63) & ~(int64_t)63;
        if (block_rows < 64) block_rows = 64;
    }
    int64_t n_blocks = (M + block_rows - 1) / block_rows;

    sscm_sp_matmul_ctx ctx = {
        &St_loc, V, dtype_tag, ncols, fast_gt1, sv_in_band, w_mask,
        w_indptr, w_indices, w_data,
        st_ptr, st_col, st_val_d, st_val_f,
        Y, ldy, block_rows, 0
    };
    sscm_scratch_spec spec = {sscm_tile_buf_len(&St_loc), 0u};
    int rc = St_loc.L.tile_height_shift
                 ? sscm_parallel_for(n_blocks, nt, sscm_matmul_sparse_item_tr, &ctx, &spec)
                 : sscm_parallel_for(n_blocks, nt, sscm_matmul_sparse_item, &ctx, &spec);
    int err = atomic_get32(&ctx.err);
    if (rc == SSCM_OK && err != 0) rc = err;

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
    size_t z_slot_off = (size_t)sc->slot * (size_t)ctx->slot_rows * (size_t)kt;

    sscm_row_lut lut = {0};

    if (ctx->fast_gt1) {
        for (int64_t ro = r0; ro < r1; ro++) {
            int64_t sr = sscm_view_stored_row(St, V, ro);
            sscm_rec R;
            const uint8_t *buf = sscm_rec_open_mask(St, sr, V->want_mask, &R);
            uint64_t mk = R.tile_mask & V->want_mask;
            if (!mk) continue;

            double w1_d = 1.0;
            if (V->eval_mode == SSCM_EVAL_LUT) {
                sscm_lut_init(&lut, V, ro);
                w1_d = lut.w1;
            }

            if (ctx->dtype_tag == SSCM_OK_F32) {
                sscm_rmatmul_fast_row_f32(ctx, St, V, buf, &R, mk, w1_d, &lut, ro, z_slot_off, sc);
            } else {
                sscm_rmatmul_fast_row_f64(ctx, St, V, buf, &R, mk, w1_d, &lut, ro, z_slot_off, sc);
            }
            if (sscm_job_stop_often(sc)) return;
        }
        return;
    }

    /* General exact path into `Z_loc[n_out_cols, kt]` */
    for (int64_t ro = r0; ro < r1; ro++) {
        int64_t sr = sscm_view_stored_row(St, V, ro);
        if (V->eval_mode == SSCM_EVAL_LUT) sscm_lut_init(&lut, V, ro);
        sscm_rec R;
        const uint8_t *buf = sscm_rec_open_mask(St, sr, V->want_mask, &R);
        uint64_t mk = R.tile_mask & V->want_mask;
        for (; mk; mk &= mk - 1ULL) {
            int s = ctz64(mk);
            uint32_t glo = (uint32_t)St->L.col_cuts[s];
            uint32_t U = sscm_tile_width(St, s);
            uint32_t m = sscm_tile(buf, &R, s, U, sc->ids, sc->vals, sc, NULL);
            for (uint32_t j = 0; j < m; j++) {
                int32_t sid = (int32_t)(glo + sc->ids[j]);
                uint32_t raw_x = sc->vals[j];
                int64_t d_cnt = 1, d0 = 0;
                int use_dup = 0;
                int32_t single_co = 0;
                if (!V->col_of_stored) {
                    single_co = St->L.src_of_stored[sid];
                } else if (!V->has_dup_cols) {
                    single_co = V->col_of_stored[sid];
                    if (single_co < 0) continue;
                } else {
                    int64_t d1 = V->col_dup_ptr[sid + 1];
                    d0 = V->col_dup_ptr[sid];
                    d_cnt = d1 - d0;
                    if (d_cnt <= 0) continue;
                    use_dup = 1;
                }
                for (int64_t d = 0; d < d_cnt; d++) {
                    int32_t co = use_dup ? V->col_dup_out[d0 + d] : single_co;
                    size_t z_off = ((size_t)sc->slot * (size_t)ctx->slot_rows + (size_t)co) * (size_t)kt;
                    size_t u_off = (size_t)(ro * ctx->ldu + k0);
                    if (ctx->dtype_tag == SSCM_OK_I64) {
                        int64_t vi = (V->eval_mode == SSCM_EVAL_RAW)
                                         ? (int64_t)raw_x
                                         : (int64_t)sscm_eval_entry(V, &lut, ro, co, sid, raw_x);
                        int64_t *zb = (int64_t *)ctx->slot_Z;
                        const int64_t *ub = (const int64_t *)ctx->U_mat;
                        for (int k = 0; k < kt; k++) zb[z_off + (size_t)k] += vi * ub[u_off + (size_t)k];
                    } else if (ctx->dtype_tag == SSCM_OK_F32) {
                        float vf = (float)sscm_eval_entry(V, &lut, ro, co, sid, raw_x);
                        float *zb = (float *)ctx->slot_Z;
                        const float *ub = (const float *)ctx->U_mat;
                        for (int k = 0; k < kt; k++) zb[z_off + (size_t)k] += vf * ub[u_off + (size_t)k];
                    } else {
                        double vd = sscm_eval_entry(V, &lut, ro, co, sid, raw_x);
                        double *zb = (double *)ctx->slot_Z;
                        const double *ub = (const double *)ctx->U_mat;
                        for (int k = 0; k < kt; k++) zb[z_off + (size_t)k] += vd * ub[u_off + (size_t)k];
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
    if (V->w1_dict && V->eval_mode == SSCM_EVAL_LUT) {
        sscm_svec_get_block64((const sscm_svec *)V->op_vec_codes[0], ctx->w0 + i0, (int)(i1 - i0), blk_codes);
    }

    for (int64_t i = i0; i < i1; i++) {
        int64_t ro = ctx->w0 + i;
        int64_t sr = sscm_view_stored_row(St, V, ro);
        ctx->win_buf[i] = sscm_rec_open_mask(St, sr, V->want_mask, &ctx->win_R[i]);
        uint64_t mk = ctx->win_R[i].tile_mask & V->want_mask;
        m_or |= mk;
        if (!mk || V->eval_mode != SSCM_EVAL_LUT) {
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

    const uint32_t glo = (uint32_t)St->L.col_cuts[s];
    const uint32_t U = sscm_tile_width(St, s);
    const int tile_col_all = V->col_of_stored ? V->tile_col_all[s] : 1;
#ifdef __CPROVER__
#ifndef SSCM_CBMC_COVER_PASS
    __CPROVER_assert((U <= SSCM_RMM_SEG_CAP) && (tk->needs_lock || (uint32_t)(i1 - i0) >= (U >> 3)),
                     "cbmc small-store rmm_seg uses Z_seg");
#endif
    const int use_zseg = 1;
#else
    const int use_zseg = (U <= SSCM_RMM_SEG_CAP) && (tk->needs_lock || (uint32_t)(i1 - i0) >= (U >> 3));
#endif

#ifdef __CPROVER__
    double zseg_d_stk[32], uw1_d_stk[8], gtv_d_stk[64];
    float zseg_f_stk[32], uw1_f_stk[8], gtv_f_stk[64];
    uint16_t act_stk[16], eq_stk[64], gt_stk[64];
    uint32_t req_stk[17], rgt_stk[17];
    (void)sc;
#ifndef SSCM_CBMC_COVER_PASS
    __CPROVER_assert((size_t)U * (size_t)ctx->kt_max <= 32u && ctx->ncols <= 8, "cbmc rmm_seg stack workspace bounds");
#endif
    if (ctx->dtype_tag == SSCM_OK_F32) {
        sscm_rmm_tape tp = {0};
        if (use_zseg && ctx->n_panels > 1) {
            tp.act_i = act_stk; tp.row_eq = req_stk; tp.row_gt = rgt_stk;
            tp.eq_ids = eq_stk; tp.gt_ids = gt_stk; tp.gt_vals = (void *)gtv_f_stk;
        }
        (void)zseg_d_stk; (void)uw1_d_stk; (void)gtv_d_stk;
        sscm_rmm_seg_run_f32(ctx, St, V, tk, glo, U, tile_col_all, use_zseg, uw1_f_stk, zseg_f_stk, &tp, sc);
    } else {
        sscm_rmm_tape tp = {0};
        if (use_zseg && ctx->n_panels > 1) {
            tp.act_i = act_stk; tp.row_eq = req_stk; tp.row_gt = rgt_stk;
            tp.eq_ids = eq_stk; tp.gt_ids = gt_stk; tp.gt_vals = (void *)gtv_d_stk;
        }
        (void)zseg_f_stk; (void)uw1_f_stk; (void)gtv_f_stk;
        sscm_rmm_seg_run_f64(ctx, St, V, tk, glo, U, tile_col_all, use_zseg, uw1_d_stk, zseg_d_stk, &tp, sc);
    }
#else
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
        ws_base = sscm_align_ptr64(ws_heap_raw);
    }

    void *u_w1_buf = (void *)ws_base;
    void *Z_seg = (void *)(ws_base + ctx->u_w1_bytes);
    sscm_rmm_tape tp = {0};
    if (use_zseg && ctx->n_panels > 1) {
        sscm_rmm_carve_tape(ws_base + ctx->u_w1_bytes + ctx->zseg_bytes, &tp);
    }

    if (ctx->dtype_tag == SSCM_OK_F32) {
        sscm_rmm_seg_run_f32(ctx, St, V, tk, glo, U, tile_col_all, use_zseg, u_w1_buf, Z_seg, &tp, sc);
    } else {
        sscm_rmm_seg_run_f64(ctx, St, V, tk, glo, U, tile_col_all, use_zseg, u_w1_buf, Z_seg, &tp, sc);
    }
    free(ws_heap_raw);
#endif
}

SSCM_UNUSED static int sscm_rmatmul(
    const sscm_store *St, const sscm_view *V,
    const void *U_mat, int64_t ldu, int ncols, int dtype_tag, int nthreads,
    void *Z, int64_t ldz
) {
    const int64_t M = V->n_out_rows;
    const int64_t K_cols = V->n_out_cols;
    if (K_cols <= 0 || ncols <= 0) return SSCM_OK;
    size_t elem_sz = (dtype_tag == SSCM_OK_F32) ? 4u : 8u;
    for (int64_t c = 0; c < K_cols; c++) sscm_zero_typed(Z, dtype_tag, (size_t)(c * ldz), (size_t)ncols);
    if (M == 0 || St->total_nnz == 0ULL || V->want_mask == 0ULL) return SSCM_OK;

    int fast_gt1 = (!V->has_dup_cols &&
                    (dtype_tag == SSCM_OK_F32 || dtype_tag == SSCM_OK_F64) &&
                    (V->vt == SSCM_VT_F64 ||
                     (!V->c_post && (V->vt == SSCM_VT_INT || V->vt == SSCM_VT_F32))));

    int nt = nthreads < 1 ? 1 : (nthreads > SSCM_MAXT ? SSCM_MAXT : nthreads);
    int need_rmm_sos = (!V->col_of_stored) &&
                       ((!St->L.tile_height_shift && fast_gt1) ? (St->max_tile_cap > SSCM_RMM_SEG_CAP) : 1);
    int32_t rmm_sos_cols = (St->L.tile_height_shift > 0 && fast_gt1)
                           ? St->L.n_cols
                           : St->L.col_cuts[St->L.grid_cols];
    sscm_store St_loc;
    int32_t *tmp_sos = NULL;
    if (sscm_store_with_sos(St, need_rmm_sos, rmm_sos_cols, nt, &St_loc, &tmp_sos) != SSCM_OK) {
        return SSCM_ENOMEM;
    }
    St = &St_loc;

    int cpost_in_epilogue = (fast_gt1 && dtype_tag == SSCM_OK_F64 && M <= ((int64_t)1 << 40) &&
                             sscm_can_factor_cpost_view(St, V) &&
                             sscm_umat_f64_in_band((const double *)U_mat, ldu, M, ncols));

    if (!St->L.tile_height_shift && fast_gt1) {
        /* Windowed 1-decode tile-owned `rSpMM` across all `ncols >= 1`:
           - `n_panels == 1` (`U_buf * ncols * elem_sz <= 2.125 MiB` & `ncols <= 128`): direct L2 `Z_seg` pass.
           - `n_panels > 1`: fused Panel-0 decode + compact L2 `(eq1, gt1)` sub-block tape replayed across balanced panels. */
        const int64_t W_ROWS = 4096;
        int64_t nw_cap = (M < W_ROWS) ? M : W_ROWS;
        uint32_t U_buf = (St->max_tile_cap < SSCM_RMM_SEG_CAP) ? St->max_tile_cap : SSCM_RMM_SEG_CAP;
        if (U_buf < 1u) U_buf = 1u;

#ifndef SSCM_RMM_PANEL_MAX_COLS
#define SSCM_RMM_PANEL_MAX_COLS 128
#endif
#ifndef SSCM_RMM_PANEL_MIN_KT
#define SSCM_RMM_PANEL_MIN_KT 16
#endif

        const size_t zseg_single_cap = (size_t)2176 << 10; /* 2.125 MiB (`>= 4096 * 65 * 8`) for 1-pass */
        const size_t zseg_multi_cap = (size_t)1024 << 10;  /* 1.0 MiB per worker when multi-panel so all cores fit in L2 */
        int n_panels = 1;
#ifdef __CPROVER__
        (void)zseg_single_cap; (void)zseg_multi_cap;
#ifndef SSCM_CBMC_COVER_PASS
        __CPROVER_assert((size_t)U_buf * (size_t)ncols * elem_sz <= zseg_single_cap,
                         "cbmc small-store rmm single_cap fits");
#endif
        if (ncols > SSCM_RMM_PANEL_MAX_COLS) {
            n_panels = (ncols + SSCM_RMM_PANEL_MAX_COLS - 1) / SSCM_RMM_PANEL_MAX_COLS;
            if (n_panels < 2) n_panels = 2;
        }
#else
        if (ncols > SSCM_RMM_PANEL_MAX_COLS || (size_t)U_buf * (size_t)ncols * elem_sz > zseg_single_cap) {
            int kt_cap = (int)(zseg_multi_cap / ((size_t)U_buf * elem_sz));
            int kt_hi = (SSCM_RMM_PANEL_MAX_COLS < 96) ? SSCM_RMM_PANEL_MAX_COLS : 96;
            if (kt_hi < SSCM_RMM_PANEL_MIN_KT) kt_hi = SSCM_RMM_PANEL_MIN_KT;
            if (kt_cap < SSCM_RMM_PANEL_MIN_KT) kt_cap = SSCM_RMM_PANEL_MIN_KT;
            if (kt_cap > kt_hi) kt_cap = kt_hi;
            n_panels = (ncols + kt_cap - 1) / kt_cap;
            if (n_panels < 2) n_panels = 2;
        }
#endif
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
            ws_pool = (void *)sscm_align_ptr64(ws_pool_raw);
        }

        int max_p = (nt <= 32) ? nt : 32;
        if (max_p < 1) max_p = 1;
#ifdef __CPROVER__
        sscm_rec stk_win_R[8] = {{0}};
        const uint8_t *stk_win_buf[8] = {NULL};
        double stk_win_w1[8] = {0.0};
        sscm_rmm_task stk_tasks[16] = {{0}};
#ifndef SSCM_CBMC_COVER_PASS
        __CPROVER_assert(nw_cap <= 8 && max_p <= 4, "cbmc small-store rmatmul win_R <= 8");
#endif
        sscm_rec *win_R = stk_win_R;
        const uint8_t **win_buf = stk_win_buf;
        double *win_w1 = stk_win_w1;
        sscm_rmm_task *tasks = stk_tasks;
#else
        sscm_rec *win_R = (sscm_rec *)malloc(sizeof(sscm_rec) * (size_t)nw_cap);
        const uint8_t **win_buf = (const uint8_t **)malloc(sizeof(const uint8_t *) * (size_t)nw_cap);
        double *win_w1 = (double *)malloc(sizeof(double) * (size_t)nw_cap);
        sscm_rmm_task *tasks = (sscm_rmm_task *)malloc(sizeof(sscm_rmm_task) * (size_t)(SSCM_MAX_GRID_COLS * max_p));
        if (!win_R || !win_buf || !win_w1 || !tasks) {
            free(ws_pool_raw); free(win_R); free((void *)win_buf); free(win_w1); free(tasks); free(tmp_sos);
            return SSCM_ENOMEM;
        }
#endif

        sscm_mutex seg_mu[SSCM_MAX_GRID_COLS];
        for (int s = 0; s < SSCM_MAX_GRID_COLS; s++) mutex_init(&seg_mu[s]);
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
                uint32_t U = sscm_tile_width(St, s);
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
                St, V, dtype_tag, ncols, kt_max, n_panels, cpost_in_epilogue, w0,
                win_R, win_buf, win_w1,
                U_mat, ldu, Z, ldz,
                tasks, seg_mu,
                ws_pool, n_ws_slots, ws_stride, u_w1_bytes, zseg_bytes
            };
            rc = sscm_parallel_for(n_tasks, nt_seg, sscm_rmm_seg_item, &sctx, &seg_spec);
            if (rc != SSCM_OK) break;
        }

        for (int s = 0; s < SSCM_MAX_GRID_COLS; s++) mutex_destroy(&seg_mu[s]);
        free(ws_pool_raw);
#ifndef __CPROVER__
        free(win_R);
        free((void *)win_buf);
        free(win_w1);
        free(tasks);
#endif
        free(tmp_sos);
        return rc;
    }

    if (St->L.tile_height_shift > 0 && fast_gt1) {
        int rc = sscm_rmatmul_tr_fast(St, V, U_mat, ldu, ncols, dtype_tag, nt, cpost_in_epilogue, Z, ldz);
        free(tmp_sos);
        return rc;
    }

    int n_slots = nt + 2;
    int64_t slot_rows = fast_gt1 ? (int64_t)St->L.n_cols : K_cols;
    if (slot_rows < 1) slot_rows = 1;
    size_t bytes_per_col = (size_t)n_slots * (size_t)slot_rows * elem_sz;

    /* Choose balanced column-panel width `kt_max` so `n_slots * slot_rows * kt_max * elem_sz <= 48 MiB` */
    int kt_cap = (bytes_per_col > 0u) ? (int)(((size_t)48 << 20) / bytes_per_col) : ncols;
    if (kt_cap < 1) kt_cap = 1;
    if (kt_cap > ncols) kt_cap = ncols;
    int n_fb_panels = (ncols + kt_cap - 1) / kt_cap;
    int kt_max = (ncols + n_fb_panels - 1) / n_fb_panels;

    size_t slot_z_cnt = (size_t)n_slots * (size_t)slot_rows * (size_t)kt_max;
#ifdef __CPROVER__
#ifndef SSCM_CBMC_COVER_PASS
    __CPROVER_assert(slot_z_cnt <= 48u, "cbmc small-store slot_Z <= 48");
#endif
    const size_t slot_z_alloc = 48u;
#else
    const size_t slot_z_alloc = slot_z_cnt;
#endif
    void *slot_Z = NULL;
    if (dtype_tag == SSCM_OK_F32) slot_Z = (void *)(float *)malloc(slot_z_alloc * sizeof(float));
    else if (dtype_tag == SSCM_OK_I64) slot_Z = (void *)(int64_t *)malloc(slot_z_alloc * sizeof(int64_t));
    else slot_Z = (void *)(double *)malloc(slot_z_alloc * sizeof(double));
    if (!slot_Z) { free(tmp_sos); return SSCM_ENOMEM; }

    int64_t block_rows = 1024;
    if (M / block_rows < (int64_t)nt * 2) {
        block_rows = M / ((int64_t)nt * 4);
        if (St->L.tile_height_shift > 0) block_rows = (block_rows + 63) & ~(int64_t)63;
        if (block_rows < 64) block_rows = 64;
    }
    int64_t n_blocks = (M + block_rows - 1) / block_rows;

    int rc = SSCM_OK;
    for (int k0 = 0; k0 < ncols; k0 += kt_max) {
        int kt = (ncols - k0 < kt_max) ? (ncols - k0) : kt_max;
        sscm_zero_typed(slot_Z, dtype_tag, 0u, (size_t)n_slots * (size_t)slot_rows * (size_t)kt);

        sscm_rmatmul_ctx ctx = {0};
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
        rc = St->L.tile_height_shift
                 ? sscm_parallel_for(n_blocks, nt, sscm_rmatmul_item_tr, &ctx, &spec)
                 : sscm_parallel_for(n_blocks, nt, sscm_rmatmul_item, &ctx, &spec);
        int err = atomic_get32(&ctx.err);
        if (rc == SSCM_OK && err != 0) rc = err;
        if (rc != SSCM_OK) break;

        /* Reduce across slots & scatter to `Z[:, k0 .. k0 + kt)` */
        if (fast_gt1) {
            const int32_t G = St->L.n_cols;
            if (V->col_of_stored) {
                for (int32_t sid = 0; sid < G; sid++) {
                    int32_t co = V->col_of_stored[sid];
                    if (co < 0) continue;
                    size_t d_off = (size_t)((int64_t)co * ldz + k0);
                    if (dtype_tag == SSCM_OK_F32) {
                        float *zb = (float *)Z;
                        const float *sb = (const float *)slot_Z;
                        for (int s = 0; s < n_slots; s++) {
                            size_t s_off = ((size_t)s * (size_t)slot_rows + (size_t)sid) * (size_t)kt;
                            for (int k = 0; k < kt; k++) zb[d_off + (size_t)k] += sb[s_off + (size_t)k];
                        }
                    } else {
                        double *zb = (double *)Z;
                        const double *sb = (const double *)slot_Z;
                        for (int s = 0; s < n_slots; s++) {
                            size_t s_off = ((size_t)s * (size_t)slot_rows + (size_t)sid) * (size_t)kt;
                            for (int k = 0; k < kt; k++) zb[d_off + (size_t)k] += sb[s_off + (size_t)k];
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
                        size_t d_off = (size_t)((int64_t)co * ldz + k0);
                        if (dtype_tag == SSCM_OK_F32) {
                            float *zb = (float *)Z;
                            const float *sb = (const float *)slot_Z;
                            for (int s = 0; s < n_slots; s++) {
                                size_t s_off = ((size_t)s * (size_t)slot_rows + (size_t)sid) * (size_t)kt;
                                for (int k = 0; k < kt; k++) zb[d_off + (size_t)k] += sb[s_off + (size_t)k];
                            }
                        } else {
                            double *zb = (double *)Z;
                            const double *sb = (const double *)slot_Z;
                            for (int s = 0; s < n_slots; s++) {
                                size_t s_off = ((size_t)s * (size_t)slot_rows + (size_t)sid) * (size_t)kt;
                                for (int k = 0; k < kt; k++) zb[d_off + (size_t)k] += sb[s_off + (size_t)k];
                            }
                        }
                    }
                }
                sscm_sos_iter_free(&it);
            }
        } else {
            for (int64_t co = 0; co < K_cols; co++) {
                size_t d_off = (size_t)(co * ldz + k0);
                if (dtype_tag == SSCM_OK_I64) {
                    int64_t *zb = (int64_t *)Z;
                    const int64_t *sb = (const int64_t *)slot_Z;
                    for (int s = 0; s < n_slots; s++) {
                        size_t s_off = ((size_t)s * (size_t)slot_rows + (size_t)co) * (size_t)kt;
                        for (int k = 0; k < kt; k++) zb[d_off + (size_t)k] += sb[s_off + (size_t)k];
                    }
                } else if (dtype_tag == SSCM_OK_F32) {
                    float *zb = (float *)Z;
                    const float *sb = (const float *)slot_Z;
                    for (int s = 0; s < n_slots; s++) {
                        size_t s_off = ((size_t)s * (size_t)slot_rows + (size_t)co) * (size_t)kt;
                        for (int k = 0; k < kt; k++) zb[d_off + (size_t)k] += sb[s_off + (size_t)k];
                    }
                } else {
                    double *zb = (double *)Z;
                    const double *sb = (const double *)slot_Z;
                    for (int s = 0; s < n_slots; s++) {
                        size_t s_off = ((size_t)s * (size_t)slot_rows + (size_t)co) * (size_t)kt;
                        for (int k = 0; k < kt; k++) zb[d_off + (size_t)k] += sb[s_off + (size_t)k];
                    }
                }
            }
        }
    }

    free(tmp_sos);
    free(slot_Z);
    return rc;
}

/* ---------------------------------------------------------------- 4. Sparse Upper-Triangle Gram (`sscm_gram_csr`) */

/* Accumulates `out_gram += X^T @ X` (upper triangle `i <= j`, then mirrored by caller) in `float64`
   without contention by partitioning output row intervals `[c0, c1)` across worker items! */
typedef struct {
    int64_t nrows;
    int32_t ncols;
    const int64_t *indptr;
    const int32_t *indices;
    const void *data;
    int is_f32;
    int32_t blk_cols;
    double *out_gram; /* [ncols * ncols] */
} sscm_gram_csr_ctx;

static void sscm_gram_csr_item(void *vctx, int64_t tile, sscm_scratch *sc) {
    sscm_gram_csr_ctx *ctx = (sscm_gram_csr_ctx *)vctx;
    const int32_t G = ctx->ncols;
    const int32_t c_lo = (int32_t)(tile * ctx->blk_cols);
    const int32_t c_hi = (c_lo + ctx->blk_cols < G) ? (c_lo + ctx->blk_cols) : G;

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
                size_t g_off = (size_t)ci * (size_t)G;
                for (int64_t b = a; b < p1; b++) {
                    ctx->out_gram[g_off + (size_t)ctx->indices[b]] += vi * (double)d[b];
                }
            }
        } else {
            const double *d = (const double *)ctx->data;
            for (int64_t a = lo; a < p1; a++) {
                int32_t ci = ctx->indices[a];
                if (ci >= c_hi) break;
                double vi = d[a];
                size_t g_off = (size_t)ci * (size_t)G;
                for (int64_t b = a; b < p1; b++) {
                    ctx->out_gram[g_off + (size_t)ctx->indices[b]] += vi * d[b];
                }
            }
        }
        if ((r & 255) == 0 && sscm_job_stop_often(sc)) return;
    }
}

SSCM_UNUSED static int sscm_gram_csr(
    int64_t nrows, int32_t ncols,
    const int64_t *indptr, const int32_t *indices, const void *data, int is_f32,
    int nthreads, double *accum_gram /* [ncols * ncols] */
) {
    if (nrows <= 0 || ncols <= 0) return SSCM_OK;
    int nt = nthreads < 1 ? 1 : (nthreads > SSCM_MAXT ? SSCM_MAXT : nthreads);
    int32_t blk_cols = ncols / (nt * 8);
    if (blk_cols < 8) blk_cols = 8;
    if (blk_cols > 128) blk_cols = 128;
    int64_t n_tiles = (ncols + blk_cols - 1) / blk_cols;
    sscm_gram_csr_ctx ctx = {nrows, ncols, indptr, indices, data, is_f32, blk_cols, accum_gram};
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

#ifndef SSCM_SPA_ARRAY_MAX_K
#define SSCM_SPA_ARRAY_MAX_K 2097152
#endif

#ifndef SSCM_HASH_SPA_INIT_CAP
#define SSCM_HASH_SPA_INIT_CAP 2048u
#endif

static int sscm_cmp_i32_asc_spgemm(const void *pa, const void *pb) {
    int32_t a = *(const int32_t *)pa;
    int32_t b = *(const int32_t *)pb;
    return (a > b) - (a < b);
}

static inline void sscm_sort_spa_cols(int32_t *cols, int32_t *tmp, int32_t n, int32_t max_col_excl) {
    if (n <= 1) return;
#ifdef __CPROVER__
#ifndef SSCM_CBMC_COVER_PASS
    __CPROVER_assert(n <= 48, "cbmc small-store spa cols <= 48");
#endif
    (void)tmp;
    (void)max_col_excl;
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
#endif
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
    *hs = (sscm_hash_spa){0};
    hs->cap = init_cap;
    size_t ec = (size_t)(init_cap >> 1);
#ifdef __CPROVER__
#ifndef SSCM_CBMC_COVER_PASS
    __CPROVER_assert(init_cap <= 32u && ec <= 16u, "cbmc small-store hash_spa init_cap <= 32");
#endif
    hs->slots = (int32_t *)malloc(sizeof(int32_t) * 32u);
    hs->cols = (int32_t *)malloc(sizeof(int32_t) * 16u);
    hs->vals = (double *)malloc(sizeof(double) * 16u);
    if (!hs->slots || !hs->cols || !hs->vals) {
        free(hs->slots); free(hs->cols); free(hs->vals);
        *hs = (sscm_hash_spa){0};
        return SSCM_ENOMEM;
    }
    for (uint32_t k = 0u; k < init_cap; k++) hs->slots[k] = -1;
    return SSCM_OK;
#else
    hs->slots = (int32_t *)malloc(sizeof(int32_t) * (size_t)init_cap);
    hs->cols = (int32_t *)malloc(sizeof(int32_t) * ec);
    hs->vals = (double *)malloc(sizeof(double) * ec);
    if (!hs->slots || !hs->cols || !hs->vals) {
        free(hs->slots); free(hs->cols); free(hs->vals);
        *hs = (sscm_hash_spa){0};
        return SSCM_ENOMEM;
    }
    memset(hs->slots, 0xFF, sizeof(int32_t) * (size_t)init_cap);
    return SSCM_OK;
#endif
}

static void sscm_hash_spa_free(sscm_hash_spa *hs) {
    free(hs->slots); free(hs->cols); free(hs->vals);
    *hs = (sscm_hash_spa){0};
}

static int sscm_hash_spa_grow(sscm_hash_spa *hs) {
    uint32_t nc = hs->cap << 1;
    if (nc <= hs->cap || nc < 2u) return SSCM_ENOMEM;
    size_t nec = (size_t)(nc >> 1);
#ifdef __CPROVER__
#ifndef SSCM_CBMC_COVER_PASS
    __CPROVER_assert(nc <= 32u && nec <= 16u, "cbmc small-store hash_spa grow cap <= 32");
#endif
    int32_t *ns = hs->slots;
    for (uint32_t k = 0u; k < nc; k++) ns[k] = -1;
    uint32_t mask = nc - 1u;
    for (int32_t i = 0; i < hs->len; i++) {
        uint32_t h = ((uint32_t)hs->cols[i] * 2654435761u) & mask;
        while (ns[h] >= 0) h = (h + 1u) & mask;
        ns[h] = i;
    }
    hs->cap = nc;
    return SSCM_OK;
#else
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
#endif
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
#ifdef SSCM_CANARY_BUG_11
        h = (h + 2u) & mask;
#else
        h = (h + 1u) & mask;
#endif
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
#ifdef __CPROVER__
#ifndef SSCM_CBMC_COVER_PASS
    __CPROVER_assert(need <= 32u, "cbmc spgemm blk need <= 32");
#endif
    if (b->cap >= 32u) return SSCM_OK;
    free(b->idx);
    free(b->dat);
    b->idx = (int32_t *)calloc(32u, sizeof(int32_t));
    if (esz == 4u) b->dat = (uint8_t *)(float *)calloc(32u, sizeof(float));
    else b->dat = (uint8_t *)(double *)calloc(32u, sizeof(double));
    b->cap = 32u;
    return SSCM_OK;
#else
    size_t nc = b->cap ? (b->cap + (b->cap >> 1) + add_n + 64u) : (add_n < 256u ? 256u : add_n * 2u);
    int32_t *ni = (int32_t *)realloc(b->idx, sizeof(int32_t) * nc);
    if (ni) b->idx = ni;
    uint8_t *nd = (uint8_t *)realloc(b->dat, esz * nc);
    if (nd) b->dat = nd;
    if (!ni || !nd) return SSCM_ENOMEM;
    b->cap = nc;
    return SSCM_OK;
#endif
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
        size_t b_off = bb->len;
        int64_t kept = 0;
        if (dtype_tag == SSCM_OK_F32) {
            float *dat_f = (float *)bb->dat;
            for (int32_t t = 0; t < n_nz; t++) {
                int32_t c = nz_cols[t];
                float fv = (float)acc[c];
                if (fv != 0.0f) {
                    bb->idx[b_off + (size_t)kept] = c;
                    dat_f[b_off + (size_t)kept] = fv;
                    kept++;
                }
            }
        } else {
            double *dat_d = (double *)bb->dat;
            for (int32_t t = 0; t < n_nz; t++) {
                int32_t c = nz_cols[t];
                double dv = acc[c];
                if (dv != 0.0) {
                    bb->idx[b_off + (size_t)kept] = c;
                    dat_d[b_off + (size_t)kept] = dv;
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
    /* Sort `0..hn-1` indices by column via typed insertion/radix sort on cols */
#ifdef __CPROVER__
#ifndef SSCM_CBMC_COVER_PASS
    __CPROVER_assert(hn <= 16, "cbmc small-store hash_spa flush hn <= 16");
#endif
    int32_t ord_stk[16];
    int32_t *ord = ord_stk;
#else
    int32_t *ord = (int32_t *)malloc(sizeof(int32_t) * (size_t)hn);
    if (!ord) return SSCM_ENOMEM;
#endif
    for (int32_t i = 0; i < hn; i++) ord[i] = hspa->cols[i];
    sscm_sort_spa_cols(ord, NULL, hn, K);

    size_t b_off = bb->len;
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
                bb->idx[b_off + (size_t)kept] = c;
                ((float *)bb->dat)[b_off + (size_t)kept] = fv;
                kept++;
            }
        } else if (dv != 0.0) {
            bb->idx[b_off + (size_t)kept] = c;
            ((double *)bb->dat)[b_off + (size_t)kept] = dv;
            kept++;
        }
    }
#ifndef __CPROVER__
    free(ord);
#endif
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
    sscm_hash_spa hspa = {0};
#ifdef __CPROVER__
    double stk_acc[16] = {0.0};
    uint32_t stk_mark[16] = {0u};
    int32_t stk_nzc[16] = {0};
#endif

    if (ctx->use_array_spa) {
#ifdef __CPROVER__
        if (K <= 16) {
            acc = stk_acc;
            mark = stk_mark;
            nz_cols = stk_nzc;
            nz_tmp = NULL;
        } else
#endif
        sscm_spgemm_carve_spa(sc, K, &acc, &mark, &nz_cols, &nz_tmp);
    } else if (sscm_hash_spa_init(&hspa, SSCM_HASH_SPA_INIT_CAP) != SSCM_OK) {
        atomic_claim32(&ctx->err, SSCM_ENOMEM);
        return;
    }

    sscm_row_lut lut = {0};
    const int is_raw = (V->eval_mode == SSCM_EVAL_RAW);
    const int is_lut = (V->eval_mode == SSCM_EVAL_LUT);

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
                uint32_t glo = (uint32_t)St->L.col_cuts[s];
                uint32_t U = sscm_tile_width(St, s);
                size_t vpos = 0u;
                uint32_t m = sscm_tile(buf, &R, s, U, sc->ids, NULL, sc, &vpos);
                if (!m) continue;
                sscm_vh H;
                sscm_vhdr(buf, vpos, R.tile_end[s], m, &H);
                if (H.all_ones && !V->c_post && (is_raw || is_lut)) {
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
                    sscm_eval_seg_chunk_f64(V, &lut, ro, glo, sc->ids + o, vsrc ? (vsrc + o) : NULL, e, 1, vchunk);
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
                uint32_t glo = (uint32_t)St->L.col_cuts[s];
                uint32_t U = sscm_tile_width(St, s);
                uint32_t m = sscm_tile(buf, &R, s, U, sc->ids, sc->vals, sc, NULL);
                for (uint32_t j = 0; j < m; j++) {
                    int32_t sid = (int32_t)(glo + sc->ids[j]);
                    uint32_t rx = sc->vals[j];
                    int64_t d_cnt = 1, d0 = 0;
                    int use_dup = 0;
                    int32_t single_co = 0;
                    if (!V->col_of_stored) single_co = St->L.src_of_stored[sid];
                    else if (!V->has_dup_cols) { single_co = V->col_of_stored[sid]; if (single_co < 0) continue; }
                    else {
                        int64_t d1 = V->col_dup_ptr[sid + 1];
                        d0 = V->col_dup_ptr[sid];
                        d_cnt = d1 - d0;
                        if (d_cnt <= 0) continue;
                        use_dup = 1;
                    }
                    for (int64_t d = 0; d < d_cnt; d++) {
                        int32_t co = use_dup ? V->col_dup_out[d0 + d] : single_co;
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
    size_t d_off = (size_t)dst_off;
    if (ctx->use_i64_idx) {
        int64_t *di = (int64_t *)ctx->out_idx;
        for (size_t i = 0; i < n; i++) di[d_off + i] = (int64_t)bb->idx[i];
    } else {
        int32_t *di = (int32_t *)ctx->out_idx;
        for (size_t i = 0; i < n; i++) di[d_off + i] = bb->idx[i];
    }
    if (ctx->esz == 4u) {
        float *dd = (float *)ctx->out_dat;
        const float *sd = (const float *)bb->dat;
        for (size_t i = 0; i < n; i++) dd[d_off + i] = sd[i];
    } else {
        double *dd = (double *)ctx->out_dat;
        const double *sd = (const double *)bb->dat;
        for (size_t i = 0; i < n; i++) dd[d_off + i] = sd[i];
    }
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
#ifdef __CPROVER__
#ifndef SSCM_CBMC_COVER_PASS
    __CPROVER_assert(total_nnz <= 32, "cbmc small-store spgemm total_nnz <= 32");
#endif
    const size_t alloc_n = 32u;
#else
    size_t alloc_n = (total_nnz > 0) ? (size_t)total_nnz : 1u;
#endif

    void *ibuf = NULL;
    if (is_i64) ibuf = (void *)(int64_t *)malloc(alloc_n * sizeof(int64_t));
    else ibuf = (void *)(int32_t *)malloc(alloc_n * sizeof(int32_t));
    uint8_t *dbuf = NULL;
    if (dtype_tag == SSCM_OK_F32) dbuf = (uint8_t *)(float *)malloc(alloc_n * sizeof(float));
    else dbuf = (uint8_t *)(double *)malloc(alloc_n * sizeof(double));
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

SSCM_UNUSED static int sscm_matmul_sparse_csr(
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
                            St->L.col_cuts[St->L.grid_cols], nt, &St_loc, &tmp_sos) != SSCM_OK) {
        return SSCM_ENOMEM;
    }

    int64_t *st_ptr = NULL;
    int32_t *st_col = NULL;
    double *st_val = NULL;
    uint64_t m_want_mask = V->want_mask;

    if (fast_st) {
        const int32_t G = St_loc.L.n_cols;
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
            sscm_sos_iter_free(&it);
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
#ifdef __CPROVER__
#ifndef SSCM_CBMC_COVER_PASS
        __CPROVER_assert((size_t)tot <= 32u, "cbmc small-store spgemm st_alloc <= 32");
#endif
        const size_t st_alloc = 32u;
#else
        const size_t st_alloc = (size_t)tot;
#endif
        st_col = (int32_t *)malloc(sizeof(int32_t) * st_alloc);
        st_val = (double *)malloc(sizeof(double) * st_alloc);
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
                int64_t dst = st_ptr[sid];
                for (int64_t p = p0; p < p1; p++, dst++) {
                    st_col[dst] = m_indices[p];
                    st_val[dst] = m_data[p];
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
                    int64_t dst = st_ptr[sid];
                    for (int64_t p = p0; p < p1; p++, dst++) {
                        st_col[dst] = m_indices[p];
                        st_val[dst] = m_data[p];
                    }
                }
            }
            sscm_sos_iter_free(&it);
        }
        m_want_mask = 0ULL;
        for (int s = 0; s < St_loc.L.grid_cols; s++) {
            if (st_ptr[St_loc.L.col_cuts[s + 1]] > st_ptr[St_loc.L.col_cuts[s]]) m_want_mask |= (1ULL << s);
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

    sscm_spgemm_ctx ctx = {0};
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
    int rc = St_loc.L.tile_height_shift
                 ? sscm_parallel_for(n_blocks, nt, sscm_spgemm_item_tr, &ctx, &spec)
                 : sscm_parallel_for(n_blocks, nt, sscm_spgemm_item, &ctx, &spec);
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
    const int is_lut = (V->eval_mode == SSCM_EVAL_LUT);
    const int fast_st = (!V->has_dup_cols &&
                         (V->vt == SSCM_VT_F64 ||
                          (!V->c_post && (V->vt == SSCM_VT_INT || V->vt == SSCM_VT_F32 || V->vt == SSCM_VT_BOOL))));

    double *acc = NULL;
    uint32_t *mark = NULL;
    int32_t *nz_cols = NULL, *nz_tmp = NULL;
    uint32_t tag = 1u;
    sscm_hash_spa hspa = {0};
#ifdef __CPROVER__
    double stk_acc[16] = {0.0};
    uint32_t stk_mark[16] = {0u};
    int32_t stk_nzc[16] = {0};
#endif

    if (ctx->is_csr_out) {
        if (ctx->use_array_spa) {
#ifdef __CPROVER__
            if (C <= 16) {
                acc = stk_acc; mark = stk_mark; nz_cols = stk_nzc; nz_tmp = NULL;
            } else
#endif
            sscm_spgemm_carve_spa(sc, C, &acc, &mark, &nz_cols, &nz_tmp);
        } else if (sscm_hash_spa_init(&hspa, SSCM_HASH_SPA_INIT_CAP) != SSCM_OK) {
            atomic_claim32(&ctx->err, SSCM_ENOMEM);
            return;
        }
    } else if (ctx->use_array_spa) {
#ifdef __CPROVER__
        if (C <= 16) acc = stk_acc;
        else
#endif
        acc = (double *)sc->extra;
    }

    sscm_row_lut lut = {0};
    for (int64_t i = i0; i < i1; i++) {
        int64_t wp0 = ctx->w_indptr[i], wp1 = ctx->w_indptr[i + 1];
        size_t y_off = (size_t)(i * ctx->ldy);
        if (!ctx->is_csr_out) {
            if (wp0 >= wp1) {
                sscm_zero_typed(ctx->Y, ctx->dtype_tag, y_off, (size_t)C);
                continue;
            }
            if (acc) memset(acc, 0, sizeof(double) * (size_t)C);
            else sscm_zero_typed(ctx->Y, ctx->dtype_tag, y_off, (size_t)C);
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
                uint32_t glo = (uint32_t)St->L.col_cuts[s];
                uint32_t U = sscm_tile_width(St, s);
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
                                ((float *)ctx->Y)[y_off + (size_t)co] += (float)prod;
                            } else {
                                ((double *)ctx->Y)[y_off + (size_t)co] += prod;
                            }
                        }
                    }
                } else {
                    for (uint32_t j = 0; j < m; j++) {
                        int32_t sid = (int32_t)(glo + sc->ids[j]);
                        uint32_t rx = H.all_ones ? 1u : sc->vals[j];
                        int64_t d_cnt = 1, d0 = 0;
                        int use_dup = 0;
                        int32_t single_co = 0;
                        if (!V->col_of_stored) single_co = St->L.src_of_stored[sid];
                        else if (!V->has_dup_cols) { single_co = V->col_of_stored[sid]; if (single_co < 0) continue; }
                        else {
                            int64_t d1 = V->col_dup_ptr[sid + 1];
                            d0 = V->col_dup_ptr[sid];
                            d_cnt = d1 - d0;
                            if (d_cnt <= 0) continue;
                            use_dup = 1;
                        }
                        for (int64_t d = 0; d < d_cnt; d++) {
                            int32_t co = use_dup ? V->col_dup_out[d0 + d] : single_co;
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
                                ((float *)ctx->Y)[y_off + (size_t)co] += (float)prod;
                            } else {
                                ((double *)ctx->Y)[y_off + (size_t)co] += prod;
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
                float *yb = (float *)ctx->Y;
                for (int32_t c = 0; c < C; c++) yb[y_off + (size_t)c] = (float)acc[c];
            } else {
                double *yb = (double *)ctx->Y;
                for (int32_t c = 0; c < C; c++) yb[y_off + (size_t)c] = acc[c];
            }
        }
        if (sscm_job_stop_often(sc)) break;
    }

    if (ctx->is_csr_out && !ctx->use_array_spa) sscm_hash_spa_free(&hspa);
}

SSCM_UNUSED static int sscm_rspgemm_item_dispatch(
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

    if (m_rows == 0 || C <= 0 || N_x <= 0 || w_nnz <= 0 || St->total_nnz == 0ULL || V->want_mask == 0ULL) {
        if (is_csr_out) {
            memset(out_indptr, 0, sizeof(int64_t) * (size_t)(m_rows + 1));
            *out_idx_buf = malloc(1u);
            *out_dat_buf = (uint8_t *)malloc(1u);
            if (!*out_idx_buf || !*out_dat_buf) { free(*out_idx_buf); free(*out_dat_buf); return SSCM_ENOMEM; }
        } else if (m_rows > 0 && C > 0) {
            for (int64_t r = 0; r < m_rows; r++) sscm_zero_typed(Y, dtype_tag, (size_t)(r * ldy), (size_t)C);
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
    if (sscm_store_with_sos(St, !V->col_of_stored, St->L.col_cuts[St->L.grid_cols], nt, &St_loc, &tmp_sos) != SSCM_OK) {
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

    sscm_rsp_ctx ctx = {0};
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

    int rc;
    if (St_loc.L.tile_height_shift) {
        if (is_csr_out) {
            rc = sscm_parallel_for(n_blocks, nt, sscm_rspgemm_item_tr, &ctx, &spec);
        } else {
            rc = sscm_parallel_for(n_blocks, nt, sscm_rmatmul_sparse_item_tr, &ctx, &spec);
        }
    } else {
        rc = sscm_parallel_for(n_blocks, nt, sscm_rmatmul_sparse_item, &ctx, &spec);
    }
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

#endif /* SSCM_OPS_SPMM_H */
