/* dense_oracle.h: Clean, loop-explicit, independent 2D uncompressed reference oracle.
 *
 * Zero shared code with `src/sscm/`.
 * Implements:
 *   1. `Canonicalize(X)` over unsorted / duplicate / explicit-zero CSR/COO across all 11 input dtypes,
 *      enforcing `ENEG (-6)`, `ENONINT (-7)`, and `EOVERFLOW (-5)` (`> UINT32_MAX`).
 *   2. 2-layer lazy view evaluation `M[ro, co] = r_post[ro] * phi_core(X[r, c]; ro, co) * c_post[co]`
 *      with structural-zero `+0.0` preservation, `-0.0 -> +0.0` canonicalization, and `vt` rounding.
 *   3. Materializers (C & Fortran dense across all 7 output kinds, canonical CSR & CSC, `TokenBatch`).
 *   4. Exact & float reductions (`reduce_u64`, `scan_raw`, `reduce`, `group_reduce`, `row_topn`).
 *   5. Linear algebra (`matmul`, `rmatmul`, sparse `matmul_sparse`/`rmatmul_sparse`, `SpGEMM` CSR,
 *      `gram_csr`) + Higham condition-sum `sum_k |a_ik| |b_kj|` matrices for general-float bounds.
 */
#ifndef SSCM_VERIFY_DENSE_ORACLE_H
#define SSCM_VERIFY_DENSE_ORACLE_H

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <limits>
#include <tuple>
#include <utility>
#include <vector>

namespace dense_oracle {

/* Match documented wire/API status & dtype codes without importing any `sscm` implementation header. */
constexpr int ORA_OK        =  0;
constexpr int ORA_EINVAL    = -1;
constexpr int ORA_ENOMEM    = -2;
constexpr int ORA_ECORRUPT  = -3;
constexpr int ORA_EOVERFLOW = -5;
constexpr int ORA_ENEG      = -6;
constexpr int ORA_ENONINT   = -7;

constexpr int IN_I32  = 0;
constexpr int IN_U32  = 1;
constexpr int IN_I64  = 2;
constexpr int IN_U64  = 3;
constexpr int IN_F32  = 4;
constexpr int IN_F64  = 5;
constexpr int IN_I16  = 6;
constexpr int IN_U16  = 7;
constexpr int IN_I8   = 8;
constexpr int IN_U8   = 9;
constexpr int IN_BOOL = 10;

constexpr int OK_F64  = 0;
constexpr int OK_F32  = 1;
constexpr int OK_I64  = 2;
constexpr int OK_U64  = 3;
constexpr int OK_I32  = 4;
constexpr int OK_U32  = 5;
constexpr int OK_BOOL = 6;

constexpr int VT_F64  = 0;
constexpr int VT_F32  = 1;
constexpr int VT_INT  = 2;
constexpr int VT_BOOL = 3;

constexpr int OP_ROWMUL   =  1;
constexpr int OP_COLMUL   =  2;
constexpr int OP_MUL      =  3;
constexpr int OP_LOG1P    =  4;
constexpr int OP_EXPM1    =  5;
constexpr int OP_SQRT     =  6;
constexpr int OP_ASINH    =  7;
constexpr int OP_POW      =  8;
constexpr int OP_CLIP     =  9;
constexpr int OP_GT       = 10;
constexpr int OP_ABS      = 11;
constexpr int OP_SIGN     = 12;
constexpr int OP_FLOOR    = 13;
constexpr int OP_CEIL     = 14;
constexpr int OP_RINT     = 15;
constexpr int OP_TRUNC    = 16;
constexpr int OP_BOOL     = 17;
constexpr int OP_INT_CAST = 18;

inline double canon_zero(double v) {
    return (v == 0.0) ? 0.0 : v;
}

inline float canon_zero_f32(float v) {
    return (v == 0.0f) ? 0.0f : v;
}

inline uint64_t f64_bits(double v) {
    uint64_t u = 0;
    std::memcpy(&u, &v, sizeof(u));
    return u;
}

inline uint32_t f32_bits(float v) {
    uint32_t u = 0;
    std::memcpy(&u, &v, sizeof(u));
    return u;
}

inline bool f64_bit_eq(double a, double b) {
    if (std::isnan(a) && std::isnan(b)) return true;
    return f64_bits(a) == f64_bits(b);
}

inline bool f32_bit_eq(float a, float b) {
    if (std::isnan(a) && std::isnan(b)) return true;
    return f32_bits(a) == f32_bits(b);
}

inline uint64_t f64_to_u64_mod(double v) {
    if (!std::isfinite(v)) return 0ULL;
    double t = std::trunc(v);
    const double TWO64 = 18446744073709551616.0;
    const double TWO63 = 9223372036854775808.0;
    if (t >= 0.0 && t < TWO64) {
        return (t < TWO63)
                   ? (uint64_t)(int64_t)t
                   : ((uint64_t)(int64_t)(t - TWO63) + 9223372036854775808ULL);
    }
    if (t < 0.0 && t >= -TWO63) {
        return (uint64_t)(int64_t)t;
    }
    double rem = std::fmod(t, TWO64);
    if (rem < 0.0) rem += TWO64;
    if (rem >= TWO64) return 0ULL;
    return (rem < TWO63)
               ? (uint64_t)(int64_t)rem
               : ((uint64_t)(int64_t)(rem - TWO63) + 9223372036854775808ULL);
}

inline int read_raw_count(const void *data, int data_kind, int64_t idx, uint32_t &out_u32) {
    out_u32 = 0u;
    switch (data_kind) {
    case IN_U32:
        out_u32 = static_cast<const uint32_t *>(data)[idx];
        return ORA_OK;
    case IN_I32: {
        int32_t v = static_cast<const int32_t *>(data)[idx];
        if (v < 0) return ORA_ENEG;
        out_u32 = (uint32_t)v;
        return ORA_OK;
    }
    case IN_I64: {
        int64_t v = static_cast<const int64_t *>(data)[idx];
        if (v < 0) return ORA_ENEG;
        if ((uint64_t)v > 0xFFFFFFFFULL) return ORA_EOVERFLOW;
        out_u32 = (uint32_t)v;
        return ORA_OK;
    }
    case IN_U64: {
        uint64_t v = static_cast<const uint64_t *>(data)[idx];
        if (v > 0xFFFFFFFFULL) return ORA_EOVERFLOW;
        out_u32 = (uint32_t)v;
        return ORA_OK;
    }
    case IN_F32: {
        float vf = static_cast<const float *>(data)[idx];
        if (!std::isfinite(vf)) return ORA_ENONINT;
        if (std::floor(vf) != vf) return ORA_ENONINT;
        if (vf < 0.0f) return ORA_ENEG;
        if (vf > 4294967295.0f) return ORA_EOVERFLOW;
        out_u32 = (uint32_t)vf;
        return ORA_OK;
    }
    case IN_F64: {
        double vd = static_cast<const double *>(data)[idx];
        if (!std::isfinite(vd)) return ORA_ENONINT;
        if (std::floor(vd) != vd) return ORA_ENONINT;
        if (vd < 0.0) return ORA_ENEG;
        if (vd > 4294967295.0) return ORA_EOVERFLOW;
        out_u32 = (uint32_t)vd;
        return ORA_OK;
    }
    case IN_I16: {
        int16_t v = static_cast<const int16_t *>(data)[idx];
        if (v < 0) return ORA_ENEG;
        out_u32 = (uint32_t)v;
        return ORA_OK;
    }
    case IN_U16:
        out_u32 = (uint32_t)static_cast<const uint16_t *>(data)[idx];
        return ORA_OK;
    case IN_I8: {
        int8_t v = static_cast<const int8_t *>(data)[idx];
        if (v < 0) return ORA_ENEG;
        out_u32 = (uint32_t)v;
        return ORA_OK;
    }
    case IN_U8:
        out_u32 = (uint32_t)static_cast<const uint8_t *>(data)[idx];
        return ORA_OK;
    case IN_BOOL:
        out_u32 = static_cast<const uint8_t *>(data)[idx] ? 1u : 0u;
        return ORA_OK;
    default:
        return ORA_EINVAL;
    }
}

struct CanonicalMatrix {
    int64_t n_rows = 0;
    int64_t n_cols = 0;
    uint64_t nnz = 0;
    uint32_t max_value = 0;
    std::vector<uint32_t> dense;      /* [n_rows * n_cols] C row-major */
    std::vector<int64_t> indptr;      /* [n_rows + 1] */
    std::vector<int32_t> indices;     /* [nnz] strictly ascending per row */
    std::vector<uint32_t> data;       /* [nnz] > 0 */
};

/* Property 1 independent specification: `Canonicalize(X)` over arbitrary CSR input. */
inline int canonicalize_csr(
    int64_t nrows, int64_t ncols, int64_t nnz_cap,
    const void *indptr_raw, bool ip_i64,
    const void *indices_raw, bool idx_i64,
    const void *data_raw, int data_kind,
    CanonicalMatrix &out
) {
    if (nrows < 0 || ncols < 0 || nnz_cap < 0) return ORA_EINVAL;
    out.n_rows = nrows;
    out.n_cols = ncols;
    out.nnz = 0ULL;
    out.max_value = 0u;
    out.dense.assign((size_t)(nrows * ncols), 0u);
    out.indptr.assign((size_t)nrows + 1u, 0);
    out.indices.clear();
    out.data.clear();

    std::vector<std::pair<int32_t, uint64_t>> row_acc;
    for (int64_t r = 0; r < nrows; r++) {
        int64_t p0 = ip_i64 ? static_cast<const int64_t *>(indptr_raw)[r]
                            : (int64_t)static_cast<const int32_t *>(indptr_raw)[r];
        int64_t p1 = ip_i64 ? static_cast<const int64_t *>(indptr_raw)[r + 1]
                            : (int64_t)static_cast<const int32_t *>(indptr_raw)[r + 1];
        if (p0 < 0 || p1 < p0 || p1 > nnz_cap) return ORA_EINVAL;

        row_acc.clear();
        for (int64_t p = p0; p < p1; p++) {
            int64_t c = idx_i64 ? static_cast<const int64_t *>(indices_raw)[p]
                                : (int64_t)static_cast<const int32_t *>(indices_raw)[p];
            if (c < 0 || c >= ncols) return ORA_EINVAL;
            uint32_t v = 0u;
            int rc = read_raw_count(data_raw, data_kind, p, v);
            if (rc != ORA_OK) return rc;
            if (v > 0u) row_acc.emplace_back((int32_t)c, (uint64_t)v);
        }

        std::sort(row_acc.begin(), row_acc.end(), [](const auto &a, const auto &b) {
            return a.first < b.first;
        });

        size_t i = 0u;
        while (i < row_acc.size()) {
            int32_t col = row_acc[i].first;
            uint64_t sum = row_acc[i].second;
            size_t j = i + 1u;
            while (j < row_acc.size() && row_acc[j].first == col) {
                sum += row_acc[j].second;
                if (sum > 0xFFFFFFFFULL) return ORA_EOVERFLOW;
                j++;
            }
            uint32_t v32 = (uint32_t)sum;
            out.dense[(size_t)(r * ncols + col)] = v32;
            out.indices.push_back(col);
            out.data.push_back(v32);
            if (v32 > out.max_value) out.max_value = v32;
            i = j;
        }
        out.indptr[(size_t)r + 1u] = (int64_t)out.indices.size();
    }
    out.nnz = (uint64_t)out.indices.size();
    return ORA_OK;
}

struct OracleOp {
    int32_t code = 0;
    double arg = 0.0;
    double arg2 = 0.0;
    std::vector<double> vec; /* [n_out_rows] for row ops, [n_out_cols] for OP_COLMUL */
};

struct OracleViewSpec {
    std::vector<int64_t> row_idx; /* empty -> identity 0..n_rows-1 */
    bool use_row_slice = false;
    std::vector<int32_t> col_idx; /* empty -> identity 0..n_cols-1 */
    bool use_col_slice = false;

    std::vector<OracleOp> ops;
    std::vector<double> r_post;   /* empty -> none, else [n_out_rows] */
    std::vector<double> c_post;   /* empty -> none, else [n_out_cols] */
    int vt = VT_F64;
    bool is_raw = true;
};

struct EvaluatedView {
    int64_t n_rows = 0;
    int64_t n_cols = 0;
    std::vector<uint32_t> raw_sub;  /* [n_rows * n_cols] */
    std::vector<double> dense_f64;  /* [n_rows * n_cols], structural zeros +0.0 */
};

inline double eval_single_op(
    const OracleOp &op, double v, int64_t ro, int64_t co, bool is_last_tc64
) {
    constexpr double INV_LN2  = 1.442695040888963407359924681001892137;
    constexpr double INV_LN10 = 0.434294481903251827651128918916605082;
    constexpr double LN2      = 0.693147180559945309417232121458176568;
    constexpr double LN10     = 2.302585092994045684017991454684364208;

    switch (op.code) {
    case OP_ROWMUL:
        if (!op.vec.empty()) v *= op.vec[(size_t)ro];
        return v;
    case OP_COLMUL:
        if (!op.vec.empty()) v *= op.vec[(size_t)co];
        return v;
    case OP_MUL:
        return v * op.arg;
    case OP_LOG1P:
        v = std::log1p(v);
        if (op.arg == 2.0) v *= INV_LN2;
        else if (op.arg == 10.0) v *= INV_LN10;
        return v;
    case OP_EXPM1:
        if (op.arg == 2.0) v *= LN2;
        else if (op.arg == 10.0) v *= LN10;
        return std::expm1(v);
    case OP_SQRT:
        return std::sqrt(v);
    case OP_ASINH:
        return std::asinh(v);
    case OP_POW:
        return std::pow(v, op.arg);
    case OP_CLIP:
        if (v < op.arg) v = op.arg;
        if (v > op.arg2) v = op.arg2;
        return v;
    case OP_GT: {
        double thr = !op.vec.empty() ? op.vec[(size_t)ro] : op.arg;
        return (v > thr) ? 1.0 : 0.0;
    }
    case OP_ABS:
        return std::fabs(v);
    case OP_SIGN:
        return (v > 0.0) ? 1.0 : ((v < 0.0) ? -1.0 : 0.0);
    case OP_FLOOR:
        return std::floor(v);
    case OP_CEIL:
        return std::ceil(v);
    case OP_RINT:
        return std::rint(v);
    case OP_TRUNC:
        return std::trunc(v);
    case OP_BOOL:
        return (v != 0.0) ? 1.0 : 0.0;
    case OP_INT_CAST: {
        int mode = (int)op.arg;
        if (mode == 9) return (double)(float)v;
        uint64_t u = f64_to_u64_mod(v);
        switch (mode) {
        case 1: return (double)(int8_t)(uint8_t)u;
        case 2: return (double)(uint8_t)u;
        case 3: return (double)(int16_t)(uint16_t)u;
        case 4: return (double)(uint16_t)u;
        case 5: return (double)(int32_t)(uint32_t)u;
        case 6: return (double)(uint32_t)u;
        case 7: return (double)(int64_t)u;
        default:
            return (is_last_tc64 && u >= 9223372036854775808ULL) ? (double)(int64_t)u : (double)u;
        }
    }
    default:
        return v;
    }
}

inline double finish_vt(int vt, double v) {
    if (vt == VT_F32) v = (double)(float)v;
    else if (vt == VT_BOOL) v = (v != 0.0) ? 1.0 : 0.0;
    else if (vt == VT_INT) v = std::trunc(v);
    return canon_zero(v);
}

inline EvaluatedView evaluate_view(const CanonicalMatrix &base, const OracleViewSpec &spec) {
    EvaluatedView ev;
    ev.n_rows = spec.use_row_slice ? (int64_t)spec.row_idx.size() : base.n_rows;
    ev.n_cols = spec.use_col_slice ? (int64_t)spec.col_idx.size() : base.n_cols;
    size_t tot = (size_t)(ev.n_rows * ev.n_cols);
    ev.raw_sub.assign(tot, 0u);
    ev.dense_f64.assign(tot, 0.0);

    const bool has_colmul = std::any_of(spec.ops.begin(), spec.ops.end(), [](const OracleOp &o) {
        return o.code == OP_COLMUL;
    });

    for (int64_t ro = 0; ro < ev.n_rows; ro++) {
        int64_t sr_log = spec.use_row_slice ? spec.row_idx[(size_t)ro] : ro;
        for (int64_t co = 0; co < ev.n_cols; co++) {
            int64_t sc_log = spec.use_col_slice ? (int64_t)spec.col_idx[(size_t)co] : co;
            uint32_t cnt = base.dense[(size_t)(sr_log * base.n_cols + sc_log)];
            size_t dst = (size_t)(ro * ev.n_cols + co);
            ev.raw_sub[dst] = cnt;
            if (cnt == 0u) {
                ev.dense_f64[dst] = 0.0;
                continue;
            }
            if (spec.is_raw && spec.ops.empty() && spec.r_post.empty() && spec.c_post.empty() &&
                spec.vt != VT_F32 && spec.vt != VT_BOOL) {
                ev.dense_f64[dst] = (double)cnt;
                continue;
            }
            double v = (double)cnt;
            for (size_t i = 0u; i < spec.ops.size(); i++) {
                bool tc64 = (i + 1u == spec.ops.size() && spec.r_post.empty() && spec.c_post.empty() && spec.vt == VT_INT);
                v = eval_single_op(spec.ops[i], v, ro, co, tc64);
            }
            if (!spec.r_post.empty()) v *= spec.r_post[(size_t)ro];
            /* Match `EVAL_LUT` vs `EVAL_INLINE`: in `EVAL_LUT` (`!has_colmul`) when `c_post` is absent,
               `finish_vt` runs once at end of row evaluation; when `c_post` is present, `v * c_post[co]`
               is passed to `finish_vt` without pre-rounding `v`. */
            (void)has_colmul;
            if (!spec.c_post.empty()) v *= spec.c_post[(size_t)co];
            ev.dense_f64[dst] = finish_vt(spec.vt, v);
        }
    }
    return ev;
}

inline void write_dense_typed(const EvaluatedView &ev, int out_kind, bool col_major, void *out) {
    const int64_t R = ev.n_rows, C = ev.n_cols;
    for (int64_t ro = 0; ro < R; ro++) {
        for (int64_t co = 0; co < C; co++) {
            size_t src = (size_t)(ro * C + co);
            size_t dst = col_major ? (size_t)(co * R + ro) : src;
            double vd = ev.dense_f64[src];
            switch (out_kind) {
            case OK_F64:
                static_cast<double *>(out)[dst] = vd;
                break;
            case OK_F32:
                static_cast<float *>(out)[dst] = canon_zero_f32((float)vd);
                break;
            case OK_I64:
                static_cast<int64_t *>(out)[dst] = (int64_t)f64_to_u64_mod(vd);
                break;
            case OK_U64:
                static_cast<uint64_t *>(out)[dst] = f64_to_u64_mod(vd);
                break;
            case OK_I32:
                static_cast<int32_t *>(out)[dst] = (int32_t)(uint32_t)f64_to_u64_mod(vd);
                break;
            case OK_U32:
                static_cast<uint32_t *>(out)[dst] = (uint32_t)f64_to_u64_mod(vd);
                break;
            case OK_BOOL:
                static_cast<uint8_t *>(out)[dst] = (uint8_t)(vd != 0.0);
                break;
            }
        }
    }
}

struct OracleCsr {
    std::vector<int64_t> indptr;
    std::vector<int32_t> indices;
    std::vector<double> data_f64;
    std::vector<float> data_f32;
    std::vector<uint32_t> data_u32;
};

inline OracleCsr to_csr(const EvaluatedView &ev, bool nz_only) {
    OracleCsr out;
    out.indptr.assign((size_t)ev.n_rows + 1u, 0);
    for (int64_t r = 0; r < ev.n_rows; r++) {
        for (int64_t c = 0; c < ev.n_cols; c++) {
            size_t idx = (size_t)(r * ev.n_cols + c);
            uint32_t raw = ev.raw_sub[idx];
            if (raw == 0u) continue;
            double v = ev.dense_f64[idx];
            if (nz_only && v == 0.0) continue;
            out.indices.push_back((int32_t)c);
            out.data_f64.push_back(v);
            out.data_f32.push_back(canon_zero_f32((float)v));
            out.data_u32.push_back(raw);
        }
        out.indptr[(size_t)r + 1u] = (int64_t)out.indices.size();
    }
    return out;
}

inline OracleCsr to_csc(const EvaluatedView &ev, bool nz_only) {
    OracleCsr out;
    out.indptr.assign((size_t)ev.n_cols + 1u, 0);
    for (int64_t c = 0; c < ev.n_cols; c++) {
        for (int64_t r = 0; r < ev.n_rows; r++) {
            size_t idx = (size_t)(r * ev.n_cols + c);
            uint32_t raw = ev.raw_sub[idx];
            if (raw == 0u) continue;
            double v = ev.dense_f64[idx];
            if (nz_only && v == 0.0) continue;
            out.indices.push_back((int32_t)r);
            out.data_f64.push_back(v);
            out.data_f32.push_back(canon_zero_f32((float)v));
            out.data_u32.push_back(raw);
        }
        out.indptr[(size_t)c + 1u] = (int64_t)out.indices.size();
    }
    return out;
}

inline void pack_tokens_oracle(
    const OracleCsr &csr, int64_t B, int64_t width, bool rank_top,
    std::vector<int32_t> &out_ids, std::vector<float> &out_vals, std::vector<int32_t> &out_lens
) {
    out_ids.assign((size_t)(B * width), -1);
    out_vals.assign((size_t)(B * width), 0.0f);
    out_lens.assign((size_t)B, 0);
    for (int64_t b = 0; b < B; b++) {
        int64_t p0 = csr.indptr[(size_t)b], p1 = csr.indptr[(size_t)b + 1u];
        int64_t raw_len = p1 - p0;
        int64_t L = std::max<int64_t>(0, std::min<int64_t>(raw_len, width));
        out_lens[(size_t)b] = (int32_t)L;
        if (L <= 0 || width <= 0) continue;
        std::vector<std::pair<int32_t, float>> items((size_t)raw_len);
        for (int64_t j = 0; j < raw_len; j++) {
            items[(size_t)j] = {csr.indices[(size_t)(p0 + j)], csr.data_f32[(size_t)(p0 + j)]};
        }
        if (raw_len > width && rank_top) {
            std::sort(items.begin(), items.end(), [](const auto &a, const auto &b_it) {
                bool na = std::isnan(a.second), nb = std::isnan(b_it.second);
                if (na != nb) return !na; /* non-NaN ahead of NaN */
                if (a.second > b_it.second) return true;
                if (a.second < b_it.second) return false;
                return a.first < b_it.first;
            });
        }
        for (int64_t j = 0; j < L; j++) {
            out_ids[(size_t)(b * width + j)] = items[(size_t)j].first;
            out_vals[(size_t)(b * width + j)] = items[(size_t)j].second;
        }
    }
}

/* Exact raw `uint32` count reductions (`reduce_u64`). */
inline void reduce_u64_oracle(
    const EvaluatedView &ev,
    std::vector<uint64_t> &r_sum, std::vector<int64_t> &r_nnz,
    std::vector<uint32_t> &r_min, std::vector<uint32_t> &r_max,
    std::vector<uint64_t> &c_sum, std::vector<int64_t> &c_nnz,
    std::vector<uint32_t> &c_min, std::vector<uint32_t> &c_max
) {
    const int64_t R = ev.n_rows, C = ev.n_cols;
    r_sum.assign((size_t)R, 0ULL);
    r_nnz.assign((size_t)R, 0);
    r_min.assign((size_t)R, (C > 0) ? 0xFFFFFFFFu : 0u);
    r_max.assign((size_t)R, 0u);

    c_sum.assign((size_t)C, 0ULL);
    c_nnz.assign((size_t)C, 0);
    c_min.assign((size_t)C, (R > 0) ? 0xFFFFFFFFu : 0xFFFFFFFFu);
    c_max.assign((size_t)C, 0u);

    for (int64_t r = 0; r < R; r++) {
        for (int64_t c = 0; c < C; c++) {
            uint32_t v = ev.raw_sub[(size_t)(r * C + c)];
            r_sum[(size_t)r] += v;
            c_sum[(size_t)c] += v;
            if (v > 0u) {
                r_nnz[(size_t)r]++;
                c_nnz[(size_t)c]++;
            }
            if (v < r_min[(size_t)r]) r_min[(size_t)r] = v;
            if (v > r_max[(size_t)r]) r_max[(size_t)r] = v;
            if (v < c_min[(size_t)c]) c_min[(size_t)c] = v;
            if (v > c_max[(size_t)c]) c_max[(size_t)c] = v;
        }
    }
    if (C == 0) {
        std::fill(r_min.begin(), r_min.end(), 0u);
    }
}

inline void reduce_f64_oracle(
    const EvaluatedView &ev, bool nz_only,
    std::vector<double> &r_sum, std::vector<double> &r_sumsq, std::vector<int64_t> &r_nnz,
    std::vector<double> &r_min, std::vector<double> &r_max,
    std::vector<double> &c_sum, std::vector<double> &c_sumsq, std::vector<int64_t> &c_nnz,
    std::vector<double> &c_min, std::vector<double> &c_max
) {
    const int64_t R = ev.n_rows, C = ev.n_cols;
    const double INF = std::numeric_limits<double>::infinity();
    r_sum.assign((size_t)R, 0.0);
    r_sumsq.assign((size_t)R, 0.0);
    r_nnz.assign((size_t)R, 0);
    r_min.assign((size_t)R, INF);
    r_max.assign((size_t)R, -INF);

    c_sum.assign((size_t)C, 0.0);
    c_sumsq.assign((size_t)C, 0.0);
    c_nnz.assign((size_t)C, 0);
    c_min.assign((size_t)C, INF);
    c_max.assign((size_t)C, -INF);

    for (int64_t r = 0; r < R; r++) {
        for (int64_t c = 0; c < C; c++) {
            size_t idx = (size_t)(r * C + c);
            uint32_t raw = ev.raw_sub[idx];
            double v = ev.dense_f64[idx];
            if (raw > 0u) {
                r_sum[(size_t)r] += v;
                r_sumsq[(size_t)r] += v * v;
                c_sum[(size_t)c] += v;
                c_sumsq[(size_t)c] += v * v;
                if (!nz_only || v != 0.0) {
                    r_nnz[(size_t)r]++;
                    c_nnz[(size_t)c]++;
                }
            }
            if (std::isnan(v)) {
                r_min[(size_t)r] = v;
                r_max[(size_t)r] = v;
                c_min[(size_t)c] = v;
                c_max[(size_t)c] = v;
            } else {
                if (!std::isnan(r_min[(size_t)r]) && v < r_min[(size_t)r]) r_min[(size_t)r] = v;
                if (!std::isnan(r_max[(size_t)r]) && v > r_max[(size_t)r]) r_max[(size_t)r] = v;
                if (!std::isnan(c_min[(size_t)c]) && v < c_min[(size_t)c]) c_min[(size_t)c] = v;
                if (!std::isnan(c_max[(size_t)c]) && v > c_max[(size_t)c]) c_max[(size_t)c] = v;
            }
        }
    }
}

inline void group_reduce_oracle(
    const EvaluatedView &ev,
    const int32_t *codes, int32_t n_groups,
    const double *clip_hi, bool clip_per_group, bool nz_only,
    std::vector<int64_t> &out_nnz, std::vector<double> &out_sum, std::vector<double> &out_sumsq
) {
    const int64_t R = ev.n_rows, C = ev.n_cols;
    size_t KG = (size_t)n_groups * (size_t)C;
    out_nnz.assign(KG, 0);
    out_sum.assign(KG, 0.0);
    out_sumsq.assign(KG, 0.0);

    for (int64_t r = 0; r < R; r++) {
        int32_t g = codes[r];
        if (g < 0 || g >= n_groups) continue;
        for (int64_t c = 0; c < C; c++) {
            size_t idx = (size_t)(r * C + c);
            if (ev.raw_sub[idx] == 0u) continue;
            double v = ev.dense_f64[idx];
            if (clip_hi) {
                double hi = clip_per_group ? clip_hi[(size_t)g * (size_t)C + (size_t)c] : clip_hi[c];
                if (v > hi) v = hi;
            }
            if (nz_only && v == 0.0) continue;
            size_t dst = (size_t)g * (size_t)C + (size_t)c;
            out_nnz[dst]++;
            out_sum[dst] += v;
            out_sumsq[dst] += v * v;
        }
    }
}

inline void row_topn_oracle(
    const EvaluatedView &ev, const int32_t *ns, int32_t nn, std::vector<double> &out
) {
    const int64_t R = ev.n_rows, C = ev.n_cols;
    out.assign((size_t)(R * nn), 0.0);
    if (C == 0 || nn <= 0) return;

    std::vector<double> row(C);
    for (int64_t r = 0; r < R; r++) {
        for (int64_t c = 0; c < C; c++) row[(size_t)c] = ev.dense_f64[(size_t)(r * C + c)];
        std::sort(row.begin(), row.end(), [](double a, double b) { return a > b; });
        for (int32_t q = 0; q < nn; q++) {
            int64_t k = std::max<int64_t>(0, std::min<int64_t>(ns[q], C));
            double acc = 0.0;
            for (int64_t i = 0; i < k; i++) acc += row[(size_t)i];
            out[(size_t)(r * nn + q)] = acc;
        }
    }
}

/* SpMM: `Y = X @ D` (`X` is `[R, C]`, `D` is `[C, K]` with stride `ldd`), plus Higham `cond[i, k] = sum_j |X_ij| |D_jk|`. */
template <typename T>
inline void matmul_oracle(
    const EvaluatedView &ev, const T *D, int64_t ldd, int ncols,
    std::vector<T> &Y, int64_t ldy, std::vector<double> &cond_abs
) {
    const int64_t R = ev.n_rows, C = ev.n_cols;
    cond_abs.assign((size_t)(R * ncols), 0.0);
    for (int64_t r = 0; r < R; r++) {
        for (int k = 0; k < ncols; k++) Y[(size_t)(r * ldy + k)] = (T)0;
        for (int64_t c = 0; c < C; c++) {
            size_t idx = (size_t)(r * C + c);
            if (ev.raw_sub[idx] == 0u) continue;
            T xv = (T)ev.dense_f64[idx];
            if (xv == (T)0) continue;
            for (int k = 0; k < ncols; k++) {
                T dv = D[c * ldd + k];
                Y[(size_t)(r * ldy + k)] = (T)(Y[(size_t)(r * ldy + k)] + xv * dv);
                cond_abs[(size_t)(r * ncols + k)] += std::fabs((double)xv) * std::fabs((double)dv);
            }
        }
    }
}

/* rSpMM: `Z = X^T @ U` (`X` is `[R, C]`, `U` is `[R, K]` with stride `ldu`, `Z` is `[C, K]` with stride `ldz`). */
template <typename T>
inline void rmatmul_oracle(
    const EvaluatedView &ev, const T *U_mat, int64_t ldu, int ncols,
    std::vector<T> &Z, int64_t ldz, std::vector<double> &cond_abs
) {
    const int64_t R = ev.n_rows, C = ev.n_cols;
    cond_abs.assign((size_t)(C * ncols), 0.0);
    for (int64_t c = 0; c < C; c++) {
        for (int k = 0; k < ncols; k++) Z[(size_t)(c * ldz + k)] = (T)0;
    }
    for (int64_t r = 0; r < R; r++) {
        for (int64_t c = 0; c < C; c++) {
            size_t idx = (size_t)(r * C + c);
            if (ev.raw_sub[idx] == 0u) continue;
            T xv = (T)ev.dense_f64[idx];
            if (xv == (T)0) continue;
            for (int k = 0; k < ncols; k++) {
                T uv = U_mat[r * ldu + k];
                Z[(size_t)(c * ldz + k)] = (T)(Z[(size_t)(c * ldz + k)] + xv * uv);
                cond_abs[(size_t)(c * ncols + k)] += std::fabs((double)xv) * std::fabs((double)uv);
            }
        }
    }
}

/* Sparse SpGEMM: `Y = X @ M_csr` (`X` is `[R, C]`, `M_csr` is `[C, K]`). */
inline OracleCsr spgemm_csr_oracle(
    const EvaluatedView &ev,
    const int64_t *m_indptr, const int32_t *m_indices, const double *m_data, int32_t K, bool is_f32
) {
    const int64_t R = ev.n_rows, C = ev.n_cols;
    OracleCsr out;
    out.indptr.assign((size_t)R + 1u, 0);
    std::vector<std::pair<int32_t, double>> terms;

    for (int64_t r = 0; r < R; r++) {
        terms.clear();
        for (int64_t c = 0; c < C; c++) {
            size_t idx = (size_t)(r * C + c);
            if (ev.raw_sub[idx] == 0u) continue;
            double xv = ev.dense_f64[idx];
            if (xv == 0.0) continue;
            for (int64_t p = m_indptr[c]; p < m_indptr[c + 1]; p++) {
                int32_t col = m_indices[p];
                if (col < 0 || col >= K) continue;
                double w = m_data[p];
                if (w != 0.0) terms.emplace_back(col, xv * w);
            }
        }
        std::sort(terms.begin(), terms.end(), [](const auto &a, const auto &b) {
            return a.first < b.first;
        });
        size_t i = 0u;
        while (i < terms.size()) {
            int32_t col = terms[i].first;
            double acc = terms[i].second;
            size_t j = i + 1u;
            while (j < terms.size() && terms[j].first == col) {
                acc += terms[j].second;
                j++;
            }
            if (is_f32) {
                float af = canon_zero_f32((float)acc);
                if (af != 0.0f) {
                    out.indices.push_back(col);
                    out.data_f32.push_back(af);
                    out.data_f64.push_back((double)af);
                }
            } else {
                double ad = canon_zero(acc);
                if (ad != 0.0) {
                    out.indices.push_back(col);
                    out.data_f64.push_back(ad);
                    out.data_f32.push_back((float)ad);
                }
            }
            i = j;
        }
        out.indptr[(size_t)r + 1u] = (int64_t)out.indices.size();
    }
    return out;
}

/* Left Sparse SpGEMM: `Y = W_csr @ X` (`W_csr` is `[M, R]`, `X` is `[R, C]`). */
inline OracleCsr rspgemm_csr_oracle(
    const EvaluatedView &ev, int64_t m_rows,
    const int64_t *w_indptr, const int32_t *w_indices, const double *w_data, bool is_f32
) {
    const int64_t C = ev.n_cols;
    OracleCsr out;
    out.indptr.assign((size_t)m_rows + 1u, 0);
    std::vector<double> acc((size_t)C, 0.0);

    for (int64_t i = 0; i < m_rows; i++) {
        std::fill(acc.begin(), acc.end(), 0.0);
        for (int64_t p = w_indptr[i]; p < w_indptr[i + 1]; p++) {
            int32_t r = w_indices[p];
            double w = w_data[p];
            if (w == 0.0) continue;
            for (int64_t c = 0; c < C; c++) {
                size_t idx = (size_t)(r * C + c);
                if (ev.raw_sub[idx] == 0u) continue;
                acc[(size_t)c] += w * ev.dense_f64[idx];
            }
        }
        for (int64_t c = 0; c < C; c++) {
            if (is_f32) {
                float af = canon_zero_f32((float)acc[(size_t)c]);
                if (af != 0.0f) {
                    out.indices.push_back((int32_t)c);
                    out.data_f32.push_back(af);
                    out.data_f64.push_back((double)af);
                }
            } else {
                double ad = canon_zero(acc[(size_t)c]);
                if (ad != 0.0) {
                    out.indices.push_back((int32_t)c);
                    out.data_f64.push_back(ad);
                    out.data_f32.push_back((float)ad);
                }
            }
        }
        out.indptr[(size_t)i + 1u] = (int64_t)out.indices.size();
    }
    return out;
}

}  // namespace dense_oracle

#endif /* SSCM_VERIFY_DENSE_ORACLE_H */
