/* tv_gpu_lane_units.cpp: Alive2 Equivalence Wrappers for Single-Lane GPU Device Helpers
 * in src/sscm/cuda/kernels.cu vs Scalar C11 (bitio.h, decode.h, svec.h, val_eval.h)
 * per VERIFICATION_PLAN.md §4.3.
 *
 * Compiled twice with `-DSSCM_FORCE_SCALAR -ffp-contract=off -fno-math-errno`:
 *   - Source (`-DSSCM_TV_GPU_SRC=1`): executes unmodified Scalar C11 functions.
 *   - Target (`-DSSCM_TV_GPU_TGT=1`): executes unmodified GPU device helpers from kernels.cu.
 *
 * Verified units:
 *   1. tv_gpu_rd64 / tv_gpu_rd               (rd64 / rd vs sscm_get_bits)
 *   2. tv_gpu_select32_spec / _pdep_lo8      (select32 vs rank/select spec & ctz64(pdep64))
 *   3. tv_gpu_sef_l / tv_gpu_sef_bits        (sef_l / sef_bits vs sscm_sef_l / sscm_sef_bits)
 *   4. tv_gpu_sef64_get_{maxhq0,1chunk,cp_*} (sef64_get_y_pre + idx vs sscm_sef64_get)
 *   5. tv_gpu_f64_to_u64_mod                 (gpu_f64_to_u64_mod vs sscm_f64_to_u64_mod)
 *   6. tv_gpu_svec_get_mode{0,1_*,2,3}       (gpu_svec_get vs sscm_svec_init + sscm_svec_get_raw)
 *   7. tv_gpu_eval_{raw,inline_*,lut_*,log1p,expm1,asinh,pow} (gpu_eval_entry vs sscm_eval_entry)
 */

#define SSCM_VERIFY_SEQ 1
#ifndef SSCM_FORCE_SCALAR
#define SSCM_FORCE_SCALAR 1
#endif

#include "src/sscm/_core/port.h"
#undef SSCM_NOINLINE
#define SSCM_NOINLINE static inline __attribute__((always_inline))
#include "src/sscm/_core/decode.h"
#include "src/sscm/_core/val_eval.h"

/* Single-lane pure C++17 device-macro shim matching tests/emu.h without OS thread/barrier dependencies. */
#define SSCM_CUDA_EMU 1
typedef int8_t             i8;
typedef uint8_t            u8;
typedef uint16_t           u16;
typedef int32_t            i32;
typedef uint32_t           u32;
typedef long long          i64;
typedef unsigned long long u64;

#define SSCM_DEV static inline
#define SSCM_KERNEL static inline void
#define __shared__ static
#define __restrict__ __restrict

struct dim3 {
    unsigned x, y, z;
};
static dim3 threadIdx = {0u, 0u, 0u};
static dim3 blockIdx  = {0u, 0u, 0u};
static dim3 blockDim  = {1u, 1u, 1u};
static dim3 gridDim   = {1u, 1u, 1u};

template <class T> static inline T __shfl_sync(unsigned, T v, int) { return v; }
template <class T> static inline T __shfl_up_sync(unsigned, T v, unsigned) { return v; }
template <class T> static inline T __shfl_down_sync(unsigned, T v, unsigned) { return v; }
template <class T> static inline T __shfl_xor_sync(unsigned, T v, int) { return v; }
template <class T> static inline T __shfl(T v, int, int = 32) { return v; }
template <class T> static inline T __shfl_up(T v, unsigned, int = 32) { return v; }
template <class T> static inline T __shfl_down(T v, unsigned, int = 32) { return v; }
template <class T> static inline T __shfl_xor(T v, int, int = 32) { return v; }
static inline unsigned __ballot_sync(unsigned, int pred) { return pred ? 1u : 0u; }
static inline u64 __ballot(int pred) { return pred ? 1ull : 0ull; }
static inline void __syncwarp(unsigned = 0xffffffffu) {}
static inline void __syncthreads() {}
static inline void __threadfence_block() {}

static inline int __popc(u32 x) { return __builtin_popcount(x); }
static inline int __popcll(u64 x) { return __builtin_popcountll(x); }
static inline int __ffs(int x) { return x ? (__builtin_ctz((u32)x) + 1) : 0; }
static inline int __ffsll(long long x) { return x ? (__builtin_ctzll((u64)x) + 1) : 0; }
static inline int __clz(int x) { return x ? __builtin_clz((u32)x) : 32; }
static inline u32 __float_as_uint(float f) { u32 u; memcpy(&u, &f, 4); return u; }
static inline float __uint_as_float(u32 u) { float f; memcpy(&f, &u, 4); return f; }

template <class T> static inline T atomicAdd(T *p, T v) { T old = *p; *p = old + v; return old; }
template <class T> static inline T atomicExch(T *p, T v) { T old = *p; *p = v; return old; }
static inline int atomicMax(int *p, int v) { int old = *p; if (v > old) *p = v; return old; }

/* Bind elementary math symbols used in kernels.cu to vmath_scalar_*_f64 via macros
 * (avoiding Clang builtin `pow` -> `@llvm.pow.f64` lowering) so gpu_eval_entry
 * has zero uninterpreted external libm or transcendental intrinsic calls in LLVM IR. */
#define log1p vmath_scalar_log1p_f64
#define expm1 vmath_scalar_expm1_f64
#define asinh vmath_scalar_asinh_f64
#define pow   vmath_scalar_pow_f64

#include "src/sscm/cuda/kernels.cu"

#undef log1p
#undef expm1
#undef asinh
#undef pow

#if defined(__clang__)
#define TV_NOINLINE __attribute__((noinline))
#else
#define TV_NOINLINE
#endif

static inline int scalar_select32_ref(uint32_t w, int t) {
    int pos = 0;
    uint32_t b = w & 0xFFu;
    int c0 = popcount32(b);
    if (t >= c0) {
        t -= c0;
        pos += 8;
        uint32_t b1 = (w >> 8) & 0xFFu;
        int c1 = popcount32(b1);
        if (t >= c1) {
            t -= c1;
            pos += 8;
            uint32_t b2 = (w >> 16) & 0xFFu;
            int c2 = popcount32(b2);
            if (t >= c2) {
                t -= c2;
                pos += 8;
                b = (w >> 24) & 0xFFu;
            } else {
                b = b2;
            }
        } else {
            b = b1;
        }
    }
    if (b & 1u) { if (t == 0) return pos + 0; t--; }
    if (b & 2u) { if (t == 0) return pos + 1; t--; }
    if (b & 4u) { if (t == 0) return pos + 2; t--; }
    if (b & 8u) { if (t == 0) return pos + 3; t--; }
    if (b & 16u) { if (t == 0) return pos + 4; t--; }
    if (b & 32u) { if (t == 0) return pos + 5; t--; }
    if (b & 64u) { if (t == 0) return pos + 6; t--; }
    return pos + 7;
}

extern "C" {

/* 1a. 64-bit unaligned word-stream bit read vs byte-stream sscm_get_bits(..., 64). */
TV_NOINLINE uint64_t tv_gpu_rd64(uint64_t w0, uint64_t w1, uint64_t w2, uint64_t w3, uint64_t pos) {
    if (pos > 128ULL) {
        return 0ULL;
    }
    u64 W[4] = {(u64)w0, (u64)w1, (u64)w2, (u64)w3};
#ifdef SSCM_TV_GPU_TGT
    return (uint64_t)rd64(W, 4ULL, (u64)pos);
#else
    return sscm_get_bits(reinterpret_cast<const uint8_t *>(W), (size_t)pos, 64u);
#endif
}

/* 1b. Variable-width n-bit (0 <= n <= 64) unaligned read. */
TV_NOINLINE uint64_t tv_gpu_rd(uint64_t w0, uint64_t w1, uint64_t w2, uint64_t w3, uint64_t pos, unsigned n) {
    if (pos > 128ULL || n > 64u) {
        return 0ULL;
    }
    u64 W[4] = {(u64)w0, (u64)w1, (u64)w2, (u64)w3};
#ifdef SSCM_TV_GPU_TGT
    return (uint64_t)rd(W, 4ULL, (u64)pos, n);
#else
    return sscm_get_bits(reinterpret_cast<const uint8_t *>(W), (size_t)pos, n);
#endif
}

/* 2a. 32-bit rank/select primitive select32(w, t) across all 2^32 words & t in [0, 31]. */
TV_NOINLINE int tv_gpu_select32_spec(uint32_t w, int t) {
    int pop = popcount32(w);
    if (t < 0 || t >= pop) {
        return -1;
    }
#ifdef SSCM_TV_GPU_TGT
    return select32((u32)w, t);
#else
    return scalar_select32_ref(w, t);
#endif
}

/* 2b. Direct select32(w, t) == ctz64(pdep64(1ULL << t, w)) equivalence (t in [0, 7] over all 2^32 words). */
TV_NOINLINE int tv_gpu_select32_pdep_lo8(uint32_t w, int t) {
    int pop = popcount32(w);
    if (t < 0 || t >= 8 || t >= pop) {
        return -1;
    }
#ifdef SSCM_TV_GPU_TGT
    return select32((u32)w, t);
#else
    return (int)ctz64(pdep64(1ULL << (unsigned)t, (uint64_t)w));
#endif
}

/* 3a. Strict Elias-Fano optimal low-bit parameter sef_l(k, U) across full uint32 domain. */
TV_NOINLINE int tv_gpu_sef_l(uint32_t k, uint32_t U) {
#ifdef SSCM_TV_GPU_TGT
    return sef_l((u32)k, (u32)U);
#else
    return sscm_sef_l(k, U);
#endif
}

/* 3b. Strict Elias-Fano exact bit-length formula sef_bits(k, U) across full uint32 domain. */
TV_NOINLINE uint64_t tv_gpu_sef_bits(uint32_t k, uint32_t U) {
#ifdef SSCM_TV_GPU_TGT
    return (uint64_t)sef_bits((u32)k, (u32)U);
#else
    return sscm_sef_bits(k, U);
#endif
}

/* 4. Checkpointed O(1) SEF-64 point access sef64_get_y_pre + idx vs sscm_sef64_get across all regimes. */
static inline uint32_t tv_gpu_sef64_helper(
    uint64_t w0, uint64_t w1, uint64_t w2, uint64_t w3,
    uint32_t k, uint32_t U, int l, uint32_t idx
) {
    u64 W[8] = {(u64)w0, (u64)w1, (u64)w2, (u64)w3, 0ull, 0ull, 0ull, 0ull};
    const uint32_t Z = U - k;
    const uint32_t max_hq = Z >> l;
    const uint32_t ncp = (k - 1u) >> 6;
    const unsigned pcw = (k > 64u && max_hq > 0u) ? (unsigned)sscm_bw32(max_hq) : 0u;
#ifdef SSCM_TV_GPU_TGT
    const u64 cp_pos = (u64)k * (u64)l;
    const u64 hi_pos = cp_pos + (u64)ncp * (u64)pcw;
    const u64 hlen = (u64)k + (u64)max_hq;
    return (uint32_t)sef64_get_y_pre(
        W, 8ULL,
        0ULL, cp_pos, hi_pos, hlen,
        (u32)Z, l, (u32)max_hq, (u32)pcw, (u32)idx
    ) + idx;
#else
    return sscm_sef64_get(
        reinterpret_cast<const uint8_t *>(W), 0u,
        k, Z, l, max_hq, ncp, pcw, idx
    );
#endif
}

/* 4a. max_hq == 0 pure low-bits branch (k = 8, U = 15 -> Z = 7, l = 3, max_hq = 0). */
TV_NOINLINE uint32_t tv_gpu_sef64_get_maxhq0(uint64_t w0, uint32_t idx) {
    if (idx >= 8u) return 0u;
    return tv_gpu_sef64_helper(w0, 0ULL, 0ULL, 0ULL, 8u, 15u, 3, idx);
}

/* 4b. Single-chunk low + unary high scan (k = 6, U = 26 -> Z = 20, l = 2, max_hq = 5). */
TV_NOINLINE uint32_t tv_gpu_sef64_get_1chunk(uint64_t w0, uint64_t w1, uint32_t idx) {
    if (idx >= 6u) return 0u;
    return tv_gpu_sef64_helper(w0, w1, 0ULL, 0ULL, 6u, 26u, 2, idx);
}

/* 4c. Multi-chunk exact 64-item checkpoint boundary a == a_base (k = 66, U = 98 -> Z = 32, l = 0, max_hq = 32, idx = 64). */
TV_NOINLINE uint32_t tv_gpu_sef64_get_cp_exact(uint64_t w0, uint64_t w1, uint64_t w2) {
    return tv_gpu_sef64_helper(w0, w1, w2, 0ULL, 66u, 98u, 0, 64u);
}

/* 4d. Multi-chunk post-checkpoint unary scan (k = 66, U = 72 -> Z = 6, l = 1, max_hq = 3, pcw = 2, idx = 65, need = 1). */
TV_NOINLINE uint32_t tv_gpu_sef64_get_cp_scan(uint64_t w0, uint64_t w1, uint64_t w2) {
    return tv_gpu_sef64_helper(w0, w1, w2, 0ULL, 66u, 72u, 1, 65u);
}

/* 5. Modular IEEE-754 double -> uint64 conversion across all binary64 bit patterns. */
TV_NOINLINE uint64_t tv_gpu_f64_to_u64_mod(double v) {
#ifdef SSCM_TV_GPU_TGT
    return (uint64_t)gpu_f64_to_u64_mod(v);
#else
    return sscm_f64_to_u64_mod(v);
#endif
}

/* 6. SSCMSV01 multi-level Direct-Addressable Code lookup (CONST, FIXED b=3/8/16, DAC2, DAC3). */
static inline uint32_t tv_gpu_svec_helper(
    uint8_t mode, uint8_t b0, uint8_t b1, uint8_t b2, uint32_t n_dict,
    uint64_t l0_w0, uint64_t l0_w1, uint64_t rk0_w, uint64_t l1_w0, uint64_t rk1_w, uint64_t l2_w0,
    int64_t ro
) {
    const uint64_t n_rows = 80ULL;
    if (ro < 0 || (uint64_t)ro >= n_rows) return 0u;
    const uint64_t n1 = (mode >= 2u) ? 16ULL : 0ULL;
    const uint64_t n2 = (mode == 3u) ? 8ULL : 0ULL;
    sscm_svec_layout lay;
    if (sscm_svec_compute_layout(n_rows, n_dict, mode, b0, b1, b2, n1, n2, &lay) != SSCM_OK) {
        return 0u;
    }
    if (lay.total_bytes > 216u) {
        return 0u;
    }
    uint8_t blob[216];
    memset(blob, 0, sizeof(blob));
    memcpy(blob, "SSCMSV01", 8u);
    store_u64_le(blob + 8u, n_rows);
    store_u32_le(blob + 16u, n_dict);
    blob[20] = mode;
    blob[21] = (mode == 0u) ? 0u : b0;
    blob[22] = (mode >= 2u) ? b1 : 0u;
    blob[23] = (mode == 3u) ? b2 : 0u;
    store_u64_le(blob + 24u, n1);
    store_u64_le(blob + 32u, n2);
    store_u64_le(blob + 40u, lay.l0_off);
    store_u64_le(blob + 48u, lay.rk0_off);
    store_u64_le(blob + 56u, lay.l1_off);
    if (lay.bw0 >= 1ULL) store_u64_le(blob + lay.l0_off, l0_w0);
    if (lay.bw0 >= 2ULL) store_u64_le(blob + lay.l0_off + 8u, l0_w1);
    if (lay.rkw0 >= 1ULL) store_u64_le(blob + lay.rk0_off, rk0_w);
    if (lay.bw1 >= 1ULL) store_u64_le(blob + lay.l1_off, l1_w0);
    if (lay.rkw1 >= 1ULL) store_u64_le(blob + lay.rk1_off, rk1_w);
    if (lay.bw2 >= 1ULL) store_u64_le(blob + lay.l2_off, l2_w0);

    sscm_svec sv;
    if (sscm_svec_init(&sv, blob, (size_t)lay.total_bytes, 0) != SSCM_OK) {
        return 0u;
    }
#ifdef SSCM_TV_GPU_TGT
    return (uint32_t)gpu_svec_get(reinterpret_cast<const u8 *>(blob), (i64)ro);
#else
    return sscm_svec_get_raw(&sv, ro);
#endif
}

TV_NOINLINE uint32_t tv_gpu_svec_get_mode0(int64_t ro) {
    return tv_gpu_svec_helper(0u, 0u, 0u, 0u, 1u, 0ULL, 0ULL, 0ULL, 0ULL, 0ULL, 0ULL, ro);
}

TV_NOINLINE uint32_t tv_gpu_svec_get_mode1_b3(uint64_t l0_w0, uint64_t l0_w1, int64_t ro) {
    return tv_gpu_svec_helper(1u, 3u, 0u, 0u, 6u, l0_w0, l0_w1, 0ULL, 0ULL, 0ULL, 0ULL, ro);
}

TV_NOINLINE uint32_t tv_gpu_svec_get_mode1_b8(uint64_t l0_w0, uint64_t l0_w1, int64_t ro) {
    if (ro >= 16) return 0u;
    return tv_gpu_svec_helper(1u, 8u, 0u, 0u, 12u, l0_w0, l0_w1, 0ULL, 0ULL, 0ULL, 0ULL, ro);
}

TV_NOINLINE uint32_t tv_gpu_svec_get_mode1_b16(uint64_t l0_w0, uint64_t l0_w1, int64_t ro) {
    if (ro >= 8) return 0u;
    return tv_gpu_svec_helper(1u, 16u, 0u, 0u, 12u, l0_w0, l0_w1, 0ULL, 0ULL, 0ULL, 0ULL, ro);
}

TV_NOINLINE uint32_t tv_gpu_svec_get_mode2_dac2(
    uint64_t l0_w0, uint64_t l0_w1, uint64_t rk0_w, uint64_t l1_w0, int64_t ro
) {
    return tv_gpu_svec_helper(2u, 2u, 4u, 0u, 12u, l0_w0, l0_w1, rk0_w, l1_w0, 0ULL, 0ULL, ro);
}

TV_NOINLINE uint32_t tv_gpu_svec_get_mode3_dac3_w0(
    uint64_t l0_w0, uint64_t rk0_w, uint64_t l1_w0, uint64_t rk1_w, uint64_t l2_w0, int64_t ro
) {
    if (ro < 0 || ro >= 16) return 0u;
    return tv_gpu_svec_helper(3u, 1u, 2u, 4u, 12u, l0_w0, 0ULL, rk0_w, l1_w0, rk1_w, l2_w0, ro);
}

TV_NOINLINE uint32_t tv_gpu_svec_get_mode3_dac3_w1(
    uint64_t l0_w1, uint64_t rk0_w, uint64_t l1_w0, uint64_t rk1_w, uint64_t l2_w0, int64_t ro
) {
    if (ro < 64 || ro >= 80) return 0u;
    return tv_gpu_svec_helper(3u, 1u, 2u, 4u, 12u, 0ULL, l0_w1, rk0_w, l1_w0, rk1_w, l2_w0, ro);
}

} /* extern "C" */

/* 7. Compile-time specialized single-op CPU `sscm_view` vs GPU `SSCMGpuPipe` evaluator template.
 *    Making pointer-presence flags template parameters allows Clang/LLVM `instcombine` + `sroa` to
 *    fold `reinterpret_cast<const double *>(reinterpret_cast<u64>(arr))` -> `arr` -> pure SSA registers
 *    (0 `ptrtoint`/`inttoptr` physical-address round-trips and 0 `584`-byte `sscm_row_lut` stack allocas),
 *    while exercising unmodified `gpu_eval_entry` and `sscm_eval_entry` across all 18 opcodes, RAW/LUT/INLINE,
 *    `r_post`, `c_post` (`has_dup` and `!has_dup`), and all 4 `vt` modes (`F64, F32, INT, BOOL`). */
template <int EVAL_MODE, int OPCODE, bool USE_OP_VEC, bool USE_R_POST, bool USE_C_POST, bool HAS_DUP, uint32_t FIXED_LUT_SLOT>
static inline double tv_eval_entry_tpl(
    int32_t vt,
    double op_arg,
    double op_arg2,
    double op_vec_val,
    double r_post_val,
    double c_post_co,
    double c_post_sid,
    uint32_t x
) {
    int32_t op_code = OPCODE;
    const double op_vec_arr[2] = {op_vec_val, op_vec_val};
    const double r_post_arr[1] = {r_post_val};
    const double c_post_co_arr[1] = {c_post_co};
    const double c_post_sid_arr[1] = {c_post_sid};
    const double *op_vecs_cpu[1] = {USE_OP_VEC ? op_vec_arr : nullptr};

    sscm_view V;
    memset(&V, 0, sizeof(V));
    V.n_out_rows = 1;
    V.n_out_cols = 1;
    V.has_dup_cols = (uint8_t)(HAS_DUP ? 1u : 0u);
    V.eval_mode = (uint8_t)EVAL_MODE;
    V.vt = (uint8_t)vt;
    V.nops = (EVAL_MODE == SSCM_EVAL_RAW) ? 0 : 1;
    V.op_codes = &op_code;
    V.op_args = &op_arg;
    V.op_args2 = &op_arg2;
    V.op_vecs = op_vecs_cpu;
    V.r_post = USE_R_POST ? r_post_arr : nullptr;
    V.c_post = USE_C_POST ? c_post_co_arr : nullptr;
    V.c_post_st = (USE_C_POST && !HAS_DUP) ? c_post_sid_arr : nullptr;

#ifdef SSCM_TV_GPU_TGT
    SSCMGpuPipe P;
    memset(&P, 0, sizeof(P));
    P.eval_mode = EVAL_MODE;
    P.vt = vt;
    P.nops = (EVAL_MODE == SSCM_EVAL_RAW) ? 0 : 1;
    P.op_codes[0] = op_code;
    P.op_args[0] = op_arg;
    P.op_args2[0] = op_arg2;
    P.op_vecs[0] = USE_OP_VEC ? reinterpret_cast<u64>(op_vec_arr) : 0ull;
    P.r_post = USE_R_POST ? reinterpret_cast<u64>(r_post_arr) : 0ull;
    if (USE_C_POST) {
        P.c_post_st = reinterpret_cast<u64>(HAS_DUP ? c_post_co_arr : c_post_sid_arr);
    }
    double sh_lut[64];
    memset(sh_lut, 0, sizeof(sh_lut));
    if (EVAL_MODE == SSCM_EVAL_LUT) {
        sh_lut[1] = gpu_eval_row_scalar(&P, 0, 1u);
        if (FIXED_LUT_SLOT < 64u && FIXED_LUT_SLOT >= 2u) {
            sh_lut[FIXED_LUT_SLOT] = gpu_eval_row_scalar(&P, 0, (u32)FIXED_LUT_SLOT);
        }
    }
    return gpu_eval_entry(&P, sh_lut, 0, 0, 0, HAS_DUP, (u32)x);
#else
    sscm_row_lut L;
    memset(&L, 0, sizeof(L));
    if (EVAL_MODE == SSCM_EVAL_LUT) {
        sscm_lut_setup_params(&L, &V, 0);
        L.lut[0] = 0.0;
        L.w1 = sscm_lut_compute_miss_general(&L, &V, 1u);
        L.w1_f32 = (float)L.w1;
        L.lut[1] = L.w1;
        L.valid_mask = 3ULL;
        if (FIXED_LUT_SLOT < 64u && FIXED_LUT_SLOT >= 2u) {
            L.lut[FIXED_LUT_SLOT] = sscm_lut_compute_miss_general(&L, &V, FIXED_LUT_SLOT);
            L.valid_mask |= (1ULL << FIXED_LUT_SLOT);
        }
    }
    return sscm_eval_entry(&V, &L, 0, 0, 0, x);
#endif
}

extern "C" {

/* 7a. SSCM_EVAL_RAW across all 2^32 counts + all 4 vt modes (F64, F32, INT, BOOL) on SSCM_OP_MUL. */
TV_NOINLINE double tv_gpu_eval_raw(uint32_t x) {
    return tv_eval_entry_tpl<SSCM_EVAL_RAW, 0, false, false, false, false, 64u>(SSCM_VT_F64, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, x);
}
TV_NOINLINE double tv_gpu_eval_vt_f64(double a, uint32_t x) {
    return tv_eval_entry_tpl<SSCM_EVAL_INLINE, SSCM_OP_MUL, false, false, false, false, 64u>(SSCM_VT_F64, a, 0.0, 0.0, 0.0, 0.0, 0.0, x);
}
TV_NOINLINE double tv_gpu_eval_vt_f32(double a, uint32_t x) {
    return tv_eval_entry_tpl<SSCM_EVAL_INLINE, SSCM_OP_MUL, false, false, false, false, 64u>(SSCM_VT_F32, a, 0.0, 0.0, 0.0, 0.0, 0.0, x);
}
TV_NOINLINE double tv_gpu_eval_vt_int(double a, uint32_t x) {
    return tv_eval_entry_tpl<SSCM_EVAL_INLINE, SSCM_OP_MUL, false, false, false, false, 64u>(SSCM_VT_INT, a, 0.0, 0.0, 0.0, 0.0, 0.0, x);
}
TV_NOINLINE double tv_gpu_eval_vt_bool(double a, uint32_t x) {
    return tv_eval_entry_tpl<SSCM_EVAL_INLINE, SSCM_OP_MUL, false, false, false, false, 64u>(SSCM_VT_BOOL, a, 0.0, 0.0, 0.0, 0.0, 0.0, x);
}

/* 7b. Exact opcodes across INLINE, LUT hit (x=1, x=5), LUT miss (x>=64), r_post, c_post (dup & nodup). */
TV_NOINLINE double tv_gpu_eval_op_rowmul_post_nodup(double rv, double rp, double cp, uint32_t x) {
    return tv_eval_entry_tpl<SSCM_EVAL_INLINE, SSCM_OP_ROWMUL, true, true, true, false, 64u>(SSCM_VT_F64, 0.0, 0.0, rv, rp, 0.0, cp, x);
}

TV_NOINLINE double tv_gpu_eval_op_colmul_post_dup(double cv, double rp, double cp_co, double cp_sid, uint32_t x) {
    return tv_eval_entry_tpl<SSCM_EVAL_INLINE, SSCM_OP_COLMUL, true, true, true, true, 64u>(SSCM_VT_F32, 0.0, 0.0, cv, rp, cp_co, cp_sid, x);
}

TV_NOINLINE double tv_gpu_eval_op_mul_lut_hit1(double a, double rp, double cp) {
    return tv_eval_entry_tpl<SSCM_EVAL_LUT, SSCM_OP_MUL, false, true, true, false, 5u>(SSCM_VT_F64, a, 0.0, 0.0, rp, 0.0, cp, 1u);
}

TV_NOINLINE double tv_gpu_eval_op_mul_lut_hit5(double a, double rp, double cp_co) {
    return tv_eval_entry_tpl<SSCM_EVAL_LUT, SSCM_OP_MUL, false, true, true, true, 5u>(SSCM_VT_F32, a, 0.0, 0.0, rp, cp_co, 0.0, 5u);
}

TV_NOINLINE double tv_gpu_eval_op_mul_lut_miss(double a, double rp, double cp, uint32_t x) {
    if (x < 64u) return 0.0;
    return tv_eval_entry_tpl<SSCM_EVAL_LUT, SSCM_OP_MUL, false, true, true, false, 64u>(SSCM_VT_F64, a, 0.0, 0.0, rp, 0.0, cp, x);
}

TV_NOINLINE double tv_gpu_eval_op_sqrt(uint32_t x) {
    return tv_eval_entry_tpl<SSCM_EVAL_INLINE, SSCM_OP_SQRT, false, false, false, false, 64u>(SSCM_VT_F64, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, x);
}

TV_NOINLINE double tv_gpu_eval_op_clip(double lo, double hi, uint32_t x) {
    return tv_eval_entry_tpl<SSCM_EVAL_INLINE, SSCM_OP_CLIP, false, false, false, false, 64u>(SSCM_VT_F64, lo, hi, 0.0, 0.0, 0.0, 0.0, x);
}

TV_NOINLINE double tv_gpu_eval_op_gt_scalar(double thr, uint32_t x) {
    return tv_eval_entry_tpl<SSCM_EVAL_INLINE, SSCM_OP_GT, false, false, false, false, 64u>(SSCM_VT_F64, thr, 0.0, 0.0, 0.0, 0.0, 0.0, x);
}

TV_NOINLINE double tv_gpu_eval_op_gt_vec(double thr, double thr_v, uint32_t x) {
    return tv_eval_entry_tpl<SSCM_EVAL_INLINE, SSCM_OP_GT, true, false, false, false, 64u>(SSCM_VT_F64, thr, 0.0, thr_v, 0.0, 0.0, 0.0, x);
}

TV_NOINLINE double tv_gpu_eval_op_abs(double rp, uint32_t x) {
    return tv_eval_entry_tpl<SSCM_EVAL_INLINE, SSCM_OP_ABS, false, true, false, false, 64u>(SSCM_VT_F64, 0.0, 0.0, 0.0, rp, 0.0, 0.0, x);
}

TV_NOINLINE double tv_gpu_eval_op_sign(double rp, uint32_t x) {
    return tv_eval_entry_tpl<SSCM_EVAL_INLINE, SSCM_OP_SIGN, false, true, false, false, 64u>(SSCM_VT_F64, 0.0, 0.0, 0.0, rp, 0.0, 0.0, x);
}

TV_NOINLINE double tv_gpu_eval_op_bool(double rp, uint32_t x) {
    return tv_eval_entry_tpl<SSCM_EVAL_INLINE, SSCM_OP_BOOL, false, true, false, false, 64u>(SSCM_VT_F64, 0.0, 0.0, 0.0, rp, 0.0, 0.0, x);
}

TV_NOINLINE double tv_gpu_eval_op_floor(double rp, uint32_t x) {
    return tv_eval_entry_tpl<SSCM_EVAL_INLINE, SSCM_OP_FLOOR, false, true, false, false, 64u>(SSCM_VT_F64, 0.0, 0.0, 0.0, rp, 0.0, 0.0, x);
}

TV_NOINLINE double tv_gpu_eval_op_ceil(double rp, uint32_t x) {
    return tv_eval_entry_tpl<SSCM_EVAL_INLINE, SSCM_OP_CEIL, false, true, false, false, 64u>(SSCM_VT_F64, 0.0, 0.0, 0.0, rp, 0.0, 0.0, x);
}

TV_NOINLINE double tv_gpu_eval_op_rint(double rp, uint32_t x) {
    return tv_eval_entry_tpl<SSCM_EVAL_INLINE, SSCM_OP_RINT, false, true, false, false, 64u>(SSCM_VT_F64, 0.0, 0.0, 0.0, rp, 0.0, 0.0, x);
}

TV_NOINLINE double tv_gpu_eval_op_trunc(double rp, uint32_t x) {
    return tv_eval_entry_tpl<SSCM_EVAL_INLINE, SSCM_OP_TRUNC, false, true, false, false, 64u>(SSCM_VT_F64, 0.0, 0.0, 0.0, rp, 0.0, 0.0, x);
}

TV_NOINLINE double tv_gpu_eval_op_int_cast_tc64(double mode_arg, uint32_t x) {
    return tv_eval_entry_tpl<SSCM_EVAL_INLINE, SSCM_OP_INT_CAST, false, false, false, false, 64u>(SSCM_VT_INT, mode_arg, 0.0, 0.0, 0.0, 0.0, 0.0, x);
}

TV_NOINLINE double tv_gpu_eval_op_int_cast_rp(double mode_arg, double rp, uint32_t x) {
    return tv_eval_entry_tpl<SSCM_EVAL_INLINE, SSCM_OP_INT_CAST, false, true, false, false, 64u>(SSCM_VT_F64, mode_arg, 0.0, 0.0, rp, 0.0, 0.0, x);
}

/* 7c. All 4 transcendental opcodes (LOG1P=4, EXPM1=5, ASINH=7, POW=8) across INLINE, LUT hit (x=5),
 *     LUT miss (x>=64), base e/2/10, and exponents {0.0, 0.5, 2.0, 1.5, -1.0} with F64 & F32 vt modes. */
#define DEF_TV_GPU_EVAL_LOG_EXP(NAME, OPCODE, BASE_TAG, BASE_VAL)                              \
TV_NOINLINE double NAME##_##BASE_TAG##_inline_f64(uint32_t x) {                                \
    return tv_eval_entry_tpl<SSCM_EVAL_INLINE, (OPCODE), false, false, false, false, 64u>(     \
        SSCM_VT_F64, (BASE_VAL), 0.0, 0.0, 0.0, 0.0, 0.0, x                                    \
    );                                                                                         \
}                                                                                              \
TV_NOINLINE double NAME##_##BASE_TAG##_inline_f32(uint32_t x) {                                \
    return tv_eval_entry_tpl<SSCM_EVAL_INLINE, (OPCODE), false, false, false, false, 64u>(     \
        SSCM_VT_F32, (BASE_VAL), 0.0, 0.0, 0.0, 0.0, 0.0, x                                    \
    );                                                                                         \
}                                                                                              \
TV_NOINLINE double NAME##_##BASE_TAG##_lut_hit(void) {                                         \
    return tv_eval_entry_tpl<SSCM_EVAL_LUT, (OPCODE), false, false, false, false, 5u>(         \
        SSCM_VT_F64, (BASE_VAL), 0.0, 0.0, 0.0, 0.0, 0.0, 5u                                   \
    );                                                                                         \
}                                                                                              \
TV_NOINLINE double NAME##_##BASE_TAG##_lut_miss(uint32_t x) {                                  \
    if (x < 64u || x >= 32768u) return 0.0;                                                    \
    return tv_eval_entry_tpl<SSCM_EVAL_LUT, (OPCODE), false, false, false, false, 64u>(        \
        SSCM_VT_F64, (BASE_VAL), 0.0, 0.0, 0.0, 0.0, 0.0, x                                    \
    );                                                                                         \
}                                                                                              \
TV_NOINLINE double NAME##_##BASE_TAG##_lut_miss_hi(uint32_t x) {                               \
    if (x < 32768u) return 0.0;                                                                \
    return tv_eval_entry_tpl<SSCM_EVAL_LUT, (OPCODE), false, false, false, false, 64u>(        \
        SSCM_VT_F64, (BASE_VAL), 0.0, 0.0, 0.0, 0.0, 0.0, x                                    \
    );                                                                                         \
}

DEF_TV_GPU_EVAL_LOG_EXP(tv_gpu_eval_log1p, SSCM_OP_LOG1P, e,  0.0)
DEF_TV_GPU_EVAL_LOG_EXP(tv_gpu_eval_log1p, SSCM_OP_LOG1P, b2, 2.0)
DEF_TV_GPU_EVAL_LOG_EXP(tv_gpu_eval_log1p, SSCM_OP_LOG1P, b10, 10.0)
DEF_TV_GPU_EVAL_LOG_EXP(tv_gpu_eval_expm1, SSCM_OP_EXPM1, e,  0.0)
DEF_TV_GPU_EVAL_LOG_EXP(tv_gpu_eval_expm1, SSCM_OP_EXPM1, b2, 2.0)
DEF_TV_GPU_EVAL_LOG_EXP(tv_gpu_eval_expm1, SSCM_OP_EXPM1, b10, 10.0)

TV_NOINLINE double tv_gpu_eval_asinh_inline_f64(uint32_t x) {
    return tv_eval_entry_tpl<SSCM_EVAL_INLINE, SSCM_OP_ASINH, false, false, false, false, 64u>(
        SSCM_VT_F64, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, x
    );
}
TV_NOINLINE double tv_gpu_eval_asinh_inline_f32(uint32_t x) {
    return tv_eval_entry_tpl<SSCM_EVAL_INLINE, SSCM_OP_ASINH, false, false, false, false, 64u>(
        SSCM_VT_F32, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, x
    );
}
TV_NOINLINE double tv_gpu_eval_asinh_lut_hit(void) {
    return tv_eval_entry_tpl<SSCM_EVAL_LUT, SSCM_OP_ASINH, false, false, false, false, 5u>(
        SSCM_VT_F64, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 5u
    );
}
TV_NOINLINE double tv_gpu_eval_asinh_lut_miss(uint32_t x) {
    if (x < 64u) return 0.0;
    return tv_eval_entry_tpl<SSCM_EVAL_LUT, SSCM_OP_ASINH, false, false, false, false, 64u>(
        SSCM_VT_F64, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, x
    );
}

#define DEF_TV_GPU_EVAL_POW_EXP(TAG, EXP_VAL)                                                  \
TV_NOINLINE double tv_gpu_eval_pow_##TAG##_inline_x01_f64(uint32_t x) {                        \
    if (x >= 2u) return 0.0;                                                                   \
    return tv_eval_entry_tpl<SSCM_EVAL_INLINE, SSCM_OP_POW, false, false, false, false, 64u>(  \
        SSCM_VT_F64, (EXP_VAL), 0.0, 0.0, 0.0, 0.0, 0.0, x                                     \
    );                                                                                         \
}                                                                                              \
TV_NOINLINE double tv_gpu_eval_pow_##TAG##_inline_xge2_f64(uint32_t x) {                       \
    if (x < 2u) return 0.0;                                                                    \
    return tv_eval_entry_tpl<SSCM_EVAL_INLINE, SSCM_OP_POW, false, false, false, false, 64u>(  \
        SSCM_VT_F64, (EXP_VAL), 0.0, 0.0, 0.0, 0.0, 0.0, x                                     \
    );                                                                                         \
}                                                                                              \
TV_NOINLINE double tv_gpu_eval_pow_##TAG##_lut_miss_f32(uint32_t x) {                          \
    if (x < 64u) return 0.0;                                                                   \
    return tv_eval_entry_tpl<SSCM_EVAL_LUT, SSCM_OP_POW, false, false, false, false, 64u>(     \
        SSCM_VT_F32, (EXP_VAL), 0.0, 0.0, 0.0, 0.0, 0.0, x                                     \
    );                                                                                         \
}

DEF_TV_GPU_EVAL_POW_EXP(a0,    0.0)
DEF_TV_GPU_EVAL_POW_EXP(ahalf, 0.5)
DEF_TV_GPU_EVAL_POW_EXP(a2,    2.0)
DEF_TV_GPU_EVAL_POW_EXP(a1p5,  1.5)
DEF_TV_GPU_EVAL_POW_EXP(aneg1, -1.0)

} /* extern "C" */
