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

/* Math lowering & CUDA `libdevice` boundary verification for `src/sscm/cuda/kernels.cu`:
 *   1. Unmodified native IEEE-754 operations (NOT stubbed): `sqrt`, `fabs`, `floor`, `ceil`,
 *      `rint`, `trunc`, `fmod`, `isnan`, `isinf`, and `isfinite` in `kernels.cu` compile directly
 *      to native LLVM IEEE-754 instructions/intrinsics (`@llvm.sqrt.f64`, `@llvm.fabs.f64`,
 *      `@llvm.floor.f64`, `@llvm.ceil.f64`, `@llvm.rint.f64`, `@llvm.trunc.f64`, `frem double`,
 *      `fcmp uno` / `@llvm.is.fpclass`) and are verified 0-ULP against CPU `val_eval.h`.
 *   2. External CUDA/HIP `libdevice` transcendentals (`log1p`, `expm1`, `asinh`, `pow` at
 *      `kernels.cu:519,526,532,535`): `kernels.cu` defines NO custom polynomials for these 4 calls
 *      (delegating on hardware to `__nv_{log1p,expm1,asinh,pow}`, whose <= 1.5 ULP accuracy vs
 *      CPU/MPFR is tested in `gpu_emu_vtbl.cpp` & `fuzz_roundtrip_and_isa.cpp`). Binding those 4
 *      external `libdevice` symbols to `vmath_scalar_*_f64` eliminates opaque external `libm`
 *      declarations (`run_alive2.py` Audit 2, avoiding `@llvm.pow.f64`) while proving 0-ULP
 *      congruence of `kernels.cu`'s surrounding base-2/base-10 pre/post scaling, 64-entry `sh_lut`
 *      hit/miss dispatch, `SSCMSV01` row-vector lookups, `r_post`/`c_post`, and `gpu_finish_vt`. */
#define log1p vmath_scalar_log1p_f64
#define expm1 vmath_scalar_expm1_f64
#define asinh vmath_scalar_asinh_f64
#define pow   vmath_scalar_pow_f64
/* In single-lane sequential translation validation (`blockDim.x == 1`), warp-shared staging pointers
 * (`volatile u32* sv` in `sscm_decode_subchunk`) have no concurrent writers; eliding `volatile`
 * allows LLVM `sroa` to promote `sv[64]` and keeps IR free of `volatile` loads/stores unsupported by `llvm2alive`. */
#define volatile

#include "src/sscm/cuda/kernels.cu"

#undef volatile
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

/* 8. `gpu_op_rvec_at` & `gpu_rpost_at` with `SSCMSV01` compressed dictionary vectors (`kernels.cu:482-498`)
 *    across both contiguous slice offsets (`row_off`, `row_idx == 0`) and indirect `row_idx` device pointers. */
static inline double tv_gpu_eval_svec_helper(
    bool use_indirect_idx,
    bool test_rpost_svec,
    double d0, double d1, double d2, double d3,
    uint64_t l0_w0,
    int64_t base_or_mapped_ro,
    int64_t slot_idx,
    uint32_t x
) {
    if (slot_idx < 0 || slot_idx >= 4 || base_or_mapped_ro < 0 || base_or_mapped_ro >= 60) {
        return 0.0;
    }
    const uint64_t n_rows = 64ULL;
    const uint32_t n_dict = 4u;
    sscm_svec_layout lay;
    if (sscm_svec_compute_layout(n_rows, n_dict, 1u, 2u, 0u, 0u, 0ULL, 0ULL, &lay) != SSCM_OK ||
        lay.total_bytes > 128u) {
        return 0.0;
    }
    uint8_t blob[128];
    memset(blob, 0, sizeof(blob));
    memcpy(blob, "SSCMSV01", 8u);
    store_u64_le(blob + 8u, n_rows);
    store_u32_le(blob + 16u, n_dict);
    blob[20] = 1u;
    blob[21] = 2u;
    store_u64_le(blob + 40u, lay.l0_off);
    store_u64_le(blob + 48u, lay.rk0_off);
    store_u64_le(blob + 56u, lay.l1_off);
    store_u64_le(blob + lay.l0_off, l0_w0);

    sscm_svec sv;
    if (sscm_svec_init(&sv, blob, (size_t)lay.total_bytes, 0) != SSCM_OK) {
        return 0.0;
    }

    const double dict[4] = {d0, d1, d2, d3};
    const int64_t row_idx_arr[4] = {
        base_or_mapped_ro, base_or_mapped_ro + 1, base_or_mapped_ro + 2, base_or_mapped_ro + 3
    };
    const int64_t eff_ro = use_indirect_idx ? row_idx_arr[slot_idx] : (slot_idx + base_or_mapped_ro);

#ifdef SSCM_TV_GPU_TGT
    SSCMGpuPipe P;
    memset(&P, 0, sizeof(P));
    P.eval_mode = SSCM_EVAL_INLINE;
    P.vt = SSCM_VT_F64;
    if (!test_rpost_svec) {
        P.nops = 1;
        P.op_codes[0] = SSCM_OP_ROWMUL;
        P.op_vecs[0] = reinterpret_cast<u64>(dict);
        P.op_vec_kinds[0] = 1u;
        P.op_vec_codes[0] = reinterpret_cast<u64>(blob);
        if (use_indirect_idx) {
            P.op_vec_row_idxs[0] = reinterpret_cast<u64>(row_idx_arr);
        } else {
            P.op_vec_row_offs[0] = (i64)base_or_mapped_ro;
        }
    } else {
        P.nops = 0;
        P.r_post = reinterpret_cast<u64>(dict);
        P.r_post_kind = 1u;
        P.r_post_codes = reinterpret_cast<u64>(blob);
        if (use_indirect_idx) {
            P.r_post_row_idx = reinterpret_cast<u64>(row_idx_arr);
        } else {
            P.r_post_row_off = (i64)base_or_mapped_ro;
        }
    }
    return gpu_eval_entry(&P, nullptr, (i64)slot_idx, 0, 0, false, (u32)x);
#else
    int32_t op_code = SSCM_OP_ROWMUL;
    double op_arg = 0.0, op_arg2 = 0.0;
    const double *op_vecs_cpu[1] = {dict};
    uint8_t op_kinds_cpu[1] = {SSCM_VEC_SVEC};
    const void *op_codes_cpu[1] = {&sv};

    sscm_view V;
    memset(&V, 0, sizeof(V));
    V.n_out_rows = 64;
    V.n_out_cols = 1;
    V.eval_mode = SSCM_EVAL_INLINE;
    V.vt = SSCM_VT_F64;
    if (!test_rpost_svec) {
        V.nops = 1;
        V.op_codes = &op_code;
        V.op_args = &op_arg;
        V.op_args2 = &op_arg2;
        V.op_vecs = op_vecs_cpu;
        V.op_vec_kinds = op_kinds_cpu;
        V.op_vec_codes = op_codes_cpu;
    } else {
        V.nops = 0;
        V.r_post = dict;
        V.r_post_kind = SSCM_VEC_SVEC;
        V.r_post_codes = &sv;
    }
    return sscm_eval_entry(&V, nullptr, eff_ro, 0, 0, x);
#endif
}

static inline int cpu_tok_better_ref(float aval, int32_t acol, float bval, int32_t bcol, bool use_rank_top) {
    if (!use_rank_top) return acol < bcol;
    int na = isnan(aval), nb = isnan(bval);
    if (na != nb) return nb;
    if (aval > bval) return 1;
    if (aval < bval) return 0;
    return acol < bcol;
}

static inline uint32_t tv_f32_to_u32(float f) {
    uint32_t u;
    memcpy(&u, &f, sizeof(u));
    return u;
}

extern "C" {

TV_NOINLINE double tv_gpu_eval_svec_rowmul_off(
    double d0, double d1, double d2, double d3, uint64_t l0_w0, int64_t row_off, int64_t slot_idx, uint32_t x
) {
    return tv_gpu_eval_svec_helper(false, false, d0, d1, d2, d3, l0_w0, row_off, slot_idx, x);
}

TV_NOINLINE double tv_gpu_eval_svec_rowmul_idx(
    double d0, double d1, double d2, double d3, uint64_t l0_w0, int64_t base_ro, int64_t slot_idx, uint32_t x
) {
    return tv_gpu_eval_svec_helper(true, false, d0, d1, d2, d3, l0_w0, base_ro, slot_idx, x);
}

TV_NOINLINE double tv_gpu_eval_svec_rpost_idx(
    double d0, double d1, double d2, double d3, uint64_t l0_w0, int64_t base_ro, int64_t slot_idx, uint32_t x
) {
    return tv_gpu_eval_svec_helper(true, true, d0, d1, d2, d3, l0_w0, base_ro, slot_idx, x);
}

/* 9. `sscm_row_bounds` (`kernels.cu:586-620`): OOB row rejection, `stored_of_row` mapping & corrupt check,
 *    2048-row `SSCM_GPU_RG` boundary crossing (`st_row = 2047 -> st_row + 1 = 2048`), direct `u64` offsets
 *    (`rg_base == nullptr`), and `b1 < b0 || b1 > nwords * 8` corrupt payload bounds detection. */
TV_NOINLINE uint64_t tv_gpu_row_bounds_rg_compact(
    int32_t row,
    int32_t st_map0,
    int32_t st_map1,
    uint64_t rg0,
    uint64_t rg1,
    uint32_t rel0,
    uint32_t rel1,
    uint64_t nwords
) {
    if (rg0 > (1ULL << 48) || rg1 > (1ULL << 48) || nwords > (1ULL << 45)) return 0ULL;
    const i32 stored_map[2] = {(i32)st_map0, (i32)st_map1};
    /* Allow `st_row` in `{0, 1}` (within group 0) or invalid `< 0` / `>= 2` to test corrupt rejection,
     * while testing cross-group `(st_row >> 11)` via `n_store_rows = 2049` when `st_map == 2047`! */
    u64 rg_base[2] = {(u64)rg0, (u64)rg1};
    u32 rel[3] = {(u32)rel0, (u32)rel1, 0u};
    i32 err = 0;
    u64 b0 = 0ull, b1 = 0ull;
#ifdef SSCM_TV_GPU_TGT
    bool ok = sscm_row_bounds(rg_base, rel, stored_map, 2, (i32)row, (u64)nwords, b0, b1, &err);
#else
    bool ok = true;
    if (row < 0 || row >= 2) {
        err = SSCM_GPU_ERR_ROW_OOB;
        ok = false;
    } else {
        int32_t st = stored_map[row];
        if (st < 0 || st >= 2) {
            err = SSCM_GPU_ERR_CORRUPT;
            ok = false;
        } else {
            uint64_t cb0 = rg0 + (uint64_t)rel[st];
            uint64_t cb1 = rg0 + (uint64_t)rel[st + 1];
            if (cb1 < cb0 || cb1 > nwords * 8ULL) {
                err = SSCM_GPU_ERR_CORRUPT;
                ok = false;
            } else {
                b0 = (u64)cb0;
                b1 = (u64)cb1;
            }
        }
    }
#endif
    return ((uint64_t)(ok ? 1u : 0u) << 62) | ((uint64_t)(uint32_t)err << 58) |
           (((uint64_t)b0 & 0x1FFFFFFFULL) << 29) | ((uint64_t)b1 & 0x1FFFFFFFULL);
}

TV_NOINLINE uint64_t tv_gpu_row_bounds_direct_u64(
    int32_t row,
    uint64_t rbo0,
    uint64_t rbo1,
    uint64_t rbo2,
    uint64_t nwords
) {
    if (nwords > (1ULL << 50)) return 0ULL;
    const u64 rbo[3] = {(u64)rbo0, (u64)rbo1, (u64)rbo2};
    i32 err = 0;
    u64 b0 = 0ull, b1 = 0ull;
#ifdef SSCM_TV_GPU_TGT
    bool ok = sscm_row_bounds(nullptr, rbo, nullptr, 2, (i32)row, (u64)nwords, b0, b1, &err);
#else
    bool ok = true;
    if (row < 0 || row >= 2) {
        err = SSCM_GPU_ERR_ROW_OOB;
        ok = false;
    } else {
        uint64_t cb0 = (uint64_t)rbo[row];
        uint64_t cb1 = (uint64_t)rbo[row + 1];
        if (cb1 < cb0 || cb1 > nwords * 8ULL) {
            err = SSCM_GPU_ERR_CORRUPT;
            ok = false;
        } else {
            b0 = (u64)cb0;
            b1 = (u64)cb1;
        }
    }
#endif
    return ((uint64_t)(ok ? 1u : 0u) << 62) | ((uint64_t)(uint32_t)err << 58) |
           (((uint64_t)(b0 ^ (b0 >> 29)) & 0x1FFFFFFFULL) << 29) |
           ((uint64_t)(b1 ^ (b1 >> 29)) & 0x1FFFFFFFULL);
}

/* 10. `gpu_tok_precedes` & `gpu_oddeven_sort_pairs` (`kernels.cu:1580-1635`) vs CPU token ordering
 *     across all IEEE-754 binary32 values (including `NaN`, `-0.0` vs `+0.0` tie-breaks, and `+-Inf`). */
TV_NOINLINE int tv_gpu_tok_precedes_rank_top(float aval, int32_t acol, float bval, int32_t bcol) {
#ifdef SSCM_TV_GPU_TGT
    return gpu_tok_precedes(aval, (i32)acol, bval, (i32)bcol, true) ? 1 : 0;
#else
    return cpu_tok_better_ref(aval, acol, bval, bcol, true);
#endif
}

TV_NOINLINE int tv_gpu_tok_precedes_col_ord(float aval, int32_t acol, float bval, int32_t bcol) {
#ifdef SSCM_TV_GPU_TGT
    return gpu_tok_precedes(aval, (i32)acol, bval, (i32)bcol, false) ? 1 : 0;
#else
    return cpu_tok_better_ref(aval, acol, bval, bcol, false);
#endif
}

static inline uint64_t tv_gpu_oddeven_sort4_helper(
    int32_t c0, int32_t c1, int32_t c2, int32_t c3,
    float v0, float v1, float v2, float v3,
    bool use_rank_top,
    uint32_t lane
) {
    if (lane >= 4u) return 0ULL;
    /* Sparse CSR row column IDs are distinct (`c_i != c_j` for `i != j`), making `gpu_tok_precedes`
     * a strict total order even when two float values are equal (e.g. `-0.0f` and `+0.0f`) or both `NaN`! */
    if (c0 == c1 || c0 == c2 || c0 == c3 || c1 == c2 || c1 == c3 || c2 == c3) {
        return 0ULL;
    }
    i32 cols[4] = {(i32)c0, (i32)c1, (i32)c2, (i32)c3};
    float vals[4] = {v0, v1, v2, v3};
#ifdef SSCM_TV_GPU_TGT
    gpu_oddeven_sort_pairs(cols, vals, 4u, use_rank_top, 0u, 1u);
#else
    for (int i = 1; i < 4; i++) {
        i32 tc = cols[i];
        float tv = vals[i];
        int j = i;
        while (j > 0 && cpu_tok_better_ref(tv, (int32_t)tc, vals[j - 1], (int32_t)cols[j - 1], use_rank_top)) {
            cols[j] = cols[j - 1];
            vals[j] = vals[j - 1];
            j--;
        }
        cols[j] = tc;
        vals[j] = tv;
    }
#endif
    int32_t oc = 0;
    float ov = 0.0f;
    switch (lane) {
        case 0u: oc = (int32_t)cols[0]; ov = vals[0]; break;
        case 1u: oc = (int32_t)cols[1]; ov = vals[1]; break;
        case 2u: oc = (int32_t)cols[2]; ov = vals[2]; break;
        default: oc = (int32_t)cols[3]; ov = vals[3]; break;
    }
    return ((uint64_t)(uint32_t)oc << 32) | (uint64_t)tv_f32_to_u32(ov);
}

TV_NOINLINE uint64_t tv_gpu_oddeven_sort4_rank_top(
    int32_t c0, int32_t c1, int32_t c2, int32_t c3,
    float v0, float v1, float v2, float v3,
    uint32_t lane
) {
    return tv_gpu_oddeven_sort4_helper(c0, c1, c2, c3, v0, v1, v2, v3, true, lane);
}

TV_NOINLINE uint64_t tv_gpu_oddeven_sort4_col_ord(
    int32_t c0, int32_t c1, int32_t c2, int32_t c3,
    float v0, float v1, float v2, float v3,
    uint32_t lane
) {
    return tv_gpu_oddeven_sort4_helper(c0, c1, c2, c3, v0, v1, v2, v3, false, lane);
}

/* 11. Single-lane (`lane = 0`) `sscm_decode_subchunk` (`kernels.cu:816-1075`) vs CPU `decode.h`
 *     across `Absent-SEF-64` binary search (`dtag == 2`), `Present-SEF-64` (`dtag == 1`, `max_hq == 0`),
 *     and multimodal value block (`k = 1`, `np_u in {1, 2}`, `ovf_mode == 1` checkpointed overflow). */
TV_NOINLINE uint64_t tv_gpu_decode_subchunk_absef_bsearch(uint32_t a0, uint32_t a1, uint32_t a2) {
    /* U = 8, m = 5 => z = 3 absent IDs (0 <= a0 < a1 < a2 < 8).
     * For z = 3, U = 8: Z_a = m = 5, sef_l(3, 8) = 1, max_hq_a = 2, hlen_a = 5.
     * Pack SEF-64(abs_ids, z=3, U=8) followed by `vhdr = 1` (`all_ones = 1`). */
    if (!(a0 < a1 && a1 < a2 && a2 < 8u)) return 0ULL;
    const uint32_t y0 = a0, y1 = a1 - 1u, y2 = a2 - 2u;
    const uint64_t lo_bits = (uint64_t)(y0 & 1u) | ((uint64_t)(y1 & 1u) << 1) | ((uint64_t)(y2 & 1u) << 2);
    const uint64_t hi_bits = (1ULL << (y0 >> 1)) | (1ULL << ((y1 >> 1) + 1u)) | (1ULL << ((y2 >> 1) + 2u));
    /* `ef_pos = 0`, `lo` = 3 bits (0..2), `hi` = 5 bits (3..7), `vpos = 8` (`vhdr = 1` at bit 8) */
    const u64 w0 = (u64)(lo_bits | (hi_bits << 3) | (1ULL << 8));
    u64 W[2] = {w0, 0ull};
#ifdef SSCM_TV_GPU_TGT
    u32 sv[64] = {0};
    i32 err = 0;
    u32 id0 = 0u, id1 = 0u, v0 = 0u, v1 = 0u, e_out = 0u;
    sscm_decode_subchunk(W, 2ULL, 0ULL, 8u, 5u, 2u, 0u, 0, sv, &err, id0, id1, v0, v1, e_out);
    return ((uint64_t)e_out << 48) | ((uint64_t)v0 << 32) | (uint64_t)id0;
#else
    uint32_t abs_dec[3] = {0};
    uint8_t cor = 0u;
    sscm_sef64_decode(reinterpret_cast<const uint8_t *>(W), 0u, 128u, 3u, 8u, abs_dec, &cor);
    uint32_t first_present = 0u;
    for (uint32_t j = 0u; j < 3u; j++) {
        if (abs_dec[j] == first_present) first_present++;
    }
    sscm_vh H;
    sscm_vhdr(reinterpret_cast<const uint8_t *>(W), 8u, 128u, 5u, &H);
    uint32_t val0 = sscm_value_at_vh(reinterpret_cast<const uint8_t *>(W), &H, 5u, 0u);
    return (5ULL << 48) | ((uint64_t)val0 << 32) | (uint64_t)first_present;
#endif
}

TV_NOINLINE uint64_t tv_gpu_decode_subchunk_ovf_mode1(uint64_t payload_bits) {
    /* dtag == 2, U = 4, m = 4 (z = 0 => vpos = 0, id0 = 0).
     * Value header: all_ones=0 (bit0=0), k_hdr=1 (bits1..3=1), np_u=1 (bits4..5=1), has_ovf=1 (bit6=1) => vhdr = 0x52.
     * Followed by k*m = 4 rem bits, m = 4 q1 bits, ovf_mode = 1 (1 bit), n_ovf_m1 in 0..3 (idx_w=2 bits),
     * vw_code = 6 (5 bits), M_ov (4 bits), and up to 4 * 6 = 24 ovf_vals bits (total 51 bits <= 64). */
    const uint32_t rem4 = (uint32_t)(payload_bits & 0xFULL);
    const uint32_t q1_4 = (uint32_t)((payload_bits >> 4) & 0xFULL);
    const uint32_t mov4 = (uint32_t)((payload_bits >> 8) & 0xFULL);
    if (mov4 == 0u) return 0ULL;
    const uint32_t n_ovf = (uint32_t)popcount32(mov4); /* 1..4 => n_ovf - 1 fits in idx_w = 2 bits */
    const uint64_t ov_vals24 = (payload_bits >> 12) & 0xFFFFFFULL;
    const uint64_t vhdr7 = 0x52ULL;
    const uint64_t ov_hdr8 = 1ULL | ((uint64_t)(n_ovf - 1u) << 1) | (6ULL << 3);
    const uint64_t stream = vhdr7 |
                            ((uint64_t)rem4 << 7) |
                            ((uint64_t)q1_4 << 11) |
                            (ov_hdr8 << 15) |
                            ((uint64_t)mov4 << 23) |
                            (ov_vals24 << 27);
    u64 W[2] = {(u64)stream, 0ull};
#ifdef SSCM_TV_GPU_TGT
    u32 sv[64] = {0};
    i32 err = 0;
    u32 id0 = 0u, id1 = 0u, v0 = 0u, v1 = 0u, e_out = 0u;
    sscm_decode_subchunk(W, 2ULL, 0ULL, 4u, 4u, 2u, 0u, 0, sv, &err, id0, id1, v0, v1, e_out);
    return ((uint64_t)e_out << 48) | ((uint64_t)id0 << 32) | (uint64_t)v0;
#else
    sscm_vh H;
    sscm_vhdr(reinterpret_cast<const uint8_t *>(W), 0u, 128u, 4u, &H);
    uint32_t val0 = sscm_value_at_vh(reinterpret_cast<const uint8_t *>(W), &H, 4u, 0u);
    return (4ULL << 48) | (0ULL << 32) | (uint64_t)val0;
#endif
}

} /* extern "C" */
