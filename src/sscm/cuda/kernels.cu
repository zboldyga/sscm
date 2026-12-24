/* kernels.cu: Hardened Unified Position & Value Codec CUDA Kernels for `sscm`.
 *
 * Reads the exact byte-identical `sscm` grid-row record payload (`Store.payload_view()`) with:
 * - Strict bounds-checked `rd64(W, nwords, pos)` + Zone-0 `tile_mask`, single-read 1-bit `tag_bits`, and `(wm, wl)` table.
 * - Runtime row bounds (`0 <= row < n_store_rows`), `grid_cols <= 64`, `m <= U_s`, `pay_end <= rec_end_bit`, and
 *   pure-register checkpoint-bounded `Absent-SEF-64` sub-chunk decoding (`0` shared memory for `Absent-SEF-64` & `ovf_mode == 1`).
 * - Support for both compact row-group offsets (`rg_base[ng+1] + u32 rec_rel[N+1]`) and direct `u64 grid_row_byte_off[N+1]`
 *   (`rg_base == nullptr`) for `> 4 GiB` row groups and pinned-host minibatch streaming.
 * - Full unified Layer-1 `SSCMGpuPipe` evaluator (`RAW`, 64-entry `LUT` precomputed in Warp 0 shared memory, and `INLINE`
 *   across all 18 opcodes + `r_post` + `c_post` + `vt` rounding).
 * - Compiles cleanly under both CuPy NVRTC (`-std=c++17`) and CPU warp emulator `emu.h` (`clang++ -std=c++20`).
 */

#ifndef SSCM_CUDA_EMU
typedef signed char        i8;
typedef unsigned char      u8;
typedef unsigned short     u16;
typedef int                i32;
typedef unsigned int       u32;
typedef long long          i64;
typedef unsigned long long u64;
#define SSCM_DEV    __device__ __forceinline__
#define SSCM_KERNEL extern "C" __global__ void
#endif

#define SSCM_SENT_U32      0xffffffffu
#define SSCM_GPU_RG        2048
#define SSCM_GPU_RG_SHIFT  11

/* Warp / Wavefront parameterization:
 * - NVIDIA CUDA (`!defined(__HIP_PLATFORM_AMD__)`): 32-lane warps (`SSCM_ITEMS_PER_LANE = 2`), zero overhead.
 * - AMD ROCm / HIP (`#ifdef __HIP_PLATFORM_AMD__`): 64-lane CDNA wavefronts (`SSCM_ITEMS_PER_LANE = 1`, `u64` masks)
 *   or 32-lane RDNA wavefronts (`__AMDGCN_WAVEFRONT_SIZE == 32`). */
#ifdef __HIP_PLATFORM_AMD__
#if defined(__AMDGCN_WAVEFRONT_SIZE) && (__AMDGCN_WAVEFRONT_SIZE == 32)
#define SSCM_WARP_SIZE       32
#define SSCM_WARP_SHIFT      5
#define SSCM_ITEMS_PER_LANE  2
typedef u32                  sscm_lane_mask_t;
#define SSCM_FULL_MASK       0xffffffffu
#else
#define SSCM_WARP_SIZE       64
#define SSCM_WARP_SHIFT      6
#define SSCM_ITEMS_PER_LANE  1
typedef u64                  sscm_lane_mask_t;
#define SSCM_FULL_MASK       0xffffffffffffffffull
#endif
template <class T>
SSCM_DEV T sscm_shfl(T v, int src) { return __shfl(v, src, SSCM_WARP_SIZE); }
template <class T>
SSCM_DEV T sscm_shfl_up(T v, unsigned delta) { return __shfl_up(v, delta, SSCM_WARP_SIZE); }
template <class T>
SSCM_DEV T sscm_shfl_down(T v, unsigned delta) { return __shfl_down(v, delta, SSCM_WARP_SIZE); }
template <class T>
SSCM_DEV T sscm_shfl_xor(T v, int mask) { return __shfl_xor(v, mask, SSCM_WARP_SIZE); }
SSCM_DEV sscm_lane_mask_t sscm_ballot(int pred) { return (sscm_lane_mask_t)__ballot(pred); }
SSCM_DEV void sscm_syncwarp() {
#ifdef SSCM_CUDA_EMU
    __syncwarp();
#else
    __builtin_amdgcn_wave_barrier();
#endif
}
#else
#define SSCM_WARP_SIZE       32
#define SSCM_WARP_SHIFT      5
#define SSCM_ITEMS_PER_LANE  2
typedef u32                  sscm_lane_mask_t;
#define SSCM_FULL_MASK       0xffffffffu
template <class T>
SSCM_DEV T sscm_shfl(T v, int src) { return __shfl_sync(SSCM_FULL_MASK, v, src); }
template <class T>
SSCM_DEV T sscm_shfl_up(T v, unsigned delta) { return __shfl_up_sync(SSCM_FULL_MASK, v, delta); }
template <class T>
SSCM_DEV T sscm_shfl_down(T v, unsigned delta) { return __shfl_down_sync(SSCM_FULL_MASK, v, delta); }
template <class T>
SSCM_DEV T sscm_shfl_xor(T v, int mask) { return __shfl_xor_sync(SSCM_FULL_MASK, v, mask); }
SSCM_DEV u32 sscm_ballot(int pred) { return __ballot_sync(SSCM_FULL_MASK, pred); }
SSCM_DEV void sscm_syncwarp() { __syncwarp(); }
#endif

SSCM_DEV u32 sscm_mask_popc(sscm_lane_mask_t m) {
#if SSCM_WARP_SIZE == 64
    return (u32)__popcll((u64)m);
#else
    return (u32)__popc((u32)m);
#endif
}

SSCM_DEV sscm_lane_mask_t sscm_lane_lt_mask(int lane) {
#if SSCM_WARP_SIZE == 64
    return (lane <= 0) ? 0ull : ((1ull << lane) - 1ull);
#else
    return (1u << lane) - 1u;
#endif
}

/* Error codes reported via `atomicExch(err_out, code)` */
#define SSCM_GPU_ERR_ROW_OOB 1
#define SSCM_GPU_ERR_CORRUPT 2

/* Layer-1 opcodes (matching `src/sscm/_core/val_eval.h`) */
#define SSCM_OP_ROWMUL  1
#define SSCM_OP_COLMUL  2
#define SSCM_OP_MUL     3
#define SSCM_OP_LOG1P   4
#define SSCM_OP_EXPM1   5
#define SSCM_OP_SQRT    6
#define SSCM_OP_ASINH   7
#define SSCM_OP_POW     8
#define SSCM_OP_CLIP    9
#define SSCM_OP_GT     10
#define SSCM_OP_ABS    11
#define SSCM_OP_SIGN   12
#define SSCM_OP_FLOOR  13
#define SSCM_OP_CEIL   14
#define SSCM_OP_RINT   15
#define SSCM_OP_TRUNC    16
#define SSCM_OP_BOOL     17
#define SSCM_OP_INT_CAST 18

#define SSCM_EVAL_RAW     0
#define SSCM_EVAL_LUT     1
#define SSCM_EVAL_INLINE  2

#define SSCM_VT_F64   0
#define SSCM_VT_F32   1
#define SSCM_VT_INT   2
#define SSCM_VT_BOOL  3

#define SSCM_INV_LN2  1.442695040888963407359924681001892137
#define SSCM_INV_LN10 0.434294481903251827651128918916605082
#define SSCM_LN2      0.693147180559945309417232121458176568
#define SSCM_LN10     2.302585092994045684017991454684364208

#if defined(_MSC_VER) && !defined(__clang__)
#include <stddef.h>
#define SSCM_OFFSETOF(type, member) offsetof(type, member)
#elif defined(offsetof)
#define SSCM_OFFSETOF(type, member) offsetof(type, member)
#else
#define SSCM_OFFSETOF(type, member) __builtin_offsetof(type, member)
#endif

/* Fixed 1760-byte POD pipeline descriptor matching `SSCM_MAX_OPS = 32` across CPU & GPU. */
#define SSCM_GPU_MAX_OPS 32
struct SSCMGpuPipe {
    double op_args[SSCM_GPU_MAX_OPS];          /*    0..255  */
    double op_args2[SSCM_GPU_MAX_OPS];         /*  256..511  */
    u64    op_vecs[SSCM_GPU_MAX_OPS];          /*  512..767  : `const double*` raw vec or dict[U] (0 if NULL) */
    u64    r_post;                             /*  768..775  : `const double*` raw vec or dict[U] (0 if NULL) */
    u64    c_post_st;                          /*  776..783  : `const double*` (stored col when !has_dup, else out col) */
    i32    op_codes[SSCM_GPU_MAX_OPS];         /*  784..911  */
    i32    nops;                               /*  912..915  */
    i32    eval_mode;                          /*  916..919  */
    i32    vt;                                 /*  920..923  */
    i32    per_slot_row;                       /*  924..927  : 1 -> index row vectors by `slot`, 0 -> index by `row` */
    u64    op_vec_codes[SSCM_GPU_MAX_OPS];     /*  928..1183 : `const u8*` SSCMSV01 blob ptr when kind != 0 */
    u64    r_post_codes;                       /* 1184..1191 : `const u8*` SSCMSV01 blob ptr when r_post_kind != 0 */
    u8     op_vec_kinds[SSCM_GPU_MAX_OPS];     /* 1192..1223 : 0=raw f64, 1=svec */
    u8     r_post_kind;                        /* 1224       : 0=raw f64, 1=svec */
    u8     _pad[7];                            /* 1225..1231 : 8-byte struct alignment */
    i64    op_vec_row_offs[SSCM_GPU_MAX_OPS];  /* 1232..1487 : contiguous slice offset when kind != 0 && row_idx == 0 */
    i64    r_post_row_off;                     /* 1488..1495 : contiguous slice offset when r_post_kind != 0 */
    u64    op_vec_row_idxs[SSCM_GPU_MAX_OPS];  /* 1496..1751 : `const i64*` device row_idx ptr when kind != 0 (0 if NULL) */
    u64    r_post_row_idx;                     /* 1752..1759 : `const i64*` device row_idx ptr when r_post_kind != 0 */
};

static_assert(sizeof(SSCMGpuPipe) == 1760, "SSCMGpuPipe size mismatch");
static_assert(SSCM_OFFSETOF(SSCMGpuPipe, op_args) == 0, "SSCMGpuPipe.op_args offset mismatch");
static_assert(SSCM_OFFSETOF(SSCMGpuPipe, op_args2) == 256, "SSCMGpuPipe.op_args2 offset mismatch");
static_assert(SSCM_OFFSETOF(SSCMGpuPipe, op_vecs) == 512, "SSCMGpuPipe.op_vecs offset mismatch");
static_assert(SSCM_OFFSETOF(SSCMGpuPipe, r_post) == 768, "SSCMGpuPipe.r_post offset mismatch");
static_assert(SSCM_OFFSETOF(SSCMGpuPipe, c_post_st) == 776, "SSCMGpuPipe.c_post_st offset mismatch");
static_assert(SSCM_OFFSETOF(SSCMGpuPipe, op_codes) == 784, "SSCMGpuPipe.op_codes offset mismatch");
static_assert(SSCM_OFFSETOF(SSCMGpuPipe, nops) == 912, "SSCMGpuPipe.nops offset mismatch");
static_assert(SSCM_OFFSETOF(SSCMGpuPipe, eval_mode) == 916, "SSCMGpuPipe.eval_mode offset mismatch");
static_assert(SSCM_OFFSETOF(SSCMGpuPipe, vt) == 920, "SSCMGpuPipe.vt offset mismatch");
static_assert(SSCM_OFFSETOF(SSCMGpuPipe, per_slot_row) == 924, "SSCMGpuPipe.per_slot_row offset mismatch");
static_assert(SSCM_OFFSETOF(SSCMGpuPipe, op_vec_codes) == 928, "SSCMGpuPipe.op_vec_codes offset mismatch");
static_assert(SSCM_OFFSETOF(SSCMGpuPipe, r_post_codes) == 1184, "SSCMGpuPipe.r_post_codes offset mismatch");
static_assert(SSCM_OFFSETOF(SSCMGpuPipe, op_vec_kinds) == 1192, "SSCMGpuPipe.op_vec_kinds offset mismatch");
static_assert(SSCM_OFFSETOF(SSCMGpuPipe, r_post_kind) == 1224, "SSCMGpuPipe.r_post_kind offset mismatch");
static_assert(SSCM_OFFSETOF(SSCMGpuPipe, op_vec_row_offs) == 1232, "SSCMGpuPipe.op_vec_row_offs offset mismatch");
static_assert(SSCM_OFFSETOF(SSCMGpuPipe, r_post_row_off) == 1488, "SSCMGpuPipe.r_post_row_off offset mismatch");
static_assert(SSCM_OFFSETOF(SSCMGpuPipe, op_vec_row_idxs) == 1496, "SSCMGpuPipe.op_vec_row_idxs offset mismatch");
static_assert(SSCM_OFFSETOF(SSCMGpuPipe, r_post_row_idx) == 1752, "SSCMGpuPipe.r_post_row_idx offset mismatch");

/* ============================================================================
 * 1. Bounds-Safe Bit Primitives & Warp Collectives
 * ============================================================================ */

SSCM_DEV u64 rd64(const u64* __restrict__ W, u64 nwords, u64 pos) {
    const u64 i = pos >> 6;
    if (i >= nwords) return 0ull;
    const unsigned sh = (unsigned)(pos & 63u);
    const u64 lo = W[i];
    if (sh == 0u) return lo;
    const u64 hi = (i + 1ull < nwords) ? W[i + 1ull] : 0ull;
    return (lo >> sh) | (hi << (64u - sh));
}

SSCM_DEV u64 lowmask(unsigned n) {
    return (n >= 64u) ? ~0ull : ((1ull << n) - 1ull);
}

SSCM_DEV u64 rd(const u64* __restrict__ W, u64 nwords, u64 pos, unsigned n) {
    return n ? (rd64(W, nwords, pos) & lowmask(n)) : 0ull;
}

SSCM_DEV int bw32(u32 x) {
    return x ? (32 - __clz((int)x)) : 0;
}

SSCM_DEV int select32(u32 w, int t) {
    int pos = 0;
#pragma unroll
    for (int sh = 16; sh >= 1; sh >>= 1) {
        const u32 lowp = w & ((1u << sh) - 1u);
        const int c = __popc(lowp);
        if (t >= c) {
            t -= c;
            w >>= sh;
            pos += sh;
        } else {
            w = lowp;
        }
    }
    return pos;
}

SSCM_DEV int sef_l(u32 k, u32 U) {
    if (k == 0u || k >= U) return 0;
    const u32 Z = U - k;
    const int max_l = bw32(Z);
    const int d = max_l - bw32(k);
    const int lo = (d > 1) ? (d - 1) : 0;
    int hi = (d + 1 > 0) ? (d + 1) : 0;
    if (hi >= max_l) hi = max_l - 1;
    int best_l = lo;
    u64 best_cost = ~0ull;
    for (int l = lo; l <= hi; l++) {
        const u64 cost = (u64)k * (u64)(l + 1) + ((u64)Z >> l);
        if (cost < best_cost) {
            best_cost = cost;
            best_l = l;
        }
    }
    if ((u64)k * (u64)max_l < best_cost) best_l = max_l;
    return best_l;
}

SSCM_DEV u64 sef_bits(u32 k, u32 U) {
    if (k == 0u || k >= U) return 0ull;
    const u32 Z = U - k;
    const int l = sef_l(k, U);
    const u32 max_hq = (u32)((u64)Z >> l);
    if (max_hq == 0u) return (u64)k * (u64)l;
    const u32 ncp = (k - 1u) >> 6;
    const u32 pcw = (k > 64u) ? (u32)bw32(max_hq) : 0u;
    return (u64)k * (u64)l + (u64)ncp * (u64)pcw + (u64)k + (u64)max_hq;
}

/* Read `y[a]` (`0 <= a < z`) from `SEF-64(seq, z, U)` in 1-2 word reads via 64-item checkpoints. */
SSCM_DEV u32 sef64_get_y_pre(
    const u64* __restrict__ W, u64 nwords,
    u64 q, u64 cp_pos, u64 hi_pos, u64 hlen,
    u32 Z, int l, u32 max_hq, u32 pcw, u32 a
) {
    const u32 lo_v = l ? (u32)rd(W, nwords, q + (u64)a * (u64)l, (unsigned)l) : 0u;
    if (max_hq == 0u) {
        return (lo_v <= Z) ? lo_v : Z;
    }
    const u32 c_a = a >> 6;
    const u32 a_base = c_a << 6;
    const u32 q_base = (c_a == 0u || pcw == 0u) ? 0u : (u32)rd(W, nwords, cp_pos + (u64)(c_a - 1u) * pcw, pcw);
    if (c_a > 0u && a == a_base) {
        if (q_base > max_hq) return Z;
        const u64 y64 = (((u64)q_base) << l) | (u64)lo_v;
        return (y64 <= (u64)Z) ? (u32)y64 : Z;
    }
    const u64 start_bit = (u64)q_base + (u64)a_base;
    u32 need = a - a_base;
    for (u64 off = start_bit; off < hlen; off += 64ull) {
        const unsigned nb = (hlen - off < 64ull) ? (unsigned)(hlen - off) : 64u;
        const u64 w = rd(W, nwords, hi_pos + off, nb);
        const u32 cnt = (u32)__popcll(w);
        if (need < cnt) {
            const u32 lo32 = (u32)w;
            const u32 c_lo = (u32)__popc(lo32);
            const u32 bit_in_w = (need < c_lo)
                                     ? (u32)select32(lo32, (int)need)
                                     : (32u + (u32)select32((u32)(w >> 32), (int)(need - c_lo)));
            const u64 p = off + (u64)bit_in_w;
            if (p < (u64)a || (p - (u64)a) > (u64)max_hq) return Z;
            const u64 y64 = (((p - (u64)a) << l) | (u64)lo_v);
            return (y64 <= (u64)Z) ? (u32)y64 : Z;
        }
        need -= cnt;
    }
    return Z;
}

SSCM_DEV u32 warp_scan_inc(u32 v, int lane) {
#pragma unroll
    for (int d = 1; d < SSCM_WARP_SIZE; d <<= 1) {
        const u32 up = sscm_shfl_up(v, (unsigned)d);
        if (lane >= d) v += up;
    }
    return v;
}

SSCM_DEV u64 warp_scan_inc64(u64 v, int lane) {
#pragma unroll
    for (int d = 1; d < SSCM_WARP_SIZE; d <<= 1) {
        const u64 up = sscm_shfl_up(v, (unsigned)d);
        if (lane >= d) v += up;
    }
    return v;
}

SSCM_DEV double warp_reduce_sum_f64(double v) {
#pragma unroll
    for (int d = SSCM_WARP_SIZE / 2; d >= 1; d >>= 1) {
        v += sscm_shfl_xor(v, d);
    }
    return v;
}

SSCM_DEV i64 warp_reduce_sum_i64(i64 v) {
#pragma unroll
    for (int d = SSCM_WARP_SIZE / 2; d >= 1; d >>= 1) {
        v += sscm_shfl_xor(v, d);
    }
    return v;
}

/* ============================================================================
 * 2. Unified Layer-1 `SSCMGpuPipe` Value Evaluator
 * ============================================================================ */

SSCM_DEV u64 gpu_f64_to_u64_mod(double v) {
    if (!isfinite(v)) return 0ull;
    double t = trunc(v);
    if (t >= 0.0 && t < 18446744073709551616.0) {
        return (t < 9223372036854775808.0)
            ? (u64)(i64)t
            : ((u64)(i64)(t - 9223372036854775808.0) + 9223372036854775808ull);
    }
    if (t < 0.0 && t >= -9223372036854775808.0) {
        return (u64)(i64)t;
    }
    double rem = fmod(t, 18446744073709551616.0);
    if (rem < 0.0) rem += 18446744073709551616.0;
    if (rem >= 18446744073709551616.0) return 0ull;
    return (rem < 9223372036854775808.0)
        ? (u64)(i64)rem
        : ((u64)(i64)(rem - 9223372036854775808.0) + 9223372036854775808ull);
}

SSCM_DEV double gpu_int_cast_f64(double v, int mode, int keep_tc64) {
    if (mode == 9) return (double)(float)v;
    u64 u = gpu_f64_to_u64_mod(v);
    switch (mode) {
    case 1: return (double)(signed char)(u8)u;
    case 2: return (double)(u8)u;
    case 3: return (double)(short)(u16)u;
    case 4: return (double)(u16)u;
    case 5: return (double)(i32)(u32)u;
    case 6: return (double)(u32)u;
    case 7: return (double)(i64)u;
    default:
        return (keep_tc64 && u >= 9223372036854775808ull) ? (double)(i64)u : (double)u;
    }
}

SSCM_DEV double gpu_finish_vt(i32 vt, double v) {
    if (vt == SSCM_VT_F32) v = (double)(float)v;
    else if (vt == SSCM_VT_BOOL) v = (v != 0.0) ? 1.0 : 0.0;
    else if (vt == SSCM_VT_INT) v = trunc(v);
    return (v == 0.0) ? 0.0 : v;
}

SSCM_DEV u64 gpu_load_u64_le(const u8* p) {
    u64 v;
    memcpy(&v, p, 8);
    return v;
}

SSCM_DEV u32 gpu_load_u32_le(const u8* p) {
    u32 v;
    memcpy(&v, p, 4);
    return v;
}

SSCM_DEV u16 gpu_load_u16_le(const u8* p) {
    u16 v;
    memcpy(&v, p, 2);
    return v;
}

SSCM_DEV u64 gpu_swar_esc_mask(u64 w, unsigned b_sh) {
    if (b_sh == 0u) return w;
    if (b_sh == 1u) return w & (w >> 1) & 0x5555555555555555ULL;
    if (b_sh == 2u) {
        u64 t = w & (w >> 1);
        return t & (t >> 2) & 0x1111111111111111ULL;
    }
    u64 t = w & (w >> 1);
    t &= (t >> 2);
    return t & (t >> 4) & 0x0101010101010101ULL;
}

SSCM_DEV u32 gpu_svec_fixed_get(const u8* base, u64 idx, unsigned k) {
    if (k == 8u) return (u32)base[idx];
    if (k == 16u) return (u32)gpu_load_u16_le(base + (idx << 1));
    u64 pos = idx * (u64)k;
    u32 raw = gpu_load_u32_le(base + (pos >> 3));
    return (raw >> (pos & 7u)) & ((1u << k) - 1u);
}

SSCM_DEV u32 gpu_svec_get(const u8* __restrict__ blob, i64 ro) {
    const u32 n_dict = gpu_load_u32_le(blob + 16u);
    const u8 mode = blob[20u];
    if (mode == 0u) return 0u;
    const u8 b0 = blob[21u];
    const u64 l0_off = gpu_load_u64_le(blob + 40u);
    const u8* l0 = blob + l0_off;
    if (mode == 1u) {
        u32 c = gpu_svec_fixed_get(l0, (u64)ro, b0);
        return (c < n_dict) ? c : 0u;
    }
    const unsigned b0_sh = (b0 == 1u) ? 0u : ((b0 == 2u) ? 1u : ((b0 == 4u) ? 2u : 3u));
    const unsigned w0_sh = 6u - b0_sh;
    const u32 esc0 = (1u << b0) - 1u;
    const u64 wi0 = (u64)ro >> w0_sh;
    const unsigned lane_sh0 = (unsigned)(((u64)ro & ((1ull << w0_sh) - 1ull)) << b0_sh);
    const u64 w0 = gpu_load_u64_le(l0 + (wi0 << 3));
    const u32 v0 = (u32)(w0 >> lane_sh0) & esc0;
    if (v0 < esc0) return (v0 < n_dict) ? v0 : 0u;

    const u8 b1 = blob[22u];
    const u64 n1 = gpu_load_u64_le(blob + 24u);
    const u64 rk0_off = gpu_load_u64_le(blob + 48u);
    const u64 l1_off = gpu_load_u64_le(blob + 56u);
    const u64 rke0 = gpu_load_u64_le(blob + rk0_off + ((wi0 >> 2) << 3));
    const u32 base0 = (u32)rke0 + ((u32)(rke0 >> (32u + ((wi0 & 3ull) << 3))) & 0xFFu);
    const u64 idx1 = (u64)(base0 + (u32)__popcll(gpu_swar_esc_mask(w0, b0_sh) & ((1ull << lane_sh0) - 1ull)));
    if (idx1 >= n1) return 0u;

    const u8* l1 = blob + l1_off;
    if (mode == 2u) {
        u32 c = esc0 + gpu_svec_fixed_get(l1, idx1, b1);
        return (c < n_dict) ? c : 0u;
    }
    const u8 b2 = blob[23u];
    const u64 n2 = gpu_load_u64_le(blob + 32u);
    const unsigned b1_sh = (b1 == 1u) ? 0u : ((b1 == 2u) ? 1u : ((b1 == 4u) ? 2u : 3u));
    const unsigned w1_sh = 6u - b1_sh;
    const u32 esc1 = (1u << b1) - 1u;
    const u64 wi1 = idx1 >> w1_sh;
    const unsigned lane_sh1 = (unsigned)((idx1 & ((1ull << w1_sh) - 1ull)) << b1_sh);
    const u64 w1 = gpu_load_u64_le(l1 + (wi1 << 3));
    const u32 v1 = (u32)(w1 >> lane_sh1) & esc1;
    if (v1 < esc1) {
        u32 c = esc0 + v1;
        return (c < n_dict) ? c : 0u;
    }
    const u64 bw1 = (n1 == 0ull) ? 0ull : ((n1 * (u64)b1 + 63ull) >> 6);
    const u64 rkw1 = (bw1 + 3ull) >> 2;
    const u64 rk1_off = l1_off + bw1 * 8ull;
    const u64 l2_off = rk1_off + rkw1 * 8ull;
    const u64 rke1 = gpu_load_u64_le(blob + rk1_off + ((wi1 >> 2) << 3));
    const u32 base1 = (u32)rke1 + ((u32)(rke1 >> (32u + ((wi1 & 3ull) << 3))) & 0xFFu);
    const u64 idx2 = (u64)(base1 + (u32)__popcll(gpu_swar_esc_mask(w1, b1_sh) & ((1ull << lane_sh1) - 1ull)));
    if (idx2 >= n2) return 0u;
    u32 c = esc0 + esc1 + gpu_svec_fixed_get(blob + l2_off, idx2, b2);
    return (c < n_dict) ? c : 0u;
}

SSCM_DEV double gpu_op_rvec_at(const SSCMGpuPipe* __restrict__ P, i32 i, i64 r_idx) {
    const double* p = reinterpret_cast<const double*>(P->op_vecs[i]);
    const u8 k = P->op_vec_kinds[i];
    if (k == 0u) return p[r_idx];
    const i64* ri = reinterpret_cast<const i64*>(P->op_vec_row_idxs[i]);
    const i64 raw_r = ri ? ri[r_idx] : (r_idx + P->op_vec_row_offs[i]);
    return p[gpu_svec_get(reinterpret_cast<const u8*>(P->op_vec_codes[i]), raw_r)];
}

SSCM_DEV double gpu_rpost_at(const SSCMGpuPipe* __restrict__ P, i64 r_idx) {
    const double* p = reinterpret_cast<const double*>(P->r_post);
    const u8 k = P->r_post_kind;
    if (k == 0u) return p[r_idx];
    const i64* ri = reinterpret_cast<const i64*>(P->r_post_row_idx);
    const i64 raw_r = ri ? ri[r_idx] : (r_idx + P->r_post_row_off);
    return p[gpu_svec_get(reinterpret_cast<const u8*>(P->r_post_codes), raw_r)];
}

SSCM_DEV double gpu_eval_core_only(
    const SSCMGpuPipe* __restrict__ P, i64 r_idx, i32 co, i32 sid, bool has_dup, u32 x
) {
    double v = (double)x;
    const i32 nops = P->nops;
    for (i32 i = 0; i < nops; i++) {
        const i32 code = P->op_codes[i];
        const double a = P->op_args[i];
        const double* vec = reinterpret_cast<const double*>(P->op_vecs[i]);
        switch (code) {
        case SSCM_OP_ROWMUL:
            if (vec) v *= gpu_op_rvec_at(P, i, r_idx);
            break;
        case SSCM_OP_COLMUL:
            if (vec) v *= has_dup ? vec[co] : vec[sid];
            break;
        case SSCM_OP_MUL:
            v *= a;
            break;
        case SSCM_OP_LOG1P:
            v = log1p(v);
            if (a == 2.0) v *= SSCM_INV_LN2;
            else if (a == 10.0) v *= SSCM_INV_LN10;
            break;
        case SSCM_OP_EXPM1:
            if (a == 2.0) v *= SSCM_LN2;
            else if (a == 10.0) v *= SSCM_LN10;
            v = expm1(v);
            break;
        case SSCM_OP_SQRT:
            v = sqrt(v);
            break;
        case SSCM_OP_ASINH:
            v = asinh(v);
            break;
        case SSCM_OP_POW:
            v = pow(v, a);
            break;
        case SSCM_OP_CLIP: {
            const double hi = P->op_args2[i];
            if (v < a) v = a;
            if (v > hi) v = hi;
            break;
        }
        case SSCM_OP_GT: {
            const double thr = vec ? gpu_op_rvec_at(P, i, r_idx) : a;
            v = (v > thr) ? 1.0 : 0.0;
            break;
        }
        case SSCM_OP_ABS:
            v = fabs(v);
            break;
        case SSCM_OP_SIGN:
            v = (v > 0.0) ? 1.0 : ((v < 0.0) ? -1.0 : 0.0);
            break;
        case SSCM_OP_FLOOR:
            v = floor(v);
            break;
        case SSCM_OP_CEIL:
            v = ceil(v);
            break;
        case SSCM_OP_RINT:
            v = rint(v);
            break;
        case SSCM_OP_TRUNC:
            v = trunc(v);
            break;
        case SSCM_OP_BOOL:
            v = (v != 0.0) ? 1.0 : 0.0;
            break;
        case SSCM_OP_INT_CAST: {
            const int tc64 = (i + 1 == nops && P->r_post == 0ull && P->c_post_st == 0ull && P->vt == SSCM_VT_INT);
            v = gpu_int_cast_f64(v, (int)a, tc64);
            break;
        }
        default:
            break;
        }
    }
    return v;
}

SSCM_DEV double gpu_eval_row_scalar(const SSCMGpuPipe* __restrict__ P, i64 r_idx, u32 x) {
    double v = gpu_eval_core_only(P, r_idx, 0, 0, false, x);
    if (P->r_post) {
        v *= gpu_rpost_at(P, r_idx);
    }
    if (!P->c_post_st) {
        v = gpu_finish_vt(P->vt, v);
    }
    return v;
}

SSCM_DEV double gpu_eval_entry(
    const SSCMGpuPipe* __restrict__ P, const double* __restrict__ sh_lut,
    i64 r_idx, i32 co, i32 sid, bool has_dup, u32 x
) {
    if (!P || P->eval_mode == SSCM_EVAL_RAW) {
        return (double)x;
    }
    if (P->eval_mode == SSCM_EVAL_LUT) {
        double v = (x < 64u) ? sh_lut[x] : gpu_eval_row_scalar(P, r_idx, x);
        if (P->c_post_st) {
            const double* cp = reinterpret_cast<const double*>(P->c_post_st);
            const double cm = has_dup ? cp[co] : cp[sid];
            v = gpu_finish_vt(P->vt, v * cm);
        }
        return v;
    }
    double v = gpu_eval_core_only(P, r_idx, co, sid, has_dup, x);
    if (P->r_post) {
        v *= gpu_rpost_at(P, r_idx);
    }
    if (P->c_post_st) {
        const double* cp = reinterpret_cast<const double*>(P->c_post_st);
        v *= has_dup ? cp[co] : cp[sid];
    }
    return gpu_finish_vt(P->vt, v);
}

/* ============================================================================
 * 3. Hardened Grid-Row Record Header & 64-Entry Sub-Chunk Decoder
 * ============================================================================ */

template <int NWARPS>
struct SSCMShared {
    u64    tile_pos[64];
    u32    tile_nnz[64];
    u32    elem_off[65];
    u32    chunk_off[65];
    u8     dtag[64];
    u8     active_tiles[64];
    u32    n_act;
    double lut[64];
    u32    ovf_v[NWARPS][64]; /* 64 u32 = 2,048 bits per warp */
};

SSCM_DEV bool sscm_row_bounds(
    const u64* __restrict__ rg_base,
    const void* __restrict__ rec_off,
    const i32* __restrict__ stored_of_row,
    i32 n_store_rows, i32 row,
    u64 nwords, u64& b0, u64& b1, i32* err_out
) {
    if (row < 0 || row >= n_store_rows) {
        if (err_out) atomicExch(err_out, SSCM_GPU_ERR_ROW_OOB);
        b0 = 0ull;
        b1 = 0ull;
        return false;
    }
    const i32 st_row = stored_of_row ? stored_of_row[row] : row;
    if (st_row < 0 || st_row >= n_store_rows) {
        if (err_out) atomicExch(err_out, SSCM_GPU_ERR_CORRUPT);
        b0 = 0ull;
        b1 = 0ull;
        return false;
    }
    if (rg_base != nullptr) {
        const u32* rel = reinterpret_cast<const u32*>(rec_off);
        b0 = rg_base[st_row >> SSCM_GPU_RG_SHIFT] + (u64)rel[st_row];
        b1 = rg_base[(st_row + 1) >> SSCM_GPU_RG_SHIFT] + (u64)rel[st_row + 1];
    } else {
        const u64* rbo = reinterpret_cast<const u64*>(rec_off);
        b0 = rbo[st_row];
        b1 = rbo[st_row + 1];
    }
    if (b1 < b0 || b1 > nwords * 8ull) {
        if (err_out) atomicExch(err_out, SSCM_GPU_ERR_CORRUPT);
        b0 = 0ull;
        b1 = 0ull;
        return false;
    }
    return true;
}

template <int NWARPS>
SSCM_DEV void sscm_warp0_parse_grid_row(
    SSCMShared<NWARPS>& sh,
    const u64* __restrict__ W, u64 nwords,
    const u64* __restrict__ rg_base, const void* __restrict__ rec_off,
    const i32* __restrict__ stored_of_row,
    const u8* __restrict__ wm_arr, const u8* __restrict__ wl_arr,
    const i32* __restrict__ col_cuts,
    i32 n_store_rows, i32 grid_cols,
    i32 row, i64 r_idx, const i32* __restrict__ tile_keep,
    const SSCMGpuPipe* __restrict__ pipe, i32* err_out, int lane
) {
    if (pipe && pipe->eval_mode == SSCM_EVAL_LUT) {
        sh.lut[lane] = (lane == 0) ? 0.0 : gpu_eval_row_scalar(pipe, r_idx, (u32)lane);
#if SSCM_WARP_SIZE == 32
        sh.lut[lane + 32] = gpu_eval_row_scalar(pipe, r_idx, (u32)(lane + 32));
#endif
    }

    if (grid_cols <= 0 || grid_cols > 64) {
        if (lane == 0) {
            sh.elem_off[0] = 0u;
            if (grid_cols >= 0 && grid_cols <= 64) sh.elem_off[grid_cols] = 0u;
            sh.chunk_off[0] = 0u;
            sh.n_act = 0u;
            if (grid_cols > 64 || grid_cols < 0) {
                if (err_out) atomicExch(err_out, SSCM_GPU_ERR_CORRUPT);
            }
        }
        return;
    }

    u64 b0 = 0ull, b1 = 0ull;
    const bool row_ok = sscm_row_bounds(rg_base, rec_off, stored_of_row, n_store_rows, row, nwords, b0, b1, err_out);
    if (!row_ok || b0 == b1) {
        if (lane == 0) {
            sh.elem_off[grid_cols] = 0u;
            sh.chunk_off[0] = 0u;
            sh.n_act = 0u;
        }
        return;
    }

    const u64 rec = b0 * 8ull;
    const u64 rec_end = b1 * 8ull;
    const u64 tmask = rd(W, nwords, rec, (unsigned)grid_cols);
    const u32 n_act_tags = (u32)__popcll(tmask);
    const u64 tag_bits = n_act_tags ? rd(W, nwords, rec + (u64)grid_cols, n_act_tags) : 0ull;
    const u64 tab_base = rec + (u64)grid_cols + (u64)n_act_tags;

    const int s0 = lane;
    const bool p0 = (s0 < grid_cols) && (((tmask >> s0) & 1ull) != 0ull);
    const u32 eb0 = p0 ? ((u32)wm_arr[s0] + (u32)wl_arr[s0]) : 0u;
    const u32 inc_eb0 = warp_scan_inc(eb0, lane);
    const u32 tab_off0 = inc_eb0 - eb0;
    const u32 tot_eb0 = sscm_shfl(inc_eb0, SSCM_WARP_SIZE - 1);

#if SSCM_WARP_SIZE == 32
    const int s1 = lane + 32;
    const bool p1 = (s1 < grid_cols) && (((tmask >> s1) & 1ull) != 0ull);
    const u32 eb1 = p1 ? ((u32)wm_arr[s1] + (u32)wl_arr[s1]) : 0u;
    const u32 inc_eb1 = warp_scan_inc(eb1, lane);
    const u32 tab_off1 = tot_eb0 + inc_eb1 - eb1;
    const u32 tot_tab = tot_eb0 + sscm_shfl(inc_eb1, 31);
#else
    const u32 tot_tab = tot_eb0;
#endif

    const u64 pay_base = tab_base + (u64)tot_tab;

    u32 m0 = 0u, L0 = 0u;
    u8 dt0 = 0u;
    bool bad = false;
    if (p0) {
        const u32 wm = wm_arr[s0], wl = wl_arr[s0];
        if (wm > 32u || wl < 1u || wl > 32u) {
            bad = true;
        } else {
            const u64 pbit = tab_base + (u64)tab_off0;
            m0 = (wm ? (u32)rd(W, nwords, pbit, wm) : 0u) + 1u;
            L0 = (u32)rd(W, nwords, pbit + wm, wl);
            const u32 U0 = (u32)(col_cuts[s0 + 1] - col_cuts[s0]);
            if (m0 > U0) bad = true;
            const u32 tbit = (u32)((tag_bits >> __popcll(tmask & lowmask((unsigned)s0))) & 1ull);
            dt0 = (u8)(tbit + (tbit & (u32)(2ull * (u64)m0 > (u64)U0)));
        }
    }
    const u64 inc_L0 = warp_scan_inc64((u64)L0, lane);
    const u32 inc_m0 = warp_scan_inc(m0, lane);
    const bool kp0 = p0 && (tile_keep == nullptr || tile_keep[s0] != 0);
    const u32 chk0 = kp0 ? ((m0 + 63u) >> 6) : 0u;
    const u32 inc_chk0 = warp_scan_inc(chk0, lane);
    const sscm_lane_mask_t act_mask0 = sscm_ballot(kp0);
    const u32 act_idx0 = sscm_mask_popc(act_mask0 & sscm_lane_lt_mask(lane));
    const u32 n_act0 = sscm_mask_popc(act_mask0);

    if (s0 < grid_cols) {
        sh.tile_pos[s0] = pay_base + (inc_L0 - (u64)L0);
        sh.tile_nnz[s0] = m0;
        sh.elem_off[s0] = inc_m0 - m0;
        sh.dtag[s0] = dt0;
        if (kp0) {
            sh.active_tiles[act_idx0] = (u8)s0;
            sh.chunk_off[act_idx0] = inc_chk0 - chk0;
        }
    }
    u64 tot_L = sscm_shfl(inc_L0, SSCM_WARP_SIZE - 1);
    u32 tot_m = sscm_shfl(inc_m0, SSCM_WARP_SIZE - 1);
    u32 tot_chk = sscm_shfl(inc_chk0, SSCM_WARP_SIZE - 1);
    u32 n_act = n_act0;

#if SSCM_WARP_SIZE == 32
    if (grid_cols > 32) {
        u32 m1 = 0u, L1 = 0u;
        u8 dt1 = 0u;
        if (p1) {
            const u32 wm = wm_arr[s1], wl = wl_arr[s1];
            if (wm > 32u || wl < 1u || wl > 32u) {
                bad = true;
            } else {
                const u64 pbit = tab_base + (u64)tab_off1;
                m1 = (wm ? (u32)rd(W, nwords, pbit, wm) : 0u) + 1u;
                L1 = (u32)rd(W, nwords, pbit + wm, wl);
                const u32 U1 = (u32)(col_cuts[s1 + 1] - col_cuts[s1]);
                if (m1 > U1) bad = true;
                const u32 tbit = (u32)((tag_bits >> __popcll(tmask & lowmask((unsigned)s1))) & 1ull);
                dt1 = (u8)(tbit + (tbit & (u32)(2ull * (u64)m1 > (u64)U1)));
            }
        }
        const u64 inc_L1 = warp_scan_inc64((u64)L1, lane);
        const u32 inc_m1 = warp_scan_inc(m1, lane);
        const bool kp1 = p1 && (tile_keep == nullptr || tile_keep[s1] != 0);
        const u32 chk1 = kp1 ? ((m1 + 63u) >> 6) : 0u;
        const u32 inc_chk1 = warp_scan_inc(chk1, lane);
        const sscm_lane_mask_t act_mask1 = sscm_ballot(kp1);
        const u32 act_idx1 = n_act0 + sscm_mask_popc(act_mask1 & sscm_lane_lt_mask(lane));
        const u32 n_act1 = sscm_mask_popc(act_mask1);

        if (s1 < grid_cols) {
            sh.tile_pos[s1] = pay_base + tot_L + (inc_L1 - (u64)L1);
            sh.tile_nnz[s1] = m1;
            sh.elem_off[s1] = tot_m + inc_m1 - m1;
            sh.dtag[s1] = dt1;
            if (kp1) {
                sh.active_tiles[act_idx1] = (u8)s1;
                sh.chunk_off[act_idx1] = tot_chk + inc_chk1 - chk1;
            }
        }
        tot_L += sscm_shfl(inc_L1, 31);
        tot_m += sscm_shfl(inc_m1, 31);
        tot_chk += sscm_shfl(inc_chk1, 31);
        n_act += n_act1;
    }
#endif

    if (pay_base > rec_end || tot_L > (rec_end - pay_base)) {
        bad = true;
    }
    const bool any_bad = (sscm_ballot(bad) != 0);
    if (lane == 0) {
        if (any_bad) {
            sh.elem_off[grid_cols] = 0u;
            sh.chunk_off[0] = 0u;
            sh.n_act = 0u;
            if (err_out) atomicExch(err_out, SSCM_GPU_ERR_CORRUPT);
        } else {
            sh.elem_off[grid_cols] = tot_m;
            sh.chunk_off[n_act] = tot_chk;
            sh.n_act = n_act;
        }
    }
}

SSCM_DEV void sscm_decode_subchunk(
    const u64* __restrict__ W, u64 nwords, u64 q, u32 U, u32 m, u8 dtag, u32 c, int lane,
    volatile u32* sv, i32* err_out,
    u32& id0, u32& id1, u32& v0, u32& v1, u32& e_out
) {
    if (m == 0u || U == 0u || m > U) {
        if (err_out && m > U) atomicExch(err_out, SSCM_GPU_ERR_CORRUPT);
        e_out = 0u;
        id0 = 0u; id1 = 0u; v0 = 0u; v1 = 0u;
        return;
    }

    const u32 o = c * 64u;
    const u32 e = (m - o < 64u) ? (m - o) : 64u;
    e_out = e;
    const u32 ncp = (m - 1u) >> 6;

    u64 vpos = q;
    id0 = 0u;
    id1 = 0u;

    if (dtag == 2u) {
        /* Absent Strict-EF-64 (`SSCM_TAG_ABSEF64`, `2 * m > U`): `0` bits when `m == U`, else
           `ncp` present checkpoints + `SEF-64(abs_ids, z, U)` decoded in pure registers! */
        const u32 z = U - m;
        if (z == 0u) {
            id0 = o + (u32)lane;
#if SSCM_ITEMS_PER_LANE == 2
            id1 = o + (u32)lane + 32u;
#endif
            vpos = q;
        } else {
            const u32 pcw_p = (m > 64u) ? (u32)bw32(U - 1u) : 0u;
            const u32 g_lo = (c == 0u || pcw_p == 0u) ? 0u : (u32)rd(W, nwords, q + (u64)(c - 1u) * pcw_p, pcw_p);
            const u32 g_hi = (c < ncp && pcw_p > 0u) ? (u32)rd(W, nwords, q + (u64)c * pcw_p, pcw_p) : U;
            const u32 o_end = (c < ncp) ? (o + 64u) : m;
            if ((c > 0u && g_lo < o) || g_hi < o_end || g_hi > U) {
                if (err_out && lane == 0) atomicExch(err_out, SSCM_GPU_ERR_CORRUPT);
                e_out = 0u;
                return;
            }
            const u32 a_lo = (c == 0u) ? 0u : (g_lo - o);
            const u32 a_hi = (c < ncp) ? (g_hi - o_end) : z;
            if (a_lo > a_hi || a_hi > z) {
                if (err_out && lane == 0) atomicExch(err_out, SSCM_GPU_ERR_CORRUPT);
                e_out = 0u;
                return;
            }
            const u64 ef_pos = q + (u64)ncp * pcw_p;
            vpos = ef_pos + sef_bits(z, U);
            if (a_lo == a_hi) {
                id0 = o + (u32)lane + a_lo;
#if SSCM_ITEMS_PER_LANE == 2
                id1 = o + (u32)lane + 32u + a_lo;
#endif
            } else {
                const int l_a = sef_l(z, U);
                const u32 max_hq_a = (u32)((u64)m >> l_a);
                const u32 ncp_a = (z - 1u) >> 6;
                const u32 pcw_a = (z > 64u && max_hq_a > 0u) ? (u32)bw32(max_hq_a) : 0u;
                const u64 cp_a = ef_pos + (u64)z * (u64)l_a;
                const u64 hi_a = cp_a + (u64)ncp_a * pcw_a;
                const u64 hlen_a = (max_hq_a > 0u) ? ((u64)z + (u64)max_hq_a) : 0ull;
                if ((u32)lane < e) {
                    const u32 r0 = o + (u32)lane;
                    u32 lo = a_lo, hi = a_hi;
                    while (lo < hi) {
                        const u32 mid = (lo + hi) >> 1;
                        if (sef64_get_y_pre(W, nwords, ef_pos, cp_a, hi_a, hlen_a, m, l_a, max_hq_a, pcw_a, mid) <= r0) {
                            lo = mid + 1u;
                        } else {
                            hi = mid;
                        }
                    }
                    id0 = r0 + lo;
                }
#if SSCM_ITEMS_PER_LANE == 2
                if ((u32)lane + 32u < e) {
                    const u32 r1 = o + (u32)lane + 32u;
                    u32 lo = a_lo, hi = a_hi;
                    while (lo < hi) {
                        const u32 mid = (lo + hi) >> 1;
                        if (sef64_get_y_pre(W, nwords, ef_pos, cp_a, hi_a, hlen_a, m, l_a, max_hq_a, pcw_a, mid) <= r1) {
                            lo = mid + 1u;
                        } else {
                            hi = mid;
                        }
                    }
                    id1 = r1 + lo;
                }
#endif
            }
        }
    } else if (dtag == 1u) {
        /* Present Strict-EF-64 (`SSCM_TAG_SEF64`, `2 * m <= U`): `y[i] = ids[i] - i` in `[0, U - m]` */
        if (m == U) {
            id0 = o + (u32)lane;
#if SSCM_ITEMS_PER_LANE == 2
            id1 = o + (u32)lane + 32u;
#endif
            vpos = q;
        } else {
            const u32 Z = U - m;
            const u32 l = (u32)sef_l(m, U);
            const u32 max_hq = (u32)((u64)Z >> l);
            const u64 lo_pos = q;
            const u64 cpos = lo_pos + (u64)m * l;
            if (max_hq == 0u) {
                vpos = cpos;
                if ((u32)lane < e) {
                    const u32 el0 = o + (u32)lane;
                    u32 y0 = l ? (u32)rd(W, nwords, lo_pos + (u64)el0 * l, l) : 0u;
                    if (y0 > Z) y0 = Z;
                    id0 = y0 + el0;
                }
#if SSCM_ITEMS_PER_LANE == 2
                if ((u32)lane + 32u < e) {
                    const u32 el1 = o + (u32)lane + 32u;
                    u32 y1 = l ? (u32)rd(W, nwords, lo_pos + (u64)el1 * l, l) : 0u;
                    if (y1 > Z) y1 = Z;
                    id1 = y1 + el1;
                }
#endif
            } else {
                const u64 hlen = (u64)m + (u64)max_hq;
                const u32 pcw = (m > 64u) ? (u32)bw32(max_hq) : 0u;
                const u64 hi_pos = cpos + (u64)ncp * pcw;
                vpos = hi_pos + hlen;
                const u32 q_base = (c == 0u || pcw == 0u) ? 0u : (u32)rd(W, nwords, cpos + (u64)(c - 1u) * pcw, pcw);
                u64 cur = ((u64)q_base + (u64)o <= hlen) ? ((u64)q_base + (u64)o) : hlen;
                u64 pos0 = 0ull, pos1 = 0ull;
                (void)pos1;
                u32 seen = 0u;
                while (seen < e && cur < hlen) {
                    const u64 b = cur + (u64)lane * 32ull;
                    const u32 w = (b < hlen) ? (u32)rd(W, nwords, hi_pos + b, (hlen - b < 32ull) ? (unsigned)(hlen - b) : 32u) : 0u;
                    const u32 cnt = (u32)__popc(w);
                    const u32 inc = warp_scan_inc(cnt, lane);
                    const u32 tot = sscm_shfl(inc, SSCM_WARP_SIZE - 1);
                    if (tot > 0u) {
#pragma unroll
                        for (int h = 0; h < SSCM_ITEMS_PER_LANE; h++) {
                            const u32 idx = (u32)lane + (u32)(SSCM_WARP_SIZE * h);
                            const bool take = (idx < e) && (idx >= seen) && (idx < seen + tot);
                            const u32 target = take ? (idx - seen) : 0u;
                            int src = 0;
#pragma unroll
                            for (int step = SSCM_WARP_SIZE / 2; step >= 1; step >>= 1) {
                                const u32 probe = sscm_shfl(inc, src + step - 1);
                                if (take && probe <= target) src += step;
                            }
                            const u32 prev = sscm_shfl(inc, src > 0 ? src - 1 : 0);
                            const u32 sw = sscm_shfl(w, src);
                            if (take) {
                                const u32 p_prev = src > 0 ? prev : 0u;
                                const u64 bitpos = cur + (u64)src * 32ull + (u64)select32(sw, (int)(target - p_prev));
                                if (h == 0) pos0 = bitpos;
                                else pos1 = bitpos;
                            }
                        }
                        seen += tot;
                    }
                    cur += (u64)SSCM_WARP_SIZE * 32ull;
                }
                if ((u32)lane < e) {
                    const u32 el0 = o + (u32)lane;
                    const u32 lo0 = l ? (u32)rd(W, nwords, lo_pos + (u64)el0 * l, l) : 0u;
                    const u64 y0 = (pos0 >= (u64)el0 && (pos0 - (u64)el0) <= (u64)max_hq)
                                       ? (((pos0 - (u64)el0) << l) | (u64)lo0)
                                       : (u64)Z;
                    id0 = ((y0 <= (u64)Z) ? (u32)y0 : Z) + el0;
                }
#if SSCM_ITEMS_PER_LANE == 2
                if ((u32)lane + 32u < e) {
                    const u32 el1 = o + (u32)lane + 32u;
                    const u32 lo1 = l ? (u32)rd(W, nwords, lo_pos + (u64)el1 * l, l) : 0u;
                    const u64 y1 = (pos1 >= (u64)el1 && (pos1 - (u64)el1) <= (u64)max_hq)
                                       ? (((pos1 - (u64)el1) << l) | (u64)lo1)
                                       : (u64)Z;
                    id1 = ((y1 <= (u64)Z) ? (u32)y1 : Z) + el1;
                }
#endif
            }
        }
    } else {
        /* Bitmap-64 (`SSCM_TAG_BITMAP64`, `dtag == 0`) */
        const bool has_pchk = (m > 64u) && (U > 1024u);
        const u32 pcw = has_pchk ? (u32)bw32(U - 1u) : 0u;
        const u64 bpos = q + (u64)ncp * pcw;
        vpos = bpos + U;
        u32 cur = 0u, skip_ones = o;
        if (has_pchk) {
            cur = (c == 0u) ? 0u : (u32)rd(W, nwords, q + (u64)(c - 1u) * pcw, pcw);
            if (cur > U) cur = U;
            skip_ones = 0u;
        }
        u32 pos0 = 0u, pos1 = 0u, seen = 0u;
        (void)pos1;
        const u32 need_end = skip_ones + e;
        while (seen < need_end && cur < U) {
            const u32 b = cur + (u32)lane * 32u;
            const u32 w = (b < U) ? (u32)rd(W, nwords, bpos + b, (U - b < 32u) ? (U - b) : 32u) : 0u;
            const u32 cnt = (u32)__popc(w);
            const u32 inc = warp_scan_inc(cnt, lane);
            const u32 tot = sscm_shfl(inc, SSCM_WARP_SIZE - 1);
            if (tot > 0u) {
#pragma unroll
                for (int h = 0; h < SSCM_ITEMS_PER_LANE; h++) {
                    const u32 idx = (u32)lane + (u32)(SSCM_WARP_SIZE * h);
                    const u32 want = skip_ones + idx;
                    const bool take = (idx < e) && (want >= seen) && (want < seen + tot);
                    const u32 target = take ? (want - seen) : 0u;
                    int src = 0;
#pragma unroll
                    for (int step = SSCM_WARP_SIZE / 2; step >= 1; step >>= 1) {
                        const u32 probe = sscm_shfl(inc, src + step - 1);
                        if (take && probe <= target) src += step;
                    }
                    const u32 prev = sscm_shfl(inc, src > 0 ? src - 1 : 0);
                    const u32 sw = sscm_shfl(w, src);
                    if (take) {
                        const u32 p_prev = src > 0 ? prev : 0u;
                        const u32 bitpos = cur + (u32)src * 32u + (u32)select32(sw, (int)(target - p_prev));
                        if (h == 0) pos0 = bitpos;
                        else pos1 = bitpos;
                    }
                }
                seen += tot;
            }
            cur += (u32)SSCM_WARP_SIZE * 32u;
        }
        id0 = (pos0 < U) ? pos0 : (U - 1u);
#if SSCM_ITEMS_PER_LANE == 2
        id1 = (pos1 < U) ? pos1 : (U - 1u);
#endif
    }

    /* Value block decode (`k in 0..22` bit-planes + `<= 2` unary planes + sparse/dense-mask overflow) */
    v0 = 1u;
    v1 = 1u;
    const u32 vhdr = (u32)rd(W, nwords, vpos, 7u);
    if ((vhdr & 1u) == 0u) {
        const u32 k_hdr = (vhdr >> 1) & 7u;
        const u32 np_u = (vhdr >> 4) & 3u;
        if (np_u > 2u) {
            if (err_out && lane == 0) atomicExch(err_out, SSCM_GPU_ERR_CORRUPT);
            return;
        }
        const bool has_ovf = ((vhdr >> 6) & 1u) != 0u;
        const u32 k = (k_hdr == 7u) ? (7u + (u32)rd(W, nwords, vpos + 7ull, 4u)) : k_hdr;
        const u64 rpos = vpos + ((k_hdr == 7u) ? 11ull : 7ull);

        const u64 my_rem = ((u32)lane < k) ? rd(W, nwords, rpos + (u64)lane * m + o, e) : 0ull;
        u32 r0 = 0u, r1 = 0u;
        (void)r1;
        for (u32 b = 0u; b < k; b++) {
            const u64 rw = sscm_shfl(my_rem, (int)b);
            r0 |= ((u32)(rw >> lane) & 1u) << b;
#if SSCM_ITEMS_PER_LANE == 2
            r1 |= ((u32)(rw >> (lane + 32)) & 1u) << b;
#endif
        }

        const u64 qpos = rpos + (u64)k * m;
        u32 q0 = 0u, q1 = 0u;
        (void)q1;
        u64 opos = qpos;
        const u32 idx_w = (m > 1u) ? (u32)bw32(m - 1u) : 0u;

        if (np_u == 1u) {
            const u64 E1 = rd(W, nwords, qpos + o, e);
            q0 = (u32)((E1 >> lane) & 1ull);
#if SSCM_ITEMS_PER_LANE == 2
            q1 = (u32)((E1 >> (lane + 32)) & 1ull);
#endif
            opos = qpos + m;
        } else if (np_u == 2u) {
            u32 q1_cnt = (idx_w ? (u32)rd(W, nwords, qpos, idx_w) : 0u) + 1u;
            if (q1_cnt > m) {
                q1_cnt = m;
                if (err_out && lane == 0) atomicExch(err_out, SSCM_GPU_ERR_CORRUPT);
            }
            const u64 q1pos = qpos + idx_w;
            const u64 E1 = rd(W, nwords, q1pos + o, e);
            const u32 qcw = (m > 64u) ? (u32)bw32(q1_cnt) : 0u;
            const u64 q2chk = q1pos + m;
            const u64 q2pos = q2chk + (u64)ncp * qcw;
            const u32 rk = (c == 0u || qcw == 0u) ? 0u : (u32)rd(W, nwords, q2chk + (u64)(c - 1u) * qcw, qcw);
            const u32 n1 = (u32)__popcll(E1);
            const u64 X2 = n1 ? rd(W, nwords, q2pos + rk, n1) : 0ull;
            const u32 b0 = (u32)((E1 >> lane) & 1ull);
            q0 = b0 ? (1u + (u32)((X2 >> __popcll(E1 & ((1ull << lane) - 1ull))) & 1ull)) : 0u;
#if SSCM_ITEMS_PER_LANE == 2
            const u32 b1 = (u32)((E1 >> (lane + 32)) & 1ull);
            q1 = b1 ? (1u + (u32)((X2 >> __popcll(E1 & ((1ull << (lane + 32)) - 1ull))) & 1ull)) : 0u;
#endif
            opos = q2pos + q1_cnt;
        }
        v0 = 1u + r0 + (q0 << k);
#if SSCM_ITEMS_PER_LANE == 2
        v1 = 1u + r1 + (q1 << k);
#endif

        if (has_ovf) {
            const u32 ovf_mode = (u32)rd(W, nwords, opos, 1u);
            u32 n_ovf = (idx_w ? (u32)rd(W, nwords, opos + 1ull, idx_w) : 0u) + 1u;
            if (n_ovf > m) {
                n_ovf = m;
                if (err_out && lane == 0) atomicExch(err_out, SSCM_GPU_ERR_CORRUPT);
            }
            const u32 vw_code = (u32)rd(W, nwords, opos + 1ull + idx_w, 5u);
            const u32 val_w = (vw_code == 31u) ? 32u : vw_code;
            const u64 pbase = opos + 1ull + idx_w + 5ull;
            const u32 vmax_base = (u32)((u64)(np_u + 1u) << k);

            if (ovf_mode == 1u) {
                const u64 M_ov = rd(W, nwords, pbase + o, e);
                if (M_ov != 0ull) {
                    const u32 ovf_cw = (m > 64u) ? (u32)bw32(n_ovf) : 0u;
                    const u64 ovf_chk = pbase + m;
                    const u64 ovf_vals = ovf_chk + (u64)ncp * ovf_cw;
                    const u32 ov_rk = (c == 0u || ovf_cw == 0u)
                                          ? 0u
                                          : (u32)rd(W, nwords, ovf_chk + (u64)(c - 1u) * ovf_cw, ovf_cw);
                    if ((M_ov >> lane) & 1ull) {
                        const u32 idx0 = ov_rk + (u32)__popcll(M_ov & ((1ull << lane) - 1ull));
                        const u32 ex0 = (val_w && idx0 < n_ovf)
                                            ? (u32)rd(W, nwords, ovf_vals + (u64)idx0 * val_w, val_w)
                                            : 0u;
                        const u64 v64_0 = (u64)vmax_base + 1ull + (u64)ex0;
                        v0 = (v64_0 <= 0xffffffffull) ? (u32)v64_0 : 0xffffffffu;
                    }
#if SSCM_ITEMS_PER_LANE == 2
                    if ((M_ov >> (lane + 32)) & 1ull) {
                        const u32 idx1 = ov_rk + (u32)__popcll(M_ov & ((1ull << (lane + 32)) - 1ull));
                        const u32 ex1 = (val_w && idx1 < n_ovf)
                                            ? (u32)rd(W, nwords, ovf_vals + (u64)idx1 * val_w, val_w)
                                            : 0u;
                        const u64 v64_1 = (u64)vmax_base + 1ull + (u64)ex1;
                        v1 = (v64_1 <= 0xffffffffull) ? (u32)v64_1 : 0xffffffffu;
                    }
#endif
                }
            } else {
                const u32 pe = idx_w + val_w;
                u32 p0 = 0u;
                if (n_ovf > (u32)SSCM_WARP_SIZE && c > 0u) {
                    if (lane == 0) {
                        u32 lo_p = 0u, hi_p = n_ovf;
                        while (lo_p < hi_p) {
                            const u32 mid = (lo_p + hi_p) >> 1;
                            const u32 mid_idx = idx_w ? (u32)rd(W, nwords, pbase + (u64)mid * pe, idx_w) : 0u;
                            if (mid_idx < o) lo_p = mid + 1u;
                            else hi_p = mid;
                        }
                        p0 = lo_p;
                    }
                    p0 = sscm_shfl(p0, 0);
                }

                const u32 pi = p0 + (u32)lane;
                const u64 raw_p = (pi < n_ovf && pe > 0u) ? rd(W, nwords, pbase + (u64)pi * pe, pe) : 0ull;
                const u32 p_idx = (pi < n_ovf) ? (idx_w ? (u32)(raw_p & lowmask(idx_w)) : 0u) : SSCM_SENT_U32;
                const bool hit = (p_idx >= o) && (p_idx < o + e);
                if (sscm_ballot(hit) != 0) {
                    sv[lane] = v0;
#if SSCM_ITEMS_PER_LANE == 2
                    sv[lane + 32] = v1;
#endif
                    __threadfence_block();
                    sscm_syncwarp();
                    if (hit) {
                        const u32 extra = val_w ? (u32)((raw_p >> idx_w) & lowmask(val_w)) : 0u;
                        const u64 v64_p = (u64)vmax_base + 1ull + (u64)extra;
                        sv[p_idx - o] = (v64_p <= 0xffffffffull) ? (u32)v64_p : 0xffffffffu;
                    }
                    u32 last_idx = sscm_shfl(p_idx, SSCM_WARP_SIZE - 1);
                    u32 cur_p = p0 + (u32)SSCM_WARP_SIZE;
                    while (cur_p < n_ovf && last_idx < o + e) {
                        const u32 pi2 = cur_p + (u32)lane;
                        const u64 rp2 = (pi2 < n_ovf && pe > 0u) ? rd(W, nwords, pbase + (u64)pi2 * pe, pe) : 0ull;
                        const u32 px2 = (pi2 < n_ovf) ? (idx_w ? (u32)(rp2 & lowmask(idx_w)) : 0u) : SSCM_SENT_U32;
                        if (px2 >= o && px2 < o + e) {
                            const u32 ex2 = val_w ? (u32)((rp2 >> idx_w) & lowmask(val_w)) : 0u;
                            const u64 v64_p2 = (u64)vmax_base + 1ull + (u64)ex2;
                            sv[px2 - o] = (v64_p2 <= 0xffffffffull) ? (u32)v64_p2 : 0xffffffffu;
                        }
                        last_idx = sscm_shfl(px2, SSCM_WARP_SIZE - 1);
                        cur_p += (u32)SSCM_WARP_SIZE;
                    }
                    __threadfence_block();
                    sscm_syncwarp();
                    v0 = sv[lane];
#if SSCM_ITEMS_PER_LANE == 2
                    v1 = sv[lane + 32];
#endif
                    sscm_syncwarp();
                }
            }
        }
    }
}

template <int NWARPS>
SSCM_DEV void sscm_locate_and_decode_subchunk(
    SSCMShared<NWARPS>& sh,
    const u64* __restrict__ W, u64 nwords,
    const i32* __restrict__ col_cuts,
    u32 n_act, u32 cid, int wid, int lane, i32* err_out,
    int& s_out, u32& c_out, i32& lo_col_out,
    u32& id0, u32& id1, u32& v0, u32& v1, u32& e_out
) {
    u32 lo_k = 0u, hi_k = n_act;
    while (lo_k + 1u < hi_k) {
        const u32 mid = (lo_k + hi_k) >> 1;
        if (sh.chunk_off[mid] <= cid) lo_k = mid;
        else hi_k = mid;
    }
    const int s = (int)sh.active_tiles[lo_k];
    const u32 c = cid - sh.chunk_off[lo_k];
    const i32 lo_col = col_cuts[s];
    const u32 U = (u32)(col_cuts[s + 1] - lo_col);
    const u32 m = sh.tile_nnz[s];
    s_out = s;
    c_out = c;
    lo_col_out = lo_col;
    sscm_decode_subchunk(W, nwords, sh.tile_pos[s], U, m, sh.dtag[s], c, lane, sh.ovf_v[wid], err_out,
                         id0, id1, v0, v1, e_out);
}

template <int NWARPS>
SSCM_DEV void sscm_locate_and_decode_subchunk(
    SSCMShared<NWARPS>& sh,
    const u64* __restrict__ W, u64 nwords,
    const i32* __restrict__ col_cuts,
    u32 n_act, u32 cid, int wid, int lane, i32* err_out,
    i32& lo_col_out, u32& id0, u32& id1, u32& v0, u32& v1, u32& e_out
) {
    int s_unused = 0;
    u32 c_unused = 0u;
    sscm_locate_and_decode_subchunk<NWARPS>(
        sh, W, nwords, col_cuts, n_act, cid, wid, lane, err_out,
        s_unused, c_unused, lo_col_out, id0, id1, v0, v1, e_out
    );
}

/* ============================================================================
 * 4. Dense (`T1`/`T2`), Sparse CSR (`T4_csr`), & Token (`T4_tok`) Batch Kernels
 * ============================================================================ */

template <int MODE, int NWARPS, typename OutT>
SSCM_DEV void sscm_batch_impl(
    const u64* __restrict__ W, u64 nwords,
    const u64* __restrict__ rg_base, const void* __restrict__ rec_off,
    const i32* __restrict__ stored_of_row,
    const u8* __restrict__ wm_arr, const u8* __restrict__ wl_arr,
    const i32* __restrict__ col_cuts,
    i32 n_store_rows, i32 grid_cols,
    const i32* __restrict__ rows, i32 nslot,
    const i32* __restrict__ col_or_sos, const i32* __restrict__ tile_keep,
    const i64* __restrict__ dup_ptr, const i32* __restrict__ dup_cols,
    const SSCMGpuPipe* __restrict__ pipe,
    OutT* __restrict__ out_dense, i64 ncol,
    const i64* __restrict__ out_indptr, i32* __restrict__ out_idx, OutT* __restrict__ out_val,
    const i32* __restrict__ d_max_tok, i32* __restrict__ tok_ids, OutT* __restrict__ tok_vals, i32* __restrict__ lengths,
    i32* __restrict__ err_out
) {
    __shared__ SSCMShared<NWARPS> sh;
    const i32 slot = (i32)blockIdx.x;
    if (slot >= nslot) return;
    const int lane = (int)(threadIdx.x & (u32)(SSCM_WARP_SIZE - 1));
    const int wid = (int)(threadIdx.x >> SSCM_WARP_SHIFT);
    const i32 row = rows ? rows[slot] : slot;
    const i64 r_idx = (pipe && pipe->per_slot_row) ? (i64)slot : (i64)row;
    const bool has_dup = (dup_ptr != nullptr);

    if (wid == 0) {
        sscm_warp0_parse_grid_row<NWARPS>(
            sh, W, nwords, rg_base, rec_off, stored_of_row, wm_arr, wl_arr, col_cuts,
            n_store_rows, grid_cols, row, r_idx, (MODE == 0) ? tile_keep : nullptr, pipe, err_out, lane
        );
    }
    __syncthreads();

    const u32 n_act = sh.n_act;
    const u32 total_chunks = sh.chunk_off[n_act];
    OutT* orow = (MODE == 0) ? (out_dense + (i64)slot * ncol) : nullptr;
    const i64 csr_row_base = (MODE == 1) ? out_indptr[slot] : 0ll;
    const i32 max_tok = (MODE == 2) ? d_max_tok[0] : 0;
    const i64 tok_row_base = (MODE == 2) ? ((i64)slot * (i64)max_tok) : 0ll;

    if constexpr (MODE == 2) {
        if (blockIdx.y == 0 && threadIdx.x == 0) {
            const u32 row_m = (grid_cols > 0 && grid_cols <= 64) ? sh.elem_off[grid_cols] : 0u;
            const u32 cap = (max_tok > 0) ? (u32)max_tok : 0u;
            lengths[slot] = (i32)(row_m < cap ? row_m : cap);
        }
    }

    const u32 warp_global = (u32)blockIdx.y * (u32)NWARPS + (u32)wid;
    const u32 warp_stride = (u32)gridDim.y * (u32)NWARPS;

    for (u32 cid = warp_global; cid < total_chunks; cid += warp_stride) {
        int s;
        u32 c, id0, id1, v0, v1, e;
        i32 lo_col;
        sscm_locate_and_decode_subchunk<NWARPS>(
            sh, W, nwords, col_cuts, n_act, cid, wid, lane, err_out,
            s, c, lo_col, id0, id1, v0, v1, e
        );

        const u32 o = c * 64u;
#pragma unroll
        for (int half = 0; half < SSCM_ITEMS_PER_LANE; half++) {
            const u32 j_in = (u32)lane + (u32)(half * SSCM_WARP_SIZE);
            if (j_in < e) {
                const u32 id_h = (half == 0) ? id0 : id1;
                const u32 v_h = (half == 0) ? v0 : v1;
                const i32 sid = lo_col + (i32)id_h;
                if (MODE == 0) {
                    if (!has_dup) {
                        const i32 col = col_or_sos[sid];
                        if (col >= 0) {
                            const double vf = gpu_eval_entry(pipe, sh.lut, r_idx, col, sid, false, v_h);
                            orow[col] = (OutT)vf;
                        }
                    } else {
                        const i64 d0 = dup_ptr[sid], d1 = dup_ptr[sid + 1];
                        for (i64 d = d0; d < d1; d++) {
                            const i32 col = dup_cols[d];
                            const double vf = gpu_eval_entry(pipe, sh.lut, r_idx, col, sid, true, v_h);
                            orow[col] = (OutT)vf;
                        }
                    }
                } else if (MODE == 1) {
                    const i32 col = col_or_sos[sid];
                    const double vf = gpu_eval_entry(pipe, sh.lut, r_idx, col, sid, false, v_h);
                    const i64 dst = csr_row_base + (i64)(sh.elem_off[s] + o + j_in);
                    out_idx[dst] = col;
                    out_val[dst] = (OutT)vf;
                } else {
                    const u32 tp = sh.elem_off[s] + o + j_in;
                    if (max_tok > 0 && tp < (u32)max_tok) {
                        const i32 col = col_or_sos[sid];
                        const double vf = gpu_eval_entry(pipe, sh.lut, r_idx, col, sid, false, v_h);
                        tok_ids[tok_row_base + tp] = col;
                        tok_vals[tok_row_base + tp] = (OutT)vf;
                    }
                }
            }
        }
    }

    if (MODE == 2 && max_tok > 0) {
        const i32 row_m = (grid_cols > 0 && grid_cols <= 64) ? (i32)sh.elem_off[grid_cols] : 0;
        const i32 start_pad = (row_m < max_tok) ? row_m : max_tok;
        const i32 tid_all = (i32)blockIdx.y * (NWARPS * SSCM_WARP_SIZE) + (i32)threadIdx.x;
        const i32 stride_all = (i32)gridDim.y * (NWARPS * SSCM_WARP_SIZE);
        for (i32 t = start_pad + tid_all; t < max_tok; t += stride_all) {
            tok_ids[tok_row_base + t] = -1;
            tok_vals[tok_row_base + t] = (OutT)0;
        }
    }
}

SSCM_KERNEL sscm_dense_4w_f32(
    const u64* __restrict__ W, u64 nwords, const u64* __restrict__ rg_base, const void* __restrict__ rec_off,
    const i32* __restrict__ stored_of_row, const u8* __restrict__ wm_arr, const u8* __restrict__ wl_arr,
    const i32* __restrict__ col_cuts, i32 n_store_rows, i32 grid_cols,
    const i32* __restrict__ rows, i32 nslot, const i32* __restrict__ colmap, const i32* __restrict__ tile_keep,
    const i64* __restrict__ dup_ptr, const i32* __restrict__ dup_cols,
    const SSCMGpuPipe* __restrict__ pipe, float* __restrict__ out, i64 ncol, i32* __restrict__ err_out
) {
    sscm_batch_impl<0, 4, float>(W, nwords, rg_base, rec_off, stored_of_row, wm_arr, wl_arr, col_cuts,
                                 n_store_rows, grid_cols, rows, nslot, colmap, tile_keep, dup_ptr, dup_cols,
                                 pipe, out, ncol, nullptr, nullptr, nullptr, nullptr, nullptr, nullptr, nullptr, err_out);
}

SSCM_KERNEL sscm_dense_8w_f32(
    const u64* __restrict__ W, u64 nwords, const u64* __restrict__ rg_base, const void* __restrict__ rec_off,
    const i32* __restrict__ stored_of_row, const u8* __restrict__ wm_arr, const u8* __restrict__ wl_arr,
    const i32* __restrict__ col_cuts, i32 n_store_rows, i32 grid_cols,
    const i32* __restrict__ rows, i32 nslot, const i32* __restrict__ colmap, const i32* __restrict__ tile_keep,
    const i64* __restrict__ dup_ptr, const i32* __restrict__ dup_cols,
    const SSCMGpuPipe* __restrict__ pipe, float* __restrict__ out, i64 ncol, i32* __restrict__ err_out
) {
    sscm_batch_impl<0, 8, float>(W, nwords, rg_base, rec_off, stored_of_row, wm_arr, wl_arr, col_cuts,
                                 n_store_rows, grid_cols, rows, nslot, colmap, tile_keep, dup_ptr, dup_cols,
                                 pipe, out, ncol, nullptr, nullptr, nullptr, nullptr, nullptr, nullptr, nullptr, err_out);
}

SSCM_KERNEL sscm_dense_4w_f64(
    const u64* __restrict__ W, u64 nwords, const u64* __restrict__ rg_base, const void* __restrict__ rec_off,
    const i32* __restrict__ stored_of_row, const u8* __restrict__ wm_arr, const u8* __restrict__ wl_arr,
    const i32* __restrict__ col_cuts, i32 n_store_rows, i32 grid_cols,
    const i32* __restrict__ rows, i32 nslot, const i32* __restrict__ colmap, const i32* __restrict__ tile_keep,
    const i64* __restrict__ dup_ptr, const i32* __restrict__ dup_cols,
    const SSCMGpuPipe* __restrict__ pipe, double* __restrict__ out, i64 ncol, i32* __restrict__ err_out
) {
    sscm_batch_impl<0, 4, double>(W, nwords, rg_base, rec_off, stored_of_row, wm_arr, wl_arr, col_cuts,
                                  n_store_rows, grid_cols, rows, nslot, colmap, tile_keep, dup_ptr, dup_cols,
                                  pipe, out, ncol, nullptr, nullptr, nullptr, nullptr, nullptr, nullptr, nullptr, err_out);
}

SSCM_KERNEL sscm_dense_8w_f64(
    const u64* __restrict__ W, u64 nwords, const u64* __restrict__ rg_base, const void* __restrict__ rec_off,
    const i32* __restrict__ stored_of_row, const u8* __restrict__ wm_arr, const u8* __restrict__ wl_arr,
    const i32* __restrict__ col_cuts, i32 n_store_rows, i32 grid_cols,
    const i32* __restrict__ rows, i32 nslot, const i32* __restrict__ colmap, const i32* __restrict__ tile_keep,
    const i64* __restrict__ dup_ptr, const i32* __restrict__ dup_cols,
    const SSCMGpuPipe* __restrict__ pipe, double* __restrict__ out, i64 ncol, i32* __restrict__ err_out
) {
    sscm_batch_impl<0, 8, double>(W, nwords, rg_base, rec_off, stored_of_row, wm_arr, wl_arr, col_cuts,
                                  n_store_rows, grid_cols, rows, nslot, colmap, tile_keep, dup_ptr, dup_cols,
                                  pipe, out, ncol, nullptr, nullptr, nullptr, nullptr, nullptr, nullptr, nullptr, err_out);
}

SSCM_KERNEL sscm_csr_4w_f32(
    const u64* __restrict__ W, u64 nwords, const u64* __restrict__ rg_base, const void* __restrict__ rec_off,
    const i32* __restrict__ stored_of_row, const u8* __restrict__ wm_arr, const u8* __restrict__ wl_arr,
    const i32* __restrict__ col_cuts, i32 n_store_rows, i32 grid_cols,
    const i32* __restrict__ rows, i32 nslot, const i32* __restrict__ src_of_stored,
    const SSCMGpuPipe* __restrict__ pipe, const i64* __restrict__ out_indptr,
    i32* __restrict__ out_idx, float* __restrict__ out_val, i32* __restrict__ err_out
) {
    sscm_batch_impl<1, 4, float>(W, nwords, rg_base, rec_off, stored_of_row, wm_arr, wl_arr, col_cuts,
                                 n_store_rows, grid_cols, rows, nslot, src_of_stored, nullptr, nullptr, nullptr,
                                 pipe, nullptr, 0, out_indptr, out_idx, out_val, nullptr, nullptr, nullptr, nullptr, err_out);
}

SSCM_KERNEL sscm_csr_8w_f32(
    const u64* __restrict__ W, u64 nwords, const u64* __restrict__ rg_base, const void* __restrict__ rec_off,
    const i32* __restrict__ stored_of_row, const u8* __restrict__ wm_arr, const u8* __restrict__ wl_arr,
    const i32* __restrict__ col_cuts, i32 n_store_rows, i32 grid_cols,
    const i32* __restrict__ rows, i32 nslot, const i32* __restrict__ src_of_stored,
    const SSCMGpuPipe* __restrict__ pipe, const i64* __restrict__ out_indptr,
    i32* __restrict__ out_idx, float* __restrict__ out_val, i32* __restrict__ err_out
) {
    sscm_batch_impl<1, 8, float>(W, nwords, rg_base, rec_off, stored_of_row, wm_arr, wl_arr, col_cuts,
                                 n_store_rows, grid_cols, rows, nslot, src_of_stored, nullptr, nullptr, nullptr,
                                 pipe, nullptr, 0, out_indptr, out_idx, out_val, nullptr, nullptr, nullptr, nullptr, err_out);
}

SSCM_KERNEL sscm_csr_4w_f64(
    const u64* __restrict__ W, u64 nwords, const u64* __restrict__ rg_base, const void* __restrict__ rec_off,
    const i32* __restrict__ stored_of_row, const u8* __restrict__ wm_arr, const u8* __restrict__ wl_arr,
    const i32* __restrict__ col_cuts, i32 n_store_rows, i32 grid_cols,
    const i32* __restrict__ rows, i32 nslot, const i32* __restrict__ src_of_stored,
    const SSCMGpuPipe* __restrict__ pipe, const i64* __restrict__ out_indptr,
    i32* __restrict__ out_idx, double* __restrict__ out_val, i32* __restrict__ err_out
) {
    sscm_batch_impl<1, 4, double>(W, nwords, rg_base, rec_off, stored_of_row, wm_arr, wl_arr, col_cuts,
                                  n_store_rows, grid_cols, rows, nslot, src_of_stored, nullptr, nullptr, nullptr,
                                  pipe, nullptr, 0, out_indptr, out_idx, out_val, nullptr, nullptr, nullptr, nullptr, err_out);
}

SSCM_KERNEL sscm_csr_8w_f64(
    const u64* __restrict__ W, u64 nwords, const u64* __restrict__ rg_base, const void* __restrict__ rec_off,
    const i32* __restrict__ stored_of_row, const u8* __restrict__ wm_arr, const u8* __restrict__ wl_arr,
    const i32* __restrict__ col_cuts, i32 n_store_rows, i32 grid_cols,
    const i32* __restrict__ rows, i32 nslot, const i32* __restrict__ src_of_stored,
    const SSCMGpuPipe* __restrict__ pipe, const i64* __restrict__ out_indptr,
    i32* __restrict__ out_idx, double* __restrict__ out_val, i32* __restrict__ err_out
) {
    sscm_batch_impl<1, 8, double>(W, nwords, rg_base, rec_off, stored_of_row, wm_arr, wl_arr, col_cuts,
                                  n_store_rows, grid_cols, rows, nslot, src_of_stored, nullptr, nullptr, nullptr,
                                  pipe, nullptr, 0, out_indptr, out_idx, out_val, nullptr, nullptr, nullptr, nullptr, err_out);
}

SSCM_KERNEL sscm_tok_4w_f32(
    const u64* __restrict__ W, u64 nwords, const u64* __restrict__ rg_base, const void* __restrict__ rec_off,
    const i32* __restrict__ stored_of_row, const u8* __restrict__ wm_arr, const u8* __restrict__ wl_arr,
    const i32* __restrict__ col_cuts, i32 n_store_rows, i32 grid_cols,
    const i32* __restrict__ rows, i32 nslot, const i32* __restrict__ src_of_stored,
    const SSCMGpuPipe* __restrict__ pipe, const i32* __restrict__ d_max_tok,
    i32* __restrict__ tok_ids, float* __restrict__ tok_vals, i32* __restrict__ lengths, i32* __restrict__ err_out
) {
    sscm_batch_impl<2, 4, float>(W, nwords, rg_base, rec_off, stored_of_row, wm_arr, wl_arr, col_cuts,
                                 n_store_rows, grid_cols, rows, nslot, src_of_stored, nullptr, nullptr, nullptr,
                                 pipe, nullptr, 0, nullptr, nullptr, nullptr, d_max_tok, tok_ids, tok_vals, lengths, err_out);
}

SSCM_KERNEL sscm_tok_8w_f32(
    const u64* __restrict__ W, u64 nwords, const u64* __restrict__ rg_base, const void* __restrict__ rec_off,
    const i32* __restrict__ stored_of_row, const u8* __restrict__ wm_arr, const u8* __restrict__ wl_arr,
    const i32* __restrict__ col_cuts, i32 n_store_rows, i32 grid_cols,
    const i32* __restrict__ rows, i32 nslot, const i32* __restrict__ src_of_stored,
    const SSCMGpuPipe* __restrict__ pipe, const i32* __restrict__ d_max_tok,
    i32* __restrict__ tok_ids, float* __restrict__ tok_vals, i32* __restrict__ lengths, i32* __restrict__ err_out
) {
    sscm_batch_impl<2, 8, float>(W, nwords, rg_base, rec_off, stored_of_row, wm_arr, wl_arr, col_cuts,
                                 n_store_rows, grid_cols, rows, nslot, src_of_stored, nullptr, nullptr, nullptr,
                                 pipe, nullptr, 0, nullptr, nullptr, nullptr, d_max_tok, tok_ids, tok_vals, lengths, err_out);
}

/* Multi-CTA token-length cap reduction (replaces single-SM `grid=(1,)` `u32_max_tok`). */
SSCM_KERNEL sscm_max_tok(
    const u32* __restrict__ row_nnz, i32 n_store_rows,
    const i32* __restrict__ rows, i32 nslot, i32 cap_tok,
    i32* __restrict__ out_max_tok, i32* __restrict__ err_out
) {
    const i32 tid = (i32)blockIdx.x * (i32)blockDim.x + (i32)threadIdx.x;
    const i32 stride = (i32)gridDim.x * (i32)blockDim.x;
    i32 local_max = 0;
    for (i32 i = tid; i < nslot; i += stride) {
        const i32 r = rows ? rows[i] : i;
        if (r < 0 || r >= n_store_rows) {
            if (err_out) atomicExch(err_out, SSCM_GPU_ERR_ROW_OOB);
            continue;
        }
        i32 c = (i32)row_nnz[r];
        if (c > cap_tok) c = cap_tok;
        if (c > local_max) local_max = c;
    }
#pragma unroll
    for (int d = SSCM_WARP_SIZE / 2; d >= 1; d >>= 1) {
        const i32 o = sscm_shfl_xor(local_max, d);
        if (o > local_max) local_max = o;
    }
    if ((threadIdx.x & (u32)(SSCM_WARP_SIZE - 1)) == 0u && local_max > 0) {
        atomicMax(out_max_tok, local_max);
    }
}

#ifndef SSCM_GPU_TOK_SHMEM_CAP
#define SSCM_GPU_TOK_SHMEM_CAP 4096u
#endif

SSCM_DEV bool gpu_tok_precedes(float aval, i32 acol, float bval, i32 bcol, bool use_rank_top) {
    if (!use_rank_top) return acol < bcol;
    const bool na = isnan(aval), nb = isnan(bval);
    if (na != nb) return nb; /* non-NaN before NaN */
    if (aval > bval) return true;
    if (aval < bval) return false;
    return acol < bcol;
}

/* Arbitrary-N monotonic Batcher Odd-Even Mergesort over `(cols[0..n), vals[0..n))`.
 * Every active comparator `(m, r)` (`m < r < n`) in a `(p, k)` stage is disjoint across `[0, n)`. */
SSCM_DEV void gpu_oddeven_sort_pairs(
    i32* cols, float* vals, u32 n, bool use_rank_top, u32 tid, u32 nt
) {
    if (n <= 1u) return;
    u32 P = 1u;
    while (P < n && P < 0x80000000u) P <<= 1;
    for (u32 p = 1u; p < P; p <<= 1) {
        for (u32 m = tid; m < n; m += nt) {
            if ((m & p) == 0u) {
                const u32 r = m + p;
                if (r < n) {
                    const i32 mc = cols[m], rc = cols[r];
                    const float mv = vals[m], rv = vals[r];
                    if (gpu_tok_precedes(rv, rc, mv, mc, use_rank_top)) {
                        cols[m] = rc;
                        cols[r] = mc;
                        vals[m] = rv;
                        vals[r] = mv;
                    }
                }
            }
        }
        __syncthreads();
        for (u32 k = p >> 1; k >= 1u; k >>= 1) {
            for (u32 m = tid; m < n; m += nt) {
                if ((m & k) != 0u) {
                    const u32 r = m + k;
                    if (r < n && ((m ^ r) < (2u * p))) {
                        const i32 mc = cols[m], rc = cols[r];
                        const float mv = vals[m], rv = vals[r];
                        if (gpu_tok_precedes(rv, rc, mv, mc, use_rank_top)) {
                            cols[m] = rc;
                            cols[r] = mc;
                            vals[m] = rv;
                            vals[r] = mv;
                        }
                    }
                }
            }
            __syncthreads();
        }
    }
}

/* Device CSR -> padded `[nslot, width]` `TokenBatch` packer matching CPU `sscm_pack_csr_tokens` bit-for-bit:
 * - `rank_top == 0` (`truncate_policy="first"`), or `raw_len <= width`: orders by ascending logical `col_id`
 *   so truncation retains the first `width` logical columns rather than frequency-permuted physical columns.
 * - `rank_top != 0 && raw_len > width` (`truncate_policy="top_values"`): selects top `width` by
 *   `(non-NaN before NaN, value desc, col_id asc)`. */
SSCM_KERNEL sscm_pack_csr_tokens_4w(
    const i64* __restrict__ indptr,
    i32* __restrict__ indices,
    float* __restrict__ data_f32,
    i32 nslot,
    i32 width,
    i32 rank_top,
    i32* __restrict__ tok_ids,
    float* __restrict__ tok_vals,
    i32* __restrict__ lengths
) {
    __shared__ i32 s_col[SSCM_GPU_TOK_SHMEM_CAP];
    __shared__ float s_val[SSCM_GPU_TOK_SHMEM_CAP];

    const i32 slot = (i32)blockIdx.x;
    if (slot >= nslot) return;
    const u32 tid = (u32)threadIdx.x;
    const u32 nt = (u32)blockDim.x;

    const i64 p0 = indptr[slot];
    const i64 p1 = indptr[slot + 1];
    const i64 raw_len_64 = (p1 > p0) ? (p1 - p0) : 0ll;
    const i64 cap_w = (width > 0) ? (i64)width : 0ll;
    const i32 L = (i32)(raw_len_64 < cap_w ? raw_len_64 : cap_w);
    if (tid == 0u) {
        lengths[slot] = L;
    }
    if (width <= 0) return;

    const i64 row_base = (i64)slot * (i64)width;
    if (L > 0) {
        const u32 raw_len = (u32)raw_len_64;
        const bool use_rank_top = (rank_top != 0) && (raw_len_64 > cap_w);
        if (raw_len <= SSCM_GPU_TOK_SHMEM_CAP) {
            for (u32 i = tid; i < raw_len; i += nt) {
                s_col[i] = indices[p0 + (i64)i];
                s_val[i] = data_f32[p0 + (i64)i];
            }
            __syncthreads();
            gpu_oddeven_sort_pairs(s_col, s_val, raw_len, use_rank_top, tid, nt);
            for (i32 i = (i32)tid; i < L; i += (i32)nt) {
                tok_ids[row_base + (i64)i] = s_col[i];
                tok_vals[row_base + (i64)i] = s_val[i];
            }
        } else {
            i32* g_col = indices + p0;
            float* g_val = data_f32 + p0;
            gpu_oddeven_sort_pairs(g_col, g_val, raw_len, use_rank_top, tid, nt);
            for (i32 i = (i32)tid; i < L; i += (i32)nt) {
                tok_ids[row_base + (i64)i] = g_col[i];
                tok_vals[row_base + (i64)i] = g_val[i];
            }
        }
    }
    for (i32 i = L + (i32)tid; i < width; i += (i32)nt) {
        tok_ids[row_base + (i64)i] = -1;
        tok_vals[row_base + (i64)i] = 0.0f;
    }
}

/* ============================================================================
 * 5. Filtered / Column-Subsetted CSR Decode (`colmap` + `nz_only` two-pass)
 * ============================================================================ */

SSCM_KERNEL sscm_csr_sub_count_4w(
    const u64* __restrict__ W, u64 nwords, const u64* __restrict__ rg_base, const void* __restrict__ rec_off,
    const i32* __restrict__ stored_of_row, const u8* __restrict__ wm_arr, const u8* __restrict__ wl_arr,
    const i32* __restrict__ col_cuts, i32 n_store_rows, i32 grid_cols,
    const i32* __restrict__ rows, i32 nslot, const i32* __restrict__ colmap, const i32* __restrict__ tile_keep,
    const i64* __restrict__ dup_ptr, const i32* __restrict__ dup_cols,
    const SSCMGpuPipe* __restrict__ pipe, i32 nz_only,
    i64* __restrict__ row_counts, i32* __restrict__ err_out
) {
    __shared__ SSCMShared<4> sh;
    __shared__ i64 warp_cnt[4];
    const i32 slot = (i32)blockIdx.x;
    if (slot >= nslot) return;
    const int lane = (int)(threadIdx.x & (u32)(SSCM_WARP_SIZE - 1));
    const int wid = (int)(threadIdx.x >> SSCM_WARP_SHIFT);
    const i32 row = rows ? rows[slot] : slot;
    const i64 r_idx = (pipe && pipe->per_slot_row) ? (i64)slot : (i64)row;
    const bool has_dup = (dup_ptr != nullptr);

    if (wid == 0) {
        sscm_warp0_parse_grid_row<4>(
            sh, W, nwords, rg_base, rec_off, stored_of_row, wm_arr, wl_arr, col_cuts,
            n_store_rows, grid_cols, row, r_idx, tile_keep, pipe, err_out, lane
        );
    }
    __syncthreads();

    const u32 n_act = sh.n_act;
    const u32 total_chunks = sh.chunk_off[n_act];
    i64 my_cnt = 0ll;

    for (u32 cid = (u32)wid; cid < total_chunks; cid += 4u) {
        i32 lo_col;
        u32 id0, id1, v0, v1, e;
        sscm_locate_and_decode_subchunk<4>(
            sh, W, nwords, col_cuts, n_act, cid, wid, lane, err_out,
            lo_col, id0, id1, v0, v1, e
        );

#pragma unroll
        for (int half = 0; half < SSCM_ITEMS_PER_LANE; half++) {
            const u32 j_in = (u32)lane + (u32)(half * SSCM_WARP_SIZE);
            if (j_in < e) {
                const i32 sid = lo_col + (i32)((half == 0) ? id0 : id1);
                const u32 v_h = (half == 0) ? v0 : v1;
                if (!has_dup) {
                    const i32 col = colmap[sid];
                    if (col >= 0) {
                        if (!nz_only) {
                            my_cnt++;
                        } else {
                            const double vf = gpu_eval_entry(pipe, sh.lut, r_idx, col, sid, false, v_h);
                            if (vf != 0.0) my_cnt++;
                        }
                    }
                } else {
                    const i64 d0 = dup_ptr[sid], d1 = dup_ptr[sid + 1];
                    for (i64 d = d0; d < d1; d++) {
                        const i32 col = dup_cols[d];
                        if (!nz_only) {
                            my_cnt++;
                        } else {
                            const double vf = gpu_eval_entry(pipe, sh.lut, r_idx, col, sid, true, v_h);
                            if (vf != 0.0) my_cnt++;
                        }
                    }
                }
            }
        }
    }

    my_cnt = warp_reduce_sum_i64(my_cnt);
    if (lane == 0) warp_cnt[wid] = my_cnt;
    __syncthreads();
    if (threadIdx.x == 0) {
        row_counts[slot] = warp_cnt[0] + warp_cnt[1] + warp_cnt[2] + warp_cnt[3];
    }
}

template <typename OutT>
SSCM_DEV void sscm_csr_sub_fill_impl(
    const u64* __restrict__ W, u64 nwords, const u64* __restrict__ rg_base, const void* __restrict__ rec_off,
    const i32* __restrict__ stored_of_row, const u8* __restrict__ wm_arr, const u8* __restrict__ wl_arr,
    const i32* __restrict__ col_cuts, i32 n_store_rows, i32 grid_cols,
    const i32* __restrict__ rows, i32 nslot, const i32* __restrict__ colmap, const i32* __restrict__ tile_keep,
    const i64* __restrict__ dup_ptr, const i32* __restrict__ dup_cols,
    const SSCMGpuPipe* __restrict__ pipe, i32 nz_only,
    const i64* __restrict__ out_indptr, i32* __restrict__ out_idx, OutT* __restrict__ out_val,
    i32* __restrict__ err_out
) {
    __shared__ SSCMShared<4> sh;
    __shared__ u32 row_cursor;
    const i32 slot = (i32)blockIdx.x;
    if (slot >= nslot) return;
    const int lane = (int)(threadIdx.x & (u32)(SSCM_WARP_SIZE - 1));
    const int wid = (int)(threadIdx.x >> SSCM_WARP_SHIFT);
    const i32 row = rows ? rows[slot] : slot;
    const i64 r_idx = (pipe && pipe->per_slot_row) ? (i64)slot : (i64)row;
    const bool has_dup = (dup_ptr != nullptr);

    if (wid == 0) {
        if (lane == 0) row_cursor = 0u;
        sscm_warp0_parse_grid_row<4>(
            sh, W, nwords, rg_base, rec_off, stored_of_row, wm_arr, wl_arr, col_cuts,
            n_store_rows, grid_cols, row, r_idx, tile_keep, pipe, err_out, lane
        );
    }
    __syncthreads();

    const u32 n_act = sh.n_act;
    const u32 total_chunks = sh.chunk_off[n_act];
    const i64 base_out = out_indptr[slot];
    const i64 max_out = out_indptr[slot + 1] - base_out;

    for (u32 cid = (u32)wid; cid < total_chunks; cid += 4u) {
        i32 lo_col;
        u32 id0, id1, v0, v1, e;
        sscm_locate_and_decode_subchunk<4>(
            sh, W, nwords, col_cuts, n_act, cid, wid, lane, err_out,
            lo_col, id0, id1, v0, v1, e
        );

#pragma unroll
        for (int half = 0; half < SSCM_ITEMS_PER_LANE; half++) {
            const u32 j_in = (u32)lane + (u32)(half * SSCM_WARP_SIZE);
            if (!has_dup) {
                i32 col = -1;
                double vf = 0.0;
                bool emit = false;
                if (j_in < e) {
                    const i32 sid = lo_col + (i32)((half == 0) ? id0 : id1);
                    const u32 v_h = (half == 0) ? v0 : v1;
                    col = colmap[sid];
                    if (col >= 0) {
                        vf = gpu_eval_entry(pipe, sh.lut, r_idx, col, sid, false, v_h);
                        emit = (!nz_only || vf != 0.0);
                    }
                }
                const sscm_lane_mask_t mask = sscm_ballot(emit);
                if (mask != 0) {
                    u32 wbase = 0u;
                    if (lane == 0) wbase = atomicAdd(&row_cursor, sscm_mask_popc(mask));
                    wbase = sscm_shfl(wbase, 0);
                    if (emit) {
                        const i64 rel = (i64)wbase + (i64)sscm_mask_popc(mask & sscm_lane_lt_mask(lane));
                        if (rel < max_out) {
                            out_idx[base_out + rel] = col;
                            out_val[base_out + rel] = (OutT)vf;
                        }
                    }
                }
            } else if (j_in < e) {
                const i32 sid = lo_col + (i32)((half == 0) ? id0 : id1);
                const u32 v_h = (half == 0) ? v0 : v1;
                const i64 d0 = dup_ptr[sid], d1 = dup_ptr[sid + 1];
                for (i64 d = d0; d < d1; d++) {
                    const i32 col = dup_cols[d];
                    const double vf = gpu_eval_entry(pipe, sh.lut, r_idx, col, sid, true, v_h);
                    if (!nz_only || vf != 0.0) {
                        const i64 rel = (i64)atomicAdd(&row_cursor, 1u);
                        if (rel < max_out) {
                            out_idx[base_out + rel] = col;
                            out_val[base_out + rel] = (OutT)vf;
                        }
                    }
                }
            }
        }
    }
}

SSCM_KERNEL sscm_csr_sub_fill_4w_f32(
    const u64* __restrict__ W, u64 nwords, const u64* __restrict__ rg_base, const void* __restrict__ rec_off,
    const i32* __restrict__ stored_of_row, const u8* __restrict__ wm_arr, const u8* __restrict__ wl_arr,
    const i32* __restrict__ col_cuts, i32 n_store_rows, i32 grid_cols,
    const i32* __restrict__ rows, i32 nslot, const i32* __restrict__ colmap, const i32* __restrict__ tile_keep,
    const i64* __restrict__ dup_ptr, const i32* __restrict__ dup_cols,
    const SSCMGpuPipe* __restrict__ pipe, i32 nz_only,
    const i64* __restrict__ out_indptr, i32* __restrict__ out_idx, float* __restrict__ out_val,
    i32* __restrict__ err_out
) {
    sscm_csr_sub_fill_impl<float>(W, nwords, rg_base, rec_off, stored_of_row, wm_arr, wl_arr, col_cuts,
                                  n_store_rows, grid_cols, rows, nslot, colmap, tile_keep, dup_ptr, dup_cols,
                                  pipe, nz_only, out_indptr, out_idx, out_val, err_out);
}

SSCM_KERNEL sscm_csr_sub_fill_4w_f64(
    const u64* __restrict__ W, u64 nwords, const u64* __restrict__ rg_base, const void* __restrict__ rec_off,
    const i32* __restrict__ stored_of_row, const u8* __restrict__ wm_arr, const u8* __restrict__ wl_arr,
    const i32* __restrict__ col_cuts, i32 n_store_rows, i32 grid_cols,
    const i32* __restrict__ rows, i32 nslot, const i32* __restrict__ colmap, const i32* __restrict__ tile_keep,
    const i64* __restrict__ dup_ptr, const i32* __restrict__ dup_cols,
    const SSCMGpuPipe* __restrict__ pipe, i32 nz_only,
    const i64* __restrict__ out_indptr, i32* __restrict__ out_idx, double* __restrict__ out_val,
    i32* __restrict__ err_out
) {
    sscm_csr_sub_fill_impl<double>(W, nwords, rg_base, rec_off, stored_of_row, wm_arr, wl_arr, col_cuts,
                                   n_store_rows, grid_cols, rows, nslot, colmap, tile_keep, dup_ptr, dup_cols,
                                   pipe, nz_only, out_indptr, out_idx, out_val, err_out);
}

/* ============================================================================
 * 6. Direct Compressed SpMM (`Y = X @ D`), rSpMM (`Z = X.T @ U`), & Reductions
 * ============================================================================ */

template <typename T>
SSCM_DEV void sscm_spmm_impl(
    const u64* __restrict__ W, u64 nwords, const u64* __restrict__ rg_base, const void* __restrict__ rec_off,
    const i32* __restrict__ stored_of_row, const u8* __restrict__ wm_arr, const u8* __restrict__ wl_arr,
    const i32* __restrict__ col_cuts, i32 n_store_rows, i32 grid_cols,
    const i32* __restrict__ rows, i32 nslot, const i32* __restrict__ colmap, const i32* __restrict__ tile_keep,
    const i64* __restrict__ dup_ptr, const i32* __restrict__ dup_cols,
    const SSCMGpuPipe* __restrict__ pipe,
    const T* __restrict__ rhs, i32 K, T* __restrict__ out_y, i32* __restrict__ err_out
) {
    __shared__ SSCMShared<4> sh;
    const i32 slot = (i32)blockIdx.x;
    if (slot >= nslot) return;
    const int lane = (int)(threadIdx.x & (u32)(SSCM_WARP_SIZE - 1));
    const int wid = (int)(threadIdx.x >> SSCM_WARP_SHIFT);
    const i32 row = rows ? rows[slot] : slot;
    const i64 r_idx = (pipe && pipe->per_slot_row) ? (i64)slot : (i64)row;
    const bool has_dup = (dup_ptr != nullptr);

    if (wid == 0) {
        sscm_warp0_parse_grid_row<4>(
            sh, W, nwords, rg_base, rec_off, stored_of_row, wm_arr, wl_arr, col_cuts,
            n_store_rows, grid_cols, row, r_idx, tile_keep, pipe, err_out, lane
        );
    }
    __syncthreads();

    const u32 n_act = sh.n_act;
    const u32 total_chunks = sh.chunk_off[n_act];
    T* y_row = out_y + (i64)slot * (i64)K;

    for (u32 cid = (u32)wid; cid < total_chunks; cid += 4u) {
        i32 lo_col;
        u32 id0, id1, v0, v1, e;
        sscm_locate_and_decode_subchunk<4>(
            sh, W, nwords, col_cuts, n_act, cid, wid, lane, err_out,
            lo_col, id0, id1, v0, v1, e
        );

        /* Cooperatively broadcast each decoded nonzero in the sub-chunk so all warp/wavefront lanes stride across `0..K-1`! */
#pragma unroll
        for (int half = 0; half < SSCM_ITEMS_PER_LANE; half++) {
            const u32 base_j = (u32)(half * SSCM_WARP_SIZE);
            const u32 rem_e = (e > base_j) ? ((e - base_j < (u32)SSCM_WARP_SIZE) ? (e - base_j) : (u32)SSCM_WARP_SIZE) : 0u;
            const i32 my_sid = lo_col + (i32)((half == 0) ? id0 : id1);
            const u32 my_v = (half == 0) ? v0 : v1;

            for (u32 t = 0u; t < rem_e; t++) {
                const i32 sid = sscm_shfl(my_sid, (int)t);
                const u32 vh = sscm_shfl(my_v, (int)t);
                if (!has_dup) {
                    const i32 col = colmap[sid];
                    if (col >= 0) {
                        const T vf = (T)gpu_eval_entry(pipe, sh.lut, r_idx, col, sid, false, vh);
                        if (vf != (T)0) {
                            const T* d_row = rhs + (i64)col * (i64)K;
                            for (i32 k = lane; k < K; k += SSCM_WARP_SIZE) {
                                atomicAdd(&y_row[k], vf * d_row[k]);
                            }
                        }
                    }
                } else {
                    const i64 d0 = dup_ptr[sid], d1 = dup_ptr[sid + 1];
                    for (i64 d = d0; d < d1; d++) {
                        const i32 col = dup_cols[d];
                        const T vf = (T)gpu_eval_entry(pipe, sh.lut, r_idx, col, sid, true, vh);
                        if (vf != (T)0) {
                            const T* d_row = rhs + (i64)col * (i64)K;
                            for (i32 k = lane; k < K; k += SSCM_WARP_SIZE) {
                                atomicAdd(&y_row[k], vf * d_row[k]);
                            }
                        }
                    }
                }
            }
        }
    }
}

SSCM_KERNEL sscm_spmm_4w_f32(
    const u64* __restrict__ W, u64 nwords, const u64* __restrict__ rg_base, const void* __restrict__ rec_off,
    const i32* __restrict__ stored_of_row, const u8* __restrict__ wm_arr, const u8* __restrict__ wl_arr,
    const i32* __restrict__ col_cuts, i32 n_store_rows, i32 grid_cols,
    const i32* __restrict__ rows, i32 nslot, const i32* __restrict__ colmap, const i32* __restrict__ tile_keep,
    const i64* __restrict__ dup_ptr, const i32* __restrict__ dup_cols,
    const SSCMGpuPipe* __restrict__ pipe, const float* __restrict__ rhs, i32 K,
    float* __restrict__ out_y, i32* __restrict__ err_out
) {
    sscm_spmm_impl<float>(W, nwords, rg_base, rec_off, stored_of_row, wm_arr, wl_arr, col_cuts,
                          n_store_rows, grid_cols, rows, nslot, colmap, tile_keep, dup_ptr, dup_cols,
                          pipe, rhs, K, out_y, err_out);
}

SSCM_KERNEL sscm_spmm_4w_f64(
    const u64* __restrict__ W, u64 nwords, const u64* __restrict__ rg_base, const void* __restrict__ rec_off,
    const i32* __restrict__ stored_of_row, const u8* __restrict__ wm_arr, const u8* __restrict__ wl_arr,
    const i32* __restrict__ col_cuts, i32 n_store_rows, i32 grid_cols,
    const i32* __restrict__ rows, i32 nslot, const i32* __restrict__ colmap, const i32* __restrict__ tile_keep,
    const i64* __restrict__ dup_ptr, const i32* __restrict__ dup_cols,
    const SSCMGpuPipe* __restrict__ pipe, const double* __restrict__ rhs, i32 K,
    double* __restrict__ out_y, i32* __restrict__ err_out
) {
    sscm_spmm_impl<double>(W, nwords, rg_base, rec_off, stored_of_row, wm_arr, wl_arr, col_cuts,
                           n_store_rows, grid_cols, rows, nslot, colmap, tile_keep, dup_ptr, dup_cols,
                           pipe, rhs, K, out_y, err_out);
}

SSCM_KERNEL sscm_rspmm_4w_f64(
    const u64* __restrict__ W, u64 nwords, const u64* __restrict__ rg_base, const void* __restrict__ rec_off,
    const i32* __restrict__ stored_of_row, const u8* __restrict__ wm_arr, const u8* __restrict__ wl_arr,
    const i32* __restrict__ col_cuts, i32 n_store_rows, i32 grid_cols,
    const i32* __restrict__ rows, i32 nslot, const i32* __restrict__ colmap, const i32* __restrict__ tile_keep,
    const i64* __restrict__ dup_ptr, const i32* __restrict__ dup_cols,
    const SSCMGpuPipe* __restrict__ pipe, const double* __restrict__ lhs_u, i32 K,
    double* __restrict__ out_z, i32* __restrict__ err_out
) {
    __shared__ SSCMShared<4> sh;
    const i32 slot = (i32)blockIdx.x;
    if (slot >= nslot) return;
    const int lane = (int)(threadIdx.x & (u32)(SSCM_WARP_SIZE - 1));
    const int wid = (int)(threadIdx.x >> SSCM_WARP_SHIFT);
    const i32 row = rows ? rows[slot] : slot;
    const i64 r_idx = (pipe && pipe->per_slot_row) ? (i64)slot : (i64)row;
    const bool has_dup = (dup_ptr != nullptr);

    if (wid == 0) {
        sscm_warp0_parse_grid_row<4>(
            sh, W, nwords, rg_base, rec_off, stored_of_row, wm_arr, wl_arr, col_cuts,
            n_store_rows, grid_cols, row, r_idx, tile_keep, pipe, err_out, lane
        );
    }
    __syncthreads();

    const u32 n_act = sh.n_act;
    const u32 total_chunks = sh.chunk_off[n_act];
    const double* u_row = lhs_u + (i64)slot * (i64)K;

    for (u32 cid = (u32)wid; cid < total_chunks; cid += 4u) {
        i32 lo_col;
        u32 id0, id1, v0, v1, e;
        sscm_locate_and_decode_subchunk<4>(
            sh, W, nwords, col_cuts, n_act, cid, wid, lane, err_out,
            lo_col, id0, id1, v0, v1, e
        );

#pragma unroll
        for (int half = 0; half < SSCM_ITEMS_PER_LANE; half++) {
            const u32 base_j = (u32)(half * SSCM_WARP_SIZE);
            const u32 rem_e = (e > base_j) ? ((e - base_j < (u32)SSCM_WARP_SIZE) ? (e - base_j) : (u32)SSCM_WARP_SIZE) : 0u;
            const i32 my_sid = lo_col + (i32)((half == 0) ? id0 : id1);
            const u32 my_v = (half == 0) ? v0 : v1;

            for (u32 t = 0u; t < rem_e; t++) {
                const i32 sid = sscm_shfl(my_sid, (int)t);
                const u32 vh = sscm_shfl(my_v, (int)t);
                if (!has_dup) {
                    const i32 col = colmap[sid];
                    if (col >= 0) {
                        const double vf = gpu_eval_entry(pipe, sh.lut, r_idx, col, sid, false, vh);
                        if (vf != 0.0) {
                            double* z_col = out_z + (i64)col * (i64)K;
                            for (i32 k = lane; k < K; k += SSCM_WARP_SIZE) {
                                atomicAdd(&z_col[k], vf * u_row[k]);
                            }
                        }
                    }
                } else {
                    const i64 d0 = dup_ptr[sid], d1 = dup_ptr[sid + 1];
                    for (i64 d = d0; d < d1; d++) {
                        const i32 col = dup_cols[d];
                        const double vf = gpu_eval_entry(pipe, sh.lut, r_idx, col, sid, true, vh);
                        if (vf != 0.0) {
                            double* z_col = out_z + (i64)col * (i64)K;
                            for (i32 k = lane; k < K; k += SSCM_WARP_SIZE) {
                                atomicAdd(&z_col[k], vf * u_row[k]);
                            }
                        }
                    }
                }
            }
        }
    }
}

SSCM_KERNEL sscm_reduce_4w(
    const u64* __restrict__ W, u64 nwords, const u64* __restrict__ rg_base, const void* __restrict__ rec_off,
    const i32* __restrict__ stored_of_row, const u8* __restrict__ wm_arr, const u8* __restrict__ wl_arr,
    const i32* __restrict__ col_cuts, i32 n_store_rows, i32 grid_cols,
    const i32* __restrict__ rows, i32 nslot, const i32* __restrict__ colmap, const i32* __restrict__ tile_keep,
    const i64* __restrict__ dup_ptr, const i32* __restrict__ dup_cols,
    const SSCMGpuPipe* __restrict__ pipe, i32 nz_only,
    double* __restrict__ row_sum, double* __restrict__ row_sumsq, i64* __restrict__ row_nnz,
    double* __restrict__ col_sum, double* __restrict__ col_sumsq, i64* __restrict__ col_nnz,
    i32* __restrict__ err_out
) {
    __shared__ SSCMShared<4> sh;
    __shared__ double w_rs[4];
    __shared__ double w_rss[4];
    __shared__ i64    w_rn[4];

    const i32 slot = (i32)blockIdx.x;
    if (slot >= nslot) return;
    const int lane = (int)(threadIdx.x & (u32)(SSCM_WARP_SIZE - 1));
    const int wid = (int)(threadIdx.x >> SSCM_WARP_SHIFT);
    const i32 row = rows ? rows[slot] : slot;
    const i64 r_idx = (pipe && pipe->per_slot_row) ? (i64)slot : (i64)row;
    const bool has_dup = (dup_ptr != nullptr);

    if (wid == 0) {
        sscm_warp0_parse_grid_row<4>(
            sh, W, nwords, rg_base, rec_off, stored_of_row, wm_arr, wl_arr, col_cuts,
            n_store_rows, grid_cols, row, r_idx, tile_keep, pipe, err_out, lane
        );
    }
    __syncthreads();

    const u32 n_act = sh.n_act;
    const u32 total_chunks = sh.chunk_off[n_act];
    double rs = 0.0, rss = 0.0;
    i64 rnnz = 0ll;

    for (u32 cid = (u32)wid; cid < total_chunks; cid += 4u) {
        i32 lo_col;
        u32 id0, id1, v0, v1, e;
        sscm_locate_and_decode_subchunk<4>(
            sh, W, nwords, col_cuts, n_act, cid, wid, lane, err_out,
            lo_col, id0, id1, v0, v1, e
        );

#pragma unroll
        for (int half = 0; half < SSCM_ITEMS_PER_LANE; half++) {
            const u32 j_in = (u32)lane + (u32)(half * SSCM_WARP_SIZE);
            if (j_in < e) {
                const i32 sid = lo_col + (i32)((half == 0) ? id0 : id1);
                const u32 v_h = (half == 0) ? v0 : v1;
                if (!has_dup) {
                    const i32 col = colmap[sid];
                    if (col >= 0) {
                        const double vf = gpu_eval_entry(pipe, sh.lut, r_idx, col, sid, false, v_h);
                        rs += vf;
                        rss += vf * vf;
                        const bool is_nz = (!nz_only || vf != 0.0);
                        if (is_nz) rnnz++;
                        if (col_sum) atomicAdd(&col_sum[col], vf);
                        if (col_sumsq) atomicAdd(&col_sumsq[col], vf * vf);
                        if (col_nnz && is_nz) atomicAdd((unsigned long long*)&col_nnz[col], 1ull);
                    }
                } else {
                    const i64 d0 = dup_ptr[sid], d1 = dup_ptr[sid + 1];
                    for (i64 d = d0; d < d1; d++) {
                        const i32 col = dup_cols[d];
                        const double vf = gpu_eval_entry(pipe, sh.lut, r_idx, col, sid, true, v_h);
                        rs += vf;
                        rss += vf * vf;
                        const bool is_nz = (!nz_only || vf != 0.0);
                        if (is_nz) rnnz++;
                        if (col_sum) atomicAdd(&col_sum[col], vf);
                        if (col_sumsq) atomicAdd(&col_sumsq[col], vf * vf);
                        if (col_nnz && is_nz) atomicAdd((unsigned long long*)&col_nnz[col], 1ull);
                    }
                }
            }
        }
    }

    rs = warp_reduce_sum_f64(rs);
    rss = warp_reduce_sum_f64(rss);
    rnnz = warp_reduce_sum_i64(rnnz);
    if (lane == 0) {
        w_rs[wid] = rs;
        w_rss[wid] = rss;
        w_rn[wid] = rnnz;
    }
    __syncthreads();
    if (threadIdx.x == 0) {
        if (row_sum) row_sum[slot] = w_rs[0] + w_rs[1] + w_rs[2] + w_rs[3];
        if (row_sumsq) row_sumsq[slot] = w_rss[0] + w_rss[1] + w_rss[2] + w_rss[3];
        if (row_nnz) row_nnz[slot] = w_rn[0] + w_rn[1] + w_rn[2] + w_rn[3];
    }
}

/* ============================================================================
 * 7. Coalesced Layer-2 `GroupOffset` Epilogue Kernels
 * ============================================================================ */

template <typename OutT>
SSCM_DEV void sscm_add_group_offset_impl(
    OutT* __restrict__ out, i32 nslot, i64 ncol,
    const i32* __restrict__ group_id, i32 n_groups,
    const double* __restrict__ row_scale,
    const double* __restrict__ table /* [n_groups, ncol] */
) {
    const i64 idx = (i64)blockIdx.x * (i64)blockDim.x + (i64)threadIdx.x;
    const i64 stride = (i64)gridDim.x * (i64)blockDim.x;
    const i64 total = (i64)nslot * ncol;
    for (i64 t = idx; t < total; t += stride) {
        const i32 b = (i32)(t / ncol);
        const i64 c = t % ncol;
        const i32 gid = group_id[b];
        if (gid >= 0 && gid < n_groups) {
            const double sc = row_scale ? row_scale[b] : 1.0;
            out[t] = (OutT)((double)out[t] + sc * table[(i64)gid * ncol + c]);
        }
    }
}

SSCM_KERNEL sscm_add_group_offset_f32(
    float* __restrict__ out, i32 nslot, i64 ncol,
    const i32* __restrict__ group_id, i32 n_groups,
    const double* __restrict__ row_scale, const double* __restrict__ table
) {
    sscm_add_group_offset_impl<float>(out, nslot, ncol, group_id, n_groups, row_scale, table);
}

SSCM_KERNEL sscm_add_group_offset_f64(
    double* __restrict__ out, i32 nslot, i64 ncol,
    const i32* __restrict__ group_id, i32 n_groups,
    const double* __restrict__ row_scale, const double* __restrict__ table
) {
    sscm_add_group_offset_impl<double>(out, nslot, ncol, group_id, n_groups, row_scale, table);
}
