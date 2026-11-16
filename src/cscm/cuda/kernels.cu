/* kernels.cu: Hardened Unified S2c v1.0 CUDA Kernels for `cscm`.
 *
 * Reads the exact byte-identical `cscm` v1.0 cell-record payload (`Store.payload_view()`) with:
 * - Strict bounds-checked `rd64(W, nwords, pos)` + split `<= 32`-bit Zone-0 header reads (`wm + wb + wl` > 64 safe).
 * - Runtime row bounds (`0 <= row < n_store_rows`), `S <= 64`, `m <= U_s`, `pay_end <= rec_end_bit`, and
 *   `Absent-EF-64` `span <= 2048` shared-memory guards (reporting errors via `err_out` rather than OOB reads/writes).
 * - Support for both compact row-group offsets (`rg_base[ng+1] + u32 rec_rel[N+1]`) and direct `u64 row_byte_off[N+1]`
 *   (`rg_base == nullptr`) for `> 4 GiB` row groups and pinned-host minibatch streaming.
 * - Full unified Layer-1 `CSCMGpuPipe` evaluator (`RAW`, `LUT16` precomputed in Warp 0 shared memory, and `INLINE`
 *   across all 16 opcodes + `r_post` + `c_post` + `vt` rounding).
 * - Compiles cleanly under both CuPy NVRTC (`-std=c++17`) and CPU warp emulator `emu.h` (`clang++ -std=c++20`).
 */

#ifndef CSCM_CUDA_EMU
typedef signed char        i8;
typedef unsigned char      u8;
typedef unsigned short     u16;
typedef int                i32;
typedef unsigned int       u32;
typedef long long          i64;
typedef unsigned long long u64;
#define CSCM_DEV    __device__ __forceinline__
#define CSCM_KERNEL extern "C" __global__ void
#endif

#define CSCM_FULL_MASK 0xffffffffu
#define CSCM_SENT_U32  0xffffffffu

/* Error codes reported via `atomicExch(err_out, code)` */
#define CSCM_GPU_ERR_ROW_OOB 1
#define CSCM_GPU_ERR_CORRUPT 2

/* Layer-1 opcodes (matching `src/cscm/_core/val_eval.h`) */
#define CSCM_OP_ROWMUL  1
#define CSCM_OP_COLMUL  2
#define CSCM_OP_MUL     3
#define CSCM_OP_LOG1P   4
#define CSCM_OP_EXPM1   5
#define CSCM_OP_SQRT    6
#define CSCM_OP_ASINH   7
#define CSCM_OP_POW     8
#define CSCM_OP_CLIP    9
#define CSCM_OP_GT     10
#define CSCM_OP_ABS    11
#define CSCM_OP_SIGN   12
#define CSCM_OP_FLOOR  13
#define CSCM_OP_CEIL   14
#define CSCM_OP_RINT   15
#define CSCM_OP_TRUNC  16

#define CSCM_EVAL_RAW     0
#define CSCM_EVAL_LUT16   1
#define CSCM_EVAL_INLINE  2

#define CSCM_VT_F64   0
#define CSCM_VT_F32   1
#define CSCM_VT_INT   2
#define CSCM_VT_BOOL  3

#define CSCM_INV_LN2  1.442695040888963407359924681001892137
#define CSCM_INV_LN10 0.434294481903251827651128918916605082
#define CSCM_LN2      0.693147180559945309417232121458176568
#define CSCM_LN10     2.302585092994045684017991454684364208

/* Fixed 928-byte POD pipeline descriptor matching `CSCM_MAX_OPS = 32` across CPU & GPU. */
#define CSCM_GPU_MAX_OPS 32
struct CSCMGpuPipe {
    double op_args[CSCM_GPU_MAX_OPS];   /*   0..255 */
    double op_args2[CSCM_GPU_MAX_OPS];  /* 256..511 */
    u64    op_vecs[CSCM_GPU_MAX_OPS];   /* 512..767 : `const double*` pointers (0 if NULL) */
    u64    r_post;                      /* 768..775 : `const double*` pointer (0 if NULL) */
    u64    c_post_st;                   /* 776..783 : `const double*` pointer (stored col when !has_dup, else out col) */
    i32    op_codes[CSCM_GPU_MAX_OPS];  /* 784..911 */
    i32    nops;                        /* 912..915 */
    i32    eval_mode;                   /* 916..919 */
    i32    vt;                          /* 920..923 */
    i32    per_slot_row;                /* 924..927 : 1 -> index row vectors by `slot`, 0 -> index by `row` */
};

/* ============================================================================
 * 1. Bounds-Safe Bit Primitives & Warp Collectives
 * ============================================================================ */

CSCM_DEV u64 rd64(const u64* __restrict__ W, u64 nwords, u64 pos) {
    const u64 i = pos >> 6;
    if (i >= nwords) return 0ull;
    const unsigned sh = (unsigned)(pos & 63u);
    const u64 lo = W[i];
    if (sh == 0u) return lo;
    const u64 hi = (i + 1ull < nwords) ? W[i + 1ull] : 0ull;
    return (lo >> sh) | (hi << (64u - sh));
}

CSCM_DEV u64 lowmask(unsigned n) {
    return (n >= 64u) ? ~0ull : ((1ull << n) - 1ull);
}

CSCM_DEV u64 rd(const u64* __restrict__ W, u64 nwords, u64 pos, unsigned n) {
    return n ? (rd64(W, nwords, pos) & lowmask(n)) : 0ull;
}

CSCM_DEV int bw32(u32 x) {
    return x ? (32 - __clz((int)x)) : 0;
}

CSCM_DEV int ef_l(u32 m, u32 u) {
    return (m > 0u && m < u) ? (bw32(u / m) - 1) : 0;
}

CSCM_DEV u64 ef_bits(u32 m, u32 u) {
    if (m == 0u || u == 0u) return 0ull;
    const int l = ef_l(m, u);
    return (u64)m * (u64)l + (u64)m + (u64)((u - 1u) >> l);
}

CSCM_DEV int select32(u32 w, int t) {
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

CSCM_DEV u32 warp_scan_inc(u32 v, int lane) {
#pragma unroll
    for (int d = 1; d < 32; d <<= 1) {
        const u32 up = __shfl_up_sync(CSCM_FULL_MASK, v, (unsigned)d);
        if (lane >= d) v += up;
    }
    return v;
}

CSCM_DEV u64 warp_scan_inc64(u64 v, int lane) {
#pragma unroll
    for (int d = 1; d < 32; d <<= 1) {
        const u64 up = __shfl_up_sync(CSCM_FULL_MASK, v, (unsigned)d);
        if (lane >= d) v += up;
    }
    return v;
}

CSCM_DEV double warp_reduce_sum_f64(double v) {
#pragma unroll
    for (int d = 16; d >= 1; d >>= 1) {
        v += __shfl_xor_sync(CSCM_FULL_MASK, v, d);
    }
    return v;
}

CSCM_DEV i64 warp_reduce_sum_i64(i64 v) {
#pragma unroll
    for (int d = 16; d >= 1; d >>= 1) {
        v += __shfl_xor_sync(CSCM_FULL_MASK, v, d);
    }
    return v;
}

/* ============================================================================
 * 2. Unified Layer-1 `CSCMGpuPipe` Value Evaluator
 * ============================================================================ */

CSCM_DEV double gpu_finish_vt(i32 vt, double v) {
    if (vt == CSCM_VT_F32) v = (double)(float)v;
    else if (vt == CSCM_VT_BOOL) v = (v != 0.0) ? 1.0 : 0.0;
    else if (vt == CSCM_VT_INT) v = trunc(v);
    return (v == 0.0) ? 0.0 : v;
}

CSCM_DEV double gpu_eval_core_only(
    const CSCMGpuPipe* __restrict__ P, i64 r_idx, i32 co, i32 sid, bool has_dup, u32 x
) {
    double v = (double)x;
    const i32 nops = P->nops;
    for (i32 i = 0; i < nops; i++) {
        const i32 code = P->op_codes[i];
        const double a = P->op_args[i];
        const double* vec = reinterpret_cast<const double*>(P->op_vecs[i]);
        switch (code) {
        case CSCM_OP_ROWMUL:
            if (vec) v *= vec[r_idx];
            break;
        case CSCM_OP_COLMUL:
            if (vec) v *= has_dup ? vec[co] : vec[sid];
            break;
        case CSCM_OP_MUL:
            v *= a;
            break;
        case CSCM_OP_LOG1P:
            v = log1p(v);
            if (a == 2.0) v *= CSCM_INV_LN2;
            else if (a == 10.0) v *= CSCM_INV_LN10;
            break;
        case CSCM_OP_EXPM1:
            if (a == 2.0) v *= CSCM_LN2;
            else if (a == 10.0) v *= CSCM_LN10;
            v = expm1(v);
            break;
        case CSCM_OP_SQRT:
            v = sqrt(v);
            break;
        case CSCM_OP_ASINH:
            v = asinh(v);
            break;
        case CSCM_OP_POW:
            v = pow(v, a);
            break;
        case CSCM_OP_CLIP: {
            const double hi = P->op_args2[i];
            if (v < a) v = a;
            if (v > hi) v = hi;
            break;
        }
        case CSCM_OP_GT: {
            const double thr = vec ? vec[r_idx] : a;
            v = (v > thr) ? 1.0 : 0.0;
            break;
        }
        case CSCM_OP_ABS:
            v = fabs(v);
            break;
        case CSCM_OP_SIGN:
            v = (v > 0.0) ? 1.0 : ((v < 0.0) ? -1.0 : 0.0);
            break;
        case CSCM_OP_FLOOR:
            v = floor(v);
            break;
        case CSCM_OP_CEIL:
            v = ceil(v);
            break;
        case CSCM_OP_RINT:
            v = rint(v);
            break;
        case CSCM_OP_TRUNC:
            v = trunc(v);
            break;
        default:
            break;
        }
    }
    return v;
}

CSCM_DEV double gpu_eval_row_scalar(const CSCMGpuPipe* __restrict__ P, i64 r_idx, u32 x) {
    double v = gpu_eval_core_only(P, r_idx, 0, 0, false, x);
    if (P->r_post) {
        const double* rp = reinterpret_cast<const double*>(P->r_post);
        v *= rp[r_idx];
    }
    if (!P->c_post_st) {
        v = gpu_finish_vt(P->vt, v);
    }
    return v;
}

CSCM_DEV double gpu_eval_entry(
    const CSCMGpuPipe* __restrict__ P, const double* __restrict__ sh_lut,
    i64 r_idx, i32 co, i32 sid, bool has_dup, u32 x
) {
    if (!P || P->eval_mode == CSCM_EVAL_RAW) {
        return (double)x;
    }
    if (P->eval_mode == CSCM_EVAL_LUT16) {
        double v = (x < 16u) ? sh_lut[x] : gpu_eval_row_scalar(P, r_idx, x);
        if (P->c_post_st) {
            const double* cp = reinterpret_cast<const double*>(P->c_post_st);
            const double cm = has_dup ? cp[co] : cp[sid];
            v = gpu_finish_vt(P->vt, v * cm);
        }
        return v;
    }
    double v = gpu_eval_core_only(P, r_idx, co, sid, has_dup, x);
    if (P->r_post) {
        const double* rp = reinterpret_cast<const double*>(P->r_post);
        v *= rp[r_idx];
    }
    if (P->c_post_st) {
        const double* cp = reinterpret_cast<const double*>(P->c_post_st);
        v *= has_dup ? cp[co] : cp[sid];
    }
    return gpu_finish_vt(P->vt, v);
}

/* ============================================================================
 * 3. Hardened S2c Record Header & 64-Entry Sub-Chunk Decoder
 * ============================================================================ */

template <int NWARPS>
struct CSCMShared {
    u64    seg_pos[64];
    u32    seg_m[64];
    u32    elem_off[65];
    u32    chunk_off[65];
    u8     dtag[64];
    u8     active_segs[64];
    u32    n_act;
    double lut[16];
    u32    ovf_v[NWARPS][64]; /* 64 u32 = 2,048 bits per warp */
};

CSCM_DEV bool cscm_row_bounds(
    const u64* __restrict__ rg_base,
    const void* __restrict__ rec_off,
    const i32* __restrict__ stored_of_row,
    i32 n_store_rows, i32 RG, i32 row,
    u64 nwords, u64& b0, u64& b1, i32* err_out
) {
    if (row < 0 || row >= n_store_rows) {
        if (err_out) atomicExch(err_out, CSCM_GPU_ERR_ROW_OOB);
        b0 = 0ull;
        b1 = 0ull;
        return false;
    }
    const i32 st_row = stored_of_row ? stored_of_row[row] : row;
    if (st_row < 0 || st_row >= n_store_rows) {
        if (err_out) atomicExch(err_out, CSCM_GPU_ERR_CORRUPT);
        b0 = 0ull;
        b1 = 0ull;
        return false;
    }
    if (rg_base != nullptr) {
        const u32* rel = reinterpret_cast<const u32*>(rec_off);
        b0 = rg_base[st_row / RG] + (u64)rel[st_row];
        b1 = rg_base[(st_row + 1) / RG] + (u64)rel[st_row + 1];
    } else {
        const u64* rbo = reinterpret_cast<const u64*>(rec_off);
        b0 = rbo[st_row];
        b1 = rbo[st_row + 1];
    }
    if (b1 < b0 || b1 > nwords * 8ull) {
        if (err_out) atomicExch(err_out, CSCM_GPU_ERR_CORRUPT);
        b0 = 0ull;
        b1 = 0ull;
        return false;
    }
    return true;
}

template <int NWARPS>
CSCM_DEV void cscm_warp0_parse_cell(
    CSCMShared<NWARPS>& sh,
    const u64* __restrict__ W, u64 nwords,
    const u64* __restrict__ rg_base, const void* __restrict__ rec_off,
    const i32* __restrict__ stored_of_row,
    const u8* __restrict__ wm_arr, const u8* __restrict__ wl_arr,
    const i32* __restrict__ seg_lo,
    i32 n_store_rows, i32 S, i32 nd, i32 RG,
    i32 row, i64 r_idx, const i32* __restrict__ seg_keep,
    const CSCMGpuPipe* __restrict__ pipe, i32* err_out, int lane
) {
    if (pipe && pipe->eval_mode == CSCM_EVAL_LUT16 && lane < 16) {
        sh.lut[lane] = (lane == 0) ? 0.0 : gpu_eval_row_scalar(pipe, r_idx, (u32)lane);
    }

    if (S <= 0 || S > 64 || nd < 0 || nd > S) {
        if (lane == 0) {
            sh.elem_off[0] = 0u;
            if (S >= 0 && S <= 64) sh.elem_off[S] = 0u;
            sh.chunk_off[0] = 0u;
            sh.n_act = 0u;
            if (S > 64 || S < 0 || nd < 0 || nd > S) {
                if (err_out) atomicExch(err_out, CSCM_GPU_ERR_CORRUPT);
            }
        }
        return;
    }

    u64 b0 = 0ull, b1 = 0ull;
    const bool row_ok = cscm_row_bounds(rg_base, rec_off, stored_of_row, n_store_rows, RG, row, nwords, b0, b1, err_out);
    if (!row_ok || b0 == b1) {
        if (lane == 0) {
            sh.elem_off[S] = 0u;
            sh.chunk_off[0] = 0u;
            sh.n_act = 0u;
        }
        return;
    }

    const u64 rec = b0 * 8ull;
    const u64 rec_end = b1 * 8ull;
    const u64 smask = rd(W, nwords, rec, (unsigned)S);

    const int s0 = lane;
    const bool p0 = (s0 < S) && (((smask >> s0) & 1ull) != 0ull);
    const u32 eb0 = p0 ? ((u32)wm_arr[s0] + (s0 >= nd ? 2u : 0u) + (u32)wl_arr[s0]) : 0u;
    const u32 inc_eb0 = warp_scan_inc(eb0, lane);
    const u32 tab_off0 = inc_eb0 - eb0;
    const u32 tot_eb0 = __shfl_sync(CSCM_FULL_MASK, inc_eb0, 31);

    const int s1 = lane + 32;
    const bool p1 = (s1 < S) && (((smask >> s1) & 1ull) != 0ull);
    const u32 eb1 = p1 ? ((u32)wm_arr[s1] + (s1 >= nd ? 2u : 0u) + (u32)wl_arr[s1]) : 0u;
    const u32 inc_eb1 = warp_scan_inc(eb1, lane);
    const u32 tab_off1 = tot_eb0 + inc_eb1 - eb1;
    const u32 tot_tab = tot_eb0 + __shfl_sync(CSCM_FULL_MASK, inc_eb1, 31);

    const u64 pay_base = rec + (u64)S + (u64)tot_tab;

    u32 m0 = 0u, L0 = 0u;
    u8 dt0 = 2u;
    bool bad = false;
    if (p0) {
        const u32 wm = wm_arr[s0], wb = (s0 >= nd) ? 2u : 0u, wl = wl_arr[s0];
        if (wm > 32u || wl < 1u || wl > 32u) {
            bad = true;
        } else {
            const u64 pbit = rec + (u64)S + (u64)tab_off0;
            m0 = (wm ? (u32)rd(W, nwords, pbit, wm) : 0u) + 1u;
            dt0 = wb ? (u8)rd(W, nwords, pbit + wm, 2u) : 2u;
            L0 = (u32)rd(W, nwords, pbit + wm + wb, wl);
            const u32 U0 = (u32)(seg_lo[s0 + 1] - seg_lo[s0]);
            if (m0 > U0) bad = true;
        }
    }
    const u64 inc_L0 = warp_scan_inc64((u64)L0, lane);
    const u32 inc_m0 = warp_scan_inc(m0, lane);
    const bool kp0 = p0 && (seg_keep == nullptr || seg_keep[s0] != 0);
    const u32 chk0 = kp0 ? ((m0 + 63u) >> 6) : 0u;
    const u32 inc_chk0 = warp_scan_inc(chk0, lane);
    const u32 act_mask0 = __ballot_sync(CSCM_FULL_MASK, kp0);
    const u32 act_idx0 = (u32)__popc(act_mask0 & ((1u << lane) - 1u));
    const u32 n_act0 = (u32)__popc(act_mask0);

    if (s0 < S) {
        sh.seg_pos[s0] = pay_base + (inc_L0 - (u64)L0);
        sh.seg_m[s0] = m0;
        sh.elem_off[s0] = inc_m0 - m0;
        sh.dtag[s0] = dt0;
        if (kp0) {
            sh.active_segs[act_idx0] = (u8)s0;
            sh.chunk_off[act_idx0] = inc_chk0 - chk0;
        }
    }
    u64 tot_L = __shfl_sync(CSCM_FULL_MASK, inc_L0, 31);
    u32 tot_m = __shfl_sync(CSCM_FULL_MASK, inc_m0, 31);
    u32 tot_chk = __shfl_sync(CSCM_FULL_MASK, inc_chk0, 31);
    u32 n_act = n_act0;

    if (S > 32) {
        u32 m1 = 0u, L1 = 0u;
        u8 dt1 = 2u;
        if (p1) {
            const u32 wm = wm_arr[s1], wb = (s1 >= nd) ? 2u : 0u, wl = wl_arr[s1];
            if (wm > 32u || wl < 1u || wl > 32u) {
                bad = true;
            } else {
                const u64 pbit = rec + (u64)S + (u64)tab_off1;
                m1 = (wm ? (u32)rd(W, nwords, pbit, wm) : 0u) + 1u;
                dt1 = wb ? (u8)rd(W, nwords, pbit + wm, 2u) : 2u;
                L1 = (u32)rd(W, nwords, pbit + wm + wb, wl);
                const u32 U1 = (u32)(seg_lo[s1 + 1] - seg_lo[s1]);
                if (m1 > U1) bad = true;
            }
        }
        const u64 inc_L1 = warp_scan_inc64((u64)L1, lane);
        const u32 inc_m1 = warp_scan_inc(m1, lane);
        const bool kp1 = p1 && (seg_keep == nullptr || seg_keep[s1] != 0);
        const u32 chk1 = kp1 ? ((m1 + 63u) >> 6) : 0u;
        const u32 inc_chk1 = warp_scan_inc(chk1, lane);
        const u32 act_mask1 = __ballot_sync(CSCM_FULL_MASK, kp1);
        const u32 act_idx1 = n_act0 + (u32)__popc(act_mask1 & ((1u << lane) - 1u));
        const u32 n_act1 = (u32)__popc(act_mask1);

        if (s1 < S) {
            sh.seg_pos[s1] = pay_base + tot_L + (inc_L1 - (u64)L1);
            sh.seg_m[s1] = m1;
            sh.elem_off[s1] = tot_m + inc_m1 - m1;
            sh.dtag[s1] = dt1;
            if (kp1) {
                sh.active_segs[act_idx1] = (u8)s1;
                sh.chunk_off[act_idx1] = tot_chk + inc_chk1 - chk1;
            }
        }
        tot_L += __shfl_sync(CSCM_FULL_MASK, inc_L1, 31);
        tot_m += __shfl_sync(CSCM_FULL_MASK, inc_m1, 31);
        tot_chk += __shfl_sync(CSCM_FULL_MASK, inc_chk1, 31);
        n_act += n_act1;
    }

    if (pay_base > rec_end || tot_L > (rec_end - pay_base)) {
        bad = true;
    }
    const bool any_bad = (__ballot_sync(CSCM_FULL_MASK, bad) != 0u);
    if (lane == 0) {
        if (any_bad) {
            sh.elem_off[S] = 0u;
            sh.chunk_off[0] = 0u;
            sh.n_act = 0u;
            if (err_out) atomicExch(err_out, CSCM_GPU_ERR_CORRUPT);
        } else {
            sh.elem_off[S] = tot_m;
            sh.chunk_off[n_act] = tot_chk;
            sh.n_act = n_act;
        }
    }
}

CSCM_DEV void cscm_decode_subchunk(
    const u64* __restrict__ W, u64 nwords, u64 q, u32 U, u32 m, u8 dtag, u32 c, int lane,
    volatile u32* sv, i32* err_out,
    u32& id0, u32& id1, u32& v0, u32& v1, u32& e_out
) {
    if (m == 0u || U == 0u || m > U) {
        if (err_out && m > U) atomicExch(err_out, CSCM_GPU_ERR_CORRUPT);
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

    if (dtag == 3u) {
        const u32 z = U - m;
        if (z == 0u) {
            id0 = o + (u32)lane;
            id1 = o + (u32)lane + 32u;
            vpos = q;
        } else {
            const u32 pcw3 = (m > 64u) ? (u32)bw32(U - 1u) : 0u;
            const u32 g_lo = (c == 0u || pcw3 == 0u) ? 0u : (u32)rd(W, nwords, q + (u64)(c - 1u) * pcw3, pcw3);
            const u32 g_hi = (c < ncp && pcw3 > 0u) ? (u32)rd(W, nwords, q + (u64)c * pcw3, pcw3) : U;
            if (g_hi < g_lo || g_hi > U || (g_hi - g_lo) > 2048u) {
                if (err_out && lane == 0) atomicExch(err_out, CSCM_GPU_ERR_CORRUPT);
                e_out = 0u;
                return;
            }
            const u32 span = g_hi - g_lo;
            const u64 ef_pos = q + (u64)ncp * pcw3;
            vpos = ef_pos + ef_bits(z, U);

            const u32 b_off0 = (u32)lane * 32u;
            const u32 b_off1 = (u32)(lane + 32) * 32u;
            sv[lane] = (b_off0 >= span) ? 0u : ((span - b_off0 >= 32u) ? ~0u : (u32)lowmask(span - b_off0));
            sv[lane + 32] = (b_off1 >= span) ? 0u : ((span - b_off1 >= 32u) ? ~0u : (u32)lowmask(span - b_off1));
            __threadfence_block();
            __syncwarp();

            const u32 l_a = (u32)ef_l(z, U);
            const u64 hi_a = ef_pos + (u64)z * l_a;
            const u32 hlen_a = z + ((U - 1u) >> l_a);
            u32 seen_a = 0u;
            for (u32 cur_a = 0u; seen_a < z && cur_a < hlen_a; cur_a += 1024u) {
                const u32 ba = cur_a + (u32)lane * 32u;
                u32 wa = (ba < hlen_a) ? (u32)rd(W, nwords, hi_a + ba, (hlen_a - ba < 32u) ? (hlen_a - ba) : 32u) : 0u;
                const u32 cnta = (u32)__popc(wa);
                const u32 inca = warp_scan_inc(cnta, lane);
                const u32 tota = __shfl_sync(CSCM_FULL_MASK, inca, 31);
                if (tota > 0u) {
                    const u32 r_base = seen_a + inca - cnta;
                    for (u32 t = 0u; wa; wa &= wa - 1u, t++) {
                        const u32 elem_i = r_base + t;
                        if (elem_i < z) {
                            const u32 bit_in_w = (u32)(__ffs((int)wa) - 1);
                            const u32 pos_hi = ba + bit_in_w;
                            const u32 lo_b = l_a ? (u32)rd(W, nwords, ef_pos + (u64)elem_i * l_a, l_a) : 0u;
                            const u32 aval = ((pos_hi - elem_i) << l_a) | lo_b;
                            if (aval >= g_lo && aval < g_hi) {
                                const u32 rel = aval - g_lo;
                                atomicAnd((u32*)&sv[rel >> 5], ~(1u << (rel & 31u)));
                            }
                        }
                    }
                    seen_a += tota;
                }
            }
            __threadfence_block();
            __syncwarp();

            /* Select set bits across `sv[0..31]` (and `sv[32..63]` if `span > 1024`) */
            u32 seen_p = 0u;
            const int n_win = (span > 1024u) ? 2 : 1;
            for (int win = 0; win < n_win; win++) {
                const u32 w = sv[win * 32 + lane];
                const u32 cnt = (u32)__popc(w);
                const u32 inc = warp_scan_inc(cnt, lane);
                const u32 tot = __shfl_sync(CSCM_FULL_MASK, inc, 31);
                if (tot > 0u) {
#pragma unroll
                    for (int h = 0; h < 2; h++) {
                        const u32 idx = (u32)lane + 32u * (u32)h;
                        const bool take = (idx < e) && (idx >= seen_p) && (idx < seen_p + tot);
                        const u32 target = take ? (idx - seen_p) : 0u;
                        int src = 0;
#pragma unroll
                        for (int step = 16; step >= 1; step >>= 1) {
                            const u32 probe = __shfl_sync(CSCM_FULL_MASK, inc, src + step - 1);
                            if (take && probe <= target) src += step;
                        }
                        const u32 prev = __shfl_sync(CSCM_FULL_MASK, inc, src > 0 ? src - 1 : 0);
                        const u32 sw = __shfl_sync(CSCM_FULL_MASK, w, src);
                        if (take) {
                            const u32 p_prev = src > 0 ? prev : 0u;
                            const u32 bitpos = g_lo + (u32)(win * 1024 + src * 32) + (u32)select32(sw, (int)(target - p_prev));
                            if (h == 0) id0 = (bitpos < U) ? bitpos : (U - 1u);
                            else id1 = (bitpos < U) ? bitpos : (U - 1u);
                        }
                    }
                    seen_p += tot;
                }
            }
            __threadfence_block();
            __syncwarp();
        }
    } else {
        u64 sbase = q, lo_pos = 0ull, u_pos = 0ull;
        u32 slen = 0u, start_bit = 0u, skip_ones = 0u, l = 0u;
        u32 cr_k = 0u, u_tot = 0u, prev_id = 0xFFFFFFFFu;

        if (dtag == 2u) {
            const bool has_pchk = (m > 64u) && (U > 1024u);
            const u32 pcw = has_pchk ? (u32)bw32(U - 1u) : 0u;
            const u64 bpos = q + (u64)ncp * pcw;
            sbase = bpos;
            slen = U;
            vpos = bpos + U;
            if (has_pchk) {
                start_bit = (c == 0u) ? 0u : (u32)rd(W, nwords, q + (u64)(c - 1u) * pcw, pcw);
                if (start_bit > U) start_bit = U;
                skip_ones = 0u;
            } else {
                start_bit = 0u;
                skip_ones = o;
            }
        } else if (dtag == 1u) {
            l = (m < U) ? (u32)(bw32(U / m) - 1) : 0u;
            const u32 max_hq = (U - 1u) >> l;
            const u32 hlen = m + max_hq;
            lo_pos = q;
            const u64 cpos = lo_pos + (u64)m * l;
            const u32 pcw = (m > 64u) ? (u32)bw32(max_hq) : 0u;
            const u64 hi_pos = cpos + (u64)ncp * pcw;
            sbase = hi_pos;
            slen = hlen;
            vpos = hi_pos + hlen;
            const u32 q_base = (c == 0u || pcw == 0u) ? 0u : (u32)rd(W, nwords, cpos + (u64)(c - 1u) * pcw, pcw);
            start_bit = (q_base + o <= hlen) ? (q_base + o) : hlen;
            skip_ones = 0u;
        } else {
            cr_k = (u32)rd(W, nwords, q, 4u);
            if (cr_k > 15u) cr_k = 15u;
            u_tot = (m > 64u) ? (u32)rd(W, nwords, q + 4ull, 16u) : 0u;
            const u64 cp_pos = q + 4ull + (m > 64u ? 16ull : 0ull);
            lo_pos = cp_pos + 32ull * ncp;
            u_pos = lo_pos + (u64)m * cr_k;
            u32 u_sub = 0u;
            if (c > 0u) {
                const u32 cp = (u32)rd(W, nwords, cp_pos + 32ull * (c - 1u), 32u);
                prev_id = cp & 0xFFFFu;
                u_sub = cp >> 16;
            }
            sbase = u_pos + u_sub;
            slen = (m > 64u) ? ((u_tot >= u_sub) ? (u_tot - u_sub) : 0u) : 65536u;
            start_bit = 0u;
            skip_ones = 0u;
        }

        u32 pos0 = 0u, pos1 = 0u;
        u32 seen = 0u;
        const u32 need_end = skip_ones + e;
        u32 cur = start_bit;
        while (seen < need_end && cur < slen) {
            const u32 b = cur + (u32)lane * 32u;
            const u32 w = (b < slen) ? (u32)rd(W, nwords, sbase + b, (slen - b < 32u) ? (slen - b) : 32u) : 0u;
            const u32 cnt = (u32)__popc(w);
            const u32 inc = warp_scan_inc(cnt, lane);
            const u32 tot = __shfl_sync(CSCM_FULL_MASK, inc, 31);
            if (tot > 0u) {
#pragma unroll
                for (int h = 0; h < 2; h++) {
                    const u32 idx = (u32)lane + 32u * (u32)h;
                    const u32 want = skip_ones + idx;
                    const bool take = (idx < e) && (want >= seen) && (want < seen + tot);
                    const u32 target = take ? (want - seen) : 0u;
                    int src = 0;
#pragma unroll
                    for (int step = 16; step >= 1; step >>= 1) {
                        const u32 probe = __shfl_sync(CSCM_FULL_MASK, inc, src + step - 1);
                        if (take && probe <= target) src += step;
                    }
                    const u32 prev = __shfl_sync(CSCM_FULL_MASK, inc, src > 0 ? src - 1 : 0);
                    const u32 sw = __shfl_sync(CSCM_FULL_MASK, w, src);
                    if (take) {
                        const u32 p_prev = src > 0 ? prev : 0u;
                        const u32 bitpos = cur + (u32)src * 32u + (u32)select32(sw, (int)(target - p_prev));
                        if (h == 0) pos0 = bitpos;
                        else pos1 = bitpos;
                    }
                }
                seen += tot;
            }
            cur += 1024u;
        }

        if (dtag == 2u) {
            id0 = (pos0 < U) ? pos0 : (U - 1u);
            id1 = (pos1 < U) ? pos1 : (U - 1u);
        } else if (dtag == 1u) {
            if ((u32)lane < e) {
                const u32 el0 = o + (u32)lane;
                const u32 raw0 = ((pos0 - el0) << l) | (l ? (u32)rd(W, nwords, lo_pos + (u64)el0 * l, l) : 0u);
                id0 = (raw0 < U) ? raw0 : (U - 1u);
            }
            if ((u32)lane + 32u < e) {
                const u32 el1 = o + (u32)lane + 32u;
                const u32 raw1 = ((pos1 - el1) << l) | (l ? (u32)rd(W, nwords, lo_pos + (u64)el1 * l, l) : 0u);
                id1 = (raw1 < U) ? raw1 : (U - 1u);
            }
        } else {
            const u32 last_pos = (e <= 32u) ? __shfl_sync(CSCM_FULL_MASK, pos0, (int)(e - 1u))
                                            : __shfl_sync(CSCM_FULL_MASK, pos1, (int)(e - 33u));
            vpos = (m > 64u) ? (u_pos + u_tot) : (sbase + (u64)last_pos + 1ull);
            const u32 rem0 = (cr_k && (u32)lane < e) ? (u32)rd(W, nwords, lo_pos + (u64)(o + (u32)lane) * cr_k, cr_k) : 0u;
            const u32 rem1 = (cr_k && (u32)lane + 32u < e)
                                 ? (u32)rd(W, nwords, lo_pos + (u64)(o + (u32)lane + 32u) * cr_k, cr_k)
                                 : 0u;
            const u32 scan0 = warp_scan_inc(rem0, lane);
            const u32 scan1 = __shfl_sync(CSCM_FULL_MASK, scan0, 31) + warp_scan_inc(rem1, lane);
            const u32 base_id = prev_id + 1u;
            if ((u32)lane < e) {
                const u32 j0 = (u32)lane;
                const u32 raw0 = base_id + scan0 + j0 + ((pos0 - j0) << cr_k);
                id0 = (raw0 < U) ? raw0 : (U - 1u);
            }
            if ((u32)lane + 32u < e) {
                const u32 j1 = (u32)lane + 32u;
                const u32 raw1 = base_id + scan1 + j1 + ((pos1 - j1) << cr_k);
                id1 = (raw1 < U) ? raw1 : (U - 1u);
            }
        }
    }

    /* Value block decode (<= 2 unary planes + Q2 sub-chunk checkpoints + compact overflow patches) */
    v0 = 1u;
    v1 = 1u;
    const u32 vhdr = (u32)rd(W, nwords, vpos, 7u);
    if ((vhdr & 1u) == 0u) {
        const u32 k = (vhdr >> 1) & 7u;
        const u32 np_u = (vhdr >> 4) & 3u;
        const bool has_ovf = ((vhdr >> 6) & 1u) != 0u;
        const u64 rpos = vpos + 7ull;

        const u64 my_rem = ((u32)lane < k) ? rd(W, nwords, rpos + (u64)lane * m + o, e) : 0ull;
        u32 r0 = 0u, r1 = 0u;
        for (u32 b = 0u; b < k; b++) {
            const u64 rw = __shfl_sync(CSCM_FULL_MASK, my_rem, (int)b);
            r0 |= ((u32)(rw >> lane) & 1u) << b;
            r1 |= ((u32)(rw >> (lane + 32)) & 1u) << b;
        }

        const u64 qpos = rpos + (u64)k * m;
        u32 q0 = 0u, q1 = 0u;
        u64 opos = qpos;
        const u32 idx_w = (m > 1u) ? (u32)bw32(m - 1u) : 0u;

        if (np_u == 1u) {
            const u64 E1 = rd(W, nwords, qpos + o, e);
            q0 = (u32)((E1 >> lane) & 1ull);
            q1 = (u32)((E1 >> (lane + 32)) & 1ull);
            opos = qpos + m;
        } else if (np_u == 2u) {
            u32 q1_cnt = (idx_w ? (u32)rd(W, nwords, qpos, idx_w) : 0u) + 1u;
            if (q1_cnt > m) {
                q1_cnt = m;
                if (err_out && lane == 0) atomicExch(err_out, CSCM_GPU_ERR_CORRUPT);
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
            const u32 b1 = (u32)((E1 >> (lane + 32)) & 1ull);
            q0 = b0 ? (1u + (u32)((X2 >> __popcll(E1 & ((1ull << lane) - 1ull))) & 1ull)) : 0u;
            q1 = b1 ? (1u + (u32)((X2 >> __popcll(E1 & ((1ull << (lane + 32)) - 1ull))) & 1ull)) : 0u;
            opos = q2pos + q1_cnt;
        }
        v0 = 1u + r0 + (q0 << k);
        v1 = 1u + r1 + (q1 << k);

        if (has_ovf) {
            u32 n_ovf = (idx_w ? (u32)rd(W, nwords, opos, idx_w) : 0u) + 1u;
            if (n_ovf > m) {
                n_ovf = m;
                if (err_out && lane == 0) atomicExch(err_out, CSCM_GPU_ERR_CORRUPT);
            }
            const u32 vw_code = (u32)rd(W, nwords, opos + idx_w, 5u);
            const u32 val_w = (vw_code == 31u) ? 32u : vw_code;
            const u32 pe = idx_w + val_w;
            const u64 pbase = opos + idx_w + 5ull;
            const u32 vmax_base = (np_u + 1u) << k;

            u32 p0 = 0u;
            if (n_ovf > 32u && c > 0u) {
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
                p0 = __shfl_sync(CSCM_FULL_MASK, p0, 0);
            }

            const u32 pi = p0 + (u32)lane;
            const u64 raw_p = (pi < n_ovf && pe > 0u) ? rd(W, nwords, pbase + (u64)pi * pe, pe) : 0ull;
            const u32 p_idx = (pi < n_ovf) ? (idx_w ? (u32)(raw_p & lowmask(idx_w)) : 0u) : CSCM_SENT_U32;
            const bool hit = (p_idx >= o) && (p_idx < o + e);
            if (__ballot_sync(CSCM_FULL_MASK, hit) != 0u) {
                sv[lane] = v0;
                sv[lane + 32] = v1;
                __threadfence_block();
                __syncwarp();
                if (hit) {
                    const u32 extra = val_w ? (u32)((raw_p >> idx_w) & lowmask(val_w)) : 0u;
                    sv[p_idx - o] = vmax_base + 1u + extra;
                }
                u32 last_idx = __shfl_sync(CSCM_FULL_MASK, p_idx, 31);
                u32 cur_p = p0 + 32u;
                while (cur_p < n_ovf && last_idx < o + e) {
                    const u32 pi2 = cur_p + (u32)lane;
                    const u64 rp2 = (pi2 < n_ovf && pe > 0u) ? rd(W, nwords, pbase + (u64)pi2 * pe, pe) : 0ull;
                    const u32 px2 = (pi2 < n_ovf) ? (idx_w ? (u32)(rp2 & lowmask(idx_w)) : 0u) : CSCM_SENT_U32;
                    if (px2 >= o && px2 < o + e) {
                        const u32 ex2 = val_w ? (u32)((rp2 >> idx_w) & lowmask(val_w)) : 0u;
                        sv[px2 - o] = vmax_base + 1u + ex2;
                    }
                    last_idx = __shfl_sync(CSCM_FULL_MASK, px2, 31);
                    cur_p += 32u;
                }
                __threadfence_block();
                __syncwarp();
                v0 = sv[lane];
                v1 = sv[lane + 32];
                __syncwarp();
            }
        }
    }
}

/* ============================================================================
 * 4. Dense (`T1`/`T2`), Sparse CSR (`T4_csr`), & Token (`T4_tok`) Batch Kernels
 * ============================================================================ */

template <int MODE, int NWARPS, typename OutT>
CSCM_DEV void cscm_batch_impl(
    const u64* __restrict__ W, u64 nwords,
    const u64* __restrict__ rg_base, const void* __restrict__ rec_off,
    const i32* __restrict__ stored_of_row,
    const u8* __restrict__ wm_arr, const u8* __restrict__ wl_arr,
    const i32* __restrict__ seg_lo,
    i32 n_store_rows, i32 S, i32 nd, i32 RG,
    const i32* __restrict__ rows, i32 nslot,
    const i32* __restrict__ col_or_sos, const i32* __restrict__ seg_keep,
    const i64* __restrict__ dup_ptr, const i32* __restrict__ dup_cols,
    const CSCMGpuPipe* __restrict__ pipe,
    OutT* __restrict__ out_dense, i64 ncol,
    const i64* __restrict__ out_indptr, i32* __restrict__ out_idx, OutT* __restrict__ out_val,
    const i32* __restrict__ d_max_tok, i32* __restrict__ tok_ids, OutT* __restrict__ tok_vals, i32* __restrict__ lengths,
    i32* __restrict__ err_out
) {
    __shared__ CSCMShared<NWARPS> sh;
    const i32 slot = (i32)blockIdx.x;
    if (slot >= nslot) return;
    const int lane = (int)(threadIdx.x & 31u);
    const int wid = (int)(threadIdx.x >> 5);
    const i32 row = rows ? rows[slot] : slot;
    const i64 r_idx = (pipe && pipe->per_slot_row) ? (i64)slot : (i64)row;
    const bool has_dup = (dup_ptr != nullptr);

    if (wid == 0) {
        cscm_warp0_parse_cell<NWARPS>(
            sh, W, nwords, rg_base, rec_off, stored_of_row, wm_arr, wl_arr, seg_lo,
            n_store_rows, S, nd, RG, row, r_idx, (MODE == 0) ? seg_keep : nullptr, pipe, err_out, lane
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
            const u32 cell_m = (S > 0 && S <= 64) ? sh.elem_off[S] : 0u;
            const u32 cap = (max_tok > 0) ? (u32)max_tok : 0u;
            lengths[slot] = (i32)(cell_m < cap ? cell_m : cap);
        }
    }

    const u32 warp_global = (u32)blockIdx.y * (u32)NWARPS + (u32)wid;
    const u32 warp_stride = (u32)gridDim.y * (u32)NWARPS;

    for (u32 cid = warp_global; cid < total_chunks; cid += warp_stride) {
        u32 lo_k = 0u, hi_k = n_act;
        while (lo_k + 1u < hi_k) {
            const u32 mid = (lo_k + hi_k) >> 1;
            if (sh.chunk_off[mid] <= cid) lo_k = mid;
            else hi_k = mid;
        }
        const int s = (int)sh.active_segs[lo_k];
        const u32 c = cid - sh.chunk_off[lo_k];
        const i32 lo_gene = seg_lo[s];
        const u32 U = (u32)(seg_lo[s + 1] - lo_gene);
        const u32 m = sh.seg_m[s];

        u32 id0, id1, v0, v1, e;
        cscm_decode_subchunk(W, nwords, sh.seg_pos[s], U, m, sh.dtag[s], c, lane, sh.ovf_v[wid], err_out,
                             id0, id1, v0, v1, e);

        const u32 o = c * 64u;
#pragma unroll
        for (int half = 0; half < 2; half++) {
            const u32 j_in = (u32)lane + (u32)(half * 32);
            if (j_in < e) {
                const u32 id_h = (half == 0) ? id0 : id1;
                const u32 v_h = (half == 0) ? v0 : v1;
                const i32 sid = lo_gene + (i32)id_h;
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
        const i32 cell_m = (S > 0 && S <= 64) ? (i32)sh.elem_off[S] : 0;
        const i32 start_pad = (cell_m < max_tok) ? cell_m : max_tok;
        const i32 tid_all = (i32)blockIdx.y * (NWARPS * 32) + (i32)threadIdx.x;
        const i32 stride_all = (i32)gridDim.y * (NWARPS * 32);
        for (i32 t = start_pad + tid_all; t < max_tok; t += stride_all) {
            tok_ids[tok_row_base + t] = -1;
            tok_vals[tok_row_base + t] = (OutT)0;
        }
    }
}

CSCM_KERNEL cscm_dense_4w_f32(
    const u64* __restrict__ W, u64 nwords, const u64* __restrict__ rg_base, const void* __restrict__ rec_off,
    const i32* __restrict__ stored_of_row, const u8* __restrict__ wm_arr, const u8* __restrict__ wl_arr,
    const i32* __restrict__ seg_lo, i32 n_store_rows, i32 S, i32 nd, i32 RG,
    const i32* __restrict__ rows, i32 nslot, const i32* __restrict__ colmap, const i32* __restrict__ seg_keep,
    const i64* __restrict__ dup_ptr, const i32* __restrict__ dup_cols,
    const CSCMGpuPipe* __restrict__ pipe, float* __restrict__ out, i64 ncol, i32* __restrict__ err_out
) {
    cscm_batch_impl<0, 4, float>(W, nwords, rg_base, rec_off, stored_of_row, wm_arr, wl_arr, seg_lo,
                                 n_store_rows, S, nd, RG, rows, nslot, colmap, seg_keep, dup_ptr, dup_cols,
                                 pipe, out, ncol, nullptr, nullptr, nullptr, nullptr, nullptr, nullptr, nullptr, err_out);
}

CSCM_KERNEL cscm_dense_8w_f32(
    const u64* __restrict__ W, u64 nwords, const u64* __restrict__ rg_base, const void* __restrict__ rec_off,
    const i32* __restrict__ stored_of_row, const u8* __restrict__ wm_arr, const u8* __restrict__ wl_arr,
    const i32* __restrict__ seg_lo, i32 n_store_rows, i32 S, i32 nd, i32 RG,
    const i32* __restrict__ rows, i32 nslot, const i32* __restrict__ colmap, const i32* __restrict__ seg_keep,
    const i64* __restrict__ dup_ptr, const i32* __restrict__ dup_cols,
    const CSCMGpuPipe* __restrict__ pipe, float* __restrict__ out, i64 ncol, i32* __restrict__ err_out
) {
    cscm_batch_impl<0, 8, float>(W, nwords, rg_base, rec_off, stored_of_row, wm_arr, wl_arr, seg_lo,
                                 n_store_rows, S, nd, RG, rows, nslot, colmap, seg_keep, dup_ptr, dup_cols,
                                 pipe, out, ncol, nullptr, nullptr, nullptr, nullptr, nullptr, nullptr, nullptr, err_out);
}

CSCM_KERNEL cscm_dense_4w_f64(
    const u64* __restrict__ W, u64 nwords, const u64* __restrict__ rg_base, const void* __restrict__ rec_off,
    const i32* __restrict__ stored_of_row, const u8* __restrict__ wm_arr, const u8* __restrict__ wl_arr,
    const i32* __restrict__ seg_lo, i32 n_store_rows, i32 S, i32 nd, i32 RG,
    const i32* __restrict__ rows, i32 nslot, const i32* __restrict__ colmap, const i32* __restrict__ seg_keep,
    const i64* __restrict__ dup_ptr, const i32* __restrict__ dup_cols,
    const CSCMGpuPipe* __restrict__ pipe, double* __restrict__ out, i64 ncol, i32* __restrict__ err_out
) {
    cscm_batch_impl<0, 4, double>(W, nwords, rg_base, rec_off, stored_of_row, wm_arr, wl_arr, seg_lo,
                                  n_store_rows, S, nd, RG, rows, nslot, colmap, seg_keep, dup_ptr, dup_cols,
                                  pipe, out, ncol, nullptr, nullptr, nullptr, nullptr, nullptr, nullptr, nullptr, err_out);
}

CSCM_KERNEL cscm_dense_8w_f64(
    const u64* __restrict__ W, u64 nwords, const u64* __restrict__ rg_base, const void* __restrict__ rec_off,
    const i32* __restrict__ stored_of_row, const u8* __restrict__ wm_arr, const u8* __restrict__ wl_arr,
    const i32* __restrict__ seg_lo, i32 n_store_rows, i32 S, i32 nd, i32 RG,
    const i32* __restrict__ rows, i32 nslot, const i32* __restrict__ colmap, const i32* __restrict__ seg_keep,
    const i64* __restrict__ dup_ptr, const i32* __restrict__ dup_cols,
    const CSCMGpuPipe* __restrict__ pipe, double* __restrict__ out, i64 ncol, i32* __restrict__ err_out
) {
    cscm_batch_impl<0, 8, double>(W, nwords, rg_base, rec_off, stored_of_row, wm_arr, wl_arr, seg_lo,
                                  n_store_rows, S, nd, RG, rows, nslot, colmap, seg_keep, dup_ptr, dup_cols,
                                  pipe, out, ncol, nullptr, nullptr, nullptr, nullptr, nullptr, nullptr, nullptr, err_out);
}

CSCM_KERNEL cscm_csr_4w_f32(
    const u64* __restrict__ W, u64 nwords, const u64* __restrict__ rg_base, const void* __restrict__ rec_off,
    const i32* __restrict__ stored_of_row, const u8* __restrict__ wm_arr, const u8* __restrict__ wl_arr,
    const i32* __restrict__ seg_lo, i32 n_store_rows, i32 S, i32 nd, i32 RG,
    const i32* __restrict__ rows, i32 nslot, const i32* __restrict__ src_of_stored,
    const CSCMGpuPipe* __restrict__ pipe, const i64* __restrict__ out_indptr,
    i32* __restrict__ out_idx, float* __restrict__ out_val, i32* __restrict__ err_out
) {
    cscm_batch_impl<1, 4, float>(W, nwords, rg_base, rec_off, stored_of_row, wm_arr, wl_arr, seg_lo,
                                 n_store_rows, S, nd, RG, rows, nslot, src_of_stored, nullptr, nullptr, nullptr,
                                 pipe, nullptr, 0, out_indptr, out_idx, out_val, nullptr, nullptr, nullptr, nullptr, err_out);
}

CSCM_KERNEL cscm_csr_8w_f32(
    const u64* __restrict__ W, u64 nwords, const u64* __restrict__ rg_base, const void* __restrict__ rec_off,
    const i32* __restrict__ stored_of_row, const u8* __restrict__ wm_arr, const u8* __restrict__ wl_arr,
    const i32* __restrict__ seg_lo, i32 n_store_rows, i32 S, i32 nd, i32 RG,
    const i32* __restrict__ rows, i32 nslot, const i32* __restrict__ src_of_stored,
    const CSCMGpuPipe* __restrict__ pipe, const i64* __restrict__ out_indptr,
    i32* __restrict__ out_idx, float* __restrict__ out_val, i32* __restrict__ err_out
) {
    cscm_batch_impl<1, 8, float>(W, nwords, rg_base, rec_off, stored_of_row, wm_arr, wl_arr, seg_lo,
                                 n_store_rows, S, nd, RG, rows, nslot, src_of_stored, nullptr, nullptr, nullptr,
                                 pipe, nullptr, 0, out_indptr, out_idx, out_val, nullptr, nullptr, nullptr, nullptr, err_out);
}

CSCM_KERNEL cscm_csr_4w_f64(
    const u64* __restrict__ W, u64 nwords, const u64* __restrict__ rg_base, const void* __restrict__ rec_off,
    const i32* __restrict__ stored_of_row, const u8* __restrict__ wm_arr, const u8* __restrict__ wl_arr,
    const i32* __restrict__ seg_lo, i32 n_store_rows, i32 S, i32 nd, i32 RG,
    const i32* __restrict__ rows, i32 nslot, const i32* __restrict__ src_of_stored,
    const CSCMGpuPipe* __restrict__ pipe, const i64* __restrict__ out_indptr,
    i32* __restrict__ out_idx, double* __restrict__ out_val, i32* __restrict__ err_out
) {
    cscm_batch_impl<1, 4, double>(W, nwords, rg_base, rec_off, stored_of_row, wm_arr, wl_arr, seg_lo,
                                  n_store_rows, S, nd, RG, rows, nslot, src_of_stored, nullptr, nullptr, nullptr,
                                  pipe, nullptr, 0, out_indptr, out_idx, out_val, nullptr, nullptr, nullptr, nullptr, err_out);
}

CSCM_KERNEL cscm_csr_8w_f64(
    const u64* __restrict__ W, u64 nwords, const u64* __restrict__ rg_base, const void* __restrict__ rec_off,
    const i32* __restrict__ stored_of_row, const u8* __restrict__ wm_arr, const u8* __restrict__ wl_arr,
    const i32* __restrict__ seg_lo, i32 n_store_rows, i32 S, i32 nd, i32 RG,
    const i32* __restrict__ rows, i32 nslot, const i32* __restrict__ src_of_stored,
    const CSCMGpuPipe* __restrict__ pipe, const i64* __restrict__ out_indptr,
    i32* __restrict__ out_idx, double* __restrict__ out_val, i32* __restrict__ err_out
) {
    cscm_batch_impl<1, 8, double>(W, nwords, rg_base, rec_off, stored_of_row, wm_arr, wl_arr, seg_lo,
                                  n_store_rows, S, nd, RG, rows, nslot, src_of_stored, nullptr, nullptr, nullptr,
                                  pipe, nullptr, 0, out_indptr, out_idx, out_val, nullptr, nullptr, nullptr, nullptr, err_out);
}

CSCM_KERNEL cscm_tok_4w_f32(
    const u64* __restrict__ W, u64 nwords, const u64* __restrict__ rg_base, const void* __restrict__ rec_off,
    const i32* __restrict__ stored_of_row, const u8* __restrict__ wm_arr, const u8* __restrict__ wl_arr,
    const i32* __restrict__ seg_lo, i32 n_store_rows, i32 S, i32 nd, i32 RG,
    const i32* __restrict__ rows, i32 nslot, const i32* __restrict__ src_of_stored,
    const CSCMGpuPipe* __restrict__ pipe, const i32* __restrict__ d_max_tok,
    i32* __restrict__ tok_ids, float* __restrict__ tok_vals, i32* __restrict__ lengths, i32* __restrict__ err_out
) {
    cscm_batch_impl<2, 4, float>(W, nwords, rg_base, rec_off, stored_of_row, wm_arr, wl_arr, seg_lo,
                                 n_store_rows, S, nd, RG, rows, nslot, src_of_stored, nullptr, nullptr, nullptr,
                                 pipe, nullptr, 0, nullptr, nullptr, nullptr, d_max_tok, tok_ids, tok_vals, lengths, err_out);
}

CSCM_KERNEL cscm_tok_8w_f32(
    const u64* __restrict__ W, u64 nwords, const u64* __restrict__ rg_base, const void* __restrict__ rec_off,
    const i32* __restrict__ stored_of_row, const u8* __restrict__ wm_arr, const u8* __restrict__ wl_arr,
    const i32* __restrict__ seg_lo, i32 n_store_rows, i32 S, i32 nd, i32 RG,
    const i32* __restrict__ rows, i32 nslot, const i32* __restrict__ src_of_stored,
    const CSCMGpuPipe* __restrict__ pipe, const i32* __restrict__ d_max_tok,
    i32* __restrict__ tok_ids, float* __restrict__ tok_vals, i32* __restrict__ lengths, i32* __restrict__ err_out
) {
    cscm_batch_impl<2, 8, float>(W, nwords, rg_base, rec_off, stored_of_row, wm_arr, wl_arr, seg_lo,
                                 n_store_rows, S, nd, RG, rows, nslot, src_of_stored, nullptr, nullptr, nullptr,
                                 pipe, nullptr, 0, nullptr, nullptr, nullptr, d_max_tok, tok_ids, tok_vals, lengths, err_out);
}

/* Multi-CTA token-length cap reduction (replaces single-SM `grid=(1,)` `u32_max_tok`). */
CSCM_KERNEL cscm_max_tok(
    const u32* __restrict__ cell_nnz, i32 n_store_rows,
    const i32* __restrict__ rows, i32 nslot, i32 cap_tok,
    i32* __restrict__ out_max_tok, i32* __restrict__ err_out
) {
    const i32 tid = (i32)blockIdx.x * (i32)blockDim.x + (i32)threadIdx.x;
    const i32 stride = (i32)gridDim.x * (i32)blockDim.x;
    i32 local_max = 0;
    for (i32 i = tid; i < nslot; i += stride) {
        const i32 r = rows ? rows[i] : i;
        if (r < 0 || r >= n_store_rows) {
            if (err_out) atomicExch(err_out, CSCM_GPU_ERR_ROW_OOB);
            continue;
        }
        i32 c = (i32)cell_nnz[r];
        if (c > cap_tok) c = cap_tok;
        if (c > local_max) local_max = c;
    }
#pragma unroll
    for (int d = 16; d >= 1; d >>= 1) {
        const i32 o = __shfl_xor_sync(CSCM_FULL_MASK, local_max, d);
        if (o > local_max) local_max = o;
    }
    if ((threadIdx.x & 31u) == 0u && local_max > 0) {
        atomicMax(out_max_tok, local_max);
    }
}

/* ============================================================================
 * 5. Filtered / Column-Subsetted CSR Decode (`colmap` + `nz_only` two-pass)
 * ============================================================================ */

CSCM_KERNEL cscm_csr_sub_count_4w(
    const u64* __restrict__ W, u64 nwords, const u64* __restrict__ rg_base, const void* __restrict__ rec_off,
    const i32* __restrict__ stored_of_row, const u8* __restrict__ wm_arr, const u8* __restrict__ wl_arr,
    const i32* __restrict__ seg_lo, i32 n_store_rows, i32 S, i32 nd, i32 RG,
    const i32* __restrict__ rows, i32 nslot, const i32* __restrict__ colmap, const i32* __restrict__ seg_keep,
    const i64* __restrict__ dup_ptr, const i32* __restrict__ dup_cols,
    const CSCMGpuPipe* __restrict__ pipe, i32 nz_only,
    i64* __restrict__ row_counts, i32* __restrict__ err_out
) {
    __shared__ CSCMShared<4> sh;
    __shared__ i64 warp_cnt[4];
    const i32 slot = (i32)blockIdx.x;
    if (slot >= nslot) return;
    const int lane = (int)(threadIdx.x & 31u);
    const int wid = (int)(threadIdx.x >> 5);
    const i32 row = rows ? rows[slot] : slot;
    const i64 r_idx = (pipe && pipe->per_slot_row) ? (i64)slot : (i64)row;
    const bool has_dup = (dup_ptr != nullptr);

    if (wid == 0) {
        cscm_warp0_parse_cell<4>(
            sh, W, nwords, rg_base, rec_off, stored_of_row, wm_arr, wl_arr, seg_lo,
            n_store_rows, S, nd, RG, row, r_idx, seg_keep, pipe, err_out, lane
        );
    }
    __syncthreads();

    const u32 n_act = sh.n_act;
    const u32 total_chunks = sh.chunk_off[n_act];
    i64 my_cnt = 0ll;

    for (u32 cid = (u32)wid; cid < total_chunks; cid += 4u) {
        u32 lo_k = 0u, hi_k = n_act;
        while (lo_k + 1u < hi_k) {
            const u32 mid = (lo_k + hi_k) >> 1;
            if (sh.chunk_off[mid] <= cid) lo_k = mid;
            else hi_k = mid;
        }
        const int s = (int)sh.active_segs[lo_k];
        const u32 c = cid - sh.chunk_off[lo_k];
        const i32 lo_gene = seg_lo[s];
        const u32 U = (u32)(seg_lo[s + 1] - lo_gene);
        const u32 m = sh.seg_m[s];

        u32 id0, id1, v0, v1, e;
        cscm_decode_subchunk(W, nwords, sh.seg_pos[s], U, m, sh.dtag[s], c, lane, sh.ovf_v[wid], err_out,
                             id0, id1, v0, v1, e);

#pragma unroll
        for (int half = 0; half < 2; half++) {
            const u32 j_in = (u32)lane + (u32)(half * 32);
            if (j_in < e) {
                const i32 sid = lo_gene + (i32)((half == 0) ? id0 : id1);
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
CSCM_DEV void cscm_csr_sub_fill_impl(
    const u64* __restrict__ W, u64 nwords, const u64* __restrict__ rg_base, const void* __restrict__ rec_off,
    const i32* __restrict__ stored_of_row, const u8* __restrict__ wm_arr, const u8* __restrict__ wl_arr,
    const i32* __restrict__ seg_lo, i32 n_store_rows, i32 S, i32 nd, i32 RG,
    const i32* __restrict__ rows, i32 nslot, const i32* __restrict__ colmap, const i32* __restrict__ seg_keep,
    const i64* __restrict__ dup_ptr, const i32* __restrict__ dup_cols,
    const CSCMGpuPipe* __restrict__ pipe, i32 nz_only,
    const i64* __restrict__ out_indptr, i32* __restrict__ out_idx, OutT* __restrict__ out_val,
    i32* __restrict__ err_out
) {
    __shared__ CSCMShared<4> sh;
    __shared__ u32 row_cursor;
    const i32 slot = (i32)blockIdx.x;
    if (slot >= nslot) return;
    const int lane = (int)(threadIdx.x & 31u);
    const int wid = (int)(threadIdx.x >> 5);
    const i32 row = rows ? rows[slot] : slot;
    const i64 r_idx = (pipe && pipe->per_slot_row) ? (i64)slot : (i64)row;
    const bool has_dup = (dup_ptr != nullptr);

    if (wid == 0) {
        if (lane == 0) row_cursor = 0u;
        cscm_warp0_parse_cell<4>(
            sh, W, nwords, rg_base, rec_off, stored_of_row, wm_arr, wl_arr, seg_lo,
            n_store_rows, S, nd, RG, row, r_idx, seg_keep, pipe, err_out, lane
        );
    }
    __syncthreads();

    const u32 n_act = sh.n_act;
    const u32 total_chunks = sh.chunk_off[n_act];
    const i64 base_out = out_indptr[slot];
    const i64 max_out = out_indptr[slot + 1] - base_out;

    for (u32 cid = (u32)wid; cid < total_chunks; cid += 4u) {
        u32 lo_k = 0u, hi_k = n_act;
        while (lo_k + 1u < hi_k) {
            const u32 mid = (lo_k + hi_k) >> 1;
            if (sh.chunk_off[mid] <= cid) lo_k = mid;
            else hi_k = mid;
        }
        const int s = (int)sh.active_segs[lo_k];
        const u32 c = cid - sh.chunk_off[lo_k];
        const i32 lo_gene = seg_lo[s];
        const u32 U = (u32)(seg_lo[s + 1] - lo_gene);
        const u32 m = sh.seg_m[s];

        u32 id0, id1, v0, v1, e;
        cscm_decode_subchunk(W, nwords, sh.seg_pos[s], U, m, sh.dtag[s], c, lane, sh.ovf_v[wid], err_out,
                             id0, id1, v0, v1, e);

#pragma unroll
        for (int half = 0; half < 2; half++) {
            const u32 j_in = (u32)lane + (u32)(half * 32);
            if (!has_dup) {
                i32 col = -1;
                double vf = 0.0;
                bool emit = false;
                if (j_in < e) {
                    const i32 sid = lo_gene + (i32)((half == 0) ? id0 : id1);
                    const u32 v_h = (half == 0) ? v0 : v1;
                    col = colmap[sid];
                    if (col >= 0) {
                        vf = gpu_eval_entry(pipe, sh.lut, r_idx, col, sid, false, v_h);
                        emit = (!nz_only || vf != 0.0);
                    }
                }
                const u32 mask = __ballot_sync(CSCM_FULL_MASK, emit);
                if (mask != 0u) {
                    u32 wbase = 0u;
                    if (lane == 0) wbase = atomicAdd(&row_cursor, (u32)__popc(mask));
                    wbase = __shfl_sync(CSCM_FULL_MASK, wbase, 0);
                    if (emit) {
                        const i64 rel = (i64)wbase + (i64)__popc(mask & ((1u << lane) - 1u));
                        if (rel < max_out) {
                            out_idx[base_out + rel] = col;
                            out_val[base_out + rel] = (OutT)vf;
                        }
                    }
                }
            } else if (j_in < e) {
                const i32 sid = lo_gene + (i32)((half == 0) ? id0 : id1);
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

CSCM_KERNEL cscm_csr_sub_fill_4w_f32(
    const u64* __restrict__ W, u64 nwords, const u64* __restrict__ rg_base, const void* __restrict__ rec_off,
    const i32* __restrict__ stored_of_row, const u8* __restrict__ wm_arr, const u8* __restrict__ wl_arr,
    const i32* __restrict__ seg_lo, i32 n_store_rows, i32 S, i32 nd, i32 RG,
    const i32* __restrict__ rows, i32 nslot, const i32* __restrict__ colmap, const i32* __restrict__ seg_keep,
    const i64* __restrict__ dup_ptr, const i32* __restrict__ dup_cols,
    const CSCMGpuPipe* __restrict__ pipe, i32 nz_only,
    const i64* __restrict__ out_indptr, i32* __restrict__ out_idx, float* __restrict__ out_val,
    i32* __restrict__ err_out
) {
    cscm_csr_sub_fill_impl<float>(W, nwords, rg_base, rec_off, stored_of_row, wm_arr, wl_arr, seg_lo,
                                  n_store_rows, S, nd, RG, rows, nslot, colmap, seg_keep, dup_ptr, dup_cols,
                                  pipe, nz_only, out_indptr, out_idx, out_val, err_out);
}

CSCM_KERNEL cscm_csr_sub_fill_4w_f64(
    const u64* __restrict__ W, u64 nwords, const u64* __restrict__ rg_base, const void* __restrict__ rec_off,
    const i32* __restrict__ stored_of_row, const u8* __restrict__ wm_arr, const u8* __restrict__ wl_arr,
    const i32* __restrict__ seg_lo, i32 n_store_rows, i32 S, i32 nd, i32 RG,
    const i32* __restrict__ rows, i32 nslot, const i32* __restrict__ colmap, const i32* __restrict__ seg_keep,
    const i64* __restrict__ dup_ptr, const i32* __restrict__ dup_cols,
    const CSCMGpuPipe* __restrict__ pipe, i32 nz_only,
    const i64* __restrict__ out_indptr, i32* __restrict__ out_idx, double* __restrict__ out_val,
    i32* __restrict__ err_out
) {
    cscm_csr_sub_fill_impl<double>(W, nwords, rg_base, rec_off, stored_of_row, wm_arr, wl_arr, seg_lo,
                                   n_store_rows, S, nd, RG, rows, nslot, colmap, seg_keep, dup_ptr, dup_cols,
                                   pipe, nz_only, out_indptr, out_idx, out_val, err_out);
}

/* ============================================================================
 * 6. Direct Compressed SpMM (`Y = X @ D`), rSpMM (`Z = X.T @ U`), & Reductions
 * ============================================================================ */

template <typename T>
CSCM_DEV void cscm_spmm_impl(
    const u64* __restrict__ W, u64 nwords, const u64* __restrict__ rg_base, const void* __restrict__ rec_off,
    const i32* __restrict__ stored_of_row, const u8* __restrict__ wm_arr, const u8* __restrict__ wl_arr,
    const i32* __restrict__ seg_lo, i32 n_store_rows, i32 S, i32 nd, i32 RG,
    const i32* __restrict__ rows, i32 nslot, const i32* __restrict__ colmap, const i32* __restrict__ seg_keep,
    const i64* __restrict__ dup_ptr, const i32* __restrict__ dup_cols,
    const CSCMGpuPipe* __restrict__ pipe,
    const T* __restrict__ rhs, i32 K, T* __restrict__ out_y, i32* __restrict__ err_out
) {
    __shared__ CSCMShared<4> sh;
    const i32 slot = (i32)blockIdx.x;
    if (slot >= nslot) return;
    const int lane = (int)(threadIdx.x & 31u);
    const int wid = (int)(threadIdx.x >> 5);
    const i32 row = rows ? rows[slot] : slot;
    const i64 r_idx = (pipe && pipe->per_slot_row) ? (i64)slot : (i64)row;
    const bool has_dup = (dup_ptr != nullptr);

    if (wid == 0) {
        cscm_warp0_parse_cell<4>(
            sh, W, nwords, rg_base, rec_off, stored_of_row, wm_arr, wl_arr, seg_lo,
            n_store_rows, S, nd, RG, row, r_idx, seg_keep, pipe, err_out, lane
        );
    }
    __syncthreads();

    const u32 n_act = sh.n_act;
    const u32 total_chunks = sh.chunk_off[n_act];
    T* y_row = out_y + (i64)slot * (i64)K;

    for (u32 cid = (u32)wid; cid < total_chunks; cid += 4u) {
        u32 lo_k = 0u, hi_k = n_act;
        while (lo_k + 1u < hi_k) {
            const u32 mid = (lo_k + hi_k) >> 1;
            if (sh.chunk_off[mid] <= cid) lo_k = mid;
            else hi_k = mid;
        }
        const int s = (int)sh.active_segs[lo_k];
        const u32 c = cid - sh.chunk_off[lo_k];
        const i32 lo_gene = seg_lo[s];
        const u32 U = (u32)(seg_lo[s + 1] - lo_gene);
        const u32 m = sh.seg_m[s];

        u32 id0, id1, v0, v1, e;
        cscm_decode_subchunk(W, nwords, sh.seg_pos[s], U, m, sh.dtag[s], c, lane, sh.ovf_v[wid], err_out,
                             id0, id1, v0, v1, e);

        /* Cooperatively broadcast each decoded nonzero in the sub-chunk so all 32 lanes stride across `0..K-1`! */
#pragma unroll
        for (int half = 0; half < 2; half++) {
            const u32 base_j = (u32)(half * 32);
            const u32 rem_e = (e > base_j) ? ((e - base_j < 32u) ? (e - base_j) : 32u) : 0u;
            const i32 my_sid = lo_gene + (i32)((half == 0) ? id0 : id1);
            const u32 my_v = (half == 0) ? v0 : v1;

            for (u32 t = 0u; t < rem_e; t++) {
                const i32 sid = __shfl_sync(CSCM_FULL_MASK, my_sid, (int)t);
                const u32 vh = __shfl_sync(CSCM_FULL_MASK, my_v, (int)t);
                if (!has_dup) {
                    const i32 col = colmap[sid];
                    if (col >= 0) {
                        const T vf = (T)gpu_eval_entry(pipe, sh.lut, r_idx, col, sid, false, vh);
                        if (vf != (T)0) {
                            const T* d_row = rhs + (i64)col * (i64)K;
                            for (i32 k = lane; k < K; k += 32) {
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
                            for (i32 k = lane; k < K; k += 32) {
                                atomicAdd(&y_row[k], vf * d_row[k]);
                            }
                        }
                    }
                }
            }
        }
    }
}

CSCM_KERNEL cscm_spmm_4w_f32(
    const u64* __restrict__ W, u64 nwords, const u64* __restrict__ rg_base, const void* __restrict__ rec_off,
    const i32* __restrict__ stored_of_row, const u8* __restrict__ wm_arr, const u8* __restrict__ wl_arr,
    const i32* __restrict__ seg_lo, i32 n_store_rows, i32 S, i32 nd, i32 RG,
    const i32* __restrict__ rows, i32 nslot, const i32* __restrict__ colmap, const i32* __restrict__ seg_keep,
    const i64* __restrict__ dup_ptr, const i32* __restrict__ dup_cols,
    const CSCMGpuPipe* __restrict__ pipe, const float* __restrict__ rhs, i32 K,
    float* __restrict__ out_y, i32* __restrict__ err_out
) {
    cscm_spmm_impl<float>(W, nwords, rg_base, rec_off, stored_of_row, wm_arr, wl_arr, seg_lo,
                          n_store_rows, S, nd, RG, rows, nslot, colmap, seg_keep, dup_ptr, dup_cols,
                          pipe, rhs, K, out_y, err_out);
}

CSCM_KERNEL cscm_spmm_4w_f64(
    const u64* __restrict__ W, u64 nwords, const u64* __restrict__ rg_base, const void* __restrict__ rec_off,
    const i32* __restrict__ stored_of_row, const u8* __restrict__ wm_arr, const u8* __restrict__ wl_arr,
    const i32* __restrict__ seg_lo, i32 n_store_rows, i32 S, i32 nd, i32 RG,
    const i32* __restrict__ rows, i32 nslot, const i32* __restrict__ colmap, const i32* __restrict__ seg_keep,
    const i64* __restrict__ dup_ptr, const i32* __restrict__ dup_cols,
    const CSCMGpuPipe* __restrict__ pipe, const double* __restrict__ rhs, i32 K,
    double* __restrict__ out_y, i32* __restrict__ err_out
) {
    cscm_spmm_impl<double>(W, nwords, rg_base, rec_off, stored_of_row, wm_arr, wl_arr, seg_lo,
                           n_store_rows, S, nd, RG, rows, nslot, colmap, seg_keep, dup_ptr, dup_cols,
                           pipe, rhs, K, out_y, err_out);
}

CSCM_KERNEL cscm_rspmm_4w_f64(
    const u64* __restrict__ W, u64 nwords, const u64* __restrict__ rg_base, const void* __restrict__ rec_off,
    const i32* __restrict__ stored_of_row, const u8* __restrict__ wm_arr, const u8* __restrict__ wl_arr,
    const i32* __restrict__ seg_lo, i32 n_store_rows, i32 S, i32 nd, i32 RG,
    const i32* __restrict__ rows, i32 nslot, const i32* __restrict__ colmap, const i32* __restrict__ seg_keep,
    const i64* __restrict__ dup_ptr, const i32* __restrict__ dup_cols,
    const CSCMGpuPipe* __restrict__ pipe, const double* __restrict__ lhs_u, i32 K,
    double* __restrict__ out_z, i32* __restrict__ err_out
) {
    __shared__ CSCMShared<4> sh;
    const i32 slot = (i32)blockIdx.x;
    if (slot >= nslot) return;
    const int lane = (int)(threadIdx.x & 31u);
    const int wid = (int)(threadIdx.x >> 5);
    const i32 row = rows ? rows[slot] : slot;
    const i64 r_idx = (pipe && pipe->per_slot_row) ? (i64)slot : (i64)row;
    const bool has_dup = (dup_ptr != nullptr);

    if (wid == 0) {
        cscm_warp0_parse_cell<4>(
            sh, W, nwords, rg_base, rec_off, stored_of_row, wm_arr, wl_arr, seg_lo,
            n_store_rows, S, nd, RG, row, r_idx, seg_keep, pipe, err_out, lane
        );
    }
    __syncthreads();

    const u32 n_act = sh.n_act;
    const u32 total_chunks = sh.chunk_off[n_act];
    const double* u_row = lhs_u + (i64)slot * (i64)K;

    for (u32 cid = (u32)wid; cid < total_chunks; cid += 4u) {
        u32 lo_k = 0u, hi_k = n_act;
        while (lo_k + 1u < hi_k) {
            const u32 mid = (lo_k + hi_k) >> 1;
            if (sh.chunk_off[mid] <= cid) lo_k = mid;
            else hi_k = mid;
        }
        const int s = (int)sh.active_segs[lo_k];
        const u32 c = cid - sh.chunk_off[lo_k];
        const i32 lo_gene = seg_lo[s];
        const u32 U = (u32)(seg_lo[s + 1] - lo_gene);
        const u32 m = sh.seg_m[s];

        u32 id0, id1, v0, v1, e;
        cscm_decode_subchunk(W, nwords, sh.seg_pos[s], U, m, sh.dtag[s], c, lane, sh.ovf_v[wid], err_out,
                             id0, id1, v0, v1, e);

#pragma unroll
        for (int half = 0; half < 2; half++) {
            const u32 base_j = (u32)(half * 32);
            const u32 rem_e = (e > base_j) ? ((e - base_j < 32u) ? (e - base_j) : 32u) : 0u;
            const i32 my_sid = lo_gene + (i32)((half == 0) ? id0 : id1);
            const u32 my_v = (half == 0) ? v0 : v1;

            for (u32 t = 0u; t < rem_e; t++) {
                const i32 sid = __shfl_sync(CSCM_FULL_MASK, my_sid, (int)t);
                const u32 vh = __shfl_sync(CSCM_FULL_MASK, my_v, (int)t);
                if (!has_dup) {
                    const i32 col = colmap[sid];
                    if (col >= 0) {
                        const double vf = gpu_eval_entry(pipe, sh.lut, r_idx, col, sid, false, vh);
                        if (vf != 0.0) {
                            double* z_col = out_z + (i64)col * (i64)K;
                            for (i32 k = lane; k < K; k += 32) {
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
                            for (i32 k = lane; k < K; k += 32) {
                                atomicAdd(&z_col[k], vf * u_row[k]);
                            }
                        }
                    }
                }
            }
        }
    }
}

CSCM_KERNEL cscm_reduce_4w(
    const u64* __restrict__ W, u64 nwords, const u64* __restrict__ rg_base, const void* __restrict__ rec_off,
    const i32* __restrict__ stored_of_row, const u8* __restrict__ wm_arr, const u8* __restrict__ wl_arr,
    const i32* __restrict__ seg_lo, i32 n_store_rows, i32 S, i32 nd, i32 RG,
    const i32* __restrict__ rows, i32 nslot, const i32* __restrict__ colmap, const i32* __restrict__ seg_keep,
    const i64* __restrict__ dup_ptr, const i32* __restrict__ dup_cols,
    const CSCMGpuPipe* __restrict__ pipe, i32 nz_only,
    double* __restrict__ row_sum, double* __restrict__ row_sumsq, i64* __restrict__ row_nnz,
    double* __restrict__ col_sum, double* __restrict__ col_sumsq, i64* __restrict__ col_nnz,
    i32* __restrict__ err_out
) {
    __shared__ CSCMShared<4> sh;
    __shared__ double w_rs[4];
    __shared__ double w_rss[4];
    __shared__ i64    w_rn[4];

    const i32 slot = (i32)blockIdx.x;
    if (slot >= nslot) return;
    const int lane = (int)(threadIdx.x & 31u);
    const int wid = (int)(threadIdx.x >> 5);
    const i32 row = rows ? rows[slot] : slot;
    const i64 r_idx = (pipe && pipe->per_slot_row) ? (i64)slot : (i64)row;
    const bool has_dup = (dup_ptr != nullptr);

    if (wid == 0) {
        cscm_warp0_parse_cell<4>(
            sh, W, nwords, rg_base, rec_off, stored_of_row, wm_arr, wl_arr, seg_lo,
            n_store_rows, S, nd, RG, row, r_idx, seg_keep, pipe, err_out, lane
        );
    }
    __syncthreads();

    const u32 n_act = sh.n_act;
    const u32 total_chunks = sh.chunk_off[n_act];
    double rs = 0.0, rss = 0.0;
    i64 rnnz = 0ll;

    for (u32 cid = (u32)wid; cid < total_chunks; cid += 4u) {
        u32 lo_k = 0u, hi_k = n_act;
        while (lo_k + 1u < hi_k) {
            const u32 mid = (lo_k + hi_k) >> 1;
            if (sh.chunk_off[mid] <= cid) lo_k = mid;
            else hi_k = mid;
        }
        const int s = (int)sh.active_segs[lo_k];
        const u32 c = cid - sh.chunk_off[lo_k];
        const i32 lo_gene = seg_lo[s];
        const u32 U = (u32)(seg_lo[s + 1] - lo_gene);
        const u32 m = sh.seg_m[s];

        u32 id0, id1, v0, v1, e;
        cscm_decode_subchunk(W, nwords, sh.seg_pos[s], U, m, sh.dtag[s], c, lane, sh.ovf_v[wid], err_out,
                             id0, id1, v0, v1, e);

#pragma unroll
        for (int half = 0; half < 2; half++) {
            const u32 j_in = (u32)lane + (u32)(half * 32);
            if (j_in < e) {
                const i32 sid = lo_gene + (i32)((half == 0) ? id0 : id1);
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
CSCM_DEV void cscm_add_group_offset_impl(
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

CSCM_KERNEL cscm_add_group_offset_f32(
    float* __restrict__ out, i32 nslot, i64 ncol,
    const i32* __restrict__ group_id, i32 n_groups,
    const double* __restrict__ row_scale, const double* __restrict__ table
) {
    cscm_add_group_offset_impl<float>(out, nslot, ncol, group_id, n_groups, row_scale, table);
}

CSCM_KERNEL cscm_add_group_offset_f64(
    double* __restrict__ out, i32 nslot, i64 ncol,
    const i32* __restrict__ group_id, i32 n_groups,
    const double* __restrict__ row_scale, const double* __restrict__ table
) {
    cscm_add_group_offset_impl<double>(out, nslot, ncol, group_id, n_groups, row_scale, table);
}
