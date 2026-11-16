/* emu.h: C++20 warp-synchronous CPU emulator for `cscm/cuda/kernels.cu`.
 *
 * Compiles `kernels.cu` unchanged on macOS, Linux, and Windows CPUs (`clang++` / `g++` `-std=c++20`)
 * for deterministic correctness, bounds-check, and sanitizer verification on machines without a CUDA GPU.
 *
 * Execution model:
 * - Grid blocks `(by, bx)` execute sequentially; within each block, all `blockDim.x` threads run as OS threads.
 * - Warp collectives (`__shfl_*`, `__ballot_sync`, `__syncwarp`) synchronize at a 32-thread `std::barrier`,
 *   immediately catching partial-warp collective bugs via deadlock rather than silent undefined behavior.
 * - `__syncthreads()` synchronizes at a block-wide `std::barrier`. Threads returning early drop out cleanly.
 */
#pragma once

#include <atomic>
#include <barrier>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <memory>
#include <thread>
#include <vector>

#define CSCM_CUDA_EMU 1

typedef int8_t             i8;
typedef uint8_t            u8;
typedef uint16_t           u16;
typedef int32_t            i32;
typedef uint32_t           u32;
typedef long long          i64;
typedef unsigned long long u64;

#define CSCM_DEV static inline
#define CSCM_KERNEL extern "C" void
#define __shared__ static
#define __restrict__ __restrict

struct dim3 {
    unsigned x = 1, y = 1, z = 1;
};

namespace cscm_emu {

struct Warp {
    std::barrier<> bar{32};
    u64 slots[32];
};

inline thread_local dim3 tid, bid;
inline dim3 bdim, gdim;
inline thread_local int warp_id = 0, lane_id = 0;
inline Warp *warps = nullptr;
inline std::barrier<> *block_bar = nullptr;

template <class T>
inline u64 to_bits(T v) {
    u64 b = 0;
    std::memcpy(&b, &v, sizeof(T));
    return b;
}

template <class T>
inline T from_bits(u64 b) {
    T v;
    std::memcpy(&v, &b, sizeof(T));
    return v;
}

template <class T>
inline T shfl_exchange(T v, int src_lane) {
    Warp &w = warps[warp_id];
    w.slots[lane_id] = to_bits(v);
    w.bar.arrive_and_wait();
    u64 raw = (src_lane < 0 || src_lane > 31) ? to_bits(v) : w.slots[src_lane];
    w.bar.arrive_and_wait();
    return from_bits<T>(raw);
}

template <class... P, class... A>
inline void invoke(void (*fn)(P...), A... args) {
    fn(((P)args)...);
}

template <class F>
inline void launch(unsigned gx, unsigned gy, unsigned bx, F body) {
    gdim = {gx, gy, 1};
    bdim = {bx, 1, 1};
    unsigned nw = (bx + 31u) / 32u;
    for (unsigned by = 0; by < gy; by++) {
        for (unsigned bxi = 0; bxi < gx; bxi++) {
            std::unique_ptr<Warp[]> ws(new Warp[nw]);
            std::barrier<> bb((std::ptrdiff_t)bx);
            warps = ws.get();
            block_bar = &bb;
            std::vector<std::thread> threads;
            threads.reserve(bx);
            for (unsigned t = 0; t < bx; t++) {
                threads.emplace_back([=, &bb, &ws] {
                    tid = {t, 0, 0};
                    bid = {bxi, by, 0};
                    warp_id = (int)(t / 32u);
                    lane_id = (int)(t % 32u);
                    body();
                    ws[warp_id].bar.arrive_and_drop();
                    bb.arrive_and_drop();
                });
            }
            for (auto &th : threads) {
                th.join();
            }
        }
    }
}

}  // namespace cscm_emu

#define threadIdx cscm_emu::tid
#define blockIdx  cscm_emu::bid
#define blockDim  cscm_emu::bdim
#define gridDim   cscm_emu::gdim

template <class T>
inline T __shfl_sync(unsigned, T v, int src) {
    return cscm_emu::shfl_exchange(v, src & 31);
}

template <class T>
inline T __shfl_up_sync(unsigned, T v, unsigned delta) {
    int src = cscm_emu::lane_id - (int)delta;
    return cscm_emu::shfl_exchange(v, src < 0 ? cscm_emu::lane_id : src);
}

template <class T>
inline T __shfl_down_sync(unsigned, T v, unsigned delta) {
    int src = cscm_emu::lane_id + (int)delta;
    return cscm_emu::shfl_exchange(v, src > 31 ? cscm_emu::lane_id : src);
}

template <class T>
inline T __shfl_xor_sync(unsigned, T v, int mask) {
    return cscm_emu::shfl_exchange(v, cscm_emu::lane_id ^ mask);
}

inline unsigned __ballot_sync(unsigned, int pred) {
    cscm_emu::Warp &w = cscm_emu::warps[cscm_emu::warp_id];
    w.slots[cscm_emu::lane_id] = pred ? 1ull : 0ull;
    w.bar.arrive_and_wait();
    unsigned mask = 0u;
    for (int i = 0; i < 32; i++) {
        mask |= (unsigned)w.slots[i] << i;
    }
    w.bar.arrive_and_wait();
    return mask;
}

inline void __syncwarp(unsigned = 0xffffffffu) {
    cscm_emu::warps[cscm_emu::warp_id].bar.arrive_and_wait();
}

inline void __syncthreads() {
    cscm_emu::block_bar->arrive_and_wait();
}

inline void __threadfence_block() {
    std::atomic_thread_fence(std::memory_order_seq_cst);
}

inline int __popc(u32 x) { return __builtin_popcount(x); }
inline int __popcll(u64 x) { return __builtin_popcountll(x); }
inline int __ffs(int x) { return __builtin_ffs(x); }
inline int __ffsll(long long x) { return __builtin_ffsll(x); }
inline int __clz(int x) { return x ? __builtin_clz((unsigned)x) : 32; }

inline u32 __float_as_uint(float f) {
    u32 u;
    std::memcpy(&u, &f, 4);
    return u;
}

inline float __uint_as_float(u32 u) {
    float f;
    std::memcpy(&f, &u, 4);
    return f;
}

template <class T>
inline T atomicAdd(T *p, T v) {
    return __atomic_fetch_add(p, v, __ATOMIC_RELAXED);
}

inline float atomicAdd(float *p, float v) {
    u32 *q = reinterpret_cast<u32 *>(p);
    u32 old = __atomic_load_n(q, __ATOMIC_RELAXED), nw;
    do {
        nw = __float_as_uint(__uint_as_float(old) + v);
    } while (!__atomic_compare_exchange_n(q, &old, nw, true, __ATOMIC_RELAXED, __ATOMIC_RELAXED));
    return __uint_as_float(old);
}

inline double atomicAdd(double *p, double v) {
    u64 *q = reinterpret_cast<u64 *>(p);
    u64 old = __atomic_load_n(q, __ATOMIC_RELAXED), nw;
    do {
        double d;
        std::memcpy(&d, &old, 8);
        d += v;
        std::memcpy(&nw, &d, 8);
    } while (!__atomic_compare_exchange_n(q, &old, nw, true, __ATOMIC_RELAXED, __ATOMIC_RELAXED));
    double r;
    std::memcpy(&r, &old, 8);
    return r;
}

template <class T>
inline T atomicAnd(T *p, T v) {
    return __atomic_fetch_and(p, v, __ATOMIC_RELAXED);
}

template <class T>
inline T atomicOr(T *p, T v) {
    return __atomic_fetch_or(p, v, __ATOMIC_RELAXED);
}

template <class T>
inline T atomicExch(T *p, T v) {
    return __atomic_exchange_n(p, v, __ATOMIC_RELAXED);
}

inline int atomicMax(int *p, int v) {
    int old = __atomic_load_n(p, __ATOMIC_RELAXED);
    while (old < v && !__atomic_compare_exchange_n(p, &old, v, true, __ATOMIC_RELAXED, __ATOMIC_RELAXED)) {
    }
    return old;
}

using std::asinh;
using std::ceil;
using std::expm1;
using std::fabs;
using std::floor;
using std::log1p;
using std::pow;
using std::rint;
using std::sqrt;
using std::trunc;
