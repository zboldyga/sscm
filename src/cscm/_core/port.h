/* port.h: OS and compiler portability layer for cscm (threads, locks, atomics, bit intrinsics,
   thread-local storage, monotonic clock, CPU ISA detection) across POSIX (GCC/Clang) and
   Windows (MSVC / clang-cl). */
#ifndef CSCM_PORT_H
#define CSCM_PORT_H

#include <stddef.h>
#include <stdint.h>
#include <string.h>

#if defined(_MSC_VER) && !defined(__clang__)
#define CSCM_MSVC 1
#else
#define CSCM_MSVC 0
#endif

#if defined(__BYTE_ORDER__) && __BYTE_ORDER__ != __ORDER_LITTLE_ENDIAN__
#error "cscm stores are little-endian; big-endian hosts are not supported"
#endif

#ifdef _WIN32
#define EXPORT
#else
#define EXPORT __attribute__((visibility("default")))
#endif

#if CSCM_MSVC
#define CSCM_TLS __declspec(thread)
#define CSCM_UNUSED
#define CSCM_INLINE __forceinline
#else
#define CSCM_TLS _Thread_local
#define CSCM_UNUSED __attribute__((unused))
#define CSCM_INLINE static inline __attribute__((always_inline))
#endif

/* ---------------------------------------------------------------- bit intrinsics */

#if CSCM_MSVC
#include <intrin.h>
static inline int ctz64(uint64_t x) { unsigned long i; _BitScanForward64(&i, x); return (int)i; }
static inline int clz64(uint64_t x) { unsigned long i; _BitScanReverse64(&i, x); return 63 - (int)i; }
static inline int ctz32(uint32_t x) { unsigned long i; _BitScanForward(&i, x); return (int)i; }
static inline int clz32(uint32_t x) { unsigned long i; _BitScanReverse(&i, x); return 31 - (int)i; }
#if defined(__AVX2__)
static inline int popcount64(uint64_t x) { return (int)__popcnt64(x); }
static inline int popcount32(uint32_t x) { return (int)__popcnt(x); }
#else
static inline int popcount64(uint64_t x) {
    x = x - ((x >> 1) & 0x5555555555555555ull);
    x = (x & 0x3333333333333333ull) + ((x >> 2) & 0x3333333333333333ull);
    x = (x + (x >> 4)) & 0x0F0F0F0F0F0F0F0Full;
    return (int)((x * 0x0101010101010101ull) >> 56);
}
static inline int popcount32(uint32_t x) { return popcount64((uint64_t)x); }
#endif
#else
static inline int ctz64(uint64_t x) { return __builtin_ctzll(x); }
static inline int clz64(uint64_t x) { return __builtin_clzll(x); }
static inline int ctz32(uint32_t x) { return __builtin_ctz(x); }
static inline int clz32(uint32_t x) { return __builtin_clz(x); }
static inline int popcount64(uint64_t x) { return __builtin_popcountll(x); }
static inline int popcount32(uint32_t x) { return __builtin_popcount(x); }
#endif

/* Parallel bit deposit (x86 BMI2 _pdep_u64 when available, portable set-bit loop otherwise). */
#if (defined(__BMI2__) && (defined(__x86_64__) || defined(_M_X64))) || (CSCM_MSVC && defined(__AVX2__))
#include <immintrin.h>
static inline uint64_t pdep64(uint64_t val, uint64_t mask) { return _pdep_u64(val, mask); }
#else
static inline uint64_t pdep64(uint64_t val, uint64_t mask) {
    uint64_t res = 0;
    for (uint64_t bb = 1; mask != 0; bb <<= 1) {
        uint64_t lowest = mask & (0ull - mask);
        if (val & bb) res |= lowest;
        mask ^= lowest;
    }
    return res;
}
#endif

/* Unaligned little-endian 64-bit load & store (safe across strict-aliasing & alignment rules). */
static inline uint64_t load_u64_le(const void *p) {
    uint64_t v;
    memcpy(&v, p, sizeof(v));
    return v;
}

static inline uint32_t load_u32_le(const void *p) {
    uint32_t v;
    memcpy(&v, p, sizeof(v));
    return v;
}

static inline void store_u64_le(void *p, uint64_t v) { memcpy(p, &v, sizeof(v)); }
static inline void store_u32_le(void *p, uint32_t v) { memcpy(p, &v, sizeof(v)); }

/* ---------------------------------------------------------------- atomics (sequentially consistent) */

#if CSCM_MSVC
typedef volatile __int64 atomic_i64;
typedef volatile long atomic_i32;
static inline int64_t atomic_add64(atomic_i64 *p, int64_t v) { return _InterlockedExchangeAdd64(p, v); }
static inline int64_t atomic_get64(const atomic_i64 *p) { return _InterlockedCompareExchange64((atomic_i64 *)p, 0, 0); }
static inline void atomic_set64(atomic_i64 *p, int64_t v) { _InterlockedExchange64(p, v); }
static inline int atomic_add32(atomic_i32 *p, int v) { return (int)_InterlockedExchangeAdd(p, (long)v); }
static inline int atomic_get32(const atomic_i32 *p) { return (int)_InterlockedCompareExchange((atomic_i32 *)p, 0, 0); }
static inline void atomic_set32(atomic_i32 *p, int v) { _InterlockedExchange(p, v); }
static inline int atomic_claim32(atomic_i32 *p, int v) { return _InterlockedCompareExchange(p, v, 0) == 0; }
#else
typedef int64_t atomic_i64;
typedef int atomic_i32;
static inline int64_t atomic_add64(atomic_i64 *p, int64_t v) { return __atomic_fetch_add(p, v, __ATOMIC_SEQ_CST); }
static inline int64_t atomic_get64(const atomic_i64 *p) { return __atomic_load_n(p, __ATOMIC_SEQ_CST); }
static inline void atomic_set64(atomic_i64 *p, int64_t v) { __atomic_store_n(p, v, __ATOMIC_SEQ_CST); }
static inline int atomic_add32(atomic_i32 *p, int v) { return __atomic_fetch_add(p, v, __ATOMIC_SEQ_CST); }
static inline int atomic_get32(const atomic_i32 *p) { return __atomic_load_n(p, __ATOMIC_SEQ_CST); }
static inline void atomic_set32(atomic_i32 *p, int v) { __atomic_store_n(p, v, __ATOMIC_SEQ_CST); }
static inline int atomic_claim32(atomic_i32 *p, int v) {
    int z = 0;
    return __atomic_compare_exchange_n(p, &z, v, 0, __ATOMIC_SEQ_CST, __ATOMIC_SEQ_CST);
}
#endif

/* ---------------------------------------------------------------- threads, locks, clock */

#ifdef _WIN32
#ifndef WIN32_LEAN_AND_MEAN
#define WIN32_LEAN_AND_MEAN
#endif
#ifndef NOMINMAX
#define NOMINMAX
#endif
#include <process.h>
#include <windows.h>
typedef SRWLOCK cscm_mutex;
typedef CONDITION_VARIABLE cscm_cond;
#define CSCM_MUTEX_INIT SRWLOCK_INIT
#define CSCM_COND_INIT CONDITION_VARIABLE_INIT
static inline void mutex_init(cscm_mutex *m) { InitializeSRWLock(m); }
static inline void mutex_lock(cscm_mutex *m) { AcquireSRWLockExclusive(m); }
static inline void mutex_unlock(cscm_mutex *m) { ReleaseSRWLockExclusive(m); }
static inline void cond_init(cscm_cond *c) { InitializeConditionVariable(c); }
static inline void cond_wait(cscm_cond *c, cscm_mutex *m) { SleepConditionVariableSRW(c, m, INFINITE, 0); }
static inline void cond_wait_ms(cscm_cond *c, cscm_mutex *m, int ms) { SleepConditionVariableSRW(c, m, (DWORD)ms, 0); }
static inline void cond_signal(cscm_cond *c) { WakeConditionVariable(c); }
static inline void cond_broadcast(cscm_cond *c) { WakeAllConditionVariable(c); }
typedef unsigned(__stdcall *cscm_thread_fn)(void *);
#define CSCM_THREAD_RETURN unsigned __stdcall
static inline int thread_start(cscm_thread_fn fn, void *arg) {
    uintptr_t h = _beginthreadex(NULL, 0, fn, arg, 0, NULL);
    if (!h) return -1;
    CloseHandle((HANDLE)h);
    return 0;
}
static inline double now_ms(void) {
    LARGE_INTEGER f, t;
    QueryPerformanceFrequency(&f);
    QueryPerformanceCounter(&t);
    return 1e3 * (double)t.QuadPart / (double)f.QuadPart;
}
#else
#include <pthread.h>
#include <time.h>
typedef pthread_mutex_t cscm_mutex;
typedef pthread_cond_t cscm_cond;
#define CSCM_MUTEX_INIT PTHREAD_MUTEX_INITIALIZER
#define CSCM_COND_INIT PTHREAD_COND_INITIALIZER
static inline void mutex_init(cscm_mutex *m) { pthread_mutex_init(m, NULL); }
static inline void mutex_lock(cscm_mutex *m) { pthread_mutex_lock(m); }
static inline void mutex_unlock(cscm_mutex *m) { pthread_mutex_unlock(m); }
static inline void cond_init(cscm_cond *c) { pthread_cond_init(c, NULL); }
static inline void cond_wait(cscm_cond *c, cscm_mutex *m) { pthread_cond_wait(c, m); }
static inline void cond_wait_ms(cscm_cond *c, cscm_mutex *m, int ms) {
    struct timespec t;
    clock_gettime(CLOCK_REALTIME, &t);
    t.tv_sec += ms / 1000;
    t.tv_nsec += (long)(ms % 1000) * 1000000L;
    if (t.tv_nsec >= 1000000000L) { t.tv_sec++; t.tv_nsec -= 1000000000L; }
    pthread_cond_timedwait(c, m, &t);
}
static inline void cond_signal(cscm_cond *c) { pthread_cond_signal(c); }
static inline void cond_broadcast(cscm_cond *c) { pthread_cond_broadcast(c); }
typedef void *(*cscm_thread_fn)(void *);
#define CSCM_THREAD_RETURN void *
static inline int thread_start(cscm_thread_fn fn, void *arg) {
    pthread_t t;
    pthread_attr_t a;
    pthread_attr_init(&a);
    pthread_attr_setdetachstate(&a, PTHREAD_CREATE_DETACHED);
    pthread_attr_setstacksize(&a, (size_t)1 << 20); /* 1 MiB stack (macOS defaults secondary threads to 512 KiB) */
    int e = pthread_create(&t, &a, fn, arg);
    pthread_attr_destroy(&a);
    return e ? -1 : 0;
}
static inline double now_ms(void) {
    struct timespec t;
    clock_gettime(CLOCK_MONOTONIC, &t);
    return 1e3 * (double)t.tv_sec + 1e-6 * (double)t.tv_nsec;
}
#endif

/* ---------------------------------------------------------------- CPU features */

#if defined(__x86_64__) || defined(_M_X64)
#if CSCM_MSVC
static inline void cpuid_ex(unsigned leaf, unsigned sub, unsigned r[4]) {
    int x[4];
    __cpuidex(x, (int)leaf, (int)sub);
    for (int i = 0; i < 4; i++) r[i] = (unsigned)x[i];
}
static inline uint64_t xgetbv0(void) { return _xgetbv(0); }
#else
#include <cpuid.h>
static inline void cpuid_ex(unsigned leaf, unsigned sub, unsigned r[4]) {
    __cpuid_count(leaf, sub, r[0], r[1], r[2], r[3]);
}
static inline uint64_t xgetbv0(void) {
    uint32_t lo, hi;
    __asm__ volatile("xgetbv" : "=a"(lo), "=d"(hi) : "c"(0));
    return ((uint64_t)hi << 32) | lo;
}
#endif

static inline int cpu_runs_v3(void) {
    unsigned r[4];
    cpuid_ex(0, 0, r);
    if (r[0] < 7) return 0;
    cpuid_ex(1, 0, r);
    unsigned need1 = (1u << 12) | (1u << 22) | (1u << 23) | (1u << 27) | (1u << 28) | (1u << 29);
    if ((r[2] & need1) != need1 || (xgetbv0() & 6u) != 6u) return 0;
    cpuid_ex(7, 0, r);
    unsigned need7 = (1u << 3) | (1u << 5) | (1u << 8); /* BMI1 AVX2 BMI2 */
    if ((r[1] & need7) != need7) return 0;
    cpuid_ex(0x80000000u, 0, r);
    if (r[0] < 0x80000001u) return 0;
    cpuid_ex(0x80000001u, 0, r);
    return (r[2] >> 5) & 1; /* LZCNT */
}

static inline int cpu_runs_v4(void) {
    if (!cpu_runs_v3()) return 0;
    /* OS must save XMM (1), YMM (2), opmask k0-k7 (5), ZMM_Hi256 (6), Hi16_ZMM (7) -> 0xe6 */
    if ((xgetbv0() & 0xe6ull) != 0xe6ull) return 0;
    unsigned r[4];
    cpuid_ex(7, 0, r);
    /* AVX512F (16), AVX512DQ (17), AVX512BW (30), AVX512VL (31) */
    unsigned need7 = (1u << 16) | (1u << 17) | (1u << 30) | (1u << 31);
    return (r[1] & need7) == need7;
}
#else
static inline int cpu_runs_v3(void) { return 0; }
static inline int cpu_runs_v4(void) { return 0; }
#endif

#if defined(__aarch64__) || defined(_M_ARM64)
#define CSCM_ARM64_NEON 1
static inline int cpu_has_neon(void) { return 1; }
#else
#define CSCM_ARM64_NEON 0
static inline int cpu_has_neon(void) { return 0; }
#endif

#endif /* CSCM_PORT_H */
