/* port.h: OS and compiler portability layer for sscm (threads, locks, atomics, bit intrinsics,
   thread-local storage, monotonic clock, CPU ISA detection) across POSIX (GCC/Clang) and
   Windows (MSVC / clang-cl). */
#ifndef SSCM_PORT_H
#define SSCM_PORT_H

#ifdef SSCM_FORCE_SCALAR
#ifndef VMATH_FORCE_SCALAR
#define VMATH_FORCE_SCALAR 1
#endif
#endif

#include <stddef.h>
#include <stdint.h>
#include <string.h>

#if defined(_MSC_VER) && !defined(__clang__)
#define SSCM_MSVC 1
#else
#define SSCM_MSVC 0
#endif

#if defined(__BYTE_ORDER__) && __BYTE_ORDER__ != __ORDER_LITTLE_ENDIAN__
#error "sscm stores are little-endian; big-endian hosts are not supported"
#endif

#ifdef _WIN32
#define EXPORT
#else
#define EXPORT __attribute__((visibility("default")))
#endif

#if SSCM_MSVC
#ifdef SSCM_VERIFY_SEQ
#define SSCM_TLS
#else
#define SSCM_TLS __declspec(thread)
#endif
#define SSCM_UNUSED
#define SSCM_INLINE static __forceinline
#define SSCM_NOINLINE static __declspec(noinline)
#define SSCM_LIKELY(x) (x)
#define SSCM_UNLIKELY(x) (x)
#else
#ifdef SSCM_VERIFY_SEQ
#define SSCM_TLS
#else
#define SSCM_TLS _Thread_local
#endif
#define SSCM_UNUSED __attribute__((unused))
#define SSCM_INLINE static inline __attribute__((always_inline))
#define SSCM_NOINLINE static __attribute__((noinline, unused))
#define SSCM_LIKELY(x) __builtin_expect(!!(x), 1)
#define SSCM_UNLIKELY(x) __builtin_expect(!!(x), 0)
#endif
#define SSCM_RESTRICT __restrict

/* ---------------------------------------------------------------- bit intrinsics */

#if SSCM_MSVC
#include <intrin.h>
static inline int ctz64(uint64_t x) { unsigned long i; _BitScanForward64(&i, x); return (int)i; }
static inline int clz64(uint64_t x) { unsigned long i; _BitScanReverse64(&i, x); return 63 - (int)i; }
static inline int ctz32(uint32_t x) { unsigned long i; _BitScanForward(&i, x); return (int)i; }
static inline int clz32(uint32_t x) { unsigned long i; _BitScanReverse(&i, x); return 31 - (int)i; }
#if !defined(SSCM_FORCE_SCALAR) && defined(_M_X64) && defined(__AVX2__)
static inline int popcount64(uint64_t x) { return (int)__popcnt64(x); }
static inline int popcount32(uint32_t x) { return (int)__popcnt(x); }
#elif !defined(SSCM_FORCE_SCALAR) && defined(_M_ARM64)
#include <arm64_neon.h>
static inline int popcount64(uint64_t x) {
    uint8x8_t c = vcnt_u8(vcreate_u8(x));
    return (int)vget_lane_u64(vpaddl_u32(vpaddl_u16(vpaddl_u8(c))), 0);
}
static inline int popcount32(uint32_t x) { return popcount64((uint64_t)x); }
#else
static inline int popcount64(uint64_t x) {
    x = x - ((x >> 1) & 0x5555555555555555ull);
    x = (x & 0x3333333333333333ull) + ((x >> 2) & 0x3333333333333333ull);
    x = (x + (x >> 4)) & 0x0F0F0F0F0F0F0F0Full;
    return (int)((x * 0x0101010101010101ull) >> 56);
}
static inline int popcount32(uint32_t x) { return popcount64((uint64_t)x); }
#endif
#elif defined(__CPROVER__)
/* Branchless SSA-shared binary-search / SWAR models for CBMC 6.11 (avoids CBMC's unshared 253KB-per-call
 * exponential AST expansion of `__builtin_clzll` / `__builtin_ctzll` / `__builtin_popcountll` AND avoids
 * `if`/early-`return` `goto_symex::guard` bloat while preserving `x != 0` UB precondition checks). */
static inline int ctz64(uint64_t x) {
#ifndef SSCM_CBMC_COVER_PASS
    __CPROVER_assert(x != 0ULL, "count trailing zeros is undefined for value zero");
#endif
    int c32 = ((x & 0xFFFFFFFFULL) == 0ULL);
    uint64_t x1 = c32 ? (x >> 32) : x;
    int c16 = ((x1 & 0xFFFFULL) == 0ULL);
    uint64_t x2 = c16 ? (x1 >> 16) : x1;
    int c8 = ((x2 & 0xFFULL) == 0ULL);
    uint64_t x3 = c8 ? (x2 >> 8) : x2;
    int c4 = ((x3 & 0xFULL) == 0ULL);
    uint64_t x4 = c4 ? (x3 >> 4) : x3;
    int c2 = ((x4 & 0x3ULL) == 0ULL);
    uint64_t x5 = c2 ? (x4 >> 2) : x4;
    int c1 = ((x5 & 0x1ULL) == 0ULL);
    return (c32 << 5) + (c16 << 4) + (c8 << 3) + (c4 << 2) + (c2 << 1) + c1;
}
static inline int clz64(uint64_t x) {
#ifndef SSCM_CBMC_COVER_PASS
    __CPROVER_assert(x != 0ULL, "count leading zeros is undefined for value zero");
#endif
    uint64_t y32 = x >> 32;  int c32 = (y32 != 0ULL); uint64_t x1 = c32 ? y32 : x;
    uint64_t y16 = x1 >> 16; int c16 = (y16 != 0ULL); uint64_t x2 = c16 ? y16 : x1;
    uint64_t y8  = x2 >> 8;  int c8  = (y8  != 0ULL); uint64_t x3 = c8  ? y8  : x2;
    uint64_t y4  = x3 >> 4;  int c4  = (y4  != 0ULL); uint64_t x4 = c4  ? y4  : x3;
    uint64_t y2  = x4 >> 2;  int c2  = (y2  != 0ULL); uint64_t x5 = c2  ? y2  : x4;
    uint64_t y1  = x5 >> 1;  int c1  = (y1  != 0ULL);
    int last = c1 ? 2 : (int)x5;
    return 64 - (c32 << 5) - (c16 << 4) - (c8 << 3) - (c4 << 2) - (c2 << 1) - last;
}
static inline int ctz32(uint32_t x) {
#ifndef SSCM_CBMC_COVER_PASS
    __CPROVER_assert(x != 0u, "count trailing zeros is undefined for value zero");
#endif
    int c16 = ((x & 0xFFFFu) == 0u);
    uint32_t x1 = c16 ? (x >> 16) : x;
    int c8 = ((x1 & 0xFFu) == 0u);
    uint32_t x2 = c8 ? (x1 >> 8) : x1;
    int c4 = ((x2 & 0xFu) == 0u);
    uint32_t x3 = c4 ? (x2 >> 4) : x2;
    int c2 = ((x3 & 0x3u) == 0u);
    uint32_t x4 = c2 ? (x3 >> 2) : x3;
    int c1 = ((x4 & 0x1u) == 0u);
    return (c16 << 4) + (c8 << 3) + (c4 << 2) + (c2 << 1) + c1;
}
static inline int clz32(uint32_t x) {
#ifndef SSCM_CBMC_COVER_PASS
    __CPROVER_assert(x != 0u, "count leading zeros is undefined for value zero");
#endif
    uint32_t y16 = x >> 16;  int c16 = (y16 != 0u); uint32_t x1 = c16 ? y16 : x;
    uint32_t y8  = x1 >> 8;  int c8  = (y8  != 0u); uint32_t x2 = c8  ? y8  : x1;
    uint32_t y4  = x2 >> 4;  int c4  = (y4  != 0u); uint32_t x3 = c4  ? y4  : x2;
    uint32_t y2  = x3 >> 2;  int c2  = (y2  != 0u); uint32_t x4 = c2  ? y2  : x3;
    uint32_t y1  = x4 >> 1;  int c1  = (y1  != 0u);
    int last = c1 ? 2 : (int)x4;
    return 32 - (c16 << 4) - (c8 << 3) - (c4 << 2) - (c2 << 1) - last;
}
static inline int popcount64(uint64_t x) {
    uint64_t x1 = x - ((x >> 1) & 0x5555555555555555ULL);
    uint64_t x2 = (x1 & 0x3333333333333333ULL) + ((x1 >> 2) & 0x3333333333333333ULL);
    uint64_t x3 = (x2 + (x2 >> 4)) & 0x0F0F0F0F0F0F0F0FULL;
    uint64_t x4 = x3 + (x3 >> 8);
    uint64_t x5 = x4 + (x4 >> 16);
    return (int)((x5 + (x5 >> 32)) & 0x7FULL);
}
static inline int popcount32(uint32_t x) {
    uint32_t x1 = x - ((x >> 1) & 0x55555555u);
    uint32_t x2 = (x1 & 0x33333333u) + ((x1 >> 2) & 0x33333333u);
    uint32_t x3 = (x2 + (x2 >> 4)) & 0x0F0F0F0Fu;
    uint32_t x4 = x3 + (x3 >> 8);
    return (int)((x4 + (x4 >> 16)) & 0x3Fu);
}
#else
static inline int ctz64(uint64_t x) { return __builtin_ctzll(x); }
static inline int clz64(uint64_t x) { return __builtin_clzll(x); }
static inline int ctz32(uint32_t x) { return __builtin_ctz(x); }
static inline int clz32(uint32_t x) { return __builtin_clz(x); }
static inline int popcount64(uint64_t x) { return __builtin_popcountll(x); }
static inline int popcount32(uint32_t x) { return __builtin_popcount(x); }
#endif

/* Advance pointer `p` to 64-byte alignment while preserving C11 pointer provenance (no integer->pointer cast).
 * Under `__CPROVER__`, `malloc`/`calloc`/`realloc` always return offset 0 (already 64-byte aligned). */
static inline char *sscm_align_ptr64(void *p) {
#ifdef __CPROVER__
    return (char *)p;
#else
    size_t mis = (size_t)((uintptr_t)p & 63u);
    return (char *)p + ((64u - mis) & 63u);
#endif
}

/* Parallel bit deposit (x86 BMI2 _pdep_u64, ARM64 SVE2-BITPERM svbdep_u64, or branchless early-exit loop). */
#if !defined(SSCM_FORCE_SCALAR) && ((defined(__BMI2__) && (defined(__x86_64__) || defined(_M_X64))) || (SSCM_MSVC && defined(_M_X64) && defined(__AVX2__)))
#include <immintrin.h>
static inline uint64_t pdep64(uint64_t val, uint64_t mask) { return _pdep_u64(val, mask); }
#elif !defined(SSCM_FORCE_SCALAR) && defined(__ARM_FEATURE_SVE2_BITPERM)
#include <arm_sve.h>
static inline uint64_t pdep64(uint64_t val, uint64_t mask) {
    return svlasta_u64(svptrue_b64(), svbdep_u64(svdup_n_u64(val), svdup_n_u64(mask)));
}
#else
static inline uint64_t pdep64(uint64_t val, uint64_t mask) {
    uint64_t res = 0;
    while (val && mask) {
        uint64_t lowest = mask & (~mask + 1ull);
        res |= lowest & ~((val & 1ull) - 1ull);
        mask ^= lowest;
        val >>= 1;
    }
    return res;
}
#endif

/* Unaligned little-endian 64-bit load & store (safe across strict-aliasing & alignment rules).
 * Under `__CPROVER__`, explicit `uint8_t` byte loads/stores preserve element-type alignment with
 * `uint8_t[]` stream buffers so CBMC field sensitivity resolves offsets without generating nested
 * `byte_extract_little_endian` / `byte_update_little_endian` type-punning trees. */
#if defined(__CPROVER__)
static inline uint64_t load_u64_le(const void *p) {
    const uint8_t *b = (const uint8_t *)p;
    return (uint64_t)b[0] | ((uint64_t)b[1] << 8) | ((uint64_t)b[2] << 16) | ((uint64_t)b[3] << 24) |
           ((uint64_t)b[4] << 32) | ((uint64_t)b[5] << 40) | ((uint64_t)b[6] << 48) | ((uint64_t)b[7] << 56);
}
static inline uint32_t load_u32_le(const void *p) {
    const uint8_t *b = (const uint8_t *)p;
    return (uint32_t)b[0] | ((uint32_t)b[1] << 8) | ((uint32_t)b[2] << 16) | ((uint32_t)b[3] << 24);
}
static inline uint16_t load_u16_le(const void *p) {
    const uint8_t *b = (const uint8_t *)p;
    return (uint16_t)((uint32_t)b[0] | ((uint32_t)b[1] << 8));
}
static inline void store_u64_le(void *p, uint64_t v) {
    uint8_t *b = (uint8_t *)p;
    b[0] = (uint8_t)v; b[1] = (uint8_t)(v >> 8); b[2] = (uint8_t)(v >> 16); b[3] = (uint8_t)(v >> 24);
    b[4] = (uint8_t)(v >> 32); b[5] = (uint8_t)(v >> 40); b[6] = (uint8_t)(v >> 48); b[7] = (uint8_t)(v >> 56);
}
static inline void store_u32_le(void *p, uint32_t v) {
    uint8_t *b = (uint8_t *)p;
    b[0] = (uint8_t)v; b[1] = (uint8_t)(v >> 8); b[2] = (uint8_t)(v >> 16); b[3] = (uint8_t)(v >> 24);
}
static inline void store_u16_le(void *p, uint16_t v) {
    uint8_t *b = (uint8_t *)p;
    b[0] = (uint8_t)v; b[1] = (uint8_t)(v >> 8);
}
#else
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

static inline uint16_t load_u16_le(const void *p) {
    uint16_t v;
    memcpy(&v, p, sizeof(v));
    return v;
}

static inline void store_u64_le(void *p, uint64_t v) { memcpy(p, &v, sizeof(v)); }
static inline void store_u32_le(void *p, uint32_t v) { memcpy(p, &v, sizeof(v)); }
static inline void store_u16_le(void *p, uint16_t v) { memcpy(p, &v, sizeof(v)); }
#endif

/* ---------------------------------------------------------------- atomics (sequentially consistent) */

#ifdef SSCM_VERIFY_SEQ
typedef int64_t atomic_i64;
typedef int atomic_i32;
static inline int64_t atomic_add64(atomic_i64 *p, int64_t v) { int64_t old = *p; *p = old + v; return old; }
static inline int64_t atomic_get64(const atomic_i64 *p) { return *p; }
static inline void atomic_set64(atomic_i64 *p, int64_t v) { *p = v; }
static inline int atomic_add32(atomic_i32 *p, int v) { int old = *p; *p = old + v; return old; }
static inline int atomic_get32(const atomic_i32 *p) { return *p; }
static inline void atomic_set32(atomic_i32 *p, int v) { *p = v; }
static inline int atomic_claim32(atomic_i32 *p, int v) {
    if (*p == 0) { *p = v; return 1; }
    return 0;
}
#elif SSCM_MSVC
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

#ifdef SSCM_VERIFY_SEQ
typedef struct { int dummy; } sscm_mutex;
typedef struct { int dummy; } sscm_cond;
#define SSCM_MUTEX_INIT {0}
#define SSCM_COND_INIT {0}
static inline void mutex_init(sscm_mutex *m) { (void)m; }
static inline void mutex_destroy(sscm_mutex *m) { (void)m; }
static inline void mutex_lock(sscm_mutex *m) { (void)m; }
static inline void mutex_unlock(sscm_mutex *m) { (void)m; }
static inline void cond_init(sscm_cond *c) { (void)c; }
static inline void cond_wait(sscm_cond *c, sscm_mutex *m) { (void)c; (void)m; }
static inline void cond_wait_ms(sscm_cond *c, sscm_mutex *m, int ms) { (void)c; (void)m; (void)ms; }
static inline void cond_signal(sscm_cond *c) { (void)c; }
static inline void cond_broadcast(sscm_cond *c) { (void)c; }
typedef void *(*sscm_thread_fn)(void *);
#define SSCM_THREAD_RETURN void *
static inline int thread_start(sscm_thread_fn fn, void *arg) { (void)fn; (void)arg; return -1; }
static inline double now_ms(void) { return 0.0; }
#elif defined(_WIN32)
#ifndef WIN32_LEAN_AND_MEAN
#define WIN32_LEAN_AND_MEAN
#endif
#ifndef NOMINMAX
#define NOMINMAX
#endif
#include <process.h>
#include <windows.h>
typedef SRWLOCK sscm_mutex;
typedef CONDITION_VARIABLE sscm_cond;
#define SSCM_MUTEX_INIT SRWLOCK_INIT
#define SSCM_COND_INIT CONDITION_VARIABLE_INIT
static inline void mutex_init(sscm_mutex *m) { InitializeSRWLock(m); }
static inline void mutex_destroy(sscm_mutex *m) { (void)m; }
static inline void mutex_lock(sscm_mutex *m) { AcquireSRWLockExclusive(m); }
static inline void mutex_unlock(sscm_mutex *m) { ReleaseSRWLockExclusive(m); }
static inline void cond_init(sscm_cond *c) { InitializeConditionVariable(c); }
static inline void cond_wait(sscm_cond *c, sscm_mutex *m) { SleepConditionVariableSRW(c, m, INFINITE, 0); }
static inline void cond_wait_ms(sscm_cond *c, sscm_mutex *m, int ms) { SleepConditionVariableSRW(c, m, (DWORD)ms, 0); }
static inline void cond_signal(sscm_cond *c) { WakeConditionVariable(c); }
static inline void cond_broadcast(sscm_cond *c) { WakeAllConditionVariable(c); }
typedef unsigned(__stdcall *sscm_thread_fn)(void *);
#define SSCM_THREAD_RETURN unsigned __stdcall
static inline int thread_start(sscm_thread_fn fn, void *arg) {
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
typedef pthread_mutex_t sscm_mutex;
typedef pthread_cond_t sscm_cond;
#define SSCM_MUTEX_INIT PTHREAD_MUTEX_INITIALIZER
#define SSCM_COND_INIT PTHREAD_COND_INITIALIZER
static inline void mutex_init(sscm_mutex *m) { pthread_mutex_init(m, NULL); }
static inline void mutex_destroy(sscm_mutex *m) { pthread_mutex_destroy(m); }
static inline void mutex_lock(sscm_mutex *m) { pthread_mutex_lock(m); }
static inline void mutex_unlock(sscm_mutex *m) { pthread_mutex_unlock(m); }
static inline void cond_init(sscm_cond *c) { pthread_cond_init(c, NULL); }
static inline void cond_wait(sscm_cond *c, sscm_mutex *m) { pthread_cond_wait(c, m); }
static inline void cond_wait_ms(sscm_cond *c, sscm_mutex *m, int ms) {
    struct timespec t;
    clock_gettime(CLOCK_REALTIME, &t);
    t.tv_sec += ms / 1000;
    t.tv_nsec += (long)(ms % 1000) * 1000000L;
    if (t.tv_nsec >= 1000000000L) { t.tv_sec++; t.tv_nsec -= 1000000000L; }
    pthread_cond_timedwait(c, m, &t);
}
static inline void cond_signal(sscm_cond *c) { pthread_cond_signal(c); }
static inline void cond_broadcast(sscm_cond *c) { pthread_cond_broadcast(c); }
typedef void *(*sscm_thread_fn)(void *);
#define SSCM_THREAD_RETURN void *
static inline int thread_start(sscm_thread_fn fn, void *arg) {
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

#if !defined(SSCM_FORCE_SCALAR) && defined(__AVX512F__) && defined(__AVX512BW__)
#define SSCM_SIMD_AVX512 1
#else
#define SSCM_SIMD_AVX512 0
#endif

#if !defined(SSCM_FORCE_SCALAR) && defined(__AVX2__)
#define SSCM_SIMD_AVX2 1
#else
#define SSCM_SIMD_AVX2 0
#endif

#if !defined(SSCM_FORCE_SCALAR) && defined(__ARM_FEATURE_SVE)
#define SSCM_SIMD_SVE 1
#else
#define SSCM_SIMD_SVE 0
#endif

#if !defined(SSCM_FORCE_SCALAR) && (defined(__x86_64__) || defined(_M_X64))
#if SSCM_MSVC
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

static inline int cpu_runs_avx2(void) {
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

static inline int cpu_runs_avx512(void) {
    if (!cpu_runs_avx2()) return 0;
    /* OS must save XMM (1), YMM (2), opmask k0-k7 (5), ZMM_Hi256 (6), Hi16_ZMM (7) -> 0xe6 */
    if ((xgetbv0() & 0xe6ull) != 0xe6ull) return 0;
    unsigned r0[4], r7[4];
    cpuid_ex(0, 0, r0);
    cpuid_ex(7, 0, r7);
    /* Classic AVX-512: AVX512F (16), AVX512DQ (17), AVX512BW (30), AVX512VL (31) */
    unsigned need7 = (1u << 16) | (1u << 17) | (1u << 30) | (1u << 31);
    if ((r7[1] & need7) == need7) return 1;
    /* Converged Intel AVX10.1/512+: CPUID.7.1:EDX[19] && CPUID.0x24.0:EBX[7:0] >= 1 && EBX[18] (512-bit) */
    if (r0[0] >= 0x24u && r7[0] >= 1u) {
        unsigned r7_1[4], r24[4];
        cpuid_ex(7, 1, r7_1);
        if ((r7_1[3] >> 19) & 1u) {
            cpuid_ex(0x24u, 0, r24);
            if ((r24[1] & 0xFFu) >= 1u && ((r24[1] >> 18) & 1u)) return 1;
        }
    }
    return 0;
}
#else
static inline int cpu_runs_avx2(void) { return 0; }
static inline int cpu_runs_avx512(void) { return 0; }
#endif

#if !defined(SSCM_FORCE_SCALAR) && (defined(__aarch64__) || defined(_M_ARM64))
#define SSCM_ARM64_NEON 1
static inline int cpu_has_neon(void) { return 1; }
#else
#define SSCM_ARM64_NEON 0
static inline int cpu_has_neon(void) { return 0; }
#endif

#if !defined(SSCM_FORCE_SCALAR) && defined(__aarch64__) && defined(__linux__)
#include <sys/auxv.h>
#ifndef HWCAP_SVE
#define HWCAP_SVE (1UL << 22)
#endif
#ifndef AT_HWCAP2
#define AT_HWCAP2 26
#endif
#ifndef HWCAP2_SVE2BITPERM
#define HWCAP2_SVE2BITPERM (1UL << 4)
#endif
static inline int cpu_runs_sve(void) {
#if defined(__ARM_FEATURE_SVE2_BITPERM)
    return ((getauxval(AT_HWCAP) & HWCAP_SVE) != 0UL) &&
           ((getauxval(AT_HWCAP2) & HWCAP2_SVE2BITPERM) != 0UL);
#else
    return (getauxval(AT_HWCAP) & HWCAP_SVE) != 0UL;
#endif
}
#elif !defined(SSCM_FORCE_SCALAR) && defined(__ARM_FEATURE_SVE)
static inline int cpu_runs_sve(void) { return 1; }
#else
static inline int cpu_runs_sve(void) { return 0; }
#endif

#endif /* SSCM_PORT_H */
