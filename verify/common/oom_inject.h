/* oom_inject.h: Thread-safe deterministic fail-at-k-th-allocation interposer & live leak tracker.
 *
 * Usage:
 * 1. In the test driver TU (`test_oom_determinism.cpp`), define `#define SSCM_OOM_IMPLEMENTATION 1`
 *    before `#include "oom_inject.h"`.
 * 2. Compile `isa_backend_tu.c` with `-DSSCM_ENABLE_OOM_INJECT` (and optionally `-DSSCM_VERIFY_SEQ`
 *    so worker scratch arenas are freed immediately at the end of every `sscm_parallel_for` call).
 *    All `malloc`, `calloc`, `realloc`, and `free` calls inside the C11 core
 *    route through `sscm_oom_*` while preserving exact byte-granularity ASan/LSan redzones on the
 *    underlying system allocations.
 */
#ifndef SSCM_VERIFY_OOM_INJECT_H
#define SSCM_VERIFY_OOM_INJECT_H

/* Pre-include all standard C/POSIX headers used by `src/sscm/_core/`
 * BEFORE defining `malloc`/`calloc`/`realloc`/`free` macros so system headers are unaffected. */
#include <float.h>
#include <math.h>
#include <stdatomic.h>
#include <stddef.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#if defined(__has_include)
#if __has_include("port.h")
#include "port.h"
#elif __has_include("../../src/sscm/_core/port.h")
#include "../../src/sscm/_core/port.h"
#endif
#else
#include "../../src/sscm/_core/port.h"
#endif

#ifdef __cplusplus
extern "C" {
#endif

void sscm_oom_set_tracking(int enabled);
void sscm_oom_reset(void);
void sscm_oom_arm(uint64_t fail_at_call);
void sscm_oom_arm_ex(uint64_t fail_at_call, int persistent);
void sscm_oom_disarm(void);

uint64_t sscm_oom_call_count(void);
uint64_t sscm_oom_fail_count(void);
size_t sscm_oom_live_allocs(void);
size_t sscm_oom_live_bytes(void);
size_t sscm_oom_peak_bytes(void);

void *sscm_oom_malloc(size_t sz);
void *sscm_oom_calloc(size_t nmemb, size_t sz);
void *sscm_oom_realloc(void *ptr, size_t sz);
void sscm_oom_free(void *ptr);

#ifdef __cplusplus
}
#endif

#ifdef SSCM_OOM_IMPLEMENTATION

typedef struct {
    uintptr_t ptr;   /* 0 = empty, ~(uintptr_t)0 = tombstone */
    size_t bytes;
} sscm_oom_slot;

static atomic_int g_sscm_oom_tracking = 0;

static struct {
#if defined(_WIN32)
    SRWLOCK mu;
#else
    pthread_mutex_t mu;
#endif
    int inited;
    uint64_t fail_at;       /* 0 = disabled, >= 1 = 1-based allocation attempt index */
    int persistent;         /* 1 -> fail all calls >= fail_at; 0 -> fail only call == fail_at */
    uint64_t call_count;
    uint64_t fail_count;
    size_t live_allocs;
    size_t live_bytes;
    size_t peak_bytes;
    sscm_oom_slot *table;
    size_t cap;             /* power of two */
    size_t occupied;        /* live + tombstones */
} g_sscm_oom = {
#if defined(_WIN32)
    SRWLOCK_INIT,
#else
    PTHREAD_MUTEX_INITIALIZER,
#endif
    0, 0ULL, 0, 0ULL, 0ULL, 0u, 0u, 0u, NULL, 0u, 0u
};

static inline void sscm_oom_lock(void) {
#if defined(_WIN32)
    AcquireSRWLockExclusive(&g_sscm_oom.mu);
#else
    pthread_mutex_lock(&g_sscm_oom.mu);
#endif
}

static inline void sscm_oom_unlock(void) {
#if defined(_WIN32)
    ReleaseSRWLockExclusive(&g_sscm_oom.mu);
#else
    pthread_mutex_unlock(&g_sscm_oom.mu);
#endif
}

static inline uint64_t sscm_oom_hash_ptr(uintptr_t p) {
    uint64_t x = (uint64_t)p;
    x ^= x >> 30;
    x *= 0xbf58476d1ce4e5b9ULL;
    x ^= x >> 27;
    x *= 0x94d049bb133111ebULL;
    x ^= x >> 31;
    return x;
}

static void sscm_oom_rehash_locked(size_t new_cap) {
    sscm_oom_slot *nt = (sscm_oom_slot *)calloc(new_cap, sizeof(sscm_oom_slot));
    if (!nt) {
        fprintf(stderr, "FATAL [oom_inject]: internal tracker calloc(%zu) failed\n", new_cap);
        abort();
    }
    size_t mask = new_cap - 1u;
    size_t live = 0u;
    for (size_t i = 0u; i < g_sscm_oom.cap; i++) {
        uintptr_t p = g_sscm_oom.table[i].ptr;
        if (p != 0u && p != ~(uintptr_t)0) {
            size_t h = (size_t)sscm_oom_hash_ptr(p) & mask;
            while (nt[h].ptr != 0u) h = (h + 1u) & mask;
            nt[h] = g_sscm_oom.table[i];
            live++;
        }
    }
    free(g_sscm_oom.table);
    g_sscm_oom.table = nt;
    g_sscm_oom.cap = new_cap;
    g_sscm_oom.occupied = live;
}

static void sscm_oom_insert_locked(void *ptr, size_t bytes) {
    if (g_sscm_oom.cap == 0u) {
        sscm_oom_rehash_locked(4096u);
    } else if ((g_sscm_oom.occupied + 1u) * 2u >= g_sscm_oom.cap) {
        size_t next_cap = (g_sscm_oom.live_allocs * 4u >= g_sscm_oom.cap) ? (g_sscm_oom.cap * 2u) : g_sscm_oom.cap;
        sscm_oom_rehash_locked(next_cap);
    }
    uintptr_t key = (uintptr_t)ptr;
    size_t mask = g_sscm_oom.cap - 1u;
    size_t h = (size_t)sscm_oom_hash_ptr(key) & mask;
    size_t first_tomb = ~(size_t)0;
    for (;;) {
        uintptr_t cur = g_sscm_oom.table[h].ptr;
        if (cur == 0u) {
            size_t dst = (first_tomb != ~(size_t)0) ? first_tomb : h;
            if (first_tomb == ~(size_t)0) g_sscm_oom.occupied++;
            g_sscm_oom.table[dst].ptr = key;
            g_sscm_oom.table[dst].bytes = bytes;
            break;
        }
        if (cur == key) {
            fprintf(stderr, "FATAL [oom_inject]: duplicate live pointer %p inserted\n", ptr);
            abort();
        }
        if (cur == ~(uintptr_t)0 && first_tomb == ~(size_t)0) {
            first_tomb = h;
        }
        h = (h + 1u) & mask;
    }
    g_sscm_oom.live_allocs++;
    g_sscm_oom.live_bytes += bytes;
    if (g_sscm_oom.live_bytes > g_sscm_oom.peak_bytes) {
        g_sscm_oom.peak_bytes = g_sscm_oom.live_bytes;
    }
}

static size_t sscm_oom_remove_locked(void *ptr) {
    if (g_sscm_oom.cap == 0u) {
        fprintf(stderr, "FATAL [oom_inject]: free(%p) with empty tracker table\n", ptr);
        abort();
    }
    uintptr_t key = (uintptr_t)ptr;
    size_t mask = g_sscm_oom.cap - 1u;
    size_t h = (size_t)sscm_oom_hash_ptr(key) & mask;
    for (;;) {
        uintptr_t cur = g_sscm_oom.table[h].ptr;
        if (cur == 0u) {
            fprintf(stderr, "FATAL [oom_inject]: invalid or double free(%p)\n", ptr);
            abort();
        }
        if (cur == key) {
            size_t bytes = g_sscm_oom.table[h].bytes;
            g_sscm_oom.table[h].ptr = ~(uintptr_t)0;
            g_sscm_oom.table[h].bytes = 0u;
            g_sscm_oom.live_allocs--;
            g_sscm_oom.live_bytes -= bytes;
            return bytes;
        }
        h = (h + 1u) & mask;
    }
}

static int sscm_oom_should_fail_locked(void) {
    uint64_t idx = ++g_sscm_oom.call_count;
    if (g_sscm_oom.fail_at == 0ULL) return 0;
    int hit = g_sscm_oom.persistent ? (idx >= g_sscm_oom.fail_at) : (idx == g_sscm_oom.fail_at);
    if (hit) g_sscm_oom.fail_count++;
    return hit;
}

void sscm_oom_set_tracking(int enabled) {
    sscm_oom_lock();
    if (enabled && g_sscm_oom.cap == 0u) sscm_oom_rehash_locked(4096u);
    atomic_store_explicit(&g_sscm_oom_tracking, enabled ? 1 : 0, memory_order_release);
    sscm_oom_unlock();
}

void sscm_oom_reset(void) {
    sscm_oom_lock();
    g_sscm_oom.fail_at = 0ULL;
    g_sscm_oom.persistent = 0;
    g_sscm_oom.call_count = 0ULL;
    g_sscm_oom.fail_count = 0ULL;
    g_sscm_oom.peak_bytes = g_sscm_oom.live_bytes;
    sscm_oom_unlock();
}

void sscm_oom_arm_ex(uint64_t fail_at_call, int persistent) {
    sscm_oom_lock();
    if (g_sscm_oom.cap == 0u) sscm_oom_rehash_locked(4096u);
    atomic_store_explicit(&g_sscm_oom_tracking, 1, memory_order_release);
    g_sscm_oom.fail_at = fail_at_call;
    g_sscm_oom.persistent = persistent;
    g_sscm_oom.call_count = 0ULL;
    g_sscm_oom.fail_count = 0ULL;
    g_sscm_oom.peak_bytes = g_sscm_oom.live_bytes;
    sscm_oom_unlock();
}

void sscm_oom_arm(uint64_t fail_at_call) {
    sscm_oom_arm_ex(fail_at_call, 1);
}

void sscm_oom_disarm(void) {
    sscm_oom_lock();
    g_sscm_oom.fail_at = 0ULL;
    g_sscm_oom.persistent = 0;
    sscm_oom_unlock();
}

uint64_t sscm_oom_call_count(void) {
    sscm_oom_lock();
    uint64_t c = g_sscm_oom.call_count;
    sscm_oom_unlock();
    return c;
}

uint64_t sscm_oom_fail_count(void) {
    sscm_oom_lock();
    uint64_t c = g_sscm_oom.fail_count;
    sscm_oom_unlock();
    return c;
}

size_t sscm_oom_live_allocs(void) {
    sscm_oom_lock();
    size_t n = g_sscm_oom.live_allocs;
    sscm_oom_unlock();
    return n;
}

size_t sscm_oom_live_bytes(void) {
    sscm_oom_lock();
    size_t b = g_sscm_oom.live_bytes;
    sscm_oom_unlock();
    return b;
}

size_t sscm_oom_peak_bytes(void) {
    sscm_oom_lock();
    size_t b = g_sscm_oom.peak_bytes;
    sscm_oom_unlock();
    return b;
}

void *sscm_oom_malloc(size_t sz) {
    if (!atomic_load_explicit(&g_sscm_oom_tracking, memory_order_acquire)) {
        return malloc(sz > 0u ? sz : 1u);
    }
    sscm_oom_lock();
    if (sscm_oom_should_fail_locked()) {
        sscm_oom_unlock();
        return NULL;
    }
    sscm_oom_unlock();

    size_t real_sz = (sz > 0u) ? sz : 1u;
    void *p = malloc(real_sz);
    if (!p) return NULL;

    sscm_oom_lock();
    sscm_oom_insert_locked(p, sz);
    sscm_oom_unlock();
    return p;
}

void *sscm_oom_calloc(size_t nmemb, size_t sz) {
    if (!atomic_load_explicit(&g_sscm_oom_tracking, memory_order_acquire)) {
        return calloc((nmemb > 0u && sz > 0u) ? nmemb : 1u, (nmemb > 0u && sz > 0u) ? sz : 1u);
    }
    if (nmemb != 0u && sz > (~(size_t)0) / nmemb) {
        return NULL;
    }
    sscm_oom_lock();
    if (sscm_oom_should_fail_locked()) {
        sscm_oom_unlock();
        return NULL;
    }
    sscm_oom_unlock();

    size_t total = nmemb * sz;
    void *p = calloc((nmemb > 0u && sz > 0u) ? nmemb : 1u, (nmemb > 0u && sz > 0u) ? sz : 1u);
    if (!p) return NULL;

    sscm_oom_lock();
    sscm_oom_insert_locked(p, total);
    sscm_oom_unlock();
    return p;
}

void *sscm_oom_realloc(void *ptr, size_t sz) {
    if (!atomic_load_explicit(&g_sscm_oom_tracking, memory_order_acquire)) {
        return realloc(ptr, sz);
    }
    if (!ptr) {
        return sscm_oom_malloc(sz);
    }
    if (sz == 0u) {
        sscm_oom_free(ptr);
        return NULL;
    }

    sscm_oom_lock();
    if (sscm_oom_should_fail_locked()) {
        /* Standard C realloc failure contract: `ptr` remains valid and owned by caller! */
        sscm_oom_unlock();
        return NULL;
    }
    /* Look up existing size while holding lock so we can copy & free deterministically
       without races if real `realloc` reuses the same address on another thread. */
    size_t old_bytes = sscm_oom_remove_locked(ptr);
    sscm_oom_unlock();

    void *np = malloc(sz);
    if (!np) {
        /* Restore original pointer entry if underlying OS malloc unexpectedly failed. */
        sscm_oom_lock();
        sscm_oom_insert_locked(ptr, old_bytes);
        sscm_oom_unlock();
        return NULL;
    }
    size_t copy_n = (old_bytes < sz) ? old_bytes : sz;
    if (copy_n > 0u) memcpy(np, ptr, copy_n);
    free(ptr);

    sscm_oom_lock();
    sscm_oom_insert_locked(np, sz);
    sscm_oom_unlock();
    return np;
}

void sscm_oom_free(void *ptr) {
    if (!ptr) return;
    if (!atomic_load_explicit(&g_sscm_oom_tracking, memory_order_acquire)) {
        free(ptr);
        return;
    }
    sscm_oom_lock();
    (void)sscm_oom_remove_locked(ptr);
    sscm_oom_unlock();
    free(ptr);
}

#endif /* SSCM_OOM_IMPLEMENTATION */

#ifdef SSCM_OOM_INTERPOSE_MACROS
#define malloc(sz)        sscm_oom_malloc(sz)
#define calloc(nmemb, sz) sscm_oom_calloc((nmemb), (sz))
#define realloc(ptr, sz)  sscm_oom_realloc((ptr), (sz))
#define free(ptr)         sscm_oom_free(ptr)
#endif

#endif /* SSCM_VERIFY_OOM_INJECT_H */
