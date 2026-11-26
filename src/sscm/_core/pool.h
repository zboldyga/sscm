/* pool.h: Persistent fork-safe worker thread pool for sscm kernels.
   Included after `scratch`, `scratch_spec`, `scratch_carve`, `SSCM_ENOMEM`, and `SSCM_EINTR` are defined. */
#ifndef SSCM_POOL_H
#define SSCM_POOL_H

#include <stdlib.h>
#include "port.h"

#define SSCM_MAXT 256
#define SSCM_POLL_MS 20.0
#define SSCM_ARENA_KEEP ((size_t)64 << 20)

typedef void (*sscm_item_fn)(void *ctx, int64_t item, sscm_scratch *s);

typedef struct sscm_arena {
    char *p;
    size_t cap;
    atomic_i64 tracked_cap;
    struct sscm_arena *next;
    struct sscm_arena *next_all;
} sscm_arena;

struct sscm_job {
    sscm_item_fn fn;
    void *ctx;
    int64_t n;
    const sscm_scratch_spec *spec;
    atomic_i64 next;
    atomic_i32 next_slot;
    atomic_i32 cancel;
    int cap;
    int limit;
    int active;
    struct sscm_job *link;
    int (*hook)(void *);
    void *hook_arg;
    double last_poll;
};

static struct {
    sscm_mutex mu;
    sscm_cond work;
    sscm_cond done;
    int workers;
    int idle;
    int total;
    int peak;
    int64_t calls;
    struct sscm_job *open;
    sscm_arena *spare;
    sscm_arena *all;
    int forked;
    atomic_i32 budget;
} SSCM_POOL = {SSCM_MUTEX_INIT, SSCM_COND_INIT, SSCM_COND_INIT, 0, 0, 0, 0, 0, NULL, NULL, NULL, 0, 0};

#ifndef SSCM_API
#define SSCM_API static
#endif

static SSCM_TLS int (*sscm_tls_hook)(void *);
static SSCM_TLS void *sscm_tls_hook_arg;

SSCM_API void sscm_set_interrupt_hook(int (*hook)(void *), void *arg) {
    sscm_tls_hook = hook;
    sscm_tls_hook_arg = arg;
}

SSCM_API void sscm_set_thread_budget(int n) {
    atomic_set32(&SSCM_POOL.budget, n < 0 ? 0 : n > SSCM_MAXT ? SSCM_MAXT : n);
}

SSCM_API void sscm_pool_stats(int64_t out[4], int reset) {
    mutex_lock(&SSCM_POOL.mu);
    out[0] = SSCM_POOL.workers;
    out[1] = SSCM_POOL.total;
    out[2] = SSCM_POOL.peak;
    out[3] = SSCM_POOL.calls;
    if (reset) SSCM_POOL.peak = SSCM_POOL.total;
    mutex_unlock(&SSCM_POOL.mu);
}

SSCM_API uint64_t sscm_pool_arena_bytes(void) {
    uint64_t total = 0ULL;
    mutex_lock(&SSCM_POOL.mu);
    for (const sscm_arena *it = SSCM_POOL.all; it; it = it->next_all) {
        int64_t c = atomic_get64(&it->tracked_cap);
        if (c > 0) total += (uint64_t)c;
    }
    mutex_unlock(&SSCM_POOL.mu);
    return total;
}

#ifndef _WIN32
static void sscm_atfork_prepare(void) { mutex_lock(&SSCM_POOL.mu); }
static void sscm_atfork_parent(void) { mutex_unlock(&SSCM_POOL.mu); }
static void sscm_atfork_child(void) {
    mutex_unlock(&SSCM_POOL.mu);
    cond_init(&SSCM_POOL.work);
    cond_init(&SSCM_POOL.done);
    SSCM_POOL.workers = SSCM_POOL.idle = SSCM_POOL.total = SSCM_POOL.peak = 0;
    SSCM_POOL.calls = 0;
    SSCM_POOL.open = NULL;
    SSCM_POOL.spare = NULL;
    SSCM_POOL.all = NULL;
}
#endif

static int sscm_arena_reserve(sscm_arena *a, size_t bytes) {
    if (a->cap >= bytes) return 0;
    free(a->p);
    size_t cap = bytes + bytes / 4;
    if (cap < bytes) {
        a->p = NULL;
        a->cap = 0;
        atomic_set64(&a->tracked_cap, 0);
        return -1;
    }
    a->p = (char *)malloc(cap);
    a->cap = a->p ? cap : 0;
    atomic_set64(&a->tracked_cap, (int64_t)a->cap);
    return a->p ? 0 : -1;
}

static int sscm_scratch_carve(sscm_arena *a, const sscm_scratch_spec *spec, sscm_scratch *s);

static int sscm_poll_due(struct sscm_job *j) {
    double t = now_ms();
    if (t - j->last_poll < SSCM_POLL_MS) return 0;
    j->last_poll = t;
    return 1;
}

static inline int sscm_job_stop(sscm_scratch *s) {
    struct sscm_job *j = s->job;
    if (!j) return 0;
    if (s->caller && j->hook && sscm_poll_due(j) && j->hook(j->hook_arg)) {
        atomic_claim32(&j->cancel, SSCM_EINTR);
    }
    return atomic_get32(&j->cancel) != 0;
}

static inline int sscm_job_stop_often(sscm_scratch *s) {
    return (++s->ticks & 15) == 0 && sscm_job_stop(s);
}

static int sscm_run_items(struct sscm_job *j, sscm_arena *a, int caller) {
    sscm_scratch s;
    memset(&s, 0, sizeof(s));
    if (j->spec && sscm_scratch_carve(a, j->spec, &s)) return SSCM_ENOMEM;
    s.job = j;
    s.caller = caller;
    s.slot = atomic_add32(&j->next_slot, 1);
    while (!atomic_get32(&j->cancel)) {
        int64_t i = atomic_add64(&j->next, 1);
        if (i >= j->n) break;
        j->fn(j->ctx, i, &s);
        if (caller) sscm_job_stop(&s);
    }
    return 0;
}

static struct sscm_job *sscm_pick_job(void) {
    for (struct sscm_job *j = SSCM_POOL.open; j; j = j->link) {
        int64_t want = j->n < j->cap ? j->n : j->cap;
        if (j->active < want && SSCM_POOL.total < j->limit &&
            !atomic_get32(&j->cancel) && atomic_get64(&j->next) < j->n) {
            return j;
        }
    }
    return NULL;
}

static SSCM_THREAD_RETURN sscm_worker_main(void *arg) {
    sscm_arena *a = (sscm_arena *)arg;
    mutex_lock(&SSCM_POOL.mu);
    for (;;) {
        struct sscm_job *j = sscm_pick_job();
        if (!j) {
            SSCM_POOL.idle++;
            cond_wait(&SSCM_POOL.work, &SSCM_POOL.mu);
            SSCM_POOL.idle--;
            continue;
        }
        j->active++;
        if (++SSCM_POOL.total > SSCM_POOL.peak) SSCM_POOL.peak = SSCM_POOL.total;
        mutex_unlock(&SSCM_POOL.mu);

        int werr = sscm_run_items(j, a, 0);
        if (werr) atomic_claim32(&j->cancel, werr);
        if (a->cap > SSCM_ARENA_KEEP) {
            free(a->p);
            a->p = NULL;
            a->cap = 0;
            atomic_set64(&a->tracked_cap, 0);
        }

        mutex_lock(&SSCM_POOL.mu);
        j->active--;
        SSCM_POOL.total--;
        cond_broadcast(&SSCM_POOL.done);
    }
#ifdef _WIN32
    return 0;
#else
    return NULL;
#endif
}

static int sscm_caller_wait(struct sscm_job *j) {
    if (!j->hook) {
        cond_wait(&SSCM_POOL.done, &SSCM_POOL.mu);
        return 0;
    }
    cond_wait_ms(&SSCM_POOL.done, &SSCM_POOL.mu, (int)SSCM_POLL_MS);
    if (!sscm_poll_due(j)) return 0;
    mutex_unlock(&SSCM_POOL.mu);
    int stop = j->hook(j->hook_arg);
    mutex_lock(&SSCM_POOL.mu);
    return stop;
}

static int sscm_parallel_for(
    int64_t n, int nthreads, sscm_item_fn fn, void *ctx, const sscm_scratch_spec *spec
) {
    if (n <= 0) return 0;
    struct sscm_job j;
    memset(&j, 0, sizeof(j));
    j.fn = fn;
    j.ctx = ctx;
    j.n = n;
    j.spec = spec;
    j.cap = nthreads < 1 ? 1 : nthreads > SSCM_MAXT ? SSCM_MAXT : nthreads;
    int budget = atomic_get32(&SSCM_POOL.budget);
    j.limit = budget > j.cap ? budget : j.cap;
    j.hook = sscm_tls_hook;
    j.hook_arg = sscm_tls_hook_arg;
    j.last_poll = now_ms();

    mutex_lock(&SSCM_POOL.mu);
#ifndef _WIN32
    if (!SSCM_POOL.forked) {
        pthread_atfork(sscm_atfork_prepare, sscm_atfork_parent, sscm_atfork_child);
        SSCM_POOL.forked = 1;
    }
#endif
    while (SSCM_POOL.total >= j.limit) {
        if (sscm_caller_wait(&j)) {
            mutex_unlock(&SSCM_POOL.mu);
            return SSCM_EINTR;
        }
    }
    j.active = 1;
    if (++SSCM_POOL.total > SSCM_POOL.peak) SSCM_POOL.peak = SSCM_POOL.total;
    SSCM_POOL.calls++;
    sscm_arena *a = SSCM_POOL.spare;
    if (a) {
        SSCM_POOL.spare = a->next;
    } else {
        a = (sscm_arena *)calloc(1, sizeof(sscm_arena));
        if (a) {
            a->next_all = SSCM_POOL.all;
            SSCM_POOL.all = a;
        }
    }
    int helpers = (int)((n < j.cap ? n : j.cap) - 1);
    if (helpers > 0) {
        j.link = SSCM_POOL.open;
        SSCM_POOL.open = &j;
        while (SSCM_POOL.workers < helpers) {
            sscm_arena *wa = (sscm_arena *)calloc(1, sizeof(sscm_arena));
            if (!wa || thread_start(sscm_worker_main, wa)) {
                free(wa);
                break;
            }
            wa->next_all = SSCM_POOL.all;
            SSCM_POOL.all = wa;
            SSCM_POOL.workers++;
        }
        if (helpers >= SSCM_POOL.idle) cond_broadcast(&SSCM_POOL.work);
        else for (int i = 0; i < helpers; i++) cond_signal(&SSCM_POOL.work);
    }
    mutex_unlock(&SSCM_POOL.mu);

    int err = a ? sscm_run_items(&j, a, 1) : SSCM_ENOMEM;
    if (err) atomic_claim32(&j.cancel, err);

    mutex_lock(&SSCM_POOL.mu);
    if (helpers > 0) {
        struct sscm_job **pp = &SSCM_POOL.open;
        while (*pp != &j) pp = &(*pp)->link;
        *pp = j.link;
    }
    j.active--;
    SSCM_POOL.total--;
    while (j.active > 0) {
        if (sscm_caller_wait(&j)) atomic_claim32(&j.cancel, SSCM_EINTR);
    }
    if (a) {
        if (a->cap > SSCM_ARENA_KEEP) {
            free(a->p);
            a->p = NULL;
            a->cap = 0;
            atomic_set64(&a->tracked_cap, 0);
        }
        a->next = SSCM_POOL.spare;
        SSCM_POOL.spare = a;
    }
    cond_broadcast(&SSCM_POOL.done);
    if (SSCM_POOL.open && SSCM_POOL.idle) cond_broadcast(&SSCM_POOL.work);
    mutex_unlock(&SSCM_POOL.mu);
    return atomic_get32(&j.cancel);
}

#endif /* SSCM_POOL_H */
