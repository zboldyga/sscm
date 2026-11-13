/* pool.h: Persistent fork-safe worker thread pool for cscm kernels.
   Included after `scratch`, `scratch_spec`, `scratch_carve`, `CSCM_ENOMEM`, and `CSCM_EINTR` are defined. */
#ifndef CSCM_POOL_H
#define CSCM_POOL_H

#include <stdlib.h>
#include "port.h"

#define CSCM_MAXT 256
#define CSCM_POLL_MS 20.0
#define CSCM_ARENA_KEEP ((size_t)64 << 20)

typedef void (*cscm_item_fn)(void *ctx, int64_t item, cscm_scratch *s);

typedef struct cscm_arena {
    char *p;
    size_t cap;
    struct cscm_arena *next;
} cscm_arena;

struct cscm_job {
    cscm_item_fn fn;
    void *ctx;
    int64_t n;
    const cscm_scratch_spec *spec;
    atomic_i64 next;
    atomic_i32 next_slot;
    atomic_i32 cancel;
    int cap;
    int limit;
    int active;
    struct cscm_job *link;
    int (*hook)(void *);
    void *hook_arg;
    double last_poll;
};

static struct {
    cscm_mutex mu;
    cscm_cond work;
    cscm_cond done;
    int workers;
    int idle;
    int total;
    int peak;
    int64_t calls;
    struct cscm_job *open;
    cscm_arena *spare;
    int forked;
    atomic_i32 budget;
} CSCM_POOL = {CSCM_MUTEX_INIT, CSCM_COND_INIT, CSCM_COND_INIT, 0, 0, 0, 0, 0, NULL, NULL, 0, 0};

#ifndef CSCM_API
#define CSCM_API static
#endif

static CSCM_TLS int (*cscm_tls_hook)(void *);
static CSCM_TLS void *cscm_tls_hook_arg;

CSCM_API void cscm_set_interrupt_hook(int (*hook)(void *), void *arg) {
    cscm_tls_hook = hook;
    cscm_tls_hook_arg = arg;
}

CSCM_API void cscm_set_thread_budget(int n) {
    atomic_set32(&CSCM_POOL.budget, n < 0 ? 0 : n > CSCM_MAXT ? CSCM_MAXT : n);
}

CSCM_API void cscm_pool_stats(int64_t out[4], int reset) {
    mutex_lock(&CSCM_POOL.mu);
    out[0] = CSCM_POOL.workers;
    out[1] = CSCM_POOL.total;
    out[2] = CSCM_POOL.peak;
    out[3] = CSCM_POOL.calls;
    if (reset) CSCM_POOL.peak = CSCM_POOL.total;
    mutex_unlock(&CSCM_POOL.mu);
}

#ifndef _WIN32
static void cscm_atfork_prepare(void) { mutex_lock(&CSCM_POOL.mu); }
static void cscm_atfork_parent(void) { mutex_unlock(&CSCM_POOL.mu); }
static void cscm_atfork_child(void) {
    mutex_unlock(&CSCM_POOL.mu);
    cond_init(&CSCM_POOL.work);
    cond_init(&CSCM_POOL.done);
    CSCM_POOL.workers = CSCM_POOL.idle = CSCM_POOL.total = CSCM_POOL.peak = 0;
    CSCM_POOL.calls = 0;
    CSCM_POOL.open = NULL;
}
#endif

static int cscm_arena_reserve(cscm_arena *a, size_t bytes) {
    if (a->cap >= bytes) return 0;
    free(a->p);
    size_t cap = bytes + bytes / 4;
    if (cap < bytes) return -1;
    a->p = (char *)malloc(cap);
    a->cap = a->p ? cap : 0;
    return a->p ? 0 : -1;
}

static int cscm_scratch_carve(cscm_arena *a, const cscm_scratch_spec *spec, cscm_scratch *s);

static int cscm_poll_due(struct cscm_job *j) {
    double t = now_ms();
    if (t - j->last_poll < CSCM_POLL_MS) return 0;
    j->last_poll = t;
    return 1;
}

static inline int cscm_job_stop(cscm_scratch *s) {
    struct cscm_job *j = s->job;
    if (!j) return 0;
    if (s->caller && j->hook && cscm_poll_due(j) && j->hook(j->hook_arg)) {
        atomic_claim32(&j->cancel, CSCM_EINTR);
    }
    return atomic_get32(&j->cancel) != 0;
}

static inline int cscm_job_stop_often(cscm_scratch *s) {
    return (++s->ticks & 15) == 0 && cscm_job_stop(s);
}

static int cscm_run_items(struct cscm_job *j, cscm_arena *a, int caller) {
    cscm_scratch s;
    memset(&s, 0, sizeof(s));
    if (j->spec && cscm_scratch_carve(a, j->spec, &s)) return CSCM_ENOMEM;
    s.job = j;
    s.caller = caller;
    s.slot = atomic_add32(&j->next_slot, 1);
    while (!atomic_get32(&j->cancel)) {
        int64_t i = atomic_add64(&j->next, 1);
        if (i >= j->n) break;
        j->fn(j->ctx, i, &s);
        if (caller) cscm_job_stop(&s);
    }
    return 0;
}

static struct cscm_job *cscm_pick_job(void) {
    for (struct cscm_job *j = CSCM_POOL.open; j; j = j->link) {
        int64_t want = j->n < j->cap ? j->n : j->cap;
        if (j->active < want && CSCM_POOL.total < j->limit &&
            !atomic_get32(&j->cancel) && atomic_get64(&j->next) < j->n) {
            return j;
        }
    }
    return NULL;
}

static CSCM_THREAD_RETURN cscm_worker_main(void *arg) {
    cscm_arena *a = (cscm_arena *)arg;
    mutex_lock(&CSCM_POOL.mu);
    for (;;) {
        struct cscm_job *j = cscm_pick_job();
        if (!j) {
            CSCM_POOL.idle++;
            cond_wait(&CSCM_POOL.work, &CSCM_POOL.mu);
            CSCM_POOL.idle--;
            continue;
        }
        j->active++;
        if (++CSCM_POOL.total > CSCM_POOL.peak) CSCM_POOL.peak = CSCM_POOL.total;
        mutex_unlock(&CSCM_POOL.mu);

        int werr = cscm_run_items(j, a, 0);
        if (werr) atomic_claim32(&j->cancel, werr);
        if (a->cap > CSCM_ARENA_KEEP) {
            free(a->p);
            a->p = NULL;
            a->cap = 0;
        }

        mutex_lock(&CSCM_POOL.mu);
        j->active--;
        CSCM_POOL.total--;
        cond_broadcast(&CSCM_POOL.done);
    }
#ifdef _WIN32
    return 0;
#else
    return NULL;
#endif
}

static int cscm_caller_wait(struct cscm_job *j) {
    if (!j->hook) {
        cond_wait(&CSCM_POOL.done, &CSCM_POOL.mu);
        return 0;
    }
    cond_wait_ms(&CSCM_POOL.done, &CSCM_POOL.mu, (int)CSCM_POLL_MS);
    if (!cscm_poll_due(j)) return 0;
    mutex_unlock(&CSCM_POOL.mu);
    int stop = j->hook(j->hook_arg);
    mutex_lock(&CSCM_POOL.mu);
    return stop;
}

static int cscm_parallel_for(
    int64_t n, int nthreads, cscm_item_fn fn, void *ctx, const cscm_scratch_spec *spec
) {
    if (n <= 0) return 0;
    struct cscm_job j;
    memset(&j, 0, sizeof(j));
    j.fn = fn;
    j.ctx = ctx;
    j.n = n;
    j.spec = spec;
    j.cap = nthreads < 1 ? 1 : nthreads > CSCM_MAXT ? CSCM_MAXT : nthreads;
    int budget = atomic_get32(&CSCM_POOL.budget);
    j.limit = budget > j.cap ? budget : j.cap;
    j.hook = cscm_tls_hook;
    j.hook_arg = cscm_tls_hook_arg;
    j.last_poll = now_ms();

    mutex_lock(&CSCM_POOL.mu);
#ifndef _WIN32
    if (!CSCM_POOL.forked) {
        pthread_atfork(cscm_atfork_prepare, cscm_atfork_parent, cscm_atfork_child);
        CSCM_POOL.forked = 1;
    }
#endif
    while (CSCM_POOL.total >= j.limit) {
        if (cscm_caller_wait(&j)) {
            mutex_unlock(&CSCM_POOL.mu);
            return CSCM_EINTR;
        }
    }
    j.active = 1;
    if (++CSCM_POOL.total > CSCM_POOL.peak) CSCM_POOL.peak = CSCM_POOL.total;
    CSCM_POOL.calls++;
    cscm_arena *a = CSCM_POOL.spare;
    if (a) CSCM_POOL.spare = a->next;
    int helpers = (int)((n < j.cap ? n : j.cap) - 1);
    if (helpers > 0) {
        j.link = CSCM_POOL.open;
        CSCM_POOL.open = &j;
        while (CSCM_POOL.workers < helpers) {
            cscm_arena *wa = (cscm_arena *)calloc(1, sizeof(cscm_arena));
            if (!wa || thread_start(cscm_worker_main, wa)) {
                free(wa);
                break;
            }
            CSCM_POOL.workers++;
        }
        if (helpers >= CSCM_POOL.idle) cond_broadcast(&CSCM_POOL.work);
        else for (int i = 0; i < helpers; i++) cond_signal(&CSCM_POOL.work);
    }
    mutex_unlock(&CSCM_POOL.mu);

    if (!a) a = (cscm_arena *)calloc(1, sizeof(cscm_arena));
    int err = a ? cscm_run_items(&j, a, 1) : CSCM_ENOMEM;
    if (err) atomic_claim32(&j.cancel, err);

    mutex_lock(&CSCM_POOL.mu);
    if (helpers > 0) {
        struct cscm_job **pp = &CSCM_POOL.open;
        while (*pp != &j) pp = &(*pp)->link;
        *pp = j.link;
    }
    j.active--;
    CSCM_POOL.total--;
    while (j.active > 0) {
        if (cscm_caller_wait(&j)) atomic_claim32(&j.cancel, CSCM_EINTR);
    }
    if (a) {
        if (a->cap > CSCM_ARENA_KEEP) {
            free(a->p);
            a->p = NULL;
            a->cap = 0;
        }
        a->next = CSCM_POOL.spare;
        CSCM_POOL.spare = a;
    }
    cond_broadcast(&CSCM_POOL.done);
    if (CSCM_POOL.open && CSCM_POOL.idle) cond_broadcast(&CSCM_POOL.work);
    mutex_unlock(&CSCM_POOL.mu);
    return atomic_get32(&j.cancel);
}

#endif /* CSCM_POOL_H */
