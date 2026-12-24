# Runtime, Memory, Threads & Diagnostics

Thread-pool concurrency controls, proactive OOM decode guardrails, runtime CPU ISA introspection, C header discovery (`get_include()`), structured performance advisories (`X.check_performance()`), and SSCM's exception hierarchy.

---

## Package Version & C Header Discovery

::: sscm.__version__

---

::: sscm.get_include

---

## CPU ISA Dispatch & Hardware Feature Detection

Set `SSCM_CPU=portable|neon|sve|avx2|avx512` before importing `sscm` to force a specific compiled C11 backend in tests or benchmarks.

::: sscm.active_isa

---

::: sscm.cpu_features

---

## Thread Pool Concurrency & `threadpoolctl`

Thread count resolution order (highest to lowest priority):

1. Scoped `with sscm.num_threads(n):` (`ContextVar` local to the active thread or async task), else process-wide `sscm.set_num_threads(n)`.
2. Active `threadpoolctl.threadpool_limits(n, user_api="sscm")` cap.
3. `SSCM_NUM_THREADS` environment variable.
4. `sscm.usable_cpus()` (process CPU affinity intersected with Linux cgroup v1/v2 CPU quotas).

::: sscm.num_threads

---

::: sscm.get_num_threads

---

::: sscm.set_num_threads

---

::: sscm.usable_cpus

---

## Proactive Memory Guardrails (`decode_limit`)

Materializations (`tocsr()`, `tocsc()`, `toarray()`) check estimated output byte size against the active decode limit (configured via `SSCM_DECODE_LIMIT`, `set_decode_limit`, or `with decode_limit(...)`) and raise [`SSCMMemoryError`](#sscm.SSCMMemoryError) before triggering OS OOM termination.

::: sscm.decode_limit

---

::: sscm.get_decode_limit

---

::: sscm.set_decode_limit

---

::: sscm.available_memory

---

## Structured Performance Advisories

Returned by [`SSCMMatrix.check_performance()`](./matrix.md), separating value-preserving compaction/offset optimizations (`category="SAME OUTPUT"`, `changes_values=False`) from order-sensitive IEEE-754 explanations (`category="INFO — ORDER MATTERS"`, `changes_values=True`).

::: sscm.PerformanceReport

---

::: sscm.PerformanceAdvisory

---

## Exception Hierarchy

All SSCM-specific exceptions inherit from [`SSCMError`](#sscm.SSCMError) as well as the standard Python exception matching their failure domain (`ValueError`, `TypeError`, or `MemoryError`).

::: sscm.SSCMError

---

::: sscm.CorruptFormatError

---

::: sscm.UnsupportedVersionError

---

::: sscm.NonCountInputError

---

::: sscm.SSCMMemoryError
