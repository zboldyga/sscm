"""Concurrency, multi-thread contention, `os.fork()` safety, and RSS soak tests for `sscm`."""

from __future__ import annotations

import concurrent.futures
import multiprocessing as mp
import os
import platform

try:
    import resource
except ImportError:
    resource = None  # type: ignore[assignment]

import numpy as np
import scipy.sparse as sp

import sscm


def _current_rss_bytes() -> int:
    try:
        import psutil

        return int(psutil.Process(os.getpid()).memory_info().rss)
    except ImportError:
        pass
    try:
        with open("/proc/self/status", "r") as f:
            for line in f:
                if line.startswith("VmRSS:"):
                    return int(line.split()[1]) * 1024
    except OSError:
        pass
    if resource is not None:
        ru = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
        return int(ru) if platform.system() == "Darwin" else int(ru) * 1024
    if os.name == "nt":
        try:
            import ctypes
            from ctypes import wintypes

            class _PROCESS_MEMORY_COUNTERS(ctypes.Structure):
                _fields_ = [
                    ("cb", wintypes.DWORD),
                    ("PageFaultCount", wintypes.DWORD),
                    ("PeakWorkingSetSize", ctypes.c_size_t),
                    ("WorkingSetSize", ctypes.c_size_t),
                    ("QuotaPeakPagedPoolUsage", ctypes.c_size_t),
                    ("QuotaPagedPoolUsage", ctypes.c_size_t),
                    ("QuotaPeakNonPagedPoolUsage", ctypes.c_size_t),
                    ("QuotaNonPagedPoolUsage", ctypes.c_size_t),
                    ("PagefileUsage", ctypes.c_size_t),
                    ("PeakPagefileUsage", ctypes.c_size_t),
                ]

            pmc = _PROCESS_MEMORY_COUNTERS()
            pmc.cb = ctypes.sizeof(_PROCESS_MEMORY_COUNTERS)
            hproc = ctypes.windll.kernel32.GetCurrentProcess()
            if ctypes.windll.kernel32.K32GetProcessMemoryInfo(hproc, ctypes.byref(pmc), pmc.cb):
                return int(pmc.WorkingSetSize)
        except Exception:
            pass
    return 0


def _fork_worker_check(mat_csr_tuple: tuple[np.ndarray, np.ndarray, np.ndarray, tuple[int, int]]) -> tuple[float, float, int]:
    """Executed inside a forked child process after parent's C worker pool was active."""
    data, indices, indptr, shape = mat_csr_tuple
    csr = sp.csr_matrix((data, indices, indptr), shape=shape)
    with sscm.num_threads(4):
        X = np.log1p(sscm.SSCMMatrix(csr, dtype=np.float64) * 1.25)
        m, v = X.mean_var(axis=0, correction=1)
        gid = (np.arange(shape[0], dtype=np.int32) % 3)
        z = X.wilcoxon(gid, 3, ref_group=-1, tie_correct=True)
        return float(m.sum()), float(v.sum() + z.sum()), int(X.nnz)


def test_multithread_shared_store_contention() -> None:
    rng = np.random.default_rng(2026)
    N, G = 320, 96
    counts = rng.poisson(1.4, size=(N, G)).astype(np.int32)
    X_raw = sscm.SSCMMatrix(counts, dtype=np.float64)
    X_log = np.log1p(X_raw * rng.uniform(0.5, 1.8, size=(N, 1)))

    ref_dense = X_log.toarray()
    ref_m, ref_v = X_log.mean_var(axis=0, correction=1)
    rhs = rng.standard_normal((G, 5))
    ref_mm = ref_dense @ rhs
    gid = (np.arange(N, dtype=np.int32) % 4)
    ref_z = X_log.wilcoxon(gid, 4, ref_group=-1, tie_correct=True)

    def _hammer(tid: int) -> None:
        local_rng = np.random.default_rng(1000 + tid)
        for step in range(8):
            op = (tid + step) % 6
            if op == 0:
                rows = local_rng.integers(0, N, size=40)
                np.testing.assert_allclose(X_log[rows].toarray(), ref_dense[rows], rtol=1e-12, atol=1e-12)
            elif op == 1:
                m, v = X_log.mean_var(axis=0, correction=1)
                np.testing.assert_allclose(m, ref_m, rtol=1e-12, atol=1e-12)
                np.testing.assert_allclose(v, ref_v, rtol=1e-12, atol=1e-12)
            elif op == 2:
                np.testing.assert_allclose(X_log @ rhs, ref_mm, rtol=1e-11, atol=1e-11)
            elif op == 3:
                z = X_log.wilcoxon(gid, 4, ref_group=-1, tie_correct=True)
                np.testing.assert_allclose(z, ref_z, rtol=1e-12, atol=1e-12)
            elif op == 4:
                rows = local_rng.integers(0, N, size=32, dtype=np.int64)
                buf = np.empty(65536, dtype=np.uint8)
                rbo = np.empty(33, dtype=np.uint64)
                cnnz = np.empty(32, dtype=np.uint32)
                nb = sscm._lib.M.pack_batch_records(X_raw.store.core, rows, buf, rbo, cnnz, 2)
                assert nb > 0
                np.testing.assert_array_equal(cnnz, X_raw.store.cell_nnz[rows])
            else:
                sub = X_log[10:90, 5:45].copy()
                np.testing.assert_allclose(sub.toarray(), ref_dense[10:90, 5:45], rtol=1e-12, atol=1e-12)

    with concurrent.futures.ThreadPoolExecutor(max_workers=12) as pool:
        futs = [pool.submit(_hammer, t) for t in range(12)]
        for f in futs:
            f.result(timeout=30)


def test_fork_safety_after_active_thread_pool() -> None:
    if not hasattr(os, "fork"):
        return

    rng = np.random.default_rng(77)
    csr = sp.csr_matrix(rng.poisson(1.2, size=(180, 64)).astype(np.int32))
    # Activate C worker pool in parent process BEFORE forking!
    with sscm.num_threads(6):
        parent_res = _fork_worker_check((csr.data, csr.indices, csr.indptr, csr.shape))

    ctx = mp.get_context("fork")
    payload = (csr.data, csr.indices, csr.indptr, csr.shape)
    with ctx.Pool(processes=3) as proc_pool:
        child_results = proc_pool.map(_fork_worker_check, [payload, payload, payload])

    for cr in child_results:
        np.testing.assert_allclose(cr[0], parent_res[0], rtol=1e-12, atol=1e-12)
        np.testing.assert_allclose(cr[1], parent_res[1], rtol=1e-12, atol=1e-12)
        assert cr[2] == parent_res[2]


def test_memory_soak_no_unbounded_rss_growth() -> None:
    rng = np.random.default_rng(55)
    counts = rng.poisson(1.5, size=(120, 60)).astype(np.int32)
    csr = sp.csr_matrix(counts)

    # Warm up pool & allocator
    for _ in range(15):
        m = np.log1p(sscm.SSCMMatrix(csr, dtype=np.float32) * 1.5)
        _ = m[10:80, 5:40].copy().mean_var(axis=0)

    rss_before = _current_rss_bytes()
    for i in range(250):
        m = np.log1p(sscm.SSCMMatrix(csr, dtype=np.float32) * float(1.0 + (i % 5) * 0.1))
        sub = m[5:95, 3:50].copy()
        _ = sub.mean_var(axis=0)
        _ = sub.tocsr()
    rss_after = _current_rss_bytes()

    # Growth across 250 full encode+transcode+reduce+CSR cycles must stay tiny (< 32 MiB)
    assert (rss_after - rss_before) < (32 << 20), f"Unexpected RSS growth: {(rss_after - rss_before) / 1e6:.2f} MB"
