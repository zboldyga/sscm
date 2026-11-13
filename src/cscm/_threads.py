"""Thread budget resolution and `threadpoolctl` integration for `cscm` kernels.

Resolution priority (highest to lowest):
1. Scoped `with cscm.num_threads(n):` (`ContextVar` local to the current thread/task), else
   process-wide `cscm.set_num_threads(n)`.
2. Active `threadpoolctl.threadpool_limits(n)` cap.
3. `CSCM_NUM_THREADS` environment variable.
4. Process CPU affinity intersected with Linux cgroup v1/v2 CPU quotas.
"""

from __future__ import annotations

import contextlib
import math
import operator
import os
import warnings
from contextvars import ContextVar

from . import _lib

_explicit: int | None = None
_tpc: int | None = None
_scope: ContextVar[int | None] = ContextVar("cscm_num_threads", default=None)
_cgroup: list[int | None] = []
_budget = 0
_bad_env: set[str] = set()


def _positive(n) -> int:
    n = operator.index(n)
    if n < 1:
        msg = f"the number of threads must be at least 1, got {n}"
        raise ValueError(msg)
    return n


def _read_quota(path: str, period_path: str | None = None) -> int | None:
    try:
        with open(path) as f:
            parts = f.read().split()
        if period_path:
            with open(period_path) as f:
                parts = [parts[0], f.read().split()[0]]
        quota, period = parts[0], parts[1]
        if quota in ("max", "-1") or int(quota) <= 0 or int(period) <= 0:
            return None
        return max(1, math.ceil(int(quota) / int(period)))
    except (OSError, ValueError, IndexError):
        return None


def cgroup_cpus(proc: str = "/proc/self/cgroup", root: str = "/sys/fs/cgroup") -> int | None:
    """Return the effective cgroup v1/v2 CPU quota in whole CPUs, or `None` if unconstrained."""
    try:
        with open(proc) as f:
            lines = f.read().splitlines()
    except OSError:
        return None
    found = []
    for line in lines:
        parts = line.split(":", 2)
        if len(parts) != 3:
            continue
        controllers, path = parts[1], parts[2].strip("/")
        if controllers == "":
            d = os.path.normpath(os.path.join(root, path))
            while d.startswith(os.path.normpath(root)):
                found.append(_read_quota(os.path.join(d, "cpu.max")))
                if d == os.path.normpath(root):
                    break
                d = os.path.dirname(d)
        elif "cpu" in controllers.split(","):
            for sub in dict.fromkeys((controllers, "cpu,cpuacct", "cpu")):
                for d in (os.path.join(root, sub, path), os.path.join(root, sub)):
                    q = os.path.join(d, "cpu.cfs_quota_us")
                    found.append(_read_quota(q, os.path.join(d, "cpu.cfs_period_us")))
    found = [q for q in found if q]
    return min(found) if found else None


def usable_cpus() -> int:
    """CPUs usable by this process (affinity mask intersected with container cgroup quota)."""
    if hasattr(os, "process_cpu_count"):
        n = os.process_cpu_count()
    elif hasattr(os, "sched_getaffinity"):
        n = len(os.sched_getaffinity(0))
    else:  # pragma: no cover
        n = os.cpu_count()
    if not _cgroup:
        _cgroup.append(cgroup_cpus())
    q = _cgroup[0]
    return max(1, min(n or 1, q) if q else n or 1)


def _env() -> int | None:
    v = os.environ.get("CSCM_NUM_THREADS")
    if not v:
        return None
    with contextlib.suppress(ValueError):
        if int(v) >= 1:
            return int(v)
    if v not in _bad_env:
        _bad_env.add(v)
        warnings.warn(f"ignoring CSCM_NUM_THREADS={v!r}: not a positive integer", RuntimeWarning, stacklevel=4)
    return None


def _process_limit(with_tpc: bool = True) -> int:
    if _explicit is not None:
        return _explicit
    if _tpc is not None and with_tpc:
        return _tpc
    e = _env()
    if e is not None:
        return e
    return usable_cpus()


def get_num_threads() -> int:
    """Return the thread count used for a kernel call made now from the current thread."""
    global _budget
    p = _process_limit()
    if p != _budget:
        _lib.M.set_thread_budget(p)
        _budget = p
    s = _scope.get()
    return p if s is None else s


def set_num_threads(n: int | None) -> None:
    """Set the process-wide thread count (`None` restores automatic detection)."""
    global _explicit
    _explicit = None if n is None else _positive(n)


@contextlib.contextmanager
def num_threads(n: int):
    """Set the thread count for kernel calls within this `with` block (local to current thread/task)."""
    token = _scope.set(_positive(n))
    try:
        yield
    finally:
        _scope.reset(token)


def _set_tpc(n) -> None:
    global _tpc
    n = None if n is None else max(1, int(n))
    _tpc = None if n is None or n == _process_limit(with_tpc=False) else n


def _register_threadpoolctl() -> None:
    try:
        import threadpoolctl
    except ImportError:
        return
    if not hasattr(threadpoolctl, "register") or not hasattr(threadpoolctl, "LibController"):  # pragma: no cover
        return

    class CSCMController(threadpoolctl.LibController):
        user_api = "cscm"
        internal_api = "cscm"
        filename_prefixes = (os.path.basename(_lib.M.__file__).lower(),)

        def get_num_threads(self):
            return _process_limit()

        def set_num_threads(self, num_threads):
            _set_tpc(num_threads)

        def get_version(self):
            from . import __version__

            return __version__

        def set_additional_attributes(self):
            self.build = _lib.BUILD

    threadpoolctl.register(CSCMController)


def _after_fork_in_child() -> None:
    _cgroup.clear()


_register_threadpoolctl()
if hasattr(os, "register_at_fork"):
    os.register_at_fork(after_in_child=_after_fork_in_child)
