"""Proactive memory checks before materialization, raising `SSCMMemoryError` instead of OS OOM kills.

Conversions to CSR, CSC, or dense arrays estimate their output byte footprint first. By default
(`"auto"`), estimates >= 64 MiB are compared against currently available RAM + swap (respecting
Linux cgroups v1/v2, macOS APFS dynamic swap headroom, and Windows commit + JobObject limits).
`set_decode_limit` or `with decode_limit(...)` configures a strict byte cap or disables checks (`None`).
Streaming operations (`chunk_bytes`) size transient buffers strictly from physical RAM without swap.
"""

from __future__ import annotations

import os
import re
import sys
from contextlib import contextmanager
from contextvars import ContextVar
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from collections.abc import Callable, Iterator
    from typing import Literal

__all__ = [
    "SSCMMemoryError",
    "available_memory",
    "chunk_bytes",
    "decode_limit",
    "get_decode_limit",
    "pool_arena_bytes",
    "set_decode_limit",
]

_MIN_AUTO_CHECK = 64 << 20


class SSCMMemoryError(MemoryError):
    """Decoding or loading an SSCM matrix would exceed available memory or the active decode limit."""


def _parse(limit) -> int | Literal["auto"] | None:
    if limit is None or limit is False:
        return None
    if isinstance(limit, str):
        s = limit.strip().lower()
        if s == "auto":
            return "auto"
        if s in ("none", "off", "false", "0", ""):
            return None
        m = re.fullmatch(r"(\d+(?:\.\d+)?)\s*([kmgt]?)i?b?", s)
        if m is None:
            msg = f"decode limit must be 'auto', None, or a byte size such as 8_000_000_000 or '8GB', got {limit!r}"
            raise ValueError(msg)
        return int(float(m[1]) * (1024 ** "_kmgt".index(m[2] or "_")))
    limit = int(limit)
    if limit <= 0:
        msg = "decode limit must be positive (use None to disable the check)"
        raise ValueError(msg)
    return limit


_limit: int | Literal["auto"] | None = _parse(os.environ.get("SSCM_DECODE_LIMIT", "auto"))
_UNSET = object()
_scope: ContextVar = ContextVar("sscm_decode_limit", default=_UNSET)


def set_decode_limit(limit: int | str | None) -> None:
    """Set the process-wide maximum decode size (`"auto"`, byte integer, size string like `"8GB"`, or `None`)."""
    global _limit
    _limit = _parse(limit)


def get_decode_limit() -> int | Literal["auto"] | None:
    """Return the active decode limit in the current thread/task."""
    scoped = _scope.get()
    return _limit if scoped is _UNSET else scoped


@contextmanager
def decode_limit(limit: int | str | None) -> Iterator[None]:
    """Temporarily set the decode limit within the current thread or async task."""
    token = _scope.set(_parse(limit))
    try:
        yield
    finally:
        _scope.reset(token)


def available_memory() -> int | None:
    """Bytes of physical memory available now without swapping (`None` if unknown)."""
    if sys.platform == "win32" and (win := _windows_memory()) is not None:
        return min(win)
    try:
        import psutil
    except ImportError:
        psutil = None
    if psutil is not None:
        avail = int(psutil.virtual_memory().available)
    elif sys.platform.startswith("linux"):
        avail = _meminfo("MemAvailable")
        avail = _physical_memory() if avail is None else avail
    else:
        avail = _physical_memory()
    cg = _cgroup_room("memory.max", "memory.current", "memory/memory.limit_in_bytes", "memory/memory.usage_in_bytes")
    if cg is not None:
        avail = cg if avail is None else min(avail, cg)
    return avail


def swap_room() -> int:
    """Bytes of additional swap/commit headroom available to this process."""
    if sys.platform == "win32" and (win := _windows_memory()) is not None:
        phys, commit = win
        return max(commit - phys, 0)
    try:
        import psutil
    except ImportError:
        psutil = None
    room = 0
    if psutil is not None:
        try:
            room = int(psutil.swap_memory().free)
        except (OSError, RuntimeError):
            room = 0
    elif sys.platform.startswith("linux"):
        room = _meminfo("SwapFree") or 0
    if sys.platform == "darwin":
        for d in ("/System/Volumes/VM", "/"):
            try:
                st = os.statvfs(d)
            except OSError:
                continue
            room += st.f_bavail * st.f_frsize // 2
            break
    cg = _cgroup_room("memory.swap.max", "memory.swap.current")
    return room if cg is None else min(room, cg)


if sys.platform == "win32":
    import ctypes
    from ctypes import wintypes

    def _u64s(*names: str) -> list:
        return [(name, ctypes.c_uint64) for name in names]

    def _sizes(*names: str) -> list:
        return [(name, ctypes.c_size_t) for name in names]

    class _MemoryStatusEx(ctypes.Structure):
        _fields_ = [
            ("dwLength", wintypes.DWORD),
            ("dwMemoryLoad", wintypes.DWORD),
            *_u64s("ullTotalPhys", "ullAvailPhys", "ullTotalPageFile", "ullAvailPageFile"),
            *_u64s("ullTotalVirtual", "ullAvailVirtual", "ullAvailExtendedVirtual"),
        ]

    class _JobLimits(ctypes.Structure):
        _fields_ = [
            ("PerProcessUserTimeLimit", ctypes.c_int64),
            ("PerJobUserTimeLimit", ctypes.c_int64),
            ("LimitFlags", wintypes.DWORD),
            *_sizes("MinimumWorkingSetSize", "MaximumWorkingSetSize"),
            ("ActiveProcessLimit", wintypes.DWORD),
            *_sizes("Affinity"),
            ("PriorityClass", wintypes.DWORD),
            ("SchedulingClass", wintypes.DWORD),
            ("IoInfo", ctypes.c_uint64 * 6),
            *_sizes("ProcessMemoryLimit", "JobMemoryLimit", "PeakProcessMemoryUsed", "PeakJobMemoryUsed"),
        ]

    class _JobUsage(ctypes.Structure):
        _fields_ = [
            ("LimitFlags", wintypes.DWORD),
            ("ViolationLimitFlags", wintypes.DWORD),
            *_u64s("IoReadBytes", "IoReadBytesLimit", "IoWriteBytes", "IoWriteBytesLimit"),
            *_u64s("PerJobUserTime", "PerJobUserTimeLimit", "JobMemory", "JobMemoryLimit"),
            ("RateControlTolerance", ctypes.c_int),
            ("RateControlToleranceLimit", ctypes.c_int),
        ]

    class _ProcessMemory(ctypes.Structure):
        _fields_ = [
            ("cb", wintypes.DWORD),
            ("PageFaultCount", wintypes.DWORD),
            *_sizes("PeakWorkingSetSize", "WorkingSetSize", "QuotaPeakPagedPoolUsage", "QuotaPagedPoolUsage"),
            *_sizes("QuotaPeakNonPagedPoolUsage", "QuotaNonPagedPoolUsage", "PagefileUsage", "PeakPagefileUsage"),
        ]

    _k32 = ctypes.WinDLL("kernel32")
    _k32.GlobalMemoryStatusEx.argtypes = [ctypes.c_void_p]
    _k32.QueryInformationJobObject.argtypes = [
        wintypes.HANDLE,
        ctypes.c_int,
        ctypes.c_void_p,
        wintypes.DWORD,
        ctypes.c_void_p,
    ]
    _k32.GetCurrentProcess.restype = wintypes.HANDLE
    _k32.K32GetProcessMemoryInfo.argtypes = [wintypes.HANDLE, ctypes.c_void_p, wintypes.DWORD]
    _JOB_LIMITS, _JOB_USAGE = 9, 13
    _PROCESS_MEMORY, _JOB_MEMORY = 0x100, 0x200


def _windows_memory() -> tuple[int, int] | None:
    st = _MemoryStatusEx(dwLength=ctypes.sizeof(_MemoryStatusEx))
    if not _k32.GlobalMemoryStatusEx(ctypes.byref(st)):
        return None
    commit = int(st.ullAvailPageFile)
    job = _job_room()
    return int(st.ullAvailPhys), commit if job is None else min(commit, job)


def _job_room() -> int | None:
    lim = _JobLimits()
    if not _k32.QueryInformationJobObject(None, _JOB_LIMITS, ctypes.byref(lim), ctypes.sizeof(lim), None):
        return None
    if not lim.LimitFlags & (_PROCESS_MEMORY | _JOB_MEMORY):
        return None
    pmc = _ProcessMemory(cb=ctypes.sizeof(_ProcessMemory))
    own = pmc.PagefileUsage if _k32.K32GetProcessMemoryInfo(_k32.GetCurrentProcess(), ctypes.byref(pmc), pmc.cb) else 0
    room = []
    if lim.LimitFlags & _PROCESS_MEMORY:
        room.append(lim.ProcessMemoryLimit - own)
    if lim.LimitFlags & _JOB_MEMORY:
        use = _JobUsage()
        ok = _k32.QueryInformationJobObject(None, _JOB_USAGE, ctypes.byref(use), ctypes.sizeof(use), None)
        room.append(lim.JobMemoryLimit - max(use.JobMemory if ok else 0, own))
    return max(min(room), 0)


def _meminfo(key: str) -> int | None:
    try:
        with open("/proc/meminfo") as f:
            for line in f:
                if line.startswith(key + ":"):
                    return int(line.split()[1]) * 1024
    except OSError:
        pass
    return None


def _physical_memory() -> int | None:
    try:
        return os.sysconf("SC_PAGE_SIZE") * os.sysconf("SC_PHYS_PAGES")
    except (AttributeError, ValueError, OSError):
        return None


def _cgroup_room(*files: str) -> int | None:
    for limit_file, usage_file in zip(files[::2], files[1::2], strict=True):
        try:
            with open(f"/sys/fs/cgroup/{limit_file}") as f:
                limit = f.read().strip()
            with open(f"/sys/fs/cgroup/{usage_file}") as f:
                usage = int(f.read().strip())
        except (OSError, ValueError):
            continue
        if limit == "max" or int(limit) >= 1 << 60:
            return None
        return max(int(limit) - usage, 0)
    return None


def _cap(limit) -> tuple[int | None, str]:
    if limit is None:
        return None, ""
    if limit == "auto":
        avail = available_memory()
        if avail is None:
            return None, ""
        return avail + swap_room(), "of memory and swap is available"
    return limit, "is the decode limit (sscm.set_decode_limit)"


def chunk_bytes(default: int) -> int:
    """Byte budget for a transient streaming chunk (bounded by physical RAM / active decode limit)."""
    limit = get_decode_limit()
    if limit is None:
        return default
    cap = available_memory() if limit == "auto" else limit
    if cap is None:
        return default
    return max(min(default, cap // 8), 1 << 12)


def _fmt(n: float) -> str:
    for unit in ("bytes", "KB", "MB", "GB", "TB"):
        if n < 1000 or unit == "TB":
            return f"{n:,.0f} {unit}" if unit == "bytes" else f"{n:,.1f} {unit}"
        n /= 1000
    return ""  # pragma: no cover


def _caller() -> str:
    f = sys._getframe(1)
    while f is not None and f.f_globals.get("__name__", "").startswith("sscm"):
        f = f.f_back
    if f is None:
        return ""
    mod = f.f_globals.get("__name__", "?")
    return f" Requested by {mod}.{f.f_code.co_name} ({f.f_code.co_filename}:{f.f_lineno})."


DECODE_ADVICE = (
    "Operate directly on the compressed Matrix, decode a smaller slice (X[rows].tocsr(), X[:, cols].toarray()), "
    "or stream row chunks."
)
READ_ADVICE = "Read a row subset via sscm.read_rows or concatenate fewer shards in memory at once."
STACK_ADVICE = "Stack fewer matrices at a time."
_OFF = "To proceed anyway, disable this guard with sscm.set_decode_limit(None) or SSCM_DECODE_LIMIT=none."


def max_decode_bytes_for_bound(upper_bound_bytes: int) -> int:
    """Return exact decode cap in bytes (`>= 0`) for C pre-allocation checks, or `-1` when unlimited."""
    limit = get_decode_limit()
    if limit is None or (limit == "auto" and upper_bound_bytes < _MIN_AUTO_CHECK):
        return -1
    cap, _ = _cap(limit)
    return -1 if cap is None else int(cap)


def check(nbytes: int, what: Callable[[], str], advice: str = DECODE_ADVICE) -> None:
    """Raise `SSCMMemoryError` if allocating `nbytes` would exceed the active decode limit."""
    limit = get_decode_limit()
    if limit is None or (limit == "auto" and nbytes < _MIN_AUTO_CHECK):
        return
    cap, source = _cap(limit)
    if cap is None or nbytes <= cap:
        return
    msg = f"{what()} needs about {_fmt(nbytes)}, whereas {_fmt(cap)} {source}.{_caller()} {advice} {_OFF}"
    raise SSCMMemoryError(msg)


def pool_arena_bytes() -> int:
    """Return total byte capacity currently held by C11 worker and spare arenas."""
    from ._lib import M

    fn = getattr(M, "pool_arena_bytes", None)
    return int(fn()) if fn is not None else 0
