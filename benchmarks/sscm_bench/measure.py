"""RSS memory telemetry, cold page-cache / physical disk-bytes accounting, timeouts, & hardware metadata."""

from __future__ import annotations

import gc
import importlib.metadata as md
import os
import platform
import shlex
import signal
import subprocess
import threading
import time
from collections.abc import Callable, Sequence
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

try:
    import resource
except ImportError:
    resource = None  # type: ignore[assignment]

import numpy as np
import scipy.sparse as sp


# ---------------------------------------------------------------------------
# Process + Child Worker RSS Polling (`2 ms` interval)
# ---------------------------------------------------------------------------


def _single_pid_rss_bytes(pid: int) -> int:
    try:
        import psutil

        return int(psutil.Process(pid).memory_info().rss)
    except Exception:
        pass
    if os.path.exists(f"/proc/{pid}/statm"):
        try:
            parts = Path(f"/proc/{pid}/statm").read_text(encoding="ascii").split()
            return int(parts[1]) * int(os.sysconf("SC_PAGE_SIZE"))
        except Exception:
            pass
    if pid == os.getpid():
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


def total_rss_bytes(extra_pids: Sequence[int] = ()) -> int:
    """Return combined resident set size (RSS) in bytes across Python and `extra_pids`."""
    seen = {os.getpid()}
    tot = _single_pid_rss_bytes(os.getpid())
    for pid in extra_pids:
        if pid and pid > 0 and pid not in seen:
            seen.add(pid)
            tot += _single_pid_rss_bytes(pid)
    return tot


def total_rss_mb(extra_pids: Sequence[int] = ()) -> float:
    return total_rss_bytes(extra_pids) / (1024.0 * 1024.0)


def estimate_output_bytes(obj: Any) -> int:
    """Estimate in-memory byte size of a benchmark call's returned output object."""
    if obj is None:
        return 0
    if isinstance(obj, np.ndarray):
        return int(obj.nbytes)
    if sp.issparse(obj):
        total = 0
        for attr in ("data", "indices", "indptr", "row", "col"):
            arr = getattr(obj, attr, None)
            if isinstance(arr, np.ndarray):
                total += int(arr.nbytes)
        return total
    if hasattr(obj, "nbytes") and not isinstance(obj, (bytes, bytearray, memoryview)):
        try:
            return int(obj.nbytes)
        except Exception:
            pass
    if isinstance(obj, (bytes, bytearray, memoryview)):
        return len(obj)
    if isinstance(obj, dict):
        return sum(estimate_output_bytes(v) for v in obj.values())
    if isinstance(obj, (list, tuple)):
        return sum(estimate_output_bytes(v) for v in obj)
    if hasattr(obj, "__dataclass_fields__"):
        return sum(estimate_output_bytes(getattr(obj, f)) for f in obj.__dataclass_fields__)
    return 0


class PeakRSSMonitor:
    """Polls combined RSS of Python + child PIDs every `2 ms` (`0.002 s`) to measure transient working RAM."""

    def __init__(self, extra_pids: Sequence[int] = (), interval_s: float = 0.002) -> None:
        self.extra_pids = tuple(int(p) for p in extra_pids if p and int(p) > 0)
        self.interval_s = float(interval_s)
        self.baseline_bytes: int = 0
        self.peak_bytes: int = 0
        self.post_bytes: int = 0
        self._stop = threading.Event()
        self._thread: threading.Thread | None = None

    def __enter__(self) -> PeakRSSMonitor:
        self.start()
        return self

    def __exit__(self, exc_type, exc, tb) -> None:
        self.stop()

    def start(self) -> None:
        self._stop.clear()
        cur = total_rss_bytes(self.extra_pids)
        self.baseline_bytes = cur
        self.peak_bytes = cur
        self._thread = threading.Thread(target=self._poll_loop, daemon=True)
        self._thread.start()

    def _poll_loop(self) -> None:
        while not self._stop.is_set():
            cur = total_rss_bytes(self.extra_pids)
            if cur > self.peak_bytes:
                self.peak_bytes = cur
            self._stop.wait(self.interval_s)

    def stop(self) -> None:
        self._stop.set()
        if self._thread is not None:
            self._thread.join(timeout=1.0)
        cur = total_rss_bytes(self.extra_pids)
        self.post_bytes = cur
        if cur > self.peak_bytes:
            self.peak_bytes = cur

    @property
    def baseline_mb(self) -> float:
        return self.baseline_bytes / (1024.0 * 1024.0)

    @property
    def peak_mb(self) -> float:
        return self.peak_bytes / (1024.0 * 1024.0)

    def peak_working_mb(self, output_bytes: int = 0) -> float:
        """Peak transient RSS growth above pre-call baseline net of returned output tensor bytes."""
        delta = self.peak_bytes - self.baseline_bytes - max(0, int(output_bytes))
        return max(0.0, delta / (1024.0 * 1024.0))

    def retained_working_mb(self, output_bytes: int = 0) -> float:
        """Post-call retained RSS growth above pre-call baseline net of returned output tensor bytes."""
        delta = self.post_bytes - self.baseline_bytes - max(0, int(output_bytes))
        return max(0.0, delta / (1024.0 * 1024.0))


def sscm_pool_arena_bytes() -> int | None:
    """Return exact C11 `SSCM_POOL` worker + spare arena byte capacity when `sscm` is loaded."""
    try:
        from sscm._lib import M

        fn = getattr(M, "pool_arena_bytes", None)
        return int(fn()) if fn is not None else None
    except Exception:
        return None


# ---------------------------------------------------------------------------
# Cold Page-Cache Dropping & Physical Disk-Bytes Accounting (Linux `/proc`)
# ---------------------------------------------------------------------------


def _linux_proc_io_read_bytes(pids: Sequence[int]) -> int | None:
    total = 0
    found = False
    for pid in {os.getpid(), *(int(p) for p in pids if p and int(p) > 0)}:
        p_io = Path(f"/proc/{pid}/io")
        if not p_io.exists():
            continue
        try:
            for line in p_io.read_text(encoding="ascii").splitlines():
                if line.startswith("read_bytes:"):
                    total += int(line.split(":", 1)[1].strip())
                    found = True
        except OSError:
            continue
    return total if found else None


def _linux_diskstats_sectors_for_path(target_path: Path) -> tuple[str, int] | None:
    """Resolve block device major:minor for `target_path` and read Sectors Read (col 6, 512 B/sector)."""
    ds_file = Path("/proc/diskstats")
    if not ds_file.exists():
        return None
    try:
        st = target_path.stat() if target_path.exists() else target_path.parent.stat()
        maj = os.major(st.st_dev)
        mino = os.minor(st.st_dev)
        for line in ds_file.read_text(encoding="ascii").splitlines():
            parts = line.split()
            if len(parts) >= 10 and int(parts[0]) == maj and int(parts[1]) == mino:
                dev_name = parts[2]
                sectors_read = int(parts[5])
                return dev_name, sectors_read * 512
    except Exception:
        pass
    return None


@dataclass
class ColdCacheController:
    """Manages OS page-cache drops and physical block-device read accounting for `--modes cold`."""

    helper_cmd: str | None = field(default_factory=lambda: os.environ.get("SSCM_BENCH_DROP_CACHE_CMD"))

    def can_drop_caches(self) -> tuple[bool, str]:
        if self.helper_cmd:
            return True, f"helper:{self.helper_cmd}"
        dc = Path("/proc/sys/vm/drop_caches")
        if dc.exists() and os.access(dc, os.W_OK):
            return True, "/proc/sys/vm/drop_caches"
        return False, "OS page-cache drop unavailable (requires Linux writable /proc/sys/vm/drop_caches or SSCM_BENCH_DROP_CACHE_CMD)"

    def drop_caches(self) -> bool:
        if hasattr(os, "sync"):
            os.sync()
        if self.helper_cmd:
            subprocess.run(shlex.split(self.helper_cmd), check=True, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
            return True
        dc = Path("/proc/sys/vm/drop_caches")
        if dc.exists() and os.access(dc, os.W_OK):
            dc.write_text("3\n", encoding="ascii")
            return True
        return False

    def snapshot_io(self, store_path: Path, extra_pids: Sequence[int] = ()) -> dict[str, int | str | None]:
        proc_r = _linux_proc_io_read_bytes(extra_pids)
        ds_r = _linux_diskstats_sectors_for_path(store_path)
        return {
            "proc_read_bytes": proc_r,
            "disk_dev": ds_r[0] if ds_r is not None else None,
            "diskstats_bytes": ds_r[1] if ds_r is not None else None,
        }

    @staticmethod
    def diff_io_bytes(before: dict[str, Any], after: dict[str, Any]) -> int | None:
        if before.get("proc_read_bytes") is not None and after.get("proc_read_bytes") is not None:
            return max(0, int(after["proc_read_bytes"]) - int(before["proc_read_bytes"]))
        if before.get("diskstats_bytes") is not None and after.get("diskstats_bytes") is not None:
            return max(0, int(after["diskstats_bytes"]) - int(before["diskstats_bytes"]))
        return None


# ---------------------------------------------------------------------------
# Per-Call Wall-Clock Timeout / Cap (`--call-timeout-s`)
# ---------------------------------------------------------------------------


class CallTimeoutError(TimeoutError):
    """Raised when a single benchmark call exceeds `--call-timeout-s`."""


class CallWatchdog:
    """Enforces wall-clock call timeout on main thread via `signal.setitimer` + optional kill callback."""

    def __init__(
        self,
        timeout_s: float | None,
        *,
        enabled: bool = True,
        on_timeout: Callable[[], None] | None = None,
    ) -> None:
        self.timeout_s = float(timeout_s) if (timeout_s and timeout_s > 0) else None
        self.enabled = bool(enabled and self.timeout_s is not None)
        self.on_timeout = on_timeout
        self._timer: threading.Timer | None = None
        self._prev_handler: Any = None
        self._used_itimer = False
        self._callback_fired = False
        self.triggered = False

    def _fire_callback(self) -> None:
        self.triggered = True
        if self._callback_fired:
            return
        self._callback_fired = True
        if self.on_timeout is not None:
            try:
                self.on_timeout()
            except Exception:
                pass

    def __enter__(self) -> CallWatchdog:
        if not self.enabled or self.timeout_s is None:
            return self
        if self.on_timeout is not None:
            self._timer = threading.Timer(self.timeout_s, self._fire_callback)
            self._timer.daemon = True
            self._timer.start()
        if threading.current_thread() is threading.main_thread() and hasattr(signal, "SIGALRM"):
            def _alarm_handler(signum, frame):
                del signum, frame
                self.triggered = True
                raise CallTimeoutError(f"Benchmark call exceeded {self.timeout_s:.1f}s cap")

            self._prev_handler = signal.signal(signal.SIGALRM, _alarm_handler)
            signal.setitimer(signal.ITIMER_REAL, self.timeout_s)
            self._used_itimer = True
        return self

    def __exit__(self, exc_type, exc, tb) -> None:
        if self._timer is not None:
            self._timer.cancel()
        if self._used_itimer:
            signal.setitimer(signal.ITIMER_REAL, 0.0)
            if self._prev_handler is not None:
                signal.signal(signal.SIGALRM, self._prev_handler)
        if self.triggered or exc_type is CallTimeoutError:
            self._fire_callback()


# ---------------------------------------------------------------------------
# Timed Execution Helper & Hardware Metadata Collector
# ---------------------------------------------------------------------------


def clean_gc(*, full: bool = True) -> None:
    gc.collect() if full else gc.collect(0)


def package_versions() -> dict[str, str | None]:
    pkgs = (
        "sscm",
        "anndata",
        "scanpy",
        "fast-array-utils",
        "scipy",
        "numpy",
        "h5py",
        "zarr",
        "illico",
        "dask",
        "numba",
        "threadpoolctl",
        "torch",
        "cupy",
    )
    out: dict[str, str | None] = {}
    for p in pkgs:
        try:
            out[p] = md.version(p)
        except md.PackageNotFoundError:
            if p == "sscm":
                try:
                    import sscm

                    out[p] = getattr(sscm, "__version__", None)
                except Exception:
                    out[p] = None
            elif p == "cupy":
                for alt in ("cupy-cuda12x", "cupy-cuda13x"):
                    try:
                        out[p] = md.version(alt)
                        break
                    except md.PackageNotFoundError:
                        out[p] = None
            else:
                out[p] = None
    return out


def collect_hardware_metadata() -> dict[str, Any]:
    """Collect reproducible host CPU, RAM, OS, ISA, GPU, and library provenance."""
    cpu_brand = platform.processor() or platform.machine()
    if platform.system() == "Darwin":
        try:
            cpu_brand = subprocess.check_output(
                ["sysctl", "-n", "machdep.cpu.brand_string"], text=True, stderr=subprocess.DEVNULL
            ).strip()
        except Exception:
            pass
    elif Path("/proc/cpuinfo").exists():
        try:
            for line in Path("/proc/cpuinfo").read_text(encoding="utf-8", errors="ignore").splitlines():
                if "model name" in line:
                    cpu_brand = line.split(":", 1)[1].strip()
                    break
        except Exception:
            pass

    phys_cores = None
    total_ram_gb = None
    try:
        import psutil

        phys_cores = psutil.cpu_count(logical=False)
        total_ram_gb = round(psutil.virtual_memory().total / (1024.0**3), 2)
    except Exception:
        pass

    isa = "unknown"
    try:
        import sscm

        isa = sscm.active_isa()
    except Exception:
        pass

    gpu_info: dict[str, Any] = {"available": False}
    try:
        import torch

        if torch.cuda.is_available():
            props = torch.cuda.get_device_properties(0)
            gpu_info = {
                "available": True,
                "name": props.name,
                "total_vram_gb": round(props.total_memory / (1024.0**3), 2),
                "capability": f"{props.major}.{props.minor}",
                "device_count": torch.cuda.device_count(),
            }
    except Exception:
        pass

    return {
        "timestamp_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "os": f"{platform.system()} {platform.release()}",
        "arch": platform.machine(),
        "cpu_model": cpu_brand,
        "logical_cpus": os.cpu_count() or 1,
        "physical_cores": phys_cores,
        "total_ram_gb": total_ram_gb,
        "python_version": platform.python_version(),
        "sscm_active_isa": isa,
        "gpu": gpu_info,
        "packages": package_versions(),
    }
