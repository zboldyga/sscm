"""sscm_bench: Publication-grade, modular, reproducible benchmark suite for SSCM vs CSR, CSC, and BPCells."""

from __future__ import annotations

import ctypes as _ctypes
import importlib.util as _ilu
import os as _os
import sys as _sys
from pathlib import Path as _Path


def _select_safe_numba_layer() -> str:
    """Prefer Intel TBB when `libtbb` + `tbbpool` load cleanly; otherwise use `workqueue` (never `omp` alongside PyTorch)."""
    if _ilu.find_spec("tbb") is not None and _ilu.find_spec("numba.np.ufunc.tbbpool") is not None:
        candidates = [
            str(_Path(_sys.prefix) / "lib" / "libtbb.so.12"),
            str(_Path(_sys.prefix) / "lib" / "libtbb.dylib"),
            "libtbb.so.12",
        ]
        for cand in candidates:
            try:
                _ctypes.CDLL(cand, mode=getattr(_ctypes, "RTLD_GLOBAL", 0))
                return "tbb"
            except OSError:
                continue
    return "workqueue"


# Avoid GNU OpenMP (`libgomp`) collision between Numba `omppool` and PyTorch's bundled `libgomp` on Linux/macOS.
if _os.environ.get("NUMBA_THREADING_LAYER") in (None, "", "default", "omp"):
    _os.environ["NUMBA_THREADING_LAYER"] = _select_safe_numba_layer()

__version__ = "1.0.0"

from .registry import (
    FAMILIES,
    OPERATIONS,
    TIERS,
    OperationSpec,
    filter_operations,
    get_operation,
)

__all__ = [
    "__version__",
    "FAMILIES",
    "OPERATIONS",
    "TIERS",
    "OperationSpec",
    "filter_operations",
    "get_operation",
]
