"""cscm_bench: Publication-grade, modular, reproducible benchmark suite for CSCM vs CSR, CSC, and BPCells."""

from __future__ import annotations

import importlib.util as _ilu
import os as _os

# Avoid GNU OpenMP (`libgomp`) collision between Numba `omppool` and PyTorch's bundled `libgomp` on Linux/macOS.
_os.environ.setdefault("NUMBA_THREADING_LAYER", "tbb" if _ilu.find_spec("tbb") is not None else "workqueue")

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
