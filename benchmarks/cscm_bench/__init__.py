"""cscm_bench: Publication-grade, modular, reproducible benchmark suite for CSCM vs CSR, CSC, and BPCells."""

from __future__ import annotations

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
