"""cscm: Compressed Sparse Count Matrix format and compute runtime (v1.0)."""

from __future__ import annotations

__version__ = "1.0.0"

from ._lib import CorruptFormatError, active_isa, cpu_features
from ._memory import CSCMMemoryError, decode_limit, get_decode_limit, set_decode_limit
from ._threads import get_num_threads, num_threads, set_num_threads, usable_cpus

__all__ = [
    "__version__",
    "CorruptFormatError",
    "CSCMMemoryError",
    "active_isa",
    "cpu_features",
    "decode_limit",
    "get_decode_limit",
    "set_decode_limit",
    "get_num_threads",
    "set_num_threads",
    "num_threads",
    "usable_cpus",
]
