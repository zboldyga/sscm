"""sscm: Succinct Sparse Count Matrix format and compute runtime (v1.0)."""

from __future__ import annotations

from importlib import import_module as _import_module
from typing import TYPE_CHECKING as _TYPE_CHECKING, Any as _Any

__version__ = "1.0.0"

from ._advisory import PerformanceAdvisory, PerformanceReport
from ._backed import BackedAnnData, BackedSSCMMatrix
from ._lib import (
    CorruptFormatError,
    NonCountInputError,
    SSCMError,
    SSCMMemoryError,
    UnsupportedVersionError,
    active_isa,
    cpu_features,
)
from ._matrix import SSCMMatrix, hstack, vstack
from ._memory import available_memory, decode_limit, get_decode_limit, set_decode_limit
from ._plan import CodecPreset
from ._store import Store
from ._threads import get_num_threads, num_threads, set_num_threads, usable_cpus
from ._transforms import CompositeOffset, GroupOffset, LowRankOffset
from ._types import TokenBatch
from ._unified_io import read, write

if _TYPE_CHECKING:
    from . import cuda, io, linalg

_LAZY_SUBMODULES = frozenset({"cuda", "io", "linalg"})


def __getattr__(name: str) -> _Any:
    if name in _LAZY_SUBMODULES:
        mod = _import_module(f".{name}", __name__)
        globals()[name] = mod
        return mod
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")


def __dir__() -> list[str]:
    return sorted(set(globals().keys()) | set(__all__))


__all__ = [
    "__version__",
    "SSCMMatrix",
    "BackedSSCMMatrix",
    "BackedAnnData",
    "Store",
    "TokenBatch",
    "CodecPreset",
    "read",
    "write",
    "vstack",
    "hstack",
    "io",
    "linalg",
    "cuda",
    "LowRankOffset",
    "GroupOffset",
    "CompositeOffset",
    "PerformanceAdvisory",
    "PerformanceReport",
    "SSCMError",
    "CorruptFormatError",
    "UnsupportedVersionError",
    "NonCountInputError",
    "SSCMMemoryError",
    "decode_limit",
    "get_decode_limit",
    "set_decode_limit",
    "available_memory",
    "num_threads",
    "get_num_threads",
    "set_num_threads",
    "usable_cpus",
    "active_isa",
    "cpu_features",
]
