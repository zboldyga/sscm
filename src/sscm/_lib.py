"""Runtime ISA dispatch, unified exception hierarchy, and C11 extension loader for `sscm`.

Loads portable `sscm._sscm` first (which runs safely on every CPU and includes ARM64 NEON on Apple Silicon /
aarch64), queries hardware CPUID / OS XGETBV / Linux `AT_HWCAP` state via `cpu_features()`, and promotes to
`sscm._sscm_avx512` (AVX-512 / AVX10.1-512), `sscm._sscm_avx2` (AVX2 + BMI2), or `sscm._sscm_sve` (ARM64 SVE/SVE2)
when supported and built.

Set `SSCM_CPU=portable|scalar|base|neon|sve|avx2|avx512` to force a specific backend in tests and benchmarks.
"""

from __future__ import annotations

import importlib
import os
import warnings
from types import ModuleType

from . import _sscm as _portable


class SSCMError(Exception):
    """Base exception class for all SSCM errors."""


class CorruptFormatError(SSCMError, ValueError):
    """Raised when an SSCM byte stream or container fails integrity or format checks."""


class UnsupportedVersionError(SSCMError, ValueError):
    """Raised when an SSCM stream uses an unsupported format version."""


class NonCountInputError(SSCMError, TypeError, ValueError):
    """Raised when attempting to encode non-count values (negative, fractional, NaN/Inf, or non-numeric dtype)."""


class SSCMMemoryError(SSCMError, MemoryError):
    """Decoding or loading an SSCM matrix would exceed available memory or the active decode limit."""


for _exc in (
    SSCMError,
    CorruptFormatError,
    UnsupportedVersionError,
    NonCountInputError,
    SSCMMemoryError,
):
    _exc.__module__ = "sscm"


def _select_backend() -> tuple[ModuleType, str]:
    feats = _portable.cpu_features()
    req = os.environ.get("SSCM_CPU", "").strip().lower()

    if req in ("portable", "scalar", "base"):
        return _portable, str(feats["compiled_isa"])

    if req == "neon":
        if not feats.get("neon"):
            raise RuntimeError("SSCM_CPU=neon requested, but host CPU does not support ARM64 NEON")
        return _portable, str(feats["compiled_isa"])

    if req == "sve":
        if not feats.get("sve"):
            raise RuntimeError("SSCM_CPU=sve requested, but host CPU/OS does not support ARM64 SVE")
        mod = importlib.import_module("._sscm_sve", __package__)
        return mod, "sve"

    if req == "avx512":
        if not feats.get("avx512"):
            raise RuntimeError("SSCM_CPU=avx512 requested, but host CPU/OS does not support AVX-512")
        mod = importlib.import_module("._sscm_avx512", __package__)
        return mod, "avx512"

    if req == "avx2":
        if not feats.get("avx2"):
            raise RuntimeError("SSCM_CPU=avx2 requested, but host CPU/OS does not support AVX2+BMI2")
        mod = importlib.import_module("._sscm_avx2", __package__)
        return mod, "avx2"

    if req:
        warnings.warn(
            f"Unknown SSCM_CPU={req!r} (expected 'portable', 'neon', 'sve', 'avx2', or 'avx512'); "
            "using automatic ISA detection",
            RuntimeWarning,
            stacklevel=2,
        )

    if feats.get("avx512"):
        try:
            mod = importlib.import_module("._sscm_avx512", __package__)
            return mod, "avx512"
        except ImportError:
            pass

    if feats.get("avx2"):
        try:
            mod = importlib.import_module("._sscm_avx2", __package__)
            return mod, "avx2"
        except ImportError:
            pass

    if feats.get("sve"):
        try:
            mod = importlib.import_module("._sscm_sve", __package__)
            return mod, "sve"
        except ImportError:
            pass

    return _portable, str(feats["compiled_isa"])


M, BUILD = _select_backend()
lib = M

if M.ABI_VERSION != _portable.ABI_VERSION:  # pragma: no cover
    raise RuntimeError(f"ABI mismatch between sscm C backends ({M.ABI_VERSION} != {_portable.ABI_VERSION})")

_portable.set_exception_types(CorruptFormatError, UnsupportedVersionError)
if M is not _portable:
    M.set_exception_types(CorruptFormatError, UnsupportedVersionError)

C_API = M._C_API
SscmBytes = M.SscmBytes
CoreStore = M.CoreStore
CoreView = M.CoreView
HEADER_BYTES: int = M.HEADER_BYTES
PAD_BYTES: int = M.PAD_BYTES


def active_isa() -> str:
    """Return the active C backend ISA identifier (`'avx512'`, `'avx2'`, `'sve'`, `'neon'`, or `'portable'`)."""
    return BUILD


def cpu_features() -> dict[str, object]:
    """Return runtime CPU feature detection dictionary plus active backend name."""
    info = dict(M.cpu_features())
    info["active_isa"] = BUILD
    return info
