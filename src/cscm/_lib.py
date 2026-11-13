"""Runtime ISA dispatch and C11 extension loader for `cscm`.

Loads portable `cscm._cscm` first (which runs safely on every CPU and includes ARM64 NEON on Apple Silicon /
aarch64), queries hardware CPUID + OS XGETBV state via `cpu_features()`, and promotes to `cscm._cscm_v4`
(AVX-512) or `cscm._cscm_v3` (AVX2 + BMI2) when supported and built.

Set `CSCM_CPU=portable|v3|v4` to force a specific backend in tests and benchmarks.
"""

from __future__ import annotations

import importlib
import os
import warnings
from types import ModuleType

from . import _cscm as _portable


def _select_backend() -> tuple[ModuleType, str]:
    feats = _portable.cpu_features()
    req = os.environ.get("CSCM_CPU", "").strip().lower()

    if req in ("portable", "scalar", "neon", "base"):
        return _portable, str(feats["compiled_isa"])

    if req == "v4":
        if not feats["v4"]:
            raise RuntimeError("CSCM_CPU=v4 requested, but host CPU/OS does not support AVX-512 (x86-64-v4)")
        mod = importlib.import_module("._cscm_v4", __package__)
        return mod, "v4"

    if req == "v3":
        if not feats["v3"]:
            raise RuntimeError("CSCM_CPU=v3 requested, but host CPU/OS does not support AVX2+BMI2 (x86-64-v3)")
        mod = importlib.import_module("._cscm_v3", __package__)
        return mod, "v3"

    if req:
        warnings.warn(
            f"Unknown CSCM_CPU={req!r} (expected 'portable', 'v3', or 'v4'); using automatic ISA detection",
            RuntimeWarning,
            stacklevel=2,
        )

    if feats["v4"]:
        try:
            mod = importlib.import_module("._cscm_v4", __package__)
            return mod, "v4"
        except ImportError:
            pass

    if feats["v3"]:
        try:
            mod = importlib.import_module("._cscm_v3", __package__)
            return mod, "v3"
        except ImportError:
            pass

    return _portable, str(feats["compiled_isa"])


M, BUILD = _select_backend()
lib = M

if M.ABI_VERSION != _portable.ABI_VERSION:  # pragma: no cover
    raise RuntimeError(f"ABI mismatch between cscm C backends ({M.ABI_VERSION} != {_portable.ABI_VERSION})")

CorruptFormatError = M.CorruptFormatError
CscmBytes = M.CscmBytes
CoreStore = M.CoreStore
CoreView = M.CoreView
HEADER_BYTES: int = M.HEADER_BYTES
PAD_BYTES: int = M.PAD_BYTES


def active_isa() -> str:
    """Return the active C backend ISA identifier (`'neon'`, `'v4'`, `'v3'`, or `'portable'`)."""
    return BUILD


def cpu_features() -> dict[str, object]:
    """Return runtime CPU feature detection dictionary plus active backend name."""
    info = dict(M.cpu_features())
    info["active_isa"] = BUILD
    return info
