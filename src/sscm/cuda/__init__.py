"""Optional CUDA GPU backend (`sscm.cuda`) with NVRTC CUBIN caching, DLPack interop, and C++20 warp emulator."""

from __future__ import annotations

from ._backend import CupyBackend, EmuBackend, get_backend
from ._device_matrix import (
    DeviceSSCMMatrix,
    DeviceStore,
    StreamDecodeMeta,
    build_stream_decode_meta,
    decode_packed_batch,
)


def is_available() -> bool:
    """Return `True` if CuPy and at least one CUDA-capable GPU are available."""
    try:
        import cupy as cp

        return int(cp.cuda.runtime.getDeviceCount()) > 0
    except Exception:
        return False


__all__ = [
    "CupyBackend",
    "DeviceSSCMMatrix",
    "DeviceStore",
    "EmuBackend",
    "StreamDecodeMeta",
    "build_stream_decode_meta",
    "decode_packed_batch",
    "get_backend",
    "is_available",
]
