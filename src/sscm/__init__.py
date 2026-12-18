"""sscm: Succinct Sparse Count Matrix format and compute runtime (v1.0)."""

from __future__ import annotations

__version__ = "1.0.0"

from . import cuda, linalg, scverse, torch
from ._backed import BackedAnnData, BackedSSCMMatrix
from ._io import ENCODING_TYPE, ENCODING_VERSION, clear_read_cache
from ._lib import CorruptFormatError, active_isa, cpu_features
from ._matrix import SSCMMatrix, Matrix, PerformanceAdvisory, PerformanceReport, from_csr_chunks, hstack, vstack
from ._memory import (
    SSCMMemoryError,
    available_memory,
    decode_limit,
    get_decode_limit,
    pool_arena_bytes,
    set_decode_limit,
)
from ._plan import CODEC_PRESETS, CodecPreset
from ._store import Store
from ._threads import get_num_threads, num_threads, set_num_threads, usable_cpus
from ._transforms import CompositeOffset, GroupOffset, LowRankOffset, TransformPipeline
from ._unified_io import read, write
from ._writer import (
    NonCountInputError,
    compact_store_subset,
    concat_stores,
    encode_any,
    encode_csr,
    encode_csr_chunks,
    encode_dense,
    slice_store_rows,
)
from .linalg import PCAResult, morans_i, pca, spatial_lag, spgemm

__all__ = [
    "__version__",
    "ENCODING_TYPE",
    "ENCODING_VERSION",
    "CODEC_PRESETS",
    "CodecPreset",
    "SSCMMatrix",
    "Matrix",
    "Store",
    "BackedAnnData",
    "BackedSSCMMatrix",
    "read",
    "write",
    "TransformPipeline",
    "LowRankOffset",
    "GroupOffset",
    "CompositeOffset",
    "PerformanceAdvisory",
    "PerformanceReport",
    "PCAResult",
    "pca",
    "spgemm",
    "spatial_lag",
    "morans_i",
    "linalg",
    "scverse",
    "cuda",
    "torch",
    "vstack",
    "hstack",
    "from_csr_chunks",
    "encode_csr",
    "encode_csr_chunks",
    "encode_dense",
    "encode_any",
    "slice_store_rows",
    "compact_store_subset",
    "concat_stores",
    "clear_read_cache",
    "NonCountInputError",
    "CorruptFormatError",
    "SSCMMemoryError",
    "active_isa",
    "cpu_features",
    "available_memory",
    "pool_arena_bytes",
    "decode_limit",
    "get_decode_limit",
    "set_decode_limit",
    "get_num_threads",
    "set_num_threads",
    "num_threads",
    "usable_cpus",
]
