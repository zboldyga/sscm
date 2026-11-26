"""sscm: Succinct Sparse Count Matrix format and compute runtime (v1.0)."""

from __future__ import annotations

__version__ = "1.0.0"

from . import cuda, linalg, scverse, torch
from ._io import ENCODING_TYPE, ENCODING_VERSION, convert_h5ad, read_elem, read_rows, write_elem
from ._lib import CorruptFormatError, active_isa, cpu_features
from ._matrix import SSCMMatrix, Matrix, PerformanceAdvisory, PerformanceReport, from_csr_chunks, hstack, vstack
from ._memory import SSCMMemoryError, available_memory, decode_limit, get_decode_limit, set_decode_limit
from ._store import Store
from ._threads import get_num_threads, num_threads, set_num_threads, usable_cpus
from ._transforms import CompositeOffset, GroupOffset, LowRankOffset, TransformPipeline
from ._writer import (
    NonCountInputError,
    compact_store_subset,
    concat_stores,
    encode_any,
    encode_csr,
    encode_csr_chunks,
    encode_dense,
    load_store,
    save_store,
    slice_store_rows,
)
from .linalg import PCAResult, morans_i, pca, spatial_lag, spgemm

__all__ = [
    "__version__",
    "ENCODING_TYPE",
    "ENCODING_VERSION",
    "SSCMMatrix",
    "Matrix",
    "Store",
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
    "save_store",
    "load_store",
    "write_elem",
    "read_elem",
    "read_rows",
    "convert_h5ad",
    "NonCountInputError",
    "CorruptFormatError",
    "SSCMMemoryError",
    "active_isa",
    "cpu_features",
    "available_memory",
    "decode_limit",
    "get_decode_limit",
    "set_decode_limit",
    "get_num_threads",
    "set_num_threads",
    "num_threads",
    "usable_cpus",
]
