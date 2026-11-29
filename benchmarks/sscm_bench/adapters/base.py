"""Abstract `SystemAdapter` interface and standardized typed outputs across all benchmark systems."""

from __future__ import annotations

from abc import ABC, abstractmethod
from collections.abc import Sequence
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Literal

import numpy as np
import scipy.sparse as sp

from ..data import DatasetBundle, ShardSpec

ExecutionKind = Literal["native", "non_native", "unsupported"]


# ---------------------------------------------------------------------------
# Standardized Typed Operation Outputs
# ---------------------------------------------------------------------------


@dataclass
class IngestOutput:
    store_path: Path
    raw_bytes: int
    bits_per_nnz: float


@dataclass
class FootprintOpenOutput:
    raw_bytes: int
    norm_bytes: int
    total_bytes: int
    bits_per_nnz: float
    both_states_bits_per_nnz: float
    ratio_to_level2_floor: float
    open_rss_growth_mb: float


@dataclass
class MaterializeNormOutput:
    norm_policy: Literal["lazy_on_the_fly", "eager_float32_copy"]
    norm_bytes: int
    total_bytes_with_norm: int


@dataclass
class BatchStreamOutput:
    batch_rows: list[np.ndarray]
    batch_sums: np.ndarray  # float64[completed_batches]
    sample_batch_idx: int
    sample_batch_csr: sp.csr_matrix | None
    completed_batches: int
    total_batches: int
    partial: bool = False
    producer_time_s: float | None = None
    sample_batch_dense: np.ndarray | None = None
    sample_batch_mod2_csr: sp.csr_matrix | None = None
    sample_tokens: tuple[np.ndarray, np.ndarray, np.ndarray] | None = None


@dataclass
class SubsetOutput:
    rows: np.ndarray
    cols: np.ndarray | None
    matrix: sp.csr_matrix
    mode: Literal["raw", "norm"]


@dataclass
class SweepOutput:
    group_ids: np.ndarray
    group_sums: np.ndarray
    sample_groups: dict[int, sp.csr_matrix]
    completed_groups: int
    total_groups: int
    partial: bool = False


@dataclass
class CurationOutput:
    out_path: Path
    bytes_written: int
    n_rows: int
    n_cols: int
    nnz: int
    verify_sample_rows: np.ndarray | None = None
    verify_sample_csr: sp.csr_matrix | None = None
    mode: Literal["raw", "norm"] = "raw"
    cols: np.ndarray | None = None


@dataclass
class RawQCOutput:
    cell_total: np.ndarray
    cell_nnz: np.ndarray
    cell_mt: np.ndarray
    gene_nnz: np.ndarray
    gene_sum: np.ndarray
    gene_var: np.ndarray


@dataclass
class MeanVarOutput:
    mean: np.ndarray
    var: np.ndarray
    nnz: np.ndarray | None = None
    n_rows: int | None = None
    rows: np.ndarray | None = None
    mode: Literal["raw", "norm"] = "norm"


@dataclass
class GroupedStatsOutput:
    n_cells: np.ndarray
    mode: Literal["raw_sum", "norm_mean_var", "norm_median"]
    cols: np.ndarray | None = None
    sum: np.ndarray | None = None
    nnz: np.ndarray | None = None
    mean: np.ndarray | None = None
    var: np.ndarray | None = None
    median: np.ndarray | None = None


@dataclass
class SpMMOutput:
    result: np.ndarray
    orientation: Literal["right", "left", "left_subset", "pathway", "spgemm_left"]
    rows: np.ndarray | None = None
    cols: np.ndarray | None = None


@dataclass
class GraphMinkowskiOutput:
    scores: np.ndarray  # float64[G]
    p: float = 3.0


@dataclass
class Combinatorial2GeneOutput:
    cand_cols: np.ndarray  # int64[M]
    tp_pp: np.ndarray  # int32[M*(M-1)//2]
    pos_pp: np.ndarray  # int32[M*(M-1)//2]
    min_z: np.ndarray  # float64[M*(M-1)//2]


@dataclass
class SparseHistSplitOutput:
    cols: np.ndarray  # int64[G_hvg]
    gini_gain: np.ndarray  # float64[G_hvg]
    hist_cnt: np.ndarray  # int64[G_hvg, 256]
    hist_pos: np.ndarray  # int64[G_hvg, 256]


@dataclass
class HurdleMASTOutput:
    cols: np.ndarray  # int64[G_hvg]
    score_part1: np.ndarray  # float64[G_hvg, 5]
    beta_part2: np.ndarray  # float64[G_hvg, 5]


@dataclass
class NBIRLSOutput:
    cols: np.ndarray  # int64[M]
    beta_grad: np.ndarray  # float64[M, 4]
    theta_score: np.ndarray  # float64[M]


@dataclass
class SparseMatrixOutput:
    matrix: sp.csr_matrix
    mode: Literal["raw", "norm"] = "raw"


@dataclass
class MoransIOutput:
    morans_i: np.ndarray  # float64[G]
    s0: float


@dataclass
class PCAOutput:
    scores: np.ndarray  # [N, k]
    components: np.ndarray  # [k, G_hvg]
    variance: np.ndarray  # [k]
    singular_values: np.ndarray  # [k]
    gram_dtype_used: str


@dataclass
class WilcoxonOutput:
    z_scores: np.ndarray  # float64[K, G]
    u_stat: np.ndarray | None  # float64[K, G] when computed directly, else None
    rank_precision: Literal["float64", "float32"] = "float64"
    completed_genes: int = 0
    total_genes: int = 0
    partial: bool = False


@dataclass
class FeatureReadOutput:
    cols: np.ndarray
    mode: Literal["raw", "norm"]
    dense: np.ndarray | None = None  # float32[N, len(cols)]
    sparse_csc: sp.csc_matrix | None = None


@dataclass
class FeatureBlocksOutput:
    block_sums: np.ndarray  # float64[completed_blocks]
    completed_blocks: int
    total_blocks: int
    partial: bool = False
    sample_block_idx: int = 0
    sample_block_csc: sp.csc_matrix | None = None
    sample_block_cols: np.ndarray | None = None


@dataclass
class GPUOutput:
    kind: Literal["loader", "train"]
    throughput_cells_per_s: float
    batch_ms_median: float
    device_store_bytes: int
    device_bytes_per_nnz: float
    peak_gpu_mb: float
    h2d_mb_per_batch: float = 0.0
    gpu_sm_util_pct: float = 0.0
    sample_rows: np.ndarray | None = None
    sample_dense: np.ndarray | None = None
    sample_csr: sp.csr_matrix | None = None
    sample_tokens: tuple[np.ndarray, np.ndarray, np.ndarray] | None = None
    final_loss: float | None = None


@dataclass
class AdapterCallResult:
    """Envelope returned by an adapter call, carrying payload + timing overrides (e.g. R-side clock)."""

    output: Any
    execution_kind: ExecutionKind = "native"
    impl_detail: str = ""
    override_elapsed_s: float | None = None
    override_cpu_s: float | None = None
    extra_metrics: dict[str, Any] = field(default_factory=dict)


class UnsupportedOperationError(NotImplementedError):
    """Raised when a specialized adapter (such as `csr-gather`) intentionally supports only a subset of ops."""


# ---------------------------------------------------------------------------
# Abstract System Adapter (`SystemAdapter`)
# ---------------------------------------------------------------------------


class SystemAdapter(ABC):
    """Uniform lifecycle and operation execution contract for every benchmarked system."""

    name: str = ""
    family: str = ""
    in_memory_only: bool = False
    holds_materialized_norm32: bool = False

    def __init__(self) -> None:
        self.threads: int = 1
        self.store_dir: Path | None = None
        self.bundle: DatasetBundle | None = None

    @classmethod
    def is_available(cls) -> tuple[bool, str]:
        return True, "available"

    def set_threads(self, nthreads: int) -> None:
        self.threads = max(1, int(nthreads))

    def worker_pids(self) -> Sequence[int]:
        """Return external worker process PIDs (e.g. Rscript `BPCells` child) for RSS & I/O monitoring."""
        return ()

    def kill_workers_on_timeout(self) -> None:
        """Optional emergency callback invoked by `CallWatchdog` if an external worker hangs past timeout."""

    def prepare_call(self, op_name: str, *, mode: str = "warm") -> None:
        """Untimed pre-call hook (e.g. releasing in-RAM matrices before backed reads at `>= 1M` scale)."""
        del op_name, mode

    def reopen_for_cold(self) -> float:
        """Untimed reopen hook for cold-cache measurements; returns reopen wall time in seconds."""
        return 0.0

    def close(self) -> None:
        """Release open file handles, memory maps, and child processes."""

    # ---- Storage & Curation Lifecycle ----

    @abstractmethod
    def ingest_chunks(self, bundle: DatasetBundle, store_dir: Path) -> AdapterCallResult:
        """`storage.ingest_chunks`: write durable container from 10,000-row CSR chunks + `fsync`."""

    @abstractmethod
    def materialize_normalized(self, bundle: DatasetBundle, store_dir: Path) -> AdapterCallResult:
        """`storage.materialize_normalized`: persist normalized state if required (`0.0 s` if lazy)."""

    @abstractmethod
    def open_store(self, bundle: DatasetBundle, store_dir: Path) -> AdapterCallResult:
        """Open the persisted container so analysis/query operations can run (`storage.footprint_and_open`)."""

    def prepare_w4_shards(
        self, bundle: DatasetBundle, shard_specs: list[ShardSpec], shards_root: Path
    ) -> list[Path]:
        """Untimed setup for `curation.concat_8_shards_union`: write `K=8` independent shard stores on disk."""
        raise UnsupportedOperationError(f"{self.name} does not implement curation.concat_8_shards_union")

    # ---- Benchmark Operations ----

    @abstractmethod
    def run_operation(
        self,
        op_name: str,
        bundle: DatasetBundle,
        *,
        params: dict[str, Any],
        pca_gram_dtype: str = "float64",
        deadline_s: float | None = None,
    ) -> AdapterCallResult:
        """Execute a canonical `<family>.<operation>` against the open store."""
