"""Benchmark execution engine with checkpointing (`--resume`), cold I/O, RSS polling, & oracle verification."""

from __future__ import annotations

import json
import shutil
import tempfile
import time
from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np

from .adapters import (
    UnsupportedOperationError,
    create_adapter,
    probe_all_systems,
    resolve_systems,
)
from .adapters.base import (
    BatchStreamOutput,
    CurationOutput,
    FeatureBlocksOutput,
    FootprintOpenOutput,
    GPUOutput,
    IngestOutput,
    MaterializeNormOutput,
    PCAOutput,
    SweepOutput,
    SystemAdapter,
)
from .data import (
    DatasetBundle,
    compute_condition_sort_perm,
    draw_cluster_rows,
    draw_epoch_batches,
    draw_minibatches,
    draw_perturbation_rows,
    draw_perturbation_set_batches,
    draw_random_rows,
    draw_sample_block_rows,
    draw_w3_shuffle_rows,
    draw_w4_shard_specs,
)
from .entropy import measure_archival_containers
from .gpu import cuda_gpu_available
from .measure import (
    CallTimeoutError,
    CallWatchdog,
    ColdCacheController,
    PeakRSSMonitor,
    clean_gc,
    collect_hardware_metadata,
    estimate_output_bytes,
    sscm_pool_arena_bytes,
)
from .oracle import ReferenceOracle
from .registry import (
    LIFECYCLE_STORAGE_OPS,
    OPERATIONS,
    SUITE_PRESETS,
    OperationSpec,
    filter_operations,
    required_prerequisite_ops,
)


@dataclass
class BenchmarkConfig:
    dataset_paths: Sequence[str | Path]
    systems: str | Sequence[str] | None = None
    tiers: str | Sequence[str] | None = None
    ops: str | Sequence[str] | None = None
    preset: str = "full"
    modes: str | Sequence[str] = ("warm",)
    threads: int = 4
    warm_warmup: int = 1
    warm_reps: int = 2
    cold_reps: int = 1
    call_timeout_s: float = 60.0
    pca_gram_dtype: str = "float64"
    verify: bool = True
    include_gpu: bool = True
    strict_systems: bool = False
    include_archival_sizes: bool = False
    cleanup_stores: bool = False
    work_dir: Path | None = None
    output_json: Path | None = None
    resume: bool = False
    seed: int = 2026


def _parse_modes(modes: str | Sequence[str]) -> list[str]:
    toks = [m.strip().lower() for item in ([modes] if isinstance(modes, str) else modes) for m in str(item).split(",") if m.strip()]
    out: list[str] = []
    for m in toks:
        if m not in ("warm", "cold"):
            raise ValueError(f"Unsupported mode {m!r}; expected 'warm' and/or 'cold'.")
        if m not in out:
            out.append(m)
    return out or ["warm"]


def _build_op_params(
    op_name: str,
    bundle: DatasetBundle,
    *,
    rep_seed: int,
    work_dir: Path,
    adapter: SystemAdapter,
    w4_cache: dict[str, tuple[list[Any], list[Path]]],
) -> dict[str, Any]:
    params: dict[str, Any] = {"seed": rep_seed}
    N = bundle.n_obs

    if op_name in ("batch.epoch_hvg_256", "batch.paired_multimodal"):
        params["batches"] = draw_epoch_batches(N, 256, rep_seed)
    elif op_name == "batch.epoch_all_4096":
        params["batches"] = draw_epoch_batches(N, 4096, rep_seed)
    elif op_name == "batch.perturbation_sets":
        params["batches"] = draw_perturbation_set_batches(bundle, rep_seed)
    elif op_name == "subset.sample_block":
        params["rows"] = draw_sample_block_rows(bundle, rep_seed)
    elif op_name in ("subset.cluster_raw", "subset.cluster_norm_hvg", "stats.subset_cluster_norm", "linalg.spmm_left_subset_cluster"):
        # Use identical seed base for paired cluster_raw / cluster_norm_hvg on same repetition index
        params["rows"] = draw_cluster_rows(bundle, rep_seed)
    elif op_name in ("subset.perturbation_raw", "subset.perturbation_norm_hvg"):
        params["rows"] = draw_perturbation_rows(bundle, rep_seed)
    elif op_name == "subset.random_4096":
        params["rows"] = draw_random_rows(N, 4096, rep_seed)
    elif op_name == "subset.random_1000":
        params["rows"] = draw_random_rows(N, 1000, rep_seed)
    elif op_name == "subset.random_10k_norm_hvg":
        params["rows"] = draw_random_rows(N, 10_000, rep_seed)
    elif op_name == "subset.all_obs_norm_hvg":
        params["rows"] = np.arange(N, dtype=np.int64)
    elif op_name == "diagnostic.random_1pct_rows":
        params["rows"] = draw_random_rows(N, max(2, int(round(0.01 * N))), rep_seed)
    elif op_name in ("stats.subset_0p1pct_raw", "stats.subset_0p1pct_norm", "linalg.spmm_left_subset_0p1pct"):
        params["rows"] = draw_random_rows(N, max(4, int(round(0.001 * N))), rep_seed)
    elif op_name == "storage.convert_h5ad":
        src_h5, raw_csr_b = bundle.stage_source_h5ad(work_dir.parents[2] / "_shared_src.h5ad")
        params["src_h5ad"] = src_h5
        params["raw_csr_bytes"] = raw_csr_b
        params["out_dir"] = work_dir / "conv_out"
    elif op_name == "curation.shuffle_subset_80pct":
        params["rows"] = draw_w3_shuffle_rows(N, rep_seed)
        params["out_dir"] = work_dir / "w3_out"
    elif op_name == "curation.sort_by_condition":
        perm, sort_key = compute_condition_sort_perm(bundle, by="auto")
        params["rows"] = perm
        params["sort_by"] = sort_key
        params["out_dir"] = work_dir / "sort_out"
    elif op_name == "curation.view_and_compact_hvg":
        params["rows"] = draw_random_rows(N, max(4, int(round(0.05 * N))), rep_seed)
        params["out_dir"] = work_dir / "vc_out"
    elif op_name in ("batch.tokens_256", "transforms.control_subtract_batch_hvg", "transforms.zscore_batch_hvg"):
        params["batches"] = draw_minibatches(N, 256, 64, rep_seed)
    elif op_name == "transforms.control_subtract_pert_means":
        params["labels"] = bundle.perturbation
        params["n_groups"] = bundle.n_perturbations
    elif op_name == "curation.concat_8_shards_union":
        cache_key = adapter.name
        if cache_key not in w4_cache:
            specs = draw_w4_shard_specs(N, bundle.n_vars, n_shards=8, seed=rep_seed)
            sh_paths = adapter.prepare_w4_shards(bundle, specs, work_dir / "w4_shards")
            w4_cache[cache_key] = (specs, sh_paths)
        specs, sh_paths = w4_cache[cache_key]
        params["shard_specs"] = specs
        params["shard_paths"] = sh_paths
        params["out_dir"] = work_dir / "w4_out"
    elif op_name in ("stats.grouped_clusters", "stats.grouped_markers_64", "stats.grouped_cluster_medians"):
        params["labels"] = bundle.cluster
        params["n_groups"] = bundle.n_clusters
    elif op_name == "stats.grouped_all_perturbations":
        params["labels"] = bundle.perturbation
        params["n_groups"] = bundle.n_perturbations
    elif op_name == "stats.grouped_pseudobulk_sum":
        params["labels"] = bundle.donor_celltype
        params["n_groups"] = bundle.n_donor_celltypes
    elif op_name == "de.wilcoxon_cluster_vs_rest":
        params["labels"] = bundle.cluster
        params["n_groups"] = bundle.n_clusters
        params["ref_group"] = -1
    elif op_name == "de.wilcoxon_pert_vs_control":
        params["labels"] = bundle.perturbation
        params["n_groups"] = bundle.n_perturbations
        params["ref_group"] = bundle.control_group
    elif op_name == "de.wilcoxon_pert_vs_rest":
        params["labels"] = bundle.perturbation
        params["n_groups"] = bundle.n_perturbations
        params["ref_group"] = -1
    elif op_name == "feature_read.single_high":
        params["cols"] = np.array([bundle.single_high_col], dtype=np.int64)
    elif op_name == "feature_read.single_med":
        params["cols"] = np.array([bundle.single_med_col], dtype=np.int64)
    elif op_name == "feature_read.single_low":
        params["cols"] = np.array([bundle.single_low_col], dtype=np.int64)
    elif op_name in ("feature_read.markers_64_dense_norm", "feature_read.markers_64_sparse_raw"):
        params["cols"] = bundle.marker_indices

    return params


def evaluate_guardrails(
    spec: OperationSpec,
    *,
    sys_name: str = "",
    mode: str,
    n_obs: int,
    median_s: float | None,
    peak_working_mb: float,
    retained_rss_mb: float = 0.0,
    extra_metrics: dict[str, Any],
) -> tuple[bool | None, str]:
    if not spec.guardrails or median_s is None:
        return None, ""
    checks: list[tuple[bool, str]] = []
    is_sscm = sys_name.startswith("sscm-")

    if "max_pair_rho" in spec.guardrails and "pair_randomness_rho" in extra_metrics:
        rho = float(extra_metrics["pair_randomness_rho"])
        lim = float(spec.guardrails["max_pair_rho"])
        eff_lim = lim if n_obs >= 4096 else max(lim, rho + 1e-6)
        checks.append((rho <= eff_lim, f"rho={rho:.4f}<={lim:.2f}"))

    if "min_subspace_cosine" in spec.guardrails and "subspace_min_cosine" in extra_metrics:
        cos_v = float(extra_metrics["subspace_min_cosine"])
        lim_c = float(spec.guardrails["min_subspace_cosine"])
        checks.append((cos_v >= lim_c, f"cos={cos_v:.5f}>={lim_c:.3f}"))

    if is_sscm and "max_sscm_ram_to_disk_ratio" in spec.guardrails and "sscm_ram_to_disk_ratio" in extra_metrics:
        rd_rat = float(extra_metrics["sscm_ram_to_disk_ratio"])
        lim_rd = float(spec.guardrails["max_sscm_ram_to_disk_ratio"])
        checks.append((rd_rat <= lim_rd, f"ram/disk={rd_rat:.3f}<={lim_rd:.2f}"))

    if is_sscm and "max_sscm_c_heap_ratio" in spec.guardrails and "sscm_c_heap_ratio" in extra_metrics:
        ch_rat = float(extra_metrics["sscm_c_heap_ratio"])
        lim_ch = float(spec.guardrails["max_sscm_c_heap_ratio"])
        checks.append((ch_rat <= lim_ch, f"c_heap={ch_rat:.4f}<={lim_ch:.2f}"))

    if sys_name == "sscm-h5ad" and "max_sscm_peak_to_raw_csr_ratio" in spec.guardrails:
        raw_csr_b = int(extra_metrics.get("raw_csr_bytes", 0))
        if raw_csr_b >= (32 << 20):
            pk_rat = (peak_working_mb * (1024.0 * 1024.0)) / float(raw_csr_b)
            lim_pk = float(spec.guardrails["max_sscm_peak_to_raw_csr_ratio"])
            checks.append((pk_rat <= lim_pk, f"peak/raw_csr={pk_rat:.2f}<={lim_pk:.2f}"))

    if is_sscm and "max_sscm_view_ms" in spec.guardrails and "sscm_view_latency_ms" in extra_metrics:
        vms = float(extra_metrics["sscm_view_latency_ms"])
        lim_vms = float(spec.guardrails["max_sscm_view_ms"])
        checks.append((vms <= lim_vms, f"view={vms:.3f}ms<={lim_vms:.1f}ms"))

    if is_sscm and n_obs >= 500 and "max_sscm_compacted_ratio" in spec.guardrails and "sscm_compacted_to_parent_ratio" in extra_metrics:
        crat = float(extra_metrics["sscm_compacted_to_parent_ratio"])
        lim_crat = float(spec.guardrails["max_sscm_compacted_ratio"])
        checks.append((crat <= lim_crat, f"compact_ratio={crat:.3f}<={lim_crat:.2f}"))

    if "max_retained_working_mb" in spec.guardrails:
        lim_ret = float(spec.guardrails["max_retained_working_mb"])
        checks.append((retained_rss_mb <= lim_ret, f"retained={retained_rss_mb:.1f}MB<={lim_ret:.0f}MB"))

    if is_sscm and "max_sscm_pool_arena_mb" in spec.guardrails and (
        "sscm_pool_arena_delta_mb" in extra_metrics or "sscm_pool_arena_mb" in extra_metrics
    ):
        lim_pa = float(spec.guardrails["max_sscm_pool_arena_mb"])
        if "sscm_pool_arena_delta_mb" in extra_metrics:
            pa_delta = float(extra_metrics["sscm_pool_arena_delta_mb"])
            checks.append((pa_delta <= lim_pa, f"pool_arena_delta={pa_delta:.2f}MB<={lim_pa:.0f}MB"))
        else:
            pa_mb = float(extra_metrics["sscm_pool_arena_mb"])
            checks.append((pa_mb <= lim_pa, f"pool_arena={pa_mb:.2f}MB<={lim_pa:.0f}MB"))

    if n_obs >= 900_000:
        if "max_peak_working_mb_at_1m" in spec.guardrails:
            lim_m = float(spec.guardrails["max_peak_working_mb_at_1m"])
            checks.append((peak_working_mb <= lim_m, f"ram={peak_working_mb:.1f}MB<={lim_m:.0f}MB"))
        if mode == "warm" and "max_warm_s_at_1m" in spec.guardrails:
            lim_w = float(spec.guardrails["max_warm_s_at_1m"])
            checks.append((median_s <= lim_w, f"warm={median_s:.3f}s<={lim_w:.3f}s"))
        if mode == "cold" and "max_cold_s_at_1m" in spec.guardrails:
            lim_cd = float(spec.guardrails["max_cold_s_at_1m"])
            checks.append((median_s <= lim_cd, f"cold={median_s:.3f}s<={lim_cd:.3f}s"))
    if not checks:
        return None, ""
    passed = all(ok for ok, _ in checks)
    return passed, "; ".join(msg for _, msg in checks)


def _extract_op_extra_metrics(op_name: str, output: Any) -> dict[str, Any]:
    extra: dict[str, Any] = {}
    if isinstance(output, IngestOutput):
        extra["raw_bytes"] = output.raw_bytes
        extra["bits_per_nnz"] = output.bits_per_nnz
    elif isinstance(output, FootprintOpenOutput):
        extra["raw_bytes"] = output.raw_bytes
        extra["norm_bytes"] = output.norm_bytes
        extra["total_bytes"] = output.total_bytes
        extra["bits_per_nnz"] = output.bits_per_nnz
        extra["both_states_bits_per_nnz"] = output.both_states_bits_per_nnz
        extra["ratio_to_level2_floor"] = output.ratio_to_level2_floor
        extra["open_rss_growth_mb"] = output.open_rss_growth_mb
    elif isinstance(output, MaterializeNormOutput):
        extra["norm_policy"] = output.norm_policy
        extra["norm_bytes"] = output.norm_bytes
        extra["total_bytes_with_norm"] = output.total_bytes_with_norm
    elif isinstance(output, BatchStreamOutput):
        if output.producer_time_s is not None:
            extra["producer_time_s"] = output.producer_time_s
        extra["completed_batches"] = output.completed_batches
        extra["total_batches"] = output.total_batches
    elif isinstance(output, SweepOutput):
        extra["completed_groups"] = output.completed_groups
        extra["total_groups"] = output.total_groups
    elif isinstance(output, CurationOutput):
        extra["bytes_written"] = output.bytes_written
        extra["out_nnz"] = output.nnz
    elif isinstance(output, PCAOutput):
        extra["gram_dtype_used"] = output.gram_dtype_used
    elif isinstance(output, FeatureBlocksOutput):
        extra["completed_blocks"] = output.completed_blocks
        extra["total_blocks"] = output.total_blocks
    elif isinstance(output, GPUOutput):
        extra["throughput_cells_per_s"] = output.throughput_cells_per_s
        extra["batch_ms_median"] = output.batch_ms_median
        extra["device_store_bytes"] = output.device_store_bytes
        extra["device_bytes_per_nnz"] = output.device_bytes_per_nnz
        extra["peak_gpu_mb"] = output.peak_gpu_mb
        extra["h2d_mb_per_batch"] = output.h2d_mb_per_batch
        extra["gpu_sm_util_pct"] = output.gpu_sm_util_pct
        if output.final_loss is not None:
            extra["final_loss"] = output.final_loss
    return extra


def run_benchmark(config: BenchmarkConfig) -> dict[str, Any]:
    """Execute the configured benchmark matrix, checkpointing every record and computing derived ratios."""
    modes = _parse_modes(config.modes)
    sys_names = resolve_systems(config.systems)
    # Always run `csr-mem` first when present so same-machine ratios are immediately available
    if "csr-mem" in sys_names:
        sys_names = ["csr-mem", *[s for s in sys_names if s != "csr-mem"]]

    probed = {str(r["name"]): r for r in probe_all_systems()}
    system_statuses: dict[str, dict[str, Any]] = {}
    active_systems: list[str] = []
    for s in sys_names:
        info = probed[s]
        system_statuses[s] = dict(info)
        if info["available"]:
            active_systems.append(s)
        elif config.strict_systems:
            raise RuntimeError(f"System {s!r} is unavailable ({info['status']}) and --strict-systems is set.")

    gpu_ok, gpu_reason = cuda_gpu_available()
    eff_gpu = bool(config.include_gpu and gpu_ok)

    cold_ctrl = ColdCacheController()
    can_cold, cold_reason = cold_ctrl.can_drop_caches()

    # Load previous checkpoint if `--resume`
    ckpt_path = (
        config.output_json.with_suffix(config.output_json.suffix + ".checkpoint.jsonl")
        if config.output_json is not None
        else None
    )
    completed_map: dict[tuple[str, str, str, str], dict[str, Any]] = {}
    if config.resume and ckpt_path is not None and ckpt_path.exists():
        for line in ckpt_path.read_text(encoding="utf-8").splitlines():
            if not line.strip():
                continue
            rec = json.loads(line)
            key = (rec["dataset"], rec["system"], rec["operation"], rec["mode"])
            completed_map[key] = rec
    elif ckpt_path is not None and ckpt_path.exists() and not config.resume:
        ckpt_path.write_text("", encoding="utf-8")

    def _json_default(obj: Any) -> Any:
        if isinstance(obj, np.bool_):
            return bool(obj)
        if isinstance(obj, np.integer):
            return int(obj)
        if isinstance(obj, np.floating):
            return float(obj)
        if isinstance(obj, np.ndarray):
            return obj.tolist()
        if isinstance(obj, Path):
            return str(obj)
        raise TypeError(f"Object of type {type(obj).__name__} is not JSON serializable")

    def _append_ckpt(rec: dict[str, Any]) -> None:
        key = (rec["dataset"], rec["system"], rec["operation"], rec["mode"])
        completed_map[key] = rec
        if ckpt_path is not None:
            ckpt_path.parent.mkdir(parents=True, exist_ok=True)
            with open(ckpt_path, "a", encoding="utf-8") as f:
                f.write(json.dumps(rec, default=_json_default) + "\n")
                f.flush()

    own_tmp = config.work_dir is None
    tmp_ctx = tempfile.TemporaryDirectory(prefix="sscm_bench_work_") if own_tmp else None
    work_root = Path(tmp_ctx.name) if tmp_ctx is not None else Path(config.work_dir)  # type: ignore[arg-type]
    work_root.mkdir(parents=True, exist_ok=True)

    datasets_meta: dict[str, Any] = {}
    archival_meta: dict[str, Any] = {}
    if config.resume and config.output_json is not None and config.output_json.exists():
        try:
            prev_payload = json.loads(config.output_json.read_text(encoding="utf-8"))
            archival_meta.update(prev_payload.get("archival_containers", {}))
        except Exception:
            pass

    try:
        for ds_path in config.dataset_paths:
            bundle = DatasetBundle.load(ds_path)
            datasets_meta[bundle.name] = bundle.meta
            oracle = ReferenceOracle(bundle) if config.verify else None

            if config.include_archival_sizes:
                archival_meta[bundle.name] = measure_archival_containers(
                    bundle.load_csr(mmap=False),
                    obs=bundle.make_obs_df(),
                    var=bundle.make_var_df(),
                    level2_bits_per_nnz=bundle.level2_floor_bits_per_nnz,
                    include_sscm=True,
                    threads=config.threads,
                )

            # Determine requested operations (applying `--preset` when `--ops` is not explicitly provided)
            eff_ops = config.ops
            preset_key = (config.preset or "full").strip().lower()
            if eff_ops is None and preset_key != "full":
                if preset_key not in SUITE_PRESETS:
                    raise ValueError(f"Unknown suite preset {config.preset!r}; expected full, {', '.join(SUITE_PRESETS)}")
                eff_ops = SUITE_PRESETS[preset_key]

            all_matching_ops = filter_operations(
                tiers=config.tiers,
                ops=eff_ops,
                include_gpu=True,
                has_perturbations=bundle.has_perturbations,
                has_donor_celltype=bundle.has_donor_celltype,
                has_paired_modality=bundle.has_paired_modality,
                modality=bundle.modality,
            )
            exec_ops = [op for op in all_matching_ops if (not op.gpu_only or eff_gpu)]
            skipped_gpu_ops = [op for op in all_matching_ops if (op.gpu_only and not eff_gpu)]

            prereq_names = required_prerequisite_ops(exec_ops)

            # Record unavailable systems explicitly as skipped rows for provenance
            for s in sys_names:
                if s not in active_systems:
                    for spec in exec_ops:
                        key = (bundle.name, s, spec.name, "warm")
                        if key not in completed_map:
                            _append_ckpt(
                                {
                                    "dataset": bundle.name,
                                    "system": s,
                                    "operation": spec.name,
                                    "family": spec.family,
                                    "tier": spec.tier,
                                    "mode": "warm",
                                    "status": "skipped",
                                    "skip_reason": str(system_statuses[s]["status"]),
                                    "execution_kind": "unsupported",
                                    "median_s": None,
                                    "min_s": None,
                                    "max_s": None,
                                    "peak_working_mb": 0.0,
                                    "verified": None,
                                }
                            )

            # Run each active system on this dataset
            for sys_name in active_systems:
                sys_store_dir = work_root / bundle.name / sys_name
                sys_store_dir.mkdir(parents=True, exist_ok=True)

                # Record clean auto-skip for GPU ops when no CUDA GPU or `--no-gpu`
                skip_gpu_msg = "skipped (--no-gpu)" if not config.include_gpu else f"skipped ({gpu_reason})"
                for g_spec in skipped_gpu_ops:
                    key_g = (bundle.name, sys_name, g_spec.name, "warm")
                    if key_g not in completed_map:
                        _append_ckpt(
                            {
                                "dataset": bundle.name,
                                "system": sys_name,
                                "operation": g_spec.name,
                                "family": g_spec.family,
                                "tier": g_spec.tier,
                                "mode": "warm",
                                "status": "skipped",
                                "skip_reason": skip_gpu_msg,
                                "execution_kind": "unsupported",
                                "median_s": None,
                                "min_s": None,
                                "max_s": None,
                                "peak_working_mb": 0.0,
                                "verified": None,
                            }
                        )

                if not exec_ops:
                    continue

                adapter = create_adapter(sys_name)
                adapter.set_threads(config.threads)
                if config.resume:
                    sel_set = {s.name for s in exec_ops}
                    has_pending = False
                    for p_op in prereq_names:
                        if p_op in sel_set and (bundle.name, sys_name, p_op, "warm") not in completed_map:
                            has_pending = True
                        if (
                            p_op == "storage.footprint_and_open"
                            and "cold" in modes
                            and not adapter.in_memory_only
                            and (bundle.name, sys_name, p_op, "cold") not in completed_map
                        ):
                            has_pending = True
                    if not has_pending:
                        for spec_chk in exec_ops:
                            if spec_chk.name in LIFECYCLE_STORAGE_OPS:
                                continue
                            for mode_chk in modes:
                                if mode_chk == "cold" and (not spec_chk.supports_cold or adapter.in_memory_only):
                                    continue
                                if (bundle.name, sys_name, spec_chk.name, mode_chk) not in completed_map:
                                    has_pending = True
                                    break
                            if has_pending:
                                break
                    if not has_pending:
                        adapter.close()
                        continue
                w4_cache: dict[str, tuple[list[Any], list[Path]]] = {}
                store_bytes_known = 0

                try:
                    # Step A: Execute lifecycle prerequisites (`ingest_chunks`, `materialize_normalized`, `footprint_and_open`)
                    selected_names = {s.name for s in exec_ops}
                    for p_op in prereq_names:
                        p_spec = OPERATIONS[p_op]
                        measure_it = p_op in selected_names
                        key_p = (bundle.name, sys_name, p_op, "warm")

                        if not measure_it or (config.resume and key_p in completed_map):
                            # Untimed lifecycle setup
                            if p_op == "storage.ingest_chunks":
                                r_p = adapter.ingest_chunks(bundle, sys_store_dir)
                                store_bytes_known = r_p.output.raw_bytes
                            elif p_op == "storage.materialize_normalized":
                                r_p = adapter.materialize_normalized(bundle, sys_store_dir)
                                store_bytes_known = max(store_bytes_known, r_p.output.total_bytes_with_norm)
                            elif p_op == "storage.footprint_and_open":
                                r_p = adapter.open_store(bundle, sys_store_dir)
                                store_bytes_known = r_p.output.total_bytes
                            continue

                        # Timed lifecycle execution
                        clean_gc(full=bundle.n_obs >= 5000)
                        pool_b0 = sscm_pool_arena_bytes() if sys_name.startswith("sscm-") else None
                        with PeakRSSMonitor(adapter.worker_pids()) as rss_mon:
                            t0 = time.perf_counter()
                            if p_op == "storage.ingest_chunks":
                                call_res = adapter.ingest_chunks(bundle, sys_store_dir)
                            elif p_op == "storage.materialize_normalized":
                                call_res = adapter.materialize_normalized(bundle, sys_store_dir)
                            else:
                                call_res = adapter.open_store(bundle, sys_store_dir)
                            wall_s = time.perf_counter() - t0
                        pool_b1 = sscm_pool_arena_bytes() if sys_name.startswith("sscm-") else None
                        el_s = call_res.override_elapsed_s if call_res.override_elapsed_s is not None else wall_s
                        out_b = estimate_output_bytes(call_res.output)
                        # On `footprint_and_open`, open_rss_growth IS the store's resident footprint, not transient scratch
                        pw_mb = (
                            0.0
                            if p_op == "storage.footprint_and_open"
                            else rss_mon.peak_working_mb(out_b)
                        )
                        ret_mb = (
                            0.0
                            if p_op == "storage.footprint_and_open"
                            else rss_mon.retained_working_mb(out_b)
                        )
                        extra_m = dict(call_res.extra_metrics)
                        extra_m.update(_extract_op_extra_metrics(p_op, call_res.output))
                        if pool_b1 is not None:
                            extra_m["sscm_pool_arena_mb"] = pool_b1 / (1024.0 * 1024.0)
                            if pool_b0 is not None:
                                extra_m["sscm_pool_arena_delta_mb"] = max(0, pool_b1 - pool_b0) / (1024.0 * 1024.0)
                        if "total_bytes" in extra_m:
                            store_bytes_known = int(extra_m["total_bytes"])
                        elif "raw_bytes" in extra_m:
                            store_bytes_known = int(extra_m["raw_bytes"])

                        ver_ok: bool | None = None
                        max_abs = 0.0
                        max_rel = 0.0
                        ver_msg = ""
                        if oracle is not None:
                            vres = oracle.verify(
                                p_op,
                                call_res.output,
                                params={},
                                holds_norm32=adapter.holds_materialized_norm32,
                            )
                            ver_ok = vres.verified
                            max_abs = vres.max_abs_err
                            max_rel = vres.max_rel_err
                            ver_msg = vres.message
                            extra_m.update(vres.metrics)

                        gp_p_ok, gp_p_msg = evaluate_guardrails(
                            p_spec,
                            sys_name=sys_name,
                            mode="warm",
                            n_obs=bundle.n_obs,
                            median_s=el_s,
                            peak_working_mb=pw_mb,
                            retained_rss_mb=ret_mb,
                            extra_metrics=extra_m,
                        )

                        _append_ckpt(
                            {
                                "dataset": bundle.name,
                                "system": sys_name,
                                "operation": p_op,
                                "family": p_spec.family,
                                "tier": p_spec.tier,
                                "secondary_tier": p_spec.secondary_tier,
                                "mode": "warm",
                                "status": "ok" if (ver_ok is not False) else "verify_failed",
                                "execution_kind": call_res.execution_kind,
                                "impl_detail": call_res.impl_detail,
                                "median_s": el_s,
                                "min_s": el_s,
                                "max_s": el_s,
                                "capped": False,
                                "peak_working_mb": pw_mb,
                                "retained_rss_mb": ret_mb,
                                "verified": ver_ok,
                                "max_abs_err": max_abs,
                                "max_rel_err": max_rel,
                                "verify_message": ver_msg,
                                "guardrail_passed": gp_p_ok,
                                "guardrail_detail": gp_p_msg,
                                "metrics": extra_m,
                            }
                        )

                        # Cold open measurement for `storage.footprint_and_open` if requested
                        if p_op == "storage.footprint_and_open" and "cold" in modes and not adapter.in_memory_only:
                            key_pc = (bundle.name, sys_name, p_op, "cold")
                            if key_pc not in completed_map:
                                if not can_cold:
                                    _append_ckpt(
                                        {
                                            "dataset": bundle.name,
                                            "system": sys_name,
                                            "operation": p_op,
                                            "family": p_spec.family,
                                            "tier": p_spec.tier,
                                            "mode": "cold",
                                            "status": "skipped",
                                            "skip_reason": cold_reason,
                                            "execution_kind": call_res.execution_kind,
                                            "median_s": None,
                                            "min_s": None,
                                            "max_s": None,
                                            "peak_working_mb": 0.0,
                                            "verified": None,
                                        }
                                    )
                                else:
                                    cold_times: list[float] = []
                                    cold_bytes: list[int] = []
                                    for _ in range(max(1, config.cold_reps)):
                                        adapter.close()
                                        cold_ctrl.drop_caches()
                                        snap0 = cold_ctrl.snapshot_io(sys_store_dir, adapter.worker_pids())
                                        t_c0 = time.perf_counter()
                                        res_c = adapter.open_store(bundle, sys_store_dir)
                                        el_c = res_c.override_elapsed_s if res_c.override_elapsed_s is not None else (time.perf_counter() - t_c0)
                                        snap1 = cold_ctrl.snapshot_io(sys_store_dir, adapter.worker_pids())
                                        cold_times.append(el_c)
                                        db = cold_ctrl.diff_io_bytes(snap0, snap1)
                                        if db is not None:
                                            cold_bytes.append(db)
                                    med_c = float(np.median(cold_times))
                                    cm_extra = dict(extra_m)
                                    if cold_bytes:
                                        db_med = int(np.median(cold_bytes))
                                        cm_extra["cold_disk_bytes_read"] = db_med
                                        cm_extra["read_amplification"] = db_med / max(store_bytes_known, 1)
                                    _append_ckpt(
                                        {
                                            "dataset": bundle.name,
                                            "system": sys_name,
                                            "operation": p_op,
                                            "family": p_spec.family,
                                            "tier": p_spec.tier,
                                            "mode": "cold",
                                            "status": "ok",
                                            "execution_kind": call_res.execution_kind,
                                            "impl_detail": call_res.impl_detail,
                                            "median_s": med_c,
                                            "min_s": float(min(cold_times)),
                                            "max_s": float(max(cold_times)),
                                            "capped": False,
                                            "peak_working_mb": 0.0,
                                            "verified": ver_ok,
                                            "metrics": cm_extra,
                                        }
                                    )

                    # Step B: Execute non-lifecycle operations across requested modes (`warm`, `cold`)
                    for spec in exec_ops:
                        if spec.name in LIFECYCLE_STORAGE_OPS:
                            continue

                        op_modes = [m for m in modes if (m == "warm" or (m == "cold" and spec.supports_cold))]
                        for mode in op_modes:
                            key_op = (bundle.name, sys_name, spec.name, mode)
                            if config.resume and key_op in completed_map:
                                continue

                            if mode == "cold":
                                if adapter.in_memory_only:
                                    continue
                                if not can_cold:
                                    _append_ckpt(
                                        {
                                            "dataset": bundle.name,
                                            "system": sys_name,
                                            "operation": spec.name,
                                            "family": spec.family,
                                            "tier": spec.tier,
                                            "mode": "cold",
                                            "status": "skipped",
                                            "skip_reason": cold_reason,
                                            "execution_kind": "native",
                                            "median_s": None,
                                            "min_s": None,
                                            "max_s": None,
                                            "peak_working_mb": 0.0,
                                            "verified": None,
                                        }
                                    )
                                    continue

                            # Single-shot ops (`uncapped=True` or GPU or cold stream) run 1 timed rep without warmup
                            is_single_shot = spec.uncapped or spec.gpu_only or (mode == "cold" and spec.is_stream)
                            n_warmups = 0 if (mode == "cold" or is_single_shot) else max(0, config.warm_warmup)
                            n_timed = 1 if is_single_shot else (max(1, config.cold_reps) if mode == "cold" else max(1, config.warm_reps))

                            timed_s: list[float] = []
                            peak_mbs: list[float] = []
                            retained_mbs: list[float] = []
                            pool_after_bytes: list[int] = []
                            pool_delta_bytes: list[int] = []
                            cold_io_list: list[int] = []
                            capped = False
                            unsupported_msg: str | None = None
                            err_msg: str | None = None
                            first_result = None
                            first_params: dict[str, Any] = {}

                            op_pool_b0 = sscm_pool_arena_bytes() if sys_name.startswith("sscm-") else None
                            total_iters = n_warmups + n_timed
                            for it_idx in range(total_iters):
                                is_timed = it_idx >= n_warmups
                                rep_num = max(0, it_idx - n_warmups)
                                # Pair `cluster_raw` / `cluster_norm_hvg` and `perturbation_raw` / `perturbation_norm_hvg`
                                seed_salt = hash(spec.family) % 10_000
                                rep_seed = config.seed + rep_num * 997 + seed_salt

                                is_curation = spec.name.startswith("curation.") or spec.name == "storage.convert_h5ad"
                                use_watchdog = (is_curation and config.call_timeout_s > 0) or (
                                    not spec.uncapped and not spec.is_stream and not spec.gpu_only
                                )
                                eff_watchdog_s = (
                                    max(180.0, float(config.call_timeout_s) * 6.0)
                                    if is_curation
                                    else float(config.call_timeout_s)
                                )
                                stream_deadline = (
                                    config.call_timeout_s
                                    if ((spec.is_stream or spec.gpu_only or spec.name.startswith("de.wilcoxon_")) and config.call_timeout_s > 0)
                                    else None
                                )

                                prep_watchdog = None
                                try:
                                    adapter.prepare_call(spec.name, mode=mode)
                                    op_work = sys_store_dir / "_op_scratch" / spec.name.replace(".", "_")
                                    if op_work.exists():
                                        shutil.rmtree(op_work, ignore_errors=True)
                                    with CallWatchdog(
                                        eff_watchdog_s,
                                        enabled=(is_curation and config.call_timeout_s > 0),
                                        on_timeout=adapter.kill_workers_on_timeout,
                                    ) as prep_watchdog:
                                        params = _build_op_params(
                                            spec.name,
                                            bundle,
                                            rep_seed=rep_seed,
                                            work_dir=op_work,
                                            adapter=adapter,
                                            w4_cache=w4_cache,
                                        )
                                except UnsupportedOperationError as uexc:
                                    unsupported_msg = str(uexc)
                                    break
                                except CallTimeoutError:
                                    capped = True
                                    timed_s.append(eff_watchdog_s)
                                    peak_mbs.append(0.0)
                                    break
                                except MemoryError:
                                    err_msg = "out_of_memory"
                                    break
                                except Exception as exc:
                                    if prep_watchdog is not None and prep_watchdog.triggered:
                                        capped = True
                                        timed_s.append(eff_watchdog_s)
                                        peak_mbs.append(0.0)
                                        break
                                    err_msg = f"{type(exc).__name__}: {exc}"
                                    break

                                snap_before = None
                                if mode == "cold":
                                    cold_ctrl.drop_caches()
                                    reopen_s = adapter.reopen_for_cold()
                                    _ = reopen_s
                                    # Drop cache again in case reopen read metadata/file pages (`N4` fairness fix)
                                    cold_ctrl.drop_caches()
                                    snap_before = cold_ctrl.snapshot_io(sys_store_dir, adapter.worker_pids())

                                clean_gc(full=bundle.n_obs >= 5000)
                                p_arena_0 = sscm_pool_arena_bytes() if sys_name.startswith("sscm-") else None

                                try:
                                    with (
                                        PeakRSSMonitor(adapter.worker_pids()) as rss_mon,
                                        CallWatchdog(
                                            eff_watchdog_s,
                                            enabled=use_watchdog,
                                            on_timeout=adapter.kill_workers_on_timeout,
                                        ) as watchdog,
                                    ):
                                        t_call0 = time.perf_counter()
                                        res_call = adapter.run_operation(
                                            spec.name,
                                            bundle,
                                            params=params,
                                            pca_gram_dtype=config.pca_gram_dtype,
                                            deadline_s=stream_deadline,
                                        )
                                        wall_call = time.perf_counter() - t_call0
                                except UnsupportedOperationError as uexc:
                                    unsupported_msg = str(uexc)
                                    break
                                except CallTimeoutError:
                                    capped = True
                                    timed_s.append(eff_watchdog_s)
                                    peak_mbs.append(rss_mon.peak_working_mb(0))
                                    retained_mbs.append(rss_mon.retained_working_mb(0))
                                    break
                                except MemoryError:
                                    err_msg = "out_of_memory"
                                    break
                                except Exception as exc:
                                    if watchdog.triggered:
                                        capped = True
                                        timed_s.append(eff_watchdog_s)
                                        peak_mbs.append(rss_mon.peak_working_mb(0))
                                        retained_mbs.append(rss_mon.retained_working_mb(0))
                                        break
                                    err_msg = f"{type(exc).__name__}: {exc}"
                                    break

                                p_arena_1 = sscm_pool_arena_bytes() if sys_name.startswith("sscm-") else None

                                if mode == "cold" and snap_before is not None:
                                    snap_after = cold_ctrl.snapshot_io(sys_store_dir, adapter.worker_pids())
                                    diff_b = cold_ctrl.diff_io_bytes(snap_before, snap_after)
                                    if diff_b is not None and is_timed:
                                        cold_io_list.append(diff_b)

                                eff_s = res_call.override_elapsed_s if res_call.override_elapsed_s is not None else wall_call
                                out_obj = res_call.output

                                # Extrapolate stream throughput if stream stopped cleanly at `deadline_s`
                                if isinstance(out_obj, BatchStreamOutput) and out_obj.partial:
                                    capped = True
                                    eff_s = eff_s * (out_obj.total_batches / max(out_obj.completed_batches, 1))
                                elif isinstance(out_obj, SweepOutput) and out_obj.partial:
                                    capped = True
                                    eff_s = eff_s * (out_obj.total_groups / max(out_obj.completed_groups, 1))
                                elif isinstance(out_obj, FeatureBlocksOutput) and out_obj.partial:
                                    capped = True
                                    eff_s = eff_s * (out_obj.total_blocks / max(out_obj.completed_blocks, 1))
                                elif getattr(out_obj, "partial", False) and getattr(out_obj, "total_genes", 0) > 0:
                                    capped = True
                                    eff_s = eff_s * (out_obj.total_genes / max(out_obj.completed_genes, 1))

                                out_bytes = estimate_output_bytes(out_obj)
                                pw_call = rss_mon.peak_working_mb(out_bytes)
                                ret_call = rss_mon.retained_working_mb(out_bytes)

                                if is_timed or capped:
                                    if first_result is None:
                                        first_result = res_call
                                        first_params = params
                                    timed_s.append(float(eff_s))
                                    peak_mbs.append(float(pw_call))
                                    retained_mbs.append(float(ret_call))
                                    if p_arena_1 is not None:
                                        pool_after_bytes.append(int(p_arena_1))
                                        if p_arena_0 is not None:
                                            pool_delta_bytes.append(max(0, int(p_arena_1) - int(p_arena_0)))
                                    if capped:
                                        break
                                elif config.call_timeout_s > 0 and eff_s > config.call_timeout_s:
                                    # Per benchmark-reference.md: if untimed warmup passes cap, run 1 timed run next
                                    pass

                            if unsupported_msg is not None:
                                _append_ckpt(
                                    {
                                        "dataset": bundle.name,
                                        "system": sys_name,
                                        "operation": spec.name,
                                        "family": spec.family,
                                        "tier": spec.tier,
                                        "mode": mode,
                                        "status": "unsupported",
                                        "skip_reason": unsupported_msg,
                                        "execution_kind": "unsupported",
                                        "median_s": None,
                                        "min_s": None,
                                        "max_s": None,
                                        "peak_working_mb": 0.0,
                                        "verified": None,
                                    }
                                )
                                continue

                            if err_msg is not None:
                                _append_ckpt(
                                    {
                                        "dataset": bundle.name,
                                        "system": sys_name,
                                        "operation": spec.name,
                                        "family": spec.family,
                                        "tier": spec.tier,
                                        "mode": mode,
                                        "status": "oom" if err_msg == "out_of_memory" else "error",
                                        "error": err_msg,
                                        "execution_kind": "native",
                                        "median_s": None,
                                        "min_s": None,
                                        "max_s": None,
                                        "peak_working_mb": float(max(peak_mbs)) if peak_mbs else 0.0,
                                        "verified": False,
                                    }
                                )
                                continue

                            med_s = float(np.median(timed_s))
                            min_s = float(min(timed_s))
                            max_s = float(max(timed_s))
                            pw_max = float(max(peak_mbs)) if peak_mbs else 0.0
                            ret_max = float(max(retained_mbs)) if retained_mbs else 0.0

                            extra_op: dict[str, Any] = {}
                            if pool_after_bytes:
                                max_pa = max(pool_after_bytes)
                                extra_op["sscm_pool_arena_mb"] = max_pa / (1024.0 * 1024.0)
                                if op_pool_b0 is not None:
                                    extra_op["sscm_pool_arena_delta_mb"] = max(0, max_pa - op_pool_b0) / (1024.0 * 1024.0)
                                elif pool_delta_bytes:
                                    extra_op["sscm_pool_arena_delta_mb"] = max(pool_delta_bytes) / (1024.0 * 1024.0)
                            ver_ok_op: bool | None = None
                            ma_op = 0.0
                            mr_op = 0.0
                            vmsg_op = ""
                            exec_kind_op = "native"
                            impl_op = ""

                            if first_result is not None:
                                exec_kind_op = first_result.execution_kind
                                impl_op = first_result.impl_detail
                                extra_op.update(first_result.extra_metrics)
                                extra_op.update(_extract_op_extra_metrics(spec.name, first_result.output))
                                if oracle is not None:
                                    vr = oracle.verify(
                                        spec.name,
                                        first_result.output,
                                        params=first_params,
                                        holds_norm32=adapter.holds_materialized_norm32,
                                    )
                                    ver_ok_op = vr.verified
                                    ma_op = vr.max_abs_err
                                    mr_op = vr.max_rel_err
                                    vmsg_op = vr.message
                                    extra_op.update(vr.metrics)

                                # Clean up curation output files now that verification completed
                                if isinstance(first_result.output, CurationOutput):
                                    shutil.rmtree(first_result.output.out_path.parent, ignore_errors=True)

                            if cold_io_list:
                                db_med = int(np.median(cold_io_list))
                                extra_op["cold_disk_bytes_read"] = db_med
                                extra_op["read_amplification"] = db_med / max(store_bytes_known, 1)

                            if (spec.name.startswith("curation.") or spec.name == "storage.convert_h5ad") and med_s > 0:
                                out_nnz = int(extra_op.get("out_nnz", bundle.nnz))
                                extra_op["nnz_per_s"] = out_nnz / med_s

                            gp_ok, gp_msg = evaluate_guardrails(
                                spec,
                                sys_name=sys_name,
                                mode=mode,
                                n_obs=bundle.n_obs,
                                median_s=med_s,
                                peak_working_mb=pw_max,
                                retained_rss_mb=ret_max,
                                extra_metrics=extra_op,
                            )

                            status_str = "capped" if capped else ("verify_failed" if ver_ok_op is False else "ok")
                            _append_ckpt(
                                {
                                    "dataset": bundle.name,
                                    "system": sys_name,
                                    "operation": spec.name,
                                    "family": spec.family,
                                    "tier": spec.tier,
                                    "secondary_tier": spec.secondary_tier,
                                    "mode": mode,
                                    "status": status_str,
                                    "execution_kind": exec_kind_op,
                                    "impl_detail": impl_op,
                                    "median_s": med_s,
                                    "min_s": min_s,
                                    "max_s": max_s,
                                    "capped": capped,
                                    "peak_working_mb": pw_max,
                                    "retained_rss_mb": ret_max,
                                    "verified": ver_ok_op,
                                    "max_abs_err": ma_op,
                                    "max_rel_err": mr_op,
                                    "verify_message": vmsg_op,
                                    "guardrail_passed": gp_ok,
                                    "guardrail_detail": gp_msg,
                                    "metrics": extra_op,
                                }
                            )
                finally:
                    adapter.close()
                    clean_gc(full=True)
                    if config.cleanup_stores and sys_store_dir.exists():
                        shutil.rmtree(sys_store_dir, ignore_errors=True)
    finally:
        if tmp_ctx is not None:
            tmp_ctx.cleanup()

    # Post-process records: compute `ratio_to_csr_mem`, subset proportionality ratios, and orientation symmetry!
    records = list(completed_map.values())
    _enrich_cross_and_within_ratios(records)

    payload: dict[str, Any] = {
        "schema_version": "1.0.0",
        "hardware": collect_hardware_metadata(),
        "config": {
            "systems": sys_names,
            "tiers": config.tiers,
            "ops": config.ops,
            "preset": config.preset,
            "modes": modes,
            "threads": config.threads,
            "warm_warmup": config.warm_warmup,
            "warm_reps": config.warm_reps,
            "cold_reps": config.cold_reps,
            "call_timeout_s": config.call_timeout_s,
            "pca_gram_dtype": config.pca_gram_dtype,
            "verify": config.verify,
            "seed": config.seed,
        },
        "datasets": datasets_meta,
        "system_statuses": system_statuses,
        "archival_containers": archival_meta,
        "records": records,
    }
    if config.output_json is not None:
        config.output_json.parent.mkdir(parents=True, exist_ok=True)
        config.output_json.write_text(json.dumps(payload, indent=2, default=_json_default) + "\n", encoding="utf-8")
    return payload


def _enrich_cross_and_within_ratios(records: list[dict[str, Any]]) -> None:
    by_key = {(r["dataset"], r["system"], r["operation"], r["mode"]): r for r in records}

    # 1. Ratio to `csr-mem` yardstick (`median_s / csr_mem_median_s`)
    for r in records:
        if r.get("median_s") is None:
            r["ratio_to_csr_mem"] = None
            continue
        base_r = by_key.get((r["dataset"], "csr-mem", r["operation"], "warm"))
        if base_r is not None and base_r.get("median_s") and base_r["median_s"] > 0:
            r["ratio_to_csr_mem"] = float(r["median_s"]) / float(base_r["median_s"])
        else:
            r["ratio_to_csr_mem"] = None

    # 2. Within-system diagnostic ratios (subset proportionality & right/left SpMM orientation symmetry)
    prop_pairs = (
        ("stats.subset_0p1pct_raw", "stats.full_qc_raw", "subset_vs_full_time_ratio"),
        ("stats.subset_0p1pct_norm", "stats.full_mean_var_norm", "subset_vs_full_time_ratio"),
        ("stats.subset_cluster_norm", "stats.full_mean_var_norm", "subset_vs_full_time_ratio"),
        ("linalg.spmm_left_subset_0p1pct", "linalg.spmm_left_all_64", "subset_vs_full_time_ratio"),
        ("linalg.spmm_left_subset_cluster", "linalg.spmm_left_all_64", "subset_vs_full_time_ratio"),
        ("linalg.spmm_left_all_192", "linalg.spmm_left_all_64", "wide_192_over_64_ratio"),
        ("linalg.spmm_right_all_64", "linalg.spmm_left_all_64", "right_over_left_symmetry_ratio"),
        ("linalg.spmm_right_all_64", "transforms.raw_spmm_64", "norm_over_raw_spmm_ratio"),
    )
    for r in records:
        if r["mode"] != "warm" or r.get("median_s") is None:
            continue
        for num_op, den_op, metric_key in prop_pairs:
            if r["operation"] == num_op:
                den_r = by_key.get((r["dataset"], r["system"], den_op, "warm"))
                if den_r is not None and den_r.get("median_s") and den_r["median_s"] > 0:
                    r.setdefault("metrics", {})[metric_key] = float(r["median_s"]) / float(den_r["median_s"])
                if num_op == "linalg.spmm_right_all_64" and den_r is not None and den_r.get("median_s"):
                    den_r.setdefault("metrics", {})[metric_key] = float(r["median_s"]) / float(den_r["median_s"])
