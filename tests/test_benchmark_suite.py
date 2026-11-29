"""End-to-end verification tests for `sscm_bench` (`benchmarks/sscm_bench/`)."""

from __future__ import annotations

import json
import sys
from pathlib import Path

import anndata as ad
import numpy as np
import pandas as pd
import pytest
import scipy.sparse as sp

# Ensure `sscm/benchmarks` is importable even when running `pytest` without setting `PYTHONPATH=benchmarks`
_BENCH_DIR = Path(__file__).resolve().parent.parent / "benchmarks"
if str(_BENCH_DIR) not in sys.path:
    sys.path.insert(0, str(_BENCH_DIR))

from sscm_bench.adapters import ALL_SYSTEM_NAMES, BPCellsAdapter, probe_all_systems, resolve_systems  # noqa: E402
from sscm_bench.cli import main as bench_cli_main  # noqa: E402
from sscm_bench.csr_gather import gather_csr_rows, has_compiled_csr_gather  # noqa: E402
from sscm_bench.data import DatasetBundle, make_mini_bundle, make_sorted_bundle, prepare_dataset_bundle  # noqa: E402
from sscm_bench.entropy import compute_entropy_floor, measure_archival_containers  # noqa: E402
from sscm_bench.measure import PeakRSSMonitor  # noqa: E402
from sscm_bench.registry import FAMILIES, OPERATIONS, SUITE_PRESETS, filter_operations  # noqa: E402
from sscm_bench.report import compile_summary  # noqa: E402
from sscm_bench.runner import BenchmarkConfig, evaluate_guardrails, run_benchmark  # noqa: E402

EXPECTED_80_OPERATIONS = {
    # storage
    "storage.ingest_chunks",
    "storage.footprint_and_open",
    "storage.materialize_normalized",
    "storage.convert_h5ad",
    # batch
    "batch.epoch_hvg_256",
    "batch.epoch_all_4096",
    "batch.perturbation_sets",
    "batch.paired_multimodal",
    "batch.tokens_256",
    # subset
    "subset.sample_block",
    "subset.cluster_raw",
    "subset.cluster_norm_hvg",
    "subset.perturbation_raw",
    "subset.perturbation_norm_hvg",
    "subset.random_4096",
    "subset.random_1000",
    "subset.random_10k_norm_hvg",
    "subset.all_perturbations_sweep",
    "subset.all_obs_norm_hvg",
    # gpu_loader & gpu_train
    "gpu_loader.dense_hvg_256",
    "gpu_loader.dense_hvg_4096",
    "gpu_loader.dense_hvg_4096_stream",
    "gpu_loader.dense_all_4096",
    "gpu_loader.perturbation_sets",
    "gpu_loader.sparse_csr_4096",
    "gpu_loader.tokens_4096",
    "gpu_train.count_vae_epoch",
    "gpu_train.token_transformer",
    # curation
    "curation.shuffle_subset_80pct",
    "curation.concat_8_shards_union",
    "curation.sort_by_condition",
    "curation.view_and_compact_hvg",
    # stats
    "stats.subset_0p1pct_raw",
    "stats.subset_0p1pct_norm",
    "stats.subset_cluster_norm",
    "stats.grouped_all_perturbations",
    "stats.full_qc_raw",
    "stats.full_mean_var_norm",
    "stats.grouped_clusters",
    "stats.grouped_pseudobulk_sum",
    "stats.grouped_markers_64",
    "stats.grouped_cluster_medians",
    # linalg
    "linalg.spmm_right_all_64",
    "linalg.spmm_left_all_64",
    "linalg.spmm_left_all_192",
    "linalg.spmm_left_subset_0p1pct",
    "linalg.spmm_left_subset_cluster",
    "linalg.pca_hvg_50",
    "linalg.pca_wide_150",
    "linalg.pathway_scores_512",
    "linalg.feature_rollup_sparse",
    "linalg.spatial_morans_i",
    "linalg.spmm_left_hvg_64",
    "linalg.overlapping_group_spgemm",
    "linalg.graph_minkowski_p3",
    # transforms
    "transforms.raw_spmm_64",
    "transforms.tfidf_spmm_64",
    "transforms.tfidf_pca_50",
    "transforms.tfidf_lsi_wide_50",
    "transforms.clr_cell_spmm_64",
    "transforms.clr_feature_spmm_64",
    "transforms.control_subtract_pert_means",
    "transforms.control_subtract_spmm_64",
    "transforms.control_subtract_batch_hvg",
    "transforms.zscore_spmm_64",
    "transforms.zscore_batch_hvg",
    # de
    "de.wilcoxon_cluster_vs_rest",
    "de.wilcoxon_pert_vs_control",
    "de.wilcoxon_pert_vs_rest",
    "de.combinatorial_bitmask_2gene",
    "de.sparse_hist_split_256",
    "de.hurdle_mast_ols",
    "de.nb_irls_weighted_step",
    # feature_read
    "feature_read.single_high",
    "feature_read.single_med",
    "feature_read.single_low",
    "feature_read.markers_64_dense_norm",
    "feature_read.markers_64_sparse_raw",
    # diagnostic
    "diagnostic.random_1pct_rows",
    "diagnostic.all_features_blocks_256",
}


def test_registry_completeness_filtering_and_cli_listings(capsys: pytest.CaptureFixture[str]) -> None:
    assert set(OPERATIONS.keys()) == EXPECTED_80_OPERATIONS
    for name, spec in OPERATIONS.items():
        assert "." in name
        assert spec.family in FAMILIES
    for preset_ops in SUITE_PRESETS.values():
        assert set(preset_ops).issubset(EXPECTED_80_OPERATIONS)

    # Glob & tier filtering
    batch_and_pca = filter_operations(ops="batch.*,linalg.pca_hvg_50")
    assert [s.name for s in batch_and_pca] == [
        "batch.epoch_hvg_256",
        "batch.epoch_all_4096",
        "batch.perturbation_sets",
        "batch.paired_multimodal",
        "batch.tokens_256",
        "linalg.pca_hvg_50",
    ]
    diag_only = filter_operations(tiers="diagnostic")
    assert {s.name for s in diag_only} == {"diagnostic.random_1pct_rows", "diagnostic.all_features_blocks_256"}

    # ATAC skips dense_all_4096 on GPU
    atac_gpu = {s.name for s in filter_operations(ops="gpu_loader.*", modality="atac")}
    assert "gpu_loader.dense_all_4096" not in atac_gpu
    assert "gpu_loader.tokens_4096" in atac_gpu

    with pytest.raises(ValueError, match="matched 0 registered operations"):
        filter_operations(ops="B1")  # Legacy cryptic code must fail cleanly

    # System resolution & CLI list commands
    assert set(ALL_SYSTEM_NAMES) == {
        "sscm-h5ad",
        "sscm-zarr",
        "csr-mem",
        "csr-gather",
        "csr-h5ad",
        "csr-zarr",
        "csc-mem",
        "csc-h5ad",
        "csc-zarr",
        "bpcells-cell",
        "bpcells-feature",
        "bpcells-cell-h5",
        "bpcells-feature-h5",
    }
    assert resolve_systems("sscm-*,csr-mem") == ["sscm-h5ad", "sscm-zarr", "csr-mem"]

    assert bench_cli_main(["list-ops", "--tiers", "A,B", "--no-gpu"]) == 0
    out_ops = capsys.readouterr().out
    assert "batch.epoch_hvg_256" in out_ops
    assert "linalg.pca_hvg_50" in out_ops

    assert bench_cli_main(["list-systems"]) == 0
    out_sys = capsys.readouterr().out
    assert "sscm-h5ad" in out_sys
    assert "bpcells-cell-h5" in out_sys


def test_make_mini_prepare_data_and_entropy_floor_invariants(tmp_path: Path) -> None:
    mini_dir = tmp_path / "mini_screen"
    assert bench_cli_main(["make-mini", "--out", str(mini_dir), "--modality", "screen", "--n-obs", "240", "--n-vars", "120"]) == 0

    bundle = DatasetBundle.load(mini_dir)
    assert bundle.n_obs == 240
    assert bundle.n_vars == 120
    assert bundle.has_perturbations is True
    assert bundle.has_donor_celltype is True

    ef = compute_entropy_floor(bundle.load_csr(), threads=2)
    assert ef["column_enumerative_two_part"] >= ef["column_shannon_entropy"] > 0.0
    assert ef["sparsity_uniform_band_two_part"] > 0.0
    assert ef["cluster_dp_band_two_part"] > 0.0
    assert ef["stratified_enumerative_best"] == pytest.approx(
        min(ef["sparsity_uniform_band_two_part"], ef["cluster_dp_band_two_part"]) + 1.0 / max(bundle.nnz, 1)
    )
    l0 = ef["level_0_global"]
    l1 = ef["level_1_per_feature"]
    l2 = ef["level_2_feature_plus_depth"]
    assert l0 >= l1 >= l2 > 0.0, f"Expected level_0 >= level_1 >= level_2 > 0, got {l0}, {l1}, {l2}"

    # Verify CLI `entropy` command + archival container builders (sscm, uncompressed, gzip4, lzf, zstd, zstd22, lzma9e)
    ent_json = tmp_path / "entropy_out.json"
    assert bench_cli_main(["entropy", str(mini_dir), "--out", str(ent_json), "--threads", "2"]) == 0
    ent_data = json.loads(ent_json.read_text(encoding="utf-8"))
    cont = ent_data["containers"]
    for req_key in (
        "sscm-h5ad",
        "sscm-zarr",
        "csr-h5ad",
        "csr-h5ad-gzip4",
        "csr-h5ad-lzf",
        "csr-zarr",
        "csr-zarr-zstd",
        "csr-byteshuffle-zstd22",
        "csc-byteshuffle-zstd22",
        "csr-lzma-9e",
        "csc-lzma-9e",
    ):
        assert req_key in cont
        assert cont[req_key]["bytes"] > 0
        assert cont[req_key]["bits_per_nnz"] > 0.0
        assert cont[req_key]["ratio_to_level2_floor"] > 0.0
    # Uncompressed Zarr must be larger than Blosc-Zstd Zarr on non-trivial counts
    assert cont["csr-zarr"]["bytes"] > cont["csr-zarr-zstd"]["bytes"]

    # Also test `prepare-data` from an `.h5ad` file
    src_h5 = tmp_path / "custom_input.h5ad"
    csr_in = bundle.load_csr()
    obs_in = pd.DataFrame(
        {
            "donor": [f"d{i % 3}" for i in range(bundle.n_obs)],
            "cell_type": [f"ct{i % 4}" for i in range(bundle.n_obs)],
            "pert": ["control" if i < 30 else f"p{i % 6}" for i in range(bundle.n_obs)],
        },
        index=[f"cell_{i}" for i in range(bundle.n_obs)],
    )
    var_in = pd.DataFrame(index=[f"MT-g{j}" if j < 3 else f"g{j}" for j in range(bundle.n_vars)])
    ad.AnnData(X=csr_in, obs=obs_in, var=var_in).write_h5ad(src_h5)

    prep_dir = tmp_path / "prepped_bundle"
    rc = bench_cli_main(
        [
            "prepare-data",
            "--input",
            str(src_h5),
            "--out",
            str(prep_dir),
            "--modality",
            "screen",
            "--sample-col",
            "donor",
            "--cluster-col",
            "cell_type",
            "--perturbation-col",
            "pert",
            "--control-label",
            "control",
            "--donor-col",
            "donor",
        ]
    )
    assert rc == 0
    b_prep = DatasetBundle.load(prep_dir)
    assert b_prep.n_obs == 240 and b_prep.n_vars == 120
    assert len(b_prep.mt_indices) == 3
    assert b_prep.has_perturbations and b_prep.has_donor_celltype


def test_compiled_c_csr_gather_kernel() -> None:
    assert has_compiled_csr_gather()
    rng = np.random.default_rng(19)
    X = sp.random(180, 90, density=0.22, format="csr", random_state=rng, dtype=np.float32)
    X.sort_indices()
    rows = np.array([179, 0, 44, 12, 44, 88], dtype=np.int64)
    cols = np.array([1, 15, 42, 89], dtype=np.int64)
    np.testing.assert_array_equal(gather_csr_rows(X, rows, threads=4).toarray(), X[rows].toarray())
    np.testing.assert_array_equal(gather_csr_rows(X, rows, cols=cols, threads=4).toarray(), X[rows][:, cols].toarray())


def test_end_to_end_all_python_systems_all_ops_verify_resume_and_summarize(tmp_path: Path) -> None:
    """Run all 9 Python adapters across all 52 ops (43 CPU executed + 9 GPU cleanly handled) on 240 x 120."""
    mini_dir = tmp_path / "mini_240x120"
    make_mini_bundle(mini_dir, modality="screen", n_obs=240, n_vars=120, seed=2026)

    python_systems = [
        "sscm-h5ad",
        "sscm-zarr",
        "csr-mem",
        "csr-gather",
        "csr-h5ad",
        "csr-zarr",
        "csc-mem",
        "csc-h5ad",
        "csc-zarr",
    ]
    out_json = tmp_path / "e2e_results.json"

    cfg = BenchmarkConfig(
        dataset_paths=[mini_dir],
        systems=python_systems,
        tiers="all",
        modes="warm",
        threads=2,
        warm_warmup=0,
        warm_reps=1,
        call_timeout_s=30.0,
        pca_gram_dtype="float64",
        verify=True,
        include_gpu=False,
        include_archival_sizes=True,
        output_json=out_json,
        seed=2026,
    )
    payload = run_benchmark(cfg)
    recs = payload["records"]
    assert len(recs) > 0

    # Zero failures or verification errors allowed across the entire matrix!
    bad = [r for r in recs if r["status"] in ("verify_failed", "error", "oom")]
    assert bad == [], f"Unexpected benchmark failures: {bad[:3]}"

    # Every full-featured Python system (8 systems excluding companion `csr-gather`) must pass all 71 CPU ops with `verified == True`!
    full_systems = [s for s in python_systems if s != "csr-gather"]
    for sys_name in full_systems:
        ok_sys = [r for r in recs if r["system"] == sys_name and r["status"] == "ok"]
        assert len(ok_sys) == 71, f"Expected 71 ok CPU ops for {sys_name}, got {len(ok_sys)}"
        assert all(r["verified"] is True for r in ok_sys), f"Unverified op in {sys_name}"

    # `csr-gather` must pass storage_lifecycle(3) + batch(5) + subset(10) + transforms.*_batch_hvg(2) + diagnostic.random_1pct_rows(1) = 21 ops
    gather_ok = [r for r in recs if r["system"] == "csr-gather" and r["status"] == "ok"]
    assert len(gather_ok) == 21
    assert all(r["verified"] is True for r in gather_ok)

    # Check derived ratios, native C11 SpGEMM/Moran's I execution_kind, memory telemetry, and guardrails!
    by_key = {(r["system"], r["operation"]): r for r in recs if r["mode"] == "warm"}
    for sscm_sys in ("sscm-h5ad", "sscm-zarr"):
        assert by_key[(sscm_sys, "linalg.feature_rollup_sparse")]["execution_kind"] == "native"
        assert by_key[(sscm_sys, "linalg.spatial_morans_i")]["execution_kind"] == "native"
        assert by_key[(sscm_sys, "linalg.graph_minkowski_p3")]["guardrail_passed"] is True
        assert by_key[(sscm_sys, "storage.footprint_and_open")]["guardrail_passed"] is True
        assert by_key[(sscm_sys, "storage.footprint_and_open")]["metrics"]["sscm_c_heap_bytes"] == 0
        assert by_key[(sscm_sys, "curation.view_and_compact_hvg")]["guardrail_passed"] is True
        assert by_key[(sscm_sys, "de.wilcoxon_cluster_vs_rest")]["guardrail_passed"] is True
        assert "retained_rss_mb" in by_key[(sscm_sys, "linalg.spmm_left_all_192")]
    for sys_name in ("sscm-h5ad", "sscm-zarr", "csr-h5ad", "csc-h5ad"):
        assert by_key[(sys_name, "batch.epoch_hvg_256")]["ratio_to_csr_mem"] > 0.0
        assert by_key[(sys_name, "stats.subset_0p1pct_norm")]["metrics"]["subset_vs_full_time_ratio"] > 0.0
        assert by_key[(sys_name, "linalg.spmm_left_all_192")]["metrics"]["wide_192_over_64_ratio"] > 0.0
        assert by_key[(sys_name, "linalg.spmm_right_all_64")]["metrics"]["right_over_left_symmetry_ratio"] > 0.0
        assert by_key[(sys_name, "linalg.spmm_right_all_64")]["metrics"]["norm_over_raw_spmm_ratio"] > 0.0
        assert by_key[(sys_name, "linalg.pca_hvg_50")]["metrics"]["subspace_min_cosine"] >= 0.999
        assert by_key[(sys_name, "linalg.pca_wide_150")]["metrics"]["subspace_min_cosine"] >= 0.999
        assert by_key[(sys_name, "transforms.tfidf_pca_50")]["metrics"]["subspace_min_cosine"] >= 0.999
    for sscm_sys in ("sscm-h5ad", "sscm-zarr"):
        assert by_key[(sscm_sys, "linalg.feature_rollup_sparse")]["execution_kind"] == "native"
        assert by_key[(sscm_sys, "linalg.spatial_morans_i")]["execution_kind"] == "native"

    # Also test matched `float32` PCA gram_dtype on `sscm-h5ad` and `csr-mem`
    f32_json = tmp_path / "pca_f32.json"
    res_f32 = run_benchmark(
        BenchmarkConfig(
            dataset_paths=[mini_dir],
            systems=["csr-mem", "sscm-h5ad"],
            ops="linalg.pca_hvg_50",
            warm_warmup=0,
            warm_reps=1,
            pca_gram_dtype="float32",
            verify=True,
            output_json=f32_json,
        )
    )
    for r in res_f32["records"]:
        if r["operation"] == "linalg.pca_hvg_50":
            assert r["status"] == "ok" and r["verified"] is True
            assert r["metrics"]["gram_dtype_used"] == "float32"

    # Test `--resume` checkpoint reuse (completes instantaneously without re-running completed keys)
    cfg_resume = BenchmarkConfig(
        dataset_paths=[mini_dir],
        systems=["csr-mem", "sscm-h5ad"],
        ops="batch.epoch_hvg_256",
        warm_warmup=0,
        warm_reps=1,
        verify=True,
        output_json=out_json,
        resume=True,
    )
    resumed = run_benchmark(cfg_resume)
    assert len(resumed["records"]) == len(recs)

    # Test `summarize` CLI compiling Markdown + CSV reports
    out_md = tmp_path / "summary.md"
    out_csv = tmp_path / "summary.csv"
    assert bench_cli_main(["summarize", str(out_json), "--out-md", str(out_md), "--out-csv", str(out_csv)]) == 0
    md_text = out_md.read_text(encoding="utf-8")
    assert "Tier A — Decisive CPU/Disk Operations" in md_text
    assert "Tier B — Tie-Breakers" in md_text
    assert "Tier C — Guardrails" in md_text
    assert "Diagnostic Operations" in md_text
    assert "csr-zarr-zstd" in md_text
    assert out_csv.is_file() and len(out_csv.read_text(encoding="utf-8").splitlines()) > 100


def test_bpcells_graceful_skip_strict_flag_and_mock_ipc_bridge(tmp_path: Path) -> None:
    mini_dir = tmp_path / "mini_bp"
    bundle = make_mini_bundle(mini_dir, modality="atlas", n_obs=60, n_vars=32, seed=99)

    probed = {str(r["name"]): r for r in probe_all_systems()}
    bp_avail = bool(probed["bpcells-cell"]["available"])

    if not bp_avail:
        # 1. Without `--strict-systems`, unavailable BPCells records clean `"skipped"` rows
        res_skip = run_benchmark(
            BenchmarkConfig(
                dataset_paths=[mini_dir],
                systems=["bpcells-cell", "bpcells-feature-h5"],
                ops="storage.footprint_and_open,stats.full_mean_var_norm",
                warm_warmup=0,
                warm_reps=1,
                strict_systems=False,
                output_json=tmp_path / "bp_skip.json",
            )
        )
        assert all(r["status"] == "skipped" and "unavailable" in r["skip_reason"] for r in res_skip["records"])

        # 2. With `--strict-systems`, unavailable BPCells raises RuntimeError immediately
        with pytest.raises(RuntimeError, match="unavailable"):
            run_benchmark(
                BenchmarkConfig(
                    dataset_paths=[mini_dir],
                    systems=["bpcells-cell"],
                    ops="stats.full_mean_var_norm",
                    strict_systems=True,
                    output_json=tmp_path / "bp_strict.json",
                )
            )

    # 3. Test `BPCellsWorkerBridge` + `BPCellsAdapter` JSON-line stdin/stdout + binary scratch file + child RSS protocol
    #    using a lightweight Python mock worker subprocess (runs on every OS even without R installed!).
    mock_worker = tmp_path / "mock_bpcells_worker.py"
    mock_worker.write_text(
        """
import json, os, pathlib, sys
import numpy as np

shm = pathlib.Path(sys.argv[1])
tokens = {}

def rd(spec):
    dt = {"i32": np.int32, "f32": np.float32, "f64": np.float64}[spec["dtype"]]
    arr = np.frombuffer(pathlib.Path(spec["file"]).read_bytes(), dtype=dt).copy()
    sh = tuple(spec["shape"])
    return arr.reshape(sh, order="F") if len(sh) == 2 else arr

def wr(name, arr, dtype="f64"):
    a = np.asfortranarray(arr, dtype=np.int32 if dtype == "i32" else np.float64)
    f = shm / f"{name}.bin"
    f.write_bytes(a.tobytes(order="F"))
    return {"file": str(f), "dtype": dtype, "shape": list(a.shape), "order": "F"}

state = {}
for line in sys.stdin:
    msg = json.loads(line)
    cmd = msg["cmd"]
    if cmd == "quit":
        break
    if cmd == "ping":
        ans = {"ok": True, "pid": os.getpid(), "threads": 1, "bpcells": "mock-0.3", "r": "mock"}
    elif cmd in ("threads", "ctx"):
        if cmd == "ctx":
            state["sf"] = rd(msg["sf"])
        ans = {"ok": True}
    elif cmd == "stage_source":
        ip, idx, dat = rd(msg["indptr"]), rd(msg["indices"]), rd(msg["data"])
        N, G = int(msg["n_obs"]), int(msg["n_vars"])
        mat = np.zeros((N, G), dtype=np.float64)
        for r in range(N):
            mat[r, idx[ip[r]:ip[r+1]]] = dat[ip[r]:ip[r+1]]
        state["raw"] = mat
        ans = {"ok": True}
    elif cmd == "prepare":
        tokens[msg["token"]] = (msg["op"], msg["args"])
        ans = {"ok": True}
    elif cmd == "run":
        op, a = tokens[msg["token"]]
        if op == "write":
            p = pathlib.Path(a["dst"])
            p.mkdir(parents=True, exist_ok=True)
            np.save(p / "mat.npy", state["raw"])
            tokens[msg["token"]] = (op, a, {})
        elif op == "open":
            p = pathlib.Path(a["path"])
            raw = np.load(p / "mat.npy")
            state["nrm"] = np.log1p(raw / (state["sf"][:, None] / 1e4))
            tokens[msg["token"]] = (op, a, {})
        elif op == "scan_norm":
            nrm = state["nrm"]
            tokens[msg["token"]] = (op, a, {"mean": nrm.mean(axis=0), "var": nrm.var(axis=0)})
        ans = {"ok": True, "elapsed": 0.0025, "cpu": 0.0020, "path": f"mock:{op}", "partial": False}
    elif cmd == "fetch":
        op, a, res = tokens[msg["token"]]
        outs = {k: wr(k, v) for k, v in res.items()}
        ans = {"ok": True, "outputs": outs if outs else []}
    elif cmd == "release":
        tokens.pop(msg["token"], None)
        ans = {"ok": True}
    sys.stdout.write(json.dumps(ans) + "\\n")
    sys.stdout.flush()
""",
        encoding="utf-8",
    )

    adp = BPCellsAdapter("bpcells-cell", worker_cmd=[sys.executable, str(mock_worker)])
    try:
        st_dir = tmp_path / "bp_mock_store"
        r_ing = adp.ingest_chunks(bundle, st_dir)
        assert r_ing.output.raw_bytes > 0
        assert len(adp.worker_pids()) == 1

        with PeakRSSMonitor(adp.worker_pids()) as mon:
            r_open = adp.open_store(bundle, st_dir)
            r_mv = adp.run_operation("stats.full_mean_var_norm", bundle, params={})
        assert mon.baseline_bytes > 0
        assert r_open.override_elapsed_s == pytest.approx(0.0025)
        assert r_mv.override_elapsed_s == pytest.approx(0.0025)

        from sscm_bench.oracle import ReferenceOracle

        vr = ReferenceOracle(bundle).verify("stats.full_mean_var_norm", r_mv.output, params={}, holds_norm32=False)
        assert vr.verified is True
    finally:
        adp.close()


def test_condition_sorted_bundle_and_sparsebench_schema_compat(tmp_path: Path) -> None:
    """Verify `make_sorted_bundle` / `prepare-data --sort-by` and `sparse-bench` GCS schema compatibility."""
    shuf_dir = tmp_path / "shuf_screen"
    b_shuf = make_mini_bundle(shuf_dir, modality="screen", n_obs=180, n_vars=80, seed=77)
    shuf_runs = 1 + int(np.count_nonzero(np.diff(b_shuf.perturbation)))
    n_present = len(np.unique(b_shuf.perturbation))
    assert shuf_runs > n_present  # shuffled has scattered perturbation labels

    sort_dir = tmp_path / "sorted_screen"
    assert (
        bench_cli_main(
            [
                "prepare-data",
                "--input",
                str(shuf_dir),
                "--out",
                str(sort_dir),
                "--sort-by",
                "perturbation",
                "--name",
                "mini_sorted",
            ]
        )
        == 0
    )
    b_sort = DatasetBundle.load(sort_dir)
    assert b_sort.name == "mini_sorted"
    assert b_sort.meta["sorted_by"] == "perturbation"
    assert b_sort.meta["shuffled"] is False
    sort_runs = 1 + int(np.count_nonzero(np.diff(b_sort.perturbation)))
    assert sort_runs == n_present  # contiguous blocks per perturbation!
    assert b_sort.nnz == b_shuf.nnz

    # Run condition-coupled ops on `b_sort` across `sscm-h5ad` and `csr-mem` with oracle verification
    res_s = run_benchmark(
        BenchmarkConfig(
            dataset_paths=[sort_dir],
            systems=["csr-mem", "sscm-h5ad"],
            ops="subset.perturbation_raw,subset.perturbation_norm_hvg,stats.grouped_all_perturbations,de.wilcoxon_pert_vs_control",
            warm_warmup=0,
            warm_reps=1,
            verify=True,
            output_json=tmp_path / "sorted_run.json",
        )
    )
    assert all(r["status"] == "ok" and r["verified"] is True for r in res_s["records"])

    # Also synthesize a `sparse-bench` GCS-schema bundle (`shape`, `roles`, `labels`, `float32` `X.data.npy`, no `gene_sets.npz`)
    sb_dir = tmp_path / "gwps" / "quick-shuffled-1"
    sb_dir.mkdir(parents=True)
    csr = b_shuf.load_csr()
    np.save(sb_dir / "X.indptr.npy", csr.indptr.astype(np.int64))
    np.save(sb_dir / "X.indices.npy", csr.indices.astype(np.int32))
    np.save(sb_dir / "X.data.npy", csr.data.astype(np.float32))  # float32 integer counts!
    np.savez(
        sb_dir / "inputs.npz",
        size_factors=b_shuf.size_factors,
        hvg=b_shuf.hvg_indices,
        markers=b_shuf.marker_indices,
        mt_genes=b_shuf.mt_indices,
        single_genes=np.array([b_shuf.single_high_col, b_shuf.single_med_col, b_shuf.single_low_col], dtype=np.int64),
        gene_nnz=np.asarray(csr.getnnz(axis=0), dtype=np.int64),
        gene_sum=np.asarray(csr.sum(axis=0)).ravel().astype(np.float64),
    )
    np.savez(
        sb_dir / "labels.npz",
        gem_group=b_shuf.sample_block,
        leiden=b_shuf.cluster,
        gene_id=b_shuf.perturbation,
    )
    np.savez(
        sb_dir / "gene_sets.npz",
        sets_ptr=np.array([0, 3, 6], dtype=np.int32),
        sets_idx=np.array([0, 1, 2, 3, 4, 5], dtype=np.int32),
        ctrl_ptr=np.array([0, 4, 8], dtype=np.int32),
        ctrl_idx=np.array([6, 7, 8, 9, 10, 11, 12, 13], dtype=np.int32),
    )
    sb_meta = {
        "dataset": "gwps",
        "tier": "quick",
        "shape": [b_shuf.n_obs, b_shuf.n_vars],
        "nnz": b_shuf.nnz,
        "roles": {"contig": "gem_group", "type": "leiden", "pert": "gene_id", "donor_type": None},
        "labels": {
            "gem_group": {"n_groups": int(b_shuf.sample_block.max() + 1)},
            "leiden": {"n_groups": b_shuf.n_clusters},
            "gene_id": {"n_groups": b_shuf.n_perturbations, "control": b_shuf.control_group},
        },
        "entropy_bits": {"positions": 1000.0, "values": 500.0, "total": 1500.0},
    }
    (sb_dir / "meta.json").write_text(json.dumps(sb_meta), encoding="utf-8")

    b_sb = DatasetBundle.load(sb_dir)
    assert b_sb.name == "gwps_quick"
    assert b_sb.modality == "screen"
    assert b_sb.has_perturbations is True
    assert b_sb.has_donor_celltype is False
    assert b_sb.load_csr().data.dtype.kind == "i"
    assert next(b_sb.iter_csr_chunks()).data.dtype.kind == "i"
    b_sb_sorted = make_sorted_bundle(sb_dir, tmp_path / "gwps_quick_sorted", by="auto", name="gwps_quick_sorted")
    assert b_sb_sorted.meta["sorted_by"] == "perturbation"
    assert b_sb_sorted.load_csr().data.dtype == np.int32


def test_gpu_emu_pipe_cache_token_truncation_and_h5ad_concurrent_read(tmp_path: Path) -> None:
    """Verify DeviceSSCMMatrix col/pipe cache, token truncation (`max_tokens < row_nnz`), early iterator exit, and concurrent H5AD read."""
    import h5py

    import sscm
    from sscm.cuda import DeviceSSCMMatrix
    from sscm.torch import SSCMDataLoader

    rng = np.random.default_rng(20261119)
    X_csr = sp.random(128, 160, density=0.45, format="csr", random_state=rng, data_rvs=lambda n: rng.integers(1, 20, size=n, dtype=np.int32))
    X_csr.sort_indices()
    rs = np.asarray(X_csr.sum(axis=1)).ravel().astype(np.float64)
    inv_sf = np.where(rs > 0, 1e4 / rs, 1.0)[:, None]
    X_sscm = np.log1p(sscm.SSCMMatrix(X_csr, dtype=np.int32).astype(np.float64) * inv_sf).astype(np.float32)

    dev_m = DeviceSSCMMatrix(X_sscm, backend="emu")
    hvg = np.arange(0, 120, 2, dtype=np.int64)
    rows_a = np.arange(0, 32, dtype=np.int64)
    rows_b = np.arange(32, 64, dtype=np.int64)
    d_a = dev_m.read_dense(rows_a, cols=hvg)
    d_b = dev_m.read_dense(rows_b, cols=hvg)
    assert len(dev_m._cached_col_pipes) == 1
    np.testing.assert_allclose(d_a, X_sscm[rows_a][:, hvg].toarray(), rtol=1e-6, atol=1e-6)
    np.testing.assert_allclose(d_b, X_sscm[rows_b][:, hvg].toarray(), rtol=1e-6, atol=1e-6)

    # Verify token truncation when `max_tokens < row_nnz` (`0.45 * 160 ~ 72 > 24`)
    ids, vals, lens = dev_m.read_tokens(rows_a, max_tokens=24)
    assert ids.shape == (32, 24) and vals.shape == (32, 24)
    assert int(lens.max()) == 24
    ldr = SSCMDataLoader(dev_m, batch_size=16, mode="tokens", max_tokens=24, backend="emu", as_torch=False)
    for bi, _ in enumerate(ldr):
        if bi >= 1:
            break

    # Verify `H5ADCSRDenseDataset` + `_ThreadedPrefetchBatchLoader` while `h5py.File(..., "r")` is already open (`swmr=False`)
    try:
        import torch  # noqa: F401
    except ImportError:
        return

    sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "benchmarks"))
    from bench_e2e_gpu_training import H5ADCSRDenseDataset, make_torch_batch_loader

    h5p = tmp_path / "open_norm.h5ad"
    with h5py.File(h5p, "w") as wf:
        g = wf.create_group("X")
        g.create_dataset("indptr", data=X_csr.indptr)
        g.create_dataset("indices", data=X_csr.indices)
        g.create_dataset("data", data=X_csr.data.astype(np.float32))

    with h5py.File(h5p, "r") as already_open_f:
        _ = already_open_f["X/indptr"].shape
        ds_h5 = H5ADCSRDenseDataset(str(h5p), 128, 160, hvg)
        try:
            pf_loader = make_torch_batch_loader(ds_h5, batch_size=32, num_workers=2, seed=7)
            got_batches = []
            for bi, b_t in enumerate(pf_loader):
                got_batches.append(b_t)
                if bi >= 1:
                    break
            assert len(got_batches) == 2
            assert got_batches[0].shape == (32, len(hvg))
        finally:
            ds_h5.close()


def test_subcellular_tile_rows_archetype_cohort_presets_and_guardrail_violations(tmp_path: Path) -> None:
    """Verify 5-modality `make-cohort` (`subcellular` `tile_rows > 1`), `--preset guardrails/quick`,
    and `evaluate_guardrails` + `compile_summary` pass/fail detection.
    """
    cohort_dir = tmp_path / "cohort_mini"
    assert (
        bench_cli_main(
            [
                "make-cohort",
                "--out",
                str(cohort_dir),
                "--scale",
                "mini",
                "--modalities",
                "atlas,subcellular",
            ]
        )
        == 0
    )
    b_sub = DatasetBundle.load(cohort_dir / "subcellular")
    assert b_sub.modality == "subcellular"
    assert b_sub.n_obs == 2048 and b_sub.n_vars == 2048

    res_json = tmp_path / "cohort_guardrails.json"
    assert (
        bench_cli_main(
            [
                "run",
                "--datasets",
                str(cohort_dir / "atlas"),
                str(cohort_dir / "subcellular"),
                "--systems",
                "csr-mem,sscm-h5ad",
                "--preset",
                "guardrails",
                "--no-gpu",
                "--threads",
                "2",
                "--out",
                str(res_json),
            ]
        )
        == 0
    )
    payload = json.loads(res_json.read_text(encoding="utf-8"))
    recs = payload["records"]
    fp_sub = next(
        r
        for r in recs
        if r["dataset"] == b_sub.name and r["system"] == "sscm-h5ad" and r["operation"] == "storage.footprint_and_open"
    )
    assert fp_sub["metrics"]["sscm_tile_rows"] >= 16, f"Expected tile_rows >= 16 on subcellular, got {fp_sub['metrics']}"
    assert fp_sub["metrics"]["sscm_c_heap_bytes"] == 0
    assert fp_sub["guardrail_passed"] is True

    md_pass, _ = compile_summary([res_json])
    assert "**Overall Guardrail Status:** **PASS**" in md_pass
    assert "tile_rows=" in md_pass

    # Unit-test explicit guardrail failures (`Disk != RAM` inflation, `convert_h5ad` peak CSR blowout,
    # `wilcoxon` arena leak, and `view_and_compact_hvg` bloated compaction) + report failure rendering!
    ok_fp, _ = evaluate_guardrails(
        OPERATIONS["storage.footprint_and_open"],
        sys_name="sscm-h5ad",
        mode="warm",
        n_obs=2048,
        median_s=0.01,
        peak_working_mb=0.0,
        extra_metrics={"sscm_ram_to_disk_ratio": 1.65, "sscm_c_heap_ratio": 0.65},
    )
    assert ok_fp is False

    ok_conv, _ = evaluate_guardrails(
        OPERATIONS["storage.convert_h5ad"],
        sys_name="sscm-h5ad",
        mode="warm",
        n_obs=50_000,
        median_s=0.5,
        peak_working_mb=90.0,
        extra_metrics={"raw_csr_bytes": 64 << 20},
    )
    assert ok_conv is False

    ok_wcx, _ = evaluate_guardrails(
        OPERATIONS["de.wilcoxon_cluster_vs_rest"],
        sys_name="sscm-h5ad",
        mode="warm",
        n_obs=50_000,
        median_s=0.5,
        peak_working_mb=50.0,
        retained_rss_mb=10.0,
        extra_metrics={"sscm_pool_arena_mb": 160.0},
    )
    assert ok_wcx is False

    ok_vc, _ = evaluate_guardrails(
        OPERATIONS["curation.view_and_compact_hvg"],
        sys_name="sscm-h5ad",
        mode="warm",
        n_obs=2048,
        median_s=0.05,
        peak_working_mb=2.0,
        extra_metrics={"sscm_view_latency_ms": 0.2, "sscm_compacted_to_parent_ratio": 0.85},
    )
    assert ok_vc is False

    # Inject a simulated guardrail failure into JSON and verify `compile_summary` flags FAIL prominently
    bad_payload = dict(payload)
    bad_recs = [dict(r) for r in recs]
    bad_recs[0]["guardrail_passed"] = False
    bad_recs[0]["guardrail_detail"] = "ram/disk=1.650<=1.05"
    bad_payload["records"] = bad_recs
    bad_json = tmp_path / "bad_guardrail.json"
    bad_json.write_text(json.dumps(bad_payload), encoding="utf-8")
    md_fail, _ = compile_summary([bad_json])
    assert "**Overall Guardrail Status:** **FAIL**" in md_fail
    assert "[GUARDRAIL FAIL]" in md_fail
    assert "Failed Guardrail Detail" in md_fail
