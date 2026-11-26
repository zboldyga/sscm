"""Portable CLI for `sscm_bench` (`list-ops`, `list-systems`, `prepare-data`, `make-mini`, `run`, `entropy`, `summarize`)."""

from __future__ import annotations

import argparse
import json
import os
from collections.abc import Sequence
from pathlib import Path

import numpy as np
import scipy.sparse as sp

from .adapters import probe_all_systems
from .data import MODALITIES, DatasetBundle, make_cohort_bundles, make_mini_bundle, make_sorted_bundle, prepare_dataset_bundle
from .entropy import compute_entropy_floor, measure_archival_containers
from .registry import SUITE_PRESETS, filter_operations
from .report import compile_summary
from .runner import BenchmarkConfig, run_benchmark

_MODALITY_CHOICES = ["screen", "atlas", "atac", "spatial", "subcellular", "ultrasparse_wide", "subcellular_wide"]


def _cmd_list_ops(args: argparse.Namespace) -> int:
    specs = filter_operations(tiers=args.tiers, ops=args.ops, include_gpu=not args.no_gpu)
    print(f"{'OPERATION':<36} {'TIER':<11} {'COLD':<6} {'CAPS':<16} DESCRIPTION")
    print("-" * 116)
    for s in specs:
        tier_lbl = f"{s.tier}/{s.secondary_tier}" if s.secondary_tier else s.tier
        caps = []
        if s.needs_perturbations:
            caps.append("screen")
        if s.needs_donor_celltype:
            caps.append("donor*ct")
        if s.gpu_only:
            caps.append("gpu")
        print(
            f"{s.name:<36} {tier_lbl:<11} {'yes' if s.supports_cold else 'no':<6} "
            f"{','.join(caps) or 'all':<16} {s.description}"
        )
    print(f"\nTotal matched operations: {len(specs)}")
    return 0


def _cmd_list_systems(args: argparse.Namespace) -> int:
    del args
    rows = probe_all_systems()
    print(f"{'SYSTEM':<20} {'FAMILY':<9} {'AVAILABLE':<10} {'STATUS'}")
    print("-" * 96)
    for r in rows:
        print(f"{str(r['name']):<20} {str(r['family']):<9} {'yes' if r['available'] else 'no':<10} {r['status']}")
    return 0


def _cmd_prepare_data(args: argparse.Namespace) -> int:
    if args.make_mini:
        if args.sort_by:
            import tempfile

            with tempfile.TemporaryDirectory(prefix="sscm_mini_tmp_") as td:
                base_b = make_mini_bundle(
                    td,
                    modality=args.modality,
                    n_obs=args.n_obs,
                    n_vars=args.n_vars,
                    scale=args.scale,
                    seed=args.seed,
                )
                b = make_sorted_bundle(base_b.root, args.out, by=args.sort_by, name=args.name)
        else:
            b = make_mini_bundle(
                args.out,
                modality=args.modality,
                n_obs=args.n_obs,
                n_vars=args.n_vars,
                scale=args.scale,
                seed=args.seed,
            )
    else:
        if not args.input:
            raise SystemExit("prepare-data requires --input <.h5ad|.npz|bundle_dir> or --make-mini.")
        b = prepare_dataset_bundle(
            args.input,
            args.out,
            name=args.name,
            modality=args.modality,
            sample_col=args.sample_col,
            cluster_col=args.cluster_col,
            perturbation_col=args.perturbation_col,
            control_label=args.control_label,
            donor_col=args.donor_col,
            layer=args.layer,
            shuffle_rows=not args.keep_order and not args.sort_by,
            sort_by=args.sort_by,
            seed=args.seed,
        )
    ef = b.meta.get("entropy_floor", {})
    print(
        f"Prepared dataset bundle '{b.name}' at {b.root} "
        f"({b.n_obs:,} x {b.n_vars:,}, nnz={b.nnz:,}, level_2={ef.get('level_2_feature_plus_depth', 0.0):.3f} bits/nnz)"
    )
    return 0


def _cmd_make_mini(args: argparse.Namespace) -> int:
    b = make_mini_bundle(
        args.out,
        modality=args.modality,
        n_obs=args.n_obs,
        n_vars=args.n_vars,
        scale=args.scale,
        seed=args.seed,
    )
    ef = b.meta.get("entropy_floor", {})
    print(
        f"Generated mini bundle '{b.name}' at {b.root} "
        f"({b.n_obs:,} x {b.n_vars:,}, nnz={b.nnz:,}, level_2={ef.get('level_2_feature_plus_depth', 0.0):.3f} bits/nnz)"
    )
    return 0


def _cmd_make_cohort(args: argparse.Namespace) -> int:
    mods = list(MODALITIES) if args.modalities.strip().lower() == "all" else [m.strip() for m in args.modalities.split(",") if m.strip()]
    bundles = make_cohort_bundles(args.out, scale=args.scale, modalities=mods, seed=args.seed)
    for b in bundles:
        ef = b.meta.get("entropy_floor", {})
        print(
            f"  [{b.modality:<12}] {b.name:<28} {b.n_obs:>8,} x {b.n_vars:<8,} "
            f"nnz={b.nnz:>10,}  level_2={ef.get('level_2_feature_plus_depth', 0.0):.3f} BPN"
        )
    print(f"Prepared {len(bundles)} '{args.scale}' cohort bundle(s) under {args.out}")
    return 0


def _cmd_entropy(args: argparse.Namespace) -> int:
    p = Path(args.source)
    obs_df = None
    var_df = None
    if p.is_dir() and (p / "meta.json").is_file():
        bundle = DatasetBundle.load(p)
        csr = bundle.load_csr(mmap=False)
        obs_df = bundle.make_obs_df()
        var_df = bundle.make_var_df()
        ds_name = bundle.name
    elif p.suffix == ".npz":
        z = np.load(p)
        if {"data", "indices", "indptr", "shape"}.issubset(z.files):
            csr = sp.csr_matrix((z["data"], z["indices"], z["indptr"]), shape=tuple(int(x) for x in z["shape"]))
        else:
            csr = sp.load_npz(p).tocsr()
        ds_name = p.stem
    else:
        import anndata as ad

        adata = ad.read_h5ad(p)
        csr = adata.X.tocsr() if hasattr(adata.X, "tocsr") else sp.csr_matrix(np.asarray(adata.X))
        obs_df = adata.obs
        var_df = adata.var
        ds_name = p.stem

    ef = compute_entropy_floor(csr, threads=args.threads)
    containers = (
        measure_archival_containers(
            csr,
            obs=obs_df,
            var=var_df,
            level2_bits_per_nnz=ef["level_2_feature_plus_depth"],
            include_sscm=True,
            include_bpcells=args.include_bpcells,
            threads=args.threads,
        )
        if not args.no_containers
        else {}
    )
    res = {"dataset": ds_name, "entropy_floor": ef, "containers": containers}
    if args.out:
        out_p = Path(args.out)
        out_p.parent.mkdir(parents=True, exist_ok=True)
        out_p.write_text(json.dumps(res, indent=2) + "\n", encoding="utf-8")

    print(
        f"[{ds_name}] N={ef['n_obs']:,} G={ef['n_vars']:,} nnz={ef['nnz']:,} | "
        f"col_shannon={ef['column_shannon_entropy']:.3f} | "
        f"col_enum={ef['column_enumerative_two_part']:.3f} | "
        f"sparsity_unif={ef['sparsity_uniform_band_two_part']:.3f} | "
        f"cluster_dp={ef['cluster_dp_band_two_part']:.3f} | "
        f"strat_best={ef['stratified_enumerative_best']:.3f} | "
        f"level_2={ef['level_2_feature_plus_depth']:.3f} bits/nnz"
    )
    for cname, cinfo in containers.items():
        print(
            f"  {cname:<20} {cinfo['bits_per_nnz']:7.2f} bits/nnz "
            f"({cinfo.get('ratio_to_level2_floor', 0.0):5.2f}x level_2)  [{cinfo['bytes']:,} B]"
        )
    return 0


def _cmd_run(args: argparse.Namespace) -> int:
    ds_list = [d.strip() for item in args.datasets for d in item.split(",") if d.strip()]
    is_fast_preset = args.preset in ("quick", "guardrails")
    eff_warmup = (0 if is_fast_preset else 1) if args.warm_warmup is None else int(args.warm_warmup)
    eff_reps = (1 if is_fast_preset else 3) if args.warm_reps is None else int(args.warm_reps)

    cfg = BenchmarkConfig(
        dataset_paths=ds_list,
        systems=args.systems,
        tiers=args.tiers,
        ops=args.ops,
        preset=args.preset,
        modes=args.modes,
        threads=args.threads,
        warm_warmup=eff_warmup,
        warm_reps=eff_reps,
        cold_reps=args.cold_reps,
        call_timeout_s=args.call_timeout_s,
        pca_gram_dtype=args.pca_gram_dtype,
        verify=not args.no_verify,
        include_gpu=not args.no_gpu,
        strict_systems=args.strict_systems,
        include_archival_sizes=args.archival_sizes,
        cleanup_stores=args.cleanup_stores,
        work_dir=Path(args.work_dir) if args.work_dir else None,
        output_json=Path(args.out),
        resume=args.resume,
        seed=args.seed,
    )
    res = run_benchmark(cfg)
    recs = res["records"]
    n_ok = sum(1 for r in recs if r["status"] in ("ok", "capped"))
    n_fail = sum(1 for r in recs if r["status"] in ("verify_failed", "error", "oom"))
    n_skip = sum(1 for r in recs if r["status"] in ("skipped", "unsupported"))
    gp_fails = [r for r in recs if r.get("guardrail_passed") is False]
    sscm_gp_fails = [r for r in gp_fails if str(r.get("system", "")).startswith("sscm-")]
    print(
        f"Benchmark finished -> {args.out} "
        f"(ok={n_ok}, skipped/unsupported={n_skip}, failed={n_fail}, guardrail_violations={len(gp_fails)})"
    )
    for gfr in gp_fails[:5]:
        print(f"  [GUARDRAIL FAIL] {gfr['dataset']} | {gfr['system']} | {gfr['operation']}: {gfr.get('guardrail_detail')}")
    if sscm_gp_fails:
        return 1
    if n_fail > 0 and args.allow_baseline_failures:
        hard_fail = [
            r
            for r in recs
            if r["status"] == "verify_failed"
            or (str(r.get("system", "")).startswith("sscm-") and r["status"] in ("verify_failed", "error", "oom"))
        ]
        if not hard_fail:
            print(f"Note: {n_fail} non-SSCM baseline error/OOM record(s) recorded cleanly (--allow-baseline-failures).")
            return 0
    return 1 if n_fail > 0 else 0


def _cmd_summarize(args: argparse.Namespace) -> int:
    md_text, rows = compile_summary(
        args.inputs,
        out_markdown=args.out_md,
        out_csv=args.out_csv,
    )
    if not args.out_md:
        print(md_text)
    else:
        print(f"Wrote Markdown report to {args.out_md} ({len(rows)} rows)")
    if args.out_csv:
        print(f"Wrote CSV summary to {args.out_csv}")
    return 0


def build_parser() -> argparse.ArgumentParser:
    ap = argparse.ArgumentParser(
        prog="sscm_bench",
        description="Publication-grade benchmark suite comparing SSCM against CSR, CSC, and BPCells.",
    )
    sub = ap.add_subparsers(dest="subcommand", required=True)

    # list-ops
    p_lo = sub.add_parser("list-ops", help="List canonical <family>.<operation> benchmark operations.")
    p_lo.add_argument("--tiers", default=None, help="Comma-separated tier filter (e.g. A,B,C,diagnostic).")
    p_lo.add_argument("--ops", default=None, help="Comma-separated glob filter (e.g. 'batch.*,linalg.pca_hvg_50').")
    p_lo.add_argument("--no-gpu", action="store_true", help="Exclude GPU-only operations.")
    p_lo.set_defaults(func=_cmd_list_ops)

    # list-systems
    p_ls = sub.add_parser("list-systems", help="List target system adapters and host availability.")
    p_ls.set_defaults(func=_cmd_list_systems)

    # prepare-data
    p_pd = sub.add_parser("prepare-data", help="Convert .h5ad/.npz into a deterministic benchmark bundle or generate mini-bundle.")
    p_pd.add_argument("--input", default=None, help="Source .h5ad or .npz file path.")
    p_pd.add_argument("--out", required=True, help="Output bundle directory.")
    p_pd.add_argument("--name", default=None, help="Optional dataset identifier.")
    p_pd.add_argument("--modality", default="screen", choices=_MODALITY_CHOICES)
    p_pd.add_argument("--sample-col", default=None, help="obs column for sample/donor/lane blocks.")
    p_pd.add_argument("--cluster-col", default=None, help="obs column for cluster/cell-type labels.")
    p_pd.add_argument("--perturbation-col", default=None, help="obs column for perturbation labels (screen).")
    p_pd.add_argument("--control-label", default="control", help="Control label value inside --perturbation-col.")
    p_pd.add_argument("--donor-col", default=None, help="obs column for donor ID (combined with --cluster-col for pseudobulk).")
    p_pd.add_argument("--layer", default=None, help="Optional AnnData.layers key holding raw integer counts.")
    p_pd.add_argument("--keep-order", action="store_true", help="Keep input row order instead of applying deterministic shuffle.")
    p_pd.add_argument(
        "--sort-by",
        default=None,
        choices=["auto", "perturbation", "cluster", "sample", "donor_celltype"],
        help="Sort cells into contiguous condition blocks by the chosen label.",
    )
    p_pd.add_argument("--make-mini", action="store_true", help="Generate a synthetic deterministic mini-bundle for testing/CI.")
    p_pd.add_argument("--scale", default="custom", choices=["custom", "mini", "smoke", "quick"], help="Optional scale preset when --make-mini is set.")
    p_pd.add_argument("--n-obs", type=int, default=240, help="Number of rows when --make-mini is set with --scale=custom.")
    p_pd.add_argument("--n-vars", type=int, default=120, help="Number of features when --make-mini is set with --scale=custom.")
    p_pd.add_argument("--seed", type=int, default=2026)
    p_pd.set_defaults(func=_cmd_prepare_data)

    # make-mini
    p_mm = sub.add_parser("make-mini", help="Generate deterministic synthetic bundle for fast local testing/CI.")
    p_mm.add_argument("--out", required=True, help="Output bundle directory.")
    p_mm.add_argument("--modality", default="screen", choices=_MODALITY_CHOICES)
    p_mm.add_argument("--scale", default="custom", choices=["custom", "mini", "smoke", "quick"])
    p_mm.add_argument("--n-obs", type=int, default=240)
    p_mm.add_argument("--n-vars", type=int, default=120)
    p_mm.add_argument("--seed", type=int, default=2026)
    p_mm.set_defaults(func=_cmd_make_mini)

    # make-cohort
    p_mc = sub.add_parser("make-cohort", help="Generate multi-modality synthetic benchmark cohort (atlas, atac, screen, spatial, subcellular).")
    p_mc.add_argument("--out", required=True, help="Root output directory for cohort bundles.")
    p_mc.add_argument("--scale", default="smoke", choices=["mini", "smoke", "quick"], help="Cohort size preset (smoke runs in ~30-60s with --preset quick).")
    p_mc.add_argument("--modalities", default="all", help="Comma-separated modalities or 'all'.")
    p_mc.add_argument("--seed", type=int, default=2026)
    p_mc.set_defaults(func=_cmd_make_cohort)

    # entropy
    p_en = sub.add_parser("entropy", help="Compute level_0/1/2 Shannon/NB entropy bounds and container footprints.")
    p_en.add_argument("source", help="Prepared bundle directory, .h5ad file, or .npz count matrix.")
    p_en.add_argument("--out", default=None, help="Optional JSON output path.")
    p_en.add_argument("--no-containers", action="store_true", help="Skip container size builds; compute entropy bounds only.")
    p_en.add_argument("--include-bpcells", action="store_true", help="Include BPCells container builds if R/BPCells is installed.")
    p_en.add_argument("--threads", type=int, default=min(8, os.cpu_count() or 4))
    p_en.set_defaults(func=_cmd_entropy)

    # run
    p_run = sub.add_parser("run", help="Run benchmark operations with checkpointing and numerical verification.")
    p_run.add_argument("--datasets", nargs="+", required=True, help="One or more prepared bundle directories.")
    p_run.add_argument("--systems", default="all", help="Comma/glob system list (e.g. 'sscm-*,csr-mem,bpcells-*').")
    p_run.add_argument("--tiers", default=None, help="Comma-separated tier filter (A,B,C,diagnostic).")
    p_run.add_argument("--ops", default=None, help="Comma-separated operation globs (e.g. 'batch.*,linalg.pca_hvg_50').")
    p_run.add_argument(
        "--preset",
        default="full",
        choices=["full", *SUITE_PRESETS.keys()],
        help="Suite execution preset ('quick' runs curated high-signal workloads with 0 warmup / 1 rep for ~30-60s feedback).",
    )
    p_run.add_argument("--modes", default="warm", help="Execution modes: warm, cold, or warm,cold.")
    p_run.add_argument("--threads", type=int, default=min(16, os.cpu_count() or 4))
    p_run.add_argument("--warm-warmup", type=int, default=None, help="Untimed warmup reps (defaults to 1 for full, 0 for quick/guardrails).")
    p_run.add_argument("--warm-reps", type=int, default=None, help="Timed warm reps (defaults to 3 for full, 1 for quick/guardrails).")
    p_run.add_argument("--cold-reps", type=int, default=2)
    p_run.add_argument("--call-timeout-s", type=float, default=60.0)
    p_run.add_argument("--pca-gram-dtype", default="float64", choices=["float32", "float64", "auto"])
    p_run.add_argument("--no-verify", action="store_true", help="Disable reference float64 oracle verification.")
    p_run.add_argument("--no-gpu", action="store_true", help="Skip GPU operations even if CUDA is present.")
    p_run.add_argument("--strict-systems", action="store_true", help="Fail if any requested system (e.g. BPCells) is unavailable.")
    p_run.add_argument("--archival-sizes", action="store_true", help="Also measure gzip-4, lzf, and zstd archival container sizes.")
    p_run.add_argument("--cleanup-stores", action="store_true", help="Delete per-system scratch stores immediately after each system finishes.")
    p_run.add_argument("--work-dir", default=None, help="Optional persistent scratch directory for on-disk stores.")
    p_run.add_argument("--out", required=True, help="Output JSON results path.")
    p_run.add_argument("--resume", action="store_true", help="Resume from <out>.checkpoint.jsonl if interrupted.")
    p_run.add_argument(
        "--allow-baseline-failures",
        action="store_true",
        help="Return exit code 0 when non-SSCM baselines hit OOM/error, while still failing on verify_failed or any SSCM error.",
    )
    p_run.add_argument("--seed", type=int, default=2026)
    p_run.set_defaults(func=_cmd_run)

    # summarize
    p_sum = sub.add_parser("summarize", help="Compile result JSON file(s) into publication Markdown + CSV tables.")
    p_sum.add_argument("inputs", nargs="+", help="One or more benchmark result .json files.")
    p_sum.add_argument("--out-md", default=None, help="Output Markdown file path (prints to stdout if omitted).")
    p_sum.add_argument("--out-csv", default=None, help="Optional output tidy CSV file path.")
    p_sum.set_defaults(func=_cmd_summarize)

    return ap


def main(argv: Sequence[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    return int(args.func(args))
