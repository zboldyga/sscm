"""Publication-ready Markdown and CSV report compiler (`sscm_bench summarize`)."""

from __future__ import annotations

import csv
import json
from collections.abc import Sequence
from pathlib import Path
from typing import Any


def _fmt_s(val: float | None, *, capped: bool = False) -> str:
    if val is None:
        return "—"
    prefix = ">=" if capped else ""
    if val == 0.0:
        return "0.00 ms"
    if val < 0.01:
        return f"{prefix}{val * 1e3:.2f} ms"
    if val < 1.0:
        return f"{prefix}{val * 1e3:.1f} ms"
    return f"{prefix}{val:.3f} s"


def _fmt_ratio(val: float | None) -> str:
    if val is None:
        return "—"
    return f"{val:.2f}x"


def _fmt_mb(val: float | None) -> str:
    if val is None:
        return "—"
    return f"{val:.1f} MB"


def compile_summary(
    result_paths: Sequence[str | Path],
    *,
    out_markdown: str | Path | None = None,
    out_csv: str | Path | None = None,
) -> tuple[str, list[dict[str, Any]]]:
    """Compile one or more benchmark `.json` result files into publication Markdown + tidy CSV rows."""
    payloads = [json.loads(Path(p).read_text(encoding="utf-8")) for p in result_paths]
    if not payloads:
        raise ValueError("No benchmark result JSON files provided.")

    hw = payloads[0].get("hardware", {})
    cfg = payloads[0].get("config", {})
    all_datasets: dict[str, Any] = {}
    all_archival: dict[str, Any] = {}
    all_sys_status: dict[str, Any] = {}
    all_records: list[dict[str, Any]] = []

    for pl in payloads:
        all_datasets.update(pl.get("datasets", {}))
        all_archival.update(pl.get("archival_containers", {}))
        all_sys_status.update(pl.get("system_statuses", {}))
        all_records.extend(pl.get("records", []))

    lines: list[str] = []
    lines.append("# SSCM Benchmark Suite — Reproducible Evaluation Report")
    lines.append("")
    lines.append("## 1. Hardware, Software & Provenance")
    lines.append("")
    lines.append(
        f"- **Host CPU:** {hw.get('cpu_model', 'unknown')} (`{hw.get('arch', '')}`, "
        f"`{hw.get('physical_cores') or hw.get('logical_cpus')} cores`, `{hw.get('total_ram_gb', '?')} GB` RAM)"
    )
    lines.append(
        f"- **OS & Runtime:** {hw.get('os', 'unknown')}, Python `{hw.get('python_version', '?')}`, "
        f"`sscm` ISA `{hw.get('sscm_active_isa', '?')}`, Benchmark threads: `{cfg.get('threads', '?')}`"
    )
    gpu_info = hw.get("gpu", {})
    if gpu_info.get("available"):
        lines.append(
            f"- **CUDA GPU:** {gpu_info.get('name')} (`{gpu_info.get('total_vram_gb')} GB` VRAM, CC `{gpu_info.get('capability')}`)"
        )
    else:
        lines.append("- **CUDA GPU:** None detected (GPU tasks auto-skipped cleanly)")

    pkgs = hw.get("packages", {})
    ver_items = [f"`{k}=={v}`" for k, v in pkgs.items() if v is not None]
    if ver_items:
        lines.append(f"- **Library Versions:** {', '.join(ver_items)}")
    lines.append(f"- **PCA Gram Precision (`--pca-gram-dtype`):** `{cfg.get('pca_gram_dtype', 'float64')}`")
    lines.append(f"- **Numerical Oracle (`--verify`):** `{'enabled' if cfg.get('verify', True) else 'disabled'}`")
    if cfg.get("preset") and cfg.get("preset") != "full":
        lines.append(f"- **Suite Preset (`--preset`):** `{cfg.get('preset')}`")
    lines.append("")

    # ---- Section 1.1: Automated Guardrail & Verification Summary ----
    gp_eval = [r for r in all_records if r.get("guardrail_passed") is not None]
    gp_failed = [r for r in gp_eval if r.get("guardrail_passed") is False]
    ver_eval = [r for r in all_records if r.get("verified") is not None]
    ver_failed = [r for r in ver_eval if r.get("verified") is False]
    overall_ok = len(gp_failed) == 0 and len(ver_failed) == 0

    lines.append("### 1.1 Automated Guardrail & Oracle Summary")
    lines.append("")
    lines.append(
        f"- **Overall Guardrail Status:** **{'PASS' if overall_ok else 'FAIL'}** "
        f"(Guardrails: `{len(gp_eval) - len(gp_failed)}/{len(gp_eval)}` passed; "
        f"Oracle checks: `{len(ver_eval) - len(ver_failed)}/{len(ver_eval)}` passed)"
    )
    if gp_failed:
        lines.append("")
        lines.append("| Dataset | System | Operation | Mode | Failed Guardrail Detail |")
        lines.append("|---|---|---|---|---|")
        for fr in gp_failed:
            lines.append(
                f"| `{fr.get('dataset')}` | `{fr.get('system')}` | `{fr.get('operation')}` | "
                f"`{fr.get('mode')}` | {fr.get('guardrail_detail', 'failed')} |"
            )
    lines.append("")

    # Per-dataset sections
    csv_rows: list[dict[str, Any]] = []
    for ds_name, ds_meta in all_datasets.items():
        ds_recs = [r for r in all_records if r.get("dataset") == ds_name]
        ef = ds_meta.get("entropy_floor", {})
        l0 = float(ef.get("level_0_global", 0.0))
        l1 = float(ef.get("level_1_per_feature", 0.0))
        l2 = float(ef.get("level_2_feature_plus_depth", 0.0))

        lines.append(f"---")
        lines.append("")
        lines.append(
            f"## Dataset: `{ds_name}` (`{ds_meta.get('n_obs', 0):,} x {ds_meta.get('n_vars', 0):,}`, "
            f"`nnz = {ds_meta.get('nnz', 0):,}`, modality = `{ds_meta.get('modality', 'atlas')}`)"
        )
        lines.append("")

        # ---- Table 1: Compression Floor & Container Footprint ----
        lines.append("### 2.1 Compression Floor & Storage Footprint (`storage.footprint_and_open`)")
        lines.append("")
        c_sh = float(ef.get("column_shannon_entropy", 0.0))
        c_en = float(ef.get("column_enumerative_two_part", 0.0))
        sp_u = float(ef.get("sparsity_uniform_band_two_part", 0.0))
        cl_dp = float(ef.get("cluster_dp_band_two_part", 0.0))
        st_best = float(ef.get("stratified_enumerative_best", 0.0))
        if st_best > 0.0:
            lines.append(
                f"- **Cover (1973) Lossless Combinatorial Two-Part Bounds (`bits/nnz`):** "
                f"`1D-Col = {c_en:.3f}` (`Shannon = {c_sh:.3f}`), "
                f"`Sparsity-Unif = {sp_u:.3f}`, `Cluster-DP = {cl_dp:.3f}`, "
                f"**`Stratified-Best = {st_best:.3f}`**"
            )
        lines.append(
            f"- **Generative NB Two-Part Code-Length Floor (`bits/nnz`):** "
            f"`level_0_global = {l0:.3f}`, `level_1_per_feature = {l1:.3f}`, **`level_2_feature_plus_depth = {l2:.3f}`**"
        )
        lines.append("")
        lines.append(
            "| System / Container | Raw `bits/nnz` | Both States `bits/nnz` | Ratio vs `level_2` Floor | Open RAM Growth | Open Latency (Warm) | Ingest Time (`storage.ingest_chunks`) |"
        )
        lines.append("|---|---:|---:|---:|---:|---:|---:|")

        fp_recs = [r for r in ds_recs if r["operation"] == "storage.footprint_and_open" and r["mode"] == "warm" and r["status"] == "ok"]
        ing_by_sys = {
            r["system"]: r
            for r in ds_recs
            if r["operation"] == "storage.ingest_chunks" and r["mode"] == "warm" and r["status"] == "ok"
        }
        for r in fp_recs:
            m = r.get("metrics", {})
            ing = ing_by_sys.get(r["system"])
            bpn = m.get("bits_per_nnz")
            both_bpn = m.get("both_states_bits_per_nnz", bpn)
            rat_l2 = m.get("ratio_to_level2_floor")
            lines.append(
                f"| `{r['system']}` | "
                f"{f'{bpn:.2f}' if bpn is not None else '—'} | "
                f"{f'{both_bpn:.2f}' if both_bpn is not None else '—'} | "
                f"{f'{rat_l2:.2f}x' if rat_l2 else '—'} | "
                f"{_fmt_mb(m.get('open_rss_growth_mb'))} | "
                f"{_fmt_s(r.get('median_s'))} | "
                f"{_fmt_s(ing.get('median_s') if ing else None)} |"
            )

        arch_ds = all_archival.get(ds_name, {})
        for a_name, a_info in arch_ds.items():
            if any(r["system"] == a_name for r in fp_recs):
                continue
            bpn_a = a_info.get("bits_per_nnz", 0.0)
            rat_a = a_info.get("ratio_to_level2_floor", 0.0)
            lines.append(
                f"| `{a_name}` *(archival)* | {bpn_a:.2f} | — | {f'{rat_a:.2f}x' if rat_a else '—'} | — | — | {_fmt_s(a_info.get('write_s'))} |"
            )
        lines.append("")

        # ---- Grouped Operation Tables by Tier ----
        tier_sections = [
            ("A", False, "### 2.2 Tier A — Decisive CPU/Disk Operations (`batch.*`, `subset.*`, `storage.*`)"),
            ("A", True, "### 2.3 Tier A — GPU Batch Loading & PyTorch Training (`gpu_loader.*`, `gpu_train.*`)"),
            ("B", False, "### 2.4 Tier B — Tie-Breakers (`curation.*`, `stats.*`, `linalg.*`, `transforms.*`, `de.*`)"),
            ("C", False, "### 2.5 Tier C — Guardrails & Count-Coupled DE/Panel Operations (`storage.*`, `transforms.*`, `stats.*`, `linalg.*`, `de.*`, `feature_read.*`)"),
            ("diagnostic", False, "### 2.6 Diagnostic Operations (`diagnostic.*`, Shown & Never Ranked)"),
        ]

        non_Native_notes: list[str] = []
        skipped_notes: list[str] = []

        for tier_key, want_gpu, heading in tier_sections:
            sec_recs = [
                r
                for r in ds_recs
                if r.get("tier") == tier_key
                and (r["operation"].startswith(("gpu_loader.", "gpu_train.")) == want_gpu)
            ]
            active_sec = [r for r in sec_recs if r.get("status") not in ("skipped", "unsupported")]
            for sr in sec_recs:
                if sr.get("status") == "skipped":
                    note = f"`{sr['system']}` on `{sr['operation']}` ({sr['mode']}): {sr.get('skip_reason', 'skipped')}"
                    if note not in skipped_notes:
                        skipped_notes.append(note)

            if not active_sec:
                continue

            lines.append(heading)
            lines.append("")
            if want_gpu:
                lines.append(
                    "| Operation | System | Throughput (`cells/s`) | Step/Batch Median | `device B/nnz` | Peak GPU VRAM | PCIe H2D/Batch | Verified |"
                )
                lines.append("|---|---|---:|---:|---:|---:|---:|:---:|")
                for r in active_sec:
                    m = r.get("metrics", {})
                    v_flag = "PASS" if r.get("verified") is True else ("FAIL" if r.get("verified") is False else "—")
                    lines.append(
                        f"| `{r['operation']}` | `{r['system']}` | "
                        f"{m.get('throughput_cells_per_s', 0.0):,.0f} | "
                        f"{m.get('batch_ms_median', 0.0):.2f} ms | "
                        f"{m.get('device_bytes_per_nnz', 0.0):.2f} | "
                        f"{m.get('peak_gpu_mb', 0.0):.1f} MB | "
                        f"{m.get('h2d_mb_per_batch', 0.0):.2f} MB | {v_flag} |"
                    )
            else:
                lines.append(
                    "| Operation | Mode | System | Median Time | vs `csr-mem` | Peak Working RAM | Key Diagnostic / Guardrail | Verified |"
                )
                lines.append("|---|---:|---|---:|---:|---:|---|:---:|")
                for r in active_sec:
                    m = r.get("metrics", {})
                    sys_label = f"`{r['system']}`"
                    if r.get("execution_kind") == "non_native":
                        sys_label += " *"
                        fn = f"`{r['system']}` on `{r['operation']}` executed as `non_native` ({r.get('impl_detail', '')})"
                        if fn not in non_Native_notes:
                            non_Native_notes.append(fn)

                    diag_parts: list[str] = []
                    if "producer_time_s" in m:
                        diag_parts.append(f"producer={_fmt_s(m['producer_time_s'])}")
                    if "pair_randomness_rho" in m:
                        diag_parts.append(f"rho={m['pair_randomness_rho']:.3f}")
                    if "subset_vs_full_time_ratio" in m:
                        diag_parts.append(f"prop={m['subset_vs_full_time_ratio']:.3f}")
                    if "wide_192_over_64_ratio" in m:
                        diag_parts.append(f"192/64={m['wide_192_over_64_ratio']:.2f}x")
                    if "right_over_left_symmetry_ratio" in m:
                        diag_parts.append(f"R/L={m['right_over_left_symmetry_ratio']:.2f}")
                    if "subspace_min_cosine" in m:
                        diag_parts.append(f"cos={m['subspace_min_cosine']:.5f}")
                    if "sscm_tile_rows" in m and int(m["sscm_tile_rows"]) > 1:
                        diag_parts.append(f"tile_rows={int(m['sscm_tile_rows'])}")
                    if "read_amplification" in m:
                        diag_parts.append(f"amp={m['read_amplification']:.2f}x")
                    if "norm_policy" in m:
                        diag_parts.append(str(m["norm_policy"]))
                    if "norm_over_raw_spmm_ratio" in m:
                        diag_parts.append(f"norm/raw={m['norm_over_raw_spmm_ratio']:.2f}x")
                    if "tfidf_materialize_s" in m and m["tfidf_materialize_s"] > 0:
                        diag_parts.append(
                            f"tfidf_build={_fmt_s(m['tfidf_materialize_s'])} (+{m.get('tfidf_extra_bytes', 0) / 1e6:.0f} MB)"
                        )
                    if "clr_materialize_s" in m and m["clr_materialize_s"] > 0:
                        diag_parts.append(
                            f"clr_build={_fmt_s(m['clr_materialize_s'])} (+{m.get('clr_extra_bytes', 0) / 1e6:.0f} MB)"
                        )
                    if "naive_dense_gb" in m:
                        diag_parts.append(f"naive_dense={m['naive_dense_gb']:.1f} GB")
                    if "sc_pp_scale_hvg_dense_mb" in m:
                        diag_parts.append(f"scale_hvg={m['sc_pp_scale_hvg_dense_mb']:.0f} MB")
                    if r.get("guardrail_detail"):
                        gp_tag = "[GUARDRAIL FAIL] " if r.get("guardrail_passed") is False else ""
                        diag_parts.append(f"{gp_tag}{r['guardrail_detail']}")

                    v_flag = "PASS" if r.get("verified") is True else ("FAIL" if r.get("verified") is False else "—")
                    med_cell = (
                        r.get("status", "error").upper()
                        if r.get("median_s") is None
                        else _fmt_s(r.get("median_s"), capped=bool(r.get("capped")))
                    )
                    lines.append(
                        f"| `{r['operation']}` | `{r['mode']}` | {sys_label} | {med_cell} | "
                        f"{_fmt_ratio(r.get('ratio_to_csr_mem'))} | {_fmt_mb(r.get('peak_working_mb'))} | "
                        f"{', '.join(diag_parts) if diag_parts else '—'} | {v_flag} |"
                    )
            lines.append("")

        if non_Native_notes or skipped_notes:
            lines.append("#### Provenance & Disclosure Notes")
            for n in non_Native_notes:
                lines.append(f"- `*` {n}")
            for s_note in skipped_notes[:16]:
                lines.append(f"- {s_note}")
            if len(skipped_notes) > 16:
                lines.append(f"- *({len(skipped_notes) - 16} additional auto-skipped entries recorded in JSON/CSV)*")
            lines.append("")

        # Build flat CSV rows
        for r in ds_recs:
            m = r.get("metrics", {})
            csv_rows.append(
                {
                    "dataset": ds_name,
                    "n_obs": ds_meta.get("n_obs"),
                    "n_vars": ds_meta.get("n_vars"),
                    "nnz": ds_meta.get("nnz"),
                    "tier": r.get("tier"),
                    "family": r.get("family"),
                    "operation": r.get("operation"),
                    "mode": r.get("mode"),
                    "system": r.get("system"),
                    "status": r.get("status"),
                    "execution_kind": r.get("execution_kind"),
                    "median_s": r.get("median_s"),
                    "min_s": r.get("min_s"),
                    "max_s": r.get("max_s"),
                    "capped": r.get("capped"),
                    "ratio_to_csr_mem": r.get("ratio_to_csr_mem"),
                    "peak_working_mb": r.get("peak_working_mb"),
                    "retained_rss_mb": r.get("retained_rss_mb"),
                    "verified": r.get("verified"),
                    "guardrail_passed": r.get("guardrail_passed"),
                    "guardrail_detail": r.get("guardrail_detail", ""),
                    "max_abs_err": r.get("max_abs_err"),
                    "max_rel_err": r.get("max_rel_err"),
                    "bits_per_nnz": m.get("bits_per_nnz"),
                    "ratio_to_level2_floor": m.get("ratio_to_level2_floor"),
                    "sscm_c_heap_bytes": m.get("sscm_c_heap_bytes"),
                    "sscm_pool_arena_mb": m.get("sscm_pool_arena_mb"),
                    "producer_time_s": m.get("producer_time_s"),
                    "pair_randomness_rho": m.get("pair_randomness_rho"),
                    "subset_vs_full_time_ratio": m.get("subset_vs_full_time_ratio"),
                    "right_over_left_symmetry_ratio": m.get("right_over_left_symmetry_ratio"),
                    "subspace_min_cosine": m.get("subspace_min_cosine"),
                    "cold_disk_bytes_read": m.get("cold_disk_bytes_read"),
                    "read_amplification": m.get("read_amplification"),
                    "impl_detail": r.get("impl_detail", r.get("skip_reason", "")),
                }
            )

    md_text = "\n".join(lines).rstrip() + "\n"
    if out_markdown is not None:
        md_p = Path(out_markdown)
        md_p.parent.mkdir(parents=True, exist_ok=True)
        md_p.write_text(md_text, encoding="utf-8")

    if out_csv is not None and csv_rows:
        csv_p = Path(out_csv)
        csv_p.parent.mkdir(parents=True, exist_ok=True)
        fieldnames = list(csv_rows[0].keys())
        with open(csv_p, "w", newline="", encoding="utf-8") as f:
            writer = csv.DictWriter(f, fieldnames=fieldnames)
            writer.writeheader()
            writer.writerows(csv_rows)

    return md_text, csv_rows
