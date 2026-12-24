"""Structured performance advisories and privacy-safe technical diagnostics for `SSCMMatrix`."""

from __future__ import annotations

import platform
import sys
from collections.abc import Iterator
from dataclasses import dataclass
from typing import Any, Literal

import numpy as np
import scipy

from . import _memory
from ._lib import M, active_isa, cpu_features
from ._threads import get_num_threads
from ._transforms import (
    EVAL_MODE_NAMES,
    OP_COLMUL,
    OP_NAMES,
    CompositeOffset,
    DictVec,
    GroupOffset,
    LowRankOffset,
    TransformPipeline,
)


def _fmt_bytes(n: int) -> str:
    val = float(n)
    for unit in ("B", "KB", "MB", "GB", "TB"):
        if val < 1024.0 or unit == "TB":
            return f"{int(val)} B" if unit == "B" else f"{val:.1f} {unit}"
        val /= 1024.0
    return f"{n} B"


@dataclass(frozen=True)
class PerformanceAdvisory:
    """Single structured advisory item from `SSCMMatrix.check_performance()`."""

    category: Literal["SAME OUTPUT", "INFO — ORDER MATTERS"]
    code: str
    changes_values: bool
    summary: str
    detail: str

    def format_text(self) -> str:
        return f"[{self.category}] ({self.code}) {self.summary}\n  {self.detail}"


@dataclass(frozen=True)
class PerformanceReport:
    """Structured performance advisory report distinguishing value-preserving vs order-sensitive items."""

    items: tuple[PerformanceAdvisory, ...]

    def __len__(self) -> int:
        return len(self.items)

    def __bool__(self) -> bool:
        return len(self.items) > 0

    def __iter__(self) -> Iterator[PerformanceAdvisory]:
        return iter(self.items)

    @property
    def same_output_items(self) -> tuple[PerformanceAdvisory, ...]:
        return tuple(it for it in self.items if not it.changes_values)

    @property
    def order_sensitive_items(self) -> tuple[PerformanceAdvisory, ...]:
        return tuple(it for it in self.items if it.changes_values)

    def __str__(self) -> str:
        if not self.items:
            return "SSCMPerformanceReport: no advisories (fast execution path, compact storage)."
        lines = [f"SSCMPerformanceReport ({len(self.items)} item{'s' if len(self.items) != 1 else ''}):"]
        for it in self.items:
            lines.append(it.format_text())
        return "\n".join(lines)

    def __repr__(self) -> str:
        return str(self)


def _build_performance_report(mat: Any) -> PerformanceReport:
    """Inspect storage retention and lazy pipeline structure on `mat` (`SSCMMatrix`) for actionable advisories."""
    items: list[PerformanceAdvisory] = []
    R, C = mat.shape

    # 1. [SAME OUTPUT] Uncompacted slice view holding >2x parent Store bytes
    if mat.is_view and mat._store.nbytes > (256 << 10):
        r_frac = (mat._base_rows / max(mat._store.n_rows, 1)) if mat._row_idx is not None else 1.0
        c_frac = (mat._base_cols / max(mat._store.n_cols, 1)) if mat._col_idx is not None else 1.0
        kept_frac = max(r_frac * c_frac, 0.0)
        if kept_frac < 0.5:
            est_compact = int(mat._store.nbytes * kept_frac)
            items.append(
                PerformanceAdvisory(
                    category="SAME OUTPUT",
                    code="UNCOMPACTED_VIEW",
                    changes_values=False,
                    summary=(
                        f"Slice view references a {_fmt_bytes(mat._store.nbytes)} parent Store while keeping "
                        f"~{kept_frac * 100:.1f}% of entries (~{_fmt_bytes(est_compact)} estimated)."
                    ),
                    detail=(
                        "Call `X = X.copy()` to transcode only the selected rows/columns into a compact Store "
                        "and allow the parent Store memory to be freed. Output values are identical."
                    ),
                )
            )

    # 2. [SAME OUTPUT] High-rank LowRankOffset accumulation
    pipes = mat._multi.pipes if mat._multi is not None else (mat._pipe,)
    max_lr_rank = 0
    for p in pipes:
        if isinstance(p.offset, LowRankOffset):
            max_lr_rank = max(max_lr_rank, p.offset.rank)
        elif isinstance(p.offset, CompositeOffset):
            for t in p.offset.terms:
                if isinstance(t, LowRankOffset):
                    max_lr_rank = max(max_lr_rank, t.rank)
    if max_lr_rank > 32:
        items.append(
            PerformanceAdvisory(
                category="SAME OUTPUT",
                code="HIGH_RANK_OFFSET",
                changes_values=False,
                summary=f"Accumulated LowRankOffset has rank={max_lr_rank}.",
                detail=(
                    "If offsets represent per-batch or per-group vectors, pass a single GroupOffset(group_id, table) "
                    "so SpMM and variance cross-terms scale by unique groups rather than accumulated rank."
                ),
            )
        )

    # 3. [INFO — ORDER MATTERS] Column scaling inside `phi_core` before a nonlinear op (`TIER_INLINE`)
    for p in pipes:
        if p.effective_eval_mode(mat._store.max_value) == M.EVAL_INLINE:
            seen_colmul = False
            after_ops: list[str] = []
            for op in p.ops:
                if op.code == OP_COLMUL:
                    seen_colmul = True
                elif seen_colmul:
                    after_ops.append(OP_NAMES.get(op.code, "op"))
            nl_desc = ", ".join(after_ops) if after_ops else "nonlinear transform"
            items.append(
                PerformanceAdvisory(
                    category="INFO — ORDER MATTERS",
                    code="COLMUL_BEFORE_NONLINEAR",
                    changes_values=True,
                    summary=f"Column-wise scaling precedes `{nl_desc}`, requiring per-entry evaluation.",
                    detail=(
                        f"Because each column has its own multiplier inside `{nl_desc}`, values cannot share a "
                        f"64-entry per-row lookup table. Note: applying `{nl_desc}` before column scaling is NOT "
                        f"mathematically equivalent (by nonlinearity / Jensen's inequality) and would change "
                        f"computed values; keep the current order if `{nl_desc}(X * c)` is intended."
                    ),
                )
            )
            break

    # 4. [INFO — ORDER MATTERS] Multi-formula `vstack` dispatch (`P > 1`)
    if mat._multi is not None:
        P = mat._multi.n_pipes
        items.append(
            PerformanceAdvisory(
                category="INFO — ORDER MATTERS",
                code="MULTI_FORMULA_PARTITIONS",
                changes_values=True,
                summary=f"Matrix combines {P} distinct row-wise nonlinear formulas across {R:,} rows.",
                detail=(
                    "Row batches are bucket-grouped by formula before kernel execution. Applying a single shared "
                    "nonlinear formula across rows runs in a single kernel pass, though changing row formulas "
                    "alters values on those sections."
                ),
            )
        )

    _ = C
    return PerformanceReport(tuple(items))


def _build_diagnostics(mat: Any) -> str:
    """Return a privacy-safe technical diagnostic summary suitable for pasting into bug reports.

    Guaranteed NEVER to include feature/column names, row/cell IDs, group labels, file paths, or data values.
    """
    from . import __version__

    st = mat._store
    nnz_s = st.nnz
    bpn = (st.data_bytes * 8.0 / nnz_s) if nnz_s > 0 else 0.0
    feats = cpu_features()
    p_workers, p_active, p_peak, p_calls = M.pool_stats()

    tile_suffix = f", tile_height={st.tile_height} (grid_rows={st.grid_rows:,})" if st.tile_height > 1 else ""
    lines = [
        "SSCMDiagnostics (privacy-safe: contains zero dataset labels, paths, or values)",
        f"  versions     : sscm={__version__}, python={sys.version.split()[0]}, numpy={np.__version__}, scipy={scipy.__version__}",
        f"  platform     : os={platform.system()}-{platform.release()}, arch={feats['arch']}, active_isa={active_isa()}",
        f"  runtime      : threads={get_num_threads()} (pool_workers={p_workers}, peak_active={p_peak}, calls={p_calls}), decode_limit={_memory.get_decode_limit()!r}",
        f"  matrix       : shape={mat.shape}, dtype={mat.dtype}, transposed={mat._T}, is_view={mat.is_view}, nbytes={mat.nbytes:,}",
        f"  store        : shape={st.shape}, nnz={nnz_s:,}, data_bytes={st.data_bytes:,}, aux_bytes={st.aux_bytes:,} ({bpn:.2f} bits/nnz)",
        f"  layout       : grid_cols={st.grid_cols}, max_value={st.max_value}, col_nnz_exact={st.col_nnz_exact}, has_row_order={st.has_row_order}{tile_suffix}",
    ]
    _ = p_active

    prov = st.provenance
    if prov is not None:
        p_parts = [
            f"origin={prov.get('origin')}",
            f"preset={prov.get('preset')}",
            f"planner={prov.get('planner')}",
            f"writer_isa={prov.get('writer_isa')}",
        ]
        st_d = prov.get("stats")
        if isinstance(st_d, dict) and "tiles" in st_d:
            t_cnts = st_d["tiles"]
            if isinstance(t_cnts, (list, tuple)) and len(t_cnts) == 3:
                p_parts.append(
                    f"tiles={list(t_cnts)} (bitmap64={t_cnts[0]}, sef64={t_cnts[1]}, absef64={t_cnts[2]})"
                )
            else:
                p_parts.append(f"tiles={t_cnts}")
        lines.append(f"  Provenance: {', '.join(p_parts)}")

    if mat._row_idx is not None or mat._col_idx is not None:
        r_desc = "all" if mat._row_idx is None else f"int64[{len(mat._row_idx)}]"
        c_desc = "all" if mat._col_idx is None else f"int64[{len(mat._col_idx)}]"
        lines.append(f"  slice_index  : rows={r_desc}, cols={c_desc}")

    def _describe_pipe(p: TransformPipeline, prefix: str) -> None:
        mode = EVAL_MODE_NAMES[p.effective_eval_mode(st.max_value)]
        op_tokens = []
        for op in p.ops:
            nm = OP_NAMES.get(op.code, f"op{op.code}")
            if op.vec is not None:
                if isinstance(op.vec, DictVec):
                    op_tokens.append(f"{nm}({op.vec.summary_tag()})")
                else:
                    op_tokens.append(f"{nm}(vec[{len(op.vec)}])")
            else:
                op_tokens.append(nm)
        ops_str = " -> ".join(op_tokens) if op_tokens else "identity"
        if p.r_post is None:
            rp_str = "None"
        elif isinstance(p.r_post, DictVec):
            rp_str = p.r_post.summary_tag()
        else:
            rp_str = f"float64[{len(p.r_post)}]"
        cp_str = "None" if p.c_post is None else f"float64[{len(p.c_post)}]"
        if p.offset is None:
            off_str = "None"
        elif isinstance(p.offset, LowRankOffset):
            off_str = f"LowRankOffset(shape={p.offset.shape}, rank={p.offset.rank})"
        elif isinstance(p.offset, GroupOffset):
            off_str = f"GroupOffset(shape={p.offset.shape}, n_groups={p.offset.n_groups}, row_scale={p.offset.row_scale is not None})"
        else:
            off_str = f"CompositeOffset(terms={len(p.offset.terms)})"
        lines.append(
            f"  {prefix:<12} : eval_tier={mode}, phi_core=[{ops_str}], r_post={rp_str}, c_post={cp_str}, offset={off_str}"
        )

    if mat._multi is None:
        _describe_pipe(mat._pipe, "pipeline")
    else:
        lines.append(f"  partitions   : n_pipes={mat._multi.n_pipes}")
        for pid, p in enumerate(mat._multi.pipes):
            nr_p = len(mat._multi.formula_out_rows[pid])
            _describe_pipe(p, f"pipe[{pid}] ({nr_p}r)")

    return "\n".join(lines)
