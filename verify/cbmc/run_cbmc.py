#!/usr/bin/env python3
"""Manifest-driven two-pass CBMC & concrete ASan/UBSan proof runner (`verify/cbmc/run_cbmc.py`, §5).

Modes:
  1. Formal CBMC Mode (default):
     - Pass A (Safety, Termination & Functional Assertions):
         cbmc --bitwuzla --bounds-check --pointer-check --memory-leak-check \
              --signed-overflow-check --undefined-shift-check --div-by-zero-check \
              --pointer-overflow-check --unwinding-assertions --unwind <K> \
              --function <harness> <defines...> <proof.c>
     - Pass B (Explicit Branch & Regime Reachability, run WITHOUT --unwinding-assertions):
         cbmc --bitwuzla --cover cover --unwind <K> \
              --function <harness> <defines...> <proof.c>
     Fails hard on any timeout, solver error, unsupported operation, failed assertion,
     unwinding assertion failure, or `< 100%` `__CPROVER_cover` reachability.

  2. Concrete Native Pre-Verification Mode (`--concrete`):
     - Compiles every selected proof suite with:
         clang -O2 -std=c11 -Wall -Wextra -Werror -ffp-contract=off \
               -fsanitize=address,undefined -fno-sanitize-recover=all \
               -DSSCM_FORCE_SCALAR=1 -DSSCM_VERIFY_SEQ=1 <defines...>
     - Executes thousands of deterministic edge-case + PRNG trials per harness and verifies
       0 compile warnings, 0 ASan/UBSan faults, and 100% `SSCM_COVER(...)` goal reachability
       cross-checked against source-level `SSCM_COVER(` counts.
"""

from __future__ import annotations

import argparse
from concurrent.futures import ThreadPoolExecutor
from dataclasses import asdict, dataclass
import hashlib
import itertools
import json
import os
from pathlib import Path
import re
try:
    import resource
except ImportError:  # Windows
    resource = None  # type: ignore[assignment]
import shutil
import signal
import subprocess
import sys
import threading
import time

_TMP_SEQ = itertools.count(1)

CBMC_DIR = Path(__file__).resolve().parent
ROOT_DIR = CBMC_DIR.parents[1]

if Path("/opt/homebrew/bin").is_dir() and "/opt/homebrew/bin" not in os.environ.get("PATH", "").split(os.pathsep):
    os.environ["PATH"] = f"/opt/homebrew/bin{os.pathsep}{os.environ.get('PATH', '')}"


@dataclass(frozen=True)
class HarnessSpec:
    function: str
    unwind: int
    fast_pr: bool = True
    extra_defines: tuple[str, ...] = ()
    unwindset: tuple[str, ...] = ()
    field_sensitivity: int | None = None


@dataclass(frozen=True)
class SuiteSpec:
    filename: str
    phase: str
    section: str
    defines: tuple[str, ...]
    harnesses: tuple[HarnessSpec, ...]
    concrete_variants: tuple[tuple[str, tuple[str, ...]], ...] = (("default", ()),)
    cbmc_only_defines: tuple[str, ...] = ()
    field_sensitivity: int | None = None


# Exact verified loop bounds for small-store harnesses (`N <= 5, G <= 6, S <= 3, m_tile <= 24, max_v <= 15`)
# verified 100% sound by `--unwinding-assertions` in Pass A while keeping outer `unwind` at `7..14`.
def make_small_store_unwindset(
    max_m: int = 17,
    max_memcpy: int = 14,
    max_pdep: int | None = None,
    *,
    oracle_tile: bool = False,
    max_n: int = 5,
    max_g: int = 6,
    max_s: int = 3,
    max_f_mem: int = 20,
    max_k: int = 6,
) -> tuple[str, ...]:
    mp = max_pdep if max_pdep is not None else max_m
    nb = max_n + 1
    gb = max_g + 1
    sb = max_s + 1
    int_mem_b = max_f_mem
    zero_typed_b = max(max_f_mem, 49)
    fast_tile_b = max(max_k, max_m, sb, 3)
    spmm_inner_bounds = tuple(
        entry
        for pfx in ("f32", "f64")
        for entry in (
            f"sscm_spmm_add_row_{pfx}.0:{max_k}",
            f"sscm_spmm_madd_row_{pfx}.0:{max_k}",
            *(f"sscm_matmul_fast_tile_{pfx}.{i}:{fast_tile_b}" for i in range(47)),
            *(f"sscm_rmatmul_fast_row_{pfx}.{i}:{max_k}" for i in (0, 1, 4, 7, 9, 11, 13, 16, 18, 20)),
            *(f"sscm_rmatmul_fast_row_{pfx}.{i}:{max_m}" for i in (2, 6, 8, 10, 12, 14, 15, 17, 19, 21)),
            *(f"sscm_rmm_seg_row_{pfx}.{i}:{max_k}" for i in (0, 3, 6, 8, 9, 11, 13, 15, 17, 19, 22, 24, 26)),
            *(f"sscm_rmm_seg_row_{pfx}.{i}:{max_m}" for i in (1, 5, 7, 10, 12, 14, 16, 18, 20, 21, 23, 25, 27)),
        )
    )
    reduce_inner_bounds = (
        *(f"sscm_reduce_item.{i}:{gb}" for i in (0, 1, 22, 23, 24, 28, 37, 48, 52, 53, 54, 55, 56, 57)),
        *(
            f"sscm_reduce_item.{i}:{max_m}"
            for i in (3, 4, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15, 16, 17, 25, 26, 27, 29, 30, 32, 35, 36, 38, 39, 40, 43, 44, 45, 46, 47, 49)
        ),
        f"sscm_reduce_item.51:{nb}",
        *(
            f"sscm_group_reduce_row.{i}:{max_m}"
            for i in (0, 1, 2, 3, 4, 5, 7, 9, 10, 11, 12, 14, 16, 17, 18, 19, 20, 21, 22, 25, 26, 27, 28, 29, 30, 32, 33, 34, 35, 37, 38, 39, 40, 43, 44, 45, 47, 48, 49, 50, 52)
        ),
        *(f"sscm_group_reduce_row.{i}:{gb}" for i in (36, 46, 51)),
    )
    decode_bounds = (
        (
            f"sscm_rec_open_impl.0:{sb}",
            f"sscm_values_from_vh.0:{max_m}",
            f"sscm_values_from_vh.1:{max_m}",
            f"sscm_vchunk_gt1.0:{max_m}",
            f"sscm_tile.0:{max_m}",
            f"sscm_tile.1:{max_m}",
            f"sscm_vrec_seek_many.0:{max_m}",
            f"sscm_vrec_seek_many.1:{max_m}",
        )
        if oracle_tile
        else (
            f"sscm_rec_open_impl.0:{sb}",
            f"sscm_rec_open_impl.1:{sb}",
            f"sscm_values_from_vh.0:{max_m}",
            "sscm_values_from_vh.1:6",
            f"sscm_values_from_vh.2:{max_m}",
            "sscm_values_from_vh.3:2",
            "sscm_planes_to_u32_direct.0:6",
            f"sscm_planes_to_u32_direct.1:{max_m}",
            "sscm_vchunk_gt1.0:6",
            f"sscm_vchunk_gt1.1:{max_m}",
            f"sscm_tile.0:{max_m}",
            f"sscm_tile.1:{max_m}",
            "sscm_validate_vblock.0:2",
            "sscm_validate_vblock.1:6",
            "sscm_validate_vblock.2:2",
            f"sscm_validate_vblock.3:{max_m}",
            "sscm_validate_vblock.4:6",
            f"sscm_validate_vblock.5:{max_m}",
            f"sscm_deep_val_item.0:{max_m}",
            f"sscm_deep_val_item.1:{sb}",
            f"sscm_deep_val_item.2:{nb}",
            f"sscm_validate_grid_rows.0:{gb}",
            "sscm_validate_grid_rows.1:5",
            f"sscm_validate_grid_rows.2:{gb}",
        )
    )
    return (
        f"pdep64.0:{mp}",
        "sscm_cbmc_memchr.0:18",
        f"memcpy.0:{max_memcpy}",
        f"memset.0:{max_memcpy}",
        f"cbmc_memcpy_f64_from_f64.0:{max_f_mem}",
        f"cbmc_memcpy_f64_from_any.0:{max_f_mem}",
        f"cbmc_memcpy_any_from_f64.0:{max_f_mem}",
        f"cbmc_memcpy_f32_from_f32.0:{max_f_mem}",
        f"cbmc_memcpy_f32_from_any.0:{max_f_mem}",
        f"cbmc_memcpy_any_from_f32.0:{max_f_mem}",
        f"cbmc_memset_f64.0:{max_f_mem}",
        f"cbmc_memset_f32.0:{max_f_mem}",
        f"cbmc_memcpy_u64.0:{int_mem_b}",
        f"cbmc_memcpy_i64.0:{int_mem_b}",
        f"cbmc_memcpy_u32.0:{int_mem_b}",
        f"cbmc_memcpy_i32.0:{int_mem_b}",
        f"cbmc_memcpy_u16.0:{int_mem_b}",
        f"cbmc_memcpy_i16.0:{int_mem_b}",
        f"cbmc_memset_u64.0:{int_mem_b}",
        f"cbmc_memset_i64.0:{int_mem_b}",
        f"cbmc_memset_u32.0:{int_mem_b}",
        f"cbmc_memset_i32.0:{int_mem_b}",
        f"cbmc_memset_u16.0:{int_mem_b}",
        f"cbmc_memset_i16.0:{int_mem_b}",
        *(f"sscm_zero_typed.{i}:{zero_typed_b}" for i in range(7)),
        "sscm_eval_core_only.0:1",
        "sscm_seek_seg_entries.0:5",
        "sscm_seek_seg_entries.1:5",
        "sscm_seek_seg_entries.2:5",
        *(f"cbmc_build_store_from_oracle.{i}:{max(nb, gb, sb)}" for i in range(20)),
        f"cbmc_gen_perm_i32.0:{gb}",
        f"cbmc_gen_perm_i32.1:{gb}",
        f"cbmc_gen_perm_i32.2:{gb}",
        f"cbmc_gen_perm_i32.3:{max_g}",
        f"cbmc_gen_perm_i32.4:{gb}",
        f"cbmc_gen_perm_i64.0:{nb}",
        f"cbmc_gen_perm_i64.1:{nb}",
        f"cbmc_gen_perm_i64.2:{nb}",
        f"cbmc_init_view.0:{nb}",
        f"cbmc_init_view.1:{nb}",
        f"cbmc_init_view.2:{gb}",
        f"cbmc_init_view.3:{sb}",
        f"cbmc_init_view.4:{gb}",
        f"cbmc_init_view.5:{gb}",
        f"cbmc_init_view.6:{gb}",
        f"cbmc_init_view.7:{gb}",
        f"cbmc_init_view.8:{gb}",
        f"cbmc_init_view.9:{gb}",
        f"cbmc_init_view.10:{gb}",
        f"cbmc_init_view.11:{sb}",
        f"cbmc_init_view.12:{gb}",
        f"cbmc_init_view.13:{sb}",
        f"cbmc_init_view.14:{gb}",
        "cbmc_oracle_eval_view.0:4",
        f"cbmc_oracle_eval_view.1:{gb}",
        f"cbmc_oracle_eval_view.2:{nb}",
        f"sscm_eval_lut_chunk_f64.0:{max_m}",
        f"sscm_eval_lut_chunk_f32.0:{max_m}",
        f"sscm_eval_chunk_ex_f64.0:{max_m}",
        f"sscm_eval_gt1_f64.0:{max_m}",
        f"sscm_eval_gt1_f32.0:{max_m}",
        f"sscm_eval_tile_inline_chunk_f64.0:{max_m}",
        f"sscm_tr_get_row.0:{max_m}",
        f"sscm_tr_get_row.1:{sb}",
        f"sscm_tr_get_row.2:{max_m}",
        f"sscm_tr_get_row.3:{max_m}",
        f"sscm_tr_get_row.4:{max_m}",
        f"sscm_tr_get_row.5:{max_m}",
        f"sscm_tr_get_row.6:{sb}",
        f"sscm_tr_get_row.7:{sb}",
        f"sscm_tr_get_row.8:{max_m}",
        f"sscm_tr_get_row.9:{max_m}",
        f"sscm_tr_get_row.10:{sb}",
        "sscm_tr_get_row.11:5",
        f"sscm_tr_get_row.12:{max_m}",
        f"sscm_tr_get_row.13:{max_m}",
        f"sscm_tr_get_row.14:{max_m}",
        f"sscm_transcode_item.2:{sb}",
        *spmm_inner_bounds,
        *reduce_inner_bounds,
        "sscm_spgemm_item_tr.1:2",
        f"sscm_rvec_exp_check.0:{nb}",
        f"sscm_can_factor_cpost_view.0:{gb}",
        f"sscm_can_factor_cpost_view.1:{sb}",
        f"sscm_umat_f64_in_band.0:{max_k}",
        f"sscm_umat_f64_in_band.1:{nb}",
        f"sscm_spmm_rvec_max_bexp.0:{nb}",
        f"sscm_spmm_cpost_max_bexp.0:{gb}",
        f"sscm_spmm_cpost_max_bexp.1:{gb}",
        f"sscm_spmm_cpost_max_bexp.2:{sb}",
        f"sscm_spmm_rvec_minmax.0:{nb}",
        f"sscm_spmm_cvec_minmax.0:{gb}",
        f"sscm_spmm_cvec_minmax.1:{gb}",
        f"sscm_spmm_cvec_minmax.2:{sb}",
        "sscm_spmm_view_amp_ok.0:2",
        f"sscm_spmm_stored_is_logical_asc.0:{gb}",
        f"sscm_spmm_stored_is_logical_asc.1:{sb}",
        f"sscm_spmm_dense_rhs_in_band.0:{max_k}",
        f"sscm_spmm_dense_rhs_in_band.1:{gb}",
        f"sscm_spmm_dense_rhs_in_band.2:{max_k}",
        f"sscm_spmm_dense_rhs_in_band.3:{gb}",
        f"sscm_spmm_sparse_rhs_in_band.0:{max_m}",
        f"sscm_spmm_sparse_rhs_in_band.1:{max_m}",
        f"sscm_spmm_logical_emit_small64.0:{gb}",
        f"sscm_spmm_logical_item.0:{max_m}",
        f"sscm_spmm_logical_item.1:{sb}",
        f"sscm_spmm_logical_item.2:{max_m}",
        f"sscm_spmm_logical_item.3:{max_k}",
        f"sscm_spmm_logical_item.4:{max_k}",
        f"sscm_spmm_logical_item.5:{max_k}",
        f"sscm_spmm_logical_item.6:{max_k}",
        f"sscm_spmm_logical_item.7:{gb}",
        f"sscm_spmm_logical_item.8:{nb}",
        "sscm_matmul_logical_order.0:2",
        "sscm_matmul_sparse_logical_order.0:2",
        f"sscm_matmul.0:{nb}",
        f"sscm_matmul.1:{max_k}",
        f"sscm_matmul.2:{max_k}",
        f"sscm_matmul.3:{gb}",
        f"sscm_matmul.4:{sb}",
        f"sscm_matmul.5:{max_k}",
        f"sscm_matmul.6:{gb}",
        "sscm_matmul.7:2",
        "sscm_matmul.8:2",
        "sscm_matmul_sparse_fast_row_f32.2:2",
        "sscm_matmul_sparse_fast_row_f32.11:2",
        f"sscm_matmul_sparse_fast_row_f32.12:{sb}",
        "sscm_rmatmul_fast_row_f32.3:2",
        "sscm_rmatmul_fast_row_f32.5:65",
        "sscm_rmatmul_fast_row_f32.22:2",
        f"sscm_rmatmul_fast_row_f32.23:{sb}",
        "sscm_rmm_seg_row_f32.2:2",
        "sscm_rmm_seg_row_f32.4:65",
        "sscm_rmm_seg_row_f32.28:2",
        "sscm_rmm_seg_run_f32.13:2",
        "sscm_matmul_sparse_fast_row_f64.2:2",
        "sscm_matmul_sparse_fast_row_f64.11:2",
        f"sscm_matmul_sparse_fast_row_f64.12:{sb}",
        "sscm_rmatmul_fast_row_f64.3:2",
        "sscm_rmatmul_fast_row_f64.5:65",
        "sscm_rmatmul_fast_row_f64.22:2",
        f"sscm_rmatmul_fast_row_f64.23:{sb}",
        "sscm_rmm_seg_row_f64.2:2",
        "sscm_rmm_seg_row_f64.4:65",
        "sscm_rmm_seg_row_f64.28:2",
        "sscm_rmm_seg_run_f64.13:2",
        f"sscm_matmul_item_tr.1:{sb}",
        f"sscm_rmatmul_item_tr.0:{sb}",
        f"sscm_rmm_tr_dec_item.8:{sb}",
        "sscm_rmatmul.1:65",
        "sscm_rmatmul.8:65",
        "sscm_rmatmul.12:5",
        "sscm_rmatmul.14:5",
        "sscm_rmatmul.17:5",
        "sscm_rmatmul.19:5",
        "sscm_rmatmul.23:5",
        "sscm_rmatmul.25:5",
        "sscm_rmatmul.27:5",
        "sscm_sort_spa_cols.3:257",
        "sscm_sort_spa_cols.7:257",
        "sscm_spgemm_item.2:2",
        "sscm_rmatmul_sparse_item.1:2",
        "sscm_tr_matmul_row_fast_f32.2:2",
        f"sscm_tr_spmm_sparse_row_fast_f32.0:{max_k}",
        f"sscm_tr_spmm_sparse_row_fast_f32.1:{max_m}",
        "sscm_tr_spmm_sparse_row_fast_f32.2:2",
        "sscm_tr_rmatmul_row_fast_f32.2:2",
        "sscm_tr_matmul_row_fast_f64.2:2",
        f"sscm_tr_spmm_sparse_row_fast_f64.0:{max_k}",
        f"sscm_tr_spmm_sparse_row_fast_f64.1:{max_m}",
        "sscm_tr_spmm_sparse_row_fast_f64.2:2",
        "sscm_tr_rmatmul_row_fast_f64.2:2",
        "sscm_rsp_tr_core.1:2",
        f"sscm_rsp_tr_core.0:{max_m}",
        f"sscm_rsp_tr_core.2:{gb}",
        f"sscm_rsp_tr_core.3:{max_m}",
        f"sscm_rsp_tr_core.4:{sb}",
        f"sscm_rsp_tr_core.5:{gb}",
        f"sscm_rsp_tr_core.6:{max_m}",
        f"sscm_rsp_tr_core.7:{nb}",
        *(
            entry
            for pfx in ("f32", "f64")
            for entry in (
                f"sscm_rmm_seg_flush_{pfx}.0:{max_k}",
                f"sscm_rmm_seg_flush_{pfx}.1:{max_k}",
                f"sscm_rmm_seg_flush_{pfx}.2:{gb}",
                f"sscm_rmm_seg_run_{pfx}.0:{gb}",
                f"sscm_rmm_seg_run_{pfx}.2:{nb}",
                f"sscm_rmm_seg_run_{pfx}.3:{nb}",
                f"sscm_rmm_seg_run_{pfx}.4:{max_k}",
                f"sscm_rmm_seg_run_{pfx}.5:{max_m}",
                f"sscm_rmm_seg_run_{pfx}.6:{max_m}",
                f"sscm_rmm_seg_run_{pfx}.7:{max_k}",
                f"sscm_rmm_seg_run_{pfx}.8:{max_m}",
                f"sscm_rmm_seg_run_{pfx}.9:{nb}",
                f"sscm_rmm_seg_run_{pfx}.10:4",
                f"sscm_rmm_seg_run_{pfx}.11:{nb}",
                f"sscm_rmm_seg_run_{pfx}.12:{max_k}",
                f"sscm_rmm_seg_run_{pfx}.14:{max_m}",
                f"sscm_rmm_seg_run_{pfx}.15:{nb}",
                f"sscm_rmm_tr_acc_panels_{pfx}.0:{max_k}",
                f"sscm_rmm_tr_acc_panels_{pfx}.1:{max_m}",
                f"sscm_rmm_tr_acc_panels_{pfx}.2:{max_k}",
                f"sscm_rmm_tr_acc_panels_{pfx}.3:{max_k}",
                f"sscm_rmm_tr_acc_panels_{pfx}.4:{gb}",
                f"sscm_rmm_tr_acc_panels_{pfx}.5:4",
                f"sscm_matmul_sparse_fast_row_{pfx}.0:{max_k}",
                f"sscm_matmul_sparse_fast_row_{pfx}.1:{max_m}",
                f"sscm_matmul_sparse_fast_row_{pfx}.3:{max_k}",
                f"sscm_matmul_sparse_fast_row_{pfx}.4:{max_m}",
                f"sscm_matmul_sparse_fast_row_{pfx}.5:{max_k}",
                f"sscm_matmul_sparse_fast_row_{pfx}.6:{max_m}",
                f"sscm_matmul_sparse_fast_row_{pfx}.7:{max_k}",
                f"sscm_matmul_sparse_fast_row_{pfx}.8:{max_m}",
                f"sscm_matmul_sparse_fast_row_{pfx}.9:{max_k}",
                f"sscm_matmul_sparse_fast_row_{pfx}.10:{max_m}",
            )
        ),
        f"sscm_matmul_item.2:{max_k}",
        f"sscm_matmul_item.3:{max_k}",
        f"sscm_matmul_item.4:{max_k}",
        f"sscm_matmul_item.5:{gb}",
        f"sscm_matmul_item.6:{max_m}",
        f"sscm_matmul_item.8:{nb}",
        f"sscm_matmul_item_tr.0:{nb}",
        f"sscm_matmul_item_tr.2:{nb}",
        f"sscm_matmul_item_tr.3:{max_k}",
        f"sscm_matmul_item_tr.4:{max_k}",
        f"sscm_matmul_item_tr.5:{max_k}",
        f"sscm_matmul_item_tr.6:{gb}",
        f"sscm_matmul_item_tr.7:{max_m}",
        f"sscm_matmul_item_tr.8:{nb}",
        f"sscm_matmul_sparse_item.0:{nb}",
        f"sscm_matmul_sparse_item.1:{gb}",
        f"sscm_matmul_sparse_item.2:{max_k}",
        f"sscm_matmul_sparse_item.3:{gb}",
        f"sscm_matmul_sparse_item.4:{max_m}",
        f"sscm_matmul_sparse_item.6:{nb}",
        f"sscm_matmul_sparse_item_tr.0:{gb}",
        f"sscm_matmul_sparse_item_tr.1:{max_k}",
        f"sscm_matmul_sparse_item_tr.2:{gb}",
        f"sscm_matmul_sparse_item_tr.3:{max_m}",
        f"sscm_matmul_sparse_item_tr.4:{nb}",
        f"sscm_rmatmul_sparse_item.0:{max_m}",
        f"sscm_rmatmul_sparse_item.2:{gb}",
        f"sscm_rmatmul_sparse_item.3:{max_m}",
        f"sscm_rmatmul_sparse_item.5:{nb}",
        f"sscm_rmatmul_sparse_item.6:{gb}",
        f"sscm_rmatmul_sparse_item.7:{max_m}",
        f"sscm_rmatmul_sparse_item.8:{nb}",
        f"sscm_rmm_open_item.0:{nb}",
        f"sscm_rmm_tr_plan_win.0:{nb}",
        f"sscm_rmm_tr_plan_win.1:{nb}",
        f"sscm_rmm_tr_plan_win.2:{nb}",
        f"sscm_rmm_tr_plan_win.3:{nb}",
        f"sscm_rmm_tr_plan_win.4:{nb}",
        f"sscm_rmm_tr_scat_item.0:{max_m * sb}",
        f"sscm_rmm_tr_scat_item.1:{max_m * sb}",
        f"sscm_rmm_tr_dec_item.0:{max_m}",
        f"sscm_rmm_tr_dec_item.1:{max_m}",
        f"sscm_rmm_tr_dec_item.2:{sb}",
        f"sscm_rmm_tr_dec_item.3:{gb}",
        f"sscm_rmm_tr_dec_item.4:{max_m}",
        f"sscm_rmm_tr_dec_item.5:{max_m}",
        f"sscm_rmm_tr_dec_item.6:{max_m}",
        f"sscm_rmm_tr_dec_item.7:{max_m}",
        f"sscm_rmm_tr_dec_item.9:{gb}",
        f"sscm_rmatmul_tr_fast.0:{gb}",
        f"sscm_rmatmul_tr_fast.1:{sb}",
        "sscm_rmatmul_tr_fast.2:4",
        f"sscm_rmatmul_tr_fast.3:{sb}",
        "sscm_rmatmul_tr_fast.4:5",
        "sscm_rmatmul_tr_fast.5:5",
        "sscm_rmatmul_tr_fast.6:3",
        f"sscm_gram_csr_item.0:{gb}",
        f"sscm_gram_csr_item.1:{gb}",
        f"sscm_gram_csr_item.2:{gb}",
        f"sscm_gram_csr_item.3:{gb}",
        f"sscm_gram_csr_item.4:{gb}",
        f"sscm_gram_csr_item.5:{nb}",
        f"sscm_gram_csr.0:{gb}",
        f"sscm_gram_csr.1:{gb}",
        f"sscm_gram_csr.2:{gb}",
        f"sscm_spgemm_item.0:{max_m}",
        f"sscm_spgemm_item.1:{max_m}",
        f"sscm_spgemm_item.4:{max_k}",
        f"sscm_spgemm_item.5:{gb}",
        f"sscm_spgemm_item.6:{max_m}",
        f"sscm_spgemm_item.8:{nb}",
        f"sscm_spgemm_item_tr.0:{max_m}",
        f"sscm_spgemm_item_tr.2:{max_k}",
        f"sscm_spgemm_item_tr.3:{gb}",
        f"sscm_spgemm_item_tr.4:{max_m}",
        f"sscm_spgemm_item_tr.5:{nb}",
        *(f"sscm_reduce_item_tr.{i}:{max_m}" for i in (2, 3, 4, 5, 7, 12)),
        f"sscm_reduce_item_tr.8:{gb}",
        *(f"sscm_reduce_item_tr.{i}:{gb}" for i in (0, 1, 13, 14, 15, 16, 17, 18)),
        *(f"sscm_reduce_item_tr.{i}:{nb}" for i in (9, 10, 11)),
        *(f"sscm_reduce_u64_item_tr.{i}:{max_m}" for i in (0, 1, 2)),
        f"sscm_reduce_u64_item_tr.3:{sb}",
        *(f"sscm_reduce_u64_item_tr.{i}:{gb}" for i in (4, 5, 6, 7)),
        f"sscm_csr_cnt_item_tr.0:{max_m}",
        f"sscm_csr_cnt_item_tr.1:{sb}",
        f"sscm_csr_cnt_item_tr.2:{nb}",
        *(f"sscm_csc_win_item_tr.{i}:{max_m}" for i in (0, 1, 5)),
        f"sscm_csc_win_item_tr.3:{gb}",
        f"sscm_csc_win_item_tr.4:{gb}",
        f"sscm_csc_win_item_tr.6:{nb}",
        *(f"sscm_csc_win_item.{i}:{max_m}" for i in (0, 1, 2, 3, 4, 6)),
        f"sscm_csc_win_item.5:{gb}",
        f"sscm_csc_win_item.8:{nb}",
        *(f"sscm_csr_decode_row_tr.{i}:{max_m}" for i in (0, 1, 3)),
        f"sscm_reduce_item_tr.6:{sb}",
        f"sscm_csc_win_item_tr.2:{sb}",
        f"sscm_dense_item_tr.8:{sb}",
        "sscm_reduce.16:5",
        f"sscm_reduce_u64_item.4:{sb}",
        "sscm_reduce_u64.6:5",
        f"sscm_scan_sub_item.1:{sb}",
        f"sscm_scan_sub_item.4:{sb}",
        "sscm_scan_store_subset.3:5",
        f"sscm_scan_raw_item_tr.1:{sb}",
        f"sscm_scan_raw_item.1:{sb}",
        "sscm_scan_raw.7:5",
        "sscm_reduce_item.2:3",
        "sscm_reduce_item.5:2",
        "sscm_reduce_item.18:2",
        "sscm_reduce_item.19:3",
        "sscm_reduce_item.20:4",
        "sscm_reduce_item.21:4",
        "sscm_reduce_item.31:2",
        "sscm_reduce_item.33:2",
        "sscm_reduce_item.34:65",
        "sscm_reduce_item.41:2",
        "sscm_reduce_item.42:65",
        "sscm_reduce_item.50:4",
        f"sscm_topn_item.3:{sb}",
        "sscm_topn_item.5:64",
        "sscm_topn_item.7:2",
        f"sscm_topn_item.11:{sb}",
        "sscm_topn_proc_row_sids.4:64",
        f"sscm_group_reduce_item_tr.4:{sb}",
        f"sscm_group_reduce_item_tr.17:{sb}",
        f"sscm_group_reduce_row_raw_u32.8:{sb}",
        f"sscm_group_reduce_row.6:{sb}",
        f"sscm_group_reduce_row.8:{sb}",
        f"sscm_group_reduce_row.13:{sb}",
        "sscm_group_reduce_row.15:2",
        "sscm_group_reduce_row.23:2",
        f"sscm_group_reduce_row.24:{sb}",
        f"sscm_group_reduce_row.31:{sb}",
        "sscm_group_reduce_row.41:2",
        "sscm_group_reduce_row.42:65",
        f"sscm_group_reduce_row.53:{sb}",
        "sscm_group_reduce.11:5",
        "sscm_group_reduce.12:5",
        "sscm_group_reduce_item.2:2",
        "sscm_group_reduce_item.4:2",
        "sscm_group_reduce_item.6:2",
        "sscm_group_reduce_item.10:2",
        "sscm_group_reduce_item.12:2",
        "sscm_group_reduce_item.14:2",
        "sscm_group_reduce_item.20:2",
        "sscm_group_reduce_item.22:2",
        "sscm_group_reduce_item.24:2",
        "sscm_reduce_proc_row_sids.6:2",
        "sscm_capi_parallel_for_core.2:5",
        f"sscm_capi_decode_row_f64.0:{max_m}",
        f"sscm_capi_decode_row_f64.1:{max_m}",
        f"sscm_capi_decode_row_f64.2:{sb}",
        f"sscm_capi_decode_row_f64.3:{max_m}",
        f"sscm_capi_decode_row_f64.4:{max_m}",
        f"sscm_capi_decode_row_f64.5:{max_m}",
        f"sscm_capi_decode_row_f64.6:{max_m}",
        f"sscm_capi_decode_row_f64.7:{max_m}",
        f"sscm_capi_decode_row_f64.8:{max_m}",
        f"sscm_capi_decode_row_f64.9:{max_m}",
        f"sscm_capi_decode_row_f64.10:{max_m}",
        f"sscm_capi_decode_row_f64.11:{max_m}",
        "sscm_capi_decode_row_f64.12:2",
        f"sscm_capi_decode_row_f64.13:{sb}",
        f"sscm_capi_decode_row_f64.14:{gb}",
        f"sscm_capi_decode_row_f64.15:{max_m}",
        f"sscm_capi_decode_row_f64.16:{sb}",
        f"sscm_capi_decode_row_f64.17:{max_m}",
        f"sscm_capi_decode_row_f64.18:{max_m}",
        f"sscm_capi_decode_row_f64.19:{max_m}",
        "sscm_capi_decode_row_f64.20:2",
        f"sscm_capi_decode_row_f64.21:{max_m}",
        f"sscm_capi_decode_row_f64.22:{max_m + 1}",
        f"sscm_capi_decode_row_f64.23:{gb}",
        f"sscm_capi_decode_row_f64.24:{max_m}",
        "sscm_csr_decode_row_b1.1:2",
        "sscm_csr_decode_row_b1.6:2",
        f"sscm_csr_decode_row_b1.7:{sb}",
        f"sscm_csr_cnt_item.2:{sb}",
        "sscm_csr_decode_row_tr.2:2",
        f"sscm_build_csc_seek_plan.1:{sb}",
        f"sscm_csc_win_item.7:{sb}",
        "sscm_dense_item.16:2",
        "sscm_dense_item.19:2",
        "sscm_dense_item.21:2",
        "sscm_dense_item.25:2",
        f"sscm_dense_item.26:{sb}",
        "sscm_tr_dense_row_uniform_f32.2:2",
        "sscm_tr_dense_row_uniform_f64.2:2",
        "sscm_merge_enc_stats.1:65",
        "sscm_matmul_item.0:3",
        "sscm_matmul_item.1:4",
        f"sscm_matmul_item.7:{sb}",
        f"sscm_matmul.4:{sb}",
        f"sscm_matmul_sparse_item.5:{sb}",
        f"sscm_rmatmul_item.6:{sb}",
        f"sscm_rmatmul.5:{sb}",
        "sscm_rmatmul.7:2",
        f"sscm_spgemm_item.3:{sb}",
        f"sscm_spgemm_item.7:{sb}",
        f"sscm_rmatmul_sparse_item.4:{sb}",
        f"sscm_plan_vblock_direct.0:{max_m}",
        f"sscm_plan_vblock_direct.1:{max_m}",
        "sscm_plan_vblock_direct.2:4",
        "sscm_plan_vblock_direct.3:6",
        f"sscm_put_vblock.0:{max_m}",
        "sscm_put_vblock.1:2",
        "sscm_put_vblock.2:6",
        f"sscm_put_vblock.3:{max_m}",
        "sscm_put_vblock.4:2",
        f"sscm_put_vblock.5:{max_m}",
        "sscm_put_vblock.6:2",
        "sscm_put_vblock.7:2",
        "sscm_put_vblock.8:2",
        f"sscm_put_vblock.9:{max_m}",
        f"sscm_put_vblock.10:{max_m}",
        "sscm_put_vblock.11:2",
        "sscm_put_vblock.12:2",
        "sscm_put_vblock.13:2",
        f"sscm_put_vblock.14:{max_m}",
        f"sscm_put_vblock.15:{max_m}",
        f"sscm_put_vblock.16:{max_m}",
        f"sscm_encode_row_from_sorted_st.0:{max_m}",
        f"sscm_encode_row_from_sorted_st.1:{sb}",
        f"sscm_encode_row_from_sorted_st.2:{sb}",
        f"sscm_encode_row_from_sorted_st.3:{sb}",
        f"sscm_encode_row_from_sorted_st.4:{sb}",
        "sscm_encode_csr_payload.0:2",
        "sscm_encode_csr_payload.1:2",
        "sscm_encode_csr_payload.2:2",
        "sscm_encode_csr_payload.3:2",
        f"sscm_encode_csr_payload_tr.0:{sb + 1}",
        "sscm_encode_csr_payload_tr.1:2",
        "sscm_encode_csr_payload_tr.2:2",
        "sscm_encode_csr_payload_tr.3:2",
        "sscm_encode_csr_payload_tr.4:2",
        f"sscm_enc_csr_item.0:{max(nb, gb, max_m)}",
        f"sscm_enc_csr_item.1:{max(nb, gb, max_m)}",
        f"sscm_enc_csr_item.2:{max(nb, gb, max_m)}",
        "sscm_enc_csr_gr_item.0:5",
        f"sscm_enc_csr_gr_item.1:{gb}",
        "sscm_enc_csr_gr_item.2:5",
        "sscm_enc_csr_gr_item.3:17",
        "sscm_enc_csr_gr_item.4:5",
        f"sscm_sort_kv64_insertion.0:{max_m}",
        f"sscm_sort_kv64_insertion.1:{max_m}",
        f"sscm_dedup_kv64.0:{max_m}",
        f"sscm_build_aux.0:{nb}",
        f"sscm_build_aux.1:{nb}",
        f"sscm_build_aux.2:{nb}",
        "sscm_build_aux.3:8",
        "sscm_build_aux.4:5",
        f"sscm_build_aux.5:{sb}",
        "sscm_build_aux.6:7",
        "sscm_build_aux.7:7",
        "sscm_build_aux.8:7",
        f"sscm_lfor64_encode.0:{nb}",
        f"sscm_lfor64_encode.1:{nb + 1}",
        f"sscm_lfor64_encode.2:{nb + 1}",
        f"sscm_lfor64_init.0:{nb + 1}",
        f"sscm_pfor64_encode_any.0:{gb}",
        f"sscm_pfor64_encode_any.1:{gb}",
        f"sscm_pfor64_encode_any.2:{gb}",
        f"sscm_pfor64_encode_any.3:{gb}",
        f"sscm_pfor64_encode_any.4:{gb}",
        f"sscm_pfor64_encode_any.5:{gb}",
        f"sscm_pfor64_encode_any.6:{gb}",
        f"sscm_pfor64_encode_any.7:{gb}",
        f"sscm_pfor64_encode_any.8:{gb}",
        f"sscm_pfor64_encode_any.9:{gb}",
        f"sscm_pfor64_init.1:{gb}",
        f"sscm_pfor64_init.2:{gb}",
        f"sscm_pfor64_init.3:{gb}",
        *(f"sscm_sos_encode_with_mode.{i}:{max(gb, sb + 2)}" for i in range(8)),
        "sscm_init_aux_store.2:8",
        "sscm_init_aux_store.3:3",
        f"sscm_init_aux_store.4:{sb}",
        "sscm_init_aux_store.7:8",
        "sscm_init_aux_store.8:18",
        f"sscm_init_aux_store.9:{nb}",
        f"sscm_init_aux_store.12:{nb}",
        f"sscm_init_aux_store.13:{gb}",
        f"sscm_sos_init.1:{gb}",
        "sscm_sos_init.2:6",
        f"sscm_sos_init.3:{sb + 2}",
        f"sscm_sos_init.4:{sb + 1}",
        f"sscm_sos_init.5:{gb}",
        f"sscm_sos_init.6:{gb}",
        f"sscm_sos_init.7:{sb}",
        f"sscm_sos_init.8:{sb + 1}",
        f"sscm_sos_init.9:{gb}",
        f"sscm_sos_init.10:{sb + 1}",
        f"sscm_sos_init.11:{gb}",
        "sscm_put_bitmap64.0:2",
        f"sscm_put_bitmap64.1:{max_m}",
        "sscm_put_bitmap64.2:2",
        "sscm_put_absef64.0:2",
        f"sscm_put_absef64.1:{max_m}",
        f"sscm_put_absef64.2:{max_m}",
        f"sscm_put_absef64.3:{max_m}",
        f"sscm_put_sef64.0:{max_m}",
        "sscm_put_sef64.1:2",
        f"sscm_put_sef64.2:{max_m}",
        *decode_bounds,
    )


SMALL_STORE_UNWINDSET: tuple[str, ...] = make_small_store_unwindset(25, 14, 25)


CBMC_MANIFEST: tuple[SuiteSpec, ...] = (
    SuiteSpec(
        filename="proof_bitio_and_sef_l.c",
        phase="Phase 3",
        section="§5.1.1",
        defines=(),
        harnesses=(
            HarnessSpec("harness_bitio_roundtrip_and_pad", unwind=18, fast_pr=True),
            HarnessSpec("harness_pdep_and_ctz_precond", unwind=10, fast_pr=True),
            HarnessSpec("harness_sef_l_convexity", unwind=5, fast_pr=True),
            HarnessSpec("harness_swar_esc_mask", unwind=66, fast_pr=True),
        ),
    ),
    SuiteSpec(
        filename="proof_sorts_and_variants.c",
        phase="Phase 3",
        section="§5.1.2",
        defines=(),
        cbmc_only_defines=(
            "SSCM_RADIX_BITS=2u",
            "SSCM_RADIX_PASSES32=3u",
            "SSCM_RADIX_PASSES64=4",
        ),
        harnesses=(
            HarnessSpec("harness_csr_radix_u16", unwind=5, fast_pr=True, unwindset=("memcpy.0:9", "memset.0:9")),
            HarnessSpec("harness_csr_radix_sz", unwind=5, fast_pr=True, unwindset=("memcpy.0:9", "memset.0:9")),
            HarnessSpec("harness_csr_merge2", unwind=6, fast_pr=True, unwindset=("memcpy.0:6", "memset.0:6")),
            HarnessSpec("harness_csr_u16_prefix_bound", unwind=4, fast_pr=True, unwindset=("memcpy.0:6", "memset.0:6")),
            HarnessSpec("harness_kv64_radix", unwind=5, fast_pr=True, unwindset=("memcpy.0:9", "memset.0:9")),
            HarnessSpec("harness_kv64_dedup", unwind=6, fast_pr=True, unwindset=("memcpy.0:9", "memset.0:9")),
            HarnessSpec("harness_u64_hi32_sort", unwind=5, fast_pr=True, unwindset=("memcpy.0:9", "memset.0:9")),
        ),
        concrete_variants=(
            ("default", ()),
            ("radix2", ("SSCM_RADIX_BITS=2u", "SSCM_RADIX_PASSES32=3u", "SSCM_RADIX_PASSES64=4")),
        ),
    ),
    SuiteSpec(
        filename="proof_pos_codecs.c",
        phase="Phase 3",
        section="§5.1.3",
        defines=("SSCM_BM_CP_MIN_U=64u",),
        cbmc_only_defines=("SSCM_BW_INIT_CAP=256u", "SSCM_VERIFY_BW_NO_REALLOC=1", "SSCM_VERIFY_DIRECT_PLANES=1"),
        harnesses=(
            HarnessSpec("harness_bitmap64_single", unwind=14, fast_pr=True, unwindset=("pdep64.0:14",)),
            HarnessSpec(
                "harness_bitmap64_checkpoints",
                unwind=70,
                fast_pr=False,
                extra_defines=("SSCM_POS_PART=1",),
                unwindset=(
                    "pdep64.0:65",
                    "sscm_put_bitmap64.2:3",
                    "sscm_bitmap_ids.1:3",
                    "sscm_bitmap_pop_range.0:3",
                ),
            ),
            HarnessSpec(
                "harness_bitmap64_checkpoints",
                unwind=70,
                fast_pr=False,
                extra_defines=("SSCM_POS_PART=2",),
                unwindset=(
                    "pdep64.0:65",
                    "sscm_put_bitmap64.2:3",
                    "sscm_bitmap_pop_range.0:3",
                    "sscm_bitmap_seek_many.0:4",
                    "sscm_bitmap_seek_many.1:2",
                    "sscm_bitmap_seek_many.2:4",
                    "sscm_bitmap_seek_many.4:3",
                    "ref_seek_many.1:4",
                    "harness_bitmap64_checkpoints.1:4",
                    "harness_bitmap64_checkpoints.2:4",
                    "harness_bitmap64_checkpoints.3:4",
                    "harness_bitmap64_checkpoints.4:4",
                ),
            ),
            HarnessSpec(
                "harness_sef64_single",
                unwind=7,
                fast_pr=True,
                extra_defines=("SSCM_POS_PART=1",),
                unwindset=(
                    "pdep64.0:6",
                    "sscm_sef_high_scan.2:2",
                    "sscm_sef_high_scan.3:2",
                    "sscm_sef64_get.0:2",
                    "sscm_sef64_subchunk.2:2",
                ),
            ),
            HarnessSpec(
                "harness_sef64_single",
                unwind=7,
                fast_pr=True,
                extra_defines=("SSCM_POS_PART=2",),
                unwindset=(
                    "pdep64.0:6",
                    "sscm_sef_locate_chunk.0:1",
                    "sscm_sef64_subchunk.2:2",
                    "sscm_sef64_find_in_subchunk.1:2",
                    "sscm_sef64_seek_many.0:4",
                    "sscm_sef64_seek_many.1:5",
                    "sscm_sef64_seek_many.2:4",
                    "sscm_sef64_seek_many.3:5",
                    "sscm_sef64_seek_many.4:4",
                    "ref_seek_many.1:4",
                ),
            ),
            HarnessSpec(
                "harness_sef64_checkpoints",
                unwind=68,
                fast_pr=False,
                extra_defines=("SSCM_POS_PART=1",),
                unwindset=(
                    "pdep64.0:65",
                    "sscm_sef_high_scan.2:4",
                    "sscm_sef_high_scan.3:4",
                ),
            ),
            HarnessSpec(
                "harness_sef64_checkpoints",
                unwind=68,
                fast_pr=False,
                extra_defines=("SSCM_POS_PART=2",),
                unwindset=(
                    "pdep64.0:65",
                    "sscm_ef_unpack_low.0:3",
                    "sscm_ef_unpack_low.1:3",
                    "sscm_sef64_get.0:4",
                    "sscm_sef64_subchunk.0:3",
                    "sscm_sef64_subchunk.1:3",
                    "sscm_sef64_subchunk.2:4",
                    "sscm_sef64_subchunk.3:3",
                    "harness_sef64_checkpoints.1:4",
                ),
            ),
            HarnessSpec(
                "harness_sef64_checkpoints",
                unwind=68,
                fast_pr=False,
                extra_defines=("SSCM_POS_PART=3",),
                unwindset=(
                    "pdep64.0:65",
                    "sscm_sef_locate_chunk.0:2",
                    "sscm_ef_unpack_low.0:3",
                    "sscm_ef_unpack_low.1:3",
                    "sscm_sef64_subchunk.0:3",
                    "sscm_sef64_subchunk.1:3",
                    "sscm_sef64_subchunk.2:4",
                    "sscm_sef64_subchunk.3:3",
                    "sscm_sef64_find_in_subchunk.0:3",
                    "sscm_sef64_find_in_subchunk.1:4",
                    "sscm_sef64_find_in_subchunk.2:3",
                    "sscm_sef64_seek_many.0:4",
                    "sscm_sef64_seek_many.2:4",
                    "sscm_sef64_seek_many.4:4",
                    "sscm_sef64_seek_many.5:3",
                    "ref_seek_many.1:4",
                ),
            ),
            HarnessSpec(
                "harness_absef64_single",
                unwind=7,
                fast_pr=True,
                extra_defines=("SSCM_POS_PART=1",),
                unwindset=(
                    "pdep64.0:6",
                    "sscm_sef_high_scan.2:2",
                    "sscm_sef_high_scan.3:2",
                ),
            ),
            HarnessSpec(
                "harness_absef64_single",
                unwind=7,
                fast_pr=True,
                extra_defines=("SSCM_POS_PART=2",),
                unwindset=(
                    "pdep64.0:6",
                    "sscm_sef_high_scan.2:2",
                    "sscm_sef_high_scan.3:2",
                    "sscm_sef64_get.0:2",
                    "sscm_absef64_seek_many.0:4",
                    "sscm_absef64_seek_many.2:4",
                    "sscm_absef64_seek_many.5:4",
                    "ref_seek_many.1:4",
                ),
            ),
            HarnessSpec(
                "harness_absef64_checkpoints",
                unwind=68,
                fast_pr=False,
                extra_defines=("SSCM_POS_PART=1",),
                unwindset=(
                    "pdep64.0:65",
                    "sscm_put_absef64.1:3",
                    "sscm_put_absef64.3:3",
                    "sscm_emit_iota_u32.0:4",
                    "sscm_sef_high_scan.2:4",
                    "sscm_sef_high_scan.3:4",
                ),
            ),
            HarnessSpec(
                "harness_absef64_checkpoints",
                unwind=68,
                fast_pr=False,
                extra_defines=("SSCM_POS_PART=2",),
                unwindset=(
                    "pdep64.0:65",
                    "sscm_put_absef64.1:3",
                    "sscm_put_absef64.3:3",
                    "sscm_sef64_get.0:4",
                    "sscm_absef64_seek_many.0:4",
                    "sscm_absef64_seek_many.2:4",
                    "sscm_absef64_seek_many.3:2",
                    "sscm_absef64_seek_many.4:8",
                    "sscm_absef64_seek_many.5:4",
                    "ref_seek_many.1:4",
                ),
            ),
            HarnessSpec(
                "harness_corrupt_pos_soundness",
                unwind=11,
                fast_pr=True,
                extra_defines=("SSCM_CORRUPT_POS_TAG=0",),
                unwindset=(
                    "harness_corrupt_pos_soundness.0:17",
                    "pdep64.0:8",
                    "sscm_bitmap_ids.1:2",
                    "sscm_bitmap_pop_range.0:2",
                    "sscm_bitmap_seek_many.4:2",
                ),
            ),
            HarnessSpec(
                "harness_corrupt_pos_soundness",
                unwind=11,
                fast_pr=True,
                extra_defines=("SSCM_CORRUPT_POS_TAG=1",),
                unwindset=(
                    "harness_corrupt_pos_soundness.0:17",
                    "pdep64.0:8",
                    "sscm_sef_high_scan.2:2",
                    "sscm_sef_high_scan.3:2",
                    "sscm_sef64_subchunk.2:2",
                    "sscm_sef64_find_in_subchunk.1:2",
                ),
            ),
            HarnessSpec(
                "harness_corrupt_pos_soundness",
                unwind=11,
                fast_pr=True,
                extra_defines=("SSCM_CORRUPT_POS_TAG=2",),
                unwindset=(
                    "harness_corrupt_pos_soundness.0:17",
                    "pdep64.0:8",
                    "sscm_sef_high_scan.2:2",
                    "sscm_sef_high_scan.3:2",
                    "sscm_sef64_get.0:2",
                ),
            ),
        ),
    ),
    SuiteSpec(
        filename="proof_vblock_and_widths.c",
        phase="Phase 3",
        section="§5.1.4",
        defines=(),
        cbmc_only_defines=(
            "SSCM_BW_INIT_CAP=256u",
            "SSCM_VERIFY_BW_NO_REALLOC=1",
            "SSCM_RADIX_BITS=2u",
            "SSCM_RADIX_PASSES32=3u",
            "SSCM_RADIX_PASSES64=4",
        ),
        harnesses=(
            HarnessSpec(
                "harness_plan_vblock_hist_eq_direct",
                unwind=4,
                fast_pr=True,
                extra_defines=("SSCM_VERIFY_HIST_VPLAN=1", "SSCM_HIST_EQ_PART=1"),
            ),
            HarnessSpec(
                "harness_plan_vblock_hist_eq_direct",
                unwind=4,
                fast_pr=True,
                extra_defines=("SSCM_VERIFY_HIST_VPLAN=1", "SSCM_HIST_EQ_PART=2"),
                unwindset=(
                    "sscm_plan_vblock_build_hist.1:194",
                    "sscm_plan_vblock_build_hist.3:65",
                    "harness_plan_vblock_hist_eq_direct.2:10",
                ),
            ),
            HarnessSpec(
                "harness_plan_vblock_hist_eq_direct",
                unwind=4,
                fast_pr=True,
                extra_defines=("SSCM_VERIFY_HIST_VPLAN=1", "SSCM_HIST_EQ_PART=4"),
                unwindset=(
                    "sscm_plan_vblock_build_hist.1:194",
                    "sscm_plan_vblock_build_hist.3:65",
                    "harness_plan_vblock_hist_eq_direct.2:24",
                ),
            ),
            HarnessSpec(
                "harness_plan_vblock_hist_eq_direct",
                unwind=4,
                fast_pr=True,
                extra_defines=("SSCM_VERIFY_HIST_VPLAN=1", "SSCM_HIST_EQ_PART=3"),
                unwindset=(
                    "sscm_plan_vblock_build_hist.1:194",
                    "sscm_plan_vblock_build_hist.3:65",
                    "sscm_plan_vblock.2:6",
                    "sscm_plan_vblock_direct.3:6",
                ),
            ),
            HarnessSpec(
                "harness_plan_vblock_hist_eq_direct",
                unwind=4,
                fast_pr=True,
                extra_defines=("SSCM_HIST_EQ_PART=5",),
            ),
            *(
                HarnessSpec(
                    "harness_vblock_roundtrip",
                    unwind=4,
                    fast_pr=True,
                    extra_defines=("SSCM_VERIFY_DIRECT_PLANES=1", "SSCM_VBLOCK_PART=1", f"SSCM_VBLOCK_M={vm}"),
                    unwindset=(
                        "pdep64.0:4",
                        "cbmc_assert_zero_pad.0:9",
                        "sscm_plan_vblock_direct.3:8",
                        "sscm_put_vblock.2:8",
                        "sscm_validate_vblock.1:8",
                        "sscm_validate_vblock.4:8",
                        "sscm_values_from_vh.1:8",
                        "sscm_planes_to_u32_direct.0:8",
                    ),
                )
                for vm in (1, 2, 3)
            ),
            *(
                HarnessSpec(
                    "harness_vblock_roundtrip",
                    unwind=4,
                    fast_pr=True,
                    extra_defines=(
                        "SSCM_VERIFY_DIRECT_PLANES=1",
                        *(("SSCM_VERIFY_ANY_CAND_VPLAN=1",) if vm == 3 else ()),
                        "SSCM_VBLOCK_PART=3",
                        f"SSCM_VBLOCK_M={vm}",
                    ),
                    unwindset=(
                        "pdep64.0:4",
                        "cbmc_assert_zero_pad.0:9",
                        "sscm_plan_vblock_direct.3:24",
                        "sscm_put_vblock.2:24",
                        "sscm_validate_vblock.1:24",
                        "sscm_validate_vblock.4:24",
                        "sscm_values_from_vh.1:24",
                    ),
                )
                for vm in (1, 2, 3)
            ),
            HarnessSpec(
                "harness_vblock_roundtrip",
                unwind=4,
                fast_pr=True,
                extra_defines=("SSCM_VERIFY_DIRECT_PLANES=1", "SSCM_VBLOCK_PART=5", "SSCM_VBLOCK_M=1"),
                unwindset=(
                    "pdep64.0:4",
                    "cbmc_assert_zero_pad.0:9",
                    "sscm_plan_vblock_direct.3:24",
                    "sscm_put_vblock.2:24",
                    "sscm_validate_vblock.1:24",
                    "sscm_validate_vblock.4:24",
                    "sscm_values_from_vh.1:24",
                ),
            ),
            *(
                HarnessSpec(
                    "harness_vblock_roundtrip",
                    unwind=4,
                    fast_pr=True,
                    extra_defines=(
                        "SSCM_VERIFY_DIRECT_PLANES=1",
                        "SSCM_VERIFY_ANY_CAND_VPLAN=1",
                        "SSCM_VBLOCK_PART=5",
                        "SSCM_VBLOCK_M=2",
                        f"SSCM_VBLOCK_K_HI={khi}",
                    ),
                    unwindset=(
                        "pdep64.0:4",
                        "cbmc_assert_zero_pad.0:9",
                        f"sscm_put_vblock.2:{24 if khi else 8}",
                        f"sscm_validate_vblock.1:{24 if khi else 8}",
                        f"sscm_validate_vblock.4:{24 if khi else 8}",
                        f"sscm_values_from_vh.1:{24 if khi else 8}",
                        f"sscm_planes_to_u32_direct.0:{24 if khi else 8}",
                    ),
                )
                for khi in (0, 1)
            ),
            *(
                HarnessSpec(
                    "harness_vblock_roundtrip",
                    unwind=4,
                    fast_pr=(ek in (0, 7, 22)),
                    extra_defines=(
                        "SSCM_VERIFY_DIRECT_PLANES=1",
                        "SSCM_VERIFY_ANY_CAND_VPLAN=1",
                        "SSCM_VBLOCK_PART=5",
                        "SSCM_VBLOCK_M=3",
                        f"SSCM_VBLOCK_EXACT_K={ek}",
                        "SSCM_VBLOCK_POS0=3",
                        f"SSCM_VBLOCK_OVF_MODE={omode}",
                    ),
                    unwindset=(
                        "pdep64.0:4",
                        "sscm_put_vblock.1:2",
                        f"sscm_put_vblock.2:{ek + 1}",
                        "sscm_put_vblock.4:2",
                        "sscm_put_vblock.6:2",
                        "sscm_put_vblock.8:2",
                        "sscm_put_vblock.11:2",
                        "sscm_put_vblock.13:2",
                        "sscm_validate_vblock.0:2",
                        f"sscm_validate_vblock.1:{ek + 1}",
                        "sscm_validate_vblock.2:2",
                        f"sscm_validate_vblock.4:{ek + 1}",
                        f"sscm_values_from_vh.1:{ek + 1}",
                        "sscm_values_from_vh.4:2",
                        f"sscm_planes_to_u32.0:{ek + 1}",
                        f"sscm_planes_to_u32_direct.0:{ek + 1}",
                    ),
                )
                for ek in range(23)
                for omode in (0, 1)
            ),
            *(
                HarnessSpec(
                    "harness_vblock_roundtrip",
                    unwind=4,
                    fast_pr=True,
                    extra_defines=("SSCM_VERIFY_DIRECT_PLANES=1", "SSCM_VBLOCK_PART=2", f"SSCM_VBLOCK_M={vm}"),
                    unwindset=(
                        "pdep64.0:4",
                        "cbmc_assert_zero_pad.0:9",
                        "sscm_plan_vblock_direct.3:8",
                        "sscm_put_vblock.2:8",
                        "sscm_value_at_vh.0:8",
                        "sscm_vchunk_gt1.0:8",
                        "sscm_vchunk_gt1_small_k.0:8",
                        "sscm_planes_to_u32_direct.0:8",
                    ),
                )
                for vm in (1, 2, 3)
            ),
            HarnessSpec(
                "harness_vblock_roundtrip",
                unwind=4,
                fast_pr=True,
                extra_defines=("SSCM_VERIFY_DIRECT_PLANES=1", "SSCM_VBLOCK_PART=4", "SSCM_VBLOCK_M=1"),
                unwindset=(
                    "pdep64.0:4",
                    "cbmc_assert_zero_pad.0:9",
                    "sscm_plan_vblock_direct.3:24",
                    "sscm_put_vblock.2:24",
                    "sscm_value_at_vh.0:24",
                    "sscm_vchunk_gt1.0:24",
                ),
            ),
            *(
                HarnessSpec(
                    "harness_vblock_roundtrip",
                    unwind=4,
                    fast_pr=True,
                    extra_defines=(
                        "SSCM_VERIFY_DIRECT_PLANES=1",
                        *(("SSCM_VERIFY_ANY_CAND_VPLAN=1",) if vm == 3 else ()),
                        "SSCM_VBLOCK_PART=4",
                        f"SSCM_VBLOCK_M={vm}",
                        "SSCM_VBLOCK_OVF=0",
                    ),
                    unwindset=(
                        "pdep64.0:4",
                        "cbmc_assert_zero_pad.0:9",
                        "sscm_plan_vblock_direct.3:24",
                        "sscm_put_vblock.2:24",
                        "sscm_value_at_vh.0:24",
                        "sscm_vchunk_gt1.0:24",
                    ),
                )
                for vm in (2, 3)
            ),
            *(
                HarnessSpec(
                    "harness_vblock_roundtrip",
                    unwind=4,
                    fast_pr=True,
                    extra_defines=(
                        "SSCM_VERIFY_DIRECT_PLANES=1",
                        "SSCM_VERIFY_ANY_CAND_VPLAN=1",
                        "SSCM_VBLOCK_PART=4",
                        "SSCM_VBLOCK_M=2",
                        "SSCM_VBLOCK_OVF=1",
                        f"SSCM_VBLOCK_K_HI={khi}",
                    ),
                    unwindset=(
                        "pdep64.0:4",
                        "cbmc_assert_zero_pad.0:9",
                        f"sscm_put_vblock.2:{24 if khi else 8}",
                        f"sscm_value_at_vh.0:{24 if khi else 8}",
                        f"sscm_vchunk_gt1.0:{24 if khi else 8}",
                        f"sscm_planes_to_u32_direct.0:{24 if khi else 8}",
                    ),
                )
                for khi in (0, 1)
            ),
            *(
                HarnessSpec(
                    "harness_vblock_roundtrip",
                    unwind=4,
                    fast_pr=(ek in (0, 7, 22)),
                    extra_defines=(
                        "SSCM_VERIFY_DIRECT_PLANES=1",
                        "SSCM_VERIFY_ANY_CAND_VPLAN=1",
                        "SSCM_VBLOCK_PART=4",
                        "SSCM_VBLOCK_M=3",
                        "SSCM_VBLOCK_OVF=1",
                        f"SSCM_VBLOCK_EXACT_K={ek}",
                        "SSCM_VBLOCK_POS0=3",
                        f"SSCM_VBLOCK_OVF_MODE={omode}",
                    ),
                    unwindset=(
                        "pdep64.0:4",
                        "sscm_put_vblock.1:2",
                        f"sscm_put_vblock.2:{ek + 1}",
                        "sscm_put_vblock.4:2",
                        "sscm_put_vblock.6:2",
                        "sscm_put_vblock.8:2",
                        "sscm_put_vblock.11:2",
                        "sscm_put_vblock.13:2",
                        f"sscm_value_at_vh.0:{ek + 1}",
                        f"sscm_vchunk_gt1.0:{ek + 1}",
                        f"sscm_planes_to_u32.0:{ek + 1}",
                        f"sscm_planes_to_u32_direct.0:{ek + 1}",
                    ),
                )
                for ek in range(23)
                for omode in (0, 1)
            ),
            *(
                HarnessSpec(
                    "harness_vblock_checkpoints",
                    unwind=66,
                    fast_pr=False,
                    extra_defines=("SSCM_VERIFY_DIRECT_PLANES=1", "SSCM_VBLOCK_CP_PART=1", f"SSCM_VBLOCK_CP_SUB={cps}"),
                    unwindset=(
                        "pdep64.0:65",
                        "sscm_plan_vblock_direct.2:4",
                        "sscm_plan_vblock_direct.3:4",
                        "sscm_put_vblock.1:3",
                        "sscm_put_vblock.2:3",
                        "sscm_put_vblock.4:3",
                        "sscm_put_vblock.6:3",
                        "sscm_put_vblock.8:2",
                        "sscm_put_vblock.11:3",
                        "sscm_put_vblock.13:2",
                        "sscm_validate_vblock.0:3",
                        "sscm_validate_vblock.1:3",
                        "sscm_validate_vblock.2:3",
                        "sscm_validate_vblock.3:2",
                        "sscm_validate_vblock.5:2",
                        "sscm_values_from_vh.1:3",
                        "sscm_values_from_vh.4:3",
                        "sscm_planes_to_u32_direct.0:3",
                        "sscm_value_at_vh.0:3",
                        "sscm_vchunk_gt1.0:3",
                        "sscm_ovf_lower_bound.0:8",
                        "harness_vblock_checkpoints.2:3",
                    ),
                )
                for cps in (1, 2)
            ),
            *(
                HarnessSpec(
                    "harness_vblock_checkpoints",
                    unwind=66,
                    fast_pr=False,
                    extra_defines=("SSCM_VERIFY_DIRECT_PLANES=1", "SSCM_VBLOCK_CP_PART=2", f"SSCM_VBLOCK_CP_SUB={cps}"),
                    unwindset=(
                        "pdep64.0:65",
                        "sscm_put_vblock.1:3",
                        "sscm_put_vblock.2:3",
                        "sscm_put_vblock.4:3",
                        "sscm_put_vblock.6:3",
                        "sscm_put_vblock.8:2",
                        "sscm_put_vblock.11:3",
                        "sscm_put_vblock.13:2",
                        "sscm_put_vblock.15:18",
                        "sscm_put_vblock.16:18",
                        "sscm_validate_vblock.0:3",
                        "sscm_validate_vblock.1:3",
                        "sscm_validate_vblock.2:3",
                        "sscm_validate_vblock.3:18",
                        "sscm_validate_vblock.5:2",
                        "sscm_values_from_vh.1:3",
                        "sscm_values_from_vh.4:3",
                        "sscm_apply_mov_small_m.0:65",
                        "sscm_planes_to_u32_direct.0:3",
                        "sscm_value_at_vh.0:3",
                        "sscm_vchunk_gt1.0:3",
                        "sscm_ovf_lower_bound.0:8",
                        "harness_vblock_checkpoints.2:3",
                    ),
                )
                for cps in (1, 2)
            ),
            *(
                HarnessSpec(
                    "harness_vblock_corrupt_soundness",
                    unwind=4,
                    fast_pr=True,
                    extra_defines=(
                        "SSCM_VERIFY_DIRECT_PLANES=1",
                        f"SSCM_CORRUPT_VB_PART={cpart}",
                        "SSCM_CORRUPT_VB_M=1",
                    ),
                    unwindset=(
                        "harness_vblock_corrupt_soundness.0:25",
                        "cbmc_assert_zero_pad.0:9",
                        "pdep64.0:4",
                        f"sscm_validate_vblock.1:{8 if cpart == 1 else (16 if cpart == 2 else 24)}",
                        f"sscm_validate_vblock.4:{8 if cpart == 1 else (16 if cpart == 2 else 24)}",
                        f"sscm_values_from_vh.1:{8 if cpart == 1 else (16 if cpart == 2 else 24)}",
                        f"sscm_value_at_vh.0:{8 if cpart == 1 else (16 if cpart == 2 else 24)}",
                        f"sscm_planes_to_u32_direct.0:{8 if cpart == 1 else (16 if cpart == 2 else 24)}",
                    ),
                )
                for cpart in (1, 2, 3)
            ),
            *(
                HarnessSpec(
                    "harness_vblock_corrupt_soundness",
                    unwind=4,
                    fast_pr=True,
                    extra_defines=(
                        "SSCM_VERIFY_DIRECT_PLANES=1",
                        f"SSCM_CORRUPT_VB_PART={cpart}",
                        f"SSCM_CORRUPT_VB_M={cm}",
                        f"SSCM_CORRUPT_VB_OVF={covf}",
                    ),
                    unwindset=(
                        "harness_vblock_corrupt_soundness.0:25",
                        "cbmc_assert_zero_pad.0:9",
                        "pdep64.0:4",
                        f"sscm_validate_vblock.1:{8 if cpart == 1 else (16 if cpart == 2 else 24)}",
                        f"sscm_validate_vblock.4:{8 if cpart == 1 else (16 if cpart == 2 else 24)}",
                        f"sscm_values_from_vh.1:{8 if cpart == 1 else (16 if cpart == 2 else 24)}",
                        f"sscm_value_at_vh.0:{8 if cpart == 1 else (16 if cpart == 2 else 24)}",
                        f"sscm_planes_to_u32_direct.0:{8 if cpart == 1 else (16 if cpart == 2 else 24)}",
                    ),
                )
                for cpart in (1, 2, 3)
                for cm in (2, 3)
                for covf in (0, 1)
            ),
            HarnessSpec(
                "harness_compute_widths_bound",
                unwind=6,
                fast_pr=True,
                extra_defines=("SSCM_VERIFY_DIRECT_PLANES=1", "SSCM_WIDTHS_PART=0"),
            ),
            HarnessSpec(
                "harness_compute_widths_bound",
                unwind=6,
                fast_pr=True,
                extra_defines=("SSCM_VERIFY_DIRECT_PLANES=1", "SSCM_VERIFY_ABSTRACT_MUL=1", "SSCM_WIDTHS_PART=1"),
                unwindset=("sscm_cbmc_abstract_mul_u16.0:25",),
            ),
            *(
                HarnessSpec(
                    "harness_compute_widths_bound",
                    unwind=6,
                    fast_pr=True,
                    extra_defines=(
                        "SSCM_VERIFY_DIRECT_PLANES=1",
                        "SSCM_VERIFY_ABSTRACT_MUL=1",
                        "SSCM_WIDTHS_PART=2",
                        f"SSCM_WIDTHS_DENSE={wd}",
                    ),
                    unwindset=("sscm_cbmc_abstract_mul_u16.0:25",),
                )
                for wd in (0, 1)
            ),
            *(
                HarnessSpec(
                    "harness_compute_widths_bound",
                    unwind=5,
                    fast_pr=True,
                    extra_defines=("SSCM_VERIFY_DIRECT_PLANES=1", "SSCM_WIDTHS_PART=3", f"SSCM_WIDTHS_VHI={vhi}"),
                    unwindset=(
                        *make_small_store_unwindset(4, 10, 4),
                        "pdep64.0:4",
                        "harness_compute_widths_bound.0:4",
                        "harness_compute_widths_bound.1:9",
                        f"sscm_plan_vblock_direct.3:{24 if vhi else 8}",
                        f"sscm_put_vblock.2:{24 if vhi else 8}",
                    ),
                )
                for vhi in (0, 1)
            ),
            HarnessSpec(
                "harness_compute_widths_bound",
                unwind=5,
                fast_pr=True,
                extra_defines=("SSCM_VERIFY_DIRECT_PLANES=1", "SSCM_WIDTHS_PART=4"),
                unwindset=(
                    *make_small_store_unwindset(4, 10, 4),
                    "pdep64.0:4",
                    "harness_compute_widths_bound.0:4",
                    "harness_compute_widths_bound.1:9",
                    "harness_compute_widths_bound.2:4",
                    "sscm_plan_vblock_direct.3:6",
                    "sscm_put_vblock.2:6",
                    "sscm_parallel_for.0:2",
                ),
            ),
            HarnessSpec(
                "harness_planes_ctz_eq_direct",
                unwind=4,
                fast_pr=True,
                extra_defines=("SSCM_PLANES_PART=1",),
            ),
            HarnessSpec(
                "harness_planes_ctz_eq_direct",
                unwind=6,
                fast_pr=True,
                extra_defines=("SSCM_PLANES_PART=2",),
                unwindset=("sscm_planes_to_u32_direct.1:21",),
            ),
            HarnessSpec(
                "harness_planes_ctz_eq_direct",
                unwind=25,
                fast_pr=True,
                extra_defines=("SSCM_PLANES_PART=3",),
            ),
        ),
    ),
    SuiteSpec(
        filename="proof_aux_and_svec.c",
        phase="Phase 3",
        section="§5.1.5",
        defines=(),
        cbmc_only_defines=(
            "SSCM_BW_INIT_CAP=384u",
            "SSCM_VERIFY_BW_NO_REALLOC=1",
            "SSCM_SVEC_HT_INIT_CAP=8u",
            "SSCM_SVEC_HT_W_INIT_CAP=8u",
            "SSCM_SVEC_HT_G_INIT_CAP=16u",
            "SSCM_SVEC_GCAP_INIT=16u",
        ),
        harnesses=(
            *(
                HarnessSpec(
                    "harness_lfor64",
                    unwind=7,
                    fast_pr=True,
                    extra_defines=("SSCM_LFOR_PART=1", f"SSCM_LFOR_NP={np_val}"),
                    unwindset=("memcpy.0:17",),
                )
                for np_val in (0, 1, 2, 3, 4, 5)
            ),
            HarnessSpec(
                "harness_lfor64",
                unwind=66,
                fast_pr=True,
                extra_defines=("SSCM_LFOR_PART=2",),
                unwindset=("memcpy.0:41",),
            ),
            *(
                HarnessSpec(
                    "harness_pfor64",
                    unwind=7,
                    fast_pr=True,
                    extra_defines=("SSCM_PFOR_PART=1", f"SSCM_PFOR_MODE={pm}"),
                    unwindset=("memcpy.0:21", "sscm_pfor64_encode_any.5:2", "sscm_pfor64_init.3:1"),
                )
                for pm in (0, 1, 2)
            ),
            HarnessSpec(
                "harness_pfor64",
                unwind=5,
                fast_pr=True,
                extra_defines=("SSCM_PFOR_PART=2",),
                unwindset=(
                    "memcpy.0:12",
                    "cbmc_memset_u64.0:17",
                    "sscm_pfor64_unpack_u64.6:17",
                    "harness_pfor64.0:17",
                    "harness_pfor64.2:17",
                    "sscm_pfor64_encode_any.0:17",
                    "sscm_pfor64_encode_any.1:17",
                    "sscm_pfor64_encode_any.2:17",
                    "sscm_pfor64_encode_any.3:17",
                    "sscm_pfor64_encode_any.4:17",
                    "sscm_pfor64_encode_any.5:10",
                    "sscm_pfor64_encode_any.6:17",
                    "sscm_pfor64_encode_any.7:17",
                    "sscm_pfor64_encode_any.8:17",
                    "sscm_pfor64_encode_any.9:17",
                    "sscm_pfor64_init.1:17",
                    "sscm_pfor64_init.2:17",
                    "sscm_pfor64_init.3:2",
                    "sscm_pfor64_unpack_u64.0:17",
                    "sscm_pfor64_unpack_u64.1:17",
                    "sscm_pfor64_unpack_u64.2:17",
                    "sscm_pfor64_unpack_u64.3:17",
                    "sscm_pfor64_unpack_u64.4:2",
                ),
            ),
            *(
                HarnessSpec(
                    "harness_sos_modes_and_invert",
                    unwind=6,
                    fast_pr=(sm != 1),
                    extra_defines=(f"SSCM_SOS_MODE={sm}", f"SSCM_SOS_SUB={ss}"),
                    field_sensitivity=70,
                    unwindset=(
                        "memcpy.0:16",
                        "pdep64.0:5",
                        "sscm_sef_high_scan.2:2",
                        "sscm_sef_high_scan.3:2",
                        "sscm_sef64_subchunk.2:2",
                        "sscm_ef_unpack_low.1:2",
                        "sscm_sos_iter_next.0:5",
                        "sscm_sos_iter_next.1:5",
                        "sscm_sos_iter_next.2:5",
                        "sscm_sos_iter_next.3:2",
                        "sscm_sos_iter_next.4:2",
                        "sscm_sos_iter_next.5:5",
                    ),
                )
                for sm in (0, 1, 2)
                for ss in (1, 2, 3)
            ),
            *(
                HarnessSpec(
                    "harness_aux_framing_and_provenance",
                    unwind=6,
                    fast_pr=True,
                    extra_defines=(f"SSCM_AUX_MUT={am}", "SSCM_SKIP_BUILD_XXH=1"),
                    unwindset=(
                        "pdep64.0:6",
                        "sscm_cbmc_memchr.0:18",
                        "memcpy.0:16",
                        "harness_aux_framing_and_provenance.0:10",
                        "harness_aux_framing_and_provenance.1:8",
                        "sscm_xxh64.0:24",
                        "sscm_xxh64_finalize.0:5",
                        "sscm_xxh64_finalize.1:8",
                        "sscm_build_aux.3:8",
                        "sscm_build_aux.6:7",
                        "sscm_build_aux.7:7",
                        "sscm_build_aux.8:7",
                        "sscm_lfor64_init.0:5",
                        "sscm_pfor64_init.1:5",
                        "sscm_pfor64_init.2:5",
                        "sscm_pfor64_init.3:2",
                        "sscm_init_aux_store.2:8",
                        "sscm_init_aux_store.4:2",
                        "sscm_init_aux_store.7:8",
                        "sscm_init_aux_store.8:10",
                        "sscm_init_aux_store.12:4",
                        "sscm_init_aux_store.13:5",
                        "sscm_sos_init.1:5",
                        "sscm_sos_init.3:3",
                        "sscm_sos_init.4:3",
                        "sscm_sos_init.5:5",
                        "sscm_sos_init.6:4",
                        "sscm_sos_init.7:2",
                        "sscm_sos_init.8:3",
                        "sscm_sos_init.9:4",
                        "sscm_sos_init.10:3",
                        "sscm_sos_init.11:2",
                        "sscm_sef_high_scan.2:2",
                        "sscm_sef_high_scan.3:2",
                        "sscm_ef_unpack_low.1:2",
                    ),
                )
                for am in (0, 1, 2, 3, 4)
            ),
            HarnessSpec(
                "harness_svec_modes_and_canary6",
                unwind=6,
                fast_pr=True,
                extra_defines=("SSCM_SVEC_MODE=0",),
                unwindset=("harness_svec_modes_and_canary6.0:9",),
            ),
            HarnessSpec(
                "harness_svec_modes_and_canary6",
                unwind=6,
                fast_pr=True,
                extra_defines=("SSCM_SVEC_MODE=1",),
                unwindset=(
                    "harness_svec_modes_and_canary6.0:9",
                    "harness_svec_modes_and_canary6.1:41",
                    "sscm_svec_write_header_and_dict.0:5",
                    "sscm_svec_pack_fixed_range_u16.2:41",
                    "sscm_svec_check_fixed_section.0:3",
                ),
            ),
            HarnessSpec(
                "harness_svec_modes_and_canary6",
                unwind=6,
                fast_pr=True,
                extra_defines=("SSCM_SVEC_MODE=2",),
                unwindset=(
                    "harness_svec_modes_and_canary6.0:9",
                    "harness_svec_modes_and_canary6.2:17",
                    "harness_svec_modes_and_canary6.3:81",
                    "sscm_svec_write_header_and_dict.0:19",
                    "sscm_svec_pack_dac_u16.0:17",
                    "sscm_svec_pack_dac_u16.1:5",
                    "sscm_svec_pack_dac_u16.2:3",
                    "sscm_svec_pack_fixed_range_u16.2:5",
                    "sscm_svec_check_dac_plane.0:17",
                    "sscm_svec_check_dac_plane.1:5",
                    "sscm_svec_check_dac_plane.2:3",
                    "sscm_svec_check_fixed_section.0:5",
                    "sscm_svec_get_block64.7:17",
                    "sscm_svec_get_block64.11:17",
                    "sscm_svec_mat_item.1:65",
                    "sscm_svec_mat_item.2:3",
                ),
            ),
            HarnessSpec(
                "harness_svec_modes_and_canary6",
                unwind=6,
                fast_pr=True,
                extra_defines=("SSCM_SVEC_MODE=3",),
                unwindset=(
                    "harness_svec_modes_and_canary6.0:9",
                    "harness_svec_modes_and_canary6.2:17",
                    "harness_svec_modes_and_canary6.3:81",
                    "harness_svec_modes_and_canary6.4:81",
                    "sscm_svec_write_header_and_dict.0:11",
                    "sscm_svec_pack_dac_u16.0:65",
                    "sscm_svec_pack_dac_u16.1:5",
                    "sscm_svec_pack_dac_u16.2:2",
                    "sscm_svec_pack_fixed_range_u16.2:3",
                    "sscm_svec_check_dac_plane.0:65",
                    "sscm_svec_check_dac_plane.1:5",
                    "sscm_svec_check_dac_plane.2:2",
                    "sscm_svec_check_fixed_section.0:3",
                    "sscm_svec_get_block64.5:65",
                    "sscm_svec_get_block64.9:17",
                    "sscm_svec_mat_item.1:65",
                    "sscm_svec_mat_item.2:3",
                ),
            ),
            *(
                HarnessSpec(
                    "harness_svec_chunked_and_reencode",
                    unwind=7,
                    fast_pr=True,
                    extra_defines=("SSCM_SVEC_CHUNK_PART=1", f"SSCM_SVEC_CHOOSE={sc}"),
                    field_sensitivity=2100,
                    unwindset=(
                        "memcmp.0:300",
                        "memcpy.0:35",
                        "memset.0:35",
                        "qsort.0:6",
                        "qsort.1:6",
                        "sscm_svec_sort_dict_entries.0:7",
                        "sscm_svec_sort_dict_entries.1:7",
                        "harness_svec_chunked_and_reencode.0:257",
                        "harness_svec_chunked_and_reencode.1:257",
                        "sscm_svec_ht_init.0:33",
                        "sscm_svec_ht_grow.0:8",
                        "sscm_svec_ht_grow.1:33",
                        "sscm_svec_ht_grow.2:8",
                        "sscm_svec_ht_grow.3:8",
                        "sscm_svec_ht_add.0:8",
                        "sscm_svec_ht_add.1:8",
                        "sscm_svec_choose_plan.0:6",
                        "sscm_svec_choose_plan.1:6",
                        "sscm_svec_choose_plan.2:6",
                        "sscm_svec_write_header_and_dict.0:10",
                        "sscm_svec_pack_fixed_range_u16.0:10",
                        "sscm_svec_pack_fixed_range_u16.1:10",
                        "sscm_svec_pack_fixed_range_u16.2:10",
                        "sscm_svec_pack_dac_u16.0:65",
                        "sscm_svec_pack_dac_u16.1:5",
                        "sscm_svec_pack_dac_u16.2:5",
                        "sscm_svec_check_fixed_section.0:10",
                        "sscm_svec_check_dac_plane.0:65",
                        "sscm_svec_check_dac_plane.1:5",
                        "sscm_svec_check_dac_plane.2:5",
                        "sscm_svec_p1_item.0:130",
                        "sscm_svec_p2_item.0:8",
                        "sscm_svec_p2_item.1:130",
                        "sscm_svec_p2_item.2:8",
                        "sscm_svec_p2_item.3:130",
                        "sscm_svec_p2_item.4:8",
                        "sscm_svec_p2_item.5:130",
                        "sscm_svec_p2_item.6:8",
                        "sscm_svec_p2_item.7:33",
                        "sscm_svec_p2_item.8:5",
                        "sscm_svec_p2_item.9:3",
                        "sscm_encode_svec_f64_ex.6:257",
                        "sscm_encode_svec_f64_ex.11:257",
                        "sscm_encode_svec_f64_ex.19:17",
                        "sscm_encode_svec_f64_ex.20:17",
                        "sscm_svec_mat_item.0:257",
                        "sscm_svec_mat_item.1:65",
                        "sscm_svec_mat_item.2:5",
                        "sscm_svec_get_block64.0:65",
                        "sscm_svec_get_block64.1:65",
                        "sscm_svec_get_block64.2:65",
                        "sscm_svec_get_block64.3:65",
                        "sscm_svec_get_block64.4:65",
                        "sscm_svec_get_block64.5:65",
                        "sscm_svec_get_block64.6:33",
                        "sscm_svec_get_block64.7:17",
                        "sscm_svec_get_block64.8:9",
                        "sscm_svec_get_block64.9:65",
                        "sscm_svec_get_block64.10:33",
                        "sscm_svec_get_block64.11:17",
                        "sscm_svec_get_block64.12:9",
                        "sscm_svec_get_block64.13:65",
                        "sscm_svec_get_block64.14:65",
                        "sscm_svec_get_block64.15:65",
                        "sscm_svec_get_block64.16:3",
                    ),
                )
                for sc in (0, 1)
            ),
            HarnessSpec(
                "harness_svec_chunked_and_reencode",
                unwind=9,
                fast_pr=True,
                extra_defines=("SSCM_SVEC_CHUNK_PART=2",),
                unwindset=(
                    "memcmp.0:176",
                    "qsort.0:6",
                    "qsort.1:6",
                    "sscm_svec_sort_dict_entries.0:7",
                    "sscm_svec_sort_dict_entries.1:7",
                    "sscm_svec_reencode_or_f64_from_codes_ex.1:17",
                ),
            ),
        ),
    ),
    SuiteSpec(
        filename="proof_inductive_blocks.c",
        phase="Phase 4",
        section="§5.2",
        defines=("SSCM_BM_CP_MIN_U=64u",),
        cbmc_only_defines=(
            "SSCM_BW_INIT_CAP=160u",
            "SSCM_VERIFY_BW_NO_REALLOC=1",
            "SSCM_VERIFY_DIRECT_PLANES=1",
        ),
        harnesses=(
            HarnessSpec(
                "harness_inductive_sef64_step",
                unwind=5,
                fast_pr=True,
                extra_defines=("SSCM_IND_SEF_STEP_PART=1",),
            ),
            *(
                HarnessSpec(
                    "harness_inductive_sef64_step",
                    unwind=5,
                    fast_pr=True,
                    extra_defines=("SSCM_IND_SEF_STEP_PART=2", f"SSCM_IND_LSIM={lsim}"),
                )
                for lsim in (0, 1)
            ),
            HarnessSpec(
                "harness_inductive_sef64_step",
                unwind=5,
                fast_pr=True,
                extra_defines=("SSCM_IND_SEF_STEP_PART=3",),
            ),
            *(
                HarnessSpec(
                    "harness_inductive_sef64_checkpoint_boundary",
                    unwind=9,
                    fast_pr=True,
                    field_sensitivity=200,
                    extra_defines=("SSCM_IND_SEF_CP_PART=1", *ldefs),
                    unwindset=(
                        "harness_inductive_sef64_checkpoint_boundary.0:13",
                        "pdep64.0:65",
                        "sscm_ef_unpack_low.0:4",
                        "sscm_ef_unpack_low.1:2",
                        "sscm_ef_unpack_low.2:2",
                        "sscm_ef_unpack_low.3:4",
                        "sscm_sef64_get.0:2",
                        "sscm_sef64_subchunk.0:4",
                        "sscm_sef64_subchunk.1:4",
                        "sscm_sef64_subchunk.2:2",
                        "sscm_sef64_subchunk.3:4",
                    ),
                )
                for ldefs in (
                    ("SSCM_IND_L=0",),
                    ("SSCM_IND_L=1",),
                    ("SSCM_IND_L_MIN=2", "SSCM_IND_L_MAX=4"),
                )
            ),
            *(
                HarnessSpec(
                    "harness_inductive_sef64_checkpoint_boundary",
                    unwind=131,
                    fast_pr=True,
                    field_sensitivity=200,
                    extra_defines=(f"SSCM_IND_SEF_CP_PART={cpp}",),
                    unwindset=(
                        "pdep64.0:65",
                        "sscm_sef_l.0:5",
                        "sscm_put_sef64.1:3",
                        "sscm_emit_iota_u32.0:1",
                        "sscm_sef64_decode.0:1",
                        "sscm_sef64_decode.1:1",
                        "sscm_sef64_decode.2:1",
                        "sscm_sef64_decode.3:1",
                        "sscm_ef_unpack_low.0:1",
                        "sscm_ef_unpack_low.1:34",
                        "sscm_ef_unpack_low.2:2",
                        "sscm_ef_unpack_low.3:4",
                        "sscm_sef_high_scan.0:65",
                        "sscm_sef_high_scan.1:65",
                        "sscm_sef_high_scan.2:6",
                        "sscm_sef_high_scan.3:6",
                        "sscm_sef_high_scan.4:1",
                        "sscm_validate_pos_checkpoints.0:1",
                        "sscm_validate_pos_checkpoints.1:3",
                        "sscm_validate_pos_checkpoints.2:1",
                        "sscm_validate_pos_checkpoints.3:1",
                        "sscm_sef64_get.0:6",
                        "sscm_sef64_subchunk.0:1",
                        "sscm_sef64_subchunk.1:2",
                        "sscm_sef64_subchunk.2:6",
                        "sscm_sef64_subchunk.3:1",
                    ),
                )
                for cpp in (2, 3)
            ),
            *(
                HarnessSpec(
                    "harness_inductive_sef64_ra_and_term",
                    unwind=131,
                    fast_pr=(p0 == 3),
                    field_sensitivity=200,
                    extra_defines=(
                        "SSCM_IND_RTAIL=1u",
                        "SSCM_IND_BLST=2u",
                        f"SSCM_IND_POS0={p0}u",
                        f"SSCM_IND_SEF_RA_PART={rap}",
                    ),
                    unwindset=(
                        "pdep64.0:65",
                        "sscm_sef_l.0:4",
                        "sscm_put_sef64.1:3",
                        "sscm_emit_iota_u32.0:1",
                        "sscm_sef64_decode.0:1",
                        "sscm_sef64_decode.1:1",
                        "sscm_sef64_decode.2:1",
                        "sscm_sef64_decode.3:1",
                        "sscm_ef_unpack_low.0:1",
                        "sscm_ef_unpack_low.1:34",
                        "sscm_ef_unpack_low.2:2",
                        "sscm_ef_unpack_low.3:4",
                        "sscm_sef_high_scan.0:65",
                        "sscm_sef_high_scan.1:65",
                        "sscm_sef_high_scan.2:6",
                        "sscm_sef_high_scan.3:6",
                        "sscm_sef_high_scan.4:1",
                        "sscm_validate_pos_checkpoints.0:1",
                        "sscm_validate_pos_checkpoints.1:3",
                        "sscm_validate_pos_checkpoints.2:1",
                        "sscm_validate_pos_checkpoints.3:1",
                        "sscm_sef_locate_chunk.0:3",
                        "sscm_sef64_get.0:3",
                        "sscm_sef64_subchunk.0:1",
                        "sscm_sef64_subchunk.1:2",
                        "sscm_sef64_subchunk.2:3",
                        "sscm_sef64_subchunk.3:1",
                        "sscm_sef64_find_in_subchunk.0:3",
                        "sscm_sef64_find_in_subchunk.1:3",
                        "sscm_sef64_find_in_subchunk.2:2",
                        "sscm_sef64_seek_many.0:1",
                        "sscm_sef64_seek_many.1:1",
                        "sscm_sef64_seek_many.2:1",
                        "sscm_sef64_seek_many.3:3",
                        "sscm_sef64_seek_many.4:4",
                    ),
                )
                for p0 in (0, 3)
                for rap in (1, 2)
            ),
            *(
                HarnessSpec(
                    "harness_inductive_sef64_ra_and_term",
                    unwind=195,
                    fast_pr=True,
                    field_sensitivity=200,
                    extra_defines=(
                        "SSCM_IND_RTAIL=1u",
                        "SSCM_IND_BLST=3u",
                        "SSCM_IND_POS0=3u",
                        f"SSCM_IND_SEF_RA_PART={rap}",
                    ),
                    unwindset=(
                        "pdep64.0:65",
                        "sscm_sef_l.0:4",
                        "sscm_put_sef64.1:4",
                        "sscm_emit_iota_u32.0:1",
                        "sscm_sef64_decode.0:1",
                        "sscm_sef64_decode.1:1",
                        "sscm_sef64_decode.2:1",
                        "sscm_sef64_decode.3:1",
                        "sscm_ef_unpack_low.0:1",
                        "sscm_ef_unpack_low.1:50",
                        "sscm_ef_unpack_low.2:2",
                        "sscm_ef_unpack_low.3:4",
                        "sscm_sef_high_scan.0:65",
                        "sscm_sef_high_scan.1:65",
                        "sscm_sef_high_scan.2:8",
                        "sscm_sef_high_scan.3:8",
                        "sscm_sef_high_scan.4:1",
                        "sscm_validate_pos_checkpoints.0:1",
                        "sscm_validate_pos_checkpoints.1:4",
                        "sscm_validate_pos_checkpoints.2:1",
                        "sscm_validate_pos_checkpoints.3:1",
                        "sscm_sef_locate_chunk.0:3",
                        "sscm_sef64_get.0:3",
                        "sscm_sef64_subchunk.0:1",
                        "sscm_sef64_subchunk.1:2",
                        "sscm_sef64_subchunk.2:3",
                        "sscm_sef64_subchunk.3:1",
                        "sscm_sef64_find_in_subchunk.0:3",
                        "sscm_sef64_find_in_subchunk.1:3",
                        "sscm_sef64_find_in_subchunk.2:2",
                        "sscm_sef64_seek_many.0:1",
                        "sscm_sef64_seek_many.1:1",
                        "sscm_sef64_seek_many.2:1",
                        "sscm_sef64_seek_many.3:3",
                        "sscm_sef64_seek_many.4:4",
                    ),
                )
                for rap in (1, 2)
            ),
            *(
                HarnessSpec(
                    "harness_inductive_sef64_ra_and_term",
                    unwind=149,
                    fast_pr=True,
                    field_sensitivity=200,
                    extra_defines=("SSCM_IND_RTAIL=19u", "SSCM_IND_POS0=3u", f"SSCM_IND_SEF_RA_PART={rap}"),
                    unwindset=(
                        "pdep64.0:65",
                        "sscm_sef_l.0:4",
                        "sscm_put_sef64.1:3",
                        "sscm_emit_iota_u32.0:1",
                        "sscm_sef64_decode.0:1",
                        "sscm_sef64_decode.1:1",
                        "sscm_sef64_decode.2:1",
                        "sscm_sef64_decode.3:1",
                        "sscm_ef_unpack_low.0:1",
                        "sscm_ef_unpack_low.1:38",
                        "sscm_ef_unpack_low.2:2",
                        "sscm_ef_unpack_low.3:4",
                        "sscm_sef_high_scan.0:65",
                        "sscm_sef_high_scan.1:65",
                        "sscm_sef_high_scan.2:6",
                        "sscm_sef_high_scan.3:6",
                        "sscm_sef_high_scan.4:1",
                        "sscm_validate_pos_checkpoints.0:1",
                        "sscm_validate_pos_checkpoints.1:3",
                        "sscm_validate_pos_checkpoints.2:1",
                        "sscm_validate_pos_checkpoints.3:1",
                        "sscm_sef_locate_chunk.0:3",
                        "sscm_sef64_get.0:3",
                        "sscm_sef64_subchunk.0:1",
                        "sscm_sef64_subchunk.1:20",
                        "sscm_sef64_subchunk.2:3",
                        "sscm_sef64_subchunk.3:1",
                        "sscm_sef64_find_in_subchunk.0:3",
                        "sscm_sef64_find_in_subchunk.1:3",
                        "sscm_sef64_find_in_subchunk.2:2",
                        "sscm_sef64_seek_many.0:1",
                        "sscm_sef64_seek_many.1:1",
                        "sscm_sef64_seek_many.2:1",
                        "sscm_sef64_seek_many.3:6",
                        "sscm_sef64_seek_many.4:4",
                    ),
                )
                for rap in (1, 2)
            ),
            *(
                HarnessSpec(
                    "harness_inductive_sef64_ra_and_term",
                    unwind=194,
                    fast_pr=False,
                    field_sensitivity=200,
                    extra_defines=("SSCM_IND_RTAIL=64u", "SSCM_IND_POS0=3u", f"SSCM_IND_SEF_RA_PART={rap}"),
                    unwindset=(
                        "pdep64.0:65",
                        "sscm_sef_l.0:4",
                        "sscm_put_sef64.1:3",
                        "sscm_emit_iota_u32.0:1",
                        "sscm_sef64_decode.0:1",
                        "sscm_sef64_decode.1:1",
                        "sscm_sef64_decode.2:1",
                        "sscm_sef64_decode.3:1",
                        "sscm_ef_unpack_low.0:1",
                        "sscm_ef_unpack_low.1:50",
                        "sscm_ef_unpack_low.2:2",
                        "sscm_ef_unpack_low.3:4",
                        "sscm_sef_high_scan.0:65",
                        "sscm_sef_high_scan.1:65",
                        "sscm_sef_high_scan.2:8",
                        "sscm_sef_high_scan.3:8",
                        "sscm_sef_high_scan.4:1",
                        "sscm_validate_pos_checkpoints.0:1",
                        "sscm_validate_pos_checkpoints.1:3",
                        "sscm_validate_pos_checkpoints.2:1",
                        "sscm_validate_pos_checkpoints.3:1",
                        "sscm_sef_locate_chunk.0:3",
                        "sscm_sef64_get.0:3",
                        "sscm_sef64_subchunk.0:1",
                        "sscm_sef64_subchunk.1:65",
                        "sscm_sef64_subchunk.2:3",
                        "sscm_sef64_subchunk.3:1",
                        "sscm_sef64_find_in_subchunk.0:3",
                        "sscm_sef64_find_in_subchunk.1:3",
                        "sscm_sef64_find_in_subchunk.2:2",
                        "sscm_sef64_seek_many.0:1",
                        "sscm_sef64_seek_many.1:1",
                        "sscm_sef64_seek_many.2:1",
                        "sscm_sef64_seek_many.3:8",
                        "sscm_sef64_seek_many.4:4",
                    ),
                )
                for rap in (1, 2)
            ),
            HarnessSpec("harness_inductive_bitmap_absef_step", unwind=5, fast_pr=True),
            *(
                HarnessSpec(
                    "harness_inductive_bitmap_ra_and_term",
                    unwind=130 + bm_rt,
                    fast_pr=(bm_rt != 64),
                    field_sensitivity=(200 if bmc == 1 else None),
                    extra_defines=(f"SSCM_IND_BM_RTAIL={bm_rt}u", f"SSCM_IND_BM_CODEC={bmc}"),
                    unwindset=(
                        "pdep64.0:65",
                        "harness_inductive_bitmap_ra_and_term.1:4",
                        "harness_inductive_bitmap_ra_and_term.2:4",
                        "sscm_sef_l.0:4",
                        "sscm_put_bitmap64.0:3",
                        "sscm_put_bitmap64.1:65",
                        "sscm_put_bitmap64.2:5",
                        "sscm_bitmap_pop_range.0:5",
                        "sscm_bitmap_seek_many.0:5",
                        "sscm_bitmap_seek_many.1:3",
                        "sscm_bitmap_seek_many.2:4",
                        "sscm_bitmap_seek_many.3:1",
                        "sscm_bitmap_seek_many.4:1",
                        "sscm_put_absef64.0:3",
                        "sscm_put_absef64.1:3",
                        f"sscm_put_absef64.2:{129 + bm_rt}",
                        "sscm_put_absef64.3:3",
                        f"sscm_put_sef64.0:{73 - bm_rt}",
                        "sscm_put_sef64.1:2",
                        f"sscm_put_sef64.2:{73 - bm_rt}",
                        "sscm_emit_iota_u32.0:1",
                        "sscm_sef64_decode.0:1",
                        "sscm_sef64_decode.1:1",
                        "sscm_sef64_decode.2:1",
                        "sscm_sef64_decode.3:1",
                        "sscm_ef_unpack_low.0:1",
                        "sscm_ef_unpack_low.1:18",
                        "sscm_ef_unpack_low.2:2",
                        "sscm_ef_unpack_low.3:4",
                        "sscm_sef_high_scan.0:65",
                        "sscm_sef_high_scan.1:65",
                        "sscm_sef_high_scan.2:5",
                        "sscm_sef_high_scan.3:3",
                        "sscm_sef_high_scan.4:1",
                        "sscm_sef64_get.0:5",
                        "sscm_absef64_seek_many.0:1",
                        f"sscm_absef64_seek_many.1:{1 if bm_rt == 1 else (73 - bm_rt)}",
                        f"sscm_absef64_seek_many.2:{1 if bm_rt == 1 else 5}",
                        "sscm_absef64_seek_many.3:3",
                        "sscm_absef64_seek_many.4:4",
                        f"sscm_absef64_seek_many.5:{5 if bm_rt == 1 else 1}",
                    ),
                )
                for bm_rt in (1, 19, 64)
                for bmc in (0, 1)
            ),
            HarnessSpec(
                "harness_inductive_vblock_checkpoints",
                unwind=5,
                fast_pr=True,
                extra_defines=("SSCM_IND_VB_PART=1",),
            ),
            HarnessSpec(
                "harness_inductive_vblock_checkpoints",
                unwind=66,
                fast_pr=True,
                extra_defines=("SSCM_IND_VB_PART=4",),
            ),
            *(
                HarnessSpec(
                    "harness_inductive_vblock_checkpoints",
                    unwind=130,
                    fast_pr=True,
                    extra_defines=(f"SSCM_IND_VB_PART={vbp}",),
                    unwindset=(
                        "pdep64.0:65",
                        "harness_inductive_vblock_checkpoints.0:129",
                        "sscm_put_vblock.0:65",
                        "sscm_put_vblock.1:4",
                        "sscm_put_vblock.2:1",
                        "sscm_put_vblock.3:1",
                        "sscm_put_vblock.4:1",
                        "sscm_put_vblock.5:65",
                        "sscm_put_vblock.6:4",
                        "sscm_put_vblock.7:65",
                        "sscm_put_vblock.8:3",
                        "sscm_put_vblock.9:130",
                        "sscm_put_vblock.10:65",
                        "sscm_put_vblock.11:4",
                        "sscm_put_vblock.12:65",
                        "sscm_put_vblock.13:3",
                        "sscm_put_vblock.14:130",
                        "sscm_put_vblock.15:1",
                        "sscm_put_vblock.16:1",
                        "sscm_validate_vblock.0:4",
                        "sscm_validate_vblock.1:2",
                        "sscm_validate_vblock.2:4",
                        "sscm_validate_vblock.3:1",
                        "sscm_validate_vblock.4:1",
                        "sscm_validate_vblock.5:1",
                        "sscm_values_from_vh.0:4",
                        "sscm_values_from_vh.1:2",
                        "sscm_values_from_vh.2:1",
                        "sscm_values_from_vh.3:4",
                        "sscm_ovf_lower_bound.0:1",
                        "sscm_planes_to_u32_direct.0:1",
                        "sscm_planes_to_u32_direct.1:65",
                        "sscm_planes_to_u32.0:1",
                        "sscm_planes_to_u32.1:65",
                        "sscm_apply_mov_small_m.0:65",
                        "sscm_value_at_vh.0:1",
                        "sscm_vchunk_gt1.0:1",
                        "sscm_vchunk_gt1.1:1",
                        "sscm_vchunk_gt1_small_k.0:1",
                        "sscm_vchunk_gt1_small_k.1:2",
                    ),
                )
                for vbp in (2, 3)
            ),
            HarnessSpec(
                "harness_inductive_svec_superblock",
                unwind=66,
                fast_pr=True,
                unwindset=(
                    "harness_inductive_svec_superblock.0:5",
                    "harness_inductive_svec_superblock.1:5",
                    "count_svec_esc_lanes_const.0:65",
                    "count_svec_esc_lanes_const.1:33",
                    "count_svec_esc_lanes_const.2:17",
                    "count_svec_esc_lanes_const.3:9",
                ),
            ),
            HarnessSpec(
                "harness_inductive_lfor_pfor_pad",
                unwind=11,
                fast_pr=True,
                extra_defines=("SSCM_IND_PAD_PART=1",),
                unwindset=(
                    "memcpy.0:9",
                    "sscm_lfor64_encode.3:2",
                    "sscm_lfor64_init.1:2",
                ),
            ),
            HarnessSpec(
                "harness_inductive_lfor_pfor_pad",
                unwind=11,
                fast_pr=True,
                extra_defines=("SSCM_IND_PAD_PART=2",),
                unwindset=(
                    "memcpy.0:9",
                    "sscm_pfor64_encode_any.10:2",
                    "sscm_pfor64_encode_any.11:2",
                    "sscm_pfor64_encode_any.12:2",
                    "sscm_pfor64_init.0:8",
                    "sscm_pfor64_init.4:2",
                ),
            ),
        ),
    ),
    SuiteSpec(
        filename="proof_scan_and_val_eval.c",
        phase="Phase 3",
        section="§5.1.6",
        defines=(),
        cbmc_only_defines=(
            "SSCM_BW_INIT_CAP=256u",
            "SSCM_VERIFY_BW_NO_REALLOC=1",
            "SSCM_RADIX_BITS=2u",
            "SSCM_RADIX_PASSES32=3u",
            "SSCM_RADIX_PASSES64=4",
        ),
        harnesses=(
            HarnessSpec("harness_dedup_uint32", unwind=4, fast_pr=True),
            HarnessSpec(
                "harness_scan_csr_rollback",
                unwind=5,
                fast_pr=True,
                extra_defines=("SSCM_SCAN_PART=1", "SSCM_HIST_SLOT_MAX_BYTES=150u"),
                unwindset=(
                    "sscm_scan_csr_chunk.3:4",
                    "sscm_scan_csr_loop.1:3",
                    "sscm_scan_csr_loop.0:4",
                    "sscm_sort_kv64_insertion.0:3",
                    "sscm_sort_kv64_insertion.1:4",
                    "sscm_dedup_kv64.0:3",
                ),
            ),
            HarnessSpec(
                "harness_scan_csr_rollback",
                unwind=5,
                fast_pr=True,
                extra_defines=("SSCM_SCAN_PART=2", "SSCM_HIST_SLOT_MAX_BYTES=150u"),
                unwindset=(
                    "sscm_scan_csr_chunk.3:4",
                    "sscm_scan_csr_loop.1:3",
                    "sscm_scan_csr_loop.0:4",
                    "sscm_sort_kv64_insertion.0:3",
                    "sscm_sort_kv64_insertion.1:4",
                    "sscm_dedup_kv64.0:3",
                ),
            ),
            *(
                HarnessSpec(
                    "harness_scan_csr_rollback",
                    unwind=5,
                    fast_pr=True,
                    extra_defines=(
                        f"SSCM_SCAN_PART={part}",
                        "SSCM_SCAN_SCEN_MODE=1",
                        f"SSCM_SCAN_IP64={ip64}",
                        f"SSCM_SCAN_IDX64={ix64}",
                    ),
                    unwindset=(
                        "sscm_scan_csr_chunk.3:4",
                        "sscm_scan_csr_loop.1:3",
                        "sscm_scan_csr_loop.0:4",
                        "sscm_sort_kv64_insertion.0:3",
                        "sscm_sort_kv64_insertion.1:4",
                        "sscm_dedup_kv64.0:3",
                    ),
                )
                for part in (3, 4, 5, 6)
                for ip64 in (0, 1)
                for ix64 in (0, 1)
            ),
            *(
                HarnessSpec(
                    "harness_scan_csr_rollback",
                    unwind=5,
                    fast_pr=True,
                    extra_defines=(
                        f"SSCM_SCAN_PART={part}",
                        "SSCM_SCAN_SCEN_MODE=2",
                        f"SSCM_SCAN_IP64={ip64}",
                        f"SSCM_SCAN_IDX64={ix64}",
                    ),
                    unwindset=(
                        "sscm_scan_csr_chunk.3:4",
                        "sscm_scan_csr_loop.1:3",
                        "sscm_scan_csr_loop.0:4",
                        "sscm_sort_kv64_insertion.0:3",
                        "sscm_sort_kv64_insertion.1:4",
                        "sscm_dedup_kv64.0:3",
                    ),
                )
                for part in (3, 4, 5, 6)
                for ip64 in (0, 1)
                for ix64 in (0, 1)
            ),
            HarnessSpec(
                "harness_val_eval_4tier_parity",
                unwind=3,
                fast_pr=True,
                extra_defines=("SSCM_VAL_EVAL_PART=1", "SSCM_VAL_EVAL_VT=0"),
            ),
            HarnessSpec(
                "harness_val_eval_4tier_parity",
                unwind=3,
                fast_pr=True,
                extra_defines=("SSCM_VAL_EVAL_PART=1", "SSCM_VAL_EVAL_VT=1"),
            ),
            *(
                HarnessSpec(
                    "harness_val_eval_4tier_parity",
                    unwind=4,
                    fast_pr=True,
                    extra_defines=(
                        "SSCM_VAL_EVAL_PART=6",
                        f"SSCM_VAL_EVAL_HI_REGIME={hireg}",
                        f"SSCM_VAL_EVAL_EXACT_VT={evt}",
                        "SSCM_VAL_EVAL_CALL=1",
                        f"SSCM_VAL_EVAL_CPOST={cpost}",
                    ),
                )
                for hireg in (0, 1)
                for evt in (0, 1, 2, 3)
                for cpost in (0, 1)
            ),
            *(
                HarnessSpec(
                    "harness_val_eval_4tier_parity",
                    unwind=4,
                    fast_pr=True,
                    extra_defines=(
                        "SSCM_VAL_EVAL_PART=6",
                        f"SSCM_VAL_EVAL_HI_REGIME={hireg}",
                        f"SSCM_VAL_EVAL_VT_GRP={vtgrp}",
                        f"SSCM_VAL_EVAL_CALL={call_id}",
                        f"SSCM_VAL_EVAL_CPOST={cpost}",
                    ),
                )
                for hireg in (0, 1)
                for vtgrp in (0, 1)
                for call_id in (2, 3)
                for cpost in (0, 1)
            ),
            *(
                HarnessSpec(
                    "harness_val_eval_4tier_parity",
                    unwind=4,
                    fast_pr=True,
                    extra_defines=(
                        "SSCM_VAL_EVAL_PART=6",
                        f"SSCM_VAL_EVAL_HI_REGIME={hireg}",
                        f"SSCM_VAL_EVAL_VT_GRP={vtgrp}",
                        "SSCM_VAL_EVAL_CALL=4",
                    ),
                )
                for hireg in (0, 1)
                for vtgrp in (0, 1)
            ),
            *(
                HarnessSpec(
                    "harness_val_eval_4tier_parity",
                    unwind=4,
                    fast_pr=True,
                    extra_defines=(
                        "SSCM_VAL_EVAL_PART=2",
                        "SSCM_VAL_EVAL_DIRECT_VEC=1",
                        "SSCM_VERIFY_ELEM_UF=1",
                        f"SSCM_VAL_EVAL_BASE_IDX={bidx}",
                        f"SSCM_VAL_EVAL_DCALL={dcall}",
                    ),
                )
                for bidx in (0, 1, 2)
                for dcall in (1, 2, 3, 4)
            ),
            *(
                HarnessSpec(
                    "harness_val_eval_4tier_parity",
                    unwind=3,
                    fast_pr=True,
                    extra_defines=(
                        "SSCM_VAL_EVAL_PART=3",
                        "SSCM_VAL_EVAL_DIRECT_VEC=1",
                        "SSCM_VERIFY_ELEM_UF=1",
                        f"SSCM_VAL_EVAL_GOP={gop}",
                        f"SSCM_VAL_EVAL_DCALL={dcall}",
                    ),
                )
                for gop in ("SSCM_OP_EXPM1", "SSCM_OP_SQRT")
                for dcall in (1, 2, 3, 4)
            ),
            *(
                HarnessSpec(
                    "harness_val_eval_4tier_parity",
                    unwind=3,
                    fast_pr=True,
                    extra_defines=(
                        "SSCM_VAL_EVAL_PART=3",
                        "SSCM_VAL_EVAL_DIRECT_VEC=1",
                        f"SSCM_VAL_EVAL_GOP={gop}",
                    ),
                )
                for gop in (
                    "SSCM_OP_CLIP",
                    "SSCM_OP_GT",
                    "SSCM_OP_ABS",
                    "SSCM_OP_SIGN",
                    "SSCM_OP_FLOOR",
                    "SSCM_OP_CEIL",
                    "SSCM_OP_RINT",
                    "SSCM_OP_TRUNC",
                    "SSCM_OP_BOOL",
                    "SSCM_OP_INT_CAST",
                )
            ),
            *(
                HarnessSpec(
                    "harness_val_eval_4tier_parity",
                    unwind=3,
                    fast_pr=False,
                    extra_defines=(
                        "SSCM_VAL_EVAL_PART=4",
                        "SSCM_VAL_EVAL_DIRECT_VEC=1",
                        "SSCM_VERIFY_ELEM_UF=1",
                        f"SSCM_VAL_EVAL_GOP={gop}",
                        f"SSCM_VAL_EVAL_DCALL={dcall}",
                    ),
                )
                for gop in ("SSCM_OP_ASINH", "SSCM_OP_POW")
                for dcall in (1, 2, 3, 4)
            ),
            *(
                HarnessSpec(
                    "harness_val_eval_4tier_parity",
                    unwind=4,
                    fast_pr=True,
                    extra_defines=(
                        "SSCM_VAL_EVAL_PART=5",
                        "SSCM_VERIFY_ELEM_UF=1",
                        f"SSCM_VAL_EVAL_GOP={gop}",
                        f"SSCM_VAL_EVAL_CALL={call_id}",
                    ),
                )
                for gop in ("SSCM_OP_LOG1P", "SSCM_OP_ASINH")
                for call_id in (1, 2, 3, 5)
            ),
            *(
                HarnessSpec(
                    "harness_val_eval_col_w1_parity",
                    unwind=4,
                    fast_pr=True,
                    extra_defines=(
                        "SSCM_VERIFY_ELEM_UF=1",
                        f"SSCM_COLW1_GOP={gop}",
                    ),
                )
                for gop in ("SSCM_OP_SQRT", "SSCM_OP_LOG1P")
            ),
            HarnessSpec("harness_vmath_fastpath_identities", unwind=5, fast_pr=True, extra_defines=("SSCM_VMATH_FP_PART=1",)),
            HarnessSpec("harness_vmath_fastpath_identities", unwind=5, fast_pr=True, extra_defines=("SSCM_VMATH_FP_PART=2",)),
            HarnessSpec("harness_vmath_fastpath_identities", unwind=5, fast_pr=True, extra_defines=("SSCM_VMATH_FP_PART=3",)),
            HarnessSpec("harness_vmath_fastpath_identities", unwind=5, fast_pr=True, extra_defines=("SSCM_VMATH_FP_PART=4",)),
        ),
    ),
    SuiteSpec(
        filename="proof_matrix_indexing.c",
        phase="Phase 3",
        section="§5.1.7",
        defines=(),
        cbmc_only_defines=(
            "SSCM_BW_INIT_CAP=256u",
            "SSCM_VERIFY_BW_NO_REALLOC=1",
        ),
        harnesses=(
            *(
                HarnessSpec(
                    "harness_real_bytes_e2e_integration",
                    unwind=6,
                    fast_pr=(ehi in (64, 70)),
                    extra_defines=(f"SSCM_E2E_HI={ehi}",),
                    field_sensitivity=600,
                    unwindset=(
                        *make_small_store_unwindset(5, 24, 9, oracle_tile=False, max_n=3, max_g=4, max_s=2, max_f_mem=20, max_k=4),
                        "sscm_rmm_tr_acc_panels_f64.1:9",
                        "sscm_rmm_tr_acc_panels_f32.1:9",
                        "cbmc_memcpy_i32.0:66",
                        "cbmc_memset_i32.0:66",
                        "sscm_matmul_fast_tile_f32.4:5",
                        "sscm_rmatmul_fast_row_f32.5:5",
                        "sscm_rmm_seg_row_f32.4:5",
                        "sscm_matmul_fast_tile_f64.4:5",
                        "sscm_rmatmul_fast_row_f64.5:5",
                        "sscm_rmm_seg_row_f64.4:5",
                        "sscm_rmatmul.1:5",
                        "sscm_rmatmul.8:5",
                        "sscm_reduce_item.34:5",
                        "sscm_reduce_item.42:5",
                        "sscm_eval_core_only.0:2",
                        "sscm_eval_core_vec_f64.0:2",
                        "sscm_lut_fill_mask.0:5",
                        "sscm_lut_fill_mask.1:5",
                        "sscm_eval_lut_chunk_hi_f64.0:5",
                        "sscm_eval_lut_chunk_hi_f64.1:5",
                        "sscm_eval_lut_chunk_hi_f64.2:5",
                        "sscm_eval_lut_chunk_hi_f64.3:5",
                        "sscm_plan_vblock_direct.3:9",
                        "sscm_put_vblock.2:9",
                        "sscm_validate_vblock.1:9",
                        "sscm_validate_vblock.4:9",
                        "sscm_values_from_vh.1:9",
                        *(f"sscm_planes_to_u32.{i}:9" for i in range(9)),
                        "sscm_planes_to_u32_direct.0:9",
                        "sscm_vchunk_gt1.0:9",
                        "sscm_value_at_vh.0:9",
                        *(f"sscm_csr_stage_copy_item.{i}:10" for i in range(6)),
                        *(f"verify_e2e_view_ops.{i}:13" for i in range(25)),
                    ),
                )
                for ehi in range(64, 71)
            ),
            *(
                HarnessSpec(
                    "harness_tile_contract_bridge",
                    unwind=9,
                    fast_pr=(bth in (0, 2) and bv == 3),
                    extra_defines=(
                        "SSCM_BW_INIT_CAP=256u",
                        "SSCM_VERIFY_BW_NO_REALLOC=1",
                        "SSCM_VERIFY_DIRECT_PLANES=1",
                        "SSCM_VERIFY_DIRECT_VAL_EVAL=1",
                        "SSCM_VERIFY_FAST_PERM=1",
                        "SSCM_RADIX_BITS=2u",
                        "SSCM_RADIX_PASSES32=3u",
                        "SSCM_RADIX_PASSES64=4",
                        f"SSCM_BRIDGE_TH={bth}",
                        f"SSCM_BRIDGE_GUARD={bg}",
                        f"SSCM_BRIDGE_V11={bv}",
                        *((f"SSCM_BRIDGE_DENSE={bd}",) if bd is not None else ()),
                        "SSCM_SKIP_BUILD_XXH=1",
                        "SSCM_SKIP_ORACLE_DEEP_VALIDATE=1",
                    ),
                    field_sensitivity=400,
                    unwindset=(
                        *make_small_store_unwindset(
                            5 if bth == 0 else (9 if bth == 2 else 7),
                            12,
                            13,
                            max_n=3 if bth == 2 else 2,
                            max_g=3,
                            max_s=2,
                            max_f_mem=8,
                        ),
                        *(f"harness_tile_contract_bridge.{i}:{6 if bth < 2 else 9}" for i in range(16)),
                        *(f"bridge_verify_seek_batch.{i}:8" for i in range(5)),
                        "sscm_bitmap_seek_many.0:7",
                        "sscm_bitmap_seek_many.1:7",
                        "sscm_bitmap_seek_many.2:7",
                        "sscm_bitmap_seek_many.3:7",
                        "sscm_sef64_seek_many.0:7",
                        "sscm_sef64_seek_many.2:7",
                        "sscm_sef64_seek_many.4:7",
                        "sscm_absef64_seek_many.0:7",
                        "sscm_absef64_seek_many.2:7",
                        "sscm_absef64_seek_many.3:7",
                        "sscm_absef64_seek_many.5:7",
                        "sscm_plan_vblock_direct.3:4",
                        "sscm_put_vblock.2:4",
                        "sscm_put_planes_small_m.1:4",
                        "sscm_put_planes_small_m.3:2",
                        "sscm_read_planes_small_m.0:4",
                        "sscm_read_planes_small_m.1:2",
                        "sscm_read_planes_and_or_small_m.0:4",
                        "sscm_read_plane_point_small_m.0:4",
                        "sscm_read_planes_col_or_small_m.0:4",
                    ),
                )
                for bth in (0, 1, 2)
                for bg in (0, 1)
                for bd in ((None,) if bth == 0 else (0, 1))
                for bv in (2, 3)
            ),
            *(
                HarnessSpec(
                    "harness_matrix_views_transcode_and_cursor",
                    unwind=6,
                    fast_pr=(th == 1),
                    extra_defines=(
                        "SSCM_BW_INIT_CAP=256u",
                        "SSCM_VERIFY_BW_NO_REALLOC=1",
                        "SSCM_VERIFY_DIRECT_PLANES=1",
                        "SSCM_VERIFY_DIRECT_VAL_EVAL=1",
                        "SSCM_VERIFY_FAST_PERM=1",
                        "SSCM_RADIX_BITS=2u",
                        "SSCM_RADIX_PASSES32=3u",
                        "SSCM_RADIX_PASSES64=4",
                        "SSCM_MAT_PART=1",
                        f"SSCM_TEST_TH={th}",
                        "SSCM_VERIFY_ORACLE_TILE_CONTRACT=1",
                    ),
                    field_sensitivity=0,
                    unwindset=(
                        *make_small_store_unwindset(5, 16, oracle_tile=True, max_n=3, max_g=3, max_s=2, max_f_mem=12),
                        "harness_matrix_views_transcode_and_cursor.3:5",
                    ),
                )
                for th in (1, 2)
            ),
            *(
                HarnessSpec(
                    "harness_matrix_views_transcode_and_cursor",
                    unwind=6,
                    fast_pr=False,
                    extra_defines=(
                        "SSCM_BW_INIT_CAP=256u",
                        "SSCM_VERIFY_BW_NO_REALLOC=1",
                        "SSCM_VERIFY_DIRECT_PLANES=1",
                        "SSCM_VERIFY_DIRECT_VAL_EVAL=1",
                        "SSCM_VERIFY_FAST_PERM=1",
                        "SSCM_RADIX_BITS=2u",
                        "SSCM_RADIX_PASSES32=3u",
                        "SSCM_RADIX_PASSES64=4",
                        f"SSCM_MAT_PART={mp}",
                        f"SSCM_TEST_TH={th}",
                        f"SSCM_VIEW_DUP={vd}",
                        *((f"SSCM_VIEW_FULLR={vfr}",) if vfr is not None else ()),
                        "SSCM_VERIFY_ORACLE_TILE_CONTRACT=1",
                    ),
                    field_sensitivity=0,
                    unwindset=(
                        *make_small_store_unwindset(5, 16, oracle_tile=True, max_n=2, max_g=3, max_s=2, max_f_mem=12),
                        "harness_matrix_views_transcode_and_cursor.3:5",
                        "cursor_check_worker.0:6",
                        "cursor_check_worker.1:6",
                    ),
                )
                for mp in (2, 4, 5)
                for th in (0, 1)
                for vd in (0, 1)
                for vfr in ((0, 1, 2) if vd == 0 else (None,))
            ),
            *(
                HarnessSpec(
                    "harness_matrix_views_transcode_and_cursor",
                    unwind=6,
                    fast_pr=False,
                    extra_defines=(
                        "SSCM_BW_INIT_CAP=256u",
                        "SSCM_VERIFY_BW_NO_REALLOC=1",
                        "SSCM_VERIFY_DIRECT_PLANES=1",
                        "SSCM_VERIFY_DIRECT_VAL_EVAL=1",
                        "SSCM_VERIFY_FAST_PERM=1",
                        "SSCM_RADIX_BITS=2u",
                        "SSCM_RADIX_PASSES32=3u",
                        "SSCM_RADIX_PASSES64=4",
                        "SSCM_MAT_PART=3",
                        f"SSCM_TEST_TH={th}",
                        "SSCM_SKIP_BUILD_XXH=1",
                        "SSCM_SKIP_ORACLE_DEEP_VALIDATE=1",
                    ),
                    field_sensitivity=900,
                    unwindset=(
                        *make_small_store_unwindset(6, 16, 17, oracle_tile=False, max_n=3, max_g=3, max_s=2, max_f_mem=12),
                        "cbmc_memcpy_i32.0:66",
                        "cbmc_memset_i32.0:66",
                    ),
                )
                for th in (1, 2)
            ),
            *(
                HarnessSpec(
                    "harness_matrix_csr_csc_and_reduce_u64",
                    unwind=6,
                    fast_pr=(th == 2 and (vd == 1 or vfr == 1)),
                    extra_defines=(
                        "SSCM_BW_INIT_CAP=256u",
                        "SSCM_VERIFY_BW_NO_REALLOC=1",
                        "SSCM_VERIFY_DIRECT_PLANES=1",
                        "SSCM_VERIFY_DIRECT_VAL_EVAL=1",
                        "SSCM_VERIFY_FAST_PERM=1",
                        "SSCM_RADIX_BITS=2u",
                        "SSCM_RADIX_PASSES32=3u",
                        "SSCM_RADIX_PASSES64=4",
                        f"SSCM_MAT_CSC_PART={cp}",
                        f"SSCM_TEST_TH={th}",
                        f"SSCM_VIEW_DUP={vd}",
                        *((f"SSCM_VIEW_FULLR={vfr}",) if vfr is not None else ()),
                        "SSCM_VERIFY_ORACLE_TILE_CONTRACT=1",
                    ),
                    field_sensitivity=64,
                    unwindset=(
                        *make_small_store_unwindset(5, 16, oracle_tile=True, max_n=2, max_g=3, max_s=2, max_f_mem=12),
                        "harness_matrix_csr_csc_and_reduce_u64.4:17",
                        "harness_matrix_csr_csc_and_reduce_u64.7:17",
                    ),
                )
                for cp in (1, 2, 3)
                for th in (0, 2)
                for vd in (0, 1)
                for vfr in ((0, 1) if vd == 0 else (None,))
            ),
            *(
                HarnessSpec(
                    "harness_validator_soundness_and_col_nnz_exact",
                    unwind=6,
                    fast_pr=True,
                    extra_defines=(
                        "SSCM_BW_INIT_CAP=256u",
                        "SSCM_VERIFY_BW_NO_REALLOC=1",
                        "SSCM_VERIFY_DIRECT_PLANES=1",
                        "SSCM_VERIFY_DIRECT_VAL_EVAL=1",
                        "SSCM_VERIFY_FAST_PERM=1",
                        "SSCM_RADIX_BITS=2u",
                        "SSCM_RADIX_PASSES32=3u",
                        "SSCM_RADIX_PASSES64=4",
                        f"SSCM_VAL_MUT_KIND={mk}",
                        f"SSCM_TEST_TH={th}",
                        "SSCM_SKIP_BUILD_XXH=1",
                        "SSCM_SKIP_AUX_XXH=1",
                        "SSCM_VERIFY_PF_MAX=1",
                        *(("SSCM_VAL_CSC_FULL_TILE=1", "SSCM_VAL_PAYLOAD_ONLY_MUT=1") if mk in (2, 4) else ()),
                        *((f"SSCM_VAL_SLICE={vsl}",) if vsl is not None else ()),
                    ),
                    field_sensitivity=400,
                    unwindset=(
                        *make_small_store_unwindset(
                            4 if mk in (2, 4) else 3,
                            18,
                            4 if mk in (2, 4) else 5,
                            max_n=1 if mk in (2, 4) else 3,
                            max_g=3,
                            max_s=1 if mk in (2, 4) else 2,
                            max_f_mem=12,
                        ),
                        "cbmc_memcpy_i32.0:66",
                        "cbmc_memset_i32.0:66",
                        "sscm_init_aux_store.10:4",
                        "sscm_init_aux_store.11:4",
                        "sscm_sef_high_scan.0:4",
                        "sscm_sef_high_scan.1:4",
                        "sscm_sef_high_scan.2:2",
                        "sscm_sef_high_scan.3:2",
                        "sscm_sef64_get.0:2",
                        "sscm_sef64_subchunk.2:2",
                        "sscm_sef64_find_in_subchunk.1:2",
                        "sscm_sef64_seek_many.1:2",
                        "sscm_sef64_seek_many.3:2",
                        "sscm_absef64_seek_many.4:2",
                        "sscm_bitmap_ids.0:4",
                        "sscm_bitmap_ids.1:2",
                        "sscm_emit_iota_u32.0:4",
                        "sscm_sef64_decode.0:4",
                        "sscm_sef64_decode.1:4",
                        "sscm_ef_unpack_low.0:4",
                        "sscm_ef_unpack_low.1:2",
                        "sscm_ef_unpack_low.2:4",
                        "sscm_ef_unpack_low.3:4",
                        "sscm_planes_to_u32.0:10",
                        "sscm_planes_to_u32_direct.0:10",
                        f"harness_validator_soundness_and_col_nnz_exact.0:{97 if mk == 3 else 4}",
                        "harness_validator_soundness_and_col_nnz_exact.1:4",
                        "harness_validator_soundness_and_col_nnz_exact.2:4",
                        f"harness_validator_soundness_and_col_nnz_exact.5:{4 if mk in (2, 4) else 10}",
                        f"harness_validator_soundness_and_col_nnz_exact.6:{4 if mk in (2, 4) else 10}",
                        f"harness_validator_soundness_and_col_nnz_exact.7:{4 if mk in (2, 4) else 10}",
                        *(("harness_validator_soundness_and_col_nnz_exact.8:10",) if mk == 3 else ()),
                        *(
                            (
                                "sscm_sos_decode_range.2:3",
                                "sscm_to_dense.0:1",
                                "sscm_to_csc_fill.0:1",
                                "sscm_to_csc_fill.4:1",
                                "sscm_dense_item.27:2",
                                "cbmc_memset_i64.0:6",
                                "cbmc_memcpy_i64.0:6",
                                "sscm_validate_vblock.1:1",
                                "sscm_validate_vblock.4:1",
                                "sscm_values_from_vh.1:1",
                                "sscm_value_at_vh.0:1",
                                "sscm_ovf_lower_bound.0:3",
                                "sscm_read_plane_point_small_m.0:10",
                                "sscm_validate_pos_checkpoints.0:1",
                                "sscm_validate_pos_checkpoints.1:1",
                                "sscm_validate_pos_checkpoints.2:1",
                                "sscm_validate_pos_checkpoints.3:1",
                                "sscm_bitmap_pop_range.0:2",
                                "sscm_planes_to_u32_direct.0:10",
                                "sscm_planes_to_u32_direct.1:4",
                                "sscm_planes_to_u32.1:4",
                                "sscm_apply_mov_small_m.0:4",
                                "sscm_sef_high_scan.4:4",
                                "sscm_sef64_decode.2:2",
                                "sscm_sef64_decode.3:4",
                                "sscm_sef_locate_chunk.0:1",
                                "sscm_sef64_subchunk.0:4",
                                "sscm_sef64_subchunk.1:4",
                                "sscm_sef64_subchunk.2:2",
                                "sscm_sef64_subchunk.3:4",
                                "sscm_sef64_find_in_subchunk.0:4",
                                "sscm_sef64_find_in_subchunk.1:2",
                                "sscm_sef64_find_in_subchunk.2:4",
                                "sscm_read_planes_small_m.0:10",
                                "sscm_read_planes_small_m.1:6",
                                "sscm_read_planes_col_or_small_m.0:12",
                                "sscm_to_csc_indptr.0:4",
                                "sscm_to_csc_indptr.1:3",
                                "sscm_to_csc_indptr.2:2",
                                "sscm_to_csc_indptr.3:4",
                                "sscm_to_csc_indptr.4:4",
                                "sscm_to_csc_indptr.5:4",
                                "sscm_to_csc_fill.2:2",
                                "sscm_to_csc_fill.3:4",
                                "sscm_to_csc_fill.6:2",
                                "sscm_seek_seg_entries.0:4",
                                "sscm_seek_seg_entries.1:4",
                                "sscm_seek_seg_entries.2:4",
                                "sscm_bitmap_seek_many.0:4",
                                "sscm_bitmap_seek_many.1:4",
                                "sscm_bitmap_seek_many.2:4",
                                "sscm_bitmap_seek_many.3:4",
                                "sscm_bitmap_seek_many.4:2",
                                "sscm_sef64_seek_many.0:4",
                                "sscm_sef64_seek_many.2:4",
                                "sscm_sef64_seek_many.4:4",
                                "sscm_absef64_seek_many.0:4",
                                "sscm_absef64_seek_many.1:4",
                                "sscm_absef64_seek_many.2:4",
                                "sscm_absef64_seek_many.3:4",
                                "sscm_absef64_seek_many.5:4",
                            )
                            if mk in (2, 4)
                            else ()
                        ),
                    ),
                )
                for mk in (0, 1, 2, 3, 4)
                for th in ((0, 1) if mk in (0, 1) else (0,))
                for vsl in ((0, 1) if mk == 2 else (tuple(range(11)) if mk == 4 else (None,)))
            ),
        ),
    ),
    SuiteSpec(
        filename="proof_inmem_linalg.c",
        phase="Phase 7",
        section="§5.3 Suite 8",
        field_sensitivity=0,
        defines=(
            "SSCM_RMM_PANEL_MAX_COLS=2",
            "SSCM_RMM_PANEL_MIN_KT=2",
            "SSCM_SPA_ARRAY_MAX_K=2",
            "SSCM_HASH_SPA_INIT_CAP=4u",
        ),
        cbmc_only_defines=(
            "SSCM_BW_INIT_CAP=256u",
            "SSCM_VERIFY_BW_NO_REALLOC=1",
            "SSCM_VERIFY_DIRECT_PLANES=1",
            "SSCM_RADIX_BITS=2u",
            "SSCM_RADIX_PASSES32=3u",
            "SSCM_RADIX_PASSES64=4",
            "SSCM_SKIP_ORACLE_DEEP_VALIDATE=1",
            "SSCM_VERIFY_ORACLE_TILE_CONTRACT=1",
            "SSCM_VERIFY_DIRECT_VAL_EVAL=1",
            "SSCM_VERIFY_FAST_PERM=1",
            "SSCM_KMC=2",
            "SSCM_RMM_SEG_CAP=16u",
            "SSCM_RMM_TAPE_ROWS=16u",
            "SSCM_RMM_TAPE_NNZ=64u",
        ),
        harnesses=(
            HarnessSpec(
                "harness_scaled_matmul_range",
                unwind=6,
                fast_pr=True,
                field_sensitivity=64,
                unwindset=make_small_store_unwindset(
                    4, 10, oracle_tile=True, max_n=2, max_g=3, max_s=1, max_f_mem=16, max_k=2,
                ),
            ),
            *(
                HarnessSpec(
                    "harness_matmul_f32_f64",
                    unwind=6,
                    fast_pr=(f32 == 0 and th == 0 and nc == 5 and dup == 1 and sm == 1),
                    extra_defines=(
                        f"SSCM_MM_F32={f32}",
                        f"SSCM_MM_TH={th}",
                        f"SSCM_MM_NCOLS={nc}",
                        f"SSCM_MM_DUP={dup}",
                        f"SSCM_SCALE_MODE={sm}",
                    ),
                    field_sensitivity=64,
                    unwindset=(
                        *make_small_store_unwindset(
                            3, 10, oracle_tile=True,
                            max_n=5 if th == 2 else 2, max_g=3, max_s=2, max_f_mem=16,
                            max_k=nc + 1,
                        ),
                        "harness_matmul_f32_f64.0:57",
                        f"harness_matmul_f32_f64.1:{nc + 1}",
                        "harness_matmul_f32_f64.2:4",
                        "harness_matmul_f32_f64.3:4",
                        f"harness_matmul_f32_f64.4:{nc + 1}",
                        f"harness_matmul_f32_f64.5:{6 if th == 2 else 3}",
                        "harness_matmul_f32_f64.6:57",
                        f"harness_matmul_f32_f64.7:{nc + 1}",
                        "harness_matmul_f32_f64.8:4",
                        "harness_matmul_f32_f64.9:4",
                        f"harness_matmul_f32_f64.10:{nc + 1}",
                        f"harness_matmul_f32_f64.11:{6 if th == 2 else 3}",
                    ),
                )
                for f32 in (0, 1)
                for th in (0, 2)
                for nc in ((2, 5) if (f32 == 0 and th == 0) else (2,))
                for dup in (0, 1)
                for sm in (0, 1, 2)
            ),
            *(
                HarnessSpec(
                    "harness_rmatmul_4engines",
                    unwind=6,
                    fast_pr=False,
                    extra_defines=(f"SSCM_RMM_ENG={eng}", f"SSCM_RMM_F32={f32}", f"SSCM_SCALE_MODE={sm}"),
                    field_sensitivity=64,
                    unwindset=(
                        *make_small_store_unwindset(
                            3, 24, oracle_tile=True,
                            max_n=5 if eng == 2 else 3, max_g=4 if eng == 2 else 3, max_s=2, max_f_mem=18,
                            max_k=5 if eng == 1 else 3,
                        ),
                        "sscm_rmatmul.2:2",
                        "sscm_rmatmul.3:2",
                        "sscm_rmatmul.4:2",
                        "sscm_rmatmul.6:3",
                        "sscm_rmm_seg_run_f32.6:2",
                        "sscm_rmm_seg_run_f32.9:3",
                        "sscm_rmm_seg_run_f32.11:2",
                        "sscm_rmm_seg_run_f64.6:2",
                        "sscm_rmm_seg_run_f64.9:3",
                        "sscm_rmm_seg_run_f64.11:2",
                        "sscm_rmatmul_tr_fast.0:2",
                        "sscm_rmatmul_tr_fast.1:3",
                        "sscm_rmatmul_tr_fast.2:3",
                        "sscm_rmatmul_tr_fast.3:2",
                        "sscm_rmatmul_tr_fast.4:3",
                        "sscm_rmatmul_tr_fast.5:2",
                        "sscm_rmatmul_tr_fast.6:2",
                        "sscm_rmm_tr_plan_win.0:3",
                        "sscm_rmm_tr_plan_win.2:3",
                        "sscm_rmm_tr_plan_win.4:3",
                        "sscm_rmm_tr_scat_item.0:4",
                        "sscm_rmm_tr_scat_item.1:4",
                        "sscm_rmm_tr_acc_panels_f32.1:4",
                        "sscm_rmm_tr_acc_panels_f32.5:2",
                        "sscm_rmm_tr_acc_panels_f64.1:4",
                        "sscm_rmm_tr_acc_panels_f64.5:2",
                        "harness_rmatmul_4engines.0:49",
                        "harness_rmatmul_4engines.6:49",
                    ),
                )
                for eng in (0, 1, 2, 3)
                for f32 in (0, 1)
                for sm in (0, 1, 2)
            ),
            *(
                HarnessSpec(
                    "harness_sparse_spmm_and_gram",
                    unwind=6,
                    fast_pr=False,
                    extra_defines=(
                        f"SSCM_SPMM_PART={sp}",
                        f"SSCM_TEST_TH={th}",
                        f"SSCM_SCALE_MODE={sm}",
                        *((f"SSCM_GRAM_F32={gf}",) if gf is not None else ()),
                    ),
                    field_sensitivity=64,
                    unwindset=(
                        *make_small_store_unwindset(
                            4 if th == 2 else 3, 16, oracle_tile=True,
                            max_n=3, max_g=4, max_s=2, max_f_mem=18, max_k=3,
                        ),
                        "sscm_matmul_sparse_item.0:4",
                        "sscm_matmul_sparse.0:4",
                        "sscm_matmul_sparse.1:5",
                        "sscm_matmul_sparse.2:4",
                        "sscm_matmul_sparse.3:5",
                        "sscm_matmul_sparse.4:5",
                        "sscm_matmul_sparse.5:3",
                        "sscm_matmul_sparse.6:4",
                        "sscm_matmul_sparse.7:3",
                        "sscm_matmul_sparse.8:5",
                        "sscm_matmul_sparse.9:3",
                        "sscm_matmul_sparse.10:5",
                        "sscm_matmul_sparse.11:3",
                        "sscm_matmul_sparse.12:3",
                        "sscm_matmul_sparse.13:2",
                        "sscm_matmul_sparse.14:2",
                        *(
                            (
                                "harness_sparse_spmm_and_gram.0:4",
                                "harness_sparse_spmm_and_gram.1:5",
                                "harness_sparse_spmm_and_gram.2:5",
                                "harness_sparse_spmm_and_gram.3:4",
                                "harness_sparse_spmm_and_gram.4:4",
                            )
                            if sp == 1
                            else (
                                (
                                    "harness_sparse_spmm_and_gram.0:5",
                                    "harness_sparse_spmm_and_gram.1:4",
                                    "harness_sparse_spmm_and_gram.2:4",
                                    "harness_sparse_spmm_and_gram.3:5",
                                    "harness_sparse_spmm_and_gram.4:5",
                                )
                                if sp == 3
                                else ()
                            )
                        ),
                    ),
                )
                for sp in (1, 2, 3)
                for th in (0, 2)
                for sm in (0, 1, 2)
                for gf in ((0, 1) if sp == 3 else (None,))
            ),
            *(
                HarnessSpec(
                    "harness_spgemm_array_and_hash_spa",
                    unwind=6,
                    fast_pr=(sd == 0),
                    extra_defines=(f"SSCM_SPGEMM_DIR={sd}", f"SSCM_SPGEMM_HASH={uh}", f"SSCM_TEST_TH={th}"),
                    field_sensitivity=64,
                    unwindset=(
                        *make_small_store_unwindset(
                            3 if th == 0 else 5, 24, oracle_tile=True,
                            max_n=2, max_g=5 if sd == 1 else 3, max_s=2, max_f_mem=18, max_k=4,
                        ),
                        f"harness_spgemm_array_and_hash_spa.0:{10 if uh else 3}",
                        "harness_spgemm_array_and_hash_spa.1:4",
                        *(
                            (
                                "harness_spgemm_array_and_hash_spa.2:6",
                                f"harness_spgemm_array_and_hash_spa.3:{6 if uh else 4}",
                                f"harness_spgemm_array_and_hash_spa.4:{10 if uh else 3}",
                                "harness_spgemm_array_and_hash_spa.5:4",
                            )
                            if sd == 0
                            else (
                                "harness_spgemm_array_and_hash_spa.2:6",
                                "harness_spgemm_array_and_hash_spa.3:6",
                            )
                        ),
                        "sscm_spgemm_item.4:4",
                        "sscm_spgemm_item.5:2",
                        "sscm_spgemm_item_tr.2:4",
                        "sscm_spgemm_item_tr.3:2",
                        "sscm_matmul_sparse_csr.0:4",
                        "sscm_matmul_sparse_csr.1:6",
                        "sscm_matmul_sparse_csr.2:4",
                        "sscm_matmul_sparse_csr.3:4",
                        "sscm_matmul_sparse_csr.4:3",
                        "sscm_matmul_sparse_csr.5:4",
                        "sscm_matmul_sparse_csr.6:4",
                        "sscm_matmul_sparse_csr.7:4",
                        "sscm_matmul_sparse_csr.8:4",
                        "sscm_matmul_sparse_csr.9:3",
                        "sscm_matmul_sparse_csr.10:3",
                        "sscm_matmul_sparse_csr.11:2",
                        "sscm_matmul_sparse_csr.12:2",
                        "sscm_matmul_sparse_csr.13:2",
                        "sscm_assemble_spgemm_csr.0:3",
                        "sscm_assemble_spgemm_csr.1:2",
                        "sscm_hash_spa_init.0:6",
                        "sscm_hash_spa_add.0:6",
                        "sscm_hash_spa_add.1:6",
                        "sscm_hash_spa_grow.0:17",
                        "sscm_hash_spa_grow.1:5",
                        "sscm_hash_spa_grow.2:5",
                        "sscm_hash_spa_clear.0:6",
                        "sscm_hash_spa_clear.1:6",
                        "sscm_spa_scatter_row.0:4",
                        "sscm_spgemm_flush_row.0:6",
                        "sscm_spgemm_flush_row.1:6",
                        "sscm_spgemm_flush_row.2:6",
                        "sscm_spgemm_flush_row.3:6",
                        "sscm_spgemm_flush_row.4:6",
                        "sscm_sort_spa_cols.0:6",
                        "sscm_sort_spa_cols.1:6",
                        "sscm_spgemm_copy_item.0:6",
                        "sscm_spgemm_copy_item.1:6",
                        "sscm_spgemm_copy_item.2:6",
                        "sscm_spgemm_copy_item.3:6",
                    ),
                )
                for sd in (0, 1)
                for uh in (0, 1)
                for th in (0, 2)
            ),
            HarnessSpec(
                "harness_linalg_ieee754_ub_and_nan",
                unwind=6,
                fast_pr=True,
                unwindset=(
                    *make_small_store_unwindset(4, 16, oracle_tile=True, max_n=2, max_g=3, max_s=2, max_f_mem=12, max_k=3),
                    "harness_linalg_ieee754_ub_and_nan.0:9",
                ),
            ),
        ),
    ),
    SuiteSpec(
        filename="proof_inmem_reduce.c",
        phase="Phase 7",
        section="§5.3 Suite 9",
        field_sensitivity=0,
        defines=(
            "SSCM_REDUCE_SLOT_MAX_BYTES=200u",
            "SSCM_HIST_SLOT_MAX_BYTES=200u",
            "SSCM_TOK_STK_CAP=2u",
        ),
        cbmc_only_defines=(
            "SSCM_BW_INIT_CAP=256u",
            "SSCM_VERIFY_BW_NO_REALLOC=1",
            "SSCM_VERIFY_DIRECT_PLANES=1",
            "SSCM_RADIX_BITS=2u",
            "SSCM_RADIX_PASSES32=3u",
            "SSCM_RADIX_PASSES64=4",
            "SSCM_SKIP_ORACLE_DEEP_VALIDATE=1",
            "SSCM_VERIFY_ORACLE_TILE_CONTRACT=1",
            "SSCM_VERIFY_DIRECT_VAL_EVAL=1",
            "SSCM_VERIFY_FAST_PERM=1",
            "SSCM_KMC=2",
        ),
        harnesses=(
            *(
                HarnessSpec(
                    "harness_reduce_minmax_nnz_and_moments",
                    unwind=6,
                    fast_pr=True,
                    extra_defines=(f"SSCM_RED_G={rg}", f"SSCM_TEST_TH={th}", f"SSCM_RED_EMPTY={re_flag}"),
                    field_sensitivity=64,
                    unwindset=(
                        *make_small_store_unwindset(4 if th == 0 else 6, 16, oracle_tile=True, max_n=3, max_g=rg, max_s=2, max_f_mem=16),
                        "sscm_reduce.6:10",
                        "sscm_reduce.7:10",
                    ),
                )
                for rg in (2, 3)
                for th in (0, 1)
                for re_flag in (0, 1)
            ),
            *(
                HarnessSpec(
                    "harness_reduce_moments_0ulp",
                    unwind=6,
                    fast_pr=(mp == 1),
                    extra_defines=(f"SSCM_TEST_TH={th}", f"SSCM_MOM_PART={mp}"),
                    field_sensitivity=64,
                    unwindset=make_small_store_unwindset(5, 16, oracle_tile=True, max_n=4, max_g=3, max_s=2, max_f_mem=16),
                )
                for th in (0, 2)
                for mp in (1, 2)
            ),
            *(
                HarnessSpec(
                    "harness_group_reduce_4engines",
                    unwind=6,
                    fast_pr=False,
                    extra_defines=(f"SSCM_GR_MODE={gm}",),
                    field_sensitivity=64,
                    unwindset=(
                        *make_small_store_unwindset(3, 18, oracle_tile=True, max_n=3, max_g=3, max_s=2, max_f_mem=18),
                        "sscm_group_reduce.3:3",
                        *(f"sscm_group_reduce_item.{i}:4" for i in (0, 1, 3, 5, 7, 8, 9, 11, 13, 15, 16, 17, 18, 19, 21, 23)),
                        "harness_group_reduce_4engines.0:4",
                        "harness_group_reduce_4engines.1:13",
                        "harness_group_reduce_4engines.2:4",
                        "harness_group_reduce_4engines.3:4",
                        "harness_group_reduce_4engines.4:4",
                        "sscm_group_reduce_item.31:13",
                        "sscm_group_reduce_item.32:13",
                        "sscm_group_reduce_item.33:13",
                        "sscm_group_merge_slots_item.0:13",
                        "sscm_group_merge_slots_item.2:13",
                        "sscm_group_merge_slots_item.4:13",
                        "sscm_group_merge_slots_item.6:13",
                        "sscm_group_merge_slots_item.8:13",
                        "sscm_group_merge_slots_item.10:13",
                        "sscm_group_permute_item.0:13",
                        "sscm_group_permute_item.1:13",
                        "sscm_group_permute_item.2:13",
                    ),
                )
                for gm in (0, 2)
            ),
            *(
                HarnessSpec(
                    "harness_group_reduce_4engines",
                    unwind=6,
                    fast_pr=False,
                    extra_defines=(f"SSCM_GR_MODE={gm}", f"SSCM_GR_SUB={gs}"),
                    field_sensitivity=64,
                    unwindset=(
                        *make_small_store_unwindset(3, 18, oracle_tile=True, max_n=5 if gm == 3 else 3, max_g=3, max_s=2, max_f_mem=18),
                        *(
                            (
                                "sscm_group_reduce.3:3",
                                *(f"sscm_group_reduce_item.{i}:4" for i in (0, 1, 3, 5, 7, 8, 9, 11, 13, 15, 16, 17, 18, 19, 21, 23)),
                                "harness_group_reduce_4engines.0:4",
                                "harness_group_reduce_4engines.2:4",
                                "harness_group_reduce_4engines.3:4",
                                "harness_group_reduce_4engines.4:3",
                            )
                            if gm == 1
                            else ()
                        ),
                        "harness_group_reduce_4engines.1:13",
                        "sscm_group_reduce_item.31:13",
                        "sscm_group_reduce_item.32:13",
                        "sscm_group_reduce_item.33:13",
                        "sscm_group_merge_slots_item.0:13",
                        "sscm_group_merge_slots_item.2:13",
                        "sscm_group_merge_slots_item.4:13",
                        "sscm_group_merge_slots_item.6:13",
                        "sscm_group_merge_slots_item.8:13",
                        "sscm_group_merge_slots_item.10:13",
                        "sscm_group_permute_item.0:13",
                        "sscm_group_permute_item.1:13",
                        "sscm_group_permute_item.2:13",
                    ),
                )
                for gm in (1, 3)
                for gs in (1, 2)
            ),
            *(
                HarnessSpec(
                    "harness_group_reduce_4engines",
                    unwind=6,
                    fast_pr=False,
                    extra_defines=("SSCM_GR_MODE=1", "SSCM_GR_FORCE_BY_GROUP=0", f"SSCM_GR_SUB={gs}"),
                    field_sensitivity=64,
                    unwindset=(
                        *make_small_store_unwindset(3, 18, oracle_tile=True, max_n=3, max_g=3, max_s=2, max_f_mem=18),
                        "harness_group_reduce_4engines.1:13",
                        "sscm_group_reduce_item.31:13",
                        "sscm_group_reduce_item.32:13",
                        "sscm_group_reduce_item.33:13",
                        "sscm_group_merge_slots_item.0:13",
                        "sscm_group_merge_slots_item.2:13",
                        "sscm_group_merge_slots_item.4:13",
                        "sscm_group_merge_slots_item.6:13",
                        "sscm_group_merge_slots_item.8:13",
                        "sscm_group_merge_slots_item.10:13",
                        "sscm_group_permute_item.0:13",
                        "sscm_group_permute_item.1:13",
                        "sscm_group_permute_item.2:13",
                    ),
                )
                for gs in (1, 2)
            ),
            *(
                HarnessSpec(
                    "harness_topn_scanners_and_packers",
                    unwind=6,
                    fast_pr=True,
                    extra_defines=(f"SSCM_PACK_PART={pp}", f"SSCM_TEST_TH={th}"),
                    field_sensitivity=64,
                    unwindset=make_small_store_unwindset(5, 18, oracle_tile=True, max_n=3, max_g=4, max_s=2, max_f_mem=16),
                )
                for pp in (1, 4)
                for th in (0, 1)
            ),
            *(
                HarnessSpec(
                    "harness_topn_scanners_and_packers",
                    unwind=6,
                    fast_pr=True,
                    extra_defines=(f"SSCM_PACK_PART={pp}",),
                    field_sensitivity=64,
                    unwindset=make_small_store_unwindset(5, 65 if pp == 2 else 18, oracle_tile=True, max_n=3, max_g=4, max_s=2, max_f_mem=16),
                )
                for pp in (2, 3)
            ),
        ),
        concrete_variants=(
            ("default", ()),
            ("gr_arena", ("SSCM_GR_FORCE_BY_GROUP=0",)),
        ),
    ),
)


@dataclass
class RunRecord:
    suite: str
    target: str
    mode: str
    status: str
    wall_sec: float
    peak_rss_mb: float
    covers_hit: int
    covers_total: int
    detail: str = ""
    source_sha256: str = ""
    preprocessed_sha256: str = ""
    defines: tuple[str, ...] = ()
    unwind: int = 0
    unwindset: tuple[str, ...] = ()
    reached_goals: tuple[str, ...] = ()


def _tool_version(cmd: list[str]) -> str:
    exe = shutil.which(cmd[0])
    if not exe:
        return "not-installed"
    try:
        p = subprocess.run(cmd, capture_output=True, text=True, timeout=10, check=False)
        out = (p.stdout or p.stderr).strip().splitlines()
        return out[0].strip() if out else "unknown"
    except Exception as exc:
        return f"error ({exc})"


def _count_source_covers(c_path: Path) -> int:
    text = c_path.read_text(encoding="utf-8")
    # Strip block and line comments before counting `SSCM_COVER(`
    no_block = re.sub(r"/\*.*?\*/", "", text, flags=re.DOTALL)
    no_comments = re.sub(r"//[^\n]*", "", no_block)
    return len(re.findall(r"\bSSCM_COVER\s*\(", no_comments))


def _extract_c_function_body(text: str, fn_name: str) -> str:
    m = re.search(rf"\bvoid\s+{re.escape(fn_name)}\s*\(\s*void\s*\)\s*\{{", text)
    if not m:
        return ""
    depth = 1
    pos = m.end()
    n = len(text)
    in_str = False
    in_chr = False
    while pos < n and depth > 0:
        ch = text[pos]
        if ch == "\\" and (in_str or in_chr):
            pos += 2
            continue
        if ch == '"' and not in_chr:
            in_str = not in_str
        elif ch == "'" and not in_str:
            in_chr = not in_chr
        elif not in_str and not in_chr:
            if ch == "{":
                depth += 1
            elif ch == "}":
                depth -= 1
        pos += 1
    return text[m.end() : pos]


def _count_function_covers(c_path: Path, fn_name: str) -> int:
    text = c_path.read_text(encoding="utf-8")
    no_block = re.sub(r"/\*.*?\*/", "", text, flags=re.DOTALL)
    no_comments = re.sub(r"//[^\n]*", "", no_block)
    body = _extract_c_function_body(no_comments, fn_name)
    return len(re.findall(r"\bSSCM_COVER\s*\(", body))


def _count_preprocessed_covers(c_path: Path, fn_name: str, defines: list[str]) -> tuple[int, str]:
    """Preprocess `c_path` with the exact active CBMC macros to obtain:
      1. Exact active `__CPROVER_cover(...)` goal count inside `fn_name` after `#if`/`#ifdef` evaluation.
      2. SHA-256 digest of the preprocessed translation unit for audit traceability.
    """
    cc_cand = (
        shutil.which(os.environ.get("CC", "clang"))
        or shutil.which("clang")
        or shutil.which("cc")
        or shutil.which("gcc")
    )
    if cc_cand:
        try:
            p = subprocess.run(
                [
                    cc_cand,
                    "-E",
                    "-P",
                    "-std=c11",
                    "-D__CPROVER__=1",
                    "-DSSCM_CBMC_COVER_PASS=1",
                    *defines,
                    str(c_path),
                ],
                cwd=str(ROOT_DIR),
                capture_output=True,
                text=True,
                timeout=30,
                check=False,
            )
            if p.returncode == 0 and p.stdout:
                pp_sha = hashlib.sha256(p.stdout.encode("utf-8")).hexdigest()
                body = _extract_c_function_body(p.stdout, fn_name)
                if body:
                    return len(re.findall(r"\b__CPROVER_cover\s*\(", body)), pp_sha
        except Exception:
            pass
    return _count_function_covers(c_path, fn_name), ""


def _run_timed(cmd: list[str], timeout_sec: int) -> tuple[int, str, float, float, bool]:
    """Execute `cmd` in its own process group + isolated TMPDIR with wall-clock & peak RSS measurement."""
    time_bin = Path("/usr/bin/time")
    wrapped = list(cmd)
    use_bsd_time = False
    use_gnu_time = False
    if time_bin.exists():
        if sys.platform == "darwin":
            wrapped = [str(time_bin), "-l", *cmd]
            use_bsd_time = True
        elif sys.platform.startswith("linux"):
            wrapped = [str(time_bin), "-v", *cmd]
            use_gnu_time = True

    job_tmp = Path("/tmp") / f"sscm_cbmc_job_{os.getpid()}_{threading.get_ident()}_{next(_TMP_SEQ)}"
    job_tmp.mkdir(parents=True, exist_ok=True)
    env = dict(os.environ)
    env["TMPDIR"] = str(job_tmp)

    t0 = time.perf_counter()
    proc: subprocess.Popen[str] | None = None
    try:
        proc = subprocess.Popen(
            wrapped,
            cwd=str(ROOT_DIR),
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            text=True,
            env=env,
            start_new_session=True,
        )
        out_s, err_s = proc.communicate(timeout=timeout_sec)
        dt = time.perf_counter() - t0
        combined = (out_s or "") + ("\n" + err_s if err_s else "")
        retcode = proc.returncode
    except subprocess.TimeoutExpired as exc:
        if proc is not None:
            try:
                os.killpg(proc.pid, signal.SIGKILL)
            except ProcessLookupError:
                pass
            try:
                proc.communicate(timeout=5)
            except Exception:
                pass
        dt = time.perf_counter() - t0
        out = (exc.stdout or b"").decode("utf-8", errors="replace") if isinstance(exc.stdout, bytes) else (exc.stdout or "")
        err = (exc.stderr or b"").decode("utf-8", errors="replace") if isinstance(exc.stderr, bytes) else (exc.stderr or "")
        return -9, f"{out}\n{err}\nTIMEOUT after {timeout_sec}s", dt, 0.0, True
    finally:
        try:
            for tf in job_tmp.iterdir():
                if tf.is_file() and tf.stat().st_size > 0:
                    os.truncate(tf, 0)
        except Exception:
            pass

    rss_mb = 0.0
    if use_bsd_time:
        m = re.search(r"(\d+)\s+maximum resident set size", combined)
        if m:
            rss_mb = float(m.group(1)) / (1024.0 * 1024.0)
    elif use_gnu_time:
        m = re.search(r"Maximum resident set size \(kbytes\):\s*(\d+)", combined)
        if m:
            rss_mb = float(m.group(1)) / 1024.0

    if rss_mb <= 0.0 and resource is not None:
        ru = resource.getrusage(resource.RUSAGE_CHILDREN).ru_maxrss
        rss_mb = float(ru) / (1024.0 * 1024.0) if sys.platform == "darwin" else float(ru) / 1024.0

    return retcode, combined, dt, rss_mb, False


_CBMC_CAP_CACHE: dict[str, tuple[list[str], bool]] = {}


def _cbmc_capabilities(cbmc_bin: str) -> tuple[list[str], bool]:
    cached = _CBMC_CAP_CACHE.get(cbmc_bin)
    if cached is not None:
        return cached
    solver_args: list[str] = ["--bitwuzla"]
    if not shutil.which("bitwuzla"):
        solver_args = ["--z3"] if shutil.which("z3") else []
    has_field_sens = True
    exe = shutil.which(cbmc_bin)
    if exe:
        try:
            p = subprocess.run([exe, "--help"], capture_output=True, text=True, timeout=10, check=False)
            help_txt = (p.stdout or "") + "\n" + (p.stderr or "")
            has_field_sens = "--max-field-sensitivity-array-size" in help_txt
            if solver_args == ["--bitwuzla"] and "--bitwuzla" not in help_txt:
                solver_args = ["--z3"] if ("--z3" in help_txt and shutil.which("z3")) else []
        except Exception:
            pass
    res = (solver_args, has_field_sens)
    _CBMC_CAP_CACHE[cbmc_bin] = res
    return res


@dataclass(frozen=True)
class CoverParseReport:
    unique_fn_sat_ids: tuple[str, ...]
    unique_all_sat_ids: tuple[str, ...]
    fail_ids: tuple[str, ...]
    has_duplicates: bool
    has_foreign_ids: bool
    summary_hit: int | None
    summary_total: int | None


def _parse_cbmc_cover_for_function(output: str, fn_name: str | None = None) -> CoverParseReport | None:
    matches = list(re.finditer(r"\[([^\]]+\.coverage\.\d+)\][^\n]*:\s*(SATISFIED|FAILED)\b", output))
    m_sum = re.search(r"\*\*\s*(\d+)\s+of\s+(\d+)\s+covered", output)
    if not matches and m_sum is None:
        return None

    raw_sat = [m.group(1) for m in matches if m.group(2) == "SATISFIED"]
    raw_fail = [m.group(1) for m in matches if m.group(2) == "FAILED"]
    fail_set = set(raw_fail)
    has_duplicates = (
        len(set(raw_sat)) != len(raw_sat)
        or len(fail_set) != len(raw_fail)
        or bool(set(raw_sat) & fail_set)
    )
    unique_all_sat = tuple(dict.fromkeys(pid for pid in raw_sat if pid not in fail_set))
    unique_fail = tuple(dict.fromkeys(raw_fail))

    if fn_name:
        pfx = f"{fn_name}.coverage."
        unique_fn_sat = tuple(pid for pid in unique_all_sat if pid.startswith(pfx))
        has_foreign = any(not pid.startswith(pfx) for pid in unique_all_sat) or any(
            not pid.startswith(pfx) for pid in unique_fail
        )
    else:
        unique_fn_sat = unique_all_sat
        has_foreign = False

    sum_hit = int(m_sum.group(1)) if m_sum is not None else None
    sum_tot = int(m_sum.group(2)) if m_sum is not None else None
    return CoverParseReport(
        unique_fn_sat_ids=unique_fn_sat,
        unique_all_sat_ids=unique_all_sat,
        fail_ids=unique_fail,
        has_duplicates=has_duplicates,
        has_foreign_ids=has_foreign,
        summary_hit=sum_hit,
        summary_total=sum_tot,
    )


def _parse_cbmc_cover_detailed(output: str, fn_name: str | None = None) -> tuple[int, int, tuple[str, ...]] | None:
    rep = _parse_cbmc_cover_for_function(output, fn_name=fn_name)
    if rep is None:
        return None
    hit = len(rep.unique_fn_sat_ids)
    line_tot = len(rep.unique_all_sat_ids) + len(rep.fail_ids)
    tot = max(line_tot, rep.summary_total if rep.summary_total is not None else 0)
    return hit, tot, rep.unique_fn_sat_ids


def _parse_cbmc_cover(output: str) -> tuple[int, int] | None:
    res = _parse_cbmc_cover_detailed(output)
    return (res[0], res[1]) if res is not None else None


def _run_concrete_suite(
    suite: SuiteSpec,
    cli_defines: list[str],
    timeout_sec: int,
    cc: str,
) -> list[RunRecord]:
    records: list[RunRecord] = []
    c_path = CBMC_DIR / suite.filename
    exp_covers = _count_source_covers(c_path)
    stem = c_path.stem

    variants = suite.concrete_variants if not cli_defines else (("custom", ()),)
    for vtag, vdefs in variants:
        bin_name = f"sscm_cbmc_concrete_{stem}_{vtag}_{os.getpid()}"
        bin_path = Path("/tmp") / bin_name
        defines = [
            "-DSSCM_FORCE_SCALAR=1",
            "-DSSCM_VERIFY_SEQ=1",
            *(f"-D{d}" for d in suite.defines),
            *(f"-D{d}" for d in vdefs),
            *(f"-D{d}" for d in cli_defines),
        ]
        compile_cmd = [
            cc,
            "-O2",
            "-std=c11",
            "-Wall",
            "-Wextra",
            "-Werror",
            "-ffp-contract=off",
            "-fsanitize=address,undefined",
            "-fno-sanitize-recover=all",
            *defines,
            str(c_path),
            "-o",
            str(bin_path),
            "-lm",
        ]
        t_c0 = time.perf_counter()
        c_proc = subprocess.run(
            compile_cmd,
            cwd=str(ROOT_DIR),
            capture_output=True,
            text=True,
            timeout=timeout_sec,
            check=False,
        )
        t_comp = time.perf_counter() - t_c0
        if c_proc.returncode != 0:
            records.append(
                RunRecord(
                    suite=suite.filename,
                    target=f"concrete:{vtag}",
                    mode="concrete",
                    status="COMPILE_FAIL",
                    wall_sec=t_comp,
                    peak_rss_mb=0.0,
                    covers_hit=0,
                    covers_total=exp_covers,
                    detail=(c_proc.stderr or c_proc.stdout).strip(),
                )
            )
            continue

        rc, out, dt, rss_mb, timed_out = _run_timed([str(bin_path)], timeout_sec)
        total_dt = t_comp + dt
        if timed_out:
            records.append(
                RunRecord(
                    suite=suite.filename,
                    target=f"concrete:{vtag}",
                    mode="concrete",
                    status="TIMEOUT",
                    wall_sec=total_dt,
                    peak_rss_mb=rss_mb,
                    covers_hit=0,
                    covers_total=exp_covers,
                    detail=f"Timed out after {timeout_sec}s",
                )
            )
            continue

        m = re.search(r"\[CBMC-CONCRETE PASS\].*?covers_hit=(\d+)/(\d+)", out)
        if rc != 0 or not m:
            err_lines = [
                ln for ln in out.splitlines()
                if "FAIL" in ln or "runtime error:" in ln or "AddressSanitizer" in ln or "UNREACHED" in ln
            ]
            detail = " | ".join(err_lines[:3]) if err_lines else f"exit={rc}"
            records.append(
                RunRecord(
                    suite=suite.filename,
                    target=f"concrete:{vtag}",
                    mode="concrete",
                    status="FAIL",
                    wall_sec=total_dt,
                    peak_rss_mb=rss_mb,
                    covers_hit=0,
                    covers_total=exp_covers,
                    detail=detail,
                )
            )
            continue

        hit_c = int(m.group(1))
        tot_c = int(m.group(2))
        if tot_c != exp_covers or hit_c != exp_covers:
            records.append(
                RunRecord(
                    suite=suite.filename,
                    target=f"concrete:{vtag}",
                    mode="concrete",
                    status="COVER_MISMATCH",
                    wall_sec=total_dt,
                    peak_rss_mb=rss_mb,
                    covers_hit=hit_c,
                    covers_total=tot_c,
                    detail=f"Expected {exp_covers}/{exp_covers} source covers, got {hit_c}/{tot_c}",
                )
            )
            continue

        records.append(
            RunRecord(
                suite=suite.filename,
                target=f"concrete:{vtag}",
                mode="concrete",
                status="PASS",
                wall_sec=total_dt,
                peak_rss_mb=rss_mb,
                covers_hit=hit_c,
                covers_total=tot_c,
                detail="100% cover reachability + 0 ASan/UBSan faults",
            )
        )
    return records


def _run_cbmc_harness(
    suite: SuiteSpec,
    hspec: HarnessSpec,
    cli_defines: list[str],
    skip_cover: bool,
    timeout_sec: int,
    cbmc_bin: str,
) -> RunRecord:
    c_path = CBMC_DIR / suite.filename
    src_sha256 = hashlib.sha256(c_path.read_bytes()).hexdigest()
    defines = [
        "-DSSCM_FORCE_SCALAR=1",
        "-DSSCM_VERIFY_SEQ=1",
        "-DSSCM_MAXT=2",
        *(f"-D{d}" for d in suite.defines),
        *(f"-D{d}" for d in suite.cbmc_only_defines),
        *(f"-D{d}" for d in hspec.extra_defines),
        *(f"-D{d}" for d in cli_defines),
    ]
    exp_fn_covers, pp_sha256 = _count_preprocessed_covers(c_path, hspec.function, defines)
    target_label = hspec.function
    if hspec.extra_defines:
        target_label += f" [{','.join(hspec.extra_defines)}]"

    # Pass A: Safety, Termination & Functional Assertions (--unwinding-assertions)
    # Bound fixed-trip-count table/bucket/header loops explicitly so tight data-dependent outer `--unwind`
    # bounds (10..30 on N <= 5, G <= 6 harnesses) never over-unwind nested data loops 200x200 times
    # (100% verified sound by `--unwinding-assertions` in Pass A!).
    ustrs = [
        "sscm_bw_reserve.0:4",
        "sscm_sef_l.0:5",
        "cbmc_assert_zero_pad.0:9",
        "memcmp.0:64",
        "cbmc_memcpy_const.0:600",
        "cbmc_memcpy_const.1:8",
        "cbmc_memset_const.0:600",
        "cbmc_memset_const.1:8",
        "cbmc_memcpy_dyn.0:20",
        "cbmc_memcpy_dyn.1:8",
        "cbmc_memset_dyn.0:20",
        "cbmc_memset_dyn.1:8",
        "cbmc_memcpy_f64_from_f64.0:80",
        "cbmc_memcpy_f64_from_any.0:80",
        "cbmc_memcpy_any_from_f64.0:80",
        "cbmc_memcpy_f32_from_f32.0:80",
        "cbmc_memcpy_f32_from_any.0:80",
        "cbmc_memcpy_any_from_f32.0:80",
        "cbmc_memset_f64.0:80",
        "cbmc_memset_f32.0:80",
        "cbmc_memcpy_u64.0:80",
        "cbmc_memcpy_i64.0:80",
        "cbmc_memcpy_u32.0:80",
        "cbmc_memcpy_i32.0:80",
        "cbmc_memcpy_u16.0:80",
        "cbmc_memcpy_i16.0:80",
        "cbmc_memset_u64.0:80",
        "cbmc_memset_i64.0:80",
        "cbmc_memset_u32.0:80",
        "cbmc_memset_i32.0:80",
        "cbmc_memset_u16.0:80",
        "cbmc_memset_i16.0:80",
        "cbmc_gen_perm_i32.0:7",
        "cbmc_gen_perm_i32.1:7",
        "cbmc_gen_perm_i32.2:7",
        "cbmc_sort_range_i32.0:6",
        "cbmc_sort_range_i32.1:6",
        "cbmc_gen_perm_i64.0:6",
        "cbmc_gen_perm_i64.1:6",
        "sscm_svec_init.0:65",
        "sscm_vchunk_gt1_small_k.0:5",
        "sscm_put_planes_small_m.0:6",
        "sscm_put_planes_small_m.1:12",
        "sscm_put_planes_small_m.2:6",
        "sscm_put_planes_small_m.3:12",
        "sscm_read_planes_small_m.0:12",
        "sscm_read_planes_small_m.1:12",
        "sscm_read_planes_and_or_small_m.0:23",
        "sscm_read_plane_point_small_m.0:23",
        "sscm_read_planes_col_or_small_m.0:12",
        "sscm_apply_mov_small_m.0:6",
        "qsort.0:20",
        "qsort.1:20",
        "sscm_csr_radix_u16_u64.1:5",
        "sscm_csr_radix_u16_u64.3:4",
        "sscm_csr_radix_sz_u64.1:5",
        "sscm_csr_radix_sz_u64.3:4",
        "sscm_sort_kv64_radix.2:5",
        "sscm_sort_kv64_radix.4:4",
        "sscm_sort_u64_by_hi32_radix.1:5",
        "sscm_sort_u64_by_hi32_radix.3:4",
        "sscm_plan_vblock_build_hist.1:194",
        "sscm_plan_vblock_build_hist.3:65",
        "sscm_plan_vblock.2:25",
        "sscm_init_aux_store.0:9",
        "sscm_init_aux_store.1:66",
        "sscm_init_aux_store.5:66",
        "sscm_init_aux_store.6:65",
        "sscm_open_and_validate_store.0:9",
        "sscm_sos_init.0:16",
        "sscm_xxh64.0:48",
        "sscm_capi_parallel_for_core.0:5",
        "sscm_capi_parallel_for_core.1:5",
        "sscm_svec_get_block64.5:65",
        "sscm_svec_get_block64.6:33",
        "sscm_sef_high_scan.2:8",
        "sscm_sef_high_scan.3:8",
        "sscm_sef_locate_chunk.0:4",
        "sscm_sef64_get.0:8",
        "sscm_sef64_subchunk.2:8",
        "sscm_sef64_find_in_subchunk.1:8",
        "sscm_sef64_seek_many.0:5",
        "sscm_sef64_seek_many.1:8",
        "sscm_sef64_seek_many.2:5",
        "sscm_sef64_seek_many.3:8",
        "sscm_sef64_seek_many.4:5",
        "sscm_bitmap_ids.1:6",
        "sscm_bitmap_pop_range.0:6",
        "sscm_bitmap_seek_many.0:5",
        "sscm_bitmap_seek_many.1:4",
        "sscm_bitmap_seek_many.2:5",
        "sscm_bitmap_seek_many.3:5",
        "sscm_bitmap_seek_many.4:6",
        "sscm_absef64_seek_many.0:5",
        "sscm_absef64_seek_many.2:5",
        "sscm_absef64_seek_many.3:4",
        "sscm_absef64_seek_many.4:8",
        "sscm_absef64_seek_many.5:5",
        "sscm_values_from_vh.4:4",
        "sscm_planes_to_u32.0:23",
        "sscm_planes_to_u32_direct.0:23",
        "sscm_put_bitmap64.0:3",
        "sscm_put_bitmap64.2:6",
        "sscm_put_sef64.1:3",
        "sscm_put_absef64.0:3",
        "sscm_validate_pos_checkpoints.0:3",
        "sscm_validate_pos_checkpoints.1:3",
        "sscm_validate_pos_checkpoints.2:3",
        "sscm_validate_pos_checkpoints.3:3",
        "sscm_lfor64_encode.3:3",
        "sscm_lfor64_init.1:3",
        "sscm_rbo_unpack_all.3:3",
        "sscm_pfor64_encode_any.10:2",
        "sscm_pfor64_encode_any.11:2",
        "sscm_pfor64_encode_any.12:2",
        "sscm_pfor64_init.0:8",
        "sscm_pfor64_init.4:2",
        "sscm_pfor64_unpack_u64.5:2",
        "sscm_pfor64_unpack_u64.6:8",
        "sscm_pfor64_unpack_u32.5:2",
        "sscm_pfor64_unpack_u32.6:8",
        *(f"sscm_zero_typed.{i}:80" for i in range(7)),
        "ref_seek_many.1:5",
        *hspec.unwindset,
    ]
    umap: dict[str, str] = {}
    for entry in ustrs:
        lid, bnd = entry.rsplit(":", 1)
        if lid.startswith("memcpy."):
            umap["cbmc_memcpy_dyn." + lid.split(".", 1)[1]] = bnd
        elif lid.startswith("memset."):
            umap["cbmc_memset_dyn." + lid.split(".", 1)[1]] = bnd
        else:
            umap[lid] = bnd
    common_unwindsets = [
        "--unwindset",
        ",".join(f"{lid}:{bnd}" for lid, bnd in umap.items()),
    ]
    solver_args, has_field_sens = _cbmc_capabilities(cbmc_bin)
    eff_fs = hspec.field_sensitivity if hspec.field_sensitivity is not None else suite.field_sensitivity
    fs_args = (
        ["--max-field-sensitivity-array-size", str(eff_fs)]
        if (eff_fs is not None and has_field_sens)
        else []
    )
    pass_a_cmd = [
        cbmc_bin,
        *solver_args,
        "--object-bits",
        "16",
        *fs_args,
        "--malloc-fail-assert",
        "--no-malloc-may-fail",
        "--drop-unused-functions",
        "--slice-formula",
        *common_unwindsets,
        "--bounds-check",
        "--pointer-check",
        "--memory-leak-check",
        "--signed-overflow-check",
        "--undefined-shift-check",
        "--div-by-zero-check",
        "--pointer-overflow-check",
        "--unwinding-assertions",
        "--unwind",
        str(hspec.unwind),
        "--function",
        hspec.function,
        *defines,
        str(c_path),
    ]
    audit_meta = {
        "source_sha256": src_sha256,
        "preprocessed_sha256": pp_sha256,
        "defines": tuple(defines),
        "unwind": hspec.unwind,
        "unwindset": hspec.unwindset,
    }
    rc_a, out_a, dt_a, rss_a, to_a = _run_timed(pass_a_cmd, timeout_sec)
    if to_a:
        return RunRecord(
            suite=suite.filename,
            target=target_label,
            mode="cbmc",
            status="TIMEOUT_PASS_A",
            wall_sec=dt_a,
            peak_rss_mb=rss_a,
            covers_hit=0,
            covers_total=exp_fn_covers,
            detail=f"Pass A timed out after {timeout_sec}s",
            **audit_meta,
        )
    lower_a = out_a.lower()
    if "unsupported" in lower_a and "verification successful" not in lower_a:
        return RunRecord(
            suite=suite.filename,
            target=target_label,
            mode="cbmc",
            status="UNSUPPORTED_OP",
            wall_sec=dt_a,
            peak_rss_mb=rss_a,
            covers_hit=0,
            covers_total=exp_fn_covers,
            detail="Solver reported unsupported operation",
            **audit_meta,
        )
    if rc_a != 0 or "VERIFICATION SUCCESSFUL" not in out_a:
        fail_lines = [ln.strip() for ln in out_a.splitlines() if "FAILURE" in ln or "VERIFICATION FAILED" in ln]
        if not fail_lines:
            fail_lines = [
                ln.strip()
                for ln in out_a.splitlines()
                if any(k in ln for k in ("ERROR", "Reason:", "Option:", "Invariant", "error:"))
            ]
        return RunRecord(
            suite=suite.filename,
            target=target_label,
            mode="cbmc",
            status="FAIL_PASS_A",
            wall_sec=dt_a,
            peak_rss_mb=rss_a,
            covers_hit=0,
            covers_total=exp_fn_covers,
            detail=" | ".join(fail_lines[:8]) if fail_lines else f"Pass A exit={rc_a}",
            **audit_meta,
        )

    if skip_cover:
        return RunRecord(
            suite=suite.filename,
            target=target_label,
            mode="cbmc",
            status="PASS_NO_COVER",
            wall_sec=dt_a,
            peak_rss_mb=rss_a,
            covers_hit=0,
            covers_total=exp_fn_covers,
            detail=f"Pass A VERIFICATION SUCCESSFUL (--skip-cover; 0/{exp_fn_covers} covers verified)",
            **audit_meta,
        )

    # Pass B: Explicit Branch & Regime Reachability (--cover cover, WITHOUT --unwinding-assertions)
    pass_b_cmd = [
        cbmc_bin,
        *solver_args,
        "--object-bits",
        "16",
        *fs_args,
        "--malloc-fail-assert",
        "--no-malloc-may-fail",
        "--drop-unused-functions",
        "--slice-formula",
        *common_unwindsets,
        "--cover",
        "cover",
        "--unwind",
        str(hspec.unwind),
        "--function",
        hspec.function,
        "-DSSCM_CBMC_COVER_PASS=1",
        *defines,
        str(c_path),
    ]
    rc_b, out_b, dt_b, rss_b, to_b = _run_timed(pass_b_cmd, timeout_sec)
    tot_dt = dt_a + dt_b
    peak_rss = max(rss_a, rss_b)
    if to_b:
        return RunRecord(
            suite=suite.filename,
            target=target_label,
            mode="cbmc",
            status="TIMEOUT_PASS_B",
            wall_sec=tot_dt,
            peak_rss_mb=peak_rss,
            covers_hit=0,
            covers_total=exp_fn_covers,
            detail=f"Pass B timed out after {timeout_sec}s",
            **audit_meta,
        )
    cov_rep = _parse_cbmc_cover_for_function(out_b, fn_name=hspec.function)
    if rc_b != 0 or cov_rep is None:
        return RunRecord(
            suite=suite.filename,
            target=target_label,
            mode="cbmc",
            status="FAIL_PASS_B",
            wall_sec=tot_dt,
            peak_rss_mb=peak_rss,
            covers_hit=0,
            covers_total=exp_fn_covers,
            detail=f"Pass B failed to parse coverage (exit={rc_b})",
            **audit_meta,
        )

    sat_ids = cov_rep.unique_fn_sat_ids
    hit_c = len(sat_ids)
    obs_tot = max(
        len(cov_rep.unique_all_sat_ids) + len(cov_rep.fail_ids),
        cov_rep.summary_total if cov_rep.summary_total is not None else 0,
        exp_fn_covers,
    )
    exp_id_set = {f"{hspec.function}.coverage.{i}" for i in range(1, exp_fn_covers + 1)}
    summary_mismatch = (
        cov_rep.summary_hit is not None
        and (cov_rep.summary_hit != exp_fn_covers or cov_rep.summary_total != exp_fn_covers)
    )
    bad_reasons: list[str] = []
    if cov_rep.fail_ids:
        bad_reasons.append(f"{len(cov_rep.fail_ids)} cover goal(s) FAILED")
    if cov_rep.has_duplicates:
        bad_reasons.append("duplicate cover property IDs reported")
    if cov_rep.has_foreign_ids:
        bad_reasons.append(f"foreign cover property IDs outside {hspec.function}")
    if set(sat_ids) != exp_id_set or len(cov_rep.unique_all_sat_ids) < exp_fn_covers:
        bad_reasons.append(
            f"satisfied {hit_c} unique {hspec.function} cover ID(s), expected {exp_fn_covers}"
        )
    if summary_mismatch:
        bad_reasons.append(
            f"summary {cov_rep.summary_hit}/{cov_rep.summary_total} != {exp_fn_covers}/{exp_fn_covers}"
        )

    if bad_reasons:
        return RunRecord(
            suite=suite.filename,
            target=target_label,
            mode="cbmc",
            status="INCOMPLETE_COVER",
            wall_sec=tot_dt,
            peak_rss_mb=peak_rss,
            covers_hit=hit_c,
            covers_total=obs_tot,
            detail=f"Pass B rejected cover evidence: {'; '.join(bad_reasons)}",
            reached_goals=sat_ids,
            **audit_meta,
        )

    return RunRecord(
        suite=suite.filename,
        target=target_label,
        mode="cbmc",
        status="PASS",
        wall_sec=tot_dt,
        peak_rss_mb=peak_rss,
        covers_hit=hit_c,
        covers_total=exp_fn_covers,
        detail=f"Pass A OK ({dt_a:.2f}s) + Pass B {hit_c}/{exp_fn_covers} (100%, {dt_b:.2f}s)",
        reached_goals=sat_ids,
        **audit_meta,
    )


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="SSCM two-pass CBMC & concrete ASan/UBSan proof runner.")
    mode_grp = parser.add_mutually_exclusive_group()
    mode_grp.add_argument("--all", action="store_true", help="Run all 10 proof suites & all harnesses (default).")
    mode_grp.add_argument("--fast", action="store_true", help="Run fast PR subset across all 10 proof suites.")
    parser.add_argument(
        "--concrete",
        action="store_true",
        help="Compile and execute native ASan+UBSan concrete self-tests + 100%% cover tracker.",
    )
    parser.add_argument(
        "--proof",
        type=str,
        action="append",
        default=None,
        help="Filter proof suite by filename or substring (repeatable).",
    )
    parser.add_argument(
        "--function",
        type=str,
        action="append",
        default=None,
        help="Filter specific harness_<name> entrypoint (repeatable).",
    )
    parser.add_argument(
        "--extra-define",
        action="append",
        default=[],
        help="Extra preprocessor define MACRO or MACRO=VAL (repeatable).",
    )
    parser.add_argument(
        "--filter-define",
        action="append",
        default=[],
        help="Filter formal sub-harnesses containing MACRO=VAL in extra_defines (repeatable).",
    )
    parser.add_argument("--skip-cover", action="store_true", help="Skip CBMC Pass B (for fast canary rejection).")
    parser.add_argument("--timeout", type=int, default=300, help="Per-pass timeout in seconds (default: 300).")
    parser.add_argument("--jobs", type=int, default=1, help="Number of concurrent CBMC harnesses (default: 1).")
    parser.add_argument("--cc", type=str, default=os.environ.get("CC", "clang"), help="C11 compiler for --concrete.")
    parser.add_argument("--cbmc-bin", type=str, default=os.environ.get("CBMC", "cbmc"), help="CBMC executable.")
    parser.add_argument("--json-out", type=str, default=None, help="Optional path to write JSON execution summary.")
    args = parser.parse_args(argv)

    selected_suites = [
        s for s in CBMC_MANIFEST
        if (not args.proof or any(pat in s.filename for pat in args.proof))
    ]
    if not selected_suites:
        print(f"[run_cbmc] ERROR: No proof suite matched --proof={args.proof!r}", file=sys.stderr)
        return 2

    clang_ver = _tool_version([args.cc, "--version"])
    cbmc_ver = _tool_version([args.cbmc_bin, "--version"])
    bitwuzla_ver = _tool_version(["bitwuzla", "--version"])

    mode_str = "CONCRETE (clang -fsanitize=address,undefined)" if args.concrete else "FORMAL CBMC (--bitwuzla 2-pass)"
    print(f"=== SSCM Proof Runner [{mode_str}] ===")
    print(f"  clang    : {clang_ver}")
    print(f"  cbmc     : {cbmc_ver}")
    print(f"  bitwuzla : {bitwuzla_ver}")
    if args.extra_define:
        print(f"  defines  : {args.extra_define}")
    print()

    if not args.concrete and not shutil.which(args.cbmc_bin):
        print(
            f"[run_cbmc] ERROR: `{args.cbmc_bin}` is not installed on PATH. "
            "Run inside verify/Dockerfile or pass `--concrete` for native ASan/UBSan pre-verification.",
            file=sys.stderr,
        )
        return 2

    t_start = time.perf_counter()
    records: list[RunRecord] = []

    if args.concrete:
        for suite in selected_suites:
            if args.function:
                matched = [h for h in suite.harnesses if h.function in args.function]
                if not matched:
                    continue
            recs = _run_concrete_suite(suite, args.extra_define, args.timeout, args.cc)
            for r in recs:
                print(
                    f"  [{r.status:4s}] {r.suite:36s} ({r.target:16s}) "
                    f"covers={r.covers_hit:2d}/{r.covers_total:<2d} "
                    f"time={r.wall_sec:5.2f}s rss={r.peak_rss_mb:5.1f}MB  {r.detail}"
                )
            records.extend(recs)
    else:
        work_items: list[tuple[SuiteSpec, HarnessSpec]] = []
        for suite in selected_suites:
            for hspec in suite.harnesses:
                if args.fast and not hspec.fast_pr and not args.function:
                    continue
                if args.function and hspec.function not in args.function:
                    continue
                if args.filter_define and not all(fd in hspec.extra_defines for fd in args.filter_define):
                    continue
                work_items.append((suite, hspec))

        def _exec_one(item: tuple[SuiteSpec, HarnessSpec]) -> RunRecord:
            suite_i, hspec_i = item
            rec_i = _run_cbmc_harness(
                suite_i, hspec_i, args.extra_define, args.skip_cover, args.timeout, args.cbmc_bin
            )
            print(
                f"  [{rec_i.status:8s}] {rec_i.suite:34s} :: {rec_i.target:42s} "
                f"covers={rec_i.covers_hit:2d}/{rec_i.covers_total:<2d} "
                f"time={rec_i.wall_sec:6.2f}s rss={rec_i.peak_rss_mb:6.1f}MB  {rec_i.detail}",
                flush=True,
            )
            return rec_i

        if args.jobs <= 1 or len(work_items) <= 1:
            records.extend(_exec_one(it) for it in work_items)
        else:
            with ThreadPoolExecutor(max_workers=min(args.jobs, len(work_items))) as pool:
                records.extend(pool.map(_exec_one, work_items))

    if not records:
        print("[run_cbmc] ERROR: Zero harnesses matched selection filters!", file=sys.stderr)
        return 2

    total_wall = time.perf_counter() - t_start
    allowed_ok = ("PASS", "PASS_NO_COVER") if args.skip_cover else ("PASS",)
    n_pass = sum(1 for r in records if r.status in allowed_ok)
    n_fail = len(records) - n_pass
    tot_cov_hit = sum(r.covers_hit for r in records if r.target.endswith("default") or r.mode == "cbmc")
    tot_cov_exp = sum(r.covers_total for r in records if r.target.endswith("default") or r.mode == "cbmc")

    print()
    pass_tag = "PASS (--skip-cover)" if args.skip_cover else "PASS"
    print(
        f"=== Summary: {n_pass}/{len(records)} {pass_tag}, {n_fail} FAIL | "
        f"Covers: {tot_cov_hit}/{tot_cov_exp} | Total wall: {total_wall:.2f}s ==="
    )

    if args.json_out:
        payload = {
            "mode": "concrete" if args.concrete else ("cbmc_skip_cover" if args.skip_cover else "cbmc"),
            "skip_cover": bool(args.skip_cover),
            "tools": {"clang": clang_ver, "cbmc": cbmc_ver, "bitwuzla": bitwuzla_ver},
            "total_wall_sec": total_wall,
            "passed": n_pass,
            "failed": n_fail,
            "covers_hit": tot_cov_hit,
            "covers_total": tot_cov_exp,
            "records": [asdict(r) for r in records],
        }
        Path(args.json_out).write_text(json.dumps(payload, indent=2), encoding="utf-8")

    return 0 if n_fail == 0 else 1


if __name__ == "__main__":
    raise SystemExit(main())
