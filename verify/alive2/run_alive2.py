#!/usr/bin/env python3
"""Alive2 SIMD & Single-Lane GPU Translation Validation Runner (VERIFICATION_PLAN.md §4).

Modes:
  --pilot             Run the mandatory 3-unit Phase-5 pilot gate (tv_pilot_units.c across avx2, avx512, neon).
  --all               Run the full Phase-5 suite (pilot, decode, vmath, spmm, gpu_lane across all targets).
  --emit-only         Cross-compile all .ll modules, rewrite vendor intrinsics (@llvm.x86.*, @llvm.aarch64.*,
                      @llvm.masked.compressstore.*, @llvm.roundeven.*) to @model_llvm_*, inline intrinsic_models.ll,
                      verify LLVM IR with clang/opt, and audit 0 unmodeled opaque intrinsics or external libcalls.
  --canary {2,3,4}    Compile with -DSSCM_CANARY_BUG_<k> and assert alive-tv refutes refinement with a counterexample.

Strict accounting invariant:
  Any compiler warning/error, unmodeled @llvm.x86.* / @llvm.aarch64.* intrinsic, uninterpreted external call,
  Alive2 error, unsupported IR instruction, solver timeout, or failed-to-prove query is a HARD FAILURE.
"""

from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor
import argparse
import json
import os
from pathlib import Path
import platform
import re
import resource
import shutil
import subprocess
import sys
import time
from typing import Any

REPO_ROOT = Path(__file__).resolve().parents[2]
ALIVE2_DIR = Path(__file__).resolve().parent
MODELS_LL = ALIVE2_DIR / "intrinsic_models.ll"
VALIDATE_MODELS_C = ALIVE2_DIR / "validate_intrinsic_models.c"

# Standard LLVM intrinsics natively modeled by Alive2's llvm2alive translator.
ALLOWED_GENERIC_LLVM_PREFIXES: tuple[str, ...] = (
    "@llvm.fabs.",
    "@llvm.sqrt.",
    "@llvm.floor.",
    "@llvm.ceil.",
    "@llvm.rint.",
    "@llvm.trunc.",
    "@llvm.fma.",
    "@llvm.fmuladd.",
    "@llvm.minnum.",
    "@llvm.maxnum.",
    "@llvm.minimum.",
    "@llvm.maximum.",
    "@llvm.copysign.",
    "@llvm.is.fpclass.",
    "@llvm.ctpop.",
    "@llvm.cttz.",
    "@llvm.ctlz.",
    "@llvm.fshl.",
    "@llvm.fshr.",
    "@llvm.bitreverse.",
    "@llvm.bswap.",
    "@llvm.smin.",
    "@llvm.smax.",
    "@llvm.umin.",
    "@llvm.umax.",
    "@llvm.abs.",
    "@llvm.uadd.sat.",
    "@llvm.usub.sat.",
    "@llvm.sadd.sat.",
    "@llvm.ssub.sat.",
    "@llvm.uadd.with.overflow.",
    "@llvm.usub.with.overflow.",
    "@llvm.umul.with.overflow.",
    "@llvm.sadd.with.overflow.",
    "@llvm.ssub.with.overflow.",
    "@llvm.smul.with.overflow.",
    "@llvm.vector.reduce.",
    "@llvm.memcpy.",
    "@llvm.memmove.",
    "@llvm.memset.",
    "@llvm.lifetime.start.",
    "@llvm.lifetime.end.",
    "@llvm.assume",
    "@llvm.experimental.noalias.scope.decl",
    "@llvm.stacksave",
    "@llvm.stackrestore",
)

SIMD_TARGETS: dict[str, dict[str, Any]] = {
    "avx2": {
        "triple": "x86_64-unknown-linux-gnu",
        "src_flags": [
            "-target",
            "x86_64-unknown-linux-gnu",
            "-DSSCM_FORCE_SCALAR=1",
        ],
        "tgt_flags": [
            "-target",
            "x86_64-unknown-linux-gnu",
            "-mavx2",
            "-mbmi",
            "-mbmi2",
            "-mlzcnt",
            "-mpopcnt",
        ],
    },
    "avx512": {
        "triple": "x86_64-unknown-linux-gnu",
        "src_flags": [
            "-target",
            "x86_64-unknown-linux-gnu",
            "-DSSCM_FORCE_SCALAR=1",
        ],
        "tgt_flags": [
            "-target",
            "x86_64-unknown-linux-gnu",
            "-mavx2",
            "-mbmi",
            "-mbmi2",
            "-mlzcnt",
            "-mpopcnt",
            "-mavx512f",
            "-mavx512bw",
            "-mavx512dq",
            "-mavx512vl",
        ],
    },
    "neon": {
        "triple": "aarch64-unknown-linux-gnu",
        "src_flags": [
            "-target",
            "aarch64-unknown-linux-gnu",
            "-DSSCM_FORCE_SCALAR=1",
        ],
        "tgt_flags": ["-target", "aarch64-unknown-linux-gnu"],
    },
}

GPU_TARGETS: dict[str, dict[str, Any]] = {
    "gpu_x86_64": {
        "triple": "x86_64-unknown-linux-gnu",
        "src_flags": [
            "-target",
            "x86_64-unknown-linux-gnu",
            "-DSSCM_FORCE_SCALAR=1",
            "-DSSCM_TV_GPU_SRC=1",
        ],
        "tgt_flags": [
            "-target",
            "x86_64-unknown-linux-gnu",
            "-DSSCM_FORCE_SCALAR=1",
            "-DSSCM_TV_GPU_TGT=1",
        ],
    },
    "gpu_aarch64": {
        "triple": "aarch64-unknown-linux-gnu",
        "src_flags": [
            "-target",
            "aarch64-unknown-linux-gnu",
            "-DSSCM_FORCE_SCALAR=1",
            "-DSSCM_TV_GPU_SRC=1",
        ],
        "tgt_flags": [
            "-target",
            "aarch64-unknown-linux-gnu",
            "-DSSCM_FORCE_SCALAR=1",
            "-DSSCM_TV_GPU_TGT=1",
        ],
    },
}

SUITES: list[dict[str, Any]] = [
    {
        "name": "pilot",
        "source": ALIVE2_DIR / "tv_pilot_units.c",
        "lang": "c",
        "opt": "-O2",
        "extra_src_flags": ["-fno-vectorize", "-fno-slp-vectorize"],
        "extra_tgt_flags": ["-fno-vectorize", "-fno-slp-vectorize"],
        "targets": SIMD_TARGETS,
        "unroll": 64,
    },
    {
        "name": "decode",
        "source": ALIVE2_DIR / "tv_decode_units.c",
        "lang": "c",
        "opt": "-O2",
        "extra_src_flags": ["-DSSCM_VERIFY_DIRECT_PLANES=1", "-fno-vectorize", "-fno-slp-vectorize"],
        "extra_tgt_flags": ["-DSSCM_VERIFY_DIRECT_PLANES=1", "-fno-vectorize", "-fno-slp-vectorize"],
        "targets": SIMD_TARGETS,
        "unroll": 64,
    },
    {
        "name": "decode_prod",
        "source": ALIVE2_DIR / "tv_decode_units.c",
        "lang": "c",
        "opt": "-O2",
        "extra_src_flags": ["-DSSCM_TV_DECODE_PROD=1", "-fno-vectorize", "-fno-slp-vectorize"],
        "extra_tgt_flags": ["-DSSCM_TV_DECODE_PROD=1", "-fno-vectorize", "-fno-slp-vectorize"],
        "targets": SIMD_TARGETS,
        "unroll": 36,
    },
    {
        "name": "vmath",
        "source": ALIVE2_DIR / "tv_vmath_units.c",
        "lang": "c",
        "opt": "-O2",
        "extra_src_flags": ["-fno-vectorize", "-fno-slp-vectorize", "-mllvm", "-unroll-threshold=10000"],
        "extra_tgt_flags": ["-fno-vectorize", "-fno-slp-vectorize", "-mllvm", "-unroll-threshold=10000"],
        "targets": SIMD_TARGETS,
        "unroll": 16,
    },
    {
        "name": "spmm",
        "source": ALIVE2_DIR / "tv_spmm_units.c",
        "lang": "c",
        "opt": "-O3",
        "extra_src_flags": ["-fno-vectorize", "-fno-slp-vectorize"],
        "extra_tgt_flags": [],
        "targets": SIMD_TARGETS,
        "unroll": 16,
    },
    {
        "name": "gpu_lane",
        "source": ALIVE2_DIR / "tv_gpu_lane_units.cpp",
        "lang": "cxx",
        "opt": "-O2",
        "extra_src_flags": ["-fno-vectorize", "-fno-slp-vectorize"],
        "extra_tgt_flags": ["-fno-vectorize", "-fno-slp-vectorize"],
        "targets": GPU_TARGETS,
        "unroll": 64,
    },
]

CANARY_SPECS: dict[int, dict[str, Any]] = {
    2: {
        "macro": "SSCM_CANARY_BUG_2",
        "suite": "decode",
        "target": "avx2",
        "func": "tv_sef_high_scan_1w",
        "description": "decode.h:513 — dropped over_hq from clamp_m in AVX2 sscm_sef_high_scan",
    },
    3: {
        "macro": "SSCM_CANARY_BUG_3",
        "suite": "vmath",
        "target": "avx2",
        "func": "tv_vmath_clip_f64",
        "description": "vmath.h:1565 — _mm256_min_pd/_mm256_max_pd swallows NaN in AVX2 vmath_clip_f64",
    },
    4: {
        "macro": "SSCM_CANARY_BUG_4",
        "suite": "pilot",
        "target": "neon",
        "func": "tv_pilot_bitmap_ids",
        "description": "decode.h:1117 — m < max_m instead of m + 8 <= max_m OOB store in NEON sscm_bitmap_ids",
    },
}


def _find_tool(env_key: str, candidates: list[str], required: bool = False) -> str | None:
    override = os.environ.get(env_key, "").strip()
    if override:
        resolved = shutil.which(override) or (override if Path(override).exists() else None)
        if resolved:
            return resolved
        if required:
            raise RuntimeError(f"Required tool {env_key}={override!r} not found")
    for cand in candidates:
        resolved = shutil.which(cand)
        if resolved:
            return resolved
    if required:
        raise RuntimeError(f"Required tool not found (checked {env_key} and {candidates})")
    return None


def _tool_version(binary: str | None) -> str:
    if not binary:
        return "not-installed"
    for flag in ("--version", "-version"):
        try:
            proc = subprocess.run(
                [binary, flag],
                capture_output=True,
                text=True,
                timeout=10,
                check=False,
            )
            text = (proc.stdout or proc.stderr or "").strip()
            if text:
                first = text.splitlines()[0].strip()
                return f"{binary} ({first})"
        except Exception:
            continue
    return binary


def _peak_rss_mb() -> float:
    usage_self = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    usage_child = resource.getrusage(resource.RUSAGE_CHILDREN).ru_maxrss
    raw = max(usage_self, usage_child)
    # macOS reports ru_maxrss in bytes; Linux reports in KiB.
    if sys.platform == "darwin":
        return round(raw / (1024.0 * 1024.0), 2)
    return round(raw / 1024.0, 2)


def _materialize_freestanding_sysroot(work_dir: Path) -> Path:
    """Create a deterministic OS-independent C11/C++17 header sysroot for cross-target LLVM IR emission.

    Ensures `-target x86_64-unknown-linux-gnu` and `-target aarch64-unknown-linux-gnu` compile cleanly
    on any host (macOS Apple Silicon, Linux arm64, or Linux amd64) and lower math operations (`isnan`,
    `isinf`, `isfinite`, `sqrt`, `floor`, `ceil`, `rint`, `trunc`, `fabs`, `fmod`) directly to pure
    LLVM IEEE-754 instructions/intrinsics rather than glibc-specific external `@__isnan` / `errno` calls.
    """
    sysroot = work_dir / "sysroot"
    (sysroot / "sys").mkdir(parents=True, exist_ok=True)

    (sysroot / "errno.h").write_text(
        "#ifndef _SSCM_ALIVE2_ERRNO_H\n"
        "#define _SSCM_ALIVE2_ERRNO_H\n"
        "extern int errno;\n"
        "#endif\n",
        encoding="utf-8",
    )
    (sysroot / "sys" / "auxv.h").write_text(
        "#ifndef _SSCM_ALIVE2_SYS_AUXV_H\n"
        "#define _SSCM_ALIVE2_SYS_AUXV_H\n"
        "#define AT_HWCAP 16\n"
        "#define AT_HWCAP2 26\n"
        "#ifdef __cplusplus\n"
        'extern "C" {\n'
        "#endif\n"
        "unsigned long getauxval(unsigned long type);\n"
        "#ifdef __cplusplus\n"
        "}\n"
        "#endif\n"
        "#endif\n",
        encoding="utf-8",
    )
    (sysroot / "stdlib.h").write_text(
        "#ifndef _SSCM_ALIVE2_STDLIB_H\n"
        "#define _SSCM_ALIVE2_STDLIB_H\n"
        "#include <stddef.h>\n"
        "#ifdef __cplusplus\n"
        'extern "C" {\n'
        "#endif\n"
        "void *malloc(size_t size);\n"
        "void *calloc(size_t nmemb, size_t size);\n"
        "void *realloc(void *ptr, size_t size);\n"
        "void free(void *ptr);\n"
        "void abort(void);\n"
        "int posix_memalign(void **memptr, size_t alignment, size_t size);\n"
        "char *getenv(const char *name);\n"
        "int atoi(const char *nptr);\n"
        "long strtol(const char *nptr, char **endptr, int base);\n"
        "void qsort(void *base, size_t nmemb, size_t size, int (*compar)(const void *, const void *));\n"
        "#ifdef __cplusplus\n"
        "}\n"
        "#endif\n"
        "#endif\n",
        encoding="utf-8",
    )
    (sysroot / "string.h").write_text(
        "#ifndef _SSCM_ALIVE2_STRING_H\n"
        "#define _SSCM_ALIVE2_STRING_H\n"
        "#include <stddef.h>\n"
        "#ifdef __cplusplus\n"
        'extern "C" {\n'
        "#endif\n"
        "void *memcpy(void *dst, const void *src, size_t n);\n"
        "void *memmove(void *dst, const void *src, size_t n);\n"
        "void *memset(void *s, int c, size_t n);\n"
        "static inline int memcmp(const void *s1, const void *s2, size_t n) {\n"
        "    const unsigned char *p1 = (const unsigned char *)s1;\n"
        "    const unsigned char *p2 = (const unsigned char *)s2;\n"
        "    for (size_t i = 0; i < n; i++) {\n"
        "        if (p1[i] != p2[i]) return (int)p1[i] - (int)p2[i];\n"
        "    }\n"
        "    return 0;\n"
        "}\n"
        "size_t strlen(const char *s);\n"
        "#ifdef __cplusplus\n"
        "}\n"
        "#endif\n"
        "#endif\n",
        encoding="utf-8",
    )
    (sysroot / "math.h").write_text(
        "#ifndef _SSCM_ALIVE2_MATH_H\n"
        "#define _SSCM_ALIVE2_MATH_H\n"
        "#ifdef __cplusplus\n"
        'extern "C" {\n'
        "#endif\n"
        '#define NAN (__builtin_nanf(""))\n'
        "#define INFINITY (__builtin_inff())\n"
        "#define isnan(x) __builtin_isnan(x)\n"
        "#define isinf(x) __builtin_isinf(x)\n"
        "#define isfinite(x) __builtin_isfinite(x)\n"
        "double fabs(double x);\n"
        "float fabsf(float x);\n"
        "double sqrt(double x);\n"
        "float sqrtf(float x);\n"
        "double floor(double x);\n"
        "float floorf(float x);\n"
        "double ceil(double x);\n"
        "float ceilf(float x);\n"
        "double rint(double x);\n"
        "float rintf(float x);\n"
        "double trunc(double x);\n"
        "float truncf(float x);\n"
        "double fmod(double x, double y);\n"
        "float fmodf(float x, float y);\n"
        "#ifdef __cplusplus\n"
        "}\n"
        "#endif\n"
        "#endif\n",
        encoding="utf-8",
    )
    return sysroot


class IntrinsicModelLibrary:
    """Parses verify/alive2/intrinsic_models.ll and rewrites/inlines modeled intrinsics into target .ll modules."""

    def __init__(self, models_path: Path) -> None:
        raw = models_path.read_text(encoding="utf-8")
        self.declares: dict[str, str] = {}
        for m in re.finditer(r"^declare\s+[^\n]*?(@llvm\.[a-zA-Z0-9_.]+)\([^\n]*$", raw, re.M):
            self.declares[m.group(1)] = m.group(0).strip()

        # Extract only @model_llvm_* definitions (excluding @c_test_* validation wrappers),
        # marking them `define internal` so AlwaysInlinerPass + DCE leaves zero helper functions behind.
        self.model_defs: dict[str, str] = {}
        for m in re.finditer(
            r"^define\s+([^\n]*?)(@model_llvm_[a-zA-Z0-9_]+)\(([^\n]*?)\)[^{\n]*\{.*?\n\}",
            raw,
            re.M | re.S,
        ):
            ret_prefix = m.group(1).strip()
            fn_name = m.group(2)
            full_block = m.group(0)
            if not ret_prefix.startswith("internal "):
                internal_block = re.sub(r"^define\s+", "define internal ", full_block, count=1)
            else:
                internal_block = full_block
            self.model_defs[fn_name] = internal_block

        if not self.model_defs:
            raise RuntimeError(f"No @model_llvm_* definitions parsed from {models_path}")

    def intrinsic_to_model_name(self, intr_name: str) -> str | None:
        cand = "@model_" + intr_name[1:].replace(".", "_")
        if cand in self.model_defs:
            return cand
        return None


def _run_native_model_self_test(clang_bin: str, work_dir: Path) -> float:
    """Compile and execute validate_intrinsic_models.c + intrinsic_models.ll on the host CPU."""
    t0 = time.monotonic()
    models_obj = work_dir / "intrinsic_models_host.o"
    validator_bin = work_dir / "validate_intrinsic_models_host"
    subprocess.run(
        [clang_bin, "-Wno-override-module", "-Wall", "-Wextra", "-Werror", "-c", str(MODELS_LL), "-o", str(models_obj)],
        check=True,
    )
    subprocess.run(
        [
            clang_bin,
            "-std=c11",
            "-O2",
            "-ffp-contract=off",
            "-Wall",
            "-Wextra",
            "-Werror",
            str(VALIDATE_MODELS_C),
            str(models_obj),
            "-lm",
            "-o",
            str(validator_bin),
        ],
        check=True,
    )
    proc = subprocess.run([str(validator_bin)], capture_output=True, text=True, check=True)
    print(f"[models] {proc.stdout.strip()}")
    return time.monotonic() - t0


def _parse_llvm_c_bytes(lit: str) -> bytes:
    """Decode an LLVM IR `c"..."` byte-array literal into raw bytes."""
    out = bytearray()
    i = 0
    while i < len(lit):
        ch = lit[i]
        if ch == "\\":
            out.append(int(lit[i + 1 : i + 3], 16))
            i += 3
        else:
            out.append(ord(ch))
            i += 1
    return bytes(out)


_PURE_SSA_OPS: frozenset[str] = frozenset(
    {
        "fadd",
        "fsub",
        "fmul",
        "fdiv",
        "frem",
        "fneg",
        "fcmp",
        "add",
        "sub",
        "mul",
        "shl",
        "lshr",
        "ashr",
        "and",
        "or",
        "xor",
        "icmp",
        "select",
        "trunc",
        "zext",
        "sext",
        "fptrunc",
        "fpext",
        "fptoui",
        "fptosi",
        "uitofp",
        "sitofp",
        "bitcast",
        "extractelement",
        "insertelement",
        "shufflevector",
        "freeze",
    }
)


_PURE_LLVM_INTRINSIC_PREFIXES: tuple[str, ...] = (
    "@llvm.fabs.",
    "@llvm.sqrt.",
    "@llvm.floor.",
    "@llvm.ceil.",
    "@llvm.rint.",
    "@llvm.trunc.",
    "@llvm.fma.",
    "@llvm.fmuladd.",
    "@llvm.minnum.",
    "@llvm.maxnum.",
    "@llvm.minimum.",
    "@llvm.maximum.",
    "@llvm.copysign.",
    "@llvm.is.fpclass.",
    "@llvm.ctpop.",
    "@llvm.cttz.",
    "@llvm.ctlz.",
    "@llvm.fshl.",
    "@llvm.fshr.",
    "@llvm.bitreverse.",
    "@llvm.bswap.",
    "@llvm.smin.",
    "@llvm.smax.",
    "@llvm.umin.",
    "@llvm.umax.",
    "@llvm.abs.",
    "@llvm.uadd.sat.",
    "@llvm.usub.sat.",
    "@llvm.sadd.sat.",
    "@llvm.ssub.sat.",
    "@llvm.vector.reduce.",
)

_COMMUTATIVE_INT_OPS: frozenset[str] = frozenset({"add", "mul", "and", "or", "xor"})

# Exact single-use predicate negation table (`fcmp ~P` / `icmp ~P` feeding `select`):
# Canonicalizes `select (cmp ~P x, y), B, A` -> `select (cmp P x, y), A, B` (100% sound on NaN & poison).
_NEG_CMP_TO_CANON: dict[str, str] = {
    # fcmp unordered -> ordered canonical polarity
    "une": "oeq",
    "ule": "ogt",
    "ult": "oge",
    "uge": "olt",
    "ugt": "ole",
    "ueq": "one",
    "uno": "ord",
    # icmp inverted -> canonical polarity
    "ne": "eq",
    "uge_i": "ult",
    "ugt_i": "ule",
    "sge_i": "slt",
    "sgt_i": "sle",
}


def _canonicalize_pure_ssa_blocks(ir_text: str) -> str:
    """Topologically order pure side-effect-free SSA instructions within each basic block by deterministic
    left-to-right post-order from the block terminator (never reordering `phi`, `load`, `store`, `alloca`,
    non-intrinsic `call`, or terminators; verified afterward by `opt -passes=strip,verify`)."""
    def_re = re.compile(r"^\s*(%[a-zA-Z0-9_.][a-zA-Z0-9_.$]*)\s*=\s*(?:tail\s+)?([a-z]+)\b(.*)$")
    call_intr_re = re.compile(r"(@llvm\.[a-zA-Z0-9_.]+)\s*\(")
    comm_bin_re = re.compile(
        r"^(\s*%[a-zA-Z0-9_.][a-zA-Z0-9_.$]*\s*=\s*(?:add|mul|and|or|xor)(?:\s+(?:nsw|nuw|disjoint))*\s+"
        r"(?:i\d+|<\d+\s*x\s*i\d+>)\s+)(%[a-zA-Z0-9_.][a-zA-Z0-9_.$]*|-?\d+|true|false),\s*"
        r"(%[a-zA-Z0-9_.][a-zA-Z0-9_.$]*|-?\d+|true|false)\s*$"
    )
    tok_re = re.compile(r"%[a-zA-Z0-9_.][a-zA-Z0-9_.$]*")

    def _canon_fn(match: re.Match[str]) -> str:
        header, body, footer = match.group(1), match.group(2), match.group(3)
        raw_lines = body.splitlines()
        blocks: list[tuple[str | None, list[str]]] = []
        cur_label: str | None = None
        cur_insts: list[str] = []
        for ln in raw_lines:
            stripped = ln.strip()
            if not stripped or stripped.startswith(";"):
                continue
            ln_code = stripped.split(";", 1)[0].rstrip()
            if not ln.startswith(" ") and not ln.startswith("\t") and ln_code.endswith(":"):
                if cur_label is not None or cur_insts:
                    blocks.append((cur_label, cur_insts))
                cur_label = ln
                cur_insts = []
            else:
                cur_insts.append(ln)
        if cur_label is not None or cur_insts:
            blocks.append((cur_label, cur_insts))

        block_tokens: list[list[str]] = [
            [t for ln_b in insts_b for t in tok_re.findall(ln_b)]
            for _, insts_b in blocks
        ]

        new_body_lines: list[str] = []
        for b_idx, (lbl, insts) in enumerate(blocks):
            if lbl is not None:
                new_body_lines.append(lbl)
            if len(insts) <= 2:
                new_body_lines.extend(insts)
                continue

            phis: list[str] = []
            mid: list[str] = []
            term = insts[-1]
            pure_ok = True
            def_map: dict[str, tuple[str, str, list[str]]] = {}
            def_order: list[str] = []

            for ln in insts[:-1]:
                m = def_re.match(ln)
                if m and m.group(2) == "phi" and not mid:
                    phis.append(ln)
                    continue
                if not m:
                    pure_ok = False
                    break
                op = m.group(2)
                rest = m.group(3)
                norm_ln = ln
                if op == "call":
                    mc = call_intr_re.search(rest)
                    if not mc or not mc.group(1).startswith(_PURE_LLVM_INTRINSIC_PREFIXES):
                        pure_ok = False
                        break
                    # Normalize optional `tail call` -> `call` on pure value intrinsics
                    norm_ln = re.sub(r"=\s*tail\s+call\b", "= call", ln, count=1)
                elif op not in _PURE_SSA_OPS:
                    pure_ok = False
                    break
                lhs = m.group(1)
                ops = tok_re.findall(rest)
                def_map[lhs] = (norm_ln, op, ops)
                def_order.append(lhs)
                mid.append(norm_ln)

            if not pure_ok or not def_order:
                new_body_lines.extend(insts)
                continue

            # Canonicalize single-use `select (fcmp u* x, y), T, F` -> `select (fcmp o* x, y), F, T`
            # (e.g. ARM64 NEON `vbslq(vcgeq)` lowered to `select (fcmp ult), F, T` vs scalar `select (fcmp oge), T, F`).
            use_counts: dict[str, int] = {}
            for _, _, ch_ops in def_map.values():
                for c in ch_ops:
                    use_counts[c] = use_counts.get(c, 0) + 1
            for c in tok_re.findall(term):
                use_counts[c] = use_counts.get(c, 0) + 1
            ext_root_set: set[str] = set()
            for j_idx, j_toks in enumerate(block_tokens):
                if j_idx == b_idx:
                    continue
                for c in j_toks:
                    if c in def_map:
                        use_counts[c] = use_counts.get(c, 0) + 1
                        ext_root_set.add(c)

            sel_re = re.compile(
                r"^(\s*%[a-zA-Z0-9_.][a-zA-Z0-9_.$]*\s*=\s*select\s+i1\s+)(%[a-zA-Z0-9_.][a-zA-Z0-9_.$]*),\s*"
                r"([a-zA-Z0-9_<>*\s]+?\s+(?:%[a-zA-Z0-9_.][a-zA-Z0-9_.$]*|[-+0-9.eEinfNaNx]+|true|false|poison|undef)),\s*"
                r"([a-zA-Z0-9_<>*\s]+?\s+(?:%[a-zA-Z0-9_.][a-zA-Z0-9_.$]*|[-+0-9.eEinfNaNx]+|true|false|poison|undef))\s*$"
            )
            fcmp_neg_re = re.compile(
                r"^(\s*%[a-zA-Z0-9_.][a-zA-Z0-9_.$]*\s*=\s*fcmp\s+)(une|ule|ult|uge|ugt|ueq|uno)(\s+.*)$"
            )
            icmp_neg_re = re.compile(
                r"^(\s*%[a-zA-Z0-9_.][a-zA-Z0-9_.$]*\s*=\s*icmp\s+)(ne|uge|ugt|sge|sgt)(\s+.*)$"
            )
            icmp_le_imm_re = re.compile(
                r"^(\s*%[a-zA-Z0-9_.][a-zA-Z0-9_.$]*\s*=\s*icmp\s+)(sle|ule)\s+i(\d+)\s+"
                r"(%[a-zA-Z0-9_.][a-zA-Z0-9_.$]*),\s*(-?\d+)\s*$"
            )
            for sym in list(def_order):
                ln_t, op_t, _ = def_map[sym]
                if op_t != "select":
                    continue
                sm = sel_re.match(ln_t)
                if not sm:
                    continue
                cond_sym = sm.group(2)
                if use_counts.get(cond_sym, 0) != 1 or cond_sym not in def_map:
                    continue
                c_ln, c_op, c_ch = def_map[cond_sym]
                new_c_ln: str | None = None
                if c_op == "fcmp":
                    fm = fcmp_neg_re.match(c_ln)
                    if fm:
                        new_c_ln = f"{fm.group(1)}{_NEG_CMP_TO_CANON[fm.group(2)]}{fm.group(3)}"
                elif c_op == "icmp":
                    im = icmp_neg_re.match(c_ln)
                    if im:
                        key = "ne" if im.group(2) == "ne" else f"{im.group(2)}_i"
                        new_c_ln = f"{im.group(1)}{_NEG_CMP_TO_CANON[key]}{im.group(3)}"
                        lm = icmp_le_imm_re.match(new_c_ln)
                        if lm:
                            pred, bw, lhs_op, imm_v = lm.group(2), int(lm.group(3)), lm.group(4), int(lm.group(5))
                            if pred == "sle" and -(1 << (bw - 1)) <= imm_v < (1 << (bw - 1)) - 1:
                                new_c_ln = f"{lm.group(1)}slt i{bw} {lhs_op}, {imm_v + 1}"
                            elif pred == "ule" and 0 <= imm_v < (1 << bw) - 1:
                                new_c_ln = f"{lm.group(1)}ult i{bw} {lhs_op}, {imm_v + 1}"
                if new_c_ln is not None:
                    def_map[cond_sym] = (new_c_ln, c_op, c_ch)
                    new_s_ln = f"{sm.group(1)}{cond_sym}, {sm.group(4)}, {sm.group(3)}"
                    def_map[sym] = (new_s_ln, op_t, tok_re.findall(new_s_ln.split("=", 1)[1]))

            # Compute structural signature for deterministic commutative integer/boolean operand ordering
            sig_cache: dict[str, str] = {}

            def _sig(tok: str) -> str:
                if tok in sig_cache:
                    return sig_cache[tok]
                if tok not in def_map:
                    return tok
                sig_cache[tok] = tok  # cycle guard (impossible in valid non-phi SSA)
                ln_t, op_t, ch_ops = def_map[tok]
                rhs = ln_t.split("=", 1)[1].strip()
                for c in ch_ops:
                    rhs = re.sub(rf"{re.escape(c)}(?![a-zA-Z0-9_.$])", f"({_sig(c)})", rhs)
                if op_t in _COMMUTATIVE_INT_OPS:
                    cm = comm_bin_re.match(ln_t)
                    if cm:
                        s_a, s_b = sorted((_sig(cm.group(2)), _sig(cm.group(3))))
                        rhs = f"{cm.group(1).split('=', 1)[1].strip()}({s_a},{s_b})"
                sig_cache[tok] = rhs
                return rhs

            def _is_imm(tok: str) -> int:
                return 0 if tok.startswith("%") else 1

            for sym in def_order:
                ln_t, op_t, ch_ops = def_map[sym]
                if op_t in _COMMUTATIVE_INT_OPS:
                    cm = comm_bin_re.match(ln_t)
                    if cm:
                        a_op, b_op = cm.group(2), cm.group(3)
                        if (_is_imm(a_op), _sig(a_op)) > (_is_imm(b_op), _sig(b_op)):
                            swapped_ln = f"{cm.group(1)}{b_op}, {a_op}"
                            def_map[sym] = (swapped_ln, op_t, tok_re.findall(swapped_ln.split("=", 1)[1]))

            visited: set[str] = set()
            ordered_mid: list[str] = []

            def _dfs(sym: str) -> None:
                if sym in visited or sym not in def_map:
                    return
                visited.add(sym)
                ln_text, _, child_ops = def_map[sym]
                for ch in child_ops:
                    if ch != sym:
                        _dfs(ch)
                ordered_mid.append(ln_text)

            for root_op in tok_re.findall(term):
                _dfs(root_op)
            for root_op in sorted(ext_root_set, key=_sig):
                _dfs(root_op)
            for sym in def_order:
                _dfs(sym)

            new_body_lines.extend(phis)
            new_body_lines.extend(ordered_mid)
            new_body_lines.append(term)

        return header + "\n".join(new_body_lines) + "\n" + footer

    return re.sub(
        r"^(define\s+[^\n]+\{\n)(.*?\n)(\})$",
        _canon_fn,
        ir_text,
        flags=re.M | re.S,
    )


def _audit_and_rewrite_byte_luts(ir_text: str) -> tuple[str, list[str]]:
    """Exhaustively audit `@sscm_byte_bit_lut` & `@sscm_byte_pop_lut` in `ir_text` across all 256 bytes,
    then rewrite their GEP+load pairs to `@model_llvm_sscm_byte_bit_lut` / `@model_llvm_sscm_byte_pop_lut`.

    Prevents Alive2 from emitting 2,048 nested SMT array `(store ...)` terms per query while preserving
    100% bit-exactness on `0..255` and immediate OOB UB on `>= 256`.
    """
    used_models: list[str] = []
    has_bit = "@sscm_byte_bit_lut" in ir_text
    has_pop = "@sscm_byte_pop_lut" in ir_text
    if not has_bit and not has_pop:
        return ir_text, used_models

    if has_pop:
        m_pop = re.search(
            r'^@sscm_byte_pop_lut\s*=\s*internal\s+unnamed_addr\s+constant\s+\[256\s*x\s*i8\]\s*c"([^"]*)"[^\n]*\n?',
            ir_text,
            re.M,
        )
        if not m_pop:
            raise RuntimeError("HARD FAILURE: Could not parse @sscm_byte_pop_lut constant definition in IR")
        pop_bytes = _parse_llvm_c_bytes(m_pop.group(1))
        exp_pop = bytes(bin(b).count("1") for b in range(256))
        if pop_bytes != exp_pop:
            raise RuntimeError("HARD FAILURE: @sscm_byte_pop_lut literal does not match exact 256-byte popcount spec!")
        ir_text = ir_text[: m_pop.start()] + ir_text[m_pop.end() :]

    if has_bit:
        m_bit = re.search(
            r"^@sscm_byte_bit_lut\s*=\s*internal\s+unnamed_addr\s+constant\s+\[256\s*x\s*\[8\s*x\s*i8\]\]\s*\[(.*?)\],\s*align\s+\d+\n?",
            ir_text,
            re.M,
        )
        if not m_bit:
            raise RuntimeError("HARD FAILURE: Could not parse @sscm_byte_bit_lut constant definition in IR")
        items = re.findall(r'\[8\s*x\s*i8\]\s*(zeroinitializer|c"[^"]*")', m_bit.group(1))
        if len(items) != 256:
            raise RuntimeError(f"HARD FAILURE: Expected 256 [8 x i8] rows in @sscm_byte_bit_lut, got {len(items)}")
        for b, item in enumerate(items):
            row = bytes(8) if item == "zeroinitializer" else _parse_llvm_c_bytes(item[2:-1])
            exp_row = bytearray(8)
            k = 0
            for bit in range(8):
                if (b >> bit) & 1:
                    exp_row[k] = bit
                    k += 1
            if row != bytes(exp_row):
                raise RuntimeError(f"HARD FAILURE: @sscm_byte_bit_lut[{b}]={list(row)} != {list(exp_row)}")
        ir_text = ir_text[: m_bit.start()] + ir_text[m_bit.end() :]

    # Rewrite function bodies one by one so function-local `%gep` SSA names never collide across functions.
    gep_bit_re = re.compile(
        r"^\s*(%[a-zA-Z0-9_.]+)\s*=\s*getelementptr(?:\s+(?:inbounds|nuw|nusw))*\s+\[256\s*x\s*\[8\s*x\s*i8\]\],\s*ptr\s+@sscm_byte_bit_lut,\s*i64\s+0,\s*i64\s+(%[a-zA-Z0-9_.]+|-?\d+)(?:,\s*i64\s+0)?\s*$"
    )
    gep_pop_re = re.compile(
        r"^\s*(%[a-zA-Z0-9_.]+)\s*=\s*getelementptr(?:\s+(?:inbounds|nuw|nusw))*\s+\[256\s*x\s*i8\],\s*ptr\s+@sscm_byte_pop_lut,\s*i64\s+0,\s*i64\s+(%[a-zA-Z0-9_.]+|-?\d+)\s*$"
    )
    load_bit_re = re.compile(r"^(\s*%[a-zA-Z0-9_.]+\s*)=\s*load\s+<8\s*x\s*i8>,\s*ptr\s+(%[a-zA-Z0-9_.]+)\b.*$")
    load_pop_re = re.compile(r"^(\s*%[a-zA-Z0-9_.]+\s*)=\s*load\s+i8,\s*ptr\s+(%[a-zA-Z0-9_.]+)\b.*$")

    out_lines: list[str] = []
    gep_map: dict[str, tuple[str, str]] = {}
    for line in ir_text.splitlines():
        if line.startswith("define "):
            gep_map.clear()
            out_lines.append(line)
            continue
        mb = gep_bit_re.match(line)
        if mb:
            gep_map[mb.group(1)] = ("bit", mb.group(2))
            continue
        mp = gep_pop_re.match(line)
        if mp:
            gep_map[mp.group(1)] = ("pop", mp.group(2))
            continue
        lb = load_bit_re.match(line)
        if lb and lb.group(2) in gep_map and gep_map[lb.group(2)][0] == "bit":
            idx_op = gep_map[lb.group(2)][1]
            out_lines.append(f"{lb.group(1)}= call <8 x i8> @model_llvm_sscm_byte_bit_lut(i64 {idx_op})")
            if "@model_llvm_sscm_byte_bit_lut" not in used_models:
                used_models.append("@model_llvm_sscm_byte_bit_lut")
            continue
        lp = load_pop_re.match(line)
        if lp and lp.group(2) in gep_map and gep_map[lp.group(2)][0] == "pop":
            idx_op = gep_map[lp.group(2)][1]
            out_lines.append(f"{lp.group(1)}= call i8 @model_llvm_sscm_byte_pop_lut(i64 {idx_op})")
            if "@model_llvm_sscm_byte_pop_lut" not in used_models:
                used_models.append("@model_llvm_sscm_byte_pop_lut")
            continue
        out_lines.append(line)

    rewritten = "\n".join(out_lines) + "\n"
    if "@sscm_byte_bit_lut" in rewritten or "@sscm_byte_pop_lut" in rewritten:
        raise RuntimeError("HARD FAILURE: Unhandled @sscm_byte_bit_lut / @sscm_byte_pop_lut reference remained in IR!")
    return rewritten, used_models


def _compile_and_link_ir(
    *,
    compiler: str,
    lang: str,
    opt_flag: str,
    sysroot: Path,
    source: Path,
    target_triple: str,
    flags: list[str],
    canary_macro: str | None,
    raw_out: Path,
    final_out: Path,
    models: IntrinsicModelLibrary,
    opt_bin: str | None,
) -> tuple[list[str], list[str]]:
    """Compile C/C++ wrapper unit to .ll, rewrite vendor intrinsics to @model_llvm_*, inline, and audit."""
    std_flags = (
        ["-std=c11"]
        if lang == "c"
        else ["-std=c++17", "-fno-exceptions", "-fno-rtti"]
    )
    cmd = [
        compiler,
        f"--sysroot={sysroot}",
        "-isystem",
        str(sysroot),
        f"-I{REPO_ROOT}",
        *std_flags,
        "-Wall",
        "-Wextra",
        "-Werror",
        "-Wno-unused-function",
        "-Wno-unused-variable",
        *(["-Wno-missing-field-initializers"] if lang != "c" else []),
        "-S",
        "-emit-llvm",
        opt_flag,
        "-fno-strict-aliasing",
        "-ffp-contract=off",
        "-fno-math-errno",
        "-fno-builtin-memcmp",
        "-fno-builtin-bcmp",
        "-fno-discard-value-names",
        "-mllvm",
        "-inline-threshold=100000",
        *flags,
    ]
    if canary_macro:
        cmd.append(f"-D{canary_macro}=1")
    cmd.extend([str(source), "-o", str(raw_out)])
    subprocess.run(cmd, check=True)

    ir_text = raw_out.read_text(encoding="utf-8")

    # Force `alwaysinline` on any `define internal` TU-local helper functions (never on exported @tv_* units)
    # so AlwaysInlinerPass + GlobalDCE deterministically flattens every unit to pure intraprocedural SSA.
    has_internal_helpers = bool(re.search(r"^define\s+internal\b", ir_text, re.M))
    if has_internal_helpers:

        def _force_internal_alwaysinline(match: re.Match[str]) -> str:
            header = match.group(0)
            header = re.sub(r"\s*#\d+\b", "", header)
            header = re.sub(r"\bnoinline\b", "", header)
            if "alwaysinline" not in header:
                header = header[:-1].rstrip() + " alwaysinline nounwind {"
            return header

        ir_text = re.sub(r"^define\s+internal\b[^\n]*\{", _force_internal_alwaysinline, ir_text, flags=re.M)

    # Audit and rewrite @sscm_byte_bit_lut / @sscm_byte_pop_lut constant loads to verified SSA bitvector models.
    ir_text, lut_models = _audit_and_rewrite_byte_luts(ir_text)

    # Find all @llvm.* symbols referenced in the module.
    referenced_intrinsics = sorted(set(re.findall(r"@llvm\.[a-zA-Z0-9_.]+", ir_text)))
    rewritten_models: list[str] = []
    needed_model_names: list[str] = []

    def _collect_needed(model_name: str) -> None:
        if model_name in needed_model_names:
            return
        needed_model_names.append(model_name)
        body = models.model_defs[model_name]
        for sub in re.findall(r"@model_llvm_[a-zA-Z0-9_]+", body):
            if sub != model_name and sub in models.model_defs:
                _collect_needed(sub)

    for lm in lut_models:
        rewritten_models.append(f"{lm.replace('@model_llvm_', '@')} -> {lm}")
        _collect_needed(lm)

    for intr in referenced_intrinsics:
        model_name = models.intrinsic_to_model_name(intr)
        is_vendor = intr.startswith(("@llvm.x86.", "@llvm.aarch64.", "@llvm.masked."))
        if model_name is not None:
            # Remove original `declare ... @llvm.foo(...)` line (which may carry intrinsic-only `immarg` attrs).
            ir_text = re.sub(
                rf"^declare\s+[^\n]*?{re.escape(intr)}\([^\n]*\n?",
                "",
                ir_text,
                flags=re.M,
            )
            # Rewrite every call site `@llvm.foo(` -> `@model_llvm_foo(`.
            ir_text = re.sub(rf"{re.escape(intr)}(?=\s*\()", model_name, ir_text)
            rewritten_models.append(f"{intr} -> {model_name}")
            _collect_needed(model_name)
        elif is_vendor:
            raise RuntimeError(
                f"HARD FAILURE: Unmodeled vendor intrinsic {intr!r} in {raw_out.name} "
                f"(source={source.name}). Add a validated bit-exact model to intrinsic_models.ll."
            )

    merged_path = raw_out.with_suffix(".merged.ll")
    merged_ir = ir_text
    if needed_model_names:
        existing_decls = set(re.findall(r"^declare\s+[^\n]*?(@llvm\.[a-zA-Z0-9_.]+)\(", ir_text, re.M))
        extra_decls: list[str] = []
        model_blocks: list[str] = []
        for mname in needed_model_names:
            block = models.model_defs[mname]
            model_blocks.append(block)
            for req_intr in re.findall(r"@llvm\.[a-zA-Z0-9_.]+", block):
                if req_intr not in existing_decls and req_intr in models.declares:
                    extra_decls.append(models.declares[req_intr])
                    existing_decls.add(req_intr)

        merged_ir += "\n\n; --- Linked intrinsic_models.ll definitions ---\n"
        if extra_decls:
            merged_ir += "\n".join(extra_decls) + "\n\n"
        merged_ir += "\n\n".join(model_blocks) + "\n"

    merged_ir = re.sub(r",\s*!(?:noalias|alias\.scope|tbaa|prof|llvm\.loop)\s+!\d+", "", merged_ir)
    merged_path.write_text(merged_ir, encoding="utf-8")

    # Inline all `alwaysinline` @model_llvm_* / internal helpers and promote staging stack allocas via `sroa`.
    # When floating-point vector arithmetic (`<W x double>` / `<W x float>`) is present (or scalar C counterparts),
    # run LLVM's official `scalarizer` to expand post-intrinsic lane-wise FP ALU ops into scalar SSA rather than
    # forcing Alive2's `concat(fp.to_ieee_bv(...)) -> to_fp(extract(...))` BitVec round-trip; leave pure integer
    # SIMD and C++ single-lane GPU wrappers untouched.
    has_fp_vectors = bool(
        re.search(r"<\d+\s*x\s*(?:double|float)>", merged_ir)
    )
    has_fp_scalars = (lang == "c") and bool(
        re.search(r"\b(?:double|float)\b", merged_ir)
    )
    int_passes = "always-inline,function(sroa,sccp,instcombine<no-verify-fixpoint>,simplifycfg,loop-unroll,sccp,simplifycfg,correlated-propagation,sroa,instcombine<no-verify-fixpoint>,simplifycfg<bonus-inst-threshold=64>,correlated-propagation,instcombine<no-verify-fixpoint>,simplifycfg,instcombine<no-verify-fixpoint>,dse,dce,instnamer),function-attrs,globaldce"
    if opt_bin:
        int_out = raw_out.with_suffix(".int.ll")
        subprocess.run(
            [opt_bin, "-S", f"-passes={int_passes}", str(merged_path), "-o", str(int_out)],
            check=True,
        )
        if has_fp_vectors or has_fp_scalars:
            use_pass_param = False
            if has_fp_vectors:
                probe = subprocess.run(
                    [opt_bin, "--print-passes"],
                    capture_output=True,
                    text=True,
                    check=False,
                )
                use_pass_param = "scalarizer<load-store" in (probe.stdout or "")
            scal_tok = "scalarizer<load-store>" if use_pass_param else "scalarizer"
            fp_passes = (
                f"function(sroa,{scal_tok},sroa,instcombine<no-verify-fixpoint>,simplifycfg<bonus-inst-threshold=64>,instcombine<no-verify-fixpoint>,early-cse,dse,dce,instnamer),function-attrs"
                if has_fp_vectors
                else "function(sroa,instcombine<no-verify-fixpoint>,simplifycfg<bonus-inst-threshold=64>,instcombine<no-verify-fixpoint>,early-cse,dse,dce,instnamer),function-attrs"
            )
            fp_out = raw_out.with_suffix(".fp.ll")
            opt_cmd = [opt_bin, "-S"]
            if has_fp_vectors and not use_pass_param:
                opt_cmd.append("-scalarize-load-store")
            opt_cmd.extend([f"-passes={fp_passes}", str(int_out), "-o", str(fp_out)])
            subprocess.run(opt_cmd, check=True)

            # Splice FP-canonicalized definitions ONLY for functions that actually use `double`/`float`,
            # keeping pure integer SIMD functions (e.g. tv_pilot_bitmap_ids_fast64, tv_vmath_or_u32) intact!
            fn_block_re = re.compile(r"^(define\s+[^\n]*?@([a-zA-Z0-9_]+)\([^{]*\{\n.*?\n\})", re.M | re.S)
            int_ir_text = int_out.read_text(encoding="utf-8")
            fp_ir_text = fp_out.read_text(encoding="utf-8")
            fp_defs = {m.group(2): m.group(1) for m in fn_block_re.finditer(fp_ir_text)}

            def _pick_fn_def(match: re.Match[str]) -> str:
                full_def, fn_name = match.group(1), match.group(2)
                if re.search(r"\b(?:double|float)\b", full_def) and fn_name in fp_defs:
                    return fp_defs[fn_name]
                return full_def

            spliced_ir = fn_block_re.sub(_pick_fn_def, int_ir_text)
            # Ensure any declarations introduced by instcombine (e.g. @llvm.fabs.*) in fp_ir are declared
            existing_d = set(re.findall(r"^declare\s+[^\n]*?(@[a-zA-Z0-9_.]+)\s*\(", spliced_ir, re.M))
            extra_d = [
                m.group(0)
                for m in re.finditer(r"^declare\s+[^\n]*?(@[a-zA-Z0-9_.]+)\s*\([^\n]*", fp_ir_text, re.M)
                if m.group(1) not in existing_d
            ]
            if extra_d:
                spliced_ir += "\n" + "\n".join(extra_d) + "\n"
            final_out.write_text(spliced_ir, encoding="utf-8")
        else:
            final_out.write_text(int_out.read_text(encoding="utf-8"), encoding="utf-8")
    else:
        subprocess.run(
            [
                compiler,
                "-target",
                target_triple,
                "-Wno-override-module",
                "-x",
                "ir",
                "-O0",
                "-S",
                "-emit-llvm",
                str(merged_path),
                "-o",
                str(final_out),
            ],
            check=True,
        )

    final_ir = final_out.read_text(encoding="utf-8")

    # Strip `noalias` parameter/callsite attributes and scoped noalias intrinsics/metadata that Alive2
    # `llvm2alive` rejects (`ERROR: Unsupported attribute: noalias`). Every wrapper stages inputs/outputs
    # through disjoint stack buffers so removing post-optimization `noalias` tags preserves full semantics.
    final_ir = re.sub(r"^\s*(?:tail\s+)?call\s+void\s+@llvm\.experimental\.noalias\.scope\.decl\([^\n]*\n?", "", final_ir, flags=re.M)
    final_ir = re.sub(r"^declare\s+void\s+@llvm\.experimental\.noalias\.scope\.decl\([^\n]*\n?", "", final_ir, flags=re.M)
    final_ir = re.sub(r",\s*!(?:noalias|alias\.scope|tbaa|prof|llvm\.loop)\s+!\d+", "", final_ir)
    final_ir = re.sub(r"\bnoalias\s+", "", final_ir)
    if opt_bin:
        final_ir = _canonicalize_pure_ssa_blocks(final_ir)
    final_out.write_text(final_ir, encoding="utf-8")
    if opt_bin:
        subprocess.run([opt_bin, "-S", "-passes=strip,verify", str(final_out), "-o", str(final_out)], check=True)

    # Audit 1: Zero surviving @llvm.x86.*, @llvm.aarch64.*, or un-inlined @model_llvm_* references.
    leftover_vendor = sorted(set(re.findall(r"@llvm\.(?:x86|aarch64)\.[a-zA-Z0-9_.]+", final_ir)))
    if leftover_vendor:
        raise RuntimeError(f"HARD FAILURE: Unmodeled vendor intrinsics remain in {final_out}: {leftover_vendor}")

    leftover_models = sorted(set(re.findall(r"@model_llvm_[a-zA-Z0-9_]+", final_ir)))
    if leftover_models:
        raise RuntimeError(f"HARD FAILURE: Un-inlined @model_llvm_* symbols remain in {final_out}: {leftover_models}")

    # Audit 2: Every remaining `declare @...` must be in ALLOWED_GENERIC_LLVM_PREFIXES (zero opaque libcalls!).
    all_decls = re.findall(r"^declare\s+[^\n]*?(@[a-zA-Z0-9_.$]+)\s*\(", final_ir, re.M)
    for sym in all_decls:
        if not sym.startswith(ALLOWED_GENERIC_LLVM_PREFIXES):
            raise RuntimeError(
                f"HARD FAILURE: Unmodeled/opaque external declaration {sym!r} in {final_out.name}. "
                "Alive2 requires all external calls to be pure supported LLVM intrinsics."
            )

    # Audit 3: Extract exported `define ... @tv_*` functions and verify zero internal calls remain.
    defined_fns = re.findall(r"^define\s+(?!internal\b)[^\n]*?@([a-zA-Z0-9_]+)\s*\(", final_ir, re.M)
    if not defined_fns:
        raise RuntimeError(f"HARD FAILURE: Zero exported unit functions defined in {final_out.name}")

    for call_sym in re.findall(r"\bcall\b[^\n]*?(@[a-zA-Z0-9_.$]+)\s*\(", final_ir):
        if not call_sym.startswith(ALLOWED_GENERIC_LLVM_PREFIXES):
            raise RuntimeError(
                f"HARD FAILURE: Un-inlined or uninterpreted call to {call_sym!r} inside {final_out.name}"
            )

    # Audit 4: Zero volatile/atomic/concurrency instructions unsupported by Alive2's llvm2alive translator.
    unsupported_mem = sorted(set(re.findall(r"\b(?:volatile|atomicrmw|cmpxchg|fence)\b", final_ir)))
    if unsupported_mem:
        raise RuntimeError(
            f"HARD FAILURE: Alive2-unsupported memory/atomic keyword(s) {unsupported_mem} in {final_out.name}"
        )

    return defined_fns, rewritten_models


def _parse_alive_summary(output: str) -> dict[str, int]:
    def _grab(pattern: str) -> int:
        matches = re.findall(pattern, output)
        if not matches:
            return -1
        return sum(int(x) for x in matches)

    return {
        "correct": _grab(r"(\d+)\s+correct transformations?"),
        "incorrect": _grab(r"(\d+)\s+incorrect transformations?"),
        "failed_to_prove": _grab(r"(\d+)\s+failed-to-prove transformations?"),
        "errors": _grab(r"(\d+)\s+Alive2 errors?"),
    }


def _func_unroll(fn_name: str, default_unroll: int) -> int:
    """Return tight, loop-complete unroll bound for `fn_name` so nested loops do not blow up 64x64."""
    if "oddeven_sort" in fn_name:
        return 12
    if fn_name.startswith("tv_gpu_"):
        return 10
    if "pdep64" in fn_name or "_e64" in fn_name or "sef64_get" in fn_name:
        return 64
    if "_e33" in fn_name:
        return 35
    if "_k32" in fn_name:
        return 34
    if "select32" in fn_name:
        return 33
    if "sef_high_scan_fallback" in fn_name:
        return 3
    if "emit_iota" in fn_name:
        return 5
    if "bitmap_ids_tail128" in fn_name:
        return 6
    if "ef_unpack_low" in fn_name or "popcount64" in fn_name:
        return 4
    if "_e7" in fn_name:
        return 9
    if "_e15" in fn_name:
        return 16
    if "_e16" in fn_name:
        return 17
    if "_e17" in fn_name or "_ovf1" in fn_name or ("vchunk_gt1" in fn_name and "_e19" not in fn_name):
        return 18
    if "_e19" in fn_name or any(tok in fn_name for tok in ("_k15", "_k16", "ge64_mask", "or_u32")):
        return 20
    if "sef_high_scan_1w_tail13" in fn_name:
        return 14
    if "bitmap_ids" in fn_name or "sef_high_scan" in fn_name:
        return 9
    if any(tok in fn_name for tok in ("log1p", "expm1", "asinh", "pow", "vmath_", "spmm_", "rspmm_")):
        return 10
    return min(default_unroll, 20)


def _run_alive_tv_single(
    *,
    alive_tv: str,
    src_ll: Path,
    tgt_ll: Path,
    fn_name: str,
    unroll: int,
    smt_to_ms: int,
    max_mem_mb: int,
    expect_refutation: bool,
) -> dict[str, Any]:
    cmd = [
        alive_tv,
        f"--smt-max-mem={max_mem_mb}",
        f"--smt-to={smt_to_ms}",
        f"--src-unroll={unroll}",
        f"--tgt-unroll={unroll}",
        f"--func={fn_name}",
        str(src_ll),
        str(tgt_ll),
    ]
    t0 = time.monotonic()
    proc = subprocess.run(cmd, capture_output=True, text=True, check=False)
    elapsed = round(time.monotonic() - t0, 3)
    combined = (proc.stdout or "") + ("\n" + proc.stderr if proc.stderr else "")
    summary = _parse_alive_summary(combined)

    if any(v < 0 for v in summary.values()):
        raise RuntimeError(
            f"HARD FAILURE: alive-tv did not emit a complete summary for {tgt_ll.name}::{fn_name} "
            f"(rc={proc.returncode}):\n{combined}"
        )

    if summary["errors"] > 0 or summary["failed_to_prove"] > 0:
        raise RuntimeError(
            f"HARD FAILURE: alive-tv reported errors={summary['errors']}, "
            f"failed_to_prove={summary['failed_to_prove']} on {tgt_ll.name}::{fn_name}:\n{combined}"
        )

    if "Unsupported" in combined or "Timeout" in combined or (not expect_refutation and "ERROR:" in combined):
        raise RuntimeError(
            f"HARD FAILURE: alive-tv reported unsupported/timeout/error diagnostic on {tgt_ll.name}::{fn_name}:\n{combined}"
        )

    if expect_refutation:
        if summary["incorrect"] < 1 or "Transformation doesn't verify!" not in combined:
            raise RuntimeError(
                f"HARD FAILURE: Canary bug was NOT refuted by alive-tv on {tgt_ll.name}::{fn_name}!\n"
                f"Summary={summary}\nOutput:\n{combined}"
            )
    else:
        if proc.returncode != 0 or summary["incorrect"] != 0 or summary["correct"] != 1:
            raise RuntimeError(
                f"HARD FAILURE: alive-tv refinement failed on {tgt_ll.name}::{fn_name} "
                f"(rc={proc.returncode}, summary={summary}):\n{combined}"
            )

    return {
        "func": fn_name,
        "unroll": unroll,
        "elapsed_s": elapsed,
        "returncode": proc.returncode,
        "summary": summary,
    }


def _strengthen_src_return_noundef(src_ll: Path, tgt_ll: Path) -> None:
    """If `src` deduced return-position `noundef` on `@fn` while `tgt` did not, drop return `noundef`
    from `src` ONLY (never from `tgt`). Removing return `noundef` from `src` strictly reduces `src` UB
    (making refinement `src => tgt` strictly stronger) while keeping identical function headers aligned."""
    hdr_re = re.compile(r"^(define\s+(?:dso_local\s+)?)(noundef\s+)?([^@\n]+@([a-zA-Z0-9_]+)\s*\()", re.M)
    tgt_text = tgt_ll.read_text(encoding="utf-8")
    tgt_has_ret_noundef = {m.group(4): bool(m.group(2)) for m in hdr_re.finditer(tgt_text)}
    src_text = src_ll.read_text(encoding="utf-8")
    changed = False

    def _fix_hdr(m: re.Match[str]) -> str:
        nonlocal changed
        fn_name = m.group(4)
        if m.group(2) and not tgt_has_ret_noundef.get(fn_name, True):
            changed = True
            return f"{m.group(1)}{m.group(3)}"
        return m.group(0)

    new_src = hdr_re.sub(_fix_hdr, src_text)
    if changed:
        src_ll.write_text(new_src, encoding="utf-8")


def _run_alive_tv(
    *,
    alive_tv: str,
    src_ll: Path,
    tgt_ll: Path,
    unroll: int,
    smt_to_ms: int,
    expected_fns: list[str],
    func_filter: str | None = None,
    expect_refutation: bool = False,
    max_mem_mb: int = 2560,
    jobs: int = 2,
) -> dict[str, Any]:
    _strengthen_src_return_noundef(src_ll, tgt_ll)
    fns = [func_filter] if func_filter else list(expected_fns)
    t0 = time.monotonic()

    def _worker(fn: str) -> tuple[str, dict[str, Any] | None, str | None]:
        try:
            res = _run_alive_tv_single(
                alive_tv=alive_tv,
                src_ll=src_ll,
                tgt_ll=tgt_ll,
                fn_name=fn,
                unroll=_func_unroll(fn, unroll),
                smt_to_ms=smt_to_ms,
                max_mem_mb=max_mem_mb,
                expect_refutation=expect_refutation,
            )
            return (fn, res, None)
        except Exception as exc:
            return (fn, None, str(exc))

    eff_jobs = min(jobs, 2) if tgt_ll.name.startswith("gpu_lane.") else jobs
    if len(fns) == 1 or eff_jobs <= 1:
        raw_results = [_worker(fn) for fn in fns]
    else:
        with ThreadPoolExecutor(max_workers=min(eff_jobs, len(fns))) as pool:
            raw_results = list(pool.map(_worker, fns))

    failures = [(fn, err) for fn, _, err in raw_results if err is not None]
    if failures:
        joined = "\n\n========================================\n\n".join(
            f"[{idx + 1}/{len(failures)}] {fn}:\n{err}" for idx, (fn, err) in enumerate(failures)
        )
        raise RuntimeError(
            f"HARD FAILURE: {len(failures)}/{len(fns)} unit(s) failed in {tgt_ll.name}:\n{joined}"
        )

    fn_results = [res for _, res, _ in raw_results if res is not None]

    elapsed = round(time.monotonic() - t0, 3)
    agg_summary = {
        "correct": sum(r["summary"]["correct"] for r in fn_results),
        "incorrect": sum(r["summary"]["incorrect"] for r in fn_results),
        "failed_to_prove": sum(r["summary"]["failed_to_prove"] for r in fn_results),
        "errors": sum(r["summary"]["errors"] for r in fn_results),
    }
    return {
        "elapsed_s": elapsed,
        "returncode": 0,
        "summary": agg_summary,
        "per_function": fn_results,
    }


def main() -> int:
    parser = argparse.ArgumentParser(description="SSCM Phase-5 Alive2 SIMD & GPU-Lane Refinement Runner")
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument("--pilot", action="store_true", help="Run mandatory 3-unit Phase-5 pilot gate")
    mode.add_argument("--all", action="store_true", help="Run full 5-suite SIMD & GPU-lane refinement validation")
    mode.add_argument(
        "--suite",
        type=str,
        choices=[s["name"] for s in SUITES],
        help="Run a single named Alive2 suite across its targets",
    )
    mode.add_argument(
        "--canary",
        type=int,
        choices=sorted(CANARY_SPECS.keys()),
        help="Inject SSCM_CANARY_BUG_{2,3,4} and assert alive-tv refutes refinement with a counterexample",
    )
    parser.add_argument(
        "--target",
        type=str,
        default=None,
        help="Optional target filter (e.g., avx2, avx512, neon, gpu_x86_64, gpu_aarch64)",
    )
    parser.add_argument(
        "--jobs",
        type=int,
        default=2,
        help="Number of concurrent alive-tv worker processes per module (default: 2)",
    )
    parser.add_argument(
        "--emit-only",
        action="store_true",
        help="Cross-compile, link/inline intrinsic_models.ll, and audit 100%% IR emission without invoking alive-tv",
    )
    parser.add_argument(
        "--suite-emit-all",
        action="store_true",
        help="With --emit-only, emit all 5 suites even if --pilot was specified",
    )
    parser.add_argument(
        "--smt-timeout-ms",
        type=int,
        default=120000,
        help="Per-query SMT timeout in milliseconds passed to alive-tv --smt-to (default: 120000)",
    )
    parser.add_argument(
        "--work-dir",
        type=Path,
        default=Path("/tmp/sscm_alive2_work"),
        help="Scratch directory for emitted .ll and host validation binaries (default: /tmp/sscm_alive2_work)",
    )
    parser.add_argument(
        "--json-out",
        type=Path,
        default=None,
        help="Optional path to write structured JSON verification report",
    )

    # Allow `--emit-only` alone as shorthand for `--all --emit-only`!
    raw_argv = sys.argv[1:]
    if "--emit-only" in raw_argv and not any(a in raw_argv for a in ("--pilot", "--all", "--suite", "--canary")):
        raw_argv = ["--all", *raw_argv]
    args = parser.parse_args(raw_argv)

    t_start = time.monotonic()
    clang_bin = _find_tool("CLANG", ["clang-19", "clang"], required=True)
    assert clang_bin is not None
    clangxx_bin = _find_tool("CLANGXX", ["clang++-19", "clang++"], required=True)
    assert clangxx_bin is not None
    llvm_link_bin = _find_tool("LLVM_LINK", ["llvm-link-21", "llvm-link-19", "llvm-link"], required=False)
    opt_bin = _find_tool("OPT", ["opt-21", "opt-19", "opt"], required=False)
    alive_tv_bin = _find_tool("ALIVE_TV", ["alive-tv"], required=not args.emit_only)
    z3_bin = _find_tool("Z3", ["z3"], required=False)

    versions = {
        "host_os": f"{platform.system()} {platform.release()} ({platform.machine()})",
        "clang": _tool_version(clang_bin),
        "clangxx": _tool_version(clangxx_bin),
        "llvm_link": _tool_version(llvm_link_bin),
        "opt": _tool_version(opt_bin),
        "alive_tv": _tool_version(alive_tv_bin),
        "z3": _tool_version(z3_bin),
    }
    print("=== SSCM Phase-5 Alive2 Translation Validation ===")
    for k, v in versions.items():
        print(f"  {k:10s}: {v}")

    work_dir: Path = args.work_dir
    work_dir.mkdir(parents=True, exist_ok=True)
    sysroot = _materialize_freestanding_sysroot(work_dir)
    models = IntrinsicModelLibrary(MODELS_LL)
    print(f"[models] Loaded {len(models.model_defs)} bit-exact @model_llvm_* definitions from {MODELS_LL.name}")

    # Step 1: Always validate intrinsic_models.ll natively first!
    models_elapsed = _run_native_model_self_test(clang_bin, work_dir)

    records: list[dict[str, Any]] = []
    all_rewrites: set[str] = set()

    if args.canary is not None:
        cspec = CANARY_SPECS[args.canary]
        suite = next(s for s in SUITES if s["name"] == cspec["suite"])
        tcfg = suite["targets"][cspec["target"]]
        compiler = clang_bin if suite["lang"] == "c" else clangxx_bin
        tag = f"canary{args.canary}_{suite['name']}_{cspec['target']}"

        src_raw = work_dir / f"{tag}.src.raw.ll"
        src_ll = work_dir / f"{tag}.src.ll"
        tgt_raw = work_dir / f"{tag}.tgt.raw.ll"
        tgt_ll = work_dir / f"{tag}.tgt.ll"

        src_fns, _ = _compile_and_link_ir(
            compiler=compiler,
            lang=suite["lang"],
            opt_flag=suite["opt"],
            sysroot=sysroot,
            source=suite["source"],
            target_triple=tcfg["triple"],
            flags=[*tcfg["src_flags"], *suite["extra_src_flags"]],
            canary_macro=None,
            raw_out=src_raw,
            final_out=src_ll,
            models=models,
            opt_bin=opt_bin,
        )
        tgt_fns, rewrites = _compile_and_link_ir(
            compiler=compiler,
            lang=suite["lang"],
            opt_flag=suite["opt"],
            sysroot=sysroot,
            source=suite["source"],
            target_triple=tcfg["triple"],
            flags=[*tcfg["tgt_flags"], *suite["extra_tgt_flags"]],
            canary_macro=cspec["macro"],
            raw_out=tgt_raw,
            final_out=tgt_ll,
            models=models,
            opt_bin=opt_bin,
        )
        all_rewrites.update(rewrites)
        if src_fns != tgt_fns or cspec["func"] not in tgt_fns:
            raise RuntimeError(f"Function inventory mismatch for canary {args.canary}: {src_fns} vs {tgt_fns}")

        if args.emit_only:
            # Verify the canary actually alters the emitted target IR compared to clean compilation!
            clean_raw = work_dir / f"{tag}.clean.raw.ll"
            clean_ll = work_dir / f"{tag}.clean.ll"
            _compile_and_link_ir(
                compiler=compiler,
                lang=suite["lang"],
                opt_flag=suite["opt"],
                sysroot=sysroot,
                source=suite["source"],
                target_triple=tcfg["triple"],
                flags=[*tcfg["tgt_flags"], *suite["extra_tgt_flags"]],
                canary_macro=None,
                raw_out=clean_raw,
                final_out=clean_ll,
                models=models,
                opt_bin=opt_bin,
            )
            if clean_ll.read_text(encoding="utf-8") == tgt_ll.read_text(encoding="utf-8"):
                raise RuntimeError(f"HARD FAILURE: {cspec['macro']} produced identical IR to clean target!")
            print(f"[emit-only] PASS: {cspec['macro']} ({cspec['description']}) mutates {cspec['func']} IR cleanly")
        else:
            assert alive_tv_bin is not None
            clean_raw = work_dir / f"{tag}.clean.raw.ll"
            clean_ll = work_dir / f"{tag}.clean.ll"
            _compile_and_link_ir(
                compiler=compiler,
                lang=suite["lang"],
                opt_flag=suite["opt"],
                sysroot=sysroot,
                source=suite["source"],
                target_triple=tcfg["triple"],
                flags=[*tcfg["tgt_flags"], *suite["extra_tgt_flags"]],
                canary_macro=None,
                raw_out=clean_raw,
                final_out=clean_ll,
                models=models,
                opt_bin=opt_bin,
            )
            _run_alive_tv(
                alive_tv=alive_tv_bin,
                src_ll=src_ll,
                tgt_ll=clean_ll,
                unroll=suite["unroll"],
                smt_to_ms=args.smt_timeout_ms,
                expected_fns=src_fns,
                func_filter=cspec["func"],
                expect_refutation=False,
            )
            tv_res = _run_alive_tv(
                alive_tv=alive_tv_bin,
                src_ll=src_ll,
                tgt_ll=tgt_ll,
                unroll=suite["unroll"],
                smt_to_ms=args.smt_timeout_ms,
                expected_fns=src_fns,
                func_filter=cspec["func"],
                expect_refutation=True,
            )
            print(
                f"[canary {args.canary}] CAUGHT {cspec['macro']} in {cspec['func']} ({cspec['target']}) "
                f"in {tv_res['elapsed_s']:.2f}s (peak_rss={_peak_rss_mb():.1f} MB)"
            )
            records.append({"canary": args.canary, "macro": cspec["macro"], **tv_res})
    else:
        if args.all or args.suite_emit_all:
            selected_suites = SUITES
        elif args.suite:
            selected_suites = [s for s in SUITES if s["name"] == args.suite]
        else:
            selected_suites = [s for s in SUITES if s["name"] == "pilot"]
        for suite in selected_suites:
            sname = suite["name"]
            compiler = clang_bin if suite["lang"] == "c" else clangxx_bin
            for tname, tcfg in suite["targets"].items():
                if args.target and tname != args.target:
                    continue
                t0 = time.monotonic()
                src_raw = work_dir / f"{sname}.{tname}.src.raw.ll"
                src_ll = work_dir / f"{sname}.{tname}.src.ll"
                tgt_raw = work_dir / f"{sname}.{tname}.tgt.raw.ll"
                tgt_ll = work_dir / f"{sname}.{tname}.tgt.ll"

                src_fns, src_rw = _compile_and_link_ir(
                    compiler=compiler,
                    lang=suite["lang"],
                    opt_flag=suite["opt"],
                    sysroot=sysroot,
                    source=suite["source"],
                    target_triple=tcfg["triple"],
                    flags=[*tcfg["src_flags"], *suite["extra_src_flags"]],
                    canary_macro=None,
                    raw_out=src_raw,
                    final_out=src_ll,
                    models=models,
                    opt_bin=opt_bin,
                )
                tgt_fns, tgt_rw = _compile_and_link_ir(
                    compiler=compiler,
                    lang=suite["lang"],
                    opt_flag=suite["opt"],
                    sysroot=sysroot,
                    source=suite["source"],
                    target_triple=tcfg["triple"],
                    flags=[*tcfg["tgt_flags"], *suite["extra_tgt_flags"]],
                    canary_macro=None,
                    raw_out=tgt_raw,
                    final_out=tgt_ll,
                    models=models,
                    opt_bin=opt_bin,
                )
                all_rewrites.update(src_rw)
                all_rewrites.update(tgt_rw)
                if src_fns != tgt_fns:
                    raise RuntimeError(
                        f"HARD FAILURE: Exported function mismatch in {sname}/{tname}: {src_fns} vs {tgt_fns}"
                    )

                emit_s = round(time.monotonic() - t0, 3)
                rec: dict[str, Any] = {
                    "suite": sname,
                    "target": tname,
                    "num_functions": len(src_fns),
                    "functions": src_fns,
                    "rewritten_intrinsics": tgt_rw,
                    "emit_s": emit_s,
                }
                if args.emit_only:
                    print(
                        f"[emit-only] PASS {sname:8s} / {tname:11s}: {len(src_fns):2d} units verified, "
                        f"{len(tgt_rw):2d} vendor intrinsics modeled & inlined ({emit_s:.2f}s)"
                    )
                else:
                    assert alive_tv_bin is not None
                    tv_res = _run_alive_tv(
                        alive_tv=alive_tv_bin,
                        src_ll=src_ll,
                        tgt_ll=tgt_ll,
                        unroll=suite["unroll"],
                        smt_to_ms=args.smt_timeout_ms,
                        expected_fns=src_fns,
                        expect_refutation=False,
                        jobs=args.jobs,
                    )
                    rec.update(tv_res)
                    print(
                        f"[alive-tv]  PASS {sname:8s} / {tname:11s}: {len(src_fns):2d}/{len(src_fns):2d} correct, "
                        f"0 errors, 0 timeouts ({tv_res['elapsed_s']:.2f}s, peak_rss={_peak_rss_mb():.1f} MB)",
                        flush=True,
                    )
                records.append(rec)

    total_s = round(time.monotonic() - t_start, 3)
    peak_mb = _peak_rss_mb()
    report = {
        "status": "PASS",
        "mode": (
            "emit-only"
            if args.emit_only
            else ("canary" if args.canary else (f"suite:{args.suite}" if args.suite else ("pilot" if args.pilot else "all")))
        ),
        "versions": versions,
        "models_self_test_s": round(models_elapsed, 3),
        "total_wall_s": total_s,
        "peak_rss_mb": peak_mb,
        "modeled_intrinsics_exercised": sorted(all_rewrites),
        "records": records,
    }
    if args.json_out:
        args.json_out.parent.mkdir(parents=True, exist_ok=True)
        args.json_out.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")

    print(
        f"=== PASS ({report['mode']}): {len(records)} target jobs, "
        f"{len(all_rewrites)} distinct vendor intrinsic rewrites, "
        f"wall={total_s:.2f}s, peak_rss={peak_mb:.1f} MB ==="
    )
    return 0


if __name__ == "__main__":
    sys.exit(main())
