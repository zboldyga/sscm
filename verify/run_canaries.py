#!/usr/bin/env python3
"""14-Canary Mutation Gate Runner (`verify/run_canaries.py`, §6.1).

Verifies non-vacuousness across all 14 semantic/UB canary faults (`1..14`):
  1. First verifies the unmodified baseline target exits 0 (control check).
  2. Compiles/invokes the target check with `-D<CANARY_MACRO>=1` and asserts it
     exits NON-ZERO with a concrete counterexample / ASan / UBSan / corpus rejection.

Modes:
  - `--mode full`     : Formal CBMC (`1, 5..9, 11..14`) + Alive2 (`2, 3, 4`) + Frozen v1.0 Corpus (`10`).
  - `--mode concrete` : Native ASan/UBSan concrete proof harnesses (`1, 5..9, 11..14`),
                        Frozen v1.0 Corpus C11 validator & SHA-256 digest verifier (`10`, plus `8`),
                        Native ARM64 NEON ASan OOB verifier (`4` on arm64/aarch64), and
                        Native x86_64 AVX2 verifier (`2, 3` on x86_64; cross-compiled syntax check on arm64).
"""

from __future__ import annotations

import argparse
from dataclasses import asdict, dataclass
import json
import os
from pathlib import Path
import platform
import shutil
import subprocess
import sys
import time

VERIFY_DIR = Path(__file__).resolve().parent
ROOT_DIR = VERIFY_DIR.parent
CBMC_RUNNER = VERIFY_DIR / "cbmc" / "run_cbmc.py"
ALIVE2_RUNNER = VERIFY_DIR / "alive2" / "run_alive2.py"
CORPUS_DIR = VERIFY_DIR / "corpus_v1_0"

for _extra_bin in ("/opt/homebrew/bin", "/usr/local/bin"):
    if Path(_extra_bin).is_dir() and _extra_bin not in os.environ.get("PATH", "").split(os.pathsep):
        os.environ["PATH"] = f"{_extra_bin}{os.pathsep}{os.environ.get('PATH', '')}"


@dataclass(frozen=True)
class CanarySpec:
    num: int
    macro: str
    location: str
    description: str
    pillar: str  # "cbmc" | "alive2" | "corpus"
    expected_substr: str = ""
    cbmc_proof: str = ""
    cbmc_function: str = ""
    cbmc_filter_define: str = ""
    alive2_unit: str = ""
    isa: str = "any"


CANARIES: tuple[CanarySpec, ...] = (
    CanarySpec(
        1,
        "SSCM_CANARY_BUG_1",
        "bitio.h:22",
        "sh + n >= 64u triggers hi << 64 C11 shift UB at sh == 0, n == 64",
        "cbmc",
        expected_substr="shift",
        cbmc_proof="proof_bitio_and_sef_l.c",
        cbmc_function="harness_bitio_roundtrip_and_pad",
    ),
    CanarySpec(
        2,
        "SSCM_CANARY_BUG_2",
        "decode.h:514",
        "Drop over_hq from clamp_m in AVX2 sscm_sef_high_scan",
        "alive2",
        expected_substr="SSCM_CANARY_BUG_2",
        alive2_unit="tv_decode_units",
        isa="x86_64",
    ),
    CanarySpec(
        3,
        "SSCM_CANARY_BUG_3",
        "vmath.h:583",
        "Swap _mm256_min_pd(a, b) argument order in AVX2 clip (breaks NaN propagation)",
        "alive2",
        expected_substr="SSCM_CANARY_BUG_3",
        alive2_unit="tv_vmath_units",
        isa="x86_64",
    ),
    CanarySpec(
        4,
        "SSCM_CANARY_BUG_4",
        "decode.h:1126",
        "Change m + 8u <= max_m to m < max_m in NEON sscm_bitmap_ids (32B store OOB)",
        "alive2",
        expected_substr="heap-buffer-overflow|SSCM_CANARY_BUG_4",
        alive2_unit="tv_decode_units",
        isa="arm64",
    ),
    CanarySpec(
        5,
        "SSCM_CANARY_BUG_5",
        "aux_codec.h:47",
        "Off-by-one b <= 29u in sscm_rbo_pair single-load fast path (7 + 2*29 = 65 > 64)",
        "cbmc",
        expected_substr="sscm_rbo_pair at b==29",
        cbmc_proof="proof_aux_and_svec.c",
        cbmc_function="harness_lfor64",
        cbmc_filter_define="SSCM_LFOR_PART=2",
    ),
    CanarySpec(
        6,
        "SSCM_CANARY_BUG_6",
        "svec.h:80",
        "Shift rke0 by (wi0 & 3ULL) << 2 instead of << 3 in SSCMSV01 DAC2 rank lookup",
        "cbmc",
        expected_substr="sscm_svec_get_raw exact code lookup",
        cbmc_proof="proof_aux_and_svec.c",
        cbmc_function="harness_svec_modes_and_canary6",
        cbmc_filter_define="SSCM_SVEC_MODE=2",
    ),
    CanarySpec(
        7,
        "SSCM_CANARY_BUG_7",
        "encode.c:235",
        "Skip col_nnz[cq]-- on p_stop - 1 in sscm_scan_csr_row_fallback",
        "cbmc",
        expected_substr="rollback",
        cbmc_proof="proof_scan_and_val_eval.c",
        cbmc_function="harness_scan_csr_rollback",
        cbmc_filter_define="SSCM_SCAN_PART=1",
    ),
    CanarySpec(
        8,
        "SSCM_CANARY_BUG_8",
        "validate.c:667",
        "Skip obs[c] != sscm_col_nnz_st_at(St, c) deep check when col_nnz_exact is set",
        "cbmc",
        expected_substr="swapped col_nnz_st",
        cbmc_proof="proof_matrix_indexing.c",
        cbmc_function="harness_validator_soundness_and_col_nnz_exact",
        cbmc_filter_define="SSCM_VAL_MUT_KIND=1,SSCM_TEST_TH=0",
    ),
    CanarySpec(
        9,
        "SSCM_CANARY_BUG_9",
        "decode.h:2081",
        "Omit glo + column base offset in sscm_tr_get_row (!share_next)",
        "cbmc",
        expected_substr="Decode(Transcode_{B->1}(S)) == Decode(S)|transcoded tile_height=1 deep validate|e2e to_dense C 0-ULP",
        cbmc_proof="proof_matrix_indexing.c",
        cbmc_function="harness_matrix_views_transcode_and_cursor",
        cbmc_filter_define="SSCM_MAT_PART=3,SSCM_TEST_TH=1",
    ),
    CanarySpec(
        10,
        "SSCM_CANARY_BUG_10",
        "bitio.h:109",
        "Change < to <= tie-break in sscm_sef_l (silent v1.0 wire-format drift)",
        "corpus",
        expected_substr="smallest-l",
        cbmc_proof="proof_bitio_and_sef_l.c",
        cbmc_function="harness_sef_l_convexity",
    ),
    CanarySpec(
        11,
        "SSCM_CANARY_BUG_11",
        "ops_spmm.h:1314",
        "Break linear collision probe h = (h + 2u) & mask in SpGEMM sscm_hash_spa_add",
        "cbmc",
        expected_substr="SpGEMM CSR columns must be strictly ascending (no duplicates!)|cbmc_assert_f64_0ulp_poszero: 0-ULP f64 mismatch|SpGEMM 0-ULP lattice identity",
        cbmc_proof="proof_inmem_linalg.c",
        cbmc_function="harness_spgemm_array_and_hash_spa",
        cbmc_filter_define="SSCM_SPGEMM_DIR=0,SSCM_SPGEMM_HASH=1,SSCM_TEST_TH=0",
    ),
    CanarySpec(
        12,
        "SSCM_CANARY_BUG_12",
        "ops_reduce.h:1012",
        "Omit slot_ccnt[c] < N_out structural-zero 0.0 clamp in sscm_reduce col_min/col_max",
        "cbmc",
        expected_substr="structural-zero-aware exact|cbmc_assert_f64_0ulp_allow_negzero: 0-ULP f64 mismatch",
        cbmc_proof="proof_inmem_reduce.c",
        cbmc_function="harness_reduce_minmax_nnz_and_moments",
        cbmc_filter_define="SSCM_RED_G=2,SSCM_TEST_TH=0,SSCM_RED_EMPTY=0",
    ),
    CanarySpec(
        13,
        "SSCM_CANARY_BUG_SEF_MAX_HQ",
        "decode.h:944",
        "Change bs.q_base <= max_hq to bs.q_base < max_hq in sscm_sef64_get checkpoint boundary",
        "cbmc",
        expected_substr="q_base <= max_hq checkpoint boundary",
        cbmc_proof="proof_inductive_blocks.c",
        cbmc_function="harness_inductive_sef64_checkpoint_boundary",
        cbmc_filter_define="SSCM_IND_SEF_CP_PART=1,SSCM_IND_L=1",
    ),
    CanarySpec(
        14,
        "SSCM_CANARY_BUG_SEF_LO_MASK",
        "decode.h:949",
        "Truncate multi-bit low field lo_v to (lo_v & 1u) in sscm_sef64_get checkpoint boundary",
        "cbmc",
        expected_substr="sscm_sef64_get exact at q_base <= max_hq checkpoint boundary",
        cbmc_proof="proof_inductive_blocks.c",
        cbmc_function="harness_inductive_sef64_checkpoint_boundary",
        cbmc_filter_define="SSCM_IND_SEF_CP_PART=1,SSCM_IND_L_MIN=2,SSCM_IND_L_MAX=4",
    ),
)


@dataclass
class CanaryResult:
    num: int
    macro: str
    pillar: str
    status: str  # "CAUGHT" | "SURVIVED_FAIL" | "CONTROL_FAIL" | "SKIP_ARCH"
    wall_sec: float
    evidence: str


_CORPUS_HARNESS_C = r"""
#ifndef SSCM_FORCE_SCALAR
#define SSCM_FORCE_SCALAR 1
#endif
#ifndef SSCM_VERIFY_SEQ
#define SSCM_VERIFY_SEQ 1
#endif

#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#include "validate.c"
#include "encode.c"
#include "ops_impl.h"
#include "svec.h"

int main(int argc, char **argv) {
    if (argc != 3) return 2;
    int expect_valid = atoi(argv[1]);
    FILE *fp = fopen(argv[2], "rb");
    if (!fp) return 2;
    if (fseek(fp, 0, SEEK_END) != 0) { fclose(fp); return 2; }
    long fsz = ftell(fp);
    if (fsz < 32 || fseek(fp, 0, SEEK_SET) != 0) { fclose(fp); return 2; }
    uint8_t *raw = (uint8_t *)malloc((size_t)fsz);
    if (!raw || fread(raw, 1u, (size_t)fsz, fp) != (size_t)fsz) { free(raw); fclose(fp); return 2; }
    fclose(fp);

    if (memcmp(raw, "SSCMPAIR", 8u) != 0) { free(raw); return 2; }
    uint64_t dlen = load_u64_le(raw + 8u);
    uint64_t alen = load_u64_le(raw + 16u);
    uint64_t slen = load_u64_le(raw + 24u);
    if (32ULL + dlen + alen + slen != (uint64_t)fsz) { free(raw); return 2; }

    uint8_t *dbuf = (uint8_t *)calloc((size_t)dlen + SSCM_PAD, 1u);
    uint8_t *abuf = (uint8_t *)calloc((size_t)alen + SSCM_PAD, 1u);
    if (!dbuf || !abuf) { free(dbuf); free(abuf); free(raw); return 2; }
    memcpy(dbuf, raw + 32u, (size_t)dlen);
    memcpy(abuf, raw + 32u + (size_t)dlen, (size_t)alen);

    sscm_store St;
    sscm_store_owned ow;
    int rc = sscm_open_and_validate_store(dbuf, (size_t)dlen + SSCM_PAD, abuf, (size_t)alen + SSCM_PAD, 1, &St, &ow);
    if (rc == SSCM_OK) {
        int64_t bad_row = -1;
        rc = sscm_validate_grid_rows(&St, 1, &bad_row);
    }
    if (rc == SSCM_OK && slen > 0ULL) {
        sscm_svec sv;
        rc = sscm_svec_init(&sv, raw + 32u + (size_t)dlen + (size_t)alen, (size_t)slen, 1);
    }

    int is_valid = (rc == SSCM_OK) ? 1 : 0;
    if (is_valid && expect_valid) {
        /* Materialize canonical CSR and emit FNV-1a 64-bit structural fingerprint to stdout */
        sscm_view V;
        memset(&V, 0, sizeof(V));
        V.n_out_rows = St.n_rows;
        V.n_out_cols = St.n_cols;
        V.is_full_rows = 1u;
        V.is_full_cols = 1u;
        V.is_monotone_cols = 1u;
        V.vt = SSCM_VT_INT;
        V.want_mask = (St.L.grid_cols == 64) ? ~0ULL : ((St.L.grid_cols > 0) ? ((1ULL << St.L.grid_cols) - 1ULL) : 0ULL);
        for (int s = 0; s < St.L.grid_cols; s++) V.tile_col_all[s] = 1u;
        sscm_init_view_eval(&V);

        int idx_i64 = 0, over_lim = 0;
        int64_t out_nnz = 0;
        uint8_t *ip = NULL, *idx = NULL, *dat = NULL;
        size_t ip_b = 0u, idx_b = 0u, dat_b = 0u;
        if (sscm_to_csr(&St, &V, 0, SSCM_OK_U32, 1, 1, -1, &idx_i64, &out_nnz, &over_lim,
                        &ip, &ip_b, &idx, &idx_b, &dat, &dat_b) != SSCM_OK) {
            is_valid = 0;
        } else {
            uint64_t h = 14695981039346656037ULL;
            h = sscm_xxh64(ip, ip_b, h);
            h = sscm_xxh64(idx, idx_b, h);
            h = sscm_xxh64(dat, dat_b, h);
            printf("DIGEST=%016llx\n", (unsigned long long)h);
        }
        free(ip);
        free(idx);
        free(dat);
    }

    sscm_store_owned_free(&ow);
    free(dbuf);
    free(abuf);
    free(raw);
    return (is_valid == expect_valid) ? 0 : 1;
}
"""

_NEON_CANARY4_C = r"""
#ifndef SSCM_VERIFY_SEQ
#define SSCM_VERIFY_SEQ 1
#endif
#include <stdint.h>
#include <stdlib.h>
#include <string.h>
#include "decode.h"

int main(void) {
    uint8_t bm[8 + SSCM_PAD];
    memset(bm, 0, sizeof(bm));
    bm[0] = 0x1Fu; /* 5 set bits, while caller caps output buffer at max_m = 3 (< 8)! */
    uint32_t *ids = (uint32_t *)malloc(3u * sizeof(uint32_t));
    if (!ids) return 2;
    uint32_t got = sscm_bitmap_ids(bm, 0u, 64u, 3u, ids);
    int ok = (got == 3u && ids[0] == 0u && ids[1] == 1u && ids[2] == 2u);
    free(ids);
    return ok ? 0 : 1;
}
"""

_AVX2_CANARY2_C = r"""
#ifndef SSCM_VERIFY_SEQ
#define SSCM_VERIFY_SEQ 1
#endif
#include <stdint.h>
#include <string.h>
#include "decode.h"

int main(void) {
    /* k = 8, Z = 6, l = 2 -> max_hq = 1. Put 8 set bits at positions 24..31 so hq = 24 >= 2 > max_hq,
       while (hq << 2) overflows or exceeds max_hq with crafted Z where over_hq != over_y!
       Specifically: l = 31, Z = 0x7FFFFFFFu -> max_hq = 0!
       Set 8 bits at bit positions 16..23: i = 0..7 -> hq = 16 > max_hq (0), while (16 << 31) == 0 <= Z!
       Without over_hq in clamp_m, AVX2 accepts corrupt hq == 16 > max_hq == 0 with bad == 0! */
    uint8_t buf[16 + SSCM_PAD];
    memset(buf, 0, sizeof(buf));
    buf[2] = 0xFFu; /* bits 16..23 set */
    uint32_t seq[8] = {0, 0, 0, 0, 0, 0, 0, 0};
    unsigned bad = 0u;
    sscm_sef_high_scan(buf, 0u, 32ULL, 8u, 0x7FFFFFFFu, 31, seq, &bad);
    return (bad == 1u) ? 0 : 1;
}
"""

_AVX2_CANARY3_C = r"""
#ifndef SSCM_VERIFY_SEQ
#define SSCM_VERIFY_SEQ 1
#endif
#include <math.h>
#include <stdint.h>
#include "vmath.h"

int main(void) {
    double x[4] = {NAN, -2.0, 0.5, 10.0};
    double y[4] = {0.0, 0.0, 0.0, 0.0};
    vmath_clip_f64(x, y, -1.0, 1.0, 4u);
    return (isnan(y[0]) && y[1] == -1.0 && y[2] == 0.5 && y[3] == 1.0) ? 0 : 1;
}
"""


def _host_arch() -> str:
    m = platform.machine().lower()
    if m in ("arm64", "aarch64"):
        return "arm64"
    if m in ("x86_64", "amd64"):
        return "x86_64"
    return m


def _check_cbmc_canary(
    spec: CanarySpec,
    concrete_mode: bool,
    cc: str,
    cbmc_bin: str,
    baseline_cache: dict[str, bool],
) -> CanaryResult:
    t0 = time.perf_counter()
    cache_key = (
        f"{spec.cbmc_proof}:concrete"
        if concrete_mode
        else f"{spec.cbmc_proof}:{spec.cbmc_function}:{spec.cbmc_filter_define}:cbmc"
    )
    base_cmd = [
        sys.executable,
        str(CBMC_RUNNER),
        "--proof",
        spec.cbmc_proof,
        "--function",
        spec.cbmc_function,
    ]
    if concrete_mode:
        base_cmd.extend(["--concrete", "--cc", cc])
    else:
        base_cmd.extend(["--cbmc-bin", cbmc_bin, "--skip-cover", "--jobs", "6", "--timeout", "240"])
        if spec.cbmc_filter_define:
            for fd in spec.cbmc_filter_define.split(","):
                if fd.strip():
                    base_cmd.extend(["--filter-define", fd.strip()])

    if cache_key not in baseline_cache:
        p_ctrl = subprocess.run(base_cmd, cwd=str(ROOT_DIR), capture_output=True, text=True, check=False)
        baseline_cache[cache_key] = p_ctrl.returncode == 0
        if not baseline_cache[cache_key]:
            return CanaryResult(
                num=spec.num,
                macro=spec.macro,
                pillar=spec.pillar,
                status="CONTROL_FAIL",
                wall_sec=time.perf_counter() - t0,
                evidence=f"Unmutated baseline failed: {(p_ctrl.stderr or p_ctrl.stdout).strip()[:200]}",
            )
    elif not baseline_cache[cache_key]:
        return CanaryResult(
            num=spec.num,
            macro=spec.macro,
            pillar=spec.pillar,
            status="CONTROL_FAIL",
            wall_sec=time.perf_counter() - t0,
            evidence="Cached baseline control failed",
        )

    mut_cmd = [*base_cmd, "--extra-define", f"{spec.macro}=1"]
    p_mut = subprocess.run(mut_cmd, cwd=str(ROOT_DIR), capture_output=True, text=True, check=False)
    dt = time.perf_counter() - t0
    combined = (p_mut.stdout or "") + "\n" + (p_mut.stderr or "")
    if p_mut.returncode == 0:
        return CanaryResult(
            num=spec.num,
            macro=spec.macro,
            pillar=spec.pillar,
            status="SURVIVED_FAIL",
            wall_sec=dt,
            evidence=f"CRITICAL: {spec.macro} SURVIVED (exit=0)!",
        )

    infra_tokens = (
        "TIMEOUT_PASS_A",
        "TIMEOUT_PASS_B",
        "[TIMEOUT",
        "UNSUPPORTED_OP",
        "COMPILE_FAIL",
        "[run_cbmc] ERROR:",
        "unrecognized arguments",
        "Traceback (most recent call last)",
    )
    if any(tok in combined for tok in infra_tokens):
        bad_ln = next(
            (ln.strip() for ln in combined.splitlines() if any(tok in ln for tok in infra_tokens)),
            f"Runner/solver error (exit={p_mut.returncode})",
        )
        return CanaryResult(
            num=spec.num,
            macro=spec.macro,
            pillar=spec.pillar,
            status="INFRA_ERROR",
            wall_sec=dt,
            evidence=f"Not counted as caught (timeout/infra failure): {bad_ln[:180]}",
        )

    lower_comb = combined.lower()
    if ".unwind." in combined or "unwinding assertion" in lower_comb:
        unwind_ln = next(
            (
                ln.strip()
                for ln in combined.splitlines()
                if ".unwind." in ln or "unwinding assertion" in ln.lower()
            ),
            "unwinding assertion failure",
        )
        return CanaryResult(
            num=spec.num,
            macro=spec.macro,
            pillar=spec.pillar,
            status="INFRA_ERROR",
            wall_sec=dt,
            evidence=f"Not counted as caught (unwinding assertion failure): {unwind_ln[:180]}",
        )

    if concrete_mode:
        witness_tokens = (
            "[FAIL]",
            "[CBMC-CONCRETE FAIL]",
            "Assertion",
            "assertion",
            "runtime error:",
            "AddressSanitizer",
            "UndefinedBehaviorSanitizer",
        )
    else:
        witness_tokens = (
            "[FAIL_PASS_A]",
            "VERIFICATION FAILED",
            "FAILURE",
        )

    ev_lines = [
        ln.strip()
        for ln in combined.splitlines()
        if any(tok in ln for tok in witness_tokens)
    ]
    if not ev_lines:
        return CanaryResult(
            num=spec.num,
            macro=spec.macro,
            pillar=spec.pillar,
            status="INFRA_ERROR",
            wall_sec=dt,
            evidence=f"Mutant exited {p_mut.returncode} without a violated property witness",
        )

    expected_opts = [tok for tok in spec.expected_substr.split("|") if tok]
    if expected_opts and not any(tok in combined for tok in expected_opts):
        return CanaryResult(
            num=spec.num,
            macro=spec.macro,
            pillar=spec.pillar,
            status="INFRA_ERROR",
            wall_sec=dt,
            evidence=(
                f"Mutant failed unexpected property (expected {spec.expected_substr!r}): "
                f"{ev_lines[0][:160]}"
            ),
        )

    return CanaryResult(
        num=spec.num,
        macro=spec.macro,
        pillar=spec.pillar,
        status="CAUGHT",
        wall_sec=dt,
        evidence=ev_lines[0][:220],
    )


def _check_corpus_canary10(spec: CanarySpec, cc: str) -> CanaryResult:
    t0 = time.perf_counter()
    c_file = Path(f"/tmp/sscm_cbmc_corpus_canary10_{os.getpid()}.c")
    c_file.write_text(_CORPUS_HARNESS_C, encoding="utf-8")
    core_inc = str(ROOT_DIR / "src" / "sscm" / "_core")

    bin_ctrl = Path(f"/tmp/sscm_cbmc_corpus_ctrl_{os.getpid()}")
    bin_mut = Path(f"/tmp/sscm_cbmc_corpus_mut_{os.getpid()}")

    common_flags = [
        cc,
        "-O2",
        "-std=c11",
        "-Wall",
        "-Wextra",
        "-Werror",
        "-ffp-contract=off",
        "-fsanitize=address,undefined",
        "-fno-sanitize-recover=all",
        f"-I{core_inc}",
    ]
    r_c0 = subprocess.run([*common_flags, str(c_file), "-o", str(bin_ctrl), "-lm"], capture_output=True, text=True)
    r_c1 = subprocess.run(
        [*common_flags, f"-D{spec.macro}=1", str(c_file), "-o", str(bin_mut), "-lm"],
        capture_output=True,
        text=True,
    )
    if r_c0.returncode != 0 or r_c1.returncode != 0:
        return CanaryResult(
            spec.num, spec.macro, "corpus", "CONTROL_FAIL", time.perf_counter() - t0,
            f"Corpus validator compile failed: {(r_c0.stderr or r_c1.stderr).strip()[:200]}",
        )

    pos_files = sorted(CORPUS_DIR.glob("pos_*.sscm_pair"))
    neg_files = sorted(CORPUS_DIR.glob("neg_*.sscm_pair"))
    if not pos_files or not neg_files:
        return CanaryResult(
            spec.num, spec.macro, "corpus", "CONTROL_FAIL", time.perf_counter() - t0,
            f"Missing frozen v1.0 corpus fixtures in {CORPUS_DIR}",
        )

    # 1. Verify baseline accepts all 24 positive fixtures and rejects all 8 negative fixtures
    ctrl_digests: dict[str, str] = {}
    for pf in pos_files:
        p = subprocess.run([str(bin_ctrl), "1", str(pf)], capture_output=True, text=True)
        if p.returncode != 0:
            return CanaryResult(
                spec.num, spec.macro, "corpus", "CONTROL_FAIL", time.perf_counter() - t0,
                f"Baseline rejected positive v1.0 fixture {pf.name}",
            )
        ctrl_digests[pf.name] = p.stdout.strip()
    for nf in neg_files:
        p = subprocess.run([str(bin_ctrl), "0", str(nf)], capture_output=True, text=True)
        if p.returncode != 0:
            return CanaryResult(
                spec.num, spec.macro, "corpus", "CONTROL_FAIL", time.perf_counter() - t0,
                f"Baseline accepted negative corrupt fixture {nf.name}",
            )

    # 2. Verify SSCM_CANARY_BUG_10 breaks v1.0 wire compatibility or SEF tie-break proof!
    broken_fixtures: list[str] = []
    for pf in pos_files:
        p = subprocess.run([str(bin_mut), "1", str(pf)], capture_output=True, text=True)
        if p.returncode != 0 or p.stdout.strip() != ctrl_digests[pf.name]:
            broken_fixtures.append(pf.name)

    # Also verify `proof_bitio_and_sef_l` catches SSCM_CANARY_BUG_10's non-minimal tie-break!
    p_proof = subprocess.run(
        [
            sys.executable,
            str(CBMC_RUNNER),
            "--concrete",
            "--cc",
            cc,
            "--proof",
            "proof_bitio_and_sef_l.c",
            "--extra-define",
            f"{spec.macro}=1",
        ],
        cwd=str(ROOT_DIR),
        capture_output=True,
        text=True,
    )
    dt = time.perf_counter() - t0
    if not broken_fixtures and p_proof.returncode == 0:
        return CanaryResult(
            spec.num, spec.macro, "corpus", "SURVIVED_FAIL", dt,
            "CRITICAL: SSCM_CANARY_BUG_10 survived both corpus_v1_0 and proof_bitio_and_sef_l!",
        )

    ev_parts: list[str] = []
    if broken_fixtures:
        ev_parts.append(f"corpus_v1_0 rejected {len(broken_fixtures)} fixtures ({broken_fixtures[0]})")
    if p_proof.returncode != 0:
        ev_parts.append("proof_bitio_and_sef_l smallest-l tie-break assertion failed")
    return CanaryResult(spec.num, spec.macro, "corpus", "CAUGHT", dt, " + ".join(ev_parts))


def _check_simd_canary(spec: CanarySpec, mode: str, cc: str, require_alive2: bool = False) -> CanaryResult:
    t0 = time.perf_counter()
    arch = _host_arch()

    if mode != "concrete" and ALIVE2_RUNNER.exists():
        has_local_alive = bool(shutil.which(os.environ.get("ALIVE_TV", "alive-tv")))
        docker_bin = shutil.which("docker")
        docker_img = os.environ.get("SSCM_VERIFY_IMAGE", "sscm-verify:latest")
        has_docker_img = False
        if not has_local_alive and docker_bin and os.environ.get("SSCM_VERIFY_IMAGE"):
            try:
                p_img = subprocess.run(
                    [docker_bin, "image", "inspect", docker_img],
                    capture_output=True,
                    timeout=5,
                    check=False,
                )
                has_docker_img = p_img.returncode == 0
            except Exception:
                has_docker_img = False
        alive_cmd: list[str] | None = None
        if has_local_alive:
            alive_cmd = [sys.executable, str(ALIVE2_RUNNER), "--canary", str(spec.num)]
        elif docker_bin and has_docker_img:
            alive_cmd = [
                docker_bin,
                "run",
                "--rm",
                "-v",
                f"{ROOT_DIR}:/work",
                "-w",
                "/work",
                docker_img,
                "python3",
                "verify/alive2/run_alive2.py",
                "--canary",
                str(spec.num),
            ]
        if alive_cmd is not None:
            p_mut = subprocess.run(
                alive_cmd,
                cwd=str(ROOT_DIR),
                capture_output=True,
                text=True,
            )
            dt = time.perf_counter() - t0
            combined = ((p_mut.stdout or "") + "\n" + (p_mut.stderr or "")).strip()
            if p_mut.returncode != 0:
                if "CAUGHT" not in combined:
                    return CanaryResult(
                        spec.num, spec.macro, "alive2", "CONTROL_FAIL", dt,
                        f"Alive2 canary check failed: {combined[-200:]}",
                    )
                return CanaryResult(spec.num, spec.macro, "alive2", "SURVIVED_FAIL", dt, f"{spec.macro} survived Alive2!")
            ev_line = next((ln.strip() for ln in combined.splitlines() if "CAUGHT" in ln), f"Alive2 refuted {spec.macro}")
            return CanaryResult(spec.num, spec.macro, "alive2", "CAUGHT", dt, ev_line[:220])

    core_inc = str(ROOT_DIR / "src" / "sscm" / "_core")

    if spec.num == 4 and arch == "arm64":
        c_file = Path(f"/tmp/sscm_cbmc_canary4_neon_{os.getpid()}.c")
        c_file.write_text(_NEON_CANARY4_C, encoding="utf-8")
        bin_ctrl = Path(f"/tmp/sscm_cbmc_c4_ctrl_{os.getpid()}")
        bin_mut = Path(f"/tmp/sscm_cbmc_c4_mut_{os.getpid()}")
        flags = [
            cc, "-O2", "-std=c11", "-Wall", "-Wextra", "-Werror",
            "-fsanitize=address,undefined", "-fno-sanitize-recover=all", f"-I{core_inc}",
        ]
        if subprocess.run([*flags, str(c_file), "-o", str(bin_ctrl)], capture_output=True).returncode != 0:
            return CanaryResult(spec.num, spec.macro, "neon-asan", "CONTROL_FAIL", time.perf_counter() - t0, "compile")
        if subprocess.run([str(bin_ctrl)], capture_output=True).returncode != 0:
            return CanaryResult(spec.num, spec.macro, "neon-asan", "CONTROL_FAIL", time.perf_counter() - t0, "baseline")
        if subprocess.run([*flags, f"-D{spec.macro}=1", str(c_file), "-o", str(bin_mut)], capture_output=True).returncode != 0:
            return CanaryResult(spec.num, spec.macro, "neon-asan", "CONTROL_FAIL", time.perf_counter() - t0, "mut compile")
        p_mut = subprocess.run([str(bin_mut)], capture_output=True, text=True)
        dt = time.perf_counter() - t0
        if p_mut.returncode == 0:
            return CanaryResult(spec.num, spec.macro, "neon-asan", "SURVIVED_FAIL", dt, "NEON Canary 4 survived ASan!")
        mut_out = (p_mut.stdout or "") + "\n" + (p_mut.stderr or "")
        if "heap-buffer-overflow" not in mut_out and "AddressSanitizer" not in mut_out:
            return CanaryResult(
                spec.num, spec.macro, "neon-asan", "INFRA_ERROR", dt,
                f"NEON Canary 4 exited {p_mut.returncode} without ASan heap-buffer-overflow witness",
            )
        return CanaryResult(
            spec.num, spec.macro, "neon-asan", "CAUGHT", dt,
            "ARM64 NEON ASan caught 32-byte vst1q_u32 heap-buffer-overflow past ids + max_m",
        )

    if spec.num in (2, 3):
        src_code = _AVX2_CANARY2_C if spec.num == 2 else _AVX2_CANARY3_C
        c_file = Path(f"/tmp/sscm_cbmc_canary{spec.num}_avx2_{os.getpid()}.c")
        c_file.write_text(src_code, encoding="utf-8")
        if arch == "x86_64":
            bin_ctrl = Path(f"/tmp/sscm_cbmc_c{spec.num}_ctrl_{os.getpid()}")
            bin_mut = Path(f"/tmp/sscm_cbmc_c{spec.num}_mut_{os.getpid()}")
            flags = [
                cc, "-O2", "-std=c11", "-mavx2", "-mbmi2", "-mfma", "-ffp-contract=off",
                "-Wall", "-Wextra", "-Werror", "-fsanitize=address,undefined", "-fno-sanitize-recover=all",
                f"-I{core_inc}",
            ]
            if subprocess.run([*flags, str(c_file), "-o", str(bin_ctrl), "-lm"], capture_output=True).returncode != 0:
                return CanaryResult(spec.num, spec.macro, "avx2", "CONTROL_FAIL", time.perf_counter() - t0, "compile")
            if subprocess.run([str(bin_ctrl)], capture_output=True).returncode != 0:
                return CanaryResult(spec.num, spec.macro, "avx2", "CONTROL_FAIL", time.perf_counter() - t0, "baseline")
            subprocess.run([*flags, f"-D{spec.macro}=1", str(c_file), "-o", str(bin_mut), "-lm"], check=True)
            p_mut = subprocess.run([str(bin_mut)], capture_output=True, text=True)
            dt = time.perf_counter() - t0
            if p_mut.returncode == 0:
                return CanaryResult(spec.num, spec.macro, "avx2", "SURVIVED_FAIL", dt, f"{spec.macro} survived AVX2!")
            return CanaryResult(spec.num, spec.macro, "avx2", "CAUGHT", dt, f"x86_64 AVX2 harness caught {spec.macro}")

        # On arm64 without Alive2/Rosetta: cross-compile syntax check for x86_64 AVX2
        target_triple = "x86_64-apple-macos11" if sys.platform == "darwin" else "x86_64-linux-gnu"
        syn_flags = [
            cc, "-target", target_triple, "-std=c11", "-mavx2", "-mbmi2", "-mfma",
            "-Wall", "-Wextra", "-Werror", "-fsyntax-only", f"-I{core_inc}",
        ]
        s0 = subprocess.run([*syn_flags, str(c_file)], capture_output=True, text=True)
        s1 = subprocess.run([*syn_flags, f"-D{spec.macro}=1", str(c_file)], capture_output=True, text=True)
        dt = time.perf_counter() - t0
        if require_alive2:
            return CanaryResult(
                spec.num, spec.macro, "alive2", "CONTROL_FAIL", dt,
                "alive-tv not installed for --require-alive2 AVX2 verification",
            )
        syn_msg = "x86_64 AVX2 cross-syntax OK" if (s0.returncode == 0 and s1.returncode == 0) else "cross-syntax N/A"
        return CanaryResult(
            spec.num, spec.macro, "alive2-avx2", "SKIP_ARCH", dt,
            f"x86_64 AVX2 Alive2 target on {arch} host ({syn_msg})",
        )

    if require_alive2:
        return CanaryResult(
            spec.num, spec.macro, "alive2", "CONTROL_FAIL", time.perf_counter() - t0,
            "alive-tv not installed for --require-alive2 NEON verification",
        )
    return CanaryResult(
        spec.num, spec.macro, "alive2-neon", "SKIP_ARCH", time.perf_counter() - t0,
        f"ARM64 NEON Alive2 target on {arch} host",
    )


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="SSCM 14-Canary Mutation Gate Runner (§6.1).")
    parser.add_argument(
        "--mode",
        choices=("full", "fast", "concrete"),
        default="full",
        help="Execution mode: `full` (CBMC + Alive2 + Corpus), `fast` (ASan/UBSan + Alive2 if installed + Corpus), or `concrete`.",
    )
    parser.add_argument("--canary", type=int, action="append", default=None, help="Run specific canary number(s) 1..14.")
    parser.add_argument("--cc", type=str, default=os.environ.get("CC", "clang"), help="C11 compiler.")
    parser.add_argument("--cbmc-bin", type=str, default=os.environ.get("CBMC", "cbmc"), help="CBMC executable.")
    parser.add_argument(
        "--require-alive2",
        action="store_true",
        help="Fail instead of SKIP_ARCH when cross-architecture Alive2 (`alive-tv`) is not installed.",
    )
    parser.add_argument("--json-out", type=str, default=None, help="Optional JSON output path.")
    args = parser.parse_args(argv)

    full_mode = args.mode == "full"
    if full_mode and not shutil.which(args.cbmc_bin):
        print(
            f"[run_canaries] ERROR: `{args.cbmc_bin}` not found for `--mode full`. "
            "Use `--mode concrete` on macOS without Docker/CBMC.",
            file=sys.stderr,
        )
        return 2

    selected = [c for c in CANARIES if (not args.canary or c.num in args.canary)]
    if not selected:
        print("[run_canaries] ERROR: No canaries selected.", file=sys.stderr)
        return 2

    print(f"=== SSCM 14-Canary Non-Vacuousness Gate [mode={args.mode}, arch={_host_arch()}] ===")
    t_all = time.perf_counter()
    baseline_cache: dict[str, bool] = {}
    results: list[CanaryResult] = []

    for spec in selected:
        if spec.pillar == "cbmc":
            res = _check_cbmc_canary(spec, concrete_mode=not full_mode, cc=args.cc, cbmc_bin=args.cbmc_bin, baseline_cache=baseline_cache)
        elif spec.pillar == "corpus":
            res = _check_corpus_canary10(spec, cc=args.cc)
        else:
            res = _check_simd_canary(spec, mode=args.mode, cc=args.cc, require_alive2=args.require_alive2)
        print(
            f"  [Canary {res.num:2d} | {res.status:10s}] {res.macro:28s} ({spec.location:16s}) "
            f"{res.wall_sec:5.2f}s  {res.evidence}",
            flush=True,
        )
        results.append(res)

    tot_sec = time.perf_counter() - t_all
    n_caught = sum(1 for r in results if r.status == "CAUGHT")
    n_skip = sum(1 for r in results if r.status == "SKIP_ARCH")
    n_fail = sum(1 for r in results if r.status not in ("CAUGHT", "SKIP_ARCH"))

    print()
    print(
        f"=== Summary: {n_caught} CAUGHT, {n_skip} SKIP_ARCH, {n_fail} FAILED | Total wall: {tot_sec:.2f}s ==="
    )

    if args.json_out:
        Path(args.json_out).write_text(
            json.dumps(
                {
                    "mode": args.mode,
                    "arch": _host_arch(),
                    "caught": n_caught,
                    "skip_arch": n_skip,
                    "failed": n_fail,
                    "total_wall_sec": tot_sec,
                    "results": [asdict(r) for r in results],
                },
                indent=2,
            ),
            encoding="utf-8",
        )

    return 0 if (n_fail == 0 and n_caught > 0) else 1


if __name__ == "__main__":
    raise SystemExit(main())
