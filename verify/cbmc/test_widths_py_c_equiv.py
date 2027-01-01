"""10,000-vector differential equivalence gate between `sscm._plan.compute_widths`
and the C11 `cbmc_compute_widths_ref` mirror proved in `verify/cbmc/proof_vblock_and_widths.c` (§5.1.4).
"""

from __future__ import annotations

import ctypes
import os
from pathlib import Path
import shlex
import shutil
import subprocess
import sys
import sysconfig
import tempfile

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT / "src") not in sys.path:
    sys.path.insert(0, str(ROOT / "src"))

from sscm._plan import compute_widths  # noqa: E402


def _compile_widths_shared_lib(out_dir: Path) -> ctypes.CDLL:
    src = Path(__file__).resolve().parent / "proof_vblock_and_widths.c"
    if sys.platform == "win32":
        cc_env = (os.environ.get("SSCM_CC") or os.environ.get("CC") or "").strip()
        cl_bin = shutil.which(cc_env) if cc_env else (shutil.which("clang-cl") or shutil.which("cl"))
        if not cl_bin:
            pytest.skip("No Windows C compiler (cl / clang-cl) on PATH for widths ctypes check")
        out = out_dir / "sscm_cbmc_widths_ref.dll"
        cmd = [
            cl_bin,
            "/nologo",
            "/O2",
            "/std:c17",
            "/LD",
            "/DSSCM_FORCE_SCALAR=1",
            "/DSSCM_VERIFY_SEQ=1",
            "/DSSCM_EXPORT_WIDTHS_REF=1",
            str(src),
            f"/Fo:{out_dir / 'sscm_cbmc_widths_ref.obj'}",
            f"/Fe:{out}",
            "/link",
            "/EXPORT:cbmc_compute_widths_ref",
        ]
    else:
        raw_cc = (
            os.environ.get("SSCM_CC")
            or os.environ.get("CC")
            or sysconfig.get_config_var("CC")
            or "cc"
        )
        cc_tokens = shlex.split(raw_cc)
        if not cc_tokens or shutil.which(cc_tokens[0]) is None:
            for cand in ("clang", "gcc", "cc"):
                if shutil.which(cand):
                    cc_tokens = [cand]
                    break
            else:
                pytest.skip("No C11 compiler found on PATH for widths ctypes check")
        ext = ".dylib" if sys.platform == "darwin" else ".so"
        out = out_dir / f"sscm_cbmc_widths_ref{ext}"
        cmd = [
            *cc_tokens,
            "-O2",
            "-std=gnu11",
            "-Wall",
            "-Wextra",
            "-Wno-unused-function",
            "-Werror",
            "-shared",
            "-fPIC",
            "-DSSCM_FORCE_SCALAR=1",
            "-DSSCM_VERIFY_SEQ=1",
            "-DSSCM_EXPORT_WIDTHS_REF=1",
            str(src),
            "-o",
            str(out),
            "-lm",
        ]
    subprocess.run(cmd, check=True)
    lib = ctypes.CDLL(str(out))
    lib.cbmc_compute_widths_ref.argtypes = [
        ctypes.c_uint32,
        ctypes.c_uint32,
        ctypes.c_uint32,
        ctypes.c_uint64,
        ctypes.c_uint32,
        ctypes.c_uint32,
        ctypes.POINTER(ctypes.c_uint8),
        ctypes.POINTER(ctypes.c_uint8),
        ctypes.POINTER(ctypes.c_uint64),
        ctypes.POINTER(ctypes.c_uint64),
    ]
    lib.cbmc_compute_widths_ref.restype = None
    return lib


def test_compute_widths_py_c_equivalence_10000_vectors() -> None:
    with tempfile.TemporaryDirectory(prefix="sscm_widths_eq_", ignore_cleanup_errors=True) as td:
        lib = _compile_widths_shared_lib(Path(td))
        _run_widths_vectors(lib)


def _run_widths_vectors(lib: ctypes.CDLL) -> None:
    rng = np.random.default_rng(20261221)

    vectors: list[tuple[int, int, int, int, int, int, int]] = []

    # 1. Explicit boundary & threshold cliff vectors
    boundary_us = (1, 2, 3, 15, 16, 63, 64, 65, 66, 127, 128, 131, 1023, 1024, 1025, 4096, 1 << 20, 0x7FFFFFFF)
    boundary_ms = (1, 2, 63, 64, 65, 66, 1024, 1025, 1 << 20, 0x7FFFFFFF)
    boundary_vmax = (1, 2, 3, 64, 65, 127, 128, 192, 193, (1 << 22) - 1, 1 << 22, (1 << 22) + 1, 0xFFFFFFFF)
    guard_pairs = ((100, 80), (100, 100), (74, 50), (1, 1), (100, 120), (150, 90), (10000, 10000))

    for u in boundary_us[:10]:
        for m_row in boundary_ms[:6]:
            for vmax in boundary_vmax[:6]:
                sg, ag = guard_pairs[(u + m_row + vmax) % len(guard_pairs)]
                emax = min(m_row, u) * max(vmax - 1, 0)
                vectors.append((u, m_row, vmax, emax, 1, sg, ag))

    # 2. Fill up to 10,000 stratified random vectors across all powers of two & guard percentages
    tile_heights = (1, 2, 4, 8, 16, 32, 64)
    while len(vectors) < 10_000:
        th = int(tile_heights[int(rng.integers(0, len(tile_heights)))])
        th_sh = (th - 1).bit_length()
        max_cut_span = 0x7FFFFFFF >> th_sh
        u_bits = int(rng.integers(0, 31 - th_sh + 1))
        cut_span = int(rng.integers(1, max(2, min(max_cut_span, (1 << u_bits) + 3))))

        m_bits = int(rng.integers(0, 31))
        m_row = int(rng.integers(1, max(2, min(0x7FFFFFFF, (1 << m_bits) + 3))))

        v_bits = int(rng.integers(0, 33))
        vmax = 0xFFFFFFFF if v_bits == 32 else int(rng.integers(1, max(2, min(0xFFFFFFFF, (1 << v_bits) + 3))))

        max_possible_e = min(cut_span << th_sh, m_row) * max(vmax - 1, 0)
        if max_possible_e == 0 or int(rng.integers(0, 5)) == 0:
            emax = 0
        elif int(rng.integers(0, 4)) == 0:
            emax = max_possible_e
        else:
            e_bits = int(rng.integers(0, max(1, max_possible_e.bit_length() + 1)))
            emax = int(rng.integers(0, min(max_possible_e, (1 << e_bits)) + 1))

        g_mode = int(rng.integers(0, 5))
        if g_mode < 3:
            sg, ag = guard_pairs[g_mode]
        else:
            sg = int(rng.integers(1, 10001))
            ag = int(rng.integers(1, 10001))

        vectors.append((cut_span, m_row, vmax, emax, th, sg, ag))

    assert len(vectors) == 10_000

    wm_c = ctypes.c_uint8(0)
    wl_c = ctypes.c_uint8(0)
    pmax_c = ctypes.c_uint64(0)
    vmax_c = ctypes.c_uint64(0)

    mismatches = 0
    for idx, (cut_span, m_row, vmax, emax, th, sg, ag) in enumerate(vectors):
        wm_py, wl_py = compute_widths(
            [0, cut_span],
            max_grid_row_nnz=m_row,
            max_value=vmax,
            max_grid_row_excess=emax,
            tile_height=th,
            sef_guard_pct=sg,
            absef_guard_pct=ag,
        )
        u_eff = cut_span * th
        lib.cbmc_compute_widths_ref(
            u_eff,
            m_row,
            vmax,
            emax,
            sg,
            ag,
            ctypes.byref(wm_c),
            ctypes.byref(wl_c),
            ctypes.byref(pmax_c),
            ctypes.byref(vmax_c),
        )
        if int(wm_py[0]) != int(wm_c.value) or int(wl_py[0]) != int(wl_c.value):
            mismatches += 1
            raise AssertionError(
                f"Vector #{idx} mismatch for (cut_span={cut_span}, th={th}, U={u_eff}, "
                f"m_row={m_row}, vmax={vmax}, emax={emax}, sg={sg}, ag={ag}): "
                f"py=({int(wm_py[0])}, {int(wl_py[0])}) vs c=({int(wm_c.value)}, {int(wl_c.value)})"
            )

    assert mismatches == 0
