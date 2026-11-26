"""Build configuration for sscm's C11 extension modules (src/sscm/_core).

Always builds `sscm._sscm` (portable C11; includes baseline ARM64 NEON on aarch64/arm64).
On x86-64, also builds `sscm._sscm_v3` (AVX2 + BMI1/BMI2 + POPCNT + LZCNT) and `sscm._sscm_v4`
(AVX-512F/BW/VL/DQ / AVX10.1-512), selected at import time via CPUID + OS XGETBV checks.
On Linux aarch64, conditionally builds `sscm._sscm_sve` (ARM64 SVE / SVE2) when the C compiler
cleanly supports `<arm_sve.h>`, selected at import time via `getauxval(AT_HWCAP) & HWCAP_SVE`.

Uses Python's Stable ABI (`Py_LIMITED_API = 0x030B0000`, one `abi3` wheel per platform for Python >= 3.11),
except on free-threaded Python builds (`Py_GIL_DISABLED`), where `Py_MOD_GIL_NOT_USED` is enabled instead.
"""

from __future__ import annotations

import os
import shlex
import shutil
import subprocess
import sys
import sysconfig
import tempfile
from pathlib import Path

from setuptools import Extension, setup
from setuptools.command.build_ext import build_ext

FREE_THREADED = bool(sysconfig.get_config_var("Py_GIL_DISABLED"))
ARCH = sysconfig.get_platform().rsplit("-", 1)[-1].lower()
X86_64 = ARCH in ("x86_64", "amd64")
LINUX_AARCH64 = sys.platform.startswith("linux") and ARCH in ("aarch64", "arm64")

# -ffp-contract=off / /fp:precise disables implicit FMA contraction so portable, AVX2, AVX-512, NEON, and SVE
# round identically across ISAs and operating systems.
unix_args = ["-O3", "-std=gnu11", "-pthread", "-fvisibility=hidden", "-ffp-contract=off"]
unix_v3 = ["-mavx2", "-mbmi", "-mbmi2", "-mfma", "-mlzcnt", "-mpopcnt", "-mmovbe", "-mf16c"]
unix_v4 = [*unix_v3, "-mavx512f", "-mavx512bw", "-mavx512dq", "-mavx512vl"]

msvc_args = ["/O2", "/std:c17", "/fp:precise", "/W3", "/wd4146", "/wd4244", "/wd4267"]
msvc_v3 = ["/arch:AVX2"]
msvc_v4 = ["/arch:AVX512"]

clang_cl_args = ["/O2", "/std:c17", "/clang:-ffp-contract=off", "-Wno-unused-function"]
clang_cl_v3 = ["/arch:AVX2", *unix_v3]
clang_cl_v4 = ["/arch:AVX512", *unix_v4]


def _probe_linux_sve_flags() -> list[str] | None:
    """Probe `<arm_sve.h>` compiler support on Linux aarch64 without breaking older toolchains."""
    if not LINUX_AARCH64:
        return None
    cc_raw = os.environ.get("SSCM_CC") or os.environ.get("CC") or sysconfig.get_config_var("CC") or "cc"
    cc_cmd = shlex.split(cc_raw)
    if not cc_cmd or shutil.which(cc_cmd[0]) is None:
        for cand in ("cc", "gcc", "clang"):
            if shutil.which(cand):
                cc_cmd = [cand]
                break
        else:
            return None

    sve_probe = (
        "#include <stdint.h>\n"
        "#include <arm_sve.h>\n"
        "uint32_t probe_sve(const uint32_t *p) {\n"
        "    svbool_t pg = svwhilelt_b32_u32(0u, (uint32_t)svcntw());\n"
        "    svuint32_t v = svcompact_u32(pg, svld1_u32(pg, p));\n"
        "    return svlasta_u32(pg, v);\n"
        "}\n"
    )
    sve2_probe = (
        "#include <stdint.h>\n"
        "#include <arm_sve.h>\n"
        "uint64_t probe_sve2(uint64_t a, uint64_t b) {\n"
        "    return svlasta_u64(svptrue_b64(), svbdep_u64(svdup_n_u64(a), svdup_n_u64(b)));\n"
        "}\n"
    )
    with tempfile.TemporaryDirectory(prefix="sscm_sve_probe_") as td:
        src_p = Path(td) / "probe.c"
        obj_p = Path(td) / "probe.o"
        if os.environ.get("SSCM_SVE2_BITPERM", "").strip() == "1":
            src_p.write_text(sve_probe + sve2_probe, encoding="utf-8")
            try:
                subprocess.run(
                    [*cc_cmd, "-O2", "-std=gnu11", "-march=armv8.2-a+sve+sve2-bitperm", "-c", str(src_p), "-o", str(obj_p)],
                    check=True,
                    stdout=subprocess.DEVNULL,
                    stderr=subprocess.DEVNULL,
                )
                return ["-march=armv8.2-a+sve+sve2-bitperm"]
            except Exception:
                pass
        src_p.write_text(sve_probe, encoding="utf-8")
        try:
            subprocess.run(
                [*cc_cmd, "-O2", "-std=gnu11", "-march=armv8.2-a+sve", "-c", str(src_p), "-o", str(obj_p)],
                check=True,
                stdout=subprocess.DEVNULL,
                stderr=subprocess.DEVNULL,
            )
            return ["-march=armv8.2-a+sve"]
        except Exception:
            return None


UNIX_SVE = _probe_linux_sve_flags()


class BuildExt(build_ext):
    """Selects per-compiler flags across GCC, Clang, MSVC, and clang-cl."""

    def build_extensions(self):
        msvc = self.compiler.compiler_type == "msvc"
        clang_cl = False
        if msvc:
            if not self.compiler.initialized:
                self.compiler.initialize()
            cc = os.environ.get("SSCM_CC")
            if cc:
                self.compiler.cc = shutil.which(cc) or cc
            clang_cl = "clang" in os.path.basename(self.compiler.cc).lower()
        extra = os.environ.get("SSCM_CFLAGS", "").split()
        for ext in self.extensions:
            v3 = ext.name.endswith("_v3")
            v4 = ext.name.endswith("_v4")
            sve = ext.name.endswith("_sve")
            if clang_cl:
                isa = clang_cl_v4 if v4 else (clang_cl_v3 if v3 else [])
                ext.extra_compile_args = clang_cl_args + isa + extra
            elif msvc:
                isa = msvc_v4 if v4 else (msvc_v3 if v3 else [])
                ext.extra_compile_args = msvc_args + isa + extra
            else:
                isa = unix_v4 if v4 else (unix_v3 if v3 else ((UNIX_SVE or ["-march=armv8.2-a+sve"]) if sve else []))
                ext.extra_compile_args = unix_args + isa + extra
                ext.extra_link_args = ["-pthread"]
                ext.libraries = ["m"]
        super().build_extensions()


CORE_HEADERS = (
    "aux_codec.h",
    "bitio.h",
    "decode.h",
    "encode.c",
    "format.h",
    "module.c",
    "ops_convert.h",
    "ops_impl.h",
    "ops_reduce.h",
    "ops_spmm.h",
    "ops_spmm_tmpl.h",
    "ops_row_tiles.h",
    "ops_wilcoxon.h",
    "pool.h",
    "port.h",
    "svec.h",
    "val_eval.h",
    "validate.c",
    "vmath.h",
    "xxhash64.h",
)


def make_ext(name: str, sources: list[str], extra_macros: list[tuple[str, str]] | None = None) -> Extension:
    core = "src/sscm/_core"
    macros = list(extra_macros or [])
    if not FREE_THREADED:
        macros.append(("Py_LIMITED_API", "0x030B0000"))
    return Extension(
        f"sscm.{name}",
        sources=[f"{core}/{s}" for s in sources],
        depends=[f"{core}/{h}" for h in CORE_HEADERS],
        define_macros=macros,
        py_limited_api=not FREE_THREADED,
    )


ext_modules = [make_ext("_sscm", ["sscm_portable.c"])]
if X86_64:
    ext_modules.append(make_ext("_sscm_v3", ["sscm_v3.c"], [("SSCM_BUILD_V3", "1")]))
    ext_modules.append(make_ext("_sscm_v4", ["sscm_v4.c"], [("SSCM_BUILD_V4", "1")]))
elif UNIX_SVE is not None:
    ext_modules.append(make_ext("_sscm_sve", ["sscm_sve.c"], [("SSCM_BUILD_SVE", "1")]))

options = {} if FREE_THREADED else {"bdist_wheel": {"py_limited_api": "cp311"}}
setup(ext_modules=ext_modules, cmdclass={"build_ext": BuildExt}, options=options)
