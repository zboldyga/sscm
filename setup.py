"""Build configuration for sscm's C11 extension modules (src/sscm/_core).

Always builds `sscm._sscm` (portable C11; includes baseline ARM64 NEON on aarch64/arm64).
On x86-64, also builds `sscm._sscm_avx2` (AVX2 + BMI1/BMI2 + POPCNT + LZCNT) and `sscm._sscm_avx512`
(AVX-512F/BW/VL/DQ / AVX10.1-512), selected at import time via CPUID + OS XGETBV checks.
On Linux aarch64, conditionally builds `sscm._sscm_sve` (ARM64 SVE / SVE2) when the C compiler
cleanly supports `<arm_sve.h>`, selected at import time via `getauxval(AT_HWCAP) & HWCAP_SVE`.

Uses Python's Stable ABI (`Py_LIMITED_API = 0x030B0000`, one `abi3` wheel per platform for Python >= 3.11),
except on free-threaded Python builds (`Py_GIL_DISABLED`), where `Py_MOD_GIL_NOT_USED` is enabled instead.
"""

from __future__ import annotations

import os
import platform
import shlex
import shutil
import subprocess
import sys
import sysconfig
import tempfile
from pathlib import Path

from setuptools import Extension, setup
from setuptools.command.build_ext import build_ext


def _detect_target_archs() -> tuple[set[str], bool]:
    """Return `(target_archs, is_macos_multiarch_x86)` respecting `ARCHFLAGS` and macOS `universal2`."""
    archflags = os.environ.get("ARCHFLAGS", "").strip()
    if archflags:
        tokens = shlex.split(archflags)
        archs = {tokens[i + 1].lower() for i, tok in enumerate(tokens) if tok == "-arch" and i + 1 < len(tokens)}
        if archs:
            has_x86 = bool(archs & {"x86_64", "amd64"})
            has_arm = bool(archs & {"arm64", "aarch64"})
            return archs, (sys.platform == "darwin" and has_x86 and has_arm)
    plat_arch = sysconfig.get_platform().rsplit("-", 1)[-1].lower()
    if plat_arch == "universal2":
        mach = platform.machine().lower()
        return ({mach} if mach else {"arm64"}), False
    return {plat_arch}, False


FREE_THREADED = bool(sysconfig.get_config_var("Py_GIL_DISABLED"))
TARGET_ARCHS, MACOS_UNIVERSAL_MULTIARCH = _detect_target_archs()
X86_64 = bool(TARGET_ARCHS & {"x86_64", "amd64"})
LINUX_AARCH64 = sys.platform.startswith("linux") and bool(TARGET_ARCHS & {"aarch64", "arm64"})

# -ffp-contract=off / /fp:precise disables implicit FMA contraction so portable, AVX2, AVX-512, NEON, and SVE
# round identically across ISAs and operating systems.
unix_args = ["-O3", "-std=gnu11", "-pthread", "-fvisibility=hidden", "-ffp-contract=off"]
unix_avx2 = ["-mavx2", "-mbmi", "-mbmi2", "-mfma", "-mlzcnt", "-mpopcnt", "-mmovbe", "-mf16c"]
unix_avx512 = [*unix_avx2, "-mavx512f", "-mavx512bw", "-mavx512dq", "-mavx512vl"]

msvc_args = ["/O2", "/std:c17", "/fp:precise", "/W3", "/wd4146", "/wd4244", "/wd4267"]
msvc_avx2 = ["/arch:AVX2"]
msvc_avx512 = ["/arch:AVX512"]

clang_cl_args = ["/O2", "/std:c17", "/clang:-ffp-contract=off", "-Wno-unused-function"]
clang_cl_avx2 = ["/arch:AVX2", *unix_avx2]
clang_cl_avx512 = ["/arch:AVX512", *unix_avx512]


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
            avx2 = ext.name.endswith("_avx2")
            avx512 = ext.name.endswith("_avx512")
            sve = ext.name.endswith("_sve")
            if clang_cl:
                isa = clang_cl_avx512 if avx512 else (clang_cl_avx2 if avx2 else [])
                ext.extra_compile_args = clang_cl_args + isa + extra
            elif msvc:
                isa = msvc_avx512 if avx512 else (msvc_avx2 if avx2 else [])
                ext.extra_compile_args = msvc_args + isa + extra
            else:
                raw_isa = (
                    unix_avx512
                    if avx512
                    else (unix_avx2 if avx2 else ((UNIX_SVE or ["-march=armv8.2-a+sve"]) if sve else []))
                )
                if MACOS_UNIVERSAL_MULTIARCH and (avx2 or avx512):
                    isa = [arg for flag in raw_isa for arg in ("-Xarch_x86_64", flag)]
                else:
                    isa = raw_isa
                ext.extra_compile_args = unix_args + isa + extra
                ext.extra_link_args = ["-pthread"]
                ext.libraries = ["m"]
        super().build_extensions()


_CORE_DIR = Path(__file__).resolve().parent / "src" / "sscm" / "_core"
CORE_HEADERS = tuple(
    sorted(
        p.name
        for p in _CORE_DIR.iterdir()
        if p.is_file() and (p.suffix == ".h" or (p.suffix == ".c" and not p.name.startswith("sscm_")))
    )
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
    ext_modules.append(make_ext("_sscm_avx2", ["sscm_avx2.c"], [("SSCM_BUILD_AVX2", "1")]))
    ext_modules.append(make_ext("_sscm_avx512", ["sscm_avx512.c"], [("SSCM_BUILD_AVX512", "1")]))
elif UNIX_SVE is not None:
    ext_modules.append(make_ext("_sscm_sve", ["sscm_sve.c"], [("SSCM_BUILD_SVE", "1")]))

options = {} if FREE_THREADED else {"bdist_wheel": {"py_limited_api": "cp311"}}
setup(ext_modules=ext_modules, cmdclass={"build_ext": BuildExt}, options=options)
