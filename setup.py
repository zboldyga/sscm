"""Build configuration for cscm's C11 extension modules (src/cscm/_core).

Always builds `cscm._cscm` (portable C11; includes baseline ARM64 NEON on aarch64/arm64).
On x86-64, also builds `cscm._cscm_v3` (AVX2 + BMI1/BMI2 + POPCNT + LZCNT) and `cscm._cscm_v4`
(AVX-512F/BW/VL/DQ), selected at import time via CPUID + OS XGETBV checks.

Uses Python's Stable ABI (`Py_LIMITED_API = 0x030B0000`, one `abi3` wheel per platform for Python >= 3.11),
except on free-threaded Python builds (`Py_GIL_DISABLED`), where `Py_MOD_GIL_NOT_USED` is enabled instead.
"""

from __future__ import annotations

import os
import sysconfig

from setuptools import Extension, setup
from setuptools.command.build_ext import build_ext

FREE_THREADED = bool(sysconfig.get_config_var("Py_GIL_DISABLED"))
ARCH = sysconfig.get_platform().rsplit("-", 1)[-1].lower()
X86_64 = ARCH in ("x86_64", "amd64")

# -ffp-contract=off / /fp:precise disables implicit FMA contraction so portable, AVX2, AVX-512, and ARM64 NEON
# round identically across ISAs and operating systems.
unix_args = ["-O3", "-std=gnu11", "-pthread", "-fvisibility=hidden", "-ffp-contract=off"]
unix_v3 = ["-mavx2", "-mbmi", "-mbmi2", "-mfma", "-mlzcnt", "-mpopcnt", "-mmovbe", "-mf16c"]
unix_v4 = [*unix_v3, "-mavx512f", "-mavx512bw", "-mavx512dq", "-mavx512vl"]

msvc_args = ["/O2", "/std:c17", "/fp:precise", "/W3", "/wd4146", "/wd4244", "/wd4267"]
msvc_v3 = ["/arch:AVX2"]
msvc_v4 = ["/arch:AVX512"]

clang_cl_args = ["/O2", "/std:c17", "/clang:-ffp-contract=off", "-Wno-unused-function"]
clang_cl_v3 = ["/arch:AVX2", *unix_v3, "-mprefer-vector-width=128"]
clang_cl_v4 = ["/arch:AVX512", *unix_v4, "-mprefer-vector-width=256"]


class BuildExt(build_ext):
    """Selects per-compiler flags across GCC, Clang, MSVC, and clang-cl."""

    def build_extensions(self):
        msvc = self.compiler.compiler_type == "msvc"
        clang_cl = False
        if msvc:
            if not self.compiler.initialized:
                self.compiler.initialize()
            cc = os.environ.get("CSCM_CC")
            if cc:
                self.compiler.cc = cc
            clang_cl = "clang" in os.path.basename(self.compiler.cc).lower()
        extra = os.environ.get("CSCM_CFLAGS", "").split()
        for ext in self.extensions:
            v3 = ext.name.endswith("_v3")
            v4 = ext.name.endswith("_v4")
            if clang_cl:
                isa = clang_cl_v4 if v4 else (clang_cl_v3 if v3 else [])
                ext.extra_compile_args = clang_cl_args + isa + extra
            elif msvc:
                isa = msvc_v4 if v4 else (msvc_v3 if v3 else [])
                ext.extra_compile_args = msvc_args + isa + extra
            else:
                isa = unix_v4 if v4 else (unix_v3 if v3 else [])
                ext.extra_compile_args = unix_args + isa + extra
                ext.extra_link_args = ["-pthread"]
                ext.libraries = ["m"]
        super().build_extensions()


CORE_HEADERS = (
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
    "ops_wilcoxon.h",
    "pool.h",
    "port.h",
    "val_eval.h",
    "validate.c",
    "xxhash64.h",
)


def make_ext(name: str, sources: list[str], extra_macros: list[tuple[str, str]] | None = None) -> Extension:
    core = "src/cscm/_core"
    macros = list(extra_macros or [])
    if not FREE_THREADED:
        macros.append(("Py_LIMITED_API", "0x030B0000"))
    return Extension(
        f"cscm.{name}",
        sources=[f"{core}/{s}" for s in sources],
        depends=[f"{core}/{h}" for h in CORE_HEADERS],
        define_macros=macros,
        py_limited_api=not FREE_THREADED,
    )


ext_modules = [make_ext("_cscm", ["cscm_portable.c"])]
if X86_64:
    ext_modules.append(make_ext("_cscm_v3", ["cscm_v3.c"], [("CSCM_BUILD_V3", "1")]))
    ext_modules.append(make_ext("_cscm_v4", ["cscm_v4.c"], [("CSCM_BUILD_V4", "1")]))

options = {} if FREE_THREADED else {"bdist_wheel": {"py_limited_api": "cp311"}}
setup(ext_modules=ext_modules, cmdclass={"build_ext": BuildExt}, options=options)
