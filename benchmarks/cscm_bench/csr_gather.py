"""On-the-fly compiled C11 multi-threaded CSR row gather helper (`csr-gather` companion baseline)."""

from __future__ import annotations

import ctypes
import hashlib
import os
import platform
import shutil
import subprocess
import tempfile
from pathlib import Path

import numpy as np
import scipy.sparse as sp

_LIB: ctypes.CDLL | None = None
_LIB_TRIED = False


def _compile_or_load_lib() -> ctypes.CDLL | None:
    global _LIB, _LIB_TRIED
    if _LIB_TRIED:
        return _LIB
    _LIB_TRIED = True

    here = Path(__file__).resolve().parent
    c_src = here / "_csr_gather.c"
    if not c_src.is_file():
        return None

    sys_name = platform.system()
    if sys_name == "Windows":
        cc = (
            os.environ.get("CC")
            or shutil.which("clang-cl")
            or shutil.which("cl")
            or shutil.which("clang")
            or shutil.which("gcc")
        )
        ext = ".dll"
    elif sys_name == "Darwin":
        cc = os.environ.get("CC") or shutil.which("cc") or shutil.which("clang") or shutil.which("gcc")
        ext = ".dylib"
    else:
        cc = os.environ.get("CC") or shutil.which("cc") or shutil.which("clang") or shutil.which("gcc")
        ext = ".so"
    if not cc:
        return None

    src_hash = hashlib.sha256(c_src.read_bytes()).hexdigest()[:12]
    plat = f"{sys_name.lower()}_{platform.machine().lower()}"
    uid = getattr(os, "getuid", lambda: 0)()
    cache_dir = Path(tempfile.gettempdir()) / f"cscm_bench_c_ext_{uid}"
    cache_dir.mkdir(parents=True, exist_ok=True)
    so_path = cache_dir / f"_csr_gather_{plat}_{src_hash}{ext}"

    if not so_path.is_file():
        try:
            with tempfile.TemporaryDirectory(dir=cache_dir) as build_dir:
                bdir = Path(build_dir)
                tmp_so = bdir / f"out{ext}"
                cc_stem = Path(cc).stem.lower()
                if sys_name == "Windows" and cc_stem in ("cl", "clang-cl"):
                    cmd = [
                        cc,
                        "/nologo",
                        "/O2",
                        "/std:c17",
                        "/LD",
                        str(c_src),
                        f"/Fo:{bdir / '_csr_gather.obj'}",
                        f"/Fe:{tmp_so}",
                    ]
                elif sys_name == "Windows":
                    cmd = [cc, "-O3", "-std=c11", "-shared", str(c_src), "-o", str(tmp_so)]
                elif sys_name == "Darwin":
                    cmd = [cc, "-O3", "-dynamiclib", "-fPIC", "-pthread", str(c_src), "-o", str(tmp_so)]
                else:
                    cmd = [cc, "-O3", "-shared", "-fPIC", "-pthread", str(c_src), "-o", str(tmp_so)]
                subprocess.run(
                    cmd,
                    cwd=bdir,
                    check=True,
                    stdout=subprocess.PIPE,
                    stderr=subprocess.PIPE,
                )
                os.replace(tmp_so, so_path)
        except Exception:
            return None

    try:
        lib = ctypes.CDLL(str(so_path))
        lib.cscm_bench_csr_count.argtypes = [
            ctypes.c_void_p,
            ctypes.c_int,
            ctypes.c_void_p,
            ctypes.c_int,
            ctypes.c_void_p,
            ctypes.c_int64,
            ctypes.c_void_p,
            ctypes.c_int,
            ctypes.c_void_p,
        ]
        lib.cscm_bench_csr_count.restype = ctypes.c_int64

        lib.cscm_bench_csr_scatter.argtypes = [
            ctypes.c_void_p,
            ctypes.c_int,
            ctypes.c_void_p,
            ctypes.c_int,
            ctypes.c_void_p,
            ctypes.c_int,
            ctypes.c_void_p,
            ctypes.c_int64,
            ctypes.c_void_p,
            ctypes.c_void_p,
            ctypes.c_int,
            ctypes.c_void_p,
            ctypes.c_void_p,
            ctypes.c_void_p,
        ]
        lib.cscm_bench_csr_scatter.restype = None
        _LIB = lib
    except Exception:
        _LIB = None
    return _LIB


def build_col_map(n_cols: int, cols: np.ndarray | None) -> np.ndarray | None:
    """Build `int32[n_cols]` lookup table mapping global column `j` to `[0, len(cols))` (or `-1`)."""
    if cols is None:
        return None
    cols_i64 = np.asarray(cols, dtype=np.int64)
    if len(cols_i64) == n_cols and np.array_equal(cols_i64, np.arange(n_cols, dtype=np.int64)):
        return None
    cmap = np.full(n_cols, -1, dtype=np.int32)
    cmap[cols_i64] = np.arange(len(cols_i64), dtype=np.int32)
    return cmap


def gather_csr_rows(
    csr: sp.csr_matrix,
    rows: np.ndarray,
    *,
    cols: np.ndarray | None = None,
    col_map: np.ndarray | None = None,
    threads: int = 1,
) -> sp.csr_matrix:
    """Gather `rows` (and optional sorted `cols`) from `csr` using the compiled C11 pthread kernel."""
    r_arr = np.ascontiguousarray(rows, dtype=np.int64)
    n_sel = len(r_arr)
    n_cols_out = int(csr.shape[1]) if cols is None else int(len(cols))

    if col_map is None and cols is not None:
        col_map = build_col_map(int(csr.shape[1]), cols)

    lib = _compile_or_load_lib()
    dat = np.ascontiguousarray(csr.data)
    elem_bytes = int(dat.dtype.itemsize)
    if lib is None or elem_bytes not in (4, 8):
        sub = csr[r_arr]
        if cols is not None:
            sub = sub[:, cols]
        return sub

    ip = csr.indptr
    ip_c = np.ascontiguousarray(ip) if ip.dtype in (np.int32, np.int64) else np.ascontiguousarray(ip, dtype=np.int64)
    ip_i64 = 1 if ip_c.dtype == np.int64 else 0

    idx = csr.indices
    idx_c = np.ascontiguousarray(idx) if idx.dtype in (np.int32, np.int64) else np.ascontiguousarray(idx, dtype=np.int64)
    idx_i64 = 1 if idx_c.dtype == np.int64 else 0

    out_ip = np.empty(n_sel + 1, dtype=np.int64)
    cmap_ptr = col_map.ctypes.data_as(ctypes.c_void_p) if col_map is not None else ctypes.c_void_p(0)

    total_nnz = int(
        lib.cscm_bench_csr_count(
            ip_c.ctypes.data_as(ctypes.c_void_p),
            ip_i64,
            idx_c.ctypes.data_as(ctypes.c_void_p),
            idx_i64,
            r_arr.ctypes.data_as(ctypes.c_void_p),
            n_sel,
            cmap_ptr,
            int(threads),
            out_ip.ctypes.data_as(ctypes.c_void_p),
        )
    )

    out_idx = np.empty(total_nnz, dtype=np.int32)
    out_dat = np.empty(total_nnz, dtype=dat.dtype)
    if total_nnz > 0:
        lib.cscm_bench_csr_scatter(
            ip_c.ctypes.data_as(ctypes.c_void_p),
            ip_i64,
            idx_c.ctypes.data_as(ctypes.c_void_p),
            idx_i64,
            dat.ctypes.data_as(ctypes.c_void_p),
            elem_bytes,
            r_arr.ctypes.data_as(ctypes.c_void_p),
            n_sel,
            cmap_ptr,
            ctypes.c_void_p(0),
            int(threads),
            out_ip.ctypes.data_as(ctypes.c_void_p),
            out_idx.ctypes.data_as(ctypes.c_void_p),
            out_dat.ctypes.data_as(ctypes.c_void_p),
        )
    if total_nnz < 0x7FFFFFFF:
        out_ip_use = out_ip.astype(np.int32)
    else:
        out_ip_use = out_ip
    return sp.csr_matrix((out_dat, out_idx, out_ip_use), shape=(n_sel, n_cols_out), copy=False)


def has_compiled_csr_gather() -> bool:
    """Return `True` if the C11 pthread `_csr_gather` shared library compiled and loaded cleanly."""
    return _compile_or_load_lib() is not None
