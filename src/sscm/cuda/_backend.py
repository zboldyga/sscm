"""CUDA execution backends for `sscm`: CuPy NVRTC (with persistent on-disk CUBIN cache) & C++20 CPU warp emulator.

- `CupyBackend(device_id=0)`:
  - Compiles `kernels.cu` via `cupy.cuda.compiler.compile_using_nvrtc` into a device-architecture `.cubin`
    and caches it atomically under `~/.cache/sscm/cubin/` (falling back to `/tmp` when `~/.cache` is read-only).
  - Subsequent Python processes load the precompiled `.cubin` in `< 2 ms` with zero NVRTC overhead.
  - Enforces device-context activation (`with cp.cuda.Device(self.device_id):`), pointer device checks,
    caller CUDA stream propagation, and synchronous/checked error code inspection (`SSCM_GPU_ERR_*`).
- `EmuBackend()`:
  - Compiles `emu.h` + `kernels.cu` into a shared library via `clang++` / `g++` (`-std=c++20`) so every
    CUDA kernel executes deterministically on CPU threads for unit, property, and sanitizer tests without a GPU.
"""

from __future__ import annotations

import contextlib
import ctypes
import hashlib
import os
import platform
import shutil
import subprocess
import tempfile
import uuid
from pathlib import Path
from typing import Any

import numpy as np

from .._lib import CorruptFormatError

HERE = Path(__file__).resolve().parent

_BASE_BATCH_17 = "pQppppppiipippppp"

SIG: dict[str, str] = {
    "sscm_dense_4w_f32": _BASE_BATCH_17 + "pqp",
    "sscm_dense_8w_f32": _BASE_BATCH_17 + "pqp",
    "sscm_dense_4w_f64": _BASE_BATCH_17 + "pqp",
    "sscm_dense_8w_f64": _BASE_BATCH_17 + "pqp",
    "sscm_csr_4w_f32": "pQppppppiipipppppp",
    "sscm_csr_8w_f32": "pQppppppiipipppppp",
    "sscm_csr_4w_f64": "pQppppppiipipppppp",
    "sscm_csr_8w_f64": "pQppppppiipipppppp",
    "sscm_tok_4w_f32": "pQppppppiipippppppp",
    "sscm_tok_8w_f32": "pQppppppiipippppppp",
    "sscm_max_tok": "pipiipp",
    "sscm_pack_csr_tokens_4w": "pppiiippp",
    "sscm_csr_sub_count_4w": _BASE_BATCH_17 + "ipp",
    "sscm_csr_sub_fill_4w_f32": _BASE_BATCH_17 + "ipppp",
    "sscm_csr_sub_fill_4w_f64": _BASE_BATCH_17 + "ipppp",
    "sscm_spmm_4w_f32": _BASE_BATCH_17 + "pipp",
    "sscm_spmm_4w_f64": _BASE_BATCH_17 + "pipp",
    "sscm_rspmm_4w_f64": _BASE_BATCH_17 + "pipp",
    "sscm_reduce_4w": _BASE_BATCH_17 + "ippppppp",
    "sscm_add_group_offset_f32": "piqpipp",
    "sscm_add_group_offset_f64": "piqpipp",
}

_SCALAR_NP = {
    "i": np.int32,
    "q": np.int64,
    "Q": np.uint64,
}


def _resolve_cache_dir(subdir: str) -> Path:
    explicit = os.environ.get("SSCM_CACHE_DIR", "").strip()
    candidates: list[Path] = []
    if explicit:
        candidates.append(Path(explicit) / subdir)
    xdg = os.environ.get("XDG_CACHE_HOME", "").strip()
    if xdg:
        candidates.append(Path(xdg) / "sscm" / subdir)
    candidates.append(Path.home() / ".cache" / "sscm" / subdir)
    uid = getattr(os, "getuid", lambda: 0)()
    candidates.append(Path(tempfile.gettempdir()) / f"sscm_cache_{uid}" / subdir)

    for cand in candidates:
        try:
            cand.mkdir(parents=True, exist_ok=True)
            probe = cand / f".probe_{uuid.uuid4().hex}"
            probe.write_bytes(b"ok")
            probe.unlink(missing_ok=True)
            return cand
        except OSError:
            continue
    raise RuntimeError(f"Unable to create writable cache directory for sscm ({subdir})")


def kernel_source() -> str:
    return (HERE / "kernels.cu").read_text(encoding="utf-8")


def pack_gpu_pipe_bytes(
    *,
    op_codes: tuple[int, ...] | list[int] = (),
    op_args: tuple[float, ...] | list[float] = (),
    op_args2: tuple[float, ...] | list[float] = (),
    op_vec_ptrs: tuple[int, ...] | list[int] = (),
    op_vec_code_ptrs: tuple[int, ...] | list[int] = (),
    op_vec_kinds: tuple[int, ...] | list[int] = (),
    op_vec_row_offs: tuple[int, ...] | list[int] = (),
    op_vec_row_idxs: tuple[int, ...] | list[int] = (),
    r_post_ptr: int = 0,
    r_post_code_ptr: int = 0,
    r_post_kind: int = 0,
    r_post_row_off: int = 0,
    r_post_row_idx: int = 0,
    c_post_ptr: int = 0,
    eval_mode: int = 0,
    vt: int = 0,
    per_slot_row: bool = False,
) -> np.ndarray:
    """Pack a 1760-byte `SSCMGpuPipe` struct (`SSCM_MAX_OPS = 32`) into a `uint8[1760]` NumPy buffer."""
    nops = len(op_codes)
    if nops > 32:
        raise ValueError(f"SSCMGpuPipe supports at most 32 Layer-1 ops, got {nops}")
    buf = bytearray(1760)
    f64_view = np.frombuffer(buf, dtype=np.float64, count=64, offset=0)
    u64_view = np.frombuffer(buf, dtype=np.uint64, count=34, offset=512)
    i32_view = np.frombuffer(buf, dtype=np.int32, count=36, offset=784)
    u64_codes = np.frombuffer(buf, dtype=np.uint64, count=33, offset=928)
    u8_kinds = np.frombuffer(buf, dtype=np.uint8, count=33, offset=1192)
    i64_roffs = np.frombuffer(buf, dtype=np.int64, count=33, offset=1232)
    u64_ridxs = np.frombuffer(buf, dtype=np.uint64, count=33, offset=1496)

    for i in range(nops):
        f64_view[i] = float(op_args[i])
        f64_view[32 + i] = float(op_args2[i])
        u64_view[i] = int(op_vec_ptrs[i])
        i32_view[i] = int(op_codes[i])
        if i < len(op_vec_code_ptrs):
            u64_codes[i] = int(op_vec_code_ptrs[i])
        if i < len(op_vec_kinds):
            u8_kinds[i] = int(op_vec_kinds[i])
        if i < len(op_vec_row_offs):
            i64_roffs[i] = int(op_vec_row_offs[i])
        if i < len(op_vec_row_idxs):
            u64_ridxs[i] = int(op_vec_row_idxs[i])

    u64_view[32] = int(r_post_ptr)
    u64_view[33] = int(c_post_ptr)
    i32_view[32] = int(nops)
    i32_view[33] = int(eval_mode)
    i32_view[34] = int(vt)
    i32_view[35] = 1 if per_slot_row else 0
    u64_codes[32] = int(r_post_code_ptr)
    u8_kinds[32] = int(r_post_kind)
    i64_roffs[32] = int(r_post_row_off)
    u64_ridxs[32] = int(r_post_row_idx)
    return np.frombuffer(bytes(buf), dtype=np.uint8).copy()


def raise_if_kernel_error(err_code: int) -> None:
    if err_code == 0:
        return
    if err_code == 1:
        raise IndexError("Row index out of bounds in SSCM GPU kernel")
    raise CorruptFormatError(f"Corrupt SSCM bitstream detected in GPU kernel (code={err_code})")


def wrap_cuda_stream(cp: Any, stream: Any, device_id: int) -> Any:
    """Wrap an external CUDA stream (e.g. `torch.cuda.Stream`) for CuPy without deprecation warnings."""
    if hasattr(stream, "__cuda_stream__") and hasattr(cp.cuda.Stream, "from_external"):
        return cp.cuda.Stream.from_external(stream)
    if hasattr(stream, "cuda_stream"):
        return cp.cuda.ExternalStream(int(stream.cuda_stream), device_id=device_id)
    return stream


class CupyBackend:
    """Hardware CUDA / ROCm HIP backend via CuPy with NVRTC CUBIN caching on NVIDIA and HIPRTC on AMD Instinct."""

    name = "cupy"
    is_gpu = True

    def __init__(self, device_id: int = 0) -> None:
        try:
            import cupy as cp
            from cupy.cuda import compiler as cp_compiler
        except ImportError as exc:
            raise ImportError(
                "GPU support requires CuPy (`pip install sscm[cuda12]`, `sscm[cuda13]`, or ROCm CuPy)."
            ) from exc

        self.cp = cp
        self.xp = cp
        self.device_id = int(device_id)
        self.is_hip = bool(getattr(cp.cuda.runtime, "is_hip", False))

        with cp.cuda.Device(self.device_id) as dev:
            props = cp.cuda.runtime.getDeviceProperties(self.device_id)
            self.warp_size = int(props.get("warpSize", 64 if self.is_hip else 32))
            src = kernel_source()
            extra_opts = tuple(os.environ.get("SSCM_NVRTC_OPTS", "").split())

            if self.is_hip:
                raw_arch = props.get("gcnArchName", b"")
                gcn_arch = (
                    raw_arch.decode("utf-8", errors="ignore").strip("\x00").strip()
                    if isinstance(raw_arch, bytes)
                    else str(raw_arch).strip()
                )
                hip_extra = tuple(os.environ.get("SSCM_HIPRTC_OPTS", "").split())
                arch_opt = (f"--gpu-architecture={gcn_arch}",) if gcn_arch else ()
                hip_opts = ("-std=c++17", *arch_opt, *extra_opts, *hip_extra)
                self.gcn_arch = gcn_arch
                self.cubin_path = None
                self.cached_hit = False
                self.mod = cp.RawModule(code=src, options=hip_opts)
                self._fns = {k: self.mod.get_function(k) for k in SIG}
            else:
                cc = str(dev.compute_capability)
                rt_ver = int(cp.cuda.runtime.runtimeGetVersion())
                try:
                    nvrtc_mod = getattr(cp.cuda, "nvrtc", None)
                    nvrtc_ver: Any = nvrtc_mod.getVersion() if nvrtc_mod is not None else rt_ver
                except Exception:
                    nvrtc_ver = rt_ver
                opts = ("-std=c++17", *extra_opts)
                key_src = f"v2|{cc}|rt={rt_ver}|nvrtc={nvrtc_ver}|{' '.join(opts)}|{src}".encode("utf-8")
                digest = hashlib.sha256(key_src).hexdigest()[:24]

                cache_dir = _resolve_cache_dir("cubin")
                cubin_path = cache_dir / f"sscm_sm{cc}_{digest}.cubin"
                self.cached_hit = cubin_path.exists()
                if not self.cached_hit:
                    res = cp_compiler.compile_using_nvrtc(
                        src, options=opts, arch=cc, filename="sscm_kernels.cu", log_stream=None
                    )
                    cubin_bytes = res[0] if isinstance(res, tuple) else res
                    tmp_path = cache_dir / f".tmp_{uuid.uuid4().hex}.cubin"
                    try:
                        tmp_path.write_bytes(cubin_bytes)
                        os.replace(tmp_path, cubin_path)
                    finally:
                        tmp_path.unlink(missing_ok=True)

                self.cubin_path = cubin_path
                self.mod = cp.RawModule(path=str(cubin_path))
                self._fns = {k: self.mod.get_function(k) for k in SIG}

    def ptr(self, arr: Any) -> int:
        if arr is None:
            return 0
        if isinstance(arr, int | np.integer):
            return int(arr)
        if hasattr(arr, "data") and hasattr(arr.data, "ptr"):
            dev_id = getattr(getattr(arr, "device", None), "id", self.device_id)
            if int(dev_id) != self.device_id:
                raise ValueError(
                    f"Device mismatch: array is on cuda:{dev_id}, expected cuda:{self.device_id}"
                )
            return int(arr.data.ptr)
        if hasattr(arr, "data_ptr"):
            # PyTorch CUDA tensor
            if arr.is_cuda and int(arr.device.index or 0) != self.device_id:
                raise ValueError(
                    f"Device mismatch: tensor is on {arr.device}, expected cuda:{self.device_id}"
                )
            return int(arr.data_ptr())
        raise TypeError(f"Cannot extract CUDA device pointer from {type(arr)!r}")

    def launch(
        self,
        name: str,
        grid: tuple[int, ...],
        block_x: int,
        args: tuple[Any, ...] | list[Any],
        *,
        stream: Any = None,
    ) -> None:
        cp = self.cp
        sig = SIG[name]
        if len(sig) != len(args):
            raise ValueError(f"Kernel {name} expects {len(sig)} args, got {len(args)}")
        gx = max(1, int(grid[0]))
        gy = max(1, int(grid[1])) if len(grid) > 1 else 1
        if int(grid[0]) <= 0 or (len(grid) > 1 and int(grid[1]) <= 0):
            return

        conv = []
        for t, a in zip(sig, args, strict=True):
            if t == "p":
                if a is None:
                    conv.append(np.uint64(0))
                elif isinstance(a, int | np.integer):
                    conv.append(np.uint64(int(a)))
                elif hasattr(a, "data") and hasattr(a.data, "ptr"):
                    _ = self.ptr(a)
                    conv.append(a)
                elif hasattr(a, "data_ptr"):
                    conv.append(np.uint64(self.ptr(a)))
                else:
                    raise TypeError(f"Invalid pointer argument {type(a)!r} for kernel {name}")
            else:
                conv.append(_SCALAR_NP[t](a))

        fn = self._fns[name]
        with cp.cuda.Device(self.device_id):
            if stream is not None:
                ext = wrap_cuda_stream(cp, stream, self.device_id)
                with ext:
                    fn((gx, gy), (int(block_x),), tuple(conv))
            else:
                fn((gx, gy), (int(block_x),), tuple(conv))

    @contextlib.contextmanager
    def stream_context(self, stream: Any = None):
        with self.cp.cuda.Device(self.device_id):
            if stream is not None:
                ext = wrap_cuda_stream(self.cp, stream, self.device_id)
                with ext:
                    yield
            else:
                yield

    def zeros(self, shape: int | tuple[int, ...], dtype: Any) -> Any:
        with self.cp.cuda.Device(self.device_id):
            return self.cp.zeros(shape, dtype=dtype)

    def empty(self, shape: int | tuple[int, ...], dtype: Any) -> Any:
        with self.cp.cuda.Device(self.device_id):
            return self.cp.empty(shape, dtype=dtype)

    def asarray(self, arr: Any, dtype: Any = None) -> Any:
        with self.cp.cuda.Device(self.device_id):
            return self.cp.asarray(arr, dtype=dtype)

    def to_numpy(self, arr: Any) -> np.ndarray:
        return self.cp.asnumpy(arr)

    def sync(self) -> None:
        with self.cp.cuda.Device(self.device_id):
            self.cp.cuda.Device(self.device_id).synchronize()


def _resolve_emu_header(emu_header: str | os.PathLike[str] | None = None) -> Path:
    candidates: list[Path] = []
    if emu_header is not None:
        candidates.append(Path(emu_header))
    env_emu = os.environ.get("SSCM_EMU_H", "").strip()
    if env_emu:
        candidates.append(Path(env_emu))
    candidates.append(HERE / "emu.h")
    if len(HERE.parents) >= 3:
        candidates.append(HERE.parents[2] / "tests" / "emu.h")
    candidates.append(Path.cwd() / "tests" / "emu.h")
    for cand in candidates:
        if cand.is_file():
            return cand.resolve()
    raise RuntimeError(
        "EmuBackend is a development/test warp emulator and requires an in-tree sscm checkout (tests/emu.h) or SSCM_EMU_H pointing to emu.h"
    )


class EmuBackend:
    """CPU C++20 warp/wavefront-synchronous emulator backend (`emu.h` + `kernels.cu`, 32- or 64-lane)."""

    name = "emu"
    is_gpu = False
    device_id = -1

    def __init__(
        self,
        cache_dir: str | os.PathLike[str] | None = None,
        *,
        warp_size: int = 32,
        emu_header: str | os.PathLike[str] | None = None,
    ) -> None:
        if warp_size not in (32, 64):
            raise ValueError(f"EmuBackend warp_size must be 32 or 64, got {warp_size}")
        self.warp_size = int(warp_size)
        self.is_hip = self.warp_size == 64
        self.xp = np
        src = kernel_source()
        emu_path = _resolve_emu_header(emu_header)
        emu_src = emu_path.read_text(encoding="utf-8")
        emu_inc = emu_path.parent

        ctype_map = {
            "p": "void *",
            "i": "int32_t",
            "q": "long long",
            "Q": "unsigned long long",
        }
        wrappers: list[str] = [
            "#ifdef _WIN32",
            '#define SSCM_EMU_EXPORT extern "C" __declspec(dllexport) void',
            "#else",
            '#define SSCM_EMU_EXPORT extern "C" void',
            "#endif",
        ]
        for k, sig in SIG.items():
            params = ", ".join(f"{ctype_map[t]} a{i}" for i, t in enumerate(sig))
            call_args = ", ".join(f"a{i}" for i in range(len(sig)))
            wrappers.append(
                f"SSCM_EMU_EXPORT emu_{k}(unsigned gx, unsigned gy, unsigned bx, {params}) "
                f"{{ sscm_emu::launch(gx, gy, bx, [=] {{ sscm_emu::invoke({k}, {call_args}); }}); }}"
            )

        wave_def = "#define SSCM_EMU_WAVE64 1\n" if self.warp_size == 64 else ""
        wrapper_src = wave_def + '#include "emu.h"\n#include "kernels.cu"\n\n' + "\n".join(wrappers) + "\n"
        digest = hashlib.sha256((wrapper_src + src + emu_src).encode("utf-8")).hexdigest()[:20]

        cdir = Path(cache_dir) if cache_dir is not None else _resolve_cache_dir("emu")
        cdir.mkdir(parents=True, exist_ok=True)
        sys_name = platform.system()
        if sys_name == "Darwin":
            ext = ".dylib"
        elif sys_name == "Windows":
            ext = ".dll"
        else:
            ext = ".so"
        lib_path = cdir / f"sscm_emu_w{self.warp_size}_{digest}{ext}"

        if not lib_path.exists():
            if sys_name == "Windows":
                cxx = (
                    os.environ.get("CXX")
                    or shutil.which("clang-cl")
                    or shutil.which("cl")
                    or shutil.which("clang++")
                    or shutil.which("g++")
                )
            else:
                cxx = os.environ.get("CXX") or shutil.which("clang++") or shutil.which("g++")
            if not cxx:
                raise RuntimeError("C++20 compiler not found for EmuBackend")

            with tempfile.TemporaryDirectory(dir=cdir) as build_dir:
                bdir = Path(build_dir)
                tmp_cpp = bdir / "sscm_emu_wrap.cpp"
                tmp_lib = bdir / f"sscm_emu_out{ext}"
                tmp_cpp.write_text(wrapper_src, encoding="utf-8")
                cxx_name = Path(cxx).stem.lower()
                if sys_name == "Windows" and cxx_name in ("cl", "clang-cl"):
                    cmd = [
                        cxx,
                        "/nologo",
                        "/std:c++20",
                        "/O2",
                        "/EHsc",
                        "/LD",
                        f"/I{HERE}",
                        f"/I{emu_inc}",
                        str(tmp_cpp),
                        f"/Fo:{bdir / 'sscm_emu_wrap.obj'}",
                        f"/Fe:{tmp_lib}",
                    ]
                elif sys_name == "Windows":
                    cmd = [
                        cxx,
                        "-std=c++20",
                        "-O2",
                        "-shared",
                        f"-I{HERE}",
                        f"-I{emu_inc}",
                        "-o",
                        str(tmp_lib),
                        str(tmp_cpp),
                    ]
                else:
                    extra_host = ["-mmacosx-version-min=11.0"] if sys_name == "Darwin" else []
                    cmd = [
                        cxx,
                        "-std=c++20",
                        "-O2",
                        "-pthread",
                        "-shared",
                        "-fPIC",
                        *extra_host,
                        f"-I{HERE}",
                        f"-I{emu_inc}",
                        "-o",
                        str(tmp_lib),
                        str(tmp_cpp),
                    ]
                try:
                    subprocess.run(cmd, cwd=bdir, check=True, capture_output=True, text=True)
                    os.replace(tmp_lib, lib_path)
                except subprocess.CalledProcessError as exc:
                    msg = (exc.stderr or "") + ("\n" + exc.stdout if exc.stdout else "")
                    raise RuntimeError(f"Failed to compile EmuBackend:\n{msg}") from exc

        self.lib_path = lib_path
        self.lib = ctypes.CDLL(str(lib_path))
        ct_map = {
            "p": ctypes.c_void_p,
            "i": ctypes.c_int32,
            "q": ctypes.c_longlong,
            "Q": ctypes.c_ulonglong,
        }
        self._fns: dict[str, Any] = {}
        for k, sig in SIG.items():
            fn = getattr(self.lib, f"emu_{k}")
            fn.argtypes = [ctypes.c_uint, ctypes.c_uint, ctypes.c_uint, *(ct_map[t] for t in sig)]
            fn.restype = None
            self._fns[k] = fn

    def ptr(self, arr: Any) -> int:
        if arr is None:
            return 0
        if isinstance(arr, int | np.integer):
            return int(arr)
        if isinstance(arr, np.ndarray):
            if not arr.flags.c_contiguous:
                raise ValueError("EmuBackend requires C-contiguous numpy arrays")
            return int(arr.ctypes.data) if arr.nbytes > 0 else int(arr.ctypes.data)
        if hasattr(arr, "data_ptr"):
            return int(arr.data_ptr())
        raise TypeError(f"Cannot extract host pointer from {type(arr)!r}")

    def launch(
        self,
        name: str,
        grid: tuple[int, ...],
        block_x: int,
        args: tuple[Any, ...] | list[Any],
        *,
        stream: Any = None,
    ) -> None:
        del stream
        sig = SIG[name]
        if len(sig) != len(args):
            raise ValueError(f"Kernel {name} expects {len(sig)} args, got {len(args)}")
        if int(grid[0]) <= 0 or (len(grid) > 1 and int(grid[1]) <= 0):
            return
        gx = int(grid[0])
        gy = int(grid[1]) if len(grid) > 1 else 1
        conv = []
        keep_alive = []
        for t, a in zip(sig, args, strict=True):
            if t == "p":
                keep_alive.append(a)
                p = self.ptr(a)
                conv.append(ctypes.c_void_p(p if p != 0 else None))
            elif t == "i":
                conv.append(int(np.int32(a)))
            elif t == "q":
                conv.append(int(np.int64(a)))
            elif t == "Q":
                conv.append(int(np.uint64(a)))
        self._fns[name](gx, gy, int(block_x), *conv)
        _ = keep_alive

    @contextlib.contextmanager
    def stream_context(self, stream: Any = None):
        del stream
        yield

    def zeros(self, shape: int | tuple[int, ...], dtype: Any) -> np.ndarray:
        return np.zeros(shape, dtype=dtype)

    def empty(self, shape: int | tuple[int, ...], dtype: Any) -> np.ndarray:
        return np.empty(shape, dtype=dtype)

    def asarray(self, arr: Any, dtype: Any = None) -> np.ndarray:
        a = np.asarray(arr, dtype=dtype)
        return a if a.ndim == 0 else np.ascontiguousarray(a)

    def to_numpy(self, arr: Any) -> np.ndarray:
        return np.asarray(arr)

    def sync(self) -> None:
        return None


_CUPY_CACHE: dict[int, CupyBackend] = {}
_EMU_CACHE: dict[int, EmuBackend] = {}


def get_backend(backend: str | CupyBackend | EmuBackend = "cupy", *, device_id: int = 0) -> CupyBackend | EmuBackend:
    """Return cached `CupyBackend(device_id)` or `EmuBackend(warp_size=32|64)`."""
    if isinstance(backend, CupyBackend | EmuBackend):
        return backend
    b_str = str(backend).strip().lower()
    if b_str in ("emu", "emu32", "emu:32"):
        if 32 not in _EMU_CACHE:
            _EMU_CACHE[32] = EmuBackend(warp_size=32)
        return _EMU_CACHE[32]
    if b_str in ("emu64", "emu:64", "emu-hip", "emu_wave64"):
        if 64 not in _EMU_CACHE:
            _EMU_CACHE[64] = EmuBackend(warp_size=64)
        return _EMU_CACHE[64]
    if b_str in ("cupy", "cuda", "gpu", "hip", "rocm") or b_str.startswith(("cuda:", "hip:", "gpu:")):
        if ":" in b_str:
            idx_part = b_str.split(":", 1)[1]
            if not (idx_part.isascii() and idx_part.isdigit()):
                raise ValueError(
                    f"Unknown SSCM GPU backend {backend!r}; expected 'cupy', 'cuda:<id>', 'hip:<id>', 'emu', or 'emu64'"
                )
            device_id = int(idx_part)
        dev = int(device_id)
        if dev < 0:
            raise ValueError(f"Invalid negative device_id {dev} for SSCM GPU backend {backend!r}")
        if dev not in _CUPY_CACHE:
            _CUPY_CACHE[dev] = CupyBackend(dev)
        return _CUPY_CACHE[dev]
    raise ValueError(
        f"Unknown SSCM GPU backend {backend!r}; expected 'cupy', 'cuda:<id>', 'hip:<id>', 'emu', or 'emu64'"
    )
