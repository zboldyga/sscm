"""Cross-platform multithreaded HDF5 dataset & byte-range reader for `sscm` (`_io.py`).

Bypasses `libhdf5`'s single-threaded execution and `h5py`'s global lock (`PHIL`) on
Linux, macOS, and Windows while keeping all HDF5 logic strictly isolated inside the
I/O layer (zero coupling to `Store` or the C11 core):

1. **Verify eligibility & open file identity** — requires a read-only (`mode == "r"`),
   numeric (`dtype.kind in "biuf"`), disk-backed HDF5 dataset (`sec2`, `posix`, or
   `windows` VFD) and verifies via `os.path.sameopenfile` (or Win32
   `GetFileInformationByHandle`) that the OS path still refers to the exact open file
   handle held by HDF5 (guarding against `core`/`ros3` drivers, `os.chdir`, or file
   replacement).
2. **Read directly into destination memory (`seek` + `readinto`)** — each worker thread
   opens its own unbuffered binary handle (`open(filename, "rb", buffering=0)`), avoiding
   Unix-only `os.pread`, intermediate `bytes` allocations, shared-descriptor seek races,
   and Windows text-mode `\\r\\n` / `0x1A` translation. On Linux, `os.posix_fadvise`
   (`POSIX_FADV_WILLNEED`) triggers kernel readahead strictly on the requested extents.
3. **Contiguous, selective-span, & chunked/filtered support** — reads contiguous
   unfiltered datasets (`sscm`'s native layout) and selective `read_rows` byte spans
   directly into pre-allocated padded buffers, and also supports chunked datasets
   (unfiltered, `gzip`/`deflate` via stdlib `zlib`, and `blosc`/`zstd` via `numcodecs`
   when installed). Falls back cleanly to serial `h5py` whenever ineligible or on any
   unexpected error.
"""

from __future__ import annotations

import ctypes
import math
import os
import threading
import warnings
import zlib
from collections.abc import Callable, Sequence
from concurrent.futures import ThreadPoolExecutor
from itertools import pairwise, product
from typing import TYPE_CHECKING, Any, BinaryIO, NamedTuple

import numpy as np

from ._threads import get_num_threads

if TYPE_CHECKING:
    import h5py

# HDF5 registered filter IDs
_FILTER_DEFLATE = 1
_FILTER_BLOSC = 32001
_FILTER_ZSTD = 32015

# Coalesce small B-tree metadata gaps between adjacent HDF5 chunks into one read
_EXTENT_ALLOWED_CHUNK_GAPS_BYTES = 256 * 1024

# Minimum byte size before spawning worker threads (avoids thread startup on tiny stores)
_MIN_BYTES = 4 << 20  # 4 MiB

# Maximum contiguous byte slice per worker read task
_PIECE_BYTES = 16 << 20  # 16 MiB

# Disk-backed HDF5 Virtual File Drivers
_DISK_BACKED_DRIVERS: frozenset[str] = frozenset({"sec2", "posix", "windows"})

_WARNED_MESSAGES: set[str] = set()
_WARN_LOCK = threading.Lock()
_BLOSC_LOCK = threading.Lock()
_BLOSC_SINGLE_THREADED = False


class _UnsupportedDriver(RuntimeError):
    """Raised when the HDF5 file is not backed by a verifiable local OS file."""


class _ChunkIterUnavailable(RuntimeError):
    """Raised when `h5py.Dataset.id.chunk_iter` is unavailable (`h5py < 3.8`)."""


def _warn_fallback(exc: Exception) -> None:
    msg = f"sscm: parallel HDF5 read failed; falling back to serial h5py ({type(exc).__name__}: {exc})"
    with _WARN_LOCK:
        if msg in _WARNED_MESSAGES:
            return
        _WARNED_MESSAGES.add(msg)
    warnings.warn(msg, RuntimeWarning, stacklevel=3)


def _resolve_num_workers(workers: int | None = None) -> int:
    if workers is not None:
        return max(1, int(workers))
    return max(1, min(int(get_num_threads()), 16))


# ---------------------------------------------------------------------------
# Filter / Codec Dispatch (GIL-releasing decoders)
# ---------------------------------------------------------------------------


def _no_decoder(chunk: bytes | memoryview) -> bytes | memoryview:
    return chunk


def _zlib_decode(chunk: bytes | memoryview) -> bytes:
    return zlib.decompress(chunk)


def _ensure_blosc_single_threaded() -> None:
    global _BLOSC_SINGLE_THREADED
    if _BLOSC_SINGLE_THREADED:
        return
    with _BLOSC_LOCK:
        if _BLOSC_SINGLE_THREADED:
            return
        import numcodecs.blosc

        numcodecs.blosc.set_nthreads(1)
        _BLOSC_SINGLE_THREADED = True


def _get_filter_decoder(filter_id: int) -> Callable[[bytes | memoryview], bytes | memoryview] | None:
    if filter_id == _FILTER_DEFLATE:
        return _zlib_decode
    if filter_id == _FILTER_BLOSC:
        try:
            import numcodecs

            _ensure_blosc_single_threaded()
            return numcodecs.Blosc().decode
        except ImportError:
            return None
    if filter_id == _FILTER_ZSTD:
        try:
            import numcodecs

            return numcodecs.Zstd().decode
        except ImportError:
            try:
                import zstandard

                dctx = zstandard.ZstdDecompressor()
                return dctx.decompress
            except ImportError:
                return None
    return None


def _supported_filter(dset: h5py.Dataset) -> Callable[[bytes | memoryview], bytes | memoryview] | None:
    plist = dset.id.get_create_plist()
    n_filters = plist.get_nfilters()
    if n_filters == 0:
        return _no_decoder
    if n_filters != 1:
        return None
    filter_id = int(plist.get_filter(0)[0])
    return _get_filter_decoder(filter_id)


# ---------------------------------------------------------------------------
# Cross-OS Open-File Verification & Thread-Local Binary File Handles
# ---------------------------------------------------------------------------


def _win32_same_handle(osf_handle_a: int, vfd_handle_b: int) -> bool:
    """Compare two Win32 `HANDLE`s via `GetFileInformationByHandle` without closing either."""
    if os.name != "nt":  # pragma: no cover
        return False

    class _BY_HANDLE_FILE_INFORMATION(ctypes.Structure):
        _fields_ = [
            ("dwFileAttributes", ctypes.c_uint32),
            ("ftCreationTimeLow", ctypes.c_uint32),
            ("ftCreationTimeHigh", ctypes.c_uint32),
            ("ftLastAccessTimeLow", ctypes.c_uint32),
            ("ftLastAccessTimeHigh", ctypes.c_uint32),
            ("ftLastWriteTimeLow", ctypes.c_uint32),
            ("ftLastWriteTimeHigh", ctypes.c_uint32),
            ("dwVolumeSerialNumber", ctypes.c_uint32),
            ("nFileSizeHigh", ctypes.c_uint32),
            ("nFileSizeLow", ctypes.c_uint32),
            ("nNumberOfLinks", ctypes.c_uint32),
            ("nFileIndexHigh", ctypes.c_uint32),
            ("nFileIndexLow", ctypes.c_uint32),
        ]

    kernel32 = ctypes.windll.kernel32  # type: ignore[attr-defined]
    kernel32.GetFileInformationByHandle.argtypes = [ctypes.c_void_p, ctypes.POINTER(_BY_HANDLE_FILE_INFORMATION)]
    kernel32.GetFileInformationByHandle.restype = ctypes.c_int

    info_a = _BY_HANDLE_FILE_INFORMATION()
    info_b = _BY_HANDLE_FILE_INFORMATION()
    if not kernel32.GetFileInformationByHandle(ctypes.c_void_p(osf_handle_a), ctypes.byref(info_a)):
        return False
    if not kernel32.GetFileInformationByHandle(ctypes.c_void_p(vfd_handle_b), ctypes.byref(info_b)):
        return False
    return (
        info_a.dwVolumeSerialNumber == info_b.dwVolumeSerialNumber
        and info_a.nFileIndexHigh == info_b.nFileIndexHigh
        and info_a.nFileIndexLow == info_b.nFileIndexLow
    )


def _verify_same_open_file(py_fd: int, dset: h5py.Dataset) -> bool:
    """Verify `py_fd` points to the exact file HDF5 has open across Linux, macOS, and Windows."""
    try:
        vfd_handle = int(dset.file.id.get_vfd_handle())
    except Exception:
        return False

    try:
        return bool(os.path.sameopenfile(py_fd, vfd_handle))
    except OSError:
        if os.name == "nt":
            try:
                import msvcrt

                osf_a = int(msvcrt.get_osfhandle(py_fd))  # type: ignore[attr-defined]
                return _win32_same_handle(osf_a, vfd_handle)
            except Exception:
                return False
        return False


class _Handles:
    """Per-thread unbuffered binary file handles (`open(path, 'rb', buffering=0)`).

    Works identically on Linux, macOS, and Windows without `os.pread`, avoids shared
    file-offset races across threads, prevents Windows `\\r\\n` / `0x1A` translation,
    and verifies on initialization that `dset.file.filename` resolves to the exact
    underlying file HDF5 holds open.
    """

    def __init__(self, dset: h5py.Dataset) -> None:
        driver = str(getattr(dset.file, "driver", ""))
        if driver not in _DISK_BACKED_DRIVERS:
            raise _UnsupportedDriver(f"HDF5 file driver {driver!r} is not disk-backed")
        filename = getattr(dset.file, "filename", None)
        if not filename:
            raise _UnsupportedDriver("HDF5 file has no local filename")
        self._filename = os.fsdecode(filename)
        self._opened: list[BinaryIO] = []
        self._open_lock = threading.Lock()
        self._local = threading.local()
        try:
            first = self.get()
        except OSError as exc:
            self.close()
            raise _UnsupportedDriver(f"Cannot open HDF5 backing file {self._filename!r}: {exc}") from None
        if not _verify_same_open_file(first.fileno(), dset):
            self.close()
            raise _UnsupportedDriver(f"{self._filename!r} does not match the open HDF5 VFD handle")

    def get(self) -> BinaryIO:
        f = getattr(self._local, "f", None)
        if f is None:
            f = open(self._filename, "rb", buffering=0)  # noqa: SIM115 - closed in close()
            self._local.f = f
            with self._open_lock:
                self._opened.append(f)
        return f

    def close(self) -> None:
        with self._open_lock:
            files = list(self._opened)
            self._opened.clear()
        for f in files:
            try:
                f.close()
            except OSError:
                pass

    def __enter__(self) -> _Handles:
        return self

    def __exit__(self, *_args: object) -> None:
        self.close()


def _advise(f: BinaryIO, extents: Sequence[tuple[int, int]]) -> None:
    """Trigger kernel page-cache readahead on Linux strictly for the requested `(offset, length)` spans."""
    if not hasattr(os, "posix_fadvise") or not hasattr(os, "POSIX_FADV_WILLNEED"):
        return
    try:
        fd = f.fileno()
    except OSError:
        return
    for start, length in extents:
        if length <= 0:
            continue
        try:
            os.posix_fadvise(fd, int(start), int(length), os.POSIX_FADV_WILLNEED)
        except OSError:  # pragma: no cover
            return


def _read_exact(f: BinaryIO, offset: int, view: memoryview) -> None:
    """Fill `view` completely from `offset` in `f` (looping over short reads such as >2 GiB on Linux)."""
    f.seek(offset)
    pos = 0
    total = len(view)
    while pos < total:
        got = f.readinto(view[pos:])
        if not got:
            raise OSError(f"Unexpected end of file reading {total} bytes at offset {offset + pos}")
        pos += got


def _merged(pieces: Sequence[tuple[int, int, int]]) -> list[tuple[int, int, int]]:
    """Coalesce pieces contiguous in both file and output up to `_PIECE_BYTES`."""
    merged: list[tuple[int, int, int]] = []
    for offset, start, n in pieces:
        if merged:
            o, s, m = merged[-1]
            if o + m == offset and s + m == start and m + n <= _PIECE_BYTES:
                merged[-1] = (o, s, m + n)
                continue
        merged.append((offset, start, n))
    return merged


def _read_pieces_into_view(
    handles: _Handles,
    pieces: Sequence[tuple[int, int, int]],
    out_u8_view: memoryview,
    n_workers: int,
) -> None:
    """Read `(file_offset, out_byte_offset, n_bytes)` triples directly into `out_u8_view`."""
    if not pieces:
        return
    workers = max(1, min(int(n_workers), len(pieces)))
    if workers == 1:
        fh = handles.get()
        for offset, start, n in pieces:
            _read_exact(fh, offset, out_u8_view[start : start + n])
        return

    def _read_one(piece: tuple[int, int, int]) -> None:
        offset, start, n = piece
        _read_exact(handles.get(), offset, out_u8_view[start : start + n])

    # Create pool per call so forked children never inherit dead thread pools
    with ThreadPoolExecutor(max_workers=workers) as pool:
        list(pool.map(_read_one, pieces))


# ---------------------------------------------------------------------------
# Eligibility & Chunk Metadata Inspection
# ---------------------------------------------------------------------------


def _eligible_for_multithreading(
    dset: Any,
    *,
    min_bytes: int | None = None,
) -> tuple[Callable[[bytes | memoryview], bytes | memoryview], int] | None:
    if not getattr(dset, "shape", None):
        return None
    if dset.dtype.kind not in "biuf":
        return None
    if getattr(dset.file, "mode", None) != "r":
        return None
    threshold = _MIN_BYTES if min_bytes is None else int(min_bytes)
    nbytes = math.prod(int(s) for s in dset.shape) * int(dset.dtype.itemsize)
    if nbytes < threshold:
        return None

    if dset.chunks is None:
        if getattr(dset, "external", None) is not None or bool(getattr(dset, "is_virtual", False)):
            return None
        plist = dset.id.get_create_plist()
        if plist.get_nfilters() != 0:
            return None
        off = dset.id.get_offset()
        if off is None or int(off) < 0:
            return None
        return _no_decoder, 0

    n_chunks = int(dset.id.get_num_chunks())
    if n_chunks < 2:
        return None

    expected = math.prod(math.ceil(int(s) / int(c)) for s, c in zip(dset.shape, dset.chunks, strict=True))
    if n_chunks != expected:
        return None

    decoder = _supported_filter(dset)
    if decoder is None:
        return None
    return decoder, n_chunks


class _Extent(NamedTuple):
    file_start: int
    file_end: int
    members: list[Any]

    @property
    def length(self) -> int:
        return self.file_end - self.file_start

    @classmethod
    def from_members(cls, members: Sequence[Any]) -> _Extent:
        mem_list = list(members)
        return cls(
            file_start=int(mem_list[0].byte_offset),
            file_end=int(mem_list[-1].byte_offset) + int(mem_list[-1].size),
            members=mem_list,
        )


def _gather_chunk_metadata(dset: h5py.Dataset) -> list[Any]:
    if not hasattr(dset.id, "chunk_iter"):
        raise _ChunkIterUnavailable("h5py.Dataset.id.chunk_iter requires h5py >= 3.8")
    metas: list[Any] = []
    dset.id.chunk_iter(metas.append)
    return metas


def _coalesce_adjacent_chunks(metas: Sequence[Any]) -> list[_Extent]:
    if not metas:
        return []
    sorted_metas = sorted(metas, key=lambda m: int(m.byte_offset))
    splits = [
        i
        for i, (prev, cur) in enumerate(pairwise(sorted_metas), start=1)
        if int(cur.byte_offset) - (int(prev.byte_offset) + int(prev.size)) > _EXTENT_ALLOWED_CHUNK_GAPS_BYTES
    ]
    boundaries = [0, *splits, len(sorted_metas)]
    return [_Extent.from_members(sorted_metas[a:b]) for a, b in pairwise(boundaries)]


def _split_extents_for_workers(extents: Sequence[_Extent], n_workers: int, n_chunks: int) -> list[_Extent]:
    step = max(1, math.ceil(n_chunks / max(1, n_workers)))
    return [
        _Extent.from_members(extent.members[i : i + step])
        for extent in extents
        for i in range(0, len(extent.members), step)
    ]


def _assert_expected_chunks(
    metas: Sequence[Any],
    shape: tuple[int, ...],
    chunks: tuple[int, ...],
    stored_size: int | None,
) -> None:
    expected = set(product(*(range(0, s, c) for s, c in zip(shape, chunks, strict=True))))
    if {tuple(int(x) for x in m.chunk_offset) for m in metas} != expected or len(metas) != len(expected):
        raise RuntimeError("On-disk HDF5 chunks do not match expected dataset chunk grid")
    if stored_size is not None and any(int(m.size) != stored_size for m in metas):
        raise RuntimeError(f"Unfiltered HDF5 chunk stored size mismatch (expected {stored_size} bytes)")


def _assert_disjoint_chunks(sub_extents: Sequence[_Extent], n_chunks: int) -> None:
    seen = {tuple(int(x) for x in m.chunk_offset) for ext in sub_extents for m in ext.members}
    if len(seen) != n_chunks:
        raise RuntimeError(f"Invalid parallel chunk partition: {len(seen)} unique chunks vs {n_chunks} expected")


def _chunk_assignment(
    chunk_offset: Sequence[int],
    chunk_shape: tuple[int, ...],
    array_shape: tuple[int, ...],
) -> tuple[tuple[slice, ...], tuple[slice, ...]]:
    array_region: list[slice] = []
    chunk_region: list[slice] = []
    for c_start, c_len, a_len in zip(chunk_offset, chunk_shape, array_shape, strict=True):
        st = int(c_start)
        bound = min(int(c_len), int(a_len) - st)
        array_region.append(slice(st, st + bound))
        chunk_region.append(slice(0, bound))
    return tuple(array_region), tuple(chunk_region)


def _process_extent(
    extent: _Extent,
    handles: _Handles,
    decoder: Callable[[bytes | memoryview], bytes | memoryview],
    dtype: np.dtype,
    chunk_shape: tuple[int, ...],
    array_shape: tuple[int, ...],
    chunk_elems: int,
    out: np.ndarray,
) -> None:
    extent_buf = bytearray(extent.length)
    extent_view = memoryview(extent_buf)
    _read_exact(handles.get(), extent.file_start, extent_view)

    for chunk_info in extent.members:
        rel_offset = int(chunk_info.byte_offset) - extent.file_start
        raw_chunk = extent_view[rel_offset : rel_offset + int(chunk_info.size)]
        decoded = raw_chunk if int(chunk_info.filter_mask) else decoder(raw_chunk)
        chunk_arr = np.frombuffer(decoded, dtype=dtype, count=chunk_elems).reshape(chunk_shape)
        arr_reg, chk_reg = _chunk_assignment(chunk_info.chunk_offset, chunk_shape, array_shape)
        out[arr_reg] = chunk_arr[chk_reg]


# ---------------------------------------------------------------------------
# Core Execution Entrypoints Used by `sscm._io`
# ---------------------------------------------------------------------------


def _do_parallel_read_into(
    dset: h5py.Dataset,
    decoder: Callable[[bytes | memoryview], bytes | memoryview],
    n_chunks: int,
    n_workers: int,
    out: np.ndarray,
) -> None:
    array_shape = tuple(int(s) for s in dset.shape)
    dtype = dset.dtype
    nbytes = math.prod(array_shape) * int(dtype.itemsize)
    out_u8 = memoryview(out).cast("B")

    if dset.chunks is None:
        offset = int(dset.id.get_offset())
        with _Handles(dset) as handles:
            _advise(handles.get(), [(offset, nbytes)])
            pieces = [
                (offset + start, start, min(_PIECE_BYTES, nbytes - start))
                for start in range(0, nbytes, _PIECE_BYTES)
            ]
            _read_pieces_into_view(handles, pieces, out_u8, n_workers)
        return

    chunk_shape = tuple(int(c) for c in dset.chunks)
    chunk_elems = math.prod(chunk_shape)
    chunk_bytes = chunk_elems * int(dtype.itemsize)
    no_filter = decoder is _no_decoder
    metas = _gather_chunk_metadata(dset)
    _assert_expected_chunks(metas, array_shape, chunk_shape, chunk_bytes if no_filter else None)
    extents = _coalesce_adjacent_chunks(metas)

    with _Handles(dset) as handles:
        _advise(handles.get(), [(e.file_start, e.length) for e in extents])
        if no_filter and dset.ndim == 1:
            pieces = [
                (
                    int(m.byte_offset),
                    int(m.chunk_offset[0]) * int(dtype.itemsize),
                    min(chunk_bytes, nbytes - int(m.chunk_offset[0]) * int(dtype.itemsize)),
                )
                for m in metas
            ]
            _read_pieces_into_view(handles, _merged(pieces), out_u8, n_workers)
            return

        read_extents = _split_extents_for_workers(extents, n_workers, n_chunks)
        _assert_disjoint_chunks(read_extents, n_chunks)

        workers = max(1, min(int(n_workers), len(read_extents)))
        if workers == 1:
            for ext in read_extents:
                _process_extent(ext, handles, decoder, dtype, chunk_shape, array_shape, chunk_elems, out)
        else:
            def _proc(ext: _Extent) -> None:
                _process_extent(ext, handles, decoder, dtype, chunk_shape, array_shape, chunk_elems, out)

            with ThreadPoolExecutor(max_workers=workers) as pool:
                list(pool.map(_proc, read_extents))


def parallel_read_full(
    dset: Any,
    *,
    workers: int | None = None,
    min_bytes: int | None = None,
) -> np.ndarray | None:
    """Read `dset` into a new `np.ndarray` in parallel if eligible, else return `None`."""
    try:
        info = _eligible_for_multithreading(dset, min_bytes=min_bytes)
        if info is None:
            return None
        decoder, n_chunks = info
        n_workers = _resolve_num_workers(workers)
        out = np.empty(dset.shape, dtype=dset.dtype)
        _do_parallel_read_into(dset, decoder, n_chunks, n_workers, out)
        return out
    except _UnsupportedDriver:
        return None
    except Exception as exc:  # noqa: BLE001
        _warn_fallback(exc)
        return None


def read_h5_into_padded_u8(
    dset: Any,
    pad_bytes: int,
    *,
    workers: int | None = None,
    min_bytes: int | None = None,
) -> np.ndarray:
    """Read a 1D `uint8` HDF5 dataset directly into `uint8[d_size + pad_bytes]` with zeroed tail.

    Uses zero-copy multithreaded reads when eligible (`>= _MIN_BYTES`), seamlessly falling back
    to `dset.read_direct` when small, open for writing, non-disk-backed, or unsupported.
    """
    d_size = int(dset.shape[0]) if getattr(dset, "shape", None) else 0
    buf = np.empty(d_size + int(pad_bytes), dtype=np.uint8)
    if pad_bytes > 0:
        buf[d_size:] = 0
    if d_size == 0:
        return buf

    try:
        info = _eligible_for_multithreading(dset, min_bytes=min_bytes)
        if info is not None and dset.dtype == np.uint8 and dset.ndim == 1:
            decoder, n_chunks = info
            n_workers = _resolve_num_workers(workers)
            _do_parallel_read_into(dset, decoder, n_chunks, n_workers, buf[:d_size])
            return buf
    except _UnsupportedDriver:
        pass
    except Exception as exc:  # noqa: BLE001
        _warn_fallback(exc)

    dset.read_direct(buf[:d_size])
    return buf


def read_h5_contiguous_slice_into(
    dset: Any,
    start_byte: int,
    end_byte: int,
    dst: np.ndarray | memoryview,
    *,
    workers: int | None = None,
    min_bytes: int | None = None,
) -> bool:
    """Read `dset[start_byte:end_byte]` (`uint8`) in parallel into `dst` if contiguous & eligible.

    Returns `True` if completed via direct file handles, or `False` if the caller should fall
    back to `dset[start_byte:end_byte]`.
    """
    nbytes = int(end_byte) - int(start_byte)
    if nbytes <= 0:
        return True
    threshold = _MIN_BYTES if min_bytes is None else int(min_bytes)
    if (
        getattr(dset, "dtype", None) != np.uint8
        or getattr(dset, "chunks", "non_none") is not None
        or getattr(dset.file, "mode", None) != "r"
        or getattr(dset, "external", None) is not None
        or bool(getattr(dset, "is_virtual", False))
        or nbytes < threshold
    ):
        return False

    try:
        plist = dset.id.get_create_plist()
        if plist.get_nfilters() != 0:
            return False
        base_off = dset.id.get_offset()
        if base_off is None or int(base_off) < 0:
            return False
        file_off = int(base_off) + int(start_byte)
        n_workers = _resolve_num_workers(workers)
        dst_mv = memoryview(dst).cast("B")[:nbytes]
        with _Handles(dset) as handles:
            _advise(handles.get(), [(file_off, nbytes)])
            pieces = [
                (file_off + rel, rel, min(_PIECE_BYTES, nbytes - rel))
                for rel in range(0, nbytes, _PIECE_BYTES)
            ]
            _read_pieces_into_view(handles, pieces, dst_mv, n_workers)
        return True
    except _UnsupportedDriver:
        return False
    except Exception as exc:  # noqa: BLE001
        _warn_fallback(exc)
        return False


def read_h5_coalesced_spans(
    dset: Any,
    spans: Sequence[tuple[int, int]],
    *,
    workers: int | None = None,
) -> list[np.ndarray] | None:
    """Read coalesced `(start_byte, end_byte)` ranges from a contiguous unfiltered `uint8` dataset.

    Advises **only** the requested byte spans (`POSIX_FADV_WILLNEED`) and reads across threads
    on Linux, macOS, and Windows. Returns `None` if ineligible so the caller can fall back to
    `h5py` slicing.
    """
    if not spans:
        return []
    if (
        getattr(dset, "dtype", None) != np.uint8
        or getattr(dset, "chunks", "non_none") is not None
        or getattr(dset.file, "mode", None) != "r"
        or getattr(dset, "external", None) is not None
        or bool(getattr(dset, "is_virtual", False))
    ):
        return None

    try:
        plist = dset.id.get_create_plist()
        if plist.get_nfilters() != 0:
            return None
        base_off = dset.id.get_offset()
        if base_off is None or int(base_off) < 0:
            return None
        b_off = int(base_off)
        n_workers = _resolve_num_workers(workers)
        out_buffers = [np.empty(int(hi) - int(lo), dtype=np.uint8) for lo, hi in spans]

        with _Handles(dset) as handles:
            _advise(handles.get(), [(b_off + int(lo), int(hi) - int(lo)) for lo, hi in spans])
            workers_eff = max(1, min(n_workers, len(spans)))
            if workers_eff == 1:
                fh = handles.get()
                for buf, (lo, hi) in zip(out_buffers, spans, strict=True):
                    if hi > lo:
                        _read_exact(fh, b_off + int(lo), memoryview(buf))
            else:
                def _read_span(idx: int) -> None:
                    lo, hi = spans[idx]
                    if hi > lo:
                        _read_exact(handles.get(), b_off + int(lo), memoryview(out_buffers[idx]))

                with ThreadPoolExecutor(max_workers=workers_eff) as pool:
                    list(pool.map(_read_span, range(len(spans))))
        return out_buffers
    except _UnsupportedDriver:
        return None
    except Exception as exc:  # noqa: BLE001
        _warn_fallback(exc)
        return None


def read_full(arr: Any) -> np.ndarray:
    """Read a whole HDF5 dataset in parallel if eligible, else fall back to `np.asarray(arr[...])`."""
    import h5py

    if isinstance(arr, h5py.Dataset):
        out = parallel_read_full(arr)
        if out is not None:
            return out
    return np.asarray(arr[...])
