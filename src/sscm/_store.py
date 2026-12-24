"""Immutable in-memory `Store` wrapper around `sscm._lib.CoreStore` (`SSCM` v1.0).

`Store` owns self-contained, validated `SSCMDAT\\x01` and `SSCMAUX\\x01` byte streams in RAM or read-only
`mmap` (making zero assumptions about external HDF5 or Zarr buffer lifetimes). Multiple `SSCMMatrix` views
or `AnnData` layers can share the same `Store` safely across threads without copying compressed records.
"""

from __future__ import annotations

from collections.abc import Callable, Iterable, Sequence
import gc
import json
import os
from pathlib import Path
import struct
from typing import Any
import weakref

import numpy as np
import scipy.sparse as sp

from ._lib import HEADER_BYTES, PAD_BYTES, CoreStore, CorruptFormatError, M, SscmBytes
from ._plan import CodecPreset, Layout, compute_widths
from ._threads import get_num_threads

_EMPTY_CORE_STORE: CoreStore | None = None


def _get_empty_core_store() -> CoreStore:
    """Lazily construct a valid empty `0 x 0` `CoreStore` so closed `Store`s never hold unmapped pointers."""
    global _EMPTY_CORE_STORE
    if _EMPTY_CORE_STORE is None:
        empty_i32 = np.zeros(0, dtype=np.int32)
        empty_u32 = np.zeros(0, dtype=np.uint32)
        empty_u64 = np.zeros(0, dtype=np.uint64)
        lay_tuple = (0, 0, 0, 1, 0, (0,), (), ())
        fd = M.frame_data_chunks(lay_tuple, empty_i32, empty_i32, 0, 0, ())
        ax = M.build_aux(lay_tuple, empty_i32, empty_i32, 0, 0, empty_u32, empty_u32, empty_u64, empty_u64, None)
        _EMPTY_CORE_STORE = CoreStore(fd, len(memoryview(fd)), ax, False, len(memoryview(ax)))
    return _EMPTY_CORE_STORE


def _close_handle_best_effort(h: Any) -> None:
    try:
        h.close()
    except Exception:
        pass


def _reconstruct_store_mmap(path: str) -> Store:
    return Store.open(Path(path), mmap=True, verify_checksum=False)


def _reconstruct_store_buffers(
    data_buf: Any,
    aux_buf: Any,
    data_logical_len: int,
    aux_logical_len: int,
) -> Store:
    return Store(
        data_buf,
        aux_buf,
        data_logical_len=data_logical_len,
        aux_logical_len=aux_logical_len,
        verify_checksum=False,
    )


class Store:
    """Validated, immutable `SSCM` compressed count store."""

    HEADER_BYTES: int = HEADER_BYTES
    PAD_BYTES: int = PAD_BYTES

    def __init__(
        self,
        data_buf: SscmBytes | bytes | memoryview | np.ndarray | Any,
        aux_buf: SscmBytes | bytes | memoryview | np.ndarray | Any,
        *,
        data_logical_len: int | None = None,
        aux_logical_len: int | None = None,
        verify_checksum: bool = True,
        validate: bool = False,
    ) -> None:
        if data_logical_len is None:
            if isinstance(data_buf, SscmBytes):
                data_logical_len = len(memoryview(data_buf))
            elif isinstance(data_buf, np.ndarray):
                data_logical_len = int(data_buf.nbytes)
            else:
                data_logical_len = len(memoryview(data_buf))

        self._core = CoreStore(
            data_buf,
            int(data_logical_len),
            aux_buf,
            bool(verify_checksum),
            -1 if aux_logical_len is None else int(aux_logical_len),
        )
        if validate:
            self._core.validate(get_num_threads())

        self._info: dict[str, Any] = self._core.info()
        self._data_buf: Any = data_buf
        self._aux_buf: Any = aux_buf
        self._aux_len = int(self._info["aux_bytes"])
        self._data_logical_len = int(data_logical_len)
        self._mmap_path: Any = None
        self._mmap_handles: list[Any] = []
        self._view_owners: weakref.WeakSet[Any] = weakref.WeakSet()
        self._closed: bool = False
        self._meta_cache: dict[str, Any] = {}
        self._batch_b1_cache: tuple[Layout, np.ndarray, int] | None = None

    # ------------------------------------------------------------------
    # Lifecycle (`close`, context manager) & Buffer Rebinding
    # ------------------------------------------------------------------

    def _register_view_owner(self, owner: Any) -> None:
        try:
            self._view_owners.add(owner)
        except TypeError:
            pass

    def _invalidate_view_owners(self) -> None:
        for owner in list(self._view_owners):
            owner._cached_core_view = None
            owner._cached_core_view_f64 = None
        self._view_owners.clear()

    @property
    def closed(self) -> bool:
        return self._closed

    def _check_open(self) -> None:
        if self._closed:
            raise ValueError("Operation on closed Store")

    def close(self) -> None:
        """Release backing buffers and close any owned `mmap` / file handles (idempotent)."""
        if self._closed:
            return
        self._closed = True
        self._batch_b1_cache = None
        self._meta_cache.clear()
        self._invalidate_view_owners()
        self._core = _get_empty_core_store()
        self._data_buf = b""
        self._aux_buf = b""
        if self._mmap_handles:
            handles = list(self._mmap_handles)
            self._mmap_handles.clear()
            for h in handles:
                if callable(h):
                    h()
                elif hasattr(h, "close"):
                    try:
                        h.close()
                    except BufferError:
                        gc.collect()
                        h.close()

    def __enter__(self) -> Store:
        self._check_open()
        return self

    def __exit__(self, exc_type: Any, exc_val: Any, exc_tb: Any) -> None:
        self.close()

    def rebind_buffers(self, data_buf: Any, aux_buf: Any) -> None:
        """Rebind backing framed `data` and `aux` buffers in-place (validating `>= logical_len + PAD_BYTES`)."""
        self._check_open()
        d_len = self._data_logical_len
        a_len = self._aux_len
        d_mv = memoryview(data_buf).cast("B")
        a_mv = memoryview(aux_buf).cast("B")
        if len(d_mv) < d_len + PAD_BYTES:
            raise ValueError(
                f"data_buf byte length {len(d_mv)} < required {d_len + PAD_BYTES} (logical {d_len} + {PAD_BYTES} pad)"
            )
        if len(a_mv) < a_len + PAD_BYTES:
            raise ValueError(
                f"aux_buf byte length {len(a_mv)} < required {a_len + PAD_BYTES} (logical {a_len} + {PAD_BYTES} pad)"
            )
        new_core = CoreStore(data_buf, d_len, aux_buf, False, a_len)
        self._invalidate_view_owners()
        old_handles = list(self._mmap_handles)
        self._mmap_handles.clear()
        self._core = new_core
        self._info = new_core.info()
        self._data_buf = data_buf
        self._aux_buf = aux_buf
        self._mmap_path = None
        for h in old_handles:
            if callable(h):
                h()
            elif hasattr(h, "close"):
                try:
                    h.close()
                except BufferError:
                    gc.collect()
                    h.close()

    # ------------------------------------------------------------------
    # Constructors, Persistence, & Subsetting
    # ------------------------------------------------------------------

    @classmethod
    def from_csr(
        cls,
        csr: sp.spmatrix | sp.sparray,
        *,
        codec_preset: CodecPreset = "balanced",
        tile_height: int | None = None,
        row_order: np.ndarray | Sequence[int] | None = None,
        validate: bool = False,
        cut_step: int = 256,
        dense_p: float | None = None,
        max_grid_cols: int | None = None,
    ) -> Store:
        """Encode a SciPy CSR count matrix (`csr_matrix` or `csr_array`) into an in-memory `Store`."""
        from ._writer import encode_csr

        _ = cls
        return encode_csr(
            csr,
            codec_preset=codec_preset,
            tile_height=tile_height,
            row_order=row_order,
            validate=validate,
            cut_step=cut_step,
            dense_p=dense_p,
            max_grid_cols=max_grid_cols,
        )

    @classmethod
    def from_csr_chunks(
        cls,
        chunks: (
            Sequence[sp.spmatrix | sp.sparray]
            | Iterable[sp.spmatrix | sp.sparray]
            | Callable[[], Iterable[sp.spmatrix | sp.sparray]]
        ),
        n_cols: int | None = None,
        *,
        codec_preset: CodecPreset = "balanced",
        tile_height: int | None = None,
        validate: bool = False,
        cut_step: int = 256,
        dense_p: float | None = None,
        max_grid_cols: int | None = None,
    ) -> Store:
        """Encode a sequence, repeatable iterable, or zero-arg callable of CSR row chunks into a `Store`."""
        from ._writer import encode_csr_chunks

        _ = cls
        return encode_csr_chunks(
            chunks,
            n_cols=n_cols,
            codec_preset=codec_preset,
            tile_height=tile_height,
            validate=validate,
            cut_step=cut_step,
            dense_p=dense_p,
            max_grid_cols=max_grid_cols,
        )

    @classmethod
    def from_dense(
        cls,
        arr: np.ndarray,
        *,
        codec_preset: CodecPreset = "balanced",
        tile_height: int | None = None,
        row_order: np.ndarray | Sequence[int] | None = None,
        validate: bool = False,
        cut_step: int = 256,
        dense_p: float | None = None,
        max_grid_cols: int | None = None,
    ) -> Store:
        """Encode a 2D dense NumPy count array into a `Store`."""
        from ._writer import encode_dense

        _ = cls
        return encode_dense(
            arr,
            codec_preset=codec_preset,
            tile_height=tile_height,
            row_order=row_order,
            validate=validate,
            cut_step=cut_step,
            dense_p=dense_p,
            max_grid_cols=max_grid_cols,
        )

    @classmethod
    def from_any(
        cls,
        data: Any,
        *,
        codec_preset: CodecPreset = "balanced",
        tile_height: int | None = None,
        row_order: np.ndarray | Sequence[int] | None = None,
        validate: bool = False,
        cut_step: int = 256,
        dense_p: float | None = None,
        max_grid_cols: int | None = None,
    ) -> Store:
        """Encode any CSR/CSC/COO sparse matrix, 2D dense array, or existing `Store` into a `Store`."""
        from ._writer import encode_any

        _ = cls
        return encode_any(
            data,
            codec_preset=codec_preset,
            tile_height=tile_height,
            row_order=row_order,
            validate=validate,
            cut_step=cut_step,
            dense_p=dense_p,
            max_grid_cols=max_grid_cols,
        )

    @classmethod
    def concat(
        cls,
        stores: Sequence[Store],
        *,
        axis: int = 0,
        shard_cols: Sequence[np.ndarray] | None = None,
        n_cols: int | None = None,
        codec_preset: CodecPreset | None = None,
        tile_height: int | None = None,
        validate: bool = False,
        cut_step: int = 256,
        dense_p: float | None = None,
        max_grid_cols: int | None = None,
    ) -> Store:
        """Concatenate compressed `Store`s along `axis=0` (rows) or `axis=1` (columns)."""
        from ._writer import concat_stores, encode_csr_chunks

        _ = cls
        ax = axis if axis >= 0 else axis + 2
        if ax not in (0, 1):
            raise ValueError(f"axis must be 0 or 1, got {axis}")
        seq = list(stores)
        if not seq:
            raise ValueError("stores must be non-empty")
        for sh in seq:
            sh._check_open()
        if ax == 0:
            return concat_stores(
                seq,
                shard_cols=shard_cols,
                n_cols=n_cols,
                codec_preset=codec_preset,
                tile_height=tile_height,
                validate=validate,
                cut_step=cut_step,
                dense_p=dense_p,
                max_grid_cols=max_grid_cols,
            )
        if shard_cols is not None or n_cols is not None:
            raise ValueError("shard_cols and n_cols are only supported for axis=0 concatenation")

        from . import _memory
        from ._matrix import SSCMMatrix

        R = seq[0].n_rows
        for idx_s, sh in enumerate(seq[1:], start=1):
            if sh.n_rows != R:
                raise ValueError(f"Store {idx_s} has {sh.n_rows} rows, expected {R} for axis=1 concat")
        total_cols = sum(sh.n_cols for sh in seq)
        raw_mats = [SSCMMatrix(sh, dtype=np.uint32) for sh in seq]
        step = max(1, min(8192, _memory.chunk_bytes(64 << 20) // max(total_cols * 4, 1)))

        def _gen_hchunks():
            if R == 0:
                yield sp.csr_matrix((0, total_cols), dtype=np.uint32)
                return
            for r0 in range(0, R, step):
                r1 = min(r0 + step, R)
                yield sp.hstack([rm[r0:r1].tocsr() for rm in raw_mats], format="csr")

        return encode_csr_chunks(
            _gen_hchunks,
            n_cols=total_cols,
            codec_preset="balanced" if codec_preset is None else codec_preset,
            tile_height=tile_height,
            validate=validate,
            cut_step=cut_step,
            dense_p=dense_p,
            max_grid_cols=max_grid_cols,
            _origin="concat",
        )

    @classmethod
    def open(
        cls,
        path: str | os.PathLike[str],
        *,
        mmap: bool = True,
        verify_checksum: bool = True,
        validate: bool = False,
    ) -> Store:
        """Open a standalone `Store` directory (`data.bin` + `aux.bin`) via zero-copy `mmap` or RAM."""
        _ = cls
        p = Path(path)
        if mmap:
            from ._backed import _open_sscm_dir_mmap_store

            _, st = _open_sscm_dir_mmap_store(p, verify_checksum=verify_checksum, validate=validate)
            return st
        from ._writer import load_store

        return load_store(p, verify_checksum=verify_checksum, validate=validate)

    def save(self, path: str | os.PathLike[str], *, overwrite: bool = False) -> None:
        """Atomically write this `Store` as a standalone directory (`data.bin` + `aux.bin`)."""
        self._check_open()
        from ._writer import save_store

        save_store(self, path, overwrite=overwrite)

    def slice_rows(self, rows: np.ndarray | Sequence[int] | slice, *, validate: bool = False) -> Store:
        """Zero-decode parallel gather of compressed row records into a new self-owned `Store`."""
        self._check_open()
        from ._writer import slice_store_rows

        return slice_store_rows(self, rows, validate=validate)

    def compact_subset(
        self,
        row_idx: np.ndarray | Sequence[int] | slice | None = None,
        col_idx: np.ndarray | Sequence[int] | slice | None = None,
        *,
        codec_preset: CodecPreset | None = None,
        tile_height: int | None = None,
        validate: bool = False,
        cut_step: int | None = None,
        dense_p: float | None = None,
        max_grid_cols: int | None = None,
    ) -> Store:
        """Transcode a `(row_idx, col_idx)` subset/permutation into a compact self-owned `Store`."""
        self._check_open()
        from ._writer import compact_store_subset

        return compact_store_subset(
            self,
            row_idx=row_idx,
            col_idx=col_idx,
            codec_preset=codec_preset,
            tile_height=tile_height,
            validate=validate,
            cut_step=cut_step,
            dense_p=dense_p,
            max_grid_cols=max_grid_cols,
        )

    # ------------------------------------------------------------------
    # Batch Record Packing & Pickling
    # ------------------------------------------------------------------

    def pack_grid_rows(
        self,
        rows: np.ndarray,
        out_payload: Any,
        out_rbo: Any,
        out_row_nnz: Any,
        *,
        nthreads: int | None = None,
    ) -> int:
        """Pack compressed `tile_height=1` row records for `rows` into caller-provided buffers.

        Returns `padded_bytes` (`((cur + 7) & ~7) + 256`) on success, or `-padded_bytes` if
        `out_payload` has fewer than `padded_bytes` bytes (while still populating `out_rbo[:B+1]`
        and `out_row_nnz[:B]`). Transparently transcodes `tile_height > 1` stores to `tile_height = 1`.
        """
        self._check_open()
        rows_arr = np.ascontiguousarray(rows, dtype=np.int64)
        if rows_arr.ndim != 1:
            raise ValueError(f"rows must be 1D, got shape {rows_arr.shape}")
        B = int(len(rows_arr))
        nt = get_num_threads() if nthreads is None else max(1, int(nthreads))

        rbo_mv = memoryview(out_rbo).cast("B")
        if len(rbo_mv) < (B + 1) * 8:
            raise ValueError(f"out_rbo buffer too small ({len(rbo_mv)} bytes < {(B + 1) * 8})")
        rbo_u64 = np.frombuffer(rbo_mv, dtype=np.uint64, count=B + 1)

        if B > 0:
            rnnz_mv = memoryview(out_row_nnz).cast("B")
            if len(rnnz_mv) < B * 4:
                raise ValueError(f"out_row_nnz buffer too small ({len(rnnz_mv)} bytes < {B * 4})")
            rnnz_u32 = np.frombuffer(rnnz_mv, dtype=np.uint32, count=B)
        else:
            rnnz_u32 = np.empty(0, dtype=np.uint32)

        pay_mv = memoryview(out_payload).cast("B")
        if self.tile_height == 1:
            return int(M.pack_grid_rows(self._core, rows_arr, pay_mv, rbo_u64, rnnz_u32, nt))

        N = self.n_rows
        if B > 0 and (int(rows_arr.min()) < 0 or int(rows_arr.max()) >= N):
            raise IndexError(f"Row index out of bounds for {N} rows")

        cache = self._batch_b1_cache
        if cache is None:
            cc = np.array(self.col_cuts, dtype=np.int32)
            sos = np.ascontiguousarray(self.src_of_stored, dtype=np.int32)
            wm_b1, wl_b1 = compute_widths(
                cc,
                max_grid_row_nnz=min(self.n_cols, int(self._info["max_grid_row_nnz"])),
                max_value=max(1, self.max_value),
                tile_height=1,
            )
            lay_b1 = Layout(
                n_rows=max(1, B),
                n_cols=self.n_cols,
                col_cuts=cc,
                src_of_stored=sos,
                stored_of_src=np.ascontiguousarray(self.stored_of_src, dtype=np.int32),
                max_value=self.max_value,
                wm=wm_b1,
                wl=wl_b1,
                col_nnz_exact=False,
                has_row_order=False,
                tile_height=1,
            )
            id_col = np.arange(self.n_cols, dtype=np.int32)
            want_all = ((1 << self.grid_cols) - 1) if self.grid_cols < 64 else ((1 << 64) - 1)
            cache = (lay_b1, id_col, want_all)
            self._batch_b1_cache = cache
        lay_b1, id_col, want_all = cache

        sor = self.stored_of_row
        st_rows = np.ascontiguousarray(sor[rows_arr], dtype=np.int64) if sor is not None else rows_arr
        rl_b = np.empty(B, dtype=np.uint32)
        rt_b = np.empty(B, dtype=np.uint64)
        framed = M.transcode_rows(
            self._core,
            lay_b1.c_tuple(),
            lay_b1.src_of_stored,
            lay_b1.stored_of_src,
            st_rows,
            B,
            id_col,
            None,
            None,
            want_all,
            nt,
            rl_b,
            rnnz_u32,
            rt_b,
        )
        rbo_u64[0] = 0
        if B > 0:
            np.cumsum(rl_b, dtype=np.uint64, out=rbo_u64[1:])
        cur = int(rbo_u64[B])
        padded = ((cur + 7) & ~7) + 256
        if len(pay_mv) < padded:
            return -padded
        pay_u8 = np.frombuffer(pay_mv, dtype=np.uint8, count=padded)
        if cur > 0:
            pay_u8[:cur] = np.frombuffer(memoryview(framed)[HEADER_BYTES : HEADER_BYTES + cur], dtype=np.uint8)
        pay_u8[cur:padded] = 0
        return padded

    def __reduce__(self) -> tuple[Any, ...]:
        self._check_open()
        if self._mmap_path is not None:
            return (_reconstruct_store_mmap, (str(self._mmap_path),))
        d_len = self._data_logical_len
        a_len = self._aux_len
        d_mv_full = memoryview(self._data_buf).cast("B")
        a_mv_full = memoryview(self._aux_buf).cast("B")
        if type(self._data_buf).__module__.startswith("torch") and len(d_mv_full) >= d_len + PAD_BYTES:
            d_arg: Any = self._data_buf
        else:
            d_arr = np.empty(d_len + PAD_BYTES, dtype=np.uint8)
            d_arr[d_len:] = 0
            if d_len > 0:
                d_arr[:d_len] = np.frombuffer(d_mv_full[:d_len], dtype=np.uint8)
            d_arg = d_arr
        if type(self._aux_buf).__module__.startswith("torch") and len(a_mv_full) >= a_len + PAD_BYTES:
            a_arg: Any = self._aux_buf
        else:
            a_arr = np.empty(a_len + PAD_BYTES, dtype=np.uint8)
            a_arr[a_len:] = 0
            if a_len > 0:
                a_arr[:a_len] = np.frombuffer(a_mv_full[:a_len], dtype=np.uint8)
            a_arg = a_arr
        return (_reconstruct_store_buffers, (d_arg, a_arg, d_len, a_len))

    # ------------------------------------------------------------------
    # Matrix & Tile Grid Properties
    # ------------------------------------------------------------------

    @property
    def core(self) -> CoreStore:
        self._check_open()
        return self._core

    @property
    def info(self) -> dict[str, Any]:
        return self._info

    @property
    def n_rows(self) -> int:
        return int(self._info["n_rows"])

    @property
    def n_cols(self) -> int:
        return int(self._info["n_cols"])

    @property
    def shape(self) -> tuple[int, int]:
        return (int(self._info["n_rows"]), int(self._info["n_cols"]))

    @property
    def nnz(self) -> int:
        return int(self._info["nnz"])

    @property
    def payload_bytes(self) -> int:
        return int(self._info["payload_bytes"])

    @property
    def data_bytes(self) -> int:
        return self._data_logical_len

    @property
    def aux_bytes(self) -> int:
        return self._aux_len

    @property
    def c_heap_bytes(self) -> int:
        return int(self._info["c_heap_bytes"])

    @property
    def nbytes(self) -> int:
        """Total compressed serialized size (`data` + `aux` framed streams) in bytes."""
        return self._data_logical_len + self._aux_len

    @property
    def max_value(self) -> int:
        return int(self._info["max_value"])

    @property
    def col_nnz_exact(self) -> bool:
        return bool(self._info["col_nnz_exact"])

    @property
    def has_row_order(self) -> bool:
        return bool(self._info["has_row_order"])

    @property
    def col_cuts(self) -> tuple[int, ...]:
        return tuple(self._info["col_cuts"])

    @property
    def tile_height(self) -> int:
        return int(self._info["tile_height"])

    @property
    def tile_height_shift(self) -> int:
        return int(self._info["tile_height_shift"])

    @property
    def tile_widths(self) -> tuple[int, ...]:
        cuts = self._info["col_cuts"]
        return tuple(int(cuts[i + 1] - cuts[i]) for i in range(len(cuts) - 1))

    @property
    def grid_rows(self) -> int:
        return int(self._info["grid_rows"])

    @property
    def grid_cols(self) -> int:
        return int(self._info["grid_cols"])

    @property
    def tile_grid_shape(self) -> tuple[int, int]:
        return (self.grid_rows, self.grid_cols)

    @property
    def wm(self) -> tuple[int, ...]:
        return tuple(self._info["wm"])

    @property
    def wl(self) -> tuple[int, ...]:
        return tuple(self._info["wl"])

    @property
    def _has_cached_row_nnz(self) -> bool:
        return self.tile_height == 1 or "row_nnz_stored" in self._meta_cache

    @property
    def _has_cached_row_sum(self) -> bool:
        return self.tile_height == 1 or "row_sum_stored" in self._meta_cache

    def memory_breakdown(self) -> dict[str, int]:
        """Return exact in-RAM byte accounting (`data_bytes`, `aux_bytes`, `c_heap_bytes`, `total_bytes`)."""
        c_heap = int(self._info.get("c_heap_bytes", 0))
        return {
            "data_bytes": self._data_logical_len,
            "aux_bytes": self._aux_len,
            "c_heap_bytes": c_heap,
            "total_bytes": self._data_logical_len + self._aux_len + c_heap,
        }

    def framed_data_view(self) -> memoryview:
        """Return a read-only zero-copy `memoryview` of the framed `SSCMDAT\\x01` stream (`data_logical_len` bytes)."""
        self._check_open()
        return memoryview(self._data_buf).cast("B")[: self._data_logical_len]

    def payload_view(self) -> memoryview:
        """Return a read-only zero-copy `memoryview` of the raw record payload bytes (excluding 64B header)."""
        self._check_open()
        return memoryview(self._data_buf).cast("B")[HEADER_BYTES : self._data_logical_len]

    def framed_aux_view(self) -> memoryview:
        """Return a read-only zero-copy `memoryview` of the framed `SSCMAUX\\x01` stream (`aux_bytes` bytes)."""
        self._check_open()
        return memoryview(self._aux_buf).cast("B")[: self._aux_len]

    @property
    def provenance(self) -> dict[str, Any] | None:
        """Return decoded `SSCMAUX\\x01` Section 6 provenance JSON dictionary, or `None` if absent."""
        self._check_open()
        aux_mv = self.framed_aux_view()
        if len(aux_mv) < 536:
            return None
        sec_len = struct.unpack_from("<7Q", aux_mv, 464)
        if sec_len[6] == 0:
            return None
        off6 = 536 + sum(sec_len[:6])
        sec6 = bytes(aux_mv[off6 : off6 + sec_len[6]])
        raw = sec6.rstrip(b"\x00")
        if not raw or (len(sec6) - len(raw)) >= 8 or b"\x00" in raw:
            raise CorruptFormatError("Corrupt SSCMAUX Section 6 provenance padding")
        try:
            obj = json.loads(raw.decode("utf-8"))
        except (UnicodeDecodeError, json.JSONDecodeError) as exc:
            raise CorruptFormatError("Corrupt SSCMAUX Section 6 provenance UTF-8 JSON") from exc
        if not isinstance(obj, dict):
            raise CorruptFormatError("SSCMAUX Section 6 provenance must be a JSON object")
        return obj

    def validate(self, nthreads: int | None = None) -> None:
        """Run deep parallel bitstream verification over every compressed grid-row record."""
        self._check_open()
        nt = get_num_threads() if nthreads is None else max(1, int(nthreads))
        self._core.validate(nt)

    def _get_col_perms(self) -> tuple[np.ndarray, np.ndarray]:
        self._check_open()
        cached = self._meta_cache.get("col_perms")
        if cached is not None:
            return cached
        G = self.n_cols
        src = np.empty(G, dtype=np.int32)
        st = np.empty(G, dtype=np.int32)
        if G > 0:
            self._core.fill_metadata(None, None, None, None, src, st, None, None)
        src.setflags(write=False)
        st.setflags(write=False)
        pair = (src, st)
        self._meta_cache["col_perms"] = pair
        return pair

    @property
    def src_of_stored(self) -> np.ndarray:
        return self._get_col_perms()[0]

    @property
    def stored_of_src(self) -> np.ndarray:
        return self._get_col_perms()[1]

    @property
    def layout(self) -> Layout:
        self._check_open()
        cached = self._meta_cache.get("layout")
        if cached is not None:
            return cached
        lay = Layout(
            n_rows=self.n_rows,
            n_cols=self.n_cols,
            col_cuts=np.array(self.col_cuts, dtype=np.int32),
            src_of_stored=self.src_of_stored,
            stored_of_src=self.stored_of_src,
            max_value=self.max_value,
            wm=np.array(self.wm, dtype=np.uint8),
            wl=np.array(self.wl, dtype=np.uint8),
            col_nnz_exact=self.col_nnz_exact,
            has_row_order=self.has_row_order,
            tile_height=self.tile_height,
        )
        self._meta_cache["layout"] = lay
        return lay

    @property
    def grid_row_byte_off(self) -> np.ndarray:
        self._check_open()
        cached = self._meta_cache.get("grid_row_byte_off")
        if cached is not None:
            return cached
        out = np.empty(self.grid_rows + 1, dtype=np.uint64)
        self._core.fill_metadata(out, None, None, None, None, None, None, None)
        out.setflags(write=False)
        self._meta_cache["grid_row_byte_off"] = out
        return out

    @property
    def grid_row_nnz(self) -> np.ndarray:
        self._check_open()
        if self.tile_height == 1:
            return self.row_nnz_stored
        cached = self._meta_cache.get("grid_row_nnz")
        if cached is not None:
            return cached
        out = np.empty(self.grid_rows, dtype=np.uint32)
        if self.grid_rows > 0:
            self._core.fill_metadata(None, out, None, None, None, None, None, None)
        out.setflags(write=False)
        self._meta_cache["grid_row_nnz"] = out
        return out

    @property
    def grid_row_sum(self) -> np.ndarray:
        self._check_open()
        if self.tile_height == 1:
            return self.row_sum_stored
        cached = self._meta_cache.get("grid_row_sum")
        if cached is not None:
            return cached
        out = np.empty(self.grid_rows, dtype=np.uint64)
        if self.grid_rows > 0:
            self._core.fill_metadata(None, None, out, None, None, None, None, None)
        out.setflags(write=False)
        self._meta_cache["grid_row_sum"] = out
        return out

    @property
    def row_nnz_stored(self) -> np.ndarray:
        self._check_open()
        cached = self._meta_cache.get("row_nnz_stored")
        if cached is not None:
            return cached
        out = np.empty(self.n_rows, dtype=np.uint32)
        if self.n_rows > 0:
            self._core.fill_metadata(None, out, None, None, None, None, None, None, get_num_threads())
        out.setflags(write=False)
        self._meta_cache["row_nnz_stored"] = out
        return out

    @property
    def row_sum_stored(self) -> np.ndarray:
        self._check_open()
        cached = self._meta_cache.get("row_sum_stored")
        if cached is not None:
            return cached
        out = np.empty(self.n_rows, dtype=np.uint64)
        if self.n_rows > 0:
            self._core.fill_metadata(None, None, out, None, None, None, None, None, get_num_threads())
        out.setflags(write=False)
        self._meta_cache["row_sum_stored"] = out
        return out

    @property
    def col_nnz_stored(self) -> np.ndarray:
        self._check_open()
        cached = self._meta_cache.get("col_nnz_stored")
        if cached is not None:
            return cached
        out = np.empty(self.n_cols, dtype=np.uint64)
        if self.n_cols > 0:
            self._core.fill_metadata(None, None, None, out, None, None, None, None)
        out.setflags(write=False)
        self._meta_cache["col_nnz_stored"] = out
        return out

    @property
    def col_nnz(self) -> np.ndarray:
        """Exact per-column nonzero count in logical source column order (`uint64[n_cols]`)."""
        self._check_open()
        cached = self._meta_cache.get("col_nnz")
        if cached is not None:
            return cached
        G = self.n_cols
        if G == 0:
            out = np.empty(0, dtype=np.uint64)
        elif self.nnz == 0:
            out = np.zeros(G, dtype=np.uint64)
        elif self.col_nnz_exact:
            out = np.empty(G, dtype=np.uint64)
            out[self.src_of_stored] = self.col_nnz_stored
        else:
            cv = M.CoreView(self._core, self.n_rows, G, None, None, M.VT_F64, None, None, None, None, None, None)
            cnt_i64 = np.zeros(G, dtype=np.int64)
            M.reduce(cv, nz_only=False, nthreads=get_num_threads(), col_nnz=cnt_i64)
            out = cnt_i64.view(np.uint64)
        out.setflags(write=False)
        self._meta_cache["col_nnz"] = out
        return out

    def _get_row_perms(self) -> tuple[np.ndarray | None, np.ndarray | None]:
        self._check_open()
        if not self.has_row_order:
            return None, None
        cached = self._meta_cache.get("row_perms")
        if cached is not None:
            return cached
        N = self.n_rows
        ros = np.empty(N, dtype=np.int64)
        sor = np.empty(N, dtype=np.int64)
        if N > 0:
            self._core.fill_metadata(None, None, None, None, None, None, ros, sor)
        ros.setflags(write=False)
        sor.setflags(write=False)
        pair = (ros, sor)
        self._meta_cache["row_perms"] = pair
        return pair

    @property
    def row_of_stored(self) -> np.ndarray | None:
        return self._get_row_perms()[0]

    @property
    def stored_of_row(self) -> np.ndarray | None:
        return self._get_row_perms()[1]

    @property
    def row_nnz(self) -> np.ndarray:
        """Per-row nonzero count in logical row order (`uint32[n_rows]`)."""
        self._check_open()
        sor = self.stored_of_row
        if sor is None:
            return self.row_nnz_stored
        cached = self._meta_cache.get("row_nnz")
        if cached is not None:
            return cached
        out = self.row_nnz_stored[sor]
        out.setflags(write=False)
        self._meta_cache["row_nnz"] = out
        return out

    @property
    def row_sum(self) -> np.ndarray:
        """Per-row count sum in logical row order (`uint64[n_rows]`)."""
        self._check_open()
        sor = self.stored_of_row
        if sor is None:
            return self.row_sum_stored
        cached = self._meta_cache.get("row_sum")
        if cached is not None:
            return cached
        out = self.row_sum_stored[sor]
        out.setflags(write=False)
        self._meta_cache["row_sum"] = out
        return out

    def scan_raw(self, col_mask: np.ndarray | None = None) -> dict[str, np.ndarray]:
        """Single-pass raw count scanner returning exact row and column count moments."""
        self._check_open()
        G = self.n_cols
        N = self.n_rows
        mask_arr = None
        if col_mask is not None:
            m = np.asarray(col_mask, dtype=np.bool_)
            if m.ndim != 1 or len(m) != G:
                raise ValueError(f"col_mask must be a 1D boolean array of length {G}")
            mask_arr = np.ascontiguousarray(m.view(np.uint8))

        cnnz = np.zeros(G, dtype=np.uint64)
        csum = np.zeros(G, dtype=np.uint64)
        csumsq = np.zeros(G, dtype=np.float64)
        rmsum = np.zeros(N, dtype=np.uint64) if mask_arr is not None else None
        M.scan_raw(self._core, mask_arr, get_num_threads(), cnnz, csum, csumsq, rmsum)
        rnnz = self.row_nnz.copy()
        rsum = self.row_sum.copy()
        res: dict[str, np.ndarray] = {
            "row_nnz": rnnz,
            "row_sum": rsum,
            "col_nnz": cnnz,
            "col_sum": csum,
            "col_sumsq": csumsq,
        }
        if rmsum is not None:
            res["row_mask_sum"] = rmsum
        return res
