"""Immutable in-memory `Store` wrapper around `sscm._lib.CoreStore` (`SSCM` v1.0).

`Store` owns self-contained, validated `SSCMDAT\\x01` and `SSCMAUX\\x01` byte streams in RAM (making zero
assumptions about external HDF5 or Zarr buffer lifetimes). Multiple `SSCMMatrix` views or `AnnData` layers
can share the same `Store` safely across threads without copying compressed records.
"""

from __future__ import annotations

from functools import cached_property
from typing import Any

import numpy as np

from ._lib import CoreStore, PAD_BYTES, SscmBytes, M
from ._plan import Layout
from ._threads import get_num_threads


def _reconstruct_store_mmap(path: Any) -> Store:
    from pathlib import Path

    from ._backed import _open_sscm_dir_mmap_store

    _, st = _open_sscm_dir_mmap_store(Path(path), verify_checksum=False)
    return st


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
    """Validated, immutable in-memory `SSCM` compressed count store."""

    def __init__(
        self,
        data_buf: SscmBytes | bytes | memoryview | np.ndarray,
        aux_buf: SscmBytes | bytes | memoryview | np.ndarray,
        *,
        data_logical_len: int | None = None,
        aux_logical_len: int | None = None,
        verify_checksum: bool = True,
        validate_records: bool = False,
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
        if validate_records:
            self._core.validate_records(get_num_threads())

        self._info: dict[str, Any] = self._core.info()
        self._data_buf = data_buf
        self._aux_buf = aux_buf
        self._aux_len = int(self._info["aux_bytes"])
        self._data_logical_len = int(data_logical_len)
        self._mmap_path: Any = None

    def _share_torch_memory_inplace(self) -> None:
        """Promote in-RAM framed buffers to POSIX shared-memory `torch.uint8` tensors (`c_heap_bytes == 0`).

        Allows `spawn` / `forkserver` PyTorch `DataLoader` workers to map the exact same physical pages (`1x` RAM)
        via file-descriptor passing with zero payload copy over IPC pipes. No-op for `mmap`-backed `.sscm` stores.
        """
        if self._mmap_path is not None:
            return
        try:
            import torch
        except ImportError:
            return
        if isinstance(self._data_buf, torch.Tensor) and self._data_buf.is_shared():
            return
        try:
            d_len = self._data_logical_len
            a_len = self._aux_len
            t_data = torch.empty(d_len + PAD_BYTES, dtype=torch.uint8)
            t_data[d_len:] = 0
            if d_len > 0:
                t_data[:d_len].numpy()[:] = np.frombuffer(self.framed_data_view(), dtype=np.uint8)
            t_data.share_memory_()

            t_aux = torch.empty(a_len + PAD_BYTES, dtype=torch.uint8)
            t_aux[a_len:] = 0
            if a_len > 0:
                t_aux[:a_len].numpy()[:] = np.frombuffer(self.framed_aux_view(), dtype=np.uint8)
            t_aux.share_memory_()

            new_core = CoreStore(t_data, d_len, t_aux, False, a_len)
            self._core = new_core
            self._info = new_core.info()
            self._data_buf = t_data
            self._aux_buf = t_aux
        except Exception:
            # Fall back silently if POSIX `/dev/shm` is unavailable in restricted containers
            return

    def __reduce__(self) -> tuple[Any, ...]:
        if self._mmap_path is not None:
            return (_reconstruct_store_mmap, (str(self._mmap_path),))
        d_len = self._data_logical_len
        a_len = self._aux_len
        # Preserve shared-memory `torch.Tensor` directly so `ForkingPickler` passes an FD with 0 byte copy!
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

    @property
    def core(self) -> CoreStore:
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
    def n_tile_cols(self) -> int:
        return int(self._info["n_tile_cols"])

    @property
    def ndense(self) -> int:
        return int(self._info["ndense"])

    @property
    def RG(self) -> int:
        return int(self._info["RG"])

    @property
    def band(self) -> int:
        return int(self._info["band"])

    @property
    def max_value(self) -> int:
        return int(self._info["max_value"])

    @property
    def pos_mode(self) -> int:
        return int(self._info["pos_mode"])

    @property
    def col_nnz_exact(self) -> bool:
        return bool(self._info["gene_nnz_exact"])

    @property
    def gene_nnz_exact(self) -> bool:
        return self.col_nnz_exact

    @property
    def has_row_order(self) -> bool:
        return bool(self._info["has_row_order"])

    @property
    def tile_rows(self) -> int:
        return int(self._info.get("tile_rows", 1))

    @property
    def n_tile_rows(self) -> int:
        return int(self._info.get("n_tile_rows", self.n_rows))

    @property
    def tile_col_cuts(self) -> tuple[int, ...]:
        return tuple(self._info["tile_col_cuts"])

    @property
    def tile_cols(self) -> tuple[int, ...]:
        cuts = self._info["tile_col_cuts"]
        return tuple(int(cuts[i + 1] - cuts[i]) for i in range(len(cuts) - 1))

    @property
    def wm(self) -> tuple[int, ...]:
        return tuple(self._info["wm"])

    @property
    def wl(self) -> tuple[int, ...]:
        return tuple(self._info["wl"])

    @property
    def D(self) -> int:
        cuts = self._info["tile_col_cuts"]
        nd = int(self._info["ndense"])
        return int(cuts[nd]) if (len(cuts) > 1 and nd > 0) else 0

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
        return memoryview(self._data_buf).cast("B")[: self._data_logical_len]

    def payload_view(self) -> memoryview:
        """Return a read-only zero-copy `memoryview` of the raw cell-record payload bytes (excluding 64B header)."""
        from ._lib import HEADER_BYTES

        return memoryview(self._data_buf).cast("B")[HEADER_BYTES : self._data_logical_len]

    def framed_aux_view(self) -> memoryview:
        """Return a read-only zero-copy `memoryview` of the framed `SSCMAUX\\x01` stream (`aux_bytes` bytes)."""
        return memoryview(self._aux_buf).cast("B")[: self._aux_len]

    def validate_records(self, nthreads: int | None = None) -> None:
        """Run deep parallel bitstream verification over every compressed cell record."""
        nt = get_num_threads() if nthreads is None else max(1, int(nthreads))
        self._core.validate_records(nt)

    @cached_property
    def _col_perms(self) -> tuple[np.ndarray, np.ndarray]:
        G = self.n_cols
        src = np.empty(G, dtype=np.int32)
        st = np.empty(G, dtype=np.int32)
        if G > 0:
            self._core.fill_metadata(None, None, None, None, src, st, None, None)
        src.setflags(write=False)
        st.setflags(write=False)
        return src, st

    @property
    def src_of_stored(self) -> np.ndarray:
        return self._col_perms[0]

    @property
    def stored_of_src(self) -> np.ndarray:
        return self._col_perms[1]

    @cached_property
    def layout(self) -> Layout:
        return Layout(
            n_rows=self.n_rows,
            G=self.n_cols,
            tile_col_cuts=np.array(self.tile_col_cuts, dtype=np.int32),
            src_of_stored=self.src_of_stored,
            stored_of_src=self.stored_of_src,
            RG=self.RG,
            band=self.band,
            max_value=self.max_value,
            ndense=self.ndense,
            wm=np.array(self.wm, dtype=np.uint8),
            wl=np.array(self.wl, dtype=np.uint8),
            pos_mode=self.pos_mode,
            gene_nnz_exact=self.gene_nnz_exact,
            has_row_order=self.has_row_order,
            tile_rows=self.tile_rows,
        )

    @cached_property
    def tile_row_byte_off(self) -> np.ndarray:
        out = np.empty(self.n_tile_rows + 1, dtype=np.uint64)
        self._core.fill_metadata(out, None, None, None, None, None, None, None)
        out.setflags(write=False)
        return out

    @cached_property
    def tile_row_nnz(self) -> np.ndarray:
        if self.tile_rows == 1:
            return self.row_nnz_stored
        out = np.empty(self.n_tile_rows, dtype=np.uint32)
        if self.n_tile_rows > 0:
            self._core.fill_metadata(None, out, None, None, None, None, None, None)
        out.setflags(write=False)
        return out

    @cached_property
    def tile_row_total(self) -> np.ndarray:
        if self.tile_rows == 1:
            return self.row_sum_stored
        out = np.empty(self.n_tile_rows, dtype=np.uint64)
        if self.n_tile_rows > 0:
            self._core.fill_metadata(None, None, out, None, None, None, None, None)
        out.setflags(write=False)
        return out

    @cached_property
    def row_nnz_stored(self) -> np.ndarray:
        out = np.empty(self.n_rows, dtype=np.uint32)
        if self.n_rows > 0:
            self._core.fill_metadata(None, out, None, None, None, None, None, None, get_num_threads())
        out.setflags(write=False)
        return out

    @property
    def cell_nnz_stored(self) -> np.ndarray:
        return self.row_nnz_stored

    @cached_property
    def row_sum_stored(self) -> np.ndarray:
        out = np.empty(self.n_rows, dtype=np.uint64)
        if self.n_rows > 0:
            self._core.fill_metadata(None, None, out, None, None, None, None, None, get_num_threads())
        out.setflags(write=False)
        return out

    @property
    def cell_total_stored(self) -> np.ndarray:
        return self.row_sum_stored

    @cached_property
    def col_nnz_stored(self) -> np.ndarray:
        out = np.empty(self.n_cols, dtype=np.uint64)
        if self.n_cols > 0:
            self._core.fill_metadata(None, None, None, out, None, None, None, None)
        out.setflags(write=False)
        return out

    @property
    def gene_nnz_stored(self) -> np.ndarray:
        return self.col_nnz_stored

    @cached_property
    def col_nnz(self) -> np.ndarray:
        """Exact per-column nonzero count in logical source column order (`uint64[G]`)."""
        G = self.n_cols
        if G == 0:
            out = np.empty(0, dtype=np.uint64)
        elif self.nnz == 0:
            out = np.zeros(G, dtype=np.uint64)
        elif self.gene_nnz_exact:
            out = np.empty(G, dtype=np.uint64)
            out[self.src_of_stored] = self.col_nnz_stored
        else:
            cv = M.CoreView(self._core, self.n_rows, G, None, None, M.VT_F64, None, None, None, None, None, None)
            cnt_i64 = np.zeros(G, dtype=np.int64)
            M.reduce(cv, nz_only=False, nthreads=get_num_threads(), col_nnz=cnt_i64)
            out = cnt_i64.view(np.uint64)
        out.setflags(write=False)
        return out

    @property
    def gene_nnz(self) -> np.ndarray:
        return self.col_nnz

    @cached_property
    def _row_perms(self) -> tuple[np.ndarray | None, np.ndarray | None]:
        if not self.has_row_order:
            return None, None
        N = self.n_rows
        ros = np.empty(N, dtype=np.int64)
        sor = np.empty(N, dtype=np.int64)
        if N > 0:
            self._core.fill_metadata(None, None, None, None, None, None, ros, sor)
        ros.setflags(write=False)
        sor.setflags(write=False)
        return ros, sor

    @property
    def row_of_stored(self) -> np.ndarray | None:
        return self._row_perms[0]

    @property
    def stored_of_row(self) -> np.ndarray | None:
        return self._row_perms[1]

    @cached_property
    def row_nnz(self) -> np.ndarray:
        """Per-row nonzero count in logical row order (`uint32[N]`)."""
        sor = self.stored_of_row
        if sor is None:
            return self.row_nnz_stored
        out = self.row_nnz_stored[sor]
        out.setflags(write=False)
        return out

    @property
    def cell_nnz(self) -> np.ndarray:
        return self.row_nnz

    @cached_property
    def row_sum(self) -> np.ndarray:
        """Per-row count sum in logical row order (`uint64[N]`)."""
        sor = self.stored_of_row
        if sor is None:
            return self.row_sum_stored
        out = self.row_sum_stored[sor]
        out.setflags(write=False)
        return out

    @property
    def cell_total(self) -> np.ndarray:
        return self.row_sum

    def scan_raw(self, col_mask: np.ndarray | None = None) -> dict[str, np.ndarray]:
        """Single-pass raw count scanner returning domain-neutral keys plus zero-copy single-cell aliases."""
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
            "cell_nnz": rnnz,
            "cell_total": rsum,
            "gene_nnz": cnnz,
            "gene_sum": csum,
            "gene_sumsq": csumsq,
        }
        if rmsum is not None:
            res["row_mask_sum"] = rmsum
        return res
