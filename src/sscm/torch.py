"""PyTorch / ML minibatch Dataset and async H2D / VRAM DataLoader for `sscm` (`sscm.torch`).

Supports all four single-cell ML batch formats:
- `mode="dense", cols=None` (`T1`): full-feature dense batch `[B, G]`.
- `mode="dense", cols=hvg_idx` (`T2` / `T3`): HVG-subsetted dense batch `[B, len(cols)]` (skipping unused tiles!).
- `mode="csr"` (`T4_csr`): sparse CSR batch (`torch.sparse_csr_tensor` when `as_torch=True`, else `(indptr, indices, data)`).
- `mode="tokens"` (`T4_tok`): jagged padded foundation-model token batch `(gene_ids, values, lengths)` (`-1` / `0.0` pad).

Supports three memory/streaming execution strategies (`residence`):
- `"vram"`: Entire compressed `Store` (~2 GB at 1M cells) resides in GPU VRAM; batches decode on a prefetch CUDA stream
  at 5M–9M cells/s with zero PCIe traffic per epoch.
- `"stream"`: Compressed `Store` stays in host RAM (0 B of `Store` in VRAM); `M.pack_batch_records` gathers only the `B`
  compressed cell records (~2–10 MB for `B=4096`) into double-buffered pinned host memory, copies them asynchronously
  over PCIe on a dedicated CUDA prefetch stream, and decodes directly on GPU warps while the model runs step `t`.
- `"cpu"`: Multi-threaded CPU decode into pinned host buffers + async H2D transfer (works on CPU-only machines and
  serves as an empirical comparison baseline against `"stream"` and `"vram"`).
"""

from __future__ import annotations

from collections.abc import Iterator, Mapping, Sequence
from dataclasses import dataclass
from importlib.util import find_spec
from typing import Any, Literal, NamedTuple

import numpy as np

from ._lib import M
from ._matrix import SSCMMatrix
from ._threads import get_num_threads
from .cuda._backend import CupyBackend, EmuBackend, get_backend, wrap_cuda_stream
from .cuda._device_matrix import DeviceSSCMMatrix, decode_packed_batch


class TokenBatch(NamedTuple):
    """Jagged padded foundation-model token batch `(col_ids, values, lengths)` (`-1` / `0.0` pad)."""

    col_ids: Any
    values: Any
    lengths: Any

    @property
    def gene_ids(self) -> Any:
        """Backward-compatible single-cell alias for `col_ids`."""
        return self.col_ids


def _has_torch() -> bool:
    return find_spec("torch") is not None


def _import_torch():
    try:
        import torch

        return torch
    except ImportError as exc:
        raise ImportError(
            "PyTorch tensor output requires PyTorch (`pip install sscm[torch]`), or pass `as_torch=False`."
        ) from exc


def _cpu_pack_tokens(
    mat: SSCMMatrix,
    rows: np.ndarray,
    max_tokens: int | None,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """CPU reference / fallback token batch builder (`T4_tok`, `-1` / `0.0f` padded)."""
    sub = mat[rows]
    csr = sub.tocsr()
    B = int(csr.shape[0])
    ip = csr.indptr
    raw_lens = (ip[1:] - ip[:-1]).astype(np.int32)
    if B == 0:
        return np.empty((0, 0), dtype=np.int32), np.empty((0, 0), dtype=np.float32), np.empty(0, dtype=np.int32)
    cap = int(raw_lens.max(initial=0)) if max_tokens is None else int(max_tokens)
    width = max(cap, 1) if max_tokens is None else max(int(max_tokens), 0)
    lengths = np.minimum(raw_lens, width).astype(np.int32)
    tok_ids = np.full((B, width), -1, dtype=np.int32)
    tok_vals = np.zeros((B, width), dtype=np.float32)
    if width > 0:
        idx = csr.indices.astype(np.int32, copy=False)
        dat = csr.data.astype(np.float32, copy=False)
        for b in range(B):
            L = int(lengths[b])
            if L > 0:
                s0 = int(ip[b])
                tok_ids[b, :L] = idx[s0 : s0 + L]
                tok_vals[b, :L] = dat[s0 : s0 + L]
    return tok_ids, tok_vals, lengths


def _cupy_or_np_to_torch(arr: Any, *, device: Any = None, non_blocking: bool = True) -> Any:
    torch = _import_torch()
    if hasattr(arr, "__dlpack__") and not isinstance(arr, np.ndarray):
        return torch.from_dlpack(arr)
    t = torch.from_numpy(np.ascontiguousarray(arr))
    if device is not None:
        dev = torch.device(device)
        if dev.type == "cuda":
            t = t.pin_memory().to(dev, non_blocking=non_blocking)
        else:
            t = t.to(dev)
    return t


@dataclass
class EpochLoaderStats:
    """Telemetry recorded by `SSCMDataLoader` across the most recent epoch."""

    batches: int = 0
    cells: int = 0
    h2d_payload_bytes: int = 0
    residence: str = "cpu"


class SSCMDataset:
    """Map-style dataset wrapping `SSCMMatrix` with PyTorch 2.x batch-level `__getitems__` support."""

    def __init__(
        self,
        matrix: SSCMMatrix,
        *,
        cols: Sequence[int] | np.ndarray | None = None,
        mode: Literal["dense", "csr", "tokens"] = "dense",
        max_tokens: int | None = None,
        obs_tensors: Mapping[str, Any] | None = None,
        dtype: Any = None,
        as_torch: bool | None = None,
    ) -> None:
        if not isinstance(matrix, SSCMMatrix):
            matrix = SSCMMatrix(matrix)
        if matrix._T:
            matrix = matrix.copy()
        self.matrix = matrix if cols is None else matrix[:, cols]
        if dtype is not None:
            self.matrix = self.matrix.astype(dtype)
        self.mode = mode
        self.max_tokens = max_tokens
        self.obs_tensors = dict(obs_tensors) if obs_tensors is not None else None
        self.as_torch = _has_torch() if as_torch is None else bool(as_torch)
        if self.as_torch:
            _ = _import_torch()

    def __len__(self) -> int:
        return int(self.matrix.shape[0])

    def __getitem__(self, idx: int) -> Any:
        batch = self.__getitems__([int(idx)])
        if self.obs_tensors is not None:
            x_part, obs_part = batch
            obs_single = {k: v[0] for k, v in obs_part.items()}
            if self.mode == "tokens":
                return TokenBatch(x_part[0][0], x_part[1][0], x_part[2][0]), obs_single
            if self.mode == "dense":
                return x_part[0], obs_single
            return x_part, obs_single
        if self.mode == "tokens":
            return TokenBatch(batch[0][0], batch[1][0], batch[2][0])
        if self.mode == "dense":
            return batch[0]
        return batch

    def __getitems__(self, indices: Sequence[int] | np.ndarray) -> Any:
        rows = np.ascontiguousarray(indices, dtype=np.int64)
        if self.mode == "dense":
            arr = self.matrix[rows].toarray()
            out_x = _cupy_or_np_to_torch(arr) if self.as_torch else arr
        elif self.mode == "csr":
            csr = self.matrix[rows].tocsr()
            if self.as_torch:
                torch = _import_torch()
                out_x = torch.sparse_csr_tensor(
                    torch.from_numpy(np.ascontiguousarray(csr.indptr, dtype=np.int64)),
                    torch.from_numpy(np.ascontiguousarray(csr.indices, dtype=np.int32)),
                    torch.from_numpy(np.ascontiguousarray(csr.data)),
                    size=csr.shape,
                )
            else:
                out_x = (
                    np.ascontiguousarray(csr.indptr, dtype=np.int64),
                    np.ascontiguousarray(csr.indices, dtype=np.int32),
                    np.ascontiguousarray(csr.data),
                )
        elif self.mode == "tokens":
            ids, vals, lens = _cpu_pack_tokens(self.matrix, rows, self.max_tokens)
            if self.as_torch:
                out_x = TokenBatch(_cupy_or_np_to_torch(ids), _cupy_or_np_to_torch(vals), _cupy_or_np_to_torch(lens))
            else:
                out_x = TokenBatch(ids, vals, lens)
        else:
            raise ValueError(f"Unknown mode={self.mode!r}; expected 'dense', 'csr', or 'tokens'")

        if self.obs_tensors is None:
            return out_x

        obs_batch: dict[str, Any] = {}
        for k, v in self.obs_tensors.items():
            if hasattr(v, "index_select") and self.as_torch:
                torch = _import_torch()
                obs_batch[k] = v.index_select(0, torch.from_numpy(rows).to(v.device))
            else:
                arr_v = np.asarray(v)[rows]
                obs_batch[k] = _cupy_or_np_to_torch(arr_v) if self.as_torch else arr_v
        return out_x, obs_batch


class SSCMDataLoader:
    """High-throughput minibatch DataLoader for `SSCMMatrix` & `DeviceSSCMMatrix` (`vram`, `stream`, or `cpu`)."""

    def __init__(
        self,
        matrix: SSCMMatrix | DeviceSSCMMatrix,
        *,
        batch_size: int = 1024,
        shuffle: bool = True,
        drop_last: bool = False,
        seed: int = 0,
        cols: Sequence[int] | np.ndarray | None = None,
        mode: Literal["dense", "csr", "tokens"] = "dense",
        max_tokens: int | None = None,
        obs_tensors: Mapping[str, Any] | None = None,
        residence: Literal["auto", "vram", "stream", "cpu"] = "auto",
        device: str | int | None = None,
        max_vram_store_bytes: int = 6 << 30,
        dtype: Any = None,
        backend: str | CupyBackend | EmuBackend | None = None,
        as_torch: bool | None = None,
    ) -> None:
        if batch_size <= 0:
            raise ValueError(f"batch_size must be >= 1, got {batch_size}")
        if mode not in ("dense", "csr", "tokens"):
            raise ValueError(f"mode must be 'dense', 'csr', or 'tokens', got {mode!r}")

        self.batch_size = int(batch_size)
        self.shuffle = bool(shuffle)
        self.drop_last = bool(drop_last)
        self.seed = int(seed)
        self._epoch = 0
        self.mode = mode
        self.max_tokens = max_tokens
        self.as_torch = _has_torch() if as_torch is None else bool(as_torch)
        if self.as_torch:
            _ = _import_torch()

        if isinstance(matrix, DeviceSSCMMatrix):
            cpu_mat = matrix.to_cpu()
            in_dev_mat: DeviceSSCMMatrix | None = matrix
        elif isinstance(matrix, SSCMMatrix):
            cpu_mat = matrix
            in_dev_mat = None
        else:
            cpu_mat = SSCMMatrix(matrix)
            in_dev_mat = None

        if cpu_mat._T:
            cpu_mat = cpu_mat.copy()
            in_dev_mat = None

        if dtype is not None:
            cpu_mat = cpu_mat.astype(dtype)
            if in_dev_mat is not None:
                in_dev_mat = in_dev_mat.astype(dtype)

        self._cols_h: np.ndarray | None = None
        if cols is not None:
            c_arr = np.asarray(cols)
            if c_arr.dtype == np.bool_:
                self._cols_h = np.flatnonzero(c_arr).astype(np.int64)
            else:
                self._cols_h = np.ascontiguousarray(c_arr, dtype=np.int64)
            if mode == "tokens":
                # Compact column-subsetted matrix once so token IDs reflect `[0, len(cols))`
                cpu_mat = cpu_mat[:, self._cols_h].copy()
                in_dev_mat = None
                self._cols_h = None

        # Resolve device & backend
        dev_id = 0
        if isinstance(device, int):
            dev_id = int(device)
            dev_str = f"cuda:{dev_id}"
        elif isinstance(device, str):
            dev_str = device.strip()
            if dev_str.startswith("cuda:"):
                dev_id = int(dev_str.split(":", 1)[1])
        elif in_dev_mat is not None and in_dev_mat.backend.is_gpu:
            dev_id = in_dev_mat.backend.device_id
            dev_str = f"cuda:{dev_id}"
        else:
            from .cuda import is_available as cuda_is_available

            dev_str = "cuda:0" if cuda_is_available() else "cpu"

        self.device_str = dev_str
        self.device_id = dev_id

        if backend is not None:
            self._backend: CupyBackend | EmuBackend | None = get_backend(backend, device_id=dev_id)
        elif in_dev_mat is not None:
            self._backend = in_dev_mat.backend
        elif residence != "cpu" and dev_str.startswith("cuda"):
            self._backend = get_backend("cupy", device_id=dev_id)
        else:
            self._backend = None

        # Resolve `residence`
        if residence == "auto":
            if self._backend is None:
                eff_res = "cpu"
            elif in_dev_mat is not None or cpu_mat.store.nbytes <= int(max_vram_store_bytes):
                eff_res = "vram"
            else:
                eff_res = "stream"
        else:
            eff_res = residence

        if eff_res in ("vram", "stream") and self._backend is None:
            raise RuntimeError(
                f"residence={eff_res!r} requires a CUDA GPU (or `backend='emu'`), but device={dev_str!r}."
            )

        # In `stream` mode, compact row/col-sliced or multi-formula views once on CPU; multi-row Tile stores
        # (`tile_rows > 1`) stay compact in host RAM and transcode only the active minibatch on the fly!
        if eff_res == "stream" and (
            cpu_mat._row_idx is not None
            or cpu_mat._col_idx is not None
            or cpu_mat._multi is not None
        ):
            cpu_mat = cpu_mat.copy()

        self.residence = eff_res
        self.cpu_matrix = cpu_mat
        self.n_obs, self.n_vars = cpu_mat.shape
        if self._cols_h is not None:
            self.out_vars = len(self._cols_h)
        else:
            self.out_vars = self.n_vars

        self.dev_matrix: DeviceSSCMMatrix | None = None
        if eff_res == "vram":
            assert self._backend is not None
            self.dev_matrix = (
                in_dev_mat if in_dev_mat is not None else DeviceSSCMMatrix(cpu_mat, backend=self._backend)
            )

        # Static layout device arrays for `residence="stream"` (~few KB in VRAM, 0 B of cell payload!)
        self._stream_meta: dict[str, Any] | None = None
        if eff_res == "stream":
            assert self._backend is not None
            st = cpu_mat.store
            tile_col_cuts_h = np.array(st.tile_col_cuts, dtype=np.int32)
            sos_h = np.ascontiguousarray(st.src_of_stored, dtype=np.int32)
            if st.tile_rows > 1:
                from ._plan import Layout, compute_widths

                wm_b1, wl_b1 = compute_widths(
                    tile_col_cuts_h,
                    st.ndense,
                    max_row_nnz=min(st.n_cols, int(st._info["max_tile_row_nnz"])),
                    max_value=max(1, st.max_value),
                    tile_rows=1,
                )
                lay_b1: Any = Layout(
                    n_rows=max(1, self.batch_size),
                    G=st.n_cols,
                    tile_col_cuts=tile_col_cuts_h,
                    src_of_stored=sos_h,
                    stored_of_src=np.ascontiguousarray(st.stored_of_src, dtype=np.int32),
                    RG=st.RG,
                    band=st.band,
                    max_value=st.max_value,
                    ndense=st.ndense,
                    wm=wm_b1,
                    wl=wl_b1,
                    pos_mode=st.pos_mode,
                    gene_nnz_exact=False,
                    has_row_order=False,
                    tile_rows=1,
                )
                id_col: np.ndarray | None = np.arange(st.n_cols, dtype=np.int32)
                want_all = ((1 << st.n_tile_cols) - 1) if st.n_tile_cols < 64 else ((1 << 64) - 1)
            else:
                wm_b1 = np.array(st.wm, dtype=np.uint8)
                wl_b1 = np.array(st.wl, dtype=np.uint8)
                lay_b1 = None
                id_col = None
                want_all = 0
            self._stream_meta = {
                "wm_arr": self._backend.asarray(wm_b1),
                "wl_arr": self._backend.asarray(wl_b1),
                "tile_col_cuts": self._backend.asarray(tile_col_cuts_h),
                "src_of_stored": self._backend.asarray(sos_h),
                "tile_col_cuts_h": tile_col_cuts_h,
                "src_of_stored_h": sos_h,
                "G": st.n_cols,
                "n_tile_cols": st.n_tile_cols,
                "ndense": st.ndense,
                "lay_b1": lay_b1,
                "id_col": id_col,
                "want_all": want_all,
            }

        self.obs_tensors = dict(obs_tensors) if obs_tensors is not None else None
        self._obs_dev: dict[str, Any] | None = None
        if self.obs_tensors is not None and self.as_torch and self.device_str.startswith("cuda") and eff_res == "vram":
            torch = _import_torch()
            tdev = torch.device(self.device_str)
            self._obs_dev = {
                k: (v.to(tdev) if hasattr(v, "to") else torch.as_tensor(np.asarray(v), device=tdev))
                for k, v in self.obs_tensors.items()
            }

        self.last_epoch_stats = EpochLoaderStats(residence=eff_res)

    def __len__(self) -> int:
        if self.n_obs == 0:
            return 0
        if self.drop_last:
            return self.n_obs // self.batch_size
        return (self.n_obs + self.batch_size - 1) // self.batch_size

    def _batch_slices(self) -> list[np.ndarray]:
        if self.n_obs == 0:
            return []
        if self.shuffle:
            rng = np.random.default_rng(self.seed + self._epoch)
            order = rng.permutation(self.n_obs).astype(np.int64)
        else:
            order = np.arange(self.n_obs, dtype=np.int64)
        self._epoch += 1

        batches: list[np.ndarray] = []
        B = self.batch_size
        limit = (self.n_obs // B) * B if self.drop_last else self.n_obs
        for i in range(0, limit, B):
            batches.append(np.ascontiguousarray(order[i : min(i + B, self.n_obs)]))
        return batches

    def _wrap_output(self, raw_out: Any, nslot: int, *, non_blocking: bool = True) -> Any:
        if not self.as_torch:
            if self.mode == "tokens":
                ids, vals, lens = raw_out
                return TokenBatch(ids, vals, lens)
            return raw_out
        torch = _import_torch()
        target_dev = torch.device(self.device_str) if self.device_str.startswith("cuda") else torch.device("cpu")

        if self.mode == "dense":
            return _cupy_or_np_to_torch(raw_out, device=target_dev, non_blocking=non_blocking)
        if self.mode == "csr":
            ip, ix, iv = raw_out
            t_ip = _cupy_or_np_to_torch(ip, device=target_dev, non_blocking=non_blocking)
            t_ix = _cupy_or_np_to_torch(ix, device=target_dev, non_blocking=non_blocking)
            t_iv = _cupy_or_np_to_torch(iv, device=target_dev, non_blocking=non_blocking)
            return torch.sparse_csr_tensor(t_ip, t_ix, t_iv, size=(nslot, self.out_vars))
        ids, vals, lens = raw_out
        return TokenBatch(
            _cupy_or_np_to_torch(ids, device=target_dev, non_blocking=non_blocking),
            _cupy_or_np_to_torch(vals, device=target_dev, non_blocking=non_blocking),
            _cupy_or_np_to_torch(lens, device=target_dev, non_blocking=non_blocking),
        )

    def _gather_obs(self, rows: np.ndarray, *, stream: Any = None) -> dict[str, Any] | None:
        if self.obs_tensors is None:
            return None
        if self._obs_dev is not None and self.as_torch:
            torch = _import_torch()
            tdev = torch.device(self.device_str)
            if stream is not None:
                with torch.cuda.stream(stream):
                    r_t = torch.from_numpy(rows).pin_memory().to(tdev, non_blocking=True)
                    return {k: v.index_select(0, r_t) for k, v in self._obs_dev.items()}
            r_t = torch.from_numpy(rows).to(tdev)
            return {k: v.index_select(0, r_t) for k, v in self._obs_dev.items()}

        out: dict[str, Any] = {}
        for k, v in self.obs_tensors.items():
            arr = np.asarray(v)[rows]
            if self.as_torch:
                out[k] = _cupy_or_np_to_torch(
                    arr,
                    device=self.device_str if self.device_str.startswith("cuda") else "cpu",
                    non_blocking=True,
                )
            else:
                out[k] = arr
        return out

    def _finalize_item(self, x_out: Any, obs_out: dict[str, Any] | None) -> Any:
        return x_out if obs_out is None else (x_out, obs_out)

    def __iter__(self) -> Iterator[Any]:
        batches = self._batch_slices()
        stats = EpochLoaderStats(residence=self.residence)
        self.last_epoch_stats = stats
        if not batches:
            return

        if self.residence == "vram":
            yield from self._iter_vram(batches, stats)
        elif self.residence == "stream":
            yield from self._iter_stream(batches, stats)
        else:
            yield from self._iter_cpu(batches, stats)

    def _decode_vram_one(self, rows: np.ndarray, *, stream: Any = None) -> tuple[Any, dict[str, Any] | None]:
        assert self.dev_matrix is not None
        check_err = stream is None
        if self.mode == "dense":
            raw = self.dev_matrix.read_dense(rows, cols=self._cols_h, stream=stream, check_errors=check_err)
        elif self.mode == "csr":
            raw = self.dev_matrix.read_csr(rows, cols=self._cols_h, stream=stream, check_errors=check_err)
        else:
            raw = self.dev_matrix.read_tokens(rows, max_tokens=self.max_tokens, stream=stream, check_errors=check_err)
        x_out = self._wrap_output(raw, len(rows))
        obs_out = self._gather_obs(rows, stream=stream)
        return x_out, obs_out

    def _iter_vram(self, batches: list[np.ndarray], stats: EpochLoaderStats) -> Iterator[Any]:
        assert self._backend is not None
        use_cuda_prefetch = (
            self._backend.is_gpu
            and self.as_torch
            and self.device_str.startswith("cuda")
            and self.mode == "dense"
            and len(batches) > 1
        )
        if not use_cuda_prefetch:
            for rows in batches:
                x_out, obs_out = self._decode_vram_one(rows, stream=None)
                stats.batches += 1
                stats.cells += len(rows)
                yield self._finalize_item(x_out, obs_out)
            return

        torch = _import_torch()
        tdev = torch.device(self.device_str)
        prefetch_stream = torch.cuda.Stream(device=tdev)
        slot_main_ev = [torch.cuda.Event(), torch.cuda.Event()]
        slot_hold: list[Any] = [None, None]

        try:
            # Kick off batch 0 on `prefetch_stream`
            with torch.cuda.stream(prefetch_stream), self._backend.stream_context(prefetch_stream):
                next_pair = self._decode_vram_one(batches[0], stream=prefetch_stream)

            for idx in range(len(batches)):
                main_stream = torch.cuda.current_stream(tdev)
                main_stream.wait_stream(prefetch_stream)
                cur_x, cur_obs = next_pair
                cur_slot = idx % 2
                rows_cur = batches[idx]
                stats.batches += 1
                stats.cells += len(rows_cur)

                if idx + 1 < len(batches):
                    nxt_slot = (idx + 1) % 2
                    if idx + 1 >= 2:
                        prefetch_stream.wait_event(slot_main_ev[nxt_slot])
                        slot_hold[nxt_slot] = None
                    with torch.cuda.stream(prefetch_stream), self._backend.stream_context(prefetch_stream):
                        next_pair = self._decode_vram_one(batches[idx + 1], stream=prefetch_stream)

                slot_hold[cur_slot] = (cur_x, cur_obs)
                yield self._finalize_item(cur_x, cur_obs)
                slot_main_ev[cur_slot].record(torch.cuda.current_stream(tdev))
        finally:
            prefetch_stream.synchronize()
            slot_hold[0] = None
            slot_hold[1] = None

    def _iter_stream(self, batches: list[np.ndarray], stats: EpochLoaderStats) -> Iterator[Any]:
        """Double-buffered pinned-host compressed record gather -> async H2D -> on-GPU warp decode!"""
        assert self._backend is not None and self._stream_meta is not None
        st = self.cpu_matrix.store
        nt = get_num_threads()
        meta = self._stream_meta

        avg_row_bytes = max(64, int(st.payload_bytes / max(st.n_rows, 1)))
        init_cap = max(65536, int(self.batch_size * avg_row_bytes * 2) + 1024)
        lay_b1 = meta["lay_b1"]
        rlen_tmp = np.empty(max(self.batch_size, 1), dtype=np.uint32) if lay_b1 is not None else None
        ctot_tmp = np.empty(max(self.batch_size, 1), dtype=np.uint64) if lay_b1 is not None else None

        def _pack_batch(rows_arr: np.ndarray, dst_u8: np.ndarray, rbo_out: np.ndarray, cnnz_out: np.ndarray) -> int:
            if lay_b1 is None:
                return int(M.pack_batch_records(st.core, rows_arr, dst_u8, rbo_out, cnnz_out, nt))
            from ._lib import HEADER_BYTES

            nb = len(rows_arr)
            st_rows = np.ascontiguousarray(st.stored_of_row[rows_arr], dtype=np.int64) if st.stored_of_row is not None else rows_arr
            assert rlen_tmp is not None and ctot_tmp is not None
            rl_b = rlen_tmp[:nb]
            ct_b = ctot_tmp[:nb]
            framed = M.transcode_rows(
                st.core,
                lay_b1,
                lay_b1.src_of_stored,
                lay_b1.stored_of_src,
                st_rows,
                nb,
                meta["id_col"],
                None,
                None,
                meta["want_all"],
                nt,
                rl_b,
                cnnz_out,
                ct_b,
            )
            rbo_out[0] = 0
            if nb > 0:
                np.cumsum(rl_b, out=rbo_out[1:])
            cur = int(rbo_out[nb])
            padded = ((cur + 7) & ~7) + 256
            if len(dst_u8) < padded:
                return -padded
            if cur > 0:
                dst_u8[:cur] = np.frombuffer(memoryview(framed)[HEADER_BYTES : HEADER_BYTES + cur], dtype=np.uint8)
            dst_u8[cur:padded] = 0
            return padded

        use_gpu_pinned = self._backend.is_gpu and self.as_torch and self.device_str.startswith("cuda")

        if not use_gpu_pinned:
            # EmuBackend or non-torch CuPy streaming path
            host_buf = np.empty(init_cap, dtype=np.uint8)
            for rows in batches:
                B = len(rows)
                rbo_h = np.empty(B + 1, dtype=np.uint64)
                cnnz_h = np.empty(max(B, 1), dtype=np.uint32)
                nbytes = _pack_batch(rows, host_buf, rbo_h, cnnz_h[:B])
                if nbytes < 0:
                    host_buf = np.empty(-nbytes + 4096, dtype=np.uint8)
                    nbytes = _pack_batch(rows, host_buf, rbo_h, cnnz_h[:B])
                stats.h2d_payload_bytes += nbytes + rbo_h.nbytes + (B * 4)
                stats.batches += 1
                stats.cells += B

                nwords = nbytes // 8
                W_d = self._backend.asarray(host_buf[:nbytes].view(np.uint64))
                rbo_d = self._backend.asarray(rbo_h)
                cnnz_d = self._backend.asarray(cnnz_h[:B])
                raw = decode_packed_batch(
                    self._backend,
                    W_batch=W_d,
                    nwords=nwords,
                    rbo_batch=rbo_d,
                    cell_nnz_batch=cnnz_d,
                    wm_arr=meta["wm_arr"],
                    wl_arr=meta["wl_arr"],
                    tile_col_cuts=meta["tile_col_cuts"],
                    src_of_stored=meta["src_of_stored"],
                    src_of_stored_h=meta["src_of_stored_h"],
                    tile_col_cuts_h=meta["tile_col_cuts_h"],
                    G=meta["G"],
                    n_tile_cols=meta["n_tile_cols"],
                    ndense=meta["ndense"],
                    nslot=B,
                    mode=self.mode,
                    pipe=self.cpu_matrix._pipe,
                    batch_rows_h=rows,
                    cols_h=self._cols_h,
                    max_tokens=self.max_tokens,
                    dtype=self.cpu_matrix.dtype,
                    stream=None,
                    check_errors=True,
                )
                x_out = self._wrap_output(raw, B)
                obs_out = self._gather_obs(rows)
                yield self._finalize_item(x_out, obs_out)
            return

        # Real CUDA GPU + PyTorch double-buffered pinned-host async H2D streaming!
        torch = _import_torch()
        cp = self._backend.cp
        tdev = torch.device(self.device_str)
        prefetch_stream = torch.cuda.Stream(device=tdev)

        # Two pinned host slots + two GPU staging slots + `h2d_done` events protecting pinned buffers!
        pin_pay = [torch.empty(init_cap, dtype=torch.uint8, pin_memory=True) for _ in range(2)]
        pin_rbo = [np.empty(self.batch_size + 1, dtype=np.uint64) for _ in range(2)]
        pin_cnnz = [np.empty(max(self.batch_size, 1), dtype=np.uint32) for _ in range(2)]
        gpu_pay = [torch.empty(init_cap, dtype=torch.uint8, device=tdev) for _ in range(2)]
        slot_events = [torch.cuda.Event() for _ in range(2)]

        def _stage_and_decode(slot: int, rows: np.ndarray, *, async_mode: bool) -> tuple[Any, dict[str, Any] | None]:
            slot_events[slot].synchronize()  # Wait until previous H2D DMA from `pin_pay[slot]` completed
            B = len(rows)
            rbo_h = pin_rbo[slot][: B + 1]
            cnnz_h = pin_cnnz[slot][:B]
            p_buf = pin_pay[slot]
            nbytes = _pack_batch(rows, p_buf.numpy(), rbo_h, cnnz_h)
            if nbytes < 0:
                need = -nbytes + 65536
                pin_pay[slot] = p_buf = torch.empty(need, dtype=torch.uint8, pin_memory=True)
                gpu_pay[slot] = torch.empty(need, dtype=torch.uint8, device=tdev)
                nbytes = _pack_batch(rows, p_buf.numpy(), rbo_h, cnnz_h)

            stats.h2d_payload_bytes += nbytes + rbo_h.nbytes + cnnz_h.nbytes
            stm = prefetch_stream if async_mode else None

            if async_mode:
                with torch.cuda.stream(prefetch_stream), self._backend.stream_context(prefetch_stream):
                    g_slice = gpu_pay[slot][:nbytes]
                    g_slice.copy_(p_buf[:nbytes], non_blocking=True)
                    slot_events[slot].record(prefetch_stream)
                    W_d = cp.from_dlpack(g_slice).view(cp.uint64)
                    rbo_d = cp.asarray(rbo_h)
                    cnnz_d = cp.asarray(cnnz_h)
                    raw = decode_packed_batch(
                        self._backend,
                        W_batch=W_d,
                        nwords=nbytes // 8,
                        rbo_batch=rbo_d,
                        cell_nnz_batch=cnnz_d,
                        wm_arr=meta["wm_arr"],
                        wl_arr=meta["wl_arr"],
                        tile_col_cuts=meta["tile_col_cuts"],
                        src_of_stored=meta["src_of_stored"],
                        src_of_stored_h=meta["src_of_stored_h"],
                        tile_col_cuts_h=meta["tile_col_cuts_h"],
                        G=meta["G"],
                        n_tile_cols=meta["n_tile_cols"],
                        ndense=meta["ndense"],
                        nslot=B,
                        mode=self.mode,
                        pipe=self.cpu_matrix._pipe,
                        batch_rows_h=rows,
                        cols_h=self._cols_h,
                        max_tokens=self.max_tokens,
                        dtype=self.cpu_matrix.dtype,
                        stream=prefetch_stream,
                        check_errors=False,
                    )
                    x_out = self._wrap_output(raw, B)
                    obs_out = self._gather_obs(rows, stream=prefetch_stream)
                return x_out, obs_out

            # Synchronous CSR / variable-length token mode (host reads `tot_nnz` / `d_max_tok`)
            g_slice = gpu_pay[slot][:nbytes]
            g_slice.copy_(p_buf[:nbytes], non_blocking=False)
            with cp.cuda.Device(self.device_id):
                W_d = cp.from_dlpack(g_slice).view(cp.uint64)
                rbo_d = cp.asarray(rbo_h)
                cnnz_d = cp.asarray(cnnz_h)
            raw = decode_packed_batch(
                self._backend,
                W_batch=W_d,
                nwords=nbytes // 8,
                rbo_batch=rbo_d,
                cell_nnz_batch=cnnz_d,
                wm_arr=meta["wm_arr"],
                wl_arr=meta["wl_arr"],
                tile_col_cuts=meta["tile_col_cuts"],
                src_of_stored=meta["src_of_stored"],
                src_of_stored_h=meta["src_of_stored_h"],
                tile_col_cuts_h=meta["tile_col_cuts_h"],
                G=meta["G"],
                n_tile_cols=meta["n_tile_cols"],
                ndense=meta["ndense"],
                nslot=B,
                mode=self.mode,
                pipe=self.cpu_matrix._pipe,
                batch_rows_h=rows,
                cols_h=self._cols_h,
                max_tokens=self.max_tokens,
                dtype=self.cpu_matrix.dtype,
                stream=stm,
                check_errors=True,
            )
            return self._wrap_output(raw, B), self._gather_obs(rows)

        async_ok = self.mode == "dense" or (self.mode == "tokens" and self.max_tokens is not None)
        if not async_ok or len(batches) == 1:
            for i, rows in enumerate(batches):
                x_out, obs_out = _stage_and_decode(i % 2, rows, async_mode=False)
                stats.batches += 1
                stats.cells += len(rows)
                yield self._finalize_item(x_out, obs_out)
            return

        slot_main_ev = [torch.cuda.Event(), torch.cuda.Event()]
        slot_hold: list[Any] = [None, None]
        try:
            next_pair = _stage_and_decode(0, batches[0], async_mode=True)
            for idx in range(len(batches)):
                main_stream = torch.cuda.current_stream(tdev)
                main_stream.wait_stream(prefetch_stream)
                cur_x, cur_obs = next_pair
                cur_slot = idx % 2
                stats.batches += 1
                stats.cells += len(batches[idx])
                if idx + 1 < len(batches):
                    nxt_slot = (idx + 1) % 2
                    if idx + 1 >= 2:
                        prefetch_stream.wait_event(slot_main_ev[nxt_slot])
                        slot_hold[nxt_slot] = None
                    next_pair = _stage_and_decode(nxt_slot, batches[idx + 1], async_mode=True)
                slot_hold[cur_slot] = (cur_x, cur_obs)
                yield self._finalize_item(cur_x, cur_obs)
                slot_main_ev[cur_slot].record(torch.cuda.current_stream(tdev))
        finally:
            prefetch_stream.synchronize()
            slot_hold[0] = None
            slot_hold[1] = None

    def _iter_cpu(self, batches: list[np.ndarray], stats: EpochLoaderStats) -> Iterator[Any]:
        mat = self.cpu_matrix if self._cols_h is None else self.cpu_matrix[:, self._cols_h]
        for rows in batches:
            B = len(rows)
            if self.mode == "dense":
                arr = mat[rows].toarray()
                stats.h2d_payload_bytes += arr.nbytes if self.device_str.startswith("cuda") else 0
                raw: Any = arr
            elif self.mode == "csr":
                csr = mat[rows].tocsr()
                ip = np.ascontiguousarray(csr.indptr, dtype=np.int64)
                ix = np.ascontiguousarray(csr.indices, dtype=np.int32)
                iv = np.ascontiguousarray(csr.data)
                if self.device_str.startswith("cuda"):
                    stats.h2d_payload_bytes += ip.nbytes + ix.nbytes + iv.nbytes
                raw = (ip, ix, iv)
            else:
                ids, vals, lens = _cpu_pack_tokens(mat, rows, self.max_tokens)
                if self.device_str.startswith("cuda"):
                    stats.h2d_payload_bytes += ids.nbytes + vals.nbytes + lens.nbytes
                raw = (ids, vals, lens)

            stats.batches += 1
            stats.cells += B
            x_out = self._wrap_output(raw, B)
            obs_out = self._gather_obs(rows)
            yield self._finalize_item(x_out, obs_out)


__all__ = [
    "TokenBatch",
    "SSCMDataset",
    "SSCMDataLoader",
    "EpochLoaderStats",
]
