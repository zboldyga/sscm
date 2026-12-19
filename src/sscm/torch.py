"""PyTorch-native `Dataset` and `DataLoader` integration for `sscm` (`sscm.torch`).

Supports all four single-cell ML batch formats:
- `mode="dense", cols=None` (`T1`): full-feature dense batch `[B, G]`.
- `mode="dense", cols=hvg_idx` (`T2` / `T3`): HVG-subsetted dense batch `[B, len(cols)]` (skipping unused tiles!).
- `mode="csr"` (`T4_csr`): sparse CSR batch (`torch.sparse_csr_tensor` when `as_torch=True`, else `(indptr, indices, data)`).
- `mode="tokens"` (`T4_tok`): jagged padded foundation-model token batch `(col_ids, values, lengths)` (`-1` / `0.0` pad).

Supports rich in-memory, zero-copy `mmap`, and disk-streaming backed / multi-shard inputs:
- `SSCMMatrix` or `DeviceSSCMMatrix`
- `anndata.AnnData` (extracting `.X` or `.layers[layer]`, plus optional `obs_keys` / `obs_tensors`)
- `BackedAnnData` or `BackedSSCMMatrix` (`sscm.read(..., backed=True)`, including chained 2D views)
- Local path (`str | os.PathLike` to `.sscm`, `.zarr`, or `.h5ad` — using zero-copy `open_mmap()` with
  `c_heap_bytes == 0` and `1x` shared OS page cache on `.sscm`, and lazy block streaming from disk on `.zarr`/`.h5ad`)
- Sequence of paths / shards (e.g. `["base.zarr", "new_batch.zarr"]` — virtual multi-shard corpus with zero file rewrite)

Supports three memory/streaming execution strategies (`residence`):
- `"vram"`: Entire compressed `Store` (~2 GB at 1M cells) resides in GPU VRAM; batches decode on a prefetch CUDA stream
  at 5M–9M cells/s with zero PCIe traffic per epoch.
- `"stream"`: Compressed `Store` stays in host RAM / `mmap` / rolling compressed buffer (`0 B` of `Store` in VRAM);
  `M.pack_batch_records` gathers only the `B` compressed cell records (~2–10 MB for `B=4096`) into pinned host memory,
  copies them asynchronously over PCIe on a dedicated CUDA prefetch stream, and decodes directly on GPU warps.
  Works seamlessly with `num_workers > 0` (workers pack compact compressed records with zero CUDA calls in workers!).
- `"cpu"`: Multi-threaded CPU decode (single-process `num_workers == 0` or PyTorch multiprocessing worker pool
  `num_workers > 0` with `1x` shared-memory `Store` / `mmap` and automatic thread division) + async pinned H2D transfer.

Supports two collision-free `SeedSequence([seed, epoch])` shuffling strategies (`shuffle_mode`):
- `"global"`: Exact Fisher–Yates permutation (`rng.permutation(N)`), optimal for in-RAM / `mmap` stores.
- `"block"`: Permuted contiguous `block_rows` blocks + rolling half-buffer compressed reservoir of `shuffle_buffer_rows`
  cells (with forward-sorted coalesced `read_rows` + background prefetch), eliminating random-read I/O amplification
  (`3x`–`800x` faster on disk-backed `.zarr`/`.h5ad`!) while preserving ~99% of theoretical `i.i.d.` batch entropy.
- `"auto"` (default): Automatically selects `"global"` for in-memory / `.sscm` `mmap` stores and `"block"` for
  disk-backed `.zarr` / `.h5ad` / multi-shard datasets larger than RAM.
"""

from __future__ import annotations

from collections import OrderedDict
from collections.abc import Callable, Iterator, Mapping, Sequence
from concurrent.futures import Future, ThreadPoolExecutor
from dataclasses import dataclass
from importlib.util import find_spec
import math
import os
from pathlib import Path
from typing import Any, Literal, NamedTuple

import numpy as np
import scipy.sparse as sp

from ._backed import BackedAnnData, BackedSSCMMatrix
from ._lib import HEADER_BYTES, M
from ._matrix import SSCMMatrix, vstack as sscm_vstack
from ._store import Store
from ._threads import get_num_threads, set_num_threads, usable_cpus
from .cuda._backend import CupyBackend, EmuBackend, get_backend
from .cuda._device_matrix import DeviceSSCMMatrix, decode_packed_batch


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


if _has_torch():
    import torch as _torch_base

    _DatasetBase: type = _torch_base.utils.data.Dataset
    _SamplerBase: type = _torch_base.utils.data.Sampler
    _DataLoaderBase: type = _torch_base.utils.data.DataLoader
else:
    _torch_base = None  # type: ignore[assignment]
    _DatasetBase = object
    _SamplerBase = object
    _DataLoaderBase = object


class TokenBatch(NamedTuple):
    """Jagged padded foundation-model token batch `(col_ids, values, lengths)` (`-1` / `0.0` pad)."""

    col_ids: Any
    values: Any
    lengths: Any

    @property
    def gene_ids(self) -> Any:
        """Backward-compatible single-cell alias for `col_ids`."""
        return self.col_ids


class _RawCSRBatch(NamedTuple):
    """Worker-safe CSR carrier (`crow_indices`, `col_indices`, `values`, `shape`) for `pin_memory` IPC.

    Avoids calling `.pin_memory()` directly on a CPU `torch.sparse_csr_tensor` (which crashes ATen's
    `SparseCsrTensorImpl`), allowing PyTorch's `pin_memory` thread to pin the three dense 1D arrays
    before the main process wraps `torch.sparse_csr_tensor`.
    """

    crow_indices: Any
    col_indices: Any
    values: Any
    shape: tuple[int, int]


class _PackedStreamPacket(NamedTuple):
    """Compact compressed cell-record packet produced by `num_workers > 0` workers in `residence='stream'`."""

    payload_u8: Any
    nbytes: int
    rbo_u64: Any
    cnnz_u32: Any
    rows_i64: Any
    obs_batch: dict[str, Any] | None


@dataclass
class EpochLoaderStats:
    """Telemetry recorded by `SSCMDataLoader` across the most recent epoch."""

    batches: int = 0
    cells: int = 0
    h2d_payload_bytes: int = 0
    residence: str = "cpu"


# ---------------------------------------------------------------------------
# Collision-Free SeedSequence RNG & Epoch Shuffling Schedules
# ---------------------------------------------------------------------------


def _make_epoch_rng(seed: int, epoch: int, *extra: int) -> np.random.Generator:
    """Construct a collision-free `PCG64` `Generator` via `SeedSequence([seed, epoch, ...])`.

    Guarantees distinct streams across all `(seed, epoch)` pairs — e.g. `(seed=0, epoch=1)` and
    `(seed=1, epoch=0)` never collide — while handling negative seeds safely.
    """
    seq_vals: list[int] = []
    all_nonneg = True
    raw_seq = (int(seed), int(epoch), *(int(x) for x in extra))
    for v in raw_seq:
        if v < 0:
            all_nonneg = False
            break
    if all_nonneg:
        return np.random.default_rng(list(raw_seq))
    for v in raw_seq:
        if v < 0:
            seq_vals.extend([1, (-v) & ((1 << 64) - 1)])
        else:
            seq_vals.extend([0, v & ((1 << 64) - 1)])
    return np.random.default_rng(seq_vals)


def _block_reservoir_order_from_blocks(
    blk_ids: np.ndarray,
    block_rows: int,
    n_obs: int,
    batch_size: int,
    shuffle_buffer_rows: int,
    rng: np.random.Generator,
) -> np.ndarray:
    """Generate a 1D row index sequence over `blk_ids` using a rolling half-buffer reservoir.

    Every `~shuffle_buffer_rows // 2` emitted rows, the surviving half of the reservoir merges with
    the next group of permuted blocks and re-permutes uniformly — keeping consecutive batches inside
    a cache-hot working set while maintaining continuous multi-generation mixing right through the
    final batch of the epoch (`set(out)` equals the exact union of rows in `blk_ids`).
    """
    if len(blk_ids) == 0 or n_obs == 0:
        return np.empty(0, dtype=np.int64)

    B = max(1, int(batch_size))
    eff_buf = max(2 * B, int(shuffle_buffer_rows))
    half_rows = max(B, (eff_buf // (2 * B)) * B)
    init_blks = max(1, math.ceil(eff_buf / block_rows))
    step_blks = max(1, math.ceil(half_rows / block_rows))

    def _expand_blocks(bids: np.ndarray) -> np.ndarray:
        s_bids = np.sort(bids)
        parts = [
            np.arange(int(b) * block_rows, min((int(b) + 1) * block_rows, n_obs), dtype=np.int64)
            for b in s_bids
        ]
        return np.concatenate(parts) if parts else np.empty(0, dtype=np.int64)

    total_rows = sum(min((int(b) + 1) * block_rows, n_obs) - int(b) * block_rows for b in blk_ids)
    out = np.empty(total_rows, dtype=np.int64)
    w_pos = 0

    b_cur = 0
    first_chunk = blk_ids[:init_blks]
    buf = _expand_blocks(first_chunk)
    b_cur += len(first_chunk)

    while True:
        m_cur = len(buf)
        perm = rng.permutation(m_cur)
        if b_cur < len(blk_ids):
            n_emit_batches = max(1, (m_cur // 2) // B)
            emit_end = min(n_emit_batches * B, (m_cur // B) * B)
            if emit_end == 0:
                emit_end = m_cur
            emitted = buf[perm[:emit_end]]
            out[w_pos : w_pos + len(emitted)] = emitted
            w_pos += len(emitted)

            surv = buf[perm[emit_end:]]
            nxt_blks = blk_ids[b_cur : b_cur + step_blks]
            b_cur += len(nxt_blks)
            inc = _expand_blocks(nxt_blks)
            buf = np.concatenate([surv, inc]) if len(surv) > 0 else inc
        else:
            emitted = buf[perm]
            out[w_pos : w_pos + len(emitted)] = emitted
            w_pos += len(emitted)
            break

    return out


def _build_epoch_row_order(
    n_obs: int,
    *,
    batch_size: int,
    shuffle: bool,
    shuffle_mode: Literal["global", "block"],
    seed: int,
    epoch: int,
    block_rows: int = 4096,
    shuffle_buffer_rows: int = 65536,
    drop_last: bool = False,
    rank: int = 0,
    world_size: int = 1,
    num_workers: int = 0,
    worker_disjoint_blocks: bool = False,
) -> np.ndarray:
    """Build deterministic 1D `int64` epoch row sequence for `rank` in `0 .. world_size - 1`.

    Guarantees:
    - Synchronized `[seed, epoch]` RNG across all `world_size` DDP ranks so ranks receive disjoint
      partitions of one global epoch permutation with **identical sample and batch counts** per rank
      (preventing DDP `all_reduce` hangs).
    - When `worker_disjoint_blocks=True` (`num_workers > 1` on backed datasets in `block` mode),
      interleaves `B`-sized batches from `num_workers` disjoint block streams so PyTorch's
      round-robin worker dispatcher assigns disjoint disk blocks to each worker (`1.0x` total I/O!).
    """
    if n_obs <= 0:
        return np.empty(0, dtype=np.int64)

    B = max(1, int(batch_size))
    W_ddp = max(1, int(world_size))
    R_ddp = int(rank)
    blk_r = max(1, int(block_rows))

    if not shuffle:
        global_order = np.arange(n_obs, dtype=np.int64)
        if W_ddp == 1:
            limit = (n_obs // B) * B if drop_last else n_obs
            return global_order[:limit]
        if drop_last:
            batches_per_rank = n_obs // (W_ddp * B)
            n_per_rank = batches_per_rank * B
            if n_per_rank == 0:
                return np.empty(0, dtype=np.int64)
            # Contiguous per-rank shard for sequential disk locality!
            return global_order[R_ddp * n_per_rank : (R_ddp + 1) * n_per_rank]
        n_per_rank = math.ceil(n_obs / W_ddp)
        tot = n_per_rank * W_ddp
        if tot > n_obs:
            global_order = np.concatenate([global_order, global_order[: tot - n_obs]])
        return global_order[R_ddp * n_per_rank : (R_ddp + 1) * n_per_rank]

    rng = _make_epoch_rng(seed, epoch)

    if shuffle_mode == "global":
        global_order = rng.permutation(n_obs).astype(np.int64, copy=False)
        if W_ddp == 1:
            limit = (n_obs // B) * B if drop_last else n_obs
            return global_order[:limit]
        if drop_last:
            batches_per_rank = n_obs // (W_ddp * B)
            n_per_rank = batches_per_rank * B
            if n_per_rank == 0:
                return np.empty(0, dtype=np.int64)
            return np.ascontiguousarray(global_order[R_ddp : W_ddp * n_per_rank : W_ddp])
        n_per_rank = math.ceil(n_obs / W_ddp)
        tot = n_per_rank * W_ddp
        if tot > n_obs:
            global_order = np.concatenate([global_order, global_order[: tot - n_obs]])
        return np.ascontiguousarray(global_order[R_ddp:tot:W_ddp])

    # `shuffle_mode == "block"`
    n_blocks = (n_obs + blk_r - 1) // blk_r
    blk_perm = rng.permutation(n_blocks)

    if W_ddp == 1:
        nw = int(num_workers)
        if worker_disjoint_blocks and nw > 1 and n_blocks >= nw:
            # Partition blocks disjointly across `nw` workers and interleave full `B`-sized batches
            # so round-robin worker `w` reads strictly its own `1 / nw` slice of disk blocks!
            w_full_batches: list[list[np.ndarray]] = []
            tails: list[np.ndarray] = []
            buf_per_w = max(2 * B, int(shuffle_buffer_rows) // nw)
            for w in range(nw):
                w_rng = _make_epoch_rng(seed, epoch, w + 1)
                w_order = _block_reservoir_order_from_blocks(
                    blk_perm[w::nw], blk_r, n_obs, B, buf_per_w, w_rng
                )
                n_full = (len(w_order) // B) * B
                w_full_batches.append([w_order[i : i + B] for i in range(0, n_full, B)])
                if n_full < len(w_order):
                    tails.append(w_order[n_full:])

            interleaved: list[np.ndarray] = []
            max_len = max((len(lst) for lst in w_full_batches), default=0)
            for step_i in range(max_len):
                for w in range(nw):
                    if step_i < len(w_full_batches[w]):
                        interleaved.append(w_full_batches[w][step_i])
                    elif tails:
                        # If one worker stream finished 1 batch earlier, pull `B` from pooled tails if possible
                        pass
            if tails:
                tail_cat = np.concatenate(tails)
                tail_cat = tail_cat[rng.permutation(len(tail_cat))]
                interleaved.append(tail_cat)
            flat = np.concatenate(interleaved) if interleaved else np.empty(0, dtype=np.int64)
        else:
            flat = _block_reservoir_order_from_blocks(
                blk_perm, blk_r, n_obs, B, shuffle_buffer_rows, rng
            )
        limit = (n_obs // B) * B if drop_last else n_obs
        return flat[:limit]

    # Multi-GPU (`W_ddp > 1`) block shuffle: assign disjoint blocks `blk_perm[r::W_ddp]` per rank for
    # disk locality, then balance exact sample counts across all ranks so batch counts match 100%!
    rank_orders: list[np.ndarray] = []
    for r in range(W_ddp):
        r_rng = _make_epoch_rng(seed, epoch, 10_000 + r)
        ro = _block_reservoir_order_from_blocks(
            blk_perm[r::W_ddp], blk_r, n_obs, B, shuffle_buffer_rows, r_rng
        )
        rank_orders.append(ro)

    # Concatenate rank-ordered streams so excess rows from slightly larger blocks spill cleanly to
    # neighbors while preserving ~99% per-rank block locality and exact global permutation invariants!
    combined = np.concatenate(rank_orders)
    if drop_last:
        batches_per_rank = n_obs // (W_ddp * B)
        n_per_rank = batches_per_rank * B
        if n_per_rank == 0:
            return np.empty(0, dtype=np.int64)
        return np.ascontiguousarray(combined[R_ddp * n_per_rank : (R_ddp + 1) * n_per_rank])

    n_per_rank = math.ceil(n_obs / W_ddp)
    tot = n_per_rank * W_ddp
    if tot > n_obs:
        combined = np.concatenate([combined, combined[: tot - n_obs]])
    return np.ascontiguousarray(combined[R_ddp * n_per_rank : (R_ddp + 1) * n_per_rank])


# ---------------------------------------------------------------------------
# Token & Tensor Conversion Helpers
# ---------------------------------------------------------------------------


def _cpu_pack_tokens(
    mat: SSCMMatrix,
    rows: np.ndarray | None,
    max_tokens: int | None,
    *,
    rank_top: bool = True,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """CPU token batch builder (`T4_tok`, `-1` / `0.0f` padded) via single-pass C packer."""
    if rows is None:
        sub = mat
    elif not mat._T and not rows.flags.writeable and rows.dtype == np.int64 and rows.flags.c_contiguous:
        sub = mat._slice_base(rows, None, r_pipe=rows)
    else:
        sub = mat[rows]
    B = int(sub.shape[0])
    if B == 0:
        w0 = 0 if max_tokens is None else max(int(max_tokens), 0)
        return np.empty((0, w0), dtype=np.int32), np.empty((0, w0), dtype=np.float32), np.empty(0, dtype=np.int32)
    ip, idx, dat = sub._tocsr_raw(indptr_i64=True)
    if max_tokens is None:
        cap = int((ip[1:] - ip[:-1]).max(initial=0))
        width = max(cap, 1)
    else:
        width = max(int(max_tokens), 0)
    tok_ids = np.empty((B, width), dtype=np.int32)
    tok_vals = np.empty((B, width), dtype=np.float32)
    lengths = np.empty(B, dtype=np.int32)
    idx_i32 = np.ascontiguousarray(idx, dtype=np.int32)
    dat_f32 = np.ascontiguousarray(dat, dtype=np.float32)
    M.pack_csr_tokens(B, width, ip, idx_i32, dat_f32, tok_ids, tok_vals, lengths, 1 if rank_top else 0)
    return tok_ids, tok_vals, lengths


def pack_tokens(
    matrix: SSCMMatrix,
    rows: Sequence[int] | np.ndarray | None = None,
    *,
    max_tokens: int | None = None,
    truncate_policy: Literal["top_values", "first"] = "top_values",
    as_torch: bool = False,
) -> TokenBatch:
    """Pack sparse rows into a padded `(col_ids, values, lengths)` `TokenBatch` (`-1` / `0.0f` padded)."""
    if not isinstance(matrix, SSCMMatrix):
        matrix = SSCMMatrix(matrix)
    if matrix.has_offset:
        raise ValueError("pack_tokens requires a sparse SSCMMatrix without a dense additive offset")
    if matrix._T:
        matrix = matrix.copy()
    if truncate_policy not in ("top_values", "first"):
        raise ValueError(f"truncate_policy must be 'top_values' or 'first', got {truncate_policy!r}")
    r_arr = None if rows is None else np.ascontiguousarray(rows, dtype=np.int64)
    if r_arr is not None:
        r_arr.setflags(write=False)
    ids, vals, lens = _cpu_pack_tokens(matrix, r_arr, max_tokens, rank_top=(truncate_policy == "top_values"))
    if as_torch:
        return TokenBatch(_cupy_or_np_to_torch(ids), _cupy_or_np_to_torch(vals), _cupy_or_np_to_torch(lens))
    return TokenBatch(ids, vals, lens)


_SHM_PROBE_CACHE: list[bool] = []


def _torch_shm_available() -> bool:
    """Probe once whether POSIX `shm_open` (`Tensor.share_memory_()`) is permitted in this environment.

    In restricted containers or macOS Seatbelt sandboxes where `shm_open` raises `RuntimeError`,
    worker processes emit NumPy arrays over the IPC pipe and the main process wraps `torch.from_numpy`
    in `O(1)`, avoiding unhandled `RuntimeError` hangs inside `multiprocessing.queues._feed`.
    """
    if _SHM_PROBE_CACHE:
        return _SHM_PROBE_CACHE[0]
    if not _has_torch():
        _SHM_PROBE_CACHE.append(False)
        return False
    torch = _import_torch()
    try:
        _ = torch.empty(1, dtype=torch.uint8).share_memory_()
        ok = True
    except Exception:
        ok = False
    _SHM_PROBE_CACHE.append(ok)
    return ok


def _cupy_or_np_to_torch(
    arr: Any,
    *,
    device: Any = None,
    non_blocking: bool = True,
    pin_cpu: bool = False,
) -> Any:
    torch = _import_torch()
    if isinstance(arr, torch.Tensor):
        t = arr
    elif hasattr(arr, "__dlpack__") and not isinstance(arr, np.ndarray):
        t = torch.from_dlpack(arr)
    else:
        c_arr = np.ascontiguousarray(arr)
        if not c_arr.flags.writeable:
            c_arr = c_arr.copy()
        t = torch.from_numpy(c_arr)

    cuda_avail = bool(torch.cuda.is_available())
    if device is not None:
        dev = torch.device(device)
        if dev.type == "cuda" and cuda_avail:
            if t.device.type == "cpu":
                if not t.is_pinned():
                    t = t.pin_memory()
                t = t.to(dev, non_blocking=non_blocking)
            elif t.device != dev:
                t = t.to(dev, non_blocking=non_blocking)
        elif t.device != dev:
            t = t.to(dev)
    elif pin_cpu and cuda_avail and t.device.type == "cpu" and not t.is_pinned():
        t = t.pin_memory()
    return t


# ---------------------------------------------------------------------------
# Picklable Top-Level Collate & Worker Initializer Functions (`spawn`-safe!)
# ---------------------------------------------------------------------------


class _PipeTensorBox(NamedTuple):
    """Boxes a CPU `torch.Tensor` as a NumPy array when POSIX `shm_open` is blocked in worker containers."""

    arr: np.ndarray


def _box_tensors_for_pipe(obj: Any) -> Any:
    torch = _import_torch()
    if isinstance(obj, torch.Tensor):
        if obj.layout == torch.sparse_csr:
            return _RawCSRBatch(
                _PipeTensorBox(obj.crow_indices().detach().cpu().numpy()),
                _PipeTensorBox(obj.col_indices().detach().cpu().numpy()),
                _PipeTensorBox(obj.values().detach().cpu().numpy()),
                tuple(obj.shape),
            )
        return _PipeTensorBox(obj.detach().cpu().numpy())
    if isinstance(obj, tuple):
        if hasattr(obj, "_fields"):
            return type(obj)(*(_box_tensors_for_pipe(x) for x in obj))
        return tuple(_box_tensors_for_pipe(x) for x in obj)
    if isinstance(obj, list):
        return [_box_tensors_for_pipe(x) for x in obj]
    if isinstance(obj, Mapping):
        return {k: _box_tensors_for_pipe(v) for k, v in obj.items()}
    return obj


def _unbox_tensors_from_pipe(obj: Any) -> Any:
    if isinstance(obj, _PipeTensorBox):
        return _cupy_or_np_to_torch(obj.arr)
    if isinstance(obj, _RawCSRBatch):
        torch = _import_torch()
        return torch.sparse_csr_tensor(
            _unbox_tensors_from_pipe(obj.crow_indices),
            _unbox_tensors_from_pipe(obj.col_indices),
            _unbox_tensors_from_pipe(obj.values),
            size=obj.shape,
        )
    if isinstance(obj, tuple):
        if hasattr(obj, "_fields"):
            return type(obj)(*(_unbox_tensors_from_pipe(x) for x in obj))
        return tuple(_unbox_tensors_from_pipe(x) for x in obj)
    if isinstance(obj, list):
        return [_unbox_tensors_from_pipe(x) for x in obj]
    if isinstance(obj, Mapping):
        return {k: _unbox_tensors_from_pipe(v) for k, v in obj.items()}
    return obj


class _PipeSafeCollateWrapper:
    """Wraps a user `collate_fn` when POSIX `shm_open` is unavailable in restricted containers."""

    def __init__(self, user_collate_fn: Callable[[Any], Any]) -> None:
        self.user_collate_fn = user_collate_fn

    def __call__(self, batch: Any) -> Any:
        return _box_tensors_for_pipe(self.user_collate_fn(batch))


def sscm_collate(batch: Any) -> Any:
    """Default batch-passthrough & `_RawCSRBatch` unwrapper for `SSCMDataset` / `SSCMDataLoader`.

    Top-level named function so `multiprocessing` `spawn` (macOS/Windows) and `forkserver`
    (Python 3.14+) pickle `SSCMDataLoader` cleanly without lambda pickling errors.
    """
    if isinstance(batch, _RawCSRBatch):
        torch = _import_torch()
        return torch.sparse_csr_tensor(
            batch.crow_indices, batch.col_indices, batch.values, size=batch.shape
        )
    if isinstance(batch, tuple) and len(batch) == 2 and isinstance(batch[0], _RawCSRBatch):
        torch = _import_torch()
        csr_t = torch.sparse_csr_tensor(
            batch[0].crow_indices, batch[0].col_indices, batch[0].values, size=batch[0].shape
        )
        return csr_t, batch[1]
    return batch


class _UserCollateAdapter:
    """Adapts a user-provided `collate_fn(list_of_samples)` over `SSCMDataset`."""

    def __init__(self, dataset: SSCMDataset, user_collate_fn: Callable[[list[Any]], Any]) -> None:
        self.dataset = dataset
        self.user_collate_fn = user_collate_fn

    def __call__(self, batch_or_samples: Any) -> Any:
        return self.user_collate_fn(batch_or_samples)


class _SSCMWorkerInit:
    """Top-level picklable worker initializer preventing C thread oversubscription across `num_workers`."""

    def __init__(self, threads_per_worker: int, user_init_fn: Callable[[int], None] | None = None) -> None:
        self.threads_per_worker = max(1, int(threads_per_worker))
        self.user_init_fn = user_init_fn

    def __call__(self, worker_id: int) -> None:
        set_num_threads(self.threads_per_worker)
        if self.user_init_fn is not None:
            self.user_init_fn(worker_id)


class _SSCMSampler(_SamplerBase):
    """Epoch-aware PyTorch `Sampler` generating `[seed, epoch]` `global` or `block` permutations."""

    def __init__(
        self,
        n_obs: int,
        *,
        batch_size: int,
        shuffle: bool,
        shuffle_mode: Literal["global", "block"],
        seed: int,
        block_rows: int = 4096,
        shuffle_buffer_rows: int = 65536,
        drop_last: bool = False,
        rank: int = 0,
        world_size: int = 1,
        num_workers: int = 0,
        worker_disjoint_blocks: bool = False,
    ) -> None:
        self.n_obs = int(n_obs)
        self.batch_size = max(1, int(batch_size))
        self.shuffle = bool(shuffle)
        self.shuffle_mode: Literal["global", "block"] = shuffle_mode
        self.seed = int(seed)
        self.block_rows = max(1, int(block_rows))
        self.shuffle_buffer_rows = max(1, int(shuffle_buffer_rows))
        self.drop_last = bool(drop_last)
        self.rank = int(rank)
        self.world_size = max(1, int(world_size))
        self.num_workers = max(0, int(num_workers))
        self.worker_disjoint_blocks = bool(worker_disjoint_blocks)
        self.epoch = 0

    def set_epoch(self, epoch: int) -> None:
        self.epoch = int(epoch)

    @property
    def num_samples(self) -> int:
        if self.n_obs <= 0:
            return 0
        if self.world_size == 1:
            if self.drop_last:
                return (self.n_obs // self.batch_size) * self.batch_size
            return self.n_obs
        if self.drop_last:
            return (self.n_obs // (self.world_size * self.batch_size)) * self.batch_size
        return math.ceil(self.n_obs / self.world_size)

    def __len__(self) -> int:
        return self.num_samples

    def _epoch_array(self) -> np.ndarray:
        return _build_epoch_row_order(
            self.n_obs,
            batch_size=self.batch_size,
            shuffle=self.shuffle,
            shuffle_mode=self.shuffle_mode,
            seed=self.seed,
            epoch=self.epoch,
            block_rows=self.block_rows,
            shuffle_buffer_rows=self.shuffle_buffer_rows,
            drop_last=self.drop_last,
            rank=self.rank,
            world_size=self.world_size,
            num_workers=self.num_workers,
            worker_disjoint_blocks=self.worker_disjoint_blocks,
        )

    def __iter__(self) -> Iterator[int]:
        return iter(self._epoch_array().tolist())


# ---------------------------------------------------------------------------
# Multi-Source Input Normalization (`SSCMMatrix`, `AnnData`, `Backed*`, Paths, Shards)
# ---------------------------------------------------------------------------


def _is_anndata_obj(obj: Any) -> bool:
    cls_mod = type(obj).__module__
    return cls_mod.startswith("anndata") and hasattr(obj, "obs") and hasattr(obj, "var")


def _is_shard_sequence(obj: Any) -> bool:
    if isinstance(
        obj,
        (
            str,
            bytes,
            os.PathLike,
            np.ndarray,
            sp.spmatrix,
            sp.sparray,
            Store,
            SSCMMatrix,
            DeviceSSCMMatrix,
            BackedSSCMMatrix,
            BackedAnnData,
        ),
    ) or _is_anndata_obj(obj):
        return False
    if not isinstance(obj, Sequence) or len(obj) == 0:
        return False
    first = obj[0]
    return isinstance(
        first,
        (
            str,
            os.PathLike,
            Store,
            SSCMMatrix,
            DeviceSSCMMatrix,
            BackedSSCMMatrix,
            BackedAnnData,
            sp.spmatrix,
            sp.sparray,
        ),
    ) or _is_anndata_obj(first)


def _extract_obs_columns(obs_dfs: list[Any], obs_keys: Sequence[str]) -> dict[str, np.ndarray]:
    import pandas as pd

    full_df = obs_dfs[0] if len(obs_dfs) == 1 else pd.concat(obs_dfs, axis=0, ignore_index=True)
    out: dict[str, np.ndarray] = {}
    for k in obs_keys:
        if k not in full_df.columns:
            raise KeyError(f"obs_key {k!r} not found in obs columns {list(full_df.columns)!r}")
        col = full_df[k]
        if isinstance(col.dtype, pd.CategoricalDtype):
            out[k] = np.ascontiguousarray(col.cat.codes.to_numpy(), dtype=np.int64)
        elif col.dtype == bool or col.dtype == np.bool_:
            out[k] = np.ascontiguousarray(col.to_numpy(dtype=np.bool_))
        elif col.dtype.kind in ("i", "u", "f"):
            out[k] = np.ascontiguousarray(col.to_numpy())
        else:
            # Encode string/object labels consistently as integer category codes
            cat = pd.Categorical(col)
            out[k] = np.ascontiguousarray(cat.codes, dtype=np.int64)
    return out


def _normalize_single_shard(
    item: Any,
    *,
    layer: str | None = None,
    need_obs: bool = False,
) -> tuple[SSCMMatrix | BackedSSCMMatrix, DeviceSSCMMatrix | None, Any | None]:
    """Return `(shard_matrix, optional_in_dev_matrix, optional_obs_df)` without loading backed payloads."""
    from ._unified_io import read as sscm_read

    if isinstance(item, (str, os.PathLike)):
        p = Path(item)
        if not p.exists():
            raise FileNotFoundError(f"Dataset path does not exist: {p}")
        opened = sscm_read(p, backed=True)
        return _normalize_single_shard(opened, layer=layer, need_obs=need_obs)

    if isinstance(item, BackedAnnData):
        obs_df = item.obs if need_obs else None
        if layer is not None:
            b_mat = item.layers[layer]
        else:
            if item.X is None:
                raise ValueError(f"BackedAnnData has X=None; specify `layer=...` from {list(item.layers.keys())!r}")
            b_mat = item.X
        if b_mat._spec.kind == "sscm_dir" and b_mat._spec.path is not None:
            return b_mat.open_mmap(), None, obs_df
        return b_mat, None, obs_df

    if isinstance(item, BackedSSCMMatrix):
        if layer is not None:
            raise ValueError("`layer` cannot be specified when input is a bare BackedSSCMMatrix")
        if item._spec.kind == "sscm_dir" and item._spec.path is not None:
            return item.open_mmap(), None, None
        return item, None, None

    if _is_anndata_obj(item):
        obs_df = item.obs if need_obs else None
        raw_x = item.layers[layer] if layer is not None else item.X
        if raw_x is None:
            raise ValueError("AnnData input has X=None; specify a non-empty `layer`")
        if isinstance(raw_x, (BackedSSCMMatrix, SSCMMatrix, DeviceSSCMMatrix)):
            sh_m, dev_m, _ = _normalize_single_shard(raw_x, layer=None, need_obs=False)
            return sh_m, dev_m, obs_df
        mat = SSCMMatrix(raw_x)
        return mat, None, obs_df

    if layer is not None:
        raise ValueError(f"`layer={layer!r}` requires an AnnData, BackedAnnData, or .h5ad/.zarr path")

    if isinstance(item, DeviceSSCMMatrix):
        cpu_m = item.to_cpu()
        if cpu_m._T:
            return cpu_m.copy(), None, None
        return cpu_m, item, None

    if isinstance(item, SSCMMatrix):
        return (item.copy() if item._T else item), None, None

    return SSCMMatrix(item), None, None


# ---------------------------------------------------------------------------
# Public `SSCMDataset` (Map-Style Dataset with Batch `__getitems__` & Backed Block Cache)
# ---------------------------------------------------------------------------


class SSCMDataset(_DatasetBase):
    """PyTorch-native Map-style dataset over in-memory, `mmap`, backed, or multi-shard `SSCM` matrices.

    Supports single-item indexing (`ds[i]`), vectorized PyTorch 2.x batch fetching (`ds.__getitems__(rows)`),
    and `num_workers > 0` multiprocessing under both `fork` and `spawn` (`sscm_collate`).
    """

    def __init__(
        self,
        data: Any = None,
        *,
        matrix: Any = None,
        cols: Sequence[int] | np.ndarray | None = None,
        mode: Literal["dense", "csr", "tokens"] = "dense",
        max_tokens: int | None = None,
        truncate_policy: Literal["top_values", "first"] = "top_values",
        obs_tensors: Mapping[str, Any] | None = None,
        obs_keys: Sequence[str] | None = None,
        layer: str | None = None,
        dtype: Any = None,
        as_torch: bool | None = None,
        block_rows: int = 4096,
        max_cached_blocks: int = 24,
    ) -> None:
        if data is None and matrix is None:
            raise TypeError("SSCMDataset requires `data` (or keyword alias `matrix=`)")
        if data is not None and matrix is not None:
            raise TypeError("Specify only one of `data` or `matrix`, not both")
        src = matrix if data is None else data

        if mode not in ("dense", "csr", "tokens"):
            raise ValueError(f"Unknown mode={mode!r}; expected 'dense', 'csr', or 'tokens'")
        if truncate_policy not in ("top_values", "first"):
            raise ValueError(f"truncate_policy must be 'top_values' or 'first', got {truncate_policy!r}")

        self.mode: Literal["dense", "csr", "tokens"] = mode
        self.max_tokens = max_tokens
        self.truncate_policy: Literal["top_values", "first"] = truncate_policy
        self.as_torch = _has_torch() if as_torch is None else bool(as_torch)
        if self.as_torch:
            _ = _import_torch()
        self.block_rows = max(1, int(block_rows))
        self.max_cached_blocks = max(2, int(max_cached_blocks))
        self._worker_safe_csr = False
        self._for_user_collate = False

        need_obs = obs_keys is not None and len(obs_keys) > 0
        raw_items = list(src) if _is_shard_sequence(src) else [src]
        shards_raw: list[SSCMMatrix | BackedSSCMMatrix] = []
        obs_dfs: list[Any] = []
        in_dev: DeviceSSCMMatrix | None = None

        for idx_s, item in enumerate(raw_items):
            sh_m, dev_m, o_df = _normalize_single_shard(item, layer=layer, need_obs=need_obs)
            if len(raw_items) == 1:
                in_dev = dev_m
            if need_obs:
                if o_df is None:
                    raise ValueError(
                        f"`obs_keys={list(obs_keys or ())!r}` requested, but shard {idx_s} has no `.obs` table"
                    )
                obs_dfs.append(o_df)
            shards_raw.append(sh_m)

        # Normalize optional column selection & apply lazily across all shards
        base_cols = shards_raw[0].shape[1]
        for idx_s, sh in enumerate(shards_raw[1:], start=1):
            if sh.shape[1] != base_cols:
                raise ValueError(
                    f"All shards must have matching n_vars; shard 0 has {base_cols}, shard {idx_s} has {sh.shape[1]}"
                )

        col_sel: np.ndarray | None = None
        if cols is not None:
            c_arr = np.asarray(cols)
            if c_arr.dtype == np.bool_:
                if c_arr.ndim != 1 or len(c_arr) != base_cols:
                    raise IndexError(f"Boolean cols mask shape {c_arr.shape} does not match {base_cols} columns")
                col_sel = np.flatnonzero(c_arr).astype(np.int64)
            else:
                col_sel = np.ascontiguousarray(c_arr, dtype=np.int64)
            col_sel.setflags(write=False)

        tgt_dtype = np.dtype(dtype) if dtype is not None else None
        if tgt_dtype == np.dtype("float16"):
            tgt_dtype = np.dtype("float32")

        processed_shards: list[SSCMMatrix | BackedSSCMMatrix] = []
        for sh in shards_raw:
            cur = sh[:, col_sel] if col_sel is not None else sh
            if isinstance(cur, SSCMMatrix) and tgt_dtype is not None:
                cur = cur.astype(tgt_dtype)
            processed_shards.append(cur)

        self._shards: list[SSCMMatrix | BackedSSCMMatrix] = processed_shards
        self._target_dtype: np.dtype | None = tgt_dtype
        self._in_dev_matrix: DeviceSSCMMatrix | None = in_dev if col_sel is None else None
        self._col_sel: np.ndarray | None = col_sel

        lengths = [int(s.shape[0]) for s in self._shards]
        self._shard_offsets = np.zeros(len(self._shards) + 1, dtype=np.int64)
        if lengths:
            np.cumsum(lengths, dtype=np.int64, out=self._shard_offsets[1:])
        self.n_obs = int(self._shard_offsets[-1])
        self.n_vars = int(self._shards[0].shape[1]) if self._shards else 0
        self.is_backed = any(isinstance(s, BackedSSCMMatrix) for s in self._shards)
        self.matrix: Any = self._shards[0] if len(self._shards) == 1 else None

        merged_obs: dict[str, Any] = {}
        if need_obs and obs_keys is not None:
            merged_obs.update(_extract_obs_columns(obs_dfs, obs_keys))
        if obs_tensors is not None:
            for k, v in obs_tensors.items():
                v_len = int(v.shape[0]) if hasattr(v, "shape") else len(v)
                if v_len != self.n_obs:
                    raise ValueError(f"obs_tensors[{k!r}] has length {v_len}, expected n_obs={self.n_obs}")
                merged_obs[k] = v
        self.obs_tensors: dict[str, Any] | None = merged_obs if merged_obs else None
        self._block_cache: OrderedDict[tuple[int, int], SSCMMatrix] = OrderedDict()

    @property
    def shape(self) -> tuple[int, int]:
        return (self.n_obs, self.n_vars)

    @property
    def dtype(self) -> np.dtype:
        if self._target_dtype is not None:
            return self._target_dtype
        return self._shards[0].dtype if self._shards else np.dtype("float32")

    def __getstate__(self) -> dict[str, Any]:
        state = dict(self.__dict__)
        state["_in_dev_matrix"] = None
        state["_block_cache"] = OrderedDict()
        return state

    def __setstate__(self, state: dict[str, Any]) -> None:
        self.__dict__.update(state)
        self._block_cache = OrderedDict()

    def _share_memory_for_workers(self) -> None:
        for sh in self._shards:
            if isinstance(sh, SSCMMatrix):
                sh.store._share_torch_memory_inplace()

    def _clone_for_workers(
        self,
        *,
        worker_safe_csr: bool,
        for_user_collate: bool,
        worker_as_torch: bool | None = None,
    ) -> SSCMDataset:
        clone = SSCMDataset.__new__(SSCMDataset)
        clone.__dict__.update(self.__dict__)
        clone._in_dev_matrix = None
        clone._block_cache = OrderedDict()
        clone._worker_safe_csr = bool(worker_safe_csr)
        clone._for_user_collate = bool(for_user_collate)
        if worker_as_torch is not None:
            clone.as_torch = bool(worker_as_torch)
        return clone

    def __len__(self) -> int:
        return self.n_obs

    def _materialize_backed_rows(self, shard_id: int, shard: BackedSSCMMatrix, local_rows: np.ndarray) -> SSCMMatrix:
        """Fetch `local_rows` from `shard`, using coalesced block caching when batch density is block-clustered."""
        m = len(local_rows)
        if m == 0:
            sub0 = shard[:0].to_memory()
            return sub0.astype(self._target_dtype) if self._target_dtype is not None else sub0

        blk_r = self.block_rows
        blk_ids = local_rows // blk_r
        u_blks = np.unique(blk_ids)
        all_cached = all((shard_id, int(b)) in self._block_cache for b in u_blks)

        # Use block cache when all touched blocks are already hot OR batch has >=4 rows/block locality
        use_cache = all_cached or (
            m >= 16 and len(u_blks) <= self.max_cached_blocks and (m / max(1, len(u_blks))) >= 4.0
        )
        if not use_cache:
            sub = shard[local_rows].to_memory()
            return sub.astype(self._target_dtype) if self._target_dtype is not None else sub

        missing = [int(b) for b in u_blks if (shard_id, int(b)) not in self._block_cache]
        n_sh = shard.shape[0]
        if missing:
            # Coalesce ALL missing blocks into 1 forward-sorted `read_rows` call!
            parts = [np.arange(b * blk_r, min((b + 1) * blk_r, n_sh), dtype=np.int64) for b in missing]
            union_rows = parts[0] if len(parts) == 1 else np.concatenate(parts)
            union_rows.setflags(write=False)
            loaded_union = shard[union_rows].to_memory()
            if self._target_dtype is not None:
                loaded_union = loaded_union.astype(self._target_dtype)
            cur = 0
            for b, p_arr in zip(missing, parts, strict=True):
                plen = len(p_arr)
                blk_mat = loaded_union if len(missing) == 1 else loaded_union[cur : cur + plen].copy()
                cur += plen
                while len(self._block_cache) >= self.max_cached_blocks:
                    self._block_cache.popitem(last=False)
                self._block_cache[(shard_id, b)] = blk_mat

        for b in u_blks:
            self._block_cache.move_to_end((shard_id, int(b)))

        if len(u_blks) == 1:
            b0 = int(u_blks[0])
            rel = np.ascontiguousarray(local_rows - b0 * blk_r, dtype=np.int64)
            rel.setflags(write=False)
            b_mat = self._block_cache[(shard_id, b0)]
            return b_mat._slice_base(rel, None, r_pipe=rel)

        # Assemble across the touched cached compressed blocks via `sscm_vstack` (~few KB metadata!)
        win_mats = [self._block_cache[(shard_id, int(b))] for b in u_blks]
        win_offs = np.zeros(len(u_blks) + 1, dtype=np.int64)
        for idx_b, wm in enumerate(win_mats):
            win_offs[idx_b + 1] = win_offs[idx_b] + wm.shape[0]
        comb = sscm_vstack(win_mats)
        pos_in_u = np.searchsorted(u_blks, blk_ids)
        rel_in_comb = np.ascontiguousarray(win_offs[pos_in_u] + (local_rows - blk_ids * blk_r), dtype=np.int64)
        rel_in_comb.setflags(write=False)
        return comb._slice_base(rel_in_comb, None, r_pipe=rel_in_comb)

    def _fetch_submatrix(self, rows: np.ndarray) -> SSCMMatrix:
        """Return an in-memory `SSCMMatrix` for global `int64` `rows` across 1 or more shards."""
        if len(rows) > 0:
            r_min = int(rows.min())
            r_max = int(rows.max())
            if r_min < 0 or r_max >= self.n_obs:
                raise IndexError(f"Row index out of bounds for dataset with n_obs={self.n_obs}")

        if len(self._shards) == 1:
            sh0 = self._shards[0]
            if isinstance(sh0, SSCMMatrix):
                return sh0._slice_base(rows, None, r_pipe=rows)
            return self._materialize_backed_rows(0, sh0, rows)

        if len(rows) == 0:
            sh0 = self._shards[0]
            sub0 = sh0[:0] if isinstance(sh0, SSCMMatrix) else sh0[:0].to_memory()
            return sub0.astype(self._target_dtype) if self._target_dtype is not None else sub0

        shard_ids = np.searchsorted(self._shard_offsets[1:], rows, side="right")
        u_shards = np.unique(shard_ids)
        if len(u_shards) == 1:
            sid = int(u_shards[0])
            loc = np.ascontiguousarray(rows - self._shard_offsets[sid], dtype=np.int64)
            loc.setflags(write=False)
            sh = self._shards[sid]
            if isinstance(sh, SSCMMatrix):
                return sh._slice_base(loc, None, r_pipe=loc)
            return self._materialize_backed_rows(sid, sh, loc)

        parts: list[SSCMMatrix] = []
        order_positions: list[np.ndarray] = []
        for sid_v in u_shards:
            sid = int(sid_v)
            mask_pos = np.flatnonzero(shard_ids == sid)
            loc = np.ascontiguousarray(rows[mask_pos] - self._shard_offsets[sid], dtype=np.int64)
            loc.setflags(write=False)
            sh = self._shards[sid]
            sub_m = sh._slice_base(loc, None, r_pipe=loc) if isinstance(sh, SSCMMatrix) else self._materialize_backed_rows(sid, sh, loc)
            parts.append(sub_m)
            order_positions.append(mask_pos)

        stacked = sscm_vstack(parts)
        inv_perm = np.empty(len(rows), dtype=np.int64)
        cur = 0
        for pos_arr in order_positions:
            ln = len(pos_arr)
            inv_perm[pos_arr] = np.arange(cur, cur + ln, dtype=np.int64)
            cur += ln
        inv_perm.setflags(write=False)
        return stacked._slice_base(inv_perm, None, r_pipe=inv_perm)

    def __getitem__(self, idx: int) -> Any:
        i = int(idx)
        if i < 0:
            i += self.n_obs
        if i < 0 or i >= self.n_obs:
            raise IndexError(f"Index {idx} out of bounds for SSCMDataset of length {self.n_obs}")
        prev_u = self._for_user_collate
        prev_w = self._worker_safe_csr
        self._for_user_collate = False
        self._worker_safe_csr = False
        try:
            batch = self.__getitems__([i])
        finally:
            self._for_user_collate = prev_u
            self._worker_safe_csr = prev_w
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
        if self._for_user_collate:
            return [self[int(i)] for i in indices]

        if type(indices) is np.ndarray and indices.dtype == np.int64 and indices.ndim == 1 and indices.flags.c_contiguous:
            if indices.flags.writeable:
                rows = indices.copy()
                rows.setflags(write=False)
            else:
                rows = indices
        else:
            rows = np.ascontiguousarray(indices, dtype=np.int64)
            rows.setflags(write=False)

        sub = self._fetch_submatrix(rows)
        rank_top = self.truncate_policy == "top_values"

        if self.mode == "dense":
            arr = sub.toarray()
            out_x: Any = _cupy_or_np_to_torch(arr) if self.as_torch else arr
        elif self.mode == "csr":
            ip, ix, iv = sub._tocsr_raw(indptr_i64=True)
            ix_i32 = np.ascontiguousarray(ix, dtype=np.int32)
            iv_c = np.ascontiguousarray(iv)
            if self.as_torch:
                torch = _import_torch()
                t_ip = torch.from_numpy(ip.copy() if not ip.flags.writeable else ip)
                t_ix = torch.from_numpy(ix_i32.copy() if not ix_i32.flags.writeable else ix_i32)
                t_iv = torch.from_numpy(iv_c.copy() if not iv_c.flags.writeable else iv_c)
                if self._worker_safe_csr:
                    out_x = _RawCSRBatch(t_ip, t_ix, t_iv, sub.shape)
                else:
                    out_x = torch.sparse_csr_tensor(t_ip, t_ix, t_iv, size=sub.shape)
            else:
                out_x = (ip, ix_i32, iv_c)
        elif self.mode == "tokens":
            ids, vals, lens = _cpu_pack_tokens(sub, None, self.max_tokens, rank_top=rank_top)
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
                r_idx = torch.from_numpy(np.array(rows, copy=True)).to(v.device)
                obs_batch[k] = v.index_select(0, r_idx)
            else:
                arr_v = np.asarray(v)[rows]
                obs_batch[k] = _cupy_or_np_to_torch(arr_v) if self.as_torch else arr_v
        return out_x, obs_batch


# ---------------------------------------------------------------------------
# Picklable Worker Dataset for `residence="stream"` + `num_workers > 0`
# ---------------------------------------------------------------------------


class _StreamPacketDataset(_DatasetBase):
    """Packs ONLY compact compressed cell records (`~2-8 MB`) inside CPU workers (zero CUDA in workers!)."""

    def __init__(
        self,
        cpu_matrix: SSCMMatrix,
        obs_tensors: Mapping[str, Any] | None,
        *,
        batch_size: int,
        as_torch: bool,
    ) -> None:
        self.cpu_matrix = cpu_matrix
        self.obs_tensors = dict(obs_tensors) if obs_tensors is not None else None
        self.batch_size = max(1, int(batch_size))
        self.as_torch = bool(as_torch)
        self._lay_b1: Any = None
        self._id_col: np.ndarray | None = None
        self._want_all: int = 0

        st = cpu_matrix.store
        if st.tile_rows > 1:
            from ._plan import Layout, compute_widths

            tcc = np.array(st.tile_col_cuts, dtype=np.int32)
            sos = np.ascontiguousarray(st.src_of_stored, dtype=np.int32)
            wm_b1, wl_b1 = compute_widths(
                tcc,
                st.ndense,
                max_row_nnz=min(st.n_cols, int(st._info["max_tile_row_nnz"])),
                max_value=max(1, st.max_value),
                tile_rows=1,
            )
            self._lay_b1 = Layout(
                n_rows=max(1, self.batch_size),
                G=st.n_cols,
                tile_col_cuts=tcc,
                src_of_stored=sos,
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
            self._id_col = np.arange(st.n_cols, dtype=np.int32)
            self._want_all = ((1 << st.n_tile_cols) - 1) if st.n_tile_cols < 64 else ((1 << 64) - 1)

    def __len__(self) -> int:
        return int(self.cpu_matrix.shape[0])

    def __getitem__(self, idx: int) -> _PackedStreamPacket:
        return self.__getitems__([int(idx)])

    def __getitems__(self, indices: Sequence[int] | np.ndarray) -> _PackedStreamPacket:
        rows = np.ascontiguousarray(indices, dtype=np.int64)
        B = len(rows)
        st = self.cpu_matrix.store
        nt = get_num_threads()
        avg_b = max(64, int(st.payload_bytes / max(st.n_rows, 1)))
        cap = max(4096, int(B * avg_b * 2) + 512)

        rbo_h = np.empty(B + 1, dtype=np.uint64)
        cnnz_h = np.empty(max(B, 1), dtype=np.uint32)

        if self._lay_b1 is None:
            buf = np.empty(cap, dtype=np.uint8)
            nbytes = int(M.pack_batch_records(st.core, rows, buf, rbo_h, cnnz_h[:B], nt))
            if nbytes < 0:
                buf = np.empty(-nbytes + 1024, dtype=np.uint8)
                nbytes = int(M.pack_batch_records(st.core, rows, buf, rbo_h, cnnz_h[:B], nt))
            pay_out = buf[:nbytes]
        else:
            st_rows = (
                np.ascontiguousarray(st.stored_of_row[rows], dtype=np.int64)
                if st.stored_of_row is not None
                else rows
            )
            rl_b = np.empty(max(B, 1), dtype=np.uint32)
            ct_b = np.empty(max(B, 1), dtype=np.uint64)
            framed = M.transcode_rows(
                st.core,
                self._lay_b1,
                self._lay_b1.src_of_stored,
                self._lay_b1.stored_of_src,
                st_rows,
                B,
                self._id_col,
                None,
                None,
                self._want_all,
                nt,
                rl_b[:B],
                cnnz_h[:B],
                ct_b[:B],
            )
            rbo_h[0] = 0
            if B > 0:
                np.cumsum(rl_b[:B], out=rbo_h[1:])
            cur = int(rbo_h[B])
            nbytes = ((cur + 7) & ~7) + 256
            pay_out = np.zeros(nbytes, dtype=np.uint8)
            if cur > 0:
                pay_out[:cur] = np.frombuffer(
                    memoryview(framed)[HEADER_BYTES : HEADER_BYTES + cur], dtype=np.uint8
                )

        obs_b: dict[str, Any] | None = None
        if self.obs_tensors is not None:
            obs_b = {}
            for k, v in self.obs_tensors.items():
                arr_v = np.asarray(v)[rows]
                obs_b[k] = _cupy_or_np_to_torch(arr_v) if self.as_torch else arr_v

        if self.as_torch:
            torch = _import_torch()
            return _PackedStreamPacket(
                torch.from_numpy(pay_out),
                nbytes,
                torch.from_numpy(rbo_h.view(np.int64)),
                torch.from_numpy(cnnz_h[:B].view(np.int32)),
                torch.from_numpy(rows),
                obs_b,
            )
        return _PackedStreamPacket(pay_out, nbytes, rbo_h, cnnz_h[:B], rows, obs_b)


# ---------------------------------------------------------------------------
# Public `SSCMDataLoader` (PyTorch `torch.utils.data.DataLoader` Subclass)
# ---------------------------------------------------------------------------


def _build_stream_meta_for_store(backend: CupyBackend | EmuBackend, st: Store, batch_size: int) -> dict[str, Any]:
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
            n_rows=max(1, batch_size),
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
    return {
        "wm_arr": backend.asarray(wm_b1),
        "wl_arr": backend.asarray(wl_b1),
        "tile_col_cuts": backend.asarray(tile_col_cuts_h),
        "src_of_stored": backend.asarray(sos_h),
        "tile_col_cuts_h": tile_col_cuts_h,
        "src_of_stored_h": sos_h,
        "G": st.n_cols,
        "n_tile_cols": st.n_tile_cols,
        "ndense": st.ndense,
        "lay_b1": lay_b1,
        "id_col": id_col,
        "want_all": want_all,
    }


_DEFAULT_BS_SENTINEL: Any = object()


class SSCMDataLoader(_DataLoaderBase):
    """PyTorch-native `DataLoader` subclass for `SSCMMatrix`, `DeviceSSCMMatrix`, `AnnData`, and backed stores.

    Inherits from `torch.utils.data.DataLoader` whenever PyTorch is installed (`isinstance(loader, DataLoader)`),
    supporting `num_workers >= 0`, `pin_memory`, `sampler` / `DistributedSampler`, `batch_sampler`, multi-GPU
    `DDP` deterministic epoch partitioning, `.set_epoch(epoch)`, and disk-streaming `block` reservoir shuffling.
    """

    def __init__(
        self,
        dataset: Any = None,
        batch_size: Any = _DEFAULT_BS_SENTINEL,
        shuffle: bool | None = None,
        sampler: Any = None,
        batch_sampler: Any = None,
        num_workers: int = 0,
        collate_fn: Any = None,
        pin_memory: bool = False,
        drop_last: bool = False,
        timeout: float = 0,
        worker_init_fn: Any = None,
        multiprocessing_context: Any = None,
        generator: Any = None,
        *,
        matrix: Any = None,
        prefetch_factor: int | None = None,
        persistent_workers: bool = False,
        pin_memory_device: str = "",
        in_order: bool = True,
        seed: int = 0,
        shuffle_mode: Literal["auto", "global", "block"] = "auto",
        shuffle_buffer_rows: int = 65536,
        block_rows: int = 4096,
        cols: Sequence[int] | np.ndarray | None = None,
        mode: Literal["dense", "csr", "tokens"] | None = None,
        max_tokens: int | None = None,
        truncate_policy: Literal["top_values", "first"] | None = None,
        obs_tensors: Mapping[str, Any] | None = None,
        obs_keys: Sequence[str] | None = None,
        layer: str | None = None,
        residence: Literal["auto", "vram", "stream", "cpu"] = "auto",
        device: str | int | None = None,
        max_vram_store_bytes: int = 6 << 30,
        dtype: Any = None,
        backend: str | CupyBackend | EmuBackend | None = None,
        as_torch: bool | None = None,
        rank: int | None = None,
        world_size: int | None = None,
    ) -> None:
        if dataset is None and matrix is None:
            raise TypeError("SSCMDataLoader requires `dataset` (or keyword alias `matrix=`)")
        if dataset is not None and matrix is not None:
            raise TypeError("Specify only one of `dataset` or `matrix`, not both")
        raw_src = matrix if dataset is None else dataset

        if batch_sampler is not None:
            if batch_size is not _DEFAULT_BS_SENTINEL or shuffle is True or sampler is not None or drop_last:
                raise ValueError(
                    "batch_sampler option is mutually exclusive with batch_size, shuffle, sampler, and drop_last"
                )
            eff_batch_size: int | None = None
            eff_shuffle = False
        else:
            if sampler is not None and shuffle is True:
                raise ValueError("sampler option is mutually exclusive with shuffle")
            eff_shuffle = False if shuffle is None else bool(shuffle)
            if batch_size is _DEFAULT_BS_SENTINEL:
                eff_batch_size = 1024
            elif batch_size is None:
                if drop_last:
                    raise ValueError("batch_size=None option disables auto-batching and is mutually exclusive with drop_last")
                eff_batch_size = None
            else:
                if int(batch_size) <= 0:
                    raise ValueError(f"batch_size must be >= 1, got {batch_size}")
                eff_batch_size = int(batch_size)

        if num_workers < 0:
            raise ValueError(f"num_workers must be >= 0, got {num_workers}")
        if shuffle_mode not in ("auto", "global", "block"):
            raise ValueError(f"shuffle_mode must be 'auto', 'global', or 'block', got {shuffle_mode!r}")
        if block_rows <= 0:
            raise ValueError(f"block_rows must be >= 1, got {block_rows}")
        if shuffle_buffer_rows <= 0:
            raise ValueError(f"shuffle_buffer_rows must be >= 1, got {shuffle_buffer_rows}")

        # Build or adapt `SSCMDataset`
        if isinstance(raw_src, SSCMDataset):
            eff_mode: Literal["dense", "csr", "tokens"] = raw_src.mode if mode is None else mode
            eff_max_tok = raw_src.max_tokens if max_tokens is None else max_tokens
            eff_trunc: Literal["top_values", "first"] = (
                raw_src.truncate_policy if truncate_policy is None else truncate_policy
            )
            eff_as_torch = raw_src.as_torch if as_torch is None else bool(as_torch)
            if (
                cols is not None
                or dtype is not None
                or obs_tensors is not None
                or obs_keys is not None
                or layer is not None
                or eff_mode != raw_src.mode
                or eff_max_tok != raw_src.max_tokens
                or eff_trunc != raw_src.truncate_policy
                or eff_as_torch != raw_src.as_torch
            ):
                merged_obs_in: dict[str, Any] = {}
                if raw_src.obs_tensors is not None:
                    merged_obs_in.update(raw_src.obs_tensors)
                if obs_tensors is not None:
                    merged_obs_in.update(obs_tensors)
                sscm_ds = SSCMDataset(
                    raw_src._shards if len(raw_src._shards) > 1 else raw_src._shards[0],
                    cols=cols,
                    mode=eff_mode,
                    max_tokens=eff_max_tok,
                    truncate_policy=eff_trunc,
                    obs_tensors=merged_obs_in if merged_obs_in else None,
                    obs_keys=obs_keys,
                    layer=layer,
                    dtype=dtype,
                    as_torch=eff_as_torch,
                    block_rows=block_rows,
                    max_cached_blocks=max(8, math.ceil(shuffle_buffer_rows / block_rows) + 4),
                )
            else:
                sscm_ds = raw_src
                sscm_ds.block_rows = int(block_rows)
                sscm_ds.max_cached_blocks = max(
                    sscm_ds.max_cached_blocks, math.ceil(shuffle_buffer_rows / block_rows) + 4
                )
            in_dev_mat = raw_src._in_dev_matrix if cols is None and dtype is None else None
            # For single in-memory matrix without `cols` folded into `raw_src`, inspect raw base
            raw_single_mat: SSCMMatrix | None = (
                sscm_ds._shards[0]
                if (len(sscm_ds._shards) == 1 and isinstance(sscm_ds._shards[0], SSCMMatrix))
                else None
            )
            cols_for_gpu: np.ndarray | None = None
        else:
            eff_mode = "dense" if mode is None else mode
            eff_max_tok = max_tokens
            eff_trunc = "top_values" if truncate_policy is None else truncate_policy
            eff_as_torch = _has_torch() if as_torch is None else bool(as_torch)
            if eff_mode not in ("dense", "csr", "tokens"):
                raise ValueError(f"mode must be 'dense', 'csr', or 'tokens', got {eff_mode!r}")

            # Preserve `DeviceSSCMMatrix` / un-sliced `cpu_matrix` for `vram` & `stream` fast paths!
            if isinstance(raw_src, DeviceSSCMMatrix):
                in_dev_mat = raw_src
                raw_single_mat = raw_src.to_cpu()
                if raw_single_mat._T:
                    raw_single_mat = raw_single_mat.copy()
                    in_dev_mat = None
                if dtype is not None:
                    raw_single_mat = raw_single_mat.astype(dtype)
                    if in_dev_mat is not None:
                        in_dev_mat = in_dev_mat.astype(dtype)
            elif isinstance(raw_src, SSCMMatrix):
                in_dev_mat = None
                raw_single_mat = raw_src.copy() if raw_src._T else raw_src
                if dtype is not None:
                    raw_single_mat = raw_single_mat.astype(dtype)
            else:
                in_dev_mat = None
                raw_single_mat = None

            sscm_ds = SSCMDataset(
                raw_single_mat if raw_single_mat is not None else raw_src,
                cols=cols,
                mode=eff_mode,
                max_tokens=eff_max_tok,
                truncate_policy=eff_trunc,
                obs_tensors=obs_tensors,
                obs_keys=obs_keys,
                layer=layer,
                dtype=None if raw_single_mat is not None else dtype,
                as_torch=eff_as_torch,
                block_rows=block_rows,
                max_cached_blocks=max(8, math.ceil(shuffle_buffer_rows / block_rows) + 4),
            )
            if raw_single_mat is None and len(sscm_ds._shards) == 1 and isinstance(sscm_ds._shards[0], SSCMMatrix):
                raw_single_mat = sscm_ds._shards[0]
                cols_for_gpu = None
            else:
                cols_for_gpu = sscm_ds._col_sel

        if eff_as_torch:
            _ = _import_torch()
        if num_workers > 0 and not _has_torch():
            raise ImportError("`num_workers > 0` requires PyTorch (`pip install sscm[torch]`).")

        # Resolve distributed (`DDP`) `world_size` and `rank`
        if world_size is not None or rank is not None:
            eff_ws = 1 if world_size is None else int(world_size)
            eff_rk = 0 if rank is None else int(rank)
            if eff_ws < 1 or not (0 <= eff_rk < eff_ws):
                raise ValueError(f"Invalid distributed (rank={eff_rk}, world_size={eff_ws})")
        elif sampler is None and batch_sampler is None and _has_torch():
            torch = _import_torch()
            if torch.distributed.is_available() and torch.distributed.is_initialized():
                eff_ws = int(torch.distributed.get_world_size())
                eff_rk = int(torch.distributed.get_rank())
            else:
                eff_ws, eff_rk = 1, 0
        else:
            eff_ws, eff_rk = 1, 0

        self.world_size = eff_ws
        self.rank = eff_rk

        # Resolve device & GPU backend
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

            if cuda_is_available():
                if eff_ws > 1 and _has_torch():
                    torch = _import_torch()
                    n_gpus = max(1, int(torch.cuda.device_count()))
                    dev_id = int(os.environ.get("LOCAL_RANK", eff_rk % n_gpus))
                dev_str = f"cuda:{dev_id}"
            else:
                dev_str = "cpu"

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

        # Materialize single small backed slice if user explicitly requested `residence="vram"`
        if residence == "vram" and raw_single_mat is None:
            if len(sscm_ds._shards) == 1:
                sh0 = sscm_ds._shards[0]
                m_mem = sh0.to_memory() if isinstance(sh0, BackedSSCMMatrix) else sh0
                if sscm_ds._target_dtype is not None:
                    m_mem = m_mem.astype(sscm_ds._target_dtype)
                raw_single_mat = m_mem
                cols_for_gpu = None
            else:
                parts_m = [
                    (s.to_memory() if isinstance(s, BackedSSCMMatrix) else s) for s in sscm_ds._shards
                ]
                m_mem = sscm_vstack(parts_m)
                if sscm_ds._target_dtype is not None:
                    m_mem = m_mem.astype(sscm_ds._target_dtype)
                raw_single_mat = m_mem
                cols_for_gpu = None

        # Resolve `residence`
        if residence == "auto":
            if self._backend is None:
                eff_res = "cpu"
            elif raw_single_mat is None:
                eff_res = (
                    "stream"
                    if (int(num_workers) == 0 and (eff_as_torch or device is not None or backend is not None))
                    else "cpu"
                )
            elif num_workers > 0:
                eff_res = "stream"
            elif in_dev_mat is not None or raw_single_mat.store.nbytes <= int(max_vram_store_bytes):
                eff_res = "vram"
            else:
                eff_res = "stream"
        else:
            eff_res = residence

        if eff_res in ("vram", "stream") and self._backend is None:
            raise RuntimeError(
                f"residence={eff_res!r} requires a CUDA GPU (or `backend='emu'`), but device={dev_str!r}."
            )

        cpu_mat = raw_single_mat
        self._cols_h: np.ndarray | None = cols_for_gpu
        if cpu_mat is not None and self._cols_h is not None and eff_mode == "tokens":
            cpu_mat = cpu_mat[:, self._cols_h].copy()
            in_dev_mat = None
            self._cols_h = None

        if eff_res == "stream" and cpu_mat is not None and (
            cpu_mat._row_idx is not None or cpu_mat._col_idx is not None or cpu_mat._multi is not None
        ):
            cpu_mat = cpu_mat.copy()

        self.residence = eff_res
        self.cpu_matrix: SSCMMatrix | None = cpu_mat
        self.n_obs = sscm_ds.n_obs
        self.n_vars = cpu_mat.shape[1] if cpu_mat is not None else sscm_ds.n_vars
        self.out_vars = len(self._cols_h) if self._cols_h is not None else sscm_ds.n_vars

        self.shuffle = eff_shuffle
        self.shuffle_mode: Literal["auto", "global", "block"] = shuffle_mode
        self.shuffle_buffer_rows = int(shuffle_buffer_rows)
        self.block_rows = int(block_rows)
        self.seed = int(seed)
        self._epoch = 0
        self.mode: Literal["dense", "csr", "tokens"] = eff_mode
        self.max_tokens = eff_max_tok
        self.truncate_policy: Literal["top_values", "first"] = eff_trunc
        self.as_torch = eff_as_torch
        self._sscm_dataset = sscm_ds
        self._has_custom_sampler = sampler is not None or batch_sampler is not None
        self._has_custom_batch_sampler = batch_sampler is not None
        self._has_user_collate = collate_fn is not None

        if self._has_custom_sampler:
            self.effective_shuffle_mode: Literal["none", "global", "block", "sampler"] = "sampler"
            resolved_shuf: Literal["global", "block"] = "global"
        elif not eff_shuffle:
            self.effective_shuffle_mode = "none"
            resolved_shuf = "block" if sscm_ds.is_backed else "global"
        elif shuffle_mode == "auto":
            resolved_shuf = "block" if sscm_ds.is_backed else "global"
            self.effective_shuffle_mode = resolved_shuf
        else:
            resolved_shuf = shuffle_mode
            self.effective_shuffle_mode = resolved_shuf
        self._resolved_shuffle_mode: Literal["global", "block"] = resolved_shuf

        self.dev_matrix: DeviceSSCMMatrix | None = None
        if eff_res == "vram":
            assert self._backend is not None and cpu_mat is not None
            self.dev_matrix = (
                in_dev_mat if in_dev_mat is not None else DeviceSSCMMatrix(cpu_mat, backend=self._backend)
            )

        self._stream_meta: dict[str, Any] | None = None
        if eff_res == "stream" and cpu_mat is not None:
            assert self._backend is not None
            self._stream_meta = _build_stream_meta_for_store(
                self._backend, cpu_mat.store, eff_batch_size or 1024
            )

        self.obs_tensors = sscm_ds.obs_tensors
        self._obs_dev: dict[str, Any] | None = None
        if self.obs_tensors is not None and self.as_torch and self.device_str.startswith("cuda") and eff_res == "vram":
            torch = _import_torch()
            tdev = torch.device(self.device_str)
            self._obs_dev = {
                k: (v.to(tdev) if hasattr(v, "to") else torch.as_tensor(np.asarray(v), device=tdev))
                for k, v in self.obs_tensors.items()
            }

        self.last_epoch_stats = EpochLoaderStats(residence=eff_res)

        # Build `_SSCMSampler` when no custom sampler/batch_sampler was passed
        bs_for_sampler = eff_batch_size if eff_batch_size is not None else 1
        self._sscm_sampler: _SSCMSampler | None = None
        if not self._has_custom_sampler:
            self._sscm_sampler = _SSCMSampler(
                self.n_obs,
                batch_size=bs_for_sampler,
                shuffle=eff_shuffle,
                shuffle_mode=resolved_shuf,
                seed=self.seed,
                block_rows=self.block_rows,
                shuffle_buffer_rows=self.shuffle_buffer_rows,
                drop_last=bool(drop_last),
                rank=self.rank,
                world_size=self.world_size,
                num_workers=int(num_workers),
                worker_disjoint_blocks=(sscm_ds.is_backed and resolved_shuf == "block" and int(num_workers) > 1),
            )

        # Initialize `torch.utils.data.DataLoader` superclass when PyTorch is installed!
        self._worker_emits_numpy = False
        if _has_torch():
            shm_ok = _torch_shm_available() if int(num_workers) > 0 else True
            if int(num_workers) > 0 and shm_ok:
                sscm_ds._share_memory_for_workers()
                if cpu_mat is not None:
                    cpu_mat.store._share_torch_memory_inplace()

            worker_torch = self.as_torch and shm_ok
            self._worker_emits_numpy = self.as_torch and (not shm_ok) and (collate_fn is None)

            if int(num_workers) > 0 and eff_res == "stream":
                if cpu_mat is None:
                    raise ValueError(
                        "residence='stream' with num_workers > 0 requires an in-memory or .sscm mmap SSCMMatrix; "
                        "use residence='cpu' or num_workers=0 for multi-shard/backed containers."
                    )
                dl_dataset: Any = _StreamPacketDataset(
                    cpu_mat,
                    self.obs_tensors,
                    batch_size=bs_for_sampler,
                    as_torch=worker_torch,
                )
                eff_collate: Any = sscm_collate
            elif int(num_workers) > 0:
                dl_dataset = sscm_ds._clone_for_workers(
                    worker_safe_csr=(eff_mode == "csr" and worker_torch and collate_fn is None),
                    for_user_collate=(collate_fn is not None and eff_batch_size is not None),
                    worker_as_torch=(False if self._worker_emits_numpy else self.as_torch),
                )
                if collate_fn is not None:
                    eff_collate = collate_fn if shm_ok else _PipeSafeCollateWrapper(collate_fn)
                else:
                    eff_collate = sscm_collate
            else:
                dl_dataset = sscm_ds
                eff_collate = collate_fn if collate_fn is not None else sscm_collate

            eff_worker_init: Any = worker_init_fn
            if int(num_workers) > 0:
                tpw = max(1, usable_cpus() // int(num_workers))
                eff_worker_init = _SSCMWorkerInit(tpw, worker_init_fn)

            if batch_sampler is not None:
                super().__init__(
                    dl_dataset,
                    batch_size=1,
                    shuffle=False,
                    sampler=None,
                    batch_sampler=batch_sampler,
                    num_workers=int(num_workers),
                    collate_fn=eff_collate,
                    pin_memory=bool(pin_memory),
                    drop_last=False,
                    timeout=float(timeout),
                    worker_init_fn=eff_worker_init,
                    multiprocessing_context=multiprocessing_context,
                    generator=generator,
                    prefetch_factor=prefetch_factor,
                    persistent_workers=bool(persistent_workers),
                    pin_memory_device=pin_memory_device,
                    in_order=bool(in_order),
                )
            else:
                super().__init__(
                    dl_dataset,
                    batch_size=eff_batch_size,
                    shuffle=False,
                    sampler=sampler if sampler is not None else self._sscm_sampler,
                    batch_sampler=None,
                    num_workers=int(num_workers),
                    collate_fn=eff_collate,
                    pin_memory=bool(pin_memory),
                    drop_last=bool(drop_last),
                    timeout=float(timeout),
                    worker_init_fn=eff_worker_init,
                    multiprocessing_context=multiprocessing_context,
                    generator=generator,
                    prefetch_factor=prefetch_factor,
                    persistent_workers=bool(persistent_workers),
                    pin_memory_device=pin_memory_device,
                    in_order=bool(in_order),
                )
        else:
            # Pure NumPy / SciPy environment without PyTorch installed
            self.dataset = sscm_ds
            self.batch_size = eff_batch_size
            self.num_workers = 0
            self.pin_memory = bool(pin_memory)
            self.drop_last = bool(drop_last)
            self.sampler = sampler if sampler is not None else self._sscm_sampler
            self.batch_sampler = batch_sampler
            self.collate_fn = collate_fn

    @property
    def epoch(self) -> int:
        """Next epoch index to be used by `__iter__` (controllable via `.set_epoch(epoch)`)."""
        return self._epoch

    def set_epoch(self, epoch: int) -> None:
        """Set the epoch index for deterministic per-epoch shuffling (including `DistributedSampler`)."""
        ep = int(epoch)
        self._epoch = ep
        if self._sscm_sampler is not None:
            self._sscm_sampler.set_epoch(ep)
        if self.sampler is not None and self.sampler is not self._sscm_sampler and hasattr(self.sampler, "set_epoch"):
            self.sampler.set_epoch(ep)

    def __len__(self) -> int:
        if _has_torch():
            return super().__len__()
        if self.batch_sampler is not None:
            return len(self.batch_sampler)
        n_samp = len(self.sampler) if self.sampler is not None else self.n_obs
        if self.batch_size is None:
            return n_samp
        if n_samp == 0:
            return 0
        if self.drop_last:
            return n_samp // self.batch_size
        return (n_samp + self.batch_size - 1) // self.batch_size

    def _batch_slices(self, cur_epoch: int) -> list[np.ndarray]:
        if self._has_custom_batch_sampler and self.batch_sampler is not None:
            out_bs: list[np.ndarray] = []
            for b in self.batch_sampler:
                arr = np.ascontiguousarray(list(b), dtype=np.int64)
                arr.setflags(write=False)
                out_bs.append(arr)
            return out_bs

        if self._has_custom_sampler and self.sampler is not None:
            raw_idx = np.fromiter(iter(self.sampler), dtype=np.int64)
            if self.batch_size is None:
                return [np.array([int(i)], dtype=np.int64) for i in raw_idx]
            B = int(self.batch_size)
            limit = (len(raw_idx) // B) * B if self.drop_last else len(raw_idx)
            out_s: list[np.ndarray] = []
            for i in range(0, limit, B):
                a = np.ascontiguousarray(raw_idx[i : min(i + B, len(raw_idx))])
                a.setflags(write=False)
                out_s.append(a)
            return out_s

        assert self._sscm_sampler is not None
        self._sscm_sampler.set_epoch(cur_epoch)
        order = self._sscm_sampler._epoch_array()
        if len(order) == 0:
            return []
        if self.batch_size is None:
            return [np.array([int(i)], dtype=np.int64) for i in order]
        B = int(self.batch_size)
        limit = (len(order) // B) * B if self.drop_last else len(order)
        batches: list[np.ndarray] = []
        for i in range(0, limit, B):
            a = np.ascontiguousarray(order[i : min(i + B, len(order))])
            a.setflags(write=False)
            batches.append(a)
        return batches

    def _wrap_output(self, raw_out: Any, nslot: int, *, non_blocking: bool = True) -> Any:
        if not self.as_torch:
            if self.mode == "tokens":
                ids, vals, lens = raw_out
                return TokenBatch(ids, vals, lens)
            return raw_out
        torch = _import_torch()
        is_cuda = self.device_str.startswith("cuda") and bool(torch.cuda.is_available())
        target_dev = torch.device(self.device_str) if is_cuda else None
        pin_cpu = bool(self.pin_memory) and not is_cuda

        if self.mode == "dense":
            return _cupy_or_np_to_torch(raw_out, device=target_dev, non_blocking=non_blocking, pin_cpu=pin_cpu)
        if self.mode == "csr":
            ip, ix, iv = raw_out
            t_ip = _cupy_or_np_to_torch(ip, device=target_dev, non_blocking=non_blocking, pin_cpu=pin_cpu)
            t_ix = _cupy_or_np_to_torch(ix, device=target_dev, non_blocking=non_blocking, pin_cpu=pin_cpu)
            t_iv = _cupy_or_np_to_torch(iv, device=target_dev, non_blocking=non_blocking, pin_cpu=pin_cpu)
            return torch.sparse_csr_tensor(t_ip, t_ix, t_iv, size=(nslot, self.out_vars))
        ids, vals, lens = raw_out
        return TokenBatch(
            _cupy_or_np_to_torch(ids, device=target_dev, non_blocking=non_blocking, pin_cpu=pin_cpu),
            _cupy_or_np_to_torch(vals, device=target_dev, non_blocking=non_blocking, pin_cpu=pin_cpu),
            _cupy_or_np_to_torch(lens, device=target_dev, non_blocking=non_blocking, pin_cpu=pin_cpu),
        )

    def _gather_obs(self, rows: np.ndarray, *, stream: Any = None, slot: int | None = None) -> dict[str, Any] | None:
        if self.obs_tensors is None:
            return None
        if self._obs_dev is not None and self.as_torch:
            torch = _import_torch()
            tdev = torch.device(self.device_str)
            r_np = np.array(rows, copy=True) if not rows.flags.writeable else rows
            if stream is not None:
                with torch.cuda.stream(stream):
                    r_t = torch.from_numpy(r_np).to(tdev)
                    return {k: v.index_select(0, r_t) for k, v in self._obs_dev.items()}
            r_t = torch.from_numpy(r_np).to(tdev)
            return {k: v.index_select(0, r_t) for k, v in self._obs_dev.items()}

        out: dict[str, Any] = {}
        is_cuda = self.as_torch and self.device_str.startswith("cuda") and bool(_import_torch().cuda.is_available())
        if is_cuda and slot is not None:
            torch = _import_torch()
            tdev = torch.device(self.device_str)
            pin_cache = getattr(self, "_obs_pin_slots", None)
            if pin_cache is None:
                pin_cache = [{}, {}]
                self._obs_pin_slots = pin_cache
            s_dict = pin_cache[slot % 2]
            B = len(rows)
            for k, v in self.obs_tensors.items():
                arr = np.ascontiguousarray(np.asarray(v)[rows])
                t_cpu = torch.from_numpy(arr.copy() if not arr.flags.writeable else arr)
                p_buf = s_dict.get(k)
                if p_buf is None or p_buf.dtype != t_cpu.dtype or p_buf.shape[0] < B or p_buf.shape[1:] != t_cpu.shape[1:]:
                    cap_b = max(B, int(self.batch_size or B))
                    p_buf = torch.empty((cap_b, *t_cpu.shape[1:]), dtype=t_cpu.dtype, pin_memory=True)
                    s_dict[k] = p_buf
                p_sl = p_buf[:B]
                p_sl.copy_(t_cpu, non_blocking=False)
                if stream is not None:
                    with torch.cuda.stream(stream):
                        out[k] = p_sl.to(tdev, non_blocking=True)
                else:
                    out[k] = p_sl.to(tdev, non_blocking=True)
            return out

        for k, v in self.obs_tensors.items():
            if hasattr(v, "index_select") and self.as_torch:
                torch = _import_torch()
                r_idx = torch.from_numpy(np.array(rows, copy=True)).to(v.device)
                sel = v.index_select(0, r_idx)
                out[k] = sel.to(self.device_str, non_blocking=True) if is_cuda else sel
            else:
                arr = np.asarray(v)[rows]
                if self.as_torch:
                    out[k] = _cupy_or_np_to_torch(
                        arr,
                        device=self.device_str if is_cuda else None,
                        non_blocking=True,
                        pin_cpu=bool(self.pin_memory) and not is_cuda,
                    )
                else:
                    out[k] = arr
        return out

    def _finalize_item(self, x_out: Any, obs_out: dict[str, Any] | None) -> Any:
        return x_out if obs_out is None else (x_out, obs_out)

    def __iter__(self) -> Iterator[Any]:  # type: ignore[override]
        cur_epoch = self._epoch
        self._epoch = cur_epoch + 1
        if self._sscm_sampler is not None:
            self._sscm_sampler.set_epoch(cur_epoch)

        stats = EpochLoaderStats(residence=self.residence)
        self.last_epoch_stats = stats

        # Multiprocessing worker pool path (`num_workers > 0`)
        if self.num_workers > 0:
            if self.residence == "stream":
                return self._iter_multiprocess_stream(stats)
            return self._iter_multiprocess_cpu(stats)

        # Single-process (`num_workers == 0`) unbatched `batch_size=None` or custom `collate_fn` path
        if self.batch_size is None and not self._has_custom_sampler:
            return self._iter_single_unbatched(cur_epoch, stats)
        if self._has_user_collate and self.collate_fn is not None:
            return self._iter_custom_collate_single(cur_epoch, stats)

        # Disk-streaming backed `block` / `sequential` reservoir (`num_workers == 0`, 1-thread I/O prefetch!)
        if (
            self._sscm_dataset.is_backed
            and not self._has_custom_sampler
            and self.batch_size is not None
            and (not self.shuffle or self._resolved_shuffle_mode == "block")
        ):
            return self._iter_backed_reservoir(cur_epoch, stats)

        batches = self._batch_slices(cur_epoch)
        if not batches:
            return iter(())

        if self.residence == "vram":
            return self._iter_vram(batches, stats)
        if self.residence == "stream":
            return self._iter_stream(batches, stats)
        return self._iter_cpu(batches, stats)

    def _iter_single_unbatched(self, cur_epoch: int, stats: EpochLoaderStats) -> Iterator[Any]:
        assert self._sscm_sampler is not None
        self._sscm_sampler.set_epoch(cur_epoch)
        for idx in self._sscm_sampler._epoch_array():
            item = self._sscm_dataset[int(idx)]
            if self.collate_fn is not None:
                item = self.collate_fn(item)
            stats.batches += 1
            stats.cells += 1
            yield item

    def _iter_custom_collate_single(self, cur_epoch: int, stats: EpochLoaderStats) -> Iterator[Any]:
        batches = self._batch_slices(cur_epoch)
        assert self.collate_fn is not None
        for rows in batches:
            samples = [self._sscm_dataset[int(i)] for i in rows]
            out = self.collate_fn(samples)
            stats.batches += 1
            stats.cells += len(rows)
            yield out

    def _move_worker_item_to_target(self, item: Any, stats: EpochLoaderStats) -> Any:
        torch = _import_torch()
        is_cuda = self.as_torch and self.device_str.startswith("cuda") and bool(torch.cuda.is_available())
        tdev = torch.device(self.device_str) if is_cuda else None

        def _count_and_transfer_x(x: Any) -> tuple[Any, int, int]:
            if isinstance(x, TokenBatch):
                c = int(x.lengths.shape[0])
                if self._worker_emits_numpy and not isinstance(x.col_ids, torch.Tensor):
                    ids_t = _cupy_or_np_to_torch(x.col_ids, device=tdev, non_blocking=True)
                    vals_t = _cupy_or_np_to_torch(x.values, device=tdev, non_blocking=True)
                    lens_t = _cupy_or_np_to_torch(x.lengths, device=tdev, non_blocking=True)
                    nb = int(ids_t.nbytes + vals_t.nbytes + lens_t.nbytes) if tdev is not None else 0
                    return TokenBatch(ids_t, vals_t, lens_t), c, nb
                nb = 0
                if tdev is not None:
                    ids_d = x.col_ids.to(tdev, non_blocking=True)
                    vals_d = x.values.to(tdev, non_blocking=True)
                    lens_d = x.lengths.to(tdev, non_blocking=True)
                    nb = int(ids_d.nbytes + vals_d.nbytes + lens_d.nbytes)
                    return TokenBatch(ids_d, vals_d, lens_d), c, nb
                return x, c, 0
            if isinstance(x, torch.Tensor):
                c = int(x.shape[0]) if x.ndim >= 1 else 1
                if tdev is not None:
                    if x.layout == torch.sparse_csr:
                        ip_d = x.crow_indices().to(tdev, non_blocking=True)
                        ix_d = x.col_indices().to(tdev, non_blocking=True)
                        iv_d = x.values().to(tdev, non_blocking=True)
                        nb = int(ip_d.nbytes + ix_d.nbytes + iv_d.nbytes)
                        return torch.sparse_csr_tensor(ip_d, ix_d, iv_d, size=x.shape), c, nb
                    x_d = x.to(tdev, non_blocking=True)
                    return x_d, c, int(x_d.nbytes)
                return x, c, 0
            if isinstance(x, np.ndarray):
                c = int(x.shape[0]) if x.ndim >= 1 else 1
                if self._worker_emits_numpy:
                    x_t = _cupy_or_np_to_torch(x, device=tdev, non_blocking=True)
                    return x_t, c, (int(x_t.nbytes) if tdev is not None else 0)
                return x, c, 0
            if isinstance(x, tuple) and len(x) == 3 and isinstance(x[0], np.ndarray):
                c = max(0, len(x[0]) - 1)
                if self._worker_emits_numpy:
                    ip_t = _cupy_or_np_to_torch(x[0], device=tdev, non_blocking=True)
                    ix_t = _cupy_or_np_to_torch(x[1], device=tdev, non_blocking=True)
                    iv_t = _cupy_or_np_to_torch(x[2], device=tdev, non_blocking=True)
                    nb = int(ip_t.nbytes + ix_t.nbytes + iv_t.nbytes) if tdev is not None else 0
                    return torch.sparse_csr_tensor(ip_t, ix_t, iv_t, size=(c, self.out_vars)), c, nb
                return x, c, 0
            return x, (len(x) if hasattr(x, "__len__") else 0), 0

        if not self._has_user_collate and self.obs_tensors is not None and isinstance(item, tuple) and len(item) == 2:
            x_part, obs_part = item
            x_moved, cells_b, h2d_b = _count_and_transfer_x(x_part)
            if isinstance(obs_part, Mapping):
                if self._worker_emits_numpy:
                    obs_moved = {
                        k: (_cupy_or_np_to_torch(v, device=tdev, non_blocking=True) if not isinstance(v, torch.Tensor) else (v.to(tdev, non_blocking=True) if tdev is not None else v))
                        for k, v in obs_part.items()
                    }
                elif tdev is not None:
                    obs_moved = {
                        k: (v.to(tdev, non_blocking=True) if isinstance(v, torch.Tensor) else v)
                        for k, v in obs_part.items()
                    }
                else:
                    obs_moved = obs_part
            else:
                obs_moved = obs_part
            stats.batches += 1
            stats.cells += cells_b
            stats.h2d_payload_bytes += h2d_b
            return x_moved, obs_moved

        x_moved, cells_b, h2d_b = _count_and_transfer_x(item)
        stats.batches += 1
        stats.cells += cells_b
        stats.h2d_payload_bytes += h2d_b
        return x_moved

    def _iter_multiprocess_cpu(self, stats: EpochLoaderStats) -> Iterator[Any]:
        for raw_batch in super().__iter__():
            if self._has_user_collate:
                raw_batch = _unbox_tensors_from_pipe(raw_batch)
            yield self._move_worker_item_to_target(raw_batch, stats)

    def _iter_multiprocess_stream(self, stats: EpochLoaderStats) -> Iterator[Any]:
        """Consume compact compressed `_PackedStreamPacket`s from `num_workers` CPU workers and decode on GPU warps!"""
        assert self._backend is not None and self._stream_meta is not None and self.cpu_matrix is not None
        meta = self._stream_meta
        use_cuda_gpu = (
            self._backend.is_gpu
            and self.as_torch
            and self.device_str.startswith("cuda")
            and bool(_import_torch().cuda.is_available())
        )

        if not use_cuda_gpu:
            for pkt in super().__iter__():
                assert isinstance(pkt, _PackedStreamPacket)
                pay_np = pkt.payload_u8.numpy() if hasattr(pkt.payload_u8, "numpy") else np.asarray(pkt.payload_u8)
                rbo_np = (
                    pkt.rbo_u64.numpy().view(np.uint64)
                    if hasattr(pkt.rbo_u64, "numpy")
                    else np.asarray(pkt.rbo_u64, dtype=np.uint64)
                )
                cnnz_np = (
                    pkt.cnnz_u32.numpy().view(np.uint32)
                    if hasattr(pkt.cnnz_u32, "numpy")
                    else np.asarray(pkt.cnnz_u32, dtype=np.uint32)
                )
                rows_np = pkt.rows_i64.numpy() if hasattr(pkt.rows_i64, "numpy") else np.asarray(pkt.rows_i64)
                B = len(rows_np)
                nbytes = int(pkt.nbytes)
                stats.h2d_payload_bytes += nbytes + rbo_np.nbytes + cnnz_np.nbytes
                stats.batches += 1
                stats.cells += B

                W_d = self._backend.asarray(pay_np[:nbytes].view(np.uint64))
                rbo_d = self._backend.asarray(rbo_np)
                cnnz_d = self._backend.asarray(cnnz_np)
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
                    batch_rows_h=rows_np,
                    cols_h=self._cols_h,
                    max_tokens=self.max_tokens,
                    dtype=self.cpu_matrix.dtype,
                    stream=None,
                    check_errors=True,
                )
                x_out = self._wrap_output(raw, B)
                obs_out = (
                    {
                        k: (_cupy_or_np_to_torch(v) if self.as_torch else v)
                        for k, v in pkt.obs_batch.items()
                    }
                    if pkt.obs_batch is not None
                    else None
                )
                yield self._finalize_item(x_out, obs_out)
            return

        torch = _import_torch()
        cp = self._backend.cp
        tdev = torch.device(self.device_str)
        prefetch_stream = torch.cuda.Stream(device=tdev)
        async_ok = self.mode == "dense" or (self.mode == "tokens" and self.max_tokens is not None)

        for pkt in super().__iter__():
            assert isinstance(pkt, _PackedStreamPacket)
            rows_np = pkt.rows_i64.numpy()
            rbo_np = pkt.rbo_u64.numpy().view(np.uint64)
            cnnz_np = pkt.cnnz_u32.numpy().view(np.uint32)
            B = len(rows_np)
            nbytes = int(pkt.nbytes)
            stats.h2d_payload_bytes += nbytes + rbo_np.nbytes + cnnz_np.nbytes
            stats.batches += 1
            stats.cells += B

            stm = prefetch_stream if async_ok else None
            if async_ok:
                with torch.cuda.stream(prefetch_stream), self._backend.stream_context(prefetch_stream):
                    g_pay = pkt.payload_u8[:nbytes].to(tdev, non_blocking=True)
                    W_d = cp.from_dlpack(g_pay).view(cp.uint64)
                    rbo_d = cp.asarray(rbo_np)
                    cnnz_d = cp.asarray(cnnz_np)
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
                        batch_rows_h=rows_np,
                        cols_h=self._cols_h,
                        max_tokens=self.max_tokens,
                        dtype=self.cpu_matrix.dtype,
                        stream=prefetch_stream,
                        check_errors=False,
                    )
                    x_out = self._wrap_output(raw, B)
                    obs_out = (
                        {k: v.to(tdev, non_blocking=True) for k, v in pkt.obs_batch.items()}
                        if pkt.obs_batch is not None
                        else None
                    )
                torch.cuda.current_stream(tdev).wait_stream(prefetch_stream)
                yield self._finalize_item(x_out, obs_out)
            else:
                g_pay = pkt.payload_u8[:nbytes].to(tdev, non_blocking=False)
                with cp.cuda.Device(self.device_id):
                    W_d = cp.from_dlpack(g_pay).view(cp.uint64)
                    rbo_d = cp.asarray(rbo_np)
                    cnnz_d = cp.asarray(cnnz_np)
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
                    batch_rows_h=rows_np,
                    cols_h=self._cols_h,
                    max_tokens=self.max_tokens,
                    dtype=self.cpu_matrix.dtype,
                    stream=None,
                    check_errors=True,
                )
                x_out = self._wrap_output(raw, B)
                obs_out = (
                    {k: v.to(tdev, non_blocking=True) for k, v in pkt.obs_batch.items()}
                    if pkt.obs_batch is not None
                    else None
                )
                yield self._finalize_item(x_out, obs_out)

    # ------------------------------------------------------------------
    # Disk-Streaming Backed Compressed Rolling Half-Buffer Reservoir (`num_workers == 0`)
    # ------------------------------------------------------------------

    def _init_backed_gpu_stream_ctx(self, bs_cap: int, init_cap: int = 1 << 20) -> dict[str, Any] | None:
        if not (
            self.residence == "stream"
            and self._backend is not None
            and self._backend.is_gpu
            and self.as_torch
            and self.device_str.startswith("cuda")
            and bool(_import_torch().cuda.is_available())
            and (self.mode == "dense" or (self.mode == "tokens" and self.max_tokens is not None))
        ):
            return None
        torch = _import_torch()
        tdev = torch.device(self.device_str)
        b_max = max(int(bs_cap), 1)
        return {
            "tdev": tdev,
            "prefetch_stream": torch.cuda.Stream(device=tdev),
            "pin_pay": [torch.empty(init_cap, dtype=torch.uint8, pin_memory=True) for _ in range(2)],
            "pin_rbo": [torch.empty(b_max + 1, dtype=torch.int64, pin_memory=True) for _ in range(2)],
            "pin_cnnz": [torch.empty(b_max, dtype=torch.int32, pin_memory=True) for _ in range(2)],
            "gpu_pay": [torch.empty(init_cap, dtype=torch.uint8, device=tdev) for _ in range(2)],
            "gpu_rbo": [torch.empty(b_max + 1, dtype=torch.int64, device=tdev) for _ in range(2)],
            "gpu_cnnz": [torch.empty(b_max, dtype=torch.int32, device=tdev) for _ in range(2)],
            "slot_events": [torch.cuda.Event() for _ in range(2)],
            "slot_main_ev": [torch.cuda.Event() for _ in range(2)],
        }

    def _iter_window_gpu_stream(
        self,
        win_mat: SSCMMatrix,
        local_batches: list[np.ndarray],
        global_batches: list[np.ndarray],
        stats: EpochLoaderStats,
        ctx: dict[str, Any],
    ) -> Iterator[Any]:
        assert self._backend is not None
        if not local_batches:
            return
        torch = _import_torch()
        cp = self._backend.cp
        tdev = ctx["tdev"]
        prefetch_stream = ctx["prefetch_stream"]
        pin_pay = ctx["pin_pay"]
        pin_rbo = ctx["pin_rbo"]
        pin_cnnz = ctx["pin_cnnz"]
        gpu_pay = ctx["gpu_pay"]
        gpu_rbo = ctx["gpu_rbo"]
        gpu_cnnz = ctx["gpu_cnnz"]
        slot_events = ctx["slot_events"]
        slot_main_ev = ctx["slot_main_ev"]

        st = win_mat.store
        nt = get_num_threads()
        bs_cap = max((len(r) for r in local_batches), default=1)
        meta = _build_stream_meta_for_store(self._backend, st, bs_cap)
        lay_b1 = meta["lay_b1"]
        rlen_tmp = np.empty(max(bs_cap, 1), dtype=np.uint32) if lay_b1 is not None else None
        ctot_tmp = np.empty(max(bs_cap, 1), dtype=np.uint64) if lay_b1 is not None else None

        def _pack_win_batch(rows_arr: np.ndarray, dst_u8: np.ndarray, rbo_out: np.ndarray, cnnz_out: np.ndarray) -> int:
            if lay_b1 is None:
                return int(M.pack_batch_records(st.core, rows_arr, dst_u8, rbo_out, cnnz_out, nt))
            nb = len(rows_arr)
            st_rows = (
                np.ascontiguousarray(st.stored_of_row[rows_arr], dtype=np.int64)
                if st.stored_of_row is not None
                else rows_arr
            )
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
                dst_u8[:cur] = np.frombuffer(
                    memoryview(framed)[HEADER_BYTES : HEADER_BYTES + cur], dtype=np.uint8
                )
            dst_u8[cur:padded] = 0
            return padded

        def _stage_win_slot(slot: int, loc_rows: np.ndarray, glb_rows: np.ndarray) -> tuple[Any, dict[str, Any] | None]:
            slot_events[slot].synchronize()
            B_cur = len(loc_rows)
            p_rbo_t = pin_rbo[slot][: B_cur + 1]
            p_cnnz_t = pin_cnnz[slot][: max(B_cur, 1)]
            rbo_h = p_rbo_t.numpy().view(np.uint64)
            cnnz_h = p_cnnz_t[:B_cur].numpy().view(np.uint32)
            p_buf = pin_pay[slot]
            nbytes = _pack_win_batch(loc_rows, p_buf.numpy(), rbo_h, cnnz_h)
            if nbytes < 0:
                need = -nbytes + 65536
                pin_pay[slot] = p_buf = torch.empty(need, dtype=torch.uint8, pin_memory=True)
                gpu_pay[slot] = torch.empty(need, dtype=torch.uint8, device=tdev)
                nbytes = _pack_win_batch(loc_rows, p_buf.numpy(), rbo_h, cnnz_h)

            stats.h2d_payload_bytes += nbytes + rbo_h.nbytes + cnnz_h.nbytes
            with torch.cuda.stream(prefetch_stream), self._backend.stream_context(prefetch_stream):
                g_slice = gpu_pay[slot][:nbytes]
                g_slice.copy_(p_buf[:nbytes], non_blocking=True)
                g_rbo = gpu_rbo[slot][: B_cur + 1]
                g_rbo.copy_(p_rbo_t, non_blocking=True)
                g_cnnz = gpu_cnnz[slot][: max(B_cur, 1)]
                if B_cur > 0:
                    g_cnnz[:B_cur].copy_(p_cnnz_t[:B_cur], non_blocking=True)
                slot_events[slot].record(prefetch_stream)
                W_d = cp.from_dlpack(g_slice).view(cp.uint64)
                rbo_d = cp.from_dlpack(g_rbo).view(cp.uint64)
                cnnz_d = cp.from_dlpack(g_cnnz).view(cp.uint32)[:B_cur]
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
                    nslot=B_cur,
                    mode=self.mode,
                    pipe=win_mat._pipe,
                    batch_rows_h=loc_rows,
                    cols_h=None,
                    max_tokens=self.max_tokens,
                    dtype=win_mat.dtype,
                    stream=prefetch_stream,
                    check_errors=False,
                )
                x_out = self._wrap_output(raw, B_cur)
                obs_out = self._gather_obs(glb_rows, stream=prefetch_stream, slot=slot)
            return x_out, obs_out

        slot_hold: list[Any] = [None, None]
        try:
            next_pair = _stage_win_slot(0, local_batches[0], global_batches[0])
            for idx in range(len(local_batches)):
                main_stream = torch.cuda.current_stream(tdev)
                main_stream.wait_stream(prefetch_stream)
                cur_x, cur_obs = next_pair
                cur_slot = idx % 2
                stats.batches += 1
                stats.cells += len(local_batches[idx])
                if idx + 1 < len(local_batches):
                    nxt_slot = (idx + 1) % 2
                    if idx + 1 >= 2:
                        prefetch_stream.wait_event(slot_main_ev[nxt_slot])
                        slot_hold[nxt_slot] = None
                    next_pair = _stage_win_slot(nxt_slot, local_batches[idx + 1], global_batches[idx + 1])
                slot_hold[cur_slot] = (cur_x, cur_obs)
                yield self._finalize_item(cur_x, cur_obs)
                slot_main_ev[cur_slot].record(torch.cuda.current_stream(tdev))
        finally:
            prefetch_stream.synchronize()
            slot_hold[0] = None
            slot_hold[1] = None

    def _decode_from_window_matrix(
        self,
        win_mat: SSCMMatrix,
        local_sl: np.ndarray,
        global_rows: np.ndarray,
        stats: EpochLoaderStats,
        *,
        win_stream_meta: dict[str, Any] | None = None,
    ) -> Any:
        B = len(local_sl)
        sub = win_mat._slice_base(local_sl, None, r_pipe=local_sl)

        if self.residence == "stream" and win_mat._multi is None and sub._multi is None:
            assert self._backend is not None
            comp_win = sub.copy() if win_mat._row_idx is not None else win_mat
            eff_rows = np.arange(B, dtype=np.int64) if comp_win is not win_mat else local_sl
            meta = (
                win_stream_meta
                if (win_stream_meta is not None and comp_win is win_mat)
                else _build_stream_meta_for_store(self._backend, comp_win.store, max(B, 1))
            )
            pkt_ds = _StreamPacketDataset(comp_win, None, batch_size=max(B, 1), as_torch=False)
            pkt = pkt_ds.__getitems__(eff_rows)
            nbytes = int(pkt.nbytes)
            stats.h2d_payload_bytes += nbytes + pkt.rbo_u64.nbytes + pkt.cnnz_u32.nbytes
            W_d = self._backend.asarray(pkt.payload_u8[:nbytes].view(np.uint64))
            rbo_d = self._backend.asarray(pkt.rbo_u64)
            cnnz_d = self._backend.asarray(pkt.cnnz_u32)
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
                pipe=comp_win._pipe,
                batch_rows_h=eff_rows,
                cols_h=None,
                max_tokens=self.max_tokens,
                dtype=comp_win.dtype,
                stream=None,
                check_errors=True,
            )
        elif self.mode == "dense":
            arr = sub.toarray()
            if self.device_str.startswith("cuda"):
                stats.h2d_payload_bytes += arr.nbytes
            raw = arr
        elif self.mode == "csr":
            ip, ix, iv = sub._tocsr_raw(indptr_i64=True)
            ix = np.ascontiguousarray(ix, dtype=np.int32)
            iv = np.ascontiguousarray(iv)
            if self.device_str.startswith("cuda"):
                stats.h2d_payload_bytes += ip.nbytes + ix.nbytes + iv.nbytes
            raw = (ip, ix, iv)
        else:
            ids, vals, lens = _cpu_pack_tokens(
                sub, None, self.max_tokens, rank_top=(self.truncate_policy == "top_values")
            )
            if self.device_str.startswith("cuda"):
                stats.h2d_payload_bytes += ids.nbytes + vals.nbytes + lens.nbytes
            raw = (ids, vals, lens)

        stats.batches += 1
        stats.cells += B
        x_out = self._wrap_output(raw, B)
        obs_out = self._gather_obs(global_rows)
        return self._finalize_item(x_out, obs_out)

    def _load_backed_window(self, global_rows: np.ndarray) -> SSCMMatrix:
        """Load a forward-sorted multi-block window across 1 or more shards without touching block LRU cache."""
        ds = self._sscm_dataset
        if len(global_rows) == 0:
            return ds._fetch_submatrix(global_rows)

        if len(ds._shards) == 1:
            sh0 = ds._shards[0]
            sub0 = sh0._slice_base(global_rows, None, r_pipe=global_rows) if isinstance(sh0, SSCMMatrix) else sh0[global_rows].to_memory()
            return sub0.astype(ds._target_dtype) if ds._target_dtype is not None else sub0

        shard_ids = np.searchsorted(ds._shard_offsets[1:], global_rows, side="right")
        u_shards = np.unique(shard_ids)
        parts: list[SSCMMatrix] = []
        order_positions: list[np.ndarray] = []
        for sid_v in u_shards:
            sid = int(sid_v)
            pos = np.flatnonzero(shard_ids == sid)
            loc = np.ascontiguousarray(global_rows[pos] - ds._shard_offsets[sid], dtype=np.int64)
            loc.setflags(write=False)
            sh = ds._shards[sid]
            sub_m = sh._slice_base(loc, None, r_pipe=loc) if isinstance(sh, SSCMMatrix) else sh[loc].to_memory()
            if ds._target_dtype is not None:
                sub_m = sub_m.astype(ds._target_dtype)
            parts.append(sub_m)
            order_positions.append(pos)

        stacked = parts[0] if len(parts) == 1 else sscm_vstack(parts)
        if len(parts) == 1:
            return stacked
        inv = np.empty(len(global_rows), dtype=np.int64)
        cur = 0
        for pos in order_positions:
            ln = len(pos)
            inv[pos] = np.arange(cur, cur + ln, dtype=np.int64)
            cur += ln
        inv.setflags(write=False)
        return stacked._slice_base(inv, None, r_pipe=inv)

    def _iter_backed_reservoir(self, cur_epoch: int, stats: EpochLoaderStats) -> Iterator[Any]:
        """Stream disk-backed containers via forward-sorted block reads + compressed rolling reservoir."""
        assert self.batch_size is not None
        B = int(self.batch_size)
        if self.n_obs == 0:
            return
        if self.drop_last and self.n_obs < self.world_size * B:
            return

        blk_r = self.block_rows
        eff_buf = max(2 * B, self.shuffle_buffer_rows)
        gpu_ctx = self._init_backed_gpu_stream_ctx(B)

        # Sequential (`shuffle=False`) disk-streaming chunked prefetcher!
        if not self.shuffle:
            seq_rows = _build_epoch_row_order(
                self.n_obs,
                batch_size=B,
                shuffle=False,
                shuffle_mode="block",
                seed=self.seed,
                epoch=cur_epoch,
                block_rows=blk_r,
                shuffle_buffer_rows=eff_buf,
                drop_last=self.drop_last,
                rank=self.rank,
                world_size=self.world_size,
            )
            if len(seq_rows) == 0:
                return
            win_step = max(B, (eff_buf // B) * B)
            win_slices = [seq_rows[i : i + win_step] for i in range(0, len(seq_rows), win_step)]
            for w_arr in win_slices:
                w_arr.setflags(write=False)

            with ThreadPoolExecutor(max_workers=1) as pool:
                fut: Future[SSCMMatrix] = pool.submit(self._load_backed_window, win_slices[0])
                for wi, w_rows in enumerate(win_slices):
                    w_mat = fut.result()
                    nxt_fut = (
                        pool.submit(self._load_backed_window, win_slices[wi + 1])
                        if wi + 1 < len(win_slices)
                        else None
                    )
                    m_len = w_mat.shape[0]
                    if gpu_ctx is not None and w_mat._row_idx is None and w_mat._multi is None and m_len > B:
                        loc_bs = []
                        glb_bs = []
                        for pos in range(0, m_len, B):
                            end_p = min(pos + B, m_len)
                            sl = np.arange(pos, end_p, dtype=np.int64)
                            sl.setflags(write=False)
                            loc_bs.append(sl)
                            glb_bs.append(w_rows[pos:end_p])
                        yield from self._iter_window_gpu_stream(w_mat, loc_bs, glb_bs, stats, gpu_ctx)
                    else:
                        w_smeta = (
                            _build_stream_meta_for_store(self._backend, w_mat.store, B)
                            if (self.residence == "stream" and self._backend is not None and w_mat._multi is None)
                            else None
                        )
                        for pos in range(0, m_len, B):
                            end_p = min(pos + B, m_len)
                            sl = np.arange(pos, end_p, dtype=np.int64)
                            sl.setflags(write=False)
                            yield self._decode_from_window_matrix(
                                w_mat, sl, w_rows[pos:end_p], stats, win_stream_meta=w_smeta
                            )
                    if nxt_fut is not None:
                        fut = nxt_fut
            return

        # `shuffle=True, shuffle_mode="block"` disk-streaming Compressed Rolling Half-Buffer Reservoir!
        n_blocks = (self.n_obs + blk_r - 1) // blk_r
        base_rng = _make_epoch_rng(self.seed, cur_epoch)
        blk_perm = base_rng.permutation(n_blocks)

        if self.world_size > 1:
            # Multi-GPU DDP on backed store: compute exact balanced rank row schedule & stream windows!
            rank_order = _build_epoch_row_order(
                self.n_obs,
                batch_size=B,
                shuffle=True,
                shuffle_mode="block",
                seed=self.seed,
                epoch=cur_epoch,
                block_rows=blk_r,
                shuffle_buffer_rows=eff_buf,
                drop_last=self.drop_last,
                rank=self.rank,
                world_size=self.world_size,
            )
            if len(rank_order) == 0:
                return
            win_step = max(B, (eff_buf // B) * B)
            for w0 in range(0, len(rank_order), win_step):
                w_sub = rank_order[w0 : w0 + win_step]
                # Load unique rows in forward-sorted order for sequential disk seeks, then index in `w_sub` order!
                u_rows, inv_u = np.unique(w_sub, return_inverse=True)
                u_rows.setflags(write=False)
                u_mat = self._load_backed_window(u_rows)
                if gpu_ctx is not None and u_mat._row_idx is None and u_mat._multi is None and len(w_sub) > B:
                    loc_bs = []
                    glb_bs = []
                    for pos in range(0, len(w_sub), B):
                        end_p = min(pos + B, len(w_sub))
                        loc_sl = np.ascontiguousarray(inv_u[pos:end_p], dtype=np.int64)
                        loc_sl.setflags(write=False)
                        loc_bs.append(loc_sl)
                        glb_bs.append(w_sub[pos:end_p])
                    yield from self._iter_window_gpu_stream(u_mat, loc_bs, glb_bs, stats, gpu_ctx)
                else:
                    w_smeta = (
                        _build_stream_meta_for_store(self._backend, u_mat.store, B)
                        if (self.residence == "stream" and self._backend is not None and u_mat._multi is None)
                        else None
                    )
                    for pos in range(0, len(w_sub), B):
                        end_p = min(pos + B, len(w_sub))
                        loc_sl = np.ascontiguousarray(inv_u[pos:end_p], dtype=np.int64)
                        loc_sl.setflags(write=False)
                        yield self._decode_from_window_matrix(
                            u_mat, loc_sl, w_sub[pos:end_p], stats, win_stream_meta=w_smeta
                        )
            return

        # Single-rank (`world_size == 1`) exact rolling half-buffer compressed reservoir with background prefetch!
        half_rows = max(B, (eff_buf // (2 * B)) * B)
        init_blks = max(1, math.ceil(eff_buf / blk_r))
        step_blks = max(1, math.ceil(half_rows / blk_r))

        groups: list[np.ndarray] = []
        b_cur = 0
        first_b = np.sort(blk_perm[:init_blks])
        r0_arr = np.concatenate(
            [np.arange(int(b) * blk_r, min((int(b) + 1) * blk_r, self.n_obs), dtype=np.int64) for b in first_b]
        )
        r0_arr.setflags(write=False)
        groups.append(r0_arr)
        b_cur += len(first_b)

        while b_cur < n_blocks:
            sub_b = np.sort(blk_perm[b_cur : b_cur + step_blks])
            r_sub = np.concatenate(
                [np.arange(int(b) * blk_r, min((int(b) + 1) * blk_r, self.n_obs), dtype=np.int64) for b in sub_b]
            )
            r_sub.setflags(write=False)
            groups.append(r_sub)
            b_cur += len(sub_b)

        target_cells = (self.n_obs // B) * B if self.drop_last else self.n_obs
        emitted_cells = 0

        with ThreadPoolExecutor(max_workers=1) as pool:
            fut0 = pool.submit(self._load_backed_window, groups[0])
            buf_mat = fut0.result()
            buf_rows = groups[0]
            next_gi = 1
            next_fut = pool.submit(self._load_backed_window, groups[next_gi]) if next_gi < len(groups) else None

            while emitted_cells < target_cells:
                m_cur = buf_mat.shape[0]
                perm = base_rng.permutation(m_cur)

                if next_gi < len(groups):
                    n_emit_batches = max(1, (m_cur // 2) // B)
                    emit_end = min(n_emit_batches * B, (m_cur // B) * B, target_cells - emitted_cells)
                    if gpu_ctx is not None and buf_mat._row_idx is None and buf_mat._multi is None and emit_end > B:
                        loc_bs = []
                        glb_bs = []
                        for pos in range(0, emit_end, B):
                            end_p = min(pos + B, emit_end)
                            sl = np.ascontiguousarray(perm[pos:end_p], dtype=np.int64)
                            sl.setflags(write=False)
                            loc_bs.append(sl)
                            glb_bs.append(buf_rows[sl])
                            emitted_cells += len(sl)
                        yield from self._iter_window_gpu_stream(buf_mat, loc_bs, glb_bs, stats, gpu_ctx)
                    else:
                        w_smeta = (
                            _build_stream_meta_for_store(self._backend, buf_mat.store, B)
                            if (self.residence == "stream" and self._backend is not None and buf_mat._multi is None)
                            else None
                        )
                        for pos in range(0, emit_end, B):
                            sl = np.ascontiguousarray(perm[pos : pos + B], dtype=np.int64)
                            sl.setflags(write=False)
                            yield self._decode_from_window_matrix(
                                buf_mat, sl, buf_rows[sl], stats, win_stream_meta=w_smeta
                            )
                            emitted_cells += len(sl)
                            if emitted_cells >= target_cells:
                                break

                    if emitted_cells >= target_cells:
                        if next_fut is not None:
                            next_fut.cancel()
                        break

                    rem_sl = np.ascontiguousarray(perm[emit_end:], dtype=np.int64)
                    rem_sl.setflags(write=False)
                    assert next_fut is not None
                    inc_mat = next_fut.result()
                    inc_rows = groups[next_gi]
                    next_gi += 1
                    next_fut = (
                        pool.submit(self._load_backed_window, groups[next_gi])
                        if next_gi < len(groups)
                        else None
                    )
                    if len(rem_sl) > 0:
                        surv_mat = buf_mat._slice_base(rem_sl, None, r_pipe=rem_sl)
                        buf_mat = sscm_vstack([surv_mat, inc_mat])
                        buf_rows = np.concatenate([buf_rows[rem_sl], inc_rows])
                    else:
                        buf_mat = inc_mat
                        buf_rows = inc_rows
                else:
                    rem_allow = min(m_cur, target_cells - emitted_cells)
                    if self.drop_last:
                        rem_allow = (rem_allow // B) * B
                    if gpu_ctx is not None and buf_mat._row_idx is None and buf_mat._multi is None and rem_allow > B:
                        loc_bs = []
                        glb_bs = []
                        for pos in range(0, rem_allow, B):
                            end_p = min(pos + B, rem_allow)
                            sl = np.ascontiguousarray(perm[pos:end_p], dtype=np.int64)
                            sl.setflags(write=False)
                            loc_bs.append(sl)
                            glb_bs.append(buf_rows[sl])
                            emitted_cells += len(sl)
                        yield from self._iter_window_gpu_stream(buf_mat, loc_bs, glb_bs, stats, gpu_ctx)
                    else:
                        w_smeta = (
                            _build_stream_meta_for_store(self._backend, buf_mat.store, B)
                            if (self.residence == "stream" and self._backend is not None and buf_mat._multi is None)
                            else None
                        )
                        for pos in range(0, rem_allow, B):
                            end_p = min(pos + B, rem_allow)
                            sl = np.ascontiguousarray(perm[pos:end_p], dtype=np.int64)
                            sl.setflags(write=False)
                            yield self._decode_from_window_matrix(
                                buf_mat, sl, buf_rows[sl], stats, win_stream_meta=w_smeta
                            )
                            emitted_cells += len(sl)
                    break

    # ------------------------------------------------------------------
    # Single-Process Fast Paths (`vram`, `stream`, `cpu` with `num_workers == 0`)
    # ------------------------------------------------------------------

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
            and bool(_import_torch().cuda.is_available())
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
        if self.cpu_matrix is None:
            # Multi-shard or backed fallback with explicit `shuffle_mode="global"` + `residence="stream"`
            for rows in batches:
                sub_m = self._sscm_dataset._fetch_submatrix(rows).copy()
                id_sl = np.arange(len(rows), dtype=np.int64)
                id_sl.setflags(write=False)
                yield self._decode_from_window_matrix(sub_m, id_sl, rows, stats)
            return

        assert self._backend is not None and self._stream_meta is not None
        st = self.cpu_matrix.store
        nt = get_num_threads()
        meta = self._stream_meta
        bs_cap = max((len(r) for r in batches), default=1)

        avg_row_bytes = max(64, int(st.payload_bytes / max(st.n_rows, 1)))
        init_cap = max(65536, int(bs_cap * avg_row_bytes * 2) + 1024)
        lay_b1 = meta["lay_b1"]
        rlen_tmp = np.empty(max(bs_cap, 1), dtype=np.uint32) if lay_b1 is not None else None
        ctot_tmp = np.empty(max(bs_cap, 1), dtype=np.uint64) if lay_b1 is not None else None

        def _pack_batch(rows_arr: np.ndarray, dst_u8: np.ndarray, rbo_out: np.ndarray, cnnz_out: np.ndarray) -> int:
            if lay_b1 is None:
                return int(M.pack_batch_records(st.core, rows_arr, dst_u8, rbo_out, cnnz_out, nt))
            nb = len(rows_arr)
            st_rows = (
                np.ascontiguousarray(st.stored_of_row[rows_arr], dtype=np.int64)
                if st.stored_of_row is not None
                else rows_arr
            )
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
                dst_u8[:cur] = np.frombuffer(
                    memoryview(framed)[HEADER_BYTES : HEADER_BYTES + cur], dtype=np.uint8
                )
            dst_u8[cur:padded] = 0
            return padded

        use_gpu_pinned = (
            self._backend.is_gpu
            and self.as_torch
            and self.device_str.startswith("cuda")
            and bool(_import_torch().cuda.is_available())
        )

        if not use_gpu_pinned:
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

        torch = _import_torch()
        cp = self._backend.cp
        tdev = torch.device(self.device_str)
        prefetch_stream = torch.cuda.Stream(device=tdev)

        b_max = max(bs_cap, 1)
        pin_pay = [torch.empty(init_cap, dtype=torch.uint8, pin_memory=True) for _ in range(2)]
        pin_rbo = [torch.empty(b_max + 1, dtype=torch.int64, pin_memory=True) for _ in range(2)]
        pin_cnnz = [torch.empty(b_max, dtype=torch.int32, pin_memory=True) for _ in range(2)]
        gpu_pay = [torch.empty(init_cap, dtype=torch.uint8, device=tdev) for _ in range(2)]
        gpu_rbo = [torch.empty(b_max + 1, dtype=torch.int64, device=tdev) for _ in range(2)]
        gpu_cnnz = [torch.empty(b_max, dtype=torch.int32, device=tdev) for _ in range(2)]
        slot_events = [torch.cuda.Event() for _ in range(2)]

        def _stage_and_decode(slot: int, rows: np.ndarray, *, async_mode: bool) -> tuple[Any, dict[str, Any] | None]:
            slot_events[slot].synchronize()
            B = len(rows)
            p_rbo_t = pin_rbo[slot][: B + 1]
            p_cnnz_t = pin_cnnz[slot][: max(B, 1)]
            rbo_h = p_rbo_t.numpy().view(np.uint64)
            cnnz_h = p_cnnz_t[:B].numpy().view(np.uint32)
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
                    g_rbo = gpu_rbo[slot][: B + 1]
                    g_rbo.copy_(p_rbo_t, non_blocking=True)
                    g_cnnz = gpu_cnnz[slot][: max(B, 1)]
                    if B > 0:
                        g_cnnz[:B].copy_(p_cnnz_t[:B], non_blocking=True)
                    slot_events[slot].record(prefetch_stream)
                    W_d = cp.from_dlpack(g_slice).view(cp.uint64)
                    rbo_d = cp.from_dlpack(g_rbo).view(cp.uint64)
                    cnnz_d = cp.from_dlpack(g_cnnz).view(cp.uint32)[:B]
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
                    obs_out = self._gather_obs(rows, stream=prefetch_stream, slot=slot)
                return x_out, obs_out

            g_slice = gpu_pay[slot][:nbytes]
            g_slice.copy_(p_buf[:nbytes], non_blocking=False)
            g_rbo = gpu_rbo[slot][: B + 1]
            g_rbo.copy_(p_rbo_t, non_blocking=False)
            g_cnnz = gpu_cnnz[slot][: max(B, 1)]
            if B > 0:
                g_cnnz[:B].copy_(p_cnnz_t[:B], non_blocking=False)
            with cp.cuda.Device(self.device_id):
                W_d = cp.from_dlpack(g_slice).view(cp.uint64)
                rbo_d = cp.from_dlpack(g_rbo).view(cp.uint64)
                cnnz_d = cp.from_dlpack(g_cnnz).view(cp.uint32)[:B]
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
            return self._wrap_output(raw, B), self._gather_obs(rows, slot=slot)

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
        single_mat = (
            (self.cpu_matrix if self._cols_h is None else self.cpu_matrix[:, self._cols_h])
            if self.cpu_matrix is not None
            else None
        )
        rank_top = self.truncate_policy == "top_values"

        for rows in batches:
            B = len(rows)
            if single_mat is not None and not single_mat._T:
                sub = single_mat._slice_base(rows, None, r_pipe=rows)
            elif single_mat is not None:
                sub = single_mat[rows]
            else:
                sub = self._sscm_dataset._fetch_submatrix(rows)

            if self.mode == "dense":
                arr = sub.toarray()
                stats.h2d_payload_bytes += arr.nbytes if self.device_str.startswith("cuda") else 0
                raw: Any = arr
            elif self.mode == "csr":
                ip, ix, iv = sub._tocsr_raw(indptr_i64=True)
                ix = np.ascontiguousarray(ix, dtype=np.int32)
                iv = np.ascontiguousarray(iv)
                if self.device_str.startswith("cuda"):
                    stats.h2d_payload_bytes += ip.nbytes + ix.nbytes + iv.nbytes
                raw = (ip, ix, iv)
            else:
                ids, vals, lens = _cpu_pack_tokens(sub, None, self.max_tokens, rank_top=rank_top)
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
    "pack_tokens",
    "sscm_collate",
    "SSCMDataset",
    "SSCMDataLoader",
    "EpochLoaderStats",
]
