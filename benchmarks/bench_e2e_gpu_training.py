#!/usr/bin/env python3
"""End-to-end PyTorch GPU model training benchmark (`docs/v1-release-todo.md`).

Benchmarks real forward + backward + `AdamW.step()` training throughput across:
  1. Dense HVG Count VAE (`scVI`-style Negative-Binomial VAE on `[B, 2000]`)
  2. Gene-Token Foundation Model (`scGPT`/`TranscriptFormer`-style `bf16` FlashAttention
     Transformer on `[B, max_tokens]` `(gene_id, log1p_val, lengths)`)

Comparing side-by-side:
  - `cscm (residence="vram")`: compressed store co-resident in GPU VRAM alongside model
  - `cscm (residence="stream")`: host-RAM store -> pinned compressed cell-record gather ->
    async PCIe H2D on prefetch CUDA stream -> GPU warp decode (`0 B` store in VRAM!)
  - `cscm (residence="cpu")`: host `CSCM_POOL` decode -> pinned H2D -> GPU
  - `scipy_csr` (`torch.utils.data.DataLoader`, `num_workers = 1, 4, 8`, `pin_memory=True`)
  - `h5ad_csr` (`torch.utils.data.DataLoader`, `num_workers = 4`, backed `.h5ad` on NVMe)
"""
from __future__ import annotations

import argparse
import gc
import json
import os
import platform
import subprocess
import tempfile
import threading
import time
from pathlib import Path
from typing import Any

try:
    import resource
except ImportError:
    resource = None  # type: ignore[assignment]

import h5py
import numpy as np
import scipy.sparse as sp
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import BatchSampler, DataLoader, Dataset, RandomSampler

import cscm
from cscm.torch import CSCMDataLoader


# ------------------------------------------------------------------ Hardware Telemetry Helpers

def host_rss_mb() -> float:
    """Return RSS in MB from `/proc/self/status` (Linux) or `getrusage` (macOS)."""
    try:
        with open("/proc/self/status", "r") as f:
            for line in f:
                if line.startswith("VmRSS:"):
                    return int(line.split()[1]) / 1024.0
    except OSError:
        pass
    if resource is not None:
        ru = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
        return (ru / (1024.0 * 1024.0)) if platform.system() == "Darwin" else (ru / 1024.0)
    return 0.0


class GpuUtilSampler:
    """Samples steady-state GPU SM & memory controller utilization via `nvidia-smi`."""

    def __init__(self, interval_s: float = 0.08) -> None:
        self.interval_s = interval_s
        self.sm_samples: list[float] = []
        self.mem_samples: list[float] = []
        self._stop = threading.Event()
        self._thread: threading.Thread | None = None

    def start(self) -> None:
        self._stop.clear()
        self._thread = threading.Thread(target=self._loop, daemon=True)
        self._thread.start()

    def _loop(self) -> None:
        while not self._stop.is_set():
            try:
                out = subprocess.check_output(
                    ["nvidia-smi", "--query-gpu=utilization.gpu,utilization.memory", "--format=csv,noheader,nounits"],
                    text=True,
                    stderr=subprocess.DEVNULL,
                ).strip()
                first = out.splitlines()[0]
                parts = [float(x.strip()) for x in first.split(",")]
                if len(parts) >= 2:
                    self.sm_samples.append(parts[0])
                    self.mem_samples.append(parts[1])
            except Exception:
                pass
            self._stop.wait(self.interval_s)

    def stop(self) -> tuple[float, float]:
        self._stop.set()
        if self._thread is not None:
            self._thread.join(timeout=1.0)
        sm = float(np.mean(self.sm_samples)) if self.sm_samples else 0.0
        mem = float(np.mean(self.mem_samples)) if self.mem_samples else 0.0
        return sm, mem


def current_total_vram_mb(extra_cscm_loader: CSCMDataLoader | None = None) -> float:
    torch_peak = torch.cuda.max_memory_allocated()
    cupy_used = 0
    try:
        import cupy as cp

        cupy_used = cp.get_default_memory_pool().total_bytes()
    except Exception:
        pass
    # Note: CuPy `DeviceStore` & scratch buffers live in `cp.get_default_memory_pool().total_bytes()`
    return (torch_peak + cupy_used) / 1e6


# ------------------------------------------------------------------ Representative Neural Networks

class CountVAE(nn.Module):
    """`scVI`-style Negative-Binomial Count Variational Autoencoder on `[B, n_hvg]`."""

    def __init__(self, n_in: int = 2000, n_hidden: int = 1024, n_latent: int = 64) -> None:
        super().__init__()
        self.enc = nn.Sequential(
            nn.Linear(n_in, n_hidden),
            nn.LayerNorm(n_hidden),
            nn.SiLU(),
            nn.Linear(n_hidden, n_hidden // 2),
            nn.LayerNorm(n_hidden // 2),
            nn.SiLU(),
        )
        self.fc_mu = nn.Linear(n_hidden // 2, n_latent)
        self.fc_lv = nn.Linear(n_hidden // 2, n_latent)
        self.dec = nn.Sequential(
            nn.Linear(n_latent, n_hidden // 2),
            nn.LayerNorm(n_hidden // 2),
            nn.SiLU(),
            nn.Linear(n_hidden // 2, n_hidden),
            nn.LayerNorm(n_hidden),
            nn.SiLU(),
            nn.Linear(n_hidden, n_in),
        )
        self.log_theta = nn.Parameter(torch.zeros(n_in))

    def forward_loss(self, x_counts: torch.Tensor) -> torch.Tensor:
        lib = x_counts.sum(dim=-1, keepdim=True).clamp_min(1.0)
        x_in = torch.log1p(x_counts)
        h = self.enc(x_in)
        mu_z = self.fc_mu(h)
        lv_z = self.fc_lv(h).clamp(-8.0, 8.0)
        std = torch.exp(0.5 * lv_z)
        z = mu_z + std * torch.randn_like(std)
        px_scale = F.softmax(self.dec(z), dim=-1)
        px_rate = px_scale * lib
        theta = F.softplus(self.log_theta).unsqueeze(0) + 1e-4

        # Negative-Binomial log-likelihood (`scVI` formulation) in fp32 for lgamma stability
        x32 = x_counts.float()
        mu32 = px_rate.float() + 1e-6
        th32 = theta.float()
        t1 = torch.lgamma(x32 + th32) - torch.lgamma(th32) - torch.lgamma(x32 + 1.0)
        t2 = th32 * (torch.log(th32) - torch.log(th32 + mu32)) + x32 * (torch.log(mu32) - torch.log(th32 + mu32))
        nb_nll = -(t1 + t2).sum(dim=-1)
        kl = -0.5 * (1.0 + lv_z.float() - mu_z.float().pow(2) - lv_z.float().exp()).sum(dim=-1)
        return (nb_nll + kl).mean()


class FlashTransformerBlock(nn.Module):
    """Pre-LN Transformer block using PyTorch `F.scaled_dot_product_attention` (FlashAttention)."""

    def __init__(self, d_model: int, nhead: int, d_ff: int) -> None:
        super().__init__()
        self.d_model = d_model
        self.nhead = nhead
        self.head_dim = d_model // nhead
        self.ln1 = nn.LayerNorm(d_model)
        self.qkv = nn.Linear(d_model, 3 * d_model)
        self.proj = nn.Linear(d_model, d_model)
        self.ln2 = nn.LayerNorm(d_model)
        self.ff = nn.Sequential(
            nn.Linear(d_model, d_ff),
            nn.GELU(),
            nn.Linear(d_ff, d_model),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        B, T, C = x.shape
        qkv = self.qkv(self.ln1(x)).view(B, T, 3, self.nhead, self.head_dim)
        q, k, v = qkv.unbind(dim=2)
        q = q.transpose(1, 2)
        k = k.transpose(1, 2)
        v = v.transpose(1, 2)
        attn = F.scaled_dot_product_attention(q, k, v)
        x = x + self.proj(attn.transpose(1, 2).contiguous().view(B, T, C))
        x = x + self.ff(self.ln2(x))
        return x


class GeneTokenFoundationModel(nn.Module):
    """`scGPT` / `TranscriptFormer`-style Gene-Token Foundation Transformer (`bf16` FlashAttention)."""

    def __init__(self, n_genes: int, d_model: int = 512, nhead: int = 8, n_layers: int = 6, d_ff: int = 2048) -> None:
        super().__init__()
        self.pad_id = n_genes
        self.gene_emb = nn.Embedding(n_genes + 2, d_model)
        self.val_mlp = nn.Sequential(
            nn.Linear(1, d_model),
            nn.SiLU(),
            nn.Linear(d_model, d_model),
        )
        self.mask_vec = nn.Parameter(torch.randn(1, 1, d_model) * 0.02)
        self.blocks = nn.ModuleList([FlashTransformerBlock(d_model, nhead, d_ff) for _ in range(n_layers)])
        self.ln_out = nn.LayerNorm(d_model)
        self.pred_head = nn.Linear(d_model, 1)

    def forward_loss(self, gene_ids: torch.Tensor, vals: torch.Tensor, lengths: torch.Tensor) -> torch.Tensor:
        B, T = gene_ids.shape
        pos = torch.arange(T, device=gene_ids.device).unsqueeze(0)
        valid = pos < lengths.unsqueeze(1)
        safe_gids = torch.where(valid, gene_ids.long().clamp(0, self.pad_id), self.pad_id)

        # Mask 15% of valid expressed tokens for masked-expression pretraining
        mask = valid & (torch.rand((B, T), device=gene_ids.device) < 0.15)
        val_emb = self.val_mlp(vals.unsqueeze(-1))
        val_emb = torch.where(mask.unsqueeze(-1), self.mask_vec.to(val_emb.dtype), val_emb)

        x = self.gene_emb(safe_gids) + val_emb
        for blk in self.blocks:
            x = blk(x)
        pred = self.pred_head(self.ln_out(x)).squeeze(-1)

        diff = (pred.float() - vals.float()) ** 2
        denom = mask.float().sum().clamp_min(1.0)
        return (diff * mask.float()).sum() / denom


# ------------------------------------------------------------------ Fair Vectorized PyTorch Baselines

class SciPyCSRDenseDataset(Dataset):
    """Batched `__getitems__` SciPy CSR -> `[B, n_hvg]` float32 Dataset (no per-row Python loop)."""

    def __init__(self, csr: sp.csr_matrix, hvg_cols: np.ndarray) -> None:
        # Pre-slice HVG columns? In real workflows (`AnnLoader`), `adata.X` has all G genes; we test BOTH
        # full-CSR column selection AND pre-sliced CSR if desired; here we slice `csr[rows][:, hvg_cols]`.
        self.csr = csr
        self.hvg_cols = np.ascontiguousarray(hvg_cols)

    def __len__(self) -> int:
        return self.csr.shape[0]

    def __getitems__(self, indices: list[int]) -> torch.Tensor:
        rows = np.asarray(indices, dtype=np.int64)
        sub = self.csr[rows][:, self.hvg_cols]
        arr = np.empty(sub.shape, dtype=np.float32)
        arr.fill(0.0)
        # Fast C-level CSR -> dense fill via SciPy
        dense = sub.toarray()
        return torch.from_numpy(np.ascontiguousarray(dense, dtype=np.float32))


class H5ADCSRDenseDataset(Dataset):
    """On-disk `.h5ad` CSR Dataset (`h5py` per-thread lazy file handle, read-only without SWMR conflict)."""

    def __init__(self, h5_path: str, n_rows: int, n_cols: int, hvg_cols: np.ndarray) -> None:
        self.h5_path = h5_path
        self.n_rows = n_rows
        self.n_cols = n_cols
        self.hvg_cols = np.ascontiguousarray(hvg_cols)
        self._col_map = np.full(self.n_cols, -1, dtype=np.int32)
        self._col_map[self.hvg_cols] = np.arange(len(self.hvg_cols), dtype=np.int32)
        with h5py.File(self.h5_path, "r") as f0:
            self._indptr = np.asarray(f0["X/indptr"][:])
        self._tls = threading.local()
        self._lock = threading.Lock()
        self._open_files: list[h5py.File] = []

    def __len__(self) -> int:
        return self.n_rows

    def _get_file(self) -> h5py.File:
        fh = getattr(self._tls, "fh", None)
        if fh is None or not bool(fh.id):
            fh = h5py.File(self.h5_path, "r")
            self._tls.fh = fh
            with self._lock:
                self._open_files.append(fh)
        return fh

    def close(self) -> None:
        with self._lock:
            files = list(self._open_files)
            self._open_files.clear()
        for fh in files:
            try:
                fh.close()
            except Exception:
                pass

    def __del__(self) -> None:
        try:
            self.close()
        except Exception:
            pass

    def __getitems__(self, indices: list[int]) -> torch.Tensor:
        fh = self._get_file()
        ds_idx = fh["X/indices"]
        ds_dat = fh["X/data"]
        B = len(indices)
        out = np.zeros((B, len(self.hvg_cols)), dtype=np.float32)
        col_map = self._col_map
        indptr = self._indptr
        order = sorted(range(B), key=indices.__getitem__)
        for bi in order:
            r = int(indices[bi])
            p0 = int(indptr[r])
            p1 = int(indptr[r + 1])
            if p1 > p0:
                cols = ds_idx[p0:p1]
                mapped = col_map[cols]
                keep = mapped >= 0
                if np.any(keep):
                    out[bi, mapped[keep]] = ds_dat[p0:p1][keep]
        return torch.from_numpy(out)


class SciPyCSRTokenDataset(Dataset):
    """Vectorized NumPy CSR -> padded `[B, max_tok]` `(gene_ids, vals, lengths)` Dataset."""

    def __init__(self, csr_norm_f32: sp.csr_matrix, max_tokens: int = 1024) -> None:
        self.csr = csr_norm_f32
        self.max_tokens = int(max_tokens)

    def __len__(self) -> int:
        return self.csr.shape[0]

    def __getitems__(self, indices: list[int]) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        rows = np.asarray(indices, dtype=np.int64)
        sub = self.csr[rows]
        B = len(rows)
        indptr = sub.indptr
        raw_lens = np.diff(indptr).astype(np.int32)
        T = int(min(self.max_tokens, int(raw_lens.max(initial=1))))
        T = max(T, 1)
        lens = np.minimum(raw_lens, T).astype(np.int32)

        gids = np.full((B, T), -1, dtype=np.int32)
        vals = np.zeros((B, T), dtype=np.float32)
        # Vectorized scatter when rows fit without truncation, row-slice fallback for truncated rows
        tot = int(indptr[-1])
        if tot > 0:
            row_ids = np.repeat(np.arange(B, dtype=np.int32), raw_lens)
            col_pos = np.arange(tot, dtype=np.int64) - np.repeat(indptr[:-1], raw_lens)
            keep = col_pos < T
            r_k = row_ids[keep]
            c_k = col_pos[keep]
            gids[r_k, c_k] = sub.indices[keep]
            vals[r_k, c_k] = sub.data[keep]

        return torch.from_numpy(gids), torch.from_numpy(vals), torch.from_numpy(lens)


def _pin_batch(batch: Any) -> Any:
    if not torch.cuda.is_available():
        return batch
    if isinstance(batch, torch.Tensor):
        return batch.pin_memory()
    if isinstance(batch, tuple):
        return tuple(x.pin_memory() if isinstance(x, torch.Tensor) else x for x in batch)
    return batch


class _ThreadedPrefetchBatchLoader:
    """Fork-free multi-threaded batch prefetcher with pinned host memory.

    Avoids `os.fork()` inside processes where CUDA, OpenMP, HDF5, and Rust `rayon`
    thread pools are active while overlapping GIL-releasing SciPy/NumPy/HDF5 batch
    construction and `cudaHostAlloc` pinning with GPU training steps.
    """

    def __init__(self, dataset: Any, batch_size: int, num_workers: int, seed: int = 0) -> None:
        self.dataset = dataset
        self.batch_size = int(batch_size)
        self.num_workers = max(0, int(num_workers))
        self.seed = int(seed)
        self._epoch = 0

    def __len__(self) -> int:
        return len(self.dataset) // self.batch_size

    def __iter__(self):
        from collections import deque
        from concurrent.futures import ThreadPoolExecutor

        gen = torch.Generator()
        gen.manual_seed(self.seed + self._epoch)
        self._epoch += 1
        sampler = BatchSampler(RandomSampler(self.dataset, generator=gen), batch_size=self.batch_size, drop_last=True)
        batch_lists = list(sampler)
        if not batch_lists:
            return

        if self.num_workers <= 0:
            for idxs in batch_lists:
                yield _pin_batch(self.dataset.__getitems__(idxs))
            return

        def _fetch(idxs: list[int]) -> Any:
            return _pin_batch(self.dataset.__getitems__(idxs))

        max_inflight = max(2, self.num_workers * 2)
        ex = ThreadPoolExecutor(max_workers=self.num_workers)
        q: deque[Any] = deque()
        nxt = 0
        try:
            while nxt < len(batch_lists) and len(q) < max_inflight:
                q.append(ex.submit(_fetch, batch_lists[nxt]))
                nxt += 1
            while q:
                fut = q.popleft()
                item = fut.result()
                if nxt < len(batch_lists):
                    q.append(ex.submit(_fetch, batch_lists[nxt]))
                    nxt += 1
                yield item
        finally:
            for fut in q:
                fut.cancel()
            ex.shutdown(wait=True, cancel_futures=True)


def make_torch_batch_loader(dataset: Dataset, batch_size: int, num_workers: int, seed: int = 0) -> Any:
    return _ThreadedPrefetchBatchLoader(dataset, batch_size=batch_size, num_workers=num_workers, seed=seed)


# ------------------------------------------------------------------ Training Loop Harness

def run_vae_benchmark(
    label: str,
    loader: Any,
    n_total_cells: int,
    n_hvg: int,
    warmup_steps: int,
    timed_steps: int,
    is_cscm: bool = False,
    max_wall_s: float | None = None,
) -> dict[str, Any]:
    gc.collect()
    torch.cuda.empty_cache()
    torch.cuda.reset_peak_memory_stats()

    device = torch.device("cuda:0")
    model = CountVAE(n_in=n_hvg).to(device)
    opt = torch.optim.AdamW(model.parameters(), lr=1e-3)
    model.train()

    it = iter(loader)
    # Warmup
    for _ in range(warmup_steps):
        try:
            batch = next(it)
        except StopIteration:
            it = iter(loader)
            batch = next(it)
        x = batch.to(device, non_blocking=True)
        opt.zero_grad(set_to_none=True)
        with torch.amp.autocast("cuda", dtype=torch.bfloat16):
            loss = model.forward_loss(x)
        loss.backward()
        opt.step()
    torch.cuda.synchronize()

    sampler = GpuUtilSampler()
    sampler.start()
    data_wait_list: list[float] = []
    step_list: list[float] = []
    cells_done = 0
    h2d_bytes_accum = 0

    t_wall0 = time.perf_counter()
    for _ in range(timed_steps):
        t_s0 = time.perf_counter()
        try:
            batch = next(it)
        except StopIteration:
            it = iter(loader)
            batch = next(it)
        if not batch.is_cuda:
            h2d_bytes_accum += batch.numel() * batch.element_size()
            x = batch.to(device, non_blocking=True)
        else:
            x = batch
        t_d1 = time.perf_counter()

        opt.zero_grad(set_to_none=True)
        with torch.amp.autocast("cuda", dtype=torch.bfloat16):
            loss = model.forward_loss(x)
        loss.backward()
        opt.step()
        torch.cuda.synchronize()
        t_s1 = time.perf_counter()

        data_wait_list.append(1e3 * (t_d1 - t_s0))
        step_list.append(1e3 * (t_s1 - t_s0))
        cells_done += int(x.shape[0])
        if max_wall_s is not None and len(step_list) >= 3 and (time.perf_counter() - t_wall0) > max_wall_s:
            break

    wall_s = time.perf_counter() - t_wall0
    gpu_sm_pct, gpu_mem_pct = sampler.stop()
    loss_val = float(loss.detach().cpu().item())
    n_done_steps = max(1, len(step_list))

    if is_cscm and loader.residence == "stream":
        st = loader.last_epoch_stats
        h2d_mb_per_batch = (st.h2d_payload_bytes / max(1, st.batches)) / 1e6
    elif is_cscm and loader.residence == "vram":
        h2d_mb_per_batch = 0.0
    elif is_cscm and loader.residence == "cpu":
        st = loader.last_epoch_stats
        h2d_mb_per_batch = (st.h2d_payload_bytes / max(1, st.batches)) / 1e6
    else:
        h2d_mb_per_batch = (h2d_bytes_accum / n_done_steps) / 1e6

    cells_per_s = cells_done / wall_s
    sec_per_epoch = n_total_cells / cells_per_s
    batches_per_epoch = n_total_cells / (cells_done / n_done_steps)
    peak_vram = current_total_vram_mb(loader if is_cscm else None)
    mean_data_ms = float(np.mean(data_wait_list))
    mean_step_ms = float(np.mean(step_list))

    out = {
        "loader": label,
        "workload": "CountVAE_HVG2000",
        "cells_per_sec": cells_per_s,
        "sec_per_epoch": sec_per_epoch,
        "step_ms_mean": mean_step_ms,
        "step_ms_median": float(np.median(step_list)),
        "data_wait_ms_mean": mean_data_ms,
        "data_wait_frac": mean_data_ms / max(1e-6, mean_step_ms),
        "gpu_sm_util_pct": gpu_sm_pct,
        "gpu_mem_util_pct": gpu_mem_pct,
        "peak_vram_mb": peak_vram,
        "h2d_mb_per_batch": h2d_mb_per_batch,
        "h2d_gb_per_epoch": (h2d_mb_per_batch * batches_per_epoch) / 1e3,
        "host_rss_mb": host_rss_mb(),
        "final_loss": loss_val,
    }
    print(f"  [VAE | {label:22s}] {cells_per_s:9,.0f} cells/s | {sec_per_epoch:6.2f} s/ep | "
          f"step={mean_step_ms:6.2f}ms (wait {100*out['data_wait_frac']:4.1f}%) | "
          f"SM={gpu_sm_pct:4.1f}% | VRAM={peak_vram:6.0f}MB | H2D={h2d_mb_per_batch:5.2f}MB/b", flush=True)
    close_it = getattr(it, "close", None)
    if callable(close_it):
        close_it()
    del model, opt, it
    return out


def run_transformer_benchmark(
    label: str,
    loader: Any,
    n_total_cells: int,
    n_genes: int,
    warmup_steps: int,
    timed_steps: int,
    is_cscm: bool = False,
    max_wall_s: float | None = None,
) -> dict[str, Any]:
    gc.collect()
    torch.cuda.empty_cache()
    torch.cuda.reset_peak_memory_stats()

    device = torch.device("cuda:0")
    model = GeneTokenFoundationModel(n_genes=n_genes, d_model=512, nhead=8, n_layers=6, d_ff=2048).to(device)
    opt = torch.optim.AdamW(model.parameters(), lr=3e-4)
    model.train()

    it = iter(loader)
    for _ in range(warmup_steps):
        try:
            gids, vals, lens = next(it)
        except StopIteration:
            it = iter(loader)
            gids, vals, lens = next(it)
        gids = gids.to(device, non_blocking=True)
        vals = vals.to(device, non_blocking=True)
        lens = lens.to(device, non_blocking=True)
        opt.zero_grad(set_to_none=True)
        with torch.amp.autocast("cuda", dtype=torch.bfloat16):
            loss = model.forward_loss(gids, vals, lens)
        loss.backward()
        opt.step()
    torch.cuda.synchronize()

    sampler = GpuUtilSampler()
    sampler.start()
    data_wait_list: list[float] = []
    step_list: list[float] = []
    cells_done = 0
    tokens_done = 0
    h2d_bytes_accum = 0

    t_wall0 = time.perf_counter()
    for _ in range(timed_steps):
        t_s0 = time.perf_counter()
        try:
            gids, vals, lens = next(it)
        except StopIteration:
            it = iter(loader)
            gids, vals, lens = next(it)
        if not gids.is_cuda:
            h2d_bytes_accum += (
                gids.numel() * gids.element_size()
                + vals.numel() * vals.element_size()
                + lens.numel() * lens.element_size()
            )
            gids = gids.to(device, non_blocking=True)
            vals = vals.to(device, non_blocking=True)
            lens = lens.to(device, non_blocking=True)
        t_d1 = time.perf_counter()

        opt.zero_grad(set_to_none=True)
        with torch.amp.autocast("cuda", dtype=torch.bfloat16):
            loss = model.forward_loss(gids, vals, lens)
        loss.backward()
        opt.step()
        torch.cuda.synchronize()
        t_s1 = time.perf_counter()

        data_wait_list.append(1e3 * (t_d1 - t_s0))
        step_list.append(1e3 * (t_s1 - t_s0))
        cells_done += int(gids.shape[0])
        tokens_done += int(lens.sum().item())
        if max_wall_s is not None and len(step_list) >= 3 and (time.perf_counter() - t_wall0) > max_wall_s:
            break

    wall_s = time.perf_counter() - t_wall0
    gpu_sm_pct, gpu_mem_pct = sampler.stop()
    loss_val = float(loss.detach().cpu().item())
    n_done_steps = max(1, len(step_list))

    if is_cscm and loader.residence in ("stream", "cpu"):
        st = loader.last_epoch_stats
        h2d_mb_per_batch = (st.h2d_payload_bytes / max(1, st.batches)) / 1e6
    elif is_cscm and loader.residence == "vram":
        h2d_mb_per_batch = 0.0
    else:
        h2d_mb_per_batch = (h2d_bytes_accum / n_done_steps) / 1e6

    cells_per_s = cells_done / wall_s
    tokens_per_s = tokens_done / wall_s
    sec_per_epoch = n_total_cells / cells_per_s
    batches_per_epoch = n_total_cells / (cells_done / n_done_steps)
    peak_vram = current_total_vram_mb(loader if is_cscm else None)
    mean_data_ms = float(np.mean(data_wait_list))
    mean_step_ms = float(np.mean(step_list))

    out = {
        "loader": label,
        "workload": "GeneTokenTransformer_bf16",
        "cells_per_sec": cells_per_s,
        "tokens_per_sec": tokens_per_s,
        "sec_per_epoch": sec_per_epoch,
        "step_ms_mean": mean_step_ms,
        "step_ms_median": float(np.median(step_list)),
        "data_wait_ms_mean": mean_data_ms,
        "data_wait_frac": mean_data_ms / max(1e-6, mean_step_ms),
        "gpu_sm_util_pct": gpu_sm_pct,
        "gpu_mem_util_pct": gpu_mem_pct,
        "peak_vram_mb": peak_vram,
        "h2d_mb_per_batch": h2d_mb_per_batch,
        "h2d_gb_per_epoch": (h2d_mb_per_batch * batches_per_epoch) / 1e3,
        "host_rss_mb": host_rss_mb(),
        "final_loss": loss_val,
    }
    print(f"  [TF  | {label:22s}] {cells_per_s:9,.0f} cells/s ({tokens_per_s / 1e6:5.2f}M tok/s) | "
          f"{sec_per_epoch:6.2f} s/ep | step={mean_step_ms:6.2f}ms (wait {100*out['data_wait_frac']:4.1f}%) | "
          f"SM={gpu_sm_pct:4.1f}% | VRAM={peak_vram:6.0f}MB | H2D={h2d_mb_per_batch:5.2f}MB/b", flush=True)
    close_it = getattr(it, "close", None)
    if callable(close_it):
        close_it()
    del model, opt, it
    return out


def load_csr_dataset(path: str) -> sp.csr_matrix:
    p = Path(path)
    if p.is_dir():
        indptr = np.load(p / "X.indptr.npy")
        indices = np.load(p / "X.indices.npy")
        data = np.load(p / "X.data.npy")
        meta = json.loads((p / "meta.json").read_text())
        if "shape" in meta:
            shape = (int(meta["shape"][0]), int(meta["shape"][1]))
        elif "n_obs" in meta:
            shape = (int(meta["n_obs"]), int(meta["n_vars"]))
        else:
            shape = (len(indptr) - 1, int(indices.max()) + 1 if len(indices) else 0)
        return sp.csr_matrix((data, indices, indptr), shape=shape)
    if p.suffix == ".npz":
        try:
            return sp.load_npz(p).tocsr()
        except Exception:
            z = np.load(p)
            return sp.csr_matrix((z["data"], z["indices"], z["indptr"]), shape=tuple(int(x) for x in z["shape"]))
    raise ValueError(f"Unsupported dataset path: {path}")


def benchmark_dataset_e2e(
    name: str,
    csr: sp.csr_matrix,
    vae_batch: int = 4096,
    tf_batch: int = 128,
    max_tokens: int = 1024,
    vae_steps: int = 80,
    tf_steps: int = 50,
    include_h5ad: bool = True,
) -> dict[str, Any]:
    n_rows, n_cols = csr.shape
    nnz = int(csr.nnz)
    csr_bytes = int(csr.data.nbytes + csr.indices.nbytes + csr.indptr.nbytes)

    print(f"\n======================================================================", flush=True)
    print(f"E2E GPU Training Benchmark: `{name}` ({n_rows:,} cells x {n_cols:,} genes, nnz={nnz:,})", flush=True)
    print(f"Uncompressed CSR={csr_bytes / 1e9:.2f} GB", flush=True)
    print(f"======================================================================", flush=True)

    cscm.set_num_threads(8)
    X_raw = cscm.CSCMMatrix(csr)
    cscm_bytes = int(X_raw.store.nbytes)
    print(f"Encoded cscm Store: {cscm_bytes / 1e6:.1f} MB ({8.0 * cscm_bytes / max(1, nnz):.2f} bits/nnz, "
          f"{csr_bytes / max(1, cscm_bytes):.1f}x smaller than CSR)", flush=True)

    tot = np.asarray(X_raw.sum(axis=1)).ravel().astype(np.float64)
    sf = np.where(tot > 0, 1e4 / np.maximum(tot, 1.0), 0.0)
    N_norm = X_raw.multiply(sf[:, None]).log1p().astype(np.float32)

    rng = np.random.default_rng(42)
    n_hvg = min(2000, n_cols)
    # Pick top expressed / variable genes realistically
    gene_nnz = X_raw.store.gene_nnz
    hvg_cols = np.sort(np.argsort(gene_nnz)[-n_hvg:]).astype(np.int64)

    vae_results: list[dict[str, Any]] = []
    tf_results: list[dict[str, Any]] = []

    # ---- 1. Dense HVG Count VAE (`[B, 2000]`, raw counts as float32) ----
    print(f"\n--- Workload 1: scVI-style Negative-Binomial Count VAE (B={vae_batch}, HVG={n_hvg}) ---", flush=True)
    for res_mode, nt in (("vram", 4), ("stream", 4), ("stream", 8), ("cpu", 4), ("cpu", 8)):
        cscm.set_num_threads(nt)
        lbl = f"cscm_{res_mode}" if res_mode == "vram" else f"cscm_{res_mode}_nt{nt}"
        ldr = CSCMDataLoader(
            X_raw,
            batch_size=vae_batch,
            shuffle=True,
            drop_last=True,
            cols=hvg_cols,
            mode="dense",
            residence=res_mode,
            device="cuda:0",
            dtype=np.float32,
            as_torch=True,
        )
        vae_results.append(run_vae_benchmark(lbl, ldr, n_rows, n_hvg, warmup_steps=8, timed_steps=vae_steps, is_cscm=True))
        del ldr
        try:
            import cupy as cp

            cp.get_default_memory_pool().free_all_blocks()
        except Exception:
            pass

    ds_csr_dense = SciPyCSRDenseDataset(csr, hvg_cols)
    for nw in (1, 4, 8):
        ldr_sp = make_torch_batch_loader(ds_csr_dense, batch_size=vae_batch, num_workers=nw)
        vae_results.append(run_vae_benchmark(f"scipy_csr_nw{nw}", ldr_sp, n_rows, n_hvg, warmup_steps=5, timed_steps=min(vae_steps, 40)))
        del ldr_sp

    if include_h5ad and nnz <= 600_000_000:
        with tempfile.TemporaryDirectory() as td:
            h5p = os.path.join(td, "csr.h5ad")
            with h5py.File(h5p, "w") as f:
                g = f.create_group("X")
                g.create_dataset("indptr", data=csr.indptr)
                g.create_dataset("indices", data=csr.indices)
                g.create_dataset("data", data=csr.data.astype(np.float32))
            ds_h5 = H5ADCSRDenseDataset(h5p, n_rows, n_cols, hvg_cols)
            ldr_h5 = make_torch_batch_loader(ds_h5, batch_size=vae_batch, num_workers=4)
            vae_results.append(run_vae_benchmark("h5ad_csr_nw4", ldr_h5, n_rows, n_hvg, warmup_steps=3, timed_steps=20))
            del ldr_h5, ds_h5

    # ---- 2. Gene-Token Foundation Transformer (`[B, max_tokens]`, bf16 FlashAttention) ----
    print(f"\n--- Workload 2: Gene-Token Foundation Transformer (B={tf_batch}, max_tok={max_tokens}, bf16 SDPA) ---", flush=True)
    for res_mode, nt in (("vram", 4), ("stream", 4), ("cpu", 4)):
        cscm.set_num_threads(nt)
        lbl = f"cscm_{res_mode}" if res_mode == "vram" else f"cscm_{res_mode}_nt{nt}"
        ldr = CSCMDataLoader(
            N_norm,
            batch_size=tf_batch,
            shuffle=True,
            drop_last=True,
            mode="tokens",
            max_tokens=max_tokens,
            residence=res_mode,
            device="cuda:0",
            dtype=np.float32,
            as_torch=True,
        )
        tf_results.append(run_transformer_benchmark(lbl, ldr, n_rows, n_cols, warmup_steps=6, timed_steps=tf_steps, is_cscm=True))
        del ldr
        try:
            import cupy as cp

            cp.get_default_memory_pool().free_all_blocks()
        except Exception:
            pass

    del ds_csr_dense
    gc.collect()

    # Normalize `csr` in-place in 64k-row chunks (`0` extra GB host RAM at 3.16B nnz!)
    if csr.data.dtype != np.float32:
        csr.data = csr.data.astype(np.float32)
    sf_f32 = sf.astype(np.float32)
    for r0 in range(0, n_rows, 65536):
        r1 = min(r0 + 65536, n_rows)
        p0 = int(csr.indptr[r0])
        p1 = int(csr.indptr[r1])
        if p1 > p0:
            rl = np.diff(csr.indptr[r0 : r1 + 1])
            csr.data[p0:p1] *= np.repeat(sf_f32[r0:r1], rl)
            np.log1p(csr.data[p0:p1], out=csr.data[p0:p1])
    ds_csr_tok = SciPyCSRTokenDataset(csr, max_tokens=max_tokens)
    for nw in (1, 4, 8):
        ldr_tok = make_torch_batch_loader(ds_csr_tok, batch_size=tf_batch, num_workers=nw)
        tf_results.append(run_transformer_benchmark(f"scipy_csr_nw{nw}", ldr_tok, n_rows, n_cols, warmup_steps=5, timed_steps=tf_steps))
        del ldr_tok
    del ds_csr_tok

    return {
        "dataset": name,
        "n_rows": n_rows,
        "n_cols": n_cols,
        "nnz": nnz,
        "csr_gb": csr_bytes / 1e9,
        "cscm_gb": cscm_bytes / 1e9,
        "bits_per_nnz": 8.0 * cscm_bytes / max(1, nnz),
        "vae_batch_size": vae_batch,
        "tf_batch_size": tf_batch,
        "max_tokens": max_tokens,
        "vae_hvg2000": vae_results,
        "gene_token_transformer": tf_results,
    }


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--dataset", action="append", required=True, help="name=path pair")
    ap.add_argument("--vae-batch", type=int, default=4096)
    ap.add_argument("--tf-batch", type=int, default=128)
    ap.add_argument("--max-tokens", type=int, default=1024)
    ap.add_argument("--vae-steps", type=int, default=80)
    ap.add_argument("--tf-steps", type=int, default=50)
    ap.add_argument("--no-h5ad", action="store_true")
    ap.add_argument("--out", type=str, required=True)
    args = ap.parse_args()

    gpu_name = torch.cuda.get_device_name(0)
    gpu_vram_gb = torch.cuda.get_device_properties(0).total_memory / 1e9
    print(f"GPU: {gpu_name} ({gpu_vram_gb:.2f} GB VRAM), PyTorch {torch.__version__}, CUDA {torch.version.cuda}", flush=True)

    payload: dict[str, Any] = {
        "gpu_name": gpu_name,
        "gpu_vram_gb": gpu_vram_gb,
        "torch_version": torch.__version__,
        "cuda_version": torch.version.cuda,
        "datasets": [],
    }
    for spec in args.dataset:
        name, path = spec.split("=", 1)
        csr = load_csr_dataset(path)
        rec = benchmark_dataset_e2e(
            name,
            csr,
            vae_batch=args.vae_batch,
            tf_batch=args.tf_batch,
            max_tokens=args.max_tokens,
            vae_steps=args.vae_steps,
            tf_steps=args.tf_steps,
            include_h5ad=not args.no_h5ad,
        )
        payload["datasets"].append(rec)
        del csr
        gc.collect()

    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    Path(args.out).write_text(json.dumps(payload, indent=2) + "\n")
    print(f"\nWrote E2E training results to {args.out}", flush=True)


if __name__ == "__main__":
    main()
