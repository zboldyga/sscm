"""GPU batch-loading (`gpu_loader.*`) & end-to-end PyTorch `bf16` training (`gpu_train.*`) benchmarks.

Hooks directly into `sscm.torch.SSCMDataLoader` (`residence="vram"` & `residence="stream"`) and the
representative `CountVAE` + `GeneTokenFoundationModel` FlashAttention Transformer architectures from
`benchmarks/bench_e2e_gpu_training.py`, comparing against in-VRAM CuPy CSR, PyTorch `DataLoader`
(`SciPyCSRDenseDataset` / `SciPyCSRTokenDataset`), and backed `.h5ad` CSR (`H5ADCSRDenseDataset`).

Auto-skipped cleanly when no CUDA GPU is available or `--no-gpu` is passed.
"""

from __future__ import annotations

import gc
import time
from pathlib import Path
from typing import Any

import numpy as np
import scipy.sparse as sp

from .adapters.base import AdapterCallResult, GPUOutput, UnsupportedOperationError
from .data import DatasetBundle, draw_perturbation_set_batches, draw_random_rows, effective_epoch_batch_size


def cuda_gpu_available() -> tuple[bool, str]:
    """Return `(available, reason)` checking PyTorch CUDA availability without hard dependencies."""
    try:
        import torch

        if not torch.cuda.is_available():
            return False, "PyTorch installed, but torch.cuda.is_available() is False"
        return True, f"CUDA available ({torch.cuda.get_device_name(0)})"
    except ImportError:
        return False, "PyTorch not installed"
    except Exception as exc:
        return False, f"CUDA probe failed: {exc}"


def _clear_gpu_pools() -> None:
    import torch

    gc.collect()
    try:
        torch.cuda.synchronize()
    except Exception:
        pass
    try:
        import cupy as cp

        cp.get_default_memory_pool().free_all_blocks()
    except Exception:
        pass
    try:
        torch.cuda.empty_cache()
    except Exception:
        pass


def _current_peak_gpu_mb() -> float:
    import torch

    torch_peak = int(torch.cuda.max_memory_allocated())
    cupy_used = 0
    try:
        import cupy as cp

        cupy_used = int(cp.get_default_memory_pool().total_bytes())
    except Exception:
        pass
    return (torch_peak + cupy_used) / (1024.0 * 1024.0)


def run_sscm_gpu_operation(
    op_name: str,
    bundle: DatasetBundle,
    *,
    mat_raw: Any,
    mat_norm: Any,
    seed: int = 0,
    deadline_s: float | None = None,
) -> AdapterCallResult:
    """Execute `gpu_loader.*` or `gpu_train.*` for `sscm-h5ad` / `sscm-zarr`."""
    import torch

    from sscm.cuda import DeviceSSCMMatrix
    from sscm.torch import SSCMDataLoader

    _clear_gpu_pools()
    torch.cuda.reset_peak_memory_stats()

    N, G = bundle.n_obs, bundle.n_vars
    nnz = max(bundle.nnz, 1)

    if op_name.startswith("gpu_loader."):
        is_stream_res = op_name == "gpu_loader.dense_hvg_4096_stream"
        is_raw = op_name == "gpu_loader.dense_all_4096"
        src_mat = mat_raw.astype(np.float32) if is_raw else mat_norm.astype(np.float32)
        cols = None if op_name in ("gpu_loader.dense_all_4096", "gpu_loader.sparse_csr_4096", "gpu_loader.tokens_4096") else bundle.hvg_indices

        if op_name == "gpu_loader.dense_hvg_256":
            bsz = effective_epoch_batch_size(N, 256)
            mode = "dense"
            residence = "vram"
        elif op_name in ("gpu_loader.dense_hvg_4096", "gpu_loader.dense_all_4096"):
            bsz = effective_epoch_batch_size(N, 4096)
            mode = "dense"
            residence = "vram"
        elif is_stream_res:
            bsz = effective_epoch_batch_size(N, 4096)
            mode = "dense"
            residence = "stream"
        elif op_name == "gpu_loader.sparse_csr_4096":
            bsz = effective_epoch_batch_size(N, 4096)
            mode = "csr"
            residence = "vram"
        elif op_name == "gpu_loader.tokens_4096":
            bsz = effective_epoch_batch_size(N, 4096)
            mode = "tokens"
            residence = "vram"
        elif op_name == "gpu_loader.perturbation_sets":
            mode = "dense"
            residence = "vram"
            bsz = effective_epoch_batch_size(N, 1088)
        else:
            raise UnsupportedOperationError(f"Unknown GPU loader op {op_name!r}")

        if op_name == "gpu_loader.perturbation_sets":
            dev_mat = DeviceSSCMMatrix(src_mat[:, cols] if cols is not None else src_mat)
            try:
                set_batches = draw_perturbation_set_batches(bundle, seed)[: min(32, max(5, N // 32))]
                # Warmup
                for sb in set_batches[:2]:
                    _ = dev_mat[sb].toarray()
                torch.cuda.synchronize()
                times_ms: list[float] = []
                sample_dense = None
                sample_rows = set_batches[0]
                t_wall0 = time.perf_counter()
                arr_d = None
                for i, sb in enumerate(set_batches):
                    t0 = time.perf_counter()
                    arr_d = dev_mat[sb].toarray()
                    torch.cuda.synchronize()
                    times_ms.append((time.perf_counter() - t0) * 1e3)
                    if i == 0:
                        sample_dense = np.asarray(arr_d.get() if hasattr(arr_d, "get") else arr_d, dtype=np.float32)
                wall_s = time.perf_counter() - t_wall0
                cells_done = sum(len(sb) for sb in set_batches)
                dev_bytes = int(dev_mat.nbytes)
                peak_mb = _current_peak_gpu_mb()
            finally:
                del arr_d, dev_mat
                _clear_gpu_pools()
            out = GPUOutput(
                kind="loader",
                throughput_cells_per_s=cells_done / max(wall_s, 1e-9),
                batch_ms_median=float(np.median(times_ms)),
                device_store_bytes=dev_bytes,
                device_bytes_per_nnz=dev_bytes / nnz,
                peak_gpu_mb=peak_mb,
                h2d_mb_per_batch=0.0,
                sample_rows=sample_rows,
                sample_dense=sample_dense,
            )
            return AdapterCallResult(output=out, impl_detail="DeviceSSCMMatrix(vram) perturbation sets", override_elapsed_s=wall_s)

        loader = SSCMDataLoader(
            src_mat,
            batch_size=bsz,
            shuffle=True,
            seed=seed,
            cols=cols,
            mode=mode,  # type: ignore[arg-type]
            max_tokens=1024 if mode == "tokens" else None,
            residence=residence,  # type: ignore[arg-type]
            as_torch=True,
        )
        batch = None
        try:
            # Warmup 1 epoch or 3 batches
            it_w = iter(loader)
            try:
                for bi, _ in enumerate(it_w):
                    if bi >= 2:
                        break
            finally:
                close_w = getattr(it_w, "close", None)
                if callable(close_w):
                    close_w()
                del it_w
            torch.cuda.synchronize()

            times_ms = []
            cells_done = 0
            t_wall0 = time.perf_counter()
            it_m = iter(loader)
            try:
                for batch in it_m:
                    t0 = time.perf_counter()
                    torch.cuda.synchronize()
                    times_ms.append((time.perf_counter() - t0) * 1e3)
                    if mode == "tokens":
                        cells_done += int(batch.lengths.shape[0])
                    else:
                        cells_done += int(batch.shape[0])
                    if deadline_s is not None and len(times_ms) >= 2 and (time.perf_counter() - t_wall0) > deadline_s:
                        break
            finally:
                close_m = getattr(it_m, "close", None)
                if callable(close_m):
                    close_m()
                del it_m
            torch.cuda.synchronize()
            wall_s = time.perf_counter() - t_wall0
            eff_epoch_s = wall_s * (N / max(cells_done, 1)) if cells_done < N else wall_s
            st = loader.last_epoch_stats
            dev_bytes = 0 if residence == "stream" else int(loader.dev_matrix.nbytes if loader.dev_matrix is not None else src_mat.store.nbytes)
            h2d_mb = (st.h2d_payload_bytes / max(1, st.batches)) / 1e6 if residence == "stream" else 0.0
            peak_mb = _current_peak_gpu_mb()
        finally:
            del batch, loader
            _clear_gpu_pools()

        # Deterministic sample batch check outside timed loop
        sample_rows = draw_random_rows(N, min(bsz, 64), seed + 77)
        s_dense = None
        s_csr = None
        s_tok = None
        if mode == "dense":
            sub_m = src_mat[sample_rows][:, cols] if cols is not None else src_mat[sample_rows]
            s_dense = sub_m.toarray().astype(np.float32)
        elif mode == "csr":
            s_csr = src_mat[sample_rows].tocsr()
        elif mode == "tokens":
            from sscm.torch import SSCMDataset

            ds_chk = SSCMDataset(src_mat, mode="tokens", max_tokens=1024, as_torch=False)
            tb = ds_chk.__getitems__(sample_rows)
            s_tok = (np.asarray(tb.col_ids), np.asarray(tb.values), np.asarray(tb.lengths))

        out = GPUOutput(
            kind="loader",
            throughput_cells_per_s=cells_done / max(wall_s, 1e-9),
            batch_ms_median=float(np.median(times_ms)) if times_ms else (wall_s * 1e3),
            device_store_bytes=dev_bytes,
            device_bytes_per_nnz=dev_bytes / nnz,
            peak_gpu_mb=peak_mb,
            h2d_mb_per_batch=h2d_mb,
            sample_rows=sample_rows,
            sample_dense=s_dense,
            sample_csr=s_csr,
            sample_tokens=s_tok,
        )
        return AdapterCallResult(
            output=out,
            impl_detail=f"SSCMDataLoader(mode={mode}, residence={residence})",
            override_elapsed_s=eff_epoch_s,
        )

    # ---- gpu_train.* (CountVAE & FlashAttention Gene-Token Transformer) ----
    from bench_e2e_gpu_training import run_transformer_benchmark, run_vae_benchmark

    if op_name == "gpu_train.count_vae_epoch":
        bsz = effective_epoch_batch_size(N, 4096)
        loader = SSCMDataLoader(
            mat_raw.astype(np.float32),
            batch_size=bsz,
            shuffle=True,
            drop_last=N >= bsz * 2,
            seed=seed,
            cols=bundle.hvg_indices,
            mode="dense",
            residence="auto",
            as_torch=True,
        )
        res_mode = loader.residence
        try:
            steps = max(4, min(40, max(1, N // bsz)))
            metrics = run_vae_benchmark("sscm", loader, N, len(bundle.hvg_indices), warmup_steps=2, timed_steps=steps, is_sscm=True, max_wall_s=deadline_s)
            dev_bytes = 0 if res_mode == "stream" else int(mat_raw.store.nbytes)
        finally:
            del loader
            _clear_gpu_pools()
        out = GPUOutput(
            kind="train",
            throughput_cells_per_s=float(metrics["cells_per_sec"]),
            batch_ms_median=float(metrics["step_ms_median"]),
            device_store_bytes=dev_bytes,
            device_bytes_per_nnz=dev_bytes / nnz,
            peak_gpu_mb=float(metrics["peak_vram_mb"]),
            h2d_mb_per_batch=float(metrics["h2d_mb_per_batch"]),
            gpu_sm_util_pct=float(metrics["gpu_sm_util_pct"]),
            final_loss=float(metrics["final_loss"]),
        )
        return AdapterCallResult(
            output=out,
            impl_detail=f"CountVAE + SSCMDataLoader(residence={res_mode})",
            override_elapsed_s=float(metrics["sec_per_epoch"]),
        )

    if op_name == "gpu_train.token_transformer":
        bsz = effective_epoch_batch_size(N, 128)
        loader = SSCMDataLoader(
            mat_norm.astype(np.float32),
            batch_size=bsz,
            shuffle=True,
            drop_last=N >= bsz * 2,
            seed=seed,
            mode="tokens",
            max_tokens=min(1024, G),
            residence="auto",
            max_vram_store_bytes=2 << 30,
            as_torch=True,
        )
        res_mode_t = loader.residence
        try:
            steps = max(3, min(8, max(1, N // bsz)))
            metrics = run_transformer_benchmark("sscm", loader, N, G, warmup_steps=2, timed_steps=steps, is_sscm=True, max_wall_s=deadline_s)
            dev_bytes = 0 if res_mode_t == "stream" else int(mat_norm.store.nbytes)
        finally:
            del loader
            _clear_gpu_pools()
        out = GPUOutput(
            kind="train",
            throughput_cells_per_s=float(metrics["cells_per_sec"]),
            batch_ms_median=float(metrics["step_ms_median"]),
            device_store_bytes=dev_bytes,
            device_bytes_per_nnz=dev_bytes / nnz,
            peak_gpu_mb=float(metrics["peak_vram_mb"]),
            h2d_mb_per_batch=float(metrics["h2d_mb_per_batch"]),
            gpu_sm_util_pct=float(metrics["gpu_sm_util_pct"]),
            final_loss=float(metrics["final_loss"]),
        )
        return AdapterCallResult(
            output=out,
            impl_detail=f"GeneTokenFoundationModel + SSCMDataLoader(residence={res_mode_t})",
            override_elapsed_s=float(metrics["step_ms_mean"]) * 1e-3 * (N / max(bsz, 1)),
        )

    raise UnsupportedOperationError(f"Unsupported GPU op {op_name!r}")


def run_scipy_gpu_operation(
    op_name: str,
    bundle: DatasetBundle,
    *,
    system_name: str,
    csr_raw: sp.csr_matrix | None,
    csr_norm: sp.csr_matrix | None,
    h5ad_raw_path: Path | None = None,
    h5ad_norm_path: Path | None = None,
    num_workers: int = 4,
    seed: int = 0,
    deadline_s: float | None = None,
) -> AdapterCallResult:
    """Execute PyTorch / CuPy GPU baselines for `csr-mem` and `csr-h5ad`."""
    import torch

    from bench_e2e_gpu_training import (
        H5ADCSRDenseDataset,
        SciPyCSRDenseDataset,
        SciPyCSRTokenDataset,
        make_torch_batch_loader,
        run_transformer_benchmark,
        run_vae_benchmark,
    )

    if op_name == "gpu_loader.dense_hvg_4096_stream":
        raise UnsupportedOperationError(f"{system_name} has no compressed record stream mode")

    _clear_gpu_pools()
    torch.cuda.reset_peak_memory_stats()
    device = torch.device("cuda:0")
    N, G = bundle.n_obs, bundle.n_vars
    nnz = max(bundle.nnz, 1)
    nw = 1 if system_name == "csr-h5ad" else min(max(0, int(num_workers)), 4)

    if op_name.startswith("gpu_loader."):
        is_raw = op_name == "gpu_loader.dense_all_4096"
        cols = np.arange(G, dtype=np.int64) if op_name in ("gpu_loader.dense_all_4096", "gpu_loader.sparse_csr_4096", "gpu_loader.tokens_4096") else bundle.hvg_indices
        nom_b = 256 if op_name == "gpu_loader.dense_hvg_256" else (1088 if op_name == "gpu_loader.perturbation_sets" else 4096)
        bsz = effective_epoch_batch_size(N, nom_b)

        if system_name == "csr-h5ad":
            if op_name not in ("gpu_loader.dense_hvg_256", "gpu_loader.dense_hvg_4096", "gpu_loader.dense_all_4096"):
                raise UnsupportedOperationError(f"{system_name} supports dense HVG/all DataLoader baselines only")
            h5_p = h5ad_raw_path if is_raw else h5ad_norm_path
            assert h5_p is not None
            ds: Any = H5ADCSRDenseDataset(str(h5_p), N, G, cols)
        else:
            src_c = csr_raw if is_raw else csr_norm
            assert src_c is not None
            if op_name == "gpu_loader.tokens_4096":
                ds = SciPyCSRTokenDataset(src_c.astype(np.float32), max_tokens=min(1024, G))
            elif op_name == "gpu_loader.sparse_csr_4096":
                # Device CSR gather via PyTorch CSR slicing + H2D
                sample_rows = draw_random_rows(N, min(bsz, 64), seed + 77)
                t_wall0 = time.perf_counter()
                times_ms = []
                cells_done = 0
                for r0 in range(0, N, bsz):
                    sub = src_c[r0 : min(r0 + bsz, N)]
                    t0 = time.perf_counter()
                    _ = torch.sparse_csr_tensor(
                        torch.from_numpy(sub.indptr.astype(np.int64)),
                        torch.from_numpy(sub.indices.astype(np.int32)),
                        torch.from_numpy(sub.data.astype(np.float32)),
                        size=sub.shape,
                    ).to(device)
                    torch.cuda.synchronize()
                    times_ms.append((time.perf_counter() - t0) * 1e3)
                    cells_done += int(sub.shape[0])
                    if deadline_s is not None and len(times_ms) >= 2 and (time.perf_counter() - t_wall0) > deadline_s:
                        break
                wall_s = time.perf_counter() - t_wall0
                eff_csr_s = wall_s * (N / max(cells_done, 1)) if cells_done < N else wall_s
                out = GPUOutput(
                    kind="loader",
                    throughput_cells_per_s=cells_done / max(wall_s, 1e-9),
                    batch_ms_median=float(np.median(times_ms)),
                    device_store_bytes=0,
                    device_bytes_per_nnz=0.0,
                    peak_gpu_mb=_current_peak_gpu_mb(),
                    sample_rows=sample_rows,
                    sample_csr=src_c[sample_rows],
                )
                return AdapterCallResult(output=out, impl_detail="PyTorch CSR slice + H2D", override_elapsed_s=eff_csr_s)
            else:
                ds = SciPyCSRDenseDataset(src_c, cols)

        if op_name == "gpu_loader.perturbation_sets":
            assert csr_norm is not None
            set_batches = draw_perturbation_set_batches(bundle, seed)[: min(32, max(5, N // 32))]
            times_ms = []
            t_wall0 = time.perf_counter()
            for sb in set_batches:
                t0 = time.perf_counter()
                t_gpu = ds.__getitems__(sb.tolist()).to(device, non_blocking=True)
                torch.cuda.synchronize()
                _ = t_gpu
                times_ms.append((time.perf_counter() - t0) * 1e3)
            wall_s = time.perf_counter() - t_wall0
            cells_done = sum(len(sb) for sb in set_batches)
            s_rows = set_batches[0]
            out = GPUOutput(
                kind="loader",
                throughput_cells_per_s=cells_done / max(wall_s, 1e-9),
                batch_ms_median=float(np.median(times_ms)),
                device_store_bytes=0,
                device_bytes_per_nnz=0.0,
                peak_gpu_mb=_current_peak_gpu_mb(),
                sample_rows=s_rows,
                sample_dense=csr_norm[s_rows][:, bundle.hvg_indices].toarray().astype(np.float32),
            )
            return AdapterCallResult(output=out, impl_detail=f"{system_name} perturbation sets + H2D", override_elapsed_s=wall_s)

        try:
            loader = make_torch_batch_loader(ds, batch_size=bsz, num_workers=nw, seed=seed)
            times_ms = []
            cells_done = 0
            h2d_bytes = 0
            t_wall0 = time.perf_counter()
            for batch in loader:
                t0 = time.perf_counter()
                if isinstance(batch, tuple):
                    g_b = batch[0].to(device, non_blocking=True)
                    v_b = batch[1].to(device, non_blocking=True)
                    l_b = batch[2].to(device, non_blocking=True)
                    h2d_bytes += g_b.numel() * 4 + v_b.numel() * 4 + l_b.numel() * 4
                    cells_done += int(l_b.shape[0])
                else:
                    x_b = batch.to(device, non_blocking=True)
                    h2d_bytes += x_b.numel() * x_b.element_size()
                    cells_done += int(x_b.shape[0])
                torch.cuda.synchronize()
                times_ms.append((time.perf_counter() - t0) * 1e3)
                if deadline_s is not None and len(times_ms) >= 2 and (time.perf_counter() - t_wall0) > deadline_s:
                    break
            wall_s = time.perf_counter() - t_wall0
            eff_ldr_s = wall_s * (N / max(cells_done, 1)) if cells_done < N else wall_s
            del loader

            s_rows = draw_random_rows(N, min(bsz, 64), seed + 77)
            s_dense = None
            s_tok = None
            if op_name == "gpu_loader.tokens_4096":
                tb = ds.__getitems__(s_rows.tolist())
                s_tok = (tb[0].numpy(), tb[1].numpy(), tb[2].numpy())
            else:
                s_dense = ds.__getitems__(s_rows.tolist()).numpy()
        finally:
            close_ds = getattr(ds, "close", None)
            if callable(close_ds):
                close_ds()

        out = GPUOutput(
            kind="loader",
            throughput_cells_per_s=cells_done / max(wall_s, 1e-9),
            batch_ms_median=float(np.median(times_ms)) if times_ms else wall_s * 1e3,
            device_store_bytes=0,
            device_bytes_per_nnz=0.0,
            peak_gpu_mb=_current_peak_gpu_mb(),
            h2d_mb_per_batch=(h2d_bytes / max(1, len(times_ms))) / 1e6,
            sample_rows=s_rows,
            sample_dense=s_dense,
            sample_tokens=s_tok,
        )
        return AdapterCallResult(
            output=out,
            impl_detail=f"torch.DataLoader({system_name}, num_workers={nw})",
            override_elapsed_s=eff_ldr_s,
        )

    if op_name == "gpu_train.count_vae_epoch":
        bsz = effective_epoch_batch_size(N, 4096)
        if system_name == "csr-h5ad":
            assert h5ad_raw_path is not None
            ds_v: Any = H5ADCSRDenseDataset(str(h5ad_raw_path), N, G, bundle.hvg_indices)
        else:
            assert csr_raw is not None
            ds_v = SciPyCSRDenseDataset(csr_raw.astype(np.float32), bundle.hvg_indices)
        try:
            loader = make_torch_batch_loader(ds_v, batch_size=bsz, num_workers=nw, seed=seed)
            steps = max(4, min(40, max(1, N // bsz)))
            metrics = run_vae_benchmark(
                system_name,
                loader,
                N,
                len(bundle.hvg_indices),
                warmup_steps=1 if system_name == "csr-h5ad" else 2,
                timed_steps=steps,
                max_wall_s=deadline_s,
            )
            del loader
        finally:
            close_v = getattr(ds_v, "close", None)
            if callable(close_v):
                close_v()
        out = GPUOutput(
            kind="train",
            throughput_cells_per_s=float(metrics["cells_per_sec"]),
            batch_ms_median=float(metrics["step_ms_median"]),
            device_store_bytes=0,
            device_bytes_per_nnz=0.0,
            peak_gpu_mb=float(metrics["peak_vram_mb"]),
            h2d_mb_per_batch=float(metrics["h2d_mb_per_batch"]),
            gpu_sm_util_pct=float(metrics["gpu_sm_util_pct"]),
            final_loss=float(metrics["final_loss"]),
        )
        return AdapterCallResult(
            output=out,
            impl_detail=f"CountVAE + DataLoader({system_name}, nw={nw})",
            override_elapsed_s=float(metrics["sec_per_epoch"]),
        )

    if op_name == "gpu_train.token_transformer":
        if system_name != "csr-mem" or csr_norm is None:
            raise UnsupportedOperationError(f"{system_name} does not implement gpu_train.token_transformer")
        bsz = effective_epoch_batch_size(N, 128)
        ds_t = SciPyCSRTokenDataset(csr_norm.astype(np.float32), max_tokens=min(1024, G))
        loader = make_torch_batch_loader(ds_t, batch_size=bsz, num_workers=nw, seed=seed)
        steps = max(3, min(8, max(1, N // bsz)))
        metrics = run_transformer_benchmark(system_name, loader, N, G, warmup_steps=2, timed_steps=steps, max_wall_s=deadline_s)
        del loader
        out = GPUOutput(
            kind="train",
            throughput_cells_per_s=float(metrics["cells_per_sec"]),
            batch_ms_median=float(metrics["step_ms_median"]),
            device_store_bytes=0,
            device_bytes_per_nnz=0.0,
            peak_gpu_mb=float(metrics["peak_vram_mb"]),
            h2d_mb_per_batch=float(metrics["h2d_mb_per_batch"]),
            gpu_sm_util_pct=float(metrics["gpu_sm_util_pct"]),
            final_loss=float(metrics["final_loss"]),
        )
        return AdapterCallResult(
            output=out,
            impl_detail=f"GeneTokenFoundationModel + DataLoader(csr-mem, nw={nw})",
            override_elapsed_s=float(metrics["step_ms_mean"]) * 1e-3 * (N / max(bsz, 1)),
        )

    raise UnsupportedOperationError(f"Unsupported GPU op {op_name!r} for {system_name}")
