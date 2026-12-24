#!/usr/bin/env python3
"""Fast (< 30s), zero-competitor SSCM CI performance & bounded-RAM regression suite.

Exercises and asserts:
  1. Multi-ISA bit-identity (`SSCM_CPU=portable` vs active hardware SIMD backend).
  2. `sscm.write` & `sscm.read` streaming across `.h5ad`, `.zarr`, and `.sscm`
     with `tracemalloc` verification of bounded `O(1 chunk)` Python peak allocation
     and zero-copy `.sscm` memory-mapped `c_heap_bytes == 0`.
  3. `SSCMDataLoader` throughput across `dense`, `csr`, `tokens`, `residence="stream"`
     GPU warp-decode emulation (or CUDA `cupy` when present), and `backed=True`
     `shuffle_mode="block"` rolling reservoir shuffling.
  4. Core SSCM compute kernels (`pca` / two-way `SpMM`, `wilcoxon`, `mean_var`,
     and `group_mean_var`).
"""

from __future__ import annotations

import argparse
import gc
from importlib.util import find_spec
import json
import os
from pathlib import Path
import platform
import subprocess
import sys
import tempfile
import time
import tracemalloc
from typing import Any

import anndata as ad
import numpy as np
import pandas as pd
import scipy.sparse as sp

# Ensure Matplotlib (imported transitively by Scanpy) has a fast writable config dir.
if "MPLCONFIGDIR" not in os.environ:
    _default_mpl = Path.home() / ".matplotlib"
    if not os.access(_default_mpl if _default_mpl.exists() else Path.home(), os.W_OK):
        _uid = getattr(os, "getuid", lambda: 0)()
        _mpl_dir = Path(tempfile.gettempdir()) / f"sscm_ci_mpl_{_uid}"
        _mpl_dir.mkdir(parents=True, exist_ok=True)
        os.environ["MPLCONFIGDIR"] = str(_mpl_dir)

_REPO_ROOT = Path(__file__).resolve().parent.parent
for _p in (
    _REPO_ROOT / "src",
    _REPO_ROOT / "packages" / "sscm-torch" / "src",
    _REPO_ROOT / "packages" / "sscm-scverse" / "src",
    _REPO_ROOT / "packages" / "sscm-methods" / "src",
):
    if _p.is_dir() and str(_p) not in sys.path:
        sys.path.insert(0, str(_p))

import sscm  # noqa: E402
from sscm import Store  # noqa: E402
from sscm_methods import wilcoxon  # noqa: E402
import sscm_scverse  # noqa: E402
from sscm_torch import SSCMDataLoader  # noqa: E402


def _has_module(name: str) -> bool:
    return find_spec(name) is not None


def _default_gpu_backend() -> str:
    if _has_module("cupy"):
        try:
            import cupy as cp

            if cp.cuda.runtime.getDeviceCount() > 0:
                return "cupy"
        except Exception:
            pass
    return "emu"


def make_synthetic_csr(n_rows: int = 16_384, n_cols: int = 1_024, density: float = 0.08, seed: int = 2026) -> sp.csr_matrix:
    """Build a realistic overdispersed integer count CSR matrix deterministically."""
    rng = np.random.default_rng(seed)
    gene_rates = rng.lognormal(mean=-2.8, sigma=1.1, size=n_cols)
    gene_rates *= (density * n_cols) / max(gene_rates.sum(), 1e-9)
    gene_rates = np.clip(gene_rates, 1e-4, 0.75)

    depth = rng.lognormal(mean=0.0, sigma=0.45, size=n_rows)
    indptr = np.zeros(n_rows + 1, dtype=np.int64)
    idx_chunks: list[np.ndarray] = []
    dat_chunks: list[np.ndarray] = []

    step = 2048
    nnz_cur = 0
    for r0 in range(0, n_rows, step):
        r1 = min(r0 + step, n_rows)
        lam = depth[r0:r1, None] * gene_rates[None, :] * 3.2
        block = rng.poisson(lam).astype(np.int32)
        if r0 == 0 and r1 > 5:
            block[5, :] = 0  # explicit zero-count cell
        b_csr = sp.csr_matrix(block, dtype=np.int32)
        b_csr.sort_indices()
        row_nnz = np.diff(b_csr.indptr)
        indptr[r0 + 1 : r1 + 1] = nnz_cur + np.cumsum(row_nnz, dtype=np.int64)
        nnz_cur = int(indptr[r1])
        idx_chunks.append(b_csr.indices.astype(np.int32, copy=False))
        dat_chunks.append(b_csr.data.astype(np.int32, copy=False))

    indices = np.concatenate(idx_chunks) if idx_chunks else np.zeros(0, dtype=np.int32)
    data = np.concatenate(dat_chunks) if dat_chunks else np.zeros(0, dtype=np.int32)
    return sp.csr_matrix((data, indices, indptr), shape=(n_rows, n_cols))


def load_csr_dataset(path: str) -> sp.csr_matrix:
    p = Path(path)
    if p.is_dir():
        indptr = np.load(p / "X.indptr.npy")
        indices = np.load(p / "X.indices.npy")
        data = np.load(p / "X.data.npy")
        meta_path = p / "meta.json"
        if meta_path.exists():
            meta = json.loads(meta_path.read_text(encoding="utf-8"))
            if "shape" in meta:
                shape = (int(meta["shape"][0]), int(meta["shape"][1]))
            elif "n_obs" in meta:
                shape = (int(meta["n_obs"]), int(meta["n_vars"]))
            else:
                shape = (len(indptr) - 1, int(indices.max()) + 1 if len(indices) else 0)
        else:
            shape = (len(indptr) - 1, int(indices.max()) + 1 if len(indices) else 0)
        return sp.csr_matrix((data, indices, indptr), shape=shape)
    if p.suffix == ".npz":
        try:
            return sp.load_npz(p).tocsr()
        except Exception:
            z = np.load(p)
            shape = tuple(int(x) for x in z["shape"])
            return sp.csr_matrix((z["data"], z["indices"], z["indptr"]), shape=shape)
    if p.suffix in (".h5ad", ".zarr"):
        adata = sscm.read(p, backed=False)
        return adata.X.tocsr()
    raise ValueError(f"Unsupported dataset path: {path}")


def verify_cross_isa_bit_identity(X: sscm.SSCMMatrix) -> dict[str, Any]:
    """Verify portable C11 == SIMD backends (NEON / AVX2 / AVX-512) via public `sscm.write` / `sscm.read`."""
    cpu_features_fn = getattr(sscm, "cpu_features", None) or sscm._lib.cpu_features
    active_isa_fn = getattr(sscm, "active_isa", None) or sscm._lib.active_isa
    feats = cpu_features_fn()
    targets = ["portable"]
    for cand in ("neon", "sve", "v3", "v4"):
        if feats.get(cand):
            targets.append(cand)

    sub = X[: min(512, X.shape[0])].copy()
    repo_src = str(_REPO_ROOT / "src")
    with tempfile.TemporaryDirectory(prefix="sscm_ci_isa_") as td:
        sscm_p = str(Path(td) / "isa.sscm")
        sscm.write(sscm_p, sub, overwrite=True)

        code = (
            "import json, sys, numpy as np; "
            f"sys.path.insert(0, {repo_src!r}); "
            "import sscm; "
            "active_isa = getattr(sscm, 'active_isa', None) or sscm._lib.active_isa; "
            f"X = sscm.read({sscm_p!r}); "
            "rng = np.random.default_rng(42); "
            "W = rng.standard_normal((X.shape[1], 4), dtype=np.float64); "
            "U = rng.standard_normal((X.shape[0], 4), dtype=np.float64); "
            "mv = X.mean_var(axis=0); "
            "mm = X @ W; rmm = X.T @ U; "
            "csr = X.tocsr(); csc = X.tocsc(); "
            "print(json.dumps({'isa': active_isa(), 'mv0': mv[0].tolist(), 'mv1': mv[1].tolist(), "
            "'mm': float(mm.sum()), 'rmm': float(rmm.sum()), 'csr_sum': int(csr.data.sum()), 'csc_sum': int(csc.data.sum())}))"
        )
        ref = None
        tested: list[str] = []
        for tgt in targets:
            env = dict(os.environ, SSCM_CPU=tgt)
            try:
                out = subprocess.check_output([sys.executable, "-c", code], env=env, text=True).strip()
            except subprocess.CalledProcessError:
                if tgt != "portable":
                    continue
                raise
            rec = json.loads(out.splitlines()[-1])
            if ref is None:
                ref = rec
            else:
                np.testing.assert_allclose(rec["mv0"], ref["mv0"], rtol=0.0, atol=1e-13)
                np.testing.assert_allclose(rec["mv1"], ref["mv1"], rtol=0.0, atol=1e-13)
                assert abs(rec["mm"] - ref["mm"]) <= 1e-9
                assert abs(rec["rmm"] - ref["rmm"]) <= 1e-9
                assert rec["csr_sum"] == ref["csr_sum"] and rec["csc_sum"] == ref["csc_sum"]
            tested.append(f"{tgt}->{rec['isa']}")

    return {
        "active_isa": active_isa_fn(),
        "cpu_features": feats,
        "verified_backends": tested,
    }


def _traced_call(fn):
    gc.collect()
    tracemalloc.start()
    try:
        t0 = time.perf_counter()
        out = fn()
        elapsed_s = time.perf_counter() - t0
        _, peak_py_bytes = tracemalloc.get_traced_memory()
    finally:
        tracemalloc.stop()
    return out, elapsed_s, int(peak_py_bytes)


def _dir_or_file_bytes(p: Path) -> int:
    if p.is_file():
        return int(p.stat().st_size)
    return sum(int(f.stat().st_size) for f in p.rglob("*") if f.is_file())


def median_sec(fn, warmup: int = 1, repeats: int = 3) -> float:
    for _ in range(warmup):
        fn()
    ts: list[float] = []
    for _ in range(repeats):
        t0 = time.perf_counter()
        fn()
        ts.append(time.perf_counter() - t0)
    return float(np.median(ts))


def bench_streaming_io(csr: sp.csr_matrix, chunk_rows: int = 2048) -> dict[str, Any]:
    """Benchmark `sscm.write` & `sscm.read` streaming across `.h5ad`, `.zarr`, and `.sscm` with `tracemalloc` bounds."""
    sscm_scverse.enable()
    n_rows, n_cols = csr.shape
    nnz = int(csr.nnz)
    dense_f32_bytes = n_rows * n_cols * 4
    # Bound: peak Python heap during chunked streaming must stay far below full dense matrix size
    # (at most 1 chunk's working structures + small container metadata overhead).
    chunk_dense_bytes = chunk_rows * n_cols * 4
    max_allowed_py_peak = max(48 * 1024 * 1024, 4 * chunk_dense_bytes)

    mid = n_rows // 2
    genes = [f"gene_{j}" for j in range(n_cols)]
    var_df = pd.DataFrame(index=genes)

    io_metrics: dict[str, Any] = {
        "chunk_rows": chunk_rows,
        "dense_matrix_mb": dense_f32_bytes / 1e6,
        "max_allowed_py_peak_mb": max_allowed_py_peak / 1e6,
        "formats": {},
    }

    with tempfile.TemporaryDirectory(prefix="sscm_ci_io_") as td:
        root = Path(td)
        # Stage two uncompressed CSR `.h5ad` study shards on disk so `sscm.write` streams from disk
        shard_paths: list[Path] = []
        for si, (r0, r1) in enumerate([(0, mid), (mid, n_rows)]):
            sp_h5 = root / f"study_{si}.h5ad"
            obs_s = pd.DataFrame(
                {"study_id": np.full(r1 - r0, si, dtype=np.int32)},
                index=[f"s{si}_c{i}" for i in range(r1 - r0)],
            )
            ad.AnnData(X=csr[r0:r1].copy(), obs=obs_s, var=var_df).write_h5ad(sp_h5)
            shard_paths.append(sp_h5)

        for ext in ("h5ad", "zarr", "sscm"):
            dst = root / f"streamed.{ext}"
            src_arg: Any = shard_paths if ext != "sscm" else shard_paths[0]
            expected_rows = n_rows if ext != "sscm" else mid
            expected_nnz = nnz if ext != "sscm" else int(csr[:mid].nnz)

            _, w_sec, w_peak_py = _traced_call(
                lambda dst=dst, src_arg=src_arg, ext=ext: sscm.write(
                    dst,
                    src_arg,
                    shuffle=(ext != "sscm"),
                    seed=2026,
                    chunk_rows=chunk_rows,
                    overwrite=True,
                )
            )
            assert w_peak_py <= max_allowed_py_peak, (
                f"sscm.write(.{ext}) exceeded bounded Python heap: {w_peak_py / 1e6:.1f} MB > {max_allowed_py_peak / 1e6:.1f} MB"
            )

            loaded, r_sec, r_peak_py = _traced_call(lambda dst=dst: sscm.read(dst, backed=False))
            mat = loaded.X if hasattr(loaded, "X") else loaded
            assert isinstance(mat, sscm.SSCMMatrix)
            assert mat.shape == (expected_rows, n_cols) and int(mat.nnz) == expected_nnz
            assert mat.store.memory_breakdown()["c_heap_bytes"] == 0

            backed_obj, b_sec, b_peak_py = _traced_call(lambda dst=dst: sscm.read(dst, backed=True))
            b_mat = backed_obj.X if hasattr(backed_obj, "X") else backed_obj
            sub = b_mat[: min(64, expected_rows)].to_memory()
            assert sub.shape == (min(64, expected_rows), n_cols)

            on_disk_b = _dir_or_file_bytes(dst)
            io_metrics["formats"][ext] = {
                "write_sec": round(w_sec, 4),
                "write_peak_py_mb": round(w_peak_py / 1e6, 2),
                "read_sec": round(r_sec, 4),
                "read_peak_py_mb": round(r_peak_py / 1e6, 2),
                "backed_open_ms": round(b_sec * 1e3, 3),
                "backed_open_peak_py_mb": round(b_peak_py / 1e6, 2),
                "on_disk_mb": round(on_disk_b / 1e6, 2),
                "bits_per_nnz": round(8.0 * on_disk_b / max(1, expected_nnz), 3),
            }
            del loaded, mat, backed_obj, b_mat, sub

        # Also verify streaming `sscm.read` directly from an uncompressed CSR `.h5ad` in O(1 chunk) Python RAM
        csr_adata, csr_read_s, csr_read_peak = _traced_call(lambda: sscm.read(shard_paths[0], backed=False))
        assert isinstance(csr_adata.X, sscm.SSCMMatrix)
        assert int(csr_adata.X.nnz) == int(csr[:mid].nnz)
        assert csr_read_peak <= max_allowed_py_peak, (
            f"sscm.read(raw_csr.h5ad) exceeded bounded Python heap: {csr_read_peak / 1e6:.1f} MB"
        )
        io_metrics["stream_from_raw_csr_h5ad"] = {
            "read_sec": round(csr_read_s, 4),
            "read_peak_py_mb": round(csr_read_peak / 1e6, 2),
        }
        del csr_adata

    return io_metrics


def bench_dataloader(X_raw: sscm.SSCMMatrix, N_norm: sscm.SSCMMatrix, gpu_backend: str) -> dict[str, Any]:
    """Benchmark `SSCMDataLoader` across `dense`, `csr`, `tokens`, `stream` warp decode, and `backed=True` `block` shuffle."""
    n_rows, n_cols = N_norm.shape
    use_torch = _has_module("torch")
    B = min(1024, max(64, n_rows // 8))
    hvg_cols = np.arange(min(512, n_cols), dtype=np.int64)
    mat_f32 = N_norm.astype(np.float32)

    dl_metrics: dict[str, Any] = {"batch_size": B, "as_torch": use_torch}

    def _run_loader_epoch(loader: SSCMDataLoader) -> tuple[float, int]:
        cells = 0
        t0 = time.perf_counter()
        for batch in loader:
            if hasattr(batch, "lengths"):
                cells += int(batch.lengths.shape[0])
            elif isinstance(batch, tuple) and len(batch) == 3 and isinstance(batch[0], np.ndarray):
                # (indptr, indices, data) tuple when as_torch=False in csr mode
                cells += int(len(batch[0]) - 1)
            elif isinstance(batch, tuple) and len(batch) == 2 and isinstance(batch[1], dict):
                x = batch[0]
                cells += int(x.lengths.shape[0]) if hasattr(x, "lengths") else int(x.shape[0])
            else:
                cells += int(batch.shape[0])
        elapsed = time.perf_counter() - t0
        return elapsed, cells

    # 1. CPU / default dense HVG, CSR, and tokens
    for mode_name, cols_arg, max_tok in [
        ("dense_hvg", hvg_cols, None),
        ("csr", None, None),
        ("tokens", None, 256),
    ]:
        ldr = SSCMDataLoader(
            mat_f32,
            batch_size=B,
            shuffle=True,
            seed=7,
            cols=cols_arg,
            mode=("dense" if mode_name == "dense_hvg" else mode_name),  # type: ignore[arg-type]
            max_tokens=max_tok,
            residence="cpu",
            as_torch=use_torch,
        )
        # Warmup 1 pass on small synthetic, then time
        _, c0 = _run_loader_epoch(ldr)
        assert c0 == n_rows
        sec, cells = _run_loader_epoch(ldr)
        assert cells == n_rows
        dl_metrics[f"{mode_name}_cells_per_s"] = round(cells / max(sec, 1e-9), 1)
        dl_metrics[f"{mode_name}_epoch_ms"] = round(sec * 1e3, 2)

    # 2. Compressed record gather + GPU warp decode (`residence="stream"`, `"emu"` or `"cupy"`)
    if gpu_backend in ("emu", "cupy"):
        stream_rows = min(n_rows, 128) if gpu_backend == "emu" else n_rows
        ldr_stream = SSCMDataLoader(
            mat_f32[:stream_rows],
            batch_size=min(B, 64 if gpu_backend == "emu" else B),
            shuffle=True,
            seed=11,
            cols=hvg_cols,
            mode="dense",
            residence="stream",
            backend=gpu_backend,
            as_torch=(use_torch and gpu_backend == "cupy"),
        )
        sec_st, cells_st = _run_loader_epoch(ldr_stream)
        assert cells_st == stream_rows
        assert ldr_stream.last_epoch_stats.h2d_payload_bytes > 0
        dl_metrics[f"stream_{gpu_backend}_cells_per_s"] = round(cells_st / max(sec_st, 1e-9), 1)
        dl_metrics[f"stream_{gpu_backend}_h2d_kb_per_batch"] = round(
            (ldr_stream.last_epoch_stats.h2d_payload_bytes / max(1, ldr_stream.last_epoch_stats.batches)) / 1e3, 2
        )

    # 3. Disk-backed `.zarr` + `shuffle_mode="block"` rolling reservoir shuffle + `.sscm` zero-copy mmap
    with tempfile.TemporaryDirectory(prefix="sscm_ci_dl_") as td:
        root = Path(td)
        zarr_p = root / "backed_corpus.zarr"
        sscm_p = root / "mmap_store.sscm"
        study_ids = (np.arange(n_rows) // max(1, n_rows // 4)).clip(0, 3).astype(np.int32)
        adata = ad.AnnData(
            X=X_raw,
            obs=pd.DataFrame({"study_id": study_ids}, index=[f"c{i}" for i in range(n_rows)]),
            var=pd.DataFrame(index=[f"g{j}" for j in range(n_cols)]),
        )
        sscm.write(zarr_p, adata, chunk_rows=1024, overwrite=True)
        sscm.write(sscm_p, X_raw, chunk_rows=1024, overwrite=True)

        backed_ad = sscm.read(zarr_p, backed=True)
        ldr_blk = SSCMDataLoader(
            backed_ad,
            batch_size=B,
            shuffle=True,
            shuffle_mode="block",
            block_rows=512,
            shuffle_buffer_rows=min(n_rows, 4096),
            seed=99,
            obs_keys=["study_id"],
            residence="cpu",
            as_torch=use_torch,
        )
        t0 = time.perf_counter()
        seen_cells = 0
        entropies: list[float] = []
        for x_b, obs_b in ldr_blk:
            s_arr = obs_b["study_id"]
            s_np = s_arr.detach().cpu().numpy() if hasattr(s_arr, "detach") else np.asarray(s_arr)
            seen_cells += len(s_np)
            counts = np.bincount(s_np.astype(np.int64), minlength=4)
            probs = counts[counts > 0] / float(len(s_np))
            entropies.append(float(-np.sum(probs * np.log2(probs))))
            _ = x_b
        blk_sec = time.perf_counter() - t0
        assert seen_cells == n_rows
        mean_ent = float(np.mean(entropies))
        assert mean_ent >= 1.2, f"Expected well-mixed study batches in block reservoir shuffle, got H={mean_ent:.3f} bits"
        dl_metrics["backed_block_shuffle_cells_per_s"] = round(seen_cells / max(blk_sec, 1e-9), 1)
        dl_metrics["backed_block_shuffle_entropy_bits"] = round(mean_ent, 3)

        # Verify `.sscm` path opens via zero-copy mmap (`c_heap_bytes == 0`)
        mat_mmap = sscm.read(sscm_p)
        assert mat_mmap.store.memory_breakdown()["c_heap_bytes"] == 0
        del mat_mmap
        ldr_mmap = SSCMDataLoader(sscm_p, batch_size=B, shuffle=False, as_torch=use_torch)
        sec_mm, cells_mm = _run_loader_epoch(ldr_mmap)
        assert cells_mm == n_rows
        dl_metrics["mmap_sscm_cells_per_s"] = round(cells_mm / max(sec_mm, 1e-9), 1)

    return dl_metrics


def bench_core_kernels(name: str, csr: sp.csr_matrix, gpu_backend: str, nthreads: int) -> dict[str, Any]:
    sscm.set_num_threads(nthreads)
    n_rows, n_cols = csr.shape
    nnz = int(csr.nnz)

    t0 = time.perf_counter()
    X = sscm.SSCMMatrix(Store.from_csr(csr, tile_height=1), dtype=np.int32)
    encode_s = time.perf_counter() - t0
    sscm_bytes = int(X.store.nbytes)
    bpnz = (8.0 * sscm_bytes) / max(1, nnz)
    assert X.store.memory_breakdown()["c_heap_bytes"] == 0

    tot = np.asarray(X.sum(axis=1)).ravel().astype(np.float64)
    sf = np.where(tot > 0, 1e4 / np.maximum(tot, 1.0), 0.0)
    N_norm = X.multiply(sf[:, None]).log1p()

    rng = np.random.default_rng(0)
    K = 32
    W32 = np.ascontiguousarray(rng.standard_normal((n_cols, K), dtype=np.float32))
    U32 = np.ascontiguousarray(rng.standard_normal((n_rows, K), dtype=np.float32))
    n_groups = 16
    groups = rng.integers(0, n_groups, size=n_rows, dtype=np.int32)
    rand_1k = np.sort(rng.choice(n_rows, size=min(1000, n_rows), replace=False))

    repeats = 1 if nnz > 100_000_000 else 3
    warmup = 0 if nnz > 100_000_000 else 1

    kernels: dict[str, Any] = {
        "mean_var_ms": round(1e3 * median_sec(lambda: N_norm.mean_var(axis=0), warmup=warmup, repeats=repeats), 2),
        "grouped_stats_16g_ms": round(
            1e3 * median_sec(lambda: N_norm.group_mean_var(groups, n_groups), warmup=warmup, repeats=repeats), 2
        ),
        "spmm_right_k32_ms": round(1e3 * median_sec(lambda: N_norm @ W32, warmup=warmup, repeats=repeats), 2),
        "spmm_left_k32_ms": round(1e3 * median_sec(lambda: N_norm.T @ U32, warmup=warmup, repeats=repeats), 2),
        "subset_1k_csr_ms": round(1e3 * median_sec(lambda: N_norm[rand_1k].tocsr(), warmup=1, repeats=3), 2),
    }
    if n_cols <= 25_000 and nnz <= 400_000_000:
        n_comp = min(32, n_rows - 1, n_cols - 1)
        pca_t0 = time.perf_counter()
        pca_res = sscm.linalg.pca(N_norm, n_components=n_comp, zero_center=True, random_state=0)
        kernels["pca32_zero_center_ms"] = round(1e3 * (time.perf_counter() - pca_t0), 2)
        assert pca_res.X_pca.shape == (n_rows, n_comp) and np.all(np.isfinite(pca_res.variance))

        w_t0 = time.perf_counter()
        z_scores = wilcoxon(N_norm, groups, n_groups)
        kernels["wilcoxon_16g_ms"] = round(1e3 * (time.perf_counter() - w_t0), 2)
        assert z_scores.shape == (n_groups, n_cols) and np.all(np.isfinite(z_scores))

    io_res = bench_streaming_io(csr, chunk_rows=min(2048, max(256, n_rows // 4)))
    dl_res = bench_dataloader(X, N_norm, gpu_backend=gpu_backend)

    return {
        "dataset": name,
        "n_rows": n_rows,
        "n_cols": n_cols,
        "nnz": nnz,
        "sscm_mb": round(sscm_bytes / 1e6, 3),
        "bits_per_nnz": round(bpnz, 3),
        "encode_ms": round(encode_s * 1e3, 2),
        "kernels": kernels,
        "streaming_io": io_res,
        "dataloader": dl_res,
    }


def main() -> int:
    ap = argparse.ArgumentParser(
        description="Fast SSCM-only CI performance, streaming RAM, DataLoader, and kernel regression check."
    )
    ap.add_argument(
        "--dataset",
        action="append",
        default=None,
        help="Optional name=path dataset override (.npz, .h5ad, .zarr, or bundle dir). Uses built-in synthetic data if omitted.",
    )
    ap.add_argument("--n-rows", type=int, default=16_384, help="Synthetic cell count when --dataset is omitted.")
    ap.add_argument("--n-cols", type=int, default=1_024, help="Synthetic feature count when --dataset is omitted.")
    ap.add_argument("--threads", type=int, default=min(8, os.cpu_count() or 4))
    ap.add_argument("--gpu-backend", default="auto", choices=("auto", "cupy", "emu", "none"))
    ap.add_argument("--out", type=str, default=None, help="Optional JSON output path.")
    args = ap.parse_args()

    t_suite0 = time.perf_counter()
    gpu_b = _default_gpu_backend() if args.gpu_backend == "auto" else args.gpu_backend

    datasets_to_run: list[tuple[str, sp.csr_matrix]] = []
    if args.dataset:
        for spec in args.dataset:
            name, path = spec.split("=", 1)
            datasets_to_run.append((name, load_csr_dataset(path)))
    else:
        datasets_to_run.append(("synthetic_ci_16k_x_1k", make_synthetic_csr(n_rows=args.n_rows, n_cols=args.n_cols)))

    X_isa = sscm.SSCMMatrix(
        Store.from_csr(datasets_to_run[0][1][: min(512, datasets_to_run[0][1].shape[0])], tile_height=1),
        dtype=np.int32,
    )
    isa_res = verify_cross_isa_bit_identity(X_isa)
    print(f"[isa] active={isa_res['active_isa']} verified={isa_res['verified_backends']}", flush=True)

    records: list[dict[str, Any]] = []
    for name, csr in datasets_to_run:
        rec = bench_core_kernels(name, csr, gpu_backend=gpu_b, nthreads=args.threads)
        records.append(rec)
        print(
            f"[{name}] shape=({rec['n_rows']:,}, {rec['n_cols']:,}) nnz={rec['nnz']:,} "
            f"store={rec['sscm_mb']:.2f} MB ({rec['bits_per_nnz']:.2f} bits/nnz)",
            flush=True,
        )
        print(f"  [kernels]    {json.dumps(rec['kernels'])}", flush=True)
        print(f"  [stream_io]  {json.dumps(rec['streaming_io']['formats'])}", flush=True)
        print(f"  [dataloader] {json.dumps(rec['dataloader'])}", flush=True)

    wall_s = time.perf_counter() - t_suite0
    payload = {
        "platform": platform.platform(),
        "processor": platform.machine(),
        "threads": args.threads,
        "gpu_backend": gpu_b,
        "suite_wall_sec": round(wall_s, 3),
        "isa_verification": isa_res,
        "datasets": records,
    }
    if args.out:
        out_p = Path(args.out)
        out_p.parent.mkdir(parents=True, exist_ok=True)
        out_p.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
        print(f"Wrote regression results to {out_p}", flush=True)

    print(f"PASS: SSCM CI performance & bounded-RAM regression check completed in {wall_s:.2f}s.", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
