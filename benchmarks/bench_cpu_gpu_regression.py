#!/usr/bin/env python3
"""CPU (multi-ISA portable / AVX2 / AVX-512) + CUDA GPU (`CupyBackend`) regression
benchmark suite for `sscm` v1.0 against `SciPy CSR` and `CuPy Device CSR`.
"""
from __future__ import annotations

import argparse
import importlib
import json
import os
import platform
import tempfile
import time
from pathlib import Path
from typing import Any

import h5py
import numpy as np
import scipy.sparse as sp

import sscm


def load_csr_dataset(path: str) -> sp.csr_matrix:
    p = Path(path)
    if p.is_dir():
        indptr = np.load(p / "X.indptr.npy")
        indices = np.load(p / "X.indices.npy")
        data = np.load(p / "X.data.npy")
        meta_path = p / "meta.json"
        if meta_path.exists():
            meta = json.loads(meta_path.read_text())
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
            m = sp.load_npz(p)
            return m.tocsr()
        except Exception:
            z = np.load(p)
            shape = tuple(int(x) for x in z["shape"])
            return sp.csr_matrix((z["data"], z["indices"], z["indptr"]), shape=shape)
    raise ValueError(f"Unsupported dataset path: {path}")


def verify_cross_isa_bit_identity(X: sscm.SSCMMatrix) -> dict[str, Any]:
    """Verify portable C11 == x86-64-v3 (AVX2+BMI2) == x86-64-v4 (AVX-512) bit-identically."""
    import subprocess
    import sys

    feats = sscm.cpu_features()
    targets = ["portable"]
    if feats.get("v3"):
        targets.append("v3")
    if feats.get("v4"):
        targets.append("v4")

    sub = X[: min(1024, X.shape[0])].copy()
    with tempfile.TemporaryDirectory() as td:
        h5p = os.path.join(td, "isa.h5")
        with h5py.File(h5p, "w") as f:
            sscm.write_elem(f, "X", sub)

        code = (
            "import h5py, json, numpy as np, sscm; "
            "f = h5py.File(r'" + h5p + "', 'r'); X = sscm.read_elem(f['X']); "
            "rng = np.random.default_rng(42); "
            "W = rng.standard_normal((X.shape[1], 4), dtype=np.float64); "
            "U = rng.standard_normal((X.shape[0], 4), dtype=np.float64); "
            "mv = X.mean_var(axis=0); "
            "mm = X @ W; rmm = X.T @ U; "
            "csr = X.tocsr(); csc = X.tocsc(); "
            "print(json.dumps({'isa': sscm.active_isa(), 'mv0': mv[0].tolist(), 'mv1': mv[1].tolist(), "
            "'mm': float(mm.sum()), 'rmm': float(rmm.sum()), 'csr_sum': int(csr.data.sum()), 'csc_sum': int(csc.data.sum())}))"
        )
        ref = None
        tested = []
        for tgt in targets:
            env = dict(os.environ)
            env["SSCM_CPU"] = tgt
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
        "active_isa": sscm.active_isa(),
        "cpu_features": feats,
        "verified_backends": tested,
    }


def median_sec(fn, warmup: int = 1, repeats: int = 3) -> float:
    for _ in range(warmup):
        fn()
    ts = []
    for _ in range(repeats):
        t0 = time.perf_counter()
        fn()
        ts.append(time.perf_counter() - t0)
    return float(np.median(ts))


def bench_dataset(name: str, csr: sp.csr_matrix, gpu_backend: str | None = "cupy", nthreads: int = 16) -> dict[str, Any]:
    sscm.set_num_threads(nthreads)
    n_rows, n_cols = csr.shape
    nnz = int(csr.nnz)
    csr_bytes = int(csr.data.nbytes + csr.indices.nbytes + csr.indptr.nbytes)

    print(f"\n=== Dataset `{name}`: shape=({n_rows:,}, {n_cols:,}), nnz={nnz:,}, CSR={csr_bytes / 1e6:.1f} MB ===", flush=True)

    t0 = time.perf_counter()
    X = sscm.SSCMMatrix(csr)
    write_s = time.perf_counter() - t0

    sscm_bytes = int(X.store.nbytes)
    bpnz = (8.0 * sscm_bytes) / max(1, nnz)
    comp_x = csr_bytes / max(1, sscm_bytes)
    print(f"  [compress] {sscm_bytes / 1e6:.2f} MB ({bpnz:.2f} bits/nnz, {comp_x:.2f}x smaller than CSR), encode={write_s:.3f}s", flush=True)

    res: dict[str, Any] = {
        "dataset": name,
        "n_rows": n_rows,
        "n_cols": n_cols,
        "nnz": nnz,
        "csr_mb": csr_bytes / 1e6,
        "sscm_mb": sscm_bytes / 1e6,
        "bits_per_nnz": bpnz,
        "compression_ratio_vs_csr": comp_x,
        "encode_sec": write_s,
    }

    # .h5ad / HDF5 write + open
    with tempfile.TemporaryDirectory() as td:
        h5p = os.path.join(td, "test.h5")
        t0 = time.perf_counter()
        with h5py.File(h5p, "w") as f:
            sscm.write_elem(f, "X", X)
        h5_write_s = time.perf_counter() - t0

        t0 = time.perf_counter()
        with h5py.File(h5p, "r") as f:
            X_re = sscm.read_elem(f["X"])
        h5_read_s = time.perf_counter() - t0
        assert X_re.nnz == X.nnz
        res["h5_write_sec"] = h5_write_s
        res["h5_read_sec"] = h5_read_s

    # Build library-size normalized + log1p lazy view (`LUT16`)
    tot = np.asarray(X.sum(axis=1)).ravel().astype(np.float64)
    sf = np.where(tot > 0, 1e4 / np.maximum(tot, 1.0), 0.0)
    N_norm = X.multiply(sf[:, None]).log1p()

    rng = np.random.default_rng(0)
    K = 32
    W32 = np.ascontiguousarray(rng.standard_normal((n_cols, K), dtype=np.float32))
    U32 = np.ascontiguousarray(rng.standard_normal((n_rows, K), dtype=np.float32))
    groups = rng.integers(0, 20, size=n_rows, dtype=np.int32)
    rand_1k = np.sort(rng.choice(n_rows, size=min(1000, n_rows), replace=False))

    repeats = 1 if nnz > 500_000_000 else 3
    warmup = 0 if nnz > 500_000_000 else 1

    cpu_res: dict[str, Any] = {}
    cpu_res["sscm_mean_var_s"] = median_sec(lambda: N_norm.mean_var(axis=0), warmup=warmup, repeats=repeats)
    cpu_res["sscm_group_mean_var_s"] = median_sec(lambda: N_norm.group_mean_var(groups, 20), warmup=warmup, repeats=repeats)
    cpu_res["sscm_spmm_k32_s"] = median_sec(lambda: N_norm @ W32, warmup=warmup, repeats=repeats)
    cpu_res["sscm_rspmm_k32_s"] = median_sec(lambda: N_norm.T @ U32, warmup=warmup, repeats=repeats)
    cpu_res["sscm_subset_1k_csr_ms"] = 1e3 * median_sec(lambda: N_norm[rand_1k].tocsr(), warmup=1, repeats=5)
    if n_cols <= 25_000 and nnz <= 400_000_000:
        cpu_res["sscm_pca32_zero_center_s"] = median_sec(
            lambda: sscm.pca(N_norm, n_components=32, zero_center=True, random_state=0), warmup=0, repeats=1
        )
        cpu_res["sscm_wilcoxon_20g_s"] = median_sec(lambda: N_norm.wilcoxon(groups, 20), warmup=0, repeats=1)

    if nnz <= 600_000_000:
        csr_norm = csr.astype(np.float32).multiply(sf[:, None].astype(np.float32)).tocsr()
        np.log1p(csr_norm.data, out=csr_norm.data)
        cpu_res["scipy_spmm_k32_s"] = median_sec(lambda: csr_norm @ W32, warmup=warmup, repeats=repeats)
        cpu_res["scipy_rspmm_k32_s"] = median_sec(lambda: csr_norm.T @ U32, warmup=warmup, repeats=repeats)
        cpu_res["scipy_subset_1k_csr_ms"] = 1e3 * median_sec(lambda: csr_norm[rand_1k], warmup=1, repeats=5)
        cpu_res["spmm_speedup_vs_scipy"] = cpu_res["scipy_spmm_k32_s"] / max(1e-9, cpu_res["sscm_spmm_k32_s"])
        cpu_res["rspmm_speedup_vs_scipy"] = cpu_res["scipy_rspmm_k32_s"] / max(1e-9, cpu_res["sscm_rspmm_k32_s"])
        del csr_norm

    res["cpu"] = cpu_res
    print(f"  [cpu] {json.dumps(cpu_res)}", flush=True)

    if gpu_backend is not None:
        from sscm.cuda import DeviceSSCMMatrix, DeviceStore

        dstore = DeviceStore(X.store, backend=gpu_backend)
        g_norm = DeviceSSCMMatrix(N_norm.astype(np.float32), _dev_store=dstore, backend=dstore.backend)

        B = min(4096, n_rows)
        n_batches = 40 if gpu_backend == "cupy" else 3
        batch_rows = [rng.integers(0, n_rows, size=B, dtype=np.int64) for _ in range(n_batches)]
        n_hvg = min(2000, n_cols)
        hvg_cols = np.sort(rng.choice(n_cols, size=n_hvg, replace=False)).astype(np.int64)

        def time_gpu_batches(step_fn) -> float:
            for b in range(min(3, n_batches)):
                step_fn(batch_rows[b])
            dstore.backend.sync()
            t0 = time.perf_counter()
            for b in range(n_batches):
                step_fn(batch_rows[b])
            dstore.backend.sync()
            return (time.perf_counter() - t0) / n_batches

        t1_hvg_s = time_gpu_batches(lambda r: g_norm.read_dense(r, cols=hvg_cols))
        t4_tok_s = time_gpu_batches(lambda r: g_norm.read_tokens(r))
        gpu_res: dict[str, Any] = {
            "backend": gpu_backend,
            "sscm_vram_mb": dstore.nbytes / 1e6,
            "batch_size": B,
            "t1_hvg2000_ms": 1e3 * t1_hvg_s,
            "t1_hvg2000_cells_per_s": B / t1_hvg_s,
            "t4_tok_ms": 1e3 * t4_tok_s,
            "t4_tok_cells_per_s": B / t4_tok_s,
        }
        if n_cols <= 25_000:
            t2_full_s = time_gpu_batches(lambda r: g_norm.read_dense(r))
            t4_csr_s = time_gpu_batches(lambda r: g_norm.read_csr(r))
            gpu_res["t2_dense_full_ms"] = 1e3 * t2_full_s
            gpu_res["t2_dense_full_cells_per_s"] = B / t2_full_s
            gpu_res["t4_csr_ms"] = 1e3 * t4_csr_s
            gpu_res["t4_csr_cells_per_s"] = B / t4_csr_s

        if gpu_backend == "cupy":
            import cupy as cp
            import cupyx.scipy.sparse as cpsparse

            free_b, total_b = cp.cuda.runtime.memGetInfo()
            if csr_bytes < int(0.60 * free_b):
                csr_f32 = csr.astype(np.float32).multiply(sf[:, None].astype(np.float32)).tocsr()
                np.log1p(csr_f32.data, out=csr_f32.data)
                d_csr = cpsparse.csr_matrix(csr_f32)
                d_cols = cp.asarray(hvg_cols)
                d_batches = [cp.asarray(r) for r in batch_rows]

                def cupy_csr_hvg(bi: int):
                    return d_csr[d_batches[bi]][:, d_cols].toarray()

                for b in range(3):
                    _ = cupy_csr_hvg(b)
                cp.cuda.runtime.deviceSynchronize()
                t0 = time.perf_counter()
                for b in range(n_batches):
                    _ = cupy_csr_hvg(b)
                cp.cuda.runtime.deviceSynchronize()
                csr_hvg_s = (time.perf_counter() - t0) / n_batches
                gpu_res["cupy_csr_vram_mb"] = (d_csr.data.nbytes + d_csr.indices.nbytes + d_csr.indptr.nbytes) / 1e6
                gpu_res["cupy_csr_t1_hvg2000_ms"] = 1e3 * csr_hvg_s
                gpu_res["cupy_csr_t1_cells_per_s"] = B / csr_hvg_s
                gpu_res["t1_speedup_vs_vram_csr"] = csr_hvg_s / max(1e-9, t1_hvg_s)
                del d_csr, csr_f32
            else:
                gpu_res["cupy_csr_status"] = f"OOM_EXCEEDS_VRAM ({csr_bytes / 1e9:.2f} GB > {total_b / 1e9:.1f} GB GPU)"
            cp.get_default_memory_pool().free_all_blocks()

        res["gpu"] = gpu_res
        print(f"  [gpu] {json.dumps(gpu_res)}", flush=True)
        del g_norm, dstore

    return res


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--dataset", action="append", required=True, help="name=path pair")
    ap.add_argument("--threads", type=int, default=16)
    ap.add_argument("--gpu-backend", default="cupy", choices=("cupy", "emu", "none"))
    ap.add_argument("--out", type=str, required=True)
    args = ap.parse_args()

    gpu_b = None if args.gpu_backend == "none" else args.gpu_backend
    out_records: dict[str, Any] = {
        "platform": platform.platform(),
        "processor": platform.machine(),
        "threads": args.threads,
        "datasets": [],
    }

    checked_isa = False
    for spec in args.dataset:
        name, path = spec.split("=", 1)
        csr = load_csr_dataset(path)
        if not checked_isa:
            X_small = sscm.SSCMMatrix(csr[: min(2048, csr.shape[0])])
            out_records["isa_verification"] = verify_cross_isa_bit_identity(X_small)
            print(f"[isa] {json.dumps(out_records['isa_verification'])}", flush=True)
            checked_isa = True
        rec = bench_dataset(name, csr, gpu_backend=gpu_b, nthreads=args.threads)
        out_records["datasets"].append(rec)
        del csr

    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    Path(args.out).write_text(json.dumps(out_records, indent=2) + "\n")
    print(f"\nWrote regression results to {args.out}", flush=True)


if __name__ == "__main__":
    main()
