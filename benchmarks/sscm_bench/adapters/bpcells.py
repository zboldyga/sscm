"""Cross-ecosystem R `BPCells` bridge adapter (`bpcells-cell`, `bpcells-feature`, `bpcells-cell-h5`, `bpcells-feature-h5`).

Communicates over a persistent JSON-line stdin/stdout pipe with `sscm_bench/r/bpcells_worker.R`:
  - Moves binary arrays through scratch files outside R's timer (`prepare` / `fetch`).
  - Measures wall (`Sys.time()`) and CPU (`proc.time()`) time strictly inside R (`run`).
  - Exposes the R child PID via `worker_pids()` so `PeakRSSMonitor` and `ColdCacheController` monitor
    memory and disk I/O across both Python and R simultaneously.
  - Supports both Seurat v5 storage backends: native directory (`write_matrix_dir`) and HDF5 (`write_matrix_hdf5`).
"""

from __future__ import annotations

import json
import os
import shutil
import subprocess
import tempfile
import uuid
from collections.abc import Sequence
from pathlib import Path
from typing import Any, Literal

import numpy as np
import scipy.linalg
import scipy.sparse as sp

from ..data import DatasetBundle, ShardSpec
from ..entropy import path_total_bytes
from ..measure import total_rss_mb
from .base import (
    AdapterCallResult,
    BatchStreamOutput,
    CurationOutput,
    FeatureBlocksOutput,
    FeatureReadOutput,
    FootprintOpenOutput,
    GroupedStatsOutput,
    IngestOutput,
    MaterializeNormOutput,
    MeanVarOutput,
    PCAOutput,
    RawQCOutput,
    SpMMOutput,
    SubsetOutput,
    SweepOutput,
    SystemAdapter,
    UnsupportedOperationError,
    WilcoxonOutput,
)

_PROBE_CACHE: tuple[bool, str] | None = None


def probe_bpcells_runtime() -> tuple[bool, str]:
    """Check whether `Rscript` and the `BPCells` + `jsonlite` R packages are installed on this host."""
    global _PROBE_CACHE
    if _PROBE_CACHE is not None:
        return _PROBE_CACHE
    rscript = shutil.which("Rscript")
    if not rscript:
        _PROBE_CACHE = (False, "unavailable (R / BPCells not installed: Rscript not found on PATH)")
        return _PROBE_CACHE
    try:
        proc = subprocess.run(
            [
                rscript,
                "--vanilla",
                "-e",
                "cat(as.character(packageVersion('BPCells')), as.character(packageVersion('jsonlite')))",
            ],
            capture_output=True,
            text=True,
            timeout=15,
            check=False,
        )
        if proc.returncode != 0:
            _PROBE_CACHE = (False, "unavailable (R / BPCells not installed)")
        else:
            ver = proc.stdout.strip().split()[0] if proc.stdout.strip() else "unknown"
            _PROBE_CACHE = (True, f"available (BPCells {ver})")
    except Exception as exc:
        _PROBE_CACHE = (False, f"unavailable (R / BPCells probe failed: {exc})")
    return _PROBE_CACHE


class BPCellsWorkerBridge:
    """JSON-line stdin/stdout IPC client with binary scratch file marshaling."""

    def __init__(self, *, worker_cmd: Sequence[str] | None = None, threads: int = 1) -> None:
        self._shm_obj = tempfile.TemporaryDirectory(prefix="sscm_bench_bpcells_shm_")
        self.shm_dir = Path(self._shm_obj.name)
        if worker_cmd is None:
            rscript = shutil.which("Rscript")
            if not rscript:
                self._shm_obj.cleanup()
                raise RuntimeError("Rscript not found on PATH; cannot start BPCells worker.")
            script = Path(__file__).resolve().parent.parent / "r" / "bpcells_worker.R"
            cmd = [rscript, "--vanilla", str(script), str(self.shm_dir)]
        else:
            cmd = [*worker_cmd, str(self.shm_dir)]

        env = os.environ.copy()
        env["SSCM_BENCH_THREADS"] = str(max(1, int(threads)))
        env["OPENBLAS_NUM_THREADS"] = str(max(1, int(threads)))
        self.proc = subprocess.Popen(
            cmd,
            stdin=subprocess.PIPE,
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            text=True,
            bufsize=1,
            env=env,
        )
        ping = self.request({"cmd": "ping"})
        self.pid: int = int(ping.get("pid", self.proc.pid))
        self.bpcells_version: str = str(ping.get("bpcells", "unknown"))

    def request(self, payload: dict[str, Any]) -> dict[str, Any]:
        if self.proc.poll() is not None or self.proc.stdin is None or self.proc.stdout is None:
            stderr_tail = ""
            if self.proc.stderr is not None:
                try:
                    stderr_tail = self.proc.stderr.read()[-500:]
                except Exception:
                    pass
            raise RuntimeError(f"BPCells worker terminated unexpectedly. {stderr_tail}")
        self.proc.stdin.write(json.dumps(payload) + "\n")
        self.proc.stdin.flush()
        line = self.proc.stdout.readline()
        if not line:
            raise RuntimeError("EOF reading response from BPCells worker")
        resp = json.loads(line)
        if resp.get("ok") is False or "error" in resp and resp["error"]:
            raise RuntimeError(f"BPCells R error: {resp.get('error')}")
        return resp

    def write_bin(self, name: str, arr: np.ndarray) -> dict[str, Any]:
        a = np.asarray(arr)
        if a.dtype.kind in ("i", "u"):
            dt_tag = "i32"
            out_a = np.asfortranarray(a, dtype=np.int32)
        elif a.dtype == np.float32:
            dt_tag = "f32"
            out_a = np.asfortranarray(a, dtype=np.float32)
        else:
            dt_tag = "f64"
            out_a = np.asfortranarray(a, dtype=np.float64)
        fn = self.shm_dir / f"{name}_{uuid.uuid4().hex[:8]}.bin"
        fn.write_bytes(out_a.tobytes(order="F"))
        return {"file": str(fn), "dtype": dt_tag, "shape": list(out_a.shape), "order": "F"}

    @staticmethod
    def read_bin(spec: dict[str, Any]) -> np.ndarray:
        dt = {"i32": np.int32, "f32": np.float32, "f64": np.float64}[str(spec["dtype"])]
        raw = Path(spec["file"]).read_bytes()
        arr = np.frombuffer(raw, dtype=dt).copy()
        sh = tuple(int(x) for x in spec["shape"])
        if len(sh) == 2:
            order = "F" if spec.get("order", "F") == "F" else "C"
            arr = arr.reshape(sh, order=order)
        return arr

    def run_timed(self, op: str, args: dict[str, Any]) -> tuple[dict[str, Any], float, float, str, bool]:
        tok = f"tok_{uuid.uuid4().hex[:10]}"
        encoded: dict[str, Any] = {}
        created_files: list[Path] = []
        try:
            for k, v in args.items():
                if isinstance(v, np.ndarray):
                    spec = self.write_bin(k, v)
                    encoded[k] = spec
                    created_files.append(Path(spec["file"]))
                else:
                    encoded[k] = v
            self.request({"cmd": "prepare", "token": tok, "op": op, "args": encoded})
            run_ans = self.request({"cmd": "run", "token": tok})
            fetch_ans = self.request({"cmd": "fetch", "token": tok})
            outputs_raw = fetch_ans.get("outputs", {})
            decoded: dict[str, Any] = {}
            if isinstance(outputs_raw, dict):
                for k, v in outputs_raw.items():
                    if isinstance(v, dict) and "file" in v:
                        decoded[k] = self.read_bin(v)
                        try:
                            Path(v["file"]).unlink()
                        except OSError:
                            pass
                    else:
                        decoded[k] = v
            return (
                decoded,
                float(run_ans["elapsed"]),
                float(run_ans.get("cpu", 0.0)),
                str(run_ans.get("path", f"bpcells:{op}")),
                bool(run_ans.get("partial", False)),
            )
        finally:
            for f in created_files:
                try:
                    f.unlink()
                except OSError:
                    pass
            try:
                self.request({"cmd": "release", "token": tok})
            except Exception:
                pass

    def kill(self) -> None:
        if self.proc.poll() is None:
            self.proc.kill()
            self.proc.wait(timeout=2.0)

    def close(self) -> None:
        if self.proc.poll() is None:
            try:
                if self.proc.stdin is not None:
                    self.proc.stdin.write(json.dumps({"cmd": "quit"}) + "\n")
                    self.proc.stdin.flush()
                self.proc.wait(timeout=3.0)
            except Exception:
                self.kill()
        self._shm_obj.cleanup()


class BPCellsAdapter(SystemAdapter):
    """Unified adapter for `bpcells-cell`, `bpcells-feature`, `bpcells-cell-h5`, and `bpcells-feature-h5`."""

    family = "bpcells"
    in_memory_only = False
    holds_materialized_norm32 = False

    def __init__(
        self,
        variant: Literal["bpcells-cell", "bpcells-feature", "bpcells-cell-h5", "bpcells-feature-h5"] = "bpcells-cell",
        *,
        worker_cmd: Sequence[str] | None = None,
    ) -> None:
        super().__init__()
        self.name = variant
        self.orient: Literal["cell", "feature"] = "feature" if "feature" in variant else "cell"
        self.backend_kind: Literal["dir", "h5"] = "h5" if variant.endswith("-h5") else "dir"
        self._worker_cmd = worker_cmd
        self._bridge: BPCellsWorkerBridge | None = None
        self._target_path: Path | None = None

    @classmethod
    def is_available(cls) -> tuple[bool, str]:
        return probe_bpcells_runtime()

    def _ensure_bridge(self, bundle: DatasetBundle, *, reopen_store: bool = True) -> BPCellsWorkerBridge:
        if self._bridge is not None and self._bridge.proc.poll() is not None:
            try:
                self._bridge.close()
            except Exception:
                pass
            self._bridge = None
        if self._bridge is None:
            self._bridge = BPCellsWorkerBridge(worker_cmd=self._worker_cmd, threads=self.threads)
            sf = np.where(bundle.size_factors > 0.0, bundle.size_factors, 1e4)
            sf_spec = self._bridge.write_bin("sf", sf)
            mt_spec = self._bridge.write_bin("mt", bundle.mt_indices.astype(np.int32)) if len(bundle.mt_indices) > 0 else None
            try:
                self._bridge.request({"cmd": "ctx", "sf": sf_spec, "mt": mt_spec})
            finally:
                Path(sf_spec["file"]).unlink(missing_ok=True)
                if mt_spec is not None:
                    Path(mt_spec["file"]).unlink(missing_ok=True)
            if reopen_store and self._target_path is not None and self._target_path.exists():
                self._bridge.run_timed("open", {"path": str(self._target_path), "backend": self.backend_kind})
        return self._bridge

    def set_threads(self, nthreads: int) -> None:
        super().set_threads(nthreads)
        if self._bridge is not None:
            self._bridge.request({"cmd": "threads", "n": self.threads})

    def worker_pids(self) -> Sequence[int]:
        if self._bridge is not None and self._bridge.proc.poll() is None:
            return (self._bridge.pid,)
        return ()

    def kill_workers_on_timeout(self) -> None:
        if self._bridge is not None:
            self._bridge.kill()
            self._bridge = None

    def close(self) -> None:
        if self._bridge is not None:
            self._bridge.close()
            self._bridge = None

    def _store_target(self, store_dir: Path) -> Path:
        return store_dir / ("bpcells.h5" if self.backend_kind == "h5" else "bpcells_dir")

    # ---- Storage Lifecycle ----

    def ingest_chunks(self, bundle: DatasetBundle, store_dir: Path) -> AdapterCallResult:
        store_dir.mkdir(parents=True, exist_ok=True)
        self.store_dir = store_dir
        self.bundle = bundle
        br = self._ensure_bridge(bundle, reopen_store=False)

        # Stage uncompressed source matrix outside the write timer (matching sparsebench protocol).
        # Reuse pre-built `src_bp` or shared per-dataset `_bpcells_unpacked_src` across the 4 BPCells variants,
        # and stream 200k-row chunks when nnz >= 1.5B so R 32-bit dgCMatrix@p never overflows.
        prebuilt_bp = bundle.root / "src_bp"
        shared_unpacked = store_dir.parent / "_bpcells_unpacked_src"
        if prebuilt_bp.is_dir():
            src_unpacked = prebuilt_bp
        elif shared_unpacked.is_dir() and any(shared_unpacked.iterdir()):
            src_unpacked = shared_unpacked
        elif bundle.nnz >= 1_500_000_000:
            src_unpacked = shared_unpacked
            chunk_dirs: list[str] = []
            for ci, ch in enumerate(bundle.iter_csr_chunks(200_000)):
                ch_dir = store_dir / f"_src_ch_{ci}"
                cip_s = br.write_bin(f"cip_{ci}", ch.indptr.astype(np.int32))
                cidx_s = br.write_bin(f"cidx_{ci}", ch.indices.astype(np.int32))
                cdat_s = br.write_bin(f"cdat_{ci}", ch.data.astype(np.float64))
                try:
                    br.request(
                        {
                            "cmd": "stage_source",
                            "src_dir": str(ch_dir),
                            "indptr": cip_s,
                            "indices": cidx_s,
                            "data": cdat_s,
                            "n_obs": ch.shape[0],
                            "n_vars": ch.shape[1],
                        }
                    )
                finally:
                    for s_tmp in (cip_s, cidx_s, cdat_s):
                        Path(s_tmp["file"]).unlink(missing_ok=True)
                chunk_dirs.append(str(ch_dir))
            br.request({"cmd": "merge_source_chunks", "chunk_dirs": chunk_dirs, "src_dir": str(src_unpacked)})
        else:
            csr = bundle.load_csr(mmap=False)
            src_unpacked = shared_unpacked
            ip_s = br.write_bin("src_ip", csr.indptr.astype(np.int32))
            idx_s = br.write_bin("src_idx", csr.indices.astype(np.int32))
            dat_s = br.write_bin("src_dat", csr.data.astype(np.float64))
            try:
                br.request(
                    {
                        "cmd": "stage_source",
                        "src_dir": str(src_unpacked),
                        "indptr": ip_s,
                        "indices": idx_s,
                        "data": dat_s,
                        "n_obs": bundle.n_obs,
                        "n_vars": bundle.n_vars,
                    }
                )
            finally:
                for s_tmp in (ip_s, idx_s, dat_s):
                    Path(s_tmp["file"]).unlink(missing_ok=True)

        dst = self._store_target(store_dir)
        self._target_path = dst
        tmp_work = store_dir / "_tmp_work"
        _, el, cu, how, _ = br.run_timed(
            "write",
            {
                "src_dir": str(src_unpacked),
                "dst": str(dst),
                "orient": self.orient,
                "backend": self.backend_kind,
                "tmp_dir": str(tmp_work),
            },
        )
        sz = path_total_bytes(dst)
        bpn = 8.0 * sz / max(bundle.nnz, 1)
        return AdapterCallResult(
            output=IngestOutput(store_path=dst, raw_bytes=sz, bits_per_nnz=bpn),
            impl_detail=how,
            override_elapsed_s=el,
            override_cpu_s=cu,
        )

    def materialize_normalized(self, bundle: DatasetBundle, store_dir: Path) -> AdapterCallResult:
        dst = self._store_target(store_dir)
        sz = path_total_bytes(dst)
        return AdapterCallResult(
            output=MaterializeNormOutput(norm_policy="lazy_on_the_fly", norm_bytes=0, total_bytes_with_norm=sz),
            impl_detail="lazy log1p_slow(multiply_cols(m, 1e4 / sf)) (0 extra bytes)",
            override_elapsed_s=0.0,
            override_cpu_s=0.0,
        )

    def open_store(self, bundle: DatasetBundle, store_dir: Path) -> AdapterCallResult:
        self.store_dir = store_dir
        self.bundle = bundle
        br = self._ensure_bridge(bundle, reopen_store=False)
        dst = self._store_target(store_dir)
        self._target_path = dst

        rss_before = total_rss_mb(self.worker_pids())
        _, el, cu, how, _ = br.run_timed("open", {"path": str(dst), "backend": self.backend_kind})
        rss_after = total_rss_mb(self.worker_pids())

        sz = path_total_bytes(dst)
        bpn = 8.0 * sz / max(bundle.nnz, 1)
        l2 = bundle.level2_floor_bits_per_nnz
        return AdapterCallResult(
            output=FootprintOpenOutput(
                raw_bytes=sz,
                norm_bytes=0,
                total_bytes=sz,
                bits_per_nnz=bpn,
                both_states_bits_per_nnz=bpn,
                ratio_to_level2_floor=(bpn / l2) if l2 > 0 else 0.0,
                open_rss_growth_mb=max(0.0, rss_after - rss_before),
            ),
            impl_detail=how,
            override_elapsed_s=el,
            override_cpu_s=cu,
        )

    def reopen_for_cold(self) -> float:
        if self.bundle is None or self._target_path is None:
            return 0.0
        br = self._ensure_bridge(self.bundle, reopen_store=False)
        _, el, _, _, _ = br.run_timed(
            "open", {"path": str(self._target_path), "backend": self.backend_kind}
        )
        return el

    def prepare_w4_shards(
        self, bundle: DatasetBundle, shard_specs: list[ShardSpec], shards_root: Path
    ) -> list[Path]:
        shards_root.mkdir(parents=True, exist_ok=True)
        br = self._ensure_bridge(bundle, reopen_store=True)
        shared_unp_root = (
            shards_root.parents[2] / "_bpcells_w4_unp"
            if len(shards_root.parents) >= 3
            else shards_root / "_bpcells_w4_unp"
        )
        shared_unp_root.mkdir(parents=True, exist_ok=True)
        csr_full = None
        paths: list[Path] = []
        for idx, sp_spec in enumerate(shard_specs):
            unp = shared_unp_root / f"_unp_{idx}"
            if not (unp.is_dir() and any(unp.iterdir())):
                if csr_full is None:
                    csr_full = bundle.load_csr(mmap=True)
                sub = csr_full[sp_spec.row_start : sp_spec.row_stop][:, sp_spec.union_cols]
                sub.sort_indices()
                sip_s = br.write_bin(f"sip_{idx}", sub.indptr.astype(np.int32))
                sidx_s = br.write_bin(f"sidx_{idx}", sub.indices.astype(np.int32))
                sdat_s = br.write_bin(f"sdat_{idx}", sub.data.astype(np.float64))
                try:
                    br.request(
                        {
                            "cmd": "stage_source",
                            "src_dir": str(unp),
                            "indptr": sip_s,
                            "indices": sidx_s,
                            "data": sdat_s,
                            "n_obs": sub.shape[0],
                            "n_vars": sub.shape[1],
                        }
                    )
                finally:
                    for tmp_s in (sip_s, sidx_s, sdat_s):
                        Path(tmp_s["file"]).unlink(missing_ok=True)
            sh_dst = shards_root / (f"shard_{idx}.h5" if self.backend_kind == "h5" else f"shard_{idx}_dir")
            tmp_sh = shards_root / f"_tmp_sh_{idx}"
            try:
                br.run_timed(
                    "write",
                    {
                        "src_dir": str(unp),
                        "dst": str(sh_dst),
                        "orient": self.orient,
                        "backend": self.backend_kind,
                        "tmp_dir": str(tmp_sh),
                    },
                )
            finally:
                shutil.rmtree(tmp_sh, ignore_errors=True)
            paths.append(sh_dst)
        return paths

    # ---- Operations ----

    def run_operation(
        self,
        op_name: str,
        bundle: DatasetBundle,
        *,
        params: dict[str, Any],
        pca_gram_dtype: str = "float64",
        deadline_s: float | None = None,
    ) -> AdapterCallResult:
        del pca_gram_dtype
        if op_name.startswith(("gpu_loader.", "gpu_train.")):
            raise UnsupportedOperationError(f"{self.name} is an R CPU/disk library (no GPU backend)")

        br = self._ensure_bridge(bundle)

        if op_name == "batch.paired_multimodal":
            raise UnsupportedOperationError(
                f"{self.name} paired multimodal bridge is not yet staged in bpcells_worker.R (single-store bridge)"
            )

        if op_name in ("batch.epoch_hvg_256", "batch.epoch_all_4096", "batch.perturbation_sets"):
            batches: list[np.ndarray] = params["batches"]
            is_raw = op_name == "batch.epoch_all_4096"
            cols = None if is_raw else bundle.hvg_indices.astype(np.int32)
            lens = np.array([len(b) for b in batches], dtype=np.int32)
            flat_rows = np.concatenate(batches).astype(np.int32)
            out_d, el, cu, how, partial = br.run_timed(
                "batches",
                {
                    "mode": "raw" if is_raw else "norm",
                    "genes": cols,
                    "lens": lens,
                    "flat_rows": flat_rows,
                    "deadline": deadline_s,
                },
            )
            sums = np.asarray(out_d["sums"], dtype=np.float64).reshape(-1)
            done = int(out_d.get("done", len(sums)))
            samp_csr = None
            if "samp_ip" in out_d:
                n_cols_out = bundle.n_vars if cols is None else len(cols)
                samp_csr = sp.csr_matrix(
                    (out_d["samp_dat"], out_d["samp_idx"].astype(np.int32), out_d["samp_ip"].astype(np.int64)),
                    shape=(len(batches[0]), n_cols_out),
                )
            return AdapterCallResult(
                output=BatchStreamOutput(
                    batch_rows=batches[:done],
                    batch_sums=sums,
                    sample_batch_idx=0,
                    sample_batch_csr=samp_csr,
                    completed_batches=done,
                    total_batches=len(batches),
                    partial=partial,
                    producer_time_s=None,
                ),
                impl_detail=how,
                override_elapsed_s=el,
                override_cpu_s=cu,
            )

        if op_name.startswith("subset.") or op_name == "diagnostic.random_1pct_rows":
            if op_name == "subset.all_perturbations_sweep":
                pert = bundle.perturbation
                u_grps = np.unique(pert[pert >= 0])
                grp_batches = [np.flatnonzero(pert == g).astype(np.int64) for g in u_grps]
                lens = np.array([len(b) for b in grp_batches], dtype=np.int32)
                flat_rows = np.concatenate(grp_batches).astype(np.int32)
                out_d, el, cu, how, partial = br.run_timed(
                    "batches",
                    {
                        "mode": "norm",
                        "genes": bundle.hvg_indices.astype(np.int32),
                        "lens": lens,
                        "flat_rows": flat_rows,
                        "deadline": deadline_s,
                    },
                )
                sums = np.asarray(out_d["sums"], dtype=np.float64).reshape(-1)
                done = len(sums)
                return AdapterCallResult(
                    output=SweepOutput(
                        group_ids=u_grps[:done].astype(np.int32),
                        group_sums=sums,
                        sample_groups={},
                        completed_groups=done,
                        total_groups=len(u_grps),
                        partial=partial,
                    ),
                    impl_detail=how,
                    override_elapsed_s=el,
                    override_cpu_s=cu,
                )

            rows = params["rows"]
            is_norm_hvg = op_name in (
                "subset.cluster_norm_hvg",
                "subset.perturbation_norm_hvg",
                "subset.random_10k_norm_hvg",
                "subset.all_obs_norm_hvg",
            )
            cols = bundle.hvg_indices if is_norm_hvg else None
            m_mode: Literal["raw", "norm"] = "norm" if is_norm_hvg else "raw"
            out_d, el, cu, how, _ = br.run_timed(
                "read_rows",
                {
                    "mode": m_mode,
                    "rows": rows.astype(np.int32) if op_name != "subset.all_obs_norm_hvg" else None,
                    "genes": cols.astype(np.int32) if cols is not None else None,
                },
            )
            n_c = len(cols) if cols is not None else bundle.n_vars
            csr_sub = sp.csr_matrix(
                (out_d["data"], out_d["indices"].astype(np.int32), out_d["indptr"].astype(np.int64)),
                shape=(len(rows), n_c),
            )
            csr_sub.sort_indices()
            return AdapterCallResult(
                output=SubsetOutput(rows=rows, cols=cols, matrix=csr_sub, mode=m_mode),
                impl_detail=how,
                override_elapsed_s=el,
                override_cpu_s=cu,
            )

        if op_name in ("curation.shuffle_subset_80pct", "curation.sort_by_condition"):
            rows_w3: np.ndarray = params["rows"]
            out_dir: Path = params["out_dir"]
            out_dir.mkdir(parents=True, exist_ok=True)
            tag = "sorted" if op_name == "curation.sort_by_condition" else "w3"
            dst_w3 = out_dir / (f"{tag}.h5" if self.backend_kind == "h5" else f"{tag}_dir")
            _, el, cu, how, _ = br.run_timed(
                "shuffle_rewrite",
                {
                    "rows": rows_w3.astype(np.int32),
                    "dst": str(dst_w3),
                    "orient": self.orient,
                    "backend": self.backend_kind,
                    "tmp_dir": str(out_dir / f"_tmp_{tag}"),
                },
            )
            exp_nnz = bundle.nnz if op_name == "curation.sort_by_condition" else bundle.count_rows_nnz(rows_w3)
            return AdapterCallResult(
                output=CurationOutput(
                    out_path=dst_w3,
                    bytes_written=path_total_bytes(dst_w3),
                    n_rows=len(rows_w3),
                    n_cols=bundle.n_vars,
                    nnz=exp_nnz,
                ),
                impl_detail=how,
                override_elapsed_s=el,
                override_cpu_s=cu,
            )

        if op_name == "curation.concat_8_shards_union":
            shard_paths: list[Path] = params["shard_paths"]
            shard_specs: list[ShardSpec] = params["shard_specs"]
            out_dir_w4: Path = params["out_dir"]
            out_dir_w4.mkdir(parents=True, exist_ok=True)
            dst_w4 = out_dir_w4 / ("w4.h5" if self.backend_kind == "h5" else "w4_dir")
            col_specs = [br.write_bin(f"scol_{i}", sp_s.union_cols.astype(np.int32)) for i, sp_s in enumerate(shard_specs)]
            try:
                _, el, cu, how, _ = br.run_timed(
                    "concat_shards",
                    {
                        "shard_paths": [str(p) for p in shard_paths],
                        "shard_cols": col_specs,
                        "n_cols": bundle.n_vars,
                        "dst": str(dst_w4),
                        "orient": self.orient,
                        "backend": self.backend_kind,
                        "tmp_dir": str(out_dir_w4 / "_tmp_w4"),
                    },
                )
            finally:
                for cs_tmp in col_specs:
                    Path(cs_tmp["file"]).unlink(missing_ok=True)
            csr_full = bundle.load_csr(mmap=True)
            exp_nnz = sum(int(csr_full[s.row_start : s.row_stop][:, s.union_cols].nnz) for s in shard_specs)
            return AdapterCallResult(
                output=CurationOutput(
                    out_path=dst_w4,
                    bytes_written=path_total_bytes(dst_w4),
                    n_rows=bundle.n_obs,
                    n_cols=bundle.n_vars,
                    nnz=exp_nnz,
                ),
                execution_kind="non_native",
                impl_detail=how,
                override_elapsed_s=el,
                override_cpu_s=cu,
            )

        if op_name.startswith("de.wilcoxon_"):
            labels_w = params["labels"].copy()
            if op_name == "de.wilcoxon_pert_vs_rest":
                labels_w[labels_w == bundle.control_group] = -1
                ref_w = -1
            else:
                ref_w = int(params["ref_group"])
            out_d, el, cu, how, partial = br.run_timed(
                "group_ranks",
                {
                    "labels": labels_w.astype(np.int32),
                    "n_groups": int(params["n_groups"]),
                    "ref_group": ref_w,
                    "deadline": deadline_s,
                },
            )
            done_g = int(out_d.get("done_genes", bundle.n_vars))
            return AdapterCallResult(
                output=WilcoxonOutput(
                    z_scores=out_d["z"],
                    u_stat=out_d["u"],
                    rank_precision="float64",
                    completed_genes=done_g,
                    total_genes=bundle.n_vars,
                    partial=partial,
                ),
                execution_kind="non_native",
                impl_detail=how,
                override_elapsed_s=el,
                override_cpu_s=cu,
            )

        if op_name == "stats.full_qc_raw":
            out_d, el, cu, how, _ = br.run_timed("scan_raw", {})
            return AdapterCallResult(
                output=RawQCOutput(
                    cell_total=out_d["cell_total"],
                    cell_nnz=out_d["cell_nnz"],
                    cell_mt=out_d["cell_mt"],
                    gene_nnz=out_d["gene_nnz"],
                    gene_sum=out_d["gene_sum"],
                    gene_var=out_d["gene_var"],
                ),
                impl_detail=how,
                override_elapsed_s=el,
                override_cpu_s=cu,
            )

        if op_name == "stats.full_mean_var_norm":
            out_d, el, cu, how, _ = br.run_timed("scan_norm", {})
            return AdapterCallResult(
                output=MeanVarOutput(mean=out_d["mean"], var=out_d["var"], mode="norm"),
                impl_detail=how,
                override_elapsed_s=el,
                override_cpu_s=cu,
            )

        if op_name in ("stats.subset_0p1pct_raw", "stats.subset_0p1pct_norm", "stats.subset_cluster_norm"):
            rows_s = params["rows"]
            is_raw = op_name == "stats.subset_0p1pct_raw"
            out_d, el, cu, how, _ = br.run_timed(
                "subset_reduce", {"rows": rows_s.astype(np.int32), "mode": "raw" if is_raw else "norm"}
            )
            return AdapterCallResult(
                output=MeanVarOutput(
                    mean=out_d["mean"],
                    var=out_d["var"],
                    nnz=np.rint(out_d["nnz"]).astype(np.int64),
                    n_rows=len(rows_s),
                    rows=rows_s,
                    mode="raw" if is_raw else "norm",
                ),
                impl_detail=how,
                override_elapsed_s=el,
                override_cpu_s=cu,
            )

        if op_name.startswith("stats.grouped_"):
            labels_g: np.ndarray = params["labels"]
            n_groups_g = int(params["n_groups"])
            cols_g = bundle.marker_indices if op_name == "stats.grouped_markers_64" else None
            is_raw_sum = op_name == "stats.grouped_pseudobulk_sum"
            out_d, el, cu, how, _ = br.run_timed(
                "group_reduce",
                {
                    "labels": labels_g.astype(np.int32),
                    "n_groups": n_groups_g,
                    "mode": "raw" if is_raw_sum else "norm",
                    "genes": cols_g.astype(np.int32) if cols_g is not None else None,
                },
            )
            nc = np.rint(out_d["n_cells"]).astype(np.int64)
            if is_raw_sum:
                return AdapterCallResult(
                    output=GroupedStatsOutput(n_cells=nc, mode="raw_sum", sum=out_d["sum"]),
                    impl_detail=how,
                    override_elapsed_s=el,
                    override_cpu_s=cu,
                )
            return AdapterCallResult(
                output=GroupedStatsOutput(
                    n_cells=nc,
                    mode="norm_mean_var",
                    cols=cols_g,
                    nnz=np.rint(out_d["nnz"]).astype(np.int64),
                    mean=out_d["mean"],
                    var=np.maximum(out_d["var"], 0.0),
                ),
                impl_detail=how,
                override_elapsed_s=el,
                override_cpu_s=cu,
            )

        if op_name == "linalg.spmm_right_all_64":
            out_d, el, cu, how, _ = br.run_timed("matmul", {"w": bundle.W_all_64.astype(np.float64), "genes": None})
            return AdapterCallResult(
                output=SpMMOutput(result=out_d["y"], orientation="right"),
                impl_detail=how,
                override_elapsed_s=el,
                override_cpu_s=cu,
            )

        if op_name == "linalg.spmm_left_all_64":
            out_d, el, cu, how, _ = br.run_timed("rmatmul", {"u": bundle.U_all_64.astype(np.float64), "genes": None})
            return AdapterCallResult(
                output=SpMMOutput(result=out_d["z"], orientation="left"),
                impl_detail=how,
                override_elapsed_s=el,
                override_cpu_s=cu,
            )

        if op_name == "linalg.spmm_left_all_192":
            out_d, el, cu, how, _ = br.run_timed("rmatmul", {"u": bundle.U_all_192.astype(np.float64), "genes": None})
            return AdapterCallResult(
                output=SpMMOutput(result=out_d["z"], orientation="left"),
                impl_detail=how,
                override_elapsed_s=el,
                override_cpu_s=cu,
            )

        if op_name in ("linalg.spmm_left_subset_0p1pct", "linalg.spmm_left_subset_cluster"):
            rows_p10 = params["rows"]
            out_d, el, cu, how, _ = br.run_timed(
                "rmatmul",
                {"u": bundle.U_all_64[rows_p10].astype(np.float64), "rows": rows_p10.astype(np.int32), "genes": None},
            )
            return AdapterCallResult(
                output=SpMMOutput(result=out_d["z"], orientation="left_subset", rows=rows_p10),
                impl_detail=how,
                override_elapsed_s=el,
                override_cpu_s=cu,
            )

        if op_name == "linalg.spmm_left_hvg_64":
            out_d, el, cu, how, _ = br.run_timed(
                "rmatmul", {"u": bundle.U_all_64.astype(np.float64), "genes": bundle.hvg_indices.astype(np.int32)}
            )
            return AdapterCallResult(
                output=SpMMOutput(result=out_d["z"], orientation="left", cols=bundle.hvg_indices),
                impl_detail=how,
                override_elapsed_s=el,
                override_cpu_s=cu,
            )

        if op_name == "linalg.pathway_scores_512":
            out_d, el, cu, how, _ = br.run_timed("matmul", {"w": bundle.pathway_W.toarray(), "genes": None})
            return AdapterCallResult(
                output=SpMMOutput(result=out_d["y"], orientation="pathway"),
                impl_detail=how,
                override_elapsed_s=el,
                override_cpu_s=cu,
            )

        if op_name in ("linalg.feature_rollup_sparse", "linalg.spatial_morans_i"):
            raise UnsupportedOperationError(
                f"{self.name} does not natively support sparse*sparse matrix multiply ({op_name!r}) without Matrix::dgCMatrix materialization"
            )

        if op_name == "linalg.pca_hvg_50":
            out_g, el1, cu1, how1, _ = br.run_timed("gram", {"genes": bundle.hvg_indices.astype(np.int32)})
            import time as _time

            t_eig = _time.perf_counter()
            gram = np.asarray(out_g["g"], dtype=np.float64)
            cs = np.asarray(out_g["col_sum"], dtype=np.float64)
            N = bundle.n_obs
            mean = cs / max(N, 1)
            cov = (gram - N * np.outer(mean, mean)) / max(N - 1, 1)
            cov = 0.5 * (cov + cov.T)
            k_pca = min(50, N - 1, len(mean) - 1)
            eigvals, eigvecs = scipy.linalg.eigh(cov, subset_by_index=(len(mean) - k_pca, len(mean) - 1))
            eigvals = np.maximum(eigvals[::-1], 0.0)
            comps = eigvecs[:, ::-1].T  # [k, G_hvg]
            eig_s = _time.perf_counter() - t_eig

            out_sc, el2, cu2, _, _ = br.run_timed(
                "matmul", {"w": comps.T, "genes": bundle.hvg_indices.astype(np.int32)}
            )
            scores = out_sc["y"] - (mean @ comps.T)[None, :]
            svals = np.sqrt(eigvals * max(N - 1, 1))
            return AdapterCallResult(
                output=PCAOutput(
                    scores=scores,
                    components=comps,
                    variance=eigvals,
                    singular_values=svals,
                    gram_dtype_used="float64",
                ),
                execution_kind="non_native",
                impl_detail=f"{how1} + scipy.linalg.eigh + t(N) %*% V",
                override_elapsed_s=el1 + eig_s + el2,
                override_cpu_s=cu1 + cu2,
            )

        if op_name.startswith("transforms."):
            import scipy.linalg as _spla
            import time as _time

            tstats = bundle.transform_stats()
            if op_name == "transforms.raw_spmm_64":
                out_d, el, cu, how, _ = br.run_timed(
                    "matmul", {"w": bundle.W_all_64.astype(np.float64), "genes": None, "mode": "raw"}
                )
                return AdapterCallResult(
                    output=SpMMOutput(result=out_d["y"], orientation="right"),
                    impl_detail=how,
                    override_elapsed_s=el,
                    override_cpu_s=cu,
                )

            if op_name == "transforms.tfidf_spmm_64":
                out_d, el, cu, how, _ = br.run_timed(
                    "matmul",
                    {
                        "w": bundle.W_all_64.astype(np.float64),
                        "genes": None,
                        "mode": "tfidf",
                        "idf": tstats["idf"],
                    },
                )
                return AdapterCallResult(
                    output=SpMMOutput(result=out_d["y"], orientation="right"),
                    impl_detail=how,
                    override_elapsed_s=el,
                    override_cpu_s=cu,
                    extra_metrics={"tfidf_extra_bytes": 0, "tfidf_materialize_s": 0.0},
                )

            if op_name == "transforms.tfidf_pca_50":
                hvg32 = bundle.hvg_indices.astype(np.int32)
                out_g, el1, cu1, how1, _ = br.run_timed(
                    "gram", {"genes": hvg32, "mode": "tfidf", "idf": tstats["idf"]}
                )
                t_eig = _time.perf_counter()
                gram = np.asarray(out_g["g"], dtype=np.float64)
                cs = np.asarray(out_g["col_sum"], dtype=np.float64)
                N = bundle.n_obs
                mean = cs / max(N, 1)
                cov = (gram - N * np.outer(mean, mean)) / max(N - 1, 1)
                cov = 0.5 * (cov + cov.T)
                k_pca = min(50, N - 1, len(mean) - 1)
                eigvals, eigvecs = _spla.eigh(cov, subset_by_index=(len(mean) - k_pca, len(mean) - 1))
                eigvals = np.maximum(eigvals[::-1], 0.0)
                comps = eigvecs[:, ::-1].T
                eig_s = _time.perf_counter() - t_eig
                out_sc, el2, cu2, _, _ = br.run_timed(
                    "matmul", {"w": comps.T, "genes": hvg32, "mode": "tfidf", "idf": tstats["idf"]}
                )
                scores = out_sc["y"] - (mean @ comps.T)[None, :]
                svals = np.sqrt(eigvals * max(N - 1, 1))
                return AdapterCallResult(
                    output=PCAOutput(
                        scores=scores,
                        components=comps,
                        variance=eigvals,
                        singular_values=svals,
                        gram_dtype_used="float64",
                    ),
                    execution_kind="non_native",
                    impl_detail=f"{how1} + scipy.linalg.eigh + t(TFIDF) %*% V",
                    override_elapsed_s=el1 + eig_s + el2,
                    override_cpu_s=cu1 + cu2,
                    extra_metrics={"tfidf_extra_bytes": 0, "tfidf_materialize_s": 0.0},
                )

            if op_name == "transforms.tfidf_lsi_wide_50":
                wide32 = bundle.wide_var_indices(25_000).astype(np.int32)
                k_lsi = min(50, bundle.n_obs - 1, len(wide32) - 1)
                out_sv, el, cu, how, _ = br.run_timed(
                    "svds_wide", {"genes": wide32, "idf": tstats["idf"], "k": k_lsi}
                )
                return AdapterCallResult(
                    output=PCAOutput(
                        scores=np.asarray(out_sv["scores"], dtype=np.float64),
                        components=np.asarray(out_sv["comps"], dtype=np.float64),
                        variance=np.asarray(out_sv["var"], dtype=np.float64),
                        singular_values=np.asarray(out_sv["svals"], dtype=np.float64),
                        gram_dtype_used="svds_f64",
                    ),
                    impl_detail=how,
                    override_elapsed_s=el,
                    override_cpu_s=cu,
                    extra_metrics={"tfidf_extra_bytes": 0, "tfidf_materialize_s": 0.0},
                )

            if op_name in ("transforms.clr_cell_spmm_64", "transforms.clr_feature_spmm_64"):
                is_cell = op_name == "transforms.clr_cell_spmm_64"
                out_d, el, cu, how, _ = br.run_timed(
                    "matmul",
                    {
                        "w": bundle.W_all_64.astype(np.float64),
                        "genes": None,
                        "mode": "clr_cell" if is_cell else "clr_feature",
                        "inv_g": tstats["clr_inv_g_row64"] if is_cell else tstats["clr_inv_g_col64"],
                    },
                )
                return AdapterCallResult(
                    output=SpMMOutput(result=out_d["y"], orientation="right"),
                    impl_detail=how,
                    override_elapsed_s=el,
                    override_cpu_s=cu,
                    extra_metrics={"clr_extra_bytes": 0, "clr_materialize_s": 0.0},
                )

            if op_name == "transforms.control_subtract_pert_means":
                labels_g = params["labels"]
                n_groups_g = int(params["n_groups"])
                out_d, el, cu, how, _ = br.run_timed(
                    "group_reduce",
                    {
                        "labels": labels_g.astype(np.int32),
                        "n_groups": n_groups_g,
                        "mode": "center",
                        "mu": tstats["mu_ctrl64"],
                        "genes": None,
                    },
                )
                nc = np.rint(out_d["n_cells"]).astype(np.int64)
                return AdapterCallResult(
                    output=GroupedStatsOutput(
                        n_cells=nc,
                        mode="norm_mean_var",
                        nnz=None,
                        mean=out_d["mean"],
                        var=np.maximum(out_d["var"], 0.0),
                    ),
                    execution_kind="non_native" if how.startswith("algebraic:") else "native",
                    impl_detail=how,
                    override_elapsed_s=el,
                    override_cpu_s=cu,
                )

            if op_name == "transforms.control_subtract_spmm_64":
                out_d, el, cu, how, _ = br.run_timed(
                    "matmul",
                    {
                        "w": bundle.W_all_64.astype(np.float64),
                        "genes": None,
                        "mode": "center",
                        "mu": tstats["mu_ctrl64"],
                    },
                )
                return AdapterCallResult(
                    output=SpMMOutput(result=out_d["y"], orientation="right"),
                    execution_kind="non_native" if how.startswith("algebraic:") else "native",
                    impl_detail=how,
                    override_elapsed_s=el,
                    override_cpu_s=cu,
                )

            if op_name == "transforms.zscore_spmm_64":
                out_d, el, cu, how, _ = br.run_timed(
                    "matmul",
                    {
                        "w": bundle.W_all_64.astype(np.float64),
                        "genes": None,
                        "mode": "zscore",
                        "mu": tstats["mu_g64"],
                        "std": tstats["std_g64"],
                    },
                )
                return AdapterCallResult(
                    output=SpMMOutput(result=out_d["y"], orientation="right"),
                    execution_kind="non_native" if how.startswith("algebraic:") else "native",
                    impl_detail=how,
                    override_elapsed_s=el,
                    override_cpu_s=cu,
                )

            if op_name in ("transforms.control_subtract_batch_hvg", "transforms.zscore_batch_hvg"):
                batches_t: list[np.ndarray] = params["batches"]
                hvg = bundle.hvg_indices
                is_z = op_name == "transforms.zscore_batch_hvg"
                lens = np.array([len(b) for b in batches_t], dtype=np.int32)
                flat_rows = np.concatenate(batches_t).astype(np.int32)
                mu_hvg = (tstats["mu_g64"] if is_z else tstats["mu_ctrl64"])[hvg]
                std_hvg = tstats["std_g64"][hvg] if is_z else None
                out_d, el, cu, how, partial = br.run_timed(
                    "dense_batches",
                    {
                        "genes": hvg.astype(np.int32),
                        "lens": lens,
                        "flat_rows": flat_rows,
                        "mu": mu_hvg,
                        "std": std_hvg,
                        "deadline": deadline_s,
                    },
                )
                sums = np.asarray(out_d["sums"], dtype=np.float64).reshape(-1)
                done = int(out_d.get("done", len(sums)))
                samp_dense = (
                    np.asarray(out_d["samp_dense"], dtype=np.float32) if "samp_dense" in out_d else None
                )
                return AdapterCallResult(
                    output=BatchStreamOutput(
                        batch_rows=batches_t[:done],
                        batch_sums=sums,
                        sample_batch_idx=0,
                        sample_batch_csr=None,
                        sample_batch_dense=samp_dense,
                        completed_batches=done,
                        total_batches=len(batches_t),
                        partial=partial,
                        producer_time_s=None,
                    ),
                    impl_detail=how,
                    override_elapsed_s=el,
                    override_cpu_s=cu,
                )

        if op_name.startswith("feature_read."):
            cols_f: np.ndarray = params["cols"]
            is_sparse_raw = op_name == "feature_read.markers_64_sparse_raw"
            out_d, el, cu, how, _ = br.run_timed(
                "read_cols",
                {
                    "genes": cols_f.astype(np.int32),
                    "mode": "raw" if is_sparse_raw else "norm",
                    "dense": not is_sparse_raw,
                },
            )
            if is_sparse_raw:
                csc_m = sp.csc_matrix(
                    (out_d["data"], out_d["indices"].astype(np.int32), out_d["indptr"].astype(np.int64)),
                    shape=(bundle.n_obs, len(cols_f)),
                )
                return AdapterCallResult(
                    output=FeatureReadOutput(cols=cols_f, mode="raw", sparse_csc=csc_m),
                    impl_detail=how,
                    override_elapsed_s=el,
                    override_cpu_s=cu,
                )
            return AdapterCallResult(
                output=FeatureReadOutput(
                    cols=cols_f, mode="norm", dense=np.asarray(out_d["dense"], dtype=np.float32)
                ),
                impl_detail=how,
                override_elapsed_s=el,
                override_cpu_s=cu,
            )

        if op_name == "diagnostic.all_features_blocks_256":
            G = bundle.n_vars
            total_b = (G + 255) // 256
            b_sums: list[float] = []
            tot_el = 0.0
            tot_cu = 0.0
            partial = False
            for c0 in range(0, G, 256):
                cols_b = np.arange(c0, min(G, c0 + 256), dtype=np.int32)
                out_d, el, cu, _, _ = br.run_timed("read_cols", {"genes": cols_b, "mode": "norm", "dense": False})
                tot_el += el
                tot_cu += cu
                b_sums.append(float(np.asarray(out_d["data"], dtype=np.float64).sum()))
                if deadline_s is not None and tot_el > deadline_s:
                    partial = True
                    break
            return AdapterCallResult(
                output=FeatureBlocksOutput(
                    block_sums=np.array(b_sums, dtype=np.float64),
                    completed_blocks=len(b_sums),
                    total_blocks=total_b,
                    partial=partial,
                ),
                impl_detail="BPCells 256-column blocks",
                override_elapsed_s=tot_el,
                override_cpu_s=tot_cu,
            )

        raise UnsupportedOperationError(f"{self.name} does not natively implement {op_name!r}")
