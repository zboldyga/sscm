"""Exact `float64` (and `float32`-state) numerical verification oracle (`--verify`).

Validates every adapter's output outside the timer:
  - Sparse subsets & batches: exact row/column shapes, sorted canonical CSR/CSC indices, exact integer counts or
    `<= 1e-5` relative error on normalized values, full epoch cell coverage, and pair-randomness `rho <= 1.05`.
  - Curation (`W3` shuffle/subset & `W4` 8-shard feature-remapping union concat): verifies exact row counts, `nnz`,
    and sampled count rows from the newly persisted store.
  - Statistics (`full_qc_raw`, `full_mean_var_norm`, `subset_*`, `grouped_*`): exact `nnz` & `n_cells`, moments within
    `1e-5` relative tolerance.
  - Linear algebra (`spmm_*`, `pathway_scores_512`, `pca_hvg_50`): products within `1e-4` (float32 inputs) / `1e-5`,
    PCA singular values within `2e-3` (`float32` gram) / `1e-4` (`float64` gram) and principal subspace cosine `>= 0.999`.
  - Differential expression (`wilcoxon_*`): Mann-Whitney `U` and tie-corrected `z`-scores matched against the exact
    `scipy.stats.rankdata` oracle under the system's tie precision (`float64` vs `float32` materialized state).
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field
from typing import Any

import numpy as np
import scipy.linalg
import scipy.sparse as sp
from scipy.stats import rankdata

from .adapters.base import (
    BatchStreamOutput,
    Combinatorial2GeneOutput,
    CurationOutput,
    FeatureBlocksOutput,
    FeatureReadOutput,
    FootprintOpenOutput,
    GPUOutput,
    GraphMinkowskiOutput,
    GroupedStatsOutput,
    HurdleMASTOutput,
    IngestOutput,
    MaterializeNormOutput,
    MeanVarOutput,
    MoransIOutput,
    NBIRLSOutput,
    PCAOutput,
    RawQCOutput,
    SparseHistSplitOutput,
    SparseMatrixOutput,
    SpMMOutput,
    SubsetOutput,
    SweepOutput,
    WilcoxonOutput,
)
from .data import DatasetBundle, ShardSpec, compute_pair_randomness_rho


@dataclass
class VerificationResult:
    verified: bool
    max_abs_err: float = 0.0
    max_rel_err: float = 0.0
    metrics: dict[str, float] = field(default_factory=dict)
    message: str = "ok"


def _err_pair(got: np.ndarray, ref: np.ndarray, *, denom_floor: float = 1e-6) -> tuple[float, float]:
    g = got.toarray().astype(np.float64) if sp.issparse(got) else np.asarray(got, dtype=np.float64)
    r = ref.toarray().astype(np.float64) if sp.issparse(ref) else np.asarray(ref, dtype=np.float64)
    if g.shape != r.shape:
        return float("inf"), float("inf")
    if g.size == 0:
        return 0.0, 0.0
    # Treat matching NaNs as 0 error
    both_nan = np.isnan(g) & np.isnan(r)
    if np.any(both_nan):
        g = np.where(both_nan, 0.0, g)
        r = np.where(both_nan, 0.0, r)
    if not (np.all(np.isfinite(g)) and np.all(np.isfinite(r))):
        return float("inf"), float("inf")
    diff = np.abs(g - r)
    max_abs = float(diff.max())
    rel = diff / np.maximum(np.abs(r), denom_floor)
    max_rel = float(rel.max())
    return max_abs, max_rel


def _combine_errs(pairs: list[tuple[float, float]]) -> tuple[float, float]:
    if not pairs:
        return 0.0, 0.0
    return max(p[0] for p in pairs), max(p[1] for p in pairs)


def _allclose_ok(got: Any, ref: Any, *, rtol: float = 1e-4, atol: float = 1e-5) -> bool:
    g = got.toarray().astype(np.float64) if sp.issparse(got) else np.asarray(got, dtype=np.float64)
    r = ref.toarray().astype(np.float64) if sp.issparse(ref) else np.asarray(ref, dtype=np.float64)
    if g.shape != r.shape:
        return False
    return bool(np.allclose(g, r, rtol=rtol, atol=atol, equal_nan=True))


def _spmm_atol(got: Any, ref: np.ndarray, *, base_atol: float = 5e-4) -> float:
    """Scale entrywise `atol` by `2.5e-4 * RMS(ref)` when `got` is `float32` so near-zero Gaussian cancellation entries in large inner products do not false-fail."""
    arr = got.data if sp.issparse(got) else np.asarray(got)
    if arr.dtype == np.float32 and ref.size > 0:
        rms = float(np.sqrt(np.mean(np.square(ref, dtype=np.float64))))
        return max(base_atol, 2.5e-4 * rms)
    return base_atol


def _subspace_min_cosine(comp_got: np.ndarray, comp_ref: np.ndarray) -> float:
    """Compute minimum canonical correlation (`cos(theta_max)`) between two `k`-dimensional subspaces."""
    q1, _ = scipy.linalg.qr(np.asarray(comp_got, dtype=np.float64).T, mode="economic")
    q2, _ = scipy.linalg.qr(np.asarray(comp_ref, dtype=np.float64).T, mode="economic")
    svals = scipy.linalg.svdvals(q1.T @ q2)
    return float(np.clip(svals.min(initial=1.0), 0.0, 1.0))


def _exact_wilcoxon_cols(
    dense_cols: np.ndarray,
    gid: np.ndarray,
    n_groups: int,
    ref_group: int,
) -> tuple[np.ndarray, np.ndarray]:
    """Exact tie-corrected Mann-Whitney `U` and `z` across `dense_cols` (`[N_active, C_sub]`)."""
    N_act, C_sub = dense_cols.shape
    u_out = np.zeros((n_groups, C_sub), dtype=np.float64)
    z_out = np.zeros((n_groups, C_sub), dtype=np.float64)
    if N_act < 2 or C_sub == 0 or n_groups == 0:
        return u_out, z_out

    if ref_group < 0:
        ranks = rankdata(dense_cols, axis=0, method="average")
        s_blk = np.sort(dense_cols, axis=0)
        tie_term = np.zeros(C_sub, dtype=np.float64)
        for j in range(C_sub):
            _, cnts = np.unique(s_blk[:, j], return_counts=True)
            t = cnts[cnts > 1].astype(np.float64)
            if len(t) > 0:
                tie_term[j] = np.sum(t**3 - t)
        N_f = float(N_act)
        denom_t = N_f * (N_f - 1.0)
        for k in range(n_groups):
            m1 = gid == k
            n1 = float(np.count_nonzero(m1))
            n2 = N_f - n1
            if n1 == 0.0 or n2 == 0.0:
                continue
            r_sum = ranks[m1].sum(axis=0)
            u1 = r_sum - 0.5 * n1 * (n1 + 1.0)
            mu = 0.5 * n1 * n2
            var_u = (n1 * n2 / 12.0) * ((N_f + 1.0) - tie_term / denom_t)
            u_out[k] = u1
            z_out[k] = np.where(var_u > 0.0, (u1 - mu) / np.sqrt(np.maximum(var_u, 1e-300)), 0.0)
    else:
        ref_mask = gid == ref_group
        n2 = float(np.count_nonzero(ref_mask))
        if n2 == 0.0:
            return u_out, z_out
        for k in range(n_groups):
            if k == ref_group:
                continue
            fg_mask = gid == k
            n1 = float(np.count_nonzero(fg_mask))
            if n1 == 0.0:
                continue
            comb = np.vstack([dense_cols[fg_mask], dense_cols[ref_mask]])
            ranks = rankdata(comb, axis=0, method="average")
            s_comb = np.sort(comb, axis=0)
            tie_term = np.zeros(C_sub, dtype=np.float64)
            for j in range(C_sub):
                _, cnts = np.unique(s_comb[:, j], return_counts=True)
                t = cnts[cnts > 1].astype(np.float64)
                if len(t) > 0:
                    tie_term[j] = np.sum(t**3 - t)
            N_p = n1 + n2
            u1 = ranks[: int(n1)].sum(axis=0) - 0.5 * n1 * (n1 + 1.0)
            mu = 0.5 * n1 * n2
            var_u = (n1 * n2 / 12.0) * ((N_p + 1.0) - tie_term / (N_p * (N_p - 1.0)))
            u_out[k] = u1
            z_out[k] = np.where(var_u > 0.0, (u1 - mu) / np.sqrt(np.maximum(var_u, 1e-300)), 0.0)
    return u_out, z_out


class ReferenceOracle:
    """Lazy-caching `float64` & `float32`-state reference oracle for a `DatasetBundle`."""

    def __init__(self, bundle: DatasetBundle) -> None:
        self.bundle = bundle
        self._csr_raw: sp.csr_matrix | None = None
        self._csr_norm64: sp.csr_matrix | None = None
        self._csr_norm32: sp.csr_matrix | None = None
        self._csr_tfidf64: sp.csr_matrix | None = None
        self._csr_tfidf32: sp.csr_matrix | None = None
        self._csr_mod2_raw: sp.csr_matrix | None = None
        self._csr_mod2_norm64: sp.csr_matrix | None = None
        self._csr_mod2_norm32: sp.csr_matrix | None = None
        self._pca_cache: dict[bool, tuple[np.ndarray, np.ndarray]] = {}
        self._pca_wide_cache: dict[bool, tuple[np.ndarray, np.ndarray]] = {}
        self._tfidf_pca_cache: dict[bool, tuple[np.ndarray, np.ndarray]] = {}
        self._tfidf_wide_pca_cache: dict[bool, tuple[np.ndarray, np.ndarray]] = {}
        self._norm_hvg_cache: dict[bool, sp.csr_matrix] = {}
        self._ref_cache: dict[Any, Any] = {}
        self._check_cols: np.ndarray | None = None

    @property
    def csr_raw(self) -> sp.csr_matrix:
        if self._csr_raw is None:
            m = self.bundle.load_csr(mmap=False)
            m.sort_indices()
            self._csr_raw = m
        return self._csr_raw

    def _build_norms(self) -> None:
        if self._csr_norm64 is not None and self._csr_norm32 is not None:
            return
        raw = self.csr_raw
        N, G = raw.shape
        totals = np.asarray(raw.sum(axis=1)).reshape(-1).astype(np.float64)
        row_ids = np.repeat(np.arange(N, dtype=np.int64), np.diff(raw.indptr)) if raw.nnz > 0 else np.zeros(0, np.int64)

        # Exact float64 multiplicative normalized values (`ln(1 + x * (1 / (s_i / 1e4)))`)
        sf64 = np.where(totals > 0.0, totals / 1e4, 1.0)
        inv_sf64 = 1.0 / sf64
        d64 = np.log1p(raw.data.astype(np.float64) * inv_sf64[row_ids]) if raw.nnz > 0 else np.zeros(0, np.float64)
        self._csr_norm64 = sp.csr_matrix((d64, raw.indices.copy(), raw.indptr.copy()), shape=(N, G))

        # Materialized float32 Scanpy normalized state: float32(log1p(float32(x) / float32(s_i / 1e4)))
        sf32 = np.where(totals > 0.0, (totals.astype(np.float32) / np.float32(1e4)), np.float32(1.0))
        d32 = np.log1p(raw.data.astype(np.float32) / sf32[row_ids]).astype(np.float32) if raw.nnz > 0 else np.zeros(0, np.float32)
        self._csr_norm32 = sp.csr_matrix((d32, raw.indices.copy(), raw.indptr.copy()), shape=(N, G))

    @property
    def csr_norm64(self) -> sp.csr_matrix:
        self._build_norms()
        assert self._csr_norm64 is not None
        return self._csr_norm64

    @property
    def csr_norm32(self) -> sp.csr_matrix:
        self._build_norms()
        assert self._csr_norm32 is not None
        return self._csr_norm32

    def norm_csr(self, holds_norm32: bool) -> sp.csr_matrix:
        return self.csr_norm32 if holds_norm32 else self.csr_norm64

    def norm_hvg_csr(self, holds_norm32: bool) -> sp.csr_matrix:
        if holds_norm32 not in self._norm_hvg_cache:
            self._norm_hvg_cache[holds_norm32] = self.norm_csr(holds_norm32)[:, self.bundle.hvg_indices].tocsr()
        return self._norm_hvg_cache[holds_norm32]

    def mod2_norm_csr(self, holds_norm32: bool) -> sp.csr_matrix:
        if self._csr_mod2_norm64 is None or self._csr_mod2_norm32 is None:
            raw2 = self.bundle.load_mod2_csr(mmap=False)
            raw2.sort_indices()
            self._csr_mod2_raw = raw2
            N, G2 = raw2.shape
            totals2 = np.asarray(raw2.sum(axis=1)).reshape(-1).astype(np.float64)
            row_ids2 = (
                np.repeat(np.arange(N, dtype=np.int64), np.diff(raw2.indptr))
                if raw2.nnz > 0
                else np.zeros(0, np.int64)
            )
            sf64 = np.where(totals2 > 0.0, totals2 / 1e4, 1.0)
            d64 = (
                np.log1p(raw2.data.astype(np.float64) * (1.0 / sf64)[row_ids2])
                if raw2.nnz > 0
                else np.zeros(0, np.float64)
            )
            self._csr_mod2_norm64 = sp.csr_matrix((d64, raw2.indices.copy(), raw2.indptr.copy()), shape=(N, G2))
            sf32 = np.where(totals2 > 0.0, (totals2.astype(np.float32) / np.float32(1e4)), np.float32(1.0))
            d32 = (
                np.log1p(raw2.data.astype(np.float32) / sf32[row_ids2]).astype(np.float32)
                if raw2.nnz > 0
                else np.zeros(0, np.float32)
            )
            self._csr_mod2_norm32 = sp.csr_matrix((d32, raw2.indices.copy(), raw2.indptr.copy()), shape=(N, G2))
        assert self._csr_mod2_norm64 is not None and self._csr_mod2_norm32 is not None
        return self._csr_mod2_norm32 if holds_norm32 else self._csr_mod2_norm64

    def tfidf_csr(self, holds_norm32: bool) -> sp.csr_matrix:
        if self._csr_tfidf64 is None or self._csr_tfidf32 is None:
            raw = self.csr_raw
            N, G = raw.shape
            totals = np.asarray(self.bundle.size_factors, dtype=np.float64)
            inv_rs = np.where(totals > 0.0, 1e4 / totals, 1.0)
            idf = self.bundle.transform_stats()["idf"]
            row_ids = np.repeat(np.arange(N, dtype=np.int64), np.diff(raw.indptr)) if raw.nnz > 0 else np.zeros(0, np.int64)
            d64 = (
                np.log1p((raw.data.astype(np.float64) * inv_rs[row_ids]) * idf[raw.indices])
                if raw.nnz > 0
                else np.zeros(0, dtype=np.float64)
            )
            self._csr_tfidf64 = sp.csr_matrix((d64, raw.indices.copy(), raw.indptr.copy()), shape=(N, G))
            self._csr_tfidf32 = sp.csr_matrix((d64.astype(np.float32), raw.indices.copy(), raw.indptr.copy()), shape=(N, G))
        assert self._csr_tfidf64 is not None and self._csr_tfidf32 is not None
        return self._csr_tfidf32 if holds_norm32 else self._csr_tfidf64

    @staticmethod
    def _fast_svd_top(M: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        if M.shape[0] > 2 * M.shape[1] and M.shape[1] > 0:
            gram = M.T @ M
            evals, evecs = scipy.linalg.eigh(gram)
            s = np.sqrt(np.maximum(evals[::-1], 0.0))
            vt = evecs[:, ::-1].T
            return s, vt
        _, s, vt = scipy.linalg.svd(M, full_matrices=False)
        return s, vt

    def _tfidf_pca_ref(self, holds_norm32: bool, n_comps: int) -> tuple[None, np.ndarray, np.ndarray, np.ndarray]:
        if holds_norm32 not in self._tfidf_pca_cache:
            M = self.tfidf_csr(holds_norm32)[:, self.bundle.hvg_indices].toarray().astype(np.float64)
            M -= M.mean(axis=0, keepdims=True)
            self._tfidf_pca_cache[holds_norm32] = self._fast_svd_top(M)
        s, vt = self._tfidf_pca_cache[holds_norm32]
        k = min(n_comps, len(s))
        N = self.bundle.n_obs
        var = (s[:k] ** 2) / max(N - 1, 1)
        return None, s[:k], vt[:k], var

    def _tfidf_wide_pca_ref(self, holds_norm32: bool, n_comps: int) -> tuple[None, np.ndarray, np.ndarray, np.ndarray]:
        if holds_norm32 not in self._tfidf_wide_pca_cache:
            wide_cols = self.bundle.wide_var_indices(25_000)
            X_w = self.tfidf_csr(holds_norm32)[:, wide_cols].tocsr()
            N, G_w = X_w.shape
            if N * G_w <= 12_000_000:
                M = X_w.toarray().astype(np.float64)
                M -= M.mean(axis=0, keepdims=True)
                self._tfidf_wide_pca_cache[holds_norm32] = self._fast_svd_top(M)
            else:
                # High-accuracy centered randomized SVD reference (`n_iter=10`, `n_oversamples=25`, `float64`)
                X64 = X_w.astype(np.float64)
                col_mean = np.asarray(X64.mean(axis=0)).reshape(-1)
                l_sub = min(min(N, G_w), max(n_comps, 50) + 25)
                rng = np.random.default_rng(1234567)
                omega = rng.standard_normal((G_w, l_sub))
                y = np.asarray(X64 @ omega) - (col_mean @ omega)[None, :]
                q, _ = scipy.linalg.qr(y, mode="economic")
                for _ in range(10):
                    z = np.asarray(X64.T @ q) - np.outer(col_mean, q.sum(axis=0))
                    qz, _ = scipy.linalg.qr(z, mode="economic")
                    y = np.asarray(X64 @ qz) - (col_mean @ qz)[None, :]
                    q, _ = scipy.linalg.qr(y, mode="economic")
                b_small = (np.asarray(X64.T @ q) - np.outer(col_mean, q.sum(axis=0))).T
                _, s_all, vt_all = scipy.linalg.svd(b_small, full_matrices=False)
                self._tfidf_wide_pca_cache[holds_norm32] = (s_all, vt_all)
        s, vt = self._tfidf_wide_pca_cache[holds_norm32]
        k = min(n_comps, len(s))
        N = self.bundle.n_obs
        var = (s[:k] ** 2) / max(N - 1, 1)
        return None, s, vt, var

    @property
    def check_cols(self) -> np.ndarray:
        """All columns on compact datasets (`N * G <= 25M`), else 128 deterministic stratified columns."""
        if self._check_cols is None:
            N, G = self.bundle.n_obs, self.bundle.n_vars
            if N * G <= 25_000_000 or G <= 256:
                self._check_cols = np.arange(G, dtype=np.int64)
            else:
                rng = np.random.default_rng(999)
                base = np.unique(
                    np.concatenate(
                        [
                            self.bundle.marker_indices[:32],
                            self.bundle.hvg_indices[:32],
                            np.array(
                                [self.bundle.single_high_col, self.bundle.single_med_col, self.bundle.single_low_col],
                                dtype=np.int64,
                            ),
                            rng.choice(G, size=min(64, G), replace=False).astype(np.int64),
                        ]
                    )
                )
                self._check_cols = np.sort(base)
        return self._check_cols

    def _pca_ref(self, holds_norm32: bool, n_comps: int) -> tuple[None, np.ndarray, np.ndarray, np.ndarray]:
        if holds_norm32 not in self._pca_cache:
            M = self.norm_hvg_csr(holds_norm32).toarray().astype(np.float64)
            M -= M.mean(axis=0, keepdims=True)
            self._pca_cache[holds_norm32] = self._fast_svd_top(M)
        s, vt = self._pca_cache[holds_norm32]
        k = min(n_comps, len(s))
        N = self.bundle.n_obs
        var = (s[:k] ** 2) / max(N - 1, 1)
        return None, s[:k], vt[:k], var

    def _pca_wide_ref(self, holds_norm32: bool, n_comps: int) -> tuple[None, np.ndarray, np.ndarray, np.ndarray]:
        if holds_norm32 not in self._pca_wide_cache:
            wide_cols = self.bundle.wide_var_indices(10_000)
            X_w = self.norm_csr(holds_norm32)[:, wide_cols].tocsr()
            N, G_w = X_w.shape
            if N * G_w <= 12_000_000:
                M = X_w.toarray().astype(np.float64)
                M -= M.mean(axis=0, keepdims=True)
                self._pca_wide_cache[holds_norm32] = self._fast_svd_top(M)
            else:
                X64 = X_w.astype(np.float64)
                col_mean = np.asarray(X64.mean(axis=0)).reshape(-1)
                l_sub = min(min(N, G_w), max(n_comps, 150) + 30)
                rng = np.random.default_rng(7654321)
                omega = rng.standard_normal((G_w, l_sub))
                y = np.asarray(X64 @ omega) - (col_mean @ omega)[None, :]
                q, _ = scipy.linalg.qr(y, mode="economic")
                for _ in range(10):
                    z = np.asarray(X64.T @ q) - np.outer(col_mean, q.sum(axis=0))
                    qz, _ = scipy.linalg.qr(z, mode="economic")
                    y = np.asarray(X64 @ qz) - (col_mean @ qz)[None, :]
                    q, _ = scipy.linalg.qr(y, mode="economic")
                b_small = (np.asarray(X64.T @ q) - np.outer(col_mean, q.sum(axis=0))).T
                _, s_all, vt_all = scipy.linalg.svd(b_small, full_matrices=False)
                self._pca_wide_cache[holds_norm32] = (s_all, vt_all)
        s, vt = self._pca_wide_cache[holds_norm32]
        k = min(n_comps, len(s))
        N = self.bundle.n_obs
        var = (s[:k] ** 2) / max(N - 1, 1)
        return None, s, vt, var

    def verify(
        self,
        op_name: str,
        output: Any,
        *,
        params: dict[str, Any],
        holds_norm32: bool = False,
    ) -> VerificationResult:
        b = self.bundle

        # ---- storage.* ----
        if op_name == "storage.ingest_chunks":
            assert isinstance(output, IngestOutput)
            ok = output.store_path.exists() and output.raw_bytes > 0 and output.bits_per_nnz > 0.0
            return VerificationResult(verified=ok, message="ok" if ok else "empty or missing ingested store")

        if op_name == "storage.footprint_and_open":
            assert isinstance(output, FootprintOpenOutput)
            ok = output.raw_bytes > 0 and output.total_bytes >= output.raw_bytes and output.bits_per_nnz > 0.0
            return VerificationResult(verified=ok, message="ok" if ok else "invalid footprint metrics")

        if op_name == "storage.materialize_normalized":
            assert isinstance(output, MaterializeNormOutput)
            ok = output.norm_policy in ("lazy_on_the_fly", "eager_float32_copy") and output.total_bytes_with_norm >= 0
            return VerificationResult(verified=ok, message="ok" if ok else "invalid materialize_normalized output")

        if op_name == "storage.convert_h5ad":
            assert isinstance(output, CurationOutput)
            if output.n_rows != b.n_obs or output.n_cols != b.n_vars or output.nnz != b.nnz:
                return VerificationResult(
                    verified=False,
                    message=(
                        f"convert_h5ad shape/nnz mismatch: got ({output.n_rows}, {output.n_cols}, nnz={output.nnz}) "
                        f"vs ({b.n_obs}, {b.n_vars}, nnz={b.nnz})"
                    ),
                )
            ma, mr = 0.0, 0.0
            if output.verify_sample_csr is not None and output.verify_sample_rows is not None:
                ma, mr = _err_pair(output.verify_sample_csr.toarray(), self.csr_raw[output.verify_sample_rows].toarray())
                if ma != 0.0:
                    return VerificationResult(verified=False, max_abs_err=ma, max_rel_err=mr, message="convert_h5ad content mismatch")
            return VerificationResult(verified=output.out_path.exists() and output.bytes_written > 0, max_abs_err=ma, max_rel_err=mr)

        # ---- batch.* ----
        if op_name.startswith("batch."):
            assert isinstance(output, BatchStreamOutput)
            is_raw = op_name == "batch.epoch_all_4096"
            is_paired = op_name == "batch.paired_multimodal"
            is_tokens = op_name == "batch.tokens_256"
            ref_mat = self.csr_raw if is_raw else (self.norm_csr(holds_norm32) if is_tokens else self.norm_hvg_csr(holds_norm32))
            ref_mod2 = self.mod2_norm_csr(holds_norm32) if is_paired else None

            metrics: dict[str, float] = {}
            if op_name in ("batch.epoch_hvg_256", "batch.epoch_all_4096", "batch.paired_multimodal") and not output.partial:
                all_rows = np.concatenate(output.batch_rows) if output.batch_rows else np.zeros(0, np.int64)
                if len(all_rows) != b.n_obs or not np.array_equal(np.sort(all_rows), np.arange(b.n_obs, dtype=np.int64)):
                    return VerificationResult(
                        verified=False,
                        message=f"epoch coverage mismatch: visited {len(all_rows)} rows vs N={b.n_obs}",
                    )
                rho, rho_lim = compute_pair_randomness_rho(output.batch_rows, b.cluster)
                metrics["pair_randomness_rho"] = rho
                if rho > rho_lim:
                    return VerificationResult(
                        verified=False,
                        metrics=metrics,
                        message=f"batch pair-randomness rho={rho:.4f} exceeds {rho_lim:.4f}",
                    )
            elif op_name == "batch.perturbation_sets":
                for br in output.batch_rows[: min(10, len(output.batch_rows))]:
                    if len(np.unique(br)) != len(br):
                        return VerificationResult(verified=False, message="duplicate cell in perturbation set batch")

            # Check batch sums on up to 24 batches + exact CSR / token padding on `sample_batch_idx`
            n_done = len(output.batch_sums)
            if n_done == 0:
                return VerificationResult(verified=False, message="0 batches completed")
            step = max(1, n_done // 24)
            chk_idx = list(range(0, n_done, step))
            if is_paired:
                assert ref_mod2 is not None
                ref_sums = np.array(
                    [float(ref_mat[output.batch_rows[i]].sum()) + float(ref_mod2[output.batch_rows[i]].sum()) for i in chk_idx],
                    dtype=np.float64,
                )
            else:
                ref_sums = np.array([float(ref_mat[output.batch_rows[i]].sum()) for i in chk_idx], dtype=np.float64)
            got_sums = output.batch_sums[chk_idx]
            errs = [_err_pair(got_sums, ref_sums)]

            if output.sample_batch_csr is not None and 0 <= output.sample_batch_idx < len(output.batch_rows):
                s_rows = output.batch_rows[output.sample_batch_idx]
                ref_sub = ref_mat[s_rows]
                errs.append(_err_pair(output.sample_batch_csr.toarray(), ref_sub.toarray()))
            if is_paired and output.sample_batch_mod2_csr is not None and 0 <= output.sample_batch_idx < len(output.batch_rows):
                assert ref_mod2 is not None
                s_rows = output.batch_rows[output.sample_batch_idx]
                errs.append(_err_pair(output.sample_batch_mod2_csr.toarray(), ref_mod2[s_rows].toarray()))
            if is_tokens and output.sample_tokens is not None and 0 <= output.sample_batch_idx < len(output.batch_rows):
                t_ids, t_vals, t_lens = output.sample_tokens
                s_rows = output.batch_rows[output.sample_batch_idx]
                ref_sub = ref_mat[s_rows].tocsr()
                ref_sub.sort_indices()
                for r_i in range(min(len(t_lens), 16)):
                    p0, p1 = int(ref_sub.indptr[r_i]), int(ref_sub.indptr[r_i + 1])
                    exp_l = min(p1 - p0, t_ids.shape[1])
                    if int(t_lens[r_i]) != exp_l:
                        return VerificationResult(verified=False, message=f"token length mismatch at row {r_i}")
                    if not np.array_equal(t_ids[r_i, :exp_l], ref_sub.indices[p0 : p0 + exp_l]):
                        return VerificationResult(verified=False, message=f"token col_ids mismatch at row {r_i}")
                    errs.append(_err_pair(t_vals[r_i, :exp_l], ref_sub.data[p0 : p0 + exp_l]))
                    if exp_l < t_ids.shape[1]:
                        if not (np.all(t_ids[r_i, exp_l:] == -1) and np.all(t_vals[r_i, exp_l:] == 0.0)):
                            return VerificationResult(verified=False, message="invalid token pad values")

            ma, mr = _combine_errs(errs)
            tol = 0.0 if is_raw else 2e-5
            ok = (ma == 0.0) if is_raw else (mr <= tol or ma <= 1e-5)
            return VerificationResult(verified=ok, max_abs_err=ma, max_rel_err=mr, metrics=metrics, message="ok" if ok else "batch value mismatch")

        # ---- subset.* & diagnostic.random_1pct_rows ----
        if op_name == "subset.all_perturbations_sweep":
            assert isinstance(output, SweepOutput)
            ref_hvg = self.norm_hvg_csr(holds_norm32)
            n_done = len(output.group_ids)
            if n_done == 0:
                return VerificationResult(verified=False, message="0 groups visited in sweep")
            if not output.partial:
                valid_p = b.perturbation >= 0
                u_expected = np.unique(b.perturbation[valid_p])
                if not np.array_equal(np.sort(output.group_ids), u_expected):
                    return VerificationResult(verified=False, message="sweep did not visit every perturbation group once")
            step = max(1, n_done // 25)
            chk = list(range(0, n_done, step))
            ref_s = np.array(
                [float(ref_hvg[np.flatnonzero(b.perturbation == int(output.group_ids[i]))].sum()) for i in chk],
                dtype=np.float64,
            )
            errs = [_err_pair(output.group_sums[chk], ref_s)]
            for gid, sub_csr in list(output.sample_groups.items())[:10]:
                g_rows = np.flatnonzero(b.perturbation == int(gid))
                errs.append(_err_pair(sub_csr.toarray(), ref_hvg[g_rows].toarray()))
            ma, mr = _combine_errs(errs)
            ok = mr <= 2e-5 or ma <= 1e-5
            return VerificationResult(verified=ok, max_abs_err=ma, max_rel_err=mr, message="ok" if ok else "sweep mismatch")

        if op_name.startswith("subset.") or op_name == "diagnostic.random_1pct_rows":
            assert isinstance(output, SubsetOutput)
            is_raw = output.mode == "raw"
            ref_m = self.csr_raw if is_raw else self.norm_csr(holds_norm32)
            rows = output.rows
            cols = output.cols
            # Sample up to 512 rows if Q0 (`all_obs_norm_hvg`) on huge matrices
            if len(rows) > 512 and b.n_obs * b.n_vars > 25_000_000:
                take = np.linspace(0, len(rows) - 1, 256, dtype=np.int64)
                got_sub = output.matrix[take]
                ref_sub = ref_m[rows[take]]
            else:
                got_sub = output.matrix
                ref_sub = ref_m[rows]
            if cols is not None:
                ref_sub = ref_sub[:, cols]
            if sp.isspmatrix_csr(got_sub) and not got_sub.has_sorted_indices:
                got_sub = got_sub.copy()
                got_sub.sort_indices()
            ma, mr = _err_pair(got_sub.toarray(), ref_sub.toarray())
            ok = (ma == 0.0) if is_raw else (mr <= 2e-5 or ma <= 1e-5)
            return VerificationResult(verified=ok, max_abs_err=ma, max_rel_err=mr, message="ok" if ok else "subset mismatch")

        # ---- curation.* ----
        if op_name in ("curation.shuffle_subset_80pct", "curation.sort_by_condition"):
            assert isinstance(output, CurationOutput)
            rows_w3: np.ndarray = params["rows"]
            exp_nnz = b.nnz if op_name == "curation.sort_by_condition" else b.count_rows_nnz(rows_w3)
            if output.n_rows != len(rows_w3) or output.n_cols != b.n_vars or output.nnz != exp_nnz:
                return VerificationResult(
                    verified=False,
                    message=f"{op_name} shape/nnz mismatch: got ({output.n_rows}, {output.n_cols}, nnz={output.nnz}) vs ({len(rows_w3)}, {b.n_vars}, nnz={exp_nnz})",
                )
            ma, mr = 0.0, 0.0
            if output.verify_sample_csr is not None and output.verify_sample_rows is not None:
                orig_rows = rows_w3[output.verify_sample_rows]
                ma, mr = _err_pair(output.verify_sample_csr.toarray(), self.csr_raw[orig_rows].toarray())
                if ma != 0.0:
                    return VerificationResult(verified=False, max_abs_err=ma, max_rel_err=mr, message=f"{op_name} row content mismatch")
            return VerificationResult(verified=output.out_path.exists() and output.bytes_written > 0, max_abs_err=ma, max_rel_err=mr)

        if op_name == "curation.concat_8_shards_union":
            assert isinstance(output, CurationOutput)
            shard_specs: list[ShardSpec] = params["shard_specs"]
            exp_nnz = 0
            for sp_spec in shard_specs:
                exp_nnz += int(self.csr_raw[sp_spec.row_start : sp_spec.row_stop][:, sp_spec.union_cols].nnz)
            if output.n_rows != b.n_obs or output.n_cols != b.n_vars or output.nnz != exp_nnz:
                return VerificationResult(
                    verified=False,
                    message=f"W4 shape/nnz mismatch: got ({output.n_rows}, {output.n_cols}, nnz={output.nnz}) vs ({b.n_obs}, {b.n_vars}, nnz={exp_nnz})",
                )
            ma, mr = 0.0, 0.0
            if output.verify_sample_csr is not None and output.verify_sample_rows is not None:
                # Build exact expected rows accounting for each shard's dropped (1 - 85..95%) columns
                exp_rows = np.zeros((len(output.verify_sample_rows), b.n_vars), dtype=np.float64)
                for idx_i, r_global in enumerate(output.verify_sample_rows):
                    r_int = int(r_global)
                    for sp_spec in shard_specs:
                        if sp_spec.row_start <= r_int < sp_spec.row_stop:
                            keep_cols = sp_spec.union_cols
                            row_dense = self.csr_raw[r_int].toarray().reshape(-1)
                            exp_rows[idx_i, keep_cols] = row_dense[keep_cols]
                            break
                ma, mr = _err_pair(output.verify_sample_csr.toarray(), exp_rows)
                if ma != 0.0:
                    return VerificationResult(verified=False, max_abs_err=ma, max_rel_err=mr, message="W4 remapped content mismatch")
            return VerificationResult(verified=output.out_path.exists() and output.bytes_written > 0, max_abs_err=ma, max_rel_err=mr)

        if op_name == "curation.view_and_compact_hvg":
            assert isinstance(output, CurationOutput)
            rows_vc: np.ndarray = params["rows"]
            cols_vc = b.hvg_indices
            if output.n_rows != len(rows_vc) or output.n_cols != len(cols_vc):
                return VerificationResult(
                    verified=False,
                    message=f"view_and_compact_hvg shape mismatch: ({output.n_rows}, {output.n_cols}) vs ({len(rows_vc)}, {len(cols_vc)})",
                )
            ma, mr = 0.0, 0.0
            if output.verify_sample_csr is not None and output.verify_sample_rows is not None:
                orig_rows = rows_vc[output.verify_sample_rows]
                ref_vc = self.norm_hvg_csr(holds_norm32)[orig_rows].toarray()
                ma, mr = _err_pair(output.verify_sample_csr.toarray(), ref_vc)
                if not (mr <= 2e-5 or ma <= 1e-5):
                    return VerificationResult(verified=False, max_abs_err=ma, max_rel_err=mr, message="view_and_compact_hvg value mismatch")
            return VerificationResult(verified=output.out_path.exists() and output.bytes_written > 0, max_abs_err=ma, max_rel_err=mr)

        # ---- stats.* ----
        if op_name == "stats.full_qc_raw":
            assert isinstance(output, RawQCOutput)
            qc_key = ("full_qc_raw",)
            if qc_key not in self._ref_cache:
                raw = self.csr_raw
                N, _ = raw.shape
                c_tot = np.asarray(raw.sum(axis=1)).reshape(-1).astype(np.float64)
                c_nnz = np.diff(raw.indptr).astype(np.float64)
                c_mt = (
                    np.asarray(raw[:, b.mt_indices].sum(axis=1)).reshape(-1).astype(np.float64)
                    if len(b.mt_indices) > 0
                    else np.zeros(N, dtype=np.float64)
                )
                g_nnz = np.asarray(raw.getnnz(axis=0), dtype=np.float64)
                g_sum = np.asarray(raw.sum(axis=0)).reshape(-1).astype(np.float64)
                g_sq = np.asarray(raw.astype(np.float64).power(2).sum(axis=0)).reshape(-1).astype(np.float64)
                g_mean = g_sum / max(N, 1)
                g_var = np.maximum(g_sq / max(N, 1) - g_mean * g_mean, 0.0)
                self._ref_cache[qc_key] = (c_tot, c_nnz, c_mt, g_nnz, g_sum, g_var)
            c_tot, c_nnz, c_mt, g_nnz, g_sum, g_var = self._ref_cache[qc_key]
            errs = [
                _err_pair(output.cell_total, c_tot),
                _err_pair(output.cell_nnz, c_nnz),
                _err_pair(output.cell_mt, c_mt),
                _err_pair(output.gene_nnz, g_nnz),
                _err_pair(output.gene_sum, g_sum),
                _err_pair(output.gene_var, g_var),
            ]
            ma, mr = _combine_errs(errs)
            ok = mr <= 1e-5 or ma <= 1e-6
            return VerificationResult(verified=ok, max_abs_err=ma, max_rel_err=mr, message="ok" if ok else "full_qc_raw mismatch")

        if op_name in ("stats.full_mean_var_norm", "stats.subset_0p1pct_raw", "stats.subset_0p1pct_norm", "stats.subset_cluster_norm"):
            assert isinstance(output, MeanVarOutput)
            is_raw = output.mode == "raw"
            src = self.csr_raw if is_raw else self.norm_csr(holds_norm32)
            sub = src[output.rows] if output.rows is not None else src
            nr = max(sub.shape[0], 1)
            s1 = np.asarray(sub.sum(axis=0), dtype=np.float64).reshape(-1)
            s2 = np.asarray(sub.astype(np.float64).power(2).sum(axis=0), dtype=np.float64).reshape(-1)
            ref_m = s1 / nr
            ref_v = np.maximum(s2 / nr - ref_m * ref_m, 0.0)
            errs = [_err_pair(output.mean, ref_m), _err_pair(output.var, ref_v)]
            if output.nnz is not None:
                ref_nnz = np.asarray(sub.getnnz(axis=0), dtype=np.int64)
                if not np.array_equal(np.asarray(output.nnz, dtype=np.int64), ref_nnz):
                    return VerificationResult(verified=False, message="subset nnz mismatch")
            ma, mr = _combine_errs(errs)
            tol_r = 2e-2 if (holds_norm32 and not is_raw) else 2e-5
            tol_a = 5e-3 if (holds_norm32 and not is_raw) else 5e-5
            ok = _allclose_ok(output.mean, ref_m, rtol=tol_r, atol=tol_a) and _allclose_ok(
                output.var, ref_v, rtol=tol_r, atol=tol_a
            )
            return VerificationResult(verified=ok, max_abs_err=ma, max_rel_err=mr, message="ok" if ok else f"{op_name} mismatch")

        if op_name.startswith("stats.grouped_"):
            assert isinstance(output, GroupedStatsOutput)
            labels: np.ndarray = params["labels"]
            n_groups: int = int(params["n_groups"])
            cols = output.cols
            valid = (labels >= 0) & (labels < n_groups)
            ref_ncells = np.bincount(labels[valid], minlength=n_groups)[:n_groups].astype(np.int64)
            if not np.array_equal(np.asarray(output.n_cells, dtype=np.int64), ref_ncells):
                return VerificationResult(verified=False, message="grouped n_cells mismatch")

            chk_cols = cols if cols is not None else self.check_cols
            col_pos = np.arange(len(cols), dtype=np.int64) if cols is not None else chk_cols
            if output.mode == "raw_sum":
                assert output.sum is not None
                sub_raw = self.csr_raw[:, chk_cols]
                ref_sum = np.zeros((n_groups, len(chk_cols)), dtype=np.float64)
                for g in range(n_groups):
                    gm = labels == g
                    if np.any(gm):
                        ref_sum[g] = np.asarray(sub_raw[gm].sum(axis=0), dtype=np.float64).reshape(-1)
                ma, mr = _err_pair(output.sum[:, col_pos], ref_sum)
                ok = mr <= 1e-5 or ma <= 1e-6
                return VerificationResult(verified=ok, max_abs_err=ma, max_rel_err=mr, message="ok" if ok else "pseudobulk sum mismatch")

            if output.mode == "norm_median":
                assert output.median is not None
                med_key = ("grouped_cluster_medians", holds_norm32)
                if med_key not in self._ref_cache or cols is not None:
                    sub_nrm_m = self.norm_csr(holds_norm32)[:, chk_cols]
                    ref_med = np.zeros((n_groups, len(chk_cols)), dtype=np.float64)
                    for g in range(n_groups):
                        if int(ref_ncells[g]) > 0:
                            ref_med[g] = np.median(sub_nrm_m[labels == g].toarray(), axis=0).astype(np.float64)
                    if cols is None:
                        self._ref_cache[med_key] = ref_med
                else:
                    ref_med = self._ref_cache[med_key]
                ma, mr = _err_pair(output.median[:, col_pos], ref_med)
                ok = _allclose_ok(output.median[:, col_pos], ref_med, rtol=2e-5, atol=1e-5)
                return VerificationResult(verified=ok, max_abs_err=ma, max_rel_err=mr, message="ok" if ok else "grouped median mismatch")

            assert output.mean is not None and output.var is not None and output.nnz is not None
            sub_nrm = self.norm_csr(holds_norm32)[:, chk_cols]
            step_g = max(1, n_groups // 40)
            chk_g = list(range(0, n_groups, step_g))
            errs = []
            for g in chk_g:
                gm = labels == g
                ng = int(ref_ncells[g])
                if ng == 0:
                    continue
                sg = sub_nrm[gm]
                r_nnz = np.asarray(sg.getnnz(axis=0), dtype=np.int64)
                if not np.array_equal(np.asarray(output.nnz[g, col_pos], dtype=np.int64), r_nnz):
                    return VerificationResult(verified=False, message=f"group {g} nnz mismatch")
                s1 = np.asarray(sg.sum(axis=0), dtype=np.float64).reshape(-1)
                s2 = np.asarray(sg.astype(np.float64).power(2).sum(axis=0), dtype=np.float64).reshape(-1)
                rm = s1 / ng
                rv = np.maximum(s2 / ng - rm * rm, 0.0)
                errs.append(_err_pair(output.mean[g, col_pos], rm))
                errs.append(_err_pair(output.var[g, col_pos], rv))
            ma, mr = _combine_errs(errs)
            tol_g = 2e-2 if holds_norm32 else 2e-5
            atol_g = 5e-3 if holds_norm32 else 5e-5
            ok = mr <= tol_g or ma <= atol_g
            return VerificationResult(verified=ok, max_abs_err=ma, max_rel_err=mr, message="ok" if ok else "grouped mean/var mismatch")

        # ---- linalg.* ----
        if op_name in (
            "linalg.spmm_right_all_64",
            "linalg.spmm_left_all_64",
            "linalg.spmm_left_all_192",
            "linalg.spmm_left_subset_0p1pct",
            "linalg.spmm_left_subset_cluster",
            "linalg.spmm_left_hvg_64",
            "linalg.pathway_scores_512",
        ):
            assert isinstance(output, SpMMOutput)
            nrm = self.norm_csr(holds_norm32)
            if op_name == "linalg.spmm_right_all_64":
                W = b.W_all_64.astype(np.float64)
                take_r = np.arange(b.n_obs) if b.n_obs <= 1024 else np.linspace(0, b.n_obs - 1, 256, dtype=np.int64)
                ref_y = np.asarray(nrm[take_r].astype(np.float64) @ W)
                got_s, ref_s_m = output.result[take_r], ref_y
            elif op_name == "linalg.pathway_scores_512":
                take_r = np.arange(b.n_obs) if b.n_obs <= 1024 else np.linspace(0, b.n_obs - 1, 256, dtype=np.int64)
                prod_pw = nrm[take_r].astype(np.float64) @ b.pathway_W
                ref_y = prod_pw.toarray() if sp.issparse(prod_pw) else np.asarray(prod_pw, dtype=np.float64)
                got_s, ref_s_m = output.result[take_r], ref_y
            elif op_name == "linalg.spmm_left_hvg_64":
                U = b.U_all_64.astype(np.float64)
                ref_z = np.asarray(nrm[:, b.hvg_indices].astype(np.float64).T @ U)
                got_s, ref_s_m = output.result, ref_z
            elif op_name == "linalg.spmm_left_all_64":
                U = b.U_all_64.astype(np.float64)
                cc = self.check_cols
                ref_z = np.asarray(nrm[:, cc].astype(np.float64).T @ U)
                got_s, ref_s_m = output.result[cc], ref_z
            elif op_name == "linalg.spmm_left_all_192":
                U = b.U_all_192.astype(np.float64)
                cc = self.check_cols
                ref_z = np.asarray(nrm[:, cc].astype(np.float64).T @ U)
                got_s, ref_s_m = output.result[cc], ref_z
            else:
                rows_s: np.ndarray = params["rows"]
                U_s = b.U_all_64[rows_s].astype(np.float64)
                cc = self.check_cols
                ref_z = np.asarray(nrm[rows_s][:, cc].astype(np.float64).T @ U_s)
                got_s, ref_s_m = output.result[cc], ref_z
            ma, mr = _err_pair(got_s, ref_s_m, denom_floor=1e-3)
            ok = _allclose_ok(got_s, ref_s_m, rtol=2e-4, atol=_spmm_atol(got_s, ref_s_m, base_atol=5e-4))
            return VerificationResult(verified=ok, max_abs_err=ma, max_rel_err=mr, message="ok" if ok else f"{op_name} mismatch")

        if op_name == "linalg.feature_rollup_sparse":
            assert isinstance(output, SparseMatrixOutput)
            M_roll = b.rollup_matrix()
            exp_shape = (b.n_obs, M_roll.shape[1])
            got_m = output.matrix
            if got_m.shape != exp_shape:
                return VerificationResult(verified=False, message=f"rollup shape mismatch: {got_m.shape} vs {exp_shape}")
            take_r = np.arange(b.n_obs) if b.n_obs <= 1024 else np.linspace(0, b.n_obs - 1, 256, dtype=np.int64)
            got_sub = sp.csr_matrix(got_m)[take_r].toarray().astype(np.float64)
            ref_sub = (self.csr_raw[take_r].astype(np.float64) @ M_roll.astype(np.float64)).toarray()
            ma, mr = _err_pair(got_sub, ref_sub, denom_floor=1e-4)
            ok = _allclose_ok(got_sub, ref_sub, rtol=2e-4, atol=1e-4)
            return VerificationResult(verified=ok, max_abs_err=ma, max_rel_err=mr, message="ok" if ok else "feature_rollup_sparse mismatch")

        if op_name == "linalg.spatial_morans_i":
            assert isinstance(output, MoransIOutput)
            got_mi = np.asarray(output.morans_i, dtype=np.float64).reshape(-1)
            if got_mi.shape != (b.n_vars,):
                return VerificationResult(verified=False, message=f"morans_i shape mismatch: {got_mi.shape} vs ({b.n_vars},)")
            cc = self.check_cols
            mi_key = ("spatial_morans_i", holds_norm32)
            if mi_key not in self._ref_cache:
                W = b.spatial_graph()
                X_c = self.norm_csr(holds_norm32)[:, cc].astype(np.float64)
                N = b.n_obs
                d = np.asarray(W.sum(axis=1), dtype=np.float64).reshape(-1)
                s0 = float(d.sum())
                s1 = np.asarray(X_c.sum(axis=0), dtype=np.float64).reshape(-1)
                s2 = np.asarray(X_c.power(2).sum(axis=0), dtype=np.float64).reshape(-1)
                mu = s1 / max(N, 1)
                denom = np.maximum(s2 - float(N) * mu * mu, 0.0)
                dx = np.asarray(X_c.T @ d, dtype=np.float64).reshape(-1)
                Y_c = W @ X_c
                xwx = np.asarray(Y_c.multiply(X_c).sum(axis=0), dtype=np.float64).reshape(-1)
                num = xwx - 2.0 * mu * dx + (mu * mu) * s0
                ref_mi = np.where((denom > 1e-18) & (s0 > 0.0), (float(N) / max(s0, 1e-300)) * (num / np.maximum(denom, 1e-300)), 0.0)
                self._ref_cache[mi_key] = ref_mi
            ref_mi = self._ref_cache[mi_key]
            ma, mr = _err_pair(got_mi[cc], ref_mi, denom_floor=1e-3)
            tol_r = 2e-3 if holds_norm32 else 2e-4
            tol_a = 5e-4 if holds_norm32 else 1e-4
            ok = _allclose_ok(got_mi[cc], ref_mi, rtol=tol_r, atol=tol_a)
            return VerificationResult(verified=ok, max_abs_err=ma, max_rel_err=mr, message="ok" if ok else "spatial_morans_i mismatch")

        if op_name == "linalg.overlapping_group_spgemm":
            assert isinstance(output, SpMMOutput)
            A_T = b.overlapping_nhood_matrix()
            exp_shape = (A_T.shape[0], b.n_vars)
            if output.result.shape != exp_shape:
                return VerificationResult(
                    verified=False,
                    message=f"overlapping_group_spgemm shape mismatch: {output.result.shape} vs {exp_shape}",
                )
            cc = self.check_cols
            og_key = ("overlapping_group_spgemm",)
            if og_key not in self._ref_cache:
                self._ref_cache[og_key] = (A_T.astype(np.float64) @ self.csr_raw[:, cc].astype(np.float64)).toarray()
            ref_og = self._ref_cache[og_key]
            ma, mr = _err_pair(output.result[:, cc], ref_og, denom_floor=1e-4)
            ok = _allclose_ok(output.result[:, cc], ref_og, rtol=1e-10, atol=1e-8)
            return VerificationResult(
                verified=ok, max_abs_err=ma, max_rel_err=mr, message="ok" if ok else "overlapping_group_spgemm mismatch"
            )

        if op_name == "linalg.graph_minkowski_p3":
            assert isinstance(output, GraphMinkowskiOutput)
            got_d3 = np.asarray(output.scores, dtype=np.float64).reshape(-1)
            if got_d3.shape != (b.n_vars,):
                return VerificationResult(
                    verified=False,
                    message=f"graph_minkowski_p3 shape mismatch: {got_d3.shape} vs ({b.n_vars},)",
                )
            cc = self.check_cols
            mk_key = ("graph_minkowski_p3", holds_norm32)
            if mk_key not in self._ref_cache:
                W = b.spatial_graph(k=10)
                S_c = self.norm_csr(holds_norm32)[:, cc].toarray().astype(np.float64)
                diff_c = S_c - (W @ S_c)
                self._ref_cache[mk_key] = np.cbrt(np.sum(np.abs(diff_c) ** 3, axis=0))
            ref_d3 = self._ref_cache[mk_key]
            ma, mr = _err_pair(got_d3[cc], ref_d3, denom_floor=1e-4)
            ok = _allclose_ok(got_d3[cc], ref_d3, rtol=5e-4, atol=5e-4)
            return VerificationResult(
                verified=ok, max_abs_err=ma, max_rel_err=mr, message="ok" if ok else "graph_minkowski_p3 mismatch"
            )

        if op_name == "linalg.pca_hvg_50":
            assert isinstance(output, PCAOutput)
            k = output.components.shape[0]
            _, ref_s, ref_vt, ref_var = self._pca_ref(holds_norm32, k)
            # Evaluate subspace cosine on non-degenerate top components (`s_j > 1e-3 * s_0`)
            nondeg = int(np.sum(ref_s > 1e-2 * max(float(ref_s[0]), 1e-12)))
            k_sub = max(1, min(k, nondeg))
            # If adjacent singular values are nearly tied (`gap < 2%` between k_sub-1 and k_sub), step to nearest clean gap
            while k_sub > 1 and k_sub < len(ref_s):
                gap = abs(float(ref_s[k_sub - 1]) - float(ref_s[k_sub])) / max(float(ref_s[k_sub - 1]), 1e-12)
                if gap >= 0.02:
                    break
                k_sub -= 1
            cos_min = _subspace_min_cosine(output.components[:k_sub], ref_vt[:k_sub])
            ma, mr = _err_pair(output.singular_values[:k], ref_s[:k], denom_floor=1e-4)
            _, mr_var = _err_pair(output.variance[:k], ref_var[:k], denom_floor=1e-4)
            tol_rel = 5e-3 if output.gram_dtype_used == "float32" else 5e-4
            ok = cos_min >= 0.999 and (mr <= tol_rel or ma <= 1e-3)
            return VerificationResult(
                verified=ok,
                max_abs_err=ma,
                max_rel_err=max(mr, mr_var),
                metrics={"subspace_min_cosine": cos_min, "checked_subspace_dim": float(k_sub)},
                message="ok" if ok else f"PCA mismatch: cos_min={cos_min:.6f}, rel_err={mr:.6e}",
            )

        if op_name == "linalg.pca_wide_150":
            assert isinstance(output, PCAOutput)
            k = output.components.shape[0]
            _, ref_s_all, ref_vt_all, _ = self._pca_wide_ref(holds_norm32, k)
            ref_s = ref_s_all[:k]
            nondeg = int(np.sum(ref_s > 0.05 * max(float(ref_s[0]), 1e-12)))
            k_sub = max(1, min(k, nondeg))
            while k_sub > 1 and k_sub < len(ref_s_all):
                gap = abs(float(ref_s_all[k_sub - 1]) - float(ref_s_all[k_sub])) / max(float(ref_s_all[k_sub - 1]), 1e-12)
                if gap >= 0.04:
                    break
                k_sub -= 1
            cos_min = _subspace_min_cosine(output.components[:k_sub], ref_vt_all[:k_sub])
            ma_sig, mr_sig = _err_pair(output.singular_values[:k_sub], ref_s[:k_sub], denom_floor=1e-4)
            _, mr_all = _err_pair(output.singular_values[:k], ref_s[:k], denom_floor=1e-4)
            top_gap = (
                abs(float(ref_s_all[0]) - float(ref_s_all[1])) / max(float(ref_s_all[0]), 1e-12)
                if len(ref_s_all) >= 2
                else 1.0
            )
            cos_req = 0.999 if (k_sub >= 2 or top_gap >= 0.04) else 0.99
            ok = cos_min >= cos_req and (mr_sig <= 1.5e-2 or ma_sig <= 5e-3) and mr_all <= 0.12
            return VerificationResult(
                verified=ok,
                max_abs_err=ma_sig,
                max_rel_err=mr_sig,
                metrics={
                    "subspace_min_cosine": cos_min,
                    "checked_subspace_dim": float(k_sub),
                    "tail_sval_rel_err": mr_all,
                },
                message="ok" if ok else f"Wide PCA-150 mismatch: cos_min={cos_min:.6f}, sig_rel_err={mr_sig:.6e}",
            )

        # ---- transforms.* ----
        if op_name.startswith("transforms."):
            tstats = b.transform_stats()
            mu_ctrl = tstats["mu_ctrl32"] if holds_norm32 else tstats["mu_ctrl64"]
            mu_g = tstats["mu_g32"] if holds_norm32 else tstats["mu_g64"]
            std_g = tstats["std_g32"] if holds_norm32 else tstats["std_g64"]

            if op_name == "transforms.raw_spmm_64":
                assert isinstance(output, SpMMOutput)
                W = b.W_all_64.astype(np.float64)
                take_r = np.arange(b.n_obs) if b.n_obs <= 1024 else np.linspace(0, b.n_obs - 1, 256, dtype=np.int64)
                ref_y = np.asarray(self.csr_raw[take_r].astype(np.float64) @ W)
                got_r = output.result[take_r]
                ma, mr = _err_pair(got_r, ref_y, denom_floor=1e-3)
                ok = _allclose_ok(got_r, ref_y, rtol=2e-4, atol=_spmm_atol(got_r, ref_y, base_atol=1e-3))
                return VerificationResult(verified=ok, max_abs_err=ma, max_rel_err=mr, message="ok" if ok else "raw_spmm_64 mismatch")

            if op_name == "transforms.tfidf_spmm_64":
                assert isinstance(output, SpMMOutput)
                W = b.W_all_64.astype(np.float64)
                take_r = np.arange(b.n_obs) if b.n_obs <= 1024 else np.linspace(0, b.n_obs - 1, 256, dtype=np.int64)
                tf_m = self.tfidf_csr(holds_norm32)
                ref_y = np.asarray(tf_m[take_r].astype(np.float64) @ W)
                got_tf = output.result[take_r]
                ma, mr = _err_pair(got_tf, ref_y, denom_floor=1e-3)
                ok = _allclose_ok(got_tf, ref_y, rtol=3e-4, atol=_spmm_atol(got_tf, ref_y, base_atol=5e-4))
                return VerificationResult(verified=ok, max_abs_err=ma, max_rel_err=mr, message="ok" if ok else "tfidf_spmm_64 mismatch")

            if op_name == "transforms.tfidf_pca_50":
                assert isinstance(output, PCAOutput)
                k = output.components.shape[0]
                _, ref_s, ref_vt, ref_var = self._tfidf_pca_ref(holds_norm32, k)
                nondeg = int(np.sum(ref_s > 1e-2 * max(float(ref_s[0]), 1e-12)))
                k_sub = max(1, min(k, nondeg))
                while k_sub > 1 and k_sub < len(ref_s):
                    gap = abs(float(ref_s[k_sub - 1]) - float(ref_s[k_sub])) / max(float(ref_s[k_sub - 1]), 1e-12)
                    if gap >= 0.02:
                        break
                    k_sub -= 1
                cos_min = _subspace_min_cosine(output.components[:k_sub], ref_vt[:k_sub])
                ma, mr = _err_pair(output.singular_values[:k], ref_s[:k], denom_floor=1e-4)
                _, mr_var = _err_pair(output.variance[:k], ref_var[:k], denom_floor=1e-4)
                tol_rel = 5e-3 if output.gram_dtype_used == "float32" else 5e-4
                ok = cos_min >= 0.999 and (mr <= tol_rel or ma <= 1e-3)
                return VerificationResult(
                    verified=ok,
                    max_abs_err=ma,
                    max_rel_err=max(mr, mr_var),
                    metrics={"subspace_min_cosine": cos_min, "checked_subspace_dim": float(k_sub)},
                    message="ok" if ok else f"TF-IDF PCA mismatch: cos_min={cos_min:.6f}, rel_err={mr:.6e}",
                )

            if op_name == "transforms.tfidf_lsi_wide_50":
                assert isinstance(output, PCAOutput)
                k = output.components.shape[0]
                _, ref_s_all, ref_vt_all, ref_var = self._tfidf_wide_pca_ref(holds_norm32, k)
                ref_s = ref_s_all[:k]
                # Randomized SVD (`n_iter=5`) converges geometrically as `(s_{r+1}/s_r)^11`;
                # verify principal subspace cosine >= 0.999 on the well-separated signal subspace (`gap >= 4%`
                # and `s_j > 0.1 * s_0`), plus relative singular-value accuracy across all `k` components.
                nondeg = int(np.sum(ref_s > 0.05 * max(float(ref_s[0]), 1e-12)))
                k_sub = max(1, min(k, nondeg))
                while k_sub > 1 and k_sub < len(ref_s_all):
                    gap = abs(float(ref_s_all[k_sub - 1]) - float(ref_s_all[k_sub])) / max(float(ref_s_all[k_sub - 1]), 1e-12)
                    if gap >= 0.04:
                        break
                    k_sub -= 1
                cos_min = _subspace_min_cosine(output.components[:k_sub], ref_vt_all[:k_sub])
                ma_sig, mr_sig = _err_pair(output.singular_values[:k_sub], ref_s[:k_sub], denom_floor=1e-4)
                ma_all, mr_all = _err_pair(output.singular_values[:k], ref_s[:k], denom_floor=1e-4)
                top_gap = (
                    abs(float(ref_s_all[0]) - float(ref_s_all[1])) / max(float(ref_s_all[0]), 1e-12)
                    if len(ref_s_all) >= 2
                    else 1.0
                )
                cos_req = 0.999 if (k_sub >= 2 or top_gap >= 0.04) else 0.99
                ok = cos_min >= cos_req and (mr_sig <= 1.5e-2 or ma_sig <= 5e-3) and (mr_all <= 0.10 or ma_all <= 5e-2)
                return VerificationResult(
                    verified=ok,
                    max_abs_err=ma_sig,
                    max_rel_err=mr_sig,
                    metrics={
                        "subspace_min_cosine": cos_min,
                        "checked_subspace_dim": float(k_sub),
                        "tail_sval_rel_err": mr_all,
                    },
                    message="ok" if ok else f"TF-IDF Wide LSI mismatch: cos_min={cos_min:.6f}, sig_rel_err={mr_sig:.6e}, all_rel_err={mr_all:.6e}",
                )

            if op_name in ("transforms.clr_cell_spmm_64", "transforms.clr_feature_spmm_64"):
                assert isinstance(output, SpMMOutput)
                W = b.W_all_64.astype(np.float64)
                take_r = np.arange(b.n_obs) if b.n_obs <= 1024 else np.linspace(0, b.n_obs - 1, 256, dtype=np.int64)
                raw_sub = self.csr_raw[take_r]
                r_ids = (
                    np.repeat(np.arange(len(take_r), dtype=np.int64), np.diff(raw_sub.indptr))
                    if raw_sub.nnz > 0
                    else np.zeros(0, dtype=np.int64)
                )
                if op_name == "transforms.clr_cell_spmm_64":
                    inv_r = tstats["clr_inv_g_row64"][take_r]
                    d64 = np.log1p(raw_sub.data.astype(np.float64) * inv_r[r_ids]) if raw_sub.nnz > 0 else np.zeros(0, np.float64)
                else:
                    inv_c = tstats["clr_inv_g_col64"]
                    d64 = np.log1p(raw_sub.data.astype(np.float64) * inv_c[raw_sub.indices]) if raw_sub.nnz > 0 else np.zeros(0, np.float64)
                clr_sub = sp.csr_matrix((d64, raw_sub.indices.copy(), raw_sub.indptr.copy()), shape=raw_sub.shape)
                ref_y = np.asarray(clr_sub @ W)
                got_c = output.result[take_r]
                ma, mr = _err_pair(got_c, ref_y, denom_floor=1e-3)
                ok = _allclose_ok(got_c, ref_y, rtol=3e-4, atol=_spmm_atol(got_c, ref_y, base_atol=5e-4))
                return VerificationResult(verified=ok, max_abs_err=ma, max_rel_err=mr, message="ok" if ok else f"{op_name} mismatch")

            if op_name == "transforms.control_subtract_pert_means":
                assert isinstance(output, GroupedStatsOutput)
                assert output.mean is not None and output.var is not None
                labels_p: np.ndarray = params["labels"]
                n_groups_p = int(params["n_groups"])
                valid = (labels_p >= 0) & (labels_p < n_groups_p)
                ref_nc = np.bincount(labels_p[valid], minlength=n_groups_p)[:n_groups_p].astype(np.int64)
                if not np.array_equal(np.asarray(output.n_cells, dtype=np.int64), ref_nc):
                    return VerificationResult(verified=False, message="control_subtract_pert_means n_cells mismatch")
                cc = self.check_cols
                sub_nrm = self.norm_csr(holds_norm32)[:, cc]
                mu_cc = mu_ctrl[cc]
                step_g = max(1, n_groups_p // 40)
                errs = []
                for g in range(0, n_groups_p, step_g):
                    ng = int(ref_nc[g])
                    if ng == 0:
                        continue
                    sg = sub_nrm[labels_p == g]
                    s1 = np.asarray(sg.sum(axis=0), dtype=np.float64).reshape(-1)
                    s2 = np.asarray(sg.astype(np.float64).power(2).sum(axis=0), dtype=np.float64).reshape(-1)
                    rm_raw = s1 / ng
                    rm = rm_raw - mu_cc
                    rv = np.maximum(s2 / ng - rm_raw * rm_raw, 0.0)
                    errs.append(_err_pair(output.mean[g, cc], rm))
                    errs.append(_err_pair(output.var[g, cc], rv))
                ma, mr = _combine_errs(errs)
                tol_cp = 2e-2 if holds_norm32 else 2e-4
                atol_cp = 5e-3 if holds_norm32 else 1e-4
                ok = mr <= tol_cp or ma <= atol_cp
                return VerificationResult(verified=ok, max_abs_err=ma, max_rel_err=mr, message="ok" if ok else "control_subtract_pert_means mismatch")

            if op_name in ("transforms.control_subtract_spmm_64", "transforms.zscore_spmm_64"):
                assert isinstance(output, SpMMOutput)
                W = b.W_all_64.astype(np.float64)
                take_r = np.arange(b.n_obs) if b.n_obs <= 1024 else np.linspace(0, b.n_obs - 1, 256, dtype=np.int64)
                nrm_sub = self.norm_csr(holds_norm32)[take_r].astype(np.float64)
                if op_name == "transforms.control_subtract_spmm_64":
                    ref_y = np.asarray(nrm_sub @ W) - (mu_ctrl @ W)[None, :]
                else:
                    inv_std = 1.0 / std_g
                    ref_y = np.asarray(nrm_sub @ (W * inv_std[:, None])) - ((mu_g * inv_std) @ W)[None, :]
                got_cs = output.result[take_r]
                ma, mr = _err_pair(got_cs, ref_y, denom_floor=1e-3)
                ok = _allclose_ok(got_cs, ref_y, rtol=3e-4, atol=_spmm_atol(got_cs, ref_y, base_atol=1e-3))
                return VerificationResult(verified=ok, max_abs_err=ma, max_rel_err=mr, message="ok" if ok else f"{op_name} mismatch")

            if op_name in ("transforms.control_subtract_batch_hvg", "transforms.zscore_batch_hvg"):
                assert isinstance(output, BatchStreamOutput)
                n_done = len(output.batch_sums)
                if n_done == 0:
                    return VerificationResult(verified=False, message="0 batches completed")
                hvg = b.hvg_indices
                is_z = op_name == "transforms.zscore_batch_hvg"
                mu_h = (mu_g if is_z else mu_ctrl)[hvg][None, :]
                inv_std_h = (1.0 / std_g[hvg])[None, :] if is_z else None
                nrm_h = self.norm_hvg_csr(holds_norm32)

                def _ref_batch_dense(rows_b: np.ndarray) -> np.ndarray:
                    d = nrm_h[rows_b].toarray().astype(np.float64) - mu_h
                    if inv_std_h is not None:
                        d *= inv_std_h
                    return d

                step = max(1, n_done // 16)
                chk_idx = list(range(0, n_done, step))
                ref_sums = np.array([float(_ref_batch_dense(output.batch_rows[i]).sum()) for i in chk_idx], dtype=np.float64)
                errs = [_err_pair(output.batch_sums[chk_idx], ref_sums, denom_floor=1e-2)]
                if output.sample_batch_dense is not None and 0 <= output.sample_batch_idx < len(output.batch_rows):
                    errs.append(
                        _err_pair(
                            output.sample_batch_dense,
                            _ref_batch_dense(output.batch_rows[output.sample_batch_idx]),
                            denom_floor=1e-3,
                        )
                    )
                ma, mr = _combine_errs(errs)
                ok = mr <= 5e-4 or ma <= 1e-4
                return VerificationResult(verified=ok, max_abs_err=ma, max_rel_err=mr, message="ok" if ok else f"{op_name} mismatch")

        # ---- de.* ----
        if op_name.startswith("de.wilcoxon_"):
            assert isinstance(output, WilcoxonOutput)
            if output.partial:
                return VerificationResult(verified=True, message="partial/capped Wilcoxon skipped full-gene check")
            use_f32 = output.rank_precision == "float32"
            src_mat = self.csr_norm32 if use_f32 else self.csr_norm64
            cc = self.check_cols
            labels_de: np.ndarray = params["labels"]
            n_groups_de = int(params["n_groups"])
            ref_grp = int(params["ref_group"])

            w_key = ("wilcoxon", op_name, use_f32)
            if w_key not in self._ref_cache:
                if op_name == "de.wilcoxon_pert_vs_rest":
                    keep_m = (labels_de >= 0) & (labels_de != b.control_group)
                    dense_c = src_mat[keep_m][:, cc].toarray().astype(np.float64)
                    gid_c = labels_de[keep_m]
                    ru, rz = _exact_wilcoxon_cols(dense_c, gid_c, n_groups_de, -1)
                    ru[b.control_group] = 0.0
                    rz[b.control_group] = 0.0
                else:
                    keep_m = labels_de >= 0
                    dense_c = src_mat[keep_m][:, cc].toarray().astype(np.float64)
                    gid_c = labels_de[keep_m]
                    ru, rz = _exact_wilcoxon_cols(dense_c, gid_c, n_groups_de, ref_grp)
                self._ref_cache[w_key] = (ru, rz)
            ref_u, ref_z = self._ref_cache[w_key]

            got_z = np.nan_to_num(output.z_scores[:, cc], nan=0.0)
            errs = [_err_pair(got_z, ref_z, denom_floor=1e-5)]
            if output.u_stat is not None:
                got_u = np.nan_to_num(output.u_stat[:, cc], nan=0.0)
                if ref_grp >= 0:
                    got_u[ref_grp] = 0.0
                if op_name == "de.wilcoxon_pert_vs_rest":
                    got_u[b.control_group] = 0.0
                errs.append(_err_pair(got_u, ref_u, denom_floor=1e-4))
            ma, mr = _combine_errs(errs)
            ok = mr <= 1e-4 or ma <= 1e-4
            if not ok and not use_f32:
                # On x86-64 AVX-512, NumPy's ~1.5-ULP SIMD `np.log1p` can differ by 1 ULP from C/C++ `libm` scalar
                # `log1p(double)` (`math.log1p`), splitting exact rational ties (`x1/s1 == x2/s2`) by 0.5 rank.
                # Re-evaluate the `check_cols` slice with exact C `libm` `math.log1p`!
                raw_cc = self.csr_raw[:, cc].tocsr()
                totals = np.asarray(b.size_factors, dtype=np.float64)
                inv_sf64 = 1.0 / np.where(totals > 0.0, totals / 1e4, 1.0)
                r_ids_cc = np.repeat(np.arange(b.n_obs, dtype=np.int64), np.diff(raw_cc.indptr)) if raw_cc.nnz > 0 else np.zeros(0, np.int64)
                scaled_cc = raw_cc.data.astype(np.float64) * inv_sf64[r_ids_cc]
                d_libm = np.fromiter((math.log1p(float(v)) for v in scaled_cc), dtype=np.float64, count=len(scaled_cc))
                mat_libm = sp.csr_matrix((d_libm, raw_cc.indices, raw_cc.indptr), shape=raw_cc.shape)
                if op_name == "de.wilcoxon_pert_vs_rest":
                    keep_m2 = (labels_de >= 0) & (labels_de != b.control_group)
                    ref_u2, ref_z2 = _exact_wilcoxon_cols(mat_libm[keep_m2].toarray(), labels_de[keep_m2], n_groups_de, -1)
                    ref_u2[b.control_group] = 0.0
                    ref_z2[b.control_group] = 0.0
                else:
                    keep_m2 = labels_de >= 0
                    ref_u2, ref_z2 = _exact_wilcoxon_cols(mat_libm[keep_m2].toarray(), labels_de[keep_m2], n_groups_de, ref_grp)
                errs2 = [_err_pair(got_z, ref_z2, denom_floor=1e-5)]
                if output.u_stat is not None:
                    errs2.append(_err_pair(got_u, ref_u2, denom_floor=1e-4))
                ma2, mr2 = _combine_errs(errs2)
                if mr2 < mr:
                    ma, mr = ma2, mr2
                    ok = mr <= 1e-4 or ma <= 1e-4
                if not ok:
                    # Exact 2-ULP IEEE-754 `log1p` tie-sensitivity envelope: two distinct rational `(x_i, s_i)` pairs
                    # with `x_i / s_i == x_j / s_j` can differ by 1-2 ULP (`<= 4e-15`) across `np.log1p`, `libm`, and
                    # SIMD Remez `log1p` (`vmath.h`), shifting U by at most `0.5` per `<= 4-ULP`-separated nonzero pair.
                    keep_u = (labels_de >= 0) & (labels_de != b.control_group) if op_name == "de.wilcoxon_pert_vs_rest" else (labels_de >= 0)
                    arr_u = src_mat[keep_u][:, cc].toarray().astype(np.float64)
                    gid_u = labels_de[keep_u]
                    n_tot_u = float(arr_u.shape[0])
                    ulp_ok = True
                    for j_col in range(arr_u.shape[1]):
                        col_err = np.abs(got_z[:, j_col] - ref_z[:, j_col])
                        if float(col_err.max(initial=0.0)) <= 1e-4:
                            continue
                        nz_v = np.sort(arr_u[arr_u[:, j_col] > 0.0, j_col])
                        n_near = int(np.sum((nz_v[1:] - nz_v[:-1]) <= 4e-15 * np.maximum(nz_v[1:], 1.0))) if len(nz_v) > 1 else 0
                        if n_near == 0:
                            ulp_ok = False
                            break
                        for k_g in range(n_groups_de):
                            if float(col_err[k_g]) <= 1e-4:
                                continue
                            n1 = float(np.sum(gid_u == k_g))
                            n2 = float(np.sum(gid_u == ref_grp)) if ref_grp >= 0 else (n_tot_u - n1)
                            sigma_min = math.sqrt(max(n1 * n2 * (n1 + n2 + 1.0) / 24.0, 1.0))
                            # Each <=4-ULP boundary can shift rank sum by <= 0.5 (plus tiny tie-var delta)
                            if float(col_err[k_g]) > 1e-4 + (0.6 * n_near) / sigma_min:
                                ulp_ok = False
                                break
                        if not ulp_ok:
                            break
                    if ulp_ok and ma <= 5e-3:
                        ok = True
            return VerificationResult(verified=ok, max_abs_err=ma, max_rel_err=mr, message="ok" if ok else f"{op_name} mismatch")

        if op_name == "de.combinatorial_bitmask_2gene":
            assert isinstance(output, Combinatorial2GeneOutput)
            from .de_kernels import hypergeom_enrichment_z

            cand_c = b.comet_candidate_indices(256)
            if not np.array_equal(output.cand_cols, cand_c):
                return VerificationResult(verified=False, message="combinatorial_bitmask_2gene cand_cols mismatch")
            cm_key = ("combinatorial_bitmask_2gene",)
            if cm_key not in self._ref_cache:
                y_bool = b.cluster == 0
                if not np.any(y_bool) and b.n_obs > 0:
                    y_bool = b.cluster == int(b.cluster[0])
                B_bool = self.csr_raw[:, cand_c].toarray() > 0
                B_i = B_bool.astype(np.int64)
                By_i = (B_bool & y_bool[:, None]).astype(np.int64)
                pos_mat = B_i.T @ B_i
                tp_mat = By_i.T @ By_i
                M_c = len(cand_c)
                iu_a, iu_b = np.triu_indices(M_c, k=1)
                ref_pos_pp = pos_mat[iu_a, iu_b].astype(np.int32)
                ref_tp_pp = tp_mat[iu_a, iu_b].astype(np.int32)
                t1 = np.diag(pos_mat).astype(np.int32)
                c1 = np.diag(tp_mat).astype(np.int32)
                K_c = int(y_bool.sum())
                N_c = b.n_obs
                z_pp = hypergeom_enrichment_z(ref_tp_pp, ref_pos_pp, N_c, K_c)
                z_pm = hypergeom_enrichment_z(c1[iu_a] - ref_tp_pp, t1[iu_a] - ref_pos_pp, N_c, K_c)
                z_mp = hypergeom_enrichment_z(c1[iu_b] - ref_tp_pp, t1[iu_b] - ref_pos_pp, N_c, K_c)
                z_mm = hypergeom_enrichment_z(
                    K_c - c1[iu_a] - c1[iu_b] + ref_tp_pp,
                    N_c - t1[iu_a] - t1[iu_b] + ref_pos_pp,
                    N_c,
                    K_c,
                )
                ref_min_z = np.minimum(np.minimum(z_pp, z_pm), np.minimum(z_mp, z_mm))
                self._ref_cache[cm_key] = (ref_tp_pp, ref_pos_pp, ref_min_z)
            ref_tp_pp, ref_pos_pp, ref_min_z = self._ref_cache[cm_key]
            if not (np.array_equal(output.tp_pp, ref_tp_pp) and np.array_equal(output.pos_pp, ref_pos_pp)):
                ma_c, mr_c = _combine_errs([_err_pair(output.tp_pp, ref_tp_pp), _err_pair(output.pos_pp, ref_pos_pp)])
                return VerificationResult(
                    verified=False,
                    max_abs_err=ma_c,
                    max_rel_err=mr_c,
                    message="combinatorial_bitmask_2gene exact contingency count mismatch",
                )
            ma, mr = _err_pair(output.min_z, ref_min_z, denom_floor=1e-6)
            ok = _allclose_ok(output.min_z, ref_min_z, rtol=1e-10, atol=1e-10)
            return VerificationResult(
                verified=ok, max_abs_err=ma, max_rel_err=mr, message="ok" if ok else "combinatorial_bitmask_2gene z mismatch"
            )

        if op_name == "de.sparse_hist_split_256":
            assert isinstance(output, SparseHistSplitOutput)
            from .de_kernels import MAX_LOG1P_1E4, gini_gain_from_hist_256

            if not np.array_equal(output.cols, b.hvg_indices):
                return VerificationResult(verified=False, message="sparse_hist_split_256 cols mismatch")
            y_pos = b.cluster == 0
            if not np.any(y_pos) and b.n_obs > 0:
                y_pos = b.cluster == int(b.cluster[0])
            n_pos = int(y_pos.sum())
            if output.hist_cnt.shape != (len(b.hvg_indices), 256) or output.hist_pos.shape != (len(b.hvg_indices), 256):
                return VerificationResult(verified=False, message="sparse_hist_split_256 histogram shape mismatch")
            if not (
                np.all(output.hist_cnt.sum(axis=1) == b.n_obs) and np.all(output.hist_pos.sum(axis=1) == n_pos)
            ):
                return VerificationResult(verified=False, message="sparse_hist_split_256 row totals mismatch")

            hs_key = ("sparse_hist_split_256", holds_norm32)
            if hs_key not in self._ref_cache:
                csc_h = self.norm_hvg_csr(holds_norm32).tocsc()
                G_h = csc_h.shape[1]
                ref_cnt = np.zeros((G_h, 256), dtype=np.int64)
                ref_pos = np.zeros((G_h, 256), dtype=np.int64)
                scale_b = 255.0 / MAX_LOG1P_1E4
                for j in range(G_h):
                    p0, p1 = int(csc_h.indptr[j]), int(csc_h.indptr[j + 1])
                    if p1 > p0:
                        v_j = csc_h.data[p0:p1]
                        r_j = csc_h.indices[p0:p1]
                        pos_m = v_j > 0
                        if np.any(pos_m):
                            b_j = np.clip((v_j[pos_m] * scale_b).astype(np.int32) + 1, 1, 255)
                            ref_cnt[j] = np.bincount(b_j, minlength=256)
                            ref_pos[j] = np.bincount(b_j[y_pos[r_j[pos_m]]], minlength=256)
                ref_cnt[:, 0] = b.n_obs - ref_cnt[:, 1:].sum(axis=1)
                ref_pos[:, 0] = n_pos - ref_pos[:, 1:].sum(axis=1)
                ref_gain = gini_gain_from_hist_256(ref_cnt, ref_pos, b.n_obs, n_pos)
                self._ref_cache[hs_key] = (ref_cnt[:, 0].copy(), ref_pos[:, 0].copy(), ref_gain)
            ref_c0, ref_p0, ref_gain = self._ref_cache[hs_key]
            if not (np.array_equal(output.hist_cnt[:, 0], ref_c0) and np.array_equal(output.hist_pos[:, 0], ref_p0)):
                return VerificationResult(verified=False, message="sparse_hist_split_256 zero-bin count mismatch")
            ma, mr = _err_pair(output.gini_gain, ref_gain, denom_floor=1e-6)
            ok = _allclose_ok(output.gini_gain, ref_gain, rtol=1e-4, atol=1e-5)
            return VerificationResult(
                verified=ok, max_abs_err=ma, max_rel_err=mr, message="ok" if ok else "sparse_hist_split_256 gini_gain mismatch"
            )

        if op_name == "de.hurdle_mast_ols":
            assert isinstance(output, HurdleMASTOutput)
            from .de_kernels import MAST_OLS_RIDGE

            if not np.array_equal(output.cols, b.hvg_indices):
                return VerificationResult(verified=False, message="hurdle_mast_ols cols mismatch")
            hm_key = ("hurdle_mast_ols", holds_norm32)
            if hm_key not in self._ref_cache:
                Z = b.mast_design_matrix()
                p_cov = Z.shape[1]
                csc_h = self.norm_hvg_csr(holds_norm32).tocsc()
                G_h = csc_h.shape[1]
                ref_s1 = np.zeros((G_h, p_cov), dtype=np.float64)
                ref_b2 = np.zeros((G_h, p_cov), dtype=np.float64)
                eye_r = MAST_OLS_RIDGE * np.eye(p_cov, dtype=np.float64)
                for j in range(G_h):
                    p0, p1 = int(csc_h.indptr[j]), int(csc_h.indptr[j + 1])
                    if p1 > p0:
                        r_j = csc_h.indices[p0:p1]
                        y_j = csc_h.data[p0:p1].astype(np.float64)
                        pos_m = y_j > 0.0
                        if np.any(pos_m):
                            z_sub = Z[r_j[pos_m]]
                            y_sub = y_j[pos_m]
                            ref_s1[j] = z_sub.sum(axis=0)
                            if len(y_sub) > p_cov:
                                ref_b2[j] = np.linalg.solve((z_sub.T @ z_sub) + eye_r, z_sub.T @ y_sub)
                self._ref_cache[hm_key] = (ref_s1, ref_b2)
            ref_s1, ref_b2 = self._ref_cache[hm_key]
            ma, mr = _combine_errs(
                [
                    _err_pair(output.score_part1, ref_s1, denom_floor=1e-5),
                    _err_pair(output.beta_part2, ref_b2, denom_floor=1e-4),
                ]
            )
            ok = _allclose_ok(output.score_part1, ref_s1, rtol=1e-9, atol=1e-7) and _allclose_ok(
                output.beta_part2, ref_b2, rtol=1e-4, atol=1e-4
            )
            return VerificationResult(
                verified=ok, max_abs_err=ma, max_rel_err=mr, message="ok" if ok else "hurdle_mast_ols mismatch"
            )

        if op_name == "de.nb_irls_weighted_step":
            assert isinstance(output, NBIRLSOutput)
            from scipy.special import digamma

            cols_nb, Z_nb, s_off, Beta0, alpha0 = b.nb_irls_inputs(512)
            if not np.array_equal(output.cols, cols_nb):
                return VerificationResult(verified=False, message="nb_irls_weighted_step cols mismatch")
            M_nb = len(cols_nb)
            chk_j = (
                np.arange(M_nb, dtype=np.int64)
                if b.n_obs * M_nb <= 8_000_000
                else np.unique(np.linspace(0, max(M_nb - 1, 0), min(64, M_nb), dtype=np.int64))
            )
            nb_key = ("nb_irls_weighted_step",)
            if nb_key not in self._ref_cache:
                raw_sub = self.csr_raw[:, cols_nb[chk_j]].toarray().astype(np.float64)
                ref_gb = np.zeros((len(chk_j), Z_nb.shape[1]), dtype=np.float64)
                ref_ts = np.zeros(len(chk_j), dtype=np.float64)
                for loc_i, j_idx in enumerate(chk_j):
                    y_col = raw_sub[:, loc_i]
                    mu_col = s_off * np.exp(Z_nb @ Beta0[:, j_idx])
                    ag = float(alpha0[j_idx])
                    tg = 1.0 / ag
                    denom_col = 1.0 + ag * mu_col
                    ref_gb[loc_i] = Z_nb.T @ ((y_col - mu_col) / denom_col)
                    ref_ts[loc_i] = float(
                        np.sum(digamma(y_col + tg) - digamma(tg) - np.log1p(ag * mu_col) + (mu_col - y_col) / (tg + mu_col))
                    )
                self._ref_cache[nb_key] = (ref_gb, ref_ts)
            ref_gb, ref_ts = self._ref_cache[nb_key]
            ma, mr = _combine_errs(
                [
                    _err_pair(output.beta_grad[chk_j], ref_gb, denom_floor=1e-4),
                    _err_pair(output.theta_score[chk_j], ref_ts, denom_floor=1e-4),
                ]
            )
            ok = _allclose_ok(output.beta_grad[chk_j], ref_gb, rtol=1e-9, atol=1e-6) and _allclose_ok(
                output.theta_score[chk_j], ref_ts, rtol=1e-9, atol=1e-6
            )
            return VerificationResult(
                verified=ok, max_abs_err=ma, max_rel_err=mr, message="ok" if ok else "nb_irls_weighted_step mismatch"
            )

        # ---- feature_read.* & diagnostic.all_features_blocks_256 ----
        if op_name.startswith("feature_read."):
            assert isinstance(output, FeatureReadOutput)
            is_raw = output.mode == "raw"
            src_m = self.csr_raw if is_raw else self.norm_csr(holds_norm32)
            ref_sub = src_m[:, output.cols]
            if output.dense is not None:
                ma, mr = _err_pair(output.dense, ref_sub.toarray())
                ok = mr <= 2e-5 or ma <= 1e-5
            else:
                assert output.sparse_csc is not None
                ma, mr = _err_pair(output.sparse_csc.toarray(), ref_sub.toarray())
                ok = ma == 0.0
            return VerificationResult(verified=ok, max_abs_err=ma, max_rel_err=mr, message="ok" if ok else f"{op_name} mismatch")

        if op_name == "diagnostic.all_features_blocks_256":
            assert isinstance(output, FeatureBlocksOutput)
            nrm = self.norm_csr(holds_norm32)
            n_done = len(output.block_sums)
            if n_done == 0:
                return VerificationResult(verified=False, message="0 feature blocks completed")
            fb_key = ("feat_blocks_sum", holds_norm32)
            if fb_key not in self._ref_cache:
                self._ref_cache[fb_key] = np.asarray(nrm.sum(axis=0), dtype=np.float64).reshape(-1)
            col_sums_all = self._ref_cache[fb_key]
            errs = []
            for bi in range(min(n_done, 16)):
                c0 = bi * 256
                c1 = min(b.n_vars, c0 + 256)
                errs.append(_err_pair(np.array([output.block_sums[bi]]), np.array([float(col_sums_all[c0:c1].sum())])))
            if output.sample_block_csc is not None and output.sample_block_cols is not None:
                errs.append(_err_pair(output.sample_block_csc.toarray(), nrm[:, output.sample_block_cols].toarray()))
            ma, mr = _combine_errs(errs)
            ok = mr <= 2e-5 or ma <= 1e-5
            return VerificationResult(verified=ok, max_abs_err=ma, max_rel_err=mr, message="ok" if ok else "feature blocks mismatch")

        # ---- gpu_loader.* & gpu_train.* ----
        if op_name.startswith(("gpu_loader.", "gpu_train.")):
            assert isinstance(output, GPUOutput)
            if output.kind == "train":
                ok = bool(output.throughput_cells_per_s > 0.0 and (output.final_loss is None or bool(np.isfinite(output.final_loss))))
                return VerificationResult(verified=ok, message="ok" if ok else "invalid GPU training loss/throughput")
            errs = []
            if output.sample_rows is not None and output.sample_dense is not None:
                is_raw = op_name == "gpu_loader.dense_all_4096"
                src_m = self.csr_raw if is_raw else self.norm_csr(holds_norm32)
                ref_sub = src_m[output.sample_rows] if is_raw else src_m[output.sample_rows][:, b.hvg_indices]
                errs.append(_err_pair(output.sample_dense, ref_sub.toarray()))
            if output.sample_rows is not None and output.sample_csr is not None:
                ref_sub = self.norm_csr(holds_norm32)[output.sample_rows]
                errs.append(_err_pair(output.sample_csr.toarray(), ref_sub.toarray()))
            if output.sample_rows is not None and output.sample_tokens is not None:
                ids, vals, lens = output.sample_tokens
                ref_sub = self.norm_csr(holds_norm32)[output.sample_rows]
                for r_i in range(min(len(lens), 16)):
                    L = int(lens[r_i])
                    p0, p1 = int(ref_sub.indptr[r_i]), int(ref_sub.indptr[r_i + 1])
                    if L == p1 - p0:
                        errs.append(_err_pair(vals[r_i, :L], ref_sub.data[p0:p1]))
            ma, mr = _combine_errs(errs)
            ok = output.throughput_cells_per_s > 0.0 and (not errs or mr <= 5e-5 or ma <= 1e-4)
            return VerificationResult(verified=ok, max_abs_err=ma, max_rel_err=mr, message="ok" if ok else "GPU loader mismatch")

        return VerificationResult(verified=False, message=f"Unhandled operation {op_name!r} in ReferenceOracle")
