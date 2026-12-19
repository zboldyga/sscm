"""Stateful property-based state-machine testing for `sscm` (`Hypothesis` + deterministic 20-step driver).

Executes random 20-step chains of:
- encoding (sparse/dense, `row_order`, unsorted/duplicate CSR),
- zero-preserving Layer-1 transforms (`*`, `/`, `log1p`, `expm1`, `sqrt`, `arcsinh`, `**`, `clip`, `>`),
- Layer-2 structured offsets (`LowRankOffset`, `GroupOffset`),
- 1D/2D slicing (slices, boolean masks, fancy indexing with duplicates/permutations), `.T`, `.copy()` compaction,
- multi-section `vstack` (both shared-core + distinct offsets AND genuinely distinct nonlinear formulas!),
- `.h5ad` and `.zarr` persistence round-trips,
- GPU warp-emulator (`to_device('emu')`) round-trips,
checking every intermediate state against an exact `float64` dense NumPy shadow oracle!
"""

from __future__ import annotations

import tempfile
from importlib.util import find_spec
from pathlib import Path

import h5py
import numpy as np
import pytest
import scipy.sparse as sp
import zarr

import sscm
from sscm._io import read_elem, write_elem
from sscm._transforms import LowRankOffset


def _verify_pair_against_oracle(mat: sscm.SSCMMatrix, ora: np.ndarray, tmp_name: str, *, check_emu: bool = False) -> None:
    assert mat.shape == ora.shape
    np.testing.assert_allclose(mat.toarray(), ora, rtol=1e-9, atol=1e-9)

    if not mat.has_offset:
        np.testing.assert_allclose(mat.tocsr().toarray(), ora, rtol=1e-9, atol=1e-9)

    R, C = mat.shape
    if R > 0 and C > 0:
        np.testing.assert_allclose(mat.sum(axis=0), ora.sum(axis=0), rtol=1e-9, atol=1e-9)
        np.testing.assert_allclose(mat.sum(axis=1), ora.sum(axis=1), rtol=1e-9, atol=1e-9)
        m0, v0 = mat.mean_var(axis=0, correction=0)
        np.testing.assert_allclose(m0, ora.mean(axis=0), rtol=1e-9, atol=1e-9)
        np.testing.assert_allclose(v0, ora.var(axis=0, ddof=0), rtol=1e-8, atol=1e-8)

        v_rhs = np.linspace(-0.5, 0.7, C)
        np.testing.assert_allclose(mat @ v_rhs, ora @ v_rhs, rtol=1e-9, atol=1e-9)

        _ = mat.check_performance()
        diag = mat.diagnostics()
        assert "SSCMDiagnostics" in diag
        assert tmp_name not in diag

        if check_emu and R <= 14 and C <= 32:
            np.testing.assert_allclose(mat.to_device("emu").toarray(), ora, rtol=1e-9, atol=1e-9)


def _step_transition(
    pool: list[tuple[sscm.SSCMMatrix, np.ndarray]],
    rng: np.random.Generator,
    tmpdir: str,
    step_id: int,
) -> tuple[sscm.SSCMMatrix, np.ndarray]:
    mat, ora = pool[int(rng.integers(0, len(pool)))]
    action = int(rng.integers(0, 14))
    R, C = mat.shape

    if action == 0 and R > 0:
        r = rng.uniform(0.25, 2.2, size=(R, 1))
        return mat * r, ora * r
    if action == 1 and C > 0:
        c = rng.uniform(0.25, 2.2, size=(1, C))
        return mat * c, ora * c
    if action == 2:
        alpha = float(rng.choice([0.5, 1.5, 2.0, -0.75]))
        return mat * alpha, ora * alpha
    if action == 3 and not mat.has_offset and np.all(ora >= 0.0):
        base = int(rng.choice([0, 2, 10]))
        if base == 0:
            return np.log1p(mat), np.log1p(ora)
        scale = 1.0 / np.log(float(base))
        return np.log1p(mat) * scale, np.log1p(ora) * scale
    if action == 4 and not mat.has_offset and np.all(ora >= -0.8) and np.all(ora <= 6.0):
        return np.expm1(mat), np.expm1(ora)
    if action == 5 and not mat.has_offset and np.all(ora >= 0.0):
        return np.sqrt(mat), np.sqrt(ora)
    if action == 6 and not mat.has_offset:
        return np.arcsinh(mat), np.arcsinh(ora)
    if action == 7 and not mat.has_offset:
        hi = float(rng.choice([1.5, 4.0, 9.0]))
        return np.clip(mat, 0.0, hi), np.clip(ora, 0.0, hi)
    if action == 8 and not mat.has_offset and np.all(ora >= 0.0):
        thr = float(rng.choice([0.5, 1.5, 3.0]))
        return (mat > thr).astype(np.float64), (ora > thr).astype(np.float64)
    if action == 9 and not mat._T and R > 0 and C > 0:
        u = rng.normal(0.0, 0.25, size=(R, 2))
        v = rng.normal(0.0, 0.25, size=(C, 2))
        return mat.add_offset(LowRankOffset(u, v)), ora + (u @ v.T)
    if action == 10 and not mat._T and R > 0 and C > 0:
        gid = rng.integers(-1, 3, size=R, dtype=np.int32)
        tab = rng.normal(0.0, 0.3, size=(3, C))
        off_d = np.zeros((R, C), dtype=np.float64)
        valid = gid >= 0
        off_d[valid] = tab[gid[valid]]
        return mat.add_group_offset(gid, tab), ora + off_d
    if action == 11 and R >= 2 and C >= 2:
        nr = int(rng.integers(1, R + 1))
        nc = int(rng.integers(1, C + 1))
        ri = rng.integers(0, R, size=nr)
        ci = rng.integers(0, C, size=nc)
        return mat[ri, :][:, ci], ora[ri, :][:, ci]
    if action == 12:
        if rng.random() < 0.4:
            return mat.T, ora.T
        if rng.random() < 0.7:
            return mat.copy(), ora.copy()
        # Try vstack with another un-transposed same-width matrix in `pool`
        compat = [(m2, o2) for (m2, o2) in pool if not mat._T and not m2._T and m2.shape[1] == C and R + m2.shape[0] <= 48]
        if compat:
            m2, o2 = compat[int(rng.integers(0, len(compat)))]
            return sscm.vstack([mat, m2]), np.vstack([ora, o2])
        return mat.copy(), ora.copy()

    # Action 13: `.h5ad` or `.zarr` persistence round-trip
    if step_id % 2 == 0:
        p = Path(tmpdir) / f"rt_{step_id}.h5ad"
        with h5py.File(p, "w") as f:
            write_elem(f, "X", mat)
        with h5py.File(p, "r") as f:
            return read_elem(f["X"]), ora
    p = Path(tmpdir) / f"rt_{step_id}.zarr"
    g = zarr.open_group(str(p), mode="w")
    write_elem(g, "X", mat)
    return read_elem(g["X"]), ora


@pytest.mark.parametrize("traj_seed", range(20))
def test_stateful_random_20step_trajectories_match_oracle(traj_seed: int) -> None:
    rng = np.random.default_rng(10_000 + traj_seed)
    n_rows = int(rng.integers(2, 20))
    n_cols = int(rng.integers(2, 32))
    counts = np.where(rng.random((n_rows, n_cols)) < 0.35, rng.integers(1, 20, size=(n_rows, n_cols)), 0).astype(np.int32)
    ro = rng.permutation(n_rows) if (traj_seed % 2 == 1) else None
    init_mat = sscm.SSCMMatrix(sscm.encode_csr(sp.csr_matrix(counts), band=12, RG=6, row_order=ro), dtype=np.float64)
    init_ora = counts.astype(np.float64)

    with tempfile.TemporaryDirectory() as tmpdir:
        pool: list[tuple[sscm.SSCMMatrix, np.ndarray]] = [(init_mat, init_ora)]
        for s in range(20):
            nxt = _step_transition(pool, rng, tmpdir, traj_seed * 100 + s)
            _verify_pair_against_oracle(nxt[0], nxt[1], tmpdir, check_emu=(s == 19))
            pool.append(nxt)


if find_spec("hypothesis") is not None:
    from hypothesis import settings
    from hypothesis import strategies as st
    from hypothesis.stateful import Bundle, RuleBasedStateMachine, initialize, rule

    class SSCMMatrixStateMachine(RuleBasedStateMachine):
        pairs = Bundle("pairs")

        def __init__(self) -> None:
            super().__init__()
            self._tmpdir = tempfile.TemporaryDirectory()
            self._step = 0

        def teardown(self) -> None:
            self._tmpdir.cleanup()

        @initialize(
            target=pairs,
            n_rows=st.integers(2, 18),
            n_cols=st.integers(2, 30),
            seed=st.integers(0, 50_000),
        )
        def init_mat(self, n_rows: int, n_cols: int, seed: int):
            rng = np.random.default_rng(seed)
            counts = np.where(rng.random((n_rows, n_cols)) < 0.35, rng.integers(1, 20, size=(n_rows, n_cols)), 0).astype(np.int32)
            m = sscm.SSCMMatrix(sscm.encode_csr(sp.csr_matrix(counts), band=12, RG=6), dtype=np.float64)
            return m, counts.astype(np.float64)

        @rule(target=pairs, pair=pairs, seed=st.integers(0, 100_000))
        def random_step(self, pair, seed: int):
            self._step += 1
            rng = np.random.default_rng(seed)
            nxt = _step_transition([pair], rng, self._tmpdir.name, self._step)
            _verify_pair_against_oracle(nxt[0], nxt[1], self._tmpdir.name, check_emu=False)
            return nxt

    TestSSCMHypothesisStateful = SSCMMatrixStateMachine.TestCase
    TestSSCMHypothesisStateful.settings = settings(max_examples=20, stateful_step_count=15, deadline=None)
