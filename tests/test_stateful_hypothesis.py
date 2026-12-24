"""Widened core `sscm` stateful property-based testing (`Hypothesis` `RuleBasedStateMachine`).

Covers `VERIFICATION_PLAN.md` §7.3 & §8 Phase 6 for the core `sscm` package:
- `n_cols > 1024` & `m > 64` (`Bitmap-64` / `SEF-64` / `Absent-SEF-64` multi-block checkpoints),
- `tile_height in {1, 4, 16, 64}` (including unaligned tail rows) & `codec_preset in {"compact", "balanced", "fast"}`,
- `SSCMSV01` `DictVec` DAC views (`len >= 512` low-cardinality row scales, slicing, gathering, `.copy()` compaction),
- Layer-1 zero-preserving pipelines (`*`, `log1p`, `expm1`, `sqrt`, `arcsinh`, `**`, `clip`, `>`) &
  Layer-2 `LowRankOffset` + `GroupOffset` (`CompositeOffset` with `row_scale` & unassigned `-1` groups),
- Multi-pipeline `vstack` and `hstack`, 2D fancy/duplicate/boolean/negative slicing, and `.T`,
- `.h5ad`, `.zarr`, and `.sscm` (`sscm.write` / `sscm.read`) persistence round-trips (`Store.provenance` & `validate=True`), and
- In-memory compressed ops (`@`, `mean_var`, `group_reduce`, `row_topn_sums`, `sscm.linalg.pca`, `sscm.linalg.spgemm`).
"""

from __future__ import annotations

import tempfile
from pathlib import Path

import pytest

hypothesis = pytest.importorskip("hypothesis")

import anndata as ad  # noqa: E402
import h5py  # noqa: E402
from hypothesis import settings  # noqa: E402
from hypothesis import strategies as st  # noqa: E402
from hypothesis.stateful import Bundle, RuleBasedStateMachine, initialize, rule  # noqa: E402
import numpy as np  # noqa: E402
import scipy.sparse as sp  # noqa: E402
import zarr  # noqa: E402

import sscm  # noqa: E402
import sscm.linalg  # noqa: E402
from sscm._transforms import CompositeOffset, DictVec, LowRankOffset  # noqa: E402
from sscm.io import read_elem, write_elem  # noqa: E402


def _verify_pair_against_oracle(
    mat: sscm.SSCMMatrix,
    ora: np.ndarray,
    tmp_name: str,
    *,
    rng: np.random.Generator | None = None,
    check_emu: bool = False,
    check_extended_ops: bool = False,
) -> None:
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
        u_lhs = np.linspace(-0.4, 0.6, R)
        np.testing.assert_allclose(mat.T @ u_lhs, ora.T @ u_lhs, rtol=1e-9, atol=1e-9)

        if check_extended_ops and rng is not None:
            # 1. `group_reduce` (`codes` with unassigned `-1`)
            n_grp = 3
            codes = rng.integers(-1, n_grp, size=R, dtype=np.int32)
            gr = mat.group_reduce(codes, n_grp)
            exp_gsum = np.zeros((n_grp, C), dtype=np.float64)
            exp_gssq = np.zeros((n_grp, C), dtype=np.float64)
            for g in range(n_grp):
                sel = codes == g
                if np.any(sel):
                    exp_gsum[g] = ora[sel].sum(axis=0)
                    exp_gssq[g] = (ora[sel] ** 2).sum(axis=0)
            np.testing.assert_allclose(gr["sum"], exp_gsum, rtol=1e-9, atol=1e-9)
            np.testing.assert_allclose(gr["sumsq"], exp_gssq, rtol=1e-8, atol=1e-8)

            # 2. `row_topn_sums` (requires un-transposed `SSCMMatrix`)
            m_ut, ref_ut = (mat.T, ora.T) if mat.is_transposed else (mat, ora)
            rows, cols = ref_ut.shape
            ns = [1, min(3, cols), cols]
            got_topn = m_ut.row_topn_sums(ns)
            s_desc = np.sort(ref_ut, axis=1)[:, ::-1]
            csum = np.cumsum(s_desc, axis=1)
            exp_topn = np.column_stack([csum[:, n - 1] for n in ns])
            np.testing.assert_allclose(got_topn, exp_topn, rtol=1e-9, atol=1e-9)

            # 3. `spgemm` (when Layer-1 only, without dense offset)
            if not m_ut.has_offset:
                m_rhs_sp = sp.random(cols, 6, density=0.35, format="csr", random_state=rng)
                got_spg = sscm.linalg.spgemm(m_ut, m_rhs_sp)
                assert got_spg.has_sorted_indices
                np.testing.assert_allclose(got_spg.toarray(), ref_ut @ m_rhs_sp.toarray(), rtol=1e-9, atol=1e-9)

            # 4. `pca` (when `R >= 4` and `C >= 3`)
            if rows >= 4 and cols >= 3:
                k_pca = min(2, rows - 1, cols)
                pca_res = sscm.linalg.pca(m_ut, n_components=k_pca, svd_solver="covariance_eigh")
                ora_c = ref_ut - ref_ut.mean(axis=0, keepdims=True)
                _, s_ref, _ = np.linalg.svd(ora_c, full_matrices=False)
                np.testing.assert_allclose(pca_res.singular_values, s_ref[:k_pca], rtol=1e-6, atol=1e-6)

        _ = mat.check_performance()
        diag = mat.diagnostics()
        assert "SSCMDiagnostics" in diag
        assert tmp_name not in diag

        if check_emu and R <= 14 and C <= 32:
            for dev in ("emu", "emu64"):
                np.testing.assert_allclose(mat.to(dev).toarray(), ora, rtol=1e-9, atol=1e-9)


def _step_transition(
    pool: list[tuple[sscm.SSCMMatrix, np.ndarray]],
    rng: np.random.Generator,
    tmpdir: str,
    step_id: int,
) -> tuple[sscm.SSCMMatrix, np.ndarray]:
    mat, ora = pool[int(rng.integers(0, len(pool)))]
    action = int(rng.integers(0, 16))
    R, C = mat.shape

    if action == 0 and R > 0:
        if R >= 512 and rng.random() < 0.7:
            # Low-cardinality row vector on >= 512 rows -> triggers `SSCMSV01` `DictVec` DAC encoding!
            pal = np.array([0.5, 1.0, 1.5, 2.0], dtype=np.float64)
            r = pal[rng.integers(0, len(pal), size=(R, 1))]
        else:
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
    if action == 7 and not mat.has_offset and np.all(ora >= 0.0):
        p_exp = float(rng.choice([0.37, 0.5, 1.25]))
        if np.all(ora <= 1e4):
            return mat**p_exp, ora**p_exp
        return np.sqrt(mat), np.sqrt(ora)
    if action == 8 and not mat.has_offset:
        hi = float(rng.choice([1.5, 4.0, 9.0]))
        return np.clip(mat, 0.0, hi), np.clip(ora, 0.0, hi)
    if action == 9 and not mat.has_offset and np.all(ora >= 0.0):
        thr = float(rng.choice([0.5, 1.5, 3.0]))
        return (mat > thr).astype(np.float64), (ora > thr).astype(np.float64)
    if action == 10 and not mat._T and R > 0 and C > 0:
        u = rng.normal(0.0, 0.25, size=(R, 2))
        v = rng.normal(0.0, 0.25, size=(C, 2))
        return mat.add_offset(LowRankOffset(u, v)), ora + (u @ v.T)
    if action == 11 and not mat._T and R > 0 and C > 0:
        gid = rng.integers(-1, 3, size=R, dtype=np.int32)
        tab = rng.normal(0.0, 0.3, size=(3, C))
        rs = rng.uniform(0.5, 1.5, size=R) if rng.random() < 0.5 else None
        off_d = np.zeros((R, C), dtype=np.float64)
        valid = gid >= 0
        if rs is None:
            off_d[valid] = tab[gid[valid]]
        else:
            off_d[valid] = rs[valid, None] * tab[gid[valid]]
        return mat.add_group_offset(gid, tab, row_scale=rs), ora + off_d
    if action == 12 and R >= 2 and C >= 2:
        nr = int(rng.integers(1, min(R, 32) + 1))
        nc = int(rng.integers(1, min(C, 48) + 1))
        ri = rng.integers(0, R, size=nr)
        ci = rng.integers(0, C, size=nc)
        return mat[ri, :][:, ci], ora[ri, :][:, ci]
    if action == 13:
        choice = rng.random()
        if choice < 0.3:
            return mat.T, ora.T
        if choice < 0.55:
            return mat.copy(), ora.copy()
        if choice < 0.8:
            compat_v = [
                (m2, o2)
                for (m2, o2) in pool
                if not mat._T and not m2._T and m2.shape[1] == C and R + m2.shape[0] <= 128
            ]
            if compat_v:
                m2, o2 = compat_v[int(rng.integers(0, len(compat_v)))]
                return sscm.vstack([mat, m2]), np.vstack([ora, o2])
        else:
            compat_h = [
                (m2, o2)
                for (m2, o2) in pool
                if not mat._T and not m2._T and m2.shape[0] == R and C + m2.shape[1] <= 1200
            ]
            if compat_h:
                m2, o2 = compat_h[int(rng.integers(0, len(compat_h)))]
                # Column concatenation supports raw counts, column scales and
                # low-rank offsets. Other lazy pipelines must be rejected.
                if any(
                    m.is_multi_pipeline
                    or m.pipeline.ops
                    or m.pipeline.r_post is not None
                    or (m.has_offset and not isinstance(m.pipeline.offset, LowRankOffset))
                    for m in (mat, m2)
                ):
                    with pytest.raises(ValueError, match="hstack requires raw count matrices"):
                        sscm.hstack([mat, m2])
                    return mat, ora
                return sscm.hstack([mat, m2]), np.hstack([ora, o2])
        return mat.copy(), ora.copy()

    if action == 14 and not mat.has_offset and not mat._T and np.all(ora >= 0.0) and np.all(ora == np.floor(ora)):
        # Standalone `.sscm` round-trip (`sscm.write` + `validate=True` + `Store.provenance`)
        p_sscm = Path(tmpdir) / f"rt_{step_id}.sscm"
        preset = str(rng.choice(["compact", "balanced", "fast"]))
        th_choice = int(rng.choice([1, 4, 16]))
        sscm.write(p_sscm, mat, codec_preset=preset, tile_height=th_choice, validate=True)  # type: ignore[arg-type]
        m_back = sscm.read(p_sscm, backed=False, validate=True)
        assert isinstance(m_back, sscm.SSCMMatrix)
        prov = m_back.store.provenance
        assert prov is not None and prov.get("preset") == preset
        return m_back.astype(np.float64), ora

    # Action 15: `.h5ad` or `.zarr` persistence round-trip (`sscm.io`)
    if step_id % 3 == 0 and not mat._T and not mat.has_offset and np.all(ora >= 0.0) and np.all(ora == np.floor(ora)):
        p_ad = Path(tmpdir) / f"adata_{step_id}.h5ad"
        adata = ad.AnnData(X=sp.csr_matrix(ora))
        sscm.write(p_ad, adata, codec_preset="balanced", validate=True)
        ad_back = sscm.read(p_ad, backed=False, validate=True)
        assert ad_back.X.dtype == np.uint32
        return ad_back.X.astype(np.float64), ora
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


class SSCMCoreStateMachine(RuleBasedStateMachine):
    """Widened core `sscm` `Hypothesis` state machine."""

    pairs = Bundle("pairs")

    def __init__(self) -> None:
        super().__init__()
        self._tmpdir = tempfile.TemporaryDirectory()
        self._pool: list[tuple[sscm.SSCMMatrix, np.ndarray]] = []
        self._step = 0

    def teardown(self) -> None:
        self._tmpdir.cleanup()

    @initialize(
        target=pairs,
        n_rows=st.integers(4, 24),
        n_cols=st.integers(4, 48),
        tile_height=st.sampled_from([1, 4, 16, 64]),
        codec_preset=st.sampled_from(["compact", "balanced", "fast"]),
        use_row_order=st.booleans(),
        seed=st.integers(0, 50_000),
    )
    def init_standard_matrix(
        self,
        n_rows: int,
        n_cols: int,
        tile_height: int,
        codec_preset: str,
        use_row_order: bool,
        seed: int,
    ):
        rng = np.random.default_rng(seed)
        counts = np.where(
            rng.random((n_rows, n_cols)) < 0.35, rng.integers(1, 30, size=(n_rows, n_cols)), 0
        ).astype(np.int32)
        ro = rng.permutation(n_rows) if use_row_order else None
        st_obj = sscm.Store.from_csr(
            sp.csr_matrix(counts),
            cut_step=16,
            tile_height=tile_height,
            codec_preset=codec_preset,  # type: ignore[arg-type]
            row_order=ro,
            validate=True,
        )
        assert st_obj.provenance is not None
        assert st_obj.provenance.get("preset") == codec_preset
        m = sscm.SSCMMatrix(st_obj, dtype=np.float64)
        pair = (m, counts.astype(np.float64))
        self._pool.append(pair)
        return pair

    @rule(
        target=pairs,
        tile_height=st.sampled_from([1, 4, 16, 64]),
        codec_preset=st.sampled_from(["compact", "balanced", "fast"]),
        seed=st.integers(0, 50_000),
    )
    def inject_wide_checkpoint_or_svec_matrix(self, tile_height: int, codec_preset: str, seed: int):
        """Inject either `n_cols > 1024, m > 64` Bitmap-64 checkpoint store or `N >= 512` `SSCMSV01` `DictVec` view."""
        rng = np.random.default_rng(seed)
        if seed % 2 == 0:
            # Wide matrix (`n_cols = 1152 > 1024`, `m > 64` per tile -> exercises Bitmap-64 / SEF-64 checkpoints!)
            n_rows, n_cols = 10, 1152
            counts = np.where(
                rng.random((n_rows, n_cols)) < 0.32, rng.integers(1, 18, size=(n_rows, n_cols)), 0
            ).astype(np.uint32)
            st_wide = sscm.Store.from_csr(
                sp.csr_matrix(counts),
                max_grid_cols=1,
                tile_height=tile_height,
                codec_preset=codec_preset,  # type: ignore[arg-type]
                validate=True,
            )
            m = sscm.SSCMMatrix(st_wide, dtype=np.float64)
            ora = counts.astype(np.float64)
        else:
            # `N = 520 >= 512` with low-cardinality row scales -> exercises `SSCMSV01` `DictVec` DAC + views!
            n_rows, n_cols = 520, 16
            counts = np.where(
                rng.random((n_rows, n_cols)) < 0.25, rng.integers(1, 15, size=(n_rows, n_cols)), 0
            ).astype(np.uint32)
            st_tall = sscm.Store.from_csr(
                sp.csr_matrix(counts), cut_step=8, tile_height=tile_height, codec_preset=codec_preset, validate=True  # type: ignore[arg-type]
            )
            pal = np.array([0.25, 0.5, 1.0, 2.0], dtype=np.float64)
            r_scales = pal[rng.integers(0, len(pal), size=n_rows)]
            m_full = np.log1p(sscm.SSCMMatrix(st_tall, dtype=np.float64) * r_scales[:, None])
            ora_full = np.log1p(counts.astype(np.float64) * r_scales[:, None])
            assert any(isinstance(op.vec, DictVec) for op in m_full.pipeline.ops)
            # Slice into a `DictVec` view and verify view + compaction
            sub_rows = rng.integers(0, n_rows, size=18)
            m = m_full[sub_rows, :]
            ora = ora_full[sub_rows, :]
            assert any(isinstance(op.vec, DictVec) and op.vec.is_view for op in m.pipeline.ops)

        _verify_pair_against_oracle(m, ora, self._tmpdir.name, rng=rng, check_extended_ops=True)
        pair = (m, ora)
        self._pool.append(pair)
        return pair

    @rule(target=pairs, pair=pairs, seed=st.integers(0, 100_000))
    def random_step(self, pair, seed: int):
        self._step += 1
        rng = np.random.default_rng(seed)
        candidates = [pair, *self._pool[-6:]]
        nxt = _step_transition(candidates, rng, self._tmpdir.name, self._step)
        _verify_pair_against_oracle(
            nxt[0],
            nxt[1],
            self._tmpdir.name,
            rng=rng,
            check_emu=(self._step % 5 == 0),
            check_extended_ops=(self._step % 3 == 0),
        )
        if isinstance(nxt[0].pipeline.offset, CompositeOffset) or len(self._pool) < 16:
            self._pool.append(nxt)
        return nxt


TestSSCMHypothesisStateful = SSCMCoreStateMachine.TestCase
TestSSCMHypothesisStateful.settings = settings(max_examples=15, stateful_step_count=12, deadline=None)
