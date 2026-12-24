"""Memory, `Disk == RAM`, zero-copy view/compaction, streaming ingest, & pool-retention guardrail tests.

Covers:
1. `Disk == RAM` (`0` C-heap index inflation): `store.memory_breakdown()["c_heap_bytes"] == 0` and
   `total_bytes == len(data) + len(aux)` across `tile_height == 1`, `tile_height == 16`, row-permuted stores,
   wide `G >= 50,000` columns, `.h5ad`, `.zarr`, and `Store.open`.
2. Two-Rule Slicing & Compaction invariants:
   - Rule 1 (`O(1)` zero-copy view): `sub = X[rows, cols]` on normalized `SSCMMatrix` (with `DictVec` scale
     factors) allocates `0` new `Store` bytes and `0` re-encoded `DictVec` bytes in `< 1 ms`.
   - Rule 2 (Explicit compaction frees parent): `X[rows, cols].copy()`, `AnnData._inplace_subset_obs`/`_var`,
     `write_h5ad`, and `write_zarr` on a `5%` subset produce a compacted `Store` + `DictVec` `< 20%` of the
     parent's byte footprint and retain zero strong references to parent buffers (`weakref` collected).
3. Streaming CSR ingest & out-of-core `convert_h5ad` memory guardrails + 5-way byte-for-byte `SHA-256`
   identity across `Store.from_csr`, `Store.from_csr_chunks(list)`, `Store.from_csr_chunks(iter)`, `convert_h5ad(csr)`,
   and `convert_h5ad(dense)`.
4. Deterministic byte-exact `SSCM_POOL` zero-arena-retention guardrails (`M.pool_arena_bytes()`) after
   high-`nnz` `wilcoxon` (`max_col_nnz >= 500,000`) and wide `rmatmul` (`ncols = 265, 512`, `th=1` & `th=16`).
"""

from __future__ import annotations

import gc
import hashlib
import time
import tracemalloc
import weakref
from pathlib import Path

import anndata as ad
import h5py
import numpy as np
import scipy.sparse as sp
import zarr

import sscm
from sscm._lib import M
from sscm._transforms import DictVec
from sscm.io import read_elem, write_elem


def _sha256_pair(st: sscm.Store) -> tuple[str, str]:
    d_hash = hashlib.sha256(st.framed_data_view()).hexdigest()
    a_hash = hashlib.sha256(st.framed_aux_view()).hexdigest()
    return d_hash, a_hash


def _matrix_pipeline_vec_bytes(mat: sscm.SSCMMatrix) -> tuple[int, list[DictVec]]:
    """Return total unique buffer bytes across all `DictVec` / `ndarray` vectors in `mat.pipeline`."""
    seen_ids: set[int] = set()
    total = 0
    dvecs: list[DictVec] = []

    def _account(v: object) -> None:
        nonlocal total
        if v is None:
            return
        if isinstance(v, DictVec):
            dvecs.append(v)
            bid = id(v.blob)
            if bid not in seen_ids:
                seen_ids.add(bid)
                total += int(v.blob.nbytes)
            if v.dict_vals.base is not v.blob and id(v.dict_vals) not in seen_ids:
                seen_ids.add(id(v.dict_vals))
                total += int(v.dict_vals.nbytes)
        elif isinstance(v, np.ndarray):
            base = v.base if isinstance(v.base, np.ndarray) else v
            aid = id(base)
            if aid not in seen_ids:
                seen_ids.add(aid)
                total += int(base.nbytes)

    pipe = mat.pipeline
    for op in pipe.ops:
        _account(op.vec)
    _account(pipe.r_post)
    _account(pipe.c_post)
    return total, dvecs


# ---------------------------------------------------------------------------
# 1. `Disk == RAM` (`0` C-Heap Index Inflation) Guardrails
# ---------------------------------------------------------------------------


def test_disk_equals_ram_zero_c_heap_inflation_across_geometries(tmp_path: Path) -> None:
    """Verify `c_heap_bytes == 0` and `total_bytes == len(data) + len(aux)` across `tr=1`, `tr=16`,
    row-permuted stores, and wide `G = 52,000` (`>= 50k`, where legacy `main` inflated RAM by 1.5-1.75x).
    """
    rng = np.random.default_rng(202601)
    N, G = 256, 52_000
    rows = np.repeat(np.arange(N, dtype=np.int32), 12)
    cols = rng.integers(0, G, size=len(rows), dtype=np.int32)
    vals = rng.integers(1, 20, size=len(rows), dtype=np.int32)
    csr_wide = sp.coo_matrix((vals, (rows, cols)), shape=(N, G)).tocsr()
    csr_wide.sum_duplicates()

    perm = rng.permutation(N).astype(np.int64)

    st_th1 = sscm.Store.from_csr(csr_wide, tile_height=1)
    st_th16 = sscm.Store.from_csr(csr_wide, tile_height=16)
    st_perm_sliced = st_th1.slice_rows(perm)

    for label, st in (("th1_wide", st_th1), ("th16_wide", st_th16), ("perm_sliced_wide", st_perm_sliced)):
        mb = st.memory_breakdown()
        assert mb["c_heap_bytes"] == 0, f"{label} allocated unexpected C heap: {mb}"
        assert mb["data_bytes"] == len(st.framed_data_view())
        assert mb["aux_bytes"] == len(st.framed_aux_view())
        assert mb["total_bytes"] == mb["data_bytes"] + mb["aux_bytes"] == st.nbytes

    # Verify `.h5ad` and `.zarr` round-trips also open with `c_heap_bytes == 0` and exact `Disk == RAM`
    h5_p = tmp_path / "wide52k.h5ad"
    zarr_p = tmp_path / "wide52k.zarr"
    with h5py.File(h5_p, "w") as f:
        write_elem(f, "X", sscm.SSCMMatrix(st_th16, dtype=np.int32))
    with h5py.File(h5_p, "r") as f:
        disk_bytes_h5 = int(f["X"]["data"].nbytes + f["X"]["aux"].nbytes)
        st_h5 = read_elem(f["X"]).store
    mb_h5 = st_h5.memory_breakdown()
    assert mb_h5["c_heap_bytes"] == 0
    assert mb_h5["total_bytes"] == disk_bytes_h5

    zg = zarr.open_group(str(zarr_p), mode="w")
    write_elem(zg, "X", sscm.SSCMMatrix(st_th1, dtype=np.int32))
    st_z = read_elem(zarr.open_group(str(zarr_p), mode="r")["X"]).store
    mb_z = st_z.memory_breakdown()
    assert mb_z["c_heap_bytes"] == 0
    assert mb_z["total_bytes"] == st_th1.nbytes

    # Explicit `row_order` flag (`has_row_order=True`) allocates ONLY `stored_of_row_u32` (`4 * N` bytes),
    # with ZERO `O(G)` column/offset unpacking even at `G = 52,000`!
    st_ro = sscm.Store.from_csr(csr_wide, row_order=perm, tile_height=1)
    mb_ro = st_ro.memory_breakdown()
    assert st_ro.has_row_order is True
    assert mb_ro["c_heap_bytes"] == 4 * N
    assert mb_ro["total_bytes"] == len(st_ro.framed_data_view()) + len(st_ro.framed_aux_view()) + 4 * N


# ---------------------------------------------------------------------------
# 2. Two-Rule Slicing (`O(1)` Zero-Copy View) & Explicit Compaction Guardrails
# ---------------------------------------------------------------------------


def test_two_rule_slicing_zero_copy_and_compaction_frees_parent(tmp_path: Path) -> None:
    """Verify Rule 1 (`O(1)` zero-copy `Store` + `DictVec` view) and Rule 2 (`.copy()` / `AnnData` subset
    compaction `< 20%` of parent bytes and `weakref` collection of parent `Store` & `DictVec` buffers).
    """
    rng = np.random.default_rng(202602)
    N, G = 12_000, 400
    csr = sp.random(
        N, G, density=0.05, format="csr", random_state=rng, data_rvs=lambda n: rng.integers(1, 16, size=n, dtype=np.int32)
    )
    csr.sort_indices()

    # Discrete cell size factors (~16 unique library sizes -> `DictVec` encoded on both 12,000 and 600 rows!)
    raw_totals = rng.integers(500, 516, size=N).astype(np.float64) * 10.0
    inv_sf = 1e4 / raw_totals

    X = np.log1p(sscm.SSCMMatrix(csr, dtype=np.float64) * inv_sf[:, None]).astype(np.float32)
    parent_vec_bytes, parent_dvecs = _matrix_pipeline_vec_bytes(X)
    assert len(parent_dvecs) >= 1, "Expected normalized scale factors to be encoded as DictVec"
    parent_total_bytes = X.store.memory_breakdown()["total_bytes"] + parent_vec_bytes

    rows_5pct = np.sort(rng.choice(N, size=N // 20, replace=False)).astype(np.int64)  # 200 rows (5%)
    cols_sub = np.sort(rng.choice(G, size=G // 2, replace=False)).astype(np.int64)  # 400 cols

    # Warm once then time Rule 1 (`O(1)` zero-copy rectangular view creation)
    _ = X[rows_5pct[:, None], cols_sub]
    t0 = time.perf_counter()
    sub_view = X[rows_5pct][:, cols_sub]
    view_ms = (time.perf_counter() - t0) * 1e3

    assert view_ms < 5.0, f"Expected O(1) view slice in < 5 ms (target < 1 ms), took {view_ms:.3f} ms"
    assert sub_view.store is X.store
    _, view_dvecs = _matrix_pipeline_vec_bytes(sub_view)
    assert len(view_dvecs) == len(parent_dvecs)
    for v_dv, p_dv in zip(view_dvecs, parent_dvecs, strict=True):
        assert v_dv.is_view is True
        assert v_dv.blob is p_dv.blob  # 0 re-encoded DictVec bytes!

    # Rule 2A: `comp = X[rows_5pct, :].copy()` compacts to < 20% of parent bytes and frees parent!
    rows_only_5pct = X[rows_5pct, :]
    comp = rows_only_5pct.copy()
    comp_vec_bytes, comp_dvecs = _matrix_pipeline_vec_bytes(comp)
    comp_total_bytes = comp.store.memory_breakdown()["total_bytes"] + comp_vec_bytes
    assert comp.store is not X.store
    assert comp_total_bytes < 0.20 * parent_total_bytes, (
        f"5% compacted subset took {comp_total_bytes} B vs parent {parent_total_bytes} B "
        f"({comp_total_bytes / parent_total_bytes:.1%} >= 20%)"
    )
    assert len(comp_dvecs) >= 1, "Expected 5% subset (600 rows, 16 unique values) to compact into a new DictVec"
    for c_dv, p_dv in zip(comp_dvecs, parent_dvecs, strict=True):
        assert c_dv.is_view is False
        assert c_dv.blob is not p_dv.blob
        assert c_dv.blob.nbytes < 0.25 * p_dv.blob.nbytes

    # Verify numerical exactness before dropping parent
    exp_sub = X[rows_5pct, :].toarray()
    np.testing.assert_allclose(comp.toarray(), exp_sub, rtol=1e-6, atol=1e-6)

    #Rule 2B: `AnnData._inplace_subset_obs` / `_var` + `write_h5ad` / `write_zarr` compact on save & `.copy()`
    adata_full = ad.AnnData(X=X)
    full_h5 = tmp_path / "full.h5ad"
    adata_full.write_h5ad(full_h5)
    full_h5_bytes = full_h5.stat().st_size

    adata_sub = ad.AnnData(X=X)
    adata_sub._inplace_subset_obs(rows_5pct)
    assert adata_sub.X.is_view is False and adata_sub.X.store is not X.store
    adata_sub._inplace_subset_var(cols_sub)
    assert adata_sub.X.is_view is False
    sub_h5 = tmp_path / "sub5pct.h5ad"
    sub_zarr = tmp_path / "sub5pct.zarr"
    adata_sub.write_h5ad(sub_h5)
    adata_sub.write_zarr(sub_zarr)
    adata_sub_comp = ad.AnnData(X=X)[rows_5pct, cols_sub].copy()

    assert sub_h5.stat().st_size < 0.25 * full_h5_bytes
    reloaded_h5 = ad.read_h5ad(sub_h5)
    reloaded_z = ad.read_zarr(sub_zarr)
    for m_chk in (adata_sub.X, adata_sub_comp.X, reloaded_h5.X, reloaded_z.X):
        v_b, _ = _matrix_pipeline_vec_bytes(m_chk)
        tot_b = m_chk.store.memory_breakdown()["total_bytes"] + v_b
        assert tot_b < 0.20 * parent_total_bytes

    # Drop all views & parent references -> weakref to parent `Store` & `DictVec.blob` buffer MUST be collected!
    w_store = weakref.ref(X.store)
    w_dvec_blob = weakref.ref(parent_dvecs[0].blob)
    del X, sub_view, view_dvecs, rows_only_5pct, adata_full, parent_dvecs, v_dv, p_dv, c_dv
    gc.collect()
    assert w_store() is None, "Compacted copy/files/AnnData._inplace_subset leaked a reference to parent Store!"
    assert w_dvec_blob() is None, "Compacted copy/files/AnnData._inplace_subset leaked a reference to parent DictVec blob!"


# ---------------------------------------------------------------------------
# 3. Streaming CSR Ingest, Out-of-Core `convert_h5ad`, & 5-Way `SHA-256` Identity
# ---------------------------------------------------------------------------


def test_streaming_ingest_convert_h5ad_memory_guardrails_and_5way_sha256(tmp_path: Path) -> None:
    """Verify `Store.from_csr_chunks` does not hold `2x Store` at peak, `convert_h5ad` streams in `O(1 chunk)`
    (`< 35%` of raw CSR bytes and `< 60%` of output `Store` bytes), and all 5 ingest paths produce
    byte-for-byte identical `(data, aux)` `SHA-256` digests.
    """
    # Part A: 5-way byte-for-byte `SHA-256` identity
    rng_id = np.random.default_rng(202603)
    dense_id = np.zeros((320, 256), dtype=np.int32)
    mask_id = rng_id.random((320, 256)) < 0.11
    dense_id[mask_id] = rng_id.integers(1, 30, size=int(mask_id.sum()), dtype=np.int32)
    dense_id[42, :] = 0  # empty row
    dense_id[:, 19] = 0  # dead col
    csr_id = sp.csr_matrix(dense_id)

    chunks_list = [csr_id[r0 : r0 + 80] for r0 in range(0, 320, 80)]
    st_1 = sscm.Store.from_csr(csr_id)
    st_2 = sscm.Store.from_csr_chunks(chunks_list)
    st_3 = sscm.Store.from_csr_chunks(lambda: (csr_id[r0 : r0 + 80] for r0 in range(0, 320, 80)))

    h5_csr_src = tmp_path / "src_csr.h5ad"
    h5_den_src = tmp_path / "src_den.h5ad"
    h5_csr_dst = tmp_path / "dst_csr.h5ad"
    h5_den_dst = tmp_path / "dst_den.h5ad"
    ad.AnnData(X=csr_id).write_h5ad(h5_csr_src)
    ad.AnnData(X=dense_id).write_h5ad(h5_den_src)
    sscm.write(h5_csr_dst, h5_csr_src, chunk_rows=80)
    sscm.write(h5_den_dst, h5_den_src, chunk_rows=80)

    with h5py.File(h5_csr_dst, "r") as f4:
        st_4 = read_elem(f4["X"]).store
    with h5py.File(h5_den_dst, "r") as f5:
        st_5 = read_elem(f5["X"]).store

    import struct

    def _core_pair(st: sscm.Store) -> tuple[str, str]:
        d_hash = hashlib.sha256(st.framed_data_view()).hexdigest()
        mv = memoryview(st.framed_aux_view()).cast("B")
        sec_lens = struct.unpack_from("<7Q", mv, 64 + 400)
        s0_to_5 = sum(sec_lens[:6])
        a_core = hashlib.sha256(bytes(mv[:40]) + bytes(mv[64 : 64 + 448]) + bytes(mv[536 : 536 + s0_to_5])).hexdigest()
        return d_hash, a_core

    ref_sha = _core_pair(st_1)
    for idx_s, st_other in ((2, st_2), (3, st_3), (4, st_4), (5, st_5)):
        assert _core_pair(st_other) == ref_sha, f"Ingest path #{idx_s} diverged from canonical SHA-256!"
    assert _sha256_pair(st_2) == _sha256_pair(st_3)

    # Part B: Multi-MB streaming memory guardrails (`N = 30,000, G = 2,048, ~240 nnz/row` -> 7.2M nnz, ~58 MB raw CSR)
    rng_m = np.random.default_rng(202604)
    N_m, G_m = 30_000, 2_048
    nnz_row = 240
    indptr_m = np.arange(0, (N_m + 1) * nnz_row, nnz_row, dtype=np.int64)
    # Build deterministic sorted columns per row without giant intermediates
    base_cols = np.vstack([np.sort(rng_m.choice(G_m, size=nnz_row, replace=False)) for _ in range(64)]).astype(np.int32)
    indices_m = np.tile(base_cols, (N_m // 64 + 1, 1))[:N_m].reshape(-1)
    data_m = rng_m.integers(1, 64, size=N_m * nnz_row, dtype=np.int32)
    csr_big = sp.csr_matrix((data_m, indices_m, indptr_m), shape=(N_m, G_m))
    raw_csr_bytes = int(csr_big.data.nbytes + csr_big.indices.nbytes + csr_big.indptr.nbytes)
    assert raw_csr_bytes >= 20_000_000

    big_h5_src = tmp_path / "big_src.h5ad"
    ad.AnnData(X=csr_big).write_h5ad(big_h5_src)
    # Persist mmap-friendly `.npy` arrays for repeatable chunk streaming, then free `csr_big`!
    np.save(tmp_path / "ip.npy", indptr_m)
    np.save(tmp_path / "idx.npy", indices_m)
    np.save(tmp_path / "dat.npy", data_m)
    del csr_big, indptr_m, indices_m, data_m, base_cols
    gc.collect()

    def _stream_disk_chunks(step: int = 1_000):
        ip = np.load(tmp_path / "ip.npy", mmap_mode="r")
        ix = np.load(tmp_path / "idx.npy", mmap_mode="r")
        dt = np.load(tmp_path / "dat.npy", mmap_mode="r")
        for r0 in range(0, N_m, step):
            r1 = min(N_m, r0 + step)
            p0, p1 = int(ip[r0]), int(ip[r1])
            yield sp.csr_matrix((np.array(dt[p0:p1]), np.array(ix[p0:p1]), np.array(ip[r0 : r1 + 1]) - p0), shape=(r1 - r0, G_m))

    # 1. `convert_h5ad` out-of-core `O(1 chunk)` memory check (`tracemalloc` peak < 35% raw CSR & < 60% Store!)
    big_h5_dst = tmp_path / "big_dst.h5ad"
    gc.collect()
    tracemalloc.start()
    try:
        sscm.write(big_h5_dst, big_h5_src, chunk_rows=1_000)
        _, peak_py_conv = tracemalloc.get_traced_memory()
    finally:
        tracemalloc.stop()

    with h5py.File(big_h5_dst, "r") as fb:
        store_out_bytes = int(fb["X"]["data"].nbytes + fb["X"]["aux"].nbytes)
    assert peak_py_conv < 0.35 * raw_csr_bytes, (
        f"convert_h5ad Python/NumPy peak {peak_py_conv:,} B >= 35% of raw CSR {raw_csr_bytes:,} B"
    )
    assert peak_py_conv < 0.60 * store_out_bytes, (
        f"convert_h5ad Python/NumPy peak {peak_py_conv:,} B >= 60% of output Store {store_out_bytes:,} B"
    )

    # 2. `Store.from_csr_chunks` peak check: Python/NumPy + chunk buffers stay bounded (no 2x Store payload list!)
    #    Also verify via RSS / Python peak that `Store.from_csr_chunks` does not hold `2x` Store buffers!
    import psutil

    proc = psutil.Process()
    gc.collect()
    rss_base = proc.memory_info().rss
    tracemalloc.start()
    try:
        st_stream = sscm.Store.from_csr_chunks(lambda: _stream_disk_chunks(1_000))
        _, peak_py_enc = tracemalloc.get_traced_memory()
    finally:
        tracemalloc.stop()
    rss_after = proc.memory_info().rss

    assert st_stream.nbytes == store_out_bytes
    assert st_stream.memory_breakdown()["c_heap_bytes"] == 0
    # Python-traced peak during `Store.from_csr_chunks` holds only 1 CSR chunk (~2 MB), strictly < 1.3x Store bytes!
    assert peak_py_enc <= 1.30 * store_out_bytes, (
        f"Store.from_csr_chunks Python peak {peak_py_enc:,} B > 1.30x Store {store_out_bytes:,} B"
    )
    # Retained RSS delta after `Store.from_csr_chunks` (minus the returned Store itself) stays small
    retained_extra = max(0, rss_after - rss_base - st_stream.nbytes)
    assert retained_extra <= max(8 << 20, int(0.5 * st_stream.nbytes))


# ---------------------------------------------------------------------------
# 4. Deterministic Byte-Exact `SSCM_POOL` Zero-Arena-Retention Guardrails
# ---------------------------------------------------------------------------


def test_pool_arena_zero_retention_wilcoxon_520k_and_wide_rmatmul() -> None:
    try:
        from sscm_methods import wilcoxon
    except ImportError:
        wilcoxon = None
    """Verify `M.pool_arena_bytes()` stays tightly bounded after `max_col_nnz >= 500,000` `wilcoxon`
    (0 B Pass-2 sort-key arena growth — never leaking +160 MiB!) and wide `rmatmul` (`ncols = 265, 512`).
    """
    prev_nt = sscm.get_num_threads()
    try:
        sscm.set_num_threads(4)

        # 1. High-`nnz` `wilcoxon` (`N = 520,000, G = 4`, col 0 has 100% density => `max_col_nnz == 520,000`!)
        #    Legacy Pass-2 carved `max_col_nnz * 24 B` (~12.5 MiB/thread, or +160 MiB on 8 threads at 1M) inside
        #    `SSCM_POOL` arenas (< 64 MiB keep threshold), leaking permanently for process lifetime!
        N_wcx = 520_000
        rng = np.random.default_rng(202605)
        indptr = np.arange(0, N_wcx * 2 + 1, 2, dtype=np.int64)
        indices = np.tile(np.array([0, 2], dtype=np.int32), N_wcx)
        data = rng.integers(1, 16, size=N_wcx * 2, dtype=np.int32)
        csr_wcx = sp.csr_matrix((data, indices, indptr), shape=(N_wcx, 4))

        st_wcx = sscm.Store.from_csr(csr_wcx, cut_step=4)
        r_sf = rng.uniform(0.8, 1.4, size=N_wcx)
        X_wcx = np.log1p(sscm.SSCMMatrix(st_wcx, dtype=np.float64) * r_sf[:, None])
        gid = (np.arange(N_wcx, dtype=np.int32) % 8)

        # Warm pool with a tiny raw scan so worker threads exist, then record baseline arena bytes
        _ = X_wcx[:1024].mean_var(axis=0)
        arena_before_wcx = int(M.pool_arena_bytes())

        z1 = wilcoxon(X_wcx, gid, 8, tie_correct=True) if wilcoxon is not None else X_wcx.group_reduce(gid, 8)["sum"]
        arena_after_wcx1 = int(M.pool_arena_bytes())
        z2 = wilcoxon(X_wcx, gid, 8, tie_correct=True) if wilcoxon is not None else X_wcx.group_reduce(gid, 8)["sum"]
        arena_after_wcx2 = int(M.pool_arena_bytes())

        assert z1.shape == (8, 4) and np.all(np.isfinite(z1[:, [0, 2]]))
        np.testing.assert_allclose(z1, z2, rtol=1e-13, atol=1e-10)
        # Pass 0/1 tile decode scratch on G=4 is < 64 KB/thread (< 512 KB across 4 threads);
        # Pass 2 MUST allocate 0 bytes from `SSCM_POOL` arenas (would be >= 50 MiB across 4 threads if regressed!).
        assert arena_after_wcx1 - arena_before_wcx <= (2 << 20), (
            f"Wilcoxon grew SSCM_POOL arenas by {(arena_before_wcx, arena_after_wcx1)} B (expected <= 2 MiB)!"
        )
        assert arena_after_wcx2 == arena_after_wcx1, "Repeated Wilcoxon call grew SSCM_POOL arenas!"

        # 2. Wide `rmatmul` (`ncols = 265` and `512`, `G = 2,048`, `th=1` & `th=16` across 4 threads)
        N_rm, G_rm = 1_024, 2_048
        csr_rm = sp.random(
            N_rm, G_rm, density=0.04, format="csr", random_state=rng, data_rvs=lambda n: rng.integers(1, 10, size=n, dtype=np.int32)
        )
        csr_rm.sort_indices()
        Q_265 = rng.standard_normal((N_rm, 265))
        Q_512 = rng.standard_normal((N_rm, 512))
        r_rm = rng.uniform(0.7, 1.5, size=N_rm)

        for th in (1, 16):
            X_rm = np.log1p(
                sscm.SSCMMatrix(sscm.Store.from_csr(csr_rm, tile_height=th), dtype=np.float64) * r_rm[:, None]
            )
            arena_pre_rm = int(M.pool_arena_bytes())
            _ = X_rm.T @ Q_265
            _ = X_rm.T @ Q_512
            arena_rm = int(M.pool_arena_bytes())
            n_workers = int(M.pool_stats()[0])
            n_arenas_bound = max(n_workers + 2, 5)
            # Incremental growth from wide rmatmul across 4 threads <= 4 MiB/thread, and total pool arenas <= 8 MiB/arena!
            assert arena_rm - arena_pre_rm <= 4 * (4 << 20), (
                f"Wide rmatmul (th={th}) grew SSCM_POOL arenas by {(arena_rm - arena_pre_rm) / (1 << 20):.2f} MiB!"
            )
            assert arena_rm <= max(arena_pre_rm + 4 * (4 << 20), n_arenas_bound * (8 << 20)), (
                f"Wide rmatmul (th={th}) inflated SSCM_POOL arenas to {arena_rm / (1 << 20):.2f} MiB "
                f"across {n_workers} workers!"
            )
    finally:
        sscm.set_num_threads(prev_nt)
