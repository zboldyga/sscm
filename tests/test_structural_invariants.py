"""Rigorous structural-invariant, adversarial `SSCMAUX\\x01`, mutation-safety, & cliff-boundary tests.

Covers:
1. Exhaustive intra-tile strict monotonicity (`0 <= sos[glo] < ... < sos[glo + U - 1] < G`) and global
   `[0 .. G)` bijection of `src_of_stored` across every store-creation and transformation entrypoint
   (`plan_layout` + `Store.from_csr`/`csc`/`coo`/`dense`, `Store.from_csr_chunks`, `convert_h5ad`,
   `Store.compact_subset`, `SSCMMatrix.copy()`, `AnnData._inplace_subset_obs`/`_var`, `Store.concat`)
   across `G in {1, 64, 65, 5000, 66000}`, `tile_height in {1, 16, 64}`, and both `SEF-64` and `MODE_RAW_I32` tiles.
2. Adversarial `SSCMAUX\\x01` corruption rejection (with valid recomputed `xxHash64` checksums) in BOTH
   `verify_checksum=False` and `verify_checksum=True` modes:
   (a) intra-tile swapped/descending pair (still a global bijection),
   (b) duplicate column across two tiles (each tile individually strictly ascending),
   (c) out-of-range column `>= G` or `< 0` (`RAW_I32`, `SEF64`, `DEAD_PACKED`),
   (d) `col_cuts` mismatch with `G` / `sos_sec`,
   (e) `row_nnz == 0` with `row_excess > 0`.
3. Planner geometry invariants (`_plan.py`) for ultra-sparse wide matrices vs denser scRNA/scATAC matrices.
4. In-place `writeable=True` NumPy array mutation safety across cached column maps and scale vectors.
5. Exact algorithmic cliff boundaries for `to_csr` (`R ~ 8192`, `G_out ~ 4096`), `pack_csr_tokens`,
   `rmatmul` (`ncols` up to `512`, 0-ULP panel/thread invariance, `65,537`-row `th=16` window crossing),
   and `group_reduce` (`G > 50k` L2 slabs + `UINT32_MAX` raw-sum overflow promotion).
"""

from __future__ import annotations

import struct
from pathlib import Path

import anndata as ad
import numpy as np
import pytest
import scipy.sparse as sp

import sscm
try:
    import sscm_methods
except ImportError:
    sscm_methods = None  # type: ignore[assignment]
try:
    import sscm_scverse
except ImportError:
    sscm_scverse = None  # type: ignore[assignment]
from sscm import CorruptFormatError
from sscm._lib import M
from sscm._plan import choose_tile_height, plan_layout
try:
    from sscm_torch._tensor import _cpu_pack_tokens
except ImportError:
    _cpu_pack_tokens = None  # type: ignore[assignment]
from .conformance.ref_decoder import (
    CorruptFormatError as RefCorruptError,
    decode_store_ref,
    xxh64_ref,
)


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------


def _rehash_stream(raw: bytes | bytearray) -> bytes:
    """Recompute payload `xxh64` (offset 48) and header `xxh64` (offset 56) on a 64B-framed SSCM stream."""
    b = bytearray(raw)
    assert len(b) >= 64
    pay_hash = xxh64_ref(memoryview(b)[64:])
    struct.pack_into("<Q", b, 48, pay_hash)
    hdr_hash = xxh64_ref(memoryview(b)[:56])
    struct.pack_into("<Q", b, 56, hdr_hash)
    return bytes(b)


def _replace_aux_section(aux_orig: bytes, sec_idx: int, new_sec: bytes) -> bytearray:
    """Replace section `sec_idx` (`0..6`) in a `SSCMAUX\\x01` stream and update `sec_len` + `payload_bytes`."""
    assert (len(new_sec) & 7) == 0, "SSCMAUX section length must be a multiple of 8 bytes"
    sec_len = list(struct.unpack_from("<7Q", aux_orig, 64 + 400))
    starts = [536]
    for ln in sec_len:
        starts.append(starts[-1] + int(ln))
    rebuilt = bytearray(aux_orig[: starts[sec_idx]] + new_sec + aux_orig[starts[sec_idx + 1] :])
    sec_len[sec_idx] = len(new_sec)
    struct.pack_into("<7Q", rebuilt, 64 + 400, *sec_len)
    struct.pack_into("<Q", rebuilt, 40, len(rebuilt) - 64)
    return rebuilt


def _put_bits_le(buf: bytearray, bit_pos: int, val: int, width: int) -> int:
    for b in range(width):
        if (val >> b) & 1:
            idx = bit_pos + b
            buf[idx >> 3] |= 1 << (idx & 7)
    return bit_pos + width


def _encode_sef64_seq(seq: np.ndarray, U: int) -> tuple[bytes, int]:
    """Pure-Python encoder matching `sscm_put_sef64` in `bitio.h` for crafting adversarial `Tile-SEF-64` runs."""
    k = int(len(seq))
    if k == 0 or k >= U:
        return b"", 0
    Z = U - k
    l = max(0, (Z // k).bit_length() - 1) if k > 0 else 0
    max_hq = Z >> l
    ncp = (k - 1) >> 6
    pcw = max_hq.bit_length() if (k > 64 and max_hq > 0) else 0
    total_bits = k * l + ncp * pcw + (k + max_hq if max_hq > 0 else 0)
    buf = bytearray((total_bits + 7) >> 3)
    pos = 0
    low_mask = (1 << l) - 1
    if l > 0:
        for j in range(k):
            zj = max(0, int(seq[j]) - j)
            pos = _put_bits_le(buf, pos, zj & low_mask, l)
    if pcw > 0:
        for c in range(ncp):
            idx = 64 * (c + 1)
            hq_c = max(0, int(seq[idx]) - idx) >> l
            pos = _put_bits_le(buf, pos, hq_c, pcw)
    if max_hq > 0:
        for j in range(k):
            zj = max(0, int(seq[j]) - j)
            hq = (zj >> l) if l > 0 else zj
            bit_idx = pos + j + hq
            buf[bit_idx >> 3] |= 1 << (bit_idx & 7)
        pos += k + max_hq
    assert pos == total_bits
    return bytes(buf), total_bits


def _build_sos_sef64_section(runs: list[np.ndarray], G: int, *, dead_cols: np.ndarray | None = None) -> bytes:
    """Build a valid-header Section 4 (`SSCM_SOS_SEF64` or `SSCM_SOS_SEF64_DEAD_PACKED`) byte blob."""
    mode = 0 if dead_cols is None else 1
    n_runs = len(runs)
    dead_bw = (G - 1).bit_length() if (dead_cols is not None and G > 1) else 0
    roff = [0]
    run_blobs: list[tuple[bytes, int]] = []
    for r_seq in runs:
        rb, rbits = _encode_sef64_seq(r_seq, G)
        run_blobs.append((rb, rbits))
        roff.append(roff[-1] + rbits)
    total_bits = roff[-1] + (len(dead_cols) * dead_bw if dead_cols is not None else 0)
    bits_bytes = ((total_bits + 63) >> 6) * 8
    bit_buf = bytearray(bits_bytes)
    cur = 0
    for _, (_, rbits) in enumerate(run_blobs):
        pass
    for r_seq in runs:
        rb, rbits = _encode_sef64_seq(r_seq, G)
        for b in range(rbits):
            if (rb[b >> 3] >> (b & 7)) & 1:
                bit_buf[(cur + b) >> 3] |= 1 << ((cur + b) & 7)
        cur += rbits
    if dead_cols is not None and dead_bw > 0:
        for dc in dead_cols:
            cur = _put_bits_le(bit_buf, cur, int(dc), dead_bw)
    assert cur == total_bits
    hdr = bytearray(16 + 8 * (n_runs + 1))
    hdr[0] = mode
    hdr[1] = n_runs
    hdr[2] = dead_bw
    struct.pack_into("<Q", hdr, 8, total_bits)
    for i, rv in enumerate(roff):
        struct.pack_into("<Q", hdr, 16 + 8 * i, rv)
    return bytes(hdr) + bytes(bit_buf)


def assert_store_sos_invariants(store: sscm.Store) -> None:
    """Verify strict intra-tile monotonicity and global `[0..G)` bijection of `src_of_stored`."""
    G = store.n_cols
    S = store.grid_cols
    cuts = store.col_cuts
    assert len(cuts) == S + 1
    assert cuts[0] == 0
    assert 0 <= cuts[S] <= G

    sos = store.src_of_stored
    sts = store.stored_of_src
    assert sos.shape == (G,) and sos.dtype == np.int32
    assert sts.shape == (G,) and sts.dtype == np.int32

    if G > 0:
        np.testing.assert_array_equal(np.sort(sos), np.arange(G, dtype=np.int32))
        np.testing.assert_array_equal(sts[sos], np.arange(G, dtype=np.int32))
        np.testing.assert_array_equal(sos[sts], np.arange(G, dtype=np.int32))

    # Critical invariant: within EVERY active grid column `s`, `src_of_stored[glo .. glo + U)` is strictly ascending!
    tile_u_sum = 0
    for s in range(S):
        glo, ghi = int(cuts[s]), int(cuts[s + 1])
        assert glo < ghi, f"Empty or inverted grid column {s}: [{glo}, {ghi})"
        tile_sos = sos[glo:ghi]
        assert int(tile_sos[0]) >= 0 and int(tile_sos[-1]) < G
        if len(tile_sos) > 1:
            diffs = np.diff(tile_sos)
            assert np.all(diffs > 0), f"Non-monotonic src_of_stored in tile {s}: min diff={diffs.min()}"
        tile_u_sum += ghi - glo

    assert tile_u_sum == int(cuts[S])
    assert tile_u_sum + (G - int(cuts[S])) == G
    if store.col_nnz_exact and G > int(cuts[S]):
        dead_cols = sos[int(cuts[S]) : G]
        np.testing.assert_array_equal(store.col_nnz[dead_cols], 0)
    store.validate(nthreads=2)


class _RepeatableChunkIterable:
    """Custom repeatable `Iterable` (not a `Sequence`) for testing 2-pass `Store.from_csr_chunks`."""

    def __init__(self, csr: sp.csr_matrix, step: int) -> None:
        self._csr = csr
        self._step = step
        self.passes = 0

    def __iter__(self):
        self.passes += 1
        for r0 in range(0, self._csr.shape[0], self._step):
            yield self._csr[r0 : min(r0 + self._step, self._csr.shape[0])]


# ---------------------------------------------------------------------------
# 1. Exhaustive Column-Ordering & Succinct `SSCMAUX\x01` Invariant Tests
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("G", [1, 64, 65, 5_000, 66_000])
@pytest.mark.parametrize("tile_height", [1, 16, 64])
def test_sos_intra_tile_monotonicity_across_widths_and_tile_height(G: int, tile_height: int) -> None:
    """Test `src_of_stored` strict intra-tile monotonicity across `G = 1..66,000` and `tile_height = 1, 16, 64`."""
    rng = np.random.default_rng(1000 + G * 7 + tile_height)
    N = 128 if G < 60_000 else 64
    nnz_per_row = min(G, 12 if G >= 65 else max(1, G // 2))

    rows_l = []
    cols_l = []
    vals_l = []
    # Leave ~10% dead (all-zero) columns and create ties in column density
    active_pool = np.arange(G, dtype=np.int32)
    if G >= 10:
        dead = rng.choice(G, size=max(2, G // 12), replace=False)
        active_pool = np.setdiff1d(active_pool, dead, assume_unique=True)

    for r in range(N):
        k = min(len(active_pool), int(rng.integers(0, nnz_per_row + 2)))
        if k > 0:
            c = rng.choice(active_pool, size=k, replace=False)
            v = rng.integers(1, 25, size=k, dtype=np.int32)
            rows_l.append(np.full(k, r, dtype=np.int32))
            cols_l.append(c)
            vals_l.append(v)

    csr = sp.coo_matrix(
        (
            np.concatenate(vals_l) if vals_l else np.zeros(0, dtype=np.int32),
            (
                np.concatenate(rows_l) if rows_l else np.zeros(0, dtype=np.int32),
                np.concatenate(cols_l) if cols_l else np.zeros(0, dtype=np.int32),
            ),
        ),
        shape=(N, G),
    ).tocsr()
    csr.sort_indices()

    st = sscm.Store.from_csr(csr, tile_height=tile_height, validate=True)
    assert_store_sos_invariants(st)
    if G <= 64 and G > 0:
        assert st.info["sos_mode"] == 2  # MODE_RAW_I32
    elif G >= 65 and st.nnz > 0:
        assert st.info["sos_mode"] in (0, 1)  # MODE_TILE_SEF64 / DEAD_PACKED

    X = sscm.SSCMMatrix(st, dtype=np.int32)
    got_csr = X.tocsr()
    assert got_csr.has_sorted_indices
    assert (got_csr != csr).nnz == 0


def test_sos_monotonicity_every_entrypoint_and_subset_compaction(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Test every creation, streaming, conversion, compaction, and AnnData subsetting entrypoint."""
    if sscm_scverse is not None:
        sscm_scverse.enable()
    rng = np.random.default_rng(202611)
    N, G = 96, 180
    dense = np.zeros((N, G), dtype=np.int32)
    for r in range(N):
        cols = rng.choice(G - 12, size=18, replace=False)  # trailing + scattered all-zero cols
        dense[r, cols] = rng.integers(1, 40, size=18, dtype=np.int32)
    # Create exact column-nnz ties at cols 3, 4, 5
    dense[:, 3:6] = 0
    dense[:10, 3] = 2
    dense[10:20, 4] = 2
    dense[20:30, 5] = 2
    # All-zero row
    dense[7, :] = 0

    csr = sp.csr_matrix(dense)
    csc = csr.tocsc()
    coo = csr.tocoo()

    # 1. Explicit `plan_layout` + `Store.from_csr` / `Store.from_any` (CSC, COO, dense) + forced `MODE_RAW_I32`
    lay = plan_layout(
        np.asarray(csr.getnnz(axis=0), dtype=np.int64),
        np.asarray(csr.sum(axis=0)).ravel(),
        n_rows=N,
        cut_step=32,
        tile_height=1,
    )
    assert len(lay.src_of_stored) == G
    for s in range(lay.grid_cols):
        t_sos = lay.src_of_stored[lay.col_cuts[s] : lay.col_cuts[s + 1]]
        if len(t_sos) > 1:
            assert np.all(np.diff(t_sos) > 0)
    st_csr = sscm.Store.from_csr(csr, cut_step=32, tile_height=1, validate=True)
    st_csc = sscm.Store.from_any(csc, cut_step=32, tile_height=16, validate=True)
    st_coo = sscm.Store.from_any(coo, cut_step=32, tile_height=1, validate=True)
    st_den = sscm.SSCMMatrix(dense, tile_height=16, validate=True).store
    for st in (st_csr, st_csc, st_coo, st_den):
        assert_store_sos_invariants(st)
        m_chk = sscm.SSCMMatrix(st, dtype=np.int32)
        np.testing.assert_array_equal(m_chk.toarray(), dense)
        # Regression check: `axis_nnz(axis=1)` / `getnnz(axis=1)` / `count_nonzero(axis=1)` on `tile_height > 1` (`N != G`)
        # must return per-row `[N]`, NEVER falling through into `col_nnz` `[G]`!
        exp_r_nnz = np.count_nonzero(dense, axis=1)
        exp_c_nnz = np.count_nonzero(dense, axis=0)
        np.testing.assert_array_equal(m_chk.axis_nnz(axis=1), exp_r_nnz)
        np.testing.assert_array_equal(m_chk.axis_nnz(axis=0), exp_c_nnz)
        np.testing.assert_array_equal(m_chk.getnnz(axis=1), exp_r_nnz)
        np.testing.assert_array_equal(m_chk.count_nonzero(axis=1), exp_r_nnz)
        np.testing.assert_array_equal(m_chk.T.axis_nnz(axis=0), exp_r_nnz)
        np.testing.assert_array_equal(m_chk.T.axis_nnz(axis=1), exp_c_nnz)

    monkeypatch.setenv("SSCM_AUX_SOS_MODE", "raw")
    st_raw_forced = sscm.Store.from_csr(csr, tile_height=16, validate=True)
    assert st_raw_forced.info["sos_mode"] == 2
    assert_store_sos_invariants(st_raw_forced)
    monkeypatch.delenv("SSCM_AUX_SOS_MODE")

    # 2. 2-pass `Store.from_csr_chunks`: list, tuple, repeatable Iterable class, and zero-arg Callable
    ch_list = [csr[i : i + 25] for i in range(0, N, 25)]
    ch_iter = _RepeatableChunkIterable(csr, 25)
    st_ch_list = sscm.Store.from_csr_chunks(ch_list, tile_height=16, validate=True)
    st_ch_tuple = sscm.Store.from_csr_chunks(tuple(ch_list), tile_height=1, validate=True)
    st_ch_iter = sscm.Store.from_csr_chunks(ch_iter, tile_height=16, validate=True)
    st_ch_call = sscm.Store.from_csr_chunks(
        lambda: (csr[i : i + 25] for i in range(0, N, 25)), tile_height=1, validate=True
    )
    assert ch_iter.passes == 2
    for st in (st_ch_list, st_ch_tuple, st_ch_iter, st_ch_call):
        assert_store_sos_invariants(st)
        np.testing.assert_array_equal(sscm.SSCMMatrix(st, dtype=np.int32).toarray(), dense)

    # 3. `convert_h5ad` on both CSR `.h5ad` and dense `.h5ad`
    h5_csr_in = tmp_path / "in_csr.h5ad"
    h5_den_in = tmp_path / "in_den.h5ad"
    h5_csr_out = tmp_path / "out_csr.h5ad"
    h5_den_out = tmp_path / "out_den.h5ad"
    ad.AnnData(X=csr).write_h5ad(h5_csr_in)
    ad.AnnData(X=dense).write_h5ad(h5_den_in)
    sscm.write(h5_csr_out, h5_csr_in, chunk_rows=30, tile_height=16, validate=True)
    sscm.write(h5_den_out, h5_den_in, chunk_rows=30, tile_height=16, validate=True)
    for out_p in (h5_csr_out, h5_den_out):
        loaded = ad.read_h5ad(out_p)
        assert_store_sos_invariants(loaded.X.store)
        np.testing.assert_array_equal(loaded.X.toarray(), dense)

    # 4. `compact` / `.copy()` / `AnnData._inplace_subset_obs` & `_var` / `Store.concat`
    for base_st in (st_csr, st_csc, st_raw_forced):
        X = sscm.SSCMMatrix(base_st, dtype=np.int32)
        col_cases = [
            np.arange(0, 90, 2, dtype=np.int64),  # sorted cols
            rng.permutation(G)[:75].astype(np.int64),  # unsorted/permuted cols
            np.arange(G) % 3 == 0,  # boolean mask
            np.array([4], dtype=np.int64),  # single col
            np.array([G - 1, G - 2, G - 3], dtype=np.int64),  # all-zero cols!
        ]
        row_sel = rng.permutation(N)[:45].astype(np.int64)
        for c_sel in col_cases:
            comp = X[row_sel][:, c_sel].copy()
            assert_store_sos_invariants(comp.store)
            exp = dense[row_sel][:, c_sel]
            np.testing.assert_array_equal(comp.toarray(), exp)

        adata = ad.AnnData(X=X.astype(np.float64))
        adata._inplace_subset_obs(row_sel)
        assert not adata.X.is_view
        assert_store_sos_invariants(adata.X.store)
        adata._inplace_subset_var(col_cases[1])
        assert not adata.X.is_view
        assert_store_sos_invariants(adata.X.store)
        np.testing.assert_array_equal(adata.X.toarray(), dense[row_sel][:, col_cases[1]])

    merged = sscm.Store.concat(
        [st_csr, st_coo],
        shard_cols=[np.arange(G, dtype=np.int64), np.arange(G, dtype=np.int64)],
        n_cols=G,
        validate=True,
    )
    assert_store_sos_invariants(merged)
    np.testing.assert_array_equal(sscm.SSCMMatrix(merged, dtype=np.int32).toarray(), np.vstack([dense, dense]))


# ---------------------------------------------------------------------------
# 2. Adversarial `SSCMAUX\x01` Corruption Tests (`verify_checksum=False` & `True`)
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("verify_checksum", [False, True])
def test_adversarial_aux_corruptions_rejected_in_both_checksum_modes(
    verify_checksum: bool, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Verify (a)-(e) `SSCMAUX\\x01` structural corruptions are rejected even when `verify_checksum=False`."""
    rng = np.random.default_rng(4242)

    # Store 1 (`MODE_RAW_I32` with >= 2 grid columns via dense head + ultra-sparse tail, row 3 all-zero!)
    arr_small = np.zeros((64, 128), dtype=np.uint32)
    arr_small[:, :24] = rng.integers(10, 80, size=(64, 24), dtype=np.uint32)  # dense high-count head
    for c_tail in range(24, 128):
        arr_small[rng.choice(64, size=2, replace=False), c_tail] = 1  # ~3% sparse binary tail
    arr_small[3, :] = 0  # empty row: row_nnz[3] == 0
    monkeypatch.setenv("SSCM_AUX_SOS_MODE", "raw")
    st_small = sscm.Store.from_csr(sp.csr_matrix(arr_small), cut_step=24, validate=True)
    monkeypatch.delenv("SSCM_AUX_SOS_MODE")
    assert st_small.grid_cols >= 2 and st_small.info["sos_mode"] == 2
    d_small = bytes(st_small.framed_data_view())
    a_small = bytes(st_small.framed_aux_view())

    # Store 2 (`G = 140 > 64`, `MODE_TILE_SEF64`, >= 2 grid columns, trailing dead columns!)
    arr_sef = np.zeros((64, 140), dtype=np.uint32)
    arr_sef[:, :24] = rng.integers(10, 80, size=(64, 24), dtype=np.uint32)
    for c_tail in range(24, 130):
        arr_sef[rng.choice(64, size=2, replace=False), c_tail] = 1
    arr_sef[:, 130:] = 0  # 10 dead columns; G=140 is not a power of 2 (`dead_bw = 8`, max 255 >= 140)
    arr_sef[3, :] = 0
    st_sef = sscm.Store.from_csr(sp.csr_matrix(arr_sef), cut_step=32, validate=True)
    assert st_sef.grid_cols >= 2 and st_sef.info["sos_mode"] == 0
    d_sef = bytes(st_sef.framed_data_view())
    a_sef = bytes(st_sef.framed_aux_view())

    def _assert_rejected(d_raw: bytes | bytearray, a_raw: bytes | bytearray) -> None:
        d_rh = _rehash_stream(d_raw)
        a_rh = _rehash_stream(a_raw)
        with pytest.raises((CorruptFormatError, ValueError)):
            sscm.Store(d_rh, a_rh, verify_checksum=verify_checksum)
        if verify_checksum:
            with pytest.raises(RefCorruptError):
                decode_store_ref(d_rh, a_rh)

    def _raw_sos_bytes(sos_arr: np.ndarray) -> bytes:
        hdr = bytearray(16)
        hdr[0] = 2  # SSCM_SOS_RAW_I32
        body = np.asarray(sos_arr, dtype="<i4").tobytes()
        pad = b"\x00" * ((8 - (len(body) & 7)) & 7)
        return bytes(hdr) + body + pad

    # (a) Swapped/descending pair INSIDE a single tile (still a global bijection of 0..G-1!)
    sos_swap = st_small.src_of_stored.copy()
    assert st_small.col_cuts[1] - st_small.col_cuts[0] >= 2
    sos_swap[0], sos_swap[1] = sos_swap[1], sos_swap[0]
    _assert_rejected(d_small, _replace_aux_section(a_small, 4, _raw_sos_bytes(sos_swap)))

    # Also test (a) in `MODE_TILE_SEF64`: swap low bits of first 2 cols in run 0 when they share high quotient!
    cuts_sef = st_sef.col_cuts
    sos_sef = st_sef.src_of_stored.copy()
    runs_orig = [sos_sef[cuts_sef[s] : cuts_sef[s + 1]] for s in range(st_sef.grid_cols)]
    if cuts_sef[-1] < st_sef.n_cols:
        runs_orig.append(sos_sef[cuts_sef[-1] :])
    # Craft descending low-bit pair inside run 0 (`k=24, U=140 => l=2`: `seq=[2, 1, ...]` has `z=[2, 0, ...]`
    # with valid non-decreasing `hq=[0, 0, ...]` that decodes to `2 > 1`, violating intra-tile monotonicity!)
    bad_run0 = np.arange(len(runs_orig[0]), dtype=np.int32)
    bad_run0[0] = 2
    bad_run0[1] = 1
    bad_run0[2] = 3
    _assert_rejected(d_sef, _replace_aux_section(a_sef, 4, _build_sos_sef64_section([bad_run0, *runs_orig[1:]], 140)))

    # (b) Duplicate column ACROSS two tiles (each tile is individually strictly ascending!)
    sos_dup_raw = st_small.src_of_stored.copy()
    c1 = int(st_small.col_cuts[1])
    c2 = int(st_small.col_cuts[2])
    tile1_dup = np.arange(int(sos_dup_raw[0]), int(sos_dup_raw[0]) + (c2 - c1), dtype=np.int32)
    sos_dup_raw[c1:c2] = tile1_dup  # strictly ascending in tile 1, but collides with sos_dup_raw[0] in tile 0!
    _assert_rejected(d_small, _replace_aux_section(a_small, 4, _raw_sos_bytes(sos_dup_raw)))

    runs_dup_sef = [r.copy() for r in runs_orig]
    k1 = len(runs_dup_sef[1])
    runs_dup_sef[1] = np.arange(int(runs_dup_sef[0][0]), int(runs_dup_sef[0][0]) + k1, dtype=np.int32)
    _assert_rejected(d_sef, _replace_aux_section(a_sef, 4, _build_sos_sef64_section(runs_dup_sef, 140)))

    # (c) Out-of-range column `>= G` or `< 0` (`RAW_I32` and `SEF64_DEAD_PACKED`)
    for bad_col in (st_small.n_cols, 999, -1):
        sos_oor = st_small.src_of_stored.copy()
        sos_oor[0] = bad_col
        _assert_rejected(d_small, _replace_aux_section(a_small, 4, _raw_sos_bytes(sos_oor)))

    dead_oor = sos_sef[cuts_sef[-1] :].copy()[::-1]  # unsorted dead cols -> DEAD_PACKED (`dead_bw = 8`)
    dead_oor[0] = 140  # == G (fits in 8 bits, out of range `[0, 140)`)
    sec4_dead_oor = _build_sos_sef64_section(runs_orig[: st_sef.grid_cols], 140, dead_cols=dead_oor)
    _assert_rejected(d_sef, _replace_aux_section(a_sef, 4, sec4_dead_oor))

    # (d) `col_cuts` mismatch with `G` / `sos_sec`
    a_cut0 = bytearray(a_small)
    struct.pack_into("<i", a_cut0, 64 + 16, 1)  # cuts[0] == 1 != 0
    _assert_rejected(d_small, a_cut0)

    a_cut_gt_g = bytearray(a_small)
    struct.pack_into("<i", a_cut_gt_g, 64 + 16 + 4 * st_small.grid_cols, st_small.n_cols + 1)  # cuts[S] > G
    _assert_rejected(d_small, a_cut_gt_g)

    a_cut_trail = bytearray(a_small)
    struct.pack_into("<i", a_cut_trail, 64 + 16 + 4 * (st_small.grid_cols + 1), st_small.n_cols)  # trailing cut != 0
    _assert_rejected(d_small, a_cut_trail)

    a_cut_sos_mismatch = bytearray(a_sef)
    struct.pack_into("<i", a_cut_sos_mismatch, 64 + 16 + 4 * st_sef.grid_cols, 140)  # disagrees with sos_sec runs
    _assert_rejected(d_sef, a_cut_sos_mismatch)

    # (e) `row_nnz == 0` with `row_excess > 0` (row 3 in `st_small` has `row_nnz[3] == 0`)
    assert int(st_small.row_nnz_stored[3]) == 0
    # Replace section 2 (`rexc_pfor`) with valid `PFOR_CONST` (`const_val = 5 > 0` across all rows, including row 3!)
    bad_cexc_const = struct.pack("<3QBBBBBBBB", st_small.grid_rows, st_small.grid_rows, 5, 0, 0, 0, 0, 0, 0, 0, 0)
    _assert_rejected(d_small, _replace_aux_section(a_small, 2, bad_cexc_const))

    # Also test non-constant `PFOR_U24` where ONLY empty row 3 has `row_excess[3] = 1`!
    pfor_u24 = bytearray(32 + 8 + 8)
    struct.pack_into("<3Q", pfor_u24, 0, st_small.grid_rows, st_small.grid_rows, 40)
    pfor_u24[24] = 1  # SSCM_PFOR_U24
    struct.pack_into("<Q", pfor_u24, 32, 1 << 33)  # bit_off=0, b_base=1, has_exc=0, mn=0
    pfor_u24[40] = 1 << 3  # delta=1 at row 3 (`row_nnz[3] == 0`), 0 everywhere else!
    _assert_rejected(d_small, _replace_aux_section(a_small, 2, bytes(pfor_u24)))


# ---------------------------------------------------------------------------
# 3. Planner Geometry Invariants (`_plan.py`)
# ---------------------------------------------------------------------------


def test_planner_ultrasparse_wide_vs_dense_geometry_invariants() -> None:
    """Verify ultra-sparse wide matrices choose `tile_height > 1` AND cap `grid_cols` above split floor."""
    import sscm._plan as _plan_mod

    split_nnz_floor = float(
        getattr(_plan_mod, "_GRID_ROW_SPLIT_NNZ_FLOOR", getattr(_plan_mod, "_TR_SPLIT_NNZ_FLOOR", 640.0))
    )
    rng = np.random.default_rng(77)

    # 1. Ultra-sparse wide (`N = 32,768, G = 65,536, ~4 nnz/row`): models subcellular spatial / scCUT&Tag
    N_uw, G_uw = 32_768, 65_536
    total_nnz_uw = N_uw * 4
    th_uw = choose_tile_height(N_uw, G_uw, total_nnz_uw)
    assert th_uw >= 16, f"Expected tile_height >= 16 on ultra-sparse wide 32k x 65k, got {th_uw}"

    rows_uw = np.repeat(np.arange(N_uw, dtype=np.int32), 4)
    # Power-law skewed columns so naive splitter would want many tiles without split floor
    probs = (np.arange(1, G_uw + 1, dtype=np.float64) ** -0.85)
    probs /= probs.sum()
    cols_uw = rng.choice(G_uw, size=total_nnz_uw, replace=True, p=probs).astype(np.int32)
    vals_uw = rng.integers(1, 6, size=total_nnz_uw, dtype=np.int32)
    csr_uw = sp.coo_matrix((vals_uw, (rows_uw, cols_uw)), shape=(N_uw, G_uw)).tocsr()
    csr_uw.sum_duplicates()

    st_uw = sscm.Store.from_csr(csr_uw)
    lay_uw = st_uw.layout
    assert lay_uw.tile_height >= 16
    n_gr = (N_uw + lay_uw.tile_height - 1) // lay_uw.tile_height
    avg_gr_nnz = float(csr_uw.nnz) / float(n_gr)
    assert avg_gr_nnz <= split_nnz_floor
    # Because `avg_gr_nnz <= split_nnz_floor`, width cap is NOT forced to 4096/32768:
    # the sparse tail stays in a single wide tile (`> 32,768` cols) and `grid_cols <= 4` (not 16+!).
    assert lay_uw.grid_cols <= 4, f"Planner over-split skewed ultra-sparse wide matrix into {lay_uw.grid_cols} tiles"
    assert int(np.diff(lay_uw.col_cuts).max()) > 32_768

    # Uniform ultra-sparse wide (`32,768 x 65,536`, `~4 nnz/row`): collapses to `grid_cols == 1`!
    cols_unif = rng.integers(0, G_uw, size=total_nnz_uw, dtype=np.int32)
    csr_unif = sp.coo_matrix((vals_uw, (rows_uw, cols_unif)), shape=(N_uw, G_uw)).tocsr()
    csr_unif.sum_duplicates()
    lay_unif = sscm.Store.from_csr(csr_unif).layout
    assert lay_unif.tile_height >= 16
    assert lay_unif.grid_cols == 1
    assert int(lay_unif.col_cuts[1]) > 32_768

    # 2. Denser scRNA / scATAC regime (`N = 4,096, G = 16,384, ~320 nnz/row`) keeps `tile_height == 1` & fine tiles
    N_d, G_d = 4_096, 16_384
    nnz_d = N_d * 320
    assert choose_tile_height(N_d, G_d, nnz_d) == 1
    rows_d = np.repeat(np.arange(N_d, dtype=np.int32), 320)
    p_d = (np.arange(1, G_d + 1, dtype=np.float64) ** -0.95)
    p_d /= p_d.sum()
    cols_d = rng.choice(G_d, size=nnz_d, replace=True, p=p_d).astype(np.int32)
    vals_d = rng.integers(1, 40, size=nnz_d, dtype=np.int32)
    csr_d = sp.coo_matrix((vals_d, (rows_d, cols_d)), shape=(N_d, G_d)).tocsr()
    csr_d.sum_duplicates()
    lay_d = sscm.Store.from_csr(csr_d).layout
    assert lay_d.tile_height == 1
    assert lay_d.grid_cols >= 4


# ---------------------------------------------------------------------------
# 4. In-Place NumPy Array Mutation Safety Across Cached Views & Column Maps
# ---------------------------------------------------------------------------


def test_inplace_numpy_array_mutation_safety_on_cached_views_and_colmaps() -> None:
    """Mutate `col_idx[0]`, `col_scale[0]`, `c_post[0]`, and `r_post[0]` in-place between ops; assert zero stale cache."""
    rng = np.random.default_rng(909)
    dense = rng.poisson(2.5, size=(64, 128)).astype(np.int32)
    # Ensure col 5 and col 97 differ clearly
    dense[:, 5] = 1
    dense[:, 97] = 11
    X_raw = sscm.SSCMMatrix(sscm.Store.from_csr(sp.csr_matrix(dense), cut_step=32), dtype=np.float64)

    # 1. In-place mutation of `writeable=True` `col_idx` (exercises C `CoreStore` `xxh64 + memcmp` col-map cache!)
    col_idx = np.array([5, 10, 25, 60, 100], dtype=np.int64)
    assert col_idx.flags.writeable
    W_sub = rng.standard_normal((5, 4))
    Q_sub = rng.standard_normal((64, 4))

    np.testing.assert_allclose(X_raw[:, col_idx].tocsr().toarray(), dense[:, col_idx])
    np.testing.assert_allclose(X_raw[:, col_idx].toarray(), dense[:, col_idx])
    np.testing.assert_allclose(X_raw[:, col_idx] @ W_sub, dense[:, col_idx] @ W_sub)
    np.testing.assert_allclose(X_raw[:, col_idx].T @ Q_sub, dense[:, col_idx].T @ Q_sub)

    # Mutate `col_idx[0]` in-place at the SAME `id(col_idx)` and data pointer!
    orig_ptr = col_idx.ctypes.data
    col_idx[0] = 97
    assert col_idx.ctypes.data == orig_ptr
    np.testing.assert_allclose(X_raw[:, col_idx].tocsr().toarray(), dense[:, col_idx])
    np.testing.assert_allclose(X_raw[:, col_idx].toarray(), dense[:, col_idx])
    np.testing.assert_allclose(X_raw[:, col_idx] @ W_sub, dense[:, col_idx] @ W_sub)
    np.testing.assert_allclose(X_raw[:, col_idx].T @ Q_sub, dense[:, col_idx].T @ Q_sub)
    np.testing.assert_allclose(X_raw[:, col_idx].mean_var(axis=0)[0], dense[:, col_idx].mean(axis=0))

    # 2. In-place mutation of `col_scale` (`OP_COLMUL` inside `log1p`), `c_post`, and `r_post`
    col_scale = np.full(128, 0.5, dtype=np.float64)
    c_post = np.full(128, 2.0, dtype=np.float64)
    r_post = np.full(64, 1.25, dtype=np.float64)
    W_full = rng.standard_normal((128, 3))

    def _eval_both():
        m_sscm = (np.log1p(X_raw * col_scale[None, :]) * c_post[None, :]) * r_post[:, None]
        m_ref = (np.log1p(dense.astype(np.float64) * col_scale[None, :]) * c_post[None, :]) * r_post[:, None]
        np.testing.assert_allclose(m_sscm.tocsr().toarray(), m_ref, rtol=1e-12, atol=1e-12)
        np.testing.assert_allclose(m_sscm.toarray(), m_ref, rtol=1e-12, atol=1e-12)
        np.testing.assert_allclose(m_sscm @ W_full, m_ref @ W_full, rtol=1e-11, atol=1e-11)
        np.testing.assert_allclose(m_sscm.mean_var(axis=0)[0], m_ref.mean(axis=0), rtol=1e-12, atol=1e-12)

    _eval_both()
    col_scale[0] = 7.5
    _eval_both()
    c_post[0] = -3.25
    _eval_both()
    r_post[0] = 4.0
    _eval_both()


# ---------------------------------------------------------------------------
# 5. Exact Algorithmic Cliff Boundaries (`to_csr`, `pack_csr_tokens`, `rmatmul`, `group_reduce`)
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("tile_height", [1, 16])
def test_to_csr_and_pack_tokens_cliff_boundaries(tile_height: int) -> None:
    """Exercise `R in {256, 8191, 8192, 8193, 10240}` x `G_out in {2000, 4096, 4097, 10000}` across RAW/LUT/INLINE."""
    rng = np.random.default_rng(5150 + tile_height)
    N, G = 10_300, 10_100
    nnz_per_row = 6
    rows = np.repeat(np.arange(N, dtype=np.int32), nnz_per_row)
    cols = rng.integers(0, G, size=N * nnz_per_row, dtype=np.int32)
    vals = rng.integers(1, 15, size=N * nnz_per_row, dtype=np.int32)
    csr_raw = sp.coo_matrix((vals, (rows, cols)), shape=(N, G)).tocsr()
    csr_raw.sum_duplicates()
    csr_raw.sort_indices()

    st = sscm.Store.from_csr(csr_raw, tile_height=tile_height)
    r_scale = rng.uniform(0.5, 2.0, size=N)
    c_scale = rng.uniform(0.5, 2.0, size=G)

    X_raw = sscm.SSCMMatrix(st, dtype=np.float32)
    X_lut = np.log1p(sscm.SSCMMatrix(st, dtype=np.float64) * r_scale[:, None]).astype(np.float32)
    X_inl = np.log1p((sscm.SSCMMatrix(st, dtype=np.float64) * r_scale[:, None]) * c_scale[None, :]).astype(np.float32)

    # Critical cliff combinations covering R around 8192 and G_out around 4096
    row_counts = (256, 8191, 8192, 8193, 10_240)
    col_counts = (2000, 4096, 4097, 10_000)

    for R in row_counts:
        r_sel = rng.choice(N, size=R, replace=False).astype(np.int64)
        r_sel.sort()
        G_out = col_counts[R % len(col_counts)]
        c_sorted = np.sort(rng.choice(G, size=G_out, replace=False)).astype(np.int64)

        got_raw = X_raw[r_sel][:, c_sorted].tocsr()
        ref_raw = csr_raw[r_sel][:, c_sorted].astype(np.float32)
        assert got_raw.has_sorted_indices
        np.testing.assert_array_equal(got_raw.indptr, ref_raw.indptr)
        np.testing.assert_array_equal(got_raw.indices, ref_raw.indices)
        np.testing.assert_array_equal(got_raw.data, ref_raw.data)

    # Also test unsorted cols, duplicate cols, LUT, and INLINE right on the (8193, 4097) cliff!
    r_cliff = rng.permutation(N)[:8193].astype(np.int64)
    c_unsorted = rng.choice(G, size=4097, replace=False).astype(np.int64)
    c_dup = c_unsorted.copy()
    c_dup[10:20] = c_dup[0:10]  # 10 duplicate columns!

    for c_sel in (c_unsorted, c_dup):
        ref_sub = csr_raw[r_cliff][:, c_sel].tocsr()
        ref_sub.sort_indices()
        got_u = X_raw[r_cliff][:, c_sel].tocsr()
        assert got_u.has_sorted_indices
        np.testing.assert_array_equal(got_u.indptr, ref_sub.indptr)
        np.testing.assert_array_equal(got_u.indices, ref_sub.indices)
        np.testing.assert_array_equal(got_u.data, ref_sub.data.astype(np.float32))

    # LUT and INLINE at (8192, 4096) and (8193, 4097)
    for R_t, G_t in ((8192, 4096), (8193, 4097)):
        rs_t = np.arange(R_t, dtype=np.int64)
        cs_t = np.arange(G_t, dtype=np.int64)
        base_sub = csr_raw[rs_t][:, cs_t].tocsr()
        r_ids = np.repeat(np.arange(R_t, dtype=np.int64), np.diff(base_sub.indptr))

        got_l = X_lut[rs_t][:, cs_t].tocsr()
        exp_l = np.log1p(base_sub.data.astype(np.float64) * r_scale[rs_t[r_ids]]).astype(np.float32)
        np.testing.assert_allclose(got_l.data, exp_l, rtol=1e-6, atol=1e-6)

        got_i = X_inl[rs_t][:, cs_t].tocsr()
        exp_i = np.log1p(
            (base_sub.data.astype(np.float64) * r_scale[rs_t[r_ids]]) * c_scale[cs_t[base_sub.indices]]
        ).astype(np.float32)
        np.testing.assert_allclose(got_i.data, exp_i, rtol=1e-6, atol=1e-6)

    if _cpu_pack_tokens is None:
        return
    # `pack_csr_tokens` via `_cpu_pack_tokens` (`max_tokens=None`, `max_tokens=3` truncation, `max_tokens=0`)
    tok_rows = np.arange(256, dtype=np.int64)
    for max_tok in (None, 3, 0):
        res_tok = _cpu_pack_tokens(X_lut, tok_rows, max_tok)
        ids, vals_t, lens = (
            (res_tok.col_ids, res_tok.values, res_tok.lengths)
            if hasattr(res_tok, "col_ids")
            else res_tok
        )
        ref_t = X_lut[tok_rows].tocsr()
        assert ids.shape[0] == 256 and vals_t.shape == ids.shape and len(lens) == 256
        for b in range(256):
            p0, p1 = int(ref_t.indptr[b]), int(ref_t.indptr[b + 1])
            raw_ids = ref_t.indices[p0:p1]
            raw_vals = ref_t.data[p0:p1]
            exp_len = min(p1 - p0, ids.shape[1])
            assert int(lens[b]) == exp_len
            if exp_len == p1 - p0:
                np.testing.assert_array_equal(ids[b, :exp_len], raw_ids)
                np.testing.assert_allclose(vals_t[b, :exp_len], raw_vals, rtol=1e-6, atol=1e-6)
            elif exp_len > 0:
                top_ord = np.lexsort((raw_ids, -raw_vals))[:exp_len]
                np.testing.assert_array_equal(ids[b, :exp_len], raw_ids[top_ord])
                np.testing.assert_allclose(vals_t[b, :exp_len], raw_vals[top_ord], rtol=1e-6, atol=1e-6)
            if exp_len < ids.shape[1]:
                np.testing.assert_array_equal(ids[b, exp_len:], -1)
                np.testing.assert_array_equal(vals_t[b, exp_len:], 0.0)


def test_rmatmul_cliff_widths_strided_0ulp_invariance_and_65537_th16_window() -> None:
    """Verify `X.T @ Q` across `ncols in {1,32,64,65,128,129,165,265,512}`, strided `Q`, 0-ULP panel/thread
    invariance, and `tile_height=16` `65,537`-row subsets crossing the 16-bit `ro_rel` window boundary.
    """
    rng = np.random.default_rng(7070)
    N, G = 160, 192
    csr = sp.random(
        N, G, density=0.12, format="csr", random_state=rng, data_rvs=lambda n: rng.integers(1, 20, size=n, dtype=np.int32)
    )
    csr.sort_indices()
    r_sc = rng.uniform(0.6, 1.7, size=N)
    c_sc = rng.uniform(0.7, 1.5, size=G)
    Q_512 = rng.standard_normal((N, 512))

    for th in (1, 16):
        st = sscm.Store.from_csr(csr, tile_height=th, cut_step=48)
        X_raw = sscm.SSCMMatrix(st, dtype=np.float64)
        X_lut = np.log1p(X_raw * r_sc[:, None])
        X_inl = np.log1p((X_raw * r_sc[:, None]) * c_sc[None, :])

        for mat in (X_raw, X_lut, X_inl):
            ref_dense = mat.toarray()
            prev_t = sscm.get_num_threads()
            try:
                sscm.set_num_threads(4)
                z_512 = np.asarray(mat.T @ Q_512)
                np.testing.assert_allclose(z_512, ref_dense.T @ Q_512, rtol=1e-12, atol=1e-11)

                # Width cliffs + 0-ULP exact panel invariance (`(X.T @ Q_512)[:, :K] == X.T @ Q_512[:, :K]`)!
                for K in (1, 32, 64, 65, 128, 129, 165, 265, 512):
                    q_contig = np.ascontiguousarray(Q_512[:, :K])
                    z_k = np.asarray(mat.T @ q_contig)
                    np.testing.assert_array_equal(z_k, z_512[:, :K])

                # Non-contiguous strided `Q[:, :65]` and `Q_2x[::2, :65]`
                q_col_slice = Q_512[:, :65]
                assert not q_col_slice.flags.c_contiguous
                np.testing.assert_array_equal(np.asarray(mat.T @ q_col_slice), z_512[:, :65])

                q_row_strided_src = rng.standard_normal((2 * N, 65))
                q_row_strided = q_row_strided_src[::2, :]
                assert not q_row_strided.flags.c_contiguous
                np.testing.assert_array_equal(
                    np.asarray(mat.T @ q_row_strided),
                    np.asarray(mat.T @ np.ascontiguousarray(q_row_strided)),
                )

                # 0-ULP thread-count invariance (`threads=1` vs `threads=8`)
                sscm.set_num_threads(1)
                z_t1 = np.asarray(mat.T @ np.ascontiguousarray(Q_512[:, :165]))
                sscm.set_num_threads(8)
                z_t8 = np.asarray(mat.T @ np.ascontiguousarray(Q_512[:, :165]))
                np.testing.assert_array_equal(z_t1, z_t8)
            finally:
                sscm.set_num_threads(prev_t)

        # Row subsets on `tile_height == 16` (sorted, unsorted, duplicate)
        if th == 16:
            sub_cases = [
                np.sort(rng.choice(N, size=55, replace=False)).astype(np.int64),
                rng.permutation(N)[:73].astype(np.int64),
                np.concatenate([rng.choice(N, size=40, replace=False), np.array([0, 0, 15, 15, 31])]).astype(np.int64),
            ]
            for r_sub in sub_cases:
                q_sub = rng.standard_normal((len(r_sub), 165))
                got_s = np.asarray(X_lut[r_sub].T @ q_sub)
                ref_s = X_lut[r_sub].toarray().T @ q_sub
                np.testing.assert_allclose(got_s, ref_s, rtol=1e-12, atol=1e-11)

    # `65,537` rows on a `70,000`-row `tile_height=16` store crossing the 16-bit `ro_rel` (`65,536`) boundary!
    N_big, G_big = 70_000, 32
    rows_b = np.arange(N_big, dtype=np.int32)
    cols_b = (rows_b * 7) % G_big
    vals_b = (rows_b % 9 + 1).astype(np.int32)
    csr_big = sp.csr_matrix((vals_b, (rows_b, cols_b)), shape=(N_big, G_big))
    st_big = sscm.Store.from_csr(csr_big, tile_height=16)
    assert st_big.tile_height == 16

    X_big = np.log1p(sscm.SSCMMatrix(st_big, dtype=np.float64) * 0.5)
    # Unsorted + duplicate subset of length 65,537 (> 65,536!) so `ro_rel` exceeds uint16_t max
    sel_65k = np.empty(65_537, dtype=np.int64)
    sel_65k[:65_535] = np.arange(69_999, 69_999 - 65_535, -1, dtype=np.int64)
    sel_65k[65_535] = 69_999  # duplicate of index 0, separated by 65,535 positions!
    sel_65k[65_536] = 0
    Q_big = rng.standard_normal((65_537, 65))

    got_65k = np.asarray(X_big[sel_65k].T @ Q_big)
    ref_csr_big = np.log1p(csr_big.astype(np.float64) * 0.5)
    ref_65k = np.asarray(ref_csr_big[sel_65k].T @ Q_big)
    np.testing.assert_allclose(got_65k, ref_65k, rtol=1e-12, atol=1e-10)


@pytest.mark.parametrize("tile_height", [1, 16])
def test_group_reduce_wide_l2_slabs_and_u32_raw_sum_overflow_promotion(tile_height: int) -> None:
    """Verify `group_reduce` across `G > 50k` L2 slabs and raw `u32` sum overflow boundaries (`> UINT32_MAX`)."""
    rng = np.random.default_rng(8080 + tile_height)

    # 1. Wide `G = 52,000` crossing L2-slab boundaries
    N_w, G_w, K_w = 96, 52_000, 12
    rows_w = np.repeat(np.arange(N_w, dtype=np.int32), 16)
    cols_w = rng.integers(0, G_w, size=len(rows_w), dtype=np.int32)
    vals_w = rng.integers(1, 50, size=len(rows_w), dtype=np.int32)
    csr_w = sp.coo_matrix((vals_w, (rows_w, cols_w)), shape=(N_w, G_w)).tocsr()
    csr_w.sum_duplicates()
    labels_w = (np.arange(N_w, dtype=np.int32) * K_w) // N_w

    st_w = sscm.Store.from_csr(csr_w, tile_height=tile_height)
    X_w = sscm.SSCMMatrix(st_w, dtype=np.int32)
    red_w = X_w.group_reduce(labels_w, K_w, nnz=True, sum=True, sumsq=True)

    ref_sum_w = np.zeros((K_w, G_w), dtype=np.float64)
    ref_nnz_w = np.zeros((K_w, G_w), dtype=np.int64)
    for g in range(K_w):
        sub = csr_w[labels_w == g]
        ref_sum_w[g] = np.asarray(sub.sum(axis=0), dtype=np.float64).ravel()
        ref_nnz_w[g] = np.asarray(sub.getnnz(axis=0), dtype=np.int64)
    np.testing.assert_array_equal(red_w["nnz"], ref_nnz_w)
    np.testing.assert_array_equal(red_w["sum"], ref_sum_w)

    # 2. Raw `u32` sum overflow boundaries:
    #    - `50 * 100_000_000 = 5_000_000_000 > UINT32_MAX (4_294_967_295)`
    #    - exact `UINT32_MAX` (`5 * 858_993_459 = 4_294_967_295`) vs `UINT32_MAX + 5` (`5 * 858_993_460 = 4_294_967_300`)
    #    - duplicate row indices pushing a single group's sum past `UINT32_MAX`
    dense_ovf = np.zeros((60, 8), dtype=np.uint32)
    dense_ovf[:50, 0] = 100_000_000  # sum in group 0 = 5_000_000_000 > 2^32 - 1!
    dense_ovf[:50, 7] = 90_000_000  # sum in group 0 = 4_500_000_000 > 2^32 - 1!
    dense_ovf[50:60, 1] = 250_000_000  # sum in group 1 = 2_500_000_000 < 2^32 - 1
    labels_ovf = np.array([0] * 50 + [1] * 10, dtype=np.int32)

    X_ovf = sscm.SSCMMatrix(sp.csr_matrix(dense_ovf), tile_height=tile_height, dtype=np.uint32, validate=True)
    for nt in (1, 4):
        prev_nt = sscm.get_num_threads()
        try:
            sscm.set_num_threads(nt)
            got_ovf = X_ovf.group_reduce(labels_ovf, 2, nnz=True, sum=True, sumsq=True)
        finally:
            sscm.set_num_threads(prev_nt)
        assert got_ovf["sum"][0, 0] == 5_000_000_000.0
        assert got_ovf["sum"][0, 7] == 4_500_000_000.0
        assert got_ovf["sum"][1, 1] == 2_500_000_000.0
        assert got_ovf["nnz"][0, 0] == 50
        assert got_ovf["sumsq"][0, 0] == pytest.approx(50.0 * (100_000_000.0**2), rel=1e-12)

    for v_exact, exp_sum in ((858_993_459, 4_294_967_295.0), (858_993_460, 4_294_967_300.0)):
        d_edge = np.zeros((6, 4), dtype=np.uint32)
        d_edge[:5, 2] = np.uint32(v_exact)
        d_edge[5, 0] = 7
        X_edge = sscm.SSCMMatrix(sp.csr_matrix(d_edge), tile_height=tile_height, dtype=np.uint32)
        got_edge = X_edge.group_reduce(np.array([0, 0, 0, 0, 0, 1], dtype=np.int32), 2, nnz=True, sum=True, sumsq=False)
        assert got_edge["sum"][0, 2] == exp_sum

    # Duplicate row view pushing group sum > UINT32_MAX from a store with max_value == 2_000_000_000 (< UINT32_MAX)
    d_dup = np.zeros((4, 4), dtype=np.uint32)
    d_dup[0, 1] = 2_000_000_000
    X_dup = sscm.SSCMMatrix(sp.csr_matrix(d_dup), tile_height=tile_height, dtype=np.uint32)
    dup_rows = np.array([0, 0, 0, 1], dtype=np.int64)
    got_dup = X_dup[dup_rows].group_reduce(np.array([0, 0, 0, 1], dtype=np.int32), 2, nnz=True, sum=True, sumsq=False)
    assert got_dup["sum"][0, 1] == 6_000_000_000.0
    assert got_dup["nnz"][0, 1] == 3


@pytest.mark.parametrize("tile_height", [1, 16])
def test_morans_i_wide_ultrasparse_coalescing_and_zero_arena_retention(tile_height: int) -> None:
    if sscm_methods is None:
        pytest.skip("sscm_methods not installed")
    """Verify wide ultra-sparse `morans_i` coalesces grid-column slabs without redundant decodes or arena bloat."""
    rng = np.random.default_rng(9182)
    N, G = 512, 8192
    rows = rng.integers(0, N, size=3200, dtype=np.int32)
    cols = rng.integers(0, G, size=3200, dtype=np.int32)
    vals = rng.integers(1, 9, size=3200, dtype=np.uint32)
    csr = sp.csr_matrix((vals, (rows, cols)), shape=(N, G), dtype=np.uint32)
    csr.sum_duplicates()

    # Symmetric k-NN style sparse spatial graph
    w_rows = np.repeat(np.arange(N, dtype=np.int32), 8)
    w_cols = (w_rows + rng.integers(1, 25, size=N * 8, dtype=np.int32)) % N
    w_vals = rng.uniform(0.2, 1.0, size=N * 8)
    W = sp.csr_matrix((w_vals, (w_rows, w_cols)), shape=(N, N), dtype=np.float64)
    W = (W + W.T).tocsr()

    st = sscm.Store.from_csr(csr, tile_height=tile_height, validate=True)
    X_f64 = np.log1p(sscm.SSCMMatrix(st, dtype=np.float64) * 1.35)
    X_f32 = X_f64.astype(np.float32)

    # Warm all 4 worker threads' baseline ~21 KB tile buffers, then assert bounded arena delta + exact 0 growth on repeat
    with sscm.num_threads(4):
        arena_b0 = int(M.pool_arena_bytes())
        mi_s32 = sscm_methods.morans_i(X_f64, W, slab_cols=32)
        arena_b1 = int(M.pool_arena_bytes())
        assert (arena_b1 - arena_b0) <= 262144, f"worker pool baseline arena delta exceeded 256 KB: {arena_b1 - arena_b0}"

        mi_auto = sscm_methods.morans_i(X_f64, W)
        mi_f32 = sscm_methods.morans_i(X_f32, W)
        _ = sscm_methods.morans_i(X_f64, W, slab_cols=32)
        arena_b2 = int(M.pool_arena_bytes())
        assert arena_b2 == arena_b1, f"repeated morans_i grew worker pool arenas: {arena_b1} -> {arena_b2}"

    # Exact float64 oracle: I_g = (N / S0) * (z_g^T W z_g) / (z_g^T z_g)
    dense = X_f64.toarray()
    zc = dense - dense.mean(axis=0, keepdims=True)
    den = np.einsum("ij,ij->j", zc, zc)
    num = np.einsum("ij,ij->j", zc, W @ zc)
    s0 = float(W.data.sum())
    ref = np.where(den > 0.0, (N / s0) * (num / np.where(den > 0.0, den, 1.0)), np.nan)

    assert np.array_equal(np.isnan(mi_auto), np.isnan(ref))
    valid = ~np.isnan(ref)
    np.testing.assert_allclose(mi_auto[valid], ref[valid], rtol=1e-11, atol=1e-11)
    np.testing.assert_allclose(mi_s32[valid], ref[valid], rtol=1e-11, atol=1e-11)
    np.testing.assert_allclose(mi_f32[valid], ref[valid], rtol=5e-5, atol=5e-5)

    # Verify grid-grouped slab count on wide `G=8192` coalesces all live columns into 1 slab (<< 32 slabs!)
    slabs = sscm._matrix._grid_grouped_col_slabs(X_f64, 32768, max_slab_nnz=393216)
    assert len(slabs) == 1 and len(slabs[0][0]) == int(st.col_cuts[-1])


def test_spmm_wide_280k_cols_tile_sos_heap_reuse() -> None:
    """Regression test for `ops_spmm.h` `tile_sos_stk[4096]` overflow when `G = 280,000 > 262,144` (`Gnz > 262,144`)
    and subsequent tiles have `4096 < u_s <= tile_sos_cap` during multi-column `X @ W` (`fast_gt1`).
    """
    G = 280_000
    G_nz = 270_000
    N = 64
    rng = np.random.default_rng(280_001)

    # Ensure every one of the 270,000 active columns (> 64 * 4096 = 262,144) has >= 1 nonzero,
    # with stratified column counts so multiple tiles have u_s > 4096 in descending/mixed widths.
    base_cols = np.arange(G_nz, dtype=np.int32)
    base_rows = (base_cols % N).astype(np.int32)
    base_vals = ((base_cols % 7) + 1).astype(np.int32)

    # Add extra hits on the first 12,000 columns so earlier grid columns split with different u_s > 4096
    extra_cols = np.repeat(np.arange(12_000, dtype=np.int32), 2)
    extra_rows = ((extra_cols * 3 + np.tile([1, 2], 12_000)) % N).astype(np.int32)
    extra_vals = rng.integers(2, 12, size=len(extra_cols), dtype=np.int32)

    all_rows = np.concatenate([base_rows, extra_rows])
    all_cols = np.concatenate([base_cols, extra_cols])
    all_vals = np.concatenate([base_vals, extra_vals])
    csr = sp.coo_matrix((all_vals, (all_rows, all_cols)), shape=(N, G)).tocsr()
    csr.sum_duplicates()
    csr.sort_indices()
    assert int(np.count_nonzero(csr.getnnz(axis=0))) == G_nz > 262_144

    st = sscm.Store.from_csr(csr, tile_height=1, validate=True)
    tile_widths = np.diff(st.col_cuts)
    assert int(tile_widths.max()) > 4096, f"Expected max tile width > 4096, got {tile_widths.max()}"

    W64 = rng.standard_normal((G, 4), dtype=np.float64)
    W32 = W64.astype(np.float32)

    X_f64 = np.log1p(sscm.SSCMMatrix(st, dtype=np.float64) * 0.75)
    X_f32 = X_f64.astype(np.float32)
    ref_csr64 = np.log1p(csr.astype(np.float64) * 0.75)

    with sscm.num_threads(4):
        got64 = np.asarray(X_f64 @ W64)
        got32 = np.asarray(X_f32 @ W32)

    ref64 = np.asarray(ref_csr64 @ W64)
    ref32 = np.asarray(ref_csr64.astype(np.float32) @ W32)
    np.testing.assert_allclose(got64, ref64, rtol=1e-12, atol=1e-10)
    np.testing.assert_allclose(got32, ref32, rtol=1e-5, atol=1e-4)


def test_scverse_aggregate_median_prefilter_odd_and_even_groups() -> None:
    """Verify `func='median'` in `sscm_scverse` (`_aggregate_sscm_impl` / `sc.get.aggregate`) with `group_reduce(nnz)`
    pre-filtering matches `csc_median_axis_0` across odd, even, and empty group sizes, masks, dtypes, and offsets.
    """
    import pandas as pd
    import scanpy as sc
    from scanpy.get._aggregated import _aggregate
    from sklearn.utils.sparsefuncs import csc_median_axis_0
    _scv_bridge = pytest.importorskip("sscm_scverse._bridge")

    if sscm_scverse is not None:
        sscm_scverse.enable()
    assert _aggregate.dispatch(sscm.SSCMMatrix) is _scv_bridge._aggregate_sscm_impl
    rng = np.random.default_rng(20261129)

    # Construct groups with BOTH odd and even sizes (1, 2, 3, 4, 5, 6, 15, 16) plus an empty group (size 0)!
    group_sizes = [1, 2, 3, 4, 5, 6, 15, 16]
    N = sum(group_sizes)
    G = 320
    labels = np.concatenate([np.full(sz, gi, dtype=np.int32) for gi, sz in enumerate(group_sizes)])
    rng.shuffle(labels)

    # Sparse matrix where ~85% of columns are ultra-sparse (median == 0 in all groups)
    # and ~15% have exact boundary densities around ceil(n_g / 2) - 1, ceil(n_g / 2), and > 50%!
    dense = np.zeros((N, G), dtype=np.int32)
    for c in range(G):
        if c < 260:
            # Sparse tail (< 15% overall)
            k = int(rng.integers(0, max(1, N // 8)))
            if k > 0:
                r_sel = rng.choice(N, size=k, replace=False)
                dense[r_sel, c] = rng.integers(1, 20, size=k, dtype=np.int32)
        else:
            # Boundary-hitting columns across odd & even groups
            for gi, sz in enumerate(group_sizes):
                g_rows = np.flatnonzero(labels == gi)
                mode = (c + gi) % 4
                k = 0 if mode == 0 else (sz // 2 if mode == 1 else ((sz + 1) // 2 if mode == 2 else sz))
                if k > 0:
                    r_sel = rng.choice(g_rows, size=min(k, sz), replace=False)
                    dense[r_sel, c] = rng.integers(1, 30, size=len(r_sel), dtype=np.int32)

    csr_i32 = sp.csr_matrix(dense)
    sf = rng.uniform(0.5, 2.0, size=N)
    csr_f64 = sp.csr_matrix(np.log1p(dense.astype(np.float64) * sf[:, None]))
    csr_f32 = csr_f64.astype(np.float32)

    # Categories include an empty trailing category `len(group_sizes)`
    n_cats = len(group_sizes) + 1
    by_cat = pd.Categorical.from_codes(labels, categories=[f"g{i}" for i in range(n_cats)])
    mask = rng.random(N) > 0.15
    # Ensure non-empty groups stay non-empty under mask except group 0 (1 cell) if masked out
    for m_use in (None, mask):
        for dt_name, csr_ref, sscm_mat in (
            ("int32", csr_i32, sscm.SSCMMatrix(csr_i32, dtype=np.int32)),
            (
                "float64",
                csr_f64,
                np.log1p(sscm.SSCMMatrix(csr_i32, dtype=np.float64) * sf[:, None]),
            ),
            (
                "float32",
                csr_f32,
                np.log1p(sscm.SSCMMatrix(csr_i32, dtype=np.float64) * sf[:, None]).astype(np.float32),
            ),
        ):
            got = _scv_bridge._aggregate_sscm_impl(sscm_mat, by_cat, ["count_nonzero", "median"], mask=m_use)["median"]
            got_only = _scv_bridge._aggregate_sscm_impl(sscm_mat, by_cat, "median", mask=m_use)["median"]
            np.testing.assert_array_equal(got, got_only)

            for gi in range(n_cats):
                gm = (labels == gi) if m_use is None else ((labels == gi) & m_use)
                if not np.any(gm):
                    assert np.all(np.isnan(got[gi])), f"Expected NaN for empty group {gi} ({dt_name})"
                else:
                    ref_g = csc_median_axis_0(csr_ref[gm].tocsc())
                    if dt_name == "float32":
                        np.testing.assert_allclose(got[gi], ref_g, rtol=1e-6, atol=1e-6)
                    else:
                        np.testing.assert_allclose(got[gi], ref_g, rtol=1e-14, atol=1e-14)

    # Also verify end-to-end `sc.get.aggregate` dispatch and offset-bearing SSCMMatrix
    obs = pd.DataFrame({"grp": pd.Categorical([f"c{x}" for x in labels])}, index=[f"cell_{i}" for i in range(N)])
    ad_sscm = ad.AnnData(X=np.log1p(sscm.SSCMMatrix(csr_i32, dtype=np.float64) * sf[:, None]), obs=obs)
    ad_csr = ad.AnnData(X=csr_f64, obs=obs)
    agg_s = sc.get.aggregate(ad_sscm, by="grp", func="median")
    agg_c = sc.get.aggregate(ad_csr, by="grp", func="median")
    np.testing.assert_allclose(agg_s.layers["median"], agg_c.layers["median"], rtol=1e-14, atol=1e-14)

    shift = np.linspace(-0.5, 0.5, G, dtype=np.float64)
    x_off = ad_sscm.X + shift[None, :]
    got_off = _scv_bridge._aggregate_sscm_impl(x_off, obs["grp"].values, "median")["median"]
    np.testing.assert_allclose(got_off, agg_c.layers["median"] + shift[None, :], rtol=1e-13, atol=1e-13)
