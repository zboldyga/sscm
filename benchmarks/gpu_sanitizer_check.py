#!/usr/bin/env python3
"""GPU kernel memory/race/init/sync sanitizer target (`compute-sanitizer`).

Exercises every CUDA kernel in `sscm/src/sscm/cuda/kernels.cu` across `4w` and `8w` CTAs,
`f32` and `f64`, `RAW` / `LUT` / `INLINE` pipelines, full and subset columns, all 3
position codecs (`Bitmap-64`, `Present SEF-64`, `Absent SEF-64`), VRAM-resident
`DeviceStore`, and `rg_base == nullptr` packed streaming batches (`SSCMDataLoader`),
plus intentional out-of-bounds row index traps (`err_out`).
"""
from __future__ import annotations

import argparse
from pathlib import Path
import sys

import numpy as np
import scipy.sparse as sp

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
from sscm.cuda import DeviceSSCMMatrix, DeviceStore  # noqa: E402
from sscm_torch import SSCMDataLoader  # noqa: E402


def build_all_codec_matrix(
    n_rows: int = 320,
    seed: int = 7,
    *,
    tile_height: int = 1,
) -> tuple[sp.csr_matrix, sscm.SSCMMatrix]:
    rng = np.random.default_rng(seed)
    n_cols = 384
    dense = np.zeros((n_rows, n_cols), dtype=np.uint32)
    # Tile-grid column 0: ultra-dense (>92%) -> Absent SEF-64
    m0 = rng.random((n_rows, 96)) < 0.95
    dense[:, :96] = np.where(m0, rng.integers(1, 30, size=(n_rows, 96)), 0)
    # Tile-grid column 1: medium-dense (~45%) -> Bitmap-64
    m1 = rng.random((n_rows, 96)) < 0.45
    dense[:, 96:192] = np.where(m1, rng.integers(1, 12, size=(n_rows, 96)), 0)
    # Tile-grid columns 2..3: sparse (~5%) -> Present SEF-64 & Bitmap-64 + overflow values
    m2 = rng.random((n_rows, 192)) < 0.06
    vals2 = rng.integers(1, 500, size=(n_rows, 192))
    dense[:, 192:] = np.where(m2, vals2, 0)
    dense[5, :] = 0  # explicit empty row
    csr = sp.csr_matrix(dense)
    st = Store.from_csr(csr, tile_height=tile_height)
    X = sscm.SSCMMatrix(st)
    return csr, X


def to_np(x) -> np.ndarray:
    if hasattr(x, "get"):
        return x.get()
    return np.asarray(x)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--backend", default="cupy", choices=("cupy", "emu"))
    ap.add_argument("--tile-height", type=int, default=1)
    args = ap.parse_args()

    _, X_raw = build_all_codec_matrix(
        n_rows=(320 if args.backend == "cupy" else 32),
        tile_height=args.tile_height,
    )
    n_rows, n_cols = X_raw.shape
    rng = np.random.default_rng(123)

    # 1. Raw, LUT (row scale + log1p + post scales), and INLINE (col scale inside log1p)
    sf = rng.uniform(0.5, 2.0, size=n_rows)
    gw = rng.uniform(0.5, 1.5, size=n_cols)
    X_lut = X_raw.multiply(sf[:, None]).log1p().multiply(gw[None, :])
    X_inl = X_raw.multiply(gw[None, :]).log1p()

    dstore = DeviceStore(X_raw.store, backend=args.backend)
    xp = dstore.backend.xp
    rows = np.arange(0, n_rows, 2, dtype=np.int64)
    hvg_cols = np.sort(rng.choice(n_cols, size=64, replace=False)).astype(np.int64)

    for mat in (X_raw, X_lut, X_inl):
        gmat = DeviceSSCMMatrix(mat, _dev_store=dstore, backend=dstore.backend)
        for dt in (np.float32, np.float64):
            gdt = gmat.astype(dt)
            d_full = to_np(gdt.read_dense(rows))
            ref_full = mat.astype(dt)[rows].toarray()
            np.testing.assert_allclose(d_full, ref_full, rtol=1e-5, atol=1e-5)

            d_sub = to_np(gdt.read_dense(rows, cols=hvg_cols))
            ref_sub = mat.astype(dt)[rows][:, hvg_cols].toarray()
            np.testing.assert_allclose(d_sub, ref_sub, rtol=1e-5, atol=1e-5)

            # Device CSR (full & column-subset two-pass)
            indptr, indices, vals = gdt.read_csr(rows)
            got_csr = sp.csr_matrix(
                (to_np(vals), to_np(indices), to_np(indptr)),
                shape=(len(rows), n_cols),
            ).toarray()
            np.testing.assert_allclose(got_csr, ref_full, rtol=1e-5, atol=1e-5)

            indptr_s, indices_s, vals_s = gdt.read_csr(rows, cols=hvg_cols)
            got_sub = sp.csr_matrix(
                (to_np(vals_s), to_np(indices_s), to_np(indptr_s)),
                shape=(len(rows), len(hvg_cols)),
            ).toarray()
            np.testing.assert_allclose(got_sub, ref_sub, rtol=1e-5, atol=1e-5)

        # Tokens (also test multi-CTA sscm_max_tok with B > 512 on GPU via repeated rows)
        big_rows = np.resize(rows, 600 if args.backend == "cupy" else 32).astype(np.int64)
        tok_ids, tvals, lens = gmat.read_tokens(big_rows)
        assert tok_ids.shape[0] == len(big_rows) and tvals.shape == tok_ids.shape and lens.shape == (len(big_rows),)

        # SpMM (f32 & f64), rSpMM (f64), and reduce (`sum`, `mean_var`)
        W64 = xp.asarray(rng.standard_normal((n_cols, 8), dtype=np.float64))
        W32 = W64.astype(np.float32)
        U64 = xp.asarray(rng.standard_normal((len(rows), 8), dtype=np.float64))
        gsub = gmat[rows]
        y64 = to_np(gsub @ W64)
        y32 = to_np(gsub.astype(np.float32) @ W32)
        z64 = to_np(gsub.T @ U64)
        np.testing.assert_allclose(y64, mat[rows] @ to_np(W64), rtol=1e-5, atol=1e-5)
        np.testing.assert_allclose(y32, (mat.astype(np.float32)[rows] @ to_np(W32)), rtol=1e-4, atol=1e-4)
        np.testing.assert_allclose(z64, mat[rows].T @ to_np(U64), rtol=1e-5, atol=1e-5)

        rsum = to_np(gsub.sum(axis=1)).ravel()
        np.testing.assert_allclose(rsum, np.asarray(mat[rows].sum(axis=1)).ravel(), rtol=1e-5, atol=1e-5)
        gm, gv = gsub.mean_var(axis=0)
        cm, cv = mat[rows].mean_var(axis=0)
        np.testing.assert_allclose(to_np(gm), cm, rtol=1e-5, atol=1e-5)
        np.testing.assert_allclose(to_np(gv), cv, rtol=1e-5, atol=1e-5)

    # 2. Group offset kernel (`sscm_add_group_offset_{f32,f64}`)
    gcodes = np.arange(n_rows, dtype=np.int32) % 3
    gtable = rng.standard_normal((3, n_cols))
    for dt in (np.float32, np.float64):
        goff = DeviceSSCMMatrix(X_lut, _dev_store=dstore, backend=dstore.backend).add_group_offset(
            gcodes, gtable, dtype=dt
        )
        got_off = to_np(goff.read_dense(rows, cols=hvg_cols))
        ref_off = X_lut.add_group_offset(gcodes, gtable).astype(dt)[rows][:, hvg_cols].toarray()
        np.testing.assert_allclose(got_off, ref_off, rtol=1e-5, atol=1e-5)

    # 3. Packed streaming batch (`rg_base == nullptr` path via `SSCMDataLoader(residence="stream")`)
    for mode in ("dense", "csr", "tokens"):
        loader = SSCMDataLoader(
            X_lut.astype(np.float32),
            batch_size=80,
            shuffle=False,
            cols=(hvg_cols if mode != "tokens" else None),
            mode=mode,
            residence="stream",
            backend=dstore.backend,
            as_torch=False,
        )
        batches = list(loader)
        assert len(batches) >= 1 and loader.last_epoch_stats.h2d_payload_bytes > 0

    # 4. Out-of-bounds row ID guard (`err_out` inside kernel when called directly with unvalidated device rows)
    gmat_raw = DeviceSSCMMatrix(X_raw, _dev_store=dstore, backend=dstore.backend)
    bad_rows = np.array([0, n_rows + 5], dtype=np.int64)
    try:
        _ = gmat_raw.read_dense(bad_rows)
    except (IndexError, sscm.CorruptFormatError):
        pass
    else:
        raise AssertionError("Expected IndexError/CorruptFormatError on out-of-bounds GPU row index")

    dstore.backend.sync()
    print(f"PASS: All sscm GPU kernels ({args.backend}) passed numerical & bounds checks.")


if __name__ == "__main__":
    main()
