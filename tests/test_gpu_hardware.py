"""Real-GPU (`CupyBackend` + `torch.cuda`) integration tests.

Automatically skipped on hosts without an NVIDIA GPU + `cupy`, and executed in full
on CUDA GPU test runners.
"""
from __future__ import annotations

import numpy as np
import pytest
import scipy.sparse as sp

import sscm
from sscm.cuda import DeviceSSCMMatrix, DeviceStore, is_available


pytestmark = pytest.mark.skipif(not is_available(), reason="CUDA GPU + cupy not available")


def _make_mixed_matrix(n_rows: int = 256, n_cols: int = 320, seed: int = 11) -> tuple[sp.csr_matrix, sscm.SSCMMatrix]:
    rng = np.random.default_rng(seed)
    dense = np.zeros((n_rows, n_cols), dtype=np.uint32)
    dense[:, :64] = np.where(rng.random((n_rows, 64)) < 0.93, rng.integers(1, 25, size=(n_rows, 64)), 0)
    dense[:, 64:128] = np.where(rng.random((n_rows, 64)) < 0.45, rng.integers(1, 10, size=(n_rows, 64)), 0)
    dense[:, 128:] = np.where(rng.random((n_rows, n_cols - 128)) < 0.06, rng.integers(1, 300, size=(n_rows, n_cols - 128)), 0)
    dense[3, :] = 0
    csr = sp.csr_matrix(dense)
    return csr, sscm.SSCMMatrix(csr)


def test_cupy_backend_exact_parity_all_modes() -> None:
    cp = pytest.importorskip("cupy")
    _, X = _make_mixed_matrix()
    rng = np.random.default_rng(9)
    sf = rng.uniform(0.5, 2.0, size=X.shape[0])
    gw = rng.uniform(0.5, 1.5, size=X.shape[1])

    X_lut = X.multiply(sf[:, None]).log1p().multiply(gw[None, :])
    X_inl = X.multiply(gw[None, :]).log1p()
    dstore = DeviceStore(X.store, backend="cupy")
    rows = np.arange(0, X.shape[0], 3, dtype=np.int64)
    cols = np.sort(rng.choice(X.shape[1], size=50, replace=False)).astype(np.int64)

    for mat in (X, X_lut, X_inl):
        gmat = DeviceSSCMMatrix(mat, _dev_store=dstore, backend=dstore.backend)
        np.testing.assert_allclose(cp.asnumpy(gmat.read_dense(rows)), mat[rows].toarray(), rtol=1e-5, atol=1e-5)
        np.testing.assert_allclose(cp.asnumpy(gmat.read_dense(rows, cols=cols)), mat[rows][:, cols].toarray(), rtol=1e-5, atol=1e-5)

        ip, ix, iv = gmat.read_csr(rows)
        got = sp.csr_matrix((cp.asnumpy(iv), cp.asnumpy(ix), cp.asnumpy(ip)), shape=(len(rows), X.shape[1])).toarray()
        np.testing.assert_allclose(got, mat[rows].toarray(), rtol=1e-5, atol=1e-5)

        ips, ixs, ivs = gmat.read_csr(rows, cols=cols)
        gots = sp.csr_matrix((cp.asnumpy(ivs), cp.asnumpy(ixs), cp.asnumpy(ips)), shape=(len(rows), len(cols))).toarray()
        np.testing.assert_allclose(gots, mat[rows][:, cols].toarray(), rtol=1e-5, atol=1e-5)

        W = cp.asarray(rng.standard_normal((X.shape[1], 6), dtype=np.float64))
        U = cp.asarray(rng.standard_normal((len(rows), 6), dtype=np.float64))
        np.testing.assert_allclose(cp.asnumpy(gmat[rows] @ W), mat[rows] @ cp.asnumpy(W), rtol=1e-5, atol=1e-5)
        np.testing.assert_allclose(cp.asnumpy(gmat[rows].T @ U), mat[rows].T @ cp.asnumpy(U), rtol=1e-5, atol=1e-5)


def test_torch_cuda_dataloader_vram_stream_cpu() -> None:
    torch = pytest.importorskip("torch")
    sscm_torch = pytest.importorskip("sscm_torch")
    SSCMDataLoader, SSCMDataset = sscm_torch.SSCMDataLoader, sscm_torch.SSCMDataset
    if not torch.cuda.is_available():
        pytest.skip("torch.cuda not available")

    _, X = _make_mixed_matrix(n_rows=300, n_cols=256)
    tot = np.asarray(X.sum(axis=1)).ravel().astype(np.float64)
    sf = np.where(tot > 0, 1e4 / np.maximum(tot, 1.0), 0.0)
    N = X.multiply(sf[:, None]).log1p().astype(np.float32)
    hvg = np.arange(0, 128, 2, dtype=np.int64)
    labels = np.arange(N.shape[0], dtype=np.int64) % 5

    ref_dense = N[:, hvg].toarray()
    for res in ("vram", "stream", "cpu"):
        ldr = SSCMDataLoader(
            N,
            batch_size=64,
            shuffle=False,
            cols=hvg,
            mode="dense",
            obs_tensors={"y": labels},
            residence=res,
            device="cuda:0",
            as_torch=True,
        )
        xs = []
        ys = []
        for xb, ob in ldr:
            assert xb.is_cuda and xb.dtype == torch.float32
            assert ob["y"].is_cuda
            xs.append(xb.cpu().numpy())
            ys.append(ob["y"].cpu().numpy())
        got = np.vstack(xs)
        np.testing.assert_allclose(got, ref_dense, rtol=1e-5, atol=1e-5)
        np.testing.assert_array_equal(np.concatenate(ys), labels)

        # Tokens mode
        ldr_tok = SSCMDataLoader(
            N,
            batch_size=64,
            shuffle=False,
            mode="tokens",
            max_tokens=128,
            residence=res,
            device="cuda:0",
            as_torch=True,
        )
        for cids, vals, lens in ldr_tok:
            assert cids.is_cuda and vals.is_cuda and lens.is_cuda
            assert cids.shape == vals.shape and cids.shape[1] <= 128

    # Also test PyTorch native DataLoader + SSCMDataset
    ds = SSCMDataset(data=N[:, hvg], mode="dense", as_torch=True)
    sampler = torch.utils.data.BatchSampler(torch.utils.data.SequentialSampler(ds), batch_size=50, drop_last=False)
    t_ldr = torch.utils.data.DataLoader(ds, batch_sampler=sampler, collate_fn=lambda x: x, num_workers=2, pin_memory=True)
    chunks = [b.to("cuda:0", non_blocking=True).cpu().numpy() for b in t_ldr]
    np.testing.assert_allclose(np.vstack(chunks), ref_dense, rtol=1e-5, atol=1e-5)
