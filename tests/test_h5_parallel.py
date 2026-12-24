"""Cross-platform unit tests for `sscm._h5_parallel` and `_io` multithreaded HDF5 reads."""

from __future__ import annotations

import multiprocessing
import os
import warnings
from pathlib import Path
from types import SimpleNamespace

import h5py
import numpy as np
import pytest
import scipy.sparse as sp

import sscm
import sscm._io
from sscm import _h5_parallel as h5p
from sscm.io import read_elem, read_rows, write_elem


@pytest.fixture
def any_size(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(h5p, "_MIN_BYTES", 0)
    monkeypatch.setattr(sscm._io, "_PREAD_MIN_BYTES", 0)


def _rand_bytes(n: int, seed: int = 0) -> np.ndarray:
    return np.random.default_rng(seed).integers(0, 256, n, dtype=np.uint8)


def _write_ds(path: Path, data: np.ndarray | None = None, **kwargs) -> Path:
    with h5py.File(path, "w") as f:
        f.create_dataset("d", data=data, **kwargs)
    return path


def _spy(monkeypatch: pytest.MonkeyPatch, name: str = "_do_parallel_read_into") -> list:
    calls: list = []
    real = getattr(h5p, name)

    def wrapper(*args, **kwargs):
        calls.append(args)
        return real(*args, **kwargs)

    monkeypatch.setattr(h5p, name, wrapper)
    return calls


@pytest.mark.parametrize("dtype", ["u1", "<i4", "<f8", ">f8", "?"])
def test_contiguous_and_chunked_unfiltered_parallel_reads(tmp_path: Path, any_size, monkeypatch, dtype: str) -> None:
    raw = _rand_bytes(16_016)
    data = (raw > 127) if dtype == "?" else np.frombuffer(raw.tobytes(), dtype=dtype).copy()

    # 1. Contiguous unfiltered
    p_contig = _write_ds(tmp_path / "contig.h5", data)
    calls = _spy(monkeypatch)
    with h5py.File(p_contig, "r") as f:
        out = h5p.parallel_read_full(f["d"], workers=4)
        serial = f["d"][...]
    assert calls
    assert out is not None and out.dtype == serial.dtype
    assert out.tobytes() == serial.tobytes()

    # 2. Chunked unfiltered (with ragged final chunk)
    p_chunk = _write_ds(tmp_path / "chunk.h5", data, chunks=(min(137, len(data) // 2),))
    calls.clear()
    with h5py.File(p_chunk, "r") as f:
        out_c = h5p.parallel_read_full(f["d"], workers=4)
        serial_c = f["d"][...]
    assert calls
    assert out_c is not None and out_c.tobytes() == serial_c.tobytes()


def test_chunked_gzip_and_raw_filter_mask_bypass(tmp_path: Path, any_size) -> None:
    ref = np.random.default_rng(7).standard_normal(4_000).astype("<f8")
    p = tmp_path / "mixed_gzip.h5"
    with h5py.File(p, "w") as f:
        ds = f.create_dataset("d", shape=(4_000,), dtype="<f8", chunks=(1_000,), compression="gzip")
        for i in range(3):
            ds[i * 1_000 : (i + 1) * 1_000] = ref[i * 1_000 : (i + 1) * 1_000]
        ds.id.write_direct_chunk((3_000,), ref[3_000:4_000].tobytes(), filter_mask=1)

    with h5py.File(p, "r") as f:
        out = h5p.parallel_read_full(f["d"], workers=3)
        serial = f["d"][...]
    assert out is not None
    np.testing.assert_array_equal(out, serial)
    np.testing.assert_array_equal(out, ref)


def test_windows_ctrl_z_and_crlf_binary_safety_across_16_threads(tmp_path: Path, any_size) -> None:
    """Verify binary mode (`rb`, `buffering=0`) + per-thread handles preserve `\\r\\n` and `0x1A` Ctrl-Z bytes."""
    pattern = np.tile(np.frombuffer(b"\r\n\x1a\x00\n\r", dtype=np.uint8), 15_000)
    data = np.concatenate([pattern, _rand_bytes(8_192)])
    p = _write_ds(tmp_path / "binary.h5", data)
    with h5py.File(p, "r") as f:
        for _ in range(3):
            buf = h5p.read_h5_into_padded_u8(f["d"], 64, workers=16)
            assert len(buf) == len(data) + 64
            np.testing.assert_array_equal(buf[: len(data)], data)
            assert np.all(buf[len(data) :] == 0)


def test_short_reads_and_unexpected_eof() -> None:
    data = _rand_bytes(10_000)

    class ShortReader:
        def __init__(self) -> None:
            self.pos = 0

        def seek(self, pos: int) -> None:
            self.pos = pos

        def readinto(self, view: memoryview) -> int:
            got = min(len(view), 733)
            view[:got] = data[self.pos : self.pos + got].tobytes()
            self.pos += got
            return got

    out = np.empty(9_000, dtype=np.uint8)
    h5p._read_exact(ShortReader(), 500, memoryview(out))  # type: ignore[arg-type]
    np.testing.assert_array_equal(out, data[500:9_500])

    class EmptyReader:
        def seek(self, pos: int) -> None:
            pass

        def readinto(self, view: memoryview) -> int:  # noqa: ARG002
            return 0

    with pytest.raises(OSError, match="Unexpected end of file"):
        h5p._read_exact(EmptyReader(), 0, memoryview(np.empty(8, dtype=np.uint8)))  # type: ignore[arg-type]


def test_ineligible_cases_fall_back_cleanly(tmp_path: Path, any_size, monkeypatch) -> None:
    data = _rand_bytes(8_000)
    p = _write_ds(tmp_path / "rw.h5", data)

    # 1. File open for writing (`r+`) must NOT bypass HDF5 cache
    new_data = _rand_bytes(8_000, seed=9)
    with h5py.File(p, "r+") as f:
        f["d"][...] = new_data
        assert h5p.parallel_read_full(f["d"]) is None
        buf = h5p.read_h5_into_padded_u8(f["d"], 64)
        np.testing.assert_array_equal(buf[: len(new_data)], new_data)

    # 2. In-memory `core` VFD driver has no backing OS file
    with h5py.File(p, "r", driver="core") as f:
        assert h5p.parallel_read_full(f["d"]) is None
        buf_core = h5p.read_h5_into_padded_u8(f["d"], 64)
        np.testing.assert_array_equal(buf_core[: len(new_data)], new_data)

    # 3. Non-numeric dtypes (strings / vlen) rejected
    p_str = tmp_path / "str.h5"
    with h5py.File(p_str, "w") as f:
        f.create_dataset("s", data=[b"abc", b"def"] * 200, dtype=h5py.string_dtype())
    with h5py.File(p_str, "r") as f:
        assert h5p.parallel_read_full(f["s"]) is None

    # 4. Relative filename after `chdir` to a directory with an impostor file of the same name
    dir_a = tmp_path / "a"
    dir_b = tmp_path / "b"
    dir_a.mkdir()
    dir_b.mkdir()
    real_bytes = _rand_bytes(8_000, seed=11)
    impostor_bytes = _rand_bytes(8_000, seed=22)
    _write_ds(dir_a / "same.h5", real_bytes)
    _write_ds(dir_b / "same.h5", impostor_bytes)
    monkeypatch.chdir(dir_a)
    with h5py.File("same.h5", "r") as f:
        monkeypatch.chdir(dir_b)
        res = h5p.read_h5_into_padded_u8(f["d"], 64, workers=4)
    np.testing.assert_array_equal(res[: len(real_bytes)], real_bytes)


def test_sscm_h5ad_full_and_selective_read_rows_use_parallel_handles(tmp_path: Path, any_size, monkeypatch) -> None:
    rng = np.random.default_rng(42)
    X = sp.random_array((512, 384), density=0.12, format="csr", random_state=rng)
    X = sp.csr_matrix((rng.integers(1, 30, size=X.nnz, dtype=np.int32), X.indices, X.indptr), shape=X.shape)
    mat = sscm.SSCMMatrix(X)

    h5_path = tmp_path / "mat.h5ad"
    with h5py.File(h5_path, "w") as f:
        write_elem(f, "X", mat)

    # Full `read_elem` engages `_do_parallel_read_into`
    full_calls = _spy(monkeypatch, "_do_parallel_read_into")
    with h5py.File(h5_path, "r") as f:
        loaded = read_elem(f["X"])
    assert len(full_calls) >= 1
    np.testing.assert_array_equal(loaded.toarray(), X.toarray())

    # Contiguous `read_rows(slice)` engages `_Handles` + `_read_pieces_into_view`
    slice_calls = _spy(monkeypatch, "_read_pieces_into_view")
    sub_slice = read_rows(h5_path, slice(50, 210))
    assert len(slice_calls) == 1
    np.testing.assert_array_equal(sub_slice.toarray(), X[50:210].toarray())

    # Scattered `read_rows(idx)` engages `_Handles` + `_read_exact`
    exact_calls = _spy(monkeypatch, "_read_exact")
    idx = np.array([500, 3, 250, 3, 19], dtype=np.int64)
    sub_idx = read_rows(h5_path, idx)
    assert len(exact_calls) >= 1
    np.testing.assert_array_equal(sub_idx.toarray(), X[idx].toarray())


@pytest.mark.skipif(not hasattr(os, "fork"), reason="POSIX fork unavailable")
def test_parallel_read_in_forked_child_does_not_deadlock(tmp_path: Path, any_size) -> None:
    data = _rand_bytes(65_536)
    p = _write_ds(tmp_path / "fork.h5", data, chunks=(4_096,), compression="gzip")
    with h5py.File(p, "r") as f:
        assert h5p.parallel_read_full(f["d"], workers=4) is not None

    def _child() -> None:
        with h5py.File(p, "r") as f:
            out = h5p.parallel_read_full(f["d"], workers=4)
        os._exit(0 if out is not None and np.array_equal(out, data) else 3)

    with warnings.catch_warnings():
        warnings.simplefilter("ignore", DeprecationWarning)
        proc = multiprocessing.get_context("fork").Process(target=_child)
        proc.start()
    proc.join(20)
    if proc.is_alive():
        proc.kill()
        proc.join()
        pytest.fail("Forked child hung during parallel HDF5 read")
    assert proc.exitcode == 0


def test_corrupt_chunk_partition_warns_and_falls_back(tmp_path: Path, any_size, monkeypatch) -> None:
    data = _rand_bytes(8_000)
    p = _write_ds(tmp_path / "bad_meta.h5", data, chunks=(2_000,))
    real_gather = h5p._gather_chunk_metadata

    def _bad_gather(dset):
        metas = real_gather(dset)
        last = metas[-1]
        return [
            *metas[:-1],
            SimpleNamespace(
                chunk_offset=(99_000,),
                filter_mask=last.filter_mask,
                byte_offset=last.byte_offset,
                size=last.size,
            ),
        ]

    monkeypatch.setattr(h5p, "_gather_chunk_metadata", _bad_gather)
    monkeypatch.setattr(h5p, "_WARNED_MESSAGES", set())
    with h5py.File(p, "r") as f, pytest.warns(RuntimeWarning, match="parallel HDF5 read failed"):
        buf = h5p.read_h5_into_padded_u8(f["d"], 64, workers=2)
    np.testing.assert_array_equal(buf[: len(data)], data)
