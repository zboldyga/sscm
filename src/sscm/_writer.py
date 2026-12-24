"""Canonicalizing encoders, zero-decode row gather, subset transcoder, and crash-safe store writer.

Implements:
- Strict non-negative integer count validation (`0 <= x <= 2^32 - 1`), raising `NonCountInputError`
  (subclass of `SSCMError`, `TypeError`, and `ValueError`) on negative, fractional, `NaN`/`Inf`, or unsupported dtypes.
- `encode_csr`, `encode_csr_chunks`, `encode_dense`, `encode_any`: streaming C11 `scan_csr_chunk` + DP `plan_layout`
  + canonicalizing `encode_csr_payload` (sorting and summing unsorted/duplicate CSR column indices).
- `slice_store_rows`: zero-decode parallel row-record gather (`shuffle_frame_rows`, W3).
- `compact_store_subset`: CSR-free compressed subset/permutation transcoder (`scan_store_subset` + `transcode_rows`),
  recomputing exact `row_nnz` and `row_sum` on kept/duplicated columns.
- `concat_stores`: CSR-free multi-store concatenation across aligned or union feature spaces (W4).
- `save_store` / `load_store`: crash-safe atomic standalone directory serialization (`.tmp-<uuid>` + `fsync` + `os.replace`).
"""

from __future__ import annotations

from collections.abc import Callable, Iterable, Iterator, Sequence
import os
from pathlib import Path
import shutil
import sys
import threading
from typing import Any
import uuid
import weakref

import numpy as np
import scipy.sparse as sp

from . import _memory
from ._lib import HEADER_BYTES, PAD_BYTES, M, NonCountInputError
from ._plan import (
    CodecPreset,
    Layout,
    _tile_height_shift_of,
    build_provenance_bytes,
    plan_layout,
    resolve_codec_preset,
    resolve_tile_height,
)
from ._store import Store
from ._threads import get_num_threads

_COUNT_ADVICE = (
    "SSCMMatrix strictly encodes non-negative integer count matrices (0 <= x <= 4,294,967,295). "
    "Pass raw integer counts and apply lazy float transforms on SSCMMatrix, or keep arbitrary "
    "float/negative matrices as scipy.sparse or numpy arrays."
)

_IN_KIND: dict[np.dtype, int] = {
    np.dtype("int32"): M.IN_I32,
    np.dtype("uint32"): M.IN_U32,
    np.dtype("int64"): M.IN_I64,
    np.dtype("uint64"): M.IN_U64,
    np.dtype("float32"): M.IN_F32,
    np.dtype("float64"): M.IN_F64,
    np.dtype("int16"): M.IN_I16,
    np.dtype("uint16"): M.IN_U16,
    np.dtype("int8"): M.IN_I8,
    np.dtype("uint8"): M.IN_U8,
    np.dtype("bool"): M.IN_BOOL,
}


def _resolve_in_data(arr: np.ndarray) -> tuple[np.ndarray, int]:
    dt = np.dtype(arr.dtype)
    if dt.kind not in ("b", "i", "u", "f"):
        raise NonCountInputError(f"Unsupported input dtype {dt!r} for SSCMMatrix. {_COUNT_ADVICE}")
    if dt == np.dtype("float16"):
        arr = np.ascontiguousarray(arr, dtype=np.float32)
        dt = np.dtype("float32")
    elif not dt.isnative:
        arr = np.ascontiguousarray(arr, dtype=dt.newbyteorder("="))
        dt = np.dtype(arr.dtype)
    else:
        arr = np.ascontiguousarray(arr)
    kind = _IN_KIND.get(dt)
    if kind is None:
        if dt.kind == "f":
            arr = np.ascontiguousarray(arr, dtype=np.float64)
            kind = M.IN_F64
        else:
            raise NonCountInputError(f"Unsupported input dtype {dt!r} for SSCMMatrix. {_COUNT_ADVICE}")
    return arr, kind


def _validate_raw_count_values_1d(arr: np.ndarray) -> None:
    """Validate 1D count array before SciPy sums duplicate COO/CSR entries (so `-1 + 1` never cancels)."""
    vals, _ = _resolve_in_data(arr)
    n = int(vals.size)
    if n == 0:
        return
    dt = vals.dtype
    if dt.kind == "b" or dt in (np.dtype("uint8"), np.dtype("uint16"), np.dtype("uint32")):
        return
    if dt.kind in ("i", "u"):
        mn = int(vals.min())
        mx = int(vals.max())
        if mn < 0:
            raise NonCountInputError(
                f"SSCM stores non-negative integer counts; negative value encountered. {_COUNT_ADVICE}"
            )
        if mx > 0xFFFFFFFF:
            raise OverflowError("Count exceeds uint32 maximum (4294967295)")
        return
    if not bool(np.all(np.isfinite(vals))):
        raise NonCountInputError(
            f"SSCM stores exact integer counts; non-integer or NaN/Inf float encountered. {_COUNT_ADVICE}"
        )
    if bool(np.any(vals < 0.0)) or bool(np.any(np.signbit(vals) & (vals != 0.0))):
        raise NonCountInputError(
            f"SSCM stores non-negative integer counts; negative value encountered. {_COUNT_ADVICE}"
        )
    if bool(np.any(np.floor(vals) != vals)):
        raise NonCountInputError(
            f"SSCM stores exact integer counts; non-integer or NaN/Inf float encountered. {_COUNT_ADVICE}"
        )
    if float(vals.max()) > float(0xFFFFFFFF):
        raise OverflowError("Count exceeds uint32 maximum (4294967295)")


def _prep_csr_buffers(
    csr: sp.spmatrix | sp.sparray,
) -> tuple[int, int, np.ndarray, int, np.ndarray, int, np.ndarray, int]:
    N, G = int(csr.shape[0]), int(csr.shape[1])
    if G > 0x7FFFFFFF:
        raise ValueError(f"Number of columns n_cols={G} exceeds int32 maximum")

    ip = csr.indptr
    if ip.dtype == np.int32 or (ip.dtype.kind in ("i", "u") and ip.dtype.itemsize == 4 and ip.dtype == np.int32):
        ip_c = np.ascontiguousarray(ip, dtype=np.int32)
        ip_i64 = 0
    else:
        ip_c = np.ascontiguousarray(ip, dtype=np.int64)
        ip_i64 = 1

    nnz_used = int(ip_c[N]) - int(ip_c[0]) if N >= 0 and len(ip_c) >= N + 1 else 0
    end_pos = int(ip_c[N]) if len(ip_c) >= N + 1 else 0
    idx = csr.indices[:end_pos]
    dat = csr.data[:end_pos]

    if idx.dtype == np.int32:
        idx_c = np.ascontiguousarray(idx, dtype=np.int32)
        idx_i64 = 0
    else:
        idx_c = np.ascontiguousarray(idx, dtype=np.int64)
        idx_i64 = 1

    dat_c, dkind = _resolve_in_data(dat)
    _ = nnz_used
    return N, G, ip_c, ip_i64, idx_c, idx_i64, dat_c, dkind


def _validate_row_order(row_order: np.ndarray | Sequence[int] | None, N: int) -> np.ndarray | None:
    if row_order is None:
        return None
    ro = np.ascontiguousarray(row_order, dtype=np.int64)
    if ro.ndim != 1 or len(ro) != N:
        raise ValueError(f"row_order must be a 1D permutation of length N={N}, got shape {ro.shape}")
    if N > 0:
        if int(ro.min()) < 0 or int(ro.max()) >= N:
            raise ValueError(f"row_order entries out of bounds [0, {N})")
        seen = np.zeros(N, dtype=np.uint8)
        seen[ro] = 1
        if int(seen.sum()) != N:
            raise ValueError("row_order is not a bijection of 0..N-1 (contains duplicates)")
    return ro


def _grid_row_stats_from_row_arrays(
    rnnz: np.ndarray,
    rtot: np.ndarray,
    tile_height: int,
    ro: np.ndarray | None = None,
) -> tuple[int | None, int | None, int | None]:
    if tile_height <= 1 or len(rnnz) == 0:
        return None, None, None
    N = int(len(rnnz))
    th_shift = (tile_height - 1).bit_length()
    n_gr = ((N - 1) >> th_shift) + 1
    rnnz_ord = rnnz[ro] if ro is not None else rnnz
    rtot_ord = rtot[ro] if ro is not None else rtot
    pad_n = n_gr * tile_height - N
    if pad_n > 0:
        rnnz_gr = np.pad(rnnz_ord.astype(np.uint64), (0, pad_n)).reshape(n_gr, tile_height).sum(axis=1)
        rtot_gr = np.pad(rtot_ord, (0, pad_n)).reshape(n_gr, tile_height).sum(axis=1)
    else:
        rnnz_gr = rnnz_ord.astype(np.uint64).reshape(n_gr, tile_height).sum(axis=1)
        rtot_gr = rtot_ord.reshape(n_gr, tile_height).sum(axis=1)
    return int(np.count_nonzero(rnnz_gr)), int(rnnz_gr.max(initial=0)), int((rtot_gr - rnnz_gr).max(initial=0))


def _normalize_store_axis_idx(idx: np.ndarray | Sequence[int] | slice, axis_len: int, name: str) -> np.ndarray:
    if isinstance(idx, slice):
        start, stop, step = idx.indices(axis_len)
        return np.arange(start, stop, step, dtype=np.int64)
    if isinstance(idx, (bool, np.bool_)):
        raise IndexError(f"Boolean scalar indexing is not supported for {name}")
    if isinstance(idx, (list, tuple)) and len(idx) == 0:
        return np.zeros(0, dtype=np.int64)
    arr = np.asarray(idx)
    if arr.dtype == np.bool_:
        if arr.ndim != 1 or len(arr) != axis_len:
            raise IndexError(f"Boolean mask for {name} has shape {arr.shape}; expected ({axis_len},)")
        return np.ascontiguousarray(np.flatnonzero(arr), dtype=np.int64)
    out = np.ascontiguousarray(arr, dtype=np.int64)
    if out.ndim != 1:
        raise ValueError(f"{name} must be 1D, got shape {out.shape}")
    if len(out) > 0 and (int(out.min()) < 0 or int(out.max()) >= axis_len):
        raise IndexError(f"{name} out of bounds for {axis_len} entries")
    return out


def _new_enc_stats_acc() -> dict[str, int]:
    return {
        "n_bitmap64": 0,
        "n_sef64": 0,
        "n_absef64": 0,
        "n_all_ones": 0,
        "n_ovf_mode0": 0,
        "n_ovf_mode1": 0,
    }


def _merge_enc_stats_acc(acc: dict[str, int], part: dict[str, Any]) -> None:
    for k in acc:
        acc[k] += int(part[k])


def encode_csr(
    csr: sp.spmatrix | sp.sparray,
    *,
    codec_preset: CodecPreset = "balanced",
    tile_height: int | None = None,
    row_order: np.ndarray | Sequence[int] | None = None,
    validate: bool = False,
    cut_step: int = 256,
    dense_p: float | None = None,
    max_grid_cols: int | None = None,
    _origin: str = "from_csr",
) -> Store:
    """Encode a SciPy CSR count matrix (`csr_matrix` or `csr_array`) into an in-memory `Store`."""
    resolve_codec_preset(codec_preset)
    if not (sp.issparse(csr) and csr.format == "csr"):
        csr = sp.csr_array(csr)

    N, G, ip, ip_i64, idx, idx_i64, dat, dkind = _prep_csr_buffers(csr)
    ro = _validate_row_order(row_order, N)
    nt = get_num_threads()

    rnnz = np.zeros(N, dtype=np.uint32)
    rtot = np.zeros(N, dtype=np.uint64)
    cnnz = np.zeros(G, dtype=np.uint64)
    csum = np.zeros(G, dtype=np.uint64)
    csumsq = np.zeros(G, dtype=np.float64)

    try:
        max_val = int(
            M.scan_csr_chunk(N, G, ip, ip_i64, idx, idx_i64, dat, dkind, nt, rnnz, rtot, cnnz, csum, csumsq)
        )
    except ValueError as exc:
        msg = str(exc)
        if "non-negative" in msg or "non-integer" in msg:
            raise NonCountInputError(f"{msg}. {_COUNT_ADVICE}") from None
        raise

    raw_nnz_sum = int(rnnz.sum(dtype=np.uint64))
    n_ne = int(np.count_nonzero(rnnz))
    max_row_nnz = int(rnnz.max(initial=0))
    max_row_exc = int((rtot - rnnz.astype(np.uint64)).max(initial=0))
    w_rnnz = (
        float(np.dot(rnnz.astype(np.float64), rnnz.astype(np.float64))) / float(raw_nnz_sum)
        if (raw_nnz_sum > 0 and ro is None)
        else None
    )
    eff_th = resolve_tile_height(N, G, raw_nnz_sum, tile_height, nnz_weighted_row_nnz=w_rnnz)
    n_ne_gr, max_gr_nnz, max_gr_exc = _grid_row_stats_from_row_arrays(rnnz, rtot, eff_th, ro)

    lay = plan_layout(
        cnnz.astype(np.int64),
        csum.astype(np.float64),
        N,
        col_sumsq=csumsq,
        codec_preset=codec_preset,
        tile_height=eff_th,
        cut_step=cut_step,
        dense_p=dense_p,
        max_grid_cols=max_grid_cols,
        n_nonempty_rows=n_ne,
        n_nonempty_grid_rows=n_ne_gr,
        max_row_nnz=max_row_nnz,
        max_grid_row_nnz=max_gr_nnz,
        max_value=max_val,
        max_row_excess=max_row_exc,
        max_grid_row_excess=max_gr_exc,
        col_nnz_exact=True,
        has_row_order=ro is not None,
    )

    Np = lay.grid_rows
    rlen = np.zeros(Np, dtype=np.uint32)
    rnnz_st = np.zeros(Np, dtype=np.uint32)
    rtot_st = np.zeros(Np, dtype=np.uint64)

    lt = lay.c_tuple()
    payload, enc_stats = M.encode_csr_payload(
        lt,
        lay.src_of_stored,
        lay.stored_of_src,
        N,
        ip,
        ip_i64,
        idx,
        idx_i64,
        dat,
        dkind,
        ro,
        nt,
        rlen,
        rnnz_st,
        rtot_st,
        True,
    )

    total_nnz = int(rnnz_st.sum(dtype=np.uint64))
    had_dups = total_nnz != raw_nnz_sum

    if had_dups:
        lay.max_value = min(0xFFFFFFFF, max(lay.max_value, int(rtot_st.max(initial=0))))
        lt = lay.c_tuple()

    framed_data = M.frame_data_chunks(lt, lay.src_of_stored, lay.stored_of_src, N, total_nnz, (payload,))
    del payload

    cnnz_st = np.ascontiguousarray(cnnz[lay.src_of_stored], dtype=np.uint64) if G > 0 else np.zeros(0, dtype=np.uint64)
    if had_dups and G > 0:
        lay_tmp = Layout(
            n_rows=N,
            n_cols=G,
            col_cuts=lay.col_cuts,
            src_of_stored=lay.src_of_stored,
            stored_of_src=lay.stored_of_src,
            max_value=lay.max_value,
            wm=lay.wm,
            wl=lay.wl,
            col_nnz_exact=False,
            has_row_order=ro is not None,
            tile_height=lay.tile_height,
        )
        lt_tmp = lay_tmp.c_tuple()
        framed_tmp = M.frame_data_chunks(
            lt_tmp, lay.src_of_stored, lay.stored_of_src, N, total_nnz, (memoryview(framed_data)[HEADER_BYTES:],)
        )
        aux_tmp = M.build_aux(
            lt_tmp,
            lay.src_of_stored,
            lay.stored_of_src,
            N,
            total_nnz,
            rlen,
            rnnz_st,
            rtot_st,
            np.minimum(cnnz_st, N),
            ro,
        )
        st_tmp = Store(framed_tmp, aux_tmp, verify_checksum=False)
        cnnz_exact = np.zeros(G, dtype=np.uint64)
        csum_exact = np.zeros(G, dtype=np.uint64)
        want_all = (1 << lay.grid_cols) - 1 if lay.grid_cols < 64 else ((1 << 64) - 1)
        exact_mv = int(M.scan_store_subset(st_tmp.core, None, N, None, want_all, nt, cnnz_exact, csum_exact))
        del st_tmp, framed_tmp, aux_tmp
        lay.max_value = exact_mv
        lt = lay.c_tuple()
        framed_data = M.frame_data_chunks(
            lt, lay.src_of_stored, lay.stored_of_src, N, total_nnz, (memoryview(framed_data)[HEADER_BYTES:],)
        )
        cnnz_st = cnnz_exact

    prov_bytes = build_provenance_bytes(
        origin=_origin,
        planner="nb_dp_v1",
        preset=codec_preset,
        lay=lay,
        tile_height_req=tile_height,
        cut_step=cut_step,
        dense_p=dense_p,
        max_grid_cols=max_grid_cols,
        enc_stats=enc_stats,
    )
    aux = M.build_aux(lt, lay.src_of_stored, lay.stored_of_src, N, total_nnz, rlen, rnnz_st, rtot_st, cnnz_st, ro, prov_bytes)
    return Store(framed_data, aux, verify_checksum=validate, validate=validate)


def _stream_csr_chunks_core(
    chunks: (
        Sequence[sp.spmatrix | sp.sparray]
        | Iterable[sp.spmatrix | sp.sparray]
        | Callable[[], Iterable[sp.spmatrix | sp.sparray]]
    ),
    *,
    n_cols: int | None = None,
    codec_preset: CodecPreset = "balanced",
    tile_height: int | None = None,
    validate: bool = False,
    cut_step: int = 256,
    dense_p: float | None = None,
    max_grid_cols: int | None = None,
    payload_sink: Callable[[Any, int], None] | None = None,
    origin: str = "from_csr_chunks",
) -> tuple[Store | None, Any, Any, np.dtype, tuple[int, int]]:
    """Unified 2-pass CSR chunk encoder (`1x` in-memory `FrameBuilder` or `O(1-chunk)` disk `payload_sink`)."""
    if sp.issparse(chunks) or (isinstance(chunks, np.ndarray) and chunks.ndim <= 2):
        raise TypeError("chunks must be an iterable or zero-arg callable of 2D CSR chunks, not a single matrix")
    resolve_codec_preset(codec_preset)

    chunk_list: list[Any] | tuple[Any, ...] | None = None
    if isinstance(chunks, (list, tuple)):
        chunk_list = chunks
    elif isinstance(chunks, Iterator):
        chunk_list = list(chunks)
    elif not (callable(chunks) or isinstance(chunks, Iterable)):
        raise TypeError(
            f"chunks must be an Iterable or zero-arg Callable yielding CSR chunks, got {type(chunks).__name__}"
        )

    G_opt: int | None = None
    if n_cols is not None:
        G_opt = int(n_cols)
        if G_opt < 0 or G_opt > 0x7FFFFFFF:
            raise ValueError(f"Invalid n_cols={G_opt}")

    if payload_sink is None and chunk_list is not None and len(chunk_list) == 1:
        c0 = chunk_list[0]
        if sp.issparse(c0) and c0.ndim == 2 and (G_opt is None or int(c0.shape[1]) == G_opt):
            st0 = encode_csr(
                c0,
                codec_preset=codec_preset,
                tile_height=tile_height,
                validate=validate,
                cut_step=cut_step,
                dense_p=dense_p,
                max_grid_cols=max_grid_cols,
                _origin=origin,
            )
            return st0, None, None, np.dtype(c0.dtype), st0.shape

    get_iter: Callable[[], Iterable[Any]] = (
        (lambda: iter(chunk_list))
        if chunk_list is not None
        else (chunks if callable(chunks) else (lambda: iter(chunks)))  # type: ignore[return-value]
    )
    nt = get_num_threads()
    cnnz_s: np.ndarray | None = np.zeros(G_opt, dtype=np.uint64) if G_opt is not None else None
    csum_s: np.ndarray | None = np.zeros(G_opt, dtype=np.uint64) if G_opt is not None else None
    csumsq_s: np.ndarray | None = np.zeros(G_opt, dtype=np.float64) if G_opt is not None else None
    first_dt_s: np.dtype | None = None
    chunk_rows: list[int] = []
    rnnz_parts: list[np.ndarray] = []
    rtot_parts: list[np.ndarray] = []
    max_val = 0

    it1 = iter(get_iter())
    idx_chunk = 0
    for c in it1:
        if first_dt_s is None:
            first_dt_s = np.dtype(c.dtype) if hasattr(c, "dtype") else np.dtype(np.asarray(c).dtype)
        csr_c = c if (sp.issparse(c) and c.format == "csr") else sp.csr_array(c)
        c = None
        if csr_c.ndim != 2:
            nd = csr_c.ndim
            csr_c = None
            raise ValueError(f"Chunk {idx_chunk} must be 2D, got {nd}D")
        nr, gc, ip, ip_i64, idx, idx_i64, dat, dkind = _prep_csr_buffers(csr_c)
        csr_c = None
        if G_opt is None:
            G_opt = gc
            cnnz_s = np.zeros(G_opt, dtype=np.uint64)
            csum_s = np.zeros(G_opt, dtype=np.uint64)
            csumsq_s = np.zeros(G_opt, dtype=np.float64)
        elif gc != G_opt:
            ip = idx = dat = None
            raise ValueError(f"Chunk {idx_chunk} has {gc} columns, expected {G_opt}")
        chunk_rows.append(nr)
        if nr > 0:
            assert cnnz_s is not None and csum_s is not None and csumsq_s is not None
            rnnz_c = np.zeros(nr, dtype=np.uint32)
            rtot_c = np.zeros(nr, dtype=np.uint64)
            try:
                mv = int(
                    M.scan_csr_chunk(
                        nr, G_opt, ip, ip_i64, idx, idx_i64, dat, dkind, nt, rnnz_c, rtot_c, cnnz_s, csum_s, csumsq_s
                    )
                )
            except ValueError as exc:
                ip = idx = dat = None
                msg = str(exc)
                if "non-negative" in msg or "non-integer" in msg:
                    raise NonCountInputError(f"{msg}. {_COUNT_ADVICE}") from None
                raise
            if mv > max_val:
                max_val = mv
            rnnz_parts.append(rnnz_c)
            rtot_parts.append(rtot_c)
            rnnz_c = rtot_c = None
        ip = idx = dat = None
        idx_chunk += 1
    del it1

    if G_opt is None:
        raise ValueError("n_cols is required when chunks is empty")
    if cnnz_s is None:
        cnnz_s = np.zeros(G_opt, dtype=np.uint64)
        csum_s = np.zeros(G_opt, dtype=np.uint64)
        csumsq_s = np.zeros(G_opt, dtype=np.float64)
    assert csum_s is not None and csumsq_s is not None
    G = G_opt
    N_tot = sum(chunk_rows)
    out_first_dt = first_dt_s if first_dt_s is not None else np.dtype("float32")

    rnnz_all = (
        np.zeros(0, dtype=np.uint32)
        if not rnnz_parts
        else (rnnz_parts[0] if len(rnnz_parts) == 1 else np.concatenate(rnnz_parts))
    )
    rtot_all = (
        np.zeros(0, dtype=np.uint64)
        if not rtot_parts
        else (rtot_parts[0] if len(rtot_parts) == 1 else np.concatenate(rtot_parts))
    )
    del rnnz_parts, rtot_parts

    raw_nnz_sum = int(rnnz_all.sum(dtype=np.uint64))
    n_ne = int(np.count_nonzero(rnnz_all))
    max_row_nnz = int(rnnz_all.max(initial=0))
    max_row_exc = int((rtot_all - rnnz_all.astype(np.uint64)).max(initial=0))
    w_rnnz = (
        float(np.dot(rnnz_all.astype(np.float64), rnnz_all.astype(np.float64))) / float(raw_nnz_sum)
        if raw_nnz_sum > 0
        else None
    )
    eff_th = resolve_tile_height(N_tot, G, raw_nnz_sum, tile_height, nnz_weighted_row_nnz=w_rnnz)
    n_ne_gr, max_gr_nnz, max_gr_exc = _grid_row_stats_from_row_arrays(rnnz_all, rtot_all, eff_th, None)
    del rnnz_all, rtot_all

    lay = plan_layout(
        cnnz_s.astype(np.int64),
        csum_s.astype(np.float64),
        N_tot,
        col_sumsq=csumsq_s,
        codec_preset=codec_preset,
        tile_height=eff_th,
        cut_step=cut_step,
        dense_p=dense_p,
        max_grid_cols=max_grid_cols,
        n_nonempty_rows=n_ne,
        n_nonempty_grid_rows=n_ne_gr,
        max_row_nnz=max_row_nnz,
        max_grid_row_nnz=max_gr_nnz,
        max_value=max_val,
        max_row_excess=max_row_exc,
        max_grid_row_excess=max_gr_exc,
        col_nnz_exact=True,
        has_row_order=False,
    )
    del csum_s, csumsq_s

    Np = lay.grid_rows
    rlen_all = np.zeros(Np, dtype=np.uint32)
    rnnz_out = np.zeros(Np, dtype=np.uint32)
    rtot_st = np.zeros(Np, dtype=np.uint64)
    fb = M.FrameBuilder(0, payload_sink is not None)
    cur_phys = 0
    B = lay.tile_height
    carry_s: sp.csr_array | None = None
    reserved = False
    lay_ct = lay.c_tuple()
    stats_acc = _new_enc_stats_acc()

    def _encode_stream_sub(sub_csr: sp.spmatrix | sp.sparray) -> None:
        nonlocal cur_phys, reserved
        nr_s, _, ip_s, ip64_s, idx_s, idx64_s, dat_s, dk_s = _prep_csr_buffers(sub_csr)
        del sub_csr
        nr_gr = ((nr_s - 1) >> lay.tile_height_shift) + 1
        rlen_sub = rlen_all[cur_phys : cur_phys + nr_gr]
        rnnz_sub = rnnz_out[cur_phys : cur_phys + nr_gr]
        rtot_sub = rtot_st[cur_phys : cur_phys + nr_gr]
        pay, st_part = M.encode_csr_payload(
            lay_ct,
            lay.src_of_stored,
            lay.stored_of_src,
            nr_s,
            ip_s,
            ip64_s,
            idx_s,
            idx64_s,
            dat_s,
            dk_s,
            None,
            nt,
            rlen_sub,
            rnnz_sub,
            rtot_sub,
            True,
        )
        _merge_enc_stats_acc(stats_acc, st_part)
        del ip_s, idx_s, dat_s, st_part
        pay_len = len(pay)
        sub_nnz = int(rnnz_sub.sum(dtype=np.uint64))
        est_tot = 0
        if raw_nnz_sum > 0 and sub_nnz > 0:
            est_tot = int(pay_len * (raw_nnz_sum / sub_nnz) * 1.06) + 4096
        elif Np > 0 and nr_gr > 0:
            est_tot = int(pay_len * (Np / nr_gr) * 1.06) + 4096

        if payload_sink is None:
            if not reserved and est_tot > pay_len:
                fb.reserve(est_tot)
                reserved = True
            fb.append(pay)
        else:
            if validate and pay_len > 0 and sub_nnz > 0:
                val_lay = Layout(
                    n_rows=nr_s,
                    n_cols=G,
                    col_cuts=lay.col_cuts,
                    src_of_stored=lay.src_of_stored,
                    stored_of_src=lay.stored_of_src,
                    max_value=min(0xFFFFFFFF, max(lay.max_value, int(rtot_sub.max(initial=0)))),
                    wm=lay.wm,
                    wl=lay.wl,
                    col_nnz_exact=False,
                    has_row_order=False,
                    tile_height=B,
                )
                val_lt = val_lay.c_tuple()
                v_cnnz = np.minimum(cnnz_s[lay.src_of_stored], np.uint64(nr_s)) if G > 0 else np.zeros(0, dtype=np.uint64)
                v_fd = M.frame_data_chunks(val_lt, val_lay.src_of_stored, val_lay.stored_of_src, nr_s, sub_nnz, (pay,))
                v_ax = M.build_aux(
                    val_lt,
                    val_lay.src_of_stored,
                    val_lay.stored_of_src,
                    nr_s,
                    sub_nnz,
                    rlen_sub,
                    rnnz_sub,
                    rtot_sub,
                    v_cnnz,
                    None,
                )
                Store(v_fd, v_ax, verify_checksum=True, validate=True)
                del v_fd, v_ax, v_cnnz, val_lay
            fb.append(pay)
            payload_sink(pay, max(pay_len, est_tot))
        del pay
        cur_phys += nr_gr

    it2 = iter(get_iter())
    seen_chunks = 0
    for c in it2:
        if seen_chunks >= len(chunk_rows):
            c = None
            raise ValueError(
                f"Non-deterministic chunks iterable: Pass 2 yielded more than {len(chunk_rows)} chunks"
            )
        csr_c = c if (sp.issparse(c) and c.format == "csr") else sp.csr_array(c)
        c = None
        nr2, gc2 = int(csr_c.shape[0]), int(csr_c.shape[1])
        exp_nr = chunk_rows[seen_chunks]
        if nr2 != exp_nr or gc2 != G:
            csr_c = None
            raise ValueError(
                f"Non-deterministic chunks iterable at chunk {seen_chunks}: "
                f"Pass 2 shape ({nr2}, {gc2}) != Pass 1 shape ({exp_nr}, {G})"
            )
        seen_chunks += 1
        if nr2 == 0:
            csr_c = None
            continue
        if B == 1 or (carry_s is None and (nr2 % B) == 0):
            _encode_stream_sub(csr_c)
            csr_c = None
        else:
            comb = sp.vstack([carry_s, csr_c], format="csr") if carry_s is not None else csr_c
            csr_c = None
            carry_s = None
            n_c = int(comb.shape[0])
            full_n = (n_c // B) * B
            if full_n > 0:
                sub = comb if full_n == n_c else comb[:full_n]
                _encode_stream_sub(sub)
                sub = None
            if n_c > full_n:
                tail = comb[full_n:]
                carry_s = sp.csr_array(
                    (tail.data.copy(), tail.indices.copy(), tail.indptr.copy()),
                    shape=tail.shape,
                )
                tail = None
            comb = None
    del it2

    if seen_chunks != len(chunk_rows):
        raise ValueError(
            f"Non-deterministic chunks iterable: Pass 2 yielded {seen_chunks} chunks, expected {len(chunk_rows)}"
        )
    if carry_s is not None and int(carry_s.shape[0]) > 0:
        _encode_stream_sub(carry_s)
    carry_s = None

    total_nnz = int(rnnz_out.sum(dtype=np.uint64))
    if total_nnz != raw_nnz_sum:
        lay.col_nnz_exact = False
        lay.max_value = min(0xFFFFFFFF, max(lay.max_value, int(rtot_st.max(initial=0))))
        lay_ct = lay.c_tuple()

    framed_or_hdr = fb.finish(lay_ct, lay.src_of_stored, lay.stored_of_src, N_tot, total_nnz)
    fb = None
    cnnz_st = np.minimum(cnnz_s[lay.src_of_stored], N_tot).astype(np.uint64) if G > 0 else np.zeros(0, dtype=np.uint64)
    prov_bytes = build_provenance_bytes(
        origin=origin,
        planner="nb_dp_v1",
        preset=codec_preset,
        lay=lay,
        tile_height_req=tile_height,
        cut_step=cut_step,
        dense_p=dense_p,
        max_grid_cols=max_grid_cols,
        enc_stats=stats_acc,
    )
    aux = M.build_aux(
        lay_ct,
        lay.src_of_stored,
        lay.stored_of_src,
        N_tot,
        total_nnz,
        rlen_all,
        rnnz_out,
        rtot_st,
        cnnz_st,
        None,
        prov_bytes,
    )
    if payload_sink is not None:
        return None, framed_or_hdr, aux, out_first_dt, (N_tot, G)
    return Store(framed_or_hdr, aux, verify_checksum=validate, validate=validate), None, None, out_first_dt, (N_tot, G)


def _encode_csr_chunks_impl(
    chunks: (
        Sequence[sp.spmatrix | sp.sparray]
        | Iterable[sp.spmatrix | sp.sparray]
        | Callable[[], Iterable[sp.spmatrix | sp.sparray]]
    ),
    n_cols: int | None = None,
    *,
    codec_preset: CodecPreset = "balanced",
    tile_height: int | None = None,
    validate: bool = False,
    cut_step: int = 256,
    dense_p: float | None = None,
    max_grid_cols: int | None = None,
    _origin: str = "from_csr_chunks",
) -> tuple[Store, np.dtype]:
    """Internal implementation for `encode_csr_chunks` and `SSCMMatrix.from_csr_chunks`, returning `(store, first_dtype)`."""
    st, _, _, first_dt, _ = _stream_csr_chunks_core(
        chunks,
        n_cols=n_cols,
        codec_preset=codec_preset,
        tile_height=tile_height,
        validate=validate,
        cut_step=cut_step,
        dense_p=dense_p,
        max_grid_cols=max_grid_cols,
        payload_sink=None,
        origin=_origin,
    )
    assert st is not None
    return st, first_dt


def encode_csr_chunks(
    chunks: (
        Sequence[sp.spmatrix | sp.sparray]
        | Iterable[sp.spmatrix | sp.sparray]
        | Callable[[], Iterable[sp.spmatrix | sp.sparray]]
    ),
    n_cols: int | None = None,
    *,
    codec_preset: CodecPreset = "balanced",
    tile_height: int | None = None,
    validate: bool = False,
    cut_step: int = 256,
    dense_p: float | None = None,
    max_grid_cols: int | None = None,
    _origin: str = "from_csr_chunks",
) -> Store:
    """Encode a sequence, repeatable iterable, or zero-arg callable of CSR row chunks into a `Store`."""
    st, _ = _encode_csr_chunks_impl(
        chunks,
        n_cols=n_cols,
        codec_preset=codec_preset,
        tile_height=tile_height,
        validate=validate,
        cut_step=cut_step,
        dense_p=dense_p,
        max_grid_cols=max_grid_cols,
        _origin=_origin,
    )
    return st


def encode_dense(
    arr: np.ndarray,
    *,
    codec_preset: CodecPreset = "balanced",
    tile_height: int | None = None,
    row_order: np.ndarray | Sequence[int] | None = None,
    validate: bool = False,
    cut_step: int = 256,
    dense_p: float | None = None,
    max_grid_cols: int | None = None,
) -> Store:
    """Encode a 2D dense NumPy array into a `Store` using bounded 64-row-aligned CSR chunks."""
    resolve_codec_preset(codec_preset)
    a = np.asarray(arr)
    if a.ndim != 2:
        raise ValueError(f"SSCMMatrix requires a 2D matrix, got {a.ndim}D array with shape {a.shape}")
    _, _ = _resolve_in_data(a[:0, :0] if a.size else a)
    N, G = int(a.shape[0]), int(a.shape[1])
    if N == 0 or G == 0 or row_order is not None or a.nbytes <= (32 << 20):
        return encode_csr(
            sp.csr_array(a),
            codec_preset=codec_preset,
            tile_height=tile_height,
            row_order=row_order,
            validate=validate,
            cut_step=cut_step,
            dense_p=dense_p,
            max_grid_cols=max_grid_cols,
            _origin="from_dense",
        )

    # Stream bounded row panels (aligned to 64 rows for any tile_height <= 64)
    budget = _memory.chunk_bytes(64 << 20)
    raw_step = max(256, budget // max(G * max(a.dtype.itemsize, 4) * 2, 1))
    step = ((raw_step + 63) // 64) * 64

    def _gen_dense_chunks() -> Iterator[sp.csr_array]:
        for r0 in range(0, N, step):
            yield sp.csr_array(a[r0 : min(r0 + step, N)])

    st, _, _, _, _ = _stream_csr_chunks_core(
        _gen_dense_chunks,
        n_cols=G,
        codec_preset=codec_preset,
        tile_height=tile_height,
        validate=validate,
        cut_step=cut_step,
        dense_p=dense_p,
        max_grid_cols=max_grid_cols,
        payload_sink=None,
        origin="from_dense",
    )
    assert st is not None
    return st


def encode_any(
    x: Any,
    *,
    codec_preset: CodecPreset | None = None,
    tile_height: int | None = None,
    row_order: np.ndarray | Sequence[int] | None = None,
    validate: bool = False,
    cut_step: int = 256,
    dense_p: float | None = None,
    max_grid_cols: int | None = None,
) -> Store:
    """Encode any CSR/CSC/COO sparse matrix, 2D dense array, or existing `Store` into a `Store`."""
    if codec_preset is not None:
        resolve_codec_preset(codec_preset)
    eff_preset: CodecPreset = "balanced" if codec_preset is None else codec_preset
    if isinstance(x, Store):
        x._check_open()
        if row_order is not None:
            from ._matrix import SSCMMatrix

            return encode_csr(
                SSCMMatrix(x, dtype=np.uint32).tocsr(),
                codec_preset=eff_preset,
                tile_height=tile_height,
                row_order=row_order,
                validate=validate,
                cut_step=cut_step,
                dense_p=dense_p,
                max_grid_cols=max_grid_cols,
            )
        need_th = tile_height is not None and x.tile_height != (1 << _tile_height_shift_of(tile_height))
        if need_th or codec_preset is not None or dense_p is not None or max_grid_cols is not None:
            return compact_store_subset(
                x,
                codec_preset=codec_preset,
                tile_height=tile_height,
                validate=validate,
                cut_step=cut_step,
                dense_p=dense_p,
                max_grid_cols=max_grid_cols,
            )
        if validate:
            x.validate()
        return x

    from ._matrix import SSCMMatrix

    if isinstance(x, SSCMMatrix):
        if not x.is_nonnegative_integer():
            raise NonCountInputError(f"Cannot encode non-integer transformed SSCMMatrix into Store. {_COUNT_ADVICE}")
        if x.is_identity and not x.is_view and not x._T and row_order is None:
            return encode_any(
                x._store,
                codec_preset=codec_preset,
                tile_height=tile_height,
                validate=validate,
                cut_step=cut_step,
                dense_p=dense_p,
                max_grid_cols=max_grid_cols,
            )
        if not x.has_offset:
            return encode_csr(
                x.tocsr(),
                codec_preset=eff_preset,
                tile_height=tile_height,
                row_order=row_order,
                validate=validate,
                cut_step=cut_step,
                dense_p=dense_p,
                max_grid_cols=max_grid_cols,
            )
        return encode_dense(
            x.toarray(),
            codec_preset=eff_preset,
            tile_height=tile_height,
            row_order=row_order,
            validate=validate,
            cut_step=cut_step,
            dense_p=dense_p,
            max_grid_cols=max_grid_cols,
        )

    if sp.issparse(x):
        if x.ndim != 2:
            raise ValueError(f"SSCMMatrix requires a 2D matrix, got {x.ndim}D sparse array")
        if x.format != "csr":
            _validate_raw_count_values_1d(x.data)
        else:
            _, _ = _resolve_in_data(x.data[:0] if x.data.size else x.data)
        csr = x if x.format == "csr" else x.tocsr()
        return encode_csr(
            csr,
            codec_preset=eff_preset,
            tile_height=tile_height,
            row_order=row_order,
            validate=validate,
            cut_step=cut_step,
            dense_p=dense_p,
            max_grid_cols=max_grid_cols,
        )
    arr = np.asarray(x)
    return encode_dense(
        arr,
        codec_preset=eff_preset,
        tile_height=tile_height,
        row_order=row_order,
        validate=validate,
        cut_step=cut_step,
        dense_p=dense_p,
        max_grid_cols=max_grid_cols,
    )


def slice_store_rows(
    store: Store,
    row_idx: np.ndarray | Sequence[int] | slice,
    *,
    validate: bool = False,
) -> Store:
    """Zero-decode parallel gather of compressed row records (`W3`) into a new self-owned `Store`."""
    store._check_open()
    N = store.n_rows
    G = store.n_cols
    ridx = _normalize_store_axis_idx(row_idx, N, "row_idx")
    M_out = int(len(ridx))

    if (
        M_out == N
        and not store.has_row_order
        and not store._mmap_handles
        and np.array_equal(ridx, np.arange(N, dtype=np.int64))
    ):
        if validate:
            store.validate()
        return store

    if store.tile_height > 1:
        return compact_store_subset(store, ridx, validate=validate, _origin="slice_rows")

    sor = store.stored_of_row
    st_idx = np.ascontiguousarray(sor[ridx] if sor is not None else ridx, dtype=np.int64)
    rbo = store.grid_row_byte_off
    row_len = np.ascontiguousarray((rbo[st_idx + 1] - rbo[st_idx]).astype(np.uint32))
    dst_off = np.empty(M_out + 1, dtype=np.uint64)
    dst_off[0] = 0
    if M_out > 0:
        np.cumsum(row_len, dtype=np.uint64, out=dst_off[1:])

    dst_rnnz = np.ascontiguousarray(store.row_nnz_stored[st_idx], dtype=np.uint32)
    dst_rtot = np.ascontiguousarray(store.row_sum_stored[st_idx], dtype=np.uint64)
    total_nnz = int(dst_rnnz.sum(dtype=np.uint64))

    if G == 0:
        dst_cnnz_st = np.zeros(0, dtype=np.uint64)
        col_nnz_exact = True
    elif M_out == 0 or total_nnz == 0:
        dst_cnnz_st = np.zeros(G, dtype=np.uint64)
        col_nnz_exact = True
    else:
        seen = np.zeros(max(N, 1), dtype=np.uint8)
        seen[st_idx] = 1
        n_unique = int(seen.sum())
        del seen
        if n_unique == M_out:
            dst_cnnz_st = np.minimum(store.col_nnz_stored, np.uint64(M_out))
            col_nnz_exact = bool(M_out == N and store.col_nnz_exact)
        else:
            max_mult = int(np.bincount(st_idx).max())
            dst_cnnz_st = np.minimum(store.col_nnz_stored * np.uint64(max_mult), np.uint64(M_out))
            col_nnz_exact = False

    nt = get_num_threads()
    if total_nnz == 0:
        z_rlen = np.zeros(M_out, dtype=np.uint32)
        z_rnnz = np.zeros(M_out, dtype=np.uint32)
        z_rtot = np.zeros(M_out, dtype=np.uint64)
        dst_lay = Layout(
            n_rows=M_out,
            n_cols=G,
            col_cuts=np.array([0], dtype=np.int32),
            src_of_stored=store.src_of_stored,
            stored_of_src=store.stored_of_src,
            max_value=0,
            wm=np.zeros(0, dtype=np.uint8),
            wl=np.zeros(0, dtype=np.uint8),
            col_nnz_exact=True,
            has_row_order=False,
        )
        dst_lt = dst_lay.c_tuple()
        prov_bytes = build_provenance_bytes(
            origin="slice_rows",
            planner="inherit",
            preset=None,
            lay=dst_lay,
            cut_step=None,
        )
        framed_data = M.frame_data_chunks(dst_lt, dst_lay.src_of_stored, dst_lay.stored_of_src, M_out, 0, ())
        aux = M.build_aux(
            dst_lt,
            dst_lay.src_of_stored,
            dst_lay.stored_of_src,
            M_out,
            0,
            z_rlen,
            z_rnnz,
            z_rtot,
            dst_cnnz_st,
            None,
            prov_bytes,
        )
        return Store(framed_data, aux, verify_checksum=validate, validate=validate)

    dst_lay = Layout(
        n_rows=M_out,
        n_cols=G,
        col_cuts=np.array(store.col_cuts, dtype=np.int32),
        src_of_stored=store.src_of_stored,
        stored_of_src=store.stored_of_src,
        max_value=store.max_value,
        wm=np.array(store.wm, dtype=np.uint8),
        wl=np.array(store.wl, dtype=np.uint8),
        col_nnz_exact=col_nnz_exact,
        has_row_order=False,
    )
    dst_lt = dst_lay.c_tuple()
    prov_bytes = build_provenance_bytes(
        origin="slice_rows",
        planner="inherit",
        preset=None,
        lay=dst_lay,
        cut_step=None,
    )

    framed_data = M.shuffle_frame_rows(
        dst_lt, dst_lay.src_of_stored, dst_lay.stored_of_src, total_nnz, store.core, None, st_idx, dst_off, nt
    )
    aux = M.build_aux(
        dst_lt,
        dst_lay.src_of_stored,
        dst_lay.stored_of_src,
        M_out,
        total_nnz,
        row_len,
        dst_rnnz,
        dst_rtot,
        dst_cnnz_st,
        None,
        prov_bytes,
    )
    return Store(framed_data, aux, verify_checksum=validate, validate=validate)


_COMPACT_CACHE_LOCK = threading.Lock()
_LAST_COMPACT_CACHE: (
    tuple[
        weakref.ReferenceType[Store],
        np.ndarray | None,
        np.ndarray | None,
        int,
        float | None,
        int | None,
        int | None,
        CodecPreset | None,
        bool,
        str,
        weakref.ReferenceType[Store],
    ]
    | None
) = None


def _clear_compact_cache(_ref: Any = None) -> None:
    global _LAST_COMPACT_CACHE
    with _COMPACT_CACHE_LOCK:
        _LAST_COMPACT_CACHE = None


def _compact_store_subset_uncached(
    store: Store,
    ridx: np.ndarray | None,
    cidx: np.ndarray | None,
    *,
    cs: int,
    dense_p: float | None,
    max_grid_cols: int | None,
    tile_height: int | None,
    codec_preset: CodecPreset | None,
    validate: bool,
    origin: str = "compact_subset",
) -> Store:
    N, OldG = store.n_rows, store.n_cols

    if (
        codec_preset is None
        and dense_p is None
        and max_grid_cols is None
        and cidx is None
        and store.tile_height == 1
        and (tile_height is None or tile_height == 1)
    ):
        if ridx is None:
            if not store.has_row_order and not store._mmap_handles:
                if validate:
                    store.validate()
                return store
            return slice_store_rows(store, np.arange(N, dtype=np.int64), validate=validate)
        return slice_store_rows(store, ridx, validate=validate)

    eff_preset: CodecPreset = "balanced" if codec_preset is None else codec_preset
    eff_cidx = np.arange(OldG, dtype=np.int64) if cidx is None else cidx

    if ridx is None:
        M_out = N
        sor = store.stored_of_row
        st_rows = np.ascontiguousarray(sor, dtype=np.int64) if sor is not None else None
    else:
        M_out = int(len(ridx))
        sor = store.stored_of_row
        st_rows = np.ascontiguousarray(sor[ridx] if sor is not None else ridx, dtype=np.int64)

    NewG = int(len(eff_cidx))
    nt = get_num_threads()

    if NewG == 0 or M_out == 0 or store.nnz == 0:
        empty_lay = plan_layout(
            np.zeros(NewG, dtype=np.int64),
            np.zeros(NewG, dtype=np.float64),
            M_out,
            codec_preset=eff_preset,
            tile_height=1,
            cut_step=cs,
            dense_p=dense_p,
            max_grid_cols=max_grid_cols,
            max_value=0,
        )
        empty_lt = empty_lay.c_tuple()
        rlen = np.zeros(M_out, dtype=np.uint32)
        rnnz = np.zeros(M_out, dtype=np.uint32)
        rtot = np.zeros(M_out, dtype=np.uint64)
        cnnz_st = np.zeros(NewG, dtype=np.uint64)
        prov_bytes = build_provenance_bytes(
            origin=origin,
            planner="nb_dp_v1",
            preset=eff_preset,
            lay=empty_lay,
            tile_height_req=tile_height,
            cut_step=cs,
            dense_p=dense_p,
            max_grid_cols=max_grid_cols,
        )
        framed = M.frame_data_chunks(empty_lt, empty_lay.src_of_stored, empty_lay.stored_of_src, M_out, 0, ())
        aux = M.build_aux(
            empty_lt,
            empty_lay.src_of_stored,
            empty_lay.stored_of_src,
            M_out,
            0,
            rlen,
            rnnz,
            rtot,
            cnnz_st,
            None,
            prov_bytes,
        )
        return Store(framed, aux, verify_checksum=validate, validate=validate)

    old_st_for_out = store.stored_of_src[eff_cidx]  # int32 [NewG]
    keep_col = np.zeros(OldG, dtype=np.uint8)
    keep_col[old_st_for_out] = 1

    cuts_old = store.col_cuts
    want_mask = 0
    for s in range(store.grid_cols):
        if np.any(keep_col[cuts_old[s] : cuts_old[s + 1]]):
            want_mask |= 1 << s

    cnnz_old_st = np.zeros(OldG, dtype=np.uint64)
    csum_old_st = np.zeros(OldG, dtype=np.uint64)
    cssq_old_st = np.zeros(OldG, dtype=np.float64)
    max_val = int(
        M.scan_store_subset(
            store.core, st_rows, M_out, keep_col, want_mask, nt, cnnz_old_st, csum_old_st, cssq_old_st
        )
    )

    new_cnnz = cnnz_old_st[old_st_for_out].astype(np.int64)
    new_csum = csum_old_st[old_st_for_out].astype(np.float64)
    new_cssq = cssq_old_st[old_st_for_out]

    counts_per_old = np.bincount(old_st_for_out, minlength=OldG)
    max_dup = int(counts_per_old.max(initial=1))
    if not store._has_cached_row_nnz:
        th_sh = store.tile_height_shift
        p_idx = slice(None) if st_rows is None else (st_rows >> th_sh)
        src_pnnz = store.grid_row_nnz[p_idx]
        src_ptot = store.grid_row_sum[p_idx]
        max_row_nnz = min(NewG, int(src_pnnz.max(initial=0)) * max_dup)
        max_row_exc = int((src_ptot - src_pnnz.astype(np.uint64)).max(initial=0)) * max_dup
    else:
        src_rnnz = store.row_nnz_stored if st_rows is None else store.row_nnz_stored[st_rows]
        src_rtot = store.row_sum_stored if st_rows is None else store.row_sum_stored[st_rows]
        max_row_nnz = min(NewG, int(src_rnnz.max(initial=0)) * max_dup)
        max_row_exc = int((src_rtot - src_rnnz.astype(np.uint64)).max(initial=0)) * max_dup

    dst_lay = plan_layout(
        new_cnnz,
        new_csum,
        M_out,
        col_sumsq=new_cssq,
        codec_preset=eff_preset,
        tile_height=tile_height,
        cut_step=cs,
        dense_p=dense_p,
        max_grid_cols=max_grid_cols,
        max_row_nnz=max_row_nnz,
        max_value=max_val,
        max_row_excess=max_row_exc,
        col_nnz_exact=True,
        has_row_order=False,
    )

    new_st_for_out = dst_lay.stored_of_src  # int32 [NewG]
    new_st_of_old = np.full(OldG, -1, dtype=np.int32)
    if max_dup <= 1:
        new_st_of_old[old_st_for_out] = new_st_for_out
        dup_ptr = None
        dup_new_st = None
    else:
        new_st_of_old[old_st_for_out] = new_st_for_out
        dup_ptr = np.zeros(OldG + 1, dtype=np.int64)
        np.cumsum(counts_per_old, dtype=np.int64, out=dup_ptr[1:])
        order_by_old = np.argsort(old_st_for_out, kind="mergesort")
        dup_new_st = np.ascontiguousarray(new_st_for_out[order_by_old], dtype=np.int32)

    Np_dst = dst_lay.grid_rows
    rlen = np.zeros(Np_dst, dtype=np.uint32)
    rnnz = np.zeros(Np_dst, dtype=np.uint32)
    rtot = np.zeros(Np_dst, dtype=np.uint64)

    dst_lt = dst_lay.c_tuple()
    framed_data = M.transcode_rows(
        store.core,
        dst_lt,
        dst_lay.src_of_stored,
        dst_lay.stored_of_src,
        st_rows,
        M_out,
        new_st_of_old,
        dup_ptr,
        dup_new_st,
        want_mask,
        nt,
        rlen,
        rnnz,
        rtot,
    )
    total_nnz = int(rnnz.sum(dtype=np.uint64))
    dst_cnnz_st = np.ascontiguousarray(new_cnnz[dst_lay.src_of_stored], dtype=np.uint64)
    prov_bytes = build_provenance_bytes(
        origin=origin,
        planner="nb_dp_v1",
        preset=eff_preset,
        lay=dst_lay,
        tile_height_req=tile_height,
        cut_step=cs,
        dense_p=dense_p,
        max_grid_cols=max_grid_cols,
    )
    aux = M.build_aux(
        dst_lt,
        dst_lay.src_of_stored,
        dst_lay.stored_of_src,
        M_out,
        total_nnz,
        rlen,
        rnnz,
        rtot,
        dst_cnnz_st,
        None,
        prov_bytes,
    )
    return Store(framed_data, aux, verify_checksum=validate, validate=validate)


def compact_store_subset(
    store: Store,
    row_idx: np.ndarray | Sequence[int] | slice | None = None,
    col_idx: np.ndarray | Sequence[int] | slice | None = None,
    *,
    codec_preset: CodecPreset | None = None,
    tile_height: int | None = None,
    validate: bool = False,
    cut_step: int | None = None,
    dense_p: float | None = None,
    max_grid_cols: int | None = None,
    _origin: str = "compact_subset",
) -> Store:
    """Compact a `(row_idx, col_idx)` view into a fresh self-owned `Store` without CSR materialization."""
    global _LAST_COMPACT_CACHE
    store._check_open()
    N, OldG = store.n_rows, store.n_cols
    cs = 256 if cut_step is None else max(1, int(cut_step))
    dp = None if dense_p is None else float(dense_p)
    mgc = None if max_grid_cols is None else int(max_grid_cols)
    th_req = None if tile_height is None else (1 << _tile_height_shift_of(tile_height))
    if codec_preset is not None:
        resolve_codec_preset(codec_preset)

    ridx: np.ndarray | None = None
    if row_idx is not None:
        ridx = _normalize_store_axis_idx(row_idx, N, "row_idx")
        if len(ridx) == N and not store.has_row_order and np.array_equal(ridx, np.arange(N, dtype=np.int64)):
            ridx = None

    cidx: np.ndarray | None = None
    if col_idx is not None:
        cidx = _normalize_store_axis_idx(col_idx, OldG, "col_idx")
        if len(cidx) == OldG and np.array_equal(cidx, np.arange(OldG, dtype=np.int64)):
            cidx = None

    if (
        codec_preset is None
        and dp is None
        and mgc is None
        and ridx is None
        and cidx is None
        and not store.has_row_order
        and not store._mmap_handles
        and (th_req is None or th_req == store.tile_height)
    ):
        if validate:
            store.validate()
        return store

    with _COMPACT_CACHE_LOCK:
        entry = _LAST_COMPACT_CACHE
    if entry is not None:
        src_ref, c_ridx, c_cidx, c_cs, c_dp, c_mgc, c_bsh, c_preset, c_val, c_orig, out_ref = entry
        if (
            src_ref() is store
            and c_cs == cs
            and c_dp == dp
            and c_mgc == mgc
            and c_bsh == th_req
            and c_preset == codec_preset
            and c_orig == _origin
        ):
            out_st = out_ref()
            if out_st is not None and not out_st.closed:
                r_eq = (ridx is None and c_ridx is None) or (
                    ridx is not None and c_ridx is not None and np.array_equal(ridx, c_ridx)
                )
                if r_eq:
                    c_eq = (cidx is None and c_cidx is None) or (
                        cidx is not None and c_cidx is not None and np.array_equal(cidx, c_cidx)
                    )
                    if c_eq:
                        if validate and not c_val:
                            out_st.validate()
                        return out_st

    new_st = _compact_store_subset_uncached(
        store,
        ridx,
        cidx,
        cs=cs,
        dense_p=dp,
        max_grid_cols=mgc,
        tile_height=th_req,
        codec_preset=codec_preset,
        validate=validate,
        origin=_origin,
    )
    if new_st is not store:
        r_copy = None if ridx is None else ridx.copy()
        c_copy = None if cidx is None else cidx.copy()
        if r_copy is not None:
            r_copy.setflags(write=False)
        if c_copy is not None:
            c_copy.setflags(write=False)
        try:
            s_ref = weakref.ref(store, _clear_compact_cache)
            o_ref = weakref.ref(new_st, _clear_compact_cache)
            with _COMPACT_CACHE_LOCK:
                _LAST_COMPACT_CACHE = (
                    s_ref,
                    r_copy,
                    c_copy,
                    cs,
                    dp,
                    mgc,
                    th_req,
                    codec_preset,
                    bool(validate),
                    _origin,
                    o_ref,
                )
        except TypeError:
            pass
    return new_st


def _layouts_compatible_for_raw_concat(a: Store, b: Store) -> bool:
    return (
        a.n_cols == b.n_cols
        and a.tile_height == b.tile_height
        and a.grid_cols == b.grid_cols
        and a.col_cuts == b.col_cuts
        and a.wm == b.wm
        and a.wl == b.wl
        and np.array_equal(a.src_of_stored, b.src_of_stored)
    )


def concat_stores(
    stores: Sequence[Store],
    *,
    shard_cols: Sequence[np.ndarray] | None = None,
    n_cols: int | None = None,
    codec_preset: CodecPreset | None = None,
    tile_height: int | None = None,
    validate: bool = False,
    cut_step: int = 256,
    dense_p: float | None = None,
    max_grid_cols: int | None = None,
) -> Store:
    """Concatenate `K` compressed `Store`s along axis 0 (`W4`) without materializing CSR."""
    if codec_preset is not None:
        resolve_codec_preset(codec_preset)
    if tile_height is not None:
        _ = _tile_height_shift_of(tile_height)
    eff_preset: CodecPreset = "balanced" if codec_preset is None else codec_preset
    if not stores:
        raise ValueError("stores must be non-empty")
    for sh in stores:
        sh._check_open()

    if (
        codec_preset is None
        and tile_height is None
        and dense_p is None
        and max_grid_cols is None
        and len(stores) == 1
        and shard_cols is None
        and (n_cols is None or n_cols == stores[0].n_cols)
    ):
        st0 = stores[0]
        if not st0.has_row_order and not st0._mmap_handles:
            if validate:
                st0.validate()
            return st0
        return slice_store_rows(st0, np.arange(st0.n_rows, dtype=np.int64), validate=validate)

    nt = get_num_threads()
    if shard_cols is None:
        G_u = stores[0].n_cols if n_cols is None else int(n_cols)
        for k, sh in enumerate(stores):
            if sh.n_cols != G_u:
                raise ValueError(
                    f"Store {k} has {sh.n_cols} columns, expected {G_u} (provide shard_cols for union/subset concat)"
                )
        nonempty_sh = [sh for sh in stores if sh.n_rows > 0]
        th0 = stores[0].tile_height
        aligned_th = th0 == 1 or all((sh.n_rows % th0) == 0 for sh in nonempty_sh[:-1])
        if (
            codec_preset is None
            and (tile_height is None or int(tile_height) == th0)
            and dense_p is None
            and max_grid_cols is None
            and aligned_th
            and all(_layouts_compatible_for_raw_concat(stores[0], sh) for sh in stores[1:])
        ):
            s0 = stores[0]
            N_u = sum(sh.n_rows for sh in stores)
            rlen_parts = []
            rnnz_parts = []
            rtot_parts = []
            payload_views = []
            kept_refs = []
            for sh in stores:
                if sh.n_rows == 0:
                    continue
                if sh.has_row_order:
                    sh = slice_store_rows(sh, np.arange(sh.n_rows, dtype=np.int64), validate=False)
                kept_refs.append(sh)
                rbo = sh.grid_row_byte_off
                rlen_parts.append((rbo[1:] - rbo[:-1]).astype(np.uint32))
                rnnz_parts.append(sh.grid_row_nnz)
                rtot_parts.append(sh.grid_row_sum)
                payload_views.append(sh.framed_data_view()[HEADER_BYTES:])

            rlen_u = np.concatenate(rlen_parts) if rlen_parts else np.zeros(0, dtype=np.uint32)
            rnnz_u = np.concatenate(rnnz_parts) if rnnz_parts else np.zeros(0, dtype=np.uint32)
            rtot_u = np.concatenate(rtot_parts) if rtot_parts else np.zeros(0, dtype=np.uint64)
            total_nnz = int(rnnz_u.sum(dtype=np.uint64))
            if total_nnz == 0:
                z_r = np.zeros(N_u, dtype=np.uint32)
                z_t = np.zeros(N_u, dtype=np.uint64)
                z_c = np.zeros(G_u, dtype=np.uint64)
                dst_lay = Layout(
                    n_rows=N_u,
                    n_cols=G_u,
                    col_cuts=np.array([0], dtype=np.int32),
                    src_of_stored=s0.src_of_stored,
                    stored_of_src=s0.stored_of_src,
                    max_value=0,
                    wm=np.zeros(0, dtype=np.uint8),
                    wl=np.zeros(0, dtype=np.uint8),
                    col_nnz_exact=True,
                    has_row_order=False,
                    tile_height=1,
                )
                del payload_views, kept_refs
                dst_lt = dst_lay.c_tuple()
                prov_bytes = build_provenance_bytes(
                    origin="concat",
                    planner="inherit",
                    preset=None,
                    lay=dst_lay,
                    cut_step=None,
                )
                framed_data = M.frame_data_chunks(
                    dst_lt, dst_lay.src_of_stored, dst_lay.stored_of_src, N_u, 0, ()
                )
                aux = M.build_aux(
                    dst_lt, dst_lay.src_of_stored, dst_lay.stored_of_src, N_u, 0, z_r, z_r, z_t, z_c, None, prov_bytes
                )
                return Store(framed_data, aux, verify_checksum=validate, validate=validate)

            exact_all = all(sh.col_nnz_exact for sh in stores)
            cnnz_st = np.zeros(G_u, dtype=np.uint64)
            for sh in stores:
                cnnz_st += sh.col_nnz_stored
            if not exact_all:
                cnnz_st = np.minimum(cnnz_st, np.uint64(N_u))

            dst_lay = Layout(
                n_rows=N_u,
                n_cols=G_u,
                col_cuts=np.array(s0.col_cuts, dtype=np.int32),
                src_of_stored=s0.src_of_stored,
                stored_of_src=s0.stored_of_src,
                max_value=max(sh.max_value for sh in stores),
                wm=np.array(s0.wm, dtype=np.uint8),
                wl=np.array(s0.wl, dtype=np.uint8),
                col_nnz_exact=exact_all,
                has_row_order=False,
                tile_height=s0.tile_height,
            )
            dst_lt = dst_lay.c_tuple()
            prov_bytes = build_provenance_bytes(
                origin="concat",
                planner="inherit",
                preset=None,
                lay=dst_lay,
                cut_step=None,
            )
            framed_data = M.frame_data_chunks(
                dst_lt, dst_lay.src_of_stored, dst_lay.stored_of_src, N_u, total_nnz, payload_views
            )
            del payload_views, kept_refs
            aux = M.build_aux(
                dst_lt,
                dst_lay.src_of_stored,
                dst_lay.stored_of_src,
                N_u,
                total_nnz,
                rlen_u,
                rnnz_u,
                rtot_u,
                cnnz_st,
                None,
                prov_bytes,
            )
            return Store(framed_data, aux, verify_checksum=validate, validate=validate)

        s2u = [np.arange(G_u, dtype=np.int32) for _ in stores]
    else:
        if len(shard_cols) != len(stores):
            raise ValueError(f"shard_cols length {len(shard_cols)} != len(stores)={len(stores)}")
        G_u = (
            int(n_cols)
            if n_cols is not None
            else max((int(np.max(c)) + 1 for c in shard_cols if len(c) > 0 and int(np.max(c)) >= 0), default=0)
        )
        s2u = []
        for k, (sh, cols_k) in enumerate(zip(stores, shard_cols, strict=True)):
            arr = np.ascontiguousarray(cols_k, dtype=np.int32)
            if arr.ndim != 1 or len(arr) != sh.n_cols:
                raise ValueError(f"shard_cols[{k}] length {len(arr)} != store.n_cols={sh.n_cols}")
            valid = arr[arr >= 0]
            if len(valid) > 0 and int(valid.max()) >= G_u:
                raise ValueError(f"shard_cols[{k}] index {int(valid.max())} >= n_cols={G_u}")
            if len(np.unique(valid)) != len(valid):
                raise ValueError(f"shard_cols[{k}] contains duplicate output column indices")
            s2u.append(arr)

    N_u = sum(sh.n_rows for sh in stores)
    union_cnnz = np.zeros(G_u, dtype=np.int64)
    union_csum = np.zeros(G_u, dtype=np.float64)
    union_cssq = np.zeros(G_u, dtype=np.float64)
    n_ne_u = 0
    max_row_nnz = 0
    max_val = 0
    max_row_exc = 0

    for sh, map_k in zip(stores, s2u, strict=True):
        if sh.n_rows == 0 or sh.nnz == 0:
            continue
        if not sh._has_cached_row_nnz:
            pnnz = sh.grid_row_nnz
            ptot = sh.grid_row_sum
            n_ne_u += min(sh.n_rows, int(np.count_nonzero(pnnz)) * sh.tile_height)
            max_row_nnz = max(max_row_nnz, min(G_u, int(pnnz.max(initial=0))))
            max_row_exc = max(max_row_exc, int((ptot - pnnz.astype(np.uint64)).max(initial=0)))
        else:
            n_ne_u += int(np.count_nonzero(sh.row_nnz_stored))
            max_row_nnz = max(max_row_nnz, int(sh.row_nnz_stored.max(initial=0)))
            max_row_exc = max(
                max_row_exc, int((sh.row_sum_stored - sh.row_nnz_stored.astype(np.uint64)).max(initial=0))
            )
        u_of_st = map_k[sh.src_of_stored]
        keep = (u_of_st >= 0).astype(np.uint8)
        want = 0
        cuts_sh = sh.col_cuts
        for s in range(sh.grid_cols):
            if np.any(keep[cuts_sh[s] : cuts_sh[s + 1]]):
                want |= 1 << s
        if want == 0:
            continue
        cn_st = np.zeros(sh.n_cols, dtype=np.uint64)
        cs_st = np.zeros(sh.n_cols, dtype=np.uint64)
        cq_st = np.zeros(sh.n_cols, dtype=np.float64)
        mv = int(M.scan_store_subset(sh.core, None, sh.n_rows, keep, want, nt, cn_st, cs_st, cq_st))
        max_val = max(max_val, mv)
        m = u_of_st >= 0
        union_cnnz[u_of_st[m]] += cn_st[m].astype(np.int64)
        union_csum[u_of_st[m]] += cs_st[m].astype(np.float64)
        union_cssq[u_of_st[m]] += cq_st[m]

    dst_lay = plan_layout(
        union_cnnz,
        union_csum,
        N_u,
        col_sumsq=union_cssq,
        codec_preset=eff_preset,
        tile_height=tile_height,
        cut_step=cut_step,
        dense_p=dense_p,
        max_grid_cols=max_grid_cols,
        n_nonempty_rows=n_ne_u,
        max_row_nnz=max_row_nnz,
        max_value=max_val,
        max_row_excess=max_row_exc,
        col_nnz_exact=True,
        has_row_order=False,
    )
    nonempty_sh_all = [sh for sh in stores if sh.n_rows > 0]
    need_final_th_repack = dst_lay.tile_height > 1 and any(
        (sh.n_rows % dst_lay.tile_height) != 0 for sh in nonempty_sh_all[:-1]
    )
    target_tile_height = dst_lay.tile_height
    if need_final_th_repack:
        dst_lay = plan_layout(
            union_cnnz,
            union_csum,
            N_u,
            col_sumsq=union_cssq,
            codec_preset=eff_preset,
            tile_height=1,
            cut_step=cut_step,
            dense_p=dense_p,
            max_grid_cols=max_grid_cols,
            n_nonempty_rows=n_ne_u,
            max_row_nnz=max_row_nnz,
            max_value=max_val,
            max_row_excess=max_row_exc,
            col_nnz_exact=True,
            has_row_order=False,
        )

    Np_u = dst_lay.grid_rows
    rlen_u = np.zeros(Np_u, dtype=np.uint32)
    rnnz_u = np.zeros(Np_u, dtype=np.uint32)
    rtot_u = np.zeros(Np_u, dtype=np.uint64)
    framed_shards = []
    payload_views = []
    cur_phys = 0

    dst_lt = dst_lay.c_tuple()
    for sh, map_k in zip(stores, s2u, strict=True):
        nr = sh.n_rows
        if nr == 0:
            continue
        nr_gr = ((nr - 1) >> dst_lay.tile_height_shift) + 1
        u_of_st = map_k[sh.src_of_stored]
        new_st_of_old = np.where(u_of_st >= 0, dst_lay.stored_of_src[np.maximum(u_of_st, 0)], -1).astype(np.int32)
        new_st_of_old = np.ascontiguousarray(new_st_of_old, dtype=np.int32)
        want = 0
        cuts_sh = sh.col_cuts
        for s in range(sh.grid_cols):
            if np.any(new_st_of_old[cuts_sh[s] : cuts_sh[s + 1]] >= 0):
                want |= 1 << s
        srows = np.ascontiguousarray(sh.stored_of_row, dtype=np.int64) if sh.stored_of_row is not None else None
        fr_k = M.transcode_rows(
            sh.core,
            dst_lt,
            dst_lay.src_of_stored,
            dst_lay.stored_of_src,
            srows,
            nr,
            new_st_of_old,
            None,
            None,
            want,
            nt,
            rlen_u[cur_phys : cur_phys + nr_gr],
            rnnz_u[cur_phys : cur_phys + nr_gr],
            rtot_u[cur_phys : cur_phys + nr_gr],
        )
        framed_shards.append(fr_k)
        payload_views.append(memoryview(fr_k)[HEADER_BYTES:])
        cur_phys += nr_gr

    total_nnz = int(rnnz_u.sum(dtype=np.uint64))
    framed_data = M.frame_data_chunks(
        dst_lt, dst_lay.src_of_stored, dst_lay.stored_of_src, N_u, total_nnz, payload_views
    )
    del payload_views, framed_shards
    dst_cnnz_st = (
        np.ascontiguousarray(union_cnnz[dst_lay.src_of_stored], dtype=np.uint64)
        if G_u > 0
        else np.zeros(0, dtype=np.uint64)
    )
    prov_bytes = (
        None
        if (need_final_th_repack and total_nnz > 0)
        else build_provenance_bytes(
            origin="concat",
            planner="nb_dp_v1",
            preset=eff_preset,
            lay=dst_lay,
            tile_height_req=tile_height,
            cut_step=cut_step,
            dense_p=dense_p,
            max_grid_cols=max_grid_cols,
        )
    )
    aux = M.build_aux(
        dst_lt,
        dst_lay.src_of_stored,
        dst_lay.stored_of_src,
        N_u,
        total_nnz,
        rlen_u,
        rnnz_u,
        rtot_u,
        dst_cnnz_st,
        None,
        prov_bytes,
    )
    st_out = Store(
        framed_data,
        aux,
        verify_checksum=validate and not need_final_th_repack,
        validate=validate and not need_final_th_repack,
    )
    if need_final_th_repack and total_nnz > 0:
        return compact_store_subset(
            st_out,
            codec_preset=eff_preset,
            tile_height=target_tile_height,
            validate=validate,
            cut_step=cut_step,
            dense_p=dense_p,
            max_grid_cols=max_grid_cols,
            _origin="concat",
        )
    return st_out


def _fsync_dir_best_effort(dir_path: Path) -> None:
    if sys.platform == "win32":
        return
    fd = -1
    try:
        fd = os.open(str(dir_path), os.O_RDONLY)
        os.fsync(fd)
    except OSError:
        pass
    finally:
        if fd >= 0:
            os.close(fd)


def _write_file_fsync(path: Path, mv: memoryview, *, pad_zero_bytes: int = 0) -> None:
    with open(path, "wb") as f:
        f.write(mv)
        if pad_zero_bytes > 0:
            f.write(bytes(pad_zero_bytes))
        f.flush()
        os.fsync(f.fileno())


def save_store(store: Store, path: str | os.PathLike[str], *, overwrite: bool = False) -> None:
    """Atomically write `store` as a directory (`data.bin` + `aux.bin`) via sibling temp + `fsync` + rename."""
    store._check_open()
    dst = Path(path)
    if dst.exists() and not overwrite:
        raise FileExistsError(f"Destination {dst} already exists (pass overwrite=True to replace)")

    parent = dst.resolve().parent
    parent.mkdir(parents=True, exist_ok=True)
    tmp = parent / f".{dst.name}.tmp-{os.getpid()}-{uuid.uuid4().hex[:12]}"
    old = None
    try:
        tmp.mkdir(mode=0o755, exist_ok=False)
        _write_file_fsync(tmp / "data.bin", store.framed_data_view(), pad_zero_bytes=PAD_BYTES)
        _write_file_fsync(tmp / "aux.bin", store.framed_aux_view())
        _fsync_dir_best_effort(tmp)

        if dst.exists():
            if dst.is_dir():
                old = parent / f".{dst.name}.old-{os.getpid()}-{uuid.uuid4().hex[:12]}"
                os.replace(dst, old)
            else:
                dst.unlink()
        os.replace(tmp, dst)
        _fsync_dir_best_effort(parent)
        if old is not None:
            shutil.rmtree(old, ignore_errors=True)
    except BaseException:
        if tmp.exists():
            shutil.rmtree(tmp, ignore_errors=True)
        if old is not None and old.exists() and not dst.exists():
            try:
                os.replace(old, dst)
            except OSError:
                pass
        raise


def load_store(
    path: str | os.PathLike[str],
    *,
    verify_checksum: bool = True,
    validate: bool = False,
) -> Store:
    """Load a standalone `Store` directory (`data.bin` + `aux.bin`) into self-owned padded RAM."""
    src = Path(path)
    data_fn = src / "data.bin"
    aux_fn = src / "aux.bin"
    if not data_fn.is_file() or not aux_fn.is_file():
        raise FileNotFoundError(f"Expected SSCM store directory with data.bin and aux.bin at {src}")

    d_size = data_fn.stat().st_size
    a_size = aux_fn.stat().st_size
    _memory.check(
        d_size + a_size,
        lambda: f"Loading SSCM store from disk ({d_size + a_size:,} bytes compressed)",
        _memory.READ_ADVICE,
    )

    data_arr = np.empty(d_size + PAD_BYTES, dtype=np.uint8)
    data_arr[d_size:] = 0
    with open(data_fn, "rb") as fd:
        mv = memoryview(data_arr)[:d_size]
        pos = 0
        while pos < d_size:
            got = fd.readinto(mv[pos:])
            if not got:
                raise OSError("Unexpected EOF reading data.bin")
            pos += got

    aux_arr = np.empty(a_size + PAD_BYTES, dtype=np.uint8)
    aux_arr[a_size:] = 0
    with open(aux_fn, "rb") as fa:
        mva = memoryview(aux_arr)[:a_size]
        pos = 0
        while pos < a_size:
            got = fa.readinto(mva[pos:])
            if not got:
                raise OSError("Unexpected EOF reading aux.bin")
            pos += got

    d_logical = d_size
    if d_size >= HEADER_BYTES and bytes(data_arr[:8]) == b"SSCMDAT\x01":
        cand_logical = HEADER_BYTES + int.from_bytes(data_arr[40:48], "little")
        if d_size == cand_logical + PAD_BYTES:
            d_logical = cand_logical

    return Store(
        data_arr,
        aux_arr,
        data_logical_len=d_logical,
        aux_logical_len=a_size,
        verify_checksum=verify_checksum,
        validate=validate,
    )
